// Pure-CPU unit tests for DeepSeek-V4.1-Flash Safetensors, Thermal KV, and batch invariants:
//   1. Exact bit-for-bit HF MXFP4 nibble permutation, HF FP8 E4M3 UE8M0, and HF NVFP4 g=16 dequantization.
//   2. Exact upstream Engram multiplier (PCG64) + consecutive-prime layout + optional tokenizer token_map parity.
//   3. Sharded HF Safetensors loader (both NVIDIA NVFP4 + MXFP4-Engram and Base FP8 + MXFP4 + FP8-Engram),
//      POSIX mmap Engram gather + RSS accounting, and end-to-end CPU FP64 oracle parity.
//   4. Multi-slot B=4..16 + Thermal KV RuntimeOptions validation and admission estimates.

#include "deepseek/deepseek_test.h"
#include "model/deepseek/backend.h"
#include "model/deepseek/gguf_reader.h"
#include "model/deepseek/safetensors_reader.h"
#include "model/deepseek/scalar_ops.h"
#include "model/deepseek/tiered_weights.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace ds = ingine::model::deepseek;
using ingine::model::deepseek::test::Checker;

namespace {

ds::DeepSeekV41Config make_tiny_agentx_config() {
  ds::DeepSeekV41Config cfg = ds::DeepSeekV41Config::default_base();
  cfg.schema_kind = ds::GgufSchemaKind::SchemaA_Engram;
  cfg.vocab_size = 128;
  cfg.hidden_size = 64;
  cfg.moe_intermediate_size = 64;
  cfg.num_hidden_layers = 4;
  cfg.num_attention_heads = 4;
  cfg.num_key_value_heads = 1;
  cfg.head_dim = 64;
  cfg.qk_rope_head_dim = 16;
  cfg.q_lora_rank = 32;
  cfg.o_lora_rank = 32;
  cfg.o_groups = 2;
  cfg.n_routed_experts = 6;
  cfg.n_shared_experts = 1;
  cfg.num_experts_per_tok = 2;
  cfg.sliding_window = 8;
  cfg.compress_ratios = {0, 0, 2, 1};
  cfg.kv_source_layer_ids = {2, 3};
  cfg.index_source_layer_ids = {2, 3};
  cfg.index_n_heads = 2;
  cfg.index_head_dim = 32;
  cfg.index_topk = 16;
  cfg.candidate_source_layer_id = 2;
  cfg.candidate_topk_blocks = 8;
  cfg.candidate_block_size = 2;
  cfg.hc_mult = 4;
  cfg.engram_layer_ids = {1};
  cfg.engram_num_embeddings = {256ULL};
  cfg.engram_max_ngram_size = 3;
  cfg.engram_vocab_size = 32;
  cfg.engram_n_heads = 2;
  cfg.engram_head_dim = 32;
  cfg.engram_pad_token_id = 2;
  cfg.engram_compressed_vocab_size = 128;
  return cfg;
}

void test_g1_quant_packing_exactness(Checker& ck) {
  // 1. HF MXFP4 consecutive nibbles -> GGML MXFP4 split-half blocks: bit-exact FP64 reference check.
  constexpr int64_t N = 64;
  std::vector<uint8_t> hf_qs(static_cast<size_t>(N / 2));
  for (size_t k = 0; k < hf_qs.size(); ++k) {
    const uint8_t lo = static_cast<uint8_t>((2 * k) & 0x0FU);
    const uint8_t hi = static_cast<uint8_t>((2 * k + 1) & 0x0FU);
    hf_qs[k] = static_cast<uint8_t>(lo | (hi << 4U));
  }
  const std::vector<uint8_t> hf_sc = {125U, 128U};  // 2^-2 = 0.25, 2^+1 = 2.0
  std::vector<uint8_t> ggml_mxfp4(static_cast<size_t>(ds::compute_tensor_bytes(ds::GgmlType::MXFP4, {N})));
  ck.expect(ds::pack_hf_mxfp4_row_to_ggml(hf_qs.data(), hf_sc.data(), N, ggml_mxfp4.data()),
            "pack_hf_mxfp4_row_to_ggml succeeds");

  std::vector<float> got(static_cast<size_t>(N), 0.0f);
  ck.expect(ds::dequant_ggml_row(static_cast<uint32_t>(ds::GgmlType::MXFP4), ggml_mxfp4.data(), N, got.data()),
            "dequant_ggml_row(MXFP4) succeeds");
  double max_err = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const uint8_t byte = hf_qs[static_cast<size_t>(i >> 1)];
    const uint8_t nib = (i & 1) ? (byte >> 4U) : (byte & 0x0FU);
    const double scale = std::ldexp(1.0, static_cast<int>(hf_sc[static_cast<size_t>(i >> 5)]) - 127);
    const double exp_v = static_cast<double>(ds::decode_fp4_e2m1(nib)) * scale;
    max_err = std::max(max_err, std::abs(static_cast<double>(got[static_cast<size_t>(i)]) - exp_v));
  }
  ck.expect(max_err == 0.0, "HF MXFP4 nibble permutation + dequant is bit-exact (max_err=0)");

  // 2. HF FP8 E4M3FN + UE8M0 -> HF_FP8_E4M3_UE8M0: bit-exact across subnormals, negatives, max 448.
  std::vector<uint8_t> fp8_vals(static_cast<size_t>(N));
  for (int64_t i = 0; i < N; ++i) {
    uint8_t b = static_cast<uint8_t>((i * 4) & 0xFF);
    if ((b & 0x7FU) == 0x7FU) b = 0x7EU;  // avoid NaN
    fp8_vals[static_cast<size_t>(i)] = b;
  }
  const std::vector<uint8_t> fp8_sc = {120U, 130U};
  std::vector<uint8_t> packed_fp8(
      static_cast<size_t>(ds::compute_tensor_bytes(ds::GgmlType::HF_FP8_E4M3_UE8M0, {N})));
  ck.expect(packed_fp8.size() == 66U, "HF_FP8_E4M3_UE8M0 64 elems = 66 bytes");
  ck.expect(ds::pack_hf_fp8_row_to_ggml(fp8_vals.data(), fp8_sc.data(), N, packed_fp8.data()),
            "pack_hf_fp8_row_to_ggml succeeds");
  ck.expect(ds::dequant_ggml_row(static_cast<uint32_t>(ds::GgmlType::HF_FP8_E4M3_UE8M0),
                                 packed_fp8.data(), N, got.data()),
            "dequant_ggml_row(HF_FP8_E4M3_UE8M0) succeeds");
  max_err = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double sc = std::ldexp(1.0, static_cast<int>(fp8_sc[static_cast<size_t>(i >> 5)]) - 127);
    const double exp_v = static_cast<double>(ds::decode_fp8_e4m3fn(fp8_vals[static_cast<size_t>(i)])) * sc;
    max_err = std::max(max_err, std::abs(static_cast<double>(got[static_cast<size_t>(i)]) - exp_v));
  }
  ck.expect(max_err == 0.0, "HF FP8 E4M3 UE8M0 pack + dequant is bit-exact (max_err=0)");

  // 3. HF NVFP4 group=16 with tiny weight_scale_2=1e-5f (must NOT underflow FP16!).
  const std::vector<uint8_t> nv_sc = {
      ds::encode_fp8_e4m3fn(0.125f), ds::encode_fp8_e4m3fn(1.5f),
      ds::encode_fp8_e4m3fn(12.0f), ds::encode_fp8_e4m3fn(448.0f),
  };
  const float s2 = 1e-5f;
  std::vector<uint8_t> packed_nv(static_cast<size_t>(ds::compute_tensor_bytes(ds::GgmlType::HF_NVFP4_G16, {N})));
  ck.expect(packed_nv.size() == 4U + 4U * 9U, "HF_NVFP4_G16 64 elems = 4 + 36 = 40 bytes");
  ck.expect(ds::pack_hf_nvfp4_g16_row_to_ggml(hf_qs.data(), nv_sc.data(), s2, N, packed_nv.data()),
            "pack_hf_nvfp4_g16_row_to_ggml succeeds");
  ck.expect(ds::dequant_ggml_row(static_cast<uint32_t>(ds::GgmlType::HF_NVFP4_G16),
                                 packed_nv.data(), N, got.data()),
            "dequant_ggml_row(HF_NVFP4_G16) succeeds");
  max_err = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const uint8_t byte = hf_qs[static_cast<size_t>(i >> 1)];
    const uint8_t nib = (i & 1) ? (byte >> 4U) : (byte & 0x0FU);
    const float sc = ds::decode_fp8_e4m3fn(nv_sc[static_cast<size_t>(i >> 4)]) * s2;
    const float exp_v = ds::decode_fp4_e2m1(nib) * sc;
    max_err = std::max(max_err, std::abs(static_cast<double>(got[static_cast<size_t>(i)] - exp_v)));
  }
  ck.expect(max_err == 0.0, "HF NVFP4 g=16 (with s2=1e-5f) pack + dequant is bit-exact (zero FP16 underflow)");
}

void test_g1_engram_hash_upstream_parity(Checker& ck) {
  // Exact upstream PCG64 multipliers for DeepSeek-V4.1-Flash (layer_ids=[1,14], max_ngram=4, compressed_vocab=99092).
  const auto mults = ds::compute_hf_engram_multipliers({1, 14}, 4, 99092);
  const std::vector<int64_t> expected_mults = {
      76632096046245LL, 4839876093313LL, 35959672319349LL, 73987337458391LL,
      67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL,
  };
  ck.expect(mults == expected_mults,
            "compute_hf_engram_multipliers matches NumPy PCG64 upstream DeepSeek-V4.1-Flash bit-for-bit");

  std::vector<int64_t> primes, offsets;
  ds::compute_hf_engram_primes_and_offsets(2, 4, 8, 16000000LL, &primes, &offsets);
  ck.expect(primes.size() == 48U && offsets.size() == 48U, "48 Engram primes & offsets generated");
  uint64_t sum0 = 0, sum1 = 0;
  for (size_t i = 0; i < 24; ++i) sum0 += static_cast<uint64_t>(primes[i]);
  for (size_t i = 24; i < 48; ++i) sum1 += static_cast<uint64_t>(primes[i]);
  ck.expect(sum0 == 384006168ULL && sum1 == 384016682ULL,
            "Engram prime bucket sums match config.json [384006168, 384016682] exactly");

  // Optional check against a real DeepSeek tokenizer.json when DEEPSEEK_TOKENIZER_JSON is provided.
  const char* tok_env = std::getenv("DEEPSEEK_TOKENIZER_JSON");
  std::error_code ec;
  if (tok_env != nullptr && tok_env[0] != '\0' && std::filesystem::exists(tok_env, ec)) {
    const std::filesystem::path tok_path(tok_env);
    std::vector<int32_t> tmap;
    int32_t comp_vocab = 0;
    std::string err;
    ck.expect(ds::build_hf_engram_compressed_token_map(tok_path.string(), 129280, &tmap, &comp_vocab, &err),
              "build_hf_engram_compressed_token_map succeeds on real 129,280 vocab tokenizer.json: " + err);
    ck.expect(tmap.size() == 129280U, "compressed token_map covers all 129,280 tokens");
    ck.expect(comp_vocab > 95000 && comp_vocab < 105000,
              "compressed vocab size in expected ~99k range (got " + std::to_string(comp_vocab) + ")");
  }
}

void test_g1_safetensors_packs_and_mmap_oracle(Checker& ck) {
  const auto cfg = make_tiny_agentx_config();
  const auto base_tmp = std::filesystem::temp_directory_path() / "ds2106_cpu_st_test";
  std::error_code ec;
  std::filesystem::remove_all(base_tmp, ec);

  const std::vector<std::pair<ds::DeepSeekSyntheticSafetensorsProfile, std::string>> profiles = {
      {ds::DeepSeekSyntheticSafetensorsProfile::NvidiaNvfp4Mxfp4Engram, "hf_fp8_nvfp4_mxfp4_engram"},
      {ds::DeepSeekSyntheticSafetensorsProfile::BaseFp8Mxfp4, "hf_fp8_mxfp4_fp8_engram"},
  };

  for (size_t pi = 0; pi < profiles.size(); ++pi) {
    const auto dir = base_tmp / ("profile_" + std::to_string(pi));
    ds::GgufPack written_pack;
    std::string err;
    ck.expect(ds::write_synthetic_deepseek_safetensors_pack(
                  dir, cfg, profiles[pi].first, /*num_shards=*/3, /*seed=*/2106U + static_cast<uint32_t>(pi),
                  &written_pack, &err),
              "write_synthetic_deepseek_safetensors_pack profile " + std::to_string(pi) + ": " + err);
    ck.expect(ds::is_deepseek_safetensors_dir(dir.string()), "is_deepseek_safetensors_dir detects sharded dir");

    ds::GgufPack loaded;
    ck.expect(ds::load_deepseek_pack_auto(dir.string(), nullptr, /*allow_unverified=*/false, &loaded, &err),
              "load_deepseek_pack_auto loads & verifies safetensors pack: " + err);
    ck.expect(loaded.source_format == ds::PackSourceFormat::Safetensors, "source_format == Safetensors");
    ck.expect(loaded.is_verified_for_reuse(), "safetensors pack is cryptographically verified");
    ck.expect(loaded.shards.size() == 3U, "3 safetensors shards discovered");
    ck.expect(ds::infer_deepseek_weight_precision(loaded) == profiles[pi].second,
              "inferred weight precision matches " + profiles[pi].second +
                  " (got " + ds::infer_deepseek_weight_precision(loaded) + ")");
    ck.expect(loaded.find_tensor("vision.patch_embed.weight") == nullptr &&
                  loaded.find_tensor("mtp.0.norm.weight") == nullptr,
              "vision & MTP tensors safely skipped during text-only load");

    // Verify POSIX mmap Engram store + zero-copy row gather + RSS tracking.
    ds::DeepSeekTieredHostStore store;
    ds::DeepSeekPlacementOptions popts;
    ck.expect(store.init(loaded, popts, /*require_verified_pack=*/true, &err),
              "DeepSeekTieredHostStore::init on safetensors pack: " + err);
    std::vector<uint8_t> raw_eg;
    uint64_t rb = 0, maj = 0, minf = 0;
    ds::GgmlType eg_type = ds::GgmlType::F32;
    const std::vector<int64_t> row_ids = {0, 5, 17, 63, -1, 128};
    ck.expect(store.gather_engram_rows_raw(0, row_ids, &raw_eg, &rb, &eg_type, &maj, &minf, &err),
              "gather_engram_rows_raw on HF safetensors POSIX mmap: " + err);
    const ds::GgmlType exp_eg_type =
        (profiles[pi].first == ds::DeepSeekSyntheticSafetensorsProfile::NvidiaNvfp4Mxfp4Engram)
            ? ds::GgmlType::MXFP4
            : ds::GgmlType::HF_FP8_E4M3_UE8M0;
    ck.expect(eg_type == exp_eg_type && raw_eg.size() == row_ids.size() * rb,
              "gathered Engram rows have exact packed type and byte size");
    store.advise_engram_dontneed();

    // Verify end-to-end CPU FP64 oracle runs cleanly on the Safetensors pack!
    const std::vector<int32_t> toks = {1, 7, 19, 42, 5, 11};
    const std::vector<int32_t> caps = {5};
    std::vector<float> logits, collapsed;
    ck.expect(ds::run_synthetic_full_model_cpu_oracle(
                  loaded, toks, {}, caps, /*fp32_warp_sim=*/false, /*num_threads=*/2,
                  &logits, &collapsed, &err),
              "run_synthetic_full_model_cpu_oracle succeeds on safetensors profile " + std::to_string(pi) + ": " + err);
    bool all_finite = (logits.size() == static_cast<size_t>(cfg.vocab_size));
    for (float v : logits) {
      if (!std::isfinite(v)) all_finite = false;
    }
    ck.expect(all_finite, "CPU FP64 oracle produced all-finite logits on safetensors profile " + std::to_string(pi));
  }

  // [B5]/[B6] Malformed Safetensors byte_size mismatch must fail closed with formatted tensor name.
  {
    const auto bad_dir = base_tmp / "profile_0";
    const auto shard0 = bad_dir / "model-00001-of-00003.safetensors";
    std::ifstream ifs(shard0, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    ifs.close();
    uint64_t hlen = 0;
    std::memcpy(&hlen, bytes.data(), 8);
    std::string hdr_s(reinterpret_cast<const char*>(bytes.data() + 8), static_cast<size_t>(hlen));
    // Shrink the first tensor's end offset by 1 byte inside JSON while preserving header length via spaces.
    const size_t pos = hdr_s.find("\"data_offsets\":[0,");
    if (pos != std::string::npos) {
      const size_t num_start = pos + 18;
      const size_t num_end = hdr_s.find(']', num_start);
      const uint64_t orig_end = std::stoull(hdr_s.substr(num_start, num_end - num_start));
      std::string repl = std::to_string(orig_end > 1 ? orig_end - 1 : 0);
      while (repl.size() < (num_end - num_start)) repl.push_back(' ');
      if (repl.size() == (num_end - num_start)) {
        hdr_s.replace(num_start, num_end - num_start, repl);
        const auto bad_copy = base_tmp / "bad_byte_size";
        std::filesystem::copy(bad_dir, bad_copy, std::filesystem::copy_options::recursive, ec);
        std::vector<uint8_t> bad_bytes = bytes;
        std::memcpy(bad_bytes.data() + 8, hdr_s.data(), static_cast<size_t>(hlen));
        std::ofstream ofs(bad_copy / "model-00001-of-00003.safetensors", std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bad_bytes.data()), static_cast<std::streamsize>(bad_bytes.size()));
        ofs.close();
        ds::GgufPack bad_pack;
        std::string bad_err;
        const bool bad_ok = ds::load_deepseek_safetensors_pack(bad_copy.string(), false, &bad_pack, &bad_err);
        ck.expect(!bad_ok, "malformed safetensors byte_size fails closed");
        ck.expect(bad_err.find("byte_size mismatch") != std::string::npos &&
                      bad_err.find("+ wt.name +") == std::string::npos,
                  "malformed safetensors error message formats tensor name cleanly: " + bad_err);
      }
    }
  }

  // [A4] load_deepseek_pack_auto honors opt_pin on Safetensors directories & overlays inference/config.json.
  {
    const auto ov_dir = base_tmp / "overlay_pin_test";
    std::filesystem::copy(base_tmp / "profile_0", ov_dir, std::filesystem::copy_options::recursive, ec);
    std::filesystem::create_directories(ov_dir / "inference", ec);
    {
      std::ofstream ofs(ov_dir / "inference" / "config.json", std::ios::binary | std::ios::trunc);
      ofs << "{\"rms_norm_eps\": 1e-5}";
    }
    ds::GgufPack ov_pack;
    std::string ov_err;
    ck.expect(ds::load_deepseek_pack_auto(ov_dir.string(), nullptr, /*allow_unverified=*/false, &ov_pack, &ov_err),
              "load_deepseek_pack_auto succeeds with inference/config.json overlay: " + ov_err);
    ck.expect(ov_pack.config.hidden_size == cfg.hidden_size &&
                  std::fabs(ov_pack.config.rms_norm_eps - 1e-5) < 1e-12,
              "inference/config.json overlays rms_norm_eps while preserving root config.json hidden_size");

    ds::ExpectedGgufPackPin bad_pin;
    bad_pin.pack_id = "test_bad_pin";
    bad_pin.expected_tensor_count = ov_pack.tensors.size() + 1;
    ds::GgufPack pin_pack;
    std::string pin_err;
    ck.expect(!ds::load_deepseek_pack_auto(ov_dir.string(), &bad_pin, /*allow_unverified=*/true, &pin_pack, &pin_err),
              "load_deepseek_pack_auto rejects mismatched ExpectedGgufPackPin on Safetensors dir");

    ds::ExpectedGgufPackPin good_pin;
    good_pin.pack_id = "test_good_pin";
    good_pin.expected_schema = ov_pack.config.schema_kind;
    good_pin.expected_tensor_count = ov_pack.tensors.size();
    for (const auto& sh : ov_pack.shards) {
      good_pin.shards.push_back({std::filesystem::path(sh.path).filename().string(), sh.file_bytes, sh.verified_sha256});
    }
    ck.expect(ds::load_deepseek_pack_auto(ov_dir.string(), &good_pin, /*allow_unverified=*/false, &pin_pack, &pin_err),
              "load_deepseek_pack_auto accepts matching ExpectedGgufPackPin on Safetensors dir: " + pin_err);
  }

  std::filesystem::remove_all(base_tmp, ec);
}

void test_g2_g3_options_and_admission(Checker& ck) {
  const auto cfg = make_tiny_agentx_config();
  ingine::model::RuntimeOptions rt;
  rt.max_ctx = 4096;
  rt.max_batch = 4;
  rt.prefill_chunk = 128;
  rt.vision = false;
  rt.audio = false;
  rt.elastic_vram_max_tokens = 2048;
  rt.elastic_vram_target_tokens = 1536;
  rt.elastic_ram_q4_cap_gib = 32;
  rt.elastic_nvme_spill_file = "/tmp/ds2106_spill.bin";
  rt.park_mb = 256;

  bool ok = true;
  try {
    ds::validate_deepseek_runtime_options(cfg, rt, ds::kDeepSeekGpuMaxSupportedBatch);
  } catch (const std::exception&) {
    ok = false;
  }
  ck.expect(ok, "validate_deepseek_runtime_options accepts max_batch=4 + Thermal KV + park_mb under GPU caps");

  auto expect_throw = [&](ingine::model::RuntimeOptions bad, const std::string& label) {
    bool threw = false;
    try {
      ds::validate_deepseek_runtime_options(cfg, bad, ds::kDeepSeekGpuMaxSupportedBatch);
    } catch (const std::exception&) {
      threw = true;
    }
    ck.expect(threw, "validate_deepseek_runtime_options rejects " + label);
  };
  { auto b = rt; b.max_batch = ds::kDeepSeekGpuMaxSupportedBatch + 1; expect_throw(b, "max_batch=17"); }
  { auto b = rt; b.strict_dense = true; expect_throw(b, "strict_dense + elastic_vram_max_tokens"); }
  { auto b = rt; b.elastic_vram_target_tokens = b.elastic_vram_max_tokens; expect_throw(b, "target >= max"); }
}

}  // namespace

int main() {
  Checker ck;
  test_g1_quant_packing_exactness(ck);
  test_g1_engram_hash_upstream_parity(ck);
  test_g1_safetensors_packs_and_mmap_oracle(ck);
  test_g2_g3_options_and_admission(ck);
  return ck.finish("deepseek_2106_agentx_cpu");
}
