#include "glm5/glm5_backend.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_parked_cache.h"
#include "glm5/glm5_safetensors.h"
#include "ingine/model_backend.h"
#include "ingine/thermal_kv_multi.h"

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ingine::glm5;
using namespace ingine::model;
using namespace ingine::thermal_multi;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

template <typename Fn>
void expect_throw(Fn&& fn, const std::string& msg) {
  ++g_checks;
  try {
    fn();
    ++g_failures;
    std::cerr << "FAIL (expected throw): " << msg << "\n";
  } catch (const std::exception&) {
  }
}

struct StTensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::byte> bytes;
};

void write_safetensors_file(const std::filesystem::path& path, const std::vector<StTensorSpec>& tensors) {
  nlohmann::json hdr = nlohmann::json::object();
  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    hdr[t.name] = {
        {"dtype", t.dtype},
        {"shape", t.shape},
        {"data_offsets", nlohmann::json::array({offset, offset + t.bytes.size()})},
    };
    offset += t.bytes.size();
  }
  const std::string hdr_str = hdr.dump();
  const std::uint64_t hdr_len = hdr_str.size();
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path.string());
  out.write(reinterpret_cast<const char*>(&hdr_len), 8);
  out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& t : tensors) {
    if (!t.bytes.empty()) {
      out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
  }
  out.flush();
}

std::vector<std::byte> to_bytes_f32(const std::vector<float>& v) {
  std::vector<std::byte> out(v.size() * sizeof(float));
  if (!v.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

std::vector<std::byte> to_bytes_bf16(const std::vector<float>& v) {
  std::vector<std::uint16_t> u(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) u[i] = glm5_f32_to_bf16_bits(v[i]);
  std::vector<std::byte> out(u.size() * sizeof(std::uint16_t));
  if (!u.empty()) std::memcpy(out.data(), u.data(), out.size());
  return out;
}

std::vector<float> rand_f32(std::mt19937& rng, std::size_t n, float scale = 0.25f) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

void add_nvfp4_proj_tensors(std::vector<StTensorSpec>& dst, const std::string& prefix, int out_dim, int in_dim,
                            std::mt19937& rng) {
  const auto w_f32 = rand_f32(rng, static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim), 0.35f);
  const auto bundle = glm5_nvfp4_quantize_bundle_cpu(w_f32, out_dim, in_dim, 1.0f);
  Glm5Nvfp4BundleHeader hdr{};
  std::memcpy(&hdr, bundle.data(), sizeof(hdr));
  const std::size_t w_bytes = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim / 2);
  const std::size_t s_bytes = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim / 16);

  std::vector<std::byte> packed(bundle.begin() + sizeof(hdr), bundle.begin() + sizeof(hdr) + w_bytes);
  std::vector<std::byte> scales(bundle.begin() + static_cast<std::ptrdiff_t>(hdr.scales_offset),
                                bundle.begin() + static_cast<std::ptrdiff_t>(hdr.scales_offset + s_bytes));

  dst.push_back(StTensorSpec{prefix + ".weight", "U8",
                             {static_cast<std::uint64_t>(out_dim), static_cast<std::uint64_t>(in_dim / 2)},
                             std::move(packed)});
  dst.push_back(StTensorSpec{prefix + ".weight_scale", "F8_E4M3",
                             {static_cast<std::uint64_t>(out_dim), static_cast<std::uint64_t>(in_dim / 16)},
                             std::move(scales)});
  dst.push_back(StTensorSpec{prefix + ".weight_scale_2", "F32", {1}, to_bytes_f32({hdr.weight_scale_2})});
  dst.push_back(StTensorSpec{prefix + ".input_scale", "F32", {1}, to_bytes_f32({1.0f})});
}

void test_thermal_geometry_and_roundtrip() {
  const ThermalKvGeometry g = ThermalKvGeometry::glm53_flash();
  g.validate();
  check(g.model_family == "glm_flash", "glm53_flash family name");
  check(g.num_full_layers == 11, "glm53_flash 11 DSA layers");
  check(g.num_q_heads == 64, "glm53_flash 64 Q heads");
  check(g.num_kv_heads == 1, "glm53_flash 1 MLA latent KV head");
  check(g.head_dim == 512, "glm53_flash head_dim=512");
  check(g.rotary_dim == 0, "glm53_flash NoPE rotary_dim=0");
  check(g.aux_idx_dim == 256, "glm53_flash aux_idx_dim=256 (ik||ig)");
  check(g.mla_shared_kv, "glm53_flash mla_shared_kv=true");
  check(g.hadamard_h256_kv, "glm53_flash hadamard_h256_kv=true");
  check(g.o1_recurrent_state_bytes == 152633344ull, "glm53_flash O(1) KDA recurrent bytes");

  // Round-trip pack + rehydrate on synthetic GLM config (2 DSA layers, kv_lora_rank=256, idx_key_dim=64).
  Glm5Config cfg;
  cfg.source_format = "hf";
  cfg.n_embd = 64;
  cfg.n_layers = 4;
  cfg.n_head = 4;
  cfg.vocab_size = 64;
  cfg.max_position_embeddings = 1024;
  cfg.q_lora_rank = 32;
  cfg.kv_lora_rank = 256;
  cfg.qk_nope_head_dim = 16;
  cfg.qk_rope_head_dim = 0;
  cfg.v_head_dim = 16;
  cfg.mla_use_nope = true;
  cfg.kda_num_heads = 4;
  cfg.kda_head_dim = 16;
  cfg.ssm_d_conv = 4;
  cfg.n_head_kv_per_layer = {0, 4, 0, 4};
  cfg.n_layer_dense_lead = 1;
  cfg.n_ff = 128;
  cfg.n_expert = 4;
  cfg.n_expert_used = 2;
  cfg.n_expert_shared = 1;
  cfg.n_ff_exp_per_layer = {32, 32, 32, 32};
  cfg.idx_n_head = 2;
  cfg.idx_key_dim = 64;
  cfg.idx_top_k = 16;
  cfg.idx_kpool = 4;
  cfg.idx_full_per_layer = {true, true, true, true};
  cfg.hc_mult = 2;
  cfg.validate();

  ThermalKvGeometry tg = glm5_build_thermal_geometry(cfg);
  tg.micro_page_tokens = 16;
  tg.sub_block_tokens = 16;
  tg.validate();
  check(tg.num_full_layers == 2 && tg.head_dim == 256 && tg.aux_idx_dim == 128 && tg.hadamard_h256_kv,
        "glm5_build_thermal_geometry matches synthetic config");

  DeepMetalMultiStore store(tg, 64ull << 20);
  std::mt19937 rng(42);
  const int n_tok = 16;
  std::vector<std::vector<float>> c_kv(2), ik(2), ig(2);
  for (int d = 0; d < 2; ++d) {
    c_kv[static_cast<std::size_t>(d)] = rand_f32(rng, static_cast<std::size_t>(n_tok) * 256, 1.0f);
    ik[static_cast<std::size_t>(d)] = rand_f32(rng, static_cast<std::size_t>(n_tok) * 64, 1.0f);
    ig[static_cast<std::size_t>(d)] = rand_f32(rng, static_cast<std::size_t>(n_tok) * 64, 1.0f);
  }
  const int pid = glm5_pack_dsa_micro_page_to_thermal(store, cfg, 16, n_tok, c_kv, ik, ig, 2.5);
  check(pid == 0, "thermal pack returns page_id 0");
  check(store.used_ram_bytes() > 0, "thermal store accounts packed bytes");

  std::vector<std::vector<float>> out_ckv, out_ik, out_ig;
  check(glm5_rehydrate_dsa_micro_page_from_thermal(store, cfg, pid, out_ckv, out_ik, out_ig),
        "thermal rehydrate succeeds");
  auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
      na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
      nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / std::sqrt(std::max(1e-18, na * nb));
  };
  check(cosine_sim(c_kv[0], out_ckv[0]) > 0.985, "thermal Q4_0+H256 c_kv cosine > 0.985");
  check(cosine_sim(ik[1], out_ik[1]) > 0.985, "thermal Q4_0 ik cosine > 0.985");
  check(cosine_sim(ig[1], out_ig[1]) > 0.985, "thermal Q4_0 ig cosine > 0.985");
}

void test_parked_cache_2tier_lru_and_isolation() {
  BackendStateIdentity id_a;
  id_a.family = ModelFamily::GlmFlash;
  id_a.backend_name = "glm5-cuda";
  id_a.checkpoint.format = CheckpointFormat::Safetensors;
  id_a.checkpoint.verification_level = VerificationLevel::PinnedVerified;
  id_a.checkpoint.model_id = "glm-5.3-flash-nvfp4";
  id_a.checkpoint.schema_variant = "glm5_next_safetensors_v1";
  id_a.checkpoint.shard_count = 2;
  id_a.checkpoint.shard_set_sha256.fill(0x11u);
  id_a.checkpoint.weight_manifest_sha256.fill(0x22u);
  id_a.checkpoint.weight_manifest_verified = true;
  id_a.checkpoint.shard_digests_verified = true;
  id_a.state_layout_id = "glm5_kda_f32_dsa_fp8_v1";
  id_a.act_dtype = ActivationDtype::Fp32;
  id_a.numeric_abi = "glm5_test";
  id_a.weight_precision = "nvfp4";
  id_a.kv_format = "fp8_e4m3";
  id_a.kv_cache_mode = "kda_f32_dsa_fp8_e4m3";
  id_a.gear = "dense";
  id_a.max_ctx = 4096;
  id_a.prefill_chunk = 256;
  id_a.cache_namespace = "tenant_a";
  id_a.family_state_fingerprint = "fp_v1";
  check(id_a.is_reusable_with(id_a), "test identity is self-reusable");

  BackendStateIdentity id_b = id_a;
  id_b.cache_namespace = "tenant_b";

  // VRAM holds 2 entries (2048 B), Host holds 4 entries (4096 B).
  Glm5ParkedCache cache(2048, 4096, make_cpu_glm5_parked_allocator());

  auto make_entry = [&](const BackendStateIdentity& id, std::vector<std::int32_t> toks, bool is_root,
                        std::uint8_t fill_byte) {
    void* ptr = cache.reserve_vram_buffer(1024);
    bool in_vram = (ptr != nullptr);
    if (!in_vram) ptr = cache.reserve_host_buffer(1024);
    check(ptr != nullptr, "parked cache reserved buffer");
    std::memset(ptr, fill_byte, 1024);
    Glm5ParkedEntry e;
    e.identity = id;
    e.tokens = std::move(toks);
    e.payload_ptr = ptr;
    e.payload_bytes = 1024;
    e.in_vram = in_vram;
    e.is_root = is_root;
    check(cache.commit_entry(std::move(e)), "parked cache committed entry");
  };

  // Park shared root (pinned), plus 3 distinct conversations exceeding VRAM budget -> LRU demotes to Host!
  make_entry(id_a, {1, 2, 3, 4}, /*is_root=*/true, 0xA0);
  make_entry(id_a, {1, 2, 3, 4, 10, 11}, false, 0xA1);
  make_entry(id_a, {1, 2, 3, 4, 20, 21}, false, 0xA2);
  make_entry(id_a, {1, 2, 3, 4, 30, 31}, false, 0xA3);

  const auto st = cache.stats();
  check(st.vram_entries == 2, "VRAM holds 2 entries at cap");
  check(st.host_entries == 2, "Host tier received 2 demoted entries");
  check(st.host_demotions >= 2, "host_demotions >= 2");
  check(st.root_entries == 1, "pinned root retained");

  // Lookup conv 1 (demoted to Host RAM) still hits full 6-token prefix!
  const std::vector<std::int32_t> q1 = {1, 2, 3, 4, 10, 11, 99};
  const auto r1 = cache.lookup_longest_prefix(id_a, q1, q1.size() - 1);
  check(r1.entry != nullptr && r1.matched_tokens == 6 && !r1.entry->in_vram,
        "demoted conv 1 hits full 6-token prefix from Tier-1 Host RAM");

  // Lookup conv 3 (still in VRAM) hits full 6-token prefix from Tier-0 VRAM!
  const std::vector<std::int32_t> q3 = {1, 2, 3, 4, 30, 31, 88};
  const auto r3 = cache.lookup_longest_prefix(id_a, q3, q3.size() - 1);
  check(r3.entry != nullptr && r3.matched_tokens == 6 && r3.entry->in_vram,
        "hot conv 3 hits full 6-token prefix from Tier-0 VRAM");

  // Lookup unrelated conv 4 hits pinned root (4 tokens) and NEVER wipes conv 1..3!
  const std::vector<std::int32_t> q4 = {1, 2, 3, 4, 40, 41};
  const auto r4 = cache.lookup_longest_prefix(id_a, q4, q4.size() - 1);
  check(r4.entry != nullptr && r4.matched_tokens == 4 && r4.entry->is_root,
        "new conv 4 hits pinned root without wiping unrelated convs");

  // Tenant isolation: id_b with identical tokens MUST miss!
  const auto rb = cache.lookup_longest_prefix(id_b, q3, q3.size() - 1);
  check(rb.entry == nullptr && rb.matched_tokens == 0, "tenant_b namespace isolation miss");

  // Explicit VRAM eviction demotes remaining VRAM entries to Host RAM.
  const std::size_t freed = cache.evict_vram(2048, true, true);
  check(freed == 2048 && cache.stats().vram_entries == 0 && cache.stats().host_entries == 4,
        "evict_vram frees Tier-0 VRAM and demotes to Tier-1 Host RAM");
}

void test_backend_phase2_options_and_caps() {
  Glm5Config cfg;
  cfg.source_format = "hf";
  cfg.n_embd = 4096;
  cfg.n_layers = 45;
  cfg.n_head = 64;
  cfg.vocab_size = 154880;
  cfg.max_position_embeddings = 1048576;
  cfg.n_head_kv_per_layer.assign(45, 0);
  for (int il = 3; il < 45; il += 4) cfg.n_head_kv_per_layer[static_cast<std::size_t>(il)] = 64;
  cfg.n_ff_exp_per_layer.assign(45, 2048);
  cfg.idx_full_per_layer.assign(45, true);
  cfg.validate();

  // Phase 1 strict defaults preserved (enable_phase2_tier_and_park=false).
  {
    RuntimeOptions rt;
    rt.max_ctx = 4096;
    rt.max_batch = 4;
    expect_throw([&] { validate_glm5_runtime_options(cfg, rt, false); }, "Phase 1 still rejects max_batch=4");
    rt.max_batch = 1;
    rt.kv_q4 = true;
    expect_throw([&] { validate_glm5_runtime_options(cfg, rt, false); }, "Phase 1 still rejects kv_q4");
  }

  // Phase 2+ accepts max_batch=4, kv_fp8, kv_q4 Thermal KV, and --park-mb / --park-host-mb.
  {
    RuntimeOptions rt;
    rt.max_ctx = 524288;
    rt.max_batch = 4;
    rt.kv_fp8 = true;
    rt.park_mb = 4096;
    rt.park_host_mb = 16384;
    validate_glm5_runtime_options(cfg, rt, true);
    check(glm5_resolve_kv_cache_mode(cfg, rt, true) == "kda_f32_dsa_fp8_e4m3", "rt.kv_fp8 resolves to fp8_e4m3 mode");
    check(!glm5_should_enable_thermal(cfg, rt), "dense fp8 without kv_q4/elastic caps does not enable thermal");

    rt.kv_q4 = true;
    rt.elastic_vram_max_tokens = 65536;
    rt.elastic_vram_target_tokens = 49152;
    validate_glm5_runtime_options(cfg, rt, true);
    check(glm5_should_enable_thermal(cfg, rt), "kv_q4 enables thermal KV");
    check(glm5_resolve_kv_cache_mode(cfg, rt, true) == "kda_f32_dsa_thermal_q4", "kv_q4 resolves to thermal_q4 mode");

    const auto caps = glm5_flash_capabilities(cfg, 4, true);
    check(caps.supports_continuous_batching && caps.max_supported_batch == 4, "Phase 2+ B=4 caps");
    check(caps.supports_host_park && caps.supports_tiered_residency, "Phase 2+ host park & tiered caps");
  }

  // Phase 2+ fail-closed checks on invalid combinations.
  {
    RuntimeOptions rt;
    rt.max_ctx = 4096;
    rt.max_batch = 33;
    expect_throw([&] { validate_glm5_runtime_options(cfg, rt, true); }, "Phase 2+ rejects max_batch > 32");
    rt.max_batch = 4;
    rt.kv_q4 = true;
    rt.strict_dense = true;
    expect_throw([&] { validate_glm5_runtime_options(cfg, rt, true); }, "Phase 2+ rejects strict_dense + kv_q4");
    rt.strict_dense = false;
    rt.elastic_vram_max_tokens = 8192;
    rt.elastic_vram_target_tokens = 8192;
    expect_throw([&] { validate_glm5_runtime_options(cfg, rt, true); },
                 "Phase 2+ rejects elastic_vram_target >= elastic_vram_max");
    rt.elastic_vram_target_tokens = 4096;
    rt.elastic_nvme_spill_file = "/tmp/unsupported_spill.bin";
    expect_throw([&] { validate_glm5_runtime_options(cfg, rt, true); }, "Phase 2+ rejects elastic_nvme_spill_file");
  }
}

void test_nvfp4_codecs_and_synthetic_safetensors() {
  // Exact IEEE E2M1 table verification.
  constexpr float kExpectedE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  for (int i = 0; i < 16; ++i) {
    const float got = glm5_decode_e2m1_nibble(static_cast<std::uint8_t>(i));
    check(got == kExpectedE2M1[i] && std::signbit(got) == std::signbit(kExpectedE2M1[i]),
          "E2M1 nibble " + std::to_string(i));
  }
  check(glm5_decode_e4m3fn_byte(0x00u) == 0.0f, "E4M3FN zero");
  check(std::fabs(glm5_decode_e4m3fn_byte(0x38u) - 1.0f) < 1e-6f, "E4M3FN 1.0");
  check(std::fabs(glm5_decode_e4m3fn_byte(0x7Eu) - 448.0f) < 1e-3f, "E4M3FN max 448.0");
  check(std::isnan(glm5_decode_e4m3fn_byte(0x7Fu)), "E4M3FN NaN");

  // Bundle quantize/dequantize accuracy test.
  std::mt19937 rng(20261201);
  const int N = 32, K = 64;
  const auto w_orig = rand_f32(rng, static_cast<std::size_t>(N) * K, 1.5f);
  const auto bundle = glm5_nvfp4_quantize_bundle_cpu(w_orig, N, K, 1.0f);
  check(bundle.size() == glm5_nvfp4_bundle_bytes(N, K), "NVFP4 bundle exact byte size");
  const auto w_dq = glm5_nvfp4_dequant_bundle_cpu(bundle);
  double err2 = 0.0, ref2 = 0.0;
  for (std::size_t i = 0; i < w_orig.size(); ++i) {
    const double d = static_cast<double>(w_orig[i]) - static_cast<double>(w_dq[i]);
    err2 += d * d;
    ref2 += static_cast<double>(w_orig[i]) * static_cast<double>(w_orig[i]);
  }
  const double rel_l2 = std::sqrt(err2 / std::max(1e-18, ref2));
  check(rel_l2 < 0.12, "NVFP4 group-16 quant/dequant rel L2 < 0.12 (got " + std::to_string(rel_l2) + ")");

  // Exact E2M1 representable values round-trip with 0.0 error.
  std::vector<float> exact_e2m1(static_cast<std::size_t>(N) * K);
  for (std::size_t i = 0; i < exact_e2m1.size(); ++i) exact_e2m1[i] = kExpectedE2M1[i % 16];
  const auto exact_bundle = glm5_nvfp4_quantize_bundle_cpu(exact_e2m1, N, K, 1.0f);
  const auto exact_dq = glm5_nvfp4_dequant_bundle_cpu(exact_bundle);
  float exact_max_err = 0.0f;
  for (std::size_t i = 0; i < exact_e2m1.size(); ++i) {
    exact_max_err = std::max(exact_max_err, std::fabs(exact_e2m1[i] - exact_dq[i]));
  }
  check(exact_max_err < 1e-5f, "NVFP4 exact representable values round-trip err=" + std::to_string(exact_max_err));

  // Build synthetic multi-shard ModelOpt NVFP4 GLM-5.3 Safetensors checkpoint directory.
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / ("glm5_nvfp4_cpu_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  struct Cleanup {
    std::filesystem::path p;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } cleanup{tmp_dir};

  const int H = 32, V = 48, hc = 2, hc_mix = hc * hc + 2 * hc;
  const int nh = 2, dk = 16, d_inner = nh * dk, d_conv = 4;
  const int q_lora = 16, kv_lora = 32, mk = 16, mv = 16;
  const int idx_h = 2, idx_d = 16, idx_kpool = 4;
  const int n_ff = 64, ff_exp = 32, n_exp = 4, k_used = 2, n_sh = 1;

  nlohmann::json cfg_json = {
      {"architectures", {"Glm5NextForConditionalGeneration"}},
      {"model_type", "glm5_next"},
      {"text_config",
       {
           {"model_type", "glm5_next_text"},
           {"hidden_size", H},
           {"num_hidden_layers", 4},
           {"num_attention_heads", nh},
           {"num_key_value_heads", nh},
           {"vocab_size", V},
           {"max_position_embeddings", 256},
           {"rms_norm_eps", 1e-5},
           {"layer_norm_eps", 1e-5},
           {"q_lora_rank", q_lora},
           {"kv_lora_rank", kv_lora},
           {"qk_nope_head_dim", mk},
           {"qk_rope_head_dim", 0},
           {"v_head_dim", mv},
           {"mla_use_nope", true},
           {"linear_attn_config",
            {{"num_heads", nh}, {"head_dim", dk}, {"short_conv_kernel_size", d_conv}, {"gate_lower_bound", -5.0}}},
           {"layer_types", {"linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention"}},
           {"mlp_layer_types", {"dense", "dense", "sparse", "sparse"}},
           {"first_k_dense_replace", 2},
           {"intermediate_size", n_ff},
           {"moe_intermediate_size", ff_exp},
           {"n_routed_experts", n_exp},
           {"num_experts_per_tok", k_used},
           {"n_shared_experts", n_sh},
           {"routed_scaling_factor", 2.5},
           {"norm_topk_prob", true},
           {"scoring_func", "sigmoid"},
           {"topk_method", "noaux_tc"},
           {"swiglu_limit", 10.0},
           {"index_n_heads", idx_h},
           {"index_head_dim", idx_d},
           {"index_topk", 16},
           {"index_kpool", idx_kpool},
           {"index_kpool_always_select_tail", true},
           {"indexer_types", {"full", "full", "full", "full"}},
           {"mhc", true},
           {"hc_mult", hc},
           {"hc_sinkhorn_iters", 4},
           {"hc_eps", 1e-6},
           {"num_nextn_predict_layers", 0},
       }},
  };
  {
    std::ofstream f(tmp_dir / "config.json");
    f << cfg_json.dump(2);
  }
  {
    nlohmann::json qj = {{"producer", {{"name", "modelopt"}}},
                         {"quantization", {{"quant_algo", "NVFP4"}, {"group_size", 16}}}};
    std::ofstream f(tmp_dir / "hf_quant_config.json");
    f << qj.dump(2);
  }

  const std::string pfx = "model.language_model.";
  std::vector<StTensorSpec> shard1;
  std::vector<StTensorSpec> shard2;

  auto add_bf16 = [&](std::vector<StTensorSpec>& dst, const std::string& name, std::vector<std::uint64_t> shape) {
    std::size_t n = 1;
    for (auto d : shape) n *= d;
    dst.push_back(StTensorSpec{name, "BF16", std::move(shape), to_bytes_bf16(rand_f32(rng, n))});
  };
  auto add_f32 = [&](std::vector<StTensorSpec>& dst, const std::string& name, std::vector<std::uint64_t> shape,
                     std::vector<float> vals) {
    dst.push_back(StTensorSpec{name, "F32", std::move(shape), to_bytes_f32(vals)});
  };

  add_bf16(shard1, pfx + "embed_tokens.weight", {V, H});
  add_bf16(shard1, pfx + "norm.weight", {H});
  add_bf16(shard1, "lm_head.weight", {V, H});

  const std::vector<float> expected_a_log_l0 = {0.25f, -0.5f};
  std::vector<float> fused_kv_b_l3(static_cast<std::size_t>(nh) * (mk + mv) * kv_lora);
  for (std::size_t i = 0; i < fused_kv_b_l3.size(); ++i) {
    fused_kv_b_l3[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.0625f;
  }

  for (int il = 0; il < 4; ++il) {
    const std::string lp = pfx + "layers." + std::to_string(il) + ".";
    add_bf16(shard1, lp + "input_layernorm.weight", {H});
    add_bf16(shard1, lp + "post_attention_layernorm.weight", {H});
    add_bf16(shard1, lp + "hc_attn_fn", {static_cast<std::uint64_t>(hc_mix), static_cast<std::uint64_t>(hc * H)});
    add_f32(shard1, lp + "hc_attn_base", {static_cast<std::uint64_t>(hc_mix)}, rand_f32(rng, hc_mix, 0.1f));
    add_f32(shard1, lp + "hc_attn_scale", {3}, {0.1f, 0.1f, 0.1f});
    add_bf16(shard1, lp + "hc_ffn_fn", {static_cast<std::uint64_t>(hc_mix), static_cast<std::uint64_t>(hc * H)});
    add_f32(shard1, lp + "hc_ffn_base", {static_cast<std::uint64_t>(hc_mix)}, rand_f32(rng, hc_mix, 0.1f));
    add_f32(shard1, lp + "hc_ffn_scale", {3}, {0.1f, 0.1f, 0.1f});

    const std::string ap = lp + "self_attn.";
    if (il < 3) {
      add_bf16(shard1, ap + "q_proj.weight", {d_inner, H});
      add_bf16(shard1, ap + "k_proj.weight", {d_inner, H});
      add_bf16(shard1, ap + "v_proj.weight", {d_inner, H});
      add_f32(shard1, ap + "q_conv1d.weight", {d_inner, 1, d_conv}, rand_f32(rng, d_inner * d_conv));
      add_f32(shard1, ap + "k_conv1d.weight", {d_inner, 1, d_conv}, rand_f32(rng, d_inner * d_conv));
      add_f32(shard1, ap + "v_conv1d.weight", {d_inner, 1, d_conv}, rand_f32(rng, d_inner * d_conv));
      add_bf16(shard1, ap + "f_a_proj.weight", {dk, H});
      add_bf16(shard1, ap + "f_b_proj.weight", {d_inner, dk});
      add_f32(shard1, ap + "dt_bias", {d_inner}, rand_f32(rng, d_inner, 0.1f));
      add_f32(shard1, ap + "A_log", {nh}, (il == 0) ? expected_a_log_l0 : rand_f32(rng, nh, 0.5f));
      add_bf16(shard1, ap + "b_proj.weight", {nh, H});
      add_bf16(shard1, ap + "g_a_proj.weight", {dk, H});
      add_bf16(shard1, ap + "g_b_proj.weight", {d_inner, dk});
      add_bf16(shard1, ap + "o_norm.weight", {dk});
      add_bf16(shard1, ap + "o_proj.weight", {H, d_inner});
    } else {
      add_bf16(shard1, ap + "q_a_layernorm.weight", {q_lora});
      add_bf16(shard1, ap + "kv_a_layernorm.weight", {kv_lora});
      add_bf16(shard1, ap + "q_a_proj.weight", {q_lora, H});
      add_bf16(shard1, ap + "q_b_proj.weight", {nh * mk, q_lora});
      add_bf16(shard1, ap + "kv_a_proj_with_mqa.weight", {kv_lora, H});
      shard1.push_back(StTensorSpec{ap + "kv_b_proj.weight", "BF16",
                                    {static_cast<std::uint64_t>(nh) * (mk + mv), kv_lora},
                                    to_bytes_bf16(fused_kv_b_l3)});
      add_bf16(shard1, ap + "o_proj.weight", {H, nh * mv});

      const std::string ip = ap + "indexer.";
      add_bf16(shard1, ip + "k_norm.weight", {idx_d});
      add_bf16(shard1, ip + "k_norm.bias", {idx_d});
      add_bf16(shard1, ip + "weights_proj.weight", {idx_h, H});
      add_bf16(shard1, ip + "wk.weight", {idx_d, H});
      add_bf16(shard1, ip + "wq_b.weight", {idx_h * idx_d, q_lora});
      add_bf16(shard1, ip + "index_kpool_compress_ape", {idx_kpool, idx_d});
      add_bf16(shard1, ip + "index_kpool_compress_gate", {idx_d, H});
    }

    const std::string mp = lp + "mlp.";
    if (il < 2) {
      add_nvfp4_proj_tensors(shard1, mp + "gate_proj", n_ff, H, rng);
      add_nvfp4_proj_tensors(shard1, mp + "up_proj", n_ff, H, rng);
      add_nvfp4_proj_tensors(shard1, mp + "down_proj", H, n_ff, rng);
    } else {
      add_bf16(shard1, mp + "gate.weight", {n_exp, H});
      add_f32(shard1, mp + "gate.e_score_correction_bias", {n_exp}, rand_f32(rng, n_exp, 0.05f));
      add_bf16(shard1, mp + "shared_experts.gate_proj.weight", {ff_exp * n_sh, H});
      add_bf16(shard1, mp + "shared_experts.up_proj.weight", {ff_exp * n_sh, H});
      add_bf16(shard1, mp + "shared_experts.down_proj.weight", {H, ff_exp * n_sh});
      for (int e = 0; e < n_exp; ++e) {
        const std::string ep = mp + "experts." + std::to_string(e) + ".";
        add_nvfp4_proj_tensors(shard2, ep + "gate_proj", ff_exp, H, rng);
        add_nvfp4_proj_tensors(shard2, ep + "up_proj", ff_exp, H, rng);
        add_nvfp4_proj_tensors(shard2, ep + "down_proj", H, ff_exp, rng);
      }
    }
  }

  const std::string f1 = "model-00001-of-00002.safetensors";
  const std::string f2 = "model-00002-of-00002.safetensors";
  write_safetensors_file(tmp_dir / f1, shard1);
  write_safetensors_file(tmp_dir / f2, shard2);

  nlohmann::json wmap = nlohmann::json::object();
  for (const auto& t : shard1) wmap[t.name] = f1;
  for (const auto& t : shard2) wmap[t.name] = f2;
  {
    std::ofstream f(tmp_dir / "model.safetensors.index.json");
    f << nlohmann::json({{"metadata", {{"total_size", 0}}}, {"weight_map", wmap}}).dump(2);
  }

  check(is_glm5_safetensors_dir(tmp_dir), "is_glm5_safetensors_dir returns true");
  check(detect_model_family(tmp_dir) == ModelFamily::GlmFlash, "detect_model_family returns GlmFlash");
  check(detect_checkpoint_format(tmp_dir) == CheckpointFormat::Safetensors,
        "detect_checkpoint_format returns Safetensors");

  // Compute exact shard SHA-256 pins and verify open_verified.
  auto hash_file_via_reader = [&](const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::vector<std::uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return sha256_bytes(buf.data(), buf.size());
  };
  std::map<std::string, std::array<std::uint8_t, 32>> pins = {
      {f1, hash_file_via_reader(tmp_dir / f1)},
      {f2, hash_file_via_reader(tmp_dir / f2)},
  };

  Glm5SafetensorsSet st = Glm5SafetensorsSet::open_verified(tmp_dir, pins);
  check(st.is_verified() && !st.is_mutated(), "Glm5SafetensorsSet verified");
  check(st.lang_prefix() == pfx, "detected model.language_model. prefix");
  check(st.quant_spec().quant_algo == "NVFP4" && st.quant_spec().group_size == 16, "parsed ModelOpt NVFP4 spec");
  validate_glm5_safetensors_tensors(st.config(), st);
  const Glm5VerifiedCheckpoint vckpt = st.make_verified_checkpoint();
  vckpt.validate();
  check(vckpt.source_format == "safetensors" && vckpt.shard_count == 2, "verified checkpoint metadata exact");

  // Verify A_log -> ssm_a = -exp(A_log) exact sign & value.
  const auto ssm_a = st.read_ssm_a_from_a_log(0);
  check(ssm_a.size() == 2, "ssm_a length == 2");
  check(std::fabs(ssm_a[0] - (-std::exp(0.25f))) < 1e-6f && std::fabs(ssm_a[1] - (-std::exp(-0.5f))) < 1e-6f,
        "read_ssm_a_from_a_log computes exact -exp(A_log)");

  // Verify kv_b_proj split + per-head transpose for attn_k_b and direct slice for attn_v_b.
  std::vector<std::uint16_t> kb, vb;
  st.read_kv_b_split_bf16(3, kb, vb);
  check(kb.size() == static_cast<std::size_t>(nh) * kv_lora * mk, "attn_k_b shape [nh, kv_lora, mk]");
  check(vb.size() == static_cast<std::size_t>(nh) * mv * kv_lora, "attn_v_b shape [nh, mv, kv_lora]");
  bool kv_split_ok = true;
  for (int h = 0; h < nh; ++h) {
    const std::size_t base_row = static_cast<std::size_t>(h) * (mk + mv);
    for (int k = 0; k < mk; ++k) {
      for (int r = 0; r < kv_lora; ++r) {
        const float exp_v = glm5_bf16_bits_to_f32(glm5_f32_to_bf16_bits(fused_kv_b_l3[(base_row + k) * kv_lora + r]));
        const float got_v =
            glm5_bf16_bits_to_f32(kb[(static_cast<std::size_t>(h) * kv_lora + r) * mk + k]);
        if (got_v != exp_v) kv_split_ok = false;
      }
    }
    for (int v = 0; v < mv; ++v) {
      for (int r = 0; r < kv_lora; ++r) {
        const float exp_v =
            glm5_bf16_bits_to_f32(glm5_f32_to_bf16_bits(fused_kv_b_l3[(base_row + mk + v) * kv_lora + r]));
        const float got_v =
            glm5_bf16_bits_to_f32(vb[(static_cast<std::size_t>(h) * mv + v) * kv_lora + r]);
        if (got_v != exp_v) kv_split_ok = false;
      }
    }
  }
  check(kv_split_ok, "read_kv_b_split_bf16 exact transpose + slice match");

  // Verify ModelOpt NVFP4 routed expert bundle detection & read.
  const std::string exp0_gate = pfx + "layers.2.mlp.experts.0.gate_proj";
  check(st.is_nvfp4_proj(exp0_gate), "routed expert detected as ModelOpt NVFP4");
  const auto exp_bundle = st.read_nvfp4_bundle(exp0_gate, ff_exp, H);
  check(exp_bundle.size() == glm5_nvfp4_bundle_bytes(ff_exp, H), "routed expert NVFP4 bundle size exact");

  // Verify on-disk tamper detection fails closed!
  {
    std::fstream f(tmp_dir / f2, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(-1, std::ios::end);
    char b = 0;
    f.read(&b, 1);
    b ^= 0x55;
    f.seekp(-1, std::ios::end);
    f.write(&b, 1);
    f.flush();
  }
  expect_throw([&] { (void)st.revalidate_verified(); }, "tampered shard fails revalidate_verified");
  check(st.is_mutated() && !st.is_verified(), "tampered set marked mutated & unverified");
}

}  // namespace

int main() {
  test_thermal_geometry_and_roundtrip();
  test_parked_cache_2tier_lru_and_isolation();
  test_backend_phase2_options_and_caps();
  test_nvfp4_codecs_and_synthetic_safetensors();

  std::cout << "glm5_serve_c4_nvfp4_cpu: " << g_checks << " checks, " << g_failures << " failures\n";
  return g_failures == 0 ? 0 : 1;
}
