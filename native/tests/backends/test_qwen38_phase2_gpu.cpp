#include "backends/qwen38/qwen38_backend.h"
#include "backends/qwen38/qwen38_dense_gpu.h"
#include "backends/qwen38/qwen38_manifest.h"
#include "backends/qwen38/qwen38_tc_sm120.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace ingine::backends::qwen38;
using namespace ingine::model;

#define CHECK(cond)                                                                                       \
  do {                                                                                                    \
    if (!(cond)) {                                                                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                \
      std::exit(1);                                                                                       \
    }                                                                                                     \
  } while (0)

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const char* tag) {
    path = std::filesystem::temp_directory_path() /
           (std::string("ingine_qwen38_p2_") + tag + "_" + std::to_string(static_cast<long>(::getpid())));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

std::uint16_t f32_to_bf16(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

void write_str(const std::filesystem::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  CHECK(out.good());
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

// Builds a small deterministic 2-layer BF16 Qwen3.8 checkpoint with head_dim=256 (H256 Thermal KV compatible!),
// 2 KV heads (kv_dim=512 -> 2 KiB/tok K+V), and PinnedVerified CheckpointPinSpec so multi-session parking unlocks.
CheckpointPinSpec build_synthetic_qwen38_checkpoint(const std::filesystem::path& dir) {
  const std::string cfg = R"({
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "tie_word_embeddings": true,
    "text_config": {
      "model_type": "qwen3_5_text",
      "vocab_size": 64,
      "hidden_size": 64,
      "intermediate_size": 128,
      "num_hidden_layers": 2,
      "max_position_embeddings": 1024,
      "rms_norm_eps": 1e-6,
      "full_attention_interval": 2,
      "num_attention_heads": 2,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "attention_bias": false,
      "attn_output_gate": true,
      "linear_conv_kernel_dim": 4,
      "linear_key_head_dim": 16,
      "linear_value_head_dim": 16,
      "linear_num_key_heads": 2,
      "linear_num_value_heads": 4,
      "mamba_ssm_dtype": "float32",
      "layer_types": ["linear_attention", "full_attention"],
      "rope_parameters": {
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25
      }
    }
  })";
  write_str(dir / "config.json", cfg);
  write_str(dir / "tokenizer.json", R"({"version":"1.0"})");
  write_str(dir / "chat_template.jinja", "{{ messages }}");

  // Linear layer geometry:
  //   kd = 2 * 16 = 32, vd = 4 * 16 = 64, cd = 2 * kd + vd = 128, nhv = 4.
  // Full layer geometry:
  //   q_proj = [num_attn_heads * head_dim * 2, H] = [1024, 64]
  //   k_proj = [num_kv_heads * head_dim, H] = [512, 64]
  //   v_proj = [512, 64]
  //   o_proj = [64, 512]
  struct Spec {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::size_t elem_bytes;
    float scale;
  };
  const std::vector<Spec> specs = {
      {"model.language_model.embed_tokens.weight", "BF16", {64, 64}, 2, 0.20f},
      {"model.language_model.norm.weight", "BF16", {64}, 2, 0.05f},
      // Layer 0 (linear_attention)
      {"model.language_model.layers.0.input_layernorm.weight", "BF16", {64}, 2, 0.05f},
      {"model.language_model.layers.0.post_attention_layernorm.weight", "BF16", {64}, 2, 0.05f},
      {"model.language_model.layers.0.linear_attn.A_log", "F32", {4}, 4, 0.10f},
      {"model.language_model.layers.0.linear_attn.dt_bias", "BF16", {4}, 2, 0.05f},
      {"model.language_model.layers.0.linear_attn.conv1d.weight", "BF16", {128, 1, 4}, 2, 0.15f},
      {"model.language_model.layers.0.linear_attn.in_proj_a.weight", "BF16", {4, 64}, 2, 0.10f},
      {"model.language_model.layers.0.linear_attn.in_proj_b.weight", "BF16", {4, 64}, 2, 0.10f},
      {"model.language_model.layers.0.linear_attn.norm.weight", "F32", {16}, 4, 0.05f},
      {"model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "BF16", {128, 64}, 2, 0.10f},
      {"model.language_model.layers.0.linear_attn.in_proj_z.weight", "BF16", {64, 64}, 2, 0.10f},
      {"model.language_model.layers.0.linear_attn.out_proj.weight", "BF16", {64, 64}, 2, 0.10f},
      {"model.language_model.layers.0.mlp.gate_proj.weight", "BF16", {128, 64}, 2, 0.10f},
      {"model.language_model.layers.0.mlp.up_proj.weight", "BF16", {128, 64}, 2, 0.10f},
      {"model.language_model.layers.0.mlp.down_proj.weight", "BF16", {64, 128}, 2, 0.10f},
      // Layer 1 (full_attention)
      {"model.language_model.layers.1.input_layernorm.weight", "BF16", {64}, 2, 0.05f},
      {"model.language_model.layers.1.post_attention_layernorm.weight", "BF16", {64}, 2, 0.05f},
      {"model.language_model.layers.1.self_attn.q_norm.weight", "BF16", {256}, 2, 0.05f},
      {"model.language_model.layers.1.self_attn.k_norm.weight", "BF16", {256}, 2, 0.05f},
      {"model.language_model.layers.1.self_attn.q_proj.weight", "BF16", {1024, 64}, 2, 0.08f},
      {"model.language_model.layers.1.self_attn.k_proj.weight", "BF16", {512, 64}, 2, 0.08f},
      {"model.language_model.layers.1.self_attn.v_proj.weight", "BF16", {512, 64}, 2, 0.08f},
      {"model.language_model.layers.1.self_attn.o_proj.weight", "BF16", {64, 512}, 2, 0.08f},
      {"model.language_model.layers.1.mlp.gate_proj.weight", "BF16", {128, 64}, 2, 0.10f},
      {"model.language_model.layers.1.mlp.up_proj.weight", "BF16", {128, 64}, 2, 0.10f},
      {"model.language_model.layers.1.mlp.down_proj.weight", "BF16", {64, 128}, 2, 0.10f},
  };

  std::mt19937 rng(20261201u);
  nlohmann::ordered_json hdr;
  std::vector<std::uint8_t> data;
  std::uint64_t off = 0;
  for (const auto& s : specs) {
    std::size_t elems = 1;
    for (auto d : s.shape) elems *= static_cast<std::size_t>(d);
    const std::size_t bytes = elems * s.elem_bytes;
    hdr[s.name] = {{"dtype", s.dtype}, {"shape", s.shape}, {"data_offsets", {off, off + bytes}}};
    const std::size_t old_sz = data.size();
    data.resize(old_sz + bytes);
    std::normal_distribution<float> dist(0.0f, s.scale);
    if (s.dtype == "BF16") {
      for (std::size_t i = 0; i < elems; ++i) {
        const std::uint16_t b = f32_to_bf16(dist(rng));
        std::memcpy(data.data() + old_sz + i * 2, &b, 2);
      }
    } else {
      for (std::size_t i = 0; i < elems; ++i) {
        const float v = dist(rng);
        std::memcpy(data.data() + old_sz + i * 4, &v, 4);
      }
    }
    off += bytes;
  }

  const std::string hdr_str = hdr.dump();
  const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());
  std::ofstream st(dir / "model.safetensors", std::ios::binary);
  CHECK(st.good());
  st.write(reinterpret_cast<const char*>(&hdr_len), 8);
  st.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  st.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  st.close();

  const auto m_self = Qwen38Manifest::inspect(dir, true, "synth-p2");
  CheckpointPinSpec pins;
  pins.config_sha256 = m_self.checkpoint.config_sha256;
  pins.tokenizer_sha256 = m_self.checkpoint.tokenizer_sha256;
  pins.chat_template_sha256 = m_self.checkpoint.chat_template_sha256;
  pins.shards = {
      {"model.safetensors", m_self.shard_sizes.at("model.safetensors"),
       parse_sha256_hex(m_self.shard_sha256.at("model.safetensors"))},
  };
  return pins;
}

void test_sm120_plan_matrix() {
  struct Shape {
    bool is_fp4;
    int n;
    int k;
  };
  const std::vector<Shape> qwen27b_shapes = {
      {false, 12288, 5120},  // GDN in_proj_qkv
      {false, 6144, 5120},   // GDN in_proj_z
      {false, 5120, 6144},   // GDN out_proj
      {false, 12288, 5120},  // Full attn q_proj
      {false, 1024, 5120},   // Full attn k/v_proj
      {false, 5120, 6144},   // Full attn o_proj
      {true, 17408, 5120},   // MLP gate/up_proj (NVFP4)
      {true, 5120, 17408},   // MLP down_proj (NVFP4)
  };
  for (const auto& s : qwen27b_shapes) {
    Qwen38Sm120TcPlan plan{};
    CHECK(qwen38_tc_sm120_resolve_plan(s.is_fp4, /*has_column_gains=*/false, s.n, s.k, &plan));
    CHECK(plan.split >= 1);
    const std::size_t pf = qwen38_tc_sm120_required_partial_floats(1024, s.n, plan);
    CHECK((plan.split == 1 && pf == 0) || (plan.split > 1 && pf > 0));
  }
  // Verify runtime capability query matches live GPU SM architecture without throwing.
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
  const bool expected_sm120 = (prop.major == 12);
  CHECK(qwen38_tc_sm120_device_supported(0) == expected_sm120);
  std::printf("  [OK] sm_120a plan matrix + device_supported=%d (SM %d.%d)\n", expected_sm120 ? 1 : 0, prop.major,
              prop.minor);
}

std::vector<std::int32_t> run_generate(Qwen38DenseBackend& be, const std::vector<std::int32_t>& prompt_ids,
                                       int max_new, const Sampling& samp, std::span<const std::int32_t> stops,
                                       const std::string& ns, bool use_cache, int root_prefix,
                                       GenerateStats* stats_out = nullptr) {
  BackendRequest req;
  req.prompt.ids = prompt_ids;
  req.prompt.root_prefix_tokens = root_prefix;
  req.cache_namespace = ns;
  req.use_prefix_cache = use_cache;
  std::vector<std::int32_t> out;
  const GenerateStats st = be.generate_request(req, max_new, samp, stops, [&](std::span<const std::int32_t> toks) {
    out.insert(out.end(), toks.begin(), toks.end());
    return true;
  });
  if (stats_out) *stats_out = st;
  return out;
}

void test_tc_guard_parking_and_ignore_eos(const std::filesystem::path& dir, const CheckpointPinSpec& pins) {
  // 1. Verify use_tc_prefill=true auto-guards safely on SM70 and matches use_tc_prefill=false bit-for-bit.
  Qwen38DenseLoadOptions opt_ref;
  opt_ref.model_dir = dir;
  opt_ref.max_ctx = 1024;
  opt_ref.prefill_chunk = 64;
  opt_ref.verify_pins = true;
  opt_ref.expected_pins = pins;
  opt_ref.use_tc_prefill = false;
  opt_ref.park_mb = 0;
  opt_ref.park_host_mb = 0;
  Qwen38DenseBackend be_ref(opt_ref);

  // 2. Load Phase 2 backend with use_tc_prefill=true, allow_tc_sm120=true, Tier-0 VRAM = 1 MiB, Tier-1 Host = 16 MiB.
  //    Each 320-token checkpoint for our synthetic model is ~650 KiB (GDN ~6 KiB + 320*512*2*2 = 655,360 B),
  //    so 1 MiB Tier-0 VRAM holds 1 checkpoint and the 2nd session forces Tier-0 -> Tier-1 Host demotion!
  Qwen38DenseLoadOptions opt_p2 = opt_ref;
  opt_p2.use_tc_prefill = true;
  opt_p2.allow_tc_sm120 = true;
  opt_p2.park_mb = 1;
  opt_p2.park_host_mb = 16;
  Qwen38DenseBackend be(opt_p2);
  CHECK(be.load_stats().pins_verified);
  CHECK(be.load_stats().park_vram_budget_bytes == (1ull << 20));
  CHECK(be.load_stats().park_host_budget_bytes == (16ull << 20));

  Sampling greedy;
  greedy.temperature = 0.0f;

  // Build 3 distinct conversations sharing a 32-token root prefix.
  std::vector<std::int32_t> root(32);
  for (int i = 0; i < 32; ++i) root[static_cast<std::size_t>(i)] = (i * 3 + 5) % 64;

  auto make_conv = [&](int seed, int total_len) {
    std::vector<std::int32_t> ids = root;
    ids.reserve(static_cast<std::size_t>(total_len));
    for (int i = 32; i < total_len; ++i) {
      ids.push_back((i * 7 + seed * 13 + 1) % 64);
    }
    return ids;
  };
  const auto conv_a = make_conv(1, 320);
  const auto conv_b = make_conv(2, 320);
  auto conv_a_turn2 = conv_a;
  for (int i = 0; i < 12; ++i) conv_a_turn2.push_back((i * 5 + 9) % 64);
  auto conv_b_turn2 = conv_b;
  for (int i = 0; i < 12; ++i) conv_b_turn2.push_back((i * 11 + 3) % 64);

  // Reference uncached runs on be_ref.
  const auto ref_a1 = run_generate(be_ref, conv_a, 8, greedy, {}, "agentx", false, 0);
  const auto ref_a2 = run_generate(be_ref, conv_a_turn2, 8, greedy, {}, "agentx", false, 0);
  const auto ref_b2 = run_generate(be_ref, conv_b_turn2, 8, greedy, {}, "agentx", false, 0);
  CHECK(ref_a1.size() == 8);
  CHECK(ref_a2.size() == 8);
  CHECK(ref_b2.size() == 8);

  // Run Conv A turn 1 with root_prefix_tokens = 32 -> parks root (64 KiB) + Conv A (656 KiB) in 1 MiB Tier-0 VRAM!
  GenerateStats st_a1;
  const auto got_a1 = run_generate(be, conv_a, 8, greedy, {}, "agentx", true, 32, &st_a1);
  CHECK(got_a1 == ref_a1);
  CHECK(st_a1.reuse == Reuse::None);
  const auto cs1 = be.cache_stats();
  CHECK(cs1.vram_entries == 2);
  CHECK(cs1.root_entries == 1);
  CHECK(be.residency_report().cache_device_bytes == cs1.vram_used_bytes);
  CHECK(be.residency_report().cache_device_bytes > 0);

  // Run Conv B turn 1 -> shares 32-token root prefix (RootCheckpoint hit in VRAM!) and parks Conv B (656 KiB),
  // which exceeds 1 MiB alongside root (65 KiB) + Conv A (656 KiB) -> demotes Conv A to Tier-1 Pinned Host RAM!
  GenerateStats st_b1;
  (void)run_generate(be, conv_b, 8, greedy, {}, "agentx", true, 32, &st_b1);
  CHECK(st_b1.reuse == Reuse::RootCheckpoint);
  CHECK(st_b1.reused_tokens == 32);
  const auto cs2 = be.cache_stats();
  CHECK(cs2.host_demotions >= 1);
  CHECK(cs2.d2h_park_bytes > 0);
  CHECK(cs2.host_entries >= 1);

  // Interleaved return to Conv A turn 2 -> MUST hit Tier-1 Pinned Host RAM (Reuse::HostParked) and match ref_a2 bit-exact!
  GenerateStats st_a2;
  const auto got_a2 = run_generate(be, conv_a_turn2, 8, greedy, {}, "agentx", true, 32, &st_a2);
  CHECK(got_a2 == ref_a2);
  CHECK(st_a2.reuse == Reuse::HostParked);
  CHECK(st_a2.reused_tokens == 320);
  CHECK(st_a2.restored_bytes.value_or(0) > 0);
  CHECK(be.cache_stats().h2d_restore_bytes > 0);

  // Now Conv A turn 2 (680 KiB) is in Tier-0 VRAM and Conv B (656 KiB) was demoted to Host.
  // First verify a same-tenant VRAM parked hit by clearing live session only via a tiny unrelated prompt?
  // Better: run Conv A turn 2 with a 1-token different suffix after a tiny 40-token unrelated conv C so Conv A turn 2 stays in VRAM!
  // Actually, Conv B turn 2 also tests HostParked -> bit-exact ref_b2!
  GenerateStats st_b2;
  const auto got_b2 = run_generate(be, conv_b_turn2, 8, greedy, {}, "agentx", true, 32, &st_b2);
  CHECK(got_b2 == ref_b2);
  CHECK(st_b2.reuse == Reuse::HostParked);
  CHECK(st_b2.reused_tokens == 320);

  // Verify direct Tier-0 VRAM Parked hit on a new 2-session backend with 4 MiB VRAM budget (both fit in Tier-0 VRAM).
  {
    Qwen38DenseLoadOptions opt_vram = opt_p2;
    opt_vram.park_mb = 4;
    opt_vram.park_host_mb = 0;
    Qwen38DenseBackend be_v(opt_vram);
    (void)run_generate(be_v, conv_a, 4, greedy, {}, "ns-v", true, 0);
    (void)run_generate(be_v, conv_b, 4, greedy, {}, "ns-v", true, 0);
    GenerateStats st_v;
    const auto got_v = run_generate(be_v, conv_a_turn2, 8, greedy, {}, "ns-v", true, 0, &st_v);
    CHECK(got_v == ref_a2);
    CHECK(st_v.reuse == Reuse::Parked);
    CHECK(st_v.reused_tokens == 320);
    CHECK(be_v.cache_stats().d2d_restore_bytes > 0);

    // Fail-closed namespace isolation: different tenant MUST miss!
    GenerateStats st_iso;
    (void)run_generate(be_v, conv_a_turn2, 4, greedy, {}, "ns-other", true, 0, &st_iso);
    CHECK(st_iso.reuse == Reuse::None);
    CHECK(st_iso.reused_tokens == 0);
  }

  // Test ignore_eos (sampling.banned_tokens): ban ref_a1[0] and also pass it in stop_ids -> must emit 8 tokens, none == ref_a1[0].
  {
    Sampling ignore_samp = greedy;
    ignore_samp.banned_tokens = {ref_a1[0]};
    const std::array<std::int32_t, 1> stops = {ref_a1[0]};
    GenerateStats st_ign;
    const auto got_ign = run_generate(be, conv_a, 8, ignore_samp, stops, "ign", false, 0, &st_ign);
    CHECK(got_ign.size() == 8);
    CHECK(st_ign.generated_tokens == 8);
    for (std::int32_t t : got_ign) {
      CHECK(t != ref_a1[0]);
    }
  }

  // C1: Verify evict_caches(0) drains both VRAM and Host tiers WITHOUT wasted VRAM->Host demotions.
  const auto cs_before_evict = be.cache_stats();
  CHECK(cs_before_evict.vram_entries > 0);
  const std::uint64_t freed = be.evict_caches(0);
  CHECK(freed > 0);
  const auto cs_after_evict = be.cache_stats();
  CHECK(be.residency_report().cache_device_bytes == 0);
  CHECK(cs_after_evict.vram_entries == 0);
  CHECK(cs_after_evict.host_entries == 0);
  CHECK(cs_after_evict.host_demotions == cs_before_evict.host_demotions);
  CHECK(cs_after_evict.d2h_park_bytes == cs_before_evict.d2h_park_bytes);

  // B2: Verify configure_shifter_mode(Off) invalidates parked_cache cleanly (fail-closed ABI transition).
  (void)run_generate(be, conv_a, 4, greedy, {}, "agentx", true, 32);
  CHECK(be.cache_stats().vram_entries > 0);
  (void)be.configure_shifter_mode(Qwen38ShifterMode::Off);
  CHECK(be.cache_stats().vram_entries == 0);
  CHECK(be.cache_stats().host_entries == 0);
  CHECK(be.residency_report().cache_device_bytes == 0);

  std::printf("  [OK] tc_prefill guard + Tier-0 VRAM / Tier-1 Host parking + root + isolation + ignore_eos\n");
}

void test_thermal_kv_overflow_and_ignore_eos(const std::filesystem::path& dir, const CheckpointPinSpec& pins) {
  Qwen38DenseLoadOptions opt;
  opt.model_dir = dir;
  opt.max_ctx = 512;              // bounded physical VRAM window
  opt.logical_max_ctx = 589824;   // >=589K logical ceiling
  opt.prefill_chunk = 64;
  opt.verify_pins = true;
  opt.expected_pins = pins;
  opt.thermal_enabled = true;
  opt.thermal_vram_max_tokens = 256;
  opt.thermal_vram_target_tokens = 128;
  opt.thermal_q_tail_tokens = 24;
  opt.use_tc_prefill = true;

  Qwen38DenseBackend be(opt);
  CHECK(be.max_model_len() == 589824);
  const auto adm = be.admission_estimate(589824, 1);
  CHECK(adm.fits_current_budget);
  CHECK(adm.required_host_ram_bytes > 0);

  // Send a 600-token prompt (> 512 physical VRAM!) -> MUST seamlessly engage Thermal KV (H256 rotated Q4_0)!
  std::vector<std::int32_t> long_prompt(600);
  for (int i = 0; i < 600; ++i) long_prompt[static_cast<std::size_t>(i)] = (i * 11 + 7) % 64;

  Sampling greedy;
  greedy.temperature = 0.0f;
  BackendRequest req;
  req.prompt.ids = long_prompt;
  req.use_prefix_cache = false;

  std::vector<std::int32_t> toks1;
  bool all_finite = true;
  const GenerateStats st1 = be.generate_request_on_session(
      *dynamic_cast<Qwen38DenseSession*>(be.acquire_session(0)), req, 12, greedy, {},
      [&](std::span<const std::int32_t> t) {
        toks1.insert(toks1.end(), t.begin(), t.end());
        return true;
      },
      {},
      [&](const LogitStep& ls) {
        for (float v : ls.logits) {
          if (!std::isfinite(v)) all_finite = false;
        }
      });
  CHECK(all_finite);
  CHECK(st1.kv_mode == "thermal-q4");
  CHECK(st1.elastic_compactions > 0);
  CHECK(st1.elastic_parked_ram_bytes > 0);
  CHECK(st1.generated_tokens == 12);
  CHECK(toks1.size() == 12);

  // Verify ignore_eos (sampling.banned_tokens) ALSO works on the Thermal KV overflow decode path!
  Sampling ign = greedy;
  ign.banned_tokens = {toks1[0]};
  const std::array<std::int32_t, 1> stops = {toks1[0]};
  GenerateStats st2;
  const auto toks2 = run_generate(be, long_prompt, 12, ign, stops, "", false, 0, &st2);
  CHECK(st2.kv_mode == "thermal-q4");
  CHECK(st2.generated_tokens == 12);
  CHECK(toks2.size() == 12);
  for (std::int32_t t : toks2) {
    CHECK(t != toks1[0]);
  }

  // C2: Verify lazy Thermal KV scratch buffers are accounted for in residency_report().device_bytes.
  const auto rr_thermal = be.residency_report();
  CHECK(rr_thermal.device_bytes >
        rr_thermal.weights_device_bytes + rr_thermal.state_device_bytes + be.load_stats().scratch_device_bytes);

  // B1 regression 1: prefill_chunk (320) >= vram_max_tokens (256) must clamp cleanly instead of throwing
  // "unable to evict enough micro-pages to fit next chunk".
  {
    Qwen38DenseLoadOptions opt_b1 = opt;
    opt_b1.prefill_chunk = 320;
    opt_b1.thermal_vram_max_tokens = 256;
    opt_b1.thermal_vram_target_tokens = 128;
    Qwen38DenseBackend be_b1(opt_b1);
    GenerateStats st_b1;
    const auto toks_b1 = run_generate(be_b1, long_prompt, 8, greedy, {}, "", false, 0, &st_b1);
    CHECK(st_b1.kv_mode == "thermal-q4");
    CHECK(st_b1.elastic_compactions > 0);
    CHECK(st_b1.generated_tokens == 8);
    CHECK(toks_b1.size() == 8);
  }

  // B1 regression 2: large max_new_tokens squeezing avail_for_stream below prefill_chunk must clamp cleanly.
  {
    Qwen38DenseLoadOptions opt_b1b = opt;
    opt_b1b.prefill_chunk = 256;
    opt_b1b.thermal_vram_max_tokens = 256;
    opt_b1b.thermal_vram_target_tokens = 128;
    Qwen38DenseBackend be_b1b(opt_b1b);
    GenerateStats st_b1b;
    const auto toks_b1b = run_generate(be_b1b, long_prompt, 400, greedy, {}, "", false, 0, &st_b1b);
    CHECK(st_b1b.kv_mode == "thermal-q4");
    CHECK(st_b1b.elastic_compactions > 0);
    CHECK(st_b1b.generated_tokens >= 1);
    CHECK(!toks_b1b.empty());
  }

  std::printf("  [OK] Thermal KV H256 Q4_0 overflow (600 > 512 phys, logical 589824, compactions=%d, parked=%llu B) + ignore_eos + B1/C2 regressions\n",
              st1.elastic_compactions, static_cast<unsigned long long>(st1.elastic_parked_ram_bytes));
}

}  // namespace

int main() {
  {
    const auto gemm = Qwen38DenseBackend::self_check_gemm_parity(0);
    CHECK(gemm.passed);
    std::printf("  [OK] self_check_gemm_parity(0): nvfp4=%.2e fp8=%.2e bf16=%.2e gdn=%.2e attn=%.2e bi=%.2e\n",
                gemm.nvfp4_max_abs, gemm.fp8_cal_max_abs, gemm.bf16_max_abs, gemm.gdn_prefill_vs_step_max_abs,
                gemm.attn_fast_vs_ref_max_abs, gemm.batch_invariance_max_abs);
  }
  test_sm120_plan_matrix();
  TempDir td("synth");
  const auto pins = build_synthetic_qwen38_checkpoint(td.path);
  test_tc_guard_parking_and_ignore_eos(td.path, pins);
  test_thermal_kv_overflow_and_ignore_eos(td.path, pins);
  std::printf("PASS test_qwen38_phase2_gpu\n");
  return 0;
}
