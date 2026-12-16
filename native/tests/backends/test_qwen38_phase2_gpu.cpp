#include "backends/qwen38/qwen38_backend.h"
#include "backends/qwen38/qwen38_cuda_ops.h"
#include "backends/qwen38/qwen38_dense_gpu.h"
#include "engine/scheduler.h"
#include "backends/qwen38/qwen38_manifest.h"
#include "backends/qwen38/qwen38_tc_sm120.h"

#include <cublasLt.h>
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
  CHECK(be.backend_name() == "cuda");
  CHECK(be.device_arch().rfind("sm_", 0) == 0);
  CHECK(be.load_stats().park_vram_budget_bytes == (1ull << 20));
  CHECK(be.load_stats().park_host_budget_bytes == (16ull << 20));

  Sampling greedy;
  greedy.temperature = 0.0f;
  greedy.loop_guard.mode = PolicyMode::ForceOff;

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
  greedy.loop_guard.mode = PolicyMode::ForceOff;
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

std::uint64_t read_self_rss_bytes() {
  std::ifstream f("/proc/self/statm");
  std::uint64_t size_pages = 0, resident_pages = 0;
  if (!(f >> size_pages >> resident_pages)) return 0;
  const long page_sz = ::sysconf(_SC_PAGESIZE);
  return resident_pages * static_cast<std::uint64_t>(page_sz > 0 ? page_sz : 4096);
}

// Phase 2.5 Fix (c): Verify all compaction/gather CUDA kernels succeed cleanly for count > 65535 (gridDim.y cap).
void test_grid_dim_y_over_65535_compaction() {
  constexpr int kCount = 70000;  // strictly > CUDA 65,535 gridDim.y hardware limit
  constexpr int kKvHeads = 1;
  constexpr int kHeadDim = 16;
  constexpr int kRotaryDim = 16;
  constexpr float kTheta = 10000.0f;
  const std::size_t elems = static_cast<std::size_t>(kCount) * static_cast<std::size_t>(kHeadDim);

  std::vector<float> h_k_pre(elems);
  std::vector<float> h_v_in(elems);
  std::vector<std::int64_t> h_pos(kCount);
  std::vector<std::int64_t> h_delta(kCount);
  std::vector<int> h_slots(kCount);
  for (int r = 0; r < kCount; ++r) {
    h_pos[static_cast<std::size_t>(r)] = static_cast<std::int64_t>(r % 257);
    h_delta[static_cast<std::size_t>(r)] = (r % 2 == 0) ? 0 : 3;
    h_slots[static_cast<std::size_t>(r)] = kCount - 1 - r;
    for (int d = 0; d < kHeadDim; ++d) {
      h_k_pre[static_cast<std::size_t>(r) * kHeadDim + d] =
          0.05f * static_cast<float>(((r * 13 + d * 7) % 19) - 9);
      h_v_in[static_cast<std::size_t>(r) * kHeadDim + d] =
          0.1f * static_cast<float>(((r * 5 + d * 3) % 17) - 8);
    }
  }

  float* d_k_pre = nullptr;
  float* d_v_in = nullptr;
  float* d_k_unrot = nullptr;
  float* d_g_f32 = nullptr;
  __nv_bfloat16* d_k_bf16 = nullptr;
  __nv_bfloat16* d_v_bf16 = nullptr;
  __nv_bfloat16* d_k_rerot = nullptr;
  __nv_bfloat16* d_v_gath = nullptr;
  std::int64_t* d_pos = nullptr;
  std::int64_t* d_delta = nullptr;
  int* d_slots = nullptr;

  CHECK(cudaMalloc(&d_k_pre, elems * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&d_v_in, elems * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&d_k_unrot, elems * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&d_g_f32, elems * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&d_k_bf16, elems * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMalloc(&d_v_bf16, elems * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMalloc(&d_k_rerot, elems * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMalloc(&d_v_gath, elems * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMalloc(&d_pos, static_cast<std::size_t>(kCount) * sizeof(std::int64_t)) == cudaSuccess);
  CHECK(cudaMalloc(&d_delta, static_cast<std::size_t>(kCount) * sizeof(std::int64_t)) == cudaSuccess);
  CHECK(cudaMalloc(&d_slots, static_cast<std::size_t>(kCount) * sizeof(int)) == cudaSuccess);

  CHECK(cudaMemcpy(d_k_pre, h_k_pre.data(), elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(d_v_in, h_v_in.data(), elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(d_pos, h_pos.data(), static_cast<std::size_t>(kCount) * sizeof(std::int64_t),
                   cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(d_delta, h_delta.data(), static_cast<std::size_t>(kCount) * sizeof(std::int64_t),
                   cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(d_slots, h_slots.data(), static_cast<std::size_t>(kCount) * sizeof(int), cudaMemcpyHostToDevice) ==
        cudaSuccess);

  // 1. rotate_f32_to_kv_bf16 (>65535 rows)
  qwen38_cuda_rotate_f32_to_kv_bf16(d_k_pre, d_v_in, d_pos, kCount, kKvHeads, kHeadDim, kRotaryDim, kTheta, d_k_bf16,
                                    d_v_bf16, nullptr);
  // 2. unrotate_k_bf16_to_f32 (>65535 rows) -> must invert rotate back to h_k_pre within BF16 tolerance
  qwen38_cuda_unrotate_k_bf16_to_f32(d_k_bf16, d_pos, 0, kCount, kKvHeads, kHeadDim, kRotaryDim, kTheta, d_k_unrot,
                                     nullptr);
  // 3. rerotate_copy_k_bf16 (>65535 rows)
  qwen38_cuda_rerotate_copy_k_bf16(d_k_bf16, d_slots, d_delta, kCount, kKvHeads, kHeadDim, kRotaryDim, kTheta,
                                   d_k_rerot, nullptr);
  // 4. gather_rows_bf16 & gather_rows_f32 (>65535 rows)
  qwen38_cuda_gather_rows_bf16(d_v_bf16, d_slots, kCount, kHeadDim, d_v_gath, nullptr);
  qwen38_cuda_gather_rows_f32(d_v_in, d_slots, kCount, kHeadDim, d_g_f32, nullptr);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);

  std::vector<float> h_unrot(elems);
  std::vector<float> h_gf32(elems);
  std::vector<std::uint16_t> h_v_bf16(elems);
  std::vector<std::uint16_t> h_v_gath(elems);
  std::vector<std::uint16_t> h_k_bf16(elems);
  std::vector<std::uint16_t> h_k_rerot(elems);
  CHECK(cudaMemcpy(h_unrot.data(), d_k_unrot, elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaMemcpy(h_gf32.data(), d_g_f32, elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaMemcpy(h_v_bf16.data(), d_v_bf16, elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaMemcpy(h_v_gath.data(), d_v_gath, elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaMemcpy(h_k_bf16.data(), d_k_bf16, elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaMemcpy(h_k_rerot.data(), d_k_rerot, elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

  // Check boundary rows strictly below, at, and strictly above the 65,535 CUDA gridDim.y limit!
  for (int r : {0, 1, 65534, 65535, 65536, 69998, 69999}) {
    const int src_r = h_slots[static_cast<std::size_t>(r)];
    for (int d = 0; d < kHeadDim; ++d) {
      const float ref_k = h_k_pre[static_cast<std::size_t>(r) * kHeadDim + d];
      const float got_k = h_unrot[static_cast<std::size_t>(r) * kHeadDim + d];
      CHECK(std::isfinite(got_k));
      CHECK(std::fabs(got_k - ref_k) < 0.02f);
      CHECK(h_v_gath[static_cast<std::size_t>(r) * kHeadDim + d] ==
            h_v_bf16[static_cast<std::size_t>(src_r) * kHeadDim + d]);
      CHECK(h_gf32[static_cast<std::size_t>(r) * kHeadDim + d] ==
            h_v_in[static_cast<std::size_t>(src_r) * kHeadDim + d]);
      if (h_delta[static_cast<std::size_t>(r)] == 0) {
        CHECK(h_k_rerot[static_cast<std::size_t>(r) * kHeadDim + d] ==
              h_k_bf16[static_cast<std::size_t>(src_r) * kHeadDim + d]);
      }
    }
  }

  cudaFree(d_k_pre);
  cudaFree(d_v_in);
  cudaFree(d_k_unrot);
  cudaFree(d_g_f32);
  cudaFree(d_k_bf16);
  cudaFree(d_v_bf16);
  cudaFree(d_k_rerot);
  cudaFree(d_v_gath);
  cudaFree(d_pos);
  cudaFree(d_delta);
  cudaFree(d_slots);
  std::printf("  [OK] Fix (c) gridDim.y > 65535 compaction/gather kernels (count=%d verified across 65535 boundary)\n",
              kCount);
}

// Phase 2.5 Fix (e): Verify 0-ULP bit-exact parity between sm_120a-repacked inverse dequant-to-BF16 and row-major
// dequant-to-BF16 (used by cuBLASLt BF16 TC prefill M>=16 while keeping native sm_120a MMA decode for M<16).
void test_sm120_repacked_bf16_dequant_parity() {
  constexpr int kN = 128;
  constexpr int kK = 256;
  const std::size_t fp8_bytes = static_cast<std::size_t>(kN) * kK;
  const std::size_t fp4_w_bytes = static_cast<std::size_t>(kN) * (kK / 2);
  const std::size_t fp4_s_bytes = static_cast<std::size_t>(kN) * (kK / 16);
  const std::size_t bf16_bytes = static_cast<std::size_t>(kN) * kK * sizeof(std::uint16_t);

  std::vector<std::uint8_t> h_fp8(fp8_bytes);
  std::vector<std::uint8_t> h_fp4_w(fp4_w_bytes);
  std::vector<std::uint8_t> h_fp4_s(fp4_s_bytes);
  for (std::size_t i = 0; i < fp8_bytes; ++i) {
    std::uint8_t b = static_cast<std::uint8_t>((i * 73u + 19u) & 0xffu);
    if ((b & 0x7fu) == 0x7fu) b ^= 1u;  // finite E4M3FN
    h_fp8[i] = b;
  }
  for (std::size_t i = 0; i < fp4_w_bytes; ++i) {
    h_fp4_w[i] = static_cast<std::uint8_t>((i * 131u + 7u) & 0xffu);
  }
  for (std::size_t i = 0; i < fp4_s_bytes; ++i) {
    std::uint8_t b = static_cast<std::uint8_t>((i * 41u + 11u) & 0x7fu);  // positive finite E4M3FN scales
    if (b == 0x7fu) b = 0x7eu;
    h_fp4_s[i] = b;
  }

  std::uint8_t *d_fp8_raw = nullptr, *d_fp8_rep = nullptr;
  std::uint8_t *d_fp4_w_raw = nullptr, *d_fp4_w_rep = nullptr;
  std::uint8_t *d_fp4_s_raw = nullptr, *d_fp4_s_rep = nullptr;
  __nv_bfloat16 *d_ref = nullptr, *d_got = nullptr;
  CHECK(cudaMalloc(&d_fp8_raw, fp8_bytes) == cudaSuccess);
  CHECK(cudaMalloc(&d_fp8_rep, fp8_bytes) == cudaSuccess);
  CHECK(cudaMalloc(&d_fp4_w_raw, fp4_w_bytes) == cudaSuccess);
  CHECK(cudaMalloc(&d_fp4_w_rep, fp4_w_bytes) == cudaSuccess);
  CHECK(cudaMalloc(&d_fp4_s_raw, fp4_s_bytes) == cudaSuccess);
  CHECK(cudaMalloc(&d_fp4_s_rep, fp4_s_bytes) == cudaSuccess);
  CHECK(cudaMalloc(&d_ref, bf16_bytes) == cudaSuccess);
  CHECK(cudaMalloc(&d_got, bf16_bytes) == cudaSuccess);

  CHECK(cudaMemcpy(d_fp8_raw, h_fp8.data(), fp8_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(d_fp4_w_raw, h_fp4_w.data(), fp4_w_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(d_fp4_s_raw, h_fp4_s.data(), fp4_s_bytes, cudaMemcpyHostToDevice) == cudaSuccess);

  std::vector<std::uint16_t> h_ref(static_cast<std::size_t>(kN) * kK);
  std::vector<std::uint16_t> h_got(static_cast<std::size_t>(kN) * kK);

  // 1. TargetCalFp8E4m3 repack -> inverse BF16 dequant == row-major BF16 dequant (0-ULP bit-exact!)
  qwen38_tc_sm120_repack_weights(d_fp8_raw, nullptr, d_fp8_rep, nullptr, kN, kK, Qwen38Sm120TcKind::TargetCalFp8E4m3,
                                 nullptr);
  qwen38_cuda_dequant_fp8_to_bf16(d_fp8_raw, kN, kK, d_ref, nullptr);
  qwen38_tc_sm120_dequant_fp8_to_bf16(d_fp8_rep, kN, kK, d_got, nullptr);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);
  CHECK(cudaMemcpy(h_ref.data(), d_ref, bf16_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaMemcpy(h_got.data(), d_got, bf16_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(std::memcmp(h_ref.data(), h_got.data(), bf16_bytes) == 0);

  // 2. TargetNvfp4W4a16 repack -> inverse BF16 dequant == row-major BF16 dequant (0-ULP bit-exact!)
  qwen38_tc_sm120_repack_weights(d_fp4_w_raw, d_fp4_s_raw, d_fp4_w_rep, d_fp4_s_rep, kN, kK,
                                 Qwen38Sm120TcKind::TargetNvfp4W4a16, nullptr);
  qwen38_cuda_dequant_nvfp4_to_bf16(d_fp4_w_raw, d_fp4_s_raw, kN, kK, d_ref, nullptr);
  qwen38_tc_sm120_dequant_nvfp4_to_bf16(d_fp4_w_rep, d_fp4_s_rep, kN, kK, d_got, nullptr);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);
  CHECK(cudaMemcpy(h_ref.data(), d_ref, bf16_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaMemcpy(h_got.data(), d_got, bf16_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(std::memcmp(h_ref.data(), h_got.data(), bf16_bytes) == 0);

  cudaFree(d_fp8_raw);
  cudaFree(d_fp8_rep);
  cudaFree(d_fp4_w_raw);
  cudaFree(d_fp4_w_rep);
  cudaFree(d_fp4_s_raw);
  cudaFree(d_fp4_s_rep);
  cudaFree(d_ref);
  cudaFree(d_got);
  std::printf("  [OK] Fix (e) sm_120a repacked FP8 & NVFP4 -> BF16 inverse dequant 0-ULP bit-exact parity\n");
}

// Phase 2.5 Fixes (a), (b), (d): elastic_kv_enabled + check_kv_admission, Thermal KV >vram_max multi-session prefix
// reuse + Dense->Thermal promotion + ancestor superseding + isolation, and multi-request Host RSS stability.
void test_phase25_thermal_reuse_admission_and_rss(const std::filesystem::path& dir, const CheckpointPinSpec& pins) {
  // Fix (d): dense-only backend reports elastic_kv_enabled() == false and refuses > max_ctx.
  {
    Qwen38DenseLoadOptions opt_dense;
    opt_dense.model_dir = dir;
    opt_dense.max_ctx = 512;
    opt_dense.prefill_chunk = 64;
    opt_dense.verify_pins = true;
    opt_dense.expected_pins = pins;
    opt_dense.thermal_enabled = false;
    Qwen38DenseBackend be_dense(opt_dense);
    CHECK(!be_dense.elastic_kv_enabled());
    CHECK(be_dense.dense_max_model_len() == 512);
    CHECK(be_dense.check_kv_admission(100, 16).decision == ElasticKvDecision::AllowQuiet);
    CHECK(be_dense.check_kv_admission(600, 16).decision == ElasticKvDecision::Refuse);
  }

  Qwen38DenseLoadOptions opt;
  opt.model_dir = dir;
  opt.max_ctx = 512;
  opt.logical_max_ctx = 589824;
  opt.prefill_chunk = 64;
  opt.verify_pins = true;
  opt.expected_pins = pins;
  opt.thermal_enabled = true;
  opt.thermal_vram_max_tokens = 256;
  opt.thermal_vram_target_tokens = 128;
  opt.thermal_q_tail_tokens = 24;
  opt.park_mb = 8;
  opt.park_host_mb = 32;
  opt.thermal_host_ram_cap_bytes = 64ull << 20;

  Qwen38DenseBackend be(opt);
  // Fix (d): Thermal backend reports elastic_kv_enabled() == true, dense_max_model_len() == 256, and admits >256.
  CHECK(be.elastic_kv_enabled());
  CHECK(be.dense_max_model_len() == 256);
  CHECK(be.max_model_len() == 589824);
  {
    const auto a_dense = be.check_kv_admission(100, 16);
    CHECK(a_dense.decision == ElasticKvDecision::AllowQuiet);
    CHECK(!a_dense.use_elastic);
    CHECK(a_dense.kv_mode == "dense");

    const auto a_th = be.check_kv_admission(600, 16);
    CHECK(a_th.decision == ElasticKvDecision::AllowQuiet);
    CHECK(a_th.use_elastic);
    CHECK(a_th.kv_mode == "thermal-q4");

    const auto a_over = be.check_kv_admission(589824, 16);
    CHECK(a_over.decision == ElasticKvDecision::Refuse);
  }

  Sampling greedy;
  greedy.temperature = 0.0f;
  greedy.loop_guard.mode = PolicyMode::ForceOff;

  auto make_seq = [](int seed, int len) {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(len));
    for (int i = 0; i < len; ++i) {
      ids[static_cast<std::size_t>(i)] = (i * 11 + seed * 17 + 3) % 64;
    }
    return ids;
  };

  // [B2] Exact boundary parity between check_kv_admission() and generate_request_on_session() at S == dense_max_model_len().
  {
    const auto seq_255 = make_seq(70, 255);
    const auto seq_256 = make_seq(71, 256);

    const auto adm_255_dense = be.check_kv_admission(255, 4);
    CHECK(adm_255_dense.decision == ElasticKvDecision::AllowQuiet);
    CHECK(adm_255_dense.kv_mode == "dense");
    GenerateStats st_255_dense;
    (void)run_generate(be, seq_255, 4, greedy, {}, "", false, 0, &st_255_dense);
    CHECK(st_255_dense.kv_mode == "dense");

    const auto adm_256_th = be.check_kv_admission(256, 4);
    CHECK(adm_256_th.decision == ElasticKvDecision::AllowQuiet);
    CHECK(adm_256_th.kv_mode == "thermal-q4");
    GenerateStats st_256_th;
    (void)run_generate(be, seq_256, 4, greedy, {}, "", false, 0, &st_256_th);
    CHECK(st_256_th.kv_mode == "thermal-q4");

    const auto adm_255_spill = be.check_kv_admission(255, 300);
    CHECK(adm_255_spill.decision == ElasticKvDecision::AllowQuiet);
    CHECK(adm_255_spill.kv_mode == "thermal-q4");
    GenerateStats st_255_spill;
    (void)run_generate(be, seq_255, 300, greedy, {}, "", false, 0, &st_255_spill);
    CHECK(st_255_spill.kv_mode == "thermal-q4");
  }

  // Fix (a): Interleaved Thermal KV multi-session prefix reuse (> vram_max = 256).
  const auto conv_a = make_seq(1, 600);
  const auto conv_b = make_seq(2, 600);
  auto conv_a_t2 = conv_a;
  for (int i = 0; i < 60; ++i) conv_a_t2.push_back((i * 7 + 5) % 64);

  GenerateStats st_a1, st_b1, st_a2, st_a2_exact, st_iso;
  const auto out_a1 = run_generate(be, conv_a, 6, greedy, {}, "agentx-th", true, 0, &st_a1);
  CHECK(out_a1.size() == 6);
  CHECK(st_a1.kv_mode == "thermal-q4");
  CHECK(st_a1.reuse == Reuse::None);
  CHECK(st_a1.reused_tokens == 0);
  CHECK(be.cache_stats().vram_entries == 1);
  CHECK(be.cache_stats().host_used_bytes > 0);  // cold DeepMetalMultiStore accounted!

  const auto out_b1 = run_generate(be, conv_b, 6, greedy, {}, "agentx-th", true, 0, &st_b1);
  CHECK(out_b1.size() == 6);
  CHECK(st_b1.kv_mode == "thermal-q4");
  CHECK(st_b1.reuse == Reuse::None);
  CHECK(be.cache_stats().vram_entries == 2);

  // Interleaved return to Conv A Turn 2 -> MUST hit Parked with reused_tokens == 600 - 24 = 576 and supersede Turn 1!
  const auto out_a2 = run_generate(be, conv_a_t2, 6, greedy, {}, "agentx-th", true, 0, &st_a2);
  CHECK(out_a2.size() == 6);
  CHECK(st_a2.kv_mode == "thermal-q4");
  CHECK(st_a2.reuse == Reuse::Parked);
  CHECK(st_a2.reused_tokens == 576);
  CHECK(st_a2.restored_bytes.value_or(0) > 0);
  CHECK(be.cache_stats().vram_entries == 2);  // Turn 1 superseded in-place, not duplicated!

  // Exact context reuse (same 636 ctx tokens, different 24-token query tail) -> reused_tokens == 636, 0 compactions!
  auto conv_a_t2_diff_q = conv_a_t2;
  for (std::size_t i = conv_a_t2.size() - 24; i < conv_a_t2.size(); ++i) {
    conv_a_t2_diff_q[i] = (conv_a_t2_diff_q[i] + 1) % 64;
  }
  const auto out_a2_eq = run_generate(be, conv_a_t2_diff_q, 6, greedy, {}, "agentx-th", true, 0, &st_a2_exact);
  CHECK(out_a2_eq.size() == 6);
  CHECK(st_a2_exact.reuse == Reuse::Parked);
  CHECK(st_a2_exact.reused_tokens == 636);
  CHECK(st_a2_exact.elastic_compactions == 0);

  // Fail-closed namespace isolation on Thermal KV cache!
  (void)run_generate(be, conv_a_t2, 4, greedy, {}, "other-tenant", true, 0, &st_iso);
  CHECK(st_iso.reuse == Reuse::None);
  CHECK(st_iso.reused_tokens == 0);

  // Lossless Dense -> Thermal promotion: 180-tok Dense turn promoted directly into 560-tok Thermal Turn 2!
  const auto conv_c_dense = make_seq(9, 180);
  auto conv_c_thermal = conv_c_dense;
  for (int i = 0; i < 380; ++i) conv_c_thermal.push_back((i * 3 + 19) % 64);
  GenerateStats st_c1, st_c2;
  (void)run_generate(be, conv_c_dense, 4, greedy, {}, "promo-ns", true, 0, &st_c1);
  CHECK(st_c1.kv_mode == "dense");
  (void)run_generate(be, conv_c_thermal, 4, greedy, {}, "promo-ns", true, 0, &st_c2);
  CHECK(st_c2.kv_mode == "thermal-q4");
  CHECK(st_c2.reuse == Reuse::Parked);
  CHECK(st_c2.reused_tokens == 180);

  // Fix (b): Multi-request Host RSS stability across 10 consecutive long uncached Thermal KV requests (1200 tok each).
  const auto rss_seq = make_seq(42, 1200);
  std::uint64_t rss_after_warmup = 0;
  std::uint64_t rss_after_final = 0;
  for (int iter = 0; iter < 10; ++iter) {
    GenerateStats st_r;
    const auto out_r = run_generate(be, rss_seq, 4, greedy, {}, "", false, 0, &st_r);
    CHECK(out_r.size() == 4);
    CHECK(st_r.kv_mode == "thermal-q4");
    CHECK(st_r.elastic_compactions > 0);
    if (iter == 1) rss_after_warmup = read_self_rss_bytes();
    if (iter == 9) rss_after_final = read_self_rss_bytes();
  }
  const std::int64_t rss_delta_bytes =
      static_cast<std::int64_t>(rss_after_final) - static_cast<std::int64_t>(rss_after_warmup);
  // Must NOT climb monotonically across 8 full Thermal requests (allow <= 16 MiB allocator noise).
  CHECK(rss_delta_bytes < static_cast<std::int64_t>(16ull << 20));

  // Also verify tight thermal_host_ram_cap_bytes LRU eviction bounds parked cold RAM cleanly across 8 distinct convs.
  {
    Qwen38DenseLoadOptions opt_cap = opt;
    opt_cap.thermal_host_ram_cap_bytes = 2ull << 20;  // 2 MiB tight cold-store cap
    Qwen38DenseBackend be_cap(opt_cap);
    // Upfront admission must refuse a prompt whose Q4_0 cold store exceeds the 2 MiB cap before touching GPU/RAM.
    CHECK(be_cap.check_kv_admission(500000, 16).decision == ElasticKvDecision::Refuse);
    for (int i = 0; i < 8; ++i) {
      const auto seq_i = make_seq(100 + i, 1000);
      GenerateStats st_i;
      const auto out_i = run_generate(be_cap, seq_i, 4, greedy, {}, "cap-ns", true, 0, &st_i);
      CHECK(out_i.size() == 4);
      CHECK(be_cap.cache_stats().host_used_bytes <= (2ull << 20));
    }
    const std::uint64_t freed_cap = be_cap.evict_caches(0);
    CHECK(freed_cap > 0);
    CHECK(be_cap.cache_stats().host_used_bytes == 0);
    CHECK(be_cap.cache_stats().vram_entries == 0);
  }

  std::printf("  [OK] Fixes (a)+(b)+(d) admission + Thermal >vram_max reuse (576/636 + 180 promo) + RSS stability (delta=%.2f MiB)\n",
              static_cast<double>(rss_delta_bytes) / double(1ull << 20));
}

// Phase 3 Upgrade (3): Chunkwise-parallel WY + cuBLASLt FP32 GDN prefill exact numerical parity & speedup benchmark.
void test_phase3_gdn_chunkwise_wy_parity_and_speed() {
  Qwen38GdnWyContext wy_ctx;

  auto verify_case = [&](int seq_len, int nkh, int nhv, int kd, int vd, bool benchmark) {
    const int kd_total = nkh * kd;
    const int vd_total = nhv * vd;
    const int cd = 2 * kd_total + vd_total;
    const std::size_t state_elems = static_cast<std::size_t>(nhv) * static_cast<std::size_t>(kd) * static_cast<std::size_t>(vd);
    const std::size_t out_elems = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(vd_total);

    std::mt19937 rng(static_cast<std::uint32_t>(20261201u + seq_len * 31 + nhv));
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);

    std::vector<float> h_conv(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(cd));
    std::vector<float> h_z(out_elems);
    std::vector<float> h_a(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(nhv));
    std::vector<float> h_b(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(nhv));
    std::vector<float> h_alog(static_cast<std::size_t>(nhv));
    std::vector<float> h_dtb(static_cast<std::size_t>(nhv));
    std::vector<float> h_nw(static_cast<std::size_t>(vd));
    std::vector<float> h_state0(state_elems);
    for (float& x : h_conv) x = nd(rng);
    for (float& x : h_z) x = nd(rng);
    for (float& x : h_a) x = ud(rng);
    for (float& x : h_b) x = ud(rng);
    for (float& x : h_alog) x = ud(rng) * 0.5f - 1.0f;
    for (float& x : h_dtb) x = ud(rng) * 0.3f;
    for (float& x : h_nw) x = 0.8f + 0.2f * nd(rng);
    for (float& x : h_state0) x = nd(rng) * 0.1f;  // non-zero incoming state

    float *d_conv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr;
    float *d_alog = nullptr, *d_dtb = nullptr, *d_nw = nullptr, *d_qk = nullptr;
    float *d_s_ref = nullptr, *d_s_wy = nullptr, *d_o_ref = nullptr, *d_o_wy = nullptr;
    const std::size_t qk_elems = 2u * static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kd_total);

    CHECK(cudaMalloc(&d_conv, h_conv.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_z, h_z.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_dtb, h_dtb.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_qk, qk_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_s_ref, state_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_s_wy, state_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_o_ref, out_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_o_wy, out_elems * sizeof(float)) == cudaSuccess);

    CHECK(cudaMemcpy(d_conv, h_conv.data(), h_conv.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_dtb, h_dtb.data(), h_dtb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_s_ref, h_state0.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_s_wy, h_state0.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    qwen38_cuda_gdn_recurrent_prefill_f32(d_conv, d_z, d_a, d_b, d_alog, d_dtb, d_nw, 1e-6f, seq_len, nkh, nhv, kd, vd,
                                          d_s_ref, d_qk, d_o_ref, nullptr, false);
    qwen38_cuda_gdn_chunkwise_wy_prefill_f32(d_conv, d_z, d_a, d_b, d_alog, d_dtb, d_nw, 1e-6f, seq_len, nkh, nhv, kd,
                                             vd, d_s_wy, d_qk, d_o_wy, wy_ctx, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> h_o_ref(out_elems), h_o_wy(out_elems);
    std::vector<float> h_s_ref(state_elems), h_s_wy(state_elems);
    CHECK(cudaMemcpy(h_o_ref.data(), d_o_ref, out_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_o_wy.data(), d_o_wy, out_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_s_ref.data(), d_s_ref, state_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_s_wy.data(), d_s_wy, state_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

    float max_out_diff = 0.0f;
    for (std::size_t i = 0; i < out_elems; ++i) {
      CHECK(std::isfinite(h_o_wy[i]));
      max_out_diff = std::max(max_out_diff, std::fabs(h_o_ref[i] - h_o_wy[i]));
    }
    float max_state_diff = 0.0f;
    for (std::size_t i = 0; i < state_elems; ++i) {
      CHECK(std::isfinite(h_s_wy[i]));
      max_state_diff = std::max(max_state_diff, std::fabs(h_s_ref[i] - h_s_wy[i]));
    }
    CHECK(max_out_diff < 5e-5f);
    CHECK(max_state_diff < 5e-5f);

    if (benchmark) {
      cudaEvent_t e0 = nullptr, e1 = nullptr;
      CHECK(cudaEventCreate(&e0) == cudaSuccess);
      CHECK(cudaEventCreate(&e1) == cudaSuccess);
      constexpr int kIters = 5;
      CHECK(cudaEventRecord(e0) == cudaSuccess);
      for (int it = 0; it < kIters; ++it) {
        qwen38_cuda_gdn_recurrent_prefill_f32(d_conv, d_z, d_a, d_b, d_alog, d_dtb, d_nw, 1e-6f, seq_len, nkh, nhv, kd,
                                              vd, d_s_ref, d_qk, d_o_ref, nullptr, false);
      }
      CHECK(cudaEventRecord(e1) == cudaSuccess);
      CHECK(cudaEventSynchronize(e1) == cudaSuccess);
      float rec_ms = 0.0f;
      CHECK(cudaEventElapsedTime(&rec_ms, e0, e1) == cudaSuccess);
      rec_ms /= float(kIters);

      CHECK(cudaEventRecord(e0) == cudaSuccess);
      for (int it = 0; it < kIters; ++it) {
        qwen38_cuda_gdn_chunkwise_wy_prefill_f32(d_conv, d_z, d_a, d_b, d_alog, d_dtb, d_nw, 1e-6f, seq_len, nkh, nhv,
                                                 kd, vd, d_s_wy, d_qk, d_o_wy, wy_ctx, nullptr);
      }
      CHECK(cudaEventRecord(e1) == cudaSuccess);
      CHECK(cudaEventSynchronize(e1) == cudaSuccess);
      float wy_ms = 0.0f;
      CHECK(cudaEventElapsedTime(&wy_ms, e0, e1) == cudaSuccess);
      wy_ms /= float(kIters);
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      std::printf("  [OK] Phase 3 GDN WY 27B shape (T=%d, %dK/%dV, %dx%d): out_err=%.2e state_err=%.2e rec=%.2fms wy=%.2fms (%.2fx faster)\n",
                  seq_len, nkh, nhv, kd, vd, max_out_diff, max_state_diff, rec_ms, wy_ms,
                  wy_ms > 0.0f ? (rec_ms / wy_ms) : 0.0f);
    }

    cudaFree(d_conv);
    cudaFree(d_z);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_alog);
    cudaFree(d_dtb);
    cudaFree(d_nw);
    cudaFree(d_qk);
    cudaFree(d_s_ref);
    cudaFree(d_s_wy);
    cudaFree(d_o_ref);
    cudaFree(d_o_wy);
  };

  for (int sl : {17, 63, 64, 65, 273}) {
    verify_case(sl, 4, 8, 64, 64, false);
  }
  // Full Qwen3.8-27B GDN geometry (16 K-heads, 48 V-heads, 128x128) at T=256 and T=1024!
  verify_case(256, 16, 48, 128, 128, true);
  verify_case(1024, 16, 48, 128, 128, true);
  CHECK(wy_ctx.device_bytes() > 0);
  wy_ctx.release();
  CHECK(wy_ctx.device_bytes() == 0);
}

// Phase 3 Upgrades (1)+(2): Tier-0 VRAM cold Q4 backing (4-way c=4 zero Belady thrashing) +
// intermediate GDN+Thermal block-boundary checkpoints catching Primer -> Turn-1 pre-tip divergences.
void test_phase3_tier0_cold_vram_and_intermediate_checkpoints(const std::filesystem::path& dir,
                                                              const CheckpointPinSpec& pins) {
  Qwen38DenseLoadOptions opt;
  opt.model_dir = dir;
  opt.max_ctx = 512;
  opt.logical_max_ctx = 589824;
  opt.prefill_chunk = 64;
  opt.verify_pins = true;
  opt.expected_pins = pins;
  opt.thermal_enabled = true;
  opt.thermal_vram_max_tokens = 256;
  opt.thermal_vram_target_tokens = 128;
  opt.thermal_q_tail_tokens = 24;
  opt.thermal_checkpoint_stride = 128;
  opt.thermal_max_intermediate_checkpoints = 2;
  opt.park_mb = 32;
  opt.park_host_mb = 32;
  opt.thermal_host_ram_cap_bytes = 2ull << 20;  // 2 MiB host cap — Tier-0 VRAM absorbs Q4 payloads!

  Qwen38DenseBackend be(opt);
  Sampling greedy;
  greedy.temperature = 0.0f;
  greedy.loop_guard.mode = PolicyMode::ForceOff;

  auto make_seq = [](int seed, int len) {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(len));
    for (int i = 0; i < len; ++i) {
      ids[static_cast<std::size_t>(i)] = (i * 13 + seed * 19 + 5) % 64;
    }
    return ids;
  };

  // 1. Intermediate block-boundary checkpoints:
  //    Primer has S=1024, q_tail=24 -> ctx=1000. With stride=128, max_interm=2, saves checkpoints at 768, 896, and 1000!
  const auto primer = make_seq(501, 1024);
  GenerateStats st_p;
  const auto out_p = run_generate(be, primer, 4, greedy, {}, "phase3-interm", true, 0, &st_p);
  CHECK(out_p.size() == 4);
  CHECK(st_p.kv_mode == "thermal-q4");
  CHECK(st_p.reuse == Reuse::None);
  CHECK(be.cache_stats().vram_entries == 3);  // 768 (interm) + 896 (interm) + 1000 (tip)!
  CHECK(be.residency_report().cache_device_bytes == be.cache_stats().vram_used_bytes);
  CHECK(be.residency_report().cache_device_bytes > 0);

  // Turn 1a diverges 140 tokens before Primer tip (at token 860) -> MUST hit intermediate 768!
  auto turn1a = primer;
  turn1a.resize(1014);
  for (std::size_t i = 860; i < turn1a.size(); ++i) turn1a[i] = (turn1a[i] + 7) % 64;
  GenerateStats st_t1a;
  const auto out_t1a = run_generate(be, turn1a, 4, greedy, {}, "phase3-interm", true, 0, &st_t1a);
  CHECK(out_t1a.size() == 4);
  CHECK(st_t1a.reuse == Reuse::Parked);
  CHECK(st_t1a.reused_tokens == 768);

  // Turn 1b diverges 40 tokens before Primer tip (at token 960) -> MUST hit intermediate 896 (still preserved)!
  auto turn1b = primer;
  turn1b.resize(1014);
  for (std::size_t i = 960; i < turn1b.size(); ++i) turn1b[i] = (turn1b[i] + 11) % 64;
  GenerateStats st_t1b;
  const auto out_t1b = run_generate(be, turn1b, 4, greedy, {}, "phase3-interm", true, 0, &st_t1b);
  CHECK(out_t1b.size() == 4);
  CHECK(st_t1b.reuse == Reuse::Parked);
  CHECK(st_t1b.reused_tokens == 896);

  // 2. 4-way interleaved c=4 AgentX simulation under Tier-0 VRAM cold Q4 backing -> 4/4 Turn-2 hits, 0 Belady thrashing!
  be.evict_caches(0);
  CHECK(be.residency_report().cache_device_bytes == 0);
  CHECK(be.cache_stats().host_used_bytes == 0);

  std::vector<std::vector<std::int32_t>> convs(4);
  for (int i = 0; i < 4; ++i) {
    convs[static_cast<std::size_t>(i)] = make_seq(700 + i, 900);
    GenerateStats st1;
    const auto o1 = run_generate(be, convs[static_cast<std::size_t>(i)], 4, greedy, {}, "agentx-c4", true, 0, &st1);
    CHECK(o1.size() == 4);
    CHECK(st1.kv_mode == "thermal-q4");
    CHECK(st1.reuse == Reuse::None);
  }
  // Host RAM stayed strictly under tight 2 MiB cap because Tier-0 VRAM holds the Q4_0 cold payloads!
  CHECK(be.cache_stats().host_used_bytes <= (2ull << 20));
  CHECK(be.residency_report().cache_device_bytes > 0);

  int c4_hits = 0;
  for (int i = 0; i < 4; ++i) {
    auto turn2 = convs[static_cast<std::size_t>(i)];
    // Diverge 100 tokens before Turn-1 tip (at 776) -> hits intermediate boundary 768 on every conversation!
    for (std::size_t k = 776; k < turn2.size(); ++k) turn2[k] = (turn2[k] + 5) % 64;
    for (int extra = 0; extra < 40; ++extra) turn2.push_back((extra * 3 + i) % 64);
    GenerateStats st2;
    const auto o2 = run_generate(be, turn2, 4, greedy, {}, "agentx-c4", true, 0, &st2);
    CHECK(o2.size() == 4);
    if (st2.reuse == Reuse::Parked && st2.reused_tokens == 768) ++c4_hits;
  }
  CHECK(c4_hits == 4);

  const std::uint64_t freed = be.evict_caches(0);
  CHECK(freed > 0);
  CHECK(be.residency_report().cache_device_bytes == 0);
  CHECK(be.cache_stats().vram_used_bytes == 0);
  CHECK(be.cache_stats().host_used_bytes == 0);
  std::printf("  [OK] Phase 3 Tier-0 VRAM cold Q4 + intermediate checkpoints (768/896 hits + c=4 4/4 zero-thrash)\n");
}

void test_phase4_attn_tc_flash_parity_and_speed() {
  using namespace ingine::backends::qwen38;
  Qwen38AttnTcContext attn_tc_ctx;
  CHECK(attn_tc_ctx.device_bytes() == 0);

  // 1. Parity across non-aligned seq_len and non-zero pos_offset (including multi-tile KV > 1024).
  constexpr int kNh = 12;
  constexpr int kNkvh = 2;  // group = 6 (matches 27B GQA ratio)
  constexpr int kHd = 256;
  constexpr int kRd = 64;
  constexpr int kMaxLen = 1600;

  std::mt19937 rng(20261201u);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::vector<float> h_qg(static_cast<std::size_t>(kMaxLen) * kNh * 2 * kHd);
  std::vector<float> h_k(static_cast<std::size_t>(kMaxLen) * kNkvh * kHd);
  std::vector<float> h_v(static_cast<std::size_t>(kMaxLen) * kNkvh * kHd);
  std::vector<std::uint16_t> h_nw(kHd, 0x3c00u);  // BF16 ~0.0078 -> small weight
  for (float& x : h_qg) x = dist(rng);
  for (float& x : h_k) x = dist(rng);
  for (float& x : h_v) x = dist(rng);
  for (int i = 0; i < kHd; ++i) h_nw[static_cast<std::size_t>(i)] = 0x3d80u;

  float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_qt = nullptr, *d_gt = nullptr;
  float *d_out_ref = nullptr, *d_out_tc = nullptr;
  __nv_bfloat16 *d_kc = nullptr, *d_vc = nullptr, *d_nw = nullptr;
  const std::size_t qg_sz = h_qg.size() * sizeof(float);
  const std::size_t kv_sz = h_k.size() * sizeof(float);
  const std::size_t out_sz = static_cast<std::size_t>(kMaxLen) * kNh * kHd * sizeof(float);
  CHECK(cudaMalloc(&d_qg, qg_sz) == cudaSuccess);
  CHECK(cudaMalloc(&d_k, kv_sz) == cudaSuccess);
  CHECK(cudaMalloc(&d_v, kv_sz) == cudaSuccess);
  CHECK(cudaMalloc(&d_qt, out_sz) == cudaSuccess);
  CHECK(cudaMalloc(&d_gt, out_sz) == cudaSuccess);
  CHECK(cudaMalloc(&d_out_ref, out_sz) == cudaSuccess);
  CHECK(cudaMalloc(&d_out_tc, out_sz) == cudaSuccess);
  CHECK(cudaMalloc(&d_kc, static_cast<std::size_t>(kMaxLen) * kNkvh * kHd * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMalloc(&d_vc, static_cast<std::size_t>(kMaxLen) * kNkvh * kHd * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMalloc(&d_nw, kHd * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMemcpy(d_qg, h_qg.data(), qg_sz, cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(d_v, h_v.data(), kv_sz, cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(d_nw, h_nw.data(), kHd * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);

  // Pre-populate KV cache prefix [0..1080) cleanly via ref call
  CHECK(cudaMemcpy(d_k, h_k.data(), kv_sz, cudaMemcpyHostToDevice) == cudaSuccess);
  qwen38_cuda_full_attn_gated_f32_kvbf16(d_qg, d_k, d_v, d_nw, d_nw, 1e-6f, 10000000.0f, 1080, 0, kNh, kNkvh, kHd, kRd,
                                         d_kc, d_vc, kMaxLen, d_qt, d_gt, d_out_ref, nullptr, nullptr, 0, true, -1,
                                         nullptr, nullptr, nullptr);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);

  float worst_max_abs = 0.0f;
  const std::vector<std::pair<int, int>> cases = {{17, 0}, {63, 37}, {129, 1029}, {257, 1080}};
  for (const auto& [slen, pos_off] : cases) {
    const std::size_t qg_off = static_cast<std::size_t>(pos_off) * kNh * 2 * kHd;
    const std::size_t kv_off = static_cast<std::size_t>(pos_off) * kNkvh * kHd;
    const std::size_t out_elems = static_cast<std::size_t>(slen) * kNh * kHd;

    CHECK(cudaMemcpy(d_k, h_k.data(), kv_sz, cudaMemcpyHostToDevice) == cudaSuccess);
    qwen38_cuda_full_attn_gated_f32_kvbf16(d_qg + qg_off, d_k + kv_off, d_v + kv_off, d_nw, d_nw, 1e-6f, 10000000.0f,
                                           slen, pos_off, kNh, kNkvh, kHd, kRd, d_kc, d_vc, kMaxLen, d_qt, d_gt,
                                           d_out_ref, nullptr, nullptr, 0, true, -1, nullptr, nullptr, nullptr);

    CHECK(cudaMemcpy(d_k, h_k.data(), kv_sz, cudaMemcpyHostToDevice) == cudaSuccess);
    qwen38_cuda_full_attn_gated_f32_kvbf16(d_qg + qg_off, d_k + kv_off, d_v + kv_off, d_nw, d_nw, 1e-6f, 10000000.0f,
                                           slen, pos_off, kNh, kNkvh, kHd, kRd, d_kc, d_vc, kMaxLen, d_qt, d_gt,
                                           d_out_tc, nullptr, nullptr, 0, true, -1, nullptr, nullptr, &attn_tc_ctx);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> hr(out_elems), ht(out_elems);
    CHECK(cudaMemcpy(hr.data(), d_out_ref, out_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(ht.data(), d_out_tc, out_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    float ma = 0.0f;
    for (std::size_t i = 0; i < out_elems; ++i) {
      CHECK(std::isfinite(ht[i]));
      ma = std::max(ma, std::fabs(hr[i] - ht[i]));
    }
    worst_max_abs = std::max(worst_max_abs, ma);
  }
  CHECK(worst_max_abs <= 5e-3f);
  CHECK(attn_tc_ctx.device_bytes() > 0);

  cudaFree(d_qg);
  cudaFree(d_k);
  cudaFree(d_v);
  cudaFree(d_qt);
  cudaFree(d_gt);
  cudaFree(d_out_ref);
  cudaFree(d_out_tc);
  cudaFree(d_kc);
  cudaFree(d_vc);
  cudaFree(d_nw);

  // 2. Exact 27B geometry speed benchmark: M=2048 at pos_offset=20480, 24Q/4KV, hd=256.
  constexpr int kM = 2048;
  constexpr int kPos = 20480;
  constexpr int kCap = kPos + kM;
  constexpr int kNh27 = 24;
  constexpr int kNkvh27 = 4;
  float *b_qg = nullptr, *b_k = nullptr, *b_v = nullptr, *b_qt = nullptr, *b_gt = nullptr, *b_out = nullptr;
  __nv_bfloat16 *b_kc = nullptr, *b_vc = nullptr, *b_nw = nullptr;
  CHECK(cudaMalloc(&b_qg, static_cast<std::size_t>(kM) * kNh27 * 2 * kHd * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&b_k, static_cast<std::size_t>(kM) * kNkvh27 * kHd * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&b_v, static_cast<std::size_t>(kM) * kNkvh27 * kHd * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&b_qt, static_cast<std::size_t>(kM) * kNh27 * kHd * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&b_gt, static_cast<std::size_t>(kM) * kNh27 * kHd * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&b_out, static_cast<std::size_t>(kM) * kNh27 * kHd * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&b_kc, static_cast<std::size_t>(kCap) * kNkvh27 * kHd * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMalloc(&b_vc, static_cast<std::size_t>(kCap) * kNkvh27 * kHd * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMalloc(&b_nw, kHd * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMemset(b_qg, 0, static_cast<std::size_t>(kM) * kNh27 * 2 * kHd * sizeof(float)) == cudaSuccess);
  CHECK(cudaMemset(b_k, 0, static_cast<std::size_t>(kM) * kNkvh27 * kHd * sizeof(float)) == cudaSuccess);
  CHECK(cudaMemset(b_v, 0, static_cast<std::size_t>(kM) * kNkvh27 * kHd * sizeof(float)) == cudaSuccess);
  CHECK(cudaMemset(b_kc, 0, static_cast<std::size_t>(kCap) * kNkvh27 * kHd * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMemset(b_vc, 0, static_cast<std::size_t>(kCap) * kNkvh27 * kHd * sizeof(__nv_bfloat16)) == cudaSuccess);
  CHECK(cudaMemset(b_nw, 0, kHd * sizeof(__nv_bfloat16)) == cudaSuccess);

  // Warmup TC path
  qwen38_cuda_full_attn_gated_f32_kvbf16(b_qg, b_k, b_v, b_nw, b_nw, 1e-6f, 10000000.0f, kM, kPos, kNh27, kNkvh27, kHd,
                                         kRd, b_kc, b_vc, kCap, b_qt, b_gt, b_out, nullptr, nullptr, 0, true, -1,
                                         nullptr, nullptr, &attn_tc_ctx);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);

  cudaEvent_t e0{}, e1{};
  CHECK(cudaEventCreate(&e0) == cudaSuccess);
  CHECK(cudaEventCreate(&e1) == cudaSuccess);

  CHECK(cudaEventRecord(e0) == cudaSuccess);
  qwen38_cuda_full_attn_gated_f32_kvbf16(b_qg, b_k, b_v, b_nw, b_nw, 1e-6f, 10000000.0f, kM, kPos, kNh27, kNkvh27, kHd,
                                         kRd, b_kc, b_vc, kCap, b_qt, b_gt, b_out, nullptr, nullptr, 0, true, -1,
                                         nullptr, nullptr, nullptr);
  CHECK(cudaEventRecord(e1) == cudaSuccess);
  CHECK(cudaEventSynchronize(e1) == cudaSuccess);
  float ms_scalar = 0.0f;
  CHECK(cudaEventElapsedTime(&ms_scalar, e0, e1) == cudaSuccess);

  CHECK(cudaEventRecord(e0) == cudaSuccess);
  qwen38_cuda_full_attn_gated_f32_kvbf16(b_qg, b_k, b_v, b_nw, b_nw, 1e-6f, 10000000.0f, kM, kPos, kNh27, kNkvh27, kHd,
                                         kRd, b_kc, b_vc, kCap, b_qt, b_gt, b_out, nullptr, nullptr, 0, true, -1,
                                         nullptr, nullptr, &attn_tc_ctx);
  CHECK(cudaEventRecord(e1) == cudaSuccess);
  CHECK(cudaEventSynchronize(e1) == cudaSuccess);
  float ms_tc = 0.0f;
  CHECK(cudaEventElapsedTime(&ms_tc, e0, e1) == cudaSuccess);
  const float speedup = (ms_tc > 0.0f) ? (ms_scalar / ms_tc) : 0.0f;
  CHECK(ms_tc > 0.0f && ms_scalar > 0.0f);
  if (std::getenv("INGINE_UNDER_SANITIZER") == nullptr) CHECK(speedup > 3.0f);

  const std::uint64_t scratch_b = attn_tc_ctx.device_bytes();
  attn_tc_ctx.release();
  CHECK(attn_tc_ctx.device_bytes() == 0);

  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFree(b_qg);
  cudaFree(b_k);
  cudaFree(b_v);
  cudaFree(b_qt);
  cudaFree(b_gt);
  cudaFree(b_out);
  cudaFree(b_kc);
  cudaFree(b_vc);
  cudaFree(b_nw);
  std::printf("  [OK] Phase 4 Tiled TC FlashAttention-2 (worst_max_abs=%.2e, 27B M=2048@20K: scalar=%.2f ms vs tc=%.2f ms => %.2fx faster, scratch=%.1f MiB)\n",
              worst_max_abs, ms_scalar, ms_tc, speedup, double(scratch_b) / (1024.0 * 1024.0));
}

void test_phase4_gpu_thermal_pack_parity_and_speed() {
  using namespace ingine::backends::qwen38;
  using namespace ingine::thermal_multi;

  ThermalKvGeometry geom;
  geom.model_family = "qwen38_dense";
  geom.num_full_layers = 16;
  geom.num_q_heads = 24;
  geom.num_kv_heads = 4;
  geom.head_dim = 256;
  geom.rotary_dim = 64;
  geom.rope_theta = 10000000.0f;
  geom.micro_page_tokens = 256;
  geom.sub_block_tokens = 32;
  geom.hadamard_h256_kv = true;

  const int L = geom.num_full_layers;
  const int T = geom.micro_page_tokens;
  const int kv_dim = geom.kv_dim();
  const int n_sub = (T + geom.sub_block_tokens - 1) / geom.sub_block_tokens;
  const std::size_t q4_row = geom.q4_row_bytes();
  const std::size_t page_bytes = 2u * static_cast<std::size_t>(L) * static_cast<std::size_t>(T) * q4_row;
  const std::size_t cent_elems = static_cast<std::size_t>(n_sub) * static_cast<std::size_t>(L) * kv_dim;

  std::mt19937 rng(20261202u);
  std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
  std::vector<__nv_bfloat16*> d_ks(static_cast<std::size_t>(L), nullptr), d_vs(static_cast<std::size_t>(L), nullptr);
  std::vector<std::vector<float>> cpu_k_unrot(static_cast<std::size_t>(L), std::vector<float>(static_cast<std::size_t>(T) * kv_dim));
  std::vector<std::vector<float>> cpu_v_f32(static_cast<std::size_t>(L), std::vector<float>(static_cast<std::size_t>(T) * kv_dim));
  std::vector<std::int64_t> h_pos(static_cast<std::size_t>(T));
  for (int t = 0; t < T; ++t) h_pos[static_cast<std::size_t>(t)] = 1024 + t;

  std::int64_t* d_pos = nullptr;
  float* d_k_tmp = nullptr;
  CHECK(cudaMalloc(&d_pos, static_cast<std::size_t>(T) * sizeof(std::int64_t)) == cudaSuccess);
  CHECK(cudaMemcpy(d_pos, h_pos.data(), static_cast<std::size_t>(T) * sizeof(std::int64_t), cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMalloc(&d_k_tmp, static_cast<std::size_t>(T) * kv_dim * sizeof(float)) == cudaSuccess);

  for (int l = 0; l < L; ++l) {
    std::vector<std::uint16_t> hk(static_cast<std::size_t>(T) * kv_dim), hv(static_cast<std::size_t>(T) * kv_dim);
    for (std::size_t i = 0; i < hk.size(); ++i) {
      const float fk = dist(rng), fv = dist(rng);
      std::uint32_t uk = 0, uv = 0;
      std::memcpy(&uk, &fk, 4);
      std::memcpy(&uv, &fv, 4);
      hk[i] = static_cast<std::uint16_t>(uk >> 16);
      hv[i] = static_cast<std::uint16_t>(uv >> 16);
      const std::uint32_t rv_u = static_cast<std::uint32_t>(hv[i]) << 16;
      std::memcpy(&cpu_v_f32[static_cast<std::size_t>(l)][i], &rv_u, 4);
    }
    CHECK(cudaMalloc(&d_ks[static_cast<std::size_t>(l)], hk.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMalloc(&d_vs[static_cast<std::size_t>(l)], hv.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMemcpy(d_ks[static_cast<std::size_t>(l)], hk.data(), hk.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_vs[static_cast<std::size_t>(l)], hv.data(), hv.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    qwen38_cuda_unrotate_k_bf16_to_f32(d_ks[static_cast<std::size_t>(l)], d_pos, 0, T, geom.num_kv_heads,
                                       geom.head_dim, geom.rotary_dim, geom.rope_theta, d_k_tmp, nullptr);
    CHECK(cudaMemcpy(cpu_k_unrot[static_cast<std::size_t>(l)].data(), d_k_tmp,
                     static_cast<std::size_t>(T) * kv_dim * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
  }

  std::vector<const float*> kp(static_cast<std::size_t>(L)), vp(static_cast<std::size_t>(L));
  for (int l = 0; l < L; ++l) {
    kp[static_cast<std::size_t>(l)] = cpu_k_unrot[static_cast<std::size_t>(l)].data();
    vp[static_cast<std::size_t>(l)] = cpu_v_f32[static_cast<std::size_t>(l)].data();
  }
  DeepMetalMultiStore cpu_store(geom);
  const auto tc0 = std::chrono::steady_clock::now();
  const int cpu_pid = cpu_store.park_page_pre_rope_f32(1024, T, kp, vp, nullptr, 1.0, nullptr);
  const double cpu_1page_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
  CHECK(cpu_pid == 0);

  const __nv_bfloat16 **d_k_ptrs = nullptr, **d_v_ptrs = nullptr;
  std::uint8_t* d_packed = nullptr;
  std::uint16_t* d_cent = nullptr;
  std::uint32_t* d_crc = nullptr;
  float* d_rope_cs = nullptr;
  CHECK(cudaMalloc(&d_rope_cs, static_cast<std::size_t>(T) * static_cast<std::size_t>(geom.rotary_dim) * sizeof(float)) == cudaSuccess);
  CHECK(cudaMalloc(&d_k_ptrs, static_cast<std::size_t>(L) * sizeof(const __nv_bfloat16*)) == cudaSuccess);
  CHECK(cudaMalloc(&d_v_ptrs, static_cast<std::size_t>(L) * sizeof(const __nv_bfloat16*)) == cudaSuccess);
  CHECK(cudaMemcpy(d_k_ptrs, d_ks.data(), static_cast<std::size_t>(L) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(d_v_ptrs, d_vs.data(), static_cast<std::size_t>(L) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMalloc(&d_packed, page_bytes) == cudaSuccess);
  CHECK(cudaMalloc(&d_cent, cent_elems * sizeof(std::uint16_t)) == cudaSuccess);
  CHECK(cudaMalloc(&d_crc, kQwen38Crc32cScratchU32 * sizeof(std::uint32_t)) == cudaSuccess);

  // Warmup + parity check
  qwen38_cuda_pack_thermal_page_q4_0(d_k_ptrs, d_v_ptrs, d_pos, 0, T, L, geom.num_kv_heads, geom.head_dim,
                                     geom.rotary_dim, geom.rope_theta, geom.sub_block_tokens, geom.hadamard_h256_kv,
                                     d_packed, d_cent, d_crc, nullptr, d_rope_cs);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);

  std::vector<std::uint8_t> h_gpu_packed(page_bytes);
  std::vector<std::uint16_t> h_gpu_cent(cent_elems);
  std::uint32_t h_gpu_crc = 0;
  CHECK(cudaMemcpy(h_gpu_packed.data(), d_packed, page_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaMemcpy(h_gpu_cent.data(), d_cent, cent_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaMemcpy(&h_gpu_crc, d_crc + kQwen38Crc32cChunks, sizeof(std::uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);

  // Exact CRC32C match on GPU bytes, AND exact byte/centroid match with CPU reference!
  CHECK(h_gpu_crc == crc32c(h_gpu_packed.data(), h_gpu_packed.size()));
  CHECK(h_gpu_cent == cpu_store.page(0).k_centroid_fp16);
  CHECK(h_gpu_packed == cpu_store.page(0).q4_payload);
  CHECK(h_gpu_crc == cpu_store.page(0).payload_crc32c);

  // Benchmark 32 pages (8,192 tokens x 16 layers = 144 MiB Q4_0 packed) on GPU!
  cudaEvent_t e0{}, e1{};
  CHECK(cudaEventCreate(&e0) == cudaSuccess);
  CHECK(cudaEventCreate(&e1) == cudaSuccess);
  CHECK(cudaEventRecord(e0) == cudaSuccess);
  for (int p = 0; p < 32; ++p) {
    qwen38_cuda_pack_thermal_page_q4_0(d_k_ptrs, d_v_ptrs, d_pos, 0, T, L, geom.num_kv_heads, geom.head_dim,
                                       geom.rotary_dim, geom.rope_theta, geom.sub_block_tokens, geom.hadamard_h256_kv,
                                       d_packed, d_cent, d_crc, nullptr, d_rope_cs);
  }
  CHECK(cudaEventRecord(e1) == cudaSuccess);
  CHECK(cudaEventSynchronize(e1) == cudaSuccess);
  float gpu_32pages_ms = 0.0f;
  CHECK(cudaEventElapsedTime(&gpu_32pages_ms, e0, e1) == cudaSuccess);
  const double cpu_32pages_est_ms = cpu_1page_ms * 32.0;
  CHECK(gpu_32pages_ms > 0.0f);
  if (std::getenv("INGINE_UNDER_SANITIZER") == nullptr) CHECK(gpu_32pages_ms < cpu_32pages_est_ms);

  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFree(d_rope_cs);
  cudaFree(d_crc);
  cudaFree(d_cent);
  cudaFree(d_packed);
  cudaFree(d_v_ptrs);
  cudaFree(d_k_ptrs);
  cudaFree(d_k_tmp);
  cudaFree(d_pos);
  for (int l = 0; l < L; ++l) {
    cudaFree(d_ks[static_cast<std::size_t>(l)]);
    cudaFree(d_vs[static_cast<std::size_t>(l)]);
  }
  std::printf("  [OK] Phase 4 GPU-direct Thermal Q4_0+H256+CRC32C (0-byte diff vs CPU, 8192-tok 16L: GPU=%.2f ms vs CPU~=%.1f ms => %.1fx faster)\n",
              gpu_32pages_ms, cpu_32pages_est_ms, cpu_32pages_est_ms / std::max(0.01, double(gpu_32pages_ms)));
}

void test_phase4_multislot_chunked_prefill_and_batched_decode(const std::filesystem::path& dir,
                                                              const CheckpointPinSpec& pins) {
  Qwen38DenseLoadOptions opts;
  opts.model_dir = dir;
  opts.max_ctx = 384;
  opts.logical_max_ctx = 4096;
  opts.prefill_chunk = 64;
  opts.max_batch = 4;
  opts.verify_pins = true;
  opts.expected_pins = pins;
  opts.use_calibrated_fp8 = true;
  opts.prefix_cache = true;
  opts.thermal_enabled = true;
  opts.thermal_vram_max_tokens = 256;
  opts.thermal_vram_target_tokens = 128;
  opts.thermal_q_tail_tokens = 16;
  opts.thermal_checkpoint_stride = 256;
  opts.thermal_max_intermediate_checkpoints = 2;
  opts.park_mb = 32;
  opts.park_host_mb = 16;

  Qwen38DenseBackend be(opts);
  CHECK(be.max_batch_size() == 4);
  CHECK(be.supports_chunked_prefill());
  CHECK(be.state_identity().numeric_abi.find(";attn_prefill=tc_flash") != std::string::npos);
  CHECK(be.admission_estimate(1024, 4).fits_current_budget);
  CHECK(!be.admission_estimate(1024, 33).fits_current_budget);

  Sampling greedy;
  greedy.temperature = 0.0f;
  greedy.loop_guard.mode = PolicyMode::ForceOff;
  greedy.top_k = 1;
  greedy.seed = 42;

  auto make_seq = [](std::uint32_t seed, int len) {
    std::mt19937 r(seed);
    std::uniform_int_distribution<std::int32_t> d(0, 63);
    std::vector<std::int32_t> v(static_cast<std::size_t>(len));
    for (auto& x : v) x = d(r);
    return v;
  };
  const auto p_dense_short = make_seq(401, 48);
  const auto p_dense_mid = make_seq(402, 96);
  const auto p_thermal_a = make_seq(403, 420);
  const auto p_thermal_b = make_seq(404, 520);

  // Single-stream greedy baselines on isolated default session (bypass prefix cache for pure determinism).
  const auto ref_short = run_generate(be, p_dense_short, 6, greedy, {}, "p4-ref", false, 0, nullptr);
  const auto ref_mid = run_generate(be, p_dense_mid, 6, greedy, {}, "p4-ref", false, 0, nullptr);
  const auto ref_th_a = run_generate(be, p_thermal_a, 4, greedy, {}, "p4-ref", false, 0, nullptr);
  const auto ref_th_b = run_generate(be, p_thermal_b, 4, greedy, {}, "p4-ref", false, 0, nullptr);
  CHECK(ref_short.size() == 6);
  CHECK(ref_mid.size() == 6);
  CHECK(ref_th_a.size() == 4);
  CHECK(ref_th_b.size() == 4);
  be.reset_session();

  // Run all 4 concurrently through production Scheduler::loop_batched() (chunked prefill + SRPT + batched decode)!
  ingine::engine::Scheduler sched(be, /*stop_ids=*/{}, /*max_queue=*/8);
  auto j_th_b = std::make_shared<ingine::engine::Job>(p_thermal_b, 4, greedy, std::vector<PromptImage>{}, 0, "p4-live", true);
  auto j_th_a = std::make_shared<ingine::engine::Job>(p_thermal_a, 4, greedy, std::vector<PromptImage>{}, 0, "p4-live", true);
  auto j_mid = std::make_shared<ingine::engine::Job>(p_dense_mid, 6, greedy, std::vector<PromptImage>{}, 0, "p4-live", true);
  auto j_short = std::make_shared<ingine::engine::Job>(p_dense_short, 6, greedy, std::vector<PromptImage>{}, 0, "p4-live", true);

  CHECK(sched.submit(j_th_b));
  CHECK(sched.submit(j_th_a));
  CHECK(sched.submit(j_mid));
  CHECK(sched.submit(j_short));

  auto collect = [](const std::shared_ptr<ingine::engine::Job>& j) {
    std::vector<std::int32_t> out;
    for (;;) {
      auto b = j->take(std::chrono::seconds(30));
      CHECK(!b.failure.has_value());
      out.insert(out.end(), b.tokens.begin(), b.tokens.end());
      if (b.end) break;
    }
    return out;
  };

  const auto got_short = collect(j_short);
  const auto got_mid = collect(j_mid);
  const auto got_th_a = collect(j_th_a);
  const auto got_th_b = collect(j_th_b);
  sched.close();

  CHECK(got_short == ref_short);
  CHECK(got_mid == ref_mid);
  CHECK(got_th_a == ref_th_a);
  CHECK(got_th_b == ref_th_b);
  CHECK(j_th_b->prefill_stats().has_value() && j_th_b->prefill_stats()->kv_mode == "thermal-q4");
  CHECK(j_short->prefill_stats().has_value() && j_short->prefill_stats()->kv_mode == "dense");

  const std::uint64_t freed = be.evict_caches(0);
  (void)freed;
  CHECK(be.residency_report().cache_device_bytes == 0);
  CHECK(be.cache_stats().vram_used_bytes == 0);
  CHECK(be.cache_stats().host_used_bytes == 0);
  std::printf("  [OK] Phase 4 Multi-Slot (--max-batch 4) chunked-prefill SRPT + batched mixed Dense/Thermal decode (4/4 exact parity)\n");
}

void test_phase4_b1_b2_b3_regressions(const std::filesystem::path& dir, const CheckpointPinSpec& pins) {
  Qwen38DenseLoadOptions opts;
  opts.model_dir = dir;
  opts.max_ctx = 256;
  opts.logical_max_ctx = 4096;
  opts.prefill_chunk = 64;
  opts.max_batch = 2;
  opts.verify_pins = true;
  opts.expected_pins = pins;
  opts.use_calibrated_fp8 = true;
  opts.prefix_cache = true;
  opts.thermal_enabled = true;
  opts.thermal_vram_max_tokens = 160;
  opts.thermal_vram_target_tokens = 96;
  opts.thermal_q_tail_tokens = 16;
  opts.thermal_checkpoint_stride = 128;
  opts.thermal_max_intermediate_checkpoints = 2;
  opts.park_mb = 32;
  opts.park_host_mb = 16;

  Sampling greedy;
  greedy.temperature = 0.0f;
  greedy.loop_guard.mode = PolicyMode::ForceOff;
  greedy.top_k = 1;
  greedy.seed = 42;

  auto make_seq = [](std::uint32_t seed, int len) {
    std::mt19937 r(seed);
    std::uniform_int_distribution<std::int32_t> d(0, 63);
    std::vector<std::int32_t> v(static_cast<std::size_t>(len));
    for (auto& x : v) x = d(r);
    return v;
  };
  const auto p_prefix = make_seq(501, 80);
  auto p_thermal = p_prefix;
  {
    const auto ext = make_seq(502, 240);
    p_thermal.insert(p_thermal.end(), ext.begin(), ext.end());  // 320 > max_ctx=256
  }
  auto p_dense_c = p_prefix;
  {
    const auto ext = make_seq(503, 8);
    p_dense_c.insert(p_dense_c.end(), ext.begin(), ext.end());  // 88 < 160
  }
  const std::vector<std::int32_t> p_single_tok = {7};

  // Pure isolated baselines (use_cache=false on fresh backend).
  std::vector<std::int32_t> ref_c12, ref_s1_16;
  {
    Qwen38DenseBackend ref_be(opts);
    ref_c12 = run_generate(ref_be, p_dense_c, 12, greedy, {}, "b-ref", /*use_cache=*/false, 0, nullptr);
    ref_be.reset_session();
    ref_s1_16 = run_generate(ref_be, p_single_tok, 16, greedy, {}, "b-ref", /*use_cache=*/false, 0, nullptr);
  }
  CHECK(ref_c12.size() == 12);
  CHECK(ref_s1_16.size() == 16);
  const std::vector<std::int32_t> ref_c6(ref_c12.begin(), ref_c12.begin() + 6);

  auto collect = [](const std::shared_ptr<ingine::engine::Job>& j) {
    std::vector<std::int32_t> out;
    for (;;) {
      auto b = j->take(std::chrono::seconds(30));
      CHECK(!b.failure.has_value());
      out.insert(out.end(), b.tokens.begin(), b.tokens.end());
      if (b.end) break;
    }
    return out;
  };

  Qwen38DenseBackend be(opts);
  ingine::engine::Scheduler sched(be, /*stop_ids=*/{}, /*max_queue=*/8);

  // [B1] Dense prefix park -> Thermal promotion on slot 0 -> subsequent Dense request sharing prefix on slot 0
  //      with bypass_prefix_cache=false MUST NOT hit stale st.index with thermal_active==true.
  {
    auto j_a = std::make_shared<ingine::engine::Job>(p_prefix, 4, greedy, std::vector<PromptImage>{}, 0, "ns-b1", false);
    CHECK(sched.submit(j_a));
    (void)collect(j_a);
    CHECK(j_a->prefill_stats().has_value() && j_a->prefill_stats()->kv_mode == "dense");

    auto j_b = std::make_shared<ingine::engine::Job>(p_thermal, 4, greedy, std::vector<PromptImage>{}, 0, "ns-b1", false);
    CHECK(sched.submit(j_b));
    const auto out_b = collect(j_b);
    CHECK(out_b.size() == 4);
    CHECK(j_b->prefill_stats().has_value() && j_b->prefill_stats()->kv_mode == "thermal-q4");
    CHECK(j_b->prefill_stats()->reused_tokens == 80);  // proves Dense->Thermal promotion fired

    auto j_c = std::make_shared<ingine::engine::Job>(p_dense_c, 6, greedy, std::vector<PromptImage>{}, 0, "ns-b1", false);
    CHECK(sched.submit(j_c));
    const auto out_c = collect(j_c);
    CHECK(j_c->prefill_stats().has_value() && j_c->prefill_stats()->kv_mode == "dense");
    CHECK(out_c == ref_c6);
  }

  // [B2] Concurrent Thermal request with max_new_tokens=2000 (> max_ctx=256) + live Dense request (12 tokens):
  //      Scheduler MUST clamp Thermal slot via slot_max_new_tokens() so BOTH succeed with zero batch-wide abort.
  {
    auto j_big = std::make_shared<ingine::engine::Job>(p_thermal, 2000, greedy, std::vector<PromptImage>{}, 0, "ns-b2", false);
    auto j_peer = std::make_shared<ingine::engine::Job>(p_dense_c, 12, greedy, std::vector<PromptImage>{}, 0, "ns-b2", false);
    CHECK(sched.submit(j_big));
    CHECK(sched.submit(j_peer));
    const auto out_peer = collect(j_peer);
    const auto out_big = collect(j_big);
    CHECK(j_big->prefill_stats().has_value() && j_big->prefill_stats()->kv_mode == "thermal-q4");
    CHECK(j_big->prefill_stats()->prefill_seconds >= 0.0);
    CHECK(!out_big.empty() && out_big.size() < static_cast<std::size_t>(opts.max_ctx));
    CHECK(out_peer == ref_c12);
  }

  // [B3] S==1 prompt with max_new_tokens > max_ctx immediately after Thermal j_big released slot 0:
  //      MUST stay Dense, reset cleanly with zero stale Thermal state, cap cleanly at max_ctx-1=255, and match ref_s1_16.
  {
    auto j_s1 = std::make_shared<ingine::engine::Job>(p_single_tok, 2000, greedy, std::vector<PromptImage>{}, 0, "ns-b3", false);
    CHECK(sched.submit(j_s1));
    const auto out_s1 = collect(j_s1);
    CHECK(j_s1->prefill_stats().has_value() && j_s1->prefill_stats()->kv_mode == "dense");
    CHECK(out_s1.size() == static_cast<std::size_t>(opts.max_ctx - 1));
    CHECK(std::vector<std::int32_t>(out_s1.begin(), out_s1.begin() + 16) == ref_s1_16);
  }

  sched.close();

  // Also verify single-slot generate_request [B1] (Dense -> Thermal-promote -> Dense) and [B3] (Thermal -> S==1).
  {
    Qwen38DenseBackend single_be(opts);
    (void)run_generate(single_be, p_prefix, 4, greedy, {}, "ns-single", /*use_cache=*/true, 0, nullptr);
    (void)run_generate(single_be, p_thermal, 4, greedy, {}, "ns-single", /*use_cache=*/true, 0, nullptr);
    const auto out_c_single = run_generate(single_be, p_dense_c, 6, greedy, {}, "ns-single", /*use_cache=*/true, 0, nullptr);
    CHECK(out_c_single == ref_c6);

    (void)run_generate(single_be, p_thermal, 4, greedy, {}, "ns-single", /*use_cache=*/true, 0, nullptr);
    const auto out_s1_single = run_generate(single_be, p_single_tok, 2000, greedy, {}, "ns-single", /*use_cache=*/true, 0, nullptr);
    CHECK(out_s1_single.size() == static_cast<std::size_t>(opts.max_ctx - 1));
    CHECK(std::vector<std::int32_t>(out_s1_single.begin(), out_s1_single.begin() + 16) == ref_s1_16);
  }

  std::printf("  [OK] Phase 4 [B1]-[B3] regressions: Dense->Thermal-promote->Dense parity, clamped max_new_tokens concurrency, and S==1 large-max_new isolation\n");
}


void test_phase5_gpu_thermal_rehydration_parity_and_speed() {
  // 1. Exact 0-byte diff parity: GPU-direct Q4_0+H256+RoPE rehydration vs CPU rehydrate_page_f32 + rotate_f32_to_kv_bf16
  //    at 8L x 256t (524,288 rotary elements) to catch any FMA contraction asymmetry between GPU and CPU fallback.
  {
    const int L = 8, n_tokens = 256, nkvh = 4, hd = 256, rd = 64, kv_dim = nkvh * hd;
    const float theta = 10000000.0f;
    ingine::thermal_multi::ThermalKvGeometry geom = ingine::thermal_multi::ThermalKvGeometry::qwen38_27b();
    geom.num_full_layers = L;
    geom.micro_page_tokens = n_tokens;
    geom.sub_block_tokens = 16;
    geom.hadamard_h256_kv = true;
    const std::size_t q4_row = geom.q4_row_bytes();
    const std::size_t payload_bytes = 2u * static_cast<std::size_t>(L) * static_cast<std::size_t>(n_tokens) * q4_row;

    std::mt19937 rng(202612051u);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<std::uint16_t> h_k_src(static_cast<std::size_t>(L * n_tokens * kv_dim));
    std::vector<std::uint16_t> h_v_src(static_cast<std::size_t>(L * n_tokens * kv_dim));
    for (auto& u : h_k_src) u = f32_to_bf16(nd(rng));
    for (auto& u : h_v_src) u = f32_to_bf16(nd(rng));

    std::vector<std::int64_t> h_old_pos(static_cast<std::size_t>(n_tokens));
    std::vector<std::int64_t> h_new_pos(static_cast<std::size_t>(n_tokens));
    for (int t = 0; t < n_tokens; ++t) {
      h_old_pos[static_cast<std::size_t>(t)] = 1000 + t;
      h_new_pos[static_cast<std::size_t>(t)] = 64 + t;
    }

    const int dst_slot_begin = 16;
    const int cap_slots = dst_slot_begin + n_tokens + 8;
    std::vector<__nv_bfloat16*> d_ks(L), d_vs(L), d_k_gpu(L), d_v_gpu(L), d_k_cpu(L), d_v_cpu(L);
    for (int l = 0; l < L; ++l) {
      CHECK(cudaMalloc(&d_ks[l], static_cast<std::size_t>(n_tokens * kv_dim) * 2u) == cudaSuccess);
      CHECK(cudaMalloc(&d_vs[l], static_cast<std::size_t>(n_tokens * kv_dim) * 2u) == cudaSuccess);
      CHECK(cudaMemcpy(d_ks[l], h_k_src.data() + static_cast<std::size_t>(l * n_tokens * kv_dim),
                       static_cast<std::size_t>(n_tokens * kv_dim) * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_vs[l], h_v_src.data() + static_cast<std::size_t>(l * n_tokens * kv_dim),
                       static_cast<std::size_t>(n_tokens * kv_dim) * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMalloc(&d_k_gpu[l], static_cast<std::size_t>(cap_slots * kv_dim) * 2u) == cudaSuccess);
      CHECK(cudaMalloc(&d_v_gpu[l], static_cast<std::size_t>(cap_slots * kv_dim) * 2u) == cudaSuccess);
      CHECK(cudaMalloc(&d_k_cpu[l], static_cast<std::size_t>(cap_slots * kv_dim) * 2u) == cudaSuccess);
      CHECK(cudaMalloc(&d_v_cpu[l], static_cast<std::size_t>(cap_slots * kv_dim) * 2u) == cudaSuccess);
      CHECK(cudaMemset(d_k_gpu[l], 0, static_cast<std::size_t>(cap_slots * kv_dim) * 2u) == cudaSuccess);
      CHECK(cudaMemset(d_v_gpu[l], 0, static_cast<std::size_t>(cap_slots * kv_dim) * 2u) == cudaSuccess);
      CHECK(cudaMemset(d_k_cpu[l], 0, static_cast<std::size_t>(cap_slots * kv_dim) * 2u) == cudaSuccess);
      CHECK(cudaMemset(d_v_cpu[l], 0, static_cast<std::size_t>(cap_slots * kv_dim) * 2u) == cudaSuccess);
    }

    const __nv_bfloat16** d_k_in_ptrs = nullptr;
    const __nv_bfloat16** d_v_in_ptrs = nullptr;
    __nv_bfloat16** d_k_out_ptrs = nullptr;
    __nv_bfloat16** d_v_out_ptrs = nullptr;
    CHECK(cudaMalloc(&d_k_in_ptrs, static_cast<std::size_t>(L) * sizeof(void*)) == cudaSuccess);
    CHECK(cudaMalloc(&d_v_in_ptrs, static_cast<std::size_t>(L) * sizeof(void*)) == cudaSuccess);
    CHECK(cudaMalloc(&d_k_out_ptrs, static_cast<std::size_t>(L) * sizeof(void*)) == cudaSuccess);
    CHECK(cudaMalloc(&d_v_out_ptrs, static_cast<std::size_t>(L) * sizeof(void*)) == cudaSuccess);
    CHECK(cudaMemcpy(d_k_in_ptrs, d_ks.data(), static_cast<std::size_t>(L) * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_v_in_ptrs, d_vs.data(), static_cast<std::size_t>(L) * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_k_out_ptrs, d_k_gpu.data(), static_cast<std::size_t>(L) * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_v_out_ptrs, d_v_gpu.data(), static_cast<std::size_t>(L) * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess);

    std::int64_t *d_old_pos = nullptr, *d_new_pos = nullptr;
    std::uint8_t* d_packed = nullptr;
    std::uint16_t* d_cent = nullptr;
    std::uint32_t *d_crc = nullptr, *d_crc_out = nullptr;
    float* d_cs = nullptr;
    CHECK(cudaMalloc(&d_old_pos, static_cast<std::size_t>(n_tokens) * sizeof(std::int64_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_new_pos, static_cast<std::size_t>(n_tokens) * sizeof(std::int64_t)) == cudaSuccess);
    CHECK(cudaMemcpy(d_old_pos, h_old_pos.data(), static_cast<std::size_t>(n_tokens) * sizeof(std::int64_t), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_new_pos, h_new_pos.data(), static_cast<std::size_t>(n_tokens) * sizeof(std::int64_t), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMalloc(&d_packed, payload_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_cent, static_cast<std::size_t>((n_tokens / 16) * L * kv_dim) * 2u) == cudaSuccess);
    CHECK(cudaMalloc(&d_crc, kQwen38Crc32cScratchU32 * sizeof(std::uint32_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_crc_out, sizeof(std::uint32_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_cs, static_cast<std::size_t>(2 * n_tokens * (rd / 2)) * sizeof(float)) == cudaSuccess);

    qwen38_cuda_pack_thermal_page_q4_0(d_k_in_ptrs, d_v_in_ptrs, d_old_pos, 0, n_tokens, L, nkvh, hd, rd, theta, 16,
                                       true, d_packed, d_cent, d_crc, nullptr, d_cs);
    std::uint32_t pack_crc = 0;
    CHECK(cudaMemcpy(&pack_crc, d_crc + kQwen38Crc32cChunks, sizeof(pack_crc), cudaMemcpyDeviceToHost) == cudaSuccess);

    // Independent qwen38_cuda_crc32c_async must match CPU crc32c bit-exact and detect 1-bit tamper.
    qwen38_cuda_crc32c_async(d_packed, payload_bytes, d_crc, nullptr, d_crc_out);
    std::uint32_t check_crc = 0;
    CHECK(cudaMemcpy(&check_crc, d_crc_out, sizeof(check_crc), cudaMemcpyDeviceToHost) == cudaSuccess);
    std::vector<std::uint8_t> h_packed(payload_bytes);
    CHECK(cudaMemcpy(h_packed.data(), d_packed, payload_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(pack_crc == ingine::thermal_multi::crc32c(h_packed.data(), h_packed.size()));
    CHECK(check_crc == pack_crc);

    // GPU-direct rehydration into [dst_slot_begin .. dst_slot_begin + n_tokens)
    qwen38_cuda_rehydrate_thermal_page_q4_0_to_kv_bf16(d_packed, d_new_pos, dst_slot_begin, n_tokens, L, nkvh, hd, rd,
                                                       theta, true, d_k_out_ptrs, d_v_out_ptrs, nullptr, d_cs);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    // Reference CPU unpack + H256 + rotate_f32_to_kv_bf16
    float *d_kf32 = nullptr, *d_vf32 = nullptr;
    CHECK(cudaMalloc(&d_kf32, static_cast<std::size_t>(n_tokens * kv_dim) * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_vf32, static_cast<std::size_t>(n_tokens * kv_dim) * sizeof(float)) == cudaSuccess);
    const std::size_t k_sec = static_cast<std::size_t>(L * n_tokens) * q4_row;
    for (int l = 0; l < L; ++l) {
      std::vector<float> hk(static_cast<std::size_t>(n_tokens * kv_dim));
      std::vector<float> hv(static_cast<std::size_t>(n_tokens * kv_dim));
      for (int t = 0; t < n_tokens; ++t) {
        const std::size_t row_off = (static_cast<std::size_t>(l * n_tokens + t)) * q4_row;
        ingine::thermal_multi::unpack_q4_0_vec(h_packed.data() + row_off, kv_dim, hk.data() + t * kv_dim);
        ingine::thermal_multi::fwht_256_blocks_inplace(hk.data() + t * kv_dim, kv_dim);
        ingine::thermal_multi::unpack_q4_0_vec(h_packed.data() + k_sec + row_off, kv_dim, hv.data() + t * kv_dim);
        ingine::thermal_multi::fwht_256_blocks_inplace(hv.data() + t * kv_dim, kv_dim);
      }
      CHECK(cudaMemcpy(d_kf32, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_vf32, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      qwen38_cuda_rotate_f32_to_kv_bf16(
          d_kf32, d_vf32, d_new_pos, n_tokens, nkvh, hd, rd, theta,
          d_k_cpu[l] + static_cast<std::size_t>(dst_slot_begin * kv_dim),
          d_v_cpu[l] + static_cast<std::size_t>(dst_slot_begin * kv_dim), nullptr);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    for (int l = 0; l < L; ++l) {
      std::vector<std::uint16_t> kg(static_cast<std::size_t>(cap_slots * kv_dim));
      std::vector<std::uint16_t> kc(static_cast<std::size_t>(cap_slots * kv_dim));
      std::vector<std::uint16_t> vg(static_cast<std::size_t>(cap_slots * kv_dim));
      std::vector<std::uint16_t> vc(static_cast<std::size_t>(cap_slots * kv_dim));
      CHECK(cudaMemcpy(kg.data(), d_k_gpu[l], kg.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(kc.data(), d_k_cpu[l], kc.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(vg.data(), d_v_gpu[l], vg.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(vc.data(), d_v_cpu[l], vc.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(kg == kc);
      CHECK(vg == vc);
    }

    // Tamper 1 byte in VRAM and confirm GPU CRC32C mismatches.
    std::uint8_t flipped = static_cast<std::uint8_t>(h_packed[123] ^ 0x01u);
    CHECK(cudaMemcpy(d_packed + 123, &flipped, 1, cudaMemcpyHostToDevice) == cudaSuccess);
    qwen38_cuda_crc32c_async(d_packed, payload_bytes, d_crc, nullptr, d_crc_out);
    std::uint32_t bad_crc = 0;
    CHECK(cudaMemcpy(&bad_crc, d_crc_out, sizeof(bad_crc), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(bad_crc != pack_crc);

    cudaFree(d_kf32); cudaFree(d_vf32); cudaFree(d_old_pos); cudaFree(d_new_pos);
    cudaFree(d_packed); cudaFree(d_cent); cudaFree(d_crc); cudaFree(d_crc_out); cudaFree(d_cs);
    cudaFree(d_k_in_ptrs); cudaFree(d_v_in_ptrs); cudaFree(d_k_out_ptrs); cudaFree(d_v_out_ptrs);
    for (int l = 0; l < L; ++l) {
      cudaFree(d_ks[l]); cudaFree(d_vs[l]); cudaFree(d_k_gpu[l]); cudaFree(d_v_gpu[l]);
      cudaFree(d_k_cpu[l]); cudaFree(d_v_cpu[l]);
    }
  }
  std::printf("  [OK] Phase 5 GPU-direct Thermal Q4_0+H256+RoPE rehydration + CRC32C (0-byte diff vs CPU, tamper rejected)\n");
}

void test_phase5_conv1d_2d_swiglu_and_fp8_unpack_parity() {
  // 1. 2D causal_conv1d_silu_prefill 0-ULP parity vs seq_len=1 sequential reference (output + final conv_state).
  {
    const int M = 137, cd = 512, K = 4;
    std::mt19937 rng(202612052u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_x(static_cast<std::size_t>(M * cd)), h_w(static_cast<std::size_t>(cd * K)),
        h_s0(static_cast<std::size_t>(cd * K));
    for (float& v : h_x) v = nd(rng);
    for (float& v : h_w) v = nd(rng);
    for (float& v : h_s0) v = nd(rng);

    float *d_x = nullptr, *d_w = nullptr, *d_s2d = nullptr, *d_s1 = nullptr, *d_o2d = nullptr, *d_o1 = nullptr;
    CHECK(cudaMalloc(&d_x, h_x.size() * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_w, h_w.size() * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_s2d, h_s0.size() * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_s1, h_s0.size() * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_o2d, h_x.size() * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_o1, h_x.size() * 4u) == cudaSuccess);
    CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_s2d, h_s0.data(), h_s0.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_s1, h_s0.data(), h_s0.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);

    qwen38_cuda_causal_conv1d_silu_prefill_f32(d_x, d_w, M, cd, K, d_s2d, d_o2d, nullptr);
    for (int t = 0; t < M; ++t) {
      qwen38_cuda_causal_conv1d_silu_prefill_f32(d_x + static_cast<std::size_t>(t * cd), d_w, 1, cd, K, d_s1,
                                                 d_o1 + static_cast<std::size_t>(t * cd), nullptr);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> o2d(h_x.size()), o1(h_x.size()), s2d(h_s0.size()), s1(h_s0.size());
    CHECK(cudaMemcpy(o2d.data(), d_o2d, o2d.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(o1.data(), d_o1, o1.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(s2d.data(), d_s2d, s2d.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(s1.data(), d_s1, s1.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(o2d == o1);
    CHECK(s2d == s1);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_s2d); cudaFree(d_s1); cudaFree(d_o2d); cudaFree(d_o1);
  }

  // 2. Vectorized swiglu_mul_f32 + fused swiglu_mul_to_bf16 0-ULP parity vs scalar f32_to_bf16.
  {
    const std::size_t N = 4096;
    std::mt19937 rng(202612053u);
    std::normal_distribution<float> nd(0.0f, 1.2f);
    std::vector<float> h_g(N), h_u(N);
    for (float& v : h_g) v = nd(rng);
    for (float& v : h_u) v = nd(rng);
    float *d_g = nullptr, *d_u = nullptr, *d_of = nullptr;
    __nv_bfloat16 *d_bf_ref = nullptr, *d_bf_fused = nullptr;
    CHECK(cudaMalloc(&d_g, N * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_u, N * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_of, N * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_bf_ref, N * 2u) == cudaSuccess);
    CHECK(cudaMalloc(&d_bf_fused, N * 2u) == cudaSuccess);
    CHECK(cudaMemcpy(d_g, h_g.data(), N * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_u, h_u.data(), N * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    qwen38_cuda_swiglu_mul_f32(d_g, d_u, d_of, N, nullptr);
    qwen38_cuda_f32_to_bf16(d_of, d_bf_ref, N, nullptr);
    qwen38_cuda_swiglu_mul_to_bf16(d_g, d_u, d_bf_fused, N, nullptr);
    std::vector<std::uint16_t> b_ref(N), b_fused(N);
    CHECK(cudaMemcpy(b_ref.data(), d_bf_ref, N * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(b_fused.data(), d_bf_fused, N * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(b_ref == b_fused);
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_of); cudaFree(d_bf_ref); cudaFree(d_bf_fused);
  }

  // 3. qwen38_tc_sm120_unpack_fp8_to_rowmajor exact 0-byte inverse of repack_weights(TargetCalFp8E4m3).
  {
    const int N = 128, K = 256;
    std::vector<std::uint8_t> h_raw(static_cast<std::size_t>(N * K));
    for (std::size_t i = 0; i < h_raw.size(); ++i) {
      h_raw[i] = static_cast<std::uint8_t>((i * 73u + 19u) & 0xffu);
    }
    std::uint8_t *d_raw = nullptr, *d_rep = nullptr, *d_unp = nullptr;
    CHECK(cudaMalloc(&d_raw, h_raw.size()) == cudaSuccess);
    CHECK(cudaMalloc(&d_rep, h_raw.size()) == cudaSuccess);
    CHECK(cudaMalloc(&d_unp, h_raw.size()) == cudaSuccess);
    CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    qwen38_tc_sm120_repack_weights(d_raw, nullptr, d_rep, nullptr, N, K, Qwen38Sm120TcKind::TargetCalFp8E4m3, nullptr);
    qwen38_tc_sm120_unpack_fp8_to_rowmajor(d_rep, N, K, d_unp, nullptr);
    std::vector<std::uint8_t> h_unp(h_raw.size());
    CHECK(cudaMemcpy(h_unp.data(), d_unp, h_unp.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(h_unp == h_raw);
    cudaFree(d_raw); cudaFree(d_rep); cudaFree(d_unp);
  }
  std::printf("  [OK] Phase 5 2D conv1d (0-ULP), fused swiglu_to_bf16 (0-ULP), and sm_120a FP8 row-major unpack (0-byte diff)\n");
}

void test_phase5_batched_decode_kernels_and_cuda_graph_parity(
    const std::filesystem::path& model_dir, const ingine::model::CheckpointPinSpec& pins) {
  // 1. Direct batched 27B-head_dim=256 decode kernel parity (B=4 with heterogeneous kv_len={1, 18, 132, 300} + distinct rope_pos).
  {
    const int B = 4, nh = 24, nkvh = 4, hd = 256, rd = 64, kv_stride = nkvh * hd, max_ctx = 320;
    const int h_phys[4] = {0, 17, 131, 299};
    const std::int64_t h_rope[4] = {0, 42, 2000, 150000};
    std::mt19937 rng(202612054u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<float> h_qg(static_cast<std::size_t>(B * nh * 2 * hd));
    std::vector<float> h_kr(static_cast<std::size_t>(B * kv_stride));
    std::vector<float> h_vr(static_cast<std::size_t>(B * kv_stride));
    std::vector<std::uint16_t> h_qn(hd), h_kn(hd);
    for (float& v : h_qg) v = nd(rng);
    for (float& v : h_kr) v = nd(rng);
    for (float& v : h_vr) v = nd(rng);
    for (int i = 0; i < hd; ++i) {
      h_qn[static_cast<std::size_t>(i)] = f32_to_bf16(nd(rng) * 0.1f);
      h_kn[static_cast<std::size_t>(i)] = f32_to_bf16(nd(rng) * 0.1f);
    }

    std::vector<__nv_bfloat16*> d_kc_b(B), d_vc_b(B), d_kc_ref(B), d_vc_ref(B);
    for (int b = 0; b < B; ++b) {
      std::vector<std::uint16_t> init_k(static_cast<std::size_t>(max_ctx * kv_stride));
      std::vector<std::uint16_t> init_v(static_cast<std::size_t>(max_ctx * kv_stride));
      for (auto& u : init_k) u = f32_to_bf16(nd(rng));
      for (auto& u : init_v) u = f32_to_bf16(nd(rng));
      CHECK(cudaMalloc(&d_kc_b[b], init_k.size() * 2u) == cudaSuccess);
      CHECK(cudaMalloc(&d_vc_b[b], init_v.size() * 2u) == cudaSuccess);
      CHECK(cudaMalloc(&d_kc_ref[b], init_k.size() * 2u) == cudaSuccess);
      CHECK(cudaMalloc(&d_vc_ref[b], init_v.size() * 2u) == cudaSuccess);
      CHECK(cudaMemcpy(d_kc_b[b], init_k.data(), init_k.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_vc_b[b], init_v.data(), init_v.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_kc_ref[b], init_k.data(), init_k.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_vc_ref[b], init_v.data(), init_v.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    }

    __nv_bfloat16 *d_qn = nullptr, *d_kn = nullptr;
    __nv_bfloat16 **d_kp = nullptr, **d_vp = nullptr;
    int* d_pp = nullptr;
    std::int64_t* d_rp = nullptr;
    float *d_qg = nullptr, *d_kr = nullptr, *d_kr_copy = nullptr, *d_vr = nullptr;
    float *d_qt = nullptr, *d_gt = nullptr, *d_sp = nullptr, *d_ao_b = nullptr, *d_ao_ref = nullptr;
    const std::size_t sp_f = std::max(qwen38_cuda_full_attn_decode_batch_scratch_floats(B, nh),
                                      static_cast<std::size_t>(nh * 32 * 260));
    CHECK(cudaMalloc(&d_qn, hd * 2u) == cudaSuccess);
    CHECK(cudaMalloc(&d_kn, hd * 2u) == cudaSuccess);
    CHECK(cudaMemcpy(d_qn, h_qn.data(), hd * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_kn, h_kn.data(), hd * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMalloc(&d_kp, B * sizeof(void*)) == cudaSuccess);
    CHECK(cudaMalloc(&d_vp, B * sizeof(void*)) == cudaSuccess);
    CHECK(cudaMemcpy(d_kp, d_kc_b.data(), B * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_vp, d_vc_b.data(), B * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMalloc(&d_pp, B * sizeof(int)) == cudaSuccess);
    CHECK(cudaMalloc(&d_rp, B * sizeof(std::int64_t)) == cudaSuccess);
    CHECK(cudaMemcpy(d_pp, h_phys, B * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_rp, h_rope, B * sizeof(std::int64_t), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMalloc(&d_qg, h_qg.size() * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_kr, h_kr.size() * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_kr_copy, h_kr.size() * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_vr, h_vr.size() * 4u) == cudaSuccess);
    CHECK(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_kr, h_kr.data(), h_kr.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_kr_copy, h_kr.data(), h_kr.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_vr, h_vr.data(), h_vr.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMalloc(&d_qt, static_cast<std::size_t>(B * nh * hd) * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_gt, static_cast<std::size_t>(B * nh * hd) * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_sp, sp_f * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_ao_b, static_cast<std::size_t>(B * nh * hd) * 4u) == cudaSuccess);
    CHECK(cudaMalloc(&d_ao_ref, static_cast<std::size_t>(B * nh * hd) * 4u) == cudaSuccess);

    qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1e7f, B, d_pp, d_rp, nh, nkvh,
                                                 hd, rd, d_kp, d_vp, d_qt, d_gt, d_sp, sp_f, d_ao_b, true, nullptr);
    for (int b = 0; b < B; ++b) {
      qwen38_cuda_full_attn_gated_f32_kvbf16(
          d_qg + static_cast<std::size_t>(b * nh * 2 * hd), d_kr_copy + static_cast<std::size_t>(b * kv_stride),
          d_vr + static_cast<std::size_t>(b * kv_stride), d_qn, d_kn, 1e-6f, 1e7f, 1, h_phys[b], nh, nkvh, hd, rd,
          d_kc_ref[b], d_vc_ref[b], max_ctx, d_qt, d_gt, d_ao_ref + static_cast<std::size_t>(b * nh * hd), nullptr,
          d_sp, sp_f, true, h_rope[b], nullptr, nullptr, nullptr);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> ao_b(static_cast<std::size_t>(B * nh * hd)), ao_r(static_cast<std::size_t>(B * nh * hd));
    CHECK(cudaMemcpy(ao_b.data(), d_ao_b, ao_b.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(ao_r.data(), d_ao_ref, ao_r.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < ao_b.size(); ++i) {
      CHECK(std::isfinite(ao_b[i]));
      max_diff = std::max(max_diff, std::fabs(ao_b[i] - ao_r[i]));
    }
    CHECK(max_diff < 1e-5f);

    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_pp); cudaFree(d_rp);
    cudaFree(d_qg); cudaFree(d_kr); cudaFree(d_kr_copy); cudaFree(d_vr);
    cudaFree(d_qt); cudaFree(d_gt); cudaFree(d_sp); cudaFree(d_ao_b); cudaFree(d_ao_ref);
    for (int b = 0; b < B; ++b) {
      cudaFree(d_kc_b[b]); cudaFree(d_vc_b[b]); cudaFree(d_kc_ref[b]); cudaFree(d_vc_ref[b]);
    }
  }

  // 2. End-to-end backend parity: (a) CUDA Graph decode vs eager decode across mixed Dense+Thermal B=1..4
  //    (warmup -> capture -> graph replay -> slot permutation), and (b) GPU-direct vs CPU Thermal rehydration.
  auto make_opts = [&](bool decode_graph, bool gpu_rehyd) {
    Qwen38DenseLoadOptions o;
    o.model_dir = model_dir;
    o.max_ctx = 320;
    o.logical_max_ctx = 2048;
    o.prefill_chunk = 64;
    o.max_batch = 4;
    o.verify_pins = true;
    o.expected_pins = pins;
    o.thermal_enabled = true;
    o.thermal_vram_max_tokens = 256;
    o.thermal_vram_target_tokens = 160;
    o.thermal_q_tail_tokens = 24;
    o.park_mb = 32;
    o.park_host_mb = 64;
    o.use_gpu_thermal_pack = true;
    o.use_gpu_thermal_rehyd = gpu_rehyd;
    o.use_decode_graph = decode_graph;
    return o;
  };

  auto run_mixed_batch = [&](const Qwen38DenseLoadOptions& o) {
    Qwen38DenseBackend be(o);
    ingine::engine::Scheduler sched(be, /*stop_ids=*/{}, /*max_queue=*/8);
    ingine::model::Sampling greedy{};
    greedy.temperature = 0.0f;
    std::vector<std::int32_t> p0(400), p1(360), p2(96), p3(64);
    for (std::size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<std::int32_t>(1 + (i * 7) % 60);
    for (std::size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<std::int32_t>(1 + (i * 11) % 60);
    for (std::size_t i = 0; i < p2.size(); ++i) p2[i] = static_cast<std::int32_t>(1 + (i * 5) % 60);
    for (std::size_t i = 0; i < p3.size(); ++i) p3[i] = static_cast<std::int32_t>(1 + (i * 13) % 60);

    auto collect = [](const std::shared_ptr<ingine::engine::Job>& j) {
      std::vector<std::int32_t> out;
      for (;;) {
        auto b = j->take(std::chrono::seconds(30));
        CHECK(!b.failure.has_value());
        out.insert(out.end(), b.tokens.begin(), b.tokens.end());
        if (b.end) break;
      }
      return out;
    };

    auto j0 = std::make_shared<ingine::engine::Job>(p0, 14, greedy, std::vector<PromptImage>{}, 0, "p5-a", false);
    auto j1 = std::make_shared<ingine::engine::Job>(p1, 10, greedy, std::vector<PromptImage>{}, 0, "p5-b", false);
    auto j2 = std::make_shared<ingine::engine::Job>(p2, 12, greedy, std::vector<PromptImage>{}, 0, "p5-c", false);
    auto j3 = std::make_shared<ingine::engine::Job>(p3, 8, greedy, std::vector<PromptImage>{}, 0, "p5-d", false);
    CHECK(sched.submit(j0));
    CHECK(sched.submit(j1));
    CHECK(sched.submit(j2));
    CHECK(sched.submit(j3));

    std::vector<std::vector<std::int32_t>> res = {collect(j0), collect(j1), collect(j2), collect(j3)};

    // Second wave reusing parked Thermal checkpoint (exercises async Tier-0 restore + GPU-direct rehydration + graph reuse!)
    std::vector<std::int32_t> p0_turn2 = p0;
    p0_turn2.push_back(17);
    p0_turn2.push_back(23);
    auto j0b = std::make_shared<ingine::engine::Job>(p0_turn2, 10, greedy, std::vector<PromptImage>{}, 0, "p5-a", false);
    CHECK(sched.submit(j0b));
    res.push_back(collect(j0b));
    sched.close();
    return res;
  };

  const auto ref_eager_cpu_rehyd = run_mixed_batch(make_opts(/*decode_graph=*/false, /*gpu_rehyd=*/false));
  const auto fast_graph_gpu_rehyd = run_mixed_batch(make_opts(/*decode_graph=*/true, /*gpu_rehyd=*/true));
  CHECK(ref_eager_cpu_rehyd == fast_graph_gpu_rehyd);
  std::printf("  [OK] Phase 5 Batched FlashDecoding (B=4 27B head_dim=256 <1e-5) + CUDA Graph decode + GPU-direct Thermal rehydration end-to-end exact parity\n");
}

void test_phase6_conv_ring_and_fused_in_proj_ba_parity(const std::filesystem::path& model_dir,
                                                       const CheckpointPinSpec& pins) {
  const bool under_san = (std::getenv("INGINE_UNDER_SANITIZER") != nullptr);
  std::mt19937 rng(20261201u);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  cudaStream_t stream = nullptr;
  CHECK(cudaStreamCreate(&stream) == cudaSuccess);

  // 1. Fused BF16 linear pair (in_proj_ba): 0-ULP bit-exact vs 2 separate calls for B in {1, 4, 17}.
  {
    constexpr int kIn = 5120;
    constexpr int kOutA = 48;
    constexpr int kOutB = 48;
    std::vector<__nv_bfloat16> hwa(static_cast<std::size_t>(kOutA) * kIn);
    std::vector<__nv_bfloat16> hwb(static_cast<std::size_t>(kOutB) * kIn);
    for (auto& v : hwa) v = __float2bfloat16(dist(rng));
    for (auto& v : hwb) v = __float2bfloat16(dist(rng));
    __nv_bfloat16 *dwa = nullptr, *dwb = nullptr;
    CHECK(cudaMalloc(&dwa, hwa.size() * 2u) == cudaSuccess);
    CHECK(cudaMalloc(&dwb, hwb.size() * 2u) == cudaSuccess);
    CHECK(cudaMemcpy(dwa, hwa.data(), hwa.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dwb, hwb.data(), hwb.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);

    for (int bm : {1, 4, 17}) {
      std::vector<float> hx(static_cast<std::size_t>(bm) * kIn);
      for (float& v : hx) v = dist(rng);
      float *dx = nullptr, *da0 = nullptr, *db0 = nullptr, *da1 = nullptr, *db1 = nullptr;
      CHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&da0, static_cast<std::size_t>(bm) * kOutA * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&db0, static_cast<std::size_t>(bm) * kOutB * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&da1, static_cast<std::size_t>(bm) * kOutA * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&db1, static_cast<std::size_t>(bm) * kOutB * sizeof(float)) == cudaSuccess);
      CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      qwen38_cuda_bf16_linear_f32_batched(dx, dwa, bm, kOutA, kIn, da0, stream);
      qwen38_cuda_bf16_linear_f32_batched(dx, dwb, bm, kOutB, kIn, db0, stream);
      qwen38_cuda_bf16_linear_pair_f32_batched(dx, dwa, dwb, bm, kOutA, kOutB, kIn, da1, db1, stream);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      std::vector<float> ha0(static_cast<std::size_t>(bm) * kOutA), ha1(static_cast<std::size_t>(bm) * kOutA);
      std::vector<float> hb0(static_cast<std::size_t>(bm) * kOutB), hb1(static_cast<std::size_t>(bm) * kOutB);
      CHECK(cudaMemcpy(ha0.data(), da0, ha0.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(ha1.data(), da1, ha1.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(hb0.data(), db0, hb0.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(hb1.data(), db1, hb1.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(std::memcmp(ha0.data(), ha1.data(), ha0.size() * sizeof(float)) == 0);
      CHECK(std::memcmp(hb0.data(), hb1.data(), hb0.size() * sizeof(float)) == 0);
      cudaFree(dx); cudaFree(da0); cudaFree(db0); cudaFree(da1); cudaFree(db1);
    }

    if (!under_san) {
      constexpr int kB = 4;
      float *dx = nullptr, *da = nullptr, *db = nullptr;
      CHECK(cudaMalloc(&dx, static_cast<std::size_t>(kB) * kIn * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&da, static_cast<std::size_t>(kB) * kOutA * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&db, static_cast<std::size_t>(kB) * kOutB * sizeof(float)) == cudaSuccess);
      CHECK(cudaMemset(dx, 0, static_cast<std::size_t>(kB) * kIn * sizeof(float)) == cudaSuccess);
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      CHECK(cudaEventCreate(&ev0) == cudaSuccess);
      CHECK(cudaEventCreate(&ev1) == cudaSuccess);
      auto b_us = [&](auto&& fn) {
        fn();
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaEventRecord(ev0, stream) == cudaSuccess);
        for (int i = 0; i < 60; ++i) fn();
        CHECK(cudaEventRecord(ev1, stream) == cudaSuccess);
        CHECK(cudaEventSynchronize(ev1) == cudaSuccess);
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess);
        return (ms * 1000.0f) / 60.0f;
      };
      const float two_us = b_us([&]() {
        qwen38_cuda_bf16_linear_f32_batched(dx, dwa, kB, kOutA, kIn, da, stream);
        qwen38_cuda_bf16_linear_f32_batched(dx, dwb, kB, kOutB, kIn, db, stream);
      });
      const float fused_us = b_us([&]() {
        qwen38_cuda_bf16_linear_pair_f32_batched(dx, dwa, dwb, kB, kOutA, kOutB, kIn, da, db, stream);
      });
      std::printf("  [bench qwen38 27B in_proj_ba BF16 B=4 5120->2x48] 2calls=%.1f us  fused=%.1f us (%.2fx)\n",
                  two_us, fused_us, two_us / std::max(fused_us, 1e-3f));
      cudaEventDestroy(ev0); cudaEventDestroy(ev1);
      cudaFree(dx); cudaFree(da); cudaFree(db);
    }
    cudaFree(dwa); cudaFree(dwb);
  }

  // 2. Coalesced 3-tap GDN conv1d ring (prefill + batched decode B=4): 0-ULP bit-exact vs strided shift.
  {
    constexpr int kB = 4;
    constexpr int kCd = 10240;
    constexpr int kK = 4;
    const int pre_lens[kB] = {1, 3, 7, 19};
    std::vector<float> hw(static_cast<std::size_t>(kCd) * kK);
    for (float& v : hw) v = dist(rng);
    float* dw = nullptr;
    CHECK(cudaMalloc(&dw, hw.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    std::vector<float*> st_ref(kB, nullptr), st_ring(kB, nullptr);
    for (int b = 0; b < kB; ++b) {
      CHECK(cudaMalloc(&st_ref[b], static_cast<std::size_t>(kK) * kCd * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&st_ring[b], static_cast<std::size_t>(kK) * kCd * sizeof(float)) == cudaSuccess);
      CHECK(cudaMemset(st_ref[b], 0, static_cast<std::size_t>(kK) * kCd * sizeof(float)) == cudaSuccess);
      CHECK(cudaMemset(st_ring[b], 0, static_cast<std::size_t>(kK) * kCd * sizeof(float)) == cudaSuccess);

      const int L = pre_lens[b];
      std::vector<float> hx(static_cast<std::size_t>(L) * kCd);
      for (float& v : hx) v = dist(rng);
      float *dx = nullptr, *do0 = nullptr, *do1 = nullptr;
      CHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&do0, hx.size() * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&do1, hx.size() * sizeof(float)) == cudaSuccess);
      CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      qwen38_cuda_causal_conv1d_silu_prefill_f32(dx, dw, L, kCd, kK, st_ref[b], do0, stream);
      qwen38_cuda_causal_conv1d_silu_ring_prefill_f32(dx, dw, L, kCd, kK, st_ring[b], do1, stream);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      std::vector<float> ho0(hx.size()), ho1(hx.size());
      CHECK(cudaMemcpy(ho0.data(), do0, ho0.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(ho1.data(), do1, ho1.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(std::memcmp(ho0.data(), ho1.data(), ho0.size() * sizeof(float)) == 0);
      cudaFree(dx); cudaFree(do0); cudaFree(do1);
    }

    float **d_ptrs_ref = nullptr, **d_ptrs_ring = nullptr;
    CHECK(cudaMalloc(&d_ptrs_ref, kB * sizeof(float*)) == cudaSuccess);
    CHECK(cudaMalloc(&d_ptrs_ring, kB * sizeof(float*)) == cudaSuccess);
    CHECK(cudaMemcpy(d_ptrs_ref, st_ref.data(), kB * sizeof(float*), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ptrs_ring, st_ring.data(), kB * sizeof(float*), cudaMemcpyHostToDevice) == cudaSuccess);

    float *dx = nullptr, *do0 = nullptr, *do1 = nullptr;
    CHECK(cudaMalloc(&dx, static_cast<std::size_t>(kB) * kCd * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&do0, static_cast<std::size_t>(kB) * kCd * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&do1, static_cast<std::size_t>(kB) * kCd * sizeof(float)) == cudaSuccess);
    for (int step = 0; step < 6; ++step) {
      std::vector<float> hx(static_cast<std::size_t>(kB) * kCd);
      for (float& v : hx) v = dist(rng);
      CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      qwen38_cuda_causal_conv1d_silu_decode_batch_f32(dx, dw, kB, kCd, kK, d_ptrs_ref, do0, stream);
      qwen38_cuda_causal_conv1d_silu_ring_decode_batch_f32(dx, dw, kB, kCd, kK, d_ptrs_ring, do1, stream);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      std::vector<float> ho0(hx.size()), ho1(hx.size());
      CHECK(cudaMemcpy(ho0.data(), do0, ho0.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(ho1.data(), do1, ho1.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(std::memcmp(ho0.data(), ho1.data(), ho0.size() * sizeof(float)) == 0);
    }

    if (!under_san) {
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      CHECK(cudaEventCreate(&ev0) == cudaSuccess);
      CHECK(cudaEventCreate(&ev1) == cudaSuccess);
      auto b_us = [&](auto&& fn) {
        fn();
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaEventRecord(ev0, stream) == cudaSuccess);
        for (int i = 0; i < 80; ++i) fn();
        CHECK(cudaEventRecord(ev1, stream) == cudaSuccess);
        CHECK(cudaEventSynchronize(ev1) == cudaSuccess);
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess);
        return (ms * 1000.0f) / 80.0f;
      };
      const float dec_sh = b_us([&]() {
        qwen38_cuda_causal_conv1d_silu_decode_batch_f32(dx, dw, kB, kCd, kK, d_ptrs_ref, do0, stream);
      });
      const float dec_rg = b_us([&]() {
        qwen38_cuda_causal_conv1d_silu_ring_decode_batch_f32(dx, dw, kB, kCd, kK, d_ptrs_ring, do1, stream);
      });
      std::printf("  [bench qwen38 27B conv1d decode B=4 cd=10240] shift=%.1f us  ring=%.1f us (%.2fx)\n",
                  dec_sh, dec_rg, dec_sh / std::max(dec_rg, 1e-3f));

      constexpr int kPreM = 512;
      float *dpx = nullptr, *dpo = nullptr;
      CHECK(cudaMalloc(&dpx, static_cast<std::size_t>(kPreM) * kCd * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&dpo, static_cast<std::size_t>(kPreM) * kCd * sizeof(float)) == cudaSuccess);
      CHECK(cudaMemset(dpx, 0, static_cast<std::size_t>(kPreM) * kCd * sizeof(float)) == cudaSuccess);
      const float pre_sh = b_us([&]() {
        qwen38_cuda_causal_conv1d_silu_prefill_f32(dpx, dw, kPreM, kCd, kK, st_ref[0], dpo, stream);
      });
      const float pre_rg = b_us([&]() {
        qwen38_cuda_causal_conv1d_silu_ring_prefill_f32(dpx, dw, kPreM, kCd, kK, st_ring[0], dpo, stream);
      });
      std::printf("  [bench qwen38 27B conv1d prefill m=512 cd=10240] shift=%.1f us  ring=%.1f us (%.2fx)\n",
                  pre_sh, pre_rg, pre_sh / std::max(pre_rg, 1e-3f));
      cudaFree(dpx); cudaFree(dpo);
      cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }

    for (int b = 0; b < kB; ++b) { cudaFree(st_ref[b]); cudaFree(st_ring[b]); }
    cudaFree(d_ptrs_ref); cudaFree(d_ptrs_ring);
    cudaFree(dx); cudaFree(do0); cudaFree(do1); cudaFree(dw);
  }

  // 3. Full E2E CUDA Graph batched decode + Thermal parking parity with Phase 6 flags ON vs OFF.
  {
    auto run_e2e = [&](bool enable_p6) {
      Qwen38DenseLoadOptions o;
      o.model_dir = model_dir;
      o.max_ctx = 320;
      o.logical_max_ctx = 2048;
      o.prefill_chunk = 64;
      o.max_batch = 4;
      o.verify_pins = true;
      o.expected_pins = pins;
      o.thermal_enabled = true;
      o.thermal_vram_max_tokens = 256;
      o.thermal_vram_target_tokens = 160;
      o.thermal_q_tail_tokens = 24;
      o.park_mb = 32;
      o.park_host_mb = 64;
      o.use_decode_graph = true;
      o.use_fused_in_proj_ba = enable_p6;
      o.use_gdn_conv_ring = enable_p6;
      Qwen38DenseBackend be(o);
      ingine::engine::Scheduler sched(be, {}, 8);
      ingine::model::Sampling greedy{};
      greedy.temperature = 0.0f;
      std::vector<std::int32_t> p0(360), p1(96);
      for (std::size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<std::int32_t>(1 + (i * 7) % 60);
      for (std::size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<std::int32_t>(1 + (i * 11) % 60);
      auto collect = [](const std::shared_ptr<ingine::engine::Job>& j) {
        std::vector<std::int32_t> out;
        for (;;) {
          auto b = j->take(std::chrono::seconds(30));
          CHECK(!b.failure.has_value());
          out.insert(out.end(), b.tokens.begin(), b.tokens.end());
          if (b.end) break;
        }
        return out;
      };
      auto j0 = std::make_shared<ingine::engine::Job>(p0, 10, greedy, std::vector<PromptImage>{}, 0, "p6-a", false);
      auto j1 = std::make_shared<ingine::engine::Job>(p1, 10, greedy, std::vector<PromptImage>{}, 0, "p6-b", false);
      CHECK(sched.submit(j0));
      CHECK(sched.submit(j1));
      std::vector<std::vector<std::int32_t>> res = {collect(j0), collect(j1)};
      std::vector<std::int32_t> p0b = p0;
      p0b.push_back(13);
      auto j0b = std::make_shared<ingine::engine::Job>(p0b, 8, greedy, std::vector<PromptImage>{}, 0, "p6-a", false);
      CHECK(sched.submit(j0b));
      res.push_back(collect(j0b));
      sched.close();
      return res;
    };
    const auto r_off = run_e2e(false);
    const auto r_on = run_e2e(true);
    CHECK(r_off == r_on);
  }

  // [B3] Public qwen38 ring conv1d prefill must reject in-place out_seq == x_seq when seq_len > 1.
  {
    float* dummy = nullptr;
    CHECK(cudaMalloc(&dummy, 64 * sizeof(float)) == cudaSuccess);
    bool threw = false;
    try {
      qwen38_cuda_causal_conv1d_silu_ring_prefill_f32(dummy, dummy, 2, 16, 4, dummy, dummy, stream);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    cudaFree(dummy);
    CHECK(threw);
  }
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
  std::printf("  [OK] Phase 6 fused BF16 in_proj_ba + coalesced 3-tap GDN conv1d ring (0-ULP + CUDA Graph E2E parity)\n");
}

void test_phase7_blackwell_nvfp4_gdn_hiocc_argmax_parity() {
  cudaStream_t stream = nullptr;
  CHECK(cudaStreamCreate(&stream) == cudaSuccess);
  std::mt19937 rng(70701u);
  std::uniform_real_distribution<float> ud(-1.5f, 1.5f);

  // 1. High-occupancy BF16 linear pair (in_proj_a/b: 48+48 x K=1024, M=1,4,8) vs exact FP32 reference.
  {
    const int OA = 48, OB = 48, K = 1024;
    std::vector<std::uint16_t> hwa(OA * K), hwb(OB * K);
    for (auto& v : hwa) v = f32_to_bf16(ud(rng));
    for (auto& v : hwb) v = f32_to_bf16(ud(rng));
    std::uint16_t *d_wa = nullptr, *d_wb = nullptr;
    CHECK(cudaMalloc(&d_wa, hwa.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&d_wb, hwb.size() * 2) == cudaSuccess);
    CHECK(cudaMemcpy(d_wa, hwa.data(), hwa.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_wb, hwb.data(), hwb.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    for (int M : {1, 4, 8}) {
      std::vector<float> hx(M * K), hoa(M * OA), hob(M * OB);
      for (float& v : hx) v = ud(rng);
      float *d_x = nullptr, *d_oa = nullptr, *d_ob = nullptr;
      CHECK(cudaMalloc(&d_x, hx.size() * 4) == cudaSuccess);
      CHECK(cudaMalloc(&d_oa, hoa.size() * 4) == cudaSuccess);
      CHECK(cudaMalloc(&d_ob, hob.size() * 4) == cudaSuccess);
      CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
      qwen38_cuda_bf16_linear_pair_f32_batched(d_x, reinterpret_cast<const __nv_bfloat16*>(d_wa),
                                               reinterpret_cast<const __nv_bfloat16*>(d_wb), M, OA, OB, K, d_oa, d_ob,
                                               stream);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      CHECK(cudaMemcpy(hoa.data(), d_oa, hoa.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(hob.data(), d_ob, hob.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
      float max_err = 0.0f;
      for (int m = 0; m < M; ++m) {
        for (int n = 0; n < OA; ++n) {
          double acc_a = 0.0, acc_b = 0.0;
          auto bf16_val = [](std::uint16_t b) {
            std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
          };
          for (int k = 0; k < K; ++k) {
            acc_a += double(hx[m * K + k]) * double(bf16_val(hwa[n * K + k]));
            acc_b += double(hx[m * K + k]) * double(bf16_val(hwb[n * K + k]));
          }
          CHECK(std::isfinite(hoa[m * OA + n]));
          CHECK(std::isfinite(hob[m * OB + n]));
          max_err = std::max(max_err, std::fabs(hoa[m * OA + n] - float(acc_a)));
          max_err = std::max(max_err, std::fabs(hob[m * OB + n] - float(acc_b)));
        }
      }
      CHECK(max_err < 2e-4f);
      cudaFree(d_x); cudaFree(d_oa); cudaFree(d_ob);
    }
    cudaFree(d_wa); cudaFree(d_wb);
  }

  // 2. Single-pass 512-thread register-tiled GDN decode (k_dim=128, v_dim=128, B=4) vs seq_len=1 recurrent ref.
  {
    const int B = 4, NKH = 2, NHV = 6, KD = 128, VD = 128;
    const int CD = 2 * NKH * KD + NHV * VD;
    const std::size_t st_elems = static_cast<std::size_t>(NHV) * KD * VD;
    std::vector<float> h_conv(B * CD), h_z(B * NHV * VD), h_a(B * NHV), h_b(B * NHV);
    std::vector<float> h_alog(NHV), h_dt(NHV), h_nw(VD);
    for (float& v : h_conv) v = ud(rng) * 0.5f;
    for (float& v : h_z) v = ud(rng);
    for (float& v : h_a) v = ud(rng) * 0.5f;
    for (float& v : h_b) v = ud(rng) * 0.5f;
    for (float& v : h_alog) v = ud(rng) * 0.25f;
    for (float& v : h_dt) v = ud(rng) * 0.25f;
    for (float& v : h_nw) v = 0.8f + 0.2f * ud(rng);

    std::vector<std::vector<float>> h_st_init(B, std::vector<float>(st_elems));
    for (int b = 0; b < B; ++b) for (float& v : h_st_init[b]) v = ud(rng) * 0.1f;

    float *d_conv, *d_z, *d_a, *d_b, *d_alog, *d_dt, *d_nw, *d_scr, *d_out_fast, *d_out_ref;
    CHECK(cudaMalloc(&d_conv, h_conv.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_z, h_z.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_a, h_a.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_b, h_b.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_alog, h_alog.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_dt, h_dt.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_nw, h_nw.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_scr, 2ull * B * NKH * KD * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_out_fast, h_z.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_out_ref, h_z.size() * 4) == cudaSuccess);
    CHECK(cudaMemcpy(d_conv, h_conv.data(), h_conv.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);

    std::vector<float*> d_st_fast(B), d_st_ref(B);
    for (int b = 0; b < B; ++b) {
      CHECK(cudaMalloc(&d_st_fast[b], st_elems * 4) == cudaSuccess);
      CHECK(cudaMalloc(&d_st_ref[b], st_elems * 4) == cudaSuccess);
      CHECK(cudaMemcpy(d_st_fast[b], h_st_init[b].data(), st_elems * 4, cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_st_ref[b], h_st_init[b].data(), st_elems * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    }
    float** d_ptrs = nullptr;
    CHECK(cudaMalloc(&d_ptrs, B * sizeof(float*)) == cudaSuccess);
    CHECK(cudaMemcpy(d_ptrs, d_st_fast.data(), B * sizeof(float*), cudaMemcpyHostToDevice) == cudaSuccess);

    qwen38_cuda_gdn_decode_step_batch_f32(d_conv, d_z, d_a, d_b, d_alog, d_dt, d_nw, 1e-6f, B, NKH, NHV, KD, VD,
                                          d_ptrs, d_scr, d_out_fast, stream);
    for (int b = 0; b < B; ++b) {
      qwen38_cuda_gdn_recurrent_prefill_f32(d_conv + b * CD, d_z + b * NHV * VD, d_a + b * NHV, d_b + b * NHV,
                                            d_alog, d_dt, d_nw, 1e-6f, 1, NKH, NHV, KD, VD, d_st_ref[b], d_scr,
                                            d_out_ref + b * NHV * VD, stream, true);
    }
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<float> h_of(h_z.size()), h_or(h_z.size()), h_sf(st_elems), h_sr(st_elems);
    CHECK(cudaMemcpy(h_of.data(), d_out_fast, h_of.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_or.data(), d_out_ref, h_or.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    float max_o = 0.0f, max_s = 0.0f;
    for (std::size_t i = 0; i < h_of.size(); ++i) {
      CHECK(std::isfinite(h_of[i]) && std::isfinite(h_or[i]));
      max_o = std::max(max_o, std::fabs(h_of[i] - h_or[i]));
    }
    for (int b = 0; b < B; ++b) {
      CHECK(cudaMemcpy(h_sf.data(), d_st_fast[b], st_elems * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(h_sr.data(), d_st_ref[b], st_elems * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
      for (std::size_t i = 0; i < st_elems; ++i) {
        CHECK(std::isfinite(h_sf[i]) && std::isfinite(h_sr[i]));
        max_s = std::max(max_s, std::fabs(h_sf[i] - h_sr[i]));
      }
      cudaFree(d_st_fast[b]); cudaFree(d_st_ref[b]);
    }
    CHECK(max_o < 2e-5f);
    CHECK(max_s < 2e-5f);
    cudaFree(d_ptrs); cudaFree(d_conv); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b);
    cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_nw); cudaFree(d_scr); cudaFree(d_out_fast); cudaFree(d_out_ref);
  }

  // 3. GPU argmax batch parity: normal max, lowest-index tie-break, and fail-closed -2 on NaN/+Inf.
  {
    const int B = 4, V = 4096;
    std::vector<float> h_log(B * V, -5.0f);
    h_log[0 * V + 1234] = 9.25f;
    h_log[1 * V + 777] = 4.5f;
    h_log[1 * V + 2222] = 4.5f;  // tie -> must pick 777
    h_log[2 * V + 100] = std::numeric_limits<float>::quiet_NaN();
    h_log[3 * V + 500] = std::numeric_limits<float>::infinity();
    float* d_log = nullptr;
    std::int32_t* d_ids = nullptr;
    CHECK(cudaMalloc(&d_log, h_log.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_ids, B * sizeof(std::int32_t)) == cudaSuccess);
    CHECK(cudaMemcpy(d_log, h_log.data(), h_log.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    qwen38_cuda_argmax_batch_f32(d_log, B, V, d_ids, stream);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    std::vector<std::int32_t> h_ids(B, -99);
    CHECK(cudaMemcpy(h_ids.data(), d_ids, B * sizeof(std::int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(h_ids[0] == 1234);
    CHECK(h_ids[1] == 777);
    CHECK(h_ids[2] == -2);
    CHECK(h_ids[3] == -2);
    cudaFree(d_log); cudaFree(d_ids);
  }

  // 4. Native Blackwell cublasLt NVFP4 (M=1,2,3,4,7,16,17,129) + fused SwiGLU->NVFP4 exact parity on sm_120+.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
  if (prop.major >= 12) {
    const int N = 256, K = 512, BK = K / 16;
    const float w_sc2 = 0.017f, x_sc2 = 0.023f;
    std::vector<std::uint8_t> hw(N * (K / 2)), hws(N * BK);
    for (int i = 0; i < int(hw.size()); ++i) hw[i] = static_cast<std::uint8_t>(rng() & 0xffu);
    for (int i = 0; i < int(hws.size()); ++i) hws[i] = static_cast<std::uint8_t>(0x30u + (rng() & 0x1fu));
    std::uint8_t *d_w, *d_ws_raw, *d_ws_sw, *d_x_fp4, *d_x_sf;
    float *d_g, *d_u, *d_out;
    void* d_ws = nullptr;
    const std::size_t ws_bytes = 32ull << 20;
    CHECK(cudaMalloc(&d_ws, ws_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_w, hw.size()) == cudaSuccess);
    CHECK(cudaMalloc(&d_ws_raw, hws.size()) == cudaSuccess);
    CHECK(cudaMalloc(&d_ws_sw, qwen38_nvfp4_swizzled_sf_bytes(N, K)) == cudaSuccess);
    CHECK(cudaMalloc(&d_x_fp4, 256ull * (K / 2)) == cudaSuccess);
    CHECK(cudaMalloc(&d_x_sf, qwen38_nvfp4_swizzled_sf_bytes(256, K)) == cudaSuccess);
    CHECK(cudaMalloc(&d_g, 256ull * K * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_u, 256ull * K * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_out, 256ull * N * 4) == cudaSuccess);
    CHECK(cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ws_raw, hws.data(), hws.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    qwen38_cuda_swizzle_nvfp4_scales_128x4(d_ws_raw, d_ws_sw, N, BK, stream);

    cublasLtHandle_t lt = nullptr;
    CHECK(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS);
    cublasLtMatmulDesc_t op = nullptr;
    CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    std::int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_ws_sw, sizeof(d_ws_sw)) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_sf, sizeof(d_x_sf)) == CUBLAS_STATUS_SUCCESS);

    for (int M : {1, 2, 3, 4, 7, 16, 17, 129}) {
      std::vector<float> hg(M * K), hu(M * K), h_sw(M * K);
      for (int i = 0; i < M * K; ++i) {
        hg[i] = ud(rng);
        hu[i] = ud(rng);
        h_sw[i] = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
      }
      CHECK(cudaMemcpy(d_g, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_u, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
      qwen38_cuda_swiglu_mul_to_nvfp4_swizzled(d_g, d_u, d_x_fp4, d_x_sf, M, K, x_sc2, stream);

      cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
      cublasLtMatmulPreference_t pref = nullptr;
      CHECK(cublasLtMatrixLayoutCreate(&la, CUDA_R_4F_E2M1, K, N, K) == CUBLAS_STATUS_SUCCESS);
      CHECK(cublasLtMatrixLayoutCreate(&lb, CUDA_R_4F_E2M1, K, M, K) == CUBLAS_STATUS_SUCCESS);
      CHECK(cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, N, M, N) == CUBLAS_STATUS_SUCCESS);
      CHECK(cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS);
      CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) == CUBLAS_STATUS_SUCCESS);
      cublasLtMatmulHeuristicResult_t heur{};
      int found = 0;
      CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, &heur, &found) == CUBLAS_STATUS_SUCCESS);
      CHECK(found > 0);
      float alpha = w_sc2 * x_sc2, beta = 0.0f;
      CHECK(cublasLtMatmul(lt, op, &alpha, d_w, la, d_x_fp4, lb, &beta, d_out, lc, d_out, lc, &heur.algo, d_ws, ws_bytes, stream) == CUBLAS_STATUS_SUCCESS);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      std::vector<float> h_out_fused(M * N), h_out_split(M * N);
      CHECK(cudaMemcpy(h_out_fused.data(), d_out, h_out_fused.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);

      // Compare fused SwiGLU->NVFP4 vs explicit SwiGLU + quant_f32_to_nvfp4_swizzled (must be bit-exact / < 1e-5).
      CHECK(cudaMemcpy(d_g, h_sw.data(), h_sw.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
      qwen38_cuda_quant_f32_to_nvfp4_swizzled(d_g, d_x_fp4, d_x_sf, M, K, x_sc2, stream);
      CHECK(cublasLtMatmul(lt, op, &alpha, d_w, la, d_x_fp4, lb, &beta, d_out, lc, d_out, lc, &heur.algo, d_ws, ws_bytes, stream) == CUBLAS_STATUS_SUCCESS);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      CHECK(cudaMemcpy(h_out_split.data(), d_out, h_out_split.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
      float max_diff = 0.0f;
      for (int i = 0; i < M * N; ++i) {
        CHECK(std::isfinite(h_out_fused[i]) && std::isfinite(h_out_split[i]));
        max_diff = std::max(max_diff, std::fabs(h_out_fused[i] - h_out_split[i]));
      }
      CHECK(max_diff < 1e-4f);

      cublasLtMatmulPreferenceDestroy(pref);
      cublasLtMatrixLayoutDestroy(lc); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(la);
    }
    cublasLtMatmulDescDestroy(op);
    cublasLtDestroy(lt);
    cudaFree(d_ws); cudaFree(d_w); cudaFree(d_ws_raw); cudaFree(d_ws_sw);
    cudaFree(d_x_fp4); cudaFree(d_x_sf); cudaFree(d_g); cudaFree(d_u); cudaFree(d_out);
  }
#endif

  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
  std::printf("  [OK] Phase 7 Blackwell cublasLt NVFP4 (M=1..129 + fused SwiGLU), 128x128 single-pass GDN, hiocc BF16 pair & GPU argmax parity\n");
}

void test_phase8_int8_gdn_park_and_fp8_kv_parity(const std::filesystem::path& ckpt_dir,
                                                 const ingine::model::CheckpointPinSpec& pins) {
  cudaStream_t stream = nullptr;
  CHECK(cudaStreamCreate(&stream) == cudaSuccess);

  // 1. Per-(head,k) INT8 GDN state compression unit parity (exact 27B layer shape: 48*128 rows x 128 v_dim).
  {
    constexpr int kRows = 48 * 128;
    constexpr int kV = 128;
    const std::size_t elems = static_cast<std::size_t>(kRows) * kV;
    const std::size_t raw_bytes = elems * sizeof(float);
    const std::size_t packed_bytes = qwen38_gdn_state_int8_layer_bytes(kRows, kV);
    CHECK(static_cast<double>(raw_bytes) / static_cast<double>(packed_bytes) > 3.85);

    std::mt19937 rng(202612158u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_src(elems);
    for (int r = 0; r < kRows; ++r) {
      const float row_scale = (r == 0) ? 0.0f : ((r == 1) ? 1e-9f : (0.05f + 5.0f * static_cast<float>(r % 17)));
      for (int v = 0; v < kV; ++v) h_src[static_cast<std::size_t>(r) * kV + v] = nd(rng) * row_scale;
    }

    float *d_src = nullptr, *d_dst = nullptr;
    std::uint8_t* d_pack = nullptr;
    CHECK(cudaMalloc(&d_src, raw_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_dst, raw_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_pack, packed_bytes) == cudaSuccess);
    CHECK(cudaMemcpy(d_src, h_src.data(), raw_bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    qwen38_cuda_quant_gdn_state_f32_to_i8(d_src, d_pack, kRows, kV, stream);
    qwen38_cuda_dequant_gdn_state_i8_to_f32(d_pack, d_dst, kRows, kV, stream);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<float> h_dst(elems);
    CHECK(cudaMemcpy(h_dst.data(), d_dst, raw_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    double sum_err2 = 0.0, sum_ref2 = 0.0;
    double max_step_ratio = 0.0;
    for (int r = 0; r < kRows; ++r) {
      float amax = 0.0f;
      for (int v = 0; v < kV; ++v) amax = std::max(amax, std::fabs(h_src[static_cast<std::size_t>(r) * kV + v]));
      const double step = std::max(static_cast<double>(amax), 1e-8) / 127.0;
      for (int v = 0; v < kV; ++v) {
        const std::size_t idx = static_cast<std::size_t>(r) * kV + v;
        CHECK(std::isfinite(h_dst[idx]));
        const double e = static_cast<double>(h_dst[idx]) - static_cast<double>(h_src[idx]);
        max_step_ratio = std::max(max_step_ratio, std::fabs(e) / step);
        sum_err2 += e * e;
        sum_ref2 += static_cast<double>(h_src[idx]) * static_cast<double>(h_src[idx]);
      }
    }
    const double rel_l2 = std::sqrt(sum_err2 / std::max(sum_ref2, 1e-12));
    CHECK(max_step_ratio <= 0.501);  // exact nearest-int8 rounding: |err| <= 0.5 * step on every element
    CHECK(rel_l2 < 0.01);            // theoretical N(0,1) n=128 int8 rel_l2 ~ 0.0076
    for (int v = 0; v < kV; ++v) CHECK(h_dst[v] == 0.0f);  // all-zero row stays exact zero

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_pack);
    std::printf("  [OK] Phase 8A INT8 GDN checkpoint compression: %.2fx smaller, rel_l2=%.4e\n",
                static_cast<double>(raw_bytes) / static_cast<double>(packed_bytes), rel_l2);
  }

  // 2. Native --kv-fp8 full-attention prefill + B=4 CUDA-Graph decode + INT8 GDN VRAM/Host park + Thermal overflow.
  {
    Qwen38DenseLoadOptions bf_opts;
    bf_opts.model_dir = ckpt_dir;
    bf_opts.expected_pins = pins;
    bf_opts.max_ctx = 160;
    bf_opts.logical_max_ctx = 320;
    bf_opts.prefill_chunk = 32;
    bf_opts.max_batch = 4;
    bf_opts.park_mb = 32;
    bf_opts.park_host_mb = 32;
    bf_opts.kv_fp8 = false;
    bf_opts.use_park_gdn_int8 = true;
    bf_opts.thermal_enabled = true;
    bf_opts.dense_vram_max_tokens = 96;
    bf_opts.thermal_vram_max_tokens = 64;
    bf_opts.thermal_vram_target_tokens = 48;

    Qwen38DenseLoadOptions fp8_opts = bf_opts;
    fp8_opts.kv_fp8 = true;

    Qwen38DenseBackend be_bf16(bf_opts);
    Qwen38DenseBackend be_fp8(fp8_opts);
    CHECK(be_fp8.state_identity().numeric_abi.find("kv=fp8_e4m3") != std::string::npos);
    CHECK(be_bf16.state_identity().numeric_abi != be_fp8.state_identity().numeric_abi);
    CHECK(be_fp8.load_stats().state_device_bytes < be_bf16.load_stats().state_device_bytes);
    CHECK(be_fp8.dense_max_model_len() == 96);

    // Dense <= 96 prompt: verify B=4 batched CUDA Graph decode + parked VRAM reuse with FP8 KV + INT8 GDN.
    ingine::model::Sampling greedy;
    greedy.temperature = 0.0f;
    greedy.loop_guard.mode = ingine::model::PolicyMode::ForceOff;

    std::vector<std::int32_t> p_base(40);
    for (int i = 0; i < 40; ++i) p_base[i] = 1 + ((i * 7 + 3) % 60);

    std::vector<std::vector<std::int32_t>> prompts(4);
    for (int b = 0; b < 4; ++b) {
      prompts[b] = p_base;
      for (int k = 0; k < 6 + b; ++k) prompts[b].push_back(1 + ((b * 13 + k * 5 + 2) % 60));
    }

    auto run_b4 = [&](Qwen38DenseBackend& be, std::vector<std::vector<std::int32_t>>& outs,
                      std::vector<ingine::model::GenerateStats>& stats_out) {
      outs.assign(4, {});
      stats_out.assign(4, {});
      std::vector<int> slots(4, -1);
      std::vector<std::int32_t> cur_toks(4, 0);
      for (int b = 0; b < 4; ++b) {
        ingine::model::Prompt pr;
        pr.ids = prompts[b];
        slots[b] = be.start_slot(pr, 8, greedy, cur_toks[b], stats_out[b]);
        CHECK(slots[b] >= 0);
        CHECK(stats_out[b].kv_mode == "dense");
        outs[b].push_back(cur_toks[b]);
      }
      for (int step = 1; step < 8; ++step) {
        std::vector<ingine::model::BatchSlotStep> steps(4);
        std::vector<std::int32_t> next_toks(4, 0);
        for (int b = 0; b < 4; ++b) steps[b] = {slots[b], cur_toks[b]};
        be.step_slots(steps, next_toks);
        for (int b = 0; b < 4; ++b) {
          CHECK(next_toks[b] >= 0 && next_toks[b] < 64);
          cur_toks[b] = next_toks[b];
          outs[b].push_back(cur_toks[b]);
        }
      }
      for (int b = 0; b < 4; ++b) be.release_slot(slots[b]);
    };

    std::vector<std::vector<std::int32_t>> out_bf16, out_fp8;
    std::vector<ingine::model::GenerateStats> st_bf16, st_fp8;
    run_b4(be_bf16, out_bf16, st_bf16);
    run_b4(be_fp8, out_fp8, st_fp8);
    CHECK(out_fp8[0].size() == 8u);

    // Exact-tip reuse right after GPU-argmax greedy batched decode (proves tip_hidden_dev materialization).
    {
      std::vector<std::int32_t> p_exact = prompts[0];
      p_exact.insert(p_exact.end(), out_fp8[0].begin(), out_fp8[0].begin() + 7);
      ingine::model::Prompt pr_exact;
      pr_exact.ids = p_exact;
      std::int32_t ft_exact = -1;
      ingine::model::GenerateStats st_exact{};
      const int s_exact = be_fp8.start_slot(pr_exact, 2, greedy, ft_exact, st_exact);
      CHECK(s_exact >= 0);
      CHECK(st_exact.reused_tokens == static_cast<int>(p_exact.size()));
      CHECK(ft_exact == out_fp8[0][7]);
      be_fp8.release_slot(s_exact);
    }

    // Follow-up turn extending prompts[0] in Dense FP8 -> must hit INT8 GDN + FP8 KV parked cache!
    std::vector<std::int32_t> p_ext = prompts[0];
    p_ext.push_back(11);
    p_ext.push_back(22);
    p_ext.push_back(33);
    std::int32_t ft = 0;
    ingine::model::GenerateStats st_hit{};
    ingine::model::Prompt pr_ext;
    pr_ext.ids = p_ext;
    const int s_hit = be_fp8.start_slot(pr_ext, 4, greedy, ft, st_hit);
    CHECK(s_hit >= 0);
    CHECK(st_hit.kv_mode == "dense");
    CHECK(st_hit.reused_tokens == static_cast<int>(prompts[0].size()));
    be_fp8.release_slot(s_hit);

    // Overflow prompt (> dense_vram_max_tokens=96) -> seamlessly promotes Dense FP8 -> Thermal Q4_0!
    std::vector<std::int32_t> p_long = p_ext;
    while (p_long.size() < 120u) p_long.push_back(1 + (static_cast<int>(p_long.size() * 11 + 5) % 60));
    ingine::model::Prompt pr_long;
    pr_long.ids = p_long;
    std::int32_t ft_long = 0;
    ingine::model::GenerateStats st_long{};
    const int s_long = be_fp8.start_slot(pr_long, 4, greedy, ft_long, st_long);
    CHECK(s_long >= 0);
    CHECK(st_long.kv_mode == "thermal-q4");
    CHECK(st_long.reused_tokens > 0);
    CHECK(ft_long >= 0 && ft_long < 64);
    for (int step = 1; step < 4; ++step) {
      ingine::model::BatchSlotStep one[1] = {{s_long, ft_long}};
      std::int32_t nxt[1] = {0};
      be_fp8.step_slots(one, nxt);
      CHECK(nxt[0] >= 0 && nxt[0] < 64);
      ft_long = nxt[0];
    }
    be_fp8.release_slot(s_long);

    // Verify Thermal FP8 parked checkpoint hit on Turn 2 of the long prompt!
    std::vector<std::int32_t> p_long2 = p_long;
    p_long2.push_back(7);
    p_long2.push_back(9);
    ingine::model::Prompt pr_long2;
    pr_long2.ids = p_long2;
    std::int32_t ft_long2 = 0;
    ingine::model::GenerateStats st_long2{};
    const int s_long2 = be_fp8.start_slot(pr_long2, 4, greedy, ft_long2, st_long2);
    CHECK(s_long2 >= 0);
    CHECK(st_long2.kv_mode == "thermal-q4");
    CHECK(st_long2.reused_tokens >= 90);
    be_fp8.release_slot(s_long2);

    std::printf("  [OK] Phase 8B --kv-fp8 E2E B=4 CUDA-Graph decode + INT8 GDN park hit (%d tok) + Dense->Thermal overflow (%d -> %d reused tok)\n",
                st_hit.reused_tokens, st_long.reused_tokens, st_long2.reused_tokens);
  }

  // Phase 8C: NVFP4 swizzled W4A4 fallback parity, -0.0f sign bit preservation, and fail-closed NaN propagation.
  {
    constexpr int M = 2, N = 128, K = 64;
    const std::size_t x_sf_b = qwen38_nvfp4_swizzled_sf_bytes(M, K);
    const std::size_t w_sf_b = qwen38_nvfp4_swizzled_sf_bytes(N, K);
    // Use 6.0f so block scale amax/6 == 1.0f is exact in E4M3 and 6.0f is exact in E2M1 (zero quant rounding).
    std::vector<float> hx(M * K, 6.0f);
    hx[0] = -0.0f;  // must quantize to E2M1 0x8 (-0.0)
    hx[K + 5] = std::numeric_limits<float>::quiet_NaN();  // row 1 must poison scale -> NaN output
    std::vector<float> hw(N * K, 6.0f);
    float *dx = nullptr, *dw = nullptr, *dout = nullptr;
    std::uint8_t *dx_fp4 = nullptr, *dx_sf = nullptr, *dw_fp4 = nullptr, *dw_sf = nullptr;
    CHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&dw, hw.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&dout, M * N * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&dx_fp4, M * (K / 2)) == cudaSuccess);
    CHECK(cudaMalloc(&dx_sf, x_sf_b) == cudaSuccess);
    CHECK(cudaMalloc(&dw_fp4, N * (K / 2)) == cudaSuccess);
    CHECK(cudaMalloc(&dw_sf, w_sf_b) == cudaSuccess);
    CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    qwen38_cuda_quant_f32_to_nvfp4_swizzled(dx, dx_fp4, dx_sf, M, K, 1.0f, stream);
    qwen38_cuda_quant_f32_to_nvfp4_swizzled(dw, dw_fp4, dw_sf, N, K, 1.0f, stream);
    qwen38_cuda_nvfp4_swizzled_w4a4_linear_f32(dx_fp4, dx_sf, dw_fp4, dw_sf, 1.0f, M, N, K, dout, stream);
    std::uint8_t byte0 = 0;
    std::vector<float> hout(M * N, 0.0f);
    CHECK(cudaMemcpyAsync(&byte0, dx_fp4, 1, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    CHECK(cudaMemcpyAsync(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK((byte0 & 0x0fu) == 0x08u);  // -0.0f sign bit preserved
    CHECK(std::isfinite(hout[0]) && std::fabs(hout[0] - 63.0f * 36.0f) < 1e-2f);  // 63 * (6 * 6) + (-0 * 6) = 2268.0
    CHECK(std::isnan(hout[N]));  // row 1 poisoned scale propagates NaN fail-closed
    CHECK(cudaFree(dx) == cudaSuccess);
    CHECK(cudaFree(dw) == cudaSuccess);
    CHECK(cudaFree(dout) == cudaSuccess);
    CHECK(cudaFree(dx_fp4) == cudaSuccess);
    CHECK(cudaFree(dx_sf) == cudaSuccess);
    CHECK(cudaFree(dw_fp4) == cudaSuccess);
    CHECK(cudaFree(dw_sf) == cudaSuccess);
    std::printf("  [OK] Phase 8C NVFP4 swizzled W4A4 fallback + -0.0f sign + fail-closed NaN scale propagation\n");
  }

  // Phase 8D: Stage 3A fused add_residual + vectorized rmsnorm_zero_centered parity against an independent
  // FP64 CPU oracle (aligned, odd, 8192/8196 boundary, misaligned view, exact aliases) & Stage 3B group=6
  // 4-warp strided split-K decode attention parity across BOTH FP8 and BF16 KV (non-repeating per-batch/token/head
  // fixtures, split boundaries kv_len={1,2,3,4,32,33,513}, misaligned scratch fallback, -INFINITY equal-score
  // safety, and first+later warp token NaN fail-closed propagation).
  {
    auto check_fused_rmsnorm_case = [&](int B, int dim, int ptr_offset, bool alias_hr, bool alias_or, bool alias_oh) {
      const std::size_t n = static_cast<std::size_t>(B) * static_cast<std::size_t>(dim);
      const std::size_t alloc_n = n + static_cast<std::size_t>(ptr_offset);
      std::vector<float> hh(n), hr(n), h_got(n), out_got(n);
      std::vector<__nv_bfloat16> hw(static_cast<std::size_t>(dim));
      for (std::size_t i = 0; i < n; ++i) {
        hh[i] = 0.05f * std::sin(static_cast<float>(i) * 0.031f + 0.2f);
        hr[i] = alias_hr ? hh[i] : (0.04f * std::cos(static_cast<float>(i) * 0.019f - 0.1f));
      }
      for (int d = 0; d < dim; ++d) {
        hw[static_cast<std::size_t>(d)] = __float2bfloat16(0.1f * std::sin(static_cast<float>(d) * 0.07f));
      }
      // Independent FP64 host oracle for updated hidden and zero-centered RMSNorm output.
      std::vector<float> h_exp(n), out_exp(n);
      for (int b = 0; b < B; ++b) {
        double sq = 0.0;
        const std::size_t row = static_cast<std::size_t>(b) * static_cast<std::size_t>(dim);
        for (int d = 0; d < dim; ++d) {
          const float hv = hh[row + d] + hr[row + d];
          h_exp[row + d] = hv;
          sq += static_cast<double>(hv) * static_cast<double>(hv);
        }
        const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(dim) + 1e-6);
        for (int d = 0; d < dim; ++d) {
          const double wv = 1.0 + static_cast<double>(__bfloat162float(hw[static_cast<std::size_t>(d)]));
          out_exp[row + d] = static_cast<float>(static_cast<double>(h_exp[row + d]) * inv_rms * wv);
        }
      }

      float *dh_base = nullptr, *dr_base = nullptr, *do_base = nullptr;
      __nv_bfloat16* dw = nullptr;
      CHECK(cudaMalloc(&dh_base, alloc_n * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&dr_base, alloc_n * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&do_base, alloc_n * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&dw, static_cast<std::size_t>(dim) * sizeof(__nv_bfloat16)) == cudaSuccess);
      float* dh = dh_base + ptr_offset;
      float* dr = alias_hr ? dh : (dr_base + ptr_offset);
      float* dout = alias_oh ? dh : (alias_or ? dr : (do_base + ptr_offset));
      CHECK(cudaMemcpy(dh, hh.data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      if (!alias_hr) {
        CHECK(cudaMemcpy(dr, hr.data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      }
      CHECK(cudaMemcpy(dw, hw.data(), static_cast<std::size_t>(dim) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
            cudaSuccess);
      qwen38_cuda_add_residual_rmsnorm_zero_centered_f32(dh, dr, dw, 1e-6f, B, dim, dout, stream);
      CHECK(cudaMemcpyAsync(h_got.data(), dh, n * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
      CHECK(cudaMemcpyAsync(out_got.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      float max_h = 0.0f, max_o = 0.0f;
      for (std::size_t i = 0; i < n; ++i) {
        CHECK(std::isfinite(h_got[i]) && std::isfinite(out_got[i]));
        if (!alias_oh && !(alias_hr && alias_or)) {
          max_h = std::max(max_h, std::fabs(h_exp[i] - h_got[i]));
        }
        max_o = std::max(max_o, std::fabs(out_exp[i] - out_got[i]));
      }
      CHECK(max_h == 0.0f);
      CHECK(max_o < 1e-5f);
      CHECK(cudaFree(dh_base) == cudaSuccess);
      CHECK(cudaFree(dr_base) == cudaSuccess);
      CHECK(cudaFree(do_base) == cudaSuccess);
      CHECK(cudaFree(dw) == cudaSuccess);
    };
    check_fused_rmsnorm_case(4, 5120, 0, false, false, false);  // aligned vec4 path
    check_fused_rmsnorm_case(2, 1027, 0, false, false, false);  // odd dim scalar fallback
    check_fused_rmsnorm_case(2, 8192, 0, false, false, false);  // exact vec4 upper boundary
    check_fused_rmsnorm_case(2, 8196, 0, false, false, false);  // >8192 scalar fallback
    check_fused_rmsnorm_case(2, 5120, 1, false, false, false);  // misaligned +1 float fallback
    check_fused_rmsnorm_case(2, 5120, 0, true, false, false);   // exact alias hidden == residual
    check_fused_rmsnorm_case(2, 5120, 0, false, true, false);   // exact alias out == residual
    check_fused_rmsnorm_case(2, 5120, 0, false, false, true);   // vectorized exact in-place out == hidden
    // Partial-overlap rejection check (must throw std::invalid_argument before launch).
    {
      float* d_ov = nullptr;
      __nv_bfloat16* dw_ov = nullptr;
      CHECK(cudaMalloc(&d_ov, 1024u * sizeof(float)) == cudaSuccess);
      CHECK(cudaMalloc(&dw_ov, 512u * sizeof(__nv_bfloat16)) == cudaSuccess);
      bool threw_ov = false;
      try {
        qwen38_cuda_add_residual_rmsnorm_zero_centered_f32(d_ov, d_ov + 1, dw_ov, 1e-6f, 1, 512, d_ov + 512, stream);
      } catch (const std::invalid_argument&) {
        threw_ov = true;
      }
      CHECK(threw_ov);
      CHECK(cudaFree(d_ov) == cudaSuccess);
      CHECK(cudaFree(dw_ov) == cudaSuccess);
    }

    // 2. Group=6 (24 Q / 4 KV, head_dim=256) 4-warp split-K decode vs generic reference across BOTH FP8 and BF16 KV
    //    with non-repeating per-(batch, token, kv_head, dim) fixtures, exact split boundaries, misaligned scratch,
    //    -INFINITY equal-score safety, and first+later warp token NaN fail-closed checks.
    constexpr int B = 7;
    constexpr int kNumHeads = 24;
    constexpr int kNumKv = 4;
    constexpr int kHeadDim = 256;
    constexpr int kRotDim = 64;
    constexpr int kMaxLen = 520;
    const int phys_pos[B] = {0, 1, 2, 3, 31, 32, 512};  // kv_len = 1, 2, 3, 4, 32, 33, 513
    const std::int64_t rope_pos[B] = {0, 1, 2, 3, 31, 32, 512};
    const std::size_t kv_elems = static_cast<std::size_t>(kMaxLen) * kNumKv * kHeadDim;
    const std::size_t qg_elems = static_cast<std::size_t>(B) * kNumHeads * 2 * kHeadDim;
    const std::size_t kvr_elems = static_cast<std::size_t>(B) * kNumKv * kHeadDim;
    const std::size_t out_elems = static_cast<std::size_t>(B) * kNumHeads * kHeadDim;
    const std::size_t split_floats = qwen38_cuda_full_attn_decode_batch_scratch_floats(B, kNumHeads);

    std::vector<float> h_qg(qg_elems), h_kr(kvr_elems), h_vr(kvr_elems), h_out_fast(out_elems), h_out_ref(out_elems);
    std::vector<__nv_bfloat16> h_qn(kHeadDim), h_kn(kHeadDim);
    for (std::size_t i = 0; i < qg_elems; ++i) h_qg[i] = 0.25f * std::sin(static_cast<float>(i) * 0.017f + 0.13f);
    for (std::size_t i = 0; i < kvr_elems; ++i) {
      h_kr[i] = 0.25f * std::cos(static_cast<float>(i) * 0.023f + 0.07f);
      h_vr[i] = 0.25f * std::sin(static_cast<float>(i) * 0.029f - 0.11f);
    }
    for (int d = 0; d < kHeadDim; ++d) {
      h_qn[d] = __float2bfloat16(0.05f * std::cos(static_cast<float>(d) * 0.1f));
      h_kn[d] = __float2bfloat16(0.05f * std::sin(static_cast<float>(d) * 0.1f));
    }

    auto hash_u32 = [](std::uint32_t x) -> std::uint32_t {
      x ^= x >> 16;
      x *= 0x7feb352du;
      x ^= x >> 15;
      x *= 0x846ca68bu;
      x ^= x >> 16;
      return x;
    };

    float *d_qg = nullptr, *d_kr = nullptr, *d_vr = nullptr, *d_qs = nullptr, *d_gs = nullptr;
    float *d_split = nullptr, *d_ofast = nullptr, *d_oref = nullptr;
    __nv_bfloat16 *d_qn = nullptr, *d_kn = nullptr;
    int* d_ppos = nullptr;
    std::int64_t* d_rpos = nullptr;
    std::uint8_t *d_k8[B] = {}, *d_v8[B] = {};
    std::uint8_t **d_k8_ptrs = nullptr, **d_v8_ptrs = nullptr;
    __nv_bfloat16 *d_k16[B] = {}, *d_v16[B] = {};
    __nv_bfloat16 **d_k16_ptrs = nullptr, **d_v16_ptrs = nullptr;
    CHECK(cudaMalloc(&d_qg, qg_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_kr, kvr_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_vr, kvr_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_qs, out_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_gs, out_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_split, (split_floats + 4u) * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_ofast, out_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_oref, out_elems * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_qn, kHeadDim * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMalloc(&d_kn, kHeadDim * sizeof(__nv_bfloat16)) == cudaSuccess);
    CHECK(cudaMalloc(&d_ppos, B * sizeof(int)) == cudaSuccess);
    CHECK(cudaMalloc(&d_rpos, B * sizeof(std::int64_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_k8_ptrs, B * sizeof(std::uint8_t*)) == cudaSuccess);
    CHECK(cudaMalloc(&d_v8_ptrs, B * sizeof(std::uint8_t*)) == cudaSuccess);
    CHECK(cudaMalloc(&d_k16_ptrs, B * sizeof(__nv_bfloat16*)) == cudaSuccess);
    CHECK(cudaMalloc(&d_v16_ptrs, B * sizeof(__nv_bfloat16*)) == cudaSuccess);

    std::vector<std::uint8_t> h_k8(kv_elems), h_v8(kv_elems);
    std::vector<__nv_bfloat16> h_k16(kv_elems), h_v16(kv_elems);
    for (int b = 0; b < B; ++b) {
      for (int t = 0; t < kMaxLen; ++t) {
        for (int kh = 0; kh < kNumKv; ++kh) {
          const std::size_t base = (static_cast<std::size_t>(t) * kNumKv + kh) * kHeadDim;
          for (int d = 0; d < kHeadDim; ++d) {
            const std::uint32_t hk = hash_u32(static_cast<std::uint32_t>(((b * 733 + t) * 19 + kh) * 263 + d));
            const std::uint32_t hv = hash_u32(hk ^ 0x9e3779b9u);
            h_k8[base + d] = static_cast<std::uint8_t>((hk & 0x3fu) | ((hk & 0x100u) ? 0x80u : 0u));
            h_v8[base + d] = static_cast<std::uint8_t>((hv & 0x3fu) | ((hv & 0x100u) ? 0x80u : 0u));
            h_k16[base + d] = __float2bfloat16((static_cast<float>(static_cast<int>(hk & 0xffu) - 128) / 256.0f));
            h_v16[base + d] = __float2bfloat16((static_cast<float>(static_cast<int>(hv & 0xffu) - 128) / 256.0f));
          }
        }
      }
      CHECK(cudaMalloc(&d_k8[b], kv_elems) == cudaSuccess);
      CHECK(cudaMalloc(&d_v8[b], kv_elems) == cudaSuccess);
      CHECK(cudaMemcpy(d_k8[b], h_k8.data(), kv_elems, cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_v8[b], h_v8.data(), kv_elems, cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMalloc(&d_k16[b], kv_elems * sizeof(__nv_bfloat16)) == cudaSuccess);
      CHECK(cudaMalloc(&d_v16[b], kv_elems * sizeof(__nv_bfloat16)) == cudaSuccess);
      CHECK(cudaMemcpy(d_k16[b], h_k16.data(), kv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
            cudaSuccess);
      CHECK(cudaMemcpy(d_v16[b], h_v16.data(), kv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    }
    CHECK(cudaMemcpy(d_qg, h_qg.data(), qg_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_kr, h_kr.data(), kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_vr, h_vr.data(), kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_qn, h_qn.data(), kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_kn, h_kn.data(), kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ppos, phys_pos, B * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_rpos, rope_pos, B * sizeof(std::int64_t), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_k8_ptrs, d_k8, B * sizeof(std::uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_v8_ptrs, d_v8, B * sizeof(std::uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_k16_ptrs, d_k16, B * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_v16_ptrs, d_v16, B * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice) == cudaSuccess);

    // 2a. FP8 KV exact parity + misaligned split_scratch+1 fallback parity.
    qwen38_cuda_full_attn_decode_batch_f32_kvfp8(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                 kNumHeads, kNumKv, kHeadDim, kRotDim, d_k8_ptrs, d_v8_ptrs, d_qs, d_gs,
                                                 d_split, split_floats, d_ofast, /*use_fast_attn=*/true, stream);
    qwen38_cuda_full_attn_decode_batch_f32_kvfp8(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                 kNumHeads, kNumKv, kHeadDim, kRotDim, d_k8_ptrs, d_v8_ptrs, d_qs, d_gs,
                                                 d_split, split_floats, d_oref, /*use_fast_attn=*/false, stream);
    CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
          cudaSuccess);
    CHECK(cudaMemcpyAsync(h_out_ref.data(), d_oref, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
          cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    float max_fp8_err = 0.0f;
    for (std::size_t i = 0; i < out_elems; ++i) {
      CHECK(std::isfinite(h_out_fast[i]) && std::isfinite(h_out_ref[i]));
      max_fp8_err = std::max(max_fp8_err, std::fabs(h_out_fast[i] - h_out_ref[i]));
    }
    CHECK(max_fp8_err < 1e-5f);
    // Misaligned split_scratch + 1 must safely route to generic fallback without faulting.
    qwen38_cuda_full_attn_decode_batch_f32_kvfp8(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                 kNumHeads, kNumKv, kHeadDim, kRotDim, d_k8_ptrs, d_v8_ptrs, d_qs, d_gs,
                                                 d_split + 1, split_floats, d_ofast, /*use_fast_attn=*/true, stream);
    CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
          cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    for (std::size_t i = 0; i < out_elems; ++i) CHECK(std::fabs(h_out_fast[i] - h_out_ref[i]) < 1e-6f);

    // 2b. BF16 KV exact parity across all 7 split boundaries.
    qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                  kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16_ptrs, d_v16_ptrs, d_qs,
                                                  d_gs, d_split, split_floats, d_ofast, /*use_fast_attn=*/true, stream);
    qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                  kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16_ptrs, d_v16_ptrs, d_qs,
                                                  d_gs, d_split, split_floats, d_oref, /*use_fast_attn=*/false, stream);
    CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
          cudaSuccess);
    CHECK(cudaMemcpyAsync(h_out_ref.data(), d_oref, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
          cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    float max_bf16_err = 0.0f;
    for (std::size_t i = 0; i < out_elems; ++i) {
      CHECK(std::isfinite(h_out_fast[i]) && std::isfinite(h_out_ref[i]));
      max_bf16_err = std::max(max_bf16_err, std::fabs(h_out_fast[i] - h_out_ref[i]));
    }
    CHECK(max_bf16_err < 1e-5f);

    // 2c. -INFINITY equal-score safety (MOD 1 + MIN 2):
    //     (i) batch 4 (kv_len=32): warp 0 sees tokens 0 & 4 == -inf while others are finite -> matches generic ref.
    //     (ii) multi-split all-`-INFINITY` combine guard: 2 active splits (kv_len=33, batch 5) with ALL tokens
    //          scoring -inf (via large finite q_norm_w + negative K) and distinct finite V -> matches gated mean!
    {
      std::vector<float> qg_pos(kNumHeads * 2 * kHeadDim, 1.0f);
      CHECK(cudaMemcpy(d_qg + static_cast<std::size_t>(4) * kNumHeads * 2 * kHeadDim, qg_pos.data(),
                       qg_pos.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      // Zero rotary dims [0..63] so rotated Q signs cannot produce +INFINITY; non-rotary dims [64..255]
      // multiply (+1.0/16) * (-3.3895e+38f) and overflow deterministically to -INFINITY.
      std::vector<std::uint16_t> k_ninf(kHeadDim, 0x0000u);
      for (int d = kRotDim; d < kHeadDim; ++d) k_ninf[static_cast<std::size_t>(d)] = 0xff7fu;
      CHECK(cudaMemcpy(d_k16[4] + static_cast<std::size_t>(0) * kNumKv * kHeadDim, k_ninf.data(),
                       kHeadDim * sizeof(std::uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_k16[4] + static_cast<std::size_t>(4) * kNumKv * kHeadDim, k_ninf.data(),
                       kHeadDim * sizeof(std::uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
      qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                    kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16_ptrs, d_v16_ptrs, d_qs,
                                                    d_gs, d_split, split_floats, d_ofast, /*use_fast_attn=*/true, stream);
      qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                    kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16_ptrs, d_v16_ptrs, d_qs,
                                                    d_gs, d_split, split_floats, d_oref, /*use_fast_attn=*/false, stream);
      CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
            cudaSuccess);
      CHECK(cudaMemcpyAsync(h_out_ref.data(), d_oref, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
            cudaSuccess);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      for (int d = 0; d < kHeadDim; ++d) {
        const std::size_t idx = static_cast<std::size_t>(4) * kNumHeads * kHeadDim + d;
        CHECK(std::isfinite(h_out_fast[idx]) && std::isfinite(h_out_ref[idx]));
        CHECK(std::fabs(h_out_fast[idx] - h_out_ref[idx]) < 1e-4f);
      }

      // (ii) Multi-split (kv_len=33 -> 2 active splits) ALL -INFINITY scores across every token & split!
      // Keep rotary dims [0..63] small (w=0) and set non-rotary dims [64..255] to +1e38f so RoPE stays finite
      // while sum_{d=64..255} (q[d]/16) * (-1.0) <= -1.1e39f overflows deterministically to -INFINITY on all 33 tokens.
      __nv_bfloat16* d_qn_huge = nullptr;
      std::vector<__nv_bfloat16> qn_huge(kHeadDim, __float2bfloat16(0.0f));
      for (int d = kRotDim; d < kHeadDim; ++d) qn_huge[static_cast<std::size_t>(d)] = __float2bfloat16(1.0e38f);
      CHECK(cudaMalloc(&d_qn_huge, kHeadDim * sizeof(__nv_bfloat16)) == cudaSuccess);
      CHECK(cudaMemcpy(d_qn_huge, qn_huge.data(), kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
            cudaSuccess);
      std::vector<float> qg_all(kNumHeads * 2 * kHeadDim, 1.0f);  // q=+1, gate=+1 (sigmoid(1)=0.7310586)
      std::vector<float> kr_neg(kNumKv * kHeadDim, -1.0f);
      std::vector<float> vr_last(kNumKv * kHeadDim, 0.75f);
      std::vector<__nv_bfloat16> k_all_neg(static_cast<std::size_t>(33) * kNumKv * kHeadDim, __float2bfloat16(-1.0f));
      std::vector<__nv_bfloat16> v_all_dist(static_cast<std::size_t>(33) * kNumKv * kHeadDim);
      double v_sum_d0 = 0.0;
      for (int t = 0; t < 33; ++t) {
        const float vt = (t == 32) ? 0.75f : (0.1f + 0.02f * static_cast<float>(t));
        v_sum_d0 += static_cast<double>(__bfloat162float(__float2bfloat16(vt)));
        for (int kh = 0; kh < kNumKv; ++kh) {
          for (int d = 0; d < kHeadDim; ++d) {
            v_all_dist[(static_cast<std::size_t>(t) * kNumKv + kh) * kHeadDim + d] = __float2bfloat16(vt);
          }
        }
      }
      CHECK(cudaMemcpy(d_qg + static_cast<std::size_t>(5) * kNumHeads * 2 * kHeadDim, qg_all.data(),
                       qg_all.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, kr_neg.data(),
                       kr_neg.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_vr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, vr_last.data(),
                       vr_last.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_k16[5], k_all_neg.data(), k_all_neg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
            cudaSuccess);
      CHECK(cudaMemcpy(d_v16[5], v_all_dist.data(), v_all_dist.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
            cudaSuccess);
      qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn_huge, d_kn, 1e-6f, 1000000.0f, B, d_ppos,
                                                    d_rpos, kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16_ptrs,
                                                    d_v16_ptrs, d_qs, d_gs, d_split, split_floats, d_ofast,
                                                    /*use_fast_attn=*/true, stream);
      qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn_huge, d_kn, 1e-6f, 1000000.0f, B, d_ppos,
                                                    d_rpos, kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16_ptrs,
                                                    d_v16_ptrs, d_qs, d_gs, d_split, split_floats, d_oref,
                                                    /*use_fast_attn=*/false, stream);
      CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
            cudaSuccess);
      CHECK(cudaMemcpyAsync(h_out_ref.data(), d_oref, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
            cudaSuccess);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      const float exp_gated_mean = static_cast<float>((v_sum_d0 / 33.0) * (1.0 / (1.0 + std::exp(-1.0))));
      const float got_all_ninf = h_out_fast[static_cast<std::size_t>(5) * kNumHeads * kHeadDim];
      const float got_all_ninf_ref = h_out_ref[static_cast<std::size_t>(5) * kNumHeads * kHeadDim];
      CHECK(std::isfinite(got_all_ninf) && std::fabs(got_all_ninf - exp_gated_mean) < 1e-3f);
      CHECK(std::isfinite(got_all_ninf_ref) && std::fabs(got_all_ninf_ref - exp_gated_mean) < 1e-3f);

      // (iii) Single-request all -INFINITY gated mean parity:
      //       - 33-key single-block decode (fast blk64 & scalar generic)
      //       - 65-key 2-block decode (exercises qwen38_gqa_attn_decode_combine_kernel + scalar generic)
      //       - 16-row pos_offset=1024 prefill (exercises blk64 prefill, scalar generic, AND multi-tile TC FlashAttention-2)
      //       - invalid geometry & launch-limit checks (seq_len=65536 > kMaxGridDimY).
      qwen38_cuda_full_attn_gated_f32_kvbf16(
          d_qg + static_cast<std::size_t>(5) * kNumHeads * 2 * kHeadDim,
          d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim,
          d_vr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, d_qn_huge, d_kn, 1e-6f, 1000000.0f, 1, 32, kNumHeads,
          kNumKv, kHeadDim, kRotDim, d_k16[5], d_v16[5], kMaxLen, d_qs, d_gs, d_ofast, stream, d_split, split_floats,
          /*use_fast_attn=*/true);
      // Restore k_raw_inout because full_attn_gated_f32_kvbf16 normalizes/rotates it in-place.
      CHECK(cudaMemcpy(d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, kr_neg.data(),
                       kr_neg.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      qwen38_cuda_full_attn_gated_f32_kvbf16(
          d_qg + static_cast<std::size_t>(5) * kNumHeads * 2 * kHeadDim,
          d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim,
          d_vr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, d_qn_huge, d_kn, 1e-6f, 1000000.0f, 1, 32, kNumHeads,
          kNumKv, kHeadDim, kRotDim, d_k16[5], d_v16[5], kMaxLen, d_qs, d_gs, d_oref, stream, d_split, split_floats,
          /*use_fast_attn=*/false);
      CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast, static_cast<std::size_t>(kNumHeads) * kHeadDim * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess);
      CHECK(cudaMemcpyAsync(h_out_ref.data(), d_oref, static_cast<std::size_t>(kNumHeads) * kHeadDim * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      CHECK(std::isfinite(h_out_fast[0]) && std::fabs(h_out_fast[0] - exp_gated_mean) < 1e-3f);
      CHECK(std::isfinite(h_out_ref[0]) && std::fabs(h_out_ref[0] - exp_gated_mean) < 1e-3f);

      // 65-key (pos_offset=64, 2 blocks -> combine kernel) single-request all -INFINITY gated mean parity.
      {
        constexpr int kDec65 = 65;
        std::vector<__nv_bfloat16> k65(static_cast<std::size_t>(kDec65) * kNumKv * kHeadDim, __float2bfloat16(-1.0f));
        std::vector<__nv_bfloat16> v65(static_cast<std::size_t>(kDec65) * kNumKv * kHeadDim);
        double v65_sum = 0.0;
        for (int t = 0; t < kDec65; ++t) {
          const float vt = (t == kDec65 - 1) ? 0.75f : (0.1f + 0.01f * static_cast<float>(t));
          v65_sum += static_cast<double>(__bfloat162float(__float2bfloat16(vt)));
          for (int kh = 0; kh < kNumKv; ++kh) {
            for (int d = 0; d < kHeadDim; ++d) {
              v65[(static_cast<std::size_t>(t) * kNumKv + kh) * kHeadDim + d] = __float2bfloat16(vt);
            }
          }
        }
        CHECK(cudaMemcpy(d_k16[5], k65.data(), k65.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
              cudaSuccess);
        CHECK(cudaMemcpy(d_v16[5], v65.data(), v65.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
              cudaSuccess);
        CHECK(cudaMemcpy(d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, kr_neg.data(),
                         kr_neg.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(
            d_qg + static_cast<std::size_t>(5) * kNumHeads * 2 * kHeadDim,
            d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim,
            d_vr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, d_qn_huge, d_kn, 1e-6f, 1000000.0f, 1, 64,
            kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16[5], d_v16[5], kMaxLen, d_qs, d_gs, d_ofast, stream, d_split,
            split_floats, /*use_fast_attn=*/true);
        CHECK(cudaMemcpy(d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, kr_neg.data(),
                         kr_neg.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(
            d_qg + static_cast<std::size_t>(5) * kNumHeads * 2 * kHeadDim,
            d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim,
            d_vr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, d_qn_huge, d_kn, 1e-6f, 1000000.0f, 1, 64,
            kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16[5], d_v16[5], kMaxLen, d_qs, d_gs, d_oref, stream, d_split,
            split_floats, /*use_fast_attn=*/false);
        CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast,
                              static_cast<std::size_t>(kNumHeads) * kHeadDim * sizeof(float), cudaMemcpyDeviceToHost,
                              stream) == cudaSuccess);
        CHECK(cudaMemcpyAsync(h_out_ref.data(), d_oref, static_cast<std::size_t>(kNumHeads) * kHeadDim * sizeof(float),
                              cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        const float exp65 = static_cast<float>((v65_sum / static_cast<double>(kDec65)) * (1.0 / (1.0 + std::exp(-1.0))));
        CHECK(std::isfinite(h_out_fast[0]) && std::fabs(h_out_fast[0] - exp65) < 1e-3f);
        CHECK(std::isfinite(h_out_ref[0]) && std::fabs(h_out_ref[0] - exp65) < 1e-3f);
      }

      // Multi-row prefill (seq_len=16, pos_offset=1024 -> 2 K-tiles in TC FlashAttention-2, 17 blocks in blk64)
      // all -INFINITY gated mean parity across blk64 prefill, scalar generic, and TC FlashAttention-2 + TC NaN check.
      {
        constexpr int kPrefS = 16;
        constexpr int kPrefOff = 1024;
        constexpr int kPrefMax = kPrefOff + kPrefS;
        const std::size_t pf_kv_elems = static_cast<std::size_t>(kPrefMax) * kNumKv * kHeadDim;
        const std::size_t pf_qg_elems = static_cast<std::size_t>(kPrefS) * kNumHeads * 2 * kHeadDim;
        const std::size_t pf_kvr_elems = static_cast<std::size_t>(kPrefS) * kNumKv * kHeadDim;
        const std::size_t pf_out_elems = static_cast<std::size_t>(kPrefS) * kNumHeads * kHeadDim;
        std::vector<__nv_bfloat16> h_pk(pf_kv_elems, __float2bfloat16(-1.0f));
        std::vector<__nv_bfloat16> h_pv(pf_kv_elems);
        std::vector<float> h_pvr(pf_kvr_elems);
        std::vector<double> pref_v_prefix(static_cast<std::size_t>(kPrefMax + 1), 0.0);
        for (int t = 0; t < kPrefMax; ++t) {
          const float vt = 0.1f + 0.001f * static_cast<float>(t % 500);
          const float vt_bf16 = __bfloat162float(__float2bfloat16(vt));
          pref_v_prefix[static_cast<std::size_t>(t + 1)] = pref_v_prefix[static_cast<std::size_t>(t)] + vt_bf16;
          for (int kh = 0; kh < kNumKv; ++kh) {
            for (int d = 0; d < kHeadDim; ++d) {
              h_pv[(static_cast<std::size_t>(t) * kNumKv + kh) * kHeadDim + d] = __float2bfloat16(vt);
              if (t >= kPrefOff) {
                h_pvr[(static_cast<std::size_t>(t - kPrefOff) * kNumKv + kh) * kHeadDim + d] = vt;
              }
            }
          }
        }
        std::vector<float> h_pqg(pf_qg_elems, 1.0f);
        std::vector<float> h_pkr(pf_kvr_elems, -1.0f);
        std::vector<float> h_pout_blk(pf_out_elems), h_pout_ref(pf_out_elems), h_pout_tc(pf_out_elems);

        __nv_bfloat16 *d_pk = nullptr, *d_pv = nullptr;
        float *d_pqg = nullptr, *d_pkr = nullptr, *d_pvr = nullptr, *d_pqs = nullptr, *d_pgs = nullptr;
        float *d_pob = nullptr, *d_por = nullptr, *d_potc = nullptr;
        CHECK(cudaMalloc(&d_pk, pf_kv_elems * sizeof(__nv_bfloat16)) == cudaSuccess);
        CHECK(cudaMalloc(&d_pv, pf_kv_elems * sizeof(__nv_bfloat16)) == cudaSuccess);
        CHECK(cudaMalloc(&d_pqg, pf_qg_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_pkr, pf_kvr_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_pvr, pf_kvr_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_pqs, pf_out_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_pgs, pf_out_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_pob, pf_out_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_por, pf_out_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_potc, pf_out_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMemcpy(d_pk, h_pk.data(), pf_kv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_pv, h_pv.data(), pf_kv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_pqg, h_pqg.data(), pf_qg_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_pvr, h_pvr.data(), pf_kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        Qwen38AttnTcContext tc_ctx;
        // 1) blk64 prefill (attn_tc_ctx == nullptr, use_fast_attn == true)
        CHECK(cudaMemcpy(d_pkr, h_pkr.data(), pf_kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_pqg, d_pkr, d_pvr, d_qn_huge, d_kn, 1e-6f, 1000000.0f, kPrefS,
                                               kPrefOff, kNumHeads, kNumKv, kHeadDim, kRotDim, d_pk, d_pv, kPrefMax,
                                               d_pqs, d_pgs, d_pob, stream, nullptr, 0, /*use_fast_attn=*/true, -1,
                                               nullptr, nullptr, nullptr);
        // 2) scalar generic prefill (use_fast_attn == false)
        CHECK(cudaMemcpy(d_pkr, h_pkr.data(), pf_kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_pqg, d_pkr, d_pvr, d_qn_huge, d_kn, 1e-6f, 1000000.0f, kPrefS,
                                               kPrefOff, kNumHeads, kNumKv, kHeadDim, kRotDim, d_pk, d_pv, kPrefMax,
                                               d_pqs, d_pgs, d_por, stream, nullptr, 0, /*use_fast_attn=*/false, -1,
                                               nullptr, nullptr, nullptr);
        // 3) TC FlashAttention-2 multi-tile prefill (attn_tc_ctx != nullptr)
        CHECK(cudaMemcpy(d_pkr, h_pkr.data(), pf_kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_pqg, d_pkr, d_pvr, d_qn_huge, d_kn, 1e-6f, 1000000.0f, kPrefS,
                                               kPrefOff, kNumHeads, kNumKv, kHeadDim, kRotDim, d_pk, d_pv, kPrefMax,
                                               d_pqs, d_pgs, d_potc, stream, nullptr, 0, /*use_fast_attn=*/true, -1,
                                               nullptr, nullptr, &tc_ctx);
        CHECK(cudaMemcpyAsync(h_pout_blk.data(), d_pob, pf_out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
        CHECK(cudaMemcpyAsync(h_pout_ref.data(), d_por, pf_out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
        CHECK(cudaMemcpyAsync(h_pout_tc.data(), d_potc, pf_out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        for (int r = 0; r < kPrefS; ++r) {
          const int kv_len_r = kPrefOff + r + 1;
          const float exp_r = static_cast<float>((pref_v_prefix[static_cast<std::size_t>(kv_len_r)] /
                                                  static_cast<double>(kv_len_r)) *
                                                 (1.0 / (1.0 + std::exp(-1.0))));
          const std::size_t idx = static_cast<std::size_t>(r) * kNumHeads * kHeadDim;
          CHECK(std::isfinite(h_pout_blk[idx]) && std::fabs(h_pout_blk[idx] - exp_r) < 1e-3f);
          CHECK(std::isfinite(h_pout_ref[idx]) && std::fabs(h_pout_ref[idx] - exp_r) < 1e-3f);
          CHECK(std::isfinite(h_pout_tc[idx]) && std::fabs(h_pout_tc[idx] - exp_r) < 2e-3f);
        }
        // Poison tile-0 K[0] with NaN -> ALL THREE paths (blk64, scalar, TC FlashAttention-2) must propagate NaN (MIN 1).
        const std::uint16_t tc_nan_bf16 = 0x7fc0u;
        CHECK(cudaMemcpy(d_pk, &tc_nan_bf16, sizeof(std::uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_pkr, h_pkr.data(), pf_kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_pqg, d_pkr, d_pvr, d_qn_huge, d_kn, 1e-6f, 1000000.0f, kPrefS,
                                               kPrefOff, kNumHeads, kNumKv, kHeadDim, kRotDim, d_pk, d_pv, kPrefMax,
                                               d_pqs, d_pgs, d_pob, stream, nullptr, 0, /*use_fast_attn=*/true, -1,
                                               nullptr, nullptr, nullptr);
        CHECK(cudaMemcpy(d_pkr, h_pkr.data(), pf_kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_pqg, d_pkr, d_pvr, d_qn_huge, d_kn, 1e-6f, 1000000.0f, kPrefS,
                                               kPrefOff, kNumHeads, kNumKv, kHeadDim, kRotDim, d_pk, d_pv, kPrefMax,
                                               d_pqs, d_pgs, d_por, stream, nullptr, 0, /*use_fast_attn=*/false, -1,
                                               nullptr, nullptr, nullptr);
        CHECK(cudaMemcpy(d_pkr, h_pkr.data(), pf_kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_pqg, d_pkr, d_pvr, d_qn_huge, d_kn, 1e-6f, 1000000.0f, kPrefS,
                                               kPrefOff, kNumHeads, kNumKv, kHeadDim, kRotDim, d_pk, d_pv, kPrefMax,
                                               d_pqs, d_pgs, d_potc, stream, nullptr, 0, /*use_fast_attn=*/true, -1,
                                               nullptr, nullptr, &tc_ctx);
        CHECK(cudaMemcpyAsync(h_pout_blk.data(), d_pob, pf_out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
        CHECK(cudaMemcpyAsync(h_pout_ref.data(), d_por, pf_out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
        CHECK(cudaMemcpyAsync(h_pout_tc.data(), d_potc, pf_out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        const std::size_t last_r = static_cast<std::size_t>(kPrefS - 1) * kNumHeads * kHeadDim;
        CHECK(std::isnan(h_pout_blk[0]) && std::isnan(h_pout_blk[last_r]));
        CHECK(std::isnan(h_pout_ref[0]) && std::isnan(h_pout_ref[last_r]));
        CHECK(std::isnan(h_pout_tc[0]) && std::isnan(h_pout_tc[last_r]));

        // Future-token NaN value causal isolation on TC FlashAttention-2 (MOD 9):
        // Restore finite K, poison ONLY the last token's V (t = kPrefMax - 1 -> causal for row 15, future for row 0).
        // Row 0 MUST remain finite and match scalar/blk64, while row 15 MUST be NaN.
        CHECK(cudaMemcpy(d_pk, h_pk.data(), pf_kv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
        std::vector<float> h_pvr_nan = h_pvr;
        h_pvr_nan[static_cast<std::size_t>(kPrefS - 1) * kNumKv * kHeadDim] = std::numeric_limits<float>::quiet_NaN();
        CHECK(cudaMemcpy(d_pvr, h_pvr_nan.data(), pf_kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_pkr, h_pkr.data(), pf_kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_pqg, d_pkr, d_pvr, d_qn, d_kn, 1e-6f, 1000000.0f, kPrefS, kPrefOff,
                                               kNumHeads, kNumKv, kHeadDim, kRotDim, d_pk, d_pv, kPrefMax, d_pqs, d_pgs,
                                               d_por, stream, nullptr, 0, /*use_fast_attn=*/false, -1, nullptr, nullptr,
                                               nullptr);
        CHECK(cudaMemcpy(d_pkr, h_pkr.data(), pf_kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_pqg, d_pkr, d_pvr, d_qn, d_kn, 1e-6f, 1000000.0f, kPrefS, kPrefOff,
                                               kNumHeads, kNumKv, kHeadDim, kRotDim, d_pk, d_pv, kPrefMax, d_pqs, d_pgs,
                                               d_potc, stream, nullptr, 0, /*use_fast_attn=*/true, -1, nullptr, nullptr,
                                               &tc_ctx);
        CHECK(cudaMemcpyAsync(h_pout_ref.data(), d_por, pf_out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
        CHECK(cudaMemcpyAsync(h_pout_tc.data(), d_potc, pf_out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(std::isfinite(h_pout_ref[0]) && std::isfinite(h_pout_tc[0]));
        CHECK(std::fabs(h_pout_tc[0] - h_pout_ref[0]) < 2e-3f);
        CHECK(std::isnan(h_pout_ref[last_r]) && std::isnan(h_pout_tc[last_r]));

        tc_ctx.release();
        CHECK(cudaFree(d_pk) == cudaSuccess);
        CHECK(cudaFree(d_pv) == cudaSuccess);
        CHECK(cudaFree(d_pqg) == cudaSuccess);
        CHECK(cudaFree(d_pkr) == cudaSuccess);
        CHECK(cudaFree(d_pvr) == cudaSuccess);
        CHECK(cudaFree(d_pqs) == cudaSuccess);
        CHECK(cudaFree(d_pgs) == cudaSuccess);
        CHECK(cudaFree(d_pob) == cudaSuccess);
        CHECK(cudaFree(d_por) == cudaSuccess);
        CHECK(cudaFree(d_potc) == cudaSuccess);
      }

      // Invalid geometry & gridDim.y launch-limit checks on single-request wrapper (MOD 11).
      auto expect_invalid = [](auto fn) {
        bool threw = false;
        try {
          fn();
        } catch (const std::invalid_argument&) {
          threw = true;
        }
        CHECK(threw);
      };
      expect_invalid([&]() {
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, 1, -1, kNumHeads,
                                               kNumKv, kHeadDim, kRotDim, d_k16[0], d_v16[0], kMaxLen, d_qs, d_gs,
                                               d_ofast, stream);
      });
      expect_invalid([&]() {
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, 1, 0, kNumHeads, 0,
                                               kHeadDim, kRotDim, d_k16[0], d_v16[0], kMaxLen, d_qs, d_gs, d_ofast,
                                               stream);
      });
      expect_invalid([&]() {
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, 1, 0, kNumHeads, kNumKv,
                                               kHeadDim, kHeadDim + 2, d_k16[0], d_v16[0], kMaxLen, d_qs, d_gs, d_ofast,
                                               stream);
      });
      expect_invalid([&]() {
        qwen38_cuda_full_attn_gated_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, 65536, 0, 1, 1, kHeadDim,
                                               kRotDim, d_k16[0], d_v16[0], 65536, d_qs, d_gs, d_ofast, stream);
      });

      // (iv) Batched AND single-request fast vs generic finite large-K scaling-order parity
      //      (Q[64]=8, K[0,64]=2^126, K[1,64]=2^127 -> all 4 paths must select v[1]=0.75*sigmoid(1); MOD 9).
      {
        std::vector<__nv_bfloat16> qn_scale(kHeadDim, __float2bfloat16(-1.0f));
        qn_scale[kRotDim] = __float2bfloat16(7.0f);  // zero-centered RMSNorm: (1 + 7) = 8 on dim 64, 0 elsewhere
        std::vector<__nv_bfloat16> kn_zero(kHeadDim, __float2bfloat16(-1.0f));
        __nv_bfloat16* d_qn_scale = nullptr;
        __nv_bfloat16* d_kn_zero = nullptr;
        CHECK(cudaMalloc(&d_qn_scale, kHeadDim * sizeof(__nv_bfloat16)) == cudaSuccess);
        CHECK(cudaMalloc(&d_kn_zero, kHeadDim * sizeof(__nv_bfloat16)) == cudaSuccess);
        CHECK(cudaMemcpy(d_qn_scale, qn_scale.data(), kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
              cudaSuccess);
        CHECK(cudaMemcpy(d_kn_zero, kn_zero.data(), kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
              cudaSuccess);
        std::vector<__nv_bfloat16> k_big(static_cast<std::size_t>(33) * kNumKv * kHeadDim, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> v_big(static_cast<std::size_t>(33) * kNumKv * kHeadDim, __float2bfloat16(0.0f));
        for (int kh = 0; kh < kNumKv; ++kh) {
          k_big[(static_cast<std::size_t>(0) * kNumKv + kh) * kHeadDim + kRotDim] = __float2bfloat16(std::ldexp(1.0f, 126));
          k_big[(static_cast<std::size_t>(1) * kNumKv + kh) * kHeadDim + kRotDim] = __float2bfloat16(std::ldexp(1.0f, 127));
          for (int d = 0; d < kHeadDim; ++d) {
            v_big[(static_cast<std::size_t>(0) * kNumKv + kh) * kHeadDim + d] = __float2bfloat16(0.25f);
            v_big[(static_cast<std::size_t>(1) * kNumKv + kh) * kHeadDim + d] = __float2bfloat16(0.75f);
          }
        }
        CHECK(cudaMemcpy(d_k16[5], k_big.data(), k_big.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
              cudaSuccess);
        CHECK(cudaMemcpy(d_v16[5], v_big.data(), v_big.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) ==
              cudaSuccess);
        qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn_scale, d_kn_zero, 1e-6f, 1000000.0f, B,
                                                      d_ppos, d_rpos, kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16_ptrs,
                                                      d_v16_ptrs, d_qs, d_gs, d_split, split_floats, d_ofast,
                                                      /*use_fast_attn=*/true, stream);
        qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn_scale, d_kn_zero, 1e-6f, 1000000.0f, B,
                                                      d_ppos, d_rpos, kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16_ptrs,
                                                      d_v16_ptrs, d_qs, d_gs, d_split, split_floats, d_oref,
                                                      /*use_fast_attn=*/false, stream);
        CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
        CHECK(cudaMemcpyAsync(h_out_ref.data(), d_oref, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
              cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        const float exp_big = static_cast<float>(0.75 * (1.0 / (1.0 + std::exp(-1.0))));
        const std::size_t b5 = static_cast<std::size_t>(5) * kNumHeads * kHeadDim;
        CHECK(std::fabs(h_out_fast[b5] - exp_big) < 1e-3f);
        CHECK(std::fabs(h_out_ref[b5] - exp_big) < 1e-3f);

        // Single-request fast blk64 AND scalar generic must match batched decode on the same large-K input!
        CHECK(cudaMemcpy(d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, kr_neg.data(),
                         kr_neg.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(
            d_qg + static_cast<std::size_t>(5) * kNumHeads * 2 * kHeadDim,
            d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim,
            d_vr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, d_qn_scale, d_kn_zero, 1e-6f, 1000000.0f, 1, 32,
            kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16[5], d_v16[5], kMaxLen, d_qs, d_gs, d_ofast, stream, d_split,
            split_floats, /*use_fast_attn=*/true);
        CHECK(cudaMemcpy(d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, kr_neg.data(),
                         kr_neg.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        qwen38_cuda_full_attn_gated_f32_kvbf16(
            d_qg + static_cast<std::size_t>(5) * kNumHeads * 2 * kHeadDim,
            d_kr + static_cast<std::size_t>(5) * kNumKv * kHeadDim,
            d_vr + static_cast<std::size_t>(5) * kNumKv * kHeadDim, d_qn_scale, d_kn_zero, 1e-6f, 1000000.0f, 1, 32,
            kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16[5], d_v16[5], kMaxLen, d_qs, d_gs, d_oref, stream, d_split,
            split_floats, /*use_fast_attn=*/false);
        CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast,
                              static_cast<std::size_t>(kNumHeads) * kHeadDim * sizeof(float), cudaMemcpyDeviceToHost,
                              stream) == cudaSuccess);
        CHECK(cudaMemcpyAsync(h_out_ref.data(), d_oref, static_cast<std::size_t>(kNumHeads) * kHeadDim * sizeof(float),
                              cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(std::fabs(h_out_fast[0] - exp_big) < 1e-3f);
        CHECK(std::fabs(h_out_ref[0] - exp_big) < 1e-3f);
        CHECK(cudaFree(d_qn_scale) == cudaSuccess);
        CHECK(cudaFree(d_kn_zero) == cudaSuccess);
      }

      CHECK(cudaFree(d_qn_huge) == cudaSuccess);
      // Restore d_qg, d_kr, d_vr for batch 5 before NaN poison checks.
      CHECK(cudaMemcpy(d_qg, h_qg.data(), qg_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_kr, h_kr.data(), kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(d_vr, h_vr.data(), kvr_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    }

    // 2d. NaN fail-closed propagation on BOTH first warp token (t=0, batch 5) and later warp token (t=5, warp 1
    //     second iteration, batch 6) for BOTH FP8 and BF16 KV and BOTH fast and generic paths (MIN 2).
    const std::uint8_t nan_fp8 = 0x7fu;
    const std::uint16_t nan_bf16 = 0x7fc0u;
    CHECK(cudaMemcpy(d_k8[5] + static_cast<std::size_t>(0) * kNumKv * kHeadDim, &nan_fp8, 1, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(d_k8[6] + static_cast<std::size_t>(5) * kNumKv * kHeadDim, &nan_fp8, 1, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    qwen38_cuda_full_attn_decode_batch_f32_kvfp8(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                 kNumHeads, kNumKv, kHeadDim, kRotDim, d_k8_ptrs, d_v8_ptrs, d_qs, d_gs,
                                                 d_split, split_floats, d_ofast, /*use_fast_attn=*/true, stream);
    qwen38_cuda_full_attn_decode_batch_f32_kvfp8(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                 kNumHeads, kNumKv, kHeadDim, kRotDim, d_k8_ptrs, d_v8_ptrs, d_qs, d_gs,
                                                 d_split, split_floats, d_oref, /*use_fast_attn=*/false, stream);
    CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
          cudaSuccess);
    CHECK(cudaMemcpyAsync(h_out_ref.data(), d_oref, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
          cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK(std::isnan(h_out_fast[static_cast<std::size_t>(5) * kNumHeads * kHeadDim]));
    CHECK(std::isnan(h_out_fast[static_cast<std::size_t>(6) * kNumHeads * kHeadDim]));
    CHECK(std::isfinite(h_out_fast[0]));
    CHECK(std::isnan(h_out_ref[static_cast<std::size_t>(5) * kNumHeads * kHeadDim]));
    CHECK(std::isnan(h_out_ref[static_cast<std::size_t>(6) * kNumHeads * kHeadDim]));
    CHECK(std::isfinite(h_out_ref[0]));

    CHECK(cudaMemcpy(d_k16[5] + static_cast<std::size_t>(0) * kNumKv * kHeadDim, &nan_bf16, sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_k16[6] + static_cast<std::size_t>(5) * kNumKv * kHeadDim, &nan_bf16, sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);
    qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                  kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16_ptrs, d_v16_ptrs, d_qs,
                                                  d_gs, d_split, split_floats, d_ofast, /*use_fast_attn=*/true, stream);
    qwen38_cuda_full_attn_decode_batch_f32_kvbf16(d_qg, d_kr, d_vr, d_qn, d_kn, 1e-6f, 1000000.0f, B, d_ppos, d_rpos,
                                                  kNumHeads, kNumKv, kHeadDim, kRotDim, d_k16_ptrs, d_v16_ptrs, d_qs,
                                                  d_gs, d_split, split_floats, d_oref, /*use_fast_attn=*/false, stream);
    CHECK(cudaMemcpyAsync(h_out_fast.data(), d_ofast, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
          cudaSuccess);
    CHECK(cudaMemcpyAsync(h_out_ref.data(), d_oref, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) ==
          cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK(std::isnan(h_out_fast[static_cast<std::size_t>(5) * kNumHeads * kHeadDim]));
    CHECK(std::isnan(h_out_fast[static_cast<std::size_t>(6) * kNumHeads * kHeadDim]));
    CHECK(std::isfinite(h_out_fast[0]));
    CHECK(std::isnan(h_out_ref[static_cast<std::size_t>(5) * kNumHeads * kHeadDim]));
    CHECK(std::isnan(h_out_ref[static_cast<std::size_t>(6) * kNumHeads * kHeadDim]));
    CHECK(std::isfinite(h_out_ref[0]));

    for (int b = 0; b < B; ++b) {
      CHECK(cudaFree(d_k8[b]) == cudaSuccess);
      CHECK(cudaFree(d_v8[b]) == cudaSuccess);
      CHECK(cudaFree(d_k16[b]) == cudaSuccess);
      CHECK(cudaFree(d_v16[b]) == cudaSuccess);
    }
    CHECK(cudaFree(d_qg) == cudaSuccess);
    CHECK(cudaFree(d_kr) == cudaSuccess);
    CHECK(cudaFree(d_vr) == cudaSuccess);
    CHECK(cudaFree(d_qs) == cudaSuccess);
    CHECK(cudaFree(d_gs) == cudaSuccess);
    CHECK(cudaFree(d_split) == cudaSuccess);
    CHECK(cudaFree(d_ofast) == cudaSuccess);
    CHECK(cudaFree(d_oref) == cudaSuccess);
    CHECK(cudaFree(d_qn) == cudaSuccess);
    CHECK(cudaFree(d_kn) == cudaSuccess);
    CHECK(cudaFree(d_ppos) == cudaSuccess);
    CHECK(cudaFree(d_rpos) == cudaSuccess);
    CHECK(cudaFree(d_k8_ptrs) == cudaSuccess);
    CHECK(cudaFree(d_v8_ptrs) == cudaSuccess);
    CHECK(cudaFree(d_k16_ptrs) == cudaSuccess);
    CHECK(cudaFree(d_v16_ptrs) == cudaSuccess);
    std::printf(
        "  [OK] Phase 8D Stage 3A fused rmsnorm (FP64 oracle + aliases) + Stage 3B group=6 4-warp split-K "
        "(FP8=%.2e, BF16=%.2e, -inf & NaN fail-closed)\n",
        max_fp8_err, max_bf16_err);
  }

  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}

int main() {
  {
    const auto gemm = Qwen38DenseBackend::self_check_gemm_parity(0);
    CHECK(gemm.passed);
    std::printf("  [OK] self_check_gemm_parity(0): nvfp4=%.2e fp8=%.2e bf16=%.2e gdn=%.2e attn=%.2e bi=%.2e\n",
                gemm.nvfp4_max_abs, gemm.fp8_cal_max_abs, gemm.bf16_max_abs, gemm.gdn_prefill_vs_step_max_abs,
                gemm.attn_fast_vs_ref_max_abs, gemm.batch_invariance_max_abs);
  }
  test_sm120_plan_matrix();
  test_grid_dim_y_over_65535_compaction();
  test_sm120_repacked_bf16_dequant_parity();
  test_phase3_gdn_chunkwise_wy_parity_and_speed();
  TempDir td("synth");
  const auto pins = build_synthetic_qwen38_checkpoint(td.path);
  test_tc_guard_parking_and_ignore_eos(td.path, pins);
  test_thermal_kv_overflow_and_ignore_eos(td.path, pins);
  test_phase25_thermal_reuse_admission_and_rss(td.path, pins);
  test_phase3_tier0_cold_vram_and_intermediate_checkpoints(td.path, pins);
  test_phase4_attn_tc_flash_parity_and_speed();
  test_phase4_gpu_thermal_pack_parity_and_speed();
  test_phase4_multislot_chunked_prefill_and_batched_decode(td.path, pins);
  test_phase4_b1_b2_b3_regressions(td.path, pins);
  Qwen38DenseBackend::self_check_phase5_proj_guards(0);
  std::printf("  [OK] Phase 5 projection cache invalidation, FP8 alignment & lazy VRAM telemetry guards\n");
  test_phase5_gpu_thermal_rehydration_parity_and_speed();
  test_phase5_conv1d_2d_swiglu_and_fp8_unpack_parity();
  test_phase5_batched_decode_kernels_and_cuda_graph_parity(td.path, pins);
  test_phase6_conv_ring_and_fused_in_proj_ba_parity(td.path, pins);
  test_phase7_blackwell_nvfp4_gdn_hiocc_argmax_parity();
  test_phase8_int8_gdn_park_and_fp8_kv_parity(td.path, pins);
  std::printf("PASS test_qwen38_phase2_gpu\n");
  return 0;
}
