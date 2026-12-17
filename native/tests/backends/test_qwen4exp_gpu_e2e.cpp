// End-to-end GPU backend parity test for Qwen3.8-Flash-Next (qwen4exp, #849, #1081):
//   1. Builds a 2-shard synthetic Qwen4Exp GGUF (L0 GDN+PLE, L1 FullAttn+QSA, MoE+shared expert).
//   2. Verifies Qwen4ExpGpuBackend in AllResident (FP32 & BF16 KV) and TieredExpertCache (LRU miss/eviction)
//      modes matches forward_gguf_token_logits_cpu across multi-token prompts (including QSA sparsity).
//   3. Verifies batched chunked prefill (P=16 vs P=1, grouped GGUF/Elastic MoE, TensorCore prefill,
//      prefix reuse, namespace isolation, teacher-forced capture, and make_generator() dispatch).
//   4. Verifies heterogeneous multi-stage PP (minimax-headroom DP with mixed VRAM caps) and per-hop
//      byte-exact startup P2P probing, --no-p2p kill-switch, and selective fail-closed IOMMU fallback.
//   5. When INGINE_QWEN4EXP_GGUF_DIR is set, loads a real 48-layer GGUF or Atlas Elastic checkpoint
//      and runs prefill + decode (supporting up to 262K context across 4 mixed-VRAM V100s).
// Skips cleanly with exit code 77 when no CUDA device is visible.
#include "backends/qwen4exp/qwen4exp_config.h"
#include "backends/qwen4exp/qwen4exp_cpu_ops.h"
#include "backends/qwen4exp/qwen4exp_cuda_ops.h"
#include "backends/qwen4exp/qwen4exp_gguf.h"
#include "backends/qwen4exp/qwen4exp_gpu.h"
#include "ingine/generator.h"
#include "ingine/model_backend.h"
#include "ingine/thermal_kv_multi.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {

using namespace ingine::backends::qwen4exp;
using ingine::model::Prompt;
using ingine::model::Reuse;
using ingine::model::RuntimeOptions;
using ingine::model::Sampling;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const char* tag) {
    path = std::filesystem::temp_directory_path() /
           (std::string("ingine_test_q4exp_gpu_") + tag + "_" + std::to_string(::getpid()));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

struct ScopedEnv {
  std::string key;
  bool had_prev = false;
  std::string prev;
  ScopedEnv(std::string k, const char* val) : key(std::move(k)) {
    if (const char* old = std::getenv(key.c_str())) {
      had_prev = true;
      prev = old;
    }
    if (val) {
      ::setenv(key.c_str(), val, 1);
    } else {
      ::unsetenv(key.c_str());
    }
  }
  ~ScopedEnv() {
    if (had_prev) {
      ::setenv(key.c_str(), prev.c_str(), 1);
    } else {
      ::unsetenv(key.c_str());
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct GgufWriter {
  std::vector<std::uint8_t> buf;
  template <typename T>
  void put(T v) {
    const std::size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
  }
  void put_bytes(const void* p, std::size_t n) {
    const std::size_t off = buf.size();
    buf.resize(off + n);
    if (n > 0) std::memcpy(buf.data() + off, p, n);
  }
  void put_str(std::string_view s) {
    put<std::uint64_t>(s.size());
    put_bytes(s.data(), s.size());
  }
  void kv_str(std::string_view k, std::string_view v) { put_str(k); put<std::uint32_t>(8); put_str(v); }
  void kv_u32(std::string_view k, std::uint32_t v) { put_str(k); put<std::uint32_t>(4); put<std::uint32_t>(v); }
  void kv_f32(std::string_view k, float v) { put_str(k); put<std::uint32_t>(6); put<float>(v); }
  void kv_u32_arr(std::string_view k, const std::vector<std::uint32_t>& a) {
    put_str(k); put<std::uint32_t>(9); put<std::uint32_t>(4); put<std::uint64_t>(a.size());
    for (auto x : a) put<std::uint32_t>(x);
  }
  void kv_u64_arr(std::string_view k, const std::vector<std::uint64_t>& a) {
    put_str(k); put<std::uint32_t>(9); put<std::uint32_t>(10); put<std::uint64_t>(a.size());
    for (auto x : a) put<std::uint64_t>(x);
  }
  void align32() { while ((buf.size() % 32) != 0) buf.push_back(0); }
};

void write_random_synthetic_qwen4exp_shards(const std::filesystem::path& dir, int n_layers = 2,
                                            int loop_start_layer = 0, int loop_end_layer = 0, int loop_passes = 1,
                                            int ple_layer = 0, int ssm_head_dim = 8) {
  CHECK(n_layers >= 2 && (n_layers % 2) == 0);
  const std::uint64_t ssm_hd = static_cast<std::uint64_t>(ssm_head_dim);
  const std::uint64_t ssm_v_dim = 4ull * ssm_hd;
  const std::uint64_t ssm_conv_dim = 8ull * ssm_hd;
  std::mt19937 rng(20261126u);
  struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type_id;
    std::vector<std::uint8_t> payload;
  };
  auto make_rand_f32 = [&](std::string name, std::vector<std::uint64_t> dims, float scale, float mean = 0.0f) {
    std::uint64_t n = 1;
    for (auto d : dims) n *= d;
    std::normal_distribution<float> dist(mean, scale);
    std::vector<std::uint8_t> raw(n * 4);
    for (std::uint64_t i = 0; i < n; ++i) {
      const float v = dist(rng);
      std::memcpy(raw.data() + i * 4, &v, 4);
    }
    return TensorSpec{std::move(name), std::move(dims), 0u, std::move(raw)};
  };

  std::vector<TensorSpec> s1, s2;
  s1.push_back(make_rand_f32("token_embd.weight", {32, 24}, 0.25f));
  s1.push_back(make_rand_f32("output.weight", {32, 24}, 0.20f));
  s1.push_back(make_rand_f32("output_hc_norm.weight", {64}, 0.05f, 1.0f));
  s1.push_back(make_rand_f32("output_hc_down.weight", {64, 8}, 0.15f));
  s1.push_back(make_rand_f32("output_hc_up.weight", {8, 64}, 0.15f));
  s1.push_back(make_rand_f32("per_layer_token_embd.weight", {4, 240}, 0.20f));

  auto add_layer = [&](std::vector<TensorSpec>& dst, int il, bool linear, bool ple) {
    const std::string p = "blk." + std::to_string(il) + ".";
    dst.push_back(make_rand_f32(p + "hc_attn_norm.weight", {64}, 0.05f, 1.0f));
    dst.push_back(make_rand_f32(p + "hc_attn_down.weight", {64, 8}, 0.15f));
    dst.push_back(make_rand_f32(p + "hc_attn_up.weight", {8, 64}, 0.15f));
    dst.push_back(make_rand_f32(p + "hc_attn_inject.weight", {64, 2}, 0.15f));
    dst.push_back(make_rand_f32(p + "hc_ffn_norm.weight", {64}, 0.05f, 1.0f));
    dst.push_back(make_rand_f32(p + "hc_ffn_down.weight", {64, 8}, 0.15f));
    dst.push_back(make_rand_f32(p + "hc_ffn_up.weight", {8, 64}, 0.15f));
    dst.push_back(make_rand_f32(p + "hc_ffn_inject.weight", {64, 2}, 0.15f));
    if (linear) {
      dst.push_back(make_rand_f32(p + "attn_qkv.weight", {32, ssm_conv_dim}, 0.15f));
      dst.push_back(make_rand_f32(p + "attn_gate.weight", {32, ssm_v_dim}, 0.15f));
      dst.push_back(make_rand_f32(p + "ssm_conv1d.weight", {4, ssm_conv_dim}, 0.2f));
      dst.push_back(make_rand_f32(p + "ssm_dt.bias", {4}, 0.1f));
      dst.push_back(make_rand_f32(p + "ssm_a", {4}, 0.05f, -0.5f));
      dst.push_back(make_rand_f32(p + "ssm_beta.weight", {32, 4}, 0.15f));
      dst.push_back(make_rand_f32(p + "ssm_alpha.weight", {32, 4}, 0.15f));
      dst.push_back(make_rand_f32(p + "ssm_norm.weight", {ssm_hd}, 0.05f, 1.0f));
      dst.push_back(make_rand_f32(p + "ssm_out.weight", {ssm_v_dim, 32}, 0.15f));
    } else {
      dst.push_back(make_rand_f32(p + "attn_q.weight", {32, 128}, 0.15f));
      dst.push_back(make_rand_f32(p + "attn_k.weight", {32, 32}, 0.15f));
      dst.push_back(make_rand_f32(p + "attn_v.weight", {32, 32}, 0.15f));
      dst.push_back(make_rand_f32(p + "attn_output.weight", {64, 32}, 0.15f));
      dst.push_back(make_rand_f32(p + "attn_q_norm.weight", {16}, 0.05f, 1.0f));
      dst.push_back(make_rand_f32(p + "attn_k_norm.weight", {16}, 0.05f, 1.0f));
      dst.push_back(make_rand_f32(p + "indexer.q_proj.weight", {32, 32}, 0.15f));
      dst.push_back(make_rand_f32(p + "indexer.k_proj.weight", {32, 16}, 0.15f));
      dst.push_back(make_rand_f32(p + "indexer.q_norm.weight", {16}, 0.05f, 1.0f));
      dst.push_back(make_rand_f32(p + "indexer.k_norm.weight", {16}, 0.05f, 1.0f));
    }
    if (ple) {
      dst.push_back(make_rand_f32(p + "ple_key.weight", {32, 64}, 0.15f));
      dst.push_back(make_rand_f32(p + "ple_value.weight", {32, 32}, 0.15f));
      dst.push_back(make_rand_f32(p + "ple_norm_key.weight", {64}, 0.05f, 1.0f));
      dst.push_back(make_rand_f32(p + "ple_norm_query.weight", {64}, 0.05f, 1.0f));
      dst.push_back(make_rand_f32(p + "ple_norm_conv.weight", {64}, 0.05f, 1.0f));
      dst.push_back(make_rand_f32(p + "ple_conv1d.weight", {4, 64}, 0.2f));
    }
    dst.push_back(make_rand_f32(p + "ffn_gate_inp.weight", {32, 6}, 0.3f));
    dst.push_back(make_rand_f32(p + "ffn_gate_exps.weight", {32, 32, 6}, 0.15f));
    dst.push_back(make_rand_f32(p + "ffn_up_exps.weight", {32, 32, 6}, 0.15f));
    dst.push_back(make_rand_f32(p + "ffn_down_exps.weight", {32, 32, 6}, 0.15f));
    dst.push_back(make_rand_f32(p + "ffn_gate_inp_shexp.weight", {32}, 0.2f));
    dst.push_back(make_rand_f32(p + "ffn_gate_shexp.weight", {32, 32}, 0.15f));
    dst.push_back(make_rand_f32(p + "ffn_up_shexp.weight", {32, 32}, 0.15f));
    dst.push_back(make_rand_f32(p + "ffn_down_shexp.weight", {32, 32}, 0.15f));
  };
  std::vector<std::uint32_t> comp_ratios;
  for (int il = 0; il < n_layers; ++il) {
    const bool is_lin = ((il + 1) % 2) != 0;
    add_layer(il < n_layers / 2 ? s1 : s2, il, is_lin, il == ple_layer);
    comp_ratios.push_back(is_lin ? 0u : 4u);
  }

  auto emit_shard = [&](const std::filesystem::path& out_path, const std::vector<TensorSpec>& ts, bool with_kv) {
    GgufWriter w;
    w.put_bytes("GGUF", 4);
    w.put<std::uint32_t>(3);
    w.put<std::uint64_t>(ts.size());
    const bool has_loop_kv = (loop_start_layer > 0 || loop_end_layer > 0 || loop_passes != 1);
    w.put<std::uint64_t>(with_kv ? (has_loop_kv ? 41 : 38) : 1);
    if (with_kv) {
      w.kv_str("general.architecture", "qwen4exp");
      w.kv_str("general.name", "Qwen3.8-Flash-Next-GpuTest");
      w.kv_u32("qwen4exp.block_count", static_cast<std::uint32_t>(n_layers));
      w.kv_u32("qwen4exp.embedding_length", 32);
      w.kv_u32("qwen4exp.context_length", 128);
      w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
      w.kv_u32("qwen4exp.hyper_connection.count", 2);
      w.kv_u32("qwen4exp.hyper_connection.low_rank", 8);
      w.kv_u32("qwen4exp.full_attention_interval", 2);
      w.kv_u32("qwen4exp.attention.head_count", 4);
      w.kv_u32("qwen4exp.attention.head_count_kv", 2);
      w.kv_u32("qwen4exp.attention.key_length", 16);
      w.kv_u32("qwen4exp.attention.value_length", 16);
      w.kv_u32("qwen4exp.rope.dimension_count", 8);
      w.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
      w.kv_u32_arr("qwen4exp.rope.dimension_sections", {2, 2, 0, 0});
      w.kv_u32("qwen4exp.attention.indexer.head_count", 2);
      w.kv_u32("qwen4exp.attention.indexer.key_length", 16);
      w.kv_u32("qwen4exp.attention.indexer.top_k", 8);
      w.kv_u32_arr("qwen4exp.attention.compress_ratios", comp_ratios);
      w.kv_u32("qwen4exp.ssm.conv_kernel", 4);
      w.kv_u32("qwen4exp.ssm.state_size", static_cast<std::uint32_t>(ssm_hd));
      w.kv_u32("qwen4exp.ssm.group_count", 2);
      w.kv_u32("qwen4exp.ssm.time_step_rank", 4);
      w.kv_u32("qwen4exp.ssm.inner_size", static_cast<std::uint32_t>(ssm_v_dim));
      w.kv_u32("qwen4exp.expert_count", 6);
      w.kv_u32("qwen4exp.expert_used_count", 2);
      w.kv_u32("qwen4exp.expert_feed_forward_length", 32);
      w.kv_u32("qwen4exp.expert_shared_feed_forward_length", 32);
      if (has_loop_kv) {
        w.kv_u32("qwen4exp.loop_start_layer", static_cast<std::uint32_t>(loop_start_layer));
        w.kv_u32("qwen4exp.loop_end_layer", static_cast<std::uint32_t>(loop_end_layer));
        w.kv_u32("qwen4exp.loop_passes", static_cast<std::uint32_t>(loop_passes));
      }
      w.kv_u32_arr("qwen4exp.ple.layers", {static_cast<std::uint32_t>(ple_layer)});
      w.kv_u32("qwen4exp.ple.ngram_size", 3);
      w.kv_u32("qwen4exp.ple.heads_per_ngram", 4);
      w.kv_u32("qwen4exp.ple.conv_kernel", 4);
      w.kv_u32("qwen4exp.ple.eos_token_id", 0);
      w.kv_u32("qwen4exp.embedding_length_per_layer_input", 4);
      w.kv_u64_arr("qwen4exp.ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull});
      w.kv_u64_arr("qwen4exp.ple.head_offsets", {0, 20, 40, 60, 80, 100, 120, 140});
      w.kv_u64_arr("qwen4exp.ple.head_vocab_sizes", {19, 19, 19, 19, 19, 19, 19, 19});
    } else {
      w.kv_str("general.architecture", "qwen4exp");
    }
    std::uint64_t rel = 0;
    for (const auto& t : ts) {
      w.put_str(t.name);
      w.put<std::uint32_t>(static_cast<std::uint32_t>(t.dims.size()));
      for (auto d : t.dims) w.put<std::uint64_t>(d);
      w.put<std::uint32_t>(t.type_id);
      w.put<std::uint64_t>(rel);
      rel = ((rel + t.payload.size()) + 31ull) & ~31ull;
    }
    w.align32();
    const std::size_t base = w.buf.size();
    rel = 0;
    for (const auto& t : ts) {
      w.buf.resize(base + rel, 0);
      w.put_bytes(t.payload.data(), t.payload.size());
      rel = ((rel + t.payload.size()) + 31ull) & ~31ull;
    }
    std::ofstream f(out_path, std::ios::binary);
    CHECK(f.good());
    f.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
  };
  emit_shard(dir / "q4exp-00001-of-00002.gguf", s1, true);
  emit_shard(dir / "q4exp-00002-of-00002.gguf", s2, false);
}

float max_abs_checked(const std::vector<float>& a, const std::vector<float>& b, std::size_t expected_size) {
  CHECK(expected_size > 0);
  CHECK(a.size() == expected_size);
  CHECK(b.size() == expected_size);
  float m = 0.0f;
  for (std::size_t i = 0; i < expected_size; ++i) {
    CHECK(std::isfinite(a[i]));
    CHECK(std::isfinite(b[i]));
    const float d = std::fabs(a[i] - b[i]);
    CHECK(std::isfinite(d));
    if (d > m) m = d;
  }
  return m;
}

void test_synthetic_gpu_vs_cpu_and_tiered_cache() {
  TempDir td("synth_e2e");
  write_random_synthetic_qwen4exp_shards(td.path);

  const auto gguf = Qwen4ExpGgufSet::inspect_headers(td.path);
  const std::vector<std::int32_t> seq = {3, 7, 11, 2, 19, 5, 13, 17, 23, 1, 4, 8, 12, 15};

  // CPU oracle reference over 14 tokens (crosses QSA sparse threshold top_k+cr-1 = 11!)
  Qwen4ExpSessionCpu cpu_sess(gguf.config());
  std::vector<float> cpu_logits;
  for (std::size_t i = 0; i < seq.size(); ++i) {
    cpu_logits = forward_gguf_token_logits_cpu(gguf, cpu_sess, seq[i], /*compute_logits=*/i + 1 == seq.size());
  }

  const std::size_t expected_vocab = static_cast<std::size_t>(gguf.config().vocab_size);
  CHECK(expected_vocab > 0);

  // Mode A: AllResident GPU (FP32 KV exact parity vs FP32 CPU oracle)
  std::uint64_t fp32_kv_bytes = 0;
  {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = 64;
    opts.kv_bf16 = false;
    Qwen4ExpGpuBackend gpu(opts);
    CHECK(gpu.load_stats().all_experts_resident);
    CHECK(gpu.state_identity().kv_format == "gdn_f32_kv_f32_qsa_f32");
    fp32_kv_bytes = gpu.load_stats().kv_state_device_bytes;
    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    CHECK(gs != nullptr);
    std::vector<float> gpu_logits;
    for (std::size_t i = 0; i < seq.size(); ++i) {
      gpu_logits = gpu.forward_token_logits_gpu(*gs, seq[i], /*compute_logits=*/i + 1 == seq.size());
    }
    const float diff = max_abs_checked(cpu_logits, gpu_logits, expected_vocab);
    std::printf("  AllResident GPU (FP32 KV) vs CPU max_abs=%.6e\n", diff);
    CHECK(diff < 5e-4f);
  }

  // Mode A2: AllResident GPU (default BF16 KV + BF16 idx_k: halved KV bytes, BF16 parity vs FP32 CPU oracle)
  {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = 64;
    CHECK(opts.kv_bf16);
    Qwen4ExpGpuBackend gpu(opts);
    CHECK(gpu.load_stats().all_experts_resident);
    CHECK(gpu.state_identity().kv_format == "gdn_f32_kv_bf16_qsa_bf16");
    const std::uint64_t bf16_kv_bytes = gpu.load_stats().kv_state_device_bytes;
    const auto& cfg = gpu.config();
    const std::uint64_t expected_saved =
        static_cast<std::uint64_t>(cfg.num_full_layers) * static_cast<std::uint64_t>(opts.max_ctx) *
        (2ull * cfg.full_kv_out_dim() + cfg.indexer_key_length) * 2ull;
    CHECK(fp32_kv_bytes - bf16_kv_bytes == expected_saved);
    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    CHECK(gs != nullptr);
    std::vector<float> gpu_logits;
    for (std::size_t i = 0; i < seq.size(); ++i) {
      gpu_logits = gpu.forward_token_logits_gpu(*gs, seq[i], /*compute_logits=*/i + 1 == seq.size());
    }
    const float diff = max_abs_checked(cpu_logits, gpu_logits, expected_vocab);
    const auto cpu_top1 = std::distance(cpu_logits.begin(), std::max_element(cpu_logits.begin(), cpu_logits.end()));
    const auto gpu_top1 = std::distance(gpu_logits.begin(), std::max_element(gpu_logits.begin(), gpu_logits.end()));
    std::printf("  AllResident GPU (BF16 KV) vs CPU max_abs=%.6e saved=%lluB top1=%td/%td\n", diff,
                static_cast<unsigned long long>(expected_saved), gpu_top1, cpu_top1);
    CHECK(diff < 1e-2f);
    CHECK(gpu_top1 == cpu_top1);
  }

  // Mode B: TieredExpertCache GPU (force tiny 3-slot LRU cache -> exercises misses, hits, AND evictions!)
  {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = 64;
    opts.kv_bf16 = false;
    opts.expert_cache_bytes = 3 * (3 * 32 * 32 * 4);
    Qwen4ExpGpuBackend gpu(opts);
    CHECK(!gpu.load_stats().all_experts_resident);
    CHECK(gpu.load_stats().expert_cache_slots == 3);
    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    std::vector<float> gpu_logits;
    for (std::size_t i = 0; i < seq.size(); ++i) {
      gpu_logits = gpu.forward_token_logits_gpu(*gs, seq[i], /*compute_logits=*/i + 1 == seq.size());
    }
    const float diff = max_abs_checked(cpu_logits, gpu_logits, expected_vocab);
    const auto cs = gpu.expert_cache_stats();
    std::printf("  TieredExpertCache GPU vs CPU max_abs=%.6e (slots=%llu hits=%llu misses=%llu)\n", diff,
                static_cast<unsigned long long>(cs.slots_capacity), static_cast<unsigned long long>(cs.hits),
                static_cast<unsigned long long>(cs.misses));
    CHECK(diff < 5e-4f);
    CHECK(cs.misses > 0);
  }

  // Mode C: make_generator() dispatch + prefix reuse (warm_start -> Reuse::Extend) + namespace isolation!
  {
    RuntimeOptions rt;
    rt.model_dir = td.path;
    rt.max_ctx = 64;
    rt.prefix_cache = true;
    auto gen = ingine::model::make_generator(rt);
    CHECK(gen->model_family() == "qwen4exp");

    Sampling greedy;
    greedy.temperature = 0.0f;
    greedy.top_k = 1;
    greedy.seed = 42;

    Prompt p_warm;
    p_warm.ids = std::span<const std::int32_t>(seq.data(), 6);
    p_warm.cache_namespace = "ns-a";
    const auto ws = gen->generate(p_warm, 0, greedy, {}, [](std::span<const std::int32_t>) { return true; });
    CHECK(ws.prompt_tokens == 6 && ws.reused_tokens == 0);

    Prompt p_full;
    p_full.ids = seq;
    p_full.cache_namespace = "ns-a";
    std::vector<std::int32_t> out_warm;
    const auto st_warm = gen->generate(p_full, 4, greedy, {}, [&](std::span<const std::int32_t> t) {
      out_warm.insert(out_warm.end(), t.begin(), t.end());
      return true;
    });
    CHECK(st_warm.reused_tokens == 6);
    CHECK(st_warm.reuse == Reuse::Extend);
    CHECK(out_warm.size() == 4);

    p_full.cache_namespace = "ns-b";
    std::vector<std::int32_t> out_cold;
    const auto st_cold = gen->generate(p_full, 4, greedy, {}, [&](std::span<const std::int32_t> t) {
      out_cold.insert(out_cold.end(), t.begin(), t.end());
      return true;
    });
    CHECK(st_cold.reused_tokens == 0);
    CHECK(st_cold.reuse == Reuse::None);
    CHECK(out_warm == out_cold);
  }

  // Mode D: Interior root_prefix + pre_think checkpointing, non-destructive repeated parked hits,
  // end-of-prefill reuse after decode, host-RAM parking, LRU root protection, and cross-namespace isolation.
  {
    RuntimeOptions rt;
    rt.model_dir = td.path;
    rt.max_ctx = 64;
    rt.prefix_cache = true;
    rt.park_mb = 64;
    rt.park_host_mb = 64;
    auto gen = ingine::model::make_generator(rt);

    RuntimeOptions rt_nocache = rt;
    rt_nocache.prefix_cache = false;
    rt_nocache.park_mb = 0;
    rt_nocache.park_host_mb = 0;
    auto gen_cold = ingine::model::make_generator(rt_nocache);

    Sampling greedy;
    greedy.temperature = 0.0f;
    greedy.top_k = 1;
    greedy.seed = 7;

    auto run_greedy = [&](ingine::model::Generator& g, const Prompt& p, int n_tok, std::vector<std::int32_t>& out) {
      out.clear();
      return g.generate(p, n_tok, greedy, {}, [&](std::span<const std::int32_t> t) {
        out.insert(out.end(), t.begin(), t.end());
        return true;
      });
    };

    // Shared 6-token root prefix + 3 distinct suffixes (proves non-destructive repeated root hits!).
    const std::vector<std::int32_t> req_a_ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<std::int32_t> req_b_ids = {1, 2, 3, 4, 5, 6, 11, 12, 13, 14};
    const std::vector<std::int32_t> req_c_ids = {1, 2, 3, 4, 5, 6, 15, 16, 17, 18};
    // Multi-turn drop-thinking continuation sharing pre_think_prefix_tokens=8 of req_a_ids (drops last 2 opener tokens).
    const std::vector<std::int32_t> req_a_turn2_ids = {1, 2, 3, 4, 5, 6, 7, 8, 19, 20, 21};

    Prompt pa;
    pa.ids = req_a_ids;
    pa.root_prefix_tokens = 6;
    pa.pre_think_prefix_tokens = 8;
    pa.cache_namespace = "tenant-alpha";

    std::vector<std::int32_t> out_a, out_a_cold;
    const auto st_a = run_greedy(*gen, pa, 4, out_a);
    (void)run_greedy(*gen_cold, pa, 4, out_a_cold);
    CHECK(st_a.reused_tokens == 0);
    CHECK(out_a == out_a_cold);

    // Request B shares root_prefix_tokens=6 with different suffix -> hits parked root!
    Prompt pb;
    pb.ids = req_b_ids;
    pb.root_prefix_tokens = 6;
    pb.cache_namespace = "tenant-alpha";
    std::vector<std::int32_t> out_b, out_b_cold;
    const auto st_b = run_greedy(*gen, pb, 4, out_b);
    (void)run_greedy(*gen_cold, pb, 4, out_b_cold);
    CHECK(st_b.reused_tokens == 6);
    CHECK(st_b.reuse == Reuse::Parked);
    CHECK(out_b == out_b_cold);

    // Request C ALSO shares root_prefix_tokens=6 -> MUST STILL HIT (proves Req B did NOT erase root!).
    Prompt pc;
    pc.ids = req_c_ids;
    pc.root_prefix_tokens = 6;
    pc.cache_namespace = "tenant-alpha";
    std::vector<std::int32_t> out_c, out_c_cold;
    const auto st_c = run_greedy(*gen, pc, 4, out_c);
    (void)run_greedy(*gen_cold, pc, 4, out_c_cold);
    CHECK(st_c.reused_tokens == 6);
    CHECK(st_c.reuse == Reuse::Parked);
    CHECK(out_c == out_c_cold);

    // Turn 2 of Request A diverges at pre_think_prefix_tokens=8 -> hits parked pre_think checkpoint!
    Prompt pa2;
    pa2.ids = req_a_turn2_ids;
    pa2.root_prefix_tokens = 6;
    pa2.cache_namespace = "tenant-alpha";
    std::vector<std::int32_t> out_a2, out_a2_cold;
    const auto st_a2 = run_greedy(*gen, pa2, 4, out_a2);
    (void)run_greedy(*gen_cold, pa2, 4, out_a2_cold);
    CHECK(st_a2.reused_tokens == 8);
    CHECK(st_a2.reuse == Reuse::Parked);
    CHECK(out_a2 == out_a2_cold);

    // Exact replay of req_a_ids after decode -> hits end-of-prefill checkpoint (10/10 reused, bit-exact parity)!
    std::vector<std::int32_t> out_a_replay;
    const auto st_a_rep = run_greedy(*gen, pa, 4, out_a_replay);
    CHECK(st_a_rep.reused_tokens == static_cast<int>(req_a_ids.size()));
    CHECK(st_a_rep.reuse == Reuse::Parked);
    CHECK(out_a_replay == out_a_cold);

    // Cross-namespace isolation: identical tokens under tenant-beta MUST MISS (0 state bleed)!
    Prompt pa_beta = pa;
    pa_beta.cache_namespace = "tenant-beta";
    std::vector<std::int32_t> out_beta;
    const auto st_beta = run_greedy(*gen, pa_beta, 4, out_beta);
    CHECK(st_beta.reused_tokens == 0);
    CHECK(st_beta.reuse == Reuse::None);
    CHECK(out_beta == out_a_cold);

    // Host-RAM-only parking (park_mb=0, park_host_mb=64) -> Reuse::HostParked with bit-exact parity!
    RuntimeOptions rt_host = rt;
    rt_host.park_mb = 0;
    rt_host.park_host_mb = 64;
    auto gen_host = ingine::model::make_generator(rt_host);
    std::vector<std::int32_t> out_ha, out_hb;
    const auto st_ha = run_greedy(*gen_host, pa, 4, out_ha);
    const auto st_hb = run_greedy(*gen_host, pb, 4, out_hb);
    CHECK(st_ha.reused_tokens == 0);
    CHECK(st_hb.reused_tokens == 6);
    CHECK(st_hb.reuse == Reuse::HostParked);
    CHECK(out_ha == out_a_cold);
    CHECK(out_hb == out_b_cold);

    // [C1] Post-bypass read (Reuse::Extend) and persistent park write (Reuse::Parked) isolation!
    {
      RuntimeOptions rt_byp = rt;
      rt_byp.park_mb = 64;
      rt_byp.park_host_mb = 64;
      auto gen_byp = ingine::model::make_generator(rt_byp);

      // Exploit A1 -> A2: bypass request followed immediately by identical non-bypass request MUST MISS (0 Extend leak).
      const std::vector<std::int32_t> secret_a_ids = {2, 4, 6, 8, 10, 12, 14, 16, 18, 20};
      Prompt p_sec_a_byp;
      p_sec_a_byp.ids = secret_a_ids;
      p_sec_a_byp.bypass_prefix_cache = true;
      std::vector<std::int32_t> out_sa_byp, out_sa_cold;
      const auto st_sa_byp = run_greedy(*gen_byp, p_sec_a_byp, 4, out_sa_byp);
      (void)run_greedy(*gen_cold, p_sec_a_byp, 4, out_sa_cold);
      CHECK(st_sa_byp.reused_tokens == 0);
      CHECK(st_sa_byp.reuse == Reuse::None);
      CHECK(out_sa_byp == out_sa_cold);

      Prompt p_sec_a_anon;
      p_sec_a_anon.ids = secret_a_ids;
      std::vector<std::int32_t> out_sa_anon;
      const auto st_sa_anon = run_greedy(*gen_byp, p_sec_a_anon, 4, out_sa_anon);
      CHECK(st_sa_anon.reused_tokens == 0);
      CHECK(st_sa_anon.reuse == Reuse::None);
      CHECK(out_sa_anon == out_sa_cold);

      // Exploit B1 -> B2 -> B3: bypass request -> unrelated non-bypass -> replay of bypassed prompt MUST MISS (0 park write leak).
      const std::vector<std::int32_t> secret_b_ids = {3, 5, 7, 9, 11, 13, 15, 17, 19, 21};
      const std::vector<std::int32_t> unrel_ids = {22, 21, 20, 19, 18, 17};
      Prompt p_sec_b_byp;
      p_sec_b_byp.ids = secret_b_ids;
      p_sec_b_byp.bypass_prefix_cache = true;
      std::vector<std::int32_t> out_sb_byp, out_sb_cold;
      const auto st_sb_byp = run_greedy(*gen_byp, p_sec_b_byp, 4, out_sb_byp);
      (void)run_greedy(*gen_cold, p_sec_b_byp, 4, out_sb_cold);
      CHECK(st_sb_byp.reused_tokens == 0);
      CHECK(out_sb_byp == out_sb_cold);

      Prompt p_unrel;
      p_unrel.ids = unrel_ids;
      std::vector<std::int32_t> out_unrel;
      (void)run_greedy(*gen_byp, p_unrel, 2, out_unrel);

      Prompt p_sec_b_anon;
      p_sec_b_anon.ids = secret_b_ids;
      std::vector<std::int32_t> out_sb_anon;
      const auto st_sb_anon = run_greedy(*gen_byp, p_sec_b_anon, 4, out_sb_anon);
      CHECK(st_sb_anon.reused_tokens == 0);
      CHECK(st_sb_anon.reuse == Reuse::None);
      CHECK(out_sb_anon == out_sb_cold);

      // Prior legitimate cacheable session is preserved (parked) when a bypassed request arrives!
      std::vector<std::int32_t> out_unrel_rep;
      const auto st_unrel_rep = run_greedy(*gen_byp, p_unrel, 2, out_unrel_rep);
      CHECK(st_unrel_rep.reused_tokens == static_cast<int>(unrel_ids.size()));
      CHECK(st_unrel_rep.reuse == Reuse::Parked);
      CHECK(out_unrel_rep == out_unrel);
    }

    // [C4] Tight host LRU eviction + is_root_prefix eviction preference: size park_host_bytes to hold ~3 entries,
    // park pa's protected root + 5 distinct non-root prompts; verify host_evictions > 0, oldest non-root evicted, root survives!
    {
      const auto cs_ref = gen_host->cache_stats();
      CHECK(cs_ref.host_entries >= 3);
      const std::size_t one_entry_b = std::max<std::size_t>(1, cs_ref.host_used_bytes / cs_ref.host_entries);

      Qwen4ExpGpuLoadOptions tight_opts;
      tight_opts.model_dir = td.path;
      tight_opts.max_ctx = 64;
      tight_opts.prefix_cache = true;
      tight_opts.kv_bf16 = true;
      tight_opts.park_vram_bytes = 0;
      tight_opts.park_host_bytes = one_entry_b * 3u + one_entry_b / 2u;
      Qwen4ExpGpuBackend gen_tight(tight_opts);

      std::vector<std::int32_t> out_t0;
      const auto st_t0 = run_greedy(gen_tight, pa, 4, out_t0);
      CHECK(st_t0.reused_tokens == 0);
      CHECK(out_t0 == out_a_cold);

      std::vector<std::vector<std::int32_t>> fill_prompts;
      for (int i = 0; i < 6; ++i) {
        fill_prompts.push_back({7 + i, 8 + i, 9 + i, 10 + i, 11 + i, 12 + i, 13, 14, 15, 16});
        Prompt pf;
        pf.ids = fill_prompts.back();
        pf.cache_namespace = "tenant-alpha";
        std::vector<std::int32_t> out_f;
        (void)run_greedy(gen_tight, pf, 2, out_f);
      }

      const auto cs_after = gen_tight.cache_stats();
      CHECK(cs_after.host_evictions > 0);

      // Oldest non-root prompt must have been evicted -> clean miss + bit-exact parity!
      Prompt pf0;
      pf0.ids = fill_prompts.front();
      pf0.cache_namespace = "tenant-alpha";
      std::vector<std::int32_t> out_pf0, out_pf0_cold;
      const auto st_pf0 = run_greedy(gen_tight, pf0, 2, out_pf0);
      (void)run_greedy(*gen_cold, pf0, 2, out_pf0_cold);
      CHECK(st_pf0.reused_tokens == 0);
      CHECK(st_pf0.reuse == Reuse::None);
      CHECK(out_pf0 == out_pf0_cold);

      // Protected root prefix from pa MUST have survived eviction -> Reuse::HostParked with exact parity!
      std::vector<std::int32_t> out_tb;
      const auto st_tb = run_greedy(gen_tight, pb, 4, out_tb);
      CHECK(st_tb.reused_tokens == 6);
      CHECK(st_tb.reuse == Reuse::HostParked);
      CHECK(out_tb == out_b_cold);
    }

    // [C5] max_new_tokens == 0 exact-root warm-start parks with is_root_prefix=true so Request 1 extends and Request 2 hits!
    {
      RuntimeOptions rt_ws = rt;
      rt_ws.park_mb = 64;
      rt_ws.park_host_mb = 64;
      auto gen_ws = ingine::model::make_generator(rt_ws);

      const std::vector<std::int32_t> root_only_ids = {1, 2, 3, 4, 5, 6};
      Prompt p_root;
      p_root.ids = root_only_ids;
      p_root.root_prefix_tokens = 6;
      p_root.cache_namespace = "tenant-alpha";
      const auto st_ws = gen_ws->generate(p_root, 0, greedy, {}, [](std::span<const std::int32_t>) { return true; });
      CHECK(st_ws.prompt_tokens == 6 && st_ws.reused_tokens == 0);

      std::vector<std::int32_t> out_ws_a, out_ws_b;
      const auto st_ws_a = run_greedy(*gen_ws, pa, 4, out_ws_a);
      CHECK(st_ws_a.reused_tokens == 6);
      CHECK(st_ws_a.reuse == Reuse::Extend);
      CHECK(out_ws_a == out_a_cold);

      const auto st_ws_b = run_greedy(*gen_ws, pb, 4, out_ws_b);
      CHECK(st_ws_b.reused_tokens == 6);
      CHECK(st_ws_b.reuse == Reuse::Parked);
      CHECK(out_ws_b == out_b_cold);
    }
  }

  std::printf("PASS test_synthetic_gpu_vs_cpu_and_tiered_cache\n");
}

void write_tiny_safetensors_gpu(const std::filesystem::path& path,
                                const std::vector<std::tuple<std::string, std::string, std::vector<std::int64_t>,
                                                             std::vector<std::uint8_t>>>& entries) {
  std::string hdr = "{";
  std::uint64_t off = 0;
  std::vector<std::uint8_t> payload;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const auto& [name, dtype, shape, bytes] = entries[i];
    if (i > 0) hdr += ",";
    hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
    for (std::size_t j = 0; j < shape.size(); ++j) {
      if (j > 0) hdr += ",";
      hdr += std::to_string(shape[j]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes.size()) + "]}";
    off += bytes.size();
    payload.insert(payload.end(), bytes.begin(), bytes.end());
  }
  hdr += "}";
  std::ofstream out(path, std::ios::binary);
  CHECK(out.good());
  const std::uint64_t hlen = hdr.size();
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

int write_synth_elastic_pack_gpu(const std::filesystem::path& dir, bool interleaved_ple,
                                 const std::string& ple_format_name, int full_head_dim = 16) {
  std::mt19937 rng(20261127u);
  using EntryTuple = std::tuple<std::string, std::string, std::vector<std::int64_t>, std::vector<std::uint8_t>>;
  std::vector<EntryTuple> m_entries;
  std::map<std::string, std::string> weight_map;
  std::map<std::string, std::string> qlayers;

  auto f32_rand = [&](std::size_t n, float sd, float mean = 0.0f) {
    std::normal_distribution<float> dist(mean, sd);
    std::vector<std::uint8_t> b(n * sizeof(float));
    for (std::size_t i = 0; i < n; ++i) {
      const float v = dist(rng);
      std::memcpy(b.data() + i * sizeof(float), &v, sizeof(float));
    }
    return b;
  };
  auto bf16_rand = [&](std::size_t n, float sd) {
    std::normal_distribution<float> dist(0.0f, sd);
    std::vector<std::uint8_t> b(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
      const float v = dist(rng);
      std::uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      const std::uint16_t h = static_cast<std::uint16_t>(bits >> 16);
      std::memcpy(b.data() + i * 2, &h, 2);
    }
    return b;
  };
  auto f32_scalar = [](float v) {
    std::vector<std::uint8_t> b(4);
    std::memcpy(b.data(), &v, 4);
    return b;
  };
  auto e4m3_rand = [&](std::size_t n) {
    std::uniform_int_distribution<int> d_sign(0, 1), d_exp(2, 8), d_m(0, 7);
    std::vector<std::uint8_t> b(n);
    for (std::size_t i = 0; i < n; ++i) {
      b[i] = static_cast<std::uint8_t>((d_sign(rng) << 7) | (d_exp(rng) << 3) | d_m(rng));
    }
    return b;
  };
  auto u8_rand = [&](std::size_t n) {
    std::uniform_int_distribution<int> d(0, 255);
    std::vector<std::uint8_t> b(n);
    for (std::size_t i = 0; i < n; ++i) b[i] = static_cast<std::uint8_t>(d(rng));
    return b;
  };
  auto push_m = [&](const std::string& k, const std::string& dt, std::vector<std::int64_t> sh,
                    std::vector<std::uint8_t> bytes) {
    weight_map[k] = "model-00001-of-00001.safetensors";
    m_entries.emplace_back(k, dt, std::move(sh), std::move(bytes));
  };
  auto add_f32 = [&](const std::string& k, std::vector<std::int64_t> sh, float sd, float mean = 0.0f) {
    std::size_t n = 1;
    for (auto d : sh) n *= static_cast<std::size_t>(d);
    push_m(k, "F32", std::move(sh), f32_rand(n, sd, mean));
  };
  auto add_bf16 = [&](const std::string& k, std::vector<std::int64_t> sh, float sd) {
    std::size_t n = 1;
    for (auto d : sh) n *= static_cast<std::size_t>(d);
    push_m(k, "BF16", std::move(sh), bf16_rand(n, sd));
  };
  auto add_fp8 = [&](const std::string& pref, int out_f, int in_f) {
    push_m(pref + ".weight", "F8_E4M3", {out_f, in_f}, e4m3_rand(static_cast<std::size_t>(out_f) * in_f));
    push_m(pref + ".weight_scale", "F32", {}, f32_scalar(0.05f));
    qlayers[pref] = R"({"quant_algo":"FP8"})";
  };
  auto add_packed_2d = [&](const std::string& pref, const std::string& algo, int out_f, int in_f) {
    const int pk = (algo == "NVFP4") ? (in_f / 2) : (algo == "ATLAS3" ? (in_f * 3) / 8 : in_f / 4);
    push_m(pref + ".weight", "U8", {out_f, pk}, u8_rand(static_cast<std::size_t>(out_f) * pk));
    push_m(pref + ".weight_scale", "F8_E4M3", {out_f, in_f / 16},
           std::vector<std::uint8_t>(static_cast<std::size_t>(out_f) * (in_f / 16), 0x38u));
    push_m(pref + ".weight_scale_2", "F32", {}, f32_scalar(0.05f));
    qlayers[pref] = std::string(R"({"quant_algo":")") + algo + R"(","group_size":16})";
  };
  auto add_moe = [&](const std::string& pref, const std::string& algo, int E, int out_f, int in_f) {
    const int pk = (algo == "NVFP4") ? (in_f / 2) : (algo == "ATLAS3" ? (in_f * 3) / 8 : in_f / 4);
    push_m(pref + ".weight", "U8", {E, out_f, pk}, u8_rand(static_cast<std::size_t>(E) * out_f * pk));
    push_m(pref + ".weight_scale", "F8_E4M3", {E, out_f, in_f / 16},
           std::vector<std::uint8_t>(static_cast<std::size_t>(E) * out_f * (in_f / 16), 0x38u));
    std::vector<std::uint8_t> s2(static_cast<std::size_t>(E) * 4);
    for (int e = 0; e < E; ++e) {
      const float v = 0.04f + 0.01f * float(e);
      std::memcpy(s2.data() + static_cast<std::size_t>(e) * 4, &v, 4);
    }
    push_m(pref + ".weight_scale_2", "F32", {E}, std::move(s2));
    qlayers[pref] = std::string(R"({"quant_algo":")") + algo + R"(","group_size":16,"per_expert_scale_2":true})";
  };

  const int V = 24, H = 32, hc = 2, hc_dim = 64, hc_lr = 8, E = 6, ff_e = 32, ff_s = 32;
  const int conv_dim = 64, val_dim = 32, v_heads = 4, ssm_k = 4, ssm_state = 8;
  const int hd = full_head_dim, q_dim = 8 * hd, kv_dim = 2 * hd, attn_in = 4 * hd, idx_h = 2, idx_d = 16;

  add_packed_2d("token_embd", "NVFP4", V, H);
  add_packed_2d("output", "NVFP4", V, H);
  add_f32("output_hc_norm.weight", {hc_dim}, 0.05f, 1.0f);
  add_bf16("output_hc_down.weight", {hc_lr, hc_dim}, 0.1f);
  add_f32("output_hc_up.weight", {hc_dim, hc_lr}, 0.1f);

  for (int il = 0; il < 2; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    add_f32(p + "hc_attn_norm.weight", {hc_dim}, 0.05f, 1.0f);
    add_bf16(p + "hc_attn_down.weight", {hc_lr, hc_dim}, 0.1f);
    add_f32(p + "hc_attn_up.weight", {hc_dim, hc_lr}, 0.1f);
    add_bf16(p + "hc_attn_inject.weight", {hc, hc_dim}, 0.1f);
    add_f32(p + "hc_ffn_norm.weight", {hc_dim}, 0.05f, 1.0f);
    add_bf16(p + "hc_ffn_down.weight", {hc_lr, hc_dim}, 0.1f);
    add_f32(p + "hc_ffn_up.weight", {hc_dim, hc_lr}, 0.1f);
    add_bf16(p + "hc_ffn_inject.weight", {hc, hc_dim}, 0.1f);
    if (il == 0) {
      add_fp8(p + "ple_key", hc_dim, H);
      add_fp8(p + "ple_value", H, H);
      add_f32(p + "ple_norm_key.weight", {hc_dim}, 0.05f, 1.0f);
      add_f32(p + "ple_norm_query.weight", {hc_dim}, 0.05f, 1.0f);
      add_f32(p + "ple_norm_conv.weight", {hc_dim}, 0.05f, 1.0f);
      add_f32(p + "ple_conv1d.weight", {hc_dim, 4}, 0.1f);
      add_fp8(p + "attn_qkv", conv_dim, H);
      add_fp8(p + "attn_gate", val_dim, H);
      add_bf16(p + "ssm_alpha.weight", {v_heads, H}, 0.1f);
      add_f32(p + "ssm_beta.weight", {v_heads, H}, 0.1f);
      add_fp8(p + "ssm_out", H, val_dim);
      add_f32(p + "ssm_conv1d.weight", {conv_dim, ssm_k}, 0.1f);
      add_f32(p + "ssm_dt.bias", {v_heads}, 0.05f);
      add_f32(p + "ssm_a", {v_heads}, 0.05f, -0.5f);
      add_f32(p + "ssm_norm.weight", {ssm_state}, 0.05f, 1.0f);
      add_packed_2d(p + "ffn_gate_shexp", "NVFP4", ff_s, H);
      add_packed_2d(p + "ffn_up_shexp", "ATLAS3", ff_s, H);
      add_packed_2d(p + "ffn_down_shexp", "ATLAS2", H, ff_s);
      add_moe(p + "ffn_gate_exps", "ATLAS3", E, ff_e, H);
      add_moe(p + "ffn_up_exps", "ATLAS3", E, ff_e, H);
      add_moe(p + "ffn_down_exps", "ATLAS3", E, H, ff_e);
    } else {
      add_fp8(p + "attn_q", q_dim, H);
      add_fp8(p + "attn_k", kv_dim, H);
      add_fp8(p + "attn_v", kv_dim, H);
      add_fp8(p + "attn_output", H, attn_in);
      add_f32(p + "attn_q_norm.weight", {hd}, 0.05f, 1.0f);
      add_f32(p + "attn_k_norm.weight", {hd}, 0.05f, 1.0f);
      add_fp8(p + "indexer.q_proj", idx_h * idx_d, H);
      add_fp8(p + "indexer.k_proj", idx_d, H);
      add_f32(p + "indexer.q_norm.weight", {idx_d}, 0.05f, 1.0f);
      add_f32(p + "indexer.k_norm.weight", {idx_d}, 0.05f, 1.0f);
      add_fp8(p + "ffn_gate_shexp", ff_s, H);
      add_fp8(p + "ffn_up_shexp", ff_s, H);
      add_fp8(p + "ffn_down_shexp", H, ff_s);
      add_moe(p + "ffn_gate_exps", "NVFP4", E, ff_e, H);
      add_moe(p + "ffn_up_exps", "ATLAS2", E, ff_e, H);
      add_moe(p + "ffn_down_exps", "ATLAS3", E, H, ff_e);
    }
    add_bf16(p + "ffn_gate_inp.weight", {E, H}, 0.25f);
    add_f32(p + "ffn_gate_inp_shexp.weight", {H}, 0.1f);
  }
  write_tiny_safetensors_gpu(dir / "model-00001-of-00001.safetensors", m_entries);

  for (int si = 0; si < 2; ++si) {
    const std::string fn = "ple-0000" + std::to_string(si + 1) + "-of-00002.safetensors";
    const std::string pref = "ple.chunk_" + std::to_string(si);
    auto codes = u8_rand(20 * 8);
    std::vector<std::uint8_t> scales(20, 0x38u);
    auto s2 = f32_scalar(0.05f);
    if (!interleaved_ple) {
      write_tiny_safetensors_gpu(dir / fn, {
          {pref + ".weight", "U8", {20, 8}, std::move(codes)},
          {pref + ".weight_scale", "F8_E4M3", {20, 1}, std::move(scales)},
          {pref + ".weight_scale_2", "F32", {}, std::move(s2)},
      });
      weight_map[pref + ".weight"] = fn;
      weight_map[pref + ".weight_scale"] = fn;
      weight_map[pref + ".weight_scale_2"] = fn;
    } else {
      std::vector<std::uint8_t> ilv(20 * 9);
      for (int r = 0; r < 20; ++r) {
        std::memcpy(ilv.data() + static_cast<std::size_t>(r) * 9, codes.data() + static_cast<std::size_t>(r) * 8, 8);
        ilv[static_cast<std::size_t>(r) * 9 + 8] = scales[static_cast<std::size_t>(r)];
      }
      write_tiny_safetensors_gpu(dir / fn, {
          {pref + ".nvfp4_interleaved", "U8", {20, 9}, std::move(ilv)},
          {pref + ".weight_scale_2", "F32", {}, std::move(s2)},
      });
      weight_map[pref + ".nvfp4_interleaved"] = fn;
      weight_map[pref + ".weight_scale_2"] = fn;
    }
  }

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "model_type": "qwen4exp",
      "architectures": ["Qwen4ExpForCausalLM"],
      "gguf_kv": {
        "general.architecture": "qwen4exp",
        "general.name": "Qwen3.8-Flash-Next-SynthElasticGpu",
        "qwen4exp.block_count": 2,
        "qwen4exp.embedding_length": 32,
        "qwen4exp.context_length": 128,
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.hyper_connection.count": 2,
        "qwen4exp.hyper_connection.low_rank": 8,
        "qwen4exp.full_attention_interval": 2,
        "qwen4exp.attention.head_count": 4,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": )";
    cfg << hd << R"(,
        "qwen4exp.attention.value_length": )";
    cfg << hd << R"(,
        "qwen4exp.rope.dimension_count": 8,
        "qwen4exp.rope.freq_base": 10000000.0,
        "qwen4exp.rope.dimension_sections": [2, 2, 0, 0],
        "qwen4exp.attention.indexer.head_count": 2,
        "qwen4exp.attention.indexer.key_length": 16,
        "qwen4exp.attention.indexer.top_k": 8,
        "qwen4exp.attention.compress_ratios": [0, 4],
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.state_size": 8,
        "qwen4exp.ssm.group_count": 2,
        "qwen4exp.ssm.time_step_rank": 4,
        "qwen4exp.ssm.inner_size": 32,
        "qwen4exp.expert_count": 6,
        "qwen4exp.expert_used_count": 2,
        "qwen4exp.expert_feed_forward_length": 32,
        "qwen4exp.expert_shared_feed_forward_length": 32,
        "qwen4exp.ple.layers": [0],
        "qwen4exp.ple.ngram_size": 2,
        "qwen4exp.ple.heads_per_ngram": 2,
        "qwen4exp.ple.conv_kernel": 4,
        "qwen4exp.embedding_length_per_layer_input": 16,
        "qwen4exp.ple.eos_token_id": 0,
        "qwen4exp.ple.layer_multipliers": [23703573157769, 20109073645365],
        "qwen4exp.ple.head_offsets": [0, 20],
        "qwen4exp.ple.head_vocab_sizes": [19, 19]
      }
    })";
  }
  {
    std::ofstream idx(dir / "model.safetensors.index.json");
    idx << "{\"metadata\":{\"total_size\":1024},\"weight_map\":{";
    bool first = true;
    for (const auto& [k, sf] : weight_map) {
      if (!first) idx << ",";
      first = false;
      idx << "\"" << k << "\":\"" << sf << "\"";
    }
    idx << "}}\n";
  }
  {
    std::ofstream qcfg(dir / "hf_quant_config.json");
    qcfg << "{\"producer\":{\"name\":\"atlas-ingine-elastic\",\"version\":\"1.0\"},"
         << "\"quantization\":{\"quant_algo\":\"MIXED_PRECISION\",\"quantized_layers\":{";
    bool first = true;
    for (const auto& [k, vj] : qlayers) {
      if (!first) qcfg << ",";
      first = false;
      qcfg << "\"" << k << "\":" << vj;
    }
    qcfg << "}},\"atlas_elastic\":{\"family\":\"qwen4exp\",\"profile\":\"atlas-56g\","
         << "\"ple\":{\"format\":\"" << ple_format_name << "\",\"num_shards\":2,\"chunk_rows\":20}}}\n";
  }

  return V;
}

void test_synthetic_elastic_all_resident_vs_tiered_cache() {
  TempDir td("synth_elastic_e2e");
  const int V = write_synth_elastic_pack_gpu(td.path, /*interleaved_ple=*/false, "nvfp4");
  const std::vector<std::int32_t> seq = {3, 7, 11, 2, 19, 5, 13, 17, 23, 1, 4, 8, 12, 15};

  // Mode A: Elastic AllResident GPU
  std::vector<float> logits_all_res;
  {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = 64;
    Qwen4ExpGpuBackend gpu(opts);
    CHECK(gpu.load_stats().all_experts_resident);
    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    CHECK(gs != nullptr);
    for (std::size_t i = 0; i < seq.size(); ++i) {
      logits_all_res = gpu.forward_token_logits_gpu(*gs, seq[i], /*compute_logits=*/i + 1 == seq.size());
    }
    CHECK(logits_all_res.size() == static_cast<std::size_t>(V));
    for (float v : logits_all_res) CHECK(std::isfinite(v));
  }

  // Mode B: Elastic TieredExpertCache GPU (forced 3-slot LRU -> exercises fetch_elastic misses, hits, & evictions)
  std::vector<float> logits_tiered;
  {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = 64;
    opts.expert_cache_bytes = 3 * (576 + 448 + 448);
    Qwen4ExpGpuBackend gpu(opts);
    CHECK(!gpu.load_stats().all_experts_resident);
    CHECK(gpu.load_stats().expert_cache_slots == 3);
    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    CHECK(gs != nullptr);
    for (std::size_t i = 0; i < seq.size(); ++i) {
      logits_tiered = gpu.forward_token_logits_gpu(*gs, seq[i], /*compute_logits=*/i + 1 == seq.size());
    }
    CHECK(logits_tiered.size() == static_cast<std::size_t>(V));
    for (float v : logits_tiered) CHECK(std::isfinite(v));
    const auto cs = gpu.expert_cache_stats();
    const float diff = max_abs_checked(logits_all_res, logits_tiered, static_cast<std::size_t>(V));
    std::printf("  Elastic AllResident vs TieredExpertCache max_abs=%.6e (slots=%llu hits=%llu misses=%llu)\n", diff,
                static_cast<unsigned long long>(cs.slots_capacity), static_cast<unsigned long long>(cs.hits),
                static_cast<unsigned long long>(cs.misses));
    CHECK(diff < 1e-6f);
    CHECK(cs.misses > 0);
  }

  // Mode B2: Elastic TensorCore chunked prefill (m=25 >= 16 -> exercises cuBLASLt FP16 on sm_70 / BF16 on sm_80+
  //          AND WMMA grouped MoE on BOTH sm_70 Volta and sm_80+ Ampere/Blackwell!)
  {
    const std::vector<std::int32_t> seq25 = {3,  7, 11, 2,  19, 5,  13, 17, 23, 1,  4, 8, 12,
                                             15, 6, 9,  21, 0,  14, 18, 22, 10, 16, 20, 3};
    std::vector<float> logits_fp32_chunk, logits_tc_chunk;
    {
      Qwen4ExpGpuLoadOptions opts;
      opts.model_dir = td.path;
      opts.max_ctx = 64;
      opts.prefill_chunk = 32;
      opts.use_tc_prefill = false;
      Qwen4ExpGpuBackend gpu(opts);
      auto sess = gpu.create_session();
      auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
      gpu.forward_chunk_gpu(*gs, seq25, /*compute_last_logits=*/true, &logits_fp32_chunk);
    }
    {
      Qwen4ExpGpuLoadOptions opts;
      opts.model_dir = td.path;
      opts.max_ctx = 64;
      opts.prefill_chunk = 32;
      opts.use_tc_prefill = true;
      Qwen4ExpGpuBackend gpu(opts);
      auto sess = gpu.create_session();
      auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
      gpu.forward_chunk_gpu(*gs, seq25, /*compute_last_logits=*/true, &logits_tc_chunk);
    }
    const float diff = max_abs_checked(logits_fp32_chunk, logits_tc_chunk, static_cast<std::size_t>(V));
    const auto top_fp32 =
        std::distance(logits_fp32_chunk.begin(), std::max_element(logits_fp32_chunk.begin(), logits_fp32_chunk.end()));
    const auto top_tc =
        std::distance(logits_tc_chunk.begin(), std::max_element(logits_tc_chunk.begin(), logits_tc_chunk.end()));
    std::printf("  Elastic TC chunked prefill (m=25, cuBLASLt + WMMA MoE) vs FP32: max_abs=%.3e top1=%td/%td\n", diff,
                top_tc, top_fp32);
    CHECK(diff < 5e-2f);
    CHECK(top_tc == top_fp32);
  }

  // Mode C: Asymmetric PP=2 (logical {0,0} always, plus real 2-GPU {0,1} P2P + --no-p2p + IOMMU fail-closed tests)
  {
    int dev_count = 0;
    CHECK(cudaGetDeviceCount(&dev_count) == cudaSuccess);
    std::vector<std::pair<std::vector<int>, int>> pp_cases = {
        {{0, 0}, 1},
        {{0, 0}, 0},
    };
    if (dev_count >= 2) {
      pp_cases.push_back({{0, 1}, 1});
      pp_cases.push_back({{0, 1}, 0});
    }
    for (const auto& [devs, sp] : pp_cases) {
      Qwen4ExpGpuLoadOptions opts;
      opts.model_dir = td.path;
      opts.max_ctx = 64;
      opts.device_ids = devs;
      opts.split_layer = sp;
      Qwen4ExpGpuBackend gpu(opts);
      CHECK(gpu.load_stats().all_experts_resident);
      CHECK(gpu.load_stats().device_ids == devs);
      CHECK(gpu.load_stats().split_layer == 1);
      CHECK(gpu.load_stats().per_device_bytes.size() == 2);
      CHECK(gpu.load_stats().pp_hops.size() == 1);
      auto sess = gpu.create_session();
      auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
      CHECK(gs != nullptr);
      std::vector<float> pp_logits;
      for (std::size_t i = 0; i < seq.size(); ++i) {
        pp_logits = gpu.forward_token_logits_gpu(*gs, seq[i], /*compute_logits=*/i + 1 == seq.size());
      }
      const float diff = max_abs_checked(logits_all_res, pp_logits, static_cast<std::size_t>(V));
      std::printf("  Elastic PP=2 devs={%d,%d} split=%d(req=%d) p2p=%s max_abs=%.6e\n", devs[0], devs[1],
                  gpu.load_stats().split_layer, sp, gpu.load_stats().peer_access_enabled ? "true" : "false", diff);
      CHECK(diff < 1e-6f);

      auto sess_chunk = gpu.create_session();
      auto* gsc = dynamic_cast<Qwen4ExpGpuSession*>(sess_chunk.get());
      CHECK(gsc != nullptr);
      std::vector<float> pp_chunk_logits;
      gpu.forward_chunk_gpu(*gsc, seq, /*compute_last_logits=*/true, &pp_chunk_logits);
      const float cdiff = max_abs_checked(logits_all_res, pp_chunk_logits, static_cast<std::size_t>(V));
      CHECK(cdiff < 1e-5f);

      auto sess_chunk_warm = gpu.create_session();
      auto* gsc_warm = dynamic_cast<Qwen4ExpGpuSession*>(sess_chunk_warm.get());
      CHECK(gsc_warm != nullptr);
      std::vector<float> pp_chunk_warm_logits;
      gpu.forward_chunk_gpu(*gsc_warm, seq, /*compute_last_logits=*/true, &pp_chunk_warm_logits);
      const float wdiff = max_abs_checked(pp_chunk_logits, pp_chunk_warm_logits, static_cast<std::size_t>(V));
      CHECK(wdiff == 0.0f);
    }

    if (dev_count >= 2) {
      // Explicit --no-p2p kill-switch -> host staging, zero corruption, exact logits.
      {
        Qwen4ExpGpuLoadOptions opts;
        opts.model_dir = td.path;
        opts.max_ctx = 64;
        opts.device_ids = {0, 1};
        opts.disable_p2p = true;
        Qwen4ExpGpuBackend gpu(opts);
        CHECK(gpu.load_stats().p2p_disabled_by_user);
        CHECK(!gpu.load_stats().peer_access_enabled);
        CHECK(gpu.load_stats().pp_hops.size() == 1);
        CHECK(!gpu.load_stats().pp_hops[0].p2p_enabled);
        CHECK(!gpu.load_stats().pp_hops[0].corrupted);
        CHECK(gpu.load_stats().pp_hops[0].detail == "disabled_by_user");
        auto sess = gpu.create_session();
        auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
        std::vector<float> no_p2p_logits;
        gpu.forward_chunk_gpu(*gs, seq, /*compute_last_logits=*/true, &no_p2p_logits);
        CHECK(max_abs_checked(logits_all_res, no_p2p_logits, static_cast<std::size_t>(V)) < 1e-5f);
      }

      // Forced IOMMU P2P probe failure -> fail-closed to pinned host staging with exact logits.
      {
        ScopedEnv force_fail("INGINE_PP_FORCE_P2P_PROBE_FAIL", "1");
        Qwen4ExpGpuLoadOptions opts;
        opts.model_dir = td.path;
        opts.max_ctx = 64;
        opts.device_ids = {0, 1};
        Qwen4ExpGpuBackend gpu(opts);
        CHECK(!gpu.load_stats().peer_access_enabled);
        CHECK(gpu.load_stats().pp_hops.size() == 1);
        CHECK(!gpu.load_stats().pp_hops[0].p2p_enabled);
        if (gpu.load_stats().pp_hops[0].peer_capable) {
          CHECK(gpu.load_stats().pp_hops[0].corrupted);
          CHECK(gpu.load_stats().pp_hops[0].mismatches == 1);
        }
        auto sess = gpu.create_session();
        auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
        std::vector<float> fallback_logits;
        gpu.forward_chunk_gpu(*gs, seq, /*compute_last_logits=*/true, &fallback_logits);
        CHECK(max_abs_checked(logits_all_res, fallback_logits, static_cast<std::size_t>(V)) < 1e-5f);
        std::printf("  Elastic PP=2 IOMMU fail-closed fallback (peer_capable=%s corrupted=%s): EXACT PASS\n",
                    gpu.load_stats().pp_hops[0].peer_capable ? "true" : "false",
                    gpu.load_stats().pp_hops[0].corrupted ? "true" : "false");
      }
    }
  }
  // Mode E: Thermal KV async_compaction=true vs async_compaction=false 0-ULP bit-exact parity across 5+ compactions.
  {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = 64;
    opts.kv_bf16 = true;
    opts.prefill_chunk = 8;
    Qwen4ExpGpuBackend gpu(opts);

    ingine::thermal_multi::ThermalKvGeometry geom;
    geom.model_family = "qwen4exp_synth";
    geom.num_full_layers = gpu.config().num_full_layers;
    geom.num_q_heads = gpu.config().num_attention_heads;
    geom.num_kv_heads = gpu.config().num_key_value_heads;
    geom.head_dim = gpu.config().head_dim;
    geom.rotary_dim = gpu.config().rotary_dim;
    geom.rope_theta = static_cast<double>(gpu.config().rope_theta);
    geom.native_max_ctx = 128;
    geom.aux_idx_dim = 0;  // synthetic idx_d=16 is not %32
    geom.micro_page_tokens = 8;
    geom.sub_block_tokens = 4;

    std::vector<std::int32_t> long_doc(160);
    for (std::size_t i = 0; i < long_doc.size(); ++i) {
      long_doc[i] = static_cast<std::int32_t>((i * 7u + 3u) % static_cast<std::size_t>(V));
    }
    const std::vector<std::int32_t> query = {2, 5, 11, 17};
    const std::vector<std::int32_t> stops = {0};

    auto run_thermal_mode = [&](bool async_flag, ingine::thermal_multi::DeepMetalMultiStore& store_out,
                                Qwen4ExpThermalStats& st_out, std::vector<std::int32_t>& gen_out) {
      auto sess = gpu.create_session();
      auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
      CHECK(gs != nullptr);
      Qwen4ExpThermalConfig tcfg;
      tcfg.rope_mode = ingine::thermal_multi::SparseRopeMode::CompactSlotPos;
      tcfg.vram_max_tokens = 36;
      tcfg.vram_target_tokens = 20;
      tcfg.n_sinks = 4;
      tcfg.recent_tail = 8;
      tcfg.micro_page_tokens = 8;
      tcfg.rehydrate_top_k = 2;
      tcfg.async_compaction = async_flag;
      gpu.stream_prefill_thermal(*gs, long_doc, tcfg, store_out, st_out, true);
      gpu.rehydrate_and_generate_thermal(*gs, query, 6, stops, tcfg, store_out, gen_out, st_out);
    };

    ingine::thermal_multi::DeepMetalMultiStore store_sync(geom), store_async(geom);
    Qwen4ExpThermalStats stats_sync, stats_async;
    std::vector<std::int32_t> gen_sync, gen_async;
    run_thermal_mode(false, store_sync, stats_sync, gen_sync);
    run_thermal_mode(true, store_async, stats_async, gen_async);

    CHECK(stats_sync.compactions >= 5);
    CHECK(stats_async.compactions == stats_sync.compactions);
    CHECK(stats_async.pages_parked == stats_sync.pages_parked);
    CHECK(store_async.page_count() == store_sync.page_count());
    CHECK(store_async.used_ram_bytes() == store_sync.used_ram_bytes());
    for (int pid = 0; pid < store_sync.page_count(); ++pid) {
      const auto& ps = store_sync.page(pid);
      const auto& pa = store_async.page(pid);
      CHECK(pa.logical_start == ps.logical_start);
      CHECK(pa.logical_end == ps.logical_end);
      CHECK(pa.payload_crc32c == ps.payload_crc32c);
      CHECK(pa.q4_payload == ps.q4_payload);
      CHECK(pa.k_centroid_fp16 == ps.k_centroid_fp16);
      CHECK(pa.coarse_k_fp16 == ps.coarse_k_fp16);
      CHECK(pa.unique_token_ids == ps.unique_token_ids);
    }
    CHECK(gen_async == gen_sync);
    std::printf("  Thermal async-vs-sync compaction parity: 0-ULP bit-exact across %d compactions / %d pages (gen=%zu tok)\n",
                stats_async.compactions, stats_async.pages_parked, gen_async.size());
  }
  std::printf("PASS test_synthetic_elastic_all_resident_vs_tiered_cache\n");
}

void test_chunked_prefill_parity() {
  TempDir td("synth_chunk_parity");
  write_random_synthetic_qwen4exp_shards(td.path);

  // 25 tokens: spans multiple chunks at prefill_chunk=16 (16 + 9) and crosses QSA sparse width (11) mid-chunk!
  const std::vector<std::int32_t> seq = {3,  7, 11, 2,  19, 5,  13, 17, 23, 1,  4, 8, 12,
                                         15, 6, 9,  21, 0,  14, 18, 22, 10, 16, 20, 3};
  const std::size_t V = 24;
  Sampling greedy;
  greedy.temperature = 0.0f;
  greedy.top_k = 1;
  greedy.seed = 42;

  for (bool kv_bf16 : {false, true}) {
    // Reference: prefill_chunk = 1
    std::vector<float> logits_1;
    std::vector<std::int32_t> gen_1;
    std::vector<std::pair<int, std::vector<float>>> tf_1;
    {
      Qwen4ExpGpuLoadOptions opts;
      opts.model_dir = td.path;
      opts.max_ctx = 64;
      opts.kv_bf16 = kv_bf16;
      opts.prefill_chunk = 1;
      Qwen4ExpGpuBackend gpu(opts);
      CHECK(gpu.state_identity().prefill_chunk == 1);
      auto sess = gpu.create_session();
      auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
      gpu.forward_chunk_gpu(*gs, seq, /*compute_last_logits=*/true, &logits_1);

      gpu.generate(seq, 5, greedy, {}, [&](std::span<const std::int32_t> t) {
        gen_1.insert(gen_1.end(), t.begin(), t.end());
        return true;
      });
      const std::vector<int> caps = {0, 5, 11, 13, 24};
      gpu.evaluate_teacher_forced(seq, caps, /*use_prefix_cache=*/false,
                                  [&](const ingine::model::LogitStep& step) {
                                    tf_1.emplace_back(step.position,
                                                      std::vector<float>(step.logits.begin(), step.logits.end()));
                                  });
    }

    // Batched: prefill_chunk = 16 (AllResident grouped GGUF MoE)
    {
      Qwen4ExpGpuLoadOptions opts;
      opts.model_dir = td.path;
      opts.max_ctx = 64;
      opts.kv_bf16 = kv_bf16;
      opts.prefill_chunk = 16;
      Qwen4ExpGpuBackend gpu(opts);
      CHECK(gpu.state_identity().prefill_chunk == 16);
      auto sess = gpu.create_session();
      auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
      std::vector<float> logits_16;
      gpu.forward_chunk_gpu(*gs, seq, /*compute_last_logits=*/true, &logits_16);
      const float ldiff = max_abs_checked(logits_1, logits_16, V);
      CHECK(ldiff < 1e-5f);

      // Re-run on fresh session of same backend to verify 100% PLE cache hit is 0.0 bit-exact vs cold prefetch!
      auto sess_warm = gpu.create_session();
      auto* gsw = dynamic_cast<Qwen4ExpGpuSession*>(sess_warm.get());
      std::vector<float> logits_16_warm;
      gpu.forward_chunk_gpu(*gsw, seq, /*compute_last_logits=*/true, &logits_16_warm);
      CHECK(max_abs_checked(logits_16, logits_16_warm, V) == 0.0f);

      std::vector<std::int32_t> gen_16;
      gpu.generate(seq, 5, greedy, {}, [&](std::span<const std::int32_t> t) {
        gen_16.insert(gen_16.end(), t.begin(), t.end());
        return true;
      });
      CHECK(gen_16 == gen_1);

      // Prefix-cache extend under chunked prefill (warm 6 tokens, extend remaining 19 in chunks of 16)
      Prompt p_warm;
      p_warm.ids = std::span<const std::int32_t>(seq.data(), 6);
      p_warm.cache_namespace = "chunk-ns";
      const auto ws = gpu.generate(p_warm, 0, greedy, {}, [](std::span<const std::int32_t>) { return true; });
      CHECK(ws.prompt_tokens == 6 && ws.reused_tokens == 0);
      Prompt p_ext;
      p_ext.ids = seq;
      p_ext.cache_namespace = "chunk-ns";
      std::vector<std::int32_t> gen_ext;
      const auto st_ext = gpu.generate(p_ext, 5, greedy, {}, [&](std::span<const std::int32_t> t) {
        gen_ext.insert(gen_ext.end(), t.begin(), t.end());
        return true;
      });
      CHECK(st_ext.reused_tokens == 6 && st_ext.reuse == Reuse::Extend);
      CHECK(gen_ext == gen_1);

      // Teacher-forced multi-position capture under chunked prefill
      const std::vector<int> caps = {0, 5, 11, 13, 24};
      std::vector<std::pair<int, std::vector<float>>> tf_16;
      gpu.evaluate_teacher_forced(seq, caps, /*use_prefix_cache=*/false,
                                  [&](const ingine::model::LogitStep& step) {
                                    tf_16.emplace_back(step.position,
                                                       std::vector<float>(step.logits.begin(), step.logits.end()));
                                  });
      CHECK(tf_16.size() == tf_1.size());
      float tf_max = 0.0f;
      for (std::size_t i = 0; i < tf_1.size(); ++i) {
        CHECK(tf_16[i].first == tf_1[i].first);
        tf_max = std::max(tf_max, max_abs_checked(tf_1[i].second, tf_16[i].second, V));
      }
      CHECK(tf_max < 1e-5f);
      std::printf("  chunked_prefill(kv_bf16=%s, P=16 vs P=1): logits_diff=%.3e tf_diff=%.3e greedy=EXACT\n",
                  kv_bf16 ? "true" : "false", ldiff, tf_max);
    }

    // Batched: prefill_chunk = 16 with TieredExpertCache (3-slot LRU grouped GGUF MoE)
    {
      Qwen4ExpGpuLoadOptions opts;
      opts.model_dir = td.path;
      opts.max_ctx = 64;
      opts.kv_bf16 = kv_bf16;
      opts.prefill_chunk = 16;
      opts.expert_cache_bytes = 3 * (3 * 32 * 32 * 4);
      Qwen4ExpGpuBackend gpu(opts);
      CHECK(!gpu.load_stats().all_experts_resident);
      auto sess = gpu.create_session();
      auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
      std::vector<float> logits_tiered_16;
      gpu.forward_chunk_gpu(*gs, seq, /*compute_last_logits=*/true, &logits_tiered_16);
      const float tdiff = max_abs_checked(logits_1, logits_tiered_16, V);
      CHECK(tdiff < 1e-5f);
    }
  }
  std::printf("PASS test_chunked_prefill_parity\n");
}

void test_pp4_mixed_vram_and_selective_p2p_guard() {
  TempDir td("synth_pp4_iommu");
  write_random_synthetic_qwen4exp_shards(td.path, /*n_layers=*/8);

  const std::vector<std::int32_t> seq = {3, 7, 11, 2, 19, 5, 13, 17, 23, 1, 4, 8, 12, 15, 6, 9, 21, 0};
  const std::size_t V = 24;

  // Single-GPU reference
  std::vector<float> ref_logits;
  {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = 64;
    opts.prefill_chunk = 8;
    Qwen4ExpGpuBackend gpu(opts);
    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    gpu.forward_chunk_gpu(*gs, seq, /*compute_last_logits=*/true, &ref_logits);
  }

  // Standalone probe check on same device
  {
    const auto h = probe_qwen4exp_pp_hop(0, 1, 0, 0, false, false);
    CHECK(!h.peer_capable && !h.p2p_enabled && !h.corrupted && h.detail == "same_device");
  }

  int dev_count = 0;
  CHECK(cudaGetDeviceCount(&dev_count) == cudaSuccess);
  const std::vector<int> devs4 = (dev_count >= 4) ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{0, 0, 0, 0};

  // 4-stage mixed-VRAM DP caps ([32G, 32G, 16G, 16G] proportional ratios scaled so synthetic runs cleanly)
  // PLUS selective per-hop fail-closed on hop 1 (st1->st2) simulating two NVLink pairs with broken cross-pair IOMMU!
  {
    ScopedEnv fail_hop1("INGINE_PP_FORCE_P2P_PROBE_FAIL_HOPS", "1");
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = 64;
    opts.prefill_chunk = 8;
    opts.device_ids = devs4;
    opts.stage_vram_cap_bytes = {
        32000ull * 1024ull * 1024ull,
        32000ull * 1024ull * 1024ull,
        16000ull * 1024ull * 1024ull,
        16000ull * 1024ull * 1024ull,
    };
    Qwen4ExpGpuBackend gpu(opts);
    const auto& ls = gpu.load_stats();
    CHECK(ls.stage_layer_counts.size() == 4);
    int sum_layers = 0;
    for (int cnt : ls.stage_layer_counts) {
      CHECK(cnt >= 1);
      sum_layers += cnt;
    }
    CHECK(sum_layers == 8);
    // Larger 32GB stages must not receive fewer layers than smaller 16GB tail stage.
    CHECK(ls.stage_layer_counts[0] >= ls.stage_layer_counts[3]);
    CHECK(ls.stage_layer_counts[1] >= ls.stage_layer_counts[3]);
    CHECK(ls.pp_hops.size() == 3);
    if (dev_count >= 4) {
      // Cross-pair hop 1 MUST fail closed to pinned host staging while intra-pair NVLink hops remain independent!
      CHECK(!ls.pp_hops[1].p2p_enabled);
      if (ls.pp_hops[1].peer_capable) {
        CHECK(ls.pp_hops[1].corrupted);
        CHECK(ls.pp_hops[1].mismatches == 1);
      }
      if (ls.pp_hops[0].peer_capable) CHECK(ls.pp_hops[0].p2p_enabled && !ls.pp_hops[0].corrupted);
      if (ls.pp_hops[2].peer_capable) CHECK(ls.pp_hops[2].p2p_enabled && !ls.pp_hops[2].corrupted);
    }

    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    std::vector<float> pp4_logits;
    gpu.forward_chunk_gpu(*gs, seq, /*compute_last_logits=*/true, &pp4_logits);
    const float diff = max_abs_checked(ref_logits, pp4_logits, V);
    std::printf("  PP=4 mixed-VRAM [32G,32G,16G,16G] layers=[%d,%d,%d,%d] hops=[%s,%s,%s] max_abs=%.3e\n",
                ls.stage_layer_counts[0], ls.stage_layer_counts[1], ls.stage_layer_counts[2], ls.stage_layer_counts[3],
                ls.pp_hops[0].p2p_enabled ? "P2P" : "HOST", ls.pp_hops[1].p2p_enabled ? "P2P" : "HOST",
                ls.pp_hops[2].p2p_enabled ? "P2P" : "HOST", diff);
    CHECK(diff < 1e-5f);
  }
  std::printf("PASS test_pp4_mixed_vram_and_selective_p2p_guard\n");
}

void test_qwen4exp_loop_ready_taps_and_parking() {
  // 1. loop_passes == 1 bit-exact QNF regression: compare unlooped {0,0,1} vs loop-window {1,3,1} (0-ULP exact).
  {
    TempDir td0("q4_loop1_a"), td1("q4_loop1_b");
    write_random_synthetic_qwen4exp_shards(td0.path, /*n_layers=*/4, 0, 0, 1, /*ple_layer=*/1);
    write_random_synthetic_qwen4exp_shards(td1.path, /*n_layers=*/4, 1, 3, 1, /*ple_layer=*/1);

    const std::vector<std::int32_t> seq = {1, 5, 9, 13, 17, 21};
    auto run_logits = [&](const std::filesystem::path& dir, int expected_taps) {
      Qwen4ExpGpuLoadOptions opts;
      opts.model_dir = dir;
      opts.max_ctx = 64;
      opts.kv_bf16 = false;
      Qwen4ExpGpuBackend gpu(opts);
      CHECK(gpu.loop_passes() == 1);
      CHECK(gpu.num_tap_layers() == expected_taps);
      auto sess = gpu.create_session();
      auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
      std::vector<float> out;
      gpu.forward_chunk_gpu(*gs, seq, /*compute_last_logits=*/true, &out);
      return out;
    };
    const auto lg0 = run_logits(td0.path, 4);
    const auto lg1 = run_logits(td1.path, 4);
    CHECK(lg0.size() == lg1.size());
    for (std::size_t i = 0; i < lg0.size(); ++i) CHECK(lg0[i] == lg1[i]);

    // Fail-closed: non-looped checkpoint rejects explicit loop_passes > 1.
    bool threw = false;
    try {
      Qwen4ExpGpuLoadOptions bad_opts;
      bad_opts.model_dir = td0.path;
      bad_opts.max_ctx = 64;
      bad_opts.loop_passes = 2;
      Qwen4ExpGpuBackend bad_gpu(bad_opts);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    std::printf("  loop_passes==1 bit-exact QNF regression + fail-closed loop_passes>1: 0-ULP PASS\n");
  }

  // 2. Looped Qwen 4 parity (loop_start=1, loop_end=3, n_layers=4, ple_layer=1 inside Zone 2, loop_passes=2 & 3):
  //    - CPU GGUF reference vs GPU logits across multi-token sequence
  //    - Zone-1/2/3 visit-indexed representation tap hooks (GPU vs CPU exact match across every visit)
  //    - Pass-1 PLE guard (layer 1 PLE executes only on pass==0)
  //    - /v1/embeddings embed(tap_layer) early-exit matches tap hooks
  for (int passes : {2, 3}) {
    const std::string tag = "q4_loop_p" + std::to_string(passes);
    TempDir td(tag.c_str());
    write_random_synthetic_qwen4exp_shards(td.path, /*n_layers=*/4, /*loop_start=*/1, /*loop_end=*/3, passes,
                                           /*ple_layer=*/1);
    const auto gguf = Qwen4ExpGgufSet::inspect_headers(td.path);
    CHECK(gguf.config().is_looped());
    CHECK(gguf.config().loop_passes == passes);
    const int expected_visits = 1 + passes * 2 + 1;
    CHECK(gguf.config().total_visits() == expected_visits);

    const std::vector<std::int32_t> seq = {2, 7, 11, 19, 22, 4};
    Qwen4ExpSessionCpu cpu_sess(gguf.config());
    std::vector<std::vector<std::vector<float>>> cpu_taps(
        seq.size(), std::vector<std::vector<float>>(static_cast<std::size_t>(expected_visits)));
    std::vector<float> cpu_last_logits;
    std::vector<float> cpu_last_norm;
    for (std::size_t ti = 0; ti < seq.size(); ++ti) {
      const bool last_tok = (ti + 1 == seq.size());
      cpu_last_logits = forward_gguf_token_logits_cpu(
          gguf, cpu_sess, seq[ti], /*compute_logits=*/last_tok, nullptr, last_tok ? &cpu_last_norm : nullptr, 1,
          [&](const Qwen4ExpVisitTap& tap) {
            CHECK(tap.visit >= 0 && tap.visit < expected_visits);
            cpu_taps[ti][static_cast<std::size_t>(tap.visit)].assign(tap.hidden_states.begin(),
                                                                     tap.hidden_states.end());
          });
    }

    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = 64;
    opts.prefill_chunk = 3;
    opts.kv_bf16 = false;
    Qwen4ExpGpuBackend gpu(opts);
    CHECK(gpu.loop_passes() == passes);
    CHECK(gpu.num_tap_layers() == expected_visits);
    CHECK(gpu.tap_embedding_dim() == 32);

    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    std::vector<std::vector<std::vector<float>>> gpu_taps(
        seq.size(), std::vector<std::vector<float>>(static_cast<std::size_t>(expected_visits)));
    std::size_t tok_cursor = 0;
    std::vector<float> gpu_last_logits;
    for (std::size_t off = 0; off < seq.size(); off += 3) {
      const std::size_t len = std::min<std::size_t>(3, seq.size() - off);
      const bool last_c = (off + len == seq.size());
      gpu.forward_chunk_with_taps(
          *gs, std::span<const std::int32_t>(seq).subspan(off, len),
          [&](const Qwen4ExpVisitTap& tap) {
            CHECK(tap.num_tokens == static_cast<int>(len));
            for (std::size_t k = 0; k < len; ++k) {
              const float* row = tap.hidden_states.data() + k * static_cast<std::size_t>(tap.hidden_size);
              gpu_taps[tok_cursor + k][static_cast<std::size_t>(tap.visit)].assign(row, row + tap.hidden_size);
            }
          },
          last_c, last_c ? &gpu_last_logits : nullptr);
      tok_cursor += len;
    }

    const float lg_diff = max_abs_checked(cpu_last_logits, gpu_last_logits, cpu_last_logits.size());
    float max_tap_diff = 0.0f;
    for (std::size_t ti = 0; ti < seq.size(); ++ti) {
      for (int v = 0; v < expected_visits; ++v) {
        max_tap_diff = std::max(
            max_tap_diff, max_abs_checked(cpu_taps[ti][static_cast<std::size_t>(v)],
                                          gpu_taps[ti][static_cast<std::size_t>(v)], 32));
      }
    }
    std::printf("  Looped Qwen4 GPU vs CPU (passes=%d, visits=%d): logits max_abs=%.3e tap max_abs=%.3e\n", passes,
                expected_visits, lg_diff, max_tap_diff);
    CHECK(lg_diff < 5e-4f);
    CHECK(max_tap_diff < 5e-4f);

    const auto rep_before_embed = gpu.residency_report();

    // Check embed(tap_layer) in Zone 1 (0), Zone 2 pass 1 (3), and Zone 3 (expected_visits-1) matches last-token tap.
    for (int tap_v : {0, 3, expected_visits - 1}) {
      ingine::model::EmbeddingRequest ereq;
      ereq.inputs = {seq};
      ereq.pooling = ingine::model::EmbeddingPooling::LastToken;
      ereq.normalize = false;
      ereq.tap_layer = tap_v;
      const auto eres = gpu.embed(ereq);
      CHECK(eres.embeddings.size() == 1);
      CHECK(eres.stats.effective_tap_layer == tap_v);
      CHECK(eres.stats.lm_head_skipped);
      const float ediff = max_abs_checked(eres.embeddings[0], gpu_taps.back()[static_cast<std::size_t>(tap_v)], 32);
      CHECK(ediff < 1e-6f);
    }

    // Check default embed() (no tap_layer) returns output_hc_mix (matches CPU result_norm_out, differs from raw tap).
    {
      ingine::model::EmbeddingRequest ereq;
      ereq.inputs = {seq};
      ereq.pooling = ingine::model::EmbeddingPooling::LastToken;
      ereq.normalize = false;
      const auto eres = gpu.embed(ereq);
      CHECK(eres.embeddings.size() == 1);
      CHECK(eres.stats.effective_tap_layer == -1);
      CHECK(eres.stats.lm_head_skipped);
      const float norm_diff = max_abs_checked(eres.embeddings[0], cpu_last_norm, 32);
      const float tap_diff = max_abs_checked(eres.embeddings[0], gpu_taps.back().back(), 32);
      CHECK(norm_diff < 5e-4f);
      CHECK(tap_diff > 1e-3f);
    }

    // Verify embed_session KV is counted in residency_report() and released by evict_caches().
    const auto rep_after_embed = gpu.residency_report();
    CHECK(rep_after_embed.state_device_bytes > rep_before_embed.state_device_bytes);
    const std::uint64_t expected_embed_bytes = rep_after_embed.state_device_bytes - rep_before_embed.state_device_bytes;
    const std::uint64_t evicted = gpu.evict_caches(0);
    CHECK(evicted >= expected_embed_bytes);
    CHECK(gpu.residency_report().state_device_bytes == rep_before_embed.state_device_bytes);

    // Multi-stage PP=2 loop-wrap test (Stage 0/1 with split_layer=2, host-staging forced so Stage-0 wrap uses h_stage_res).
    {
      ScopedEnv force_hs("INGINE_PP_FORCE_HOST_STAGING", "1");
      int dev_count = 0;
      CHECK(cudaGetDeviceCount(&dev_count) == cudaSuccess);
      Qwen4ExpGpuLoadOptions pp_opts;
      pp_opts.model_dir = td.path;
      pp_opts.max_ctx = 64;
      pp_opts.prefill_chunk = 3;
      pp_opts.kv_bf16 = false;
      pp_opts.device_ids = (dev_count >= 2) ? std::vector<int>{0, 1} : std::vector<int>{0, 0};
      pp_opts.split_layer = 2;
      pp_opts.disable_p2p = true;
      Qwen4ExpGpuBackend pp_gpu(pp_opts);
      auto pp_sess = pp_gpu.create_session();
      auto* pp_gs = dynamic_cast<Qwen4ExpGpuSession*>(pp_sess.get());
      CHECK(pp_gs != nullptr);
      std::vector<float> pp_logits;
      pp_gpu.forward_chunk_gpu(*pp_gs, seq, /*compute_last_logits=*/true, &pp_logits);
      const float pp_diff = max_abs_checked(cpu_last_logits, pp_logits, cpu_last_logits.size());
      CHECK(pp_diff < 5e-4f);
    }
  }

  // 3. Multi-session VRAM & Host Conversation Parking (park_mb + park_host_mb) + ignore_eos (banned_tokens).
  {
    TempDir td("q4_park_ignore_eos");
    write_random_synthetic_qwen4exp_shards(td.path, /*n_layers=*/4, 1, 3, 2, /*ple_layer=*/1);

    const std::vector<std::int32_t> pa = {1, 3, 5, 7, 9, 11};
    const std::vector<std::int32_t> pb = {2, 4, 6, 8, 10};
    const std::vector<std::int32_t> pa_ext = {1, 3, 5, 7, 9, 11, 13};
    const std::vector<std::int32_t> stops = {0};

    auto test_park_cfg = [&](std::uint64_t vram_b, std::uint64_t host_b, const char* label) {
      Qwen4ExpGpuLoadOptions opts;
      opts.model_dir = td.path;
      opts.max_ctx = 64;
      opts.prefill_chunk = 8;
      opts.kv_bf16 = true;
      opts.prefix_cache = true;
      opts.park_vram_bytes = vram_b;
      opts.park_host_bytes = host_b;
      Qwen4ExpGpuBackend gpu(opts);

      // Baseline uninterrupted Session A extension output.
      std::vector<std::int32_t> base_toks;
      {
        ingine::model::BackendRequest ra;
        ra.prompt.ids = pa;
        ra.cache_namespace = "sess_a";
        gpu.generate_request(ra, 1, ingine::model::Sampling{.temperature = 0.0f}, stops,
                             [&](std::span<const std::int32_t> t) {
                               base_toks.insert(base_toks.end(), t.begin(), t.end());
                               return true;
                             });
        ra.prompt.ids = pa_ext;
        const auto st_ext = gpu.generate_request(
            ra, 3, ingine::model::Sampling{.temperature = 0.0f}, stops,
            [&](std::span<const std::int32_t> t) {
              base_toks.insert(base_toks.end(), t.begin(), t.end());
              return true;
            });
        CHECK(st_ext.reuse == ingine::model::Reuse::Extend);
        CHECK(st_ext.reused_tokens == static_cast<int>(pa.size()));
      }

      // Now interleave Session A -> Session B (displaces A into park) -> Session A (restores from park!).
      gpu.evict_caches(0);
      gpu.reset_session();
      std::vector<std::int32_t> park_toks;
      ingine::model::BackendRequest ra, rb;
      ra.prompt.ids = pa;
      ra.cache_namespace = "sess_a";
      rb.prompt.ids = pb;
      rb.cache_namespace = "sess_b";

      gpu.generate_request(ra, 1, ingine::model::Sampling{.temperature = 0.0f}, stops,
                           [&](std::span<const std::int32_t> t) {
                             park_toks.insert(park_toks.end(), t.begin(), t.end());
                             return true;
                           });
      const auto st_b = gpu.generate_request(rb, 1, ingine::model::Sampling{.temperature = 0.0f}, stops,
                                             [](std::span<const std::int32_t>) { return true; });
      CHECK(st_b.reuse == ingine::model::Reuse::None);

      ra.prompt.ids = pa_ext;
      const auto st_restore = gpu.generate_request(
          ra, 3, ingine::model::Sampling{.temperature = 0.0f}, stops,
          [&](std::span<const std::int32_t> t) {
            park_toks.insert(park_toks.end(), t.begin(), t.end());
            return true;
          });
      CHECK(st_restore.reuse == (vram_b > 0 ? ingine::model::Reuse::Parked : ingine::model::Reuse::HostParked));
      CHECK(st_restore.reused_tokens == static_cast<int>(pa.size()));
      CHECK(st_restore.restored_bytes.value_or(0) > 0);
      CHECK(park_toks == base_toks);

      // Verify ignore_eos semantics via banned_tokens on greedy decode.
      const std::int32_t top_tok = park_toks.back();
      std::vector<std::int32_t> banned_toks;
      gpu.generate_request(
          ra, 2, ingine::model::Sampling{.temperature = 0.0f, .banned_tokens = {top_tok}}, stops,
          [&](std::span<const std::int32_t> t) {
            banned_toks.insert(banned_toks.end(), t.begin(), t.end());
            return true;
          });
      CHECK(!banned_toks.empty());
      for (std::int32_t t : banned_toks) CHECK(t != top_tok);

      const auto cs = gpu.cache_stats();
      std::printf("  Multi-session parking [%s]: restored=%llu B (d2d_rst=%llu h2d_rst=%llu) exact PASS\n", label,
                  static_cast<unsigned long long>(st_restore.restored_bytes.value_or(0)), static_cast<unsigned long long>(cs.d2d_restore_bytes),
                  static_cast<unsigned long long>(cs.h2d_restore_bytes));
    };

    test_park_cfg(64ull << 20, 0ull, "vram_park");
    test_park_cfg(0ull, 64ull << 20, "host_park");
  }
  std::printf("PASS test_qwen4exp_loop_ready_taps_and_parking\n");
}

void test_real_gguf_if_configured() {
  const char* gguf_dir = std::getenv("INGINE_QWEN4EXP_GGUF_DIR");
  if (!gguf_dir || !*gguf_dir) return;

  std::vector<std::int32_t> tokens = {760, 6511, 314, 9338, 369};  // "The capital of France is"
  if (const char* synth_len = std::getenv("INGINE_QWEN4EXP_SYNTH_PROMPT_LEN"); synth_len && std::atoi(synth_len) > 0) {
    const int n = std::atoi(synth_len);
    tokens.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      tokens[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(100 + ((i * 131 + 17) % 12000));
    }
  } else if (const char* tok_env = std::getenv("INGINE_QWEN4EXP_TOKENS"); tok_env && *tok_env) {
    tokens.clear();
    const std::string s(tok_env);
    std::size_t pos = 0;
    while (pos < s.size()) {
      auto comma = s.find(',', pos);
      if (comma == std::string::npos) comma = s.size();
      tokens.push_back(std::stoi(s.substr(pos, comma - pos)));
      pos = comma + 1;
    }
  }
  const int max_new = std::getenv("INGINE_QWEN4EXP_MAX_NEW") ? std::atoi(std::getenv("INGINE_QWEN4EXP_MAX_NEW")) : 8;

  std::printf("Running real Qwen4Exp 48-layer GPU test on %s (%zu prompt tokens)...\n", gguf_dir, tokens.size());
  Qwen4ExpGpuLoadOptions opt;
  opt.model_dir = gguf_dir;
  opt.max_ctx = std::getenv("INGINE_QWEN4EXP_MAX_CTX") ? std::atoi(std::getenv("INGINE_QWEN4EXP_MAX_CTX")) : 256;
  opt.prefix_cache = true;
  if (const char* fp32_env = std::getenv("INGINE_QWEN4EXP_KV_FP32"); fp32_env && std::atoi(fp32_env) != 0) {
    opt.kv_bf16 = false;
  }
  if (const char* tc_env = std::getenv("INGINE_QWEN4EXP_USE_TC_PREFILL"); tc_env && std::atoi(tc_env) != 0) {
    opt.use_tc_prefill = true;
  }
  if (const char* nop2p_env = std::getenv("INGINE_QWEN4EXP_DISABLE_P2P"); nop2p_env && std::atoi(nop2p_env) != 0) {
    opt.disable_p2p = true;
  }
  const int env_chunk =
      std::getenv("INGINE_QWEN4EXP_PREFILL_CHUNK") ? std::atoi(std::getenv("INGINE_QWEN4EXP_PREFILL_CHUNK")) : 0;
  if (env_chunk > 0) {
    opt.prefill_chunk = env_chunk;
  }
  if (const char* devs_env = std::getenv("INGINE_QWEN4EXP_DEVICES"); devs_env && *devs_env) {
    const std::string s(devs_env);
    std::size_t pos = 0;
    while (pos < s.size()) {
      auto comma = s.find(',', pos);
      if (comma == std::string::npos) comma = s.size();
      opt.device_ids.push_back(std::stoi(s.substr(pos, comma - pos)));
      pos = comma + 1;
    }
  }
  if (const char* sp_env = std::getenv("INGINE_QWEN4EXP_SPLIT_LAYER"); sp_env && *sp_env) {
    opt.split_layer = std::atoi(sp_env);
  }
  opt.expert_cache_bytes =
      std::getenv("INGINE_QWEN4EXP_EXPERT_CACHE_BYTES")
          ? static_cast<std::uint64_t>(std::strtoull(std::getenv("INGINE_QWEN4EXP_EXPERT_CACHE_BYTES"), nullptr, 10))
          : 0ull;
  Qwen4ExpGpuBackend gpu(opt);
  const auto ls = gpu.load_stats();
  std::printf(
      "  loaded in %.2fs: dense=%.2f GiB expert=%.2f GiB kv=%.3f GiB (%s, P=%d, tc=%s, %llu slots, all_resident=%s, "
      "split=%d, all_p2p=%s)\n",
      ls.load_ms / 1000.0, double(ls.dense_device_bytes) / (1024.0 * 1024.0 * 1024.0),
      double(ls.expert_device_bytes) / (1024.0 * 1024.0 * 1024.0),
      double(ls.kv_state_device_bytes) / (1024.0 * 1024.0 * 1024.0), gpu.state_identity().kv_format.c_str(),
      gpu.state_identity().prefill_chunk, opt.use_tc_prefill ? "true" : "false",
      static_cast<unsigned long long>(ls.expert_cache_slots), ls.all_experts_resident ? "true" : "false",
      ls.split_layer, ls.peer_access_enabled ? "true" : "false");
  for (std::size_t si = 0; si < ls.per_device_bytes.size(); ++si) {
    const int n_l = si < ls.stage_layer_counts.size() ? ls.stage_layer_counts[si] : 0;
    std::printf("    stage %zu (dev %d, %d layers): %.3f GiB allocated\n", si, ls.device_ids[si], n_l,
                double(ls.per_device_bytes[si]) / (1024.0 * 1024.0 * 1024.0));
  }
  for (std::size_t hi = 0; hi < ls.pp_hops.size(); ++hi) {
    const auto& h = ls.pp_hops[hi];
    std::printf("    hop %zu st%d(dev%d)->st%d(dev%d): capable=%s p2p=%s corrupted=%s (%s)\n", hi, h.stage_src,
                h.src_dev, h.stage_dst, h.dst_dev, h.peer_capable ? "true" : "false", h.p2p_enabled ? "true" : "false",
                h.corrupted ? "true" : "false", h.detail.c_str());
  }

  auto sess = gpu.create_session();
  auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
  CHECK(gs != nullptr);

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<float> logits;
  if (opt.prefill_chunk > 1 && tokens.size() > 1) {
    gpu.forward_chunk_gpu(*gs, tokens, /*compute_last_logits=*/true, &logits);
  } else {
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      logits = gpu.forward_token_logits_gpu(*gs, tokens[i], /*compute_logits=*/i + 1 == tokens.size());
    }
  }
  const double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("  prefill %zu tokens in %.2fs (%.1f tok/s)\n", tokens.size(), prefill_s,
              double(tokens.size()) / std::max(1e-6, prefill_s));

  for (float v : logits) CHECK(std::isfinite(v));
  std::vector<int> idx(logits.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });
  std::printf("  GPU top10:");
  for (int i = 0; i < 10; ++i) std::printf(" %d(%.4f)", idx[i], logits[idx[i]]);
  std::printf("\n");

  if (const char* ref_path = std::getenv("INGINE_QWEN4EXP_REF_LOGITS"); ref_path && *ref_path) {
    std::ifstream in(ref_path, std::ios::binary);
    CHECK(in.good());
    std::vector<float> ref(logits.size());
    in.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
    CHECK(static_cast<std::size_t>(in.gcount()) == ref.size() * sizeof(float));

    double max_abs_d = 0.0, sq = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
      const double a = logits[i], b = ref[i];
      max_abs_d = std::max(max_abs_d, std::abs(a - b));
      sq += (a - b) * (a - b);
      dot += a * b;
      n1 += a * a;
      n2 += b * b;
    }
    const double cos = dot / std::max(1e-12, std::sqrt(n1) * std::sqrt(n2));
    const double rmse = std::sqrt(sq / double(logits.size()));
    std::vector<int> ridx(ref.size());
    std::iota(ridx.begin(), ridx.end(), 0);
    std::partial_sort(ridx.begin(), ridx.begin() + 10, ridx.end(),
                      [&](int a, int b) { return ref[a] > ref[b]; });
    const bool top1 = idx[0] == ridx[0];
    bool top10 = true;
    for (int i = 0; i < 10; ++i) {
      if (idx[i] != ridx[i]) top10 = false;
    }
    const double min_cos =
        std::getenv("INGINE_QWEN4EXP_MIN_COS") ? std::atof(std::getenv("INGINE_QWEN4EXP_MIN_COS")) : 0.9999;
    std::printf("  GPU vs REF (%s): max_abs=%.6e rmse=%.6e cosine=%.8f (min=%.4f) top1=%s top10=%s\n", ref_path,
                max_abs_d, rmse, cos, min_cos, top1 ? "true" : "false", top10 ? "true" : "false");
    CHECK(cos > min_cos);
    CHECK(top1);
  }

  if (max_new > 0) {
    std::vector<std::int32_t> generated;
    const auto td0 = std::chrono::steady_clock::now();
    std::int32_t cur = idx[0];
    for (int step = 0; step < max_new; ++step) {
      generated.push_back(cur);
      if (step + 1 == max_new) break;
      auto next_logits = gpu.forward_token_logits_gpu(*gs, cur, /*compute_logits=*/true);
      for (float v : next_logits) CHECK(std::isfinite(v));
      cur = static_cast<std::int32_t>(
          std::max_element(next_logits.begin(), next_logits.end()) - next_logits.begin());
    }
    const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    const auto cs = gpu.expert_cache_stats();
    std::printf("  GPU greedy %d tokens in %.2fs (%.2f tok/s, cache hits=%llu misses=%llu):", max_new, dec_s,
                max_new > 1 ? double(max_new - 1) / std::max(1e-6, dec_s) : 0.0,
                static_cast<unsigned long long>(cs.hits), static_cast<unsigned long long>(cs.misses));
    for (auto t : generated) std::printf(" %d", t);
    std::printf("\n");
  }
  std::printf("PASS test_real_gguf_if_configured\n");
}

void test_ple_interleaved_prefetch_and_cache_budget_gpu() {
  TempDir td_split("ple_gpu_split");
  TempDir td_inter("ple_gpu_inter");
  TempDir td_auto("ple_gpu_auto");
  const int V = write_synth_elastic_pack_gpu(td_split.path, /*interleaved_ple=*/false, "nvfp4");
  CHECK(write_synth_elastic_pack_gpu(td_inter.path, /*interleaved_ple=*/true, "nvfp4_interleaved") == V);
  CHECK(write_synth_elastic_pack_gpu(td_auto.path, /*interleaved_ple=*/true, "nvfp4") == V);

  const std::vector<std::int32_t> prefill_seq = {3, 7, 11, 2, 19, 5, 13, 17, 23, 1, 4, 8, 12,
                                                 15, 6, 9, 21, 0, 14, 18, 22, 10, 16, 20, 3};
  const std::vector<std::int32_t> decode_seq = {19, 2, 17, 5};

  auto run_pack = [&](const std::filesystem::path& dir, std::uint64_t ple_bytes, std::uint64_t* out_slots,
                      std::uint64_t* out_alloc_bytes) {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = dir;
    opts.max_ctx = 64;
    opts.prefill_chunk = 8;
    opts.ple_cache_bytes = ple_bytes;
    Qwen4ExpGpuBackend gpu(opts);
    const auto& st = gpu.load_stats();
    if (out_slots) *out_slots = st.ple_cache_slots;
    if (out_alloc_bytes) *out_alloc_bytes = st.ple_cache_bytes;
    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    CHECK(gs != nullptr);
    std::vector<float> logits;
    gpu.forward_chunk_gpu(*gs, prefill_seq, /*compute_last_logits=*/false, &logits);
    for (std::size_t i = 0; i < decode_seq.size(); ++i) {
      logits = gpu.forward_token_logits_gpu(*gs, decode_seq[i], /*compute_logits=*/i + 1 == decode_seq.size());
    }
    CHECK(logits.size() == static_cast<std::size_t>(V));
    for (float v : logits) CHECK(std::isfinite(v));
    return logits;
  };

  std::uint64_t split_slots = 0, split_bytes = 0;
  std::uint64_t inter_slots = 0, inter_bytes = 0;
  std::uint64_t auto_slots = 0, auto_bytes = 0;
  const auto logits_split = run_pack(td_split.path, /*ple_bytes=*/0, &split_slots, &split_bytes);
  const auto logits_inter = run_pack(td_inter.path, /*ple_bytes=*/0, &inter_slots, &inter_bytes);
  const auto logits_auto = run_pack(td_auto.path, /*ple_bytes=*/0, &auto_slots, &auto_bytes);

  CHECK(split_slots == (1u << 19));
  CHECK(inter_slots == (1u << 19));
  CHECK(auto_slots == (1u << 19));
  CHECK(split_bytes > 0 && inter_bytes == split_bytes && auto_bytes == split_bytes);
  CHECK(std::memcmp(logits_split.data(), logits_inter.data(), logits_split.size() * sizeof(float)) == 0);
  CHECK(std::memcmp(logits_split.data(), logits_auto.data(), logits_split.size() * sizeof(float)) == 0);

  // Small host PLE cache budget (1024 B -> 12 slots < 40 rows -> exercises host cache evictions + refetch)
  std::uint64_t tiny_slots = 0, tiny_bytes = 0;
  const auto logits_tiny = run_pack(td_inter.path, /*ple_bytes=*/1024, &tiny_slots, &tiny_bytes);
  CHECK(tiny_slots < 40u);
  CHECK(tiny_bytes <= 1024u);
  CHECK(std::memcmp(logits_split.data(), logits_tiny.data(), logits_split.size() * sizeof(float)) == 0);

  // Expanded host PLE cache budget (64 MiB at ple_head_dim=16 -> exceeds default 524,288 rows)
  std::uint64_t big_slots = 0, big_bytes = 0;
  constexpr std::uint64_t k64M = 64ull << 20;
  const auto logits_big = run_pack(td_inter.path, k64M, &big_slots, &big_bytes);
  CHECK(big_slots > (1u << 19));
  CHECK(big_bytes <= k64M);
  CHECK(std::memcmp(logits_split.data(), logits_big.data(), logits_split.size() * sizeof(float)) == 0);

  std::printf("PASS test_ple_interleaved_prefetch_and_cache_budget_gpu (default_slots=%llu tiny_slots=%llu big_slots=%llu)\n",
              static_cast<unsigned long long>(inter_slots),
              static_cast<unsigned long long>(tiny_slots),
              static_cast<unsigned long long>(big_slots));
}

void test_qwen4exp_fused_rings_and_pooled_qsa_e2e_parity() {
  TempDir td("q4_fused_rings_e2e");
  const int V = write_synth_elastic_pack_gpu(td.path, /*interleaved_ple=*/true, "nvfp4");
  const std::vector<std::int32_t> prefill_seq = {3, 7, 11, 2, 19, 5, 13, 17, 23, 1, 4, 8, 12,
                                                 15, 6, 9, 21, 0, 14, 18, 22, 10, 16, 20, 3};
  const std::vector<std::int32_t> decode_seq = {19, 2, 17, 5, 11, 4};

  auto run_mode = [&](bool enable_all) {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = 64;
    opts.prefill_chunk = 7;
    opts.kv_bf16 = true;
    opts.use_qsa_k_only_below_2k = enable_all;
    opts.use_qsa_pooled_cache = enable_all;
    opts.use_qsa_splitk = enable_all;
    opts.use_fused_ple_kv = enable_all;
    opts.use_ple_conv_ring = enable_all;
    opts.use_fused_in_proj_ba = enable_all;
    opts.use_gdn_conv_ring = enable_all;
    Qwen4ExpGpuBackend gpu(opts);
    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    CHECK(gs != nullptr);
    std::vector<float> logits;
    gpu.forward_chunk_gpu(*gs, prefill_seq, /*compute_last_logits=*/false, &logits);
    for (std::size_t i = 0; i < decode_seq.size(); ++i) {
      logits = gpu.forward_token_logits_gpu(*gs, decode_seq[i], /*compute_logits=*/i + 1 == decode_seq.size());
    }
    CHECK(logits.size() == static_cast<std::size_t>(V));
    for (float v : logits) CHECK(std::isfinite(v));
    return logits;
  };

  const auto ref_logits = run_mode(false);
  const auto fast_logits = run_mode(true);
  CHECK(std::memcmp(ref_logits.data(), fast_logits.data(), ref_logits.size() * sizeof(float)) == 0);
  std::printf("PASS test_qwen4exp_fused_rings_and_pooled_qsa_e2e_parity (0-byte exact logits diff)\n");
}

void test_qwen4exp_kv_q4_and_state_accounting_e2e() {
  TempDir td("q4_kv_q4_hd256_e2e");
  const int V = write_synth_elastic_pack_gpu(td.path, /*interleaved_ple=*/true, "nvfp4", /*full_head_dim=*/256);
  const std::vector<std::int32_t> prefill_seq = {3, 7, 11, 2, 19, 5, 13, 17, 23, 1, 4, 8, 12,
                                                 15, 6, 9, 21, 0, 14, 18, 22, 10, 16, 20, 3};
  const std::vector<std::int32_t> decode_seq = {19, 2, 17, 5};
  constexpr int kMaxCtx = 64;
  constexpr std::uint64_t kAdmMargin = 256ull * 1024ull * 1024ull;

  // [B1] Exact parity between qwen4exp_visit_kv_state_bytes, Qwen4ExpGpuSession::state_bytes(), and admission_estimate().
  struct ModeCfg {
    bool kv_bf16;
    bool kv_q4;
    bool pooled;
    const char* expect_kv_fmt;
    const char* expect_layout;
  };
  const ModeCfg modes[] = {
      {true, false, true, "gdn_f32_kv_bf16_qsa_bf16", "qwen4exp_ple_gdn_qsa_bf16_v2"},
      {true, false, false, "gdn_f32_kv_bf16_qsa_bf16", "qwen4exp_ple_gdn_qsa_bf16_v2"},
      {true, true, true, "gdn_f32_kv_q4_0_qsa_bf16", "qwen4exp_ple_gdn_qsa_q4_bf16_v3"},
      {false, true, true, "gdn_f32_kv_q4_0_qsa_f32", "qwen4exp_ple_gdn_qsa_q4_f32_v3"},
  };

  std::uint64_t bf16_pool_bytes = 0, bf16_nopool_bytes = 0, q4_bf16_bytes = 0;
  for (const auto& mc : modes) {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = kMaxCtx;
    opts.prefill_chunk = 8;
    opts.kv_bf16 = mc.kv_bf16;
    opts.kv_q4 = mc.kv_q4;
    opts.use_qsa_pooled_cache = mc.pooled;
    Qwen4ExpGpuBackend gpu(opts);
    const auto& sid = gpu.state_identity();
    CHECK(sid.kv_format == mc.expect_kv_fmt);
    CHECK(sid.state_layout_id == mc.expect_layout);

    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    CHECK(gs != nullptr);
    const auto& c = gpu.config();
    std::uint64_t expected_state = 0;
    for (const auto& vs : c.visit_schedule()) {
      expected_state += qwen4exp_visit_kv_state_bytes(c, vs, kMaxCtx, mc.kv_bf16, mc.kv_q4, mc.pooled);
    }
    CHECK(gs->state_bytes() == expected_state);
    const auto est = gpu.admission_estimate(kMaxCtx, 1);
    CHECK(est.required_device_bytes == gpu.load_stats().dense_device_bytes + expected_state + kAdmMargin);

    std::vector<float> logits;
    gpu.forward_chunk_gpu(*gs, prefill_seq, /*compute_last_logits=*/false, &logits);
    for (std::size_t i = 0; i < decode_seq.size(); ++i) {
      logits = gpu.forward_token_logits_gpu(*gs, decode_seq[i], /*compute_logits=*/i + 1 == decode_seq.size());
    }
    CHECK(logits.size() == static_cast<std::size_t>(V));
    for (float v : logits) CHECK(std::isfinite(v));

    if (mc.kv_bf16 && !mc.kv_q4 && mc.pooled) bf16_pool_bytes = expected_state;
    if (mc.kv_bf16 && !mc.kv_q4 && !mc.pooled) bf16_nopool_bytes = expected_state;
    if (mc.kv_bf16 && mc.kv_q4 && mc.pooled) q4_bf16_bytes = expected_state;
  }
  CHECK(bf16_pool_bytes > bf16_nopool_bytes);
  CHECK(q4_bf16_bytes < bf16_pool_bytes);

  // [A1] Multi-session VRAM/host park & restore + fail-closed Thermal KV throw under kv_q4=true.
  {
    Qwen4ExpGpuLoadOptions opts;
    opts.model_dir = td.path;
    opts.max_ctx = kMaxCtx;
    opts.prefill_chunk = 8;
    opts.kv_bf16 = true;
    opts.kv_q4 = true;
    opts.park_vram_bytes = 32ull << 20;
    opts.park_host_bytes = 32ull << 20;
    Qwen4ExpGpuBackend gpu(opts);

    ingine::model::Sampling greedy{};
    greedy.temperature = 0.0f;
    const std::vector<std::int32_t> stops = {};
    auto run_req = [&](const std::vector<std::int32_t>& prompt, const std::string& key, int max_new,
                       ingine::model::GenerateStats* st_out = nullptr) {
      ingine::model::BackendRequest req{};
      req.prompt.ids = prompt;
      req.cache_namespace = key;
      std::vector<std::int32_t> out;
      const auto st = gpu.generate_request(req, max_new, greedy, stops, [&](std::span<const std::int32_t> t) {
        out.insert(out.end(), t.begin(), t.end());
        return true;
      });
      if (st_out) *st_out = st;
      return out;
    };

    const std::vector<std::int32_t> pA = {3, 7, 11, 2, 19, 5, 13, 17, 23, 1, 4, 8};
    const std::vector<std::int32_t> pB = {14, 18, 22, 10, 16, 20, 6, 9};
    gpu.evict_caches(0);
    gpu.reset_session();
    const auto base_A = run_req(pA, "q4-base", 4);
    gpu.evict_caches(0);
    gpu.reset_session();
    auto pA_turn2 = pA;
    pA_turn2.insert(pA_turn2.end(), base_A.begin(), base_A.end());
    pA_turn2.push_back(21);
    const auto base_A2 = run_req(pA_turn2, "q4-base2", 4);

    // Interleave A -> B (parks A) -> A turn 2 (restores A from Q4_0 VRAM park).
    gpu.evict_caches(0);
    gpu.reset_session();
    const auto got_A = run_req(pA, "q4-sess-A", 4);
    CHECK(got_A == base_A);
    ingine::model::GenerateStats st_b{}, st_restore{};
    (void)run_req(pB, "q4-sess-B", 3, &st_b);
    CHECK(st_b.reuse == ingine::model::Reuse::None);
    const auto got_A2 = run_req(pA_turn2, "q4-sess-A", 4, &st_restore);
    CHECK(st_restore.reuse == ingine::model::Reuse::Parked);
    CHECK(st_restore.restored_bytes.value_or(0) > 0);
    CHECK(got_A2 == base_A2);

    // Thermal KV must fail closed under kv_q4=true.
    auto sess = gpu.create_session();
    auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(sess.get());
    CHECK(gs != nullptr);
    Qwen4ExpThermalConfig tcfg{};
    tcfg.vram_max_tokens = 32;
    tcfg.vram_target_tokens = 16;
    ingine::thermal_multi::ThermalKvGeometry geom;
    geom.model_family = "qwen4exp_synth_q4";
    geom.num_full_layers = gpu.config().num_full_layers;
    geom.num_q_heads = gpu.config().num_attention_heads;
    geom.num_kv_heads = gpu.config().num_key_value_heads;
    geom.head_dim = gpu.config().head_dim;
    geom.rotary_dim = gpu.config().rotary_dim;
    geom.rope_theta = static_cast<double>(gpu.config().rope_theta);
    geom.native_max_ctx = 128;
    geom.aux_idx_dim = 0;
    geom.micro_page_tokens = 8;
    geom.sub_block_tokens = 4;
    ingine::thermal_multi::DeepMetalMultiStore store(geom);
    Qwen4ExpThermalStats tstats{};
    bool threw_thermal = false;
    try {
      gpu.stream_prefill_thermal(*gs, pA, tcfg, store, tstats, true);
    } catch (const std::invalid_argument&) {
      threw_thermal = true;
    }
    CHECK(threw_thermal);
  }
  std::printf("PASS test_qwen4exp_kv_q4_and_state_accounting_e2e (B1 exact accounting + A1 Q4_0 park/restore/thermal fail-closed)\n");
}

void test_hf_qwen4_moe_fp8_ple_qsa_widen_e2e() {
  TempDir td("hf_qwen4_stage2a_e2e");
  std::mt19937 rng(20261204u);
  auto bf16_rand = [&](std::size_t n, float sd, float mean = 0.0f) {
    std::normal_distribution<float> dist(mean, sd);
    std::vector<std::uint8_t> b(n * 2u);
    for (std::size_t i = 0; i < n; ++i) {
      const float v = dist(rng);
      std::uint32_t u = 0;
      std::memcpy(&u, &v, 4);
      const std::uint16_t h = static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
      std::memcpy(b.data() + i * 2u, &h, 2u);
    }
    return b;
  };
  auto f32_rand = [&](std::size_t n, float sd, float mean = 0.0f) {
    std::normal_distribution<float> dist(mean, sd);
    std::vector<std::uint8_t> b(n * 4u);
    for (std::size_t i = 0; i < n; ++i) {
      const float v = dist(rng);
      std::memcpy(b.data() + i * 4u, &v, 4u);
    }
    return b;
  };
  auto e4m3_rand = [&](std::size_t n) {
    std::uniform_int_distribution<int> ds(0, 1), de(2, 8), dm(0, 7);
    std::vector<std::uint8_t> b(n);
    for (std::size_t i = 0; i < n; ++i) b[i] = static_cast<std::uint8_t>((ds(rng) << 7) | (de(rng) << 3) | dm(rng));
    return b;
  };
  auto i64_bytes = [](const std::vector<std::int64_t>& v) {
    std::vector<std::uint8_t> b(v.size() * 8u);
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
  };

  using EntryTuple = std::tuple<std::string, std::string, std::vector<std::int64_t>, std::vector<std::uint8_t>>;
  std::vector<EntryTuple> s0, s1;
  std::map<std::string, std::string> wm;
  auto put = [&](std::vector<EntryTuple>& dst, const std::string& shard, const std::string& name, const std::string& dt,
                 std::vector<std::int64_t> sh, std::vector<std::uint8_t> bytes) {
    wm[name] = shard;
    dst.emplace_back(name, dt, std::move(sh), std::move(bytes));
  };

  // Miniature 4-layer (3 GDN + 1 QSA, L1 PLE, 2D 16x32 block-FP8 MoE) HF Qwen4MoeForConditionalGeneration checkpoint.
  const int V = 32, H = 64, hc = 4, hc_dim = 256, hc_lr = 16, E = 8, ff_e = 32;
  const int k_h = 2, v_h = 4, hd = 16, conv_dim = 2 * k_h * hd + v_h * hd;
  const std::string sn0 = "model-00001-of-00002.safetensors";
  const std::string sn1 = "model-00002-of-00002.safetensors";
  put(s0, sn0, "model.language_model.embed_tokens.weight", "BF16", {V, H}, bf16_rand(V * H, 0.1f));
  put(s0, sn0, "lm_head.weight", "BF16", {V, H}, bf16_rand(V * H, 0.1f));
  put(s0, sn0, "model.language_model.hyper_connection_mixer.hc_norm.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
  put(s0, sn0, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {hc_lr, hc_dim},
      bf16_rand(hc_lr * hc_dim, 0.04f));
  put(s0, sn0, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {hc_dim, hc_lr},
      bf16_rand(hc_dim * hc_lr, 0.04f));

  for (int il = 0; il < 4; ++il) {
    auto& sh = (il < 2) ? s0 : s1;
    const std::string& sn = (il < 2) ? sn0 : sn1;
    const std::string lp = "model.language_model.layers." + std::to_string(il) + ".";
    put(sh, sn, lp + "attn_hyper_connection.hc_norm.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
    put(sh, sn, lp + "attn_hyper_connection.input_mix_weight_down.weight", "BF16", {hc_lr, hc_dim},
        bf16_rand(hc_lr * hc_dim, 0.04f));
    put(sh, sn, lp + "attn_hyper_connection.input_mix_weight_up.weight", "BF16", {hc_dim, hc_lr},
        bf16_rand(hc_dim * hc_lr, 0.04f));
    put(sh, sn, lp + "attn_hyper_connection.block_inject_weight.weight", "BF16", {hc, hc_dim},
        bf16_rand(hc * hc_dim, 0.04f));
    put(sh, sn, lp + "mlp_hyper_connection.hc_norm.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
    put(sh, sn, lp + "mlp_hyper_connection.input_mix_weight_down.weight", "BF16", {hc_lr, hc_dim},
        bf16_rand(hc_lr * hc_dim, 0.04f));
    put(sh, sn, lp + "mlp_hyper_connection.input_mix_weight_up.weight", "BF16", {hc_dim, hc_lr},
        bf16_rand(hc_dim * hc_lr, 0.04f));
    put(sh, sn, lp + "mlp_hyper_connection.block_inject_weight.weight", "BF16", {hc, hc_dim},
        bf16_rand(hc * hc_dim, 0.04f));

    if (il == 1) {
      put(sh, sn, lp + "ple.key_proj.weight", "BF16", {hc_dim, H}, bf16_rand(hc_dim * H, 0.04f));
      put(sh, sn, lp + "ple.value_proj.weight", "BF16", {H, H}, bf16_rand(H * H, 0.04f));
      put(sh, sn, lp + "ple.norm_key.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
      put(sh, sn, lp + "ple.norm_query.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
      put(sh, sn, lp + "ple.norm_conv.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
      put(sh, sn, lp + "ple.conv1d.weight", "BF16", {hc_dim, 1, 4}, bf16_rand(hc_dim * 4, 0.1f));
      put(sh, sn, lp + "ple.ple_embedding.layer_multipliers", "I64", {3}, i64_bytes({1000003, 1000033, 1000037}));
      put(sh, sn, lp + "ple.ple_embedding.ngram_heads_vocab_sizes", "I64", {8},
          i64_bytes({29, 31, 37, 41, 43, 47, 53, 59}));
      put(sh, sn, lp + "ple.ple_embedding.ngram_heads_offsets", "I64", {8},
          i64_bytes({0, 29, 60, 97, 138, 181, 228, 281}));
      put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.weight_scale", "BF16", {1}, bf16_rand(1, 0.0f, 0.0625f));
      put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3", {200, 8}, e4m3_rand(200 * 8));
      put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.shard_1.weight", "F8_E4M3", {160, 8}, e4m3_rand(160 * 8));
    }

    if (il < 3) {
      put(sh, sn, lp + "linear_attn.in_proj_qkv.weight", "BF16", {conv_dim, H}, bf16_rand(conv_dim * H, 0.04f));
      put(sh, sn, lp + "linear_attn.in_proj_z.weight", "BF16", {v_h * hd, H}, bf16_rand(v_h * hd * H, 0.04f));
      put(sh, sn, lp + "linear_attn.in_proj_a.weight", "BF16", {v_h, H}, bf16_rand(v_h * H, 0.04f));
      put(sh, sn, lp + "linear_attn.in_proj_b.weight", "BF16", {v_h, H}, bf16_rand(v_h * H, 0.04f));
      put(sh, sn, lp + "linear_attn.out_proj.weight", "BF16", {H, v_h * hd}, bf16_rand(H * v_h * hd, 0.04f));
      put(sh, sn, lp + "linear_attn.conv1d.weight", "BF16", {conv_dim, 1, 4}, bf16_rand(conv_dim * 4, 0.1f));
      put(sh, sn, lp + "linear_attn.dt_bias", "BF16", {v_h}, bf16_rand(v_h, 0.05f));
      put(sh, sn, lp + "linear_attn.A_log", "F32", {v_h}, f32_rand(v_h, 0.1f, -0.5f));
      put(sh, sn, lp + "linear_attn.norm.weight", "BF16", {hd}, bf16_rand(hd, 0.05f, 1.0f));
    } else {
      put(sh, sn, lp + "self_attn.q_proj.weight", "BF16", {4 * hd * 2, H}, bf16_rand(4 * hd * 2 * H, 0.04f));
      put(sh, sn, lp + "self_attn.k_proj.weight", "BF16", {2 * hd, H}, bf16_rand(2 * hd * H, 0.04f));
      put(sh, sn, lp + "self_attn.v_proj.weight", "BF16", {2 * hd, H}, bf16_rand(2 * hd * H, 0.04f));
      put(sh, sn, lp + "self_attn.o_proj.weight", "BF16", {H, 4 * hd}, bf16_rand(H * 4 * hd, 0.04f));
      put(sh, sn, lp + "self_attn.q_norm.weight", "BF16", {hd}, bf16_rand(hd, 0.05f));
      put(sh, sn, lp + "self_attn.k_norm.weight", "BF16", {hd}, bf16_rand(hd, 0.05f));
      put(sh, sn, lp + "self_attn.indexer.index_qk_proj.weight", "BF16", {5 * 16, H}, bf16_rand(5 * 16 * H, 0.08f));
      put(sh, sn, lp + "self_attn.indexer.q_layernorm.weight", "BF16", {16}, bf16_rand(16, 0.05f));
      put(sh, sn, lp + "self_attn.indexer.k_layernorm.weight", "BF16", {16}, bf16_rand(16, 0.05f));
    }

    put(sh, sn, lp + "mlp.gate.weight", "BF16", {E, H}, bf16_rand(E * H, 0.08f));
    put(sh, sn, lp + "mlp.shared_expert_gate.weight", "BF16", {1, H}, bf16_rand(H, 0.05f));
    put(sh, sn, lp + "mlp.shared_expert.gate_proj.weight", "BF16", {ff_e, H}, bf16_rand(ff_e * H, 0.04f));
    put(sh, sn, lp + "mlp.shared_expert.up_proj.weight", "BF16", {ff_e, H}, bf16_rand(ff_e * H, 0.04f));
    put(sh, sn, lp + "mlp.shared_expert.down_proj.weight", "BF16", {H, ff_e}, bf16_rand(H * ff_e, 0.04f));
    for (int e = 0; e < E; ++e) {
      const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
      put(sh, sn, ep + "gate_proj.weight", "F8_E4M3", {ff_e, H}, e4m3_rand(ff_e * H));
      put(sh, sn, ep + "gate_proj.weight_scale_inv", "F32", {2, 2}, f32_rand(4, 0.02f, 0.05f));
      put(sh, sn, ep + "up_proj.weight", "F8_E4M3", {ff_e, H}, e4m3_rand(ff_e * H));
      put(sh, sn, ep + "up_proj.weight_scale_inv", "F32", {2, 2}, f32_rand(4, 0.02f, 0.05f));
      put(sh, sn, ep + "down_proj.weight", "F8_E4M3", {H, ff_e}, e4m3_rand(H * ff_e));
      put(sh, sn, ep + "down_proj.weight_scale_inv", "F32", {4, 1}, f32_rand(4, 0.02f, 0.05f));
    }
  }

  write_tiny_safetensors_gpu(td.path / sn0, s0);
  write_tiny_safetensors_gpu(td.path / sn1, s1);
  {
    std::ofstream cf(td.path / "config.json");
    cf << R"({
      "model_type": "qwen4_moe",
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "quantization_config": {"quant_method": "fp8", "weight_block_size": [16, 32]},
      "text_config": {
        "model_type": "qwen4_moe_text",
        "vocab_size": 32, "hidden_size": 64, "num_hidden_layers": 4,
        "hc_count": 4, "hc_lowrank": 16, "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "partial_rotary_factor": 0.5, "rope_theta": 10000000.0,
        "indexer_n_heads": 4, "indexer_head_dim": 16, "indexer_budget": 16, "indexer_compress_ratio": 4,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_value_head_dim": 16,
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 4, "ple_conv_kernel_size": 4,
        "ple_embed_dim": 64, "eos_token_id": 1
      }
    })";
  }
  {
    std::ofstream idx(td.path / "model.safetensors.index.json");
    idx << "{\"weight_map\":{";
    bool first = true;
    for (const auto& [k, v] : wm) {
      if (!first) idx << ",";
      first = false;
      idx << "\"" << k << "\":\"" << v << "\"";
    }
    idx << "}}";
  }

  // 1. Mode A (AllResident) vs Mode B (Tiered LRU FP8 expert cache) + mmap PLE + pinned --ple-cache-mb!
  Qwen4ExpGpuLoadOptions opts_a;
  opts_a.model_dir = td.path;
  opts_a.max_ctx = 64;
  opts_a.prefill_chunk = 16;
  opts_a.kv_bf16 = false;
  opts_a.ple_cache_bytes = 1ull << 20;
  opts_a.qsa_widen_schedule = "8,16,dense";
  Qwen4ExpGpuBackend gpu_a(opts_a);
  CHECK(gpu_a.load_stats().all_experts_resident == true);
  CHECK(gpu_a.load_stats().ple_mmap_active == true);
  CHECK(gpu_a.load_stats().ple_mmap_bytes > 0);
  CHECK(gpu_a.load_stats().ple_cache_bytes <= (1ull << 20));
  CHECK(gpu_a.load_stats().ple_cache_pinned == true);  // [A4] <= 512 MiB cap uses pinned cudaHostAlloc
  CHECK(gpu_a.qsa_decode_stats().enabled == true);
  CHECK(gpu_a.qsa_decode_stats().sink_tokens == 0);
  CHECK(gpu_a.qsa_decode_stats().local_tokens == 0);

  Qwen4ExpGpuLoadOptions opts_b = opts_a;
  opts_b.expert_cache_bytes = 24ull << 10;  // tiny cap forces LRU misses & evictions across 4x8 experts!
  Qwen4ExpGpuBackend gpu_b(opts_b);
  CHECK(gpu_b.load_stats().all_experts_resident == false);

  const std::vector<std::int32_t> prompt = {2, 5, 9, 13, 17, 21, 25, 29, 3, 7, 11, 15,
                                            19, 23, 27, 31, 4, 8, 12, 16, 20, 24, 28, 6};  // 24 tokens (> budget 16)
  auto sess_a = gpu_a.create_session();
  auto sess_b = gpu_b.create_session();
  auto* gsa = dynamic_cast<Qwen4ExpGpuSession*>(sess_a.get());
  auto* gsb = dynamic_cast<Qwen4ExpGpuSession*>(sess_b.get());
  CHECK(gsa != nullptr && gsb != nullptr);

  std::vector<float> logits_a, logits_b;
  gpu_a.forward_chunk_gpu(*gsa, prompt, true, &logits_a);
  gpu_b.forward_chunk_gpu(*gsb, prompt, true, &logits_b);
  float max_ab = 0.0f;
  for (std::size_t i = 0; i < logits_a.size(); ++i) {
    CHECK(std::isfinite(logits_a[i]) && std::isfinite(logits_b[i]));
    max_ab = std::max(max_ab, std::fabs(logits_a[i] - logits_b[i]));
  }
  CHECK(max_ab < 2e-5f);
  CHECK(gpu_b.expert_cache_stats().misses > 0);

  // 2. Dense toggle-OFF override (qsa_top_k=0) vs Native QSA (K=16) + bitwise toggle-back invariance.
  gpu_a.reset_qsa_decode_stats();
  gpu_a.set_qsa_top_k_override(0);
  gsa->reset();
  std::vector<float> logits_dense_1;
  gpu_a.forward_chunk_gpu(*gsa, prompt, true, &logits_dense_1);
  CHECK(gpu_a.qsa_decode_stats().sparse_decode_steps == 0);

  gpu_a.reset_qsa_decode_stats();
  gpu_a.set_qsa_top_k_override(8);
  gsa->reset();
  std::vector<float> logits_sparse_8;
  gpu_a.forward_chunk_gpu(*gsa, prompt, true, &logits_sparse_8);
  CHECK(gpu_a.qsa_decode_stats().sparse_decode_steps > 0);
  CHECK(gpu_a.qsa_decode_stats().decode_kv_read_fraction() < 0.85);

  gpu_a.set_qsa_top_k_override(0);
  gsa->reset();
  std::vector<float> logits_dense_2;
  gpu_a.forward_chunk_gpu(*gsa, prompt, true, &logits_dense_2);
  CHECK(logits_dense_1 == logits_dense_2);  // Bitwise exact toggle-OFF restoration!
  gpu_a.set_qsa_top_k_override(std::nullopt);

  // 3. Deterministic Widen-on-Fail (8 -> 16 -> dense) + 0 widen fires on unverifiable prompts!
  Sampling greedy{};
  greedy.temperature = 0.0f;
  auto detok = [](std::span<const std::int32_t> toks) {
    std::string s;
    for (std::size_t i = 0; i < toks.size(); ++i) {
      if (i > 0) s += ",";
      s += std::to_string(toks[i]);
    }
    return s;
  };
  int verifier_calls = 0;
  const auto tr_unv = gpu_a.generate_with_qsa_widen(
      prompt, 4, greedy, {}, /*is_verifiable=*/false, detok,
      [&](const std::string&) -> ingine::QsaVerifyOutcome {
        ++verifier_calls;
        return {false, "should_not_run"};
      },
      nullptr, gsa);
  CHECK(verifier_calls == 0);
  CHECK(tr_unv.attempts == 1);
  CHECK(tr_unv.widen_fires == 0);
  CHECK(!tr_unv.committed);

  // Reference standalone dense output for exact bit-match at terminal dense rung!
  gpu_a.set_qsa_top_k_override(0);
  gsa->reset();
  std::vector<std::int32_t> dense_ref_toks;
  {
    std::vector<float> lg;
    gpu_a.forward_chunk_gpu(*gsa, prompt, true, &lg);
    for (int step = 0; step < 4; ++step) {
      const auto tok = static_cast<std::int32_t>(std::distance(lg.begin(), std::max_element(lg.begin(), lg.end())));
      dense_ref_toks.push_back(tok);
      if (step + 1 < 4) lg = gpu_a.forward_token_logits_gpu(*gsa, tok, true);
    }
  }
  const std::string dense_ref_txt = detok(dense_ref_toks);
  gpu_a.set_qsa_top_k_override(std::nullopt);

  int ver_step = 0;
  const auto tr_ver = gpu_a.generate_with_qsa_widen(
      prompt, 4, greedy, {}, /*is_verifiable=*/true, detok,
      [&](const std::string& cand) -> ingine::QsaVerifyOutcome {
        ++ver_step;
        if (ver_step < 3) return {false, "fail_sparse_rung_" + std::to_string(ver_step)};
        return {cand == dense_ref_txt, cand == dense_ref_txt ? "pass_dense" : "mismatch_dense"};
      },
      nullptr, gsa);
  CHECK(tr_ver.attempts == 3);
  CHECK(tr_ver.widen_fires == 2);
  CHECK(tr_ver.committed == true);
  CHECK(tr_ver.used_dense_fallback == true);
  CHECK(tr_ver.final_output == dense_ref_txt);
  CHECK(ingine::verify_qsa_widen_audit_trace(tr_ver).empty());
  const std::uint64_t snap_bytes_short = gpu_a.last_widen_snapshot_device_bytes();
  CHECK(snap_bytes_short > 0);

  // 4. [A1] Zero-KV-Doubling VRAM regression & non-multiple-of-4 boundary test (prefix_len=25 vs prefix_len=1025).
  Qwen4ExpGpuLoadOptions opts_long = opts_a;
  opts_long.max_ctx = 4096;
  opts_long.prefill_chunk = 128;
  Qwen4ExpGpuBackend gpu_long(opts_long);
  auto sess_long_up = gpu_long.create_session();
  auto* gsl = dynamic_cast<Qwen4ExpGpuSession*>(sess_long_up.get());
  CHECK(gsl != nullptr);
  const std::uint64_t kv_bytes_long = gpu_long.session_kv_cache_device_bytes(gsl);
  CHECK(kv_bytes_long >= (1ull << 20));  // > 1 MiB KV cache at max_ctx=4096

  auto make_prompt = [](std::size_t n) {
    std::vector<std::int32_t> p(n);
    for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::int32_t>(2 + ((i * 7 + 3) % 28));
    return p;
  };
  for (std::size_t prompt_len : {std::size_t(26), std::size_t(1026)}) {  // prefix_len=25 & 1025 (both % 4 == 1)
    const auto long_prompt = make_prompt(prompt_len);
    // Standalone dense reference on fresh reset session using identical prefix+last split (no widen retries).
    gpu_long.set_qsa_top_k_override(0);
    gsl->reset();
    std::vector<std::int32_t> ref_toks;
    {
      gpu_long.forward_chunk_gpu(*gsl, std::span<const std::int32_t>(long_prompt).subspan(0, prompt_len - 1), false,
                                 nullptr);
      std::vector<float> lg = gpu_long.forward_token_logits_gpu(*gsl, long_prompt.back(), true);
      for (int step = 0; step < 4; ++step) {
        const auto tok = static_cast<std::int32_t>(std::distance(lg.begin(), std::max_element(lg.begin(), lg.end())));
        ref_toks.push_back(tok);
        if (step + 1 < 4) lg = gpu_long.forward_token_logits_gpu(*gsl, tok, true);
      }
    }
    const std::string ref_txt = detok(ref_toks);
    gpu_long.set_qsa_top_k_override(std::nullopt);

    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::size_t free_before = 0, total_mem = 0;
    CHECK(cudaMemGetInfo(&free_before, &total_mem) == cudaSuccess);
    std::size_t min_free_during = free_before;

    int step_no = 0;
    std::vector<std::int32_t> out_toks;
    ingine::model::GenerateStats out_gs{};
    // Reject all rungs to force full 8 -> 16 -> dense escalation (2 zero-copy restore_snap cycles) without violating
    // the fail-closed tombstone non-resurrection law when an earlier sparse rung already matches dense output.
    const auto tr_long = gpu_long.generate_with_qsa_widen(
        long_prompt, 4, greedy, {}, /*is_verifiable=*/true, detok,
        [&](const std::string&) -> ingine::QsaVerifyOutcome {
          std::size_t f_now = 0, t_now = 0;
          if (cudaMemGetInfo(&f_now, &t_now) == cudaSuccess) {
            min_free_during = std::min(min_free_during, f_now);
          }
          ++step_no;
          return {false, "force_widen_" + std::to_string(step_no)};
        },
        nullptr, gsl, &out_toks, &out_gs);

    CHECK(tr_long.attempts == 3);
    CHECK(tr_long.widen_fires == 2);
    CHECK(tr_long.committed == false);
    CHECK(tr_long.used_dense_fallback == true);
    CHECK(tr_long.final_output == ref_txt);
    CHECK(out_toks == ref_toks);
    CHECK(out_gs.prompt_tokens == static_cast<int>(prompt_len));
    CHECK(out_gs.generated_tokens == 4);
    CHECK(ingine::verify_qsa_widen_audit_trace(tr_long).empty());

    // Zero-KV-doubling invariant: snapshot bytes must be strictly constant across max_ctx=64 (S=24), S=26, S=1026!
    const std::uint64_t snap_bytes = gpu_long.last_widen_snapshot_device_bytes();
    CHECK(snap_bytes == snap_bytes_short);
    CHECK(snap_bytes < kv_bytes_long / 4);
    const std::size_t vram_peak_delta = (free_before > min_free_during) ? (free_before - min_free_during) : 0u;
    // Live CUDA allocator must NOT allocate a second copy of the prefix KV cache!
    const std::uint64_t prefix_kv_bytes = (kv_bytes_long * (prompt_len - 1)) / 4096ull;
    std::printf("  [A1] prompt_len=%zu snap=%llu B prefix_kv=%llu B kv_total=%llu B vram_peak_delta=%zu B\n", prompt_len,
                static_cast<unsigned long long>(snap_bytes), static_cast<unsigned long long>(prefix_kv_bytes),
                static_cast<unsigned long long>(kv_bytes_long), vram_peak_delta);
    if (prompt_len >= 1026) {
      CHECK(snap_bytes < prefix_kv_bytes);
      CHECK(vram_peak_delta < kv_bytes_long);
    }

    // Honest deterministic verifier matching standalone dense output commits cleanly with valid hash chain.
    std::vector<std::int32_t> commit_toks;
    const auto tr_commit = gpu_long.generate_with_qsa_widen(
        long_prompt, 4, greedy, {}, /*is_verifiable=*/true, detok,
        [&](const std::string& cand) -> ingine::QsaVerifyOutcome {
          return {cand == ref_txt, cand == ref_txt ? "exact_match_dense" : "mismatch_sparse"};
        },
        nullptr, gsl, &commit_toks, nullptr);
    CHECK(tr_commit.committed == true);
    CHECK(tr_commit.final_output == ref_txt);
    CHECK(commit_toks == ref_toks);
    CHECK(ingine::verify_qsa_widen_audit_trace(tr_commit).empty());
    CHECK(gpu_long.last_widen_snapshot_device_bytes() == snap_bytes_short);
  }

  std::printf(
      "PASS test_hf_qwen4_moe_fp8_ple_qsa_widen_e2e (Mode A/B FP8 max_diff=%.2e, mmap PLE, Widen 8->16->dense exact, "
      "zero-KV-copy snap=%llu B vs kv=%llu B)\n",
      max_ab, static_cast<unsigned long long>(snap_bytes_short), static_cast<unsigned long long>(kv_bytes_long));
}

void test_gdn_tc_prefill_and_session_lifetime_e2e() {
  TempDir td("gdn_tc_e2e");
  write_random_synthetic_qwen4exp_shards(td.path, /*n_layers=*/2, 0, 0, 1, /*ple_layer=*/0, /*ssm_head_dim=*/128);

  Qwen4ExpGpuLoadOptions opts;
  opts.model_dir = td.path;
  opts.max_ctx = 128;
  opts.prefill_chunk = 128;
  opts.kv_bf16 = false;

  std::vector<std::int32_t> prompt(80);
  for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<std::int32_t>((i * 5 + 1) % 24);

  std::vector<float> logits_tc_on, logits_tc_off, logits_step;
  {
    Qwen4ExpGpuBackend gpu(opts);
    auto s1 = gpu.create_session();
    auto s2 = gpu.create_session();
    auto s3 = gpu.create_session();
    auto* g1 = dynamic_cast<Qwen4ExpGpuSession*>(s1.get());
    auto* g2 = dynamic_cast<Qwen4ExpGpuSession*>(s2.get());
    auto* g3 = dynamic_cast<Qwen4ExpGpuSession*>(s3.get());
    CHECK(g1 != nullptr && g2 != nullptr && g3 != nullptr);

    const bool tc_supported = gdn_tc_prefill_supported_cuda();

    std::uint64_t tc_on_launches = 0, tc_off_launches = 0;
    {
      ScopedEnv env_on("INGINE_QWEN4EXP_GDN_TC", "1");
      const std::uint64_t b0 = gdn_tc_prefill_launch_count_cuda();
      gpu.forward_chunk_gpu(*g1, std::span<const std::int32_t>(prompt).subspan(0, prompt.size() - 1), false, nullptr);
      tc_on_launches = gdn_tc_prefill_launch_count_cuda() - b0;
      logits_tc_on = gpu.forward_token_logits_gpu(*g1, prompt.back(), true);
    }
    {
      ScopedEnv env_off("INGINE_QWEN4EXP_GDN_TC", "0");
      const std::uint64_t b0 = gdn_tc_prefill_launch_count_cuda();
      gpu.forward_chunk_gpu(*g2, std::span<const std::int32_t>(prompt).subspan(0, prompt.size() - 1), false, nullptr);
      tc_off_launches = gdn_tc_prefill_launch_count_cuda() - b0;
      logits_tc_off = gpu.forward_token_logits_gpu(*g2, prompt.back(), true);
    }
    for (std::size_t i = 0; i + 1 < prompt.size(); ++i) {
      (void)gpu.forward_token_logits_gpu(*g3, prompt[i], false);
    }
    logits_step = gpu.forward_token_logits_gpu(*g3, prompt.back(), true);

    const float diff_off = max_abs_checked(logits_step, logits_tc_off, 24u);
    const float diff_on = max_abs_checked(logits_step, logits_tc_on, 24u);
    std::printf("  GDN TC E2E (hd=128, m=80, tc_on=%llu, tc_off=%llu): tc_off_vs_step=%.3e tc_on_vs_step=%.3e\n",
                static_cast<unsigned long long>(tc_on_launches), static_cast<unsigned long long>(tc_off_launches),
                diff_off, diff_on);
    CHECK(tc_off_launches == 0u);
    if (tc_supported) {
      CHECK(tc_on_launches > 0u);
    } else {
      CHECK(tc_on_launches == 0u);
    }
    CHECK(diff_off < 1e-3f);
    CHECK(diff_on < 5e-2f);
  }

  // Verify (1) live-backend session teardown drains an in-flight async snapshot via ~Qwen4ExpGpuSession()'s
  // per-stage event before member DevBufs are destroyed, (2) taking >= 5 snapshots exercises ring eviction
  // (kMaxRecurrentSnaps == 4) and exact truncate-and-restore parity, and (3) destroying a session AFTER its
  // backend is destroyed does not UAF.
  {
    Qwen4ExpGpuBackend gpu_snap(opts);
    // (1) Live-backend immediate teardown right after async snapshot enqueue.
    {
      auto live_sess = gpu_snap.create_session();
      auto* gl = dynamic_cast<Qwen4ExpGpuSession*>(live_sess.get());
      CHECK(gl != nullptr);
      gpu_snap.forward_chunk_gpu(*gl, std::span<const std::int32_t>(prompt).subspan(0, 16), false, nullptr);
      gl->save_recurrent_snapshot();
    }

    // (2) 5 snapshots at distinct token counts (4, 8, 12, 16, 20) -> evicts oldest (4), then truncate to 12.
    auto ring_sess = gpu_snap.create_session();
    auto ref_sess = gpu_snap.create_session();
    auto* gr = dynamic_cast<Qwen4ExpGpuSession*>(ring_sess.get());
    auto* gref = dynamic_cast<Qwen4ExpGpuSession*>(ref_sess.get());
    CHECK(gr != nullptr && gref != nullptr);
    for (std::size_t step = 0; step < 5; ++step) {
      gpu_snap.forward_chunk_gpu(*gr, std::span<const std::int32_t>(prompt).subspan(step * 4, 4), false, nullptr);
      gr->save_recurrent_snapshot();
    }
    gr->truncate(12);
    const auto logits_restored = gpu_snap.forward_token_logits_gpu(*gr, prompt[12], true);
    gpu_snap.forward_chunk_gpu(*gref, std::span<const std::int32_t>(prompt).subspan(0, 12), false, nullptr);
    const auto logits_ref = gpu_snap.forward_token_logits_gpu(*gref, prompt[12], true);
    const float snap_diff = max_abs_checked(logits_ref, logits_restored, 24u);
    std::printf("  Async snapshot eviction + truncate(12) parity: max_diff=%.3e\n", snap_diff);
    CHECK(snap_diff < 1e-4f);
  }
  {
    // (3) Outliving session teardown after backend destruction (no owner_ UAF).
    std::unique_ptr<ingine::model::BackendSession> outliving_sess;
    {
      Qwen4ExpGpuBackend gpu_tmp(opts);
      outliving_sess = gpu_tmp.create_session();
      auto* gs = dynamic_cast<Qwen4ExpGpuSession*>(outliving_sess.get());
      CHECK(gs != nullptr);
      gpu_tmp.forward_chunk_gpu(*gs, std::span<const std::int32_t>(prompt).subspan(0, 16), false, nullptr);
      gs->save_recurrent_snapshot();
    }
    outliving_sess.reset();
  }
  std::printf("PASS test_gdn_tc_prefill_and_session_lifetime_e2e\n");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("skip: no CUDA device available\n");
    return 77;
  }
  const bool real_only = std::getenv("INGINE_QWEN4EXP_REAL_ONLY") != nullptr;
  if (!real_only) {
    test_synthetic_gpu_vs_cpu_and_tiered_cache();
    test_synthetic_elastic_all_resident_vs_tiered_cache();
    test_chunked_prefill_parity();
    test_pp4_mixed_vram_and_selective_p2p_guard();
    test_qwen4exp_loop_ready_taps_and_parking();
    test_ple_interleaved_prefetch_and_cache_budget_gpu();
    test_qwen4exp_fused_rings_and_pooled_qsa_e2e_parity();
    test_qwen4exp_kv_q4_and_state_accounting_e2e();
    test_hf_qwen4_moe_fp8_ple_qsa_widen_e2e();
    test_gdn_tc_prefill_and_session_lifetime_e2e();
  }
  test_real_gguf_if_configured();
  std::printf("qwen4exp_gpu_e2e: PASS\n");
  return 0;
}
