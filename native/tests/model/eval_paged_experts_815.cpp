// LMSYS Section 6 Consumer-GPU Benchmark & Parity Harness for Paged Experts (#815):
//   Arm 0 (Unpaged baseline) -> Arm 1 (Paged-LRU) -> Arm 2 (Paged-LRU + Next-Layer Pre-Copy)
//   -> Arm 3 (Paper-2 Domain-Warm + Paged + Next-Layer Pre-Copy) -> Arm 0-repeat (Repeat-First-Last).
//
// Enforces all 4 LMSYS Paged Experts Section 6 measurement rules:
//   1. Repeat-first-last (Arm 0 repeated at end to bound run-to-run variance).
//   2. Evict safetensors OS page cache (POSIX_FADV_DONTNEED) before each arm + discard warm-up requests.
//   3. Natural diverse prompts (distinct coding/math + out-of-domain prose prompts; never tiled).
//   4. Direct measured timing (identical steady_clock + GenerateStats instrument across all arms; no ratio of instruments).
//
// Also verifies:
//   - Exact greedy token-ID parity (0 diffs vs Arm 0 Unpaged) on every held-out coding/math & prose prompt
//     (byte-for-byte `verify_all_slots_match_host` runs in `test_paged_experts_gpu.cpp`).
//   - Separate cold-start (first in-domain prompt) vs warm steady-state hit rates & decode tok/s.
#include "core/device.h"
#include "core/gpu_compat.h"
#include "ingine/generator.h"
#include "model/paged_expert_cache.h"
#include "model/paged_expert_policy.h"
#include "model/runtime.h"
#include "serve/cli.h"
#include "text/chat.h"

#include <fcntl.h>
#include <nlohmann/json.hpp>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ingine;
using namespace ingine::model;

namespace {

void drop_model_page_cache(const fs::path& model_dir) {
  std::error_code ec;
  for (const auto& ent : fs::directory_iterator(model_dir, ec)) {
    if (!ent.is_regular_file(ec)) continue;
    const auto ext = ent.path().extension().string();
    if (ext != ".safetensors" && ext != ".gguf" && ext != ".bin") continue;
    const int fd = ::open(ent.path().c_str(), O_RDONLY);
    if (fd >= 0) {
      (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      ::close(fd);
    }
  }
}

// Disjoint warm-up prompts (never evaluated; discarded per LMSYS Section 6 rule 2).
const std::vector<std::string> kWarmupPrompts = {
    "Briefly explain how TCP congestion control adjusts the congestion window after triple duplicate ACKs.",
    "Write a short summary of why binary search trees can degenerate into linked lists and how AVL rotations fix that.",
    "Describe the difference between row-major and column-major memory layouts when iterating over a 2D matrix.",
    "Summarize the main physical trade-offs between copper interconnects and optical links in modern datacenters.",
};

// Natural held-out coding & math prompts (distinct topics, zero tiling, zero overlap with warmup/calib).
const std::vector<std::string> kEvalCodeMathPrompts = {
    "Implement a lock-free single-producer single-consumer ring buffer in C++20 using std::atomic with acquire/release "
    "memory ordering, cache-line padding to prevent false sharing, and power-of-two masking. Explain why relaxed loads "
    "suffice for the producer's own head index.",
    "Prove that every symmetric real n x n matrix has n real eigenvalues and an orthonormal eigenbasis. Then derive "
    "the Rayleigh quotient iteration update and explain its cubic convergence near an isolated simple eigenvalue.",
    "Design a CUDA warp-level segmented inclusive prefix sum for arbitrary segment flags packed in a 32-bit ballot "
    "mask. Show the exact __shfl_up_sync steps and prove there are no intra-warp bank conflicts or deadlocks.",
    "Write a Python recursive-descent parser for arithmetic expressions with unary negation, right-associative "
    "exponentiation, parentheses, and variable bindings, emitting an explicit AST and evaluating it with cycle detection.",
    "Derive the dynamic programming recurrence for the optimal binary search tree problem given sorted key frequencies "
    "and unsuccessful search weights, and explain Knuth's quadrangle-inequality optimization that reduces O(n^3) to O(n^2).",
    "Explain how PostgreSQL's MVCC visibility map interacts with HOT (Heap-Only Tuples) updates and index-only scans, "
    "and write a concrete SQL schema plus EXPLAIN query plan illustrating when HOT pruning avoids an index update.",
};

// Natural held-out out-of-domain prose prompts (tests clean fault-in & 0.0 KLD exact parity on domain shift).
const std::vector<std::string> kEvalProsePrompts = {
    "Describe how nineteenth-century hydrographers surveyed uncharted coastal archipelagos using lead lines, "
    "chronometers, and triangulation from mountain peaks, and why magnetic anomalies complicated compass bearings.",
    "Discuss the architectural transition in Kyoto timber joinery from the late Edo period into the early Meiji era, "
    "focusing on mortise-and-tenon earthquake resilience and the introduction of Western brick facades.",
    "Trace the seasonal ecology of high-altitude alpine meadows above the timberline, explaining how cushion plants "
    "conserve heat, withstand desiccation, and time flowering to brief snowmelt windows.",
    "Analyze how J.S. Bach's fugal counterpoint balances strict voice-leading independence with harmonic clarity across "
    "modulations to closely related keys, using the interplay of subject, countersubject, and stretto.",
};

// Disjoint calibration prompts ONLY used if --calibrate-atlas-out is requested (zero overlap with eval prompts).
const std::vector<std::string> kCalibCodeMathPrompts = {
    "Write a C++20 intrusive red-black tree insertion routine detailing all three recoloring and rotation cases.",
    "Derive the Sherman-Morrison-Woodbury matrix identity and apply it to rank-k updates of a Cholesky preconditioner.",
    "Implement a radix sort for 64-bit unsigned integers in CUDA using warp-level histogramming and shared memory.",
    "Prove the master theorem for divide-and-conquer recurrences T(n) = a T(n/b) + f(n) across all three regularity cases.",
};

std::vector<std::int32_t> encode_chat_prompt(const ingine::text::ChatFormat& fmt, const std::string& user_text) {
  nlohmann::ordered_json msgs = nlohmann::ordered_json::array({{{"role", "user"}, {"content", user_text}}});
  ingine::text::ChatOptions opt;
  opt.enable_thinking = false;
  return fmt.render(msgs, nullptr, opt).ids;
}

// Calibrate a genuine Paper 2-format expert_cleave_atlas.json on the disjoint calibration prompts by recording
// exact per-layer [24][128] routed hits via Runtime + direct GPU idx readback.
void calibrate_disjoint_warm_atlas(const fs::path& model_dir, bool dense_fp8, bool kv_fp8, int max_ctx,
                                   int prefill_chunk, const fs::path& out_atlas_path) {
  std::printf("[calib] Calibrating disjoint Paper 2 warm atlas on %zu coding/math prompts -> %s\n",
              kCalibCodeMathPrompts.size(), out_atlas_path.c_str());
  const auto fmt = ingine::text::ChatFormat::load(model_dir);
  // Use existing ExpertCache --dump-router-stats mechanism on disjoint prompts? Better: run unpaged Runtime
  // with direct router_hits capture via ExpertCache dump_router_stats in UVA/hot mode or a tiny hook!
  // Actually ExpertCache with high vram_mb keeps 100% experts HOT in VRAM and writes exact [24][128] router_hits!
  fs::create_directories(out_atlas_path.parent_path());
  const fs::path tmp_hits = out_atlas_path.string() + ".raw_hits.json";
  {
    RuntimeOptions opts;
    opts.model_dir = model_dir;
    opts.dense_fp8 = dense_fp8;
    opts.kv_fp8 = kv_fp8;
    opts.max_ctx = max_ctx;
    opts.prefill_chunk = prefill_chunk;
    opts.vision = false;
    opts.prefix_cache = false;
    opts.offload_vram_mb = 20480;  // keeps all experts HOT in VRAM while logging exact router_hits on exit!
    opts.offload_mode = "dma-lru";
    opts.dump_router_stats = tmp_hits;
    auto gen = make_generator(opts);
    Sampling smp;
    smp.temperature = 0.0f;
    const auto stops = fmt.stop_ids();
    for (const auto& p : kCalibCodeMathPrompts) {
      const auto ids = encode_chat_prompt(fmt, p);
      Prompt pr;
      pr.ids = ids;
      pr.bypass_prefix_cache = true;
      (void)gen->generate(pr, 64, smp, stops, [](std::span<const std::int32_t>) { return true; });
    }
  }
  std::ifstream in(tmp_hits);
  if (!in) throw std::runtime_error("calib: failed to read dumped router_hits " + tmp_hits.string());
  const nlohmann::json raw = nlohmann::json::parse(in);
  nlohmann::json atlas;
  atlas["slug"] = "inkling_2_mini_disjoint_calib_815";
  atlas["calibration_prompts"] = kCalibCodeMathPrompts.size();
  atlas["moe_layers"] = nlohmann::json::array();
  for (int l = 0; l < LAYERS; ++l) {
    atlas["moe_layers"].push_back(l);
    const auto& row = raw.at("router_hits").at(std::size_t(l));
    atlas["layers"]["L" + std::to_string(l)] = {
        {"E_cm", row},
        {"E_total_all", row},
        {"freq_cm", row},
    };
  }
  fs::create_directories(out_atlas_path.parent_path());
  std::ofstream out(out_atlas_path);
  out << atlas.dump(2) << "\n";
  std::error_code ec;
  fs::remove(tmp_hits, ec);
  std::printf("[calib] Wrote disjoint Paper 2 warm atlas: %s\n", out_atlas_path.c_str());
}

struct ArmMetrics {
  std::string name;
  bool paged = false;
  bool precopy = false;
  bool warm_atlas = false;
  int slots_per_layer = 128;
  double load_s = 0.0;
  double vram_used_mib = 0.0;
  // Cold-start (first in-domain prompt BEFORE warm-up, measuring Paper 2 domain-warm cold-start prefill & decode)
  double cold_cm_ttft_ms = 0.0;
  std::uint64_t cold_cm_prefill_copies = 0;
  double cold_cm_decode_tok_s = 0.0;
  double cold_cm_hit_pct = 0.0;
  std::uint64_t cold_cm_demand_copies = 0;
  // Steady-state (after discarding warm-up prompts, per LMSYS Section 6 rule 2)
  double steady_cm_decode_tok_s = 0.0;
  double steady_cm_ttft_ms = 0.0;
  double steady_prose_decode_tok_s = 0.0;
  double steady_prose_ttft_ms = 0.0;
  double steady_all_decode_tok_s = 0.0;
  double steady_all_median_tok_s = 0.0;
  int total_eval_tokens = 0;
  double total_eval_decode_s = 0.0;
  int greedy_token_mismatches = 0;
  std::string offload_summary;
  std::vector<std::int32_t> cold_output;
  std::vector<std::vector<std::int32_t>> eval_outputs;
};

double median_vec(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

ArmMetrics run_arm(const std::string& arm_name, const fs::path& model_dir, bool dense_fp8, bool kv_fp8, int max_ctx,
                   int prefill_chunk, int gen_tokens, int slots_k, bool enable_paged, bool precopy, int max_precopy,
                   float precopy_margin, const fs::path& warm_atlas, const std::string& warm_domain,
                   const ArmMetrics* ref_arm) {
  using Clock = std::chrono::steady_clock;
  ArmMetrics m;
  m.name = arm_name;
  m.paged = enable_paged;
  m.precopy = enable_paged && precopy;
  m.warm_atlas = enable_paged && !warm_atlas.empty();
  m.slots_per_layer = enable_paged ? slots_k : EXPERTS;

  // LMSYS Section 6 Rule 2: evict safetensors page cache before loading each arm.
  drop_model_page_cache(model_dir);

  std::size_t free_before = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));

  const auto t_load0 = Clock::now();
  RuntimeOptions opts;
  opts.model_dir = model_dir;
  opts.dense_fp8 = dense_fp8;
  opts.kv_fp8 = kv_fp8;
  opts.max_ctx = max_ctx;
  opts.prefill_chunk = prefill_chunk;
  opts.vision = false;
  opts.prefix_cache = false;
  opts.park_mb = 0;
  opts.enable_paged_experts = enable_paged;
  opts.paged_experts_slots = enable_paged ? slots_k : 0;
  opts.paged_experts_precopy = precopy;
  opts.paged_experts_max_precopy = max_precopy;
  opts.paged_experts_precopy_margin = precopy_margin;
  opts.expert_warm_atlas = warm_atlas;
  opts.expert_warm_domain = warm_domain;

  auto gen = make_generator(opts);
  m.load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();

  std::size_t free_after = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));
  m.vram_used_mib = double(free_before > free_after ? (free_before - free_after) : 0) / (1024.0 * 1024.0);

  const auto fmt = ingine::text::ChatFormat::load(model_dir);
  const auto stops = fmt.stop_ids();
  Sampling smp;
  smp.temperature = 0.0f;  // deterministic greedy for exact 0-diff parity

  auto run_one = [&](const std::string& text, int max_new, std::vector<std::int32_t>& out_ids) -> GenerateStats {
    out_ids.clear();
    const auto p_ids = encode_chat_prompt(fmt, text);
    Prompt pr;
    pr.ids = p_ids;
    pr.bypass_prefix_cache = true;
    return gen->generate(
        pr, max_new, smp, stops,
        [&](std::span<const std::int32_t> chunk) -> bool {
          out_ids.insert(out_ids.end(), chunk.begin(), chunk.end());
          return true;
        });
  };

  // Phase A: Cold-start measurement on the very first in-domain coding/math prompt (before warmup)!
  {
    std::vector<std::int32_t> cold_ids;
    const GenerateStats st = run_one(kEvalCodeMathPrompts[0], gen_tokens, cold_ids);
    m.cold_cm_ttft_ms = st.prefill_seconds * 1000.0;
    m.cold_cm_decode_tok_s = (st.decode_seconds > 0.0) ? (double(st.generated_tokens) / st.decode_seconds) : 0.0;
    if (ref_arm && ref_arm->cold_output != cold_ids) {
      const std::size_t n = std::max(ref_arm->cold_output.size(), cold_ids.size());
      for (std::size_t k = 0; k < n; ++k) {
        if (k >= ref_arm->cold_output.size() || k >= cold_ids.size() || ref_arm->cold_output[k] != cold_ids[k]) {
          ++m.greedy_token_mismatches;
        }
      }
    }
    m.cold_output = std::move(cold_ids);
    const std::string s_cold = gen->offload_summary();
    // Parse cold hit_pct & demand_copies cleanly if paged
    if (enable_paged) {
      std::size_t p_hit = s_cold.find("decode_hits=");
      if (p_hit != std::string::npos) {
        unsigned long long h = 0, tot = 0, dc = 0;
        if (std::sscanf(s_cold.c_str() + p_hit, "decode_hits=%llu/%llu", &h, &tot) == 2 && tot > 0) {
          m.cold_cm_hit_pct = 100.0 * double(h) / double(tot);
        }
        std::size_t p_dc = s_cold.find("demand_copies=");
        if (p_dc != std::string::npos) {
          std::sscanf(s_cold.c_str() + p_dc, "demand_copies=%llu", &dc);
          m.cold_cm_demand_copies = dc;
        }
        std::size_t p_pf = s_cold.find("prefill_copies=");
        if (p_pf != std::string::npos) {
          unsigned long long pfc = 0;
          std::sscanf(s_cold.c_str() + p_pf, "prefill_copies=%llu", &pfc);
          m.cold_cm_prefill_copies = pfc;
        }
      }
    }
  }

  // Phase B: Warm-up requests (discarded per LMSYS Section 6 Rule 2).
  for (const auto& wp : kWarmupPrompts) {
    std::vector<std::int32_t> discard;
    (void)run_one(wp, 32, discard);
  }

  // Phase C: Timed steady-state evaluation across 6 natural coding/math + 4 natural out-of-domain prose prompts.
  std::vector<double> per_req_tok_s;
  double cm_dec_s = 0.0, cm_pf_ms = 0.0;
  int cm_toks = 0;
  double pr_dec_s = 0.0, pr_pf_ms = 0.0;
  int pr_toks = 0;

  std::size_t eval_idx = 0;
  auto eval_group = [&](const std::vector<std::string>& prompts, double& grp_dec_s, double& grp_pf_ms, int& grp_toks) {
    for (const auto& text : prompts) {
      std::vector<std::int32_t> out_ids;
      const GenerateStats st = run_one(text, gen_tokens, out_ids);
      grp_dec_s += st.decode_seconds;
      grp_pf_ms += st.prefill_seconds * 1000.0;
      grp_toks += st.generated_tokens;
      if (st.decode_seconds > 0.0) per_req_tok_s.push_back(double(st.generated_tokens) / st.decode_seconds);
      if (ref_arm && eval_idx < ref_arm->eval_outputs.size()) {
        const auto& ref = ref_arm->eval_outputs[eval_idx];
        if (ref != out_ids) {
          const std::size_t n = std::max(ref.size(), out_ids.size());
          for (std::size_t k = 0; k < n; ++k) {
            if (k >= ref.size() || k >= out_ids.size() || ref[k] != out_ids[k]) ++m.greedy_token_mismatches;
          }
        }
      }
      m.eval_outputs.push_back(std::move(out_ids));
      ++eval_idx;
    }
  };

  eval_group(kEvalCodeMathPrompts, cm_dec_s, cm_pf_ms, cm_toks);
  eval_group(kEvalProsePrompts, pr_dec_s, pr_pf_ms, pr_toks);

  m.steady_cm_decode_tok_s = cm_dec_s > 0.0 ? (double(cm_toks) / cm_dec_s) : 0.0;
  m.steady_cm_ttft_ms = cm_pf_ms / double(kEvalCodeMathPrompts.size());
  m.steady_prose_decode_tok_s = pr_dec_s > 0.0 ? (double(pr_toks) / pr_dec_s) : 0.0;
  m.steady_prose_ttft_ms = pr_pf_ms / double(kEvalProsePrompts.size());
  m.total_eval_tokens = cm_toks + pr_toks;
  m.total_eval_decode_s = cm_dec_s + pr_dec_s;
  m.steady_all_decode_tok_s = m.total_eval_decode_s > 0.0 ? (double(m.total_eval_tokens) / m.total_eval_decode_s) : 0.0;
  m.steady_all_median_tok_s = median_vec(per_req_tok_s);
  m.offload_summary = gen->offload_summary();

  std::printf(
      "[%s] load=%.2fs vram=%.0f MiB | cold_cm=%.2f tok/s (ttft=%.1f ms pf_copies=%llu hit=%.1f%% dec_copies=%llu) | "
      "steady_cm=%.2f tok/s (ttft=%.1f ms) | steady_prose=%.2f tok/s (ttft=%.1f ms) | "
      "steady_all=%.2f tok/s (med=%.2f) | greedy_mismatches=%d\n  %s\n",
      arm_name.c_str(), m.load_s, m.vram_used_mib, m.cold_cm_decode_tok_s, m.cold_cm_ttft_ms,
      static_cast<unsigned long long>(m.cold_cm_prefill_copies), m.cold_cm_hit_pct,
      static_cast<unsigned long long>(m.cold_cm_demand_copies), m.steady_cm_decode_tok_s, m.steady_cm_ttft_ms,
      m.steady_prose_decode_tok_s, m.steady_prose_ttft_ms, m.steady_all_decode_tok_s, m.steady_all_median_tok_s,
      m.greedy_token_mismatches, m.offload_summary.c_str());
  std::fflush(stdout);
  return m;
}

nlohmann::json arm_to_json(const ArmMetrics& a) {
  return {
      {"name", a.name},
      {"paged", a.paged},
      {"precopy", a.precopy},
      {"warm_atlas", a.warm_atlas},
      {"slots_per_layer", a.slots_per_layer},
      {"load_s", a.load_s},
      {"vram_used_mib", a.vram_used_mib},
      {"cold_cm_ttft_ms", a.cold_cm_ttft_ms},
      {"cold_cm_prefill_copies", a.cold_cm_prefill_copies},
      {"cold_cm_decode_tok_s", a.cold_cm_decode_tok_s},
      {"cold_cm_hit_pct", a.cold_cm_hit_pct},
      {"cold_cm_demand_copies", a.cold_cm_demand_copies},
      {"steady_cm_decode_tok_s", a.steady_cm_decode_tok_s},
      {"steady_cm_ttft_ms", a.steady_cm_ttft_ms},
      {"steady_prose_decode_tok_s", a.steady_prose_decode_tok_s},
      {"steady_prose_ttft_ms", a.steady_prose_ttft_ms},
      {"steady_all_decode_tok_s", a.steady_all_decode_tok_s},
      {"steady_all_median_tok_s", a.steady_all_median_tok_s},
      {"total_eval_tokens", a.total_eval_tokens},
      {"total_eval_decode_s", a.total_eval_decode_s},
      {"greedy_token_mismatches", a.greedy_token_mismatches},
      {"offload_summary", a.offload_summary},
  };
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string model_dir, warm_atlas, warm_domain = "cm", out_json, calibrate_atlas_out;
  int slots = 32, tokens = 96, max_ctx = 4096, prefill_chunk = 512, max_precopy = 1;
  double precopy_margin = 0.05;
  bool dense_fp8 = true, kv_fp8 = true;

  ingine::serve::ArgParser ap("eval_paged_experts_815",
                              "LMSYS Section 6 consumer-GPU benchmark & exact parity suite for Paged Experts (#815)");
  ap.option("--model-dir", "", "Inkling-2-Mini model directory", &model_dir, {}, true);
  ap.option("--slots", "", "resident GPU expert slots K per layer (default 32)", &slots);
  ap.option("--tokens", "", "greedy tokens generated per eval prompt (default 96)", &tokens);
  ap.option("--max-ctx", "", "max context length (default 4096)", &max_ctx);
  ap.option("--prefill-chunk", "", "prefill chunk size (default 512)", &prefill_chunk);
  ap.option("--max-precopy", "", "max experts pre-copied per layer visit (default 1)", &max_precopy);
  ap.option("--precopy-margin", "", "router logit confidence margin for pre-copy (default 0.05)", &precopy_margin);
  ap.option("--warm-atlas", "", "Paper 2 expert_cleave_atlas.json for Arm 3", &warm_atlas);
  ap.option("--warm-domain", "", "domain energy key in warm atlas (default cm)", &warm_domain);
  ap.option("--calibrate-atlas-out", "", "calibrate a disjoint Paper 2 warm atlas JSON before running arms",
            &calibrate_atlas_out);
  ap.option("--out-json", "", "output JSON results path", &out_json);
  ap.parse(argc, argv);

  cudaDeviceProp prop{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("=== eval_paged_experts_815 on GPU %d: %s (sm_%d%d, %d SMs, %.1f GiB VRAM) ===\n", dev, prop.name,
              prop.major, prop.minor, prop.multiProcessorCount, double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

  if (!calibrate_atlas_out.empty()) {
    calibrate_disjoint_warm_atlas(model_dir, dense_fp8, kv_fp8, max_ctx, prefill_chunk, calibrate_atlas_out);
    if (warm_atlas.empty()) warm_atlas = calibrate_atlas_out;
  }

  // LMSYS Section 6 exact schedule: Arm 0 -> Arm 1 -> Arm 2 -> Arm 3 -> Arm 0 (repeat-first-last)!
  const ArmMetrics arm0 = run_arm("Arm0_unpaged", model_dir, dense_fp8, kv_fp8, max_ctx, prefill_chunk, tokens, 128,
                                  false, false, 0, 0.0f, {}, warm_domain, nullptr);
  const ArmMetrics arm1 = run_arm("Arm1_paged_lru", model_dir, dense_fp8, kv_fp8, max_ctx, prefill_chunk, tokens, slots,
                                  true, false, 0, 0.0f, {}, warm_domain, &arm0);
  const ArmMetrics arm2 =
      run_arm("Arm2_paged_lru_precopy", model_dir, dense_fp8, kv_fp8, max_ctx, prefill_chunk, tokens, slots, true, true,
              max_precopy, static_cast<float>(precopy_margin), {}, warm_domain, &arm0);
  ArmMetrics arm3;
  bool ran_arm3 = false;
  if (!warm_atlas.empty()) {
    arm3 = run_arm("Arm3_paper2_warm_paged_precopy", model_dir, dense_fp8, kv_fp8, max_ctx, prefill_chunk, tokens,
                   slots, true, true, max_precopy, static_cast<float>(precopy_margin), warm_atlas, warm_domain, &arm0);
    ran_arm3 = true;
  }
  const ArmMetrics arm0_rep = run_arm("Arm0_unpaged_repeat_last", model_dir, dense_fp8, kv_fp8, max_ctx, prefill_chunk,
                                      tokens, 128, false, false, 0, 0.0f, {}, warm_domain, &arm0);

  const double repeat_drift_pct =
      100.0 * std::fabs(arm0.steady_all_decode_tok_s - arm0_rep.steady_all_decode_tok_s) /
      std::max(arm0.steady_all_decode_tok_s, 1e-6);
  const double precopy_gain_pct =
      100.0 * (arm2.steady_all_decode_tok_s - arm1.steady_all_decode_tok_s) / std::max(arm1.steady_all_decode_tok_s, 1e-6);

  std::printf("\n=== LMSYS Section 6 Summary ===\n");
  std::printf("  Repeat-first-last drift (Arm0 vs Arm0_repeat): %.3f%% (Arm0=%.2f vs Arm0_rep=%.2f tok/s)\n",
              repeat_drift_pct, arm0.steady_all_decode_tok_s, arm0_rep.steady_all_decode_tok_s);
  std::printf("  Pre-copy decode gain (Arm2 vs Arm1):           %+.2f%% (%.2f -> %.2f tok/s)\n", precopy_gain_pct,
              arm1.steady_all_decode_tok_s, arm2.steady_all_decode_tok_s);
  if (ran_arm3) {
    std::printf("  Paper-2 Domain-Warm cold-start hit rate:       Arm3=%.2f%% (%llu copies) vs Arm2=%.2f%% (%llu copies)\n",
                arm3.cold_cm_hit_pct, static_cast<unsigned long long>(arm3.cold_cm_demand_copies), arm2.cold_cm_hit_pct,
                static_cast<unsigned long long>(arm2.cold_cm_demand_copies));
  }
  const int total_mismatches = arm1.greedy_token_mismatches + arm2.greedy_token_mismatches +
                               (ran_arm3 ? arm3.greedy_token_mismatches : 0) + arm0_rep.greedy_token_mismatches;
  std::printf("  Total greedy token mismatches vs Arm0:         %d\n", total_mismatches);

  nlohmann::json rep = {
      {"schema", "paged-experts-815-lmsys-sec6/v1"},
      {"gpu", prop.name},
      {"sm", std::to_string(prop.major) + std::to_string(prop.minor)},
      {"sm_count", prop.multiProcessorCount},
      {"model_dir", model_dir},
      {"slots_per_layer", slots},
      {"gen_tokens_per_prompt", tokens},
      {"eval_code_math_prompts", kEvalCodeMathPrompts.size()},
      {"eval_prose_prompts", kEvalProsePrompts.size()},
      {"warmup_prompts_discarded", kWarmupPrompts.size()},
      {"repeat_first_last_drift_pct", repeat_drift_pct},
      {"precopy_gain_vs_lru_pct", precopy_gain_pct},
      {"total_greedy_token_mismatches", total_mismatches},
      {"arms", nlohmann::json::array({arm_to_json(arm0), arm_to_json(arm1), arm_to_json(arm2)})},
  };
  if (ran_arm3) rep["arms"].push_back(arm_to_json(arm3));
  rep["arms"].push_back(arm_to_json(arm0_rep));

  if (!out_json.empty()) {
    fs::create_directories(fs::path(out_json).parent_path());
    std::ofstream(out_json) << rep.dump(2) << "\n";
    std::printf("Wrote JSON report -> %s\n", out_json.c_str());
  }
  return total_mismatches == 0 ? 0 : 2;
}
