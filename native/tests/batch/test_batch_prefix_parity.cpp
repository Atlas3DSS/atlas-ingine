// GPU end-to-end parity & edge-case test for Stage 2 (#825) batched (B>1) prefix checkpoint/restore:
// Compares cache-off (prefix_cache=false) vs cache-on (prefix_cache=true) at identical checkpoint, build,
// GPU, batch shape, and matched prefill chunk boundaries across:
//   1. Exact identical prompt hit (L == n -> Reuse::PagedPrefix, zero prefill compute).
//   2. Arbitrary-tail & page-boundary restoration (63->64, 64->65, 65->129, 128->129): whole 16-token
//      continuation compared against cold execution with IDENTICAL prefill split (prefill_chunk = 63, 64, 65),
//      plus preserved original 512-chunk unsplit diagnostic ("alpha beta gamma ...").
//   3. Mid-prefill verified root_prefix_tokens snapshot + concurrent B=4 forks sharing committed pages.
//   4. Sliding-ring wraparound (>1024 tokens: 1088-token prefix + 40-token suffix) with matched 1128-token
//      cold vs warm prefill timing and CUDA-event GPU restore_seconds.
//   5. Isolation: mismatched cache_namespace and bypass_prefix_cache -> clean miss (reused_tokens == 0).
//   6. Recoverable failure cleanup (fail_next_allocations + throwing on_prefill) & early cancel/recycle.
//   7. Tight 6-page KV pool: (a) overlapping live-sibling prompt-aware admission via Scheduler (192-tok
//      exact prefix: 3 shared + 1 private active, 2 free -> 2nd identical sibling admits concurrently!)
//      and (b) live-sibling eviction under pressure (vram_evictions > 0, zero admission starvation).
//
// Usage: batch_prefix_parity [model_dir]
#include "core/arena.h"
#include "core/device.h"
#include "engine/scheduler.h"
#include "ingine/generator.h"
#include "text/chat.h"

#include "core/gpu_compat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::model {
void set_batch_prefill_splits_for_test(std::vector<int> splits);
bool copy_batch_prefill_logits_for_test(const Generator& gen, std::vector<float>& out);
bool copy_batch_step_logits_for_test(const Generator& gen, int lane_idx, std::vector<float>& out);
}  // namespace ingine::model

namespace {

int g_failures = 0;
#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                 \
  } while (0)

void print_vec_diff(const char* label, const std::vector<int32_t>& got, const std::vector<int32_t>& ref) {
  int match = 0;
  const std::size_t n = std::min(got.size(), ref.size());
  for (std::size_t i = 0; i < n; ++i)
    if (got[i] == ref[i]) ++match;
  std::fprintf(stderr, "  [%s] match=%d/%zu got_sz=%zu ref_sz=%zu first_got=%d first_ref=%d\n", label, match, n,
               got.size(), ref.size(), got.empty() ? -1 : got[0], ref.empty() ? -1 : ref[0]);
}

std::vector<int32_t> drain(ingine::engine::Job& job) {
  std::vector<int32_t> out;
  for (;;) {
    auto b = job.take(std::chrono::seconds(60));
    out.insert(out.end(), b.tokens.begin(), b.tokens.end());
    if (b.failure) {
      std::fprintf(stderr, "job failed: %s\n", b.failure->c_str());
      ++g_failures;
      break;
    }
    if (b.end) break;
  }
  return out;
}

std::vector<int32_t> pad_to_len(const std::vector<int32_t>& base, int target_len, const std::vector<int32_t>& filler) {
  std::vector<int32_t> out = base;
  std::size_t idx = 0;
  while (int(out.size()) < target_len) {
    out.push_back(filler[idx % filler.size()]);
    ++idx;
  }
  out.resize(static_cast<std::size_t>(target_len));
  return out;
}

int count_matching(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  int m = 0;
  for (std::size_t i = 0; i < n; ++i)
    if (a[i] == b[i]) ++m;
  return m;
}

double kl_div_fp64(const std::vector<float>& ref, const std::vector<float>& tst) {
  const std::size_t n = ref.size();
  double max_r = -1e300, max_t = -1e300;
  for (std::size_t i = 0; i < n; ++i) {
    max_r = std::max(max_r, double(ref[i]));
    max_t = std::max(max_t, double(tst[i]));
  }
  double sum_r = 0.0, sum_t = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum_r += std::exp(double(ref[i]) - max_r);
    sum_t += std::exp(double(tst[i]) - max_t);
  }
  const double lse_r = max_r + std::log(sum_r);
  const double lse_t = max_t + std::log(sum_t);
  double kl = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double lp_r = double(ref[i]) - lse_r;
    const double lp_t = double(tst[i]) - lse_t;
    kl += std::exp(lp_r) * (lp_r - lp_t);
  }
  return kl;
}

struct LockedBatchRun {
  std::vector<int> slots;
  std::vector<ingine::model::GenerateStats> stats;
  std::vector<std::vector<int32_t>> tokens;                // [B][steps]
  std::vector<std::vector<std::vector<float>>> logits;     // [B][steps][UNPADDED_VOCAB]
};

// Runs a locked B-lane batch directly through BatchGenerator::start_slot + step_slots so warm and cold-bypass
// execute identical token histories, active batch size / CUDA graph gear, and prefill splits, capturing full
// UNPADDED_VOCAB logits at the first resumed prediction (step 0) and every subsequent teacher-forced decode step.
LockedBatchRun run_locked_batch_with_logits(
    ingine::model::Generator& gen, const std::vector<std::vector<int32_t>>& prompts,
    const std::vector<std::string>& namespaces, const std::vector<int>& root_toks, bool bypass_cache,
    int gen_tokens, const ingine::model::Sampling& greedy,
    const std::vector<std::vector<int32_t>>* teacher_forced = nullptr) {
  const std::size_t B = prompts.size();
  LockedBatchRun run;
  run.slots.assign(B, -1);
  run.stats.resize(B);
  run.tokens.assign(B, {});
  run.logits.assign(B, std::vector<std::vector<float>>(std::size_t(gen_tokens)));

  auto release_all = [&]() {
    for (int& s : run.slots) {
      if (s >= 0) {
        gen.release_slot(s);
        s = -1;
      }
    }
  };

  try {
    for (std::size_t i = 0; i < B; ++i) {
      ingine::model::Prompt pr{prompts[i], {}, root_toks[i], namespaces[i], bypass_cache};
      std::int32_t first_tok = -1;
      const int s = gen.start_slot(pr, gen_tokens, greedy, first_tok, run.stats[i]);
      CHECK(s >= 0);
      run.slots[i] = s;
      run.tokens[i].push_back(first_tok);
      CHECK(ingine::model::copy_batch_prefill_logits_for_test(gen, run.logits[i][0]));
    }
    for (int step = 1; step < gen_tokens; ++step) {
      std::vector<ingine::model::BatchSlotStep> inputs(B);
      for (std::size_t i = 0; i < B; ++i) {
        const std::int32_t feed =
            teacher_forced ? (*teacher_forced)[i][std::size_t(step - 1)] : run.tokens[i].back();
        inputs[i] = {run.slots[i], feed};
      }
      std::vector<std::int32_t> next_toks(B, -1);
      gen.step_slots(inputs, next_toks);
      for (std::size_t i = 0; i < B; ++i) {
        run.tokens[i].push_back(next_toks[i]);
        CHECK(ingine::model::copy_batch_step_logits_for_test(gen, int(i), run.logits[i][std::size_t(step)]));
      }
    }
  } catch (...) {
    release_all();
    throw;
  }
  release_all();
  return run;
}

void verify_matched_batch_bypass(const char* label, const LockedBatchRun& warm, const LockedBatchRun& cold,
                                 const std::vector<ingine::model::Reuse>& expected_warm_reuse,
                                 const std::vector<int>& expected_warm_reused, int gen_tokens) {
  const std::size_t B = warm.tokens.size();
  CHECK(cold.tokens.size() == B);
  for (std::size_t i = 0; i < B; ++i) {
    CHECK(warm.stats[i].reuse == expected_warm_reuse[i]);
    CHECK(warm.stats[i].reused_tokens == expected_warm_reused[i]);
    CHECK(cold.stats[i].reuse == ingine::model::Reuse::None);
    CHECK(cold.stats[i].reused_tokens == 0);
    CHECK(int(warm.tokens[i].size()) == gen_tokens);
    CHECK(int(cold.tokens[i].size()) == gen_tokens);
    CHECK(warm.tokens[i] == cold.tokens[i]);

    bool all_finite = true;
    int byte_exact_steps = 0;
    double max_abs_all = 0.0;
    double max_kl_all = 0.0;
    std::size_t vocab_sz = 0;
    for (int step = 0; step < gen_tokens; ++step) {
      const auto& wl = warm.logits[i][std::size_t(step)];
      const auto& cl = cold.logits[i][std::size_t(step)];
      CHECK(!wl.empty() && wl.size() == cl.size());
      vocab_sz = wl.size();
      bool step_finite = true;
      double step_max_abs = 0.0;
      for (std::size_t v = 0; v < wl.size(); ++v) {
        if (!std::isfinite(wl[v]) || !std::isfinite(cl[v])) {
          step_finite = false;
          break;
        }
        step_max_abs = std::max(step_max_abs, std::abs(double(wl[v]) - double(cl[v])));
      }
      if (!step_finite) all_finite = false;
      const bool byte_eq =
          step_finite && (std::memcmp(wl.data(), cl.data(), wl.size() * sizeof(float)) == 0);
      if (byte_eq) ++byte_exact_steps;
      max_abs_all = std::max(max_abs_all, step_max_abs);
      if (step_finite) max_kl_all = std::max(max_kl_all, kl_div_fp64(cl, wl));
      CHECK(step_finite);
      CHECK(byte_eq);
    }
    std::printf("  [%s lane=%zu] warm_reused=%d cold_reused=%d tok=%d/%d vocab=%zu finite=%s logit_bytes_exact=%d/%d "
                "max_abs=%.3e max_kl_fp64=%.3e\n",
                label, i, warm.stats[i].reused_tokens, cold.stats[i].reused_tokens,
                count_matching(warm.tokens[i], cold.tokens[i]), gen_tokens, vocab_sz, all_finite ? "YES" : "NO",
                byte_exact_steps, gen_tokens, max_abs_all, max_kl_all);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("skip: no CUDA device visible\n");
    return 77;
  }
  const char* env_dir = std::getenv("INGINE_MODEL_DIR");
  const std::string model_dir =
      argc > 1 ? argv[1] : ((env_dir && *env_dir) ? std::string(env_dir) : std::string(INGINE_MODEL_DIR));
  if (model_dir.empty() || !std::filesystem::exists(std::filesystem::path(model_dir) / "model.safetensors.index.json")) {
    if (argc > 1) {
      std::fprintf(stderr, "batch_prefix_parity: model not found at %s\n", model_dir.c_str());
      return 2;
    }
    std::printf("skip: no model at %s (set INGINE_MODEL_DIR or link models/Inkling-2-Mini)\n", model_dir.c_str());
    return 77;
  }

  const auto fmt = ingine::text::ChatFormat::load(model_dir);
  const auto& tok = fmt.tokenizer();
  const std::vector<int32_t> stop = {*tok.token_id("<|content_model_end_sampling|>")};

  ingine::text::ChatOptions chat;
  chat.reasoning_effort = "low";
  auto render = [&](const std::string& text) {
    const nlohmann::ordered_json msgs = nlohmann::ordered_json::array({{{"role", "user"}, {"content", text}}});
    return fmt.render(msgs, nlohmann::ordered_json(), chat).ids;
  };

  // Preserve the EXACT original run-1 prompt ("alpha beta gamma ...") as an explicit diagnostic + matched-split check!
  const std::vector<int32_t> orig_filler =
      tok.encode(" alpha beta gamma delta epsilon zeta eta theta iota kappa ", false);
  const auto orig_seed = render("You are a concise systems engineering assistant.");
  const auto orig_p63 = pad_to_len(orig_seed, 63, orig_filler);
  const auto orig_p64 = pad_to_len(orig_p63, 64, orig_filler);
  const auto orig_p65 = pad_to_len(orig_p64, 65, orig_filler);
  const auto orig_p129 = pad_to_len(orig_p65, 129, orig_filler);

  // Realistic technical prompt chain for page boundaries, forks, wraparound (>1024), and 192-tok overlapping siblings.
  const std::vector<int32_t> filler = tok.encode(
      " Explain memory coalescing, bank conflicts, warp divergence, and stream synchronization in CUDA kernels. ",
      false);
  const auto seed_base = render("You are a concise CUDA systems engineering assistant.");
  const auto p63 = pad_to_len(seed_base, 63, filler);
  const auto p64 = pad_to_len(p63, 64, filler);
  const auto p65 = pad_to_len(p64, 65, filler);
  auto p128_a = pad_to_len(p65, 128, filler);
  auto p128_b = pad_to_len(p65, 128, filler);
  p128_b[70] = filler[3];
  auto p129_a = pad_to_len(p128_a, 129, filler);
  auto p192 = pad_to_len(p129_a, 192, filler);
  auto p_wrap_prefix = pad_to_len(p129_a, 1088, filler);  // 17*64 = 1088 > 1024 triggers sliding-ring wrap
  auto p_wrap_full = pad_to_len(p_wrap_prefix, 1128, filler);

  const int gen_tokens = 16;
  ingine::model::Sampling greedy;
  greedy.temperature = 0.0f;
  greedy.loop_guard.mode = ingine::model::PolicyMode::ForceOff;

  auto run_cold_with_chunk = [&](int chunk, const std::vector<std::vector<int32_t>>& prompts,
                                 std::vector<double>* prefill_ms_out = nullptr) {
    ingine::model::RuntimeOptions opts;
    opts.model_dir = model_dir;
    opts.max_ctx = 2048;
    opts.prefill_chunk = chunk;
    opts.dense_fp8 = true;
    opts.kv_fp8 = true;
    opts.park_mb = 0;
    opts.prefix_cache = false;
    opts.max_batch = 4;
    opts.max_kv_tokens = 4 * 1280;
    auto gen = ingine::model::make_generator(opts);
    std::vector<std::vector<int32_t>> outs;
    for (const auto& ids : prompts) {
      std::vector<int32_t> out;
      auto st = gen->generate(ids, gen_tokens, greedy, stop, [&](std::span<const int32_t> t) {
        out.insert(out.end(), t.begin(), t.end());
        return true;
      });
      CHECK(st.reused_tokens == 0 && st.reuse == ingine::model::Reuse::None);
      if (prefill_ms_out) prefill_ms_out->push_back(st.prefill_seconds * 1e3);
      outs.push_back(std::move(out));
    }
    return outs;
  };

  // 1. Cold references with MATCHED prefill splits + unsplit 512-chunk diagnostic baseline.
  //    - chunk=63 -> cold [0,63)+[63,64) matches arbitrary-tail restore 63->64!
  //    - chunk=65 -> cold [0,65)+[65,129) matches page+tail restore 65->129!
  //    - chunk=64 -> cold [0,64)+[64,65), [0,64)+[64,128), [0,1088)+[1088,1128) match page-aligned restores!
  //    - chunk=512 -> ordinary unsplit cold baseline (diagnostic comparison for chunk-geometry sensitivity).
  const auto ref_split63 = run_cold_with_chunk(63, {orig_p64, p64});
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto ref_split65 = run_cold_with_chunk(65, {orig_p129, p129_a});
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto ref_unsplit512 = run_cold_with_chunk(512, {orig_p64, orig_p65, orig_p129});
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<double> cold64_ms;
  const auto ref_split64 =
      run_cold_with_chunk(64, {orig_p64, orig_p65, p63, p64, p65, p128_a, p128_b, p129_a, p192, p_wrap_full}, &cold64_ms);
  const auto& ref_orig_p64_s64 = ref_split64[0];
  const auto& ref_orig_p65_s64 = ref_split64[1];
  const auto& ref_p63 = ref_split64[2];
  const auto& ref_p64 = ref_split64[3];
  const auto& ref_p65 = ref_split64[4];
  const auto& ref_p128_a = ref_split64[5];
  const auto& ref_p128_b = ref_split64[6];
  const auto& ref_p129 = ref_split64[7];
  const auto& ref_p192 = ref_split64[8];
  const auto& ref_wrap = ref_split64[9];
  const double cold_1128_prefill_ms = cold64_ms[9];
  CUDA_CHECK(cudaDeviceSynchronize());

  // 2. Cache-ON (prefix_cache = true) on BatchGenerator (max_batch = 4, prefill_chunk = 512 for arbitrary-tail
  //    exact-split verification AND original 512-chunk diagnostic!).
  {
    ingine::model::RuntimeOptions opts;
    opts.model_dir = model_dir;
    opts.max_ctx = 2048;
    opts.prefill_chunk = 512;
    opts.dense_fp8 = true;
    opts.kv_fp8 = true;
    opts.park_mb = 768;
    opts.prefix_cache = true;
    opts.max_batch = 4;
    opts.max_kv_tokens = 4 * 1280;
    auto gen = ingine::model::make_generator(opts);

    auto run_cached = [&](const std::vector<int32_t>& ids, const std::string& ns, int root_toks,
                          ingine::model::GenerateStats& out_st, bool bypass = false) {
      std::vector<int32_t> out;
      ingine::model::Prompt pr{ids, {}, root_toks, ns, bypass};
      out_st = gen->generate(pr, gen_tokens, greedy, stop, [&](std::span<const int32_t> t) {
        out.insert(out.end(), t.begin(), t.end());
        return true;
      });
      return out;
    };

    ingine::model::GenerateStats st;

    // 2a. Arbitrary-tail restoration (63->64, tail=63) compared WHOLE 16-token continuation against matched-split cold!
    (void)run_cached(orig_p63, "orig-tail63", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::None && st.reused_tokens == 0);
    auto orig_64_from_63 = run_cached(orig_p64, "orig-tail63", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 63 &&
          st.restore_seconds.has_value() && *st.restore_seconds > 0.0);
    if (orig_64_from_63 != ref_split63[0]) print_vec_diff("orig_63->64_vs_split63", orig_64_from_63, ref_split63[0]);
    CHECK(orig_64_from_63 == ref_split63[0]);

    (void)run_cached(p63, "tech-tail63", 0, st);
    auto tech_64_from_63 = run_cached(p64, "tech-tail63", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 63);
    if (tech_64_from_63 != ref_split63[1]) print_vec_diff("tech_63->64_vs_split63", tech_64_from_63, ref_split63[1]);
    CHECK(tech_64_from_63 == ref_split63[1]);

    // 2b. Original run-1 diagnostic:
    //     - Matched split (64+1): cold orig_p64 -> warm orig_p65 MUST match ref_orig_p65_s64 16/16!
    //     - Also record ordinary unsplit 512-chunk comparison and 63+1+1 chain diagnostic.
    auto orig_64_cold = run_cached(orig_p64, "orig-page64", 0, st);
    CHECK(orig_64_cold == ref_orig_p64_s64);
    auto orig_65_from_64 = run_cached(orig_p65, "orig-page64", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 64);
    if (orig_65_from_64 != ref_orig_p65_s64)
      print_vec_diff("orig_64->65_vs_split64", orig_65_from_64, ref_orig_p65_s64);
    CHECK(orig_65_from_64 == ref_orig_p65_s64);
    auto orig_65_chain_63_64_65 = run_cached(orig_p65, "orig-tail63", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 64);
    // Matched-split fresh zero-restore control (63+1+1): MUST match chained 63->64->65 bit-for-bit (16/16)!
    ingine::model::set_batch_prefill_splits_for_test({63, 1, 1});
    auto orig_65_fresh_63_1_1 = run_cached(orig_p65, "orig-tail63", 0, st, /*bypass=*/true);
    ingine::model::set_batch_prefill_splits_for_test({});
    CHECK(st.reuse == ingine::model::Reuse::None && st.reused_tokens == 0);
    if (orig_65_chain_63_64_65 != orig_65_fresh_63_1_1)
      print_vec_diff("orig_63->64->65_vs_fresh_63+1+1", orig_65_chain_63_64_65, orig_65_fresh_63_1_1);
    CHECK(orig_65_chain_63_64_65 == orig_65_fresh_63_1_1);
    // Re-running orig_p65 as an exact warm hit must reproduce the chained 63->64->65 continuation bit-for-bit.
    auto orig_65_chain_exact = run_cached(orig_p65, "orig-tail63", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 65);
    CHECK(orig_65_chain_exact == orig_65_chain_63_64_65);
    std::printf("orig 512-chunk diagnostic (alpha beta gamma): 63->64->65 vs fresh_63+1+1=%d/16, "
                "64->65 vs matched-split64=%d/16, 64->65 vs unsplit512=%d/16, 63->64->65 vs unsplit512=%d/16, "
                "split64 vs unsplit512 (both cold!)=%d/16\n",
                count_matching(orig_65_chain_63_64_65, orig_65_fresh_63_1_1),
                count_matching(orig_65_from_64, ref_orig_p65_s64), count_matching(orig_65_from_64, ref_unsplit512[1]),
                count_matching(orig_65_chain_63_64_65, ref_unsplit512[1]),
                count_matching(ref_orig_p65_s64, ref_unsplit512[1]));

    // 2c. Page+tail restoration (65->129, F=1, tail=1) compared WHOLE 16-token continuation against matched-split65 cold!
    (void)run_cached(orig_p65, "orig-tail65", 0, st);
    auto orig_129_from_65 = run_cached(orig_p129, "orig-tail65", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 65);
    if (orig_129_from_65 != ref_split65[0])
      print_vec_diff("orig_65->129_vs_split65", orig_129_from_65, ref_split65[0]);
    CHECK(orig_129_from_65 == ref_split65[0]);

    (void)run_cached(p65, "tech-tail65", 0, st);
    auto tech_129_from_65 = run_cached(p129_a, "tech-tail65", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 65);
    if (tech_129_from_65 != ref_split65[1])
      print_vec_diff("tech_65->129_vs_split65", tech_129_from_65, ref_split65[1]);
    CHECK(tech_129_from_65 == ref_split65[1]);

    // 2d. Exact hit, namespace isolation, and explicit bypass_prefix_cache isolation.
    auto out_63_warm = run_cached(p63, "tech-tail63", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 63 &&
          st.restored_bytes.has_value() && *st.restored_bytes > 0 && st.restore_seconds.has_value() &&
          *st.restore_seconds > 0.0);
    CHECK(out_63_warm == ref_p63);

    auto out_63_other_ns = run_cached(p63, "ns-other", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::None && st.reused_tokens == 0 &&
          st.restored_bytes.has_value() && *st.restored_bytes == 0);
    CHECK(out_63_other_ns == ref_p63);

    auto out_63_bypass = run_cached(p63, "tech-tail63", 0, st, /*bypass=*/true);
    CHECK(st.reuse == ingine::model::Reuse::None && st.reused_tokens == 0);
    CHECK(out_63_bypass == ref_p63);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  // 3. Cache-ON (prefill_chunk = 64) for matched-prompt wraparound (>1024), mid-prefill root64, B=4 forks,
  //    recoverable failure cleanup, and early slot cancellation/recycle.
  {
    ingine::model::RuntimeOptions opts;
    opts.model_dir = model_dir;
    opts.max_ctx = 2048;
    opts.prefill_chunk = 64;
    opts.dense_fp8 = true;
    opts.kv_fp8 = true;
    opts.park_mb = 768;
    opts.prefix_cache = true;
    opts.max_batch = 4;
    opts.max_kv_tokens = 4 * 1280;
    auto gen = ingine::model::make_generator(opts);

    auto run_cached = [&](const std::vector<int32_t>& ids, const std::string& ns, int root_toks,
                          ingine::model::GenerateStats& out_st) {
      std::vector<int32_t> out;
      ingine::model::Prompt pr{ids, {}, root_toks, ns};
      out_st = gen->generate(pr, gen_tokens, greedy, stop, [&](std::span<const int32_t> t) {
        out.insert(out.end(), t.begin(), t.end());
        return true;
      });
      return out;
    };

    ingine::model::GenerateStats st;

    // 3a. Page-aligned chain (64->65, cold 128 w/ root_prefix_tokens=64, 128->129).
    CHECK(run_cached(p64, "ns-aligned", 0, st) == ref_p64);
    CHECK(run_cached(p65, "ns-aligned", 0, st) == ref_p65);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 64);

    CHECK(run_cached(p128_a, "ns-root64", 64, st) == ref_p128_a);
    CHECK(st.reuse == ingine::model::Reuse::None && st.reused_tokens == 0);
    CHECK(run_cached(p129_a, "ns-root64", 64, st) == ref_p129);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 128);

    // 3b. Sliding-ring wraparound (>1024) with MATCHED 1128-token prompt timing (cold_1128 vs warm_1128)
    //     and true CUDA-event GPU restore_seconds!
    (void)run_cached(p_wrap_prefix, "ns-wrap", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::None && st.reused_tokens == 0);
    auto out_wrap_hit = run_cached(p_wrap_full, "ns-wrap", 0, st);
    CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 1088 &&
          st.restored_bytes.has_value() && *st.restored_bytes > 0 && st.restore_seconds.has_value() &&
          *st.restore_seconds > 0.0);
    if (out_wrap_hit != ref_wrap) print_vec_diff("wrap_1088_to_1128", out_wrap_hit, ref_wrap);
    const double warm_1128_prefill_ms = st.prefill_seconds * 1e3;
    const double restore_gpu_ms = st.restore_seconds.value_or(0.0) * 1e3;
    std::printf("wrap (>1024) matched-1128 parity: %d/%zu tokens matched (reused=%d, restored_bytes=%llu, "
                "cold_1128_prefill=%.1fms, warm_1128_prefill=%.1fms, speedup=%.2fx, gpu_event_restore=%.2fms)\n",
                count_matching(out_wrap_hit, ref_wrap), ref_wrap.size(), st.reused_tokens,
                static_cast<unsigned long long>(st.restored_bytes.value_or(0)), cold_1128_prefill_ms,
                warm_1128_prefill_ms, cold_1128_prefill_ms / std::max(warm_1128_prefill_ms, 0.01), restore_gpu_ms);
    CHECK(out_wrap_hit == ref_wrap);

    // 3c. Concurrent B=4 forks sharing committed pages + verified root64:
    //     Seed an isolated namespace ("ns-root64-locked") with only p128_a (root_prefix_tokens=64) so
    //     the 4 fork lanes {p128_a, p128_b, p129_a, p64} have deterministic expected reuse {128, 64, 128, 64}.
    //     Run an unconditional locked B=4 warm vs cold-bypass comparison directly through
    //     BatchGenerator::start_slot + step_slots (identical token histories, active B=4 CUDA graph gear,
    //     and prefill_chunk=64 splits), hard-checking admission, true warm hit, true cold bypass, equal
    //     lengths, exact resumed IDs, and finite full-vocab logit bytes + FP64 KL across all 16 steps.
    //     Then seed a separate isolated namespace ("ns-root64-sched") with only p128_a (root=64) to
    //     exercise Scheduler::loop_batched() concurrently with the exact same {128, 64, 128, 64} reuse
    //     expectations, retaining B>1 vs B=1 as a separate numerical diagnostic.
    std::vector<std::vector<int32_t>> fork_prompts = {p128_a, p128_b, p129_a, p64};
    std::vector<std::vector<int32_t>> fork_refs = {ref_p128_a, ref_p128_b, ref_p129, ref_p64};
    {
      CHECK(run_cached(p128_a, "ns-root64-locked", 64, st) == ref_p128_a);
      CHECK(st.reuse == ingine::model::Reuse::None && st.reused_tokens == 0);

      const std::vector<std::string> warm_ns(4, "ns-root64-locked");
      const std::vector<std::string> cold_ns(4, "ns-cold-b4-ref");
      const std::vector<int> warm_roots(4, 64);
      const std::vector<int> cold_roots(4, 0);
      const std::vector<ingine::model::Reuse> exp_reuse(4, ingine::model::Reuse::PagedPrefix);
      const std::vector<int> exp_reused = {128, 64, 128, 64};

      auto warm_b4 =
          run_locked_batch_with_logits(*gen, fork_prompts, warm_ns, warm_roots, /*bypass_cache=*/false, gen_tokens, greedy);
      auto cold_b4 = run_locked_batch_with_logits(*gen, fork_prompts, cold_ns, cold_roots, /*bypass_cache=*/true,
                                                  gen_tokens, greedy, &warm_b4.tokens);
      verify_matched_batch_bypass("3c_locked_B4", warm_b4, cold_b4, exp_reuse, exp_reused, gen_tokens);
      for (std::size_t i = 0; i < fork_prompts.size(); ++i) {
        std::printf("  [diag 3c lane=%zu B4_vs_B1] match=%d/%zu\n", i, count_matching(warm_b4.tokens[i], fork_refs[i]),
                    fork_refs[i].size());
      }
    }

    CHECK(run_cached(p128_a, "ns-root64-sched", 64, st) == ref_p128_a);
    CHECK(st.reuse == ingine::model::Reuse::None && st.reused_tokens == 0);

    ingine::engine::Scheduler sched(*gen, stop, 16);
    std::vector<std::shared_ptr<ingine::engine::Job>> jobs;
    for (const auto& fp : fork_prompts) {
      auto j = std::make_shared<ingine::engine::Job>(fp, gen_tokens, greedy, std::vector<ingine::model::PromptImage>{},
                                                     64, "ns-root64-sched");
      CHECK(sched.submit(j));
      jobs.push_back(std::move(j));
    }
    std::vector<std::vector<int32_t>> sched_warm_outs(jobs.size());
    const std::vector<int> exp_sched_reused = {128, 64, 128, 64};
    for (std::size_t i = 0; i < jobs.size(); ++i) {
      sched_warm_outs[i] = drain(*jobs[i]);
      const auto pst = jobs[i]->prefill_stats();
      std::printf("  [3c_sched_warm lane=%zu] reuse=%d reused=%d expected=%d out_len=%zu\n", i,
                  pst ? int(pst->reuse) : -1, pst ? pst->reused_tokens : -1, exp_sched_reused[i],
                  sched_warm_outs[i].size());
      CHECK(pst.has_value() && pst->reuse == ingine::model::Reuse::PagedPrefix &&
            pst->reused_tokens == exp_sched_reused[i]);
      CHECK(int(sched_warm_outs[i].size()) == gen_tokens);
    }
    // Unconditional matched Scheduler B=4 cold-bypass control.
    std::vector<std::shared_ptr<ingine::engine::Job>> cold_jobs;
    for (const auto& fp : fork_prompts) {
      auto cj = std::make_shared<ingine::engine::Job>(fp, gen_tokens, greedy, std::vector<ingine::model::PromptImage>{},
                                                      0, "ns-cold-sched-b4", /*bypass_prefix_cache=*/true);
      CHECK(sched.submit(cj));
      cold_jobs.push_back(std::move(cj));
    }
    for (std::size_t i = 0; i < cold_jobs.size(); ++i) {
      const auto cold_out = drain(*cold_jobs[i]);
      const auto cpst = cold_jobs[i]->prefill_stats();
      CHECK(cpst.has_value() && cpst->reuse == ingine::model::Reuse::None && cpst->reused_tokens == 0);
      CHECK(int(cold_out.size()) == gen_tokens);
      CHECK(sched_warm_outs[i] == cold_out);
      std::printf("  [3c_sched lane=%zu] warm_vs_cold_bypass=%d/%d (diag B4_vs_B1=%d/%zu)\n", i,
                  count_matching(sched_warm_outs[i], cold_out), gen_tokens,
                  count_matching(sched_warm_outs[i], fork_refs[i]), fork_refs[i].size());
    }

    // 3d. Early cancellation & slot recycle + recoverable failure cleanup (throwing on_prefill + OOM during snapshot).
    {
      auto cancel_job = std::make_shared<ingine::engine::Job>(p129_a, 64, greedy,
                                                              std::vector<ingine::model::PromptImage>{}, 64,
                                                              "ns-root64");
      CHECK(sched.submit(cancel_job));
      auto b = cancel_job->take(std::chrono::seconds(30));
      CHECK(!b.tokens.empty() && !b.failure);
      cancel_job->cancel();
      auto pst = cancel_job->wait_prefill_stats();
      CHECK(pst.has_value() && pst->reuse == ingine::model::Reuse::PagedPrefix && pst->reused_tokens >= 64);

      auto follow_job = std::make_shared<ingine::engine::Job>(p128_a, gen_tokens, greedy,
                                                              std::vector<ingine::model::PromptImage>{}, 64,
                                                              "ns-root64");
      CHECK(sched.submit(follow_job));
      CHECK(drain(*follow_job) == ref_p128_a);
    }

    // Recoverable failure: throwing on_prefill callback must release slot & active_refs cleanly!
    {
      bool threw = false;
      try {
        ingine::model::Prompt pr{p128_a, {}, 64, "ns-root64"};
        (void)gen->generate(
            pr, gen_tokens, greedy, stop, [](std::span<const int32_t>) { return true; },
            [](const ingine::model::GenerateStats&) { throw std::runtime_error("injected on_prefill failure"); });
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw);
      CHECK(run_cached(p128_a, "ns-root64", 64, st) == ref_p128_a);
      CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 128);
    }

    // Verify mid-prefill root64 snapshot was tracked before the OOM pressure-release test clears the cache.
    CHECK(gen->cache_stats().root_entries >= 1);

    // Recoverable failure: injected device allocation failure during checkpoint snapshot must release cache
    // gracefully without failing the live request, and subsequent caching recovers cleanly!
    {
      ingine::fail_next_allocations(1);
      auto out_oom = run_cached(p192, "ns-oom", 0, st);
      CHECK(out_oom == ref_p192);
      const auto post_oom = gen->cache_stats();
      CHECK(post_oom.vram_pressure_releases >= 1);
      // Re-prime and hit after pressure release to prove slot & cache fully recovered.
      CHECK(run_cached(p192, "ns-oom", 0, st) == ref_p192);
      CHECK(run_cached(p192, "ns-oom", 0, st) == ref_p192);
      CHECK(st.reuse == ingine::model::Reuse::PagedPrefix && st.reused_tokens == 192);
    }

    const auto cstats = gen->cache_stats();
    std::printf("batch_prefix_parity cache_stats: entries=%llu root=%llu vram_used=%zu vram_peak=%zu d2d_restore=%llu "
                "pressure_releases=%llu\n",
                static_cast<unsigned long long>(cstats.vram_entries),
                static_cast<unsigned long long>(cstats.root_entries), cstats.vram_used_bytes, cstats.vram_peak_bytes,
                static_cast<unsigned long long>(cstats.d2d_restore_bytes),
                static_cast<unsigned long long>(cstats.vram_pressure_releases));
    CHECK(cstats.vram_entries > 0 && cstats.d2d_restore_bytes > 0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  // 4. Tight 6-page KV pool (max_ctx = 384, max_kv_tokens = 384 -> exactly 6 pages total):
  //    4a. Prompt-aware Scheduler admission with overlapping live 192-tok identical siblings:
  //        Prime p192 (3 shared committed pages). Submit 2 identical p192 jobs (gen_tokens = 24) simultaneously:
  //        Sibling 1 takes 3 shared + 1 private = 4 pages (2 free). Sibling 2 needs only 1 fresh page (<= 2 free)
  //        and MUST be admitted concurrently (slot 0 + slot 1 active together) without stalling!
  //    4b. Live-sibling eviction under pressure: prime tight-b (2 pages) + tight-a (2 pages), run live tight-a
  //        sibling alongside unrelated 160-tok prompt -> evicts tight-b cleanly (vram_evictions > 0).
  {
    ingine::model::RuntimeOptions opts;
    opts.model_dir = model_dir;
    opts.max_ctx = 384;
    opts.prefill_chunk = 64;
    opts.dense_fp8 = true;
    opts.kv_fp8 = true;
    opts.park_mb = 512;
    opts.prefix_cache = true;
    opts.max_batch = 2;
    opts.max_kv_tokens = 384;  // exactly 6 pages (max_pages_per_slot = 6)
    auto gen = ingine::model::make_generator(opts);

    auto run_plain = [&](const std::vector<int32_t>& ids, const std::string& ns) {
      std::vector<int32_t> out;
      ingine::model::Prompt pr{ids, {}, 0, ns};
      (void)gen->generate(pr, gen_tokens, greedy, stop, [&](std::span<const int32_t> t) {
        out.insert(out.end(), t.begin(), t.end());
        return true;
      });
      return out;
    };

    // 4a. Overlapping live 192-tok identical siblings on a 6-page pool via ordinary Scheduler path!
    CHECK(run_plain(p192, "overlap-192") == ref_p192);
    {
      ingine::engine::Scheduler sched(*gen, stop, 8);
      auto j1 = std::make_shared<ingine::engine::Job>(p192, 24, greedy, std::vector<ingine::model::PromptImage>{}, 0,
                                                      "overlap-192");
      auto j2 = std::make_shared<ingine::engine::Job>(p192, 24, greedy, std::vector<ingine::model::PromptImage>{}, 0,
                                                      "overlap-192");
      CHECK(sched.submit(j1));
      CHECK(sched.submit(j2));
      // Drain token 1 of j1, then wait for j2 to ALSO start while j1 is still live (overlapping admission!).
      const auto t_start_before_j1_done = std::chrono::steady_clock::now();
      (void)t_start_before_j1_done;
      const auto out1 = drain(*j1);
      const auto t_j1_done = std::chrono::steady_clock::now();
      const auto out2 = drain(*j2);
      const auto st1 = j1->prefill_stats();
      const auto st2 = j2->prefill_stats();
      CHECK(st1.has_value() && st1->reuse == ingine::model::Reuse::PagedPrefix && st1->reused_tokens == 192);
      CHECK(st2.has_value() && st2->reuse == ingine::model::Reuse::PagedPrefix && st2->reused_tokens == 192);
      CHECK(out1 == out2);
      CHECK(std::equal(ref_p192.begin(), ref_p192.end(), out1.begin()));
      // Verify j2 started BEFORE j1 finished (i.e. prompt-aware admission admitted both concurrently on 6 pages!).
      CHECK(j2->t_start().has_value() && *j2->t_start() < t_j1_done);
      std::printf("tight 6-page overlapping 192-tok siblings (24 tok): overlapped=%s reused=%d/%d\n",
                  (j2->t_start().has_value() && *j2->t_start() < t_j1_done) ? "YES" : "NO", st1->reused_tokens,
                  st2->reused_tokens);
    }

    // 4a-long. Long-decode sibling commitment on the same 6-page pool (96 tokens, stopless):
    // Each 192-tok request needs 3 shared + 2 private pages = 5 pages -> two concurrent 96-tok siblings would
    // need 3 + 2 + 2 = 7 > 6 pages! Admission MUST safely defer the 2nd sibling until the 1st finishes so BOTH
    // complete all 96/96 tokens matching solo output with reused=192 and zero "paged KV pool exhausted" errors!
    {
      std::vector<int32_t> solo_96;
      {
        ingine::model::Prompt pr{p192, {}, 0, "overlap-192-96"};
        (void)gen->generate(pr, 96, greedy, {}, [&](std::span<const int32_t> t) {
          solo_96.insert(solo_96.end(), t.begin(), t.end());
          return true;
        });
      }
      CHECK(solo_96.size() == 96);

      ingine::engine::Scheduler sched(*gen, {}, 8);  // stopless so all 96 tokens are generated
      auto j1 = std::make_shared<ingine::engine::Job>(p192, 96, greedy, std::vector<ingine::model::PromptImage>{}, 0,
                                                      "overlap-192-96");
      auto j2 = std::make_shared<ingine::engine::Job>(p192, 96, greedy, std::vector<ingine::model::PromptImage>{}, 0,
                                                      "overlap-192-96");
      CHECK(sched.submit(j1));
      CHECK(sched.submit(j2));
      const auto out1 = drain(*j1);
      const auto out2 = drain(*j2);
      const auto st1 = j1->prefill_stats();
      const auto st2 = j2->prefill_stats();
      CHECK(st1.has_value() && st1->reuse == ingine::model::Reuse::PagedPrefix && st1->reused_tokens == 192);
      CHECK(st2.has_value() && st2->reuse == ingine::model::Reuse::PagedPrefix && st2->reused_tokens == 192);
      CHECK(out1 == solo_96 && out2 == solo_96);
      std::printf("tight 6-page 96-tok siblings (safe deferral): emitted=%zu/%zu reused=%d/%d exact_vs_solo=%s\n",
                  out1.size(), out2.size(), st1 ? st1->reused_tokens : -1, st2 ? st2->reused_tokens : -1,
                  (out1 == solo_96 && out2 == solo_96) ? "YES" : "NO");
    }

    // 4b. Tight-pool live-sibling eviction under pressure:
    //     Unconditional locked B=2 warm vs cold-bypass comparison with finite full-vocab logit byte checks +
    //     FP64 KL across both lanes, plus Scheduler::loop_batched() concurrency & eviction verification.
    auto p_alt_b = pad_to_len(render("Distinct topic about distributed consensus algorithms."), 128, filler);
    auto p_pressure = pad_to_len(render("Unrelated long prompt forcing KV page eviction under pressure."), 160, filler);
    (void)run_plain(p_alt_b, "tight-b");
    CHECK(run_plain(p128_a, "tight-a") == ref_p128_a);

    {
      const std::vector<std::vector<int32_t>> b2_prompts = {p128_a, p_pressure};
      const std::vector<std::string> warm_ns = {"tight-a", "tight-c"};
      const std::vector<std::string> cold_ns = {"tight-cold-a", "tight-cold-c"};
      const std::vector<int> roots = {0, 0};
      const std::vector<ingine::model::Reuse> exp_reuse = {ingine::model::Reuse::PagedPrefix,
                                                           ingine::model::Reuse::None};
      const std::vector<int> exp_reused = {128, 0};

      auto warm_b2 =
          run_locked_batch_with_logits(*gen, b2_prompts, warm_ns, roots, /*bypass_cache=*/false, gen_tokens, greedy);
      const auto cstats_locked = gen->cache_stats();
      CHECK(cstats_locked.vram_evictions > 0);
      auto cold_b2 = run_locked_batch_with_logits(*gen, b2_prompts, cold_ns, roots, /*bypass_cache=*/true, gen_tokens,
                                                  greedy, &warm_b2.tokens);
      verify_matched_batch_bypass("4b_locked_B2", warm_b2, cold_b2, exp_reuse, exp_reused, gen_tokens);
      std::printf("  [diag 4b lane=0 B2_vs_B1] match=%d/%zu\n", count_matching(warm_b2.tokens[0], ref_p128_a),
                  ref_p128_a.size());
    }

    // Re-prime tight-b + tight-a so Scheduler live-sibling eviction is also exercised end-to-end.
    (void)run_plain(p_alt_b, "tight-b");
    CHECK(run_plain(p128_a, "tight-a") == ref_p128_a);
    const auto evict_before_sched = gen->cache_stats().vram_evictions;

    ingine::engine::Scheduler sched(*gen, stop, 8);
    auto j_sib = std::make_shared<ingine::engine::Job>(p128_a, gen_tokens, greedy,
                                                       std::vector<ingine::model::PromptImage>{}, 0, "tight-a");
    auto j_press = std::make_shared<ingine::engine::Job>(p_pressure, gen_tokens, greedy,
                                                         std::vector<ingine::model::PromptImage>{}, 0, "tight-c-sched");
    CHECK(sched.submit(j_sib));
    CHECK(sched.submit(j_press));
    const auto out_sib = drain(*j_sib);
    const auto out_press = drain(*j_press);
    const auto st_sib = j_sib->prefill_stats();
    const auto st_press = j_press->prefill_stats();
    CHECK(st_sib.has_value() && st_sib->reuse == ingine::model::Reuse::PagedPrefix && st_sib->reused_tokens == 128);
    CHECK(st_press.has_value() && st_press->reuse == ingine::model::Reuse::None && st_press->reused_tokens == 0);
    CHECK(int(out_sib.size()) == gen_tokens && int(out_press.size()) == gen_tokens);

    // Unconditional matched Scheduler B=2 cold-bypass control.
    auto cj_sib = std::make_shared<ingine::engine::Job>(p128_a, gen_tokens, greedy,
                                                        std::vector<ingine::model::PromptImage>{}, 0,
                                                        "tight-cold-sched-a", /*bypass_prefix_cache=*/true);
    auto cj_press = std::make_shared<ingine::engine::Job>(p_pressure, gen_tokens, greedy,
                                                          std::vector<ingine::model::PromptImage>{}, 0,
                                                          "tight-cold-sched-c", /*bypass_prefix_cache=*/true);
    CHECK(sched.submit(cj_sib) && sched.submit(cj_press));
    const auto cold_sib = drain(*cj_sib);
    const auto cold_press = drain(*cj_press);
    const auto cst_sib = cj_sib->prefill_stats();
    const auto cst_press = cj_press->prefill_stats();
    CHECK(cst_sib.has_value() && cst_sib->reuse == ingine::model::Reuse::None && cst_sib->reused_tokens == 0);
    CHECK(cst_press.has_value() && cst_press->reuse == ingine::model::Reuse::None && cst_press->reused_tokens == 0);
    CHECK(out_sib == cold_sib && out_press == cold_press);
    std::printf("  [4b_sched] sib warm_vs_cold=%d/%d press warm_vs_cold=%d/%d (diag B2_vs_B1=%d/%zu)\n",
                count_matching(out_sib, cold_sib), gen_tokens, count_matching(out_press, cold_press), gen_tokens,
                count_matching(out_sib, ref_p128_a), ref_p128_a.size());
    const auto cstats = gen->cache_stats();
    std::printf("tight-pool live-sibling eviction: vram_evictions=%llu (delta=%llu) entries=%llu\n",
                static_cast<unsigned long long>(cstats.vram_evictions),
                static_cast<unsigned long long>(cstats.vram_evictions - evict_before_sched),
                static_cast<unsigned long long>(cstats.vram_entries));
    CHECK(cstats.vram_evictions > evict_before_sched);
  }

  // 5. Clean-room pre-<think> (plen - 1) dual-snapshot multi-turn drop_thinking parity on BOTH BatchGenerator (B>1)
  //    and EngineGenerator (B=1): Turn 1 -> Turn 2 (drop_thinking) -> Turn 3 (drop_thinking) + Turn 2
  //    (preserve_thinking=true), verifying exact plen-1 reuse on Turn 2 & Turn 3 and bit-exact greedy parity vs cold!
  {
    const std::int32_t tok_msg_model = *tok.token_id("<|message_model|>");
    const std::int32_t tok_think = *tok.token_id("<|content_thinking|>");
    const std::int32_t tok_text = *tok.token_id("<|content_text|>");
    const std::int32_t tok_end_msg = *tok.token_id("<|end_message|>");
    const std::int32_t tok_end_samp = *tok.token_id("<|content_model_end_sampling|>");
    const std::int32_t tok_msg_user = *tok.token_id("<|message_user|>");

    // Construct Turn 1 (plen=193, pre_think=192, ending in <|message_model|><|content_thinking|>),
    // Turn 2 drop_thinking (plen=321, pre_think=320), Turn 3 drop_thinking (plen=449, pre_think=448),
    // and Turn 2 preserve_thinking (extends full Turn 1 including <|content_thinking|>, plen=321).
    auto t1_pre = pad_to_len(seed_base, 191, filler);
    t1_pre.push_back(tok_msg_model);
    CHECK(int(t1_pre.size()) == 192);
    auto t1 = t1_pre;
    t1.push_back(tok_think);  // plen = 193, pre_think = 192

    auto t2_pre = t1_pre;
    t2_pre.push_back(tok_text);
    const auto a1_toks = tok.encode("Use O(1) intrusive free lists for KV page recycling.", false);
    t2_pre.insert(t2_pre.end(), a1_toks.begin(), a1_toks.end());
    t2_pre.push_back(tok_end_msg);
    t2_pre.push_back(tok_end_samp);
    t2_pre.push_back(tok_msg_user);
    t2_pre.push_back(tok_text);
    t2_pre = pad_to_len(t2_pre, 318, filler);
    t2_pre.push_back(tok_end_msg);
    t2_pre.push_back(tok_msg_model);
    CHECK(int(t2_pre.size()) == 320);
    auto t2 = t2_pre;
    t2.push_back(tok_think);  // plen = 321, pre_think = 320

    auto t3_pre = t2_pre;
    t3_pre.push_back(tok_text);
    const auto a2_toks = tok.encode("Dual pre-think snapshots preserve Turn 3 prefix reuse.", false);
    t3_pre.insert(t3_pre.end(), a2_toks.begin(), a2_toks.end());
    t3_pre.push_back(tok_end_msg);
    t3_pre.push_back(tok_end_samp);
    t3_pre.push_back(tok_msg_user);
    t3_pre.push_back(tok_text);
    t3_pre = pad_to_len(t3_pre, 446, filler);
    t3_pre.push_back(tok_end_msg);
    t3_pre.push_back(tok_msg_model);
    CHECK(int(t3_pre.size()) == 448);
    auto t3 = t3_pre;
    t3.push_back(tok_think);  // plen = 449, pre_think = 448

    auto t2_keep_pre = t1;  // keeps <|content_thinking|> at index 192!
    const auto r1_toks = tok.encode("Thinking step before final answer.", false);
    t2_keep_pre.insert(t2_keep_pre.end(), r1_toks.begin(), r1_toks.end());
    t2_keep_pre.push_back(tok_end_msg);
    t2_keep_pre.push_back(tok_msg_model);
    t2_keep_pre.push_back(tok_text);
    t2_keep_pre = pad_to_len(t2_keep_pre, 319, filler);
    t2_keep_pre.push_back(tok_end_msg);
    t2_keep_pre.push_back(tok_msg_model);
    CHECK(int(t2_keep_pre.size()) == 321);  // 193 + 128 -> exact 2x64 chunks from t1 full checkpoint
    auto t2_keep = t2_keep_pre;
    t2_keep.push_back(tok_think);  // plen = 322, pre_think = 321

    // 5a. BatchGenerator (B>1) dual-snapshot 3-turn drop_thinking + preserve_thinking parity (chunk=64 exact geometry).
    {
      ingine::model::RuntimeOptions opts;
      opts.model_dir = model_dir;
      opts.max_ctx = 1024;
      opts.prefill_chunk = 64;
      opts.dense_fp8 = true;
      opts.kv_fp8 = true;
      opts.park_mb = 512;
      opts.prefix_cache = true;
      opts.max_batch = 2;
      opts.max_kv_tokens = 2 * 1024;
      auto gen = ingine::model::make_generator(opts);

      auto run_one = [&](const std::vector<int32_t>& ids, const std::string& ns, bool bypass,
                         ingine::model::GenerateStats& out_st) {
        std::vector<int32_t> out;
        ingine::model::Prompt pr{ids, {}, 0, ns, bypass, 0};  // auto-detects Inkling-2 plen-1 pre-<think>!
        out_st = gen->generate(pr, gen_tokens, greedy, stop, [&](std::span<const int32_t> tok_out) {
          out.insert(out.end(), tok_out.begin(), tok_out.end());
          return true;
        });
        return out;
      };

      ingine::model::GenerateStats c1, c2, c3, ck, w1, w2, w3, wk;
      const auto cold_t1 = run_one(t1, "prethink-cold", true, c1);
      const auto cold_t2 = run_one(t2, "prethink-cold", true, c2);
      const auto cold_t3 = run_one(t3, "prethink-cold", true, c3);
      // Match t2_keep's exact restore chunk geometry [64,64,64,1,64,64,1] (forced_splits are delta chunk lengths).
      ingine::model::set_batch_prefill_splits_for_test({64, 64, 64, 1, 64, 64, 1});
      const auto cold_tk = run_one(t2_keep, "prethink-cold", true, ck);
      ingine::model::set_batch_prefill_splits_for_test({});

      const auto warm_t1 = run_one(t1, "prethink-b2", false, w1);
      const auto warm_t2 = run_one(t2, "prethink-b2", false, w2);
      const auto warm_t3 = run_one(t3, "prethink-b2", false, w3);
      const auto warm_tk = run_one(t2_keep, "prethink-b2", false, wk);

      CHECK(w1.reuse == ingine::model::Reuse::None && w1.reused_tokens == 0);
      CHECK(w2.reuse == ingine::model::Reuse::PagedPrefix && w2.reused_tokens == 192);  // Turn 2 hits Turn 1 plen-1!
      CHECK(w3.reuse == ingine::model::Reuse::PagedPrefix && w3.reused_tokens == 320);  // Turn 3 hits Turn 2 plen-1!
      CHECK(wk.reuse == ingine::model::Reuse::PagedPrefix && wk.reused_tokens == 193);  // preserve_thinking hits full plen!
      const bool exact_5a = (warm_t1 == cold_t1) && (warm_t2 == cold_t2) && (warm_t3 == cold_t3) && (warm_tk == cold_tk);
      CHECK(warm_t1 == cold_t1);
      CHECK(warm_t2 == cold_t2);
      CHECK(warm_t3 == cold_t3);
      CHECK(warm_tk == cold_tk);
      std::printf("  [5a BatchGenerator pre-<think> dual-snapshot] T1_reused=%d T2_drop_reused=%d/192 "
                  "T3_drop_reused=%d/320 T2_keep_reused=%d/193 | cold_T3=%.1fms warm_T3=%.1fms (%.2fx) | greedy=%s\n",
                  w1.reused_tokens, w2.reused_tokens, w3.reused_tokens, wk.reused_tokens, c3.prefill_seconds * 1e3,
                  w3.prefill_seconds * 1e3, c3.prefill_seconds / std::max(w3.prefill_seconds, 1e-6),
                  exact_5a ? "EXACT" : "DIFF");
    }

    // 5b. EngineGenerator (B=1) dual-snapshot 3-turn drop_thinking + preserve_thinking parity.
    {
      ingine::model::RuntimeOptions opts;
      opts.model_dir = model_dir;
      opts.max_ctx = 1024;
      opts.prefill_chunk = 64;
      opts.dense_fp8 = true;
      opts.kv_fp8 = true;
      opts.park_mb = 512;
      opts.prefix_cache = true;
      opts.max_batch = 1;
      auto gen = ingine::model::make_generator(opts);

      auto run_one = [&](const std::vector<int32_t>& ids, const std::string& ns, bool bypass, int max_new,
                         ingine::model::GenerateStats& out_st) {
        std::vector<int32_t> out;
        ingine::model::Prompt pr{ids, {}, 0, ns, bypass, 0};
        out_st = gen->generate(pr, max_new, greedy, stop, [&](std::span<const int32_t> tok_out) {
          out.insert(out.end(), tok_out.begin(), tok_out.end());
          return true;
        });
        return out;
      };

      ingine::model::GenerateStats c1, c2, c3, ck0, ck_ext, w1, w2, w3, wk1, wk2;
      const auto cold_t1 = run_one(t1, "b1-cold", true, gen_tokens, c1);
      const auto cold_t2 = run_one(t2, "b1-cold", true, gen_tokens, c2);
      const auto cold_t3 = run_one(t3, "b1-cold", true, gen_tokens, c3);
      // Strict-prefix (Reuse::Extend from 193) reference for t2_keep at identical chunk geometry [64,64,64,1,64,64,1].
      (void)run_one(t1, "b1-keep-ref", false, 0, ck0);
      const auto ref_tk = run_one(t2_keep, "b1-keep-ref", false, gen_tokens, ck_ext);
      CHECK(ck_ext.reuse == ingine::model::Reuse::Extend && ck_ext.reused_tokens == 193);

      // Multi-turn drop_thinking chain: Turn 1 -> Turn 2 (hits plen1-1=192) -> Turn 3 (hits plen2-1=320).
      const auto warm_t1 = run_one(t1, "b1-drop", false, gen_tokens, w1);
      const auto warm_t2 = run_one(t2, "b1-drop", false, gen_tokens, w2);
      const auto warm_t3 = run_one(t3, "b1-drop", false, gen_tokens, w3);

      // Separate preserve_thinking conversation: Turn 1 -> Turn 2 keeping <think> hits full plen1=193 checkpoint!
      const auto warm_tk1 = run_one(t1, "b1-keep", false, gen_tokens, wk1);
      const auto warm_tk2 = run_one(t2_keep, "b1-keep", false, gen_tokens, wk2);

      CHECK(w1.reuse == ingine::model::Reuse::None && w1.reused_tokens == 0);
      CHECK(w2.reuse == ingine::model::Reuse::Parked && w2.reused_tokens == 192);
      CHECK(w3.reuse == ingine::model::Reuse::Parked && w3.reused_tokens == 320);
      CHECK(wk1.reuse == ingine::model::Reuse::None && wk1.reused_tokens == 0);
      CHECK(wk2.reuse == ingine::model::Reuse::Checkpoint && wk2.reused_tokens == 193);
      const bool exact_5b = (warm_t1 == cold_t1) && (warm_t2 == cold_t2) && (warm_t3 == cold_t3) &&
                            (warm_tk1 == cold_t1) && (warm_tk2 == ref_tk);
      CHECK(warm_t1 == cold_t1);
      CHECK(warm_t2 == cold_t2);
      CHECK(warm_t3 == cold_t3);
      CHECK(warm_tk1 == cold_t1);
      CHECK(warm_tk2 == ref_tk);
      std::printf("  [5b EngineGenerator B=1 pre-<think> dual-snapshot] T1_reused=%d T2_drop_reused=%d/192 "
                  "T3_drop_reused=%d/320 T2_keep_reused=%d/193 | cold_T3=%.1fms warm_T3=%.1fms (%.2fx) | greedy=%s\n",
                  w1.reused_tokens, w2.reused_tokens, w3.reused_tokens, wk2.reused_tokens, c3.prefill_seconds * 1e3,
                  w3.prefill_seconds * 1e3, c3.prefill_seconds / std::max(w3.prefill_seconds, 1e-6),
                  exact_5b ? "EXACT" : "DIFF");
    }
  }

  std::printf(g_failures ? "FAILED (%d checks)\n" : "batch_prefix_parity ok\n", g_failures);
  return g_failures ? 1 : 0;
}
