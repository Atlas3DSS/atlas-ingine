// SPDX-License-Identifier: Apache-2.0
// Live GPU end-to-end verification of BatchGenerator::cow_fork_slot and cow_snap_back_slot
// on real hybrid SWA+Conv weights (e.g., Inkling-2-Mini-ingine):
//   1. Page-aligned live-frontier CoW fork: 0 B parent KV copied, shared committed pages > 0,
//      16/16 bit-exact greedy continuation parity between parent and forked child slots.
//   2. Non-aligned partial-tail live-frontier CoW fork: 0 B parent committed KV copied,
//      private partial-tail page isolation, 16/16 bit-exact greedy continuation parity.
//   3. Hybrid SWA+Conv recurrent-state fail-closed guard: historical cow_fork_slot and
//      historical cow_snap_back_slot throw std::invalid_argument atomically without corrupting
//      the active parent slot; frontier snap-back succeeds cleanly.
//
// Usage: batch_cow_gpu_parity [model_dir] [--json-out <path>]
#include "ingine/generator.h"
#include "text/chat.h"

#include "core/gpu_compat.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;

int g_failures = 0;
#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                 \
  } while (0)

std::vector<std::int32_t> pad_prompt_to_len(const std::vector<std::int32_t>& base, int target_len,
                                            const std::vector<std::int32_t>& filler) {
  std::vector<std::int32_t> out = base;
  std::size_t idx = 0;
  while (int(out.size()) < target_len) {
    out.push_back(filler[idx % filler.size()]);
    ++idx;
  }
  out.resize(static_cast<std::size_t>(target_len));
  return out;
}

std::vector<std::int32_t> decode_single_slot(ingine::model::Generator& gen, int slot, std::int32_t first_token,
                                             int steps) {
  std::vector<std::int32_t> out;
  out.reserve(static_cast<std::size_t>(steps));
  out.push_back(first_token);
  for (int i = 1; i < steps; ++i) {
    const ingine::model::BatchSlotStep step_in[1] = {{slot, out.back(), 0}};
    std::int32_t next_tok[1] = {-1};
    gen.step_slots(step_in, next_tok);
    out.push_back(next_tok[0]);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
#ifdef INGINE_MODEL_DIR
  model_dir = INGINE_MODEL_DIR;
#endif
  if (const char* env = std::getenv("INGINE_MODEL_DIR"); env && *env) {
    model_dir = env;
  }
  bool explicit_model_dir = false;
  std::string json_out_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--json-out") {
      if (i + 1 >= argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
        std::fprintf(stderr, "usage: %s [model_dir] [--json-out <path>]\n", argv[0]);
        return 2;
      }
      json_out_path = argv[++i];
    } else if (!arg.empty() && arg[0] != '-') {
      if (explicit_model_dir) {
        std::fprintf(stderr, "usage: %s [model_dir] [--json-out <path>]\n", argv[0]);
        return 2;
      }
      model_dir = arg;
      explicit_model_dir = true;
    } else {
      std::fprintf(stderr, "usage: %s [model_dir] [--json-out <path>]\n", argv[0]);
      return 2;
    }
  }
  if (model_dir.empty() || !std::filesystem::exists(std::filesystem::path(model_dir) / "tokenizer.json")) {
    if (explicit_model_dir) {
      std::fprintf(stderr, "batch_cow_gpu_parity: explicit model dir '%s' missing tokenizer.json\n", model_dir.c_str());
      return 2;
    }
    std::fprintf(stderr, "batch_cow_gpu_parity: model dir '%s' missing tokenizer.json, skipping\n", model_dir.c_str());
    return 77;
  }
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::fprintf(stderr, "batch_cow_gpu_parity: no CUDA device available, skipping\n");
    return 77;
  }
  cudaDeviceProp prop{};
  (void)cudaGetDeviceProperties(&prop, 0);

  const ingine::text::ChatFormat fmt = ingine::text::ChatFormat::load(model_dir);
  const auto base_ids = fmt.tokenizer().encode(
      "System architecture review: paged key-value cache copy-on-write fork invariant check. ", /*special=*/false);
  const auto filler_ids = fmt.tokenizer().encode("alpha beta gamma delta epsilon zeta eta theta ", /*special=*/false);
  CHECK(!base_ids.empty() && !filler_ids.empty());

  const std::vector<std::int32_t> prompt_128 = pad_prompt_to_len(base_ids, 128, filler_ids);
  const std::vector<std::int32_t> prompt_140 = pad_prompt_to_len(base_ids, 140, filler_ids);

  ingine::model::RuntimeOptions opts;
  opts.model_dir = model_dir;
  opts.max_ctx = 1024;
  opts.prefill_chunk = 256;
  opts.dense_fp8 = false;
  opts.kv_fp8 = false;
  opts.prefix_cache = true;
  opts.max_batch = 4;
  auto gen = ingine::model::make_generator(opts);
  CHECK(gen != nullptr);
  CHECK(gen->supports_cow_fork());

  ingine::model::Sampling greedy;
  greedy.temperature = 0.0f;
  greedy.top_p = 1.0f;
  greedy.top_k = 0;

  constexpr int kDecodeSteps = 16;
  Json report = {
      {"gpu_name", std::string(prop.name)},
      {"sm_arch", std::to_string(prop.major) + "." + std::to_string(prop.minor)},
      {"model_id", gen->model_id()},
      {"model_family", gen->model_family()},
      {"supports_cow_fork", gen->supports_cow_fork()},
  };

  // Case 1: Page-aligned 128-token live-frontier CoW fork on real GPU silicon.
  {
    ingine::model::Prompt pr{prompt_128, {}, 0, "cow-gpu-aligned", true, 0};
    std::int32_t first_tok = -1;
    ingine::model::GenerateStats st;
    const int parent_slot = gen->start_slot(pr, kDecodeSteps + 8, greedy, first_tok, st);
    CHECK(parent_slot >= 0);

    const auto fork_res = gen->cow_fork_slot(parent_slot, /*fork_at_tokens=*/-1);
    CHECK(fork_res.child_slot >= 0 && fork_res.child_slot != parent_slot);
    CHECK(fork_res.shared_committed_pages == 2);
    CHECK(fork_res.parent_kv_bytes_copied == 0u);
    CHECK(fork_res.forked_tokens == 128);

    const auto parent_toks = decode_single_slot(*gen, parent_slot, first_tok, kDecodeSteps);
    const auto child_toks = decode_single_slot(*gen, fork_res.child_slot, first_tok, kDecodeSteps);
    const bool exact = (parent_toks == child_toks);
    CHECK(exact);

    gen->release_slot(fork_res.child_slot);
    gen->release_slot(parent_slot);

    report["case1_aligned_128"] = {
        {"shared_committed_pages", fork_res.shared_committed_pages},
        {"parent_kv_bytes_copied", fork_res.parent_kv_bytes_copied},
        {"forked_tokens", fork_res.forked_tokens},
        {"decode_steps", kDecodeSteps},
        {"exact_greedy_parity", exact},
        {"parent_tokens", parent_toks},
        {"child_tokens", child_toks},
    };
    std::printf("  [Case 1 aligned 128] shared_pages=%d copied_bytes=%llu exact=%s\n",
                fork_res.shared_committed_pages, static_cast<unsigned long long>(fork_res.parent_kv_bytes_copied),
                exact ? "EXACT" : "DIFF");
  }

  // Case 2: Partial-tail 140-token live-frontier CoW fork + Case 3: Recurrent-state fail-closed guards.
  {
    ingine::model::Prompt pr{prompt_140, {}, 0, "cow-gpu-tail", true, 0};
    std::int32_t first_tok = -1;
    ingine::model::GenerateStats st;
    const int parent_slot = gen->start_slot(pr, kDecodeSteps + 16, greedy, first_tok, st);
    CHECK(parent_slot >= 0);

    const auto fork_res = gen->cow_fork_slot(parent_slot, /*fork_at_tokens=*/-1);
    CHECK(fork_res.child_slot >= 0 && fork_res.child_slot != parent_slot);
    CHECK(fork_res.shared_committed_pages == 2);
    CHECK(fork_res.parent_kv_bytes_copied == 0u);
    CHECK(fork_res.forked_tokens == 140);

    const auto parent_toks = decode_single_slot(*gen, parent_slot, first_tok, kDecodeSteps);
    const auto child_toks = decode_single_slot(*gen, fork_res.child_slot, first_tok, kDecodeSteps);
    const bool exact = (parent_toks == child_toks);
    CHECK(exact);

    // Case 3: Historical CoW fork & historical snap-back on hybrid SWA+Conv MUST fail closed atomically!
    bool hist_fork_rejected = false;
    try {
      (void)gen->cow_fork_slot(parent_slot, /*fork_at_tokens=*/64);
    } catch (const std::invalid_argument&) {
      hist_fork_rejected = true;
    }
    CHECK(hist_fork_rejected);

    bool hist_snapback_rejected = false;
    try {
      (void)gen->cow_snap_back_slot(parent_slot, /*t_entry=*/64, /*banned_reentry_token=*/parent_toks.back());
    } catch (const std::invalid_argument&) {
      hist_snapback_rejected = true;
    }
    CHECK(hist_snapback_rejected);

    // Frontier snap-back (t_entry == cur_pos) succeeds cleanly with 0 reclaimed pages.
    const int cur_pos = 140 + (kDecodeSteps - 1);
    const auto frontier_sb = gen->cow_snap_back_slot(parent_slot, /*t_entry=*/cur_pos, /*banned_reentry_token=*/-1);
    CHECK(frontier_sb.t_entry == cur_pos);
    CHECK(frontier_sb.pages_reclaimed == 0);

    // Parent and child remain 100% uncorrupted and still match bit-for-bit after failed historical probes!
    const auto parent_after = decode_single_slot(*gen, parent_slot, parent_toks.back(), 4);
    const auto child_after = decode_single_slot(*gen, fork_res.child_slot, child_toks.back(), 4);
    const bool post_guard_exact = (parent_after == child_after);
    CHECK(post_guard_exact);

    gen->release_slot(fork_res.child_slot);
    gen->release_slot(parent_slot);

    report["case2_partial_tail_140"] = {
        {"shared_committed_pages", fork_res.shared_committed_pages},
        {"parent_kv_bytes_copied", fork_res.parent_kv_bytes_copied},
        {"forked_tokens", fork_res.forked_tokens},
        {"decode_steps", kDecodeSteps},
        {"exact_greedy_parity", exact},
        {"parent_tokens", parent_toks},
        {"child_tokens", child_toks},
    };
    report["case3_recurrent_fail_closed"] = {
        {"historical_fork_rejected", hist_fork_rejected},
        {"historical_snapback_rejected", hist_snapback_rejected},
        {"frontier_snapback_t_entry", frontier_sb.t_entry},
        {"frontier_snapback_pages_reclaimed", frontier_sb.pages_reclaimed},
        {"post_guard_decode_exact_parity", post_guard_exact},
        {"parent_after_tokens", parent_after},
        {"child_after_tokens", child_after},
    };
    std::printf("  [Case 2 tail 140] shared_pages=%d copied_bytes=%llu exact=%s | "
                "[Case 3 fail-closed] hist_fork=%s hist_sb=%s post_exact=%s\n",
                fork_res.shared_committed_pages, static_cast<unsigned long long>(fork_res.parent_kv_bytes_copied),
                exact ? "EXACT" : "DIFF", hist_fork_rejected ? "REJECTED" : "FAIL",
                hist_snapback_rejected ? "REJECTED" : "FAIL", post_guard_exact ? "EXACT" : "DIFF");
  }

  const auto cow_st = gen->cow_fork_stats();
  CHECK(cow_st.cow_forks_total == 2u);
  CHECK(cow_st.parent_kv_bytes_copied_on_fork == 0u);
  CHECK(cow_st.parent_pages_shared == 4u);
  report["cow_fork_stats"] = {
      {"cow_forks_total", cow_st.cow_forks_total},
      {"cow_parent_pages_shared", cow_st.parent_pages_shared},
      {"cow_parent_bytes_copied_on_fork", cow_st.parent_kv_bytes_copied_on_fork},
  };
  report["failures"] = g_failures;
  report["passed"] = (g_failures == 0);

  if (!json_out_path.empty()) {
    std::ofstream ofs(json_out_path);
    ofs << report.dump(2) << "\n";
  }
  std::printf(g_failures ? "FAILED (%d checks)\n" : "batch_cow_gpu_parity ok\n", g_failures);
  return g_failures ? 1 : 0;
}
