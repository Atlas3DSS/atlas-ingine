// CPU-only CTest + ASan/UBSan verification suite for Paged Experts (#815):
//   1. Paper 2 expert_cleave_atlas.json loader (census L0, Kimi 0, legacy scores/router_hits, fail-closed)
//   2. Domain-warm initial residency planner (monotone lastuse, tie-breaking, bijection)
//   3. 20,000-step multi-config LRU decide fuzzer (duplicates, padding, boundary unique==K)
//   4. 25,000-step interleaved decide + next-layer precopy_plan fuzzer (SigmoidBias + Softmax, tally conservation)
//   5. Domain-warm residency vs cold LRU under Zipfian code/math + abrupt out-of-domain prose shift
//   6. Narrow-grid block heuristic check
#include "model/paged_expert_policy.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ingine::model;

namespace {

#define CHECK(cond)                                                                                   \
  do {                                                                                                \
    if (!(cond)) {                                                                                    \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                            \
      std::exit(1);                                                                                   \
    }                                                                                                 \
  } while (0)

void test_warm_atlas_loader() {
  const fs::path tmp_dir = fs::temp_directory_path() / "ingine_test_paged_experts_815";
  fs::create_directories(tmp_dir);

  // 1a. Paper 2 census format: layers["L0"]..layers["L3"] with E_cm, E_orth_cm, E_prose, E_total_all
  {
    const fs::path p = tmp_dir / "census_atlas.json";
    nlohmann::json j;
    j["slug"] = "test_moe";
    for (int l = 0; l < 4; ++l) {
      std::vector<double> e_cm(16), e_orth_cm(16), e_prose(16), e_tot(16);
      for (int e = 0; e < 16; ++e) {
        e_cm[std::size_t(e)] = double((e + l) % 16) * 10.0;
        e_orth_cm[std::size_t(e)] = double((15 - e) + l) * 3.0;
        e_prose[std::size_t(e)] = double((e * 7 + l) % 16) * 5.0;
        e_tot[std::size_t(e)] = e_cm[std::size_t(e)] + e_prose[std::size_t(e)];
      }
      j["layers"]["L" + std::to_string(l)] = {
          {"E_cm", e_cm}, {"E_orth_cm", e_orth_cm}, {"E_prose", e_prose}, {"E_total_all", e_tot}};
    }
    std::ofstream(p) << j.dump();

    bool loaded = false;
    const auto sc_cm = load_warm_atlas_scores(p, WarmAtlasDomain::CodeMath, 4, 16, {}, &loaded);
    CHECK(loaded);
    CHECK(sc_cm.size() == 4 && sc_cm[0].size() == 16);
    CHECK(std::fabs(sc_cm[0][15] - 150.0f) < 1e-4f);
    CHECK(std::fabs(sc_cm[1][14] - 150.0f) < 1e-4f);

    const auto sc_orth = load_warm_atlas_scores(p, WarmAtlasDomain::OrthCodeMath, 4, 16, {}, &loaded);
    CHECK(loaded);
    CHECK(std::fabs(sc_orth[0][0] - 45.0f) < 1e-4f);

    const auto sc_prose = load_warm_atlas_scores(p, WarmAtlasDomain::Prose, 4, 16, {}, &loaded);
    CHECK(loaded);
    CHECK(std::fabs(sc_prose[0][1] - 35.0f) < 1e-4f);

    // Verify Paper 2 warm residency seeding puts top-K domain experts in slots 0..K-1 with monotone lastuse K..1
    const auto init = plan_initial_residency(sc_cm[0], 16, 4, true);
    CHECK(init.slot_expert[0] == 15);
    CHECK(init.slot_expert[1] == 14);
    CHECK(init.slot_expert[2] == 13);
    CHECK(init.slot_expert[3] == 12);
    CHECK(init.slot_lastuse[0] == 4);
    CHECK(init.slot_lastuse[3] == 1);
    CHECK(init.expert_slot[15] == 0);
    CHECK(init.expert_slot[0] == -1);
  }

  // 1b. Paper 2 Kimi format: layers["0"] with cm_e_tot / prose_e_tot
  {
    const fs::path p = tmp_dir / "kimi_atlas.json";
    nlohmann::json j;
    for (int l = 0; l < 2; ++l) {
      std::vector<double> cm(8), pr(8);
      for (int e = 0; e < 8; ++e) {
        cm[std::size_t(e)] = double(e + 1);
        pr[std::size_t(e)] = double(8 - e);
      }
      j["layers"][std::to_string(l)] = {{"cm_e_tot", cm}, {"prose_e_tot", pr}};
    }
    std::ofstream(p) << j.dump();
    bool loaded = false;
    const auto sc = load_warm_atlas_scores(p, WarmAtlasDomain::Prose, 2, 8, {}, &loaded);
    CHECK(loaded);
    CHECK(std::fabs(sc[0][0] - 8.0f) < 1e-4f);
    CHECK(std::fabs(sc[0][7] - 1.0f) < 1e-4f);
  }

  // 1c. Legacy scores array format + router-bias fallback + fail-closed error handling
  {
    const fs::path p = tmp_dir / "legacy_scores.json";
    nlohmann::json j;
    j["scores"] = {{1.0, 5.0, 2.0, 9.0}, {4.0, 3.0, 2.0, 1.0}};
    std::ofstream(p) << j.dump();
    bool loaded = false;
    const auto sc = load_warm_atlas_scores(p, WarmAtlasDomain::CodeMath, 2, 4, {}, &loaded);
    CHECK(loaded && std::fabs(sc[0][3] - 9.0f) < 1e-4f);

    // Fallback when path empty
    bool fb_loaded = true;
    const std::vector<std::vector<float>> rb = {{-2.0f, 0.0f, 3.0f, 1.0f}};
    const auto fb = load_warm_atlas_scores({}, WarmAtlasDomain::CodeMath, 1, 4, rb, &fb_loaded);
    CHECK(!fb_loaded);
    CHECK(fb[0][2] > fb[0][3] && fb[0][3] > fb[0][1] && fb[0][1] > fb[0][0]);

    // Fail-closed on invalid domain & wrong layer count
    bool threw = false;
    try {
      (void)parse_warm_atlas_domain("bogus_domain");
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
      (void)load_warm_atlas_scores(p, WarmAtlasDomain::CodeMath, 3, 4, {});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
  }

  fs::remove_all(tmp_dir);
  std::printf("[PASS] test_warm_atlas_loader\n");
}

void test_lru_decide_fuzz() {
  struct Cfg {
    int E, K, T, steps;
  };
  const std::vector<Cfg> cfgs = {
      {16, 8, 8, 3000},
      {32, 12, 8, 3000},
      {64, 16, 16, 3000},
      {128, 8, 8, 3000},    // tightest possible: K == TOP_K!
      {128, 32, 16, 4000},
      {128, 64, 64, 4000},  // M=8 verify full width
  };
  std::mt19937 rng(20261202u);

  for (const Cfg& c : cfgs) {
    PagedResidencyModel m(c.E, c.K);
    std::vector<float> dummy_scores(std::size_t(c.E), 0.0f);
    m.seed(plan_initial_residency(dummy_scores, c.E, c.K, false));
    std::uint64_t total_valid = 0;

    for (int st = 0; st < c.steps; ++st) {
      std::vector<std::int32_t> topk(std::size_t(c.T), -1);
      // Generate up to min(T, K) unique experts, mixing duplicates and negative padding entries.
      const int n_unique = 1 + int(rng() % std::uint32_t(std::min(c.T, c.K)));
      std::vector<int> pool(std::size_t(c.E));
      std::iota(pool.begin(), pool.end(), 0);
      std::shuffle(pool.begin(), pool.end(), rng);
      for (int i = 0; i < c.T; ++i) {
        if ((rng() % 11u) == 0u) {
          topk[std::size_t(i)] = -1;  // padding
        } else {
          const int pick = (i < n_unique) ? i : int(rng() % std::uint32_t(n_unique));
          topk[std::size_t(i)] = pool[std::size_t(pick)];
          ++total_valid;
        }
      }

      const auto plan = m.decide(topk);
      m.check_invariants();
      CHECK(plan.count <= c.K);
      CHECK(int(plan.src.size()) == plan.count && int(plan.dst.size()) == plan.count);

      // Every valid routed expert MUST now be resident at its exact run_ids slot (never evicted mid-step!).
      for (int i = 0; i < c.T; ++i) {
        const int e = topk[std::size_t(i)];
        const int sl = plan.run_ids[std::size_t(i)];
        if (e < 0) {
          CHECK(sl == 0);
        } else {
          CHECK(sl >= 0 && sl < c.K);
          CHECK(m.slot_expert()[std::size_t(sl)] == e);
          CHECK(m.expert_slot()[std::size_t(e)] == sl);
          CHECK(m.slot_lastuse()[std::size_t(sl)] == m.step());
        }
      }
    }
    CHECK(m.hits() + m.misses() == total_valid);
  }
  std::printf("[PASS] test_lru_decide_fuzz (20,000 steps across 6 E/K/T configs)\n");
}

void test_interleaved_decide_and_precopy_fuzz() {
  std::mt19937 rng(8152026u);
  std::normal_distribution<float> nd(0.0f, 1.5f);

  for (int mode_i = 0; mode_i < 2; ++mode_i) {
    const PagedRoutingMode mode = (mode_i == 0) ? PagedRoutingMode::SigmoidBias : PagedRoutingMode::Softmax;
    for (int max_c : {0, 1, 3, 8}) {
      for (float margin : {0.0f, 0.05f, 0.25f}) {
        const int E = 128, K = 24, top_k = 8;
        PagedResidencyModel m(E, K);
        std::vector<float> zero_s(std::size_t(E), 0.0f);
        m.seed(plan_initial_residency(zero_s, E, K, false));

        std::vector<float> bias(static_cast<std::size_t>(E), 0.0f);
        for (int e = 0; e < E; ++e) bias[std::size_t(e)] = 0.2f * nd(rng);

        for (int step = 0; step < 1000; ++step) {
          std::vector<float> pred_logits(static_cast<std::size_t>(E), 0.0f);
          for (int e = 0; e < E; ++e) pred_logits[std::size_t(e)] = nd(rng);

          // Plan pre-copy for next step.
          const auto pre = m.precopy_plan(pred_logits, &bias, mode, top_k, margin, max_c);
          m.check_invariants();
          CHECK(pre.count >= 0 && pre.count <= max_c);
          for (int j = 0; j < pre.count; ++j) {
            CHECK(m.slot_expert()[std::size_t(pre.dst[std::size_t(j)])] == pre.src[std::size_t(j)]);
            CHECK(m.expert_slot()[std::size_t(pre.src[std::size_t(j)])] == pre.dst[std::size_t(j)]);
          }

          // Actual next-step routing: 50% noisy perturbation of pred_logits, 50% completely independent!
          std::vector<float> true_logits = pred_logits;
          if ((step & 1) == 0) {
            for (int e = 0; e < E; ++e) true_logits[std::size_t(e)] += 0.35f * nd(rng);
          } else {
            for (int e = 0; e < E; ++e) true_logits[std::size_t(e)] = nd(rng);
          }
          // Select exact top-8 routed experts.
          std::vector<int> order(static_cast<std::size_t>(E), 0);
          std::iota(order.begin(), order.end(), 0);
          std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
            const float sa = (mode == PagedRoutingMode::SigmoidBias)
                                 ? (1.0f / (1.0f + std::exp(-true_logits[std::size_t(a)])) + bias[std::size_t(a)])
                                 : true_logits[std::size_t(a)];
            const float sb = (mode == PagedRoutingMode::SigmoidBias)
                                 ? (1.0f / (1.0f + std::exp(-true_logits[std::size_t(b)])) + bias[std::size_t(b)])
                                 : true_logits[std::size_t(b)];
            return (sa != sb) ? (sa > sb) : (a < b);
          });
          std::vector<std::int32_t> topk(order.begin(), order.begin() + top_k);

          const auto dec = m.decide(topk);
          m.check_invariants();
          for (int j = 0; j < top_k; ++j) {
            const int sl = dec.run_ids[std::size_t(j)];
            CHECK(m.slot_expert()[std::size_t(sl)] == topk[std::size_t(j)]);
          }
        }

        // Flush final tally via zero-copy plan call so planned == used + wasted exactly!
        std::vector<float> zlog(std::size_t(E), 0.0f);
        (void)m.precopy_plan(zlog, &bias, mode, top_k, 0.0f, 0);
        const auto& pc = m.precopy_counts();
        CHECK(pc[0] == pc[1] + pc[2]);  // exact conservation: planned == used + wasted!
        if (max_c == 0) CHECK(pc[0] == 0);
      }
    }
  }
  std::printf("[PASS] test_interleaved_decide_and_precopy_fuzz (24,000 steps, SigmoidBias + Softmax, exact tally)\n");
}

void test_paper2_domain_warm_vs_cold_lru() {
  const int E = 128, K = 32, top_k = 8;
  // Code/math experts concentrated in indices [64..95]; prose experts in [96..127].
  std::vector<float> cm_scores(std::size_t(E), 1.0f);
  for (int e = 64; e < 96; ++e) cm_scores[std::size_t(e)] = 100.0f + float(96 - e);

  PagedResidencyModel cold(E, K);
  cold.seed(plan_initial_residency(cm_scores, E, K, false));  // neutral 0..31

  PagedResidencyModel warm(E, K);
  warm.seed(plan_initial_residency(cm_scores, E, K, true));   // Paper 2 domain-warm 64..95

  std::mt19937 rng(42u);
  // Phase 1: 128 steps of in-domain code/math routing inside [64..95]
  for (int st = 0; st < 128; ++st) {
    std::vector<int> pool(32);
    std::iota(pool.begin(), pool.end(), 64);
    std::shuffle(pool.begin(), pool.end(), rng);
    std::vector<std::int32_t> topk(pool.begin(), pool.begin() + top_k);
    (void)cold.decide(topk);
    (void)warm.decide(topk);
  }
  CHECK(warm.misses() == 0);          // Paper 2 domain-warm has ZERO cold misses in-domain!
  CHECK(cold.misses() >= 32);         // Cold LRU had to fault in all 32 domain experts!

  // Phase 2: abrupt out-of-domain shift to prose [96..127] — warm must fault in cleanly with zero corruption!
  for (int st = 0; st < 128; ++st) {
    std::vector<int> pool(32);
    std::iota(pool.begin(), pool.end(), 96);
    std::shuffle(pool.begin(), pool.end(), rng);
    std::vector<std::int32_t> topk(pool.begin(), pool.begin() + top_k);
    const auto d = warm.decide(topk);
    warm.check_invariants();
    for (int j = 0; j < top_k; ++j) {
      CHECK(warm.slot_expert()[std::size_t(d.run_ids[std::size_t(j)])] == topk[std::size_t(j)]);
    }
  }
  CHECK(warm.misses() <= 32);  // Once prose faults in, zero further thrashing!
  std::printf("[PASS] test_paper2_domain_warm_vs_cold_lru (in-domain warm_misses=0 vs cold_misses=%llu)\n",
              static_cast<unsigned long long>(cold.misses()));
}

void test_precopy_blocks_heuristic() {
  CHECK(default_precopy_gather_blocks(20) == 10);
  CHECK(default_precopy_gather_blocks(4) == 4);
  CHECK(default_precopy_gather_blocks(70) == 16);   // RTX 5070 Ti -> 16
  CHECK(default_precopy_gather_blocks(82) == 16);   // RTX 3090 -> 16
  CHECK(default_precopy_gather_blocks(128) == 16);  // RTX 4090 -> 16
  CHECK(default_precopy_gather_blocks(188) == 16);  // RTX PRO 6000 -> 16
  std::printf("[PASS] test_precopy_blocks_heuristic\n");
}

}  // namespace

int main() {
  test_warm_atlas_loader();
  test_lru_decide_fuzz();
  test_interleaved_decide_and_precopy_fuzz();
  test_paper2_domain_warm_vs_cold_lru();
  test_precopy_blocks_heuristic();
  std::printf("ALL Paged Experts CPU tests PASSED.\n");
  return 0;
}
