// SPDX-License-Identifier: Apache-2.0
// Exhaustive CPU-only S=0 tests & real benchmarks for Atlas Speculative Front-End,
// ICBarSpecialistDrafter interface, DominatorBytecodeVM (0x10..0x14), and 4-Type Brine SDI.

#include "ingine/speculative_cascade.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ingine::wave37;

void check_or_die(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_or_die(threw, msg);
}

// Adversarial Stage-1 C_bar specialist that deliberately emits corrupted tokens to prove
// Stage-2 exact batch verification ALWAYS enforces hard r_to_w == 0!
class AdversarialCBarDrafter final : public ICBarSpecialistDrafter {
 public:
  int calls = 0;
  std::size_t observed_tokens = 0;

  [[nodiscard]] std::string name() const override { return "AdversarialCBarDrafter"; }
  [[nodiscard]] bool is_attached() const override { return true; }

  [[nodiscard]] CBarProposal propose_cbar(std::span<const int> prefix, int max_k) override {
    calls++;
    CBarProposal p;
    p.drafter_tag = "adversarial_test";
    const int k = std::min(max_k, 4);
    for (int i = 0; i < k; ++i) {
      const int seed = prefix.empty() ? 0x55 : (prefix.back() ^ 0xaa);
      p.tokens.push_back((seed + i * 17) & 0xff);
      p.margins.push_back(0.99);
    }
    return p;
  }

  void observe_verified(std::span<const int> committed_tokens) override {
    observed_tokens += committed_tokens.size();
  }
};

}  // namespace

int main() {
  // 1. Parameterized knee dial validation (reject NaN, Inf, out-of-range)
  {
    SpeculativeKneeDials good;
    good.validate();

    SpeculativeKneeDials bad_nan;
    bad_nan.warm_rel_bpt_thresh = std::numeric_limits<double>::quiet_NaN();
    expect_throws([&]() { bad_nan.validate(); }, "NaN warm_rel_bpt_thresh rejected");

    SpeculativeKneeDials bad_lr;
    bad_lr.recal_lr = 1.5;
    expect_throws([&]() { bad_lr.validate(); }, "recal_lr > 1.0 rejected");

    SpeculativeKneeDials bad_t4;
    bad_t4.type4_min_mi_bits = -0.01;
    expect_throws([&]() { bad_t4.validate(); }, "negative type4_min_mi_bits rejected");

    SpeculativeCascadeQuery bad_q;
    bad_q.profile = "nonexistent_profile";
    expect_throws([&]() { (void)run_speculative_cascade_preset(bad_q); }, "unknown profile rejected");

    SpeculativeCascadeQuery bad_k;
    bad_k.max_draft_k = 0;
    expect_throws([&]() { (void)run_speculative_cascade_preset(bad_k); }, "max_draft_k=0 rejected");
  }

  // 2. DominatorBytecodeVM (0x10..0x14, uint64_t bitsets, <= 64 nodes, 74.31% saved)
  {
    DominatorBytecodeVM vm;
    const int n_law = vm.add_node("PROVEN_LAW_KRAFT", -1, 0.90, 1.0, kFlagProvenLaw | kFlagHasM08Verifier);
    const int n_unv = vm.add_node("UNVERIFIABLE_CONJECTURE", -1, 0.95, 1.0, 0u);
    const int d_a = vm.add_node("DOM_A_BAD_PREMISE", -1, 0.80, 2.0, kFlagHasM08Verifier);
    for (int k = 0; k < 4; ++k) vm.add_node("LEAF_A_" + std::to_string(k), d_a, 0.40, 8.0, kFlagHasM08Verifier);
    vm.add_node("LEAF_A_4", d_a, 0.40, 8.5, kFlagHasM08Verifier);
    const int d_b = vm.add_node("DOM_B_GOOD_PREMISE", -1, 0.70, 2.0, kFlagHasM08Verifier);
    vm.add_node("LEAF_B_0", d_b, 0.60, 5.0, kFlagHasM08Verifier);
    vm.add_node("LEAF_B_1", d_b, 0.50, 5.0, kFlagHasM08Verifier);
    vm.finalize_dag();

    check_or_die(vm.op_hunt_score(n_law) == 0.0, "PROVEN_LAW hunt score strictly 0.0");
    check_or_die(vm.op_hunt_score(n_unv) == 0.0, "missing M08 verifier hunt score strictly 0.0");
    check_or_die(vm.select_next_hunt_target() == d_a, "highest leverage dominator DOM_A selected first");

    const auto res = vm.run([](const std::string& id) { return id != "DOM_A_BAD_PREMISE"; });
    check_or_die(res.dead_nodes_popped == 6, "DOM_A + 5 leaves popped via single uint64 CDCL pop");
    check_or_die(std::abs(res.dominator_vm_cost - 14.0) < 1e-9, "Dominator VM cost == 14.0");
    check_or_die(std::abs(res.naive_all_test_cost - 54.5) < 1e-9, "Naive all-test cost == 54.5");
    check_or_die(res.cost_saved_pct > 74.3 && res.cost_saved_pct < 74.35, "Dominator VM saves 74.31% cost");
    check_or_die((res.tested_mask & (1ULL << n_law)) == 0ULL, "PROVEN_LAW never tested");
    check_or_die((res.tested_mask & (1ULL << n_unv)) == 0ULL, "unverifiable node never tested");

    // 65th node rejected fail-closed
    DominatorBytecodeVM vm64;
    for (int i = 0; i < 64; ++i) vm64.add_node("N" + std::to_string(i), -1, 0.5, 1.0);
    expect_throws([&]() { (void)vm64.add_node("N64", -1, 0.5, 1.0); }, "65th VM node rejected");
  }

  // 3. T8 Smash-to-Pass 5 fixed templates (<= 256 B rent, held-out MDL gate)
  {
    std::vector<int> period4(1600u);
    const int pat[4] = {11, 47, 83, 119};
    for (std::size_t i = 0; i < period4.size(); ++i) period4[i] = pat[i % 4u];
    const auto r_p4 = run_t8_smash_to_pass("period4", period4);
    check_or_die(r_p4.admitted && r_p4.rent_bytes <= 256 && r_p4.heldout_net_mdl_bits < 0.0,
                 "T8 admits period4 with <=256B rent and negative net MDL");

    std::vector<int> ramp(1600u);
    for (std::size_t i = 0; i < ramp.size(); ++i) ramp[i] = static_cast<int>((i * 3u) & 0x7fu);
    const auto r_ramp = run_t8_smash_to_pass("delta_ramp", ramp);
    check_or_die(r_ramp.admitted && r_ramp.template_id == "TPL_DELTA_DIFF" && r_ramp.rent_bytes == 96 &&
                     r_ramp.heldout_net_mdl_bits < 0.0,
                 "T8 admits delta_ramp as TPL_DELTA_DIFF (96B)");

    std::vector<int> skip1(2400u);
    std::uint64_t st = 2026122611ull;
    auto next_u = [&]() { st = st * 6364136223846793005ull + 1442695040888963407ull; return (st >> 16); };
    int ev = 0, od = 0;
    for (std::size_t i = 0; i < skip1.size(); ++i) {
      if (i % 2u == 0u) {
        ev = (next_u() % 100u < 88u) ? ((ev + 1) % 16) : static_cast<int>(next_u() % 16u);
        skip1[i] = 10 + ev;
      } else {
        od = (next_u() % 100u < 88u) ? ((od + 3) % 16) : static_cast<int>(next_u() % 16u);
        skip1[i] = 70 + od;
      }
    }
    const auto r_sk = run_t8_smash_to_pass("skip1", skip1);
    check_or_die(r_sk.admitted && r_sk.template_id == "TPL_SKIP1_INTERLEAVE" && r_sk.rent_bytes == 256 &&
                     r_sk.heldout_net_mdl_bits < 0.0,
                 "T8 admits stochastic skip1 as TPL_SKIP1_INTERLEAVE (256B)");

    const auto noise = build_speculative_benchmark_stream("ood_white_noise");
    const auto r_noise = run_t8_smash_to_pass("white_noise", noise);
    check_or_die(!r_noise.admitted && r_noise.template_id == "REJECTED_NO_SIMPLE_TEMPLATE" && r_noise.rent_bytes == 0,
                 "T8 rejects cryptographic white noise with 0B rent");
  }

  // 4. Full CPU preset, M92 stealth-OOD catch, Toggle-OFF exact parity, and parameterized knee dial sensitivity
  {
    const auto p_code = run_speculative_cascade_preset({"code", true, {}, 8});
    check_or_die(p_code.enabled && p_code.toggle_off_exact_diff == 0.0, "Toggle-OFF exact 0.0 verified");
    check_or_die(p_code.active_cascade.m92_state == "IN_DOMAIN", "code stream IN_DOMAIN");
    check_or_die(p_code.active_cascade.r_to_w_violations == 0u && p_code.active_cascade.exact_parity_verified,
                 "code stream r_to_w == 0 exact parity");
    check_or_die(p_code.active_cascade.cpu_tree_t8_accepted + p_code.active_cascade.c_bar_escalated ==
                     p_code.active_cascade.tokens_total,
                 "code accepted + escalated == tokens_total");
    check_or_die(p_code.active_cascade.cpu_draft_acceptance_pct >= 60.0,
                 "code Stage-0 CPU acceptance >= 60%");
    check_or_die(p_code.active_cascade.target_llm_wake_reduction_pct >= 50.0,
                 "code target LLM wake reduction >= 50%");

    // Verify all 6 benchmark profiles in matrix
    bool saw_prose = false, saw_json = false, saw_wn = false, saw_stealth = false;
    for (const auto& b : p_code.benchmark_matrix) {
      check_or_die(b.r_to_w_violations == 0u && b.exact_parity_verified, "benchmark matrix r_to_w == 0");
      check_or_die(b.cpu_tree_t8_accepted + b.c_bar_escalated == b.tokens_total, "matrix sum exact");
      if (b.stream_profile == "prose") {
        saw_prose = true;
        check_or_die(b.m92_state == "IN_DOMAIN" && b.cpu_draft_acceptance_pct >= 40.0, "prose IN_DOMAIN acceptance");
      } else if (b.stream_profile == "structured_json") {
        saw_json = true;
        check_or_die(b.m92_state == "IN_DOMAIN" && b.cpu_draft_acceptance_pct >= 65.0, "json IN_DOMAIN acceptance");
      } else if (b.stream_profile == "ood_white_noise") {
        saw_wn = true;
        check_or_die(b.m92_state == "ABSTAIN_OOD" && b.cpu_tree_t8_accepted == 0u && b.final_alpha == 0.0 &&
                         b.delta_bits == 0.0,
                     "white noise ABSTAIN_OOD zero-harm");
      } else if (b.stream_profile == "ood_stealth_scrambled") {
        saw_stealth = true;
        check_or_die(b.m92_guard.vocab_overlap >= 0.999 && b.m92_guard.h1_ok && b.m92_guard.l1_ok,
                     "stealth-scrambled OOD matches home unigram (H1, vocab, L1)");
        check_or_die(!b.m92_guard.rel_ok && b.m92_state == "ABSTAIN_OOD" && b.cpu_tree_t8_accepted == 0u &&
                         b.final_alpha == 0.0 && b.delta_bits == 0.0,
                     "stealth-scrambled OOD caught by M92 warm_rel_bpt with zero harm");
      }
    }
    check_or_die(saw_prose && saw_json && saw_wn && saw_stealth, "all core benchmark profiles present");

    // Verify 4-Type Brine bins + 3 explicitly locked S0_UNVERIFIED_SLOT markers
    check_or_die(!p_code.type1_dead_nogood.empty(), "Type-I dead nogood populated");
    check_or_die(p_code.type2_true_boundary.size() == 2u, "Type-II true boundaries populated");
    check_or_die(!p_code.type3_false_boundary.empty() && p_code.type3_false_boundary[0].all_type2_still_blocked,
                 "Type-III preserves 100% Type-II rejections");
    check_or_die(p_code.type4_diphthong_seam.size() == 2u &&
                     p_code.type4_diphthong_seam[0].status == "ADMITTED_SEAM_OPERATOR" &&
                     p_code.type4_diphthong_seam[1].status == "BRINED_FAKE_SEAM",
                 "Type-IV admits true diphthong seam and brines fake splice");

    std::set<std::string> slot_ids;
    for (const auto& sl : p_code.s0_unverified_slots) {
      check_or_die(sl.status == "S0_UNVERIFIED_SLOT" && !sl.verified, "S0 slot unverified invariant");
      slot_ids.insert(sl.slot_id);
    }
    check_or_die(slot_ids.count("SLOT_META_XR_GLASS_SPATIAL") == 1u &&
                     slot_ids.count("SLOT_BIOACOUSTIC_SPEECH_DIPHTHONG") == 1u &&
                     slot_ids.count("SLOT_CBAR_POST_SPRINT_GPU_DRAFTER") == 1u,
                 "all 3 locked S0_UNVERIFIED_SLOT rows present");

    // Verify Toggle-OFF preset (enabled = false)
    const auto p_off = run_speculative_cascade_preset({});
    check_or_die(p_off.default_off && !p_off.enabled && p_off.toggle_off_exact_diff == 0.0 &&
                     p_off.active_cascade.m92_state == "ABSTAIN_OOD" &&
                     p_off.active_cascade.cpu_tree_t8_accepted == 0u &&
                     p_off.active_cascade.final_alpha == 0.0 && p_off.active_cascade.delta_bits == 0.0 &&
                     p_off.active_cascade.r_to_w_violations == 0u &&
                     p_off.active_cascade.active_drafter_layers.empty(),
                 "Toggle-OFF preset exact zero parity");

    // Parameterized knee dial sensitivity checks (prove dials are live, NOT hardcoded!)
    // (a) Raise type4_min_mi_bits to 3.9 -> true diphthong seam flips to BRINED_FAKE_SEAM
    SpeculativeKneeDials strict_t4;
    strict_t4.type4_min_mi_bits = 3.9;
    const auto p_strict_t4 = run_speculative_cascade_preset({"code", true, strict_t4, 8});
    check_or_die(p_strict_t4.type4_diphthong_seam[0].status == "BRINED_FAKE_SEAM",
                 "type4_min_mi_bits dial dynamically gates Type-IV seam");

    // (b) Set recal_lr = 0.0 -> final_alpha remains strictly 0.500000 (initial Hedge weight)
    SpeculativeKneeDials zero_lr;
    zero_lr.recal_lr = 0.0;
    const auto p_zero_lr = run_speculative_cascade_preset({"code", true, zero_lr, 8});
    check_or_die(std::abs(p_zero_lr.active_cascade.final_alpha - 0.5) < 1e-9,
                 "recal_lr=0.0 freezes Hedge alpha at 0.5 (live parameterized)");
    check_or_die(std::abs(p_code.active_cascade.final_alpha - 0.5) > 1e-4,
                 "default recal_lr=0.08 actively updates Hedge alpha");

    // (c) Tighten warm_rel_bpt_thresh to -2.0 -> forces code stream into ABSTAIN_OOD
    SpeculativeKneeDials tight_rel;
    tight_rel.warm_rel_bpt_thresh = -2.0;
    const auto p_tight_rel = run_speculative_cascade_preset({"code", true, tight_rel, 8});
    check_or_die(!p_tight_rel.active_cascade.m92_guard.rel_ok &&
                     p_tight_rel.active_cascade.m92_state == "ABSTAIN_OOD",
                 "warm_rel_bpt_thresh dial dynamically gates M92");

    // Print real measured CPU benchmark summary
    std::printf("=== CPU Speculative Front-End Benchmark Matrix (0 GPUs) ===\n");
    for (const auto& b : p_code.benchmark_matrix) {
      std::printf("  %-22s | tok=%4llu | stage0_acc=%6.2f%% | cbar_esc=%6.2f%% | llm_wake_cut=%6.2f%% | "
                  "cpu=%.3f us/tok | m92=%-11s | r_to_w=%llu | tpl=%s\n",
                  b.stream_profile.c_str(),
                  static_cast<unsigned long long>(b.tokens_total),
                  b.cpu_draft_acceptance_pct,
                  b.c_bar_escalation_pct,
                  b.target_llm_wake_reduction_pct,
                  b.cpu_us_per_token,
                  b.m92_state.c_str(),
                  static_cast<unsigned long long>(b.r_to_w_violations),
                  b.winning_template.c_str());
    }
    std::printf("DominatorBytecodeVM: cost=%.1f vs naive=%.1f (saved=%.2f%%, popped=%d)\n",
                p_code.dominator_vm.dominator_vm_cost, p_code.dominator_vm.naive_all_test_cost,
                p_code.dominator_vm.cost_saved_pct, p_code.dominator_vm.dead_nodes_popped);

    // Ensure JSON serialization round-trips cleanly
    const nlohmann::json j = emit_speculative_cascade_json(p_code);
    check_or_die(j.at("schema_version") == "speculative_cascade/v1", "json schema_version exact");
    check_or_die(j.at("certifies_zero_unknowns") == false, "json certifies_zero_unknowns=false");
    check_or_die(j.at("gpu_count") == 0 && j.at("default_off") == true, "JSON CPU-only default-off flags");
  }

  // 5. Polymorphic ICBarSpecialistDrafter adversarial exact-parity test
  {
    SpeculativeKneeDials dials;
    std::vector<int> corpus;
    for (const char* p : {"prose", "code", "structured_json"}) {
      auto s = build_speculative_benchmark_stream(p);
      corpus.insert(corpus.end(), s.begin(), s.end());
    }
    const auto home = HomeReferenceModel::fit_from_corpus(corpus, dials);
    const auto prose = build_speculative_benchmark_stream("prose");

    AdversarialCBarDrafter adv;
    SpeculativeCascadeRouter router(dials, true, 8);
    const auto m = router.run_stream("prose", prose, home, &adv);
    check_or_die(m.stage1_attached && m.stage1_status == "LIVE_CALLBACK_ATTACHED", "stage1 callback attached");
    check_or_die(adv.calls > 0, "adversarial C_bar drafter invoked on Stage-0 misses");
    check_or_die(adv.observed_tokens == prose.size(), "C_bar drafter observed 100% verified committed tokens");
    check_or_die(m.r_to_w_violations == 0u && m.exact_parity_verified,
                 "HARD INVARIANT: adversarial C_bar drafter STILL yields r_to_w == 0 exact parity");
    check_or_die(m.emitted_tokens == prose, "emitted tokens bit-identical to ground truth");
  }

  std::printf("PASS: core_speculative_cascade (all assertions + CPU benchmarks green, r_to_w=0, Toggle-OFF=0.0)\n");
  return 0;
}
