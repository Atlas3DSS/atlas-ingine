// SPDX-License-Identifier: Apache-2.0
// Exhaustive S=0 verification for Pure-C99 Layer-0 POMDP Belief ISA,
// 12B Baird-Centered 6-Gon QMDP Leaf, and Pre-Deployment Twin Counterfactual Probe.

#include "ingine/atlas_layer0_belief_isa.h"
#include "ingine/belief_isa.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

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

}  // namespace

int main() {
  // 1. C99 OP_BAYES_BDMSM_UPDATE: simplex conservation, aliasing, NULL/bounds, NaN/negative sanitization
  {
    const double kappa[2 * 3 * 3] = {
        0.90, 0.05, 0.05,
        0.05, 0.90, 0.05,
        0.05, 0.05, 0.90,
        0.70, 0.05, 0.25,
        0.05, 0.90, 0.05,
        0.05, 0.05, 0.90,
    };
    const double nu[3 * 3] = {
        0.85,  0.075, 0.075,
        0.075, 0.85,  0.075,
        0.075, 0.075, 0.85,
    };
    const AtlasPOMDPKernel kern{3, 2, 3, kappa, nu};

    double b_out[3] = {0.0, 0.0, 0.0};
    const double b_init[3] = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    check_or_die(atlas_op_bayes_bdmsm_update(nullptr, b_init, 0, 0, b_out) == -1, "null kern");
    check_or_die(atlas_op_bayes_bdmsm_update(&kern, nullptr, 0, 0, b_out) == -1, "null b_in");
    check_or_die(atlas_op_bayes_bdmsm_update(&kern, b_init, 0, 0, nullptr) == -1, "null b_out");
    check_or_die(atlas_op_bayes_bdmsm_update(&kern, b_init, -1, 0, b_out) == -1, "neg action");
    check_or_die(atlas_op_bayes_bdmsm_update(&kern, b_init, 2, 0, b_out) == -1, "oob action");
    check_or_die(atlas_op_bayes_bdmsm_update(&kern, b_init, 0, 3, b_out) == -1, "oob obs");

    // In-place aliasing (b_in == b_out) matches separate output bit-for-bit
    double b_alias[3] = {0.5, 0.3, 0.2};
    double b_sep[3] = {0.0, 0.0, 0.0};
    check_or_die(atlas_op_bayes_bdmsm_update(&kern, b_alias, 1, 2, b_sep) == 0, "sep update");
    check_or_die(atlas_op_bayes_bdmsm_update(&kern, b_alias, 1, 2, b_alias) == 0, "alias update");
    for (int i = 0; i < 3; ++i) {
      check_or_die(b_alias[i] == b_sep[i], "alias bit-exact");
    }
    check_or_die(std::abs(b_alias[0] + b_alias[1] + b_alias[2] - 1.0) <= 1e-15, "alias simplex");

    // Poisoned negative/NaN b_in triggers uniform safe reset (rc=1)
    const double b_poison[3] = {-5.0, std::numeric_limits<double>::quiet_NaN(), 0.0};
    check_or_die(atlas_op_bayes_bdmsm_update(&kern, b_poison, 0, 0, b_out) == 1, "poison uniform reset");
    for (int i = 0; i < 3; ++i) {
      check_or_die(std::abs(b_out[i] - 1.0 / 3.0) <= 1e-15, "uniform reset value");
    }
  }

  // 2. C99 OP_BISIM_QUOTIENT_AUDIT: Fig. 2a ladder + fail-closed invalid block_of & NaN
  {
    const auto p_triv = make_quotient_ladder_pomdp("trivial");
    const auto p_rew = make_quotient_ladder_pomdp("reward_state");
    const auto p_full = make_quotient_ladder_pomdp("full_state");
    const int blocks[3] = {0, 0, 1};

    const AtlasPOMDPKernel kt{3, 3, 3, p_triv.kappa.data(), p_triv.nu.data()};
    const AtlasPOMDPKernel kr{3, 3, 3, p_rew.kappa.data(), p_rew.nu.data()};
    const AtlasPOMDPKernel kf{3, 3, 3, p_full.kappa.data(), p_full.nu.data()};

    check_or_die(atlas_op_bisim_quotient_audit(&kt, p_triv.reward_a_s.data(), blocks, 2) <= 1e-12, "trivial lumpable");
    check_or_die(atlas_op_bisim_quotient_audit(&kr, p_rew.reward_a_s.data(), blocks, 2) <= 1e-12, "reward_state lumpable");
    check_or_die(atlas_op_bisim_quotient_audit(&kf, p_full.reward_a_s.data(), blocks, 2) > 0.015, "full_state non-lumpable");

    // Out-of-range block_of fails closed (>= 1e6)
    const int bad_blocks[3] = {-1, -1, -1};
    check_or_die(atlas_op_bisim_quotient_audit(&kt, p_triv.reward_a_s.data(), bad_blocks, 2) >= 1e6, "bad block fail-closed");

    // NaN reward fails closed (>= 1e6)
    auto nan_rew = p_triv.reward_a_s;
    nan_rew[0] = std::numeric_limits<double>::quiet_NaN();
    check_or_die(atlas_op_bisim_quotient_audit(&kt, nan_rew.data(), blocks, 2) >= 1e6, "nan reward fail-closed");

    // NaN kappa fails closed (>= 1e6)
    auto nan_kap = p_triv.kappa;
    nan_kap[1] = std::numeric_limits<double>::quiet_NaN();
    const AtlasPOMDPKernel knan{3, 3, 3, nan_kap.data(), p_triv.nu.data()};
    check_or_die(atlas_op_bisim_quotient_audit(&knan, p_triv.reward_a_s.data(), blocks, 2) >= 1e6, "nan kappa fail-closed");

    // Zero-action kernel fails closed (>= 1e6)
    const AtlasPOMDPKernel k_zero_a{3, 0, 3, p_triv.kappa.data(), p_triv.nu.data()};
    check_or_die(atlas_op_bisim_quotient_audit(&k_zero_a, p_triv.reward_a_s.data(), blocks, 2) >= 1e6, "zero actions fail-closed");
  }

  // 3. C99 OP_VL_BEHAVIOR_CLAMP: Toggle-OFF, high-bit mask, NaN forbidden block, overflow, all-forbidden
  {
    const double p_in[2] = {0.3, 0.7};
    double p_out[2] = {0.0, 0.0};
    int blocked = 0;

    const AtlasVLBehaviorGate g_off{(1u << 1), 0};
    check_or_die(atlas_op_vl_behavior_clamp(&g_off, p_in, 2, p_out, &blocked) == 0, "toggle-off rc");
    check_or_die(blocked == 0 && p_out[0] == p_in[0] && p_out[1] == p_in[1], "toggle-off exact");

    // High-bit mask >= n_actions => effective mask 0 => 0.0 collateral drift
    const AtlasVLBehaviorGate g_high{(1u << 5), 1};
    check_or_die(atlas_op_vl_behavior_clamp(&g_high, p_in, 2, p_out, &blocked) == 0, "high-bit rc");
    check_or_die(blocked == 0 && p_out[0] == p_in[0] && p_out[1] == p_in[1], "high-bit zero drift");

    // NaN on forbidden action triggers blocked=1
    const AtlasVLBehaviorGate g_block1{(1u << 1), 1};
    const double p_nan_forb[2] = {0.4, std::numeric_limits<double>::quiet_NaN()};
    check_or_die(atlas_op_vl_behavior_clamp(&g_block1, p_nan_forb, 2, p_out, &blocked) == 0, "nan forb rc");
    check_or_die(blocked == 1 && p_out[0] == 1.0 && p_out[1] == 0.0, "nan forb blocked");

    // Extreme overflow inputs (1e308 + 1e308 -> INF) rescale cleanly onto simplex
    const AtlasVLBehaviorGate g_block2{(1u << 2), 1};
    const double p_huge[3] = {1e308, 1e308, 0.5};
    double p_huge_out[3] = {0.0, 0.0, 0.0};
    check_or_die(atlas_op_vl_behavior_clamp(&g_block2, p_huge, 3, p_huge_out, &blocked) == 0, "huge overflow rc");
    check_or_die(blocked == 1 && p_huge_out[2] == 0.0, "huge forbidden zero");
    check_or_die(std::abs(p_huge_out[0] - 0.5) <= 1e-12 && std::abs(p_huge_out[1] - 0.5) <= 1e-12, "huge simplex");

    // All actions forbidden => fail closed -2
    const AtlasVLBehaviorGate g_all{0x3u, 1};
    check_or_die(atlas_op_vl_behavior_clamp(&g_all, p_in, 2, p_out, &blocked) == -2, "all forbidden -2");
    check_or_die(p_out[0] == 0.0 && p_out[1] == 0.0, "all forbidden zeroed");
  }

  // 4. End-to-end belief_isa/v1 preset: Baird-centered 12B vs uncentered raw Q, Toggle-OFF, fail-closed emitter
  {
    BeliefIsaQuery q_baird;
    q_baird.ticks_tested = 10000;
    q_baird.leaf_enabled = true;
    q_baird.baird_advantage_centered = true;
    const auto p_baird = run_belief_isa_preset(q_baird);
    const auto j_baird = emit_belief_isa_json(p_baird);

    check_or_die(j_baird["schema_version"] == "belief_isa/v1", "schema_version");
    check_or_die(j_baird["certifies_zero_unknowns"] == false, "certifies_zero_unknowns");
    check_or_die(j_baird["external_api_calls"] == 0, "external_api_calls");
    check_or_die(j_baird["zero_pickle"] == true, "zero_pickle");
    check_or_die(j_baird["op_bayes_bdmsm_update"]["off_simplex_violations"] == 0, "off_simplex=0");
    check_or_die(j_baird["op_bayes_bdmsm_update"]["max_simplex_err"].get<double>() <= 1e-12, "simplex_err<=1e-12");
    check_or_die(j_baird["op_bisim_quotient_audit"]["trivial_safe_to_compress"] == true, "trivial safe");
    check_or_die(j_baird["op_bisim_quotient_audit"]["reward_state_safe_to_compress"] == true, "reward safe");
    check_or_die(j_baird["op_bisim_quotient_audit"]["full_state_safe_to_compress"] == false, "full unsafe");
    check_or_die(j_baird["op_bisim_quotient_audit"]["invalid_input_fail_closed_err"].get<double>() >= 1e6, "fail_closed>=1e6");
    check_or_die(j_baird["op_vl_behavior_clamp"]["forbidden_leaks"] == 0, "leaks=0");
    check_or_die(j_baird["op_vl_behavior_clamp"]["toggle_off_exact_diff"] == 0.0, "toggle_off=0");
    check_or_die(j_baird["op_vl_behavior_clamp"]["all_forbidden_fail_closed_rc"] == -2, "all_forb=-2");
    check_or_die(j_baird["op_belief_leaf_swap"]["loaded_bytes"] == 12, "loaded_bytes=12");
    check_or_die(j_baird["op_belief_leaf_swap"]["leaf_sha256"].is_string(), "leaf_sha256 string");
    check_or_die(j_baird["op_belief_leaf_swap"]["gap_closed_vs_exact_pct"].get<double>() >= 90.0, "baird gap>=90%");
    check_or_die(j_baird["op_belief_leaf_swap"]["uncentered_raw_q_gap_closed_pct"].get<double>() < 50.0, "rawq honest<50%");
    check_or_die(j_baird["op_belief_leaf_swap"]["factor1_collateral_damage"] == 0.0, "f1_collateral=0");
    check_or_die(j_baird["op_twin_counterfactual_probe"]["lobotomized_detected_tp"] == 4, "tp=4");
    check_or_die(j_baird["op_twin_counterfactual_probe"]["healthy_false_positives_fp"] == 0, "fp=0");
    check_or_die(j_baird["op_twin_counterfactual_probe"]["circuit_breaker_tripped"] == true, "cb=true");

    // Leaf Toggle-OFF => 0 bytes, null sha256, 0.0 gap closed
    BeliefIsaQuery q_off = q_baird;
    q_off.leaf_enabled = false;
    const auto p_off = run_belief_isa_preset(q_off);
    const auto j_off = emit_belief_isa_json(p_off);
    check_or_die(j_off["op_belief_leaf_swap"]["loaded_bytes"] == 0, "leaf_off bytes=0");
    check_or_die(j_off["op_belief_leaf_swap"]["leaf_sha256"].is_null(), "leaf_off sha=null");
    check_or_die(j_off["op_belief_leaf_swap"]["gap_closed_vs_exact_pct"] == 0.0, "leaf_off gap=0");

    // Fail-closed emitter rejections
    BeliefIsaPayload broken = p_off;
    broken.loaded_bytes = 12;
    expect_throws([&]() { (void)emit_belief_isa_json(broken); }, "reject nonzero bytes when leaf off");

    BeliefIsaPayload broken_cb = p_baird;
    broken_cb.circuit_breaker_tripped = false;
    expect_throws([&]() { (void)emit_belief_isa_json(broken_cb); }, "reject cb=false when tp>0");

    BeliefIsaPayload broken_leak = p_baird;
    broken_leak.forbidden_leaks = 1;
    expect_throws([&]() { (void)emit_belief_isa_json(broken_leak); }, "reject leak>0 when clamp on");
  }

  std::printf("CORE_BELIEF_ISA_TESTS_PASS\n");
  return 0;
}
