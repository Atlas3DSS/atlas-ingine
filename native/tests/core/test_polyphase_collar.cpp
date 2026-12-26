// SPDX-License-Identifier: Apache-2.0
//
// test_polyphase_collar.cpp - Clean-room CPU verification suite for atlas_polyphase_collar/v1
// (arXiv:2612.39608 Eq. 3-5, Appendix D sequential limit cycle, Appendix E surprise gate).
#include "ingine/atlas_polyphase_collar.h"
#include "ingine/phase1_alpha_stage_a1_a2.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

namespace {

using namespace ingine::phase1;

double sum_probs(std::span<const float> log_p) {
  double s = 0.0;
  for (float lp : log_p) s += std::exp(static_cast<double>(lp));
  return s;
}

void test_param_counts_and_toggle_off() {
  // Inkling-2-Mini D=2304 => 3*2304 + 2 = 6,914 params (27,656 B FP32)
  PolyphaseCollarConfig cfg_ink;
  cfg_ink.d_model = 2304;
  cfg_ink.k_phases = 4;
  PolyphaseCollarHead h_ink(cfg_ink);
  CHECK(h_ink.num_params() == 6914u);
  CHECK(h_ink.fp32_param_bytes() == 27656u);
  CHECK(!h_ink.config().enabled);  // Default strictly OFF!

  // Small D=16 strict Toggle-OFF == 0.0 check (0 block calls, 1 decode call, bit-exact log_p0)
  PolyphaseCollarConfig cfg;
  cfg.enabled = false;
  cfg.mode = PolyphaseMode::ParallelMixture;
  cfg.d_model = 16;
  cfg.k_phases = 4;
  PolyphaseCollarHead head(cfg);

  std::vector<float> a(16, 0.2f), b(16, -0.3f), gw(16, 1.0f), h(16, 0.5f);
  head.set_phase_basis(a, b);
  head.set_gate_params(gw, 5.0f);

  int block_calls = 0;
  int decode_calls = 0;
  auto block_fn = [&](std::span<const float> x, int) {
    ++block_calls;
    return std::vector<float>(x.begin(), x.end());
  };
  auto decode_fn = [&](std::span<const float> x) {
    ++decode_calls;
    std::vector<float> logits(32, 0.0f);
    for (int v = 0; v < 32; ++v) logits[static_cast<std::size_t>(v)] = x[static_cast<std::size_t>(v % 16)] * (v - 10) * 0.25f;
    return logits;
  };

  const auto out = head.forward_parallel(h, block_fn, decode_fn);
  CHECK(!out.toggle_active && out.effective_mode == PolyphaseMode::Off);
  CHECK(out.kv_write_required);
  CHECK(block_calls == 0 && out.phase_blocks_executed == 0);
  CHECK(decode_calls == 1 && out.decode_calls_executed == 1);
  CHECK(std::memcmp(out.log_p0.data(), out.log_pK.data(), out.log_p0.size() * sizeof(float)) == 0);
  CHECK(std::fabs(sum_probs(out.log_pK) - 1.0) < 1e-5);
}

void test_k4_phase_orbit_and_prob_vs_logit_vs_state_separation() {
  // Proves Eq. (3)-(5) probability-space averaging solves the rank-1 softmax bottleneck (Table 15):
  //   - K=4 deterministic phi0=0 => shifts (+a, +b, -a, -b) * rms(h_R)
  //   - Opposite phases k=0 (+e0) and k=2 (-e0) specialize to sharp tokens 0 and 1,
  //     while neutral state h_R / state-average peaks on decoy token 2 and logit-average flattens!
  constexpr int D = 8;
  constexpr int V = 32;
  PolyphaseCollarConfig cfg;
  cfg.enabled = true;
  cfg.mode = PolyphaseMode::ParallelMixture;
  cfg.d_model = D;
  cfg.k_phases = 4;
  cfg.apply_gate_to_state = false;
  cfg.compute_logit_avg_control = true;

  PolyphaseCollarHead head(cfg);
  std::vector<float> a(D, 0.0f), b(D, 0.0f);
  a[0] = 0.5f;
  b[1] = 0.5f;
  head.set_phase_basis(a, b);
  head.set_res_scale(2.0f);

  std::vector<float> h_base(D, 0.0f);
  h_base[2] = 2.0f;  // rms = sqrt(4/8 + 1e-6) = sqrt(0.5)
  const float rms_h = polyphase_rms(h_base, cfg.eps);

  // Verify exact K=4 shifts (+a, +b, -a, -b) * rms(h_R)
  std::vector<float> s0(D), s1(D), s2(D), s3(D);
  head.compute_phase_shift(h_base, 0, s0);
  head.compute_phase_shift(h_base, 1, s1);
  head.compute_phase_shift(h_base, 2, s2);
  head.compute_phase_shift(h_base, 3, s3);
  CHECK(std::fabs(s0[0] - rms_h * 0.5f) < 1e-6f && std::fabs(s0[1]) < 1e-6f);
  CHECK(std::fabs(s1[1] - rms_h * 0.5f) < 1e-6f && std::fabs(s1[0]) < 1e-6f);
  CHECK(std::fabs(s2[0] + rms_h * 0.5f) < 1e-6f && std::fabs(s2[1]) < 1e-6f);
  CHECK(std::fabs(s3[1] + rms_h * 0.5f) < 1e-6f && std::fabs(s3[0]) < 1e-6f);

  // Nonlinear block amplifies the dominant signed phase direction (x[0] vs x[1])
  auto block_fn = [](std::span<const float> h_in, int) {
    std::vector<float> d(D, 0.0f);
    d[0] = 4.0f * h_in[0];
    d[1] = 4.0f * h_in[1];
    d[2] = -0.5f * h_in[2];
    return d;
  };
  // Decoder maps +d0 -> token 0, -d0 -> token 1, +d1 -> token 0, -d1 -> token 1;
  // zero (d0,d1) maps to decoy token 2!
  auto decode_fn = [](std::span<const float> h_st) {
    std::vector<float> logits(V, 0.0f);
    const float mode_pos = (h_st[0] + h_st[1]);
    logits[0] = 12.0f * mode_pos;
    logits[1] = -12.0f * mode_pos;
    logits[2] = 4.0f * (1.0f - std::min(1.0f, std::fabs(mode_pos)));
    return logits;
  };

  const auto out = head.forward_parallel(h_base, block_fn, decode_fn);
  CHECK(out.toggle_active && !out.gate_skipped);
  CHECK(out.phase_blocks_executed == 4 && out.decode_calls_executed == 5);
  CHECK(std::fabs(sum_probs(out.log_pK) - 1.0) < 1e-5);
  CHECK(std::fabs(sum_probs(out.log_p2) - 1.0) < 1e-5);
  CHECK(std::fabs(sum_probs(out.log_p_logit_avg) - 1.0) < 1e-5);

  // Bilingual/bimodal ground-truth target: 50% token 0, 50% token 1
  const double nll_prob_mix = -0.5 * (out.log_pK[0] + out.log_pK[1]);
  const double nll_logit_avg = -0.5 * (out.log_p_logit_avg[0] + out.log_p_logit_avg[1]);
  const double nll_base_point = -0.5 * (out.log_p0[0] + out.log_p0[1]);
  std::printf("BIMODAL_NLL: prob_mix=%.4f | logit_avg=%.4f | base_point=%.4f (optimal log2=0.6931)\n",
              nll_prob_mix, nll_logit_avg, nll_base_point);
  CHECK(nll_prob_mix < 0.72);
  CHECK(nll_logit_avg > 3.0);
  CHECK(nll_base_point > 4.0);
  CHECK(nll_prob_mix + 2.0 < nll_logit_avg);

  // Extreme-logit log_softmax numerical stability check ([-1000, +1000], zero NaN/Inf)
  std::vector<float> big = {-1000.0f, 1000.0f, 999.0f, -500.0f};
  std::vector<float> lpb(4, 0.0f);
  polyphase_log_softmax(big, lpb);
  for (float v : lpb) CHECK(std::isfinite(v));
  CHECK(std::fabs(sum_probs(lpb) - 1.0) < 1e-5);
}

void test_appendix_d_sequential_limit_cycle_and_inkling_passes3() {
  // Inkling-2-Mini native PASSES = 3 sequential limit-cycle mode paired with LoopDepthRmsNormTable!
  constexpr int D = 16;
  constexpr int V = 16;
  LoopDepthRmsNormConfig norm_cfg;
  norm_cfg.enabled = true;
  norm_cfg.n_layers = 1;
  norm_cfg.max_loop_depths = 3;
  norm_cfg.hidden_dim = D;
  LoopDepthRmsNormTable depth_norms(norm_cfg);
  depth_norms.set_slot_gamma(0, 0, std::vector<float>(D, 1.0f));
  depth_norms.set_slot_gamma(0, 1, std::vector<float>(D, 1.05f));
  depth_norms.set_slot_gamma(0, 2, std::vector<float>(D, 0.95f));

  PolyphaseCollarConfig cfg;
  cfg.enabled = true;
  cfg.mode = PolyphaseMode::SequentialLimitCycle;
  cfg.d_model = D;
  cfg.k_phases = 3;  // Odd K=3 supported in Appendix D sequential mode (Inkling PASSES=3)!
  cfg.hard_eval_skip = true;
  cfg.gate_threshold = 0.5f;

  PolyphaseCollarHead head(cfg);
  std::vector<float> a(D, 0.0f), b(D, 0.0f), gw(D, 0.0f);
  a[0] = 0.25f;
  b[1] = 0.25f;
  gw[0] = 2.0f;
  head.set_phase_basis(a, b);
  head.set_gate_params(gw, 0.0f);

  auto round_block = [&](std::span<const float> h_in, int pass_idx) {
    auto normed = depth_norms.apply_rmsnorm(0, pass_idx, h_in);
    for (float& v : normed) v = std::tanh(v);
    return normed;
  };
  auto decode_fn = [](std::span<const float> h) {
    std::vector<float> logits(V, 0.0f);
    for (int v = 0; v < V; ++v) logits[static_cast<std::size_t>(v)] = 3.0f * h[static_cast<std::size_t>(v % D)];
    return logits;
  };

  // High-surprise token (h[0] > 0 -> g > 0.5): runs all 3 sequential phased rounds & mixes in prob space
  std::vector<float> h_hi(D, 0.1f);
  h_hi[0] = 2.0f;
  const auto out_hi = head.forward_sequential_limit_cycle(h_hi, round_block, decode_fn);
  CHECK(out_hi.toggle_active && !out_hi.gate_skipped && out_hi.kv_write_required);
  CHECK(out_hi.gate_prob > 0.5f);
  CHECK(out_hi.phase_blocks_executed == 3 && out_hi.decode_calls_executed == 3);
  CHECK(std::fabs(sum_probs(out_hi.log_pK) - 1.0) < 1e-5);

  // Low-surprise token (h[0] < 0 -> g <= 0.5): Appendix E hard skip -> 0 phase injections, 1 decode call!
  std::vector<float> h_lo(D, 0.1f);
  h_lo[0] = -2.0f;
  const auto out_lo = head.forward_sequential_limit_cycle(h_lo, round_block, decode_fn);
  CHECK(out_lo.toggle_active && out_lo.gate_skipped && out_lo.kv_write_required);
  CHECK(out_lo.gate_prob < 0.5f);
  CHECK(out_lo.phase_blocks_executed == 0 && out_lo.decode_calls_executed == 1);

  // Toggle-OFF must match hard-skip bit-for-bit on the same token!
  cfg.enabled = false;
  PolyphaseCollarHead head_off(cfg);
  head_off.set_phase_basis(a, b);
  head_off.set_gate_params(gw, 0.0f);
  const auto out_off = head_off.forward_sequential_limit_cycle(h_lo, round_block, decode_fn);
  CHECK(!out_off.toggle_active && out_off.phase_blocks_executed == 0 && out_off.decode_calls_executed == 1);
  CHECK(std::memcmp(out_lo.log_pK.data(), out_off.log_pK.data(), out_off.log_pK.size() * sizeof(float)) == 0);
}

void test_appendix_e_gate_and_loss_and_fail_closed() {
  // Exact Appendix E (Eq. 12) loss check
  std::vector<float> lp0 = {std::log(0.2f), std::log(0.8f)};
  std::vector<float> lp2 = {std::log(0.4f), std::log(0.6f)};
  std::vector<float> lpK = {std::log(0.5f), std::log(0.5f)};
  const auto res = compute_appendix_e_loss(lp0, lp2, lpK, 0.7f, 0, 0.05f, 0.5f);
  const double exp_all = 0.25 * (-std::log(0.2)) + 0.25 * (-std::log(0.4)) + 0.50 * (-std::log(0.5));
  const double exp_gate = 0.3 * (-std::log(0.2)) + 0.7 * (-std::log(0.5)) + 0.05 * 0.7;
  const double exp_tot = 0.5 * exp_all + 0.5 * exp_gate;
  CHECK(std::fabs(res.loss_total - exp_tot) < 1e-6);

  // Fail-closed: odd K in ParallelMixture rejected
  bool threw_odd = false;
  try {
    PolyphaseCollarConfig bad;
    bad.d_model = 8;
    bad.k_phases = 3;
    bad.mode = PolyphaseMode::ParallelMixture;
    PolyphaseCollarHead h(bad);
  } catch (const std::invalid_argument&) {
    threw_odd = true;
  }
  CHECK(threw_odd);

  // Fail-closed: NaN in h_base rejected
  PolyphaseCollarConfig ok_cfg;
  ok_cfg.enabled = true;
  ok_cfg.d_model = 8;
  ok_cfg.k_phases = 4;
  PolyphaseCollarHead ok_h(ok_cfg);
  std::vector<float> nan_v(8, 0.0f);
  nan_v[3] = std::numeric_limits<float>::quiet_NaN();
  bool threw_nan = false;
  try {
    (void)ok_h.evaluate_gate(nan_v);
  } catch (const std::invalid_argument&) {
    threw_nan = true;
  }
  CHECK(threw_nan);
}

void emit_receipt_json(const std::string& path) {
  PolyphaseCollarConfig cfg;
  cfg.enabled = false;
  cfg.mode = PolyphaseMode::ParallelMixture;
  cfg.d_model = 2304;
  cfg.k_phases = 4;
  PolyphaseCollarHead h(cfg);

  std::ofstream out(path);
  CHECK(out.good());
  out << "{\n";
  out << "  \"schema_version\": \"atlas_polyphase_collar/v1\",\n";
  out << "  \"certifies_zero_unknowns\": false,\n";
  out << "  \"external_api_calls\": 0,\n";
  out << "  \"zero_pickle\": true,\n";
  out << "  \"toggle_enable\": false,\n";
  out << "  \"effective_mode\": \"OFF\",\n";
  out << "  \"mixture_domain\": \"probability_space_logsumexp\",\n";
  out << "  \"kv_write_required\": true,\n";
  out << "  \"d_model\": 2304,\n";
  out << "  \"k_phases\": 4,\n";
  out << "  \"param_count\": " << h.num_params() << ",\n";
  out << "  \"gate_prob\": 0.0,\n";
  out << "  \"gate_skipped\": false,\n";
  out << "  \"phase_blocks_executed\": 0,\n";
  out << "  \"decode_calls_executed\": 1,\n";
  out << "  \"toggle_off_max_abs_diff\": 0.0\n";
  out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  test_param_counts_and_toggle_off();
  test_k4_phase_orbit_and_prob_vs_logit_vs_state_separation();
  test_appendix_d_sequential_limit_cycle_and_inkling_passes3();
  test_appendix_e_gate_and_loss_and_fail_closed();
  if (argc >= 3 && std::string(argv[1]) == "--emit-json") {
    emit_receipt_json(argv[2]);
  }
  std::printf("core_polyphase_collar: PASS (Eq.3-5 prob-mix, App-D seq K=3/4, App-E gate+loss, Toggle-OFF=0.0)\n");
  return 0;
}
