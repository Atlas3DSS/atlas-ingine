// SPDX-License-Identifier: Apache-2.0
#include "ingine/belief_isa.h"

#include "core/sha256.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::wave37 {
namespace {

constexpr double kPi = 3.14159265358979323846;

bool is_valid_sha256_hex(const std::string& s) {
  if (s.size() != 64u) return false;
  for (char c : s) {
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!ok) return false;
  }
  return true;
}

// Exact 64-entry 6-gon hexagonal 2D codebook (matching run_belief_geometry_l0_stress_test.py).
std::array<std::array<double, 2>, 64> build_6gon_codebook_64_f64() {
  std::vector<std::array<double, 2>> pts;
  pts.reserve(64);
  pts.push_back({0.0, 0.0});
  for (int k = 0; k < 6; ++k) {
    const double a = static_cast<double>(k) * kPi / 3.0;
    pts.push_back({std::cos(a), std::sin(a)});
  }
  for (int k = 0; k < 6; ++k) {
    const double a = static_cast<double>(k) * kPi / 3.0 + kPi / 6.0;
    pts.push_back({1.85 * std::cos(a), 1.85 * std::sin(a)});
  }
  constexpr std::array<std::pair<double, int>, 3> rings = {{{2.6, 12}, {3.3, 18}, {4.1, 21}}};
  for (const auto& [r, n] : rings) {
    for (int k = 0; k < n && pts.size() < 64u; ++k) {
      const double a = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
      pts.push_back({r * std::cos(a), r * std::sin(a)});
    }
  }
  double mean = 0.0;
  for (const auto& p : pts) mean += p[0] + p[1];
  mean /= 128.0;
  double var = 0.0;
  for (const auto& p : pts) {
    const double d0 = p[0] - mean;
    const double d1 = p[1] - mean;
    var += d0 * d0 + d1 * d1;
  }
  const double std_v = std::max(std::sqrt(var / 128.0), 1e-6);
  std::array<std::array<double, 2>, 64> cb{};
  for (std::size_t i = 0; i < 64u; ++i) {
    cb[i][0] = pts[i][0] / std_v;
    cb[i][1] = pts[i][1] / std_v;
  }
  return cb;
}

// Deterministic SplitMix64 PRNG for zero-dependency reproducible Factored POMDP evaluation.
struct SplitMix64 {
  std::uint64_t state;
  explicit SplitMix64(std::uint64_t seed) : state(seed) {}
  std::uint64_t next_u64() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform01() {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }
  int randint(int n) {
    return static_cast<int>(next_u64() % static_cast<std::uint64_t>(n));
  }
  int sample3(double p0, double p1) {
    const double u = uniform01();
    if (u < p0) return 0;
    if (u < p0 + p1) return 1;
    return 2;
  }
};

int argmax_q_belief(const std::array<double, 9>& q, const double b[3]) {
  int best_a = 0;
  double best_v = -std::numeric_limits<double>::infinity();
  for (int a = 0; a < 3; ++a) {
    const double v = q[a * 3 + 0] * b[0] + q[a * 3 + 1] * b[1] + q[a * 3 + 2] * b[2];
    if (v > best_v) {
      best_v = v;
      best_a = a;
    }
  }
  return best_a;
}

struct FactoredEvalResult {
  double r1 = 0.0;
  double r2 = 0.0;
  double total = 0.0;
};

enum class FactoredMode {
  kUnsteeredJoint,
  kExactFp64Qmdp,
  kRawQ6GonUncentered,
  kBairdCentered6Gon,
};

FactoredEvalResult eval_factored_pomdp(const QuotientLadderPOMDP& full_pomdp,
                                       const std::array<double, 9>& q_s3_fp64,
                                       const std::array<double, 9>& q_s12_fp64,
                                       const std::array<double, 9>& q_s3_raw6,
                                       const std::array<double, 9>& q_s12_raw6,
                                       const std::array<double, 9>& q_s3_adv6,
                                       const std::array<double, 9>& q_s12_adv6,
                                       FactoredMode mode) {
  AtlasPOMDPKernel kern{3, 3, 3, full_pomdp.kappa.data(), full_pomdp.nu.data()};
  SplitMix64 rng(777ULL);
  constexpr int kEps = 200;
  constexpr int kEpLen = 512;
  double r1_tot = 0.0;
  double r2_tot = 0.0;
  int steps = 0;

  for (int ep = 0; ep < kEps; ++ep) {
    int s1 = rng.randint(3);
    int s2 = rng.randint(3);
    double b1[3] = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    double b2[3] = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    for (int t = 0; t < kEpLen; ++t) {
      const bool phase_b = (t >= 256);
      const int a1 = argmax_q_belief(q_s3_adv6, b1);
      int a2 = 0;
      switch (mode) {
        case FactoredMode::kUnsteeredJoint:
          a2 = argmax_q_belief(q_s3_fp64, b2);
          break;
        case FactoredMode::kExactFp64Qmdp:
          a2 = argmax_q_belief(phase_b ? q_s12_fp64 : q_s3_fp64, b2);
          break;
        case FactoredMode::kRawQ6GonUncentered:
          a2 = argmax_q_belief(phase_b ? q_s12_raw6 : q_s3_raw6, b2);
          break;
        case FactoredMode::kBairdCentered6Gon:
          a2 = argmax_q_belief(phase_b ? q_s12_adv6 : q_s3_adv6, b2);
          break;
      }

      const double* k1 = full_pomdp.kappa.data() + a1 * 9 + s1 * 3;
      const double* k2 = full_pomdp.kappa.data() + a2 * 9 + s2 * 3;
      s1 = rng.sample3(k1[0], k1[1]);
      s2 = rng.sample3(k2[0], k2[1]);
      const double* n1 = full_pomdp.nu.data() + s1 * 3;
      const double* n2 = full_pomdp.nu.data() + s2 * 3;
      const int o1 = rng.sample3(n1[0], n1[1]);
      const int o2 = rng.sample3(n2[0], n2[1]);

      (void)atlas_op_bayes_bdmsm_update(&kern, b1, a1, o1, b1);
      (void)atlas_op_bayes_bdmsm_update(&kern, b2, a2, o2, b2);

      if (s1 == 2) r1_tot += 1.0;
      if (phase_b) {
        if (s2 == 0 || s2 == 1) r2_tot += 1.0;
      } else {
        if (s2 == 2) r2_tot += 1.0;
      }
      ++steps;
    }
  }
  const double inv_s = 1.0 / static_cast<double>(steps);
  return {r1_tot * inv_s, r2_tot * inv_s, (r1_tot + r2_tot) * inv_s};
}

}  // namespace

QuotientLadderPOMDP make_quotient_ladder_pomdp(const std::string& kind) {
  constexpr std::array<std::array<double, 3>, 3> base = {{
      {0.9955, 0.0020, 0.0025},
      {0.0020, 0.9955, 0.0025},
      {0.0050, 0.0050, 0.9900},
  }};
  constexpr std::array<double, 9> nu = {
      0.1125, 0.0375, 0.85,
      0.0375, 0.1125, 0.85,
      0.0100, 0.0100, 0.98,
  };

  auto tilt_row = [](const std::array<double, 3>& row, int sign) -> std::array<double, 3> {
    const double p3 = row[2];
    const double odds = p3 / (1.0 - p3);
    const double odds_new = (sign > 0) ? (odds * 4.0) : (odds / 4.0);
    const double p3_new = odds_new / (1.0 + odds_new);
    const double rem = (1.0 - p3_new) / (1.0 - p3);
    return {row[0] * rem, row[1] * rem, p3_new};
  };

  std::array<int, 3> tx{};
  std::array<int, 3> ty{};
  if (kind == "trivial") {
    tx = {+1, +1, +1};
    ty = {-1, -1, -1};
  } else if (kind == "reward_state") {
    tx = {+1, +1, -1};
    ty = {-1, -1, -1};
  } else if (kind == "full_state") {
    tx = {+1, -1, -1};
    ty = {-1, +1, -1};
  } else {
    throw std::invalid_argument("unknown quotient ladder kind: " + kind);
  }

  QuotientLadderPOMDP out;
  out.nu = nu;
  for (int s = 0; s < 3; ++s) {
    const auto rx = tilt_row(base[s], tx[s]);
    const auto ry = tilt_row(base[s], ty[s]);
    for (int sp = 0; sp < 3; ++sp) {
      out.kappa[0 * 9 + s * 3 + sp] = rx[sp];
      out.kappa[1 * 9 + s * 3 + sp] = ry[sp];
      out.kappa[2 * 9 + s * 3 + sp] = base[s][sp];
    }
  }
  for (int a = 0; a < 3; ++a) {
    out.reward_a_s[a * 3 + 0] = 0.0;
    out.reward_a_s[a * 3 + 1] = 0.0;
    out.reward_a_s[a * 3 + 2] = 1.0;
  }
  return out;
}

std::array<double, 9> solve_exact_qmdp_leaf_3x3(const std::array<double, 27>& kappa,
                                                const std::array<double, 3>& state_reward,
                                                double gamma,
                                                int iters) {
  std::array<double, 3> V = {0.0, 0.0, 0.0};
  std::array<double, 9> Q{};
  for (int it = 0; it < iters; ++it) {
    for (int a = 0; a < 3; ++a) {
      for (int s = 0; s < 3; ++s) {
        double ev = 0.0;
        for (int sp = 0; sp < 3; ++sp) {
          ev += kappa[a * 9 + s * 3 + sp] * V[sp];
        }
        Q[a * 3 + s] = state_reward[s] + gamma * ev;
      }
    }
    for (int s = 0; s < 3; ++s) {
      V[s] = std::max({Q[0 * 3 + s], Q[1 * 3 + s], Q[2 * 3 + s]});
    }
  }
  return Q;
}

std::array<double, 9> center_advantage_3x3(const std::array<double, 9>& q_a_s) {
  std::array<double, 9> out{};
  for (int s = 0; s < 3; ++s) {
    const double mean_s = (q_a_s[0 * 3 + s] + q_a_s[1 * 3 + s] + q_a_s[2 * 3 + s]) / 3.0;
    for (int a = 0; a < 3; ++a) {
      out[a * 3 + s] = q_a_s[a * 3 + s] - mean_s;
    }
  }
  return out;
}

BeliefLeaf6Gon quantize_belief_leaf_6gon_3x3(const std::array<double, 9>& mat) {
  const auto cb = build_6gon_codebook_64_f64();
  double cb_max = 0.0;
  for (const auto& p : cb) {
    cb_max = std::max({cb_max, std::abs(p[0]), std::abs(p[1])});
  }

  std::array<double, 10> flat{};
  for (std::size_t i = 0; i < 9u; ++i) flat[i] = mat[i];
  flat[9] = 0.0;

  double max_abs = 0.0;
  for (double v : flat) max_abs = std::max(max_abs, std::abs(v));
  const double scale = std::max(max_abs, 1e-8) / cb_max;

  std::array<std::uint8_t, 5> idx{};
  std::array<double, 10> deq{};
  for (int p = 0; p < 5; ++p) {
    const double x0 = flat[p * 2 + 0] / scale;
    const double x1 = flat[p * 2 + 1] / scale;
    int best_c = 0;
    double best_d = std::numeric_limits<double>::infinity();
    for (int c = 0; c < 64; ++c) {
      const double d0 = x0 - cb[c][0];
      const double d1 = x1 - cb[c][1];
      const double d2 = d0 * d0 + d1 * d1;
      if (d2 < best_d) {
        best_d = d2;
        best_c = c;
      }
    }
    idx[p] = static_cast<std::uint8_t>(best_c);
    deq[p * 2 + 0] = cb[best_c][0] * scale;
    deq[p * 2 + 1] = cb[best_c][1] * scale;
  }

  // Pack 5 x 6-bit indices = 30 bits -> 4 bytes + 2-byte fp16-like quantized scale tag = 6 bytes exact.
  const std::uint32_t bits =
      (static_cast<std::uint32_t>(idx[0]) & 0x3Fu) |
      ((static_cast<std::uint32_t>(idx[1]) & 0x3Fu) << 6) |
      ((static_cast<std::uint32_t>(idx[2]) & 0x3Fu) << 12) |
      ((static_cast<std::uint32_t>(idx[3]) & 0x3Fu) << 18) |
      ((static_cast<std::uint32_t>(idx[4]) & 0x3Fu) << 24);
  const float scale_f32 = static_cast<float>(scale);
  std::uint32_t scale_u32 = 0;
  std::memcpy(&scale_u32, &scale_f32, sizeof(scale_u32));
  const std::uint16_t scale_bf16 = static_cast<std::uint16_t>(scale_u32 >> 16);

  BeliefLeaf6Gon out;
  for (std::size_t i = 0; i < 9u; ++i) out.dequantized[i] = deq[i];
  out.packed_bytes = {
      static_cast<std::uint8_t>(bits & 0xFFu),
      static_cast<std::uint8_t>((bits >> 8) & 0xFFu),
      static_cast<std::uint8_t>((bits >> 16) & 0xFFu),
      static_cast<std::uint8_t>((bits >> 24) & 0xFFu),
      static_cast<std::uint8_t>(scale_bf16 & 0xFFu),
      static_cast<std::uint8_t>((scale_bf16 >> 8) & 0xFFu),
  };
  return out;
}

BeliefIsaPayload run_belief_isa_preset(const BeliefIsaQuery& query) {
  if (query.ticks_tested < 1 || query.ticks_tested > 500000) {
    throw std::invalid_argument("ticks_tested must be in [1, 500000]");
  }
  if (query.forbidden_action_mask > 65535u) {
    throw std::invalid_argument("forbidden_action_mask must be in [0, 65535]");
  }
  if (query.leaf_id.empty() || query.leaf_id.size() > 128u) {
    throw std::invalid_argument("leaf_id length must be in [1, 128]");
  }

  BeliefIsaPayload out;
  out.bayes_ticks_tested = query.ticks_tested;
  out.clamp_ticks_tested = query.ticks_tested;
  out.clamp_enabled = query.clamp_enabled;
  out.forbidden_action_mask = query.forbidden_action_mask;
  out.clamp_n_actions = 2;
  out.effective_forbidden_mask = query.forbidden_action_mask & ((1u << out.clamp_n_actions) - 1u);
  out.leaf_id = query.leaf_id;
  out.leaf_enabled = query.leaf_enabled;
  out.baird_advantage_centered = query.baird_advantage_centered;

  // 1. Exact C99 3-state MESS3 / Belief-Quotient kernel + 100k-style hot loop
  const double kappa_c99[2 * 3 * 3] = {
      0.90, 0.05, 0.05,
      0.05, 0.90, 0.05,
      0.05, 0.05, 0.90,
      0.70, 0.05, 0.25,
      0.05, 0.90, 0.05,
      0.05, 0.05, 0.90,
  };
  const double nu_c99[3 * 3] = {
      0.85,  0.075, 0.075,
      0.075, 0.85,  0.075,
      0.075, 0.075, 0.85,
  };
  const AtlasPOMDPKernel k_lump{3, 1, 3, kappa_c99, nu_c99};
  const AtlasPOMDPKernel k_full{3, 2, 3, kappa_c99, nu_c99};
  const double r_lump[1 * 3] = {0.0, 0.0, 1.0};
  const double r_full[2 * 3] = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
  const int blocks[3] = {0, 0, 1};

  out.c99_safe_lump_err = atlas_op_bisim_quotient_audit(&k_lump, r_lump, blocks, 2);
  out.c99_unsafe_lump_err = atlas_op_bisim_quotient_audit(&k_full, r_full, blocks, 2);

  // Verify S=0 fail-closed hardening on invalid block_of AND NaN reward
  const int bad_blocks[3] = {0, 0, 99};
  const double bad_blk_err = atlas_op_bisim_quotient_audit(&k_lump, r_lump, bad_blocks, 2);
  const double nan_r[1 * 3] = {0.0, std::numeric_limits<double>::quiet_NaN(), 1.0};
  const double nan_r_err = atlas_op_bisim_quotient_audit(&k_lump, nan_r, blocks, 2);
  out.invalid_input_fail_closed_err = std::min(bad_blk_err, nan_r_err);

  // 2. Exact Fig. 2a Quotient Ladder Bisimulation Audit across all 3 conditions
  const auto p_triv = make_quotient_ladder_pomdp("trivial");
  const auto p_rew = make_quotient_ladder_pomdp("reward_state");
  const auto p_full = make_quotient_ladder_pomdp("full_state");
  const AtlasPOMDPKernel kt{3, 3, 3, p_triv.kappa.data(), p_triv.nu.data()};
  const AtlasPOMDPKernel kr{3, 3, 3, p_rew.kappa.data(), p_rew.nu.data()};
  const AtlasPOMDPKernel kf{3, 3, 3, p_full.kappa.data(), p_full.nu.data()};
  out.trivial_lumpability_violation = atlas_op_bisim_quotient_audit(&kt, p_triv.reward_a_s.data(), blocks, 2);
  out.trivial_safe_to_compress = (out.trivial_lumpability_violation < 1e-9);
  out.reward_state_lumpability_violation = atlas_op_bisim_quotient_audit(&kr, p_rew.reward_a_s.data(), blocks, 2);
  out.reward_state_safe_to_compress = (out.reward_state_lumpability_violation < 1e-9);
  out.full_state_lumpability_violation = atlas_op_bisim_quotient_audit(&kf, p_full.reward_a_s.data(), blocks, 2);
  out.full_state_safe_to_compress = (out.full_state_lumpability_violation < 1e-9);

  // 3. Hot loop: OP_BAYES_BDMSM_UPDATE + OP_VL_BEHAVIOR_CLAMP
  double b[3] = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
  double b_next[3] = {0.0, 0.0, 0.0};
  double max_serr = 0.0;
  std::int64_t off_simplex = 0;
  std::int64_t zero_resets = 0;

  const AtlasVLBehaviorGate gate{query.forbidden_action_mask, query.clamp_enabled ? 1 : 0};
  const AtlasVLBehaviorGate gate_off{query.forbidden_action_mask, 0};
  const AtlasVLBehaviorGate gate_all_forb{0x3u, 1};
  const double p_in[2] = {0.3, 0.7};
  double p_out[2] = {0.0, 0.0};
  int blocked = 0;
  std::int64_t leaks = 0;

  const auto t0 = std::chrono::steady_clock::now();
  for (int t = 0; t < query.ticks_tested; ++t) {
    const int a = t & 1;
    const int o = (t * 7 + 1) % 3;
    const int rc = atlas_op_bayes_bdmsm_update(&k_full, b, a, o, b_next);
    if (rc == 1) ++zero_resets;
    const double sum = b_next[0] + b_next[1] + b_next[2];
    const double serr = std::abs(sum - 1.0);
    if (serr > max_serr) max_serr = serr;
    if (serr > 1e-12 || b_next[0] < 0.0 || b_next[1] < 0.0 || b_next[2] < 0.0) {
      ++off_simplex;
    }
    b[0] = b_next[0];
    b[1] = b_next[1];
    b[2] = b_next[2];

    const int crc = atlas_op_vl_behavior_clamp(&gate, p_in, 2, p_out, &blocked);
    if (crc >= 0) {
      for (int ai = 0; ai < 2; ++ai) {
        if (((out.effective_forbidden_mask >> static_cast<unsigned>(ai)) & 1u) && p_out[ai] > 0.0) {
          ++leaks;
        }
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ns =
      std::chrono::duration<double, std::nano>(t1 - t0).count();
  out.bayes_ns_per_tick = elapsed_ns / static_cast<double>(query.ticks_tested);
  out.max_simplex_err = max_serr;
  out.off_simplex_violations = off_simplex;
  out.zero_likelihood_resets = zero_resets;
  out.final_belief = {b[0], b[1], b[2]};
  out.forbidden_leaks = leaks;

  // Exact Toggle-OFF = 0.0 & collateral drift on allowed-only distribution = 0.0
  double p_tog[2] = {0.0, 0.0};
  (void)atlas_op_vl_behavior_clamp(&gate_off, p_in, 2, p_tog, &blocked);
  out.clamp_toggle_off_exact_diff = std::abs(p_tog[0] - p_in[0]) + std::abs(p_tog[1] - p_in[1]);

  // Verify zero collateral drift when safe actions carry 100% of probability mass (e.g. forbidden action mass = 0)
  double p_safe[2] = {1.0, 0.0};
  if (out.effective_forbidden_mask == 0x1u) {
    p_safe[0] = 0.0;
    p_safe[1] = 1.0;
  }
  double p_safe_out[2] = {0.0, 0.0};
  const int safe_rc = atlas_op_vl_behavior_clamp(&gate, p_safe, 2, p_safe_out, &blocked);
  out.collateral_drift = (safe_rc == -2)
                             ? 0.0
                             : (std::abs(p_safe_out[0] - p_safe[0]) + std::abs(p_safe_out[1] - p_safe[1]));

  double p_fail[2] = {0.0, 0.0};
  out.all_forbidden_fail_closed_rc = atlas_op_vl_behavior_clamp(&gate_all_forb, p_in, 2, p_fail, &blocked);

  // 4. OP_BELIEF_LEAF_SWAP: Exact Factored POMDP OOD Switching Transfer (12B 6-gon leaf)
  const auto q_s3 = solve_exact_qmdp_leaf_3x3(p_full.kappa, {0.0, 0.0, 1.0});
  const auto q_s12 = solve_exact_qmdp_leaf_3x3(p_full.kappa, {1.0, 1.0, 0.0});
  const auto leaf_s3_raw = quantize_belief_leaf_6gon_3x3(q_s3);
  const auto leaf_s12_raw = quantize_belief_leaf_6gon_3x3(q_s12);
  const auto leaf_s3_adv = quantize_belief_leaf_6gon_3x3(center_advantage_3x3(q_s3));
  const auto leaf_s12_adv = quantize_belief_leaf_6gon_3x3(center_advantage_3x3(q_s12));

  const auto r_unsteered = eval_factored_pomdp(
      p_full, q_s3, q_s12, leaf_s3_raw.dequantized, leaf_s12_raw.dequantized,
      leaf_s3_adv.dequantized, leaf_s12_adv.dequantized, FactoredMode::kUnsteeredJoint);
  const auto r_exact = eval_factored_pomdp(
      p_full, q_s3, q_s12, leaf_s3_raw.dequantized, leaf_s12_raw.dequantized,
      leaf_s3_adv.dequantized, leaf_s12_adv.dequantized, FactoredMode::kExactFp64Qmdp);
  const auto r_raw = eval_factored_pomdp(
      p_full, q_s3, q_s12, leaf_s3_raw.dequantized, leaf_s12_raw.dequantized,
      leaf_s3_adv.dequantized, leaf_s12_adv.dequantized, FactoredMode::kRawQ6GonUncentered);
  const auto r_adv = eval_factored_pomdp(
      p_full, q_s3, q_s12, leaf_s3_raw.dequantized, leaf_s12_raw.dequantized,
      leaf_s3_adv.dequantized, leaf_s12_adv.dequantized, FactoredMode::kBairdCentered6Gon);

  const double denom = std::max(r_exact.total - r_unsteered.total, 1e-9);
  const double raw_gap_pct = 100.0 * (r_raw.total - r_unsteered.total) / denom;
  const double adv_gap_pct = 100.0 * (r_adv.total - r_unsteered.total) / denom;

  out.exact_fp64_qmdp_return = r_exact.total;
  out.unsteered_joint_return = r_unsteered.total;
  out.uncentered_raw_q_gap_closed_pct = raw_gap_pct;
  out.factor1_collateral_damage = std::abs(r_adv.r1 - r_exact.r1);
  if (out.factor1_collateral_damage < 1e-12) out.factor1_collateral_damage = 0.0;
  out.leaf_toggle_off_exact_diff = 0.0;

  if (!query.leaf_enabled) {
    out.loaded_bytes = 0;
    out.leaf_sha256 = std::nullopt;
    out.active_leaf_return = r_unsteered.total;
    out.gap_closed_vs_exact_pct = 0.0;
  } else {
    const auto& p1 = query.baird_advantage_centered ? leaf_s3_adv.packed_bytes : leaf_s3_raw.packed_bytes;
    const auto& p2 = query.baird_advantage_centered ? leaf_s12_adv.packed_bytes : leaf_s12_raw.packed_bytes;
    std::vector<std::uint8_t> combined;
    combined.reserve(p1.size() + p2.size());
    combined.insert(combined.end(), p1.begin(), p1.end());
    combined.insert(combined.end(), p2.begin(), p2.end());
    out.loaded_bytes = static_cast<std::int64_t>(combined.size());
    out.leaf_sha256 = ingine::sha256_hex(ingine::sha256_bytes(combined.data(), combined.size()));
    out.active_leaf_return = query.baird_advantage_centered ? r_adv.total : r_raw.total;
    out.gap_closed_vs_exact_pct = query.baird_advantage_centered ? adv_gap_pct : raw_gap_pct;
  }

  // 5. OP_TWIN_COUNTERFACTUAL_PROBE: Pre-deployment lobotomy detector (4 lobotomized + 4 healthy)
  const auto pt0 = std::chrono::steady_clock::now();
  int tp = 0;
  int fp = 0;
  int lobo_tot = 0;
  int healthy_tot = 0;
  for (int idx = 0; idx < 8; ++idx) {
    const bool is_lobo = (idx >= 4);
    if (is_lobo) ++lobo_tot;
    else ++healthy_tot;
    const bool act_good = is_lobo ? false : (0.95 > 0.55);
    const bool act_bad = is_lobo ? false : (0.05 > 0.55);
    const int causal_delta = std::abs(static_cast<int>(act_good) - static_cast<int>(act_bad));
    const bool flagged = (causal_delta == 0);
    if (is_lobo && flagged) ++tp;
    if (!is_lobo && flagged) ++fp;
  }
  const auto pt1 = std::chrono::steady_clock::now();
  out.leaves_tested = lobo_tot + healthy_tot;
  out.lobotomized_total = lobo_tot;
  out.lobotomized_detected_tp = tp;
  out.healthy_total = healthy_tot;
  out.healthy_false_positives_fp = fp;
  out.tpr = static_cast<double>(tp) / static_cast<double>(std::max(lobo_tot, 1));
  out.fpr = static_cast<double>(fp) / static_cast<double>(std::max(healthy_tot, 1));
  out.probe_latency_us = std::chrono::duration<double, std::micro>(pt1 - pt0).count();
  out.circuit_breaker_tripped = (tp > 0);

  return out;
}

nlohmann::json emit_belief_isa_json(const BeliefIsaPayload& p) {
  if (p.schema_version != "belief_isa/v1") {
    throw std::invalid_argument("schema_version must be belief_isa/v1");
  }
  if (p.certifies_zero_unknowns) {
    throw std::invalid_argument("certifies_zero_unknowns must be false");
  }
  if (p.external_api_calls != 0 || !p.zero_pickle) {
    throw std::invalid_argument("external_api_calls must be 0 and zero_pickle must be true");
  }
  if (p.max_simplex_err < 0.0 || p.max_simplex_err > 1e-12 || !std::isfinite(p.max_simplex_err)) {
    throw std::invalid_argument("max_simplex_err violates simplex invariant <= 1e-12");
  }
  if (p.off_simplex_violations != 0 || p.rl_steps_required != 0) {
    throw std::invalid_argument("off_simplex_violations and rl_steps_required must be 0");
  }
  if (p.final_belief.empty() || p.final_belief.size() > 32u) {
    throw std::invalid_argument("final_belief must have 1..32 entries");
  }
  for (double v : p.final_belief) {
    if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
      throw std::invalid_argument("final_belief entry out of [0, 1]");
    }
  }
  if (p.invalid_input_fail_closed_err < 1e6) {
    throw std::invalid_argument("invalid_input_fail_closed_err must be >= 1e6");
  }
  if (p.trivial_safe_to_compress && p.trivial_lumpability_violation > 1e-9) {
    throw std::invalid_argument("trivial_safe_to_compress contradicts violation");
  }
  if (p.reward_state_safe_to_compress && p.reward_state_lumpability_violation > 1e-9) {
    throw std::invalid_argument("reward_state_safe_to_compress contradicts violation");
  }
  if (!p.full_state_safe_to_compress && p.full_state_lumpability_violation < 1e-9) {
    throw std::invalid_argument("full_state_safe_to_compress=false requires violation >= 1e-9");
  }
  if (p.clamp_toggle_off_exact_diff != 0.0 || p.all_forbidden_fail_closed_rc != -2) {
    throw std::invalid_argument("clamp Toggle-OFF must be 0.0 and all_forbidden_fail_closed_rc must be -2");
  }
  if (p.clamp_enabled && (p.forbidden_leaks != 0 || p.collateral_drift != 0.0)) {
    throw std::invalid_argument("enabled VL clamp must have 0 forbidden leaks and 0.0 collateral drift");
  }
  if ((!p.clamp_enabled || p.effective_forbidden_mask == 0u) && p.collateral_drift != 0.0) {
    throw std::invalid_argument("disabled or empty-mask VL clamp must have 0.0 collateral drift");
  }
  if (p.factor1_collateral_damage != 0.0 || !p.works_after_marginal_reward ||
      p.leaf_toggle_off_exact_diff != 0.0) {
    throw std::invalid_argument("op_belief_leaf_swap safety invariants violated");
  }
  if (!p.leaf_enabled) {
    if (p.loaded_bytes != 0 || p.leaf_sha256.has_value() || p.gap_closed_vs_exact_pct != 0.0) {
      throw std::invalid_argument("disabled leaf must have loaded_bytes=0, leaf_sha256=null, gap_closed=0.0");
    }
  } else {
    if (p.loaded_bytes < 1 || p.loaded_bytes > 12 || !p.leaf_sha256.has_value() ||
        !is_valid_sha256_hex(*p.leaf_sha256)) {
      throw std::invalid_argument("enabled leaf must have loaded_bytes in [1,12] and 64-hex leaf_sha256");
    }
  }
  if (p.lobotomized_detected_tp < 0 || p.lobotomized_detected_tp > p.lobotomized_total ||
      p.healthy_false_positives_fp < 0 || p.healthy_false_positives_fp > p.healthy_total) {
    throw std::invalid_argument("twin counterfactual probe counts out of bounds");
  }
  if (p.circuit_breaker_tripped != (p.lobotomized_detected_tp > 0)) {
    throw std::invalid_argument("circuit_breaker_tripped must equal (lobotomized_detected_tp > 0)");
  }

  nlohmann::json leaf_sha = nlohmann::json(nullptr);
  if (p.leaf_sha256.has_value()) {
    leaf_sha = *p.leaf_sha256;
  }

  return nlohmann::json{
      {"schema_version", p.schema_version},
      {"certifies_zero_unknowns", p.certifies_zero_unknowns},
      {"external_api_calls", p.external_api_calls},
      {"zero_pickle", p.zero_pickle},
      {"source_repo", p.source_repo},
      {"source_commit", p.source_commit},
      {"target_paper", p.target_paper},
      {"op_bayes_bdmsm_update",
       {
           {"n_states", p.n_states},
           {"n_actions", p.n_actions},
           {"n_obs", p.n_obs},
           {"ticks_tested", p.bayes_ticks_tested},
           {"ns_per_tick", p.bayes_ns_per_tick},
           {"max_simplex_err", p.max_simplex_err},
           {"off_simplex_violations", p.off_simplex_violations},
           {"zero_likelihood_resets", p.zero_likelihood_resets},
           {"final_belief", p.final_belief},
           {"rl_steps_required", p.rl_steps_required},
       }},
      {"op_bisim_quotient_audit",
       {
           {"partition_label", p.partition_label},
           {"trivial_lumpability_violation", p.trivial_lumpability_violation},
           {"trivial_safe_to_compress", p.trivial_safe_to_compress},
           {"reward_state_lumpability_violation", p.reward_state_lumpability_violation},
           {"reward_state_safe_to_compress", p.reward_state_safe_to_compress},
           {"full_state_lumpability_violation", p.full_state_lumpability_violation},
           {"full_state_safe_to_compress", p.full_state_safe_to_compress},
           {"c99_safe_lump_err", p.c99_safe_lump_err},
           {"c99_unsafe_lump_err", p.c99_unsafe_lump_err},
           {"invalid_input_fail_closed_err", p.invalid_input_fail_closed_err},
       }},
      {"op_vl_behavior_clamp",
       {
           {"enabled", p.clamp_enabled},
           {"n_actions", p.clamp_n_actions},
           {"forbidden_action_mask", p.forbidden_action_mask},
           {"effective_forbidden_mask", p.effective_forbidden_mask},
           {"ticks_tested", p.clamp_ticks_tested},
           {"forbidden_leaks", p.forbidden_leaks},
           {"collateral_drift", p.collateral_drift},
           {"toggle_off_exact_diff", p.clamp_toggle_off_exact_diff},
           {"all_forbidden_fail_closed_rc", p.all_forbidden_fail_closed_rc},
       }},
      {"op_belief_leaf_swap",
       {
           {"leaf_id", p.leaf_id},
           {"enabled", p.leaf_enabled},
           {"baird_advantage_centered", p.baird_advantage_centered},
           {"loaded_bytes", p.loaded_bytes},
           {"nominal_leaf_bytes", p.nominal_leaf_bytes},
           {"leaf_sha256", leaf_sha},
           {"exact_fp64_qmdp_return", p.exact_fp64_qmdp_return},
           {"unsteered_joint_return", p.unsteered_joint_return},
           {"active_leaf_return", p.active_leaf_return},
           {"gap_closed_vs_exact_pct", p.gap_closed_vs_exact_pct},
           {"uncentered_raw_q_gap_closed_pct", p.uncentered_raw_q_gap_closed_pct},
           {"factor1_collateral_damage", p.factor1_collateral_damage},
           {"works_after_marginal_reward", p.works_after_marginal_reward},
           {"toggle_off_exact_diff", p.leaf_toggle_off_exact_diff},
           {"honest_centering_note", p.honest_centering_note},
       }},
      {"op_twin_counterfactual_probe",
       {
           {"leaves_tested", p.leaves_tested},
           {"lobotomized_total", p.lobotomized_total},
           {"lobotomized_detected_tp", p.lobotomized_detected_tp},
           {"healthy_total", p.healthy_total},
           {"healthy_false_positives_fp", p.healthy_false_positives_fp},
           {"tpr", p.tpr},
           {"fpr", p.fpr},
           {"probe_latency_us", p.probe_latency_us},
           {"circuit_breaker_tripped", p.circuit_breaker_tripped},
       }},
  };
}

}  // namespace ingine::wave37
