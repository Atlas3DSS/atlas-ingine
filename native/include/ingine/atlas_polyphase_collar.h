// SPDX-License-Identifier: Apache-2.0
//
// atlas_polyphase_collar.h - Clean-Room Polyphase Looped Probability-Space Mixture Head
// & Appendix D Sequential Limit-Cycle + Appendix E Surprise Gate (atlas_polyphase_collar/v1).
//
// M97 Attribution & Prior-Art Lineage:
//   - Modern paper: Wang, Geng, Chen, Sun, Wang & Ge (Dec 23, 2026), "Polyphase Looped
//     Language Models" (arXiv:2612.39608). Implemented strictly clean-room from equations.
//   - Foundational ancestors: Jacobs et al. (1991) Adaptive Mixtures of Local Experts
//     (responsibility gradients); Yang et al. (2018) Breaking the Softmax Bottleneck (MoS);
//     Graves (2016) ACT / Banino et al. (2021) PonderNet (compute-cost gate);
//     Vaswani et al. (2017) sinusoidal phase embedding; Konishi & Kawahara (2023)
//     limit-cycle DEQs.
//
// Core invariants:
//   1. Strictly probability-space marginalization: log p_K(y) = logsumexp_k(log p_k(y)) - log(K),
//      NEVER state-averaging or logit-averaging.
//   2. Exact Toggle-OFF == 0.0: when enabled == false (or mode == Off), executes unmodified
//      base decode path with 0 extra block/decode evaluations and 0.0 max_abs_diff.
//   3. Appendix D sequential period-K limit-cycle mode over last K loop rounds (supports K >= 2,
//      incl. Inkling native PASSES = 3) with kv_write_required == true (0 KV holes).
//   4. Appendix E 1-vector compute-vs-report surprise gate g = sigmoid(w^T h_hat + c) with
//      soft training blend and hard eval skip (g <= threshold => 0 phase evaluations).
//   5. Zero CUDA dependency, zero network/API calls, zero pickle. Default OFF everywhere.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ingine::phase1 {

enum class PolyphaseMode : std::uint8_t {
  Off = 0,                   // Strict Toggle-OFF == 0.0 unmodified base path
  ParallelMixture = 1,       // Eq. (3)-(5): K even parallel phases side-by-side around h_R
  SequentialLimitCycle = 2,  // Appendix D: sequential period-K limit-cycle over last K loop rounds
};

const char* polyphase_mode_name(PolyphaseMode mode) noexcept;

struct PolyphaseCollarConfig {
  bool enabled = false;  // STRICT DEFAULT OFF -> Toggle-OFF == 0.0
  PolyphaseMode mode = PolyphaseMode::ParallelMixture;
  int d_model = 0;
  int k_phases = 4;            // ParallelMixture requires even >= 2; SequentialLimitCycle requires >= 2
  float eps = 1e-6f;
  float phi0_rad = 0.0f;       // 0.0 deterministic at eval (K=4 => +a, +b, -a, -b)
  float gate_threshold = 0.5f; // Hard eval skip threshold for Appendix E surprise gate
  bool apply_gate_to_state = true;
  bool hard_eval_skip = false; // If true and g <= gate_threshold: skip all K phase calls, emit log_p0
  bool compute_logit_avg_control = false;  // Optional Table 15 diagnostic control
};

struct PolyphaseOutput {
  bool toggle_active = false;
  bool gate_skipped = false;
  bool kv_write_required = true;  // INVARIANT: always true (0 KV holes across all modes)
  PolyphaseMode effective_mode = PolyphaseMode::Off;
  float gate_prob = 0.0f;
  int phase_blocks_executed = 0;
  int decode_calls_executed = 0;
  std::vector<float> log_p0;          // Base distribution log_softmax(decode(h_R)) [V]
  std::vector<float> log_p2;          // Opposite-pair (k=0, K/2) probability mixture [V] (when K even)
  std::vector<float> log_pK;          // Primary Eq. (5) K-phase probability-space mixture [V]
  std::vector<float> log_p_logit_avg; // Optional Table 15 control (empty unless enabled)
};

struct AppendixELossResult {
  double loss_total = 0.0;
  double l_all = 0.0;
  double l_gate = 0.0;
  double nll0 = 0.0;
  double nll2 = 0.0;
  double nllK = 0.0;
  float gate_prob = 0.0f;
};

// Numerically stable scalar/vector helpers (FP64-accumulated for deterministic cross-platform parity).
float polyphase_rms(std::span<const float> x, float eps = 1e-6f);
void polyphase_rms_norm(std::span<const float> x, std::span<float> out, float eps = 1e-6f);
void polyphase_log_softmax(std::span<const float> logits, std::span<float> out_log_probs);
float polyphase_sigmoid(float z) noexcept;

// Exact Appendix E (Eq. 12) single-token loss matching kernals/scripts/polyphase_head.py.
AppendixELossResult compute_appendix_e_loss(std::span<const float> log_p0,
                                            std::span<const float> log_p2,
                                            std::span<const float> log_pK,
                                            float gate_prob, int target_token_id,
                                            float lam_gate = 0.05f, float rho = 0.5f);

class PolyphaseCollarHead {
 public:
  // Block callback: given normalized input state h_in [D] and phase index k in [0..K-1], returns delta_h [D].
  using BlockFn = std::function<std::vector<float>(std::span<const float> h_in, int phase_idx)>;
  // Decode callback: given hidden state h [D], returns vocabulary logits [V].
  using DecodeFn = std::function<std::vector<float>(std::span<const float> h_state)>;

  explicit PolyphaseCollarHead(const PolyphaseCollarConfig& cfg);

  const PolyphaseCollarConfig& config() const noexcept { return cfg_; }
  std::size_t num_params() const noexcept { return static_cast<std::size_t>(3 * cfg_.d_model + 2); }
  std::size_t fp32_param_bytes() const noexcept { return num_params() * sizeof(float); }

  void set_phase_basis(std::span<const float> phase_a, std::span<const float> phase_b);
  void set_res_scale(float res_scale);
  void set_gate_params(std::span<const float> gate_w, float gate_c);

  std::span<const float> phase_a() const noexcept { return phase_a_; }
  std::span<const float> phase_b() const noexcept { return phase_b_; }
  float res_scale() const noexcept { return res_scale_; }
  std::span<const float> gate_w() const noexcept { return gate_w_; }
  float gate_c() const noexcept { return gate_c_; }

  // Eq. (11): g = sigmoid(w^T (h / rms(h)) + c).
  float evaluate_gate(std::span<const float> h_base) const;

  // Eq. (3): d(phi_k) = rms(h_state) * (a * cos(phi_k) + b * sin(phi_k)).
  void compute_phase_shift(std::span<const float> h_state, int phase_idx,
                           std::span<float> out_shift) const;

  // Eq. (3)-(5) + Appendix E parallel K-phase probability-space mixture around h_base [D].
  // When !cfg_.enabled or mode==Off: invokes decode_fn(h_base) ONCE, 0 block_fn calls, Toggle-OFF==0.0.
  PolyphaseOutput forward_parallel(std::span<const float> h_base, const BlockFn& block_fn,
                                   const DecodeFn& decode_fn) const;

  // Appendix D sequential period-K limit-cycle mode over the last K loop rounds starting from
  // h_entry [D]. When !cfg_.enabled or mode==Off (or hard-skipped by Appendix E gate): runs K
  // unmodified sequential rounds with zero phase shift and decodes ONLY the final round once.
  PolyphaseOutput forward_sequential_limit_cycle(std::span<const float> h_entry,
                                                 const BlockFn& round_block_fn,
                                                 const DecodeFn& decode_fn) const;

 private:
  void validate_finite_vec(std::span<const float> v, const char* name) const;
  static void logsumexp_mix(const std::vector<std::vector<float>>& log_probs_list,
                            std::vector<float>& out_mix);

  PolyphaseCollarConfig cfg_;
  std::vector<float> phase_a_;
  std::vector<float> phase_b_;
  float res_scale_ = 0.15f;
  std::vector<float> gate_w_;
  float gate_c_ = 0.0f;
};

}  // namespace ingine::phase1
