// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a1 (Middle/Loop) & Stage a2 (Top/Head) Offline C++20 Contracts:
//   - Stage a1 (W10-6): Separate RMSNorm slot per loop depth + Win-Close gated loop-2 +
//     Exact Toggle-OFF (0.000000 KLD, pass1_invariance_diff == 0.0).
//   - Stage a2 (W10-7): Bidirectional Collar Opcode ISA (0x0 PASS, 0x1 SKIP_FFN_LEAF w/ 0 KV holes,
//     0x2 LOOP_FULL, 0x3 LOOP_SUBSET 2->4->5, 0x4 BLEND_INIT 4-slot r=4) + M43 Persistent
//     Distant-Copy 5-gram + strictly F_{t-1}-causal Ville e-process wealth-mixing head.
//
// Zero network/API calls, CUDA-free, zero pickle. Default OFF everywhere; Toggle-OFF is bit-exact.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ingine::phase1 {

// ============================================================================
// Stage a1: Separate RMSNorm Slot per Loop Depth + Gated Loop-2 Early-Exit
// ============================================================================

struct LoopDepthRmsNormConfig {
  bool enabled = false;  // Default OFF -> always uses depth_slot 0 (exact Toggle-OFF)
  int n_layers = 8;
  int max_loop_depths = 2;  // depth 0 = Pass-1 baseline; depth 1.. = recurrent loop slots
  int hidden_dim = 0;
  float eps = 1e-6f;
};

class LoopDepthRmsNormTable {
 public:
  explicit LoopDepthRmsNormTable(const LoopDepthRmsNormConfig& cfg);

  const LoopDepthRmsNormConfig& config() const noexcept { return cfg_; }

  // Install gamma[H] for (layer_idx, depth_slot). depth_slot == 0 is Pass-1 baseline.
  void set_slot_gamma(int layer_idx, int depth_slot, std::span<const float> gamma);

  // Select effective gamma slot: returns slot 0 whenever !cfg_.enabled OR depth_slot == 0,
  // guaranteeing pass1_invariance_diff == 0.0 and toggle_off_max_abs_diff == 0.0.
  std::span<const float> select_gamma(int layer_idx, int depth_slot) const;

  // CPU reference RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * gamma[slot][i].
  std::vector<float> apply_rmsnorm(int layer_idx, int depth_slot, std::span<const float> x) const;

 private:
  LoopDepthRmsNormConfig cfg_;
  std::vector<float> slots_;  // [n_layers * max_loop_depths * hidden_dim]
};

struct Loop2GateConfig {
  bool enabled = false;            // Default OFF -> never triggers loop-2 (Toggle-OFF 0.0 KLD)
  float entropy_threshold = 3.2f;  // W10-7 calibrated trigger threshold
  float win_close_early_exit_conf = 0.85f;
};

struct Loop2GateDecision {
  bool run_loop2 = false;
  bool skipped_by_win_close = false;
  const char* reason = "toggle_off";
};

Loop2GateDecision evaluate_loop2_gate(const Loop2GateConfig& cfg, float token_entropy,
                                      bool win_close_fired, float win_close_conf) noexcept;

// ============================================================================
// Stage a2: Bidirectional Collar Opcode ISA (0x0..0x4) + 4-Slot r=4 BLEND_INIT
// ============================================================================

enum class CollarOpcode : std::uint8_t {
  Pass = 0x0,         // Standard 1-pass forward (baseline invariant)
  SkipFfnLeaf = 0x1,  // Skip FFN leaf ONLY; Attention + KV write ALWAYS runs (0 KV holes!)
  LoopFull = 0x2,     // Full recurrent loop-2 with separate RMSNorm depth_slot=1
  LoopSubset = 0x3,   // Subset recurrent loop-2 (e.g. layers {2, 4, 5})
  BlendInit = 0x4,    // 4-slot r=4 low-rank residual blend + subset loop-2
};

struct CollarIsaConfig {
  bool enabled = false;                  // Default OFF -> always emits 0x0 PASS (Toggle-OFF 0.0 KLD)
  float skip_ffn_max_entropy = 0.45f;    // Low-entropy leaf token -> 0x1 SKIP_FFN_LEAF
  float loop_subset_min_entropy = 3.2f;  // High-entropy token -> 0x3 LOOP_SUBSET / 0x4 BLEND_INIT
  bool enable_blend_init = true;         // Upgrade 0x3 -> 0x4 when blend_slot_idx in [0..3]
  std::vector<int> loop_subset_layers = {2, 4, 5};
};

struct CollarExecutionPlan {
  CollarOpcode opcode = CollarOpcode::Pass;
  bool kv_write_required = true;  // INVARIANT: ALWAYS true across ALL opcodes (0 KV holes!)
  bool run_ffn = true;
  bool run_loop2 = false;
  bool run_blend_init = false;
  int blend_slot = -1;            // [0..3] when opcode == BlendInit
  int rmsnorm_depth_slot = 0;     // 0 for Pass/SkipFfnLeaf, 1 for loop-2 opcodes
};

CollarExecutionPlan select_collar_plan(const CollarIsaConfig& cfg, float token_entropy,
                                       bool win_close_early_exit, int requested_blend_slot = 0) noexcept;

// 4-slot rank-4 residual blend (0x4 BLEND_INIT): h_out = h + scale * U[slot] * (V[slot]^T * h).
// When !enabled or slot < 0, returns bit-exact copy of h (Toggle-OFF 0.0).
inline constexpr std::size_t kBlendInitSlots = 4u;
inline constexpr std::size_t kBlendInitRank = 4u;

struct BlendInitRank4Table {
  int hidden_dim = 0;
  std::array<std::vector<float>, kBlendInitSlots> u_mats;  // each [H * 4] row-major
  std::array<std::vector<float>, kBlendInitSlots> v_mats;  // each [4 * H] row-major

  void init_zeros(int h);
  std::vector<float> apply(std::span<const float> h, int slot, float scale, bool enabled) const;
};

// ============================================================================
// Stage a2: M43 Persistent Distant-Copy 5-gram + Causal Ville e-Process Head
// ============================================================================

struct M43VilleConfig {
  bool enabled = false;        // Default OFF -> returns base probs untouched (Toggle-OFF 0.0 KLD)
  std::size_t ngram_order = 5u;
  std::size_t min_distant_gap = 64u;  // Persistent distant copy beyond short-context window
  double copy_sharpness = 0.85;       // Pointer expert mass on matched token
  double ville_eta = 0.25;            // Damped likelihood-ratio step (exact valid e-value E[e]=1)
  double fixed_share = 0.02;          // Helmbold-Schapire floor preventing wealth extinction
};

struct M43Prediction {
  bool distant_hit = false;
  std::int32_t predicted_token = -1;
  std::size_t copy_distance = 0u;
  double ville_copy_weight = 0.0;
};

// Strictly F_{t-1}-causal persistent distant-copy pointer (zero epoch eviction -> immune to NG-01-04)
// mixed with base neural/Cube-Map distribution via predictable Ville e-process convex wealth.
class M43PersistentDistantCopyVilleHead {
 public:
  explicit M43PersistentDistantCopyVilleHead(const M43VilleConfig& cfg = {});

  const M43VilleConfig& config() const noexcept { return cfg_; }
  double copy_expert_weight() const noexcept { return w_copy_; }
  std::uint64_t total_hits() const noexcept { return hits_total_; }
  std::uint64_t correct_hits() const noexcept { return hits_correct_; }
  double empirical_precision() const noexcept {
    return (hits_total_ > 0u) ? (static_cast<double>(hits_correct_) / static_cast<double>(hits_total_)) : 0.0;
  }

  // Strictly F_{t-1} query: returns distant-copy pointer hit (if any) without mutating state.
  M43Prediction query_distant_copy() const noexcept;

  // Mixes base_probs[V] with M43 distant-copy expert using current F_{t-1}-predictable Ville weight.
  // When !cfg_.enabled, returns exact copy of base_probs (Toggle-OFF 0.000000 KLD!).
  std::vector<double> mix_probabilities(std::span<const double> base_probs,
                                        M43Prediction* out_pred = nullptr) const;

  // Strictly causal post-observation update after true token `actual_token` is revealed:
  // updates Ville e-process wealth FIRST (using F_{t-1} forecast), then inserts 5-gram into persistent table.
  void observe_and_update(std::int32_t actual_token, std::span<const double> base_probs);

  void reset() noexcept;

 private:
  static std::uint64_t hash_ctx(std::span<const std::int32_t> ctx) noexcept;

  M43VilleConfig cfg_;
  std::vector<std::int32_t> history_;
  std::unordered_map<std::uint64_t, std::size_t> ctx_last_pos_;  // Persistent: zero epoch eviction!
  double w_base_ = 0.5;
  double w_copy_ = 0.5;
  double log_wealth_base_ = 0.0;
  double log_wealth_copy_ = 0.0;
  std::uint64_t hits_total_ = 0u;
  std::uint64_t hits_correct_ = 0u;
};

}  // namespace ingine::phase1
