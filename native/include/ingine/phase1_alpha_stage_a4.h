// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a4: End-to-End Multi-Layer Decode PoC Composition Contract (C++20, CUDA-free).
//
// Composes ALL verified Phase 1 Alpha primitives (a0 + a1 + a2 + a3) into a single fail-closed,
// Toggle-OFF bit-exact multi-layer decode planner and stateful session:
//   - A0.1 / A3.4: 3.000 bpw LUT GEMV (arch-tuned fused_gemv_max_m: 6 on SM120, 8 on SM89/SM86)
//                  + single reusable FP16 Layer Drop-Tank TC for larger speculative bursts (M > max_m).
//   - A1 (W10-6):  Separate RMSNorm depth slots (slot 0 = Pass-1 invariant, slot 1 = subset loop-2).
//   - A2 (W10-7):  0x4 BLEND_INIT 4-slot r=4 residual blend + M43 Persistent Distant-Copy Ville Head.
//   - A3.1 (G1+G6): KVarN 3-bit KV + Attn-Sink(8)+Recent(64) with fail-closed DuoAttention hybrid ban.
//   - A3.2 (G2+G3): Orthonormal WHT64 strictly PTQ-only (fail-closed rejected when is_qat_ste == true).
//   - A3.3 (G4+G9): Middle-layer locked 0x1 SKIP_FFN_LEAF on layers [2..n_layers-3] with 0 KV holes.
//   - A3.4 (G7):    Lossless 0.0 MB VRAM TelescopingSeedSpreader speculative collar ({1,3,5,12} or
//                   {3,5,12} on 3:1 hybrids).
//
// Default OFF everywhere (cfg.enabled == false -> stock 1-pass FP16 baseline, 0.000000 KLD).
// Zero network/API calls, zero pickle.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "ingine/phase1_alpha_stage_a1_a2.h"
#include "ingine/phase1_alpha_stage_a3.h"

namespace ingine::phase1 {

inline constexpr int recommended_stage_a4_fused_gemv_max_m(int sm_major, int sm_minor) noexcept {
  (void)sm_minor;
  return (sm_major >= 12) ? 4 : 8;
}

struct StageA4DecodeConfig {
  bool enabled = false;  // Default OFF -> stock 1-pass FP16 decode (Toggle-OFF 0.000000 KLD)

  // Multi-layer transformer geometry
  int n_layers = 8;
  int hidden_dim = 2560;
  int ffn_dim = 6912;
  int head_dim = 128;
  int n_kv_heads = 4;
  bool is_3to1_hybrid_arch = false;
  bool is_qat_ste = false;

  // Stage a0 + a3: 3.000 bpw linear path + arch-tuned GEMV/Drop-Tank crossover
  bool use_3bpw_weights = true;
  int fused_gemv_max_m = 6;  // 6 on SM120 Blackwell, 8 on SM89/SM86

  // Stage a3.2: WHT64 PTQ-only rotation (fail-closed rejected if is_qat_ste == true)
  bool enable_wht64_ptq = true;

  // Stage a1: Separate RMSNorm depth slots for recurrent subset loop-2
  LoopDepthRmsNormConfig rmsnorm_cfg{};

  // Stage a3.3 + a2: Middle-layer locked Zero-Sum Collar ISA + 0x4 BLEND_INIT
  ZeroSumMiddleCollarConfig collar_cfg{};
  std::vector<int> loop_subset_layers = {2, 4, 5};

  // Stage a3.1: KVarN 3-bit KV + Attn-Sink(8)+Recent(64)
  KVarN3BitKvPolicy kvarn_kv{};

  // Stage a3.4: TelescopingSeedSpreader lossless speculative collar (0.0 MB VRAM)
  TelescopingSpecCollarConfig spec_cfg{};

  // Stage a2: M43 Persistent Distant-Copy + Causal Ville e-Process Head
  M43VilleConfig m43_ville_cfg{};

  // Wave-3.5-C: Orthogonal Online Fast-Weight TTT + 1 MB Episodic Sleep Consolidation
  // (stacks orthogonally with M43+Ville: -0.106 bpb over 7 MB stream, Q7 -0.228 bpb)
  bool enable_online_ttt_episodic = false;
  std::uint64_t ttt_sleep_boundary_bytes = 1048576u;  // 1 MB boundary sleep consolidation
  std::uint32_t ttt_bytes_per_token_est = 4u;
};

// Fail-closed architectural invariant validator. Throws std::invalid_argument on any violation:
//   - Invalid dimensions (n_layers < 4, hidden/ffn not divisible by 64, head/kv <= 0)
//   - DuoAttention head pruning on 3:1 hybrid architecture (G6 collapse)
//   - WHT64 enabled during QAT/STE training (G3 killed)
//   - Middle-layer FFN skip unlocking Early [0..1] or Late [n_layers-2..n_layers-1] (G4 collapse)
//   - Out-of-range loop_subset_layers or invalid fused_gemv_max_m
void validate_stage_a4_config(const StageA4DecodeConfig& cfg);

struct StageA4LayerOp {
  int layer_idx = 0;
  int pass_idx = 0;  // 0 = Pass-1 baseline, 1 = Pass-2 recurrent subset loop
  CollarOpcode opcode = CollarOpcode::Pass;
  int rmsnorm_depth_slot = 0;  // 0 for Pass-1, 1 for Pass-2
  bool use_3bpw = false;
  bool use_wht64 = false;
  bool kv_write_required = true;  // INVARIANT: ALWAYS true on Pass-1 across ALL opcodes (0 KV holes!)
  bool run_ffn = true;
  bool run_blend_init = false;
  int blend_slot = -1;
};

struct StageA4StepPlan {
  bool stage_a4_active = false;
  int batch_tokens = 1;           // M = 1 (decode) or M = 1 + draft_len (spec verify burst)
  bool use_fused_gemv = false;    // true when M <= fused_gemv_max_m, else reusable Drop-Tank TC
  int kv_holes = 0;               // INVARIANT: ALWAYS 0!
  int pass1_ffn_executed = 0;
  int pass1_ffn_skipped = 0;
  int pass2_loop_layers = 0;
  double effective_ffn_ratio = 1.0;  // (pass1_ffn_executed + pass2_loop_layers) / n_layers
  std::vector<StageA4LayerOp> ops;
};

// Plans the exact multi-layer execution schedule for a single decode or speculative verify step.
// When !cfg.enabled (Toggle-OFF), emits strictly stock Pass-1 0x0 PASS across all n_layers with
// use_3bpw=false, use_wht64=false, rmsnorm_depth_slot=0, effective_ffn_ratio=1.0, kv_holes=0.
StageA4StepPlan plan_stage_a4_multilayer_step(
    const StageA4DecodeConfig& cfg,
    int batch_tokens,
    float max_prob,
    float token_entropy,
    bool win_close_early_exit,
    int requested_blend_slot = 0);

struct StageA4SessionSummary {
  std::uint64_t decode_steps = 0u;
  std::uint64_t tokens_committed = 0u;
  std::uint64_t spec_drafted = 0u;
  std::uint64_t spec_accepted = 0u;
  std::uint64_t kv_holes_total = 0u;
  std::uint64_t ffn_layers_executed = 0u;
  std::uint64_t ffn_layers_baseline = 0u;
  std::uint64_t m43_hits = 0u;
  std::uint64_t m43_correct = 0u;
  std::uint64_t ttt_bytes_processed = 0u;
  std::uint64_t ttt_sleep_consolidations = 0u;

  double tokens_per_step() const noexcept {
    return (decode_steps > 0u) ? (static_cast<double>(tokens_committed) / static_cast<double>(decode_steps)) : 0.0;
  }
  double mean_ffn_flops_ratio() const noexcept {
    return (ffn_layers_baseline > 0u)
               ? (static_cast<double>(ffn_layers_executed) / static_cast<double>(ffn_layers_baseline))
               : 1.0;
  }
};

// Stateful multi-step decode coordinator wrapping TelescopingSeedSpreader + M43 Ville Head +
// Zero-Sum multi-layer planner. Toggle-OFF (!cfg.enabled) commits 1 token/step stock greedy.
class StageA4DecodeSession {
 public:
  explicit StageA4DecodeSession(StageA4DecodeConfig cfg);

  const StageA4DecodeConfig& config() const noexcept { return cfg_; }
  const StageA4SessionSummary& summary() const noexcept { return summary_; }
  const std::vector<std::int32_t>& history() const noexcept { return history_; }

  void seed_prompt(std::span<const std::int32_t> prompt_tokens);

  // Proposes Telescoping speculative draft tokens (empty when !cfg_.enabled).
  TelescopingDraftProposal propose_spec_burst() const;

  // Plans the multi-layer forward pass for the proposed burst (M = 1 + draft.size()).
  StageA4StepPlan plan_burst_forward(const TelescopingDraftProposal& proposal,
                                     float max_prob,
                                     float token_entropy,
                                     bool win_close_early_exit,
                                     int requested_blend_slot = 0) const;

  // Mixes final-token probabilities with M43+Ville (bit-exact passthrough when !cfg_.enabled).
  std::vector<double> mix_head_probabilities(std::span<const double> base_probs,
                                             M43Prediction* out_pred = nullptr) const;

  // Verifies burst losslessly against target greedy tokens [0..draft.size()], advances
  // Telescoping rung, updates M43+Ville strictly causally, and accumulates FLOPs/KV telemetry.
  TelescopingVerifyOutcome commit_burst(
      const TelescopingDraftProposal& proposal,
      const StageA4StepPlan& plan,
      std::span<const std::int32_t> target_greedy,
      std::span<const double> last_base_probs);

  void reset() noexcept;

 private:
  StageA4DecodeConfig cfg_;
  TelescopingSeedSpreaderSpecCollar spec_;
  M43PersistentDistantCopyVilleHead m43_;
  std::vector<std::int32_t> history_;
  StageA4SessionSummary summary_{};
};

}  // namespace ingine::phase1
