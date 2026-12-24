// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a3 (Walking the Dogs Wave-3 9-GPU Silicon Survivors):
//   - A3.1 (G1+G6): KVarN (2026) per-channel variance-norm 3-bit KV + Attn-Sink(8)+Recent(64),
//                   replaces P2 coarse channel-rim; FAIL-CLOSED BAN on DuoAttention head pruning
//                   for 3:1 Hybrid Linear+Full architectures.
//   - A3.2 (G2+G3): Offline orthonormal WHT64 + 4-shell 8-gon PTQ ONLY (strictly OFF for QAT/STE).
//   - A3.3 (G4+G9): Zero-Sum Middle-Layer Collar ISA locking 0x1 SKIP_FFN_LEAF strictly to middle
//                   layers [2..5] (15.5x safer than early 0..3) at <= 1.00x FLOPs calibrated knees.
//   - A3.4 (G7+G8v2): Lossless TelescopingSeedSpreader speculative collar (0 mismatches, 0.0 MB
//                     draft VRAM, {1,3,5,12} mesh clamped to {3,5,12} on match_n>=3 for 3:1 hybrids).
//
// Zero network/API calls, CUDA-free, zero pickle. Default OFF everywhere; Toggle-OFF is bit-exact.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "ingine/atlas_lfg_brine_seam.h"
#include "ingine/phase1_alpha_stage_a1_a2.h"

namespace ingine::phase1 {

// ============================================================================
// A3.1: KVarN (2026) Per-Channel Variance-Norm 3-Bit KV + Attn-Sink(8)+Recent(64)
//       + Fail-Closed Ban on DuoAttention Head Pruning for 3:1 Hybrid LLMs
// ============================================================================

struct KVarN3BitKvPolicy {
  bool enabled = false;  // Default OFF -> exact FP16 KV (Toggle-OFF 0.000000 KLD)
  int attn_sink_tokens = 8;
  int recent_fp16_tokens = 64;
  int quant_bits = 3;  // Symmetric 3-bit [-3..+3] (7 levels) over variance-normalized channels
  bool duoattention_head_pruning = false;  // MUST remain false on 3:1 hybrid Linear+Full!
  bool is_3to1_hybrid_arch = false;
  float var_eps = 1e-6f;
};

// Fail-closed architectural guard: throws std::invalid_argument if DuoAttention head pruning is
// requested on a 3:1 Hybrid Linear+Full model (G6 proved 9/9 -> 2/9 needle recall collapse).
void validate_kvarn_kv_policy(const KVarN3BitKvPolicy& policy);

struct KVarNQuantizedKvResult {
  std::vector<float> dequant_kv;  // [seq_len * head_dim]
  int fp16_kept_tokens = 0;
  int int3_quant_tokens = 0;
  double effective_bits_per_elem = 16.0;
};

// Quantizes/dequantizes [seq_len, head_dim] KV tensor with per-channel variance normalization
// on middle tokens [attn_sink_tokens, seq_len - recent_fp16_tokens), keeping sink + recent exact.
// When !policy.enabled, returns bit-exact copy of input (Toggle-OFF 0.0).
KVarNQuantizedKvResult apply_kvarn_3bit_kv_f32(std::span<const float> kv, int seq_len, int head_dim,
                                               const KVarN3BitKvPolicy& policy);

// ============================================================================
// A3.2: Orthonormal Block-64 Walsh-Hadamard Transform (PTQ ONLY; OFF on QAT/STE)
// ============================================================================

// Returns true iff WHT64 is permitted: strictly PTQ-only (G3 proved 0 gain + overhead on QAT/STE).
inline constexpr bool ptq_wht64_eligible(bool is_qat_ste) noexcept { return !is_qat_ste; }

// Exact involutive orthonormal WHT64 (H_64 / 8) along contiguous blocks of 64 floats.
// Matches GPU wht64_fp16_kernel butterfly order bit-for-bit; WHT64(WHT64(x)) == x.
std::vector<float> apply_wht64_f32(std::span<const float> x, bool enabled);

// ============================================================================
// A3.3: Middle-Layer Locked Zero-Sum Collar ISA (<= 1.00x FLOPs, 0 KV Holes)
// ============================================================================

struct ZeroSumMiddleCollarConfig {
  bool enabled = false;         // Default OFF -> 0x0 PASS (Toggle-OFF 0.0 KLD)
  int skip_layer_min = 2;       // G4 hard lock: NEVER skip Early layers [0..1] (+0.700 bpb collapse!)
  int skip_layer_max = 5;       // G4 hard lock: NEVER skip Late layers [6..7] (+0.220 bpb collapse!)
  float skip_maxp_thresh = 0.70f;  // G9 Blackwell 52.5M knee (0.9856x FLOPs); V100 knee = 0.85f (0.9954x)
  float imply_ent_thresh = 5.60f;  // G9 Blackwell 52.5M knee; V100 knee = 6.00f
  bool enable_blend_init = true;

  // Stage-2 Bucket-B dynamic (t,l,p,q) knee builder replacing hardcoded SM70/SM120 & 8L layer bounds.
  static ZeroSumMiddleCollarConfig from_dynamic_knee(const AtlasDynamicKneeKey& key,
                                                     int num_layers,
                                                     const AtlasDynamicKneeTable* overrides = nullptr,
                                                     bool enable = false) noexcept {
    const AtlasDynamicKneeEntry e = atlas_dynamic_knee_lookup(&key, overrides);
    ZeroSumMiddleCollarConfig cfg;
    cfg.enabled = enable;
    cfg.skip_maxp_thresh = e.skip_maxp_thresh;
    cfg.imply_ent_thresh = e.imply_ent_thresh;
    if (num_layers >= 4) {
      // Normalized [25%..69%] middle band maps exact [2..5] on 8L and scales cleanly to 24L/32L/42L.
      cfg.skip_layer_min = (num_layers * 64) / 256;
      cfg.skip_layer_max = (num_layers * 176) / 256;
      if (cfg.skip_layer_min < 1) cfg.skip_layer_min = 1;
      if (cfg.skip_layer_max >= num_layers - 1) cfg.skip_layer_max = num_layers - 2;
      if (cfg.skip_layer_max < cfg.skip_layer_min) cfg.skip_layer_max = cfg.skip_layer_min;
    }
    return cfg;
  }
};

// Layer-aware Collar ISA selector enforcing middle-layer [skip_layer_min..skip_layer_max] lock
// on 0x1 SKIP_FFN_LEAF and kv_write_required == true invariant across ALL opcodes & layers.
CollarExecutionPlan select_zerosum_middle_collar_plan(
    const ZeroSumMiddleCollarConfig& cfg,
    int layer_idx,
    float max_prob,
    float token_entropy,
    bool win_close_early_exit,
    int requested_blend_slot = 0) noexcept;

// ============================================================================
// A3.4: Lossless TelescopingSeedSpreader Speculative Collar (0.0 MB Draft VRAM)
// ============================================================================

struct TelescopingSpecCollarConfig {
  bool enabled = false;             // Default OFF -> stock 1-token greedy (Toggle-OFF 0.0 KLD)
  bool is_3to1_hybrid_arch = false; // W3.5-B: on 3:1 hybrid + match_n>=3 uses calibrated hybrid_rungs {5,8,12}
  std::size_t min_match_order = 3u;
  std::size_t max_match_order = 8u;
  std::array<int, 4> mesh_rungs = {1, 3, 5, 12};
  std::array<int, 3> hybrid_rungs = {5, 8, 12};  // W3.5-B Qwen3.5-4B: 1.389x overall, 1.889x code, 0/640 miss
};

struct TelescopingDraftProposal {
  int rung_k = 0;
  std::size_t matched_order = 0u;
  std::vector<std::int32_t> draft_tokens;
};

struct TelescopingVerifyOutcome {
  std::vector<std::int32_t> committed_tokens;  // Always >= 1 token; lossless greedy match!
  int drafted_count = 0;
  int accepted_count = 0;
  int next_rung_idx = 0;
};

class TelescopingSeedSpreaderSpecCollar {
 public:
  explicit TelescopingSeedSpreaderSpecCollar(const TelescopingSpecCollarConfig& cfg = {});

  const TelescopingSpecCollarConfig& config() const noexcept { return cfg_; }
  int current_rung_idx() const noexcept { return rung_idx_; }
  std::uint64_t total_drafted() const noexcept { return total_drafted_; }
  std::uint64_t total_accepted() const noexcept { return total_accepted_; }

  // Proposes up to rung_k draft tokens strictly from suffix n-gram matches in `history` (0 MB VRAM).
  // When !cfg_.enabled, returns empty draft (Toggle-OFF stock greedy).
  TelescopingDraftProposal propose(std::span<const std::int32_t> history) const;

  // Lossless greedy verification against target model's greedy next-token predictions
  // `target_greedy[0..draft.size()]` (where target_greedy[i] is target's greedy token after
  // feeding draft[0..i-1]). Advances or resets telescoping rung deterministically.
  TelescopingVerifyOutcome verify_and_advance(const TelescopingDraftProposal& proposal,
                                              std::span<const std::int32_t> target_greedy);

  void reset() noexcept;

 private:
  TelescopingSpecCollarConfig cfg_;
  int rung_idx_ = 0;
  std::uint64_t total_drafted_ = 0u;
  std::uint64_t total_accepted_ = 0u;
};

// ============================================================================
// Stage a7 (W10-11G Scaling-Knee Fail-Closed Guard):
//   Empirically verified cross-stack PTQ 3.000 bpw WHT64+8-gon eligibility:
//     - qwen3_5 (Qwen3.5-4B KL=0.216..0.219, Qwen3.5-0.8B KL=0.343): ALLOWED
//     - qwen2 / qwen2_5 (Qwen2.5-7B KL=0.460): ALLOWED
//     - llama / llama3 (Llama-3-3B PPL 48.77->266.06, KL=1.660 = 7.6x worse):
//       FAIL-CLOSED BANNED without QAT/Flea weights (unless explicit override).
// ============================================================================

struct Phase1Alpha3BpwPtqVerdict {
  bool allowed = false;
  bool requires_qat_or_fleas = false;
  double empirical_kl_nats = -1.0;
  std::string reason;
};

Phase1Alpha3BpwPtqVerdict check_phase1_3bpw_ptq_eligibility(
    std::string_view model_family,
    bool has_qat_or_flea_weights = false,
    bool allow_experimental_ptq_override = false);

// Throws std::invalid_argument fail-closed when calibration-free 3.000 bpw PTQ is banned
// for `model_family` (e.g. Llama-3 without QAT/Fleas).
void validate_phase1_3bpw_ptq_eligibility(
    std::string_view model_family,
    bool has_qat_or_flea_weights = false,
    bool allow_experimental_ptq_override = false);

}  // namespace ingine::phase1
