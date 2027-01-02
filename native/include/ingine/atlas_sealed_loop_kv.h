// SPDX-License-Identifier: Apache-2.0
//
// atlas_sealed_loop_kv.h - Clean-Room Per-Pass Sealed-Block Lloyd-Max KVarN KV Codec
// & Looping-Collar Auto Policy (atlas_sealed_loop_kv/v1) for Inkling-2-Mini and
// Minimal Viable Looping Collar + Molt & Bolt deployments.
//
// M97 Classical Provenance:
//   - Lloyd (1957) / Max (1960): optimal N(0,1) Gaussian scalar quantizer levels (2-bit 4-level,
//     3-bit 8-level) applied after per-channel standardization + per-(token, head) RMS scaling.
//   - Calibration-free sealed blocks (64 or 256 tokens, aligned with thermal_kv_1021 micro-pages):
//     once tokens age past Inkling's exact REL_EXTENT=1024 recent tail (preserving all d < 1024
//     relative biases identically) and exact Attn-Sink prefix (default 64), each completed block is
//     sealed ONCE with FP64-accumulated per-channel (mean, std) keyed by (visit_id, layer, pass).
//   - Per-loop-pass isolation (matching W10-6 separate RMSNorm per loop depth): pass 0, 1, 2
//     never pool KV block statistics, eliminating cross-pass error compounding on looped cores.
//   - Exact Toggle-OFF == 0.0: when enabled==false (or mode==Fp16Exact), raw vectors pass through
//     unmodified with 0.0 max_abs_diff and 0 sealed blocks.
//
// Zero CUDA dependency, zero network/API calls, zero pickle. Default OFF everywhere.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ingine::kv {

// Exact Inkling-2-Mini attention geometry constants (mirrors model_data.h & thermal_kv_1021.h).
inline constexpr int kInklingFullVisits = 8;        // L5, L11x3, L17x3, L23
inline constexpr int kInklingLastFullSlots = 4;     // L5, L11(shared), L17(shared), L23
inline constexpr int kInklingSlidingVisits = 40;    // 40 / 48 visits are fixed WINDOW=1024 SWA
inline constexpr int kInklingSlidingWindow = 1024;
inline constexpr int kInklingRelExtent = 1024;      // exact recent tail preserving d < 1024 rel_proj
inline constexpr int kInklingKvHeads = 8;
inline constexpr int kInklingHeadDim = 128;
inline constexpr int kInklingKvDim = kInklingKvHeads * kInklingHeadDim;  // 1024
inline constexpr int kInklingQ4RowBytes = 576;      // 512B nibbles + 64B FP16 scales
inline constexpr int kDefaultSinkTokens = 64;
inline constexpr int kDefaultRecentTokens = 1024;
inline constexpr int kDefaultSealedBlockTokens = 256;

// Classic Lloyd (1957) / Max (1960) optimal symmetric Gaussian N(0,1) quantizer tables.
inline constexpr std::array<float, 3> kLloydMax2Thresh = {
    -0.98159883f, 0.0f, 0.98159883f,
};
inline constexpr std::array<float, 4> kLloydMax2Centroids = {
    -1.51041761f, -0.45278003f, 0.45278003f, 1.51041761f,
};

inline constexpr std::array<float, 7> kLloydMax3Thresh = {
    -1.74798157f, -1.05000516f, -0.50055359f, 0.0f,
    0.50055359f, 1.05000516f, 1.74798157f,
};
inline constexpr std::array<float, 8> kLloydMax3Centroids = {
    -2.15194568f, -1.34390926f, -0.75600525f, -0.24509416f,
    0.24509416f, 0.75600525f, 1.34390926f, 2.15194568f,
};

enum class SealedKvMode : std::uint8_t {
  Fp16Exact = 0,         // Toggle-OFF exact baseline (0.0 diff)
  Q4_0Legacy = 1,        // Existing atlas-ingine Q4_0 (576 B/row = 4.50 bpe)
  Balanced3Bit = 2,      // 3-bit Lloyd-Max K + 3-bit Lloyd-Max V
  BalancedAsymK3V2 = 3,  // 3-bit Lloyd-Max K + 2-bit Lloyd-Max V (preserves softmax logit fidelity)
  Compact2Bit = 4,       // 2-bit Lloyd-Max K + 2-bit Lloyd-Max V (beats 0.85 GB @ 131K across 8 visits)
};

enum class SealedKvRequestMode : std::uint8_t {
  Auto = 0,              // Context- and RAM-pressure-aware knee selection
  Fp16 = 1,
  Balanced = 2,
  BalancedAsym = 3,
  Compact = 4,
};

enum class QuantCodebook : std::uint8_t {
  LloydMaxRms = 0,       // Per-channel standardize + per-(tok, head) RMS + Lloyd-Max Gaussian levels
  UniformAmax = 1,       // Baseline comparator: per-channel standardize + per-(tok, head) amax uniform
  WhtLloydMaxRms = 2,    // Per-channel standardize + orthonormal FWHT (Walsh-Hadamard) + RMS + Lloyd-Max (0 extra bytes!)
};

const char* sealed_kv_mode_name(SealedKvMode mode) noexcept;
const char* quant_codebook_name(QuantCodebook cb) noexcept;

// Exact IEEE-754 binary16 conversion helpers (deterministic, zero hardware F16C requirement).
std::uint16_t f32_to_fp16_ieee(float x) noexcept;
float fp16_to_f32_ieee(std::uint16_t h) noexcept;

// Packed payload sizing helpers (head_dim must be a positive multiple of 32).
inline constexpr std::size_t packed_words_per_head(int head_dim, int bits) noexcept {
  return (bits == 2) ? static_cast<std::size_t>(head_dim / 16)
                     : (bits == 3) ? static_cast<std::size_t>((head_dim / 32) * 3)
                                   : 0u;
}

inline constexpr std::size_t packed_row_bytes(int num_kv_heads, int head_dim, int bits) noexcept {
  const std::size_t words = static_cast<std::size_t>(num_kv_heads) * packed_words_per_head(head_dim, bits);
  return words * sizeof(std::uint32_t) + static_cast<std::size_t>(num_kv_heads) * sizeof(std::uint16_t);
}

inline constexpr std::size_t block_stats_bytes(int num_kv_heads, int head_dim) noexcept {
  // FP16 ch_mean + FP16 ch_std per (kv_head, channel) for one tensor (K or V).
  return 2u * static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(head_dim) * sizeof(std::uint16_t);
}

// ============================================================================
// Exact Inkling-2-Mini Memory Budget Accounting (131K / Arbitrary Context)
// ============================================================================

struct InklingKvBudgetConfig {
  int context_tokens = 131072;
  int full_slots = kInklingFullVisits;     // 8 (all passes isolated) or 4 (LastFull)
  int sliding_visits = kInklingSlidingVisits;
  int sliding_window = kInklingSlidingWindow;
  int kv_heads = kInklingKvHeads;
  int head_dim = kInklingHeadDim;
  int sink_tokens = kDefaultSinkTokens;
  int recent_tokens = kDefaultRecentTokens;
  int block_tokens = kDefaultSealedBlockTokens;
};

struct InklingKvBudget {
  SealedKvMode mode = SealedKvMode::Fp16Exact;
  int context_tokens = 0;
  int full_slots = 0;
  int exact_tokens = 0;
  int sealed_tokens = 0;
  int sealed_blocks_per_slot = 0;
  std::uint64_t swa_ring_bytes = 0;         // exact FP16 sliding rings (never quantized!)
  std::uint64_t global_exact_bytes = 0;     // exact FP16 sink + recent + partial tail
  std::uint64_t global_sealed_payload_bytes = 0;
  std::uint64_t global_sealed_stats_bytes = 0;
  std::uint64_t total_global_kv_bytes = 0;
  std::uint64_t total_kv_bytes = 0;
  std::uint64_t fp16_baseline_total_bytes = 0;
  double compression_ratio_vs_fp16 = 1.0;
};

InklingKvBudget compute_inkling_kv_budget(const InklingKvBudgetConfig& cfg, SealedKvMode mode) noexcept;

// ============================================================================
// Looping-Collar + Speculative Draft + Sealed KV Auto Policy (Bucket-B Knees)
// ============================================================================

struct SealedLoopCollarPolicyConfig {
  bool enabled = false;  // STRICT DEFAULT OFF -> Fp16Exact, Toggle-OFF == 0.0!
  SealedKvRequestMode requested_mode = SealedKvRequestMode::Auto;
  bool prefer_asym_balanced = false;        // true => K3/V2 for Balanced tier
  int auto_fp16_max_tokens = 16384;         // stay exact FP16 on short prompts when RAM allows
  int auto_compact_min_tokens = 98304;      // Neutrino-2 131K knee: <98,304 Balanced, >=98,304 Compact
  int spec_draft_max_tokens = 32768;        // step down speculative Bolt/Pass-0 head above 32K
  std::uint64_t kv_memory_budget_bytes = 0; // 0 => unlimited; else tighten tier if budget exceeded
  bool allow_last_full_sharing = false;     // default false => isolate all 8 loop visits
};

struct SealedLoopCollarDecision {
  bool toggle_enable = false;
  SealedKvMode effective_kv_mode = SealedKvMode::Fp16Exact;
  bool per_pass_stats_isolated = true;
  bool keep_sliding_rings_exact = true;
  bool kv_write_required = true;            // INVARIANT: 0 KV holes across all collar opcodes
  bool spec_draft_enabled = false;
  int effective_full_slots = kInklingFullVisits;
  std::uint64_t projected_total_kv_bytes = 0;
  const char* reason = "toggle_off";
};

SealedLoopCollarDecision resolve_sealed_loop_kv_policy(const SealedLoopCollarPolicyConfig& cfg,
                                                       const InklingKvBudgetConfig& geom,
                                                       int target_context_tokens,
                                                       bool draft_head_loaded) noexcept;

// ============================================================================
// Sealed Block Representation & Real Bit-Packed CPU Codec (2-bit & 3-bit)
// ============================================================================

struct SealedKvBlock {
  int visit_id = 0;          // 0..7 full-visit ID (isolates (layer, pass) stats!)
  int physical_layer = 0;    // 5, 11, 17, 23
  int loop_pass = 0;         // 0, 1, 2
  int block_start_pos = 0;   // first token position in this sealed block
  int num_tokens = 0;        // <= block_tokens
  int num_kv_heads = 0;
  int head_dim = 0;
  int bits = 0;              // 0 = raw FP32 exact passthrough (Toggle-OFF), 2 or 3 = bit-packed
  QuantCodebook codebook = QuantCodebook::LloydMaxRms;
  std::uint64_t state_epoch_id = 0;  // monotonic fence matching AtlasLfgBrineFrame

  // Per-(kv_head, channel) FP16 statistics for THIS block & THIS loop pass only.
  std::vector<std::uint16_t> ch_mean_fp16;  // [num_kv_heads * head_dim]
  std::vector<std::uint16_t> ch_std_fp16;   // [num_kv_heads * head_dim]

  // Bit-packed token payloads & per-(token, kv_head) FP16 scales.
  std::vector<std::uint32_t> packed_words;  // [num_tokens * num_kv_heads * packed_words_per_head]
  std::vector<std::uint16_t> tok_scale_fp16;  // [num_tokens * num_kv_heads]

  // Exact passthrough storage used ONLY when bits == 0 (Toggle-OFF == 0.0).
  std::vector<float> exact_passthrough;

  std::size_t stored_bytes() const noexcept;
};

// Seals a contiguous [num_tokens, num_kv_heads * head_dim] FP32 K or V block for a single
// (visit_id, physical_layer, loop_pass). When toggle_enable == false or bits == 0, stores exact
// passthrough with 0.0 reconstruction error.
SealedKvBlock seal_kv_block_f32(std::span<const float> src_f32, int num_tokens, int num_kv_heads,
                                int head_dim, int bits, QuantCodebook codebook, bool toggle_enable,
                                int visit_id, int physical_layer, int loop_pass,
                                int block_start_pos, std::uint64_t state_epoch_id,
                                float var_eps = 1e-6f);

// Seals a block using externally supplied (pooled/foreign) FP16 channel stats - used strictly
// by S=0 A/B falsification tests to measure cross-pass stat contamination vs per-pass isolation.
SealedKvBlock seal_kv_block_with_external_stats_f32(
    std::span<const float> src_f32, int num_tokens, int num_kv_heads, int head_dim, int bits,
    QuantCodebook codebook, std::span<const std::uint16_t> ext_mean_fp16,
    std::span<const std::uint16_t> ext_std_fp16, int visit_id, int physical_layer, int loop_pass,
    int block_start_pos, std::uint64_t state_epoch_id);

// Unpacks a sealed block back into contiguous [num_tokens, num_kv_heads * head_dim] FP32.
void unpack_kv_block_f32(const SealedKvBlock& blk, std::span<float> dst_f32);

// Exact reference Q4_0 group-32 roundtrip (mirrors Inkling KV_Q4_ROW_BYTES=576) for apples-to-apples
// CPU Pareto comparisons against Sealed-Block 3-bit and 2-bit Lloyd-Max KVarN.
void roundtrip_q4_0_g32_f32(std::span<const float> src_f32, std::span<float> dst_f32);

// Computes exact softmax attention weights & KL(P_ref || P_hat) for one GQA query head over T keys,
// returning KL divergence (in nats), output vector L2 relative error, and argmax key index.
struct AttentionQualityMetrics {
  double kl_nats = 0.0;
  double output_rel_l2 = 0.0;
  int ref_argmax_pos = -1;
  int hat_argmax_pos = -1;
};

AttentionQualityMetrics evaluate_single_head_attention_f32(
    std::span<const float> q_head,         // [head_dim]
    std::span<const float> k_ref_head,     // [T * head_dim]
    std::span<const float> v_ref_head,     // [T * head_dim]
    std::span<const float> k_hat_head,     // [T * head_dim]
    std::span<const float> v_hat_head,     // [T * head_dim]
    int seq_len, int head_dim);

}  // namespace ingine::kv
