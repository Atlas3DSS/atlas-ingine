// Exact FP32 CPU reference kernels for Muse-Glimmer-1.5-30B:
//   - 3:1 [Local-RoPE SWA-2048 x3, Global-NoPE x1] text backbone + all 4 HybridKvPolicy modes
//   - Exact QAD fractional_q4 (gs=32) and Q4_1 (gs=32) KV codecs + dynamic per-token INT8 activation quant
//   - Hot-loadable LoRA hooks + Plato's Key residual taps
//   - Native DFlash-2 speculative drafter (dynamic depthwise conv + candidate_selector Viterbi) + <15% auto-bypass
//   - Native mmproj 50L ViT-G/14 vision encoder + 3-layer BF16 projector + AV_LOCK advisory score
// Strictly CUDA-free host header.
#pragma once

#include "backends/muse_glimmer/muse_glimmer_config.h"
#include "backends/muse_glimmer/muse_glimmer_weights.h"

#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ingine::backends::muse_glimmer {

// ---- Quantization reference primitives -------------------------------------------------------------------------

// Exact QAT fractional_q4 gs=32 block (20 bytes per 32 values: fp16 scale, fp16 offset, 16B packed uint4 nibbles).
struct FractionalQ4Block32 {
  std::uint16_t scale_f16 = 0;
  std::uint16_t offset_f16 = 0;
  std::uint8_t qs[16] = {};
};

// Exact Q4_1 gs=32 block (20 bytes per 32 values: fp16 d, fp16 m, 16B packed uint4 nibbles).
struct Q41Block32 {
  std::uint16_t d_f16 = 0;
  std::uint16_t m_f16 = 0;
  std::uint8_t qs[16] = {};
};

void quantize_fractional_q4_32(const float* src, int n, FractionalQ4Block32* dst);
void dequantize_fractional_q4_32(const FractionalQ4Block32* src, int n, float* dst);

void quantize_q4_1_32(const float* src, int n, Q41Block32* dst);
void dequantize_q4_1_32(const Q41Block32* src, int n, float* dst);

// Dynamic per-token symmetric INT8 activation quantization matching qat_quantization_spec.json:
// scale = fp16(max(amax / 127.0, 2^-24)); q = rtne(x / scale).clamp(-127, 127); out = q * scale.
void quant_dequant_int8_per_token(const float* src, int n, float* dst);

// ---- Hybrid KV Cache State (CPU Reference) ---------------------------------------------------------------------

struct LayerKvStateCpu {
  bool is_global = false;
  int max_slots = 0;  // sliding_window for local layers, max_ctx for global layers
  int kv_dim = 0;
  // Exact storage mode selected by HybridKvPolicy: 0 = BF16, 1 = FractionalQ4 (gs=32), 2 = Q4_1 (gs=32)
  int storage_kind = 0;

  std::vector<std::uint16_t> k_bf16, v_bf16;
  std::vector<FractionalQ4Block32> k_fq4, v_fq4;
  std::vector<Q41Block32> k_q41, v_q41;
  std::vector<int> slot_pos;  // logical position stored in each physical slot (-1 if empty)

  void init(bool global, int slots, int dim, int kind);
  void reset();
  void store_token(int pos, const float* k_vec, const float* v_vec);
  void load_slot(int slot, float* k_out, float* v_out) const;
  [[nodiscard]] std::size_t bytes() const noexcept;
};

struct MuseGlimmerCpuState {
  MuseGlimmerConfig config;
  HybridKvPolicy kv_policy = HybridKvPolicy::GlobalQ4LocalBf16;
  int max_ctx = 0;
  int seq_len = 0;
  bool use_dynamic_int8_act = false;  // matches QAT INT8a recipe when enabled
  std::vector<LayerKvStateCpu> layers;

  // Last step's captured target layer outputs for DFlash-2 feature fusion ([num_tap_layers, num_tokens, hidden_size]).
  std::vector<int> capture_layer_ids;
  std::vector<std::vector<float>> captured_layer_outputs;

  void init(const MuseGlimmerConfig& cfg, int ctx_len, HybridKvPolicy policy,
            std::span<const int> dflash_tap_layers = {});
  void reset();
  void truncate(int new_seq_len);
  [[nodiscard]] std::size_t state_bytes() const noexcept;
};

// Runs forward pass for `tokens` at logical positions [state.seq_len, state.seq_len + tokens.size()).
// Optionally replaces embeddings at positions where `input_embeds_override` is non-empty ([tokens.size() * hidden]).
// Returns FP32 logits for the LAST token [vocab_size] (or all tokens if `all_logits == true`).
std::vector<float> muse_glimmer_forward_cpu(const MuseGlimmerWeights& w, MuseGlimmerCpuState& state,
                                            std::span<const std::int32_t> tokens,
                                            const MuseGlimmerAdapterHooks* hooks = nullptr,
                                            std::span<const float> input_embeds_override = {},
                                            bool all_logits = false);

// ---- DFlash-2 Speculative Drafter + <15% Auto-Bypass Controller -----------------------------------------------

class DFlash2BypassController {
 public:
  explicit DFlash2BypassController(double threshold_pct = 15.0, std::size_t window_rounds = 16,
                                   std::size_t min_rounds_before_bypass = 4)
      : threshold_pct_(threshold_pct),
        window_rounds_(std::max<std::size_t>(1, window_rounds)),
        min_rounds_(std::max<std::size_t>(1, min_rounds_before_bypass)) {}

  void reset() {
    history_.clear();
    bypassed_ = false;
    bypass_reason_.clear();
    total_drafted_ = 0;
    total_accepted_ = 0;
  }

  // Record one speculative verification round (drafted in [1..block_size-1], accepted in [0..drafted]).
  void record_round(int drafted, int accepted);

  [[nodiscard]] bool should_bypass() const noexcept { return bypassed_; }
  [[nodiscard]] double threshold_pct() const noexcept { return threshold_pct_; }
  [[nodiscard]] std::optional<double> acceptance_pct() const noexcept;
  [[nodiscard]] std::optional<std::string> bypass_reason() const noexcept {
    return bypassed_ ? std::optional<std::string>(bypass_reason_) : std::nullopt;
  }
  [[nodiscard]] std::uint64_t total_drafted() const noexcept { return total_drafted_; }
  [[nodiscard]] std::uint64_t total_accepted() const noexcept { return total_accepted_; }

 private:
  double threshold_pct_ = 15.0;
  std::size_t window_rounds_ = 16;
  std::size_t min_rounds_ = 4;
  std::deque<std::pair<int, int>> history_;  // (drafted, accepted)
  bool bypassed_ = false;
  std::string bypass_reason_;
  std::uint64_t total_drafted_ = 0;
  std::uint64_t total_accepted_ = 0;
};

struct DFlash2CpuState {
  MuseGlimmerDFlash2Config config;
  int max_ctx = 0;
  int injected_len = 0;
  // Per-layer BF16/FP32 K/V cache storing injected target context representations [layer][slot * kv_dim].
  std::vector<std::vector<float>> k_cache;
  std::vector<std::vector<float>> v_cache;
  std::vector<int> slot_pos;  // [max_slots]

  void init(const MuseGlimmerDFlash2Config& cfg, int ctx_len);
  void reset();
  void truncate(int new_injected_len);
};

// Injects fused target hidden states `concat_features` ([n_tokens, fc_in_dim]) at positions [pos0, pos0 + n_tokens).
void dflash2_inject_features_cpu(const MuseGlimmerDFlash2Weights& dw, DFlash2CpuState& ds,
                                 std::span<const float> concat_features, int n_tokens, int pos0);

// Runs one DFlash-2 draft block for [anchor_token, mask_token x (block_size - 1)] starting at logical position
// `anchor_pos`, producing `block_size - 1` candidate draft tokens via the exact candidate_selector Viterbi lattice.
std::vector<std::int32_t> dflash2_draft_block_cpu(const MuseGlimmerDFlash2Weights& dw,
                                                  const MuseGlimmerWeights& target_w,
                                                  const DFlash2CpuState& ds, std::int32_t anchor_token,
                                                  int anchor_pos, int block_size = 0);

// ---- Vision mmproj (50L ViT-G/14 + 3-layer BF16 projector) & AV_LOCK Advisory Hook -----------------------------

struct VisionEncodeOutput {
  int num_visual_tokens = 0;
  int projection_dim = 0;
  std::vector<float> embeddings;  // [num_visual_tokens, projection_dim]
};

// Encodes RGB image [height, width, 3] (uint8) into projected LLM-space embeddings [n_out, projection_dim].
// height and width are resized/padded to multiples of patch_size * spatial_merge_size (28).
VisionEncodeOutput muse_glimmer_vision_encode_cpu(const MuseGlimmerVisionWeights& vw,
                                                  std::span<const std::uint8_t> rgb, int width, int height);

// Computes advisory AV_LOCK cosine alignment between mean-pooled visual embedding and a target concept vector.
float muse_glimmer_av_lock_cosine(const VisionEncodeOutput& vis, std::span<const float> concept_vec);

}  // namespace ingine::backends::muse_glimmer
