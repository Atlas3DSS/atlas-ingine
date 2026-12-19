// Muse-Glimmer-1.5-30B architecture config, 3:1 hybrid KV policy, DFlash-2 / ViT-G/14 mmproj configs,
// LoRA/Plato-Key adapter hooks, and locked atlas-muse-glimmer-telemetry/v1 schema serializer.
// Strictly CUDA-free host header (HIP/CPU/CUDA shared).
#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ingine {
class GgufFile;
}  // namespace ingine

namespace ingine::backends::muse_glimmer {

enum class HybridKvPolicy : std::uint8_t {
  DenseBf16 = 0,          // BF16 on all 52 layers (exact reference)
  GlobalQ4LocalBf16 = 1,  // QAT-native: fractional_q4 (gs=32) on 13 Global-NoPE layers, BF16 on 39 SWA-2048 layers
  LocalQ4GlobalBf16 = 2,  // Opposite-phase spectral hypothesis (MG-H2/H3): Q4_1 on 39 SWA layers, BF16 on 13 Global
  GlobalQ4LocalQ4 = 3,    // 4-bit on all 52 layers (fractional_q4 Global + Q4_1 Local)
};

const char* to_string(HybridKvPolicy p) noexcept;
const char* local_kv_quant_name(HybridKvPolicy p) noexcept;
const char* global_kv_quant_name(HybridKvPolicy p) noexcept;
HybridKvPolicy parse_hybrid_kv_policy(std::string_view s);

// Computes KV memory savings (%) relative to dense BF16 at context length `eval_ctx`.
double compute_hybrid_kv_saved_pct(HybridKvPolicy policy, int layers_total, int global_layers, int sliding_window,
                                   int eval_ctx) noexcept;

enum class WeightFormat : std::uint8_t {
  Unknown = 0,
  Gguf = 1,
  FractionalQ4 = 2,
  Nvfp4 = 3,
  Bf16 = 4,
  Ingpack1 = 5,
  Exl3 = 6,
};

const char* to_string(WeightFormat f) noexcept;

enum class QuantRegime : std::uint8_t {
  Unknown = 0,
  Qad = 1,
  Ptq = 2,
  Bf16 = 3,
};

const char* to_string(QuantRegime r) noexcept;

struct MuseGlimmerConfig {
  std::string architecture = "muse-glimmer";
  std::string model_name = "Muse-Glimmer-1.5-30B";
  int vocab_size = 202048;
  int hidden_size = 6656;
  int intermediate_size = 19968;
  int num_hidden_layers = 52;
  int num_attention_heads = 32;
  int num_key_value_heads = 2;
  int head_dim = 128;
  int max_position_embeddings = 1048576;
  int sliding_window = 2048;

  float rms_norm_eps = 1e-5f;
  float post_norm_eps = 1e-8f;
  float rope_theta = 500000.0f;
  float qk_scale_factor = 3.87f;
  float output_multiplier = 0.19611613513818404f;  // 1 / sqrt(26)
  float final_logit_softcapping = 20.0f;
  bool tie_word_embeddings = false;

  std::int32_t bos_token_id = 200000;
  std::int32_t eos_token_id = 200001;
  std::int32_t eot_token_id = 200008;
  std::int32_t eom_token_id = 200007;
  std::int32_t pad_token_id = 200018;
  std::int32_t image_token_id = 200092;
  std::int32_t video_token_id = 200091;

  // Per-layer schedule: false => local sliding_attention (RoPE), true => global full_attention (NoPE).
  std::vector<std::uint8_t> layer_is_global;
  std::vector<float> layer_rope_theta;
  int num_global_layers = 0;
  int num_local_layers = 0;

  // HF safetensors uses zero-centered (1 + w) RMSNorm on per-layer norms (NOT final output_norm); GGUF folds (w + 1).
  bool norm_add_one = false;
  // GGUF synthesizes attn_q_norm = 3.87 and attn_k_norm = 1.0; HF lacks explicit QK norm weights and multiplies Q by qk_scale_factor.
  bool has_explicit_qk_norm_weights = false;
  // GGUF backbone attn_q/attn_k rows are interleaved (LLAMA_ROPE_TYPE_NORM: pairs (2i, 2i+1));
  // HF safetensors / INGPACK1 q_proj/k_proj rows are half-split (rotate_half / NeoX: pairs (i, i + head_dim/2)).
  bool rope_interleaved = false;

  [[nodiscard]] bool is_global_layer(int il) const noexcept {
    return il >= 0 && static_cast<std::size_t>(il) < layer_is_global.size() && layer_is_global[il] != 0;
  }
  [[nodiscard]] float rope_base_for_layer(int il) const noexcept {
    if (il < 0 || static_cast<std::size_t>(il) >= layer_rope_theta.size()) return 0.0f;
    return layer_rope_theta[il];
  }
  [[nodiscard]] int q_dim() const noexcept { return num_attention_heads * head_dim; }
  [[nodiscard]] int kv_dim() const noexcept { return num_key_value_heads * head_dim; }
  [[nodiscard]] std::string canonical_fingerprint() const;

  static MuseGlimmerConfig canonical_30b();
  void finalize_and_validate();
};

struct MuseGlimmerDFlash2Config {
  int num_hidden_layers = 5;
  int hidden_size = 6656;
  int intermediate_size = 19968;
  int num_attention_heads = 32;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int vocab_size = 202048;
  int sliding_window = 2048;
  float rms_norm_eps = 1e-5f;
  float rope_theta = 500000.0f;
  bool is_causal = false;
  bool norm_add_one = false;

  int block_size = 16;
  std::int32_t mask_token_id = 201818;
  // Normalized 0-based target layer OUTPUT indices (default {1, 13, 25, 37, 49}, matching GGUF t_layer_inp {2, 14, 26, 38, 50}).
  std::vector<int> target_layer_output_ids = {1, 13, 25, 37, 49};
  int conv_kernel_size = 2;
  int conv_group_size = 16;
  int selector_rank = 256;
  int selector_top_k = 16;

  // Output logit transform for DFlash-2 selector (0 / 1.0 = disabled unless explicitly set in drafter metadata, matching dflash.cpp).
  float logit_scale = 1.0f;
  float final_logit_softcapping = 0.0f;

  [[nodiscard]] int conv_groups() const noexcept { return conv_group_size > 0 ? hidden_size / conv_group_size : 0; }
  [[nodiscard]] int conv_proj_dim() const noexcept { return 2 * conv_kernel_size * conv_groups(); }
  [[nodiscard]] int fc_in_dim() const noexcept { return static_cast<int>(target_layer_output_ids.size()) * hidden_size; }
  void finalize_and_validate();
};

struct MuseGlimmerVisionConfig {
  int num_hidden_layers = 50;
  int hidden_size = 1536;
  int intermediate_size = 8960;
  int num_attention_heads = 16;
  int head_dim = 96;
  int patch_size = 14;
  int temporal_patch_size = 2;
  int spatial_merge_size = 2;
  int sparse_factor = 4;
  int image_size = 896;
  int pos_emb_grid = 32;  // sqrt(1024)
  bool rope_interleaved = false;  // true for GGUF mmproj (pairs (2i, 2i+1)), false for HF shard 4 (pairs (i, i+half))
  int projector_hidden_size = 4096;
  int projection_dim = 6656;
  float layer_norm_eps = 1e-5f;
  float rope_theta = 10000.0f;
  std::array<float, 3> image_mean{0.5f, 0.5f, 0.5f};
  std::array<float, 3> image_std{0.5f, 0.5f, 0.5f};

  [[nodiscard]] bool is_global_layer(int il) const noexcept {
    return (il == num_hidden_layers - 1) || ((il + 1) % sparse_factor == 0);
  }
  [[nodiscard]] int merged_dim() const noexcept { return hidden_size * spatial_merge_size * spatial_merge_size; }
  void finalize_and_validate();
};

// Residual tap payload for Plato's Key / DFlash-2 feature fusion / QSA sidecar integration.
struct MuseGlimmerResidualTap {
  int layer = 0;  // 0-based layer output index in [0, num_hidden_layers)
  int num_tokens = 0;
  int hidden_size = 0;
  std::span<const float> hidden_states;  // [num_tokens, hidden_size]
};

using MuseGlimmerResidualTapCallback = std::function<void(const MuseGlimmerResidualTap&)>;

// Single low-rank LoRA delta W' = W + (alpha / rank) * B @ A (A: [rank, in_dim], B: [out_dim, rank]).
struct LoraMatrixDelta {
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 1.0f;  // alpha / rank
  std::vector<float> a;
  std::vector<float> b;
};

struct MuseGlimmerLayerLora {
  std::optional<LoraMatrixDelta> q_proj;
  std::optional<LoraMatrixDelta> k_proj;
  std::optional<LoraMatrixDelta> v_proj;
  std::optional<LoraMatrixDelta> gate_proj;
  std::optional<LoraMatrixDelta> o_proj;
  std::optional<LoraMatrixDelta> ffn_gate;
  std::optional<LoraMatrixDelta> ffn_up;
  std::optional<LoraMatrixDelta> ffn_down;
};

struct MuseGlimmerAdapterHooks {
  std::string adapter_id;
  std::vector<MuseGlimmerLayerLora> layer_loras;  // empty or size == num_hidden_layers
  std::vector<int> plato_tap_layers = {1, 13, 25, 37, 49, 51};
  MuseGlimmerResidualTapCallback on_residual_tap;
  std::vector<std::string> microkernel_routed;  // subset of {"ipa_lexicon", "verified_ledger", "av_lock"}
};

// Locked telemetry payload matching schemas/muse-glimmer-telemetry.schema.json (atlas-muse-glimmer-telemetry/v1).
struct MuseGlimmerTelemetry {
  HybridKvPolicy kv_policy = HybridKvPolicy::GlobalQ4LocalBf16;
  double kv_mem_saved_pct = 0.0;
  int layers_total = 52;
  int global_layers = 13;
  int sliding_window = 2048;

  // Drafter telemetry
  bool drafter_enabled = false;
  bool drafter_active = false;
  int drafter_block_size = 16;
  std::optional<double> drafter_acceptance_pct;
  double drafter_auto_bypass_threshold_pct = 15.0;
  std::optional<std::string> drafter_bypass_reason;
  std::optional<double> drafter_tok_per_s;

  // Vision mmproj telemetry
  bool vision_loaded = false;
  std::optional<double> vision_vram_mib;
  std::optional<double> vision_mm2_erank;
  std::optional<double> vision_image_prefill_tok_s;

  // Preflight quantization telemetry
  WeightFormat format = WeightFormat::Gguf;
  std::optional<int> gguf_version;
  std::map<std::string, int> quant_mix;
  QuantRegime regime = QuantRegime::Unknown;
  std::optional<double> median_eff_kurtosis;
  std::optional<double> p999_over_med;
  double vram_est_mib = 0.0;
  std::vector<std::string> warnings;

  // Reasoning guard telemetry
  std::optional<int> reasoning_budget_tokens = 2048;
  int tokens_burned = 0;
  bool empty_content_triggered = false;
  std::vector<std::string> microkernel_routed;

  [[nodiscard]] nlohmann::json to_json() const;
};

MuseGlimmerConfig load_muse_glimmer_config_from_hf(const std::filesystem::path& model_dir);
MuseGlimmerConfig load_muse_glimmer_config_from_gguf(const ingine::GgufFile& gguf);
MuseGlimmerDFlash2Config load_dflash2_config_from_hf(const std::filesystem::path& drafter_dir);
MuseGlimmerDFlash2Config load_dflash2_config_from_gguf(const ingine::GgufFile& gguf);
MuseGlimmerVisionConfig load_vision_config_from_hf(const std::filesystem::path& model_dir);
MuseGlimmerVisionConfig load_vision_config_from_gguf(const ingine::GgufFile& gguf);

}  // namespace ingine::backends::muse_glimmer
