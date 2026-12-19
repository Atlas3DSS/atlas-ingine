// Multi-format weight loader and preflight kurtosis inspector for Muse-Glimmer-1.5-30B,
// its DFlash-2 drafter, and its ViT-G/14 mmproj vision adapter.
// Supports GGUF (Q4_K / Q4_1 / Q6_K / Q8_0 / BF16 / F32), HF exact QAD fractional_q4 (gs=256),
// HF ModelOpt NVFP4 (gs=16), HF BF16, and native INGPACK1 without lossy re-quantization.
// Strictly CUDA-free host header.
#pragma once

#include "backends/muse_glimmer/muse_glimmer_config.h"
#include "core/gguf.h"
#include "core/safetensors.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ingine::backends::muse_glimmer {

// Storage representation of one 2D matrix [rows, cols] (row-major, cols is innermost dim).
enum class MatrixEncoding : std::uint8_t {
  None = 0,
  F32 = 1,
  BF16 = 2,
  F16 = 3,
  GgufRaw = 4,       // Raw GGML blocks (Q4_K / Q4_1 / Q6_K / Q8_0 / Q4_0 / BF16 / F32)
  FractionalQ4 = 5,  // QAD exact gs=256: packed[rows, cols/2] u8, scale[rows, cols/256] f16, offset[rows, cols/256] f16
  Int4Affine32 = 6,  // Vision PTQ gs=32: packed[rows, cols/2] u8, scale[rows, cols/32] f16, min[rows, cols/32] f16
  Int8Sym32 = 7,     // Vision PTQ gs=32: weight[rows, cols] i8, scale[rows, cols/32] f16
  Nvfp4 = 8,         // ModelOpt gs=16: packed[rows, cols/2] u8 (E2M1), scale[rows, cols/16] f8_e4m3, scale2 f32
};

struct QuantMatrixView {
  MatrixEncoding encoding = MatrixEncoding::None;
  int rows = 0;
  int cols = 0;
  int group_size = 0;
  ingine::GgmlType ggml_type = ingine::GgmlType::F32;

  // Owned or borrowed storage (GGUF borrows mmap'd bytes; safetensors reads on demand or holds owned bytes).
  const std::byte* raw_ptr = nullptr;
  std::uint64_t raw_bytes = 0;

  // For safetensors-backed views (fractional_q4 / nvfp4 / bf16 / vision affine/sym), file refs enable streaming upload.
  ingine::SafetensorsRef st_primary;
  ingine::SafetensorsRef st_scale;
  ingine::SafetensorsRef st_offset;  // weight_offset (fractional_q4), weight_min (int4_affine), or weight_scale_2 (nvfp4)

  // Optional host-owned payload (used by synthetic unit tests or preloaded small tensors).
  std::vector<std::byte> owned_primary;
  std::vector<std::byte> owned_scale;
  std::vector<std::byte> owned_offset;

  [[nodiscard]] bool valid() const noexcept { return encoding != MatrixEncoding::None && rows > 0 && cols > 0; }
};

// Exact FP32 dequantization of any QuantMatrixView (row range [row_begin, row_begin + row_count)).
void dequant_matrix_rows_f32(const QuantMatrixView& m, int row_begin, int row_count, float* out_f32);
// Exact FP32 dequantization of full matrix [rows, cols].
std::vector<float> dequant_matrix_f32(const QuantMatrixView& m);

// Helper conversions matching IEEE FP16 / BF16 / FP4 E2M1 / FP8 E4M3FN exactly.
float f16_bits_to_f32(std::uint16_t h) noexcept;
std::uint16_t f32_to_f16_bits(float v) noexcept;
float bf16_bits_to_f32(std::uint16_t h) noexcept;
std::uint16_t f32_to_bf16_bits(float v) noexcept;
float fp8_e4m3fn_to_f32(std::uint8_t b) noexcept;

struct MuseGlimmerLayerWeights {
  std::vector<float> attn_norm;        // [hidden_size] (with +1 already applied if HF)
  std::vector<float> attn_post_norm;   // [hidden_size]
  std::vector<float> attn_q_norm;      // [head_dim] (3.87 broadcast if HF, or loaded from GGUF)
  std::vector<float> attn_k_norm;      // [head_dim] (1.0 broadcast if HF, or loaded from GGUF)
  std::vector<float> ffn_norm;         // [hidden_size]
  std::vector<float> ffn_post_norm;    // [hidden_size]

  QuantMatrixView wq;        // [q_dim, hidden_size]
  QuantMatrixView wk;        // [kv_dim, hidden_size]
  QuantMatrixView wv;        // [kv_dim, hidden_size]
  QuantMatrixView wgate;     // [q_dim, hidden_size]  (attention output gate)
  QuantMatrixView wo;        // [hidden_size, q_dim]
  QuantMatrixView ffn_gate;  // [intermediate_size, hidden_size]
  QuantMatrixView ffn_up;    // [intermediate_size, hidden_size]
  QuantMatrixView ffn_down;  // [hidden_size, intermediate_size]
};

struct PreflightQuantSummary {
  WeightFormat format = WeightFormat::Gguf;
  std::optional<int> gguf_version;
  std::map<std::string, int> quant_mix;
  QuantRegime regime = QuantRegime::Unknown;
  std::optional<double> median_eff_kurtosis;
  std::optional<double> p999_over_med;
  double weight_mib = 0.0;
  std::vector<std::string> warnings;
};

struct MuseGlimmerWeights {
  MuseGlimmerConfig config;
  PreflightQuantSummary preflight;

  // Backing file handles kept alive for borrowed mmap/pread refs.
  std::unique_ptr<ingine::GgufFile> gguf;
  std::unique_ptr<ingine::SafetensorsModel> safetensors;

  QuantMatrixView token_embd;      // [vocab_size, hidden_size]
  QuantMatrixView lm_head;         // [vocab_size, hidden_size]
  std::vector<float> output_norm;  // [hidden_size]
  std::vector<MuseGlimmerLayerWeights> layers;

  static MuseGlimmerWeights load(const std::filesystem::path& model_path, bool run_kurtosis_preflight = true);
};

struct DFlash2LayerWeights {
  std::vector<float> attn_norm;         // [hidden_size]
  std::vector<float> attn_q_norm;       // [head_dim]
  std::vector<float> attn_k_norm;       // [head_dim]
  std::vector<float> ffn_norm;          // [hidden_size]
  std::vector<float> attn_conv_base;    // [2, conv_kernel_size, hidden_size] (side 0=in, side 1=out)
  std::vector<float> ffn_conv_base;     // [2, conv_kernel_size, hidden_size]

  QuantMatrixView attn_conv_proj;       // [2 * conv_kernel_size * conv_groups, hidden_size]
  QuantMatrixView ffn_conv_proj;        // [2 * conv_kernel_size * conv_groups, hidden_size]
  QuantMatrixView wq;                   // [q_dim, hidden_size]
  QuantMatrixView wk;                   // [kv_dim, hidden_size]
  QuantMatrixView wv;                   // [kv_dim, hidden_size]
  QuantMatrixView wo;                   // [hidden_size, q_dim]
  QuantMatrixView ffn_gate;             // [intermediate_size, hidden_size]
  QuantMatrixView ffn_up;               // [intermediate_size, hidden_size]
  QuantMatrixView ffn_down;             // [hidden_size, intermediate_size]
};

struct MuseGlimmerDFlash2Weights {
  MuseGlimmerDFlash2Config config;
  std::unique_ptr<ingine::GgufFile> gguf;
  std::unique_ptr<ingine::SafetensorsModel> safetensors;
  double weight_mib = 0.0;

  QuantMatrixView fc;                    // [hidden_size, fc_in_dim]
  std::vector<float> hidden_norm;        // [hidden_size] (enc.output_norm)
  std::vector<float> output_norm;        // [hidden_size]
  QuantMatrixView selector_hidden;       // [selector_rank, hidden_size]
  QuantMatrixView selector_predecessor;  // [vocab_size, selector_rank]
  QuantMatrixView selector_successor;    // [vocab_size, selector_rank]
  std::vector<DFlash2LayerWeights> layers;

  static MuseGlimmerDFlash2Weights load(const std::filesystem::path& drafter_path, const MuseGlimmerConfig& target_cfg);
};

struct VisionLayerWeights {
  std::vector<float> ln1_w, ln1_b;  // [hidden_size]
  std::vector<float> ln2_w, ln2_b;  // [hidden_size]
  QuantMatrixView wq, wk, wv, wo;   // [hidden_size, hidden_size]
  std::vector<float> bq, bk, bv, bo;
  QuantMatrixView fc1, fc2;         // [inter, hidden], [hidden, inter]
  std::vector<float> bfc1, bfc2;
};

struct MuseGlimmerVisionWeights {
  MuseGlimmerVisionConfig config;
  std::unique_ptr<ingine::GgufFile> gguf;
  std::unique_ptr<ingine::SafetensorsModel> safetensors;
  double weight_mib = 0.0;
  std::optional<double> mm2_erank;

  // Temporal patch conv weights: [hidden_size, 3, patch_size, patch_size] for t=0 and t=1.
  std::vector<float> patch_embd_0;
  std::vector<float> patch_embd_1;
  std::vector<float> patch_embd_bias;  // optional [hidden_size]
  std::vector<float> pre_ln_w, pre_ln_b;
  std::vector<float> post_ln_w, post_ln_b;
  std::vector<float> pos_embd;  // [pos_emb_grid * pos_emb_grid, hidden_size]
  std::vector<VisionLayerWeights> layers;

  // 3-layer BF16/F32 projector: mm.0 [4096, 6144], mm.1 [4096, 4096], mm.2 [6656, 4096]
  QuantMatrixView mm0, mm1, mm2;

  static MuseGlimmerVisionWeights load(const std::filesystem::path& mmproj_or_dir);
};

}  // namespace ingine::backends::muse_glimmer
