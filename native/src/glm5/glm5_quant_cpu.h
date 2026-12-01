// CPU dequantization and block geometry for all 24 GGML formats used by GLM-5.3-Flash.
// Intentionally CUDA-free.
#pragma once

#include <cstddef>
#include <cstdint>

namespace ingine::glm5 {

bool glm5_quant_type_supported(std::uint32_t ggml_type_id) noexcept;
std::size_t glm5_quant_block_elems(std::uint32_t ggml_type_id) noexcept;
std::size_t glm5_quant_block_bytes(std::uint32_t ggml_type_id) noexcept;

// Dequantizes one GGML block into `glm5_quant_block_elems(ggml_type_id)` float outputs.
void glm5_dequantize_block_f32(std::uint32_t ggml_type_id, const void* src_block, float* dst_elems);

// Dequantizes `n_elems` contiguous GGML-quantized values (must be divisible by block_elems) into FP32.
void glm5_dequantize_row_f32(std::uint32_t ggml_type_id, const void* src, std::uint64_t n_elems, float* dst);

// Scalar format conversion helpers (IEEE FP16, BF16, OCP FP8 E4M3, E8M0/2).
float glm5_fp16_to_f32(std::uint16_t bits) noexcept;
std::uint16_t glm5_f32_to_fp16(float value) noexcept;
float glm5_bf16_to_f32(std::uint16_t bits) noexcept;
std::uint16_t glm5_f32_to_bf16(float value) noexcept;
float glm5_fp8_e4m3_to_f32(std::uint8_t bits) noexcept;
std::uint8_t glm5_f32_to_fp8_e4m3(float value) noexcept;

}  // namespace ingine::glm5
