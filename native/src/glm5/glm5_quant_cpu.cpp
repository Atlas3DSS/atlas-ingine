#include "glm5/glm5_quant_cpu.h"
#include "glm5/glm5_quant_tables.h"

#include <stdexcept>
#include <string>

namespace ingine::glm5 {

bool glm5_quant_type_supported(std::uint32_t ggml_type_id) noexcept {
  return glm5_ggml_type_supported(ggml_type_id);
}

std::size_t glm5_quant_block_elems(std::uint32_t ggml_type_id) noexcept {
  return static_cast<std::size_t>(glm5_ggml_block_elems(ggml_type_id));
}

std::size_t glm5_quant_block_bytes(std::uint32_t ggml_type_id) noexcept {
  return static_cast<std::size_t>(glm5_ggml_block_bytes(ggml_type_id));
}

void glm5_dequantize_block_f32(std::uint32_t ggml_type_id, const void* src_block, float* dst_elems) {
  if (!glm5_ggml_type_supported(ggml_type_id)) {
    throw std::invalid_argument("glm5_dequantize_block_f32: unsupported GGML type id " +
                                std::to_string(ggml_type_id));
  }
  if (src_block == nullptr || dst_elems == nullptr) {
    throw std::invalid_argument("glm5_dequantize_block_f32: null pointer argument");
  }
  quant_detail::decode_block_f32(ggml_type_id, static_cast<const std::uint8_t*>(src_block), dst_elems);
}

void glm5_dequantize_row_f32(std::uint32_t ggml_type_id, const void* src, std::uint64_t n_elems, float* dst) {
  if (!glm5_ggml_type_supported(ggml_type_id)) {
    throw std::invalid_argument("glm5_dequantize_row_f32: unsupported GGML type id " +
                                std::to_string(ggml_type_id));
  }
  if (n_elems == 0) return;
  if (src == nullptr || dst == nullptr) {
    throw std::invalid_argument("glm5_dequantize_row_f32: null pointer argument");
  }
  const std::uint64_t blk_elems = glm5_ggml_block_elems(ggml_type_id);
  const std::uint64_t blk_bytes = glm5_ggml_block_bytes(ggml_type_id);
  if (blk_elems == 0 || (n_elems % blk_elems) != 0) {
    throw std::invalid_argument("glm5_dequantize_row_f32: element count not aligned to block size");
  }
  const std::uint64_t n_blocks = n_elems / blk_elems;
  const auto* src_bytes = static_cast<const std::uint8_t*>(src);
  for (std::uint64_t b = 0; b < n_blocks; ++b) {
    quant_detail::decode_block_f32(ggml_type_id, src_bytes + b * blk_bytes, dst + b * blk_elems);
  }
}

float glm5_fp16_to_f32(std::uint16_t bits) noexcept {
  return quant_detail::fp16_to_f32(bits);
}

std::uint16_t glm5_f32_to_fp16(float value) noexcept {
  return quant_detail::f32_to_fp16(value);
}

float glm5_bf16_to_f32(std::uint16_t bits) noexcept {
  return quant_detail::bf16_to_f32(bits);
}

std::uint16_t glm5_f32_to_bf16(float value) noexcept {
  return quant_detail::f32_to_bf16(value);
}

float glm5_fp8_e4m3_to_f32(std::uint8_t bits) noexcept {
  return quant_detail::fp8_e4m3_to_f32(bits);
}

std::uint8_t glm5_f32_to_fp8_e4m3(float value) noexcept {
  return quant_detail::f32_to_fp8_e4m3(value);
}

}  // namespace ingine::glm5
