#pragma once

#include "core/ops.h"

#include <cstdint>
#include <span>

namespace ingine::ops::detail {

// Shared host-pointer kernels (100% CUDA-free, with AArch64 NEON acceleration when available).
// Used directly by ops_cpu.cpp (native host execution) and via minimal active-expert HAL copies
// by ops_fallback.cpp (portable device fallback).

void fwht_128_f32(float* x) noexcept;

void exl3_dequant_host(const Exl3DequantDesc& desc,
                       const std::uint8_t* codes,
                       const std::uint16_t* rin,
                       const std::uint16_t* rout,
                       const std::int32_t* local_experts,
                       int local_num_experts,
                       void* out);

void exl3_moe_up_host(const Exl3MoeUpDesc& desc,
                      const void* x,
                      const std::int32_t* local_expert_idx,
                      const std::uint8_t* codes,
                      const std::uint16_t* rin,
                      const std::uint16_t* rout,
                      int local_num_experts,
                      void* out);

void exl3_moe_up_direct_host(const Exl3MoeUpDesc& desc,
                             const void* x,
                             std::span<const Exl3ExpertSlice> slot_experts,
                             void* out);

void exl3_moe_down_host(const Exl3MoeDownDesc& desc,
                        const void* act,
                        const std::int32_t* local_expert_idx,
                        const float* router_weights,
                        const std::uint8_t* codes,
                        const std::uint16_t* rin,
                        const std::uint16_t* rout,
                        int local_num_experts,
                        const float* conv_w,
                        float* conv_state,
                        float* out,
                        float* hist_out);

void exl3_moe_down_direct_host(const Exl3MoeDownDesc& desc,
                               const void* act,
                               const float* router_weights,
                               std::span<const Exl3ExpertSlice> slot_experts,
                               const float* conv_w,
                               float* conv_state,
                               float* out,
                               float* hist_out);

void fp8_row_gemv_host(const Fp8RowGemvDesc& desc,
                       const void* x,
                       const std::uint8_t* weights,
                       const float* row_scales,
                       void* y);

void q4_row_gemv_host(const Q4RowGemvDesc& desc,
                      const void* x,
                      const std::uint8_t* nibbles,
                      const std::uint16_t* block_scales,
                      void* y);

}  // namespace ingine::ops::detail
