// Internal portable scalar/SIMD math kernels mirroring native/KERNELS.md exactly.
#pragma once

#include "portable/portable_model.h"

#include <cstdint>
#include <span>

namespace ingine::portable::detail {

inline float act_round(float x) noexcept {
  return act::host_bits_to_float(act::host_float_to_bits(x));
}

inline std::uint16_t float_to_act(float x) noexcept {
  return act::host_float_to_bits(x);
}

inline float act_to_float(std::uint16_t b) noexcept {
  return act::host_bits_to_float(b);
}

// Bit-exact OFP8 E4M3FN encoding of a finite value: round to nearest even, saturate to +-448.
std::uint8_t float_to_fp8_e4m3fn_sat(float x) noexcept;

// Exact Q4_0 per-head KV packer / unpacker matching src/kernels/attn/attn.cu (576 B/row across 8 KV heads).
void quantize_q4_0_kv_row(const float* in_1024, std::uint8_t* out_576, float* out_dequant_1024 = nullptr) noexcept;
void dequantize_q4_0_kv_row(const std::uint8_t* in_576, float* out_1024) noexcept;

void portable_mix(std::span<const float* const> blocks,
                  const float* base,
                  const float* write,
                  float* partial_out,
                  const float* queries,
                  int Q,
                  const float* norm_w,
                  int M,
                  std::uint16_t* out_act,
                  float* out_f32) noexcept;

using ParallelForFn = void (*)(void* ctx, int count, void (*body)(void* body_ctx, int idx), void* body_ctx);

void portable_message_gates(const float* h,
                            bool h_shared,
                            const float* msg,
                            int G,
                            int M,
                            const std::uint16_t* w_down,
                            const std::uint16_t* w_forget16,
                            const std::uint16_t* w_gain16,
                            const float* norm_w,
                            std::uint16_t* out_act,
                            ParallelForFn pfor = nullptr,
                            void* pfor_ctx = nullptr) noexcept;

void portable_router(const std::uint16_t* xm_act,
                     int M,
                     int num_experts,
                     const std::uint16_t* w_bf16,
                     const float* bias,
                     std::int32_t* out_idx,
                     float* out_wts,
                     ParallelForFn pfor = nullptr,
                     void* pfor_ctx = nullptr) noexcept;

void portable_attn_step(const PortableLayerWeights& layer,
                        int visit_idx,
                        PortableState& st,
                        const float* proj_f32,
                        int R,
                        int M,
                        int pos0,
                        std::uint16_t* out_act,
                        int num_threads,
                        ParallelForFn pfor = nullptr,
                        void* pfor_ctx = nullptr,
                        float* thermal_heat = nullptr,
                        int thermal_max_pages = 0,
                        int thermal_qpos_min = 0,
                        int thermal_qpos_max = -1);

void portable_static_conv(const float* in_act_f32,
                          int cols,
                          int M,
                          const float* conv_w,
                          float* conv_state,
                          float* out_f32) noexcept;

void portable_logit_softcap(const float* raw_act_rounded, int rows, int V, float* out_logits,
                            ParallelForFn pfor = nullptr, void* pfor_ctx = nullptr) noexcept;

std::int32_t portable_sample(const float* logits,
                             int vocab_size,
                             const PortableSampling& params,
                             std::uint64_t& rng_counter) noexcept;

}  // namespace ingine::portable::detail
