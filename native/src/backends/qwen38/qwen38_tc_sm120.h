// Stage 4B (#899): Native Blackwell (sm_120a) Tensor Core projection wrapper for Qwen3.8-27B-NVFP4 + DFlash2.
//
// Precision & cross-M invariance contract (astartes-maxima GO for Stage 4B base path):
//   - Target calibrated FP8: exact E4M3FN activations x E4M3FN weights via mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
//     with FP32 accumulation and scalar gain = input_scale * weight_scale.
//   - Target NVFP4 (W4A16): power-of-2 row-scaled FP16 activations x exact-FP16-dequantized E2M1*E4M3 weights via
//     mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 with FP32 accumulation and gain = weight_scale_2.
//   - DFlash2 FP8 (W8A16): power-of-2 row-scaled FP16 activations x exact-FP16-dequantized E4M3FN weights via
//     mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 with FP32 accumulation and per-output column_gains = w_scales.
//   - Unified cross-M invariant: every shape uses ONE fixed (ng, split, bk) across ALL M=1..256 (M_TILES=1 for M<=16,
//     M_TILES=4 for M>16 with identical per-row K-loop, MMA order, and fixed-order __fadd_rn split reduction), guaranteeing
//     exact 0-ULP (bit-for-bit memcmp == 0) row parity across M=1..8, 16, 17, 24, 25, 32, 33, 64, 65, and 256.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ingine::backends::qwen38 {

enum class Qwen38Sm120TcKind : std::uint8_t {
  TargetCalFp8E4m3 = 0,     // m16n8k32 e4m3 x e4m3 -> f32
  TargetNvfp4W4a16 = 1,     // m16n8k16 f16 x dequant(e2m1*e4m3) -> f32
  DFlash2Fp8W8a16Col = 2,   // m16n8k16 f16 x dequant(e4m3) -> f32 with column_gains
};

struct Qwen38Sm120TcPlan {
  Qwen38Sm120TcKind kind = Qwen38Sm120TcKind::TargetCalFp8E4m3;
  int ng = 2;      // N8 tiles per warp (1 or 2 -> 32 or 64 cols/CTA for W=4 warps)
  int warps = 4;   // Warps per CTA (always 4)
  int bk = 64;     // K elements per CTA stage (64 for FP8, 128 for NVFP4)
  int split = 1;   // Unified split-K across ALL M=1..256
};

// Returns true iff `device_id` is Blackwell sm_120 (cc 12.0) AND this binary contains compiled sm_120a TC code.
bool qwen38_tc_sm120_device_supported(int device_id);

// Resolves the unified cross-M (ng, warps, bk, split) plan for (is_fp4, has_column_gains, n, k).
// Returns false fail-closed if the shape cannot be served by a verified 0-ULP cross-M plan.
bool qwen38_tc_sm120_resolve_plan(bool is_fp4, bool has_column_gains, int n, int k, Qwen38Sm120TcPlan* out);

// Returns exact FP32 partial elements required for up to `max_m` rows (0 when split == 1).
std::size_t qwen38_tc_sm120_required_partial_floats(int max_m, int n, const Qwen38Sm120TcPlan& plan) noexcept;

// Repacks row-major weights (and scales for NVFP4) into the sm_120a warp-striped MMA layout.
// Output byte sizes equal raw input byte sizes identically for all supported shapes (0 extra resident weight VRAM).
void qwen38_tc_sm120_repack_weights(const std::uint8_t* src_w, const std::uint8_t* src_s, std::uint8_t* dst_w,
                                    std::uint8_t* dst_s, int n, int k, Qwen38Sm120TcKind kind, cudaStream_t stream);

// Portable inverse dequantization from sm_120a-repacked layouts to row-major BF16 [n, k] for cuBLASLt TC prefill.
// Layout contract (0-ULP bit-identical to qwen38_cuda_dequant_{fp8,nvfp4}_to_bf16):
//   - qwen38_tc_sm120_dequant_fp8_to_bf16: exclusively inverts TargetCalFp8E4m3 (m16n8k32; NOT DFlash2Fp8W8a16Col).
//   - qwen38_tc_sm120_dequant_nvfp4_to_bf16: exclusively inverts TargetNvfp4W4a16 (m16n8k16).
void qwen38_tc_sm120_dequant_fp8_to_bf16(const std::uint8_t* w_repacked, int n, int k, __nv_bfloat16* out_bf16,
                                         cudaStream_t stream);
// Unpacks sm_120a-repacked TargetCalFp8E4m3 weights back to row-major E4M3FN bytes [n, k] (0-ULP bit-exact)
// for native cuBLASLt FP8 E4M3 Tensor Core prefill on SM >= 89.
void qwen38_tc_sm120_unpack_fp8_to_rowmajor(const std::uint8_t* w_repacked, int n, int k, std::uint8_t* out_u8,
                                            cudaStream_t stream);
void qwen38_tc_sm120_dequant_nvfp4_to_bf16(const std::uint8_t* w_repacked, const std::uint8_t* s_repacked, int n, int k,
                                           __nv_bfloat16* out_bf16, cudaStream_t stream);

// Produces row-independent E4M3FN byte activations `x_e4m3 [m, k]` for TargetCalFp8E4m3 (`inv_f32[r] = 1.0f`).
void qwen38_tc_sm120_produce_e4m3(const float* x_f32, std::uint8_t* x_e4m3, float* inv_f32, int m, int k,
                                  float fp8_input_scale, cudaStream_t stream);

// Produces row-independent power-of-2 scaled FP16 activations `x_f16 [m, k]` and `inv_f32 [m]` for W4A16 / W8A16.
void qwen38_tc_sm120_produce_f16(const float* x_f32, __half* x_f16, float* inv_f32, int m, int k,
                                 cudaStream_t stream);

// Executes `y_f32 [m, n] = x @ W^T` using native sm_120a Tensor Cores with unified cross-M split-K.
// - For TargetCalFp8E4m3: pass `x_e4m3` (non-null), `x_f16 = nullptr`, `s_repacked = nullptr`, `column_gains = nullptr`.
// - For TargetNvfp4W4a16: pass `x_f16` (non-null), `x_e4m3 = nullptr`, `s_repacked` (non-null), `column_gains = nullptr`.
// - For DFlash2Fp8W8a16Col: pass `x_f16` (non-null), `x_e4m3 = nullptr`, `s_repacked = nullptr`, `column_gains` (non-null).
void qwen38_tc_sm120_project(const std::uint8_t* x_e4m3, const __half* x_f16, const float* inv_f32,
                             const std::uint8_t* w_repacked, const std::uint8_t* s_repacked, float gain,
                             const float* column_gains, float* y_f32, float* partial_f32, std::size_t partial_floats,
                             int m, int n, int k, const Qwen38Sm120TcPlan& plan, cudaStream_t stream);

}  // namespace ingine::backends::qwen38
