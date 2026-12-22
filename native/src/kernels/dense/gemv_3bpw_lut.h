// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a0+a3 (A0.1 / P6 v2 / G8v2): Production tail-guarded 3.000 bpw (6-bit / 2D pair)
// half2-SHMEM LUT GEMV (M <= 8) and burst FP16 Layer Drop-Tank dequantizer (M > 8).
//
// Hardening vs prototype chemistry_3bpw_lut_gemm_hbm_v2.cu:
//   1. Exact tail-bounds guards for ANY K divisible by 64 (not restricted to K % 256 == 0).
//   2. Runtime 64-entry half2 codebook binding (weyl_a2_hex_64, 8gon_64, kmeans_64 from .w2.xz).
//   3. Zero global mutable state; explicit cudaStream_t propagation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ingine::kernels::dense {

// Packs row-major [N, K/2] 6-bit indices (each in [0..63]) into tightly packed 3-byte triplets
// (6 uint32 words per 64-weight group). Requires K % 64 == 0.
void pack_6bit_weights_3bpw_host(const uint8_t* idx6, std::vector<uint8_t>& packed_out, int N, int K);

// Builds deterministic 8-gon 64-point 2D codebook (matching P6 v2) into 64 half2 entries.
void build_8gon_codebook_half2(half2 cb_out[64]);

// Converts any 64-point float[64][2] 2D codebook (e.g. weyl_a2_hex_64) into 64 half2 entries.
void convert_codebook_f32_to_half2(const float cb_f32[128], half2 cb_out[64]);

// Fused 3.000 bpw half2-SHMEM LUT GEMV for decode & speculative bursts (1 <= M <= 8).
// Stage a3 (G8v2 SM89): beats cuBLAS FP16 across ALL M=1..8 -> dispatch M<=8 here, Drop-Tank for M>=9.
// Tail-safe for ANY K > 0 with K % 64 == 0.
cudaError_t launch_gemv_3bpw_half2_shmem(
    const half* d_X,          // [M, K] row-major FP16
    const uint32_t* d_Wpack,  // [N * (K/64) * 6] packed 6-bit words
    const half* d_Wscale,     // [N * (K/64)] FP16 group-64 scales
    const half2* d_cb_h2,     // [64] runtime half2 codebook
    half* d_Y,                // [M, N] row-major FP16
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr);

// Stage a3 (A3.2 / G2 PTQ-ONLY): Fast orthonormal block-64 Walsh-Hadamard Transform on GPU.
// Zero shared memory (warp-shuffle 6-stage butterfly), involutive WHT64(WHT64(x)) == x.
// When !enabled (Toggle-OFF or QAT/STE where G3 proved 0 gain), copies d_in -> d_out bit-exact.
// Requires K > 0 and K % 64 == 0.
cudaError_t launch_wht64_fp16(
    const half* d_in,   // [M, K]
    half* d_out,        // [M, K]
    int M,
    int K,
    bool enabled,
    cudaStream_t stream = nullptr);

// Burst half2-SHMEM dequantizer from 3.000 bpw into a single reusable FP16 Layer Drop-Tank buffer.
// Tail-safe for ANY K > 0 with K % 64 == 0 and any N > 0.
cudaError_t launch_dequant_3bpw_half2_to_fp16(
    const uint32_t* d_Wpack,  // [N * (K/64) * 6]
    const half* d_Wscale,     // [N * (K/64)]
    const half2* d_cb_h2,     // [64] runtime half2 codebook
    half* d_Wout_fp16,        // [N, K] reusable Drop-Tank FP16 buffer
    int N,
    int K,
    cudaStream_t stream = nullptr);

}  // namespace ingine::kernels::dense
