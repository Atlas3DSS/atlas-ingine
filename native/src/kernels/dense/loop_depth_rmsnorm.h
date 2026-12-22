// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a1 & Stage a2 CUDA Kernels:
//   - Stage a1: Separate RMSNorm slot per loop depth (slot 0 = Pass-1 baseline; slot d = loop depth d;
//     Toggle-OFF / depth 0 selects slot 0 -> exact 0.000000 KLD & pass1_invariance_diff == 0.0).
//   - Stage a2: 0x4 BLEND_INIT 4-slot rank-4 low-rank residual blend (Toggle-OFF -> bit-exact copy).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ingine::kernels::dense {

// RMSNorm selecting per-loop-depth gamma slot:
//   d_gamma_slots layout: [max_depths, H] row-major FP16.
//   If !separate_slot_enabled || depth_slot <= 0 -> uses slot 0 (Pass-1 exact invariance & Toggle-OFF).
cudaError_t launch_loop_depth_rmsnorm_fp16(
    const half* d_x,            // [M, H]
    const half* d_gamma_slots,  // [max_depths, H]
    half* d_out,                // [M, H]
    int M,
    int H,
    int depth_slot,
    int max_depths,
    float eps,
    bool separate_slot_enabled,
    cudaStream_t stream = nullptr);

// Stage a2 0x4 BLEND_INIT (4-slot rank-4 low-rank residual blend):
//   d_out[m, i] = d_h[m, i] + scale * sum_{r=0..3} U[slot, i, r] * (sum_j V[slot, r, j] * d_h[m, j])
//   When !enabled || slot < 0 -> bit-exact copy d_out = d_h (Toggle-OFF 0.0).
cudaError_t launch_blend_init_rank4_fp16(
    const half* d_h,        // [M, H]
    const half* d_u_slots,  // [4, H, 4]
    const half* d_v_slots,  // [4, 4, H]
    half* d_out,            // [M, H]
    int M,
    int H,
    int slot,
    float scale,
    bool enabled,
    cudaStream_t stream = nullptr);

}  // namespace ingine::kernels::dense
