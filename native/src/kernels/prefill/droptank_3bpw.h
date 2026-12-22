// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a0 (A0.1): Unified 3.000 bpw Linear Dispatcher (Fused Half2-SHMEM GEMV
// for M <= 4, Single Reusable Layer Drop-Tank + cuBLAS FP16 TensorCore for M > 4, and Exact
// Toggle-OFF stock cuBLAS FP16 fallback for 0.000000 KLD parity).
#pragma once

#include <cstdint>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ingine::kernels::prefill {

struct Linear3BpwPolicy {
  bool enabled = false;  // Default OFF -> stock cuBLAS FP16 path (Toggle-OFF 0.000000 KLD)
  int fused_gemv_max_m = 8;  // Stage a3 (G8v2): Fused half2-SHMEM GEMV beats cuBLAS for ALL M=1..8
};

struct Linear3BpwResult {
  cudaError_t cuda_status = cudaSuccess;
  cublasStatus_t cublas_status = CUBLAS_STATUS_SUCCESS;
  const char* path_used = "toggle_off_cublas_fp16";
};

// Executes Y[M, N] = X[M, K] * W[N, K]^T:
//   - If !policy.enabled: calls cuBLAS FP16 TensorCore directly on d_Wfp16_baseline (Toggle-OFF).
//   - Else if M <= policy.fused_gemv_max_m (<= 4): launches fused half2-SHMEM 3bpw GEMV.
//   - Else: dequantizes 3bpw into reusable single-layer d_Wdroptank_fp16 and launches cuBLAS TC.
Linear3BpwResult launch_linear_3bpw_or_toggle_off(
    cublasHandle_t cublas_handle,
    const half* d_X,
    const half* d_Wfp16_baseline,  // required when !policy.enabled; may be nullptr when enabled
    const uint32_t* d_Wpack,       // required when policy.enabled
    const half* d_Wscale,          // required when policy.enabled
    const half2* d_cb_h2,          // required when policy.enabled
    half* d_Wdroptank_fp16,        // reusable [N, K] scratch required when enabled && M > fused_gemv_max_m
    half* d_Y,
    int M,
    int N,
    int K,
    const Linear3BpwPolicy& policy,
    cudaStream_t stream = nullptr);

}  // namespace ingine::kernels::prefill
