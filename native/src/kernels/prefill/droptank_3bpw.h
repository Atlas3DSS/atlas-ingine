// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a0+a3+a4 (A0.1 / G8v2): Unified 3.000 bpw Linear Dispatcher (Fused Half2-SHMEM GEMV
// for M <= fused_gemv_max_m [6 on SM120 Blackwell, 8 on SM89/SM86], Single Reusable Layer Drop-Tank +
// cuBLAS FP16 TensorCore for larger M, and Exact Toggle-OFF stock cuBLAS FP16 fallback for 0.000000 KLD parity).
#pragma once

#include <cstdint>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ingine::kernels::prefill {

// Empirically calibrated SM-arch full-layer burst crossover from Stage a3+a4 live silicon gates:
//   - SM120 Blackwell PRO 6000: across 8 full 4B-scale layers, M=12 Drop-Tank TC (1.576ms) beat
//     M=6 Fused GEMV (1.732ms); Fused GEMV wins M=1..4 (1.802x..1.252x) -> optimal cutoff = 4.
//   - SM89 RTX 4090 (G8v2) & SM86 RTX 3090: Fused GEMV beats Drop-Tank TC across ALL M=1..8
//     (SM86 8L M=8 3.406ms vs M=12 Drop-Tank 4.407ms) -> optimal cutoff = 8.
inline constexpr int recommended_fused_gemv_max_m(int sm_major, int sm_minor) noexcept {
  (void)sm_minor;
  return (sm_major >= 12) ? 4 : 8;
}

struct Linear3BpwPolicy {
  bool enabled = false;      // Default OFF -> stock cuBLAS FP16 path (Toggle-OFF 0.000000 KLD)
  int fused_gemv_max_m = 8;  // Arch-tunable via recommended_fused_gemv_max_m(major, minor)
};

struct Linear3BpwResult {
  cudaError_t cuda_status = cudaSuccess;
  cublasStatus_t cublas_status = CUBLAS_STATUS_SUCCESS;
  const char* path_used = "toggle_off_cublas_fp16";
};

// Executes Y[M, N] = X[M, K] * W[N, K]^T:
//   - If !policy.enabled: calls cuBLAS FP16 TensorCore directly on d_Wfp16_baseline (Toggle-OFF).
//   - Else if M <= policy.fused_gemv_max_m (<= 8): launches fused half2-SHMEM 3bpw GEMV.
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
