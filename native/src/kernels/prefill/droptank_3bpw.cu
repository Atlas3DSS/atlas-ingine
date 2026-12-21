// SPDX-License-Identifier: Apache-2.0
#include "kernels/prefill/droptank_3bpw.h"

#include "kernels/dense/gemv_3bpw_lut.h"

namespace ingine::kernels::prefill {

namespace {

cublasStatus_t run_cublas_fp16_tn(cublasHandle_t handle, const half* d_X, const half* d_W, half* d_Y,
                                  int M, int N, int K, cudaStream_t stream) {
  if (stream != nullptr) {
    const cublasStatus_t st_s = cublasSetStream(handle, stream);
    if (st_s != CUBLAS_STATUS_SUCCESS) return st_s;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                      d_W, CUDA_R_16F, K, d_X, CUDA_R_16F, K, &beta,
                      d_Y, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

}  // namespace

Linear3BpwResult launch_linear_3bpw_or_toggle_off(
    cublasHandle_t cublas_handle,
    const half* d_X,
    const half* d_Wfp16_baseline,
    const uint32_t* d_Wpack,
    const half* d_Wscale,
    const half2* d_cb_h2,
    half* d_Wdroptank_fp16,
    half* d_Y,
    int M,
    int N,
    int K,
    const Linear3BpwPolicy& policy,
    cudaStream_t stream) {
  Linear3BpwResult res;
  if (!policy.enabled) {
    if (d_Wfp16_baseline == nullptr) {
      res.cuda_status = cudaErrorInvalidValue;
      return res;
    }
    res.path_used = "toggle_off_cublas_fp16";
    res.cublas_status = run_cublas_fp16_tn(cublas_handle, d_X, d_Wfp16_baseline, d_Y, M, N, K, stream);
    return res;
  }

  const int gemv_cap = (policy.fused_gemv_max_m > 4) ? 4 : policy.fused_gemv_max_m;
  if (M <= gemv_cap && M >= 1) {
    res.path_used = "fused_half2_shmem_gemv";
    res.cuda_status = ingine::kernels::dense::launch_gemv_3bpw_half2_shmem(
        d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K, stream);
    return res;
  }

  if (d_Wdroptank_fp16 == nullptr) {
    res.cuda_status = cudaErrorInvalidValue;
    return res;
  }
  res.path_used = "droptank_dequant_tc";
  res.cuda_status = ingine::kernels::dense::launch_dequant_3bpw_half2_to_fp16(
      d_Wpack, d_Wscale, d_cb_h2, d_Wdroptank_fp16, N, K, stream);
  if (res.cuda_status != cudaSuccess) {
    return res;
  }
  res.cublas_status = run_cublas_fp16_tn(cublas_handle, d_X, d_Wdroptank_fp16, d_Y, M, N, K, stream);
  return res;
}

}  // namespace ingine::kernels::prefill
