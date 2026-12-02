// Blackwell Tensor Core (cublasLt BF16 + sm_100a/sm_103a/sm_120a E2M1/MMA) and portable
// ModelOpt NVFP4 / BF16 CUDA projection & grouped MoE kernels for GLM-5.3-Flash (with SM70 fallback).
#pragma once

#include "core/arena.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ingine::glm5 {

// Returns major*10 + minor compute capability for `device_id` (e.g. 70, 86, 100, 103, 120).
int glm5_tc_device_arch(int device_id);

// True unless INGINE_GLM5_TC=0 is set in environment.
bool glm5_tc_env_enabled() noexcept;

// Portable ModelOpt NVFP4 bundle dequantization to FP32 (uses cvt.rn.f16x2.e2m1x2 on sm_100a/103a/120a,
// bit-identical __byte_perm on SM70..SM90).
void glm5_cuda_dequant_nvfp4_bundle_f32(const void* bundle_dev, float* dst_f32, int out_dim, int in_dim,
                                        cudaStream_t stream);

// Portable + Blackwell-accelerated ModelOpt NVFP4 linear projection: Y [T, out_dim] = X [T, in_dim] @ W^T.
void glm5_cuda_linear_nvfp4_direct(const void* bundle_dev, const float* x_f32, float* y_f32, int T, int out_dim,
                                   int in_dim, cudaStream_t stream);

// Portable + Blackwell-accelerated ModelOpt NVFP4 grouped & pointer-table MoE kernels.
void glm5_cuda_moe_gate_up_swiglu_nvfp4_ptrs(const float* x, const void* const* gate_ptrs, const void* const* up_ptrs,
                                             float* expert_hidden, int T, int H, int k_used, int ff_exp, float limit,
                                             cudaStream_t stream);

void glm5_cuda_moe_down_accum_nvfp4_ptrs(const float* expert_hidden, const float* topk_weights,
                                         const void* const* down_ptrs, float* moe_out, int T, int H, int k_used,
                                         int ff_exp, cudaStream_t stream);

void glm5_cuda_moe_gate_up_swiglu_nvfp4_indexed(const float* x, const std::int32_t* topk_ids,
                                                const void* const* layer_gate_ptrs, const void* const* layer_up_ptrs,
                                                float* expert_hidden, int T, int H, int k_used, int ff_exp, float limit,
                                                cudaStream_t stream);

void glm5_cuda_moe_down_accum_nvfp4_indexed(const float* expert_hidden, const std::int32_t* topk_ids,
                                            const float* topk_weights, const void* const* layer_down_ptrs,
                                            float* moe_out, int T, int H, int k_used, int ff_exp, cudaStream_t stream);

void glm5_cuda_moe_gate_up_swiglu_nvfp4_grouped(const float* x, const void* const* layer_gate_ptrs,
                                                const void* const* layer_up_ptrs, const std::int32_t* d_tiles,
                                                const std::int32_t* d_total_tiles, int max_tiles,
                                                const std::int32_t* d_sorted_tok, const std::int32_t* d_sorted_ti,
                                                float* expert_hidden, int H, int k_used, int ff_exp, float limit,
                                                cudaStream_t stream);

void glm5_cuda_moe_down_nvfp4_grouped(const float* expert_hidden, const float* topk_weights,
                                      const void* const* layer_down_ptrs, const std::int32_t* d_tiles,
                                      const std::int32_t* d_total_tiles, int max_tiles,
                                      const std::int32_t* d_sorted_ti, float* d_down_slots, float* moe_out, int T,
                                      int H, int k_used, int ff_exp, cudaStream_t stream);

// Stateful cuBLASLt + Blackwell Tensor Core execution context (lazy workspace + BF16 staging).
// Uses cublasLt BF16 Tensor Cores on SM>=80 (Ampere/Hopper/B200 sm_100a/B300 sm_103a/PRO6000 sm_120a)
// with zero host-device sync and automatic SM70 fallback.
class Glm5TcContext {
 public:
  explicit Glm5TcContext(int device_id);
  ~Glm5TcContext();

  Glm5TcContext(const Glm5TcContext&) = delete;
  Glm5TcContext& operator=(const Glm5TcContext&) = delete;

  bool tc_bf16_supported() const noexcept { return tc_enabled_ && arch_ >= 80 && lt_handle_ != nullptr; }
  bool blackwell_fp4_supported() const noexcept { return tc_enabled_ && arch_ >= 100; }
  int device_arch() const noexcept { return arch_; }
  std::uint64_t scratch_bytes() const noexcept { return x_bf16_.bytes + w_bf16_.bytes + lt_workspace_.bytes; }

  // Dispatches BF16 linear via cublasLt BF16 Tensor Cores on SM>=80 (T >= 8), falling back to warp BF16 on SM70 / T < 8.
  void linear_bf16(const void* w_bf16, const float* x_f32, float* y_f32, int T, int out_dim, int in_dim,
                   cudaStream_t stream);

  // Dispatches ModelOpt NVFP4 linear via Blackwell E2M1 dequant -> cublasLt BF16 TC on SM>=80 (T >= 8),
  // or Blackwell/portable fused E2M1 kernel for small T (T < 8) / SM70.
  void linear_nvfp4(const void* bundle_dev, const float* x_f32, float* y_f32, int T, int out_dim, int in_dim,
                    cudaStream_t stream);

  void release_scratch();

 private:
  void ensure_x_bf16(std::size_t elems);
  void ensure_w_bf16(std::size_t elems);

  int device_id_ = 0;
  int arch_ = 0;
  bool tc_enabled_ = false;
  cublasLtHandle_t lt_handle_ = nullptr;
  ingine::DeviceBuffer lt_workspace_;
  ingine::DeviceBuffer x_bf16_;
  ingine::DeviceBuffer w_bf16_;
  ingine::DeviceBuffer d_zero_f32_;
};

}  // namespace ingine::glm5
