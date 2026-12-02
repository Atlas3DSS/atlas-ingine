#pragma once

// Tensor-Core cuBLASLt dense + grouped MXFP4/NVFP4 MoE GEMM context for DeepSeek-V4.1-Flash (#2106).
// Dispatches:
//   - sm_90a / sm_100a / sm_103a / sm_80+: BF16 Tensor Core cuBLASLt (CUBLAS_COMPUTE_32F) +
//     Blackwell native e2m1x2 / Hopper e4m3x2 PTX dequant tiles & grouped MoE GEMM.
//   - sm_70 (V100): FP32 cuBLASLt GEMM for m >= 2 (exact FP32 parity) + warp GEMV fallback for m == 1.
// Never include this header from CPU-only host translation units.

#include "model/deepseek/gguf_reader.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace ingine::model::deepseek {

struct DeepSeekTcGemmStats {
  int sm_arch = 0;
  bool uses_bf16_tc = false;
  uint64_t dense_tc_calls = 0;
  uint64_t dense_gemv_fallbacks = 0;
  uint64_t moe_grouped_tc_calls = 0;
  uint64_t moe_gemv_fallbacks = 0;
};

class DeepSeekTcGemmContext {
 public:
  DeepSeekTcGemmContext() = default;
  ~DeepSeekTcGemmContext();

  DeepSeekTcGemmContext(const DeepSeekTcGemmContext&) = delete;
  DeepSeekTcGemmContext& operator=(const DeepSeekTcGemmContext&) = delete;

  bool init(int device_id,
            size_t lt_workspace_bytes = 16ULL << 20,
            size_t tile_bytes = 32ULL << 20,
            std::string* err = nullptr);
  void destroy() noexcept;

  bool initialized() const noexcept { return lt_ != nullptr; }
  int sm_arch() const noexcept { return sm_arch_; }
  bool uses_bf16_tc() const noexcept { return uses_bf16_tc_; }
  DeepSeekTcGemmStats stats() const noexcept { return stats_; }
  void reset_stats() noexcept;

  // Dense linear: X [m, in_f] FP32 x W [out_f, in_f]^T -> Y [m, out_f] FP32.
  // Optional `x_row_stride` / `y_row_stride` allow zero-copy strided slices (0 => dense in_f / out_f).
  cudaError_t launch_tc_linear_f32(GgmlType type,
                                   const void* d_w_raw,
                                   const float* d_x,
                                   int m,
                                   int out_f,
                                   int in_f,
                                   float* d_out,
                                   cudaStream_t stream = nullptr,
                                   int x_row_stride = 0,
                                   int y_row_stride = 0);

  // Grouped attention output_a: o_groups independent [m, group_in] x [o_lora_rank, group_in]^T projections.
  cudaError_t launch_tc_grouped_wo_a_f32(GgmlType type,
                                         const void* d_w_raw,
                                         const float* d_x,
                                         int m,
                                         int o_groups,
                                         int o_lora_rank,
                                         int group_in_dim,
                                         float* d_out,
                                         cudaStream_t stream = nullptr);

  // Grouped MoE expert FFN triple for `m_e` tokens routed to one expert:
  //   gate = X_e @ W_gate^T, up = X_e @ W_up^T, h = clamp_swiglu(gate, up), out = h @ W_down^T.
  cudaError_t launch_grouped_moe_expert_f32(GgmlType gate_type,
                                            const void* d_w_gate,
                                            GgmlType up_type,
                                            const void* d_w_up,
                                            GgmlType down_type,
                                            const void* d_w_down,
                                            const float* d_x_e,
                                            int m_e,
                                            int dim,
                                            int inter_dim,
                                            float swiglu_limit,
                                            float* d_g_ws,
                                            float* d_u_ws,
                                            float* d_h_ws,
                                            float* d_out_e,
                                            cudaStream_t stream = nullptr);

 private:
  struct PlanKey {
    int m = 0;
    int n = 0;
    int k = 0;
    int ldb = 0;
    int ldc = 0;
    bool bf16 = false;
    bool operator==(const PlanKey& o) const noexcept {
      return m == o.m && n == o.n && k == o.k && ldb == o.ldb && ldc == o.ldc && bf16 == o.bf16;
    }
  };
  struct PlanKeyHash {
    size_t operator()(const PlanKey& p) const noexcept {
      size_t h = static_cast<size_t>(p.m);
      h = h * 1315423911ULL ^ static_cast<size_t>(p.n);
      h = h * 1315423911ULL ^ static_cast<size_t>(p.k);
      h = h * 1315423911ULL ^ static_cast<size_t>(p.ldb);
      h = h * 1315423911ULL ^ static_cast<size_t>(p.ldc);
      h ^= p.bf16 ? 0x9e3779b9ULL : 0ULL;
      return h;
    }
  };
  struct CachedPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
  };

  bool ensure_x_buf(size_t bytes);
  const CachedPlan* get_or_create_plan(const PlanKey& key);
  cudaError_t run_lt_gemm(const void* d_w,
                          const void* d_x,
                          float* d_y,
                          int m,
                          int n,
                          int k,
                          int ldb,
                          int ldc,
                          bool bf16,
                          cudaStream_t stream);

  int device_id_ = -1;
  int sm_arch_ = 0;
  bool uses_bf16_tc_ = false;
  cublasLtHandle_t lt_ = nullptr;
  void* d_lt_ws_ = nullptr;
  size_t lt_ws_bytes_ = 0;
  void* d_w_tile_ = nullptr;
  size_t w_tile_bytes_ = 0;
  void* d_x_buf_ = nullptr;
  size_t x_buf_bytes_ = 0;
  std::unordered_map<PlanKey, CachedPlan, PlanKeyHash> plan_cache_;
  DeepSeekTcGemmStats stats_;
};

}  // namespace ingine::model::deepseek
