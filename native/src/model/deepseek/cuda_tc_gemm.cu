#include "model/deepseek/cuda_tc_gemm.h"

#include "model/deepseek/cuda_ops.h"
#include "model/deepseek/ggml_tables.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace ingine::model::deepseek {
namespace {

using namespace ingine::model::deepseek::ggml_tables;

// Native Blackwell (sm_100a/sm_103a/sm_120a) FP4 E2M1x2 -> float2 hardware PTX conversion,
// with bit-exact portable LUT fallback on sm_70/sm_86/sm_89/sm_90a.
// Every E2M1 value ({0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}) is exact in FP16 with zero rounding error.
__device__ __forceinline__ float2 decode_e2m1x2_f32(uint8_t pair_byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
  uint32_t h2_bits = 0;
  const uint16_t in16 = static_cast<uint16_t>(pair_byte);
  asm("{ .reg .b8 b0, b1;\n"
      "  mov.b16 {b0, b1}, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
      : "=r"(h2_bits)
      : "h"(in16));
  const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
  return __half22float2(h2);
#else
  return make_float2(fp4_e2m1_to_f32(pair_byte & 0x0FU), fp4_e2m1_to_f32(pair_byte >> 4U));
#endif
}

// Native Ada/Hopper/Blackwell (sm_89+) FP8 E4M3x2 -> float2 hardware PTX conversion,
// with bit-exact portable fallback on sm_70/sm_80/sm_86.
__device__ __forceinline__ float2 decode_e4m3x2_f32(uint16_t pair_u16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t h2_bits = 0;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(pair_u16));
  const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
  return __half22float2(h2);
#else
  return make_float2(fp8_e4m3fn_to_f32(static_cast<uint8_t>(pair_u16 & 0xFFU)),
                     fp8_e4m3fn_to_f32(static_cast<uint8_t>(pair_u16 >> 8U)));
#endif
}

__global__ void cast_f32_to_bf16_strided_kernel(const float* src,
                                                int m,
                                                int k,
                                                int src_stride,
                                                uint16_t* dst) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (row >= m || col >= k) return;
  dst[static_cast<size_t>(row) * k + col] = f32_to_bf16_rne(src[static_cast<size_t>(row) * src_stride + col]);
}

// Vectorized 2-elements-per-thread weight tile dequantizer feeding cuBLASLt (BF16 on sm_80+, FP32 on sm_70).
template <bool kOutBf16>
__global__ void dequant_weight_tile_kernel(GgmlType type,
                                           const uint8_t* w_base,
                                           uint64_t row_bytes,
                                           int n_tile,
                                           int k,
                                           void* dst_tile) {
  const int r = blockIdx.y;
  const int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int c0 = pair_idx * 2;
  if (r >= n_tile || c0 >= k) return;
  const int c1 = c0 + 1;

  const uint8_t* row = w_base + static_cast<size_t>(r) * row_bytes;
  float v0 = 0.0f;
  float v1 = 0.0f;

  switch (type) {
    case GgmlType::F32: {
      const float* wf = reinterpret_cast<const float*>(row);
      v0 = wf[c0];
      if (c1 < k) v1 = wf[c1];
      break;
    }
    case GgmlType::F16: {
      v0 = fp16_to_f32(load_u16_le(row + 2 * c0));
      if (c1 < k) v1 = fp16_to_f32(load_u16_le(row + 2 * c1));
      break;
    }
    case GgmlType::BF16: {
      v0 = bf16_to_f32(load_u16_le(row + 2 * c0));
      if (c1 < k) v1 = bf16_to_f32(load_u16_le(row + 2 * c1));
      break;
    }
    case GgmlType::Q8_0: {
      const int b = c0 >> 5;
      const int l0 = c0 & 31;
      const uint8_t* blk = row + 34 * b;
      const float d = fp16_to_f32(load_u16_le(blk));
      v0 = static_cast<float>(static_cast<int8_t>(blk[2 + l0])) * d;
      if (c1 < k) v1 = static_cast<float>(static_cast<int8_t>(blk[2 + l0 + 1])) * d;
      break;
    }
    case GgmlType::MXFP4: {
      const int b = c0 >> 5;
      const int l0 = c0 & 31;
      const uint8_t* blk = row + 17 * b;
      const float d = e8m0_to_fp32(blk[0]);
      // GGML MXFP4 stores split halves: [0..15] in low nibbles, [16..31] in high nibbles.
      const uint8_t byte0 = blk[1 + (l0 & 15)];
      const uint8_t byte1 = blk[1 + ((l0 + 1) & 15)];
      const uint8_t n0 = (l0 < 16) ? (byte0 & 0x0FU) : (byte0 >> 4U);
      const uint8_t n1 = (l0 < 16) ? (byte1 & 0x0FU) : (byte1 >> 4U);
      const float2 fp = decode_e2m1x2_f32(static_cast<uint8_t>(n0 | (n1 << 4U)));
      v0 = fp.x * d;
      if (c1 < k) v1 = fp.y * d;
      break;
    }
    case GgmlType::HF_FP8_E4M3_UE8M0: {
      const int b = c0 >> 5;
      const int l0 = c0 & 31;
      const uint8_t* blk = row + 33 * b;
      const float d = e8m0_to_fp32(blk[0]);
      const uint16_t pair_u16 = static_cast<uint16_t>(blk[1 + l0]) |
                                (static_cast<uint16_t>((c1 < k) ? blk[1 + l0 + 1] : 0U) << 8U);
      const float2 fp = decode_e4m3x2_f32(pair_u16);
      v0 = fp.x * d;
      if (c1 < k) v1 = fp.y * d;
      break;
    }
    case GgmlType::HF_NVFP4_G16: {
      const float s2 = u32_bits_to_f32(load_u32_le(row));
      const int g = c0 >> 4;
      const int j = c0 & 15;
      const uint8_t* blk9 = row + 4 + 9 * g;
      const float sc = fp8_e4m3fn_to_f32(blk9[0]) * s2;
      const uint8_t pair_byte = blk9[1 + (j >> 1)];
      const float2 fp = decode_e2m1x2_f32(pair_byte);
      v0 = fp.x * sc;
      if (c1 < k) v1 = fp.y * sc;
      break;
    }
    default:
      break;
  }

  const size_t dst_off = static_cast<size_t>(r) * k + c0;
  if constexpr (kOutBf16) {
    auto* out16 = static_cast<uint16_t*>(dst_tile);
    out16[dst_off] = f32_to_bf16_rne(v0);
    if (c1 < k) out16[dst_off + 1] = f32_to_bf16_rne(v1);
  } else {
    auto* out32 = static_cast<float*>(dst_tile);
    out32[dst_off] = v0;
    if (c1 < k) out32[dst_off + 1] = v1;
  }
}

bool tc_type_supported(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::Q8_0:
    case GgmlType::MXFP4:
    case GgmlType::HF_FP8_E4M3_UE8M0:
    case GgmlType::HF_NVFP4_G16:
      return true;
    default:
      return false;
  }
}

}  // namespace

DeepSeekTcGemmContext::~DeepSeekTcGemmContext() { destroy(); }

bool DeepSeekTcGemmContext::init(int device_id,
                                 size_t lt_workspace_bytes,
                                 size_t tile_bytes,
                                 std::string* err) {
  destroy();
  cudaError_t st = cudaSetDevice(device_id);
  if (st != cudaSuccess) {
    if (err) *err = std::string("DeepSeekTcGemmContext cudaSetDevice failed: ") + cudaGetErrorString(st);
    return false;
  }
  cudaDeviceProp prop{};
  st = cudaGetDeviceProperties(&prop, device_id);
  if (st != cudaSuccess) {
    if (err) *err = std::string("DeepSeekTcGemmContext cudaGetDeviceProperties failed: ") + cudaGetErrorString(st);
    return false;
  }
  device_id_ = device_id;
  sm_arch_ = prop.major * 10 + prop.minor;
  uses_bf16_tc_ = (sm_arch_ >= 80);  // Ampere/Ada/Hopper/Blackwell BF16 TC; V100 SM70 uses FP32 cuBLASLt.

  const cublasStatus_t lst = cublasLtCreate(&lt_);
  if (lst != CUBLAS_STATUS_SUCCESS || !lt_) {
    if (err) *err = "DeepSeekTcGemmContext cublasLtCreate failed (" + std::to_string(int(lst)) + ")";
    destroy();
    return false;
  }

  lt_ws_bytes_ = std::max<size_t>(lt_workspace_bytes, 4ULL << 20);
  st = cudaMalloc(&d_lt_ws_, lt_ws_bytes_);
  if (st != cudaSuccess) {
    if (err) *err = std::string("DeepSeekTcGemmContext workspace malloc failed: ") + cudaGetErrorString(st);
    destroy();
    return false;
  }

  w_tile_bytes_ = std::max<size_t>(tile_bytes, 8ULL << 20);
  st = cudaMalloc(&d_w_tile_, w_tile_bytes_);
  if (st != cudaSuccess) {
    if (err) *err = std::string("DeepSeekTcGemmContext tile malloc failed: ") + cudaGetErrorString(st);
    destroy();
    return false;
  }

  stats_ = {};
  stats_.sm_arch = sm_arch_;
  stats_.uses_bf16_tc = uses_bf16_tc_;
  return true;
}

void DeepSeekTcGemmContext::destroy() noexcept {
  if (device_id_ >= 0) (void)cudaSetDevice(device_id_);
  for (auto& kv : plan_cache_) {
    CachedPlan& p = kv.second;
    if (p.c) cublasLtMatrixLayoutDestroy(p.c);
    if (p.b) cublasLtMatrixLayoutDestroy(p.b);
    if (p.a) cublasLtMatrixLayoutDestroy(p.a);
    if (p.op) cublasLtMatmulDescDestroy(p.op);
  }
  plan_cache_.clear();
  if (d_x_buf_) {
    (void)cudaFree(d_x_buf_);
    d_x_buf_ = nullptr;
    x_buf_bytes_ = 0;
  }
  if (d_w_tile_) {
    (void)cudaFree(d_w_tile_);
    d_w_tile_ = nullptr;
    w_tile_bytes_ = 0;
  }
  if (d_lt_ws_) {
    (void)cudaFree(d_lt_ws_);
    d_lt_ws_ = nullptr;
    lt_ws_bytes_ = 0;
  }
  if (lt_) {
    (void)cublasLtDestroy(lt_);
    lt_ = nullptr;
  }
  device_id_ = -1;
}

void DeepSeekTcGemmContext::reset_stats() noexcept {
  stats_.dense_tc_calls = 0;
  stats_.dense_gemv_fallbacks = 0;
  stats_.moe_grouped_tc_calls = 0;
  stats_.moe_gemv_fallbacks = 0;
}

bool DeepSeekTcGemmContext::ensure_x_buf(size_t bytes) {
  if (bytes <= x_buf_bytes_) return true;
  if (d_x_buf_) {
    (void)cudaFree(d_x_buf_);
    d_x_buf_ = nullptr;
    x_buf_bytes_ = 0;
  }
  const size_t alloc = std::max(bytes, size_t(1ULL << 20));
  if (cudaMalloc(&d_x_buf_, alloc) != cudaSuccess) return false;
  x_buf_bytes_ = alloc;
  return true;
}

const DeepSeekTcGemmContext::CachedPlan* DeepSeekTcGemmContext::get_or_create_plan(const PlanKey& key) {
  auto it = plan_cache_.find(key);
  if (it != plan_cache_.end()) return it->second.valid ? &it->second : nullptr;

  CachedPlan p;
  cublasLtMatmulPreference_t pref = nullptr;
  auto cleanup = [&]() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (p.c) cublasLtMatrixLayoutDestroy(p.c);
    if (p.b) cublasLtMatrixLayoutDestroy(p.b);
    if (p.a) cublasLtMatrixLayoutDestroy(p.a);
    if (p.op) cublasLtMatmulDescDestroy(p.op);
    p = {};
  };

  const cudaDataType_t ab_type = key.bf16 ? CUDA_R_16BF : CUDA_R_32F;
  const cublasOperation_t ta = CUBLAS_OP_T;
  const cublasOperation_t tb = CUBLAS_OP_N;
  if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&p.a, ab_type, key.k, key.n, key.k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&p.b, ab_type, key.k, key.m, key.ldb) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, key.n, key.m, key.ldc) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                           &lt_ws_bytes_, sizeof(lt_ws_bytes_)) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return nullptr;
  }

  cublasLtMatmulHeuristicResult_t heur{};
  int found = 0;
  const cublasStatus_t hst =
      cublasLtMatmulAlgoGetHeuristic(lt_, p.op, p.a, p.b, p.c, p.c, pref, 1, &heur, &found);
  cublasLtMatmulPreferenceDestroy(pref);
  pref = nullptr;
  if (hst != CUBLAS_STATUS_SUCCESS || found == 0) {
    cleanup();
    return nullptr;
  }
  p.algo = heur.algo;
  p.valid = true;
  auto [ins_it, _] = plan_cache_.emplace(key, p);
  return &ins_it->second;
}

cudaError_t DeepSeekTcGemmContext::run_lt_gemm(const void* d_w,
                                               const void* d_x,
                                               float* d_y,
                                               int m,
                                               int n,
                                               int k,
                                               int ldb,
                                               int ldc,
                                               bool bf16,
                                               cudaStream_t stream) {
  const PlanKey key{m, n, k, ldb, ldc, bf16};
  const CachedPlan* plan = get_or_create_plan(key);
  if (!plan) return cudaErrorNotSupported;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t st = cublasLtMatmul(lt_, plan->op, &alpha, d_w, plan->a, d_x, plan->b,
                                           &beta, d_y, plan->c, d_y, plan->c,
                                           &plan->algo, d_lt_ws_, lt_ws_bytes_, stream);
  return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

cudaError_t DeepSeekTcGemmContext::launch_tc_linear_f32(GgmlType type,
                                                        const void* d_w_raw,
                                                        const float* d_x,
                                                        int m,
                                                        int out_f,
                                                        int in_f,
                                                        float* d_out,
                                                        cudaStream_t stream,
                                                        int x_row_stride,
                                                        int y_row_stride) {
  if (m <= 0 || out_f <= 0 || in_f <= 0) return cudaSuccess;
  const int ldb_in = (x_row_stride > 0) ? x_row_stride : in_f;
  const int ldc = (y_row_stride > 0) ? y_row_stride : out_f;

  // Single-token decode (m == 1) or legacy K-quant/IQ types: use fast warp-cooperative GEMV.
  if (!lt_ || m < 2 || !tc_type_supported(type) || (in_f & 1) != 0) {
    ++stats_.dense_gemv_fallbacks;
    if (ldb_in == in_f && ldc == out_f) {
      return launch_ggml_linear_f32(type, d_w_raw, d_x, m, out_f, in_f, d_out, stream);
    }
    // Strided fallback: step row by row.
    for (int t = 0; t < m; ++t) {
      const cudaError_t st = launch_ggml_linear_f32(
          type, d_w_raw, d_x + static_cast<size_t>(t) * ldb_in, 1, out_f, in_f,
          d_out + static_cast<size_t>(t) * ldc, stream);
      if (st != cudaSuccess) return st;
    }
    return cudaSuccess;
  }

  const uint64_t rb = compute_tensor_bytes(type, {static_cast<uint64_t>(in_f)});
  if (rb == 0) return cudaErrorInvalidValue;

  const bool use_bf16 = uses_bf16_tc_;
  const size_t elem_bytes = use_bf16 ? sizeof(uint16_t) : sizeof(float);
  const void* d_x_arg = d_x;
  int ldb_eff = ldb_in;
  if (use_bf16) {
    const size_t x_need = static_cast<size_t>(m) * static_cast<size_t>(in_f) * sizeof(uint16_t);
    if (!ensure_x_buf(x_need)) {
      ++stats_.dense_gemv_fallbacks;
      return launch_ggml_linear_f32(type, d_w_raw, d_x, m, out_f, in_f, d_out, stream);
    }
    dim3 blk(256);
    dim3 grd((in_f + 255) / 256, m);
    cast_f32_to_bf16_strided_kernel<<<grd, blk, 0, stream>>>(
        d_x, m, in_f, ldb_in, static_cast<uint16_t*>(d_x_buf_));
    const cudaError_t cst = cudaGetLastError();
    if (cst != cudaSuccess) return cst;
    d_x_arg = d_x_buf_;
    ldb_eff = in_f;
  }

  const bool zero_copy_weight = (use_bf16 && type == GgmlType::BF16) || (!use_bf16 && type == GgmlType::F32);
  const int max_tile_rows = zero_copy_weight
                                ? out_f
                                : std::max(1, static_cast<int>(w_tile_bytes_ / (static_cast<size_t>(in_f) * elem_bytes)));

  const auto* w_u8 = static_cast<const uint8_t*>(d_w_raw);
  for (int r0 = 0; r0 < out_f; r0 += max_tile_rows) {
    const int n_tile = std::min(max_tile_rows, out_f - r0);
    const void* w_arg = nullptr;
    if (zero_copy_weight) {
      w_arg = w_u8 + static_cast<size_t>(r0) * rb;
    } else {
      dim3 blk(256);
      dim3 grd(((in_f / 2) + 255) / 256, n_tile);
      if (use_bf16) {
        dequant_weight_tile_kernel<true><<<grd, blk, 0, stream>>>(
            type, w_u8 + static_cast<size_t>(r0) * rb, rb, n_tile, in_f, d_w_tile_);
      } else {
        dequant_weight_tile_kernel<false><<<grd, blk, 0, stream>>>(
            type, w_u8 + static_cast<size_t>(r0) * rb, rb, n_tile, in_f, d_w_tile_);
      }
      const cudaError_t dst = cudaGetLastError();
      if (dst != cudaSuccess) return dst;
      w_arg = d_w_tile_;
    }

    const cudaError_t gst = run_lt_gemm(w_arg, d_x_arg, d_out + r0, m, n_tile, in_f,
                                        ldb_eff, ldc, use_bf16, stream);
    if (gst != cudaSuccess) {
      // Fail-safe fallback to exact warp GEMV if cuBLASLt heuristic declines a degenerate tile shape.
      ++stats_.dense_gemv_fallbacks;
      if (ldb_in == in_f && ldc == out_f) {
        return launch_ggml_linear_f32(type, d_w_raw, d_x, m, out_f, in_f, d_out, stream);
      }
      for (int t = 0; t < m; ++t) {
        const cudaError_t st = launch_ggml_linear_f32(
            type, d_w_raw, d_x + static_cast<size_t>(t) * ldb_in, 1, out_f, in_f,
            d_out + static_cast<size_t>(t) * ldc, stream);
        if (st != cudaSuccess) return st;
      }
      return cudaSuccess;
    }
  }
  ++stats_.dense_tc_calls;
  return cudaSuccess;
}

cudaError_t DeepSeekTcGemmContext::launch_tc_grouped_wo_a_f32(GgmlType type,
                                                              const void* d_w_raw,
                                                              const float* d_x,
                                                              int m,
                                                              int o_groups,
                                                              int o_lora_rank,
                                                              int group_in_dim,
                                                              float* d_out,
                                                              cudaStream_t stream) {
  if (m <= 0 || o_groups <= 0 || o_lora_rank <= 0 || group_in_dim <= 0) return cudaSuccess;
  if (!lt_ || m < 2 || !tc_type_supported(type) || (group_in_dim & 1) != 0) {
    ++stats_.dense_gemv_fallbacks;
    return launch_ggml_grouped_wo_a_f32(type, d_w_raw, d_x, m, o_groups, o_lora_rank, group_in_dim, d_out, stream);
  }
  const uint64_t rb = compute_tensor_bytes(type, {static_cast<uint64_t>(group_in_dim)});
  if (rb == 0) return cudaErrorInvalidValue;
  const auto* w_u8 = static_cast<const uint8_t*>(d_w_raw);
  const int x_stride = o_groups * group_in_dim;
  const int y_stride = o_groups * o_lora_rank;
  for (int g = 0; g < o_groups; ++g) {
    const cudaError_t st = launch_tc_linear_f32(
        type,
        w_u8 + static_cast<size_t>(g) * o_lora_rank * rb,
        d_x + static_cast<size_t>(g) * group_in_dim,
        m,
        o_lora_rank,
        group_in_dim,
        d_out + static_cast<size_t>(g) * o_lora_rank,
        stream,
        x_stride,
        y_stride);
    if (st != cudaSuccess) return st;
  }
  return cudaSuccess;
}

cudaError_t DeepSeekTcGemmContext::launch_grouped_moe_expert_f32(GgmlType gate_type,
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
                                                                 cudaStream_t stream) {
  if (m_e <= 0) return cudaSuccess;
  const bool use_tc = lt_ != nullptr && m_e >= 2 &&
                      tc_type_supported(gate_type) && tc_type_supported(up_type) && tc_type_supported(down_type);
  cudaError_t st = cudaSuccess;
  if (use_tc) {
    st = launch_tc_linear_f32(gate_type, d_w_gate, d_x_e, m_e, inter_dim, dim, d_g_ws, stream);
    if (st != cudaSuccess) return st;
    st = launch_tc_linear_f32(up_type, d_w_up, d_x_e, m_e, inter_dim, dim, d_u_ws, stream);
    if (st != cudaSuccess) return st;
    st = launch_clamp_swiglu_f32(d_g_ws, d_u_ws, m_e * inter_dim, swiglu_limit, d_h_ws, stream);
    if (st != cudaSuccess) return st;
    st = launch_tc_linear_f32(down_type, d_w_down, d_h_ws, m_e, dim, inter_dim, d_out_e, stream);
    if (st != cudaSuccess) return st;
    ++stats_.moe_grouped_tc_calls;
    return cudaSuccess;
  }

  st = launch_ggml_linear_f32(gate_type, d_w_gate, d_x_e, m_e, inter_dim, dim, d_g_ws, stream);
  if (st != cudaSuccess) return st;
  st = launch_ggml_linear_f32(up_type, d_w_up, d_x_e, m_e, inter_dim, dim, d_u_ws, stream);
  if (st != cudaSuccess) return st;
  st = launch_clamp_swiglu_f32(d_g_ws, d_u_ws, m_e * inter_dim, swiglu_limit, d_h_ws, stream);
  if (st != cudaSuccess) return st;
  st = launch_ggml_linear_f32(down_type, d_w_down, d_h_ws, m_e, dim, inter_dim, d_out_e, stream);
  if (st != cudaSuccess) return st;
  ++stats_.moe_gemv_fallbacks;
  return cudaSuccess;
}

}  // namespace ingine::model::deepseek
