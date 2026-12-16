#include "backends/qwen38/qwen38_cuda_ops.h"
#include "backends/qwen38/qwen38_cpu_ops.h"

#include "core/device.h"

// Throwing CUDA error check for qwen38 kernel/memory helpers so launch or allocation failures unwind
// cleanly through C++ RAII drain/invalidation guards instead of aborting the process via CUDA_CHECK.
#define QWEN38_CUDA_CHECK(expr)                                                                               \
  do {                                                                                                        \
    const cudaError_t qwen38_err_ = (expr);                                                                   \
    if (qwen38_err_ != cudaSuccess) {                                                                         \
      (void)cudaGetLastError();                                                                               \
      throw std::runtime_error(std::string("qwen38_cuda_ops: ") + #expr + " failed at " + __FILE__ + ":" +    \
                               std::to_string(__LINE__) + ": " + cudaGetErrorString(qwen38_err_));            \
    }                                                                                                         \
  } while (0)

#include <cublasLt.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ingine::backends::qwen38 {
namespace {

__device__ __forceinline__ float dev_bf16_to_f32(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

__device__ __forceinline__ std::uint16_t dev_f32_to_bf16(float x) {
  std::uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float dev_decode_e4m3fn(std::uint8_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x80u) << 24;
  const std::uint32_t exp = (bits >> 3) & 0x0fu;
  const std::uint32_t mant = bits & 0x07u;
  if (exp == 0x0fu && mant == 0x07u) return __uint_as_float(0x7fc00000u);
  if (exp == 0u) {
    if (mant == 0u) return __uint_as_float(sign);
    return __uint_as_float(sign | __float_as_uint(static_cast<float>(mant) * 0x1p-9f));
  }
  return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ std::uint8_t dev_quantize_e4m3fn(float x) {
  const std::uint32_t u = __float_as_uint(x);
  const std::uint8_t sign = static_cast<std::uint8_t>((u >> 24) & 0x80u);
  const std::uint32_t abs_u = u & 0x7fffffffu;
  if (abs_u > 0x7f800000u) return 0x7fu;
  if (abs_u >= 0x43e00000u) return static_cast<std::uint8_t>(sign | 0x7eu);
  if (abs_u <= 0x3a800000u) return sign;
  if (abs_u < 0x3c800000u) {
    const std::uint32_t fexp = abs_u >> 23;
    const std::uint32_t sig = 0x800000u | (abs_u & 0x7fffffu);
    const std::uint32_t shift = 141u - fexp;
    std::uint32_t q = sig >> shift;
    const std::uint32_t rem = sig & ((1u << shift) - 1u);
    const std::uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
    return static_cast<std::uint8_t>(sign | q);
  }
  const std::uint32_t e4 = (abs_u >> 23) - 120u;
  const std::uint32_t fmant = abs_u & 0x7fffffu;
  std::uint32_t code = (e4 << 3) | (fmant >> 20);
  const std::uint32_t low20 = fmant & 0xfffffu;
  if (low20 > 0x80000u || (low20 == 0x80000u && (code & 1u) != 0u)) ++code;
  if (code > 0x7eu) code = 0x7eu;
  return static_cast<std::uint8_t>(sign | code);
}

__device__ __forceinline__ float dev_silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float dev_decode_e2m1(std::uint8_t nibble) {
  static constexpr float kTable[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kTable[nibble & 0x0fu];
}

__device__ __forceinline__ std::uint8_t dev_quantize_e2m1_rn(float v) {
  const std::uint32_t sign = signbit(v) ? 8u : 0u;
  const float a = fabsf(v);
  std::uint32_t code;
  if (a <= 0.25f) code = 0u;
  else if (a < 0.75f) code = 1u;
  else if (a <= 1.25f) code = 2u;
  else if (a < 1.75f) code = 3u;
  else if (a <= 2.5f) code = 4u;
  else if (a < 3.5f) code = 5u;
  else if (a <= 5.0f) code = 6u;
  else code = 7u;
  return static_cast<std::uint8_t>(sign | code);
}

__device__ __forceinline__ std::size_t dev_nvfp4_sf_offset_128x4(int row, int col, int num_cols) {
  const int num_tiles_k = (num_cols + 3) / 4;
  const std::size_t tile_off =
      (static_cast<std::size_t>(row / 128) * static_cast<std::size_t>(num_tiles_k) + static_cast<std::size_t>(col / 4)) *
      512u;
  return tile_off + static_cast<std::size_t>((row % 32) * 16 + ((row % 128) / 32) * 4 + (col % 4));
}

__global__ void swizzle_nvfp4_scales_128x4_kernel(const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst,
                                                  int rows, int scale_cols, int pad_rows, int pad_cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(pad_rows) * static_cast<std::size_t>(pad_cols);
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<std::size_t>(pad_cols));
  const int c = static_cast<int>(idx % static_cast<std::size_t>(pad_cols));
  const std::uint8_t v = (r < rows && c < scale_cols)
                             ? src[static_cast<std::size_t>(r) * static_cast<std::size_t>(scale_cols) + c]
                             : 0u;
  dst[dev_nvfp4_sf_offset_128x4(r, c, scale_cols)] = v;
}

__global__ void unswizzle_nvfp4_scales_128x4_kernel(const std::uint8_t* __restrict__ src_swizzled,
                                                    std::uint8_t* __restrict__ dst_row_major, int rows,
                                                    int scale_cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(scale_cols);
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<std::size_t>(scale_cols));
  const int c = static_cast<int>(idx % static_cast<std::size_t>(scale_cols));
  dst_row_major[idx] = src_swizzled[dev_nvfp4_sf_offset_128x4(r, c, scale_cols)];
}

__global__ void nvfp4_swizzled_w4a4_linear_f32_kernel(const std::uint8_t* __restrict__ x_fp4,
                                                      const std::uint8_t* __restrict__ x_sf_swizzled,
                                                      const std::uint8_t* __restrict__ w_fp4,
                                                      const std::uint8_t* __restrict__ w_sf_swizzled, float alpha,
                                                      int m, int out_features, int in_features,
                                                      float* __restrict__ out_f32) {
  const int o = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (o >= out_features || row >= m) return;
  const int num_blks = in_features >> 4;
  const std::size_t k_bytes = static_cast<std::size_t>(in_features >> 1);
  const std::uint8_t* x_row = x_fp4 + static_cast<std::size_t>(row) * k_bytes;
  const std::uint8_t* w_row = w_fp4 + static_cast<std::size_t>(o) * k_bytes;
  float acc = 0.0f;
  for (int blk = static_cast<int>(threadIdx.x); blk < num_blks; blk += static_cast<int>(blockDim.x)) {
    const float x_sc = dev_decode_e4m3fn(x_sf_swizzled[dev_nvfp4_sf_offset_128x4(row, blk, num_blks)]);
    const float w_sc = dev_decode_e4m3fn(w_sf_swizzled[dev_nvfp4_sf_offset_128x4(o, blk, num_blks)]);
    const std::size_t boff = static_cast<std::size_t>(blk) * 8u;
    float bsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::uint8_t xb = x_row[boff + j];
      const std::uint8_t wb = w_row[boff + j];
      bsum = fmaf(dev_decode_e2m1(xb & 0x0fu), dev_decode_e2m1(wb & 0x0fu), bsum);
      bsum = fmaf(dev_decode_e2m1(xb >> 4), dev_decode_e2m1(wb >> 4), bsum);
    }
    acc = fmaf(bsum, x_sc * w_sc, acc);
  }
  acc = warp_sum(acc);
  __shared__ float s_red[4];
  if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    out_f32[static_cast<std::size_t>(row) * static_cast<std::size_t>(out_features) + static_cast<std::size_t>(o)] =
        tot * alpha;
  }
}

template <bool kSwiglu>
__global__ void quant_f32_to_nvfp4_swizzled_kernel(const float* __restrict__ x_or_gate,
                                                   const float* __restrict__ up_opt, std::uint8_t* __restrict__ out_fp4,
                                                   std::uint8_t* __restrict__ out_sf, int m, int k, int pad_rows,
                                                   int pad_bcols, float inv_global_scale) {
  const int blk_per_row = k >> 4;
  const std::size_t total_blks = static_cast<std::size_t>(pad_rows) * static_cast<std::size_t>(pad_bcols);
  const std::size_t bid =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x >> 4) + (threadIdx.x >> 4);
  const int lane16 = static_cast<int>(threadIdx.x & 15);
  if (bid >= total_blks) return;
  const int row = static_cast<int>(bid / static_cast<std::size_t>(pad_bcols));
  const int bcol = static_cast<int>(bid % static_cast<std::size_t>(pad_bcols));
  if (row >= m || bcol >= blk_per_row) {
    if (lane16 == 0) {
      out_sf[dev_nvfp4_sf_offset_128x4(row, bcol, blk_per_row)] = 0u;
    }
    return;
  }
  const std::size_t elem_idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(k) +
                               static_cast<std::size_t>(bcol) * 16u + static_cast<std::size_t>(lane16);
  float raw = x_or_gate[elem_idx];
  if constexpr (kSwiglu) {
    raw = dev_silu(raw) * up_opt[elem_idx];
  }
  const unsigned half_mask = 0xffffu << (threadIdx.x & 16);
  const float v = raw * inv_global_scale;
  int nonfinite = isfinite(v) ? 0 : 1;
  float amax = nonfinite ? 0.0f : fabsf(v);
  #pragma unroll
  for (int off = 8; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, off));
    nonfinite |= __shfl_xor_sync(half_mask, nonfinite, off);
  }
  // Poison UE4M3/E4M3FN block scale with 0x7f (NaN) and emit non-zero E2M1 (+1.0) on any non-finite activation
  // so downstream GEMM and fail-closed argmax always observe NaN rather than silent clipping.
  const std::uint8_t sc_u8 = nonfinite ? static_cast<std::uint8_t>(0x7fu) : dev_quantize_e4m3fn(amax * (1.0f / 6.0f));
  const float sc_val = nonfinite ? 0.0f : dev_decode_e4m3fn(sc_u8);
  const float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;
  const std::uint8_t q = nonfinite ? static_cast<std::uint8_t>(0x02u) : dev_quantize_e2m1_rn(v * inv_sc);
  const std::uint8_t q_hi = static_cast<std::uint8_t>(__shfl_down_sync(half_mask, static_cast<int>(q), 1));
  if ((lane16 & 1) == 0) {
    out_fp4[static_cast<std::size_t>(row) * static_cast<std::size_t>(k >> 1) + static_cast<std::size_t>(bcol) * 8u +
            static_cast<std::size_t>(lane16 >> 1)] = static_cast<std::uint8_t>((q & 0x0fu) | ((q_hi & 0x0fu) << 4));
  }
  if (lane16 == 0) {
    out_sf[dev_nvfp4_sf_offset_128x4(row, bcol, blk_per_row)] = sc_u8;
  }
}

__global__ void argmax_batch_f32_kernel(const float* __restrict__ logits, int batch, int vocab,
                                        std::int32_t* __restrict__ out_ids) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= batch) return;
  const float* row = logits + static_cast<std::size_t>(b) * static_cast<std::size_t>(vocab);
  float best_v = -3.402823466e+38f;
  bool has_best = false;
  int best_id = -1;
  int nonfinite = 0;
  for (int i = static_cast<int>(threadIdx.x); i < vocab; i += static_cast<int>(blockDim.x)) {
    const float v = row[i];
    if (!isfinite(v)) {
      nonfinite = 1;
    } else if (!has_best || v > best_v || (v == best_v && i < best_id)) {
      best_v = v;
      best_id = i;
      has_best = true;
    }
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    const int oid = __shfl_down_sync(0xffffffffu, best_id, off);
    const int onf = __shfl_down_sync(0xffffffffu, nonfinite, off);
    nonfinite |= onf;
    if (oid >= 0 && (!has_best || ov > best_v || (ov == best_v && oid < best_id))) {
      best_v = ov;
      best_id = oid;
      has_best = true;
    }
  }
  __shared__ float s_v[8];
  __shared__ int s_id[8];
  __shared__ int s_nf[8];
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  if (lane == 0) {
    s_v[warp] = best_v;
    s_id[warp] = best_id;
    s_nf[warp] = nonfinite;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fv = -3.402823466e+38f;
    bool fb = false;
    int fid = -1;
    int fnf = 0;
    const int nwarps = static_cast<int>(blockDim.x >> 5);
    for (int w = 0; w < nwarps; ++w) {
      fnf |= s_nf[w];
      if (s_id[w] >= 0 && (!fb || s_v[w] > fv || (s_v[w] == fv && s_id[w] < fid))) {
        fv = s_v[w];
        fid = s_id[w];
        fb = true;
      }
    }
    out_ids[b] = fnf ? -2 : fid;
  }
}

__device__ __forceinline__ float dev_softplus(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return expf(x);
  return log1pf(expf(x));
}

template <typename T>
__device__ __forceinline__ float load_act(const T* p, std::size_t idx);

template <>
__device__ __forceinline__ float load_act<float>(const float* p, std::size_t idx) {
  return p[idx];
}

template <>
__device__ __forceinline__ float load_act<std::uint16_t>(const std::uint16_t* p, std::size_t idx) {
  return dev_bf16_to_f32(p[idx]);
}

template <>
__device__ __forceinline__ float load_act<std::uint8_t>(const std::uint8_t* p, std::size_t idx) {
  return dev_decode_e4m3fn(p[idx]);
}

__device__ __forceinline__ float dev_kv_to_f32(std::uint16_t v) { return dev_bf16_to_f32(v); }
__device__ __forceinline__ float dev_kv_to_f32(std::uint8_t v) { return dev_decode_e4m3fn(v); }

template <typename KvT>
__device__ __forceinline__ KvT dev_f32_to_kv(float x);

template <>
__device__ __forceinline__ std::uint16_t dev_f32_to_kv<std::uint16_t>(float x) {
  return dev_f32_to_bf16(x);
}

template <>
__device__ __forceinline__ std::uint8_t dev_f32_to_kv<std::uint8_t>(float x) {
  return dev_quantize_e4m3fn(x);
}

template <typename T>
__device__ __forceinline__ void store_act(T* p, std::size_t idx, float v);

template <>
__device__ __forceinline__ void store_act<float>(float* p, std::size_t idx, float v) {
  p[idx] = v;
}

template <>
__device__ __forceinline__ void store_act<std::uint16_t>(std::uint16_t* p, std::size_t idx, float v) {
  p[idx] = dev_f32_to_bf16(v);
}

__global__ void f32_to_bf16_kernel(const float* src, std::uint16_t* dst, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = dev_f32_to_bf16(src[i]);
}

__global__ void bf16_to_f32_kernel(const std::uint16_t* src, float* dst, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = dev_bf16_to_f32(src[i]);
}

__global__ void f32_to_fp8_e4m3_kernel(const float* src, std::uint8_t* dst, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = dev_quantize_e4m3fn(src[i]);
}

__global__ void fp8_to_bf16_kernel(const std::uint8_t* src, std::uint16_t* dst, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = dev_f32_to_bf16(dev_decode_e4m3fn(src[i]));
}

// Per-(head, k) symmetric INT8 GDN recurrent state quantizer/dequantizer
// (credits SGLang Team's Apache-2.0 Int8CheckpointStore design: quantized once on park, dequantized once on hit).
__global__ void quant_gdn_state_f32_to_i8_kernel(const float* __restrict__ src_f32, std::int8_t* __restrict__ dst_i8,
                                                 float* __restrict__ dst_scales, int num_rows, int v_dim) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= num_rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* src = src_f32 + static_cast<std::size_t>(row) * static_cast<std::size_t>(v_dim);
  std::int8_t* dst = dst_i8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(v_dim);

  float amax = 0.0f;
  int row_nonfinite = 0;
  for (int v = tid; v < v_dim; v += static_cast<int>(blockDim.x)) {
    const float x = src[v];
    if (isfinite(x)) {
      amax = fmaxf(amax, fabsf(x));
    } else {
      row_nonfinite = 1;
    }
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
    row_nonfinite |= __shfl_down_sync(0xffffffffu, row_nonfinite, off);
  }
  __shared__ float s_max[4];
  __shared__ int s_nf[4];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) {
    s_max[warp] = amax;
    s_nf[warp] = row_nonfinite;
  }
  __syncthreads();
  if (tid == 0) {
    float fm = s_max[0];
    int nf = s_nf[0];
    const int nwarps = static_cast<int>(blockDim.x >> 5);
    for (int w = 1; w < nwarps; ++w) {
      fm = fmaxf(fm, s_max[w]);
      nf |= s_nf[w];
    }
    if (nf != 0) {
      // Fail-closed: preserve non-finite state as NaN scale rather than silently zeroing corrupt recurrent state.
      dst_scales[row] = nanf("");
      s_max[0] = 0.0f;
    } else {
      const float scale = fmaxf(fm, 1e-8f) * (1.0f / 127.0f);
      dst_scales[row] = scale;
      s_max[0] = 1.0f / scale;
    }
  }
  __syncthreads();
  const float inv_scale = s_max[0];
  for (int v = tid; v < v_dim; v += static_cast<int>(blockDim.x)) {
    const float x = src[v];
    int q = 0;
    if (inv_scale > 0.0f && isfinite(x)) {
      q = static_cast<int>(rintf(x * inv_scale));
      q = max(-127, min(127, q));
    } else if (inv_scale == 0.0f) {
      q = 1;
    }
    dst[v] = static_cast<std::int8_t>(q);
  }
}

__global__ void dequant_gdn_state_i8_to_f32_kernel(const std::int8_t* __restrict__ src_i8,
                                                   const float* __restrict__ src_scales, float* __restrict__ dst_f32,
                                                   int num_rows, int v_dim) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= num_rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float scale = src_scales[row];
  const std::int8_t* src = src_i8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(v_dim);
  float* dst = dst_f32 + static_cast<std::size_t>(row) * static_cast<std::size_t>(v_dim);
  for (int v = tid; v < v_dim; v += static_cast<int>(blockDim.x)) {
    dst[v] = static_cast<float>(src[v]) * scale;
  }
}

template <typename InIO, typename OutIO>
__global__ void nvfp4_linear_kernel(const InIO* __restrict__ x, const std::uint8_t* __restrict__ w_packed,
                                    const std::uint8_t* __restrict__ block_scales, float weight_scale_2, int m,
                                    int out_features, int in_features, OutIO* __restrict__ out) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp_in_block;
  if (row >= m || n >= out_features) return;

  const int blocks = in_features >> 4;
  const std::size_t x_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(in_features);
  const std::size_t w_base = static_cast<std::size_t>(n) * static_cast<std::size_t>(in_features >> 1);
  const std::size_t s_base = static_cast<std::size_t>(n) * static_cast<std::size_t>(blocks);

  float acc = 0.0f;
  for (int b = lane; b < blocks; b += 32) {
    const float sc = dev_decode_e4m3fn(block_scales[s_base + b]) * weight_scale_2;
    float bsum = 0.0f;
    const int k0 = b << 4;
    const int p0 = b << 3;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint8_t pb = w_packed[w_base + p0 + i];
      bsum += load_act(x, x_base + k0 + 2 * i) * dev_decode_e2m1(pb & 0x0fu);
      bsum += load_act(x, x_base + k0 + 2 * i + 1) * dev_decode_e2m1((pb >> 4) & 0x0fu);
    }
    acc += bsum * sc;
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    store_act(out, static_cast<std::size_t>(row) * static_cast<std::size_t>(out_features) + n, acc);
  }
}

template <typename ActIO>
__global__ void fp8_linear_kernel(const ActIO* __restrict__ x, const std::uint8_t* __restrict__ w_e4m3,
                                  float weight_scale, float input_scale, int m, int out_features, int in_features,
                                  ActIO* __restrict__ out) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp_in_block;
  if (row >= m || n >= out_features) return;

  const std::size_t x_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(in_features);
  const std::size_t w_base = static_cast<std::size_t>(n) * static_cast<std::size_t>(in_features);
  const bool calibrated = (input_scale > 0.0f);
  const float inv_in = calibrated ? (1.0f / input_scale) : 1.0f;

  float acc = 0.0f;
  for (int k = lane; k < in_features; k += 32) {
    float xv = load_act(x, x_base + k);
    if (calibrated) xv = dev_decode_e4m3fn(dev_quantize_e4m3fn(xv * inv_in)) * input_scale;
    acc += xv * dev_decode_e4m3fn(w_e4m3[w_base + k]);
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    store_act(out, static_cast<std::size_t>(row) * static_cast<std::size_t>(out_features) + n, acc * weight_scale);
  }
}

template <typename InIO, typename OutIO>
__global__ void bf16_linear_kernel(const InIO* __restrict__ x, const std::uint16_t* __restrict__ w_bf16, int m,
                                   int out_features, int in_features, OutIO* __restrict__ out) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp_in_block;
  if (row >= m || n >= out_features) return;

  const std::size_t x_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(in_features);
  const std::size_t w_base = static_cast<std::size_t>(n) * static_cast<std::size_t>(in_features);
  float acc = 0.0f;
  for (int k = lane; k < in_features; k += 32) {
    acc += load_act(x, x_base + k) * dev_bf16_to_f32(w_bf16[w_base + k]);
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    store_act(out, static_cast<std::size_t>(row) * static_cast<std::size_t>(out_features) + n, acc);
  }
}

template <typename ActIO>
__global__ void rmsnorm_zero_centered_kernel(const ActIO* x, const std::uint16_t* __restrict__ weight,
                                             float eps, int m, int dim, ActIO* out) {
  const int row = blockIdx.x;
  if (row >= m) return;
  const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(dim);

  float sq = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = load_act(x, base + d);
    sq += v * v;
  }
  sq = warp_sum(sq);
  __shared__ float smem[8];
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  float tot = 0.0f;
  if (threadIdx.x < 8) tot = smem[threadIdx.x];
  if (threadIdx.x < 32) {
    tot = warp_sum(tot);
    if (threadIdx.x == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];

  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float xv = load_act(x, base + d);
    const float wv = 1.0f + dev_bf16_to_f32(weight[d]);
    store_act(out, base + d, xv * inv_rms * wv);
  }
}

// Single-pass vectorized float4 + uint2 (4x BF16 weight) zero-centered RMSNorm for F32 activations.
// Requires 16B-aligned x/out, 8B-aligned weight, dim % 4 == 0, and dim <= 8192 (<= 8 float4/thread).
__global__ void rmsnorm_zero_centered_f32_vec4_kernel(const float* x, const std::uint16_t* __restrict__ weight,
                                                      float eps, int m, int dim, float* out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int vec_dim = dim >> 2;
  const std::size_t row_vec = static_cast<std::size_t>(row) * static_cast<std::size_t>(vec_dim);
  const auto* x4 = reinterpret_cast<const float4*>(x) + row_vec;
  const auto* w4 = reinterpret_cast<const uint2*>(weight);
  auto* o4 = reinterpret_cast<float4*>(out) + row_vec;

  constexpr int kMaxVec = 8;
  float4 reg[kMaxVec];
  float sq = 0.0f;
  int count = 0;
  for (int v = static_cast<int>(threadIdx.x); v < vec_dim; v += 256) {
    const float4 xv = x4[v];
    reg[count++] = xv;
    sq = fmaf(xv.x, xv.x, sq);
    sq = fmaf(xv.y, xv.y, sq);
    sq = fmaf(xv.z, xv.z, sq);
    sq = fmaf(xv.w, xv.w, sq);
  }
  sq = warp_sum(sq);
  __shared__ float smem[8];
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  float tot = 0.0f;
  if (threadIdx.x < 8) tot = smem[threadIdx.x];
  if (threadIdx.x < 32) {
    tot = warp_sum(tot);
    if (threadIdx.x == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];

  int idx = 0;
  for (int v = static_cast<int>(threadIdx.x); v < vec_dim; v += 256) {
    const float4 xv = reg[idx++];
    const uint2 wv = w4[v];
    const float w0 = 1.0f + dev_bf16_to_f32(static_cast<std::uint16_t>(wv.x & 0xffffu));
    const float w1 = 1.0f + dev_bf16_to_f32(static_cast<std::uint16_t>(wv.x >> 16));
    const float w2 = 1.0f + dev_bf16_to_f32(static_cast<std::uint16_t>(wv.y & 0xffffu));
    const float w3 = 1.0f + dev_bf16_to_f32(static_cast<std::uint16_t>(wv.y >> 16));
    o4[v] = make_float4(xv.x * inv_rms * w0, xv.y * inv_rms * w1, xv.z * inv_rms * w2, xv.w * inv_rms * w3);
  }
}

// Fused in-place hidden += residual followed by single-pass vectorized zero-centered RMSNorm into out.
// Requires 16B-aligned hidden/residual/out, 8B-aligned weight, dim % 4 == 0, dim <= 8192, and no partial overlap.
__global__ void add_residual_rmsnorm_zero_centered_f32_vec4_kernel(float* hidden,
                                                                   const float* residual,
                                                                   const std::uint16_t* __restrict__ weight,
                                                                   float eps, int m, int dim, float* out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int vec_dim = dim >> 2;
  const std::size_t row_vec = static_cast<std::size_t>(row) * static_cast<std::size_t>(vec_dim);
  auto* h4 = reinterpret_cast<float4*>(hidden) + row_vec;
  const auto* r4 = reinterpret_cast<const float4*>(residual) + row_vec;
  const auto* w4 = reinterpret_cast<const uint2*>(weight);
  auto* o4 = reinterpret_cast<float4*>(out) + row_vec;

  constexpr int kMaxVec = 8;
  float4 reg[kMaxVec];
  float sq = 0.0f;
  int count = 0;
  for (int v = static_cast<int>(threadIdx.x); v < vec_dim; v += 256) {
    float4 hv = h4[v];
    const float4 rv = r4[v];
    hv.x += rv.x;
    hv.y += rv.y;
    hv.z += rv.z;
    hv.w += rv.w;
    h4[v] = hv;
    reg[count++] = hv;
    sq = fmaf(hv.x, hv.x, sq);
    sq = fmaf(hv.y, hv.y, sq);
    sq = fmaf(hv.z, hv.z, sq);
    sq = fmaf(hv.w, hv.w, sq);
  }
  sq = warp_sum(sq);
  __shared__ float smem[8];
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  float tot = 0.0f;
  if (threadIdx.x < 8) tot = smem[threadIdx.x];
  if (threadIdx.x < 32) {
    tot = warp_sum(tot);
    if (threadIdx.x == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];

  int idx = 0;
  for (int v = static_cast<int>(threadIdx.x); v < vec_dim; v += 256) {
    const float4 hv = reg[idx++];
    const uint2 wv = w4[v];
    const float w0 = 1.0f + dev_bf16_to_f32(static_cast<std::uint16_t>(wv.x & 0xffffu));
    const float w1 = 1.0f + dev_bf16_to_f32(static_cast<std::uint16_t>(wv.x >> 16));
    const float w2 = 1.0f + dev_bf16_to_f32(static_cast<std::uint16_t>(wv.y & 0xffffu));
    const float w3 = 1.0f + dev_bf16_to_f32(static_cast<std::uint16_t>(wv.y >> 16));
    o4[v] = make_float4(hv.x * inv_rms * w0, hv.y * inv_rms * w1, hv.z * inv_rms * w2, hv.w * inv_rms * w3);
  }
}

template <typename ActIO>
__global__ void rmsnorm_gated_silu_kernel(const ActIO* __restrict__ x, const ActIO* __restrict__ gate_z,
                                          const float* __restrict__ weight, float eps, int m, int dim,
                                          ActIO* __restrict__ out) {
  const int row = blockIdx.x;
  if (row >= m) return;
  const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(dim);

  float sq = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = load_act(x, base + d);
    sq += v * v;
  }
  sq = warp_sum(sq);
  __shared__ float smem[8];
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  float tot = 0.0f;
  if (threadIdx.x < 8) tot = smem[threadIdx.x];
  if (threadIdx.x < 32) {
    tot = warp_sum(tot);
    if (threadIdx.x == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];

  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float xv = load_act(x, base + d);
    const float zv = load_act(gate_z, base + d);
    store_act(out, base + d, weight[d] * (xv * inv_rms) * dev_silu(zv));
  }
}

__device__ __forceinline__ void dev_rope_neox_cos_sin_fp64(std::int64_t pos, int j, int rotary_dim, float rope_theta,
                                                           float& out_c, float& out_s) {
  constexpr double kTwoPi = 6.283185307179586476925286766559005768;
  const double exponent = -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim);
  const double raw = static_cast<double>(pos) * pow(static_cast<double>(rope_theta), exponent);
  const double angle = fmod(raw, kTwoPi);
  double sd = 0.0, cd = 0.0;
  sincos(angle, &sd, &cd);
  out_c = static_cast<float>(cd);
  out_s = static_cast<float>(sd);
}

template <typename ActIO>
__global__ void partial_rope_neox_kernel(ActIO* __restrict__ qk, int m, int num_heads, int head_dim, int rotary_dim,
                                         std::int64_t pos_offset, float rope_theta) {
  const int half = rotary_dim >> 1;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (row >= m || tid >= num_heads * half) return;

  const int h = tid / half;
  const int j = tid % half;
  const std::size_t off = (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_heads) + h) *
                          static_cast<std::size_t>(head_dim);

  float c = 1.0f, s = 0.0f;
  dev_rope_neox_cos_sin_fp64(pos_offset + static_cast<std::int64_t>(row), j, rotary_dim, rope_theta, c, s);

  const float x0 = load_act(qk, off + j);
  const float x1 = load_act(qk, off + j + half);
  store_act(qk, off + j, x0 * c - x1 * s);
  store_act(qk, off + j + half, x1 * c + x0 * s);
}

constexpr int kMaxGridDimY = 65535;

template <typename KvT>
__global__ void unrotate_k_to_f32_kernel(const KvT* __restrict__ k_cache,
                                         const std::int64_t* __restrict__ old_rope_pos, int slot_begin, int count,
                                         int num_kv_heads, int head_dim, int rotary_dim, float rope_theta,
                                         float* __restrict__ out_f32) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int kv_stride = num_kv_heads * head_dim;
  if (tid >= kv_stride) return;

  const int h = tid / head_dim;
  const int d = tid % head_dim;
  const int half = rotary_dim >> 1;
  const int j = (d < half) ? d : (d - half);
  for (int row = static_cast<int>(blockIdx.y); row < count; row += static_cast<int>(gridDim.y)) {
    const std::size_t src_base = (static_cast<std::size_t>(slot_begin + row) * static_cast<std::size_t>(num_kv_heads) +
                                  static_cast<std::size_t>(h)) *
                                 static_cast<std::size_t>(head_dim);
    const std::size_t dst_base = (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_kv_heads) +
                                  static_cast<std::size_t>(h)) *
                                 static_cast<std::size_t>(head_dim);

    if (d >= rotary_dim) {
      out_f32[dst_base + d] = dev_kv_to_f32(k_cache[src_base + d]);
      continue;
    }
    const float x0 = dev_kv_to_f32(k_cache[src_base + j]);
    const float x1 = dev_kv_to_f32(k_cache[src_base + j + half]);
    float c = 1.0f, s = 0.0f;
    dev_rope_neox_cos_sin_fp64(old_rope_pos[row], j, rotary_dim, rope_theta, c, s);
    // Inverse rotation by -pos: c' = c, s' = -s.
    out_f32[dst_base + d] = (d < half) ? __fadd_rn(__fmul_rn(x0, c), __fmul_rn(x1, s)) : __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
  }
}

template <typename KvT>
__global__ void rerotate_copy_k_kernel(const KvT* __restrict__ src_k_cache,
                                       const int* __restrict__ src_slots,
                                       const std::int64_t* __restrict__ delta_pos, int count, int num_kv_heads,
                                       int head_dim, int rotary_dim, float rope_theta,
                                       KvT* __restrict__ dst_k_cache) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int kv_stride = num_kv_heads * head_dim;
  if (tid >= kv_stride) return;

  const int h = tid / head_dim;
  const int d = tid % head_dim;
  const int half = rotary_dim >> 1;
  const int j = (d < half) ? d : (d - half);
  for (int row = static_cast<int>(blockIdx.y); row < count; row += static_cast<int>(gridDim.y)) {
    const int src_slot = src_slots[row];
    const std::int64_t delta = delta_pos[row];
    const std::size_t src_base = (static_cast<std::size_t>(src_slot) * static_cast<std::size_t>(num_kv_heads) +
                                  static_cast<std::size_t>(h)) *
                                 static_cast<std::size_t>(head_dim);
    const std::size_t dst_base = (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_kv_heads) +
                                  static_cast<std::size_t>(h)) *
                                 static_cast<std::size_t>(head_dim);

    if (delta == 0 || d >= rotary_dim) {
      dst_k_cache[dst_base + d] = src_k_cache[src_base + d];
      continue;
    }
    const float x0 = dev_kv_to_f32(src_k_cache[src_base + j]);
    const float x1 = dev_kv_to_f32(src_k_cache[src_base + j + half]);
    float c = 1.0f, s = 0.0f;
    dev_rope_neox_cos_sin_fp64(delta, j, rotary_dim, rope_theta, c, s);
    const float out_v = (d < half) ? __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s)) : __fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
    dst_k_cache[dst_base + d] = dev_f32_to_kv<KvT>(out_v);
  }
}

template <typename KvT>
__global__ void rotate_f32_to_kv_kernel(const float* __restrict__ k_pre_rope_f32, const float* __restrict__ v_f32,
                                        const std::int64_t* __restrict__ target_rope_pos, int count,
                                        int num_kv_heads, int head_dim, int rotary_dim, float rope_theta,
                                        KvT* __restrict__ k_dst,
                                        KvT* __restrict__ v_dst) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int kv_stride = num_kv_heads * head_dim;
  if (tid >= kv_stride) return;

  const int h = tid / head_dim;
  const int d = tid % head_dim;
  const int half = rotary_dim >> 1;
  const int j = (d < half) ? d : (d - half);
  for (int row = static_cast<int>(blockIdx.y); row < count; row += static_cast<int>(gridDim.y)) {
    const std::size_t base = (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_kv_heads) +
                              static_cast<std::size_t>(h)) *
                             static_cast<std::size_t>(head_dim);
    v_dst[base + d] = dev_f32_to_kv<KvT>(v_f32[base + d]);

    if (d >= rotary_dim) {
      k_dst[base + d] = dev_f32_to_kv<KvT>(k_pre_rope_f32[base + d]);
      continue;
    }
    const float x0 = k_pre_rope_f32[base + j];
    const float x1 = k_pre_rope_f32[base + j + half];
    float c = 1.0f, s = 0.0f;
    dev_rope_neox_cos_sin_fp64(target_rope_pos[row], j, rotary_dim, rope_theta, c, s);
    const float out_v = (d < half) ? __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s))
                                   : __fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
    k_dst[base + d] = dev_f32_to_kv<KvT>(out_v);
  }
}

template <typename ActIO>
__global__ void causal_conv1d_silu_prefill_kernel(const ActIO* __restrict__ x_seq,
                                                  const float* __restrict__ conv_weight, int seq_len, int conv_dim,
                                                  int kernel_size, float* __restrict__ conv_state,
                                                  ActIO* __restrict__ out_seq) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;

  float st[8]{};
  float w[8]{};
  const int base = c * kernel_size;
  for (int k = 0; k < kernel_size; ++k) {
    st[k] = conv_state[base + k];
    w[k] = conv_weight[base + k];
  }
  for (int t = 0; t < seq_len; ++t) {
    for (int k = 0; k + 1 < kernel_size; ++k) st[k] = st[k + 1];
    st[kernel_size - 1] = load_act(x_seq, static_cast<std::size_t>(t) * static_cast<std::size_t>(conv_dim) + c);
    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) acc += st[k] * w[k];
    store_act(out_seq, static_cast<std::size_t>(t) * static_cast<std::size_t>(conv_dim) + c, dev_silu(acc));
  }
  for (int k = 0; k < kernel_size; ++k) conv_state[base + k] = st[k];
}

template <typename ActIO>
__global__ void causal_conv1d_silu_prefill_2d_kernel(const ActIO* __restrict__ x_seq,
                                                     const float* __restrict__ conv_weight,
                                                     const float* __restrict__ conv_state_in, int seq_len, int conv_dim,
                                                     int kernel_size, ActIO* __restrict__ out_seq) {
  constexpr int kTileT = 16;
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (c >= conv_dim) return;
  float w[8]{};
  const int base = c * kernel_size;
  for (int k = 0; k < kernel_size; ++k) {
    w[k] = conv_weight[base + k];
  }
  const int tile_stride = static_cast<int>(gridDim.y) * kTileT;
  for (int t0 = static_cast<int>(blockIdx.y) * kTileT; t0 < seq_len; t0 += tile_stride) {
    const int t_end = min(seq_len, t0 + kTileT);
    float st[8]{};
    for (int k = 1; k < kernel_size; ++k) {
      const int src_t = t0 - kernel_size + k;
      if (src_t < 0) {
        st[k] = conv_state_in[base + kernel_size + src_t];
      } else {
        st[k] = load_act(x_seq, static_cast<std::size_t>(src_t) * static_cast<std::size_t>(conv_dim) + c);
      }
    }
    for (int t = t0; t < t_end; ++t) {
      for (int k = 0; k + 1 < kernel_size; ++k) st[k] = st[k + 1];
      st[kernel_size - 1] = load_act(x_seq, static_cast<std::size_t>(t) * static_cast<std::size_t>(conv_dim) + c);
      float acc = 0.0f;
      for (int k = 0; k < kernel_size; ++k) acc += st[k] * w[k];
      store_act(out_seq, static_cast<std::size_t>(t) * static_cast<std::size_t>(conv_dim) + c, dev_silu(acc));
    }
  }
}

template <typename ActIO>
__global__ void causal_conv1d_update_state_kernel(const ActIO* __restrict__ x_seq, int seq_len, int conv_dim,
                                                  int kernel_size, float* __restrict__ conv_state) {
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (c >= conv_dim) return;
  const int base = c * kernel_size;
  float st_new[8]{};
  for (int k = 0; k < kernel_size; ++k) {
    const int src_t = seq_len - kernel_size + k;
    if (src_t < 0) {
      st_new[k] = conv_state[base + kernel_size + src_t];
    } else {
      st_new[k] = load_act(x_seq, static_cast<std::size_t>(src_t) * static_cast<std::size_t>(conv_dim) + c);
    }
  }
  for (int k = 0; k < kernel_size; ++k) conv_state[base + k] = st_new[k];
}

template <typename ActIO>
__global__ void gdn_normalize_qk_kernel(const ActIO* __restrict__ q_seq, const ActIO* __restrict__ k_seq, int seq_len,
                                        int num_k_heads, int k_dim, float* __restrict__ q_norm,
                                        float* __restrict__ k_norm) {
  const int kh = blockIdx.x;
  const int t = blockIdx.y;
  if (t >= seq_len || kh >= num_k_heads) return;

  const std::size_t base =
      (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_k_heads) + kh) * static_cast<std::size_t>(k_dim);
  float qsq = 0.0f, ksq = 0.0f;
  for (int d = threadIdx.x; d < k_dim; d += blockDim.x) {
    const float qv = load_act(q_seq, base + d);
    const float kv = load_act(k_seq, base + d);
    qsq += qv * qv;
    ksq += kv * kv;
  }
  qsq = warp_sum(qsq);
  ksq = warp_sum(ksq);
  __shared__ float rq[4], rk[4];
  if ((threadIdx.x & 31) == 0) {
    rq[threadIdx.x >> 5] = qsq;
    rk[threadIdx.x >> 5] = ksq;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float qt = 0.0f, kt = 0.0f;
    const int wcount = blockDim.x >> 5;
    for (int i = 0; i < wcount; ++i) {
      qt += rq[i];
      kt += rk[i];
    }
    rq[0] = rsqrtf(qt + 1e-6f) * rsqrtf(static_cast<float>(k_dim));
    rk[0] = rsqrtf(kt + 1e-6f);
  }
  __syncthreads();
  const float q_inv = rq[0];
  const float k_inv = rk[0];
  for (int d = threadIdx.x; d < k_dim; d += blockDim.x) {
    q_norm[base + d] = load_act(q_seq, base + d) * q_inv;
    k_norm[base + d] = load_act(k_seq, base + d) * k_inv;
  }
}

template <typename ActIO>
__global__ void gdn_recurrent_step_exact_kernel(const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                                const ActIO* __restrict__ v_vheads, const ActIO* __restrict__ z_vheads,
                                                const ActIO* __restrict__ a_vheads, const ActIO* __restrict__ b_vheads,
                                                const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                const float* __restrict__ norm_weight, float rms_eps, int num_k_heads,
                                                int num_v_heads, int k_dim, int v_dim,
                                                float* __restrict__ recurrent_state, ActIO* __restrict__ out_vdim) {
  const int vh = blockIdx.x;
  if (vh >= num_v_heads) return;
  const int repeat_factor = num_v_heads / num_k_heads;
  const int kh = vh / repeat_factor;

  __shared__ float sqh[256];
  __shared__ float skh[256];
  __shared__ float s_core[512];
  __shared__ float s_red[8];

  const float* qh_g = q_norm + static_cast<std::size_t>(kh * k_dim);
  const float* kh_g = k_norm + static_cast<std::size_t>(kh * k_dim);
  for (int d = threadIdx.x; d < k_dim; d += blockDim.x) {
    sqh[d] = qh_g[d];
    skh[d] = kh_g[d];
  }
  __syncthreads();

  const float beta = 1.0f / (1.0f + expf(-load_act(b_vheads, vh)));
  const float g = -expf(a_log[vh]) * dev_softplus(load_act(a_vheads, vh) + dt_bias[vh]);
  const float decay = expf(g);

  float* state = recurrent_state + static_cast<std::size_t>(vh) * static_cast<std::size_t>(k_dim) *
                                       static_cast<std::size_t>(v_dim);
  const std::size_t v_off = static_cast<std::size_t>(vh * v_dim);

  float sq_sum = 0.0f;
  for (int vd = threadIdx.x; vd < v_dim; vd += blockDim.x) {
    float kv_mem = 0.0f;
    for (int kd = 0; kd < k_dim; ++kd) {
      kv_mem += (state[static_cast<std::size_t>(kd) * static_cast<std::size_t>(v_dim) + vd] * decay) * skh[kd];
    }
    const float delta = (load_act(v_vheads, v_off + vd) - kv_mem) * beta;
    float core_vd = 0.0f;
    for (int kd = 0; kd < k_dim; ++kd) {
      const std::size_t idx = static_cast<std::size_t>(kd) * static_cast<std::size_t>(v_dim) + vd;
      const float ns = state[idx] * decay + skh[kd] * delta;
      state[idx] = ns;
      core_vd += ns * sqh[kd];
    }
    s_core[vd] = core_vd;
    sq_sum += core_vd * core_vd;
  }

  sq_sum = warp_sum(sq_sum);
  if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq_sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.0f;
    const int wcount = blockDim.x >> 5;
    for (int i = 0; i < wcount; ++i) tot += s_red[i];
    s_red[0] = rsqrtf(tot / static_cast<float>(v_dim) + rms_eps);
  }
  __syncthreads();

  const float inv_rms = s_red[0];
  for (int vd = threadIdx.x; vd < v_dim; vd += blockDim.x) {
    const float zv = load_act(z_vheads, v_off + vd);
    store_act(out_vdim, v_off + vd, norm_weight[vd] * (s_core[vd] * inv_rms) * dev_silu(zv));
  }
}

template <typename ActIO>
__global__ void gdn_chunk_prefill_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                                         const ActIO* __restrict__ v_seq, const ActIO* __restrict__ z_seq,
                                         const ActIO* __restrict__ a_seq, const ActIO* __restrict__ b_seq,
                                         const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                         const float* __restrict__ norm_weight, float rms_eps, int seq_len,
                                         int chunk_size, int num_k_heads, int num_v_heads, int k_dim, int v_dim,
                                         float* __restrict__ recurrent_state, float* __restrict__ w_mat_ws,
                                         float* __restrict__ v_new_ws, ActIO* __restrict__ out_seq) {
  const int vh = blockIdx.x;
  if (vh >= num_v_heads) return;
  const int repeat_factor = num_v_heads / num_k_heads;
  const int kh = vh / repeat_factor;
  const int k_stride = num_k_heads * k_dim;
  const int v_stride = num_v_heads * v_dim;

  float* state = recurrent_state + static_cast<std::size_t>(vh) * static_cast<std::size_t>(k_dim) *
                                       static_cast<std::size_t>(v_dim);
  float* w_mat = w_mat_ws + static_cast<std::size_t>(vh) * static_cast<std::size_t>(chunk_size) *
                                static_cast<std::size_t>(k_dim);
  float* v_new = v_new_ws + static_cast<std::size_t>(vh) * static_cast<std::size_t>(chunk_size) *
                                static_cast<std::size_t>(v_dim);

  __shared__ float g_cum[64];
  __shared__ float beta[64];
  __shared__ float coeffs[64];
  __shared__ float k_row[256];
  __shared__ float v_core[512];
  __shared__ float s_red[8];

  const float exp_alog = expf(a_log[vh]);
  const float bias = dt_bias[vh];

  for (int c0 = 0; c0 < seq_len; c0 += chunk_size) {
    const int L = min(chunk_size, seq_len - c0);

    // 1. Precompute g_cum and beta on thread 0 (L <= 64).
    if (threadIdx.x == 0) {
      float run_g = 0.0f;
      for (int i = 0; i < L; ++i) {
        const int t = c0 + i;
        const float av = load_act(a_seq, static_cast<std::size_t>(t * num_v_heads + vh));
        const float bv = load_act(b_seq, static_cast<std::size_t>(t * num_v_heads + vh));
        run_g += -exp_alog * dev_softplus(av + bias);
        g_cum[i] = run_g;
        beta[i] = 1.0f / (1.0f + expf(-bv));
      }
    }
    __syncthreads();

    // 2. Initialize v_corr -> v_new and k_w -> w_mat, then solve WY lower triangular system.
    for (int i = 0; i < L; ++i) {
      const int ti = c0 + i;
      const float bi = beta[i];
      const float kg_scale = expf(g_cum[i]) * bi;
      const float* ki_g = kn + static_cast<std::size_t>(ti) * k_stride + static_cast<std::size_t>(kh * k_dim);
      const std::size_t vi_off = static_cast<std::size_t>(ti) * v_stride + static_cast<std::size_t>(vh * v_dim);

      for (int vd = threadIdx.x; vd < v_dim; vd += blockDim.x) {
        v_new[i * v_dim + vd] = load_act(v_seq, vi_off + vd) * bi;
      }
      for (int kd = threadIdx.x; kd < k_dim; kd += blockDim.x) {
        const float kv = ki_g[kd];
        k_row[kd] = kv;
        w_mat[i * k_dim + kd] = kv * kg_scale;
      }
      __syncthreads();

      for (int j = 0; j < i; ++j) {
        const int tj = c0 + j;
        const float* kj_g = kn + static_cast<std::size_t>(tj) * k_stride + static_cast<std::size_t>(kh * k_dim);
        float dot_k = 0.0f;
        for (int kd = threadIdx.x; kd < k_dim; kd += blockDim.x) dot_k += k_row[kd] * kj_g[kd];
        dot_k = warp_sum(dot_k);
        if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = dot_k;
        __syncthreads();
        if (threadIdx.x == 0) {
          float tot = 0.0f;
          const int wc = blockDim.x >> 5;
          for (int w = 0; w < wc; ++w) tot += s_red[w];
          s_red[0] = tot * expf(g_cum[i] - g_cum[j]) * bi;
        }
        __syncthreads();
        const float coeff = s_red[0];
        for (int vd = threadIdx.x; vd < v_dim; vd += blockDim.x) {
          v_new[i * v_dim + vd] -= coeff * v_new[j * v_dim + vd];
        }
        for (int kd = threadIdx.x; kd < k_dim; kd += blockDim.x) {
          w_mat[i * k_dim + kd] -= coeff * w_mat[j * k_dim + kd];
        }
        __syncthreads();
      }
    }

    // 3. Subtract w_mat @ state from v_new (tiles of 8 rows keep register count low).
    for (int i0 = 0; i0 < L; i0 += 8) {
      const int ir = min(8, L - i0);
      for (int vd = threadIdx.x; vd < v_dim; vd += blockDim.x) {
        float ws[8]{};
        for (int kd = 0; kd < k_dim; ++kd) {
          const float st_v = state[static_cast<std::size_t>(kd) * static_cast<std::size_t>(v_dim) + vd];
          for (int r = 0; r < ir; ++r) {
            ws[r] += w_mat[(i0 + r) * k_dim + kd] * st_v;
          }
        }
        for (int r = 0; r < ir; ++r) {
          v_new[(i0 + r) * v_dim + vd] -= ws[r];
        }
      }
    }
    __syncthreads();

    // 4. Causal core output + gated RMSNorm for each token in chunk.
    for (int i = 0; i < L; ++i) {
      const int ti = c0 + i;
      const float* qi_g = qn + static_cast<std::size_t>(ti) * k_stride + static_cast<std::size_t>(kh * k_dim);
      for (int kd = threadIdx.x; kd < k_dim; kd += blockDim.x) k_row[kd] = qi_g[kd];
      __syncthreads();

      for (int j = 0; j <= i; ++j) {
        const int tj = c0 + j;
        const float* kj_g = kn + static_cast<std::size_t>(tj) * k_stride + static_cast<std::size_t>(kh * k_dim);
        float qk = 0.0f;
        for (int kd = threadIdx.x; kd < k_dim; kd += blockDim.x) qk += k_row[kd] * kj_g[kd];
        qk = warp_sum(qk);
        if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = qk;
        __syncthreads();
        if (threadIdx.x == 0) {
          float tot = 0.0f;
          const int wc = blockDim.x >> 5;
          for (int w = 0; w < wc; ++w) tot += s_red[w];
          coeffs[j] = tot * expf(g_cum[i] - g_cum[j]);
        }
        __syncthreads();
      }

      const float g_i_exp = expf(g_cum[i]);
      float sq = 0.0f;
      for (int vd = threadIdx.x; vd < v_dim; vd += blockDim.x) {
        float inter = 0.0f;
        for (int kd = 0; kd < k_dim; ++kd) {
          inter += k_row[kd] * state[static_cast<std::size_t>(kd) * static_cast<std::size_t>(v_dim) + vd];
        }
        float intra = 0.0f;
        for (int j = 0; j <= i; ++j) {
          intra += coeffs[j] * v_new[j * v_dim + vd];
        }
        const float cv = inter * g_i_exp + intra;
        v_core[vd] = cv;
        sq += cv * cv;
      }
      sq = warp_sum(sq);
      if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq;
      __syncthreads();
      if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int wc = blockDim.x >> 5;
        for (int w = 0; w < wc; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / static_cast<float>(v_dim) + rms_eps);
      }
      __syncthreads();

      const float inv_rms = s_red[0];
      const std::size_t out_off = static_cast<std::size_t>(ti) * v_stride + static_cast<std::size_t>(vh * v_dim);
      for (int vd = threadIdx.x; vd < v_dim; vd += blockDim.x) {
        const float zv = load_act(z_seq, out_off + vd);
        store_act(out_seq, out_off + vd, norm_weight[vd] * (v_core[vd] * inv_rms) * dev_silu(zv));
      }
      __syncthreads();
    }

    // 5. Inter-chunk recurrent state update: state = state * exp(g_cum[L-1]) + sum_i k[i]*exp(g_end - g_i)*v_new[i]
    if (threadIdx.x < static_cast<unsigned>(L)) {
      coeffs[threadIdx.x] = expf(g_cum[L - 1] - g_cum[threadIdx.x]);
    }
    const float end_decay = expf(g_cum[L - 1]);
    __syncthreads();

    for (int vd = threadIdx.x; vd < v_dim; vd += blockDim.x) {
      for (int kd = 0; kd < k_dim; ++kd) {
        const std::size_t sidx = static_cast<std::size_t>(kd) * static_cast<std::size_t>(v_dim) + vd;
        float acc = state[sidx] * end_decay;
        for (int i = 0; i < L; ++i) {
          const float* ki_g = kn + static_cast<std::size_t>(c0 + i) * k_stride + static_cast<std::size_t>(kh * k_dim);
          acc += ki_g[kd] * coeffs[i] * v_new[i * v_dim + vd];
        }
        state[sidx] = acc;
      }
    }
    __syncthreads();
  }
}

template <typename ActIO>
__global__ void split_q_gate_kernel(const ActIO* __restrict__ q_with_gate, ActIO* __restrict__ q_out,
                                    ActIO* __restrict__ gate_out, int seq_len, int num_heads, int head_dim) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  const int total = num_heads * head_dim;
  if (row >= seq_len || tid >= total) return;
  const int h = tid / head_dim;
  const int d = tid % head_dim;
  const std::size_t src_base =
      (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_heads) + h) * static_cast<std::size_t>(2 * head_dim);
  const std::size_t dst_idx =
      static_cast<std::size_t>(row) * static_cast<std::size_t>(total) + static_cast<std::size_t>(tid);
  q_out[dst_idx] = q_with_gate[src_base + d];
  gate_out[dst_idx] = q_with_gate[src_base + head_dim + d];
}

template <typename ActIO, typename KvIO = ActIO>
__global__ void causal_gqa_gated_attn_kernel(const ActIO* __restrict__ q, const ActIO* __restrict__ gate,
                                             const KvIO* __restrict__ k_cache, const KvIO* __restrict__ v_cache,
                                             int seq_len, int pos_offset, int num_heads, int num_kv_heads,
                                             int head_dim, ActIO* __restrict__ out_attn) {
  const int h = blockIdx.x;
  const int row = blockIdx.y;
  if (h >= num_heads || row >= seq_len) return;

  const int d = threadIdx.x;
  const int group = num_heads / num_kv_heads;
  const int kvh = h / group;
  const int kv_stride = num_kv_heads * head_dim;
  const int query_pos = pos_offset + row;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  const std::size_t q_base =
      (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_heads) + h) * static_cast<std::size_t>(head_dim);
  // Pre-scale Q by 1/sqrt(head_dim) to match batched decode scaling order on finite large-K inputs.
  const float qd = (d < head_dim) ? (load_act(q, q_base + d) * scale) : 0.0f;

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float o_d = 0.0f;
  __shared__ float s_red[8];
  __shared__ float s_score;

  for (int t = 0; t <= query_pos; ++t) {
    const std::size_t k_off =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_stride) + static_cast<std::size_t>(kvh * head_dim);
    float prod = (d < head_dim) ? (qd * load_act(k_cache, k_off + d)) : 0.0f;
    prod = warp_sum(prod);
    if ((d & 31) == 0) s_red[d >> 5] = prod;
    __syncthreads();
    if (d == 0) {
      float tot = 0.0f;
      const int wc = blockDim.x >> 5;
      for (int w = 0; w < wc; ++w) tot += s_red[w];
      s_score = tot;
    }
    __syncthreads();

    const float score = s_score;
    const float m_new = (t == 0) ? score : ((isnan(m_i) || isnan(score)) ? NAN : fmaxf(m_i, score));
    const float alpha = (t == 0) ? 0.0f : ((m_i == m_new) ? 1.0f : expf(m_i - m_new));
    const float p = (score == m_new) ? 1.0f : expf(score - m_new);
    l_i = l_i * alpha + p;
    if (d < head_dim) {
      o_d = o_d * alpha + p * load_act(v_cache, k_off + d);
    }
    m_i = m_new;
    __syncthreads();
  }

  if (d < head_dim) {
    const float gv = 1.0f / (1.0f + expf(-load_act(gate, q_base + d)));
    store_act(out_attn, q_base + d, (o_d / l_i) * gv);
  }
}

// Fast canonical-64 GQA gated attention for head_dim=256 with BF16 KV cache (#883).
// Both decode (split-KV across 64-key blocks + combine) and prefill (SMEM-tiled across 16-key
// sub-tiles grouped into identical 64-key blocks) execute the exact same per-block FP32 reduction
// and ascending block combine, guaranteeing bit-exact (0 ULP) invariance across M=1 and M>1.
constexpr int kQwenAttnBlockK = 64;
constexpr int kQwenAttnHeadDim = 256;
constexpr int kQwenAttnPartStride = kQwenAttnHeadDim + 4;  // o[256], m, l, pad[2] (16-byte aligned for float4)
static_assert(static_cast<std::size_t>(kQwenAttnPartStride) == kQwen38DecodeBatchPartStride);

__device__ __forceinline__ void unpack_bf16x8_u4(uint4 raw, float (&dst)[8]) {
  dst[0] = dev_bf16_to_f32(static_cast<std::uint16_t>(raw.x & 0xffffu));
  dst[1] = dev_bf16_to_f32(static_cast<std::uint16_t>(raw.x >> 16));
  dst[2] = dev_bf16_to_f32(static_cast<std::uint16_t>(raw.y & 0xffffu));
  dst[3] = dev_bf16_to_f32(static_cast<std::uint16_t>(raw.y >> 16));
  dst[4] = dev_bf16_to_f32(static_cast<std::uint16_t>(raw.z & 0xffffu));
  dst[5] = dev_bf16_to_f32(static_cast<std::uint16_t>(raw.z >> 16));
  dst[6] = dev_bf16_to_f32(static_cast<std::uint16_t>(raw.w & 0xffffu));
  dst[7] = dev_bf16_to_f32(static_cast<std::uint16_t>(raw.w >> 16));
}

__device__ __forceinline__ void unpack_fp8x8_u2(uint2 raw, float (&dst)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  auto dec2 = [](std::uint16_t pair16, float& a, float& b) {
    std::uint32_t h2 = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair16));
    const __half2 hh = __halves2half2(__ushort_as_half(static_cast<unsigned short>(h2 & 0xffffu)),
                                      __ushort_as_half(static_cast<unsigned short>(h2 >> 16)));
    const float2 ff = __half22float2(hh);
    a = ff.x;
    b = ff.y;
  };
  dec2(static_cast<std::uint16_t>(raw.x & 0xffffu), dst[0], dst[1]);
  dec2(static_cast<std::uint16_t>(raw.x >> 16), dst[2], dst[3]);
  dec2(static_cast<std::uint16_t>(raw.y & 0xffffu), dst[4], dst[5]);
  dec2(static_cast<std::uint16_t>(raw.y >> 16), dst[6], dst[7]);
#else
  dst[0] = dev_decode_e4m3fn(static_cast<std::uint8_t>(raw.x & 0xffu));
  dst[1] = dev_decode_e4m3fn(static_cast<std::uint8_t>((raw.x >> 8) & 0xffu));
  dst[2] = dev_decode_e4m3fn(static_cast<std::uint8_t>((raw.x >> 16) & 0xffu));
  dst[3] = dev_decode_e4m3fn(static_cast<std::uint8_t>((raw.x >> 24) & 0xffu));
  dst[4] = dev_decode_e4m3fn(static_cast<std::uint8_t>(raw.y & 0xffu));
  dst[5] = dev_decode_e4m3fn(static_cast<std::uint8_t>((raw.y >> 8) & 0xffu));
  dst[6] = dev_decode_e4m3fn(static_cast<std::uint8_t>((raw.y >> 16) & 0xffu));
  dst[7] = dev_decode_e4m3fn(static_cast<std::uint8_t>((raw.y >> 24) & 0xffu));
#endif
}

__device__ __forceinline__ uint4 ldg_raw_kv8(const std::uint16_t* ptr) {
  return __ldg(reinterpret_cast<const uint4*>(ptr));
}

__device__ __forceinline__ uint2 ldg_raw_kv8(const std::uint8_t* ptr) {
  return __ldg(reinterpret_cast<const uint2*>(ptr));
}

__device__ __forceinline__ void unpack_raw_kv8(uint4 raw, float (&dst)[8]) { unpack_bf16x8_u4(raw, dst); }

__device__ __forceinline__ void unpack_raw_kv8(uint2 raw, float (&dst)[8]) { unpack_fp8x8_u2(raw, dst); }

__device__ __forceinline__ void load_kv8_to_f32(const std::uint16_t* ptr, float (&dst)[8]) {
  unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(ptr)), dst);
}

__device__ __forceinline__ void load_kv8_to_f32(const std::uint8_t* ptr, float (&dst)[8]) {
  unpack_fp8x8_u2(__ldg(reinterpret_cast<const uint2*>(ptr)), dst);
}

__device__ __forceinline__ void load_kv8_smem_to_f32(const std::uint16_t* ptr, float (&dst)[8]) {
  unpack_bf16x8_u4(*reinterpret_cast<const uint4*>(ptr), dst);
}

__device__ __forceinline__ void load_kv8_smem_to_f32(const std::uint8_t* ptr, float (&dst)[8]) {
  unpack_fp8x8_u2(*reinterpret_cast<const uint2*>(ptr), dst);
}

__device__ __forceinline__ void load_f32x8(const float* ptr, float (&dst)[8]) {
  const float4 a = *reinterpret_cast<const float4*>(ptr);
  const float4 b = *reinterpret_cast<const float4*>(ptr + 4);
  dst[0] = a.x;
  dst[1] = a.y;
  dst[2] = a.z;
  dst[3] = a.w;
  dst[4] = b.x;
  dst[5] = b.y;
  dst[6] = b.z;
  dst[7] = b.w;
}

__device__ __forceinline__ void store_f32x8(float* ptr, const float (&src)[8]) {
  *reinterpret_cast<float4*>(ptr) = make_float4(src[0], src[1], src[2], src[3]);
  *reinterpret_cast<float4*>(ptr + 4) = make_float4(src[4], src[5], src[6], src[7]);
}

__device__ __forceinline__ float warp_dot_8_scaled(const float (&q)[8], const float (&k)[8], float scale) {
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) acc = fmaf(q[j], k[j], acc);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  return acc * scale;
}

__device__ __forceinline__ float warp_dot_8(const float (&q)[8], const float (&k)[8]) {
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) acc = fmaf(q[j], k[j], acc);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  return acc;
}

template <int G_PER_WARP, int WARPS_PER_KV, typename KvT = std::uint16_t>
__global__ void qwen38_gqa_attn_decode_blk64_kernel(const float* __restrict__ q_row,
                                                    const float* __restrict__ gate_row,
                                                    const KvT* __restrict__ k_cache,
                                                    const KvT* __restrict__ v_cache, int kv_len,
                                                    int num_blocks, int num_kv_heads,
                                                    float* __restrict__ split_scratch,
                                                    float* __restrict__ out_row) {
  const int blk = blockIdx.x;
  const int kvh = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (blk >= num_blocks || kvh >= num_kv_heads || warp >= WARPS_PER_KV) return;

  constexpr int kGroup = G_PER_WARP * WARPS_PER_KV;
  const int h_base = kvh * kGroup + warp * G_PER_WARP;
  const int d0 = lane * 8;
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * kQwenAttnHeadDim;
  const std::size_t kvh_off = static_cast<std::size_t>(kvh) * kQwenAttnHeadDim + d0;
  const float scale = rsqrtf(static_cast<float>(kQwenAttnHeadDim));

  float q_reg[G_PER_WARP][8];
  float o_blk[G_PER_WARP][8];
  float m_blk[G_PER_WARP];
  float l_blk[G_PER_WARP];
#pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    load_f32x8(q_row + static_cast<std::size_t>(h_base + g) * kQwenAttnHeadDim + d0, q_reg[g]);
#pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[g][j] *= scale;
    m_blk[g] = -INFINITY;
    l_blk[g] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) o_blk[g][j] = 0.0f;
  }

  const int t_start = blk * kQwenAttnBlockK;
  const int t_end = min(t_start + kQwenAttnBlockK, kv_len);

  for (int t = t_start; t < t_end; ++t) {
    const std::size_t off = static_cast<std::size_t>(t) * kv_stride + kvh_off;
    float kf[8], vf[8];
    load_kv8_to_f32(k_cache + off, kf);
    load_kv8_to_f32(v_cache + off, vf);

#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const float score = warp_dot_8(q_reg[g], kf);
      const float m_new = (t == t_start) ? score : ((isnan(m_blk[g]) || isnan(score)) ? NAN : fmaxf(m_blk[g], score));
      const float alpha = (t == t_start) ? 0.0f : ((m_blk[g] == m_new) ? 1.0f : expf(m_blk[g] - m_new));
      const float p = (score == m_new) ? 1.0f : expf(score - m_new);
      l_blk[g] = fmaf(l_blk[g], alpha, p);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o_blk[g][j] = fmaf(p, vf[j], o_blk[g][j] * alpha);
      }
      m_blk[g] = m_new;
    }
  }

  if (num_blocks == 1) {
#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const std::size_t h_off = static_cast<std::size_t>(h_base + g) * kQwenAttnHeadDim + d0;
      float gate_v[8], out_v[8];
      load_f32x8(gate_row + h_off, gate_v);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float gv = 1.0f / (1.0f + expf(-gate_v[j]));
        out_v[j] = (o_blk[g][j] / l_blk[g]) * gv;
      }
      store_f32x8(out_row + h_off, out_v);
    }
  } else {
#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      float* dst = split_scratch +
                   (static_cast<std::size_t>(h_base + g) * static_cast<std::size_t>(num_blocks) +
                    static_cast<std::size_t>(blk)) *
                       kQwenAttnPartStride;
      store_f32x8(dst + d0, o_blk[g]);
      if (lane == 0) {
        dst[kQwenAttnHeadDim] = m_blk[g];
        dst[kQwenAttnHeadDim + 1] = l_blk[g];
      }
    }
  }
}

__global__ void qwen38_gqa_attn_decode_combine_kernel(const float* __restrict__ split_scratch,
                                                      const float* __restrict__ gate_row, int num_heads,
                                                      int num_blocks, float* __restrict__ out_row) {
  const int h = blockIdx.x;
  const int d = threadIdx.x;
  if (h >= num_heads || d >= kQwenAttnHeadDim) return;

  const float* base =
      split_scratch + static_cast<std::size_t>(h) * static_cast<std::size_t>(num_blocks) * kQwenAttnPartStride;
  float m_acc = base[kQwenAttnHeadDim];
  float l_acc = base[kQwenAttnHeadDim + 1];
  float o_acc = base[d];

  for (int b = 1; b < num_blocks; ++b) {
    const float* p = base + static_cast<std::size_t>(b) * kQwenAttnPartStride;
    const float m_b = p[kQwenAttnHeadDim];
    const float l_b = p[kQwenAttnHeadDim + 1];
    const float o_b = p[d];
    const float m_new = (isnan(m_acc) || isnan(m_b)) ? NAN : fmaxf(m_acc, m_b);
    const float alpha = (m_acc == m_new) ? 1.0f : expf(m_acc - m_new);
    const float beta = (m_b == m_new) ? 1.0f : expf(m_b - m_new);
    l_acc = fmaf(l_b, beta, l_acc * alpha);
    o_acc = fmaf(o_b, beta, o_acc * alpha);
    m_acc = m_new;
  }

  const std::size_t off = static_cast<std::size_t>(h) * kQwenAttnHeadDim + d;
  const float gv = 1.0f / (1.0f + expf(-gate_row[off]));
  out_row[off] = (o_acc / l_acc) * gv;
}

template <int G_PER_WARP, int WARPS_PER_TOK, int TOK_PER_CTA, typename KvT = std::uint16_t>
__global__ void qwen38_gqa_attn_prefill_blk64_kernel(const float* __restrict__ q, const float* __restrict__ gate,
                                                     const KvT* __restrict__ k_cache,
                                                     const KvT* __restrict__ v_cache, int seq_len,
                                                     int pos_offset, int num_heads, int num_kv_heads,
                                                     float* __restrict__ out_attn) {
  constexpr int kSubTile = 16;
  constexpr int kGroup = G_PER_WARP * WARPS_PER_TOK;
  constexpr int kThreads = TOK_PER_CTA * WARPS_PER_TOK * 32;

  __shared__ __align__(16) KvT s_k[kSubTile][kQwenAttnHeadDim];
  __shared__ __align__(16) KvT s_v[kSubTile][kQwenAttnHeadDim];

  const int row_base = blockIdx.x * TOK_PER_CTA;
  const int kvh = blockIdx.y;
  if (row_base >= seq_len || kvh >= num_kv_heads) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok_in_cta = warp / WARPS_PER_TOK;
  const int sub_warp = warp % WARPS_PER_TOK;
  const int row = row_base + tok_in_cta;
  const bool valid_row = (row < seq_len);
  const int query_pos = pos_offset + row;
  const int h_base = kvh * kGroup + sub_warp * G_PER_WARP;
  const int d0 = lane * 8;

  const int max_row_in_cta = min(row_base + TOK_PER_CTA, seq_len) - 1;
  const int max_pos_in_cta = pos_offset + max_row_in_cta;
  const int num_cta_blocks = (max_pos_in_cta + 1 + kQwenAttnBlockK - 1) / kQwenAttnBlockK;

  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * kQwenAttnHeadDim;
  const std::size_t kvh_base = static_cast<std::size_t>(kvh) * kQwenAttnHeadDim;
  const float scale = rsqrtf(static_cast<float>(kQwenAttnHeadDim));

  float q_reg[G_PER_WARP][8];
  float o_acc[G_PER_WARP][8];
  float m_acc[G_PER_WARP];
  float l_acc[G_PER_WARP];
  if (valid_row) {
#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const std::size_t q_off =
          (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_heads) + (h_base + g)) * kQwenAttnHeadDim + d0;
      load_f32x8(q + q_off, q_reg[g]);
#pragma unroll
      for (int j = 0; j < 8; ++j) q_reg[g][j] *= scale;
      m_acc[g] = -INFINITY;
      l_acc[g] = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) o_acc[g][j] = 0.0f;
    }
  }

  for (int b = 0; b < num_cta_blocks; ++b) {
    const int b_start = b * kQwenAttnBlockK;
    float o_blk[G_PER_WARP][8];
    float m_blk[G_PER_WARP];
    float l_blk[G_PER_WARP];
#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      m_blk[g] = -INFINITY;
      l_blk[g] = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) o_blk[g][j] = 0.0f;
    }
    bool blk_has_any = false;

    for (int sub = 0; sub < kQwenAttnBlockK / kSubTile; ++sub) {
      const int tile_t0 = b_start + sub * kSubTile;
      if (tile_t0 > max_pos_in_cta) break;

      // Cooperatively load kSubTile x 256 KV rows (uint4 for BF16, uint2 for FP8) into SMEM.
      for (int idx = tid; idx < kSubTile * 32; idx += kThreads) {
        const int kr = idx >> 5;
        const int kc = idx & 31;
        const int t_load = tile_t0 + kr;
        if (t_load <= max_pos_in_cta) {
          const std::size_t g_off = static_cast<std::size_t>(t_load) * kv_stride + kvh_base + kc * 8;
          if constexpr (sizeof(KvT) == 2) {
            *reinterpret_cast<uint4*>(&s_k[kr][kc * 8]) = __ldg(reinterpret_cast<const uint4*>(k_cache + g_off));
            *reinterpret_cast<uint4*>(&s_v[kr][kc * 8]) = __ldg(reinterpret_cast<const uint4*>(v_cache + g_off));
          } else {
            *reinterpret_cast<uint2*>(&s_k[kr][kc * 8]) = __ldg(reinterpret_cast<const uint2*>(k_cache + g_off));
            *reinterpret_cast<uint2*>(&s_v[kr][kc * 8]) = __ldg(reinterpret_cast<const uint2*>(v_cache + g_off));
          }
        }
      }
      __syncthreads();

      if (valid_row && tile_t0 <= query_pos) {
        const int k_lim = min(kSubTile, query_pos - tile_t0 + 1);
        for (int k = 0; k < k_lim; ++k) {
          const int t = tile_t0 + k;
          float kf[8], vf[8];
          load_kv8_smem_to_f32(&s_k[k][d0], kf);
          load_kv8_smem_to_f32(&s_v[k][d0], vf);

#pragma unroll
          for (int g = 0; g < G_PER_WARP; ++g) {
            const float score = warp_dot_8(q_reg[g], kf);
            const float m_new =
                (t == b_start) ? score : ((isnan(m_blk[g]) || isnan(score)) ? NAN : fmaxf(m_blk[g], score));
            const float alpha = (t == b_start) ? 0.0f : ((m_blk[g] == m_new) ? 1.0f : expf(m_blk[g] - m_new));
            const float p = (score == m_new) ? 1.0f : expf(score - m_new);
            l_blk[g] = fmaf(l_blk[g], alpha, p);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              o_blk[g][j] = fmaf(p, vf[j], o_blk[g][j] * alpha);
            }
            m_blk[g] = m_new;
          }
        }
        blk_has_any = true;
      }
      __syncthreads();
    }

    if (valid_row && blk_has_any) {
      if (b == 0) {
#pragma unroll
        for (int g = 0; g < G_PER_WARP; ++g) {
          m_acc[g] = m_blk[g];
          l_acc[g] = l_blk[g];
#pragma unroll
          for (int j = 0; j < 8; ++j) o_acc[g][j] = o_blk[g][j];
        }
      } else {
#pragma unroll
        for (int g = 0; g < G_PER_WARP; ++g) {
          const float m_new = (isnan(m_acc[g]) || isnan(m_blk[g])) ? NAN : fmaxf(m_acc[g], m_blk[g]);
          const float alpha = (m_acc[g] == m_new) ? 1.0f : expf(m_acc[g] - m_new);
          const float beta = (m_blk[g] == m_new) ? 1.0f : expf(m_blk[g] - m_new);
          l_acc[g] = fmaf(l_blk[g], beta, l_acc[g] * alpha);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            o_acc[g][j] = fmaf(o_blk[g][j], beta, o_acc[g][j] * alpha);
          }
          m_acc[g] = m_new;
        }
      }
    }
  }

  if (valid_row) {
#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const std::size_t off =
          (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_heads) + (h_base + g)) * kQwenAttnHeadDim + d0;
      float gate_v[8], out_v[8];
      load_f32x8(gate + off, gate_v);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float gv = 1.0f / (1.0f + expf(-gate_v[j]));
        out_v[j] = (o_acc[g][j] / l_acc[g]) * gv;
      }
      store_f32x8(out_attn + off, out_v);
    }
  }
}

__global__ void swiglu_mul_bf16_kernel(const std::uint16_t* gate, const std::uint16_t* up, std::uint16_t* out,
                                       std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float gv = dev_bf16_to_f32(gate[i]);
    const float uv = dev_bf16_to_f32(up[i]);
    out[i] = dev_f32_to_bf16(dev_silu(gv) * uv);
  }
}

__global__ void add_residual_bf16_kernel(std::uint16_t* hidden, const std::uint16_t* residual, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    hidden[i] = dev_f32_to_bf16(dev_bf16_to_f32(hidden[i]) + dev_bf16_to_f32(residual[i]));
  }
}

__global__ void split_qkv_sep_bf16_kernel(const std::uint16_t* mixed, std::uint16_t* q_sep, std::uint16_t* k_sep,
                                          std::uint16_t* v_sep, int seq_len, int kd, int vd) {
  const int cd = 2 * kd + vd;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (t >= seq_len || idx >= cd) return;
  const std::uint16_t val = mixed[static_cast<std::size_t>(t * cd + idx)];
  if (idx < kd) {
    q_sep[static_cast<std::size_t>(t * kd + idx)] = val;
  } else if (idx < 2 * kd) {
    k_sep[static_cast<std::size_t>(t * kd + (idx - kd))] = val;
  } else {
    v_sep[static_cast<std::size_t>(t * vd + (idx - 2 * kd))] = val;
  }
}

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t count = 0;
  DevBuf() = default;
  explicit DevBuf(std::size_t n) { allocate(n); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
    o.ptr = nullptr;
    o.count = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      free();
      ptr = o.ptr;
      count = o.count;
      o.ptr = nullptr;
      o.count = 0;
    }
    return *this;
  }
  ~DevBuf() { free(); }
  void allocate(std::size_t n) {
    free();
    count = n;
    if (n > 0) QWEN38_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  void free() noexcept {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      count = 0;
    }
  }
  void upload(const T* host_src, std::size_t n) {
    allocate(n);
    if (n > 0) QWEN38_CUDA_CHECK(cudaMemcpy(ptr, host_src, n * sizeof(T), cudaMemcpyHostToDevice));
  }
};

struct DevProjWeights {
  int out_features = 0;
  int in_features = 0;
  Qwen38LinearQuantKind quant = Qwen38LinearQuantKind::Bf16;
  DevBuf<std::uint16_t> bf16_w;
  DevBuf<std::uint8_t> fp8_w;
  DevBuf<std::uint8_t> nvfp4_packed;
  DevBuf<std::uint8_t> nvfp4_scales;
  float weight_scale = 1.0f;
  float weight_scale_2 = 1.0f;
  float input_scale = 0.0f;

  static DevProjWeights from_host(const Qwen38ProjWeightsHost& h) {
    DevProjWeights d;
    d.out_features = h.out_features;
    d.in_features = h.in_features;
    d.quant = h.quant;
    d.weight_scale = h.weight_scale;
    d.weight_scale_2 = h.weight_scale_2;
    d.input_scale = h.input_scale;
    if (h.quant == Qwen38LinearQuantKind::Bf16) {
      d.bf16_w.upload(h.bf16_w.data(), h.bf16_w.size());
    } else if (h.quant == Qwen38LinearQuantKind::Fp8E4M3) {
      d.fp8_w.upload(h.fp8_w.data(), h.fp8_w.size());
    } else {
      d.nvfp4_packed.upload(h.nvfp4_packed.data(), h.nvfp4_packed.size());
      d.nvfp4_scales.upload(h.nvfp4_scales.data(), h.nvfp4_scales.size());
    }
    return d;
  }

  void forward_bf16(const __nv_bfloat16* x, int m, __nv_bfloat16* out, bool use_calibrated_fp8,
                    cudaStream_t stream) const {
    if (quant == Qwen38LinearQuantKind::Bf16) {
      qwen38_cuda_bf16_linear_bf16(x, reinterpret_cast<const __nv_bfloat16*>(bf16_w.ptr), m, out_features, in_features,
                                   out, stream);
    } else if (quant == Qwen38LinearQuantKind::Fp8E4M3) {
      qwen38_cuda_fp8_linear_bf16(x, fp8_w.ptr, weight_scale, use_calibrated_fp8 ? input_scale : 0.0f, m, out_features,
                                  in_features, out, stream);
    } else {
      qwen38_cuda_nvfp4_linear_bf16(x, nvfp4_packed.ptr, nvfp4_scales.ptr, weight_scale_2, m, out_features, in_features,
                                    out, stream);
    }
  }
};

struct DevBlockLayer {
  Qwen38LayerKind kind = Qwen38LayerKind::LinearAttention;
  DevBuf<std::uint16_t> input_layernorm;
  DevBuf<std::uint16_t> post_attention_layernorm;

  DevProjWeights in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
  DevBuf<float> A_log, dt_bias, conv1d_weight, linear_norm_weight;

  DevProjWeights q_proj, k_proj, v_proj, o_proj;
  DevBuf<std::uint16_t> q_norm, k_norm;

  DevProjWeights gate_proj, up_proj, down_proj;
};

template <typename ActIO>
void dispatch_gdn_step(const ActIO* q_kheads, const ActIO* k_kheads, const ActIO* v_vheads, const ActIO* z_vheads,
                       const ActIO* a_vheads, const ActIO* b_vheads, const float* a_log, const float* dt_bias,
                       const float* norm_weight, float rms_eps, int num_k_heads, int num_v_heads, int k_dim, int v_dim,
                       float* recurrent_state, float* qk_norm_scratch, ActIO* out_vdim, cudaStream_t stream) {
  if (v_dim > 512 || k_dim > 256 || num_v_heads % num_k_heads != 0) {
    throw std::invalid_argument("qwen38_cuda_gdn_recurrent_step unsupported head dims");
  }
  const int k_total = num_k_heads * k_dim;
  float* qn = qk_norm_scratch;
  float* kn = qk_norm_scratch + k_total;
  gdn_normalize_qk_kernel<ActIO><<<dim3(num_k_heads, 1), 128, 0, stream>>>(q_kheads, k_kheads, 1, num_k_heads, k_dim,
                                                                           qn, kn);
  QWEN38_CUDA_CHECK(cudaGetLastError());
  const int block = ((std::max(32, std::min(256, v_dim)) + 31) / 32) * 32;
  gdn_recurrent_step_exact_kernel<ActIO><<<num_v_heads, block, 0, stream>>>(
      qn, kn, v_vheads, z_vheads, a_vheads, b_vheads, a_log, dt_bias, norm_weight, rms_eps, num_k_heads, num_v_heads,
      k_dim, v_dim, recurrent_state, out_vdim);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

template <typename ActIO>
void dispatch_gdn_chunk(const ActIO* q_seq, const ActIO* k_seq, const ActIO* v_seq, const ActIO* z_seq,
                        const ActIO* a_seq, const ActIO* b_seq, const float* a_log, const float* dt_bias,
                        const float* norm_weight, float rms_eps, int seq_len, int chunk_size, int num_k_heads,
                        int num_v_heads, int k_dim, int v_dim, float* recurrent_state, float* scratch, ActIO* out_seq,
                        cudaStream_t stream) {
  if (seq_len == 0) return;
  if (chunk_size < 1 || chunk_size > 64 || k_dim > 256 || v_dim > 512 || num_v_heads % num_k_heads != 0) {
    throw std::invalid_argument("qwen38_cuda_gdn_chunk_prefill invalid chunk/head dimensions");
  }
  const std::size_t qk_elems = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(num_k_heads * k_dim);
  const std::size_t w_elems =
      static_cast<std::size_t>(num_v_heads) * static_cast<std::size_t>(chunk_size) * static_cast<std::size_t>(k_dim);
  float* qn = scratch;
  float* kn = qn + qk_elems;
  float* w_mat_ws = kn + qk_elems;
  float* v_new_ws = w_mat_ws + w_elems;

  gdn_normalize_qk_kernel<ActIO><<<dim3(num_k_heads, seq_len), 128, 0, stream>>>(q_seq, k_seq, seq_len, num_k_heads,
                                                                                 k_dim, qn, kn);
  QWEN38_CUDA_CHECK(cudaGetLastError());
  const int block = ((std::max(64, std::min(256, std::max(k_dim, v_dim))) + 31) / 32) * 32;
  gdn_chunk_prefill_kernel<ActIO><<<num_v_heads, block, 0, stream>>>(
      qn, kn, v_seq, z_seq, a_seq, b_seq, a_log, dt_bias, norm_weight, rms_eps, seq_len, chunk_size, num_k_heads,
      num_v_heads, k_dim, v_dim, recurrent_state, w_mat_ws, v_new_ws, out_seq);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

template <typename ActIO>
void dispatch_full_attn_gated(const ActIO* q_with_gate, const ActIO* k_raw, const ActIO* v_in,
                              const std::uint16_t* q_norm_w, const std::uint16_t* k_norm_w, float rms_eps,
                              float rope_theta, int seq_len, int pos_offset, int num_heads, int num_kv_heads,
                              int head_dim, int rotary_dim, ActIO* k_cache, ActIO* v_cache, int max_cache_len,
                              ActIO* q_scratch, ActIO* gate_scratch, ActIO* out_attn, cudaStream_t stream) {
  if (seq_len < 1 || pos_offset + seq_len > max_cache_len || head_dim > 256 || num_heads % num_kv_heads != 0) {
    throw std::invalid_argument("qwen38_cuda_full_attn_gated invalid dimensions or cache bounds");
  }
  const int q_total = num_heads * head_dim;
  const int kv_stride = num_kv_heads * head_dim;

  split_q_gate_kernel<ActIO><<<dim3((q_total + 255) / 256, seq_len), 256, 0, stream>>>(
      q_with_gate, q_scratch, gate_scratch, seq_len, num_heads, head_dim);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  // Normalize Q heads and K heads in-place/copy to cache staging.
  rmsnorm_zero_centered_kernel<ActIO><<<seq_len * num_heads, 256, 0, stream>>>(
      q_scratch, q_norm_w, rms_eps, seq_len * num_heads, head_dim, q_scratch);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  ActIO* k_dst = k_cache + static_cast<std::size_t>(pos_offset) * static_cast<std::size_t>(kv_stride);
  ActIO* v_dst = v_cache + static_cast<std::size_t>(pos_offset) * static_cast<std::size_t>(kv_stride);
  rmsnorm_zero_centered_kernel<ActIO><<<seq_len * num_kv_heads, 256, 0, stream>>>(
      k_raw, k_norm_w, rms_eps, seq_len * num_kv_heads, head_dim, k_dst);
  QWEN38_CUDA_CHECK(cudaGetLastError());
  QWEN38_CUDA_CHECK(cudaMemcpyAsync(v_dst, v_in, static_cast<std::size_t>(seq_len * kv_stride) * sizeof(ActIO),
                             cudaMemcpyDeviceToDevice, stream));

  const int half = rotary_dim >> 1;
  partial_rope_neox_kernel<ActIO><<<dim3((num_heads * half + 127) / 128, seq_len), 128, 0, stream>>>(
      q_scratch, seq_len, num_heads, head_dim, rotary_dim, pos_offset, rope_theta);
  QWEN38_CUDA_CHECK(cudaGetLastError());
  partial_rope_neox_kernel<ActIO><<<dim3((num_kv_heads * half + 127) / 128, seq_len), 128, 0, stream>>>(
      k_dst, seq_len, num_kv_heads, head_dim, rotary_dim, pos_offset, rope_theta);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  causal_gqa_gated_attn_kernel<ActIO><<<dim3(num_heads, seq_len), 256, 0, stream>>>(
      q_scratch, gate_scratch, k_cache, v_cache, seq_len, pos_offset, num_heads, num_kv_heads, head_dim, out_attn);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

__global__ void dequant_nvfp4_to_bf16_kernel(const std::uint8_t* __restrict__ w_packed,
                                             const std::uint8_t* __restrict__ block_scales, int n_rows,
                                             int in_features, std::uint16_t* __restrict__ out_bf16, bool aligned16) {
  const int blocks = in_features >> 4;
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks) return;
  for (int r = static_cast<int>(blockIdx.y); r < n_rows; r += static_cast<int>(gridDim.y)) {
    const float sc = dev_decode_e4m3fn(block_scales[static_cast<std::size_t>(r) * blocks + b]);
    const std::size_t p_base = static_cast<std::size_t>(r) * static_cast<std::size_t>(in_features >> 1) +
                               static_cast<std::size_t>(b * 8);
    const std::size_t o_base = static_cast<std::size_t>(r) * static_cast<std::size_t>(in_features) +
                               static_cast<std::size_t>(b * 16);
    std::uint32_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint8_t pb = w_packed[p_base + i];
      const std::uint16_t h0 = dev_f32_to_bf16(dev_decode_e2m1(pb & 0x0fu) * sc);
      const std::uint16_t h1 = dev_f32_to_bf16(dev_decode_e2m1((pb >> 4) & 0x0fu) * sc);
      packed[i] = static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16);
    }
    if (aligned16) {
      auto* dst4 = reinterpret_cast<uint4*>(out_bf16 + o_base);
      dst4[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
      dst4[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    } else {
      std::uint16_t* dst = out_bf16 + o_base;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        dst[2 * i] = static_cast<std::uint16_t>(packed[i] & 0xffffu);
        dst[2 * i + 1] = static_cast<std::uint16_t>(packed[i] >> 16);
      }
    }
  }
}

__global__ void dequant_fp8_to_bf16_vec4_kernel(const std::uint32_t* __restrict__ w4, std::size_t n4,
                                                uint2* __restrict__ out_u2) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const std::uint32_t p = w4[i];
  const std::uint16_t h0 = dev_f32_to_bf16(dev_decode_e4m3fn(static_cast<std::uint8_t>(p & 0xffu)));
  const std::uint16_t h1 = dev_f32_to_bf16(dev_decode_e4m3fn(static_cast<std::uint8_t>((p >> 8) & 0xffu)));
  const std::uint16_t h2 = dev_f32_to_bf16(dev_decode_e4m3fn(static_cast<std::uint8_t>((p >> 16) & 0xffu)));
  const std::uint16_t h3 = dev_f32_to_bf16(dev_decode_e4m3fn(static_cast<std::uint8_t>((p >> 24) & 0xffu)));
  out_u2[i] = make_uint2(static_cast<unsigned int>(h0) | (static_cast<unsigned int>(h1) << 16),
                         static_cast<unsigned int>(h2) | (static_cast<unsigned int>(h3) << 16));
}

__global__ void dequant_fp8_to_bf16_kernel(const std::uint8_t* __restrict__ w_e4m3, std::size_t n,
                                           std::uint16_t* __restrict__ out_bf16) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out_bf16[i] = dev_f32_to_bf16(dev_decode_e4m3fn(w_e4m3[i]));
}

__global__ void quant_fp8_act_to_bf16_kernel(const std::uint16_t* __restrict__ x_in, float inv_scale, std::size_t n,
                                             std::uint16_t* __restrict__ x_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float xv = dev_bf16_to_f32(x_in[i]) * inv_scale;
    x_out[i] = dev_f32_to_bf16(dev_decode_e4m3fn(dev_quantize_e4m3fn(xv)));
  }
}

__global__ void embed_lookup_bf16_kernel(const std::uint16_t* __restrict__ embed_table,
                                         const std::int32_t* __restrict__ token_ids, int seq_len, int hidden_size,
                                         int vocab_size, std::uint16_t* __restrict__ out_hidden) {
  const int row = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= seq_len || d >= hidden_size) return;
  const std::int32_t tid = token_ids[row];
  const std::uint16_t val =
      (tid >= 0 && tid < vocab_size) ? embed_table[static_cast<std::size_t>(tid) * hidden_size + d] : 0u;
  out_hidden[static_cast<std::size_t>(row) * hidden_size + d] = val;
}

__global__ void gather_rows_bf16_kernel(const std::uint16_t* __restrict__ src, const int* __restrict__ row_indices,
                                        int num_rows, int hidden_size, std::uint16_t* __restrict__ dst) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= hidden_size) return;
  for (int row = static_cast<int>(blockIdx.y); row < num_rows; row += static_cast<int>(gridDim.y)) {
    const int src_row = row_indices[row];
    dst[static_cast<std::size_t>(row) * hidden_size + d] =
        src[static_cast<std::size_t>(src_row) * hidden_size + d];
  }
}

__global__ void gather_rows_u8_kernel(const std::uint8_t* __restrict__ src, const int* __restrict__ row_indices,
                                      int num_rows, int hidden_size, std::uint8_t* __restrict__ dst) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= hidden_size) return;
  for (int row = static_cast<int>(blockIdx.y); row < num_rows; row += static_cast<int>(gridDim.y)) {
    const int src_row = row_indices[row];
    dst[static_cast<std::size_t>(row) * hidden_size + d] =
        src[static_cast<std::size_t>(src_row) * hidden_size + d];
  }
}

__global__ void quant_fp8_act_f32_kernel(const float* __restrict__ x_in, float inv_scale, float input_scale,
                                         std::size_t n, float* __restrict__ x_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    x_out[i] = dev_decode_e4m3fn(dev_quantize_e4m3fn(x_in[i] * inv_scale)) * input_scale;
  }
}

template <int TM, bool kAligned16>
__global__ void nvfp4_linear_f32_batched_kernel(const float* __restrict__ x, const std::uint8_t* __restrict__ w_packed,
                                                const std::uint8_t* __restrict__ block_scales, float weight_scale_2,
                                                int m, int out_features, int in_features, float* __restrict__ out) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int m0 = blockIdx.y * TM;
  const int n = blockIdx.x * 4 + warp_in_block;
  if (m0 >= m || n >= out_features) return;
  const int tm = min(TM, m - m0);

  const int blocks = in_features >> 4;
  const std::size_t w_base = static_cast<std::size_t>(n) * static_cast<std::size_t>(in_features >> 1);
  const std::size_t s_base = static_cast<std::size_t>(n) * static_cast<std::size_t>(blocks);

  float acc[TM]{};
  for (int b = lane; b < blocks; b += 32) {
    const float sc = dev_decode_e4m3fn(block_scales[s_base + b]) * weight_scale_2;
    std::uint32_t packed[2]{};
    std::memcpy(packed, w_packed + w_base + static_cast<std::size_t>(b << 3), 8);
    const std::uint16_t words[4] = {
        static_cast<std::uint16_t>(packed[0] & 0xffffu),
        static_cast<std::uint16_t>(packed[0] >> 16),
        static_cast<std::uint16_t>(packed[1] & 0xffffu),
        static_cast<std::uint16_t>(packed[1] >> 16),
    };
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const std::uint16_t word = words[g];
      const float w0 = dev_decode_e2m1(static_cast<std::uint8_t>(word & 0x0fu)) * sc;
      const float w1 = dev_decode_e2m1(static_cast<std::uint8_t>((word >> 4) & 0x0fu)) * sc;
      const float w2 = dev_decode_e2m1(static_cast<std::uint8_t>((word >> 8) & 0x0fu)) * sc;
      const float w3 = dev_decode_e2m1(static_cast<std::uint8_t>((word >> 12) & 0x0fu)) * sc;
      const int k_off = (b << 4) + (g << 2);
      if (tm == TM) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
          const std::size_t x_off = static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k_off;
          float4 xv;
          if constexpr (kAligned16) {
            xv = *reinterpret_cast<const float4*>(x + x_off);
          } else {
            xv = make_float4(x[x_off], x[x_off + 1], x[x_off + 2], x[x_off + 3]);
          }
          acc[r] = fmaf(xv.x, w0, acc[r]);
          acc[r] = fmaf(xv.y, w1, acc[r]);
          acc[r] = fmaf(xv.z, w2, acc[r]);
          acc[r] = fmaf(xv.w, w3, acc[r]);
        }
      } else {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
          if (r < tm) {
            const std::size_t x_off = static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k_off;
            float4 xv;
            if constexpr (kAligned16) {
              xv = *reinterpret_cast<const float4*>(x + x_off);
            } else {
              xv = make_float4(x[x_off], x[x_off + 1], x[x_off + 2], x[x_off + 3]);
            }
            acc[r] = fmaf(xv.x, w0, acc[r]);
            acc[r] = fmaf(xv.y, w1, acc[r]);
            acc[r] = fmaf(xv.z, w2, acc[r]);
            acc[r] = fmaf(xv.w, w3, acc[r]);
          }
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < TM; ++r) {
    if (r < tm) {
      const float s = warp_sum(acc[r]);
      if (lane == 0) {
        out[static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(out_features) + n] = s;
      }
    }
  }
}

template <int TM, bool kVec4, bool kAligned16>
__global__ void fp8_linear_f32_batched_kernel(const float* __restrict__ x, const std::uint8_t* __restrict__ w_e4m3,
                                              float weight_scale, float input_scale, int m, int out_features,
                                              int in_features, float* __restrict__ out) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int m0 = blockIdx.y * TM;
  const int n = blockIdx.x * 4 + warp_in_block;
  if (m0 >= m || n >= out_features) return;
  const int tm = min(TM, m - m0);

  const std::size_t w_base = static_cast<std::size_t>(n) * static_cast<std::size_t>(in_features);
  const bool calibrated = (input_scale > 0.0f);
  const float inv_in = calibrated ? (1.0f / input_scale) : 1.0f;

  float acc[TM]{};
  if constexpr (kVec4) {
    const int k4s = in_features >> 2;
    for (int k4 = lane; k4 < k4s; k4 += 32) {
      std::uint8_t wb[4]{};
      std::memcpy(wb, w_e4m3 + w_base + static_cast<std::size_t>(k4 << 2), 4);
      const float w0 = dev_decode_e4m3fn(wb[0]);
      const float w1 = dev_decode_e4m3fn(wb[1]);
      const float w2 = dev_decode_e4m3fn(wb[2]);
      const float w3 = dev_decode_e4m3fn(wb[3]);
      const int k_off = k4 << 2;
      if (tm == TM) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
          const std::size_t x_off = static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k_off;
          float4 xv;
          if constexpr (kAligned16) {
            xv = *reinterpret_cast<const float4*>(x + x_off);
          } else {
            xv = make_float4(x[x_off], x[x_off + 1], x[x_off + 2], x[x_off + 3]);
          }
          if (calibrated) {
            xv.x = dev_decode_e4m3fn(dev_quantize_e4m3fn(xv.x * inv_in)) * input_scale;
            xv.y = dev_decode_e4m3fn(dev_quantize_e4m3fn(xv.y * inv_in)) * input_scale;
            xv.z = dev_decode_e4m3fn(dev_quantize_e4m3fn(xv.z * inv_in)) * input_scale;
            xv.w = dev_decode_e4m3fn(dev_quantize_e4m3fn(xv.w * inv_in)) * input_scale;
          }
          acc[r] = fmaf(xv.x, w0, acc[r]);
          acc[r] = fmaf(xv.y, w1, acc[r]);
          acc[r] = fmaf(xv.z, w2, acc[r]);
          acc[r] = fmaf(xv.w, w3, acc[r]);
        }
      } else {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
          if (r < tm) {
            const std::size_t x_off = static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k_off;
            float4 xv;
            if constexpr (kAligned16) {
              xv = *reinterpret_cast<const float4*>(x + x_off);
            } else {
              xv = make_float4(x[x_off], x[x_off + 1], x[x_off + 2], x[x_off + 3]);
            }
            if (calibrated) {
              xv.x = dev_decode_e4m3fn(dev_quantize_e4m3fn(xv.x * inv_in)) * input_scale;
              xv.y = dev_decode_e4m3fn(dev_quantize_e4m3fn(xv.y * inv_in)) * input_scale;
              xv.z = dev_decode_e4m3fn(dev_quantize_e4m3fn(xv.z * inv_in)) * input_scale;
              xv.w = dev_decode_e4m3fn(dev_quantize_e4m3fn(xv.w * inv_in)) * input_scale;
            }
            acc[r] = fmaf(xv.x, w0, acc[r]);
            acc[r] = fmaf(xv.y, w1, acc[r]);
            acc[r] = fmaf(xv.z, w2, acc[r]);
            acc[r] = fmaf(xv.w, w3, acc[r]);
          }
        }
      }
    }
  } else {
    for (int k = lane; k < in_features; k += 32) {
      const float wv = dev_decode_e4m3fn(w_e4m3[w_base + k]);
      #pragma unroll
      for (int r = 0; r < TM; ++r) {
        if (r < tm) {
          float xv = x[static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k];
          if (calibrated) xv = dev_decode_e4m3fn(dev_quantize_e4m3fn(xv * inv_in)) * input_scale;
          acc[r] = fmaf(xv, wv, acc[r]);
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < TM; ++r) {
    if (r < tm) {
      const float s = warp_sum(acc[r]);
      if (lane == 0) {
        out[static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(out_features) + n] = s * weight_scale;
      }
    }
  }
}

template <int TM, bool kVec4, bool kAligned16>
__global__ void bf16_linear_f32_batched_kernel(const float* __restrict__ x, const std::uint16_t* __restrict__ w_bf16,
                                               int m, int out_features, int in_features, float* __restrict__ out) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int m0 = blockIdx.y * TM;
  const int n = blockIdx.x * 4 + warp_in_block;
  if (m0 >= m || n >= out_features) return;
  const int tm = min(TM, m - m0);

  const std::size_t w_base = static_cast<std::size_t>(n) * static_cast<std::size_t>(in_features);
  float acc[TM]{};
  if constexpr (kVec4) {
    const int k4s = in_features >> 2;
    for (int k4 = lane; k4 < k4s; k4 += 32) {
      std::uint16_t wb[4]{};
      std::memcpy(wb, w_bf16 + w_base + static_cast<std::size_t>(k4 << 2), 8);
      const float w0 = dev_bf16_to_f32(wb[0]);
      const float w1 = dev_bf16_to_f32(wb[1]);
      const float w2 = dev_bf16_to_f32(wb[2]);
      const float w3 = dev_bf16_to_f32(wb[3]);
      const int k_off = k4 << 2;
      if (tm == TM) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
          const std::size_t x_off = static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k_off;
          float4 xv;
          if constexpr (kAligned16) {
            xv = *reinterpret_cast<const float4*>(x + x_off);
          } else {
            xv = make_float4(x[x_off], x[x_off + 1], x[x_off + 2], x[x_off + 3]);
          }
          acc[r] = fmaf(xv.x, w0, acc[r]);
          acc[r] = fmaf(xv.y, w1, acc[r]);
          acc[r] = fmaf(xv.z, w2, acc[r]);
          acc[r] = fmaf(xv.w, w3, acc[r]);
        }
      } else {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
          if (r < tm) {
            const std::size_t x_off = static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k_off;
            float4 xv;
            if constexpr (kAligned16) {
              xv = *reinterpret_cast<const float4*>(x + x_off);
            } else {
              xv = make_float4(x[x_off], x[x_off + 1], x[x_off + 2], x[x_off + 3]);
            }
            acc[r] = fmaf(xv.x, w0, acc[r]);
            acc[r] = fmaf(xv.y, w1, acc[r]);
            acc[r] = fmaf(xv.z, w2, acc[r]);
            acc[r] = fmaf(xv.w, w3, acc[r]);
          }
        }
      }
    }
  } else {
    for (int k = lane; k < in_features; k += 32) {
      const float wv = dev_bf16_to_f32(w_bf16[w_base + k]);
      #pragma unroll
      for (int r = 0; r < TM; ++r) {
        if (r < tm) {
          const float xv = x[static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k];
          acc[r] = fmaf(xv, wv, acc[r]);
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < TM; ++r) {
    if (r < tm) {
      const float s = warp_sum(acc[r]);
      if (lane == 0) {
        out[static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(out_features) + n] = s;
      }
    }
  }
}

__global__ void embed_lookup_f32_kernel(const std::uint16_t* __restrict__ embed_table,
                                        const std::int32_t* __restrict__ token_ids, int seq_len, int hidden_size,
                                        int vocab_size, float* __restrict__ out_hidden) {
  const int row = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= seq_len || d >= hidden_size) return;
  const std::int32_t tid = token_ids[row];
  const float val = (tid >= 0 && tid < vocab_size)
                        ? dev_bf16_to_f32(embed_table[static_cast<std::size_t>(tid) * hidden_size + d])
                        : 0.0f;
  out_hidden[static_cast<std::size_t>(row) * hidden_size + d] = val;
}

__global__ void gather_rows_f32_kernel(const float* __restrict__ src, const int* __restrict__ row_indices,
                                       int num_rows, int hidden_size, float* __restrict__ dst) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= hidden_size) return;
  for (int row = static_cast<int>(blockIdx.y); row < num_rows; row += static_cast<int>(gridDim.y)) {
    const int src_row = row_indices[row];
    dst[static_cast<std::size_t>(row) * hidden_size + d] =
        src[static_cast<std::size_t>(src_row) * hidden_size + d];
  }
}

__global__ void swiglu_mul_f32_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                      float* __restrict__ out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = dev_silu(gate[i]) * up[i];
}

__global__ void swiglu_mul_f32_vec4_kernel(const float4* __restrict__ gate, const float4* __restrict__ up,
                                           float4* __restrict__ out, std::size_t n4) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 g = gate[i];
  const float4 u = up[i];
  out[i] = make_float4(dev_silu(g.x) * u.x, dev_silu(g.y) * u.y, dev_silu(g.z) * u.z, dev_silu(g.w) * u.w);
}

__global__ void swiglu_mul_to_bf16_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                          std::uint16_t* __restrict__ out_bf16, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out_bf16[i] = dev_f32_to_bf16(dev_silu(gate[i]) * up[i]);
}

__global__ void swiglu_mul_to_bf16_vec4_kernel(const float4* __restrict__ gate, const float4* __restrict__ up,
                                               uint2* __restrict__ out_bf16_4, std::size_t n4) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 g = gate[i];
  const float4 u = up[i];
  const std::uint16_t h0 = dev_f32_to_bf16(dev_silu(g.x) * u.x);
  const std::uint16_t h1 = dev_f32_to_bf16(dev_silu(g.y) * u.y);
  const std::uint16_t h2 = dev_f32_to_bf16(dev_silu(g.z) * u.z);
  const std::uint16_t h3 = dev_f32_to_bf16(dev_silu(g.w) * u.w);
  out_bf16_4[i] = make_uint2(static_cast<unsigned int>(h0) | (static_cast<unsigned int>(h1) << 16),
                             static_cast<unsigned int>(h2) | (static_cast<unsigned int>(h3) << 16));
}

__global__ void add_residual_f32_kernel(float* hidden, const float* residual, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) hidden[i] += residual[i];
}

__global__ void add_residual_f32_vec4_kernel(float4* __restrict__ hidden4, const float4* __restrict__ residual4,
                                             std::size_t n4) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n4) {
    float4 h = hidden4[i];
    const float4 r = residual4[i];
    h.x += r.x;
    h.y += r.y;
    h.z += r.z;
    h.w += r.w;
    hidden4[i] = h;
  }
}

__global__ void split_qkv_sep_f32_kernel(const float* __restrict__ mixed, float* __restrict__ q_sep,
                                         float* __restrict__ k_sep, float* __restrict__ v_sep, int seq_len, int kd,
                                         int vd) {
  const int cd = 2 * kd + vd;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (t >= seq_len || idx >= cd) return;
  const float val = mixed[static_cast<std::size_t>(t * cd + idx)];
  if (idx < kd) {
    q_sep[static_cast<std::size_t>(t * kd + idx)] = val;
  } else if (idx < 2 * kd) {
    k_sep[static_cast<std::size_t>(t * kd + (idx - kd))] = val;
  } else {
    v_sep[static_cast<std::size_t>(t * vd + (idx - 2 * kd))] = val;
  }
}

__global__ void gdn_normalize_qk_packed_f32_kernel(const float* __restrict__ conv_out_packed, int seq_len,
                                                   int num_k_heads, int num_v_heads, int k_dim, int v_dim,
                                                   float* __restrict__ q_norm, float* __restrict__ k_norm) {
  const int kh = blockIdx.x;
  const int t = blockIdx.y;
  if (t >= seq_len || kh >= num_k_heads) return;

  const int kd_total = num_k_heads * k_dim;
  const int vd_total = num_v_heads * v_dim;
  const int cd = 2 * kd_total + vd_total;
  const std::size_t q_src =
      static_cast<std::size_t>(t) * static_cast<std::size_t>(cd) + static_cast<std::size_t>(kh * k_dim);
  const std::size_t k_src = q_src + static_cast<std::size_t>(kd_total);
  const std::size_t dst_base =
      (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_k_heads) + kh) * static_cast<std::size_t>(k_dim);

  float qsq = 0.0f, ksq = 0.0f;
  for (int d = threadIdx.x; d < k_dim; d += blockDim.x) {
    const float qv = conv_out_packed[q_src + d];
    const float kv = conv_out_packed[k_src + d];
    qsq += qv * qv;
    ksq += kv * kv;
  }
  qsq = warp_sum(qsq);
  ksq = warp_sum(ksq);
  __shared__ float rq[4], rk[4];
  if ((threadIdx.x & 31) == 0) {
    rq[threadIdx.x >> 5] = qsq;
    rk[threadIdx.x >> 5] = ksq;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float qt = 0.0f, kt = 0.0f;
    const int wcount = blockDim.x >> 5;
    for (int i = 0; i < wcount; ++i) {
      qt += rq[i];
      kt += rk[i];
    }
    rq[0] = rsqrtf(qt + 1e-6f) * rsqrtf(static_cast<float>(k_dim));
    rk[0] = rsqrtf(kt + 1e-6f);
  }
  __syncthreads();
  const float q_inv = rq[0];
  const float k_inv = rk[0];
  for (int d = threadIdx.x; d < k_dim; d += blockDim.x) {
    q_norm[dst_base + d] = conv_out_packed[q_src + d] * q_inv;
    k_norm[dst_base + d] = conv_out_packed[k_src + d] * k_inv;
  }
}

template <bool kUseSmemState>
__global__ void gdn_recurrent_prefill_exact_f32_kernel(
    const float* __restrict__ q_norm, const float* __restrict__ k_norm, const float* __restrict__ conv_out_packed,
    const float* __restrict__ z_seq, const float* __restrict__ a_seq, const float* __restrict__ b_seq,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ norm_weight,
    float rms_eps, int seq_len, int num_k_heads, int num_v_heads, int k_dim, int v_dim,
    float* __restrict__ recurrent_state, float* __restrict__ out_seq,
    float* __restrict__ step_state_snaps) {
  const int vh = blockIdx.x;
  if (vh >= num_v_heads) return;
  const int repeat_factor = num_v_heads / num_k_heads;
  const int kh = vh / repeat_factor;
  const int kd_total = num_k_heads * k_dim;
  const int vd_total = num_v_heads * v_dim;
  const int cd = 2 * kd_total + vd_total;

  __shared__ float sqh[256];
  __shared__ float skh[256];
  __shared__ float s_core[512];
  __shared__ float s_red[8];
  extern __shared__ float s_state[];

  const std::size_t state_elems = static_cast<std::size_t>(k_dim) * static_cast<std::size_t>(v_dim);
  float* g_state = recurrent_state + static_cast<std::size_t>(vh) * state_elems;
  float* state = kUseSmemState ? s_state : g_state;
  if constexpr (kUseSmemState) {
    for (std::size_t idx = threadIdx.x; idx < state_elems; idx += blockDim.x) {
      s_state[idx] = g_state[idx];
    }
    __syncthreads();
  }

  const float neg_exp_alog = -expf(a_log[vh]);
  const float dt_b = dt_bias[vh];

  for (int t = 0; t < seq_len; ++t) {
    const std::size_t qk_off =
        (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_k_heads) + kh) * static_cast<std::size_t>(k_dim);
    const float* qh_g = q_norm + qk_off;
    const float* kh_g = k_norm + qk_off;
    for (int d = threadIdx.x; d < k_dim; d += blockDim.x) {
      sqh[d] = qh_g[d];
      skh[d] = kh_g[d];
    }
    __syncthreads();

    const float beta = 1.0f / (1.0f + expf(-b_seq[static_cast<std::size_t>(t) * static_cast<std::size_t>(num_v_heads) + vh]));
    const float g =
        neg_exp_alog * dev_softplus(a_seq[static_cast<std::size_t>(t) * static_cast<std::size_t>(num_v_heads) + vh] + dt_b);
    const float decay = expf(g);

    const std::size_t v_in_off =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(cd) + static_cast<std::size_t>(2 * kd_total + vh * v_dim);
    const std::size_t zv_off =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(vd_total) + static_cast<std::size_t>(vh * v_dim);

    float sq_sum = 0.0f;
    for (int vd = threadIdx.x; vd < v_dim; vd += blockDim.x) {
      float kv_mem = 0.0f;
      for (int kd = 0; kd < k_dim; ++kd) {
        kv_mem += (state[static_cast<std::size_t>(kd) * static_cast<std::size_t>(v_dim) + vd] * decay) * skh[kd];
      }
      const float delta = (conv_out_packed[v_in_off + vd] - kv_mem) * beta;
      float core_vd = 0.0f;
      for (int kd = 0; kd < k_dim; ++kd) {
        const std::size_t idx = static_cast<std::size_t>(kd) * static_cast<std::size_t>(v_dim) + vd;
        const float ns = state[idx] * decay + skh[kd] * delta;
        state[idx] = ns;
        core_vd += ns * sqh[kd];
      }
      s_core[vd] = core_vd;
      sq_sum += core_vd * core_vd;
    }

    sq_sum = warp_sum(sq_sum);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
      float tot = 0.0f;
      const int wcount = blockDim.x >> 5;
      for (int i = 0; i < wcount; ++i) tot += s_red[i];
      s_red[0] = rsqrtf(tot / static_cast<float>(v_dim) + rms_eps);
    }
    __syncthreads();

    const float inv_rms = s_red[0];
    for (int vd = threadIdx.x; vd < v_dim; vd += blockDim.x) {
      const float zv = z_seq[zv_off + vd];
      out_seq[zv_off + vd] = norm_weight[vd] * (s_core[vd] * inv_rms) * dev_silu(zv);
    }
    if (step_state_snaps != nullptr && t + 1 < seq_len) {
      float* snap_dst =
          step_state_snaps + (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_v_heads) + vh) * state_elems;
      for (std::size_t idx = threadIdx.x; idx < state_elems; idx += blockDim.x) {
        snap_dst[idx] = state[idx];
      }
    }
    if (t + 1 < seq_len) __syncthreads();
  }

  if constexpr (kUseSmemState) {
    __syncthreads();
    for (std::size_t idx = threadIdx.x; idx < state_elems; idx += blockDim.x) {
      g_state[idx] = s_state[idx];
    }
  }
}

constexpr int kWyChunk = 64;

inline void wy_lt_check(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("qwen38_cuda_gdn_chunkwise_wy_prefill_f32 cuBLASLt ") + what + " failed (" +
                             std::to_string(static_cast<int>(st)) + ")");
  }
}

// Stage 1: Gather [c, vh, i, d] chunked Q/K/K_beta/K_g_beta/V_beta and cumulative log-decay G_cum / G_end.
// Grid: N_c * num_v_heads (1D, avoids gridDim.y cap), Block: 128 threads (coalesced along d).
__global__ void gdn_wy_stage1_gather_kernel(const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                            const float* __restrict__ conv_out_packed, const float* __restrict__ a_seq,
                                            const float* __restrict__ b_seq, const float* __restrict__ a_log,
                                            const float* __restrict__ dt_bias, int seq_len, int num_k_heads,
                                            int num_v_heads, int k_dim, int v_dim, float* __restrict__ Q_chk,
                                            float* __restrict__ K_chk, float* __restrict__ K_beta,
                                            float* __restrict__ K_g_beta, float* __restrict__ V_beta,
                                            float* __restrict__ G_cum, float* __restrict__ G_end) {
  const int slice = static_cast<int>(blockIdx.x);
  const int c = slice / num_v_heads;
  const int vh = slice % num_v_heads;
  const int repeat_factor = num_v_heads / num_k_heads;
  const int kh = vh / repeat_factor;
  const int t_start = c * kWyChunk;
  const int L_chunk = min(kWyChunk, seq_len - t_start);
  const int kd_total = num_k_heads * k_dim;
  const int vd_total = num_v_heads * v_dim;
  const int cd = 2 * kd_total + vd_total;

  __shared__ float s_g[kWyChunk];
  __shared__ float s_beta[kWyChunk];

  if (threadIdx.x < kWyChunk) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < L_chunk) {
      const int t = t_start + i;
      const std::size_t ab_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(num_v_heads) + vh;
      s_beta[i] = 1.0f / (1.0f + expf(-b_seq[ab_off]));
      const float neg_exp_alog = -expf(a_log[vh]);
      s_g[i] = neg_exp_alog * dev_softplus(a_seq[ab_off] + dt_bias[vh]);
    } else {
      s_beta[i] = 0.0f;
      s_g[i] = 0.0f;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float acc = 0.0f;
    for (int r = 0; r < kWyChunk; ++r) {
      acc += s_g[r];
      s_g[r] = acc;
    }
    G_end[slice] = s_g[L_chunk - 1];
  }
  __syncthreads();

  if (threadIdx.x < kWyChunk) {
    G_cum[static_cast<std::size_t>(slice) * kWyChunk + threadIdx.x] = s_g[threadIdx.x];
  }

  const std::size_t base_k = static_cast<std::size_t>(slice) * kWyChunk * static_cast<std::size_t>(k_dim);
  const std::size_t base_v = static_cast<std::size_t>(slice) * kWyChunk * static_cast<std::size_t>(v_dim);

  for (int i = 0; i < kWyChunk; ++i) {
    const std::size_t dst_k = base_k + static_cast<std::size_t>(i) * static_cast<std::size_t>(k_dim);
    const std::size_t dst_v = base_v + static_cast<std::size_t>(i) * static_cast<std::size_t>(v_dim);
    if (i < L_chunk) {
      const int t = t_start + i;
      const float b_i = s_beta[i];
      const float bg_i = b_i * expf(s_g[i]);
      const std::size_t qk_off =
          (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_k_heads) + kh) * static_cast<std::size_t>(k_dim);
      const std::size_t v_off =
          static_cast<std::size_t>(t) * static_cast<std::size_t>(cd) + static_cast<std::size_t>(2 * kd_total + vh * v_dim);
      for (int d = static_cast<int>(threadIdx.x); d < k_dim; d += static_cast<int>(blockDim.x)) {
        const float qv = q_norm[qk_off + d];
        const float kv = k_norm[qk_off + d];
        Q_chk[dst_k + d] = qv;
        K_chk[dst_k + d] = kv;
        K_beta[dst_k + d] = kv * b_i;
        K_g_beta[dst_k + d] = kv * bg_i;
      }
      for (int d = static_cast<int>(threadIdx.x); d < v_dim; d += static_cast<int>(blockDim.x)) {
        V_beta[dst_v + d] = conv_out_packed[v_off + d] * b_i;
      }
    } else {
      for (int d = static_cast<int>(threadIdx.x); d < k_dim; d += static_cast<int>(blockDim.x)) {
        Q_chk[dst_k + d] = 0.0f;
        K_chk[dst_k + d] = 0.0f;
        K_beta[dst_k + d] = 0.0f;
        K_g_beta[dst_k + d] = 0.0f;
      }
      for (int d = static_cast<int>(threadIdx.x); d < v_dim; d += static_cast<int>(blockDim.x)) {
        V_beta[dst_v + d] = 0.0f;
      }
    }
  }
}

// Stage 2: Exact 64x64 unit lower-triangular inversion T_wy = (I + M)^{-1} in-place on A_raw,
// and fused causal log-decay scaling QK -> P. Grid: N_c * num_v_heads, Block: 64 threads.
__global__ void gdn_wy_stage2_invert_and_scale_kernel(const float* __restrict__ G_cum, int seq_len, int num_v_heads,
                                                      float* __restrict__ A_raw_inout, float* __restrict__ QK_inout) {
  const int slice = static_cast<int>(blockIdx.x);
  const int c = slice / num_v_heads;
  const int L_chunk = min(kWyChunk, seq_len - c * kWyChunk);
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ float s_g[kWyChunk];
  __shared__ float s_M[kWyChunk][kWyChunk + 1];
  __shared__ float s_T[kWyChunk][kWyChunk + 1];

  s_g[tid] = G_cum[static_cast<std::size_t>(slice) * kWyChunk + tid];
  __syncthreads();

  float* a_slice = A_raw_inout + static_cast<std::size_t>(slice) * (kWyChunk * kWyChunk);
  float* qk_slice = QK_inout + static_cast<std::size_t>(slice) * (kWyChunk * kWyChunk);

  for (int i = 0; i < kWyChunk; ++i) {
    const bool valid_i = (i < L_chunk);
    const float decay = (valid_i && tid <= i) ? expf(s_g[i] - s_g[tid]) : 0.0f;
    s_M[i][tid] = (valid_i && tid < i) ? (a_slice[i * kWyChunk + tid] * decay) : 0.0f;
    qk_slice[i * kWyChunk + tid] = (valid_i && tid <= i) ? (qk_slice[i * kWyChunk + tid] * decay) : 0.0f;
    s_T[i][tid] = (i == tid) ? 1.0f : 0.0f;
  }
  __syncthreads();

  for (int i = 1; i < L_chunk; ++i) {
    if (tid < i) {
      float acc = 0.0f;
      for (int k = tid; k < i; ++k) {
        acc += s_M[i][k] * s_T[k][tid];
      }
      s_T[i][tid] = -acc;
    }
    __syncthreads();
  }

  for (int i = 0; i < kWyChunk; ++i) {
    a_slice[i * kWyChunk + tid] = s_T[i][tid];
  }
}

// Stage 2b: In-place decay scaling Q_chk -> Q_g (exp(G_i)) and K_chk -> K_end (exp(G_end - G_i)).
__global__ void gdn_wy_stage2b_scale_qk_kernel(const float* __restrict__ G_cum, const float* __restrict__ G_end,
                                               int seq_len, int num_v_heads, int k_dim, float* __restrict__ Q_inout,
                                               float* __restrict__ K_inout) {
  const int slice = static_cast<int>(blockIdx.x);
  const int c = slice / num_v_heads;
  const int L_chunk = min(kWyChunk, seq_len - c * kWyChunk);

  __shared__ float s_g[kWyChunk];
  if (threadIdx.x < kWyChunk) {
    s_g[threadIdx.x] = G_cum[static_cast<std::size_t>(slice) * kWyChunk + threadIdx.x];
  }
  __syncthreads();

  const float g_end = G_end[slice];
  const std::size_t base_k = static_cast<std::size_t>(slice) * kWyChunk * static_cast<std::size_t>(k_dim);
  for (int i = 0; i < L_chunk; ++i) {
    const float eg = expf(s_g[i]);
    const float eg_end = expf(g_end - s_g[i]);
    const std::size_t off = base_k + static_cast<std::size_t>(i) * static_cast<std::size_t>(k_dim);
    for (int d = static_cast<int>(threadIdx.x); d < k_dim; d += static_cast<int>(blockDim.x)) {
      Q_inout[off + d] *= eg;
      K_inout[off + d] *= eg_end;
    }
  }
}

// Stage 4 helper: Snapshot incoming chunk state S -> H_all[c] and decay S *= exp(G_end[c]).
__global__ void gdn_wy_stage4_snapshot_and_decay_state_kernel(float* __restrict__ S, float* __restrict__ H_all_c,
                                                              const float* __restrict__ G_end_c, int num_v_heads,
                                                              std::size_t state_elems) {
  const int vh = static_cast<int>(blockIdx.y);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vh >= num_v_heads || idx >= state_elems) return;
  const std::size_t off = static_cast<std::size_t>(vh) * state_elems + idx;
  const float s_old = S[off];
  H_all_c[off] = s_old;
  S[off] = s_old * expf(G_end_c[vh]);
}

// Stage 5: RMSNorm + SiLU(z) gating and scatter from [c, vh, i, vd] -> [t, vh, vd].
// Grid: seq_len * num_v_heads (1D, avoids gridDim.y cap).
__global__ void gdn_wy_stage5_rmsnorm_scatter_kernel(const float* __restrict__ O_chk, const float* __restrict__ z_seq,
                                                     const float* __restrict__ norm_weight, float rms_eps, int seq_len,
                                                     int num_v_heads, int v_dim, float* __restrict__ out_seq) {
  const int blk = static_cast<int>(blockIdx.x);
  const int t = blk / num_v_heads;
  const int vh = blk % num_v_heads;
  if (t >= seq_len) return;
  const int c = t / kWyChunk;
  const int i = t - c * kWyChunk;
  const std::size_t slice = static_cast<std::size_t>(c) * static_cast<std::size_t>(num_v_heads) + vh;
  const float* core = O_chk + (slice * kWyChunk + static_cast<std::size_t>(i)) * static_cast<std::size_t>(v_dim);
  const std::size_t zv_off =
      (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_v_heads) + vh) * static_cast<std::size_t>(v_dim);

  float sq_sum = 0.0f;
  for (int vd = static_cast<int>(threadIdx.x); vd < v_dim; vd += static_cast<int>(blockDim.x)) {
    const float v = core[vd];
    sq_sum += v * v;
  }
  sq_sum = warp_sum(sq_sum);
  __shared__ float s_red[8];
  if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq_sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.0f;
    const int wcount = static_cast<int>(blockDim.x >> 5);
    for (int w = 0; w < wcount; ++w) tot += s_red[w];
    s_red[0] = rsqrtf(tot / static_cast<float>(v_dim) + rms_eps);
  }
  __syncthreads();

  const float inv_rms = s_red[0];
  for (int vd = static_cast<int>(threadIdx.x); vd < v_dim; vd += static_cast<int>(blockDim.x)) {
    const float zv = z_seq[zv_off + vd];
    out_seq[zv_off + vd] = norm_weight[vd] * (core[vd] * inv_rms) * dev_silu(zv);
  }
}


// ---- Phase 5 Batched Graph-Capture-Safe Single-Token Decode Kernels ----

__global__ void causal_conv1d_silu_ring_step_kernel(const float* __restrict__ x_in,
                                                    const float* __restrict__ conv_weight, int conv_dim,
                                                    int kernel_size, float* __restrict__ conv_ring,
                                                    float* __restrict__ out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  const int ring_len = kernel_size - 1;
  const float* w = conv_weight + static_cast<std::size_t>(c) * kernel_size;
  const float x_cur = x_in[c];
  float acc = 0.0f;
  if (ring_len > 0) {
    int* hp = reinterpret_cast<int*>(conv_ring + static_cast<std::size_t>(ring_len) * conv_dim) + c;
    const int head = *hp;
    for (int k = 0; k < ring_len; ++k) {
      int slot = head + k;
      if (slot >= ring_len) slot -= ring_len;
      acc += conv_ring[static_cast<std::size_t>(slot) * conv_dim + c] * w[k];
    }
    acc += x_cur * w[ring_len];
    conv_ring[static_cast<std::size_t>(head) * conv_dim + c] = x_cur;
    int nh = head + 1;
    if (nh >= ring_len) nh -= ring_len;
    *hp = nh;
  } else {
    acc = x_cur * w[0];
  }
  out[c] = dev_silu(acc);
}

__global__ void causal_conv1d_silu_ring_prefill_2d_kernel(const float* __restrict__ x_seq,
                                                          const float* __restrict__ conv_weight,
                                                          const float* __restrict__ conv_ring_in, int seq_len,
                                                          int conv_dim, int kernel_size,
                                                          float* __restrict__ out_seq) {
  constexpr int kTileT = 16;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim || seq_len <= 0) return;
  const int ring_len = kernel_size - 1;
  const int head =
      (ring_len > 0)
          ? reinterpret_cast<const int*>(conv_ring_in + static_cast<std::size_t>(ring_len) * conv_dim)[c]
          : 0;
  float wreg[8]{};
  const float* w = conv_weight + static_cast<std::size_t>(c) * kernel_size;
  for (int k = 0; k < kernel_size; ++k) wreg[k] = w[k];
  const int stride_t = static_cast<int>(gridDim.y) * kTileT;
  for (int t0 = static_cast<int>(blockIdx.y) * kTileT; t0 < seq_len; t0 += stride_t) {
    const int t_end = min(seq_len, t0 + kTileT);
    float st[8]{};
    for (int k = 1; k < kernel_size; ++k) {
      const int src_t = t0 - kernel_size + k;
      if (src_t < 0) {
        int slot = head + ring_len + src_t;
        while (slot < 0) slot += ring_len;
        while (slot >= ring_len) slot -= ring_len;
        st[k] = conv_ring_in[static_cast<std::size_t>(slot) * conv_dim + c];
      } else {
        st[k] = x_seq[static_cast<std::size_t>(src_t) * conv_dim + c];
      }
    }
    for (int t = t0; t < t_end; ++t) {
      for (int k = 0; k < kernel_size - 1; ++k) st[k] = st[k + 1];
      st[kernel_size - 1] = x_seq[static_cast<std::size_t>(t) * conv_dim + c];
      float acc = 0.0f;
      for (int k = 0; k < kernel_size; ++k) acc += st[k] * wreg[k];
      out_seq[static_cast<std::size_t>(t) * conv_dim + c] = dev_silu(acc);
    }
  }
}

__global__ void causal_conv1d_silu_ring_update_kernel(const float* __restrict__ x_seq, int seq_len, int conv_dim,
                                                      int kernel_size, float* __restrict__ conv_ring) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int ring_len = kernel_size - 1;
  if (c >= conv_dim || seq_len <= 0 || ring_len <= 0) return;
  int* hp = reinterpret_cast<int*>(conv_ring + static_cast<std::size_t>(ring_len) * conv_dim) + c;
  const int head = *hp;
  const int n_up = min(seq_len, ring_len);
  const int t_start = seq_len - n_up;
  for (int t = t_start; t < seq_len; ++t) {
    const int slot = (head + t) % ring_len;
    conv_ring[static_cast<std::size_t>(slot) * conv_dim + c] = x_seq[static_cast<std::size_t>(t) * conv_dim + c];
  }
  *hp = (head + seq_len) % ring_len;
}

__global__ void causal_conv1d_silu_ring_decode_batch_kernel(const float* __restrict__ x_batch,
                                                            const float* __restrict__ conv_weight, int batch,
                                                            int conv_dim, int kernel_size,
                                                            float* const* __restrict__ conv_ring_ptrs,
                                                            float* __restrict__ out_batch) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= conv_dim || b >= batch) return;
  float* ring = conv_ring_ptrs[b];
  const int ring_len = kernel_size - 1;
  const float* w = conv_weight + static_cast<std::size_t>(c) * kernel_size;
  const std::size_t off = static_cast<std::size_t>(b) * conv_dim + c;
  const float x_cur = x_batch[off];
  float acc = 0.0f;
  if (ring_len > 0) {
    int* hp = reinterpret_cast<int*>(ring + static_cast<std::size_t>(ring_len) * conv_dim) + c;
    const int head = *hp;
    for (int k = 0; k < ring_len; ++k) {
      int slot = head + k;
      if (slot >= ring_len) slot -= ring_len;
      acc += ring[static_cast<std::size_t>(slot) * conv_dim + c] * w[k];
    }
    acc += x_cur * w[ring_len];
    ring[static_cast<std::size_t>(head) * conv_dim + c] = x_cur;
    int nh = head + 1;
    if (nh >= ring_len) nh -= ring_len;
    *hp = nh;
  } else {
    acc = x_cur * w[0];
  }
  out_batch[off] = dev_silu(acc);
}

__global__ void causal_conv1d_silu_decode_batch_f32_kernel(const float* __restrict__ x_batch,
                                                           const float* __restrict__ conv_weight, int batch,
                                                           int conv_dim, int kernel_size,
                                                           float* const* __restrict__ conv_state_ptrs,
                                                           float* __restrict__ out_batch) {
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (b >= batch || c >= conv_dim) return;

  float* conv_state = conv_state_ptrs[b];
  const int base = c * kernel_size;
  float st[8]{};
  for (int k = 0; k + 1 < kernel_size; ++k) {
    st[k] = conv_state[base + k + 1];
  }
  const std::size_t io_idx = static_cast<std::size_t>(b) * static_cast<std::size_t>(conv_dim) + c;
  st[kernel_size - 1] = x_batch[io_idx];
  float acc = 0.0f;
  for (int k = 0; k < kernel_size; ++k) {
    acc += st[k] * conv_weight[base + k];
    conv_state[base + k] = st[k];
  }
  out_batch[io_idx] = dev_silu(acc);
}

__global__ void gdn_decode_step_batch_f32_kernel(
    const float* __restrict__ q_norm, const float* __restrict__ k_norm, const float* __restrict__ conv_out_batch,
    const float* __restrict__ z_batch, const float* __restrict__ a_batch, const float* __restrict__ b_batch,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ norm_weight,
    float rms_eps, int batch, int num_k_heads, int num_v_heads, int k_dim, int v_dim,
    float* const* __restrict__ rec_state_ptrs, float* __restrict__ out_batch) {
  const int vh = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (b >= batch || vh >= num_v_heads) return;

  const int repeat_factor = num_v_heads / num_k_heads;
  const int kh = vh / repeat_factor;
  const int kd_total = num_k_heads * k_dim;
  const int vd_total = num_v_heads * v_dim;
  const int cd = 2 * kd_total + vd_total;

  __shared__ float sqh[256];
  __shared__ float skh[256];
  __shared__ float s_core[512];
  __shared__ float s_red[8];

  const std::size_t qk_off =
      (static_cast<std::size_t>(b) * static_cast<std::size_t>(num_k_heads) + kh) * static_cast<std::size_t>(k_dim);
  for (int d = static_cast<int>(threadIdx.x); d < k_dim; d += static_cast<int>(blockDim.x)) {
    sqh[d] = q_norm[qk_off + d];
    skh[d] = k_norm[qk_off + d];
  }
  __syncthreads();

  const std::size_t state_elems = static_cast<std::size_t>(k_dim) * static_cast<std::size_t>(v_dim);
  float* state = rec_state_ptrs[b] + static_cast<std::size_t>(vh) * state_elems;

  const std::size_t ab_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(num_v_heads) + vh;
  const float beta = 1.0f / (1.0f + expf(-b_batch[ab_off]));
  const float g = (-expf(a_log[vh])) * dev_softplus(a_batch[ab_off] + dt_bias[vh]);
  const float decay = expf(g);

  const std::size_t v_in_off =
      static_cast<std::size_t>(b) * static_cast<std::size_t>(cd) + static_cast<std::size_t>(2 * kd_total + vh * v_dim);
  const std::size_t zv_off =
      static_cast<std::size_t>(b) * static_cast<std::size_t>(vd_total) + static_cast<std::size_t>(vh * v_dim);

  float sq_sum = 0.0f;
  for (int vd = static_cast<int>(threadIdx.x); vd < v_dim; vd += static_cast<int>(blockDim.x)) {
    float kv_mem = 0.0f;
    for (int kd = 0; kd < k_dim; ++kd) {
      kv_mem += (state[static_cast<std::size_t>(kd) * static_cast<std::size_t>(v_dim) + vd] * decay) * skh[kd];
    }
    const float delta = (conv_out_batch[v_in_off + vd] - kv_mem) * beta;
    float core_vd = 0.0f;
    for (int kd = 0; kd < k_dim; ++kd) {
      const std::size_t idx = static_cast<std::size_t>(kd) * static_cast<std::size_t>(v_dim) + vd;
      const float ns = state[idx] * decay + skh[kd] * delta;
      state[idx] = ns;
      core_vd += ns * sqh[kd];
    }
    s_core[vd] = core_vd;
    sq_sum += core_vd * core_vd;
  }

  sq_sum = warp_sum(sq_sum);
  if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq_sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.0f;
    const int wcount = static_cast<int>(blockDim.x >> 5);
    for (int i = 0; i < wcount; ++i) tot += s_red[i];
    s_red[0] = rsqrtf(tot / static_cast<float>(v_dim) + rms_eps);
  }
  __syncthreads();

  const float inv_rms = s_red[0];
  for (int vd = static_cast<int>(threadIdx.x); vd < v_dim; vd += static_cast<int>(blockDim.x)) {
    const float zv = z_batch[zv_off + vd];
    out_batch[zv_off + vd] = norm_weight[vd] * (s_core[vd] * inv_rms) * dev_silu(zv);
  }
}

// Single-pass 512-thread register-tiled GDN decode specialization for k_dim=128, v_dim=128:
// 4 threads cooperate per vd (32 contiguous kd elements per thread in registers -> 1 DRAM read + 1 DRAM write
// of state[128,128], 4x active warps per SM vs 2-pass kernel, zero register spill).
__global__ void gdn_decode_step_batch_128x128_f32_kernel(
    const float* __restrict__ q_norm, const float* __restrict__ k_norm, const float* __restrict__ conv_out_batch,
    const float* __restrict__ z_batch, const float* __restrict__ a_batch, const float* __restrict__ b_batch,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ norm_weight,
    float rms_eps, int batch, int num_k_heads, int num_v_heads, float* const* __restrict__ rec_state_ptrs,
    float* __restrict__ out_batch) {
  const int vh = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (b >= batch || vh >= num_v_heads) return;

  const int repeat_factor = num_v_heads / num_k_heads;
  const int kh = vh / repeat_factor;
  const int kd_total = num_k_heads * 128;
  const int vd_total = num_v_heads * 128;
  const int cd = 2 * kd_total + vd_total;

  __shared__ float sqh[128];
  __shared__ float skh[128];
  __shared__ float s_part[4][128];
  __shared__ float s_red[4];

  const int tid = static_cast<int>(threadIdx.x);
  const int tk = tid >> 7;   // 0..3
  const int vd = tid & 127;  // 0..127

  const std::size_t qk_off =
      (static_cast<std::size_t>(b) * static_cast<std::size_t>(num_k_heads) + kh) * 128u;
  if (tid < 128) {
    sqh[tid] = q_norm[qk_off + tid];
    skh[tid] = k_norm[qk_off + tid];
  }
  __syncthreads();

  float* state = rec_state_ptrs[b] + static_cast<std::size_t>(vh) * (128u * 128u);
  const std::size_t ab_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(num_v_heads) + vh;
  const float beta = 1.0f / (1.0f + expf(-b_batch[ab_off]));
  const float g = (-expf(a_log[vh])) * dev_softplus(a_batch[ab_off] + dt_bias[vh]);
  const float decay = expf(g);

  const int k0 = tk * 32;
  float s_reg[32];
  float kv_part = 0.0f;
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int kd = k0 + i;
    const float s_dec = state[static_cast<std::size_t>(kd) * 128u + vd] * decay;
    s_reg[i] = s_dec;
    kv_part = fmaf(s_dec, skh[kd], kv_part);
  }
  s_part[tk][vd] = kv_part;
  __syncthreads();

  const std::size_t v_in_off =
      static_cast<std::size_t>(b) * static_cast<std::size_t>(cd) + static_cast<std::size_t>(2 * kd_total + vh * 128);
  const float kv_mem = (s_part[0][vd] + s_part[1][vd]) + (s_part[2][vd] + s_part[3][vd]);
  __syncthreads();
  const float delta = (conv_out_batch[v_in_off + vd] - kv_mem) * beta;

  float core_part = 0.0f;
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int kd = k0 + i;
    const float ns = fmaf(skh[kd], delta, s_reg[i]);
    state[static_cast<std::size_t>(kd) * 128u + vd] = ns;
    core_part = fmaf(ns, sqh[kd], core_part);
  }
  s_part[tk][vd] = core_part;
  __syncthreads();

  if (tid < 128) {
    const float core_vd = (s_part[0][vd] + s_part[1][vd]) + (s_part[2][vd] + s_part[3][vd]);
    s_part[0][vd] = core_vd;
    float sq = warp_sum(core_vd * core_vd);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
  }
  __syncthreads();
  if (tid == 0) {
    const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
  }
  __syncthreads();
  if (tid < 128) {
    const std::size_t zv_off =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(vd_total) + static_cast<std::size_t>(vh * 128);
    const float zv = z_batch[zv_off + vd];
    out_batch[zv_off + vd] = norm_weight[vd] * (s_part[0][vd] * s_red[0]) * dev_silu(zv);
  }
}

__global__ void full_attn_decode_prep_q_batch_kernel(
    const float* __restrict__ q_with_gate_batch, const std::uint16_t* __restrict__ q_norm_w, float rms_eps,
    float rope_theta, const std::int64_t* __restrict__ rope_pos_dev, int batch, int num_heads, int head_dim,
    int rotary_dim, float* __restrict__ q_out, float* __restrict__ gate_out) {
  const int h = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (b >= batch || h >= num_heads) return;

  __shared__ float smem_q[256];
  __shared__ float smem_red[8];

  const std::size_t src_base =
      (static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads) + h) * static_cast<std::size_t>(2 * head_dim);
  const std::size_t dst_base =
      (static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads) + h) * static_cast<std::size_t>(head_dim);

  float qv = 0.0f;
  if (d < head_dim) {
    qv = q_with_gate_batch[src_base + d];
    gate_out[dst_base + d] = q_with_gate_batch[src_base + head_dim + d];
  }
  float sq = warp_sum(qv * qv);
  if ((d & 31) == 0) smem_red[d >> 5] = sq;
  __syncthreads();
  float tot = (d < 8) ? smem_red[d] : 0.0f;
  if (d < 32) {
    tot = warp_sum(tot);
    if (d == 0) smem_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = smem_red[0];

  if (d < head_dim) {
    smem_q[d] = qv * inv_rms * (1.0f + dev_bf16_to_f32(q_norm_w[d]));
  }
  __syncthreads();

  if (d < head_dim) {
    if (d >= rotary_dim) {
      q_out[dst_base + d] = smem_q[d];
    } else {
      const int half = rotary_dim >> 1;
      const int j = (d < half) ? d : (d - half);
      float c = 1.0f, s = 0.0f;
      dev_rope_neox_cos_sin_fp64(rope_pos_dev[b], j, rotary_dim, rope_theta, c, s);
      const float x0 = smem_q[j];
      const float x1 = smem_q[j + half];
      q_out[dst_base + d] = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
  }
}

template <typename KvT = std::uint16_t>
__global__ void full_attn_decode_prep_kv_batch_kernel(
    const float* __restrict__ k_raw_batch, const float* __restrict__ v_in_batch,
    const std::uint16_t* __restrict__ k_norm_w, float rms_eps, float rope_theta,
    const int* __restrict__ phys_pos_dev, const std::int64_t* __restrict__ rope_pos_dev, int batch, int num_kv_heads,
    int head_dim, int rotary_dim, KvT* const* __restrict__ k_cache_ptrs,
    KvT* const* __restrict__ v_cache_ptrs) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (b >= batch || kvh >= num_kv_heads) return;

  __shared__ float smem_k[256];
  __shared__ float smem_red[8];

  const int kv_stride = num_kv_heads * head_dim;
  const std::size_t src_base =
      (static_cast<std::size_t>(b) * static_cast<std::size_t>(num_kv_heads) + kvh) * static_cast<std::size_t>(head_dim);

  float kv = (d < head_dim) ? k_raw_batch[src_base + d] : 0.0f;
  float sq = warp_sum(kv * kv);
  if ((d & 31) == 0) smem_red[d >> 5] = sq;
  __syncthreads();
  float tot = (d < 8) ? smem_red[d] : 0.0f;
  if (d < 32) {
    tot = warp_sum(tot);
    if (d == 0) smem_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = smem_red[0];

  if (d < head_dim) {
    smem_k[d] = kv * inv_rms * (1.0f + dev_bf16_to_f32(k_norm_w[d]));
  }
  __syncthreads();

  if (d < head_dim) {
    float k_rot = smem_k[d];
    if (d < rotary_dim) {
      const int half = rotary_dim >> 1;
      const int j = (d < half) ? d : (d - half);
      float c = 1.0f, s = 0.0f;
      dev_rope_neox_cos_sin_fp64(rope_pos_dev[b], j, rotary_dim, rope_theta, c, s);
      const float x0 = smem_k[j];
      const float x1 = smem_k[j + half];
      k_rot = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    const std::size_t dst_off =
        static_cast<std::size_t>(phys_pos_dev[b]) * static_cast<std::size_t>(kv_stride) +
        static_cast<std::size_t>(kvh * head_dim + d);
    k_cache_ptrs[b][dst_off] = dev_f32_to_kv<KvT>(k_rot);
    v_cache_ptrs[b][dst_off] = dev_f32_to_kv<KvT>(v_in_batch[src_base + d]);
  }
}

template <int G_PER_WARP, int WARPS_PER_KV, typename KvT = std::uint16_t>
__global__ void qwen38_gqa_attn_decode_batch_splitk_kernel(
    const float* __restrict__ q_batch, KvT* const* __restrict__ k_cache_ptrs,
    KvT* const* __restrict__ v_cache_ptrs, const int* __restrict__ phys_pos_dev, int batch, int num_heads,
    int num_kv_heads, float* __restrict__ split_scratch) {
  const int split = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (split >= kQwen38DecodeBatchSplits || kvh >= num_kv_heads || b >= batch || warp >= WARPS_PER_KV) return;

  constexpr int kGroup = G_PER_WARP * WARPS_PER_KV;
  const int h_base = kvh * kGroup + warp * G_PER_WARP;
  const int d0 = lane * 8;
  const std::int64_t kv_len_64 = static_cast<std::int64_t>(phys_pos_dev[b]) + 1;
  if (kv_len_64 <= 0) return;
  const std::int64_t per_split_64 =
      max(static_cast<std::int64_t>(32),
          (kv_len_64 + static_cast<std::int64_t>(kQwen38DecodeBatchSplits) - 1) / kQwen38DecodeBatchSplits);
  const std::int64_t t_start_64 = static_cast<std::int64_t>(split) * per_split_64;
  const std::int64_t t_end_64 = min(kv_len_64, t_start_64 + per_split_64);

  const std::size_t scratch_b_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads);
  if (t_start_64 >= kv_len_64) return;

  const float* q_row = q_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads) * kQwenAttnHeadDim;
  const KvT* k_cache = k_cache_ptrs[b];
  const KvT* v_cache = v_cache_ptrs[b];
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * kQwenAttnHeadDim;
  const std::size_t kvh_off = static_cast<std::size_t>(kvh) * kQwenAttnHeadDim + d0;
  const float scale = rsqrtf(static_cast<float>(kQwenAttnHeadDim));

  float q_reg[G_PER_WARP][8];
  float o_blk[G_PER_WARP][8];
  float m_blk[G_PER_WARP];
  float l_blk[G_PER_WARP];
#pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    load_f32x8(q_row + static_cast<std::size_t>(h_base + g) * kQwenAttnHeadDim + d0, q_reg[g]);
#pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[g][j] *= scale;
    m_blk[g] = -INFINITY;
    l_blk[g] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) o_blk[g][j] = 0.0f;
  }

  for (std::int64_t t = t_start_64; t < t_end_64; ++t) {
    const std::size_t off = static_cast<std::size_t>(t) * kv_stride + kvh_off;
    float kf[8], vf[8];
    load_kv8_to_f32(k_cache + off, kf);
    load_kv8_to_f32(v_cache + off, vf);

#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const float score = warp_dot_8(q_reg[g], kf);
      // All 32 lanes hold identical score and m_blk[g] (warp-uniform branch).
      if (t == t_start_64 || score > m_blk[g]) {
        const float alpha = (t == t_start_64) ? 0.0f : __expf(m_blk[g] - score);
        l_blk[g] = fmaf(l_blk[g], alpha, 1.0f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          o_blk[g][j] = fmaf(o_blk[g][j], alpha, vf[j]);
        }
        m_blk[g] = score;
      } else {
        const float p = (score == m_blk[g]) ? 1.0f : __expf(score - m_blk[g]);
        l_blk[g] += p;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          o_blk[g][j] = fmaf(p, vf[j], o_blk[g][j]);
        }
      }
    }
  }

#pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    float* dst = split_scratch +
                 ((scratch_b_base + static_cast<std::size_t>(h_base + g)) *
                      static_cast<std::size_t>(kQwen38DecodeBatchSplits) +
                  static_cast<std::size_t>(split)) *
                     kQwenAttnPartStride;
    store_f32x8(dst + d0, o_blk[g]);
    if (lane == 0) {
      dst[kQwenAttnHeadDim] = m_blk[g];
      dst[kQwenAttnHeadDim + 1] = l_blk[g];
    }
  }
}

// Specialized group=6 (e.g. Qwen3.8 24 Q heads / 4 KV heads, head_dim=256) 4-warp strided split-K decode kernel.
// Each warp covers all 6 Q heads per KV head so every (K[t], V[t]) token is read once (halving HBM traffic vs 2-warp
// Q-split), strides t += 4 across 4 warps with 1-step software prefetch, and merges the 4 warp partials in SMEM.
template <typename KvT = std::uint16_t>
__global__ __launch_bounds__(128, 2) void qwen38_gqa_attn_decode_batch_splitk_g6_w4_kernel(
    const float* __restrict__ q_batch, KvT* const* __restrict__ k_cache_ptrs,
    KvT* const* __restrict__ v_cache_ptrs, const int* __restrict__ phys_pos_dev, int batch, int num_heads,
    int num_kv_heads, float* __restrict__ split_scratch) {
  const int split = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (split >= kQwen38DecodeBatchSplits || kvh >= num_kv_heads || b >= batch) return;

  const std::int64_t kv_len_64 = static_cast<std::int64_t>(phys_pos_dev[b]) + 1;
  if (kv_len_64 <= 0) return;
  const std::int64_t per_split_64 =
      max(static_cast<std::int64_t>(32),
          (kv_len_64 + static_cast<std::int64_t>(kQwen38DecodeBatchSplits) - 1) / kQwen38DecodeBatchSplits);
  const std::int64_t t_start_64 = static_cast<std::int64_t>(split) * per_split_64;
  const std::int64_t t_end_64 = min(kv_len_64, t_start_64 + per_split_64);
  if (t_start_64 >= kv_len_64) return;

  const int h_base = kvh * 6;
  const int d0 = lane * 8;
  const std::size_t scratch_b_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads);
  const float* q_row = q_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads) * kQwenAttnHeadDim;
  const KvT* k_cache = k_cache_ptrs[b];
  const KvT* v_cache = v_cache_ptrs[b];
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * kQwenAttnHeadDim;
  const std::size_t kvh_off = static_cast<std::size_t>(kvh) * kQwenAttnHeadDim + d0;
  const float scale = rsqrtf(static_cast<float>(kQwenAttnHeadDim));

  float q_reg[6][8];
  float o_blk[6][8];
  float m_blk[6];
  float l_blk[6];
#pragma unroll
  for (int g = 0; g < 6; ++g) {
    load_f32x8(q_row + static_cast<std::size_t>(h_base + g) * kQwenAttnHeadDim + d0, q_reg[g]);
#pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[g][j] *= scale;
    m_blk[g] = -INFINITY;
    l_blk[g] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) o_blk[g][j] = 0.0f;
  }

  const std::int64_t t0 = t_start_64 + static_cast<std::int64_t>(warp);
  const int has_tok = (t0 < t_end_64) ? 1 : 0;
  if (has_tok) {
    const std::size_t off0 = static_cast<std::size_t>(t0) * kv_stride + kvh_off;
    auto next_k = ldg_raw_kv8(k_cache + off0);
    auto next_v = ldg_raw_kv8(v_cache + off0);

    for (std::int64_t t = t0; t < t_end_64; t += 4) {
      const auto cur_k = next_k;
      const auto cur_v = next_v;
      const std::int64_t t_next = t + 4;
      if (t_next < t_end_64) {
        const std::size_t off_next = static_cast<std::size_t>(t_next) * kv_stride + kvh_off;
        next_k = ldg_raw_kv8(k_cache + off_next);
        next_v = ldg_raw_kv8(v_cache + off_next);
      }

      float kf[8], vf[8];
      unpack_raw_kv8(cur_k, kf);
      unpack_raw_kv8(cur_v, vf);
      const bool first = (t == t0);
#pragma unroll
      for (int g = 0; g < 6; ++g) {
        const float score = warp_dot_8(q_reg[g], kf);
        if (first) {
          m_blk[g] = score;
          l_blk[g] = 1.0f;
#pragma unroll
          for (int j = 0; j < 8; ++j) o_blk[g][j] = vf[j];
        } else if (score > m_blk[g]) {
          const float alpha = __expf(m_blk[g] - score);
          l_blk[g] = fmaf(l_blk[g], alpha, 1.0f);
#pragma unroll
          for (int j = 0; j < 8; ++j) o_blk[g][j] = fmaf(o_blk[g][j], alpha, vf[j]);
          m_blk[g] = score;
        } else {
          const float p = (score == m_blk[g]) ? 1.0f : __expf(score - m_blk[g]);
          l_blk[g] += p;
#pragma unroll
          for (int j = 0; j < 8; ++j) o_blk[g][j] = fmaf(p, vf[j], o_blk[g][j]);
        }
      }
    }
  }

  alignas(16) __shared__ float s_o[4][kQwenAttnHeadDim];
  __shared__ float s_m[4];
  __shared__ float s_l[4];
  __shared__ int s_has[4];
  if (lane == 0) s_has[warp] = has_tok;

#pragma unroll
  for (int g = 0; g < 6; ++g) {
    store_f32x8(&s_o[warp][d0], o_blk[g]);
    if (lane == 0) {
      s_m[warp] = m_blk[g];
      s_l[warp] = l_blk[g];
    }
    __syncthreads();
    if (warp == 0) {
      float m_max = -INFINITY;
      bool any_nan = false;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (!s_has[w]) continue;
        const float mw = s_m[w];
        if (isnan(mw)) {
          any_nan = true;
        } else if (mw > m_max) {
          m_max = mw;
        }
      }
      if (any_nan) m_max = NAN;

      float alpha_w[4];
      float l_tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (s_has[w]) {
          alpha_w[w] = (s_m[w] == m_max) ? 1.0f : __expf(s_m[w] - m_max);
          l_tot = fmaf(s_l[w], alpha_w[w], l_tot);
        } else {
          alpha_w[w] = 0.0f;
        }
      }

      float o_tot[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) o_tot[j] = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (s_has[w]) {
          float ow[8];
          load_f32x8(&s_o[w][d0], ow);
          const float aw = alpha_w[w];
#pragma unroll
          for (int j = 0; j < 8; ++j) o_tot[j] = fmaf(ow[j], aw, o_tot[j]);
        }
      }

      float* dst = split_scratch +
                   ((scratch_b_base + static_cast<std::size_t>(h_base + g)) *
                        static_cast<std::size_t>(kQwen38DecodeBatchSplits) +
                    static_cast<std::size_t>(split)) *
                       kQwenAttnPartStride;
      store_f32x8(dst + d0, o_tot);
      if (lane == 0) {
        dst[kQwenAttnHeadDim] = m_max;
        dst[kQwenAttnHeadDim + 1] = l_tot;
      }
    }
    if (g + 1 < 6) __syncthreads();
  }
}

__global__ void qwen38_gqa_attn_decode_batch_combine_kernel(const float* __restrict__ split_scratch,
                                                            const float* __restrict__ gate_batch,
                                                            const int* __restrict__ phys_pos_dev, int batch,
                                                            int num_heads, float* __restrict__ out_batch) {
  const int h = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (b >= batch || h >= num_heads || d >= kQwenAttnHeadDim) return;

  const std::int64_t kv_len_64 = static_cast<std::int64_t>(phys_pos_dev[b]) + 1;
  if (kv_len_64 <= 0) return;
  const std::int64_t per_split_64 =
      max(static_cast<std::int64_t>(32),
          (kv_len_64 + static_cast<std::int64_t>(kQwen38DecodeBatchSplits) - 1) / kQwen38DecodeBatchSplits);
  const int active_splits = static_cast<int>((kv_len_64 + per_split_64 - 1) / per_split_64);

  const std::size_t hb = static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads) + h;
  const float* base = split_scratch + hb * static_cast<std::size_t>(kQwen38DecodeBatchSplits) * kQwenAttnPartStride;

  static_assert(kQwen38DecodeBatchSplits <= kQwenAttnHeadDim,
                "qwen38_gqa_attn_decode_batch_combine_kernel assumes 256 threads cover all splits");
  __shared__ float s_w[kQwen38DecodeBatchSplits];
  __shared__ float s_red[8];
  __shared__ int s_nan[8];
  __shared__ float s_m_max;
  __shared__ float s_inv_l;

  // Cooperatively reduce global max(m_s) and sum(l_s * exp(m_s - m_max)) across active splits.
  // Propagate NaN fail-closed and avoid exp(-inf - (-inf)) when all splits hold -INFINITY.
  const int lane = d & 31;
  const int warp = d >> 5;
  float m_d = -INFINITY;
  float l_d = 0.0f;
  int has_nan = 0;
  if (d < active_splits) {
    const float* p = base + static_cast<std::size_t>(d) * kQwenAttnPartStride;
    l_d = p[kQwenAttnHeadDim + 1];
    const float m_raw = p[kQwenAttnHeadDim];
    if (isnan(l_d) || (l_d != 0.0f && isnan(m_raw))) {
      has_nan = 1;
    } else if (l_d > 0.0f) {
      m_d = m_raw;
    }
  }
  float wm = m_d;
  int wn = has_nan;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    wm = fmaxf(wm, __shfl_down_sync(0xffffffffu, wm, off));
    wn |= __shfl_down_sync(0xffffffffu, wn, off);
  }
  if (lane == 0) {
    s_red[warp] = wm;
    s_nan[warp] = wn;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : -INFINITY;
    int vn = (lane < 8) ? s_nan[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
      vn |= __shfl_down_sync(0xffffffffu, vn, off);
    }
    if (lane == 0) s_m_max = vn ? NAN : v;
  }
  __syncthreads();

  const float m_max = s_m_max;
  const float w_d = (d < active_splits && l_d != 0.0f) ? ((m_d == m_max) ? 1.0f : expf(m_d - m_max)) : 0.0f;
  if (d < active_splits) s_w[d] = w_d;
  float wl = l_d * w_d;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) wl += __shfl_down_sync(0xffffffffu, wl, off);
  if (lane == 0) s_red[warp] = wl;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) s_inv_l = isnan(v) ? NAN : ((v > 0.0f) ? (1.0f / v) : 0.0f);
  }
  __syncthreads();

  float o_acc = 0.0f;
  for (int s = 0; s < active_splits; ++s) {
    const float w = s_w[s];
    o_acc = fmaf(w, base[static_cast<std::size_t>(s) * kQwenAttnPartStride + d], o_acc);
  }

  const std::size_t off = hb * kQwenAttnHeadDim + d;
  const float gv = 1.0f / (1.0f + expf(-gate_batch[off]));
  out_batch[off] = (o_acc * s_inv_l) * gv;
}

template <typename KvT = std::uint16_t>
__global__ void qwen38_gqa_attn_decode_batch_generic_kernel(
    const float* __restrict__ q_batch, const float* __restrict__ gate_batch,
    KvT* const* __restrict__ k_cache_ptrs, KvT* const* __restrict__ v_cache_ptrs,
    const int* __restrict__ phys_pos_dev, int batch, int num_heads, int num_kv_heads, int head_dim,
    float* __restrict__ out_batch) {
  const int h = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (b >= batch || h >= num_heads) return;

  __shared__ float s_q[256];
  __shared__ float s_red[8];
  __shared__ float s_score;

  const int group = num_heads / num_kv_heads;
  const int kvh = h / group;
  const std::int64_t kv_len = static_cast<std::int64_t>(phys_pos_dev[b]) + 1;
  if (kv_len <= 0) return;
  const std::size_t q_base =
      (static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads) + h) * static_cast<std::size_t>(head_dim);
  const KvT* k_cache = k_cache_ptrs[b];
  const KvT* v_cache = v_cache_ptrs[b];
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(head_dim);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  // Pre-scale Q to match the split-K decode kernels so finite large-K inputs never overflow differently.
  const float qd = (d < head_dim) ? (q_batch[q_base + d] * scale) : 0.0f;
  if (d < head_dim) s_q[d] = qd;
  __syncthreads();

  float m_acc = -INFINITY;
  float l_acc = 0.0f;
  float o_acc = 0.0f;
  for (std::int64_t t = 0; t < kv_len; ++t) {
    const std::size_t kv_off = static_cast<std::size_t>(t) * kv_stride + static_cast<std::size_t>(kvh * head_dim);
    const float prod = (d < head_dim) ? (s_q[d] * dev_kv_to_f32(k_cache[kv_off + d])) : 0.0f;
    float sum = warp_sum(prod);
    if ((d & 31) == 0) s_red[d >> 5] = sum;
    __syncthreads();
    if (d < 32) {
      float tot = (d < 8) ? s_red[d] : 0.0f;
      tot = warp_sum(tot);
      if (d == 0) s_score = tot;
    }
    __syncthreads();
    const float sc = s_score;
    const float m_new = (t == 0) ? sc : ((isnan(m_acc) || isnan(sc)) ? NAN : fmaxf(m_acc, sc));
    const float alpha = (t == 0) ? 0.0f : ((m_acc == m_new) ? 1.0f : expf(m_acc - m_new));
    const float p = (sc == m_new) ? 1.0f : expf(sc - m_new);
    l_acc = fmaf(l_acc, alpha, p);
    if (d < head_dim) {
      o_acc = fmaf(p, dev_kv_to_f32(v_cache[kv_off + d]), o_acc * alpha);
    }
    m_acc = m_new;
  }
  if (d < head_dim) {
    const float gv = 1.0f / (1.0f + expf(-gate_batch[q_base + d]));
    out_batch[q_base + d] = (o_acc / l_acc) * gv;
  }
}

}  // namespace

void qwen38_cuda_f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, reinterpret_cast<std::uint16_t*>(dst), n);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const std::uint16_t*>(src), dst, n);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_fp8_to_bf16(const std::uint8_t* src_e4m3, __nv_bfloat16* dst_bf16, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  fp8_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src_e4m3, reinterpret_cast<std::uint16_t*>(dst_bf16), n);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_nvfp4_linear_f32(const float* x, const std::uint8_t* w_packed, const std::uint8_t* block_scales_e4m3,
                                  float weight_scale_2, int m, int out_features, int in_features, float* out,
                                  cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features % 16 != 0) throw std::invalid_argument("nvfp4_linear bad shape");
  nvfp4_linear_kernel<float, float><<<dim3((out_features + 3) / 4, m), 128, 0, stream>>>(
      x, w_packed, block_scales_e4m3, weight_scale_2, m, out_features, in_features, out);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_nvfp4_linear_bf16(const __nv_bfloat16* x, const std::uint8_t* w_packed,
                                   const std::uint8_t* block_scales_e4m3, float weight_scale_2, int m, int out_features,
                                   int in_features, __nv_bfloat16* out, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features % 16 != 0) throw std::invalid_argument("nvfp4_linear bad shape");
  nvfp4_linear_kernel<std::uint16_t, std::uint16_t><<<dim3((out_features + 3) / 4, m), 128, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(x), w_packed, block_scales_e4m3, weight_scale_2, m, out_features,
      in_features, reinterpret_cast<std::uint16_t*>(out));
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_fp8_linear_f32(const float* x, const std::uint8_t* w_e4m3, float weight_scale, float input_scale,
                                int m, int out_features, int in_features, float* out, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) throw std::invalid_argument("fp8_linear bad shape");
  fp8_linear_kernel<float><<<dim3((out_features + 3) / 4, m), 128, 0, stream>>>(
      x, w_e4m3, weight_scale, input_scale, m, out_features, in_features, out);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_fp8_linear_bf16(const __nv_bfloat16* x, const std::uint8_t* w_e4m3, float weight_scale,
                                 float input_scale, int m, int out_features, int in_features, __nv_bfloat16* out,
                                 cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) throw std::invalid_argument("fp8_linear bad shape");
  fp8_linear_kernel<std::uint16_t><<<dim3((out_features + 3) / 4, m), 128, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(x), w_e4m3, weight_scale, input_scale, m, out_features, in_features,
      reinterpret_cast<std::uint16_t*>(out));
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_bf16_linear_f32(const float* x, const __nv_bfloat16* w_bf16, int m, int out_features, int in_features,
                                 float* out, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) throw std::invalid_argument("bf16_linear bad shape");
  bf16_linear_kernel<float, float><<<dim3((out_features + 3) / 4, m), 128, 0, stream>>>(
      x, reinterpret_cast<const std::uint16_t*>(w_bf16), m, out_features, in_features, out);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_bf16_linear_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w_bf16, int m, int out_features,
                                  int in_features, __nv_bfloat16* out, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) throw std::invalid_argument("bf16_linear bad shape");
  bf16_linear_kernel<std::uint16_t, std::uint16_t><<<dim3((out_features + 3) / 4, m), 128, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(x), reinterpret_cast<const std::uint16_t*>(w_bf16), m, out_features,
      in_features, reinterpret_cast<std::uint16_t*>(out));
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

namespace {
inline bool has_partial_byte_overlap(const void* a, const void* b, std::size_t bytes) noexcept {
  if (a == b || bytes == 0u) return false;
  const auto pa = reinterpret_cast<std::uintptr_t>(a);
  const auto pb = reinterpret_cast<std::uintptr_t>(b);
  return (pa < pb) ? ((pb - pa) < bytes) : ((pa - pb) < bytes);
}
}  // namespace

cudaError_t qwen38_cuda_rmsnorm_zero_centered_f32_checked(const float* x, const __nv_bfloat16* weight_bf16, float eps,
                                                          int m, int dim, float* out, cudaStream_t stream) noexcept {
  if (m <= 0 || dim <= 0) return cudaSuccess;
  const std::size_t nbytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(dim) * sizeof(float);
  if (has_partial_byte_overlap(x, out, nbytes)) return cudaErrorInvalidValue;
  const bool can_vec4 = ((dim & 3) == 0) && (dim <= 8192) &&
                        ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(weight_bf16) & 7u) == 0u);
  if (can_vec4) {
    rmsnorm_zero_centered_f32_vec4_kernel<<<m, 256, 0, stream>>>(
        x, reinterpret_cast<const std::uint16_t*>(weight_bf16), eps, m, dim, out);
  } else {
    rmsnorm_zero_centered_kernel<float><<<m, 256, 0, stream>>>(
        x, reinterpret_cast<const std::uint16_t*>(weight_bf16), eps, m, dim, out);
  }
  return cudaGetLastError();
}

void qwen38_cuda_rmsnorm_zero_centered_f32(const float* x, const __nv_bfloat16* weight_bf16, float eps, int m, int dim,
                                           float* out, cudaStream_t stream) {
  if (m <= 0 || dim <= 0) return;
  const std::size_t nbytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(dim) * sizeof(float);
  if (has_partial_byte_overlap(x, out, nbytes)) {
    throw std::invalid_argument("qwen38_cuda_rmsnorm_zero_centered_f32: unsupported partial overlap");
  }
  const bool can_vec4 = ((dim & 3) == 0) && (dim <= 8192) &&
                        ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(weight_bf16) & 7u) == 0u);
  if (can_vec4) {
    rmsnorm_zero_centered_f32_vec4_kernel<<<m, 256, 0, stream>>>(
        x, reinterpret_cast<const std::uint16_t*>(weight_bf16), eps, m, dim, out);
  } else {
    rmsnorm_zero_centered_kernel<float><<<m, 256, 0, stream>>>(
        x, reinterpret_cast<const std::uint16_t*>(weight_bf16), eps, m, dim, out);
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_add_residual_rmsnorm_zero_centered_f32(float* hidden, const float* residual,
                                                        const __nv_bfloat16* weight_bf16, float eps, int m, int dim,
                                                        float* out, cudaStream_t stream) {
  if (m <= 0 || dim <= 0) return;
  const std::size_t nbytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(dim) * sizeof(float);
  if (has_partial_byte_overlap(hidden, residual, nbytes) || has_partial_byte_overlap(hidden, out, nbytes) ||
      has_partial_byte_overlap(residual, out, nbytes)) {
    throw std::invalid_argument("qwen38_cuda_add_residual_rmsnorm_zero_centered_f32: unsupported partial overlap");
  }
  const bool can_vec4 = (hidden != residual) && (out != residual) && ((dim & 3) == 0) && (dim <= 8192) &&
                        ((reinterpret_cast<std::uintptr_t>(hidden) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(residual) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(weight_bf16) & 7u) == 0u);
  if (can_vec4) {
    add_residual_rmsnorm_zero_centered_f32_vec4_kernel<<<m, 256, 0, stream>>>(
        hidden, residual, reinterpret_cast<const std::uint16_t*>(weight_bf16), eps, m, dim, out);
    QWEN38_CUDA_CHECK(cudaGetLastError());
  } else {
    qwen38_cuda_add_residual_f32(hidden, residual, static_cast<std::size_t>(m) * static_cast<std::size_t>(dim), stream);
    qwen38_cuda_rmsnorm_zero_centered_f32(hidden, weight_bf16, eps, m, dim, out, stream);
  }
}

void qwen38_cuda_rmsnorm_zero_centered_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight_bf16, float eps, int m,
                                            int dim, __nv_bfloat16* out, cudaStream_t stream) {
  rmsnorm_zero_centered_kernel<std::uint16_t><<<m, 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(x), reinterpret_cast<const std::uint16_t*>(weight_bf16), eps, m, dim,
      reinterpret_cast<std::uint16_t*>(out));
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_rmsnorm_gated_silu_f32(const float* x, const float* gate_z, const float* weight, float eps, int m,
                                        int dim, float* out, cudaStream_t stream) {
  rmsnorm_gated_silu_kernel<float><<<m, 256, 0, stream>>>(x, gate_z, weight, eps, m, dim, out);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_rmsnorm_gated_silu_bf16(const __nv_bfloat16* x, const __nv_bfloat16* gate_z, const float* weight,
                                         float eps, int m, int dim, __nv_bfloat16* out, cudaStream_t stream) {
  rmsnorm_gated_silu_kernel<std::uint16_t><<<m, 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(x), reinterpret_cast<const std::uint16_t*>(gate_z), weight, eps, m, dim,
      reinterpret_cast<std::uint16_t*>(out));
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_partial_rope_neox_f32(float* qk, int m, int num_heads, int head_dim, int rotary_dim, int pos_offset,
                                       float rope_theta, cudaStream_t stream) {
  const int half = rotary_dim >> 1;
  partial_rope_neox_kernel<float><<<dim3((num_heads * half + 127) / 128, m), 128, 0, stream>>>(
      qk, m, num_heads, head_dim, rotary_dim, pos_offset, rope_theta);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_partial_rope_neox_bf16(__nv_bfloat16* qk, int m, int num_heads, int head_dim, int rotary_dim,
                                        int pos_offset, float rope_theta, cudaStream_t stream) {
  const int half = rotary_dim >> 1;
  partial_rope_neox_kernel<std::uint16_t><<<dim3((num_heads * half + 127) / 128, m), 128, 0, stream>>>(
      reinterpret_cast<std::uint16_t*>(qk), m, num_heads, head_dim, rotary_dim, pos_offset, rope_theta);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_causal_conv1d_silu_step_f32(const float* x_in, const float* conv_weight, int conv_dim, int kernel_size,
                                             float* conv_state, float* out, cudaStream_t stream) {
  qwen38_cuda_causal_conv1d_silu_prefill_f32(x_in, conv_weight, 1, conv_dim, kernel_size, conv_state, out, stream);
}

void qwen38_cuda_causal_conv1d_silu_step_bf16(const __nv_bfloat16* x_in, const float* conv_weight, int conv_dim,
                                              int kernel_size, float* conv_state, __nv_bfloat16* out,
                                              cudaStream_t stream) {
  qwen38_cuda_causal_conv1d_silu_prefill_bf16(x_in, conv_weight, 1, conv_dim, kernel_size, conv_state, out, stream);
}

void qwen38_cuda_causal_conv1d_silu_prefill_f32(const float* x_seq, const float* conv_weight, int seq_len, int conv_dim,
                                                int kernel_size, float* conv_state, float* out_seq,
                                                cudaStream_t stream) {
  if (seq_len <= 0 || conv_dim <= 0) return;
  if (kernel_size < 1 || kernel_size > 8) throw std::invalid_argument("causal_conv1d_silu unsupported kernel_size");
  if (out_seq != x_seq && seq_len >= 16) {
    const unsigned int grid_y = std::min<unsigned int>(65535u, static_cast<unsigned int>((seq_len + 15) / 16));
    const dim3 grid(static_cast<unsigned int>((conv_dim + 255) / 256), grid_y);
    causal_conv1d_silu_prefill_2d_kernel<float><<<grid, 256, 0, stream>>>(
        x_seq, conv_weight, conv_state, seq_len, conv_dim, kernel_size, out_seq);
    QWEN38_CUDA_CHECK(cudaGetLastError());
    causal_conv1d_update_state_kernel<float><<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        x_seq, seq_len, conv_dim, kernel_size, conv_state);
    QWEN38_CUDA_CHECK(cudaGetLastError());
    return;
  }
  causal_conv1d_silu_prefill_kernel<float><<<(conv_dim + 255) / 256, 256, 0, stream>>>(
      x_seq, conv_weight, seq_len, conv_dim, kernel_size, conv_state, out_seq);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_causal_conv1d_silu_prefill_bf16(const __nv_bfloat16* x_seq, const float* conv_weight, int seq_len,
                                                 int conv_dim, int kernel_size, float* conv_state,
                                                 __nv_bfloat16* out_seq, cudaStream_t stream) {
  if (seq_len <= 0 || conv_dim <= 0) return;
  if (kernel_size < 1 || kernel_size > 8) throw std::invalid_argument("causal_conv1d_silu unsupported kernel_size");
  const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x_seq);
  auto* o_u16 = reinterpret_cast<std::uint16_t*>(out_seq);
  if (out_seq != x_seq && seq_len >= 16) {
    const unsigned int grid_y = std::min<unsigned int>(65535u, static_cast<unsigned int>((seq_len + 15) / 16));
    const dim3 grid(static_cast<unsigned int>((conv_dim + 255) / 256), grid_y);
    causal_conv1d_silu_prefill_2d_kernel<std::uint16_t><<<grid, 256, 0, stream>>>(
        x_u16, conv_weight, conv_state, seq_len, conv_dim, kernel_size, o_u16);
    QWEN38_CUDA_CHECK(cudaGetLastError());
    causal_conv1d_update_state_kernel<std::uint16_t><<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        x_u16, seq_len, conv_dim, kernel_size, conv_state);
    QWEN38_CUDA_CHECK(cudaGetLastError());
    return;
  }
  causal_conv1d_silu_prefill_kernel<std::uint16_t><<<(conv_dim + 255) / 256, 256, 0, stream>>>(
      x_u16, conv_weight, seq_len, conv_dim, kernel_size, conv_state, o_u16);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_gdn_recurrent_step_f32(const float* q_kheads, const float* k_kheads, const float* v_vheads,
                                        const float* z_vheads, const float* a_vheads, const float* b_vheads,
                                        const float* a_log, const float* dt_bias, const float* norm_weight,
                                        float rms_eps, int num_k_heads, int num_v_heads, int k_dim, int v_dim,
                                        float* recurrent_state, float* qk_norm_scratch, float* out_vdim,
                                        cudaStream_t stream) {
  dispatch_gdn_step<float>(q_kheads, k_kheads, v_vheads, z_vheads, a_vheads, b_vheads, a_log, dt_bias, norm_weight,
                           rms_eps, num_k_heads, num_v_heads, k_dim, v_dim, recurrent_state, qk_norm_scratch, out_vdim,
                           stream);
}

void qwen38_cuda_gdn_recurrent_step_bf16(const __nv_bfloat16* q_kheads, const __nv_bfloat16* k_kheads,
                                         const __nv_bfloat16* v_vheads, const __nv_bfloat16* z_vheads,
                                         const __nv_bfloat16* a_vheads, const __nv_bfloat16* b_vheads,
                                         const float* a_log, const float* dt_bias, const float* norm_weight,
                                         float rms_eps, int num_k_heads, int num_v_heads, int k_dim, int v_dim,
                                         float* recurrent_state, float* qk_norm_scratch, __nv_bfloat16* out_vdim,
                                         cudaStream_t stream) {
  dispatch_gdn_step<std::uint16_t>(
      reinterpret_cast<const std::uint16_t*>(q_kheads), reinterpret_cast<const std::uint16_t*>(k_kheads),
      reinterpret_cast<const std::uint16_t*>(v_vheads), reinterpret_cast<const std::uint16_t*>(z_vheads),
      reinterpret_cast<const std::uint16_t*>(a_vheads), reinterpret_cast<const std::uint16_t*>(b_vheads), a_log,
      dt_bias, norm_weight, rms_eps, num_k_heads, num_v_heads, k_dim, v_dim, recurrent_state, qk_norm_scratch,
      reinterpret_cast<std::uint16_t*>(out_vdim), stream);
}

std::size_t qwen38_cuda_gdn_chunk_scratch_floats(int seq_len, int chunk_size, int num_k_heads, int num_v_heads,
                                                 int k_dim, int v_dim) noexcept {
  const std::size_t qk = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(num_k_heads * k_dim) * 2ull;
  const std::size_t w =
      static_cast<std::size_t>(num_v_heads) * static_cast<std::size_t>(chunk_size) * static_cast<std::size_t>(k_dim);
  const std::size_t vn =
      static_cast<std::size_t>(num_v_heads) * static_cast<std::size_t>(chunk_size) * static_cast<std::size_t>(v_dim);
  return qk + w + vn;
}

void qwen38_cuda_gdn_chunk_prefill_f32(const float* q_seq, const float* k_seq, const float* v_seq, const float* z_seq,
                                       const float* a_seq, const float* b_seq, const float* a_log, const float* dt_bias,
                                       const float* norm_weight, float rms_eps, int seq_len, int chunk_size,
                                       int num_k_heads, int num_v_heads, int k_dim, int v_dim, float* recurrent_state,
                                       float* scratch, float* out_seq, cudaStream_t stream) {
  dispatch_gdn_chunk<float>(q_seq, k_seq, v_seq, z_seq, a_seq, b_seq, a_log, dt_bias, norm_weight, rms_eps, seq_len,
                            chunk_size, num_k_heads, num_v_heads, k_dim, v_dim, recurrent_state, scratch, out_seq,
                            stream);
}

void qwen38_cuda_gdn_chunk_prefill_bf16(const __nv_bfloat16* q_seq, const __nv_bfloat16* k_seq,
                                        const __nv_bfloat16* v_seq, const __nv_bfloat16* z_seq,
                                        const __nv_bfloat16* a_seq, const __nv_bfloat16* b_seq, const float* a_log,
                                        const float* dt_bias, const float* norm_weight, float rms_eps, int seq_len,
                                        int chunk_size, int num_k_heads, int num_v_heads, int k_dim, int v_dim,
                                        float* recurrent_state, float* scratch, __nv_bfloat16* out_seq,
                                        cudaStream_t stream) {
  dispatch_gdn_chunk<std::uint16_t>(
      reinterpret_cast<const std::uint16_t*>(q_seq), reinterpret_cast<const std::uint16_t*>(k_seq),
      reinterpret_cast<const std::uint16_t*>(v_seq), reinterpret_cast<const std::uint16_t*>(z_seq),
      reinterpret_cast<const std::uint16_t*>(a_seq), reinterpret_cast<const std::uint16_t*>(b_seq), a_log, dt_bias,
      norm_weight, rms_eps, seq_len, chunk_size, num_k_heads, num_v_heads, k_dim, v_dim, recurrent_state, scratch,
      reinterpret_cast<std::uint16_t*>(out_seq), stream);
}

void qwen38_cuda_full_attn_gated_f32(const float* q_with_gate, const float* k_raw, const float* v_in,
                                     const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, float rms_eps,
                                     float rope_theta, int seq_len, int pos_offset, int num_heads, int num_kv_heads,
                                     int head_dim, int rotary_dim, float* k_cache, float* v_cache, int max_cache_len,
                                     float* q_scratch, float* gate_scratch, float* out_attn, cudaStream_t stream) {
  dispatch_full_attn_gated<float>(
      q_with_gate, k_raw, v_in, reinterpret_cast<const std::uint16_t*>(q_norm_w),
      reinterpret_cast<const std::uint16_t*>(k_norm_w), rms_eps, rope_theta, seq_len, pos_offset, num_heads,
      num_kv_heads, head_dim, rotary_dim, k_cache, v_cache, max_cache_len, q_scratch, gate_scratch, out_attn, stream);
}

void qwen38_cuda_full_attn_gated_bf16(const __nv_bfloat16* q_with_gate, const __nv_bfloat16* k_raw,
                                      const __nv_bfloat16* v_in, const __nv_bfloat16* q_norm_w,
                                      const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int seq_len,
                                      int pos_offset, int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
                                      __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int max_cache_len,
                                      __nv_bfloat16* q_scratch, __nv_bfloat16* gate_scratch, __nv_bfloat16* out_attn,
                                      cudaStream_t stream) {
  dispatch_full_attn_gated<std::uint16_t>(
      reinterpret_cast<const std::uint16_t*>(q_with_gate), reinterpret_cast<const std::uint16_t*>(k_raw),
      reinterpret_cast<const std::uint16_t*>(v_in), reinterpret_cast<const std::uint16_t*>(q_norm_w),
      reinterpret_cast<const std::uint16_t*>(k_norm_w), rms_eps, rope_theta, seq_len, pos_offset, num_heads,
      num_kv_heads, head_dim, rotary_dim, reinterpret_cast<std::uint16_t*>(k_cache),
      reinterpret_cast<std::uint16_t*>(v_cache), max_cache_len, reinterpret_cast<std::uint16_t*>(q_scratch),
      reinterpret_cast<std::uint16_t*>(gate_scratch), reinterpret_cast<std::uint16_t*>(out_attn), stream);
}

void qwen38_cuda_swiglu_mul_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                                 std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  swiglu_mul_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const std::uint16_t*>(gate),
                                                               reinterpret_cast<const std::uint16_t*>(up),
                                                               reinterpret_cast<std::uint16_t*>(out), n);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_add_residual_bf16(__nv_bfloat16* hidden, const __nv_bfloat16* residual, std::size_t n,
                                   cudaStream_t stream) {
  if (n == 0) return;
  add_residual_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(reinterpret_cast<std::uint16_t*>(hidden),
                                                                 reinterpret_cast<const std::uint16_t*>(residual), n);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_split_qkv_sep_bf16(const __nv_bfloat16* mixed, __nv_bfloat16* q_sep, __nv_bfloat16* k_sep,
                                    __nv_bfloat16* v_sep, int seq_len, int kd, int vd, cudaStream_t stream) {
  if (seq_len <= 0 || kd <= 0 || vd <= 0) throw std::invalid_argument("split_qkv_sep bad shape");
  const int cd = 2 * kd + vd;
  split_qkv_sep_bf16_kernel<<<dim3((cd + 255) / 256, seq_len), 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(mixed), reinterpret_cast<std::uint16_t*>(q_sep),
      reinterpret_cast<std::uint16_t*>(k_sep), reinterpret_cast<std::uint16_t*>(v_sep), seq_len, kd, vd);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_dequant_nvfp4_to_bf16(const std::uint8_t* w_packed, const std::uint8_t* block_scales_e4m3, int n_rows,
                                       int in_features, __nv_bfloat16* out_bf16, cudaStream_t stream) {
  if (n_rows <= 0 || in_features <= 0 || in_features % 16 != 0) {
    throw std::invalid_argument("dequant_nvfp4_to_bf16 bad shape");
  }
  const int blocks = in_features >> 4;
  const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(out_bf16) & 15u) == 0u);
  dequant_nvfp4_to_bf16_kernel<<<dim3((blocks + 255) / 256, std::min(n_rows, kMaxGridDimY)), 256, 0, stream>>>(
      w_packed, block_scales_e4m3, n_rows, in_features, reinterpret_cast<std::uint16_t*>(out_bf16), aligned16);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_dequant_fp8_to_bf16(const std::uint8_t* w_e4m3, int n_rows, int in_features, __nv_bfloat16* out_bf16,
                                     cudaStream_t stream) {
  if (n_rows <= 0 || in_features <= 0) throw std::invalid_argument("dequant_fp8_to_bf16 bad shape");
  const std::size_t n = static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(in_features);
  const bool vec4_ok = ((n & 3u) == 0u) && ((reinterpret_cast<std::uintptr_t>(w_e4m3) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(out_bf16) & 7u) == 0u);
  if (vec4_ok) {
    const std::size_t n4 = n >> 2;
    dequant_fp8_to_bf16_vec4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const std::uint32_t*>(w_e4m3), n4, reinterpret_cast<uint2*>(out_bf16));
  } else {
    dequant_fp8_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        w_e4m3, n, reinterpret_cast<std::uint16_t*>(out_bf16));
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_quant_fp8_act_to_bf16(const __nv_bfloat16* x_in, float input_scale, std::size_t n,
                                       __nv_bfloat16* x_out, cudaStream_t stream) {
  if (n == 0) return;
  if (!(input_scale > 0.0f)) throw std::invalid_argument("quant_fp8_act_to_bf16 requires positive input_scale");
  quant_fp8_act_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(x_in), 1.0f / input_scale, n, reinterpret_cast<std::uint16_t*>(x_out));
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_embed_lookup_bf16(const __nv_bfloat16* embed_table, const std::int32_t* token_ids, int seq_len,
                                   int hidden_size, int vocab_size, __nv_bfloat16* out_hidden, cudaStream_t stream) {
  if (seq_len <= 0 || hidden_size <= 0 || vocab_size <= 0) throw std::invalid_argument("embed_lookup bad shape");
  embed_lookup_bf16_kernel<<<dim3((hidden_size + 255) / 256, seq_len), 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(embed_table), token_ids, seq_len, hidden_size, vocab_size,
      reinterpret_cast<std::uint16_t*>(out_hidden));
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_gather_rows_bf16(const __nv_bfloat16* src, const int* row_indices, int num_rows, int hidden_size,
                                  __nv_bfloat16* dst, cudaStream_t stream) {
  if (num_rows <= 0 || hidden_size <= 0) return;
  gather_rows_bf16_kernel<<<dim3((hidden_size + 255) / 256, std::min(num_rows, kMaxGridDimY)), 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(src), row_indices, num_rows, hidden_size,
      reinterpret_cast<std::uint16_t*>(dst));
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_gather_rows_u8(const std::uint8_t* src, const int* row_indices, int num_rows, int hidden_size,
                                std::uint8_t* dst, cudaStream_t stream) {
  if (num_rows <= 0 || hidden_size <= 0) return;
  gather_rows_u8_kernel<<<dim3((hidden_size + 255) / 256, std::min(num_rows, kMaxGridDimY)), 256, 0, stream>>>(
      src, row_indices, num_rows, hidden_size, dst);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_nvfp4_linear_bf16_to_f32(const __nv_bfloat16* x, const std::uint8_t* w_packed,
                                          const std::uint8_t* block_scales_e4m3, float weight_scale_2, int m,
                                          int out_features, int in_features, float* out_f32, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features % 16 != 0) throw std::invalid_argument("nvfp4_bf16_f32 bad shape");
  nvfp4_linear_kernel<std::uint16_t, float><<<dim3((out_features + 3) / 4, m), 128, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(x), w_packed, block_scales_e4m3, weight_scale_2, m, out_features,
      in_features, out_f32);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_bf16_linear_bf16_to_f32(const __nv_bfloat16* x, const __nv_bfloat16* w_bf16, int m, int out_features,
                                         int in_features, float* out_f32, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) throw std::invalid_argument("bf16_bf16_f32 bad shape");
  bf16_linear_kernel<std::uint16_t, float><<<dim3((out_features + 3) / 4, m), 128, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(x), reinterpret_cast<const std::uint16_t*>(w_bf16), m, out_features,
      in_features, out_f32);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_quant_fp8_act_f32(const float* x_in, float input_scale, std::size_t n, float* x_out,
                                   cudaStream_t stream) {
  if (n == 0) return;
  if (!(input_scale > 0.0f)) throw std::invalid_argument("quant_fp8_act_f32 requires positive input_scale");
  quant_fp8_act_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x_in, 1.0f / input_scale, input_scale, n, x_out);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_nvfp4_linear_f32_batched(const float* x, const std::uint8_t* w_packed,
                                          const std::uint8_t* block_scales_e4m3, float weight_scale_2, int m,
                                          int out_features, int in_features, float* out, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0 || in_features % 16 != 0) {
    throw std::invalid_argument("nvfp4_linear_f32_batched bad shape");
  }
  const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);
  const int gx = (out_features + 3) / 4;
  auto launch_tm = [&](auto tm_tag) {
    constexpr int kTM = decltype(tm_tag)::value;
    const int gy = (m + kTM - 1) / kTM;
    if (aligned16) {
      nvfp4_linear_f32_batched_kernel<kTM, true><<<dim3(gx, gy), 128, 0, stream>>>(
          x, w_packed, block_scales_e4m3, weight_scale_2, m, out_features, in_features, out);
    } else {
      nvfp4_linear_f32_batched_kernel<kTM, false><<<dim3(gx, gy), 128, 0, stream>>>(
          x, w_packed, block_scales_e4m3, weight_scale_2, m, out_features, in_features, out);
    }
  };
  switch (m) {
    case 1: launch_tm(std::integral_constant<int, 1>{}); break;
    case 2: launch_tm(std::integral_constant<int, 2>{}); break;
    case 3: launch_tm(std::integral_constant<int, 3>{}); break;
    case 4: launch_tm(std::integral_constant<int, 4>{}); break;
    case 5: launch_tm(std::integral_constant<int, 5>{}); break;
    case 6: launch_tm(std::integral_constant<int, 6>{}); break;
    case 7: launch_tm(std::integral_constant<int, 7>{}); break;
    case 8: launch_tm(std::integral_constant<int, 8>{}); break;
    default: launch_tm(std::integral_constant<int, 16>{}); break;
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_fp8_linear_f32_batched(const float* x, const std::uint8_t* w_e4m3, float weight_scale,
                                        float input_scale, int m, int out_features, int in_features, float* out,
                                        cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) {
    throw std::invalid_argument("fp8_linear_f32_batched bad shape");
  }
  const bool vec4 = ((in_features & 3) == 0);
  const bool aligned16 = vec4 && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);
  const int gx = (out_features + 3) / 4;
  auto launch_tm = [&](auto tm_tag) {
    constexpr int kTM = decltype(tm_tag)::value;
    const int gy = (m + kTM - 1) / kTM;
    if (vec4 && aligned16) {
      fp8_linear_f32_batched_kernel<kTM, true, true><<<dim3(gx, gy), 128, 0, stream>>>(
          x, w_e4m3, weight_scale, input_scale, m, out_features, in_features, out);
    } else if (vec4) {
      fp8_linear_f32_batched_kernel<kTM, true, false><<<dim3(gx, gy), 128, 0, stream>>>(
          x, w_e4m3, weight_scale, input_scale, m, out_features, in_features, out);
    } else {
      fp8_linear_f32_batched_kernel<kTM, false, false><<<dim3(gx, gy), 128, 0, stream>>>(
          x, w_e4m3, weight_scale, input_scale, m, out_features, in_features, out);
    }
  };
  switch (m) {
    case 1: launch_tm(std::integral_constant<int, 1>{}); break;
    case 2: launch_tm(std::integral_constant<int, 2>{}); break;
    case 3: launch_tm(std::integral_constant<int, 3>{}); break;
    case 4: launch_tm(std::integral_constant<int, 4>{}); break;
    case 5: launch_tm(std::integral_constant<int, 5>{}); break;
    case 6: launch_tm(std::integral_constant<int, 6>{}); break;
    case 7: launch_tm(std::integral_constant<int, 7>{}); break;
    case 8: launch_tm(std::integral_constant<int, 8>{}); break;
    default: launch_tm(std::integral_constant<int, 16>{}); break;
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

template <int TM, bool kVec4, bool kAligned16>
__global__ void bf16_linear_pair_f32_batched_kernel(const float* __restrict__ x, const std::uint16_t* __restrict__ w_a,
                                                    const std::uint16_t* __restrict__ w_b, int m, int out_a_f,
                                                    int out_b_f, int in_features, float* __restrict__ out_a,
                                                    float* __restrict__ out_b) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int m0 = blockIdx.y * TM;
  const int g_n = blockIdx.x * 4 + warp_in_block;
  if (m0 >= m || g_n >= out_a_f + out_b_f) return;
  const bool is_b = (g_n >= out_a_f);
  const int n = is_b ? (g_n - out_a_f) : g_n;
  const std::uint16_t* w_bf16 = is_b ? w_b : w_a;
  float* out = is_b ? out_b : out_a;
  const int out_features = is_b ? out_b_f : out_a_f;
  const int tm = min(TM, m - m0);

  const std::size_t w_base = static_cast<std::size_t>(n) * static_cast<std::size_t>(in_features);
  float acc[TM]{};
  if constexpr (kVec4) {
    const int k4s = in_features >> 2;
    for (int k4 = lane; k4 < k4s; k4 += 32) {
      std::uint16_t wb[4]{};
      std::memcpy(wb, w_bf16 + w_base + static_cast<std::size_t>(k4 << 2), 8);
      const float w0 = dev_bf16_to_f32(wb[0]);
      const float w1 = dev_bf16_to_f32(wb[1]);
      const float w2 = dev_bf16_to_f32(wb[2]);
      const float w3 = dev_bf16_to_f32(wb[3]);
      const int k_off = k4 << 2;
      if (tm == TM) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
          const std::size_t x_off = static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k_off;
          float4 xv;
          if constexpr (kAligned16) {
            xv = *reinterpret_cast<const float4*>(x + x_off);
          } else {
            xv = make_float4(x[x_off], x[x_off + 1], x[x_off + 2], x[x_off + 3]);
          }
          acc[r] = fmaf(xv.x, w0, acc[r]);
          acc[r] = fmaf(xv.y, w1, acc[r]);
          acc[r] = fmaf(xv.z, w2, acc[r]);
          acc[r] = fmaf(xv.w, w3, acc[r]);
        }
      } else {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
          if (r < tm) {
            const std::size_t x_off = static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k_off;
            float4 xv;
            if constexpr (kAligned16) {
              xv = *reinterpret_cast<const float4*>(x + x_off);
            } else {
              xv = make_float4(x[x_off], x[x_off + 1], x[x_off + 2], x[x_off + 3]);
            }
            acc[r] = fmaf(xv.x, w0, acc[r]);
            acc[r] = fmaf(xv.y, w1, acc[r]);
            acc[r] = fmaf(xv.z, w2, acc[r]);
            acc[r] = fmaf(xv.w, w3, acc[r]);
          }
        }
      }
    }
  } else {
    for (int k = lane; k < in_features; k += 32) {
      const float w = dev_bf16_to_f32(w_bf16[w_base + k]);
      #pragma unroll
      for (int r = 0; r < TM; ++r) {
        if (r < tm) {
          acc[r] = fmaf(x[static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(in_features) + k], w, acc[r]);
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < TM; ++r) {
    if (r < tm) {
      const float sum = warp_sum(acc[r]);
      if (lane == 0) {
        out[static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(out_features) + n] = sum;
      }
    }
  }
}

// High-occupancy 1-block-per-row (256 threads = 8 warps/row) BF16 pair/single GEMV for small output projections
// (e.g. Qwen3.8 GDN in_proj_a/b: 48+48=96 rows x K=5120 -> 96 blocks x 256 threads instead of 24 blocks).
// Batch-size-invariant (0-ULP identical across all m >= 1 and between single/pair calls).
template <int TM>
__global__ void bf16_linear_pair_f32_hiocc_kernel(const float* __restrict__ x, const std::uint16_t* __restrict__ w_a,
                                                  const std::uint16_t* __restrict__ w_b, int m, int out_a_f,
                                                  int out_b_f, int in_features, float* __restrict__ out_a,
                                                  float* __restrict__ out_b) {
  const int g_n = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * TM;
  if (m0 >= m || g_n >= out_a_f + out_b_f) return;
  const int tm = min(TM, m - m0);
  const bool is_b = (g_n >= out_a_f);
  const int n = is_b ? (g_n - out_a_f) : g_n;
  const std::uint16_t* w_bf16 = is_b ? w_b : w_a;
  float* out = is_b ? out_b : out_a;
  const int out_features = is_b ? out_b_f : out_a_f;

  const std::size_t w_base = static_cast<std::size_t>(n) * static_cast<std::size_t>(in_features);
  const int k8s = in_features >> 3;
  float acc[TM]{};
  for (int k8 = static_cast<int>(threadIdx.x); k8 < k8s; k8 += 256) {
    const int k_off = k8 << 3;
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_bf16 + w_base + static_cast<std::size_t>(k_off)));
    const float w0 = dev_bf16_to_f32(static_cast<std::uint16_t>(wv.x & 0xffffu));
    const float w1 = dev_bf16_to_f32(static_cast<std::uint16_t>(wv.x >> 16));
    const float w2 = dev_bf16_to_f32(static_cast<std::uint16_t>(wv.y & 0xffffu));
    const float w3 = dev_bf16_to_f32(static_cast<std::uint16_t>(wv.y >> 16));
    const float w4 = dev_bf16_to_f32(static_cast<std::uint16_t>(wv.z & 0xffffu));
    const float w5 = dev_bf16_to_f32(static_cast<std::uint16_t>(wv.z >> 16));
    const float w6 = dev_bf16_to_f32(static_cast<std::uint16_t>(wv.w & 0xffffu));
    const float w7 = dev_bf16_to_f32(static_cast<std::uint16_t>(wv.w >> 16));
    if (tm == TM) {
      #pragma unroll
      for (int r = 0; r < TM; ++r) {
        const float4* xp = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(m0 + r) * in_features + k_off);
        const float4 x0 = __ldg(xp + 0);
        const float4 x1 = __ldg(xp + 1);
        acc[r] = fmaf(x0.x, w0, fmaf(x0.y, w1, fmaf(x0.z, w2, fmaf(x0.w, w3, acc[r]))));
        acc[r] = fmaf(x1.x, w4, fmaf(x1.y, w5, fmaf(x1.z, w6, fmaf(x1.w, w7, acc[r]))));
      }
    } else {
      #pragma unroll
      for (int r = 0; r < TM; ++r) {
        if (r < tm) {
          const float4* xp =
              reinterpret_cast<const float4*>(x + static_cast<std::size_t>(m0 + r) * in_features + k_off);
          const float4 x0 = __ldg(xp + 0);
          const float4 x1 = __ldg(xp + 1);
          acc[r] = fmaf(x0.x, w0, fmaf(x0.y, w1, fmaf(x0.z, w2, fmaf(x0.w, w3, acc[r]))));
          acc[r] = fmaf(x1.x, w4, fmaf(x1.y, w5, fmaf(x1.z, w6, fmaf(x1.w, w7, acc[r]))));
        }
      }
    }
  }
  __shared__ float s_red[8][TM];
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int r = 0; r < TM; ++r) {
    if (r < tm) {
      const float ws = warp_sum(acc[r]);
      if (lane == 0) s_red[warp][r] = ws;
    }
  }
  __syncthreads();
  if (static_cast<int>(threadIdx.x) < tm) {
    const int r = static_cast<int>(threadIdx.x);
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w][r];
    out[static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(out_features) + n] = tot;
  }
}

void launch_bf16_linear_hiocc(const float* x, const std::uint16_t* wa, const std::uint16_t* wb, int m, int out_a,
                              int out_b, int in_features, float* out_a_p, float* out_b_p, cudaStream_t stream) {
  const int gx = out_a + out_b;
  auto go = [&](auto tm_tag) {
    constexpr int kTM = decltype(tm_tag)::value;
    const int gy = (m + kTM - 1) / kTM;
    bf16_linear_pair_f32_hiocc_kernel<kTM><<<dim3(gx, gy), 256, 0, stream>>>(
        x, wa, wb, m, out_a, out_b, in_features, out_a_p, out_b_p);
  };
  switch (m) {
    case 1: go(std::integral_constant<int, 1>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    case 4: go(std::integral_constant<int, 4>{}); break;
    case 5: go(std::integral_constant<int, 5>{}); break;
    case 6: go(std::integral_constant<int, 6>{}); break;
    case 7: go(std::integral_constant<int, 7>{}); break;
    default: go(std::integral_constant<int, 8>{}); break;
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_bf16_linear_pair_f32_batched(const float* x, const __nv_bfloat16* w_a, const __nv_bfloat16* w_b, int m,
                                              int out_a_features, int out_b_features, int in_features, float* out_a,
                                              float* out_b, cudaStream_t stream) {
  if (m <= 0 || out_a_features <= 0 || out_b_features <= 0 || in_features <= 0) {
    throw std::invalid_argument("bf16_linear_pair_f32_batched bad shape");
  }
  const auto* wa_u16 = reinterpret_cast<const std::uint16_t*>(w_a);
  const auto* wb_u16 = reinterpret_cast<const std::uint16_t*>(w_b);
  const bool hiocc_ok = (out_a_features <= 128) && (out_b_features <= 128) && (in_features >= 1024) &&
                        ((in_features & 7) == 0) &&
                        (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(wa_u16) |
                           reinterpret_cast<std::uintptr_t>(wb_u16)) &
                          15u) == 0u);
  if (hiocc_ok) {
    launch_bf16_linear_hiocc(x, wa_u16, wb_u16, m, out_a_features, out_b_features, in_features, out_a, out_b, stream);
    return;
  }
  const bool vec4 = ((in_features & 3) == 0);
  const bool aligned16 = vec4 && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);
  const int gx = (out_a_features + out_b_features + 3) / 4;
  auto launch_tm = [&](auto tm_tag) {
    constexpr int kTM = decltype(tm_tag)::value;
    const int gy = (m + kTM - 1) / kTM;
    if (vec4 && aligned16) {
      bf16_linear_pair_f32_batched_kernel<kTM, true, true><<<dim3(gx, gy), 128, 0, stream>>>(
          x, wa_u16, wb_u16, m, out_a_features, out_b_features, in_features, out_a, out_b);
    } else if (vec4) {
      bf16_linear_pair_f32_batched_kernel<kTM, true, false><<<dim3(gx, gy), 128, 0, stream>>>(
          x, wa_u16, wb_u16, m, out_a_features, out_b_features, in_features, out_a, out_b);
    } else {
      bf16_linear_pair_f32_batched_kernel<kTM, false, false><<<dim3(gx, gy), 128, 0, stream>>>(
          x, wa_u16, wb_u16, m, out_a_features, out_b_features, in_features, out_a, out_b);
    }
  };
  switch (m) {
    case 1: launch_tm(std::integral_constant<int, 1>{}); break;
    case 2: launch_tm(std::integral_constant<int, 2>{}); break;
    case 3: launch_tm(std::integral_constant<int, 3>{}); break;
    case 4: launch_tm(std::integral_constant<int, 4>{}); break;
    case 5: launch_tm(std::integral_constant<int, 5>{}); break;
    case 6: launch_tm(std::integral_constant<int, 6>{}); break;
    case 7: launch_tm(std::integral_constant<int, 7>{}); break;
    case 8: launch_tm(std::integral_constant<int, 8>{}); break;
    default: launch_tm(std::integral_constant<int, 16>{}); break;
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

cudaError_t qwen38_cuda_nvfp4_linear_f32_m1_checked(const float* x, const std::uint8_t* w_packed,
                                                    const std::uint8_t* block_scales_e4m3, float weight_scale_2,
                                                    int out_features, int in_features, float* out,
                                                    cudaStream_t stream) noexcept {
  if (out_features <= 0 || in_features <= 0 || in_features % 16 != 0) return cudaErrorInvalidValue;
  const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);
  const int gx = (out_features + 3) / 4;
  if (aligned16) {
    nvfp4_linear_f32_batched_kernel<1, true><<<dim3(gx, 1), 128, 0, stream>>>(
        x, w_packed, block_scales_e4m3, weight_scale_2, 1, out_features, in_features, out);
  } else {
    nvfp4_linear_f32_batched_kernel<1, false><<<dim3(gx, 1), 128, 0, stream>>>(
        x, w_packed, block_scales_e4m3, weight_scale_2, 1, out_features, in_features, out);
  }
  return cudaGetLastError();
}

cudaError_t qwen38_cuda_fp8_linear_f32_m1_checked(const float* x, const std::uint8_t* w_e4m3, float weight_scale,
                                                  float input_scale, int out_features, int in_features, float* out,
                                                  cudaStream_t stream) noexcept {
  if (out_features <= 0 || in_features <= 0) return cudaErrorInvalidValue;
  const bool vec4 = ((in_features & 3) == 0);
  const bool aligned16 = vec4 && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);
  const int gx = (out_features + 3) / 4;
  if (vec4 && aligned16) {
    fp8_linear_f32_batched_kernel<1, true, true><<<dim3(gx, 1), 128, 0, stream>>>(
        x, w_e4m3, weight_scale, input_scale, 1, out_features, in_features, out);
  } else if (vec4) {
    fp8_linear_f32_batched_kernel<1, true, false><<<dim3(gx, 1), 128, 0, stream>>>(
        x, w_e4m3, weight_scale, input_scale, 1, out_features, in_features, out);
  } else {
    fp8_linear_f32_batched_kernel<1, false, false><<<dim3(gx, 1), 128, 0, stream>>>(
        x, w_e4m3, weight_scale, input_scale, 1, out_features, in_features, out);
  }
  return cudaGetLastError();
}

cudaError_t qwen38_cuda_bf16_linear_f32_m1_checked(const float* x, const __nv_bfloat16* w_bf16, int out_features,
                                                   int in_features, float* out, cudaStream_t stream) noexcept {
  if (out_features <= 0 || in_features <= 0) return cudaErrorInvalidValue;
  const auto* w_u16 = reinterpret_cast<const std::uint16_t*>(w_bf16);
  const bool vec4 = ((in_features & 3) == 0);
  const bool aligned16 = vec4 && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);
  const int gx = (out_features + 3) / 4;
  if (vec4 && aligned16) {
    bf16_linear_f32_batched_kernel<1, true, true><<<dim3(gx, 1), 128, 0, stream>>>(
        x, w_u16, 1, out_features, in_features, out);
  } else if (vec4) {
    bf16_linear_f32_batched_kernel<1, true, false><<<dim3(gx, 1), 128, 0, stream>>>(
        x, w_u16, 1, out_features, in_features, out);
  } else {
    bf16_linear_f32_batched_kernel<1, false, false><<<dim3(gx, 1), 128, 0, stream>>>(
        x, w_u16, 1, out_features, in_features, out);
  }
  return cudaGetLastError();
}

void qwen38_cuda_bf16_linear_f32_batched(const float* x, const __nv_bfloat16* w_bf16, int m, int out_features,
                                         int in_features, float* out, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) {
    throw std::invalid_argument("bf16_linear_f32_batched bad shape");
  }
  const auto* w_u16 = reinterpret_cast<const std::uint16_t*>(w_bf16);
  const bool hiocc_ok = (out_features <= 128) && (in_features >= 1024) &&
                        ((in_features & 7) == 0) &&
                        (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w_u16)) & 15u) == 0u);
  if (hiocc_ok) {
    launch_bf16_linear_hiocc(x, w_u16, nullptr, m, out_features, 0, in_features, out, nullptr, stream);
    return;
  }
  const bool vec4 = ((in_features & 3) == 0);
  const bool aligned16 = vec4 && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);
  const int gx = (out_features + 3) / 4;
  auto launch_tm = [&](auto tm_tag) {
    constexpr int kTM = decltype(tm_tag)::value;
    const int gy = (m + kTM - 1) / kTM;
    if (vec4 && aligned16) {
      bf16_linear_f32_batched_kernel<kTM, true, true><<<dim3(gx, gy), 128, 0, stream>>>(
          x, w_u16, m, out_features, in_features, out);
    } else if (vec4) {
      bf16_linear_f32_batched_kernel<kTM, true, false><<<dim3(gx, gy), 128, 0, stream>>>(
          x, w_u16, m, out_features, in_features, out);
    } else {
      bf16_linear_f32_batched_kernel<kTM, false, false><<<dim3(gx, gy), 128, 0, stream>>>(
          x, w_u16, m, out_features, in_features, out);
    }
  };
  switch (m) {
    case 1: launch_tm(std::integral_constant<int, 1>{}); break;
    case 2: launch_tm(std::integral_constant<int, 2>{}); break;
    case 3: launch_tm(std::integral_constant<int, 3>{}); break;
    case 4: launch_tm(std::integral_constant<int, 4>{}); break;
    case 5: launch_tm(std::integral_constant<int, 5>{}); break;
    case 6: launch_tm(std::integral_constant<int, 6>{}); break;
    case 7: launch_tm(std::integral_constant<int, 7>{}); break;
    case 8: launch_tm(std::integral_constant<int, 8>{}); break;
    default: launch_tm(std::integral_constant<int, 16>{}); break;
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_embed_lookup_f32(const __nv_bfloat16* embed_table, const std::int32_t* token_ids, int seq_len,
                                  int hidden_size, int vocab_size, float* out_hidden, cudaStream_t stream) {
  if (seq_len <= 0 || hidden_size <= 0 || vocab_size <= 0) throw std::invalid_argument("embed_lookup_f32 bad shape");
  embed_lookup_f32_kernel<<<dim3((hidden_size + 255) / 256, seq_len), 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(embed_table), token_ids, seq_len, hidden_size, vocab_size, out_hidden);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_gather_rows_f32(const float* src, const int* row_indices, int num_rows, int hidden_size,
                                 float* dst, cudaStream_t stream) {
  if (num_rows <= 0 || hidden_size <= 0) return;
  gather_rows_f32_kernel<<<dim3((hidden_size + 255) / 256, std::min(num_rows, kMaxGridDimY)), 256, 0, stream>>>(
      src, row_indices, num_rows, hidden_size, dst);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_swiglu_mul_f32(const float* gate, const float* up, float* out, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const bool aligned = ((n & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(gate) | reinterpret_cast<std::uintptr_t>(up) |
                         reinterpret_cast<std::uintptr_t>(out)) &
                        15u) == 0u;
  if (aligned) {
    const std::size_t n4 = n >> 2;
    swiglu_mul_f32_vec4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
        reinterpret_cast<float4*>(out), n4);
  } else {
    swiglu_mul_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n);
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_swiglu_mul_to_bf16(const float* gate, const float* up, __nv_bfloat16* out_bf16, std::size_t n,
                                    cudaStream_t stream) {
  if (n == 0) return;
  const bool aligned = ((n & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(gate) | reinterpret_cast<std::uintptr_t>(up)) & 15u) == 0u &&
                       ((reinterpret_cast<std::uintptr_t>(out_bf16) & 7u) == 0u);
  if (aligned) {
    const std::size_t n4 = n >> 2;
    swiglu_mul_to_bf16_vec4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
        reinterpret_cast<uint2*>(out_bf16), n4);
  } else {
    swiglu_mul_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        gate, up, reinterpret_cast<std::uint16_t*>(out_bf16), n);
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_add_residual_f32(float* hidden, const float* residual, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  if (has_partial_byte_overlap(hidden, residual, n * sizeof(float))) {
    throw std::invalid_argument("qwen38_cuda_add_residual_f32: unsupported partial overlap");
  }
  const bool can_vec4 = (hidden != residual) && ((n & 3u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(hidden) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(residual) & 15u) == 0u);
  if (can_vec4) {
    const std::size_t n4 = n >> 2;
    add_residual_f32_vec4_kernel<<<(n4 + 255u) / 256u, 256, 0, stream>>>(
        reinterpret_cast<float4*>(hidden), reinterpret_cast<const float4*>(residual), n4);
  } else {
    add_residual_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(hidden, residual, n);
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_split_qkv_sep_f32(const float* mixed, float* q_sep, float* k_sep, float* v_sep, int seq_len,
                                   int kd, int vd, cudaStream_t stream) {
  if (seq_len <= 0 || kd <= 0 || vd <= 0) throw std::invalid_argument("split_qkv_sep_f32 bad shape");
  const int cd = 2 * kd + vd;
  split_qkv_sep_f32_kernel<<<dim3((cd + 255) / 256, seq_len), 256, 0, stream>>>(
      mixed, q_sep, k_sep, v_sep, seq_len, kd, vd);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

std::size_t qwen38_cuda_full_attn_split_scratch_floats(int num_heads, int max_cache_len, int head_dim) noexcept {
  if (num_heads <= 0 || num_heads > kMaxGridDimY || max_cache_len <= 0 ||
      max_cache_len > std::numeric_limits<int>::max() - 2048 || head_dim <= 0 || head_dim > 256) {
    return 0;
  }
  const std::size_t max_blocks =
      (static_cast<std::size_t>(max_cache_len) + static_cast<std::size_t>(kQwenAttnBlockK) - 1u) /
      static_cast<std::size_t>(kQwenAttnBlockK);
  const std::size_t stride = (static_cast<std::size_t>(head_dim) + 2u + 3u) & ~static_cast<std::size_t>(3u);
  constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
  if (stride == 0u || max_blocks > kMaxSize / stride) return 0;
  const std::size_t per_head = max_blocks * stride;
  if (static_cast<std::size_t>(num_heads) > kMaxSize / per_head) return 0;
  return static_cast<std::size_t>(num_heads) * per_head;
}

namespace attn_tc_detail {

__device__ __forceinline__ std::uint16_t dev_f32_to_fp16_bits(float x) {
  const std::uint32_t u = __float_as_uint(x);
  const std::uint32_t sign = (u >> 16) & 0x8000u;
  const std::uint32_t exp = (u >> 23) & 0xffu;
  const std::uint32_t mant = u & 0x7fffffu;
  if (exp == 255u) {
    if (mant != 0u) return static_cast<std::uint16_t>(sign | 0x7e00u | (mant >> 13));
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  }
  int new_exp = static_cast<int>(exp) - 127 + 15;
  if (new_exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<std::uint16_t>(sign);
    const std::uint32_t m = mant | 0x800000u;
    const int shift = 14 - new_exp;
    const std::uint32_t half = std::uint32_t(1) << (shift - 1);
    const std::uint32_t rem_mask = (std::uint32_t(1) << shift) - 1u;
    std::uint32_t sub = m >> shift;
    const std::uint32_t rem = m & rem_mask;
    if (rem > half || (rem == half && (sub & 1u))) ++sub;
    return static_cast<std::uint16_t>(sign | sub);
  }
  std::uint32_t h_mant = mant >> 13;
  const std::uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x400u) {
      h_mant = 0;
      ++new_exp;
      if (new_exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
  }
  return static_cast<std::uint16_t>(sign | (std::uint32_t(new_exp) << 10) | h_mant);
}

__device__ __forceinline__ float dev_fp16_bits_to_f32(std::uint16_t h) {
  const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t mant = h & 0x3ffu;
  std::uint32_t u = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      u = sign;
    } else {
      std::uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x3ffu;
      u = sign | (std::uint32_t(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7f800000u | (mant << 13);
  } else {
    u = sign | (std::uint32_t(exp - 15 + 127) << 23) | (mant << 13);
  }
  return __uint_as_float(u);
}

__device__ __forceinline__ float dev_tc16_to_f32(std::uint16_t u, bool use_bf16) {
  return use_bf16 ? dev_bf16_to_f32(u) : dev_fp16_bits_to_f32(u);
}

__device__ __forceinline__ std::uint16_t dev_f32_to_tc16(float x, bool use_bf16) {
  if (use_bf16) return dev_f32_to_bf16(x);
  if (!isfinite(x)) return dev_f32_to_fp16_bits(x);
  const float clamped = fminf(65504.0f, fmaxf(-65504.0f, x));
  return dev_f32_to_fp16_bits(clamped);
}

__device__ __forceinline__ int dev_round_q4_0_elem(float v) {
  if (!(v > -8.5f)) return (v == v) ? -8 : 0;
  if (v >= 7.5f) return 7;
  const int q = static_cast<int>(rintf(v));
  return max(-8, min(7, q));
}

// ---- Pillar 1: Tiled cuBLASLt FlashAttention-2 kernels -----------------------------------------------------

__global__ void attn_tc_pack_q_tile_kernel(const float* __restrict__ q_scratch, int q0, int bq, int bq_pad,
                                           int num_heads, int num_kv_heads, int head_dim, float scale, bool use_bf16,
                                           std::uint16_t* __restrict__ q_tile) {
  const int group = num_heads / num_kv_heads;
  const int qm = group * bq_pad;
  const int row = static_cast<int>(blockIdx.x);
  const int kh = static_cast<int>(blockIdx.y);
  const int g = row / bq_pad;
  const int qi = row - g * bq_pad;
  const int qh = kh * group + g;
  std::uint16_t* dst = q_tile + (static_cast<std::size_t>(kh) * static_cast<std::size_t>(qm) +
                                 static_cast<std::size_t>(row)) *
                                    static_cast<std::size_t>(head_dim);
  if (qi >= bq) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst[d] = 0u;
    return;
  }
  const float* src =
      q_scratch +
      (static_cast<std::size_t>(q0 + qi) * static_cast<std::size_t>(num_heads) + static_cast<std::size_t>(qh)) *
          static_cast<std::size_t>(head_dim);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    dst[d] = dev_f32_to_tc16(src[d] * scale, use_bf16);
  }
}

template <typename KvT>
__global__ void attn_tc_gather_kv_tile_kernel(const KvT* __restrict__ k_cache,
                                              const KvT* __restrict__ v_cache, int k0, int bk_valid,
                                              int bk_pad, int num_kv_heads, int head_dim, bool use_bf16,
                                              int diag_check_k_after, int* __restrict__ diag_v_nonfinite,
                                              std::uint16_t* __restrict__ k_tile,
                                              std::uint16_t* __restrict__ v_tile) {
  const int ki = static_cast<int>(blockIdx.x);
  const int kh = static_cast<int>(blockIdx.y);
  const std::size_t dst_off =
      (static_cast<std::size_t>(kh) * static_cast<std::size_t>(bk_pad) + static_cast<std::size_t>(ki)) *
      static_cast<std::size_t>(head_dim);
  std::uint16_t* kd = k_tile + dst_off;
  std::uint16_t* vd = v_tile + dst_off;
  if (ki >= bk_valid) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      kd[d] = 0u;
      vd[d] = 0u;
    }
    return;
  }
  const bool check_v_nf = (diag_v_nonfinite != nullptr) && (k0 + ki > diag_check_k_after);
  int local_nf = 0;
  const std::size_t src_off =
      (static_cast<std::size_t>(k0 + ki) * static_cast<std::size_t>(num_kv_heads) + static_cast<std::size_t>(kh)) *
      static_cast<std::size_t>(head_dim);
  const KvT* ks = k_cache + src_off;
  const KvT* vs = v_cache + src_off;
  if constexpr (sizeof(KvT) == 2) {
    if (use_bf16) {
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const std::uint16_t vu = vs[d];
        kd[d] = ks[d];
        vd[d] = vu;
        if (check_v_nf && (vu & 0x7f80u) == 0x7f80u) local_nf = 1;
      }
    } else {
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float vf = dev_bf16_to_f32(vs[d]);
        if (check_v_nf && !isfinite(vf)) local_nf = 1;
        kd[d] = dev_f32_to_tc16(dev_bf16_to_f32(ks[d]), false);
        vd[d] = dev_f32_to_tc16(vf, false);
      }
    }
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if (use_bf16 && (head_dim & 1) == 0) {
      for (int d = threadIdx.x * 2; d < head_dim; d += blockDim.x * 2) {
        const std::uint16_t kp = static_cast<std::uint16_t>(ks[d]) | (static_cast<std::uint16_t>(ks[d + 1]) << 8);
        const std::uint16_t vp = static_cast<std::uint16_t>(vs[d]) | (static_cast<std::uint16_t>(vs[d + 1]) << 8);
        std::uint32_t kh2 = 0u, vh2 = 0u;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh2) : "h"(kp));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh2) : "h"(vp));
        const float2 kf = __half22float2(__halves2half2(__ushort_as_half(static_cast<unsigned short>(kh2 & 0xffffu)),
                                                        __ushort_as_half(static_cast<unsigned short>(kh2 >> 16))));
        const float2 vf = __half22float2(__halves2half2(__ushort_as_half(static_cast<unsigned short>(vh2 & 0xffffu)),
                                                        __ushort_as_half(static_cast<unsigned short>(vh2 >> 16))));
        if (check_v_nf && (!isfinite(vf.x) || !isfinite(vf.y))) local_nf = 1;
        kd[d] = dev_f32_to_bf16(kf.x);
        kd[d + 1] = dev_f32_to_bf16(kf.y);
        vd[d] = dev_f32_to_bf16(vf.x);
        vd[d + 1] = dev_f32_to_bf16(vf.y);
      }
      if (local_nf) atomicExch(diag_v_nonfinite, 1);
      return;
    }
#endif
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      const float vf = dev_decode_e4m3fn(vs[d]);
      if (check_v_nf && !isfinite(vf)) local_nf = 1;
      kd[d] = dev_f32_to_tc16(dev_decode_e4m3fn(ks[d]), use_bf16);
      vd[d] = dev_f32_to_tc16(vf, use_bf16);
    }
  }
  if (local_nf) atomicExch(diag_v_nonfinite, 1);
}

// Accumulates the diagonal tile P @ V into o_acc safely: on finite V (99.999% fast path) adds the
// Tensor-Core GEMM result directly; if any causally-masked future V entry is NaN/Inf, computes the
// exact masked sum j < kv_limit so 0.0 * future_NaN never contaminates earlier rows.
__global__ void attn_tc_diag_accumulate_kernel(const float* __restrict__ o_diag_tmp,
                                               const std::uint16_t* __restrict__ p_tile,
                                               const std::uint16_t* __restrict__ v_tile,
                                               const int* __restrict__ diag_v_nonfinite, float* __restrict__ o_acc,
                                               int q0, int bq, int bq_pad, int pos_offset, int k0, int bk_valid,
                                               int bk_pad, int group, int head_dim, bool use_bf16) {
  const int row = static_cast<int>(blockIdx.x);
  const int kh = static_cast<int>(blockIdx.y);
  const int qm = group * bq_pad;
  const int g = row / bq_pad;
  const int qi = row - g * bq_pad;
  if (qi >= bq) return;
  const std::size_t row_global =
      static_cast<std::size_t>(kh) * static_cast<std::size_t>(qm) + static_cast<std::size_t>(row);
  float* o_row = o_acc + row_global * static_cast<std::size_t>(head_dim);
  const float* tmp_row = o_diag_tmp + row_global * static_cast<std::size_t>(head_dim);

  if (*diag_v_nonfinite == 0) {
    if (k0 == 0) {
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) o_row[d] = tmp_row[d];
    } else {
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) o_row[d] += tmp_row[d];
    }
    return;
  }

  const int q_pos = pos_offset + q0 + qi;
  const int kv_limit = min(bk_valid, max(0, q_pos - k0 + 1));
  const std::uint16_t* p_row = p_tile + row_global * static_cast<std::size_t>(bk_pad);
  const std::uint16_t* v_base =
      v_tile + static_cast<std::size_t>(kh) * static_cast<std::size_t>(bk_pad) * static_cast<std::size_t>(head_dim);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < kv_limit; ++j) {
      const float pj = dev_tc16_to_f32(p_row[j], use_bf16);
      const float vj = dev_tc16_to_f32(v_base[static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim) + d],
                                       use_bf16);
      acc = fmaf(pj, vj, acc);
    }
    o_row[d] = (k0 == 0) ? acc : (o_row[d] + acc);
  }
}

__global__ void attn_tc_online_softmax_rescale_kernel(const float* __restrict__ s_tile,
                                                      std::uint16_t* __restrict__ p_tile,
                                                      float* __restrict__ o_acc, float* __restrict__ m_vec,
                                                      float* __restrict__ l_vec, int q0, int bq, int bq_pad,
                                                      int pos_offset, int k0, int bk_valid, int bk_pad, int group,
                                                      int head_dim, bool use_bf16) {
  __shared__ float smem[8];
  __shared__ int smem_nan[8];
  __shared__ float s_m_blk;
  const int row = static_cast<int>(blockIdx.x);
  const int kh = static_cast<int>(blockIdx.y);
  const int qm = group * bq_pad;
  const int g = row / bq_pad;
  const int qi = row - g * bq_pad;
  const std::size_t row_global = static_cast<std::size_t>(kh) * static_cast<std::size_t>(qm) +
                                 static_cast<std::size_t>(row);
  const float* s_row = s_tile + row_global * static_cast<std::size_t>(bk_pad);
  std::uint16_t* p_row = p_tile + row_global * static_cast<std::size_t>(bk_pad);

  if (qi >= bq) {
    for (int j = threadIdx.x; j < bk_pad; j += blockDim.x) p_row[j] = 0u;
    return;
  }

  const int q_pos = pos_offset + q0 + qi;
  const int kv_limit = min(bk_valid, max(0, q_pos - k0 + 1));
  if (kv_limit <= 0) {
    for (int j = threadIdx.x; j < bk_pad; j += blockDim.x) p_row[j] = 0u;
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  float local_max = -INFINITY;
  int has_nan = 0;
  for (int j = threadIdx.x; j < kv_limit; j += blockDim.x) {
    const float sj = s_row[j];
    if (isnan(sj)) {
      has_nan = 1;
    } else {
      local_max = fmaxf(local_max, sj);
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    has_nan |= __shfl_down_sync(0xffffffffu, has_nan, off);
  }
  if (lane == 0) {
    smem[warp] = local_max;
    smem_nan[warp] = has_nan;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? smem[lane] : -INFINITY;
    int vn = (lane < 8) ? smem_nan[lane] : 0;
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
      vn |= __shfl_down_sync(0xffffffffu, vn, off);
    }
    if (lane == 0) s_m_blk = vn ? NAN : v;
  }
  __syncthreads();
  const float m_blk = s_m_blk;

  const float m_old = (k0 == 0) ? -INFINITY : m_vec[row_global];
  const float l_old = (k0 == 0) ? 0.0f : l_vec[row_global];
  const float m_new = (k0 == 0) ? m_blk : ((isnan(m_old) || isnan(m_blk)) ? NAN : fmaxf(m_old, m_blk));
  const float alpha_o = (k0 == 0) ? 0.0f : ((m_old == m_new) ? 1.0f : expf(m_old - m_new));

  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < bk_pad; j += blockDim.x) {
    if (j < kv_limit) {
      const float sj = s_row[j];
      const float p = (sj == m_new) ? 1.0f : __expf(sj - m_new);
      local_sum += p;
      p_row[j] = dev_f32_to_tc16(p, use_bf16);
    } else {
      p_row[j] = 0u;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
  }
  if (lane == 0) smem[warp] = local_sum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    m_vec[row_global] = m_new;
    l_vec[row_global] = l_old * alpha_o + smem[0];
  }
  if (k0 > 0 && alpha_o != 1.0f) {
    float* o_row = o_acc + row_global * static_cast<std::size_t>(head_dim);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      o_row[d] *= alpha_o;
    }
  }
}

__global__ void attn_tc_epilogue_gate_kernel(const float* __restrict__ o_acc, const float* __restrict__ l_vec,
                                             const float* __restrict__ gate_scratch, int q0, int bq, int bq_pad,
                                             int num_heads, int num_kv_heads, int head_dim,
                                             float* __restrict__ out_attn) {
  const int group = num_heads / num_kv_heads;
  const int qm = group * bq_pad;
  const int row = static_cast<int>(blockIdx.x);
  const int kh = static_cast<int>(blockIdx.y);
  const int g = row / bq_pad;
  const int qi = row - g * bq_pad;
  if (qi >= bq) return;
  const int qh = kh * group + g;
  const std::size_t row_global = static_cast<std::size_t>(kh) * static_cast<std::size_t>(qm) +
                                 static_cast<std::size_t>(row);
  const float l = l_vec[row_global];
  const float inv_l = isnan(l) ? NAN : ((l > 0.0f) ? (1.0f / l) : 0.0f);
  const float* o_row = o_acc + row_global * static_cast<std::size_t>(head_dim);
  const std::size_t out_off =
      (static_cast<std::size_t>(q0 + qi) * static_cast<std::size_t>(num_heads) + static_cast<std::size_t>(qh)) *
      static_cast<std::size_t>(head_dim);
  const float* g_row = gate_scratch + out_off;
  float* dst = out_attn + out_off;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float sig = 1.0f / (1.0f + expf(-g_row[d]));
    dst[d] = (o_row[d] * inv_l) * sig;
  }
}

// ---- Pillar 2: GPU-direct Thermal KV Q4_0 + H256 + FP16 Centroids + Castagnoli CRC32C ---------------------

__device__ __constant__ std::uint32_t kDevCrc32cTable[256] = {
    0x00000000u, 0xf26b8303u, 0xe13b70f7u, 0x1350f3f4u, 0xc79a971fu, 0x35f1141cu, 0x26a1e7e8u, 0xd4ca64ebu,
    0x8ad958cfu, 0x78b2dbccu, 0x6be22838u, 0x9989ab3bu, 0x4d43cfd0u, 0xbf284cd3u, 0xac78bf27u, 0x5e133c24u,
    0x105ec76fu, 0xe235446cu, 0xf165b798u, 0x030e349bu, 0xd7c45070u, 0x25afd373u, 0x36ff2087u, 0xc494a384u,
    0x9a879fa0u, 0x68ec1ca3u, 0x7bbcef57u, 0x89d76c54u, 0x5d1d08bfu, 0xaf768bbcu, 0xbc267848u, 0x4e4dfb4bu,
    0x20bd8edeu, 0xd2d60dddu, 0xc186fe29u, 0x33ed7d2au, 0xe72719c1u, 0x154c9ac2u, 0x061c6936u, 0xf477ea35u,
    0xaa64d611u, 0x580f5512u, 0x4b5fa6e6u, 0xb93425e5u, 0x6dfe410eu, 0x9f95c20du, 0x8cc531f9u, 0x7eaeb2fau,
    0x30e349b1u, 0xc288cab2u, 0xd1d83946u, 0x23b3ba45u, 0xf779deaeu, 0x05125dadu, 0x1642ae59u, 0xe4292d5au,
    0xba3a117eu, 0x4851927du, 0x5b016189u, 0xa96ae28au, 0x7da08661u, 0x8fcb0562u, 0x9c9bf696u, 0x6ef07595u,
    0x417b1dbcu, 0xb3109ebfu, 0xa0406d4bu, 0x522bee48u, 0x86e18aa3u, 0x748a09a0u, 0x67dafa54u, 0x95b17957u,
    0xcba24573u, 0x39c9c670u, 0x2a993584u, 0xd8f2b687u, 0x0c38d26cu, 0xfe53516fu, 0xed03a29bu, 0x1f682198u,
    0x5125dad3u, 0xa34e59d0u, 0xb01eaa24u, 0x42752927u, 0x96bf4dccu, 0x64d4cecfu, 0x77843d3bu, 0x85efbe38u,
    0xdbfc821cu, 0x2997011fu, 0x3ac7f2ebu, 0xc8ac71e8u, 0x1c661503u, 0xee0d9600u, 0xfd5d65f4u, 0x0f36e6f7u,
    0x61c69362u, 0x93ad1061u, 0x80fde395u, 0x72966096u, 0xa65c047du, 0x5437877eu, 0x4767748au, 0xb50cf789u,
    0xeb1fcbadu, 0x197448aeu, 0x0a24bb5au, 0xf84f3859u, 0x2c855cb2u, 0xdeeedfb1u, 0xcdbe2c45u, 0x3fd5af46u,
    0x7198540du, 0x83f3d70eu, 0x90a324fau, 0x62c8a7f9u, 0xb602c312u, 0x44694011u, 0x5739b3e5u, 0xa55230e6u,
    0xfb410cc2u, 0x092a8fc1u, 0x1a7a7c35u, 0xe811ff36u, 0x3cdb9bddu, 0xceb018deu, 0xdde0eb2au, 0x2f8b6829u,
    0x82f63b78u, 0x709db87bu, 0x63cd4b8fu, 0x91a6c88cu, 0x456cac67u, 0xb7072f64u, 0xa457dc90u, 0x563c5f93u,
    0x082f63b7u, 0xfa44e0b4u, 0xe9141340u, 0x1b7f9043u, 0xcfb5f4a8u, 0x3dde77abu, 0x2e8e845fu, 0xdce5075cu,
    0x92a8fc17u, 0x60c37f14u, 0x73938ce0u, 0x81f80fe3u, 0x55326b08u, 0xa759e80bu, 0xb4091bffu, 0x466298fcu,
    0x1871a4d8u, 0xea1a27dbu, 0xf94ad42fu, 0x0b21572cu, 0xdfeb33c7u, 0x2d80b0c4u, 0x3ed04330u, 0xccbbc033u,
    0xa24bb5a6u, 0x502036a5u, 0x4370c551u, 0xb11b4652u, 0x65d122b9u, 0x97baa1bau, 0x84ea524eu, 0x7681d14du,
    0x2892ed69u, 0xdaf96e6au, 0xc9a99d9eu, 0x3bc21e9du, 0xef087a76u, 0x1d63f975u, 0x0e330a81u, 0xfc588982u,
    0xb21572c9u, 0x407ef1cau, 0x532e023eu, 0xa145813du, 0x758fe5d6u, 0x87e466d5u, 0x94b49521u, 0x66df1622u,
    0x38cc2a06u, 0xcaa7a905u, 0xd9f75af1u, 0x2b9cd9f2u, 0xff56bd19u, 0x0d3d3e1au, 0x1e6dcdeeu, 0xec064eedu,
    0xc38d26c4u, 0x31e6a5c7u, 0x22b65633u, 0xd0ddd530u, 0x0417b1dbu, 0xf67c32d8u, 0xe52cc12cu, 0x1747422fu,
    0x49547e0bu, 0xbb3ffd08u, 0xa86f0efcu, 0x5a048dffu, 0x8ecee914u, 0x7ca56a17u, 0x6ff599e3u, 0x9d9e1ae0u,
    0xd3d3e1abu, 0x21b862a8u, 0x32e8915cu, 0xc083125fu, 0x144976b4u, 0xe622f5b7u, 0xf5720643u, 0x07198540u,
    0x590ab964u, 0xab613a67u, 0xb831c993u, 0x4a5a4a90u, 0x9e902e7bu, 0x6cfbad78u, 0x7fab5e8cu, 0x8dc0dd8fu,
    0xe330a81au, 0x115b2b19u, 0x020bd8edu, 0xf0605beeu, 0x24aa3f05u, 0xd6c1bc06u, 0xc5914ff2u, 0x37faccf1u,
    0x69e9f0d5u, 0x9b8273d6u, 0x88d28022u, 0x7ab90321u, 0xae7367cau, 0x5c18e4c9u, 0x4f48173du, 0xbd23943eu,
    0xf36e6f75u, 0x0105ec76u, 0x12551f82u, 0xe03e9c81u, 0x34f4f86au, 0xc69f7b69u, 0xd5cf889du, 0x27a40b9eu,
    0x79b737bau, 0x8bdcb4b9u, 0x988c474du, 0x6ae7c44eu, 0xbe2da0a5u, 0x4c4623a6u, 0x5f16d052u, 0xad7d5351u,
};

__global__ void thermal_precompute_rope_cos_sin_kernel(const std::int64_t* __restrict__ old_rope_pos,
                                                       int n_tokens, int rotary_dim, float rope_theta,
                                                       float2* __restrict__ out_cs) {
  const int half = rotary_dim >> 1;
  const int total = n_tokens * half;
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int t = idx / half;
  const int j = idx - t * half;
  float c = 1.0f, s = 0.0f;
  dev_rope_neox_cos_sin_fp64(old_rope_pos[t], j, rotary_dim, rope_theta, c, s);
  out_cs[idx] = make_float2(c, s);
}

template <typename KvT>
__device__ __forceinline__ float dev_load_unrotated_k_elem(const KvT* k_cache, int slot, int t_local,
                                                           std::int64_t rope_pos, const float2* precomp_cs,
                                                           int d_global, int num_kv_heads, int head_dim,
                                                           int rotary_dim, float rope_theta) {
  const int h = d_global / head_dim;
  const int d = d_global - h * head_dim;
  const std::size_t head_base =
      (static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_kv_heads) + static_cast<std::size_t>(h)) *
      static_cast<std::size_t>(head_dim);
  if (d >= rotary_dim) {
    return dev_kv_to_f32(k_cache[head_base + d]);
  }
  const int half = rotary_dim >> 1;
  const int j = (d < half) ? d : (d - half);
  const float x0 = dev_kv_to_f32(k_cache[head_base + j]);
  const float x1 = dev_kv_to_f32(k_cache[head_base + j + half]);
  float c = 1.0f, s = 0.0f;
  if (precomp_cs != nullptr) {
    const float2 cs = precomp_cs[static_cast<std::size_t>(t_local) * static_cast<std::size_t>(half) + j];
    c = cs.x;
    s = cs.y;
  } else {
    dev_rope_neox_cos_sin_fp64(rope_pos, j, rotary_dim, rope_theta, c, s);
  }
  return (d < half) ? __fadd_rn(__fmul_rn(x0, c), __fmul_rn(x1, s)) : __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
}

template <typename KvT>
__global__ void pack_thermal_page_q4_0_kernel(const KvT* const* __restrict__ k_caches,
                                              const KvT* const* __restrict__ v_caches,
                                              const std::int64_t* __restrict__ old_rope_pos,
                                              const float2* __restrict__ precomp_cs, int slot_begin,
                                              int n_tokens, int num_layers, int num_kv_heads, int head_dim,
                                              int rotary_dim, float rope_theta, bool use_h256,
                                              std::uint8_t* __restrict__ dst_packed) {
  __shared__ float smem[256];
  const int t = static_cast<int>(blockIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const int is_v = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int kv_dim = num_kv_heads * head_dim;
  const std::size_t q4_row = static_cast<std::size_t>(kv_dim / 32) * 18u;
  const std::size_t nib_bytes = static_cast<std::size_t>(kv_dim / 2);
  const std::size_t k_section = static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(n_tokens) * q4_row;

  std::uint8_t* dst_row =
      dst_packed + (is_v ? k_section : 0u) +
      (static_cast<std::size_t>(l) * static_cast<std::size_t>(n_tokens) + static_cast<std::size_t>(t)) * q4_row;
  const KvT* src_kv = is_v ? v_caches[l] : k_caches[l];
  const int slot = slot_begin + t;
  const std::int64_t rope_pos = is_v ? 0 : old_rope_pos[t];
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int off = 0; off < kv_dim; off += 256) {
    const int d_global = off + tid;
    float val = 0.0f;
    if (d_global < kv_dim) {
      if (is_v) {
        val = dev_kv_to_f32(
            src_kv[static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) + static_cast<std::size_t>(d_global)]);
      } else {
        val = dev_load_unrotated_k_elem(src_kv, slot, t, rope_pos, precomp_cs, d_global, num_kv_heads, head_dim,
                                        rotary_dim, rope_theta);
      }
    }
    smem[tid] = val;
    __syncthreads();

    if (use_h256) {
#pragma unroll
      for (int len = 1; len < 256; len <<= 1) {
        const float a = smem[tid];
        const float b = smem[tid ^ len];
        __syncthreads();
        smem[tid] = ((tid & len) == 0) ? (a + b) : (b - a);
        __syncthreads();
      }
      smem[tid] *= 0.0625f;
      __syncthreads();
    }

    const int b = (off >> 5) + warp;
    if (b * 32 < kv_dim) {
      const float x = smem[tid];
      float mx = x;
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        const float cand = __shfl_down_sync(0xffffffffu, mx, delta);
        const float a = fabsf(mx), c = fabsf(cand);
        if (c > a || (c == a && cand < mx)) mx = cand;
      }
      mx = __shfl_sync(0xffffffffu, mx, 0);
      const std::uint16_t d_bits = dev_f32_to_fp16_bits(mx * (-0.125f));
      const float d = dev_fp16_bits_to_f32(d_bits);
      const float id = (d != 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f;
      const int q0 = dev_round_q4_0_elem(x * id) + 8;
      const int q1 = __shfl_down_sync(0xffffffffu, q0, 1);
      if ((lane & 1) == 0) {
        dst_row[static_cast<std::size_t>(b) * 16u + static_cast<std::size_t>(lane >> 1)] =
            static_cast<std::uint8_t>((q0 & 0xf) | ((q1 & 0xf) << 4));
      }
      if (lane == 0) {
        std::uint8_t* sd = dst_row + nib_bytes + static_cast<std::size_t>(b) * 2u;
        sd[0] = static_cast<std::uint8_t>(d_bits & 0xffu);
        sd[1] = static_cast<std::uint8_t>((d_bits >> 8) & 0xffu);
      }
    }
    __syncthreads();
  }
}

template <typename KvT>
__global__ void rehydrate_thermal_page_q4_0_to_kv_kernel(
    const std::uint8_t* __restrict__ src_packed, const std::int64_t* __restrict__ target_rope_pos,
    const float2* __restrict__ precomp_cs, int dst_slot_begin, int n_tokens, int num_layers, int num_kv_heads,
    int head_dim, int rotary_dim, float rope_theta, bool use_h256, KvT* const* __restrict__ k_caches,
    KvT* const* __restrict__ v_caches) {
  __shared__ float smem[256];
  const int t = static_cast<int>(blockIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const int is_v = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int kv_dim = num_kv_heads * head_dim;
  const std::size_t q4_row = static_cast<std::size_t>(kv_dim / 32) * 18u;
  const std::size_t nib_bytes = static_cast<std::size_t>(kv_dim / 2);
  const std::size_t k_section = static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(n_tokens) * q4_row;

  const std::uint8_t* src_row =
      src_packed + (is_v ? k_section : 0u) +
      (static_cast<std::size_t>(l) * static_cast<std::size_t>(n_tokens) + static_cast<std::size_t>(t)) * q4_row;
  KvT* dst_kv = is_v ? v_caches[l] : k_caches[l];
  const int dst_slot = dst_slot_begin + t;
  const std::int64_t rope_pos = is_v ? 0 : target_rope_pos[t];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int half = rotary_dim >> 1;

  for (int off = 0; off < kv_dim; off += 256) {
    const int d_global = off + tid;
    float val = 0.0f;
    if (d_global < kv_dim) {
      const int b = (off >> 5) + warp;
      const std::uint8_t* sd = src_row + nib_bytes + static_cast<std::size_t>(b) * 2u;
      const std::uint16_t d_bits =
          static_cast<std::uint16_t>(sd[0]) | (static_cast<std::uint16_t>(sd[1]) << 8u);
      const float d_raw = dev_fp16_bits_to_f32(d_bits);
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const std::uint8_t packed = src_row[static_cast<std::size_t>(b) * 16u + static_cast<std::size_t>(lane >> 1)];
      const int q = ((lane & 1) == 0) ? static_cast<int>(packed & 0xfu) : static_cast<int>((packed >> 4) & 0xfu);
      val = (static_cast<float>(q) - 8.0f) * d;
    }
    smem[tid] = val;
    __syncthreads();

    if (use_h256) {
#pragma unroll
      for (int len = 1; len < 256; len <<= 1) {
        const float a = smem[tid];
        const float b = smem[tid ^ len];
        __syncthreads();
        smem[tid] = ((tid & len) == 0) ? (a + b) : (b - a);
        __syncthreads();
      }
      smem[tid] *= 0.0625f;
      __syncthreads();
    }

    if (d_global < kv_dim) {
      float out_v = smem[tid];
      if (!is_v) {
        const int d_in_head = d_global % head_dim;
        if (d_in_head < rotary_dim) {
          const int j = (d_in_head < half) ? d_in_head : (d_in_head - half);
          const int head_local = tid - d_in_head;
          const float x0 = smem[head_local + j];
          const float x1 = smem[head_local + j + half];
          float c = 1.0f, s = 0.0f;
          if (precomp_cs != nullptr) {
            const float2 cs = precomp_cs[static_cast<std::size_t>(t) * static_cast<std::size_t>(half) +
                                         static_cast<std::size_t>(j)];
            c = cs.x;
            s = cs.y;
          } else {
            dev_rope_neox_cos_sin_fp64(rope_pos, j, rotary_dim, rope_theta, c, s);
          }
          out_v = (d_in_head < half) ? __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s))
                                     : __fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
        }
      }
      dst_kv[static_cast<std::size_t>(dst_slot) * static_cast<std::size_t>(kv_dim) +
             static_cast<std::size_t>(d_global)] = dev_f32_to_kv<KvT>(out_v);
    }
    __syncthreads();
  }
}

template <typename KvT>
__global__ void thermal_k_centroids_fp16_kernel(const KvT* const* __restrict__ k_caches,
                                                const std::int64_t* __restrict__ old_rope_pos,
                                                const float2* __restrict__ precomp_cs, int slot_begin,
                                                int n_tokens, int num_layers, int num_kv_heads, int head_dim,
                                                int rotary_dim, float rope_theta, int sub_block_tokens,
                                                std::uint16_t* __restrict__ dst_centroids) {
  const int kv_dim = num_kv_heads * head_dim;
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (c >= kv_dim) return;
  const int l = static_cast<int>(blockIdx.y);
  const int sb = static_cast<int>(blockIdx.z);
  const int t0 = sb * sub_block_tokens;
  const int t1 = min(n_tokens, t0 + sub_block_tokens);
  const KvT* k_kv = k_caches[l];

  double acc = 0.0;
  for (int t = t0; t < t1; ++t) {
    acc += static_cast<double>(dev_load_unrotated_k_elem(k_kv, slot_begin + t, t, old_rope_pos[t], precomp_cs, c,
                                                         num_kv_heads, head_dim, rotary_dim, rope_theta));
  }
  const double inv_n = 1.0 / static_cast<double>(max(1, t1 - t0));
  const std::size_t sub_stride = static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(kv_dim);
  dst_centroids[static_cast<std::size_t>(sb) * sub_stride + static_cast<std::size_t>(l) * static_cast<std::size_t>(kv_dim) +
                static_cast<std::size_t>(c)] = dev_f32_to_fp16_bits(static_cast<float>(acc * inv_n));
}

struct Crc32cMat32 {
  std::uint32_t row[32];
};

__host__ __device__ __forceinline__ std::uint32_t gf2_matrix_times(const Crc32cMat32& mat, std::uint32_t vec) {
  std::uint32_t sum = 0u;
  int idx = 0;
  while (vec != 0u) {
    if (vec & 1u) sum ^= mat.row[idx];
    vec >>= 1;
    ++idx;
  }
  return sum;
}

inline Crc32cMat32 host_gf2_matrix_mul(const Crc32cMat32& a, const Crc32cMat32& b) {
  Crc32cMat32 out{};
  for (int i = 0; i < 32; ++i) out.row[i] = gf2_matrix_times(a, b.row[i]);
  return out;
}

inline Crc32cMat32 host_crc32c_build_advance_matrix(std::size_t len2) {
  Crc32cMat32 odd{}, even{}, base{}, out{};
  odd.row[0] = 0x82f63b78u;
  std::uint32_t r = 1u;
  for (int n = 1; n < 32; ++n) {
    odd.row[n] = r;
    r <<= 1;
  }
  even = host_gf2_matrix_mul(odd, odd);
  odd = host_gf2_matrix_mul(even, even);
  base = host_gf2_matrix_mul(odd, odd);
  for (int n = 0; n < 32; ++n) out.row[n] = (1u << n);
  std::size_t rem = len2;
  while (rem > 0u) {
    if (rem & 1u) out = host_gf2_matrix_mul(base, out);
    rem >>= 1;
    if (rem > 0u) base = host_gf2_matrix_mul(base, base);
  }
  return out;
}

__global__ void crc32c_chunks_kernel(const std::uint8_t* __restrict__ data, std::size_t total_bytes,
                                     std::size_t chunk_len, int active_chunks,
                                     std::uint32_t* __restrict__ partial_crcs) {
  // Stage lookup table in shared memory to avoid 32-way constant-cache warp serialization.
  __shared__ std::uint32_t s_tbl[256];
#pragma unroll
  for (int k = static_cast<int>(threadIdx.x); k < 256; k += static_cast<int>(blockDim.x)) {
    s_tbl[k] = kDevCrc32cTable[k];
  }
  __syncthreads();

  const int cid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (cid >= active_chunks) return;
  const std::size_t start = static_cast<std::size_t>(cid) * chunk_len;
  const std::size_t end = (start + chunk_len < total_bytes) ? (start + chunk_len) : total_bytes;
  std::uint32_t crc = 0xffffffffu;
  std::size_t i = start;
  while (i < end && ((reinterpret_cast<std::uintptr_t>(data + i) & 3u) != 0u)) {
    crc = s_tbl[(crc ^ data[i]) & 0xffu] ^ (crc >> 8);
    ++i;
  }
  for (; i + 4u <= end; i += 4u) {
    const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(data + i);
    crc = s_tbl[(crc ^ (w & 0xffu)) & 0xffu] ^ (crc >> 8);
    crc = s_tbl[(crc ^ ((w >> 8) & 0xffu)) & 0xffu] ^ (crc >> 8);
    crc = s_tbl[(crc ^ ((w >> 16) & 0xffu)) & 0xffu] ^ (crc >> 8);
    crc = s_tbl[(crc ^ ((w >> 24) & 0xffu)) & 0xffu] ^ (crc >> 8);
  }
  for (; i < end; ++i) {
    crc = s_tbl[(crc ^ data[i]) & 0xffu] ^ (crc >> 8);
  }
  partial_crcs[cid] = crc ^ 0xffffffffu;
}

__global__ void crc32c_combine_groups_kernel(const std::uint32_t* __restrict__ partial_crcs, int active_chunks,
                                             int per_group, int active_groups, Crc32cMat32 mat_chunk,
                                             Crc32cMat32 mat_last_chunk, std::uint32_t* __restrict__ group_crcs) {
  const int g = static_cast<int>(blockIdx.x);
  if (threadIdx.x != 0 || g >= active_groups) return;
  const int c0 = g * per_group;
  const int c1 = min(active_chunks, c0 + per_group);
  std::uint32_t acc = partial_crcs[c0];
  for (int cid = c0 + 1; cid < c1; ++cid) {
    const Crc32cMat32& mat = (cid == active_chunks - 1) ? mat_last_chunk : mat_chunk;
    acc = gf2_matrix_times(mat, acc) ^ partial_crcs[cid];
  }
  group_crcs[g] = acc;
}

__global__ void crc32c_combine_final_kernel(const std::uint32_t* __restrict__ group_crcs, int active_groups,
                                            Crc32cMat32 mat_full_group, Crc32cMat32 mat_last_group,
                                            std::uint32_t* __restrict__ out_crc) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  std::uint32_t acc = group_crcs[0];
  for (int g = 1; g < active_groups; ++g) {
    const Crc32cMat32& mat = (g == active_groups - 1) ? mat_last_group : mat_full_group;
    acc = gf2_matrix_times(mat, acc) ^ group_crcs[g];
  }
  *out_crc = acc;
}

}  // namespace attn_tc_detail

struct Qwen38AttnTcContext::Impl {
  struct PlanKey {
    int op_kind = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    int batch = 0;
    bool operator==(const PlanKey& o) const noexcept {
      return op_kind == o.op_kind && m == o.m && n == o.n && k == o.k && batch == o.batch;
    }
  };
  struct PlanKeyHash {
    std::size_t operator()(const PlanKey& x) const noexcept {
      std::size_t h = static_cast<std::size_t>(x.op_kind);
      h = h * 1315423911ull ^ static_cast<std::size_t>(x.m);
      h = h * 1315423911ull ^ static_cast<std::size_t>(x.n);
      h = h * 1315423911ull ^ static_cast<std::size_t>(x.k);
      h = h * 1315423911ull ^ static_cast<std::size_t>(x.batch);
      return h;
    }
  };
  struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
  };

  cublasLtHandle_t lt = nullptr;
  bool use_bf16 = false;
  bool initialized = false;
  void* lt_ws = nullptr;
  std::size_t lt_ws_bytes = 0;

  std::uint16_t* q_tile = nullptr;
  std::size_t q_tile_elems = 0;
  std::uint16_t* k_tile = nullptr;
  std::size_t k_tile_elems = 0;
  std::uint16_t* v_tile = nullptr;
  std::size_t v_tile_elems = 0;
  float* s_tile = nullptr;
  std::size_t s_tile_elems = 0;
  std::uint16_t* p_tile = nullptr;
  std::size_t p_tile_elems = 0;
  float* o_acc = nullptr;
  std::size_t o_acc_elems = 0;
  float* o_diag_tmp = nullptr;
  std::size_t o_diag_tmp_elems = 0;
  int* diag_v_nonfinite = nullptr;
  std::size_t diag_v_nonfinite_elems = 0;
  float* m_vec = nullptr;
  std::size_t m_vec_elems = 0;
  float* l_vec = nullptr;
  std::size_t l_vec_elems = 0;

  std::unordered_map<PlanKey, LtPlan, PlanKeyHash> plans;
  std::list<void*> orphaned_device_bufs;
  std::list<void*> spare_orphan_nodes;

  void retry_orphans_noexcept() noexcept {
    for (auto it = orphaned_device_bufs.begin(); it != orphaned_device_bufs.end();) {
      if (cudaFree(*it) == cudaSuccess) {
        auto next = std::next(it);
        if (spare_orphan_nodes.size() < 16u) {
          *it = nullptr;
          spare_orphan_nodes.splice(spare_orphan_nodes.end(), orphaned_device_bufs, it);
        } else {
          orphaned_device_bufs.erase(it);
        }
        it = next;
      } else {
        (void)cudaGetLastError();
        ++it;
      }
    }
  }

  void retain_orphan_noexcept(void* p) noexcept {
    if (!p) return;
    if (!spare_orphan_nodes.empty()) {
      auto it = spare_orphan_nodes.begin();
      *it = p;
      orphaned_device_bufs.splice(orphaned_device_bufs.end(), spare_orphan_nodes, it);
      return;
    }
    try {
      orphaned_device_bufs.push_back(p);
    } catch (...) {
    }
  }

  static void lt_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error(std::string("Qwen38AttnTcContext cuBLASLt ") + what + " failed (" +
                               std::to_string(int(st)) + ")");
    }
  }

  ~Impl() { release(); }

  void clear_plans() noexcept {
    for (auto& [k, p] : plans) {
      if (p.c) (void)cublasLtMatrixLayoutDestroy(p.c);
      if (p.b) (void)cublasLtMatrixLayoutDestroy(p.b);
      if (p.a) (void)cublasLtMatrixLayoutDestroy(p.a);
      if (p.op) (void)cublasLtMatmulDescDestroy(p.op);
    }
    plans.clear();
  }

  void release() noexcept {
    clear_plans();
    if (lt) {
      (void)cublasLtDestroy(lt);
      lt = nullptr;
    }
    retry_orphans_noexcept();
    auto free_ptr = [&](auto*& ptr, std::size_t& cnt) noexcept {
      if (ptr) {
        if (cudaFree(ptr) != cudaSuccess) {
          (void)cudaGetLastError();
          retain_orphan_noexcept(static_cast<void*>(ptr));
        }
        ptr = nullptr;
      }
      cnt = 0;
    };
    free_ptr(lt_ws, lt_ws_bytes);
    free_ptr(q_tile, q_tile_elems);
    free_ptr(k_tile, k_tile_elems);
    free_ptr(v_tile, v_tile_elems);
    free_ptr(s_tile, s_tile_elems);
    free_ptr(p_tile, p_tile_elems);
    free_ptr(o_acc, o_acc_elems);
    free_ptr(o_diag_tmp, o_diag_tmp_elems);
    free_ptr(diag_v_nonfinite, diag_v_nonfinite_elems);
    free_ptr(m_vec, m_vec_elems);
    free_ptr(l_vec, l_vec_elems);
    retry_orphans_noexcept();
    initialized = false;
  }

  std::uint64_t device_bytes() const noexcept {
    return static_cast<std::uint64_t>(lt_ws_bytes) +
           static_cast<std::uint64_t>(q_tile_elems + k_tile_elems + v_tile_elems + p_tile_elems) *
               sizeof(std::uint16_t) +
           static_cast<std::uint64_t>(s_tile_elems + o_acc_elems + o_diag_tmp_elems + m_vec_elems + l_vec_elems) *
               sizeof(float) +
           static_cast<std::uint64_t>(diag_v_nonfinite_elems) * sizeof(int);
  }

  static void cuda_throw_on_err(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
  }

  void ensure_init() {
    if (initialized) return;
    retry_orphans_noexcept();
    while (spare_orphan_nodes.size() < 12u) {
      spare_orphan_nodes.push_back(nullptr);
    }
    int dev = 0;
    cuda_throw_on_err(cudaGetDevice(&dev), "qwen38 attn_tc cudaGetDevice");
    int major = 0;
    cuda_throw_on_err(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev),
                      "qwen38 attn_tc cudaDeviceGetAttribute");
    use_bf16 = (major >= 8);
    lt_check(cublasLtCreate(&lt), "create");
    constexpr std::size_t kWs = 4ull << 20;
    const cudaError_t merr = cudaMalloc(&lt_ws, kWs);
    if (merr != cudaSuccess) {
      (void)cudaGetLastError();
      (void)cublasLtDestroy(lt);
      lt = nullptr;
      throw std::runtime_error(std::string("qwen38 attn_tc workspace cudaMalloc: ") + cudaGetErrorString(merr));
    }
    lt_ws_bytes = kWs;
    initialized = true;
  }

  template <typename T>
  void ensure_buf(T*& ptr, std::size_t& cap, std::size_t need) {
    retry_orphans_noexcept();
    if (cap >= need) return;
    // Pre-allocate a rollback orphan node BEFORE cudaMalloc so rollback never allocates on host OOM.
    std::list<void*> rollback_node(1u, nullptr);
    while (spare_orphan_nodes.size() < 12u) {
      spare_orphan_nodes.push_back(nullptr);
    }
    T* next = nullptr;
    cuda_throw_on_err(cudaMalloc(&next, need * sizeof(T)), "qwen38 attn_tc scratch cudaMalloc");
    if (ptr) {
      const cudaError_t ferr = cudaFree(ptr);
      if (ferr != cudaSuccess) {
        (void)cudaGetLastError();
        const cudaError_t rerr = cudaFree(next);
        if (rerr != cudaSuccess) {
          (void)cudaGetLastError();
          rollback_node.front() = static_cast<void*>(next);
          orphaned_device_bufs.splice(orphaned_device_bufs.end(), rollback_node);
        }
        throw std::runtime_error(std::string("qwen38 attn_tc scratch cudaFree old buffer: ") +
                                 cudaGetErrorString(ferr));
      }
    }
    ptr = next;
    cap = need;
  }

  void ensure_scratch(int num_kv_heads, int qm, int bk, int head_dim) {
    const std::size_t h = static_cast<std::size_t>(num_kv_heads);
    const std::size_t m = static_cast<std::size_t>(qm);
    const std::size_t n = static_cast<std::size_t>(bk);
    const std::size_t d = static_cast<std::size_t>(head_dim);
    ensure_buf(q_tile, q_tile_elems, h * m * d);
    ensure_buf(k_tile, k_tile_elems, h * n * d);
    ensure_buf(v_tile, v_tile_elems, h * n * d);
    ensure_buf(s_tile, s_tile_elems, h * m * n);
    ensure_buf(p_tile, p_tile_elems, h * m * n);
    ensure_buf(o_acc, o_acc_elems, h * m * d);
    ensure_buf(o_diag_tmp, o_diag_tmp_elems, h * m * d);
    ensure_buf(diag_v_nonfinite, diag_v_nonfinite_elems, 1u);
    ensure_buf(m_vec, m_vec_elems, h * m);
    ensure_buf(l_vec, l_vec_elems, h * m);
  }

  const LtPlan& get_plan(int op_kind, int m, int n, int k, int batch, cudaStream_t stream) {
    const PlanKey key{op_kind, m, n, k, batch};
    if (auto it = plans.find(key); it != plans.end()) return it->second;
    if (plans.size() >= 512u) {
      cuda_throw_on_err(cudaStreamSynchronize(stream), "qwen38 attn_tc plan rollover sync");
      clear_plans();
    }
    LtPlan p{};
    cublasLtMatmulPreference_t pref = nullptr;
    auto cleanup = [&]() noexcept {
      if (pref) (void)cublasLtMatmulPreferenceDestroy(pref);
      if (p.c) (void)cublasLtMatrixLayoutDestroy(p.c);
      if (p.b) (void)cublasLtMatrixLayoutDestroy(p.b);
      if (p.a) (void)cublasLtMatrixLayoutDestroy(p.a);
      if (p.op) (void)cublasLtMatmulDescDestroy(p.op);
    };
    try {
      const cudaDataType_t ab_type = use_bf16 ? CUDA_R_16BF : CUDA_R_16F;
      lt_check(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
      const cublasOperation_t ta = (op_kind == 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
      const cublasOperation_t tb = CUBLAS_OP_N;
      lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "ta");
      lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "tb");

      const std::uint64_t a_rows = (op_kind == 0) ? static_cast<std::uint64_t>(k) : static_cast<std::uint64_t>(n);
      const std::uint64_t a_cols = (op_kind == 0) ? static_cast<std::uint64_t>(n) : static_cast<std::uint64_t>(k);
      const std::int64_t a_ld = static_cast<std::int64_t>(a_rows);
      const std::uint64_t b_rows = static_cast<std::uint64_t>(k);
      const std::uint64_t b_cols = static_cast<std::uint64_t>(m);
      const std::int64_t b_ld = static_cast<std::int64_t>(k);

      lt_check(cublasLtMatrixLayoutCreate(&p.a, ab_type, a_rows, a_cols, a_ld), "layout_a");
      lt_check(cublasLtMatrixLayoutCreate(&p.b, ab_type, b_rows, b_cols, b_ld), "layout_b");
      lt_check(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, static_cast<std::uint64_t>(n),
                                          static_cast<std::uint64_t>(m), static_cast<std::int64_t>(n)),
               "layout_c");

      const std::int32_t bcnt = static_cast<std::int32_t>(batch);
      const std::int64_t stride_a = static_cast<std::int64_t>(k) * static_cast<std::int64_t>(n);
      const std::int64_t stride_b = static_cast<std::int64_t>(m) * static_cast<std::int64_t>(k);
      const std::int64_t stride_c = static_cast<std::int64_t>(m) * static_cast<std::int64_t>(n);
      lt_check(cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)), "ab");
      lt_check(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)), "bb");
      lt_check(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)), "cb");
      lt_check(cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a,
                                                sizeof(stride_a)),
               "as");
      lt_check(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b,
                                                sizeof(stride_b)),
               "bs");
      lt_check(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c,
                                                sizeof(stride_c)),
               "cs");

      lt_check(cublasLtMatmulPreferenceCreate(&pref), "pref");
      lt_check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes,
                                                    sizeof(lt_ws_bytes)),
               "pref_ws");
      cublasLtMatmulHeuristicResult_t heur{};
      int found = 0;
      const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.a, p.b, p.c, p.c, pref, 1, &heur, &found);
      (void)cublasLtMatmulPreferenceDestroy(pref);
      pref = nullptr;
      if (hst == CUBLAS_STATUS_SUCCESS && found > 0) {
        p.algo = heur.algo;
        p.has_algo = true;
      }
      return plans.emplace(key, p).first->second;
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void run_gemm(int op_kind, int m, int n, int k, int batch, float alpha, const std::uint16_t* A,
                const std::uint16_t* B, float beta, float* C, cudaStream_t stream) {
    const LtPlan& p = get_plan(op_kind, m, n, k, batch, stream);
    lt_check(cublasLtMatmul(lt, p.op, &alpha, B, p.a, A, p.b, &beta, C, p.c, C, p.c,
                            p.has_algo ? &p.algo : nullptr, lt_ws, lt_ws_bytes, stream),
             "matmul");
  }
};

Qwen38AttnTcContext::Qwen38AttnTcContext() : impl_(std::make_unique<Impl>()) {}
Qwen38AttnTcContext::~Qwen38AttnTcContext() = default;

void Qwen38AttnTcContext::release() noexcept {
  if (impl_) impl_->release();
}

std::uint64_t Qwen38AttnTcContext::device_bytes() const noexcept {
  return impl_ ? impl_->device_bytes() : 0ull;
}

bool Qwen38AttnTcContext::uses_bf16() const noexcept {
  return impl_ ? impl_->use_bf16 : false;
}

namespace {

inline void attn_cuda_throw_on_err(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

template <typename KvT>
void run_tiled_tc_full_attn_gated(const float* q_scratch, const float* gate_scratch, const KvT* k_kv,
                                  const KvT* v_kv, int seq_len, int pos_offset, int num_heads,
                                  int num_kv_heads, int head_dim, float* out_attn, Qwen38AttnTcContext& ctx,
                                  cudaStream_t stream) {
  auto* im = ctx.impl();
  im->ensure_init();
  const int group = num_heads / num_kv_heads;
  const int bq_cap = std::max(16, std::min(256, 2048 / std::max(1, group)));
  const std::int64_t max_kv_total_64 = static_cast<std::int64_t>(pos_offset) + static_cast<std::int64_t>(seq_len);
  const int bk_cap = (max_kv_total_64 > 8192) ? 2048 : 1024;
  const int max_bq_pad = ((std::min(seq_len, bq_cap) + 7) / 8) * 8;
  const int max_bk_pad = ((static_cast<int>(std::min<std::int64_t>(max_kv_total_64, bk_cap)) + 7) / 8) * 8;
  im->ensure_scratch(num_kv_heads, group * max_bq_pad, max_bk_pad, head_dim);

  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const bool use_bf16 = im->use_bf16;

  for (int q0 = 0; q0 < seq_len; q0 += bq_cap) {
    const int bq = std::min(bq_cap, seq_len - q0);
    const int bq_pad = ((bq + 7) / 8) * 8;
    const int qm = group * bq_pad;
    const std::int64_t kv_end_for_tile = static_cast<std::int64_t>(pos_offset) + q0 + bq;
    const int first_q_pos = pos_offset + q0;

    attn_tc_detail::attn_tc_pack_q_tile_kernel<<<dim3(qm, num_kv_heads), 256, 0, stream>>>(
        q_scratch, q0, bq, bq_pad, num_heads, num_kv_heads, head_dim, scale, use_bf16, im->q_tile);
    attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 attn_tc pack_q launch");

    for (std::int64_t k0_64 = 0; k0_64 < kv_end_for_tile; k0_64 += bk_cap) {
      const int k0 = static_cast<int>(k0_64);
      const int bk_valid = static_cast<int>(std::min<std::int64_t>(bk_cap, kv_end_for_tile - k0_64));
      const int bk_pad = ((bk_valid + 7) / 8) * 8;
      const bool is_diag_tile = (k0_64 + bk_valid > static_cast<std::int64_t>(first_q_pos) + 1);
      if (is_diag_tile) {
        attn_cuda_throw_on_err(cudaMemsetAsync(im->diag_v_nonfinite, 0, sizeof(int), stream),
                               "qwen38 attn_tc diag_v_nonfinite memset");
      }

      attn_tc_detail::attn_tc_gather_kv_tile_kernel<KvT><<<dim3(bk_pad, num_kv_heads), 256, 0, stream>>>(
          k_kv, v_kv, k0, bk_valid, bk_pad, num_kv_heads, head_dim, use_bf16, first_q_pos,
          is_diag_tile ? im->diag_v_nonfinite : nullptr, im->k_tile, im->v_tile);
      attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 attn_tc gather_kv launch");

      // GEMM 1: S[qm, bk_pad] = (Q * scale)[qm, D] @ K[bk_pad, D]^T (Q pre-scaled to match decode/prefill parity)
      im->run_gemm(0, qm, bk_pad, head_dim, num_kv_heads, 1.0f, im->q_tile, im->k_tile, 0.0f, im->s_tile, stream);

      // Online softmax + causal mask + in-place O_acc rescale
      attn_tc_detail::attn_tc_online_softmax_rescale_kernel<<<dim3(qm, num_kv_heads), 256, 0, stream>>>(
          im->s_tile, im->p_tile, im->o_acc, im->m_vec, im->l_vec, q0, bq, bq_pad, pos_offset, k0, bk_valid, bk_pad,
          group, head_dim, use_bf16);
      attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 attn_tc softmax launch");

      // GEMM 2: O_acc[qm, D] = beta * O_acc[qm, D] + P[qm, bk_pad] @ V[bk_pad, D].
      // On diagonal tiles where causal masking sets P=0 for future keys, stage GEMM into o_diag_tmp
      // and accumulate through attn_tc_diag_accumulate_kernel so 0 * future_NaN never leaks into earlier rows.
      if (is_diag_tile) {
        im->run_gemm(1, qm, head_dim, bk_pad, num_kv_heads, 1.0f, im->p_tile, im->v_tile, 0.0f, im->o_diag_tmp, stream);
        attn_tc_detail::attn_tc_diag_accumulate_kernel<<<dim3(qm, num_kv_heads), 256, 0, stream>>>(
            im->o_diag_tmp, im->p_tile, im->v_tile, im->diag_v_nonfinite, im->o_acc, q0, bq, bq_pad, pos_offset, k0,
            bk_valid, bk_pad, group, head_dim, use_bf16);
        attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 attn_tc diag_accum launch");
      } else {
        const float beta = (k0 == 0) ? 0.0f : 1.0f;
        im->run_gemm(1, qm, head_dim, bk_pad, num_kv_heads, 1.0f, im->p_tile, im->v_tile, beta, im->o_acc, stream);
      }
    }

    attn_tc_detail::attn_tc_epilogue_gate_kernel<<<dim3(qm, num_kv_heads), 256, 0, stream>>>(
        im->o_acc, im->l_vec, gate_scratch, q0, bq, bq_pad, num_heads, num_kv_heads, head_dim, out_attn);
    attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 attn_tc epilogue launch");
  }
}

template <typename KvT>
void full_attn_gated_f32_kv_impl(const float* q_with_gate, float* k_raw_inout, const float* v_in,
                                 const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                 float rms_eps, float rope_theta, int seq_len, int pos_offset,
                                 int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
                                 KvT* k_cache, KvT* v_cache, int max_cache_len,
                                 float* q_scratch, float* gate_scratch, float* out_attn,
                                 cudaStream_t stream, float* split_scratch,
                                 std::size_t split_scratch_floats, bool use_fast_attn,
                                 std::int64_t rope_pos_offset, float* q_pre_rope_out,
                                 float* k_pre_rope_out, Qwen38AttnTcContext* attn_tc_ctx) {
  if (seq_len < 1 || seq_len > kMaxGridDimY || max_cache_len < 1 ||
      max_cache_len > std::numeric_limits<int>::max() - 2048 || pos_offset < 0 || seq_len > max_cache_len ||
      pos_offset > max_cache_len - seq_len || num_heads < 1 || num_heads > kMaxGridDimY || num_kv_heads < 1 ||
      num_kv_heads > kMaxGridDimY || head_dim < 1 || head_dim > 256 || rotary_dim < 0 || rotary_dim > head_dim ||
      (rotary_dim & 1) != 0 || num_heads % num_kv_heads != 0) {
    throw std::invalid_argument("qwen38_cuda_full_attn_gated_f32_kv invalid dimensions or cache bounds");
  }
  const std::int64_t q_total_64 = static_cast<std::int64_t>(num_heads) * static_cast<std::int64_t>(head_dim);
  const std::int64_t seq_heads_64 = static_cast<std::int64_t>(seq_len) * static_cast<std::int64_t>(num_heads);
  const std::int64_t max_int_64 = static_cast<std::int64_t>(std::numeric_limits<int>::max());
  if (q_total_64 > max_int_64 - 255 || seq_heads_64 > max_int_64 ||
      q_total_64 * static_cast<std::int64_t>(seq_len) > max_int_64) {
    throw std::invalid_argument("qwen38_cuda_full_attn_gated_f32_kv launch geometry overflow");
  }
  const int q_total = num_heads * head_dim;
  const int kv_stride = num_kv_heads * head_dim;
  const std::int64_t eff_rope_pos = (rope_pos_offset >= 0) ? rope_pos_offset : static_cast<std::int64_t>(pos_offset);

  split_q_gate_kernel<float><<<dim3((q_total + 255) / 256, seq_len), 256, 0, stream>>>(
      q_with_gate, q_scratch, gate_scratch, seq_len, num_heads, head_dim);
  attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn split_q_gate launch");

  rmsnorm_zero_centered_kernel<float><<<seq_len * num_heads, 256, 0, stream>>>(
      q_scratch, reinterpret_cast<const std::uint16_t*>(q_norm_w), rms_eps, seq_len * num_heads, head_dim, q_scratch);
  attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn q_norm launch");

  rmsnorm_zero_centered_kernel<float><<<seq_len * num_kv_heads, 256, 0, stream>>>(
      k_raw_inout, reinterpret_cast<const std::uint16_t*>(k_norm_w), rms_eps, seq_len * num_kv_heads, head_dim,
      k_raw_inout);
  attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn k_norm launch");

  // Optional #880 pre-RoPE taps (post-norm, strictly before rotary transform).
  if (q_pre_rope_out != nullptr) {
    const std::size_t q_bytes = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(q_total) * sizeof(float);
    attn_cuda_throw_on_err(cudaMemcpyAsync(q_pre_rope_out, q_scratch, q_bytes, cudaMemcpyDeviceToDevice, stream),
                           "qwen38 full_attn q_pre_rope D2D");
  }
  if (k_pre_rope_out != nullptr) {
    const std::size_t k_bytes = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kv_stride) * sizeof(float);
    attn_cuda_throw_on_err(cudaMemcpyAsync(k_pre_rope_out, k_raw_inout, k_bytes, cudaMemcpyDeviceToDevice, stream),
                           "qwen38 full_attn k_pre_rope D2D");
  }

  const int half = rotary_dim >> 1;
  if (half > 0) {
    partial_rope_neox_kernel<float><<<dim3((num_heads * half + 127) / 128, seq_len), 128, 0, stream>>>(
        q_scratch, seq_len, num_heads, head_dim, rotary_dim, eff_rope_pos, rope_theta);
    attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn q_rope launch");
    partial_rope_neox_kernel<float><<<dim3((num_kv_heads * half + 127) / 128, seq_len), 128, 0, stream>>>(
        k_raw_inout, seq_len, num_kv_heads, head_dim, rotary_dim, eff_rope_pos, rope_theta);
    attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn k_rope launch");
  }

  const std::size_t cache_off = static_cast<std::size_t>(pos_offset) * static_cast<std::size_t>(kv_stride);
  const std::size_t kv_elems = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kv_stride);
  if constexpr (sizeof(KvT) == 2) {
    f32_to_bf16_kernel<<<(kv_elems + 255) / 256, 256, 0, stream>>>(k_raw_inout, k_cache + cache_off, kv_elems);
    attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn k_bf16 launch");
    f32_to_bf16_kernel<<<(kv_elems + 255) / 256, 256, 0, stream>>>(v_in, v_cache + cache_off, kv_elems);
    attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn v_bf16 launch");
  } else {
    f32_to_fp8_e4m3_kernel<<<(kv_elems + 255) / 256, 256, 0, stream>>>(k_raw_inout, k_cache + cache_off, kv_elems);
    attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn k_fp8 launch");
    f32_to_fp8_e4m3_kernel<<<(kv_elems + 255) / 256, 256, 0, stream>>>(v_in, v_cache + cache_off, kv_elems);
    attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn v_fp8 launch");
  }

  if (attn_tc_ctx != nullptr && use_fast_attn && seq_len >= 16 && (head_dim % 8) == 0) {
    run_tiled_tc_full_attn_gated<KvT>(q_scratch, gate_scratch, k_cache, v_cache, seq_len, pos_offset, num_heads,
                                      num_kv_heads, head_dim, out_attn, *attn_tc_ctx, stream);
    return;
  }
  const int group = num_heads / num_kv_heads;
  const bool aligned_vec =
      ((reinterpret_cast<std::uintptr_t>(q_scratch) & 15u) == 0u) &&
      ((reinterpret_cast<std::uintptr_t>(gate_scratch) & 15u) == 0u) &&
      ((reinterpret_cast<std::uintptr_t>(out_attn) & 15u) == 0u) &&
      ((reinterpret_cast<std::uintptr_t>(k_cache) & 15u) == 0u) &&
      ((reinterpret_cast<std::uintptr_t>(v_cache) & 15u) == 0u) &&
      (split_scratch == nullptr || ((reinterpret_cast<std::uintptr_t>(split_scratch) & 15u) == 0u));
  const bool fast_shape = use_fast_attn && aligned_vec && (head_dim == kQwenAttnHeadDim) &&
                          (group == 6 || group == 4 || group == 2 || group == 1);

  if (fast_shape) {
    const std::int64_t max_kv_len_64 = static_cast<std::int64_t>(pos_offset) + static_cast<std::int64_t>(seq_len);
    const std::int64_t max_num_blocks_64 = (max_kv_len_64 + kQwenAttnBlockK - 1) / kQwenAttnBlockK;
    const std::size_t need_scratch =
        static_cast<std::size_t>(num_heads) * static_cast<std::size_t>(max_num_blocks_64) * kQwenAttnPartStride;
    const bool have_split_scratch = (max_num_blocks_64 == 1) ||
                                    (split_scratch != nullptr && split_scratch_floats >= need_scratch);
    const bool use_split_decode =
        have_split_scratch && (seq_len == 1 || (seq_len <= 8 && max_kv_len_64 > 256));

    auto launch_decode_row = [&](int r) {
      const std::int64_t kv_len_64 = static_cast<std::int64_t>(pos_offset) + r + 1;
      const int kv_len = static_cast<int>(kv_len_64);
      const int num_blocks = static_cast<int>((kv_len_64 + kQwenAttnBlockK - 1) / kQwenAttnBlockK);
      const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(q_total);
      const float* qr = q_scratch + row_off;
      const float* gr = gate_scratch + row_off;
      float* out_r = out_attn + row_off;
      if (group == 6) {
        qwen38_gqa_attn_decode_blk64_kernel<3, 2, KvT><<<dim3(num_blocks, num_kv_heads), 64, 0, stream>>>(
            qr, gr, k_cache, v_cache, kv_len, num_blocks, num_kv_heads, split_scratch, out_r);
      } else if (group == 4) {
        qwen38_gqa_attn_decode_blk64_kernel<4, 1, KvT><<<dim3(num_blocks, num_kv_heads), 32, 0, stream>>>(
            qr, gr, k_cache, v_cache, kv_len, num_blocks, num_kv_heads, split_scratch, out_r);
      } else if (group == 2) {
        qwen38_gqa_attn_decode_blk64_kernel<2, 1, KvT><<<dim3(num_blocks, num_kv_heads), 32, 0, stream>>>(
            qr, gr, k_cache, v_cache, kv_len, num_blocks, num_kv_heads, split_scratch, out_r);
      } else {
        qwen38_gqa_attn_decode_blk64_kernel<1, 1, KvT><<<dim3(num_blocks, num_kv_heads), 32, 0, stream>>>(
            qr, gr, k_cache, v_cache, kv_len, num_blocks, num_kv_heads, split_scratch, out_r);
      }
      attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn decode_blk64 launch");
      if (num_blocks > 1) {
        qwen38_gqa_attn_decode_combine_kernel<<<num_heads, kQwenAttnHeadDim, 0, stream>>>(
            split_scratch, gr, num_heads, num_blocks, out_r);
        attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn decode_combine launch");
      }
    };

    if (use_split_decode) {
      for (int r = 0; r < seq_len; ++r) {
        launch_decode_row(r);
      }
    } else {
      if (group == 6) {
        constexpr int kTokPerCta = 4;
        qwen38_gqa_attn_prefill_blk64_kernel<3, 2, kTokPerCta, KvT>
            <<<dim3((seq_len + kTokPerCta - 1) / kTokPerCta, num_kv_heads), 256, 0, stream>>>(
                q_scratch, gate_scratch, k_cache, v_cache, seq_len, pos_offset, num_heads, num_kv_heads, out_attn);
      } else if (group == 4) {
        constexpr int kTokPerCta = 8;
        qwen38_gqa_attn_prefill_blk64_kernel<4, 1, kTokPerCta, KvT>
            <<<dim3((seq_len + kTokPerCta - 1) / kTokPerCta, num_kv_heads), 256, 0, stream>>>(
                q_scratch, gate_scratch, k_cache, v_cache, seq_len, pos_offset, num_heads, num_kv_heads, out_attn);
      } else if (group == 2) {
        constexpr int kTokPerCta = 8;
        qwen38_gqa_attn_prefill_blk64_kernel<2, 1, kTokPerCta, KvT>
            <<<dim3((seq_len + kTokPerCta - 1) / kTokPerCta, num_kv_heads), 256, 0, stream>>>(
                q_scratch, gate_scratch, k_cache, v_cache, seq_len, pos_offset, num_heads, num_kv_heads, out_attn);
      } else {
        constexpr int kTokPerCta = 8;
        qwen38_gqa_attn_prefill_blk64_kernel<1, 1, kTokPerCta, KvT>
            <<<dim3((seq_len + kTokPerCta - 1) / kTokPerCta, num_kv_heads), 256, 0, stream>>>(
                q_scratch, gate_scratch, k_cache, v_cache, seq_len, pos_offset, num_heads, num_kv_heads, out_attn);
      }
      attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn prefill_blk64 launch");
    }
    return;
  }

  causal_gqa_gated_attn_kernel<float, KvT><<<dim3(num_heads, seq_len), 256, 0, stream>>>(
      q_scratch, gate_scratch, k_cache, v_cache, seq_len, pos_offset, num_heads, num_kv_heads, head_dim, out_attn);
  attn_cuda_throw_on_err(cudaGetLastError(), "qwen38 full_attn causal_gqa launch");
}

template <typename KvT>
void pack_thermal_page_q4_0_impl(const KvT* const* k_caches_dev, const KvT* const* v_caches_dev,
                                 const std::int64_t* old_rope_pos_dev, int slot_begin, int n_tokens, int num_layers,
                                 int num_kv_heads, int head_dim, int rotary_dim, float rope_theta, int sub_block_tokens,
                                 bool use_h256, std::uint8_t* dst_packed_dev, std::uint16_t* dst_centroids_dev,
                                 std::uint32_t* crc_scratch_dev, cudaStream_t stream, float* rope_cos_sin_dev) {
  if (!k_caches_dev || !v_caches_dev || !old_rope_pos_dev || !dst_packed_dev || !dst_centroids_dev ||
      !crc_scratch_dev) {
    throw std::invalid_argument("qwen38_cuda_pack_thermal_page_q4_0: null pointer argument");
  }
  const int kv_dim = num_kv_heads * head_dim;
  if (slot_begin < 0 || n_tokens <= 0 || num_layers <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 || sub_block_tokens <= 0 ||
      (kv_dim % 32) != 0 || (use_h256 && (kv_dim % 256) != 0)) {
    throw std::invalid_argument("qwen38_cuda_pack_thermal_page_q4_0: invalid geometry");
  }
  const int n_sub = (n_tokens + sub_block_tokens - 1) / sub_block_tokens;
  const std::size_t q4_row = static_cast<std::size_t>(kv_dim / 32) * 18u;
  const std::size_t total_bytes =
      2u * static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(n_tokens) * q4_row;

  const float2* precomp_cs = nullptr;
  if (rope_cos_sin_dev != nullptr && rotary_dim > 0) {
    const int half = rotary_dim >> 1;
    const int total_pairs = n_tokens * half;
    auto* cs_out = reinterpret_cast<float2*>(rope_cos_sin_dev);
    attn_tc_detail::thermal_precompute_rope_cos_sin_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
        old_rope_pos_dev, n_tokens, rotary_dim, rope_theta, cs_out);
    QWEN38_CUDA_CHECK(cudaGetLastError());
    precomp_cs = cs_out;
  }

  attn_tc_detail::pack_thermal_page_q4_0_kernel<KvT><<<dim3(n_tokens, num_layers, 2), 256, 0, stream>>>(
      k_caches_dev, v_caches_dev, old_rope_pos_dev, precomp_cs, slot_begin, n_tokens, num_layers, num_kv_heads,
      head_dim, rotary_dim, rope_theta, use_h256, dst_packed_dev);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  attn_tc_detail::thermal_k_centroids_fp16_kernel<KvT><<<dim3((kv_dim + 255) / 256, num_layers, n_sub), 256, 0, stream>>>(
      k_caches_dev, old_rope_pos_dev, precomp_cs, slot_begin, n_tokens, num_layers, num_kv_heads, head_dim, rotary_dim,
      rope_theta, sub_block_tokens, dst_centroids_dev);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  qwen38_cuda_crc32c_async(dst_packed_dev, total_bytes, crc_scratch_dev, stream,
                           crc_scratch_dev + kQwen38Crc32cChunks);
}

template <typename KvT>
void rehydrate_thermal_page_q4_0_impl(const std::uint8_t* src_packed_dev, const std::int64_t* target_rope_pos_dev,
                                      int dst_slot_begin, int n_tokens, int num_layers, int num_kv_heads, int head_dim,
                                      int rotary_dim, float rope_theta, bool use_h256, KvT* const* k_caches_dev,
                                      KvT* const* v_caches_dev, cudaStream_t stream, float* rope_cos_sin_dev) {
  if (n_tokens <= 0) return;
  if (src_packed_dev == nullptr || target_rope_pos_dev == nullptr || k_caches_dev == nullptr ||
      v_caches_dev == nullptr) {
    throw std::invalid_argument("qwen38_cuda_rehydrate_thermal_page_q4_0: null pointer argument");
  }
  const int kv_dim = num_kv_heads * head_dim;
  if (dst_slot_begin < 0 || num_layers <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 ||
      (256 % head_dim) != 0 || (kv_dim % 32) != 0 || rotary_dim < 0 || rotary_dim > head_dim ||
      (rotary_dim & 1) != 0 || (use_h256 && (kv_dim % 256) != 0)) {
    throw std::invalid_argument("qwen38_cuda_rehydrate_thermal_page_q4_0: invalid geometry");
  }
  const float2* precomp_cs = nullptr;
  if (rope_cos_sin_dev != nullptr && rotary_dim > 0) {
    const int half = rotary_dim >> 1;
    const int total_pairs = n_tokens * half;
    auto* cs_out = reinterpret_cast<float2*>(rope_cos_sin_dev);
    attn_tc_detail::thermal_precompute_rope_cos_sin_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
        target_rope_pos_dev, n_tokens, rotary_dim, rope_theta, cs_out);
    QWEN38_CUDA_CHECK(cudaGetLastError());
    precomp_cs = cs_out;
  }
  attn_tc_detail::rehydrate_thermal_page_q4_0_to_kv_kernel<KvT><<<dim3(n_tokens, num_layers, 2), 256, 0, stream>>>(
      src_packed_dev, target_rope_pos_dev, precomp_cs, dst_slot_begin, n_tokens, num_layers, num_kv_heads, head_dim,
      rotary_dim, rope_theta, use_h256, k_caches_dev, v_caches_dev);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void qwen38_cuda_full_attn_gated_f32_kvbf16(const float* q_with_gate, float* k_raw_inout, const float* v_in,
                                            const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                            float rms_eps, float rope_theta, int seq_len, int pos_offset,
                                            int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
                                            __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int max_cache_len,
                                            float* q_scratch, float* gate_scratch, float* out_attn,
                                            cudaStream_t stream, float* split_scratch,
                                            std::size_t split_scratch_floats, bool use_fast_attn,
                                            std::int64_t rope_pos_offset, float* q_pre_rope_out,
                                            float* k_pre_rope_out, Qwen38AttnTcContext* attn_tc_ctx) {
  full_attn_gated_f32_kv_impl<std::uint16_t>(
      q_with_gate, k_raw_inout, v_in, q_norm_w, k_norm_w, rms_eps, rope_theta, seq_len, pos_offset, num_heads,
      num_kv_heads, head_dim, rotary_dim, reinterpret_cast<std::uint16_t*>(k_cache),
      reinterpret_cast<std::uint16_t*>(v_cache), max_cache_len, q_scratch, gate_scratch, out_attn, stream,
      split_scratch, split_scratch_floats, use_fast_attn, rope_pos_offset, q_pre_rope_out, k_pre_rope_out, attn_tc_ctx);
}

void qwen38_cuda_full_attn_gated_f32_kvfp8(const float* q_with_gate, float* k_raw_inout, const float* v_in,
                                           const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                           float rms_eps, float rope_theta, int seq_len, int pos_offset,
                                           int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
                                           std::uint8_t* k_cache, std::uint8_t* v_cache, int max_cache_len,
                                           float* q_scratch, float* gate_scratch, float* out_attn,
                                           cudaStream_t stream, float* split_scratch,
                                           std::size_t split_scratch_floats, bool use_fast_attn,
                                           std::int64_t rope_pos_offset, float* q_pre_rope_out,
                                           float* k_pre_rope_out, Qwen38AttnTcContext* attn_tc_ctx) {
  full_attn_gated_f32_kv_impl<std::uint8_t>(
      q_with_gate, k_raw_inout, v_in, q_norm_w, k_norm_w, rms_eps, rope_theta, seq_len, pos_offset, num_heads,
      num_kv_heads, head_dim, rotary_dim, k_cache, v_cache, max_cache_len, q_scratch, gate_scratch, out_attn, stream,
      split_scratch, split_scratch_floats, use_fast_attn, rope_pos_offset, q_pre_rope_out, k_pre_rope_out, attn_tc_ctx);
}

void qwen38_cuda_unrotate_k_bf16_to_f32(const __nv_bfloat16* k_cache, const std::int64_t* old_rope_pos_dev,
                                        int slot_begin, int count, int num_kv_heads, int head_dim, int rotary_dim,
                                        float rope_theta, float* k_pre_rope_out, cudaStream_t stream) {
  if (count <= 0) return;
  if (slot_begin < 0 || num_kv_heads <= 0 || head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim ||
      (rotary_dim & 1) != 0) {
    throw std::invalid_argument("qwen38_cuda_unrotate_k_bf16_to_f32 invalid shape");
  }
  const int kv_stride = num_kv_heads * head_dim;
  unrotate_k_to_f32_kernel<std::uint16_t><<<dim3((kv_stride + 255) / 256, std::min(count, kMaxGridDimY)), 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(k_cache), old_rope_pos_dev, slot_begin, count, num_kv_heads, head_dim,
      rotary_dim, rope_theta, k_pre_rope_out);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_unrotate_k_fp8_to_f32(const std::uint8_t* k_cache, const std::int64_t* old_rope_pos_dev,
                                       int slot_begin, int count, int num_kv_heads, int head_dim, int rotary_dim,
                                       float rope_theta, float* k_pre_rope_out, cudaStream_t stream) {
  if (count <= 0) return;
  if (slot_begin < 0 || num_kv_heads <= 0 || head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim ||
      (rotary_dim & 1) != 0) {
    throw std::invalid_argument("qwen38_cuda_unrotate_k_fp8_to_f32 invalid shape");
  }
  const int kv_stride = num_kv_heads * head_dim;
  unrotate_k_to_f32_kernel<std::uint8_t><<<dim3((kv_stride + 255) / 256, std::min(count, kMaxGridDimY)), 256, 0, stream>>>(
      k_cache, old_rope_pos_dev, slot_begin, count, num_kv_heads, head_dim, rotary_dim, rope_theta, k_pre_rope_out);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_rerotate_copy_k_bf16(const __nv_bfloat16* src_k_cache, const int* src_slots_dev,
                                      const std::int64_t* delta_pos_dev, int count, int num_kv_heads, int head_dim,
                                      int rotary_dim, float rope_theta, __nv_bfloat16* dst_k_cache,
                                      cudaStream_t stream) {
  if (count <= 0) return;
  if (num_kv_heads <= 0 || head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0) {
    throw std::invalid_argument("qwen38_cuda_rerotate_copy_k_bf16 invalid shape");
  }
  const int kv_stride = num_kv_heads * head_dim;
  rerotate_copy_k_kernel<std::uint16_t><<<dim3((kv_stride + 255) / 256, std::min(count, kMaxGridDimY)), 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(src_k_cache), src_slots_dev, delta_pos_dev, count, num_kv_heads, head_dim,
      rotary_dim, rope_theta, reinterpret_cast<std::uint16_t*>(dst_k_cache));
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_rerotate_copy_k_fp8(const std::uint8_t* src_k_cache, const int* src_slots_dev,
                                     const std::int64_t* delta_pos_dev, int count, int num_kv_heads, int head_dim,
                                     int rotary_dim, float rope_theta, std::uint8_t* dst_k_cache,
                                     cudaStream_t stream) {
  if (count <= 0) return;
  if (num_kv_heads <= 0 || head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0) {
    throw std::invalid_argument("qwen38_cuda_rerotate_copy_k_fp8 invalid shape");
  }
  const int kv_stride = num_kv_heads * head_dim;
  rerotate_copy_k_kernel<std::uint8_t><<<dim3((kv_stride + 255) / 256, std::min(count, kMaxGridDimY)), 256, 0, stream>>>(
      src_k_cache, src_slots_dev, delta_pos_dev, count, num_kv_heads, head_dim, rotary_dim, rope_theta, dst_k_cache);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_rotate_f32_to_kv_bf16(const float* k_pre_rope_f32, const float* v_f32,
                                       const std::int64_t* target_rope_pos_dev, int count, int num_kv_heads,
                                       int head_dim, int rotary_dim, float rope_theta, __nv_bfloat16* k_cache_dst,
                                       __nv_bfloat16* v_cache_dst, cudaStream_t stream) {
  if (count <= 0) return;
  if (num_kv_heads <= 0 || head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0) {
    throw std::invalid_argument("qwen38_cuda_rotate_f32_to_kv_bf16 invalid shape");
  }
  const int kv_stride = num_kv_heads * head_dim;
  rotate_f32_to_kv_kernel<std::uint16_t><<<dim3((kv_stride + 255) / 256, std::min(count, kMaxGridDimY)), 256, 0, stream>>>(
      k_pre_rope_f32, v_f32, target_rope_pos_dev, count, num_kv_heads, head_dim, rotary_dim, rope_theta,
      reinterpret_cast<std::uint16_t*>(k_cache_dst), reinterpret_cast<std::uint16_t*>(v_cache_dst));
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_rotate_f32_to_kv_fp8(const float* k_pre_rope_f32, const float* v_f32,
                                      const std::int64_t* target_rope_pos_dev, int count, int num_kv_heads,
                                      int head_dim, int rotary_dim, float rope_theta, std::uint8_t* k_cache_dst,
                                      std::uint8_t* v_cache_dst, cudaStream_t stream) {
  if (count <= 0) return;
  if (num_kv_heads <= 0 || head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0) {
    throw std::invalid_argument("qwen38_cuda_rotate_f32_to_kv_fp8 invalid shape");
  }
  const int kv_stride = num_kv_heads * head_dim;
  rotate_f32_to_kv_kernel<std::uint8_t><<<dim3((kv_stride + 255) / 256, std::min(count, kMaxGridDimY)), 256, 0, stream>>>(
      k_pre_rope_f32, v_f32, target_rope_pos_dev, count, num_kv_heads, head_dim, rotary_dim, rope_theta,
      k_cache_dst, v_cache_dst);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_pack_thermal_page_q4_0(const __nv_bfloat16* const* k_caches_dev,
                                        const __nv_bfloat16* const* v_caches_dev,
                                        const std::int64_t* old_rope_pos_dev, int slot_begin, int n_tokens,
                                        int num_layers, int num_kv_heads, int head_dim, int rotary_dim,
                                        float rope_theta, int sub_block_tokens, bool use_h256,
                                        std::uint8_t* dst_packed_dev, std::uint16_t* dst_centroids_dev,
                                        std::uint32_t* crc_scratch_dev, cudaStream_t stream,
                                        float* rope_cos_sin_dev) {
  pack_thermal_page_q4_0_impl<std::uint16_t>(
      reinterpret_cast<const std::uint16_t* const*>(k_caches_dev),
      reinterpret_cast<const std::uint16_t* const*>(v_caches_dev), old_rope_pos_dev, slot_begin, n_tokens, num_layers,
      num_kv_heads, head_dim, rotary_dim, rope_theta, sub_block_tokens, use_h256, dst_packed_dev, dst_centroids_dev,
      crc_scratch_dev, stream, rope_cos_sin_dev);
}

void qwen38_cuda_pack_thermal_page_q4_0_kvfp8(const std::uint8_t* const* k_caches_dev,
                                              const std::uint8_t* const* v_caches_dev,
                                              const std::int64_t* old_rope_pos_dev, int slot_begin, int n_tokens,
                                              int num_layers, int num_kv_heads, int head_dim, int rotary_dim,
                                              float rope_theta, int sub_block_tokens, bool use_h256,
                                              std::uint8_t* dst_packed_dev, std::uint16_t* dst_centroids_dev,
                                              std::uint32_t* crc_scratch_dev, cudaStream_t stream,
                                              float* rope_cos_sin_dev) {
  pack_thermal_page_q4_0_impl<std::uint8_t>(
      k_caches_dev, v_caches_dev, old_rope_pos_dev, slot_begin, n_tokens, num_layers, num_kv_heads, head_dim,
      rotary_dim, rope_theta, sub_block_tokens, use_h256, dst_packed_dev, dst_centroids_dev, crc_scratch_dev, stream,
      rope_cos_sin_dev);
}

void qwen38_cuda_crc32c_async(const std::uint8_t* data_dev, std::size_t total_bytes, std::uint32_t* crc_scratch_dev,
                              cudaStream_t stream, std::uint32_t* out_crc_dev) {
  if (crc_scratch_dev == nullptr) {
    throw std::invalid_argument("qwen38_cuda_crc32c_async: null crc_scratch_dev");
  }
  std::uint32_t* out_crc_ptr = (out_crc_dev != nullptr) ? out_crc_dev : (crc_scratch_dev + kQwen38Crc32cChunks);
  if (total_bytes == 0) {
    QWEN38_CUDA_CHECK(cudaMemsetAsync(out_crc_ptr, 0, sizeof(std::uint32_t), stream));
    return;
  }
  if (data_dev == nullptr) {
    throw std::invalid_argument("qwen38_cuda_crc32c_async: null data_dev");
  }
  const std::size_t chunk_len =
      std::max<std::size_t>(1u, (total_bytes + static_cast<std::size_t>(kQwen38Crc32cChunks) - 1u) /
                                    static_cast<std::size_t>(kQwen38Crc32cChunks));
  const int active_chunks = static_cast<int>((total_bytes + chunk_len - 1u) / chunk_len);
  const std::size_t last_chunk_len = total_bytes - static_cast<std::size_t>(active_chunks - 1) * chunk_len;
  const int per_group = (active_chunks + kQwen38Crc32cGroups - 1) / kQwen38Crc32cGroups;
  const int active_groups = (active_chunks + per_group - 1) / per_group;
  const std::size_t full_group_len = static_cast<std::size_t>(per_group) * chunk_len;
  const std::size_t last_group_len = total_bytes - static_cast<std::size_t>(active_groups - 1) * full_group_len;

  const auto mat_chunk = attn_tc_detail::host_crc32c_build_advance_matrix(chunk_len);
  const auto mat_last_chunk =
      (last_chunk_len == chunk_len) ? mat_chunk : attn_tc_detail::host_crc32c_build_advance_matrix(last_chunk_len);
  const auto mat_full_group = attn_tc_detail::host_crc32c_build_advance_matrix(full_group_len);
  const auto mat_last_group = (last_group_len == full_group_len)
                                  ? mat_full_group
                                  : attn_tc_detail::host_crc32c_build_advance_matrix(last_group_len);

  attn_tc_detail::crc32c_chunks_kernel<<<(active_chunks + 31) / 32, 32, 0, stream>>>(
      data_dev, total_bytes, chunk_len, active_chunks, crc_scratch_dev);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  // Layout inside crc_scratch_dev (exact kQwen38Crc32cScratchU32 = Chunks + 1 + Groups uint32s):
  // [0 .. Chunks-1]: partial CRCs, [Chunks]: default final CRC32C, [Chunks+1 .. Chunks+Groups]: group CRCs.
  std::uint32_t* group_crcs = crc_scratch_dev + kQwen38Crc32cChunks + 1;

  attn_tc_detail::crc32c_combine_groups_kernel<<<active_groups, 1, 0, stream>>>(
      crc_scratch_dev, active_chunks, per_group, active_groups, mat_chunk, mat_last_chunk, group_crcs);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  attn_tc_detail::crc32c_combine_final_kernel<<<1, 1, 0, stream>>>(
      group_crcs, active_groups, mat_full_group, mat_last_group, out_crc_ptr);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_rehydrate_thermal_page_q4_0_to_kv_bf16(
    const std::uint8_t* src_packed_dev, const std::int64_t* target_rope_pos_dev, int dst_slot_begin, int n_tokens,
    int num_layers, int num_kv_heads, int head_dim, int rotary_dim, float rope_theta, bool use_h256,
    __nv_bfloat16* const* k_caches_dev, __nv_bfloat16* const* v_caches_dev, cudaStream_t stream,
    float* rope_cos_sin_dev) {
  rehydrate_thermal_page_q4_0_impl<std::uint16_t>(
      src_packed_dev, target_rope_pos_dev, dst_slot_begin, n_tokens, num_layers, num_kv_heads, head_dim, rotary_dim,
      rope_theta, use_h256, reinterpret_cast<std::uint16_t* const*>(k_caches_dev),
      reinterpret_cast<std::uint16_t* const*>(v_caches_dev), stream, rope_cos_sin_dev);
}

void qwen38_cuda_rehydrate_thermal_page_q4_0_to_kv_fp8(
    const std::uint8_t* src_packed_dev, const std::int64_t* target_rope_pos_dev, int dst_slot_begin, int n_tokens,
    int num_layers, int num_kv_heads, int head_dim, int rotary_dim, float rope_theta, bool use_h256,
    std::uint8_t* const* k_caches_dev, std::uint8_t* const* v_caches_dev, cudaStream_t stream,
    float* rope_cos_sin_dev) {
  rehydrate_thermal_page_q4_0_impl<std::uint8_t>(
      src_packed_dev, target_rope_pos_dev, dst_slot_begin, n_tokens, num_layers, num_kv_heads, head_dim, rotary_dim,
      rope_theta, use_h256, k_caches_dev, v_caches_dev, stream, rope_cos_sin_dev);
}

void qwen38_cuda_gdn_recurrent_prefill_f32(const float* conv_out_packed, const float* z_seq, const float* a_seq,
                                           const float* b_seq, const float* a_log, const float* dt_bias,
                                           const float* norm_weight, float rms_eps, int seq_len, int num_k_heads,
                                           int num_v_heads, int k_dim, int v_dim, float* recurrent_state,
                                           float* qk_norm_scratch, float* out_seq, cudaStream_t stream,
                                           bool force_global_fallback, float* step_state_snaps) {
  if (seq_len == 0) return;
  if (seq_len < 0 || num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads % num_k_heads != 0 || k_dim <= 0 ||
      k_dim > 256 || v_dim <= 0 || v_dim > 512) {
    throw std::invalid_argument("qwen38_cuda_gdn_recurrent_prefill_f32 invalid dimensions");
  }
  const std::size_t qk_elems = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(num_k_heads * k_dim);
  float* qn = qk_norm_scratch;
  float* kn = qn + qk_elems;

  gdn_normalize_qk_packed_f32_kernel<<<dim3(num_k_heads, seq_len), 128, 0, stream>>>(
      conv_out_packed, seq_len, num_k_heads, num_v_heads, k_dim, v_dim, qn, kn);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  int dev = 0;
  QWEN38_CUDA_CHECK(cudaGetDevice(&dev));
  int max_optin_smem = 0;
  QWEN38_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));

  cudaFuncAttributes attr{};
  QWEN38_CUDA_CHECK(cudaFuncGetAttributes(&attr, gdn_recurrent_prefill_exact_f32_kernel<true>));
  const std::size_t state_bytes = static_cast<std::size_t>(k_dim) * static_cast<std::size_t>(v_dim) * sizeof(float);
  const bool use_smem = !force_global_fallback && (seq_len > 1) &&
                        (static_cast<std::size_t>(attr.sharedSizeBytes) + state_bytes <=
                         static_cast<std::size_t>(max_optin_smem));
  const int block = ((std::max(32, std::min(256, v_dim)) + 31) / 32) * 32;

  if (use_smem) {
    QWEN38_CUDA_CHECK(cudaFuncSetAttribute(gdn_recurrent_prefill_exact_f32_kernel<true>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(state_bytes)));
    gdn_recurrent_prefill_exact_f32_kernel<true><<<num_v_heads, block, state_bytes, stream>>>(
        qn, kn, conv_out_packed, z_seq, a_seq, b_seq, a_log, dt_bias, norm_weight, rms_eps, seq_len, num_k_heads,
        num_v_heads, k_dim, v_dim, recurrent_state, out_seq, step_state_snaps);
  } else {
    gdn_recurrent_prefill_exact_f32_kernel<false><<<num_v_heads, block, 0, stream>>>(
        qn, kn, conv_out_packed, z_seq, a_seq, b_seq, a_log, dt_bias, norm_weight, rms_eps, seq_len, num_k_heads,
        num_v_heads, k_dim, v_dim, recurrent_state, out_seq, step_state_snaps);
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

struct Qwen38GdnWyContext::Impl {
  struct LtPlanKey {
    int op_mode = 0;  // 0=NN, 1=NT, 2=TN in row-major C = op(A) @ op(B)
    int m = 0;
    int n = 0;
    int k = 0;
    int batch = 0;
    int tf32 = 0;
#if __cplusplus >= 202002L
    bool operator==(const LtPlanKey&) const = default;
#else
    bool operator==(const LtPlanKey& o) const noexcept {
      return op_mode == o.op_mode && m == o.m && n == o.n && k == o.k && batch == o.batch && tf32 == o.tf32;
    }
    bool operator!=(const LtPlanKey& o) const noexcept { return !(*this == o); }
#endif
  };
  struct LtPlanKeyHash {
    std::size_t operator()(const LtPlanKey& x) const noexcept {
      std::size_t h = static_cast<std::size_t>(x.op_mode);
      h = h * 1315423911u + static_cast<std::size_t>(x.m);
      h = h * 1315423911u + static_cast<std::size_t>(x.n);
      h = h * 1315423911u + static_cast<std::size_t>(x.k);
      h = h * 1315423911u + static_cast<std::size_t>(x.batch);
      h = h * 1315423911u + static_cast<std::size_t>(x.tf32);
      return h;
    }
  };
  struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
  };

  int device_id = -1;
  int sm_major = 0;
  cublasLtHandle_t lt = nullptr;
  void* lt_ws = nullptr;
  std::size_t lt_ws_bytes = 0;
  float* scratch = nullptr;
  std::size_t scratch_floats = 0;
  std::unordered_map<LtPlanKey, LtPlan, LtPlanKeyHash> plans;

  void clear_plans() noexcept {
    for (auto& kv : plans) {
      auto& p = kv.second;
      if (p.c) cublasLtMatrixLayoutDestroy(p.c);
      if (p.b) cublasLtMatrixLayoutDestroy(p.b);
      if (p.a) cublasLtMatrixLayoutDestroy(p.a);
      if (p.op) cublasLtMatmulDescDestroy(p.op);
    }
    plans.clear();
  }

  void release() noexcept {
    if (device_id >= 0) (void)cudaSetDevice(device_id);
    clear_plans();
    if (lt) {
      cublasLtDestroy(lt);
      lt = nullptr;
    }
    if (lt_ws) {
      (void)cudaFree(lt_ws);
      lt_ws = nullptr;
      lt_ws_bytes = 0;
    }
    if (scratch) {
      (void)cudaFree(scratch);
      scratch = nullptr;
      scratch_floats = 0;
    }
    device_id = -1;
  }

  ~Impl() { release(); }

  void ensure_ready(std::size_t need_floats) {
    int cur_dev = 0;
    QWEN38_CUDA_CHECK(cudaGetDevice(&cur_dev));
    if (device_id >= 0 && device_id != cur_dev) {
      release();
    }
    if (device_id != cur_dev) {
      cudaDeviceProp prop{};
      sm_major = (cudaGetDeviceProperties(&prop, cur_dev) == cudaSuccess) ? prop.major : 0;
    }
    device_id = cur_dev;
    if (!lt) {
      wy_lt_check(cublasLtCreate(&lt), "create");
    }
    constexpr std::size_t kWsBytes = 16ull << 20;
    if (!lt_ws) {
      QWEN38_CUDA_CHECK(cudaMalloc(&lt_ws, kWsBytes));
      lt_ws_bytes = kWsBytes;
    }
    if (scratch_floats < need_floats) {
      if (scratch) {
        QWEN38_CUDA_CHECK(cudaFree(scratch));
        scratch = nullptr;
        scratch_floats = 0;
      }
      QWEN38_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&scratch), need_floats * sizeof(float)));
      scratch_floats = need_floats;
    }
  }

  const LtPlan& get_plan(int op_mode, int m, int n, int k, int batch, bool use_tf32) {
    const int tf32_flag = (use_tf32 && sm_major >= 8) ? 1 : 0;
    const LtPlanKey key{op_mode, m, n, k, batch, tf32_flag};
    auto it = plans.find(key);
    if (it != plans.end()) return it->second;
    if (plans.size() >= 256) clear_plans();

    LtPlan p;
    cublasLtMatmulPreference_t pref = nullptr;
    auto cleanup = [&]() {
      if (pref) cublasLtMatmulPreferenceDestroy(pref);
      if (p.c) cublasLtMatrixLayoutDestroy(p.c);
      if (p.b) cublasLtMatrixLayoutDestroy(p.b);
      if (p.a) cublasLtMatrixLayoutDestroy(p.a);
      if (p.op) cublasLtMatmulDescDestroy(p.op);
    };
    try {
      const cublasComputeType_t ctype =
          (tf32_flag != 0) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
      wy_lt_check(cublasLtMatmulDescCreate(&p.op, ctype, CUDA_R_32F), "desc_create");
      const cublasOperation_t ta = (op_mode == 1) ? CUBLAS_OP_T : CUBLAS_OP_N;
      const cublasOperation_t tb = (op_mode == 2) ? CUBLAS_OP_T : CUBLAS_OP_N;
      wy_lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "ta");
      wy_lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "tb");

      // Row-major C[m,n] = op(A)[m,k] @ op(B)[k,n] <=> Col-major C^T[n,m] = op_lt(B)[n,k] @ op_lt(A)[k,m].
      const std::uint64_t a_rows = (op_mode == 1) ? static_cast<std::uint64_t>(k) : static_cast<std::uint64_t>(n);
      const std::uint64_t a_cols = (op_mode == 1) ? static_cast<std::uint64_t>(n) : static_cast<std::uint64_t>(k);
      const std::int64_t a_ld = static_cast<std::int64_t>(a_rows);
      const std::uint64_t b_rows = (op_mode == 2) ? static_cast<std::uint64_t>(m) : static_cast<std::uint64_t>(k);
      const std::uint64_t b_cols = (op_mode == 2) ? static_cast<std::uint64_t>(k) : static_cast<std::uint64_t>(m);
      const std::int64_t b_ld = static_cast<std::int64_t>(b_rows);

      wy_lt_check(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_32F, a_rows, a_cols, a_ld), "layout_a");
      wy_lt_check(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_32F, b_rows, b_cols, b_ld), "layout_b");
      wy_lt_check(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, static_cast<std::uint64_t>(n),
                                             static_cast<std::uint64_t>(m), static_cast<std::int64_t>(n)),
                  "layout_c");

      const std::int32_t bcnt = static_cast<std::int32_t>(batch);
      const std::int64_t stride_lt_a = static_cast<std::int64_t>(k) * static_cast<std::int64_t>(n);
      const std::int64_t stride_lt_b = static_cast<std::int64_t>(m) * static_cast<std::int64_t>(k);
      const std::int64_t stride_lt_c = static_cast<std::int64_t>(m) * static_cast<std::int64_t>(n);
      wy_lt_check(cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)),
                  "a_batch");
      wy_lt_check(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)),
                  "b_batch");
      wy_lt_check(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt)),
                  "c_batch");
      wy_lt_check(cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_lt_a,
                                                   sizeof(stride_lt_a)),
                  "a_stride");
      wy_lt_check(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_lt_b,
                                                   sizeof(stride_lt_b)),
                  "b_stride");
      wy_lt_check(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_lt_c,
                                                   sizeof(stride_lt_c)),
                  "c_stride");

      wy_lt_check(cublasLtMatmulPreferenceCreate(&pref), "pref_create");
      wy_lt_check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes,
                                                       sizeof(lt_ws_bytes)),
                  "pref_ws");
      cublasLtMatmulHeuristicResult_t heur{};
      int found = 0;
      const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.a, p.b, p.c, p.c, pref, 1, &heur, &found);
      cublasLtMatmulPreferenceDestroy(pref);
      pref = nullptr;
      if (hst == CUBLAS_STATUS_SUCCESS && found > 0) {
        p.algo = heur.algo;
        p.has_algo = true;
      }
      return plans.emplace(key, p).first->second;
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void run_gemm(int op_mode, int m, int n, int k, int batch, float alpha, const float* A, const float* B, float beta,
                float* C, cudaStream_t stream, bool use_tf32 = false) {
    const LtPlan& p = get_plan(op_mode, m, n, k, batch, use_tf32);
    wy_lt_check(cublasLtMatmul(lt, p.op, &alpha, B, p.a, A, p.b, &beta, C, p.c, C, p.c,
                               p.has_algo ? &p.algo : nullptr, lt_ws, lt_ws_bytes, stream),
                "matmul");
  }
};

Qwen38GdnWyContext::Qwen38GdnWyContext() : impl_(std::make_unique<Impl>()) {}
Qwen38GdnWyContext::~Qwen38GdnWyContext() = default;

void Qwen38GdnWyContext::release() noexcept {
  if (impl_) impl_->release();
}

std::uint64_t Qwen38GdnWyContext::device_bytes() const noexcept {
  if (!impl_) return 0ull;
  return static_cast<std::uint64_t>(impl_->scratch_floats) * sizeof(float) +
         static_cast<std::uint64_t>(impl_->lt_ws_bytes);
}

void qwen38_cuda_gdn_chunkwise_wy_prefill_f32(const float* conv_out_packed, const float* z_seq, const float* a_seq,
                                              const float* b_seq, const float* a_log, const float* dt_bias,
                                              const float* norm_weight, float rms_eps, int seq_len, int num_k_heads,
                                              int num_v_heads, int k_dim, int v_dim, float* recurrent_state,
                                              float* qk_norm_scratch, float* out_seq, Qwen38GdnWyContext& wy_ctx,
                                              cudaStream_t stream, bool allow_tf32) {
  if (seq_len == 0) return;
  if (seq_len < 0 || num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads % num_k_heads != 0 || k_dim <= 0 ||
      k_dim > 256 || v_dim <= 0 || v_dim > 512) {
    throw std::invalid_argument("qwen38_cuda_gdn_chunkwise_wy_prefill_f32 invalid dimensions");
  }
  if (seq_len < 16) {
    qwen38_cuda_gdn_recurrent_prefill_f32(conv_out_packed, z_seq, a_seq, b_seq, a_log, dt_bias, norm_weight, rms_eps,
                                          seq_len, num_k_heads, num_v_heads, k_dim, v_dim, recurrent_state,
                                          qk_norm_scratch, out_seq, stream, false);
    return;
  }

  // Stage 0: Identical L2 normalization of Q and K (q scaled by 1/sqrt(k_dim)).
  const std::size_t qk_elems = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(num_k_heads * k_dim);
  float* qn = qk_norm_scratch;
  float* kn = qn + qk_elems;
  gdn_normalize_qk_packed_f32_kernel<<<dim3(num_k_heads, seq_len), 128, 0, stream>>>(
      conv_out_packed, seq_len, num_k_heads, num_v_heads, k_dim, v_dim, qn, kn);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  const int n_chunks = (seq_len + kWyChunk - 1) / kWyChunk;
  const int B_all = n_chunks * num_v_heads;
  const std::size_t ck_elems = static_cast<std::size_t>(B_all) * kWyChunk * static_cast<std::size_t>(k_dim);
  const std::size_t cv_elems = static_cast<std::size_t>(B_all) * kWyChunk * static_cast<std::size_t>(v_dim);
  const std::size_t cc_elems = static_cast<std::size_t>(B_all) * kWyChunk * kWyChunk;
  const std::size_t state_elems = static_cast<std::size_t>(k_dim) * static_cast<std::size_t>(v_dim);
  const std::size_t h_all_elems = static_cast<std::size_t>(B_all) * state_elems;
  const std::size_t g_cum_elems = static_cast<std::size_t>(B_all) * kWyChunk;
  const std::size_t g_end_elems = static_cast<std::size_t>(B_all);

  auto align64 = [](std::size_t x) noexcept { return (x + 63u) & ~std::size_t(63u); };
  std::size_t off = 0;
  const std::size_t o_Q = off;       off += align64(ck_elems);
  const std::size_t o_K = off;       off += align64(ck_elems);
  const std::size_t o_Kbeta = off;   off += align64(ck_elems);  // reused for W after Stage 1b
  const std::size_t o_Kgbeta = off;  off += align64(ck_elems);
  const std::size_t o_Vbeta = off;   off += align64(cv_elems);  // reused for O_chk after Stage 3
  const std::size_t o_U = off;       off += align64(cv_elems);  // updated in-place to V_new (Delta) in Stage 4
  const std::size_t o_A = off;       off += align64(cc_elems);  // updated in-place to T_wy in Stage 2
  const std::size_t o_QK = off;      off += align64(cc_elems);  // updated in-place to P in Stage 2
  const std::size_t o_Hall = off;    off += align64(h_all_elems);
  const std::size_t o_Gcum = off;    off += align64(g_cum_elems);
  const std::size_t o_Gend = off;    off += align64(g_end_elems);

  auto* ctx = wy_ctx.impl();
  ctx->ensure_ready(off);
  float* base = ctx->scratch;
  float* Q_chk = base + o_Q;
  float* K_chk = base + o_K;
  float* K_beta = base + o_Kbeta;
  float* K_g_beta = base + o_Kgbeta;
  float* V_beta = base + o_Vbeta;
  float* U_buf = base + o_U;
  float* A_raw = base + o_A;
  float* QK_buf = base + o_QK;
  float* H_all = base + o_Hall;
  float* G_cum = base + o_Gcum;
  float* G_end = base + o_Gend;

  // Stage 1: Coalesced chunk gather + cumulative log-decay.
  gdn_wy_stage1_gather_kernel<<<B_all, 128, 0, stream>>>(qn, kn, conv_out_packed, a_seq, b_seq, a_log, dt_bias, seq_len,
                                                         num_k_heads, num_v_heads, k_dim, v_dim, Q_chk, K_chk, K_beta,
                                                         K_g_beta, V_beta, G_cum, G_end);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  // Stage 1b: Intra-chunk Gram products A_raw = K_beta @ K_chk^T and QK = Q_chk @ K_chk^T.
  ctx->run_gemm(/*NT=*/1, kWyChunk, kWyChunk, k_dim, B_all, 1.0f, K_beta, K_chk, 0.0f, A_raw, stream, allow_tf32);
  ctx->run_gemm(/*NT=*/1, kWyChunk, kWyChunk, k_dim, B_all, 1.0f, Q_chk, K_chk, 0.0f, QK_buf, stream, allow_tf32);

  // Stage 2: Exact 64x64 triangular inversion A_raw -> T_wy and causal decay QK -> P.
  gdn_wy_stage2_invert_and_scale_kernel<<<B_all, kWyChunk, 0, stream>>>(G_cum, seq_len, num_v_heads, A_raw, QK_buf);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  // Stage 2b: In-place Q_chk -> Q_g and K_chk -> K_end.
  gdn_wy_stage2b_scale_qk_kernel<<<B_all, 128, 0, stream>>>(G_cum, G_end, seq_len, num_v_heads, k_dim, Q_chk, K_chk);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  // Stage 3: WY factors W = T_wy @ K_g_beta (into K_beta) and U = T_wy @ V_beta.
  float* W_buf = K_beta;
  ctx->run_gemm(/*NN=*/0, kWyChunk, k_dim, kWyChunk, B_all, 1.0f, A_raw, K_g_beta, 0.0f, W_buf, stream, allow_tf32);
  ctx->run_gemm(/*NN=*/0, kWyChunk, v_dim, kWyChunk, B_all, 1.0f, A_raw, V_beta, 0.0f, U_buf, stream, allow_tf32);

  // Stage 4: Inter-chunk recurrence across n_chunks = ceil(seq_len / 64) steps (batch = num_v_heads).
  // Uses TF32 Tensor Cores on SM >= 80 when allow_tf32=true (with 3 MiB recurrent_state L2-resident)
  // and exact IEEE CUBLAS_COMPUTE_32F on SM70 / allow_tf32=false.
  const std::size_t chunk_ck = static_cast<std::size_t>(num_v_heads) * kWyChunk * static_cast<std::size_t>(k_dim);
  const std::size_t chunk_cv = static_cast<std::size_t>(num_v_heads) * kWyChunk * static_cast<std::size_t>(v_dim);
  const std::size_t chunk_state = static_cast<std::size_t>(num_v_heads) * state_elems;
  const dim3 state_grid(static_cast<unsigned int>((state_elems + 255u) / 256u),
                        static_cast<unsigned int>(num_v_heads));
  for (int c = 0; c < n_chunks; ++c) {
    const float* W_c = W_buf + static_cast<std::size_t>(c) * chunk_ck;
    const float* K_end_c = K_chk + static_cast<std::size_t>(c) * chunk_ck;
    float* U_c = U_buf + static_cast<std::size_t>(c) * chunk_cv;  // becomes V_new_c = Delta_c
    float* H_c = H_all + static_cast<std::size_t>(c) * chunk_state;
    const float* G_end_c = G_end + static_cast<std::size_t>(c) * static_cast<std::size_t>(num_v_heads);

    ctx->run_gemm(/*NN=*/0, kWyChunk, v_dim, k_dim, num_v_heads, -1.0f, W_c, recurrent_state, 1.0f, U_c, stream,
                  allow_tf32);
    gdn_wy_stage4_snapshot_and_decay_state_kernel<<<state_grid, 256, 0, stream>>>(recurrent_state, H_c, G_end_c,
                                                                                   num_v_heads, state_elems);
    QWEN38_CUDA_CHECK(cudaGetLastError());
    ctx->run_gemm(/*TN=*/2, k_dim, v_dim, kWyChunk, num_v_heads, 1.0f, K_end_c, U_c, 1.0f, recurrent_state, stream,
                  allow_tf32);
  }

  // Stage 5: Parallel intra+inter chunk outputs O_chk = Q_g @ H_all + P @ V_new (reuses V_beta buffer).
  float* O_chk = V_beta;
  ctx->run_gemm(/*NN=*/0, kWyChunk, v_dim, k_dim, B_all, 1.0f, Q_chk, H_all, 0.0f, O_chk, stream, allow_tf32);
  ctx->run_gemm(/*NN=*/0, kWyChunk, v_dim, kWyChunk, B_all, 1.0f, QK_buf, U_buf, 1.0f, O_chk, stream, allow_tf32);

  const int block = ((std::max(32, std::min(256, v_dim)) + 31) / 32) * 32;
  gdn_wy_stage5_rmsnorm_scatter_kernel<<<seq_len * num_v_heads, block, 0, stream>>>(
      O_chk, z_seq, norm_weight, rms_eps, seq_len, num_v_heads, v_dim, out_seq);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_causal_conv1d_silu_ring_prefill_f32(const float* x_seq, const float* conv_weight, int seq_len,
                                                     int conv_dim, int kernel_size, float* conv_state_ring,
                                                     float* out_seq, cudaStream_t stream) {
  if (seq_len <= 0 || conv_dim <= 0) return;
  if (kernel_size < 1 || kernel_size > 8) {
    throw std::invalid_argument("causal_conv1d_silu_ring unsupported kernel_size");
  }
  if (seq_len > 1 && out_seq == x_seq) {
    throw std::invalid_argument("causal_conv1d_silu_ring_prefill_f32 does not support in-place out_seq == x_seq for seq_len > 1");
  }
  const unsigned int gx = static_cast<unsigned int>((conv_dim + 255) / 256);
  if (seq_len == 1) {
    causal_conv1d_silu_ring_step_kernel<<<gx, 256, 0, stream>>>(x_seq, conv_weight, conv_dim, kernel_size,
                                                                conv_state_ring, out_seq);
  } else {
    const unsigned int gy = std::min<unsigned int>(65535u, static_cast<unsigned int>((seq_len + 15) / 16));
    causal_conv1d_silu_ring_prefill_2d_kernel<<<dim3(gx, gy), 256, 0, stream>>>(
        x_seq, conv_weight, conv_state_ring, seq_len, conv_dim, kernel_size, out_seq);
    causal_conv1d_silu_ring_update_kernel<<<gx, 256, 0, stream>>>(x_seq, seq_len, conv_dim, kernel_size,
                                                                  conv_state_ring);
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_causal_conv1d_silu_ring_decode_batch_f32(const float* x_batch, const float* conv_weight, int batch,
                                                          int conv_dim, int kernel_size,
                                                          float* const* conv_state_ring_ptrs_dev, float* out_batch,
                                                          cudaStream_t stream) {
  if (batch <= 0 || conv_dim <= 0) return;
  if (kernel_size < 1 || kernel_size > 8) {
    throw std::invalid_argument("causal_conv1d_silu_ring_decode_batch unsupported kernel_size");
  }
  const dim3 grid(static_cast<unsigned int>((conv_dim + 255) / 256), static_cast<unsigned int>(batch));
  causal_conv1d_silu_ring_decode_batch_kernel<<<grid, 256, 0, stream>>>(
      x_batch, conv_weight, batch, conv_dim, kernel_size, conv_state_ring_ptrs_dev, out_batch);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_causal_conv1d_silu_decode_batch_f32(const float* x_batch, const float* conv_weight, int batch,
                                                     int conv_dim, int kernel_size,
                                                     float* const* conv_state_ptrs_dev, float* out_batch,
                                                     cudaStream_t stream) {
  if (batch <= 0 || conv_dim <= 0) return;
  if (kernel_size < 1 || kernel_size > 8) throw std::invalid_argument("causal_conv1d_silu unsupported kernel_size");
  causal_conv1d_silu_decode_batch_f32_kernel<<<dim3((conv_dim + 255) / 256, batch), 256, 0, stream>>>(
      x_batch, conv_weight, batch, conv_dim, kernel_size, conv_state_ptrs_dev, out_batch);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_gdn_decode_step_batch_f32(const float* conv_out_batch, const float* z_batch, const float* a_batch,
                                           const float* b_batch, const float* a_log, const float* dt_bias,
                                           const float* norm_weight, float rms_eps, int batch, int num_k_heads,
                                           int num_v_heads, int k_dim, int v_dim, float* const* rec_state_ptrs_dev,
                                           float* qk_norm_scratch, float* out_batch, cudaStream_t stream) {
  if (batch <= 0) return;
  if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads % num_k_heads != 0 || k_dim <= 0 || k_dim > 256 ||
      v_dim <= 0 || v_dim > 512) {
    throw std::invalid_argument("qwen38_cuda_gdn_decode_step_batch_f32 invalid dimensions");
  }
  const std::size_t qk_elems = static_cast<std::size_t>(batch) * static_cast<std::size_t>(num_k_heads * k_dim);
  float* qn = qk_norm_scratch;
  float* kn = qn + qk_elems;
  gdn_normalize_qk_packed_f32_kernel<<<dim3(num_k_heads, batch), 128, 0, stream>>>(
      conv_out_batch, batch, num_k_heads, num_v_heads, k_dim, v_dim, qn, kn);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  if (k_dim == 128 && v_dim == 128) {
    gdn_decode_step_batch_128x128_f32_kernel<<<dim3(num_v_heads, batch), 512, 0, stream>>>(
        qn, kn, conv_out_batch, z_batch, a_batch, b_batch, a_log, dt_bias, norm_weight, rms_eps, batch, num_k_heads,
        num_v_heads, rec_state_ptrs_dev, out_batch);
  } else {
    const int block = ((std::max(32, std::min(256, v_dim)) + 31) / 32) * 32;
    gdn_decode_step_batch_f32_kernel<<<dim3(num_v_heads, batch), block, 0, stream>>>(
        qn, kn, conv_out_batch, z_batch, a_batch, b_batch, a_log, dt_bias, norm_weight, rms_eps, batch, num_k_heads,
        num_v_heads, k_dim, v_dim, rec_state_ptrs_dev, out_batch);
  }
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_swizzle_nvfp4_scales_128x4(const std::uint8_t* src, std::uint8_t* dst, int rows, int scale_cols,
                                            cudaStream_t stream) {
  if (rows <= 0 || scale_cols <= 0) throw std::invalid_argument("swizzle_nvfp4_scales_128x4 bad shape");
  const int pad_rows = ((rows + 127) / 128) * 128;
  const int pad_cols = ((scale_cols + 3) / 4) * 4;
  const std::size_t total = static_cast<std::size_t>(pad_rows) * static_cast<std::size_t>(pad_cols);
  const int grid = static_cast<int>((total + 255u) / 256u);
  swizzle_nvfp4_scales_128x4_kernel<<<grid, 256, 0, stream>>>(src, dst, rows, scale_cols, pad_rows, pad_cols);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_unswizzle_nvfp4_scales_128x4(const std::uint8_t* src_swizzled, std::uint8_t* dst_row_major, int rows,
                                              int scale_cols, cudaStream_t stream) {
  if (rows <= 0 || scale_cols <= 0) throw std::invalid_argument("unswizzle_nvfp4_scales_128x4 bad shape");
  const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(scale_cols);
  const int grid = static_cast<int>((total + 255u) / 256u);
  unswizzle_nvfp4_scales_128x4_kernel<<<grid, 256, 0, stream>>>(src_swizzled, dst_row_major, rows, scale_cols);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_nvfp4_swizzled_w4a4_linear_f32(const std::uint8_t* x_fp4, const std::uint8_t* x_sf_swizzled,
                                                const std::uint8_t* w_fp4, const std::uint8_t* w_sf_swizzled,
                                                float alpha, int m, int out_features, int in_features, float* out_f32,
                                                cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0 || (in_features & 15) != 0) {
    throw std::invalid_argument("nvfp4_swizzled_w4a4_linear_f32 bad args");
  }
  nvfp4_swizzled_w4a4_linear_f32_kernel<<<dim3(static_cast<unsigned>(out_features), static_cast<unsigned>(m)), 128, 0,
                                          stream>>>(x_fp4, x_sf_swizzled, w_fp4, w_sf_swizzled, alpha, m, out_features,
                                                    in_features, out_f32);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_quant_f32_to_nvfp4_swizzled(const float* x, std::uint8_t* out_fp4, std::uint8_t* out_sf, int m, int k,
                                             float input_scale, cudaStream_t stream) {
  if (m <= 0 || k <= 0 || (k & 15) != 0 || !(input_scale > 0.0f)) {
    throw std::invalid_argument("quant_f32_to_nvfp4_swizzled bad args");
  }
  const int pad_rows = ((m + 127) / 128) * 128;
  const int pad_bcols = (((k >> 4) + 3) / 4) * 4;
  const std::size_t total_blks = static_cast<std::size_t>(pad_rows) * static_cast<std::size_t>(pad_bcols);
  const int grid = static_cast<int>((total_blks + 15u) / 16u);
  quant_f32_to_nvfp4_swizzled_kernel<false><<<grid, 256, 0, stream>>>(
      x, nullptr, out_fp4, out_sf, m, k, pad_rows, pad_bcols, 1.0f / input_scale);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_swiglu_mul_to_nvfp4_swizzled(const float* gate, const float* up, std::uint8_t* out_fp4,
                                              std::uint8_t* out_sf, int m, int k, float input_scale,
                                              cudaStream_t stream) {
  if (m <= 0 || k <= 0 || (k & 15) != 0 || !(input_scale > 0.0f)) {
    throw std::invalid_argument("swiglu_mul_to_nvfp4_swizzled bad args");
  }
  const int pad_rows = ((m + 127) / 128) * 128;
  const int pad_bcols = (((k >> 4) + 3) / 4) * 4;
  const std::size_t total_blks = static_cast<std::size_t>(pad_rows) * static_cast<std::size_t>(pad_bcols);
  const int grid = static_cast<int>((total_blks + 15u) / 16u);
  quant_f32_to_nvfp4_swizzled_kernel<true><<<grid, 256, 0, stream>>>(
      gate, up, out_fp4, out_sf, m, k, pad_rows, pad_bcols, 1.0f / input_scale);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_argmax_batch_f32(const float* logits, int batch, int vocab, std::int32_t* out_ids,
                                  cudaStream_t stream) {
  if (batch <= 0 || vocab <= 0) throw std::invalid_argument("argmax_batch_f32 bad args");
  argmax_batch_f32_kernel<<<batch, 256, 0, stream>>>(logits, batch, vocab, out_ids);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

namespace {

template <typename KvT>
void full_attn_decode_batch_f32_kv_impl(
    const float* q_with_gate_batch, const float* k_raw_batch, const float* v_in_batch,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int batch,
    const int* phys_pos_dev, const std::int64_t* rope_pos_dev, int num_heads, int num_kv_heads, int head_dim,
    int rotary_dim, KvT* const* k_cache_ptrs_dev, KvT* const* v_cache_ptrs_dev,
    float* q_scratch, float* gate_scratch, float* split_scratch, std::size_t split_scratch_floats,
    float* out_attn_batch, bool use_fast_attn, cudaStream_t stream) {
  if (batch <= 0) return;
  if (batch > kMaxGridDimY || head_dim <= 0 || head_dim > 256 || num_heads <= 0 || num_heads > kMaxGridDimY ||
      num_kv_heads <= 0 || num_kv_heads > kMaxGridDimY || rotary_dim < 0 || rotary_dim > head_dim ||
      (rotary_dim & 1) != 0 || num_heads % num_kv_heads != 0) {
    throw std::invalid_argument("qwen38_cuda_full_attn_decode_batch_f32 invalid dimensions");
  }
  full_attn_decode_prep_q_batch_kernel<<<dim3(num_heads, batch), 256, 0, stream>>>(
      q_with_gate_batch, reinterpret_cast<const std::uint16_t*>(q_norm_w), rms_eps, rope_theta, rope_pos_dev, batch,
      num_heads, head_dim, rotary_dim, q_scratch, gate_scratch);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  full_attn_decode_prep_kv_batch_kernel<KvT><<<dim3(num_kv_heads, batch), 256, 0, stream>>>(
      k_raw_batch, v_in_batch, reinterpret_cast<const std::uint16_t*>(k_norm_w), rms_eps, rope_theta, phys_pos_dev,
      rope_pos_dev, batch, num_kv_heads, head_dim, rotary_dim, k_cache_ptrs_dev, v_cache_ptrs_dev);
  QWEN38_CUDA_CHECK(cudaGetLastError());

  const int group = num_heads / num_kv_heads;
  const std::size_t need_scratch = qwen38_cuda_full_attn_decode_batch_scratch_floats(batch, num_heads);
  const bool aligned_vec = ((reinterpret_cast<std::uintptr_t>(q_scratch) & 15u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(split_scratch) & 15u) == 0u);
  const bool fast_shape = use_fast_attn && aligned_vec && (head_dim == kQwenAttnHeadDim) &&
                          (group == 6 || group == 4 || group == 2 || group == 1) &&
                          (split_scratch != nullptr) && (split_scratch_floats >= need_scratch);
  if (fast_shape) {
    const dim3 sgrid(kQwen38DecodeBatchSplits, num_kv_heads, batch);
    if (group == 6) {
      qwen38_gqa_attn_decode_batch_splitk_g6_w4_kernel<KvT><<<sgrid, 128, 0, stream>>>(
          q_scratch, k_cache_ptrs_dev, v_cache_ptrs_dev, phys_pos_dev, batch, num_heads, num_kv_heads, split_scratch);
    } else if (group == 4) {
      qwen38_gqa_attn_decode_batch_splitk_kernel<4, 1, KvT><<<sgrid, 32, 0, stream>>>(
          q_scratch, k_cache_ptrs_dev, v_cache_ptrs_dev, phys_pos_dev, batch, num_heads, num_kv_heads, split_scratch);
    } else if (group == 2) {
      qwen38_gqa_attn_decode_batch_splitk_kernel<2, 1, KvT><<<sgrid, 32, 0, stream>>>(
          q_scratch, k_cache_ptrs_dev, v_cache_ptrs_dev, phys_pos_dev, batch, num_heads, num_kv_heads, split_scratch);
    } else {
      qwen38_gqa_attn_decode_batch_splitk_kernel<1, 1, KvT><<<sgrid, 32, 0, stream>>>(
          q_scratch, k_cache_ptrs_dev, v_cache_ptrs_dev, phys_pos_dev, batch, num_heads, num_kv_heads, split_scratch);
    }
    QWEN38_CUDA_CHECK(cudaGetLastError());
    qwen38_gqa_attn_decode_batch_combine_kernel<<<dim3(num_heads, batch), kQwenAttnHeadDim, 0, stream>>>(
        split_scratch, gate_scratch, phys_pos_dev, batch, num_heads, out_attn_batch);
    QWEN38_CUDA_CHECK(cudaGetLastError());
  } else {
    qwen38_gqa_attn_decode_batch_generic_kernel<KvT><<<dim3(num_heads, batch), 256, 0, stream>>>(
        q_scratch, gate_scratch, k_cache_ptrs_dev, v_cache_ptrs_dev, phys_pos_dev, batch, num_heads, num_kv_heads,
        head_dim, out_attn_batch);
    QWEN38_CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace

void qwen38_cuda_full_attn_decode_batch_f32_kvbf16(
    const float* q_with_gate_batch, const float* k_raw_batch, const float* v_in_batch,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int batch,
    const int* phys_pos_dev, const std::int64_t* rope_pos_dev, int num_heads, int num_kv_heads, int head_dim,
    int rotary_dim, __nv_bfloat16* const* k_cache_ptrs_dev, __nv_bfloat16* const* v_cache_ptrs_dev,
    float* q_scratch, float* gate_scratch, float* split_scratch, std::size_t split_scratch_floats,
    float* out_attn_batch, bool use_fast_attn, cudaStream_t stream) {
  full_attn_decode_batch_f32_kv_impl<std::uint16_t>(
      q_with_gate_batch, k_raw_batch, v_in_batch, q_norm_w, k_norm_w, rms_eps, rope_theta, batch, phys_pos_dev,
      rope_pos_dev, num_heads, num_kv_heads, head_dim, rotary_dim,
      reinterpret_cast<std::uint16_t* const*>(k_cache_ptrs_dev),
      reinterpret_cast<std::uint16_t* const*>(v_cache_ptrs_dev), q_scratch, gate_scratch, split_scratch,
      split_scratch_floats, out_attn_batch, use_fast_attn, stream);
}

void qwen38_cuda_full_attn_decode_batch_f32_kvfp8(
    const float* q_with_gate_batch, const float* k_raw_batch, const float* v_in_batch,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int batch,
    const int* phys_pos_dev, const std::int64_t* rope_pos_dev, int num_heads, int num_kv_heads, int head_dim,
    int rotary_dim, std::uint8_t* const* k_cache_ptrs_dev, std::uint8_t* const* v_cache_ptrs_dev,
    float* q_scratch, float* gate_scratch, float* split_scratch, std::size_t split_scratch_floats,
    float* out_attn_batch, bool use_fast_attn, cudaStream_t stream) {
  full_attn_decode_batch_f32_kv_impl<std::uint8_t>(
      q_with_gate_batch, k_raw_batch, v_in_batch, q_norm_w, k_norm_w, rms_eps, rope_theta, batch, phys_pos_dev,
      rope_pos_dev, num_heads, num_kv_heads, head_dim, rotary_dim, k_cache_ptrs_dev, v_cache_ptrs_dev, q_scratch,
      gate_scratch, split_scratch, split_scratch_floats, out_attn_batch, use_fast_attn, stream);
}

void qwen38_cuda_quant_gdn_state_f32_to_i8(const float* src_f32, std::uint8_t* dst_packed, int num_rows, int v_dim,
                                         cudaStream_t stream) {
  if (num_rows <= 0 || v_dim <= 0) return;
  if (!src_f32 || !dst_packed) throw std::invalid_argument("quant_gdn_state_f32_to_i8 null pointer");
  QWEN38_CUDA_CHECK(qwen38_cuda_quant_gdn_state_f32_to_i8_checked(src_f32, dst_packed, num_rows, v_dim, stream));
}

cudaError_t qwen38_cuda_quant_gdn_state_f32_to_i8_checked(const float* src_f32, std::uint8_t* dst_packed, int num_rows,
                                                          int v_dim, cudaStream_t stream) noexcept {
  if (num_rows <= 0 || v_dim <= 0) return cudaSuccess;
  if (!src_f32 || !dst_packed) return cudaErrorInvalidValue;
  const std::size_t q_bytes = qwen38_gdn_state_int8_q_bytes_aligned(num_rows, v_dim);
  auto* dst_i8 = reinterpret_cast<std::int8_t*>(dst_packed);
  auto* dst_scales = reinterpret_cast<float*>(dst_packed + q_bytes);
  quant_gdn_state_f32_to_i8_kernel<<<num_rows, 128, 0, stream>>>(src_f32, dst_i8, dst_scales, num_rows, v_dim);
  return cudaGetLastError();
}

void qwen38_cuda_dequant_gdn_state_i8_to_f32(const std::uint8_t* src_packed, float* dst_f32, int num_rows, int v_dim,
                                             cudaStream_t stream) {
  if (num_rows <= 0 || v_dim <= 0) return;
  if (!src_packed || !dst_f32) throw std::invalid_argument("dequant_gdn_state_i8_to_f32 null pointer");
  const std::size_t q_bytes = qwen38_gdn_state_int8_q_bytes_aligned(num_rows, v_dim);
  const auto* src_i8 = reinterpret_cast<const std::int8_t*>(src_packed);
  const auto* src_scales = reinterpret_cast<const float*>(src_packed + q_bytes);
  dequant_gdn_state_i8_to_f32_kernel<<<num_rows, 128, 0, stream>>>(src_i8, src_scales, dst_f32, num_rows, v_dim);
  QWEN38_CUDA_CHECK(cudaGetLastError());
}

Qwen38BlockRunOutput run_qwen38_blocks_gpu(const Qwen38BlockBundleHost& bundle, bool use_chunk_prefill, int chunk_size,
                                           bool use_calibrated_fp8_input_scale) {
  const Qwen38Config& c = bundle.cfg;
  c.validate();
  const int S = static_cast<int>(bundle.token_ids.size());
  const int H = c.hidden_size;
  const int I = c.intermediate_size;
  if (S == 0 || bundle.layers.empty() ||
      bundle.prompt_embeddings_bf16.size() != static_cast<std::size_t>(S * H)) {
    throw std::invalid_argument("run_qwen38_blocks_gpu invalid bundle");
  }

  DeviceContext ctx(0);
  ctx.bind_to_current_thread();

  std::size_t vram_free_before = 0, vram_total = 0;
  QWEN38_CUDA_CHECK(cudaMemGetInfo(&vram_free_before, &vram_total));

  // Upload layer weights + allocate per-layer states.
  std::vector<DevBlockLayer> dl(bundle.layers.size());
  std::vector<DevBuf<float>> d_conv_states(bundle.layers.size());
  std::vector<DevBuf<float>> d_rec_states(bundle.layers.size());
  std::vector<DevBuf<std::uint16_t>> d_k_caches(bundle.layers.size());
  std::vector<DevBuf<std::uint16_t>> d_v_caches(bundle.layers.size());

  const int cd = c.linear_conv_dim();
  const int kd = c.linear_key_dim();
  const int vd = c.linear_value_dim();
  const int nhv = c.linear_num_value_heads;
  const int qg_dim = c.full_q_proj_out_dim();
  const int kv_dim = c.full_kv_proj_out_dim();
  const int attn_dim = c.num_attention_heads * c.head_dim;

  for (std::size_t li = 0; li < bundle.layers.size(); ++li) {
    const auto& hl = bundle.layers[li];
    dl[li].kind = hl.kind;
    dl[li].input_layernorm.upload(hl.input_layernorm.data(), hl.input_layernorm.size());
    dl[li].post_attention_layernorm.upload(hl.post_attention_layernorm.data(), hl.post_attention_layernorm.size());
    if (hl.kind == Qwen38LayerKind::LinearAttention) {
      dl[li].in_proj_qkv = DevProjWeights::from_host(hl.in_proj_qkv);
      dl[li].in_proj_z = DevProjWeights::from_host(hl.in_proj_z);
      dl[li].in_proj_a = DevProjWeights::from_host(hl.in_proj_a);
      dl[li].in_proj_b = DevProjWeights::from_host(hl.in_proj_b);
      dl[li].out_proj = DevProjWeights::from_host(hl.out_proj);
      dl[li].A_log.upload(hl.A_log.data(), hl.A_log.size());
      dl[li].dt_bias.upload(hl.dt_bias.data(), hl.dt_bias.size());
      dl[li].conv1d_weight.upload(hl.conv1d_weight.data(), hl.conv1d_weight.size());
      dl[li].linear_norm_weight.upload(hl.linear_norm_weight.data(), hl.linear_norm_weight.size());
      d_conv_states[li].allocate(static_cast<std::size_t>(cd * c.linear_conv_kernel_dim));
      QWEN38_CUDA_CHECK(cudaMemset(d_conv_states[li].ptr, 0, d_conv_states[li].count * sizeof(float)));
      d_rec_states[li].allocate(static_cast<std::size_t>(nhv) * static_cast<std::size_t>(c.linear_key_head_dim) *
                                static_cast<std::size_t>(c.linear_value_head_dim));
      QWEN38_CUDA_CHECK(cudaMemset(d_rec_states[li].ptr, 0, d_rec_states[li].count * sizeof(float)));
    } else {
      dl[li].q_proj = DevProjWeights::from_host(hl.q_proj);
      dl[li].k_proj = DevProjWeights::from_host(hl.k_proj);
      dl[li].v_proj = DevProjWeights::from_host(hl.v_proj);
      dl[li].o_proj = DevProjWeights::from_host(hl.o_proj);
      dl[li].q_norm.upload(hl.q_norm.data(), hl.q_norm.size());
      dl[li].k_norm.upload(hl.k_norm.data(), hl.k_norm.size());
      d_k_caches[li].allocate(static_cast<std::size_t>(S * kv_dim));
      d_v_caches[li].allocate(static_cast<std::size_t>(S * kv_dim));
    }
    dl[li].gate_proj = DevProjWeights::from_host(hl.gate_proj);
    dl[li].up_proj = DevProjWeights::from_host(hl.up_proj);
    dl[li].down_proj = DevProjWeights::from_host(hl.down_proj);
  }

  DevBuf<std::uint16_t> d_hidden(static_cast<std::size_t>(S * H));
  QWEN38_CUDA_CHECK(cudaMemcpy(d_hidden.ptr, bundle.prompt_embeddings_bf16.data(),
                        static_cast<std::size_t>(S * H) * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
  DevBuf<std::uint16_t> d_normed(static_cast<std::size_t>(S * H));
  DevBuf<std::uint16_t> d_residual(static_cast<std::size_t>(S * H));
  DevBuf<std::uint16_t> d_qkv(static_cast<std::size_t>(S * cd));
  DevBuf<std::uint16_t> d_conv_out(static_cast<std::size_t>(S * cd));
  DevBuf<std::uint16_t> d_q_sep(static_cast<std::size_t>(S * kd));
  DevBuf<std::uint16_t> d_k_sep(static_cast<std::size_t>(S * kd));
  DevBuf<std::uint16_t> d_v_sep(static_cast<std::size_t>(S * vd));
  DevBuf<std::uint16_t> d_z(static_cast<std::size_t>(S * vd));
  DevBuf<std::uint16_t> d_a(static_cast<std::size_t>(S * nhv));
  DevBuf<std::uint16_t> d_b(static_cast<std::size_t>(S * nhv));
  DevBuf<std::uint16_t> d_core(static_cast<std::size_t>(S * vd));
  const std::size_t gdn_ws = qwen38_cuda_gdn_chunk_scratch_floats(S, std::max(1, std::min(64, chunk_size)),
                                                                  c.linear_num_key_heads, nhv, c.linear_key_head_dim,
                                                                  c.linear_value_head_dim);
  DevBuf<float> d_gdn_scratch(std::max<std::size_t>(gdn_ws, static_cast<std::size_t>(2 * kd)));

  DevBuf<std::uint16_t> d_q_gate(static_cast<std::size_t>(qg_dim));
  DevBuf<std::uint16_t> d_k_raw(static_cast<std::size_t>(kv_dim));
  DevBuf<std::uint16_t> d_v_raw(static_cast<std::size_t>(kv_dim));
  DevBuf<std::uint16_t> d_q_tmp(static_cast<std::size_t>(attn_dim));
  DevBuf<std::uint16_t> d_gate_tmp(static_cast<std::size_t>(attn_dim));
  DevBuf<std::uint16_t> d_attn_out(static_cast<std::size_t>(attn_dim));

  DevBuf<std::uint16_t> d_mlp_gate(static_cast<std::size_t>(S * I));
  DevBuf<std::uint16_t> d_mlp_up(static_cast<std::size_t>(S * I));

  std::size_t vram_free_after = 0;
  QWEN38_CUDA_CHECK(cudaMemGetInfo(&vram_free_after, &vram_total));

  struct ScopedTimingEvent {
    cudaEvent_t ev = nullptr;
    ScopedTimingEvent() { QWEN38_CUDA_CHECK(cudaEventCreate(&ev)); }
    ~ScopedTimingEvent() {
      if (ev) (void)cudaEventDestroy(ev);
    }
  };
  ScopedTimingEvent ev_start, ev_stop;
  QWEN38_CUDA_CHECK(cudaEventRecord(ev_start.ev, ctx.stream));

  for (std::size_t li = 0; li < dl.size(); ++li) {
    auto& l = dl[li];
    qwen38_cuda_rmsnorm_zero_centered_bf16(
        reinterpret_cast<const __nv_bfloat16*>(d_hidden.ptr),
        reinterpret_cast<const __nv_bfloat16*>(l.input_layernorm.ptr), c.rms_norm_eps, S, H,
        reinterpret_cast<__nv_bfloat16*>(d_normed.ptr), ctx.stream);

    if (l.kind == Qwen38LayerKind::LinearAttention) {
      l.in_proj_qkv.forward_bf16(reinterpret_cast<const __nv_bfloat16*>(d_normed.ptr), S,
                                 reinterpret_cast<__nv_bfloat16*>(d_qkv.ptr), use_calibrated_fp8_input_scale,
                                 ctx.stream);
      l.in_proj_z.forward_bf16(reinterpret_cast<const __nv_bfloat16*>(d_normed.ptr), S,
                               reinterpret_cast<__nv_bfloat16*>(d_z.ptr), use_calibrated_fp8_input_scale, ctx.stream);
      l.in_proj_a.forward_bf16(reinterpret_cast<const __nv_bfloat16*>(d_normed.ptr), S,
                               reinterpret_cast<__nv_bfloat16*>(d_a.ptr), false, ctx.stream);
      l.in_proj_b.forward_bf16(reinterpret_cast<const __nv_bfloat16*>(d_normed.ptr), S,
                               reinterpret_cast<__nv_bfloat16*>(d_b.ptr), false, ctx.stream);

      if (use_chunk_prefill) {
        qwen38_cuda_causal_conv1d_silu_prefill_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_qkv.ptr), l.conv1d_weight.ptr, S, cd, c.linear_conv_kernel_dim,
            d_conv_states[li].ptr, reinterpret_cast<__nv_bfloat16*>(d_conv_out.ptr), ctx.stream);
        split_qkv_sep_bf16_kernel<<<dim3((cd + 255) / 256, S), 256, 0, ctx.stream>>>(
            d_conv_out.ptr, d_q_sep.ptr, d_k_sep.ptr, d_v_sep.ptr, S, kd, vd);
        QWEN38_CUDA_CHECK(cudaGetLastError());
        qwen38_cuda_gdn_chunk_prefill_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_q_sep.ptr), reinterpret_cast<const __nv_bfloat16*>(d_k_sep.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_v_sep.ptr), reinterpret_cast<const __nv_bfloat16*>(d_z.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_a.ptr), reinterpret_cast<const __nv_bfloat16*>(d_b.ptr),
            l.A_log.ptr, l.dt_bias.ptr, l.linear_norm_weight.ptr, c.rms_norm_eps, S, chunk_size,
            c.linear_num_key_heads, nhv, c.linear_key_head_dim, c.linear_value_head_dim, d_rec_states[li].ptr,
            d_gdn_scratch.ptr, reinterpret_cast<__nv_bfloat16*>(d_core.ptr), ctx.stream);
      } else {
        for (int t = 0; t < S; ++t) {
          qwen38_cuda_causal_conv1d_silu_step_bf16(
              reinterpret_cast<const __nv_bfloat16*>(d_qkv.ptr + static_cast<std::size_t>(t * cd)),
              l.conv1d_weight.ptr, cd, c.linear_conv_kernel_dim, d_conv_states[li].ptr,
              reinterpret_cast<__nv_bfloat16*>(d_conv_out.ptr), ctx.stream);
          qwen38_cuda_gdn_recurrent_step_bf16(
              reinterpret_cast<const __nv_bfloat16*>(d_conv_out.ptr),
              reinterpret_cast<const __nv_bfloat16*>(d_conv_out.ptr + kd),
              reinterpret_cast<const __nv_bfloat16*>(d_conv_out.ptr + 2 * kd),
              reinterpret_cast<const __nv_bfloat16*>(d_z.ptr + static_cast<std::size_t>(t * vd)),
              reinterpret_cast<const __nv_bfloat16*>(d_a.ptr + static_cast<std::size_t>(t * nhv)),
              reinterpret_cast<const __nv_bfloat16*>(d_b.ptr + static_cast<std::size_t>(t * nhv)), l.A_log.ptr,
              l.dt_bias.ptr, l.linear_norm_weight.ptr, c.rms_norm_eps, c.linear_num_key_heads, nhv,
              c.linear_key_head_dim, c.linear_value_head_dim, d_rec_states[li].ptr, d_gdn_scratch.ptr,
              reinterpret_cast<__nv_bfloat16*>(d_core.ptr + static_cast<std::size_t>(t * vd)), ctx.stream);
        }
      }

      l.out_proj.forward_bf16(reinterpret_cast<const __nv_bfloat16*>(d_core.ptr), S,
                              reinterpret_cast<__nv_bfloat16*>(d_residual.ptr), use_calibrated_fp8_input_scale,
                              ctx.stream);
    } else {
      for (int t = 0; t < S; ++t) {
        const auto* x_t = reinterpret_cast<const __nv_bfloat16*>(d_normed.ptr + static_cast<std::size_t>(t * H));
        l.q_proj.forward_bf16(x_t, 1, reinterpret_cast<__nv_bfloat16*>(d_q_gate.ptr), use_calibrated_fp8_input_scale,
                              ctx.stream);
        l.k_proj.forward_bf16(x_t, 1, reinterpret_cast<__nv_bfloat16*>(d_k_raw.ptr), use_calibrated_fp8_input_scale,
                              ctx.stream);
        l.v_proj.forward_bf16(x_t, 1, reinterpret_cast<__nv_bfloat16*>(d_v_raw.ptr), use_calibrated_fp8_input_scale,
                              ctx.stream);
        qwen38_cuda_full_attn_gated_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_q_gate.ptr), reinterpret_cast<const __nv_bfloat16*>(d_k_raw.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_v_raw.ptr),
            reinterpret_cast<const __nv_bfloat16*>(l.q_norm.ptr),
            reinterpret_cast<const __nv_bfloat16*>(l.k_norm.ptr), c.rms_norm_eps, c.rope_theta, 1, t,
            c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
            reinterpret_cast<__nv_bfloat16*>(d_k_caches[li].ptr), reinterpret_cast<__nv_bfloat16*>(d_v_caches[li].ptr),
            S, reinterpret_cast<__nv_bfloat16*>(d_q_tmp.ptr), reinterpret_cast<__nv_bfloat16*>(d_gate_tmp.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_attn_out.ptr), ctx.stream);
        l.o_proj.forward_bf16(reinterpret_cast<const __nv_bfloat16*>(d_attn_out.ptr), 1,
                              reinterpret_cast<__nv_bfloat16*>(d_residual.ptr + static_cast<std::size_t>(t * H)),
                              use_calibrated_fp8_input_scale, ctx.stream);
      }
    }

    qwen38_cuda_add_residual_bf16(reinterpret_cast<__nv_bfloat16*>(d_hidden.ptr),
                                  reinterpret_cast<const __nv_bfloat16*>(d_residual.ptr),
                                  static_cast<std::size_t>(S * H), ctx.stream);

    qwen38_cuda_rmsnorm_zero_centered_bf16(
        reinterpret_cast<const __nv_bfloat16*>(d_hidden.ptr),
        reinterpret_cast<const __nv_bfloat16*>(l.post_attention_layernorm.ptr), c.rms_norm_eps, S, H,
        reinterpret_cast<__nv_bfloat16*>(d_normed.ptr), ctx.stream);

    l.gate_proj.forward_bf16(reinterpret_cast<const __nv_bfloat16*>(d_normed.ptr), S,
                             reinterpret_cast<__nv_bfloat16*>(d_mlp_gate.ptr), use_calibrated_fp8_input_scale,
                             ctx.stream);
    l.up_proj.forward_bf16(reinterpret_cast<const __nv_bfloat16*>(d_normed.ptr), S,
                           reinterpret_cast<__nv_bfloat16*>(d_mlp_up.ptr), use_calibrated_fp8_input_scale, ctx.stream);
    qwen38_cuda_swiglu_mul_bf16(reinterpret_cast<const __nv_bfloat16*>(d_mlp_gate.ptr),
                                reinterpret_cast<const __nv_bfloat16*>(d_mlp_up.ptr),
                                reinterpret_cast<__nv_bfloat16*>(d_mlp_gate.ptr), static_cast<std::size_t>(S * I),
                                ctx.stream);
    l.down_proj.forward_bf16(reinterpret_cast<const __nv_bfloat16*>(d_mlp_gate.ptr), S,
                             reinterpret_cast<__nv_bfloat16*>(d_residual.ptr), use_calibrated_fp8_input_scale,
                             ctx.stream);
    qwen38_cuda_add_residual_bf16(reinterpret_cast<__nv_bfloat16*>(d_hidden.ptr),
                                  reinterpret_cast<const __nv_bfloat16*>(d_residual.ptr),
                                  static_cast<std::size_t>(S * H), ctx.stream);
  }

  QWEN38_CUDA_CHECK(cudaEventRecord(ev_stop.ev, ctx.stream));
  QWEN38_CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

  float elapsed_ms = 0.0f;
  QWEN38_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start.ev, ev_stop.ev));

  Qwen38BlockRunOutput out;
  out.elapsed_ms = static_cast<double>(elapsed_ms);
  out.peak_vram_bytes = vram_free_before > vram_free_after ? (vram_free_before - vram_free_after) : 0ull;

  std::vector<std::uint16_t> h_hidden_bf16(static_cast<std::size_t>(S * H));
  QWEN38_CUDA_CHECK(cudaMemcpy(h_hidden_bf16.data(), d_hidden.ptr,
                        static_cast<std::size_t>(S * H) * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
  out.hidden_seq.resize(h_hidden_bf16.size());
  for (std::size_t i = 0; i < h_hidden_bf16.size(); ++i) out.hidden_seq[i] = bf16_to_f32(h_hidden_bf16[i]);

  out.conv_states.resize(bundle.layers.size());
  out.recurrent_states.resize(bundle.layers.size());
  out.k_caches.resize(bundle.layers.size());
  out.v_caches.resize(bundle.layers.size());
  for (std::size_t li = 0; li < bundle.layers.size(); ++li) {
    if (bundle.layers[li].kind == Qwen38LayerKind::LinearAttention) {
      out.conv_states[li].resize(d_conv_states[li].count);
      QWEN38_CUDA_CHECK(cudaMemcpy(out.conv_states[li].data(), d_conv_states[li].ptr,
                            d_conv_states[li].count * sizeof(float), cudaMemcpyDeviceToHost));
      out.recurrent_states[li].resize(d_rec_states[li].count);
      QWEN38_CUDA_CHECK(cudaMemcpy(out.recurrent_states[li].data(), d_rec_states[li].ptr,
                            d_rec_states[li].count * sizeof(float), cudaMemcpyDeviceToHost));
    } else {
      std::vector<std::uint16_t> kb(d_k_caches[li].count), vb(d_v_caches[li].count);
      QWEN38_CUDA_CHECK(cudaMemcpy(kb.data(), d_k_caches[li].ptr, kb.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
      QWEN38_CUDA_CHECK(cudaMemcpy(vb.data(), d_v_caches[li].ptr, vb.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
      out.k_caches[li].resize(kb.size());
      out.v_caches[li].resize(vb.size());
      for (std::size_t i = 0; i < kb.size(); ++i) {
        out.k_caches[li][i] = bf16_to_f32(kb[i]);
        out.v_caches[li][i] = bf16_to_f32(vb[i]);
      }
    }
  }
  return out;
}

}  // namespace ingine::backends::qwen38
