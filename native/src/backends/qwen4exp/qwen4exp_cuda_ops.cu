// Qwen4-MoE / Qwen4Exp CUDA backend operators.
// Selected optimizations adapted from qwengine (github.com/satellitedown/qwengine@40c0f48, Apache-2.0;
// @monsterlag, @saddestmartian, @SSHdotCodes, @patp; m16n8k16 MMA / ldmatrix helpers derived from qwengine
// src/kernels/common/mma.cuh, modified for qwengine from cinference:src/ops/common/mma.cuh @ 383e5db, see NOTICE)
// and modified by Atlas3DSS:
//   * L2-striped BF16 Tensor Core (m16n8k16) WY GDN prefill (sm_80+);
//   * Fused 12+10+10-bit __match_any_sync QSA radix block selector with O(1)-barrier warp emission (sm_70+);
//   * Single-warp top-8-before-softmax MoE router (E <= 256, top_k == 8).
#include "backends/qwen4exp/qwen4exp_cuda_ops.h"
#include "core/device.h"

#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ingine::backends::qwen4exp {
namespace {

__device__ __forceinline__ float dev_sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
  const float z = expf(x);
  return z / (1.0f + z);
}

__device__ __forceinline__ float dev_silu(float x) { return x * dev_sigmoid(x); }

__device__ __forceinline__ float dev_softplus(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return expf(x);
  return log1pf(expf(x));
}

__device__ __forceinline__ float dev_fp16_to_f32(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t mant = h & 0x03ffu;
  if (exp == 0) {
    if (mant == 0) return __uint_as_float(sign);
    const float v = ldexpf(static_cast<float>(mant), -24);
    return (h & 0x8000u) ? -v : v;
  }
  if (exp == 31) return __uint_as_float(sign | 0x7f800000u | (mant << 13));
  return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

__device__ __forceinline__ float dev_bf16_to_f32(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

__device__ __forceinline__ std::uint16_t dev_f32_to_bf16_u16(float x) {
  std::uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

// Exact 256-entry IEEE-754 FP32 bit-pattern lookup table for FP8 E4M3FN (1 KB in constant cache).
// Matches scalar decode bit-for-bit including -0.0f (0x80) and quiet NaN (0x7F / 0xFF -> 0x7FC00000).
#define QWEN4EXP_FP8_NORM(s, e, m) ((((s) ? 0x80000000u : 0u) | ((120u + (e)) << 23) | ((m) << 20)))
#define QWEN4EXP_FP8_ROW(s, e)                                                                        \
  QWEN4EXP_FP8_NORM(s, e, 0u), QWEN4EXP_FP8_NORM(s, e, 1u), QWEN4EXP_FP8_NORM(s, e, 2u),              \
      QWEN4EXP_FP8_NORM(s, e, 3u), QWEN4EXP_FP8_NORM(s, e, 4u), QWEN4EXP_FP8_NORM(s, e, 5u),          \
      QWEN4EXP_FP8_NORM(s, e, 6u), QWEN4EXP_FP8_NORM(s, e, 7u)

__constant__ std::uint32_t kFp8E4M3Bits[256] = {
    // sign = 0, exp = 0 (subnormals: mant * 2^-9)
    0x00000000u, 0x3b000000u, 0x3b800000u, 0x3bc00000u, 0x3c000000u, 0x3c200000u, 0x3c400000u, 0x3c600000u,
    QWEN4EXP_FP8_ROW(0, 1u),  QWEN4EXP_FP8_ROW(0, 2u),  QWEN4EXP_FP8_ROW(0, 3u),  QWEN4EXP_FP8_ROW(0, 4u),
    QWEN4EXP_FP8_ROW(0, 5u),  QWEN4EXP_FP8_ROW(0, 6u),  QWEN4EXP_FP8_ROW(0, 7u),  QWEN4EXP_FP8_ROW(0, 8u),
    QWEN4EXP_FP8_ROW(0, 9u),  QWEN4EXP_FP8_ROW(0, 10u), QWEN4EXP_FP8_ROW(0, 11u), QWEN4EXP_FP8_ROW(0, 12u),
    QWEN4EXP_FP8_ROW(0, 13u), QWEN4EXP_FP8_ROW(0, 14u),
    QWEN4EXP_FP8_NORM(0, 15u, 0u), QWEN4EXP_FP8_NORM(0, 15u, 1u), QWEN4EXP_FP8_NORM(0, 15u, 2u),
    QWEN4EXP_FP8_NORM(0, 15u, 3u), QWEN4EXP_FP8_NORM(0, 15u, 4u), QWEN4EXP_FP8_NORM(0, 15u, 5u),
    QWEN4EXP_FP8_NORM(0, 15u, 6u), 0x7fc00000u,
    // sign = 1, exp = 0 (negative subnormals)
    0x80000000u, 0xbb000000u, 0xbb800000u, 0xbbc00000u, 0xbc000000u, 0xbc200000u, 0xbc400000u, 0xbc600000u,
    QWEN4EXP_FP8_ROW(1, 1u),  QWEN4EXP_FP8_ROW(1, 2u),  QWEN4EXP_FP8_ROW(1, 3u),  QWEN4EXP_FP8_ROW(1, 4u),
    QWEN4EXP_FP8_ROW(1, 5u),  QWEN4EXP_FP8_ROW(1, 6u),  QWEN4EXP_FP8_ROW(1, 7u),  QWEN4EXP_FP8_ROW(1, 8u),
    QWEN4EXP_FP8_ROW(1, 9u),  QWEN4EXP_FP8_ROW(1, 10u), QWEN4EXP_FP8_ROW(1, 11u), QWEN4EXP_FP8_ROW(1, 12u),
    QWEN4EXP_FP8_ROW(1, 13u), QWEN4EXP_FP8_ROW(1, 14u),
    QWEN4EXP_FP8_NORM(1, 15u, 0u), QWEN4EXP_FP8_NORM(1, 15u, 1u), QWEN4EXP_FP8_NORM(1, 15u, 2u),
    QWEN4EXP_FP8_NORM(1, 15u, 3u), QWEN4EXP_FP8_NORM(1, 15u, 4u), QWEN4EXP_FP8_NORM(1, 15u, 5u),
    QWEN4EXP_FP8_NORM(1, 15u, 6u), 0x7fc00000u,
};
#undef QWEN4EXP_FP8_ROW
#undef QWEN4EXP_FP8_NORM

__device__ __forceinline__ float dev_decode_e4m3fn(std::uint8_t bits) {
  return __uint_as_float(kFp8E4M3Bits[bits]);
}

__device__ __forceinline__ std::uint16_t dev_le16(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ std::uint32_t dev_le32(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ void dev_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    d = (q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n_warps = blockDim.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    total = (lane < n_warps) ? smem[lane] : 0.0f;
    total = warp_sum(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
__device__ __forceinline__ int warp_sum_i32(int v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ int block_sum_i32_256(int v) {
  __shared__ int smem[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n_warps = blockDim.x >> 5;
  v = warp_sum_i32(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int tot = (lane < n_warps) ? smem[lane] : 0;
    tot = warp_sum_i32(tot);
    if (lane == 0) smem[0] = tot;
  }
  __syncthreads();
  const int res = smem[0];
  __syncthreads();
  return res;
}
#endif

__device__ __forceinline__ int warp_inclusive_scan(int v) {
  const int lane = threadIdx.x & 31;
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += n;
  }
  return v;
}

// Requires blockDim.x == 256 (8 warps).
__device__ __forceinline__ int block_inclusive_scan_256(int v, int* total_out) {
  __shared__ int warp_totals[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int w_scan = warp_inclusive_scan(v);
  if (lane == 31) warp_totals[warp] = w_scan;
  __syncthreads();
  if (warp == 0) {
    int wt = (lane < 8) ? warp_totals[lane] : 0;
    wt = warp_inclusive_scan(wt);
    if (lane < 8) warp_totals[lane] = wt;
  }
  __syncthreads();
  const int prefix = (warp > 0) ? warp_totals[warp - 1] : 0;
  if (total_out) *total_out = warp_totals[7];
  const int res = prefix + w_scan;
  __syncthreads();
  return res;
}

// Monotonic order-preserving IEEE-754 float -> uint32 key (NaN -> 0; -0.0f canonicalized to +0.0f).
__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float x) {
  if (isnan(x)) return 0u;
  if (x == 0.0f) x = 0.0f;
  const std::uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(std::uint32_t k) {
  const std::uint32_t u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
  return __uint_as_float(u);
}

template <typename CacheT>
__device__ __forceinline__ float load_cache_f32(CacheT v) {
  if constexpr (std::is_same_v<CacheT, __nv_bfloat16>) {
    return __bfloat162float(v);
  } else {
    return v;
  }
}

template <typename CacheT>
__device__ __forceinline__ CacheT store_cache_f32(float v) {
  if constexpr (std::is_same_v<CacheT, __nv_bfloat16>) {
    return __float2bfloat16(v);
  } else {
    return v;
  }
}

__constant__ float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
__constant__ float kAtlas2[4] = {-1.5f, -0.453125f, 0.453125f, 1.5f};
__constant__ float kAtlas3[8] = {-2.0f, -1.25f, -0.703125f, -0.2265625f, 0.2265625f, 0.703125f, 1.25f, 2.0f};

// ============================================================================
// Direct GGML quantized row-major linear kernels (4 warps / block, 1 warp / row)
// ============================================================================

__global__ void ggml_f32_linear_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                       int m, int out_f, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  const float* wp = w + static_cast<std::size_t>(n) * in_f;
  float acc = 0.0f;
  for (int k = lane; k < in_f; k += 32) acc += wp[k] * xp[k];
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(row) * out_f + n] = acc;
}

__global__ void ggml_f16_bf16_linear_kernel(const std::uint16_t* __restrict__ w, const float* __restrict__ x,
                                            float* __restrict__ y, int m, int out_f, int in_f, bool is_bf16) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  const std::uint16_t* wp = w + static_cast<std::size_t>(n) * in_f;
  float acc = 0.0f;
  for (int k = lane; k < in_f; k += 32) {
    const float wv = is_bf16 ? dev_bf16_to_f32(wp[k]) : dev_fp16_to_f32(wp[k]);
    acc += wv * xp[k];
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(row) * out_f + n] = acc;
}

__global__ void ggml_q8_0_linear_kernel(const std::uint8_t* __restrict__ w, const float* __restrict__ x,
                                        float* __restrict__ y, int m, int out_f, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;
  const int nb = in_f >> 5;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  const std::uint8_t* wp = w + static_cast<std::size_t>(n) * static_cast<std::size_t>(nb) * 34ull;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const std::uint8_t* blk = wp + static_cast<std::size_t>(b) * 34ull;
    const float d = dev_fp16_to_f32(dev_le16(blk));
    const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
    const float* xb = xp + (b << 5);
    float bsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) bsum += static_cast<float>(qs[j]) * xb[j];
    acc += d * bsum;
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(row) * out_f + n] = acc;
}

__global__ void ggml_q4_0_linear_kernel(const std::uint8_t* __restrict__ w, const float* __restrict__ x,
                                        float* __restrict__ y, int m, int out_f, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;
  const int nb = in_f >> 5;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  const std::uint8_t* wp = w + static_cast<std::size_t>(n) * static_cast<std::size_t>(nb) * 18ull;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const std::uint8_t* blk = wp + static_cast<std::size_t>(b) * 18ull;
    const float d = dev_fp16_to_f32(dev_le16(blk));
    const std::uint8_t* qs = blk + 2;
    const float* xb = xp + (b << 5);
    float bsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      bsum += static_cast<float>(static_cast<int>(qs[j] & 0x0fu) - 8) * xb[j];
      bsum += static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * xb[j + 16];
    }
    acc += d * bsum;
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(row) * out_f + n] = acc;
}

__global__ void ggml_q5_1_linear_kernel(const std::uint8_t* __restrict__ w, const float* __restrict__ x,
                                        float* __restrict__ y, int m, int out_f, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;
  const int nb = in_f >> 5;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  const std::uint8_t* wp = w + static_cast<std::size_t>(n) * static_cast<std::size_t>(nb) * 24ull;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const std::uint8_t* blk = wp + static_cast<std::size_t>(b) * 24ull;
    const float d = dev_fp16_to_f32(dev_le16(blk));
    const float mv = dev_fp16_to_f32(dev_le16(blk + 2));
    const std::uint32_t qh = dev_le32(blk + 4);
    const std::uint8_t* qs = blk + 8;
    const float* xb = xp + (b << 5);
    float bsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int xh0 = static_cast<int>((qh >> j) & 1u) << 4;
      const int xh1 = static_cast<int>((qh >> (j + 16)) & 1u) << 4;
      bsum += (static_cast<float>((qs[j] & 0x0fu) | xh0) * d + mv) * xb[j];
      bsum += (static_cast<float>((qs[j] >> 4) | xh1) * d + mv) * xb[j + 16];
    }
    acc += bsum;
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(row) * out_f + n] = acc;
}

__global__ void ggml_q4_k_linear_kernel(const std::uint8_t* __restrict__ w, const float* __restrict__ x,
                                        float* __restrict__ y, int m, int out_f, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;
  const int nb = in_f >> 8;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  const std::uint8_t* wp = w + static_cast<std::size_t>(n) * static_cast<std::size_t>(nb) * 144ull;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const std::uint8_t* blk = wp + static_cast<std::size_t>(b) * 144ull;
    const float d = dev_fp16_to_f32(dev_le16(blk));
    const float min_v = dev_fp16_to_f32(dev_le16(blk + 2));
    const std::uint8_t* scales = blk + 4;
    const std::uint8_t* q = blk + 16;
    const float* xb = xp + (b << 8);
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
      std::uint8_t sc = 0, mv = 0;
      dev_scale_min_k4(is + 0, scales, sc, mv);
      const float d1 = d * static_cast<float>(sc);
      const float m1 = min_v * static_cast<float>(mv);
      dev_scale_min_k4(is + 1, scales, sc, mv);
      const float d2 = d * static_cast<float>(sc);
      const float m2 = min_v * static_cast<float>(mv);
      float s1 = 0.0f, sx1 = 0.0f, s2 = 0.0f, sx2 = 0.0f;
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const float x1 = xb[j + l];
        const float x2 = xb[j + 32 + l];
        s1 += static_cast<float>(q[l] & 0x0fu) * x1;
        sx1 += x1;
        s2 += static_cast<float>(q[l] >> 4) * x2;
        sx2 += x2;
      }
      acc += (d1 * s1 - m1 * sx1) + (d2 * s2 - m2 * sx2);
      q += 32;
      is += 2;
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(row) * out_f + n] = acc;
}

__global__ void ggml_q5_k_linear_kernel(const std::uint8_t* __restrict__ w, const float* __restrict__ x,
                                        float* __restrict__ y, int m, int out_f, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;
  const int nb = in_f >> 8;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  const std::uint8_t* wp = w + static_cast<std::size_t>(n) * static_cast<std::size_t>(nb) * 176ull;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const std::uint8_t* blk = wp + static_cast<std::size_t>(b) * 176ull;
    const float d = dev_fp16_to_f32(dev_le16(blk));
    const float min_v = dev_fp16_to_f32(dev_le16(blk + 2));
    const std::uint8_t* scales = blk + 4;
    const std::uint8_t* qh = blk + 16;
    const std::uint8_t* ql = blk + 48;
    const float* xb = xp + (b << 8);
    int is = 0;
    std::uint8_t u1 = 1u, u2 = 2u;
    for (int j = 0; j < 256; j += 64) {
      std::uint8_t sc = 0, mv = 0;
      dev_scale_min_k4(is + 0, scales, sc, mv);
      const float d1 = d * static_cast<float>(sc);
      const float m1 = min_v * static_cast<float>(mv);
      dev_scale_min_k4(is + 1, scales, sc, mv);
      const float d2 = d * static_cast<float>(sc);
      const float m2 = min_v * static_cast<float>(mv);
      float s1 = 0.0f, sx1 = 0.0f, s2 = 0.0f, sx2 = 0.0f;
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const float x1 = xb[j + l];
        const float x2 = xb[j + 32 + l];
        s1 += static_cast<float>((ql[l] & 0x0fu) + ((qh[l] & u1) ? 16 : 0)) * x1;
        sx1 += x1;
        s2 += static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) * x2;
        sx2 += x2;
      }
      acc += (d1 * s1 - m1 * sx1) + (d2 * s2 - m2 * sx2);
      ql += 32;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(row) * out_f + n] = acc;
}

__global__ void ggml_q6_k_linear_kernel(const std::uint8_t* __restrict__ w, const float* __restrict__ x,
                                        float* __restrict__ y, int m, int out_f, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;
  const int nb = in_f >> 8;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  const std::uint8_t* wp = w + static_cast<std::size_t>(n) * static_cast<std::size_t>(nb) * 210ull;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const std::uint8_t* blk = wp + static_cast<std::size_t>(b) * 210ull;
    const std::uint8_t* ql = blk;
    const std::uint8_t* qh = blk + 128;
    const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
    const float d = dev_fp16_to_f32(dev_le16(blk + 208));
    const float* xb = xp + (b << 8);
    float bsum = 0.0f;
    for (int n128 = 0; n128 < 256; n128 += 128) {
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const int is = l >> 4;
        const int q1 = static_cast<int>((ql[l + 0] & 0x0fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
        bsum += static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * xb[l + 0];
        bsum += static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * xb[l + 32];
        bsum += static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * xb[l + 64];
        bsum += static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * xb[l + 96];
      }
      xb += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
    acc += d * bsum;
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(row) * out_f + n] = acc;
}

// ============================================================================
// Native Elastic Quant linear & fused Top-K MoE kernels (NVFP4, ATLAS3, ATLAS2)
// ============================================================================

template <int FMT>
__device__ __forceinline__ float elastic_row_partial_dot(const std::uint8_t* __restrict__ codes,
                                                         const std::uint8_t* __restrict__ scales_e4m3, float factor,
                                                         const float* __restrict__ xp, int n, int in_f, int lane) {
  const int nb = in_f >> 4;
  const std::uint8_t* sp = scales_e4m3 + static_cast<std::size_t>(n) * nb;
  float acc = 0.0f;
  if constexpr (FMT == 0) {  // NVFP4 (8 bytes / 16 elems)
    const std::uint8_t* cp = codes + static_cast<std::size_t>(n) * (in_f >> 1);
    for (int b = lane; b < nb; b += 32) {
      const float sc = dev_decode_e4m3fn(sp[b]) * factor;
      const std::uint8_t* cb = cp + (b << 3);
      const float* xb = xp + (b << 4);
      float bsum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint8_t pb = cb[i];
        bsum += kE2M1[pb & 0x0fu] * xb[2 * i] + kE2M1[pb >> 4] * xb[2 * i + 1];
      }
      acc += bsum * sc;
    }
  } else if constexpr (FMT == 1) {  // ATLAS3 (12 bytes / 32 elems: lo0(4B), lo1(4B), hi01(4B))
    const std::uint8_t* cp = codes + static_cast<std::size_t>(n) * ((static_cast<std::size_t>(in_f) * 3ull) >> 3);
    for (int b = lane; b < nb; b += 32) {
      const float sc = dev_decode_e4m3fn(sp[b]) * factor;
      const int pair = b >> 1;
      const int half = b & 1;
      const std::uint8_t* blk = cp + static_cast<std::size_t>(pair) * 12ull;
      const std::uint32_t lo = dev_le32(blk + half * 4);
      const std::uint16_t hi = dev_le16(blk + 8 + half * 2);
      const float* xb = xp + (b << 4);
      float bsum = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint32_t code = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
        bsum += kAtlas3[code] * xb[i];
      }
      acc += bsum * sc;
    }
  } else {  // ATLAS2 (4 bytes / 16 elems)
    const std::uint8_t* cp = codes + static_cast<std::size_t>(n) * (in_f >> 2);
    for (int b = lane; b < nb; b += 32) {
      const float sc = dev_decode_e4m3fn(sp[b]) * factor;
      const std::uint32_t w = dev_le32(cp + (b << 2));
      const float* xb = xp + (b << 4);
      float bsum = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        bsum += kAtlas2[(w >> (2 * i)) & 3u] * xb[i];
      }
      acc += bsum * sc;
    }
  }
  return acc;
}

template <int FMT>
__global__ void elastic_linear_kernel(const std::uint8_t* __restrict__ codes,
                                      const std::uint8_t* __restrict__ scales_e4m3, const float* __restrict__ factor_ptr,
                                      float factor_scalar, const float* __restrict__ x, float* __restrict__ y, int m,
                                      int out_f, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;

  const float factor = factor_ptr ? *factor_ptr : factor_scalar;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  const float acc = warp_sum(elastic_row_partial_dot<FMT>(codes, scales_e4m3, factor, xp, n, in_f, lane));
  if (lane == 0) y[static_cast<std::size_t>(row) * out_f + n] = acc;
}

template <int GFMT, int UFMT>
__global__ void elastic_moe_gate_up_swiglu_topk_kernel(
    const std::uint8_t* __restrict__ gate_codes, const std::uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_scale2, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    const std::uint8_t* __restrict__ up_codes, const std::uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_scale2, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* __restrict__ expert_ids, const float* __restrict__ x, float* __restrict__ act_out, int m,
    int top_k, int expert_count, int ff_e, int hidden) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.z;
  const int k = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (t >= m || k >= top_k || n >= ff_e) return;

  const std::size_t tk = static_cast<std::size_t>(t) * top_k + k;
  const int e = expert_ids[tk];
  if (e < 0 || e >= expert_count) {
    if (lane == 0) act_out[tk * ff_e + n] = 0.0f;
    return;
  }

  const float* xt = x + static_cast<std::size_t>(t) * hidden;
  const std::uint8_t* gc = gate_codes + static_cast<std::size_t>(e) * gate_code_stride;
  const std::uint8_t* gs = gate_scales + static_cast<std::size_t>(e) * gate_scale_stride;
  const float gf = gate_scale2[e];
  const std::uint8_t* uc = up_codes + static_cast<std::size_t>(e) * up_code_stride;
  const std::uint8_t* us = up_scales + static_cast<std::size_t>(e) * up_scale_stride;
  const float uf = up_scale2[e];

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  if constexpr (GFMT == UFMT) {
    // Matched gate/up format (100% of real Elastic packs): share `x` loads in registers.
    const int nb = hidden >> 4;
    const std::uint8_t* gsp = gs + static_cast<std::size_t>(n) * nb;
    const std::uint8_t* usp = us + static_cast<std::size_t>(n) * nb;
    if constexpr (GFMT == 0) {
      const std::uint8_t* gcp = gc + static_cast<std::size_t>(n) * (hidden >> 1);
      const std::uint8_t* ucp = uc + static_cast<std::size_t>(n) * (hidden >> 1);
      for (int b = lane; b < nb; b += 32) {
        const float gsc = dev_decode_e4m3fn(gsp[b]) * gf;
        const float usc = dev_decode_e4m3fn(usp[b]) * uf;
        const std::uint8_t* gcb = gcp + (b << 3);
        const std::uint8_t* ucb = ucp + (b << 3);
        const float* xb = xt + (b << 4);
        float bg = 0.0f, bu = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float x0 = xb[2 * i];
          const float x1 = xb[2 * i + 1];
          const std::uint8_t gp = gcb[i];
          const std::uint8_t up = ucb[i];
          bg += kE2M1[gp & 0x0fu] * x0 + kE2M1[gp >> 4] * x1;
          bu += kE2M1[up & 0x0fu] * x0 + kE2M1[up >> 4] * x1;
        }
        acc_g += bg * gsc;
        acc_u += bu * usc;
      }
    } else if constexpr (GFMT == 1) {
      const std::size_t row_b = (static_cast<std::size_t>(hidden) * 3ull) >> 3;
      const std::uint8_t* gcp = gc + static_cast<std::size_t>(n) * row_b;
      const std::uint8_t* ucp = uc + static_cast<std::size_t>(n) * row_b;
      for (int b = lane; b < nb; b += 32) {
        const float gsc = dev_decode_e4m3fn(gsp[b]) * gf;
        const float usc = dev_decode_e4m3fn(usp[b]) * uf;
        const int pair = b >> 1;
        const int half = b & 1;
        const std::uint8_t* gblk = gcp + static_cast<std::size_t>(pair) * 12ull;
        const std::uint8_t* ublk = ucp + static_cast<std::size_t>(pair) * 12ull;
        const std::uint32_t glo = dev_le32(gblk + half * 4);
        const std::uint16_t ghi = dev_le16(gblk + 8 + half * 2);
        const std::uint32_t ulo = dev_le32(ublk + half * 4);
        const std::uint16_t uhi = dev_le16(ublk + 8 + half * 2);
        const float* xb = xt + (b << 4);
        float bg = 0.0f, bu = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float xi = xb[i];
          const std::uint32_t gcode = ((glo >> (2 * i)) & 3u) | (((ghi >> i) & 1u) << 2);
          const std::uint32_t ucode = ((ulo >> (2 * i)) & 3u) | (((uhi >> i) & 1u) << 2);
          bg += kAtlas3[gcode] * xi;
          bu += kAtlas3[ucode] * xi;
        }
        acc_g += bg * gsc;
        acc_u += bu * usc;
      }
    } else {
      const std::uint8_t* gcp = gc + static_cast<std::size_t>(n) * (hidden >> 2);
      const std::uint8_t* ucp = uc + static_cast<std::size_t>(n) * (hidden >> 2);
      for (int b = lane; b < nb; b += 32) {
        const float gsc = dev_decode_e4m3fn(gsp[b]) * gf;
        const float usc = dev_decode_e4m3fn(usp[b]) * uf;
        const std::uint32_t gw = dev_le32(gcp + (b << 2));
        const std::uint32_t uw = dev_le32(ucp + (b << 2));
        const float* xb = xt + (b << 4);
        float bg = 0.0f, bu = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float xi = xb[i];
          bg += kAtlas2[(gw >> (2 * i)) & 3u] * xi;
          bu += kAtlas2[(uw >> (2 * i)) & 3u] * xi;
        }
        acc_g += bg * gsc;
        acc_u += bu * usc;
      }
    }
  } else {
    acc_g = elastic_row_partial_dot<GFMT>(gc, gs, gf, xt, n, hidden, lane);
    acc_u = elastic_row_partial_dot<UFMT>(uc, us, uf, xt, n, hidden, lane);
  }

  acc_g = warp_sum(acc_g);
  acc_u = warp_sum(acc_u);
  if (lane == 0) {
    act_out[tk * ff_e + n] = dev_silu(acc_g) * acc_u;
  }
}

template <int DFMT>
__global__ void elastic_moe_down_reduce_topk_kernel(
    const std::uint8_t* __restrict__ down_codes, const std::uint8_t* __restrict__ down_scales,
    const float* __restrict__ down_scale2, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* __restrict__ expert_ids, const float* __restrict__ expert_weights,
    const float* __restrict__ act_in, float* __restrict__ out, int m, int top_k, int expert_count, int hidden,
    int ff_e) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (t >= m || n >= hidden) return;

  const std::int32_t* exp_t = expert_ids + static_cast<std::size_t>(t) * top_k;
  const float* w_t = expert_weights + static_cast<std::size_t>(t) * top_k;
  const float* act_t = act_in + static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k) * ff_e;

  float total = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int e = exp_t[k];
    if (e < 0 || e >= expert_count) continue;
    const std::uint8_t* dc = down_codes + static_cast<std::size_t>(e) * down_code_stride;
    const std::uint8_t* ds = down_scales + static_cast<std::size_t>(e) * down_scale_stride;
    const float df = down_scale2[e];
    const float* ak = act_t + static_cast<std::size_t>(k) * ff_e;
    const float dot_k = warp_sum(elastic_row_partial_dot<DFMT>(dc, ds, df, ak, n, ff_e, lane));
    if (lane == 0) total += w_t[k] * dot_k;
  }
  if (lane == 0) out[static_cast<std::size_t>(t) * hidden + n] = total;
}

__global__ void fp8_e4m3_linear_kernel(const std::uint8_t* __restrict__ w, float weight_scale,
                                       const float* __restrict__ x, float* __restrict__ y, int m, int out_f, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;
  const std::uint8_t* wp = w + static_cast<std::size_t>(n) * in_f;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  float acc = 0.0f;
  const bool vec4_ok = ((in_f & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(wp) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(xp) & 15u) == 0u);
  if (vec4_ok) {
    const int n4 = in_f >> 2;
    const auto* w4 = reinterpret_cast<const std::uint32_t*>(wp);
    const auto* x4 = reinterpret_cast<const float4*>(xp);
    for (int i = lane; i < n4; i += 32) {
      const std::uint32_t packed = w4[i];
      const float4 xv = x4[i];
      acc += dev_decode_e4m3fn(static_cast<std::uint8_t>(packed & 0xffu)) * xv.x;
      acc += dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 8) & 0xffu)) * xv.y;
      acc += dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 16) & 0xffu)) * xv.z;
      acc += dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 24) & 0xffu)) * xv.w;
    }
  } else {
    for (int i = lane; i < in_f; i += 32) {
      acc += dev_decode_e4m3fn(wp[i]) * xp[i];
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(row) * out_f + n] = acc * weight_scale;
}

__global__ void fp8_e4m3_linear_pair_kernel(const std::uint8_t* __restrict__ w_a, float scale_a, int out_a,
                                            const std::uint8_t* __restrict__ w_b, float scale_b, int out_b,
                                            const float* __restrict__ x, float* __restrict__ y_a,
                                            float* __restrict__ y_b, int m, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int g_n = blockIdx.x * 4 + warp;
  if (row >= m || g_n >= out_a + out_b) return;
  const bool is_b = (g_n >= out_a);
  const int n = is_b ? (g_n - out_a) : g_n;
  const std::uint8_t* wp = (is_b ? w_b : w_a) + static_cast<std::size_t>(n) * in_f;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  float acc = 0.0f;
  const bool vec4_ok = ((in_f & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(wp) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(xp) & 15u) == 0u);
  if (vec4_ok) {
    const int n4 = in_f >> 2;
    const auto* w4 = reinterpret_cast<const std::uint32_t*>(wp);
    const auto* x4 = reinterpret_cast<const float4*>(xp);
    for (int i = lane; i < n4; i += 32) {
      const std::uint32_t packed = w4[i];
      const float4 xv = x4[i];
      acc += dev_decode_e4m3fn(static_cast<std::uint8_t>(packed & 0xffu)) * xv.x;
      acc += dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 8) & 0xffu)) * xv.y;
      acc += dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 16) & 0xffu)) * xv.z;
      acc += dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 24) & 0xffu)) * xv.w;
    }
  } else {
    for (int i = lane; i < in_f; i += 32) {
      acc += dev_decode_e4m3fn(wp[i]) * xp[i];
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    if (is_b) y_b[static_cast<std::size_t>(row) * out_b + n] = acc * scale_b;
    else y_a[static_cast<std::size_t>(row) * out_a + n] = acc * scale_a;
  }
}

template <int FMT>
__global__ void elastic_linear_pair_kernel(const std::uint8_t* __restrict__ codes_a,
                                           const std::uint8_t* __restrict__ scales_a, float factor_a, int out_a,
                                           const std::uint8_t* __restrict__ codes_b,
                                           const std::uint8_t* __restrict__ scales_b, float factor_b, int out_b,
                                           const float* __restrict__ x, float* __restrict__ y_a,
                                           float* __restrict__ y_b, int m, int in_f) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int g_n = blockIdx.x * 4 + warp;
  if (row >= m || g_n >= out_a + out_b) return;
  const bool is_b = (g_n >= out_a);
  const int n = is_b ? (g_n - out_a) : g_n;
  const float* xp = x + static_cast<std::size_t>(row) * in_f;
  const float acc = warp_sum(elastic_row_partial_dot<FMT>(
      is_b ? codes_b : codes_a, is_b ? scales_b : scales_a, is_b ? factor_b : factor_a, xp, n, in_f, lane));
  if (lane == 0) {
    if (is_b) y_b[static_cast<std::size_t>(row) * out_b + n] = acc;
    else y_a[static_cast<std::size_t>(row) * out_a + n] = acc;
  }
}

// ============================================================================
// Native HF 128x128 Block-Quantized FP8 E4M3FN Linear & MoE kernels
// ============================================================================

__device__ __forceinline__ float fp8_block_row_partial_dot(const std::uint8_t* __restrict__ w,
                                                           const float* __restrict__ scale_inv,
                                                           const float* __restrict__ xp, int n, int in_f, int block_n,
                                                           int block_k, int lane) {
  const int scale_cols = (in_f + block_k - 1) / block_k;
  const float* s_row = scale_inv + static_cast<std::size_t>(n / block_n) * static_cast<std::size_t>(scale_cols);
  const std::uint8_t* wp = w + static_cast<std::size_t>(n) * static_cast<std::size_t>(in_f);
  const bool vec4_ok = ((in_f & 3) == 0) && ((block_k & 3) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(wp) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(xp) & 15u) == 0u);
  float acc = 0.0f;
  if (vec4_ok) {
    const auto* w4 = reinterpret_cast<const std::uint32_t*>(wp);
    const auto* x4 = reinterpret_cast<const float4*>(xp);
    for (int bk = 0; bk < scale_cols; ++bk) {
      const int c0 = bk * block_k;
      const int c1 = min(in_f, c0 + block_k);
      const int i0 = c0 >> 2;
      const int i1 = c1 >> 2;
      float bacc = 0.0f;
      for (int i = i0 + lane; i < i1; i += 32) {
        const std::uint32_t packed = w4[i];
        const float4 xv = x4[i];
        bacc += dev_decode_e4m3fn(static_cast<std::uint8_t>(packed & 0xffu)) * xv.x;
        bacc += dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 8) & 0xffu)) * xv.y;
        bacc += dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 16) & 0xffu)) * xv.z;
        bacc += dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 24) & 0xffu)) * xv.w;
      }
      acc += bacc * s_row[bk];
    }
  } else {
    for (int bk = 0; bk < scale_cols; ++bk) {
      const int c0 = bk * block_k;
      const int c1 = min(in_f, c0 + block_k);
      float bacc = 0.0f;
      for (int c = c0 + lane; c < c1; c += 32) {
        bacc += dev_decode_e4m3fn(wp[c]) * xp[c];
      }
      acc += bacc * s_row[bk];
    }
  }
  return acc;
}

__global__ void fp8_block_linear_kernel(const std::uint8_t* __restrict__ w, const float* __restrict__ scale_inv,
                                        const float* __restrict__ x, float* __restrict__ y, int m, int out_f, int in_f,
                                        int block_n, int block_k) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (row >= m || n >= out_f) return;
  const float* xp = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_f);
  const float acc = warp_sum(fp8_block_row_partial_dot(w, scale_inv, xp, n, in_f, block_n, block_k, lane));
  if (lane == 0) y[static_cast<std::size_t>(row) * static_cast<std::size_t>(out_f) + n] = acc;
}

__global__ void fp8_block_moe_gate_up_swiglu_topk_kernel(
    const std::uint8_t* __restrict__ gate_w, const float* __restrict__ gate_scales, std::size_t gate_w_stride,
    std::size_t gate_scale_elems, const std::uint8_t* __restrict__ up_w, const float* __restrict__ up_scales,
    std::size_t up_w_stride, std::size_t up_scale_elems, const std::int32_t* __restrict__ expert_ids,
    const float* __restrict__ x, float* __restrict__ act_out, int m, int top_k, int expert_count, int ff_e, int hidden,
    int block_n, int block_k) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.z;
  const int k = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (t >= m || k >= top_k || n >= ff_e) return;

  const std::size_t tk = static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k) + k;
  const int e = expert_ids[tk];
  if (e < 0 || e >= expert_count) {
    if (lane == 0) act_out[tk * static_cast<std::size_t>(ff_e) + n] = 0.0f;
    return;
  }

  const float* xp = x + static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden);
  const std::uint8_t* gw = gate_w + static_cast<std::size_t>(e) * gate_w_stride +
                           static_cast<std::size_t>(n) * static_cast<std::size_t>(hidden);
  const std::uint8_t* uw = up_w + static_cast<std::size_t>(e) * up_w_stride +
                           static_cast<std::size_t>(n) * static_cast<std::size_t>(hidden);
  const int scale_cols = (hidden + block_k - 1) / block_k;
  const std::size_t s_row_off = static_cast<std::size_t>(n / block_n) * static_cast<std::size_t>(scale_cols);
  const float* gs = gate_scales + static_cast<std::size_t>(e) * gate_scale_elems + s_row_off;
  const float* us = up_scales + static_cast<std::size_t>(e) * up_scale_elems + s_row_off;

  const bool vec4_ok = ((hidden & 3) == 0) && ((block_k & 3) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(gw) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(uw) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(xp) & 15u) == 0u);
  float acc_g = 0.0f;
  float acc_u = 0.0f;
  if (vec4_ok) {
    const auto* gw4 = reinterpret_cast<const std::uint32_t*>(gw);
    const auto* uw4 = reinterpret_cast<const std::uint32_t*>(uw);
    const auto* x4 = reinterpret_cast<const float4*>(xp);
    for (int bk = 0; bk < scale_cols; ++bk) {
      const int c0 = bk * block_k;
      const int c1 = min(hidden, c0 + block_k);
      const int i0 = c0 >> 2;
      const int i1 = c1 >> 2;
      float bg = 0.0f;
      float bu = 0.0f;
      for (int i = i0 + lane; i < i1; i += 32) {
        const std::uint32_t gp = gw4[i];
        const std::uint32_t up = uw4[i];
        const float4 xv = x4[i];
        bg += dev_decode_e4m3fn(static_cast<std::uint8_t>(gp & 0xffu)) * xv.x;
        bg += dev_decode_e4m3fn(static_cast<std::uint8_t>((gp >> 8) & 0xffu)) * xv.y;
        bg += dev_decode_e4m3fn(static_cast<std::uint8_t>((gp >> 16) & 0xffu)) * xv.z;
        bg += dev_decode_e4m3fn(static_cast<std::uint8_t>((gp >> 24) & 0xffu)) * xv.w;
        bu += dev_decode_e4m3fn(static_cast<std::uint8_t>(up & 0xffu)) * xv.x;
        bu += dev_decode_e4m3fn(static_cast<std::uint8_t>((up >> 8) & 0xffu)) * xv.y;
        bu += dev_decode_e4m3fn(static_cast<std::uint8_t>((up >> 16) & 0xffu)) * xv.z;
        bu += dev_decode_e4m3fn(static_cast<std::uint8_t>((up >> 24) & 0xffu)) * xv.w;
      }
      acc_g += bg * gs[bk];
      acc_u += bu * us[bk];
    }
  } else {
    for (int bk = 0; bk < scale_cols; ++bk) {
      const int c0 = bk * block_k;
      const int c1 = min(hidden, c0 + block_k);
      float bg = 0.0f;
      float bu = 0.0f;
      for (int c = c0 + lane; c < c1; c += 32) {
        const float xv = xp[c];
        bg += dev_decode_e4m3fn(gw[c]) * xv;
        bu += dev_decode_e4m3fn(uw[c]) * xv;
      }
      acc_g += bg * gs[bk];
      acc_u += bu * us[bk];
    }
  }
  const float sg = warp_sum(acc_g);
  const float su = warp_sum(acc_u);
  if (lane == 0) act_out[tk * static_cast<std::size_t>(ff_e) + n] = dev_silu(sg) * su;
}

__global__ void fp8_block_moe_down_reduce_topk_kernel(
    const std::uint8_t* __restrict__ down_w, const float* __restrict__ down_scales, std::size_t down_w_stride,
    std::size_t down_scale_elems, const std::int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, const float* __restrict__ act_in, float* __restrict__ out, int m,
    int top_k, int expert_count, int hidden, int ff_e, int block_n, int block_k) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.y;
  const int n = blockIdx.x * 4 + warp;
  if (t >= m || n >= hidden) return;

  const std::int32_t* e_t = expert_ids + static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
  const float* w_t = expert_weights + static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
  const float* act_t =
      act_in + static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k) * static_cast<std::size_t>(ff_e);

  float total = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int e = e_t[k];
    if (e < 0 || e >= expert_count) continue;
    const std::uint8_t* dw = down_w + static_cast<std::size_t>(e) * down_w_stride;
    const float* ds = down_scales + static_cast<std::size_t>(e) * down_scale_elems;
    const float* ak = act_t + static_cast<std::size_t>(k) * static_cast<std::size_t>(ff_e);
    const float dot_k = warp_sum(fp8_block_row_partial_dot(dw, ds, ak, n, ff_e, block_n, block_k, lane));
    if (lane == 0) total += w_t[k] * dot_k;
  }
  if (lane == 0) out[static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) + n] = total;
}

__global__ void fp8_block_moe_gate_up_swiglu_grouped_kernel(
    const std::uint8_t* __restrict__ gate_w, const float* __restrict__ gate_scales, std::size_t gate_w_stride,
    std::size_t gate_scale_elems, const std::uint8_t* __restrict__ up_w, const float* __restrict__ up_scales,
    std::size_t up_w_stride, std::size_t up_scale_elems, const std::int32_t* __restrict__ expert_offsets,
    const std::int32_t* __restrict__ sorted_tk, const float* __restrict__ x, float* __restrict__ act_out, int top_k,
    int expert_count, int ff_e, int hidden, int block_n, int block_k) {
  const int e = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (e >= expert_count || n >= ff_e) return;

  const int begin = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (begin >= end) return;

  const std::uint8_t* gw = gate_w + static_cast<std::size_t>(e) * gate_w_stride +
                           static_cast<std::size_t>(n) * static_cast<std::size_t>(hidden);
  const std::uint8_t* uw = up_w + static_cast<std::size_t>(e) * up_w_stride +
                           static_cast<std::size_t>(n) * static_cast<std::size_t>(hidden);
  const int scale_cols = (hidden + block_k - 1) / block_k;
  const std::size_t s_row_off = static_cast<std::size_t>(n / block_n) * static_cast<std::size_t>(scale_cols);
  const float* gs = gate_scales + static_cast<std::size_t>(e) * gate_scale_elems + s_row_off;
  const float* us = up_scales + static_cast<std::size_t>(e) * up_scale_elems + s_row_off;
  const bool vec4_ok = ((hidden & 3) == 0) && ((block_k & 3) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(gw) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(uw) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);

  constexpr int kTM = 16;
  for (int off = begin; off < end; off += kTM) {
    const int tile_n = min(kTM, end - off);
    int tok_arr[kTM];
    float acc_g[kTM];
    float acc_u[kTM];
#pragma unroll
    for (int r = 0; r < kTM; ++r) {
      acc_g[r] = 0.0f;
      acc_u[r] = 0.0f;
      tok_arr[r] = (r < tile_n) ? (sorted_tk[off + r] / top_k) : 0;
    }

    if (vec4_ok) {
      const auto* gw4 = reinterpret_cast<const std::uint32_t*>(gw);
      const auto* uw4 = reinterpret_cast<const std::uint32_t*>(uw);
      for (int bk = 0; bk < scale_cols; ++bk) {
        const float gsc = gs[bk];
        const float usc = us[bk];
        const int c0 = bk * block_k;
        const int c1 = min(hidden, c0 + block_k);
        const int i0 = c0 >> 2;
        const int i1 = c1 >> 2;
        float bg[kTM];
        float bu[kTM];
#pragma unroll
        for (int r = 0; r < kTM; ++r) {
          bg[r] = 0.0f;
          bu[r] = 0.0f;
        }
        for (int i = i0 + lane; i < i1; i += 32) {
          const std::uint32_t gp = gw4[i];
          const std::uint32_t up = uw4[i];
          const float g0 = dev_decode_e4m3fn(static_cast<std::uint8_t>(gp & 0xffu));
          const float g1 = dev_decode_e4m3fn(static_cast<std::uint8_t>((gp >> 8) & 0xffu));
          const float g2 = dev_decode_e4m3fn(static_cast<std::uint8_t>((gp >> 16) & 0xffu));
          const float g3 = dev_decode_e4m3fn(static_cast<std::uint8_t>((gp >> 24) & 0xffu));
          const float u0 = dev_decode_e4m3fn(static_cast<std::uint8_t>(up & 0xffu));
          const float u1 = dev_decode_e4m3fn(static_cast<std::uint8_t>((up >> 8) & 0xffu));
          const float u2 = dev_decode_e4m3fn(static_cast<std::uint8_t>((up >> 16) & 0xffu));
          const float u3 = dev_decode_e4m3fn(static_cast<std::uint8_t>((up >> 24) & 0xffu));
          for (int r = 0; r < tile_n; ++r) {
            const auto* x4 = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(tok_arr[r]) * hidden);
            const float4 xv = x4[i];
            bg[r] += g0 * xv.x + g1 * xv.y + g2 * xv.z + g3 * xv.w;
            bu[r] += u0 * xv.x + u1 * xv.y + u2 * xv.z + u3 * xv.w;
          }
        }
        for (int r = 0; r < tile_n; ++r) {
          acc_g[r] += bg[r] * gsc;
          acc_u[r] += bu[r] * usc;
        }
      }
    } else {
      for (int bk = 0; bk < scale_cols; ++bk) {
        const float gsc = gs[bk];
        const float usc = us[bk];
        const int c0 = bk * block_k;
        const int c1 = min(hidden, c0 + block_k);
        float bg[kTM];
        float bu[kTM];
#pragma unroll
        for (int r = 0; r < kTM; ++r) {
          bg[r] = 0.0f;
          bu[r] = 0.0f;
        }
        for (int c = c0 + lane; c < c1; c += 32) {
          const float gv = dev_decode_e4m3fn(gw[c]);
          const float uv = dev_decode_e4m3fn(uw[c]);
          for (int r = 0; r < tile_n; ++r) {
            const float xv = x[static_cast<std::size_t>(tok_arr[r]) * hidden + c];
            bg[r] += gv * xv;
            bu[r] += uv * xv;
          }
        }
        for (int r = 0; r < tile_n; ++r) {
          acc_g[r] += bg[r] * gsc;
          acc_u[r] += bu[r] * usc;
        }
      }
    }

    for (int r = 0; r < tile_n; ++r) {
      const float sg = warp_sum(acc_g[r]);
      const float su = warp_sum(acc_u[r]);
      if (lane == 0) {
        const int tk = sorted_tk[off + r];
        act_out[static_cast<std::size_t>(tk) * static_cast<std::size_t>(ff_e) + n] = dev_silu(sg) * su;
      }
    }
  }
}

__global__ void fp8_block_moe_down_grouped_kernel(
    const std::uint8_t* __restrict__ down_w, const float* __restrict__ down_scales, std::size_t down_w_stride,
    std::size_t down_scale_elems, const std::int32_t* __restrict__ expert_offsets,
    const std::int32_t* __restrict__ sorted_tk, const float* __restrict__ act_in, float* __restrict__ down_out,
    int expert_count, int hidden, int ff_e, int block_n, int block_k) {
  const int e = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (e >= expert_count || n >= hidden) return;

  const int begin = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (begin >= end) return;

  const std::uint8_t* dw = down_w + static_cast<std::size_t>(e) * down_w_stride +
                           static_cast<std::size_t>(n) * static_cast<std::size_t>(ff_e);
  const int scale_cols = (ff_e + block_k - 1) / block_k;
  const std::size_t s_row_off = static_cast<std::size_t>(n / block_n) * static_cast<std::size_t>(scale_cols);
  const float* ds = down_scales + static_cast<std::size_t>(e) * down_scale_elems + s_row_off;
  const bool vec4_ok = ((ff_e & 3) == 0) && ((block_k & 3) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(dw) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(act_in) & 15u) == 0u);

  constexpr int kTM = 16;
  for (int off = begin; off < end; off += kTM) {
    const int tile_n = min(kTM, end - off);
    int tk_arr[kTM];
    float acc[kTM];
#pragma unroll
    for (int r = 0; r < kTM; ++r) {
      acc[r] = 0.0f;
      tk_arr[r] = (r < tile_n) ? sorted_tk[off + r] : 0;
    }

    if (vec4_ok) {
      const auto* dw4 = reinterpret_cast<const std::uint32_t*>(dw);
      for (int bk = 0; bk < scale_cols; ++bk) {
        const float dsc = ds[bk];
        const int c0 = bk * block_k;
        const int c1 = min(ff_e, c0 + block_k);
        const int i0 = c0 >> 2;
        const int i1 = c1 >> 2;
        float bd[kTM];
#pragma unroll
        for (int r = 0; r < kTM; ++r) bd[r] = 0.0f;
        for (int i = i0 + lane; i < i1; i += 32) {
          const std::uint32_t dp = dw4[i];
          const float d0 = dev_decode_e4m3fn(static_cast<std::uint8_t>(dp & 0xffu));
          const float d1 = dev_decode_e4m3fn(static_cast<std::uint8_t>((dp >> 8) & 0xffu));
          const float d2 = dev_decode_e4m3fn(static_cast<std::uint8_t>((dp >> 16) & 0xffu));
          const float d3 = dev_decode_e4m3fn(static_cast<std::uint8_t>((dp >> 24) & 0xffu));
          for (int r = 0; r < tile_n; ++r) {
            const auto* a4 = reinterpret_cast<const float4*>(act_in + static_cast<std::size_t>(tk_arr[r]) * ff_e);
            const float4 av = a4[i];
            bd[r] += d0 * av.x + d1 * av.y + d2 * av.z + d3 * av.w;
          }
        }
        for (int r = 0; r < tile_n; ++r) acc[r] += bd[r] * dsc;
      }
    } else {
      for (int bk = 0; bk < scale_cols; ++bk) {
        const float dsc = ds[bk];
        const int c0 = bk * block_k;
        const int c1 = min(ff_e, c0 + block_k);
        float bd[kTM];
#pragma unroll
        for (int r = 0; r < kTM; ++r) bd[r] = 0.0f;
        for (int c = c0 + lane; c < c1; c += 32) {
          const float dv = dev_decode_e4m3fn(dw[c]);
          for (int r = 0; r < tile_n; ++r) {
            bd[r] += dv * act_in[static_cast<std::size_t>(tk_arr[r]) * ff_e + c];
          }
        }
        for (int r = 0; r < tile_n; ++r) acc[r] += bd[r] * dsc;
      }
    }

    for (int r = 0; r < tile_n; ++r) {
      const float sd = warp_sum(acc[r]);
      if (lane == 0) {
        down_out[static_cast<std::size_t>(tk_arr[r]) * static_cast<std::size_t>(hidden) + n] = sd;
      }
    }
  }
}

// ============================================================================
// BF16 Conversion, Dequant-to-BF16, and Grouped-Expert Tiled Elastic MoE
// ============================================================================

__device__ __forceinline__ std::uint16_t dev_f32_to_fp16_u16(float x) {
  return __half_as_ushort(__float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f)));
}

template <bool UseFp16>
__device__ __forceinline__ std::uint16_t dev_f32_to_16_u16(float x) {
  if constexpr (UseFp16) {
    return dev_f32_to_fp16_u16(x);
  } else {
    return dev_f32_to_bf16_u16(x);
  }
}

template <bool UseFp16>
__global__ void f32_to_16_kernel(const float* __restrict__ src, std::uint16_t* __restrict__ dst, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = dev_f32_to_16_u16<UseFp16>(src[i]);
}

__global__ void bf16_to_f32_kernel(const std::uint16_t* __restrict__ src, float* __restrict__ dst, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = dev_bf16_to_f32(src[i]);
}

template <bool UseFp16>
__global__ void dequant_fp8_to_16_vec4_kernel(const std::uint32_t* __restrict__ w4, std::size_t n4,
                                              uint2* __restrict__ out_u2) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const std::uint32_t packed = w4[i];
  const std::uint16_t b0 = dev_f32_to_16_u16<UseFp16>(dev_decode_e4m3fn(static_cast<std::uint8_t>(packed & 0xffu)));
  const std::uint16_t b1 = dev_f32_to_16_u16<UseFp16>(dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 8) & 0xffu)));
  const std::uint16_t b2 = dev_f32_to_16_u16<UseFp16>(dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 16) & 0xffu)));
  const std::uint16_t b3 = dev_f32_to_16_u16<UseFp16>(dev_decode_e4m3fn(static_cast<std::uint8_t>((packed >> 24) & 0xffu)));
  out_u2[i] = make_uint2(static_cast<unsigned int>(b0) | (static_cast<unsigned int>(b1) << 16),
                         static_cast<unsigned int>(b2) | (static_cast<unsigned int>(b3) << 16));
}

template <bool UseFp16>
__global__ void dequant_fp8_to_16_scalar_kernel(const std::uint8_t* __restrict__ w_e4m3, std::size_t n,
                                                std::uint16_t* __restrict__ out_16) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out_16[i] = dev_f32_to_16_u16<UseFp16>(dev_decode_e4m3fn(w_e4m3[i]));
}

template <int FMT, bool UseFp16>
__global__ void dequant_elastic_to_16_kernel(const std::uint8_t* __restrict__ codes,
                                             const std::uint8_t* __restrict__ scales_e4m3, int out_f, int in_f,
                                             std::uint16_t* __restrict__ out_16, bool aligned16) {
  const int nb = in_f >> 4;
  const std::size_t total_blocks = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(nb);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_blocks) return;

  const std::size_t r = idx / static_cast<std::size_t>(nb);
  const int b = static_cast<int>(idx - r * static_cast<std::size_t>(nb));
  const float sc = dev_decode_e4m3fn(scales_e4m3[idx]);
  std::uint16_t vals[16];

  if constexpr (FMT == 0) {
    const std::uint8_t* cb = codes + r * static_cast<std::size_t>(in_f >> 1) + static_cast<std::size_t>(b << 3);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint8_t pb = cb[i];
      vals[2 * i] = dev_f32_to_16_u16<UseFp16>(kE2M1[pb & 0x0fu] * sc);
      vals[2 * i + 1] = dev_f32_to_16_u16<UseFp16>(kE2M1[pb >> 4] * sc);
    }
  } else if constexpr (FMT == 1) {
    const std::size_t row_b = (static_cast<std::size_t>(in_f) * 3ull) >> 3;
    const std::uint8_t* blk = codes + r * row_b + static_cast<std::size_t>(b >> 1) * 12ull;
    const int half = b & 1;
    const std::uint32_t lo = dev_le32(blk + half * 4);
    const std::uint16_t hi = dev_le16(blk + 8 + half * 2);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t code = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
      vals[i] = dev_f32_to_16_u16<UseFp16>(kAtlas3[code] * sc);
    }
  } else {
    const std::uint32_t w = dev_le32(codes + r * static_cast<std::size_t>(in_f >> 2) + static_cast<std::size_t>(b << 2));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      vals[i] = dev_f32_to_16_u16<UseFp16>(kAtlas2[(w >> (2 * i)) & 3u] * sc);
    }
  }

  const std::size_t o_base = r * static_cast<std::size_t>(in_f) + static_cast<std::size_t>(b << 4);
  if (aligned16) {
    auto* dst4 = reinterpret_cast<uint4*>(out_16 + o_base);
    dst4[0] = make_uint4(static_cast<unsigned int>(vals[0]) | (static_cast<unsigned int>(vals[1]) << 16),
                         static_cast<unsigned int>(vals[2]) | (static_cast<unsigned int>(vals[3]) << 16),
                         static_cast<unsigned int>(vals[4]) | (static_cast<unsigned int>(vals[5]) << 16),
                         static_cast<unsigned int>(vals[6]) | (static_cast<unsigned int>(vals[7]) << 16));
    dst4[1] = make_uint4(static_cast<unsigned int>(vals[8]) | (static_cast<unsigned int>(vals[9]) << 16),
                         static_cast<unsigned int>(vals[10]) | (static_cast<unsigned int>(vals[11]) << 16),
                         static_cast<unsigned int>(vals[12]) | (static_cast<unsigned int>(vals[13]) << 16),
                         static_cast<unsigned int>(vals[14]) | (static_cast<unsigned int>(vals[15]) << 16));
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) out_16[o_base + i] = vals[i];
  }
}

template <int FMT>
__device__ __forceinline__ void dev_decode_elastic_block16(const std::uint8_t* __restrict__ codes,
                                                           const std::uint8_t* __restrict__ scales_e4m3, float factor,
                                                           int n, int in_f, int b, float (&w)[16], float& sc_out) {
  const int nb = in_f >> 4;
  sc_out = dev_decode_e4m3fn(scales_e4m3[static_cast<std::size_t>(n) * nb + b]) * factor;
  if constexpr (FMT == 0) {
    const std::uint8_t* cb = codes + static_cast<std::size_t>(n) * (in_f >> 1) + (b << 3);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint8_t pb = cb[i];
      w[2 * i] = kE2M1[pb & 0x0fu];
      w[2 * i + 1] = kE2M1[pb >> 4];
    }
  } else if constexpr (FMT == 1) {
    const std::size_t row_b = (static_cast<std::size_t>(in_f) * 3ull) >> 3;
    const std::uint8_t* blk = codes + static_cast<std::size_t>(n) * row_b + static_cast<std::size_t>(b >> 1) * 12ull;
    const int half = b & 1;
    const std::uint32_t lo = dev_le32(blk + half * 4);
    const std::uint16_t hi = dev_le16(blk + 8 + half * 2);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t code = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
      w[i] = kAtlas3[code];
    }
  } else {
    const std::uint32_t word = dev_le32(codes + static_cast<std::size_t>(n) * (in_f >> 2) + (b << 2));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      w[i] = kAtlas2[(word >> (2 * i)) & 3u];
    }
  }
}

constexpr int kMaxGroupedExperts = 2048;

__global__ void moe_group_tokens_by_expert_kernel(const std::int32_t* __restrict__ expert_ids, int total_tk,
                                                  int expert_count, std::int32_t* __restrict__ expert_offsets,
                                                  std::int32_t* __restrict__ sorted_tk) {
  __shared__ int s_counts[kMaxGroupedExperts];
  __shared__ int s_cursor[kMaxGroupedExperts];
  const int tid = threadIdx.x;

  for (int e = tid; e < expert_count; e += 256) s_counts[e] = 0;
  __syncthreads();

  for (int tk = tid; tk < total_tk; tk += 256) {
    const int e = expert_ids[tk];
    if (e >= 0 && e < expert_count) atomicAdd(&s_counts[e], 1);
  }
  __syncthreads();

  int running = 0;
  for (int base = 0; base < expert_count; base += 256) {
    const int e = base + tid;
    const int c = (e < expert_count) ? s_counts[e] : 0;
    int chunk_tot = 0;
    const int inc = block_inclusive_scan_256(c, &chunk_tot);
    const int exc = running + (inc - c);
    if (e < expert_count) {
      s_cursor[e] = exc;
      expert_offsets[e] = exc;
    }
    running += chunk_tot;
  }
  if (tid == 0) expert_offsets[expert_count] = running;
  __syncthreads();

  for (int tk = tid; tk < total_tk; tk += 256) {
    const int e = expert_ids[tk];
    if (e >= 0 && e < expert_count) {
      const int pos = atomicAdd(&s_cursor[e], 1);
      sorted_tk[pos] = tk;
    }
  }
}

template <int GFMT, int UFMT>
__device__ __forceinline__ void dev_moe_gate_up_dot16(const float (&gw)[16], const float (&uw)[16],
                                                      const float* __restrict__ xb, bool vec4_ok, float& bg_out,
                                                      float& bu_out) {
  float bg = 0.0f;
  float bu = 0.0f;
  if (vec4_ok) {
    const auto* x4 = reinterpret_cast<const float4*>(xb);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xv = x4[q];
      const int k0 = q * 4;
      if constexpr (GFMT == 0) {
        bg += gw[k0 + 0] * xv.x + gw[k0 + 1] * xv.y;
        bg += gw[k0 + 2] * xv.z + gw[k0 + 3] * xv.w;
      } else {
        bg += gw[k0 + 0] * xv.x;
        bg += gw[k0 + 1] * xv.y;
        bg += gw[k0 + 2] * xv.z;
        bg += gw[k0 + 3] * xv.w;
      }
      if constexpr (UFMT == 0) {
        bu += uw[k0 + 0] * xv.x + uw[k0 + 1] * xv.y;
        bu += uw[k0 + 2] * xv.z + uw[k0 + 3] * xv.w;
      } else {
        bu += uw[k0 + 0] * xv.x;
        bu += uw[k0 + 1] * xv.y;
        bu += uw[k0 + 2] * xv.z;
        bu += uw[k0 + 3] * xv.w;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float x0 = xb[2 * i];
      const float x1 = xb[2 * i + 1];
      if constexpr (GFMT == 0) {
        bg += gw[2 * i] * x0 + gw[2 * i + 1] * x1;
      } else {
        bg += gw[2 * i] * x0;
        bg += gw[2 * i + 1] * x1;
      }
      if constexpr (UFMT == 0) {
        bu += uw[2 * i] * x0 + uw[2 * i + 1] * x1;
      } else {
        bu += uw[2 * i] * x0;
        bu += uw[2 * i + 1] * x1;
      }
    }
  }
  bg_out = bg;
  bu_out = bu;
}

template <int DFMT>
__device__ __forceinline__ float dev_moe_down_dot16(const float (&dw)[16], const float* __restrict__ ab, bool vec4_ok) {
  float bsum = 0.0f;
  if (vec4_ok) {
    const auto* a4 = reinterpret_cast<const float4*>(ab);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 av = a4[q];
      const int k0 = q * 4;
      if constexpr (DFMT == 0) {
        bsum += dw[k0 + 0] * av.x + dw[k0 + 1] * av.y;
        bsum += dw[k0 + 2] * av.z + dw[k0 + 3] * av.w;
      } else {
        bsum += dw[k0 + 0] * av.x;
        bsum += dw[k0 + 1] * av.y;
        bsum += dw[k0 + 2] * av.z;
        bsum += dw[k0 + 3] * av.w;
      }
    }
  } else if constexpr (DFMT == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      bsum += dw[2 * i] * ab[2 * i] + dw[2 * i + 1] * ab[2 * i + 1];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      bsum += dw[i] * ab[i];
    }
  }
  return bsum;
}

template <int GFMT, int UFMT>
__global__ void elastic_moe_gate_up_swiglu_grouped_kernel(
    const std::uint8_t* __restrict__ gate_codes, const std::uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_scale2, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    const std::uint8_t* __restrict__ up_codes, const std::uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_scale2, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* __restrict__ expert_offsets, const std::int32_t* __restrict__ sorted_tk,
    const float* __restrict__ x, float* __restrict__ act_out, int top_k, int expert_count, int ff_e, int hidden) {
  const int e = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (e >= expert_count || n >= ff_e) return;

  const int begin = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (begin >= end) return;

  const std::uint8_t* gc = gate_codes + static_cast<std::size_t>(e) * gate_code_stride;
  const std::uint8_t* gs = gate_scales + static_cast<std::size_t>(e) * gate_scale_stride;
  const float gf = gate_scale2[e];
  const std::uint8_t* uc = up_codes + static_cast<std::size_t>(e) * up_code_stride;
  const std::uint8_t* us = up_scales + static_cast<std::size_t>(e) * up_scale_stride;
  const float uf = up_scale2[e];
  const int nb = hidden >> 4;
  const bool vec4_ok = ((hidden & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);

  constexpr int kTM = 16;
  for (int off = begin; off < end; off += kTM) {
    const int tile_n = min(kTM, end - off);
    int tok_arr[kTM];
    float acc_g[kTM];
    float acc_u[kTM];
#pragma unroll
    for (int r = 0; r < kTM; ++r) {
      acc_g[r] = 0.0f;
      acc_u[r] = 0.0f;
      tok_arr[r] = (r < tile_n) ? (sorted_tk[off + r] / top_k) : 0;
    }

    for (int b = lane; b < nb; b += 32) {
      float gw[16], uw[16];
      float gsc = 0.0f, usc = 0.0f;
      dev_decode_elastic_block16<GFMT>(gc, gs, gf, n, hidden, b, gw, gsc);
      dev_decode_elastic_block16<UFMT>(uc, us, uf, n, hidden, b, uw, usc);
      const std::size_t k_off = static_cast<std::size_t>(b << 4);

      if (tile_n == kTM) {
#pragma unroll
        for (int r = 0; r < kTM; ++r) {
          const float* xb = x + static_cast<std::size_t>(tok_arr[r]) * hidden + k_off;
          float bg = 0.0f, bu = 0.0f;
          dev_moe_gate_up_dot16<GFMT, UFMT>(gw, uw, xb, vec4_ok, bg, bu);
          acc_g[r] += bg * gsc;
          acc_u[r] += bu * usc;
        }
      } else {
        for (int r = 0; r < tile_n; ++r) {
          const float* xb = x + static_cast<std::size_t>(tok_arr[r]) * hidden + k_off;
          float bg = 0.0f, bu = 0.0f;
          dev_moe_gate_up_dot16<GFMT, UFMT>(gw, uw, xb, vec4_ok, bg, bu);
          acc_g[r] += bg * gsc;
          acc_u[r] += bu * usc;
        }
      }
    }

    for (int r = 0; r < tile_n; ++r) {
      const float sg = warp_sum(acc_g[r]);
      const float su = warp_sum(acc_u[r]);
      if (lane == 0) {
        const int tk = sorted_tk[off + r];
        act_out[static_cast<std::size_t>(tk) * ff_e + n] = dev_silu(sg) * su;
      }
    }
  }
}

template <int DFMT>
__global__ void elastic_moe_down_grouped_kernel(
    const std::uint8_t* __restrict__ down_codes, const std::uint8_t* __restrict__ down_scales,
    const float* __restrict__ down_scale2, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* __restrict__ expert_offsets, const std::int32_t* __restrict__ sorted_tk,
    const float* __restrict__ act_in, float* __restrict__ down_out, int expert_count, int hidden, int ff_e) {
  const int e = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (e >= expert_count || n >= hidden) return;

  const int begin = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (begin >= end) return;

  const std::uint8_t* dc = down_codes + static_cast<std::size_t>(e) * down_code_stride;
  const std::uint8_t* ds = down_scales + static_cast<std::size_t>(e) * down_scale_stride;
  const float df = down_scale2[e];
  const int nb = ff_e >> 4;
  const bool vec4_ok = ((ff_e & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(act_in) & 15u) == 0u);

  constexpr int kTM = 16;
  for (int off = begin; off < end; off += kTM) {
    const int tile_n = min(kTM, end - off);
    int tk_arr[kTM];
    float acc[kTM];
#pragma unroll
    for (int r = 0; r < kTM; ++r) {
      acc[r] = 0.0f;
      tk_arr[r] = (r < tile_n) ? sorted_tk[off + r] : 0;
    }

    for (int b = lane; b < nb; b += 32) {
      float dw[16];
      float dsc = 0.0f;
      dev_decode_elastic_block16<DFMT>(dc, ds, df, n, ff_e, b, dw, dsc);
      const std::size_t k_off = static_cast<std::size_t>(b << 4);

      if (tile_n == kTM) {
#pragma unroll
        for (int r = 0; r < kTM; ++r) {
          const float* ab = act_in + static_cast<std::size_t>(tk_arr[r]) * ff_e + k_off;
          acc[r] += dev_moe_down_dot16<DFMT>(dw, ab, vec4_ok) * dsc;
        }
      } else {
        for (int r = 0; r < tile_n; ++r) {
          const float* ab = act_in + static_cast<std::size_t>(tk_arr[r]) * ff_e + k_off;
          acc[r] += dev_moe_down_dot16<DFMT>(dw, ab, vec4_ok) * dsc;
        }
      }
    }

    for (int r = 0; r < tile_n; ++r) {
      const float sd = warp_sum(acc[r]);
      if (lane == 0) {
        down_out[static_cast<std::size_t>(tk_arr[r]) * hidden + n] = sd;
      }
    }
  }
}

// ============================================================================
// TensorCore WMMA BF16-Dequant Grouped-Expert Elastic MoE (sm_80+: Ampere/Ada/Blackwell)
//   Tile geometry: BM=32, BN=32, BK=64, 4 warps (2x2 warp tiling), LD=72 BF16 (bank-conflict-free).
//   - 4 consecutive threads decode 64 elems/row -> exact 32-byte DRAM sector per row for NVFP4 codes.
//   - Scales are prefetched 32 bytes/row (exact 32-byte sector) every 512 K-elems into warp registers
//     and distributed via __shfl_sync (16x lower scale DRAM traffic, zero extra SMEM).
//   - 2x2 warp tiling halves WMMA accumulator register pressure vs 1x4 for high SM occupancy.
// ============================================================================

struct __align__(16) Half16x8 {
  std::uint32_t p[4];
};

union __align__(16) TcMoeTileSmem {
  std::uint16_t w[32][72];
  float out[4][16][16];
};

static_assert(sizeof(__nv_bfloat16) == sizeof(std::uint16_t), "__nv_bfloat16 must be 16 bits");
static_assert(sizeof(__half) == sizeof(std::uint16_t), "__half must be 16 bits");
static_assert(sizeof(Half16x8) == 16, "Half16x8 must be 16 bytes");
static_assert(sizeof(TcMoeTileSmem) == 32 * 72 * sizeof(std::uint16_t), "TcMoeTileSmem union size");

__device__ __forceinline__ std::uint32_t dev_pack_tc2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const std::uint32_t*>(&v);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const __half2 v = __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f));
  return *reinterpret_cast<const std::uint32_t*>(&v);
#else
  (void)a;
  (void)b;
  return 0u;
#endif
}

__device__ __forceinline__ float dev_decode_e4m3fn_alu(std::uint8_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x80u) << 24;
  const std::uint32_t mag = static_cast<std::uint32_t>(bits & 0x7fu);
  if (mag == 0x7fu) return __uint_as_float(0x7fc00000u);
  if (mag < 8u) {
    const float v = static_cast<float>(mag) * (1.0f / 512.0f);
    return __uint_as_float(__float_as_uint(v) | sign);
  }
  return __uint_as_float(sign | ((mag + (120u << 3)) << 20));
}

__device__ __forceinline__ float dev_e2m1_alu(std::uint32_t code) {
  const std::uint32_t m = code & 7u;
  const std::uint32_t mag = (m >= 2u) ? ((m + 252u) << 22) : (m ? 0x3f000000u : 0u);
  return __uint_as_float(((code & 8u) << 28) | mag);
}

__device__ __forceinline__ float dev_atlas3_alu(std::uint32_t code) {
  const std::uint32_t neg = (~code) & 4u;
  const std::uint32_t idx = (code & 3u) ^ (neg ? 3u : 0u);
  const float v01 = (idx & 1u) ? 0.703125f : 0.2265625f;
  const float v23 = (idx & 1u) ? 2.0f : 1.25f;
  const float mag = (idx & 2u) ? v23 : v01;
  return __uint_as_float(__float_as_uint(mag) | (neg << 29));
}

__device__ __forceinline__ float dev_atlas2_alu(std::uint32_t code) {
  const float mag = ((code ^ (code >> 1)) & 1u) ? 0.453125f : 1.5f;
  return __uint_as_float(__float_as_uint(mag) | (((~code) & 2u) << 30));
}

__device__ __forceinline__ void dev_zero_smem_bf16_8(std::uint16_t* __restrict__ dst_u16) {
  *reinterpret_cast<uint4*>(dst_u16) = make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void dev_load_f32x8_to_smem_bf16(const float* __restrict__ src, bool vec4_ok,
                                                            std::uint16_t* __restrict__ dst_u16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  Half16x8 out;
  if (vec4_ok) {
    const float4 v0 = *reinterpret_cast<const float4*>(src);
    const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
    out.p[0] = dev_pack_tc2(v0.x, v0.y);
    out.p[1] = dev_pack_tc2(v0.z, v0.w);
    out.p[2] = dev_pack_tc2(v1.x, v1.y);
    out.p[3] = dev_pack_tc2(v1.z, v1.w);
  } else {
    out.p[0] = dev_pack_tc2(src[0], src[1]);
    out.p[1] = dev_pack_tc2(src[2], src[3]);
    out.p[2] = dev_pack_tc2(src[4], src[5]);
    out.p[3] = dev_pack_tc2(src[6], src[7]);
  }
  *reinterpret_cast<Half16x8*>(dst_u16) = out;
#else
  (void)src;
  (void)vec4_ok;
  (void)dst_u16;
#endif
}

__device__ __forceinline__ void dev_load_scale_pack8(const std::uint8_t* __restrict__ row_scales, int sb_base,
                                                     int w_blk, int nb, bool aligned8, std::uint32_t& lo,
                                                     std::uint32_t& hi) {
  const int off = sb_base + (w_blk << 3);
  if (off + 8 <= nb) {
    if (aligned8) {
      const uint2 raw = *reinterpret_cast<const uint2*>(row_scales + off);
      lo = raw.x;
      hi = raw.y;
    } else {
      lo = dev_le32(row_scales + off);
      hi = dev_le32(row_scales + off + 4);
    }
  } else {
    lo = 0u;
    hi = 0u;
    if (off < nb) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (off + j < nb) lo |= static_cast<std::uint32_t>(row_scales[off + j]) << (8 * j);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (off + 4 + j < nb) hi |= static_cast<std::uint32_t>(row_scales[off + 4 + j]) << (8 * j);
      }
    }
  }
}

struct ElasticCodePack {
  std::uint32_t w0;
  std::uint32_t w1;
};

template <int FMT>
__device__ __forceinline__ ElasticCodePack dev_load_elastic_code(const std::uint8_t* __restrict__ row_codes, int b,
                                                                 bool aligned) {
  if constexpr (FMT == 0) {  // NVFP4: 8 bytes / 16 elems
    const std::uint8_t* cb = row_codes + static_cast<std::size_t>(b << 3);
    if (aligned) {
      const uint2 raw = *reinterpret_cast<const uint2*>(cb);
      return ElasticCodePack{raw.x, raw.y};
    }
    return ElasticCodePack{dev_le32(cb), dev_le32(cb + 4)};
  } else if constexpr (FMT == 1) {  // ATLAS3: 12 bytes / 32 elems (lo0:4B, lo1:4B, hi0:2B, hi1:2B)
    const std::uint8_t* blk = row_codes + static_cast<std::size_t>(b >> 1) * 12ull;
    const int half = b & 1;
    const std::uint32_t lo =
        aligned ? *reinterpret_cast<const std::uint32_t*>(blk + half * 4) : dev_le32(blk + half * 4);
    const std::uint32_t hi =
        aligned ? static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(blk + 8 + half * 2))
                : static_cast<std::uint32_t>(dev_le16(blk + 8 + half * 2));
    return ElasticCodePack{lo, hi};
  } else {  // ATLAS2: 4 bytes / 16 elems
    const std::uint8_t* cb = row_codes + static_cast<std::size_t>(b << 2);
    const std::uint32_t w = aligned ? *reinterpret_cast<const std::uint32_t*>(cb) : dev_le32(cb);
    return ElasticCodePack{w, 0u};
  }
}

template <int FMT>
__device__ __forceinline__ void dev_unpack_elastic_block16_to_smem_bf16(ElasticCodePack pack, std::uint8_t scale_byte,
                                                                        std::uint16_t* __restrict__ dst_u16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const float sc = dev_decode_e4m3fn_alu(scale_byte);
  Half16x8 out0, out1;
  if constexpr (FMT == 0) {
    const std::uint32_t w0 = pack.w0;
    const std::uint32_t w1 = pack.w1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t pb = (w0 >> (8 * i)) & 0xffu;
      out0.p[i] = dev_pack_tc2(dev_e2m1_alu(pb & 0x0fu) * sc, dev_e2m1_alu(pb >> 4) * sc);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t pb = (w1 >> (8 * i)) & 0xffu;
      out1.p[i] = dev_pack_tc2(dev_e2m1_alu(pb & 0x0fu) * sc, dev_e2m1_alu(pb >> 4) * sc);
    }
  } else if constexpr (FMT == 1) {
    const std::uint32_t lo = pack.w0;
    const std::uint32_t hi = pack.w1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t c0 = ((lo >> (4 * i)) & 3u) | (((hi >> (2 * i)) & 1u) << 2);
      const std::uint32_t c1 = ((lo >> (4 * i + 2)) & 3u) | (((hi >> (2 * i + 1)) & 1u) << 2);
      out0.p[i] = dev_pack_tc2(dev_atlas3_alu(c0) * sc, dev_atlas3_alu(c1) * sc);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = i + 4;
      const std::uint32_t c0 = ((lo >> (4 * j)) & 3u) | (((hi >> (2 * j)) & 1u) << 2);
      const std::uint32_t c1 = ((lo >> (4 * j + 2)) & 3u) | (((hi >> (2 * j + 1)) & 1u) << 2);
      out1.p[i] = dev_pack_tc2(dev_atlas3_alu(c0) * sc, dev_atlas3_alu(c1) * sc);
    }
  } else {
    const std::uint32_t w = pack.w0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t c0 = (w >> (4 * i)) & 3u;
      const std::uint32_t c1 = (w >> (4 * i + 2)) & 3u;
      out0.p[i] = dev_pack_tc2(dev_atlas2_alu(c0) * sc, dev_atlas2_alu(c1) * sc);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = i + 4;
      const std::uint32_t c0 = (w >> (4 * j)) & 3u;
      const std::uint32_t c1 = (w >> (4 * j + 2)) & 3u;
      out1.p[i] = dev_pack_tc2(dev_atlas2_alu(c0) * sc, dev_atlas2_alu(c1) * sc);
    }
  }
  auto* dst8 = reinterpret_cast<Half16x8*>(dst_u16);
  dst8[0] = out0;
  dst8[1] = out1;
#else
  (void)pack;
  (void)scale_byte;
  (void)dst_u16;
#endif
}

template <int GFMT, int UFMT>
__global__ __launch_bounds__(128) void elastic_moe_gate_up_swiglu_grouped_tc_kernel(
    const std::uint8_t* __restrict__ gate_codes, const std::uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_scale2, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    const std::uint8_t* __restrict__ up_codes, const std::uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_scale2, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* __restrict__ expert_offsets, const std::int32_t* __restrict__ sorted_tk,
    const float* __restrict__ x, float* __restrict__ act_out, int top_k, int expert_count, int ff_e, int hidden) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#if __CUDA_ARCH__ >= 800
  using TcElem = __nv_bfloat16;
#else
  using TcElem = __half;
#endif
  constexpr int kBM = 32;
  constexpr int kBN = 32;
  constexpr int kBK = 64;
  constexpr int kLD = 72;

  const int e = blockIdx.y;
  const int n_base = blockIdx.x * kBN;
  if (e >= expert_count || n_base >= ff_e) return;

  const int begin = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (begin >= end) return;

  __shared__ __align__(16) std::uint16_t s_x[kBM][kLD];
  __shared__ TcMoeTileSmem s_g;
  __shared__ TcMoeTileSmem s_u;
  __shared__ int s_tk[kBM];
  __shared__ int s_tok[kBM];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;  // 0..1 (rows 0..15 or 16..31)
  const int warp_n = warp & 1;   // 0..1 (cols 0..15 or 16..31)

  // Cooperative 32x64 tile mapping: 128 threads -> 32 rows x 4 chunks (16 floats or 1 Elastic block16 each).
  const int row_t = tid >> 2;          // 0..31
  const int blk_t = tid & 3;           // 0..3
  const int col_t = blk_t << 4;        // 0, 16, 32, 48
  const bool x_vec4_ok = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);

  const int w_n = n_base + row_t;
  const bool w_valid = (w_n < ff_e);

  const std::uint8_t* gc = gate_codes + static_cast<std::size_t>(e) * gate_code_stride;
  const std::uint8_t* gs = gate_scales + static_cast<std::size_t>(e) * gate_scale_stride;
  const float gf = gate_scale2[e];
  const std::uint8_t* uc = up_codes + static_cast<std::size_t>(e) * up_code_stride;
  const std::uint8_t* us = up_scales + static_cast<std::size_t>(e) * up_scale_stride;
  const float uf = up_scale2[e];

  const int nb = hidden >> 4;
  constexpr std::size_t g_align_mask = (GFMT == 0) ? 7u : 3u;
  constexpr std::size_t u_align_mask = (UFMT == 0) ? 7u : 3u;
  const bool g_aligned = ((reinterpret_cast<std::uintptr_t>(gc) & g_align_mask) == 0u);
  const bool u_aligned = ((reinterpret_cast<std::uintptr_t>(uc) & u_align_mask) == 0u);
  const bool gs_aligned8 = ((nb & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(gs) & 7u) == 0u);
  const bool us_aligned8 = ((nb & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(us) & 7u) == 0u);

  const std::size_t g_row_bytes =
      (GFMT == 0) ? static_cast<std::size_t>(hidden >> 1)
                  : ((GFMT == 1) ? ((static_cast<std::size_t>(hidden) * 3ull) >> 3)
                                 : static_cast<std::size_t>(hidden >> 2));
  const std::size_t u_row_bytes =
      (UFMT == 0) ? static_cast<std::size_t>(hidden >> 1)
                  : ((UFMT == 1) ? ((static_cast<std::size_t>(hidden) * 3ull) >> 3)
                                 : static_cast<std::size_t>(hidden >> 2));
  const std::uint8_t* gc_row = w_valid ? (gc + static_cast<std::size_t>(w_n) * g_row_bytes) : nullptr;
  const std::uint8_t* gs_row = w_valid ? (gs + static_cast<std::size_t>(w_n) * nb) : nullptr;
  const std::uint8_t* uc_row = w_valid ? (uc + static_cast<std::size_t>(w_n) * u_row_bytes) : nullptr;
  const std::uint8_t* us_row = w_valid ? (us + static_cast<std::size_t>(w_n) * nb) : nullptr;

  using namespace nvcuda;
  for (int off = begin; off < end; off += kBM) {
    const int tile_m = min(kBM, end - off);
    const bool has_m1 = (tile_m > 16);
    const bool warp_active = (warp_m == 0) || has_m1;

    if (tid < tile_m) {
      const int tk = sorted_tk[off + tid];
      s_tk[tid] = tk;
      s_tok[tid] = tk / top_k;
    }

    // Issue k0=0 weight code & scale prefetches before the index barrier to hide DRAM latency.
    std::uint32_t g_sc_lo = 0u, g_sc_hi = 0u, u_sc_lo = 0u, u_sc_hi = 0u;
    ElasticCodePack g_cur{0u, 0u}, u_cur{0u, 0u};
    if (w_valid) {
      dev_load_scale_pack8(gs_row, 0, blk_t, nb, gs_aligned8, g_sc_lo, g_sc_hi);
      dev_load_scale_pack8(us_row, 0, blk_t, nb, us_aligned8, u_sc_lo, u_sc_hi);
      if (blk_t < nb) {
        g_cur = dev_load_elastic_code<GFMT>(gc_row, blk_t, g_aligned);
        u_cur = dev_load_elastic_code<UFMT>(uc_row, blk_t, u_aligned);
      }
    }
    __syncthreads();

    const float* x_row = (row_t < tile_m) ? (x + static_cast<std::size_t>(s_tok[row_t]) * hidden + col_t) : nullptr;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g, acc_u;
    if (warp_active) {
      wmma::fill_fragment(acc_g, 0.0f);
      wmma::fill_fragment(acc_u, 0.0f);
    }

    for (int k0 = 0; k0 < hidden; k0 += kBK) {
      const int sc_iter = (k0 & 511) >> 6;
      const int sc_src_lane = (lane & ~3) | (sc_iter >> 1);
      const std::uint32_t g_sc_word = __shfl_sync(0xffffffffu, (sc_iter & 1) ? g_sc_hi : g_sc_lo, sc_src_lane);
      const std::uint32_t u_sc_word = __shfl_sync(0xffffffffu, (sc_iter & 1) ? u_sc_hi : u_sc_lo, sc_src_lane);
      const std::uint8_t g_sc_byte = static_cast<std::uint8_t>((g_sc_word >> (blk_t << 3)) & 0xffu);
      const std::uint8_t u_sc_byte = static_cast<std::uint8_t>((u_sc_word >> (blk_t << 3)) & 0xffu);

      const int b = (k0 >> 4) + blk_t;
      if (w_valid && b < nb) {
        dev_unpack_elastic_block16_to_smem_bf16<GFMT>(g_cur, g_sc_byte, &s_g.w[row_t][col_t]);
        dev_unpack_elastic_block16_to_smem_bf16<UFMT>(u_cur, u_sc_byte, &s_u.w[row_t][col_t]);
      } else {
        dev_zero_smem_bf16_8(&s_g.w[row_t][col_t]);
        dev_zero_smem_bf16_8(&s_g.w[row_t][col_t + 8]);
        dev_zero_smem_bf16_8(&s_u.w[row_t][col_t]);
        dev_zero_smem_bf16_8(&s_u.w[row_t][col_t + 8]);
      }

      const int k_pos = k0 + col_t;
      if (row_t < tile_m && k_pos < hidden) {
        dev_load_f32x8_to_smem_bf16(x_row + k0, x_vec4_ok, &s_x[row_t][col_t]);
        dev_load_f32x8_to_smem_bf16(x_row + k0 + 8, x_vec4_ok, &s_x[row_t][col_t + 8]);
      } else if (row_t < 16 || has_m1) {
        dev_zero_smem_bf16_8(&s_x[row_t][col_t]);
        dev_zero_smem_bf16_8(&s_x[row_t][col_t + 8]);
      }
      __syncthreads();

      // Overlap k_next weight & scale DRAM fetches with TensorCore WMMA execution on k0.
      const int k_next = k0 + kBK;
      ElasticCodePack g_next{0u, 0u}, u_next{0u, 0u};
      if (k_next < hidden && w_valid) {
        if ((k_next & 511) == 0) {
          const int sb_base = k_next >> 4;
          dev_load_scale_pack8(gs_row, sb_base, blk_t, nb, gs_aligned8, g_sc_lo, g_sc_hi);
          dev_load_scale_pack8(us_row, sb_base, blk_t, nb, us_aligned8, u_sc_lo, u_sc_hi);
        }
        const int b_next = (k_next >> 4) + blk_t;
        if (b_next < nb) {
          g_next = dev_load_elastic_code<GFMT>(gc_row, b_next, g_aligned);
          u_next = dev_load_elastic_code<UFMT>(uc_row, b_next, u_aligned);
        }
      }

      if (warp_active) {
        const int m_off = warp_m * 16;
        const int n_off = warp_n * 16;
#pragma unroll
        for (int ks = 0; ks < kBK; ks += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, TcElem, wmma::row_major> a_frag;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, TcElem, wmma::col_major> b_frag;
          wmma::load_matrix_sync(a_frag, reinterpret_cast<const TcElem*>(&s_x[m_off][ks]), kLD);
          wmma::load_matrix_sync(b_frag, reinterpret_cast<const TcElem*>(&s_g.w[n_off][ks]), kLD);
          wmma::mma_sync(acc_g, a_frag, b_frag, acc_g);
          wmma::load_matrix_sync(b_frag, reinterpret_cast<const TcElem*>(&s_u.w[n_off][ks]), kLD);
          wmma::mma_sync(acc_u, a_frag, b_frag, acc_u);
        }
      }
      g_cur = g_next;
      u_cur = u_next;
      __syncthreads();
    }

    if (warp_active) {
      const int m_warp = warp_m * 16;
      const int n_warp = n_base + warp_n * 16;
      wmma::store_matrix_sync(&s_g.out[warp][0][0], acc_g, 16, wmma::mem_row_major);
      wmma::store_matrix_sync(&s_u.out[warp][0][0], acc_u, 16, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int idx = lane; idx < 256; idx += 32) {
        const int r_local = idx >> 4;
        const int c_local = idx & 15;
        const int r = m_warp + r_local;
        const int n = n_warp + c_local;
        if (r < tile_m && n < ff_e) {
          const float gv = s_g.out[warp][r_local][c_local] * gf;
          const float uv = s_u.out[warp][r_local][c_local] * uf;
          act_out[static_cast<std::size_t>(s_tk[r]) * ff_e + n] = dev_silu(gv) * uv;
        }
      }
    }
    if (off + kBM < end) {
      __syncthreads();
    }
  }
#else
  (void)gate_codes;
  (void)gate_scales;
  (void)gate_scale2;
  (void)gate_code_stride;
  (void)gate_scale_stride;
  (void)up_codes;
  (void)up_scales;
  (void)up_scale2;
  (void)up_code_stride;
  (void)up_scale_stride;
  (void)expert_offsets;
  (void)sorted_tk;
  (void)x;
  (void)act_out;
  (void)top_k;
  (void)expert_count;
  (void)ff_e;
  (void)hidden;
#endif
}

template <int DFMT>
__global__ __launch_bounds__(128) void elastic_moe_down_grouped_tc_kernel(
    const std::uint8_t* __restrict__ down_codes, const std::uint8_t* __restrict__ down_scales,
    const float* __restrict__ down_scale2, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* __restrict__ expert_offsets, const std::int32_t* __restrict__ sorted_tk,
    const float* __restrict__ act_in, float* __restrict__ down_out, int expert_count, int hidden, int ff_e) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#if __CUDA_ARCH__ >= 800
  using TcElem = __nv_bfloat16;
#else
  using TcElem = __half;
#endif
  constexpr int kBM = 32;
  constexpr int kBN = 32;
  constexpr int kBK = 64;
  constexpr int kLD = 72;

  const int e = blockIdx.y;
  const int n_base = blockIdx.x * kBN;
  if (e >= expert_count || n_base >= hidden) return;

  const int begin = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (begin >= end) return;

  __shared__ __align__(16) std::uint16_t s_x[kBM][kLD];
  __shared__ TcMoeTileSmem s_d;
  __shared__ int s_tk[kBM];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;

  const int row_t = tid >> 2;
  const int blk_t = tid & 3;
  const int col_t = blk_t << 4;
  const bool x_vec4_ok = ((reinterpret_cast<std::uintptr_t>(act_in) & 15u) == 0u);

  const int w_n = n_base + row_t;
  const bool w_valid = (w_n < hidden);

  const std::uint8_t* dc = down_codes + static_cast<std::size_t>(e) * down_code_stride;
  const std::uint8_t* ds = down_scales + static_cast<std::size_t>(e) * down_scale_stride;
  const float df = down_scale2[e];

  const int nb = ff_e >> 4;
  constexpr std::size_t d_align_mask = (DFMT == 0) ? 7u : 3u;
  const bool d_aligned = ((reinterpret_cast<std::uintptr_t>(dc) & d_align_mask) == 0u);
  const bool ds_aligned8 = ((nb & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(ds) & 7u) == 0u);
  const std::size_t d_row_bytes =
      (DFMT == 0) ? static_cast<std::size_t>(ff_e >> 1)
                  : ((DFMT == 1) ? ((static_cast<std::size_t>(ff_e) * 3ull) >> 3)
                                 : static_cast<std::size_t>(ff_e >> 2));
  const std::uint8_t* dc_row = w_valid ? (dc + static_cast<std::size_t>(w_n) * d_row_bytes) : nullptr;
  const std::uint8_t* ds_row = w_valid ? (ds + static_cast<std::size_t>(w_n) * nb) : nullptr;

  using namespace nvcuda;
  for (int off = begin; off < end; off += kBM) {
    const int tile_m = min(kBM, end - off);
    const bool has_m1 = (tile_m > 16);
    const bool warp_active = (warp_m == 0) || has_m1;

    if (tid < tile_m) {
      s_tk[tid] = sorted_tk[off + tid];
    }

    std::uint32_t d_sc_lo = 0u, d_sc_hi = 0u;
    ElasticCodePack d_cur{0u, 0u};
    if (w_valid) {
      dev_load_scale_pack8(ds_row, 0, blk_t, nb, ds_aligned8, d_sc_lo, d_sc_hi);
      if (blk_t < nb) {
        d_cur = dev_load_elastic_code<DFMT>(dc_row, blk_t, d_aligned);
      }
    }
    __syncthreads();

    const float* a_row = (row_t < tile_m) ? (act_in + static_cast<std::size_t>(s_tk[row_t]) * ff_e + col_t) : nullptr;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    if (warp_active) {
      wmma::fill_fragment(acc, 0.0f);
    }

    for (int k0 = 0; k0 < ff_e; k0 += kBK) {
      const int sc_iter = (k0 & 511) >> 6;
      const int sc_src_lane = (lane & ~3) | (sc_iter >> 1);
      const std::uint32_t d_sc_word = __shfl_sync(0xffffffffu, (sc_iter & 1) ? d_sc_hi : d_sc_lo, sc_src_lane);
      const std::uint8_t d_sc_byte = static_cast<std::uint8_t>((d_sc_word >> (blk_t << 3)) & 0xffu);

      const int b = (k0 >> 4) + blk_t;
      if (w_valid && b < nb) {
        dev_unpack_elastic_block16_to_smem_bf16<DFMT>(d_cur, d_sc_byte, &s_d.w[row_t][col_t]);
      } else {
        dev_zero_smem_bf16_8(&s_d.w[row_t][col_t]);
        dev_zero_smem_bf16_8(&s_d.w[row_t][col_t + 8]);
      }

      const int k_pos = k0 + col_t;
      if (row_t < tile_m && k_pos < ff_e) {
        dev_load_f32x8_to_smem_bf16(a_row + k0, x_vec4_ok, &s_x[row_t][col_t]);
        dev_load_f32x8_to_smem_bf16(a_row + k0 + 8, x_vec4_ok, &s_x[row_t][col_t + 8]);
      } else if (row_t < 16 || has_m1) {
        dev_zero_smem_bf16_8(&s_x[row_t][col_t]);
        dev_zero_smem_bf16_8(&s_x[row_t][col_t + 8]);
      }
      __syncthreads();

      const int k_next = k0 + kBK;
      ElasticCodePack d_next{0u, 0u};
      if (k_next < ff_e && w_valid) {
        if ((k_next & 511) == 0) {
          dev_load_scale_pack8(ds_row, k_next >> 4, blk_t, nb, ds_aligned8, d_sc_lo, d_sc_hi);
        }
        const int b_next = (k_next >> 4) + blk_t;
        if (b_next < nb) {
          d_next = dev_load_elastic_code<DFMT>(dc_row, b_next, d_aligned);
        }
      }

      if (warp_active) {
        const int m_off = warp_m * 16;
        const int n_off = warp_n * 16;
#pragma unroll
        for (int ks = 0; ks < kBK; ks += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, TcElem, wmma::row_major> a_frag;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, TcElem, wmma::col_major> b_frag;
          wmma::load_matrix_sync(a_frag, reinterpret_cast<const TcElem*>(&s_x[m_off][ks]), kLD);
          wmma::load_matrix_sync(b_frag, reinterpret_cast<const TcElem*>(&s_d.w[n_off][ks]), kLD);
          wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
      }
      d_cur = d_next;
      __syncthreads();
    }

    if (warp_active) {
      const int m_warp = warp_m * 16;
      const int n_warp = n_base + warp_n * 16;
      wmma::store_matrix_sync(&s_d.out[warp][0][0], acc, 16, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int idx = lane; idx < 256; idx += 32) {
        const int r_local = idx >> 4;
        const int c_local = idx & 15;
        const int r = m_warp + r_local;
        const int n = n_warp + c_local;
        if (r < tile_m && n < hidden) {
          down_out[static_cast<std::size_t>(s_tk[r]) * hidden + n] = s_d.out[warp][r_local][c_local] * df;
        }
      }
    }
    if (off + kBM < end) {
      __syncthreads();
    }
  }
#else
  (void)down_codes;
  (void)down_scales;
  (void)down_scale2;
  (void)down_code_stride;
  (void)down_scale_stride;
  (void)expert_offsets;
  (void)sorted_tk;
  (void)act_in;
  (void)down_out;
  (void)expert_count;
  (void)hidden;
  (void)ff_e;
#endif
}

template <typename KernelFn>
void prefer_max_shared_once(KernelFn fn) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  static std::atomic<std::uint64_t> done_mask{0ull};
  const std::uint64_t bit = 1ull << static_cast<unsigned>(dev);
  if ((done_mask.load(std::memory_order_relaxed) & bit) == 0ull) {
    cudaFuncSetAttribute(reinterpret_cast<const void*>(fn), cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
    done_mask.fetch_or(bit, std::memory_order_relaxed);
  }
}

bool active_device_supports_bf16_wmma() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> cached_sm_major[64];
  int major = cached_sm_major[dev].load(std::memory_order_relaxed);
  if (major == 0) {
    int attr = 0;
    if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    major = attr;
    cached_sm_major[dev].store(major, std::memory_order_relaxed);
  }
  return major >= 7;
}

__global__ void moe_weighted_reduce_topk_kernel(const std::int32_t* __restrict__ expert_ids,
                                                const float* __restrict__ expert_weights,
                                                const float* __restrict__ down_out, float* __restrict__ out, int m,
                                                int top_k, int expert_count, int hidden) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (t >= m || n >= hidden) return;

  const std::int32_t* exp_t = expert_ids + static_cast<std::size_t>(t) * top_k;
  const float* w_t = expert_weights + static_cast<std::size_t>(t) * top_k;
  const float* d_t = down_out + static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k) * hidden;
  float total = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int e = exp_t[k];
    if (e < 0 || e >= expert_count) continue;
    total += w_t[k] * d_t[static_cast<std::size_t>(k) * hidden + n];
  }
  out[static_cast<std::size_t>(t) * hidden + n] = total;
}

// ============================================================================
// Hyper-Connections & PLE kernels (single-token and batched prefill)
// ============================================================================

__global__ void hc_init_repeat_batched_kernel(const float* __restrict__ emb, float* __restrict__ res_hc, int m, int hc,
                                              int hidden) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  const int hc_dim = hc * hidden;
  if (t >= m || idx >= hc_dim) return;
  res_hc[static_cast<std::size_t>(t) * hc_dim + idx] = emb[static_cast<std::size_t>(t) * hidden + (idx % hidden)];
}

__global__ void grouped_rmsnorm_batched_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                               float* __restrict__ out, int m, int groups, int group_dim, float eps) {
  const int g = blockIdx.x;
  const int t = blockIdx.y;
  if (t >= m || g >= groups) return;
  const float* xg = x + (static_cast<std::size_t>(t) * groups + g) * group_dim;
  const float* wg = w + static_cast<std::size_t>(g) * group_dim;
  float* og = out + (static_cast<std::size_t>(t) * groups + g) * group_dim;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < group_dim; i += blockDim.x) ss += xg[i] * xg[i];
  const float total = block_sum_256(ss);
  const float inv = rsqrtf(total / static_cast<float>(group_dim) + eps);
  for (int i = threadIdx.x; i < group_dim; i += blockDim.x) og[i] = xg[i] * inv * wg[i];
}

__global__ void hc_silu_scale_kernel(float* __restrict__ lo, int n, float inv_hc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) lo[i] = dev_silu(lo[i] * inv_hc);
}

__global__ void hc_gate_collapse_batched_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                                float* __restrict__ mixed, int m, int hc, int hidden) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (t >= m || i >= hidden) return;
  const std::size_t base = static_cast<std::size_t>(t) * static_cast<std::size_t>(hc) * hidden;
  float acc = 0.0f;
  for (int c = 0; c < hc; ++c) {
    const std::size_t idx = base + static_cast<std::size_t>(c) * hidden + i;
    acc += xn[idx] * dev_sigmoid(gate[idx]);
  }
  mixed[static_cast<std::size_t>(t) * hidden + i] = acc / static_cast<float>(hc);
}

__global__ void hc_combine_batched_kernel(const float* __restrict__ res, const float* __restrict__ blk,
                                          const float* __restrict__ inject, float* __restrict__ out, int m, int hc,
                                          int hidden) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  const int hc_dim = hc * hidden;
  if (t >= m || idx >= hc_dim) return;
  const int c = idx / hidden;
  const int i = idx - c * hidden;
  const float w = 2.0f * dev_sigmoid(inject[static_cast<std::size_t>(t) * hc + c] / static_cast<float>(hc));
  const std::size_t off = static_cast<std::size_t>(t) * hc_dim + idx;
  out[off] = res[off] + blk[static_cast<std::size_t>(t) * hidden + i] * w;
}

__global__ void ple_gate_value_batched_kernel(const float* __restrict__ key, const float* __restrict__ query,
                                              const float* __restrict__ value, float* __restrict__ gated, int m, int hc,
                                              int hidden) {
  const int c = blockIdx.x;
  const int t = blockIdx.y;
  if (t >= m || c >= hc) return;
  const float* kc = key + (static_cast<std::size_t>(t) * hc + c) * hidden;
  const float* qc = query + (static_cast<std::size_t>(t) * hc + c) * hidden;
  const float* vt = value + static_cast<std::size_t>(t) * hidden;
  float* gc = gated + (static_cast<std::size_t>(t) * hc + c) * hidden;
  float dot = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) dot += kc[i] * qc[i];
  const float s = block_sum_256(dot) * rsqrtf(static_cast<float>(hidden));
  const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
  const float sgn = (s > 0.0f) ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
  const float g = dev_sigmoid(sgn * mag);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) gc[i] = vt[i] * g;
}

__global__ void ple_conv_residual_prefill_kernel(const float* __restrict__ hidden_in, const float* __restrict__ gated,
                                                 const float* __restrict__ normed, const float* __restrict__ w_conv1d,
                                                 float* __restrict__ conv_state, float* __restrict__ hidden_out, int m,
                                                 int hc_dim, int kern, int dil, int hist) {
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= hc_dim || m <= 0) return;
  const float* wc = w_conv1d + static_cast<std::size_t>(ch) * kern;
  for (int t = 0; t < m; ++t) {
    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
      const int u = hist + t - (kern - 1 - k) * dil;
      const float xval = (u < hist) ? conv_state[static_cast<std::size_t>(u) * hc_dim + ch]
                                    : normed[static_cast<std::size_t>(u - hist) * hc_dim + ch];
      acc += wc[k] * xval;
    }
    const std::size_t off = static_cast<std::size_t>(t) * hc_dim + ch;
    hidden_out[off] = hidden_in[off] + gated[off] + dev_silu(acc);
  }
  if (hist > 0) {
    // Advance history by `m` columns in ascending order (src = col + m > col, no overwrite hazard).
    for (int col = 0; col < hist; ++col) {
      const int src = col + m;
      conv_state[static_cast<std::size_t>(col) * hc_dim + ch] =
          (src < hist) ? conv_state[static_cast<std::size_t>(src) * hc_dim + ch]
                       : normed[static_cast<std::size_t>(src - hist) * hc_dim + ch];
    }
  }
}

// ============================================================================
// Gated DeltaNet (sigmoid output gate) kernels
// ============================================================================

__global__ void gdn_conv1d_silu_prefill_kernel(const float* __restrict__ x_seq, const float* __restrict__ w_conv,
                                               float* __restrict__ conv_state, float* __restrict__ out_seq, int m,
                                               int conv_dim, int kern) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim || m <= 0) return;
  float* st = conv_state + static_cast<std::size_t>(c) * kern;
  const float* w = w_conv + static_cast<std::size_t>(c) * kern;
  if (kern <= 8) {
    float reg[8];
    float wreg[8];
    for (int k = 0; k < kern; ++k) {
      reg[k] = st[k];
      wreg[k] = w[k];
    }
    for (int t = 0; t < m; ++t) {
      for (int k = 0; k + 1 < kern; ++k) reg[k] = reg[k + 1];
      reg[kern - 1] = x_seq[static_cast<std::size_t>(t) * conv_dim + c];
      float acc = 0.0f;
      for (int k = 0; k < kern; ++k) acc += reg[k] * wreg[k];
      out_seq[static_cast<std::size_t>(t) * conv_dim + c] = dev_silu(acc);
    }
    for (int k = 0; k < kern; ++k) st[k] = reg[k];
  } else {
    for (int t = 0; t < m; ++t) {
      for (int k = 0; k + 1 < kern; ++k) st[k] = st[k + 1];
      st[kern - 1] = x_seq[static_cast<std::size_t>(t) * conv_dim + c];
      float acc = 0.0f;
      for (int k = 0; k < kern; ++k) acc += st[k] * w[k];
      out_seq[static_cast<std::size_t>(t) * conv_dim + c] = dev_silu(acc);
    }
  }
}

// Zero-copy dil-stream dilated PLE conv1d ring kernels (decode m==1 touches ONLY 1 stream & writes 1 row instead of 9).
__global__ void ple_conv_residual_ring_step_kernel(const float* __restrict__ hidden_in,
                                                   const float* __restrict__ gated, const float* __restrict__ normed,
                                                   const float* __restrict__ w_conv1d,
                                                   float* __restrict__ conv_ring, float* __restrict__ hidden_out,
                                                   int hc_dim, int kern, int dil, std::int64_t ring_pos) {
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= hc_dim) return;
  const int ring_len = kern - 1;
  const float* wc = w_conv1d + static_cast<std::size_t>(ch) * kern;
  const float cur_x = normed[ch];
  float acc = 0.0f;
  if (ring_len > 0 && dil > 0) {
    const int s = static_cast<int>(ring_pos % dil);
    const std::int64_t u = ring_pos / dil;
    const int base_slot = static_cast<int>(u % ring_len);
    const int stream_base = s * ring_len;
    for (int k = 0; k < ring_len; ++k) {
      int slot = base_slot + k;
      if (slot >= ring_len) slot -= ring_len;
      acc += wc[k] * conv_ring[static_cast<std::size_t>(stream_base + slot) * hc_dim + ch];
    }
    acc += wc[ring_len] * cur_x;
    conv_ring[static_cast<std::size_t>(stream_base + base_slot) * hc_dim + ch] = cur_x;
  } else {
    acc = wc[0] * cur_x;
  }
  hidden_out[ch] = hidden_in[ch] + gated[ch] + dev_silu(acc);
}

__global__ void ple_conv_residual_ring_prefill_2d_kernel(const float* __restrict__ hidden_in,
                                                         const float* __restrict__ gated,
                                                         const float* __restrict__ normed,
                                                         const float* __restrict__ w_conv1d,
                                                         const float* __restrict__ conv_ring_in,
                                                         float* __restrict__ hidden_out, int m, int hc_dim, int kern,
                                                         int dil, std::int64_t ring_pos) {
  constexpr int kTileT = 16;
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= hc_dim || m <= 0) return;
  const int ring_len = kern - 1;
  const float* wc = w_conv1d + static_cast<std::size_t>(ch) * kern;
  const int stride_t = static_cast<int>(gridDim.y) * kTileT;
  for (int t0 = static_cast<int>(blockIdx.y) * kTileT; t0 < m; t0 += stride_t) {
    const int t_end = min(m, t0 + kTileT);
    for (int t = t0; t < t_end; ++t) {
      const std::int64_t T = ring_pos + t;
      float acc = 0.0f;
      for (int k = 0; k < kern; ++k) {
        const std::int64_t T_k = T - static_cast<std::int64_t>(kern - 1 - k) * dil;
        float xval = 0.0f;
        if (T_k >= ring_pos) {
          xval = normed[static_cast<std::size_t>(T_k - ring_pos) * hc_dim + ch];
        } else if (T_k >= 0 && ring_len > 0 && dil > 0) {
          const int s = static_cast<int>(T_k % dil);
          const int slot = static_cast<int>((T_k / dil) % ring_len);
          xval = conv_ring_in[static_cast<std::size_t>(s * ring_len + slot) * hc_dim + ch];
        }
        acc += wc[k] * xval;
      }
      const std::size_t off = static_cast<std::size_t>(t) * hc_dim + ch;
      hidden_out[off] = hidden_in[off] + gated[off] + dev_silu(acc);
    }
  }
}

__global__ void ple_conv_residual_ring_update_kernel(const float* __restrict__ normed, float* __restrict__ conv_ring,
                                                     int m, int hc_dim, int kern, int dil, std::int64_t ring_pos) {
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  const int ring_len = kern - 1;
  const int hist = ring_len * dil;
  if (ch >= hc_dim || m <= 0 || hist <= 0) return;
  const int n_up = min(m, hist);
  const int t_start = m - n_up;
  for (int t = t_start; t < m; ++t) {
    const std::int64_t T = ring_pos + t;
    const int s = static_cast<int>(T % dil);
    const int slot = static_cast<int>((T / dil) % ring_len);
    conv_ring[static_cast<std::size_t>(s * ring_len + slot) * hc_dim + ch] =
        normed[static_cast<std::size_t>(t) * hc_dim + ch];
  }
}

// Coalesced channel-major (kern-1)-tap zero-copy GDN conv1d ring kernels.
// Layout inside existing [kern, conv_dim] buffer:
//   rows [0 .. kern-2] = coalesced tap rows [ring_len, conv_dim];
//   word 0 of row (kern-1) = device-resident int ring_head in [0, ring_len).
__global__ void gdn_conv1d_silu_ring_step_kernel(const float* __restrict__ x_in, const float* __restrict__ w_conv,
                                                 float* __restrict__ conv_ring, float* __restrict__ out, int conv_dim,
                                                 int kern) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  const int ring_len = kern - 1;
  const float* w = w_conv + static_cast<std::size_t>(c) * kern;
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

__global__ void gdn_conv1d_silu_ring_prefill_2d_kernel(const float* __restrict__ x_seq,
                                                       const float* __restrict__ w_conv,
                                                       const float* __restrict__ conv_ring_in,
                                                       float* __restrict__ out_seq, int m, int conv_dim, int kern) {
  constexpr int kTileT = 16;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim || m <= 0) return;
  const int ring_len = kern - 1;
  const int head =
      (ring_len > 0)
          ? reinterpret_cast<const int*>(conv_ring_in + static_cast<std::size_t>(ring_len) * conv_dim)[c]
          : 0;
  float wreg[8]{};
  const float* w = w_conv + static_cast<std::size_t>(c) * kern;
  for (int k = 0; k < kern; ++k) wreg[k] = w[k];
  const int stride_t = static_cast<int>(gridDim.y) * kTileT;
  for (int t0 = static_cast<int>(blockIdx.y) * kTileT; t0 < m; t0 += stride_t) {
    const int t_end = min(m, t0 + kTileT);
    float st[8]{};
    for (int k = 1; k < kern; ++k) {
      const int src_t = t0 - kern + k;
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
      for (int k = 0; k < kern - 1; ++k) st[k] = st[k + 1];
      st[kern - 1] = x_seq[static_cast<std::size_t>(t) * conv_dim + c];
      float acc = 0.0f;
      for (int k = 0; k < kern; ++k) acc += st[k] * wreg[k];
      out_seq[static_cast<std::size_t>(t) * conv_dim + c] = dev_silu(acc);
    }
  }
}

__global__ void gdn_conv1d_silu_ring_update_kernel(const float* __restrict__ x_seq, float* __restrict__ conv_ring,
                                                   int m, int conv_dim, int kern) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int ring_len = kern - 1;
  if (c >= conv_dim || m <= 0 || ring_len <= 0) return;
  int* hp = reinterpret_cast<int*>(conv_ring + static_cast<std::size_t>(ring_len) * conv_dim) + c;
  const int head = *hp;
  const int n_up = min(m, ring_len);
  const int t_start = m - n_up;
  for (int t = t_start; t < m; ++t) {
    const int slot = (head + t) % ring_len;
    conv_ring[static_cast<std::size_t>(slot) * conv_dim + c] = x_seq[static_cast<std::size_t>(t) * conv_dim + c];
  }
  *hp = (head + m) % ring_len;
}

__global__ void gdn_l2_norm_heads_prefill_kernel(float* __restrict__ conv_tmp, int m, int conv_dim, int num_qk_heads,
                                                 int head_dim, float eps, bool rsqrt_add_eps) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  if (t >= m || h >= num_qk_heads) return;
  float* hp = conv_tmp + static_cast<std::size_t>(t) * conv_dim + static_cast<std::size_t>(h) * head_dim;
  float ss = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) ss += hp[d] * hp[d];
  const float sum_sq = block_sum_256(ss);
  const float inv = rsqrt_add_eps ? rsqrtf(sum_sq + eps) : (1.0f / fmaxf(sqrtf(sum_sq), eps));
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) hp[d] *= inv;
}

// One block per v_head. Thread j owns column j of S[head_dim, head_dim], looping t=0..m-1 sequentially.
// When `kUseSmemState == true`, caches the full [head_dim, head_dim] recurrent state in opt-in dynamic SMEM
// across all `m` tokens (1 coalesced global load + 1 coalesced global store per prefill chunk, 0 bank conflicts).
template <bool kUseSmemState>
__global__ void gdn_delta_sigmoid_prefill_kernel(const float* __restrict__ conv_out, const float* __restrict__ z_vdim,
                                                 const float* __restrict__ alpha, const float* __restrict__ beta_raw,
                                                 const float* __restrict__ dt_bias, const float* __restrict__ ssm_a_neg,
                                                 const float* __restrict__ ssm_norm_w, float rms_eps, int m,
                                                 int num_k_heads, int num_v_heads, int head_dim,
                                                 float* __restrict__ recurrent_state, float* __restrict__ out_vdim,
                                                 bool repeat_interleave) {
  const int vh = blockIdx.x;
  const int j = threadIdx.x;
  const int k_dim_total = num_k_heads * head_dim;
  const int v_dim_total = num_v_heads * head_dim;
  const int conv_dim = 2 * k_dim_total + v_dim_total;
  // HF Qwen4-MoE tiles Q/K heads via repeat_interleave (vh / (num_v_heads / num_k_heads));
  // legacy GGUF qwen4exp uses ggml_repeat_4d modulo tiling (vh % num_k_heads).
  const int group_size = max(1, num_v_heads / num_k_heads);
  const int kh = repeat_interleave ? (vh / group_size) : (vh % num_k_heads);
  const std::size_t state_elems = static_cast<std::size_t>(head_dim) * static_cast<std::size_t>(head_dim);
  float* g_state = recurrent_state + static_cast<std::size_t>(vh) * state_elems;
  const float dt_b = dt_bias[vh];
  const float a_neg = ssm_a_neg[vh];
  const float q_scale = rsqrtf(static_cast<float>(head_dim));

  extern __shared__ float smem[];
  float* s_state = smem;  // [head_dim * head_dim] when kUseSmemState
  const std::size_t vec_off = kUseSmemState ? state_elems : 0u;
  float* sq = smem + vec_off;                   // [head_dim]
  float* sk = smem + vec_off + head_dim;        // [head_dim]
  float* sraw = smem + vec_off + 2 * head_dim;  // [head_dim]

  float* state = kUseSmemState ? s_state : g_state;
  if constexpr (kUseSmemState) {
    for (std::size_t idx = threadIdx.x; idx < state_elems; idx += blockDim.x) {
      s_state[idx] = g_state[idx];
    }
    __syncthreads();
  }

  for (int t = 0; t < m; ++t) {
    const float* conv_t = conv_out + static_cast<std::size_t>(t) * conv_dim;
    const float* qh = conv_t + static_cast<std::size_t>(kh) * head_dim;
    const float* khp = conv_t + static_cast<std::size_t>(k_dim_total) + static_cast<std::size_t>(kh) * head_dim;
    const float* vhp = conv_t + static_cast<std::size_t>(2 * k_dim_total) + static_cast<std::size_t>(vh) * head_dim;
    const float* zhp = z_vdim + static_cast<std::size_t>(t) * v_dim_total + static_cast<std::size_t>(vh) * head_dim;

    const float decay = expf(dev_softplus(alpha[static_cast<std::size_t>(t) * num_v_heads + vh] + dt_b) * a_neg);
    const float beta = dev_sigmoid(beta_raw[static_cast<std::size_t>(t) * num_v_heads + vh]);

    if (j < head_dim) {
      sq[j] = qh[j] * q_scale;
      sk[j] = khp[j];
    }
    __syncthreads();

    float raw_j = 0.0f;
    if (j < head_dim) {
      float kv_mem = 0.0f;
#pragma unroll 4
      for (int i = 0; i < head_dim; ++i) {
        const float s_dec = state[i * head_dim + j] * decay;
        state[i * head_dim + j] = s_dec;
        kv_mem += s_dec * sk[i];
      }
      const float delta = (vhp[j] - kv_mem) * beta;
      float o = 0.0f;
#pragma unroll 4
      for (int i = 0; i < head_dim; ++i) {
        const float ns = state[i * head_dim + j] + sk[i] * delta;
        state[i * head_dim + j] = ns;
        o += ns * sq[i];
      }
      raw_j = o;
      sraw[j] = raw_j;
    }
    __syncthreads();

    // RMSNorm over head_dim + sigmoid(z) output gate
    const float ss = (j < head_dim) ? (raw_j * raw_j) : 0.0f;
    const float total = block_sum_256(ss);
    const float inv_rms = rsqrtf(total / static_cast<float>(head_dim) + rms_eps);
    if (j < head_dim) {
      out_vdim[static_cast<std::size_t>(t) * v_dim_total + static_cast<std::size_t>(vh) * head_dim + j] =
          (sraw[j] * inv_rms * ssm_norm_w[j]) * dev_sigmoid(zhp[j]);
    }
    __syncthreads();
  }

  if constexpr (kUseSmemState) {
    for (std::size_t idx = threadIdx.x; idx < state_elems; idx += blockDim.x) {
      g_state[idx] = s_state[idx];
    }
  }
}

// ============================================================================
// L2-striped BF16 Tensor Core (m16n8k16) WY GDN prefill (sm_80+, head_dim=128, H_v = 2*H_k)
// Reads/writes recurrent_state in-place in [vh][k][v] layout so decode/tail/snapshots stay bit-compatible.
// ============================================================================
constexpr int kGdnTcD = 128;
constexpr int kGdnTcBT = 64;
constexpr int kGdnTcStripeTokens = 1024;  // 16 chunks L2-resident macro-stripe
constexpr int kGdnTcVTile = 32;
constexpr int kGdnTcThreads = 256;
constexpr int kGdnTcQkGroup = 2;
constexpr int kGdnTcPadD = kGdnTcD + 8;      // 136 bf16 (272 B, 16-byte aligned, bank-conflict free)
constexpr int kGdnTcPadA = kGdnTcBT + 8;     // 72 bf16 (144 B)
constexpr int kGdnTcPadV = kGdnTcVTile + 8;  // 40 bf16 (80 B)

struct GdnTcChunkBuffers {
  __nv_bfloat16* qn;   // [C][H_k][64][128]
  __nv_bfloat16* kn;   // [C][H_k][64][128]
  __nv_bfloat16* U;    // [C][H_v][64][128]
  __nv_bfloat16* W;    // [C][H_v][64][128]
  __nv_bfloat16* aqk;  // [C][H_v][64][64]
  float* eg;           // [C][H_v][64]
  float* ekd;          // [C][H_v][64]
  float* dlast;        // [C][H_v]
};

struct GdnTcPrepareSmem {
  static constexpr int kKsBytes = kGdnTcBT * kGdnTcPadD * sizeof(__nv_bfloat16);
  static constexpr int kQsBytes = kGdnTcBT * kGdnTcPadD * sizeof(__nv_bfloat16);
  static constexpr int kKkLowBytes = (kGdnTcBT * (kGdnTcBT - 1) / 2) * sizeof(float);
  static constexpr int kOffKs = 0;
  static constexpr int kOffQs = kOffKs + kKsBytes;
  static constexpr int kOffKkLow = kOffQs + kQsBytes;
  static constexpr int kOffG = kOffKkLow + kKkLowBytes;
  static constexpr int kOffBt = kOffG + kGdnTcQkGroup * kGdnTcBT * sizeof(float);
  static constexpr int kOffBtEg = kOffBt + kGdnTcQkGroup * kGdnTcBT * sizeof(float);
  static constexpr int kTotalBytes = kOffBtEg + kGdnTcQkGroup * kGdnTcBT * sizeof(float);  // 44416 B
};

struct GdnTcScanSmem {
  static constexpr int kSBytes = kGdnTcVTile * kGdnTcPadD * sizeof(__nv_bfloat16);
  static constexpr int kBufBytes = kGdnTcBT * kGdnTcPadD * sizeof(__nv_bfloat16);
  static constexpr int kABytes = kGdnTcBT * kGdnTcPadA * sizeof(__nv_bfloat16);
  static constexpr int kVnBytes = kGdnTcBT * kGdnTcPadV * sizeof(__nv_bfloat16);
  static constexpr int kOffS = 0;
  static constexpr int kOffBuf0 = kOffS + kSBytes;
  static constexpr int kOffBuf1 = kOffBuf0 + kBufBytes;
  static constexpr int kOffA = kOffBuf1 + kBufBytes;
  static constexpr int kOffVn = kOffA + kABytes;
  static constexpr int kOffVnDec = kOffVn + kVnBytes;
  static constexpr int kOffEg = kOffVnDec + kVnBytes;
  static constexpr int kOffEkd = kOffEg + kGdnTcBT * sizeof(float);
  static constexpr int kTotalBytes = kOffEkd + kGdnTcBT * sizeof(float);  // 63488 B
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned gdn_tc_smem_addr(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void gdn_tc_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                                   unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void gdn_tc_ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                                     unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void gdn_tc_mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                                unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void gdn_tc_cp_async_16(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(gdn_tc_smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void gdn_tc_cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void gdn_tc_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}
__device__ __forceinline__ std::uint32_t gdn_tc_pack_bf2(float lo, float hi) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&p);
}
__device__ __forceinline__ float2 gdn_tc_unpack_bf2(std::uint32_t u) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}
__device__ __forceinline__ int gdn_tc_tri_idx(int r, int j) { return ((r * (r - 1)) >> 1) + j; }

__device__ __forceinline__ void gdn_tc_cp_tile_64x128(__nv_bfloat16* dst, const __nv_bfloat16* __restrict__ src,
                                                      int tid) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * kGdnTcThreads;
    const int r = idx >> 4;
    const int c8 = (idx & 15) << 3;
    gdn_tc_cp_async_16(dst + r * kGdnTcPadD + c8, src + r * kGdnTcD + c8);
  }
}
__device__ __forceinline__ void gdn_tc_cp_tile_64x64(__nv_bfloat16* dst, const __nv_bfloat16* __restrict__ src,
                                                     int tid) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tid + i * kGdnTcThreads;
    const int r = idx >> 3;
    const int c8 = (idx & 7) << 3;
    gdn_tc_cp_async_16(dst + r * kGdnTcPadA + c8, src + r * kGdnTcBT + c8);
  }
}
#endif  // __CUDA_ARCH__ >= 800

__global__ void __launch_bounds__(kGdnTcThreads, 2)
    gdn_tc_chunk_prepare_kernel(const float* __restrict__ conv_out, const float* __restrict__ alpha,
                                const float* __restrict__ beta_raw, const float* __restrict__ dt_bias,
                                const float* __restrict__ ssm_a_neg, int num_k_heads, int num_v_heads,
                                bool repeat_interleave, GdnTcChunkBuffers ws) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* const Ks = reinterpret_cast<__nv_bfloat16*>(smem_raw + GdnTcPrepareSmem::kOffKs);
  auto* const Qs = reinterpret_cast<__nv_bfloat16*>(smem_raw + GdnTcPrepareSmem::kOffQs);
  auto* const L = reinterpret_cast<float*>(smem_raw + GdnTcPrepareSmem::kOffQs);
  auto* const KkLow = reinterpret_cast<float*>(smem_raw + GdnTcPrepareSmem::kOffKkLow);
  auto* const G_all = reinterpret_cast<float*>(smem_raw + GdnTcPrepareSmem::kOffG);
  auto* const Bt_all = reinterpret_cast<float*>(smem_raw + GdnTcPrepareSmem::kOffBt);
  auto* const BE_all = reinterpret_cast<float*>(smem_raw + GdnTcPrepareSmem::kOffBtEg);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int chunk = blockIdx.x;
  const int qh = blockIdx.y;
  const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kGdnTcBT;
  const std::int64_t k_dim_total = static_cast<std::int64_t>(num_k_heads) * kGdnTcD;
  const std::int64_t v_dim_total = static_cast<std::int64_t>(num_v_heads) * kGdnTcD;
  const std::int64_t conv_dim = 2 * k_dim_total + v_dim_total;

  __nv_bfloat16* const kn_dst = ws.kn + (static_cast<std::int64_t>(chunk) * num_k_heads + qh) * (kGdnTcBT * kGdnTcD);
  __nv_bfloat16* const qn_dst = ws.qn + (static_cast<std::int64_t>(chunk) * num_k_heads + qh) * (kGdnTcBT * kGdnTcD);

  // Load already L2-normalized FP32 k (0..63) and q (64..127) and pack into BF16 tiles.
  const int d = lane * 4;
  for (int row = warp; row < 2 * kGdnTcBT; row += 8) {
    const bool is_q = row >= kGdnTcBT;
    const int r = is_q ? (row - kGdnTcBT) : row;
    const std::int64_t off = (t0 + r) * conv_dim + (is_q ? 0 : k_dim_total) + static_cast<std::int64_t>(qh) * kGdnTcD + d;
    const float4 fv = *reinterpret_cast<const float4*>(conv_out + off);
    const uint2 packed = make_uint2(gdn_tc_pack_bf2(fv.x, fv.y), gdn_tc_pack_bf2(fv.z, fv.w));
    *reinterpret_cast<uint2*>((is_q ? Qs : Ks) + r * kGdnTcPadD + d) = packed;
    *reinterpret_cast<uint2*>((is_q ? qn_dst : kn_dst) + r * kGdnTcD + d) = packed;
  }

  // Parallel prefix sums of log-decay G and beta for the 2 value heads mapped to qh.
  if (tid < kGdnTcQkGroup * kGdnTcBT) {
    const int gh = tid / kGdnTcBT;
    const int tt = tid % kGdnTcBT;
    const int h = repeat_interleave ? (qh * kGdnTcQkGroup + gh) : (gh * num_k_heads + qh);
    const std::int64_t th_off = (t0 + tt) * num_v_heads + h;
    Bt_all[tid] = dev_sigmoid(beta_raw[th_off]);
    float gv = dev_softplus(alpha[th_off] + dt_bias[h]) * ssm_a_neg[h];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float prev = __shfl_up_sync(0xffffffffu, gv, o);
      if (lane >= o) gv += prev;
    }
    G_all[tid] = gv;
  }
  __syncthreads();
  if (tid < kGdnTcQkGroup * kGdnTcBT) {
    const int gh = tid / kGdnTcBT;
    const int tt = tid % kGdnTcBT;
    if (tt >= 32) G_all[tid] += G_all[gh * kGdnTcBT + 31];
  }
  __syncthreads();
  if (tid < kGdnTcQkGroup * kGdnTcBT) {
    const int gh = tid / kGdnTcBT;
    const int tt = tid % kGdnTcBT;
    const int h = repeat_interleave ? (qh * kGdnTcQkGroup + gh) : (gh * num_k_heads + qh);
    const std::int64_t ch = static_cast<std::int64_t>(chunk) * num_v_heads + h;
    const float gv = G_all[tid];
    const float glast = G_all[gh * kGdnTcBT + (kGdnTcBT - 1)];
    const float eg = expf(gv);
    BE_all[tid] = Bt_all[tid] * eg;
    ws.eg[ch * kGdnTcBT + tt] = eg;
    ws.ekd[ch * kGdnTcBT + tt] = expf(glast - gv);
    if (tt == 0) ws.dlast[ch] = expf(glast);
  }

  // Compute K K^T and Q K^T via BF16 m16n8k16 MMA.
  {
    const int wt = warp >> 1;
    const int wc = warp & 1;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    float kk[4][4] = {};
    float qk[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < kGdnTcD / 16; ++ks) {
      const int a_row = wt * 16 + (lane & 15);
      const int a_col = ks * 16 + (lane >> 4) * 8;
      unsigned ak0, ak1, ak2, ak3, aq0, aq1, aq2, aq3;
      gdn_tc_ldmatrix_x4(ak0, ak1, ak2, ak3, gdn_tc_smem_addr(Ks + a_row * kGdnTcPadD + a_col));
      gdn_tc_ldmatrix_x4(aq0, aq1, aq2, aq3, gdn_tc_smem_addr(Qs + a_row * kGdnTcPadD + a_col));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int b_row = wc * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
        const int b_col = ks * 16 + ((lane >> 3) & 1) * 8;
        unsigned b0, b1, b2, b3;
        gdn_tc_ldmatrix_x4(b0, b1, b2, b3, gdn_tc_smem_addr(Ks + b_row * kGdnTcPadD + b_col));
        gdn_tc_mma_bf16(kk[2 * np][0], kk[2 * np][1], kk[2 * np][2], kk[2 * np][3], ak0, ak1, ak2, ak3, b0, b1);
        gdn_tc_mma_bf16(kk[2 * np + 1][0], kk[2 * np + 1][1], kk[2 * np + 1][2], kk[2 * np + 1][3], ak0, ak1, ak2, ak3,
                        b2, b3);
        gdn_tc_mma_bf16(qk[2 * np][0], qk[2 * np][1], qk[2 * np][2], qk[2 * np][3], aq0, aq1, aq2, aq3, b0, b1);
        gdn_tc_mma_bf16(qk[2 * np + 1][0], qk[2 * np + 1][1], qk[2 * np + 1][2], qk[2 * np + 1][3], aq0, aq1, aq2, aq3,
                        b2, b3);
      }
    }
    __syncthreads();

    const int r0 = wt * 16 + mg;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int j0 = wc * 32 + nt * 8 + 2 * mc;
      const int j1 = j0 + 1;
      if (r0 > j0) KkLow[gdn_tc_tri_idx(r0, j0)] = kk[nt][0];
      if (r0 > j1) KkLow[gdn_tc_tri_idx(r0, j1)] = kk[nt][1];
      if (r1 > j0) KkLow[gdn_tc_tri_idx(r1, j0)] = kk[nt][2];
      if (r1 > j1) KkLow[gdn_tc_tri_idx(r1, j1)] = kk[nt][3];
    }
#pragma unroll
    for (int gh = 0; gh < kGdnTcQkGroup; ++gh) {
      const int h = repeat_interleave ? (qh * kGdnTcQkGroup + gh) : (gh * num_k_heads + qh);
      const std::int64_t ch = static_cast<std::int64_t>(chunk) * num_v_heads + h;
      const float* const G = G_all + gh * kGdnTcBT;
      const float* const Bt = Bt_all + gh * kGdnTcBT;
      __nv_bfloat16* const aqk_dst = ws.aqk + ch * (kGdnTcBT * kGdnTcBT);
      const float gr0 = G[r0], gr1 = G[r1];
      const float br0 = Bt[r0], br1 = Bt[r1];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int j0 = wc * 32 + nt * 8 + 2 * mc;
        const int j1 = j0 + 1;
        const float gj0 = G[j0], gj1 = G[j1];
        const float d00 = (r0 >= j0) ? expf(gr0 - gj0) : 0.0f;
        const float d01 = (r0 >= j1) ? expf(gr0 - gj1) : 0.0f;
        const float d10 = (r1 >= j0) ? expf(gr1 - gj0) : 0.0f;
        const float d11 = (r1 >= j1) ? expf(gr1 - gj1) : 0.0f;
        if (gh == 0) {
          *reinterpret_cast<float2*>(L + r0 * kGdnTcBT + j0) =
              make_float2(r0 > j0 ? br0 * kk[nt][0] * d00 : 0.0f, r0 > j1 ? br0 * kk[nt][1] * d01 : 0.0f);
          *reinterpret_cast<float2*>(L + r1 * kGdnTcBT + j0) =
              make_float2(r1 > j0 ? br1 * kk[nt][2] * d10 : 0.0f, r1 > j1 ? br1 * kk[nt][3] * d11 : 0.0f);
        }
        *reinterpret_cast<std::uint32_t*>(aqk_dst + r0 * kGdnTcBT + j0) =
            gdn_tc_pack_bf2(r0 >= j0 ? qk[nt][0] * d00 : 0.0f, r0 >= j1 ? qk[nt][1] * d01 : 0.0f);
        *reinterpret_cast<std::uint32_t*>(aqk_dst + r1 * kGdnTcBT + j0) =
            gdn_tc_pack_bf2(r1 >= j0 ? qk[nt][2] * d10 : 0.0f, r1 >= j1 ? qk[nt][3] * d11 : 0.0f);
      }
    }
  }
  __syncthreads();

  const float* const v_base = conv_out + 2 * k_dim_total;
  const bool is_u = tid < kGdnTcD;
  const int col = tid & (kGdnTcD - 1);

  for (int gh = 0; gh < kGdnTcQkGroup; ++gh) {
    const int h = repeat_interleave ? (qh * kGdnTcQkGroup + gh) : (gh * num_k_heads + qh);
    const std::int64_t ch = static_cast<std::int64_t>(chunk) * num_v_heads + h;
    const float* const G = G_all + gh * kGdnTcBT;
    const float* const Bt = Bt_all + gh * kGdnTcBT;
    const float* const BE = BE_all + gh * kGdnTcBT;
    if (gh > 0) {
      for (int idx = tid; idx < kGdnTcBT * kGdnTcBT; idx += kGdnTcThreads) {
        const int r = idx >> 6;
        const int j = idx & 63;
        L[idx] = (r > j) ? Bt[r] * KkLow[gdn_tc_tri_idx(r, j)] * expf(G[r] - G[j]) : 0.0f;
      }
      __syncthreads();
    }
    const float* const vcol = v_base + t0 * conv_dim + static_cast<std::int64_t>(h) * kGdnTcD + col;
    __nv_bfloat16* const dst = (is_u ? ws.U : ws.W) + ch * (kGdnTcBT * kGdnTcD) + col;
    float x[kGdnTcBT - 1];
#pragma unroll
    for (int i = 0; i < kGdnTcBT; ++i) {
      float rhs = is_u ? (Bt[i] * vcol[static_cast<std::int64_t>(i) * conv_dim])
                       : (BE[i] * __bfloat162float(Ks[i * kGdnTcPadD + col]));
#pragma unroll
      for (int j = 0; j < i; ++j) rhs = fmaf(-L[i * kGdnTcBT + j], x[j], rhs);
      if (i < kGdnTcBT - 1) x[i] = rhs;
      dst[i * kGdnTcD] = __float2bfloat16_rn(rhs);
    }
    if (gh + 1 < kGdnTcQkGroup) __syncthreads();
  }
#else
  (void)conv_out;
  (void)alpha;
  (void)beta_raw;
  (void)dt_bias;
  (void)ssm_a_neg;
  (void)num_k_heads;
  (void)num_v_heads;
  (void)repeat_interleave;
  (void)ws;
  __trap();
#endif
}

__global__ void __launch_bounds__(kGdnTcThreads, 1)
    gdn_tc_chunk_scan_kernel(float* __restrict__ state_io, float* __restrict__ out_vdim, GdnTcChunkBuffers ws,
                             int chunks, int num_k_heads, int num_v_heads, bool repeat_interleave) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* const S_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + GdnTcScanSmem::kOffS);
  auto* const buf0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + GdnTcScanSmem::kOffBuf0);
  auto* const buf1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + GdnTcScanSmem::kOffBuf1);
  auto* const A_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + GdnTcScanSmem::kOffA);
  auto* const Vn = reinterpret_cast<__nv_bfloat16*>(smem_raw + GdnTcScanSmem::kOffVn);
  auto* const Vn_dec = reinterpret_cast<__nv_bfloat16*>(smem_raw + GdnTcScanSmem::kOffVnDec);
  auto* const eg = reinterpret_cast<float*>(smem_raw + GdnTcScanSmem::kOffEg);
  auto* const ekd = reinterpret_cast<float*>(smem_raw + GdnTcScanSmem::kOffEkd);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mg = lane >> 2;
  const int mc = lane & 3;
  const int h = blockIdx.x;
  const int qh = repeat_interleave ? (h / kGdnTcQkGroup) : (h % num_k_heads);
  const int v0 = blockIdx.y * kGdnTcVTile;
  const std::int64_t vh_state_base = static_cast<std::int64_t>(h) * (kGdnTcD * kGdnTcD);
  const std::int64_t v_dim_total = static_cast<std::int64_t>(num_v_heads) * kGdnTcD;
  constexpr float kQScale = 0.08838834764831845f;  // 1 / sqrt(128)

  const int wv = warp >> 2;
  const int wk = warp & 3;
  const int wt = warp >> 1;
  const int wvp = warp & 1;

  // Load recurrent_state[h][k][v] transposed into s_reg[v_local][k] once per stripe.
  float s_reg[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int vr0 = v0 + wv * 16 + mg;
    const int vr1 = vr0 + 8;
    const int kc = wk * 32 + nt * 8 + 2 * mc;
    s_reg[nt][0] = state_io[vh_state_base + static_cast<std::int64_t>(kc + 0) * kGdnTcD + vr0];
    s_reg[nt][1] = state_io[vh_state_base + static_cast<std::int64_t>(kc + 1) * kGdnTcD + vr0];
    s_reg[nt][2] = state_io[vh_state_base + static_cast<std::int64_t>(kc + 0) * kGdnTcD + vr1];
    s_reg[nt][3] = state_io[vh_state_base + static_cast<std::int64_t>(kc + 1) * kGdnTcD + vr1];
  }

  gdn_tc_cp_tile_64x128(buf0, ws.W + static_cast<std::int64_t>(h) * (kGdnTcBT * kGdnTcD), tid);
  gdn_tc_cp_commit();
  const int tr0 = wt * 16 + mg;
  const int tr1 = tr0 + 8;

  for (int chunk = 0; chunk < chunks; ++chunk) {
    const std::int64_t ch = static_cast<std::int64_t>(chunk) * num_v_heads + h;
    const std::int64_t cqh = static_cast<std::int64_t>(chunk) * num_k_heads + qh;
    const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kGdnTcBT;

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int sr0 = wv * 16 + mg;
      const int sr1 = sr0 + 8;
      const int sc = wk * 32 + nt * 8 + 2 * mc;
      *reinterpret_cast<std::uint32_t*>(S_bf16 + sr0 * kGdnTcPadD + sc) = gdn_tc_pack_bf2(s_reg[nt][0], s_reg[nt][1]);
      *reinterpret_cast<std::uint32_t*>(S_bf16 + sr1 * kGdnTcPadD + sc) = gdn_tc_pack_bf2(s_reg[nt][2], s_reg[nt][3]);
    }
    if (tid < kGdnTcBT) {
      eg[tid] = ws.eg[ch * kGdnTcBT + tid];
      ekd[tid] = ws.ekd[ch * kGdnTcBT + tid];
    }

    gdn_tc_cp_tile_64x128(buf1, ws.qn + cqh * (kGdnTcBT * kGdnTcD), tid);
    gdn_tc_cp_tile_64x64(A_bf16, ws.aqk + ch * (kGdnTcBT * kGdnTcBT), tid);
    gdn_tc_cp_commit();
    gdn_tc_cp_wait<1>();
    __syncthreads();

    const float dl = ws.dlast[ch];
    {
      const __nv_bfloat16* const u_base = ws.U + ch * (kGdnTcBT * kGdnTcD) + v0;
      std::uint32_t u0_bits[2], u1_bits[2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int vc = wvp * 16 + nt * 8 + 2 * mc;
        u0_bits[nt] = *reinterpret_cast<const std::uint32_t*>(u_base + tr0 * kGdnTcD + vc);
        u1_bits[nt] = *reinterpret_cast<const std::uint32_t*>(u_base + tr1 * kGdnTcD + vc);
      }
      float acc[2][4] = {};
      const int a_row = wt * 16 + (lane & 15);
      const int a_col0 = (lane >> 4) * 8;
      const int b_row = wvp * 16 + (lane & 7) + ((lane >> 4) << 3);
      const int b_col0 = ((lane >> 3) & 1) * 8;
      unsigned a[2][4], b[2][4];
      gdn_tc_ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3], gdn_tc_smem_addr(buf0 + a_row * kGdnTcPadD + a_col0));
      gdn_tc_ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], gdn_tc_smem_addr(S_bf16 + b_row * kGdnTcPadD + b_col0));
#pragma unroll
      for (int ks = 0; ks < kGdnTcD / 16; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < kGdnTcD / 16) {
          const int nxt = cur ^ 1;
          gdn_tc_ldmatrix_x4(a[nxt][0], a[nxt][1], a[nxt][2], a[nxt][3],
                             gdn_tc_smem_addr(buf0 + a_row * kGdnTcPadD + (ks + 1) * 16 + a_col0));
          gdn_tc_ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3],
                             gdn_tc_smem_addr(S_bf16 + b_row * kGdnTcPadD + (ks + 1) * 16 + b_col0));
        }
        gdn_tc_mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a[cur][0], a[cur][1], a[cur][2], a[cur][3],
                        b[cur][0], b[cur][1]);
        gdn_tc_mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a[cur][0], a[cur][1], a[cur][2], a[cur][3],
                        b[cur][2], b[cur][3]);
      }
      const float kd0 = ekd[tr0], kd1 = ekd[tr1];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int vc = wvp * 16 + nt * 8 + 2 * mc;
        const float2 u0 = gdn_tc_unpack_bf2(u0_bits[nt]);
        const float2 u1 = gdn_tc_unpack_bf2(u1_bits[nt]);
        const float vn00 = u0.x - acc[nt][0], vn01 = u0.y - acc[nt][1];
        const float vn10 = u1.x - acc[nt][2], vn11 = u1.y - acc[nt][3];
        *reinterpret_cast<std::uint32_t*>(Vn + tr0 * kGdnTcPadV + vc) = gdn_tc_pack_bf2(vn00, vn01);
        *reinterpret_cast<std::uint32_t*>(Vn + tr1 * kGdnTcPadV + vc) = gdn_tc_pack_bf2(vn10, vn11);
        *reinterpret_cast<std::uint32_t*>(Vn_dec + tr0 * kGdnTcPadV + vc) = gdn_tc_pack_bf2(vn00 * kd0, vn01 * kd0);
        *reinterpret_cast<std::uint32_t*>(Vn_dec + tr1 * kGdnTcPadV + vc) = gdn_tc_pack_bf2(vn10 * kd1, vn11 * kd1);
      }
    }
    gdn_tc_cp_wait<0>();
    __syncthreads();

    gdn_tc_cp_tile_64x128(buf0, ws.kn + cqh * (kGdnTcBT * kGdnTcD), tid);
    gdn_tc_cp_commit();

    {
      float o[2][4] = {};
      const int a_row = wt * 16 + (lane & 15);
      const int a_col0 = (lane >> 4) * 8;
      const int b_row = wvp * 16 + (lane & 7) + ((lane >> 4) << 3);
      const int b_col0 = ((lane >> 3) & 1) * 8;
      unsigned a[2][4], b[2][4];
      gdn_tc_ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3], gdn_tc_smem_addr(buf1 + a_row * kGdnTcPadD + a_col0));
      gdn_tc_ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], gdn_tc_smem_addr(S_bf16 + b_row * kGdnTcPadD + b_col0));
#pragma unroll
      for (int ks = 0; ks < kGdnTcD / 16; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < kGdnTcD / 16) {
          const int nxt = cur ^ 1;
          gdn_tc_ldmatrix_x4(a[nxt][0], a[nxt][1], a[nxt][2], a[nxt][3],
                             gdn_tc_smem_addr(buf1 + a_row * kGdnTcPadD + (ks + 1) * 16 + a_col0));
          gdn_tc_ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3],
                             gdn_tc_smem_addr(S_bf16 + b_row * kGdnTcPadD + (ks + 1) * 16 + b_col0));
        }
        gdn_tc_mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3], a[cur][0], a[cur][1], a[cur][2], a[cur][3], b[cur][0],
                        b[cur][1]);
        gdn_tc_mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3], a[cur][0], a[cur][1], a[cur][2], a[cur][3], b[cur][2],
                        b[cur][3]);
      }
      const float eg0 = eg[tr0], eg1 = eg[tr1];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        o[nt][0] *= eg0;
        o[nt][1] *= eg0;
        o[nt][2] *= eg1;
        o[nt][3] *= eg1;
      }
      for (int ks = 0; ks <= wt; ++ks) {
        unsigned a0, a1, a2, a3, b0, b1, b2, b3;
        gdn_tc_ldmatrix_x4(a0, a1, a2, a3, gdn_tc_smem_addr(A_bf16 + a_row * kGdnTcPadA + ks * 16 + a_col0));
        gdn_tc_ldmatrix_x4_t(b0, b1, b2, b3,
                             gdn_tc_smem_addr(Vn + (ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * kGdnTcPadV +
                                              wvp * 16 + a_col0));
        gdn_tc_mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3], a0, a1, a2, a3, b0, b1);
        gdn_tc_mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3], a0, a1, a2, a3, b2, b3);
      }
      const std::int64_t h_col = static_cast<std::int64_t>(h) * kGdnTcD + v0;
      float* const out0 = out_vdim + (t0 + tr0) * v_dim_total + h_col;
      float* const out1 = out_vdim + (t0 + tr1) * v_dim_total + h_col;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int vc = wvp * 16 + nt * 8 + 2 * mc;
        out0[vc + 0] = o[nt][0] * kQScale;
        out0[vc + 1] = o[nt][1] * kQScale;
        out1[vc + 0] = o[nt][2] * kQScale;
        out1[vc + 1] = o[nt][3] * kQScale;
      }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_reg[nt][0] *= dl;
      s_reg[nt][1] *= dl;
      s_reg[nt][2] *= dl;
      s_reg[nt][3] *= dl;
    }

    gdn_tc_cp_wait<0>();
    __syncthreads();

    {
      const int vn_r0 = (lane & 7) + ((lane >> 4) << 3);
      const int vn_c = wv * 16 + ((lane >> 3) & 1) * 8;
      const int k_r0 = (lane & 7) + (((lane >> 3) & 1) << 3);
      const int k_c0 = wk * 32 + (lane >> 4) * 8;
#pragma unroll
      for (int ks = 0; ks < kGdnTcBT / 16; ++ks) {
        unsigned a0, a1, a2, a3, b0, b1, b2, b3, bn0, bn1, bn2, bn3;
        gdn_tc_ldmatrix_x4_t(a0, a1, a2, a3, gdn_tc_smem_addr(Vn_dec + (ks * 16 + vn_r0) * kGdnTcPadV + vn_c));
        gdn_tc_ldmatrix_x4_t(b0, b1, b2, b3, gdn_tc_smem_addr(buf0 + (ks * 16 + k_r0) * kGdnTcPadD + k_c0));
        gdn_tc_ldmatrix_x4_t(bn0, bn1, bn2, bn3, gdn_tc_smem_addr(buf0 + (ks * 16 + k_r0) * kGdnTcPadD + k_c0 + 16));
        gdn_tc_mma_bf16(s_reg[0][0], s_reg[0][1], s_reg[0][2], s_reg[0][3], a0, a1, a2, a3, b0, b1);
        gdn_tc_mma_bf16(s_reg[1][0], s_reg[1][1], s_reg[1][2], s_reg[1][3], a0, a1, a2, a3, b2, b3);
        gdn_tc_mma_bf16(s_reg[2][0], s_reg[2][1], s_reg[2][2], s_reg[2][3], a0, a1, a2, a3, bn0, bn1);
        gdn_tc_mma_bf16(s_reg[3][0], s_reg[3][1], s_reg[3][2], s_reg[3][3], a0, a1, a2, a3, bn2, bn3);
      }
    }
    __syncthreads();
    if (chunk + 1 < chunks) {
      const std::int64_t next_ch = static_cast<std::int64_t>(chunk + 1) * num_v_heads + h;
      gdn_tc_cp_tile_64x128(buf0, ws.W + next_ch * (kGdnTcBT * kGdnTcD), tid);
      gdn_tc_cp_commit();
    }
  }

  // Write updated state back to recurrent_state[h][k][v] in-place (blocks own disjoint v columns).
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int vr0 = v0 + wv * 16 + mg;
    const int vr1 = vr0 + 8;
    const int kc = wk * 32 + nt * 8 + 2 * mc;
    state_io[vh_state_base + static_cast<std::int64_t>(kc + 0) * kGdnTcD + vr0] = s_reg[nt][0];
    state_io[vh_state_base + static_cast<std::int64_t>(kc + 1) * kGdnTcD + vr0] = s_reg[nt][1];
    state_io[vh_state_base + static_cast<std::int64_t>(kc + 0) * kGdnTcD + vr1] = s_reg[nt][2];
    state_io[vh_state_base + static_cast<std::int64_t>(kc + 1) * kGdnTcD + vr1] = s_reg[nt][3];
  }
#else
  (void)state_io;
  (void)out_vdim;
  (void)ws;
  (void)chunks;
  (void)num_k_heads;
  (void)num_v_heads;
  (void)repeat_interleave;
  __trap();
#endif
}

__global__ void __launch_bounds__(128)
    gdn_rmsnorm_sigmoid_gate_inplace_kernel(float* __restrict__ out_vdim, const float* __restrict__ z_vdim,
                                            const float* __restrict__ ssm_norm_w, float rms_eps, int m,
                                            int num_v_heads) {
  const int t = blockIdx.x;
  const int vh = blockIdx.y;
  const int j = threadIdx.x;
  if (t >= m || vh >= num_v_heads || j >= kGdnTcD) return;
  const std::size_t off = (static_cast<std::size_t>(t) * num_v_heads + vh) * kGdnTcD + j;
  const float raw = out_vdim[off];
  float ss = raw * raw;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  __shared__ float wsum[4];
  if ((j & 31) == 0) wsum[j >> 5] = ss;
  __syncthreads();
  const float total = wsum[0] + wsum[1] + wsum[2] + wsum[3];
  const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kGdnTcD)) + rms_eps);
  out_vdim[off] = (raw * inv_rms * ssm_norm_w[j]) * dev_sigmoid(z_vdim[off]);
}

// ============================================================================
// Full Attention + QSA Indexer kernels (FP32 and BF16 KV / idx_k caches)
// ============================================================================

// FP64 mod-2*pi partial NeoX RoPE (numerically exact past 5M+ tokens).
__device__ __forceinline__ void dev_rope_neox_cos_sin_fp64(std::int64_t pos, int j, int rotary_dim, float rope_theta,
                                                           float& out_c, float& out_s) {
  constexpr double kTwoPi = 6.283185307179586476925286766559005768;
  const double exponent = -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim);
  const double raw = static_cast<double>(pos) * pow(static_cast<double>(rope_theta), exponent);
  const double angle = fmod(raw, kTwoPi);
  double sd = 0.0;
  double cd = 1.0;
  sincos(angle, &sd, &cd);
  out_c = static_cast<float>(cd);
  out_s = static_cast<float>(sd);
}

__device__ __forceinline__ void apply_rope_neox_elem(float* vec, int rotary_dim, std::int64_t pos, float rope_theta,
                                                     int j) {
  const int half = rotary_dim >> 1;
  if (j >= half) return;
  float c = 1.0f;
  float s = 0.0f;
  dev_rope_neox_cos_sin_fp64(pos, j, rotary_dim, rope_theta, c, s);
  const float x0 = vec[j];
  const float x1 = vec[j + half];
  vec[j] = x0 * c - x1 * s;
  vec[j + half] = x1 * c + x0 * s;
}

__global__ void unrotate_k_bf16_to_f32_kernel(const std::uint16_t* __restrict__ k_cache,
                                              const std::int64_t* __restrict__ old_rope_pos, int slot_begin, int count,
                                              int num_kv_heads, int head_dim, int rotary_dim, float rope_theta,
                                              float* __restrict__ out_f32) {
  const int row = blockIdx.x;
  const int tid = blockIdx.y * blockDim.x + threadIdx.x;
  const int kv_stride = num_kv_heads * head_dim;
  if (row >= count || tid >= kv_stride) return;

  const int h = tid / head_dim;
  const int d = tid % head_dim;
  const int half = rotary_dim >> 1;
  const std::size_t src_base = (static_cast<std::size_t>(slot_begin + row) * static_cast<std::size_t>(num_kv_heads) +
                                static_cast<std::size_t>(h)) *
                               static_cast<std::size_t>(head_dim);
  const std::size_t dst_base = (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_kv_heads) +
                                static_cast<std::size_t>(h)) *
                               static_cast<std::size_t>(head_dim);

  if (d >= rotary_dim) {
    out_f32[dst_base + d] = dev_bf16_to_f32(k_cache[src_base + d]);
    return;
  }
  const int j = (d < half) ? d : (d - half);
  const float x0 = dev_bf16_to_f32(k_cache[src_base + j]);
  const float x1 = dev_bf16_to_f32(k_cache[src_base + j + half]);
  float c = 1.0f, s = 0.0f;
  dev_rope_neox_cos_sin_fp64(old_rope_pos[row], j, rotary_dim, rope_theta, c, s);
  out_f32[dst_base + d] = (d < half) ? (x0 * c + x1 * s) : (x1 * c - x0 * s);
}

__global__ void rerotate_copy_k_bf16_kernel(const std::uint16_t* __restrict__ src_k_cache,
                                            const int* __restrict__ src_slots,
                                            const std::int64_t* __restrict__ delta_pos, int count, int num_kv_heads,
                                            int head_dim, int rotary_dim, float rope_theta,
                                            std::uint16_t* __restrict__ dst_k_cache) {
  const int row = blockIdx.x;
  const int tid = blockIdx.y * blockDim.x + threadIdx.x;
  const int kv_stride = num_kv_heads * head_dim;
  if (row >= count || tid >= kv_stride) return;

  const int h = tid / head_dim;
  const int d = tid % head_dim;
  const int half = rotary_dim >> 1;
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
    return;
  }
  const int j = (d < half) ? d : (d - half);
  const float x0 = dev_bf16_to_f32(src_k_cache[src_base + j]);
  const float x1 = dev_bf16_to_f32(src_k_cache[src_base + j + half]);
  float c = 1.0f, s = 0.0f;
  dev_rope_neox_cos_sin_fp64(delta, j, rotary_dim, rope_theta, c, s);
  const float out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  dst_k_cache[dst_base + d] = dev_f32_to_bf16_u16(out_v);
}

__global__ void rotate_f32_to_kv_bf16_kernel(const float* __restrict__ k_pre_rope_f32, const float* __restrict__ v_f32,
                                             const std::int64_t* __restrict__ target_rope_pos, int count,
                                             int num_kv_heads, int head_dim, int rotary_dim, float rope_theta,
                                             std::uint16_t* __restrict__ k_dst_bf16,
                                             std::uint16_t* __restrict__ v_dst_bf16) {
  const int row = blockIdx.x;
  const int tid = blockIdx.y * blockDim.x + threadIdx.x;
  const int kv_stride = num_kv_heads * head_dim;
  if (row >= count || tid >= kv_stride) return;

  const int h = tid / head_dim;
  const int d = tid % head_dim;
  const int half = rotary_dim >> 1;
  const std::size_t base = (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_kv_heads) +
                            static_cast<std::size_t>(h)) *
                           static_cast<std::size_t>(head_dim);
  v_dst_bf16[base + d] = dev_f32_to_bf16_u16(v_f32[base + d]);

  if (d >= rotary_dim) {
    k_dst_bf16[base + d] = dev_f32_to_bf16_u16(k_pre_rope_f32[base + d]);
    return;
  }
  const int j = (d < half) ? d : (d - half);
  const float x0 = k_pre_rope_f32[base + j];
  const float x1 = k_pre_rope_f32[base + j + half];
  float c = 1.0f, s = 0.0f;
  dev_rope_neox_cos_sin_fp64(target_rope_pos[row], j, rotary_dim, rope_theta, c, s);
  const float out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  k_dst_bf16[base + d] = dev_f32_to_bf16_u16(out_v);
}

__global__ void gather_rows_bf16_kernel(const std::uint16_t* __restrict__ src, const int* __restrict__ src_slots,
                                        int count, int row_elems, std::uint16_t* __restrict__ dst) {
  const int row = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  if (row >= count || d >= row_elems) return;
  const int src_slot = src_slots[row];
  dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(row_elems) + d] =
      src[static_cast<std::size_t>(src_slot) * static_cast<std::size_t>(row_elems) + d];
}

template <typename CacheT>
__global__ void qsa_append_k_batched_kernel(const float* __restrict__ k_raw, CacheT* __restrict__ idx_k_cache, int m,
                                            int idx_dim, int pos_offset) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (t >= m || d >= idx_dim) return;
  const std::size_t dst_slot = static_cast<std::size_t>(pos_offset + t);
  idx_k_cache[dst_slot * idx_dim + d] = store_cache_f32<CacheT>(k_raw[static_cast<std::size_t>(t) * idx_dim + d]);
}

template <typename CacheT>
__global__ void qsa_score_blocks_kernel(const float* __restrict__ q_idx_raw, const float* __restrict__ idx_q_norm,
                                        const float* __restrict__ idx_k_norm, const CacheT* __restrict__ idx_k_cache,
                                        float rms_eps, float rope_theta, int rotary_dim, int idx_heads, int idx_dim,
                                        int compress_ratio, int pos, std::int64_t eff_rope_pos,
                                        const std::int64_t* __restrict__ slot_rope_pos, int n_blocks,
                                        float* __restrict__ block_scores) {
  const int b = blockIdx.x;
  if (b >= n_blocks) return;
  extern __shared__ float smem[];
  float* k_rot = smem;            // [idx_dim]
  float* q_tmp = smem + idx_dim;  // [idx_dim]

  const std::int64_t k_rope_pos = (slot_rope_pos != nullptr)
                                      ? slot_rope_pos[static_cast<std::size_t>(b) * compress_ratio]
                                      : ((eff_rope_pos - static_cast<std::int64_t>(pos)) +
                                         static_cast<std::int64_t>(b) * compress_ratio);

  float kss_local = 0.0f;
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    float kp = 0.0f;
    for (int off = 0; off < compress_ratio; ++off) {
      kp += load_cache_f32(idx_k_cache[static_cast<std::size_t>(b * compress_ratio + off) * idx_dim + d]);
    }
    kp /= static_cast<float>(compress_ratio);
    k_rot[d] = kp;
    kss_local += kp * kp;
  }
  const float kss = block_sum_256(kss_local);
  const float kinv = rsqrtf(kss / static_cast<float>(idx_dim) + rms_eps);
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    k_rot[d] = k_rot[d] * kinv * idx_k_norm[d];
  }
  __syncthreads();
  for (int j = threadIdx.x; j < (rotary_dim >> 1); j += blockDim.x) {
    apply_rope_neox_elem(k_rot, rotary_dim, k_rope_pos, rope_theta, j);
  }
  __syncthreads();

  float bsum = 0.0f;
  for (int h = 0; h < idx_heads; ++h) {
    const float* qh = q_idx_raw + static_cast<std::size_t>(h) * idx_dim;
    float qss_local = 0.0f;
    for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
      const float qv = qh[d];
      q_tmp[d] = qv;
      qss_local += qv * qv;
    }
    const float qss = block_sum_256(qss_local);
    const float qinv = rsqrtf(qss / static_cast<float>(idx_dim) + rms_eps);
    for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
      q_tmp[d] = q_tmp[d] * qinv * idx_q_norm[d];
    }
    __syncthreads();
    for (int j = threadIdx.x; j < (rotary_dim >> 1); j += blockDim.x) {
      apply_rope_neox_elem(q_tmp, rotary_dim, eff_rope_pos, rope_theta, j);
    }
    __syncthreads();
    float dot_local = 0.0f;
    for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
      dot_local += q_tmp[d] * k_rot[d];
    }
    const float dot = block_sum_256(dot_local);
    if (dot > 0.0f) bsum += dot;
    __syncthreads();
  }
  if (threadIdx.x == 0) block_scores[b] = bsum;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
// Fused 12-bit + 10-bit + 10-bit __match_any_sync radix threshold selector over [0 .. n_cand) for 256 threads.
// Requires 0 < k_need <= n_cand. Returns exact (thresh, exact_bucket_done, eq_need).
__device__ __forceinline__ void qsa_radix_select_256(const float* __restrict__ scores, int n_cand, int k_need,
                                                     bool allow_early_exact, std::uint32_t& thresh_out,
                                                     bool& exact_bucket_done_out, int& eq_need_out) {
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ int hist[4096];
  __shared__ int wcount[kWarps];
  __shared__ int s_digit[3];

#pragma unroll
  for (int i = 0; i < 16; ++i) hist[tid + i * kThreads] = 0;
  __syncthreads();

  // Pass 0: 12-bit MSB with warp-level __match_any_sync coalescing.
  for (int base = 0; base < n_cand; base += kThreads) {
    const int idx = base + tid;
    const bool valid = idx < n_cand;
    const unsigned active = __ballot_sync(0xffffffffu, valid);
    if (valid) {
      const std::uint32_t key = float_to_ordered_u32(scores[idx]);
      const int bin = static_cast<int>(key >> 20);
      const unsigned peers = __match_any_sync(active, bin);
      if ((__ffs(peers) - 1) == lane) atomicAdd(&hist[bin], __popc(peers));
    }
  }
  __syncthreads();

  int h16[16];
  int local = 0;
#pragma unroll
  for (int b = 0; b < 16; ++b) {
    const int bin = 4095 - (tid * 16 + b);
    h16[b] = hist[bin];
    local += h16[b];
  }
  int inclusive = local;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int p = __shfl_up_sync(0xffffffffu, inclusive, o);
    if (lane >= o) inclusive += p;
  }
  if (lane == 31) wcount[warp] = inclusive;
  __syncthreads();
  int greater = inclusive - local;
#pragma unroll
  for (int w = 0; w < kWarps; ++w)
    if (w < warp) greater += wcount[w];
#pragma unroll
  for (int b = 0; b < 16; ++b) {
    if (greater < k_need && greater + h16[b] >= k_need) {
      s_digit[0] = 4095 - (tid * 16 + b);
      s_digit[1] = greater;
      s_digit[2] = h16[b];
    }
    greater += h16[b];
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) hist[tid + i * kThreads] = 0;
  __syncthreads();

  int want = k_need - s_digit[1];
  int bucket = s_digit[2];
  std::uint32_t prefix = static_cast<std::uint32_t>(s_digit[0]) << 20;
  std::uint32_t mask = 0xfff00000u;

  if (!(allow_early_exact && bucket == want)) {
    for (int shift = 10; shift >= 0; shift -= 10) {
      for (int base = 0; base < n_cand; base += kThreads) {
        const int idx = base + tid;
        const bool valid = idx < n_cand;
        const std::uint32_t key = valid ? float_to_ordered_u32(scores[idx]) : 0u;
        const bool match = valid && ((key & mask) == prefix);
        const unsigned active = __ballot_sync(0xffffffffu, match);
        if (match) {
          const int bin = static_cast<int>((key >> shift) & 1023u);
          const unsigned peers = __match_any_sync(active, bin);
          if ((__ffs(peers) - 1) == lane) atomicAdd(&hist[bin], __popc(peers));
        }
      }
      __syncthreads();
      int h4[4];
      int loc = 0;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int bin = 1023 - (tid * 4 + b);
        h4[b] = hist[bin];
        loc += h4[b];
      }
      int inc = loc;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int p = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += p;
      }
      if (lane == 31) wcount[warp] = inc;
      __syncthreads();
      int gr = inc - loc;
#pragma unroll
      for (int w = 0; w < kWarps; ++w)
        if (w < warp) gr += wcount[w];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        if (gr < want && gr + h4[b] >= want) {
          s_digit[0] = 1023 - (tid * 4 + b);
          s_digit[1] = gr;
          s_digit[2] = h4[b];
        }
        gr += h4[b];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) hist[tid + i * kThreads] = 0;
      __syncthreads();
      want -= s_digit[1];
      bucket = s_digit[2];
      prefix |= static_cast<std::uint32_t>(s_digit[0]) << shift;
      mask |= 1023u << shift;
      if ((allow_early_exact && bucket == want) || shift == 0) break;
    }
  }

  thresh_out = prefix;
  exact_bucket_done_out = (allow_early_exact && bucket == want && mask != 0xffffffffu);
  eq_need_out = exact_bucket_done_out ? 0 : want;
}
#endif  // __CUDA_ARCH__ >= 700

// Shared 256-thread on-GPU exact QSA top-K block selector body (sm_70+ 12+10+10 radix + O(1)-barrier warp emit;
// pre-Volta fallback keeps 32-step binary search).
__device__ __forceinline__ void qsa_select_top_k_device_body(const float* __restrict__ block_scores, int n_blocks,
                                                             int compress_ratio, int pos, int width,
                                                             std::int32_t* __restrict__ selected_positions_out) {
  const int tid = threadIdx.x;
  const int n_kv = pos + 1;
  if (width <= 0 || n_kv <= 0 || compress_ratio <= 0) return;
  if (n_kv <= width) {
    for (int i = tid; i < n_kv; i += blockDim.x) selected_positions_out[i] = i;
    return;
  }

  const int tail_start = n_blocks * compress_ratio;
  const int tail_len = n_kv - tail_start;
  const int rem = width - tail_len;
  if (rem <= 0) {
    for (int i = tid; i < width; i += blockDim.x) selected_positions_out[i] = tail_start + i;
    return;
  }

  int k_need = (rem + compress_ratio - 1) / compress_ratio;
  if (k_need > n_blocks) k_need = n_blocks;
  const int last_count = rem - (k_need - 1) * compress_ratio;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  if (k_need <= 0 || n_blocks <= 0) {
    for (int i = tid; i < tail_len; i += blockDim.x) selected_positions_out[i] = tail_start + i;
    return;
  }
  const bool allow_early = (last_count == compress_ratio);
  std::uint32_t thresh = 0u;
  bool exact_bucket_done = false;
  int eq_need = 0;
  qsa_radix_select_256(block_scores, n_blocks, k_need, allow_early, thresh, exact_bucket_done, eq_need);

  constexpr int kWarps = 8;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ int wgt[kWarps];
  __shared__ int weq[kWarps];

  const int seg = (((n_blocks + kWarps - 1) / kWarps) + 31) & ~31;
  const int seg_begin = warp * seg;
  const int seg_end = min(n_blocks, seg_begin + seg);

  int my_gt = 0, my_eq = 0;
  for (int base = seg_begin; base < seg_end; base += 32) {
    const int b = base + lane;
    const bool valid = b < seg_end;
    bool is_gt = false, is_eq = false;
    if (valid) {
      const std::uint32_t key = float_to_ordered_u32(block_scores[b]);
      if (exact_bucket_done) {
        is_gt = (key >= thresh);
      } else {
        is_gt = (key > thresh);
        is_eq = (key == thresh);
      }
    }
    my_gt += __popc(__ballot_sync(0xffffffffu, is_gt));
    my_eq += __popc(__ballot_sync(0xffffffffu, is_eq));
  }
  if (lane == 0) {
    wgt[warp] = my_gt;
    weq[warp] = my_eq;
  }
  __syncthreads();

  int eq_before = 0;
  int out_pos = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    if (w < warp) {
      const int eq_take_w = max(0, min(weq[w], eq_need - eq_before));
      const int had_short_w = (!exact_bucket_done && eq_before < eq_need && eq_before + weq[w] >= eq_need) ? 1 : 0;
      out_pos += (wgt[w] + eq_take_w) * compress_ratio - had_short_w * (compress_ratio - last_count);
      eq_before += weq[w];
    }
  }

  int eq_seen = eq_before;
  const unsigned lane_lo_mask = (1u << lane) - 1u;
  const int short_delta = compress_ratio - last_count;
  for (int base = seg_begin; base < seg_end; base += 32) {
    const int b = base + lane;
    const bool valid = b < seg_end;
    bool is_gt = false, is_eq = false;
    if (valid) {
      const std::uint32_t key = float_to_ordered_u32(block_scores[b]);
      if (exact_bucket_done) {
        is_gt = (key >= thresh);
      } else {
        is_gt = (key > thresh);
        is_eq = (key == thresh);
      }
    }
    const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
    const int eq_rank = eq_seen + __popc(eq_mask & lane_lo_mask) + 1;
    const bool is_short = (!exact_bucket_done) && is_eq && (eq_rank == eq_need);
    const bool take = is_gt || (is_eq && eq_rank <= eq_need);
    const unsigned take_mask = __ballot_sync(0xffffffffu, take);
    const unsigned short_mask = __ballot_sync(0xffffffffu, is_short);
    if (take) {
      const int dst = out_pos + __popc(take_mask & lane_lo_mask) * compress_ratio -
                      __popc(short_mask & lane_lo_mask) * short_delta;
      const int emit_n = is_short ? last_count : compress_ratio;
      const int p0 = b * compress_ratio;
      for (int off = 0; off < emit_n; ++off) {
        selected_positions_out[dst + off] = p0 + off;
      }
    }
    out_pos += __popc(take_mask) * compress_ratio - __popc(short_mask) * short_delta;
    eq_seen += __popc(eq_mask);
  }

  const int total_sel_tokens = (k_need - 1) * compress_ratio + last_count;
  for (int i = tid; i < tail_len; i += blockDim.x) {
    selected_positions_out[total_sel_tokens + i] = tail_start + i;
  }
#else
  std::uint32_t thresh = 0u;
  for (int bit = 31; bit >= 0; --bit) {
    const std::uint32_t cand = thresh | (1u << bit);
    int local_ge = 0;
    for (int b = tid; b < n_blocks; b += blockDim.x) {
      if (float_to_ordered_u32(block_scores[b]) >= cand) ++local_ge;
    }
    if (block_sum_i32_256(local_ge) >= k_need) {
      thresh = cand;
    }
  }

  int local_gt = 0;
  for (int b = tid; b < n_blocks; b += blockDim.x) {
    if (float_to_ordered_u32(block_scores[b]) > thresh) ++local_gt;
  }
  const int strict_cnt = block_sum_i32_256(local_gt);
  const int eq_need = k_need - strict_cnt;

  int eq_seen = 0;
  int out_pos = 0;
  for (int base = 0; base < n_blocks; base += 256) {
    const int b = base + tid;
    const bool valid = (b < n_blocks);
    const std::uint32_t key = valid ? float_to_ordered_u32(block_scores[b]) : 0u;
    const int is_gt = (valid && key > thresh) ? 1 : 0;
    const int is_eq = (valid && key == thresh) ? 1 : 0;

    int chunk_eq_total = 0;
    const int eq_inc = block_inclusive_scan_256(is_eq, &chunk_eq_total);

    int emit_n = 0;
    if (is_gt) {
      emit_n = compress_ratio;
    } else if (is_eq) {
      const int eq_rank = eq_seen + eq_inc;  // 1-based tie rank in ascending block order
      if (eq_rank < eq_need) {
        emit_n = compress_ratio;
      } else if (eq_rank == eq_need) {
        emit_n = last_count;
      }
    }

    int chunk_emit_total = 0;
    const int emit_inc = block_inclusive_scan_256(emit_n, &chunk_emit_total);
    const int emit_exc = emit_inc - emit_n;

    if (emit_n > 0) {
      const int dst = out_pos + emit_exc;
      const int p0 = b * compress_ratio;
      for (int off = 0; off < emit_n; ++off) {
        selected_positions_out[dst + off] = p0 + off;
      }
    }

    eq_seen += chunk_eq_total;
    out_pos += chunk_emit_total;
  }

  for (int i = tid; i < tail_len; i += blockDim.x) {
    selected_positions_out[out_pos + i] = tail_start + i;
  }
#endif
}

// Single-block (256 threads) exact on-GPU QSA top-K block selector.
__global__ void qsa_select_top_k_kernel(const float* __restrict__ block_scores, int n_blocks, int compress_ratio,
                                        int pos, int width, std::int32_t* __restrict__ selected_positions_out) {
  qsa_select_top_k_device_body(block_scores, n_blocks, compress_ratio, pos, width, selected_positions_out);
}

// Policy-aware QSA selector supporting exact_tail_only (native Qwen4 select_compression_indices(..., include_tail=True)
// with sink=0, local=0) and explicit sink/local pinning; unused slots in [out_pos .. pad_width) are filled with -1.
__device__ __forceinline__ void qsa_select_policy_device_body(const float* __restrict__ block_scores, int n_blocks,
                                                              int compress_ratio, int pos, int top_k_budget,
                                                              int pad_width, int sink_tokens, int local_tokens,
                                                              std::int32_t* __restrict__ selected_positions_out) {
  const int tid = threadIdx.x;
  const int n_kv = pos + 1;
  if (pad_width <= 0 || n_kv <= 0 || compress_ratio <= 0 || top_k_budget <= 0) return;

  const int tail_start = n_blocks * compress_ratio;
  const int tail_len = n_kv - tail_start;
  // Unify sink+local clamping with qsa_sidecar.cpp / qsa_sidecar_cuda.cu:
  // sink_blks + local_blks never exceeds k_budget_blks so trailing tail tokens never overflow pad_width.
  const int k_budget_blks = max(1, top_k_budget / compress_ratio);
  const int req_sink = (sink_tokens > 0) ? ((sink_tokens + compress_ratio - 1) / compress_ratio) : 0;
  const int req_local = (local_tokens > 0) ? ((local_tokens + compress_ratio - 1) / compress_ratio) : 0;
  const int max_sink = (req_local > 0) ? max(0, k_budget_blks - 1) : k_budget_blks;
  const int sink_blks = min(n_blocks, min(req_sink, max_sink));
  const int allowed_local = max(0, min(k_budget_blks, n_blocks) - sink_blks);
  const int local_blks = min(req_local, allowed_local);
  const int eff_blks = k_budget_blks;

  if (n_blocks <= eff_blks) {
    const int emit = min(n_kv, pad_width);
    for (int i = tid; i < emit; i += blockDim.x) selected_positions_out[i] = i;
    for (int i = emit + tid; i < pad_width; i += blockDim.x) selected_positions_out[i] = -1;
    return;
  }

  const int cand_begin = sink_blks;
  const int cand_end = n_blocks - local_blks;
  const int n_cand = max(0, cand_end - cand_begin);
  const int k_need = min(n_cand, max(0, eff_blks - sink_blks - local_blks));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  // 1. Pinned sink blocks [0 .. sink_blks).
  const int sink_tok_n = sink_blks * compress_ratio;
  const int sink_emit = min(sink_tok_n, pad_width);
  for (int i = tid; i < sink_emit; i += blockDim.x) selected_positions_out[i] = i;

  // 2. Candidate blocks [cand_begin .. cand_end).
  if (k_need > 0 && k_need < n_cand) {
    std::uint32_t thresh = 0u;
    bool exact_bucket_done = false;
    int eq_need = 0;
    qsa_radix_select_256(block_scores + cand_begin, n_cand, k_need, /*allow_early_exact=*/true, thresh,
                         exact_bucket_done, eq_need);

    constexpr int kWarps = 8;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int wgt[kWarps];
    __shared__ int weq[kWarps];

    const int seg = (((n_cand + kWarps - 1) / kWarps) + 31) & ~31;
    const int seg_begin = warp * seg;
    const int seg_end = min(n_cand, seg_begin + seg);

    int my_gt = 0, my_eq = 0;
    for (int base = seg_begin; base < seg_end; base += 32) {
      const int c = base + lane;
      const bool valid = c < seg_end;
      bool is_gt = false, is_eq = false;
      if (valid) {
        const std::uint32_t key = float_to_ordered_u32(block_scores[cand_begin + c]);
        if (exact_bucket_done) {
          is_gt = (key >= thresh);
        } else {
          is_gt = (key > thresh);
          is_eq = (key == thresh);
        }
      }
      my_gt += __popc(__ballot_sync(0xffffffffu, is_gt));
      my_eq += __popc(__ballot_sync(0xffffffffu, is_eq));
    }
    if (lane == 0) {
      wgt[warp] = my_gt;
      weq[warp] = my_eq;
    }
    __syncthreads();

    int eq_before = 0;
    int blk_before = sink_blks;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (w < warp) {
        const int eq_take_w = max(0, min(weq[w], eq_need - eq_before));
        blk_before += wgt[w] + eq_take_w;
        eq_before += weq[w];
      }
    }

    int out_blk = blk_before;
    int eq_seen = eq_before;
    const unsigned lane_lo_mask = (1u << lane) - 1u;
    for (int base = seg_begin; base < seg_end; base += 32) {
      const int c = base + lane;
      const bool valid = c < seg_end;
      bool is_gt = false, is_eq = false;
      if (valid) {
        const std::uint32_t key = float_to_ordered_u32(block_scores[cand_begin + c]);
        if (exact_bucket_done) {
          is_gt = (key >= thresh);
        } else {
          is_gt = (key > thresh);
          is_eq = (key == thresh);
        }
      }
      const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
      const int eq_rank = eq_seen + __popc(eq_mask & lane_lo_mask) + 1;
      const bool take = is_gt || (is_eq && eq_rank <= eq_need);
      const unsigned take_mask = __ballot_sync(0xffffffffu, take);
      if (take) {
        const int dst = (out_blk + __popc(take_mask & lane_lo_mask)) * compress_ratio;
        const int p0 = (cand_begin + c) * compress_ratio;
        for (int off = 0; off < compress_ratio; ++off) {
          if (dst + off < pad_width) selected_positions_out[dst + off] = p0 + off;
        }
      }
      out_blk += __popc(take_mask);
      eq_seen += __popc(eq_mask);
    }
  } else if (k_need >= n_cand && n_cand > 0) {
    const int cand_tok_n = n_cand * compress_ratio;
    for (int i = tid; i < cand_tok_n; i += blockDim.x) {
      const int dst = sink_tok_n + i;
      if (dst < pad_width) selected_positions_out[dst] = cand_begin * compress_ratio + i;
    }
  }

  // 3. Pinned local blocks [cand_end .. n_blocks).
  const int local_dst0 = (sink_blks + k_need) * compress_ratio;
  const int local_tok_n = local_blks * compress_ratio;
  const int local_src0 = cand_end * compress_ratio;
  for (int i = tid; i < local_tok_n; i += blockDim.x) {
    if (local_dst0 + i < pad_width) selected_positions_out[local_dst0 + i] = local_src0 + i;
  }

  // 4. Tail tokens + (-1) padding.
  const int out_pos = (sink_blks + k_need + local_blks) * compress_ratio;
  for (int i = tid; i < tail_len; i += blockDim.x) {
    if (out_pos + i < pad_width) selected_positions_out[out_pos + i] = tail_start + i;
  }
  const int total_emitted = min(pad_width, out_pos + tail_len);
  for (int i = total_emitted + tid; i < pad_width; i += blockDim.x) {
    selected_positions_out[i] = -1;
  }
#else
  std::uint32_t thresh = 0u;
  int eq_need = 0;
  if (k_need > 0 && k_need < n_cand) {
    for (int bit = 31; bit >= 0; --bit) {
      const std::uint32_t cand = thresh | (1u << bit);
      int local_ge = 0;
      for (int c = tid; c < n_cand; c += blockDim.x) {
        if (float_to_ordered_u32(block_scores[cand_begin + c]) >= cand) ++local_ge;
      }
      if (block_sum_i32_256(local_ge) >= k_need) thresh = cand;
    }
    int local_gt = 0;
    for (int c = tid; c < n_cand; c += blockDim.x) {
      if (float_to_ordered_u32(block_scores[cand_begin + c]) > thresh) ++local_gt;
    }
    eq_need = k_need - block_sum_i32_256(local_gt);
  }

  int eq_seen = 0;
  int out_pos = 0;
  for (int base = 0; base < n_blocks; base += 256) {
    const int b = base + tid;
    const bool valid = (b < n_blocks);
    const bool pinned = valid && (b < cand_begin || b >= cand_end);
    const bool in_cand = valid && !pinned;
    int is_gt = 0;
    int is_eq = 0;
    if (in_cand) {
      if (k_need >= n_cand) {
        is_gt = 1;
      } else if (k_need > 0) {
        const std::uint32_t key = float_to_ordered_u32(block_scores[b]);
        is_gt = (key > thresh) ? 1 : 0;
        is_eq = (key == thresh) ? 1 : 0;
      }
    }

    int chunk_eq_total = 0;
    const int eq_inc = block_inclusive_scan_256(is_eq, &chunk_eq_total);
    int emit_n = 0;
    if (pinned || is_gt) {
      emit_n = compress_ratio;
    } else if (is_eq) {
      const int eq_rank = eq_seen + eq_inc;
      if (eq_rank <= eq_need) emit_n = compress_ratio;
    }

    int chunk_emit_total = 0;
    const int emit_inc = block_inclusive_scan_256(emit_n, &chunk_emit_total);
    const int emit_exc = emit_inc - emit_n;

    if (emit_n > 0) {
      const int dst = out_pos + emit_exc;
      const int p0 = b * compress_ratio;
      for (int off = 0; off < emit_n; ++off) {
        if (dst + off < pad_width) selected_positions_out[dst + off] = p0 + off;
      }
    }
    eq_seen += chunk_eq_total;
    out_pos += chunk_emit_total;
  }

  for (int i = tid; i < tail_len; i += blockDim.x) {
    if (out_pos + i < pad_width) selected_positions_out[out_pos + i] = tail_start + i;
  }
  const int total_emitted = min(pad_width, out_pos + tail_len);
  for (int i = total_emitted + tid; i < pad_width; i += blockDim.x) {
    selected_positions_out[i] = -1;
  }
#endif
}

__global__ void qsa_select_policy_kernel(const float* __restrict__ block_scores, int n_blocks, int compress_ratio,
                                         int pos, int top_k_budget, int pad_width, int sink_tokens, int local_tokens,
                                         std::int32_t* __restrict__ selected_positions_out) {
  qsa_select_policy_device_body(block_scores, n_blocks, compress_ratio, pos, top_k_budget, pad_width, sink_tokens,
                                local_tokens, selected_positions_out);
}

__global__ void qsa_select_policy_batched_kernel(const float* __restrict__ scores_2d, int n_blocks_max,
                                                 int compress_ratio, int m, int pos_offset, int top_k_budget,
                                                 int sparse_width, int sink_tokens, int local_tokens,
                                                 std::int32_t* __restrict__ selected_positions_out, int sel_stride) {
  const int t = blockIdx.x;
  if (t >= m) return;
  const int pos_t = pos_offset + t;
  const int n_kv = pos_t + 1;
  if (n_kv <= sparse_width || sparse_width <= 0 || compress_ratio <= 0 || top_k_budget <= 0) return;
  const int n_blocks = n_kv / compress_ratio;
  if (n_blocks <= 0) return;

  const float* block_scores = scores_2d + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_blocks_max);
  std::int32_t* out_t = selected_positions_out + static_cast<std::size_t>(t) * static_cast<std::size_t>(sel_stride);
  qsa_select_policy_device_body(block_scores, n_blocks, compress_ratio, pos_t, top_k_budget, sparse_width, sink_tokens,
                                local_tokens, out_t);
}

// Fully batched QSA indexer prefill kernels (compute K block norm+RoPE ONCE per block, Q norm+RoPE ONCE per (t,h),
// vectorized warp-per-block scoring, and parallel per-token top-K selection with zero host launch loop).
template <typename CacheT>
__global__ void qsa_prep_k_blocks_kernel(const CacheT* __restrict__ idx_k_cache, const float* __restrict__ idx_k_norm,
                                         float rms_eps, float rope_theta, int rotary_dim, int idx_dim,
                                         int compress_ratio, std::int64_t base_rope_delta,
                                         const std::int64_t* __restrict__ slot_rope_pos, int n_blocks_max,
                                         float* __restrict__ k_blocks_rot) {
  const int b = blockIdx.x;
  if (b >= n_blocks_max) return;
  extern __shared__ float k_rot[];  // [idx_dim]

  const std::int64_t k_rope_pos = (slot_rope_pos != nullptr)
                                      ? slot_rope_pos[static_cast<std::size_t>(b) * compress_ratio]
                                      : (base_rope_delta + static_cast<std::int64_t>(b) * compress_ratio);

  float kss_local = 0.0f;
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    float kp = 0.0f;
    for (int off = 0; off < compress_ratio; ++off) {
      kp += load_cache_f32(idx_k_cache[static_cast<std::size_t>(b * compress_ratio + off) * idx_dim + d]);
    }
    kp /= static_cast<float>(compress_ratio);
    k_rot[d] = kp;
    kss_local += kp * kp;
  }
  const float kss = block_sum_256(kss_local);
  const float kinv = rsqrtf(kss / static_cast<float>(idx_dim) + rms_eps);
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    k_rot[d] = k_rot[d] * kinv * idx_k_norm[d];
  }
  __syncthreads();
  for (int j = threadIdx.x; j < (rotary_dim >> 1); j += blockDim.x) {
    apply_rope_neox_elem(k_rot, rotary_dim, k_rope_pos, rope_theta, j);
  }
  __syncthreads();
  float* dst = k_blocks_rot + static_cast<std::size_t>(b) * idx_dim;
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    dst[d] = k_rot[d];
  }
}

template <typename CacheT>
__global__ void qsa_prep_k_blocks_range_kernel(const CacheT* __restrict__ idx_k_cache,
                                               const float* __restrict__ idx_k_norm, float rms_eps, float rope_theta,
                                               int rotary_dim, int idx_dim, int compress_ratio,
                                               std::int64_t base_rope_delta, int start_block, int n_new_blocks,
                                               float* __restrict__ k_blocks_rot) {
  const int bi = blockIdx.x;
  if (bi >= n_new_blocks) return;
  const int b = start_block + bi;
  extern __shared__ float k_rot[];  // [idx_dim]

  const std::int64_t k_rope_pos = base_rope_delta + static_cast<std::int64_t>(b) * compress_ratio;
  float kss_local = 0.0f;
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    float kp = 0.0f;
    for (int off = 0; off < compress_ratio; ++off) {
      kp += load_cache_f32(idx_k_cache[static_cast<std::size_t>(b * compress_ratio + off) * idx_dim + d]);
    }
    kp /= static_cast<float>(compress_ratio);
    k_rot[d] = kp;
    kss_local += kp * kp;
  }
  const float kss = block_sum_256(kss_local);
  const float kinv = rsqrtf(kss / static_cast<float>(idx_dim) + rms_eps);
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    k_rot[d] = k_rot[d] * kinv * idx_k_norm[d];
  }
  __syncthreads();
  for (int j = threadIdx.x; j < (rotary_dim >> 1); j += blockDim.x) {
    apply_rope_neox_elem(k_rot, rotary_dim, k_rope_pos, rope_theta, j);
  }
  __syncthreads();
  float* dst = k_blocks_rot + static_cast<std::size_t>(b) * idx_dim;
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    dst[d] = k_rot[d];
  }
}

__global__ void qsa_prep_q_batched_kernel(const float* __restrict__ q_idx_raw, const float* __restrict__ idx_q_norm,
                                          float rms_eps, float rope_theta, int rotary_dim, int idx_heads, int idx_dim,
                                          int m, int pos_offset, int sparse_width, std::int64_t eff_rope_pos_0,
                                          float* __restrict__ q_rot) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= idx_heads || t >= m) return;
  if (pos_offset + t + 1 <= sparse_width) return;

  extern __shared__ float q_tmp[];  // [idx_dim]
  const std::size_t q_off = (static_cast<std::size_t>(t) * idx_heads + h) * idx_dim;
  const float* qh = q_idx_raw + q_off;

  float qss_local = 0.0f;
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    const float qv = qh[d];
    q_tmp[d] = qv;
    qss_local += qv * qv;
  }
  const float qss = block_sum_256(qss_local);
  const float qinv = rsqrtf(qss / static_cast<float>(idx_dim) + rms_eps);
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    q_tmp[d] = q_tmp[d] * qinv * idx_q_norm[d];
  }
  __syncthreads();
  const std::int64_t eff_rope_pos = eff_rope_pos_0 + t;
  for (int j = threadIdx.x; j < (rotary_dim >> 1); j += blockDim.x) {
    apply_rope_neox_elem(q_tmp, rotary_dim, eff_rope_pos, rope_theta, j);
  }
  __syncthreads();
  float* dst = q_rot + q_off;
  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    dst[d] = q_tmp[d];
  }
}

__global__ void qsa_score_blocks_batched_kernel(const float* __restrict__ q_rot, const float* __restrict__ k_blocks_rot,
                                                int idx_heads, int idx_dim, int compress_ratio, int m, int pos_offset,
                                                int sparse_width, int n_blocks_max, float* __restrict__ scores_2d) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x * 4 + warp;
  const int t = blockIdx.y;
  if (t >= m || b >= n_blocks_max) return;
  const int pos_t = pos_offset + t;
  if (pos_t + 1 <= sparse_width) return;
  const int n_blocks_t = (pos_t + 1) / compress_ratio;
  if (b >= n_blocks_t) return;

  const float* kb = k_blocks_rot + static_cast<std::size_t>(b) * idx_dim;
  const float* qt = q_rot + static_cast<std::size_t>(t) * idx_heads * idx_dim;
  const bool vec4_ok = ((idx_dim & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(kb) & 15u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(qt) & 15u) == 0u);

  float bsum = 0.0f;
  if (vec4_ok) {
    const int d4 = idx_dim >> 2;
    const auto* kb4 = reinterpret_cast<const float4*>(kb);
    if (d4 == 32) {
      // Exact qwen4exp idx_dim == 128: hold k_blocks_rot[b] in 4 registers across all idx_heads.
      const float4 kv = kb4[lane];
      for (int h = 0; h < idx_heads; ++h) {
        const auto* qh4 = reinterpret_cast<const float4*>(qt + static_cast<std::size_t>(h) * idx_dim);
        const float4 qv = qh4[lane];
        const float dot = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);
        if (lane == 0 && dot > 0.0f) bsum += dot;
      }
    } else {
      for (int h = 0; h < idx_heads; ++h) {
        const auto* qh4 = reinterpret_cast<const float4*>(qt + static_cast<std::size_t>(h) * idx_dim);
        float dot_local = 0.0f;
        for (int i = lane; i < d4; i += 32) {
          const float4 qv = qh4[i];
          const float4 kv = kb4[i];
          dot_local += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        }
        const float dot = warp_sum(dot_local);
        if (lane == 0 && dot > 0.0f) bsum += dot;
      }
    }
  } else {
    for (int h = 0; h < idx_heads; ++h) {
      const float* qh = qt + static_cast<std::size_t>(h) * idx_dim;
      float dot_local = 0.0f;
      for (int d = lane; d < idx_dim; d += 32) dot_local += qh[d] * kb[d];
      const float dot = warp_sum(dot_local);
      if (lane == 0 && dot > 0.0f) bsum += dot;
    }
  }
  if (lane == 0) {
    scores_2d[static_cast<std::size_t>(t) * n_blocks_max + b] = bsum;
  }
}

__global__ void qsa_select_top_k_batched_kernel(const float* __restrict__ scores_2d, int n_blocks_max,
                                                int compress_ratio, int m, int pos_offset, int sparse_width,
                                                std::int32_t* __restrict__ selected_positions_out, int sel_stride) {
  const int t = blockIdx.x;
  if (t >= m) return;
  const int pos_t = pos_offset + t;
  const int n_kv = pos_t + 1;
  if (n_kv <= sparse_width || sparse_width <= 0 || compress_ratio <= 0) return;
  const int n_blocks = n_kv / compress_ratio;
  if (n_blocks <= 0) return;

  const float* block_scores = scores_2d + static_cast<std::size_t>(t) * n_blocks_max;
  std::int32_t* out_t = selected_positions_out + static_cast<std::size_t>(t) * sel_stride;
  qsa_select_top_k_device_body(block_scores, n_blocks, compress_ratio, pos_t, sparse_width, out_t);
}

__global__ void full_attn_prep_q_batched_kernel(const float* __restrict__ q_with_gate,
                                                const float* __restrict__ q_norm_w, float rms_eps, float rope_theta,
                                                int num_heads, int head_dim, int rotary_dim, int m, int pos_offset,
                                                std::int64_t rope_pos_offset, float* __restrict__ q_out,
                                                float* __restrict__ gate_out, float* __restrict__ q_pre_rope_out) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= num_heads || t >= m) return;
  const std::size_t q_head_idx = static_cast<std::size_t>(t) * num_heads + h;
  const float* src = q_with_gate + q_head_idx * (2 * head_dim);
  float* qh = q_out + q_head_idx * head_dim;
  float* gh = gate_out + q_head_idx * head_dim;

  float ss_local = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float qv = src[d];
    gh[d] = src[head_dim + d];
    ss_local += qv * qv;
  }
  const float ss = block_sum_256(ss_local);
  const float inv = rsqrtf(ss / static_cast<float>(head_dim) + rms_eps);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float qn = src[d] * inv * q_norm_w[d];
    qh[d] = qn;
    if (q_pre_rope_out != nullptr) {
      q_pre_rope_out[q_head_idx * head_dim + d] = qn;
    }
  }
  __syncthreads();
  const std::int64_t eff_rope_pos =
      (rope_pos_offset >= 0 ? rope_pos_offset : static_cast<std::int64_t>(pos_offset)) + t;
  for (int j = threadIdx.x; j < (rotary_dim >> 1); j += blockDim.x) {
    apply_rope_neox_elem(qh, rotary_dim, eff_rope_pos, rope_theta, j);
  }
}

template <typename CacheT>
__global__ void full_attn_prep_kv_batched_kernel(const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                                                 const float* __restrict__ k_norm_w, float rms_eps, float rope_theta,
                                                 int num_kv_heads, int head_dim, int rotary_dim, int m, int pos_offset,
                                                 std::int64_t rope_pos_offset, CacheT* __restrict__ k_cache,
                                                 CacheT* __restrict__ v_cache) {
  const int kvh = blockIdx.x;
  const int t = blockIdx.y;
  if (kvh >= num_kv_heads || t >= m) return;
  extern __shared__ float sk[];  // [head_dim]

  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
  const float* ksrc = k_raw + static_cast<std::size_t>(t) * kv_stride + static_cast<std::size_t>(kvh) * head_dim;
  const float* vsrc = v_raw + static_cast<std::size_t>(t) * kv_stride + static_cast<std::size_t>(kvh) * head_dim;
  const std::size_t slot = static_cast<std::size_t>(pos_offset + t);
  CacheT* kdst = k_cache + slot * kv_stride + static_cast<std::size_t>(kvh) * head_dim;
  CacheT* vdst = v_cache + slot * kv_stride + static_cast<std::size_t>(kvh) * head_dim;

  float ss_local = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float kv = ksrc[d];
    sk[d] = kv;
    ss_local += kv * kv;
    vdst[d] = store_cache_f32<CacheT>(vsrc[d]);
  }
  const float ss = block_sum_256(ss_local);
  const float inv = rsqrtf(ss / static_cast<float>(head_dim) + rms_eps);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    sk[d] = sk[d] * inv * k_norm_w[d];
  }
  __syncthreads();
  const std::int64_t eff_rope_pos =
      (rope_pos_offset >= 0 ? rope_pos_offset : static_cast<std::int64_t>(pos_offset)) + t;
  for (int j = threadIdx.x; j < (rotary_dim >> 1); j += blockDim.x) {
    apply_rope_neox_elem(sk, rotary_dim, eff_rope_pos, rope_theta, j);
  }
  __syncthreads();
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    kdst[d] = store_cache_f32<CacheT>(sk[d]);
  }
}

// One block per Q head (256 threads for head_dim=256). Online-softmax gated GQA in FP32 over FP32/BF16 KV cache.
template <typename CacheT>
__global__ void full_attn_gqa_decode_kernel(const float* __restrict__ q_all, const float* __restrict__ gate_all,
                                            const CacheT* __restrict__ k_cache, const CacheT* __restrict__ v_cache,
                                            const int32_t* __restrict__ sel_pos, int n_sel, int num_heads,
                                            int num_kv_heads, int head_dim, float* __restrict__ out_attn) {
  const int h = blockIdx.x;
  const int d = threadIdx.x;
  if (h >= num_heads) return;
  const int kvh = h / (num_heads / num_kv_heads);
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
  const float* qh = q_all + static_cast<std::size_t>(h) * head_dim;
  const float* gh = gate_all + static_cast<std::size_t>(h) * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const float qd = (d < head_dim) ? qh[d] : 0.0f;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o_acc = 0.0f;

  for (int idx = 0; idx < n_sel; ++idx) {
    const int p = sel_pos ? sel_pos[idx] : idx;
    if (p < 0) break;
    const CacheT* kp = k_cache + static_cast<std::size_t>(p) * kv_stride + static_cast<std::size_t>(kvh) * head_dim;
    const CacheT* vp = v_cache + static_cast<std::size_t>(p) * kv_stride + static_cast<std::size_t>(kvh) * head_dim;
    const float dot = block_sum_256((d < head_dim) ? qd * load_cache_f32(kp[d]) : 0.0f) * scale;
    const float new_m = fmaxf(m_max, dot);
    const float exp_old = expf(m_max - new_m);
    const float exp_cur = expf(dot - new_m);
    l_sum = l_sum * exp_old + exp_cur;
    if (d < head_dim) o_acc = o_acc * exp_old + exp_cur * load_cache_f32(vp[d]);
    m_max = new_m;
  }
  if (d < head_dim) {
    out_attn[static_cast<std::size_t>(h) * head_dim + d] = (o_acc / fmaxf(l_sum, 1e-12f)) * dev_sigmoid(gh[d]);
  }
}

// Fast warp-per-head GQA prefill for exact qwen4exp geometry (`head_dim == 256`):
//   Each warp handles one (h, t); lane owns 8 contiguous dims in registers (q[8], o[8]);
//   128-bit vectorized loads (uint4 for BF16, 2x float4 for F32); register-only warp_sum (zero __syncthreads()).
//   With blockDim=128 (4 warps/CTA), 4 Q heads share the same KV head in L1 cache.
template <typename CacheT>
__global__ void full_attn_gqa_prefill_hd256_kernel(const float* __restrict__ q_all, const float* __restrict__ gate_all,
                                                   const CacheT* __restrict__ k_cache,
                                                   const CacheT* __restrict__ v_cache,
                                                   const std::int32_t* __restrict__ sel_pos_table, int sel_stride,
                                                   int sparse_width, int m, int pos_offset, int num_heads,
                                                   int num_kv_heads, float* __restrict__ out_attn) {
  const int warps_per_block = blockDim.x >> 5;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.x * warps_per_block + warp;
  const int t = blockIdx.y;
  if (h >= num_heads || t >= m) return;

  constexpr int kHd = 256;
  const int kvh = h / (num_heads / num_kv_heads);
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * kHd;
  const std::size_t kv_head_off = static_cast<std::size_t>(kvh) * kHd + static_cast<std::size_t>(lane * 8);
  const std::size_t q_head_idx = static_cast<std::size_t>(t) * num_heads + h;
  const float* qh = q_all + q_head_idx * kHd + static_cast<std::size_t>(lane * 8);
  const float* gh = gate_all + q_head_idx * kHd + static_cast<std::size_t>(lane * 8);

  const auto* qh4 = reinterpret_cast<const float4*>(qh);
  const float4 q0 = qh4[0];
  const float4 q1 = qh4[1];
  const float scale = 0.0625f;  // rsqrtf(256.0f)

  const int pos_t = pos_offset + t;
  const bool is_sparse = (sel_pos_table != nullptr && sparse_width > 0 && (pos_t + 1) > sparse_width);
  const int n_sel = is_sparse ? sparse_width : (pos_t + 1);
  const std::int32_t* sel_pos = is_sparse ? (sel_pos_table + static_cast<std::size_t>(t) * sel_stride) : nullptr;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

  for (int idx = 0; idx < n_sel; ++idx) {
    const int p = sel_pos ? sel_pos[idx] : idx;
    if (p < 0) break;
    const std::size_t off = static_cast<std::size_t>(p) * kv_stride + kv_head_off;
    float dot_local = 0.0f;
    if constexpr (std::is_same_v<CacheT, __nv_bfloat16>) {
      const uint4 ku = *reinterpret_cast<const uint4*>(k_cache + off);
      const float k0 = dev_bf16_to_f32(static_cast<std::uint16_t>(ku.x & 0xffffu));
      const float k1 = dev_bf16_to_f32(static_cast<std::uint16_t>(ku.x >> 16));
      const float k2 = dev_bf16_to_f32(static_cast<std::uint16_t>(ku.y & 0xffffu));
      const float k3 = dev_bf16_to_f32(static_cast<std::uint16_t>(ku.y >> 16));
      const float k4 = dev_bf16_to_f32(static_cast<std::uint16_t>(ku.z & 0xffffu));
      const float k5 = dev_bf16_to_f32(static_cast<std::uint16_t>(ku.z >> 16));
      const float k6 = dev_bf16_to_f32(static_cast<std::uint16_t>(ku.w & 0xffffu));
      const float k7 = dev_bf16_to_f32(static_cast<std::uint16_t>(ku.w >> 16));
      dot_local = (q0.x * k0 + q0.y * k1 + q0.z * k2 + q0.w * k3) +
                  (q1.x * k4 + q1.y * k5 + q1.z * k6 + q1.w * k7);

      // Issue 128-bit V load before warp reduction + expf to overlap memory latency.
      const uint4 vu = *reinterpret_cast<const uint4*>(v_cache + off);
      const float dot = __shfl_sync(0xffffffffu, warp_sum(dot_local), 0) * scale;
      const float new_m = fmaxf(m_max, dot);
      const float exp_old = expf(m_max - new_m);
      const float exp_cur = expf(dot - new_m);
      l_sum = l_sum * exp_old + exp_cur;
      o0 = o0 * exp_old + exp_cur * dev_bf16_to_f32(static_cast<std::uint16_t>(vu.x & 0xffffu));
      o1 = o1 * exp_old + exp_cur * dev_bf16_to_f32(static_cast<std::uint16_t>(vu.x >> 16));
      o2 = o2 * exp_old + exp_cur * dev_bf16_to_f32(static_cast<std::uint16_t>(vu.y & 0xffffu));
      o3 = o3 * exp_old + exp_cur * dev_bf16_to_f32(static_cast<std::uint16_t>(vu.y >> 16));
      o4 = o4 * exp_old + exp_cur * dev_bf16_to_f32(static_cast<std::uint16_t>(vu.z & 0xffffu));
      o5 = o5 * exp_old + exp_cur * dev_bf16_to_f32(static_cast<std::uint16_t>(vu.z >> 16));
      o6 = o6 * exp_old + exp_cur * dev_bf16_to_f32(static_cast<std::uint16_t>(vu.w & 0xffffu));
      o7 = o7 * exp_old + exp_cur * dev_bf16_to_f32(static_cast<std::uint16_t>(vu.w >> 16));
      m_max = new_m;
    } else {
      const auto* k4 = reinterpret_cast<const float4*>(k_cache + off);
      const float4 ka = k4[0];
      const float4 kb = k4[1];
      dot_local = (q0.x * ka.x + q0.y * ka.y + q0.z * ka.z + q0.w * ka.w) +
                  (q1.x * kb.x + q1.y * kb.y + q1.z * kb.z + q1.w * kb.w);

      const auto* v4 = reinterpret_cast<const float4*>(v_cache + off);
      const float4 va = v4[0];
      const float4 vb = v4[1];
      const float dot = __shfl_sync(0xffffffffu, warp_sum(dot_local), 0) * scale;
      const float new_m = fmaxf(m_max, dot);
      const float exp_old = expf(m_max - new_m);
      const float exp_cur = expf(dot - new_m);
      l_sum = l_sum * exp_old + exp_cur;
      o0 = o0 * exp_old + exp_cur * va.x;
      o1 = o1 * exp_old + exp_cur * va.y;
      o2 = o2 * exp_old + exp_cur * va.z;
      o3 = o3 * exp_old + exp_cur * va.w;
      o4 = o4 * exp_old + exp_cur * vb.x;
      o5 = o5 * exp_old + exp_cur * vb.y;
      o6 = o6 * exp_old + exp_cur * vb.z;
      o7 = o7 * exp_old + exp_cur * vb.w;
      m_max = new_m;
    }
  }

  const float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
  const auto* gh4 = reinterpret_cast<const float4*>(gh);
  const float4 g0 = gh4[0];
  const float4 g1 = gh4[1];
  auto* out4 = reinterpret_cast<float4*>(out_attn + q_head_idx * kHd + static_cast<std::size_t>(lane * 8));
  out4[0] = make_float4((o0 * inv_l) * dev_sigmoid(g0.x), (o1 * inv_l) * dev_sigmoid(g0.y),
                        (o2 * inv_l) * dev_sigmoid(g0.z), (o3 * inv_l) * dev_sigmoid(g0.w));
  out4[1] = make_float4((o4 * inv_l) * dev_sigmoid(g1.x), (o5 * inv_l) * dev_sigmoid(g1.y),
                        (o6 * inv_l) * dev_sigmoid(g1.z), (o7 * inv_l) * dev_sigmoid(g1.w));
}

// Batched causal / QSA-sparse gated GQA prefill: grid = (num_heads, m), FP32 online softmax over FP32/BF16 KV cache.
template <typename CacheT>
__global__ void full_attn_gqa_prefill_kernel(const float* __restrict__ q_all, const float* __restrict__ gate_all,
                                             const CacheT* __restrict__ k_cache, const CacheT* __restrict__ v_cache,
                                             const std::int32_t* __restrict__ sel_pos_table, int sel_stride,
                                             int sparse_width, int m, int pos_offset, int num_heads, int num_kv_heads,
                                             int head_dim, float* __restrict__ out_attn) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int d = threadIdx.x;
  if (h >= num_heads || t >= m) return;
  const int kvh = h / (num_heads / num_kv_heads);
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t q_head_idx = static_cast<std::size_t>(t) * num_heads + h;
  const float* qh = q_all + q_head_idx * head_dim;
  const float* gh = gate_all + q_head_idx * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const float qd = (d < head_dim) ? qh[d] : 0.0f;

  const int pos_t = pos_offset + t;
  const bool is_sparse = (sel_pos_table != nullptr && sparse_width > 0 && (pos_t + 1) > sparse_width);
  const int n_sel = is_sparse ? sparse_width : (pos_t + 1);
  const std::int32_t* sel_pos = is_sparse ? (sel_pos_table + static_cast<std::size_t>(t) * sel_stride) : nullptr;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o_acc = 0.0f;

  for (int idx = 0; idx < n_sel; ++idx) {
    const int p = sel_pos ? sel_pos[idx] : idx;
    if (p < 0) break;
    const CacheT* kp = k_cache + static_cast<std::size_t>(p) * kv_stride + static_cast<std::size_t>(kvh) * head_dim;
    const CacheT* vp = v_cache + static_cast<std::size_t>(p) * kv_stride + static_cast<std::size_t>(kvh) * head_dim;
    const float dot = block_sum_256((d < head_dim) ? qd * load_cache_f32(kp[d]) : 0.0f) * scale;
    const float new_m = fmaxf(m_max, dot);
    const float exp_old = expf(m_max - new_m);
    const float exp_cur = expf(dot - new_m);
    l_sum = l_sum * exp_old + exp_cur;
    if (d < head_dim) o_acc = o_acc * exp_old + exp_cur * load_cache_f32(vp[d]);
    m_max = new_m;
  }
  if (d < head_dim) {
    out_attn[q_head_idx * head_dim + d] = (o_acc / fmaxf(l_sum, 1e-12f)) * dev_sigmoid(gh[d]);
  }
}

// ============================================================================
// MoE Router + SwiGLU + Shared Expert kernels
// ============================================================================

__global__ void route_top_k_softmax_batched_kernel(const float* __restrict__ logits, int m, int E, int top_k,
                                                   float scale, std::int32_t* __restrict__ out_exp,
                                                   float* __restrict__ out_w) {
  const int t = blockIdx.x;
  if (threadIdx.x != 0 || t >= m) return;
  const float* lt = logits + static_cast<std::size_t>(t) * E;
  std::int32_t* oe = out_exp + static_cast<std::size_t>(t) * top_k;
  float* ow = out_w + static_cast<std::size_t>(t) * top_k;

  float max_v = -1e30f;
  for (int i = 0; i < E; ++i) max_v = fmaxf(max_v, lt[i]);
  double sum_e = 0.0;
  for (int i = 0; i < E; ++i) sum_e += exp(static_cast<double>(lt[i] - max_v));

  int best_id[16];
  float best_val[16];
  for (int k = 0; k < top_k; ++k) {
    best_id[k] = -1;
    best_val[k] = -1e30f;
  }
  for (int i = 0; i < E; ++i) {
    const float v = lt[i];
    if (v > best_val[top_k - 1]) {
      int pos = top_k - 1;
      while (pos > 0 && v > best_val[pos - 1]) {
        best_val[pos] = best_val[pos - 1];
        best_id[pos] = best_id[pos - 1];
        --pos;
      }
      best_val[pos] = v;
      best_id[pos] = i;
    }
  }
  double top_sum = 0.0;
  double probs[16];
  for (int k = 0; k < top_k; ++k) {
    probs[k] = exp(static_cast<double>(best_val[k] - max_v)) / sum_e;
    top_sum += probs[k];
  }
  const double denom = top_sum > 1e-12 ? top_sum : 1e-12;
  for (int k = 0; k < top_k; ++k) {
    oe[k] = best_id[k];
    ow[k] = static_cast<float>((probs[k] / denom) * static_cast<double>(scale));
  }
}

#if !(defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP)
// Single-warp top-8-before-softmax MoE router (E <= 256, top_k == 8).
// For rows with at least one finite logit > -1e30f, renormalizing top-k weights cancels the full-softmax denominator
// Z mathematically while canonical +0.0f ordering preserves exact lowest-expert-id tie-breaking matching
// route_top_k_softmax_batched_kernel (finite weights use FP32 expf/sum and agree within FP32 rounding). Rows
// containing NaN/+INF or all logits < -1e30f propagate NaN to all 8 weights, and rows with all logits <= -1e30f where
// at least one equals -1e30f emit scale/8, matching the reference kernel.
__global__ __launch_bounds__(32) void route_top8_warp_batched_kernel(const float* __restrict__ logits, int m, int E,
                                                                     float scale, std::int32_t* __restrict__ out_exp,
                                                                     float* __restrict__ out_w) {
  constexpr int kTopK = 8;
  const int t = blockIdx.x;
  const int lane = threadIdx.x;
  if (t >= m) return;
  const float* row = logits + static_cast<std::size_t>(t) * E;

  std::uint64_t keys[8];
  std::uint64_t my_best = 0ull;
  bool local_bad = false;
  bool local_eq_floor = false;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    std::uint64_t key = 0ull;
    if (e < E) {
      const float v = row[e];
      if (isnan(v) || v == INFINITY) {
        local_bad = true;
      } else if (v == -1e30f) {
        local_eq_floor = true;
      }
      if (!isnan(v) && v > -1e30f) {
        key = (static_cast<std::uint64_t>(float_to_ordered_u32(v)) << 32) |
              static_cast<std::uint32_t>(0xffffffffu - static_cast<std::uint32_t>(e));
      }
    }
    keys[i] = key;
    if (key > my_best) my_best = key;
  }
  const bool row_bad = (__any_sync(0xffffffffu, local_bad) != 0);
  const bool any_eq_floor = (__any_sync(0xffffffffu, local_eq_floor) != 0);

  int my_sel_e = 0;
  float my_sel_v = 0.0f;
  float vmax = 0.0f;
  bool row_empty = false;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    std::uint64_t win = my_best;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const std::uint64_t other = __shfl_xor_sync(0xffffffffu, win, o);
      if (other > win) win = other;
    }
    if (k == 0) {
      row_empty = (win == 0ull);
      vmax = row_empty ? -1e30f : ordered_u32_to_float(static_cast<std::uint32_t>(win >> 32));
    }
    if (lane == k) {
      my_sel_e = (win != 0ull) ? static_cast<int>(0xffffffffu - static_cast<std::uint32_t>(win & 0xffffffffull)) : -1;
      my_sel_v = (win != 0ull) ? ordered_u32_to_float(static_cast<std::uint32_t>(win >> 32)) : -1e30f;
    }
    if (my_best == win && win != 0ull) {
      std::uint64_t next = 0ull;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (keys[i] == win) keys[i] = 0ull;
        if (keys[i] > next) next = keys[i];
      }
      my_best = next;
    }
  }

  if (lane < kTopK) {
    const float w_raw = (my_sel_e >= 0) ? expf(my_sel_v - vmax) : 0.0f;
    float wsum = w_raw;
    wsum += __shfl_xor_sync(0xffu, wsum, 4);
    wsum += __shfl_xor_sync(0xffu, wsum, 2);
    wsum += __shfl_xor_sync(0xffu, wsum, 1);
    const float denom = wsum > 1e-12f ? wsum : 1e-12f;
    float w_out;
    if (row_bad) {
      w_out = NAN;
    } else if (row_empty) {
      w_out = any_eq_floor ? (scale * 0.125f) : NAN;
    } else {
      w_out = (w_raw / denom) * scale;
    }
    out_exp[static_cast<std::size_t>(t) * kTopK + lane] = my_sel_e;
    out_w[static_cast<std::size_t>(t) * kTopK + lane] = w_out;
  }
}
#endif

__global__ void swiglu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out,
                                  int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = dev_silu(g[i]) * u[i];
}

__global__ void axpy_kernel(float* __restrict__ dst, const float* __restrict__ src, float w, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += w * src[i];
}

__global__ void shared_expert_gate_add_batched_kernel(float* __restrict__ dst, const float* __restrict__ sh_out,
                                                      const float* __restrict__ gate_w, const float* __restrict__ x,
                                                      int m, int hidden) {
  const int t = blockIdx.x;
  if (t >= m) return;
  float* dt = dst + static_cast<std::size_t>(t) * hidden;
  const float* st = sh_out + static_cast<std::size_t>(t) * hidden;
  const float* xt = x + static_cast<std::size_t>(t) * hidden;
  float dot = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) dot += gate_w[i] * xt[i];
  const float sg = dev_sigmoid(block_sum_256(dot));
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) dt[i] += sg * st[i];
}

inline int select_block_threads(int dim) noexcept {
  if (dim <= 256) return 256;
  if (dim <= 512) return 512;
  return 1024;
}

inline void lt_check(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("qwen4exp cuBLASLt ") + what + " failed: " + std::to_string(int(s)));
  }
}

static_assert(kQsaDecodePartStride >= 258 && (kQsaDecodePartStride % 4) == 0,
              "kQsaDecodePartStride must fit 256 dims + (m, l) with 16-byte alignment");

template <typename CacheT>
__global__ void full_attn_gqa_decode_splitk_hd256_kernel(const float* __restrict__ q_all,
                                                         const CacheT* __restrict__ k_cache,
                                                         const CacheT* __restrict__ v_cache,
                                                         const std::int32_t* __restrict__ sel_pos, int n_sel,
                                                         int num_heads, int num_kv_heads,
                                                         float* __restrict__ split_scratch) {
  const int h = blockIdx.x;
  const int sp = blockIdx.y;
  const int lane = threadIdx.x & 31;
  if (h >= num_heads || sp >= kQsaDecodeSplits) return;

  constexpr int kHd = 256;
  float* part = split_scratch +
                (static_cast<std::size_t>(h) * kQsaDecodeSplits + sp) * static_cast<std::size_t>(kQsaDecodePartStride);
  const int chunk = (n_sel + kQsaDecodeSplits - 1) / kQsaDecodeSplits;
  const int i0 = sp * chunk;
  const int i1 = min(n_sel, i0 + chunk);
  if (i0 >= i1) {
    if (lane == 0) {
      part[256] = -1e38f;
      part[257] = 0.0f;
    }
    return;
  }

  const int kvh = h / (num_heads / num_kv_heads);
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * kHd;
  const std::size_t kv_head_off = static_cast<std::size_t>(kvh) * kHd + static_cast<std::size_t>(lane * 8);
  const float* qh = q_all + static_cast<std::size_t>(h) * kHd + static_cast<std::size_t>(lane * 8);
  const auto* qh4 = reinterpret_cast<const float4*>(qh);
  const float4 q0 = qh4[0];
  const float4 q1 = qh4[1];
  const float scale = 0.0625f;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int idx = i0; idx < i1; ++idx) {
    const int p = sel_pos ? sel_pos[idx] : idx;
    if (p < 0) break;
    const std::size_t base = static_cast<std::size_t>(p) * kv_stride + kv_head_off;
    float kv[8], vv[8];
    if constexpr (std::is_same_v<CacheT, __nv_bfloat16>) {
      const uint4 kp = *reinterpret_cast<const uint4*>(k_cache + base);
      const uint4 vp = *reinterpret_cast<const uint4*>(v_cache + base);
      kv[0] = dev_bf16_to_f32(static_cast<std::uint16_t>(kp.x & 0xffffu));
      kv[1] = dev_bf16_to_f32(static_cast<std::uint16_t>(kp.x >> 16));
      kv[2] = dev_bf16_to_f32(static_cast<std::uint16_t>(kp.y & 0xffffu));
      kv[3] = dev_bf16_to_f32(static_cast<std::uint16_t>(kp.y >> 16));
      kv[4] = dev_bf16_to_f32(static_cast<std::uint16_t>(kp.z & 0xffffu));
      kv[5] = dev_bf16_to_f32(static_cast<std::uint16_t>(kp.z >> 16));
      kv[6] = dev_bf16_to_f32(static_cast<std::uint16_t>(kp.w & 0xffffu));
      kv[7] = dev_bf16_to_f32(static_cast<std::uint16_t>(kp.w >> 16));
      vv[0] = dev_bf16_to_f32(static_cast<std::uint16_t>(vp.x & 0xffffu));
      vv[1] = dev_bf16_to_f32(static_cast<std::uint16_t>(vp.x >> 16));
      vv[2] = dev_bf16_to_f32(static_cast<std::uint16_t>(vp.y & 0xffffu));
      vv[3] = dev_bf16_to_f32(static_cast<std::uint16_t>(vp.y >> 16));
      vv[4] = dev_bf16_to_f32(static_cast<std::uint16_t>(vp.z & 0xffffu));
      vv[5] = dev_bf16_to_f32(static_cast<std::uint16_t>(vp.z >> 16));
      vv[6] = dev_bf16_to_f32(static_cast<std::uint16_t>(vp.w & 0xffffu));
      vv[7] = dev_bf16_to_f32(static_cast<std::uint16_t>(vp.w >> 16));
    } else {
      const auto* kp4 = reinterpret_cast<const float4*>(k_cache + base);
      const auto* vp4 = reinterpret_cast<const float4*>(v_cache + base);
      const float4 k0 = kp4[0], k1 = kp4[1];
      const float4 v0 = vp4[0], v1 = vp4[1];
      kv[0] = k0.x; kv[1] = k0.y; kv[2] = k0.z; kv[3] = k0.w;
      kv[4] = k1.x; kv[5] = k1.y; kv[6] = k1.z; kv[7] = k1.w;
      vv[0] = v0.x; vv[1] = v0.y; vv[2] = v0.z; vv[3] = v0.w;
      vv[4] = v1.x; vv[5] = v1.y; vv[6] = v1.z; vv[7] = v1.w;
    }
    const float local_dot = q0.x * kv[0] + q0.y * kv[1] + q0.z * kv[2] + q0.w * kv[3] + q1.x * kv[4] + q1.y * kv[5] +
                            q1.z * kv[6] + q1.w * kv[7];
    const float dot = __shfl_sync(0xffffffffu, warp_sum(local_dot), 0) * scale;
    const float new_m = fmaxf(m_max, dot);
    const float exp_old = expf(m_max - new_m);
    const float exp_cur = expf(dot - new_m);
    l_sum = l_sum * exp_old + exp_cur;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = o[i] * exp_old + exp_cur * vv[i];
    m_max = new_m;
  }

  auto* p4 = reinterpret_cast<float4*>(part + lane * 8);
  p4[0] = make_float4(o[0], o[1], o[2], o[3]);
  p4[1] = make_float4(o[4], o[5], o[6], o[7]);
  if (lane == 0) {
    part[256] = m_max;
    part[257] = l_sum;
  }
}

__global__ void full_attn_gqa_splitk_combine_hd256_kernel(const float* __restrict__ split_scratch,
                                                          const float* __restrict__ gate_all, int num_heads,
                                                          float* __restrict__ out_attn) {
  const int h = blockIdx.x;
  const int d = threadIdx.x;
  if (h >= num_heads || d >= 256) return;
  const float* h_base =
      split_scratch + static_cast<std::size_t>(h) * kQsaDecodeSplits * static_cast<std::size_t>(kQsaDecodePartStride);
  float m_global = -1e38f;
  for (int sp = 0; sp < kQsaDecodeSplits; ++sp) {
    const float l_s = h_base[sp * kQsaDecodePartStride + 257];
    if (l_s > 0.0f) m_global = fmaxf(m_global, h_base[sp * kQsaDecodePartStride + 256]);
  }
  float l_tot = 0.0f;
  float o_tot = 0.0f;
  for (int sp = 0; sp < kQsaDecodeSplits; ++sp) {
    const float l_s = h_base[sp * kQsaDecodePartStride + 257];
    if (l_s > 0.0f) {
      const float w = expf(h_base[sp * kQsaDecodePartStride + 256] - m_global);
      l_tot += l_s * w;
      o_tot += h_base[sp * kQsaDecodePartStride + d] * w;
    }
  }
  const float g = gate_all[static_cast<std::size_t>(h) * 256u + d];
  out_attn[static_cast<std::size_t>(h) * 256u + d] = (o_tot / fmaxf(l_tot, 1e-12f)) * dev_sigmoid(g);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ void pack_q4_0_warp(float val, std::uint8_t* dst_blk, int lane) {
  const float amax = warp_max_f32(fabsf(val));
  const float d = amax * (1.0f / 7.0f);
  const std::uint16_t d_u16 = dev_f32_to_fp16_u16(d);
  const float d_q = __half2float(__ushort_as_half(d_u16));
  const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
  int q = __float2int_rn(val * inv_d);
  if (q < -8) q = -8;
  if (q > 7) q = 7;
  const unsigned int q_u = static_cast<unsigned int>(q + 8);
  const unsigned int q_hi = __shfl_down_sync(0xffffffffu, q_u, 1);
  if (lane == 0) {
    dst_blk[0] = static_cast<std::uint8_t>(d_u16 & 0xffu);
    dst_blk[1] = static_cast<std::uint8_t>(d_u16 >> 8);
  }
  if ((lane & 1) == 0) {
    dst_blk[2 + (lane >> 1)] = static_cast<std::uint8_t>(q_u | (q_hi << 4));
  }
}

__global__ void full_attn_prep_kv_q4_batched_kernel(const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                                                    const float* __restrict__ k_norm_w, float rms_eps, float rope_theta,
                                                    int num_kv_heads, int head_dim, int rotary_dim, int m,
                                                    int pos_offset, std::int64_t rope_pos_offset,
                                                    std::uint8_t* __restrict__ k_cache_q4,
                                                    std::uint8_t* __restrict__ v_cache_q4) {
  const int kvh = blockIdx.x;
  const int t = blockIdx.y;
  if (kvh >= num_kv_heads || t >= m) return;
  extern __shared__ float smem[];  // [2 * head_dim]
  float* sk = smem;
  float* sv = smem + head_dim;

  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
  const float* ksrc = k_raw + static_cast<std::size_t>(t) * kv_stride + static_cast<std::size_t>(kvh) * head_dim;
  const float* vsrc = v_raw + static_cast<std::size_t>(t) * kv_stride + static_cast<std::size_t>(kvh) * head_dim;

  float ss_local = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float kv = ksrc[d];
    sk[d] = kv;
    sv[d] = vsrc[d];
    ss_local += kv * kv;
  }
  const float ss = block_sum_256(ss_local);
  const float inv = rsqrtf(ss / static_cast<float>(head_dim) + rms_eps);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    sk[d] = sk[d] * inv * k_norm_w[d];
  }
  __syncthreads();
  const std::int64_t eff_rope_pos =
      (rope_pos_offset >= 0 ? rope_pos_offset : static_cast<std::int64_t>(pos_offset)) + t;
  for (int j = threadIdx.x; j < (rotary_dim >> 1); j += blockDim.x) {
    apply_rope_neox_elem(sk, rotary_dim, eff_rope_pos, rope_theta, j);
  }
  __syncthreads();

  const std::size_t head_bytes = (static_cast<std::size_t>(head_dim) / 32u) * 18u;
  const std::size_t row_bytes = static_cast<std::size_t>(num_kv_heads) * head_bytes;
  const std::size_t slot = static_cast<std::size_t>(pos_offset + t);
  std::uint8_t* kdst = k_cache_q4 + slot * row_bytes + static_cast<std::size_t>(kvh) * head_bytes;
  std::uint8_t* vdst = v_cache_q4 + slot * row_bytes + static_cast<std::size_t>(kvh) * head_bytes;

  const int n_blks = head_dim >> 5;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps = blockDim.x >> 5;
  for (int b = warp; b < n_blks; b += warps) {
    pack_q4_0_warp(sk[b * 32 + lane], kdst + static_cast<std::size_t>(b) * 18u, lane);
    pack_q4_0_warp(sv[b * 32 + lane], vdst + static_cast<std::size_t>(b) * 18u, lane);
  }
}

__device__ __forceinline__ void unpack_q4_8_lane(const std::uint8_t* __restrict__ head_q4, int lane, float out[8]) {
  const int blk = lane >> 2;
  const int sub = lane & 3;
  const std::uint8_t* bp = head_q4 + static_cast<std::size_t>(blk) * 18u;
  const float d = __half2float(__ushort_as_half(dev_le16(bp)));
  const std::uint32_t packed = dev_le32(bp + 2 + sub * 4);
  out[0] = (static_cast<float>(static_cast<int>(packed & 0x0fu) - 8)) * d;
  out[1] = (static_cast<float>(static_cast<int>((packed >> 4) & 0x0fu) - 8)) * d;
  out[2] = (static_cast<float>(static_cast<int>((packed >> 8) & 0x0fu) - 8)) * d;
  out[3] = (static_cast<float>(static_cast<int>((packed >> 12) & 0x0fu) - 8)) * d;
  out[4] = (static_cast<float>(static_cast<int>((packed >> 16) & 0x0fu) - 8)) * d;
  out[5] = (static_cast<float>(static_cast<int>((packed >> 20) & 0x0fu) - 8)) * d;
  out[6] = (static_cast<float>(static_cast<int>((packed >> 24) & 0x0fu) - 8)) * d;
  out[7] = (static_cast<float>(static_cast<int>((packed >> 28) & 0x0fu) - 8)) * d;
}

__global__ void full_attn_gqa_q4_decode_splitk_hd256_kernel(const float* __restrict__ q_all,
                                                            const std::uint8_t* __restrict__ k_cache_q4,
                                                            const std::uint8_t* __restrict__ v_cache_q4,
                                                            const std::int32_t* __restrict__ sel_pos, int n_sel,
                                                            int num_heads, int num_kv_heads,
                                                            float* __restrict__ split_scratch) {
  const int h = blockIdx.x;
  const int sp = blockIdx.y;
  const int lane = threadIdx.x & 31;
  if (h >= num_heads || sp >= kQsaDecodeSplits) return;

  constexpr int kHd = 256;
  constexpr std::size_t kHeadBytes = (kHd / 32) * 18u;
  float* part = split_scratch +
                (static_cast<std::size_t>(h) * kQsaDecodeSplits + sp) * static_cast<std::size_t>(kQsaDecodePartStride);
  const int chunk = (n_sel + kQsaDecodeSplits - 1) / kQsaDecodeSplits;
  const int i0 = sp * chunk;
  const int i1 = min(n_sel, i0 + chunk);
  if (i0 >= i1) {
    if (lane == 0) {
      part[256] = -1e38f;
      part[257] = 0.0f;
    }
    return;
  }

  const int kvh = h / (num_heads / num_kv_heads);
  const std::size_t row_bytes = static_cast<std::size_t>(num_kv_heads) * kHeadBytes;
  const std::size_t head_off = static_cast<std::size_t>(kvh) * kHeadBytes;
  const auto* qh4 = reinterpret_cast<const float4*>(q_all + static_cast<std::size_t>(h) * kHd + lane * 8);
  const float4 q0 = qh4[0];
  const float4 q1 = qh4[1];
  const float scale = 0.0625f;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int idx = i0; idx < i1; ++idx) {
    const int p = sel_pos ? sel_pos[idx] : idx;
    if (p < 0) break;
    const std::size_t off = static_cast<std::size_t>(p) * row_bytes + head_off;
    float kv[8], vv[8];
    unpack_q4_8_lane(k_cache_q4 + off, lane, kv);
    unpack_q4_8_lane(v_cache_q4 + off, lane, vv);
    const float local_dot = q0.x * kv[0] + q0.y * kv[1] + q0.z * kv[2] + q0.w * kv[3] + q1.x * kv[4] + q1.y * kv[5] +
                            q1.z * kv[6] + q1.w * kv[7];
    const float dot = __shfl_sync(0xffffffffu, warp_sum(local_dot), 0) * scale;
    const float new_m = fmaxf(m_max, dot);
    const float exp_old = expf(m_max - new_m);
    const float exp_cur = expf(dot - new_m);
    l_sum = l_sum * exp_old + exp_cur;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = o[i] * exp_old + exp_cur * vv[i];
    m_max = new_m;
  }

  auto* p4 = reinterpret_cast<float4*>(part + lane * 8);
  p4[0] = make_float4(o[0], o[1], o[2], o[3]);
  p4[1] = make_float4(o[4], o[5], o[6], o[7]);
  if (lane == 0) {
    part[256] = m_max;
    part[257] = l_sum;
  }
}

__global__ void full_attn_gqa_q4_prefill_hd256_kernel(const float* __restrict__ q_all,
                                                      const float* __restrict__ gate_all,
                                                      const std::uint8_t* __restrict__ k_cache_q4,
                                                      const std::uint8_t* __restrict__ v_cache_q4,
                                                      const std::int32_t* __restrict__ sel_pos_table, int sel_stride,
                                                      int sparse_width, int m, int pos_offset, int num_heads,
                                                      int num_kv_heads, float* __restrict__ out_attn) {
  const int warps_per_block = blockDim.x >> 5;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.x * warps_per_block + warp;
  const int t = blockIdx.y;
  if (h >= num_heads || t >= m) return;

  constexpr int kHd = 256;
  constexpr std::size_t kHeadBytes = (kHd / 32) * 18u;
  const int kvh = h / (num_heads / num_kv_heads);
  const std::size_t row_bytes = static_cast<std::size_t>(num_kv_heads) * kHeadBytes;
  const std::size_t head_off = static_cast<std::size_t>(kvh) * kHeadBytes;
  const std::size_t q_head_idx = static_cast<std::size_t>(t) * num_heads + h;
  const auto* qh4 = reinterpret_cast<const float4*>(q_all + q_head_idx * kHd + lane * 8);
  const auto* gh4 = reinterpret_cast<const float4*>(gate_all + q_head_idx * kHd + lane * 8);
  const float4 q0 = qh4[0], q1 = qh4[1];
  const float scale = 0.0625f;

  const int pos_t = pos_offset + t;
  const bool is_sparse = (sel_pos_table != nullptr && sparse_width > 0 && (pos_t + 1) > sparse_width);
  const int n_sel = is_sparse ? sparse_width : (pos_t + 1);
  const std::int32_t* sel_pos = is_sparse ? (sel_pos_table + static_cast<std::size_t>(t) * sel_stride) : nullptr;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int idx = 0; idx < n_sel; ++idx) {
    const int p = sel_pos ? sel_pos[idx] : idx;
    if (p < 0) break;
    const std::size_t off = static_cast<std::size_t>(p) * row_bytes + head_off;
    float kv[8], vv[8];
    unpack_q4_8_lane(k_cache_q4 + off, lane, kv);
    unpack_q4_8_lane(v_cache_q4 + off, lane, vv);
    const float local_dot = q0.x * kv[0] + q0.y * kv[1] + q0.z * kv[2] + q0.w * kv[3] + q1.x * kv[4] + q1.y * kv[5] +
                            q1.z * kv[6] + q1.w * kv[7];
    const float dot = __shfl_sync(0xffffffffu, warp_sum(local_dot), 0) * scale;
    const float new_m = fmaxf(m_max, dot);
    const float exp_old = expf(m_max - new_m);
    const float exp_cur = expf(dot - new_m);
    l_sum = l_sum * exp_old + exp_cur;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = o[i] * exp_old + exp_cur * vv[i];
    m_max = new_m;
  }
  const float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
  const float4 g0 = gh4[0], g1 = gh4[1];
  auto* out4 = reinterpret_cast<float4*>(out_attn + q_head_idx * kHd + lane * 8);
  out4[0] = make_float4(o[0] * inv_l * dev_sigmoid(g0.x), o[1] * inv_l * dev_sigmoid(g0.y),
                        o[2] * inv_l * dev_sigmoid(g0.z), o[3] * inv_l * dev_sigmoid(g0.w));
  out4[1] = make_float4(o[4] * inv_l * dev_sigmoid(g1.x), o[5] * inv_l * dev_sigmoid(g1.y),
                        o[6] * inv_l * dev_sigmoid(g1.z), o[7] * inv_l * dev_sigmoid(g1.w));
}

template <typename CacheT>
void qsa_indexer_append_and_score_impl(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                       const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                       int idx_heads, int idx_dim, int compress_ratio, int pos, CacheT* idx_k_cache,
                                       float* block_scores_out, cudaStream_t stream, std::int64_t rope_pos,
                                       const std::int64_t* slot_rope_pos_dev) {
  const dim3 app_grid((idx_dim + 255) / 256, 1);
  qsa_append_k_batched_kernel<CacheT><<<app_grid, 256, 0, stream>>>(k_idx_raw, idx_k_cache, 1, idx_dim, pos);
  if (compress_ratio > 0 && block_scores_out != nullptr) {
    const int n_blocks = (pos + 1) / compress_ratio;
    if (n_blocks > 0) {
      const std::int64_t eff_rope_pos = (rope_pos >= 0) ? rope_pos : static_cast<std::int64_t>(pos);
      const std::size_t smem = static_cast<std::size_t>(2 * idx_dim) * sizeof(float);
      qsa_score_blocks_kernel<CacheT><<<n_blocks, 256, smem, stream>>>(
          q_idx_raw, idx_q_norm, idx_k_norm, idx_k_cache, rms_eps, rope_theta, rotary_dim, idx_heads, idx_dim,
          compress_ratio, pos, eff_rope_pos, slot_rope_pos_dev, n_blocks, block_scores_out);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

inline std::size_t align4_floats(std::size_t n) noexcept { return (n + 3u) & ~std::size_t(3u); }

constexpr int kMaxCachedCudaDevices = 32;
std::atomic<int> g_gdn_max_optin_smem[kMaxCachedCudaDevices];
std::atomic<int> g_gdn_static_smem{-1};
std::atomic<int> g_gdn_configured_smem[kMaxCachedCudaDevices];
std::atomic<int> g_gdn_cc_major[kMaxCachedCudaDevices];
std::atomic<int> g_gdn_mempool_ok[kMaxCachedCudaDevices];  // 0=unknown, 1=yes, -1=no
std::atomic<int> g_gdn_tc_ptx_ok[kMaxCachedCudaDevices];     // 0=unknown, 1=yes (ptx>=80 & bin>=80), -1=no
std::atomic<std::uint64_t> g_gdn_tc_prefill_launches{0};
std::atomic<int> g_gdn_tc_smem_configured[kMaxCachedCudaDevices];

bool gdn_tc_prefill_enabled_by_env() noexcept {
  const char* v = std::getenv("INGINE_QWEN4EXP_GDN_TC");
  if (!v || !*v) return true;
  return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
           std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 || std::strcmp(v, "no") == 0 ||
           std::strcmp(v, "NO") == 0);
}

template <typename CacheT>
void qsa_indexer_prefill_select_impl(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                     const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                     int idx_heads, int idx_dim, int compress_ratio, int top_k_budget, int m,
                                     int pos_offset, CacheT* idx_k_cache, float* block_scores_scratch,
                                     std::int32_t* selected_positions_out, int sel_stride, cudaStream_t stream,
                                     std::int64_t rope_pos_offset, const std::int64_t* slot_rope_pos_dev,
                                     float* qsa_work_scratch, std::size_t qsa_work_floats,
                                     bool exact_tail_only = false, int sink_tokens = 0, int local_tokens = 0) {
  if (m <= 0) return;
  const dim3 app_grid((idx_dim + 255) / 256, m);
  qsa_append_k_batched_kernel<CacheT><<<app_grid, 256, 0, stream>>>(k_idx_raw, idx_k_cache, m, idx_dim, pos_offset);

  if (compress_ratio > 0 && top_k_budget > 0 && selected_positions_out != nullptr && sel_stride > 0) {
    const bool use_policy = exact_tail_only || sink_tokens > 0 || local_tokens > 0;
    const int sparse_width = top_k_budget + compress_ratio - 1;
    if (pos_offset + m > sparse_width) {
      const int n_blocks_max = (pos_offset + m) / compress_ratio;
      const std::size_t need_floats = qsa_indexer_prefill_work_floats(m, n_blocks_max, idx_heads, idx_dim);
      if (qsa_work_scratch != nullptr && qsa_work_floats >= need_floats && n_blocks_max > 0) {
        const std::size_t k_elems =
            align4_floats(static_cast<std::size_t>(n_blocks_max) * static_cast<std::size_t>(idx_dim));
        const std::size_t q_elems = align4_floats(static_cast<std::size_t>(m) * static_cast<std::size_t>(idx_heads) *
                                                  static_cast<std::size_t>(idx_dim));
        float* k_blocks_rot = qsa_work_scratch;
        float* q_rot = k_blocks_rot + k_elems;
        float* scores_2d = q_rot + q_elems;

        const std::int64_t eff_rope_pos_0 =
            (rope_pos_offset >= 0 ? rope_pos_offset : static_cast<std::int64_t>(pos_offset));
        const std::int64_t base_rope_delta = eff_rope_pos_0 - static_cast<std::int64_t>(pos_offset);
        const std::size_t prep_smem = static_cast<std::size_t>(idx_dim) * sizeof(float);

        qsa_prep_k_blocks_kernel<CacheT><<<n_blocks_max, 128, prep_smem, stream>>>(
            idx_k_cache, idx_k_norm, rms_eps, rope_theta, rotary_dim, idx_dim, compress_ratio, base_rope_delta,
            slot_rope_pos_dev, n_blocks_max, k_blocks_rot);
        qsa_prep_q_batched_kernel<<<dim3(idx_heads, m), 128, prep_smem, stream>>>(
            q_idx_raw, idx_q_norm, rms_eps, rope_theta, rotary_dim, idx_heads, idx_dim, m, pos_offset, sparse_width,
            eff_rope_pos_0, q_rot);
        qsa_score_blocks_batched_kernel<<<dim3((n_blocks_max + 3) / 4, m), 128, 0, stream>>>(
            q_rot, k_blocks_rot, idx_heads, idx_dim, compress_ratio, m, pos_offset, sparse_width, n_blocks_max,
            scores_2d);
        if (use_policy) {
          qsa_select_policy_batched_kernel<<<m, 256, 0, stream>>>(scores_2d, n_blocks_max, compress_ratio, m,
                                                                  pos_offset, top_k_budget, sparse_width, sink_tokens,
                                                                  local_tokens, selected_positions_out, sel_stride);
        } else {
          qsa_select_top_k_batched_kernel<<<m, 256, 0, stream>>>(scores_2d, n_blocks_max, compress_ratio, m, pos_offset,
                                                                 sparse_width, selected_positions_out, sel_stride);
        }
      } else if (block_scores_scratch != nullptr) {
        const std::size_t q_tok_stride = static_cast<std::size_t>(idx_heads) * idx_dim;
        const std::size_t smem = static_cast<std::size_t>(2 * idx_dim) * sizeof(float);
        for (int t = 0; t < m; ++t) {
          const int pos_t = pos_offset + t;
          if (pos_t + 1 <= sparse_width) continue;
          const int n_blocks = (pos_t + 1) / compress_ratio;
          if (n_blocks <= 0) continue;
          const std::int64_t eff_rope_pos =
              (rope_pos_offset >= 0 ? rope_pos_offset : static_cast<std::int64_t>(pos_offset)) + t;
          qsa_score_blocks_kernel<CacheT><<<n_blocks, 256, smem, stream>>>(
              q_idx_raw + static_cast<std::size_t>(t) * q_tok_stride, idx_q_norm, idx_k_norm, idx_k_cache, rms_eps,
              rope_theta, rotary_dim, idx_heads, idx_dim, compress_ratio, pos_t, eff_rope_pos, slot_rope_pos_dev,
              n_blocks, block_scores_scratch);
          if (use_policy) {
            qsa_select_policy_kernel<<<1, 256, 0, stream>>>(
                block_scores_scratch, n_blocks, compress_ratio, pos_t, top_k_budget, sparse_width, sink_tokens,
                local_tokens, selected_positions_out + static_cast<std::size_t>(t) * sel_stride);
          } else {
            qsa_select_top_k_kernel<<<1, 256, 0, stream>>>(
                block_scores_scratch, n_blocks, compress_ratio, pos_t, sparse_width,
                selected_positions_out + static_cast<std::size_t>(t) * sel_stride);
          }
        }
      }
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename CacheT>
void qsa_indexer_pooled_prefill_select_impl(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                            const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                            int idx_heads, int idx_dim, int compress_ratio, int top_k_budget, int m,
                                            int pos_offset, CacheT* idx_k_cache, float* idx_k_pooled_cache,
                                            int* pooled_valid_blocks_inout, float* block_scores_scratch,
                                            std::int32_t* selected_positions_out, int sel_stride, cudaStream_t stream,
                                            std::int64_t rope_pos_offset, const std::int64_t* slot_rope_pos_dev,
                                            float* qsa_work_scratch, std::size_t qsa_work_floats,
                                            bool exact_tail_only, int sink_tokens, int local_tokens) {
  if (m <= 0) return;
  const std::int64_t eff_rope_pos_0 =
      (rope_pos_offset >= 0 ? rope_pos_offset : static_cast<std::int64_t>(pos_offset));
  const std::int64_t base_rope_delta = eff_rope_pos_0 - static_cast<std::int64_t>(pos_offset);
  const bool can_pool = (idx_k_pooled_cache != nullptr && pooled_valid_blocks_inout != nullptr &&
                         slot_rope_pos_dev == nullptr && base_rope_delta == 0 && compress_ratio > 0);
  if (!can_pool) {
    if (pooled_valid_blocks_inout != nullptr) *pooled_valid_blocks_inout = 0;
    qsa_indexer_prefill_select_impl<CacheT>(q_idx_raw, k_idx_raw, idx_q_norm, idx_k_norm, rms_eps, rope_theta,
                                            rotary_dim, idx_heads, idx_dim, compress_ratio, top_k_budget, m, pos_offset,
                                            idx_k_cache, block_scores_scratch, selected_positions_out, sel_stride,
                                            stream, rope_pos_offset, slot_rope_pos_dev, qsa_work_scratch,
                                            qsa_work_floats, exact_tail_only, sink_tokens, local_tokens);
    return;
  }

  const dim3 app_grid((idx_dim + 255) / 256, m);
  qsa_append_k_batched_kernel<CacheT><<<app_grid, 256, 0, stream>>>(k_idx_raw, idx_k_cache, m, idx_dim, pos_offset);

  const int n_blocks_max = (pos_offset + m) / compress_ratio;
  int valid = *pooled_valid_blocks_inout;
  const int max_reusable = pos_offset / compress_ratio;
  if (valid < 0) valid = 0;
  if (valid > max_reusable) valid = max_reusable;
  *pooled_valid_blocks_inout = valid;
  const std::size_t prep_smem = static_cast<std::size_t>(idx_dim) * sizeof(float);
  if (n_blocks_max > valid) {
    qsa_prep_k_blocks_range_kernel<CacheT><<<n_blocks_max - valid, 128, prep_smem, stream>>>(
        idx_k_cache, idx_k_norm, rms_eps, rope_theta, rotary_dim, idx_dim, compress_ratio, base_rope_delta, valid,
        n_blocks_max - valid, idx_k_pooled_cache);
    *pooled_valid_blocks_inout = n_blocks_max;
  }

  if (top_k_budget > 0 && selected_positions_out != nullptr && sel_stride > 0) {
    const bool use_policy = exact_tail_only || sink_tokens > 0 || local_tokens > 0;
    const int sparse_width = top_k_budget + compress_ratio - 1;
    if (pos_offset + m > sparse_width && n_blocks_max > 0) {
      if (q_idx_raw == nullptr) {
        throw std::invalid_argument("qsa_indexer_pooled_prefill_select: q_idx_raw required above sparse_width");
      }
      const std::size_t q_elems = align4_floats(static_cast<std::size_t>(m) * static_cast<std::size_t>(idx_heads) *
                                                static_cast<std::size_t>(idx_dim));
      const std::size_t scores_elems =
          align4_floats(static_cast<std::size_t>(m) * static_cast<std::size_t>(n_blocks_max));
      if (qsa_work_scratch != nullptr && qsa_work_floats >= q_elems + scores_elems) {
        float* q_rot = qsa_work_scratch;
        float* scores_2d = q_rot + q_elems;
        qsa_prep_q_batched_kernel<<<dim3(idx_heads, m), 128, prep_smem, stream>>>(
            q_idx_raw, idx_q_norm, rms_eps, rope_theta, rotary_dim, idx_heads, idx_dim, m, pos_offset, sparse_width,
            eff_rope_pos_0, q_rot);
        qsa_score_blocks_batched_kernel<<<dim3((n_blocks_max + 3) / 4, m), 128, 0, stream>>>(
            q_rot, idx_k_pooled_cache, idx_heads, idx_dim, compress_ratio, m, pos_offset, sparse_width, n_blocks_max,
            scores_2d);
        if (use_policy) {
          qsa_select_policy_batched_kernel<<<m, 256, 0, stream>>>(scores_2d, n_blocks_max, compress_ratio, m,
                                                                  pos_offset, top_k_budget, sparse_width, sink_tokens,
                                                                  local_tokens, selected_positions_out, sel_stride);
        } else {
          qsa_select_top_k_batched_kernel<<<m, 256, 0, stream>>>(scores_2d, n_blocks_max, compress_ratio, m, pos_offset,
                                                                 sparse_width, selected_positions_out, sel_stride);
        }
      } else if (block_scores_scratch != nullptr) {
        const std::size_t q_tok_stride = static_cast<std::size_t>(idx_heads) * idx_dim;
        const std::size_t smem = static_cast<std::size_t>(2 * idx_dim) * sizeof(float);
        for (int t = 0; t < m; ++t) {
          const int pos_t = pos_offset + t;
          if (pos_t + 1 <= sparse_width) continue;
          const int n_blocks = (pos_t + 1) / compress_ratio;
          if (n_blocks <= 0) continue;
          qsa_score_blocks_kernel<CacheT><<<n_blocks, 256, smem, stream>>>(
              q_idx_raw + static_cast<std::size_t>(t) * q_tok_stride, idx_q_norm, idx_k_norm, idx_k_cache, rms_eps,
              rope_theta, rotary_dim, idx_heads, idx_dim, compress_ratio, pos_t, eff_rope_pos_0 + t, nullptr, n_blocks,
              block_scores_scratch);
          if (use_policy) {
            qsa_select_policy_kernel<<<1, 256, 0, stream>>>(
                block_scores_scratch, n_blocks, compress_ratio, pos_t, top_k_budget, sparse_width, sink_tokens,
                local_tokens, selected_positions_out + static_cast<std::size_t>(t) * sel_stride);
          } else {
            qsa_select_top_k_kernel<<<1, 256, 0, stream>>>(
                block_scores_scratch, n_blocks, compress_ratio, pos_t, sparse_width,
                selected_positions_out + static_cast<std::size_t>(t) * sel_stride);
          }
        }
      }
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename CacheT>
void full_attn_qsa_step_impl(const float* q_with_gate, const float* k_raw, const float* v_raw, const float* q_norm_w,
                             const float* k_norm_w, float rms_eps, float rope_theta, int num_heads, int num_kv_heads,
                             int head_dim, int rotary_dim, int pos, const int32_t* selected_positions, int num_selected,
                             CacheT* k_cache, CacheT* v_cache, float* q_scratch, float* gate_scratch, float* out_attn,
                             cudaStream_t stream, std::int64_t rope_pos) {
  const int threads = select_block_threads(head_dim);
  const std::size_t kv_smem = static_cast<std::size_t>(head_dim) * sizeof(float);
  full_attn_prep_q_batched_kernel<<<dim3(num_heads, 1), threads, 0, stream>>>(
      q_with_gate, q_norm_w, rms_eps, rope_theta, num_heads, head_dim, rotary_dim, 1, pos, rope_pos, q_scratch,
      gate_scratch, nullptr);
  full_attn_prep_kv_batched_kernel<CacheT><<<dim3(num_kv_heads, 1), threads, kv_smem, stream>>>(
      k_raw, v_raw, k_norm_w, rms_eps, rope_theta, num_kv_heads, head_dim, rotary_dim, 1, pos, rope_pos, k_cache,
      v_cache);
  const int n_sel = (selected_positions != nullptr && num_selected > 0) ? num_selected : (pos + 1);
  full_attn_gqa_decode_kernel<CacheT><<<num_heads, threads, 0, stream>>>(
      q_scratch, gate_scratch, k_cache, v_cache, selected_positions, n_sel, num_heads, num_kv_heads, head_dim,
      out_attn);
  CUDA_CHECK(cudaGetLastError());
}

template <typename CacheT>
void full_attn_qsa_prefill_impl(const float* q_with_gate, const float* k_raw, const float* v_raw, const float* q_norm_w,
                                const float* k_norm_w, float rms_eps, float rope_theta, int num_heads, int num_kv_heads,
                                int head_dim, int rotary_dim, int m, int pos_offset,
                                const std::int32_t* selected_positions_table, int sel_stride, int sparse_width,
                                CacheT* k_cache, CacheT* v_cache, float* q_scratch, float* gate_scratch,
                                float* out_attn, cudaStream_t stream, std::int64_t rope_pos_offset,
                                float* q_pre_rope_out, float* split_scratch, std::size_t split_scratch_floats) {
  if (m <= 0) return;
  const int threads = select_block_threads(head_dim);
  const std::size_t kv_smem = static_cast<std::size_t>(head_dim) * sizeof(float);
  full_attn_prep_q_batched_kernel<<<dim3(num_heads, m), threads, 0, stream>>>(
      q_with_gate, q_norm_w, rms_eps, rope_theta, num_heads, head_dim, rotary_dim, m, pos_offset, rope_pos_offset,
      q_scratch, gate_scratch, q_pre_rope_out);
  full_attn_prep_kv_batched_kernel<CacheT><<<dim3(num_kv_heads, m), threads, kv_smem, stream>>>(
      k_raw, v_raw, k_norm_w, rms_eps, rope_theta, num_kv_heads, head_dim, rotary_dim, m, pos_offset, rope_pos_offset,
      k_cache, v_cache);
  const bool hd256_ok = (head_dim == 256) &&
                        ((reinterpret_cast<std::uintptr_t>(q_scratch) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(gate_scratch) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(k_cache) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(v_cache) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(out_attn) & 15u) == 0u);
  if (hd256_ok) {
    const bool is_sparse_m1 = (m == 1 && selected_positions_table != nullptr && sparse_width > 0 &&
                               (pos_offset + 1) > sparse_width);
    const int n_sel_m1 = is_sparse_m1 ? sparse_width : (pos_offset + 1);
    const bool use_splitk = (m == 1 && n_sel_m1 >= 128 && split_scratch != nullptr &&
                             split_scratch_floats >= qsa_decode_splitk_scratch_floats(num_heads) &&
                             ((reinterpret_cast<std::uintptr_t>(split_scratch) & 15u) == 0u));
    if (use_splitk) {
      const std::int32_t* sel_ptr = is_sparse_m1 ? selected_positions_table : nullptr;
      full_attn_gqa_decode_splitk_hd256_kernel<CacheT><<<dim3(num_heads, kQsaDecodeSplits), 32, 0, stream>>>(
          q_scratch, k_cache, v_cache, sel_ptr, n_sel_m1, num_heads, num_kv_heads, split_scratch);
      full_attn_gqa_splitk_combine_hd256_kernel<<<num_heads, 256, 0, stream>>>(split_scratch, gate_scratch, num_heads,
                                                                               out_attn);
    } else if (m >= 4) {
      full_attn_gqa_prefill_hd256_kernel<CacheT><<<dim3((num_heads + 3) / 4, m), 128, 0, stream>>>(
          q_scratch, gate_scratch, k_cache, v_cache, selected_positions_table, sel_stride, sparse_width, m, pos_offset,
          num_heads, num_kv_heads, out_attn);
    } else {
      full_attn_gqa_prefill_hd256_kernel<CacheT><<<dim3(num_heads, m), 32, 0, stream>>>(
          q_scratch, gate_scratch, k_cache, v_cache, selected_positions_table, sel_stride, sparse_width, m, pos_offset,
          num_heads, num_kv_heads, out_attn);
    }
  } else {
    full_attn_gqa_prefill_kernel<CacheT><<<dim3(num_heads, m), threads, 0, stream>>>(
        q_scratch, gate_scratch, k_cache, v_cache, selected_positions_table, sel_stride, sparse_width, m, pos_offset,
        num_heads, num_kv_heads, head_dim, out_attn);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void ggml_linear_f32_cuda(std::uint32_t type_id, const void* w_raw, const float* x, float* y, int m, int out_features,
                          int in_features, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) return;
  const dim3 grid((out_features + 3) / 4, m);
  constexpr int kThreads = 128;
  switch (type_id) {
    case 0:
      ggml_f32_linear_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const float*>(w_raw), x, y, m, out_features,
                                                            in_features);
      break;
    case 1:
    case 30:
      ggml_f16_bf16_linear_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint16_t*>(w_raw), x, y, m,
                                                                 out_features, in_features, type_id == 30);
      break;
    case 2:
      ggml_q4_0_linear_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(w_raw), x, y, m,
                                                             out_features, in_features);
      break;
    case 7:
      ggml_q5_1_linear_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(w_raw), x, y, m,
                                                             out_features, in_features);
      break;
    case 8:
      ggml_q8_0_linear_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(w_raw), x, y, m,
                                                             out_features, in_features);
      break;
    case 12:
      ggml_q4_k_linear_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(w_raw), x, y, m,
                                                             out_features, in_features);
      break;
    case 13:
      ggml_q5_k_linear_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(w_raw), x, y, m,
                                                             out_features, in_features);
      break;
    case 14:
      ggml_q6_k_linear_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(w_raw), x, y, m,
                                                             out_features, in_features);
      break;
    default:
      throw std::invalid_argument("ggml_linear_f32_cuda: unsupported GGML type_id " + std::to_string(type_id));
  }
  CUDA_CHECK(cudaGetLastError());
}

void elastic_linear_f32_cuda(ElasticWeightFormat fmt, const std::uint8_t* codes, const std::uint8_t* scales_e4m3,
                             const float* factor_ptr, float factor_scalar, const float* x, float* y, int m,
                             int out_features, int in_features, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) return;
  const dim3 grid((out_features + 3) / 4, m);
  constexpr int kThreads = 128;
  switch (fmt) {
    case ElasticWeightFormat::Nvfp4:
      elastic_linear_kernel<0><<<grid, kThreads, 0, stream>>>(codes, scales_e4m3, factor_ptr, factor_scalar, x, y, m,
                                                              out_features, in_features);
      break;
    case ElasticWeightFormat::Atlas3:
      elastic_linear_kernel<1><<<grid, kThreads, 0, stream>>>(codes, scales_e4m3, factor_ptr, factor_scalar, x, y, m,
                                                              out_features, in_features);
      break;
    case ElasticWeightFormat::Atlas2:
      elastic_linear_kernel<2><<<grid, kThreads, 0, stream>>>(codes, scales_e4m3, factor_ptr, factor_scalar, x, y, m,
                                                              out_features, in_features);
      break;
  }
  CUDA_CHECK(cudaGetLastError());
}

void fp8_linear_f32_cuda(const std::uint8_t* w_e4m3, float weight_scale, const float* x, float* y, int m,
                         int out_features, int in_features, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) return;
  const dim3 grid((out_features + 3) / 4, m);
  fp8_e4m3_linear_kernel<<<grid, 128, 0, stream>>>(w_e4m3, weight_scale, x, y, m, out_features, in_features);
  CUDA_CHECK(cudaGetLastError());
}

void fp8_block_linear_f32_cuda(const std::uint8_t* w_e4m3, const float* scale_inv, const float* x, float* y, int m,
                               int out_features, int in_features, int block_n, int block_k, cudaStream_t stream) {
  if (m <= 0 || out_features <= 0 || in_features <= 0) return;
  if (block_n <= 0 || block_k <= 0) {
    throw std::invalid_argument("fp8_block_linear_f32_cuda: block_n and block_k must be positive");
  }
  const dim3 grid((out_features + 3) / 4, m);
  fp8_block_linear_kernel<<<grid, 128, 0, stream>>>(w_e4m3, scale_inv, x, y, m, out_features, in_features, block_n,
                                                    block_k);
  CUDA_CHECK(cudaGetLastError());
}

void fp8_linear_pair_f32_cuda(const std::uint8_t* w_a, float scale_a, int out_a, const std::uint8_t* w_b, float scale_b,
                              int out_b, const float* x, float* y_a, float* y_b, int m, int in_features,
                              cudaStream_t stream) {
  if (m <= 0 || in_features <= 0 || out_a + out_b <= 0) return;
  const dim3 grid((out_a + out_b + 3) / 4, m);
  fp8_e4m3_linear_pair_kernel<<<grid, 128, 0, stream>>>(w_a, scale_a, out_a, w_b, scale_b, out_b, x, y_a, y_b, m,
                                                        in_features);
  CUDA_CHECK(cudaGetLastError());
}

void elastic_linear_pair_f32_cuda(ElasticWeightFormat fmt, const std::uint8_t* codes_a, const std::uint8_t* scales_a,
                                  float factor_a, int out_a, const std::uint8_t* codes_b, const std::uint8_t* scales_b,
                                  float factor_b, int out_b, const float* x, float* y_a, float* y_b, int m,
                                  int in_features, cudaStream_t stream) {
  if (m <= 0 || in_features <= 0 || out_a + out_b <= 0) return;
  const dim3 grid((out_a + out_b + 3) / 4, m);
  constexpr int kThreads = 128;
  switch (fmt) {
    case ElasticWeightFormat::Nvfp4:
      elastic_linear_pair_kernel<0><<<grid, kThreads, 0, stream>>>(codes_a, scales_a, factor_a, out_a, codes_b,
                                                                   scales_b, factor_b, out_b, x, y_a, y_b, m,
                                                                   in_features);
      break;
    case ElasticWeightFormat::Atlas3:
      elastic_linear_pair_kernel<1><<<grid, kThreads, 0, stream>>>(codes_a, scales_a, factor_a, out_a, codes_b,
                                                                   scales_b, factor_b, out_b, x, y_a, y_b, m,
                                                                   in_features);
      break;
    case ElasticWeightFormat::Atlas2:
      elastic_linear_pair_kernel<2><<<grid, kThreads, 0, stream>>>(codes_a, scales_a, factor_a, out_a, codes_b,
                                                                   scales_b, factor_b, out_b, x, y_a, y_b, m,
                                                                   in_features);
      break;
  }
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_f32_to_bf16_cuda(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const unsigned int blocks = static_cast<unsigned int>((n + 255u) / 256u);
  f32_to_16_kernel<false><<<blocks, 256, 0, stream>>>(src, reinterpret_cast<std::uint16_t*>(dst), n);
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_bf16_to_f32_cuda(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const unsigned int blocks = static_cast<unsigned int>((n + 255u) / 256u);
  bf16_to_f32_kernel<<<blocks, 256, 0, stream>>>(reinterpret_cast<const std::uint16_t*>(src), dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_dequant_fp8_to_bf16_cuda(const std::uint8_t* w_e4m3, int out_f, int in_f, __nv_bfloat16* out_bf16,
                                       cudaStream_t stream) {
  if (out_f <= 0 || in_f <= 0) return;
  const std::size_t n = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f);
  const bool vec4_ok = ((n & 3u) == 0u) && ((reinterpret_cast<std::uintptr_t>(w_e4m3) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(out_bf16) & 7u) == 0u);
  if (vec4_ok) {
    const std::size_t n4 = n >> 2;
    const unsigned int blocks = static_cast<unsigned int>((n4 + 255u) / 256u);
    dequant_fp8_to_16_vec4_kernel<false><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const std::uint32_t*>(w_e4m3), n4, reinterpret_cast<uint2*>(out_bf16));
  } else {
    const unsigned int blocks = static_cast<unsigned int>((n + 255u) / 256u);
    dequant_fp8_to_16_scalar_kernel<false><<<blocks, 256, 0, stream>>>(
        w_e4m3, n, reinterpret_cast<std::uint16_t*>(out_bf16));
  }
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_dequant_elastic_to_bf16_cuda(ElasticWeightFormat fmt, const std::uint8_t* codes,
                                           const std::uint8_t* scales_e4m3, int out_f, int in_f,
                                           __nv_bfloat16* out_bf16, cudaStream_t stream) {
  if (out_f <= 0 || in_f <= 0) return;
  if ((in_f % 16) != 0 || (fmt == ElasticWeightFormat::Atlas3 && (in_f % 32) != 0)) {
    throw std::invalid_argument("qwen4exp_dequant_elastic_to_bf16_cuda: invalid in_f alignment");
  }
  const std::size_t total_blocks = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f >> 4);
  const unsigned int grid = static_cast<unsigned int>((total_blocks + 255u) / 256u);
  const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(out_bf16) & 15u) == 0u);
  auto* out_u16 = reinterpret_cast<std::uint16_t*>(out_bf16);
  switch (fmt) {
    case ElasticWeightFormat::Nvfp4:
      dequant_elastic_to_16_kernel<0, false><<<grid, 256, 0, stream>>>(codes, scales_e4m3, out_f, in_f, out_u16,
                                                                       aligned16);
      break;
    case ElasticWeightFormat::Atlas3:
      dequant_elastic_to_16_kernel<1, false><<<grid, 256, 0, stream>>>(codes, scales_e4m3, out_f, in_f, out_u16,
                                                                       aligned16);
      break;
    case ElasticWeightFormat::Atlas2:
      dequant_elastic_to_16_kernel<2, false><<<grid, 256, 0, stream>>>(codes, scales_e4m3, out_f, in_f, out_u16,
                                                                       aligned16);
      break;
    default:
      throw std::invalid_argument("qwen4exp_dequant_elastic_to_bf16_cuda: invalid ElasticWeightFormat");
  }
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_f32_to_fp16_cuda(const float* src, __half* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const unsigned int blocks = static_cast<unsigned int>((n + 255u) / 256u);
  f32_to_16_kernel<true><<<blocks, 256, 0, stream>>>(src, reinterpret_cast<std::uint16_t*>(dst), n);
  CUDA_CHECK(cudaGetLastError());
}

template <bool kToFp16>
__global__ void dequant_fp8_block_to_16_vec4_kernel(
    const std::uint32_t* __restrict__ w4, const float* __restrict__ scale_inv,
    int out_f, int in_f4, int block_n, int block_k4, int scale_cols, uint2* __restrict__ out4) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f4);
  if (idx >= total) return;
  const int row = static_cast<int>(idx / static_cast<std::size_t>(in_f4));
  const int col4 = static_cast<int>(idx - static_cast<std::size_t>(row) * static_cast<std::size_t>(in_f4));
  const float s = scale_inv[static_cast<std::size_t>(row / block_n) * static_cast<std::size_t>(scale_cols) +
                            static_cast<std::size_t>(col4 / block_k4)];
  const std::uint32_t p = w4[idx];
  const float f0 = dev_decode_e4m3fn(static_cast<std::uint8_t>(p & 0xffu)) * s;
  const float f1 = dev_decode_e4m3fn(static_cast<std::uint8_t>((p >> 8) & 0xffu)) * s;
  const float f2 = dev_decode_e4m3fn(static_cast<std::uint8_t>((p >> 16) & 0xffu)) * s;
  const float f3 = dev_decode_e4m3fn(static_cast<std::uint8_t>((p >> 24) & 0xffu)) * s;
  uint2 q;
  if constexpr (kToFp16) {
    const __half2 h01 = __floats2half2_rn(f0, f1);
    const __half2 h23 = __floats2half2_rn(f2, f3);
    q.x = *reinterpret_cast<const std::uint32_t*>(&h01);
    q.y = *reinterpret_cast<const std::uint32_t*>(&h23);
  } else {
    const __nv_bfloat16 b0 = __float2bfloat16_rn(f0);
    const __nv_bfloat16 b1 = __float2bfloat16_rn(f1);
    const __nv_bfloat16 b2 = __float2bfloat16_rn(f2);
    const __nv_bfloat16 b3 = __float2bfloat16_rn(f3);
    const std::uint16_t u0 = *reinterpret_cast<const std::uint16_t*>(&b0);
    const std::uint16_t u1 = *reinterpret_cast<const std::uint16_t*>(&b1);
    const std::uint16_t u2 = *reinterpret_cast<const std::uint16_t*>(&b2);
    const std::uint16_t u3 = *reinterpret_cast<const std::uint16_t*>(&b3);
    q.x = static_cast<std::uint32_t>(u0) | (static_cast<std::uint32_t>(u1) << 16);
    q.y = static_cast<std::uint32_t>(u2) | (static_cast<std::uint32_t>(u3) << 16);
  }
  out4[idx] = q;
}

template <bool kToFp16>
__global__ void dequant_fp8_block_to_16_scalar_kernel(
    const std::uint8_t* __restrict__ w, const float* __restrict__ scale_inv,
    int out_f, int in_f, int block_n, int block_k, int scale_cols, std::uint16_t* __restrict__ out16) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f);
  if (idx >= total) return;
  const int row = static_cast<int>(idx / static_cast<std::size_t>(in_f));
  const int col = static_cast<int>(idx - static_cast<std::size_t>(row) * static_cast<std::size_t>(in_f));
  const float s = scale_inv[static_cast<std::size_t>(row / block_n) * static_cast<std::size_t>(scale_cols) +
                            static_cast<std::size_t>(col / block_k)];
  const float v = dev_decode_e4m3fn(w[idx]) * s;
  if constexpr (kToFp16) {
    const __half h = __float2half_rn(v);
    out16[idx] = *reinterpret_cast<const std::uint16_t*>(&h);
  } else {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    out16[idx] = *reinterpret_cast<const std::uint16_t*>(&b);
  }
}

void qwen4exp_dequant_fp8_block_to_fp16_cuda(const std::uint8_t* w_e4m3, const float* scale_inv, int out_f, int in_f,
                                             int block_n, int block_k, __half* out_fp16, cudaStream_t stream) {
  if (out_f <= 0 || in_f <= 0) return;
  const int scale_cols = (in_f + block_k - 1) / block_k;
  const bool vec4_ok = ((in_f & 3) == 0) && ((block_k & 3) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(w_e4m3) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(out_fp16) & 7u) == 0u);
  if (vec4_ok) {
    const int in_f4 = in_f >> 2;
    const std::size_t n4 = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f4);
    const unsigned int blocks = static_cast<unsigned int>((n4 + 255u) / 256u);
    dequant_fp8_block_to_16_vec4_kernel<true><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const std::uint32_t*>(w_e4m3), scale_inv, out_f, in_f4, block_n, block_k >> 2, scale_cols,
        reinterpret_cast<uint2*>(out_fp16));
  } else {
    const std::size_t n = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f);
    const unsigned int blocks = static_cast<unsigned int>((n + 255u) / 256u);
    dequant_fp8_block_to_16_scalar_kernel<true><<<blocks, 256, 0, stream>>>(
        w_e4m3, scale_inv, out_f, in_f, block_n, block_k, scale_cols, reinterpret_cast<std::uint16_t*>(out_fp16));
  }
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_dequant_fp8_block_to_bf16_cuda(const std::uint8_t* w_e4m3, const float* scale_inv, int out_f, int in_f,
                                             int block_n, int block_k, __nv_bfloat16* out_bf16, cudaStream_t stream) {
  if (out_f <= 0 || in_f <= 0) return;
  const int scale_cols = (in_f + block_k - 1) / block_k;
  const bool vec4_ok = ((in_f & 3) == 0) && ((block_k & 3) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(w_e4m3) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(out_bf16) & 7u) == 0u);
  if (vec4_ok) {
    const int in_f4 = in_f >> 2;
    const std::size_t n4 = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f4);
    const unsigned int blocks = static_cast<unsigned int>((n4 + 255u) / 256u);
    dequant_fp8_block_to_16_vec4_kernel<false><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const std::uint32_t*>(w_e4m3), scale_inv, out_f, in_f4, block_n, block_k >> 2, scale_cols,
        reinterpret_cast<uint2*>(out_bf16));
  } else {
    const std::size_t n = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f);
    const unsigned int blocks = static_cast<unsigned int>((n + 255u) / 256u);
    dequant_fp8_block_to_16_scalar_kernel<false><<<blocks, 256, 0, stream>>>(
        w_e4m3, scale_inv, out_f, in_f, block_n, block_k, scale_cols, reinterpret_cast<std::uint16_t*>(out_bf16));
  }
  CUDA_CHECK(cudaGetLastError());
}

__global__ void bf16_to_fp16_kernel(const std::uint16_t* __restrict__ src, std::uint16_t* __restrict__ dst,
                                    std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const std::uint32_t bits = static_cast<std::uint32_t>(src[idx]) << 16;
  const float f = __uint_as_float(bits);
  const __half h = __float2half_rn(f);
  dst[idx] = *reinterpret_cast<const std::uint16_t*>(&h);
}

void qwen4exp_bf16_to_fp16_cuda(const __nv_bfloat16* src, __half* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const unsigned int blocks = static_cast<unsigned int>((n + 255u) / 256u);
  bf16_to_fp16_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(src), reinterpret_cast<std::uint16_t*>(dst), n);
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_dequant_fp8_to_fp16_cuda(const std::uint8_t* w_e4m3, int out_f, int in_f, __half* out_fp16,
                                       cudaStream_t stream) {
  if (out_f <= 0 || in_f <= 0) return;
  const std::size_t n = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f);
  const bool vec4_ok = ((n & 3u) == 0u) && ((reinterpret_cast<std::uintptr_t>(w_e4m3) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(out_fp16) & 7u) == 0u);
  if (vec4_ok) {
    const std::size_t n4 = n >> 2;
    const unsigned int blocks = static_cast<unsigned int>((n4 + 255u) / 256u);
    dequant_fp8_to_16_vec4_kernel<true><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const std::uint32_t*>(w_e4m3), n4, reinterpret_cast<uint2*>(out_fp16));
  } else {
    const unsigned int blocks = static_cast<unsigned int>((n + 255u) / 256u);
    dequant_fp8_to_16_scalar_kernel<true><<<blocks, 256, 0, stream>>>(
        w_e4m3, n, reinterpret_cast<std::uint16_t*>(out_fp16));
  }
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_dequant_elastic_to_fp16_cuda(ElasticWeightFormat fmt, const std::uint8_t* codes,
                                           const std::uint8_t* scales_e4m3, int out_f, int in_f, __half* out_fp16,
                                           cudaStream_t stream) {
  if (out_f <= 0 || in_f <= 0) return;
  if ((in_f % 16) != 0 || (fmt == ElasticWeightFormat::Atlas3 && (in_f % 32) != 0)) {
    throw std::invalid_argument("qwen4exp_dequant_elastic_to_fp16_cuda: invalid in_f alignment");
  }
  const std::size_t total_blocks = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f >> 4);
  const unsigned int grid = static_cast<unsigned int>((total_blocks + 255u) / 256u);
  const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(out_fp16) & 15u) == 0u);
  auto* out_u16 = reinterpret_cast<std::uint16_t*>(out_fp16);
  switch (fmt) {
    case ElasticWeightFormat::Nvfp4:
      dequant_elastic_to_16_kernel<0, true><<<grid, 256, 0, stream>>>(codes, scales_e4m3, out_f, in_f, out_u16,
                                                                      aligned16);
      break;
    case ElasticWeightFormat::Atlas3:
      dequant_elastic_to_16_kernel<1, true><<<grid, 256, 0, stream>>>(codes, scales_e4m3, out_f, in_f, out_u16,
                                                                      aligned16);
      break;
    case ElasticWeightFormat::Atlas2:
      dequant_elastic_to_16_kernel<2, true><<<grid, 256, 0, stream>>>(codes, scales_e4m3, out_f, in_f, out_u16,
                                                                      aligned16);
      break;
    default:
      throw std::invalid_argument("qwen4exp_dequant_elastic_to_fp16_cuda: invalid ElasticWeightFormat");
  }
  CUDA_CHECK(cudaGetLastError());
}

Qwen4ExpLtGemm::Qwen4ExpLtGemm(std::size_t workspace_bytes) : workspace_bytes_(workspace_bytes) {}

Qwen4ExpLtGemm::~Qwen4ExpLtGemm() { destroy(); }

void Qwen4ExpLtGemm::destroy() noexcept {
  if (!handle_ && !workspace_ && plans_.empty()) return;
  int prev = -1;
  if (cudaGetDevice(&prev) != cudaSuccess) prev = -1;
  if (device_id_ >= 0 && device_id_ != prev) (void)cudaSetDevice(device_id_);
  for (auto& [key, p] : plans_) {
    (void)key;
    if (p.a) (void)cublasLtMatrixLayoutDestroy(p.a);
    if (p.b) (void)cublasLtMatrixLayoutDestroy(p.b);
    if (p.c) (void)cublasLtMatrixLayoutDestroy(p.c);
    if (p.op) (void)cublasLtMatmulDescDestroy(p.op);
  }
  plans_.clear();
  if (workspace_) {
    (void)cudaFree(workspace_);
    workspace_ = nullptr;
  }
  if (handle_) {
    (void)cublasLtDestroy(handle_);
    handle_ = nullptr;
  }
  device_id_ = -1;
  cc_major_ = 0;
  if (prev >= 0) (void)cudaSetDevice(prev);
}

void Qwen4ExpLtGemm::ensure_init() {
  if (handle_ != nullptr) return;
  CUDA_CHECK(cudaGetDevice(&device_id_));
  CUDA_CHECK(cudaDeviceGetAttribute(&cc_major_, cudaDevAttrComputeCapabilityMajor, device_id_));
  lt_check(cublasLtCreate(&handle_), "create");
  if (workspace_bytes_ > 0) {
    CUDA_CHECK(cudaMalloc(&workspace_, workspace_bytes_));
  }
}

bool Qwen4ExpLtGemm::prefers_fp16() {
  ensure_init();
  return cc_major_ > 0 && cc_major_ < 8;
}

const Qwen4ExpLtGemm::Plan& Qwen4ExpLtGemm::plan(int m, int out_f, int in_f, bool fp16) {
  const auto key = std::make_tuple(m, out_f, in_f, fp16 ? 1 : 0);
  if (auto it = plans_.find(key); it != plans_.end()) return it->second;

  Plan p;
  lt_check(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "matmul desc");
  const cublasOperation_t ta = CUBLAS_OP_T;
  const cublasOperation_t tb = CUBLAS_OP_N;
  lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
  lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
  const cudaDataType_t ab_type = fp16 ? CUDA_R_16F : CUDA_R_16BF;
  lt_check(cublasLtMatrixLayoutCreate(&p.a, ab_type, static_cast<std::uint64_t>(in_f),
                                      static_cast<std::uint64_t>(out_f), static_cast<std::int64_t>(in_f)),
           "layout w");
  lt_check(cublasLtMatrixLayoutCreate(&p.b, ab_type, static_cast<std::uint64_t>(in_f),
                                      static_cast<std::uint64_t>(m), static_cast<std::int64_t>(in_f)),
           "layout x");
  lt_check(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, static_cast<std::uint64_t>(out_f),
                                      static_cast<std::uint64_t>(m), static_cast<std::int64_t>(out_f)),
           "layout y");

  cublasLtMatmulPreference_t pref = nullptr;
  lt_check(cublasLtMatmulPreferenceCreate(&pref), "preference");
  lt_check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes_,
                                                sizeof(workspace_bytes_)),
           "workspace preference");
  cublasLtMatmulHeuristicResult_t result{};
  int found = 0;
  const cublasStatus_t s =
      cublasLtMatmulAlgoGetHeuristic(handle_, p.op, p.a, p.b, p.c, p.c, pref, 1, &result, &found);
  (void)cublasLtMatmulPreferenceDestroy(pref);

  if (s == CUBLAS_STATUS_SUCCESS && found > 0) {
    p.supported = true;
    p.algo = result.algo;
  } else {
    (void)cublasLtMatrixLayoutDestroy(p.a);
    (void)cublasLtMatrixLayoutDestroy(p.b);
    (void)cublasLtMatrixLayoutDestroy(p.c);
    (void)cublasLtMatmulDescDestroy(p.op);
    p.a = nullptr;
    p.b = nullptr;
    p.c = nullptr;
    p.op = nullptr;
    p.supported = false;
  }
  return plans_.emplace(key, p).first->second;
}

bool Qwen4ExpLtGemm::try_run(const __nv_bfloat16* w_bf16, const __nv_bfloat16* x_bf16, float* y_f32, int m, int out_f,
                             int in_f, float alpha, cudaStream_t stream) {
  if (m <= 0 || out_f <= 0 || in_f <= 0) return true;
  ensure_init();
  const Plan& p = plan(m, out_f, in_f, /*fp16=*/false);
  if (!p.supported) return false;
  const float beta = 0.0f;
  lt_check(cublasLtMatmul(handle_, p.op, &alpha, w_bf16, p.a, x_bf16, p.b, &beta, y_f32, p.c, y_f32, p.c, &p.algo,
                          workspace_, workspace_bytes_, stream),
           "matmul");
  return true;
}

bool Qwen4ExpLtGemm::try_run_fp16(const __half* w_fp16, const __half* x_fp16, float* y_f32, int m, int out_f, int in_f,
                                  float alpha, cudaStream_t stream) {
  if (m <= 0 || out_f <= 0 || in_f <= 0) return true;
  ensure_init();
  const Plan& p = plan(m, out_f, in_f, /*fp16=*/true);
  if (!p.supported) return false;
  const float beta = 0.0f;
  lt_check(cublasLtMatmul(handle_, p.op, &alpha, w_fp16, p.a, x_fp16, p.b, &beta, y_f32, p.c, y_f32, p.c, &p.algo,
                          workspace_, workspace_bytes_, stream),
           "matmul_fp16");
  return true;
}

void hc_init_repeat_batched_f32_cuda(const float* emb, float* res_hc, int m, int hc, int hidden, cudaStream_t stream) {
  if (m <= 0 || hc <= 0 || hidden <= 0) return;
  const int hc_dim = hc * hidden;
  hc_init_repeat_batched_kernel<<<dim3((hc_dim + 255) / 256, m), 256, 0, stream>>>(emb, res_hc, m, hc, hidden);
  CUDA_CHECK(cudaGetLastError());
}

void hc_init_repeat_f32_cuda(const float* emb, float* res_hc, int hc, int hidden, cudaStream_t stream) {
  hc_init_repeat_batched_f32_cuda(emb, res_hc, 1, hc, hidden, stream);
}

void grouped_rmsnorm_batched_f32_cuda(const float* x, const float* weight, float* out, int m, int groups, int group_dim,
                                      float eps, cudaStream_t stream) {
  if (m <= 0 || groups <= 0 || group_dim <= 0) return;
  grouped_rmsnorm_batched_kernel<<<dim3(groups, m), 256, 0, stream>>>(x, weight, out, m, groups, group_dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void grouped_rmsnorm_f32_cuda(const float* x, const float* weight, float* out, int groups, int group_dim, float eps,
                              cudaStream_t stream) {
  grouped_rmsnorm_batched_f32_cuda(x, weight, out, 1, groups, group_dim, eps, stream);
}

void hc_silu_scale_inplace_f32_cuda(float* lo, int n, int hc, cudaStream_t stream) {
  if (n <= 0) return;
  hc_silu_scale_kernel<<<(n + 255) / 256, 256, 0, stream>>>(lo, n, 1.0f / static_cast<float>(hc));
  CUDA_CHECK(cudaGetLastError());
}

void hc_gate_collapse_batched_f32_cuda(const float* xn, const float* gate, float* mixed, int m, int hc, int hidden,
                                       cudaStream_t stream) {
  if (m <= 0 || hc <= 0 || hidden <= 0) return;
  hc_gate_collapse_batched_kernel<<<dim3((hidden + 255) / 256, m), 256, 0, stream>>>(xn, gate, mixed, m, hc, hidden);
  CUDA_CHECK(cudaGetLastError());
}

void hc_gate_collapse_f32_cuda(const float* xn, const float* gate, float* mixed, int hc, int hidden,
                               cudaStream_t stream) {
  hc_gate_collapse_batched_f32_cuda(xn, gate, mixed, 1, hc, hidden, stream);
}

void hc_combine_batched_f32_cuda(const float* residual, const float* block_out, const float* inject, float* out, int m,
                                 int hc, int hidden, cudaStream_t stream) {
  if (m <= 0 || hc <= 0 || hidden <= 0) return;
  const int hc_dim = hc * hidden;
  hc_combine_batched_kernel<<<dim3((hc_dim + 255) / 256, m), 256, 0, stream>>>(residual, block_out, inject, out, m, hc,
                                                                               hidden);
  CUDA_CHECK(cudaGetLastError());
}

void hc_combine_f32_cuda(const float* residual, const float* block_out, const float* inject, float* out, int hc,
                         int hidden, cudaStream_t stream) {
  hc_combine_batched_f32_cuda(residual, block_out, inject, out, 1, hc, hidden, stream);
}

void ple_gate_value_batched_f32_cuda(const float* key, const float* query, const float* value, float* gated, int m,
                                     int hc, int hidden, cudaStream_t stream) {
  if (m <= 0 || hc <= 0 || hidden <= 0) return;
  ple_gate_value_batched_kernel<<<dim3(hc, m), 256, 0, stream>>>(key, query, value, gated, m, hc, hidden);
  CUDA_CHECK(cudaGetLastError());
}

void ple_gate_value_f32_cuda(const float* key, const float* query, const float* value, float* gated, int hc, int hidden,
                             cudaStream_t stream) {
  ple_gate_value_batched_f32_cuda(key, query, value, gated, 1, hc, hidden, stream);
}

void ple_conv_residual_prefill_f32_cuda(const float* hidden_in, const float* gated, const float* normed,
                                        const float* w_conv1d, float* ple_conv_state, float* hidden_out, int m,
                                        int hc_dim, int kern, int dil, cudaStream_t stream) {
  if (m <= 0 || hc_dim <= 0) return;
  const int hist = (kern > 1 && dil > 0) ? (kern - 1) * dil : 0;
  ple_conv_residual_prefill_kernel<<<(hc_dim + 255) / 256, 256, 0, stream>>>(hidden_in, gated, normed, w_conv1d,
                                                                             ple_conv_state, hidden_out, m, hc_dim,
                                                                             kern, dil, hist);
  CUDA_CHECK(cudaGetLastError());
}

void ple_conv_residual_step_f32_cuda(const float* hidden_in, const float* gated, const float* normed,
                                     const float* w_conv1d, float* ple_conv_state, float* hidden_out, int hc_dim,
                                     int kern, int dil, cudaStream_t stream) {
  ple_conv_residual_prefill_f32_cuda(hidden_in, gated, normed, w_conv1d, ple_conv_state, hidden_out, 1, hc_dim, kern,
                                     dil, stream);
}

void ple_conv_residual_ring_prefill_f32_cuda(const float* hidden_in, const float* gated, const float* normed,
                                             const float* w_conv1d, float* ple_conv_ring, float* hidden_out, int m,
                                             int hc_dim, int kern, int dil, std::int64_t ring_pos,
                                             cudaStream_t stream) {
  if (m <= 0 || hc_dim <= 0) return;
  if (ring_pos < 0 || kern < 1 || dil < 1) {
    throw std::invalid_argument("ple_conv_residual_ring_prefill_f32_cuda requires ring_pos >= 0, kern >= 1, dil >= 1");
  }
  if (m > 1 && hidden_out == normed) {
    throw std::invalid_argument("ple_conv_residual_ring_prefill_f32_cuda does not support in-place hidden_out == normed for m > 1");
  }
  const unsigned int gx = static_cast<unsigned int>((hc_dim + 255) / 256);
  if (m == 1) {
    ple_conv_residual_ring_step_kernel<<<gx, 256, 0, stream>>>(hidden_in, gated, normed, w_conv1d, ple_conv_ring,
                                                               hidden_out, hc_dim, kern, dil, ring_pos);
  } else {
    const unsigned int gy = std::min<unsigned int>(65535u, static_cast<unsigned int>((m + 15) / 16));
    ple_conv_residual_ring_prefill_2d_kernel<<<dim3(gx, gy), 256, 0, stream>>>(
        hidden_in, gated, normed, w_conv1d, ple_conv_ring, hidden_out, m, hc_dim, kern, dil, ring_pos);
    ple_conv_residual_ring_update_kernel<<<gx, 256, 0, stream>>>(normed, ple_conv_ring, m, hc_dim, kern, dil, ring_pos);
  }
  CUDA_CHECK(cudaGetLastError());
}

void gdn_conv1d_silu_ring_prefill_f32_cuda(const float* qkv_mixed, const float* ssm_conv_weight, float* conv_state_ring,
                                           float* out_seq, int m, int conv_dim, int conv_kernel, cudaStream_t stream) {
  if (m <= 0 || conv_dim <= 0) return;
  if (conv_kernel < 1 || conv_kernel > 8) {
    throw std::invalid_argument("gdn_conv1d_silu_ring_prefill_f32_cuda: unsupported conv_kernel");
  }
  if (m > 1 && out_seq == qkv_mixed) {
    throw std::invalid_argument("gdn_conv1d_silu_ring_prefill_f32_cuda does not support in-place out_seq == qkv_mixed for m > 1");
  }
  const unsigned int gx = static_cast<unsigned int>((conv_dim + 255) / 256);
  if (m == 1) {
    gdn_conv1d_silu_ring_step_kernel<<<gx, 256, 0, stream>>>(qkv_mixed, ssm_conv_weight, conv_state_ring, out_seq,
                                                             conv_dim, conv_kernel);
  } else {
    const unsigned int gy = std::min<unsigned int>(65535u, static_cast<unsigned int>((m + 15) / 16));
    gdn_conv1d_silu_ring_prefill_2d_kernel<<<dim3(gx, gy), 256, 0, stream>>>(qkv_mixed, ssm_conv_weight, conv_state_ring,
                                                                            out_seq, m, conv_dim, conv_kernel);
    gdn_conv1d_silu_ring_update_kernel<<<gx, 256, 0, stream>>>(qkv_mixed, conv_state_ring, m, conv_dim, conv_kernel);
  }
  CUDA_CHECK(cudaGetLastError());
}

void gdn_prefill_sigmoid_f32_cuda(const float* qkv_mixed, const float* z_vdim, const float* alpha_vheads,
                                  const float* beta_raw_vheads, const float* ssm_conv_weight, const float* ssm_dt_bias,
                                  const float* ssm_a_neg, const float* ssm_norm_weight, float rms_eps, int m,
                                  int conv_kernel, int num_k_heads, int num_v_heads, int head_dim, float* conv_state,
                                  float* recurrent_state, float* conv_tmp, float* out_vdim, cudaStream_t stream,
                                  bool use_conv_ring, bool repeat_interleave) {
  if (m <= 0) return;
  const int k_dim_total = num_k_heads * head_dim;
  const int v_dim_total = num_v_heads * head_dim;
  const int conv_dim = 2 * k_dim_total + v_dim_total;

  if (use_conv_ring && conv_kernel >= 2 && conv_kernel <= 8) {
    gdn_conv1d_silu_ring_prefill_f32_cuda(qkv_mixed, ssm_conv_weight, conv_state, conv_tmp, m, conv_dim, conv_kernel,
                                          stream);
  } else {
    gdn_conv1d_silu_prefill_kernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(qkv_mixed, ssm_conv_weight, conv_state,
                                                                               conv_tmp, m, conv_dim, conv_kernel);
  }
  gdn_l2_norm_heads_prefill_kernel<<<dim3(m, 2 * num_k_heads), 256, 0, stream>>>(
      conv_tmp, m, conv_dim, 2 * num_k_heads, head_dim, rms_eps, repeat_interleave);
  CUDA_CHECK(cudaGetLastError());

  int m_done = 0;
#if !(defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP)
  if (gdn_tc_prefill_enabled_by_env() && m >= kGdnTcBT && head_dim == kGdnTcD && num_k_heads > 0 &&
      num_v_heads == kGdnTcQkGroup * num_k_heads && ((reinterpret_cast<std::uintptr_t>(conv_tmp) & 15u) == 0u)) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    auto query_tc_ptx = []() -> int {
      cudaFuncAttributes a_prep{}, a_scan{};
      if (cudaFuncGetAttributes(&a_prep, gdn_tc_chunk_prepare_kernel) != cudaSuccess ||
          cudaFuncGetAttributes(&a_scan, gdn_tc_chunk_scan_kernel) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;  // Do not poison process-wide cache on transient attribute query failure.
      }
      return (a_prep.ptxVersion >= 80 && a_scan.ptxVersion >= 80 && a_prep.binaryVersion >= 80 &&
              a_scan.binaryVersion >= 80)
                 ? 1
                 : -1;
    };
    int cc_major = 0;
    int max_optin = 0;
    int mp_state = 0;
    int tc_ptx_state = 0;
    if (dev >= 0 && dev < kMaxCachedCudaDevices) {
      cc_major = g_gdn_cc_major[dev].load(std::memory_order_relaxed);
      if (cc_major == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
        g_gdn_cc_major[dev].store(cc_major, std::memory_order_relaxed);
      }
      max_optin = g_gdn_max_optin_smem[dev].load(std::memory_order_relaxed);
      if (max_optin == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        g_gdn_max_optin_smem[dev].store(max_optin, std::memory_order_relaxed);
      }
      mp_state = g_gdn_mempool_ok[dev].load(std::memory_order_relaxed);
      if (mp_state == 0) {
        int mp_ok = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&mp_ok, cudaDevAttrMemoryPoolsSupported, dev));
        mp_state = mp_ok ? 1 : -1;
        g_gdn_mempool_ok[dev].store(mp_state, std::memory_order_relaxed);
      }
      tc_ptx_state = g_gdn_tc_ptx_ok[dev].load(std::memory_order_relaxed);
      if (tc_ptx_state == 0) {
        tc_ptx_state = query_tc_ptx();
        if (tc_ptx_state != 0) g_gdn_tc_ptx_ok[dev].store(tc_ptx_state, std::memory_order_relaxed);
      }
    } else {
      CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
      CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
      int mp_ok = 0;
      CUDA_CHECK(cudaDeviceGetAttribute(&mp_ok, cudaDevAttrMemoryPoolsSupported, dev));
      mp_state = mp_ok ? 1 : -1;
      tc_ptx_state = query_tc_ptx();
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err != cudaSuccess) (void)cudaGetLastError();
    const bool not_capturing = (cap_err == cudaSuccess) && (cap_status == cudaStreamCaptureStatusNone);
    if (cc_major >= 8 && tc_ptx_state > 0 && mp_state > 0 && not_capturing && max_optin >= GdnTcScanSmem::kTotalBytes) {
      const bool need_cfg = (dev < 0 || dev >= kMaxCachedCudaDevices) ||
                            (g_gdn_tc_smem_configured[dev].load(std::memory_order_relaxed) == 0);
      if (need_cfg) {
        CUDA_CHECK(cudaFuncSetAttribute(gdn_tc_chunk_prepare_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        GdnTcPrepareSmem::kTotalBytes));
        CUDA_CHECK(cudaFuncSetAttribute(gdn_tc_chunk_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        GdnTcScanSmem::kTotalBytes));
        if (dev >= 0 && dev < kMaxCachedCudaDevices) {
          g_gdn_tc_smem_configured[dev].store(1, std::memory_order_relaxed);
        }
      }

      const int m_tc = (m / kGdnTcBT) * kGdnTcBT;
      const int max_chunks = std::min(kGdnTcStripeTokens, m_tc) / kGdnTcBT;
      auto align256 = [](std::size_t n) noexcept -> std::size_t { return (n + 255u) & ~std::size_t(255u); };
      const std::size_t qn_bytes = align256(static_cast<std::size_t>(max_chunks) * num_k_heads * kGdnTcBT * kGdnTcD * 2u);
      const std::size_t kn_bytes = qn_bytes;
      const std::size_t u_bytes = align256(static_cast<std::size_t>(max_chunks) * num_v_heads * kGdnTcBT * kGdnTcD * 2u);
      const std::size_t w_bytes = u_bytes;
      const std::size_t aqk_bytes = align256(static_cast<std::size_t>(max_chunks) * num_v_heads * kGdnTcBT * kGdnTcBT * 2u);
      const std::size_t eg_bytes = align256(static_cast<std::size_t>(max_chunks) * num_v_heads * kGdnTcBT * 4u);
      const std::size_t ekd_bytes = eg_bytes;
      const std::size_t dlast_bytes = align256(static_cast<std::size_t>(max_chunks) * num_v_heads * 4u);
      const std::size_t total_ws = qn_bytes + kn_bytes + u_bytes + w_bytes + aqk_bytes + eg_bytes + ekd_bytes + dlast_bytes;

      void* ws_raw = nullptr;
      const cudaError_t ws_err = cudaMallocAsync(&ws_raw, total_ws, stream);
      if (ws_err == cudaSuccess) {
        auto* p = static_cast<unsigned char*>(ws_raw);
        GdnTcChunkBuffers ws{};
        ws.qn = reinterpret_cast<__nv_bfloat16*>(p);
        p += qn_bytes;
        ws.kn = reinterpret_cast<__nv_bfloat16*>(p);
        p += kn_bytes;
        ws.U = reinterpret_cast<__nv_bfloat16*>(p);
        p += u_bytes;
        ws.W = reinterpret_cast<__nv_bfloat16*>(p);
        p += w_bytes;
        ws.aqk = reinterpret_cast<__nv_bfloat16*>(p);
        p += aqk_bytes;
        ws.eg = reinterpret_cast<float*>(p);
        p += eg_bytes;
        ws.ekd = reinterpret_cast<float*>(p);
        p += ekd_bytes;
        ws.dlast = reinterpret_cast<float*>(p);

        for (int off = 0; off < m_tc; off += kGdnTcStripeTokens) {
          const int stripe = std::min(kGdnTcStripeTokens, m_tc - off);
          const int chunks = stripe / kGdnTcBT;
          gdn_tc_chunk_prepare_kernel<<<dim3(chunks, num_k_heads), kGdnTcThreads, GdnTcPrepareSmem::kTotalBytes, stream>>>(
              conv_tmp + static_cast<std::size_t>(off) * conv_dim, alpha_vheads + static_cast<std::size_t>(off) * num_v_heads,
              beta_raw_vheads + static_cast<std::size_t>(off) * num_v_heads, ssm_dt_bias, ssm_a_neg, num_k_heads,
              num_v_heads, repeat_interleave, ws);
          gdn_tc_chunk_scan_kernel<<<dim3(num_v_heads, kGdnTcD / kGdnTcVTile), kGdnTcThreads, GdnTcScanSmem::kTotalBytes,
                                     stream>>>(recurrent_state, out_vdim + static_cast<std::size_t>(off) * v_dim_total,
                                               ws, chunks, num_k_heads, num_v_heads, repeat_interleave);
        }
        gdn_rmsnorm_sigmoid_gate_inplace_kernel<<<dim3(m_tc, num_v_heads), kGdnTcD, 0, stream>>>(
            out_vdim, z_vdim, ssm_norm_weight, rms_eps, m_tc, num_v_heads);
        CUDA_CHECK(cudaFreeAsync(ws_raw, stream));
        g_gdn_tc_prefill_launches.fetch_add(1u, std::memory_order_relaxed);
        m_done = m_tc;
      } else if (ws_err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();  // Clear OOM and fall through cleanly to scalar SMEM path.
      } else {
        CUDA_CHECK(ws_err);
      }
    }
  }
#endif

  const int m_rem = m - m_done;
  if (m_rem <= 0) {
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const float* const conv_rem = conv_tmp + static_cast<std::size_t>(m_done) * conv_dim;
  const float* const z_rem = z_vdim + static_cast<std::size_t>(m_done) * v_dim_total;
  const float* const alpha_rem = alpha_vheads + static_cast<std::size_t>(m_done) * num_v_heads;
  const float* const beta_rem = beta_raw_vheads + static_cast<std::size_t>(m_done) * num_v_heads;
  float* const out_rem = out_vdim + static_cast<std::size_t>(m_done) * v_dim_total;

  const int threads = (head_dim <= 128) ? 128 : select_block_threads(head_dim);
  const std::size_t vec_smem = static_cast<std::size_t>(3 * head_dim) * sizeof(float);
  const std::size_t state_smem =
      static_cast<std::size_t>(head_dim) * static_cast<std::size_t>(head_dim) * sizeof(float);
  const std::size_t total_dyn_smem = state_smem + vec_smem;

  bool use_smem = false;
  if (m_rem > 1 && head_dim <= 128) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    int max_optin = 0;
    if (dev >= 0 && dev < kMaxCachedCudaDevices) {
      max_optin = g_gdn_max_optin_smem[dev].load(std::memory_order_relaxed);
      if (max_optin == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        g_gdn_max_optin_smem[dev].store(max_optin, std::memory_order_relaxed);
      }
    } else {
      CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    }

    int static_smem = g_gdn_static_smem.load(std::memory_order_relaxed);
    if (static_smem < 0) {
      cudaFuncAttributes attr{};
      CUDA_CHECK(cudaFuncGetAttributes(&attr, gdn_delta_sigmoid_prefill_kernel<true>));
      static_smem = static_cast<int>(attr.sharedSizeBytes);
      g_gdn_static_smem.store(static_smem, std::memory_order_relaxed);
    }

    if (static_cast<std::size_t>(static_smem) + total_dyn_smem <= static_cast<std::size_t>(max_optin)) {
      const int want = static_cast<int>(total_dyn_smem);
      if (dev >= 0 && dev < kMaxCachedCudaDevices) {
        int cur = g_gdn_configured_smem[dev].load(std::memory_order_relaxed);
        if (want > cur) {
          CUDA_CHECK(cudaFuncSetAttribute(gdn_delta_sigmoid_prefill_kernel<true>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, want));
          while (want > cur && !g_gdn_configured_smem[dev].compare_exchange_weak(cur, want, std::memory_order_relaxed)) {
          }
        }
      } else {
        CUDA_CHECK(cudaFuncSetAttribute(gdn_delta_sigmoid_prefill_kernel<true>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, want));
      }
      use_smem = true;
    }
  }

  if (use_smem) {
    gdn_delta_sigmoid_prefill_kernel<true><<<num_v_heads, threads, total_dyn_smem, stream>>>(
        conv_rem, z_rem, alpha_rem, beta_rem, ssm_dt_bias, ssm_a_neg, ssm_norm_weight, rms_eps, m_rem,
        num_k_heads, num_v_heads, head_dim, recurrent_state, out_rem, repeat_interleave);
  } else {
    gdn_delta_sigmoid_prefill_kernel<false><<<num_v_heads, threads, vec_smem, stream>>>(
        conv_rem, z_rem, alpha_rem, beta_rem, ssm_dt_bias, ssm_a_neg, ssm_norm_weight, rms_eps, m_rem,
        num_k_heads, num_v_heads, head_dim, recurrent_state, out_rem, repeat_interleave);
  }
  CUDA_CHECK(cudaGetLastError());
}

void gdn_step_sigmoid_f32_cuda(const float* qkv_mixed, const float* z_vdim, const float* alpha_vheads,
                               const float* beta_raw_vheads, const float* ssm_conv_weight, const float* ssm_dt_bias,
                               const float* ssm_a_neg, const float* ssm_norm_weight, float rms_eps, int conv_kernel,
                               int num_k_heads, int num_v_heads, int head_dim, float* conv_state,
                               float* recurrent_state, float* conv_tmp, float* out_vdim, cudaStream_t stream,
                               bool repeat_interleave) {
  gdn_prefill_sigmoid_f32_cuda(qkv_mixed, z_vdim, alpha_vheads, beta_raw_vheads, ssm_conv_weight, ssm_dt_bias,
                               ssm_a_neg, ssm_norm_weight, rms_eps, 1, conv_kernel, num_k_heads, num_v_heads, head_dim,
                               conv_state, recurrent_state, conv_tmp, out_vdim, stream, false, repeat_interleave);
}

std::uint64_t gdn_tc_prefill_launch_count_cuda() noexcept {
  return g_gdn_tc_prefill_launches.load(std::memory_order_relaxed);
}

bool gdn_tc_prefill_supported_cuda() noexcept {
#if !(defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP)
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  int cc_major = 0, max_optin = 0, mp_ok = 0;
  if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&mp_ok, cudaDevAttrMemoryPoolsSupported, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cc_major < 8 || mp_ok == 0 || max_optin < GdnTcScanSmem::kTotalBytes) return false;
  cudaFuncAttributes a_prep{}, a_scan{};
  if (cudaFuncGetAttributes(&a_prep, gdn_tc_chunk_prepare_kernel) != cudaSuccess ||
      cudaFuncGetAttributes(&a_scan, gdn_tc_chunk_scan_kernel) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return a_prep.ptxVersion >= 80 && a_scan.ptxVersion >= 80 && a_prep.binaryVersion >= 80 &&
         a_scan.binaryVersion >= 80;
#else
  return false;
#endif
}

void qsa_select_top_k_positions_cuda(const float* block_scores, int n_blocks, int compress_ratio, int pos, int width,
                                     std::int32_t* selected_positions_out, cudaStream_t stream) {
  if (width <= 0 || pos < 0 || compress_ratio <= 0) return;
  qsa_select_top_k_kernel<<<1, 256, 0, stream>>>(block_scores, n_blocks, compress_ratio, pos, width,
                                                 selected_positions_out);
  CUDA_CHECK(cudaGetLastError());
}

void qsa_select_policy_positions_cuda(const float* block_scores, int n_blocks, int compress_ratio, int pos,
                                      int top_k_budget, int pad_width, int sink_tokens, int local_tokens,
                                      std::int32_t* selected_positions_out, cudaStream_t stream) {
  if (pad_width <= 0 || pos < 0 || compress_ratio <= 0) return;
  qsa_select_policy_kernel<<<1, 256, 0, stream>>>(block_scores, n_blocks, compress_ratio, pos, top_k_budget, pad_width,
                                                  sink_tokens, local_tokens, selected_positions_out);
  CUDA_CHECK(cudaGetLastError());
}

void qsa_indexer_append_and_score_f32_cuda(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                           const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                           int idx_heads, int idx_dim, int compress_ratio, int pos, float* idx_k_cache,
                                           float* block_scores_out, cudaStream_t stream) {
  qsa_indexer_append_and_score_impl<float>(q_idx_raw, k_idx_raw, idx_q_norm, idx_k_norm, rms_eps, rope_theta,
                                           rotary_dim, idx_heads, idx_dim, compress_ratio, pos, idx_k_cache,
                                           block_scores_out, stream, -1, nullptr);
}

void qsa_indexer_append_and_score_bf16_cuda(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                            const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                            int idx_heads, int idx_dim, int compress_ratio, int pos,
                                            __nv_bfloat16* idx_k_cache, float* block_scores_out, cudaStream_t stream,
                                            std::int64_t rope_pos, const std::int64_t* slot_rope_pos_dev) {
  qsa_indexer_append_and_score_impl<__nv_bfloat16>(q_idx_raw, k_idx_raw, idx_q_norm, idx_k_norm, rms_eps, rope_theta,
                                                   rotary_dim, idx_heads, idx_dim, compress_ratio, pos, idx_k_cache,
                                                   block_scores_out, stream, rope_pos, slot_rope_pos_dev);
}

std::size_t qsa_indexer_prefill_work_floats(int m, int max_n_blocks, int idx_heads, int idx_dim) noexcept {
  if (m <= 0 || max_n_blocks <= 0 || idx_heads <= 0 || idx_dim <= 0) return 0u;
  const std::size_t k_elems =
      align4_floats(static_cast<std::size_t>(max_n_blocks) * static_cast<std::size_t>(idx_dim));
  const std::size_t q_elems = align4_floats(static_cast<std::size_t>(m) * static_cast<std::size_t>(idx_heads) *
                                            static_cast<std::size_t>(idx_dim));
  const std::size_t s_elems = static_cast<std::size_t>(m) * static_cast<std::size_t>(max_n_blocks);
  return k_elems + q_elems + s_elems;
}

void qsa_indexer_prefill_select_f32_cuda(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                         const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                         int idx_heads, int idx_dim, int compress_ratio, int top_k_budget, int m,
                                         int pos_offset, float* idx_k_cache, float* block_scores_scratch,
                                         std::int32_t* selected_positions_out, int sel_stride, cudaStream_t stream,
                                         std::int64_t rope_pos_offset, float* qsa_work_scratch,
                                         std::size_t qsa_work_floats) {
  qsa_indexer_prefill_select_impl<float>(q_idx_raw, k_idx_raw, idx_q_norm, idx_k_norm, rms_eps, rope_theta, rotary_dim,
                                         idx_heads, idx_dim, compress_ratio, top_k_budget, m, pos_offset, idx_k_cache,
                                         block_scores_scratch, selected_positions_out, sel_stride, stream,
                                         rope_pos_offset, nullptr, qsa_work_scratch, qsa_work_floats);
}

void qsa_indexer_prefill_select_bf16_cuda(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                          const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                          int idx_heads, int idx_dim, int compress_ratio, int top_k_budget, int m,
                                          int pos_offset, __nv_bfloat16* idx_k_cache, float* block_scores_scratch,
                                          std::int32_t* selected_positions_out, int sel_stride, cudaStream_t stream,
                                          std::int64_t rope_pos_offset, const std::int64_t* slot_rope_pos_dev,
                                          float* qsa_work_scratch, std::size_t qsa_work_floats) {
  qsa_indexer_prefill_select_impl<__nv_bfloat16>(q_idx_raw, k_idx_raw, idx_q_norm, idx_k_norm, rms_eps, rope_theta,
                                                 rotary_dim, idx_heads, idx_dim, compress_ratio, top_k_budget, m,
                                                 pos_offset, idx_k_cache, block_scores_scratch, selected_positions_out,
                                                 sel_stride, stream, rope_pos_offset, slot_rope_pos_dev,
                                                 qsa_work_scratch, qsa_work_floats);
}

void full_attn_qsa_step_f32_cuda(const float* q_with_gate, const float* k_raw, const float* v_raw,
                                 const float* q_norm_w, const float* k_norm_w, float rms_eps, float rope_theta,
                                 int num_heads, int num_kv_heads, int head_dim, int rotary_dim, int pos,
                                 const int32_t* selected_positions, int num_selected, float* k_cache, float* v_cache,
                                 float* q_scratch, float* gate_scratch, float* out_attn, cudaStream_t stream) {
  full_attn_qsa_step_impl<float>(q_with_gate, k_raw, v_raw, q_norm_w, k_norm_w, rms_eps, rope_theta, num_heads,
                                 num_kv_heads, head_dim, rotary_dim, pos, selected_positions, num_selected, k_cache,
                                 v_cache, q_scratch, gate_scratch, out_attn, stream, -1);
}

void full_attn_qsa_step_bf16_cuda(const float* q_with_gate, const float* k_raw, const float* v_raw,
                                  const float* q_norm_w, const float* k_norm_w, float rms_eps, float rope_theta,
                                  int num_heads, int num_kv_heads, int head_dim, int rotary_dim, int pos,
                                  const int32_t* selected_positions, int num_selected, __nv_bfloat16* k_cache,
                                  __nv_bfloat16* v_cache, float* q_scratch, float* gate_scratch, float* out_attn,
                                  cudaStream_t stream, std::int64_t rope_pos) {
  full_attn_qsa_step_impl<__nv_bfloat16>(q_with_gate, k_raw, v_raw, q_norm_w, k_norm_w, rms_eps, rope_theta, num_heads,
                                         num_kv_heads, head_dim, rotary_dim, pos, selected_positions, num_selected,
                                         k_cache, v_cache, q_scratch, gate_scratch, out_attn, stream, rope_pos);
}

void qsa_indexer_pooled_prefill_select_f32_cuda(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                                const float* idx_k_norm, float rms_eps, float rope_theta,
                                                int rotary_dim, int idx_heads, int idx_dim, int compress_ratio,
                                                int top_k_budget, int m, int pos_offset, float* idx_k_cache,
                                                float* idx_k_pooled_cache, int* pooled_valid_blocks_inout,
                                                float* block_scores_scratch, std::int32_t* selected_positions_out,
                                                int sel_stride, cudaStream_t stream, std::int64_t rope_pos_offset,
                                                float* qsa_work_scratch, std::size_t qsa_work_floats,
                                                bool exact_tail_only, int sink_tokens, int local_tokens) {
  qsa_indexer_pooled_prefill_select_impl<float>(q_idx_raw, k_idx_raw, idx_q_norm, idx_k_norm, rms_eps, rope_theta,
                                                rotary_dim, idx_heads, idx_dim, compress_ratio, top_k_budget, m,
                                                pos_offset, idx_k_cache, idx_k_pooled_cache, pooled_valid_blocks_inout,
                                                block_scores_scratch, selected_positions_out, sel_stride, stream,
                                                rope_pos_offset, nullptr, qsa_work_scratch, qsa_work_floats,
                                                exact_tail_only, sink_tokens, local_tokens);
}

void qsa_indexer_pooled_prefill_select_bf16_cuda(const float* q_idx_raw, const float* k_idx_raw,
                                                 const float* idx_q_norm, const float* idx_k_norm, float rms_eps,
                                                 float rope_theta, int rotary_dim, int idx_heads, int idx_dim,
                                                 int compress_ratio, int top_k_budget, int m, int pos_offset,
                                                 __nv_bfloat16* idx_k_cache, float* idx_k_pooled_cache,
                                                 int* pooled_valid_blocks_inout, float* block_scores_scratch,
                                                 std::int32_t* selected_positions_out, int sel_stride,
                                                 cudaStream_t stream, std::int64_t rope_pos_offset,
                                                 const std::int64_t* slot_rope_pos_dev, float* qsa_work_scratch,
                                                 std::size_t qsa_work_floats, bool exact_tail_only, int sink_tokens,
                                                 int local_tokens) {
  qsa_indexer_pooled_prefill_select_impl<__nv_bfloat16>(
      q_idx_raw, k_idx_raw, idx_q_norm, idx_k_norm, rms_eps, rope_theta, rotary_dim, idx_heads, idx_dim, compress_ratio,
      top_k_budget, m, pos_offset, idx_k_cache, idx_k_pooled_cache, pooled_valid_blocks_inout, block_scores_scratch,
      selected_positions_out, sel_stride, stream, rope_pos_offset, slot_rope_pos_dev, qsa_work_scratch,
      qsa_work_floats, exact_tail_only, sink_tokens, local_tokens);
}

void full_attn_qsa_prefill_f32_cuda(const float* q_with_gate, const float* k_raw, const float* v_raw,
                                    const float* q_norm_w, const float* k_norm_w, float rms_eps, float rope_theta,
                                    int num_heads, int num_kv_heads, int head_dim, int rotary_dim, int m,
                                    int pos_offset, const std::int32_t* selected_positions_table, int sel_stride,
                                    int sparse_width, float* k_cache, float* v_cache, float* q_scratch,
                                    float* gate_scratch, float* out_attn, cudaStream_t stream,
                                    std::int64_t rope_pos_offset, float* split_scratch,
                                    std::size_t split_scratch_floats) {
  full_attn_qsa_prefill_impl<float>(q_with_gate, k_raw, v_raw, q_norm_w, k_norm_w, rms_eps, rope_theta, num_heads,
                                    num_kv_heads, head_dim, rotary_dim, m, pos_offset, selected_positions_table,
                                    sel_stride, sparse_width, k_cache, v_cache, q_scratch, gate_scratch, out_attn,
                                    stream, rope_pos_offset, nullptr, split_scratch, split_scratch_floats);
}

void full_attn_qsa_prefill_bf16_cuda(const float* q_with_gate, const float* k_raw, const float* v_raw,
                                     const float* q_norm_w, const float* k_norm_w, float rms_eps, float rope_theta,
                                     int num_heads, int num_kv_heads, int head_dim, int rotary_dim, int m,
                                     int pos_offset, const std::int32_t* selected_positions_table, int sel_stride,
                                     int sparse_width, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, float* q_scratch,
                                     float* gate_scratch, float* out_attn, cudaStream_t stream,
                                     std::int64_t rope_pos_offset, float* q_pre_rope_out, float* split_scratch,
                                     std::size_t split_scratch_floats) {
  full_attn_qsa_prefill_impl<__nv_bfloat16>(q_with_gate, k_raw, v_raw, q_norm_w, k_norm_w, rms_eps, rope_theta,
                                            num_heads, num_kv_heads, head_dim, rotary_dim, m, pos_offset,
                                            selected_positions_table, sel_stride, sparse_width, k_cache, v_cache,
                                            q_scratch, gate_scratch, out_attn, stream, rope_pos_offset, q_pre_rope_out,
                                            split_scratch, split_scratch_floats);
}

void full_attn_qsa_prefill_q4_cuda(const float* q_with_gate, const float* k_raw, const float* v_raw,
                                   const float* q_norm_w, const float* k_norm_w, float rms_eps, float rope_theta,
                                   int num_heads, int num_kv_heads, int head_dim, int rotary_dim, int m, int pos_offset,
                                   const std::int32_t* selected_positions_table, int sel_stride, int sparse_width,
                                   std::uint8_t* k_cache_q4, std::uint8_t* v_cache_q4, float* q_scratch,
                                   float* gate_scratch, float* out_attn, cudaStream_t stream,
                                   std::int64_t rope_pos_offset, float* split_scratch,
                                   std::size_t split_scratch_floats) {
  if (m <= 0) return;
  if (head_dim != 256 || (rotary_dim & 1) != 0 || num_kv_heads <= 0 || num_heads <= 0 ||
      (num_heads % num_kv_heads) != 0) {
    throw std::invalid_argument("full_attn_qsa_prefill_q4_cuda requires head_dim == 256 and valid GQA heads");
  }
  if (((reinterpret_cast<std::uintptr_t>(q_scratch) & 15u) != 0u) ||
      ((reinterpret_cast<std::uintptr_t>(gate_scratch) & 15u) != 0u) ||
      ((reinterpret_cast<std::uintptr_t>(out_attn) & 15u) != 0u)) {
    throw std::invalid_argument("full_attn_qsa_prefill_q4_cuda requires 16-byte aligned q/gate/out buffers");
  }
  const int threads = 256;
  const std::size_t kv_smem = static_cast<std::size_t>(2 * head_dim) * sizeof(float);
  full_attn_prep_q_batched_kernel<<<dim3(num_heads, m), threads, 0, stream>>>(
      q_with_gate, q_norm_w, rms_eps, rope_theta, num_heads, head_dim, rotary_dim, m, pos_offset, rope_pos_offset,
      q_scratch, gate_scratch, nullptr);
  full_attn_prep_kv_q4_batched_kernel<<<dim3(num_kv_heads, m), threads, kv_smem, stream>>>(
      k_raw, v_raw, k_norm_w, rms_eps, rope_theta, num_kv_heads, head_dim, rotary_dim, m, pos_offset, rope_pos_offset,
      k_cache_q4, v_cache_q4);

  const bool is_sparse_m1 =
      (m == 1 && selected_positions_table != nullptr && sparse_width > 0 && (pos_offset + 1) > sparse_width);
  const int n_sel_m1 = is_sparse_m1 ? sparse_width : (pos_offset + 1);
  const bool use_splitk = (m == 1 && n_sel_m1 >= 128 && split_scratch != nullptr &&
                           split_scratch_floats >= qsa_decode_splitk_scratch_floats(num_heads) &&
                           ((reinterpret_cast<std::uintptr_t>(split_scratch) & 15u) == 0u));
  if (use_splitk) {
    const std::int32_t* sel_ptr = is_sparse_m1 ? selected_positions_table : nullptr;
    full_attn_gqa_q4_decode_splitk_hd256_kernel<<<dim3(num_heads, kQsaDecodeSplits), 32, 0, stream>>>(
        q_scratch, k_cache_q4, v_cache_q4, sel_ptr, n_sel_m1, num_heads, num_kv_heads, split_scratch);
    full_attn_gqa_splitk_combine_hd256_kernel<<<num_heads, 256, 0, stream>>>(split_scratch, gate_scratch, num_heads,
                                                                             out_attn);
  } else if (m >= 4) {
    full_attn_gqa_q4_prefill_hd256_kernel<<<dim3((num_heads + 3) / 4, m), 128, 0, stream>>>(
        q_scratch, gate_scratch, k_cache_q4, v_cache_q4, selected_positions_table, sel_stride, sparse_width, m,
        pos_offset, num_heads, num_kv_heads, out_attn);
  } else {
    full_attn_gqa_q4_prefill_hd256_kernel<<<dim3(num_heads, m), 32, 0, stream>>>(
        q_scratch, gate_scratch, k_cache_q4, v_cache_q4, selected_positions_table, sel_stride, sparse_width, m,
        pos_offset, num_heads, num_kv_heads, out_attn);
  }
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_unrotate_k_bf16_to_f32_cuda(const __nv_bfloat16* k_cache, const std::int64_t* old_rope_pos_dev,
                                          int slot_begin, int count, int num_kv_heads, int head_dim, int rotary_dim,
                                          float rope_theta, float* k_pre_rope_out, cudaStream_t stream) {
  if (count <= 0) return;
  if (slot_begin < 0 || num_kv_heads <= 0 || head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim ||
      (rotary_dim & 1) != 0) {
    throw std::invalid_argument("qwen4exp_unrotate_k_bf16_to_f32_cuda: invalid shape");
  }
  const int kv_stride = num_kv_heads * head_dim;
  unrotate_k_bf16_to_f32_kernel<<<dim3(count, (kv_stride + 255) / 256), 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(k_cache), old_rope_pos_dev, slot_begin, count, num_kv_heads, head_dim,
      rotary_dim, rope_theta, k_pre_rope_out);
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_rerotate_copy_k_bf16_cuda(const __nv_bfloat16* src_k_cache, const int* src_slots_dev,
                                        const std::int64_t* delta_pos_dev, int count, int num_kv_heads, int head_dim,
                                        int rotary_dim, float rope_theta, __nv_bfloat16* dst_k_cache,
                                        cudaStream_t stream) {
  if (count <= 0) return;
  if (num_kv_heads <= 0 || head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0) {
    throw std::invalid_argument("qwen4exp_rerotate_copy_k_bf16_cuda: invalid shape");
  }
  const int kv_stride = num_kv_heads * head_dim;
  rerotate_copy_k_bf16_kernel<<<dim3(count, (kv_stride + 255) / 256), 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(src_k_cache), src_slots_dev, delta_pos_dev, count, num_kv_heads, head_dim,
      rotary_dim, rope_theta, reinterpret_cast<std::uint16_t*>(dst_k_cache));
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_rotate_f32_to_kv_bf16_cuda(const float* k_pre_rope_f32, const float* v_f32,
                                         const std::int64_t* target_rope_pos_dev, int count, int num_kv_heads,
                                         int head_dim, int rotary_dim, float rope_theta, __nv_bfloat16* k_cache_dst,
                                         __nv_bfloat16* v_cache_dst, cudaStream_t stream) {
  if (count <= 0) return;
  if (num_kv_heads <= 0 || head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0) {
    throw std::invalid_argument("qwen4exp_rotate_f32_to_kv_bf16_cuda: invalid shape");
  }
  const int kv_stride = num_kv_heads * head_dim;
  rotate_f32_to_kv_bf16_kernel<<<dim3(count, (kv_stride + 255) / 256), 256, 0, stream>>>(
      k_pre_rope_f32, v_f32, target_rope_pos_dev, count, num_kv_heads, head_dim, rotary_dim, rope_theta,
      reinterpret_cast<std::uint16_t*>(k_cache_dst), reinterpret_cast<std::uint16_t*>(v_cache_dst));
  CUDA_CHECK(cudaGetLastError());
}

void qwen4exp_gather_rows_bf16_cuda(const __nv_bfloat16* src, const int* src_slots_dev, int count, int row_elems,
                                    __nv_bfloat16* dst, cudaStream_t stream) {
  if (count <= 0 || row_elems <= 0) return;
  gather_rows_bf16_kernel<<<dim3(count, (row_elems + 255) / 256), 256, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(src), src_slots_dev, count, row_elems,
      reinterpret_cast<std::uint16_t*>(dst));
  CUDA_CHECK(cudaGetLastError());
}

void route_top_k_softmax_batched_f32_cuda(const float* router_logits, int m, int expert_count, int top_k,
                                          float weights_scale, std::int32_t* out_experts, float* out_weights,
                                          cudaStream_t stream) {
  if (m <= 0) return;
  if (top_k <= 0 || top_k > 16 || expert_count < top_k) {
    throw std::invalid_argument("route_top_k_softmax_batched_f32_cuda: invalid top_k or expert_count");
  }
#if !(defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP)
  if (top_k == 8 && expert_count <= 256) {
    route_top8_warp_batched_kernel<<<m, 32, 0, stream>>>(router_logits, m, expert_count, weights_scale, out_experts,
                                                         out_weights);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
#endif
  route_top_k_softmax_batched_kernel<<<m, 1, 0, stream>>>(router_logits, m, expert_count, top_k, weights_scale,
                                                          out_experts, out_weights);
  CUDA_CHECK(cudaGetLastError());
}

void route_top_k_softmax_f32_cuda(const float* router_logits, int expert_count, int top_k, float weights_scale,
                                  int32_t* out_experts, float* out_weights, cudaStream_t stream) {
  route_top_k_softmax_batched_f32_cuda(router_logits, 1, expert_count, top_k, weights_scale, out_experts, out_weights,
                                       stream);
}

void swiglu_mul_f32_cuda(const float* gate, const float* up, float* out, int n, cudaStream_t stream) {
  if (n <= 0) return;
  swiglu_mul_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void axpy_f32_cuda(float* dst, const float* src, float weight, int n, cudaStream_t stream) {
  if (n <= 0) return;
  axpy_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, src, weight, n);
  CUDA_CHECK(cudaGetLastError());
}

void shared_expert_gate_add_batched_f32_cuda(float* dst, const float* sh_out, const float* gate_w, const float* x,
                                             int m, int hidden, cudaStream_t stream) {
  if (m <= 0 || hidden <= 0) return;
  shared_expert_gate_add_batched_kernel<<<m, 256, 0, stream>>>(dst, sh_out, gate_w, x, m, hidden);
  CUDA_CHECK(cudaGetLastError());
}

void shared_expert_gate_add_f32_cuda(float* dst, const float* sh_out, const float* gate_w, const float* x, int hidden,
                                     cudaStream_t stream) {
  shared_expert_gate_add_batched_f32_cuda(dst, sh_out, gate_w, x, 1, hidden, stream);
}

void elastic_moe_gate_up_swiglu_topk_batched_f32_cuda(
    ElasticWeightFormat gate_fmt, const std::uint8_t* gate_codes, const std::uint8_t* gate_scales,
    const float* gate_scale2_dev, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    ElasticWeightFormat up_fmt, const std::uint8_t* up_codes, const std::uint8_t* up_scales,
    const float* up_scale2_dev, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* expert_ids, const float* x, float* act_out, int m, int top_k, int expert_count,
    int ff_e, int hidden, cudaStream_t stream) {
  if (m <= 0 || top_k <= 0 || ff_e <= 0 || hidden <= 0) return;
  const dim3 grid((ff_e + 3) / 4, top_k, m);
  constexpr int kThreads = 128;
  const int key = static_cast<int>(gate_fmt) * 3 + static_cast<int>(up_fmt);
  switch (key) {
    case 0:
      elastic_moe_gate_up_swiglu_topk_kernel<0, 0><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_ids, x, act_out, m, top_k, expert_count, ff_e, hidden);
      break;
    case 1:
      elastic_moe_gate_up_swiglu_topk_kernel<0, 1><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_ids, x, act_out, m, top_k, expert_count, ff_e, hidden);
      break;
    case 2:
      elastic_moe_gate_up_swiglu_topk_kernel<0, 2><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_ids, x, act_out, m, top_k, expert_count, ff_e, hidden);
      break;
    case 3:
      elastic_moe_gate_up_swiglu_topk_kernel<1, 0><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_ids, x, act_out, m, top_k, expert_count, ff_e, hidden);
      break;
    case 4:
      elastic_moe_gate_up_swiglu_topk_kernel<1, 1><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_ids, x, act_out, m, top_k, expert_count, ff_e, hidden);
      break;
    case 5:
      elastic_moe_gate_up_swiglu_topk_kernel<1, 2><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_ids, x, act_out, m, top_k, expert_count, ff_e, hidden);
      break;
    case 6:
      elastic_moe_gate_up_swiglu_topk_kernel<2, 0><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_ids, x, act_out, m, top_k, expert_count, ff_e, hidden);
      break;
    case 7:
      elastic_moe_gate_up_swiglu_topk_kernel<2, 1><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_ids, x, act_out, m, top_k, expert_count, ff_e, hidden);
      break;
    case 8:
      elastic_moe_gate_up_swiglu_topk_kernel<2, 2><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_ids, x, act_out, m, top_k, expert_count, ff_e, hidden);
      break;
    default:
      throw std::invalid_argument("elastic_moe_gate_up_swiglu_topk_batched_f32_cuda: invalid ElasticWeightFormat");
  }
  CUDA_CHECK(cudaGetLastError());
}

void elastic_moe_gate_up_swiglu_topk_f32_cuda(
    ElasticWeightFormat gate_fmt, const std::uint8_t* gate_codes, const std::uint8_t* gate_scales,
    const float* gate_scale2_dev, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    ElasticWeightFormat up_fmt, const std::uint8_t* up_codes, const std::uint8_t* up_scales,
    const float* up_scale2_dev, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* expert_ids, const float* x, float* act_out, int top_k, int expert_count,
    int ff_e, int hidden, cudaStream_t stream) {
  elastic_moe_gate_up_swiglu_topk_batched_f32_cuda(
      gate_fmt, gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_fmt, up_codes,
      up_scales, up_scale2_dev, up_code_stride, up_scale_stride, expert_ids, x, act_out, 1, top_k, expert_count, ff_e,
      hidden, stream);
}

void elastic_moe_down_reduce_topk_batched_f32_cuda(
    ElasticWeightFormat down_fmt, const std::uint8_t* down_codes, const std::uint8_t* down_scales,
    const float* down_scale2_dev, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* expert_ids, const float* expert_weights, const float* act_in, float* out,
    int m, int top_k, int expert_count, int hidden, int ff_e, cudaStream_t stream) {
  if (m <= 0 || top_k <= 0 || hidden <= 0 || ff_e <= 0) return;
  const dim3 grid((hidden + 3) / 4, m);
  constexpr int kThreads = 128;
  switch (down_fmt) {
    case ElasticWeightFormat::Nvfp4:
      elastic_moe_down_reduce_topk_kernel<0><<<grid, kThreads, 0, stream>>>(
          down_codes, down_scales, down_scale2_dev, down_code_stride, down_scale_stride, expert_ids, expert_weights,
          act_in, out, m, top_k, expert_count, hidden, ff_e);
      break;
    case ElasticWeightFormat::Atlas3:
      elastic_moe_down_reduce_topk_kernel<1><<<grid, kThreads, 0, stream>>>(
          down_codes, down_scales, down_scale2_dev, down_code_stride, down_scale_stride, expert_ids, expert_weights,
          act_in, out, m, top_k, expert_count, hidden, ff_e);
      break;
    case ElasticWeightFormat::Atlas2:
      elastic_moe_down_reduce_topk_kernel<2><<<grid, kThreads, 0, stream>>>(
          down_codes, down_scales, down_scale2_dev, down_code_stride, down_scale_stride, expert_ids, expert_weights,
          act_in, out, m, top_k, expert_count, hidden, ff_e);
      break;
    default:
      throw std::invalid_argument("elastic_moe_down_reduce_topk_batched_f32_cuda: invalid ElasticWeightFormat");
  }
  CUDA_CHECK(cudaGetLastError());
}

void elastic_moe_down_reduce_topk_f32_cuda(
    ElasticWeightFormat down_fmt, const std::uint8_t* down_codes, const std::uint8_t* down_scales,
    const float* down_scale2_dev, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* expert_ids, const float* expert_weights, const float* act_in, float* out,
    int top_k, int expert_count, int hidden, int ff_e, cudaStream_t stream) {
  elastic_moe_down_reduce_topk_batched_f32_cuda(
      down_fmt, down_codes, down_scales, down_scale2_dev, down_code_stride, down_scale_stride, expert_ids,
      expert_weights, act_in, out, 1, top_k, expert_count, hidden, ff_e, stream);
}

void moe_group_tokens_by_expert_cuda(const std::int32_t* expert_ids, int m, int top_k, int expert_count,
                                     std::int32_t* expert_offsets, std::int32_t* sorted_tk, cudaStream_t stream) {
  if (expert_count <= 0 || expert_count > kMaxGroupedExperts) {
    throw std::invalid_argument("moe_group_tokens_by_expert_cuda: expert_count must be in [1, 2048]");
  }
  const int total_tk = (m > 0 && top_k > 0) ? (m * top_k) : 0;
  moe_group_tokens_by_expert_kernel<<<1, 256, 0, stream>>>(expert_ids, total_tk, expert_count, expert_offsets,
                                                           sorted_tk);
  CUDA_CHECK(cudaGetLastError());
}

void elastic_moe_gate_up_swiglu_grouped_f32_cuda(
    ElasticWeightFormat gate_fmt, const std::uint8_t* gate_codes, const std::uint8_t* gate_scales,
    const float* gate_scale2_dev, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    ElasticWeightFormat up_fmt, const std::uint8_t* up_codes, const std::uint8_t* up_scales,
    const float* up_scale2_dev, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* x, float* act_out,
    int top_k, int expert_count, int ff_e, int hidden, cudaStream_t stream) {
  if (top_k <= 0 || expert_count <= 0 || ff_e <= 0 || hidden <= 0) return;
  const dim3 grid((ff_e + 3) / 4, expert_count);
  constexpr int kThreads = 128;
  const int key = static_cast<int>(gate_fmt) * 3 + static_cast<int>(up_fmt);
  switch (key) {
    case 0:
      elastic_moe_gate_up_swiglu_grouped_kernel<0, 0><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 1:
      elastic_moe_gate_up_swiglu_grouped_kernel<0, 1><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 2:
      elastic_moe_gate_up_swiglu_grouped_kernel<0, 2><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 3:
      elastic_moe_gate_up_swiglu_grouped_kernel<1, 0><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 4:
      elastic_moe_gate_up_swiglu_grouped_kernel<1, 1><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 5:
      elastic_moe_gate_up_swiglu_grouped_kernel<1, 2><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 6:
      elastic_moe_gate_up_swiglu_grouped_kernel<2, 0><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 7:
      elastic_moe_gate_up_swiglu_grouped_kernel<2, 1><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 8:
      elastic_moe_gate_up_swiglu_grouped_kernel<2, 2><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    default:
      throw std::invalid_argument("elastic_moe_gate_up_swiglu_grouped_f32_cuda: invalid ElasticWeightFormat");
  }
  CUDA_CHECK(cudaGetLastError());
}

void elastic_moe_down_grouped_f32_cuda(
    ElasticWeightFormat down_fmt, const std::uint8_t* down_codes, const std::uint8_t* down_scales,
    const float* down_scale2_dev, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* act_in, float* down_out,
    int expert_count, int hidden, int ff_e, cudaStream_t stream) {
  if (expert_count <= 0 || hidden <= 0 || ff_e <= 0) return;
  const dim3 grid((hidden + 3) / 4, expert_count);
  constexpr int kThreads = 128;
  switch (down_fmt) {
    case ElasticWeightFormat::Nvfp4:
      elastic_moe_down_grouped_kernel<0><<<grid, kThreads, 0, stream>>>(
          down_codes, down_scales, down_scale2_dev, down_code_stride, down_scale_stride, expert_offsets, sorted_tk,
          act_in, down_out, expert_count, hidden, ff_e);
      break;
    case ElasticWeightFormat::Atlas3:
      elastic_moe_down_grouped_kernel<1><<<grid, kThreads, 0, stream>>>(
          down_codes, down_scales, down_scale2_dev, down_code_stride, down_scale_stride, expert_offsets, sorted_tk,
          act_in, down_out, expert_count, hidden, ff_e);
      break;
    case ElasticWeightFormat::Atlas2:
      elastic_moe_down_grouped_kernel<2><<<grid, kThreads, 0, stream>>>(
          down_codes, down_scales, down_scale2_dev, down_code_stride, down_scale_stride, expert_offsets, sorted_tk,
          act_in, down_out, expert_count, hidden, ff_e);
      break;
    default:
      throw std::invalid_argument("elastic_moe_down_grouped_f32_cuda: invalid ElasticWeightFormat");
  }
  CUDA_CHECK(cudaGetLastError());
}

void elastic_moe_gate_up_swiglu_grouped_tc_f32_cuda(
    ElasticWeightFormat gate_fmt, const std::uint8_t* gate_codes, const std::uint8_t* gate_scales,
    const float* gate_scale2_dev, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    ElasticWeightFormat up_fmt, const std::uint8_t* up_codes, const std::uint8_t* up_scales,
    const float* up_scale2_dev, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* x, float* act_out,
    int top_k, int expert_count, int ff_e, int hidden, cudaStream_t stream) {
  if (top_k <= 0 || expert_count <= 0 || ff_e <= 0 || hidden <= 0) return;
  if ((ff_e & 15) != 0 || (hidden & 31) != 0 || !active_device_supports_bf16_wmma()) {
    elastic_moe_gate_up_swiglu_grouped_f32_cuda(
        gate_fmt, gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_fmt, up_codes,
        up_scales, up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k,
        expert_count, ff_e, hidden, stream);
    return;
  }
  const dim3 grid((ff_e + 31) / 32, expert_count);
  constexpr int kThreads = 128;
  const int key = static_cast<int>(gate_fmt) * 3 + static_cast<int>(up_fmt);
  switch (key) {
    case 0:
      prefer_max_shared_once(elastic_moe_gate_up_swiglu_grouped_tc_kernel<0, 0>);
      elastic_moe_gate_up_swiglu_grouped_tc_kernel<0, 0><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 1:
      prefer_max_shared_once(elastic_moe_gate_up_swiglu_grouped_tc_kernel<0, 1>);
      elastic_moe_gate_up_swiglu_grouped_tc_kernel<0, 1><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 2:
      prefer_max_shared_once(elastic_moe_gate_up_swiglu_grouped_tc_kernel<0, 2>);
      elastic_moe_gate_up_swiglu_grouped_tc_kernel<0, 2><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 3:
      prefer_max_shared_once(elastic_moe_gate_up_swiglu_grouped_tc_kernel<1, 0>);
      elastic_moe_gate_up_swiglu_grouped_tc_kernel<1, 0><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 4:
      prefer_max_shared_once(elastic_moe_gate_up_swiglu_grouped_tc_kernel<1, 1>);
      elastic_moe_gate_up_swiglu_grouped_tc_kernel<1, 1><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 5:
      prefer_max_shared_once(elastic_moe_gate_up_swiglu_grouped_tc_kernel<1, 2>);
      elastic_moe_gate_up_swiglu_grouped_tc_kernel<1, 2><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 6:
      prefer_max_shared_once(elastic_moe_gate_up_swiglu_grouped_tc_kernel<2, 0>);
      elastic_moe_gate_up_swiglu_grouped_tc_kernel<2, 0><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 7:
      prefer_max_shared_once(elastic_moe_gate_up_swiglu_grouped_tc_kernel<2, 1>);
      elastic_moe_gate_up_swiglu_grouped_tc_kernel<2, 1><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    case 8:
      prefer_max_shared_once(elastic_moe_gate_up_swiglu_grouped_tc_kernel<2, 2>);
      elastic_moe_gate_up_swiglu_grouped_tc_kernel<2, 2><<<grid, kThreads, 0, stream>>>(
          gate_codes, gate_scales, gate_scale2_dev, gate_code_stride, gate_scale_stride, up_codes, up_scales,
          up_scale2_dev, up_code_stride, up_scale_stride, expert_offsets, sorted_tk, x, act_out, top_k, expert_count,
          ff_e, hidden);
      break;
    default:
      throw std::invalid_argument("elastic_moe_gate_up_swiglu_grouped_tc_f32_cuda: invalid ElasticWeightFormat");
  }
  CUDA_CHECK(cudaGetLastError());
}

void elastic_moe_down_grouped_tc_f32_cuda(
    ElasticWeightFormat down_fmt, const std::uint8_t* down_codes, const std::uint8_t* down_scales,
    const float* down_scale2_dev, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* act_in, float* down_out,
    int expert_count, int hidden, int ff_e, cudaStream_t stream) {
  if (expert_count <= 0 || hidden <= 0 || ff_e <= 0) return;
  if ((hidden & 15) != 0 || (ff_e & 31) != 0 || !active_device_supports_bf16_wmma()) {
    elastic_moe_down_grouped_f32_cuda(down_fmt, down_codes, down_scales, down_scale2_dev, down_code_stride,
                                      down_scale_stride, expert_offsets, sorted_tk, act_in, down_out, expert_count,
                                      hidden, ff_e, stream);
    return;
  }
  const dim3 grid((hidden + 31) / 32, expert_count);
  constexpr int kThreads = 128;
  switch (down_fmt) {
    case ElasticWeightFormat::Nvfp4:
      prefer_max_shared_once(elastic_moe_down_grouped_tc_kernel<0>);
      elastic_moe_down_grouped_tc_kernel<0><<<grid, kThreads, 0, stream>>>(
          down_codes, down_scales, down_scale2_dev, down_code_stride, down_scale_stride, expert_offsets, sorted_tk,
          act_in, down_out, expert_count, hidden, ff_e);
      break;
    case ElasticWeightFormat::Atlas3:
      prefer_max_shared_once(elastic_moe_down_grouped_tc_kernel<1>);
      elastic_moe_down_grouped_tc_kernel<1><<<grid, kThreads, 0, stream>>>(
          down_codes, down_scales, down_scale2_dev, down_code_stride, down_scale_stride, expert_offsets, sorted_tk,
          act_in, down_out, expert_count, hidden, ff_e);
      break;
    case ElasticWeightFormat::Atlas2:
      prefer_max_shared_once(elastic_moe_down_grouped_tc_kernel<2>);
      elastic_moe_down_grouped_tc_kernel<2><<<grid, kThreads, 0, stream>>>(
          down_codes, down_scales, down_scale2_dev, down_code_stride, down_scale_stride, expert_offsets, sorted_tk,
          act_in, down_out, expert_count, hidden, ff_e);
      break;
    default:
      throw std::invalid_argument("elastic_moe_down_grouped_tc_f32_cuda: invalid ElasticWeightFormat");
  }
  CUDA_CHECK(cudaGetLastError());
}

void moe_weighted_reduce_topk_f32_cuda(const std::int32_t* expert_ids, const float* expert_weights,
                                       const float* down_out, float* out, int m, int top_k, int expert_count,
                                       int hidden, cudaStream_t stream) {
  if (m <= 0 || top_k <= 0 || hidden <= 0) return;
  moe_weighted_reduce_topk_kernel<<<dim3((hidden + 255) / 256, m), 256, 0, stream>>>(
      expert_ids, expert_weights, down_out, out, m, top_k, expert_count, hidden);
  CUDA_CHECK(cudaGetLastError());
}

void fp8_block_moe_gate_up_swiglu_topk_batched_f32_cuda(
    const std::uint8_t* gate_w, const float* gate_scales, std::size_t gate_w_stride, std::size_t gate_scale_elems,
    const std::uint8_t* up_w, const float* up_scales, std::size_t up_w_stride, std::size_t up_scale_elems,
    const std::int32_t* expert_ids, const float* x, float* act_out, int m, int top_k, int expert_count, int ff_e,
    int hidden, int block_n, int block_k, cudaStream_t stream) {
  if (m <= 0 || top_k <= 0 || ff_e <= 0 || hidden <= 0) return;
  if (block_n <= 0 || block_k <= 0) {
    throw std::invalid_argument("fp8_block_moe_gate_up_swiglu_topk_batched_f32_cuda: invalid block size");
  }
  const dim3 grid((ff_e + 3) / 4, top_k, m);
  fp8_block_moe_gate_up_swiglu_topk_kernel<<<grid, 128, 0, stream>>>(
      gate_w, gate_scales, gate_w_stride, gate_scale_elems, up_w, up_scales, up_w_stride, up_scale_elems, expert_ids, x,
      act_out, m, top_k, expert_count, ff_e, hidden, block_n, block_k);
  CUDA_CHECK(cudaGetLastError());
}

void fp8_block_moe_down_reduce_topk_batched_f32_cuda(
    const std::uint8_t* down_w, const float* down_scales, std::size_t down_w_stride, std::size_t down_scale_elems,
    const std::int32_t* expert_ids, const float* expert_weights, const float* act_in, float* out, int m, int top_k,
    int expert_count, int hidden, int ff_e, int block_n, int block_k, cudaStream_t stream) {
  if (m <= 0 || top_k <= 0 || hidden <= 0 || ff_e <= 0) return;
  if (block_n <= 0 || block_k <= 0) {
    throw std::invalid_argument("fp8_block_moe_down_reduce_topk_batched_f32_cuda: invalid block size");
  }
  const dim3 grid((hidden + 3) / 4, m);
  fp8_block_moe_down_reduce_topk_kernel<<<grid, 128, 0, stream>>>(
      down_w, down_scales, down_w_stride, down_scale_elems, expert_ids, expert_weights, act_in, out, m, top_k,
      expert_count, hidden, ff_e, block_n, block_k);
  CUDA_CHECK(cudaGetLastError());
}

void fp8_block_moe_gate_up_swiglu_grouped_f32_cuda(
    const std::uint8_t* gate_w, const float* gate_scales, std::size_t gate_w_stride, std::size_t gate_scale_elems,
    const std::uint8_t* up_w, const float* up_scales, std::size_t up_w_stride, std::size_t up_scale_elems,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* x, float* act_out, int top_k,
    int expert_count, int ff_e, int hidden, int block_n, int block_k, cudaStream_t stream) {
  if (top_k <= 0 || expert_count <= 0 || ff_e <= 0 || hidden <= 0) return;
  if (block_n <= 0 || block_k <= 0) {
    throw std::invalid_argument("fp8_block_moe_gate_up_swiglu_grouped_f32_cuda: invalid block size");
  }
  const dim3 grid((ff_e + 3) / 4, expert_count);
  fp8_block_moe_gate_up_swiglu_grouped_kernel<<<grid, 128, 0, stream>>>(
      gate_w, gate_scales, gate_w_stride, gate_scale_elems, up_w, up_scales, up_w_stride, up_scale_elems,
      expert_offsets, sorted_tk, x, act_out, top_k, expert_count, ff_e, hidden, block_n, block_k);
  CUDA_CHECK(cudaGetLastError());
}

void fp8_block_moe_down_grouped_f32_cuda(
    const std::uint8_t* down_w, const float* down_scales, std::size_t down_w_stride, std::size_t down_scale_elems,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* act_in, float* down_out,
    int expert_count, int hidden, int ff_e, int block_n, int block_k, cudaStream_t stream) {
  if (expert_count <= 0 || hidden <= 0 || ff_e <= 0) return;
  if (block_n <= 0 || block_k <= 0) {
    throw std::invalid_argument("fp8_block_moe_down_grouped_f32_cuda: invalid block size");
  }
  const dim3 grid((hidden + 3) / 4, expert_count);
  fp8_block_moe_down_grouped_kernel<<<grid, 128, 0, stream>>>(
      down_w, down_scales, down_w_stride, down_scale_elems, expert_offsets, sorted_tk, act_in, down_out, expert_count,
      hidden, ff_e, block_n, block_k);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::backends::qwen4exp
