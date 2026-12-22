// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a8: Live GPU KVarN (2026) Per-Channel Variance-Norm 3-Bit Full-Attention KV.
#include "backends/qwen38/qwen38_kvarn_kv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ingine::backends::qwen38 {

namespace {

constexpr int kKVarNBlockK = 64;
constexpr int kKVarNHeadDim = 256;
constexpr int kKVarNPartStride = static_cast<int>(kQwen38DecodeBatchPartStride);
constexpr int kKVarNMaxGridY = 65535;

inline void kvarn_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

__device__ __forceinline__ float kv_bf16_to_f32(std::uint16_t raw) {
  const std::uint32_t bits = static_cast<std::uint32_t>(raw) << 16;
  return __uint_as_float(bits);
}

__device__ __forceinline__ std::uint16_t kv_f32_to_bf16(float x) {
  const __nv_bfloat16 b = __float2bfloat16_rn(x);
  return *reinterpret_cast<const std::uint16_t*>(&b);
}

__device__ __forceinline__ float kv_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ double kv_warp_sum_f64(double v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float kv_warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ void kv_rope_neox_cos_sin_fp64(std::int64_t pos, int j, int rotary_dim, float rope_theta,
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

__device__ __forceinline__ void kv_unpack_bf16x8_u4(uint4 raw, float (&dst)[8]) {
  dst[0] = kv_bf16_to_f32(static_cast<std::uint16_t>(raw.x & 0xffffu));
  dst[1] = kv_bf16_to_f32(static_cast<std::uint16_t>(raw.x >> 16));
  dst[2] = kv_bf16_to_f32(static_cast<std::uint16_t>(raw.y & 0xffffu));
  dst[3] = kv_bf16_to_f32(static_cast<std::uint16_t>(raw.y >> 16));
  dst[4] = kv_bf16_to_f32(static_cast<std::uint16_t>(raw.z & 0xffffu));
  dst[5] = kv_bf16_to_f32(static_cast<std::uint16_t>(raw.z >> 16));
  dst[6] = kv_bf16_to_f32(static_cast<std::uint16_t>(raw.w & 0xffffu));
  dst[7] = kv_bf16_to_f32(static_cast<std::uint16_t>(raw.w >> 16));
}

__device__ __forceinline__ void kv_load_bf16x8(const std::uint16_t* ptr, float (&dst)[8]) {
  kv_unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(ptr)), dst);
}

__device__ __forceinline__ void kv_load_f32x8(const float* ptr, float (&dst)[8]) {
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

__device__ __forceinline__ void kv_store_f32x8(float* ptr, const float (&src)[8]) {
  *reinterpret_cast<float4*>(ptr) = make_float4(src[0], src[1], src[2], src[3]);
  *reinterpret_cast<float4*>(ptr + 4) = make_float4(src[4], src[5], src[6], src[7]);
}

__device__ __forceinline__ void kv_load_halfx8(const __half* ptr, float (&dst)[8]) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    dst[j] = __half2float(__ldg(ptr + j));
  }
}

__device__ __forceinline__ float kv_warp_dot_8(const float (&q)[8], const float (&k)[8]) {
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) acc = fmaf(q[j], k[j], acc);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  return acc;
}

// Unpacks 8 contiguous 3-bit signed values q in [-3..+3] for `lane` (element offset d0 = lane*8)
// from a flat little-endian 3-bit bitstream `words[0..23]` (head_dim=256) and applies KVarN dequant:
//   x_hat[j] = (float(q[j]) * tok_scale) * ch_std[j] + ch_mean[j].
__device__ __forceinline__ void kv_unpack_kvarn3x8_lane(
    const std::uint32_t* __restrict__ head_words, int lane, float tok_scale,
    const float (&ch_mean)[8], const float (&ch_std)[8], float (&dst)[8]) {
  const int bit_off = lane * 24;
  const int w_idx = bit_off >> 5;
  const int b_sh = bit_off & 31;
  const std::uint32_t lo = __ldg(head_words + w_idx);
  const std::uint32_t hi = (b_sh > 8) ? __ldg(head_words + w_idx + 1) : 0u;
  const std::uint32_t p24 = ((lo >> b_sh) | ((b_sh > 8) ? (hi << (32 - b_sh)) : 0u)) & 0x00ffffffu;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int q = static_cast<int>((p24 >> (3 * j)) & 7u) - 3;
    dst[j] = fmaf(static_cast<float>(q) * tok_scale, ch_std[j], ch_mean[j]);
  }
}

// Scalar 1-element unpack from flat little-endian 3-bit bitstream (generic head_dim fallback).
__device__ __forceinline__ float kv_unpack_kvarn3_scalar(
    const std::uint32_t* __restrict__ head_words, int d, float tok_scale, float ch_mean, float ch_std) {
  const int bit_off = d * 3;
  const int w_idx = bit_off >> 5;
  const int b_sh = bit_off & 31;
  const std::uint32_t lo = __ldg(head_words + w_idx);
  std::uint32_t code = (lo >> b_sh);
  if (b_sh > 29) {
    const std::uint32_t hi = __ldg(head_words + w_idx + 1);
    code |= (hi << (32 - b_sh));
  }
  const int q = static_cast<int>(code & 7u) - 3;
  return fmaf(static_cast<float>(q) * tok_scale, ch_std, ch_mean);
}

// ============================================================================
// 1. KVarN Per-Channel Stats, 3-Bit Pack, Unpack, and BF16 Range Fill Kernels
// ============================================================================

__global__ void kvarn_compute_stats_bf16_kernel(
    const std::uint16_t* __restrict__ kv_bf16, int mid_start, int mid_end, int kv_stride, float var_eps,
    __half* __restrict__ ch_mean_out, __half* __restrict__ ch_std_out) {
  const int ch = static_cast<int>(blockIdx.x);
  if (ch >= kv_stride) return;
  const int mid_n = mid_end - mid_start;
  if (mid_n <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ double s_red[4];

  // Pass 1: exact FP64 channel mean over [mid_start, mid_end).
  double sum = 0.0;
  for (int t = mid_start + tid; t < mid_end; t += static_cast<int>(blockDim.x)) {
    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_stride) +
                            static_cast<std::size_t>(ch);
    sum += static_cast<double>(kv_bf16_to_f32(__ldg(kv_bf16 + idx)));
  }
  sum = kv_warp_sum_f64(sum);
  if (lane == 0) s_red[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (static_cast<int>(blockDim.x) >> 5)) ? s_red[lane] : 0.0;
    v = kv_warp_sum_f64(v);
    if (lane == 0) s_red[0] = v / static_cast<double>(mid_n);
  }
  __syncthreads();
  const double mean = s_red[0];

  // Pass 2: exact FP64 channel variance -> std = sqrt(var + var_eps).
  double vsum = 0.0;
  for (int t = mid_start + tid; t < mid_end; t += static_cast<int>(blockDim.x)) {
    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_stride) +
                            static_cast<std::size_t>(ch);
    const double diff = static_cast<double>(kv_bf16_to_f32(__ldg(kv_bf16 + idx))) - mean;
    vsum += diff * diff;
  }
  vsum = kv_warp_sum_f64(vsum);
  if (lane == 0) s_red[warp] = vsum;
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (static_cast<int>(blockDim.x) >> 5)) ? s_red[lane] : 0.0;
    v = kv_warp_sum_f64(v);
    if (lane == 0) {
      const double std_v = sqrt(v / static_cast<double>(mid_n) + static_cast<double>(var_eps));
      ch_mean_out[ch] = __float2half(static_cast<float>(mean));
      ch_std_out[ch] = __float2half(static_cast<float>(std_v));
    }
  }
}

// Fast 1-warp-per-(token, kv_head) exact 3-bit KVarN packer for head_dim == 256 (0 SMEM, 0 atomics).
__global__ void kvarn_pack_bf16_to_3bit_hd256_kernel(
    const std::uint16_t* __restrict__ kv_bf16, const __half* __restrict__ ch_mean, const __half* __restrict__ ch_std,
    int pack_start, int n_pack, int num_kv_heads, std::uint32_t* __restrict__ packed_out,
    __half* __restrict__ tok_scale_out) {
  const int t_rel = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (t_rel >= n_pack || kvh >= num_kv_heads || lane >= 32) return;

  const int t = pack_start + t_rel;
  const int d0 = lane * 8;
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * kKVarNHeadDim;
  const std::size_t ch_off = static_cast<std::size_t>(kvh) * kKVarNHeadDim + d0;
  const std::size_t src_off = static_cast<std::size_t>(t) * kv_stride + ch_off;

  float x[8], cm[8], cs[8], z[8];
  kv_load_bf16x8(kv_bf16 + src_off, x);
  kv_load_halfx8(ch_mean + ch_off, cm);
  kv_load_halfx8(ch_std + ch_off, cs);

  float local_max = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float inv_s = (cs[j] > 1e-12f) ? (1.0f / cs[j]) : 1.0f;
    z[j] = (x[j] - cm[j]) * inv_s;
    local_max = fmaxf(local_max, fabsf(z[j]));
  }
  const float max_abs_z = kv_warp_max(local_max);
  const float raw_scale = (max_abs_z > 1e-12f) ? (max_abs_z / 3.0f) : 1.0f;
  const __half scale_h = __float2half(raw_scale);
  float eff_scale = __half2float(scale_h);
  if (eff_scale <= 1e-7f) {
    eff_scale = 1.0f;
  }
  const float inv_scale = 1.0f / eff_scale;

  if (lane == 0) {
    tok_scale_out[static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
                  static_cast<std::size_t>(kvh)] = (raw_scale <= 1e-7f) ? __float2half(1.0f) : scale_h;
  }

  std::uint32_t p24 = 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int q = static_cast<int>(rintf(z[j] * inv_scale));
    if (q < -3) q = -3;
    if (q > 3) q = 3;
    p24 |= (static_cast<std::uint32_t>(q + 3) << (3 * j));
  }

  // Every 4 lanes (32 elements = 96 bits) pack into 3 contiguous uint32_t words via warp shuffle.
  const int grp_base = lane & ~3;
  const int lane_in_4 = lane & 3;
  const int grp = lane >> 2;
  const std::uint32_t p0 = __shfl_sync(0xffffffffu, p24, grp_base + 0);
  const std::uint32_t p1 = __shfl_sync(0xffffffffu, p24, grp_base + 1);
  const std::uint32_t p2 = __shfl_sync(0xffffffffu, p24, grp_base + 2);
  const std::uint32_t p3 = __shfl_sync(0xffffffffu, p24, grp_base + 3);

  constexpr int kWordsPerHead = 24;
  std::uint32_t* dst =
      packed_out + (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
                    static_cast<std::size_t>(kvh)) *
                       static_cast<std::size_t>(kWordsPerHead) +
      static_cast<std::size_t>(grp * 3);
  if (lane_in_4 == 0) {
    dst[0] = p0 | (p1 << 24);
  } else if (lane_in_4 == 1) {
    dst[1] = (p1 >> 8) | (p2 << 16);
  } else if (lane_in_4 == 2) {
    dst[2] = (p2 >> 16) | (p3 << 8);
  }
}

// Generic head_dim % 32 == 0 packer using identical flat little-endian 3-bit bitstream.
__global__ void kvarn_pack_bf16_to_3bit_generic_kernel(
    const std::uint16_t* __restrict__ kv_bf16, const __half* __restrict__ ch_mean, const __half* __restrict__ ch_std,
    int pack_start, int n_pack, int num_kv_heads, int head_dim, std::uint32_t* __restrict__ packed_out,
    __half* __restrict__ tok_scale_out) {
  const int t_rel = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (t_rel >= n_pack || kvh >= num_kv_heads || lane >= 32) return;

  const int t = pack_start + t_rel;
  const int words_per_head = (head_dim / 32) * 3;
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(head_dim);
  const std::size_t ch_base = static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
  const std::size_t src_base = static_cast<std::size_t>(t) * kv_stride + ch_base;

  float local_max = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    const float xv = kv_bf16_to_f32(__ldg(kv_bf16 + src_base + d));
    const float cm = __half2float(__ldg(ch_mean + ch_base + d));
    const float cs = __half2float(__ldg(ch_std + ch_base + d));
    const float zv = (xv - cm) / ((cs > 1e-12f) ? cs : 1.0f);
    local_max = fmaxf(local_max, fabsf(zv));
  }
  const float max_abs_z = kv_warp_max(local_max);
  const float raw_scale = (max_abs_z > 1e-12f) ? (max_abs_z / 3.0f) : 1.0f;
  const __half scale_h = __float2half(raw_scale);
  float eff_scale = __half2float(scale_h);
  if (eff_scale <= 1e-7f) eff_scale = 1.0f;
  const float inv_scale = 1.0f / eff_scale;

  if (lane == 0) {
    tok_scale_out[static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
                  static_cast<std::size_t>(kvh)] = (raw_scale <= 1e-7f) ? __float2half(1.0f) : scale_h;
  }

  std::uint32_t* dst =
      packed_out + (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
                    static_cast<std::size_t>(kvh)) *
                       static_cast<std::size_t>(words_per_head);

  const int num_g32 = head_dim / 32;
  for (int g = 0; g < num_g32; ++g) {
    const int d = g * 32 + lane;
    const float xv = kv_bf16_to_f32(__ldg(kv_bf16 + src_base + d));
    const float cm = __half2float(__ldg(ch_mean + ch_base + d));
    const float cs = __half2float(__ldg(ch_std + ch_base + d));
    const float zv = (xv - cm) / ((cs > 1e-12f) ? cs : 1.0f);
    int q = static_cast<int>(rintf(zv * inv_scale));
    if (q < -3) q = -3;
    if (q > 3) q = 3;
    const std::uint32_t u = static_cast<std::uint32_t>(q + 3);
    // Collect 32 3-bit codes into 3 uint32_t words via warp shuffles.
    std::uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    if (lane == 0) {
      for (int k = 0; k < 32; ++k) {
        const std::uint32_t uk = __shfl_sync(0xffffffffu, u, k);
        const int bo = k * 3;
        const int wi = bo >> 5;
        const int sh = bo & 31;
        if (wi == 0) {
          w0 |= (uk << sh);
          if (sh > 29) w1 |= (uk >> (32 - sh));
        } else if (wi == 1) {
          w1 |= (uk << sh);
          if (sh > 29) w2 |= (uk >> (32 - sh));
        } else {
          w2 |= (uk << sh);
        }
      }
      dst[g * 3 + 0] = w0;
      dst[g * 3 + 1] = w1;
      dst[g * 3 + 2] = w2;
    } else {
      for (int k = 0; k < 32; ++k) {
        (void)__shfl_sync(0xffffffffu, u, k);
      }
    }
  }
}

__global__ void kvarn_unpack_3bit_to_bf16_kernel(
    const std::uint32_t* __restrict__ packed_in, const __half* __restrict__ tok_scale_in,
    const __half* __restrict__ ch_mean, const __half* __restrict__ ch_std,
    int unpack_start, int n_unpack, int num_kv_heads, int head_dim, std::uint16_t* __restrict__ kv_bf16_out) {
  const int t_rel = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (t_rel >= n_unpack || kvh >= num_kv_heads || d >= head_dim) return;

  const int t = unpack_start + t_rel;
  const int words_per_head = (head_dim / 32) * 3;
  const std::uint32_t* hw =
      packed_in + (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
                   static_cast<std::size_t>(kvh)) *
                      static_cast<std::size_t>(words_per_head);
  const float ts = __half2float(
      __ldg(tok_scale_in + static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
            static_cast<std::size_t>(kvh)));
  const std::size_t ch_idx = static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim) + d;
  const float cm = __half2float(__ldg(ch_mean + ch_idx));
  const float cs = __half2float(__ldg(ch_std + ch_idx));
  const float x_hat = kv_unpack_kvarn3_scalar(hw, d, ts, cm, cs);

  const std::size_t dst_idx =
      static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads * head_dim) + ch_idx;
  kv_bf16_out[dst_idx] = kv_f32_to_bf16(x_hat);
}

__global__ void kvarn_fill_u16_kernel(std::uint16_t* __restrict__ dst, std::size_t count, std::uint16_t val) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = val;
}

// ============================================================================
// 2. Prologue Kernels (Bit-Exact Parity with qwen38_cuda_ops.cu)
// ============================================================================

__global__ void kvarn_split_q_gate_f32_kernel(const float* __restrict__ q_with_gate, float* __restrict__ q_out,
                                              float* __restrict__ gate_out, int seq_len, int num_heads, int head_dim) {
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int row = static_cast<int>(blockIdx.y);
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

__global__ void kvarn_rmsnorm_zc_f32_kernel(float* __restrict__ x_inout, const std::uint16_t* __restrict__ weight,
                                            float eps, int m, int dim) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(dim);
  float sq = 0.0f;
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += static_cast<int>(blockDim.x)) {
    const float v = x_inout[base + d];
    sq += v * v;
  }
  sq = kv_warp_sum(sq);
  __shared__ float smem[8];
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  if (threadIdx.x < 32) {
    tot = kv_warp_sum(tot);
    if (threadIdx.x == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += static_cast<int>(blockDim.x)) {
    x_inout[base + d] = x_inout[base + d] * inv_rms * (1.0f + kv_bf16_to_f32(weight[d]));
  }
}

__global__ void kvarn_partial_rope_f32_kernel(float* __restrict__ qk, int m, int num_heads, int head_dim,
                                              int rotary_dim, std::int64_t pos_offset, float rope_theta) {
  const int half = rotary_dim >> 1;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= m || tid >= num_heads * half) return;
  const int h = tid / half;
  const int j = tid % half;
  const std::size_t off = (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_heads) + h) *
                          static_cast<std::size_t>(head_dim);
  float c = 1.0f, s = 0.0f;
  kv_rope_neox_cos_sin_fp64(pos_offset + static_cast<std::int64_t>(row), j, rotary_dim, rope_theta, c, s);
  const float x0 = qk[off + j];
  const float x1 = qk[off + j + half];
  qk[off + j] = x0 * c - x1 * s;
  qk[off + j + half] = x1 * c + x0 * s;
}

__global__ void kvarn_f32_to_bf16_kernel(const float* __restrict__ src, std::uint16_t* __restrict__ dst,
                                         std::size_t count) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = kv_f32_to_bf16(src[idx]);
}

__global__ void kvarn_prep_q_batch_kernel(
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
  float sq = kv_warp_sum(qv * qv);
  if ((d & 31) == 0) smem_red[d >> 5] = sq;
  __syncthreads();
  float tot = (d < 8) ? smem_red[d] : 0.0f;
  if (d < 32) {
    tot = kv_warp_sum(tot);
    if (d == 0) smem_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = smem_red[0];

  if (d < head_dim) smem_q[d] = qv * inv_rms * (1.0f + kv_bf16_to_f32(q_norm_w[d]));
  __syncthreads();

  if (d < head_dim) {
    if (d >= rotary_dim) {
      q_out[dst_base + d] = smem_q[d];
    } else {
      const int half = rotary_dim >> 1;
      const int j = (d < half) ? d : (d - half);
      float c = 1.0f, s = 0.0f;
      kv_rope_neox_cos_sin_fp64(rope_pos_dev[b], j, rotary_dim, rope_theta, c, s);
      const float x0 = smem_q[j];
      const float x1 = smem_q[j + half];
      q_out[dst_base + d] = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
  }
}

__global__ void kvarn_prep_kv_batch_kernel(
    const float* __restrict__ k_raw_batch, const float* __restrict__ v_in_batch,
    const std::uint16_t* __restrict__ k_norm_w, float rms_eps, float rope_theta,
    const int* __restrict__ phys_pos_dev, const std::int64_t* __restrict__ rope_pos_dev, int batch, int num_kv_heads,
    int head_dim, int rotary_dim, std::uint16_t* const* __restrict__ k_cache_ptrs,
    std::uint16_t* const* __restrict__ v_cache_ptrs) {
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
  float sq = kv_warp_sum(kv * kv);
  if ((d & 31) == 0) smem_red[d >> 5] = sq;
  __syncthreads();
  float tot = (d < 8) ? smem_red[d] : 0.0f;
  if (d < 32) {
    tot = kv_warp_sum(tot);
    if (d == 0) smem_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = smem_red[0];

  if (d < head_dim) smem_k[d] = kv * inv_rms * (1.0f + kv_bf16_to_f32(k_norm_w[d]));
  __syncthreads();

  if (d < head_dim) {
    float k_rot = smem_k[d];
    if (d < rotary_dim) {
      const int half = rotary_dim >> 1;
      const int j = (d < half) ? d : (d - half);
      float c = 1.0f, s = 0.0f;
      kv_rope_neox_cos_sin_fp64(rope_pos_dev[b], j, rotary_dim, rope_theta, c, s);
      const float x0 = smem_k[j];
      const float x1 = smem_k[j + half];
      k_rot = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    const std::size_t dst_off =
        static_cast<std::size_t>(phys_pos_dev[b]) * static_cast<std::size_t>(kv_stride) +
        static_cast<std::size_t>(kvh * head_dim + d);
    k_cache_ptrs[b][dst_off] = kv_f32_to_bf16(k_rot);
    v_cache_ptrs[b][dst_off] = kv_f32_to_bf16(v_in_batch[src_base + d]);
  }
}

// ============================================================================
// 3. Real Packed 3-Bit KVarN Decode Attention Kernels (Block-64 & Graph-Safe Split-K)
// ============================================================================

template <int G_PER_WARP, int WARPS_PER_KV>
__global__ void qwen38_gqa_attn_kvarn3_blk64_kernel(
    const float* __restrict__ q_row, const float* __restrict__ gate_row,
    const std::uint16_t* __restrict__ k_cache, const std::uint16_t* __restrict__ v_cache,
    Qwen38KVarNLayerView kvarn, int kv_len, int num_blocks, int num_kv_heads,
    float* __restrict__ split_scratch, float* __restrict__ out_row) {
  const int blk = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (blk >= num_blocks || kvh >= num_kv_heads || warp >= WARPS_PER_KV) return;

  constexpr int kGroup = G_PER_WARP * WARPS_PER_KV;
  constexpr int kWordsPerHead = 24;
  const int h_base = kvh * kGroup + warp * G_PER_WARP;
  const int d0 = lane * 8;
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * kKVarNHeadDim;
  const std::size_t kvh_off = static_cast<std::size_t>(kvh) * kKVarNHeadDim + d0;
  const float scale = rsqrtf(static_cast<float>(kKVarNHeadDim));

  const int t_start = blk * kKVarNBlockK;
  const int t_end = min(t_start + kKVarNBlockK, kv_len);
  const bool has_kvarn_overlap =
      (kvarn.mid_end > kvarn.mid_start) && (t_start < kvarn.mid_end) && (t_end > kvarn.mid_start);

  // Hoist per-channel K/V (mean, std) into registers ONCE per block when overlapping the 3-bit middle.
  float k_cm[8], k_cs[8], v_cm[8], v_cs[8];
  if (has_kvarn_overlap) {
    kv_load_halfx8(kvarn.k_ch_mean + kvh_off, k_cm);
    kv_load_halfx8(kvarn.k_ch_std + kvh_off, k_cs);
    kv_load_halfx8(kvarn.v_ch_mean + kvh_off, v_cm);
    kv_load_halfx8(kvarn.v_ch_std + kvh_off, v_cs);
  }

  float q_reg[G_PER_WARP][8];
  float o_blk[G_PER_WARP][8];
  float m_blk[G_PER_WARP];
  float l_blk[G_PER_WARP];
#pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    kv_load_f32x8(q_row + static_cast<std::size_t>(h_base + g) * kKVarNHeadDim + d0, q_reg[g]);
#pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[g][j] *= scale;
    m_blk[g] = -INFINITY;
    l_blk[g] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) o_blk[g][j] = 0.0f;
  }

  for (int t = t_start; t < t_end; ++t) {
    float kf[8], vf[8];
    if (has_kvarn_overlap && t >= kvarn.mid_start && t < kvarn.mid_end) {
      const std::size_t th = static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
                             static_cast<std::size_t>(kvh);
      const float ks = __half2float(__ldg(kvarn.k_tok_scale + th));
      const float vs = __half2float(__ldg(kvarn.v_tok_scale + th));
      const std::size_t w_off = th * static_cast<std::size_t>(kWordsPerHead);
      kv_unpack_kvarn3x8_lane(kvarn.k_packed + w_off, lane, ks, k_cm, k_cs, kf);
      kv_unpack_kvarn3x8_lane(kvarn.v_packed + w_off, lane, vs, v_cm, v_cs, vf);
    } else {
      const std::size_t off = static_cast<std::size_t>(t) * kv_stride + kvh_off;
      kv_load_bf16x8(k_cache + off, kf);
      kv_load_bf16x8(v_cache + off, vf);
    }

#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const float score = kv_warp_dot_8(q_reg[g], kf);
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
      const std::size_t h_off = static_cast<std::size_t>(h_base + g) * kKVarNHeadDim + d0;
      float gate_v[8], out_v[8];
      kv_load_f32x8(gate_row + h_off, gate_v);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float gv = 1.0f / (1.0f + expf(-gate_v[j]));
        out_v[j] = (o_blk[g][j] / l_blk[g]) * gv;
      }
      kv_store_f32x8(out_row + h_off, out_v);
    }
  } else {
#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      float* dst = split_scratch +
                   (static_cast<std::size_t>(h_base + g) * static_cast<std::size_t>(num_blocks) +
                    static_cast<std::size_t>(blk)) *
                       kKVarNPartStride;
      kv_store_f32x8(dst + d0, o_blk[g]);
      if (lane == 0) {
        dst[kKVarNHeadDim] = m_blk[g];
        dst[kKVarNHeadDim + 1] = l_blk[g];
      }
    }
  }
}

__global__ void qwen38_gqa_attn_kvarn3_combine_kernel(
    const float* __restrict__ split_scratch, const float* __restrict__ gate_row,
    int num_heads, int num_blocks, float* __restrict__ out_row) {
  const int h = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  if (h >= num_heads || d >= kKVarNHeadDim) return;

  const float* base =
      split_scratch + static_cast<std::size_t>(h) * static_cast<std::size_t>(num_blocks) * kKVarNPartStride;
  float m_acc = base[kKVarNHeadDim];
  float l_acc = base[kKVarNHeadDim + 1];
  float o_acc = base[d];

  for (int b = 1; b < num_blocks; ++b) {
    const float* p = base + static_cast<std::size_t>(b) * kKVarNPartStride;
    const float m_b = p[kKVarNHeadDim];
    const float l_b = p[kKVarNHeadDim + 1];
    const float o_b = p[d];
    const float m_new = (isnan(m_acc) || isnan(m_b)) ? NAN : fmaxf(m_acc, m_b);
    const float alpha = (m_acc == m_new) ? 1.0f : expf(m_acc - m_new);
    const float beta = (m_b == m_new) ? 1.0f : expf(m_b - m_new);
    l_acc = fmaf(l_b, beta, l_acc * alpha);
    o_acc = fmaf(o_b, beta, o_acc * alpha);
    m_acc = m_new;
  }

  const std::size_t off = static_cast<std::size_t>(h) * kKVarNHeadDim + d;
  const float gv = 1.0f / (1.0f + expf(-gate_row[off]));
  out_row[off] = (o_acc / l_acc) * gv;
}

__global__ void qwen38_causal_gqa_kvarn3_generic_kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const std::uint16_t* __restrict__ k_cache, const std::uint16_t* __restrict__ v_cache,
    Qwen38KVarNLayerView kvarn, int seq_len, int pos_offset, int num_heads, int num_kv_heads,
    int head_dim, float* __restrict__ out_attn) {
  const int h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (h >= num_heads || row >= seq_len) return;

  const int d = static_cast<int>(threadIdx.x);
  const int group = num_heads / num_kv_heads;
  const int kvh = h / group;
  const int kv_stride = num_kv_heads * head_dim;
  const int words_per_head = (head_dim / 32) * 3;
  const int query_pos = pos_offset + row;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const std::size_t q_base =
      (static_cast<std::size_t>(row) * static_cast<std::size_t>(num_heads) + h) * static_cast<std::size_t>(head_dim);
  const float qd = (d < head_dim) ? (q[q_base + d] * scale) : 0.0f;

  const bool has_kvarn = (kvarn.mid_end > kvarn.mid_start);
  const std::size_t ch_idx = static_cast<std::size_t>(kvh * head_dim + d);
  const float k_cm = (has_kvarn && d < head_dim) ? __half2float(__ldg(kvarn.k_ch_mean + ch_idx)) : 0.0f;
  const float k_cs = (has_kvarn && d < head_dim) ? __half2float(__ldg(kvarn.k_ch_std + ch_idx)) : 1.0f;
  const float v_cm = (has_kvarn && d < head_dim) ? __half2float(__ldg(kvarn.v_ch_mean + ch_idx)) : 0.0f;
  const float v_cs = (has_kvarn && d < head_dim) ? __half2float(__ldg(kvarn.v_ch_std + ch_idx)) : 1.0f;

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float o_d = 0.0f;
  __shared__ float s_red[8];
  __shared__ float s_score;

  for (int t = 0; t <= query_pos; ++t) {
    float kd = 0.0f, vd = 0.0f;
    if (d < head_dim) {
      if (has_kvarn && t >= kvarn.mid_start && t < kvarn.mid_end) {
        const std::size_t th = static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
                               static_cast<std::size_t>(kvh);
        const float ks = __half2float(__ldg(kvarn.k_tok_scale + th));
        const float vs = __half2float(__ldg(kvarn.v_tok_scale + th));
        const std::size_t w_off = th * static_cast<std::size_t>(words_per_head);
        kd = kv_unpack_kvarn3_scalar(kvarn.k_packed + w_off, d, ks, k_cm, k_cs);
        vd = kv_unpack_kvarn3_scalar(kvarn.v_packed + w_off, d, vs, v_cm, v_cs);
      } else {
        const std::size_t k_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_stride) + ch_idx;
        kd = kv_bf16_to_f32(__ldg(k_cache + k_off));
        vd = kv_bf16_to_f32(__ldg(v_cache + k_off));
      }
    }
    float prod = kv_warp_sum(qd * kd);
    if ((d & 31) == 0) s_red[d >> 5] = prod;
    __syncthreads();
    if (d == 0) {
      float tot = 0.0f;
      const int wc = static_cast<int>(blockDim.x) >> 5;
      for (int w = 0; w < wc; ++w) tot += s_red[w];
      s_score = tot;
    }
    __syncthreads();
    const float score = s_score;
    const float m_new = (t == 0) ? score : ((isnan(m_i) || isnan(score)) ? NAN : fmaxf(m_i, score));
    const float alpha = (t == 0) ? 0.0f : ((m_i == m_new) ? 1.0f : expf(m_i - m_new));
    const float p = (score == m_new) ? 1.0f : expf(score - m_new);
    l_i = l_i * alpha + p;
    if (d < head_dim) o_d = o_d * alpha + p * vd;
    m_i = m_new;
    __syncthreads();
  }
  if (d < head_dim) {
    const float gv = 1.0f / (1.0f + expf(-gate[q_base + d]));
    out_attn[q_base + d] = (o_d / l_i) * gv;
  }
}

// Graph-capture-safe batched fixed-split-K KVarN decode kernel (head_dim == 256).
template <int G_PER_WARP, int WARPS_PER_KV>
__global__ void qwen38_gqa_attn_decode_batch_kvarn3_splitk_kernel(
    const float* __restrict__ q_batch, std::uint16_t* const* __restrict__ k_cache_ptrs,
    std::uint16_t* const* __restrict__ v_cache_ptrs, const Qwen38KVarNLayerView* __restrict__ kvarn_views,
    const int* __restrict__ phys_pos_dev, int batch, int num_heads, int num_kv_heads,
    float* __restrict__ split_scratch) {
  const int split = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (split >= kQwen38DecodeBatchSplits || kvh >= num_kv_heads || b >= batch || warp >= WARPS_PER_KV) return;

  constexpr int kGroup = G_PER_WARP * WARPS_PER_KV;
  constexpr int kWordsPerHead = 24;
  const int h_base = kvh * kGroup + warp * G_PER_WARP;
  const int d0 = lane * 8;
  const std::int64_t kv_len_64 = static_cast<std::int64_t>(phys_pos_dev[b]) + 1;
  if (kv_len_64 <= 0) return;
  const std::int64_t per_split_64 =
      max(static_cast<std::int64_t>(32),
          (kv_len_64 + static_cast<std::int64_t>(kQwen38DecodeBatchSplits) - 1) / kQwen38DecodeBatchSplits);
  const std::int64_t t_start_64 = static_cast<std::int64_t>(split) * per_split_64;
  const std::int64_t t_end_64 = min(kv_len_64, t_start_64 + per_split_64);
  if (t_start_64 >= kv_len_64) return;

  const Qwen38KVarNLayerView kv = kvarn_views[b];
  const bool has_kvarn_overlap =
      (kv.mid_end > kv.mid_start) && (t_start_64 < static_cast<std::int64_t>(kv.mid_end)) &&
      (t_end_64 > static_cast<std::int64_t>(kv.mid_start));

  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * kKVarNHeadDim;
  const std::size_t kvh_off = static_cast<std::size_t>(kvh) * kKVarNHeadDim + d0;

  float k_cm[8], k_cs[8], v_cm[8], v_cs[8];
  if (has_kvarn_overlap) {
    kv_load_halfx8(kv.k_ch_mean + kvh_off, k_cm);
    kv_load_halfx8(kv.k_ch_std + kvh_off, k_cs);
    kv_load_halfx8(kv.v_ch_mean + kvh_off, v_cm);
    kv_load_halfx8(kv.v_ch_std + kvh_off, v_cs);
  }

  const float* q_row = q_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads) * kKVarNHeadDim;
  const std::uint16_t* k_cache = k_cache_ptrs[b];
  const std::uint16_t* v_cache = v_cache_ptrs[b];
  const float scale = rsqrtf(static_cast<float>(kKVarNHeadDim));

  float q_reg[G_PER_WARP][8];
  float o_blk[G_PER_WARP][8];
  float m_blk[G_PER_WARP];
  float l_blk[G_PER_WARP];
#pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    kv_load_f32x8(q_row + static_cast<std::size_t>(h_base + g) * kKVarNHeadDim + d0, q_reg[g]);
#pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[g][j] *= scale;
    m_blk[g] = -INFINITY;
    l_blk[g] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) o_blk[g][j] = 0.0f;
  }

  for (std::int64_t t = t_start_64; t < t_end_64; ++t) {
    float kf[8], vf[8];
    if (has_kvarn_overlap && t >= kv.mid_start && t < kv.mid_end) {
      const std::size_t th = static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
                             static_cast<std::size_t>(kvh);
      const float ks = __half2float(__ldg(kv.k_tok_scale + th));
      const float vs = __half2float(__ldg(kv.v_tok_scale + th));
      const std::size_t w_off = th * static_cast<std::size_t>(kWordsPerHead);
      kv_unpack_kvarn3x8_lane(kv.k_packed + w_off, lane, ks, k_cm, k_cs, kf);
      kv_unpack_kvarn3x8_lane(kv.v_packed + w_off, lane, vs, v_cm, v_cs, vf);
    } else {
      const std::size_t off = static_cast<std::size_t>(t) * kv_stride + kvh_off;
      kv_load_bf16x8(k_cache + off, kf);
      kv_load_bf16x8(v_cache + off, vf);
    }

#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const float score = kv_warp_dot_8(q_reg[g], kf);
      if (t == t_start_64 || score > m_blk[g]) {
        const float alpha = (t == t_start_64) ? 0.0f : __expf(m_blk[g] - score);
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

  const std::size_t scratch_b_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads);
#pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    float* dst = split_scratch +
                 ((scratch_b_base + static_cast<std::size_t>(h_base + g)) *
                      static_cast<std::size_t>(kQwen38DecodeBatchSplits) +
                  static_cast<std::size_t>(split)) *
                     kKVarNPartStride;
    kv_store_f32x8(dst + d0, o_blk[g]);
    if (lane == 0) {
      dst[kKVarNHeadDim] = m_blk[g];
      dst[kKVarNHeadDim + 1] = l_blk[g];
    }
  }
}

__global__ void qwen38_gqa_attn_decode_batch_kvarn3_combine_kernel(
    const float* __restrict__ split_scratch, const float* __restrict__ gate_batch,
    const int* __restrict__ phys_pos_dev, int batch, int num_heads, float* __restrict__ out_batch) {
  const int h = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (b >= batch || h >= num_heads || d >= kKVarNHeadDim) return;

  const std::int64_t kv_len_64 = static_cast<std::int64_t>(phys_pos_dev[b]) + 1;
  if (kv_len_64 <= 0) return;
  const std::int64_t per_split_64 =
      max(static_cast<std::int64_t>(32),
          (kv_len_64 + static_cast<std::int64_t>(kQwen38DecodeBatchSplits) - 1) / kQwen38DecodeBatchSplits);
  const int active_splits = static_cast<int>((kv_len_64 + per_split_64 - 1) / per_split_64);

  const std::size_t hb = static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads) + h;
  const float* base = split_scratch + hb * static_cast<std::size_t>(kQwen38DecodeBatchSplits) * kKVarNPartStride;

  __shared__ float s_w[kQwen38DecodeBatchSplits];
  __shared__ float s_red[8];
  __shared__ int s_nan[8];
  __shared__ float s_m_max;
  __shared__ float s_inv_l;

  const int lane = d & 31;
  const int warp = d >> 5;
  float m_d = -INFINITY;
  float l_d = 0.0f;
  int has_nan = 0;
  if (d < active_splits) {
    const float* p = base + static_cast<std::size_t>(d) * kKVarNPartStride;
    l_d = p[kKVarNHeadDim + 1];
    const float m_raw = p[kKVarNHeadDim];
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

  float w_s = 0.0f;
  float l_contrib = 0.0f;
  if (d < active_splits) {
    if (isnan(m_max)) {
      w_s = NAN;
      l_contrib = NAN;
    } else if (l_d > 0.0f) {
      w_s = (m_d == m_max) ? 1.0f : expf(m_d - m_max);
      l_contrib = l_d * w_s;
    }
    s_w[d] = w_s;
  }
  float wl = l_contrib;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) wl += __shfl_down_sync(0xffffffffu, wl, off);
  if (lane == 0) s_red[warp] = wl;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) s_inv_l = (v > 0.0f) ? (1.0f / v) : NAN;
  }
  __syncthreads();

  float o_acc = 0.0f;
  for (int s = 0; s < active_splits; ++s) {
    const float w = s_w[s];
    if (w != 0.0f || isnan(w)) {
      o_acc = fmaf(base[static_cast<std::size_t>(s) * kKVarNPartStride + d], w, o_acc);
    }
  }
  const std::size_t off = hb * kKVarNHeadDim + d;
  const float gv = 1.0f / (1.0f + expf(-gate_batch[off]));
  out_batch[off] = (o_acc * s_inv_l) * gv;
}

__global__ void qwen38_gqa_attn_decode_batch_kvarn3_generic_kernel(
    const float* __restrict__ q_batch, const float* __restrict__ gate_batch,
    std::uint16_t* const* __restrict__ k_cache_ptrs, std::uint16_t* const* __restrict__ v_cache_ptrs,
    const Qwen38KVarNLayerView* __restrict__ kvarn_views, const int* __restrict__ phys_pos_dev,
    int batch, int num_heads, int num_kv_heads, int head_dim, float* __restrict__ out_batch) {
  const int h = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (b >= batch || h >= num_heads) return;

  const int group = num_heads / num_kv_heads;
  const int kvh = h / group;
  const int kv_stride = num_kv_heads * head_dim;
  const int words_per_head = (head_dim / 32) * 3;
  const int query_pos = phys_pos_dev[b];
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const std::size_t q_base =
      (static_cast<std::size_t>(b) * static_cast<std::size_t>(num_heads) + h) * static_cast<std::size_t>(head_dim);
  const float qd = (d < head_dim) ? (q_batch[q_base + d] * scale) : 0.0f;

  const Qwen38KVarNLayerView kv = kvarn_views[b];
  const bool has_kvarn = (kv.mid_end > kv.mid_start);
  const std::size_t ch_idx = static_cast<std::size_t>(kvh * head_dim + d);
  const float k_cm = (has_kvarn && d < head_dim) ? __half2float(__ldg(kv.k_ch_mean + ch_idx)) : 0.0f;
  const float k_cs = (has_kvarn && d < head_dim) ? __half2float(__ldg(kv.k_ch_std + ch_idx)) : 1.0f;
  const float v_cm = (has_kvarn && d < head_dim) ? __half2float(__ldg(kv.v_ch_mean + ch_idx)) : 0.0f;
  const float v_cs = (has_kvarn && d < head_dim) ? __half2float(__ldg(kv.v_ch_std + ch_idx)) : 1.0f;
  const std::uint16_t* k_cache = k_cache_ptrs[b];
  const std::uint16_t* v_cache = v_cache_ptrs[b];

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float o_d = 0.0f;
  __shared__ float s_red[8];
  __shared__ float s_score;

  for (int t = 0; t <= query_pos; ++t) {
    float kd = 0.0f, vd = 0.0f;
    if (d < head_dim) {
      if (has_kvarn && t >= kv.mid_start && t < kv.mid_end) {
        const std::size_t th = static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
                               static_cast<std::size_t>(kvh);
        const float ks = __half2float(__ldg(kv.k_tok_scale + th));
        const float vs = __half2float(__ldg(kv.v_tok_scale + th));
        const std::size_t w_off = th * static_cast<std::size_t>(words_per_head);
        kd = kv_unpack_kvarn3_scalar(kv.k_packed + w_off, d, ks, k_cm, k_cs);
        vd = kv_unpack_kvarn3_scalar(kv.v_packed + w_off, d, vs, v_cm, v_cs);
      } else {
        const std::size_t k_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_stride) + ch_idx;
        kd = kv_bf16_to_f32(__ldg(k_cache + k_off));
        vd = kv_bf16_to_f32(__ldg(v_cache + k_off));
      }
    }
    float prod = kv_warp_sum(qd * kd);
    if ((d & 31) == 0) s_red[d >> 5] = prod;
    __syncthreads();
    if (d == 0) {
      float tot = 0.0f;
      const int wc = static_cast<int>(blockDim.x) >> 5;
      for (int w = 0; w < wc; ++w) tot += s_red[w];
      s_score = tot;
    }
    __syncthreads();
    const float score = s_score;
    const float m_new = (t == 0) ? score : ((isnan(m_i) || isnan(score)) ? NAN : fmaxf(m_i, score));
    const float alpha = (t == 0) ? 0.0f : ((m_i == m_new) ? 1.0f : expf(m_i - m_new));
    const float p = (score == m_new) ? 1.0f : expf(score - m_new);
    l_i = l_i * alpha + p;
    if (d < head_dim) o_d = o_d * alpha + p * vd;
    m_i = m_new;
    __syncthreads();
  }
  if (d < head_dim) {
    const float gv = 1.0f / (1.0f + expf(-gate_batch[q_base + d]));
    out_batch[q_base + d] = (o_d / l_i) * gv;
  }
}

}  // namespace

// ============================================================================
// Public C++ Launchers
// ============================================================================

void qwen38_cuda_kvarn_compute_stats_bf16(const __nv_bfloat16* kv_bf16, int mid_start, int mid_end,
                                          int num_kv_heads, int head_dim, float var_eps,
                                          __half* ch_mean_out, __half* ch_std_out, cudaStream_t stream) {
  if (mid_end <= mid_start) return;
  if (!kv_bf16 || !ch_mean_out || !ch_std_out || mid_start < 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      (head_dim % 32) != 0 || !std::isfinite(var_eps) || var_eps <= 0.0f) {
    throw std::invalid_argument("qwen38_cuda_kvarn_compute_stats_bf16 invalid arguments");
  }
  const int kv_stride = num_kv_heads * head_dim;
  kvarn_compute_stats_bf16_kernel<<<kv_stride, 128, 0, stream>>>(
      reinterpret_cast<const std::uint16_t*>(kv_bf16), mid_start, mid_end, kv_stride, var_eps, ch_mean_out,
      ch_std_out);
  kvarn_check(cudaGetLastError(), "qwen38_cuda_kvarn_compute_stats_bf16 launch");
}

void qwen38_cuda_kvarn_pack_bf16_to_3bit(const __nv_bfloat16* kv_bf16, const __half* ch_mean, const __half* ch_std,
                                         int pack_start, int pack_end, int num_kv_heads, int head_dim,
                                         std::uint32_t* packed_out, __half* tok_scale_out, cudaStream_t stream) {
  if (pack_end <= pack_start) return;
  if (!kv_bf16 || !ch_mean || !ch_std || !packed_out || !tok_scale_out || pack_start < 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || (head_dim % 32) != 0) {
    throw std::invalid_argument("qwen38_cuda_kvarn_pack_bf16_to_3bit invalid arguments");
  }
  const int n_pack = pack_end - pack_start;
  const bool aligned = ((reinterpret_cast<std::uintptr_t>(kv_bf16) & 15u) == 0u);
  if (head_dim == kKVarNHeadDim && aligned) {
    kvarn_pack_bf16_to_3bit_hd256_kernel<<<dim3(n_pack, num_kv_heads), 32, 0, stream>>>(
        reinterpret_cast<const std::uint16_t*>(kv_bf16), ch_mean, ch_std, pack_start, n_pack, num_kv_heads,
        packed_out, tok_scale_out);
  } else {
    kvarn_pack_bf16_to_3bit_generic_kernel<<<dim3(n_pack, num_kv_heads), 32, 0, stream>>>(
        reinterpret_cast<const std::uint16_t*>(kv_bf16), ch_mean, ch_std, pack_start, n_pack, num_kv_heads, head_dim,
        packed_out, tok_scale_out);
  }
  kvarn_check(cudaGetLastError(), "qwen38_cuda_kvarn_pack_bf16_to_3bit launch");
}

void qwen38_cuda_kvarn_unpack_3bit_to_bf16(const std::uint32_t* packed_in, const __half* tok_scale_in,
                                           const __half* ch_mean, const __half* ch_std,
                                           int unpack_start, int unpack_end, int num_kv_heads, int head_dim,
                                           __nv_bfloat16* kv_bf16_out, cudaStream_t stream) {
  if (unpack_end <= unpack_start) return;
  if (!packed_in || !tok_scale_in || !ch_mean || !ch_std || !kv_bf16_out || unpack_start < 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || head_dim > 1024 || (head_dim % 32) != 0) {
    throw std::invalid_argument("qwen38_cuda_kvarn_unpack_3bit_to_bf16 invalid arguments");
  }
  const int n_unpack = unpack_end - unpack_start;
  kvarn_unpack_3bit_to_bf16_kernel<<<dim3(n_unpack, num_kv_heads), head_dim, 0, stream>>>(
      packed_in, tok_scale_in, ch_mean, ch_std, unpack_start, n_unpack, num_kv_heads, head_dim,
      reinterpret_cast<std::uint16_t*>(kv_bf16_out));
  kvarn_check(cudaGetLastError(), "qwen38_cuda_kvarn_unpack_3bit_to_bf16 launch");
}

void qwen38_cuda_kvarn_fill_bf16_range(__nv_bfloat16* kv_bf16, int start_tok, int end_tok,
                                       int num_kv_heads, int head_dim, bool fill_nan, cudaStream_t stream) {
  if (end_tok <= start_tok) return;
  if (!kv_bf16 || start_tok < 0 || num_kv_heads <= 0 || head_dim <= 0) {
    throw std::invalid_argument("qwen38_cuda_kvarn_fill_bf16_range invalid arguments");
  }
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(head_dim);
  const std::size_t off = static_cast<std::size_t>(start_tok) * kv_stride;
  const std::size_t count = static_cast<std::size_t>(end_tok - start_tok) * kv_stride;
  const std::uint16_t val = fill_nan ? static_cast<std::uint16_t>(0x7fc0u) : static_cast<std::uint16_t>(0x0000u);
  kvarn_fill_u16_kernel<<<static_cast<unsigned int>((count + 255u) / 256u), 256, 0, stream>>>(
      reinterpret_cast<std::uint16_t*>(kv_bf16) + off, count, val);
  kvarn_check(cudaGetLastError(), "qwen38_cuda_kvarn_fill_bf16_range launch");
}

void qwen38_cuda_full_attn_gated_f32_kvarn3(
    const float* q_with_gate, float* k_raw_inout, const float* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    float rms_eps, float rope_theta, int seq_len, int pos_offset,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int max_cache_len,
    const Qwen38KVarNLayerView& kvarn,
    float* q_scratch, float* gate_scratch, float* out_attn,
    cudaStream_t stream, float* split_scratch,
    std::size_t split_scratch_floats, std::int64_t rope_pos_offset) {
  if (seq_len < 1 || seq_len > kKVarNMaxGridY || max_cache_len < 1 || pos_offset < 0 ||
      pos_offset > max_cache_len - seq_len || num_heads < 1 || num_kv_heads < 1 || head_dim < 1 ||
      head_dim > 256 || (head_dim % 32) != 0 || rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 ||
      (num_heads % num_kv_heads) != 0) {
    throw std::invalid_argument("qwen38_cuda_full_attn_gated_f32_kvarn3 invalid dimensions");
  }
  const int q_total = num_heads * head_dim;
  const int kv_stride = num_kv_heads * head_dim;
  const std::int64_t eff_rope_pos = (rope_pos_offset >= 0) ? rope_pos_offset : static_cast<std::int64_t>(pos_offset);

  kvarn_split_q_gate_f32_kernel<<<dim3((q_total + 255) / 256, seq_len), 256, 0, stream>>>(
      q_with_gate, q_scratch, gate_scratch, seq_len, num_heads, head_dim);
  kvarn_check(cudaGetLastError(), "kvarn3 split_q_gate launch");

  kvarn_rmsnorm_zc_f32_kernel<<<seq_len * num_heads, 256, 0, stream>>>(
      q_scratch, reinterpret_cast<const std::uint16_t*>(q_norm_w), rms_eps, seq_len * num_heads, head_dim);
  kvarn_check(cudaGetLastError(), "kvarn3 q_norm launch");

  kvarn_rmsnorm_zc_f32_kernel<<<seq_len * num_kv_heads, 256, 0, stream>>>(
      k_raw_inout, reinterpret_cast<const std::uint16_t*>(k_norm_w), rms_eps, seq_len * num_kv_heads, head_dim);
  kvarn_check(cudaGetLastError(), "kvarn3 k_norm launch");

  const int half = rotary_dim >> 1;
  if (half > 0) {
    kvarn_partial_rope_f32_kernel<<<dim3((num_heads * half + 127) / 128, seq_len), 128, 0, stream>>>(
        q_scratch, seq_len, num_heads, head_dim, rotary_dim, eff_rope_pos, rope_theta);
    kvarn_check(cudaGetLastError(), "kvarn3 q_rope launch");
    kvarn_partial_rope_f32_kernel<<<dim3((num_kv_heads * half + 127) / 128, seq_len), 128, 0, stream>>>(
        k_raw_inout, seq_len, num_kv_heads, head_dim, rotary_dim, eff_rope_pos, rope_theta);
    kvarn_check(cudaGetLastError(), "kvarn3 k_rope launch");
  }

  auto* kc_u16 = reinterpret_cast<std::uint16_t*>(k_cache);
  auto* vc_u16 = reinterpret_cast<std::uint16_t*>(v_cache);
  const std::size_t cache_off = static_cast<std::size_t>(pos_offset) * static_cast<std::size_t>(kv_stride);
  const std::size_t kv_elems = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kv_stride);
  kvarn_f32_to_bf16_kernel<<<static_cast<unsigned int>((kv_elems + 255u) / 256u), 256, 0, stream>>>(
      k_raw_inout, kc_u16 + cache_off, kv_elems);
  kvarn_check(cudaGetLastError(), "kvarn3 k_bf16 write launch");
  kvarn_f32_to_bf16_kernel<<<static_cast<unsigned int>((kv_elems + 255u) / 256u), 256, 0, stream>>>(
      v_in, vc_u16 + cache_off, kv_elems);
  kvarn_check(cudaGetLastError(), "kvarn3 v_bf16 write launch");

  const int group = num_heads / num_kv_heads;
  const std::int64_t max_kv_len_64 = static_cast<std::int64_t>(pos_offset) + static_cast<std::int64_t>(seq_len);
  const std::int64_t max_num_blocks_64 = (max_kv_len_64 + kKVarNBlockK - 1) / kKVarNBlockK;
  const std::size_t need_scratch =
      static_cast<std::size_t>(num_heads) * static_cast<std::size_t>(max_num_blocks_64) * kKVarNPartStride;
  const bool have_scratch = (max_num_blocks_64 == 1) ||
                            (split_scratch != nullptr && split_scratch_floats >= need_scratch);
  const bool aligned = ((reinterpret_cast<std::uintptr_t>(q_scratch) & 15u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(gate_scratch) & 15u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(out_attn) & 15u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(kc_u16) & 15u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(vc_u16) & 15u) == 0u) &&
                       (split_scratch == nullptr || ((reinterpret_cast<std::uintptr_t>(split_scratch) & 15u) == 0u));
  const bool fast_shape = have_scratch && aligned && (head_dim == kKVarNHeadDim) &&
                          (group == 6 || group == 4 || group == 2 || group == 1);

  if (fast_shape) {
    for (int r = 0; r < seq_len; ++r) {
      const int kv_len = pos_offset + r + 1;
      const int num_blocks = (kv_len + kKVarNBlockK - 1) / kKVarNBlockK;
      const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(q_total);
      const float* qr = q_scratch + row_off;
      const float* gr = gate_scratch + row_off;
      float* out_r = out_attn + row_off;
      if (group == 6) {
        qwen38_gqa_attn_kvarn3_blk64_kernel<3, 2><<<dim3(num_blocks, num_kv_heads), 64, 0, stream>>>(
            qr, gr, kc_u16, vc_u16, kvarn, kv_len, num_blocks, num_kv_heads, split_scratch, out_r);
      } else if (group == 4) {
        qwen38_gqa_attn_kvarn3_blk64_kernel<4, 1><<<dim3(num_blocks, num_kv_heads), 32, 0, stream>>>(
            qr, gr, kc_u16, vc_u16, kvarn, kv_len, num_blocks, num_kv_heads, split_scratch, out_r);
      } else if (group == 2) {
        qwen38_gqa_attn_kvarn3_blk64_kernel<2, 1><<<dim3(num_blocks, num_kv_heads), 32, 0, stream>>>(
            qr, gr, kc_u16, vc_u16, kvarn, kv_len, num_blocks, num_kv_heads, split_scratch, out_r);
      } else {
        qwen38_gqa_attn_kvarn3_blk64_kernel<1, 1><<<dim3(num_blocks, num_kv_heads), 32, 0, stream>>>(
            qr, gr, kc_u16, vc_u16, kvarn, kv_len, num_blocks, num_kv_heads, split_scratch, out_r);
      }
      kvarn_check(cudaGetLastError(), "kvarn3 blk64 launch");
      if (num_blocks > 1) {
        qwen38_gqa_attn_kvarn3_combine_kernel<<<num_heads, kKVarNHeadDim, 0, stream>>>(
            split_scratch, gr, num_heads, num_blocks, out_r);
        kvarn_check(cudaGetLastError(), "kvarn3 combine launch");
      }
    }
    return;
  }

  qwen38_causal_gqa_kvarn3_generic_kernel<<<dim3(num_heads, seq_len), 256, 0, stream>>>(
      q_scratch, gate_scratch, kc_u16, vc_u16, kvarn, seq_len, pos_offset, num_heads, num_kv_heads, head_dim, out_attn);
  kvarn_check(cudaGetLastError(), "kvarn3 generic causal launch");
}

void qwen38_cuda_full_attn_decode_batch_f32_kvarn3(
    const float* q_with_gate_batch, const float* k_raw_batch, const float* v_in_batch,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int batch,
    const int* phys_pos_dev, const std::int64_t* rope_pos_dev, int num_heads, int num_kv_heads, int head_dim,
    int rotary_dim, __nv_bfloat16* const* k_cache_ptrs_dev, __nv_bfloat16* const* v_cache_ptrs_dev,
    const Qwen38KVarNLayerView* kvarn_views_dev,
    float* q_scratch, float* gate_scratch, float* split_scratch, std::size_t split_scratch_floats,
    float* out_attn_batch, bool use_fast_attn, cudaStream_t stream) {
  if (batch <= 0) return;
  if (batch > kKVarNMaxGridY || head_dim <= 0 || head_dim > 256 || (head_dim % 32) != 0 || num_heads <= 0 ||
      num_kv_heads <= 0 || rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 ||
      (num_heads % num_kv_heads) != 0 || kvarn_views_dev == nullptr) {
    throw std::invalid_argument("qwen38_cuda_full_attn_decode_batch_f32_kvarn3 invalid arguments");
  }
  auto* const* kc_ptrs = reinterpret_cast<std::uint16_t* const*>(k_cache_ptrs_dev);
  auto* const* vc_ptrs = reinterpret_cast<std::uint16_t* const*>(v_cache_ptrs_dev);

  kvarn_prep_q_batch_kernel<<<dim3(num_heads, batch), 256, 0, stream>>>(
      q_with_gate_batch, reinterpret_cast<const std::uint16_t*>(q_norm_w), rms_eps, rope_theta, rope_pos_dev, batch,
      num_heads, head_dim, rotary_dim, q_scratch, gate_scratch);
  kvarn_check(cudaGetLastError(), "kvarn3 batch prep_q launch");

  kvarn_prep_kv_batch_kernel<<<dim3(num_kv_heads, batch), 256, 0, stream>>>(
      k_raw_batch, v_in_batch, reinterpret_cast<const std::uint16_t*>(k_norm_w), rms_eps, rope_theta, phys_pos_dev,
      rope_pos_dev, batch, num_kv_heads, head_dim, rotary_dim, kc_ptrs, vc_ptrs);
  kvarn_check(cudaGetLastError(), "kvarn3 batch prep_kv launch");

  const int group = num_heads / num_kv_heads;
  const std::size_t need_scratch = qwen38_cuda_full_attn_decode_batch_scratch_floats(batch, num_heads);
  const bool aligned = ((reinterpret_cast<std::uintptr_t>(q_scratch) & 15u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(split_scratch) & 15u) == 0u);
  const bool fast_shape = use_fast_attn && aligned && (head_dim == kKVarNHeadDim) &&
                          (group == 6 || group == 4 || group == 2 || group == 1) &&
                          (split_scratch != nullptr) && (split_scratch_floats >= need_scratch);

  if (fast_shape) {
    const dim3 sgrid(kQwen38DecodeBatchSplits, num_kv_heads, batch);
    if (group == 6) {
      qwen38_gqa_attn_decode_batch_kvarn3_splitk_kernel<3, 2><<<sgrid, 64, 0, stream>>>(
          q_scratch, kc_ptrs, vc_ptrs, kvarn_views_dev, phys_pos_dev, batch, num_heads, num_kv_heads, split_scratch);
    } else if (group == 4) {
      qwen38_gqa_attn_decode_batch_kvarn3_splitk_kernel<4, 1><<<sgrid, 32, 0, stream>>>(
          q_scratch, kc_ptrs, vc_ptrs, kvarn_views_dev, phys_pos_dev, batch, num_heads, num_kv_heads, split_scratch);
    } else if (group == 2) {
      qwen38_gqa_attn_decode_batch_kvarn3_splitk_kernel<2, 1><<<sgrid, 32, 0, stream>>>(
          q_scratch, kc_ptrs, vc_ptrs, kvarn_views_dev, phys_pos_dev, batch, num_heads, num_kv_heads, split_scratch);
    } else {
      qwen38_gqa_attn_decode_batch_kvarn3_splitk_kernel<1, 1><<<sgrid, 32, 0, stream>>>(
          q_scratch, kc_ptrs, vc_ptrs, kvarn_views_dev, phys_pos_dev, batch, num_heads, num_kv_heads, split_scratch);
    }
    kvarn_check(cudaGetLastError(), "kvarn3 batch splitk launch");
    qwen38_gqa_attn_decode_batch_kvarn3_combine_kernel<<<dim3(num_heads, batch), kKVarNHeadDim, 0, stream>>>(
        split_scratch, gate_scratch, phys_pos_dev, batch, num_heads, out_attn_batch);
    kvarn_check(cudaGetLastError(), "kvarn3 batch combine launch");
  } else {
    qwen38_gqa_attn_decode_batch_kvarn3_generic_kernel<<<dim3(num_heads, batch), 256, 0, stream>>>(
        q_scratch, gate_scratch, kc_ptrs, vc_ptrs, kvarn_views_dev, phys_pos_dev, batch, num_heads, num_kv_heads,
        head_dim, out_attn_batch);
    kvarn_check(cudaGetLastError(), "kvarn3 batch generic launch");
  }
}

}  // namespace ingine::backends::qwen38
