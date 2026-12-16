#include "ingine/qsa_sidecar_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ingine {
namespace {

inline void qsa_cuda_check(cudaError_t err, const char* expr) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("qsa_sidecar CUDA error in ") + expr + ": " + cudaGetErrorString(err));
  }
}

#define QSA_CUDA_CHECK(expr) qsa_cuda_check((expr), #expr)

__device__ __forceinline__ float qsa_bf16_bits_to_f32(std::uint16_t bits) {
  return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

__device__ __forceinline__ std::uint16_t qsa_f32_to_bf16_bits(float v) {
  std::uint32_t u = __float_as_uint(v);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
    return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  }
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ void qsa_unpack_bf16x8_u4(uint4 raw, float out[8]) {
  out[0] = __uint_as_float((raw.x & 0x0000ffffu) << 16);
  out[1] = __uint_as_float(raw.x & 0xffff0000u);
  out[2] = __uint_as_float((raw.y & 0x0000ffffu) << 16);
  out[3] = __uint_as_float(raw.y & 0xffff0000u);
  out[4] = __uint_as_float((raw.z & 0x0000ffffu) << 16);
  out[5] = __uint_as_float(raw.z & 0xffff0000u);
  out[6] = __uint_as_float((raw.w & 0x0000ffffu) << 16);
  out[7] = __uint_as_float(raw.w & 0xffff0000u);
}

__device__ __forceinline__ void qsa_load_f32x8(const float* __restrict__ ptr, float out[8]) {
  const float4 v0 = *reinterpret_cast<const float4*>(ptr);
  const float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
  out[0] = v0.x;
  out[1] = v0.y;
  out[2] = v0.z;
  out[3] = v0.w;
  out[4] = v1.x;
  out[5] = v1.y;
  out[6] = v1.z;
  out[7] = v1.w;
}

__device__ __forceinline__ void qsa_store_f32x8(float* __restrict__ ptr, const float in[8]) {
  *reinterpret_cast<float4*>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
  *reinterpret_cast<float4*>(ptr + 4) = make_float4(in[4], in[5], in[6], in[7]);
}

__device__ __forceinline__ float qsa_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float qsa_block_sum_128(float v) {
  __shared__ float sm[4];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = qsa_warp_sum(v);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float out = 0.0f;
  if (warp == 0) {
    out = (lane < 4) ? sm[lane] : 0.0f;
    out = qsa_warp_sum(out);
    if (lane == 0) sm[0] = out;
  }
  __syncthreads();
  const float res = sm[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ int qsa_block_sum_i32_256(int v) {
  __shared__ int sm[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int s = (lane < 8) ? sm[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (lane == 0) sm[0] = s;
  }
  __syncthreads();
  const int res = sm[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ int qsa_block_inclusive_scan_256(int v, int* total_out) {
  __shared__ int warp_totals[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, x, off);
    if (lane >= off) x += n;
  }
  if (lane == 31) warp_totals[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int wt = (lane < 8) ? warp_totals[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, wt, off);
      if (lane >= off) wt += n;
    }
    if (lane < 8) warp_totals[lane] = wt;
  }
  __syncthreads();
  const int tot = warp_totals[7];
  const int warp_prefix = (warp > 0) ? warp_totals[warp - 1] : 0;
  __syncthreads();
  if (total_out) *total_out = tot;
  return warp_prefix + x;
}

__device__ __forceinline__ std::uint32_t qsa_float_to_ordered_u32(float x) {
  if (isnan(x)) return 0u;
  if (x == 0.0f) x = 0.0f;
  const std::uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__device__ __forceinline__ void qsa_dev_rope_cos_sin_fp64(std::int64_t pos, int j, int rotary_dim, float rope_theta,
                                                          float& cos_out, float& sin_out) {
  constexpr double kTwoPi = 6.283185307179586476925286766559005768;
  const double exp_arg = -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim);
  const double inv_freq = pow(static_cast<double>(rope_theta), exp_arg);
  const double angle = fmod(static_cast<double>(pos) * inv_freq, kTwoPi);
  double ds = 0.0;
  double dc = 1.0;
  sincos(angle, &ds, &dc);
  cos_out = static_cast<float>(dc);
  sin_out = static_cast<float>(ds);
}

// Coalesced warp-per-row FP32 linear projection: y[m, row] = dot(x[m], w[row]).
// Grid: dim3((out_features + 3) / 4, m), block: 128 (4 warps).
__global__ void qsa_linear_f32_kernel(const float* __restrict__ x, const float* __restrict__ w, int m,
                                      int out_features, int in_features, float* __restrict__ y) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  const int tok = blockIdx.y;
  if (tok >= m || row >= out_features) return;

  const float* x_row = x + static_cast<std::size_t>(tok) * static_cast<std::size_t>(in_features);
  const float* w_row = w + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_features);

  float acc = 0.0f;
  if ((in_features & 3) == 0 && (reinterpret_cast<std::uintptr_t>(x_row) & 15u) == 0u &&
      (reinterpret_cast<std::uintptr_t>(w_row) & 15u) == 0u) {
    const int n4 = in_features >> 2;
    const auto* x4 = reinterpret_cast<const float4*>(x_row);
    const auto* w4 = reinterpret_cast<const float4*>(w_row);
    for (int i = lane; i < n4; i += 32) {
      const float4 xv = __ldg(x4 + i);
      const float4 wv = __ldg(w4 + i);
      acc = fmaf(xv.x, wv.x, acc);
      acc = fmaf(xv.y, wv.y, acc);
      acc = fmaf(xv.z, wv.z, acc);
      acc = fmaf(xv.w, wv.w, acc);
    }
  } else {
    for (int i = lane; i < in_features; i += 32) {
      acc = fmaf(x_row[i], w_row[i], acc);
    }
  }
  acc = qsa_warp_sum(acc);
  if (lane == 0) {
    y[static_cast<std::size_t>(tok) * static_cast<std::size_t>(out_features) + static_cast<std::size_t>(row)] = acc;
  }
}

// Fused M=1 Q_idx + K_idx projection sharing normed_hidden[hidden_size].
// Grid: (q_rows + k_rows + 3) / 4, block: 128.
__global__ void qsa_fused_qk_proj_m1_kernel(const float* __restrict__ x, const float* __restrict__ w_q,
                                            const float* __restrict__ w_k, int q_rows, int k_rows, int in_features,
                                            float* __restrict__ q_out, float* __restrict__ k_out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g_row = blockIdx.x * 4 + warp;
  if (g_row >= q_rows + k_rows) return;

  const bool is_q = (g_row < q_rows);
  const int local_row = is_q ? g_row : (g_row - q_rows);
  const float* w_row =
      (is_q ? w_q : w_k) + static_cast<std::size_t>(local_row) * static_cast<std::size_t>(in_features);

  float acc = 0.0f;
  if ((in_features & 3) == 0 && (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u &&
      (reinterpret_cast<std::uintptr_t>(w_row) & 15u) == 0u) {
    const int n4 = in_features >> 2;
    const auto* x4 = reinterpret_cast<const float4*>(x);
    const auto* w4 = reinterpret_cast<const float4*>(w_row);
    for (int i = lane; i < n4; i += 32) {
      const float4 xv = __ldg(x4 + i);
      const float4 wv = __ldg(w4 + i);
      acc = fmaf(xv.x, wv.x, acc);
      acc = fmaf(xv.y, wv.y, acc);
      acc = fmaf(xv.z, wv.z, acc);
      acc = fmaf(xv.w, wv.w, acc);
    }
  } else {
    for (int i = lane; i < in_features; i += 32) {
      acc = fmaf(x[i], w_row[i], acc);
    }
  }
  acc = qsa_warp_sum(acc);
  if (lane == 0) {
    if (is_q) {
      q_out[local_row] = acc;
    } else {
      k_out[local_row] = acc;
    }
  }
}

// In-place per-row RMSNorm (zero-centered or standard) for [rows, dim].
// Grid: rows, block: 128.
__global__ void qsa_rmsnorm_f32_inplace_kernel(float* __restrict__ x, const float* __restrict__ w, int rows, int dim,
                                               float eps, bool zero_centered) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  float* row = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
  float ss = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = row[d];
    ss += v * v;
  }
  const float total_ss = qsa_block_sum_128(ss);
  const float inv = rsqrtf(total_ss / static_cast<float>(dim) + eps);
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float sc = zero_centered ? (1.0f + w[d]) : w[d];
    row[d] = (row[d] * inv) * sc;
  }
}

// Pools newly completed blocks [first_blk, end_blk) during prefill ingest using prior k_tail_normed + k_chunk_normed.
// Grid: (end_blk - first_blk), block: 128.
__global__ void qsa_pool_blocks_prefill_kernel(const float* __restrict__ k_tail_prev,
                                               const float* __restrict__ k_chunk_normed,
                                               const float* __restrict__ k_block_norm, int pos_offset, int first_blk,
                                               int end_blk, int block_size, int head_dim, int rope_dim, float rms_eps,
                                               bool zero_centered, float rope_theta,
                                               float* __restrict__ k_blocks_rot) {
  const int blk = first_blk + static_cast<int>(blockIdx.x);
  if (blk >= end_blk) return;

  extern __shared__ float s_blk[];  // [head_dim]
  const float inv_r = 1.0f / static_cast<float>(block_size);
  float ss = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float sum = 0.0f;
    for (int o = 0; o < block_size; ++o) {
      const int g_pos = blk * block_size + o;
      if (g_pos < pos_offset) {
        sum += k_tail_prev[static_cast<std::size_t>(o) * static_cast<std::size_t>(head_dim) + d];
      } else {
        sum += k_chunk_normed[static_cast<std::size_t>(g_pos - pos_offset) * static_cast<std::size_t>(head_dim) + d];
      }
    }
    const float v = sum * inv_r;
    s_blk[d] = v;
    ss += v * v;
  }
  const float total_ss = qsa_block_sum_128(ss);
  const float inv = rsqrtf(total_ss / static_cast<float>(head_dim) + rms_eps);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float sc = zero_centered ? (1.0f + k_block_norm[d]) : k_block_norm[d];
    s_blk[d] = (s_blk[d] * inv) * sc;
  }
  __syncthreads();

  const int half = rope_dim >> 1;
  const std::int64_t blk_pos = static_cast<std::int64_t>(blk) * static_cast<std::int64_t>(block_size);
  for (int j = threadIdx.x; j < half; j += blockDim.x) {
    float c = 1.0f, s = 0.0f;
    qsa_dev_rope_cos_sin_fp64(blk_pos, j, rope_dim, rope_theta, c, s);
    const float x0 = s_blk[j];
    const float x1 = s_blk[j + half];
    s_blk[j] = x0 * c - x1 * s;
    s_blk[j + half] = x1 * c + x0 * s;
  }
  __syncthreads();

  float* dst = k_blocks_rot + static_cast<std::size_t>(blk) * static_cast<std::size_t>(head_dim);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    dst[d] = s_blk[d];
  }
}

// Updates k_tail_normed after ingesting [pos_offset, pos_offset + m).
// Grid: 1, block: 128.
__global__ void qsa_update_tail_prefill_kernel(const float* __restrict__ k_chunk_normed, int pos_offset, int m,
                                               int block_size, int head_dim, float* __restrict__ k_tail_normed) {
  const int new_end = pos_offset + m;
  const int new_blk_start = (new_end / block_size) * block_size;
  const int copy_from = max(pos_offset, new_blk_start);
  const int copy_cnt = new_end - copy_from;
  for (int o = 0; o < copy_cnt; ++o) {
    const int dst_slot = (copy_from - new_blk_start) + o;
    const int src_row = (copy_from - pos_offset) + o;
    float* dst = k_tail_normed + static_cast<std::size_t>(dst_slot) * static_cast<std::size_t>(head_dim);
    const float* src = k_chunk_normed + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(head_dim);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      dst[d] = src[d];
    }
  }
}

// M=1 fused Q norm + RoPE (blocks 0..num_heads-1) and K norm (optional when !skip_pre_pool_k_norm)
// + tail store + optional block completion (block num_heads).
// Grid: num_heads + 1, block: 128.
__global__ void qsa_norm_rope_update_m1_kernel(float* __restrict__ q_idx, const float* __restrict__ q_norm,
                                               float* __restrict__ k_tmp, const float* __restrict__ k_norm,
                                               const float* __restrict__ k_block_norm,
                                               float* __restrict__ k_tail_normed, float* __restrict__ k_blocks_rot,
                                               int num_heads, int head_dim, int rope_dim, int block_size, int pos,
                                               float rms_eps, bool zero_centered, bool skip_pre_pool_k_norm,
                                               float rope_theta) {
  extern __shared__ float sm[];  // [head_dim]
  const int bidx = static_cast<int>(blockIdx.x);
  if (bidx < num_heads) {
    float* qh = q_idx + static_cast<std::size_t>(bidx) * static_cast<std::size_t>(head_dim);
    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      const float v = qh[d];
      sm[d] = v;
      ss += v * v;
    }
    const float total_ss = qsa_block_sum_128(ss);
    const float inv = rsqrtf(total_ss / static_cast<float>(head_dim) + rms_eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      const float sc = zero_centered ? (1.0f + q_norm[d]) : q_norm[d];
      sm[d] = (sm[d] * inv) * sc;
    }
    __syncthreads();
    const int half = rope_dim >> 1;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
      float c = 1.0f, s = 0.0f;
      qsa_dev_rope_cos_sin_fp64(static_cast<std::int64_t>(pos), j, rope_dim, rope_theta, c, s);
      const float x0 = sm[j];
      const float x1 = sm[j + half];
      sm[j] = x0 * c - x1 * s;
      sm[j + half] = x1 * c + x0 * s;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      qh[d] = sm[d];
    }
    return;
  }

  // Block num_heads: K_idx (raw when skip_pre_pool_k_norm, else RMSNorm) -> append into k_tail_normed[pos % block_size],
  // then pool + k_block_norm + RoPE if block completed.
  const int tail_slot = pos % block_size;
  float* tail_dst = k_tail_normed + static_cast<std::size_t>(tail_slot) * static_cast<std::size_t>(head_dim);
  if (skip_pre_pool_k_norm) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      tail_dst[d] = k_tmp[d];
    }
  } else {
    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      const float v = k_tmp[d];
      sm[d] = v;
      ss += v * v;
    }
    const float total_ss = qsa_block_sum_128(ss);
    const float inv = rsqrtf(total_ss / static_cast<float>(head_dim) + rms_eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      const float sc = zero_centered ? (1.0f + k_norm[d]) : k_norm[d];
      const float kn = (sm[d] * inv) * sc;
      tail_dst[d] = kn;
    }
  }
  __syncthreads();

  if (((pos + 1) % block_size) == 0) {
    const int blk = pos / block_size;
    const float inv_r = 1.0f / static_cast<float>(block_size);
    float bss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      float sum = 0.0f;
      for (int o = 0; o < block_size; ++o) {
        sum += k_tail_normed[static_cast<std::size_t>(o) * static_cast<std::size_t>(head_dim) + d];
      }
      const float v = sum * inv_r;
      sm[d] = v;
      bss += v * v;
    }
    const float b_total_ss = qsa_block_sum_128(bss);
    const float binv = rsqrtf(b_total_ss / static_cast<float>(head_dim) + rms_eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      const float sc = zero_centered ? (1.0f + k_block_norm[d]) : k_block_norm[d];
      sm[d] = (sm[d] * binv) * sc;
    }
    __syncthreads();
    const int half = rope_dim >> 1;
    const std::int64_t blk_pos = static_cast<std::int64_t>(blk) * static_cast<std::int64_t>(block_size);
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
      float c = 1.0f, s = 0.0f;
      qsa_dev_rope_cos_sin_fp64(blk_pos, j, rope_dim, rope_theta, c, s);
      const float x0 = sm[j];
      const float x1 = sm[j + half];
      sm[j] = x0 * c - x1 * s;
      sm[j + half] = x1 * c + x0 * s;
    }
    __syncthreads();
    float* blk_dst = k_blocks_rot + static_cast<std::size_t>(blk) * static_cast<std::size_t>(head_dim);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      blk_dst[d] = sm[d];
    }
  }
}

// Fast warp-vectorized QSA block scorer specialized for head_dim == 128 (32 lanes * float4 = 128 floats).
// Grid: (elig_count + 3) / 4, block: 128 (4 warps, 1 warp per block).
__global__ void qsa_score_blocks_hd128_kernel(const float* __restrict__ q_rot, const float* __restrict__ k_blocks_rot,
                                              int num_heads, int elig_begin, int elig_end, float logit_scale,
                                              float* __restrict__ block_scores) {
  extern __shared__ float s_q[];  // [num_heads * 128]
  const int q_elems = num_heads * 128;
  for (int i = threadIdx.x; i < q_elems; i += blockDim.x) {
    s_q[i] = q_rot[i];
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = elig_begin + static_cast<int>(blockIdx.x) * 4 + warp;
  if (b >= elig_end) return;

  const auto* kb4 = reinterpret_cast<const float4*>(k_blocks_rot + static_cast<std::size_t>(b) * 128u);
  const float4 kv = __ldg(kb4 + lane);

  float bsum = 0.0f;
  for (int h = 0; h < num_heads; ++h) {
    const float4 qv = reinterpret_cast<const float4*>(s_q + h * 128)[lane];
    float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
    dot = qsa_warp_sum(dot);
    if (dot > 0.0f) bsum += dot;
  }
  if (lane == 0) {
    block_scores[b] = bsum * logit_scale;
  }
}

// Generic warp-per-block QSA scorer for arbitrary head_dim.
__global__ void qsa_score_blocks_generic_kernel(const float* __restrict__ q_rot,
                                                const float* __restrict__ k_blocks_rot, int num_heads, int head_dim,
                                                int elig_begin, int elig_end, float logit_scale,
                                                float* __restrict__ block_scores) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = elig_begin + static_cast<int>(blockIdx.x) * 4 + warp;
  if (b >= elig_end) return;

  const float* kb = k_blocks_rot + static_cast<std::size_t>(b) * static_cast<std::size_t>(head_dim);
  float bsum = 0.0f;
  for (int h = 0; h < num_heads; ++h) {
    const float* qh = q_rot + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
      dot = fmaf(qh[d], kb[d], dot);
    }
    dot = qsa_warp_sum(dot);
    if (dot > 0.0f) bsum += dot;
  }
  if (lane == 0) {
    block_scores[b] = bsum * logit_scale;
  }
}

// Single-CTA exact GPU page selector (sink + top-K interior foveal + recent local), matching select_qsa_pages_cpu
// bit-for-bit including deterministic ascending block-index tie-breaking.
// Grid: 1, block: 256.
__global__ void qsa_select_pages_gpu_kernel(const float* __restrict__ block_scores, int n_complete_blocks,
                                            int block_size, int kv_len, int top_k_tokens, int sink_tokens,
                                            int local_tokens, std::int32_t* __restrict__ selected_blocks_out,
                                            std::int32_t* __restrict__ selected_count_out) {
  const int tid = threadIdx.x;
  const int total_blocks = (kv_len + block_size - 1) / block_size;
  const int max_complete = kv_len / block_size;
  const int eff_complete = max(0, min(n_complete_blocks, max_complete));

  if (top_k_tokens <= 0) {
    for (int b = tid; b < total_blocks; b += blockDim.x) {
      selected_blocks_out[b] = b;
    }
    if (tid == 0) *selected_count_out = total_blocks;
    return;
  }

  int sink_blocks = 0;
  int local_start_block = total_blocks;
  int local_blocks = 0;
  int elig_begin = 0;
  int elig_end = 0;
  int elig_count = 0;
  int kb_fovea = 0;

  if (local_tokens == 0) {
    // Native Qwen4 select_compression_indices(..., include_tail=True) policy:
    // pure causal top-(top_k_tokens / block_size) complete blocks (+ optional sink_tokens),
    // plus ONLY the trailing incomplete block (kv_len % block_size tokens) outside budget.
    const int budget_blocks = max(1, top_k_tokens / block_size);
    if (eff_complete <= budget_blocks) {
      for (int b = tid; b < total_blocks; b += blockDim.x) {
        selected_blocks_out[b] = b;
      }
      if (tid == 0) *selected_count_out = total_blocks;
      return;
    }
    const int req_sink = (sink_tokens > 0) ? ((sink_tokens + block_size - 1) / block_size) : 0;
    sink_blocks = min(req_sink, max(0, budget_blocks));
    local_start_block = eff_complete;
    local_blocks = total_blocks - eff_complete;
    elig_begin = sink_blocks;
    elig_end = eff_complete;
    elig_count = max(0, elig_end - elig_begin);
    kb_fovea = min(elig_count, max(0, budget_blocks - sink_blocks));
  } else {
    const int budget_blocks = max(1, (top_k_tokens + block_size - 1) / block_size);
    if (kv_len <= top_k_tokens || budget_blocks >= total_blocks) {
      for (int b = tid; b < total_blocks; b += blockDim.x) {
        selected_blocks_out[b] = b;
      }
      if (tid == 0) *selected_count_out = total_blocks;
      return;
    }

    const int req_sink = (sink_tokens > 0) ? ((sink_tokens + block_size - 1) / block_size) : 0;
    sink_blocks = min(req_sink, max(0, budget_blocks - 1));

    const int local_first_tok = max(0, kv_len - local_tokens);
    local_start_block = max(sink_blocks, local_first_tok / block_size);
    local_blocks = total_blocks - local_start_block;
    if (sink_blocks + local_blocks > budget_blocks) {
      const int allowed_local = max(1, budget_blocks - sink_blocks);
      local_start_block = max(sink_blocks, total_blocks - allowed_local);
      local_blocks = total_blocks - local_start_block;
    }

    elig_begin = sink_blocks;
    elig_end = min(eff_complete, local_start_block);
    elig_count = max(0, elig_end - elig_begin);
    kb_fovea = min(elig_count, max(0, budget_blocks - sink_blocks - local_blocks));
  }

  // 1. Emit sink blocks [0, sink_blocks).
  for (int b = tid; b < sink_blocks; b += blockDim.x) {
    selected_blocks_out[b] = b;
  }
  int out_pos = sink_blocks;

  // 2. Select exact top kb_fovea from [elig_begin, elig_end) via 32-step ordered-float radix binary search.
  if (kb_fovea > 0) {
    if (kb_fovea >= elig_count) {
      for (int i = tid; i < elig_count; i += blockDim.x) {
        selected_blocks_out[out_pos + i] = elig_begin + i;
      }
      out_pos += elig_count;
    } else {
      std::uint32_t thresh = 0u;
      for (int bit = 31; bit >= 0; --bit) {
        const std::uint32_t cand = thresh | (1u << bit);
        int local_ge = 0;
        for (int i = tid; i < elig_count; i += blockDim.x) {
          if (qsa_float_to_ordered_u32(block_scores[elig_begin + i]) >= cand) ++local_ge;
        }
        if (qsa_block_sum_i32_256(local_ge) >= kb_fovea) {
          thresh = cand;
        }
      }

      int local_gt = 0;
      for (int i = tid; i < elig_count; i += blockDim.x) {
        if (qsa_float_to_ordered_u32(block_scores[elig_begin + i]) > thresh) ++local_gt;
      }
      const int strict_cnt = qsa_block_sum_i32_256(local_gt);
      const int eq_need = kb_fovea - strict_cnt;

      int eq_seen = 0;
      for (int base = 0; base < elig_count; base += 256) {
        const int i = base + tid;
        const bool valid = (i < elig_count);
        const std::uint32_t key = valid ? qsa_float_to_ordered_u32(block_scores[elig_begin + i]) : 0u;
        const int is_gt = (valid && key > thresh) ? 1 : 0;
        const int is_eq = (valid && key == thresh) ? 1 : 0;

        int chunk_eq_total = 0;
        const int eq_inc = qsa_block_inclusive_scan_256(is_eq, &chunk_eq_total);

        int emit = 0;
        if (is_gt) {
          emit = 1;
        } else if (is_eq && (eq_seen + eq_inc) <= eq_need) {
          emit = 1;
        }

        int chunk_emit_total = 0;
        const int emit_inc = qsa_block_inclusive_scan_256(emit, &chunk_emit_total);
        if (emit) {
          selected_blocks_out[out_pos + emit_inc - 1] = elig_begin + i;
        }
        eq_seen += chunk_eq_total;
        out_pos += chunk_emit_total;
      }
    }
  }

  // 3. Emit recent local window blocks [local_start_block, total_blocks).
  for (int i = tid; i < local_blocks; i += blockDim.x) {
    selected_blocks_out[out_pos + i] = local_start_block + i;
  }
  out_pos += local_blocks;
  if (tid == 0) *selected_count_out = out_pos;
}

// Multi-CTA 3-pass (11+11+10-bit) radix histogram top-K page selector for large contexts (elig_count > 1024).
// Uses 64 CTAs x 256 threads for parallel histogramming and parallel ascending emit (zero host syncs,
// bit-for-bit identical to select_qsa_pages_cpu including deterministic ascending tie-breaking).
constexpr int kQsaRadixCtas = 64;
constexpr int kQsaRadixHistOff = 0;      // [2048]
constexpr int kQsaRadixStateOff = 2048;  // [8]: 0=prefix, 1=rem_k, 2=thresh, 3=eq_need
constexpr int kQsaRadixCtaGtOff = 2064;  // [64]
constexpr int kQsaRadixCtaEqOff = 2128;  // [64]
constexpr int kQsaRadixCtaEqTakeOff = 2192;  // [64]
constexpr int kQsaRadixCtaOutOff = 2256;     // [64]
constexpr std::size_t kQsaRadixScratchU32 = 2320u;

__global__ void qsa_radix_hist_kernel(const float* __restrict__ block_scores, int elig_begin, int elig_count,
                                      int shift, std::uint32_t bin_mask, int n_bins, std::uint32_t match_mask,
                                      bool use_prefix, std::uint32_t* __restrict__ scratch) {
  __shared__ std::uint32_t s_hist[2048];
  const int tid = static_cast<int>(threadIdx.x);
  for (int b = tid; b < n_bins; b += blockDim.x) s_hist[b] = 0u;
  __syncthreads();

  const std::uint32_t prefix = use_prefix ? scratch[kQsaRadixStateOff + 0] : 0u;
  const int chunk = (elig_count + kQsaRadixCtas - 1) / kQsaRadixCtas;
  const int c0 = min(elig_count, static_cast<int>(blockIdx.x) * chunk);
  const int c1 = min(elig_count, c0 + chunk);

  for (int i = c0 + tid; i < c1; i += blockDim.x) {
    const std::uint32_t key = qsa_float_to_ordered_u32(block_scores[elig_begin + i]);
    if (!use_prefix || (key & match_mask) == prefix) {
      const std::uint32_t bin = (key >> shift) & bin_mask;
      atomicAdd(&s_hist[bin], 1u);
    }
  }
  __syncthreads();

  std::uint32_t* g_hist = scratch + kQsaRadixHistOff;
  for (int b = tid; b < n_bins; b += blockDim.x) {
    const std::uint32_t v = s_hist[b];
    if (v != 0u) atomicAdd(&g_hist[b], v);
  }
}

__global__ void qsa_radix_pick_bin_kernel(int shift, int n_bins, int kb_fovea, bool is_first, bool is_last,
                                          std::uint32_t* __restrict__ scratch) {
  const int tid = static_cast<int>(threadIdx.x);
  std::uint32_t* g_hist = scratch + kQsaRadixHistOff;
  const int rem = is_first ? kb_fovea : static_cast<int>(scratch[kQsaRadixStateOff + 1]);
  const std::uint32_t pref = is_first ? 0u : scratch[kQsaRadixStateOff + 0];

  const int bins_per_t = n_bins >> 8;  // 8 for 2048 bins, 4 for 1024 bins
  const int rev_group = 255 - tid;
  const int b_lo = rev_group * bins_per_t;
  const int b_hi = b_lo + bins_per_t;

  int local_sum = 0;
  for (int b = b_lo; b < b_hi; ++b) {
    local_sum += static_cast<int>(g_hist[b]);
  }
  int total_hist = 0;
  const int inc = qsa_block_inclusive_scan_256(local_sum, &total_hist);
  const int exc = inc - local_sum;

  if (exc < rem && inc >= rem) {
    int running = exc;
    int hit_bin = b_lo;
    for (int b = b_hi - 1; b >= b_lo; --b) {
      const int cnt = static_cast<int>(g_hist[b]);
      if (running + cnt >= rem) {
        hit_bin = b;
        break;
      }
      running += cnt;
    }
    const std::uint32_t new_pref = pref | (static_cast<std::uint32_t>(hit_bin) << shift);
    const int new_rem = rem - running;
    scratch[kQsaRadixStateOff + 0] = new_pref;
    scratch[kQsaRadixStateOff + 1] = static_cast<std::uint32_t>(new_rem);
    if (is_last) {
      scratch[kQsaRadixStateOff + 2] = new_pref;
      scratch[kQsaRadixStateOff + 3] = static_cast<std::uint32_t>(new_rem);
    }
  }
  __syncthreads();
  for (int b = tid; b < n_bins; b += blockDim.x) g_hist[b] = 0u;
}

__global__ void qsa_radix_count_cta_kernel(const float* __restrict__ block_scores, int elig_begin, int elig_count,
                                           std::uint32_t* __restrict__ scratch) {
  const int tid = static_cast<int>(threadIdx.x);
  const int cta = static_cast<int>(blockIdx.x);
  const std::uint32_t thresh = scratch[kQsaRadixStateOff + 2];

  const int chunk = (elig_count + kQsaRadixCtas - 1) / kQsaRadixCtas;
  const int c0 = min(elig_count, cta * chunk);
  const int c1 = min(elig_count, c0 + chunk);

  int l_gt = 0;
  int l_eq = 0;
  for (int i = c0 + tid; i < c1; i += blockDim.x) {
    const std::uint32_t key = qsa_float_to_ordered_u32(block_scores[elig_begin + i]);
    if (key > thresh) {
      ++l_gt;
    } else if (key == thresh) {
      ++l_eq;
    }
  }
  const int s_gt = qsa_block_sum_i32_256(l_gt);
  const int s_eq = qsa_block_sum_i32_256(l_eq);
  if (tid == 0) {
    scratch[kQsaRadixCtaGtOff + cta] = static_cast<std::uint32_t>(s_gt);
    scratch[kQsaRadixCtaEqOff + cta] = static_cast<std::uint32_t>(s_eq);
  }
}

__global__ void qsa_radix_plan_emit_kernel(int sink_blocks, int kb_fovea, int local_start_block, int total_blocks,
                                           std::uint32_t* __restrict__ scratch,
                                           std::int32_t* __restrict__ selected_blocks_out,
                                           std::int32_t* __restrict__ selected_count_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int eq_need = static_cast<int>(scratch[kQsaRadixStateOff + 3]);

  const int my_gt = (tid < kQsaRadixCtas) ? static_cast<int>(scratch[kQsaRadixCtaGtOff + tid]) : 0;
  const int my_eq = (tid < kQsaRadixCtas) ? static_cast<int>(scratch[kQsaRadixCtaEqOff + tid]) : 0;

  int total_eq = 0;
  const int eq_inc = qsa_block_inclusive_scan_256(my_eq, &total_eq);
  const int eq_exc = eq_inc - my_eq;
  const int eq_take = (tid < kQsaRadixCtas) ? max(0, min(my_eq, eq_need - eq_exc)) : 0;

  const int my_emit = (tid < kQsaRadixCtas) ? (my_gt + eq_take) : 0;
  int total_emit = 0;
  const int emit_inc = qsa_block_inclusive_scan_256(my_emit, &total_emit);
  const int emit_exc = emit_inc - my_emit;
  if (tid < kQsaRadixCtas) {
    scratch[kQsaRadixCtaEqTakeOff + tid] = static_cast<std::uint32_t>(eq_take);
    scratch[kQsaRadixCtaOutOff + tid] = static_cast<std::uint32_t>(sink_blocks + emit_exc);
  }

  for (int b = tid; b < sink_blocks; b += blockDim.x) {
    selected_blocks_out[b] = b;
  }
  const int local_blocks = total_blocks - local_start_block;
  const int local_out_base = sink_blocks + kb_fovea;
  for (int i = tid; i < local_blocks; i += blockDim.x) {
    selected_blocks_out[local_out_base + i] = local_start_block + i;
  }
  if (tid == 0) {
    *selected_count_out = local_out_base + local_blocks;
  }
}

__global__ void qsa_radix_emit_cta_kernel(const float* __restrict__ block_scores, int elig_begin, int elig_count,
                                          const std::uint32_t* __restrict__ scratch,
                                          std::int32_t* __restrict__ selected_blocks_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int cta = static_cast<int>(blockIdx.x);
  const std::uint32_t thresh = scratch[kQsaRadixStateOff + 2];
  const int eq_take = static_cast<int>(scratch[kQsaRadixCtaEqTakeOff + cta]);
  int out_pos = static_cast<int>(scratch[kQsaRadixCtaOutOff + cta]);

  const int chunk = (elig_count + kQsaRadixCtas - 1) / kQsaRadixCtas;
  const int c0 = min(elig_count, cta * chunk);
  const int c1 = min(elig_count, c0 + chunk);
  const int len = c1 - c0;

  int eq_seen = 0;
  for (int base = 0; base < len; base += 256) {
    const int i = base + tid;
    const bool valid = (i < len);
    const std::uint32_t key = valid ? qsa_float_to_ordered_u32(block_scores[elig_begin + c0 + i]) : 0u;
    const int is_gt = (valid && key > thresh) ? 1 : 0;
    const int is_eq = (valid && key == thresh) ? 1 : 0;

    int chunk_eq_total = 0;
    const int eq_inc = qsa_block_inclusive_scan_256(is_eq, &chunk_eq_total);
    const int emit = (is_gt || (is_eq && (eq_seen + eq_inc) <= eq_take)) ? 1 : 0;

    int chunk_emit_total = 0;
    const int emit_inc = qsa_block_inclusive_scan_256(emit, &chunk_emit_total);
    if (emit) {
      selected_blocks_out[out_pos + emit_inc - 1] = elig_begin + c0 + i;
    }
    eq_seen += chunk_eq_total;
    out_pos += chunk_emit_total;
  }
}

// Fast vectorized split-K sparse-page decode attention kernel for head_dim == 256.
// Skips ALL unselected KV pages (zero HBM reads outside selected_blocks[0..n_sel-1]).
template <int G_PER_WARP, int WARPS_PER_KV>
__global__ void qsa_indexed_decode_hd256_kernel(const float* __restrict__ q_row, const float* __restrict__ gate_row,
                                                const std::uint16_t* __restrict__ k_cache,
                                                const std::uint16_t* __restrict__ v_cache,
                                                const std::int32_t* __restrict__ selected_blocks,
                                                const std::int32_t* __restrict__ selected_count_dev, int block_size,
                                                int kv_len, int num_splits, int num_kv_heads,
                                                float* __restrict__ split_scratch, float* __restrict__ out_row) {
  constexpr int kHd = 256;
  constexpr int kPartStride = kHd + 4;  // 16-byte aligned for float4/f32x8 stores
  constexpr int kGroup = G_PER_WARP * WARPS_PER_KV;

  const int split = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (split >= num_splits || kvh >= num_kv_heads || warp >= WARPS_PER_KV) return;

  const int n_sel = *selected_count_dev;
  const int blocks_per_split = (n_sel + num_splits - 1) / num_splits;
  const int idx0 = split * blocks_per_split;
  const int idx1 = min(idx0 + blocks_per_split, n_sel);

  const int h_base = kvh * kGroup + warp * G_PER_WARP;
  const int d0 = lane * 8;
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * kHd;
  const std::size_t kvh_off = static_cast<std::size_t>(kvh) * kHd + d0;
  const float scale = rsqrtf(static_cast<float>(kHd));

  float q_reg[G_PER_WARP][8];
  float o_blk[G_PER_WARP][8];
  float m_blk[G_PER_WARP];
  float l_blk[G_PER_WARP];
#pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    qsa_load_f32x8(q_row + static_cast<std::size_t>(h_base + g) * kHd + d0, q_reg[g]);
#pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[g][j] *= scale;
    m_blk[g] = -INFINITY;
    l_blk[g] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) o_blk[g][j] = 0.0f;
  }

  bool first_tok = true;
  for (int idx = idx0; idx < idx1; ++idx) {
    const int blk = selected_blocks[idx];
    const int t0 = blk * block_size;
    const int t1 = min(t0 + block_size, kv_len);
    for (int t = t0; t < t1; ++t) {
      const std::size_t off = static_cast<std::size_t>(t) * kv_stride + kvh_off;
      const uint4 k_u4 = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
      const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
      float kf[8], vf[8];
      qsa_unpack_bf16x8_u4(k_u4, kf);
      qsa_unpack_bf16x8_u4(v_u4, vf);

#pragma unroll
      for (int g = 0; g < G_PER_WARP; ++g) {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(q_reg[g][j], kf[j], dot);
        const float score = qsa_warp_sum(dot);
        const float m_new = first_tok ? score : ((isnan(m_blk[g]) || isnan(score)) ? NAN : fmaxf(m_blk[g], score));
        const float alpha = first_tok ? 0.0f : ((m_blk[g] == m_new) ? 1.0f : expf(m_blk[g] - m_new));
        const float p = (score == m_new) ? 1.0f : expf(score - m_new);
        l_blk[g] = fmaf(l_blk[g], alpha, p);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          o_blk[g][j] = fmaf(p, vf[j], o_blk[g][j] * alpha);
        }
        m_blk[g] = m_new;
      }
      first_tok = false;
    }
  }

  if (num_splits == 1) {
#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const std::size_t h_off = static_cast<std::size_t>(h_base + g) * kHd + d0;
      float out_v[8];
      const float inv_l = isnan(l_blk[g]) ? NAN : ((l_blk[g] > 0.0f) ? (1.0f / l_blk[g]) : 0.0f);
      if (gate_row != nullptr) {
        float gate_v[8];
        qsa_load_f32x8(gate_row + h_off, gate_v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float gv = 1.0f / (1.0f + expf(-gate_v[j]));
          out_v[j] = (o_blk[g][j] * inv_l) * gv;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) out_v[j] = o_blk[g][j] * inv_l;
      }
      qsa_store_f32x8(out_row + h_off, out_v);
    }
  } else {
#pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      float* dst = split_scratch +
                   (static_cast<std::size_t>(h_base + g) * static_cast<std::size_t>(num_splits) +
                    static_cast<std::size_t>(split)) *
                       kPartStride;
      qsa_store_f32x8(dst + d0, o_blk[g]);
      if (lane == 0) {
        dst[kHd] = m_blk[g];
        dst[kHd + 1] = l_blk[g];
      }
    }
  }
}

// Generic split-K sparse-page decode attention kernel for arbitrary head_dim (e.g. 64, 128, 192, 256).
// Grid: dim3(num_splits, num_heads), block: 128 (or head_dim rounded up to warp).
__global__ void qsa_indexed_decode_generic_kernel(const float* __restrict__ q_row, const float* __restrict__ gate_row,
                                                  const std::uint16_t* __restrict__ k_cache,
                                                  const std::uint16_t* __restrict__ v_cache,
                                                  const std::int32_t* __restrict__ selected_blocks,
                                                  const std::int32_t* __restrict__ selected_count_dev, int block_size,
                                                  int kv_len, int num_splits, int num_heads, int num_kv_heads,
                                                  int head_dim, float* __restrict__ split_scratch,
                                                  float* __restrict__ out_row) {
  const int split = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  if (split >= num_splits || h >= num_heads) return;

  const int group = num_heads / num_kv_heads;
  const int kvh = h / group;
  const int n_sel = *selected_count_dev;
  const int blocks_per_split = (n_sel + num_splits - 1) / num_splits;
  const int idx0 = split * blocks_per_split;
  const int idx1 = min(idx0 + blocks_per_split, n_sel);

  const float* qh = q_row + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(head_dim);
  const std::size_t kvh_off = static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int part_stride = (head_dim + 5) & ~3;

  extern __shared__ float sm[];  // [head_dim] accumulator o_acc
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) sm[d] = 0.0f;
  __syncthreads();

  float m_acc = -INFINITY;
  float l_acc = 0.0f;
  bool first_tok = true;

  for (int idx = idx0; idx < idx1; ++idx) {
    const int blk = selected_blocks[idx];
    const int t0 = blk * block_size;
    const int t1 = min(t0 + block_size, kv_len);
    for (int t = t0; t < t1; ++t) {
      const std::size_t row_off = static_cast<std::size_t>(t) * kv_stride + kvh_off;
      float dot_local = 0.0f;
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dot_local = fmaf(qh[d] * scale, qsa_bf16_bits_to_f32(k_cache[row_off + d]), dot_local);
      }
      const float score = qsa_block_sum_128(dot_local);
      const float m_new = first_tok ? score : ((isnan(m_acc) || isnan(score)) ? NAN : fmaxf(m_acc, score));
      const float alpha = first_tok ? 0.0f : ((m_acc == m_new) ? 1.0f : expf(m_acc - m_new));
      const float p = (score == m_new) ? 1.0f : expf(score - m_new);
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float vv = qsa_bf16_bits_to_f32(v_cache[row_off + d]);
        sm[d] = fmaf(p, vv, sm[d] * alpha);
      }
      l_acc = fmaf(l_acc, alpha, p);
      m_acc = m_new;
      first_tok = false;
      __syncthreads();
    }
  }

  if (num_splits == 1) {
    const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
    const float inv_l = isnan(l_acc) ? NAN : ((l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      float v = sm[d] * inv_l;
      if (gate_row != nullptr) {
        const float gv = 1.0f / (1.0f + expf(-gate_row[h_off + d]));
        v *= gv;
      }
      out_row[h_off + d] = v;
    }
  } else {
    float* dst = split_scratch +
                 (static_cast<std::size_t>(h) * static_cast<std::size_t>(num_splits) +
                  static_cast<std::size_t>(split)) *
                     static_cast<std::size_t>(part_stride);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst[d] = sm[d];
    if (threadIdx.x == 0) {
      dst[head_dim] = m_acc;
      dst[head_dim + 1] = l_acc;
    }
  }
}

__global__ void qsa_indexed_decode_combine_kernel(const float* __restrict__ split_scratch,
                                                  const float* __restrict__ gate_row, int num_heads, int head_dim,
                                                  int num_splits, float* __restrict__ out_row) {
  const int h = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  if (h >= num_heads || d >= head_dim) return;

  const int part_stride = (head_dim + 5) & ~3;
  const float* base = split_scratch + static_cast<std::size_t>(h) * static_cast<std::size_t>(num_splits) *
                                          static_cast<std::size_t>(part_stride);
  float m_acc = -INFINITY;
  float l_acc = 0.0f;
  float o_acc = 0.0f;
  bool has_nan = false;

  for (int s = 0; s < num_splits; ++s) {
    const float* p = base + static_cast<std::size_t>(s) * static_cast<std::size_t>(part_stride);
    const float l_s = p[head_dim + 1];
    const float m_s = p[head_dim];
    if (isnan(l_s) || (l_s != 0.0f && isnan(m_s))) {
      has_nan = true;
      continue;
    }
    if (l_s <= 0.0f) continue;
    const float o_s = p[d];
    if (l_acc <= 0.0f) {
      m_acc = m_s;
      l_acc = l_s;
      o_acc = o_s;
    } else {
      const float m_new = fmaxf(m_acc, m_s);
      const float alpha = (m_acc == m_new) ? 1.0f : expf(m_acc - m_new);
      const float beta = (m_s == m_new) ? 1.0f : expf(m_s - m_new);
      l_acc = fmaf(l_s, beta, l_acc * alpha);
      o_acc = fmaf(o_s, beta, o_acc * alpha);
      m_acc = m_new;
    }
  }

  const std::size_t off = static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim) + d;
  float out_v = (has_nan || isnan(l_acc)) ? NAN : ((l_acc > 0.0f) ? (o_acc / l_acc) : 0.0f);
  if (gate_row != nullptr) {
    const float gv = 1.0f / (1.0f + expf(-gate_row[off]));
    out_v *= gv;
  }
  out_row[off] = out_v;
}

// M=1 Q/gate split + zero-centered RMSNorm + partial NeoX RoPE (grid: num_heads, block: 128).
__global__ void qsa_prep_q_m1_kernel(const float* __restrict__ q_with_gate, const std::uint16_t* __restrict__ q_norm_w,
                                     float rms_eps, float rope_theta, int pos, int num_heads, int head_dim,
                                     int rotary_dim, bool has_output_gate, float* __restrict__ q_out,
                                     float* __restrict__ gate_out) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= num_heads) return;

  extern __shared__ float sm[];  // [head_dim]
  const int q_stride = has_output_gate ? (head_dim * 2) : head_dim;
  const float* src_q = q_with_gate + static_cast<std::size_t>(h) * static_cast<std::size_t>(q_stride);

  float ss = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float v = src_q[d];
    sm[d] = v;
    ss += v * v;
    if (has_output_gate && gate_out != nullptr) {
      gate_out[static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim) + d] = src_q[head_dim + d];
    }
  }
  const float total_ss = qsa_block_sum_128(ss);
  const float inv = rsqrtf(total_ss / static_cast<float>(head_dim) + rms_eps);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float w = (q_norm_w != nullptr) ? (1.0f + qsa_bf16_bits_to_f32(q_norm_w[d])) : 1.0f;
    sm[d] = (sm[d] * inv) * w;
  }
  __syncthreads();

  const int half = rotary_dim >> 1;
  for (int j = threadIdx.x; j < half; j += blockDim.x) {
    float c = 1.0f, s = 0.0f;
    qsa_dev_rope_cos_sin_fp64(static_cast<std::int64_t>(pos), j, rotary_dim, rope_theta, c, s);
    const float x0 = sm[j];
    const float x1 = sm[j + half];
    sm[j] = x0 * c - x1 * s;
    sm[j + half] = x1 * c + x0 * s;
  }
  __syncthreads();

  float* dst_q = q_out + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst_q[d] = sm[d];
}

// M=1 K zero-centered RMSNorm + partial NeoX RoPE + BF16 K/V cache write (grid: num_kv_heads, block: 128).
__global__ void qsa_prep_kv_m1_kernel(const float* __restrict__ k_raw, const float* __restrict__ v_in,
                                      const std::uint16_t* __restrict__ k_norm_w, float rms_eps, float rope_theta,
                                      int pos, int num_kv_heads, int head_dim, int rotary_dim,
                                      std::uint16_t* __restrict__ k_cache, std::uint16_t* __restrict__ v_cache) {
  const int kvh = static_cast<int>(blockIdx.x);
  if (kvh >= num_kv_heads) return;

  extern __shared__ float sm[];  // [head_dim]
  const float* src_k = k_raw + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
  const float* src_v = v_in + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
  const std::size_t cache_off =
      (static_cast<std::size_t>(pos) * static_cast<std::size_t>(num_kv_heads) + static_cast<std::size_t>(kvh)) *
      static_cast<std::size_t>(head_dim);

  float ss = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float kv = src_k[d];
    sm[d] = kv;
    ss += kv * kv;
    v_cache[cache_off + d] = qsa_f32_to_bf16_bits(src_v[d]);
  }
  const float total_ss = qsa_block_sum_128(ss);
  const float inv = rsqrtf(total_ss / static_cast<float>(head_dim) + rms_eps);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float w = (k_norm_w != nullptr) ? (1.0f + qsa_bf16_bits_to_f32(k_norm_w[d])) : 1.0f;
    sm[d] = (sm[d] * inv) * w;
  }
  __syncthreads();

  const int half = rotary_dim >> 1;
  for (int j = threadIdx.x; j < half; j += blockDim.x) {
    float c = 1.0f, s = 0.0f;
    qsa_dev_rope_cos_sin_fp64(static_cast<std::int64_t>(pos), j, rotary_dim, rope_theta, c, s);
    const float x0 = sm[j];
    const float x1 = sm[j + half];
    sm[j] = x0 * c - x1 * s;
    sm[j + half] = x1 * c + x0 * s;
  }
  __syncthreads();

  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    k_cache[cache_off + d] = qsa_f32_to_bf16_bits(sm[d]);
  }
}

}  // namespace

QsaSidecarGpu::~QsaSidecarGpu() {
  if (arena_dev_ != nullptr) {
    (void)cudaFree(arena_dev_);
    arena_dev_ = nullptr;
  }
}

std::unique_ptr<QsaSidecarGpu> QsaSidecarGpu::create(std::shared_ptr<const QsaSidecar> sidecar, cudaStream_t stream) {
  if (!sidecar || sidecar->layers().empty()) {
    throw std::invalid_argument("QsaSidecarGpu::create requires a non-empty QsaSidecar");
  }

  auto align16 = [](std::size_t n) -> std::size_t { return (n + 3u) & ~std::size_t(3u); };  // 16-byte align in floats
  std::size_t total_floats = 0;
  for (const auto& lw : sidecar->layers()) {
    total_floats += align16(lw.q_proj.size());
    total_floats += align16(lw.k_proj.size());
    total_floats += align16(lw.q_norm.size());
    total_floats += align16(lw.k_norm.size());
    total_floats += align16(lw.k_block_norm.size());
  }

  auto gpu = std::unique_ptr<QsaSidecarGpu>(new QsaSidecarGpu());
  gpu->sidecar_ = std::move(sidecar);
  gpu->device_bytes_ = static_cast<std::uint64_t>(total_floats) * sizeof(float);
  QSA_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&gpu->arena_dev_), gpu->device_bytes_));
  QSA_CUDA_CHECK(cudaMemsetAsync(gpu->arena_dev_, 0, gpu->device_bytes_, stream));

  std::vector<float> staging(total_floats, 0.0f);
  std::size_t off = 0;
  gpu->layers_.reserve(gpu->sidecar_->layers().size());
  for (const auto& lw : gpu->sidecar_->layers()) {
    LayerDevicePtrs dp;
    dp.layer_index = lw.layer_index;
    dp.hidden_size = lw.hidden_size;
    dp.num_heads = lw.num_heads;
    dp.head_dim = lw.head_dim;
    dp.rope_dim = lw.rope_dim;
    dp.block_size = lw.block_size;
    dp.norm_eps = lw.norm_eps;
    dp.zero_centered_norm = lw.zero_centered_norm;
    dp.skip_pre_pool_k_norm = lw.skip_pre_pool_k_norm;
    dp.logit_scale = lw.logit_scale;

    auto copy_in = [&](const std::vector<float>& vec) -> const float* {
      const float* dev_ptr = gpu->arena_dev_ + off;
      std::memcpy(staging.data() + off, vec.data(), vec.size() * sizeof(float));
      off += align16(vec.size());
      return dev_ptr;
    };
    dp.q_proj = copy_in(lw.q_proj);
    dp.k_proj = copy_in(lw.k_proj);
    dp.q_norm = copy_in(lw.q_norm);
    dp.k_norm = copy_in(lw.k_norm);
    dp.k_block_norm = copy_in(lw.k_block_norm);
    gpu->layers_.push_back(dp);
  }

  QSA_CUDA_CHECK(
      cudaMemcpyAsync(gpu->arena_dev_, staging.data(), gpu->device_bytes_, cudaMemcpyHostToDevice, stream));
  QSA_CUDA_CHECK(cudaStreamSynchronize(stream));
  return gpu;
}

const QsaSidecarGpu::LayerDevicePtrs* QsaSidecarGpu::find_layer(int layer_index) const noexcept {
  const int slot = sidecar_->slot_for_layer(layer_index);
  return slot >= 0 ? &layers_[static_cast<std::size_t>(slot)] : nullptr;
}

QsaLayerStateGpu::QsaLayerStateGpu(int max_ctx, int num_heads, int head_dim, int block_size)
    : max_ctx_(max_ctx),
      max_blocks_((max_ctx + block_size - 1) / block_size),
      num_heads_(num_heads),
      head_dim_(head_dim),
      block_size_(block_size) {
  if (max_ctx <= 0 || num_heads <= 0 || head_dim <= 0 || block_size <= 0) {
    throw std::invalid_argument("QsaLayerStateGpu requires strictly positive dimensions");
  }
  const std::size_t tail_bytes = static_cast<std::size_t>(block_size_) * head_dim_ * sizeof(float);
  const std::size_t kblk_bytes = static_cast<std::size_t>(max_blocks_) * head_dim_ * sizeof(float);
  const std::size_t q_bytes = static_cast<std::size_t>(num_heads_) * head_dim_ * sizeof(float);
  const std::size_t ktmp_bytes = static_cast<std::size_t>(head_dim_) * sizeof(float);
  const std::size_t score_bytes = static_cast<std::size_t>(max_blocks_) * sizeof(float);
  const std::size_t sel_bytes = static_cast<std::size_t>(max_blocks_ + 1) * sizeof(std::int32_t);
  const std::size_t cnt_bytes = sizeof(std::int32_t);
  const std::size_t sel_scratch_bytes = kQsaRadixScratchU32 * sizeof(std::uint32_t);

  QSA_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&k_tail_normed_), tail_bytes));
  QSA_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&k_blocks_rot_), kblk_bytes));
  QSA_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&q_idx_), q_bytes));
  QSA_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&k_tmp_), ktmp_bytes));
  QSA_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&block_scores_), score_bytes));
  QSA_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&selected_blocks_), sel_bytes));
  QSA_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&selected_count_), cnt_bytes));
  QSA_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&select_scratch_), sel_scratch_bytes));
  device_bytes_ = tail_bytes + kblk_bytes + q_bytes + ktmp_bytes + score_bytes + sel_bytes + cnt_bytes +
                  sel_scratch_bytes;
  reset(nullptr);
}

QsaLayerStateGpu::~QsaLayerStateGpu() {
  if (prefill_k_scratch_) (void)cudaFree(prefill_k_scratch_);
  if (select_scratch_) (void)cudaFree(select_scratch_);
  if (selected_count_) (void)cudaFree(selected_count_);
  if (selected_blocks_) (void)cudaFree(selected_blocks_);
  if (block_scores_) (void)cudaFree(block_scores_);
  if (k_tmp_) (void)cudaFree(k_tmp_);
  if (q_idx_) (void)cudaFree(q_idx_);
  if (k_blocks_rot_) (void)cudaFree(k_blocks_rot_);
  if (k_tail_normed_) (void)cudaFree(k_tail_normed_);
}

void QsaLayerStateGpu::reset(cudaStream_t stream) {
  valid_tokens_ = 0;
  completed_blocks_ = 0;
  QSA_CUDA_CHECK(cudaMemsetAsync(k_tail_normed_, 0, static_cast<std::size_t>(block_size_) * head_dim_ * sizeof(float),
                                 stream));
  QSA_CUDA_CHECK(cudaMemsetAsync(selected_count_, 0, sizeof(std::int32_t), stream));
  QSA_CUDA_CHECK(cudaMemsetAsync(select_scratch_, 0, kQsaRadixScratchU32 * sizeof(std::uint32_t), stream));
}

void QsaLayerStateGpu::reset_device_noexcept(cudaStream_t stream) noexcept {
  if (k_tail_normed_ && cudaMemsetAsync(k_tail_normed_, 0,
                                        static_cast<std::size_t>(block_size_) * head_dim_ * sizeof(float),
                                        stream) != cudaSuccess) {
    (void)cudaGetLastError();
  }
  if (selected_count_ && cudaMemsetAsync(selected_count_, 0, sizeof(std::int32_t), stream) != cudaSuccess) {
    (void)cudaGetLastError();
  }
  if (select_scratch_ &&
      cudaMemsetAsync(select_scratch_, 0, kQsaRadixScratchU32 * sizeof(std::uint32_t), stream) != cudaSuccess) {
    (void)cudaGetLastError();
  }
}

cudaError_t QsaLayerStateGpu::enqueue_save_tail_to_host_checked(float* dst_host, std::size_t dst_floats,
                                                                cudaStream_t stream) const noexcept {
  const std::size_t need = tail_floats();
  if (need == 0) return cudaSuccess;
  if (!dst_host || dst_floats < need) return cudaErrorInvalidValue;
  const cudaError_t err =
      cudaMemcpyAsync(dst_host, k_tail_normed_, need * sizeof(float), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) (void)cudaGetLastError();
  return err;
}

std::vector<float> QsaLayerStateGpu::save_tail_to_host(cudaStream_t stream) const {
  const int tail_len = valid_tokens_ % block_size_;
  if (tail_len <= 0) return {};
  std::vector<float> out(static_cast<std::size_t>(tail_len) * static_cast<std::size_t>(head_dim_));
  QSA_CUDA_CHECK(cudaMemcpyAsync(out.data(), k_tail_normed_, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  QSA_CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

void QsaLayerStateGpu::truncate(int new_token_count, const std::vector<float>& saved_tail_host, cudaStream_t stream) {
  if (new_token_count < 0 || new_token_count > valid_tokens_) {
    throw std::out_of_range("QsaLayerStateGpu::truncate invalid token count");
  }
  valid_tokens_ = new_token_count;
  completed_blocks_ = new_token_count / block_size_;
  const int tail_len = new_token_count % block_size_;
  if (tail_len > 0) {
    const std::size_t need = static_cast<std::size_t>(tail_len) * static_cast<std::size_t>(head_dim_);
    if (saved_tail_host.size() != need) {
      throw std::invalid_argument("QsaLayerStateGpu::truncate saved_tail_host size mismatch");
    }
    QSA_CUDA_CHECK(
        cudaMemcpyAsync(k_tail_normed_, saved_tail_host.data(), need * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
}

float* QsaLayerStateGpu::ensure_prefill_k_scratch(int m) {
  const std::size_t need = static_cast<std::size_t>(m) * static_cast<std::size_t>(head_dim_);
  if (need > prefill_k_scratch_cap_) {
    if (prefill_k_scratch_) (void)cudaFree(prefill_k_scratch_);
    QSA_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&prefill_k_scratch_), need * sizeof(float)));
    prefill_k_scratch_cap_ = need;
  }
  return prefill_k_scratch_;
}

std::size_t qsa_cuda_decode_split_scratch_floats(int num_heads, int head_dim) noexcept {
  const std::size_t part_stride = static_cast<std::size_t>((head_dim + 5) & ~3);
  return static_cast<std::size_t>(num_heads) * static_cast<std::size_t>(kQsaMaxDecodeSplits) * part_stride;
}

void qsa_cuda_ingest_prefill_chunk(const QsaSidecarGpu::LayerDevicePtrs& layer, QsaLayerStateGpu& state,
                                   const float* normed_hidden_f32, int m, int pos_offset, float rope_theta,
                                   cudaStream_t stream) {
  if (m <= 0) return;
  if (pos_offset < 0 || pos_offset + m > state.max_ctx()) {
    throw std::invalid_argument("qsa_cuda_ingest_prefill_chunk exceeds max_ctx");
  }
  const int hd = layer.head_dim;
  const int r = state.block_size();
  float* k_chunk = state.ensure_prefill_k_scratch(m);

  qsa_linear_f32_kernel<<<dim3((hd + 3) / 4, m), 128, 0, stream>>>(normed_hidden_f32, layer.k_proj, m, hd,
                                                                   layer.hidden_size, k_chunk);
  QSA_CUDA_CHECK(cudaGetLastError());

  if (!layer.skip_pre_pool_k_norm) {
    qsa_rmsnorm_f32_inplace_kernel<<<m, 128, 0, stream>>>(k_chunk, layer.k_norm, m, hd, layer.norm_eps,
                                                          layer.zero_centered_norm);
    QSA_CUDA_CHECK(cudaGetLastError());
  }

  const int first_blk = pos_offset / r;
  const int end_blk = (pos_offset + m) / r;
  if (end_blk > first_blk) {
    const std::size_t smem = static_cast<std::size_t>(hd) * sizeof(float);
    qsa_pool_blocks_prefill_kernel<<<end_blk - first_blk, 128, smem, stream>>>(
        state.k_tail_normed_dev(), k_chunk, layer.k_block_norm, pos_offset, first_blk, end_blk, r, hd, layer.rope_dim,
        layer.norm_eps, layer.zero_centered_norm, rope_theta, state.k_blocks_rot_dev());
    QSA_CUDA_CHECK(cudaGetLastError());
  }

  qsa_update_tail_prefill_kernel<<<1, 128, 0, stream>>>(k_chunk, pos_offset, m, r, hd, state.k_tail_normed_dev());
  QSA_CUDA_CHECK(cudaGetLastError());

  state.set_valid_tokens(pos_offset + m);
}

void qsa_cuda_decode_step_select(const QsaSidecarGpu::LayerDevicePtrs& layer, QsaLayerStateGpu& state,
                                 const float* normed_hidden_f32, int pos, float rope_theta, int top_k_tokens,
                                 int sink_tokens, int local_tokens, cudaStream_t stream) {
  if (pos < 0 || pos >= state.max_ctx()) {
    throw std::invalid_argument("qsa_cuda_decode_step_select pos out of range");
  }
  if (sink_tokens < 0 || local_tokens < 0) {
    throw std::invalid_argument("qsa_cuda_decode_step_select requires sink_tokens >= 0 and local_tokens >= 0");
  }
  const int nh = layer.num_heads;
  const int hd = layer.head_dim;
  const int r = state.block_size();
  const int kv_len = pos + 1;
  const int total_blocks = (kv_len + r - 1) / r;
  const int n_complete = kv_len / r;

  const int q_rows = nh * hd;
  qsa_fused_qk_proj_m1_kernel<<<(q_rows + hd + 3) / 4, 128, 0, stream>>>(
      normed_hidden_f32, layer.q_proj, layer.k_proj, q_rows, hd, layer.hidden_size, state.q_idx_dev(),
      state.k_tmp_dev());
  QSA_CUDA_CHECK(cudaGetLastError());

  const std::size_t norm_smem = static_cast<std::size_t>(hd) * sizeof(float);
  qsa_norm_rope_update_m1_kernel<<<nh + 1, 128, norm_smem, stream>>>(
      state.q_idx_dev(), layer.q_norm, state.k_tmp_dev(), layer.k_norm, layer.k_block_norm, state.k_tail_normed_dev(),
      state.k_blocks_rot_dev(), nh, hd, layer.rope_dim, r, pos, layer.norm_eps, layer.zero_centered_norm,
      layer.skip_pre_pool_k_norm, rope_theta);
  QSA_CUDA_CHECK(cudaGetLastError());

  state.set_valid_tokens(kv_len);

  // Only score eligible interior blocks when sparse selection is active.
  bool sparse_active = false;
  int sink_blocks = 0;
  int local_start_block = total_blocks;
  int local_blocks = 0;
  int elig_begin = 0;
  int elig_end = 0;
  int elig_count = 0;
  int kb_fovea = 0;
  if (top_k_tokens > 0) {
    if (local_tokens == 0) {
      const int budget_blocks = std::max(1, top_k_tokens / r);
      if (n_complete > budget_blocks) {
        sparse_active = true;
        const int req_sink = (sink_tokens > 0) ? ((sink_tokens + r - 1) / r) : 0;
        sink_blocks = std::min(req_sink, std::max(0, budget_blocks));
        local_start_block = n_complete;
        local_blocks = total_blocks - n_complete;
        elig_begin = sink_blocks;
        elig_end = n_complete;
        elig_count = std::max(0, elig_end - elig_begin);
        kb_fovea = std::min(elig_count, std::max(0, budget_blocks - sink_blocks));
      }
    } else {
      const int budget_blocks = std::max(1, (top_k_tokens + r - 1) / r);
      if (kv_len > top_k_tokens && budget_blocks < total_blocks) {
        sparse_active = true;
        const int req_sink = (sink_tokens > 0) ? ((sink_tokens + r - 1) / r) : 0;
        sink_blocks = std::min(req_sink, std::max(0, budget_blocks - 1));
        const int local_first_tok = std::max(0, kv_len - local_tokens);
        local_start_block = std::max(sink_blocks, local_first_tok / r);
        if (sink_blocks + (total_blocks - local_start_block) > budget_blocks) {
          local_start_block = std::max(sink_blocks, total_blocks - std::max(1, budget_blocks - sink_blocks));
        }
        local_blocks = total_blocks - local_start_block;
        elig_begin = sink_blocks;
        elig_end = std::min(n_complete, local_start_block);
        elig_count = std::max(0, elig_end - elig_begin);
        kb_fovea = std::min(elig_count, std::max(0, budget_blocks - sink_blocks - local_blocks));
      }
    }
  }

  bool used_fast_radix = false;
  if (sparse_active) {
    if (elig_count > 0) {
      if (hd == 128 && nh <= 8) {
        const std::size_t q_smem = static_cast<std::size_t>(nh) * 128u * sizeof(float);
        qsa_score_blocks_hd128_kernel<<<(elig_count + 3) / 4, 128, q_smem, stream>>>(
            state.q_idx_dev(), state.k_blocks_rot_dev(), nh, elig_begin, elig_end, layer.logit_scale,
            state.block_scores_dev());
      } else {
        qsa_score_blocks_generic_kernel<<<(elig_count + 3) / 4, 128, 0, stream>>>(
            state.q_idx_dev(), state.k_blocks_rot_dev(), nh, hd, elig_begin, elig_end, layer.logit_scale,
            state.block_scores_dev());
      }
      QSA_CUDA_CHECK(cudaGetLastError());
    }

    if (elig_count > 1024 && kb_fovea > 0 && kb_fovea < elig_count) {
      std::uint32_t* sc = state.select_scratch_dev();
      // Pass 1: top 11 bits [31..21]
      qsa_radix_hist_kernel<<<kQsaRadixCtas, 256, 0, stream>>>(
          state.block_scores_dev(), elig_begin, elig_count, 21, 0x7ffu, 2048, 0u, false, sc);
      qsa_radix_pick_bin_kernel<<<1, 256, 0, stream>>>(21, 2048, kb_fovea, true, false, sc);
      // Pass 2: middle 11 bits [20..10]
      qsa_radix_hist_kernel<<<kQsaRadixCtas, 256, 0, stream>>>(
          state.block_scores_dev(), elig_begin, elig_count, 10, 0x7ffu, 2048, 0xffe00000u, true, sc);
      qsa_radix_pick_bin_kernel<<<1, 256, 0, stream>>>(10, 2048, kb_fovea, false, false, sc);
      // Pass 3: low 10 bits [9..0]
      qsa_radix_hist_kernel<<<kQsaRadixCtas, 256, 0, stream>>>(
          state.block_scores_dev(), elig_begin, elig_count, 0, 0x3ffu, 1024, 0xfffffc00u, true, sc);
      qsa_radix_pick_bin_kernel<<<1, 256, 0, stream>>>(0, 1024, kb_fovea, false, true, sc);
      // Pass 4: parallel CTA count -> plan offsets + emit sink/local -> parallel ascending foveal emit
      qsa_radix_count_cta_kernel<<<kQsaRadixCtas, 256, 0, stream>>>(state.block_scores_dev(), elig_begin, elig_count,
                                                                    sc);
      qsa_radix_plan_emit_kernel<<<1, 256, 0, stream>>>(sink_blocks, kb_fovea, local_start_block, total_blocks, sc,
                                                        state.selected_blocks_dev(), state.selected_count_dev());
      qsa_radix_emit_cta_kernel<<<kQsaRadixCtas, 256, 0, stream>>>(state.block_scores_dev(), elig_begin, elig_count, sc,
                                                                   state.selected_blocks_dev());
      QSA_CUDA_CHECK(cudaGetLastError());
      used_fast_radix = true;
    }
  }

  if (!used_fast_radix) {
    qsa_select_pages_gpu_kernel<<<1, 256, 0, stream>>>(state.block_scores_dev(), n_complete, r, kv_len, top_k_tokens,
                                                       sink_tokens, local_tokens, state.selected_blocks_dev(),
                                                       state.selected_count_dev());
    QSA_CUDA_CHECK(cudaGetLastError());
  }
}

void qsa_cuda_indexed_paged_decode_attn_bf16(const float* q_row, const float* gate_row, const __nv_bfloat16* k_cache,
                                             const __nv_bfloat16* v_cache, const std::int32_t* selected_blocks_dev,
                                             const std::int32_t* selected_count_dev, int max_selected_blocks_hint,
                                             int block_size, int kv_len, int num_heads, int num_kv_heads, int head_dim,
                                             float* split_scratch, std::size_t split_scratch_floats, float* out_row,
                                             cudaStream_t stream) {
  if (kv_len <= 0 || block_size <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      (num_heads % num_kv_heads) != 0) {
    throw std::invalid_argument("qsa_cuda_indexed_paged_decode_attn_bf16 invalid dimensions");
  }

  const int total_blocks = (kv_len + block_size - 1) / block_size;
  const int eff_hint = (max_selected_blocks_hint > 0) ? std::min(max_selected_blocks_hint, total_blocks) : total_blocks;
  const std::size_t need_scratch = qsa_cuda_decode_split_scratch_floats(num_heads, head_dim);
  const bool can_split = (split_scratch != nullptr && split_scratch_floats >= need_scratch);
  const int num_splits = can_split ? std::clamp(eff_hint, 1, kQsaMaxDecodeSplits) : 1;

  const auto* k_u16 = reinterpret_cast<const std::uint16_t*>(k_cache);
  const auto* v_u16 = reinterpret_cast<const std::uint16_t*>(v_cache);
  const int group = num_heads / num_kv_heads;
  const bool fast_hd256 = (head_dim == 256) &&
                          (group == 1 || group == 2 || group == 4 || group == 6 || group == 8) &&
                          ((reinterpret_cast<std::uintptr_t>(q_row) & 15u) == 0u) &&
                          ((reinterpret_cast<std::uintptr_t>(k_u16) & 15u) == 0u) &&
                          ((reinterpret_cast<std::uintptr_t>(v_u16) & 15u) == 0u) &&
                          ((reinterpret_cast<std::uintptr_t>(out_row) & 15u) == 0u) &&
                          (gate_row == nullptr || ((reinterpret_cast<std::uintptr_t>(gate_row) & 15u) == 0u));

  if (fast_hd256) {
    if (group == 8) {
      qsa_indexed_decode_hd256_kernel<4, 2><<<dim3(num_splits, num_kv_heads), 64, 0, stream>>>(
          q_row, gate_row, k_u16, v_u16, selected_blocks_dev, selected_count_dev, block_size, kv_len, num_splits,
          num_kv_heads, split_scratch, out_row);
    } else if (group == 6) {
      qsa_indexed_decode_hd256_kernel<3, 2><<<dim3(num_splits, num_kv_heads), 64, 0, stream>>>(
          q_row, gate_row, k_u16, v_u16, selected_blocks_dev, selected_count_dev, block_size, kv_len, num_splits,
          num_kv_heads, split_scratch, out_row);
    } else if (group == 4) {
      qsa_indexed_decode_hd256_kernel<4, 1><<<dim3(num_splits, num_kv_heads), 32, 0, stream>>>(
          q_row, gate_row, k_u16, v_u16, selected_blocks_dev, selected_count_dev, block_size, kv_len, num_splits,
          num_kv_heads, split_scratch, out_row);
    } else if (group == 2) {
      qsa_indexed_decode_hd256_kernel<2, 1><<<dim3(num_splits, num_kv_heads), 32, 0, stream>>>(
          q_row, gate_row, k_u16, v_u16, selected_blocks_dev, selected_count_dev, block_size, kv_len, num_splits,
          num_kv_heads, split_scratch, out_row);
    } else {
      qsa_indexed_decode_hd256_kernel<1, 1><<<dim3(num_splits, num_kv_heads), 32, 0, stream>>>(
          q_row, gate_row, k_u16, v_u16, selected_blocks_dev, selected_count_dev, block_size, kv_len, num_splits,
          num_kv_heads, split_scratch, out_row);
    }
  } else {
    const std::size_t smem = static_cast<std::size_t>(head_dim) * sizeof(float);
    qsa_indexed_decode_generic_kernel<<<dim3(num_splits, num_heads), 128, smem, stream>>>(
        q_row, gate_row, k_u16, v_u16, selected_blocks_dev, selected_count_dev, block_size, kv_len, num_splits,
        num_heads, num_kv_heads, head_dim, split_scratch, out_row);
  }
  QSA_CUDA_CHECK(cudaGetLastError());

  if (num_splits > 1) {
    qsa_indexed_decode_combine_kernel<<<num_heads, head_dim, 0, stream>>>(split_scratch, gate_row, num_heads, head_dim,
                                                                          num_splits, out_row);
    QSA_CUDA_CHECK(cudaGetLastError());
  }
}

void qsa_cuda_full_attn_gated_sparse_decode_f32_kvbf16(
    const float* q_with_gate, float* k_raw_inout, const float* v_in, const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int pos, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int max_cache_len,
    const std::int32_t* selected_blocks_dev, const std::int32_t* selected_count_dev, int max_selected_blocks_hint,
    int block_size, float* q_scratch, float* gate_scratch, float* split_scratch, std::size_t split_scratch_floats,
    float* out_attn, bool has_output_gate, cudaStream_t stream) {
  if (pos < 0 || pos >= max_cache_len || head_dim <= 0 || head_dim > 256 || num_heads <= 0 || num_kv_heads <= 0 ||
      (num_heads % num_kv_heads) != 0) {
    throw std::invalid_argument("qsa_cuda_full_attn_gated_sparse_decode_f32_kvbf16 invalid arguments");
  }
  const std::size_t smem = static_cast<std::size_t>(head_dim) * sizeof(float);
  qsa_prep_q_m1_kernel<<<num_heads, 128, smem, stream>>>(
      q_with_gate, reinterpret_cast<const std::uint16_t*>(q_norm_w), rms_eps, rope_theta, pos, num_heads, head_dim,
      rotary_dim, has_output_gate, q_scratch, has_output_gate ? gate_scratch : nullptr);
  QSA_CUDA_CHECK(cudaGetLastError());

  qsa_prep_kv_m1_kernel<<<num_kv_heads, 128, smem, stream>>>(
      k_raw_inout, v_in, reinterpret_cast<const std::uint16_t*>(k_norm_w), rms_eps, rope_theta, pos, num_kv_heads,
      head_dim, rotary_dim, reinterpret_cast<std::uint16_t*>(k_cache), reinterpret_cast<std::uint16_t*>(v_cache));
  QSA_CUDA_CHECK(cudaGetLastError());

  qsa_cuda_indexed_paged_decode_attn_bf16(q_scratch, has_output_gate ? gate_scratch : nullptr, k_cache, v_cache,
                                          selected_blocks_dev, selected_count_dev, max_selected_blocks_hint, block_size,
                                          pos + 1, num_heads, num_kv_heads, head_dim, split_scratch,
                                          split_scratch_floats, out_attn, stream);
}

}  // namespace ingine
