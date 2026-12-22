// SPDX-License-Identifier: Apache-2.0
#include "kernels/dense/gemv_3bpw_lut.h"

#include <cmath>
#include <stdexcept>

namespace ingine::kernels::dense {

namespace {

// Zero-spill direct-shuffle 3.000 bpw LUT GEMV:
// Each lane l in [0..31] handles 2D weight pair l (bit_pos = l*6), which spans at most TWO
// uint32 words (lane_word and lane_word+1). Fetching ONLY those 2 words directly via __shfl_sync
// eliminates the dynamic-indexed uint32_t w6[6] array (zero local-memory spills / 6-way muxes)
// and cuts warp shuffles 3x (2 vs 6 per 64-weight group), while pre-converting s_cb[64] to float2
// once per block removes half2->float2 conversions from the inner K loop.
template <int M_FIXED>
__global__ void gemv_3bpw_half2_shmem_tail_safe_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ Wpack,
    const half* __restrict__ Wscale,
    const half2* __restrict__ cb_h2,
    half* __restrict__ Y,
    int M,
    int N,
    int K) {
  __shared__ float2 s_cb[64];
  if (threadIdx.x < 64) {
    s_cb[threadIdx.x] = __half22float2(cb_h2[threadIdx.x]);
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp_in_blk = threadIdx.x >> 5;
  const int n = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
  if (n >= N) return;

  const int lane_bit = lane * 6;
  const int lane_word = lane_bit >> 5;
  const int lane_off = lane_bit & 31;
  const bool lane_hi = (lane_off > 26);
  const int lane_word_hi = lane_hi ? (lane_word + 1) : lane_word;
  const int lane_shift_hi = 32 - lane_off;

  const int n_groups = K >> 6;
  const uint32_t* row_w = Wpack + static_cast<size_t>(n) * static_cast<size_t>(n_groups * 6);
  const half* row_s = Wscale + static_cast<size_t>(n) * static_cast<size_t>(n_groups);

  float acc[M_FIXED];
#pragma unroll
  for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

  const int bulk_groups = n_groups & ~3;
  // Fast branchless bulk loop: 4 groups (256 weights) per burst load
  for (int g0 = 0; g0 < bulk_groups; g0 += 4) {
    const uint32_t burst = (lane < 24) ? __ldg(row_w + static_cast<size_t>(g0) * 6 + lane) : 0u;
    const float sc4 = (lane < 4) ? __half2float(__ldg(row_s + g0 + lane)) : 0.0f;

#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int u6 = u * 6;
      const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word);
      const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word_hi);
      uint32_t idx = (w_lo >> lane_off);
      if (lane_hi) idx |= (w_hi << lane_shift_hi);
      idx &= 63u;

      const float sc = __shfl_sync(0xFFFFFFFFu, sc4, u);
      const float2 wf = s_cb[idx];
      const float wx = wf.x * sc;
      const float wy = wf.y * sc;
      const int k0 = ((g0 + u) << 6) + (lane << 1);

#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        if (m < M) {
          const float2 xf = __half22float2(__ldg(reinterpret_cast<const half2*>(X + static_cast<size_t>(m) * K + k0)));
          acc[m] = fmaf(xf.x, wx, acc[m]);
          acc[m] = fmaf(xf.y, wy, acc[m]);
        }
      }
    }
  }

  // Tail-safe cleanup for remaining 1..3 groups when K % 256 != 0
  if (bulk_groups < n_groups) {
    const int valid_g = n_groups - bulk_groups;
    const int valid_words = valid_g * 6;
    const uint32_t burst = (lane < valid_words) ? __ldg(row_w + static_cast<size_t>(bulk_groups) * 6 + lane) : 0u;
    const float sc4 = (lane < valid_g) ? __half2float(__ldg(row_s + bulk_groups + lane)) : 0.0f;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      if (u >= valid_g) break;
      const int u6 = u * 6;
      const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word);
      const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word_hi);
      uint32_t idx = (w_lo >> lane_off);
      if (lane_hi) idx |= (w_hi << lane_shift_hi);
      idx &= 63u;

      const float sc = __shfl_sync(0xFFFFFFFFu, sc4, u);
      const float2 wf = s_cb[idx];
      const float wx = wf.x * sc;
      const float wy = wf.y * sc;
      const int k0 = ((bulk_groups + u) << 6) + (lane << 1);

#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        if (m < M) {
          const float2 xf = __half22float2(__ldg(reinterpret_cast<const half2*>(X + static_cast<size_t>(m) * K + k0)));
          acc[m] = fmaf(xf.x, wx, acc[m]);
          acc[m] = fmaf(xf.y, wy, acc[m]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_FIXED; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) {
        Y[static_cast<size_t>(m) * N + n] = __float2half(v);
      }
    }
  }
}

// Tail-safe zero-spill burst FP16 dequantizer for single reusable Layer Drop-Tank buffer:
// Uses the same direct 2-shuffle extraction (bit-exact identical FP16 outputs, zero spills!).
__global__ void dequant_3bpw_half2_shmem_tail_safe_kernel(
    const uint32_t* __restrict__ Wpack,
    const half* __restrict__ Wscale,
    const half2* __restrict__ cb_h2,
    half* __restrict__ Wout,
    int total_groups) {
  __shared__ float2 s_cb[64];
  if (threadIdx.x < 64) {
    s_cb[threadIdx.x] = __half22float2(cb_h2[threadIdx.x]);
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  const int g_base = warp_id * 4;
  if (g_base >= total_groups) return;

  const int lane_bit = lane * 6;
  const int lane_word = lane_bit >> 5;
  const int lane_off = lane_bit & 31;
  const bool lane_hi = (lane_off > 26);
  const int lane_word_hi = lane_hi ? (lane_word + 1) : lane_word;
  const int lane_shift_hi = 32 - lane_off;

  const int rem = total_groups - g_base;
  const int valid_g = (rem >= 4) ? 4 : rem;
  const int valid_words = valid_g * 6;

  const uint32_t burst = (lane < valid_words) ? __ldg(Wpack + static_cast<size_t>(g_base) * 6 + lane) : 0u;
  const float sc4 = (lane < valid_g) ? __half2float(__ldg(Wscale + g_base + lane)) : 0.0f;

#pragma unroll
  for (int u = 0; u < 4; ++u) {
    if (u >= valid_g) break;
    const int gid = g_base + u;
    const int u6 = u * 6;
    const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word);
    const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word_hi);
    uint32_t idx = (w_lo >> lane_off);
    if (lane_hi) idx |= (w_hi << lane_shift_hi);
    idx &= 63u;

    const float sc = __shfl_sync(0xFFFFFFFFu, sc4, u);
    const float2 wf = s_cb[idx];
    const half2 out2 = __floats2half2_rn(wf.x * sc, wf.y * sc);
    half2* dst = reinterpret_cast<half2*>(Wout + static_cast<size_t>(gid) * 64);
    dst[lane] = out2;
  }
}

// Stage a3 (A3.2 / G2 PTQ-ONLY): Warp-level orthonormal 64-point Walsh-Hadamard Transform.
// Each warp processes one 64-element block (2 elements per lane: v0 at 2*lane, v1 at 2*lane+1).
// 6 butterfly stages: stage 0 in-register across (v0, v1), stages 1..5 via __shfl_xor_sync(mask=1,2,4,8,16).
__global__ void wht64_fp16_kernel(const half* __restrict__ in, half* __restrict__ out, int total_blocks) {
  const int lane = threadIdx.x & 31;
  const int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  if (warp_id >= total_blocks) return;

  const size_t base = static_cast<size_t>(warp_id) * 64u + static_cast<size_t>(lane) * 2u;
  float a = __half2float(in[base + 0u]);
  float b = __half2float(in[base + 1u]);

  // Stage 0 (stride 1): in-register pair butterfly
  float s0 = a + b;
  float d0 = a - b;
  a = s0;
  b = d0;

  // Stages 1..5 (strides 2, 4, 8, 16, 32 across the 32 warp lanes)
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const float oa = __shfl_xor_sync(0xFFFFFFFFu, a, mask);
    const float ob = __shfl_xor_sync(0xFFFFFFFFu, b, mask);
    const bool hi = ((lane & mask) != 0);
    a = hi ? (oa - a) : (a + oa);
    b = hi ? (ob - b) : (b + ob);
  }

  // Orthonormal scale 1 / sqrt(64) = 0.125f
  out[base + 0u] = __float2half(a * 0.125f);
  out[base + 1u] = __float2half(b * 0.125f);
}

// Stage a6: Zero-spill direct-shuffle 3.000 bpw LUT GEMV with FP32 activations & FP32 outputs.
template <int M_FIXED>
__global__ void gemv_3bpw_f32_tail_safe_kernel(
    const float* __restrict__ X,
    const uint32_t* __restrict__ Wpack,
    const half* __restrict__ Wscale,
    const half2* __restrict__ cb_h2,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
  __shared__ float2 s_cb[64];
  if (threadIdx.x < 64) {
    s_cb[threadIdx.x] = __half22float2(cb_h2[threadIdx.x]);
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp_in_blk = threadIdx.x >> 5;
  const int n = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
  if (n >= N) return;

  const int lane_bit = lane * 6;
  const int lane_word = lane_bit >> 5;
  const int lane_off = lane_bit & 31;
  const bool lane_hi = (lane_off > 26);
  const int lane_word_hi = lane_hi ? (lane_word + 1) : lane_word;
  const int lane_shift_hi = 32 - lane_off;

  const int n_groups = K >> 6;
  const uint32_t* row_w = Wpack + static_cast<size_t>(n) * static_cast<size_t>(n_groups * 6);
  const half* row_s = Wscale + static_cast<size_t>(n) * static_cast<size_t>(n_groups);

  float acc[M_FIXED];
#pragma unroll
  for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

  const int bulk_groups = n_groups & ~3;
  for (int g0 = 0; g0 < bulk_groups; g0 += 4) {
    const uint32_t burst = (lane < 24) ? __ldg(row_w + static_cast<size_t>(g0) * 6 + lane) : 0u;
    const float sc4 = (lane < 4) ? __half2float(__ldg(row_s + g0 + lane)) : 0.0f;

#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int u6 = u * 6;
      const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word);
      const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word_hi);
      uint32_t idx = (w_lo >> lane_off);
      if (lane_hi) idx |= (w_hi << lane_shift_hi);
      idx &= 63u;

      const float sc = __shfl_sync(0xFFFFFFFFu, sc4, u);
      const float2 wf = s_cb[idx];
      const float wx = wf.x * sc;
      const float wy = wf.y * sc;
      const int k0 = ((g0 + u) << 6) + (lane << 1);

#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        if (m < M) {
          const float2 xf = __ldg(reinterpret_cast<const float2*>(X + static_cast<size_t>(m) * K + k0));
          acc[m] = fmaf(xf.x, wx, acc[m]);
          acc[m] = fmaf(xf.y, wy, acc[m]);
        }
      }
    }
  }

  if (bulk_groups < n_groups) {
    const int valid_g = n_groups - bulk_groups;
    const int valid_words = valid_g * 6;
    const uint32_t burst = (lane < valid_words) ? __ldg(row_w + static_cast<size_t>(bulk_groups) * 6 + lane) : 0u;
    const float sc4 = (lane < valid_g) ? __half2float(__ldg(row_s + bulk_groups + lane)) : 0.0f;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      if (u >= valid_g) break;
      const int u6 = u * 6;
      const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word);
      const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word_hi);
      uint32_t idx = (w_lo >> lane_off);
      if (lane_hi) idx |= (w_hi << lane_shift_hi);
      idx &= 63u;

      const float sc = __shfl_sync(0xFFFFFFFFu, sc4, u);
      const float2 wf = s_cb[idx];
      const float wx = wf.x * sc;
      const float wy = wf.y * sc;
      const int k0 = ((bulk_groups + u) << 6) + (lane << 1);

#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        if (m < M) {
          const float2 xf = __ldg(reinterpret_cast<const float2*>(X + static_cast<size_t>(m) * K + k0));
          acc[m] = fmaf(xf.x, wx, acc[m]);
          acc[m] = fmaf(xf.y, wy, acc[m]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_FIXED; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) {
        Y[static_cast<size_t>(m) * N + n] = v;
      }
    }
  }
}

__global__ void dequant_3bpw_half2_to_bf16_tail_safe_kernel(
    const uint32_t* __restrict__ Wpack,
    const half* __restrict__ Wscale,
    const half2* __restrict__ cb_h2,
    __nv_bfloat16* __restrict__ Wout,
    int total_groups) {
  __shared__ float2 s_cb[64];
  if (threadIdx.x < 64) {
    s_cb[threadIdx.x] = __half22float2(cb_h2[threadIdx.x]);
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  const int g_base = warp_id * 4;
  if (g_base >= total_groups) return;

  const int lane_bit = lane * 6;
  const int lane_word = lane_bit >> 5;
  const int lane_off = lane_bit & 31;
  const bool lane_hi = (lane_off > 26);
  const int lane_word_hi = lane_hi ? (lane_word + 1) : lane_word;
  const int lane_shift_hi = 32 - lane_off;

  const int rem = total_groups - g_base;
  const int valid_g = (rem >= 4) ? 4 : rem;
  const int valid_words = valid_g * 6;

  const uint32_t burst = (lane < valid_words) ? __ldg(Wpack + static_cast<size_t>(g_base) * 6 + lane) : 0u;
  const float sc4 = (lane < valid_g) ? __half2float(__ldg(Wscale + g_base + lane)) : 0.0f;

#pragma unroll
  for (int u = 0; u < 4; ++u) {
    if (u >= valid_g) break;
    const int gid = g_base + u;
    const int u6 = u * 6;
    const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word);
    const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, burst, u6 + lane_word_hi);
    uint32_t idx = (w_lo >> lane_off);
    if (lane_hi) idx |= (w_hi << lane_shift_hi);
    idx &= 63u;

    const float sc = __shfl_sync(0xFFFFFFFFu, sc4, u);
    const float2 wf = s_cb[idx];
    const __nv_bfloat162 out2 =
        __halves2bfloat162(__float2bfloat16_rn(wf.x * sc), __float2bfloat16_rn(wf.y * sc));
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(Wout + static_cast<size_t>(gid) * 64);
    dst[lane] = out2;
  }
}

__global__ void wht64_f32_kernel(const float* __restrict__ in, float* __restrict__ out, int total_blocks) {
  const int lane = threadIdx.x & 31;
  const int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  if (warp_id >= total_blocks) return;

  const size_t base = static_cast<size_t>(warp_id) * 64u + static_cast<size_t>(lane) * 2u;
  const float2 v = *reinterpret_cast<const float2*>(in + base);
  float a = v.x;
  float b = v.y;

  float s0 = a + b;
  float d0 = a - b;
  a = s0;
  b = d0;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const float oa = __shfl_xor_sync(0xFFFFFFFFu, a, mask);
    const float ob = __shfl_xor_sync(0xFFFFFFFFu, b, mask);
    const bool hi = ((lane & mask) != 0);
    a = hi ? (oa - a) : (a + oa);
    b = hi ? (ob - b) : (b + ob);
  }

  *reinterpret_cast<float2*>(out + base) = make_float2(a * 0.125f, b * 0.125f);
}

__global__ void quantize_bf16_to_3bpw_g64_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    float alpha,
    const half2* __restrict__ cb_h2,
    bool apply_wht64,
    uint32_t* __restrict__ Wpack,
    half* __restrict__ Wscale,
    int total_groups) {
  __shared__ float2 s_cb[64];
  __shared__ float s_cb_max_r;
  __shared__ alignas(4) uint8_t s_pack[8][24];

  if (threadIdx.x < 64) {
    s_cb[threadIdx.x] = __half22float2(cb_h2[threadIdx.x]);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float mr = 1e-6f;
    for (int i = 0; i < 64; ++i) {
      const float r = sqrtf(s_cb[i].x * s_cb[i].x + s_cb[i].y * s_cb[i].y);
      if (r > mr) mr = r;
    }
    s_cb_max_r = mr;
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp_in_blk = threadIdx.x >> 5;
  const int gid = (blockIdx.x * 8) + warp_in_blk;
  if (gid >= total_groups) return;

  const size_t base = static_cast<size_t>(gid) * 64u + static_cast<size_t>(lane) * 2u;
  float a = __bfloat162float(W_bf16[base + 0u]) * alpha;
  float b = __bfloat162float(W_bf16[base + 1u]) * alpha;

  if (apply_wht64) {
    float s0 = a + b;
    float d0 = a - b;
    a = s0;
    b = d0;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
      const float oa = __shfl_xor_sync(0xFFFFFFFFu, a, mask);
      const float ob = __shfl_xor_sync(0xFFFFFFFFu, b, mask);
      const bool hi = ((lane & mask) != 0);
      a = hi ? (oa - a) : (a + oa);
      b = hi ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
  }

  float r_max = sqrtf(a * a + b * b);
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFu, r_max, mask);
    if (other > r_max) r_max = other;
  }

  const float base_sc = (r_max > 0.0f) ? (r_max / s_cb_max_r) : 0.0f;
  static constexpr float kShrink[5] = {1.00f, 0.88f, 0.78f, 0.68f, 0.58f};

  float best_group_err = 3.402823466e+38f;
  half best_sc_h = __float2half(0.0f);
  uint32_t best_idx = 0u;

  const int n_cands = (base_sc > 0.0f) ? 5 : 1;
  for (int ci = 0; ci < n_cands; ++ci) {
    const half sc_h = __float2half(base_sc * kShrink[ci]);
    const float sc = __half2float(sc_h);
    float lane_best_d2 = 3.402823466e+38f;
    uint32_t lane_best_i = 0u;
    for (int i = 0; i < 64; ++i) {
      const float dx = a - s_cb[i].x * sc;
      const float dy = b - s_cb[i].y * sc;
      const float d2 = dx * dx + dy * dy;
      if (d2 < lane_best_d2) {
        lane_best_d2 = d2;
        lane_best_i = static_cast<uint32_t>(i);
      }
    }
    float group_err = lane_best_d2;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      group_err += __shfl_xor_sync(0xFFFFFFFFu, group_err, mask);
    }
    if (group_err < best_group_err) {
      best_group_err = group_err;
      best_sc_h = sc_h;
      best_idx = lane_best_i;
    }
  }

  const int q_base = (lane & 7) * 4;
  const uint32_t i0 = __shfl_sync(0xFFFFFFFFu, best_idx, q_base + 0);
  const uint32_t i1 = __shfl_sync(0xFFFFFFFFu, best_idx, q_base + 1);
  const uint32_t i2 = __shfl_sync(0xFFFFFFFFu, best_idx, q_base + 2);
  const uint32_t i3 = __shfl_sync(0xFFFFFFFFu, best_idx, q_base + 3);
  if (lane < 8) {
    const uint32_t pack24 =
        (i0 & 63u) | ((i1 & 63u) << 6) | ((i2 & 63u) << 12) | ((i3 & 63u) << 18);
    const int off = lane * 3;
    s_pack[warp_in_blk][off + 0] = static_cast<uint8_t>(pack24 & 0xFFu);
    s_pack[warp_in_blk][off + 1] = static_cast<uint8_t>((pack24 >> 8) & 0xFFu);
    s_pack[warp_in_blk][off + 2] = static_cast<uint8_t>((pack24 >> 16) & 0xFFu);
  }
  __syncwarp();
  if (lane < 6) {
    const uint32_t* wptr = reinterpret_cast<const uint32_t*>(s_pack[warp_in_blk]);
    Wpack[static_cast<size_t>(gid) * 6u + lane] = wptr[lane];
  }
  if (lane == 0) {
    Wscale[gid] = best_sc_h;
  }
}

}  // namespace

void pack_6bit_weights_3bpw_host(const uint8_t* idx6, std::vector<uint8_t>& packed_out, int N, int K) {
  if (N <= 0 || K <= 0 || (K % 64) != 0) {
    throw std::invalid_argument("pack_6bit_weights_3bpw_host requires N > 0, K > 0, and K % 64 == 0");
  }
  const int n_pairs = K / 2;
  const int row_bytes = (n_pairs / 4) * 3;
  packed_out.assign(static_cast<size_t>(N) * static_cast<size_t>(row_bytes), 0u);
  for (int n = 0; n < N; ++n) {
    const uint8_t* src = idx6 + static_cast<size_t>(n) * static_cast<size_t>(n_pairs);
    uint8_t* dst = packed_out.data() + static_cast<size_t>(n) * static_cast<size_t>(row_bytes);
    for (int q = 0; q < n_pairs; q += 4) {
      const uint32_t pack24 =
          static_cast<uint32_t>(src[q + 0] & 63u) |
          (static_cast<uint32_t>(src[q + 1] & 63u) << 6) |
          (static_cast<uint32_t>(src[q + 2] & 63u) << 12) |
          (static_cast<uint32_t>(src[q + 3] & 63u) << 18);
      const int off = (q / 4) * 3;
      dst[off + 0] = static_cast<uint8_t>(pack24 & 0xFFu);
      dst[off + 1] = static_cast<uint8_t>((pack24 >> 8) & 0xFFu);
      dst[off + 2] = static_cast<uint8_t>((pack24 >> 16) & 0xFFu);
    }
  }
}

void build_8gon_codebook_half2(half2 cb_out[64]) {
  static constexpr float kRadii[8] = {0.06f, 0.14f, 0.23f, 0.34f, 0.47f, 0.62f, 0.80f, 0.96f};
  static constexpr float kPi = 3.14159265358979323846f;
  for (int r = 0; r < 8; ++r) {
    const float phase = (r % 2) ? (kPi / 8.0f) : 0.0f;
    for (int a = 0; a < 8; ++a) {
      const float th = phase + static_cast<float>(a) * (2.0f * kPi / 8.0f);
      const int idx = r * 8 + a;
      cb_out[idx] = __floats2half2_rn(kRadii[r] * std::cos(th), kRadii[r] * std::sin(th));
    }
  }
}

void convert_codebook_f32_to_half2(const float cb_f32[128], half2 cb_out[64]) {
  for (int i = 0; i < 64; ++i) {
    cb_out[i] = __floats2half2_rn(cb_f32[2 * i + 0], cb_f32[2 * i + 1]);
  }
}

cudaError_t launch_gemv_3bpw_half2_shmem(
    const half* d_X,
    const uint32_t* d_Wpack,
    const half* d_Wscale,
    const half2* d_cb_h2,
    half* d_Y,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
  if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int kWarpsPerBlock = 4;
  const int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
  if (M == 1) {
    gemv_3bpw_half2_shmem_tail_safe_kernel<1><<<blocks, 128, 0, stream>>>(
        d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K);
  } else if (M == 2) {
    gemv_3bpw_half2_shmem_tail_safe_kernel<2><<<blocks, 128, 0, stream>>>(
        d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K);
  } else if (M <= 4) {
    gemv_3bpw_half2_shmem_tail_safe_kernel<4><<<blocks, 128, 0, stream>>>(
        d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K);
  } else if (M <= 6) {
    gemv_3bpw_half2_shmem_tail_safe_kernel<6><<<blocks, 128, 0, stream>>>(
        d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K);
  } else {
    gemv_3bpw_half2_shmem_tail_safe_kernel<8><<<blocks, 128, 0, stream>>>(
        d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K);
  }
  return cudaGetLastError();
}

cudaError_t launch_wht64_fp16(
    const half* d_in,
    half* d_out,
    int M,
    int K,
    bool enabled,
    cudaStream_t stream) {
  if (d_in == nullptr || d_out == nullptr || M <= 0 || K <= 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  if (!enabled) {
    if (d_out == d_in) return cudaSuccess;
    return cudaMemcpyAsync(d_out, d_in, static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(half),
                           cudaMemcpyDeviceToDevice, stream);
  }
  const int total_blocks = M * (K >> 6);
  constexpr int kWarpsPerBlock = 8;
  const int grid = (total_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock;
  wht64_fp16_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(d_in, d_out, total_blocks);
  return cudaGetLastError();
}

cudaError_t launch_dequant_3bpw_half2_to_fp16(
    const uint32_t* d_Wpack,
    const half* d_Wscale,
    const half2* d_cb_h2,
    half* d_Wout_fp16,
    int N,
    int K,
    cudaStream_t stream) {
  if (N <= 0 || K <= 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  const int total_groups = N * (K >> 6);
  const int dq_warps = (total_groups + 3) / 4;
  const int dq_blocks = (dq_warps + 7) / 8;
  dequant_3bpw_half2_shmem_tail_safe_kernel<<<dq_blocks, 256, 0, stream>>>(
      d_Wpack, d_Wscale, d_cb_h2, d_Wout_fp16, total_groups);
  return cudaGetLastError();
}

cudaError_t launch_gemv_3bpw_f32(
    const float* d_X,
    const uint32_t* d_Wpack,
    const half* d_Wscale,
    const half2* d_cb_h2,
    float* d_Y,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
  if (d_X == nullptr || d_Wpack == nullptr || d_Wscale == nullptr || d_cb_h2 == nullptr || d_Y == nullptr ||
      M <= 0 || M > 8 || N <= 0 || K <= 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int kWarpsPerBlock = 4;
  const int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
  if (M == 1) {
    gemv_3bpw_f32_tail_safe_kernel<1><<<blocks, 128, 0, stream>>>(d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K);
  } else if (M == 2) {
    gemv_3bpw_f32_tail_safe_kernel<2><<<blocks, 128, 0, stream>>>(d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K);
  } else if (M <= 4) {
    gemv_3bpw_f32_tail_safe_kernel<4><<<blocks, 128, 0, stream>>>(d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K);
  } else if (M <= 6) {
    gemv_3bpw_f32_tail_safe_kernel<6><<<blocks, 128, 0, stream>>>(d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K);
  } else {
    gemv_3bpw_f32_tail_safe_kernel<8><<<blocks, 128, 0, stream>>>(d_X, d_Wpack, d_Wscale, d_cb_h2, d_Y, M, N, K);
  }
  return cudaGetLastError();
}

cudaError_t launch_wht64_f32(
    const float* d_in,
    float* d_out,
    int M,
    int K,
    bool enabled,
    cudaStream_t stream) {
  if (d_in == nullptr || d_out == nullptr || M <= 0 || K <= 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  if (!enabled) {
    if (d_out == d_in) return cudaSuccess;
    return cudaMemcpyAsync(d_out, d_in, static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float),
                           cudaMemcpyDeviceToDevice, stream);
  }
  const int total_blocks = M * (K >> 6);
  constexpr int kWarpsPerBlock = 8;
  const int grid = (total_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock;
  wht64_f32_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(d_in, d_out, total_blocks);
  return cudaGetLastError();
}

cudaError_t launch_dequant_3bpw_half2_to_bf16(
    const uint32_t* d_Wpack,
    const half* d_Wscale,
    const half2* d_cb_h2,
    __nv_bfloat16* d_Wout_bf16,
    int N,
    int K,
    cudaStream_t stream) {
  if (d_Wpack == nullptr || d_Wscale == nullptr || d_cb_h2 == nullptr || d_Wout_bf16 == nullptr ||
      N <= 0 || K <= 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  const int total_groups = N * (K >> 6);
  const int dq_warps = (total_groups + 3) / 4;
  const int dq_blocks = (dq_warps + 7) / 8;
  dequant_3bpw_half2_to_bf16_tail_safe_kernel<<<dq_blocks, 256, 0, stream>>>(
      d_Wpack, d_Wscale, d_cb_h2, d_Wout_bf16, total_groups);
  return cudaGetLastError();
}

cudaError_t launch_quantize_bf16_to_3bpw_g64(
    const __nv_bfloat16* d_W_bf16,
    float alpha,
    const half2* d_cb_h2,
    bool apply_wht64,
    uint32_t* d_Wpack,
    half* d_Wscale,
    int N,
    int K,
    cudaStream_t stream) {
  if (d_W_bf16 == nullptr || d_cb_h2 == nullptr || d_Wpack == nullptr || d_Wscale == nullptr ||
      N <= 0 || K <= 0 || (K % 64) != 0) {
    return cudaErrorInvalidValue;
  }
  const int total_groups = N * (K >> 6);
  constexpr int kWarpsPerBlock = 8;
  const int grid = (total_groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
  quantize_bf16_to_3bpw_g64_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
      d_W_bf16, alpha, d_cb_h2, apply_wht64, d_Wpack, d_Wscale, total_groups);
  return cudaGetLastError();
}

}  // namespace ingine::kernels::dense
