#include "backends/muse_glimmer/muse_glimmer_cuda_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::backends::muse_glimmer {

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("muse_glimmer_cuda: ") + what + ": " + cudaGetErrorString(err));
  }
}

__device__ __forceinline__ float dev_f16_to_f32(std::uint16_t h) {
  return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ std::uint16_t dev_f32_to_f16(float v) {
  return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ float dev_bf16_to_f32(std::uint16_t h) {
  return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

__device__ __forceinline__ std::uint16_t dev_f32_to_bf16(float v) {
  const std::uint32_t x = __float_as_uint(v);
  if ((x & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<std::uint16_t>((x >> 16) | 0x0040u);
  const std::uint32_t lsb = (x >> 16) & 1u;
  return static_cast<std::uint16_t>((x + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float dev_bf16_round(float v) {
  return dev_bf16_to_f32(dev_f32_to_bf16(v));
}

__device__ __forceinline__ float dev_fp8_e4m3fn_to_f32(std::uint8_t b) {
  return ingine::gpu::e4m3fn_to_float(b);
}

__device__ __forceinline__ float dev_e2m1(int idx) {
  constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[idx & 15];
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
  return v;
}

__device__ __forceinline__ void dev_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    d = static_cast<std::uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

// ---- Vectorized Weight-Reuse Quantized GEMV / Batched GEMM Kernels (4 warps/block = 4 rows/block) --------------

template <int TK>
__global__ void k_gemv_q4k_f32_smem(const std::uint8_t* __restrict__ w, const float* __restrict__ x,
                                    float* __restrict__ y, int rows, int cols, int m) {
  __shared__ float sx[TK][256];
  const int warp_id = threadIdx.x >> 5;  // 8 warps = 8 rows/block
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp_id;
  const int t0 = blockIdx.y * TK;
  const int nt = min(TK, max(0, m - t0));

  const int n_blocks = cols >> 8;
  const std::size_t row_bytes = static_cast<std::size_t>(n_blocks) * 144u;
  const std::uint8_t* row_ptr = (row < rows) ? (w + static_cast<std::size_t>(row) * row_bytes) : nullptr;

  const int g = lane >> 3;
  const int l4 = (lane & 7) << 2;

  float acc[TK];
#pragma unroll
  for (int t = 0; t < TK; ++t) acc[t] = 0.0f;

  for (int bi = 0; bi < n_blocks; ++bi) {
    const int x_base = bi << 8;
    for (int t = 0; t < nt; ++t) {
      sx[t][threadIdx.x] = x[static_cast<std::size_t>(t0 + t) * cols + x_base + threadIdx.x];
    }
    __syncthreads();

    if (row < rows) {
      const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(bi) * 144u;
      const float d = dev_f16_to_f32(*reinterpret_cast<const std::uint16_t*>(blk));
      const float dmin = dev_f16_to_f32(*reinterpret_cast<const std::uint16_t*>(blk + 2));
      std::uint8_t s1, m1, s2, m2;
      dev_scale_min_k4(2 * g, blk + 4, s1, m1);
      dev_scale_min_k4(2 * g + 1, blk + 4, s2, m2);
      const float d1 = d * float(s1), dm1 = dmin * float(m1);
      const float d2 = d * float(s2), dm2 = dmin * float(m2);

      const std::uint32_t q4 = reinterpret_cast<const std::uint32_t*>(blk + 16)[lane];
      const float w0_0 = d1 * float(q4 & 0x0Fu) - dm1;
      const float w1_0 = d2 * float((q4 >> 4) & 0x0Fu) - dm2;
      const float w0_1 = d1 * float((q4 >> 8) & 0x0Fu) - dm1;
      const float w1_1 = d2 * float((q4 >> 12) & 0x0Fu) - dm2;
      const float w0_2 = d1 * float((q4 >> 16) & 0x0Fu) - dm1;
      const float w1_2 = d2 * float((q4 >> 20) & 0x0Fu) - dm2;
      const float w0_3 = d1 * float((q4 >> 24) & 0x0Fu) - dm1;
      const float w1_3 = d2 * float((q4 >> 28) & 0x0Fu) - dm2;

      const int c0 = (g << 6) + l4;
      for (int t = 0; t < nt; ++t) {
        const float4 xv0 = *reinterpret_cast<const float4*>(&sx[t][c0]);
        const float4 xv1 = *reinterpret_cast<const float4*>(&sx[t][c0 + 32]);
        acc[t] += w0_0 * xv0.x + w0_1 * xv0.y + w0_2 * xv0.z + w0_3 * xv0.w +
                  w1_0 * xv1.x + w1_1 * xv1.y + w1_2 * xv1.z + w1_3 * xv1.w;
      }
    }
    __syncthreads();
  }

  if (row < rows) {
    for (int t = 0; t < nt; ++t) {
      const float s = warp_sum(acc[t]);
      if (lane == 0) y[static_cast<std::size_t>(t0 + t) * rows + row] = s;
    }
  }
}

template <int TK>
__global__ void k_gemv_fq4_256_f32_smem(const std::uint8_t* __restrict__ packed,
                                        const std::uint16_t* __restrict__ scale,
                                        const std::uint16_t* __restrict__ offset, const float* __restrict__ x,
                                        float* __restrict__ y, int rows, int cols, int m) {
  __shared__ float sx[TK][256];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp_id;
  const int t0 = blockIdx.y * TK;
  const int nt = min(TK, max(0, m - t0));

  const int n_groups = cols >> 8;
  const std::uint8_t* p_row = (row < rows) ? (packed + static_cast<std::size_t>(row) * (cols >> 1)) : nullptr;
  const std::uint16_t* s_row = (row < rows) ? (scale + static_cast<std::size_t>(row) * n_groups) : nullptr;
  const std::uint16_t* o_row = (row < rows) ? (offset + static_cast<std::size_t>(row) * n_groups) : nullptr;

  float acc[TK];
#pragma unroll
  for (int t = 0; t < TK; ++t) acc[t] = 0.0f;

  for (int g = 0; g < n_groups; ++g) {
    const int x_base = g << 8;
    for (int t = 0; t < nt; ++t) {
      sx[t][threadIdx.x] = x[static_cast<std::size_t>(t0 + t) * cols + x_base + threadIdx.x];
    }
    __syncthreads();

    if (row < rows) {
      const float sc = dev_f16_to_f32(s_row[g]);
      const float ov = dev_f16_to_f32(o_row[g]);
      const std::uint32_t q4 = reinterpret_cast<const std::uint32_t*>(p_row + (g << 7))[lane];
      const float w0 = dev_bf16_round((float(q4 & 0x0Fu) + ov) * sc);
      const float w1 = dev_bf16_round((float((q4 >> 4) & 0x0Fu) + ov) * sc);
      const float w2 = dev_bf16_round((float((q4 >> 8) & 0x0Fu) + ov) * sc);
      const float w3 = dev_bf16_round((float((q4 >> 12) & 0x0Fu) + ov) * sc);
      const float w4 = dev_bf16_round((float((q4 >> 16) & 0x0Fu) + ov) * sc);
      const float w5 = dev_bf16_round((float((q4 >> 20) & 0x0Fu) + ov) * sc);
      const float w6 = dev_bf16_round((float((q4 >> 24) & 0x0Fu) + ov) * sc);
      const float w7 = dev_bf16_round((float((q4 >> 28) & 0x0Fu) + ov) * sc);

      const int c0 = lane << 3;
      for (int t = 0; t < nt; ++t) {
        const float4 xv0 = *reinterpret_cast<const float4*>(&sx[t][c0]);
        const float4 xv1 = *reinterpret_cast<const float4*>(&sx[t][c0 + 4]);
        acc[t] += w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w +
                  w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w;
      }
    }
    __syncthreads();
  }

  if (row < rows) {
    for (int t = 0; t < nt; ++t) {
      const float s = warp_sum(acc[t]);
      if (lane == 0) y[static_cast<std::size_t>(t0 + t) * rows + row] = s;
    }
  }
}

template <int TK>
__global__ void k_gemv_nvfp4_256_f32_smem(const std::uint8_t* __restrict__ packed,
                                          const std::uint8_t* __restrict__ scale, float global_scale,
                                          const float* __restrict__ x, float* __restrict__ y, int rows, int cols,
                                          int m) {
  __shared__ float sx[TK][256];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp_id;
  const int t0 = blockIdx.y * TK;
  const int nt = min(TK, max(0, m - t0));

  const int n_blocks = cols >> 8;  // 256 cols = 16 groups of 16
  const std::uint8_t* p_row = (row < rows) ? (packed + static_cast<std::size_t>(row) * (cols >> 1)) : nullptr;
  const std::uint8_t* s_row = (row < rows) ? (scale + static_cast<std::size_t>(row) * (cols >> 4)) : nullptr;

  float acc[TK];
#pragma unroll
  for (int t = 0; t < TK; ++t) acc[t] = 0.0f;

  for (int bi = 0; bi < n_blocks; ++bi) {
    const int x_base = bi << 8;
    for (int t = 0; t < nt; ++t) {
      sx[t][threadIdx.x] = x[static_cast<std::size_t>(t0 + t) * cols + x_base + threadIdx.x];
    }
    __syncthreads();

    if (row < rows) {
      // 32 lanes read 128 coalesced packed bytes = 256 weights; lane >> 1 selects the gs=16 scale.
      const float sc = dev_fp8_e4m3fn_to_f32(s_row[(bi << 4) + (lane >> 1)]) * global_scale;
      const std::uint32_t q4 = reinterpret_cast<const std::uint32_t*>(p_row + (bi << 7))[lane];
      const float w0 = dev_e2m1(q4 & 0x0Fu) * sc;
      const float w1 = dev_e2m1((q4 >> 4) & 0x0Fu) * sc;
      const float w2 = dev_e2m1((q4 >> 8) & 0x0Fu) * sc;
      const float w3 = dev_e2m1((q4 >> 12) & 0x0Fu) * sc;
      const float w4 = dev_e2m1((q4 >> 16) & 0x0Fu) * sc;
      const float w5 = dev_e2m1((q4 >> 20) & 0x0Fu) * sc;
      const float w6 = dev_e2m1((q4 >> 24) & 0x0Fu) * sc;
      const float w7 = dev_e2m1((q4 >> 28) & 0x0Fu) * sc;

      const int c0 = lane << 3;
      for (int t = 0; t < nt; ++t) {
        const float4 xv0 = *reinterpret_cast<const float4*>(&sx[t][c0]);
        const float4 xv1 = *reinterpret_cast<const float4*>(&sx[t][c0 + 4]);
        acc[t] += w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w +
                  w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w;
      }
    }
    __syncthreads();
  }

  if (row < rows) {
    for (int t = 0; t < nt; ++t) {
      const float s = warp_sum(acc[t]);
      if (lane == 0) y[static_cast<std::size_t>(t0 + t) * rows + row] = s;
    }
  }
}

__global__ void k_gemv_nvfp4_256_f32_1(const std::uint8_t* __restrict__ packed, const std::uint8_t* __restrict__ scale,
                                       float global_scale, const float* __restrict__ x, float* __restrict__ y, int rows,
                                       int cols) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= rows) return;

  const int n_blocks = cols >> 8;
  const std::uint8_t* p_row = packed + static_cast<std::size_t>(row) * (cols >> 1);
  const std::uint8_t* s_row = scale + static_cast<std::size_t>(row) * (cols >> 4);
  const float* x_row = x + static_cast<std::size_t>(tok) * cols;

  float acc = 0.0f;
  for (int bi = 0; bi < n_blocks; ++bi) {
    const float sc = dev_fp8_e4m3fn_to_f32(s_row[(bi << 4) + (lane >> 1)]) * global_scale;
    const std::uint32_t q4 = reinterpret_cast<const std::uint32_t*>(p_row + (bi << 7))[lane];
    const float w0 = dev_e2m1(q4 & 0x0Fu) * sc;
    const float w1 = dev_e2m1((q4 >> 4) & 0x0Fu) * sc;
    const float w2 = dev_e2m1((q4 >> 8) & 0x0Fu) * sc;
    const float w3 = dev_e2m1((q4 >> 12) & 0x0Fu) * sc;
    const float w4 = dev_e2m1((q4 >> 16) & 0x0Fu) * sc;
    const float w5 = dev_e2m1((q4 >> 20) & 0x0Fu) * sc;
    const float w6 = dev_e2m1((q4 >> 24) & 0x0Fu) * sc;
    const float w7 = dev_e2m1((q4 >> 28) & 0x0Fu) * sc;
    const float* xb = x_row + (bi << 8) + (lane << 3);
    const float4 xv0 = *reinterpret_cast<const float4*>(xb);
    const float4 xv1 = *reinterpret_cast<const float4*>(xb + 4);
    // Match k_gemv_nvfp4_256_f32_smem<TK> instruction-for-instruction so m==1 plain decode and m>1
    // DFlash-2 verification have 0-ULP bitwise parity (no 1-ULP tie flips on near-tie logits).
    acc += w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w +
           w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w;
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(tok) * rows + row] = acc;
}

template <int TK>
__global__ void k_gemv_q4k_f32_tile(const std::uint8_t* __restrict__ w, const float* __restrict__ x,
                                    float* __restrict__ y, int rows, int cols, int m) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int t0 = blockIdx.y * TK;
  if (row >= rows || t0 >= m) return;
  const int nt = min(TK, m - t0);

  const int n_blocks = cols >> 8;  // cols / 256
  const std::size_t row_bytes = static_cast<std::size_t>(n_blocks) * 144u;
  const std::uint8_t* row_ptr = w + static_cast<std::size_t>(row) * row_bytes;

  // 32 lanes cover all 128 packed bytes (256 weights) in one coalesced 128B load per superblock:
  // g in [0..3] selects 64-weight group, l4 in {0,4,...,28} selects 4 consecutive bytes.
  const int g = lane >> 3;
  const int l4 = (lane & 7) << 2;

  float acc[TK];
#pragma unroll
  for (int t = 0; t < TK; ++t) acc[t] = 0.0f;

  for (int bi = 0; bi < n_blocks; ++bi) {
    const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(bi) * 144u;
    const std::uint16_t d_bits = *reinterpret_cast<const std::uint16_t*>(blk);
    const std::uint16_t dm_bits = *reinterpret_cast<const std::uint16_t*>(blk + 2);
    const float d = dev_f16_to_f32(d_bits);
    const float dmin = dev_f16_to_f32(dm_bits);
    std::uint8_t s1, m1, s2, m2;
    dev_scale_min_k4(2 * g, blk + 4, s1, m1);
    dev_scale_min_k4(2 * g + 1, blk + 4, s2, m2);
    const float d1 = d * float(s1), dm1 = dmin * float(m1);
    const float d2 = d * float(s2), dm2 = dmin * float(m2);

    const std::uint32_t q4 = reinterpret_cast<const std::uint32_t*>(blk + 16)[lane];
    const float w0_0 = d1 * float(q4 & 0x0Fu) - dm1;
    const float w1_0 = d2 * float((q4 >> 4) & 0x0Fu) - dm2;
    const float w0_1 = d1 * float((q4 >> 8) & 0x0Fu) - dm1;
    const float w1_1 = d2 * float((q4 >> 12) & 0x0Fu) - dm2;
    const float w0_2 = d1 * float((q4 >> 16) & 0x0Fu) - dm1;
    const float w1_2 = d2 * float((q4 >> 20) & 0x0Fu) - dm2;
    const float w0_3 = d1 * float((q4 >> 24) & 0x0Fu) - dm1;
    const float w1_3 = d2 * float((q4 >> 28) & 0x0Fu) - dm2;

    const int col_base = (bi << 8) + (g << 6) + l4;
#pragma unroll
    for (int t = 0; t < TK; ++t) {
      const int tok = (t < nt) ? (t0 + t) : t0;
      const float* xb = x + static_cast<std::size_t>(tok) * cols + col_base;
      const float4 xv0 = *reinterpret_cast<const float4*>(xb);
      const float4 xv1 = *reinterpret_cast<const float4*>(xb + 32);
      acc[t] += w0_0 * xv0.x + w0_1 * xv0.y + w0_2 * xv0.z + w0_3 * xv0.w +
                w1_0 * xv1.x + w1_1 * xv1.y + w1_2 * xv1.z + w1_3 * xv1.w;
    }
  }

#pragma unroll
  for (int t = 0; t < TK; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0 && t < nt) y[static_cast<std::size_t>(t0 + t) * rows + row] = s;
  }
}

template <int TK>
__global__ void k_gemv_fq4_256_f32_tile(const std::uint8_t* __restrict__ packed,
                                        const std::uint16_t* __restrict__ scale,
                                        const std::uint16_t* __restrict__ offset, const float* __restrict__ x,
                                        float* __restrict__ y, int rows, int cols, int m) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int t0 = blockIdx.y * TK;
  if (row >= rows || t0 >= m) return;
  const int nt = min(TK, m - t0);

  const int n_groups = cols >> 8;  // group_size == 256
  const std::uint8_t* p_row = packed + static_cast<std::size_t>(row) * (cols >> 1);
  const std::uint16_t* s_row = scale + static_cast<std::size_t>(row) * n_groups;
  const std::uint16_t* o_row = offset + static_cast<std::size_t>(row) * n_groups;

  float acc[TK];
#pragma unroll
  for (int t = 0; t < TK; ++t) acc[t] = 0.0f;

  for (int g = 0; g < n_groups; ++g) {
    const float sc = dev_f16_to_f32(s_row[g]);
    const float ov = dev_f16_to_f32(o_row[g]);
    // Coalesced 128-byte load: lane loads 4 packed bytes = 8 consecutive columns at (g*256 + lane*8).
    const std::uint32_t q4 = reinterpret_cast<const std::uint32_t*>(p_row + (g << 7))[lane];
    const float w0 = dev_bf16_round((float(q4 & 0x0Fu) + ov) * sc);
    const float w1 = dev_bf16_round((float((q4 >> 4) & 0x0Fu) + ov) * sc);
    const float w2 = dev_bf16_round((float((q4 >> 8) & 0x0Fu) + ov) * sc);
    const float w3 = dev_bf16_round((float((q4 >> 12) & 0x0Fu) + ov) * sc);
    const float w4 = dev_bf16_round((float((q4 >> 16) & 0x0Fu) + ov) * sc);
    const float w5 = dev_bf16_round((float((q4 >> 20) & 0x0Fu) + ov) * sc);
    const float w6 = dev_bf16_round((float((q4 >> 24) & 0x0Fu) + ov) * sc);
    const float w7 = dev_bf16_round((float((q4 >> 28) & 0x0Fu) + ov) * sc);

    const int col_base = (g << 8) + (lane << 3);
#pragma unroll
    for (int t = 0; t < TK; ++t) {
      const int tok = (t < nt) ? (t0 + t) : t0;
      const float* xb = x + static_cast<std::size_t>(tok) * cols + col_base;
      const float4 xv0 = *reinterpret_cast<const float4*>(xb);
      const float4 xv1 = *reinterpret_cast<const float4*>(xb + 4);
      acc[t] += w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w +
                w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w;
    }
  }

#pragma unroll
  for (int t = 0; t < TK; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0 && t < nt) y[static_cast<std::size_t>(t0 + t) * rows + row] = s;
  }
}

__global__ void k_gemv_fractional_q4_f32(const std::uint8_t* __restrict__ packed,
                                         const std::uint16_t* __restrict__ scale,
                                         const std::uint16_t* __restrict__ offset, const float* __restrict__ x,
                                         float* __restrict__ y, int rows, int cols, int group_size, bool is_fractional) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= rows) return;

  const int n_groups = cols / group_size;
  const std::uint8_t* p_row = packed + static_cast<std::size_t>(row) * (cols >> 1);
  const std::uint16_t* s_row = scale + static_cast<std::size_t>(row) * n_groups;
  const std::uint16_t* o_row = offset + static_cast<std::size_t>(row) * n_groups;
  const float* x_row = x + static_cast<std::size_t>(tok) * cols;

  float acc = 0.0f;
  const int pairs_per_group = group_size >> 1;
  for (int g = 0; g < n_groups; ++g) {
    const float sc = dev_f16_to_f32(s_row[g]);
    const float ov = dev_f16_to_f32(o_row[g]);
    const int base_col = g * group_size;
    const int base_byte = base_col >> 1;
    for (int k = lane; k < pairs_per_group; k += 32) {
      const std::uint8_t byte = p_row[base_byte + k];
      const float q0 = float(byte & 0x0Fu);
      const float q1 = float(byte >> 4);
      const float w0 = is_fractional ? dev_bf16_round((q0 + ov) * sc) : dev_bf16_round(q0 * sc + ov);
      const float w1 = is_fractional ? dev_bf16_round((q1 + ov) * sc) : dev_bf16_round(q1 * sc + ov);
      acc += w0 * x_row[base_col + 2 * k] + w1 * x_row[base_col + 2 * k + 1];
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(tok) * rows + row] = acc;
}

template <int TK>
__global__ void k_gemv_nvfp4_f32_tile(const std::uint8_t* __restrict__ packed, const std::uint8_t* __restrict__ scale,
                                      float global_scale, const float* __restrict__ x, float* __restrict__ y, int rows,
                                      int cols, int m) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int t0 = blockIdx.y * TK;
  if (row >= rows || t0 >= m) return;
  const int nt = min(TK, m - t0);

  const int n_groups = cols >> 4;  // gs = 16
  const std::uint8_t* p_row = packed + static_cast<std::size_t>(row) * (cols >> 1);
  const std::uint8_t* s_row = scale + static_cast<std::size_t>(row) * n_groups;

  float acc[TK];
#pragma unroll
  for (int t = 0; t < TK; ++t) acc[t] = 0.0f;

  for (int g = lane; g < n_groups; g += 32) {
    const float sc = dev_fp8_e4m3fn_to_f32(s_row[g]) * global_scale;
    const int c0 = g << 4;
    const uint2 q8 = reinterpret_cast<const uint2*>(p_row)[g];
    const float w0 = dev_e2m1(q8.x & 0x0Fu) * sc;
    const float w1 = dev_e2m1((q8.x >> 4) & 0x0Fu) * sc;
    const float w2 = dev_e2m1((q8.x >> 8) & 0x0Fu) * sc;
    const float w3 = dev_e2m1((q8.x >> 12) & 0x0Fu) * sc;
    const float w4 = dev_e2m1((q8.x >> 16) & 0x0Fu) * sc;
    const float w5 = dev_e2m1((q8.x >> 20) & 0x0Fu) * sc;
    const float w6 = dev_e2m1((q8.x >> 24) & 0x0Fu) * sc;
    const float w7 = dev_e2m1((q8.x >> 28) & 0x0Fu) * sc;
    const float w8 = dev_e2m1(q8.y & 0x0Fu) * sc;
    const float w9 = dev_e2m1((q8.y >> 4) & 0x0Fu) * sc;
    const float w10 = dev_e2m1((q8.y >> 8) & 0x0Fu) * sc;
    const float w11 = dev_e2m1((q8.y >> 12) & 0x0Fu) * sc;
    const float w12 = dev_e2m1((q8.y >> 16) & 0x0Fu) * sc;
    const float w13 = dev_e2m1((q8.y >> 20) & 0x0Fu) * sc;
    const float w14 = dev_e2m1((q8.y >> 24) & 0x0Fu) * sc;
    const float w15 = dev_e2m1((q8.y >> 28) & 0x0Fu) * sc;

#pragma unroll
    for (int t = 0; t < TK; ++t) {
      const int tok = (t < nt) ? (t0 + t) : t0;
      const float* xb = x + static_cast<std::size_t>(tok) * cols + c0;
      const float4 x0 = *reinterpret_cast<const float4*>(xb);
      const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
      const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
      const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
      acc[t] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w +
                w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w +
                w8 * x2.x + w9 * x2.y + w10 * x2.z + w11 * x2.w +
                w12 * x3.x + w13 * x3.y + w14 * x3.z + w15 * x3.w;
    }
  }

#pragma unroll
  for (int t = 0; t < TK; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0 && t < nt) y[static_cast<std::size_t>(t0 + t) * rows + row] = s;
  }
}

__global__ void k_gemv_q4_1_f32(const std::uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                int rows, int cols) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= rows) return;

  const int nb = cols >> 5;
  const std::uint8_t* row_ptr = w + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 20u;
  const float* x_row = x + static_cast<std::size_t>(tok) * cols;

  float acc = 0.0f;
  for (int bi = lane; bi < nb; bi += 32) {
    const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(bi) * 20u;
    const float d = dev_f16_to_f32(static_cast<std::uint16_t>(blk[0] | (blk[1] << 8)));
    const float m = dev_f16_to_f32(static_cast<std::uint16_t>(blk[2] | (blk[3] << 8)));
    const float* xb = x_row + (bi << 5);
    float b_acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const std::uint8_t qb = blk[4 + j];
      b_acc += (float(qb & 0x0Fu) * d + m) * xb[j] + (float(qb >> 4) * d + m) * xb[j + 16];
    }
    acc += b_acc;
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(tok) * rows + row] = acc;
}

__global__ void k_gemv_q8_0_f32(const std::uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                int rows, int cols) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= rows) return;

  const int nb = cols >> 5;
  const std::uint8_t* row_ptr = w + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 34u;
  const float* x_row = x + static_cast<std::size_t>(tok) * cols;

  float acc = 0.0f;
  for (int bi = 0; bi < nb; ++bi) {
    const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(bi) * 34u;
    const float d = dev_f16_to_f32(static_cast<std::uint16_t>(blk[0] | (blk[1] << 8)));
    const float q = float(static_cast<std::int8_t>(blk[2 + lane]));
    acc += (q * d) * x_row[(bi << 5) + lane];
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(tok) * rows + row] = acc;
}

__global__ void k_gemv_q6k_f32(const std::uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                               int rows, int cols) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= rows) return;

  const int nb = cols >> 8;
  const std::uint8_t* row_ptr = w + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 210u;
  const float* x_row = x + static_cast<std::size_t>(tok) * cols;

  float acc = 0.0f;
  for (int bi = 0; bi < nb; ++bi) {
    const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(bi) * 210u;
    const float d = dev_f16_to_f32(static_cast<std::uint16_t>(blk[208] | (blk[209] << 8)));
    for (int half = 0; half < 2; ++half) {
      const std::uint8_t* ql = blk + half * 64;
      const std::uint8_t* qh = blk + 128 + half * 32;
      const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(blk + 192 + half * 8);
      const float* xb = x_row + (bi << 8) + half * 128;
      const int is = lane >> 4;
      const int q1 = int((ql[lane] & 0x0Fu) | (((qh[lane] >> 0) & 3u) << 4)) - 32;
      const int q2 = int((ql[lane + 32] & 0x0Fu) | (((qh[lane] >> 2) & 3u) << 4)) - 32;
      const int q3 = int((ql[lane] >> 4) | (((qh[lane] >> 4) & 3u) << 4)) - 32;
      const int q4 = int((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3u) << 4)) - 32;
      acc += d * float(sc[is]) * float(q1) * xb[lane];
      acc += d * float(sc[is + 2]) * float(q2) * xb[lane + 32];
      acc += d * float(sc[is + 4]) * float(q3) * xb[lane + 64];
      acc += d * float(sc[is + 6]) * float(q4) * xb[lane + 96];
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(tok) * rows + row] = acc;
}

template <int TK>
__global__ void k_gemv_bf16_f32_tile(const std::uint16_t* __restrict__ w, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int cols, int m) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int t0 = blockIdx.y * TK;
  if (row >= rows || t0 >= m) return;
  const int nt = min(TK, m - t0);

  const std::uint16_t* wr = w + static_cast<std::size_t>(row) * cols;
  float acc[TK];
#pragma unroll
  for (int t = 0; t < TK; ++t) acc[t] = 0.0f;
  for (int c = lane; c < cols; c += 32) {
    const float wv = dev_bf16_to_f32(wr[c]);
#pragma unroll
    for (int t = 0; t < TK; ++t) {
      const int tok = (t < nt) ? (t0 + t) : t0;
      acc[t] += wv * x[static_cast<std::size_t>(tok) * cols + c];
    }
  }
#pragma unroll
  for (int t = 0; t < TK; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0 && t < nt) y[static_cast<std::size_t>(t0 + t) * rows + row] = s;
  }
}

__global__ void k_gemv_f16_f32(const std::uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                               int rows, int cols) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= rows) return;

  const std::uint16_t* wr = w + static_cast<std::size_t>(row) * cols;
  const float* xr = x + static_cast<std::size_t>(tok) * cols;
  float acc = 0.0f;
  for (int c = lane; c < cols; c += 32) acc += dev_f16_to_f32(wr[c]) * xr[c];
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(tok) * rows + row] = acc;
}

__global__ void k_gemv_f32_f32(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                               int rows, int cols) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= rows) return;

  const float* wr = w + static_cast<std::size_t>(row) * cols;
  const float* xr = x + static_cast<std::size_t>(tok) * cols;
  float acc = 0.0f;
  for (int c = lane; c < cols; c += 32) acc += wr[c] * xr[c];
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(tok) * rows + row] = acc;
}

__global__ void k_gemv_int8_sym32_f32(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ scale,
                                      const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= rows) return;

  const int ng = cols >> 5;
  const std::int8_t* wr = w + static_cast<std::size_t>(row) * cols;
  const std::uint16_t* sr = scale + static_cast<std::size_t>(row) * ng;
  const float* xr = x + static_cast<std::size_t>(tok) * cols;
  float acc = 0.0f;
  for (int g = 0; g < ng; ++g) {
    const float sc = dev_f16_to_f32(sr[g]);
    acc += dev_bf16_round(float(wr[(g << 5) + lane]) * sc) * xr[(g << 5) + lane];
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<std::size_t>(tok) * rows + row] = acc;
}

// ---- Embedding Gather + Weightless RMSNorm --------------------------------------------------------------------

__global__ void k_embed_gather_q4k(const std::uint8_t* __restrict__ emb, const std::int32_t* __restrict__ toks,
                                   float* __restrict__ out, int cols) {
  const int t = blockIdx.x;
  const int tok = toks[t];
  const int nb = cols >> 8;
  const std::uint8_t* row_ptr = emb + static_cast<std::size_t>(tok) * static_cast<std::size_t>(nb) * 144u;
  float* dst = out + static_cast<std::size_t>(t) * cols;

  for (int bi = threadIdx.x >> 5; bi < nb; bi += (blockDim.x >> 5)) {
    const int lane = threadIdx.x & 31;
    const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(bi) * 144u;
    const float d = dev_f16_to_f32(static_cast<std::uint16_t>(blk[0] | (blk[1] << 8)));
    const float dmin = dev_f16_to_f32(static_cast<std::uint16_t>(blk[2] | (blk[3] << 8)));
    const std::uint8_t* sc = blk + 4;
    const std::uint8_t* ql = blk + 16;
    for (int g = 0; g < 4; ++g) {
      std::uint8_t s1, m1, s2, m2;
      dev_scale_min_k4(2 * g, sc, s1, m1);
      dev_scale_min_k4(2 * g + 1, sc, s2, m2);
      const std::uint8_t qbyte = ql[g * 32 + lane];
      dst[(bi << 8) + g * 64 + lane] = (d * float(s1)) * float(qbyte & 0x0Fu) - (dmin * float(m1));
      dst[(bi << 8) + g * 64 + 32 + lane] = (d * float(s2)) * float(qbyte >> 4) - (dmin * float(m2));
    }
  }
}

__global__ void k_embed_gather_fq4(const std::uint8_t* __restrict__ packed, const std::uint16_t* __restrict__ scale,
                                   const std::uint16_t* __restrict__ offset, const std::int32_t* __restrict__ toks,
                                   float* __restrict__ out, int cols, int group_size) {
  const int t = blockIdx.x;
  const int tok = toks[t];
  const int ng = cols / group_size;
  const std::uint8_t* pr = packed + static_cast<std::size_t>(tok) * (cols >> 1);
  const std::uint16_t* sr = scale + static_cast<std::size_t>(tok) * ng;
  const std::uint16_t* or_ = offset + static_cast<std::size_t>(tok) * ng;
  float* dst = out + static_cast<std::size_t>(t) * cols;

  for (int p = threadIdx.x; p < (cols >> 1); p += blockDim.x) {
    const int c0 = p << 1;
    const int g = c0 / group_size;
    const float sc = dev_f16_to_f32(sr[g]);
    const float ov = dev_f16_to_f32(or_[g]);
    const std::uint8_t byte = pr[p];
    dst[c0] = dev_bf16_round((float(byte & 0x0Fu) + ov) * sc);
    dst[c0 + 1] = dev_bf16_round((float(byte >> 4) + ov) * sc);
  }
}

__global__ void k_embed_gather_nvfp4(const std::uint8_t* __restrict__ packed, const std::uint8_t* __restrict__ scale,
                                     float global_scale, const std::int32_t* __restrict__ toks, float* __restrict__ out,
                                     int cols) {
  const int t = blockIdx.x;
  const int tok = toks[t];
  const int ng = cols >> 4;
  const std::uint8_t* pr = packed + static_cast<std::size_t>(tok) * (cols >> 1);
  const std::uint8_t* sr = scale + static_cast<std::size_t>(tok) * ng;
  float* dst = out + static_cast<std::size_t>(t) * cols;

  for (int p = threadIdx.x; p < (cols >> 1); p += blockDim.x) {
    const int c0 = p << 1;
    const float sc = dev_fp8_e4m3fn_to_f32(sr[c0 >> 4]) * global_scale;
    const std::uint8_t byte = pr[p];
    dst[c0] = dev_e2m1(byte & 0x0Fu) * sc;
    dst[c0 + 1] = dev_e2m1(byte >> 4) * sc;
  }
}

__global__ void k_embed_gather_dense(const void* __restrict__ emb, int enc, const std::int32_t* __restrict__ toks,
                                     float* __restrict__ out, int cols) {
  const int t = blockIdx.x;
  const int tok = toks[t];
  float* dst = out + static_cast<std::size_t>(t) * cols;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const std::size_t idx = static_cast<std::size_t>(tok) * cols + c;
    if (enc == int(MatrixEncoding::BF16)) {
      dst[c] = dev_bf16_to_f32(static_cast<const std::uint16_t*>(emb)[idx]);
    } else if (enc == int(MatrixEncoding::F16)) {
      dst[c] = dev_f16_to_f32(static_cast<const std::uint16_t*>(emb)[idx]);
    } else {
      dst[c] = static_cast<const float*>(emb)[idx];
    }
  }
}

// ---- RMSNorm, Post-Norm Add, QK-Norm+RoPE, INT8 Act Quant -----------------------------------------------------

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int dim,
                          float eps, bool add_to_out) {
  const int row = blockIdx.x;
  const float* xr = x + static_cast<std::size_t>(row) * dim;
  float* yr = out + static_cast<std::size_t>(row) * dim;

  __shared__ float smem[32];
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = xr[i];
    ss += v * v;
  }
  ss = warp_sum(ss);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) smem[wid] = ss;
  __syncthreads();
  float total = 0.0f;
  if (wid == 0) {
    total = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    total = warp_sum(total);
    if (lane == 0) smem[0] = rsqrtf(total / float(dim) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float val = xr[i] * inv * (w ? w[i] : 1.0f);
    yr[i] = add_to_out ? (yr[i] + val) : val;
  }
}

__global__ void k_qk_norm_rope(float* __restrict__ q, float* __restrict__ k, const float* __restrict__ wq,
                               const float* __restrict__ wk, int pos0, int n_qh, int n_kvh, int head_dim, float eps,
                               float rope_theta, bool rope_interleaved) {
  const int tok = blockIdx.y;
  const int h = blockIdx.x;
  const int total_h = n_qh + n_kvh;
  if (h >= total_h) return;
  const bool is_q = (h < n_qh);
  float* vec = is_q ? (q + (static_cast<std::size_t>(tok) * n_qh + h) * head_dim)
                    : (k + (static_cast<std::size_t>(tok) * n_kvh + (h - n_qh)) * head_dim);
  const float* w = is_q ? wq : wk;

  const int lane = threadIdx.x;  // blockDim.x == 32
  float ss = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    const float v = vec[d];
    ss += v * v;
  }
  ss = warp_sum(ss);
  const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss / float(head_dim) + eps), 0);

  if (rope_theta <= 0.0f) {
    for (int d = lane; d < head_dim; d += 32) vec[d] = vec[d] * inv * (w ? w[d] : 1.0f);
    return;
  }
  const int half = head_dim >> 1;
  const int pos = pos0 + tok;
  for (int i = lane; i < half; i += 32) {
    const int idx0 = rope_interleaved ? (2 * i) : i;
    const int idx1 = rope_interleaved ? (2 * i + 1) : (i + half);
    const float x0 = vec[idx0] * inv * (w ? w[idx0] : 1.0f);
    const float x1 = vec[idx1] * inv * (w ? w[idx1] : 1.0f);
    const double freq = pow(double(rope_theta), -double(2 * i) / double(head_dim));
    const double ang = double(pos) * freq;
    const float c = static_cast<float>(cos(ang));
    const float s = static_cast<float>(sin(ang));
    vec[idx0] = x0 * c - x1 * s;
    vec[idx1] = x1 * c + x0 * s;
  }
}

__global__ void k_int8_act_quant(const float* __restrict__ in, float* __restrict__ out, int dim) {
  const int row = blockIdx.x;
  const float* xr = in + static_cast<std::size_t>(row) * dim;
  float* yr = out + static_cast<std::size_t>(row) * dim;

  __shared__ float smem[32];
  float mx = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) mx = fmaxf(mx, fabsf(xr[i]));
  mx = warp_max(mx);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) smem[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    v = warp_max(v);
    if (lane == 0) {
      const float sc = dev_f16_to_f32(dev_f32_to_f16(fmaxf(v / 127.0f, 0x1p-24f)));
      smem[0] = sc;
    }
  }
  __syncthreads();
  const float sc = smem[0];
  const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float q = fminf(127.0f, fmaxf(-127.0f, rintf(xr[i] * inv)));
    yr[i] = q * sc;
  }
}

// ---- Hybrid KV Store & SDPA Kernels (BF16 / FractionalQ4 gs=32 / Q4_1 gs=32) ----------------------------------

__global__ void k_kv_store_bf16(const float* __restrict__ k, const float* __restrict__ v,
                                std::uint16_t* __restrict__ kc, std::uint16_t* __restrict__ vc, int pos0,
                                int max_slots, int kv_dim, bool is_global) {
  const int t = blockIdx.y;
  const int pos = pos0 + t;
  const int slot = is_global ? pos : (pos % max_slots);
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kv_dim) return;
  kc[static_cast<std::size_t>(slot) * kv_dim + i] = dev_f32_to_bf16(k[static_cast<std::size_t>(t) * kv_dim + i]);
  vc[static_cast<std::size_t>(slot) * kv_dim + i] = dev_f32_to_bf16(v[static_cast<std::size_t>(t) * kv_dim + i]);
}

__global__ void k_kv_store_q4(const float* __restrict__ k, const float* __restrict__ v, std::uint8_t* __restrict__ kc,
                              std::uint8_t* __restrict__ vc, int pos0, int max_slots, int kv_dim, bool is_global,
                              bool is_fractional) {
  // 1 warp (32 lanes) encodes one 32-element group for K (blockIdx.z == 0) or V (blockIdx.z == 1).
  const int t = blockIdx.y;
  const int g = blockIdx.x;
  const int is_v = blockIdx.z;
  const int lane = threadIdx.x;
  const int nb = kv_dim >> 5;
  const int pos = pos0 + t;
  const int slot = is_global ? pos : (pos % max_slots);

  const float* src = (is_v ? v : k) + static_cast<std::size_t>(t) * kv_dim + (g << 5);
  std::uint8_t* dst = (is_v ? vc : kc) + (static_cast<std::size_t>(slot) * nb + g) * 20u;

  const float val = src[lane];
  float mn = val, mx = val;
  for (int off = 16; off > 0; off >>= 1) {
    mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
  }

  std::uint16_t h0 = 0, h1 = 0;
  int q = 0;
  if (is_fractional) {
    const float diff = mx - mn;
    const float span = (diff > 0.0f) ? diff : fabsf(mx);
    h0 = dev_f32_to_f16(fmaxf(span / 15.0f, 0x1p-24f));
    const float sc = fmaxf(dev_f16_to_f32(h0), 0x1p-24f);
    h1 = dev_f32_to_f16(mn / sc);
    const float off = dev_f16_to_f32(h1);
    q = max(0, min(15, __float2int_rn(val / sc - off)));
  } else {
    h0 = dev_f32_to_f16((mx - mn) / 15.0f);
    h1 = dev_f32_to_f16(mn);
    const float d = dev_f16_to_f32(h0);
    const float m = dev_f16_to_f32(h1);
    const float id = d > 0.0f ? (1.0f / d) : 0.0f;
    q = max(0, min(15, __float2int_rn((val - m) * id)));
  }

  if (lane == 0) {
    dst[0] = static_cast<std::uint8_t>(h0 & 0xFFu);
    dst[1] = static_cast<std::uint8_t>(h0 >> 8);
    dst[2] = static_cast<std::uint8_t>(h1 & 0xFFu);
    dst[3] = static_cast<std::uint8_t>(h1 >> 8);
  }
  if (is_fractional) {
    // Low nibble = even element (2*j), high nibble = odd element (2*j + 1)
    const int partner = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
    if ((lane & 1) == 0) dst[4 + (lane >> 1)] = static_cast<std::uint8_t>(q | (partner << 4));
  } else {
    // GGML Q4_1: low nibble = lane j in [0..15], high nibble = lane j + 16
    const int hi = __shfl_xor_sync(0xFFFFFFFFu, q, 16);
    if (lane < 16) dst[4 + lane] = static_cast<std::uint8_t>(q | (hi << 4));
  }
}

__device__ __forceinline__ float dev_load_kv_elem(const void* cache, int slot, int kv_dim, int kvh, int head_dim, int d,
                                                  int storage_kind) {
  if (storage_kind == 0) {
    const auto* c16 = static_cast<const std::uint16_t*>(cache);
    return dev_bf16_to_f32(c16[static_cast<std::size_t>(slot) * kv_dim + kvh * head_dim + d]);
  }
  const int nb = kv_dim >> 5;
  const int flat = kvh * head_dim + d;
  const int g = flat >> 5;
  const int j = flat & 31;
  const std::uint8_t* blk = static_cast<const std::uint8_t*>(cache) + (static_cast<std::size_t>(slot) * nb + g) * 20u;
  const float s0 = dev_f16_to_f32(static_cast<std::uint16_t>(blk[0] | (blk[1] << 8)));
  const float s1 = dev_f16_to_f32(static_cast<std::uint16_t>(blk[2] | (blk[3] << 8)));
  if (storage_kind == 1) {
    const std::uint8_t byte = blk[4 + (j >> 1)];
    const int q = (j & 1) ? (byte >> 4) : (byte & 0x0Fu);
    return (float(q) + s1) * s0;
  }
  // Q4_1
  const std::uint8_t byte = blk[4 + (j & 15)];
  const int q = (j >= 16) ? (byte >> 4) : (byte & 0x0Fu);
  return float(q) * s0 + s1;
}

__global__ void k_sdpa_hybrid(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
                              float* __restrict__ out, int pos0, int max_slots, int sliding_window, bool is_global,
                              int n_qh, int n_kvh, int head_dim, int storage_kind) {
  // 1 warp (32 lanes) per (tok, qh); head_dim <= 256 (for Muse-Glimmer head_dim == 128 => 4 elems/lane).
  const int qh = blockIdx.x;
  const int tok = blockIdx.y;
  const int lane = threadIdx.x;
  if (qh >= n_qh) return;

  const int gqa = n_qh / n_kvh;
  const int kvh = qh / gqa;
  const int kv_dim = n_kvh * head_dim;
  const int pos = pos0 + tok;
  const int min_p = is_global ? 0 : max(0, pos - sliding_window + 1);
  const float kq_scale = rsqrtf(float(head_dim));

  const float* qp = q + (static_cast<std::size_t>(tok) * n_qh + qh) * head_dim;
  float q_reg[8];
  float acc[8];
  const int n_iter = (head_dim + 31) >> 5;
  for (int it = 0; it < n_iter; ++it) {
    const int d = lane + it * 32;
    q_reg[it] = (d < head_dim) ? qp[d] : 0.0f;
    acc[it] = 0.0f;
  }

  float m_val = -1e30f;
  float l_val = 0.0f;
  for (int p = min_p; p <= pos; ++p) {
    const int slot = is_global ? p : (p % max_slots);
    float dot = 0.0f;
    for (int it = 0; it < n_iter; ++it) {
      const int d = lane + it * 32;
      if (d < head_dim) dot += q_reg[it] * dev_load_kv_elem(kc, slot, kv_dim, kvh, head_dim, d, storage_kind);
    }
    dot = warp_sum(dot) * kq_scale;
    const float s = __shfl_sync(0xFFFFFFFFu, dot, 0);
    const float m_new = fmaxf(m_val, s);
    const float alpha = expf(m_val - m_new);
    const float beta = expf(s - m_new);
    l_val = l_val * alpha + beta;
    for (int it = 0; it < n_iter; ++it) {
      const int d = lane + it * 32;
      if (d < head_dim) {
        const float vv = dev_load_kv_elem(vc, slot, kv_dim, kvh, head_dim, d, storage_kind);
        acc[it] = acc[it] * alpha + beta * vv;
      }
    }
    m_val = m_new;
  }

  const float inv_l = 1.0f / fmaxf(l_val, 1e-30f);
  float* op = out + (static_cast<std::size_t>(tok) * n_qh + qh) * head_dim;
  for (int it = 0; it < n_iter; ++it) {
    const int d = lane + it * 32;
    if (d < head_dim) op[d] = acc[it] * inv_l;
  }
}

// ---- Elementwise Ops, Softcap, Argmax, DFlash-2 Conv & Non-Causal SDPA, LoRA ----------------------------------

__global__ void k_attn_sigmoid_gate(float* __restrict__ attn_out, const float* __restrict__ gate, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) attn_out[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

__global__ void k_swiglu(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}

__global__ void k_logit_softcap(float* __restrict__ logits, int n, float mult, float cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = logits[i] * mult;
    if (cap > 0.0f) v = cap * tanhf(v / cap);
    logits[i] = v;
  }
}

__global__ void k_argmax(const float* __restrict__ logits, std::int32_t* __restrict__ out_ids, int vocab_size) {
  const int row = blockIdx.x;
  const float* xr = logits + static_cast<std::size_t>(row) * vocab_size;

  __shared__ float s_val[32];
  __shared__ int s_idx[32];

  float best_v = -1e38f;
  int best_i = 0;
  for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
    const float v = xr[i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
    const int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    s_val[wid] = best_v;
    s_idx[wid] = best_i;
  }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    best_v = (lane < nw) ? s_val[lane] : -1e38f;
    best_i = (lane < nw) ? s_idx[lane] : vocab_size;
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
      const int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) out_ids[row] = best_i;
  }
}

__global__ void k_topk_f32(const float* __restrict__ logits, std::int32_t* __restrict__ out_ids,
                           float* __restrict__ out_vals, int vocab_size, int k) {
  const int row = blockIdx.x;
  const float* xr = logits + static_cast<std::size_t>(row) * vocab_size;

  __shared__ int s_picked[32];
  __shared__ float s_val[32];
  __shared__ int s_idx[32];

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nw = blockDim.x >> 5;

  for (int step = 0; step < k; ++step) {
    float best_v = -1e38f;
    int best_i = vocab_size;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
      bool skip = false;
      for (int p = 0; p < step; ++p) {
        if (s_picked[p] == i) {
          skip = true;
          break;
        }
      }
      if (skip) continue;
      const float v = xr[i];
      if (v > best_v || (v == best_v && i < best_i)) {
        best_v = v;
        best_i = i;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
      const int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_val[wid] = best_v;
      s_idx[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
      best_v = (lane < nw) ? s_val[lane] : -1e38f;
      best_i = (lane < nw) ? s_idx[lane] : vocab_size;
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        s_picked[step] = best_i;
        out_ids[static_cast<std::size_t>(row) * k + step] = best_i;
        out_vals[static_cast<std::size_t>(row) * k + step] = best_v;
      }
    }
    __syncthreads();
  }
}

__global__ void k_dflash2_conv(const float* __restrict__ hidden, const float* __restrict__ dynamic,
                               const float* __restrict__ base, float* __restrict__ out, int block_size, int hidden_size,
                               int kernel_size, int group_size, int side) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int pos = blockIdx.y;
  if (c >= hidden_size || pos >= block_size) return;

  const int n_groups = hidden_size / group_size;
  const int g = c / group_size;
  const int proj_stride = 2 * kernel_size * n_groups;
  const int dyn_side_off = side * kernel_size * n_groups;
  const int base_side_off = side * kernel_size * hidden_size;
  const int n_taps = min(kernel_size, block_size);

  float acc = 0.0f;
  for (int tap = 0; tap < n_taps; ++tap) {
    if (pos < tap) continue;
    const float coeff = dynamic[static_cast<std::size_t>(pos) * proj_stride + dyn_side_off + tap * n_groups + g];
    const float bw = base[base_side_off + tap * hidden_size + c];
    acc += (coeff + bw) * hidden[static_cast<std::size_t>(pos - tap) * hidden_size + c];
  }
  out[static_cast<std::size_t>(pos) * hidden_size + c] = acc;
}

__global__ void k_dflash2_sdpa(const float* __restrict__ q, const float* __restrict__ k_blk,
                               const float* __restrict__ v_blk, const std::uint16_t* __restrict__ k_ctx,
                               const std::uint16_t* __restrict__ v_ctx, float* __restrict__ out, int block_size,
                               int ctx_count, int ctx_start_slot, int ctx_max_slots, int n_qh, int n_kvh,
                               int head_dim) {
  const int qh = blockIdx.x;
  const int b = blockIdx.y;
  const int lane = threadIdx.x;
  if (qh >= n_qh || b >= block_size) return;

  const int gqa = n_qh / n_kvh;
  const int kvh = qh / gqa;
  const int kv_dim = n_kvh * head_dim;
  const float kq_scale = rsqrtf(float(head_dim));

  const float* qp = q + (static_cast<std::size_t>(b) * n_qh + qh) * head_dim;
  float q_reg[8];
  float acc[8];
  const int n_iter = (head_dim + 31) >> 5;
  for (int it = 0; it < n_iter; ++it) {
    const int d = lane + it * 32;
    q_reg[it] = (d < head_dim) ? qp[d] : 0.0f;
    acc[it] = 0.0f;
  }

  float m_val = -1e30f;
  float l_val = 0.0f;
  const int n_tot = ctx_count + block_size;
  for (int idx = 0; idx < n_tot; ++idx) {
    float dot = 0.0f;
    if (idx < ctx_count) {
      const int slot = (ctx_start_slot + idx) % ctx_max_slots;
      const std::uint16_t* kp = k_ctx + static_cast<std::size_t>(slot) * kv_dim + kvh * head_dim;
      for (int it = 0; it < n_iter; ++it) {
        const int d = lane + it * 32;
        if (d < head_dim) dot += q_reg[it] * dev_bf16_to_f32(kp[d]);
      }
    } else {
      const float* kp = k_blk + (static_cast<std::size_t>(idx - ctx_count) * n_kvh + kvh) * head_dim;
      for (int it = 0; it < n_iter; ++it) {
        const int d = lane + it * 32;
        if (d < head_dim) dot += q_reg[it] * kp[d];
      }
    }
    dot = warp_sum(dot) * kq_scale;
    const float s = __shfl_sync(0xFFFFFFFFu, dot, 0);
    const float m_new = fmaxf(m_val, s);
    const float alpha = expf(m_val - m_new);
    const float beta = expf(s - m_new);
    l_val = l_val * alpha + beta;
    if (idx < ctx_count) {
      const int slot = (ctx_start_slot + idx) % ctx_max_slots;
      const std::uint16_t* vp = v_ctx + static_cast<std::size_t>(slot) * kv_dim + kvh * head_dim;
      for (int it = 0; it < n_iter; ++it) {
        const int d = lane + it * 32;
        if (d < head_dim) acc[it] = acc[it] * alpha + beta * dev_bf16_to_f32(vp[d]);
      }
    } else {
      const float* vp = v_blk + (static_cast<std::size_t>(idx - ctx_count) * n_kvh + kvh) * head_dim;
      for (int it = 0; it < n_iter; ++it) {
        const int d = lane + it * 32;
        if (d < head_dim) acc[it] = acc[it] * alpha + beta * vp[d];
      }
    }
    m_val = m_new;
  }

  const float inv_l = 1.0f / fmaxf(l_val, 1e-30f);
  float* op = out + (static_cast<std::size_t>(b) * n_qh + qh) * head_dim;
  for (int it = 0; it < n_iter; ++it) {
    const int d = lane + it * 32;
    if (d < head_dim) op[d] = acc[it] * inv_l;
  }
}

__global__ void k_lora_stage1(const float* __restrict__ x, const float* __restrict__ a, float* __restrict__ mid,
                              int in_dim, int rank) {
  const int r = blockIdx.x;
  const int tok = blockIdx.y;
  const int lane = threadIdx.x;
  const float* xr = x + static_cast<std::size_t>(tok) * in_dim;
  const float* ar = a + static_cast<std::size_t>(r) * in_dim;
  float acc = 0.0f;
  for (int c = lane; c < in_dim; c += 32) acc += xr[c] * ar[c];
  acc = warp_sum(acc);
  if (lane == 0) mid[static_cast<std::size_t>(tok) * rank + r] = acc;
}

__global__ void k_lora_stage2(const float* __restrict__ mid, const float* __restrict__ b, float* __restrict__ y,
                              int rank, int out_dim, float scale) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  const int tok = blockIdx.y;
  if (o >= out_dim) return;
  const float* mr = mid + static_cast<std::size_t>(tok) * rank;
  const float* br = b + static_cast<std::size_t>(o) * rank;
  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) acc += mr[r] * br[r];
  y[static_cast<std::size_t>(tok) * out_dim + o] += acc * scale;
}

}  // namespace

void DeviceMatrix::free_device() noexcept {
  if (d_primary) cudaFree(d_primary);
  if (d_scale) cudaFree(d_scale);
  if (d_offset) cudaFree(d_offset);
  d_primary = d_scale = d_offset = nullptr;
  bytes = 0;
}

DeviceMatrix upload_matrix_to_device(const QuantMatrixView& src, cudaStream_t stream) {
  if (!src.valid()) throw std::invalid_argument("upload_matrix_to_device: invalid QuantMatrixView");
  DeviceMatrix dm;
  dm.encoding = src.encoding;
  dm.ggml_type = src.ggml_type;
  dm.rows = src.rows;
  dm.cols = src.cols;
  dm.group_size = src.group_size;

  auto alloc_copy = [&](const void* host_ptr, std::size_t nbytes, void*& dst) {
    cuda_check(cudaMalloc(&dst, nbytes), "cudaMalloc matrix");
    cuda_check(cudaMemcpyAsync(dst, host_ptr, nbytes, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync matrix");
    dm.bytes += nbytes;
  };
  auto upload_ref = [&](const std::vector<std::byte>& owned, const ingine::SafetensorsRef& ref, void*& dst) {
    if (!owned.empty()) {
      alloc_copy(owned.data(), owned.size(), dst);
      return;
    }
    if (const std::byte* mapped = ref.file->tensor_mapped_ptr(*ref.tensor)) {
      alloc_copy(mapped, ref.tensor->bytes, dst);
      return;
    }
    std::vector<std::byte> tmp(ref.tensor->bytes);
    ref.file->read(*ref.tensor, tmp.data());
    alloc_copy(tmp.data(), tmp.size(), dst);
    cuda_check(cudaStreamSynchronize(stream), "sync staging upload");
  };

  try {
    if (src.encoding == MatrixEncoding::GgufRaw) {
      const void* hp = src.raw_ptr ? static_cast<const void*>(src.raw_ptr) : static_cast<const void*>(src.owned_primary.data());
      const std::size_t nb = src.raw_ptr ? static_cast<std::size_t>(src.raw_bytes) : src.owned_primary.size();
      alloc_copy(hp, nb, dm.d_primary);
    } else if (src.encoding == MatrixEncoding::F32 || src.encoding == MatrixEncoding::BF16 ||
               src.encoding == MatrixEncoding::F16) {
      upload_ref(src.owned_primary, src.st_primary, dm.d_primary);
    } else if (src.encoding == MatrixEncoding::FractionalQ4 || src.encoding == MatrixEncoding::Int4Affine32) {
      upload_ref(src.owned_primary, src.st_primary, dm.d_primary);
      upload_ref(src.owned_scale, src.st_scale, dm.d_scale);
      upload_ref(src.owned_offset, src.st_offset, dm.d_offset);
    } else if (src.encoding == MatrixEncoding::Int8Sym32) {
      upload_ref(src.owned_primary, src.st_primary, dm.d_primary);
      upload_ref(src.owned_scale, src.st_scale, dm.d_scale);
    } else if (src.encoding == MatrixEncoding::Nvfp4) {
      upload_ref(src.owned_primary, src.st_primary, dm.d_primary);
      upload_ref(src.owned_scale, src.st_scale, dm.d_scale);
      if (!src.owned_offset.empty() && src.owned_offset.size() >= 4u) {
        std::memcpy(&dm.global_scale, src.owned_offset.data(), 4u);
      } else if (src.st_offset) {
        std::vector<std::byte> s2(src.st_offset.tensor->bytes);
        src.st_offset.file->read(*src.st_offset.tensor, s2.data());
        if (s2.size() >= 4u) std::memcpy(&dm.global_scale, s2.data(), 4u);
      }
    } else {
      throw std::runtime_error("upload_matrix_to_device: unsupported encoding");
    }
  } catch (...) {
    dm.free_device();
    throw;
  }
  return dm;
}

void launch_muse_matmul_f32(const DeviceMatrix& w, const float* d_x, float* d_y, int m, cudaStream_t stream) {
  if (m <= 0) return;
  const int grid_x = (w.rows + 3) / 4;
  const int grid_x8 = (w.rows + 7) / 8;
  const dim3 grid(grid_x, m, 1);
  constexpr int kThreads = 128;   // 4 warps/block
  constexpr int kThreads8 = 256;  // 8 warps/block (shared-memory tiled)

  auto dispatch_q4k = [&]() {
    const auto* wp = static_cast<const std::uint8_t*>(w.d_primary);
    if (m >= 12) {
      k_gemv_q4k_f32_smem<16><<<dim3(grid_x8, (m + 15) / 16, 1), kThreads8, 0, stream>>>(wp, d_x, d_y, w.rows, w.cols, m);
    } else if (m >= 5) {
      k_gemv_q4k_f32_smem<8><<<dim3(grid_x8, (m + 7) / 8, 1), kThreads8, 0, stream>>>(wp, d_x, d_y, w.rows, w.cols, m);
    } else if (m >= 2) {
      k_gemv_q4k_f32_smem<4><<<dim3(grid_x8, (m + 3) / 4, 1), kThreads8, 0, stream>>>(wp, d_x, d_y, w.rows, w.cols, m);
    } else {
      k_gemv_q4k_f32_tile<1><<<dim3(grid_x, m, 1), kThreads, 0, stream>>>(wp, d_x, d_y, w.rows, w.cols, m);
    }
  };
  auto dispatch_fq4_256 = [&]() {
    const auto* wp = static_cast<const std::uint8_t*>(w.d_primary);
    const auto* ws = static_cast<const std::uint16_t*>(w.d_scale);
    const auto* wo = static_cast<const std::uint16_t*>(w.d_offset);
    if (m >= 12) {
      k_gemv_fq4_256_f32_smem<16><<<dim3(grid_x8, (m + 15) / 16, 1), kThreads8, 0, stream>>>(wp, ws, wo, d_x, d_y, w.rows, w.cols, m);
    } else if (m >= 5) {
      k_gemv_fq4_256_f32_smem<8><<<dim3(grid_x8, (m + 7) / 8, 1), kThreads8, 0, stream>>>(wp, ws, wo, d_x, d_y, w.rows, w.cols, m);
    } else if (m >= 2) {
      k_gemv_fq4_256_f32_smem<4><<<dim3(grid_x8, (m + 3) / 4, 1), kThreads8, 0, stream>>>(wp, ws, wo, d_x, d_y, w.rows, w.cols, m);
    } else {
      k_gemv_fq4_256_f32_tile<1><<<dim3(grid_x, m, 1), kThreads, 0, stream>>>(wp, ws, wo, d_x, d_y, w.rows, w.cols, m);
    }
  };
  auto dispatch_nvfp4 = [&]() {
    const auto* wp = static_cast<const std::uint8_t*>(w.d_primary);
    const auto* ws = static_cast<const std::uint8_t*>(w.d_scale);
    if ((w.cols & 255) == 0) {
      if (m >= 12) {
        k_gemv_nvfp4_256_f32_smem<16><<<dim3(grid_x8, (m + 15) / 16, 1), kThreads8, 0, stream>>>(wp, ws, w.global_scale, d_x, d_y, w.rows, w.cols, m);
      } else if (m >= 5) {
        k_gemv_nvfp4_256_f32_smem<8><<<dim3(grid_x8, (m + 7) / 8, 1), kThreads8, 0, stream>>>(wp, ws, w.global_scale, d_x, d_y, w.rows, w.cols, m);
      } else if (m >= 2) {
        k_gemv_nvfp4_256_f32_smem<4><<<dim3(grid_x8, (m + 3) / 4, 1), kThreads8, 0, stream>>>(wp, ws, w.global_scale, d_x, d_y, w.rows, w.cols, m);
      } else {
        k_gemv_nvfp4_256_f32_1<<<dim3(grid_x, m, 1), kThreads, 0, stream>>>(wp, ws, w.global_scale, d_x, d_y, w.rows, w.cols);
      }
    } else if (m >= 8) {
      k_gemv_nvfp4_f32_tile<8><<<dim3(grid_x, (m + 7) / 8, 1), kThreads, 0, stream>>>(wp, ws, w.global_scale, d_x, d_y, w.rows, w.cols, m);
    } else if (m >= 4) {
      k_gemv_nvfp4_f32_tile<4><<<dim3(grid_x, (m + 3) / 4, 1), kThreads, 0, stream>>>(wp, ws, w.global_scale, d_x, d_y, w.rows, w.cols, m);
    } else {
      k_gemv_nvfp4_f32_tile<1><<<dim3(grid_x, m, 1), kThreads, 0, stream>>>(wp, ws, w.global_scale, d_x, d_y, w.rows, w.cols, m);
    }
  };
  auto dispatch_bf16 = [&]() {
    const auto* wp = static_cast<const std::uint16_t*>(w.d_primary);
    if (m >= 8) {
      k_gemv_bf16_f32_tile<8><<<dim3(grid_x, (m + 7) / 8, 1), kThreads, 0, stream>>>(wp, d_x, d_y, w.rows, w.cols, m);
    } else if (m >= 4) {
      k_gemv_bf16_f32_tile<4><<<dim3(grid_x, (m + 3) / 4, 1), kThreads, 0, stream>>>(wp, d_x, d_y, w.rows, w.cols, m);
    } else {
      k_gemv_bf16_f32_tile<1><<<dim3(grid_x, m, 1), kThreads, 0, stream>>>(wp, d_x, d_y, w.rows, w.cols, m);
    }
  };

  if (w.encoding == MatrixEncoding::GgufRaw) {
    switch (w.ggml_type) {
      case ingine::GgmlType::Q4_K:
        dispatch_q4k();
        break;
      case ingine::GgmlType::Q4_1:
        k_gemv_q4_1_f32<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(w.d_primary), d_x, d_y, w.rows, w.cols);
        break;
      case ingine::GgmlType::Q8_0:
        k_gemv_q8_0_f32<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(w.d_primary), d_x, d_y, w.rows, w.cols);
        break;
      case ingine::GgmlType::Q6_K:
        k_gemv_q6k_f32<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(w.d_primary), d_x, d_y, w.rows, w.cols);
        break;
      case ingine::GgmlType::BF16:
        dispatch_bf16();
        break;
      case ingine::GgmlType::F16:
        k_gemv_f16_f32<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint16_t*>(w.d_primary), d_x, d_y, w.rows, w.cols);
        break;
      case ingine::GgmlType::F32:
        k_gemv_f32_f32<<<grid, kThreads, 0, stream>>>(static_cast<const float*>(w.d_primary), d_x, d_y, w.rows, w.cols);
        break;
      default:
        throw std::runtime_error(std::string("launch_muse_matmul_f32: unsupported GGUF type ") +
                                 ingine::ggml_type_name(w.ggml_type));
    }
  } else if (w.encoding == MatrixEncoding::FractionalQ4 && w.group_size == 256 && (w.cols & 255) == 0) {
    dispatch_fq4_256();
  } else if (w.encoding == MatrixEncoding::FractionalQ4 || w.encoding == MatrixEncoding::Int4Affine32) {
    k_gemv_fractional_q4_f32<<<grid, kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(w.d_primary), static_cast<const std::uint16_t*>(w.d_scale),
        static_cast<const std::uint16_t*>(w.d_offset), d_x, d_y, w.rows, w.cols, w.group_size,
        w.encoding == MatrixEncoding::FractionalQ4);
  } else if (w.encoding == MatrixEncoding::Nvfp4) {
    dispatch_nvfp4();
  } else if (w.encoding == MatrixEncoding::Int8Sym32) {
    k_gemv_int8_sym32_f32<<<grid, kThreads, 0, stream>>>(static_cast<const std::int8_t*>(w.d_primary),
                                                         static_cast<const std::uint16_t*>(w.d_scale), d_x, d_y, w.rows,
                                                         w.cols);
  } else if (w.encoding == MatrixEncoding::BF16) {
    dispatch_bf16();
  } else if (w.encoding == MatrixEncoding::F16) {
    k_gemv_f16_f32<<<grid, kThreads, 0, stream>>>(static_cast<const std::uint16_t*>(w.d_primary), d_x, d_y, w.rows, w.cols);
  } else if (w.encoding == MatrixEncoding::F32) {
    k_gemv_f32_f32<<<grid, kThreads, 0, stream>>>(static_cast<const float*>(w.d_primary), d_x, d_y, w.rows, w.cols);
  } else {
    throw std::runtime_error("launch_muse_matmul_f32: unsupported MatrixEncoding");
  }
  cuda_check(cudaGetLastError(), "launch_muse_matmul_f32");
}

void launch_muse_embed_rmsnorm(const DeviceMatrix& emb, const std::int32_t* d_tokens, float* d_out, int m, float eps,
                               cudaStream_t stream) {
  if (m <= 0) return;
  if (emb.encoding == MatrixEncoding::GgufRaw && emb.ggml_type == ingine::GgmlType::Q4_K) {
    k_embed_gather_q4k<<<m, 256, 0, stream>>>(static_cast<const std::uint8_t*>(emb.d_primary), d_tokens, d_out, emb.cols);
  } else if (emb.encoding == MatrixEncoding::FractionalQ4) {
    k_embed_gather_fq4<<<m, 256, 0, stream>>>(static_cast<const std::uint8_t*>(emb.d_primary),
                                              static_cast<const std::uint16_t*>(emb.d_scale),
                                              static_cast<const std::uint16_t*>(emb.d_offset), d_tokens, d_out,
                                              emb.cols, emb.group_size);
  } else if (emb.encoding == MatrixEncoding::Nvfp4) {
    k_embed_gather_nvfp4<<<m, 256, 0, stream>>>(static_cast<const std::uint8_t*>(emb.d_primary),
                                                static_cast<const std::uint8_t*>(emb.d_scale), emb.global_scale,
                                                d_tokens, d_out, emb.cols);
  } else {
    int enc_i = int(emb.encoding);
    if (emb.encoding == MatrixEncoding::GgufRaw) {
      if (emb.ggml_type == ingine::GgmlType::BF16) enc_i = int(MatrixEncoding::BF16);
      else if (emb.ggml_type == ingine::GgmlType::F16) enc_i = int(MatrixEncoding::F16);
      else if (emb.ggml_type == ingine::GgmlType::F32) enc_i = int(MatrixEncoding::F32);
      else throw std::runtime_error("launch_muse_embed_rmsnorm: unsupported GGUF embed type");
    }
    k_embed_gather_dense<<<m, 256, 0, stream>>>(emb.d_primary, enc_i, d_tokens, d_out, emb.cols);
  }
  cuda_check(cudaGetLastError(), "k_embed_gather");
  if (eps > 0.0f) {
    k_rmsnorm<<<m, 256, 0, stream>>>(d_out, nullptr, d_out, emb.cols, eps, false);
    cuda_check(cudaGetLastError(), "k_embed_rmsnorm");
  }
}

void launch_muse_rmsnorm(const float* d_x, const float* d_w, float* d_out, int m, int dim, float eps,
                         cudaStream_t stream) {
  if (m <= 0) return;
  k_rmsnorm<<<m, 256, 0, stream>>>(d_x, d_w, d_out, dim, eps, false);
  cuda_check(cudaGetLastError(), "k_rmsnorm");
}

void launch_muse_post_rmsnorm_add(const float* d_x, const float* d_w, float* d_residual, int m, int dim, float post_eps,
                                  cudaStream_t stream) {
  if (m <= 0) return;
  k_rmsnorm<<<m, 256, 0, stream>>>(d_x, d_w, d_residual, dim, post_eps, true);
  cuda_check(cudaGetLastError(), "k_post_rmsnorm_add");
}

void launch_muse_qk_norm_rope(float* d_q, float* d_k, const float* d_wq, const float* d_wk, int m, int pos0, int n_qh,
                              int n_kvh, int head_dim, float eps, float rope_theta, bool rope_interleaved,
                              cudaStream_t stream) {
  if (m <= 0) return;
  const dim3 grid(n_qh + n_kvh, m, 1);
  k_qk_norm_rope<<<grid, 32, 0, stream>>>(d_q, d_k, d_wq, d_wk, pos0, n_qh, n_kvh, head_dim, eps, rope_theta,
                                          rope_interleaved);
  cuda_check(cudaGetLastError(), "k_qk_norm_rope");
}

void launch_muse_int8_act_quant(const float* d_in, float* d_out, int m, int dim, cudaStream_t stream) {
  if (m <= 0) return;
  k_int8_act_quant<<<m, 256, 0, stream>>>(d_in, d_out, dim);
  cuda_check(cudaGetLastError(), "k_int8_act_quant");
}

void launch_muse_kv_store(const float* d_k, const float* d_v, void* d_k_cache, void* d_v_cache, int m, int pos0,
                          int max_slots, int kv_dim, bool is_global, int storage_kind, cudaStream_t stream) {
  if (m <= 0) return;
  if (storage_kind == 0) {
    const dim3 grid((kv_dim + 255) / 256, m, 1);
    k_kv_store_bf16<<<grid, 256, 0, stream>>>(d_k, d_v, static_cast<std::uint16_t*>(d_k_cache),
                                              static_cast<std::uint16_t*>(d_v_cache), pos0, max_slots, kv_dim,
                                              is_global);
  } else {
    const dim3 grid(kv_dim / 32, m, 2);
    k_kv_store_q4<<<grid, 32, 0, stream>>>(d_k, d_v, static_cast<std::uint8_t*>(d_k_cache),
                                           static_cast<std::uint8_t*>(d_v_cache), pos0, max_slots, kv_dim, is_global,
                                           storage_kind == 1);
  }
  cuda_check(cudaGetLastError(), "launch_muse_kv_store");
}

void launch_muse_sdpa_hybrid(const float* d_q, const void* d_k_cache, const void* d_v_cache, float* d_out, int m,
                             int pos0, int max_slots, int sliding_window, bool is_global, int n_qh, int n_kvh,
                             int head_dim, int storage_kind, cudaStream_t stream) {
  if (m <= 0) return;
  const dim3 grid(n_qh, m, 1);
  k_sdpa_hybrid<<<grid, 32, 0, stream>>>(d_q, d_k_cache, d_v_cache, d_out, pos0, max_slots, sliding_window, is_global,
                                         n_qh, n_kvh, head_dim, storage_kind);
  cuda_check(cudaGetLastError(), "launch_muse_sdpa_hybrid");
}

void launch_muse_attn_sigmoid_gate(float* d_attn_out, const float* d_gate, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_attn_sigmoid_gate<<<(total_elems + 255) / 256, 256, 0, stream>>>(d_attn_out, d_gate, total_elems);
  cuda_check(cudaGetLastError(), "k_attn_sigmoid_gate");
}

void launch_muse_swiglu(const float* d_gate, const float* d_up, float* d_out, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_swiglu<<<(total_elems + 255) / 256, 256, 0, stream>>>(d_gate, d_up, d_out, total_elems);
  cuda_check(cudaGetLastError(), "k_swiglu");
}

void launch_muse_logit_softcap(float* d_logits, int total_elems, float output_multiplier, float softcap,
                               cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_logit_softcap<<<(total_elems + 255) / 256, 256, 0, stream>>>(d_logits, total_elems, output_multiplier, softcap);
  cuda_check(cudaGetLastError(), "k_logit_softcap");
}

void launch_muse_argmax(const float* d_logits, std::int32_t* d_out_ids, int m, int vocab_size, cudaStream_t stream) {
  if (m <= 0) return;
  k_argmax<<<m, 256, 0, stream>>>(d_logits, d_out_ids, vocab_size);
  cuda_check(cudaGetLastError(), "k_argmax");
}

void launch_muse_topk(const float* d_logits, std::int32_t* d_out_ids, float* d_out_vals, int m, int vocab_size, int k,
                      cudaStream_t stream) {
  if (m <= 0 || k <= 0) return;
  const int kc = std::min(k, std::min(32, vocab_size));
  k_topk_f32<<<m, 256, 0, stream>>>(d_logits, d_out_ids, d_out_vals, vocab_size, kc);
  cuda_check(cudaGetLastError(), "k_topk_f32");
}

void launch_dflash2_conv(const float* d_hidden, const float* d_dynamic, const float* d_base, float* d_out,
                         int block_size, int hidden_size, int kernel_size, int group_size, int side,
                         cudaStream_t stream) {
  if (block_size <= 0) return;
  const dim3 grid((hidden_size + 255) / 256, block_size, 1);
  k_dflash2_conv<<<grid, 256, 0, stream>>>(d_hidden, d_dynamic, d_base, d_out, block_size, hidden_size, kernel_size,
                                           group_size, side);
  cuda_check(cudaGetLastError(), "k_dflash2_conv");
}

void launch_dflash2_sdpa(const float* d_q, const float* d_k_blk, const float* d_v_blk, const std::uint16_t* d_k_ctx,
                         const std::uint16_t* d_v_ctx, float* d_out, int block_size, int ctx_count, int ctx_start_slot,
                         int ctx_max_slots, int n_qh, int n_kvh, int head_dim, cudaStream_t stream) {
  if (block_size <= 0) return;
  const dim3 grid(n_qh, block_size, 1);
  k_dflash2_sdpa<<<grid, 32, 0, stream>>>(d_q, d_k_blk, d_v_blk, d_k_ctx, d_v_ctx, d_out, block_size, ctx_count,
                                          ctx_start_slot, ctx_max_slots, n_qh, n_kvh, head_dim);
  cuda_check(cudaGetLastError(), "k_dflash2_sdpa");
}

void launch_muse_lora_add(const float* d_x, const float* d_a, const float* d_b, float* d_scratch_r, float* d_y, int m,
                          int in_dim, int rank, int out_dim, float scale, cudaStream_t stream) {
  if (m <= 0 || rank <= 0) return;
  k_lora_stage1<<<dim3(rank, m, 1), 32, 0, stream>>>(d_x, d_a, d_scratch_r, in_dim, rank);
  k_lora_stage2<<<dim3((out_dim + 255) / 256, m, 1), 256, 0, stream>>>(d_scratch_r, d_b, d_y, rank, out_dim, scale);
  cuda_check(cudaGetLastError(), "launch_muse_lora_add");
}

}  // namespace ingine::backends::muse_glimmer
