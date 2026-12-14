#include "backends/qwen38/qwen38_elastic_ops.h"

#include "core/device.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ingine::backends::qwen38 {
namespace {

__device__ __constant__ float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
__device__ __constant__ float kAtlas2Lut[4] = {-1.5f, -0.453125f, 0.453125f, 1.5f};
__device__ __constant__ float kAtlas3Lut[8] = {
    -2.0f, -1.25f, -0.703125f, -0.2265625f, 0.2265625f, 0.703125f, 1.25f, 2.0f,
};

__device__ __forceinline__ float decode_e4m3fn_dev(std::uint8_t b) {
  const std::uint32_t s = (b >> 7) & 1u;
  const std::uint32_t e = (b >> 3) & 0xfu;
  const std::uint32_t m = b & 0x7u;
  float v = 0.0f;
  if (e == 0) {
    v = ldexpf(static_cast<float>(m), -9);
  } else if (e == 15 && m == 7) {
    return 0.0f;
  } else {
    v = ldexpf(static_cast<float>(8u + m), static_cast<int>(e) - 10);
  }
  return s ? -v : v;
}

__device__ __forceinline__ std::uint16_t load_le16_dev(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ std::uint32_t load_le32_dev(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float warp_sum_dev(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// 4 warps/block -> 4 output rows per block, tiled across TM input rows per warp so each weight block is
// read and decoded ONCE per TM tokens (16x less HBM traffic during chunked prefill), while preserving
// exact 0-ULP batch invariance across M=1..256 (identical per-token accumulation order!).
template <int BITS, int TM, bool kAligned16>
__global__ void qwen38_elastic_linear_tiled_kernel(const float* __restrict__ x, const std::uint8_t* __restrict__ codes,
                                                   const std::uint8_t* __restrict__ scales_e4m3, float weight_scale_2,
                                                   int m, int n_out, int k_in, float* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int m0 = blockIdx.y * TM;
  const int n = blockIdx.x * 4 + warp;
  if (m0 >= m || n >= n_out) return;
  const int tm = min(TM, m - m0);

  const int nb = k_in >> 4;
  const std::uint8_t* sp = scales_e4m3 + static_cast<std::size_t>(n) * nb;

  float acc[TM]{};
  if constexpr (BITS == 3) {
    const std::uint8_t* cp = codes + static_cast<std::size_t>(n) * ((static_cast<std::size_t>(k_in) * 3ull) >> 3);
    for (int b = lane; b < nb; b += 32) {
      const float sc = decode_e4m3fn_dev(sp[b]) * weight_scale_2;
      const int pair = b >> 1;
      const int half = b & 1;
      const std::uint8_t* blk = cp + static_cast<std::size_t>(pair) * 12ull;
      const std::uint32_t lo = load_le32_dev(blk + half * 4);
      const std::uint16_t hi = load_le16_dev(blk + 8 + half * 2);
      float w[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint32_t code = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
        w[i] = kAtlas3Lut[code];
      }
      const int k_base = b << 4;
      if (tm == TM) {
#pragma unroll
        for (int r = 0; r < TM; ++r) {
          const float* xb = x + static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(k_in) + k_base;
          float bsum = 0.0f;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            float4 xv;
            if constexpr (kAligned16) {
              xv = *reinterpret_cast<const float4*>(xb + (g << 2));
            } else {
              xv = make_float4(xb[g * 4], xb[g * 4 + 1], xb[g * 4 + 2], xb[g * 4 + 3]);
            }
            bsum = fmaf(w[g * 4 + 0], xv.x, bsum);
            bsum = fmaf(w[g * 4 + 1], xv.y, bsum);
            bsum = fmaf(w[g * 4 + 2], xv.z, bsum);
            bsum = fmaf(w[g * 4 + 3], xv.w, bsum);
          }
          acc[r] += bsum * sc;
        }
      } else {
        for (int r = 0; r < tm; ++r) {
          const float* xb = x + static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(k_in) + k_base;
          float bsum = 0.0f;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            float4 xv;
            if constexpr (kAligned16) {
              xv = *reinterpret_cast<const float4*>(xb + (g << 2));
            } else {
              xv = make_float4(xb[g * 4], xb[g * 4 + 1], xb[g * 4 + 2], xb[g * 4 + 3]);
            }
            bsum = fmaf(w[g * 4 + 0], xv.x, bsum);
            bsum = fmaf(w[g * 4 + 1], xv.y, bsum);
            bsum = fmaf(w[g * 4 + 2], xv.z, bsum);
            bsum = fmaf(w[g * 4 + 3], xv.w, bsum);
          }
          acc[r] += bsum * sc;
        }
      }
    }
  } else {  // BITS == 2
    const std::uint8_t* cp = codes + static_cast<std::size_t>(n) * (k_in >> 2);
    for (int b = lane; b < nb; b += 32) {
      const float sc = decode_e4m3fn_dev(sp[b]) * weight_scale_2;
      const std::uint32_t word = load_le32_dev(cp + (b << 2));
      float w[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        w[i] = kAtlas2Lut[(word >> (2 * i)) & 3u];
      }
      const int k_base = b << 4;
      if (tm == TM) {
#pragma unroll
        for (int r = 0; r < TM; ++r) {
          const float* xb = x + static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(k_in) + k_base;
          float bsum = 0.0f;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            float4 xv;
            if constexpr (kAligned16) {
              xv = *reinterpret_cast<const float4*>(xb + (g << 2));
            } else {
              xv = make_float4(xb[g * 4], xb[g * 4 + 1], xb[g * 4 + 2], xb[g * 4 + 3]);
            }
            bsum = fmaf(w[g * 4 + 0], xv.x, bsum);
            bsum = fmaf(w[g * 4 + 1], xv.y, bsum);
            bsum = fmaf(w[g * 4 + 2], xv.z, bsum);
            bsum = fmaf(w[g * 4 + 3], xv.w, bsum);
          }
          acc[r] += bsum * sc;
        }
      } else {
        for (int r = 0; r < tm; ++r) {
          const float* xb = x + static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(k_in) + k_base;
          float bsum = 0.0f;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            float4 xv;
            if constexpr (kAligned16) {
              xv = *reinterpret_cast<const float4*>(xb + (g << 2));
            } else {
              xv = make_float4(xb[g * 4], xb[g * 4 + 1], xb[g * 4 + 2], xb[g * 4 + 3]);
            }
            bsum = fmaf(w[g * 4 + 0], xv.x, bsum);
            bsum = fmaf(w[g * 4 + 1], xv.y, bsum);
            bsum = fmaf(w[g * 4 + 2], xv.z, bsum);
            bsum = fmaf(w[g * 4 + 3], xv.w, bsum);
          }
          acc[r] += bsum * sc;
        }
      }
    }
  }
  for (int r = 0; r < tm; ++r) {
    const float s = warp_sum_dev(acc[r]);
    if (lane == 0) out[static_cast<std::size_t>(m0 + r) * n_out + n] = s;
  }
}

template <int BITS, int TM>
void launch_qwen38_elastic_linear_tm(const float* x, const std::uint8_t* codes, const std::uint8_t* block_scales,
                                     float weight_scale_2, int m, int n, int k, float* out, bool aligned16,
                                     cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((n + 3) / 4), static_cast<unsigned>((m + TM - 1) / TM));
  if (aligned16) {
    qwen38_elastic_linear_tiled_kernel<BITS, TM, true><<<grid, 128, 0, stream>>>(
        x, codes, block_scales, weight_scale_2, m, n, k, out);
  } else {
    qwen38_elastic_linear_tiled_kernel<BITS, TM, false><<<grid, 128, 0, stream>>>(
        x, codes, block_scales, weight_scale_2, m, n, k, out);
  }
}

template <int BITS>
void launch_qwen38_elastic_linear(const float* x, const std::uint8_t* codes, const std::uint8_t* block_scales,
                                  float weight_scale_2, int m, int n, int k, float* out, cudaStream_t stream) {
  const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u) && ((k & 3) == 0);
  if (m == 1) {
    launch_qwen38_elastic_linear_tm<BITS, 1>(x, codes, block_scales, weight_scale_2, m, n, k, out, aligned16, stream);
  } else if (m <= 4) {
    launch_qwen38_elastic_linear_tm<BITS, 4>(x, codes, block_scales, weight_scale_2, m, n, k, out, aligned16, stream);
  } else if (m <= 8) {
    launch_qwen38_elastic_linear_tm<BITS, 8>(x, codes, block_scales, weight_scale_2, m, n, k, out, aligned16, stream);
  } else {
    launch_qwen38_elastic_linear_tm<BITS, 16>(x, codes, block_scales, weight_scale_2, m, n, k, out, aligned16, stream);
  }
  CUDA_CHECK(cudaGetLastError());
}

__global__ void embed_lookup_fp8_kernel(const std::uint8_t* __restrict__ table, float weight_scale,
                                        const std::int32_t* __restrict__ tids, int m, int hidden, int vocab,
                                        float* __restrict__ out) {
  const int row = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m || d >= hidden) return;
  const int tid = tids[row];
  if (tid < 0 || tid >= vocab) {
    out[static_cast<std::size_t>(row) * hidden + d] = 0.0f;
    return;
  }
  out[static_cast<std::size_t>(row) * hidden + d] =
      decode_e4m3fn_dev(table[static_cast<std::size_t>(tid) * hidden + d]) * weight_scale;
}

__global__ void embed_lookup_nvfp4_kernel(const std::uint8_t* __restrict__ codes,
                                          const std::uint8_t* __restrict__ scales, float weight_scale_2,
                                          const std::int32_t* __restrict__ tids, int m, int hidden, int vocab,
                                          float* __restrict__ out) {
  const int row = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m || d >= hidden) return;
  const int tid = tids[row];
  if (tid < 0 || tid >= vocab) {
    out[static_cast<std::size_t>(row) * hidden + d] = 0.0f;
    return;
  }
  const int b = d >> 4;
  const float sc = decode_e4m3fn_dev(scales[static_cast<std::size_t>(tid) * (hidden >> 4) + b]) * weight_scale_2;
  const std::uint8_t pb = codes[static_cast<std::size_t>(tid) * (hidden >> 1) + (d >> 1)];
  const std::uint8_t code = (d & 1) ? (pb >> 4) : (pb & 0x0fu);
  out[static_cast<std::size_t>(row) * hidden + d] = kE2M1Lut[code] * sc;
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rtne_dev(float v) {
  std::uint32_t u = __float_as_uint(v);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

__global__ void dequant_atlas3_to_bf16_kernel(const std::uint8_t* __restrict__ codes,
                                              const std::uint8_t* __restrict__ block_scales, int n_rows,
                                              int in_features, std::uint16_t* __restrict__ out_bf16) {
  const int nb = in_features >> 4;
  const int r = blockIdx.y;
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_rows || b >= nb) return;
  const float sc = decode_e4m3fn_dev(block_scales[static_cast<std::size_t>(r) * nb + b]);
  const std::uint8_t* cp = codes + static_cast<std::size_t>(r) * ((static_cast<std::size_t>(in_features) * 3ull) >> 3);
  const int pair = b >> 1;
  const int half = b & 1;
  const std::uint8_t* blk = cp + static_cast<std::size_t>(pair) * 12ull;
  const std::uint32_t lo = load_le32_dev(blk + half * 4);
  const std::uint16_t hi = load_le16_dev(blk + 8 + half * 2);
  std::uint16_t* dst = out_bf16 + static_cast<std::size_t>(r) * in_features + (b << 4);
  std::uint32_t packed[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int i0 = 2 * i;
    const int i1 = 2 * i + 1;
    const std::uint32_t c0 = ((lo >> (2 * i0)) & 3u) | (((hi >> i0) & 1u) << 2);
    const std::uint32_t c1 = ((lo >> (2 * i1)) & 3u) | (((hi >> i1) & 1u) << 2);
    const std::uint16_t b0 = f32_to_bf16_rtne_dev(kAtlas3Lut[c0] * sc);
    const std::uint16_t b1 = f32_to_bf16_rtne_dev(kAtlas3Lut[c1] * sc);
    packed[i] = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16);
  }
  auto* dst4 = reinterpret_cast<uint4*>(dst);
  dst4[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  dst4[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

__global__ void dequant_atlas2_to_bf16_kernel(const std::uint8_t* __restrict__ codes,
                                              const std::uint8_t* __restrict__ block_scales, int n_rows,
                                              int in_features, std::uint16_t* __restrict__ out_bf16) {
  const int nb = in_features >> 4;
  const int r = blockIdx.y;
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_rows || b >= nb) return;
  const float sc = decode_e4m3fn_dev(block_scales[static_cast<std::size_t>(r) * nb + b]);
  const std::uint8_t* cp = codes + static_cast<std::size_t>(r) * (in_features >> 2);
  const std::uint32_t w = load_le32_dev(cp + (b << 2));
  std::uint16_t* dst = out_bf16 + static_cast<std::size_t>(r) * in_features + (b << 4);
  std::uint32_t packed[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint16_t b0 = f32_to_bf16_rtne_dev(kAtlas2Lut[(w >> (4 * i)) & 3u] * sc);
    const std::uint16_t b1 = f32_to_bf16_rtne_dev(kAtlas2Lut[(w >> (4 * i + 2)) & 3u] * sc);
    packed[i] = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16);
  }
  auto* dst4 = reinterpret_cast<uint4*>(dst);
  dst4[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  dst4[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

}  // namespace

void qwen38_cuda_atlas3_linear_f32_batched(const float* x, const std::uint8_t* codes, const std::uint8_t* block_scales,
                                           float weight_scale_2, int m, int n, int k, float* out, cudaStream_t stream) {
  if (k % 32 != 0) throw std::invalid_argument("qwen38_cuda_atlas3_linear_f32_batched: k must be multiple of 32");
  if (m <= 0 || n <= 0) return;
  launch_qwen38_elastic_linear<3>(x, codes, block_scales, weight_scale_2, m, n, k, out, stream);
}

void qwen38_cuda_atlas2_linear_f32_batched(const float* x, const std::uint8_t* codes, const std::uint8_t* block_scales,
                                           float weight_scale_2, int m, int n, int k, float* out, cudaStream_t stream) {
  if (k % 16 != 0) throw std::invalid_argument("qwen38_cuda_atlas2_linear_f32_batched: k must be multiple of 16");
  if (m <= 0 || n <= 0) return;
  launch_qwen38_elastic_linear<2>(x, codes, block_scales, weight_scale_2, m, n, k, out, stream);
}

void qwen38_cuda_dequant_atlas3_to_bf16(const std::uint8_t* codes, const std::uint8_t* block_scales, int n_rows,
                                        int in_features, __nv_bfloat16* out_bf16, cudaStream_t stream) {
  if (in_features % 32 != 0) throw std::invalid_argument("qwen38_cuda_dequant_atlas3_to_bf16: k must be multiple of 32");
  if (n_rows <= 0 || in_features <= 0) return;
  const int nb = in_features >> 4;
  const dim3 grid(static_cast<unsigned>((nb + 127) / 128), static_cast<unsigned>(n_rows));
  dequant_atlas3_to_bf16_kernel<<<grid, 128, 0, stream>>>(
      codes, block_scales, n_rows, in_features, reinterpret_cast<std::uint16_t*>(out_bf16));
  CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_dequant_atlas2_to_bf16(const std::uint8_t* codes, const std::uint8_t* block_scales, int n_rows,
                                        int in_features, __nv_bfloat16* out_bf16, cudaStream_t stream) {
  if (in_features % 16 != 0) throw std::invalid_argument("qwen38_cuda_dequant_atlas2_to_bf16: k must be multiple of 16");
  if (n_rows <= 0 || in_features <= 0) return;
  const int nb = in_features >> 4;
  const dim3 grid(static_cast<unsigned>((nb + 127) / 128), static_cast<unsigned>(n_rows));
  dequant_atlas2_to_bf16_kernel<<<grid, 128, 0, stream>>>(
      codes, block_scales, n_rows, in_features, reinterpret_cast<std::uint16_t*>(out_bf16));
  CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_embed_lookup_fp8_f32(const std::uint8_t* table_fp8, float weight_scale, const std::int32_t* token_ids,
                                      int m, int hidden_size, int vocab_size, float* out_f32, cudaStream_t stream) {
  if (m <= 0 || hidden_size <= 0) return;
  const dim3 grid(static_cast<unsigned>((hidden_size + 255) / 256), static_cast<unsigned>(m));
  embed_lookup_fp8_kernel<<<grid, 256, 0, stream>>>(table_fp8, weight_scale, token_ids, m, hidden_size, vocab_size,
                                                    out_f32);
  CUDA_CHECK(cudaGetLastError());
}

void qwen38_cuda_embed_lookup_nvfp4_f32(const std::uint8_t* codes, const std::uint8_t* block_scales,
                                        float weight_scale_2, const std::int32_t* token_ids, int m, int hidden_size,
                                        int vocab_size, float* out_f32, cudaStream_t stream) {
  if (hidden_size % 16 != 0) {
    throw std::invalid_argument("qwen38_cuda_embed_lookup_nvfp4_f32: hidden_size must be multiple of 16");
  }
  if (m <= 0 || hidden_size <= 0) return;
  const dim3 grid(static_cast<unsigned>((hidden_size + 255) / 256), static_cast<unsigned>(m));
  embed_lookup_nvfp4_kernel<<<grid, 256, 0, stream>>>(codes, block_scales, weight_scale_2, token_ids, m, hidden_size,
                                                      vocab_size, out_f32);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::backends::qwen38
