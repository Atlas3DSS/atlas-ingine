#include "glm5/glm5_cuda_tc.h"

#include "glm5/glm5_cuda_quant.h"
#include "glm5/glm5_safetensors.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {
namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpsPerBlock = kBlockSize / 32;
constexpr std::size_t kLtWorkspaceBytes = 32ull << 20;  // 32 MiB cuBLASLt workspace

void check_cublas_tc(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(what) + ": cublasStatus=" + std::to_string(static_cast<int>(st)));
  }
}

void check_launch_tc(const char* what) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + " launch failed: " + cudaGetErrorString(err));
  }
}

__device__ __forceinline__ float warp_reduce_sum_tc(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float silu_tc(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float clamp_sym_tc(float x, float limit) {
  if (!(limit > 0.0f)) return x;
  if (x > limit) return limit;
  if (x < -limit) return -limit;
  return x;
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_bits_dev(float v) {
  const std::uint32_t u = __float_as_uint(v);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  const std::uint32_t lsb = (u >> 16) & 1u;
  return static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

// Decodes 4 packed bytes (8 E2M1 nibbles) into 4 packed f16x2 words.
// Uses native Blackwell hardware cvt.rn.f16x2.e2m1x2 on sm_100a/sm_103a/sm_120a,
// and bit-identical __byte_perm on SM70..SM90 (zero LUT memory traffic).
__device__ __forceinline__ void glm5_f16x2_from_e2m1x4(std::uint32_t w, std::uint32_t (&h)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}"
      : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
      : "r"(w));
#else
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const std::uint32_t byte = (w >> (8 * b)) & 0xFFu;
    const std::uint32_t sel = ((byte & 7u) << 4) | (((byte >> 4) & 7u) << 12);
    h[b] = __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
  }
#endif
}

__device__ __forceinline__ float decode_e4m3fn_dev(std::uint8_t bits) {
  // Exact IEEE-754 FP8 E4M3FN -> FP32 bit conversion (bitwise identical to glm5_decode_e4m3fn_byte, zero ldexpf).
  const std::uint32_t sign = (static_cast<std::uint32_t>(bits) & 0x80u) << 24;
  const std::uint32_t abs_b = static_cast<std::uint32_t>(bits) & 0x7Fu;
  if (abs_b == 0x7Fu) return __uint_as_float(0x7FC00000u | sign);
  if (abs_b < 8u) {
    return __uint_as_float(__float_as_uint(static_cast<float>(abs_b) * 0.001953125f) | sign);
  }
  return __uint_as_float(sign | ((abs_b + (120u << 3)) << 20));
}

__device__ __forceinline__ float nvfp4_block16_dot(std::uint32_t w0, std::uint32_t w1,
                                                   const float4& x0, const float4& x1,
                                                   const float4& x2, const float4& x3) {
  std::uint32_t h0[4], h1[4];
  glm5_f16x2_from_e2m1x4(w0, h0);
  glm5_f16x2_from_e2m1x4(w1, h1);
  float bsum = 0.0f;
  {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0[0]));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h0[1]));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h0[2]));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h0[3]));
    bsum = fmaf(f0.x, x0.x, bsum);
    bsum = fmaf(f0.y, x0.y, bsum);
    bsum = fmaf(f1.x, x0.z, bsum);
    bsum = fmaf(f1.y, x0.w, bsum);
    bsum = fmaf(f2.x, x1.x, bsum);
    bsum = fmaf(f2.y, x1.y, bsum);
    bsum = fmaf(f3.x, x1.z, bsum);
    bsum = fmaf(f3.y, x1.w, bsum);
  }
  {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h1[0]));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1[1]));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h1[2]));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h1[3]));
    bsum = fmaf(f0.x, x2.x, bsum);
    bsum = fmaf(f0.y, x2.y, bsum);
    bsum = fmaf(f1.x, x2.z, bsum);
    bsum = fmaf(f1.y, x2.w, bsum);
    bsum = fmaf(f2.x, x3.x, bsum);
    bsum = fmaf(f2.y, x3.y, bsum);
    bsum = fmaf(f3.x, x3.z, bsum);
    bsum = fmaf(f3.y, x3.w, bsum);
  }
  return bsum;
}

// Dot product of one ModelOpt NVFP4 row (in_dim % 16 == 0) with x_row[0..in_dim) across a 32-lane warp.
__device__ __forceinline__ float nvfp4_row_dot_warp(const std::uint8_t* __restrict__ packed_row,
                                                    const std::uint8_t* __restrict__ scale_row, float scale2,
                                                    const float* __restrict__ x_row, int in_dim, int lane) {
  const int n_blocks = in_dim >> 4;  // 16 elements per scale block
  const auto* packed_u2 = reinterpret_cast<const uint2*>(packed_row);
  const auto* x_f4 = reinterpret_cast<const float4*>(x_row);
  float acc = 0.0f;
  for (int b = lane; b < n_blocks; b += 32) {
    const float eff_scale = decode_e4m3fn_dev(__ldg(scale_row + b)) * scale2;
    const uint2 wp = __ldg(packed_u2 + b);
    const int x4 = b << 2;
    const float4 x0 = __ldg(x_f4 + x4);
    const float4 x1 = __ldg(x_f4 + x4 + 1);
    const float4 x2 = __ldg(x_f4 + x4 + 2);
    const float4 x3 = __ldg(x_f4 + x4 + 3);
    const float bsum = nvfp4_block16_dot(wp.x, wp.y, x0, x1, x2, x3);
    acc = fmaf(bsum, eff_scale, acc);
  }
  return warp_reduce_sum_tc(acc);
}

// Fused single-pass gate+up NVFP4 warp dot product: loads x_row once across both projections.
__device__ __forceinline__ void nvfp4_gate_up_dot_warp(const std::uint8_t* __restrict__ gate_packed_row,
                                                       const std::uint8_t* __restrict__ gate_scale_row,
                                                       float gate_scale2,
                                                       const std::uint8_t* __restrict__ up_packed_row,
                                                       const std::uint8_t* __restrict__ up_scale_row,
                                                       float up_scale2, const float* __restrict__ x_row, int in_dim,
                                                       int lane, float& out_gate, float& out_up) {
  const int n_blocks = in_dim >> 4;
  const auto* gp_u2 = reinterpret_cast<const uint2*>(gate_packed_row);
  const auto* up_u2 = reinterpret_cast<const uint2*>(up_packed_row);
  const auto* x_f4 = reinterpret_cast<const float4*>(x_row);
  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int b = lane; b < n_blocks; b += 32) {
    const float geff = decode_e4m3fn_dev(__ldg(gate_scale_row + b)) * gate_scale2;
    const float ueff = decode_e4m3fn_dev(__ldg(up_scale_row + b)) * up_scale2;
    const uint2 gw = __ldg(gp_u2 + b);
    const uint2 uw = __ldg(up_u2 + b);
    const int x4 = b << 2;
    const float4 x0 = __ldg(x_f4 + x4);
    const float4 x1 = __ldg(x_f4 + x4 + 1);
    const float4 x2 = __ldg(x_f4 + x4 + 2);
    const float4 x3 = __ldg(x_f4 + x4 + 3);
    acc_g = fmaf(nvfp4_block16_dot(gw.x, gw.y, x0, x1, x2, x3), geff, acc_g);
    acc_u = fmaf(nvfp4_block16_dot(uw.x, uw.y, x0, x1, x2, x3), ueff, acc_u);
  }
  out_gate = warp_reduce_sum_tc(acc_g);
  out_up = warp_reduce_sum_tc(acc_u);
}

__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ src, std::uint16_t* __restrict__ dst,
                                        std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = f32_to_bf16_bits_dev(src[idx]);
}

// Dequantizes ModelOpt NVFP4 bundle -> BF16 [out_dim, in_dim] WITHOUT multiplying weight_scale_2
// (weight_scale_2 is applied via cuBLASLt device-side alpha pointer for zero-sync full dynamic range).
__global__ void dequant_nvfp4_bundle_to_bf16_unscaled2_kernel(const std::uint8_t* __restrict__ bundle,
                                                              std::uint16_t* __restrict__ dst_bf16, int out_dim,
                                                              int in_dim) {
  const auto* hdr = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(bundle);
  const std::uint8_t* packed = bundle + sizeof(Glm5Nvfp4BundleHeader);
  const std::uint8_t* scales = bundle + hdr->scales_offset;
  const int n_blocks = in_dim >> 4;
  const std::size_t total_blocks = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(n_blocks);
  const std::size_t gblk = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gblk >= total_blocks) return;

  const int row = static_cast<int>(gblk / static_cast<std::size_t>(n_blocks));
  const int b = static_cast<int>(gblk - static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks));
  const float bscale = decode_e4m3fn_dev(scales[gblk]);
  const std::uint8_t* pblk = packed + (static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim >> 1)) + (b << 3);
  const std::uint32_t w0 = *reinterpret_cast<const std::uint32_t*>(pblk);
  const std::uint32_t w1 = *reinterpret_cast<const std::uint32_t*>(pblk + 4);
  std::uint32_t h0[4], h1[4];
  glm5_f16x2_from_e2m1x4(w0, h0);
  glm5_f16x2_from_e2m1x4(w1, h1);
  std::uint16_t* out = dst_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim) + (b << 4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h0[i]));
    out[2 * i] = f32_to_bf16_bits_dev(fv.x * bscale);
    out[2 * i + 1] = f32_to_bf16_bits_dev(fv.y * bscale);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h1[i]));
    out[8 + 2 * i] = f32_to_bf16_bits_dev(fv.x * bscale);
    out[8 + 2 * i + 1] = f32_to_bf16_bits_dev(fv.y * bscale);
  }
}

__global__ void dequant_nvfp4_bundle_to_f32_kernel(const std::uint8_t* __restrict__ bundle, float* __restrict__ dst_f32,
                                                   int out_dim, int in_dim) {
  const auto* hdr = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(bundle);
  const std::uint8_t* packed = bundle + sizeof(Glm5Nvfp4BundleHeader);
  const std::uint8_t* scales = bundle + hdr->scales_offset;
  const float scale2 = hdr->weight_scale_2;
  const int n_blocks = in_dim >> 4;
  const std::size_t total_blocks = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(n_blocks);
  const std::size_t gblk = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gblk >= total_blocks) return;

  const int row = static_cast<int>(gblk / static_cast<std::size_t>(n_blocks));
  const int b = static_cast<int>(gblk - static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks));
  const float eff = decode_e4m3fn_dev(scales[gblk]) * scale2;
  const std::uint8_t* pblk = packed + (static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim >> 1)) + (b << 3);
  const std::uint32_t w0 = *reinterpret_cast<const std::uint32_t*>(pblk);
  const std::uint32_t w1 = *reinterpret_cast<const std::uint32_t*>(pblk + 4);
  std::uint32_t h0[4], h1[4];
  glm5_f16x2_from_e2m1x4(w0, h0);
  glm5_f16x2_from_e2m1x4(w1, h1);
  float* out = dst_f32 + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim) + (b << 4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h0[i]));
    out[2 * i] = fv.x * eff;
    out[2 * i + 1] = fv.y * eff;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h1[i]));
    out[8 + 2 * i] = fv.x * eff;
    out[8 + 2 * i + 1] = fv.y * eff;
  }
}

// Dedicated low-register T=1 NVFP4 decode linear kernel (128 threads = 4 warps/block for smoother SM wave balance).
__global__ void linear_nvfp4_t1_kernel(const std::uint8_t* __restrict__ bundle, const float* __restrict__ x,
                                       float* __restrict__ y, int out_dim, int in_dim) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int out_row = static_cast<int>(blockIdx.x) * 4 + warp_in_blk;
  if (out_row >= out_dim) return;

  const auto* hdr = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(bundle);
  const std::uint8_t* packed_row =
      bundle + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(out_row) * static_cast<std::size_t>(in_dim >> 1);
  const std::uint8_t* scale_row =
      bundle + hdr->scales_offset + static_cast<std::size_t>(out_row) * static_cast<std::size_t>(in_dim >> 4);
  const float s = nvfp4_row_dot_warp(packed_row, scale_row, hdr->weight_scale_2, x, in_dim, lane);
  if (lane == 0) {
    y[out_row] = s;
  }
}

// Warp-tiled NVFP4 linear kernel: each warp computes one output column across up to 8 tokens simultaneously,
// amortizing weight loads across batched decode tokens (B=4) and small prefill chunks.
template <int kTileT>
__global__ void linear_nvfp4_tiled_kernel(const std::uint8_t* __restrict__ bundle, const float* __restrict__ x,
                                          float* __restrict__ y, int T, int out_dim, int in_dim) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int out_row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
  const int t0 = static_cast<int>(blockIdx.y) * kTileT;
  if (out_row >= out_dim || t0 >= T) return;

  const auto* hdr = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(bundle);
  const auto* packed_u2 = reinterpret_cast<const uint2*>(
      bundle + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(out_row) * static_cast<std::size_t>(in_dim >> 1));
  const std::uint8_t* scale_row =
      bundle + hdr->scales_offset + static_cast<std::size_t>(out_row) * static_cast<std::size_t>(in_dim >> 4);
  const float scale2 = hdr->weight_scale_2;
  const int n_blocks = in_dim >> 4;
  const int tc = (t0 + kTileT <= T) ? kTileT : (T - t0);

  float acc[kTileT];
#pragma unroll
  for (int ti = 0; ti < kTileT; ++ti) acc[ti] = 0.0f;

  for (int b = lane; b < n_blocks; b += 32) {
    const float eff_scale = decode_e4m3fn_dev(__ldg(scale_row + b)) * scale2;
    const int base_k = b << 4;
    const uint2 wp = __ldg(packed_u2 + b);
    std::uint32_t h0[4], h1[4];
    glm5_f16x2_from_e2m1x4(wp.x, h0);
    glm5_f16x2_from_e2m1x4(wp.y, h1);
    float wf[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h0[i]));
      wf[2 * i] = fv.x;
      wf[2 * i + 1] = fv.y;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h1[i]));
      wf[8 + 2 * i] = fv.x;
      wf[8 + 2 * i + 1] = fv.y;
    }
    for (int ti = 0; ti < tc; ++ti) {
      const auto* x_f4 =
          reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t0 + ti) * static_cast<std::size_t>(in_dim) + base_k);
      const float4 x0 = __ldg(x_f4);
      const float4 x1 = __ldg(x_f4 + 1);
      const float4 x2 = __ldg(x_f4 + 2);
      const float4 x3 = __ldg(x_f4 + 3);
      float bsum = 0.0f;
      bsum = fmaf(wf[0], x0.x, bsum);
      bsum = fmaf(wf[1], x0.y, bsum);
      bsum = fmaf(wf[2], x0.z, bsum);
      bsum = fmaf(wf[3], x0.w, bsum);
      bsum = fmaf(wf[4], x1.x, bsum);
      bsum = fmaf(wf[5], x1.y, bsum);
      bsum = fmaf(wf[6], x1.z, bsum);
      bsum = fmaf(wf[7], x1.w, bsum);
      bsum = fmaf(wf[8], x2.x, bsum);
      bsum = fmaf(wf[9], x2.y, bsum);
      bsum = fmaf(wf[10], x2.z, bsum);
      bsum = fmaf(wf[11], x2.w, bsum);
      bsum = fmaf(wf[12], x3.x, bsum);
      bsum = fmaf(wf[13], x3.y, bsum);
      bsum = fmaf(wf[14], x3.z, bsum);
      bsum = fmaf(wf[15], x3.w, bsum);
      acc[ti] = fmaf(bsum, eff_scale, acc[ti]);
    }
  }
  for (int ti = 0; ti < tc; ++ti) {
    const float s = warp_reduce_sum_tc(acc[ti]);
    if (lane == 0) {
      y[static_cast<std::size_t>(t0 + ti) * static_cast<std::size_t>(out_dim) + out_row] = s;
    }
  }
}

__global__ void moe_gate_up_swiglu_nvfp4_ptrs_kernel(const float* __restrict__ x,
                                                     const void* const* __restrict__ gate_ptrs,
                                                     const void* const* __restrict__ up_ptrs,
                                                     float* __restrict__ expert_hidden, int T, int H, int k_used,
                                                     int ff_exp, float limit) {
  const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total = T * k_used * ff_exp;
  if (warp_id >= total) return;

  const int row = warp_id % ff_exp;
  const int tmp = warp_id / ff_exp;
  const int ki = tmp % k_used;
  const int t = tmp / k_used;
  const int slot = t * k_used + ki;

  const auto* gb = static_cast<const std::uint8_t*>(gate_ptrs[slot]);
  const auto* ub = static_cast<const std::uint8_t*>(up_ptrs[slot]);
  const auto* gh = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(gb);
  const auto* uh = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(ub);
  const float* xr = x + static_cast<std::size_t>(t) * static_cast<std::size_t>(H);

  float gv = 0.0f;
  float uv = 0.0f;
  nvfp4_gate_up_dot_warp(gb + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(row) * (H >> 1),
                         gb + gh->scales_offset + static_cast<std::size_t>(row) * (H >> 4), gh->weight_scale_2,
                         ub + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(row) * (H >> 1),
                         ub + uh->scales_offset + static_cast<std::size_t>(row) * (H >> 4), uh->weight_scale_2,
                         xr, H, lane, gv, uv);
  if (lane == 0) {
    expert_hidden[static_cast<std::size_t>(slot) * static_cast<std::size_t>(ff_exp) + row] =
        clamp_sym_tc(silu_tc(gv) * uv, limit);
  }
}

__global__ void moe_down_accum_nvfp4_ptrs_kernel(const float* __restrict__ expert_hidden,
                                                 const float* __restrict__ topk_weights,
                                                 const void* const* __restrict__ down_ptrs,
                                                 float* __restrict__ moe_out, int T, int H, int k_used, int ff_exp) {
  const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total = T * H;
  if (warp_id >= total) return;

  const int h = warp_id % H;
  const int t = warp_id / H;
  float sum = 0.0f;
  for (int ki = 0; ki < k_used; ++ki) {
    const int slot = t * k_used + ki;
    const auto* db = static_cast<const std::uint8_t*>(down_ptrs[slot]);
    const auto* dh = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(db);
    const float* eh = expert_hidden + static_cast<std::size_t>(slot) * static_cast<std::size_t>(ff_exp);
    const float dv = nvfp4_row_dot_warp(db + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(h) * (ff_exp >> 1),
                                        db + dh->scales_offset + static_cast<std::size_t>(h) * (ff_exp >> 4),
                                        dh->weight_scale_2, eh, ff_exp, lane);
    if (lane == 0) sum = fmaf(dv, topk_weights[slot], sum);
  }
  if (lane == 0) moe_out[static_cast<std::size_t>(t) * static_cast<std::size_t>(H) + h] = sum;
}

__global__ void moe_gate_up_swiglu_nvfp4_indexed_kernel(const float* __restrict__ x,
                                                        const std::int32_t* __restrict__ topk_ids,
                                                        const void* const* __restrict__ layer_gate_ptrs,
                                                        const void* const* __restrict__ layer_up_ptrs,
                                                        float* __restrict__ expert_hidden, int T, int H, int k_used,
                                                        int ff_exp, float limit) {
  const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total = T * k_used * ff_exp;
  if (warp_id >= total) return;

  const int row = warp_id % ff_exp;
  const int tmp = warp_id / ff_exp;
  const int ki = tmp % k_used;
  const int t = tmp / k_used;
  const int slot = t * k_used + ki;
  const int eid = topk_ids[slot];

  const auto* gb = static_cast<const std::uint8_t*>(layer_gate_ptrs[eid]);
  const auto* ub = static_cast<const std::uint8_t*>(layer_up_ptrs[eid]);
  const auto* gh = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(gb);
  const auto* uh = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(ub);
  const float* xr = x + static_cast<std::size_t>(t) * static_cast<std::size_t>(H);

  float gv = 0.0f;
  float uv = 0.0f;
  nvfp4_gate_up_dot_warp(gb + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(row) * (H >> 1),
                         gb + gh->scales_offset + static_cast<std::size_t>(row) * (H >> 4), gh->weight_scale_2,
                         ub + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(row) * (H >> 1),
                         ub + uh->scales_offset + static_cast<std::size_t>(row) * (H >> 4), uh->weight_scale_2,
                         xr, H, lane, gv, uv);
  if (lane == 0) {
    expert_hidden[static_cast<std::size_t>(slot) * static_cast<std::size_t>(ff_exp) + row] =
        clamp_sym_tc(silu_tc(gv) * uv, limit);
  }
}

__global__ void moe_down_accum_nvfp4_indexed_kernel(const float* __restrict__ expert_hidden,
                                                    const std::int32_t* __restrict__ topk_ids,
                                                    const float* __restrict__ topk_weights,
                                                    const void* const* __restrict__ layer_down_ptrs,
                                                    float* __restrict__ moe_out, int T, int H, int k_used, int ff_exp) {
  const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total = T * H;
  if (warp_id >= total) return;

  const int h = warp_id % H;
  const int t = warp_id / H;
  float sum = 0.0f;
  for (int ki = 0; ki < k_used; ++ki) {
    const int slot = t * k_used + ki;
    const int eid = topk_ids[slot];
    const auto* db = static_cast<const std::uint8_t*>(layer_down_ptrs[eid]);
    const auto* dh = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(db);
    const float* eh = expert_hidden + static_cast<std::size_t>(slot) * static_cast<std::size_t>(ff_exp);
    const float dv = nvfp4_row_dot_warp(db + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(h) * (ff_exp >> 1),
                                        db + dh->scales_offset + static_cast<std::size_t>(h) * (ff_exp >> 4),
                                        dh->weight_scale_2, eh, ff_exp, lane);
    if (lane == 0) sum = fmaf(dv, topk_weights[slot], sum);
  }
  if (lane == 0) moe_out[static_cast<std::size_t>(t) * static_cast<std::size_t>(H) + h] = sum;
}

// Grouped tiled NVFP4 MoE gate+up+SwiGLU: amortizes expert weight loads across up to kGlm5MoeGroupTileT=16 tokens
// routed to the same expert (zero host-device sync, bitwise T-invariant).
__global__ void moe_gate_up_swiglu_nvfp4_grouped_kernel(const float* __restrict__ x,
                                                        const void* const* __restrict__ layer_gate_ptrs,
                                                        const void* const* __restrict__ layer_up_ptrs,
                                                        const std::int32_t* __restrict__ d_tiles,
                                                        const std::int32_t* __restrict__ d_total_tiles,
                                                        const std::int32_t* __restrict__ d_sorted_tok,
                                                        const std::int32_t* __restrict__ d_sorted_ti,
                                                        float* __restrict__ expert_hidden, int H, int ff_exp,
                                                        float limit) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_total_tiles) return;
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
  if (row >= ff_exp) return;

  const int eid = d_tiles[tile_idx * 3 + 0];
  const int start = d_tiles[tile_idx * 3 + 1];
  const int count = d_tiles[tile_idx * 3 + 2];
  if (count <= 0) return;

  const auto* gb = static_cast<const std::uint8_t*>(layer_gate_ptrs[eid]);
  const auto* ub = static_cast<const std::uint8_t*>(layer_up_ptrs[eid]);
  const auto* gh = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(gb);
  const auto* uh = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(ub);
  const std::uint8_t* gp = gb + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(row) * (H >> 1);
  const std::uint8_t* gs = gb + gh->scales_offset + static_cast<std::size_t>(row) * (H >> 4);
  const std::uint8_t* up = ub + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(row) * (H >> 1);
  const std::uint8_t* us = ub + uh->scales_offset + static_cast<std::size_t>(row) * (H >> 4);
  const float gs2 = gh->weight_scale_2;
  const float us2 = uh->weight_scale_2;

  float g_acc[kGlm5MoeGroupTileT];
  float u_acc[kGlm5MoeGroupTileT];
  int toks[kGlm5MoeGroupTileT];
  for (int i = 0; i < count; ++i) {
    g_acc[i] = 0.0f;
    u_acc[i] = 0.0f;
    toks[i] = d_sorted_tok[start + i];
  }

  const int n_blocks = H >> 4;
  for (int b = lane; b < n_blocks; b += 32) {
    const float geff = decode_e4m3fn_dev(gs[b]) * gs2;
    const float ueff = decode_e4m3fn_dev(us[b]) * us2;
    const int base_k = b << 4;

    const std::uint32_t gw0 = *reinterpret_cast<const std::uint32_t*>(gp + (b << 3));
    const std::uint32_t gw1 = *reinterpret_cast<const std::uint32_t*>(gp + (b << 3) + 4);
    const std::uint32_t uw0 = *reinterpret_cast<const std::uint32_t*>(up + (b << 3));
    const std::uint32_t uw1 = *reinterpret_cast<const std::uint32_t*>(up + (b << 3) + 4);
    std::uint32_t gh0[4], gh1[4], uh0[4], uh1[4];
    glm5_f16x2_from_e2m1x4(gw0, gh0);
    glm5_f16x2_from_e2m1x4(gw1, gh1);
    glm5_f16x2_from_e2m1x4(uw0, uh0);
    glm5_f16x2_from_e2m1x4(uw1, uh1);

    float gwf[16], uwf[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gh0[i]));
      const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gh1[i]));
      const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&uh0[i]));
      const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&uh1[i]));
      gwf[2 * i] = g0.x;
      gwf[2 * i + 1] = g0.y;
      gwf[8 + 2 * i] = g1.x;
      gwf[8 + 2 * i + 1] = g1.y;
      uwf[2 * i] = u0.x;
      uwf[2 * i + 1] = u0.y;
      uwf[8 + 2 * i] = u1.x;
      uwf[8 + 2 * i + 1] = u1.y;
    }

    for (int i = 0; i < count; ++i) {
      const float* xr = x + static_cast<std::size_t>(toks[i]) * static_cast<std::size_t>(H) + base_k;
      float gb_sum = 0.0f;
      float ub_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float xv = xr[k];
        gb_sum = fmaf(gwf[k], xv, gb_sum);
        ub_sum = fmaf(uwf[k], xv, ub_sum);
      }
      g_acc[i] = fmaf(gb_sum, geff, g_acc[i]);
      u_acc[i] = fmaf(ub_sum, ueff, u_acc[i]);
    }
  }

  for (int i = 0; i < count; ++i) {
    const float gv = warp_reduce_sum_tc(g_acc[i]);
    const float uv = warp_reduce_sum_tc(u_acc[i]);
    if (lane == 0) {
      const int ti = d_sorted_ti[start + i];
      expert_hidden[static_cast<std::size_t>(ti) * static_cast<std::size_t>(ff_exp) + row] =
          clamp_sym_tc(silu_tc(gv) * uv, limit);
    }
  }
}

__global__ void moe_down_nvfp4_grouped_slots_kernel(const float* __restrict__ expert_hidden,
                                                    const void* const* __restrict__ layer_down_ptrs,
                                                    const std::int32_t* __restrict__ d_tiles,
                                                    const std::int32_t* __restrict__ d_total_tiles,
                                                    const std::int32_t* __restrict__ d_sorted_ti,
                                                    float* __restrict__ d_down_slots, int H, int ff_exp) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_total_tiles) return;
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
  if (h >= H) return;

  const int eid = d_tiles[tile_idx * 3 + 0];
  const int start = d_tiles[tile_idx * 3 + 1];
  const int count = d_tiles[tile_idx * 3 + 2];
  if (count <= 0) return;

  const auto* db = static_cast<const std::uint8_t*>(layer_down_ptrs[eid]);
  const auto* dh = reinterpret_cast<const Glm5Nvfp4BundleHeader*>(db);
  const std::uint8_t* dp = db + sizeof(Glm5Nvfp4BundleHeader) + static_cast<std::size_t>(h) * (ff_exp >> 1);
  const std::uint8_t* ds = db + dh->scales_offset + static_cast<std::size_t>(h) * (ff_exp >> 4);
  const float ds2 = dh->weight_scale_2;

  float acc[kGlm5MoeGroupTileT];
  int tis[kGlm5MoeGroupTileT];
  for (int i = 0; i < count; ++i) {
    acc[i] = 0.0f;
    tis[i] = d_sorted_ti[start + i];
  }

  const int n_blocks = ff_exp >> 4;
  for (int b = lane; b < n_blocks; b += 32) {
    const float deff = decode_e4m3fn_dev(ds[b]) * ds2;
    const int base_k = b << 4;
    const std::uint32_t w0 = *reinterpret_cast<const std::uint32_t*>(dp + (b << 3));
    const std::uint32_t w1 = *reinterpret_cast<const std::uint32_t*>(dp + (b << 3) + 4);
    std::uint32_t h0[4], h1[4];
    glm5_f16x2_from_e2m1x4(w0, h0);
    glm5_f16x2_from_e2m1x4(w1, h1);
    float wf[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&h0[i]));
      const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&h1[i]));
      wf[2 * i] = d0.x;
      wf[2 * i + 1] = d0.y;
      wf[8 + 2 * i] = d1.x;
      wf[8 + 2 * i + 1] = d1.y;
    }
    for (int i = 0; i < count; ++i) {
      const float* eh = expert_hidden + static_cast<std::size_t>(tis[i]) * static_cast<std::size_t>(ff_exp) + base_k;
      float bsum = 0.0f;
#pragma unroll
      for (int k = 0; k < 16; ++k) bsum = fmaf(wf[k], eh[k], bsum);
      acc[i] = fmaf(bsum, deff, acc[i]);
    }
  }
  for (int i = 0; i < count; ++i) {
    const float dv = warp_reduce_sum_tc(acc[i]);
    if (lane == 0) {
      d_down_slots[static_cast<std::size_t>(tis[i]) * static_cast<std::size_t>(H) + h] = dv;
    }
  }
}

__global__ void moe_down_reduce_slots_kernel(const float* __restrict__ d_down_slots,
                                             const float* __restrict__ topk_weights, float* __restrict__ moe_out, int T,
                                             int H, int k_used) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  if (idx >= total) return;
  const int t = static_cast<int>(idx / static_cast<std::size_t>(H));
  const int h = static_cast<int>(idx - static_cast<std::size_t>(t) * static_cast<std::size_t>(H));
  float sum = 0.0f;
  for (int ki = 0; ki < k_used; ++ki) {
    const int slot = t * k_used + ki;
    sum = fmaf(d_down_slots[static_cast<std::size_t>(slot) * static_cast<std::size_t>(H) + h], topk_weights[slot], sum);
  }
  moe_out[idx] = sum;
}

bool run_cublaslt_bf16_gemm(cublasLtHandle_t handle, void* workspace, std::size_t workspace_bytes,
                            const void* w_bf16_rowmajor, const void* x_bf16_rowmajor, float* y_f32_rowmajor,
                            const float* alpha_ptr, const float* beta_ptr, bool pointer_mode_device, int T, int N,
                            int K, cudaStream_t stream) {
  // Row-major Y[T, N] = X[T, K] @ W[N, K]^T is identical to column-major:
  //   Y_col[N, T] = (W_col[K, N])^T @ X_col[K, T]
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
  struct DescGuard {
    cublasLtMatmulDesc_t* op;
    cublasLtMatrixLayout_t* a;
    cublasLtMatrixLayout_t* b;
    cublasLtMatrixLayout_t* c;
    ~DescGuard() {
      if (*c) cublasLtMatrixLayoutDestroy(*c);
      if (*b) cublasLtMatrixLayoutDestroy(*b);
      if (*a) cublasLtMatrixLayoutDestroy(*a);
      if (*op) cublasLtMatmulDescDestroy(*op);
    }
  } guard{&op_desc, &a_desc, &b_desc, &c_desc};

  check_cublas_tc(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate");
  const cublasOperation_t op_a = CUBLAS_OP_T;
  const cublasOperation_t op_b = CUBLAS_OP_N;
  check_cublas_tc(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)),
                  "SetAttr TRANSA");
  check_cublas_tc(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)),
                  "SetAttr TRANSB");
  if (pointer_mode_device) {
    const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
    check_cublas_tc(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)),
                    "SetAttr POINTER_MODE");
  }

  check_cublas_tc(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K), "Layout A");
  check_cublas_tc(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, T, K), "Layout B");
  check_cublas_tc(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32F, N, T, N), "Layout C");

  cublasLtMatmulPreference_t pref = nullptr;
  check_cublas_tc(cublasLtMatmulPreferenceCreate(&pref), "PrefCreate");
  struct PrefGuard {
    cublasLtMatmulPreference_t* p;
    ~PrefGuard() {
      if (*p) cublasLtMatmulPreferenceDestroy(*p);
    }
  } pguard{&pref};
  check_cublas_tc(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                       &workspace_bytes, sizeof(workspace_bytes)),
                  "PrefWorkspace");

  cublasLtMatmulHeuristicResult_t heur{};
  int returned = 0;
  const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1,
                                                           &heur, &returned);
  if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
    return false;
  }
  check_cublas_tc(cublasLtMatmul(handle, op_desc, alpha_ptr, w_bf16_rowmajor, a_desc, x_bf16_rowmajor, b_desc,
                                 beta_ptr, y_f32_rowmajor, c_desc, y_f32_rowmajor, c_desc, &heur.algo, workspace,
                                 workspace_bytes, stream),
                  "cublasLtMatmul");
  return true;
}

}  // namespace

int glm5_tc_device_arch(int device_id) {
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_id) != cudaSuccess) {
    return 0;
  }
  return major * 10 + minor;
}

bool glm5_tc_env_enabled() noexcept {
  const char* v = std::getenv("INGINE_GLM5_TC");
  if (v == nullptr || *v == '\0') return true;
  return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
}

void glm5_cuda_dequant_nvfp4_bundle_f32(const void* bundle_dev, float* dst_f32, int out_dim, int in_dim,
                                        cudaStream_t stream) {
  if (out_dim <= 0 || in_dim <= 0 || (in_dim % 16) != 0) {
    throw std::invalid_argument("glm5_cuda_dequant_nvfp4_bundle_f32: invalid dimensions");
  }
  const std::size_t total_blocks = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim >> 4);
  const unsigned grid = static_cast<unsigned>((total_blocks + kBlockSize - 1) / kBlockSize);
  dequant_nvfp4_bundle_to_f32_kernel<<<grid, kBlockSize, 0, stream>>>(
      static_cast<const std::uint8_t*>(bundle_dev), dst_f32, out_dim, in_dim);
  check_launch_tc("glm5_cuda_dequant_nvfp4_bundle_f32");
}

void glm5_cuda_linear_nvfp4_direct(const void* bundle_dev, const float* x_f32, float* y_f32, int T, int out_dim,
                                   int in_dim, cudaStream_t stream) {
  if (T <= 0 || out_dim <= 0 || in_dim <= 0 || (in_dim % 16) != 0) {
    throw std::invalid_argument("glm5_cuda_linear_nvfp4_direct: invalid dimensions");
  }
  if (T == 1) {
    const unsigned gx = static_cast<unsigned>((out_dim + 3) / 4);
    linear_nvfp4_t1_kernel<<<gx, 128, 0, stream>>>(
        static_cast<const std::uint8_t*>(bundle_dev), x_f32, y_f32, out_dim, in_dim);
  } else if (T <= 4) {
    const unsigned gx = static_cast<unsigned>((out_dim + kWarpsPerBlock - 1) / kWarpsPerBlock);
    linear_nvfp4_tiled_kernel<4><<<dim3(gx, 1), kBlockSize, 0, stream>>>(
        static_cast<const std::uint8_t*>(bundle_dev), x_f32, y_f32, T, out_dim, in_dim);
  } else {
    const unsigned gx = static_cast<unsigned>((out_dim + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const unsigned gy = static_cast<unsigned>((T + 7) / 8);
    linear_nvfp4_tiled_kernel<8><<<dim3(gx, gy), kBlockSize, 0, stream>>>(
        static_cast<const std::uint8_t*>(bundle_dev), x_f32, y_f32, T, out_dim, in_dim);
  }
  check_launch_tc("glm5_cuda_linear_nvfp4_direct");
}

void glm5_cuda_moe_gate_up_swiglu_nvfp4_ptrs(const float* x, const void* const* gate_ptrs, const void* const* up_ptrs,
                                             float* expert_hidden, int T, int H, int k_used, int ff_exp, float limit,
                                             cudaStream_t stream) {
  const int total_warps = T * k_used * ff_exp;
  const int blk = (T == 1) ? 128 : kBlockSize;
  const int wpb = blk >> 5;
  const unsigned grid = static_cast<unsigned>((total_warps + wpb - 1) / wpb);
  moe_gate_up_swiglu_nvfp4_ptrs_kernel<<<grid, blk, 0, stream>>>(x, gate_ptrs, up_ptrs, expert_hidden, T, H,
                                                                 k_used, ff_exp, limit);
  check_launch_tc("glm5_cuda_moe_gate_up_swiglu_nvfp4_ptrs");
}

void glm5_cuda_moe_down_accum_nvfp4_ptrs(const float* expert_hidden, const float* topk_weights,
                                         const void* const* down_ptrs, float* moe_out, int T, int H, int k_used,
                                         int ff_exp, cudaStream_t stream) {
  const int total_warps = T * H;
  const int blk = (T == 1) ? 128 : kBlockSize;
  const int wpb = blk >> 5;
  const unsigned grid = static_cast<unsigned>((total_warps + wpb - 1) / wpb);
  moe_down_accum_nvfp4_ptrs_kernel<<<grid, blk, 0, stream>>>(expert_hidden, topk_weights, down_ptrs, moe_out, T,
                                                             H, k_used, ff_exp);
  check_launch_tc("glm5_cuda_moe_down_accum_nvfp4_ptrs");
}

void glm5_cuda_moe_gate_up_swiglu_nvfp4_indexed(const float* x, const std::int32_t* topk_ids,
                                                const void* const* layer_gate_ptrs, const void* const* layer_up_ptrs,
                                                float* expert_hidden, int T, int H, int k_used, int ff_exp, float limit,
                                                cudaStream_t stream) {
  const int total_warps = T * k_used * ff_exp;
  const int blk = (T == 1) ? 128 : kBlockSize;
  const int wpb = blk >> 5;
  const unsigned grid = static_cast<unsigned>((total_warps + wpb - 1) / wpb);
  moe_gate_up_swiglu_nvfp4_indexed_kernel<<<grid, blk, 0, stream>>>(
      x, topk_ids, layer_gate_ptrs, layer_up_ptrs, expert_hidden, T, H, k_used, ff_exp, limit);
  check_launch_tc("glm5_cuda_moe_gate_up_swiglu_nvfp4_indexed");
}

void glm5_cuda_moe_down_accum_nvfp4_indexed(const float* expert_hidden, const std::int32_t* topk_ids,
                                            const float* topk_weights, const void* const* layer_down_ptrs,
                                            float* moe_out, int T, int H, int k_used, int ff_exp, cudaStream_t stream) {
  const int total_warps = T * H;
  const int blk = (T == 1) ? 128 : kBlockSize;
  const int wpb = blk >> 5;
  const unsigned grid = static_cast<unsigned>((total_warps + wpb - 1) / wpb);
  moe_down_accum_nvfp4_indexed_kernel<<<grid, blk, 0, stream>>>(
      expert_hidden, topk_ids, topk_weights, layer_down_ptrs, moe_out, T, H, k_used, ff_exp);
  check_launch_tc("glm5_cuda_moe_down_accum_nvfp4_indexed");
}

void glm5_cuda_moe_gate_up_swiglu_nvfp4_grouped(const float* x, const void* const* layer_gate_ptrs,
                                                const void* const* layer_up_ptrs, const std::int32_t* d_tiles,
                                                const std::int32_t* d_total_tiles, int max_tiles,
                                                const std::int32_t* d_sorted_tok, const std::int32_t* d_sorted_ti,
                                                float* expert_hidden, int H, int /*k_used*/, int ff_exp, float limit,
                                                cudaStream_t stream) {
  if (max_tiles <= 0) return;
  const unsigned gx = static_cast<unsigned>((ff_exp + kWarpsPerBlock - 1) / kWarpsPerBlock);
  moe_gate_up_swiglu_nvfp4_grouped_kernel<<<dim3(gx, static_cast<unsigned>(max_tiles)), kBlockSize, 0, stream>>>(
      x, layer_gate_ptrs, layer_up_ptrs, d_tiles, d_total_tiles, d_sorted_tok, d_sorted_ti, expert_hidden, H, ff_exp,
      limit);
  check_launch_tc("glm5_cuda_moe_gate_up_swiglu_nvfp4_grouped");
}

void glm5_cuda_moe_down_nvfp4_grouped(const float* expert_hidden, const float* topk_weights,
                                      const void* const* layer_down_ptrs, const std::int32_t* d_tiles,
                                      const std::int32_t* d_total_tiles, int max_tiles,
                                      const std::int32_t* d_sorted_ti, float* d_down_slots, float* moe_out, int T,
                                      int H, int k_used, int ff_exp, cudaStream_t stream) {
  if (max_tiles <= 0) return;
  const unsigned gx = static_cast<unsigned>((H + kWarpsPerBlock - 1) / kWarpsPerBlock);
  moe_down_nvfp4_grouped_slots_kernel<<<dim3(gx, static_cast<unsigned>(max_tiles)), kBlockSize, 0, stream>>>(
      expert_hidden, layer_down_ptrs, d_tiles, d_total_tiles, d_sorted_ti, d_down_slots, H, ff_exp);
  check_launch_tc("glm5_cuda_moe_down_nvfp4_grouped_slots");

  const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  const unsigned rg = static_cast<unsigned>((total + kBlockSize - 1) / kBlockSize);
  moe_down_reduce_slots_kernel<<<rg, kBlockSize, 0, stream>>>(d_down_slots, topk_weights, moe_out, T, H, k_used);
  check_launch_tc("glm5_cuda_moe_down_nvfp4_reduce");
}

Glm5TcContext::Glm5TcContext(int device_id)
    : device_id_(device_id), arch_(glm5_tc_device_arch(device_id)), tc_enabled_(glm5_tc_env_enabled()) {
  if (tc_enabled_ && arch_ >= 80) {
    int prev_dev = 0;
    bool restore_dev = false;
    if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id_) {
      if (cudaSetDevice(device_id_) == cudaSuccess) restore_dev = true;
    }
    try {
      if (cublasLtCreate(&lt_handle_) == CUBLAS_STATUS_SUCCESS) {
        lt_workspace_ = ingine::DeviceBuffer(kLtWorkspaceBytes);
        d_zero_f32_ = ingine::DeviceBuffer(sizeof(float));
        const float z = 0.0f;
        d_zero_f32_.copy_from_host(&z, sizeof(float));
      } else {
        lt_handle_ = nullptr;
      }
    } catch (...) {
      if (lt_handle_ != nullptr) {
        (void)cublasLtDestroy(lt_handle_);
        lt_handle_ = nullptr;
      }
      if (restore_dev) (void)cudaSetDevice(prev_dev);
      throw;
    }
    if (restore_dev) (void)cudaSetDevice(prev_dev);
  }
}

Glm5TcContext::~Glm5TcContext() {
  int prev_dev = 0;
  bool restore_dev = false;
  if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id_) {
    if (cudaSetDevice(device_id_) == cudaSuccess) restore_dev = true;
  }
  release_scratch();
  d_zero_f32_ = ingine::DeviceBuffer{};
  lt_workspace_ = ingine::DeviceBuffer{};
  if (lt_handle_ != nullptr) {
    (void)cublasLtDestroy(lt_handle_);
    lt_handle_ = nullptr;
  }
  if (restore_dev) (void)cudaSetDevice(prev_dev);
}

void Glm5TcContext::release_scratch() {
  x_bf16_ = ingine::DeviceBuffer{};
  w_bf16_ = ingine::DeviceBuffer{};
}

void Glm5TcContext::ensure_x_bf16(std::size_t elems) {
  const std::size_t need = elems * sizeof(std::uint16_t);
  if (need > x_bf16_.bytes) x_bf16_ = ingine::DeviceBuffer(need);
}

void Glm5TcContext::ensure_w_bf16(std::size_t elems) {
  const std::size_t need = elems * sizeof(std::uint16_t);
  if (need > w_bf16_.bytes) w_bf16_ = ingine::DeviceBuffer(need);
}

void Glm5TcContext::linear_bf16(const void* w_bf16, const float* x_f32, float* y_f32, int T, int out_dim, int in_dim,
                                cudaStream_t stream) {
  // Keep small decode batches (T < 8, including B=1..4) on the FP32-activation warp kernel so B=1 and B=4
  // decode share identical numeric precision and skip per-call cuBLASLt heuristic overhead; use TC for T >= 8 prefill.
  if (!tc_bf16_supported() || T < 8) {
    glm5_cuda_linear_quant(30u, w_bf16, x_f32, y_f32, T, out_dim, in_dim, stream);
    return;
  }
  const std::size_t x_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(in_dim);
  ensure_x_bf16(x_elems);
  const unsigned gx = static_cast<unsigned>((x_elems + kBlockSize - 1) / kBlockSize);
  cast_f32_to_bf16_kernel<<<gx, kBlockSize, 0, stream>>>(x_f32, static_cast<std::uint16_t*>(x_bf16_.p), x_elems);
  check_launch_tc("Glm5TcContext::cast_f32_to_bf16");

  const float alpha = 1.0f;
  const float beta = 0.0f;
  if (!run_cublaslt_bf16_gemm(lt_handle_, lt_workspace_.p, lt_workspace_.bytes, w_bf16, x_bf16_.p, y_f32, &alpha,
                              &beta, /*pointer_mode_device=*/false, T, out_dim, in_dim, stream)) {
    glm5_cuda_linear_quant(30u, w_bf16, x_f32, y_f32, T, out_dim, in_dim, stream);
  }
}

void Glm5TcContext::linear_nvfp4(const void* bundle_dev, const float* x_f32, float* y_f32, int T, int out_dim,
                                 int in_dim, cudaStream_t stream) {
  // For prefill chunks (T >= 8) on SM>=80 (including B300 sm_103a / PRO 6000 sm_120a),
  // dequantize E2M1 -> BF16 into scratch and run full Tensor Core cublasLtMatmul with device-side weight_scale_2.
  if (!tc_bf16_supported() || T < 8 || (in_dim % 16) != 0) {
    glm5_cuda_linear_nvfp4_direct(bundle_dev, x_f32, y_f32, T, out_dim, in_dim, stream);
    return;
  }
  const std::size_t x_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(in_dim);
  const std::size_t w_elems = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim);
  ensure_x_bf16(x_elems);
  ensure_w_bf16(w_elems);

  const unsigned gx = static_cast<unsigned>((x_elems + kBlockSize - 1) / kBlockSize);
  cast_f32_to_bf16_kernel<<<gx, kBlockSize, 0, stream>>>(x_f32, static_cast<std::uint16_t*>(x_bf16_.p), x_elems);
  check_launch_tc("Glm5TcContext::linear_nvfp4 cast_x");

  const std::size_t total_blocks = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim >> 4);
  const unsigned gw = static_cast<unsigned>((total_blocks + kBlockSize - 1) / kBlockSize);
  dequant_nvfp4_bundle_to_bf16_unscaled2_kernel<<<gw, kBlockSize, 0, stream>>>(
      static_cast<const std::uint8_t*>(bundle_dev), static_cast<std::uint16_t*>(w_bf16_.p), out_dim, in_dim);
  check_launch_tc("Glm5TcContext::linear_nvfp4 dequant_w");

  // Zero-sync device-side alpha pointing directly to Glm5Nvfp4BundleHeader::weight_scale_2 inside bundle_dev.
  const auto* hdr_dev = static_cast<const Glm5Nvfp4BundleHeader*>(bundle_dev);
  if (!run_cublaslt_bf16_gemm(lt_handle_, lt_workspace_.p, lt_workspace_.bytes, w_bf16_.p, x_bf16_.p, y_f32,
                              &hdr_dev->weight_scale_2, static_cast<const float*>(d_zero_f32_.p),
                              /*pointer_mode_device=*/true, T, out_dim, in_dim, stream)) {
    glm5_cuda_linear_nvfp4_direct(bundle_dev, x_f32, y_f32, T, out_dim, in_dim, stream);
  }
}

}  // namespace ingine::glm5
