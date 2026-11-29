// Device helpers shared by the DSpark draft and speculative-acceptance kernels.
#pragma once

#include "core/device.h"
#include "kernels/common/pdl.cuh"
#include "kernels/draft/rng.h"

#include "core/act.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <utility>

namespace ingine::kernels::draft {

__device__ __forceinline__ float bf_round(float x) { return act::round_act(x); }
__device__ __forceinline__ float bf(const ActT& x) { return act::to_float(x); }

// One element of a key/value cache: BF16, or E4M3 without a scale (nearest even, saturating at +-448).
__device__ __forceinline__ void store_cache(void* cache, size_t at, float x, bool fp8) {
  if (fp8) static_cast<__nv_fp8_storage_t*>(cache)[at] = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
  else static_cast<ActT*>(cache)[at] = act::from_float(x);
}
// 2 E4M3 (low 16 bits of u) -> BF16x2, exact: one cvt.rn.bf16x2.e4m3x2 on sm_120a, hw f16 on sm_89, portable on sm_86.
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t u) {
#if INGINE_ACT_FP16
  return act::e4m3x2_to_half2_bits(u);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
  uint32_t r;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(u)));
  return r;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<unsigned short>(u)));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __nv_bfloat162 b = __float22bfloat162_rn(f);
  return *reinterpret_cast<const uint32_t*>(&b);
#else
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u & 0xffffu), __NV_E4M3);
  const float2 f = __half22float2(__half2(h));
  const __nv_bfloat162 b = __float22bfloat162_rn(f);
  return *reinterpret_cast<const uint32_t*>(&b);
#endif
}

// 8 BF16 values (one uint4) -> 8 floats.
__device__ __forceinline__ void unpack8(const uint4& v, float* f) {
  act::unpack8(v, f);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Block-wide sum (blockDim.x a multiple of 32, <= 1024); every thread gets the total. `scratch` holds 33
// floats; contains two barriers, so consecutive calls may reuse it.
__device__ __forceinline__ float block_sum(float v, float* scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_sum(v);
  __syncthreads();  // a previous call's readers are done with scratch
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  float t = 0.f;
  for (int w = 0; w < nw; ++w) t += scratch[w];
  return t;
}
__device__ __forceinline__ float block_max(float v, float* scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  float t = -INFINITY;
  for (int w = 0; w < nw; ++w) t = fmaxf(t, scratch[w]);
  return t;
}

// Order-preserving map of a float to uint32 (larger float -> larger key; -0 sorts below +0).
__device__ __forceinline__ uint32_t float_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// (score, index) packed so that atomicMax / max picks the largest score and, among equal scores, the
// lowest index (torch.argmax returns the first maximum).
__device__ __forceinline__ unsigned long long pack_argmax(float score, uint32_t index) {
  return (static_cast<unsigned long long>(float_key(score)) << 32) | (0xffffffffu - index);
}
__device__ __forceinline__ uint32_t unpack_argmax_index(unsigned long long p) {
  return 0xffffffffu - static_cast<uint32_t>(p & 0xffffffffu);
}

// 16-byte weight load issued ahead of pdl_wait(): ld.global.cg in asm volatile, which ptxas keeps above the
// wait (it may sink .nc loads below it, see kernels/common/pdl.cuh), so the weights are in flight while the
// predecessor finishes.
__device__ __forceinline__ uint4 ld_weight(const void* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

// RoPE (cos, sin) helper: preserves bit-exact FP32 reference for pos < 1M, and switches to FP64 phase
// range-reduction modulo 2*pi for pos >= 1M so ultra-long contexts (>2^24 = 16,777,216 tokens) never
// collide on FP32 mantissa truncation or high-frequency angle rounding.
__device__ __forceinline__ void rope_cos_sin(int pos, int i, int head_dim, float theta, float& c, float& s) {
  if (pos < (1 << 20)) {
    const float inv = powf(theta, (-float(i) * 2.f) / float(head_dim));
    const float ang = __fmul_rn(float(pos), inv);
    c = cosf(ang);
    s = sinf(ang);
  } else {
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251436;
    constexpr double kTwoPi = 6.28318530717958647692528676655900577;
    const double inv = pow(double(theta), (-double(i) * 2.0) / double(head_dim));
    const double turns = double(pos) * inv * kInvTwoPi;
    const double ang = (turns - floor(turns)) * kTwoPi;
    c = static_cast<float>(cos(ang));
    s = static_cast<float>(sin(ang));
  }
}

// Launches `kernel` as a programmatic dependent of its stream predecessor (kernels/common/pdl.cuh). The
// kernel calls pdl_trigger() first and pdl_wait() before it touches data another kernel writes.
template <class... Params, class... Args>
void launch_pdl(void (*kernel)(Params...), dim3 grid, dim3 block, cudaStream_t stream, Args&&... args) {
  CUDA_CHECK(pdl_launch(kernel, grid, block, 0, stream, std::forward<Args>(args)...));
}

}  // namespace ingine::kernels::draft
