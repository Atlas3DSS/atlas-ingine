// Stage 4B (#899): Native Blackwell (sm_120a) Tensor Core projection kernels for Qwen3.8-27B-NVFP4 + DFlash2.
//
// Core PTX Tensor Core instructions compiled on sm_120a (__CUDA_ARCH__ >= 1200):
//   - mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (Target calibrated tensor-FP8)
//   - mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32   (Target NVFP4 W4A16 + DFlash2 scaled FP8 W8A16)
//
// Every kernel uses fixed ascending K-order MMA accumulation and fixed-order __fadd_rn split-K reduction with one
// unified (ng, warps, bk, split) per shape across ALL M=1..256 (M_TILES=1 for M<=16, M_TILES=4 for M>16).
#include "backends/qwen38/qwen38_tc_sm120.h"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#define TC_SM120_CUDA_CHECK(expr)                                                                             \
  do {                                                                                                        \
    const cudaError_t tc_sm120_err_ = (expr);                                                                 \
    if (tc_sm120_err_ != cudaSuccess) {                                                                       \
      (void)cudaGetLastError();                                                                               \
      throw std::runtime_error(std::string("qwen38_tc_sm120: ") + #expr + " failed at " + __FILE__ + ":" +    \
                               std::to_string(__LINE__) + ": " + cudaGetErrorString(tc_sm120_err_));          \
    }                                                                                                         \
  } while (0)

namespace ingine::backends::qwen38 {
namespace tc_sm120_detail {

// ---- Device helpers ----------------------------------------------------------------------------------------

__device__ __forceinline__ std::uint32_t h2mul(std::uint32_t a, std::uint32_t b) {
  std::uint32_t c;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
  return c;
}

// Decodes 2 packed E4M3FN bytes (in low 16 bits of `bytes`) into exact FP16x2 (handles subnormals & NaN 0x7f).
__device__ __forceinline__ std::uint32_t fp8pair_to_f16x2(std::uint32_t bytes) {
  const std::uint32_t v = ((bytes & 0x7fu) << 7) | ((bytes & 0x80u) << 8) | ((bytes & 0x7f00u) << 15) |
                          ((bytes & 0x8000u) << 16);
  std::uint32_t result = h2mul(v, 0x5c005c00u);  // * 2^8 (E4M3 bias 7 -> FP16 bias 15)
  if ((bytes & 0x7fu) == 0x7fu) result = (result & 0xffff0000u) | 0x7e00u;
  if ((bytes & 0x7f00u) == 0x7f00u) result = (result & 0xffffu) | 0x7e000000u;
  return result;
}

// Decodes 1 E4M3FN scale byte into replicated FP16x2 {s, s}.
__device__ __forceinline__ std::uint32_t fp8_scale_to_f16x2(std::uint32_t sc_byte) {
  const std::uint32_t s16 = fp8pair_to_f16x2(sc_byte & 0xffu) & 0xffffu;
  return s16 | (s16 << 16);
}

// Decodes 2 E2M1 nibbles (in low 8 bits of `byte`) into exact FP16x2 multiplied by FP16x2 `scale`.
// Because max |E2M1 * E4M3| = 6 * 448 = 2688 <= 65504 and min nonzero = 0.5 * 2^-9 = 2^-10 >= 2^-14,
// every E2M1 * E4M3 product is represented bit-exactly as a normal FP16 with zero rounding error.
__device__ __forceinline__ std::uint32_t fp4pair_to_f16x2(std::uint32_t byte, std::uint32_t scale_f16x2) {
  const std::uint32_t selector = ((byte & 7u) << 4) | ((byte & 0x70u) << 8);
  const std::uint32_t v =
      __byte_perm(0x3e3c3800u, 0x46444240u, selector) | ((byte & 8u) << 12) | ((byte & 0x80u) << 24);
  return h2mul(v, scale_f16x2);
}

// Round FP32 to E4M3FN byte (ties-to-even, clamped to [-448, 448], preserving NaN as 0x7f).
__device__ __forceinline__ std::uint8_t encode_e4m3fn(float x) {
  const std::uint32_t b = __float_as_uint(x);
  const std::uint32_t sign = (b >> 24) & 128u;
  if ((b & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint8_t>(sign | 127u);
  const float v = fminf(fabsf(x), 448.0f);
  if (v == 0.0f) return static_cast<std::uint8_t>(sign);
  int e = ilogbf(v);
  const int step = max(-9, e - 3);
  const int q = __float2int_rn(scalbnf(v, -step));
  const float rounded = scalbnf(static_cast<float>(q), step);
  if (rounded < 0x1p-6f) return static_cast<std::uint8_t>(sign | static_cast<std::uint32_t>(q));
  e = ilogbf(rounded);
  const int m = __float2int_rn(scalbnf(rounded, 3 - e)) - 8;
  return static_cast<std::uint8_t>(sign | static_cast<std::uint32_t>((e + 7) << 3) | static_cast<std::uint32_t>(m));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(float (&d)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                                                  std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                                                 std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// ---- Runtime compiled-arch probe ---------------------------------------------------------------------------

__global__ void probe_sm120_compiled_kernel(int* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  *out = __CUDA_ARCH__;
#else
  *out = 0;
#endif
}

// ---- Row-independent activation producers ------------------------------------------------------------------

__global__ void produce_e4m3_kernel(const float* __restrict__ x, std::uint8_t* __restrict__ y,
                                    float* __restrict__ inv, int m, int k, float input_scale) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < m) inv[i] = 1.0f;
  const std::int64_t total = static_cast<std::int64_t>(m) * k;
  if (i < total) {
    y[i] = encode_e4m3fn(__fdiv_rn(x[i], input_scale));
  }
}

__global__ void produce_f16_kernel(const float* __restrict__ x, __half* __restrict__ y, float* __restrict__ inv,
                                   int m, int k) {
  __shared__ float maxima[256];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  if (row >= m) return;
  const float* xr = x + static_cast<std::int64_t>(row) * k;
  float a = 0.0f;
  for (int c = t; c < k; c += 256) a = fmaxf(a, fabsf(xr[c]));
  maxima[t] = a;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) maxima[t] = fmaxf(maxima[t], maxima[t + s]);
    __syncthreads();
  }
  const int e = (maxima[0] > 0.0f && isfinite(maxima[0])) ? ilogbf(maxima[0]) : 14;
  const int shift = max(-126, min(126, 14 - e));
  if (t == 0) inv[row] = scalbnf(1.0f, -shift);
  __half* yr = y + static_cast<std::int64_t>(row) * k;
  for (int c = t; c < k; c += 256) yr[c] = __float2half_rn(scalbnf(xr[c], shift));
}

// ---- In-place-sized weight repacking kernels (0 extra resident weight VRAM) --------------------------------

// 1. Target calibrated FP8 (m16n8k32): N8 x K64 blocks -> 32 lanes x uint4 (16 bytes/lane = 512 bytes/block).
// Lane L (g = L>>2, t = L&3):
//   w.x = row (nw*8 + g), cols (kb*64 + 4*t .. +3)      [k-step 0, b0]
//   w.y = row (nw*8 + g), cols (kb*64 + 16 + 4*t .. +3) [k-step 0, b1]
//   w.z = row (nw*8 + g), cols (kb*64 + 32 + 4*t .. +3) [k-step 1, b0]
//   w.w = row (nw*8 + g), cols (kb*64 + 48 + 4*t .. +3) [k-step 1, b1]
__global__ void repack_fp8_m16n8k32_kernel(const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst,
                                           int n, int k) {
  const int kb_count = k / 64;
  const std::int64_t total_lanes = static_cast<std::int64_t>(n / 8) * kb_count * 32;
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total_lanes) return;
  const int lane = static_cast<int>(i & 31);
  const std::int64_t blk = i >> 5;
  const int kb = static_cast<int>(blk % kb_count);
  const int nw = static_cast<int>(blk / kb_count);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row = nw * 8 + g;
  const std::uint8_t* srow = src + static_cast<std::int64_t>(row) * k + kb * 64;
  uint4 w;
  w.x = *reinterpret_cast<const std::uint32_t*>(srow + 4 * t);
  w.y = *reinterpret_cast<const std::uint32_t*>(srow + 16 + 4 * t);
  w.z = *reinterpret_cast<const std::uint32_t*>(srow + 32 + 4 * t);
  w.w = *reinterpret_cast<const std::uint32_t*>(srow + 48 + 4 * t);
  reinterpret_cast<uint4*>(dst)[i] = w;
}

// 2. Target NVFP4 (m16n8k16): N8 x K128 blocks -> 32 lanes x uint4 (16 bytes/lane = 512 bytes/block = 8*64 raw bytes).
// Lane L (g = L>>2, t = L&3) across 8 K16 steps s=0..7:
//   step s uses byte0 = raw[row, kb*64 + 8*s + t]       (k = 16*s + 2*t, 2*t+1)
//               byte1 = raw[row, kb*64 + 8*s + 4 + t]   (k = 16*s + 8 + 2*t, 8+2*t+1)
// Packed into 4 uint32 words: word j (0..3) holds step 2j in low 16 bits and step 2j+1 in high 16 bits.
__global__ void repack_nvfp4_m16n8k16_kernel(const std::uint8_t* __restrict__ src_w, std::uint8_t* __restrict__ dst_w,
                                             int n, int k) {
  const int kb_count = k / 128;
  const std::int64_t total_lanes = static_cast<std::int64_t>(n / 8) * kb_count * 32;
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total_lanes) return;
  const int lane = static_cast<int>(i & 31);
  const std::int64_t blk = i >> 5;
  const int kb = static_cast<int>(blk % kb_count);
  const int nw = static_cast<int>(blk / kb_count);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row = nw * 8 + g;
  const std::uint8_t* srow = src_w + static_cast<std::int64_t>(row) * (k / 2) + kb * 64;
  auto pack2 = [&](int s0) -> std::uint32_t {
    const std::uint32_t a0 = srow[8 * s0 + t];
    const std::uint32_t a1 = srow[8 * s0 + 4 + t];
    const std::uint32_t b0 = srow[8 * (s0 + 1) + t];
    const std::uint32_t b1 = srow[8 * (s0 + 1) + 4 + t];
    return a0 | (a1 << 8) | (b0 << 16) | (b1 << 24);
  };
  uint4 w;
  w.x = pack2(0);
  w.y = pack2(2);
  w.z = pack2(4);
  w.w = pack2(6);
  reinterpret_cast<uint4*>(dst_w)[i] = w;
}

// NVFP4 scales: [N/8, K/128, 8] uint2 (each uint2 holds the 8 E4M3 scales for column nw*8+g across K128).
// Total bytes = (N/8)*(K/128)*8*8 = N*(K/16) == raw scale bytes identically.
__global__ void repack_nvfp4_scales_m16n8k16_kernel(const std::uint8_t* __restrict__ src_s,
                                                    std::uint8_t* __restrict__ dst_s, int n, int k) {
  const int kb_count = k / 128;
  const std::int64_t total_entries = static_cast<std::int64_t>(n / 8) * kb_count * 8;
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total_entries) return;
  const int g = static_cast<int>(i & 7);
  const std::int64_t blk = i >> 3;
  const int kb = static_cast<int>(blk % kb_count);
  const int nw = static_cast<int>(blk / kb_count);
  const int row = nw * 8 + g;
  const std::uint8_t* srow = src_s + static_cast<std::int64_t>(row) * (k / 16) + kb * 8;
  uint2 sc;
  sc.x = *reinterpret_cast<const std::uint32_t*>(srow);
  sc.y = *reinterpret_cast<const std::uint32_t*>(srow + 4);
  reinterpret_cast<uint2*>(dst_s)[i] = sc;
}

// 3. DFlash2 FP8 W8A16 (m16n8k16): N8 x K64 blocks -> 32 lanes x uint4 (16 bytes/lane = 512 bytes/block).
// Lane L (g = L>>2, t = L&3) across 4 K16 steps s=0..3:
//   word s = {row[16*s + 2*t], row[16*s + 2*t + 1], row[16*s + 8 + 2*t], row[16*s + 8 + 2*t + 1]}.
__global__ void repack_fp8_m16n8k16_kernel(const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst,
                                           int n, int k) {
  const int kb_count = k / 64;
  const std::int64_t total_lanes = static_cast<std::int64_t>(n / 8) * kb_count * 32;
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total_lanes) return;
  const int lane = static_cast<int>(i & 31);
  const std::int64_t blk = i >> 5;
  const int kb = static_cast<int>(blk % kb_count);
  const int nw = static_cast<int>(blk / kb_count);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row = nw * 8 + g;
  const std::uint8_t* srow = src + static_cast<std::int64_t>(row) * k + kb * 64;
  auto pack1 = [&](int s) -> std::uint32_t {
    const std::uint32_t lo = *reinterpret_cast<const std::uint16_t*>(srow + 16 * s + 2 * t);
    const std::uint32_t hi = *reinterpret_cast<const std::uint16_t*>(srow + 16 * s + 8 + 2 * t);
    return lo | (hi << 16);
  };
  uint4 w;
  w.x = pack1(0);
  w.y = pack1(1);
  w.z = pack1(2);
  w.w = pack1(3);
  reinterpret_cast<uint4*>(dst)[i] = w;
}

// ---- Portable inverse dequant-to-BF16 kernels (0-ULP match with row-major qwen38_cuda_dequant_*_to_bf16) ---

__device__ __forceinline__ std::uint16_t f32_to_bf16_rn_bits(float x) {
  std::uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float decode_e4m3fn_f32(std::uint8_t bits) {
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

__device__ __forceinline__ void store_f16x2_as_bf16_pair(std::uint32_t h2, std::uint16_t* dst) {
  const __half2 hh = *reinterpret_cast<const __half2*>(&h2);
  const float2 f = __half22float2(hh);
  dst[0] = f32_to_bf16_rn_bits(f.x);
  dst[1] = f32_to_bf16_rn_bits(f.y);
}

__device__ __forceinline__ float decode_e2m1_f32(std::uint8_t nibble) {
  static constexpr float kTable[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kTable[nibble & 0x0fu];
}

__global__ void dequant_fp8_m16n8k32_to_bf16_kernel(const uint4* __restrict__ w_repacked, int n, int k,
                                                    std::uint16_t* __restrict__ out_bf16, bool aligned4) {
  // Stage each warp's [8 rows x 64 K] tile in SMEM so global stores issue coalesced 128-byte rows.
  __shared__ std::uint16_t smem[8][8][64];
  const int kb_count = k / 64;
  const std::int64_t total_blks = static_cast<std::int64_t>(n / 8) * kb_count;
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::int64_t blk = static_cast<std::int64_t>(blockIdx.x) * 8 + warp_id;
  if (blk >= total_blks) return;

  const int kb = static_cast<int>(blk % kb_count);
  const int nw = static_cast<int>(blk / kb_count);
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint4 w = w_repacked[blk * 32 + lane];

  std::uint16_t* srow = smem[warp_id][g];
  auto put4 = [&](int off, std::uint32_t p) {
    store_f16x2_as_bf16_pair(fp8pair_to_f16x2(p & 0xffffu), srow + off);
    store_f16x2_as_bf16_pair(fp8pair_to_f16x2(p >> 16), srow + off + 2);
  };
  put4(4 * t, w.x);
  put4(16 + 4 * t, w.y);
  put4(32 + 4 * t, w.z);
  put4(48 + 4 * t, w.w);
  __syncwarp();

  const std::size_t col_base = static_cast<std::size_t>(kb) * 64u;
  const int c2 = 2 * lane;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    std::uint16_t* dst =
        out_bf16 + static_cast<std::size_t>(nw * 8 + r) * static_cast<std::size_t>(k) + col_base + c2;
    const std::uint16_t h0 = smem[warp_id][r][c2 + 0];
    const std::uint16_t h1 = smem[warp_id][r][c2 + 1];
    if (aligned4) {
      *reinterpret_cast<std::uint32_t*>(dst) =
          static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16);
    } else {
      dst[0] = h0;
      dst[1] = h1;
    }
  }
}

__global__ void unpack_fp8_m16n8k32_to_rowmajor_kernel(const uint4* __restrict__ w_repacked, int n, int k,
                                                       std::uint8_t* __restrict__ out_u8, bool aligned2) {
  __shared__ std::uint8_t smem[8][8][64];
  const int kb_count = k / 64;
  const std::int64_t total_blks = static_cast<std::int64_t>(n / 8) * kb_count;
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::int64_t blk = static_cast<std::int64_t>(blockIdx.x) * 8 + warp_id;
  if (blk >= total_blks) return;

  const int kb = static_cast<int>(blk % kb_count);
  const int nw = static_cast<int>(blk / kb_count);
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint4 w = w_repacked[blk * 32 + lane];
  std::uint8_t* srow = smem[warp_id][g];
  auto put4 = [&](int off, std::uint32_t p) {
    srow[off + 0] = static_cast<std::uint8_t>(p & 0xffu);
    srow[off + 1] = static_cast<std::uint8_t>((p >> 8) & 0xffu);
    srow[off + 2] = static_cast<std::uint8_t>((p >> 16) & 0xffu);
    srow[off + 3] = static_cast<std::uint8_t>((p >> 24) & 0xffu);
  };
  put4(4 * t, w.x);
  put4(16 + 4 * t, w.y);
  put4(32 + 4 * t, w.z);
  put4(48 + 4 * t, w.w);
  __syncwarp();

  const std::size_t col_base = static_cast<std::size_t>(kb) * 64u;
  const int c2 = 2 * lane;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    std::uint8_t* dst =
        out_u8 + static_cast<std::size_t>(nw * 8 + r) * static_cast<std::size_t>(k) + col_base + c2;
    const std::uint8_t b0 = smem[warp_id][r][c2 + 0];
    const std::uint8_t b1 = smem[warp_id][r][c2 + 1];
    if (aligned2) {
      *reinterpret_cast<std::uint16_t*>(dst) =
          static_cast<std::uint16_t>(b0) | (static_cast<std::uint16_t>(b1) << 8);
    } else {
      dst[0] = b0;
      dst[1] = b1;
    }
  }
}

__global__ void dequant_nvfp4_m16n8k16_to_bf16_kernel(const uint4* __restrict__ w_repacked,
                                                      const uint2* __restrict__ s_repacked, int n, int k,
                                                      std::uint16_t* __restrict__ out_bf16, bool aligned8) {
  // Stage each warp's [8 rows x 128 K] tile in SMEM so global stores issue coalesced 256-byte rows.
  __shared__ std::uint16_t smem[8][8][128];
  const int kb_count = k / 128;
  const std::int64_t total_blks = static_cast<std::int64_t>(n / 8) * kb_count;
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::int64_t blk = static_cast<std::int64_t>(blockIdx.x) * 8 + warp_id;
  if (blk >= total_blks) return;

  const int kb = static_cast<int>(blk % kb_count);
  const int nw = static_cast<int>(blk / kb_count);
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint4 w = w_repacked[blk * 32 + lane];
  const uint2 sc = s_repacked[blk * 8 + g];

  std::uint16_t* srow = smem[warp_id][g];
  auto put_two_steps = [&](int s0, std::uint32_t word, std::uint8_t sc_b0, std::uint8_t sc_b1) {
    const std::uint32_t sc0_h2 = fp8_scale_to_f16x2(sc_b0);
    const std::uint32_t sc1_h2 = fp8_scale_to_f16x2(sc_b1);
    const int o0 = 16 * s0;
    const int o1 = 16 * (s0 + 1);
    store_f16x2_as_bf16_pair(fp4pair_to_f16x2(word & 0xffu, sc0_h2), srow + o0 + 2 * t);
    store_f16x2_as_bf16_pair(fp4pair_to_f16x2((word >> 8) & 0xffu, sc0_h2), srow + o0 + 8 + 2 * t);
    store_f16x2_as_bf16_pair(fp4pair_to_f16x2((word >> 16) & 0xffu, sc1_h2), srow + o1 + 2 * t);
    store_f16x2_as_bf16_pair(fp4pair_to_f16x2((word >> 24) & 0xffu, sc1_h2), srow + o1 + 8 + 2 * t);
  };
  put_two_steps(0, w.x, static_cast<std::uint8_t>(sc.x & 0xffu), static_cast<std::uint8_t>((sc.x >> 8) & 0xffu));
  put_two_steps(2, w.y, static_cast<std::uint8_t>((sc.x >> 16) & 0xffu),
                static_cast<std::uint8_t>((sc.x >> 24) & 0xffu));
  put_two_steps(4, w.z, static_cast<std::uint8_t>(sc.y & 0xffu), static_cast<std::uint8_t>((sc.y >> 8) & 0xffu));
  put_two_steps(6, w.w, static_cast<std::uint8_t>((sc.y >> 16) & 0xffu),
                static_cast<std::uint8_t>((sc.y >> 24) & 0xffu));
  __syncwarp();

  const std::size_t col_base = static_cast<std::size_t>(kb) * 128u;
  const int c4 = 4 * lane;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    std::uint16_t* dst =
        out_bf16 + static_cast<std::size_t>(nw * 8 + r) * static_cast<std::size_t>(k) + col_base + c4;
    const std::uint16_t h0 = smem[warp_id][r][c4 + 0];
    const std::uint16_t h1 = smem[warp_id][r][c4 + 1];
    const std::uint16_t h2 = smem[warp_id][r][c4 + 2];
    const std::uint16_t h3 = smem[warp_id][r][c4 + 3];
    if (aligned8) {
      *reinterpret_cast<uint2*>(dst) =
          make_uint2(static_cast<unsigned int>(h0) | (static_cast<unsigned int>(h1) << 16),
                     static_cast<unsigned int>(h2) | (static_cast<unsigned int>(h3) << 16));
    } else {
      dst[0] = h0;
      dst[1] = h1;
      dst[2] = h2;
      dst[3] = h3;
    }
  }
}

// ---- Fixed-order __fadd_rn split-K epilogue kernel ---------------------------------------------------------

__global__ void finish_split_f32_kernel(const float* __restrict__ partial, const float* __restrict__ inv,
                                        const float* __restrict__ column_gains, float gain, float* __restrict__ y,
                                        int m, int n, int split) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t mn = static_cast<std::int64_t>(m) * n;
  if (i >= mn) return;
  float v = 0.0f;
  for (int s = 0; s < split; ++s) {
    v = __fadd_rn(v, partial[static_cast<std::int64_t>(s) * mn + i]);
  }
  const int row = static_cast<int>(i / n);
  const int col = static_cast<int>(i % n);
  const float g = column_gains ? column_gains[col] : gain;
  y[i] = (v * inv[row]) * g;
}

// ---- Kernel 1: Target Calibrated Tensor-FP8 (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32) ----------

template <int MT, int NG, int W = 4>
__global__ __launch_bounds__(W * 32, 2) void gemm_fp8_m16n8k32_kernel(
    const std::uint8_t* __restrict__ x, const uint4* __restrict__ w, const float* __restrict__ inv, float gain,
    float* __restrict__ y, float* __restrict__ partial, int m, int n, int k, int split) {
  constexpr int kRows = MT * 16;
  constexpr int kBk = 64;
  constexpr int kLd = kBk + 16;  // 80 bytes: 16-byte aligned, avoids SMEM bank conflicts
  __shared__ __align__(16) std::uint8_t sa[2][kRows][kLd];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int m0 = blockIdx.y * kRows;
  if (m0 >= m) return;
  const int nw0 = (blockIdx.x * W + warp) * NG;
  const int kb_total = k / 64;
  const int kb_chunk = kb_total / split;
  const int kb_begin = blockIdx.z * kb_chunk;
  const int kb_end = kb_begin + kb_chunk;

  const uint4* wp[NG];
#pragma unroll
  for (int ni = 0; ni < NG; ++ni) {
    wp[ni] = w + (static_cast<std::int64_t>(nw0 + ni) * kb_total + kb_begin) * 32 + lane;
  }

  auto load_a = [&](int buf, int kb) {
    // kRows * (kBk / 16) = kRows * 4 uint4 loads.
    constexpr int kVecs = kRows * (kBk / 16);
#pragma unroll
    for (int idx = tid; idx < kVecs; idx += W * 32) {
      const int r = idx >> 2;
      const int c4 = idx & 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + r < m) {
        v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(m0 + r) * k + kb * 64 + c4 * 16));
      }
      *reinterpret_cast<uint4*>(&sa[buf][r][c4 * 16]) = v;
    }
  };

  float acc[MT][NG][4];
#pragma unroll
  for (int r = 0; r < MT; ++r)
#pragma unroll
    for (int ni = 0; ni < NG; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][ni][e] = 0.0f;

  load_a(0, kb_begin);
  uint4 wn[NG];
#pragma unroll
  for (int ni = 0; ni < NG; ++ni) wn[ni] = __ldg(wp[ni]);
  __syncthreads();

  int buf = 0;
  for (int kb = kb_begin; kb < kb_end; ++kb) {
    if (kb + 1 < kb_end) load_a(buf ^ 1, kb + 1);
    uint4 wc[NG];
#pragma unroll
    for (int ni = 0; ni < NG; ++ni) {
      wc[ni] = wn[ni];
      wp[ni] += 32;
      if (kb + 1 < kb_end) wn[ni] = __ldg(wp[ni]);
    }

    // K-step 0 (k = 0..31) and K-step 1 (k = 32..63), strictly ascending K order.
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_off = ks * 32;
#pragma unroll
      for (int r = 0; r < MT; ++r) {
        const int r0 = r * 16 + g;
        const int r1 = r0 + 8;
        const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r0][k_off + 4 * t]);
        const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r1][k_off + 4 * t]);
        const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r0][k_off + 16 + 4 * t]);
        const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r1][k_off + 16 + 4 * t]);
#pragma unroll
        for (int ni = 0; ni < NG; ++ni) {
          const std::uint32_t b0 = (ks == 0) ? wc[ni].x : wc[ni].z;
          const std::uint32_t b1 = (ks == 0) ? wc[ni].y : wc[ni].w;
          mma_m16n8k32_e4m3(acc[r][ni], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    __syncthreads();
    buf ^= 1;
  }

  const std::int64_t mn = static_cast<std::int64_t>(m) * n;
#pragma unroll
  for (int r = 0; r < MT; ++r) {
    const int row0 = m0 + r * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int ni = 0; ni < NG; ++ni) {
      const int col0 = (nw0 + ni) * 8 + 2 * t;
      const int col1 = col0 + 1;
      if (row0 < m) {
        const std::int64_t idx0 = static_cast<std::int64_t>(row0) * n + col0;
        if (split > 1) {
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx0] = acc[r][ni][0];
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx0 + 1] = acc[r][ni][1];
        } else {
          const float iv = inv[row0];
          y[idx0] = (acc[r][ni][0] * iv) * gain;
          y[idx0 + 1] = (acc[r][ni][1] * iv) * gain;
        }
      }
      if (row1 < m) {
        const std::int64_t idx1 = static_cast<std::int64_t>(row1) * n + col0;
        if (split > 1) {
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx1] = acc[r][ni][2];
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx1 + 1] = acc[r][ni][3];
        } else {
          const float iv = inv[row1];
          y[idx1] = (acc[r][ni][2] * iv) * gain;
          y[idx1 + 1] = (acc[r][ni][3] * iv) * gain;
        }
      }
      (void)col1;
    }
  }
}

// ---- Kernel 2: Target NVFP4 W4A16 (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) ----------------------

template <int MT, int NG, int W = 4>
__global__ __launch_bounds__(W * 32, 2) void gemm_nvfp4_w4a16_m16n8k16_kernel(
    const __half* __restrict__ x, const uint4* __restrict__ w, const uint2* __restrict__ scales,
    const float* __restrict__ inv, float gain, float* __restrict__ y, float* __restrict__ partial, int m, int n, int k,
    int split) {
  constexpr int kRows = MT * 16;
  constexpr int kBk = 128;
  constexpr int kLd = kBk + 8;  // 136 halves (272 bytes): 16-byte aligned, conflict-free
  __shared__ __align__(16) __half sa[2][kRows][kLd];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int m0 = blockIdx.y * kRows;
  if (m0 >= m) return;
  const int nw0 = (blockIdx.x * W + warp) * NG;
  const int kb_total = k / 128;
  const int kb_chunk = kb_total / split;
  const int kb_begin = blockIdx.z * kb_chunk;
  const int kb_end = kb_begin + kb_chunk;

  const uint4* wp[NG];
  const uint2* sp[NG];
#pragma unroll
  for (int ni = 0; ni < NG; ++ni) {
    const std::int64_t blk0 = static_cast<std::int64_t>(nw0 + ni) * kb_total + kb_begin;
    wp[ni] = w + blk0 * 32 + lane;
    sp[ni] = scales + blk0 * 8 + g;
  }

  auto load_a = [&](int buf, int kb) {
    // kRows * (kBk / 8) = kRows * 16 uint4 loads (8 halves = 16 bytes each).
    constexpr int kVecs = kRows * (kBk / 8);
#pragma unroll
    for (int idx = tid; idx < kVecs; idx += W * 32) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + r < m) {
        v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(m0 + r) * k + kb * 128 + c8 * 8));
      }
      *reinterpret_cast<uint4*>(&sa[buf][r][c8 * 8]) = v;
    }
  };

  float acc[MT][NG][4];
#pragma unroll
  for (int r = 0; r < MT; ++r)
#pragma unroll
    for (int ni = 0; ni < NG; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][ni][e] = 0.0f;

  load_a(0, kb_begin);
  uint4 wn[NG];
  uint2 sn[NG];
#pragma unroll
  for (int ni = 0; ni < NG; ++ni) {
    wn[ni] = __ldg(wp[ni]);
    sn[ni] = __ldg(sp[ni]);
  }
  __syncthreads();

  int buf = 0;
  for (int kb = kb_begin; kb < kb_end; ++kb) {
    if (kb + 1 < kb_end) load_a(buf ^ 1, kb + 1);
    uint4 wc[NG];
    uint2 sc[NG];
#pragma unroll
    for (int ni = 0; ni < NG; ++ni) {
      wc[ni] = wn[ni];
      sc[ni] = sn[ni];
      wp[ni] += 32;
      sp[ni] += 8;
      if (kb + 1 < kb_end) {
        wn[ni] = __ldg(wp[ni]);
        sn[ni] = __ldg(sp[ni]);
      }
    }

    // 8 ascending K16 steps (s = 0..7) covering k = 0..127.
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int k_off = s * 16;
      std::uint32_t b0[NG], b1[NG];
#pragma unroll
      for (int ni = 0; ni < NG; ++ni) {
        const std::uint32_t wword = (s < 2) ? wc[ni].x : ((s < 4) ? wc[ni].y : ((s < 6) ? wc[ni].z : wc[ni].w));
        const std::uint32_t pair16 = (s & 1) ? (wword >> 16) : (wword & 0xffffu);
        const std::uint32_t sc_word = (s < 4) ? sc[ni].x : sc[ni].y;
        const std::uint32_t sc_f16x2 = fp8_scale_to_f16x2(sc_word >> ((s & 3) * 8));
        b0[ni] = fp4pair_to_f16x2(pair16 & 0xffu, sc_f16x2);
        b1[ni] = fp4pair_to_f16x2((pair16 >> 8) & 0xffu, sc_f16x2);
      }
#pragma unroll
      for (int r = 0; r < MT; ++r) {
        const int r0 = r * 16 + g;
        const int r1 = r0 + 8;
        const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r0][k_off + 2 * t]);
        const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r1][k_off + 2 * t]);
        const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r0][k_off + 8 + 2 * t]);
        const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r1][k_off + 8 + 2 * t]);
#pragma unroll
        for (int ni = 0; ni < NG; ++ni) {
          mma_m16n8k16_f16(acc[r][ni], a0, a1, a2, a3, b0[ni], b1[ni]);
        }
      }
    }
    __syncthreads();
    buf ^= 1;
  }

  const std::int64_t mn = static_cast<std::int64_t>(m) * n;
#pragma unroll
  for (int r = 0; r < MT; ++r) {
    const int row0 = m0 + r * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int ni = 0; ni < NG; ++ni) {
      const int col0 = (nw0 + ni) * 8 + 2 * t;
      if (row0 < m) {
        const std::int64_t idx0 = static_cast<std::int64_t>(row0) * n + col0;
        if (split > 1) {
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx0] = acc[r][ni][0];
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx0 + 1] = acc[r][ni][1];
        } else {
          const float iv = inv[row0];
          y[idx0] = (acc[r][ni][0] * iv) * gain;
          y[idx0 + 1] = (acc[r][ni][1] * iv) * gain;
        }
      }
      if (row1 < m) {
        const std::int64_t idx1 = static_cast<std::int64_t>(row1) * n + col0;
        if (split > 1) {
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx1] = acc[r][ni][2];
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx1 + 1] = acc[r][ni][3];
        } else {
          const float iv = inv[row1];
          y[idx1] = (acc[r][ni][2] * iv) * gain;
          y[idx1 + 1] = (acc[r][ni][3] * iv) * gain;
        }
      }
    }
  }
}

// ---- Kernel 3: DFlash2 Scaled FP8 W8A16 with per-output column_gains (mma.sync.aligned.m16n8k16) -----------

template <int MT, int NG, int W = 4>
__global__ __launch_bounds__(W * 32, 2) void gemm_fp8_w8a16_col_m16n8k16_kernel(
    const __half* __restrict__ x, const uint4* __restrict__ w, const float* __restrict__ inv,
    const float* __restrict__ column_gains, float gain, float* __restrict__ y, float* __restrict__ partial, int m,
    int n, int k, int split) {
  constexpr int kRows = MT * 16;
  constexpr int kBk = 64;
  constexpr int kLd = kBk + 8;  // 72 halves (144 bytes): 16-byte aligned, conflict-free
  __shared__ __align__(16) __half sa[2][kRows][kLd];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int m0 = blockIdx.y * kRows;
  if (m0 >= m) return;
  const int nw0 = (blockIdx.x * W + warp) * NG;
  const int kb_total = k / 64;
  const int kb_chunk = kb_total / split;
  const int kb_begin = blockIdx.z * kb_chunk;
  const int kb_end = kb_begin + kb_chunk;

  const uint4* wp[NG];
#pragma unroll
  for (int ni = 0; ni < NG; ++ni) {
    wp[ni] = w + (static_cast<std::int64_t>(nw0 + ni) * kb_total + kb_begin) * 32 + lane;
  }

  auto load_a = [&](int buf, int kb) {
    constexpr int kVecs = kRows * (kBk / 8);
#pragma unroll
    for (int idx = tid; idx < kVecs; idx += W * 32) {
      const int r = idx >> 3;
      const int c8 = idx & 7;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + r < m) {
        v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(m0 + r) * k + kb * 64 + c8 * 8));
      }
      *reinterpret_cast<uint4*>(&sa[buf][r][c8 * 8]) = v;
    }
  };

  float acc[MT][NG][4];
#pragma unroll
  for (int r = 0; r < MT; ++r)
#pragma unroll
    for (int ni = 0; ni < NG; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][ni][e] = 0.0f;

  load_a(0, kb_begin);
  uint4 wn[NG];
#pragma unroll
  for (int ni = 0; ni < NG; ++ni) wn[ni] = __ldg(wp[ni]);
  __syncthreads();

  int buf = 0;
  for (int kb = kb_begin; kb < kb_end; ++kb) {
    if (kb + 1 < kb_end) load_a(buf ^ 1, kb + 1);
    uint4 wc[NG];
#pragma unroll
    for (int ni = 0; ni < NG; ++ni) {
      wc[ni] = wn[ni];
      wp[ni] += 32;
      if (kb + 1 < kb_end) wn[ni] = __ldg(wp[ni]);
    }

    // 4 ascending K16 steps (s = 0..3) covering k = 0..63.
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int k_off = s * 16;
      std::uint32_t b0[NG], b1[NG];
#pragma unroll
      for (int ni = 0; ni < NG; ++ni) {
        const std::uint32_t wword = (s == 0) ? wc[ni].x : ((s == 1) ? wc[ni].y : ((s == 2) ? wc[ni].z : wc[ni].w));
        b0[ni] = fp8pair_to_f16x2(wword & 0xffffu);
        b1[ni] = fp8pair_to_f16x2(wword >> 16);
      }
#pragma unroll
      for (int r = 0; r < MT; ++r) {
        const int r0 = r * 16 + g;
        const int r1 = r0 + 8;
        const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r0][k_off + 2 * t]);
        const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r1][k_off + 2 * t]);
        const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r0][k_off + 8 + 2 * t]);
        const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sa[buf][r1][k_off + 8 + 2 * t]);
#pragma unroll
        for (int ni = 0; ni < NG; ++ni) {
          mma_m16n8k16_f16(acc[r][ni], a0, a1, a2, a3, b0[ni], b1[ni]);
        }
      }
    }
    __syncthreads();
    buf ^= 1;
  }

  const std::int64_t mn = static_cast<std::int64_t>(m) * n;
#pragma unroll
  for (int r = 0; r < MT; ++r) {
    const int row0 = m0 + r * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int ni = 0; ni < NG; ++ni) {
      const int col0 = (nw0 + ni) * 8 + 2 * t;
      if (row0 < m) {
        const std::int64_t idx0 = static_cast<std::int64_t>(row0) * n + col0;
        if (split > 1) {
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx0] = acc[r][ni][0];
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx0 + 1] = acc[r][ni][1];
        } else {
          const float iv = inv[row0];
          const float g0 = column_gains ? column_gains[col0] : gain;
          const float g1 = column_gains ? column_gains[col0 + 1] : gain;
          y[idx0] = (acc[r][ni][0] * iv) * g0;
          y[idx0 + 1] = (acc[r][ni][1] * iv) * g1;
        }
      }
      if (row1 < m) {
        const std::int64_t idx1 = static_cast<std::int64_t>(row1) * n + col0;
        if (split > 1) {
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx1] = acc[r][ni][2];
          partial[static_cast<std::int64_t>(blockIdx.z) * mn + idx1 + 1] = acc[r][ni][3];
        } else {
          const float iv = inv[row1];
          const float g0 = column_gains ? column_gains[col0] : gain;
          const float g1 = column_gains ? column_gains[col0 + 1] : gain;
          y[idx1] = (acc[r][ni][2] * iv) * g0;
          y[idx1 + 1] = (acc[r][ni][3] * iv) * g1;
        }
      }
    }
  }
}

}  // namespace tc_sm120_detail

bool qwen38_tc_sm120_device_supported(int device_id) {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return false;
  if (prop.major != 12 || prop.minor != 0) return false;

  int prev_dev = 0;
  (void)cudaGetDevice(&prev_dev);
  if (cudaSetDevice(device_id) != cudaSuccess) return false;

  int* d_flag = nullptr;
  int h_flag = 0;
  bool ok = false;
  if (cudaMalloc(&d_flag, sizeof(int)) == cudaSuccess) {
    tc_sm120_detail::probe_sm120_compiled_kernel<<<1, 1>>>(d_flag);
    if (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
        cudaMemcpy(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess) {
      ok = (h_flag >= 1200);
    }
    cudaFree(d_flag);
  }
  (void)cudaSetDevice(prev_dev);
  return ok;
}

bool qwen38_tc_sm120_resolve_plan(bool is_fp4, bool has_column_gains, int n, int k, Qwen38Sm120TcPlan* out) {
  if (!out || n < 32 || (n % 32) != 0) return false;

  if (is_fp4) {
    if (has_column_gains || k < 128 || (k % 128) != 0 || (n % 64) != 0) return false;
    int split = 1;
    if (n == 248320 && k == 5120) split = 1;
    else if (n == 5120 && k == 17408) split = 8;
    else if (n == 17408 && k == 5120) split = 2;
    else if ((k % (2 * 128)) == 0) split = 2;
    if ((k % (split * 128)) != 0) return false;
    *out = Qwen38Sm120TcPlan{Qwen38Sm120TcKind::TargetNvfp4W4a16, /*ng=*/2, /*warps=*/4, /*bk=*/128, split};
    return true;
  }

  if (k < 64 || (k % 64) != 0) return false;
  const Qwen38Sm120TcKind kind =
      has_column_gains ? Qwen38Sm120TcKind::DFlash2Fp8W8a16Col : Qwen38Sm120TcKind::TargetCalFp8E4m3;

  // Small-N projections (256, 1024, 1280): ng=1 (32 cols/CTA) + split=8 for high SM occupancy on 188-SM PRO 6000.
  if (n <= 1280) {
    const int split = ((k % (8 * 64)) == 0) ? 8 : (((k % (4 * 64)) == 0) ? 4 : 1);
    *out = Qwen38Sm120TcPlan{kind, /*ng=*/1, /*warps=*/4, /*bk=*/64, split};
    return true;
  }

  if ((n % 64) != 0) return false;
  int split = 1;
  if (k >= 17408 && (k % (8 * 64)) == 0) split = 8;
  else if (n == 5120 && k == 6144 && (k % (6 * 64)) == 0) split = 6;
  else if (n >= 17408 && (k % (2 * 64)) == 0) split = 2;
  else if ((k % (4 * 64)) == 0) split = 4;
  else if ((k % (2 * 64)) == 0) split = 2;

  *out = Qwen38Sm120TcPlan{kind, /*ng=*/2, /*warps=*/4, /*bk=*/64, split};
  return true;
}

std::size_t qwen38_tc_sm120_required_partial_floats(int max_m, int n, const Qwen38Sm120TcPlan& plan) noexcept {
  if (max_m <= 0 || n <= 0 || plan.split <= 1) return 0u;
  return static_cast<std::size_t>(max_m) * static_cast<std::size_t>(n) * static_cast<std::size_t>(plan.split);
}

void qwen38_tc_sm120_repack_weights(const std::uint8_t* src_w, const std::uint8_t* src_s, std::uint8_t* dst_w,
                                    std::uint8_t* dst_s, int n, int k, Qwen38Sm120TcKind kind, cudaStream_t stream) {
  if (!src_w || !dst_w || n < 32 || (n % 8) != 0) {
    throw std::invalid_argument("qwen38_tc_sm120_repack_weights invalid arguments");
  }
  if (kind == Qwen38Sm120TcKind::TargetNvfp4W4a16) {
    if (!src_s || !dst_s || (k % 128) != 0) {
      throw std::invalid_argument("qwen38_tc_sm120_repack_weights NVFP4 requires scales and k % 128 == 0");
    }
    const std::int64_t total_lanes = static_cast<std::int64_t>(n / 8) * (k / 128) * 32;
    tc_sm120_detail::repack_nvfp4_m16n8k16_kernel<<<static_cast<int>((total_lanes + 255) / 256), 256, 0, stream>>>(
        src_w, dst_w, n, k);
    TC_SM120_CUDA_CHECK(cudaGetLastError());
    const std::int64_t total_sc = static_cast<std::int64_t>(n / 8) * (k / 128) * 8;
    tc_sm120_detail::repack_nvfp4_scales_m16n8k16_kernel<<<static_cast<int>((total_sc + 255) / 256), 256, 0, stream>>>(
        src_s, dst_s, n, k);
    TC_SM120_CUDA_CHECK(cudaGetLastError());
    return;
  }
  if ((k % 64) != 0) throw std::invalid_argument("qwen38_tc_sm120_repack_weights FP8 requires k % 64 == 0");
  const std::int64_t total_lanes = static_cast<std::int64_t>(n / 8) * (k / 64) * 32;
  const int blocks = static_cast<int>((total_lanes + 255) / 256);
  if (kind == Qwen38Sm120TcKind::TargetCalFp8E4m3) {
    tc_sm120_detail::repack_fp8_m16n8k32_kernel<<<blocks, 256, 0, stream>>>(src_w, dst_w, n, k);
  } else {
    tc_sm120_detail::repack_fp8_m16n8k16_kernel<<<blocks, 256, 0, stream>>>(src_w, dst_w, n, k);
  }
  TC_SM120_CUDA_CHECK(cudaGetLastError());
}

void qwen38_tc_sm120_dequant_fp8_to_bf16(const std::uint8_t* w_repacked, int n, int k, __nv_bfloat16* out_bf16,
                                         cudaStream_t stream) {
  if (!w_repacked || !out_bf16 || n <= 0 || k <= 0 || (n % 8) != 0 || (k % 64) != 0) {
    throw std::invalid_argument("qwen38_tc_sm120_dequant_fp8_to_bf16 invalid args");
  }
  const std::int64_t total_blks = static_cast<std::int64_t>(n / 8) * (k / 64);
  const bool aligned4 = ((reinterpret_cast<std::uintptr_t>(out_bf16) & 3u) == 0u);
  tc_sm120_detail::dequant_fp8_m16n8k32_to_bf16_kernel<<<static_cast<int>((total_blks + 7) / 8), 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(w_repacked), n, k, reinterpret_cast<std::uint16_t*>(out_bf16), aligned4);
  TC_SM120_CUDA_CHECK(cudaGetLastError());
}

void qwen38_tc_sm120_unpack_fp8_to_rowmajor(const std::uint8_t* w_repacked, int n, int k, std::uint8_t* out_u8,
                                            cudaStream_t stream) {
  if (!w_repacked || !out_u8 || n <= 0 || k <= 0 || (n % 8) != 0 || (k % 64) != 0) {
    throw std::invalid_argument("qwen38_tc_sm120_unpack_fp8_to_rowmajor invalid args");
  }
  const std::int64_t total_blks = static_cast<std::int64_t>(n / 8) * (k / 64);
  const bool aligned2 = ((reinterpret_cast<std::uintptr_t>(out_u8) & 1u) == 0u);
  tc_sm120_detail::unpack_fp8_m16n8k32_to_rowmajor_kernel<<<static_cast<int>((total_blks + 7) / 8), 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(w_repacked), n, k, out_u8, aligned2);
  TC_SM120_CUDA_CHECK(cudaGetLastError());
}

void qwen38_tc_sm120_dequant_nvfp4_to_bf16(const std::uint8_t* w_repacked, const std::uint8_t* s_repacked, int n, int k,
                                           __nv_bfloat16* out_bf16, cudaStream_t stream) {
  if (!w_repacked || !s_repacked || !out_bf16 || n <= 0 || k <= 0 || (n % 8) != 0 || (k % 128) != 0) {
    throw std::invalid_argument("qwen38_tc_sm120_dequant_nvfp4_to_bf16 invalid args");
  }
  const std::int64_t total_blks = static_cast<std::int64_t>(n / 8) * (k / 128);
  const bool aligned8 = ((reinterpret_cast<std::uintptr_t>(out_bf16) & 7u) == 0u);
  tc_sm120_detail::dequant_nvfp4_m16n8k16_to_bf16_kernel<<<static_cast<int>((total_blks + 7) / 8), 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(w_repacked), reinterpret_cast<const uint2*>(s_repacked), n, k,
      reinterpret_cast<std::uint16_t*>(out_bf16), aligned8);
  TC_SM120_CUDA_CHECK(cudaGetLastError());
}

void qwen38_tc_sm120_produce_e4m3(const float* x_f32, std::uint8_t* x_e4m3, float* inv_f32, int m, int k,
                                  float fp8_input_scale, cudaStream_t stream) {
  if (m <= 0) return;
  if (!x_f32 || !x_e4m3 || !inv_f32 || !(fp8_input_scale > 0.0f) || (k % 64) != 0) {
    throw std::invalid_argument("qwen38_tc_sm120_produce_e4m3 invalid arguments");
  }
  const std::int64_t total = static_cast<std::int64_t>(m) * k;
  tc_sm120_detail::produce_e4m3_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      x_f32, x_e4m3, inv_f32, m, k, fp8_input_scale);
  TC_SM120_CUDA_CHECK(cudaGetLastError());
}

void qwen38_tc_sm120_produce_f16(const float* x_f32, __half* x_f16, float* inv_f32, int m, int k,
                                 cudaStream_t stream) {
  if (m <= 0) return;
  if (!x_f32 || !x_f16 || !inv_f32 || (k % 64) != 0) {
    throw std::invalid_argument("qwen38_tc_sm120_produce_f16 invalid arguments");
  }
  tc_sm120_detail::produce_f16_kernel<<<m, 256, 0, stream>>>(x_f32, x_f16, inv_f32, m, k);
  TC_SM120_CUDA_CHECK(cudaGetLastError());
}

void qwen38_tc_sm120_project(const std::uint8_t* x_e4m3, const __half* x_f16, const float* inv_f32,
                             const std::uint8_t* w_repacked, const std::uint8_t* s_repacked, float gain,
                             const float* column_gains, float* y_f32, float* partial_f32, std::size_t partial_floats,
                             int m, int n, int k, const Qwen38Sm120TcPlan& plan, cudaStream_t stream) {
  if (m <= 0) return;
  if (!inv_f32 || !w_repacked || !y_f32 || plan.warps != 4 || (plan.ng != 1 && plan.ng != 2)) {
    throw std::invalid_argument("qwen38_tc_sm120_project invalid operand or plan");
  }
  const std::size_t need = qwen38_tc_sm120_required_partial_floats(m, n, plan);
  if (need > 0 && (!partial_f32 || partial_floats < need)) {
    throw std::invalid_argument("qwen38_tc_sm120_project partial buffer too small");
  }

  const int cols_per_cta = plan.warps * 8 * plan.ng;
  if ((n % cols_per_cta) != 0) {
    throw std::invalid_argument("qwen38_tc_sm120_project n not divisible by cols_per_cta");
  }
  const int gx = n / cols_per_cta;
  const bool use_mt4 = (m > 16);
  const int rows_per_cta = use_mt4 ? 64 : 16;
  const int gy = (m + rows_per_cta - 1) / rows_per_cta;
  const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy), static_cast<unsigned int>(plan.split));
  const int threads = plan.warps * 32;

  if (plan.kind == Qwen38Sm120TcKind::TargetCalFp8E4m3) {
    if (!x_e4m3 || column_gains != nullptr) throw std::invalid_argument("sm120 TargetCalFp8E4m3 invalid args");
    if (!use_mt4) {
      if (plan.ng == 2) {
        tc_sm120_detail::gemm_fp8_m16n8k32_kernel<1, 2><<<grid, threads, 0, stream>>>(
            x_e4m3, reinterpret_cast<const uint4*>(w_repacked), inv_f32, gain, y_f32, partial_f32, m, n, k, plan.split);
      } else {
        tc_sm120_detail::gemm_fp8_m16n8k32_kernel<1, 1><<<grid, threads, 0, stream>>>(
            x_e4m3, reinterpret_cast<const uint4*>(w_repacked), inv_f32, gain, y_f32, partial_f32, m, n, k, plan.split);
      }
    } else {
      if (plan.ng == 2) {
        tc_sm120_detail::gemm_fp8_m16n8k32_kernel<4, 2><<<grid, threads, 0, stream>>>(
            x_e4m3, reinterpret_cast<const uint4*>(w_repacked), inv_f32, gain, y_f32, partial_f32, m, n, k, plan.split);
      } else {
        tc_sm120_detail::gemm_fp8_m16n8k32_kernel<4, 1><<<grid, threads, 0, stream>>>(
            x_e4m3, reinterpret_cast<const uint4*>(w_repacked), inv_f32, gain, y_f32, partial_f32, m, n, k, plan.split);
      }
    }
  } else if (plan.kind == Qwen38Sm120TcKind::TargetNvfp4W4a16) {
    if (!x_f16 || !s_repacked || column_gains != nullptr || plan.ng != 2) {
      throw std::invalid_argument("sm120 TargetNvfp4W4a16 invalid args");
    }
    if (!use_mt4) {
      tc_sm120_detail::gemm_nvfp4_w4a16_m16n8k16_kernel<1, 2><<<grid, threads, 0, stream>>>(
          x_f16, reinterpret_cast<const uint4*>(w_repacked), reinterpret_cast<const uint2*>(s_repacked), inv_f32, gain,
          y_f32, partial_f32, m, n, k, plan.split);
    } else {
      tc_sm120_detail::gemm_nvfp4_w4a16_m16n8k16_kernel<4, 2><<<grid, threads, 0, stream>>>(
          x_f16, reinterpret_cast<const uint4*>(w_repacked), reinterpret_cast<const uint2*>(s_repacked), inv_f32, gain,
          y_f32, partial_f32, m, n, k, plan.split);
    }
  } else {
    if (!x_f16) throw std::invalid_argument("sm120 DFlash2Fp8W8a16Col requires x_f16");
    if (!use_mt4) {
      if (plan.ng == 2) {
        tc_sm120_detail::gemm_fp8_w8a16_col_m16n8k16_kernel<1, 2><<<grid, threads, 0, stream>>>(
            x_f16, reinterpret_cast<const uint4*>(w_repacked), inv_f32, column_gains, gain, y_f32, partial_f32, m, n, k,
            plan.split);
      } else {
        tc_sm120_detail::gemm_fp8_w8a16_col_m16n8k16_kernel<1, 1><<<grid, threads, 0, stream>>>(
            x_f16, reinterpret_cast<const uint4*>(w_repacked), inv_f32, column_gains, gain, y_f32, partial_f32, m, n, k,
            plan.split);
      }
    } else {
      if (plan.ng == 2) {
        tc_sm120_detail::gemm_fp8_w8a16_col_m16n8k16_kernel<4, 2><<<grid, threads, 0, stream>>>(
            x_f16, reinterpret_cast<const uint4*>(w_repacked), inv_f32, column_gains, gain, y_f32, partial_f32, m, n, k,
            plan.split);
      } else {
        tc_sm120_detail::gemm_fp8_w8a16_col_m16n8k16_kernel<4, 1><<<grid, threads, 0, stream>>>(
            x_f16, reinterpret_cast<const uint4*>(w_repacked), inv_f32, column_gains, gain, y_f32, partial_f32, m, n, k,
            plan.split);
      }
    }
  }
  TC_SM120_CUDA_CHECK(cudaGetLastError());

  if (plan.split > 1) {
    const std::int64_t mn = static_cast<std::int64_t>(m) * n;
    tc_sm120_detail::finish_split_f32_kernel<<<static_cast<int>((mn + 255) / 256), 256, 0, stream>>>(
        partial_f32, inv_f32, column_gains, gain, y_f32, m, n, plan.split);
    TC_SM120_CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace ingine::backends::qwen38
