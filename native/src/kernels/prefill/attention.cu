#include <atomic>
// Prefill attention (flex.attend + model._visit's output gate) as a flash-attention kernel for 24 query /
// 8 KV heads, head dim 128.
//
// Design. A CTA owns one KV head and 128 query rows of the chunk, rows ordered (token, head of the GQA group):
// row R is token R / 3, head 3 g + R % 3, so all of them read the same keys and values and every key/value
// tile in shared memory serves 128 rows. 8 warps of 16 rows. Q (BF16) stays in registers as m16n8k16 A
// fragments. Per 64-key tile: S = Q K^T with BF16 MMA and FP32 accumulation (BF16 values are exact, as in
// flex's TF32 dots), scale 1/sqrt(128), relative bias rel_logits[t, h, d] for distances d < 1024, mask
// (causal, window, empty slots), online softmax in FP32 (base 2), P = FP16(p * 2^15) (an FP16 / TF32 10-bit
// mantissa without FP16's underflow below 2^-14), O += P V with FP16 MMA (values converted BF16/E4M3 -> FP16
// when staged: exact for the model's RMS-normed values), FP32 accumulation. The row sum uses the FP32 p.
// Epilogue: o = O 2^-15 / l, lse = ln(sum e^s), o * sigmoid(lse - sink) rounded to BF16, times
// sigmoid(gate), rounded to BF16.
// Keys/values are staged through registers into double-buffered swizzled shared memory: tile i + 1 is loaded
// from global memory at the start of tile i and stored to the other buffer right after tile i's Q.K^T (one
// barrier per tile); fragment loads of a k16 group are issued before its MMAs. Keys are either implicit (key j at
// position j: the full-attention cache prefix) or explicit (kpos, the sliding ring + chunk rows) with per-tile
// position bounds deciding which tiles are skipped, need no mask, or need the bias. CTAs run heaviest row tiles
// (latest tokens) first.
#include "core/device.h"
#include "kernels/prefill/common.cuh"
#include "kernels/prefill/prefill.h"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>

namespace ingine::kernels::prefill {
namespace {

constexpr int D = kHeadDim;   // 128
constexpr int DCH = D / 8;    // 16-byte chunks per 16-bit row
constexpr int BK = kAttnKeyTile;
constexpr int NWARPS = 8, NT = NWARPS * 32, BR = NWARPS * 16;  // 128 query rows per CTA
constexpr int GQA = kHeads / kKvHeads;
constexpr int GATE_COL = kHeads * kHeadDim;                       // 3072
constexpr int SINK_COL = 2 * kHeads * kHeadDim + kHeads * kRel;   // 6528
constexpr float kScale = 0.08838834764831845f;                    // 128 ** -0.5
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
[[maybe_unused]] constexpr float kPScale = 32768.f, kPUnscale = 1.f / 32768.f;

template <int STAGES>
struct Smem {
  uint16_t k[STAGES][BK * D];  // BF16 keys, swizzled [64][16 chunks]
  uint16_t v[STAGES][BK * D];  // FP16 values
  int kpos[STAGES][BK];
  int4 bounds[kAttnMaxTiles];
  int list[kAttnMaxTiles];
  int nlist;
};
static_assert(sizeof(Smem<1>) <= 49152, "single-stage prefill attention must fit 48 KiB SMEM");
static_assert(offsetof(Smem<1>, v) == sizeof(Smem<1>::k), "Q staging spans k and v contiguously");
static_assert(sizeof(Smem<1>::k) + sizeof(Smem<1>::v) >= BR * D * sizeof(uint16_t), "Q staging must fit k+v");

// KV_FMT: 0 = BF16, 1 = FP8 E4M3, 2 = Q4_0 (per-32-element block, 576B/row), 3 = FP8 K + FP4 V (paged pool)
template <int KV_FMT>
struct KvRegs {
  static constexpr int N = (KV_FMT == 1 || KV_FMT == 3) ? 2 : (KV_FMT == 2 ? 1 : 4);  // 16-byte loads per thread
  uint4 k[N], v[N];
  uint16_t ks, vs;  // Q4_0 FP16 block scales (unused for BF16/FP8)
  int kp;
};

// element offset of key row j: contiguous rows, or the TP batch pool's 64-token pages
__device__ __forceinline__ size_t kv_row_off(const AttnParams& p, int j) {
  if (p.kv_page_row)
    return ((size_t(ingine::gpu::ld_mut(p.kv_page_row + (j >> 6))) * p.kv_page_visits + p.kv_page_visit) * 64 + (j & 63)) * kKvDim;
  return size_t(j) * kKvDim;
}

// E2M1 code (sign bit 8) -> value / 1.5 (the FP4 V pool's code book; same FP32 value as the batch decode)
__device__ __forceinline__ float fp4v_f(uint32_t c) {
  const uint32_t m = c & 7u;
  const float a = m < 2u ? 0.5f * float(m) : float(2u + (m & 1u)) * __int_as_float(int(125u + (m >> 1)) << 23);
  const float v = a * (1.f / 1.5f);
  return (c & 8u) ? -v : v;
}
__device__ __forceinline__ uint4 fp4x8_to_half8(uint32_t w) {
  uint4 o;
  o.x = pack_half2(fp4v_f(w), fp4v_f(w >> 4));
  o.y = pack_half2(fp4v_f(w >> 8), fp4v_f(w >> 12));
  o.z = pack_half2(fp4v_f(w >> 16), fp4v_f(w >> 20));
  o.w = pack_half2(fp4v_f(w >> 24), fp4v_f(w >> 28));
  return o;
}

template <int KV_FMT, bool EXPLICIT>
__device__ __forceinline__ void load_tile(const AttnParams& p, int g, int j0, KvRegs<KV_FMT>& r) {
  const int tid = threadIdx.x;
  if constexpr (KV_FMT == 2) {
    // 64 keys x 4 blocks/head = 256 threads: exactly one Q4_0 block (32 elems) per thread
    const int row = tid >> 2, blk = tid & 3;
    const int j = j0 + row;
    if (j < p.L) {
      const uint8_t* Krow;
      const uint8_t* Vrow;
      if (p.k_pages) {
        const int mask = (1 << p.page_shift) - 1;
        Krow = static_cast<const uint8_t*>(p.k_pages[j >> p.page_shift]) + size_t(j & mask) * kKvQ4RowBytes;
        Vrow = static_cast<const uint8_t*>(p.v_pages[j >> p.page_shift]) + size_t(j & mask) * kKvQ4RowBytes;
      } else {
        Krow = static_cast<const uint8_t*>(p.k) + size_t(j) * kKvQ4RowBytes;
        Vrow = static_cast<const uint8_t*>(p.v) + size_t(j) * kKvQ4RowBytes;
      }
      r.k[0] = ingine::gpu::ld_mut(reinterpret_cast<const uint4*>(Krow + g * 64 + blk * 16));
      r.v[0] = ingine::gpu::ld_mut(reinterpret_cast<const uint4*>(Vrow + g * 64 + blk * 16));
      r.ks = ingine::gpu::ld_mut(reinterpret_cast<const uint16_t*>(Krow + kKvQ4NibbleBytes + g * 8 + blk * 2));
      r.vs = ingine::gpu::ld_mut(reinterpret_cast<const uint16_t*>(Vrow + kKvQ4NibbleBytes + g * 8 + blk * 2));
    } else {
      r.k[0] = r.v[0] = make_uint4(0, 0, 0, 0);
      r.ks = r.vs = 0;
    }
  } else if constexpr (KV_FMT == 1 || KV_FMT == 3) {
    const uint8_t* K = static_cast<const uint8_t*>(p.k);
    const uint8_t* V = static_cast<const uint8_t*>(p.v);
#pragma unroll
    for (int i = 0; i < r.N; ++i) {
      const int id = tid + i * NT, row = id >> 3, c = id & 7;
      const int j = j0 + row;
      if (j < p.L) {
        const size_t off = kv_row_off(p, j) + g * D + c * 16;
        r.k[i] = ingine::gpu::ld_mut(reinterpret_cast<const uint4*>(K + off));
        if constexpr (KV_FMT == 3) {
          const uint2 v4 = ingine::gpu::ld_mut(reinterpret_cast<const uint2*>(V + off / 2));
          r.v[i] = make_uint4(v4.x, v4.y, 0u, 0u);
        } else {
          r.v[i] = ingine::gpu::ld_mut(reinterpret_cast<const uint4*>(V + off));
        }
      } else {
        r.k[i] = r.v[i] = make_uint4(0, 0, 0, 0);
      }
    }
  } else {
    const uint16_t* K = static_cast<const uint16_t*>(p.k);
    const uint16_t* V = static_cast<const uint16_t*>(p.v);
#pragma unroll
    for (int i = 0; i < r.N; ++i) {
      const int id = tid + i * NT, row = id >> 4, c = id & 15;
      const int j = j0 + row;
      if (j < p.L) {
        const size_t off = kv_row_off(p, j) + g * D + c * 8;
        r.k[i] = ingine::gpu::ld_mut(reinterpret_cast<const uint4*>(K + off));
        r.v[i] = ingine::gpu::ld_mut(reinterpret_cast<const uint4*>(V + off));
      } else {
        r.k[i] = r.v[i] = make_uint4(0, 0, 0, 0);
      }
    }
  }
  if constexpr (EXPLICIT) {
    if (tid < BK) r.kp = ingine::gpu::ld_mut(p.kpos + j0 + tid);
  }
}

__device__ __forceinline__ uint32_t bf16x2_to_half2(uint32_t u) {
#if INGINE_ACT_FP16
  return u;
#else
  return pack_half2(bf_lo(u), bf_hi(u));
#endif
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint16_t u) {
#if INGINE_ACT_FP16
  return e4m3x2_to_half2(u);
#else
  const float2 f = e4m3x2_to_float2(u);
  return pack_bf16x2(f.x, f.y);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(INGINE_FORCE_SIMT_MMA)
// Volta sm_70 transposed V-SMEM helpers: store V as [D][BK] swizzled by 8-half k-chunks (same 16 KiB footprint)
// so P*V issues 2 conflict-free ld_smem_u64 loads per HMMA instead of 8 scalar ld_smem_u16 + shift/OR ops.
__device__ __forceinline__ void store_v4x4_trans(uint16_t* Vs, int row, int d0, uint32_t x, uint32_t y) {
  const int sub_r = (threadIdx.x >> 3) & 3;
  const int r0 = row & ~3;
  const uint32_t px = __shfl_xor_sync(0xffffffffu, x, 8);
  const uint32_t py = __shfl_xor_sync(0xffffffffu, y, 8);
  const uint32_t a = (sub_r & 1) ? __byte_perm(px, x, 0x7632) : __byte_perm(x, px, 0x5410);
  const uint32_t b = (sub_r & 1) ? __byte_perm(py, y, 0x7632) : __byte_perm(y, py, 0x5410);
  const uint32_t ex = __shfl_xor_sync(0xffffffffu, (sub_r < 2) ? b : a, 16);
  const uint32_t lo = (sub_r < 2) ? a : ex;
  const uint32_t hi = (sub_r < 2) ? ex : b;
  const int d_out = d0 + sub_r;
  *reinterpret_cast<uint2*>(Vs + swz<8>(d_out, r0 >> 3) + (r0 & 4)) = make_uint2(lo, hi);
}

__device__ __forceinline__ void store_v2x2_trans(uint16_t* Vs, int row, int d0, uint32_t w) {
  const int sub_r = (threadIdx.x >> 4) & 1;
  const int r0 = row & ~1;
  const uint32_t pw = __shfl_xor_sync(0xffffffffu, w, 16);
  const uint32_t t = sub_r ? __byte_perm(pw, w, 0x7632) : __byte_perm(w, pw, 0x5410);
  const int d_out = d0 + sub_r;
  *reinterpret_cast<uint32_t*>(Vs + swz<8>(d_out, r0 >> 3) + (r0 & 7)) = t;
}
#endif

template <int KV_FMT, bool EXPLICIT, int STAGES>
__device__ __forceinline__ void store_tile(Smem<STAGES>& s, int buf, const KvRegs<KV_FMT>& r) {
  const int tid = threadIdx.x;
  if constexpr (KV_FMT == 2) {
    const int row = tid >> 2, blk = tid & 3;
    const float kd_raw = __half2float(__ushort_as_half(r.ks));
    const float vd_raw = __half2float(__ushort_as_half(r.vs));
    const float kd = isfinite(kd_raw) ? kd_raw : 0.f;
    const float vd = isfinite(vd_raw) ? vd_raw : 0.f;
    const float k_neg8d = -8.f * kd, v_neg8d = -8.f * vd;
    const uint32_t kw[4] = {r.k[0].x, r.k[0].y, r.k[0].z, r.k[0].w};
    const uint32_t vw[4] = {r.v[0].x, r.v[0].y, r.v[0].z, r.v[0].w};
    auto safe_h2 = [](float a, float b) {
      return pack_half2(fabsf(a) <= 65504.f ? a : 0.f, fabsf(b) <= 65504.f ? b : 0.f);
    };
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const uint32_t ku = kw[sub], vu = vw[sub];
      uint4 kout, vout;
      kout.x = pack_bf16x2(fmaf(float(ku & 0xfu), kd, k_neg8d), fmaf(float((ku >> 4) & 0xfu), kd, k_neg8d));
      kout.y = pack_bf16x2(fmaf(float((ku >> 8) & 0xfu), kd, k_neg8d), fmaf(float((ku >> 12) & 0xfu), kd, k_neg8d));
      kout.z = pack_bf16x2(fmaf(float((ku >> 16) & 0xfu), kd, k_neg8d), fmaf(float((ku >> 20) & 0xfu), kd, k_neg8d));
      kout.w = pack_bf16x2(fmaf(float((ku >> 24) & 0xfu), kd, k_neg8d), fmaf(float((ku >> 28) & 0xfu), kd, k_neg8d));
      vout.x = safe_h2(fmaf(float(vu & 0xfu), vd, v_neg8d), fmaf(float((vu >> 4) & 0xfu), vd, v_neg8d));
      vout.y = safe_h2(fmaf(float((vu >> 8) & 0xfu), vd, v_neg8d), fmaf(float((vu >> 12) & 0xfu), vd, v_neg8d));
      vout.z = safe_h2(fmaf(float((vu >> 16) & 0xfu), vd, v_neg8d), fmaf(float((vu >> 20) & 0xfu), vd, v_neg8d));
      vout.w = safe_h2(fmaf(float((vu >> 24) & 0xfu), vd, v_neg8d), fmaf(float((vu >> 28) & 0xfu), vd, v_neg8d));
      *reinterpret_cast<uint4*>(&s.k[buf][swz<DCH>(row, 4 * blk + sub)]) = kout;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(INGINE_FORCE_SIMT_MMA)
      const int d0 = 32 * blk + 8 * sub;
      const uint32_t vp[4] = {vout.x, vout.y, vout.z, vout.w};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        s.v[buf][swz<8>(d0 + 2 * p, row >> 3) + (row & 7)] = uint16_t(vp[p] & 0xffffu);
        s.v[buf][swz<8>(d0 + 2 * p + 1, row >> 3) + (row & 7)] = uint16_t(vp[p] >> 16);
      }
#else
      *reinterpret_cast<uint4*>(&s.v[buf][swz<DCH>(row, 4 * blk + sub)]) = vout;
#endif
    }
  } else if constexpr (KV_FMT == 3) {
#pragma unroll
    for (int i = 0; i < r.N; ++i) {
      const int id = tid + i * NT, row = id >> 3, c = id & 7;
      const uint32_t kw[4] = {r.k[i].x, r.k[i].y, r.k[i].z, r.k[i].w};
      uint4 k0, k1;
      k0.x = e4m3x2_to_bf16x2(kw[0] & 0xffff); k0.y = e4m3x2_to_bf16x2(kw[0] >> 16);
      k0.z = e4m3x2_to_bf16x2(kw[1] & 0xffff); k0.w = e4m3x2_to_bf16x2(kw[1] >> 16);
      k1.x = e4m3x2_to_bf16x2(kw[2] & 0xffff); k1.y = e4m3x2_to_bf16x2(kw[2] >> 16);
      k1.z = e4m3x2_to_bf16x2(kw[3] & 0xffff); k1.w = e4m3x2_to_bf16x2(kw[3] >> 16);
      *reinterpret_cast<uint4*>(&s.k[buf][swz<DCH>(row, 2 * c)]) = k0;
      *reinterpret_cast<uint4*>(&s.k[buf][swz<DCH>(row, 2 * c + 1)]) = k1;
      const uint4 v0 = fp4x8_to_half8(r.v[i].x);
      const uint4 v1 = fp4x8_to_half8(r.v[i].y);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(INGINE_FORCE_SIMT_MMA)
      store_v4x4_trans(s.v[buf], row, 16 * c + 0, v0.x, v0.y);
      store_v4x4_trans(s.v[buf], row, 16 * c + 4, v0.z, v0.w);
      store_v4x4_trans(s.v[buf], row, 16 * c + 8, v1.x, v1.y);
      store_v4x4_trans(s.v[buf], row, 16 * c + 12, v1.z, v1.w);
#else
      *reinterpret_cast<uint4*>(&s.v[buf][swz<DCH>(row, 2 * c)]) = v0;
      *reinterpret_cast<uint4*>(&s.v[buf][swz<DCH>(row, 2 * c + 1)]) = v1;
#endif
    }
  } else if constexpr (KV_FMT == 1) {
#pragma unroll
    for (int i = 0; i < r.N; ++i) {
      const int id = tid + i * NT, row = id >> 3, c = id & 7;
      const uint32_t kw[4] = {r.k[i].x, r.k[i].y, r.k[i].z, r.k[i].w};
      const uint32_t vw[4] = {r.v[i].x, r.v[i].y, r.v[i].z, r.v[i].w};
      uint4 k0, k1, v0, v1;
      k0.x = e4m3x2_to_bf16x2(kw[0] & 0xffff); k0.y = e4m3x2_to_bf16x2(kw[0] >> 16);
      k0.z = e4m3x2_to_bf16x2(kw[1] & 0xffff); k0.w = e4m3x2_to_bf16x2(kw[1] >> 16);
      k1.x = e4m3x2_to_bf16x2(kw[2] & 0xffff); k1.y = e4m3x2_to_bf16x2(kw[2] >> 16);
      k1.z = e4m3x2_to_bf16x2(kw[3] & 0xffff); k1.w = e4m3x2_to_bf16x2(kw[3] >> 16);
      v0.x = e4m3x2_to_half2(vw[0] & 0xffff); v0.y = e4m3x2_to_half2(vw[0] >> 16);
      v0.z = e4m3x2_to_half2(vw[1] & 0xffff); v0.w = e4m3x2_to_half2(vw[1] >> 16);
      v1.x = e4m3x2_to_half2(vw[2] & 0xffff); v1.y = e4m3x2_to_half2(vw[2] >> 16);
      v1.z = e4m3x2_to_half2(vw[3] & 0xffff); v1.w = e4m3x2_to_half2(vw[3] >> 16);
      *reinterpret_cast<uint4*>(&s.k[buf][swz<DCH>(row, 2 * c)]) = k0;
      *reinterpret_cast<uint4*>(&s.k[buf][swz<DCH>(row, 2 * c + 1)]) = k1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(INGINE_FORCE_SIMT_MMA)
      store_v4x4_trans(s.v[buf], row, 16 * c + 0, v0.x, v0.y);
      store_v4x4_trans(s.v[buf], row, 16 * c + 4, v0.z, v0.w);
      store_v4x4_trans(s.v[buf], row, 16 * c + 8, v1.x, v1.y);
      store_v4x4_trans(s.v[buf], row, 16 * c + 12, v1.z, v1.w);
#else
      *reinterpret_cast<uint4*>(&s.v[buf][swz<DCH>(row, 2 * c)]) = v0;
      *reinterpret_cast<uint4*>(&s.v[buf][swz<DCH>(row, 2 * c + 1)]) = v1;
#endif
    }
  } else {
#pragma unroll
    for (int i = 0; i < r.N; ++i) {
      const int id = tid + i * NT, row = id >> 4, c = id & 15;
      *reinterpret_cast<uint4*>(&s.k[buf][swz<DCH>(row, c)]) = r.k[i];
      uint4 v;
      v.x = bf16x2_to_half2(r.v[i].x);
      v.y = bf16x2_to_half2(r.v[i].y);
      v.z = bf16x2_to_half2(r.v[i].z);
      v.w = bf16x2_to_half2(r.v[i].w);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(INGINE_FORCE_SIMT_MMA)
      store_v2x2_trans(s.v[buf], row, 8 * c + 0, v.x);
      store_v2x2_trans(s.v[buf], row, 8 * c + 2, v.y);
      store_v2x2_trans(s.v[buf], row, 8 * c + 4, v.z);
      store_v2x2_trans(s.v[buf], row, 8 * c + 6, v.w);
#else
      *reinterpret_cast<uint4*>(&s.v[buf][swz<DCH>(row, c)]) = v;
#endif
    }
  }
  if constexpr (EXPLICIT) {
    if (tid < BK) s.kpos[buf][tid] = r.kp;
  }
}

template <int KV_FMT, bool EXPLICIT, int STAGES, bool SPLIT_K = false>
__global__ void __launch_bounds__(NT, 1) attn_kernel(const AttnParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  Smem<STAGES>& s = *reinterpret_cast<Smem<STAGES>*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = blockIdx.y;
  const int rows = GQA * p.T;
  const int R0 = (gridDim.x - 1 - blockIdx.x) * BR;  // heaviest (latest) rows first

  // ---- Q tile -> registers (staged through the key buffers)
  {
    uint16_t* stage = &s.k[0][0];
#pragma unroll
    for (int i = 0; i < (BR * DCH) / NT; ++i) {
      const int id = tid + i * NT, r = id >> 4, c = id & 15;
      const int R = min(R0 + r, rows - 1);
      const int t = R / GQA, h = g * GQA + R % GQA;
      cp_async16(stage + swz<DCH>(r, c), p.q + (size_t(t) * kHeads + h) * D + c * 8);
    }
    cp_commit();
  }
#if !(defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__) && !defined(INGINE_FORCE_SIMT_MMA))
  // per-thread rows: lane / 4 and lane / 4 + 8 of the warp's 16
  int qpos[2];
  const uint16_t* relp[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int R = min(R0 + warp * 16 + (lane >> 2) + r * 8, rows - 1);
    const int t = R / GQA, h = g * GQA + R % GQA;
    qpos[r] = p.pos0 + t;
    relp[r] = reinterpret_cast<const uint16_t*>(p.rel) + (size_t(t) * kHeads + h) * kRelExtent;
  }
#endif
  const int qmin = p.pos0 + R0 / GQA;
  const int qmax = p.pos0 + min(R0 + BR - 1, rows - 1) / GQA;

  // ---- key tiles to visit
  int first = 0, ntiles = 0;
  if constexpr (EXPLICIT) {
    const int total = (p.L + BK - 1) / BK;
    if (tid < total) s.bounds[tid] = ingine::gpu::ld_mut(p.bounds + tid);
    __syncthreads();
    if (tid == 0) {
      int n = 0;
      for (int i = 0; i < total; ++i) {
        const int4 b = s.bounds[i];
        const bool reach = b.w && qmax - b.x >= 0 && (p.window == 0 || qmin - b.y < p.window);
        if (reach) s.list[n++] = i;
      }
      s.nlist = n;
    }
  } else {
    const int lo_abs = p.window ? max(0, qmin - p.window + 1) : 0;
    const int hi_abs = min(qmax, p.k_pos_base + p.L - 1);
    const int lo = max(0, lo_abs - p.k_pos_base);
    const int hi = hi_abs - p.k_pos_base;
    first = lo / BK;
    ntiles = hi >= lo ? hi / BK - first + 1 : 0;
    if constexpr (SPLIT_K) {
      const int sp = blockIdx.z;
      const int nsplits = gridDim.z;
      const int tiles_per = (ntiles + nsplits - 1) / nsplits;
      const int sp_start = sp * tiles_per;
      const int sp_end = min(ntiles, sp_start + tiles_per);
      first += sp_start;
      ntiles = max(0, sp_end - sp_start);
    }
  }
  cp_wait<0>();
  __syncthreads();
  if constexpr (EXPLICIT) ntiles = s.nlist;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__) && !defined(INGINE_FORCE_SIMT_MMA)
  // Native AMD RDNA 3 / 3.5 (gfx11) Wave32 16x16x16 WMMA flash attention:
  //   Q [16x128] in qf_g11[8][8] (direct swizzled uint4 loads, replicated across wave halves)
  //   S = Q K^T via 4x8 hardware v_wmma_f32_16x16x16_{bf16,f16}, 16-lane XOR softmax,
  //   P staged swizzled into dead s.k[buf] (exact 16 KiB fit), O += P V via 4x8 hardware WMMA.
  static_assert(BK * D == NWARPS * 16 * BK, "P staging fits s.k[buf]");
  std::uint32_t qf_g11[DCH / 2][8];
  const int row_q = warp * 16 + (lane & 15);
#pragma unroll
  for (int kk = 0; kk < DCH / 2; ++kk) {
    const uint4 q0 = *reinterpret_cast<const uint4*>(&s.k[0][0] + swz<DCH>(row_q, kk * 2));
    const uint4 q1 = *reinterpret_cast<const uint4*>(&s.k[0][0] + swz<DCH>(row_q, kk * 2 + 1));
    qf_g11[kk][0] = q0.x; qf_g11[kk][1] = q0.y; qf_g11[kk][2] = q0.z; qf_g11[kk][3] = q0.w;
    qf_g11[kk][4] = q1.x; qf_g11[kk][5] = q1.y; qf_g11[kk][6] = q1.z; qf_g11[kk][7] = q1.w;
  }
  __syncthreads();

  auto tile_at_g11 = [&](int i) { return EXPLICIT ? s.list[i] : first + i; };
  mma::Gfx11Acc8 o_g11[D / 16];
#pragma unroll
  for (int dt = 0; dt < D / 16; ++dt) o_g11[dt] = mma::gfx11_acc_zero();
  float m_g11[8], l_g11[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    m_g11[i] = -INFINITY;
    l_g11[i] = 0.f;
  }
  if (p.partial_o && !p.partial_init) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int R = R0 + warp * 16 + 2 * i + (lane >> 4);
      if (R >= rows) continue;
      const int t = R / GQA, h = g * GQA + R % GQA;
      const size_t rh = size_t(t) * kHeads + h;
      m_g11[i] = p.partial_m[rh];
      l_g11[i] = (lane & 15) == 0 ? p.partial_l[rh] : 0.f;
#pragma unroll
      for (int dt = 0; dt < D / 16; ++dt) o_g11[dt][i] = p.partial_o[rh * D + dt * 16 + (lane & 15)];
    }
  }

  KvRegs<KV_FMT> regs_g11;
  if (ntiles > 0) {
    load_tile<KV_FMT, EXPLICIT>(p, g, tile_at_g11(0) * BK, regs_g11);
    store_tile<KV_FMT, EXPLICIT>(s, 0, regs_g11);
  }
  __syncthreads();

#pragma unroll 1
  for (int i = 0; i < ntiles; ++i) {
    const int kt = tile_at_g11(i), buf = STAGES == 2 ? (i & 1) : 0;
    if (i + 1 < ntiles) load_tile<KV_FMT, EXPLICIT>(p, g, tile_at_g11(i + 1) * BK, regs_g11);

    int kmin, kmax;
    bool allv;
    if constexpr (EXPLICIT) {
      const int4 b = s.bounds[kt];
      kmin = b.x, kmax = b.y, allv = b.z != 0;
    } else {
      kmin = p.k_pos_base + kt * BK;
      kmax = p.k_pos_base + min(kt * BK + BK - 1, p.L - 1);
      allv = kt * BK + BK <= p.L;
    }
    const int dmin = qmin - kmax, dmax = qmax - kmin;
    const bool need_mask = !(allv && dmin >= 0 && (p.window == 0 || dmax < p.window));
    const bool need_bias = dmin < kRelExtent;

    // ---- S = Q K^T
    mma::Gfx11Acc8 sc_g11[BK / 16];
#pragma unroll
    for (int nt = 0; nt < BK / 16; ++nt) sc_g11[nt] = mma::gfx11_acc_zero();
    const uint16_t* Ks = s.k[buf];
#pragma unroll 2
    for (int kk = 0; kk < DCH / 2; ++kk) {
#pragma unroll
      for (int nt = 0; nt < BK / 16; ++nt) {
        const int k_row = nt * 16 + (lane & 15);
        const uint4 k0 = *reinterpret_cast<const uint4*>(Ks + swz<DCH>(k_row, kk * 2));
        const uint4 k1 = *reinterpret_cast<const uint4*>(Ks + swz<DCH>(k_row, kk * 2 + 1));
        const std::uint32_t kf[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        mma::gfx11_wmma_act(sc_g11[nt], qf_g11[kk], kf);
      }
    }
    if constexpr (STAGES == 2) {
      if (i + 1 < ntiles) store_tile<KV_FMT, EXPLICIT>(s, buf ^ 1, regs_g11);
    }
    // Wait until all warps finish reading s.k[buf] before reusing s.k[buf] to stage P.
    __syncthreads();

    uint16_t* pw = s.k[buf] + warp * (16 * BK);
#pragma unroll 1
    for (int r_i = 0; r_i < 8; ++r_i) {
      const int r_local = 2 * r_i + (lane >> 4);
      int qpos_i = 0;
      const uint16_t* relp_i = nullptr;
      if (need_mask || need_bias) {
        const int R = min(R0 + warp * 16 + r_local, rows - 1);
        const int t_row = R / GQA, h_row = g * GQA + R % GQA;
        qpos_i = p.pos0 + t_row;
        relp_i = reinterpret_cast<const uint16_t*>(p.rel) + (size_t(t_row) * kHeads + h_row) * kRelExtent;
      }
      float rmax = m_g11[r_i];
#pragma unroll
      for (int nt = 0; nt < BK / 16; ++nt) {
        const int jl = nt * 16 + (lane & 15);
        float x = sc_g11[nt][r_i] * kScale;
        if (need_mask || need_bias) {
          const int j_local = kt * BK + jl;
          const int kp = EXPLICIT ? s.kpos[buf][jl] : (p.k_pos_base + j_local);
          const int d = qpos_i - kp;
          const bool ok = kp >= 0 && d >= 0 && (p.window == 0 || d < p.window) && (EXPLICIT || j_local < p.L);
          if (need_bias && ok && d < kRelExtent) x += bf2f(ingine::gpu::ld_mut(relp_i + d));
          x = ok ? x * kLog2e : -INFINITY;
        } else {
          x *= kLog2e;
        }
        sc_g11[nt][r_i] = x;
        rmax = fmaxf(rmax, x);
      }
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 8));
      const float mref = rmax == -INFINITY ? 0.f : rmax;
      const float alpha = exp2f(m_g11[r_i] - mref);
      m_g11[r_i] = rmax;
      l_g11[r_i] *= alpha;
#pragma unroll
      for (int dt = 0; dt < D / 16; ++dt) o_g11[dt][r_i] *= alpha;
#pragma unroll
      for (int nt = 0; nt < BK / 16; ++nt) {
        const float pv = exp2f(sc_g11[nt][r_i] - mref);
        l_g11[r_i] += pv;
        const int ch = ((nt * 2 + ((lane & 15) >> 3)) ^ (r_local & 7));
        pw[r_local * BK + (ch << 3) + (lane & 7)] = __half_as_ushort(__float2half_rn(pv * kPScale));
      }
    }
    // Full workgroup LDS barrier between 16-bit pw[] writes and 128-bit uint4 reads across wave halves.
    __syncthreads();

    // ---- O += P V
    const uint16_t* Vs = s.v[buf];
    const int p_row = lane & 15;
#pragma unroll 1
    for (int kk = 0; kk < BK / 16; ++kk) {
      const int ch0 = (kk * 2) ^ (p_row & 7);
      const int ch1 = (kk * 2 + 1) ^ (p_row & 7);
      const uint4 p0 = *reinterpret_cast<const uint4*>(pw + p_row * BK + (ch0 << 3));
      const uint4 p1 = *reinterpret_cast<const uint4*>(pw + p_row * BK + (ch1 << 3));
      const std::uint32_t pf[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
      for (int dt = 0; dt < D / 16; ++dt) {
        const int d_col = dt * 16 + (lane & 15);
        const int d_ch = d_col >> 3, d_in = d_col & 7;
        std::uint32_t vf[8];
#pragma unroll
        for (int p_i = 0; p_i < 8; ++p_i) {
          const int r0 = kk * 16 + 2 * p_i;
          const unsigned v0 = Vs[swz<DCH>(r0, d_ch) + d_in];
          const unsigned v1 = Vs[swz<DCH>(r0 + 1, d_ch) + d_in];
          vf[p_i] = v0 | (v1 << 16);
        }
        mma::gfx11_wmma_f16(o_g11[dt], pf, vf);
      }
    }

    __syncthreads();
    if constexpr (STAGES == 1) {
      if (i + 1 < ntiles) {
        store_tile<KV_FMT, EXPLICIT>(s, 0, regs_g11);
        __syncthreads();
      }
    }
  }

  // ---- epilogue (or save online-softmax partials for Split-K / paged KV batch)
  if constexpr (SPLIT_K) {
    const int sp = blockIdx.z;
    const size_t sp_base = size_t(sp) * p.T * kHeads;
#pragma unroll
    for (int r_i = 0; r_i < 8; ++r_i) {
      float lr = l_g11[r_i];
      lr += __shfl_xor_sync(0xffffffffu, lr, 1);
      lr += __shfl_xor_sync(0xffffffffu, lr, 2);
      lr += __shfl_xor_sync(0xffffffffu, lr, 4);
      lr += __shfl_xor_sync(0xffffffffu, lr, 8);
      const int R = R0 + warp * 16 + 2 * r_i + (lane >> 4);
      if (R >= rows) continue;
      const int t = R / GQA, h = g * GQA + R % GQA;
      const size_t rh = sp_base + size_t(t) * kHeads + h;
      if ((lane & 15) == 0) {
        p.split_ml[rh * 2 + 0] = m_g11[r_i];
        p.split_ml[rh * 2 + 1] = lr;
      }
#pragma unroll
      for (int dt = 0; dt < D / 16; ++dt) p.split_o[rh * D + dt * 16 + (lane & 15)] = o_g11[dt][r_i];
    }
    return;
  }
  if (p.partial_o && !p.partial_final) {
#pragma unroll
    for (int r_i = 0; r_i < 8; ++r_i) {
      float lr = l_g11[r_i];
      lr += __shfl_xor_sync(0xffffffffu, lr, 1);
      lr += __shfl_xor_sync(0xffffffffu, lr, 2);
      lr += __shfl_xor_sync(0xffffffffu, lr, 4);
      lr += __shfl_xor_sync(0xffffffffu, lr, 8);
      const int R = R0 + warp * 16 + 2 * r_i + (lane >> 4);
      if (R >= rows) continue;
      const int t = R / GQA, h = g * GQA + R % GQA;
      const size_t rh = size_t(t) * kHeads + h;
      if ((lane & 15) == 0) {
        p.partial_m[rh] = m_g11[r_i];
        p.partial_l[rh] = lr;
      }
#pragma unroll
      for (int dt = 0; dt < D / 16; ++dt) p.partial_o[rh * D + dt * 16 + (lane & 15)] = o_g11[dt][r_i];
    }
    return;
  }
  const uint16_t* proj_g11 = reinterpret_cast<const uint16_t*>(p.proj);
#pragma unroll
  for (int r_i = 0; r_i < 8; ++r_i) {
    float lr = l_g11[r_i];
    lr += __shfl_xor_sync(0xffffffffu, lr, 1);
    lr += __shfl_xor_sync(0xffffffffu, lr, 2);
    lr += __shfl_xor_sync(0xffffffffu, lr, 4);
    lr += __shfl_xor_sync(0xffffffffu, lr, 8);
    const int R = R0 + warp * 16 + 2 * r_i + (lane >> 4);
    if (R >= rows) continue;
    const int t = R / GQA, h = g * GQA + R % GQA;
    const uint16_t* prow = proj_g11 + size_t(t) * p.ld;
    const float lse = (m_g11[r_i] + log2f(lr)) * kLn2;
    const float factor = 1.f / (1.f + expf(-(lse - bf2f(prow[SINK_COL + h]))));
    uint16_t* out = reinterpret_cast<uint16_t*>(p.out) + (size_t(t) * kHeads + h) * D;
#pragma unroll
    for (int dt = 0; dt < D / 16; ++dt) {
      const int col = dt * 16 + (lane & 15);
      const float g_val = bf2f(prow[GATE_COL + h * D + col]);
      const float a_val = round_bf16(o_g11[dt][r_i] * kPUnscale / lr * factor);
      const float s_val = 1.f / (1.f + expf(-g_val));
      out[col] = f2bf_bits(a_val * s_val);
    }
  }
  return;
#else

  unsigned qf[DCH / 2][4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(INGINE_FORCE_SIMT_MMA)
  const int v_qp = (lane >> 2) & 3;
  const int v_idx = (lane & 3) | ((lane & 16) >> 2);
  const int v_row_a = (v_qp >= 2 ? 8 : 0) + v_idx;
  const int v_kh = (v_qp & 1) * 4;
#pragma unroll
  for (int kk = 0; kk < DCH / 2; ++kk) {
    const uint2 q0 = mma::ld_smem_u64(smem_addr(&s.k[0][0] + swz<DCH>(warp * 16 + v_row_a, kk * 2) + v_kh));
    const uint2 q1 = mma::ld_smem_u64(smem_addr(&s.k[0][0] + swz<DCH>(warp * 16 + v_row_a, kk * 2 + 1) + v_kh));
    qf[kk][0] = q0.x;
    qf[kk][1] = q0.y;
    qf[kk][2] = q1.x;
    qf[kk][3] = q1.y;
  }
#else
#pragma unroll
  for (int kk = 0; kk < DCH / 2; ++kk)
    ldmatrix_x4(qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3],
                smem_addr(&s.k[0][0] + swz<DCH>(warp * 16 + (lane & 15), kk * 2 + (lane >> 4))));
#endif
  __syncthreads();  // Q staging is overwritten by the first key tile

  auto tile_at = [&](int i) { return EXPLICIT ? s.list[i] : first + i; };

  float o[D / 8][4];
#pragma unroll
  for (int i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  if (p.partial_o && !p.partial_init) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int R = R0 + warp * 16 + (lane >> 2) + r * 8;
      if (R >= rows) continue;
      const int t = R / GQA, h = g * GQA + R % GQA;
      const size_t rh = size_t(t) * kHeads + h;
      m[r] = p.partial_m[rh];
      // Total row sum lives in partial_l[rh]; seed lane&3 == 0 so the 4-lane xor reduction stays exact.
      l[r] = (lane & 3) == 0 ? p.partial_l[rh] : 0.f;
#pragma unroll
      for (int dt = 0; dt < D / 8; ++dt) {
        const int col = dt * 8 + (lane & 3) * 2;
        o[dt][2 * r] = p.partial_o[rh * D + col];
        o[dt][2 * r + 1] = p.partial_o[rh * D + col + 1];
      }
    }
  }

  const bool track_heat = (!EXPLICIT) && (p.window == 0) && (p.thermal_heat != nullptr) &&
                          (p.thermal_max_pages > 0) && (qmax >= p.thermal_min_qpos);
  float qsink[2] = {0.f, 0.f};
  bool qtrack[2] = {false, false};
  if (track_heat) {
    const uint16_t* proj_h = reinterpret_cast<const uint16_t*>(p.proj);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int R = R0 + warp * 16 + (lane >> 2) + r * 8;
      if (R < rows && qpos[r] >= p.thermal_min_qpos) {
        const int t = R / GQA, h = g * GQA + R % GQA;
        qsink[r] = bf2f(proj_h[size_t(t) * p.ld + SINK_COL + h]) * kLog2e;
        qtrack[r] = true;
      }
    }
  }

  KvRegs<KV_FMT> regs;
  if (ntiles > 0) {
    load_tile<KV_FMT, EXPLICIT>(p, g, tile_at(0) * BK, regs);
    store_tile<KV_FMT, EXPLICIT>(s, 0, regs);
  }
  __syncthreads();

#pragma unroll 1
  for (int i = 0; i < ntiles; ++i) {
    const int kt = tile_at(i), buf = STAGES == 2 ? (i & 1) : 0;
    if (i + 1 < ntiles) load_tile<KV_FMT, EXPLICIT>(p, g, tile_at(i + 1) * BK, regs);

    // tile class (uniform over the CTA)
    int kmin, kmax;
    bool allv;
    if constexpr (EXPLICIT) {
      const int4 b = s.bounds[kt];
      kmin = b.x, kmax = b.y, allv = b.z != 0;
    } else {
      kmin = p.k_pos_base + kt * BK;
      kmax = p.k_pos_base + min(kt * BK + BK - 1, p.L - 1);
      allv = kt * BK + BK <= p.L;
    }
    const int dmin = qmin - kmax, dmax = qmax - kmin;
    const bool need_mask = !(allv && dmin >= 0 && (p.window == 0 || dmax < p.window));
    const bool need_bias = dmin < kRelExtent;

    // ---- S = Q K^T
    float sc[BK / 8][4];
#pragma unroll
    for (int nt = 0; nt < BK / 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
    const uint16_t* Ks = s.k[buf];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(INGINE_FORCE_SIMT_MMA)
    // Native Volta HMMA.884 Q*K^T: direct SMEM K-loads + hoisted acc8 -> ZERO input shuffles, 8x fewer reductions!
    float sc_v[BK / 8][8];
#pragma unroll
    for (int nt = 0; nt < BK / 8; ++nt)
#pragma unroll
      for (int v = 0; v < 8; ++v) sc_v[nt][v] = 0.f;
#pragma unroll
    for (int kk = 0; kk < DCH / 2; ++kk) {
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const uint2 k0 = mma::ld_smem_u64(smem_addr(Ks + swz<DCH>(nt * 8 + v_idx, kk * 2) + v_kh));
        const uint2 k1 = mma::ld_smem_u64(smem_addr(Ks + swz<DCH>(nt * 8 + v_idx, kk * 2 + 1) + v_kh));
        mma::sm70_mma_f16_direct(sc_v[nt], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], k0.x, k0.y, k1.x, k1.y);
      }
    }
#pragma unroll
    for (int nt = 0; nt < BK / 8; ++nt) mma::sm70_reduce_acc8_to_d4(sc_v[nt], sc[nt]);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700 || defined(INGINE_FORCE_SIMT_MMA))
    // Pascal sm_60/sm_61 Q*K^T: hoist Q gather + FP32 unpack once across all 8 nt tiles (17x fewer shuffles),
    // read K directly from swizzled SMEM via uint4 loads (0 K shuffles), accumulate in exact FP32 fmaf.
    const int g60 = lane >> 2, t60 = lane & 3;
#pragma unroll
    for (int kk = 0; kk < DCH / 2; ++kk) {
      float2 qr0[8], qr1[8];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int sl = 4 * g60 + s;
        qr0[s] = act::unpack2(__shfl_sync(0xffffffffu, qf[kk][0], sl));
        qr1[s] = act::unpack2(__shfl_sync(0xffffffffu, qf[kk][1], sl));
        qr0[4 + s] = act::unpack2(__shfl_sync(0xffffffffu, qf[kk][2], sl));
        qr1[4 + s] = act::unpack2(__shfl_sync(0xffffffffu, qf[kk][3], sl));
      }
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const int ke = nt * 8 + 2 * t60, ko = ke + 1;
        const uint4 ke0 = *reinterpret_cast<const uint4*>(Ks + swz<DCH>(ke, kk * 2));
        const uint4 ke1 = *reinterpret_cast<const uint4*>(Ks + swz<DCH>(ke, kk * 2 + 1));
        const uint4 ko0 = *reinterpret_cast<const uint4*>(Ks + swz<DCH>(ko, kk * 2));
        const uint4 ko1 = *reinterpret_cast<const uint4*>(Ks + swz<DCH>(ko, kk * 2 + 1));
        const uint32_t kew[8] = {ke0.x, ke0.y, ke0.z, ke0.w, ke1.x, ke1.y, ke1.z, ke1.w};
        const uint32_t kow[8] = {ko0.x, ko0.y, ko0.z, ko0.w, ko1.x, ko1.y, ko1.z, ko1.w};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const float2 fke = act::unpack2(kew[s]);
          const float2 fko = act::unpack2(kow[s]);
          sc[nt][0] = fmaf(qr0[s].y, fke.y, fmaf(qr0[s].x, fke.x, sc[nt][0]));
          sc[nt][1] = fmaf(qr0[s].y, fko.y, fmaf(qr0[s].x, fko.x, sc[nt][1]));
          sc[nt][2] = fmaf(qr1[s].y, fke.y, fmaf(qr1[s].x, fke.x, sc[nt][2]));
          sc[nt][3] = fmaf(qr1[s].y, fko.y, fmaf(qr1[s].x, fko.x, sc[nt][3]));
        }
      }
    }
#else
#pragma unroll
    for (int kk = 0; kk < DCH / 2; ++kk) {
      // all of the k16 group's key fragments first, then its 8 MMAs (each MMA no longer waits on the ldmatrix
      // issued right before it)
      unsigned b[BK / 16][4];
#pragma unroll
      for (int np = 0; np < BK / 16; ++np)
        ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3],
                    smem_addr(Ks + swz<DCH>(np * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1))));
#pragma unroll
      for (int np = 0; np < BK / 16; ++np) {
        mma_bf16(sc[2 * np], qf[kk], b[np][0], b[np][1]);
        mma_bf16(sc[2 * np + 1], qf[kk], b[np][2], b[np][3]);
      }
    }
#endif
    // stage the next tile now (its buffer was last read before the previous barrier): the conversion and the
    // shared stores overlap the Q.K^T MMAs in flight instead of trailing the P.V MMAs
    if constexpr (STAGES == 2) {
      if (i + 1 < ntiles) store_tile<KV_FMT, EXPLICIT>(s, buf ^ 1, regs);
    }

    // ---- scores (log2 units), bias, mask
    float rmax[2] = {m[0], m[1]};
#pragma unroll
    for (int nt = 0; nt < BK / 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = e >> 1, jl = nt * 8 + (lane & 3) * 2 + (e & 1);
        float x = sc[nt][e] * kScale;
        if (need_mask || need_bias) {
          const int j_local = kt * BK + jl;
          const int kp = EXPLICIT ? s.kpos[buf][jl] : (p.k_pos_base + j_local);
          const int d = qpos[r] - kp;
          const bool ok = kp >= 0 && d >= 0 && (p.window == 0 || d < p.window) && (EXPLICIT || j_local < p.L);
          if (need_bias && ok && d < kRelExtent) x += bf2f(ingine::gpu::ld_mut(relp[r] + d));
          x = ok ? x * kLog2e : -INFINITY;
        } else {
          x *= kLog2e;
        }
        sc[nt][e] = x;
        rmax[r] = fmaxf(rmax[r], x);
      }
    }
    if (track_heat) {
      // Zero-extra-pass causal thermal heat per 16-key page (4 pages per BK=64 tile); disjoint kt across Split-K.
#pragma unroll
      for (int sub = 0; sub < BK / 16; ++sub) {
        float wmax = -INFINITY;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
          const int nt = 2 * sub + a;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int r = e >> 1;
            if (qtrack[r] && sc[nt][e] > -1e20f) wmax = fmaxf(wmax, sc[nt][e] - qsink[r]);
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
        if (lane == 0 && wmax > -12.0f) {
          const int page = (p.k_pos_base + kt * BK + sub * 16) >> 4;
          if (page >= 0 && page < p.thermal_max_pages) {
            atomicAdd(p.thermal_heat + page, exp2f(fminf(8.0f, wmax)));
          }
        }
      }
    }
    float mref[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
      mref[r] = rmax[r] == -INFINITY ? 0.f : rmax[r];
      const float alpha = exp2f(m[r] - mref[r]);
      m[r] = rmax[r];
      l[r] *= alpha;
#pragma unroll
      for (int dt = 0; dt < D / 8; ++dt) {
        o[dt][2 * r] *= alpha;
        o[dt][2 * r + 1] *= alpha;
      }
    }
#pragma unroll
    for (int nt = 0; nt < BK / 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float pv = exp2f(sc[nt][e] - mref[e >> 1]);
        l[e >> 1] += pv;
        sc[nt][e] = pv * kPScale;
      }
    }

    // ---- O += P V
    const uint16_t* Vs = s.v[buf];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(INGINE_FORCE_SIMT_MMA)
    // Native Volta HMMA.884 P*V: permute P once across all 16 d-tiles (16x fewer A shuffles),
    // direct SMEM V^T loads (0 B shuffles), single acc8 reduction per d-tile (4x fewer reductions).
    unsigned pa[BK / 16][4];
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      mma::sm70_permute_a(pack_half2(sc[2 * kk][0], sc[2 * kk][1]), pack_half2(sc[2 * kk][2], sc[2 * kk][3]),
                          pack_half2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]),
                          pack_half2(sc[2 * kk + 1][2], sc[2 * kk + 1][3]), pa[kk][0], pa[kk][1], pa[kk][2],
                          pa[kk][3]);
    }
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) {
      const int d_col = dt * 8 + v_idx;
      float ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kk = 0; kk < BK / 16; ++kk) {
        // Transposed V-SMEM [D][BK]: 2 conflict-free 64-bit loads replace 8 scalar 16-bit loads + shift/ORs.
        const uint2 v_lo = mma::ld_smem_u64(smem_addr(Vs + swz<8>(d_col, kk * 2) + v_kh));
        const uint2 v_hi = mma::ld_smem_u64(smem_addr(Vs + swz<8>(d_col, kk * 2 + 1) + v_kh));
        mma::sm70_mma_f16_direct(ov, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], v_lo.x, v_lo.y, v_hi.x, v_hi.y);
      }
      mma::sm70_reduce_acc8_to_d4(ov, o[dt]);
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700 || defined(INGINE_FORCE_SIMT_MMA))
    // Pascal sm_60/sm_61 P*V: hoist P gather + FP32 unpack once across all 16 d-tiles (36x fewer shuffles),
    // load FP16 V[k, d0..d1] via 32-bit SMEM reads (0 V shuffles), accumulate in exact FP32 fmaf.
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const unsigned a0 = pack_half2(sc[2 * kk][0], sc[2 * kk][1]);
      const unsigned a1 = pack_half2(sc[2 * kk][2], sc[2 * kk][3]);
      const unsigned a2 = pack_half2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
      const unsigned a3 = pack_half2(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
      float2 pr0[8], pr1[8];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int sl = 4 * g60 + s;
        const uint32_t w0 = __shfl_sync(0xffffffffu, a0, sl);
        const uint32_t w1 = __shfl_sync(0xffffffffu, a1, sl);
        const uint32_t w2 = __shfl_sync(0xffffffffu, a2, sl);
        const uint32_t w3 = __shfl_sync(0xffffffffu, a3, sl);
        pr0[s] = __half22float2(*reinterpret_cast<const __half2*>(&w0));
        pr1[s] = __half22float2(*reinterpret_cast<const __half2*>(&w1));
        pr0[4 + s] = __half22float2(*reinterpret_cast<const __half2*>(&w2));
        pr1[4 + s] = __half22float2(*reinterpret_cast<const __half2*>(&w3));
      }
#pragma unroll
      for (int dt = 0; dt < D / 8; ++dt) {
        const int d_off = 2 * t60;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int kb = kk * 16 + 2 * k;
          const uint32_t v0 = mma::ld_smem_u32(smem_addr(Vs + swz<DCH>(kb, dt) + d_off));
          const uint32_t v1 = mma::ld_smem_u32(smem_addr(Vs + swz<DCH>(kb + 1, dt) + d_off));
          const float2 fv0 = __half22float2(*reinterpret_cast<const __half2*>(&v0));
          const float2 fv1 = __half22float2(*reinterpret_cast<const __half2*>(&v1));
          o[dt][0] = fmaf(pr0[k].y, fv1.x, fmaf(pr0[k].x, fv0.x, o[dt][0]));
          o[dt][1] = fmaf(pr0[k].y, fv1.y, fmaf(pr0[k].x, fv0.y, o[dt][1]));
          o[dt][2] = fmaf(pr1[k].y, fv1.x, fmaf(pr1[k].x, fv0.x, o[dt][2]));
          o[dt][3] = fmaf(pr1[k].y, fv1.y, fmaf(pr1[k].x, fv0.y, o[dt][3]));
        }
      }
    }
#else
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const unsigned a[4] = {pack_half2(sc[2 * kk][0], sc[2 * kk][1]), pack_half2(sc[2 * kk][2], sc[2 * kk][3]),
                             pack_half2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]),
                             pack_half2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
      for (int dq = 0; dq < D / 32; ++dq) {  // two value fragment loads, then their four MMAs
        unsigned b[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h)
          ldmatrix_x4_t(b[h][0], b[h][1], b[h][2], b[h][3],
                        smem_addr(Vs + swz<DCH>(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                                (2 * dq + h) * 2 + (lane >> 4))));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          mma_f16(o[2 * (2 * dq + h)], a, b[h][0], b[h][1]);
          mma_f16(o[2 * (2 * dq + h) + 1], a, b[h][2], b[h][3]);
        }
      }
    }
#endif

    __syncthreads();
    if constexpr (STAGES == 1) {
      if (i + 1 < ntiles) {
        store_tile<KV_FMT, EXPLICIT>(s, 0, regs);
        __syncthreads();
      }
    }
  }

  // ---- epilogue (or save online-softmax partials for Split-K / paged KV batch)
  if constexpr (SPLIT_K) {
    const int sp = blockIdx.z;
    const size_t sp_base = size_t(sp) * p.T * kHeads;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float lr = l[r];
      lr += __shfl_xor_sync(0xffffffffu, lr, 1);
      lr += __shfl_xor_sync(0xffffffffu, lr, 2);
      const int R = R0 + warp * 16 + (lane >> 2) + r * 8;
      if (R >= rows) continue;
      const int t = R / GQA, h = g * GQA + R % GQA;
      const size_t rh = sp_base + size_t(t) * kHeads + h;
      if ((lane & 3) == 0) {
        p.split_ml[rh * 2 + 0] = m[r];
        p.split_ml[rh * 2 + 1] = lr;
      }
#pragma unroll
      for (int dt = 0; dt < D / 8; ++dt) {
        const int col = dt * 8 + (lane & 3) * 2;
        p.split_o[rh * D + col] = o[dt][2 * r];
        p.split_o[rh * D + col + 1] = o[dt][2 * r + 1];
      }
    }
    return;
  }
  if (p.partial_o && !p.partial_final) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float lr = l[r];
      lr += __shfl_xor_sync(0xffffffffu, lr, 1);
      lr += __shfl_xor_sync(0xffffffffu, lr, 2);
      const int R = R0 + warp * 16 + (lane >> 2) + r * 8;
      if (R >= rows) continue;
      const int t = R / GQA, h = g * GQA + R % GQA;
      const size_t rh = size_t(t) * kHeads + h;
      if ((lane & 3) == 0) {
        p.partial_m[rh] = m[r];
        p.partial_l[rh] = lr;
      }
#pragma unroll
      for (int dt = 0; dt < D / 8; ++dt) {
        const int col = dt * 8 + (lane & 3) * 2;
        p.partial_o[rh * D + col] = o[dt][2 * r];
        p.partial_o[rh * D + col + 1] = o[dt][2 * r + 1];
      }
    }
    return;
  }
  const uint16_t* proj = reinterpret_cast<const uint16_t*>(p.proj);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float lr = l[r];
    lr += __shfl_xor_sync(0xffffffffu, lr, 1);
    lr += __shfl_xor_sync(0xffffffffu, lr, 2);
    const int R = R0 + warp * 16 + (lane >> 2) + r * 8;
    if (R >= rows) continue;
    const int t = R / GQA, h = g * GQA + R % GQA;
    const uint16_t* prow = proj + size_t(t) * p.ld;
    const float lse = (m[r] + log2f(lr)) * kLn2;
    const float factor = 1.f / (1.f + expf(-(lse - bf2f(prow[SINK_COL + h]))));
    uint16_t* out = reinterpret_cast<uint16_t*>(p.out) + (size_t(t) * kHeads + h) * D;
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) {
      const int col = dt * 8 + (lane & 3) * 2;
      const uint32_t gw = *reinterpret_cast<const uint32_t*>(prow + GATE_COL + h * D + col);
      const float g0 = bf_lo(gw), g1 = bf_hi(gw);
      const float a0 = round_bf16(o[dt][2 * r] * kPUnscale / lr * factor);
      const float a1 = round_bf16(o[dt][2 * r + 1] * kPUnscale / lr * factor);
      const float s0 = 1.f / (1.f + expf(-g0)), s1 = 1.f / (1.f + expf(-g1));
      *reinterpret_cast<uint32_t*>(out + col) = pack_bf16x2(a0 * s0, a1 * s1);
    }
  }
#endif
}

__global__ void __launch_bounds__(D) attn_split_combine_kernel(const AttnParams p, int nsplits) {
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const size_t stride_rh = size_t(p.T) * kHeads;
  const size_t rh0 = size_t(t) * kHeads + h;
  float m_max = -INFINITY;
  for (int sp = 0; sp < nsplits; ++sp) {
    const float ms = p.split_ml[(size_t(sp) * stride_rh + rh0) * 2 + 0];
    m_max = fmaxf(m_max, ms);
  }
  float o_sum = 0.f, l_sum = 0.f;
  for (int sp = 0; sp < nsplits; ++sp) {
    const size_t rh = size_t(sp) * stride_rh + rh0;
    const float ms = p.split_ml[rh * 2 + 0];
    const float ls = p.split_ml[rh * 2 + 1];
    if (ls > 0.f && ms > -INFINITY) {
      const float w = exp2f(ms - m_max);
      l_sum += ls * w;
      o_sum += p.split_o[rh * D + d] * w;
    }
  }
  const uint16_t* prow = reinterpret_cast<const uint16_t*>(p.proj) + size_t(t) * p.ld;
  const float lse = (m_max + log2f(l_sum)) * kLn2;
  const float factor = 1.f / (1.f + expf(-(lse - bf2f(prow[SINK_COL + h]))));
  const float a = round_bf16(o_sum * kPUnscale / l_sum * factor);
  const float gv = bf2f(prow[GATE_COL + h * D + d]);
  const float sg = 1.f / (1.f + expf(-gv));
  reinterpret_cast<uint16_t*>(p.out)[rh0 * D + d] = f2bf_bits(a * sg);
}

int pick_prefill_splits(const AttnParams& p, int grid_x) {
  if (p.window != 0 || p.partial_o != nullptr || !p.split_o || !p.split_ml || p.split_max < 2) return 1;
  const int total_tiles = (p.L + BK - 1) / BK;
  if (p.force_split_k) return std::min(p.split_max, std::max(1, total_tiles / 16));
  // Opt-in via INGINE_PREFILL_ATTN_SPLIT_K ("auto" or integer >= 2); default OFF (1) to preserve exact
  // bit-for-bit FP32 logit parity with single-pass FlashAttention across all context lengths.
  static const int env_splits = [] {
    const char* e = std::getenv("INGINE_PREFILL_ATTN_SPLIT_K");
    if (!e || e[0] == '\0') return 1;
    if (std::strcmp(e, "auto") == 0) return -1;
    const int v = std::atoi(e);
    return v >= 2 ? v : 1;
  }();
  if (env_splits == 1) return 1;
  if (env_splits >= 2) return std::min(std::min(env_splits, p.split_max), std::max(1, total_tiles / 16));
  if (p.L < 16384) return 1;
  const int max_s = std::min(p.split_max, total_tiles / 64);
  if (max_s < 2) return 1;
  int dev = 0;
  cudaGetDevice(&dev);
  static std::atomic<int> cached_sm[32]{};
  int sm = (dev >= 0 && dev < 32) ? cached_sm[dev].load(std::memory_order_relaxed) : 0;
  if (sm <= 0) {
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    if (sm <= 0) sm = 80;
    if (dev >= 0 && dev < 32) cached_sm[dev].store(sm, std::memory_order_relaxed);
  }
  const int base_ctas = grid_x * kKvHeads;
  const float base_cost = float((base_ctas + sm - 1) / sm);
  int best_s = 1;
  float best_cost = base_cost;
  for (int s = 2; s <= max_s; ++s) {
    const float cost = float((base_ctas * s + sm - 1) / sm) / float(s);
    if (cost < best_cost * 0.96f) {
      best_cost = cost;
      best_s = s;
    }
  }
  return (best_cost <= base_cost * 0.92f) ? best_s : 1;
}

std::atomic<uint64_t> g_split_dispatches{0};

template <int KV_FMT, bool EXPLICIT>
void launch(const AttnParams& p, cudaStream_t stream) {
  const int grid_x = (GQA * p.T + BR - 1) / BR;
  const int nsplits = EXPLICIT ? 1 : pick_prefill_splits(p, grid_x);
  const bool optin = current_max_smem_optin() >= int(sizeof(Smem<2>));
  if constexpr (!EXPLICIT) {
    if (nsplits > 1) {
      g_split_dispatches.fetch_add(1, std::memory_order_relaxed);
      const dim3 grid(grid_x, kKvHeads, nsplits);
      if (optin) {
        static std::atomic<uint32_t> attr_done_sp{0};
        int dev = 0;
        cudaGetDevice(&dev);
        const uint32_t bit = 1u << (dev & 31);
        if (!(attr_done_sp.load(std::memory_order_acquire) & bit)) {
          const cudaError_t attr = cudaFuncSetAttribute(
              attn_kernel<KV_FMT, false, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Smem<2>)));
          if (attr != cudaSuccess) throw std::runtime_error("prefill attention split: shared memory attribute failed");
          attr_done_sp.fetch_or(bit, std::memory_order_release);
        }
        attn_kernel<KV_FMT, false, 2, true><<<grid, NT, sizeof(Smem<2>), stream>>>(p);
      } else {
        attn_kernel<KV_FMT, false, 1, true><<<grid, NT, sizeof(Smem<1>), stream>>>(p);
      }
      attn_split_combine_kernel<<<dim3(p.T, kHeads), D, 0, stream>>>(p, nsplits);
      return;
    }
  }
  const dim3 grid(grid_x, kKvHeads);
  if (optin) {
    static std::atomic<uint32_t> attr_done{0};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t bit = 1u << (dev & 31);
    if (!(attr_done.load(std::memory_order_acquire) & bit)) {
      const cudaError_t attr = cudaFuncSetAttribute(
          attn_kernel<KV_FMT, EXPLICIT, 2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Smem<2>)));
      if (attr != cudaSuccess) throw std::runtime_error("prefill attention: shared memory attribute failed");
      attr_done.fetch_or(bit, std::memory_order_release);
    }
    attn_kernel<KV_FMT, EXPLICIT, 2, false><<<grid, NT, sizeof(Smem<2>), stream>>>(p);
  } else {
    // Turing (64 KiB opt-in) and Pascal (48 KiB) use single-stage K/V SMEM (34,308 B <= 48 KiB).
    attn_kernel<KV_FMT, EXPLICIT, 1, false><<<grid, NT, sizeof(Smem<1>), stream>>>(p);
  }
}

// ---- 128-CTA split-K Q4_0 decode chunk kernel for streamed paged KV (T <= 8)
// Replaces the 8-CTA 128-row prefill kernel during M=1..8 streamed decode so every SM stays saturated
// with coalesced 64-byte Q4_0 reads and 16 KiB SMEM (works on Pascal..Blackwell, zero FP16 ALU traps).

constexpr int kDecodeWsStride = D + 2;  // [0..127]=O, [128]=m, [129]=l

template <int M_CAP>
__global__ void __launch_bounds__(NT, 1) decode_q4_split_kernel(const AttnParams p, int nsplits) {
  const int split = blockIdx.x;
  const int g = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int M = p.T;
  const int R = M * GQA;
  const int blk = lane >> 3;
  const int d0 = lane * 4;

  __shared__ float sq[M_CAP * GQA][D];
  __shared__ float sm_row_o[NWARPS][D];
  __shared__ float sm_row_m[NWARPS];
  __shared__ float sm_row_l[NWARPS];

  const int total_q = R * D;
  for (int idx = tid; idx < total_q; idx += NT) {
    const int r = idx / D, d = idx % D;
    const int t = r / GQA, h = g * GQA + (r % GQA);
    sq[r][d] = bf2f(reinterpret_cast<const uint16_t*>(p.q)[(size_t(t) * kHeads + h) * D + d]);
  }
  __syncthreads();

  int qpos[M_CAP];
  const uint16_t* relp[M_CAP * GQA];
#pragma unroll
  for (int t = 0; t < M_CAP; ++t) qpos[t] = p.pos0 + min(t, M - 1);
#pragma unroll
  for (int r = 0; r < M_CAP * GQA; ++r) {
    const int t = min(r / GQA, M - 1), h = g * GQA + (r % GQA);
    relp[r] = reinterpret_cast<const uint16_t*>(p.rel) + (size_t(t) * kHeads + h) * kRelExtent;
  }

  float ow[M_CAP * GQA][4];
  float mw[M_CAP * GQA], lw[M_CAP * GQA];
#pragma unroll
  for (int r = 0; r < M_CAP * GQA; ++r) {
    ow[r][0] = ow[r][1] = ow[r][2] = ow[r][3] = 0.f;
    mw[r] = -INFINITY;
    lw[r] = 0.f;
  }

  const int chunk = (p.L + nsplits - 1) / nsplits;
  const int j_begin = split * chunk;
  const int j_end = min(p.L, j_begin + chunk);
  const int max_qpos = p.pos0 + M - 1;
  const int page_mask = p.k_pages ? ((1 << p.page_shift) - 1) : 0;

  for (int j = j_begin + warp; j < j_end; j += NWARPS) {
    const int kp = p.k_pos_base + j;
    if (kp > max_qpos) break;
    const uint8_t* Krow;
    const uint8_t* Vrow;
    if (p.k_pages) {
      Krow = static_cast<const uint8_t*>(p.k_pages[j >> p.page_shift]) + size_t(j & page_mask) * kKvQ4RowBytes;
      Vrow = static_cast<const uint8_t*>(p.v_pages[j >> p.page_shift]) + size_t(j & page_mask) * kKvQ4RowBytes;
    } else {
      Krow = static_cast<const uint8_t*>(p.k) + size_t(j) * kKvQ4RowBytes;
      Vrow = static_cast<const uint8_t*>(p.v) + size_t(j) * kKvQ4RowBytes;
    }
    const uint16_t knib = ingine::gpu::ld_mut(reinterpret_cast<const uint16_t*>(Krow + g * 64 + lane * 2));
    const uint16_t ks_u = ingine::gpu::ld_mut(reinterpret_cast<const uint16_t*>(Krow + kKvQ4NibbleBytes + g * 8 + blk * 2));
    const uint16_t vnib = ingine::gpu::ld_mut(reinterpret_cast<const uint16_t*>(Vrow + g * 64 + lane * 2));
    const uint16_t vs_u = ingine::gpu::ld_mut(reinterpret_cast<const uint16_t*>(Vrow + kKvQ4NibbleBytes + g * 8 + blk * 2));
    const float kd_raw = __half2float(__ushort_as_half(ks_u));
    const float vd_raw = __half2float(__ushort_as_half(vs_u));
    const float kd = isfinite(kd_raw) ? kd_raw : 0.f;
    const float vd = isfinite(vd_raw) ? vd_raw : 0.f;
    const float k_neg8 = -8.f * kd, v_neg8 = -8.f * vd;
    const float k0 = fmaf(float(knib & 0xfu), kd, k_neg8);
    const float k1 = fmaf(float((knib >> 4) & 0xfu), kd, k_neg8);
    const float k2 = fmaf(float((knib >> 8) & 0xfu), kd, k_neg8);
    const float k3 = fmaf(float((knib >> 12) & 0xfu), kd, k_neg8);
    const float v0 = fmaf(float(vnib & 0xfu), vd, v_neg8);
    const float v1 = fmaf(float((vnib >> 4) & 0xfu), vd, v_neg8);
    const float v2 = fmaf(float((vnib >> 8) & 0xfu), vd, v_neg8);
    const float v3 = fmaf(float((vnib >> 12) & 0xfu), vd, v_neg8);

#pragma unroll
    for (int r = 0; r < M_CAP * GQA; ++r) {
      if (r >= R) break;
      const int t = r / GQA;
      const int dist = qpos[t] - kp;
      if (dist < 0) continue;
      const float4 qv = *reinterpret_cast<const float4*>(&sq[r][d0]);
      float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      float score = dot * kScale;
      if (dist < kRelExtent) score += bf2f(ingine::gpu::ld_mut(relp[r] + dist));
      score *= kLog2e;
      const float m_new = fmaxf(mw[r], score);
      const float alpha = (mw[r] == -INFINITY) ? 0.f : exp2f(mw[r] - m_new);
      const float pv = exp2f(score - m_new);
      mw[r] = m_new;
      lw[r] = fmaf(lw[r], alpha, pv);
      ow[r][0] = fmaf(ow[r][0], alpha, pv * v0);
      ow[r][1] = fmaf(ow[r][1], alpha, pv * v1);
      ow[r][2] = fmaf(ow[r][2], alpha, pv * v2);
      ow[r][3] = fmaf(ow[r][3], alpha, pv * v3);
    }
  }

  for (int r = 0; r < R; ++r) {
    if (lane == 0) {
      sm_row_m[warp] = mw[r];
      sm_row_l[warp] = lw[r];
    }
    *reinterpret_cast<float4*>(&sm_row_o[warp][d0]) = make_float4(ow[r][0], ow[r][1], ow[r][2], ow[r][3]);
    __syncthreads();
    if (tid < D) {
      float mmax = -INFINITY;
#pragma unroll
      for (int w = 0; w < NWARPS; ++w) mmax = fmaxf(mmax, sm_row_m[w]);
      float lsum = 0.f, osum = 0.f;
      if (mmax > -INFINITY) {
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
          if (sm_row_l[w] > 0.f) {
            const float fac = exp2f(sm_row_m[w] - mmax);
            lsum += sm_row_l[w] * fac;
            osum = fmaf(sm_row_o[w][tid], fac, osum);
          }
        }
      }
      const int t = r / GQA, h = g * GQA + (r % GQA);
      float* dst = p.decode_ws + (((size_t(split) * M + t) * kHeads + h) * kDecodeWsStride);
      dst[tid] = osum;
      if (tid == 0) {
        dst[D] = mmax;
        dst[D + 1] = lsum;
      }
    }
    __syncthreads();
  }
}

__global__ void reduce_q4_splits_kernel(const AttnParams p, int nsplits) {
  const int rh = blockIdx.x;
  const int d = threadIdx.x;
  const int M = p.T;
  const int t = rh / kHeads, h = rh % kHeads;
  const bool resume = (p.partial_o != nullptr && !p.partial_init);

  float mmax = resume ? p.partial_m[rh] : -INFINITY;
  for (int s = 0; s < nsplits; ++s) {
    const float* src = p.decode_ws + (((size_t(s) * M + t) * kHeads + h) * kDecodeWsStride);
    mmax = fmaxf(mmax, src[D]);
  }
  float lsum = 0.f, osum = 0.f;
  if (mmax > -INFINITY) {
    if (resume) {
      const float lp = p.partial_l[rh];
      if (lp > 0.f) {
        const float fac = exp2f(p.partial_m[rh] - mmax);
        lsum = lp * fac;
        osum = p.partial_o[size_t(rh) * D + d] * fac;
      }
    }
    for (int s = 0; s < nsplits; ++s) {
      const float* src = p.decode_ws + (((size_t(s) * M + t) * kHeads + h) * kDecodeWsStride);
      const float ls = src[D + 1];
      if (ls > 0.f) {
        const float fac = exp2f(src[D] - mmax);
        lsum += ls * fac;
        osum = fmaf(src[d], fac, osum);
      }
    }
  }

  if (p.partial_o && !p.partial_final) {
    p.partial_o[size_t(rh) * D + d] = osum;
    if (d == 0) {
      p.partial_m[rh] = mmax;
      p.partial_l[rh] = lsum;
    }
    return;
  }

  const uint16_t* prow = reinterpret_cast<const uint16_t*>(p.proj) + size_t(t) * p.ld;
  const float lse = (mmax + log2f(lsum)) * kLn2;
  const float factor = 1.f / (1.f + expf(-(lse - bf2f(prow[SINK_COL + h]))));
  const float a = round_bf16((osum / lsum) * factor);
  const float gate = bf2f(prow[GATE_COL + h * D + d]);
  const float sg = 1.f / (1.f + expf(-gate));
  reinterpret_cast<uint16_t*>(p.out)[size_t(rh) * D + d] = f2bf_bits(a * sg);
}

void launch_decode_q4_split(const AttnParams& p, cudaStream_t stream) {
  const int nsplits = std::max(1, std::min(p.decode_splits, (p.L + 127) / 128));
  const dim3 grid(nsplits, kKvHeads);
  if (p.T <= 1) decode_q4_split_kernel<1><<<grid, NT, 0, stream>>>(p, nsplits);
  else if (p.T <= 2) decode_q4_split_kernel<2><<<grid, NT, 0, stream>>>(p, nsplits);
  else if (p.T <= 4) decode_q4_split_kernel<4><<<grid, NT, 0, stream>>>(p, nsplits);
  else decode_q4_split_kernel<8><<<grid, NT, 0, stream>>>(p, nsplits);
  reduce_q4_splits_kernel<<<p.T * kHeads, D, 0, stream>>>(p, nsplits);
}

// ---- sliding-visit key rows

constexpr int kRowVecs = kKvDim * 2 / 16;  // 16-byte vectors per key row (128)

__global__ void ring_gather_kernel(const uint4* __restrict__ k_ring, const uint4* __restrict__ v_ring,
                                   const int64_t* __restrict__ ring_pos, int pos0, int T, uint4* __restrict__ k_rows,
                                   uint4* __restrict__ v_rows, int* __restrict__ kpos, int kpos_rows) {
  const int i = blockIdx.x, slot = (pos0 + i) & (kRelExtent - 1);
  const int64_t rp = ingine::gpu::ld_mut(ring_pos + slot);
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  ingine::gpu::st_mut(k_rows + size_t(i) * kRowVecs + threadIdx.x,
                      rp >= 0 ? ingine::gpu::ld_mut(k_ring + size_t(slot) * kRowVecs + threadIdx.x) : z);
  ingine::gpu::st_mut(v_rows + size_t(i) * kRowVecs + threadIdx.x,
                      rp >= 0 ? ingine::gpu::ld_mut(v_ring + size_t(slot) * kRowVecs + threadIdx.x) : z);
  if (threadIdx.x == 0) ingine::gpu::st_mut(kpos + i, int(rp));
  for (int r = kRelExtent + i * kRowVecs + threadIdx.x; r < kpos_rows; r += gridDim.x * kRowVecs)
    ingine::gpu::st_mut(kpos + r, r - kRelExtent < T ? pos0 + r - kRelExtent : -1);
}

__global__ void ring_update_kernel(const uint4* __restrict__ k_rows, const uint4* __restrict__ v_rows, int pos0, int T,
                                   uint4* __restrict__ k_ring, uint4* __restrict__ v_ring, int64_t* __restrict__ ring_pos) {
  const int n = min(T, kRelExtent);
  const int c = T - n + blockIdx.x;  // chunk row
  const int pos = pos0 + c, slot = pos & (kRelExtent - 1);
  ingine::gpu::st_mut(k_ring + size_t(slot) * kRowVecs + threadIdx.x,
                      ingine::gpu::ld_mut(k_rows + size_t(kRelExtent + c) * kRowVecs + threadIdx.x));
  ingine::gpu::st_mut(v_ring + size_t(slot) * kRowVecs + threadIdx.x,
                      ingine::gpu::ld_mut(v_rows + size_t(kRelExtent + c) * kRowVecs + threadIdx.x));
  if (threadIdx.x == 0) ingine::gpu::st_mut(ring_pos + slot, int64_t(pos));
}

__global__ void bounds_kernel(const int* __restrict__ kpos, int L, int4* __restrict__ bounds) {
  const int tile = blockIdx.x, lane = threadIdx.x;
  int lo = INT_MAX, hi = INT_MIN, valid = 0;
#pragma unroll
  for (int i = 0; i < BK / 32; ++i) {
    const int j = tile * BK + i * 32 + lane;
    const int kp = j < L ? ingine::gpu::ld_mut(kpos + j) : -1;
    if (kp >= 0) {
      lo = min(lo, kp);
      hi = max(hi, kp);
      ++valid;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
    hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    valid += __shfl_xor_sync(0xffffffffu, valid, o);
  }
  if (lane == 0) ingine::gpu::st_mut(bounds + tile, make_int4(lo, hi, valid == BK ? 1 : 0, valid > 0 ? 1 : 0));
}

}  // namespace

void attention(const AttnParams& p, cudaStream_t stream) {
  const bool have_kv = (p.k && p.v) || (p.kv_q4 && p.k_pages && p.v_pages && p.page_shift > 0);
  const bool have_out = p.partial_final ? (p.out != nullptr && p.proj != nullptr) : (p.partial_o && p.partial_m && p.partial_l);
  if (p.T <= 0 || p.L <= 0 || !p.q || !have_kv || !p.rel || !have_out)
    throw std::invalid_argument("prefill attention: missing argument");
  const bool expl = p.kpos != nullptr;
  if (expl && (!p.bounds || (p.L + BK - 1) / BK > kAttnMaxTiles))
    throw std::invalid_argument("prefill attention: explicit keys need bounds and at most 64 tiles");
  if (p.kv_fp8 && p.kv_q4)
    throw std::invalid_argument("prefill attention: kv_fp8 and kv_q4 are mutually exclusive");
  if (p.kv_page_row && (expl || p.kv_q4 || p.k_pages || p.kv_page_visits <= p.kv_page_visit || p.kv_page_visit < 0))
    throw std::invalid_argument("prefill attention: pool paging is for full layers with BF16/FP8 keys");
  if (p.kv_v4 && !(p.kv_fp8 && p.kv_page_row))
    throw std::invalid_argument("prefill attention: FP4 values need FP8 keys in the paged pool");
  if (p.kv_v4) {
    launch<3, false>(p, stream);
  } else if (p.kv_q4) {
    if (expl) throw std::invalid_argument("prefill attention: kv_q4 is supported on full layers only");
    if (p.T <= 8 && p.decode_ws && p.decode_splits > 0) {
      launch_decode_q4_split(p, stream);
    } else {
      launch<2, false>(p, stream);
    }
  } else if (p.kv_fp8) {
    if (expl) launch<1, true>(p, stream);
    else launch<1, false>(p, stream);
  } else {
    if (expl) launch<0, true>(p, stream);
    else launch<0, false>(p, stream);
  }
}

uint64_t attention_split_dispatches() { return g_split_dispatches.load(std::memory_order_relaxed); }

void ring_gather(const ActT* k_ring, const ActT* v_ring, const int64_t* ring_pos, int pos0, int T,
                 ActT* k_rows, ActT* v_rows, int* kpos, int kpos_rows, cudaStream_t stream) {
  ring_gather_kernel<<<kRelExtent, kRowVecs, 0, stream>>>(
      reinterpret_cast<const uint4*>(k_ring), reinterpret_cast<const uint4*>(v_ring), ring_pos, pos0, T,
      reinterpret_cast<uint4*>(k_rows), reinterpret_cast<uint4*>(v_rows), kpos, kpos_rows);
}

void ring_update(const ActT* k_rows, const ActT* v_rows, int pos0, int T, ActT* k_ring,
                 ActT* v_ring, int64_t* ring_pos, cudaStream_t stream) {
  ring_update_kernel<<<std::min(T, kRelExtent), kRowVecs, 0, stream>>>(
      reinterpret_cast<const uint4*>(k_rows), reinterpret_cast<const uint4*>(v_rows), pos0, T,
      reinterpret_cast<uint4*>(k_ring), reinterpret_cast<uint4*>(v_ring), ring_pos);
}

void key_tile_bounds(const int* kpos, int L, int4* bounds, cudaStream_t stream) {
  bounds_kernel<<<(L + BK - 1) / BK, 32, 0, stream>>>(kpos, L, bounds);
}

}  // namespace ingine::kernels::prefill
