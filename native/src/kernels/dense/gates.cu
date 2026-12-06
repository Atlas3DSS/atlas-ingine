// message_gates: loop-pass message gates (rank-64 down projection, tanh forget/gain, gated mix, RMS norm).
//
// Design. Per gate the work is a chain of all-to-all dependencies (row norms -> 64 down outputs -> 2304
// gated channels -> their RMS norm), so each gate is one cluster of CL = 16 CTAs (non-portable size; with
// 8 the FP32 forget/gain slices would not fit in shared memory) and the dependencies are crossed with
// distributed shared memory instead of extra launches. Per-SM DRAM concurrency is the limit for such a
// small grid (~110 KB per SM at G = 3), so every weight byte is requested before the PDL wait. CTA r of
// gate g:
// * issues cp.async copies of its forget/gain row slices (rows [r * 144, +144), padded rows in shared
//   memory) and 16-byte streaming loads of its 4 rows of `w_down` (2 warps per row: half 0 against n(h),
//   half 1 against n(msg)) into registers;
// * row norms and down projection, up to 4 tokens at a time (one for FP32 forget/gain slices: no room for
//   more staging buffers): every thread loads its 9 inputs of h and of msg per token once and keeps them in
//   registers; one block sum gives the group's sums of squares (each CTA computes all of them, so all CTAs
//   normalise identically); bf16(x * rinv) is staged in shared memory, one buffer per token, and after one
//   barrier every warp dots its row half against each. (The inputs are not read twice: with the slices in
//   shared memory the L1 keeps little of them, and a second read is a second fetch from the L2: 0.8 us per
//   call at M = 2, 3 us at M = 8.)
// * the 4 BF16-rounded down outputs of a token go as one 16-byte st.async store to every CTA's copy of g
//   [M, 64], completing on the receiver's mbarrier (dsmem.cuh: no cluster barrier round trip); this thread's
//   h, msg, norm_w values load meanwhile;
// * forget/gain: one thread per channel reads its two weight rows from shared memory (16-byte chunks,
//   the 16-byte row padding puts 8 consecutive threads in distinct banks) against broadcast g, applies
//   gated = (1 - tanh) h + tanh msg in registers, a block sum gives the CTA's per-token sum of squares,
//   sent to every CTA the same way; each CTA then normalises and writes its own channels.
// Every CTA sums the received partials in the same order, so all CTAs use identical g and norms.
// pdl=True: all weight copies/loads are issued before griddepcontrol.wait (pdl_wait_fenced: ptxas would sink
// them below a plain wait), h/msg are read after it.
// Ported from engine/csrc/dense/gates.cu (torch launchers -> raw pointers). Results are bit-identical to that
// kernel: same thread layout, expressions and order of every FP32 sum; changed are the barriers (norms of
// several tokens in one reduction, tokens staged in groups, single-barrier block sums, mbarrier exchanges),
// the single read of the inputs and the prefetch.
#include <cooperative_groups.h>

#include "kernels/common/l2.cuh"
#include "kernels/dense/cluster.cuh"
#include "kernels/dense/dense.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/dsmem.cuh"
#include "kernels/dense/reduce.cuh"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace cg = cooperative_groups;

namespace ingine::kernels::dense {
namespace {

constexpr int RANK = 64;
// L2 class of the weight loads (l2.cuh): none. Evict::last does keep the gate weights (56 MB over the loop
// layers) and the router matrices in the L2 through a token's weight streams, but the decode step was ~2%
// slower with it: their fetch already overlaps the previous kernel, and the L2 (~96 MB) then has ~25 MB
// left for everything else.
constexpr l2::Evict WEIGHT_L2 = l2::Evict::none;

struct GateArgs {
  const float* h;    // [G, M, H], or [M, H] read by every gate (h_shared)
  bool h_shared;
  const float* msg;  // [G, M, H]
  const ActT* w_down;  // [G, 64, 2H]
  const void* w_forget;         // [G, H, 64] fp32 or bf16
  const void* w_gain;
  const float* norm_w;  // [G, H]
  ActT* out_bf16;  // [G, M, H]
  float* out_f32;           // [G, M, H] or null
  uint32_t zero;            // 0 (opaque to the compiler: pdl_wait_fenced)
};

template <int CL, bool FG32>
struct GateCfg {
  static constexpr int RPC = RANK / CL;           // down rows per CTA
  static constexpr int NW = 2 * RPC;              // warps: (row, half)
  static constexpr int NT = 32 * NW;              // threads
  static constexpr int CPC = H / CL;              // channels per CTA (one thread each in the forget/gain phase)
  static constexpr int FGB = FG32 ? 4 : 2;        // bytes per forget/gain weight
  static constexpr int ROW = RANK * FGB;          // bytes of one forget/gain row
  static constexpr int RS = ROW + 16;             // padded row stride in shared memory (no bank conflicts)
  static constexpr int SLICE = CPC * RS;          // bytes of one padded matrix slice
  static_assert(CPC <= NT && ROW % 16 == 0 && RPC == 4, "uneven split");
  static constexpr int SMEM = 2 * SLICE;
  static constexpr int XMAX = FG32 ? 1 : 4;       // tokens staged per barrier (one staging buffer each)
};

template <int CL, bool FG32, int M>
__global__ void __launch_bounds__(GateCfg<CL, FG32>::NT) gates_kernel(GateArgs a) {
  using C = GateCfg<CL, FG32>;
  constexpr int DCH = H / (8 * 32);  // 9 chunks of 8 down weights per lane
  constexpr int XPT = H / C::NT;     // inputs per thread per half when staging x
  constexpr int MQ = (M + 3) / 4;    // 16-byte stores holding M values
  constexpr int XG = M < C::XMAX ? M : C::XMAX;  // tokens per staging group
  static_assert(H % C::NT == 0, "x staging split");
  extern __shared__ __align__(16) uint8_t fg[];  // forget slice, then gain slice (padded rows)
  __shared__ __align__(16) float gall[M][RANK];  // full down output (BF16 values), received
  // bf16([n(h), n(msg)]) of the tokens of a group (M = 1 with FP16 slices: two, the shared-memory size the
  // plain step was tuned with)
  __shared__ __align__(16) ActT xs[M == 1 && C::XMAX > 1 ? 2 : XG][2 * H];
  __shared__ __align__(16) float part[M][2][C::RPC];  // per-half partial dots
  __shared__ __align__(16) float ssall[CL][4 * MQ];   // per-CTA sums of squares of the gated output, received
  __shared__ float red[C::NW * 32], red2[C::NW * 32];
  __shared__ __align__(8) uint64_t mbar[2];  // g, sums of squares

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
#else
  const int rank = blockIdx.x % CL;
#endif
  const int g = blockIdx.x / CL;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int rl = warp >> 1, half = warp & 1;  // down projection: warp = (row_local, half)
  const float* hg = a.h + (a.h_shared ? size_t(0) : size_t(g) * M * H);
  const float* mg = a.msg + size_t(g) * M * H;
  const uint32_t mb_g = smem_u32(&mbar[0]), mb_s = smem_u32(&mbar[1]);
  if (t == 0) {
    mb_init(mb_g);
    mb_init(mb_s);
    fence_mbarrier_init();
    mb_expect(mb_g, 16u * CL * M);
    mb_expect(mb_s, 16u * CL * MQ);
  }
  cluster_arrive_relaxed();  // waited for before the first remote store

  // forget/gain slices (padded rows) -> shared memory, asynchronous, waited for before the forget/gain phase
  const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
  {
    const uint8_t* fsrc = reinterpret_cast<const uint8_t*>(a.w_forget) + (size_t(g) * H + rank * C::CPC) * C::ROW;
    const uint8_t* gsrc = reinterpret_cast<const uint8_t*>(a.w_gain) + (size_t(g) * H + rank * C::CPC) * C::ROW;
    constexpr int RCH = C::ROW / 16;
    for (int k = t; k < C::CPC * RCH; k += C::NT) {
      const int dst = (k / RCH) * C::RS + (k % RCH) * 16;
      l2::cp_async16<WEIGHT_L2>(fg + dst, fsrc + size_t(k) * 16, wpol);
      l2::cp_async16<WEIGHT_L2>(fg + C::SLICE + dst, gsrc + size_t(k) * 16, wpol);
    }
    copy::commit();
  }

  // down projection weights -> registers
  uint4 wv[DCH];
  {
    const ActT* wr = a.w_down + (size_t(g) * RANK + rank * C::RPC + rl) * 2 * H + half * H;
#pragma unroll
    for (int i = 0; i < DCH; ++i) wv[i] = l2::ld_stream<WEIGHT_L2>(wr + (i * 32 + lane) * 8, wpol);
  }

  // all weights are in flight; h and msg come from earlier kernels
  pdl_wait_fenced(a.zero);
  pdl_trigger();

  // row norms and down projection, XG tokens at a time (see above)
#pragma unroll
  for (int m0 = 0; m0 < M; m0 += XG) {
    if (m0 > 0) __syncthreads();  // the previous group's dots are done with the staging buffers
    // inputs: XPT of h and of msg per thread and token, coalesced; thread partials of the sums of squares
    float xh[XG][XPT], xm[XG][XPT], ss[2 * XG];
#pragma unroll
    for (int j = 0; j < XG; ++j) {
      const int m = m0 + j;
      float sh = 0.f, sm = 0.f;
      if (m < M) {
#pragma unroll
        for (int k = 0; k < XPT; ++k) {
          xh[j][k] = hg[size_t(m) * H + k * C::NT + t];
          xm[j][k] = mg[size_t(m) * H + k * C::NT + t];
          sh = fmaf(xh[j][k], xh[j][k], sh);
          sm = fmaf(xm[j][k], xm[j][k], sm);
        }
      }
      ss[2 * j] = sh;
      ss[2 * j + 1] = sm;
    }
    block_sum_bcast<2 * XG, C::NW>(ss, red2);
#pragma unroll
    for (int j = 0; j < XG; ++j) {
      if (m0 + j < M) {
        const float rh = rsqrtf(ss[2 * j] / H + EPS), rm = rsqrtf(ss[2 * j + 1] / H + EPS);
        ActT* xb = xs[j];
#pragma unroll
        for (int k = 0; k < XPT; ++k) {
          xb[k * C::NT + t] = act::from_float(xh[j][k] * rh);
          xb[H + k * C::NT + t] = act::from_float(xm[j][k] * rm);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < XG; ++j) {
      const int m = m0 + j;
      if (m < M) {
        const ActT* xb = xs[j];
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < DCH; ++i) {
          float wf[8], xf[8];
          unpack_bf16x8(wv[i], wf);
          unpack_bf16x8(*reinterpret_cast<const uint4*>(&xb[half * H + (i * 32 + lane) * 8]), xf);
#pragma unroll
          for (int e = 0; e < 8; ++e) acc = fmaf(wf[e], xf[e], acc);
        }
        acc = group_sum<32>(acc);
        if (lane == 0) part[m][half][rl] = acc;
      }
    }
  }
  __syncthreads();

  cluster_wait();  // all CTAs resident, barriers initialised: remote stores may start
  if (t < M * CL) {  // thread (token m, destination d): the token's 4 rows as one 16-byte store
    const int m = t % M, d = t / M;
    const float4 p0 = *reinterpret_cast<const float4*>(&part[m][0][0]);
    const float4 p1 = *reinterpret_cast<const float4*>(&part[m][1][0]);
    const float4 v = make_float4(round_bf16(p0.x + p1.x), round_bf16(p0.y + p1.y), round_bf16(p0.z + p1.z),
                                 round_bf16(p0.w + p1.w));
    st_async4(remote(smem_u32(&gall[m][rank * C::RPC]), d), v, remote(mb_g, d));
  }
  // this thread's channel inputs fly during the exchange
  const int c = rank * C::CPC + t;
  const bool own = t < C::CPC;
  float hv[M], mv[M], nw = 0.f;
#pragma unroll
  for (int m = 0; m < M; ++m) hv[m] = mv[m] = 0.f;
  if (own) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      hv[m] = hg[size_t(m) * H + c];
      mv[m] = mg[size_t(m) * H + c];
    }
    nw = a.norm_w[size_t(g) * H + c];
  }
  copy::wait_all();
  __syncthreads();  // forget/gain slices from all threads' copies are visible
  mb_wait(mb_g);

  // forget / gain: one thread per channel; its two weight rows are read as 16-byte chunks from the padded
  // slices (8 consecutive threads hit 8 distinct bank groups), g is a broadcast read
  float sq[M];
#pragma unroll
  for (int m = 0; m < M; ++m) sq[m] = 0.f;
  if (own) {
    constexpr int EPC = 16 / C::FGB;  // weights per chunk
    const uint8_t* fr = fg + t * C::RS;
    const uint8_t* gr = fg + C::SLICE + t * C::RS;
    float df[M], dg[M];
#pragma unroll
    for (int m = 0; m < M; ++m) df[m] = dg[m] = 0.f;
#pragma unroll 4
    for (int k = 0; k < RANK / EPC; ++k) {
      const uint4 uf = *reinterpret_cast<const uint4*>(fr + k * 16);
      const uint4 ug = *reinterpret_cast<const uint4*>(gr + k * 16);
      float wf[EPC], wg[EPC];
      if constexpr (FG32) {
        wf[0] = __uint_as_float(uf.x); wf[1] = __uint_as_float(uf.y); wf[2] = __uint_as_float(uf.z); wf[3] = __uint_as_float(uf.w);
        wg[0] = __uint_as_float(ug.x); wg[1] = __uint_as_float(ug.y); wg[2] = __uint_as_float(ug.z); wg[3] = __uint_as_float(ug.w);
      } else {
        unpack_bf16x8(uf, wf);
        unpack_bf16x8(ug, wg);
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int e = 0; e < EPC; e += 4) {
          const float4 gv = *reinterpret_cast<const float4*>(&gall[m][k * EPC + e]);
          df[m] = fmaf(wf[e], gv.x, fmaf(wf[e + 1], gv.y, fmaf(wf[e + 2], gv.z, fmaf(wf[e + 3], gv.w, df[m]))));
          dg[m] = fmaf(wg[e], gv.x, fmaf(wg[e + 1], gv.y, fmaf(wg[e + 2], gv.z, fmaf(wg[e + 3], gv.w, dg[m]))));
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      hv[m] = (1.f - tanhf(df[m])) * hv[m] + tanhf(dg[m]) * mv[m];  // gated
      sq[m] = hv[m] * hv[m];
      if (a.out_f32) a.out_f32[(size_t(g) * M + m) * H + c] = hv[m];
    }
  }

  // per-token sums of squares of this CTA's channels, sent to every CTA
  block_sum_bcast<M, C::NW>(sq, red);
  if (t < CL) {  // to CTA t: the M sums as 16-byte stores
    float r[4 * MQ] = {};
#pragma unroll
    for (int m = 0; m < M; ++m) r[m] = sq[m];
#pragma unroll
    for (int q = 0; q < MQ; ++q)
      st_async4(remote(smem_u32(&ssall[rank][4 * q]), t), make_float4(r[4 * q], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]),
                remote(mb_s, t));
  }
  mb_wait(mb_s);

  if (own) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float ss = 0.f;
#pragma unroll
      for (int d = 0; d < CL; ++d) ss += ssall[d][m];
      a.out_bf16[(size_t(g) * M + m) * H + c] = act::from_float(hv[m] * rsqrtf(ss / H + EPS) * nw);
    }
  }
}

constexpr std::size_t align_up(std::size_t n, std::size_t a) { return (n + a - 1) & ~(a - 1); }

// Sized for the widest M message_gates accepts (16 rows): gall/gated are indexed (g * M + m), ssall is
// [G][CL up to 8][M] and is sized for M = 16 rows too.
constexpr std::size_t kGatesGallBytes = std::size_t(3) * 16 * RANK * sizeof(float);
constexpr std::size_t kGatesGatedBytes = std::size_t(3) * 16 * H * sizeof(float);
constexpr std::size_t kGatesSsallBytes = std::size_t(3) * 16 * 8 * sizeof(float);
constexpr std::size_t kGatesDoneBytes = std::size_t(3) * sizeof(int);

constexpr std::size_t kGatesGallOff = 0;
constexpr std::size_t kGatesGatedOff = align_up(kGatesGallOff + kGatesGallBytes, 128);
constexpr std::size_t kGatesSsallOff = align_up(kGatesGatedOff + kGatesGatedBytes, 128);
constexpr std::size_t kGatesDoneOff = align_up(kGatesSsallOff + kGatesSsallBytes, 128);
constexpr std::size_t kGatesWorkspaceBytes = align_up(kGatesDoneOff + kGatesDoneBytes, 128);

struct GatesSm8xScratch {
  float* gall;   // [3][16][RANK]
  float* gated;  // [3][16][H]
  float* ssall;  // [3][16][8]
  int* done;     // [3]
};

GatesSm8xScratch gates_sm8x_scratch(void* workspace) {
  auto* base = static_cast<std::uint8_t*>(workspace);
  GatesSm8xScratch s{};
  s.gall = reinterpret_cast<float*>(base + kGatesGallOff);
  s.gated = reinterpret_cast<float*>(base + kGatesGatedOff);
  s.ssall = reinterpret_cast<float*>(base + kGatesSsallOff);
  s.done = reinterpret_cast<int*>(base + kGatesDoneOff);
  return s;
}

template <int CL, bool FG32, int M>
__global__ void __launch_bounds__(GateCfg<CL, FG32>::NT) gates_sm8x_down_kernel(GateArgs a, float* __restrict__ gall_out) {
  using C = GateCfg<CL, FG32>;
  constexpr int DCH = H / (8 * 32);
  constexpr int XPT = H / C::NT;
  // fg is not staged in this kernel, so 4 tokens of ActT xs (36 KiB) always fit in 48 KiB SMEM even when FG32=true.
  constexpr int DOWN_XMAX = 4;
  constexpr int XG = M < DOWN_XMAX ? M : DOWN_XMAX;
  __shared__ __align__(16) ActT xs[M == 1 ? 1 : XG][2 * H];
  __shared__ __align__(16) float part[M][2][C::RPC];
  __shared__ float red2[C::NW * 32];

  const int rank = blockIdx.x % CL;
  const int g = blockIdx.x / CL;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int rl = warp >> 1, half = warp & 1;
  const float* hg = a.h + (a.h_shared ? size_t(0) : size_t(g) * M * H);
  const float* mg = a.msg + size_t(g) * M * H;

  const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
  uint4 wv[DCH];
  {
    const ActT* wr = a.w_down + (size_t(g) * RANK + rank * C::RPC + rl) * 2 * H + half * H;
#pragma unroll
    for (int i = 0; i < DCH; ++i) wv[i] = l2::ld_stream<WEIGHT_L2>(wr + (i * 32 + lane) * 8, wpol);
  }

  // One m-block per CTA (blockIdx.y): the grid is G*CL, independent of M, so at M=16 every CTA walked 4
  // staging rounds with only 16 CTAs on 80 SMs - latency-bound (6.9 us at M=4 vs 38 us at M=16). Splitting M
  // across CTAs keeps the same total work but restores parallelism. At M <= XMAX this is one block and identical.
  const int m0 = int(blockIdx.y) * XG;
  {
    float xh[XG][XPT], xm[XG][XPT], ss[2 * XG];
#pragma unroll
    for (int j = 0; j < XG; ++j) {
      const int m = m0 + j;
      float sh = 0.f, sm = 0.f;
      if (m < M) {
#pragma unroll
        for (int k = 0; k < XPT; ++k) {
          xh[j][k] = hg[size_t(m) * H + k * C::NT + t];
          xm[j][k] = mg[size_t(m) * H + k * C::NT + t];
          sh = fmaf(xh[j][k], xh[j][k], sh);
          sm = fmaf(xm[j][k], xm[j][k], sm);
        }
      }
      ss[2 * j] = sh;
      ss[2 * j + 1] = sm;
    }
    block_sum_bcast<2 * XG, C::NW>(ss, red2);
#pragma unroll
    for (int j = 0; j < XG; ++j) {
      if (m0 + j < M) {
        const float rh = rsqrtf(ss[2 * j] / H + EPS), rm = rsqrtf(ss[2 * j + 1] / H + EPS);
        ActT* xb = xs[j];
#pragma unroll
        for (int k = 0; k < XPT; ++k) {
          xb[k * C::NT + t] = act::from_float(xh[j][k] * rh);
          xb[H + k * C::NT + t] = act::from_float(xm[j][k] * rm);
        }
      }
    }
    __syncthreads();
    // Unpack each wv[i] ONCE across all XG staged tokens (identical FP32 FMA order per token).
    float acc[XG];
#pragma unroll
    for (int j = 0; j < XG; ++j) acc[j] = 0.f;
#pragma unroll
    for (int i = 0; i < DCH; ++i) {
      float wf[8];
      unpack_bf16x8(wv[i], wf);
#pragma unroll
      for (int j = 0; j < XG; ++j) {
        if (m0 + j < M) {
          float xf[8];
          unpack_bf16x8(*reinterpret_cast<const uint4*>(&xs[j][half * H + (i * 32 + lane) * 8]), xf);
          float a_acc = acc[j];
#pragma unroll
          for (int e = 0; e < 8; ++e) a_acc = fmaf(wf[e], xf[e], a_acc);
          acc[j] = a_acc;
        }
      }
    }
#pragma unroll
    for (int j = 0; j < XG; ++j) {
      const int m = m0 + j;
      if (m < M) {
        const float s = group_sum<32>(acc[j]);
        if (lane == 0) part[m][half][rl] = s;
      }
    }
  }
  __syncthreads();
  if (t < XG && m0 + t < M) {
    const int mm = m0 + t;
    const float4 p0 = *reinterpret_cast<const float4*>(&part[mm][0][0]);
    const float4 p1 = *reinterpret_cast<const float4*>(&part[mm][1][0]);
    float* dst = gall_out + (size_t(g) * M + mm) * RANK + rank * C::RPC;
    dst[0] = round_bf16(p0.x + p1.x);
    dst[1] = round_bf16(p0.y + p1.y);
    dst[2] = round_bf16(p0.z + p1.z);
    dst[3] = round_bf16(p0.w + p1.w);
  }
}

template <int CL, bool FG32, int M, bool STAGE_FG = true, bool FUSE_NORM = (M == 1)>
__global__ void __launch_bounds__(GateCfg<CL, FG32>::NT) gates_sm8x_fg_norm_kernel(
    GateArgs a, const float* __restrict__ gall_in, float* __restrict__ gated_buf, float* __restrict__ ssall_buf,
    int* __restrict__ done_counter) {
  using C = GateCfg<CL, FG32>;
  extern __shared__ __align__(16) uint8_t fg[];
  __shared__ __align__(16) float gall[M][RANK];
  __shared__ float red[C::NW * 32];
  __shared__ int s_last;

  const int rank = blockIdx.x % CL;
  const int g = blockIdx.x / CL;
  const int t = threadIdx.x;
  const float* hg = a.h + (a.h_shared ? size_t(0) : size_t(g) * M * H);
  const float* mg = a.msg + size_t(g) * M * H;

  const uint8_t* fsrc = reinterpret_cast<const uint8_t*>(a.w_forget) + (size_t(g) * H + rank * C::CPC) * C::ROW;
  const uint8_t* gsrc = reinterpret_cast<const uint8_t*>(a.w_gain) + (size_t(g) * H + rank * C::CPC) * C::ROW;
  if constexpr (STAGE_FG) {
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    constexpr int RCH = C::ROW / 16;
    for (int k = t; k < C::CPC * RCH; k += C::NT) {
      const int dst = (k / RCH) * C::RS + (k % RCH) * 16;
      l2::cp_async16<WEIGHT_L2>(fg + dst, fsrc + size_t(k) * 16, wpol);
      l2::cp_async16<WEIGHT_L2>(fg + C::SLICE + dst, gsrc + size_t(k) * 16, wpol);
    }
    copy::commit();
  }
  for (int i = t; i < M * RANK; i += C::NT) gall[i / RANK][i % RANK] = gall_in[size_t(g) * M * RANK + i];
  const int c = rank * C::CPC + t;
  const bool own = t < C::CPC;
  float hv[M], mv[M];
#pragma unroll
  for (int m = 0; m < M; ++m) hv[m] = mv[m] = 0.f;
  if (own) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      hv[m] = hg[size_t(m) * H + c];
      mv[m] = mg[size_t(m) * H + c];
    }
  }
  if constexpr (STAGE_FG) copy::wait_all();
  __syncthreads();

  float sq[M];
#pragma unroll
  for (int m = 0; m < M; ++m) sq[m] = 0.f;
  if (own) {
    constexpr int EPC = 16 / C::FGB;
    const uint8_t* fr = STAGE_FG ? (fg + t * C::RS) : (fsrc + size_t(t) * C::ROW);
    const uint8_t* gr = STAGE_FG ? (fg + C::SLICE + t * C::RS) : (gsrc + size_t(t) * C::ROW);
    float df[M], dg[M];
#pragma unroll
    for (int m = 0; m < M; ++m) df[m] = dg[m] = 0.f;
#pragma unroll 4
    for (int k = 0; k < RANK / EPC; ++k) {
      const uint4 uf = STAGE_FG ? *reinterpret_cast<const uint4*>(fr + k * 16)
                                : __ldg(reinterpret_cast<const uint4*>(fr + k * 16));
      const uint4 ug = STAGE_FG ? *reinterpret_cast<const uint4*>(gr + k * 16)
                                : __ldg(reinterpret_cast<const uint4*>(gr + k * 16));
      float wf[EPC], wg[EPC];
      if constexpr (FG32) {
        wf[0] = __uint_as_float(uf.x); wf[1] = __uint_as_float(uf.y); wf[2] = __uint_as_float(uf.z); wf[3] = __uint_as_float(uf.w);
        wg[0] = __uint_as_float(ug.x); wg[1] = __uint_as_float(ug.y); wg[2] = __uint_as_float(ug.z); wg[3] = __uint_as_float(ug.w);
      } else {
        unpack_bf16x8(uf, wf);
        unpack_bf16x8(ug, wg);
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int e = 0; e < EPC; e += 4) {
          const float4 gv = *reinterpret_cast<const float4*>(&gall[m][k * EPC + e]);
          df[m] = fmaf(wf[e], gv.x, fmaf(wf[e + 1], gv.y, fmaf(wf[e + 2], gv.z, fmaf(wf[e + 3], gv.w, df[m]))));
          dg[m] = fmaf(wg[e], gv.x, fmaf(wg[e + 1], gv.y, fmaf(wg[e + 2], gv.z, fmaf(wg[e + 3], gv.w, dg[m]))));
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      hv[m] = (1.f - tanhf(df[m])) * hv[m] + tanhf(dg[m]) * mv[m];
      sq[m] = hv[m] * hv[m];
      const size_t idx_out = (size_t(g) * M + m) * H + c;
      __stcg(&gated_buf[idx_out], hv[m]);
      if (a.out_f32) a.out_f32[idx_out] = hv[m];
    }
  }
  block_sum_bcast<M, C::NW>(sq, red);
  if (t < M) __stcg(&ssall_buf[(size_t(g) * CL + rank) * M + t], sq[t]);
  if constexpr (!FUSE_NORM) return;
  __threadfence();
  __syncthreads();
  if (t == 0) s_last = (atomicAdd(done_counter + g, 1) == CL - 1) ? 1 : 0;
  __syncthreads();
  if (!s_last) return;
  if (t == 0) done_counter[g] = 0;

  // Last block of gate g normalizes all H channels in exact d=0..CL-1 order (-48 launches/step at M = 1).
  float rinv[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float ss = 0.f;
#pragma unroll
    for (int d = 0; d < CL; ++d) ss += __ldcg(&ssall_buf[(size_t(g) * CL + d) * M + m]);
    rinv[m] = rsqrtf(ss / H + EPS);
  }
  for (int ch = t; ch < H; ch += C::NT) {
    const float nw = __ldg(a.norm_w + size_t(g) * H + ch);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const size_t idx_out = (size_t(g) * M + m) * H + ch;
      a.out_bf16[idx_out] = act::from_float(__ldcg(&gated_buf[idx_out]) * rinv[m] * nw);
    }
  }
}

template <int CL, int M>
__global__ void __launch_bounds__(256) gates_sm8x_norm_kernel(const float* __restrict__ gated_in,
                                                              const float* __restrict__ ssall_in,
                                                              const float* __restrict__ norm_w,
                                                              ActT* __restrict__ out_bf16) {
  constexpr int CPC = H / CL;
  const int rank = blockIdx.x % CL;
  const int g = blockIdx.x / CL;
  const int t = threadIdx.x;
  if (t >= CPC) return;
  const int c = rank * CPC + t;
  const float nw = __ldg(norm_w + size_t(g) * H + c);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float ss = 0.f;
#pragma unroll
    for (int d = 0; d < CL; ++d) ss += ssall_in[(size_t(g) * CL + d) * M + m];
    const size_t idx_out = (size_t(g) * M + m) * H + c;
    out_bf16[idx_out] = act::from_float(gated_in[idx_out] * rsqrtf(ss / H + EPS) * nw);
  }
}

template <int CL, bool FG32>
void launch_gates_sm8x(int G, int M, const GateArgs& a, void* workspace, cudaStream_t stream) {
  using C = GateCfg<CL, FG32>;
  const GatesSm8xScratch sc = gates_sm8x_scratch(workspace);
  // Skip pointless 42-78 KiB SMEM weight staging at M = 1 (weights read once); for M > 1 stage if SMEM fits.
  const bool stage_fg = (M > 1) && (!FG32 || current_max_smem_optin() >= C::SMEM + 4096);
  auto go = [&](auto mc) {
    constexpr int MM = decltype(mc)::value;
    constexpr bool kFuse = (MM == 1);
    if constexpr (MM > 1) {
      static std::atomic<uint32_t> down_attr{0};
      int dev = 0;
      if (cudaGetDevice(&dev) == cudaSuccess) {
        const uint32_t bit = 1u << (dev & 31);
        if (!(down_attr.load(std::memory_order_acquire) & bit)) {
          (void)cudaFuncSetAttribute(gates_sm8x_down_kernel<CL, FG32, MM>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
          down_attr.fetch_or(bit, std::memory_order_release);
        }
      }
    }
    const int mb = (MM + C::XMAX - 1) / C::XMAX;
    gates_sm8x_down_kernel<CL, FG32, MM><<<dim3(G * CL, mb), C::NT, 0, stream>>>(a, sc.gall);
    CUDA_CHECK(cudaGetLastError());
    if (stage_fg) {
      static std::atomic<uint32_t> fg_attr{0};
      int dev = 0;
      if (cudaGetDevice(&dev) == cudaSuccess) {
        const uint32_t bit = 1u << (dev & 31);
        if (!(fg_attr.load(std::memory_order_acquire) & bit)) {
          if constexpr (C::SMEM > 49152) {
            CUDA_CHECK(cudaFuncSetAttribute(gates_sm8x_fg_norm_kernel<CL, FG32, MM, true, kFuse>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
          }
          (void)cudaFuncSetAttribute(gates_sm8x_fg_norm_kernel<CL, FG32, MM, true, kFuse>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
          fg_attr.fetch_or(bit, std::memory_order_release);
        }
      }
      gates_sm8x_fg_norm_kernel<CL, FG32, MM, true, kFuse>
          <<<G * CL, C::NT, C::SMEM, stream>>>(a, sc.gall, sc.gated, sc.ssall, sc.done);
    } else {
      gates_sm8x_fg_norm_kernel<CL, FG32, MM, false, kFuse>
          <<<G * CL, C::NT, 0, stream>>>(a, sc.gall, sc.gated, sc.ssall, sc.done);
    }
    CUDA_CHECK(cudaGetLastError());
    if constexpr (!kFuse) {
      gates_sm8x_norm_kernel<CL, MM><<<G * CL, 256, 0, stream>>>(sc.gated, sc.ssall, a.norm_w, a.out_bf16);
      CUDA_CHECK(cudaGetLastError());
    }
  };
  switch (M) {
    case 1: go(std::integral_constant<int, 1>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    case 4: go(std::integral_constant<int, 4>{}); break;
    case 5: go(std::integral_constant<int, 5>{}); break;
    case 6: go(std::integral_constant<int, 6>{}); break;
    case 7: go(std::integral_constant<int, 7>{}); break;
    case 8: go(std::integral_constant<int, 8>{}); break;
    case 9: go(std::integral_constant<int, 9>{}); break;
    case 10: go(std::integral_constant<int, 10>{}); break;
    case 11: go(std::integral_constant<int, 11>{}); break;
    case 12: go(std::integral_constant<int, 12>{}); break;
    case 13: go(std::integral_constant<int, 13>{}); break;
    case 14: go(std::integral_constant<int, 14>{}); break;
    case 15: go(std::integral_constant<int, 15>{}); break;
    case 16: go(std::integral_constant<int, 16>{}); break;
    default: require(false, "message_gates: M must be in 1..16");
  }
}

bool force_no_cluster_gates(int cl) {
  static const bool env_off = [] {
    const char* a = std::getenv("INGINE_FORCE_NO_CLUSTER_GATES");
    return a && a[0] == '1';
  }();
  const int cap = current_test_max_cluster_size();
  return env_off || (cap > 0 && cap < cl);
}

template <int CL, bool FG32, int MM>
bool gates_cluster_supported() {
  if (current_sm_major() < 9 || force_no_cluster_gates(CL)) return false;
  static std::atomic<uint32_t> probed_mask{0};
  static std::atomic<uint32_t> ok_mask{0};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const uint32_t bit = 1u << (dev & 31);
  if (!(probed_mask.load(std::memory_order_acquire) & bit)) {
    using C = GateCfg<CL, FG32>;
    auto k = gates_kernel<CL, FG32, MM>;
    bool ok = true;
    if constexpr (CL > 8) {
      if (cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
        (void)cudaGetLastError();
        ok = false;
      }
    }
    if (ok && C::SMEM > 0) {
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) {
        (void)cudaGetLastError();
        ok = false;
      }
    }
    if (ok) {
      cudaLaunchAttribute attr{};
      attr.id = cudaLaunchAttributeClusterDimension;
      attr.val.clusterDim.x = CL;
      attr.val.clusterDim.y = 1;
      attr.val.clusterDim.z = 1;
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(CL);
      cfg.blockDim = dim3(C::NT);
      cfg.dynamicSmemBytes = C::SMEM;
      cfg.attrs = &attr;
      cfg.numAttrs = 1;
      int n = 0;
      if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess || n <= 0) {
        (void)cudaGetLastError();
        ok = false;
      }
    }
    if (ok) ok_mask.fetch_or(bit, std::memory_order_release);
    probed_mask.fetch_or(bit, std::memory_order_release);
  }
  return (ok_mask.load(std::memory_order_acquire) & bit) != 0u;
}

template <int CL, bool FG32>
void launch_gates(int G, int M, const GateArgs& a, bool pdl, void* workspace, cudaStream_t stream) {
  if (current_sm_major() < 9 || force_no_cluster_gates(CL)) {
    launch_gates_sm8x<CL, FG32>(G, M, a, workspace, stream);
    return;
  }
  using C = GateCfg<CL, FG32>;
  auto go = [&](auto mc) {
    constexpr int MM = decltype(mc)::value;
    if (!gates_cluster_supported<CL, FG32, MM>()) {
      launch_gates_sm8x<CL, FG32>(G, MM, a, workspace, stream);
      return;
    }
    launch_ex(gates_kernel<CL, FG32, MM>, dim3(G * CL), C::NT, C::SMEM, CL, pdl, stream, a);
  };
  switch (M) {
    case 1: go(std::integral_constant<int, 1>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    case 4: go(std::integral_constant<int, 4>{}); break;
    case 5: go(std::integral_constant<int, 5>{}); break;
    case 6: go(std::integral_constant<int, 6>{}); break;
    case 7: go(std::integral_constant<int, 7>{}); break;
    case 8: go(std::integral_constant<int, 8>{}); break;
    case 9: go(std::integral_constant<int, 9>{}); break;
    case 10: go(std::integral_constant<int, 10>{}); break;
    case 11: go(std::integral_constant<int, 11>{}); break;
    case 12: go(std::integral_constant<int, 12>{}); break;
    case 13: go(std::integral_constant<int, 13>{}); break;
    case 14: go(std::integral_constant<int, 14>{}); break;
    case 15: go(std::integral_constant<int, 15>{}); break;
    case 16: go(std::integral_constant<int, 16>{}); break;
    default: require(false, "message_gates: M must be in 1..16");
  }
}

}  // namespace

std::size_t message_gates_workspace_bytes() { return kGatesWorkspaceBytes; }

void message_gates(const float* h, bool h_shared, const float* msg, int G, int M, const ActT* w_down,
                   const void* w_forget, const void* w_gain, bool fg_fp32, const float* norm_w,
                   ActT* out_bf16, float* out_f32, bool pdl, cudaStream_t stream, void* workspace,
                   std::size_t workspace_bytes) {
  require(G >= 1 && G <= 3 && M >= 1 && M <= 16, "message_gates: G in 1..3, M in 1..16");
  require(h && msg && w_down && w_forget && w_gain && norm_w && out_bf16, "message_gates: null argument");
  require(workspace != nullptr, "message_gates: null workspace");
  require(workspace_bytes >= kGatesWorkspaceBytes,
          "message_gates: workspace too small (need message_gates_workspace_bytes())");
  require((reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0, "message_gates: workspace must be 16-byte aligned");
  GateArgs a;
  a.h = h;
  a.h_shared = h_shared;
  a.msg = msg;
  a.w_down = w_down;
  a.w_forget = w_forget;
  a.w_gain = w_gain;
  a.norm_w = norm_w;
  a.out_bf16 = out_bf16;
  a.out_f32 = out_f32;
  a.zero = 0;
  // 16-CTA clusters (non-portable, verified schedulable on the RTX 5090): the FP32 forget/gain slices of
  // an 8-CTA split would not fit in shared memory.
  if (fg_fp32) launch_gates<16, true>(G, M, a, pdl, workspace, stream);
  else launch_gates<16, false>(G, M, a, pdl, workspace, stream);
}

}  // namespace ingine::kernels::dense
