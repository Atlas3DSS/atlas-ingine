// router: FP32 logits, sigmoid, biased top-8, normalised x8 weights, for M = 1..8 tokens.
//
// Design. The router matrix is small (128 x 2304: 1.2 MB FP32 / 0.6 MB BF16) but top-8 needs all 128
// logits of a token, so the op is one cluster of CL = 16 CTAs (8 if the device cannot co-schedule 16):
// * every CTA copies the M BF16 activation rows into shared memory (cp.async, issued first), then CTA r
//   loads its rows [r * 128/CL, +128/CL) whole into registers (one warp per row, 16-byte streaming loads:
//   FP32 18 per lane, BF16 9), so the weight stream never waits on activation latency. Spreading the
//   1.2 MB over 16 SMs keeps per-SM traffic at ~74 KB.
// * the M logits of a row are reduce-scattered over the warp (lane m holds token m), gathered per token
//   and sent to CTA m, which owns token m's selection, as 16-byte st.async stores (4 rows each) completing
//   on CTA m's mbarrier (dsmem.cuh; a relaxed cluster arrive at kernel start + wait before the remote
//   stores guarantees every CTA is resident and its barrier initialised). CTAs that own no token exit
//   after sending.
// * selection in CTA m: thread e computes v_e = sigmoid(logit_e) + bias_e and its rank among the 128
//   values (#greater + #equal with a lower index: ties go to the lower expert) as the number of greater
//   unique keys (order-preserving bits of v_e, then 127 - e), counted with broadcast shared reads by all
//   threads of the CTA (each a part of the 128 keys), so the 8 winners land in rank order (descending
//   score) without a serial argmax chain; lanes 0..7 then write idx and wts = s / (sum s + 1e-20) * 8.
// * pdl=True: weights and bias are loaded before griddepcontrol.wait (pdl_wait_fenced: ptxas would sink
//   them below a plain wait), the activations after it.
// Ported from engine/csrc/dense/router.cu (torch launchers -> raw pointers; mbarrier exchange).
#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
#include <cooperative_groups.h>
#endif

#include "kernels/common/l2.cuh"
#include "kernels/dense/cluster.cuh"
#include "kernels/dense/dense.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/dsmem.cuh"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
namespace cg = cooperative_groups;
#endif

namespace ingine::kernels::dense {
namespace {

constexpr int EXPERTS = 128, TOPK = 8;
// L2 class of the weight loads (l2.cuh): none (see gates.cu: evict-last residency made the step slower)
constexpr l2::Evict WEIGHT_L2 = l2::Evict::none;

template <int CL, bool WF32, int M>
__global__ void __launch_bounds__(32 * EXPERTS / CL) router_kernel(const ActT* __restrict__ x,
                                                                   const void* __restrict__ w,
                                                                   const float* __restrict__ bias,
                                                                   int* __restrict__ idx, float* __restrict__ wts,
                                                                   uint32_t zero) {
  constexpr int RPC = EXPERTS / CL, NT = 32 * RPC;
  constexpr int EPC = WF32 ? 4 : 8;  // weights per 16-byte chunk
  constexpr int CH = H / (EPC * 32);
  __shared__ __align__(16) ActT xs[M][H];
  __shared__ __align__(16) float logits[EXPERTS];  // token `rank`'s logits (CTAs rank < M)
  __shared__ __align__(8) uint64_t mbar;           // completes when the 128 logits arrived
  __shared__ __align__(16) float part[M][RPC];     // this CTA's logits
  __shared__ unsigned long long keys[EXPERTS];    // selection keys of sigmoid + bias
  __shared__ int cnt[NT];                          // partial ranks
  __shared__ float sel_s[TOPK];
  __shared__ int sel_e[TOPK];

#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && __CUDA_ARCH__ >= 900
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
#else
  const int rank = blockIdx.x;
#endif
  const uint32_t logits_u = smem_u32(logits), mb = smem_u32(&mbar);
  if (threadIdx.x == 0) {
    mb_init(mb);
    fence_mbarrier_init();
    if (rank < M) mb_expect(mb, 4u * EXPERTS);
  }
  cluster_arrive_relaxed();
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int row = rank * RPC + warp;

  // weights and bias (constants) before the PDL wait, activations after it
  const uint8_t* wr = reinterpret_cast<const uint8_t*>(w) + size_t(row) * H * (WF32 ? 4 : 2);
  uint4 wv[CH];
  const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
#pragma unroll
  for (int i = 0; i < CH; ++i) wv[i] = l2::ld_stream<WEIGHT_L2>(wr + (size_t(i) * 32 + lane) * 16, wpol);
  const float b = t < EXPERTS ? __ldg(bias + t) : 0.f;  // for the selection phase

  pdl_wait_fenced(zero);  // keeps the weight loads above ahead of the wait
  pdl_trigger();
  for (int k = t; k < M * H / 8; k += NT) cp_async16(&xs[0][0] + k * 8, x + size_t(k) * 8);
  copy::commit();
  copy::wait_all();
  __syncthreads();

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll
  for (int i = 0; i < CH; ++i) {
    const int col = (i * 32 + lane) * EPC;
    float wf[EPC], xf[EPC];
    if constexpr (WF32) {
      wf[0] = __uint_as_float(wv[i].x); wf[1] = __uint_as_float(wv[i].y);
      wf[2] = __uint_as_float(wv[i].z); wf[3] = __uint_as_float(wv[i].w);
    } else {
      unpack_bf16x8(wv[i], wf);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      if constexpr (WF32) {
        const uint2 u = *reinterpret_cast<const uint2*>(&xs[m][col]);
        xf[0] = bf_lo(u.x); xf[1] = bf_hi(u.x); xf[2] = bf_lo(u.y); xf[3] = bf_hi(u.y);
      } else {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(&xs[m][col]), xf);
      }
      float a = acc[m];
#pragma unroll
      for (int j = 0; j < EPC; ++j) a = fmaf(wf[j], xf[j], a);
      acc[m] = a;
    }
  }
  const float logit = reduce_scatter<32, M>(acc);  // lane m: token m

  // gather the CTA's RPC logits of each token, then one 16-byte store per (token, 4 rows)
  if (lane < M) part[lane][warp] = logit;
  __syncthreads();
  cluster_wait();  // every CTA has started and initialised its barrier
  if (t < M * (RPC / 4)) {
    const int tok = t % M, grp = t / M;
    st_async4(remote(logits_u + 4u * (rank * RPC + grp * 4), tok),
              *reinterpret_cast<const float4*>(&part[tok][grp * 4]), remote(mb, tok));
  }
  if (rank >= M) return;
  mb_wait(mb);

  // selection: unique 39-bit keys (order-preserving bits of v, then 127 - e: ties go to the lower expert),
  // rank = number of greater keys, counted by all NT threads (NT / 128 parts of the key range)
  const int m = rank;
  float s = 0.f;
  if (t < EXPERTS) {
    s = 1.f / (1.f + expf(-logits[t]));
    const uint32_t u = __float_as_uint(s + b + 0.f);  // + 0: -0 -> +0, which compares equal
    const uint32_t o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    keys[t] = (static_cast<unsigned long long>(o) << 7) | static_cast<unsigned>(EXPERTS - 1 - t);
  }
  __syncthreads();
  {
    constexpr int PARTS = NT / EXPERTS, W = EXPERTS / PARTS;
    const int e = t % EXPERTS, part = t / EXPERTS;
    const unsigned long long mine = keys[e];
    int c[4] = {0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < W; j += 4)
#pragma unroll
      for (int k = 0; k < 4; ++k) c[k] += keys[part * W + j + k] > mine;
    cnt[t] = c[0] + c[1] + c[2] + c[3];
  }
  __syncthreads();
  if (t < EXPERTS) {
    int r = 0;
#pragma unroll
    for (int p = 0; p < NT / EXPERTS; ++p) r += cnt[p * EXPERTS + t];
    if (r < TOPK) {
      sel_e[r] = t;
      sel_s[r] = s;
    }
  }
  __syncthreads();
  if (t < TOPK) {
    const float my_s = sel_s[t];
    float sum = my_s;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffu, sum, o);
    ingine::gpu::st_mut(idx + m * TOPK + t, sel_e[t]);
    ingine::gpu::st_mut(wts + m * TOPK + t, my_s / (sum + 1e-20f) * 8.f);
  }
}

template <int CL, bool WF32, int M>
__global__ void __launch_bounds__(32 * EXPERTS / CL) router_sm8x_dot_kernel(const ActT* __restrict__ x,
                                                                            const void* __restrict__ w,
                                                                            float* __restrict__ logits_out) {
  constexpr int RPC = EXPERTS / CL, NT = 32 * RPC;
  constexpr int EPC = WF32 ? 4 : 8;
  constexpr int CH = H / (EPC * 32);
  __shared__ __align__(16) ActT xs[M][H];
  const int rank = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int row = rank * RPC + warp;

  const uint8_t* wr = reinterpret_cast<const uint8_t*>(w) + size_t(row) * H * (WF32 ? 4 : 2);
  uint4 wv[CH];
  const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
#pragma unroll
  for (int i = 0; i < CH; ++i) wv[i] = l2::ld_stream<WEIGHT_L2>(wr + (size_t(i) * 32 + lane) * 16, wpol);
  for (int k = t; k < M * H / 8; k += NT) cp_async16(&xs[0][0] + k * 8, x + size_t(k) * 8);
  copy::commit();
  copy::wait_all();
  __syncthreads();

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll
  for (int i = 0; i < CH; ++i) {
    const int col = (i * 32 + lane) * EPC;
    float wf[EPC], xf[EPC];
    if constexpr (WF32) {
      wf[0] = __uint_as_float(wv[i].x); wf[1] = __uint_as_float(wv[i].y);
      wf[2] = __uint_as_float(wv[i].z); wf[3] = __uint_as_float(wv[i].w);
    } else {
      unpack_bf16x8(wv[i], wf);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      if constexpr (WF32) {
        const uint2 u = *reinterpret_cast<const uint2*>(&xs[m][col]);
        xf[0] = bf_lo(u.x); xf[1] = bf_hi(u.x); xf[2] = bf_lo(u.y); xf[3] = bf_hi(u.y);
      } else {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(&xs[m][col]), xf);
      }
      float a = acc[m];
#pragma unroll
      for (int j = 0; j < EPC; ++j) a = fmaf(wf[j], xf[j], a);
      acc[m] = a;
    }
  }
  const float logit = reduce_scatter<32, M>(acc);
  if (lane < M) __stcg(&logits_out[lane * EXPERTS + row], logit);
}

template <int NT>
__global__ void __launch_bounds__(NT) router_sm8x_select_kernel(const float* __restrict__ logits_in,
                                                                const float* __restrict__ bias,
                                                                int* __restrict__ idx, float* __restrict__ wts) {
  __shared__ unsigned long long keys[EXPERTS];
  __shared__ int cnt[NT];
  __shared__ float sel_s[TOPK];
  __shared__ int sel_e[TOPK];
  const int m = blockIdx.x, t = threadIdx.x;
  float s = 0.f;
  if (t < EXPERTS) {
    const float b = __ldg(bias + t);
    s = 1.f / (1.f + expf(-__ldcg(&logits_in[m * EXPERTS + t])));
    const uint32_t u = __float_as_uint(s + b + 0.f);
    const uint32_t o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    keys[t] = (static_cast<unsigned long long>(o) << 7) | static_cast<unsigned>(EXPERTS - 1 - t);
  }
  __syncthreads();
  {
    constexpr int PARTS = NT / EXPERTS, W = EXPERTS / PARTS;
    const int e = t % EXPERTS, part = t / EXPERTS;
    const unsigned long long mine = keys[e];
    int c[4] = {0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < W; j += 4)
#pragma unroll
      for (int k = 0; k < 4; ++k) c[k] += keys[part * W + j + k] > mine;
    cnt[t] = c[0] + c[1] + c[2] + c[3];
  }
  __syncthreads();
  if (t < EXPERTS) {
    int r = 0;
#pragma unroll
    for (int p = 0; p < NT / EXPERTS; ++p) r += cnt[p * EXPERTS + t];
    if (r < TOPK) {
      sel_e[r] = t;
      sel_s[r] = s;
    }
  }
  __syncthreads();
  if (t < TOPK) {
    const float my_s = sel_s[t];
    float sum = my_s;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffu, sum, o);
    ingine::gpu::st_mut(idx + m * TOPK + t, sel_e[t]);
    ingine::gpu::st_mut(wts + m * TOPK + t, my_s / (sum + 1e-20f) * 8.f);
  }
}

constexpr std::size_t align_up(std::size_t n, std::size_t a) { return (n + a - 1) & ~(a - 1); }

constexpr std::size_t kRouterScratchBytes = std::size_t(8) * EXPERTS * sizeof(float);
constexpr std::size_t kRouterDoneBytes = sizeof(int);
constexpr std::size_t kRouterScratchOff = 0;
constexpr std::size_t kRouterDoneOff = align_up(kRouterScratchOff + kRouterScratchBytes, 128);
constexpr std::size_t kRouterWorkspaceBytes = align_up(kRouterDoneOff + kRouterDoneBytes, 128);

struct RouterSm8xScratch {
  float* scratch;  // [8][EXPERTS]
  int* done;       // [1]
};

RouterSm8xScratch router_sm8x_scratch(void* workspace) {
  auto* base = static_cast<std::uint8_t*>(workspace);
  RouterSm8xScratch s{};
  s.scratch = reinterpret_cast<float*>(base + kRouterScratchOff);
  s.done = reinterpret_cast<int*>(base + kRouterDoneOff);
  return s;
}

// Single-launch fused dot + select for non-cluster GPUs (sm_70 / sm_8x): eliminates the second launch (-48
// launches/step) via an L2-coherent atomic completion counter while preserving bit-identical FP32/top-8 order.
template <int CL, bool WF32, int M>
__global__ void __launch_bounds__(32 * EXPERTS / CL) router_sm8x_fused_kernel(
    const ActT* __restrict__ x, const void* __restrict__ w, const float* __restrict__ bias,
    int* __restrict__ idx, float* __restrict__ wts, float* __restrict__ logits_buf, int* __restrict__ done_counter) {
  constexpr int RPC = EXPERTS / CL, NT = 32 * RPC;
  constexpr int EPC = WF32 ? 4 : 8;
  constexpr int CH = H / (EPC * 32);
  __shared__ __align__(16) ActT xs[M][H];
  __shared__ unsigned long long keys[EXPERTS];
  __shared__ int cnt[NT];
  __shared__ float sel_s[TOPK];
  __shared__ int sel_e[TOPK];
  __shared__ int s_last;

  const int rank = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int row = rank * RPC + warp;

  const uint8_t* wr = reinterpret_cast<const uint8_t*>(w) + size_t(row) * H * (WF32 ? 4 : 2);
  uint4 wv[CH];
  const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
#pragma unroll
  for (int i = 0; i < CH; ++i) wv[i] = l2::ld_stream<WEIGHT_L2>(wr + (size_t(i) * 32 + lane) * 16, wpol);
  for (int k = t; k < M * H / 8; k += NT) cp_async16(&xs[0][0] + k * 8, x + size_t(k) * 8);
  copy::commit();
  copy::wait_all();
  __syncthreads();

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll
  for (int i = 0; i < CH; ++i) {
    const int col = (i * 32 + lane) * EPC;
    float wf[EPC], xf[EPC];
    if constexpr (WF32) {
      wf[0] = __uint_as_float(wv[i].x); wf[1] = __uint_as_float(wv[i].y);
      wf[2] = __uint_as_float(wv[i].z); wf[3] = __uint_as_float(wv[i].w);
    } else {
      unpack_bf16x8(wv[i], wf);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      if constexpr (WF32) {
        const uint2 u = *reinterpret_cast<const uint2*>(&xs[m][col]);
        xf[0] = bf_lo(u.x); xf[1] = bf_hi(u.x); xf[2] = bf_lo(u.y); xf[3] = bf_hi(u.y);
      } else {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(&xs[m][col]), xf);
      }
      float a = acc[m];
#pragma unroll
      for (int j = 0; j < EPC; ++j) a = fmaf(wf[j], xf[j], a);
      acc[m] = a;
    }
  }
  const float logit = reduce_scatter<32, M>(acc);
  if (lane < M) __stcg(&logits_buf[lane * EXPERTS + row], logit);
  __threadfence();
  __syncthreads();
  if (t == 0) s_last = (atomicAdd(done_counter, 1) == CL - 1) ? 1 : 0;
  __syncthreads();
  if (!s_last) return;
#if defined(__HIP_DEVICE_COMPILE__)
  __threadfence();
#endif
  if (t == 0) __stcg(done_counter, 0);

  const float b = t < EXPERTS ? __ldg(bias + t) : 0.f;
  for (int m = 0; m < M; ++m) {
    float s = 0.f;
    if (t < EXPERTS) {
      s = 1.f / (1.f + expf(-__ldcg(&logits_buf[m * EXPERTS + t])));
      const uint32_t u = __float_as_uint(s + b + 0.f);
      const uint32_t o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
      keys[t] = (static_cast<unsigned long long>(o) << 7) | static_cast<unsigned>(EXPERTS - 1 - t);
    }
    __syncthreads();
    {
      constexpr int PARTS = NT / EXPERTS, W = EXPERTS / PARTS;
      const int e = t % EXPERTS, part = t / EXPERTS;
      const unsigned long long mine = keys[e];
      int c[4] = {0, 0, 0, 0};
#pragma unroll
      for (int j = 0; j < W; j += 4)
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] += keys[part * W + j + k] > mine;
      cnt[t] = c[0] + c[1] + c[2] + c[3];
    }
    __syncthreads();
    if (t < EXPERTS) {
      int r = 0;
#pragma unroll
      for (int p = 0; p < NT / EXPERTS; ++p) r += cnt[p * EXPERTS + t];
      if (r < TOPK) {
        sel_e[r] = t;
        sel_s[r] = s;
      }
    }
    __syncthreads();
    if (t < TOPK) {
      const float my_s = sel_s[t];
      float sum = my_s;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffu, sum, o);
      idx[m * TOPK + t] = sel_e[t];
      wts[m * TOPK + t] = my_s / (sum + 1e-20f) * 8.f;
    }
    if constexpr (M > 1) __syncthreads();
  }
}

template <bool WF32>
void launch_router_sm8x(int M, const ActT* x, const void* w, const float* bias, int* idx, float* wts,
                        void* workspace, cudaStream_t stream) {
  const RouterSm8xScratch sc = router_sm8x_scratch(workspace);
  auto go = [&](auto mc) {
    constexpr int MM = decltype(mc)::value;
    if constexpr (MM == 1) {
      router_sm8x_fused_kernel<16, WF32, 1><<<16, 32 * EXPERTS / 16, 0, stream>>>(x, w, bias, idx, wts, sc.scratch,
                                                                                  sc.done);
      CUDA_CHECK(cudaGetLastError());
    } else {
#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
      static std::atomic<uint32_t> dot_attr{0};
      int dev = 0;
      if (cudaGetDevice(&dev) == cudaSuccess) {
        const uint32_t bit = 1u << (dev & 31);
        if (!(dot_attr.load(std::memory_order_acquire) & bit)) {
          (void)cudaFuncSetAttribute(router_sm8x_dot_kernel<16, WF32, MM>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
          dot_attr.fetch_or(bit, std::memory_order_release);
        }
      }
#endif
      router_sm8x_dot_kernel<16, WF32, MM><<<16, 32 * EXPERTS / 16, 0, stream>>>(x, w, sc.scratch);
      CUDA_CHECK(cudaGetLastError());
      router_sm8x_select_kernel<256><<<MM, 256, 0, stream>>>(sc.scratch, bias, idx, wts);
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
    default: require(false, "router: M must be in 1..8");
  }
}

bool force_no_cluster_router() {
  static const bool v = [] {
    const char* a = std::getenv("INGINE_FORCE_NO_CLUSTER_ROUTER");
    return a && a[0] == '1';
  }();
  return v;
}

template <class K16, class K8>
int probe_router_cluster_size(K16 k16, K8 k8, std::atomic<int> (&cl_by_dev)[32]) {
#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
  const int cap = current_test_max_cluster_size();
  if (current_sm_major() < 9 || force_no_cluster_router() || (cap > 0 && cap < 8)) return 1;
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const int slot = dev & 31;
  int cached = cl_by_dev[slot].load(std::memory_order_acquire);
  if (cached != 0) return cached;

  auto probe = [](auto k, int cl) -> bool {
    if (cl > 8) {
      if (cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cl);
    cfg.blockDim = dim3(32 * EXPERTS / cl);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = cl;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return n > 0;
  };

  int chosen = 1;
  if ((cap == 0 || cap >= 16) && probe(k16, 16)) chosen = 16;
  else if (probe(k8, 8)) chosen = 8;
  cl_by_dev[slot].store(chosen, std::memory_order_release);
  return chosen;
#else
  (void)k16;
  (void)k8;
  (void)cl_by_dev;
  return 1;
#endif
}

// Per-device, per-specialization cluster capability probe: 16-CTA clusters need non-portable opt-in and a GPC
// with 16 free SMs; fall back to portable 8-CTA clusters, or non-cluster sm8x path (1) if clusters are
// unavailable or disabled.
template <bool WF32, int MM>
int router_cluster_size_for() {
  static std::atomic<int> cl_by_dev[32]{};
  return probe_router_cluster_size(router_kernel<16, WF32, MM>, router_kernel<8, WF32, MM>, cl_by_dev);
}

// Shared hooked selection phase for both SM90+ cluster router_hooked_kernel and SM70/8x router_sm8x_select_hooked_kernel.
// Preserves exact bit-identity (0 ULP) for every no-op form: flags==0, ablate-never, force already-selected (gain=1) or
// force bias=0, self-replay recompute, self-replay copy, and slot-permute identity {0..7}.
template <int NT>
__device__ __forceinline__ void router_select_hooked_device(
    const float* logits_tok, float b_lane, int m, int* __restrict__ idx, float* __restrict__ wts,
    const persona::RouterHookVisit* __restrict__ hook, const std::int64_t* __restrict__ pos_dev,
    unsigned long long (&keys)[EXPERTS], int (&cnt)[NT], float (&sel_s)[TOPK], int (&sel_e)[TOPK],
    float (&all_s)[EXPERTS], float (&all_sel)[EXPERTS]) {
  const int t = threadIdx.x;
  const std::uint32_t flags = hook ? hook->flags : 0u;
  const int tok_pos = pos_dev ? int(pos_dev[0]) + m : m;

  if (t < EXPERTS) {
    const float lg = logits_tok[t];
    const float s = 1.f / (1.f + expf(-lg));
    const float v = s + b_lane + 0.f;  // + 0: -0 -> +0, which compares equal
    all_s[t] = s;
    all_sel[t] = v;
    const bool ablated =
        ((flags & persona::kRouterAblate) != 0u) && (((hook->ablate_mask[t >> 6] >> (t & 63)) & 1ull) != 0ull);
    if (ablated) {
      keys[t] = 0ull;
    } else {
      const uint32_t u = __float_as_uint(v);
      const uint32_t o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
      keys[t] = (static_cast<unsigned long long>(o) << 7) | static_cast<unsigned>(EXPERTS - 1 - t);
    }
    if ((flags & persona::kRouterTap) != 0u && hook->tap_logits && tok_pos >= 0 && tok_pos < hook->tap_max_pos) {
      hook->tap_logits[std::size_t(tok_pos) * EXPERTS + t] = lg;
    }
  }
  __syncthreads();

  const bool do_replay = ((flags & persona::kRouterReplayIds) != 0u) && hook->replay_ids &&
                         tok_pos >= hook->replay_pos_start && tok_pos < hook->replay_pos_start + hook->replay_n_pos;
  const bool replay_copy = do_replay && ((flags & persona::kRouterReplayWts) != 0u) && hook->replay_wts != nullptr;

  if (do_replay) {
    if (t < TOPK) {
      const std::size_t r_off = std::size_t(tok_pos - hook->replay_pos_start) * TOPK + t;
      const int e = hook->replay_ids[r_off];
      sel_e[t] = e;
      sel_s[t] = replay_copy ? hook->replay_wts[r_off] : all_s[e];
    }
    __syncthreads();
  } else {
    {
      constexpr int PARTS = NT / EXPERTS, W = EXPERTS / PARTS;
      const int e = t % EXPERTS, part = t / EXPERTS;
      const unsigned long long mine = keys[e];
      int c[4] = {0, 0, 0, 0};
#pragma unroll
      for (int j = 0; j < W; j += 4)
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] += keys[part * W + j + k] > mine;
      cnt[t] = c[0] + c[1] + c[2] + c[3];
    }
    __syncthreads();
    if (t < EXPERTS) {
      int r = 0;
#pragma unroll
      for (int p = 0; p < NT / EXPERTS; ++p) r += cnt[p * EXPERTS + t];
      if (r < TOPK) {
        sel_e[r] = t;
        sel_s[r] = all_s[t];
      }
    }
    __syncthreads();
    if ((flags & persona::kRouterForce) != 0u) {
      if (t == 0) {
        const int fe = hook->force_expert;
        if (fe >= 0 && fe < EXPERTS) {
          int force_slot = -1;
          for (int k = 0; k < TOPK; ++k) {
            if (sel_e[k] == fe) {
              force_slot = k;
              break;
            }
          }
          if (force_slot >= 0) {
            if (hook->force_gain != 1.0f) {
              sel_s[force_slot] *= hook->force_gain;
            }
          } else {
            const int last_e = sel_e[TOPK - 1];
            const float last_sel = all_sel[last_e];
            const float boosted = all_sel[fe] + hook->force_bias;
            if (boosted > last_sel || (boosted == last_sel && fe < last_e)) {
              sel_e[TOPK - 1] = fe;
              sel_s[TOPK - 1] = (hook->force_gain == 1.0f) ? all_s[fe] : (all_s[fe] * hook->force_gain);
            }
          }
        }
      }
      __syncthreads();
    }
  }

  if (t < TOPK) {
    const int my_e = sel_e[t];
    float my_w;
    if (replay_copy) {
      my_w = sel_s[t];
    } else {
      const float my_s = sel_s[t];
      float sum = my_s;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffu, sum, o);
      my_w = my_s / (sum + 1e-20f) * 8.f;
    }
    const int dst_k = ((flags & persona::kRouterSlotPermute) != 0u) ? int(hook->slot_perm[t]) : t;
    ingine::gpu::st_mut(idx + m * TOPK + dst_k, my_e);
    ingine::gpu::st_mut(wts + m * TOPK + dst_k, my_w);
    if ((flags & persona::kRouterTap) != 0u && tok_pos >= 0 && tok_pos < hook->tap_max_pos) {
      if (hook->tap_idx) hook->tap_idx[std::size_t(tok_pos) * TOPK + dst_k] = my_e;
      if (hook->tap_wts) hook->tap_wts[std::size_t(tok_pos) * TOPK + dst_k] = my_w;
    }
  }
}

template <int CL, bool WF32, int M>
__global__ void __launch_bounds__(32 * EXPERTS / CL) router_hooked_kernel(
    const ActT* __restrict__ x, const void* __restrict__ w, const float* __restrict__ bias, int* __restrict__ idx,
    float* __restrict__ wts, const persona::RouterHookVisit* __restrict__ hook, const std::int64_t* __restrict__ pos_dev,
    uint32_t zero) {
  constexpr int RPC = EXPERTS / CL, NT = 32 * RPC;
  constexpr int EPC = WF32 ? 4 : 8;
  constexpr int CH = H / (EPC * 32);
  __shared__ __align__(16) ActT xs[M][H];
  __shared__ __align__(16) float logits[EXPERTS];
  __shared__ __align__(8) uint64_t mbar;
  __shared__ __align__(16) float part[M][RPC];
  __shared__ unsigned long long keys[EXPERTS];
  __shared__ int cnt[NT];
  __shared__ float sel_s[TOPK];
  __shared__ int sel_e[TOPK];
  __shared__ float all_s[EXPERTS];
  __shared__ float all_sel[EXPERTS];

#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && __CUDA_ARCH__ >= 900
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
#else
  const int rank = blockIdx.x;
#endif
  const uint32_t logits_u = smem_u32(logits), mb = smem_u32(&mbar);
  if (threadIdx.x == 0) {
    mb_init(mb);
    fence_mbarrier_init();
    if (rank < M) mb_expect(mb, 4u * EXPERTS);
  }
  cluster_arrive_relaxed();
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int row = rank * RPC + warp;

  const uint8_t* wr = reinterpret_cast<const uint8_t*>(w) + size_t(row) * H * (WF32 ? 4 : 2);
  uint4 wv[CH];
  const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
#pragma unroll
  for (int i = 0; i < CH; ++i) wv[i] = l2::ld_stream<WEIGHT_L2>(wr + (size_t(i) * 32 + lane) * 16, wpol);
  const float b = t < EXPERTS ? __ldg(bias + t) : 0.f;

  pdl_wait_fenced(zero);
  pdl_trigger();
  for (int k = t; k < M * H / 8; k += NT) cp_async16(&xs[0][0] + k * 8, x + size_t(k) * 8);
  copy::commit();
  copy::wait_all();
  __syncthreads();

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll
  for (int i = 0; i < CH; ++i) {
    const int col = (i * 32 + lane) * EPC;
    float wf[EPC], xf[EPC];
    if constexpr (WF32) {
      wf[0] = __uint_as_float(wv[i].x); wf[1] = __uint_as_float(wv[i].y);
      wf[2] = __uint_as_float(wv[i].z); wf[3] = __uint_as_float(wv[i].w);
    } else {
      unpack_bf16x8(wv[i], wf);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      if constexpr (WF32) {
        const uint2 u = *reinterpret_cast<const uint2*>(&xs[m][col]);
        xf[0] = bf_lo(u.x); xf[1] = bf_hi(u.x); xf[2] = bf_lo(u.y); xf[3] = bf_hi(u.y);
      } else {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(&xs[m][col]), xf);
      }
      float a = acc[m];
#pragma unroll
      for (int j = 0; j < EPC; ++j) a = fmaf(wf[j], xf[j], a);
      acc[m] = a;
    }
  }
  const float logit = reduce_scatter<32, M>(acc);

  if (lane < M) part[lane][warp] = logit;
  __syncthreads();
  cluster_wait();
  if (t < M * (RPC / 4)) {
    const int tok = t % M, grp = t / M;
    st_async4(remote(logits_u + 4u * (rank * RPC + grp * 4), tok),
              *reinterpret_cast<const float4*>(&part[tok][grp * 4]), remote(mb, tok));
  }
  if (rank >= M) return;
  mb_wait(mb);

  router_select_hooked_device<NT>(logits, b, rank, idx, wts, hook, pos_dev, keys, cnt, sel_s, sel_e, all_s, all_sel);
}

template <int NT>
__global__ void __launch_bounds__(NT) router_sm8x_select_hooked_kernel(
    const float* __restrict__ logits_in, const float* __restrict__ bias, int* __restrict__ idx, float* __restrict__ wts,
    const persona::RouterHookVisit* __restrict__ hook, const std::int64_t* __restrict__ pos_dev) {
  __shared__ unsigned long long keys[EXPERTS];
  __shared__ int cnt[NT];
  __shared__ float sel_s[TOPK];
  __shared__ int sel_e[TOPK];
  __shared__ float all_s[EXPERTS];
  __shared__ float all_sel[EXPERTS];
  const int m = blockIdx.x, t = threadIdx.x;
  const float b = t < EXPERTS ? __ldg(bias + t) : 0.f;
  router_select_hooked_device<NT>(logits_in + m * EXPERTS, b, m, idx, wts, hook, pos_dev, keys, cnt, sel_s, sel_e,
                                  all_s, all_sel);
}

template <bool WF32>
void launch_router_sm8x_hooked(int M, const ActT* x, const void* w, const float* bias, int* idx, float* wts,
                               const persona::RouterHookVisit* hook, const std::int64_t* pos_dev, void* workspace,
                               cudaStream_t stream) {
  const RouterSm8xScratch sc = router_sm8x_scratch(workspace);
  auto go = [&](auto mc) {
    constexpr int MM = decltype(mc)::value;
    router_sm8x_dot_kernel<16, WF32, MM><<<16, 32 * EXPERTS / 16, 0, stream>>>(x, w, sc.scratch);
    CUDA_CHECK(cudaGetLastError());
    router_sm8x_select_hooked_kernel<256><<<MM, 256, 0, stream>>>(sc.scratch, bias, idx, wts, hook, pos_dev);
    CUDA_CHECK(cudaGetLastError());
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
    default: require(false, "router_hooked: M must be in 1..8");
  }
}

template <bool WF32>
void dispatch_router(int M, const ActT* x, const void* w, const float* bias, int* idx, float* wts, bool pdl,
                     void* workspace, cudaStream_t stream) {
  auto go = [&](auto mc) {
    constexpr int MM = decltype(mc)::value;
    const int cl = router_cluster_size_for<WF32, MM>();
    if (cl == 1) {
      launch_router_sm8x<WF32>(MM, x, w, bias, idx, wts, workspace, stream);
    } else if (cl == 16) {
      launch_ex(router_kernel<16, WF32, MM>, dim3(16), 32 * EXPERTS / 16, 0, 16, pdl, stream, x, w, bias, idx, wts, 0u);
    } else {
      launch_ex(router_kernel<8, WF32, MM>, dim3(8), 32 * EXPERTS / 8, 0, 8, pdl, stream, x, w, bias, idx, wts, 0u);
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
    default: require(false, "router: M must be in 1..8");
  }
}

template <bool WF32, int MM>
int router_hooked_cluster_size_for() {
  static std::atomic<int> cl_by_dev[32]{};
  return probe_router_cluster_size(router_hooked_kernel<16, WF32, MM>, router_hooked_kernel<8, WF32, MM>, cl_by_dev);
}

template <bool WF32>
void dispatch_router_hooked(int M, const ActT* x, const void* w, const float* bias, int* idx, float* wts,
                            const persona::RouterHookVisit* hook, const std::int64_t* pos_dev, bool pdl,
                            void* workspace, cudaStream_t stream) {
  auto go = [&](auto mc) {
    constexpr int MM = decltype(mc)::value;
    const int cl = router_hooked_cluster_size_for<WF32, MM>();
    if (cl == 1) {
      launch_router_sm8x_hooked<WF32>(MM, x, w, bias, idx, wts, hook, pos_dev, workspace, stream);
    } else if (cl == 16) {
      launch_ex(router_hooked_kernel<16, WF32, MM>, dim3(16), 32 * EXPERTS / 16, 0, 16, pdl, stream, x, w, bias, idx,
                wts, hook, pos_dev, 0u);
    } else {
      launch_ex(router_hooked_kernel<8, WF32, MM>, dim3(8), 32 * EXPERTS / 8, 0, 8, pdl, stream, x, w, bias, idx, wts,
                hook, pos_dev, 0u);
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
    default: require(false, "router_hooked: M must be in 1..8");
  }
}

}  // namespace

std::size_t router_workspace_bytes() { return kRouterWorkspaceBytes; }

void router(const ActT* x, int M, const void* w, bool w_fp32, const float* bias, int* idx, float* wts,
            bool pdl, cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
  require(x && w && bias && idx && wts, "router: null argument");
  require(workspace != nullptr, "router: null workspace");
  require(workspace_bytes >= kRouterWorkspaceBytes, "router: workspace too small (need router_workspace_bytes())");
  require((reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0, "router: workspace must be 16-byte aligned");
  if (w_fp32) dispatch_router<true>(M, x, w, bias, idx, wts, pdl, workspace, stream);
  else dispatch_router<false>(M, x, w, bias, idx, wts, pdl, workspace, stream);
}

void router_hooked(const ActT* x, int M, const void* w, bool w_fp32, const float* bias, int* idx, float* wts,
                   const persona::RouterHookVisit* hook, const std::int64_t* pos_dev, bool pdl, cudaStream_t stream,
                   void* workspace, std::size_t workspace_bytes) {
  require(x && w && bias && idx && wts, "router_hooked: null argument");
  require(workspace != nullptr, "router_hooked: null workspace");
  require(workspace_bytes >= kRouterWorkspaceBytes,
          "router_hooked: workspace too small (need router_workspace_bytes())");
  require((reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0,
          "router_hooked: workspace must be 16-byte aligned");
  if (w_fp32) dispatch_router_hooked<true>(M, x, w, bias, idx, wts, hook, pos_dev, pdl, workspace, stream);
  else dispatch_router_hooked<false>(M, x, w, bias, idx, wts, hook, pos_dev, pdl, workspace, stream);
}

}  // namespace ingine::kernels::dense
