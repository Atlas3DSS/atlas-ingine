// GPU-side Paged Experts kernels: zero-sync LRU decide, multi-tensor direct-read UVA gather,
// narrow-grid next-layer router logit prediction, and warp-parallel next-layer pre-copy planner.
//
// Attribution:
//   Design inspired by and attributed to SGLang Paged Experts (Jan Schalkamp, Xiaoyu Zhang &
//   SGLang Team, Dec 2, 2026; https://www.lmsys.org/blog/2026-12-02-paged-experts/ and
//   sgl-project/sglang#51279, Apache License 2.0). Implemented natively for Atlas3DSS/atlas-ingine
//   with Inkling sigmoid+bias routing, 64-bit wrap-free LRU timestamps, and CUDA-graph capture safety.
#include "kernels/moe/paged_experts.h"

#include "core/device.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ingine::kernels::moe {
namespace {

constexpr int kDecideThreads = 256;
constexpr int kGatherThreads = 256;
constexpr int kMaxExperts = 1024;
constexpr int kMaxSlots = 1024;
constexpr int kMaxTopK = 32;

inline void require(bool cond, const char* msg) {
  if (!cond) throw std::invalid_argument(msg);
}

__global__ void paged_experts_decide_kernel(
    const std::int32_t* __restrict__ topk,
    int T,
    int E,
    int K,
    std::int64_t* __restrict__ step,
    std::int32_t* __restrict__ slot_expert,
    std::int32_t* __restrict__ expert_slot,
    std::int64_t* __restrict__ slot_lastuse,
    std::int32_t* __restrict__ src,
    std::int32_t* __restrict__ dst,
    std::int32_t* __restrict__ count,
    std::int32_t* __restrict__ run_ids,
    std::uint64_t* __restrict__ stats) {
  // Layout in dynamic shared memory (8-byte aligned prefix for int64 arrays):
  //   s_lastuse [K]  (int64)
  //   s_now     [1]  (int64)
  //   s_expert_slot [E] (int32)
  //   s_slot_expert [K] (int32)
  //   s_topk        [T] (int32)
  //   s_miss        [T] (int32)
  //   s_nmiss       [1] (int32)
  extern __shared__ std::uint64_t smem_u64[];
  std::int64_t* s_lastuse = reinterpret_cast<std::int64_t*>(smem_u64);
  std::int64_t* s_now = s_lastuse + K;
  std::int32_t* s_i32 = reinterpret_cast<std::int32_t*>(s_now + 1);
  std::int32_t* s_expert_slot = s_i32;
  std::int32_t* s_slot_expert = s_expert_slot + E;
  std::int32_t* s_topk = s_slot_expert + K;
  std::int32_t* s_miss = s_topk + T;
  std::int32_t* s_hits_misses = s_miss + T;  // [2]: [hits, misses]

  const int tid = threadIdx.x;
  const int lane = tid & 31;

  for (int i = tid; i < K; i += blockDim.x) {
    s_slot_expert[i] = slot_expert[i];
    s_lastuse[i] = slot_lastuse[i];
  }
  for (int i = tid; i < E; i += blockDim.x) {
    s_expert_slot[i] = expert_slot[i];
  }
  for (int i = tid; i < T; i += blockDim.x) {
    s_topk[i] = topk[i];
  }
  if (tid == 0) {
    *s_now = ++(*step);
    s_hits_misses[0] = 0;
    s_hits_misses[1] = 0;
  }
  __syncthreads();

  const std::int64_t now = *s_now;

  // Touch every resident expert needed by this step so its slot cannot be evicted.
  int local_hits = 0;
  int local_misses = 0;
  for (int i = tid; i < T; i += blockDim.x) {
    const int e = s_topk[i];
    if (e < 0 || e >= E) continue;
    const int s = s_expert_slot[e];
    if (s >= 0) {
      atomicExch(reinterpret_cast<unsigned long long*>(&s_lastuse[s]), static_cast<unsigned long long>(now));
      ++local_hits;
    } else {
      ++local_misses;
    }
  }
  if (local_hits) atomicAdd(&s_hits_misses[0], local_hits);
  if (local_misses) atomicAdd(&s_hits_misses[1], local_misses);
  __syncthreads();

  // Warp 0: ballot-compact missing entries in exact entry order, then serially pick LRU victims
  // using warp-parallel reduction over s_lastuse.
  if (tid < 32) {
    int nmiss = 0;
    for (int base = 0; base < T; base += 32) {
      const int i = base + lane;
      const int e = (i < T) ? s_topk[i] : -1;
      const bool missing = (e >= 0 && e < E && s_expert_slot[e] < 0);
      const unsigned mask = __ballot_sync(0xffffffffu, missing);
      if (missing) {
        const int pos = nmiss + __popc(mask & ((1u << lane) - 1u));
        s_miss[pos] = e;
      }
      nmiss += __popc(mask);
    }
    // Volta+ ITS: make divergent s_miss[pos] writes visible to all warp-0 lanes before reading s_miss[m] below.
    __syncwarp();

    int n_copy = 0;
    for (int m = 0; m < nmiss; ++m) {
      const int e = s_miss[m];
      if (s_expert_slot[e] >= 0) continue;  // duplicate missing expert already paged in earlier in this step

      std::int64_t oldest = LLONG_MAX;
      int victim = K;
      for (int sl = lane; sl < K; sl += 32) {
        const std::int64_t lu = s_lastuse[sl];
        if (lu < now && (lu < oldest || (lu == oldest && sl < victim))) {
          oldest = lu;
          victim = sl;
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const std::int64_t other_oldest = __shfl_down_sync(0xffffffffu, oldest, offset);
        const int other_victim = __shfl_down_sync(0xffffffffu, victim, offset);
        if (other_oldest < oldest || (other_oldest == oldest && other_victim < victim)) {
          oldest = other_oldest;
          victim = other_victim;
        }
      }
      victim = __shfl_sync(0xffffffffu, victim, 0);
      if (victim >= K) break;  // defensive guard (caller guarantees unique step experts <= K)

      // Volta+ ITS WAR barrier: ensure all warp-0 lanes finish reading s_expert_slot / s_lastuse before lane 0 writes.
      __syncwarp();
      if (lane == 0) {
        const int old = s_slot_expert[victim];
        if (old >= 0) s_expert_slot[old] = -1;
        s_slot_expert[victim] = e;
        s_expert_slot[e] = victim;
        s_lastuse[victim] = now;
        src[n_copy] = e;
        dst[n_copy] = victim;
      }
      ++n_copy;
      __syncwarp();
    }

    if (lane == 0) {
      *count = n_copy;
      if (stats) {
        stats[0] += static_cast<std::uint64_t>(s_hits_misses[0]);
        stats[1] += static_cast<std::uint64_t>(s_hits_misses[1]);
        stats[2] += static_cast<std::uint64_t>(n_copy);
      }
    }
  }
  __syncthreads();

  // Write back updated residency maps and remapped slot indices for the MoE runner.
  for (int i = tid; i < K; i += blockDim.x) {
    slot_expert[i] = s_slot_expert[i];
    slot_lastuse[i] = s_lastuse[i];
  }
  for (int i = tid; i < E; i += blockDim.x) {
    expert_slot[i] = s_expert_slot[i];
  }
  for (int i = tid; i < T; i += blockDim.x) {
    const int e = s_topk[i];
    run_ids[i] = (e >= 0 && e < E) ? s_expert_slot[e] : 0;
  }
}

template <typename T>
__device__ __forceinline__ void copy_row_strided(const T* __restrict__ host_base, T* __restrict__ gpu_base,
                                                 std::int64_t row_elems, const std::int32_t* __restrict__ src,
                                                 const std::int32_t* __restrict__ dst, int n_copy) {
  const std::int64_t total = static_cast<std::int64_t>(n_copy) * row_elems;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int j = static_cast<int>(idx / row_elems);
    const std::int64_t off = idx - static_cast<std::int64_t>(j) * row_elems;
    const std::int64_t s_e = static_cast<std::int64_t>(src[j]);
    const std::int64_t d_s = static_cast<std::int64_t>(dst[j]);
    gpu_base[d_s * row_elems + off] = host_base[s_e * row_elems + off];
  }
}

__global__ void paged_experts_gather_kernel(PagedTensorTable table, const std::int32_t* __restrict__ src,
                                            const std::int32_t* __restrict__ dst,
                                            const std::int32_t* __restrict__ count) {
  const int n_copy = *count;
  if (n_copy <= 0) return;

  for (int p = 0; p < table.count; ++p) {
    const std::int64_t bytes = table.row_bytes[p];
    if (bytes <= 0) continue;
    const std::uint64_t h_addr = table.host_ptrs[p];
    const std::uint64_t g_addr = table.gpu_ptrs[p];
    if ((bytes & 15) == 0 && (h_addr & 15u) == 0 && (g_addr & 15u) == 0) {
      copy_row_strided(reinterpret_cast<const float4*>(h_addr), reinterpret_cast<float4*>(g_addr), bytes >> 4, src,
                       dst, n_copy);
    } else if ((bytes & 3) == 0 && (h_addr & 3u) == 0 && (g_addr & 3u) == 0) {
      copy_row_strided(reinterpret_cast<const std::int32_t*>(h_addr), reinterpret_cast<std::int32_t*>(g_addr),
                       bytes >> 2, src, dst, n_copy);
    } else if ((bytes & 1) == 0 && (h_addr & 1u) == 0 && (g_addr & 1u) == 0) {
      copy_row_strided(reinterpret_cast<const std::int16_t*>(h_addr), reinterpret_cast<std::int16_t*>(g_addr),
                       bytes >> 1, src, dst, n_copy);
    } else {
      copy_row_strided(reinterpret_cast<const std::uint8_t*>(h_addr), reinterpret_cast<std::uint8_t*>(g_addr), bytes,
                       src, dst, n_copy);
    }
  }
}

// Compact narrow-grid BF16/FP16 router GEMV: one warp computes one output logit `dot(x, router_w[e])`.
// Grid `blocks` (e.g. 8) x 256 threads (8 warps/block) covers E=128 in 2 iterations with minimal SM footprint.
__global__ void paged_experts_predict_logits_kernel(const ActT* __restrict__ x, const ActT* __restrict__ router_w,
                                                    int E, int H, float* __restrict__ logits_out) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
  const int total_warps = gridDim.x * warps_per_block;

  for (int e = global_warp; e < E; e += total_warps) {
    const ActT* wr = router_w + static_cast<std::size_t>(e) * H;
    float acc = 0.0f;
    // Vectorized 8-element (16-byte) reads only when both x and router row wr are 16-byte aligned (H % 8 == 0).
    const bool aligned16 =
        (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(wr)) & 15u) == 0u);
    const int vec_n = aligned16 ? (H >> 3) : 0;
    if (vec_n > 0) {
      const uint4* xv = reinterpret_cast<const uint4*>(x);
      const uint4* wv = reinterpret_cast<const uint4*>(wr);
      for (int i = lane; i < vec_n; i += 32) {
        const uint4 xa = xv[i];
        const uint4 wa = __ldg(wv + i);
        const float2 x0 = act::unpack2(xa.x), w0 = act::unpack2(wa.x);
        const float2 x1 = act::unpack2(xa.y), w1 = act::unpack2(wa.y);
        const float2 x2 = act::unpack2(xa.z), w2 = act::unpack2(wa.z);
        const float2 x3 = act::unpack2(xa.w), w3 = act::unpack2(wa.w);
        acc = fmaf(w0.x, x0.x, acc);
        acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x1.x, acc);
        acc = fmaf(w1.y, x1.y, acc);
        acc = fmaf(w2.x, x2.x, acc);
        acc = fmaf(w2.y, x2.y, acc);
        acc = fmaf(w3.x, x3.x, acc);
        acc = fmaf(w3.y, x3.y, acc);
      }
    }
    const int tail_start = vec_n << 3;
    for (int c = tail_start + lane; c < H; c += 32) {
      acc = fmaf(act::to_float(wr[c]), act::to_float(x[c]), acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) logits_out[e] = acc;
  }
}

__global__ void paged_experts_precopy_plan_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int routing_mode,
    int top_k,
    float margin,
    int max_copies,
    int E,
    int K,
    const std::int64_t* __restrict__ step,
    std::int32_t* __restrict__ slot_expert,
    std::int32_t* __restrict__ expert_slot,
    std::int64_t* __restrict__ slot_lastuse,
    std::int32_t* __restrict__ src,
    std::int32_t* __restrict__ dst,
    std::int32_t* __restrict__ count,
    std::int32_t* __restrict__ last,
    std::int64_t* __restrict__ last_stamp,
    std::uint64_t* __restrict__ counts) {
  __shared__ std::int64_t s_lastuse[kMaxSlots];
  __shared__ std::uint8_t s_keep[kMaxSlots];
  __shared__ float warp_val[32];
  __shared__ int warp_idx[32];
  __shared__ float best_val[kMaxTopK + 1];
  __shared__ int best_idx[kMaxTopK + 1];
  __shared__ float pred_margin[kMaxTopK];
  __shared__ int pred_slot[kMaxTopK];
  __shared__ float s_denom;
  __shared__ unsigned int s_tally[2];  // [used, wasted]

  const int i = threadIdx.x;
  const int warp = i >> 5;
  const int lane = i & 31;
  const int warps = blockDim.x >> 5;

  const std::int64_t now = *step;
  const std::int64_t then = *last_stamp;

  for (int sl = i; sl < K; sl += blockDim.x) {
    s_lastuse[sl] = slot_lastuse[sl];
    s_keep[sl] = 0;
  }
  if (i == 0) {
    s_tally[0] = 0;
    s_tally[1] = 0;
  }
  __syncthreads();

  // Tally previous pre-copy plan outcomes (parallel across K).
  for (int t = i; t < K; t += blockDim.x) {
    const int e = last[t];
    if (e < 0) continue;
    const int sl = (e < E) ? expert_slot[e] : -1;
    atomicAdd(&s_tally[(sl >= 0 && s_lastuse[sl] > then) ? 0 : 1], 1u);
    last[t] = -1;
  }

  float score = -INFINITY;
  if (i < E) {
    const float lg = logits[i];
    if (routing_mode == 0) {
      const float sig = 1.0f / (1.0f + expf(-lg));
      const float b = bias ? bias[i] : 0.0f;
      score = sig + b;
    } else {
      score = lg;
    }
  }

  float v = score;
  int idx = (i < E) ? i : INT_MAX;

  for (int r = 0; r <= top_k; ++r) {
    float bv = v;
    int bi = idx;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      warp_val[warp] = bv;
      warp_idx[warp] = bi;
    }
    __syncthreads();
    if (i == 0) {
      float gb = warp_val[0];
      int gi = warp_idx[0];
      for (int w = 1; w < warps; ++w) {
        if (warp_val[w] > gb || (warp_val[w] == gb && warp_idx[w] < gi)) {
          gb = warp_val[w];
          gi = warp_idx[w];
        }
      }
      best_val[r] = gb;
      best_idx[r] = gi;
    }
    __syncthreads();
    if (idx == best_idx[r]) {
      v = -INFINITY;
      idx = INT_MAX;
    }
  }

  if (routing_mode == 1) {
    // Softmax denominator over all E experts.
    float ex = (i < E) ? expf(score - best_val[0]) : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ex += __shfl_xor_sync(0xffffffffu, ex, o);
    if (lane == 0) warp_val[warp] = ex;
    __syncthreads();
    if (i == 0) {
      float sum = 0.0f;
      for (int w = 0; w < warps; ++w) sum += warp_val[w];
      s_denom = sum;
    }
    __syncthreads();
  }

  if (i < top_k) {
    if (routing_mode == 1) {
      pred_margin[i] = (expf(best_val[i] - best_val[0]) - expf(best_val[top_k] - best_val[0])) / s_denom;
    } else {
      pred_margin[i] = best_val[i] - best_val[top_k];
    }
    const int e = best_idx[i];
    const int sl = (e >= 0 && e < E) ? expert_slot[e] : -1;
    pred_slot[i] = sl;
    if (sl >= 0) s_keep[sl] = 1;  // never evict a predicted expert
  }
  __syncthreads();

  if (warp != 0) return;

  int n = 0;
  int skipped = 0;
  for (int j = 0; j < top_k && n < max_copies; ++j) {
    const int e = best_idx[j];
    if (e < 0 || e >= E) continue;
    const bool margin_ok = (margin <= 0.0f) ? (pred_margin[j] >= 0.0f) : (pred_margin[j] > margin);
    if (!margin_ok || pred_slot[j] >= 0) {
      ++skipped;
      continue;
    }
    std::int64_t oldest = LLONG_MAX;
    int victim = K;
    for (int sl = lane; sl < K; sl += 32) {
      const std::int64_t lu = s_lastuse[sl];
      if (!s_keep[sl] && (lu < oldest || (lu == oldest && sl < victim))) {
        oldest = lu;
        victim = sl;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const std::int64_t other_oldest = __shfl_down_sync(0xffffffffu, oldest, offset);
      const int other_victim = __shfl_down_sync(0xffffffffu, victim, offset);
      if (other_oldest < oldest || (other_oldest == oldest && other_victim < victim)) {
        oldest = other_oldest;
        victim = other_victim;
      }
    }
    victim = __shfl_sync(0xffffffffu, victim, 0);
    if (victim >= K) break;  // all slots hold predicted experts

    // Volta+ ITS WAR barrier: ensure all warp-0 lanes finish reading s_lastuse / s_keep before lane 0 writes.
    __syncwarp();
    if (lane == 0) {
      const int old = slot_expert[victim];
      if (old >= 0) expert_slot[old] = -1;
      slot_expert[victim] = e;
      expert_slot[e] = victim;
      slot_lastuse[victim] = now;
      s_lastuse[victim] = now;
      last[n] = e;
      s_keep[victim] = 1;
      src[n] = e;
      dst[n] = victim;
    }
    ++n;
    __syncwarp();
  }

  if (lane == 0) {
    *count = n;
    *last_stamp = now;
    if (counts) {
      counts[0] += static_cast<std::uint64_t>(n);
      counts[1] += static_cast<std::uint64_t>(s_tally[0]);
      counts[2] += static_cast<std::uint64_t>(s_tally[1]);
      counts[3] += static_cast<std::uint64_t>(skipped);
    }
  }
}

__global__ void paged_experts_sleep_cycles_kernel(std::uint64_t cycles) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const unsigned long long start = clock64();
    while (static_cast<std::uint64_t>(clock64() - start) < cycles) {
      // deliberate busy spin for concurrency/sync verification tests
    }
  }
}

}  // namespace

void paged_experts_decide(const std::int32_t* topk, int T, int E, int K, std::int64_t* step,
                          std::int32_t* slot_expert, std::int32_t* expert_slot, std::int64_t* slot_lastuse,
                          std::int32_t* src, std::int32_t* dst, std::int32_t* count, std::int32_t* run_ids,
                          std::uint64_t* stats, cudaStream_t stream) {
  require(topk && step && slot_expert && expert_slot && slot_lastuse && src && dst && count && run_ids,
          "paged_experts_decide: null device pointer");
  require(T >= 1 && E >= 1 && E <= kMaxExperts && K >= 1 && K <= E && K <= kMaxSlots,
          "paged_experts_decide: invalid T/E/K bounds");
  const std::size_t smem_bytes =
      static_cast<std::size_t>(K + 1) * sizeof(std::int64_t) +
      static_cast<std::size_t>(E + K + 2 * T + 2) * sizeof(std::int32_t);
  paged_experts_decide_kernel<<<1, kDecideThreads, smem_bytes, stream>>>(
      topk, T, E, K, step, slot_expert, expert_slot, slot_lastuse, src, dst, count, run_ids, stats);
  CUDA_CHECK(cudaGetLastError());
}

void paged_experts_gather(const PagedTensorTable& table, const std::int32_t* src, const std::int32_t* dst,
                          const std::int32_t* count, int blocks, cudaStream_t stream) {
  require(table.count >= 1 && table.count <= kMaxPagedTensors, "paged_experts_gather: invalid tensor count");
  require(src && dst && count, "paged_experts_gather: null plan pointer");
  require(blocks >= 1, "paged_experts_gather: blocks must be >= 1");
  paged_experts_gather_kernel<<<blocks, kGatherThreads, 0, stream>>>(table, src, dst, count);
  CUDA_CHECK(cudaGetLastError());
}

void paged_experts_predict_logits(const ActT* x, const ActT* router_w, int E, int H, float* logits_out,
                                  int blocks, cudaStream_t stream) {
  require(x && router_w && logits_out, "paged_experts_predict_logits: null pointer");
  require(E >= 1 && E <= kMaxExperts && H >= 1 && blocks >= 1, "paged_experts_predict_logits: invalid dims");
  paged_experts_predict_logits_kernel<<<blocks, 256, 0, stream>>>(x, router_w, E, H, logits_out);
  CUDA_CHECK(cudaGetLastError());
}

void paged_experts_precopy_plan(const float* logits, const float* bias, int routing_mode, int top_k, float margin,
                                int max_copies, int E, int K, const std::int64_t* step, std::int32_t* slot_expert,
                                std::int32_t* expert_slot, std::int64_t* slot_lastuse, std::int32_t* src,
                                std::int32_t* dst, std::int32_t* count, std::int32_t* last, std::int64_t* last_stamp,
                                std::uint64_t* counts, cudaStream_t stream) {
  require(logits && step && slot_expert && expert_slot && slot_lastuse && src && dst && count && last && last_stamp,
          "paged_experts_precopy_plan: null pointer");
  require(routing_mode == 0 || routing_mode == 1, "paged_experts_precopy_plan: invalid routing_mode");
  require(E >= 2 && E <= kMaxExperts && K >= 1 && K <= E && K <= kMaxSlots,
          "paged_experts_precopy_plan: invalid E/K bounds");
  require(top_k >= 1 && top_k <= kMaxTopK && top_k < E, "paged_experts_precopy_plan: invalid top_k");
  require(max_copies >= 0 && max_copies <= K, "paged_experts_precopy_plan: invalid max_copies");
  const int threads = ((E + 31) / 32) * 32;
  paged_experts_precopy_plan_kernel<<<1, threads, 0, stream>>>(
      logits, bias, routing_mode, top_k, margin, max_copies, E, K, step, slot_expert, expert_slot, slot_lastuse, src,
      dst, count, last, last_stamp, counts);
  CUDA_CHECK(cudaGetLastError());
}

void paged_experts_sleep_cycles(std::uint64_t cycles, cudaStream_t stream) {
  if (cycles == 0) return;
  paged_experts_sleep_cycles_kernel<<<1, 1, 0, stream>>>(cycles);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::kernels::moe
