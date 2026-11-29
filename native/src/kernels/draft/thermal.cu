// Causal thermal page heat decay and deterministic top-K page selection for Lossless Thermal-Sparse
// Speculative Drafting (#1034). Every kernel is stream-ordered, zero-allocation, zero-host-sync, and
// CUDA-graph capturable (reads anchor position P from device memory).
//
// Page size matches ATT_TILE == DF2_ATT_TILE == 16 tokens so every selected page loads as one coalesced
// 16-key tile with zero scatter/gather fragmentation inside attention kernels.
#include "kernels/draft/batch_draft.h"
#include "kernels/draft/draft.h"
#include "kernels/draft/draft_device.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ingine::kernels::draft {
namespace {

constexpr int kSelThreads = 256;
static_assert(THERMAL_MAX_BUDGET_PAGES <= kSelThreads, "bitonic sort requires THERMAL_MAX_BUDGET_PAGES <= kSelThreads");

__device__ __forceinline__ std::uint32_t thermal_fkey(float x) {
  if (!(x == x)) return 0u;           // NaN -> lowest
  if (x == 0.f) return 0x80000000u;   // canonicalize -0.0f and +0.0f identically
  const std::uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void thermal_decay_kernel(float* __restrict__ heat, int max_pages, const std::int64_t* __restrict__ pos_dev,
                                     float decay) {
  const std::int64_t pos = pos_dev ? *pos_dev : std::int64_t(max_pages) * THERMAL_PAGE;
  const int lim = min(max_pages, int((pos + THERMAL_PAGE - 1) / THERMAL_PAGE) + 1);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  for (int p = idx; p < lim; p += gridDim.x * blockDim.x) {
    heat[p] *= decay;
  }
}

__global__ void batch_thermal_decay_kernel(float* __restrict__ heat, int max_pages,
                                           const std::int32_t* __restrict__ slot_ids,
                                           const std::int64_t* __restrict__ slot_pos, int B, float decay) {
  const int b = blockIdx.y;
  if (b >= B) return;
  const int slot = slot_ids[b];
  if (slot < 0) return;
  const std::int64_t pos = slot_pos[slot];
  const int lim = min(max_pages, int((pos + THERMAL_PAGE - 1) / THERMAL_PAGE) + 1);
  float* row = heat + std::size_t(slot) * max_pages;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  for (int p = idx; p < lim; p += gridDim.x * blockDim.x) {
    row[p] *= decay;
  }
}

// Single-CTA deterministic page selector: fills active_out[0..budget_pages-1] with sorted physical page ids
// (and -1 padding when fewer than budget_pages exist).
__device__ void select_pages_block(const float* __restrict__ heat, int max_pages, int P, int ctx, int budget_pages,
                                   int sink_pages, int recent_pages, int window_limit, bool include_block_pages,
                                   std::int32_t* __restrict__ active_out) {
  __shared__ std::uint32_t s_hist[256];
  __shared__ std::uint32_t s_prefix;
  __shared__ int s_write;
  __shared__ std::int32_t s_out[THERMAL_MAX_BUDGET_PAGES];

  const int tid = threadIdx.x;
  const int end_tok = include_block_pages ? (P + BLOCK) : P;
  const int end_page = (end_tok + THERMAL_PAGE - 1) / THERMAL_PAGE;
  int min_page = 0;
  if (ctx > 0 && end_tok > ctx) {
    min_page = (end_tok - ctx + THERMAL_PAGE - 1) / THERMAL_PAGE;
  }
  if (window_limit > 0 && P > window_limit) {
    const int win_min = (P - window_limit + THERMAL_PAGE - 1) / THERMAL_PAGE;
    if (win_min > min_page) min_page = win_min;
  }
  if (min_page > end_page) min_page = end_page;

  const int n_avail = end_page - min_page;
  if (n_avail <= budget_pages) {
    for (int i = tid; i < budget_pages; i += kSelThreads) {
      active_out[i] = (i < n_avail) ? (min_page + i) : -1;
    }
    return;
  }

  const int n_sink = (min_page == 0) ? min(sink_pages, max(0, budget_pages - 1)) : 0;
  const int n_recent = min(recent_pages, max(1, budget_pages - n_sink));
  const int n_hot = max(0, budget_pages - n_sink - n_recent);
  const int mid_begin = min_page + n_sink;
  const int mid_end = max(mid_begin, end_page - n_recent);

  for (int i = tid; i < budget_pages; i += kSelThreads) s_out[i] = -1;
  for (int i = tid; i < n_sink; i += kSelThreads) s_out[i] = min_page + i;
  for (int i = tid; i < n_recent; i += kSelThreads) s_out[n_sink + n_hot + i] = mid_end + i;
  __syncthreads();

  if (n_hot > 0 && mid_begin < mid_end) {
    // Fast pre-scan: count strictly positive (> 0) and non-nonnegative (NaN or < 0) pages via warp ballot.
    // On 64K contexts >90% of pages have heat == 0; skipping zero pages eliminates shared-memory atomic contention.
    __shared__ std::uint32_t s_pos_cnt;
    __shared__ std::uint32_t s_neg_cnt;
    if (tid == 0) {
      s_pos_cnt = 0u;
      s_neg_cnt = 0u;
    }
    __syncthreads();
    int local_pos = 0, local_neg = 0;
    for (int p = mid_begin + tid; p < mid_end; p += kSelThreads) {
      const float h = (heat != nullptr && p < max_pages) ? heat[p] : 0.f;
      if (h > 0.f) ++local_pos;
      else if (!(h >= 0.f)) ++local_neg;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      local_pos += __shfl_xor_sync(0xffffffffu, local_pos, o);
      local_neg += __shfl_xor_sync(0xffffffffu, local_neg, o);
    }
    if ((tid & 31) == 0) {
      if (local_pos) atomicAdd(&s_pos_cnt, std::uint32_t(local_pos));
      if (local_neg) atomicAdd(&s_neg_cnt, std::uint32_t(local_neg));
    }
    __syncthreads();

    std::uint32_t thr = 0x80000000u;  // thermal_fkey(0.f)
    const bool skip_zeros = (int(s_pos_cnt) > n_hot);
    const bool fast_zero_thr = (!skip_zeros && s_neg_cnt == 0u);

    if (!fast_zero_thr) {
      // 4-pass MSB 8-bit radix descent over thermal_fkey(heat[p]) to find exact n_hot-th largest threshold.
      std::uint32_t prefix = 0u, mask = 0u;
      int remaining = n_hot;
      for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        for (int p = mid_begin + tid; p < mid_end; p += kSelThreads) {
          const float h = (heat != nullptr && p < max_pages) ? heat[p] : 0.f;
          if (skip_zeros && !(h > 0.f)) continue;
          const std::uint32_t k = thermal_fkey(h);
          if ((k & mask) == prefix) atomicAdd(&s_hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
          int b = 255;
          for (; b > 0; --b) {
            if (int(s_hist[b]) >= remaining) break;
            remaining -= int(s_hist[b]);
          }
          s_prefix = prefix | (std::uint32_t(b) << shift);
        }
        __syncthreads();
        prefix = s_prefix;
        mask |= (0xffu << shift);
      }
      thr = prefix;
    }

    if (tid == 0) s_write = 0;
    __syncthreads();
    // Pass 1: collect all strictly-greater pages (> thr).
    for (int p = mid_begin + tid; p < mid_end; p += kSelThreads) {
      const float h = (heat != nullptr && p < max_pages) ? heat[p] : 0.f;
      if (skip_zeros && !(h > 0.f)) continue;
      if (thermal_fkey(h) > thr) {
        const int pos = atomicAdd(&s_write, 1);
        if (pos < n_hot) s_out[n_sink + pos] = p;
      }
    }
    __syncthreads();
    // Pass 2: deterministic tie-fill (== thr, highest/most-recent page id first) by thread 0.
    if (tid == 0) {
      int w = s_write;
      for (int p = mid_end - 1; p >= mid_begin && w < n_hot; --p) {
        const float h = (heat != nullptr && p < max_pages) ? heat[p] : 0.f;
        if (thermal_fkey(h) == thr) s_out[n_sink + w++] = p;
      }
    }
    __syncthreads();
  }

  // Parallel shared-memory bitonic sort (budget_pages <= 256): O(log^2 B) in ~1 us instead of O(B^2) on thread 0.
  int n_sort = 1;
  while (n_sort < budget_pages) n_sort <<= 1;
  for (int i = tid; i < n_sort; i += kSelThreads) {
    const std::int32_t v = (i < budget_pages) ? s_out[i] : -1;
    s_out[i] = (v < 0) ? 0x7fffffff : v;
  }
  __syncthreads();
  for (int k = 2; k <= n_sort; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < n_sort) {
        const int ixj = tid ^ j;
        if (ixj > tid) {
          const bool asc = ((tid & k) == 0);
          const std::int32_t a = s_out[tid];
          const std::int32_t b = s_out[ixj];
          if ((asc && a > b) || (!asc && a < b)) {
            s_out[tid] = b;
            s_out[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < budget_pages; i += kSelThreads) {
    const std::int32_t v = s_out[i];
    active_out[i] = (v == 0x7fffffff) ? -1 : v;
  }
}

__global__ void __launch_bounds__(kSelThreads) thermal_select_pages_kernel(
    const float* __restrict__ heat, int max_pages, const DraftParams* __restrict__ p, int ctx, int budget_pages,
    int sink_pages, int recent_pages, int window_limit, bool include_block_pages,
    std::int32_t* __restrict__ active_out) {
  pdl_trigger();
  pdl_wait();
  select_pages_block(heat, max_pages, p->P, ctx, budget_pages, sink_pages, recent_pages, window_limit,
                     include_block_pages, active_out);
}

__global__ void __launch_bounds__(kSelThreads) batch_thermal_select_pages_kernel(
    const float* __restrict__ heat, int max_pages, const BatchSlotDraftMeta* __restrict__ meta, int B, int ctx,
    int budget_pages, int sink_pages, int recent_pages, std::int32_t* __restrict__ active_out) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const BatchSlotDraftMeta m = meta[b];
  std::int32_t* dst = active_out + std::size_t(b) * budget_pages;
  if (m.slot < 0) {
    for (int i = threadIdx.x; i < budget_pages; i += kSelThreads) dst[i] = -1;
    return;
  }
  const float* row = heat ? (heat + std::size_t(m.slot) * max_pages) : nullptr;
  const int win_limit = max(0, ctx - BLOCK);
  select_pages_block(row, max_pages, m.P, ctx, budget_pages, sink_pages, recent_pages, win_limit,
                     /*include_block_pages=*/false, dst);
}

}  // namespace

void thermal_decay_f32(float* heat, int max_pages, const std::int64_t* pos_dev, float decay, cudaStream_t stream) {
  if (!heat || max_pages <= 0) return;
  const int blocks = std::min(32, (max_pages + 255) / 256);
  thermal_decay_kernel<<<blocks, 256, 0, stream>>>(heat, max_pages, pos_dev, decay);
  CUDA_CHECK(cudaGetLastError());
}

void batch_thermal_decay_f32(float* heat, int max_pages, const std::int32_t* slot_ids, const std::int64_t* slot_pos,
                             int B, float decay, cudaStream_t stream) {
  if (!heat || max_pages <= 0 || B <= 0) return;
  const int bx = std::min(16, (max_pages + 255) / 256);
  batch_thermal_decay_kernel<<<dim3(bx, B), 256, 0, stream>>>(heat, max_pages, slot_ids, slot_pos, B, decay);
  CUDA_CHECK(cudaGetLastError());
}

void thermal_select_pages(const float* heat, int max_pages, const DraftParams* p, int ctx, int budget_pages,
                          int sink_pages, int recent_pages, int window_limit, bool include_block_pages,
                          std::int32_t* active_pages, cudaStream_t stream) {
  if (budget_pages <= 0 || budget_pages > THERMAL_MAX_BUDGET_PAGES) {
    throw std::invalid_argument("thermal_select_pages: budget_pages out of [1, THERMAL_MAX_BUDGET_PAGES]");
  }
  launch_pdl(thermal_select_pages_kernel, dim3(1), dim3(kSelThreads), stream, heat, max_pages, p, ctx, budget_pages,
             sink_pages, recent_pages, window_limit, include_block_pages, active_pages);
}

void batch_thermal_select_pages(const float* heat, int max_pages, const BatchSlotDraftMeta* meta, int B, int ctx,
                                int budget_pages, int sink_pages, int recent_pages, std::int32_t* active_pages,
                                cudaStream_t stream) {
  if (B <= 0) return;
  if (budget_pages <= 0 || budget_pages > THERMAL_MAX_BUDGET_PAGES) {
    throw std::invalid_argument("batch_thermal_select_pages: budget_pages out of [1, THERMAL_MAX_BUDGET_PAGES]");
  }
  batch_thermal_select_pages_kernel<<<dim3(B), dim3(kSelThreads), 0, stream>>>(
      heat, max_pages, meta, B, ctx, budget_pages, sink_pages, recent_pages, active_pages);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::kernels::draft
