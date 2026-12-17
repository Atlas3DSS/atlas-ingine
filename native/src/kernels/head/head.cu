// Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for ingine.
// Threshold-bounded warp shfl_up top-20 fast sampler adapted from qwengine (github.com/satellitedown/qwengine@40c0f48,
// Apache-2.0; @monsterlag, @saddestmartian, @SSHdotCodes, @patp; upstream sampling_device.cuh and sampling.cu modified
// for qwengine from cinference:src/ops/kernel/sampling_device.cuh and sampling.cuh @ 383e5db, see NOTICE).
// Modified by Atlas3DSS: added exact kth-boundary tie and NaN fallback matching dist_kernel<0> for selections up to
// FP32 softmax summation order and FMA contraction near top_p / Gumbel boundaries.
// Token selection kernels (see head.h). fngine's sampler keeps a top-20 candidate list; engine.Engine
// samples from the full top-k/top-p distribution, so this file keeps fngine's ordering key, argmax tie rule
// and splitmix counter RNG and implements two complementary paths over the row:
//   * 1 <= top_k <= 20 (CUDA, <= 8 rows): two-launch threshold-bounded warp shfl_up top-(k+1) fast path with exact
//     in-CTA fallback on kth-boundary ties and NaN rows;
//   * larger top-k / top-p-only / sampling_probs: exact 4-pass MSB radix select (8-bit digits) over order-preserving
//     keys for top-k and over probability mass in 2^-40 fixed point for top-p (integer sums, independent of summation
//     order);
//   * the draw: Gumbel-max (argmax of z + G, G = -log E, E exponential) over the kept tokens, an exact sample of
//     the renormalised distribution without a prefix scan.
// Up to 8 rows every selection runs multi-block (2 launches for top_k <= 20 on CUDA; 256 blocks per row with one
// launch per digit for radix top-k / top-p); more rows use one CTA of 1024 threads per row (streaming from L2).
#include "kernels/head/head.h"

#include "core/device.h"

#include "core/gpu_compat.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
#include <math_constants.h>
#endif
#include <stdexcept>
#include <string>

namespace ingine::kernels::head {
namespace {

constexpr int kBlock = 1024;
constexpr int kWarps = kBlock / 32;
constexpr double kMassOne = 1099511627776.0;  // 2^40: fixed-point probability scale

// Order-preserving key of a finite float: larger float, larger key.
__device__ __forceinline__ std::uint32_t fkey(float x) {
  const std::uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__host__ __device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// 64 random bits for (seed, counter, row, index): a pure function of its inputs.
__device__ __forceinline__ unsigned long long random64(unsigned long long seed, unsigned long long counter,
                                                       std::uint32_t row, std::uint32_t index) {
  const unsigned long long k = splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ull));
  return splitmix64(k ^ ((static_cast<unsigned long long>(row) << 32) | index));
}

// 24 random bits (uniform()).
__device__ __forceinline__ std::uint32_t random_bits(unsigned long long seed, unsigned long long counter,
                                                     std::uint32_t row, std::uint32_t index) {
  return static_cast<std::uint32_t>(random64(seed, counter, row, index) >> 40);
}

// Gumbel noise G = -log(E), E = -log(1 - v) a standard exponential, v uniform in (0, 1) from 64 random bits in
// floating point: the 24 bits from the leading one of k on (exact in float) and the leading-zero count as
// exponent, so v keeps 24 significant bits down to 2^-64 (v < 1 always; v > 0: k < 2^24 adds 1/2) and E (computed
// as -log1p(-v) for v < 1/2, -log(1 - v) above, both exact operations) resolves the extreme upper tail of G that
// decides draws of rare tokens: a token wins a Gumbel-max draw with its exact probability down to ratios of about
// e^-44 to the most likely one. (A 24-bit uniform resolves only e^-17: at a 200058-token vocabulary that
// under-samples the far tail, and its largest value rounded u to 1 in float, an infinite noise that made 1 draw
// in 84 a uniformly random token.)
__device__ __forceinline__ float gumbel(unsigned long long seed, unsigned long long counter, std::uint32_t row,
                                        std::uint32_t index) {
  const unsigned long long k = random64(seed, counter, row, index);
  const int z = min(__clzll(static_cast<long long>(k)), 40);
  const float m = static_cast<float>(static_cast<std::uint32_t>(k >> (40 - z))) + (z == 40 ? 0.5f : 0.0f);
  const float v = m * __int_as_float((127 - 24 - z) << 23);  // m * 2^-(24 + z)
  const float e = v < 0.5f ? -log1pf(-v) : -logf(1.0f - v);
  return -logf(e);
}

__device__ __forceinline__ bool better(float value, int index, float best_value, int best_index) {
  return value > best_value || (value == best_value && index < best_index);
}

struct Reduce {
  float f[kWarps];
  int i[kWarps];
  float bf;
  int bi;
};

// Block sum in a fixed order (deterministic). Contains two barriers.
__device__ float block_sum(float v, Reduce& r) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
    for (int w = 0; w < kWarps; ++w) s += r.f[w];
    r.bf = s;
  }
  __syncthreads();
  return r.bf;
}

__device__ float block_max(float v, Reduce& r) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = r.f[0];
    for (int w = 1; w < kWarps; ++w) s = fmaxf(s, r.f[w]);
    r.bf = s;
  }
  __syncthreads();
  return r.bf;
}

// (value, index) argmax, ties to the lower index; returns the index (INT_MAX if every value was -inf/NaN).
__device__ int block_argmax(float v, int i, Reduce& r) {
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v, r.i[threadIdx.x >> 5] = i;
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = r.f[0];
    int bi = r.i[0];
    for (int w = 1; w < kWarps; ++w)
      if (better(r.f[w], r.i[w], bv, bi)) bv = r.f[w], bi = r.i[w];
    r.bi = bi;
  }
  __syncthreads();
  return r.bi;
}

__device__ __forceinline__ bool is_banned(int v, BannedTokens b) {
  for (int i = 0; i < b.count; ++i)
    if (b.ids[i] == v) return true;
  return false;
}

__device__ __forceinline__ float load_logit(const float* row, int v, BannedTokens b) {
#if defined(__HIP_DEVICE_COMPILE__)
  return is_banned(v, b) ? -CUDART_INF_F : ingine::gpu::ld_mut(row + v);
#else
  return is_banned(v, b) ? -CUDART_INF_F : row[v];
#endif
}

__global__ void __launch_bounds__(kBlock) argmax_kernel(const float* __restrict__ logits, int V, long long stride,
                                                        BannedTokens banned, std::int32_t* __restrict__ out) {
  __shared__ Reduce red;
  const float* row = logits + blockIdx.x * stride;
  float bv = -CUDART_INF_F;
  int bi = INT_MAX;
  for (int v = threadIdx.x; v < V; v += kBlock) {
    const float x = load_logit(row, v, banned);
    if (better(x, v, bv, bi)) bv = x, bi = v;
  }
  const int best = block_argmax(bv, bi, red);
  if (threadIdx.x == 0) out[blockIdx.x] = best == INT_MAX ? 0 : best;
}

struct Select {
  std::uint32_t hist[256];
  unsigned long long mass[256];
  std::uint32_t prefix;
  int nocut;
};

// Key of the k-th largest (1-based) z = row * inv_t over the row.
template <int BlockThreads = kBlock>
__device__ std::uint32_t kth_key(const float* row, int V, float inv_t, int k, BannedTokens banned, Select& s) {
  std::uint32_t prefix = 0, mask = 0;
  int remaining = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = threadIdx.x; b < 256; b += BlockThreads) s.hist[b] = 0;
    __syncthreads();
    for (int v = threadIdx.x; v < V; v += BlockThreads) {
      const std::uint32_t key = fkey(load_logit(row, v, banned) * inv_t);
      if ((key & mask) == prefix) atomicAdd(&s.hist[(key >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int b = 255;
      for (; b > 0; --b) {
        if (static_cast<int>(s.hist[b]) >= remaining) break;
        remaining -= static_cast<int>(s.hist[b]);
      }
      s.prefix = prefix | (static_cast<std::uint32_t>(b) << shift);
    }
    __syncthreads();
    prefix = s.prefix;
    mask |= 0xffu << shift;
    // every thread has read s.prefix before thread 0 rewrites it (after the next two barriers)
  }
  return prefix;
}

// Fixed-point probability of a token (0 outside the top-k set).
__device__ __forceinline__ unsigned long long fixed_mass(float p) {
  return static_cast<unsigned long long>(static_cast<double>(p) * kMassOne);
}

// Key of the last token top-p keeps: the first one (descending) whose inclusive mass exceeds `limit`.
// Sets s.nocut when no token does (everything is kept).
template <int BlockThreads = kBlock>
__device__ std::uint32_t top_p_key(const float* row, int V, float inv_t, std::uint32_t kth, float zmax, float inv_sum,
                                   unsigned long long limit, BannedTokens banned, Select& s) {
  std::uint32_t prefix = 0, mask = 0;
  unsigned long long above = 0;
  if (threadIdx.x == 0) s.nocut = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = threadIdx.x; b < 256; b += BlockThreads) s.mass[b] = 0;
    __syncthreads();
    for (int v = threadIdx.x; v < V; v += BlockThreads) {
      if (is_banned(v, banned)) continue;
      const float z = row[v] * inv_t;
      const std::uint32_t key = fkey(z);
      if (key >= kth && (key & mask) == prefix) {
        const unsigned long long q = fixed_mass(expf(z - zmax) * inv_sum);
        if (q) atomicAdd(&s.mass[(key >> shift) & 255u], q);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int b = 255;
      bool hit = false;
      for (; b >= 0; --b) {
        if (above + s.mass[b] > limit) {
          hit = true;
          break;
        }
        above += s.mass[b];
      }
      if (!hit) {
        s.nocut = 1;
        b = 0;
      }
      s.prefix = prefix | (static_cast<std::uint32_t>(b) << shift);
    }
    __syncthreads();
    if (s.nocut) return kth;  // uniform across the block
    prefix = s.prefix;
    mask |= 0xffu << shift;
  }
  return prefix;
}

// MODE 0: one Gumbel-max draw per row into out; MODE 1: the distribution into probs [rows, V].
template <int MODE>
__global__ void __launch_bounds__(kBlock) dist_kernel(const float* __restrict__ logits, int V, long long stride,
                                                     float inv_t, int top_k, float top_p, BannedTokens banned,
                                                     unsigned long long seed, unsigned long long counter,
                                                     std::int32_t* __restrict__ out, float* __restrict__ probs) {
  __shared__ Reduce red;
  __shared__ Select sel;
  const int r = blockIdx.x;
  const float* row = logits + r * stride;

  const std::uint32_t kth = (top_k > 0 && top_k < V) ? kth_key(row, V, inv_t, top_k, banned, sel) : 0u;

  float mx = -CUDART_INF_F;
  for (int v = threadIdx.x; v < V; v += kBlock) mx = fmaxf(mx, load_logit(row, v, banned) * inv_t);
  const float zmax = block_max(mx, red);

  float s = 0.f;
  for (int v = threadIdx.x; v < V; v += kBlock) {
    if (is_banned(v, banned)) continue;
    const float z = row[v] * inv_t;
    if (fkey(z) >= kth) s += expf(z - zmax);
  }
  const float sum = block_sum(s, red);
  const float inv_sum = 1.f / sum;

  std::uint32_t thr = kth;
  bool cut = false;
  if (top_p < 1.f) {
    const unsigned long long limit = static_cast<unsigned long long>(static_cast<double>(top_p) * kMassOne);
    thr = top_p_key(row, V, inv_t, kth, zmax, inv_sum, limit, banned, sel);
    cut = !sel.nocut;
  }

  if constexpr (MODE == 0) {
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for (int v = threadIdx.x; v < V; v += kBlock) {
      if (is_banned(v, banned)) continue;
      const float z = row[v] * inv_t;
      if (fkey(z) >= thr) {
        const float score = z + gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v));
        if (better(score, v, bv, bi)) bv = score, bi = v;
      }
    }
    const int best = block_argmax(bv, bi, red);
    if (threadIdx.x == 0) out[r] = best == INT_MAX ? 0 : best;
  } else {
    float* pr = probs + static_cast<long long>(r) * V;
    if (cut) {
      float k = 0.f;
      for (int v = threadIdx.x; v < V; v += kBlock) {
        if (is_banned(v, banned)) continue;
        const float z = row[v] * inv_t;
        if (fkey(z) >= thr) k += expf(z - zmax) / sum;
      }
      const float kept = block_sum(k, red);
      for (int v = threadIdx.x; v < V; v += kBlock) {
        if (is_banned(v, banned)) { pr[v] = 0.f; continue; }
        const float z = row[v] * inv_t;
        pr[v] = fkey(z) >= thr ? (expf(z - zmax) / sum) / kept : 0.f;
      }
    } else {
      for (int v = threadIdx.x; v < V; v += kBlock) {
        if (is_banned(v, banned)) { pr[v] = 0.f; continue; }
        const float z = row[v] * inv_t;
        pr[v] = fkey(z) >= kth ? expf(z - zmax) / sum : 0.f;
      }
    }
  }
}

__global__ void __launch_bounds__(kBlock) multinomial_kernel(const float* __restrict__ probs, int V, long long stride,
                                                            unsigned long long seed, unsigned long long counter,
                                                            std::int32_t* __restrict__ out) {
  __shared__ Reduce red;
  const int r = blockIdx.x;
  const float* row = probs + r * stride;
  float bv = -CUDART_INF_F;
  int bi = INT_MAX;
  for (int v = threadIdx.x; v < V; v += kBlock) {
    const float p = row[v];
    if (p > 0.f) {
      const float score = logf(p) + gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v));
      if (better(score, v, bv, bi)) bv = score, bi = v;
    }
  }
  const int best = block_argmax(bv, bi, red);
  if (threadIdx.x == 0) out[r] = best == INT_MAX ? 0 : best;
}

__global__ void uniform_kernel(int n, unsigned long long seed, unsigned long long counter, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = static_cast<float>(random_bits(seed, counter, 0xffffffffu, static_cast<std::uint32_t>(i))) *
                      (1.0f / 16777216.0f);
}

// ---- multi-block passes (rows <= kFastRows): kParts blocks per row each reduce a contiguous slice; the last
// block of a row to finish (atomic counter, reset by it) combines the slice results in slice order. The
// result equals the one-CTA kernels' exactly for the selections (max score, lowest index on ties) and up to
// the summation order for the softmax sum.
constexpr int kFast = 256;
constexpr int kFastWarps = kFast / 32;
constexpr int kParts = 256;  // blocks per row (= kFast: the last block combines one part per thread)
constexpr int kFastRows = 8;

struct SelectPartials {
  float v[kFastRows][kParts];
  int i[kFastRows][kParts];
  unsigned done[kFastRows];
};
struct SoftmaxPartials {
  float m[kFastRows][kParts];  // slice max of z
  float s[kFastRows][kParts];  // slice sum of exp(z - m)
  float zmax[kFastRows], sum[kFastRows];
  unsigned done[kFastRows];
};
// one set per entry point (argmax, sample, sample_from_probs; sampling_probs)
__device__ SelectPartials g_select[3];
__device__ SoftmaxPartials g_softmax;

enum class Score { Logit, GumbelLogit, GumbelProb };

struct FastReduce {
  float f[kFastWarps];
  int i[kFastWarps];
  bool last;
};

// (value, index) argmax over the block, ties to the lower index; result in thread 0.
__device__ __forceinline__ void fast_argmax(float& v, int& i, FastReduce& r) {
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v, r.i[threadIdx.x >> 5] = i;
  __syncthreads();
  if (threadIdx.x == 0)
    for (int w = 1; w < kFastWarps; ++w)
      if (better(r.f[w], r.i[w], v, i)) v = r.f[w], i = r.i[w];
}

#if !(defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP)
// True in every thread of the block that finished its row last (after publishing its own part).
__device__ __forceinline__ bool finish_part(unsigned* done, FastReduce& r) {
  __threadfence();  // Fence every thread's global writes/atomics (e.g. kth/mass histogram adds) before signaling done.
  __syncthreads();
  if (threadIdx.x == 0) {
    r.last = atomicAdd(done, 1u) == kParts - 1;
  }
  __syncthreads();
  if (!r.last) return false;
  __threadfence();
  return true;
}
#endif

// Block-wide max / sum over kFast threads (fixed order: deterministic); every thread gets the result.
__device__ __forceinline__ float fast_max(float v, FastReduce& r) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
  __syncthreads();
  v = r.f[0];
  for (int w = 1; w < kFastWarps; ++w) v = fmaxf(v, r.f[w]);
  return v;
}
__device__ __forceinline__ float fast_sum(float v, FastReduce& r) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
  __syncthreads();
  v = 0.f;
  for (int w = 0; w < kFastWarps; ++w) v += r.f[w];
  return v;
}

#if defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP
static_assert(kParts == kFast, "HIP two-stage head reduction assumes kParts == kFast");

// Two-launch HIP reduction (stage1: kParts blocks/row -> stage2: 1 block/row) eliminates cross-WGP atomic
// arrival barriers while preserving exact 0-ULP selection and softmax statistics.
template <Score S>
__global__ void __launch_bounds__(kFast) select_stage1_kernel(const float* __restrict__ in, int V, long long stride,
                                                              float inv_t, BannedTokens banned,
                                                              unsigned long long seed, unsigned long long counter,
                                                              SelectPartials* __restrict__ part,
                                                              const std::uint32_t* __restrict__ thr) {
  __shared__ FastReduce red;
  const int r = blockIdx.y, b = blockIdx.x;
  const float* row = in + r * stride;
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  float bv = -CUDART_INF_F;
  int bi = INT_MAX;
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    float s;
    if constexpr (S == Score::Logit) {
      s = load_logit(row, v, banned);
    } else if constexpr (S == Score::GumbelLogit) {
      if (is_banned(v, banned)) continue;
      const float z = __fmul_rn(ingine::gpu::ld_mut(row + v), inv_t);
      if (thr && fkey(z) < ingine::gpu::ld_mut(thr + r)) continue;
      s = __fadd_rn(z, gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v)));
    } else {
      const float p = ingine::gpu::ld_mut(row + v);
      if (!(p > 0.f)) continue;
      s = __fadd_rn(logf(p), gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v)));
    }
    if (better(s, v, bv, bi)) bv = s, bi = v;
  }
  fast_argmax(bv, bi, red);
  if (threadIdx.x == 0) {
    __stcg(&part->v[r][b], bv);
    __stcg(&part->i[r][b], bi);
  }
}

__global__ void __launch_bounds__(kFast) select_stage2_kernel(const SelectPartials* __restrict__ part,
                                                              std::int32_t* __restrict__ out) {
  __shared__ FastReduce red;
  const int r = blockIdx.y;
  float bv = -CUDART_INF_F;
  int bi = INT_MAX;
  if (threadIdx.x < kParts) {
    bv = __ldcg(&part->v[r][threadIdx.x]);
    bi = __ldcg(&part->i[r][threadIdx.x]);
  }
  fast_argmax(bv, bi, red);
  if (threadIdx.x == 0) ingine::gpu::st_mut(out + r, bi == INT_MAX ? 0 : bi);
}

__global__ void __launch_bounds__(kFast) softmax_stage1_kernel(const float* __restrict__ in, int V, long long stride,
                                                               float inv_t, BannedTokens banned,
                                                               SoftmaxPartials* __restrict__ part) {
  __shared__ FastReduce red;
  __shared__ float bmax;
  const int r = blockIdx.y, b = blockIdx.x;
  const float* row = in + r * stride;
  const int chunk = (V + kParts - 1) / kParts;
  const int v0 = b * chunk, v1 = min(V, (b + 1) * chunk);
  float m = -CUDART_INF_F;
  for (int v = v0 + threadIdx.x; v < v1; v += kFast) m = fmaxf(m, __fmul_rn(load_logit(row, v, banned), inv_t));
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = red.f[0];
    for (int w = 1; w < kFastWarps; ++w) x = fmaxf(x, red.f[w]);
    bmax = x;
  }
  __syncthreads();
  m = bmax;
  float s = 0.f;
  if (m > -CUDART_INF_F)
    for (int v = v0 + threadIdx.x; v < v1; v += kFast)
      if (!is_banned(v, banned)) s += expf(__fmul_rn(ingine::gpu::ld_mut(row + v), inv_t) - m);
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = 0.f;
    for (int w = 0; w < kFastWarps; ++w) x += red.f[w];
    __stcg(&part->m[r][b], m);
    __stcg(&part->s[r][b], x);
  }
}

__global__ void __launch_bounds__(kFast) softmax_stage2_kernel(SoftmaxPartials* __restrict__ part) {
  __shared__ FastReduce red;
  const int r = blockIdx.y;
  const float mk = __ldcg(&part->m[r][threadIdx.x]);
  const float sk = __ldcg(&part->s[r][threadIdx.x]);
  const float zmax = fast_max(mk, red);
  const float sum = fast_sum(mk > -CUDART_INF_F ? sk * expf(mk - zmax) : 0.f, red);
  if (threadIdx.x == 0) {
    __stcg(&part->zmax[r], zmax);
    __stcg(&part->sum[r], sum);
  }
}
#else
// thr (optional, per row): only tokens whose key fkey(z) >= thr[r] take part (top-k / top-p truncation)
template <Score S>
__global__ void __launch_bounds__(kFast) select_kernel(const float* __restrict__ in, int V, long long stride, float inv_t,
                                                       BannedTokens banned, unsigned long long seed,
                                                       unsigned long long counter, SelectPartials* __restrict__ part,
                                                       std::int32_t* __restrict__ out,
                                                       const std::uint32_t* __restrict__ thr) {
  __shared__ FastReduce red;
  const int r = blockIdx.y, b = blockIdx.x;
  const float* row = in + r * stride;
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  float bv = -CUDART_INF_F;
  int bi = INT_MAX;
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    float s;
    if constexpr (S == Score::Logit) {
      s = load_logit(row, v, banned);
    } else if constexpr (S == Score::GumbelLogit) {
      if (is_banned(v, banned)) continue;
      const float z = __fmul_rn(ingine::gpu::ld_mut(row + v), inv_t);
      if (thr && fkey(z) < ingine::gpu::ld_mut(thr + r)) continue;
      s = __fadd_rn(z, gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v)));
    } else {
      const float p = ingine::gpu::ld_mut(row + v);
      if (!(p > 0.f)) continue;
      s = __fadd_rn(logf(p), gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v)));
    }
    if (better(s, v, bv, bi)) bv = s, bi = v;
  }
  fast_argmax(bv, bi, red);
  if (threadIdx.x == 0) {
    __stcg(&part->v[r][b], bv);
    __stcg(&part->i[r][b], bi);
  }
  if (!finish_part(&part->done[r], red)) return;
  bv = -CUDART_INF_F;
  bi = INT_MAX;
  if (threadIdx.x < kParts) {
    bv = __ldcg(&part->v[r][threadIdx.x]);
    bi = __ldcg(&part->i[r][threadIdx.x]);
  }
  fast_argmax(bv, bi, red);
  if (threadIdx.x == 0) {
    out[r] = bi == INT_MAX ? 0 : bi;
    __stcg(&part->done[r], 0u);
  }
}

// softmax statistics of z = row * inv_t per row: zmax and sum exp(z - zmax) into g_softmax
__global__ void __launch_bounds__(kFast) softmax_stats_kernel(const float* __restrict__ in, int V, long long stride,
                                                              float inv_t, BannedTokens banned,
                                                              SoftmaxPartials* __restrict__ part) {
  __shared__ FastReduce red;
  __shared__ float bmax;
  const int r = blockIdx.y, b = blockIdx.x;
  const float* row = in + r * stride;
  const int chunk = (V + kParts - 1) / kParts;
  const int v0 = b * chunk, v1 = min(V, (b + 1) * chunk);
  float m = -CUDART_INF_F;
  for (int v = v0 + threadIdx.x; v < v1; v += kFast) m = fmaxf(m, __fmul_rn(load_logit(row, v, banned), inv_t));
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = red.f[0];
    for (int w = 1; w < kFastWarps; ++w) x = fmaxf(x, red.f[w]);
    bmax = x;
  }
  __syncthreads();
  m = bmax;
  float s = 0.f;
  if (m > -CUDART_INF_F)
    for (int v = v0 + threadIdx.x; v < v1; v += kFast)
      if (!is_banned(v, banned)) s += expf(__fmul_rn(ingine::gpu::ld_mut(row + v), inv_t) - m);
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = 0.f;
    for (int w = 0; w < kFastWarps; ++w) x += red.f[w];
    __stcg(&part->m[r][b], m);
    __stcg(&part->s[r][b], x);
  }
  if (!finish_part(&part->done[r], red)) return;
  // one part per thread (kParts == kFast), combined by block reductions
  const float mk = __ldcg(&part->m[r][threadIdx.x]);
  const float sk = __ldcg(&part->s[r][threadIdx.x]);
  const float zmax = fast_max(mk, red);
  const float sum = fast_sum(mk > -CUDART_INF_F ? sk * expf(mk - zmax) : 0.f, red);
  if (threadIdx.x == 0) {
    __stcg(&part->zmax[r], zmax);
    __stcg(&part->sum[r], sum);
    __stcg(&part->done[r], 0u);
  }
}
#endif

__global__ void __launch_bounds__(kFast) softmax_write_kernel(const float* __restrict__ in, int V, long long stride,
                                                              float inv_t, BannedTokens banned,
                                                              const SoftmaxPartials* __restrict__ part,
                                                              float* __restrict__ probs) {
  const int r = blockIdx.y, b = blockIdx.x;
  const float* row = in + r * stride;
  float* pr = probs + static_cast<long long>(r) * V;
  const float zmax = ingine::gpu::ld_mut(&part->zmax[r]), sum = ingine::gpu::ld_mut(&part->sum[r]);
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float rv = ingine::gpu::ld_mut(row + v);
#else
    const float rv = row[v];
#endif
    ingine::gpu::st_mut(pr + v, is_banned(v, banned) ? 0.f : expf(__fmul_rn(rv, inv_t) - zmax) / sum);
  }
}

#if !(defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP)
// ---- multi-block top-k / top-p: dist_kernel's selections pass by pass (one launch per 8-bit digit, the last
// block of a row decides it), so the k-th key and the top-p boundary are the one-CTA kernel's (the top-p mass is
// summed in fixed point, independent of the order; only the softmax sum's rounding may differ).
struct TruncState {
  std::uint32_t hist[kFastRows][256];
  unsigned long long mass[kFastRows][256];
  std::uint32_t prefix[kFastRows];
  int remaining[kFastRows];
  unsigned long long above[kFastRows];
  std::uint32_t kth[kFastRows], thr[kFastRows];
  int nocut[kFastRows];
  float zmax[kFastRows], sum[kFastRows], kept[kFastRows];
  float m[kFastRows][kParts], s[kFastRows][kParts];
  unsigned done[kFastRows];
};
__device__ TruncState g_trunc[2];  // sample, sampling_probs

// key bits above the digit at `shift` (the digits decided by earlier passes)
__device__ __forceinline__ std::uint32_t pass_mask(int shift) { return shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u); }

__global__ void trunc_init_kernel(int rows, int top_k, TruncState* __restrict__ st) {
  const int r = threadIdx.x;
  if (r >= rows) return;
  st->prefix[r] = 0;
  st->remaining[r] = top_k;
  st->above[r] = 0;
  st->kth[r] = st->thr[r] = 0;
  st->nocut[r] = 0;
  st->kept[r] = 1.f;
}

// one digit of the k-th largest key (kth_key)
__global__ void __launch_bounds__(kFast) kth_pass_kernel(const float* __restrict__ in, int V, long long stride,
                                                         float inv_t, int shift, BannedTokens banned,
                                                         TruncState* __restrict__ st) {
  __shared__ FastReduce red;
  __shared__ unsigned h[256];
  const int r = blockIdx.y, b = blockIdx.x;
  const float* row = in + r * stride;
  for (int i = threadIdx.x; i < 256; i += kFast) h[i] = 0;
  __syncthreads();
  const std::uint32_t prefix = st->prefix[r], mask = pass_mask(shift);
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  // most keys share the digit (similar magnitudes): accumulate runs per thread, one atomic per change of digit
  std::uint32_t run_bin = 256, run = 0;
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    const std::uint32_t key = fkey(__fmul_rn(load_logit(row, v, banned), inv_t));
    if ((key & mask) != prefix) continue;
    const std::uint32_t bin = (key >> shift) & 255u;
    if (bin != run_bin) {
      if (run) atomicAdd(&h[run_bin], run);
      run_bin = bin, run = 0;
    }
    ++run;
  }
  if (run) atomicAdd(&h[run_bin], run);
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += kFast)
    if (h[i]) atomicAdd(&st->hist[r][i], h[i]);
  if (!finish_part(&st->done[r], red)) return;
  // the row's histogram into shared memory in parallel (and cleared for the next pass), then the descent
  for (int i = threadIdx.x; i < 256; i += kFast) {
    h[i] = __ldcg(&st->hist[r][i]);
    __stcg(&st->hist[r][i], std::uint32_t(0));
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int rem = st->remaining[r];
    int d = 255;
    for (; d > 0; --d) {
      const int c = int(h[d]);
      if (c >= rem) break;
      rem -= c;
    }
    const std::uint32_t p = prefix | (static_cast<std::uint32_t>(d) << shift);
    st->remaining[r] = rem;
    st->prefix[r] = p;
    if (shift == 0) st->kth[r] = st->thr[r] = p;
    __stcg(&st->done[r], 0u);
  }
}

// zmax over the row, sum of exp(z - zmax) over keys >= kth; resets the prefix for the top-p passes
__global__ void __launch_bounds__(kFast) trunc_stats_kernel(const float* __restrict__ in, int V, long long stride,
                                                            float inv_t, BannedTokens banned,
                                                            TruncState* __restrict__ st) {
  __shared__ FastReduce red;
  __shared__ float bmax;
  const int r = blockIdx.y, b = blockIdx.x;
  const float* row = in + r * stride;
  const std::uint32_t kth = st->kth[r];
  const int chunk = (V + kParts - 1) / kParts;
  const int v0 = b * chunk, v1 = min(V, (b + 1) * chunk);
  float m = -CUDART_INF_F;
  for (int v = v0 + threadIdx.x; v < v1; v += kFast) m = fmaxf(m, __fmul_rn(load_logit(row, v, banned), inv_t));
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = red.f[0];
    for (int w = 1; w < kFastWarps; ++w) x = fmaxf(x, red.f[w]);
    bmax = x;
  }
  __syncthreads();
  m = bmax;
  float s = 0.f;
  if (m > -CUDART_INF_F)
    for (int v = v0 + threadIdx.x; v < v1; v += kFast) {
      if (is_banned(v, banned)) continue;
      const float z = __fmul_rn(row[v], inv_t);
      if (fkey(z) >= kth) s += expf(z - m);
    }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = 0.f;
    for (int w = 0; w < kFastWarps; ++w) x += red.f[w];
    __stcg(&st->m[r][b], m);
    __stcg(&st->s[r][b], x);
  }
  if (!finish_part(&st->done[r], red)) return;
  const float mk = __ldcg(&st->m[r][threadIdx.x]);
  const float sk = __ldcg(&st->s[r][threadIdx.x]);
  const float zmax = fast_max(mk, red);
  const float sum = fast_sum(mk > -CUDART_INF_F ? sk * expf(mk - zmax) : 0.f, red);
  if (threadIdx.x == 0) {
    st->zmax[r] = zmax;
    st->sum[r] = sum;
    st->prefix[r] = 0;
    __stcg(&st->done[r], 0u);
  }
}

// one digit of the top-p boundary key (top_p_key): the first key, descending, whose inclusive mass exceeds limit
__global__ void __launch_bounds__(kFast) mass_pass_kernel(const float* __restrict__ in, int V, long long stride,
                                                          float inv_t, int shift, unsigned long long limit,
                                                          BannedTokens banned, TruncState* __restrict__ st) {
  __shared__ FastReduce red;
  __shared__ unsigned long long h[256];
  const int r = blockIdx.y, b = blockIdx.x;
  if (st->nocut[r]) return;  // decided by an earlier pass: everything kept
  const float* row = in + r * stride;
  for (int i = threadIdx.x; i < 256; i += kFast) h[i] = 0;
  __syncthreads();
  const std::uint32_t prefix = st->prefix[r], mask = pass_mask(shift), kth = st->kth[r];
  const float zmax = st->zmax[r], inv_sum = 1.f / st->sum[r];
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  std::uint32_t run_bin = 256;
  unsigned long long run = 0;
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    if (is_banned(v, banned)) continue;
    const float z = __fmul_rn(row[v], inv_t);
    const std::uint32_t key = fkey(z);
    if (key < kth || (key & mask) != prefix) continue;
    const unsigned long long q = fixed_mass(expf(z - zmax) * inv_sum);
    if (!q) continue;
    const std::uint32_t bin = (key >> shift) & 255u;
    if (bin != run_bin) {
      if (run) atomicAdd(&h[run_bin], run);
      run_bin = bin, run = 0;
    }
    run += q;
  }
  if (run) atomicAdd(&h[run_bin], run);
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += kFast)
    if (h[i]) atomicAdd(&st->mass[r][i], h[i]);
  if (!finish_part(&st->done[r], red)) return;
  for (int i = threadIdx.x; i < 256; i += kFast) {
    h[i] = __ldcg(&st->mass[r][i]);
    __stcg(&st->mass[r][i], 0ull);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long above = st->above[r];
    int d = 255;
    bool hit = false;
    for (; d >= 0; --d) {
      if (above + h[d] > limit) {
        hit = true;
        break;
      }
      above += h[d];
    }
    st->above[r] = above;
    if (!hit) {
      st->nocut[r] = 1;
      st->thr[r] = kth;
    } else {
      const std::uint32_t p = prefix | (static_cast<std::uint32_t>(d) << shift);
      st->prefix[r] = p;
      if (shift == 0) st->thr[r] = p;
    }
    __stcg(&st->done[r], 0u);
  }
}

// kept = sum over keys >= thr of exp(z - zmax) / sum, when top-p cut the row (else 1)
__global__ void __launch_bounds__(kFast) trunc_kept_kernel(const float* __restrict__ in, int V, long long stride,
                                                           float inv_t, BannedTokens banned,
                                                           TruncState* __restrict__ st) {
  __shared__ FastReduce red;
  const int r = blockIdx.y, b = blockIdx.x;
  if (st->nocut[r]) return;
  const float* row = in + r * stride;
  const std::uint32_t thr = st->thr[r];
  const float zmax = st->zmax[r], sum = st->sum[r];
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  float k = 0.f;
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    if (is_banned(v, banned)) continue;
    const float z = __fmul_rn(row[v], inv_t);
    if (fkey(z) >= thr) k += expf(z - zmax) / sum;
  }
  for (int o = 16; o > 0; o >>= 1) k += __shfl_xor_sync(0xffffffffu, k, o);
  if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = k;
  __syncthreads();
  if (threadIdx.x == 0) {
    float x = 0.f;
    for (int w = 0; w < kFastWarps; ++w) x += red.f[w];
    __stcg(&st->s[r][b], x);
  }
  if (!finish_part(&st->done[r], red)) return;
  const float kept = fast_sum(__ldcg(&st->s[r][threadIdx.x]), red);
  if (threadIdx.x == 0) {
    st->kept[r] = kept;
    __stcg(&st->done[r], 0u);
  }
}

__global__ void __launch_bounds__(kFast) trunc_write_kernel(const float* __restrict__ in, int V, long long stride,
                                                            float inv_t, BannedTokens banned,
                                                            const TruncState* __restrict__ st,
                                                            float* __restrict__ probs) {
  const int r = blockIdx.y, b = blockIdx.x;
  const float* row = in + r * stride;
  float* pr = probs + static_cast<long long>(r) * V;
  const std::uint32_t thr = st->thr[r];
  const float zmax = st->zmax[r], sum = st->sum[r], kept = st->kept[r];
  const int chunk = (V + kParts - 1) / kParts;
  const int v1 = min(V, (b + 1) * chunk);
  for (int v = b * chunk + threadIdx.x; v < v1; v += kFast) {
    if (is_banned(v, banned)) { pr[v] = 0.f; continue; }
    const float z = __fmul_rn(row[v], inv_t);
    pr[v] = fkey(z) >= thr ? (expf(z - zmax) / sum) / kept : 0.f;
  }
}

// ---- threshold-bounded warp shfl_up top-(k+1) fast sampler (rows <= kFastRows, 1 <= top_k <= 20) ----
// Keeps top-(top_k + 1) candidates (max 21) in 1-warp registers across 1 vocab read (stage 1), then detects
// whether > top_k tokens tie at the top_k-th key in stage 2. Non-tie rows sample directly from the cached
// top_k candidates with zero additional vocab reads; tie rows run an in-CTA exact fallback matching dist_kernel<0>.
constexpr int kTop20MaxK = 20;
constexpr int kTop20Cap = kTop20MaxK + 1;  // 21: top_k + 1 slot for exact kth-boundary tie detection
constexpr int kTop20MaxTiles = 64;

struct Top20Workspace {
  unsigned long long partials[kFastRows][kTop20MaxTiles][kTop20Cap];
  std::uint32_t tile_nan[kFastRows][kTop20MaxTiles];
};
__device__ Top20Workspace g_top20;

__device__ __forceinline__ float unfkey(std::uint32_t fk) {
  const std::uint32_t u = (fk & 0x80000000u) ? (fk & 0x7fffffffu) : ~fk;
  return __uint_as_float(u);
}

__device__ __forceinline__ unsigned long long pack_top20_key(float z, int id) {
  return (static_cast<unsigned long long>(fkey(z)) << 32) |
         static_cast<std::uint32_t>(0xffffffffu - static_cast<std::uint32_t>(id));
}

__device__ __forceinline__ float top20_key_float(unsigned long long k) {
  return unfkey(static_cast<std::uint32_t>(k >> 32));
}

__device__ __forceinline__ int top20_key_id(unsigned long long k) {
  return static_cast<int>(0xffffffffu - static_cast<std::uint32_t>(k & 0xffffffffull));
}

__device__ __forceinline__ unsigned long long warp_sort32_desc(unsigned long long v, int lane) {
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool asc = ((lane & size) != 0);
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
      const bool lo_lane = ((lane & stride) == 0);
      const bool take_max = (lo_lane != asc);
      v = take_max ? (v > o ? v : o) : (v < o ? v : o);
    }
  }
  return v;
}

__device__ __forceinline__ unsigned long long warp_insert1_top20(unsigned long long topk, unsigned long long k_new,
                                                                 int lane) {
  const unsigned gt_mask = __ballot_sync(0xffffffffu, lane < kTop20Cap && topk > k_new);
  const int pos = __popc(gt_mask);
  const unsigned long long shifted = __shfl_up_sync(0xffffffffu, topk, 1);
  return (lane < pos) ? topk : ((lane == pos) ? k_new : shifted);
}

__device__ __forceinline__ unsigned long long warp_merge_from32(unsigned long long topk, unsigned long long in_key,
                                                                int cap, int lane) {
  const unsigned long long thresh = __shfl_sync(0xffffffffu, topk, cap - 1);
  unsigned int mask = __ballot_sync(0xffffffffu, in_key > thresh);
  if (mask == 0u) return topk;
  if (__popc(mask) <= 4) {
    while (mask != 0u) {
      const int src = __ffs(mask) - 1;
      mask &= mask - 1u;
      const unsigned long long k_new = __shfl_sync(0xffffffffu, in_key, src);
      topk = warp_insert1_top20(topk, k_new, lane);
    }
    return topk;
  }
  if (mask & 0x000007FFu) {
    const unsigned long long s = __shfl_sync(0xffffffffu, in_key, (lane >= kTop20Cap) ? (lane - kTop20Cap) : 0);
    topk = warp_sort32_desc((lane < kTop20Cap) ? topk : s, lane);
  }
  if (mask & 0x003FF800u) {
    const unsigned long long s = __shfl_sync(0xffffffffu, in_key, (lane >= kTop20Cap) ? (lane - kTop20Cap + 11) : 0);
    topk = warp_sort32_desc((lane < kTop20Cap) ? topk : s, lane);
  }
  if (mask & 0xFFC00000u) {
    const unsigned long long s =
        __shfl_sync(0xffffffffu, in_key, (lane >= kTop20Cap && lane < kTop20Cap + 10) ? (lane - kTop20Cap + 22) : 0);
    topk = warp_sort32_desc((lane < kTop20Cap) ? topk : ((lane < kTop20Cap + 10) ? s : 0ull), lane);
  }
  return topk;
}

__device__ __forceinline__ unsigned long long warp_merge_top20(unsigned long long topk, unsigned long long cand,
                                                               int cap, int lane) {
  const unsigned long long thresh = __shfl_sync(0xffffffffu, topk, cap - 1);
  const unsigned int mask = __ballot_sync(0xffffffffu, lane < cap && cand > thresh);
  if (mask == 0u) return topk;
  const int cnt = __popc(mask);
  if (cnt <= 4) {
    for (int i = 0; i < cnt; ++i) {
      const unsigned long long k_new = __shfl_sync(0xffffffffu, cand, i);
      topk = warp_insert1_top20(topk, k_new, lane);
    }
    return topk;
  }
  const unsigned long long lo11 = __shfl_sync(0xffffffffu, cand, (lane >= kTop20Cap) ? (lane - kTop20Cap) : 0);
  topk = warp_sort32_desc((lane < kTop20Cap) ? topk : lo11, lane);
  if (mask & 0x001FF800u) {
    const unsigned long long thresh2 = __shfl_sync(0xffffffffu, topk, cap - 1);
    const unsigned long long c11 = __shfl_sync(0xffffffffu, cand, 11);
    if (c11 > thresh2) {
      const unsigned long long hi10 =
          __shfl_sync(0xffffffffu, cand, (lane >= kTop20Cap && lane < kTop20Cap + 10) ? (lane - kTop20Cap + 11) : 0);
      topk = warp_sort32_desc((lane < kTop20Cap) ? topk : ((lane < kTop20Cap + 10) ? hi10 : 0ull), lane);
    }
  }
  return topk;
}

template <int NumWarps>
__device__ __forceinline__ unsigned long long block_merge_top20(unsigned long long topk, int cap, int warp, int lane,
                                                                unsigned long long (&smem)[NumWarps][kTop20Cap]) {
  if (lane < kTop20Cap) smem[warp][lane] = topk;
  __syncthreads();
#pragma unroll
  for (int stride = NumWarps >> 1; stride > 0; stride >>= 1) {
    if (warp < stride) {
      const unsigned long long cand = (lane < kTop20Cap) ? smem[warp + stride][lane] : 0ull;
      topk = warp_merge_top20(topk, cand, cap, lane);
      if (stride > 1 && lane < kTop20Cap) smem[warp][lane] = topk;
    }
    if (stride > 1) __syncthreads();
  }
  return topk;
}

__global__ __launch_bounds__(kFast) void top20_stage1_kernel(const float* __restrict__ logits, int V, long long stride,
                                                             float inv_t, int cap, int num_tiles, BannedTokens banned,
                                                             Top20Workspace* __restrict__ ws) {
  constexpr int kFastCandCap = 256;
  const int tile = blockIdx.x;
  const int r = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + r * stride;
  const int tile_len = ((V + num_tiles - 1) / num_tiles + 3) & ~3;
  const int t_begin = tile * tile_len;
  const int t_end = min(V, t_begin + tile_len);
  const bool has_banned = banned.count > 0;

  unsigned long long merged = 0ull;
  bool fast_ok = false;
  bool my_nan = false;

  if (((reinterpret_cast<std::uintptr_t>(row) & 15u) == 0u) && ((t_begin & 3) == 0) && (t_end - t_begin <= 4096)) {
    __shared__ float s_w3[kFastWarps];
    __shared__ int s_cnt;
    __shared__ unsigned long long s_cand[kFastCandCap];

    float reg[16];
    float my_max = -CUDART_INF_F;
    const auto* row4 = reinterpret_cast<const float4*>(row);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int v0 = t_begin + (it * kFast + tid) * 4;
      if (v0 + 4 <= t_end) {
        const float4 f = row4[v0 >> 2];
        const float x0 = (has_banned && is_banned(v0 + 0, banned)) ? -CUDART_INF_F : __fmul_rn(f.x, inv_t);
        const float x1 = (has_banned && is_banned(v0 + 1, banned)) ? -CUDART_INF_F : __fmul_rn(f.y, inv_t);
        const float x2 = (has_banned && is_banned(v0 + 2, banned)) ? -CUDART_INF_F : __fmul_rn(f.z, inv_t);
        const float x3 = (has_banned && is_banned(v0 + 3, banned)) ? -CUDART_INF_F : __fmul_rn(f.w, inv_t);
        if (isnan(x0) || isnan(x1) || isnan(x2) || isnan(x3)) my_nan = true;
        reg[it * 4 + 0] = x0;
        reg[it * 4 + 1] = x1;
        reg[it * 4 + 2] = x2;
        reg[it * 4 + 3] = x3;
        my_max = fmaxf(my_max, fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int v = v0 + j;
          if (v < t_end) {
            const float x = (has_banned && is_banned(v, banned)) ? -CUDART_INF_F : __fmul_rn(row[v], inv_t);
            if (isnan(x)) my_nan = true;
            reg[it * 4 + j] = x;
            my_max = fmaxf(my_max, x);
          } else {
            reg[it * 4 + j] = -CUDART_INF_F;
          }
        }
      }
    }

    auto warp_argmax_lane = [&](float val) -> int {
      float bv = val;
      int bi = lane;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
      }
      return bi;
    };
    float m = my_max;
    const int w0 = warp_argmax_lane(m);
    if (lane == w0) m = -CUDART_INF_F;
    const int w1 = warp_argmax_lane(m);
    if (lane == w1) m = -CUDART_INF_F;
    float m3 = m;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m3 = fmaxf(m3, __shfl_xor_sync(0xffffffffu, m3, off));
    if (lane == 0) s_w3[warp] = m3;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    // 8 warps * >=3 threads/warp >= 24 >= kTop20Cap elements have value >= thresh_f.
    float thresh_f = s_w3[0];
#pragma unroll
    for (int w = 1; w < kFastWarps; ++w) thresh_f = fminf(thresh_f, s_w3[w]);

    if (my_max >= thresh_f && my_max > -CUDART_INF_F) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int v0 = t_begin + (it * kFast + tid) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int v = v0 + j;
          const float x = reg[it * 4 + j];
          if (v < t_end && x >= thresh_f && x > -CUDART_INF_F) {
            const int slot = atomicAdd(&s_cnt, 1);
            if (slot < kFastCandCap) s_cand[slot] = pack_top20_key(x, v);
          }
        }
      }
    }
    __syncthreads();

    const int cnt = s_cnt;
    if (cnt <= kFastCandCap) {
      fast_ok = true;
      if (warp == 0) {
        unsigned long long topk = 0ull;
        for (int base = 0; base < cnt; base += 32) {
          const int idx = base + lane;
          const unsigned long long key = (idx < cnt) ? s_cand[idx] : 0ull;
          topk = warp_merge_from32(topk, key, cap, lane);
        }
        merged = topk;
      }
    }
  }

  if (!fast_ok) {
    unsigned long long topk = 0ull;
    float thresh_f = -CUDART_INF_F;
    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kFast) {
      const int v = chunk + lane;
      const bool in = v < t_end;
      const float x = in ? ((has_banned && is_banned(v, banned)) ? -CUDART_INF_F : __fmul_rn(row[v], inv_t))
                         : -CUDART_INF_F;
      if (in && isnan(x)) my_nan = true;
      if (__any_sync(0xffffffffu, in && x >= thresh_f && x > -CUDART_INF_F)) {
        const unsigned long long key = (in && x >= thresh_f && x > -CUDART_INF_F) ? pack_top20_key(x, v) : 0ull;
        topk = warp_merge_from32(topk, key, cap, lane);
        const unsigned long long tu = __shfl_sync(0xffffffffu, topk, cap - 1);
        thresh_f = (tu == 0ull) ? -CUDART_INF_F : top20_key_float(tu);
      }
    }
    __shared__ unsigned long long smem[kFastWarps][kTop20Cap];
    merged = block_merge_top20<kFastWarps>(topk, cap, warp, lane, smem);
  }

  const int tile_has_nan = __syncthreads_or(my_nan ? 1 : 0);
  if (tid == 0) ws->tile_nan[r][tile] = static_cast<std::uint32_t>(tile_has_nan != 0);
  if (warp == 0 && lane < cap) ws->partials[r][tile][lane] = merged;
}

__global__ __launch_bounds__(kFast) void top20_stage2_sample_kernel(
    const float* __restrict__ logits, int V, long long stride, float inv_t, int top_k, float top_p,
    BannedTokens banned, unsigned long long seed, unsigned long long counter, int num_tiles,
    Top20Workspace* __restrict__ ws, std::int32_t* __restrict__ out) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int cap = top_k + 1;

  int loc_nan = 0;
  for (int t = tid; t < num_tiles; t += kFast) {
    if (ws->tile_nan[r][t] != 0u) loc_nan = 1;
  }
  if (__syncthreads_or(loc_nan) != 0) {
    // Exact dist_kernel<0> fallback for rows containing any non-banned NaN logit.
    __shared__ FastReduce red_nan;
    __shared__ Select sel_nan;
    const float* row = logits + r * stride;
    const std::uint32_t kth = kth_key<kFast>(row, V, inv_t, top_k, banned, sel_nan);
    float mx = -CUDART_INF_F;
    for (int v = tid; v < V; v += kFast) mx = fmaxf(mx, load_logit(row, v, banned) * inv_t);
    const float zmax = fast_max(mx, red_nan);
    float s = 0.f;
    for (int v = tid; v < V; v += kFast) {
      if (is_banned(v, banned)) continue;
      const float z = row[v] * inv_t;
      if (fkey(z) >= kth) s += expf(z - zmax);
    }
    const float sum = fast_sum(s, red_nan);
    const float inv_sum = 1.f / sum;
    std::uint32_t thr = kth;
    if (top_p < 1.f) {
      const unsigned long long limit = static_cast<unsigned long long>(static_cast<double>(top_p) * kMassOne);
      thr = top_p_key<kFast>(row, V, inv_t, kth, zmax, inv_sum, limit, banned, sel_nan);
    }
    __syncthreads();
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for (int v = tid; v < V; v += kFast) {
      if (is_banned(v, banned)) continue;
      const float z = row[v] * inv_t;
      if (fkey(z) >= thr) {
        const float score = z + gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v));
        if (better(score, v, bv, bi)) bv = score, bi = v;
      }
    }
    fast_argmax(bv, bi, red_nan);
    if (tid == 0) out[r] = (bi == INT_MAX) ? 0 : bi;
    return;
  }

  unsigned long long topk = 0ull;
  for (int t = warp; t < num_tiles; t += kFastWarps) {
    const unsigned long long cand = (lane < cap) ? ws->partials[r][t][lane] : 0ull;
    topk = warp_merge_top20(topk, cand, cap, lane);
  }
  __shared__ unsigned long long smem[kFastWarps][kTop20Cap];
  const unsigned long long merged = block_merge_top20<kFastWarps>(topk, cap, warp, lane, smem);

  __shared__ unsigned long long s_top[kTop20Cap];
  if (warp == 0 && lane < cap) s_top[lane] = merged;
  __syncthreads();

  const std::uint32_t k_last = static_cast<std::uint32_t>(s_top[top_k - 1] >> 32);
  const std::uint32_t k_next = static_cast<std::uint32_t>(s_top[top_k] >> 32);
  const bool has_kth_tie = (s_top[top_k] != 0ull) && (k_last == k_next);

  if (!has_kth_tie) {
    if (tid == 0) {
      if (s_top[0] == 0ull) {
        int fallback = 0;
        for (int v = 0; v < V; ++v) {
          if (!is_banned(v, banned)) {
            fallback = v;
            break;
          }
        }
        out[r] = fallback;
        return;
      }
      int n = 0;
      float z[kTop20Cap];
      int ids[kTop20Cap];
      std::uint32_t fk[kTop20Cap];
      for (int i = 0; i < top_k; ++i) {
        if (s_top[i] == 0ull) break;
        z[n] = top20_key_float(s_top[i]);
        ids[n] = top20_key_id(s_top[i]);
        fk[n] = static_cast<std::uint32_t>(s_top[i] >> 32);
        ++n;
      }
      std::uint32_t thr = fk[n - 1];
      if (top_p < 1.0f && n > 1) {
        const float zmax = z[0];
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) sum += expf(z[i] - zmax);
        const float inv_sum = 1.0f / sum;
        const unsigned long long limit = static_cast<unsigned long long>(static_cast<double>(top_p) * kMassOne);
        unsigned long long above = 0;
        int i = 0;
        while (i < n) {
          unsigned long long gmass = fixed_mass(expf(z[i] - zmax) * inv_sum);
          int j = i + 1;
          while (j < n && fk[j] == fk[i]) {
            gmass += fixed_mass(expf(z[j] - zmax) * inv_sum);
            ++j;
          }
          if (above + gmass > limit) {
            thr = fk[i];
            break;
          }
          above += gmass;
          i = j;
        }
      }
      float bv = -CUDART_INF_F;
      int bi = INT_MAX;
      for (int i = 0; i < n; ++i) {
        if (fk[i] >= thr) {
          const float s =
              __fadd_rn(z[i], gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(ids[i])));
          if (better(s, ids[i], bv, bi)) bv = s, bi = ids[i];
        }
      }
      out[r] = (bi == INT_MAX) ? 0 : bi;
    }
    return;
  }

  // Exact in-CTA kth-boundary tie fallback: handles >top_k tokens sharing fkey(z) == kth without extra launches.
  const float* row = logits + r * stride;
  const std::uint32_t kth = k_last;
  __shared__ FastReduce red;
  const float zmax = top20_key_float(s_top[0]);
  float s_loc = 0.0f;
  for (int v = tid; v < V; v += kFast) {
    if (is_banned(v, banned)) continue;
    const float z = __fmul_rn(row[v], inv_t);
    if (fkey(z) >= kth) s_loc += expf(z - zmax);
  }
  const float sum = fast_sum(s_loc, red);
  __syncthreads();  // Guard red.f before fast_argmax when top_p == 1.0f.
  std::uint32_t thr = kth;
  if (top_p < 1.0f && sum > 0.0f) {
    __shared__ std::uint32_t s_thr;
    const float inv_sum = 1.0f / sum;
    const unsigned long long limit = static_cast<unsigned long long>(static_cast<double>(top_p) * kMassOne);
    if (tid == 0) {
      unsigned long long above = 0;
      std::uint32_t found_thr = kth;
      int i = 0;
      while (i < top_k) {
        const std::uint32_t fi = static_cast<std::uint32_t>(s_top[i] >> 32);
        if (fi == kth) break;
        const float zi = top20_key_float(s_top[i]);
        unsigned long long gmass = fixed_mass(expf(zi - zmax) * inv_sum);
        int j = i + 1;
        while (j < top_k && static_cast<std::uint32_t>(s_top[j] >> 32) == fi) {
          gmass += fixed_mass(expf(top20_key_float(s_top[j]) - zmax) * inv_sum);
          ++j;
        }
        if (above + gmass > limit) {
          found_thr = fi;
          break;
        }
        above += gmass;
        i = j;
      }
      s_thr = found_thr;
    }
    __syncthreads();
    thr = s_thr;
  }
  float bv = -CUDART_INF_F;
  int bi = INT_MAX;
  for (int v = tid; v < V; v += kFast) {
    if (is_banned(v, banned)) continue;
    const float z = __fmul_rn(row[v], inv_t);
    if (fkey(z) >= thr) {
      const float s = __fadd_rn(z, gumbel(seed, counter, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(v)));
      if (better(s, v, bv, bi)) bv = s, bi = v;
    }
  }
  fast_argmax(bv, bi, red);
  if (tid == 0) out[r] = (bi == INT_MAX) ? 0 : bi;
}
#endif

template <class T>
T* symbol(const T& sym) {
  void* p = nullptr;
  CUDA_CHECK(cudaGetSymbolAddress(&p, sym));
  return static_cast<T*>(p);
}

constexpr int kMaxCachedHeadDevices = 32;

template <class T>
T* cached_device_symbol(const T& sym, std::atomic<T*> (&cache)[kMaxCachedHeadDevices]) {
  int dev = -1;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kMaxCachedHeadDevices) {
    T* p = cache[dev].load(std::memory_order_acquire);
    if (p != nullptr) return p;
    p = symbol(sym);
    cache[dev].store(p, std::memory_order_release);
    return p;
  }
  return symbol(sym);
}

std::atomic<SelectPartials*> g_select_dev[kMaxCachedHeadDevices];
std::atomic<SoftmaxPartials*> g_softmax_dev[kMaxCachedHeadDevices];
#if !(defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP)
std::atomic<TruncState*> g_trunc_dev[kMaxCachedHeadDevices];
std::atomic<Top20Workspace*> g_top20_dev[kMaxCachedHeadDevices];

Top20Workspace* get_top20_workspace() { return cached_device_symbol(g_top20, g_top20_dev); }
#endif

template <Score S>
void launch_select(const float* in, int rows, int V, std::int64_t stride, float inv_t, BannedTokens banned,
                   unsigned long long seed, unsigned long long counter, int entry, std::int32_t* out,
                   cudaStream_t stream, const std::uint32_t* thr = nullptr) {
  SelectPartials* const part = cached_device_symbol(g_select[0], g_select_dev);
#if defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP
  select_stage1_kernel<S><<<dim3(kParts, rows), kFast, 0, stream>>>(in, V, stride, inv_t, banned, seed, counter,
                                                                     part + entry, thr);
  CUDA_CHECK(cudaGetLastError());
  select_stage2_kernel<<<dim3(1, rows), kFast, 0, stream>>>(part + entry, out);
  CUDA_CHECK(cudaGetLastError());
#else
  select_kernel<S><<<dim3(kParts, rows), kFast, 0, stream>>>(in, V, stride, inv_t, banned, seed, counter,
                                                             part + entry, out, thr);
  CUDA_CHECK(cudaGetLastError());
#endif
}

void launch_softmax(const float* in, int rows, int V, std::int64_t stride, float inv_t, BannedTokens banned,
                    float* probs, cudaStream_t stream) {
  SoftmaxPartials* const part = cached_device_symbol(g_softmax, g_softmax_dev);
#if defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP
  softmax_stage1_kernel<<<dim3(kParts, rows), kFast, 0, stream>>>(in, V, stride, inv_t, banned, part);
  CUDA_CHECK(cudaGetLastError());
  softmax_stage2_kernel<<<dim3(1, rows), kFast, 0, stream>>>(part);
  CUDA_CHECK(cudaGetLastError());
#else
  softmax_stats_kernel<<<dim3(kParts, rows), kFast, 0, stream>>>(in, V, stride, inv_t, banned, part);
  CUDA_CHECK(cudaGetLastError());
#endif
  softmax_write_kernel<<<dim3(kParts, rows), kFast, 0, stream>>>(in, V, stride, inv_t, banned, part, probs);
  CUDA_CHECK(cudaGetLastError());
}

bool top_k_active(const SamplingParams& p, int V) { return p.top_k > 0 && p.top_k < V; }
// the multi-block paths: up to kFastRows rows; sampling without top-k / top-p
bool plain_sampling(const SamplingParams& p, int V) { return !top_k_active(p, V) && p.top_p >= 1.f; }

#if !(defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP)
// The top-k / top-p selections of `rows` rows into g_trunc[entry]; returns it (thr per row: the lowest key kept).
TruncState* launch_truncation(const float* in, int rows, int V, std::int64_t stride, float inv_t,
                              const SamplingParams& p, int entry, cudaStream_t stream) {
  TruncState* const states = cached_device_symbol(g_trunc[0], g_trunc_dev);
  TruncState* st = states + entry;
  const dim3 grid(kParts, rows);
  trunc_init_kernel<<<1, 32, 0, stream>>>(rows, top_k_active(p, V) ? p.top_k : 0, st);
  if (top_k_active(p, V))
    for (int shift = 24; shift >= 0; shift -= 8)
      kth_pass_kernel<<<grid, kFast, 0, stream>>>(in, V, stride, inv_t, shift, p.banned, st);
  trunc_stats_kernel<<<grid, kFast, 0, stream>>>(in, V, stride, inv_t, p.banned, st);
  if (p.top_p < 1.f) {
    const unsigned long long limit = static_cast<unsigned long long>(static_cast<double>(p.top_p) * kMassOne);
    for (int shift = 24; shift >= 0; shift -= 8)
      mass_pass_kernel<<<grid, kFast, 0, stream>>>(in, V, stride, inv_t, shift, limit, p.banned, st);
  }
  CUDA_CHECK(cudaGetLastError());
  return st;
}
#endif

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("head: ") + what);
}

void check_rows(const void* p, int rows, int V, std::int64_t stride) {
  require(p != nullptr && rows >= 0 && V > 0 && stride >= V, "bad logits/probs arguments");
}

}  // namespace

void argmax(const float* logits, int rows, int V, std::int64_t stride, std::int32_t* out, cudaStream_t stream,
            const BannedTokens& banned) {
  check_rows(logits, rows, V, stride);
  if (rows == 0) return;
  if (rows <= kFastRows)
    launch_select<Score::Logit>(logits, rows, V, stride, 1.f, banned, 0, 0, 0, out, stream);
  else
    argmax_kernel<<<rows, kBlock, 0, stream>>>(logits, V, stride, banned, out);
  CUDA_CHECK(cudaGetLastError());
}

void sampling_probs(const float* logits, int rows, int V, std::int64_t stride, const SamplingParams& params,
                    float* probs, cudaStream_t stream) {
  check_rows(logits, rows, V, stride);
  require(params.temperature > 0.f, "sampling_probs needs temperature > 0");
  if (rows == 0) return;
  const float inv_t = 1.0f / params.temperature;
  if (rows <= kFastRows && plain_sampling(params, V)) {
    launch_softmax(logits, rows, V, stride, inv_t, params.banned, probs, stream);
    return;
  }
#if !(defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP)
  if (rows <= kFastRows) {
    TruncState* st = launch_truncation(logits, rows, V, stride, inv_t, params, 1, stream);
    const dim3 grid(kParts, rows);
    if (params.top_p < 1.f) trunc_kept_kernel<<<grid, kFast, 0, stream>>>(logits, V, stride, inv_t, params.banned, st);
    trunc_write_kernel<<<grid, kFast, 0, stream>>>(logits, V, stride, inv_t, params.banned, st, probs);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
#endif
  dist_kernel<1><<<rows, kBlock, 0, stream>>>(logits, V, stride, inv_t, params.top_k, params.top_p, params.banned,
                                              0ull, 0ull, nullptr, probs);
  CUDA_CHECK(cudaGetLastError());
}

void sample(const float* logits, int rows, int V, std::int64_t stride, const SamplingParams& params, SamplerRng& rng,
            std::int32_t* out, cudaStream_t stream) {
  check_rows(logits, rows, V, stride);
  if (rows == 0) return;
  if (params.temperature <= 0.f) {
    argmax(logits, rows, V, stride, out, stream, params.banned);
    return;
  }
  const float inv_t = 1.0f / params.temperature;
  if (rows <= kFastRows && plain_sampling(params, V)) {
    launch_select<Score::GumbelLogit>(logits, rows, V, stride, inv_t, params.banned, rng.seed, rng.counter++, 1, out,
                                      stream);
    return;
  }
#if !(defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP)
  if (rows <= kFastRows && top_k_active(params, V) && params.top_k <= kTop20MaxK) {
    Top20Workspace* const ws = get_top20_workspace();
    const int num_tiles = std::min(kTop20MaxTiles, std::max(1, (V + 4095) / 4096));
    const int cap = params.top_k + 1;
    const unsigned long long ctr = rng.counter++;
    top20_stage1_kernel<<<dim3(num_tiles, rows), kFast, 0, stream>>>(
        logits, V, static_cast<long long>(stride), inv_t, cap, num_tiles, params.banned, ws);
    top20_stage2_sample_kernel<<<dim3(rows), kFast, 0, stream>>>(
        logits, V, static_cast<long long>(stride), inv_t, params.top_k, params.top_p, params.banned, rng.seed, ctr,
        num_tiles, ws, out);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (rows <= kFastRows) {
    const TruncState* st = launch_truncation(logits, rows, V, stride, inv_t, params, 0, stream);
    const auto* thr = reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const char*>(st) + offsetof(TruncState, thr));
    launch_select<Score::GumbelLogit>(logits, rows, V, stride, inv_t, params.banned, rng.seed, rng.counter++, 1, out,
                                      stream, thr);
    return;
  }
#endif
  dist_kernel<0><<<rows, kBlock, 0, stream>>>(logits, V, stride, inv_t, params.top_k, params.top_p, params.banned,
                                              rng.seed, rng.counter++, out, nullptr);
  CUDA_CHECK(cudaGetLastError());
}

void sample_from_probs(const float* probs, int rows, int V, std::int64_t stride, SamplerRng& rng, std::int32_t* out,
                       cudaStream_t stream) {
  check_rows(probs, rows, V, stride);
  if (rows == 0) return;
  if (rows <= kFastRows)
    launch_select<Score::GumbelProb>(probs, rows, V, stride, 1.f, BannedTokens{}, rng.seed, rng.counter++, 2, out,
                                     stream);
  else
    multinomial_kernel<<<rows, kBlock, 0, stream>>>(probs, V, stride, rng.seed, rng.counter++, out);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void apply_bitmask_kernel(const float* __restrict__ src, const std::uint32_t* __restrict__ mask, int V,
                                       float* __restrict__ dst) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += blockDim.x * gridDim.x) {
    const bool allow = ((mask[i >> 5] >> (i & 31)) & 1u) != 0u;
    dst[i] = allow ? src[i] : -CUDART_INF_F;
  }
}

void uniform(int n, SamplerRng& rng, float* out, cudaStream_t stream) {
  require(n >= 0 && (n == 0 || out != nullptr), "bad uniform arguments");
  if (n == 0) return;
  uniform_kernel<<<(n + 255) / 256, 256, 0, stream>>>(n, rng.seed, rng.counter++, out);
  CUDA_CHECK(cudaGetLastError());
}

void apply_bitmask(const float* src, const std::uint32_t* mask, int V, float* dst, cudaStream_t stream) {
  require(V >= 0 && (V == 0 || (src != nullptr && mask != nullptr && dst != nullptr)), "bad apply_bitmask arguments");
  if (V == 0) return;
  constexpr int kThreads = 256;
  const int blocks = std::min((V + kThreads - 1) / kThreads, 1024);
  apply_bitmask_kernel<<<blocks, kThreads, 0, stream>>>(src, mask, V, dst);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::kernels::head
