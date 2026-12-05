#include "model/model_kernels.h"

#include "core/device.h"

#include <stdexcept>

namespace ingine::model {
namespace {

__global__ void f32_to_bf16_rows_kernel(const float* __restrict__ src, int rows, int cols,
                                        ActT* __restrict__ dst, long long dst_stride) {
  const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= (long long)rows * cols) return;
  const long long r = i / cols, c = i % cols;
  dst[r * dst_stride + c] = act::from_float(src[i]);
}

#if INGINE_ACT_FP16
__global__ void bf16_to_fp16_inplace_kernel(std::uint16_t* __restrict__ data, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float f = __uint_as_float(static_cast<std::uint32_t>(data[i]) << 16);
  data[i] = act::float_to_bits(f);
}
#endif

constexpr int kThreads = 256;
constexpr int kMaxRows = 8;                      // widest decode call
constexpr int kRowVec = CONV_ROW_FLOATS / 4;     // float4 per visit across the four conv states (1664)
constexpr int kRingVec = KV_DIM * 2 / 16;        // uint4 per ring slot row (128)

// float4 q of [visit][k | v | attn | mlp] -> (tensor, visit, float4 column, float4 per row of the tensor)
struct ConvAt {
  int t, v, c, cols;
};
__device__ __forceinline__ ConvAt conv_at(int q) {
  const int v = q / kRowVec, c = q % kRowVec;
  constexpr int k4 = KV_DIM / 4, h4 = HIDDEN / 4;
  if (c < k4) return {0, v, c, k4};
  if (c < 2 * k4) return {1, v, c - k4, k4};
  if (c < 2 * k4 + h4) return {2, v, c - 2 * k4, h4};
  return {3, v, c - 2 * k4 - h4, h4};
}

__device__ __forceinline__ float4* conv_row(float* const* conv, const ConvAt& a, int row) {
  return reinterpret_cast<float4*>(conv[a.t]) + (std::size_t(a.v) * 3 + row) * a.cols + a.c;
}

__device__ __forceinline__ uint4* ring_row(ActT* ring, int r, int slot) {
  return reinterpret_cast<uint4*>(ring + (std::size_t(r) * WINDOW + slot) * KV_DIM);
}

unsigned blocks_for(long long items) { return unsigned((items + kThreads - 1) / kThreads); }

struct StepInputs {
  long long tokens[kMaxRows];
  long long pos;
  int m;
};

__global__ void set_step_inputs_kernel(StepInputs in, long long* __restrict__ token, long long* __restrict__ pos) {
  const int i = threadIdx.x;
  if (i < in.m) ingine::gpu::st_mut(token + i, in.tokens[i]);
  if (i == 0) ingine::gpu::st_mut(pos, in.pos);
}

// items: conv row 0 (conv_vecs float4), ring k and v slots (num_sliding * 2 * kRingVec uint4), ring positions (num_sliding)
__global__ void chain_advance_kernel(const int* __restrict__ sampled, long long* __restrict__ token,
                                     long long* __restrict__ pos, int position, volatile int* host_token,
                                     StatePtrs st, StepUndo undo) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i == 0) {
    const int t = ingine::gpu::ld_mut(sampled);
    ingine::gpu::st_mut(token, static_cast<long long>(t));
    ingine::gpu::st_mut(pos, static_cast<long long>(position));
    *host_token = t;
#if defined(__HIP_DEVICE_COMPILE__)
    __threadfence_system();
#endif
  }
  const int conv_vecs = st.num_visits * kRowVec;
  const int num_sliding = st.num_sliding_visits;
  const int slot = position % WINDOW;
  if (i < conv_vecs) {
    const ConvAt a = conv_at(i);
    ingine::gpu::st_mut(reinterpret_cast<float4*>(undo.conv) + i, ingine::gpu::ld_mut(conv_row(st.conv, a, 0)));
    return;
  }
  int j = i - conv_vecs;
  if (j < num_sliding * 2 * kRingVec) {
    const int r = j / (2 * kRingVec), k = j % (2 * kRingVec);
    if (k < kRingVec)
      ingine::gpu::st_mut(reinterpret_cast<uint4*>(undo.k) + r * kRingVec + k,
                          ingine::gpu::ld_mut(ring_row(st.k_ring, r, slot) + k));
    else
      ingine::gpu::st_mut(reinterpret_cast<uint4*>(undo.v) + r * kRingVec + k - kRingVec,
                          ingine::gpu::ld_mut(ring_row(st.v_ring, r, slot) + k - kRingVec));
    return;
  }
  j -= num_sliding * 2 * kRingVec;
  if (j < num_sliding) ingine::gpu::st_mut(undo.pos + j, ingine::gpu::ld_mut(st.ring_pos + std::size_t(j) * WINDOW + slot));
}

__global__ void chain_undo_kernel(StatePtrs st, StepUndo undo, int position) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int conv_vecs = st.num_visits * kRowVec;
  const int num_sliding = st.num_sliding_visits;
  const int slot = position % WINDOW;
  if (i < conv_vecs) {
    const ConvAt a = conv_at(i);
    float4* r0 = conv_row(st.conv, a, 0);
    float4* r1 = conv_row(st.conv, a, 1);
    float4* r2 = conv_row(st.conv, a, 2);
    const float4 x0 = ingine::gpu::ld_mut(r0), x1 = ingine::gpu::ld_mut(r1);
    ingine::gpu::st_mut(r2, x1);
    ingine::gpu::st_mut(r1, x0);
    ingine::gpu::st_mut(r0, ingine::gpu::ld_mut(reinterpret_cast<const float4*>(undo.conv) + i));
    return;
  }
  int j = i - conv_vecs;
  if (j < num_sliding * 2 * kRingVec) {
    const int r = j / (2 * kRingVec), k = j % (2 * kRingVec);
    if (k < kRingVec)
      ingine::gpu::st_mut(ring_row(st.k_ring, r, slot) + k,
                          ingine::gpu::ld_mut(reinterpret_cast<const uint4*>(undo.k) + r * kRingVec + k));
    else
      ingine::gpu::st_mut(ring_row(st.v_ring, r, slot) + k - kRingVec,
                          ingine::gpu::ld_mut(reinterpret_cast<const uint4*>(undo.v) + r * kRingVec + k - kRingVec));
    return;
  }
  j -= num_sliding * 2 * kRingVec;
  if (j < num_sliding) ingine::gpu::st_mut(st.ring_pos + std::size_t(j) * WINDOW + slot, ingine::gpu::ld_mut(undo.pos + j));
}

// items: conv rows 1, 2 (2 * conv_vecs), ring k/v rows r < m (num_sliding * m * 2 * kRingVec), positions (num_sliding * m)
__global__ void verify_save_kernel(StatePtrs st, VerifyBackup bk, const long long* __restrict__ pos_dev,
                                   int pos_host, int m) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int conv_vecs = st.num_visits * kRowVec;
  const int num_sliding = st.num_sliding_visits;
  if (i < 2 * conv_vecs) {
    const int row = 1 + i / conv_vecs;
    const ConvAt a = conv_at(i % conv_vecs);
    ingine::gpu::st_mut(conv_row(bk.conv, a, row), ingine::gpu::ld_mut(conv_row(st.conv, a, row)));
    return;
  }
  const int P = pos_dev ? int(ingine::gpu::ld_mut(pos_dev)) : pos_host;
  int j = i - 2 * conv_vecs;
  const int per_ring = m * 2 * kRingVec;
  if (j < num_sliding * per_ring) {
    const int r = j / per_ring, k = j % per_ring;
    const int row = k / (2 * kRingVec), c = k % (2 * kRingVec);
    const int slot = (P + row) % WINDOW;
    const std::size_t b = (std::size_t(r) * kMaxRows + row) * kRingVec;
    if (c < kRingVec)
      ingine::gpu::st_mut(reinterpret_cast<uint4*>(bk.k) + b + c,
                          ingine::gpu::ld_mut(ring_row(st.k_ring, r, slot) + c));
    else
      ingine::gpu::st_mut(reinterpret_cast<uint4*>(bk.v) + b + c - kRingVec,
                          ingine::gpu::ld_mut(ring_row(st.v_ring, r, slot) + c - kRingVec));
    return;
  }
  j -= num_sliding * per_ring;
  if (j < num_sliding * m) {
    const int r = j / m, row = j % m;
    ingine::gpu::st_mut(bk.pos + r * kMaxRows + row,
                        ingine::gpu::ld_mut(st.ring_pos + std::size_t(r) * WINDOW + (P + row) % WINDOW));
  }
}

struct Hist {
  const float* p[4];
};

// items: conv rows 0..2 (3 * conv_vecs), ring k/v rows r < m (only r >= commit restored), positions (num_sliding * m)
__global__ void verify_rollback_kernel(StatePtrs st, VerifyBackup bk, Hist hist, const long long* __restrict__ pos_dev,
                                       int pos_host, const int* __restrict__ accepted_dev, int commit_host, int m) {
  const int commit = accepted_dev ? ingine::gpu::ld_mut(accepted_dev) + 1 : commit_host;
  if (commit >= m) return;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int conv_vecs = st.num_visits * kRowVec;
  const int num_sliding = st.num_sliding_visits;
  if (i < 3 * conv_vecs) {
    const int j = i / conv_vecs, src = commit + j;
    const ConvAt a = conv_at(i % conv_vecs);
    const float4 x = src < 3
                         ? ingine::gpu::ld_mut(conv_row(bk.conv, a, src))
                         : ingine::gpu::ld_mut(reinterpret_cast<const float4*>(hist.p[a.t]) +
                                               (std::size_t(a.v) * m + src - 3) * a.cols + a.c);
    ingine::gpu::st_mut(conv_row(st.conv, a, j), x);
    return;
  }
  const int P = pos_dev ? int(ingine::gpu::ld_mut(pos_dev)) : pos_host;
  int j = i - 3 * conv_vecs;
  const int per_ring = m * 2 * kRingVec;
  if (j < num_sliding * per_ring) {
    const int r = j / per_ring, k = j % per_ring;
    const int row = k / (2 * kRingVec), c = k % (2 * kRingVec);
    if (row < commit) return;
    const int slot = (P + row) % WINDOW;
    const std::size_t b = (std::size_t(r) * kMaxRows + row) * kRingVec;
    if (c < kRingVec)
      ingine::gpu::st_mut(ring_row(st.k_ring, r, slot) + c,
                          ingine::gpu::ld_mut(reinterpret_cast<const uint4*>(bk.k) + b + c));
    else
      ingine::gpu::st_mut(ring_row(st.v_ring, r, slot) + c - kRingVec,
                          ingine::gpu::ld_mut(reinterpret_cast<const uint4*>(bk.v) + b + c - kRingVec));
    return;
  }
  j -= num_sliding * per_ring;
  if (j < num_sliding * m) {
    const int r = j / m, row = j % m;
    if (row >= commit)
      ingine::gpu::st_mut(st.ring_pos + std::size_t(r) * WINDOW + (P + row) % WINDOW,
                          ingine::gpu::ld_mut(bk.pos + r * kMaxRows + row));
  }
}

#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
__device__ __forceinline__ unsigned width_index(const Widths& widths, int m) {
  unsigned idx = 0;
  while (int(idx) < widths.n && widths.w[idx] != m) ++idx;
  return idx;  // widths.n (no body) if m is not a width
}

__global__ void verify_select_kernel(const float* __restrict__ conf, const int* __restrict__ drafts, float threshold,
                                     Widths widths, long long* __restrict__ token, int* __restrict__ m_out,
                                     cudaGraphConditionalHandle handle) {
  const int i = threadIdx.x;
  if (i < 7) token[1 + i] = drafts[i];
  if (i == 0) {
    int lead = 0;
    while (lead < 7 && conf[lead] > threshold) ++lead;
    int m = widths.w[widths.n - 1];
    for (int k = widths.n - 1; k >= 0; --k)
      if (widths.w[k] >= lead + 1) m = widths.w[k];
    *m_out = m;
    cudaGraphSetConditional(handle, width_index(widths, m));
  }
}
#endif

__global__ void verify_select_eager_kernel(const float* __restrict__ conf, const int* __restrict__ drafts,
                                           float threshold, Widths widths, long long* __restrict__ token,
                                           int* __restrict__ m_out, volatile int* m_host) {
  const int i = threadIdx.x;
  if (i < 7) ingine::gpu::st_mut(token + 1 + i, static_cast<long long>(ingine::gpu::ld_mut(drafts + i)));
  if (i == 0) {
    int lead = 0;
    while (lead < 7 && ingine::gpu::ld_mut(conf + lead) > threshold) ++lead;
    int m = widths.w[widths.n - 1];
    for (int k = widths.n - 1; k >= 0; --k)
      if (widths.w[k] >= lead + 1) m = widths.w[k];
    ingine::gpu::st_mut(m_out, m);
    if (m_host) *m_host = m;
  }
}

#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
__global__ void width_select_kernel(const int* __restrict__ m, Widths widths, cudaGraphConditionalHandle handle) {
  cudaGraphSetConditional(handle, width_index(widths, *m));
}
#endif

__global__ void verify_publish_kernel(const int* __restrict__ m, const int* __restrict__ accepted,
                                      const int* __restrict__ next, const long long* __restrict__ token,
                                      volatile VerifyRecord* rec) {
  const int i = threadIdx.x;
  if (i < 7) rec->drafts[i] = int(ingine::gpu::ld_mut(token + 1 + i));
  if (i == 0) {
    rec->m = ingine::gpu::ld_mut(m);
    rec->accepted = ingine::gpu::ld_mut(accepted);
    if (next) rec->next = ingine::gpu::ld_mut(next);
  }
}

StatePtrs checked(const StatePtrs& st) {
  for (float* c : st.conv)
    if (!c) throw std::invalid_argument("model kernels: null conv state");
  if (!st.k_ring || !st.v_ring || !st.ring_pos) throw std::invalid_argument("model kernels: null ring");
  if (st.num_visits < 1 || st.num_sliding_visits < 1)
    throw std::invalid_argument("model kernels: invalid visit count");
  return st;
}

}  // namespace

void f32_to_bf16_rows(const float* src, int rows, int cols, ActT* dst, std::int64_t dst_stride,
                      cudaStream_t stream) {
  const long long n = (long long)rows * cols;
  if (n == 0) return;
  f32_to_bf16_rows_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(src, rows, cols, dst, dst_stride);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void unpack_tp_logits_kernel(const float* __restrict__ gathered, int B, int tp_size,
                                        int local_vocab, int unpadded_vocab, float* __restrict__ out) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (v >= unpadded_vocab || b >= B) return;
  const int r = v / local_vocab;
  const int lv = v - r * local_vocab;
  out[std::size_t(b) * unpadded_vocab + v] = gathered[(std::size_t(r) * B + b) * local_vocab + lv];
}

void unpack_tp_logits(const float* gathered, int B, int tp_size, int local_vocab, int unpadded_vocab,
                      float* out, cudaStream_t stream) {
  if (B <= 0 || unpadded_vocab <= 0) return;
  const dim3 grid((unpadded_vocab + 255) / 256, B);
  unpack_tp_logits_kernel<<<grid, 256, 0, stream>>>(gathered, B, tp_size, local_vocab, unpadded_vocab, out);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_to_act_inplace(void* data, std::size_t numel, cudaStream_t stream) {
#if INGINE_ACT_FP16
  if (!data || numel == 0) return;
  const std::size_t blocks = (numel + 255) / 256;
  bf16_to_fp16_inplace_kernel<<<unsigned(blocks), 256, 0, stream>>>(static_cast<std::uint16_t*>(data), numel);
  CUDA_CHECK(cudaGetLastError());
#else
  static_cast<void>(data);
  static_cast<void>(numel);
  static_cast<void>(stream);
#endif
}

void set_step_inputs(const std::int32_t* tokens, int m, int position, std::int64_t* token, std::int64_t* pos,
                     cudaStream_t stream) {
  if (m < 1 || m > kMaxRows) throw std::invalid_argument("set_step_inputs: width out of range");
  StepInputs in{};
  for (int i = 0; i < m; ++i) in.tokens[i] = tokens[i];
  in.pos = position;
  in.m = m;
  set_step_inputs_kernel<<<1, 32, 0, stream>>>(in, reinterpret_cast<long long*>(token),
                                               reinterpret_cast<long long*>(pos));
  CUDA_CHECK(cudaGetLastError());
}

void chain_advance(const std::int32_t* sampled, std::int64_t* token, std::int64_t* pos, int position,
                   std::int32_t* host_token, const StatePtrs& st, const StepUndo& undo, cudaStream_t stream) {
  const StatePtrs cst = checked(st);
  const long long conv_vecs = static_cast<long long>(cst.num_visits) * kRowVec;
  const long long items = conv_vecs + static_cast<long long>(cst.num_sliding_visits) * (2 * kRingVec + 1);
  chain_advance_kernel<<<blocks_for(items), kThreads, 0, stream>>>(sampled, reinterpret_cast<long long*>(token),
                                                                   reinterpret_cast<long long*>(pos), position,
                                                                   host_token, cst, undo);
  CUDA_CHECK(cudaGetLastError());
}

void chain_undo(const StatePtrs& st, const StepUndo& undo, int position, cudaStream_t stream) {
  const StatePtrs cst = checked(st);
  const long long conv_vecs = static_cast<long long>(cst.num_visits) * kRowVec;
  const long long items = conv_vecs + static_cast<long long>(cst.num_sliding_visits) * (2 * kRingVec + 1);
  chain_undo_kernel<<<blocks_for(items), kThreads, 0, stream>>>(cst, undo, position);
  CUDA_CHECK(cudaGetLastError());
}

void verify_save(const StatePtrs& st, const VerifyBackup& bk, const std::int64_t* pos_dev, int pos_host, int m,
                 cudaStream_t stream) {
  if (m < 1 || m > kMaxRows) throw std::invalid_argument("verify_save: width out of range");
  const StatePtrs cst = checked(st);
  const long long conv_vecs = static_cast<long long>(cst.num_visits) * kRowVec;
  const long long items = 2LL * conv_vecs + static_cast<long long>(cst.num_sliding_visits) * m * (2 * kRingVec + 1);
  verify_save_kernel<<<blocks_for(items), kThreads, 0, stream>>>(
      cst, bk, reinterpret_cast<const long long*>(pos_dev), pos_host, m);
  CUDA_CHECK(cudaGetLastError());
}

void verify_rollback(const StatePtrs& st, const VerifyBackup& bk, const float* const hist[4],
                     const std::int64_t* pos_dev, int pos_host, const std::int32_t* accepted_dev, int commit_host,
                     int m, cudaStream_t stream) {
  if (m < 1 || m > kMaxRows) throw std::invalid_argument("verify_rollback: width out of range");
  if (!accepted_dev && (commit_host < 1 || commit_host > m))
    throw std::invalid_argument("verify_rollback: commit out of range");
  const StatePtrs cst = checked(st);
  const long long conv_vecs = static_cast<long long>(cst.num_visits) * kRowVec;
  const long long items = 3LL * conv_vecs + static_cast<long long>(cst.num_sliding_visits) * m * (2 * kRingVec + 1);
  const Hist h{{hist[0], hist[1], hist[2], hist[3]}};
  verify_rollback_kernel<<<blocks_for(items), kThreads, 0, stream>>>(
      cst, bk, h, reinterpret_cast<const long long*>(pos_dev), pos_host, accepted_dev, commit_host, m);
  CUDA_CHECK(cudaGetLastError());
}

cudaError_t verify_select(const float* conf, const std::int32_t* drafts, float threshold, const Widths& widths,
                          std::int64_t* token, std::int32_t* m_out, cudaGraphConditionalHandle handle, cudaStream_t stream) {
  if (widths.n < 1 || widths.n > 3) throw std::invalid_argument("verify_select: 1 to 3 widths");
#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  verify_select_kernel<<<1, 32, 0, stream>>>(conf, drafts, threshold, widths, reinterpret_cast<long long*>(token),
                                             m_out, handle);
  return cudaGetLastError();
#else
  (void)conf;
  (void)drafts;
  (void)threshold;
  (void)token;
  (void)m_out;
  (void)handle;
  (void)stream;
  return cudaErrorNotSupported;
#endif
}

void verify_select_eager(const float* conf, const std::int32_t* drafts, float threshold, const Widths& widths,
                         std::int64_t* token, std::int32_t* m_out, std::int32_t* m_host, cudaStream_t stream) {
  if (widths.n < 1 || widths.n > 3) throw std::invalid_argument("verify_select_eager: 1 to 3 widths");
  verify_select_eager_kernel<<<1, 32, 0, stream>>>(conf, drafts, threshold, widths, reinterpret_cast<long long*>(token),
                                                   m_out, m_host);
  CUDA_CHECK(cudaGetLastError());
}

cudaError_t width_select(const std::int32_t* m, const Widths& widths, cudaGraphConditionalHandle handle,
                         cudaStream_t stream) {
  if (widths.n < 1 || widths.n > 3) throw std::invalid_argument("width_select: 1 to 3 widths");
#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  width_select_kernel<<<1, 1, 0, stream>>>(m, widths, handle);
  return cudaGetLastError();
#else
  (void)m;
  (void)handle;
  (void)stream;
  return cudaErrorNotSupported;
#endif
}

void verify_publish(const std::int32_t* m, const std::int32_t* accepted, const std::int32_t* next,
                    const std::int64_t* token, VerifyRecord* rec, cudaStream_t stream) {
  verify_publish_kernel<<<1, 32, 0, stream>>>(m, accepted, next, reinterpret_cast<const long long*>(token), rec);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::model
