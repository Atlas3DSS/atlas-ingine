#include "glm5/glm5_cuda_ops.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {
namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpsPerBlock = kBlockSize / 32;
constexpr int kMaxHc = 16;
constexpr int kMaxConv = 16;
constexpr int kMaxKpool = 16;
constexpr int kMaxExperts = 512;
constexpr int kFastSelectMaxPools = 1024;

void check_cuda_launch(const char* op) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(op) + " launch failed: " + cudaGetErrorString(err));
  }
}

void require_positive(const char* op, const char* name, int v) {
  if (v <= 0) {
    throw std::invalid_argument(std::string(op) + ": " + name + " must be positive");
  }
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float f) {
  if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f to +0.0f for exact IEEE '>' tie semantics
  const std::uint32_t bits = __float_as_uint(f);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__global__ void embed_hc_init_kernel(const float* __restrict__ emb, const std::int32_t* __restrict__ tokens,
                                     float* __restrict__ R_out, int T, int hc, int H) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * hc * H;
  if (idx >= total) return;
  const int e = idx % H;
  const int t = idx / (hc * H);
  const std::int32_t tok = tokens[t];
  R_out[idx] = emb[static_cast<std::size_t>(tok) * static_cast<std::size_t>(H) + e];
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w_opt, float* __restrict__ y,
                               int dim, int n_rows, float eps) {
  const int row = blockIdx.x;
  if (row >= n_rows) return;
  const float* xr = x + static_cast<std::size_t>(row) * dim;
  float* yr = y + static_cast<std::size_t>(row) * dim;

  __shared__ float warp_sum[kWarpsPerBlock];
  __shared__ float s_inv;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  ss = warp_reduce_sum_f32(ss);
  if (lane == 0) warp_sum[warp_id] = ss;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < kWarpsPerBlock) ? warp_sum[lane] : 0.0f;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) s_inv = rsqrtf(v / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float scaled = xr[i] * inv;
    yr[i] = (w_opt != nullptr) ? (scaled * w_opt[i]) : scaled;
  }
}

__global__ void layernorm_kernel(const float* __restrict__ x, const float* __restrict__ w_opt,
                                 const float* __restrict__ b_opt, float* __restrict__ y, int dim, int n_rows,
                                 float eps) {
  const int row = blockIdx.x;
  if (row >= n_rows) return;
  const float* xr = x + static_cast<std::size_t>(row) * dim;
  float* yr = y + static_cast<std::size_t>(row) * dim;

  __shared__ float warp_sum1[kWarpsPerBlock];
  __shared__ float warp_sum2[kWarpsPerBlock];
  __shared__ float s_mu;
  __shared__ float s_inv;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += xr[i];
  sum = warp_reduce_sum_f32(sum);
  if (lane == 0) warp_sum1[warp_id] = sum;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < kWarpsPerBlock) ? warp_sum1[lane] : 0.0f;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) s_mu = v / static_cast<float>(dim);
  }
  __syncthreads();
  const float mu = s_mu;

  float var = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = xr[i] - mu;
    var = fmaf(d, d, var);
  }
  var = warp_reduce_sum_f32(var);
  if (lane == 0) warp_sum2[warp_id] = var;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < kWarpsPerBlock) ? warp_sum2[lane] : 0.0f;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) s_inv = rsqrtf(v / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = (xr[i] - mu) * inv;
    if (w_opt != nullptr) v *= w_opt[i];
    if (b_opt != nullptr) v += b_opt[i];
    yr[i] = v;
  }
}

template <int kTileT>
__global__ void linear_f32_smem_tiled_kernel(const float* __restrict__ w_out_in, const float* __restrict__ x_t_in,
                                             float* __restrict__ y_t_out, int T, int out_dim, int in_dim) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
  const int t0 = static_cast<int>(blockIdx.y) * kTileT;
  const int t_cnt = min(kTileT, T - t0);
  const bool valid_row = (o < out_dim);
  const float* wo = valid_row ? (w_out_in + static_cast<std::size_t>(o) * in_dim) : nullptr;

  __shared__ float xs[kTileT][32];
  float acc[kTileT];
  #pragma unroll
  for (int m = 0; m < kTileT; ++m) acc[m] = 0.0f;

  for (int col_base = 0; col_base < in_dim; col_base += 32) {
    #pragma unroll
    for (int m = warp_in_blk; m < kTileT; m += kWarpsPerBlock) {
      const int col = col_base + lane;
      xs[m][lane] = (m < t_cnt && col < in_dim)
                        ? x_t_in[static_cast<std::size_t>(t0 + m) * in_dim + col]
                        : 0.0f;
    }
    __syncthreads();
    if (valid_row && col_base + lane < in_dim) {
      const float w = wo[col_base + lane];
      #pragma unroll
      for (int m = 0; m < kTileT; ++m) acc[m] = fmaf(w, xs[m][lane], acc[m]);
    }
    __syncthreads();
  }

  if (valid_row) {
    #pragma unroll
    for (int m = 0; m < kTileT; ++m) {
      const float sum = warp_reduce_sum_f32(acc[m]);
      if (lane == 0 && m < t_cnt) {
        y_t_out[static_cast<std::size_t>(t0 + m) * out_dim + o] = sum;
      }
    }
  }
}

__global__ void hc_pre_params_kernel(const float* __restrict__ mixes, const float* __restrict__ scale,
                                     const float* __restrict__ base, float* __restrict__ pre,
                                     float* __restrict__ post, float* __restrict__ comb, int T, int hc,
                                     int sinkhorn_iters, float hc_eps) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;

  const int hc_mix = (2 + hc) * hc;
  const float* mt = mixes + static_cast<std::size_t>(t) * hc_mix;
  const float s0 = scale[0];
  const float s1 = scale[1];
  const float s2 = scale[2];

  for (int s = 0; s < hc; ++s) {
    pre[t * hc + s] = sigmoid_f32(mt[s] * s0 + base[s]) + hc_eps;
  }
  for (int d = 0; d < hc; ++d) {
    post[t * hc + d] = 2.0f * sigmoid_f32(mt[hc + d] * s1 + base[hc + d]);
  }

  float c[kMaxHc * kMaxHc];
  for (int i = 0; i < hc * hc; ++i) {
    c[i] = mt[2 * hc + i] * s2 + base[2 * hc + i];
  }

  for (int s = 0; s < hc; ++s) {
    float max_v = c[0 + hc * s];
    for (int d = 1; d < hc; ++d) {
      const float v = c[d + hc * s];
      if (v > max_v) max_v = v;
    }
    float e[kMaxHc];
    float sum = 0.0f;
    for (int d = 0; d < hc; ++d) {
      e[d] = expf(c[d + hc * s] - max_v);
      sum += e[d];
    }
    const float inv_sum = 1.0f / sum;
    for (int d = 0; d < hc; ++d) {
      c[d + hc * s] = e[d] * inv_sum + hc_eps;
    }
  }

  auto norm_dst = [&] {
    for (int d = 0; d < hc; ++d) {
      float sum = 0.0f;
      for (int s = 0; s < hc; ++s) sum += c[d + hc * s];
      const float inv = 1.0f / (sum + hc_eps);
      for (int s = 0; s < hc; ++s) c[d + hc * s] *= inv;
    }
  };
  auto norm_src = [&] {
    for (int s = 0; s < hc; ++s) {
      float sum = 0.0f;
      for (int d = 0; d < hc; ++d) sum += c[d + hc * s];
      const float inv = 1.0f / (sum + hc_eps);
      for (int d = 0; d < hc; ++d) c[d + hc * s] *= inv;
    }
  };

  norm_dst();
  for (int it = 1; it < sinkhorn_iters; ++it) {
    norm_src();
    norm_dst();
  }

  float* dst_comb = comb + static_cast<std::size_t>(t) * hc * hc;
  for (int i = 0; i < hc * hc; ++i) dst_comb[i] = c[i];
}

__global__ void hc_mix_input_kernel(const float* __restrict__ R, const float* __restrict__ pre,
                                    float* __restrict__ mixed, int T, int hc, int H) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * H;
  if (idx >= total) return;
  const int t = idx / H;
  const int e = idx - t * H;
  float acc = 0.0f;
  for (int s = 0; s < hc; ++s) {
    acc = fmaf(R[(static_cast<std::size_t>(t) * hc + s) * H + e], pre[t * hc + s], acc);
  }
  mixed[idx] = acc;
}

__global__ void hc_post_kernel(const float* __restrict__ block_out, const float* __restrict__ residual,
                               const float* __restrict__ post, const float* __restrict__ comb,
                               float* __restrict__ R_out, int T, int hc, int H) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * hc * H;
  if (idx >= total) return;
  const int e = idx % H;
  const int td = idx / H;
  const int t = td / hc;
  const int d = td - t * hc;

  float acc = block_out[static_cast<std::size_t>(t) * H + e] * post[t * hc + d];
  const float* ct = comb + static_cast<std::size_t>(t) * hc * hc;
  for (int s = 0; s < hc; ++s) {
    acc = fmaf(ct[d + hc * s], residual[(static_cast<std::size_t>(t) * hc + s) * H + e], acc);
  }
  R_out[idx] = acc;
}

__global__ void hc_head_mean_kernel(const float* __restrict__ R, float* __restrict__ head_out, int T, int hc, int H) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * H;
  if (idx >= total) return;
  const int t = idx / H;
  const int e = idx - t * H;
  float sum = 0.0f;
  for (int s = 0; s < hc; ++s) {
    sum += R[(static_cast<std::size_t>(t) * hc + s) * H + e];
  }
  head_out[idx] = sum / static_cast<float>(hc);
}

__global__ void conv1d_silu_stateful_kernel(const float* __restrict__ x_proj, const float* __restrict__ conv_w,
                                            float* __restrict__ conv_state, float* __restrict__ out, int T,
                                            int d_inner, int d_conv) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d_inner) return;
  const int hist = d_conv - 1;

  float ring[kMaxConv - 1];
  for (int r = 0; r < hist; ++r) ring[r] = conv_state[static_cast<std::size_t>(r) * d_inner + c];
  float w[kMaxConv];
  for (int tap = 0; tap < d_conv; ++tap) w[tap] = conv_w[static_cast<std::size_t>(c) * d_conv + tap];

  for (int t = 0; t < T; ++t) {
    const float cur = x_proj[static_cast<std::size_t>(t) * d_inner + c];
    float acc = 0.0f;
    for (int tap = 0; tap < hist; ++tap) acc = fmaf(w[tap], ring[tap], acc);
    acc = fmaf(w[hist], cur, acc);
    out[static_cast<std::size_t>(t) * d_inner + c] = silu_f32(acc);
    for (int r = 0; r + 1 < hist; ++r) ring[r] = ring[r + 1];
    if (hist > 0) ring[hist - 1] = cur;
  }

  for (int r = 0; r < hist; ++r) conv_state[static_cast<std::size_t>(r) * d_inner + c] = ring[r];
}

__global__ void kda_g1_kernel(const float* __restrict__ g1_raw, const float* __restrict__ dt_bias,
                              const float* __restrict__ ssm_a, float* __restrict__ g1_out, int T, int nh, int dk,
                              float gate_lower_bound) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * nh * dk;
  if (idx >= total) return;
  const int d_inner = nh * dk;
  const int col = idx % d_inner;
  const int h = col / dk;
  const float pre = -(g1_raw[idx] + dt_bias[col]) * ssm_a[h];
  g1_out[idx] = gate_lower_bound * sigmoid_f32(pre);
}

__global__ void sigmoid_inplace_kernel(float* __restrict__ x, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] = static_cast<float>(1.0 / (1.0 + exp(-static_cast<double>(x[idx]))));
}

__global__ void l2norm_rows_inplace_kernel(float* __restrict__ x, int dim, int n_rows, float eps) {
  const int row = blockIdx.x;
  if (row >= n_rows) return;
  float* xr = x + static_cast<std::size_t>(row) * dim;

  __shared__ float warp_sum[kWarpsPerBlock];
  __shared__ float s_inv;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  ss = warp_reduce_sum_f32(ss);
  if (lane == 0) warp_sum[warp_id] = ss;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < kWarpsPerBlock) ? warp_sum[lane] : 0.0f;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) s_inv = rsqrtf(v + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) xr[i] *= inv;
}

// Register-resident FP32 KDA recurrence for dk <= 128: loads S_state once per chunk and writes once at end.
// Bitwise identical between batched T and streaming T=1 because s_col[] holds exact float state values.
template <int kMaxDk>
__global__ void kda_scan_stateful_reg_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                             const float* __restrict__ v, const float* __restrict__ g1,
                                             const float* __restrict__ beta, float* __restrict__ S_state,
                                             float* __restrict__ o_out, int T, int nh, int dk) {
  const int h = blockIdx.x;
  const int j = threadIdx.x;
  if (h >= nh || j >= dk) return;

  __shared__ float q_s[kMaxDk];
  __shared__ float k_s[kMaxDk];
  __shared__ float decay_s[kMaxDk];

  float* Sh = S_state + static_cast<std::size_t>(h) * dk * dk;
  const float scale = rsqrtf(static_cast<float>(dk));

  float s_col[kMaxDk];
  for (int i = 0; i < dk; ++i) {
    s_col[i] = Sh[i * dk + j];
  }

  for (int t = 0; t < T; ++t) {
    const std::size_t row_off = (static_cast<std::size_t>(t) * nh + h) * dk;
    q_s[j] = q[row_off + j];
    k_s[j] = k[row_off + j];
    decay_s[j] = expf(g1[row_off + j]);
    const float bt = beta[static_cast<std::size_t>(t) * nh + h];
    __syncthreads();

    float dot_k = 0.0f;
    for (int i = 0; i < dk; ++i) {
      const float s_dec = s_col[i] * decay_s[i];
      s_col[i] = s_dec;
      dot_k = fmaf(s_dec, k_s[i], dot_k);
    }
    const float delta = (v[row_off + j] - dot_k) * bt;
    float dot_q = 0.0f;
    for (int i = 0; i < dk; ++i) {
      const float s_new = fmaf(k_s[i], delta, s_col[i]);
      s_col[i] = s_new;
      dot_q = fmaf(s_new, q_s[i], dot_q);
    }
    o_out[row_off + j] = dot_q * scale;
    __syncthreads();
  }

  for (int i = 0; i < dk; ++i) {
    Sh[i * dk + j] = s_col[i];
  }
}

__global__ void kda_scan_stateful_generic_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                                 const float* __restrict__ v, const float* __restrict__ g1,
                                                 const float* __restrict__ beta, float* __restrict__ S_state,
                                                 float* __restrict__ o_out, int T, int nh, int dk) {
  const int h = blockIdx.x;
  if (h >= nh) return;

  extern __shared__ float smem[];
  float* q_s = smem;
  float* k_s = smem + dk;
  float* decay_s = smem + 2 * dk;

  float* Sh = S_state + static_cast<std::size_t>(h) * dk * dk;
  const float scale = rsqrtf(static_cast<float>(dk));

  for (int t = 0; t < T; ++t) {
    const std::size_t row_off = (static_cast<std::size_t>(t) * nh + h) * dk;
    for (int i = threadIdx.x; i < dk; i += blockDim.x) {
      q_s[i] = q[row_off + i];
      k_s[i] = k[row_off + i];
      decay_s[i] = expf(g1[row_off + i]);
    }
    const float bt = beta[static_cast<std::size_t>(t) * nh + h];
    __syncthreads();

    for (int j = threadIdx.x; j < dk; j += blockDim.x) {
      float dot_k = 0.0f;
      for (int i = 0; i < dk; ++i) {
        const float s_dec = Sh[i * dk + j] * decay_s[i];
        Sh[i * dk + j] = s_dec;
        dot_k = fmaf(s_dec, k_s[i], dot_k);
      }
      const float delta = (v[row_off + j] - dot_k) * bt;
      float dot_q = 0.0f;
      for (int i = 0; i < dk; ++i) {
        const float s_new = fmaf(k_s[i], delta, Sh[i * dk + j]);
        Sh[i * dk + j] = s_new;
        dot_q = fmaf(s_new, q_s[i], dot_q);
      }
      o_out[row_off + j] = dot_q * scale;
    }
    __syncthreads();
  }
}

__global__ void mul_sigmoid_inplace_kernel(float* __restrict__ x, const float* __restrict__ g, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] *= sigmoid_f32(g[idx]);
}

__global__ void mla_absorb_q_kernel(const float* __restrict__ wk_b, const float* __restrict__ q,
                                    float* __restrict__ q_abs, int T, int nh, int kv_lora, int mla_k) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = T * nh * kv_lora;
  if (warp_id >= total_warps) return;
  const int r = warp_id % kv_lora;
  const int th = warp_id / kv_lora;
  const int t = th / nh;
  const int h = th - t * nh;

  const float* wr = wk_b + (static_cast<std::size_t>(h) * kv_lora + r) * mla_k;
  const float* qth = q + (static_cast<std::size_t>(t) * nh + h) * mla_k;

  float acc = 0.0f;
  for (int k = lane; k < mla_k; k += 32) acc = fmaf(wr[k], qth[k], acc);
  acc = warp_reduce_sum_f32(acc);
  if (lane == 0) q_abs[warp_id] = acc;
}

__global__ void dsa_append_cache_kernel(const float* __restrict__ kv_cmpr, const float* __restrict__ ik,
                                        const float* __restrict__ ig, float* __restrict__ c_kv_cache,
                                        float* __restrict__ ik_cache, float* __restrict__ ig_cache, int pos0, int T,
                                        int kv_lora, int idx_d) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int c_total = T * kv_lora;
  if (idx < c_total) {
    c_kv_cache[static_cast<std::size_t>(pos0) * kv_lora + idx] = kv_cmpr[idx];
  }
  const int i_total = T * idx_d;
  if (idx < i_total) {
    ik_cache[static_cast<std::size_t>(pos0) * idx_d + idx] = ik[idx];
    ig_cache[static_cast<std::size_t>(pos0) * idx_d + idx] = ig[idx];
  }
}

__global__ void dsa_pool_keys_kernel(const float* __restrict__ ik_cache, const float* __restrict__ ig_cache,
                                     const float* __restrict__ ape, float* __restrict__ pooled_k_cache,
                                     int first_pool, int n_new_pools, int kpool, int idx_d) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = n_new_pools * idx_d;
  if (idx >= total) return;
  const int pool_rel = idx / idx_d;
  const int d = idx - pool_rel * idx_d;
  const int pool = first_pool + pool_rel;

  float logits[kMaxKpool];
  float max_v = -3.402823466e+38f;
  for (int m = 0; m < kpool; ++m) {
    const int tok = pool * kpool + m;
    const float z = ig_cache[static_cast<std::size_t>(tok) * idx_d + d] + ape[static_cast<std::size_t>(m) * idx_d + d];
    logits[m] = z;
    if (z > max_v) max_v = z;
  }
  float sum_e = 0.0f;
  for (int m = 0; m < kpool; ++m) {
    logits[m] = expf(logits[m] - max_v);
    sum_e += logits[m];
  }
  const float inv_sum = 1.0f / sum_e;
  float avg = 0.0f;
  for (int m = 0; m < kpool; ++m) {
    const int tok = pool * kpool + m;
    avg = fmaf(ik_cache[static_cast<std::size_t>(tok) * idx_d + d], logits[m] * inv_sum, avg);
  }
  pooled_k_cache[static_cast<std::size_t>(pool) * idx_d + d] = avg;
}

__global__ void dsa_score_pools_tiled_kernel(const float* __restrict__ iq, const float* __restrict__ pooled_k_cache,
                                             const float* __restrict__ weights, float* __restrict__ scores, int T,
                                             int total_pools, int idx_h, int idx_d) {
  constexpr int kTileT = 8;
  constexpr int kTileP = 32;
  constexpr int kTileD = 32;

  const int p0 = static_cast<int>(blockIdx.x) * kTileP;
  const int t0 = static_cast<int>(blockIdx.y) * kTileT;
  const int m = threadIdx.x >> 5;
  const int p = threadIdx.x & 31;

  __shared__ float s_pk[kTileP][kTileD + 1];
  __shared__ float s_iq[kTileT][kTileD + 1];

  float total_score = 0.0f;
  for (int h = 0; h < idx_h; ++h) {
    float dot = 0.0f;
    for (int d0 = 0; d0 < idx_d; d0 += kTileD) {
      const int d_cnt = min(kTileD, idx_d - d0);
      const int pk_elems = kTileP * d_cnt;
      for (int i = threadIdx.x; i < pk_elems; i += kBlockSize) {
        const int pp = i / d_cnt;
        const int dd = i - pp * d_cnt;
        const int gp = p0 + pp;
        s_pk[pp][dd] = (gp < total_pools) ? pooled_k_cache[static_cast<std::size_t>(gp) * idx_d + (d0 + dd)] : 0.0f;
      }
      const int iq_elems = kTileT * d_cnt;
      if (threadIdx.x < iq_elems) {
        const int mm = threadIdx.x / d_cnt;
        const int dd = threadIdx.x - mm * d_cnt;
        const int tm = t0 + mm;
        s_iq[mm][dd] = (tm < T) ? iq[(static_cast<std::size_t>(tm) * idx_h + h) * idx_d + (d0 + dd)] : 0.0f;
      }
      __syncthreads();
      if (d_cnt == kTileD) {
        #pragma unroll
        for (int dd = 0; dd < kTileD; ++dd) dot = fmaf(s_iq[m][dd], s_pk[p][dd], dot);
      } else {
        for (int dd = 0; dd < d_cnt; ++dd) dot = fmaf(s_iq[m][dd], s_pk[p][dd], dot);
      }
      __syncthreads();
    }
    if (dot > 0.0f && (t0 + m) < T) {
      const float wm = weights[static_cast<std::size_t>(t0 + m) * idx_h + h];
      total_score = fmaf(dot, wm, total_score);
    }
  }

  const int gt = t0 + m;
  const int gp = p0 + p;
  if (gt < T && gp < total_pools) {
    scores[static_cast<std::size_t>(gt) * total_pools + gp] = total_score;
  }
}

__global__ void dsa_scale_weights_kernel(float* __restrict__ weights, int n, float scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) weights[idx] *= scale;
}

// Parallel block-per-token DSA top-k cell selector:
// Uses 4-pass 8-bit MSB radix-select + exact lowest-index tie-breaking + shared-memory bitonic sort
// for take_pools <= 1024 (bitwise identical to serial selection sort, O(n_vis / 256) instead of O(k * n_vis)).
__device__ __forceinline__ bool pool_pair_before(std::uint32_t ka, std::int32_t pa, std::uint32_t kb,
                                                 std::int32_t pb) {
  if (pa == 0x7FFFFFFF) return false;
  if (pb == 0x7FFFFFFF) return true;
  return (ka > kb) || (ka == kb && pa < pb);
}

__global__ void dsa_select_cells_parallel_kernel(const float* __restrict__ scores_opt,
                                                 std::uint8_t* __restrict__ pool_used_scratch_opt,
                                                 std::int32_t* __restrict__ cell_counts,
                                                 std::int32_t* __restrict__ cell_indices, int pos0, int T,
                                                 int total_pools, int kpool, int idx_top_k, bool select_tail,
                                                 int max_cells) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int abs_pos = pos0 + t;
  const int n_vis = (abs_pos + 1) / kpool;
  const int n_top_pool = idx_top_k / kpool;
  const int take_pools = (n_vis < n_top_pool) ? n_vis : n_top_pool;

  std::int32_t* dst = cell_indices + static_cast<std::size_t>(t) * max_cells;

  __shared__ std::uint32_t s_keys[kFastSelectMaxPools];
  __shared__ std::int32_t s_pools[kFastSelectMaxPools];
  __shared__ std::uint32_t s_hist[kBlockSize];
  __shared__ int s_warp_cnt[kWarpsPerBlock];
  __shared__ std::uint32_t s_prefix_val;
  __shared__ int s_rem;
  __shared__ int s_cnt_gt;
  __shared__ int s_cnt_eq;

  int emitted_pools = 0;

  if (take_pools > 0 && scores_opt != nullptr && total_pools > 0) {
    const float* sc = scores_opt + static_cast<std::size_t>(t) * total_pools;

    if (take_pools <= kFastSelectMaxPools) {
      if (n_vis <= n_top_pool) {
        for (int p = tid; p < n_vis; p += kBlockSize) {
          s_keys[p] = float_to_ordered_u32(sc[p]);
          s_pools[p] = p;
        }
        __syncthreads();
        emitted_pools = n_vis;
      } else {
        if (tid == 0) {
          s_prefix_val = 0u;
          s_rem = take_pools;
          s_cnt_gt = 0;
          s_cnt_eq = 0;
        }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
          const int shift = 24 - 8 * pass;
          const std::uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
          const std::uint32_t prefix = s_prefix_val;
          s_hist[tid] = 0u;
          __syncthreads();
          for (int p = tid; p < n_vis; p += kBlockSize) {
            const std::uint32_t key = float_to_ordered_u32(sc[p]);
            if ((key & mask) == prefix) {
              atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
          }
          __syncthreads();
          if (tid == 0) {
            int rem = s_rem;
            std::uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
              const int c = static_cast<int>(s_hist[b]);
              if (c >= rem) {
                chosen = static_cast<std::uint32_t>(b);
                break;
              }
              rem -= c;
            }
            s_prefix_val = prefix | (chosen << shift);
            s_rem = rem;
          }
          __syncthreads();
        }

        const std::uint32_t k_th = s_prefix_val;

        // Collect all strictly greater pools in parallel.
        for (int p = tid; p < n_vis; p += kBlockSize) {
          const std::uint32_t key = float_to_ordered_u32(sc[p]);
          if (key > k_th) {
            const int slot = atomicAdd(&s_cnt_gt, 1);
            if (slot < take_pools) {
              s_keys[slot] = key;
              s_pools[slot] = p;
            }
          }
        }
        __syncthreads();

        const int cnt_gt = s_cnt_gt;
        const int need_eq = take_pools - cnt_gt;

        // Collect first need_eq pools with key == k_th in strictly ascending pool index order.
        for (int p0 = 0; p0 < n_vis && s_cnt_eq < need_eq; p0 += kBlockSize) {
          const int p = p0 + tid;
          const bool match = (p < n_vis) && (float_to_ordered_u32(sc[p]) == k_th);
          const unsigned mask = __ballot_sync(0xffffffffu, match);
          const int warp_rank = __popc(mask & ((1u << lane) - 1u));
          if (lane == 0) s_warp_cnt[warp_id] = __popc(mask);
          __syncthreads();
          int warp_off = 0;
          for (int w = 0; w < warp_id; ++w) warp_off += s_warp_cnt[w];
          const int base_eq = s_cnt_eq;
          if (match) {
            const int eq_pos = base_eq + warp_off + warp_rank;
            if (eq_pos < need_eq) {
              s_keys[cnt_gt + eq_pos] = k_th;
              s_pools[cnt_gt + eq_pos] = p;
            }
          }
          __syncthreads();
          if (tid == 0) {
            int chunk_tot = 0;
            for (int w = 0; w < kWarpsPerBlock; ++w) chunk_tot += s_warp_cnt[w];
            s_cnt_eq = base_eq + chunk_tot;
          }
          __syncthreads();
        }
        emitted_pools = take_pools;
      }

      // Bitonic sort s_keys/s_pools[0..pow2-1] by (key desc, pool asc) -> exact serial selection sort order.
      int pow2 = 1;
      while (pow2 < emitted_pools) pow2 <<= 1;
      for (int i = emitted_pools + tid; i < pow2; i += kBlockSize) {
        s_keys[i] = 0u;
        s_pools[i] = 0x7FFFFFFF;
      }
      __syncthreads();

      for (int k = 2; k <= pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
          for (int i = tid; i < pow2; i += kBlockSize) {
            const int ixj = i ^ j;
            if (ixj > i) {
              const std::uint32_t ki = s_keys[i];
              const std::int32_t pi = s_pools[i];
              const std::uint32_t kx = s_keys[ixj];
              const std::int32_t px = s_pools[ixj];
              const bool want_i_first = ((i & k) == 0);
              const bool i_is_before = pool_pair_before(ki, pi, kx, px);
              if (want_i_first ? !i_is_before : i_is_before) {
                s_keys[i] = kx;
                s_pools[i] = px;
                s_keys[ixj] = ki;
                s_pools[ixj] = pi;
              }
            }
          }
          __syncthreads();
        }
      }

      const int total_pool_cells = emitted_pools * kpool;
      for (int i = tid; i < total_pool_cells; i += kBlockSize) {
        const int s_idx = i / kpool;
        const int m = i - s_idx * kpool;
        dst[i] = s_pools[s_idx] * kpool + m;
      }
    } else if (pool_used_scratch_opt != nullptr) {
      // Fallback for unusually large take_pools > 1024: block-parallel argmax loop.
      std::uint8_t* used = pool_used_scratch_opt + static_cast<std::size_t>(t) * total_pools;
      for (int p = tid; p < n_vis; p += kBlockSize) used[p] = 0;
      __syncthreads();

      __shared__ float s_bval[kWarpsPerBlock];
      __shared__ int s_bidx[kWarpsPerBlock];
      for (int s = 0; s < take_pools; ++s) {
        int best_p = -1;
        float best_v = -3.402823466e+38f;
        for (int p = tid; p < n_vis; p += kBlockSize) {
          if (used[p]) continue;
          const float v = sc[p];
          if (best_p < 0 || v > best_v || (v == best_v && p < best_p)) {
            best_p = p;
            best_v = v;
          }
        }
        for (int off = 16; off > 0; off >>= 1) {
          const int op = __shfl_down_sync(0xffffffffu, best_p, off);
          const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
          if (op >= 0 && (best_p < 0 || ov > best_v || (ov == best_v && op < best_p))) {
            best_p = op;
            best_v = ov;
          }
        }
        if (lane == 0) {
          s_bidx[warp_id] = best_p;
          s_bval[warp_id] = best_v;
        }
        __syncthreads();
        if (tid == 0) {
          int gp = -1;
          float gv = -3.402823466e+38f;
          for (int w = 0; w < kWarpsPerBlock; ++w) {
            const int wp = s_bidx[w];
            const float wv = s_bval[w];
            if (wp >= 0 && (gp < 0 || wv > gv || (wv == gv && wp < gp))) {
              gp = wp;
              gv = wv;
            }
          }
          s_bidx[0] = gp;
          if (gp >= 0) {
            used[gp] = 1;
            for (int m = 0; m < kpool; ++m) dst[s * kpool + m] = gp * kpool + m;
          }
        }
        __syncthreads();
        if (s_bidx[0] < 0) break;
        ++emitted_pools;
      }
    }
  }

  const int total_pool_cells = emitted_pools * kpool;
  int tail_cnt = 0;
  if (select_tail) {
    const int tail_start = n_vis * kpool;
    tail_cnt = abs_pos - tail_start + 1;
    for (int i = tid; i < tail_cnt; i += kBlockSize) {
      dst[total_pool_cells + i] = tail_start + i;
    }
  }
  if (tid == 0) {
    cell_counts[t] = total_pool_cells + tail_cnt;
  }
}

__global__ void mla_sparse_attn_kernel(const float* __restrict__ q_abs, const float* __restrict__ c_kv_cache,
                                       const float* __restrict__ wv_b, const std::int32_t* __restrict__ cell_counts,
                                       const std::int32_t* __restrict__ cell_indices,
                                       float* __restrict__ attn_logits_scratch, float* __restrict__ kqv_out, int T,
                                       int nh, int kv_lora, int mla_k, int mla_v, int max_cells) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= nh || t >= T) return;

  const int count = cell_counts[t];
  float* out_th = kqv_out + (static_cast<std::size_t>(t) * nh + h) * mla_v;
  if (count <= 0) {
    for (int v = threadIdx.x; v < mla_v; v += blockDim.x) out_th[v] = 0.0f;
    return;
  }

  extern __shared__ float smem[];
  float* qh_s = smem;
  float* ctx_s = smem + kv_lora;
  __shared__ float warp_max[kWarpsPerBlock];
  __shared__ float warp_sum[kWarpsPerBlock];
  __shared__ float s_max_l;
  __shared__ float s_inv_sum;

  const float* qh = q_abs + (static_cast<std::size_t>(t) * nh + h) * kv_lora;
  for (int r = threadIdx.x; r < kv_lora; r += blockDim.x) qh_s[r] = qh[r];
  __syncthreads();

  const std::int32_t* cells = cell_indices + static_cast<std::size_t>(t) * max_cells;
  float* logits = attn_logits_scratch + (static_cast<std::size_t>(t) * nh + h) * max_cells;
  const float kq_scale = rsqrtf(static_cast<float>(mla_k));

  float local_max = -3.402823466e+38f;
  for (int j = threadIdx.x; j < count; j += blockDim.x) {
    const float* kv = c_kv_cache + static_cast<std::size_t>(cells[j]) * kv_lora;
    float dot = 0.0f;
    for (int r = 0; r < kv_lora; ++r) dot = fmaf(qh_s[r], kv[r], dot);
    const float sc = dot * kq_scale;
    logits[j] = sc;
    if (sc > local_max) local_max = sc;
  }

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  local_max = warp_reduce_max_f32(local_max);
  if (lane == 0) warp_max[warp_id] = local_max;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < kWarpsPerBlock) ? warp_max[lane] : -3.402823466e+38f;
    v = warp_reduce_max_f32(v);
    if (lane == 0) s_max_l = v;
  }
  __syncthreads();
  const float max_l = s_max_l;

  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < count; j += blockDim.x) {
    const float e = expf(logits[j] - max_l);
    logits[j] = e;
    local_sum += e;
  }
  local_sum = warp_reduce_sum_f32(local_sum);
  if (lane == 0) warp_sum[warp_id] = local_sum;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < kWarpsPerBlock) ? warp_sum[lane] : 0.0f;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) s_inv_sum = 1.0f / v;
  }
  __syncthreads();
  const float inv_sum = s_inv_sum;

  for (int r = threadIdx.x; r < kv_lora; r += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < count; ++j) {
      acc = fmaf(logits[j] * inv_sum, c_kv_cache[static_cast<std::size_t>(cells[j]) * kv_lora + r], acc);
    }
    ctx_s[r] = acc;
  }
  __syncthreads();

  for (int v = warp_id; v < mla_v; v += kWarpsPerBlock) {
    const float* wr = wv_b + (static_cast<std::size_t>(h) * mla_v + v) * kv_lora;
    float acc = 0.0f;
    for (int r = lane; r < kv_lora; r += 32) acc = fmaf(wr[r], ctx_s[r], acc);
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) out_th[v] = acc;
  }
}

__global__ void swiglu_clamp_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                    float* __restrict__ out, int n, float limit) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float g = fminf(gate[idx], limit);
  const float u = fminf(fmaxf(up[idx], -limit), limit);
  out[idx] = silu_f32(g) * u;
}

// Warp-per-token FP32 MoE router with exact smallest-index tie-breaking.
__global__ void moe_route_warp_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                      float* __restrict__ probs, float* __restrict__ biased,
                                      std::int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, int T,
                                      int ne, int k_used, bool expert_weights_norm, float expert_weights_scale) {
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (t >= T) return;

  const std::size_t base_off = static_cast<std::size_t>(t) * ne;
  for (int e = lane; e < ne; e += 32) {
    const float p = sigmoid_f32(logits[base_off + e]);
    probs[base_off + e] = p;
    if (biased != nullptr) biased[base_off + e] = p + bias[e];
  }
  __syncwarp();

  std::uint64_t used[8] = {};
  float w_sum = 0.0f;
  for (int i = 0; i < k_used; ++i) {
    int best_e = -1;
    float best_s = -3.402823466e+38f;
    for (int e = lane; e < ne; e += 32) {
      if ((used[e >> 6] >> (e & 63)) & 1ull) continue;
      const float s = probs[base_off + e] + bias[e];
      if (best_e < 0 || s > best_s || (s == best_s && e < best_e)) {
        best_e = e;
        best_s = s;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const int oe = __shfl_down_sync(0xffffffffu, best_e, off);
      const float os = __shfl_down_sync(0xffffffffu, best_s, off);
      if (oe >= 0 && (best_e < 0 || os > best_s || (os == best_s && oe < best_e))) {
        best_e = oe;
        best_s = os;
      }
    }
    const int chosen = __shfl_sync(0xffffffffu, best_e, 0);
    used[chosen >> 6] |= (1ull << (chosen & 63));
    if (lane == 0) {
      topk_ids[static_cast<std::size_t>(t) * k_used + i] = chosen;
      const float raw_w = probs[base_off + chosen];
      topk_weights[static_cast<std::size_t>(t) * k_used + i] = raw_w;
      w_sum += raw_w;
    }
  }

  if (lane == 0) {
    if (expert_weights_norm) {
      const float denom = (w_sum > 6.103515625e-5f) ? w_sum : 6.103515625e-5f;
      const float inv = 1.0f / denom;
      for (int i = 0; i < k_used; ++i) topk_weights[static_cast<std::size_t>(t) * k_used + i] *= inv;
    }
    for (int i = 0; i < k_used; ++i) {
      topk_weights[static_cast<std::size_t>(t) * k_used + i] *= expert_weights_scale;
    }
  }
}

__global__ void moe_gate_up_swiglu_kernel(const float* __restrict__ x, const std::int32_t* __restrict__ topk_ids,
                                          const float* __restrict__ gate_exps, const float* __restrict__ up_exps,
                                          float* __restrict__ expert_hidden, int T, int H, int k_used, int ff_exp,
                                          float limit) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = T * k_used * ff_exp;
  if (warp_id >= total_warps) return;

  const int f = warp_id % ff_exp;
  const int ti = warp_id / ff_exp;
  const int t = ti / k_used;
  const int e = topk_ids[ti];

  const std::size_t row_off = (static_cast<std::size_t>(e) * ff_exp + f) * H;
  const float* wgf = gate_exps + row_off;
  const float* wuf = up_exps + row_off;
  const float* xt = x + static_cast<std::size_t>(t) * H;

  float ag = 0.0f;
  float au = 0.0f;
  for (int i = lane; i < H; i += 32) {
    const float xv = xt[i];
    ag = fmaf(wgf[i], xv, ag);
    au = fmaf(wuf[i], xv, au);
  }
  ag = warp_reduce_sum_f32(ag);
  au = warp_reduce_sum_f32(au);
  if (lane == 0) {
    const float g = fminf(ag, limit);
    const float u = fminf(fmaxf(au, -limit), limit);
    expert_hidden[warp_id] = silu_f32(g) * u;
  }
}

__global__ void moe_down_accum_kernel(const float* __restrict__ expert_hidden,
                                      const std::int32_t* __restrict__ topk_ids,
                                      const float* __restrict__ topk_weights, const float* __restrict__ down_exps,
                                      float* __restrict__ moe_out, int T, int H, int k_used, int ff_exp) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= T * H) return;
  const int t = warp_id / H;
  const int o = warp_id - t * H;

  float total = 0.0f;
  for (int i = 0; i < k_used; ++i) {
    const int ti = t * k_used + i;
    const int e = topk_ids[ti];
    const float* wd = down_exps + (static_cast<std::size_t>(e) * H + o) * ff_exp;
    const float* eh = expert_hidden + static_cast<std::size_t>(ti) * ff_exp;
    float acc = 0.0f;
    for (int f = lane; f < ff_exp; f += 32) acc = fmaf(wd[f], eh[f], acc);
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) total = fmaf(topk_weights[ti], acc, total);
  }
  if (lane == 0) moe_out[warp_id] = total;
}

__global__ void add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) a[idx] += b[idx];
}

}  // namespace

void glm5_cuda_embed_hc_init(const float* emb, const std::int32_t* tokens_dev, float* R_out, int T, int hc, int H,
                             cudaStream_t stream) {
  require_positive("glm5_cuda_embed_hc_init", "T", T);
  require_positive("glm5_cuda_embed_hc_init", "hc", hc);
  require_positive("glm5_cuda_embed_hc_init", "H", H);
  const int total = T * hc * H;
  embed_hc_init_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(emb, tokens_dev, R_out, T, hc,
                                                                                         H);
  check_cuda_launch("glm5_cuda_embed_hc_init");
}

void glm5_cuda_rmsnorm(const float* x, const float* w_opt, float* y, int dim, int n_rows, float eps,
                       cudaStream_t stream) {
  require_positive("glm5_cuda_rmsnorm", "dim", dim);
  require_positive("glm5_cuda_rmsnorm", "n_rows", n_rows);
  rmsnorm_kernel<<<n_rows, kBlockSize, 0, stream>>>(x, w_opt, y, dim, n_rows, eps);
  check_cuda_launch("glm5_cuda_rmsnorm");
}

void glm5_cuda_layernorm(const float* x, const float* w_opt, const float* b_opt, float* y, int dim, int n_rows,
                         float eps, cudaStream_t stream) {
  require_positive("glm5_cuda_layernorm", "dim", dim);
  require_positive("glm5_cuda_layernorm", "n_rows", n_rows);
  layernorm_kernel<<<n_rows, kBlockSize, 0, stream>>>(x, w_opt, b_opt, y, dim, n_rows, eps);
  check_cuda_launch("glm5_cuda_layernorm");
}

void glm5_cuda_linear_f32(const float* w_out_in, const float* x_t_in, float* y_t_out, int T, int out_dim, int in_dim,
                          cudaStream_t stream) {
  require_positive("glm5_cuda_linear_f32", "T", T);
  require_positive("glm5_cuda_linear_f32", "out_dim", out_dim);
  require_positive("glm5_cuda_linear_f32", "in_dim", in_dim);
  const unsigned gx = static_cast<unsigned>((out_dim + kWarpsPerBlock - 1) / kWarpsPerBlock);
  if (T == 1) {
    linear_f32_smem_tiled_kernel<1><<<dim3(gx, 1u), kBlockSize, 0, stream>>>(w_out_in, x_t_in, y_t_out, T, out_dim,
                                                                             in_dim);
  } else if (T <= 4) {
    linear_f32_smem_tiled_kernel<4>
        <<<dim3(gx, static_cast<unsigned>((T + 3) / 4)), kBlockSize, 0, stream>>>(w_out_in, x_t_in, y_t_out, T, out_dim,
                                                                                  in_dim);
  } else if (T <= 8) {
    linear_f32_smem_tiled_kernel<8>
        <<<dim3(gx, static_cast<unsigned>((T + 7) / 8)), kBlockSize, 0, stream>>>(w_out_in, x_t_in, y_t_out, T, out_dim,
                                                                                  in_dim);
  } else {
    linear_f32_smem_tiled_kernel<16>
        <<<dim3(gx, static_cast<unsigned>((T + 15) / 16)), kBlockSize, 0, stream>>>(w_out_in, x_t_in, y_t_out, T,
                                                                                    out_dim, in_dim);
  }
  check_cuda_launch("glm5_cuda_linear_f32");
}

void glm5_cuda_hc_pre_params(const float* mixes, const float* scale, const float* base, float* pre, float* post,
                             float* comb, int T, int hc, int sinkhorn_iters, float hc_eps, cudaStream_t stream) {
  require_positive("glm5_cuda_hc_pre_params", "T", T);
  if (hc <= 0 || hc > kMaxHc) {
    throw std::invalid_argument("glm5_cuda_hc_pre_params: hc out of supported range");
  }
  require_positive("glm5_cuda_hc_pre_params", "sinkhorn_iters", sinkhorn_iters);
  hc_pre_params_kernel<<<(T + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      mixes, scale, base, pre, post, comb, T, hc, sinkhorn_iters, hc_eps);
  check_cuda_launch("glm5_cuda_hc_pre_params");
}

void glm5_cuda_hc_mix_input(const float* R, const float* pre, float* mixed, int T, int hc, int H, cudaStream_t stream) {
  require_positive("glm5_cuda_hc_mix_input", "T", T);
  require_positive("glm5_cuda_hc_mix_input", "hc", hc);
  require_positive("glm5_cuda_hc_mix_input", "H", H);
  const int total = T * H;
  hc_mix_input_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(R, pre, mixed, T, hc, H);
  check_cuda_launch("glm5_cuda_hc_mix_input");
}

void glm5_cuda_hc_post(const float* block_out, const float* residual, const float* post, const float* comb,
                       float* R_out, int T, int hc, int H, cudaStream_t stream) {
  require_positive("glm5_cuda_hc_post", "T", T);
  require_positive("glm5_cuda_hc_post", "hc", hc);
  require_positive("glm5_cuda_hc_post", "H", H);
  const int total = T * hc * H;
  hc_post_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(block_out, residual, post, comb,
                                                                                   R_out, T, hc, H);
  check_cuda_launch("glm5_cuda_hc_post");
}

void glm5_cuda_hc_head_mean(const float* R, float* head_out, int T, int hc, int H, cudaStream_t stream) {
  require_positive("glm5_cuda_hc_head_mean", "T", T);
  require_positive("glm5_cuda_hc_head_mean", "hc", hc);
  require_positive("glm5_cuda_hc_head_mean", "H", H);
  const int total = T * H;
  hc_head_mean_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(R, head_out, T, hc, H);
  check_cuda_launch("glm5_cuda_hc_head_mean");
}

void glm5_cuda_conv1d_silu_stateful(const float* x_proj, const float* conv_w, float* conv_state, float* out, int T,
                                    int d_inner, int d_conv, cudaStream_t stream) {
  require_positive("glm5_cuda_conv1d_silu_stateful", "T", T);
  require_positive("glm5_cuda_conv1d_silu_stateful", "d_inner", d_inner);
  if (d_conv <= 0 || d_conv > kMaxConv) {
    throw std::invalid_argument("glm5_cuda_conv1d_silu_stateful: d_conv out of supported range");
  }
  conv1d_silu_stateful_kernel<<<(d_inner + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      x_proj, conv_w, conv_state, out, T, d_inner, d_conv);
  check_cuda_launch("glm5_cuda_conv1d_silu_stateful");
}

void glm5_cuda_kda_g1(const float* g1_raw, const float* dt_bias, const float* ssm_a, float* g1_out, int T, int nh,
                      int dk, float gate_lower_bound, cudaStream_t stream) {
  require_positive("glm5_cuda_kda_g1", "T", T);
  require_positive("glm5_cuda_kda_g1", "nh", nh);
  require_positive("glm5_cuda_kda_g1", "dk", dk);
  const int total = T * nh * dk;
  kda_g1_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(g1_raw, dt_bias, ssm_a, g1_out, T, nh,
                                                                                  dk, gate_lower_bound);
  check_cuda_launch("glm5_cuda_kda_g1");
}

void glm5_cuda_sigmoid_inplace(float* x, int n, cudaStream_t stream) {
  require_positive("glm5_cuda_sigmoid_inplace", "n", n);
  sigmoid_inplace_kernel<<<(n + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(x, n);
  check_cuda_launch("glm5_cuda_sigmoid_inplace");
}

void glm5_cuda_l2norm_rows_inplace(float* x, int dim, int n_rows, float eps, cudaStream_t stream) {
  require_positive("glm5_cuda_l2norm_rows_inplace", "dim", dim);
  require_positive("glm5_cuda_l2norm_rows_inplace", "n_rows", n_rows);
  l2norm_rows_inplace_kernel<<<n_rows, kBlockSize, 0, stream>>>(x, dim, n_rows, eps);
  check_cuda_launch("glm5_cuda_l2norm_rows_inplace");
}

void glm5_cuda_kda_scan_stateful(const float* q, const float* k, const float* v, const float* g1, const float* beta,
                                 float* S_state, float* o_out, int T, int nh, int dk, cudaStream_t stream) {
  require_positive("glm5_cuda_kda_scan_stateful", "T", T);
  require_positive("glm5_cuda_kda_scan_stateful", "nh", nh);
  require_positive("glm5_cuda_kda_scan_stateful", "dk", dk);
  if (dk <= 32) {
    kda_scan_stateful_reg_kernel<32><<<nh, dk, 0, stream>>>(q, k, v, g1, beta, S_state, o_out, T, nh, dk);
  } else if (dk <= 64) {
    kda_scan_stateful_reg_kernel<64><<<nh, dk, 0, stream>>>(q, k, v, g1, beta, S_state, o_out, T, nh, dk);
  } else if (dk <= 128) {
    kda_scan_stateful_reg_kernel<128><<<nh, dk, 0, stream>>>(q, k, v, g1, beta, S_state, o_out, T, nh, dk);
  } else {
    const int threads = (dk < kBlockSize) ? dk : kBlockSize;
    const std::size_t smem_bytes = static_cast<std::size_t>(3 * dk) * sizeof(float);
    kda_scan_stateful_generic_kernel<<<nh, threads, smem_bytes, stream>>>(q, k, v, g1, beta, S_state, o_out, T, nh, dk);
  }
  check_cuda_launch("glm5_cuda_kda_scan_stateful");
}

void glm5_cuda_mul_sigmoid_inplace(float* x, const float* g, int n, cudaStream_t stream) {
  require_positive("glm5_cuda_mul_sigmoid_inplace", "n", n);
  mul_sigmoid_inplace_kernel<<<(n + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(x, g, n);
  check_cuda_launch("glm5_cuda_mul_sigmoid_inplace");
}

void glm5_cuda_mla_absorb_q(const float* wk_b, const float* q, float* q_abs, int T, int nh, int kv_lora, int mla_k,
                            cudaStream_t stream) {
  require_positive("glm5_cuda_mla_absorb_q", "T", T);
  require_positive("glm5_cuda_mla_absorb_q", "nh", nh);
  require_positive("glm5_cuda_mla_absorb_q", "kv_lora", kv_lora);
  require_positive("glm5_cuda_mla_absorb_q", "mla_k", mla_k);
  const int total_warps = T * nh * kv_lora;
  mla_absorb_q_kernel<<<(total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock, kBlockSize, 0, stream>>>(
      wk_b, q, q_abs, T, nh, kv_lora, mla_k);
  check_cuda_launch("glm5_cuda_mla_absorb_q");
}

void glm5_cuda_dsa_append_cache(const float* kv_cmpr, const float* ik, const float* ig, float* c_kv_cache,
                                float* ik_cache, float* ig_cache, int pos0, int T, int kv_lora, int idx_d,
                                cudaStream_t stream) {
  if (pos0 < 0) throw std::invalid_argument("glm5_cuda_dsa_append_cache: pos0 < 0");
  require_positive("glm5_cuda_dsa_append_cache", "T", T);
  require_positive("glm5_cuda_dsa_append_cache", "kv_lora", kv_lora);
  require_positive("glm5_cuda_dsa_append_cache", "idx_d", idx_d);
  const int total = T * std::max(kv_lora, idx_d);
  dsa_append_cache_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      kv_cmpr, ik, ig, c_kv_cache, ik_cache, ig_cache, pos0, T, kv_lora, idx_d);
  check_cuda_launch("glm5_cuda_dsa_append_cache");
}

void glm5_cuda_dsa_pool_keys(const float* ik_cache, const float* ig_cache, const float* ape, float* pooled_k_cache,
                             int first_pool, int n_new_pools, int kpool, int idx_d, cudaStream_t stream) {
  if (n_new_pools <= 0) return;
  if (first_pool < 0) throw std::invalid_argument("glm5_cuda_dsa_pool_keys: first_pool < 0");
  if (kpool <= 0 || kpool > kMaxKpool) {
    throw std::invalid_argument("glm5_cuda_dsa_pool_keys: kpool out of supported range");
  }
  require_positive("glm5_cuda_dsa_pool_keys", "idx_d", idx_d);
  const int total = n_new_pools * idx_d;
  dsa_pool_keys_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      ik_cache, ig_cache, ape, pooled_k_cache, first_pool, n_new_pools, kpool, idx_d);
  check_cuda_launch("glm5_cuda_dsa_pool_keys");
}

void glm5_cuda_dsa_score_pools(const float* iq, const float* pooled_k_cache, const float* weights, float* scores, int T,
                               int total_pools, int idx_h, int idx_d, cudaStream_t stream) {
  if (total_pools <= 0) return;
  require_positive("glm5_cuda_dsa_score_pools", "T", T);
  require_positive("glm5_cuda_dsa_score_pools", "idx_h", idx_h);
  require_positive("glm5_cuda_dsa_score_pools", "idx_d", idx_d);
  const dim3 grid(static_cast<unsigned>((total_pools + 31) / 32), static_cast<unsigned>((T + 7) / 8));
  dsa_score_pools_tiled_kernel<<<grid, kBlockSize, 0, stream>>>(iq, pooled_k_cache, weights, scores, T, total_pools,
                                                                idx_h, idx_d);
  check_cuda_launch("glm5_cuda_dsa_score_pools");
}

void glm5_cuda_dsa_scale_weights(float* weights, int n, float scale, cudaStream_t stream) {
  require_positive("glm5_cuda_dsa_scale_weights", "n", n);
  dsa_scale_weights_kernel<<<(n + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(weights, n, scale);
  check_cuda_launch("glm5_cuda_dsa_scale_weights");
}

void glm5_cuda_dsa_select_cells(const float* scores_opt, std::uint8_t* pool_used_scratch_opt,
                                std::int32_t* cell_counts, std::int32_t* cell_indices, int pos0, int T,
                                int total_pools, int kpool, int idx_top_k, bool select_tail, int max_cells,
                                cudaStream_t stream) {
  if (pos0 < 0 || total_pools < 0) {
    throw std::invalid_argument("glm5_cuda_dsa_select_cells: pos0 and total_pools must be non-negative");
  }
  require_positive("glm5_cuda_dsa_select_cells", "T", T);
  require_positive("glm5_cuda_dsa_select_cells", "kpool", kpool);
  require_positive("glm5_cuda_dsa_select_cells", "idx_top_k", idx_top_k);
  require_positive("glm5_cuda_dsa_select_cells", "max_cells", max_cells);
  dsa_select_cells_parallel_kernel<<<T, kBlockSize, 0, stream>>>(
      scores_opt, pool_used_scratch_opt, cell_counts, cell_indices, pos0, T, total_pools, kpool, idx_top_k,
      select_tail, max_cells);
  check_cuda_launch("glm5_cuda_dsa_select_cells");
}

void glm5_cuda_mla_sparse_attn(const float* q_abs, const float* c_kv_cache, const float* wv_b,
                               const std::int32_t* cell_counts, const std::int32_t* cell_indices,
                               float* attn_logits_scratch, float* kqv_out, int T, int nh, int kv_lora, int mla_k,
                               int mla_v, int max_cells, cudaStream_t stream) {
  require_positive("glm5_cuda_mla_sparse_attn", "T", T);
  require_positive("glm5_cuda_mla_sparse_attn", "nh", nh);
  require_positive("glm5_cuda_mla_sparse_attn", "kv_lora", kv_lora);
  require_positive("glm5_cuda_mla_sparse_attn", "mla_k", mla_k);
  require_positive("glm5_cuda_mla_sparse_attn", "mla_v", mla_v);
  require_positive("glm5_cuda_mla_sparse_attn", "max_cells", max_cells);
  const dim3 grid(static_cast<unsigned>(nh), static_cast<unsigned>(T));
  const std::size_t smem_bytes = static_cast<std::size_t>(2 * kv_lora) * sizeof(float);
  mla_sparse_attn_kernel<<<grid, kBlockSize, smem_bytes, stream>>>(
      q_abs, c_kv_cache, wv_b, cell_counts, cell_indices, attn_logits_scratch, kqv_out, T, nh, kv_lora, mla_k, mla_v,
      max_cells);
  check_cuda_launch("glm5_cuda_mla_sparse_attn");
}

void glm5_cuda_swiglu_clamp(const float* gate, const float* up, float* out, int n, float limit, cudaStream_t stream) {
  require_positive("glm5_cuda_swiglu_clamp", "n", n);
  swiglu_clamp_kernel<<<(n + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(gate, up, out, n, limit);
  check_cuda_launch("glm5_cuda_swiglu_clamp");
}

void glm5_cuda_moe_route(const float* logits, const float* bias, float* probs, float* biased, std::int32_t* topk_ids,
                         float* topk_weights, int T, int ne, int k_used, bool expert_weights_norm,
                         float expert_weights_scale, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_route", "T", T);
  if (ne <= 0 || ne > kMaxExperts) {
    throw std::invalid_argument("glm5_cuda_moe_route: n_expert out of supported range");
  }
  if (k_used <= 0 || k_used > ne) {
    throw std::invalid_argument("glm5_cuda_moe_route: k_used out of supported range");
  }
  moe_route_warp_kernel<<<(T + kWarpsPerBlock - 1) / kWarpsPerBlock, kBlockSize, 0, stream>>>(
      logits, bias, probs, biased, topk_ids, topk_weights, T, ne, k_used, expert_weights_norm, expert_weights_scale);
  check_cuda_launch("glm5_cuda_moe_route");
}

void glm5_cuda_moe_gate_up_swiglu(const float* x, const std::int32_t* topk_ids, const float* gate_exps,
                                  const float* up_exps, float* expert_hidden, int T, int H, int k_used, int ff_exp,
                                  float limit, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_gate_up_swiglu", "T", T);
  require_positive("glm5_cuda_moe_gate_up_swiglu", "H", H);
  require_positive("glm5_cuda_moe_gate_up_swiglu", "k_used", k_used);
  require_positive("glm5_cuda_moe_gate_up_swiglu", "ff_exp", ff_exp);
  const int total_warps = T * k_used * ff_exp;
  moe_gate_up_swiglu_kernel<<<(total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock, kBlockSize, 0, stream>>>(
      x, topk_ids, gate_exps, up_exps, expert_hidden, T, H, k_used, ff_exp, limit);
  check_cuda_launch("glm5_cuda_moe_gate_up_swiglu");
}

void glm5_cuda_moe_down_accum(const float* expert_hidden, const std::int32_t* topk_ids, const float* topk_weights,
                              const float* down_exps, float* moe_out, int T, int H, int k_used, int ff_exp,
                              cudaStream_t stream) {
  require_positive("glm5_cuda_moe_down_accum", "T", T);
  require_positive("glm5_cuda_moe_down_accum", "H", H);
  require_positive("glm5_cuda_moe_down_accum", "k_used", k_used);
  require_positive("glm5_cuda_moe_down_accum", "ff_exp", ff_exp);
  const int total_warps = T * H;
  moe_down_accum_kernel<<<(total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock, kBlockSize, 0, stream>>>(
      expert_hidden, topk_ids, topk_weights, down_exps, moe_out, T, H, k_used, ff_exp);
  check_cuda_launch("glm5_cuda_moe_down_accum");
}

void glm5_cuda_add_inplace(float* a, const float* b, int n, cudaStream_t stream) {
  require_positive("glm5_cuda_add_inplace", "n", n);
  add_inplace_kernel<<<(n + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(a, b, n);
  check_cuda_launch("glm5_cuda_add_inplace");
}

}  // namespace ingine::glm5
