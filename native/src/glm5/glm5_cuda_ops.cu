#include "glm5/glm5_cuda_ops.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {
namespace {

constexpr int kBlockSize = 256;
constexpr int kMaxHc = 16;
constexpr int kMaxConv = 16;
constexpr int kMaxKpool = 16;
constexpr int kMaxExperts = 512;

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

__device__ __forceinline__ double sigmoid_f64(double x) { return 1.0 / (1.0 + exp(-x)); }

__device__ __forceinline__ float silu_f64_cast(double x) {
  return static_cast<float>(x * sigmoid_f64(x));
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

  __shared__ double sdata[kBlockSize];
  double ss = 0.0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const double v = static_cast<double>(xr[i]);
    ss += v * v;
  }
  sdata[threadIdx.x] = ss;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
    __syncthreads();
  }
  const double inv = rsqrt(sdata[0] / static_cast<double>(dim) + static_cast<double>(eps));
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float scaled = static_cast<float>(static_cast<double>(xr[i]) * inv);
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

  __shared__ double sdata[kBlockSize];
  double sum = 0.0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += static_cast<double>(xr[i]);
  sdata[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
    __syncthreads();
  }
  const double mu = sdata[0] / static_cast<double>(dim);

  double var = 0.0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const double d = static_cast<double>(xr[i]) - mu;
    var += d * d;
  }
  sdata[threadIdx.x] = var;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
    __syncthreads();
  }
  const double inv = rsqrt(sdata[0] / static_cast<double>(dim) + static_cast<double>(eps));
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = static_cast<float>((static_cast<double>(xr[i]) - mu) * inv);
    if (w_opt != nullptr) v *= w_opt[i];
    if (b_opt != nullptr) v += b_opt[i];
    yr[i] = v;
  }
}

__global__ void linear_f32_warp_kernel(const float* __restrict__ w_out_in, const float* __restrict__ x_t_in,
                                       float* __restrict__ y_t_out, int T, int out_dim, int in_dim) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = T * out_dim;
  if (warp_id >= total_warps) return;
  const int t = warp_id / out_dim;
  const int o = warp_id - t * out_dim;

  const float* wo = w_out_in + static_cast<std::size_t>(o) * static_cast<std::size_t>(in_dim);
  const float* xt = x_t_in + static_cast<std::size_t>(t) * static_cast<std::size_t>(in_dim);

  float acc = 0.0f;
  for (int i = lane; i < in_dim; i += 32) {
    acc = fmaf(wo[i], xt[i], acc);
  }
  acc = warp_reduce_sum_f32(acc);
  if (lane == 0) y_t_out[warp_id] = acc;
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
    pre[t * hc + s] = static_cast<float>(sigmoid_f64(static_cast<double>(mt[s] * s0 + base[s]))) + hc_eps;
  }
  for (int d = 0; d < hc; ++d) {
    post[t * hc + d] = 2.0f * static_cast<float>(sigmoid_f64(static_cast<double>(mt[hc + d] * s1 + base[hc + d])));
  }

  float c[kMaxHc * kMaxHc];
  for (int i = 0; i < hc * hc; ++i) {
    c[i] = mt[2 * hc + i] * s2 + base[2 * hc + i];
  }

  for (int s = 0; s < hc; ++s) {
    double max_v = c[0 + hc * s];
    for (int d = 1; d < hc; ++d) {
      const double v = static_cast<double>(c[d + hc * s]);
      if (v > max_v) max_v = v;
    }
    double e[kMaxHc];
    double sum = 0.0;
    for (int d = 0; d < hc; ++d) {
      e[d] = exp(static_cast<double>(c[d + hc * s]) - max_v);
      sum += e[d];
    }
    for (int d = 0; d < hc; ++d) {
      c[d + hc * s] = static_cast<float>(e[d] / sum) + hc_eps;
    }
  }

  auto norm_dst = [&] {
    for (int d = 0; d < hc; ++d) {
      float sum = 0.0f;
      for (int s = 0; s < hc; ++s) sum += c[d + hc * s];
      const float denom = sum + hc_eps;
      for (int s = 0; s < hc; ++s) c[d + hc * s] /= denom;
    }
  };
  auto norm_src = [&] {
    for (int s = 0; s < hc; ++s) {
      float sum = 0.0f;
      for (int d = 0; d < hc; ++d) sum += c[d + hc * s];
      const float denom = sum + hc_eps;
      for (int d = 0; d < hc; ++d) c[d + hc * s] /= denom;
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
    acc += R[(static_cast<std::size_t>(t) * hc + s) * H + e] * pre[t * hc + s];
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
    acc += ct[d + hc * s] * residual[(static_cast<std::size_t>(t) * hc + s) * H + e];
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
    double acc = 0.0;
    for (int tap = 0; tap < hist; ++tap) acc += static_cast<double>(w[tap]) * static_cast<double>(ring[tap]);
    acc += static_cast<double>(w[hist]) * static_cast<double>(cur);
    const float y = static_cast<float>(acc);
    out[static_cast<std::size_t>(t) * d_inner + c] = silu_f64_cast(static_cast<double>(y));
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
  const double pre =
      -(static_cast<double>(g1_raw[idx]) + static_cast<double>(dt_bias[col])) * static_cast<double>(ssm_a[h]);
  g1_out[idx] = gate_lower_bound * static_cast<float>(sigmoid_f64(pre));
}

__global__ void sigmoid_inplace_kernel(float* __restrict__ x, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] = static_cast<float>(sigmoid_f64(static_cast<double>(x[idx])));
}

__global__ void l2norm_rows_inplace_kernel(float* __restrict__ x, int dim, int n_rows, float eps) {
  const int row = blockIdx.x;
  if (row >= n_rows) return;
  float* xr = x + static_cast<std::size_t>(row) * dim;

  __shared__ double sdata[kBlockSize];
  double ss = 0.0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const double v = static_cast<double>(xr[i]);
    ss += v * v;
  }
  sdata[threadIdx.x] = ss;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
    __syncthreads();
  }
  const double inv = rsqrt(sdata[0] + static_cast<double>(eps));
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    xr[i] = static_cast<float>(static_cast<double>(xr[i]) * inv);
  }
}

__global__ void kda_scan_stateful_kernel(const float* __restrict__ q, const float* __restrict__ k,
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
  const double scale = 1.0 / sqrt(static_cast<double>(dk));

  for (int t = 0; t < T; ++t) {
    const std::size_t row_off = (static_cast<std::size_t>(t) * nh + h) * dk;
    for (int i = threadIdx.x; i < dk; i += blockDim.x) {
      q_s[i] = q[row_off + i];
      k_s[i] = k[row_off + i];
      decay_s[i] = static_cast<float>(exp(static_cast<double>(g1[row_off + i])));
    }
    const double bt = static_cast<double>(beta[static_cast<std::size_t>(t) * nh + h]);
    __syncthreads();

    for (int j = threadIdx.x; j < dk; j += blockDim.x) {
      double dot_k = 0.0;
      for (int i = 0; i < dk; ++i) {
        const float s_dec = static_cast<float>(static_cast<double>(Sh[i * dk + j]) * static_cast<double>(decay_s[i]));
        Sh[i * dk + j] = s_dec;
        dot_k += static_cast<double>(s_dec) * static_cast<double>(k_s[i]);
      }
      const double delta = (static_cast<double>(v[row_off + j]) - dot_k) * bt;
      double dot_q = 0.0;
      for (int i = 0; i < dk; ++i) {
        const float s_new = static_cast<float>(static_cast<double>(Sh[i * dk + j]) + static_cast<double>(k_s[i]) * delta);
        Sh[i * dk + j] = s_new;
        dot_q += static_cast<double>(s_new) * static_cast<double>(q_s[i]);
      }
      o_out[row_off + j] = static_cast<float>(dot_q * scale);
    }
    __syncthreads();
  }
}

__global__ void mul_sigmoid_inplace_kernel(float* __restrict__ x, const float* __restrict__ g, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] *= static_cast<float>(sigmoid_f64(static_cast<double>(g[idx])));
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

  double logits[kMaxKpool];
  double max_v = -1.0e300;
  for (int m = 0; m < kpool; ++m) {
    const int tok = pool * kpool + m;
    const double z = static_cast<double>(ig_cache[static_cast<std::size_t>(tok) * idx_d + d]) +
                     static_cast<double>(ape[static_cast<std::size_t>(m) * idx_d + d]);
    logits[m] = z;
    if (z > max_v) max_v = z;
  }
  double sum_e = 0.0;
  for (int m = 0; m < kpool; ++m) {
    logits[m] = exp(logits[m] - max_v);
    sum_e += logits[m];
  }
  double avg = 0.0;
  for (int m = 0; m < kpool; ++m) {
    const int tok = pool * kpool + m;
    avg += static_cast<double>(ik_cache[static_cast<std::size_t>(tok) * idx_d + d]) * (logits[m] / sum_e);
  }
  pooled_k_cache[static_cast<std::size_t>(pool) * idx_d + d] = static_cast<float>(avg);
}

__global__ void dsa_score_pools_kernel(const float* __restrict__ iq, const float* __restrict__ pooled_k_cache,
                                       const float* __restrict__ weights, float* __restrict__ scores, int T,
                                       int total_pools, int idx_h, int idx_d) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * total_pools;
  if (idx >= total) return;
  const int t = idx / total_pools;
  const int pool = idx - t * total_pools;

  const float* pk = pooled_k_cache + static_cast<std::size_t>(pool) * idx_d;
  double total_score = 0.0;
  for (int h = 0; h < idx_h; ++h) {
    const float* qh = iq + (static_cast<std::size_t>(t) * idx_h + h) * idx_d;
    double dot = 0.0;
    for (int d = 0; d < idx_d; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(pk[d]);
    if (dot > 0.0) {
      total_score += dot * static_cast<double>(weights[static_cast<std::size_t>(t) * idx_h + h]);
    }
  }
  scores[idx] = static_cast<float>(total_score);
}

__global__ void dsa_scale_weights_kernel(float* __restrict__ weights, int n, float scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) weights[idx] *= scale;
}

__global__ void dsa_select_cells_kernel(const float* __restrict__ scores_opt,
                                        std::uint8_t* __restrict__ pool_used_scratch_opt,
                                        std::int32_t* __restrict__ cell_counts, std::int32_t* __restrict__ cell_indices,
                                        int pos0, int T, int total_pools, int kpool, int idx_top_k, bool select_tail,
                                        int max_cells) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;

  const int abs_pos = pos0 + t;
  const int n_vis = (abs_pos + 1) / kpool;
  const int n_top_pool = idx_top_k / kpool;
  const int take_pools = (n_vis < n_top_pool) ? n_vis : n_top_pool;

  std::int32_t* dst = cell_indices + static_cast<std::size_t>(t) * max_cells;
  int count = 0;

  if (take_pools > 0 && scores_opt != nullptr && pool_used_scratch_opt != nullptr && total_pools > 0) {
    const float* sc = scores_opt + static_cast<std::size_t>(t) * total_pools;
    std::uint8_t* used = pool_used_scratch_opt + static_cast<std::size_t>(t) * total_pools;
    for (int p = 0; p < n_vis; ++p) used[p] = 0;
    for (int s = 0; s < take_pools; ++s) {
      int best_p = -1;
      float best_v = -1.0f;
      for (int p = 0; p < n_vis; ++p) {
        if (used[p]) continue;
        if (best_p < 0 || sc[p] > best_v) {
          best_p = p;
          best_v = sc[p];
        }
      }
      if (best_p < 0) break;
      used[best_p] = 1;
      for (int m = 0; m < kpool; ++m) dst[count++] = best_p * kpool + m;
    }
  }

  if (select_tail) {
    for (int c = n_vis * kpool; c <= abs_pos; ++c) dst[count++] = c;
  }
  cell_counts[t] = count;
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

  extern __shared__ float ctx_s[];
  __shared__ double sdata[kBlockSize];

  const float* qh = q_abs + (static_cast<std::size_t>(t) * nh + h) * kv_lora;
  const std::int32_t* cells = cell_indices + static_cast<std::size_t>(t) * max_cells;
  float* logits = attn_logits_scratch + (static_cast<std::size_t>(t) * nh + h) * max_cells;
  const double kq_scale = 1.0 / static_cast<double>(sqrtf(static_cast<float>(mla_k)));

  double local_max = -1.0e300;
  for (int j = threadIdx.x; j < count; j += blockDim.x) {
    const float* kv = c_kv_cache + static_cast<std::size_t>(cells[j]) * kv_lora;
    double dot = 0.0;
    for (int r = 0; r < kv_lora; ++r) dot += static_cast<double>(qh[r]) * static_cast<double>(kv[r]);
    const double sc = dot * kq_scale;
    logits[j] = static_cast<float>(sc);
    if (sc > local_max) local_max = sc;
  }
  sdata[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride && sdata[threadIdx.x + stride] > sdata[threadIdx.x]) {
      sdata[threadIdx.x] = sdata[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const double max_l = sdata[0];

  double local_sum = 0.0;
  for (int j = threadIdx.x; j < count; j += blockDim.x) {
    const double e = exp(static_cast<double>(logits[j]) - max_l);
    logits[j] = static_cast<float>(e);
    local_sum += e;
  }
  sdata[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
    __syncthreads();
  }
  const double sum_e = sdata[0];

  for (int r = threadIdx.x; r < kv_lora; r += blockDim.x) {
    double acc = 0.0;
    for (int j = 0; j < count; ++j) {
      const double prob = static_cast<double>(logits[j]) / sum_e;
      acc += prob * static_cast<double>(c_kv_cache[static_cast<std::size_t>(cells[j]) * kv_lora + r]);
    }
    ctx_s[r] = static_cast<float>(acc);
  }
  __syncthreads();

  for (int v = threadIdx.x; v < mla_v; v += blockDim.x) {
    const float* wr = wv_b + (static_cast<std::size_t>(h) * mla_v + v) * kv_lora;
    double acc = 0.0;
    for (int r = 0; r < kv_lora; ++r) acc += static_cast<double>(wr[r]) * static_cast<double>(ctx_s[r]);
    out_th[v] = static_cast<float>(acc);
  }
}

__global__ void swiglu_clamp_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                    float* __restrict__ out, int n, float limit) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float g = fminf(gate[idx], limit);
  const float u = fminf(fmaxf(up[idx], -limit), limit);
  out[idx] = silu_f64_cast(static_cast<double>(g)) * u;
}

__global__ void moe_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                 float* __restrict__ probs, float* __restrict__ biased,
                                 std::int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, int T, int ne,
                                 int k_used, bool expert_weights_norm, float expert_weights_scale) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;

  const std::size_t base_off = static_cast<std::size_t>(t) * ne;
  for (int e = 0; e < ne; ++e) {
    const float p = static_cast<float>(sigmoid_f64(static_cast<double>(logits[base_off + e])));
    probs[base_off + e] = p;
    if (biased != nullptr) biased[base_off + e] = p + bias[e];
  }

  std::uint64_t used[8] = {};
  double w_sum = 0.0;
  for (int i = 0; i < k_used; ++i) {
    int best_e = -1;
    float best_s = 0.0f;
    for (int e = 0; e < ne; ++e) {
      if ((used[e >> 6] >> (e & 63)) & 1ull) continue;
      const float s = probs[base_off + e] + bias[e];
      if (best_e < 0 || s > best_s) {
        best_e = e;
        best_s = s;
      }
    }
    used[best_e >> 6] |= (1ull << (best_e & 63));
    topk_ids[static_cast<std::size_t>(t) * k_used + i] = best_e;
    const float raw_w = probs[base_off + best_e];
    topk_weights[static_cast<std::size_t>(t) * k_used + i] = raw_w;
    w_sum += static_cast<double>(raw_w);
  }

  if (expert_weights_norm) {
    const double d_denom = (w_sum > 6.103515625e-5) ? w_sum : 6.103515625e-5;
    const float denom = static_cast<float>(d_denom);
    for (int i = 0; i < k_used; ++i) topk_weights[static_cast<std::size_t>(t) * k_used + i] /= denom;
  }
  for (int i = 0; i < k_used; ++i) {
    topk_weights[static_cast<std::size_t>(t) * k_used + i] *= expert_weights_scale;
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
  for (int j = lane; j < H; j += 32) {
    const float xj = xt[j];
    ag = fmaf(wgf[j], xj, ag);
    au = fmaf(wuf[j], xj, au);
  }
  ag = warp_reduce_sum_f32(ag);
  au = warp_reduce_sum_f32(au);
  if (lane == 0) {
    const float g = fminf(ag, limit);
    const float u = fminf(fmaxf(au, -limit), limit);
    expert_hidden[warp_id] = silu_f64_cast(static_cast<double>(g)) * u;
  }
}

__global__ void moe_down_accum_kernel(const float* __restrict__ expert_hidden,
                                      const std::int32_t* __restrict__ topk_ids,
                                      const float* __restrict__ topk_weights, const float* __restrict__ down_exps,
                                      float* __restrict__ moe_out, int T, int H, int k_used, int ff_exp) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = T * H;
  if (warp_id >= total_warps) return;

  const int t = warp_id / H;
  const int o = warp_id - t * H;

  double total = 0.0;
  for (int i = 0; i < k_used; ++i) {
    const int ti = t * k_used + i;
    const int e = topk_ids[ti];
    const float* wdo = down_exps + (static_cast<std::size_t>(e) * H + o) * ff_exp;
    const float* eh = expert_hidden + static_cast<std::size_t>(ti) * ff_exp;
    float ad = 0.0f;
    for (int f = lane; f < ff_exp; f += 32) ad = fmaf(wdo[f], eh[f], ad);
    ad = warp_reduce_sum_f32(ad);
    if (lane == 0) total += static_cast<double>(topk_weights[ti]) * static_cast<double>(ad);
  }
  if (lane == 0) moe_out[warp_id] = static_cast<float>(total);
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
  const int total_warps = T * out_dim;
  const int grid = (total_warps + 7) / 8;
  linear_f32_warp_kernel<<<grid, kBlockSize, 0, stream>>>(w_out_in, x_t_in, y_t_out, T, out_dim, in_dim);
  check_cuda_launch("glm5_cuda_linear_f32");
}

void glm5_cuda_hc_pre_params(const float* mixes, const float* scale, const float* base, float* pre, float* post,
                             float* comb, int T, int hc, int sinkhorn_iters, float hc_eps, cudaStream_t stream) {
  require_positive("glm5_cuda_hc_pre_params", "T", T);
  require_positive("glm5_cuda_hc_pre_params", "sinkhorn_iters", sinkhorn_iters);
  if (hc <= 0 || hc > kMaxHc) throw std::invalid_argument("glm5_cuda_hc_pre_params: hc out of [1, 16]");
  hc_pre_params_kernel<<<(T + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(mixes, scale, base, pre, post,
                                                                                     comb, T, hc, sinkhorn_iters, hc_eps);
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
  if (d_conv < 2 || d_conv > kMaxConv) {
    throw std::invalid_argument("glm5_cuda_conv1d_silu_stateful: d_conv out of [2, 16]");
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
  const int block = (dk < kBlockSize) ? dk : kBlockSize;
  const std::size_t smem_bytes = static_cast<std::size_t>(3 * dk) * sizeof(float);
  kda_scan_stateful_kernel<<<nh, block, smem_bytes, stream>>>(q, k, v, g1, beta, S_state, o_out, T, nh, dk);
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
  mla_absorb_q_kernel<<<(total_warps + 7) / 8, kBlockSize, 0, stream>>>(wk_b, q, q_abs, T, nh, kv_lora, mla_k);
  check_cuda_launch("glm5_cuda_mla_absorb_q");
}

void glm5_cuda_dsa_append_cache(const float* kv_cmpr, const float* ik, const float* ig, float* c_kv_cache,
                                float* ik_cache, float* ig_cache, int pos0, int T, int kv_lora, int idx_d,
                                cudaStream_t stream) {
  if (pos0 < 0) throw std::invalid_argument("glm5_cuda_dsa_append_cache: pos0 must be non-negative");
  require_positive("glm5_cuda_dsa_append_cache", "T", T);
  require_positive("glm5_cuda_dsa_append_cache", "kv_lora", kv_lora);
  require_positive("glm5_cuda_dsa_append_cache", "idx_d", idx_d);
  const int total = T * ((kv_lora > idx_d) ? kv_lora : idx_d);
  dsa_append_cache_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      kv_cmpr, ik, ig, c_kv_cache, ik_cache, ig_cache, pos0, T, kv_lora, idx_d);
  check_cuda_launch("glm5_cuda_dsa_append_cache");
}

void glm5_cuda_dsa_pool_keys(const float* ik_cache, const float* ig_cache, const float* ape, float* pooled_k_cache,
                             int first_pool, int n_new_pools, int kpool, int idx_d, cudaStream_t stream) {
  if (n_new_pools <= 0) return;
  if (first_pool < 0) throw std::invalid_argument("glm5_cuda_dsa_pool_keys: first_pool must be non-negative");
  if (kpool <= 0 || kpool > kMaxKpool) {
    throw std::invalid_argument("glm5_cuda_dsa_pool_keys: kpool out of [1, 16]");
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
  const int total = T * total_pools;
  dsa_score_pools_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      iq, pooled_k_cache, weights, scores, T, total_pools, idx_h, idx_d);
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
  dsa_select_cells_kernel<<<(T + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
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
  const std::size_t smem_bytes = static_cast<std::size_t>(kv_lora) * sizeof(float);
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
  if (ne <= 0 || ne > kMaxExperts) throw std::invalid_argument("glm5_cuda_moe_route: ne out of [1, 512]");
  if (k_used <= 0 || k_used > ne) throw std::invalid_argument("glm5_cuda_moe_route: k_used out of [1, ne]");
  moe_route_kernel<<<(T + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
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
  moe_gate_up_swiglu_kernel<<<(total_warps + 7) / 8, kBlockSize, 0, stream>>>(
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
  moe_down_accum_kernel<<<(total_warps + 7) / 8, kBlockSize, 0, stream>>>(
      expert_hidden, topk_ids, topk_weights, down_exps, moe_out, T, H, k_used, ff_exp);
  check_cuda_launch("glm5_cuda_moe_down_accum");
}

void glm5_cuda_add_inplace(float* a, const float* b, int n, cudaStream_t stream) {
  require_positive("glm5_cuda_add_inplace", "n", n);
  add_inplace_kernel<<<(n + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(a, b, n);
  check_cuda_launch("glm5_cuda_add_inplace");
}

}  // namespace ingine::glm5
