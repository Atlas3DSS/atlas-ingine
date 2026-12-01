#include "glm5/glm5_cuda_quant.h"

#include "glm5/glm5_cuda_ops.h"
#include "glm5/glm5_quant_tables.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {
namespace {

constexpr int kBlockSize = 256;
constexpr int kMaxKpool = 16;
constexpr int kLinearTokenTile = 8;

void check_cuda_launch(const char* op) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(op) + " launch failed: " + cudaGetErrorString(err));
  }
}

void require_supported_type(const char* op, std::uint32_t type_id) {
  if (!glm5_ggml_type_supported(type_id)) {
    throw std::invalid_argument(std::string(op) + ": unsupported GGML type id " + std::to_string(type_id));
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

__device__ __forceinline__ float silu_f64_cast(double x) {
  return static_cast<float>(x / (1.0 + exp(-x)));
}

__device__ __forceinline__ float load_dsa_elem(const void* base, std::size_t idx, Glm5DsaStorageFormat fmt) {
  switch (fmt) {
    case Glm5DsaStorageFormat::FP32:
      return static_cast<const float*>(base)[idx];
    case Glm5DsaStorageFormat::BF16:
      return quant_detail::bf16_to_f32(static_cast<const std::uint16_t*>(base)[idx]);
    case Glm5DsaStorageFormat::FP16:
      return quant_detail::fp16_to_f32(static_cast<const std::uint16_t*>(base)[idx]);
    case Glm5DsaStorageFormat::FP8_E4M3:
      return quant_detail::fp8_e4m3_to_f32(static_cast<const std::uint8_t*>(base)[idx]);
    default:
      return 0.0f;
  }
}

__device__ __forceinline__ void store_dsa_elem(void* base, std::size_t idx, float val, Glm5DsaStorageFormat fmt) {
  switch (fmt) {
    case Glm5DsaStorageFormat::FP32:
      static_cast<float*>(base)[idx] = val;
      return;
    case Glm5DsaStorageFormat::BF16:
      static_cast<std::uint16_t*>(base)[idx] = quant_detail::f32_to_bf16(val);
      return;
    case Glm5DsaStorageFormat::FP16:
      static_cast<std::uint16_t*>(base)[idx] = quant_detail::f32_to_fp16(val);
      return;
    case Glm5DsaStorageFormat::FP8_E4M3:
      static_cast<std::uint8_t*>(base)[idx] = quant_detail::f32_to_fp8_e4m3(val);
      return;
    default:
      return;
  }
}

// Warp-level quantized dot product against a single input vector.
__device__ __forceinline__ float quant_row_dot_f32(std::uint32_t type_id, const std::uint8_t* row_ptr,
                                                   const float* x, int in_dim, int lane) {
  const std::uint32_t blk_elems = glm5_ggml_block_elems(type_id);
  const std::uint32_t blk_bytes = glm5_ggml_block_bytes(type_id);
  float acc = 0.0f;
  if (blk_elems <= 1u) {
    for (int i = lane; i < in_dim; i += 32) {
      const float w = quant_detail::decode_elem_f32(type_id, row_ptr + static_cast<std::size_t>(i) * blk_bytes, 0u);
      acc = fmaf(w, x[i], acc);
    }
  } else {
    const int n_blocks = in_dim / static_cast<int>(blk_elems);
    const int sub_steps = static_cast<int>(blk_elems >> 5);
    for (int b = 0; b < n_blocks; ++b) {
      const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * blk_bytes;
      for (int s = 0; s < sub_steps; ++s) {
        const std::uint32_t elem_in_blk = static_cast<std::uint32_t>(s * 32 + lane);
        const int col = b * static_cast<int>(blk_elems) + static_cast<int>(elem_in_blk);
        const float w = quant_detail::decode_elem_f32(type_id, blk, elem_in_blk);
        acc = fmaf(w, x[col], acc);
      }
    }
  }
  return warp_reduce_sum_f32(acc);
}

__global__ void dequant_rows_kernel(std::uint32_t type_id, const std::uint8_t* __restrict__ src,
                                    float* __restrict__ dst, std::uint64_t n_elems,
                                    std::uint32_t blk_elems, std::uint32_t blk_bytes) {
  const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_elems) return;
  const std::uint64_t blk_idx = idx / blk_elems;
  const std::uint32_t elem_idx = static_cast<std::uint32_t>(idx - blk_idx * blk_elems);
  dst[idx] = quant_detail::decode_elem_f32(type_id, src + blk_idx * blk_bytes, elem_idx);
}

__global__ void embed_hc_init_quant_kernel(std::uint32_t type_id, const std::uint8_t* __restrict__ emb,
                                           const std::int32_t* __restrict__ tokens, float* __restrict__ R_out,
                                           int T, int hc, int H, std::uint32_t blk_elems,
                                           std::uint32_t blk_bytes, std::size_t row_bytes) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * hc * H;
  if (idx >= total) return;
  const int e = idx % H;
  const int t = idx / (hc * H);
  const std::int32_t tok = tokens[t];
  const std::uint8_t* row = emb + static_cast<std::size_t>(tok) * row_bytes;
  const std::uint32_t b = static_cast<std::uint32_t>(e) / blk_elems;
  const std::uint32_t elem_in_blk = static_cast<std::uint32_t>(e) - b * blk_elems;
  R_out[idx] = quant_detail::decode_elem_f32(type_id, row + static_cast<std::size_t>(b) * blk_bytes, elem_in_blk);
}

__global__ void linear_quant_tiled_kernel(std::uint32_t type_id, const std::uint8_t* __restrict__ w_out_in,
                                          const float* __restrict__ x_t_in, float* __restrict__ y_t_out,
                                          int T, int out_dim, int in_dim, std::uint32_t blk_elems,
                                          std::uint32_t blk_bytes, std::size_t row_bytes) {
  const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int n_t_tiles = (T + kLinearTokenTile - 1) / kLinearTokenTile;
  const int total_warps = n_t_tiles * out_dim;
  if (warp_global >= total_warps) return;

  const int tile_idx = warp_global / out_dim;
  const int o = warp_global - tile_idx * out_dim;
  const int t0 = tile_idx * kLinearTokenTile;
  const int t_cnt = min(kLinearTokenTile, T - t0);

  const std::uint8_t* row_ptr = w_out_in + static_cast<std::size_t>(o) * row_bytes;
  float acc[kLinearTokenTile];
  for (int m = 0; m < kLinearTokenTile; ++m) acc[m] = 0.0f;

  auto accum_elem = [&](int col, float w) {
    if (t_cnt == kLinearTokenTile) {
      #pragma unroll
      for (int m = 0; m < kLinearTokenTile; ++m) {
        acc[m] = fmaf(w, x_t_in[static_cast<std::size_t>(t0 + m) * in_dim + col], acc[m]);
      }
    } else {
      for (int m = 0; m < t_cnt; ++m) {
        acc[m] = fmaf(w, x_t_in[static_cast<std::size_t>(t0 + m) * in_dim + col], acc[m]);
      }
    }
  };

  if (blk_elems <= 1u) {
    for (int i = lane; i < in_dim; i += 32) {
      const float w = quant_detail::decode_elem_f32(type_id, row_ptr + static_cast<std::size_t>(i) * blk_bytes, 0u);
      accum_elem(i, w);
    }
  } else {
    const int n_blocks = in_dim / static_cast<int>(blk_elems);
    const int sub_steps = static_cast<int>(blk_elems >> 5);
    for (int b = 0; b < n_blocks; ++b) {
      const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * blk_bytes;
      for (int s = 0; s < sub_steps; ++s) {
        const std::uint32_t elem_in_blk = static_cast<std::uint32_t>(s * 32 + lane);
        const int col = b * static_cast<int>(blk_elems) + static_cast<int>(elem_in_blk);
        const float w = quant_detail::decode_elem_f32(type_id, blk, elem_in_blk);
        accum_elem(col, w);
      }
    }
  }

  for (int m = 0; m < t_cnt; ++m) {
    const float sum = warp_reduce_sum_f32(acc[m]);
    if (lane == 0) {
      y_t_out[static_cast<std::size_t>(t0 + m) * out_dim + o] = sum;
    }
  }
}

__global__ void mla_absorb_q_quant_kernel(std::uint32_t wk_b_type, const std::uint8_t* __restrict__ wk_b,
                                          const float* __restrict__ q, float* __restrict__ q_abs,
                                          int T, int nh, int kv_lora, int mla_k, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = T * nh * kv_lora;
  if (warp_id >= total_warps) return;
  const int r = warp_id % kv_lora;
  const int th = warp_id / kv_lora;
  const int t = th / nh;
  const int h = th - t * nh;

  const std::uint8_t* wr = wk_b + (static_cast<std::size_t>(h) * kv_lora + r) * row_bytes;
  const float* qth = q + (static_cast<std::size_t>(t) * nh + h) * mla_k;
  const float acc = quant_row_dot_f32(wk_b_type, wr, qth, mla_k, lane);
  if (lane == 0) q_abs[warp_id] = acc;
}

__global__ void dsa_append_cache_typed_kernel(const float* __restrict__ kv_cmpr, const float* __restrict__ ik,
                                              const float* __restrict__ ig, void* __restrict__ c_kv_cache,
                                              void* __restrict__ ik_cache, void* __restrict__ ig_cache,
                                              Glm5DsaStorageFormat kv_fmt, Glm5DsaStorageFormat idx_fmt,
                                              int pos0, int T, int kv_lora, int idx_d) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int c_total = T * kv_lora;
  if (idx < c_total) {
    store_dsa_elem(c_kv_cache, static_cast<std::size_t>(pos0) * kv_lora + idx, kv_cmpr[idx], kv_fmt);
  }
  const int i_total = T * idx_d;
  if (idx < i_total) {
    const std::size_t dst_off = static_cast<std::size_t>(pos0) * idx_d + idx;
    store_dsa_elem(ik_cache, dst_off, ik[idx], idx_fmt);
    store_dsa_elem(ig_cache, dst_off, ig[idx], idx_fmt);
  }
}

__global__ void dsa_pool_keys_typed_kernel(const void* __restrict__ ik_cache, const void* __restrict__ ig_cache,
                                           Glm5DsaStorageFormat idx_fmt, const float* __restrict__ ape,
                                           void* __restrict__ pooled_k_cache, int first_pool, int n_new_pools,
                                           int kpool, int idx_d) {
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
    const double g = static_cast<double>(load_dsa_elem(ig_cache, static_cast<std::size_t>(tok) * idx_d + d, idx_fmt));
    const double z = g + static_cast<double>(ape[static_cast<std::size_t>(m) * idx_d + d]);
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
    const double k_val =
        static_cast<double>(load_dsa_elem(ik_cache, static_cast<std::size_t>(tok) * idx_d + d, idx_fmt));
    avg += k_val * (logits[m] / sum_e);
  }
  store_dsa_elem(pooled_k_cache, static_cast<std::size_t>(pool) * idx_d + d, static_cast<float>(avg), idx_fmt);
}

__global__ void dsa_score_pools_typed_kernel(const float* __restrict__ iq, const void* __restrict__ pooled_k_cache,
                                             Glm5DsaStorageFormat idx_fmt, const float* __restrict__ weights,
                                             float* __restrict__ scores, int T, int total_pools, int idx_h, int idx_d) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * total_pools;
  if (idx >= total) return;
  const int t = idx / total_pools;
  const int pool = idx - t * total_pools;

  const std::size_t pk_base = static_cast<std::size_t>(pool) * idx_d;
  double total_score = 0.0;
  for (int h = 0; h < idx_h; ++h) {
    const float* qh = iq + (static_cast<std::size_t>(t) * idx_h + h) * idx_d;
    double dot = 0.0;
    for (int d = 0; d < idx_d; ++d) {
      const double pk = static_cast<double>(load_dsa_elem(pooled_k_cache, pk_base + d, idx_fmt));
      dot += static_cast<double>(qh[d]) * pk;
    }
    if (dot > 0.0) {
      total_score += dot * static_cast<double>(weights[static_cast<std::size_t>(t) * idx_h + h]);
    }
  }
  scores[idx] = static_cast<float>(total_score);
}

__global__ void mla_sparse_attn_quant_kernel(const float* __restrict__ q_abs, const void* __restrict__ c_kv_cache,
                                             Glm5DsaStorageFormat kv_fmt, std::uint32_t wv_b_type,
                                             const std::uint8_t* __restrict__ wv_b, std::size_t wv_b_row_bytes,
                                             const std::int32_t* __restrict__ cell_counts,
                                             const std::int32_t* __restrict__ cell_indices,
                                             float* __restrict__ attn_logits_scratch, float* __restrict__ kqv_out,
                                             int T, int nh, int kv_lora, int mla_k, int mla_v, int max_cells) {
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
    const std::size_t kv_base = static_cast<std::size_t>(cells[j]) * kv_lora;
    double dot = 0.0;
    for (int r = 0; r < kv_lora; ++r) {
      dot += static_cast<double>(qh[r]) * static_cast<double>(load_dsa_elem(c_kv_cache, kv_base + r, kv_fmt));
    }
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
      const float kv_r = load_dsa_elem(c_kv_cache, static_cast<std::size_t>(cells[j]) * kv_lora + r, kv_fmt);
      acc += prob * static_cast<double>(kv_r);
    }
    ctx_s[r] = static_cast<float>(acc);
  }
  __syncthreads();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int num_warps = blockDim.x >> 5;
  for (int v = warp_id; v < mla_v; v += num_warps) {
    const std::uint8_t* wr = wv_b + (static_cast<std::size_t>(h) * mla_v + v) * wv_b_row_bytes;
    const float acc = quant_row_dot_f32(wv_b_type, wr, ctx_s, kv_lora, lane);
    if (lane == 0) out_th[v] = acc;
  }
}

__device__ __forceinline__ void moe_gate_up_swiglu_warp(const float* x_t, const std::uint8_t* gate_exp,
                                                        const std::uint8_t* up_exp, std::uint32_t gate_type,
                                                        std::uint32_t up_type, std::size_t gate_row_bytes,
                                                        std::size_t up_row_bytes, int H, int f, float limit,
                                                        float* out_elem, int lane) {
  const float ag = quant_row_dot_f32(gate_type, gate_exp + static_cast<std::size_t>(f) * gate_row_bytes, x_t, H, lane);
  const float au = quant_row_dot_f32(up_type, up_exp + static_cast<std::size_t>(f) * up_row_bytes, x_t, H, lane);
  if (lane == 0) {
    const float g = fminf(ag, limit);
    const float u = fminf(fmaxf(au, -limit), limit);
    *out_elem = silu_f64_cast(static_cast<double>(g)) * u;
  }
}

__global__ void moe_gate_up_swiglu_ptrs_kernel(const float* __restrict__ x, const void* const* __restrict__ gate_ptrs,
                                               const void* const* __restrict__ up_ptrs, std::uint32_t gate_type,
                                               std::uint32_t up_type, std::size_t gate_row_bytes,
                                               std::size_t up_row_bytes, float* __restrict__ expert_hidden, int T,
                                               int H, int k_used, int ff_exp, float limit) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = T * k_used * ff_exp;
  if (warp_id >= total_warps) return;
  const int f = warp_id % ff_exp;
  const int ti = warp_id / ff_exp;
  const int t = ti / k_used;
  const auto* gate_exp = static_cast<const std::uint8_t*>(gate_ptrs[ti]);
  const auto* up_exp = static_cast<const std::uint8_t*>(up_ptrs[ti]);
  moe_gate_up_swiglu_warp(x + static_cast<std::size_t>(t) * H, gate_exp, up_exp, gate_type, up_type, gate_row_bytes,
                          up_row_bytes, H, f, limit, expert_hidden + warp_id, lane);
}

__global__ void moe_gate_up_swiglu_indexed_kernel(const float* __restrict__ x, const std::int32_t* __restrict__ topk_ids,
                                                  const void* const* __restrict__ layer_gate_ptrs,
                                                  const void* const* __restrict__ layer_up_ptrs,
                                                  std::uint32_t gate_type, std::uint32_t up_type,
                                                  std::size_t gate_row_bytes, std::size_t up_row_bytes,
                                                  float* __restrict__ expert_hidden, int T, int H, int k_used,
                                                  int ff_exp, float limit) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = T * k_used * ff_exp;
  if (warp_id >= total_warps) return;
  const int f = warp_id % ff_exp;
  const int ti = warp_id / ff_exp;
  const int t = ti / k_used;
  const int e = topk_ids[ti];
  const auto* gate_exp = static_cast<const std::uint8_t*>(layer_gate_ptrs[e]);
  const auto* up_exp = static_cast<const std::uint8_t*>(layer_up_ptrs[e]);
  moe_gate_up_swiglu_warp(x + static_cast<std::size_t>(t) * H, gate_exp, up_exp, gate_type, up_type, gate_row_bytes,
                          up_row_bytes, H, f, limit, expert_hidden + warp_id, lane);
}

__global__ void moe_down_accum_ptrs_kernel(const float* __restrict__ expert_hidden,
                                           const float* __restrict__ topk_weights,
                                           const void* const* __restrict__ down_ptrs, std::uint32_t down_type,
                                           std::size_t down_row_bytes, float* __restrict__ moe_out, int T, int H,
                                           int k_used, int ff_exp) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= T * H) return;
  const int t = warp_id / H;
  const int o = warp_id - t * H;

  double total = 0.0;
  for (int i = 0; i < k_used; ++i) {
    const int ti = t * k_used + i;
    const auto* down_exp = static_cast<const std::uint8_t*>(down_ptrs[ti]);
    const float* eh = expert_hidden + static_cast<std::size_t>(ti) * ff_exp;
    const float ad = quant_row_dot_f32(down_type, down_exp + static_cast<std::size_t>(o) * down_row_bytes, eh, ff_exp, lane);
    if (lane == 0) total += static_cast<double>(topk_weights[ti]) * static_cast<double>(ad);
  }
  if (lane == 0) moe_out[warp_id] = static_cast<float>(total);
}

__global__ void moe_down_accum_indexed_kernel(const float* __restrict__ expert_hidden,
                                              const std::int32_t* __restrict__ topk_ids,
                                              const float* __restrict__ topk_weights,
                                              const void* const* __restrict__ layer_down_ptrs,
                                              std::uint32_t down_type, std::size_t down_row_bytes,
                                              float* __restrict__ moe_out, int T, int H, int k_used, int ff_exp) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= T * H) return;
  const int t = warp_id / H;
  const int o = warp_id - t * H;

  double total = 0.0;
  for (int i = 0; i < k_used; ++i) {
    const int ti = t * k_used + i;
    const int e = topk_ids[ti];
    const auto* down_exp = static_cast<const std::uint8_t*>(layer_down_ptrs[e]);
    const float* eh = expert_hidden + static_cast<std::size_t>(ti) * ff_exp;
    const float ad = quant_row_dot_f32(down_type, down_exp + static_cast<std::size_t>(o) * down_row_bytes, eh, ff_exp, lane);
    if (lane == 0) total += static_cast<double>(topk_weights[ti]) * static_cast<double>(ad);
  }
  if (lane == 0) moe_out[warp_id] = static_cast<float>(total);
}

std::size_t require_row_bytes(const char* op, std::uint32_t type_id, int in_dim) {
  require_supported_type(op, type_id);
  const std::uint32_t blk_elems = glm5_ggml_block_elems(type_id);
  const std::uint32_t blk_bytes = glm5_ggml_block_bytes(type_id);
  if (in_dim <= 0 || (static_cast<std::uint32_t>(in_dim) % blk_elems) != 0u) {
    throw std::invalid_argument(std::string(op) + ": inner dim not aligned to GGML block size");
  }
  return (static_cast<std::size_t>(in_dim) / blk_elems) * blk_bytes;
}

}  // namespace

void glm5_cuda_dequant_rows(std::uint32_t ggml_type_id, const void* src_quant, float* dst_f32,
                            std::uint64_t n_elems, cudaStream_t stream) {
  require_supported_type("glm5_cuda_dequant_rows", ggml_type_id);
  if (n_elems == 0) return;
  const std::uint32_t blk_elems = glm5_ggml_block_elems(ggml_type_id);
  const std::uint32_t blk_bytes = glm5_ggml_block_bytes(ggml_type_id);
  if ((n_elems % blk_elems) != 0u) {
    throw std::invalid_argument("glm5_cuda_dequant_rows: n_elems not divisible by block_elems");
  }
  const std::uint64_t grid = (n_elems + kBlockSize - 1) / kBlockSize;
  dequant_rows_kernel<<<static_cast<unsigned>(grid), kBlockSize, 0, stream>>>(
      ggml_type_id, static_cast<const std::uint8_t*>(src_quant), dst_f32, n_elems, blk_elems, blk_bytes);
  check_cuda_launch("glm5_cuda_dequant_rows");
}

void glm5_cuda_embed_hc_init_quant(std::uint32_t ggml_type_id, const void* emb_quant,
                                   const std::int32_t* tokens_dev, float* R_out, int T, int hc, int H,
                                   cudaStream_t stream) {
  require_positive("glm5_cuda_embed_hc_init_quant", "T", T);
  require_positive("glm5_cuda_embed_hc_init_quant", "hc", hc);
  const std::size_t row_bytes = require_row_bytes("glm5_cuda_embed_hc_init_quant", ggml_type_id, H);
  const std::uint32_t blk_elems = glm5_ggml_block_elems(ggml_type_id);
  const std::uint32_t blk_bytes = glm5_ggml_block_bytes(ggml_type_id);
  const int total = T * hc * H;
  embed_hc_init_quant_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      ggml_type_id, static_cast<const std::uint8_t*>(emb_quant), tokens_dev, R_out, T, hc, H, blk_elems, blk_bytes,
      row_bytes);
  check_cuda_launch("glm5_cuda_embed_hc_init_quant");
}

void glm5_cuda_linear_quant(std::uint32_t ggml_type_id, const void* w_out_in_quant, const float* x_t_in,
                            float* y_t_out, int T, int out_dim, int in_dim, cudaStream_t stream) {
  if (ggml_type_id == 0u) {
    glm5_cuda_linear_f32(static_cast<const float*>(w_out_in_quant), x_t_in, y_t_out, T, out_dim, in_dim, stream);
    return;
  }
  require_positive("glm5_cuda_linear_quant", "T", T);
  require_positive("glm5_cuda_linear_quant", "out_dim", out_dim);
  const std::size_t row_bytes = require_row_bytes("glm5_cuda_linear_quant", ggml_type_id, in_dim);
  const std::uint32_t blk_elems = glm5_ggml_block_elems(ggml_type_id);
  const std::uint32_t blk_bytes = glm5_ggml_block_bytes(ggml_type_id);
  const int n_t_tiles = (T + kLinearTokenTile - 1) / kLinearTokenTile;
  const int total_warps = n_t_tiles * out_dim;
  linear_quant_tiled_kernel<<<(total_warps + 7) / 8, kBlockSize, 0, stream>>>(
      ggml_type_id, static_cast<const std::uint8_t*>(w_out_in_quant), x_t_in, y_t_out, T, out_dim, in_dim,
      blk_elems, blk_bytes, row_bytes);
  check_cuda_launch("glm5_cuda_linear_quant");
}

void glm5_cuda_mla_absorb_q_quant(std::uint32_t wk_b_type, const void* wk_b_quant, const float* q, float* q_abs,
                                  int T, int nh, int kv_lora, int mla_k, cudaStream_t stream) {
  require_positive("glm5_cuda_mla_absorb_q_quant", "T", T);
  require_positive("glm5_cuda_mla_absorb_q_quant", "nh", nh);
  require_positive("glm5_cuda_mla_absorb_q_quant", "kv_lora", kv_lora);
  const std::size_t row_bytes = require_row_bytes("glm5_cuda_mla_absorb_q_quant", wk_b_type, mla_k);
  const int total_warps = T * nh * kv_lora;
  mla_absorb_q_quant_kernel<<<(total_warps + 7) / 8, kBlockSize, 0, stream>>>(
      wk_b_type, static_cast<const std::uint8_t*>(wk_b_quant), q, q_abs, T, nh, kv_lora, mla_k, row_bytes);
  check_cuda_launch("glm5_cuda_mla_absorb_q_quant");
}

void glm5_cuda_dsa_append_cache_typed(const float* kv_cmpr, const float* ik, const float* ig,
                                      void* c_kv_cache, void* ik_cache, void* ig_cache,
                                      Glm5DsaStorageFormat kv_fmt, Glm5DsaStorageFormat idx_fmt,
                                      int pos0, int T, int kv_lora, int idx_d, cudaStream_t stream) {
  if (pos0 < 0) throw std::invalid_argument("glm5_cuda_dsa_append_cache_typed: pos0 < 0");
  require_positive("glm5_cuda_dsa_append_cache_typed", "T", T);
  require_positive("glm5_cuda_dsa_append_cache_typed", "kv_lora", kv_lora);
  require_positive("glm5_cuda_dsa_append_cache_typed", "idx_d", idx_d);
  if (glm5_dsa_storage_elem_bytes(kv_fmt) == 0 || glm5_dsa_storage_elem_bytes(idx_fmt) == 0) {
    throw std::invalid_argument("glm5_cuda_dsa_append_cache_typed: invalid storage format");
  }
  const int total = T * std::max(kv_lora, idx_d);
  dsa_append_cache_typed_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      kv_cmpr, ik, ig, c_kv_cache, ik_cache, ig_cache, kv_fmt, idx_fmt, pos0, T, kv_lora, idx_d);
  check_cuda_launch("glm5_cuda_dsa_append_cache_typed");
}

void glm5_cuda_dsa_pool_keys_typed(const void* ik_cache, const void* ig_cache, Glm5DsaStorageFormat idx_fmt,
                                   const float* ape, void* pooled_k_cache, int first_pool, int n_new_pools,
                                   int kpool, int idx_d, cudaStream_t stream) {
  if (n_new_pools <= 0) return;
  if (kpool <= 0 || kpool > kMaxKpool) throw std::invalid_argument("glm5_cuda_dsa_pool_keys_typed: invalid kpool");
  require_positive("glm5_cuda_dsa_pool_keys_typed", "idx_d", idx_d);
  if (glm5_dsa_storage_elem_bytes(idx_fmt) == 0) {
    throw std::invalid_argument("glm5_cuda_dsa_pool_keys_typed: invalid idx_fmt");
  }
  const int total = n_new_pools * idx_d;
  dsa_pool_keys_typed_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      ik_cache, ig_cache, idx_fmt, ape, pooled_k_cache, first_pool, n_new_pools, kpool, idx_d);
  check_cuda_launch("glm5_cuda_dsa_pool_keys_typed");
}

void glm5_cuda_dsa_score_pools_typed(const float* iq, const void* pooled_k_cache, Glm5DsaStorageFormat idx_fmt,
                                     const float* weights, float* scores, int T, int total_pools, int idx_h,
                                     int idx_d, cudaStream_t stream) {
  if (total_pools <= 0) return;
  require_positive("glm5_cuda_dsa_score_pools_typed", "T", T);
  require_positive("glm5_cuda_dsa_score_pools_typed", "idx_h", idx_h);
  require_positive("glm5_cuda_dsa_score_pools_typed", "idx_d", idx_d);
  const int total = T * total_pools;
  dsa_score_pools_typed_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      iq, pooled_k_cache, idx_fmt, weights, scores, T, total_pools, idx_h, idx_d);
  check_cuda_launch("glm5_cuda_dsa_score_pools_typed");
}

void glm5_cuda_mla_sparse_attn_quant(const float* q_abs, const void* c_kv_cache, Glm5DsaStorageFormat kv_fmt,
                                     std::uint32_t wv_b_type, const void* wv_b_quant,
                                     const std::int32_t* cell_counts, const std::int32_t* cell_indices,
                                     float* attn_logits_scratch, float* kqv_out, int T, int nh, int kv_lora,
                                     int mla_k, int mla_v, int max_cells, cudaStream_t stream) {
  require_positive("glm5_cuda_mla_sparse_attn_quant", "T", T);
  require_positive("glm5_cuda_mla_sparse_attn_quant", "nh", nh);
  require_positive("glm5_cuda_mla_sparse_attn_quant", "mla_k", mla_k);
  require_positive("glm5_cuda_mla_sparse_attn_quant", "mla_v", mla_v);
  require_positive("glm5_cuda_mla_sparse_attn_quant", "max_cells", max_cells);
  const std::size_t wv_b_row_bytes = require_row_bytes("glm5_cuda_mla_sparse_attn_quant", wv_b_type, kv_lora);
  const dim3 grid(static_cast<unsigned>(nh), static_cast<unsigned>(T));
  const std::size_t smem_bytes = static_cast<std::size_t>(kv_lora) * sizeof(float);
  mla_sparse_attn_quant_kernel<<<grid, kBlockSize, smem_bytes, stream>>>(
      q_abs, c_kv_cache, kv_fmt, wv_b_type, static_cast<const std::uint8_t*>(wv_b_quant), wv_b_row_bytes,
      cell_counts, cell_indices, attn_logits_scratch, kqv_out, T, nh, kv_lora, mla_k, mla_v, max_cells);
  check_cuda_launch("glm5_cuda_mla_sparse_attn_quant");
}

void glm5_cuda_moe_gate_up_swiglu_ptrs(const float* x, const void* const* gate_ptrs, const void* const* up_ptrs,
                                       std::uint32_t gate_type, std::uint32_t up_type, float* expert_hidden,
                                       int T, int H, int k_used, int ff_exp, float limit, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_gate_up_swiglu_ptrs", "T", T);
  require_positive("glm5_cuda_moe_gate_up_swiglu_ptrs", "k_used", k_used);
  require_positive("glm5_cuda_moe_gate_up_swiglu_ptrs", "ff_exp", ff_exp);
  const std::size_t gate_row_bytes = require_row_bytes("glm5_cuda_moe_gate_up_swiglu_ptrs", gate_type, H);
  const std::size_t up_row_bytes = require_row_bytes("glm5_cuda_moe_gate_up_swiglu_ptrs", up_type, H);
  const int total_warps = T * k_used * ff_exp;
  moe_gate_up_swiglu_ptrs_kernel<<<(total_warps + 7) / 8, kBlockSize, 0, stream>>>(
      x, gate_ptrs, up_ptrs, gate_type, up_type, gate_row_bytes, up_row_bytes, expert_hidden, T, H, k_used, ff_exp,
      limit);
  check_cuda_launch("glm5_cuda_moe_gate_up_swiglu_ptrs");
}

void glm5_cuda_moe_down_accum_ptrs(const float* expert_hidden, const float* topk_weights,
                                   const void* const* down_ptrs, std::uint32_t down_type, float* moe_out,
                                   int T, int H, int k_used, int ff_exp, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_down_accum_ptrs", "T", T);
  require_positive("glm5_cuda_moe_down_accum_ptrs", "H", H);
  require_positive("glm5_cuda_moe_down_accum_ptrs", "k_used", k_used);
  const std::size_t down_row_bytes = require_row_bytes("glm5_cuda_moe_down_accum_ptrs", down_type, ff_exp);
  const int total_warps = T * H;
  moe_down_accum_ptrs_kernel<<<(total_warps + 7) / 8, kBlockSize, 0, stream>>>(
      expert_hidden, topk_weights, down_ptrs, down_type, down_row_bytes, moe_out, T, H, k_used, ff_exp);
  check_cuda_launch("glm5_cuda_moe_down_accum_ptrs");
}

void glm5_cuda_moe_gate_up_swiglu_indexed(const float* x, const std::int32_t* topk_ids,
                                          const void* const* layer_gate_ptrs, const void* const* layer_up_ptrs,
                                          std::uint32_t gate_type, std::uint32_t up_type, float* expert_hidden,
                                          int T, int H, int k_used, int ff_exp, float limit, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_gate_up_swiglu_indexed", "T", T);
  require_positive("glm5_cuda_moe_gate_up_swiglu_indexed", "k_used", k_used);
  require_positive("glm5_cuda_moe_gate_up_swiglu_indexed", "ff_exp", ff_exp);
  const std::size_t gate_row_bytes = require_row_bytes("glm5_cuda_moe_gate_up_swiglu_indexed", gate_type, H);
  const std::size_t up_row_bytes = require_row_bytes("glm5_cuda_moe_gate_up_swiglu_indexed", up_type, H);
  const int total_warps = T * k_used * ff_exp;
  moe_gate_up_swiglu_indexed_kernel<<<(total_warps + 7) / 8, kBlockSize, 0, stream>>>(
      x, topk_ids, layer_gate_ptrs, layer_up_ptrs, gate_type, up_type, gate_row_bytes, up_row_bytes, expert_hidden, T,
      H, k_used, ff_exp, limit);
  check_cuda_launch("glm5_cuda_moe_gate_up_swiglu_indexed");
}

void glm5_cuda_moe_down_accum_indexed(const float* expert_hidden, const std::int32_t* topk_ids,
                                      const float* topk_weights, const void* const* layer_down_ptrs,
                                      std::uint32_t down_type, float* moe_out, int T, int H, int k_used,
                                      int ff_exp, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_down_accum_indexed", "T", T);
  require_positive("glm5_cuda_moe_down_accum_indexed", "H", H);
  require_positive("glm5_cuda_moe_down_accum_indexed", "k_used", k_used);
  const std::size_t down_row_bytes = require_row_bytes("glm5_cuda_moe_down_accum_indexed", down_type, ff_exp);
  const int total_warps = T * H;
  moe_down_accum_indexed_kernel<<<(total_warps + 7) / 8, kBlockSize, 0, stream>>>(
      expert_hidden, topk_ids, topk_weights, layer_down_ptrs, down_type, down_row_bytes, moe_out, T, H, k_used,
      ff_exp);
  check_cuda_launch("glm5_cuda_moe_down_accum_indexed");
}

}  // namespace ingine::glm5
