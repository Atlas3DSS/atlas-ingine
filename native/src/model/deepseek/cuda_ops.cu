#include "model/deepseek/cuda_ops.h"

#include "model/deepseek/ggml_tables.h"
#include "model/deepseek/scalar_ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace ingine::model::deepseek {
namespace {

using namespace ingine::model::deepseek::ggml_tables;

__device__ __forceinline__ float sigmoid_dev(float x) {
  return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ double block_reduce_sum_f64(double val) {
  __shared__ double smem[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFU, val, off);
  }
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0;
  if (wid == 0) {
    for (int off = 16; off > 0; off >>= 1) {
      val += __shfl_down_sync(0xFFFFFFFFU, val, off);
    }
    if (lane == 0) smem[0] = val;
  }
  __syncthreads();
  return smem[0];
}

// Decodes one element at index (32 * pass + lane) inside a superblock-256 or block-32 GGML row.
__device__ __forceinline__ float decode_elem_q8_0(const uint8_t* blk34, int lane) {
  const float d = fp16_to_f32(load_u16_le(blk34));
  const int8_t q = static_cast<int8_t>(blk34[2 + lane]);
  return static_cast<float>(q) * d;
}

__device__ __forceinline__ float decode_elem_mxfp4(const uint8_t* blk17, int lane) {
  const float d = e8m0_to_fp32_half(blk17[0]);
  const uint8_t b = blk17[1 + (lane & 15)];
  const uint8_t nib = (lane < 16) ? (b & 0x0FU) : (b >> 4U);
  return static_cast<float>(k_kvalues_fp4[nib]) * d;
}

__device__ __forceinline__ float decode_elem_hf_fp8_ue8m0(const uint8_t* blk33, int lane) {
  return fp8_e4m3fn_to_f32(blk33[1 + lane]) * e8m0_to_fp32(blk33[0]);
}

__device__ __forceinline__ float decode_elem_hf_nvfp4_g16(const uint8_t* row, int64_t col) {
  const float s2 = u32_bits_to_f32(load_u32_le(row));
  const int64_t g = col >> 4;
  const int j = static_cast<int>(col & 15);
  const uint8_t* blk9 = row + 4 + 9 * g;
  const float sc = fp8_e4m3fn_to_f32(blk9[0]) * s2;
  const uint8_t packed = blk9[1 + (j >> 1)];
  const uint8_t nib = (j & 1) ? (packed >> 4U) : (packed & 0x0FU);
  return fp4_e2m1_to_f32(nib) * sc;
}

__device__ __forceinline__ float decode_elem_iq4_nl(const uint8_t* blk18, int lane) {
  const float d = fp16_to_f32(load_u16_le(blk18));
  const uint8_t b = blk18[2 + (lane & 15)];
  const uint8_t nib = (lane < 16) ? (b & 0x0FU) : (b >> 4U);
  return static_cast<float>(k_kvalues_iq4nl[nib]) * d;
}

__device__ __forceinline__ float decode_elem_q5_k(const uint8_t* blk176, int pass, int lane) {
  const float d = fp16_to_f32(load_u16_le(blk176));
  const float dmin = fp16_to_f32(load_u16_le(blk176 + 2));
  const uint8_t* scales = blk176 + 4;
  const uint8_t* qh = blk176 + 16;
  const uint8_t* ql = blk176 + 48 + (pass >> 1) * 32;
  uint8_t sc = 0;
  uint8_t m = 0;
  get_scale_min_k4(pass, scales, &sc, &m);
  const float d_sub = d * static_cast<float>(sc);
  const float m_sub = dmin * static_cast<float>(m);
  const uint8_t q_low = (pass & 1) ? (ql[lane] >> 4U) : (ql[lane] & 0x0FU);
  const uint8_t q_hi = ((qh[lane] >> pass) & 1U) ? 16U : 0U;
  return d_sub * static_cast<float>(q_low + q_hi) - m_sub;
}

__device__ __forceinline__ float decode_elem_q6_k(const uint8_t* blk210, int pass, int lane) {
  const int half128 = pass >> 2;
  const int sub = pass & 3;
  const uint8_t* ql = blk210 + half128 * 64 + ((sub & 1) ? 32 : 0);
  const uint8_t* qh = blk210 + 128 + half128 * 32;
  const int8_t* sc = reinterpret_cast<const int8_t*>(blk210 + 192) + half128 * 8 + sub * 2 + (lane >> 4);
  const float d = fp16_to_f32(load_u16_le(blk210 + 208));
  const uint8_t q_low = (sub < 2) ? (ql[lane] & 0x0FU) : (ql[lane] >> 4U);
  const uint8_t q_hi = ((qh[lane] >> (2 * sub)) & 3U) << 4U;
  const int8_t q = static_cast<int8_t>(q_low | q_hi) - 32;
  return d * static_cast<float>(sc[0]) * static_cast<float>(q);
}

__device__ __forceinline__ float decode_elem_iq2_xxs(const uint8_t* blk66, int pass, int lane) {
  const float d = fp16_to_f32(load_u16_le(blk66));
  const uint8_t* qs = blk66 + 2 + 8 * pass;
  const uint32_t aux0 = load_u32_le(qs);
  const uint32_t aux1 = load_u32_le(qs + 4);
  const float db = d * (0.5f + static_cast<float>(aux1 >> 28U)) * 0.25f;
  const int l = lane >> 3;
  const int j = lane & 7;
  const uint8_t grid_idx = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xFFU);
  const uint64_t grid = k_iq2xxs_grid[grid_idx];
  const uint8_t signs = k_ksigns_iq2xs[(aux1 >> (7 * l)) & 127U];
  const float gv = static_cast<float>((grid >> (8 * j)) & 0xFFU);
  return db * gv * ((signs & k_kmask_iq2xs[j]) != 0U ? -1.0f : 1.0f);
}

__device__ __forceinline__ float decode_elem_iq2_s(const uint8_t* blk82, int pass, int lane) {
  const float d = fp16_to_f32(load_u16_le(blk82));
  const uint8_t* qs = blk82 + 2 + 4 * pass;
  const uint8_t* signs = blk82 + 34 + 4 * pass;
  const uint8_t qh_b = blk82[66 + pass];
  const uint8_t sc_b = blk82[74 + pass];
  const int l = lane >> 3;
  const int j = lane & 7;
  const float dl = d * (0.5f + static_cast<float>((l < 2) ? (sc_b & 0x0FU) : (sc_b >> 4U))) * 0.25f;
  const uint32_t idx = static_cast<uint32_t>(qs[l]) | ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 0x300U);
  const uint64_t grid = k_iq2s_grid[idx];
  const float gv = static_cast<float>((grid >> (8 * j)) & 0xFFU);
  return dl * gv * ((signs[l] & k_kmask_iq2xs[j]) != 0U ? -1.0f : 1.0f);
}

__device__ __forceinline__ float decode_elem_iq3_xxs(const uint8_t* blk98, int pass, int lane) {
  const float d = fp16_to_f32(load_u16_le(blk98));
  const uint8_t* qs = blk98 + 2 + 8 * pass;
  const uint32_t aux32 = load_u32_le(blk98 + 66 + 4 * pass);
  const float db = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
  const int l = lane >> 3;
  const int half_j = (lane >> 2) & 1;
  const int j4 = lane & 3;
  const int j8 = lane & 7;
  const uint8_t signs = k_ksigns_iq2xs[(aux32 >> (7 * l)) & 127U];
  const uint32_t g = k_iq3xxs_grid[qs[2 * l + half_j]];
  const float gv = static_cast<float>((g >> (8 * j4)) & 0xFFU);
  return db * gv * ((signs & k_kmask_iq2xs[j8]) != 0U ? -1.0f : 1.0f);
}

__device__ __forceinline__ float decode_elem_iq3_s(const uint8_t* blk110, int pass, int lane) {
  const float d = fp16_to_f32(load_u16_le(blk110));
  const uint8_t* qs = blk110 + 2 + 8 * pass;
  const uint8_t qh_b = blk110[66 + pass];
  const uint8_t* signs = blk110 + 74 + 4 * pass;
  const uint8_t sc_b = blk110[106 + (pass >> 1)];
  const float db = d * static_cast<float>(1 + 2 * ((pass & 1) ? (sc_b >> 4U) : (sc_b & 0x0FU)));
  const int l = lane >> 3;
  const int half_j = (lane >> 2) & 1;
  const int j4 = lane & 3;
  const int j8 = lane & 7;
  const uint32_t idx =
      static_cast<uint32_t>(qs[2 * l + half_j]) | ((static_cast<uint32_t>(qh_b) << (8 - half_j - 2 * l)) & 256U);
  const uint32_t g = k_iq3s_grid[idx];
  const float gv = static_cast<float>((g >> (8 * j4)) & 0xFFU);
  return db * gv * ((signs[l] & k_kmask_iq2xs[j8]) != 0U ? -1.0f : 1.0f);
}

template <bool kInputBf16, bool kOutputBf16>
__global__ void ggml_linear_warp_kernel(GgmlType type,
                                        const uint8_t* w_raw,
                                        uint64_t row_bytes,
                                        const void* x_ptr,
                                        int m,
                                        int out_f,
                                        int in_f,
                                        int o_groups,
                                        int o_lora_rank,
                                        void* out_ptr) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_blk = blockDim.x >> 5;
  const int r = blockIdx.x * warps_per_blk + warp_in_blk;
  const int t = blockIdx.y;
  if (r >= out_f || t >= m) return;

  const uint8_t* row = w_raw + static_cast<size_t>(r) * row_bytes;
  int x_base = t * in_f;
  if (o_groups > 0 && o_lora_rank > 0) {
    const int g = r / o_lora_rank;
    x_base = (t * o_groups + g) * in_f;
  }

  const auto load_x = [&](int idx) -> float {
    if constexpr (kInputBf16) {
      return ggml_tables::bf16_to_f32(static_cast<const uint16_t*>(x_ptr)[x_base + idx]);
    } else {
      return static_cast<const float*>(x_ptr)[x_base + idx];
    }
  };

  float acc = 0.0f;
  switch (type) {
    case GgmlType::F32: {
      const float* wf = reinterpret_cast<const float*>(row);
      for (int i = lane; i < in_f; i += 32) acc += load_x(i) * wf[i];
      break;
    }
    case GgmlType::F16: {
      for (int i = lane; i < in_f; i += 32) acc += load_x(i) * fp16_to_f32(load_u16_le(row + 2 * i));
      break;
    }
    case GgmlType::BF16: {
      if ((reinterpret_cast<uintptr_t>(row) & 1ULL) == 0ULL) {
        const auto* u16 = reinterpret_cast<const uint16_t*>(row);
        for (int i = lane; i < in_f; i += 32) acc += load_x(i) * ggml_tables::bf16_to_f32(__ldg(u16 + i));
      } else {
        for (int i = lane; i < in_f; i += 32) acc += load_x(i) * ggml_tables::bf16_to_f32(load_u16_le(row + 2 * i));
      }
      break;
    }
    case GgmlType::Q8_0: {
      const int nb = in_f >> 5;
      for (int b = 0; b < nb; ++b) acc += load_x((b << 5) + lane) * decode_elem_q8_0(row + 34 * b, lane);
      break;
    }
    case GgmlType::MXFP4: {
      const int nb = in_f >> 5;
      for (int b = 0; b < nb; ++b) acc += load_x((b << 5) + lane) * decode_elem_mxfp4(row + 17 * b, lane);
      break;
    }
    case GgmlType::IQ4_NL: {
      const int nb = in_f >> 5;
      for (int b = 0; b < nb; ++b) acc += load_x((b << 5) + lane) * decode_elem_iq4_nl(row + 18 * b, lane);
      break;
    }
    case GgmlType::Q5_K: {
      const int nsb = in_f >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = row + 176 * sb;
        for (int p = 0; p < 8; ++p) acc += load_x((sb << 8) + (p << 5) + lane) * decode_elem_q5_k(blk, p, lane);
      }
      break;
    }
    case GgmlType::Q6_K: {
      const int nsb = in_f >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = row + 210 * sb;
        for (int p = 0; p < 8; ++p) acc += load_x((sb << 8) + (p << 5) + lane) * decode_elem_q6_k(blk, p, lane);
      }
      break;
    }
    case GgmlType::IQ2_XXS: {
      const int nsb = in_f >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = row + 66 * sb;
        for (int p = 0; p < 8; ++p) acc += load_x((sb << 8) + (p << 5) + lane) * decode_elem_iq2_xxs(blk, p, lane);
      }
      break;
    }
    case GgmlType::IQ2_S: {
      const int nsb = in_f >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = row + 82 * sb;
        for (int p = 0; p < 8; ++p) acc += load_x((sb << 8) + (p << 5) + lane) * decode_elem_iq2_s(blk, p, lane);
      }
      break;
    }
    case GgmlType::IQ3_XXS: {
      const int nsb = in_f >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = row + 98 * sb;
        for (int p = 0; p < 8; ++p) acc += load_x((sb << 8) + (p << 5) + lane) * decode_elem_iq3_xxs(blk, p, lane);
      }
      break;
    }
    case GgmlType::IQ3_S: {
      const int nsb = in_f >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = row + 110 * sb;
        for (int p = 0; p < 8; ++p) acc += load_x((sb << 8) + (p << 5) + lane) * decode_elem_iq3_s(blk, p, lane);
      }
      break;
    }
    case GgmlType::HF_FP8_E4M3_UE8M0: {
      const int nb = in_f >> 5;
      for (int b = 0; b < nb; ++b) {
        acc += load_x((b << 5) + lane) * decode_elem_hf_fp8_ue8m0(row + 33 * b, lane);
      }
      break;
    }
    case GgmlType::HF_NVFP4_G16: {
      const float s2 = u32_bits_to_f32(load_u32_le(row));
      const int n_groups = in_f >> 4;
      for (int g = 0; g < n_groups; g += 2) {
        const int g_lane = g + (lane >> 4);
        if (g_lane < n_groups) {
          const int j = lane & 15;
          const uint8_t* blk9 = row + 4 + 9 * g_lane;
          const float sc = fp8_e4m3fn_to_f32(blk9[0]) * s2;
          const uint8_t packed = blk9[1 + (j >> 1)];
          const uint8_t nib = (j & 1) ? (packed >> 4U) : (packed & 0x0FU);
          acc += load_x((g_lane << 4) + j) * (fp4_e2m1_to_f32(nib) * sc);
        }
      }
      break;
    }
    default:
      break;
  }

  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
  }
  if (lane == 0) {
    if constexpr (kOutputBf16) {
      static_cast<uint16_t*>(out_ptr)[t * out_f + r] = ggml_tables::f32_to_bf16_rne(acc);
    } else {
      static_cast<float*>(out_ptr)[t * out_f + r] = acc;
    }
  }
}

__global__ void dequant_ggml_rows_kernel(GgmlType type,
                                         const uint8_t* src_rows,
                                         uint64_t row_bytes,
                                         const int32_t* slot_ids,
                                         const uint8_t* token_mask,
                                         int mask_stride,
                                         int n_items,
                                         int64_t row_dim,
                                         float* out) {
  const int item = blockIdx.x;
  if (item >= n_items) return;
  const int32_t slot = (slot_ids != nullptr) ? slot_ids[item] : item;
  const bool masked_out =
      (slot < 0) || (token_mask != nullptr && token_mask[item / std::max(1, mask_stride)] == 0U);
  float* dst = out + static_cast<size_t>(item) * row_dim;
  if (masked_out) {
    for (int64_t i = threadIdx.x; i < row_dim; i += blockDim.x) dst[i] = 0.0f;
    return;
  }
  const uint8_t* row = src_rows + static_cast<size_t>(slot) * row_bytes;
  for (int64_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    float val = 0.0f;
    const int64_t b32 = i >> 5;
    const int lane32 = static_cast<int>(i & 31);
    const int64_t sb256 = i >> 8;
    const int pass = static_cast<int>((i >> 5) & 7);
    switch (type) {
      case GgmlType::F32: val = reinterpret_cast<const float*>(row)[i]; break;
      case GgmlType::F16: val = fp16_to_f32(load_u16_le(row + 2 * i)); break;
      case GgmlType::BF16: val = ggml_tables::bf16_to_f32(load_u16_le(row + 2 * i)); break;
      case GgmlType::Q8_0: val = decode_elem_q8_0(row + 34 * b32, lane32); break;
      case GgmlType::MXFP4: val = decode_elem_mxfp4(row + 17 * b32, lane32); break;
      case GgmlType::IQ4_NL: val = decode_elem_iq4_nl(row + 18 * b32, lane32); break;
      case GgmlType::Q5_K: val = decode_elem_q5_k(row + 176 * sb256, pass, lane32); break;
      case GgmlType::Q6_K: val = decode_elem_q6_k(row + 210 * sb256, pass, lane32); break;
      case GgmlType::IQ2_XXS: val = decode_elem_iq2_xxs(row + 66 * sb256, pass, lane32); break;
      case GgmlType::IQ2_S: val = decode_elem_iq2_s(row + 82 * sb256, pass, lane32); break;
      case GgmlType::IQ3_XXS: val = decode_elem_iq3_xxs(row + 98 * sb256, pass, lane32); break;
      case GgmlType::IQ3_S: val = decode_elem_iq3_s(row + 110 * sb256, pass, lane32); break;
      case GgmlType::HF_FP8_E4M3_UE8M0: val = decode_elem_hf_fp8_ue8m0(row + 33 * b32, lane32); break;
      case GgmlType::HF_NVFP4_G16: val = decode_elem_hf_nvfp4_g16(row, i); break;
      default: break;
    }
    dst[i] = val;
  }
}

__global__ void rmsnorm_kernel(const float* x,
                               const float* weight,
                               int rows,
                               int dim,
                               double eps,
                               float* out) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const float* xr = x + static_cast<size_t>(r) * dim;
  float* yr = out + static_cast<size_t>(r) * dim;
  double sum_sq = 0.0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const double v = static_cast<double>(xr[i]);
    sum_sq += v * v;
  }
  const double total_sq = block_reduce_sum_f64(sum_sq);
  const double inv = rsqrt(total_sq / static_cast<double>(dim) + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    double v = static_cast<double>(xr[i]) * inv;
    if (weight != nullptr) v *= static_cast<double>(weight[i]);
    yr[i] = static_cast<float>(v);
  }
}

__global__ void hc_split_sinkhorn_kernel(const float* mixes,
                                         const float* hc_scale,
                                         const float* hc_base,
                                         int rows,
                                         int hc_mult,
                                         int sinkhorn_iters,
                                         float hc_eps,
                                         float* out_pre,
                                         float* out_post,
                                         float* out_comb) {
  const int t = blockIdx.x;
  if (t >= rows) return;
  const int mix_hc = (2 + hc_mult) * hc_mult;
  const float* mx = mixes + static_cast<size_t>(t) * mix_hc;
  float* pre = out_pre + static_cast<size_t>(t) * hc_mult;
  float* post = out_post + static_cast<size_t>(t) * hc_mult;
  float* comb = out_comb + static_cast<size_t>(t) * hc_mult * hc_mult;

  __shared__ float c_buf[64];
  if (threadIdx.x == 0) {
    for (int j = 0; j < hc_mult; ++j) {
      pre[j] = sigmoid_dev(mx[j] * hc_scale[0] + hc_base[j]) + hc_eps;
      post[j] = 2.0f * sigmoid_dev(mx[hc_mult + j] * hc_scale[1] + hc_base[hc_mult + j]);
    }
    for (int j = 0; j < hc_mult; ++j) {
      float rmax = -INFINITY;
      for (int k = 0; k < hc_mult; ++k) {
        const float v = mx[2 * hc_mult + j * hc_mult + k] * hc_scale[2] + hc_base[2 * hc_mult + j * hc_mult + k];
        c_buf[j * hc_mult + k] = v;
        if (v > rmax) rmax = v;
      }
      float rsum = 0.0f;
      for (int k = 0; k < hc_mult; ++k) {
        c_buf[j * hc_mult + k] = expf(c_buf[j * hc_mult + k] - rmax);
        rsum += c_buf[j * hc_mult + k];
      }
      for (int k = 0; k < hc_mult; ++k) {
        c_buf[j * hc_mult + k] = c_buf[j * hc_mult + k] / rsum + hc_eps;
      }
    }
    const auto norm_cols = [&]() {
      for (int k = 0; k < hc_mult; ++k) {
        float csum = 0.0f;
        for (int j = 0; j < hc_mult; ++j) csum += c_buf[j * hc_mult + k];
        const float denom = csum + hc_eps;
        for (int j = 0; j < hc_mult; ++j) c_buf[j * hc_mult + k] /= denom;
      }
    };
    const auto norm_rows = [&]() {
      for (int j = 0; j < hc_mult; ++j) {
        float rsum = 0.0f;
        for (int k = 0; k < hc_mult; ++k) rsum += c_buf[j * hc_mult + k];
        const float denom = rsum + hc_eps;
        for (int k = 0; k < hc_mult; ++k) c_buf[j * hc_mult + k] /= denom;
      }
    };
    norm_cols();
    for (int it = 1; it < sinkhorn_iters; ++it) {
      norm_rows();
      norm_cols();
    }
    for (int i = 0; i < hc_mult * hc_mult; ++i) comb[i] = c_buf[i];
  }
}

__global__ void hc_pre_kernel(const float* x, const float* pre, int rows, int hc_mult, int dim, float* out) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows || d >= dim) return;
  float acc = 0.0f;
  for (int h = 0; h < hc_mult; ++h) {
    acc += pre[t * hc_mult + h] * x[(static_cast<size_t>(t) * hc_mult + h) * dim + d];
  }
  out[static_cast<size_t>(t) * dim + d] = acc;
}

__global__ void hc_post_kernel(const float* x,
                               const float* res,
                               const float* post,
                               const float* comb,
                               int rows,
                               int hc_mult,
                               int dim,
                               float* out) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows || d >= dim) return;
  const float xd = x[static_cast<size_t>(t) * dim + d];
  for (int dst = 0; dst < hc_mult; ++dst) {
    double acc = static_cast<double>(post[t * hc_mult + dst]) * static_cast<double>(xd);
    for (int src = 0; src < hc_mult; ++src) {
      acc += static_cast<double>(comb[(t * hc_mult + src) * hc_mult + dst]) *
             static_cast<double>(res[(static_cast<size_t>(t) * hc_mult + src) * dim + d]);
    }
    out[(static_cast<size_t>(t) * hc_mult + dst) * dim + d] = static_cast<float>(acc);
  }
}

__global__ void engram_gate_kernel(const float* x,
                                   const float* key,
                                   const float* val,
                                   const float* weight_qk,
                                   const uint8_t* mask,
                                   int rows,
                                   int hc_mult,
                                   int dim,
                                   double rms_eps,
                                   float clamp_value,
                                   float* out,
                                   float* gates) {
  const int th = blockIdx.x;
  const int t = th / hc_mult;
  const int h = th % hc_mult;
  if (t >= rows) return;

  const size_t base = static_cast<size_t>(th) * dim;
  const float* xh = x + base;
  float* yh = out + base;
  if (mask != nullptr && mask[t] == 0U) {
    if (gates != nullptr && threadIdx.x == 0) gates[th] = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) yh[d] = xh[d];
    return;
  }

  const float* kh = key + base;
  const float* wqkh = (weight_qk != nullptr) ? (weight_qk + static_cast<size_t>(h) * dim) : nullptr;
  double sum_h2 = 0.0;
  double sum_k2 = 0.0;
  double dot = 0.0;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const double hv = static_cast<double>(xh[d]);
    const double kv = static_cast<double>(kh[d]);
    const double wv = (wqkh != nullptr) ? static_cast<double>(wqkh[d]) : 1.0;
    sum_h2 += hv * hv;
    sum_k2 += kv * kv;
    dot += hv * wv * kv;
  }
  const double tot_h2 = block_reduce_sum_f64(sum_h2);
  const double tot_k2 = block_reduce_sum_f64(sum_k2);
  const double tot_dot = block_reduce_sum_f64(dot);

  const double rstd = rsqrt(tot_h2 / static_cast<double>(dim) + rms_eps) *
                      rsqrt(tot_k2 / static_cast<double>(dim) + rms_eps);
  const double norm_dot = tot_dot * rstd / sqrt(static_cast<double>(dim));
  const double mag = fmax(fabs(norm_dot), static_cast<double>(clamp_value));
  const double signed_sqrt = copysign(sqrt(mag), norm_dot);
  const double gate = (signed_sqrt >= 0.0) ? (1.0 / (1.0 + exp(-signed_sqrt)))
                                           : (exp(signed_sqrt) / (1.0 + exp(signed_sqrt)));
  if (gates != nullptr && threadIdx.x == 0) gates[th] = static_cast<float>(gate);

  const float* vt = val + static_cast<size_t>(t) * dim;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    yh[d] = static_cast<float>(static_cast<double>(xh[d]) + gate * static_cast<double>(vt[d]));
  }
}

__global__ void apply_rope_norm_kernel(float* x,
                                       const float* cos_tbl,
                                       const float* sin_tbl,
                                       int seq_len,
                                       int n_heads,
                                       int head_dim,
                                       int rope_dim,
                                       int pos_offset,
                                       int pos_stride,
                                       bool inverse) {
  const int th = blockIdx.x;
  const int t = th / n_heads;
  const int p = blockIdx.y * blockDim.x + threadIdx.x;
  const int half = rope_dim >> 1;
  if (t >= seq_len || p >= half) return;
  const int pos = pos_offset + t * pos_stride;
  const float c = cos_tbl[static_cast<size_t>(pos) * half + p];
  const float s = (inverse ? -1.0f : 1.0f) * sin_tbl[static_cast<size_t>(pos) * half + p];
  const int nope = head_dim - rope_dim;
  float* head = x + static_cast<size_t>(th) * head_dim + nope + 2 * p;
  const float re = head[0];
  const float im = head[1];
  head[0] = re * c - im * s;
  head[1] = re * s + im * c;
}

__global__ void csa_pool_complete_groups_kernel(const float* x_kv,
                                                  const float* x_score,
                                                  int head_dim,
                                                  int ratio,
                                                  int start_group,
                                                  int n_groups,
                                                  float* out_unnorm) {
  const int g = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  if (g >= n_groups || d >= head_dim) return;
  const int base_t = g * ratio;
  float max_s = -INFINITY;
  for (int r = 0; r < ratio; ++r) {
    const float sc = x_score[static_cast<size_t>(base_t + r) * head_dim + d];
    if (sc > max_s) max_s = sc;
  }
  double denom = 0.0;
  double acc = 0.0;
  for (int r = 0; r < ratio; ++r) {
    const double w = exp(static_cast<double>(x_score[static_cast<size_t>(base_t + r) * head_dim + d]) -
                         static_cast<double>(max_s));
    denom += w;
    acc += w * static_cast<double>(x_kv[static_cast<size_t>(base_t + r) * head_dim + d]);
  }
  out_unnorm[static_cast<size_t>(start_group + g) * head_dim + d] = static_cast<float>(acc / denom);
}

__global__ void csa_step_slot_kernel(const float* x_kv,
                                     const float* x_score,
                                     int head_dim,
                                     int ratio,
                                     int pos,
                                     float* partial_kv,
                                     float* partial_score,
                                     float* out_unnorm,
                                     bool pool_now) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= head_dim) return;
  const int slot = pos % ratio;
  partial_kv[static_cast<size_t>(slot) * head_dim + d] = x_kv[d];
  partial_score[static_cast<size_t>(slot) * head_dim + d] = x_score[d];
  if (pool_now) {
    float max_s = -INFINITY;
    for (int r = 0; r < ratio; ++r) {
      const float sc = partial_score[static_cast<size_t>(r) * head_dim + d];
      if (sc > max_s) max_s = sc;
    }
    double denom = 0.0;
    double acc = 0.0;
    for (int r = 0; r < ratio; ++r) {
      const double w = exp(static_cast<double>(partial_score[static_cast<size_t>(r) * head_dim + d]) -
                           static_cast<double>(max_s));
      denom += w;
      acc += w * static_cast<double>(partial_kv[static_cast<size_t>(r) * head_dim + d]);
    }
    out_unnorm[d] = static_cast<float>(acc / denom);
  }
}

__global__ void select_candidate_blocks_kernel(const float* scores,
                                               int rows,
                                               int width,
                                               int fixed_compress_vis,
                                               const int* compress_vis_per_row,
                                               int topk_blocks,
                                               int block_size,
                                               uint8_t* out_mask) {
  const int r = blockIdx.x;
  if (r >= rows || threadIdx.x != 0) return;
  uint8_t* dst = out_mask + static_cast<size_t>(r) * width;
  for (int i = 0; i < width; ++i) dst[i] = 0U;
  const int comp_len = (compress_vis_per_row != nullptr) ? compress_vis_per_row[r] : fixed_compress_vis;
  if (width <= 0 || comp_len <= 0 || topk_blocks <= 0 || block_size <= 0) return;

  const float* row = scores + static_cast<size_t>(r) * width;
  const int num_blocks = (width + block_size - 1) / block_size;
  const int last_block = (std::min(comp_len, width) - 1) / block_size;
  const int keep_blocks = std::min(topk_blocks, num_blocks);

  for (int pick = 0; pick < keep_blocks; ++pick) {
    int best_b = -1;
    float best_val = -INFINITY;
    for (int b = 0; b < num_blocks; ++b) {
      const int b_start = b * block_size;
      if (dst[b_start] != 0U) continue;
      const int b_end = std::min(width, b_start + block_size);
      float bmax = -INFINITY;
      if (b == last_block) {
        bmax = 1e30f;
      } else {
        for (int pos = b_start; pos < b_end; ++pos) {
          if (row[pos] > bmax) bmax = row[pos];
        }
      }
      if (bmax > -INFINITY && (best_b < 0 || bmax > best_val)) {
        best_b = b;
        best_val = bmax;
      }
    }
    if (best_b < 0) break;
    const int b_start = best_b * block_size;
    const int b_end = std::min(width, b_start + block_size);
    for (int pos = b_start; pos < b_end; ++pos) dst[pos] = 1U;
  }
}

__global__ void lightning_indexer_scores_kernel(const float* q,
                                                  const float* k,
                                                  const float* proj_w,
                                                  const uint8_t* cand_mask,
                                                  int seq_len,
                                                  int compress_total,
                                                  int n_heads,
                                                  int idx_dim,
                                                  int start_pos,
                                                  int ratio,
                                                  double weight_scale,
                                                  float* scores_out) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= seq_len || c >= compress_total) return;
  const int comp_vis = (start_pos + t + 1) / ratio;
  float score = -INFINITY;
  if (c < comp_vis &&
      (cand_mask == nullptr || cand_mask[static_cast<size_t>(t) * compress_total + c] != 0U)) {
    const float* kc = k + static_cast<size_t>(c) * idx_dim;
    const float* pw = proj_w + static_cast<size_t>(t) * n_heads;
    double sum = 0.0;
    for (int h = 0; h < n_heads; ++h) {
      const float* qth = q + (static_cast<size_t>(t) * n_heads + h) * idx_dim;
      double dot = 0.0;
      for (int d = 0; d < idx_dim; ++d) {
        dot += static_cast<double>(qth[d]) * static_cast<double>(kc[d]);
      }
      if (dot > 0.0) {
        sum += dot * (static_cast<double>(pw[h]) * weight_scale);
      }
    }
    score = static_cast<float>(sum);
  }
  scores_out[static_cast<size_t>(t) * compress_total + c] = score;
}

__global__ void lightning_indexer_topk_sort_kernel(const float* scores,
                                                     int seq_len,
                                                     int compress_total,
                                                     int start_pos,
                                                     int ratio,
                                                     int topk,
                                                     int kv_offset,
                                                     int* out_idxs) {
  const int t = blockIdx.x;
  if (t >= seq_len || threadIdx.x != 0) return;
  const float* s = scores + static_cast<size_t>(t) * compress_total;
  int* dst = out_idxs + static_cast<size_t>(t) * topk;
  const int comp_vis = (start_pos + t + 1) / ratio;

  for (int j = 0; j < topk; ++j) dst[j] = -1;
  int kept = 0;
  for (int pick = 0; pick < topk; ++pick) {
    int best_c = -1;
    float best_v = -INFINITY;
    for (int c = 0; c < comp_vis && c < compress_total; ++c) {
      bool used = false;
      for (int p = 0; p < kept; ++p) {
        if (dst[p] == c) {
          used = true;
          break;
        }
      }
      if (used || !isfinite(s[c])) continue;
      if (best_c < 0 || s[c] > best_v) {
        best_c = c;
        best_v = s[c];
      }
    }
    if (best_c < 0) break;
    dst[kept++] = best_c;
  }
  // Simple insertion sort of `kept` indices into ascending order + add kv_offset.
  for (int i = 1; i < kept; ++i) {
    const int key = dst[i];
    int j = i - 1;
    while (j >= 0 && dst[j] > key) {
      dst[j + 1] = dst[j];
      --j;
    }
    dst[j + 1] = key;
  }
  for (int i = 0; i < kept; ++i) dst[i] += kv_offset;
}

__global__ void sparse_attn_with_sink_kernel(const float* q,
                                               const float* kv,
                                               const float* attn_sink,
                                               const int* topk_idxs,
                                               int seq_len,
                                               int n_heads,
                                               int head_dim,
                                               int kv_total,
                                               int topk_width,
                                               float softmax_scale,
                                               float* out) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  if (t >= seq_len || h >= n_heads) return;

  const float* qth = q + (static_cast<size_t>(t) * n_heads + h) * head_dim;
  float* oth = out + (static_cast<size_t>(t) * n_heads + h) * head_dim;
  const int* r_idxs = topk_idxs + static_cast<size_t>(t) * topk_width;

  __shared__ float s_logits[2048];
  __shared__ double s_max_logit;
  __shared__ int s_has_valid;

  if (threadIdx.x == 0) {
    s_max_logit = -INFINITY;
    s_has_valid = 0;
  }
  __syncthreads();

  for (int k = 0; k < topk_width; ++k) {
    const int idx = r_idxs[k];
    if (idx < 0 || idx >= kv_total) {
      if (k < 2048 && threadIdx.x == 0) s_logits[k] = -INFINITY;
      __syncthreads();
      continue;
    }
    const float* kv_i = kv + static_cast<size_t>(idx) * head_dim;
    double partial = 0.0;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      partial += static_cast<double>(qth[d]) * static_cast<double>(kv_i[d]);
    }
    const double dot = block_reduce_sum_f64(partial);
    if (threadIdx.x == 0) {
      const double sc = dot * static_cast<double>(softmax_scale);
      if (k < 2048) s_logits[k] = static_cast<float>(sc);
      if (!s_has_valid || sc > s_max_logit) {
        s_max_logit = sc;
        s_has_valid = 1;
      }
    }
    __syncthreads();
  }

  if (s_has_valid == 0) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) oth[d] = 0.0f;
    return;
  }

  const double max_all = fmax(s_max_logit, static_cast<double>(attn_sink[h]));
  const double sink_w = exp(static_cast<double>(attn_sink[h]) - max_all);

  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    double denom = sink_w;
    double acc = 0.0;
    for (int k = 0; k < topk_width; ++k) {
      const int idx = r_idxs[k];
      if (idx < 0 || idx >= kv_total) continue;
      double sc = 0.0;
      if (k < 2048) {
        sc = static_cast<double>(s_logits[k]);
      } else {
        const float* kv_i = kv + static_cast<size_t>(idx) * head_dim;
        double dot = 0.0;
        for (int u = 0; u < head_dim; ++u) dot += static_cast<double>(qth[u]) * static_cast<double>(kv_i[u]);
        sc = dot * static_cast<double>(softmax_scale);
      }
      const double w = exp(sc - max_all);
      denom += w;
      acc += w * static_cast<double>(kv[static_cast<size_t>(idx) * head_dim + d]);
    }
    oth[d] = static_cast<float>(acc / denom);
  }
}

__global__ void moe_route_sqrtsoftplus_kernel(const float* logits,
                                              const float* bias,
                                              int rows,
                                              int n_experts,
                                              int topk,
                                              bool norm_topk_prob,
                                              float route_scale,
                                              int32_t* out_indices,
                                              float* out_weights) {
  const int t = blockIdx.x;
  if (t >= rows || threadIdx.x != 0) return;
  const float* lg = logits + static_cast<size_t>(t) * n_experts;
  int32_t* dst_idx = out_indices + static_cast<size_t>(t) * topk;
  float* dst_w = out_weights + static_cast<size_t>(t) * topk;

  for (int j = 0; j < topk; ++j) {
    dst_idx[j] = -1;
    dst_w[j] = 0.0f;
  }

  for (int j = 0; j < topk; ++j) {
    int best_e = -1;
    float best_biased = -INFINITY;
    float best_raw = 0.0f;
    for (int e = 0; e < n_experts; ++e) {
      bool used = false;
      for (int p = 0; p < j; ++p) {
        if (dst_idx[p] == e) {
          used = true;
          break;
        }
      }
      if (used) continue;
      const float x = lg[e];
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      const float sc = sqrtf(sp);
      const float biased = sc + ((bias != nullptr) ? bias[e] : 0.0f);
      if (best_e < 0 || biased > best_biased) {
        best_e = e;
        best_biased = biased;
        best_raw = sc;
      }
    }
    if (best_e < 0) break;
    dst_idx[j] = best_e;
    dst_w[j] = best_raw;
  }

  if (norm_topk_prob && topk > 1) {
    float sum = 0.0f;
    for (int j = 0; j < topk; ++j) sum += dst_w[j];
    const float denom = sum + 1e-20f;
    for (int j = 0; j < topk; ++j) dst_w[j] /= denom;
  }
  for (int j = 0; j < topk; ++j) dst_w[j] *= route_scale;
}

__global__ void clamp_swiglu_kernel(const float* gate,
                                    const float* up,
                                    int n,
                                    float swiglu_limit,
                                    float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g = gate[i];
  float u = up[i];
  if (swiglu_limit > 0.0f) {
    if (u < -swiglu_limit) u = -swiglu_limit;
    if (u > swiglu_limit) u = swiglu_limit;
    if (g > swiglu_limit) g = swiglu_limit;
  }
  const float silu = g * sigmoid_dev(g);
  out[i] = silu * u;
}

__global__ void add_f32_kernel(const float* a, const float* b, int n, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

__global__ void mul_f32_kernel(const float* a, const float* b, int n, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] * b[i];
}

__global__ void scale_f32_kernel(float* x, int n, float alpha) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= alpha;
}

__global__ void split_engram_kv_kernel(const float* kv_all, int rows, int hc_mult, int dim, float* out_k, float* out_v) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot_dim = (hc_mult + 1) * dim;
  if (t >= rows || c >= tot_dim) return;
  const float val = kv_all[static_cast<size_t>(t) * tot_dim + c];
  if (c < hc_mult * dim) {
    out_k[static_cast<size_t>(t) * (hc_mult * dim) + c] = val;
  } else {
    out_v[static_cast<size_t>(t) * dim + (c - hc_mult * dim)] = val;
  }
}

__global__ void repeat_tokens_to_hc_kernel(const float* tok_emb, int T, int hc_mult, int dim, float* h_stream) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T || d >= dim) return;
  const float v = tok_emb[static_cast<size_t>(t) * dim + d];
  for (int h = 0; h < hc_mult; ++h) {
    h_stream[(static_cast<size_t>(t) * hc_mult + h) * dim + d] = v;
  }
}

struct GpuMemTracker {
  uint64_t live = 0;
  uint64_t peak = 0;
  void on_alloc(uint64_t bytes) {
    live += bytes;
    if (live > peak) peak = live;
  }
  void on_free(uint64_t bytes) { live = (live >= bytes) ? (live - bytes) : 0; }
};

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;
  uint64_t bytes = 0;
  GpuMemTracker* tracker = nullptr;

  DevBuf() = default;
  ~DevBuf() { reset(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count), bytes(o.bytes), tracker(o.tracker) {
    o.ptr = nullptr; o.count = 0; o.bytes = 0; o.tracker = nullptr;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      reset();
      ptr = o.ptr; count = o.count; bytes = o.bytes; tracker = o.tracker;
      o.ptr = nullptr; o.count = 0; o.bytes = 0; o.tracker = nullptr;
    }
    return *this;
  }

  void reset() {
    if (ptr != nullptr) {
      (void)cudaFree(ptr);
      if (tracker) tracker->on_free(bytes);
      ptr = nullptr;
      count = 0;
      bytes = 0;
    }
  }

  cudaError_t alloc(size_t n, GpuMemTracker* tr = nullptr) {
    reset();
    count = n;
    bytes = static_cast<uint64_t>(n) * sizeof(T);
    tracker = tr;
    if (bytes == 0) return cudaSuccess;
    const cudaError_t st = cudaMalloc(&ptr, bytes);
    if (st != cudaSuccess) {
      count = 0;
      bytes = 0;
      return st;
    }
    if (tracker) tracker->on_alloc(bytes);
    return cudaSuccess;
  }

  cudaError_t upload(const std::vector<T>& host, GpuMemTracker* tr = nullptr, cudaStream_t /*stream*/ = nullptr) {
    const cudaError_t st = alloc(host.size(), tr);
    if (st != cudaSuccess || bytes == 0) return st;
    return cudaMemcpy(ptr, host.data(), bytes, cudaMemcpyHostToDevice);
  }

  cudaError_t upload_tensor(const DeepSeekTensorSlice& t, GpuMemTracker* tr = nullptr, cudaStream_t /*stream*/ = nullptr) {
    static_assert(sizeof(T) == 1);
    const cudaError_t st = alloc(t.raw_bytes.size(), tr);
    if (st != cudaSuccess || bytes == 0) return st;
    return cudaMemcpy(ptr, t.raw_bytes.data(), bytes, cudaMemcpyHostToDevice);
  }

  cudaError_t download(std::vector<T>* out, cudaStream_t stream = nullptr) const {
    out->resize(count);
    if (bytes == 0) return cudaSuccess;
    if (stream) return cudaMemcpyAsync(out->data(), ptr, bytes, cudaMemcpyDeviceToHost, stream);
    return cudaMemcpy(out->data(), ptr, bytes, cudaMemcpyDeviceToHost);
  }
};

bool check_cuda(cudaError_t st, const char* what, std::string* err) {
  if (st == cudaSuccess) return true;
  if (err) *err = std::string(what) + ": " + cudaGetErrorString(st);
  return false;
}

template <bool kInputBf16, bool kOutputBf16>
cudaError_t launch_ggml_linear_impl(GgmlType type,
                                    const void* d_w_raw,
                                    const void* d_x,
                                    int m,
                                    int out_f,
                                    int in_f,
                                    int o_groups,
                                    int o_lora_rank,
                                    void* d_out,
                                    cudaStream_t stream) {
  if (!ggml_type_gpu_supported(type)) return cudaErrorNotSupported;
  if (m <= 0 || out_f <= 0 || in_f <= 0) return cudaSuccess;
  const uint64_t rb = compute_tensor_bytes(type, {static_cast<uint64_t>(in_f)});
  if (rb == 0) return cudaErrorInvalidValue;
  constexpr int kWarpsPerBlock = 4;
  dim3 block(32 * kWarpsPerBlock);
  dim3 grid((out_f + kWarpsPerBlock - 1) / kWarpsPerBlock, m);
  ggml_linear_warp_kernel<kInputBf16, kOutputBf16><<<grid, block, 0, stream>>>(
      type, static_cast<const uint8_t*>(d_w_raw), rb, d_x, m, out_f, in_f, o_groups, o_lora_rank, d_out);
  return cudaGetLastError();
}

}  // namespace

bool ggml_type_gpu_supported(GgmlType t) noexcept {
  switch (t) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::Q8_0:
    case GgmlType::MXFP4:
    case GgmlType::IQ4_NL:
    case GgmlType::Q5_K:
    case GgmlType::Q6_K:
    case GgmlType::IQ2_XXS:
    case GgmlType::IQ2_S:
    case GgmlType::IQ3_XXS:
    case GgmlType::IQ3_S:
    case GgmlType::HF_FP8_E4M3_UE8M0:
    case GgmlType::HF_NVFP4_G16:
      return true;
    default:
      return false;
  }
}

cudaError_t launch_ggml_dequant_row(GgmlType type,
                                    const void* d_raw,
                                    int64_t n_elems,
                                    float* d_out,
                                    cudaStream_t stream) {
  if (!ggml_type_gpu_supported(type)) return cudaErrorNotSupported;
  if (n_elems <= 0) return cudaSuccess;
  const uint64_t rb = compute_tensor_bytes(type, {static_cast<uint64_t>(n_elems)});
  dequant_ggml_rows_kernel<<<1, 256, 0, stream>>>(
      type, static_cast<const uint8_t*>(d_raw), rb, nullptr, nullptr, 1, 1, n_elems, d_out);
  return cudaGetLastError();
}

cudaError_t launch_ggml_linear_f32(GgmlType type,
                                   const void* d_w_raw,
                                   const float* d_x,
                                   int m,
                                   int out_f,
                                   int in_f,
                                   float* d_out,
                                   cudaStream_t stream) {
  return launch_ggml_linear_impl<false, false>(type, d_w_raw, d_x, m, out_f, in_f, 0, 0, d_out, stream);
}

cudaError_t launch_ggml_linear_bf16(GgmlType type,
                                    const void* d_w_raw,
                                    const uint16_t* d_x_bf16,
                                    int m,
                                    int out_f,
                                    int in_f,
                                    uint16_t* d_out_bf16,
                                    cudaStream_t stream) {
  return launch_ggml_linear_impl<true, true>(type, d_w_raw, d_x_bf16, m, out_f, in_f, 0, 0, d_out_bf16, stream);
}

cudaError_t launch_ggml_grouped_wo_a_f32(GgmlType type,
                                         const void* d_w_raw,
                                         const float* d_x,
                                         int m,
                                         int o_groups,
                                         int o_lora_rank,
                                         int group_in_dim,
                                         float* d_out,
                                         cudaStream_t stream) {
  return launch_ggml_linear_impl<false, false>(
      type, d_w_raw, d_x, m, o_groups * o_lora_rank, group_in_dim, o_groups, o_lora_rank, d_out, stream);
}

cudaError_t launch_rmsnorm_f32(const float* d_x,
                               const float* d_weight,
                               int rows,
                               int dim,
                               double eps,
                               float* d_out,
                               cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return cudaSuccess;
  rmsnorm_kernel<<<rows, 256, 0, stream>>>(d_x, d_weight, rows, dim, eps, d_out);
  return cudaGetLastError();
}

cudaError_t launch_hc_split_sinkhorn_f32(const float* d_mixes,
                                         const float* d_hc_scale,
                                         const float* d_hc_base,
                                         int rows,
                                         int hc_mult,
                                         int sinkhorn_iters,
                                         float hc_eps,
                                         float* d_pre,
                                         float* d_post,
                                         float* d_comb,
                                         cudaStream_t stream) {
  if (rows <= 0 || hc_mult <= 0 || hc_mult > 8) return cudaErrorInvalidValue;
  hc_split_sinkhorn_kernel<<<rows, 32, 0, stream>>>(
      d_mixes, d_hc_scale, d_hc_base, rows, hc_mult, sinkhorn_iters, hc_eps, d_pre, d_post, d_comb);
  return cudaGetLastError();
}

cudaError_t launch_hc_pre_f32(const float* d_x,
                              const float* d_pre,
                              int rows,
                              int hc_mult,
                              int dim,
                              float* d_out,
                              cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return cudaSuccess;
  dim3 grid((dim + 255) / 256, rows);
  hc_pre_kernel<<<grid, 256, 0, stream>>>(d_x, d_pre, rows, hc_mult, dim, d_out);
  return cudaGetLastError();
}

cudaError_t launch_hc_post_f32(const float* d_x,
                               const float* d_res,
                               const float* d_post,
                               const float* d_comb,
                               int rows,
                               int hc_mult,
                               int dim,
                               float* d_out,
                               cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return cudaSuccess;
  dim3 grid((dim + 255) / 256, rows);
  hc_post_kernel<<<grid, 256, 0, stream>>>(d_x, d_res, d_post, d_comb, rows, hc_mult, dim, d_out);
  return cudaGetLastError();
}

cudaError_t launch_engram_gate_f32(const float* d_x,
                                   const float* d_key,
                                   const float* d_val,
                                   const float* d_weight_qk,
                                   const uint8_t* d_mask,
                                   int rows,
                                   int hc_mult,
                                   int dim,
                                   double rms_eps,
                                   float clamp_value,
                                   float* d_out,
                                   float* d_gates,
                                   cudaStream_t stream) {
  if (rows <= 0 || hc_mult <= 0 || dim <= 0) return cudaSuccess;
  engram_gate_kernel<<<rows * hc_mult, 256, 0, stream>>>(
      d_x, d_key, d_val, d_weight_qk, d_mask, rows, hc_mult, dim, rms_eps, clamp_value, d_out, d_gates);
  return cudaGetLastError();
}

cudaError_t launch_apply_rope_norm_f32(float* d_x,
                                       const float* d_cos,
                                       const float* d_sin,
                                       int seq_len,
                                       int n_heads,
                                       int head_dim,
                                       int rope_dim,
                                       int pos_offset,
                                       int pos_stride,
                                       bool inverse,
                                       cudaStream_t stream) {
  if (seq_len <= 0 || n_heads <= 0 || rope_dim <= 0) return cudaSuccess;
  const int half = rope_dim >> 1;
  dim3 grid(seq_len * n_heads, (half + 63) / 64);
  apply_rope_norm_kernel<<<grid, 64, 0, stream>>>(
      d_x, d_cos, d_sin, seq_len, n_heads, head_dim, rope_dim, pos_offset, pos_stride, inverse);
  return cudaGetLastError();
}

cudaError_t launch_csa_compress_pool_f32(const float* d_x_kv,
                                         const float* d_x_score,
                                         const float* d_norm_w,
                                         int seq_len,
                                         int head_dim,
                                         int ratio,
                                         int start_pos,
                                         double eps,
                                         float* d_partial_kv,
                                         float* d_partial_score,
                                         float* d_out_latents,
                                         int* out_groups,
                                         cudaStream_t stream) {
  *out_groups = 0;
  if (seq_len <= 0 || ratio <= 0) return cudaSuccess;
  if (ratio == 1) {
    *out_groups = seq_len;
    return launch_rmsnorm_f32(d_x_kv, d_norm_w, seq_len, head_dim, eps, d_out_latents, stream);
  }
  if (start_pos == 0) {
    const int n_groups = seq_len / ratio;
    if (n_groups > 0) {
      dim3 grid(n_groups, (head_dim + 255) / 256);
      csa_pool_complete_groups_kernel<<<grid, 256, 0, stream>>>(
          d_x_kv, d_x_score, head_dim, ratio, 0, n_groups, d_out_latents);
      const cudaError_t st = cudaGetLastError();
      if (st != cudaSuccess) return st;
    }
    const int tail_start = std::max(0, seq_len - ratio);
    const size_t row_bytes = static_cast<size_t>(head_dim) * sizeof(float);
    for (int t = tail_start; t < seq_len; ++t) {
      const int slot = t % ratio;
      cudaError_t st = cudaMemcpyAsync(d_partial_kv + static_cast<size_t>(slot) * head_dim,
                                       d_x_kv + static_cast<size_t>(t) * head_dim,
                                       row_bytes,
                                       cudaMemcpyDeviceToDevice,
                                       stream);
      if (st != cudaSuccess) return st;
      st = cudaMemcpyAsync(d_partial_score + static_cast<size_t>(slot) * head_dim,
                           d_x_score + static_cast<size_t>(t) * head_dim,
                           row_bytes,
                           cudaMemcpyDeviceToDevice,
                           stream);
      if (st != cudaSuccess) return st;
    }
    *out_groups = n_groups;
    if (n_groups > 0) {
      return launch_rmsnorm_f32(d_out_latents, d_norm_w, n_groups, head_dim, eps, d_out_latents, stream);
    }
    return cudaSuccess;
  }

  // Sequential single-token or multi-token decode update.
  int produced = 0;
  for (int t = 0; t < seq_len; ++t) {
    const int pos = start_pos + t;
    const bool pool_now = ((pos + 1) % ratio) == 0;
    csa_step_slot_kernel<<<(head_dim + 255) / 256, 256, 0, stream>>>(
        d_x_kv + static_cast<size_t>(t) * head_dim,
        d_x_score + static_cast<size_t>(t) * head_dim,
        head_dim,
        ratio,
        pos,
        d_partial_kv,
        d_partial_score,
        d_out_latents + static_cast<size_t>(produced) * head_dim,
        pool_now);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) return st;
    if (pool_now) ++produced;
  }
  *out_groups = produced;
  if (produced > 0) {
    return launch_rmsnorm_f32(d_out_latents, d_norm_w, produced, head_dim, eps, d_out_latents, stream);
  }
  return cudaSuccess;
}

cudaError_t launch_select_candidate_blocks(const float* d_scores,
                                           int rows,
                                           int width,
                                           int fixed_compress_vis,
                                           const int* d_compress_vis_per_row,
                                           int topk_blocks,
                                           int block_size,
                                           uint8_t* d_out_mask,
                                           cudaStream_t stream) {
  if (rows <= 0 || width <= 0) return cudaSuccess;
  select_candidate_blocks_kernel<<<rows, 1, 0, stream>>>(
      d_scores, rows, width, fixed_compress_vis, d_compress_vis_per_row, topk_blocks, block_size, d_out_mask);
  return cudaGetLastError();
}

cudaError_t launch_lightning_indexer_step_f32(const float* d_q,
                                              const float* d_k,
                                              const float* d_proj_w,
                                              const uint8_t* d_cand_mask,
                                              int seq_len,
                                              int compress_total,
                                              int n_heads,
                                              int idx_dim,
                                              int start_pos,
                                              int ratio,
                                              int index_topk,
                                              int kv_offset,
                                              int* d_out_idxs,
                                              int* out_topk,
                                              cudaStream_t stream) {
  if (compress_total <= 0 || index_topk <= 0 || seq_len <= 0) {
    if (out_topk != nullptr) *out_topk = 0;
    return cudaSuccess;
  }
  const int topk = std::min(index_topk, compress_total);
  if (out_topk != nullptr) *out_topk = topk;
  float* d_scores = nullptr;
  const size_t sc_bytes = static_cast<size_t>(seq_len) * compress_total * sizeof(float);
  cudaError_t st = cudaMalloc(&d_scores, sc_bytes);
  if (st != cudaSuccess) return st;

  const double weight_scale =
      (1.0 / std::sqrt(static_cast<double>(idx_dim))) * (1.0 / std::sqrt(static_cast<double>(n_heads)));
  dim3 grid((compress_total + 127) / 128, seq_len);
  lightning_indexer_scores_kernel<<<grid, 128, 0, stream>>>(
      d_q, d_k, d_proj_w, d_cand_mask, seq_len, compress_total, n_heads, idx_dim, start_pos, ratio, weight_scale, d_scores);
  st = cudaGetLastError();
  if (st == cudaSuccess) {
    lightning_indexer_topk_sort_kernel<<<seq_len, 1, 0, stream>>>(
        d_scores, seq_len, compress_total, start_pos, ratio, topk, kv_offset, d_out_idxs);
    st = cudaGetLastError();
  }
  cudaFree(d_scores);
  return st;
}

cudaError_t launch_sparse_attn_with_sink_f32(const float* d_q,
                                              const float* d_kv,
                                              const float* d_attn_sink,
                                              const int* d_topk_idxs,
                                              int seq_len,
                                              int n_heads,
                                              int head_dim,
                                              int kv_total,
                                              int topk_width,
                                              float softmax_scale,
                                              float* d_out,
                                              cudaStream_t stream) {
  if (seq_len <= 0 || n_heads <= 0) return cudaSuccess;
  dim3 grid(seq_len, n_heads);
  sparse_attn_with_sink_kernel<<<grid, 128, 0, stream>>>(
      d_q, d_kv, d_attn_sink, d_topk_idxs, seq_len, n_heads, head_dim, kv_total, topk_width, softmax_scale, d_out);
  return cudaGetLastError();
}

cudaError_t launch_moe_route_sqrtsoftplus_f32(const float* d_logits,
                                              const float* d_bias,
                                              int rows,
                                              int n_experts,
                                              int topk,
                                              bool norm_topk_prob,
                                              float route_scale,
                                              int32_t* d_out_indices,
                                              float* d_out_weights,
                                              cudaStream_t stream) {
  if (rows <= 0 || n_experts <= 0) return cudaSuccess;
  moe_route_sqrtsoftplus_kernel<<<rows, 1, 0, stream>>>(
      d_logits, d_bias, rows, n_experts, topk, norm_topk_prob, route_scale, d_out_indices, d_out_weights);
  return cudaGetLastError();
}

cudaError_t launch_clamp_swiglu_f32(const float* d_gate,
                                    const float* d_up,
                                    int total_elems,
                                    float swiglu_limit,
                                    float* d_out,
                                    cudaStream_t stream) {
  if (total_elems <= 0) return cudaSuccess;
  clamp_swiglu_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(d_gate, d_up, total_elems, swiglu_limit, d_out);
  return cudaGetLastError();
}

namespace {

struct LayerDeviceWeights {
  DevBuf<uint8_t> attn_norm, attn_q_a, attn_q_a_norm, attn_q_b, attn_kv, attn_kv_a_norm;
  DevBuf<uint8_t> attn_sinks, attn_output_a, attn_output_b;
  DevBuf<uint8_t> hc_attn_fn, hc_attn_base, hc_attn_scale;
  DevBuf<uint8_t> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
  DevBuf<uint8_t> attn_compressor_norm, attn_compressor_kv, attn_compressor_gate;
  DevBuf<uint8_t> indexer_k_norm, indexer_attn_k, indexer_attn_q_b, indexer_proj;
  DevBuf<uint8_t> engram_wkv;
  DevBuf<float> engram_weight_qk;
  DevBuf<uint8_t> ffn_norm, ffn_gate_inp, ffn_exp_probs_b;
  DevBuf<uint8_t> ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
  DevBuf<uint8_t> ffn_gate_exps, ffn_up_exps, ffn_down_exps;

  // Persistent GPU caches across steps.
  DevBuf<float> window_kv_cache;
  DevBuf<float> compress_kv_cache;
  DevBuf<float> comp_partial_kv;
  DevBuf<float> comp_partial_score;
  DevBuf<float> indexer_k_cache;
  int win_len_seen = 0;
  int comp_len_seen = 0;
};

struct GpuSharedAttn {
  const float* d_compress_kv = nullptr;
  const float* d_index_k = nullptr;
  DevBuf<int32_t> topk_idxs;
  int topk_width = 0;
};

bool upload_f32_tensor(const DeepSeekTensorSlice& t, DevBuf<uint8_t>* dst, GpuMemTracker* tr, cudaStream_t stream, std::string* err) {
  if (t.ggml_type == GgmlType::F32) {
    return check_cuda(dst->upload_tensor(t, tr, stream), t.name.c_str(), err);
  }
  std::vector<float> vals;
  if (!t.dequantize_all(&vals, err)) return false;
  std::vector<uint8_t> bytes(vals.size() * sizeof(float));
  std::memcpy(bytes.data(), vals.data(), bytes.size());
  return check_cuda(dst->upload(bytes, tr, stream), t.name.c_str(), err);
}

bool upload_layer_weights(const DeepSeekV41Config& cfg,
                          const DeepSeekLayerWeightsHost& lw,
                          int T,
                          LayerDeviceWeights* dst,
                          GpuMemTracker* tr,
                          cudaStream_t stream,
                          std::string* err) {
  if (!upload_f32_tensor(lw.attn_norm, &dst->attn_norm, tr, stream, err) ||
      !check_cuda(dst->attn_q_a.upload_tensor(lw.attn_q_a, tr, stream), "attn_q_a", err) ||
      !upload_f32_tensor(lw.attn_q_a_norm, &dst->attn_q_a_norm, tr, stream, err) ||
      !check_cuda(dst->attn_q_b.upload_tensor(lw.attn_q_b, tr, stream), "attn_q_b", err) ||
      !check_cuda(dst->attn_kv.upload_tensor(lw.attn_kv, tr, stream), "attn_kv", err) ||
      !upload_f32_tensor(lw.attn_kv_a_norm, &dst->attn_kv_a_norm, tr, stream, err) ||
      !upload_f32_tensor(lw.attn_sinks, &dst->attn_sinks, tr, stream, err) ||
      !check_cuda(dst->attn_output_a.upload_tensor(lw.attn_output_a, tr, stream), "attn_output_a", err) ||
      !check_cuda(dst->attn_output_b.upload_tensor(lw.attn_output_b, tr, stream), "attn_output_b", err) ||
      !check_cuda(dst->hc_attn_fn.upload_tensor(lw.hc_attn_fn, tr, stream), "hc_attn_fn", err) ||
      !upload_f32_tensor(lw.hc_attn_base, &dst->hc_attn_base, tr, stream, err) ||
      !upload_f32_tensor(lw.hc_attn_scale, &dst->hc_attn_scale, tr, stream, err) ||
      !check_cuda(dst->hc_ffn_fn.upload_tensor(lw.hc_ffn_fn, tr, stream), "hc_ffn_fn", err) ||
      !upload_f32_tensor(lw.hc_ffn_base, &dst->hc_ffn_base, tr, stream, err) ||
      !upload_f32_tensor(lw.hc_ffn_scale, &dst->hc_ffn_scale, tr, stream, err) ||
      !upload_f32_tensor(lw.ffn_norm, &dst->ffn_norm, tr, stream, err) ||
      !check_cuda(dst->ffn_gate_inp.upload_tensor(lw.ffn_gate_inp, tr, stream), "ffn_gate_inp", err) ||
      !upload_f32_tensor(lw.ffn_exp_probs_b, &dst->ffn_exp_probs_b, tr, stream, err) ||
      !check_cuda(dst->ffn_gate_shexp.upload_tensor(lw.ffn_gate_shexp, tr, stream), "ffn_gate_shexp", err) ||
      !check_cuda(dst->ffn_up_shexp.upload_tensor(lw.ffn_up_shexp, tr, stream), "ffn_up_shexp", err) ||
      !check_cuda(dst->ffn_down_shexp.upload_tensor(lw.ffn_down_shexp, tr, stream), "ffn_down_shexp", err) ||
      !check_cuda(dst->ffn_gate_exps.upload_tensor(lw.ffn_gate_exps, tr, stream), "ffn_gate_exps", err) ||
      !check_cuda(dst->ffn_up_exps.upload_tensor(lw.ffn_up_exps, tr, stream), "ffn_up_exps", err) ||
      !check_cuda(dst->ffn_down_exps.upload_tensor(lw.ffn_down_exps, tr, stream), "ffn_down_exps", err)) {
    return false;
  }
  if (lw.is_kv_source) {
    if (!upload_f32_tensor(lw.attn_compressor_norm, &dst->attn_compressor_norm, tr, stream, err) ||
        !check_cuda(dst->attn_compressor_kv.upload_tensor(lw.attn_compressor_kv, tr, stream), "comp_kv", err) ||
        (lw.compress_ratio > 1 && !check_cuda(dst->attn_compressor_gate.upload_tensor(lw.attn_compressor_gate, tr, stream), "comp_gate", err)) ||
        !upload_f32_tensor(lw.indexer_k_norm, &dst->indexer_k_norm, tr, stream, err) ||
        !check_cuda(dst->indexer_attn_k.upload_tensor(lw.indexer_attn_k, tr, stream), "indexer_attn_k", err)) {
      return false;
    }
  }
  if (lw.is_index_source) {
    if (!check_cuda(dst->indexer_attn_q_b.upload_tensor(lw.indexer_attn_q_b, tr, stream), "indexer_attn_q_b", err) ||
        !check_cuda(dst->indexer_proj.upload_tensor(lw.indexer_proj, tr, stream), "indexer_proj", err)) {
      return false;
    }
  }
  if (lw.has_engram) {
    if (!check_cuda(dst->engram_wkv.upload_tensor(lw.engram_wkv, tr, stream), "engram_wkv", err)) return false;
    if (lw.schema_kind == GgufSchemaKind::SchemaB_Ple) {
      std::vector<float> gate_w;
      if (!lw.engram_gate.dequantize_all(&gate_w, err)) return false;
      if (!check_cuda(dst->engram_weight_qk.upload(gate_w, tr, stream), "engram_gate", err)) return false;
    } else {
      std::vector<float> qw, kw;
      if (!lw.engram_q.dequantize_all(&qw, err) || !lw.engram_k.dequantize_all(&kw, err)) return false;
      DevBuf<float> dq, dk;
      if (!check_cuda(dq.upload(qw, tr, stream), "eq", err) ||
          !check_cuda(dk.upload(kw, tr, stream), "ek", err) ||
          !check_cuda(dst->engram_weight_qk.alloc(qw.size(), tr), "ewqk", err)) {
        return false;
      }
      mul_f32_kernel<<<(static_cast<int>(qw.size()) + 255) / 256, 256, 0, stream>>>(
          dq.ptr, dk.ptr, static_cast<int>(qw.size()), dst->engram_weight_qk.ptr);
      if (!check_cuda(cudaGetLastError(), "mul engram_qk", err)) return false;
    }
  }

  // Allocate zeroed persistent caches.
  if (!check_cuda(dst->window_kv_cache.alloc(static_cast<size_t>(cfg.sliding_window) * cfg.head_dim, tr), "wkv_cache", err) ||
      !check_cuda(cudaMemsetAsync(dst->window_kv_cache.ptr, 0, dst->window_kv_cache.bytes, stream), "memset wkv", err)) {
    return false;
  }
  if (lw.compress_ratio > 0 && lw.is_kv_source) {
    const int max_comp = std::max(1, T / lw.compress_ratio + 2);
    if (!check_cuda(dst->compress_kv_cache.alloc(static_cast<size_t>(max_comp) * cfg.head_dim, tr), "ckv_cache", err) ||
        !check_cuda(cudaMemsetAsync(dst->compress_kv_cache.ptr, 0, dst->compress_kv_cache.bytes, stream), "memset ckv", err) ||
        !check_cuda(dst->comp_partial_kv.alloc(static_cast<size_t>(lw.compress_ratio) * cfg.head_dim, tr), "cp_kv", err) ||
        !check_cuda(cudaMemsetAsync(dst->comp_partial_kv.ptr, 0, dst->comp_partial_kv.bytes, stream), "memset cp_kv", err) ||
        !check_cuda(dst->comp_partial_score.alloc(static_cast<size_t>(lw.compress_ratio) * cfg.head_dim, tr), "cp_sc", err) ||
        !check_cuda(dst->indexer_k_cache.alloc(static_cast<size_t>(max_comp) * cfg.index_head_dim, tr), "ik_cache", err) ||
        !check_cuda(cudaMemsetAsync(dst->indexer_k_cache.ptr, 0, dst->indexer_k_cache.bytes, stream), "memset ik", err)) {
      return false;
    }
    std::vector<float> neg_inf(dst->comp_partial_score.count, -std::numeric_limits<float>::infinity());
    if (!check_cuda(dst->comp_partial_score.upload(neg_inf, tr, stream), "init cp_sc", err)) return false;
  }
  return true;
}

bool run_gpu_layer_step(const DeepSeekV41Config& cfg,
                        const DeepSeekBlockBundleHost& bundle,
                        const DeepSeekLayerWeightsHost& lw,
                        LayerDeviceWeights& dlw,
                        const DevBuf<uint8_t>& d_engram_raw,
                        const std::vector<int32_t>& eg_slots_flat,  // [T * cols] for this layer's eg_slot if has_engram
                        const float* d_cos,
                        const float* d_sin,
                        int seq_len,
                        int start_pos,
                        GpuMemTracker* tr,
                        cudaStream_t stream,
                        float* d_h_stream,
                        float* d_pre_mix,
                        GpuSharedAttn* shared,
                        std::vector<int32_t>* out_exp_idxs,
                        std::vector<float>* out_exp_weights,
                        std::string* err) {
  const int dim = cfg.hidden_size;
  const int hc = cfg.hc_mult;
  const int hc_dim = hc * dim;
  const int mix_hc = (2 + hc) * hc;
  const int n_heads = cfg.num_attention_heads;
  const int head_dim = cfg.head_dim;
  const int rope_dim = cfg.qk_rope_head_dim;
  const int q_lora = cfg.q_lora_rank;
  const int o_groups = cfg.o_groups;
  const int o_lora = cfg.o_lora_rank;
  const int group_in = (n_heads * head_dim) / o_groups;
  const int inter_dim = cfg.moe_intermediate_size;
  const int win = cfg.sliding_window;

  // 1. Optional Engram.
  if (lw.has_engram) {
    const int cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
    if (eg_slots_flat.size() != bundle.token_ids.size() * static_cast<size_t>(cols)) {
      if (err) *err = "run_gpu_layer_step: missing resolved eg_slots for Engram layer";
      return false;
    }
    const int eg_dim = cfg.engram_head_dim;
    const int eg_in_dim = cols * eg_dim;

    std::vector<int32_t> step_slots(static_cast<size_t>(seq_len) * cols, -1);
    std::vector<uint8_t> step_mask(static_cast<size_t>(seq_len), 1U);
    for (int t = 0; t < seq_len; ++t) {
      const int abs_t = start_pos + t;
      step_mask[static_cast<size_t>(t)] =
          (abs_t < static_cast<int>(bundle.engram_mask.size())) ? bundle.engram_mask[static_cast<size_t>(abs_t)] : 1U;
      for (int c = 0; c < cols; ++c) {
        step_slots[static_cast<size_t>(t) * cols + c] = eg_slots_flat[static_cast<size_t>(abs_t) * cols + c];
      }
    }
    DevBuf<int32_t> d_eg_slots;
    DevBuf<uint8_t> d_eg_mask;
    DevBuf<float> d_eg_emb, d_eg_kv_all, d_eg_k, d_eg_v, d_h_next;
    if (!check_cuda(d_eg_slots.upload(step_slots, tr, stream), "eg_slots", err) ||
        !check_cuda(d_eg_mask.upload(step_mask, tr, stream), "eg_mask", err) ||
        !check_cuda(d_eg_emb.alloc(static_cast<size_t>(seq_len) * eg_in_dim, tr), "eg_emb", err) ||
        !check_cuda(d_eg_kv_all.alloc(static_cast<size_t>(seq_len) * (hc + 1) * dim, tr), "eg_kv", err) ||
        !check_cuda(d_eg_k.alloc(static_cast<size_t>(seq_len) * hc_dim, tr), "eg_k", err) ||
        !check_cuda(d_eg_v.alloc(static_cast<size_t>(seq_len) * dim, tr), "eg_v", err) ||
        !check_cuda(d_h_next.alloc(static_cast<size_t>(seq_len) * hc_dim, tr), "h_next", err)) {
      return false;
    }

    const uint64_t eg_rb = bundle.engram_embd.row_bytes();
    dequant_ggml_rows_kernel<<<seq_len * cols, 256, 0, stream>>>(
        bundle.engram_embd.ggml_type, d_engram_raw.ptr, eg_rb, d_eg_slots.ptr, d_eg_mask.ptr, cols, seq_len * cols, eg_dim, d_eg_emb.ptr);
    if (!check_cuda(cudaGetLastError(), "dequant engram rows", err) ||
        !check_cuda(launch_ggml_linear_f32(lw.engram_wkv.ggml_type, dlw.engram_wkv.ptr, d_eg_emb.ptr, seq_len, (hc + 1) * dim, eg_in_dim, d_eg_kv_all.ptr, stream), "engram wkv", err)) {
      return false;
    }
    dim3 sgrid(((hc + 1) * dim + 255) / 256, seq_len);
    split_engram_kv_kernel<<<sgrid, 256, 0, stream>>>(d_eg_kv_all.ptr, seq_len, hc, dim, d_eg_k.ptr, d_eg_v.ptr);
    if (!check_cuda(cudaGetLastError(), "split_engram_kv", err) ||
        !check_cuda(launch_engram_gate_f32(d_h_stream, d_eg_k.ptr, d_eg_v.ptr, dlw.engram_weight_qk.ptr, d_eg_mask.ptr, seq_len, hc, dim, cfg.rms_norm_eps, 1e-6f, d_h_next.ptr, nullptr, stream), "engram_gate", err) ||
        !check_cuda(cudaMemcpyAsync(d_h_stream, d_h_next.ptr, d_h_next.bytes, cudaMemcpyDeviceToDevice, stream), "copy engram out", err)) {
      return false;
    }
  }

  // Scratch buffers for this step.
  DevBuf<float> d_res, d_norm_hc, d_mixes, d_attn_pre, d_attn_post, d_attn_comb;
  DevBuf<float> d_ffn_pre, d_ffn_post, d_ffn_comb;
  DevBuf<float> d_x_sub, d_x_norm, d_qr_raw, d_qr, d_q, d_wkv_raw, d_wkv;
  if (!check_cuda(d_res.alloc(static_cast<size_t>(seq_len) * hc_dim, tr), "d_res", err) ||
      !check_cuda(d_norm_hc.alloc(static_cast<size_t>(seq_len) * hc_dim, tr), "d_norm_hc", err) ||
      !check_cuda(d_mixes.alloc(static_cast<size_t>(seq_len) * mix_hc, tr), "d_mixes", err) ||
      !check_cuda(d_attn_pre.alloc(static_cast<size_t>(seq_len) * hc, tr), "d_attn_pre", err) ||
      !check_cuda(d_attn_post.alloc(static_cast<size_t>(seq_len) * hc, tr), "d_attn_post", err) ||
      !check_cuda(d_attn_comb.alloc(static_cast<size_t>(seq_len) * hc * hc, tr), "d_attn_comb", err) ||
      !check_cuda(d_ffn_pre.alloc(static_cast<size_t>(seq_len) * hc, tr), "d_ffn_pre", err) ||
      !check_cuda(d_ffn_post.alloc(static_cast<size_t>(seq_len) * hc, tr), "d_ffn_post", err) ||
      !check_cuda(d_ffn_comb.alloc(static_cast<size_t>(seq_len) * hc * hc, tr), "d_ffn_comb", err) ||
      !check_cuda(d_x_sub.alloc(static_cast<size_t>(seq_len) * dim, tr), "d_x_sub", err) ||
      !check_cuda(d_x_norm.alloc(static_cast<size_t>(seq_len) * dim, tr), "d_x_norm", err) ||
      !check_cuda(d_qr_raw.alloc(static_cast<size_t>(seq_len) * q_lora, tr), "d_qr_raw", err) ||
      !check_cuda(d_qr.alloc(static_cast<size_t>(seq_len) * q_lora, tr), "d_qr", err) ||
      !check_cuda(d_q.alloc(static_cast<size_t>(seq_len) * n_heads * head_dim, tr), "d_q", err) ||
      !check_cuda(d_wkv_raw.alloc(static_cast<size_t>(seq_len) * head_dim, tr), "d_wkv_raw", err) ||
      !check_cuda(d_wkv.alloc(static_cast<size_t>(seq_len) * head_dim, tr), "d_wkv", err)) {
    return false;
  }

  // 2. Attention HC mix -> hc_pre(prev pre_mix) -> attn_norm.
  if (!check_cuda(cudaMemcpyAsync(d_res.ptr, d_h_stream, d_res.bytes, cudaMemcpyDeviceToDevice, stream), "cp res1", err) ||
      !check_cuda(launch_rmsnorm_f32(d_h_stream, nullptr, seq_len, hc_dim, cfg.rms_norm_eps, d_norm_hc.ptr, stream), "hc norm1", err) ||
      !check_cuda(launch_ggml_linear_f32(lw.hc_attn_fn.ggml_type, dlw.hc_attn_fn.ptr, d_norm_hc.ptr, seq_len, mix_hc, hc_dim, d_mixes.ptr, stream), "hc attn fn", err) ||
      !check_cuda(launch_hc_split_sinkhorn_f32(d_mixes.ptr, reinterpret_cast<const float*>(dlw.hc_attn_scale.ptr), reinterpret_cast<const float*>(dlw.hc_attn_base.ptr), seq_len, hc, cfg.hc_sinkhorn_iters, cfg.hc_eps, d_attn_pre.ptr, d_attn_post.ptr, d_attn_comb.ptr, stream), "sinkhorn attn", err) ||
      !check_cuda(launch_hc_pre_f32(d_h_stream, d_pre_mix, seq_len, hc, dim, d_x_sub.ptr, stream), "hc_pre attn", err) ||
      !check_cuda(launch_rmsnorm_f32(d_x_sub.ptr, reinterpret_cast<const float*>(dlw.attn_norm.ptr), seq_len, dim, cfg.rms_norm_eps, d_x_norm.ptr, stream), "attn_norm", err)) {
    return false;
  }

  // 3. Attention Q & Window KV + RoPE.
  if (!check_cuda(launch_ggml_linear_f32(lw.attn_q_a.ggml_type, dlw.attn_q_a.ptr, d_x_norm.ptr, seq_len, q_lora, dim, d_qr_raw.ptr, stream), "q_a", err) ||
      !check_cuda(launch_rmsnorm_f32(d_qr_raw.ptr, reinterpret_cast<const float*>(dlw.attn_q_a_norm.ptr), seq_len, q_lora, cfg.rms_norm_eps, d_qr.ptr, stream), "q_a_norm", err) ||
      !check_cuda(launch_ggml_linear_f32(lw.attn_q_b.ggml_type, dlw.attn_q_b.ptr, d_qr.ptr, seq_len, n_heads * head_dim, q_lora, d_q.ptr, stream), "q_b", err) ||
      !check_cuda(launch_apply_rope_norm_f32(d_q.ptr, d_cos, d_sin, seq_len, n_heads, head_dim, rope_dim, start_pos, 1, false, stream), "rope q", err) ||
      !check_cuda(launch_ggml_linear_f32(lw.attn_kv.ggml_type, dlw.attn_kv.ptr, d_x_norm.ptr, seq_len, head_dim, dim, d_wkv_raw.ptr, stream), "wkv", err) ||
      !check_cuda(launch_rmsnorm_f32(d_wkv_raw.ptr, reinterpret_cast<const float*>(dlw.attn_kv_a_norm.ptr), seq_len, head_dim, cfg.rms_norm_eps, d_wkv.ptr, stream), "kv_norm", err) ||
      !check_cuda(launch_apply_rope_norm_f32(d_wkv.ptr, d_cos, d_sin, seq_len, 1, head_dim, rope_dim, start_pos, 1, false, stream), "rope wkv", err)) {
    return false;
  }

  for (int t = 0; t < seq_len; ++t) {
    const int pos = start_pos + t;
    const int slot = pos % win;
    if (!check_cuda(cudaMemcpyAsync(dlw.window_kv_cache.ptr + static_cast<size_t>(slot) * head_dim,
                                    d_wkv.ptr + static_cast<size_t>(t) * head_dim,
                                    static_cast<size_t>(head_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    stream),
                    "update wkv cache",
                    err)) {
      return false;
    }
  }
  dlw.win_len_seen = std::min(win, start_pos + seq_len);

  const float* d_win_view = (start_pos == 0) ? d_wkv.ptr : dlw.window_kv_cache.ptr;
  const int win_view_len = (start_pos == 0) ? seq_len : win;
  const int win_width = (start_pos == 0) ? std::min(seq_len, win) : win;
  std::vector<int32_t> h_win_idxs(static_cast<size_t>(seq_len) * win_width, -1);
  for (int t = 0; t < seq_len; ++t) {
    if (start_pos == 0) {
      const int lo = std::max(0, t - win + 1);
      for (int k = 0; k < win_width; ++k) h_win_idxs[static_cast<size_t>(t) * win_width + k] = (lo + k <= t) ? (lo + k) : -1;
    } else {
      const int oldest = (start_pos % win) + 1;
      for (int k = 0; k < win; ++k) {
        const int slot = (oldest + k) % win;
        h_win_idxs[static_cast<size_t>(t) * win_width + k] = (slot <= start_pos) ? slot : -1;
      }
    }
  }
  DevBuf<int32_t> d_win_idxs;
  if (!check_cuda(d_win_idxs.upload(h_win_idxs, tr, stream), "upload win_idxs", err)) return false;

  // 4. Optional Compressor + Indexer + Combined KV.
  DevBuf<float> d_combined_kv;
  DevBuf<int32_t> d_combined_idxs;
  const float* d_kv_ptr = d_win_view;
  const int32_t* d_idx_ptr = d_win_idxs.ptr;
  int kv_total_len = win_view_len;
  int topk_total_w = win_width;

  if (lw.compress_ratio > 0) {
    const int ratio = lw.compress_ratio;
    const int end_pos = start_pos + seq_len;
    const int compress_len = end_pos / ratio;
    const int write_off = start_pos / ratio;
    const int rope_pos0 = write_off * ratio;

    DevBuf<float> d_latent;
    int new_groups = 0;
    if (lw.is_kv_source) {
      DevBuf<float> d_ckv, d_cgate;
      if (!check_cuda(d_ckv.alloc(static_cast<size_t>(seq_len) * head_dim, tr), "d_ckv", err) ||
          !check_cuda(launch_ggml_linear_f32(lw.attn_compressor_kv.ggml_type, dlw.attn_compressor_kv.ptr, d_x_norm.ptr, seq_len, head_dim, dim, d_ckv.ptr, stream), "comp_kv", err) ||
          !check_cuda(d_latent.alloc(static_cast<size_t>(seq_len) * head_dim, tr), "d_latent", err)) {
        return false;
      }
      if (ratio > 1) {
        if (!check_cuda(d_cgate.alloc(static_cast<size_t>(seq_len) * head_dim, tr), "d_cgate", err) ||
            !check_cuda(launch_ggml_linear_f32(lw.attn_compressor_gate.ggml_type, dlw.attn_compressor_gate.ptr, d_x_norm.ptr, seq_len, head_dim, dim, d_cgate.ptr, stream), "comp_gate", err)) {
          return false;
        }
      }
      if (!check_cuda(launch_csa_compress_pool_f32(d_ckv.ptr, d_cgate.ptr, reinterpret_cast<const float*>(dlw.attn_compressor_norm.ptr), seq_len, head_dim, ratio, start_pos, cfg.rms_norm_eps, dlw.comp_partial_kv.ptr, dlw.comp_partial_score.ptr, d_latent.ptr, &new_groups, stream), "csa_compress_pool", err)) {
        return false;
      }
      shared->d_compress_kv = dlw.compress_kv_cache.ptr;
    }

    if (compress_len > 0) {
      if (lw.is_kv_source && new_groups > 0) {
        DevBuf<float> d_ik_raw;
        float* d_ik_dst = dlw.indexer_k_cache.ptr + static_cast<size_t>(write_off) * cfg.index_head_dim;
        if (!check_cuda(d_ik_raw.alloc(static_cast<size_t>(new_groups) * cfg.index_head_dim, tr), "d_ik_raw", err) ||
            !check_cuda(launch_ggml_linear_f32(lw.indexer_attn_k.ggml_type, dlw.indexer_attn_k.ptr, d_latent.ptr, new_groups, cfg.index_head_dim, head_dim, d_ik_raw.ptr, stream), "idx_k", err) ||
            !check_cuda(launch_rmsnorm_f32(d_ik_raw.ptr, reinterpret_cast<const float*>(dlw.indexer_k_norm.ptr), new_groups, cfg.index_head_dim, cfg.rms_norm_eps, d_ik_dst, stream), "idx_k_norm", err) ||
            !check_cuda(launch_apply_rope_norm_f32(d_ik_dst, d_cos, d_sin, new_groups, 1, cfg.index_head_dim, rope_dim, rope_pos0, ratio, false, stream), "rope idx_k", err)) {
          return false;
        }
      }
      if (lw.is_kv_source) shared->d_index_k = dlw.indexer_k_cache.ptr;
      if (lw.is_index_source) {
        DevBuf<float> d_idx_q, d_idx_pw;
        const int topk_cap = std::min(cfg.index_topk, compress_len);
        if (!check_cuda(d_idx_q.alloc(static_cast<size_t>(seq_len) * cfg.index_n_heads * cfg.index_head_dim, tr), "idx_q", err) ||
            !check_cuda(d_idx_pw.alloc(static_cast<size_t>(seq_len) * cfg.index_n_heads, tr), "idx_pw", err) ||
            !check_cuda(launch_ggml_linear_f32(lw.indexer_attn_q_b.ggml_type, dlw.indexer_attn_q_b.ptr, d_qr.ptr, seq_len, cfg.index_n_heads * cfg.index_head_dim, q_lora, d_idx_q.ptr, stream), "idx_qb", err) ||
            !check_cuda(launch_apply_rope_norm_f32(d_idx_q.ptr, d_cos, d_sin, seq_len, cfg.index_n_heads, cfg.index_head_dim, rope_dim, start_pos, 1, false, stream), "rope idx_q", err) ||
            !check_cuda(launch_ggml_linear_f32(lw.indexer_proj.ggml_type, dlw.indexer_proj.ptr, d_x_norm.ptr, seq_len, cfg.index_n_heads, dim, d_idx_pw.ptr, stream), "idx_proj", err) ||
            !check_cuda(shared->topk_idxs.alloc(static_cast<size_t>(seq_len) * topk_cap, tr), "shared topk", err) ||
            !check_cuda(launch_lightning_indexer_step_f32(d_idx_q.ptr, shared->d_index_k, d_idx_pw.ptr, nullptr, seq_len, compress_len, cfg.index_n_heads, cfg.index_head_dim, start_pos, ratio, cfg.index_topk, win_view_len, shared->topk_idxs.ptr, &shared->topk_width, stream), "indexer step", err)) {
          return false;
        }
      }
    } else {
      shared->topk_width = 0;
    }

    if (lw.is_kv_source && new_groups > 0) {
      float* d_ckv_dst = dlw.compress_kv_cache.ptr + static_cast<size_t>(write_off) * head_dim;
      if (!check_cuda(cudaMemcpyAsync(d_ckv_dst, d_latent.ptr, static_cast<size_t>(new_groups) * head_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream), "cp ckv", err) ||
          !check_cuda(launch_apply_rope_norm_f32(d_ckv_dst, d_cos, d_sin, new_groups, 1, head_dim, rope_dim, rope_pos0, ratio, false, stream), "rope ckv", err)) {
        return false;
      }
      dlw.comp_len_seen = std::max(dlw.comp_len_seen, write_off + new_groups);
    }

    if (compress_len > 0 && shared->d_compress_kv != nullptr) {
      kv_total_len = win_view_len + compress_len;
      topk_total_w = win_width + shared->topk_width;
      if (!check_cuda(d_combined_kv.alloc(static_cast<size_t>(kv_total_len) * head_dim, tr), "comb_kv", err) ||
          !check_cuda(d_combined_idxs.alloc(static_cast<size_t>(seq_len) * topk_total_w, tr), "comb_idxs", err) ||
          !check_cuda(cudaMemcpyAsync(d_combined_kv.ptr, d_win_view, static_cast<size_t>(win_view_len) * head_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream), "cp win_kv", err) ||
          !check_cuda(cudaMemcpyAsync(d_combined_kv.ptr + static_cast<size_t>(win_view_len) * head_dim, shared->d_compress_kv, static_cast<size_t>(compress_len) * head_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream), "cp cmp_kv", err)) {
        return false;
      }
      for (int t = 0; t < seq_len; ++t) {
        if (!check_cuda(cudaMemcpyAsync(d_combined_idxs.ptr + static_cast<size_t>(t) * topk_total_w,
                                        d_win_idxs.ptr + static_cast<size_t>(t) * win_width,
                                        static_cast<size_t>(win_width) * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, stream), "cp row win_idx", err)) {
          return false;
        }
        if (shared->topk_width > 0 &&
            !check_cuda(cudaMemcpyAsync(d_combined_idxs.ptr + static_cast<size_t>(t) * topk_total_w + win_width,
                                        shared->topk_idxs.ptr + static_cast<size_t>(t) * shared->topk_width,
                                        static_cast<size_t>(shared->topk_width) * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, stream), "cp row cmp_idx", err)) {
          return false;
        }
      }
      d_kv_ptr = d_combined_kv.ptr;
      d_idx_ptr = d_combined_idxs.ptr;
    }
  }

  DevBuf<float> d_attn_o, d_wo_a, d_attn_proj;
  if (!check_cuda(d_attn_o.alloc(static_cast<size_t>(seq_len) * n_heads * head_dim, tr), "d_attn_o", err) ||
      !check_cuda(launch_sparse_attn_with_sink_f32(d_q.ptr, d_kv_ptr, reinterpret_cast<const float*>(dlw.attn_sinks.ptr), d_idx_ptr, seq_len, n_heads, head_dim, kv_total_len, topk_total_w, 1.0f / std::sqrt(static_cast<float>(head_dim)), d_attn_o.ptr, stream), "sparse_attn", err) ||
      !check_cuda(launch_apply_rope_norm_f32(d_attn_o.ptr, d_cos, d_sin, seq_len, n_heads, head_dim, rope_dim, start_pos, 1, true, stream), "inv rope o", err) ||
      !check_cuda(d_wo_a.alloc(static_cast<size_t>(seq_len) * o_groups * o_lora, tr), "d_wo_a", err) ||
      !check_cuda(launch_ggml_grouped_wo_a_f32(lw.attn_output_a.ggml_type, dlw.attn_output_a.ptr, d_attn_o.ptr, seq_len, o_groups, o_lora, group_in, d_wo_a.ptr, stream), "wo_a", err) ||
      !check_cuda(d_attn_proj.alloc(static_cast<size_t>(seq_len) * dim, tr), "d_attn_proj", err) ||
      !check_cuda(launch_ggml_linear_f32(lw.attn_output_b.ggml_type, dlw.attn_output_b.ptr, d_wo_a.ptr, seq_len, dim, o_groups * o_lora, d_attn_proj.ptr, stream), "wo_b", err) ||
      !check_cuda(launch_hc_post_f32(d_attn_proj.ptr, d_res.ptr, d_attn_post.ptr, d_attn_comb.ptr, seq_len, hc, dim, d_h_stream, stream), "hc_post attn", err)) {
    return false;
  }

  // 5. FFN HC mix -> hc_pre(attn_pre) -> ffn_norm -> MoE -> hc_post.
  if (!check_cuda(cudaMemcpyAsync(d_res.ptr, d_h_stream, d_res.bytes, cudaMemcpyDeviceToDevice, stream), "cp res2", err) ||
      !check_cuda(launch_rmsnorm_f32(d_h_stream, nullptr, seq_len, hc_dim, cfg.rms_norm_eps, d_norm_hc.ptr, stream), "hc norm2", err) ||
      !check_cuda(launch_ggml_linear_f32(lw.hc_ffn_fn.ggml_type, dlw.hc_ffn_fn.ptr, d_norm_hc.ptr, seq_len, mix_hc, hc_dim, d_mixes.ptr, stream), "hc ffn fn", err) ||
      !check_cuda(launch_hc_split_sinkhorn_f32(d_mixes.ptr, reinterpret_cast<const float*>(dlw.hc_ffn_scale.ptr), reinterpret_cast<const float*>(dlw.hc_ffn_base.ptr), seq_len, hc, cfg.hc_sinkhorn_iters, cfg.hc_eps, d_ffn_pre.ptr, d_ffn_post.ptr, d_ffn_comb.ptr, stream), "sinkhorn ffn", err) ||
      !check_cuda(launch_hc_pre_f32(d_h_stream, d_attn_pre.ptr, seq_len, hc, dim, d_x_sub.ptr, stream), "hc_pre ffn", err) ||
      !check_cuda(launch_rmsnorm_f32(d_x_sub.ptr, reinterpret_cast<const float*>(dlw.ffn_norm.ptr), seq_len, dim, cfg.rms_norm_eps, d_x_norm.ptr, stream), "ffn_norm", err)) {
    return false;
  }

  // Router.
  const int n_exp = cfg.n_routed_experts;
  const int topk = cfg.num_experts_per_tok;
  DevBuf<float> d_gate_logits, d_tok_w;
  DevBuf<int32_t> d_tok_exps;
  if (!check_cuda(d_gate_logits.alloc(static_cast<size_t>(seq_len) * n_exp, tr), "d_gate_logits", err) ||
      !check_cuda(launch_ggml_linear_f32(lw.ffn_gate_inp.ggml_type, dlw.ffn_gate_inp.ptr, d_x_norm.ptr, seq_len, n_exp, dim, d_gate_logits.ptr, stream), "gate_inp", err) ||
      !check_cuda(d_tok_exps.alloc(static_cast<size_t>(seq_len) * topk, tr), "d_tok_exps", err) ||
      !check_cuda(d_tok_w.alloc(static_cast<size_t>(seq_len) * topk, tr), "d_tok_w", err) ||
      !check_cuda(launch_moe_route_sqrtsoftplus_f32(d_gate_logits.ptr, reinterpret_cast<const float*>(dlw.ffn_exp_probs_b.ptr), seq_len, n_exp, topk, cfg.norm_topk_prob, cfg.routed_scaling_factor, d_tok_exps.ptr, d_tok_w.ptr, stream), "moe_route", err)) {
    return false;
  }

  std::vector<int32_t> h_exps;
  std::vector<float> h_ws;
  if (!check_cuda(d_tok_exps.download(&h_exps, stream), "dl tok_exps", err) ||
      !check_cuda(d_tok_w.download(&h_ws, stream), "dl tok_w", err) ||
      !check_cuda(cudaStreamSynchronize(stream), "sync router", err)) {
    return false;
  }
  out_exp_idxs->insert(out_exp_idxs->end(), h_exps.begin(), h_exps.end());
  out_exp_weights->insert(out_exp_weights->end(), h_ws.begin(), h_ws.end());

  // Shared expert.
  DevBuf<float> d_sh_g, d_sh_u, d_sh_h, d_moe_out;
  if (!check_cuda(d_sh_g.alloc(static_cast<size_t>(seq_len) * inter_dim, tr), "d_sh_g", err) ||
      !check_cuda(d_sh_u.alloc(static_cast<size_t>(seq_len) * inter_dim, tr), "d_sh_u", err) ||
      !check_cuda(d_sh_h.alloc(static_cast<size_t>(seq_len) * inter_dim, tr), "d_sh_h", err) ||
      !check_cuda(d_moe_out.alloc(static_cast<size_t>(seq_len) * dim, tr), "d_moe_out", err) ||
      !check_cuda(launch_ggml_linear_f32(lw.ffn_gate_shexp.ggml_type, dlw.ffn_gate_shexp.ptr, d_x_norm.ptr, seq_len, inter_dim, dim, d_sh_g.ptr, stream), "sh_gate", err) ||
      !check_cuda(launch_ggml_linear_f32(lw.ffn_up_shexp.ggml_type, dlw.ffn_up_shexp.ptr, d_x_norm.ptr, seq_len, inter_dim, dim, d_sh_u.ptr, stream), "sh_up", err) ||
      !check_cuda(launch_clamp_swiglu_f32(d_sh_g.ptr, d_sh_u.ptr, seq_len * inter_dim, cfg.swiglu_limit, d_sh_h.ptr, stream), "sh swiglu", err) ||
      !check_cuda(launch_ggml_linear_f32(lw.ffn_down_shexp.ggml_type, dlw.ffn_down_shexp.ptr, d_sh_h.ptr, seq_len, dim, inter_dim, d_moe_out.ptr, stream), "sh_down", err)) {
    return false;
  }

  // Routed experts.
  const uint64_t gu_slot_bytes = compute_tensor_bytes(lw.ffn_gate_exps.ggml_type, {static_cast<uint64_t>(dim), static_cast<uint64_t>(inter_dim)});
  const uint64_t dn_slot_bytes = compute_tensor_bytes(lw.ffn_down_exps.ggml_type, {static_cast<uint64_t>(inter_dim), static_cast<uint64_t>(dim)});
  DevBuf<float> d_eg, d_eu, d_eh, d_ed;
  if (!check_cuda(d_eg.alloc(inter_dim, tr), "d_eg", err) ||
      !check_cuda(d_eu.alloc(inter_dim, tr), "d_eu", err) ||
      !check_cuda(d_eh.alloc(inter_dim, tr), "d_eh", err) ||
      !check_cuda(d_ed.alloc(dim, tr), "d_ed", err)) {
    return false;
  }
  for (int t = 0; t < seq_len; ++t) {
    const float* d_xt = d_x_norm.ptr + static_cast<size_t>(t) * dim;
    float* d_moe_t = d_moe_out.ptr + static_cast<size_t>(t) * dim;
    for (int k_i = 0; k_i < topk; ++k_i) {
      const int32_t eid = h_exps[static_cast<size_t>(t) * topk + k_i];
      const float ew = h_ws[static_cast<size_t>(t) * topk + k_i];
      const int32_t slot = lw.resolve_expert_slot(eid);
      if (slot < 0) {
        if (err) {
          *err = "GPU layer " + std::to_string(lw.layer_idx) + " missing routed expert id " +
                 std::to_string(eid) + " in sparse slice";
        }
        return false;
      }
      if (!check_cuda(launch_ggml_linear_f32(lw.ffn_gate_exps.ggml_type, dlw.ffn_gate_exps.ptr + static_cast<size_t>(slot) * gu_slot_bytes, d_xt, 1, inter_dim, dim, d_eg.ptr, stream), "exp gate", err) ||
          !check_cuda(launch_ggml_linear_f32(lw.ffn_up_exps.ggml_type, dlw.ffn_up_exps.ptr + static_cast<size_t>(slot) * gu_slot_bytes, d_xt, 1, inter_dim, dim, d_eu.ptr, stream), "exp up", err) ||
          !check_cuda(launch_clamp_swiglu_f32(d_eg.ptr, d_eu.ptr, inter_dim, cfg.swiglu_limit, d_eh.ptr, stream), "exp swiglu", err)) {
        return false;
      }
      scale_f32_kernel<<<(inter_dim + 255) / 256, 256, 0, stream>>>(d_eh.ptr, inter_dim, ew);
      if (!check_cuda(cudaGetLastError(), "scale exp", err) ||
          !check_cuda(launch_ggml_linear_f32(lw.ffn_down_exps.ggml_type, dlw.ffn_down_exps.ptr + static_cast<size_t>(slot) * dn_slot_bytes, d_eh.ptr, 1, dim, inter_dim, d_ed.ptr, stream), "exp down", err)) {
        return false;
      }
      add_f32_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(d_moe_t, d_ed.ptr, dim, d_moe_t);
      if (!check_cuda(cudaGetLastError(), "add exp out", err)) return false;
    }
  }

  if (!check_cuda(launch_hc_post_f32(d_moe_out.ptr, d_res.ptr, d_ffn_post.ptr, d_ffn_comb.ptr, seq_len, hc, dim, d_h_stream, stream), "hc_post ffn", err) ||
      !check_cuda(cudaMemcpyAsync(d_pre_mix, d_ffn_pre.ptr, d_ffn_pre.bytes, cudaMemcpyDeviceToDevice, stream), "update pre_mix", err)) {
    return false;
  }
  return true;
}

}  // namespace

bool run_deepseek_blocks_gpu(const DeepSeekBlockBundleHost& bundle,
                             bool use_stepwise,
                             DeepSeekBlockRunOutput* out,
                             std::string* err,
                             cudaStream_t stream) {
  if (!out || bundle.token_ids.empty() || bundle.layers.empty()) {
    if (err) *err = "run_deepseek_blocks_gpu: invalid bundle or output pointer";
    return false;
  }
  const DeepSeekV41Config& cfg = bundle.cfg;
  const int T = static_cast<int>(bundle.token_ids.size());
  const int L = static_cast<int>(bundle.layers.size());
  const int dim = cfg.hidden_size;
  const int hc = cfg.hc_mult;
  const int hc_dim = hc * dim;
  const int win = cfg.sliding_window;
  const int rope_dim = cfg.qk_rope_head_dim;

  GpuMemTracker tracker;

  // Prepare RoPE tables on host (via verified CPU helper) and upload.
  const int rope_len = std::max(T + 8, 64);
  std::vector<float> h_cos_swa, h_sin_swa, h_cos_cmp, h_sin_cmp;
  yarn_rope_freqs_ref(rope_dim, rope_len, 0, cfg.yarn.theta, cfg.yarn.factor, cfg.yarn.beta_fast, cfg.yarn.beta_slow, &h_cos_swa, &h_sin_swa);
  yarn_rope_freqs_ref(rope_dim, rope_len, static_cast<int>(cfg.yarn.original_max_position_embeddings),
                      cfg.compress_rope_theta, cfg.yarn.factor, cfg.yarn.beta_fast, cfg.yarn.beta_slow, &h_cos_cmp, &h_sin_cmp);

  DevBuf<float> d_cos_swa, d_sin_swa, d_cos_cmp, d_sin_cmp;
  if (!check_cuda(d_cos_swa.upload(h_cos_swa, &tracker, stream), "cos_swa", err) ||
      !check_cuda(d_sin_swa.upload(h_sin_swa, &tracker, stream), "sin_swa", err) ||
      !check_cuda(d_cos_cmp.upload(h_cos_cmp, &tracker, stream), "cos_cmp", err) ||
      !check_cuda(d_sin_cmp.upload(h_sin_cmp, &tracker, stream), "sin_cmp", err)) {
    return false;
  }

  // Map global token/engram IDs to compact sparse table slots and upload sparse tables.
  std::vector<int32_t> tok_slots(T, -1);
  for (int t = 0; t < T; ++t) {
    auto it = std::lower_bound(bundle.token_embd.row_ids.begin(), bundle.token_embd.row_ids.end(), bundle.token_ids[t]);
    if (it == bundle.token_embd.row_ids.end() || *it != bundle.token_ids[t]) {
      if (err) *err = "run_deepseek_blocks_gpu: token id missing from sparse token_embd table";
      return false;
    }
    tok_slots[t] = static_cast<int32_t>(it - bundle.token_embd.row_ids.begin());
  }
  std::vector<std::vector<int32_t>> layer_eg_slots(static_cast<size_t>(L));
  bool need_engram_table = false;
  for (int li = 0; li < L; ++li) {
    if (!resolve_engram_sparse_slots_for_layer(bundle, bundle.layers[li], &layer_eg_slots[li], err)) {
      return false;
    }
    for (int32_t slot : layer_eg_slots[li]) {
      if (slot >= 0) {
        need_engram_table = true;
        break;
      }
    }
  }
  if (need_engram_table && bundle.engram_embd.raw_rows.empty()) {
    if (err) *err = "run_deepseek_blocks_gpu: missing sparse engram_embd rows for active Engram layer";
    return false;
  }

  DevBuf<uint8_t> d_tok_raw, d_engram_raw;
  DevBuf<int32_t> d_tok_slots;
  if (!check_cuda(d_tok_raw.upload(bundle.token_embd.raw_rows, &tracker, stream), "tok_raw", err) ||
      !check_cuda(d_tok_slots.upload(tok_slots, &tracker, stream), "tok_slots", err)) {
    return false;
  }
  if (need_engram_table &&
      !check_cuda(d_engram_raw.upload(bundle.engram_embd.raw_rows, &tracker, stream), "engram_raw", err)) {
    return false;
  }

  std::vector<LayerDeviceWeights> d_layers(static_cast<size_t>(L));
  for (int li = 0; li < L; ++li) {
    if (!upload_layer_weights(cfg, bundle.layers[li], T, &d_layers[li], &tracker, stream, err)) return false;
  }

  // Initialize hidden stream + pre_mix on GPU.
  DevBuf<float> d_tok_emb_f32, d_h_stream, d_pre_mix, d_collapsed;
  if (!check_cuda(d_tok_emb_f32.alloc(static_cast<size_t>(T) * dim, &tracker), "d_tok_emb", err) ||
      !check_cuda(d_h_stream.alloc(static_cast<size_t>(T) * hc_dim, &tracker), "d_h_stream", err) ||
      !check_cuda(d_pre_mix.alloc(static_cast<size_t>(T) * hc, &tracker), "d_pre_mix", err) ||
      !check_cuda(d_collapsed.alloc(static_cast<size_t>(T) * dim, &tracker), "d_collapsed", err)) {
    return false;
  }

  cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
  if (!check_cuda(cudaEventCreate(&ev_start), "ev_start", err) ||
      !check_cuda(cudaEventCreate(&ev_stop), "ev_stop", err) ||
      !check_cuda(cudaEventRecord(ev_start, stream), "record start", err)) {
    return false;
  }

  dequant_ggml_rows_kernel<<<T, 256, 0, stream>>>(
      bundle.token_embd.ggml_type, d_tok_raw.ptr, bundle.token_embd.row_bytes(), d_tok_slots.ptr, nullptr, 1, T, dim, d_tok_emb_f32.ptr);
  if (!check_cuda(cudaGetLastError(), "dequant tok_emb", err)) return false;
  dim3 rep_grid((dim + 255) / 256, T);
  repeat_tokens_to_hc_kernel<<<rep_grid, 256, 0, stream>>>(d_tok_emb_f32.ptr, T, hc, dim, d_h_stream.ptr);
  if (!check_cuda(cudaGetLastError(), "repeat hc", err)) return false;

  std::vector<float> h_init_pre_mix(static_cast<size_t>(T) * hc, 0.0f);
  for (int t = 0; t < T; ++t) h_init_pre_mix[static_cast<size_t>(t) * hc] = 1.0f;
  if (!check_cuda(cudaMemcpyAsync(d_pre_mix.ptr, h_init_pre_mix.data(), d_pre_mix.bytes, cudaMemcpyHostToDevice, stream), "init pm", err)) {
    return false;
  }

  out->routed_expert_indices.assign(static_cast<size_t>(L), {});
  out->routed_expert_weights.assign(static_cast<size_t>(L), {});

  if (!use_stepwise) {
    GpuSharedAttn shared;
    for (int li = 0; li < L; ++li) {
      const auto& lw = bundle.layers[li];
      const bool use_cmp = (lw.compress_ratio > 0);
      if (!run_gpu_layer_step(cfg, bundle, lw, d_layers[li], d_engram_raw, layer_eg_slots[li],
                              use_cmp ? d_cos_cmp.ptr : d_cos_swa.ptr,
                              use_cmp ? d_sin_cmp.ptr : d_sin_swa.ptr,
                              T, 0, &tracker, stream, d_h_stream.ptr, d_pre_mix.ptr, &shared,
                              &out->routed_expert_indices[li], &out->routed_expert_weights[li], err)) {
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);
        return false;
      }
    }
  } else {
    for (int t = 0; t < T; ++t) {
      GpuSharedAttn shared;
      for (int li = 0; li < L; ++li) {
        const auto& lw = bundle.layers[li];
        const bool use_cmp = (lw.compress_ratio > 0);
        if (!run_gpu_layer_step(cfg, bundle, lw, d_layers[li], d_engram_raw, layer_eg_slots[li],
                                use_cmp ? d_cos_cmp.ptr : d_cos_swa.ptr,
                                use_cmp ? d_sin_cmp.ptr : d_sin_swa.ptr,
                                1, t, &tracker, stream,
                                d_h_stream.ptr + static_cast<size_t>(t) * hc_dim,
                                d_pre_mix.ptr + static_cast<size_t>(t) * hc,
                                &shared,
                                &out->routed_expert_indices[li], &out->routed_expert_weights[li], err)) {
          cudaEventDestroy(ev_start);
          cudaEventDestroy(ev_stop);
          return false;
        }
      }
    }
  }

  if (!check_cuda(launch_hc_pre_f32(d_h_stream.ptr, d_pre_mix.ptr, T, hc, dim, d_collapsed.ptr, stream), "final collapse", err) ||
      !check_cuda(cudaEventRecord(ev_stop, stream), "record stop", err) ||
      !check_cuda(cudaEventSynchronize(ev_stop), "sync stop", err)) {
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    return false;
  }

  float ms = 0.0f;
  (void)cudaEventElapsedTime(&ms, ev_start, ev_stop);
  cudaEventDestroy(ev_start);
  cudaEventDestroy(ev_stop);
  out->elapsed_ms = static_cast<double>(ms);

  if (!check_cuda(d_h_stream.download(&out->hidden_stream_seq, stream), "dl h", err) ||
      !check_cuda(d_pre_mix.download(&out->final_pre_mix, stream), "dl pm", err) ||
      !check_cuda(d_collapsed.download(&out->final_collapsed, stream), "dl col", err)) {
    return false;
  }

  out->window_kv_caches.resize(static_cast<size_t>(L));
  out->compress_kv_caches.resize(static_cast<size_t>(L));
  out->comp_partial_kv_states.resize(static_cast<size_t>(L));
  out->comp_partial_score_states.resize(static_cast<size_t>(L));
  out->indexer_k_caches.resize(static_cast<size_t>(L));

  for (int li = 0; li < L; ++li) {
    const auto& dlw = d_layers[li];
    std::vector<float> tmp;
    if (!check_cuda(dlw.window_kv_cache.download(&tmp, stream), "dl wkv", err)) return false;
    const int win_keep = std::min(win, dlw.win_len_seen);
    out->window_kv_caches[li].assign(tmp.begin(), tmp.begin() + static_cast<ptrdiff_t>(win_keep) * cfg.head_dim);

    if (bundle.layers[li].compress_ratio > 0 && bundle.layers[li].is_kv_source) {
      if (!check_cuda(dlw.compress_kv_cache.download(&tmp, stream), "dl ckv", err)) return false;
      out->compress_kv_caches[li].assign(
          tmp.begin(), tmp.begin() + static_cast<ptrdiff_t>(dlw.comp_len_seen) * cfg.head_dim);
      if (!check_cuda(dlw.indexer_k_cache.download(&tmp, stream), "dl ik", err)) return false;
      out->indexer_k_caches[li].assign(
          tmp.begin(), tmp.begin() + static_cast<ptrdiff_t>(dlw.comp_len_seen) * cfg.index_head_dim);
      if (!check_cuda(dlw.comp_partial_kv.download(&out->comp_partial_kv_states[li], stream), "dl cpkv", err) ||
          !check_cuda(dlw.comp_partial_score.download(&out->comp_partial_score_states[li], stream), "dl cpsc", err)) {
        return false;
      }
    }
  }
  if (!check_cuda(cudaStreamSynchronize(stream), "final sync", err)) return false;
  out->peak_vram_bytes = tracker.peak;
  return true;
}

bool run_deepseek_csa_sublayer_gpu(const DeepSeekV41Config& cfg,
                                   const DeepSeekLayerWeightsHost& lw,
                                   std::span<const float> x_attn_in,
                                   int seq_len,
                                   DeepSeekCsaSublayerOutput* out,
                                   std::string* err,
                                   cudaStream_t stream) {
  if (!out) {
    if (err) *err = "run_deepseek_csa_sublayer_gpu: null output";
    return false;
  }
  if (seq_len <= 0 || cfg.hidden_size <= 0 || cfg.head_dim <= 0 || cfg.num_attention_heads <= 0 ||
      cfg.o_groups <= 0 || cfg.o_lora_rank <= 0 || cfg.q_lora_rank <= 0 ||
      cfg.index_n_heads <= 0 || cfg.index_head_dim <= 0 || cfg.index_topk <= 0 ||
      cfg.sliding_window <= 0) {
    if (err) *err = "run_deepseek_csa_sublayer_gpu: invalid config or seq_len";
    return false;
  }
  const int dim = cfg.hidden_size;
  if (x_attn_in.size() != static_cast<size_t>(seq_len) * static_cast<size_t>(dim)) {
    if (err) *err = "run_deepseek_csa_sublayer_gpu: x_attn_in size mismatch";
    return false;
  }
  if (lw.compress_ratio <= 1 || !lw.is_kv_source || !lw.is_index_source) {
    if (err) *err = "run_deepseek_csa_sublayer_gpu: layer must be CSA(ratio>1)+Indexer source";
    return false;
  }
  const int ratio = lw.compress_ratio;
  const int compress_len = seq_len / ratio;
  if (compress_len <= 0) {
    if (err) *err = "run_deepseek_csa_sublayer_gpu: seq_len < compress_ratio produces empty compress_len";
    return false;
  }
  const int n_heads = cfg.num_attention_heads;
  const int head_dim = cfg.head_dim;
  const int rope_dim = cfg.qk_rope_head_dim;
  const int q_lora = cfg.q_lora_rank;
  const int o_groups = cfg.o_groups;
  const int o_lora = cfg.o_lora_rank;
  if ((n_heads * head_dim) % o_groups != 0) {
    if (err) *err = "run_deepseek_csa_sublayer_gpu: n_heads*head_dim not divisible by o_groups";
    return false;
  }
  const int group_in = (n_heads * head_dim) / o_groups;

  GpuMemTracker tracker;

  DevBuf<uint8_t> d_attn_norm, d_q_a_norm, d_kv_a_norm, d_sinks, d_comp_norm, d_idx_k_norm;
  DevBuf<uint8_t> d_qa, d_qb, d_kv, d_wo_a, d_wo_b, d_ckv_w, d_cgate_w, d_ik_w, d_iqb_w, d_iproj_w;
  if (!upload_f32_tensor(lw.attn_norm, &d_attn_norm, &tracker, stream, err) ||
      !upload_f32_tensor(lw.attn_q_a_norm, &d_q_a_norm, &tracker, stream, err) ||
      !upload_f32_tensor(lw.attn_kv_a_norm, &d_kv_a_norm, &tracker, stream, err) ||
      !upload_f32_tensor(lw.attn_sinks, &d_sinks, &tracker, stream, err) ||
      !upload_f32_tensor(lw.attn_compressor_norm, &d_comp_norm, &tracker, stream, err) ||
      !upload_f32_tensor(lw.indexer_k_norm, &d_idx_k_norm, &tracker, stream, err) ||
      !check_cuda(d_qa.upload_tensor(lw.attn_q_a, &tracker, stream), "csa_qa", err) ||
      !check_cuda(d_qb.upload_tensor(lw.attn_q_b, &tracker, stream), "csa_qb", err) ||
      !check_cuda(d_kv.upload_tensor(lw.attn_kv, &tracker, stream), "csa_kv", err) ||
      !check_cuda(d_wo_a.upload_tensor(lw.attn_output_a, &tracker, stream), "csa_woa", err) ||
      !check_cuda(d_wo_b.upload_tensor(lw.attn_output_b, &tracker, stream), "csa_wob", err) ||
      !check_cuda(d_ckv_w.upload_tensor(lw.attn_compressor_kv, &tracker, stream), "csa_ckv_w", err) ||
      !check_cuda(d_cgate_w.upload_tensor(lw.attn_compressor_gate, &tracker, stream), "csa_cgate_w", err) ||
      !check_cuda(d_ik_w.upload_tensor(lw.indexer_attn_k, &tracker, stream), "csa_ik_w", err) ||
      !check_cuda(d_iqb_w.upload_tensor(lw.indexer_attn_q_b, &tracker, stream), "csa_iqb_w", err) ||
      !check_cuda(d_iproj_w.upload_tensor(lw.indexer_proj, &tracker, stream), "csa_iproj_w", err)) {
    return false;
  }

  const int rope_len = std::max(seq_len + 8, 64);
  std::vector<float> h_cos_cmp, h_sin_cmp;
  yarn_rope_freqs_ref(rope_dim,
                      rope_len,
                      static_cast<int>(cfg.yarn.original_max_position_embeddings),
                      cfg.compress_rope_theta,
                      cfg.yarn.factor,
                      cfg.yarn.beta_fast,
                      cfg.yarn.beta_slow,
                      &h_cos_cmp,
                      &h_sin_cmp);
  const std::vector<float> h_x_in(x_attn_in.begin(), x_attn_in.end());

  const int win_width = std::min(seq_len, cfg.sliding_window);
  std::vector<int32_t> h_win_idxs(static_cast<size_t>(seq_len) * win_width, -1);
  for (int t = 0; t < seq_len; ++t) {
    const int lo = std::max(0, t - cfg.sliding_window + 1);
    for (int k = 0; k < win_width; ++k) {
      h_win_idxs[static_cast<size_t>(t) * win_width + k] = (lo + k <= t) ? (lo + k) : -1;
    }
  }

  const int topk_cap = std::min(cfg.index_topk, compress_len);
  const int combined_kv_len = seq_len + compress_len;
  const int combined_topk_w = win_width + topk_cap;
  const std::vector<float> h_neg_inf(static_cast<size_t>(ratio) * head_dim, -std::numeric_limits<float>::infinity());

  DevBuf<float> d_cos_cmp, d_sin_cmp, d_x_in, d_x_norm, d_qr_raw, d_qr, d_q, d_wkv_raw, d_wkv;
  DevBuf<float> d_ckv, d_cgate, d_partial_kv, d_partial_score, d_latent;
  DevBuf<float> d_ik_raw, d_idx_k, d_idx_q, d_idx_pw, d_compress_kv, d_combined_kv;
  DevBuf<float> d_attn_o, d_wo_a_out, d_attn_proj;
  DevBuf<int32_t> d_win_idxs, d_topk_idxs, d_combined_idxs;

  if (!check_cuda(d_cos_cmp.upload(h_cos_cmp, &tracker, stream), "csa_cos", err) ||
      !check_cuda(d_sin_cmp.upload(h_sin_cmp, &tracker, stream), "csa_sin", err) ||
      !check_cuda(d_x_in.upload(h_x_in, &tracker, stream), "csa_xin", err) ||
      !check_cuda(d_win_idxs.upload(h_win_idxs, &tracker, stream), "csa_widxs", err) ||
      !check_cuda(d_partial_score.upload(h_neg_inf, &tracker, stream), "csa_pscore_init", err) ||
      !check_cuda(d_partial_kv.alloc(static_cast<size_t>(ratio) * head_dim, &tracker), "csa_pkv", err) ||
      !check_cuda(cudaMemsetAsync(d_partial_kv.ptr, 0, d_partial_kv.bytes, stream), "csa_pkv_zero", err) ||
      !check_cuda(d_x_norm.alloc(static_cast<size_t>(seq_len) * dim, &tracker), "csa_xnorm", err) ||
      !check_cuda(d_qr_raw.alloc(static_cast<size_t>(seq_len) * q_lora, &tracker), "csa_qr_raw", err) ||
      !check_cuda(d_qr.alloc(static_cast<size_t>(seq_len) * q_lora, &tracker), "csa_qr", err) ||
      !check_cuda(d_q.alloc(static_cast<size_t>(seq_len) * n_heads * head_dim, &tracker), "csa_q", err) ||
      !check_cuda(d_wkv_raw.alloc(static_cast<size_t>(seq_len) * head_dim, &tracker), "csa_wkv_raw", err) ||
      !check_cuda(d_wkv.alloc(static_cast<size_t>(seq_len) * head_dim, &tracker), "csa_wkv", err) ||
      !check_cuda(d_ckv.alloc(static_cast<size_t>(seq_len) * head_dim, &tracker), "csa_ckv", err) ||
      !check_cuda(d_cgate.alloc(static_cast<size_t>(seq_len) * head_dim, &tracker), "csa_cgate", err) ||
      !check_cuda(d_latent.alloc(static_cast<size_t>(seq_len) * head_dim, &tracker), "csa_latent", err) ||
      !check_cuda(d_ik_raw.alloc(static_cast<size_t>(compress_len) * cfg.index_head_dim, &tracker), "csa_ik_raw", err) ||
      !check_cuda(d_idx_k.alloc(static_cast<size_t>(compress_len) * cfg.index_head_dim, &tracker), "csa_idx_k", err) ||
      !check_cuda(d_idx_q.alloc(static_cast<size_t>(seq_len) * cfg.index_n_heads * cfg.index_head_dim, &tracker), "csa_idx_q", err) ||
      !check_cuda(d_idx_pw.alloc(static_cast<size_t>(seq_len) * cfg.index_n_heads, &tracker), "csa_idx_pw", err) ||
      !check_cuda(d_topk_idxs.alloc(static_cast<size_t>(seq_len) * topk_cap, &tracker), "csa_topk", err) ||
      !check_cuda(d_compress_kv.alloc(static_cast<size_t>(compress_len) * head_dim, &tracker), "csa_comp_kv", err) ||
      !check_cuda(d_combined_kv.alloc(static_cast<size_t>(combined_kv_len) * head_dim, &tracker), "csa_comb_kv", err) ||
      !check_cuda(d_combined_idxs.alloc(static_cast<size_t>(seq_len) * combined_topk_w, &tracker), "csa_comb_idxs", err) ||
      !check_cuda(d_attn_o.alloc(static_cast<size_t>(seq_len) * n_heads * head_dim, &tracker), "csa_attn_o", err) ||
      !check_cuda(d_wo_a_out.alloc(static_cast<size_t>(seq_len) * o_groups * o_lora, &tracker), "csa_woa_out", err) ||
      !check_cuda(d_attn_proj.alloc(static_cast<size_t>(seq_len) * dim, &tracker), "csa_attn_proj", err)) {
    return false;
  }

  cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
  const auto destroy_events = [&]() {
    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
  };
  if (!check_cuda(cudaEventCreate(&ev_start), "csa_ev_start", err) ||
      !check_cuda(cudaEventCreate(&ev_stop), "csa_ev_stop", err) ||
      !check_cuda(cudaEventRecord(ev_start, stream), "csa_record_start", err)) {
    destroy_events();
    return false;
  }

  int new_groups = 0;
  int topk_width = 0;
  const bool launched =
      check_cuda(launch_rmsnorm_f32(d_x_in.ptr, reinterpret_cast<const float*>(d_attn_norm.ptr), seq_len, dim, cfg.rms_norm_eps, d_x_norm.ptr, stream), "csa_attn_norm", err) &&
      check_cuda(launch_ggml_linear_f32(lw.attn_q_a.ggml_type, d_qa.ptr, d_x_norm.ptr, seq_len, q_lora, dim, d_qr_raw.ptr, stream), "csa_qa", err) &&
      check_cuda(launch_rmsnorm_f32(d_qr_raw.ptr, reinterpret_cast<const float*>(d_q_a_norm.ptr), seq_len, q_lora, cfg.rms_norm_eps, d_qr.ptr, stream), "csa_qa_norm", err) &&
      check_cuda(launch_ggml_linear_f32(lw.attn_q_b.ggml_type, d_qb.ptr, d_qr.ptr, seq_len, n_heads * head_dim, q_lora, d_q.ptr, stream), "csa_qb", err) &&
      check_cuda(launch_apply_rope_norm_f32(d_q.ptr, d_cos_cmp.ptr, d_sin_cmp.ptr, seq_len, n_heads, head_dim, rope_dim, 0, 1, false, stream), "csa_rope_q", err) &&
      check_cuda(launch_ggml_linear_f32(lw.attn_kv.ggml_type, d_kv.ptr, d_x_norm.ptr, seq_len, head_dim, dim, d_wkv_raw.ptr, stream), "csa_kv", err) &&
      check_cuda(launch_rmsnorm_f32(d_wkv_raw.ptr, reinterpret_cast<const float*>(d_kv_a_norm.ptr), seq_len, head_dim, cfg.rms_norm_eps, d_wkv.ptr, stream), "csa_kv_norm", err) &&
      check_cuda(launch_apply_rope_norm_f32(d_wkv.ptr, d_cos_cmp.ptr, d_sin_cmp.ptr, seq_len, 1, head_dim, rope_dim, 0, 1, false, stream), "csa_rope_wkv", err) &&
      check_cuda(launch_ggml_linear_f32(lw.attn_compressor_kv.ggml_type, d_ckv_w.ptr, d_x_norm.ptr, seq_len, head_dim, dim, d_ckv.ptr, stream), "csa_ckv", err) &&
      check_cuda(launch_ggml_linear_f32(lw.attn_compressor_gate.ggml_type, d_cgate_w.ptr, d_x_norm.ptr, seq_len, head_dim, dim, d_cgate.ptr, stream), "csa_cgate", err) &&
      check_cuda(launch_csa_compress_pool_f32(d_ckv.ptr, d_cgate.ptr, reinterpret_cast<const float*>(d_comp_norm.ptr), seq_len, head_dim, ratio, 0, cfg.rms_norm_eps, d_partial_kv.ptr, d_partial_score.ptr, d_latent.ptr, &new_groups, stream), "csa_pool", err);

  if (!launched || new_groups != compress_len) {
    if (launched && new_groups != compress_len && err) {
      *err = "run_deepseek_csa_sublayer_gpu: unexpected csa_compress_pool group count";
    }
    destroy_events();
    return false;
  }

  const bool idx_ok =
      check_cuda(launch_ggml_linear_f32(lw.indexer_attn_k.ggml_type, d_ik_w.ptr, d_latent.ptr, compress_len, cfg.index_head_dim, head_dim, d_ik_raw.ptr, stream), "csa_ik", err) &&
      check_cuda(launch_rmsnorm_f32(d_ik_raw.ptr, reinterpret_cast<const float*>(d_idx_k_norm.ptr), compress_len, cfg.index_head_dim, cfg.rms_norm_eps, d_idx_k.ptr, stream), "csa_ik_norm", err) &&
      check_cuda(launch_apply_rope_norm_f32(d_idx_k.ptr, d_cos_cmp.ptr, d_sin_cmp.ptr, compress_len, 1, cfg.index_head_dim, rope_dim, 0, ratio, false, stream), "csa_rope_ik", err) &&
      check_cuda(launch_ggml_linear_f32(lw.indexer_attn_q_b.ggml_type, d_iqb_w.ptr, d_qr.ptr, seq_len, cfg.index_n_heads * cfg.index_head_dim, q_lora, d_idx_q.ptr, stream), "csa_iqb", err) &&
      check_cuda(launch_apply_rope_norm_f32(d_idx_q.ptr, d_cos_cmp.ptr, d_sin_cmp.ptr, seq_len, cfg.index_n_heads, cfg.index_head_dim, rope_dim, 0, 1, false, stream), "csa_rope_iq", err) &&
      check_cuda(launch_ggml_linear_f32(lw.indexer_proj.ggml_type, d_iproj_w.ptr, d_x_norm.ptr, seq_len, cfg.index_n_heads, dim, d_idx_pw.ptr, stream), "csa_iproj", err) &&
      check_cuda(launch_lightning_indexer_step_f32(d_idx_q.ptr, d_idx_k.ptr, d_idx_pw.ptr, nullptr, seq_len, compress_len, cfg.index_n_heads, cfg.index_head_dim, 0, ratio, cfg.index_topk, seq_len, d_topk_idxs.ptr, &topk_width, stream), "csa_indexer", err);

  if (!idx_ok || topk_width != topk_cap) {
    if (idx_ok && topk_width != topk_cap && err) {
      *err = "run_deepseek_csa_sublayer_gpu: unexpected indexer topk_width";
    }
    destroy_events();
    return false;
  }

  bool comb_ok =
      check_cuda(cudaMemcpyAsync(d_compress_kv.ptr, d_latent.ptr, static_cast<size_t>(compress_len) * head_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream), "csa_cp_ckv", err) &&
      check_cuda(launch_apply_rope_norm_f32(d_compress_kv.ptr, d_cos_cmp.ptr, d_sin_cmp.ptr, compress_len, 1, head_dim, rope_dim, 0, ratio, false, stream), "csa_rope_ckv", err) &&
      check_cuda(cudaMemcpyAsync(d_combined_kv.ptr, d_wkv.ptr, static_cast<size_t>(seq_len) * head_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream), "csa_comb_w", err) &&
      check_cuda(cudaMemcpyAsync(d_combined_kv.ptr + static_cast<size_t>(seq_len) * head_dim, d_compress_kv.ptr, static_cast<size_t>(compress_len) * head_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream), "csa_comb_c", err);

  for (int t = 0; comb_ok && t < seq_len; ++t) {
    comb_ok =
        check_cuda(cudaMemcpyAsync(d_combined_idxs.ptr + static_cast<size_t>(t) * combined_topk_w,
                                   d_win_idxs.ptr + static_cast<size_t>(t) * win_width,
                                   static_cast<size_t>(win_width) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream),
                   "csa_comb_iw",
                   err) &&
        check_cuda(cudaMemcpyAsync(d_combined_idxs.ptr + static_cast<size_t>(t) * combined_topk_w + win_width,
                                   d_topk_idxs.ptr + static_cast<size_t>(t) * topk_width,
                                   static_cast<size_t>(topk_width) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream),
                   "csa_comb_ic",
                   err);
  }

  const bool attn_ok =
      comb_ok &&
      check_cuda(launch_sparse_attn_with_sink_f32(d_q.ptr, d_combined_kv.ptr, reinterpret_cast<const float*>(d_sinks.ptr), d_combined_idxs.ptr, seq_len, n_heads, head_dim, combined_kv_len, combined_topk_w, 1.0f / std::sqrt(static_cast<float>(head_dim)), d_attn_o.ptr, stream), "csa_sparse_attn", err) &&
      check_cuda(launch_apply_rope_norm_f32(d_attn_o.ptr, d_cos_cmp.ptr, d_sin_cmp.ptr, seq_len, n_heads, head_dim, rope_dim, 0, 1, true, stream), "csa_inv_rope_o", err) &&
      check_cuda(launch_ggml_grouped_wo_a_f32(lw.attn_output_a.ggml_type, d_wo_a.ptr, d_attn_o.ptr, seq_len, o_groups, o_lora, group_in, d_wo_a_out.ptr, stream), "csa_wo_a", err) &&
      check_cuda(launch_ggml_linear_f32(lw.attn_output_b.ggml_type, d_wo_b.ptr, d_wo_a_out.ptr, seq_len, dim, o_groups * o_lora, d_attn_proj.ptr, stream), "csa_wo_b", err) &&
      check_cuda(cudaEventRecord(ev_stop, stream), "csa_record_stop", err) &&
      check_cuda(cudaEventSynchronize(ev_stop), "csa_sync_stop", err);

  if (!attn_ok) {
    destroy_events();
    return false;
  }

  float ms = 0.0f;
  const cudaError_t elapsed_st = cudaEventElapsedTime(&ms, ev_start, ev_stop);
  destroy_events();
  if (!check_cuda(elapsed_st, "csa_elapsed", err)) return false;

  if (!check_cuda(d_wkv.download(&out->window_kv, stream), "dl_csa_wkv", err) ||
      !check_cuda(d_compress_kv.download(&out->compress_kv, stream), "dl_csa_ckv", err) ||
      !check_cuda(d_partial_kv.download(&out->comp_partial_kv, stream), "dl_csa_pkv", err) ||
      !check_cuda(d_partial_score.download(&out->comp_partial_score, stream), "dl_csa_pscore", err) ||
      !check_cuda(d_idx_k.download(&out->indexer_k, stream), "dl_csa_ik", err) ||
      !check_cuda(d_topk_idxs.download(&out->indexer_topk_idxs, stream), "dl_csa_topk", err) ||
      !check_cuda(d_attn_o.download(&out->attn_o, stream), "dl_csa_attno", err) ||
      !check_cuda(d_attn_proj.download(&out->attn_proj_out, stream), "dl_csa_proj", err) ||
      !check_cuda(cudaStreamSynchronize(stream), "csa_final_sync", err)) {
    return false;
  }

  out->elapsed_ms = static_cast<double>(ms);
  out->peak_vram_bytes = tracker.peak;
  return true;
}

namespace {

__global__ void init_pre_mix_kernel(int rows, int hc_mult, float* pre_mix) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows) return;
  for (int c = 0; c < hc_mult; ++c) {
    pre_mix[static_cast<size_t>(t) * hc_mult + c] = (c == 0) ? 1.0f : 0.0f;
  }
}

__global__ void gather_rows_f32_kernel(const float* src,
                                       const int32_t* row_ids,
                                       int num_rows,
                                       int cols,
                                       float* dst) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= num_rows || c >= cols) return;
  const int32_t id = row_ids[r];
  dst[static_cast<size_t>(r) * cols + c] = (id >= 0) ? src[static_cast<size_t>(id) * cols + c] : 0.0f;
}

__global__ void scatter_weighted_add_f32_kernel(const float* src,
                                                const int32_t* dst_rows,
                                                const float* weights,
                                                int num_entries,
                                                int cols,
                                                float* dst) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= num_entries || c >= cols) return;
  const int32_t dr = dst_rows[r];
  if (dr >= 0) {
    dst[static_cast<size_t>(dr) * cols + c] += weights[r] * src[static_cast<size_t>(r) * cols + c];
  }
}

__global__ void assemble_window_kv_kernel(const float* win_cache,
                                          int hist_keep,
                                          int hist_src_offset,
                                          const float* wkv,
                                          int seq_len,
                                          int win,
                                          int head_dim,
                                          int win_width,
                                          float* win_seq,
                                          int32_t* win_idxs) {
  const int total_rows = hist_keep + seq_len;
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < total_rows && d < head_dim) {
    win_seq[static_cast<size_t>(r) * head_dim + d] =
        (r < hist_keep)
            ? win_cache[static_cast<size_t>(hist_src_offset + r) * head_dim + d]
            : wkv[static_cast<size_t>(r - hist_keep) * head_dim + d];
  }
  if (r < seq_len && d < win_width) {
    const int cur = hist_keep + r;
    const int lo = (cur - win + 1 > 0) ? (cur - win + 1) : 0;
    const int target = lo + d;
    win_idxs[static_cast<size_t>(r) * win_width + d] = (target <= cur) ? target : -1;
  }
}

__global__ void concat_idx_rows_i32_kernel(const int32_t* win_idxs,
                                           int win_width,
                                           const int32_t* topk_idxs,
                                           int topk_width,
                                           int seq_len,
                                           int32_t* out_idxs) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot_w = win_width + topk_width;
  if (t >= seq_len || c >= tot_w) return;
  out_idxs[static_cast<size_t>(t) * tot_w + c] =
      (c < win_width) ? win_idxs[static_cast<size_t>(t) * win_width + c]
                      : topk_idxs[static_cast<size_t>(t) * topk_width + (c - win_width)];
}

__global__ void select_candidate_blocks_ws_kernel(const float* scores,
                                                  int rows,
                                                  int width,
                                                  int fixed_compress_vis,
                                                  int start_pos,
                                                  int ratio,
                                                  int topk_blocks,
                                                  int block_size,
                                                  float* bmax_ws,
                                                  uint8_t* out_mask) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;

  uint8_t* dst = out_mask + static_cast<size_t>(r) * width;
  for (int i = tid; i < width; i += blockDim.x) dst[i] = 0U;

  const int comp_len = (fixed_compress_vis > 0) ? fixed_compress_vis : ((start_pos + r + 1) / ratio);
  if (width <= 0 || comp_len <= 0 || topk_blocks <= 0 || block_size <= 0) return;

  const float* row = scores + static_cast<size_t>(r) * width;
  const int num_blocks = (width + block_size - 1) / block_size;
  const int vis_clamped = (comp_len < width) ? comp_len : width;
  const int last_block = (vis_clamped - 1) / block_size;
  const int keep_blocks = (topk_blocks < num_blocks) ? topk_blocks : num_blocks;
  float* bmax = bmax_ws + static_cast<size_t>(r) * num_blocks;

  for (int b = tid; b < num_blocks; b += blockDim.x) {
    if (b == last_block) {
      bmax[b] = 1e30f;
    } else {
      const int b_start = b * block_size;
      const int b_end = (b_start + block_size < width) ? (b_start + block_size) : width;
      float m = -INFINITY;
      for (int pos = b_start; pos < b_end; ++pos) {
        if (row[pos] > m) m = row[pos];
      }
      bmax[b] = m;
    }
  }
  __syncthreads();

  if (keep_blocks >= num_blocks) {
    for (int pos = tid; pos < width; pos += blockDim.x) {
      if (bmax[pos / block_size] > -INFINITY) dst[pos] = 1U;
    }
    return;
  }

  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  __shared__ int s_chosen;

  for (int pick = 0; pick < keep_blocks; ++pick) {
    float loc_v = -INFINITY;
    int loc_i = -1;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
      const float v = bmax[b];
      if (v > -INFINITY && (loc_i < 0 || v > loc_v)) {
        loc_v = v;
        loc_i = b;
      }
    }
    s_val[tid] = loc_v;
    s_idx[tid] = loc_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) {
        const float ov = s_val[tid + stride];
        const int oi = s_idx[tid + stride];
        if (oi >= 0 && (s_idx[tid] < 0 || ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid]))) {
          s_val[tid] = ov;
          s_idx[tid] = oi;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      s_chosen = s_idx[0];
      if (s_chosen >= 0) bmax[s_chosen] = -INFINITY;
    }
    __syncthreads();
    if (s_chosen < 0) break;

    const int b_start = s_chosen * block_size;
    const int b_end = (b_start + block_size < width) ? (b_start + block_size) : width;
    for (int pos = b_start + tid; pos < b_end; pos += blockDim.x) {
      dst[pos] = 1U;
    }
    __syncthreads();
  }
}

__global__ void lightning_indexer_topk_ws_kernel(float* scores_ws,
                                                 int seq_len,
                                                 int compress_total,
                                                 int start_pos,
                                                 int ratio,
                                                 int topk,
                                                 int kv_offset,
                                                 int* out_idxs) {
  const int t = blockIdx.x;
  if (t >= seq_len) return;
  const int tid = threadIdx.x;
  float* s = scores_ws + static_cast<size_t>(t) * compress_total;
  int* dst = out_idxs + static_cast<size_t>(t) * topk;
  const int comp_vis = (start_pos + t + 1) / ratio;
  const int c_lim = (comp_vis < compress_total) ? comp_vis : compress_total;

  for (int j = tid; j < topk; j += blockDim.x) dst[j] = -1;
  __syncthreads();

  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  __shared__ int s_kept;
  if (tid == 0) s_kept = 0;
  __syncthreads();

  for (int pick = 0; pick < topk; ++pick) {
    float loc_v = -INFINITY;
    int loc_i = -1;
    for (int c = tid; c < c_lim; c += blockDim.x) {
      const float v = s[c];
      if (isfinite(v) && (loc_i < 0 || v > loc_v)) {
        loc_v = v;
        loc_i = c;
      }
    }
    s_val[tid] = loc_v;
    s_idx[tid] = loc_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) {
        const float ov = s_val[tid + stride];
        const int oi = s_idx[tid + stride];
        if (oi >= 0 && (s_idx[tid] < 0 || ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid]))) {
          s_val[tid] = ov;
          s_idx[tid] = oi;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      const int chosen = s_idx[0];
      if (chosen >= 0) {
        s[chosen] = -INFINITY;
        dst[s_kept++] = chosen;
      }
    }
    __syncthreads();
    if (s_idx[0] < 0) break;
  }

  // Insertion sort ascending on `kept` <= 512 elements + add kv_offset.
  if (tid == 0) {
    const int kept = s_kept;
    for (int i = 1; i < kept; ++i) {
      const int key = dst[i];
      int j = i - 1;
      while (j >= 0 && dst[j] > key) {
        dst[j + 1] = dst[j];
        --j;
      }
      dst[j + 1] = key;
    }
    for (int i = 0; i < kept; ++i) dst[i] += kv_offset;
  }
}

__global__ void argmax_f32_kernel(const float* logits, int n_vocab, int32_t* out_idx) {
  const int tid = threadIdx.x;
  float loc_v = -INFINITY;
  int32_t loc_i = -1;
  for (int i = tid; i < n_vocab; i += blockDim.x) {
    const float v = logits[i];
    if (loc_i < 0 || v > loc_v) {
      loc_v = v;
      loc_i = i;
    }
  }
  __shared__ float s_v[256];
  __shared__ int32_t s_i[256];
  s_v[tid] = loc_v;
  s_i[tid] = loc_i;
  __syncthreads();

  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float ov = s_v[tid + stride];
      const int32_t oi = s_i[tid + stride];
      if (oi >= 0 && (s_i[tid] < 0 || ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid]))) {
        s_v[tid] = ov;
        s_i[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out_idx = (s_i[0] >= 0) ? s_i[0] : 0;
}

}  // namespace

cudaError_t launch_dequant_ggml_rows_f32(GgmlType type,
                                         const void* d_table_raw,
                                         uint64_t row_bytes,
                                         const int32_t* d_row_slots,
                                         const uint8_t* d_mask,
                                         int cols_per_token,
                                         int num_rows,
                                         int64_t row_elems,
                                         float* d_out,
                                         cudaStream_t stream) {
  if (num_rows <= 0 || row_elems <= 0) return cudaSuccess;
  if (!ggml_type_gpu_supported(type)) return cudaErrorNotSupported;
  dequant_ggml_rows_kernel<<<num_rows, 256, 0, stream>>>(
      type, static_cast<const uint8_t*>(d_table_raw), row_bytes, d_row_slots, d_mask,
      cols_per_token, num_rows, row_elems, d_out);
  return cudaGetLastError();
}

cudaError_t launch_repeat_tokens_to_hc_f32(const float* d_tok_emb,
                                           int seq_len,
                                           int hc_mult,
                                           int dim,
                                           float* d_h_stream,
                                           cudaStream_t stream) {
  if (seq_len <= 0 || hc_mult <= 0 || dim <= 0) return cudaSuccess;
  dim3 grid((dim + 255) / 256, seq_len);
  repeat_tokens_to_hc_kernel<<<grid, 256, 0, stream>>>(d_tok_emb, seq_len, hc_mult, dim, d_h_stream);
  return cudaGetLastError();
}

cudaError_t launch_init_pre_mix_f32(int rows,
                                    int hc_mult,
                                    float* d_pre_mix,
                                    cudaStream_t stream) {
  if (rows <= 0 || hc_mult <= 0) return cudaSuccess;
  init_pre_mix_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(rows, hc_mult, d_pre_mix);
  return cudaGetLastError();
}

cudaError_t launch_split_engram_kv_f32(const float* d_kv_all,
                                       int rows,
                                       int hc_mult,
                                       int dim,
                                       float* d_out_k,
                                       float* d_out_v,
                                       cudaStream_t stream) {
  if (rows <= 0 || hc_mult <= 0 || dim <= 0) return cudaSuccess;
  dim3 sgrid(((hc_mult + 1) * dim + 255) / 256, rows);
  split_engram_kv_kernel<<<sgrid, 256, 0, stream>>>(d_kv_all, rows, hc_mult, dim, d_out_k, d_out_v);
  return cudaGetLastError();
}

cudaError_t launch_add_f32(const float* d_a,
                           const float* d_b,
                           int total_elems,
                           float* d_out,
                           cudaStream_t stream) {
  if (total_elems <= 0) return cudaSuccess;
  add_f32_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(d_a, d_b, total_elems, d_out);
  return cudaGetLastError();
}

cudaError_t launch_mul_f32(const float* d_a,
                           const float* d_b,
                           int total_elems,
                           float* d_out,
                           cudaStream_t stream) {
  if (total_elems <= 0) return cudaSuccess;
  mul_f32_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(d_a, d_b, total_elems, d_out);
  return cudaGetLastError();
}

cudaError_t launch_scale_f32(float* d_x,
                             int total_elems,
                             float alpha,
                             cudaStream_t stream) {
  if (total_elems <= 0) return cudaSuccess;
  scale_f32_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(d_x, total_elems, alpha);
  return cudaGetLastError();
}

cudaError_t launch_gather_rows_f32(const float* d_src,
                                   const int32_t* d_row_ids,
                                   int num_rows,
                                   int cols,
                                   float* d_dst,
                                   cudaStream_t stream) {
  if (num_rows <= 0 || cols <= 0) return cudaSuccess;
  dim3 grid((cols + 255) / 256, num_rows);
  gather_rows_f32_kernel<<<grid, 256, 0, stream>>>(d_src, d_row_ids, num_rows, cols, d_dst);
  return cudaGetLastError();
}

cudaError_t launch_scatter_weighted_add_f32(const float* d_src,
                                            const int32_t* d_dst_rows,
                                            const float* d_weights,
                                            int num_entries,
                                            int cols,
                                            float* d_dst,
                                            cudaStream_t stream) {
  if (num_entries <= 0 || cols <= 0) return cudaSuccess;
  dim3 grid((cols + 255) / 256, num_entries);
  scatter_weighted_add_f32_kernel<<<grid, 256, 0, stream>>>(d_src, d_dst_rows, d_weights, num_entries, cols, d_dst);
  return cudaGetLastError();
}

cudaError_t launch_assemble_window_kv_f32(const float* d_win_cache,
                                          int hist_total,
                                          const float* d_wkv,
                                          int seq_len,
                                          int win,
                                          int head_dim,
                                          int win_width,
                                          float* d_win_seq,
                                          int32_t* d_win_idxs,
                                          cudaStream_t stream) {
  if (seq_len <= 0 || win <= 0 || head_dim <= 0) return cudaSuccess;
  const int cache_valid = std::min(hist_total, win);
  const int hist_keep = std::min(hist_total, std::max(0, win - 1));
  const int hist_src_offset = std::max(0, cache_valid - hist_keep);
  const int total_rows = hist_keep + seq_len;
  const int max_cols = std::max(head_dim, win_width);
  dim3 grid((max_cols + 255) / 256, std::max(total_rows, seq_len));
  assemble_window_kv_kernel<<<grid, 256, 0, stream>>>(
      d_win_cache, hist_keep, hist_src_offset, d_wkv, seq_len, win, head_dim, win_width, d_win_seq, d_win_idxs);
  return cudaGetLastError();
}

cudaError_t launch_update_window_kv_cache_f32(const float* d_win_seq,
                                              int hist_keep,
                                              int seq_len,
                                              int win,
                                              int head_dim,
                                              float* d_win_cache,
                                              cudaStream_t stream) {
  if (seq_len <= 0 || win <= 0 || head_dim <= 0) return cudaSuccess;
  const int total_rows = hist_keep + seq_len;
  const int keep_after = std::min(win, total_rows);
  const int src_off = total_rows - keep_after;
  return cudaMemcpyAsync(d_win_cache,
                         d_win_seq + static_cast<size_t>(src_off) * head_dim,
                         static_cast<size_t>(keep_after) * head_dim * sizeof(float),
                         cudaMemcpyDeviceToDevice,
                         stream);
}

cudaError_t launch_concat_idx_rows_i32(const int32_t* d_win_idxs,
                                       int win_width,
                                       const int32_t* d_topk_idxs,
                                       int topk_width,
                                       int seq_len,
                                       int32_t* d_combined_idxs,
                                       cudaStream_t stream) {
  if (seq_len <= 0 || (win_width + topk_width) <= 0) return cudaSuccess;
  dim3 grid(((win_width + topk_width) + 255) / 256, seq_len);
  concat_idx_rows_i32_kernel<<<grid, 256, 0, stream>>>(
      d_win_idxs, win_width, d_topk_idxs, topk_width, seq_len, d_combined_idxs);
  return cudaGetLastError();
}

cudaError_t launch_select_candidate_blocks_ws(const float* d_scores,
                                              int rows,
                                              int width,
                                              int fixed_compress_vis,
                                              int start_pos,
                                              int ratio,
                                              int topk_blocks,
                                              int block_size,
                                              float* d_bmax_ws,
                                              uint8_t* d_out_mask,
                                              cudaStream_t stream) {
  if (rows <= 0 || width <= 0) return cudaSuccess;
  select_candidate_blocks_ws_kernel<<<rows, 256, 0, stream>>>(
      d_scores, rows, width, fixed_compress_vis, start_pos, ratio, topk_blocks, block_size, d_bmax_ws, d_out_mask);
  return cudaGetLastError();
}

cudaError_t launch_lightning_indexer_step_ws_f32(const float* d_q,
                                                  const float* d_k,
                                                  const float* d_proj_w,
                                                  const uint8_t* d_cand_mask,
                                                  int seq_len,
                                                  int compress_total,
                                                  int n_heads,
                                                  int idx_dim,
                                                  int start_pos,
                                                  int ratio,
                                                  int index_topk,
                                                  int kv_offset,
                                                  float* d_scores_ws,
                                                  float* d_bmax_ws,
                                                  int cand_topk_blocks,
                                                  int cand_block_size,
                                                  uint8_t* d_out_cand_mask,
                                                  int* d_out_idxs,
                                                  int* out_topk,
                                                  cudaStream_t stream) {
  if (compress_total <= 0 || index_topk <= 0 || seq_len <= 0) {
    if (out_topk != nullptr) *out_topk = 0;
    return cudaSuccess;
  }
  const int topk = std::min(index_topk, compress_total);
  if (out_topk != nullptr) *out_topk = topk;
  const double weight_scale =
      (1.0 / std::sqrt(static_cast<double>(idx_dim))) * (1.0 / std::sqrt(static_cast<double>(n_heads)));
  dim3 grid((compress_total + 127) / 128, seq_len);
  lightning_indexer_scores_kernel<<<grid, 128, 0, stream>>>(
      d_q, d_k, d_proj_w, d_cand_mask, seq_len, compress_total, n_heads, idx_dim,
      start_pos, ratio, weight_scale, d_scores_ws);
  cudaError_t st = cudaGetLastError();
  if (st != cudaSuccess) return st;

  if (d_out_cand_mask != nullptr && cand_topk_blocks > 0 && cand_block_size > 0) {
    st = launch_select_candidate_blocks_ws(
        d_scores_ws, seq_len, compress_total, 0, start_pos, ratio,
        cand_topk_blocks, cand_block_size, d_bmax_ws, d_out_cand_mask, stream);
    if (st != cudaSuccess) return st;
  }

  lightning_indexer_topk_ws_kernel<<<seq_len, 256, 0, stream>>>(
      d_scores_ws, seq_len, compress_total, start_pos, ratio, topk, kv_offset, d_out_idxs);
  return cudaGetLastError();
}

cudaError_t launch_argmax_f32(const float* d_logits,
                              int n_vocab,
                              int32_t* d_out_idx,
                              cudaStream_t stream) {
  if (n_vocab <= 0 || d_logits == nullptr || d_out_idx == nullptr) return cudaErrorInvalidValue;
  argmax_f32_kernel<<<1, 256, 0, stream>>>(d_logits, n_vocab, d_out_idx);
  return cudaGetLastError();
}

}  // namespace ingine::model::deepseek
