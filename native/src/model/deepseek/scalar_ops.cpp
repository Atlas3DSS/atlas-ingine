#include "model/deepseek/scalar_ops.h"
#include "model/deepseek/ggml_tables.h"
#include "model/deepseek/gguf_reader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace ingine::model::deepseek {
namespace {

inline float sigmoid_f32(float x) {
  if (x >= 0.0f) {
    float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  float z = std::exp(x);
  return z / (1.0f + z);
}

inline float fp16_to_f32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
  uint32_t exp = (h >> 10) & 0x1FU;
  uint32_t mant = h & 0x03FFU;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400U) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFU;
      bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000U | (mant << 13);
  } else {
    bits = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// Half of 2^(e - 127) matching ggml_e8m0_to_fp32_half in ggml-impl.h.
inline float e8m0_to_fp32_half(uint8_t x) {
  uint32_t bits = (x < 2) ? (0x00200000U << x) : (static_cast<uint32_t>(x - 1) << 23);
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

}  // namespace

void rmsnorm_ref(const float* x, const float* weight, int n, double eps, float* out) {
  double sum_sq = 0.0;
  for (int i = 0; i < n; ++i) {
    double v = static_cast<double>(x[i]);
    sum_sq += v * v;
  }
  double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(n) + eps);
  for (int i = 0; i < n; ++i) {
    double v = static_cast<double>(x[i]) * inv;
    if (weight) v *= static_cast<double>(weight[i]);
    out[i] = static_cast<float>(v);
  }
}

void hc_split_sinkhorn_ref(const float* mixes,
                           const float* hc_scale,
                           const float* hc_base,
                           int hc_mult,
                           int sinkhorn_iters,
                           float hc_eps,
                           float* out_pre,
                           float* out_post,
                           float* out_comb) {
  for (int j = 0; j < hc_mult; ++j) {
    out_pre[j] = sigmoid_f32(mixes[j] * hc_scale[0] + hc_base[j]) + hc_eps;
    out_post[j] = 2.0f * sigmoid_f32(mixes[hc_mult + j] * hc_scale[1] + hc_base[hc_mult + j]);
  }
  for (int j = 0; j < hc_mult; ++j) {
    for (int k = 0; k < hc_mult; ++k) {
      int idx = 2 * hc_mult + j * hc_mult + k;
      out_comb[j * hc_mult + k] = mixes[idx] * hc_scale[2] + hc_base[idx];
    }
  }

  // Row softmax + eps (matching inference/kernel.py:436-443).
  for (int j = 0; j < hc_mult; ++j) {
    float row_max = out_comb[j * hc_mult];
    for (int k = 1; k < hc_mult; ++k) row_max = std::max(row_max, out_comb[j * hc_mult + k]);
    float row_sum = 0.0f;
    for (int k = 0; k < hc_mult; ++k) {
      float e = std::exp(out_comb[j * hc_mult + k] - row_max);
      out_comb[j * hc_mult + k] = e;
      row_sum += e;
    }
    for (int k = 0; k < hc_mult; ++k) {
      out_comb[j * hc_mult + k] = out_comb[j * hc_mult + k] / row_sum + hc_eps;
    }
  }

  auto normalize_cols = [&]() {
    for (int k = 0; k < hc_mult; ++k) {
      float col_sum = 0.0f;
      for (int j = 0; j < hc_mult; ++j) col_sum += out_comb[j * hc_mult + k];
      float denom = col_sum + hc_eps;
      for (int j = 0; j < hc_mult; ++j) out_comb[j * hc_mult + k] /= denom;
    }
  };
  auto normalize_rows = [&]() {
    for (int j = 0; j < hc_mult; ++j) {
      float row_sum = 0.0f;
      for (int k = 0; k < hc_mult; ++k) row_sum += out_comb[j * hc_mult + k];
      float denom = row_sum + hc_eps;
      for (int k = 0; k < hc_mult; ++k) out_comb[j * hc_mult + k] /= denom;
    }
  };

  normalize_cols();
  for (int iter = 1; iter < sinkhorn_iters; ++iter) {
    normalize_rows();
    normalize_cols();
  }
}

void hc_pre_ref(const float* x, const float* pre, int hc_mult, int dim, float* out) {
  std::fill(out, out + dim, 0.0f);
  for (int h = 0; h < hc_mult; ++h) {
    float p = pre[h];
    const float* xh = x + static_cast<size_t>(h) * dim;
    for (int d = 0; d < dim; ++d) out[d] += p * xh[d];
  }
}

void hc_post_ref(const float* x,
                 const float* residual,
                 const float* post,
                 const float* comb,
                 int hc_mult,
                 int dim,
                 float* out) {
  for (int dst = 0; dst < hc_mult; ++dst) {
    float* out_dst = out + static_cast<size_t>(dst) * dim;
    float p = post[dst];
    for (int d = 0; d < dim; ++d) {
      double acc = static_cast<double>(p) * static_cast<double>(x[d]);
      for (int src = 0; src < hc_mult; ++src) {
        acc += static_cast<double>(comb[src * hc_mult + dst]) *
               static_cast<double>(residual[static_cast<size_t>(src) * dim + d]);
      }
      out_dst[d] = static_cast<float>(acc);
    }
  }
}

void engram_gate_ref(const float* x,
                     const float* key,
                     const float* value,
                     const float* weight_qk,
                     const uint8_t* token_mask,
                     int n_tokens,
                     int hc_mult,
                     int dim,
                     double rms_eps,
                     float clamp_value,
                     float* out,
                     float* out_gates) {
  const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
  for (int t = 0; t < n_tokens; ++t) {
    const float* vt = value + static_cast<size_t>(t) * dim;
    const bool valid = !token_mask || (token_mask[t] != 0);
    for (int s = 0; s < hc_mult; ++s) {
      size_t row_off = (static_cast<size_t>(t) * hc_mult + s) * dim;
      const float* xs = x + row_off;
      const float* ks = key + row_off;
      const float* ws = weight_qk ? (weight_qk + static_cast<size_t>(s) * dim) : nullptr;

      double sum_x2 = 0.0, sum_k2 = 0.0, dot = 0.0;
      for (int d = 0; d < dim; ++d) {
        double xv = xs[d];
        double kv = ks[d];
        double wv = ws ? ws[d] : 1.0;
        sum_x2 += xv * xv;
        sum_k2 += kv * kv;
        dot += xv * wv * kv;
      }
      double rstd = (1.0 / std::sqrt(sum_x2 / dim + rms_eps)) *
                    (1.0 / std::sqrt(sum_k2 / dim + rms_eps));
      float dot_f = static_cast<float>(dot * rstd * inv_sqrt_dim);
      float signed_sqrt = std::copysign(std::sqrt(std::max(std::fabs(dot_f), clamp_value)), dot_f);
      float gate = valid ? sigmoid_f32(signed_sqrt) : 0.0f;
      if (out_gates) out_gates[static_cast<size_t>(t) * hc_mult + s] = gate;

      float* os = out + row_off;
      for (int d = 0; d < dim; ++d) os[d] = xs[d] + gate * vt[d];
    }
  }
}

void moe_route_sqrtsoftplus_ref(const float* logits,
                                const float* bias,
                                int n_experts,
                                int topk,
                                bool norm_topk_prob,
                                float route_scale,
                                int32_t* out_indices,
                                float* out_weights) {
  std::vector<float> scores(static_cast<size_t>(n_experts));
  std::vector<std::pair<float, int32_t>> biased(static_cast<size_t>(n_experts));
  for (int i = 0; i < n_experts; ++i) {
    float x = logits[i];
    float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
    float sc = std::sqrt(sp);
    scores[i] = sc;
    biased[i] = {sc + (bias ? bias[i] : 0.0f), i};
  }
  std::partial_sort(biased.begin(), biased.begin() + topk, biased.end(),
                    [](const auto& a, const auto& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                    });
  float sum = 0.0f;
  for (int k = 0; k < topk; ++k) {
    int32_t idx = biased[k].second;
    out_indices[k] = idx;
    out_weights[k] = scores[idx];
    sum += scores[idx];
  }
  if (norm_topk_prob && topk > 1) {
    float denom = sum + 1e-20f;
    for (int k = 0; k < topk; ++k) out_weights[k] /= denom;
  }
  for (int k = 0; k < topk; ++k) out_weights[k] *= route_scale;
}

void clamp_swiglu_ref(const float* gate,
                      const float* up,
                      int n,
                      float swiglu_limit,
                      float* out) {
  for (int i = 0; i < n; ++i) {
    float g = (swiglu_limit > 0.0f) ? std::min(gate[i], swiglu_limit) : gate[i];
    float u = (swiglu_limit > 0.0f) ? std::clamp(up[i], -swiglu_limit, swiglu_limit) : up[i];
    out[i] = (g * sigmoid_f32(g)) * u;
  }
}

void select_candidate_blocks_ref(const float* logits,
                                 int n_pos,
                                 int compress_len,
                                 int topk_blocks,
                                 int block_size,
                                 std::vector<uint8_t>* out_keep) {
  out_keep->assign(static_cast<size_t>(n_pos), 0);
  if (n_pos <= 0 || block_size <= 0 || compress_len <= 0 || topk_blocks <= 0) return;

  const int num_blocks = (n_pos + block_size - 1) / block_size;
  std::vector<std::pair<float, int>> blk_scores(static_cast<size_t>(num_blocks));
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (int b = 0; b < num_blocks; ++b) {
    float mx = neg_inf;
    int begin = b * block_size;
    int end = std::min(n_pos, begin + block_size);
    for (int p = begin; p < end; ++p) {
      if (p < compress_len && logits[p] > mx) mx = logits[p];
    }
    blk_scores[b] = {mx, b};
  }
  // Pin newest block with large finite score +1e30f (matches llama.cpp-pr30817 / model.py:605-606).
  const int last = (compress_len - 1) / block_size;
  if (last >= 0 && last < num_blocks) {
    blk_scores[last].first = 1e30f;
  }

  const int keep_k = std::min(topk_blocks, num_blocks);
  std::partial_sort(blk_scores.begin(), blk_scores.begin() + keep_k, blk_scores.end(),
                    [](const auto& a, const auto& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                    });
  for (int i = 0; i < keep_k; ++i) {
    if (!(blk_scores[i].first > -std::numeric_limits<float>::infinity())) continue;
    int begin = blk_scores[i].second * block_size;
    int end = std::min(n_pos, begin + block_size);
    for (int p = begin; p < end; ++p) (*out_keep)[p] = 1;
  }
}

void yarn_rope_freqs_ref(int head_dim,
                         int seq_len,
                         int orig_seq_len,
                         float base,
                         float factor,
                         float beta_fast,
                         float beta_slow,
                         std::vector<float>* out_cos,
                         std::vector<float>* out_sin) {
  const int half = head_dim / 2;
  std::vector<float> freqs(static_cast<size_t>(half));
  for (int i = 0; i < half; ++i) {
    freqs[i] = 1.0f / std::pow(base, static_cast<float>(2 * i) / static_cast<float>(head_dim));
  }
  if (orig_seq_len > 0) {
    constexpr double kTwoPi = 6.28318530717958647692;
    auto corrected_dim = [&](float rotations) {
      return static_cast<double>(head_dim) *
             std::log(static_cast<double>(orig_seq_len) / (static_cast<double>(rotations) * kTwoPi)) /
             (2.0 * std::log(static_cast<double>(base)));
    };
    int low = std::max(static_cast<int>(std::floor(corrected_dim(beta_fast))), 0);
    int high = std::min(static_cast<int>(std::ceil(corrected_dim(beta_slow))), head_dim - 1);
    float span = std::max(static_cast<float>(high - low), 1e-3f);
    for (int i = 0; i < half; ++i) {
      float ramp = std::clamp(static_cast<float>(i - low) / span, 0.0f, 1.0f);
      float smooth = 1.0f - ramp;
      freqs[i] = freqs[i] / factor * (1.0f - smooth) + freqs[i] * smooth;
    }
  }
  out_cos->resize(static_cast<size_t>(seq_len) * half);
  out_sin->resize(static_cast<size_t>(seq_len) * half);
  for (int t = 0; t < seq_len; ++t) {
    for (int i = 0; i < half; ++i) {
      float angle = static_cast<float>(t) * freqs[i];
      (*out_cos)[static_cast<size_t>(t) * half + i] = std::cos(angle);
      (*out_sin)[static_cast<size_t>(t) * half + i] = std::sin(angle);
    }
  }
}

void dequant_q8_0_block(const uint8_t* block34, float out32[32]) {
  uint16_t d_bits = static_cast<uint16_t>(block34[0]) | (static_cast<uint16_t>(block34[1]) << 8);
  float d = fp16_to_f32(d_bits);
  const int8_t* qs = reinterpret_cast<const int8_t*>(block34 + 2);
  for (int i = 0; i < 32; ++i) out32[i] = static_cast<float>(qs[i]) * d;
}

void dequant_mxfp4_block(const uint8_t* block17, float out32[32]) {
  static constexpr int8_t kValuesMxfp4[16] = {
      0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  float d = e8m0_to_fp32_half(block17[0]);
  const uint8_t* qs = block17 + 1;
  for (int j = 0; j < 16; ++j) {
    out32[j] = static_cast<float>(kValuesMxfp4[qs[j] & 0x0FU]) * d;
    out32[j + 16] = static_cast<float>(kValuesMxfp4[qs[j] >> 4U]) * d;
  }
}

uint16_t f32_to_bf16_rne(float x) {
  return ggml_tables::f32_to_bf16_rne(x);
}

float bf16_to_f32(uint16_t b) {
  return ggml_tables::bf16_to_f32(b);
}

uint32_t bf16_ulp_distance(uint16_t a, uint16_t b) {
  const auto is_nan = [](uint16_t u) -> bool {
    return (u & 0x7FFFU) > 0x7F80U;
  };
  const auto is_inf = [](uint16_t u) -> bool {
    return (u & 0x7FFFU) == 0x7F80U;
  };
  if (is_nan(a) || is_nan(b)) {
    return std::numeric_limits<uint32_t>::max();
  }
  if (is_inf(a) || is_inf(b)) {
    return (a == b) ? 0U : std::numeric_limits<uint32_t>::max();
  }
  const auto to_ordinal = [](uint16_t u) -> int32_t {
    if ((u & 0x8000U) != 0U) {
      return 0x8000 - static_cast<int32_t>(u & 0x7FFFU);
    }
    return 0x8000 + static_cast<int32_t>(u);
  };
  const int32_t oa = to_ordinal(a);
  const int32_t ob = to_ordinal(b);
  return static_cast<uint32_t>(oa >= ob ? (oa - ob) : (ob - oa));
}

void dequant_iq4_nl_block(const uint8_t* block18, float out32[32]) {
  const float d = ggml_tables::fp16_to_f32(ggml_tables::load_u16_le(block18));
  const uint8_t* qs = block18 + 2;
  for (int j = 0; j < 16; ++j) {
    out32[j] = d * static_cast<float>(ggml_tables::k_kvalues_iq4nl[qs[j] & 0x0FU]);
    out32[j + 16] = d * static_cast<float>(ggml_tables::k_kvalues_iq4nl[qs[j] >> 4U]);
  }
}

void dequant_q5_k_block(const uint8_t* block176, float out256[256]) {
  const float d = ggml_tables::fp16_to_f32(ggml_tables::load_u16_le(block176));
  const float dmin = ggml_tables::fp16_to_f32(ggml_tables::load_u16_le(block176 + 2));
  const uint8_t* scales = block176 + 4;
  const uint8_t* qh = block176 + 16;
  const uint8_t* ql = block176 + 48;

  float* y = out256;
  int is = 0;
  uint8_t u1 = 1;
  uint8_t u2 = 2;
  for (int j = 0; j < 256; j += 64) {
    uint8_t sc = 0;
    uint8_t m = 0;
    ggml_tables::get_scale_min_k4(is + 0, scales, &sc, &m);
    const float d1 = d * static_cast<float>(sc);
    const float m1 = dmin * static_cast<float>(m);
    ggml_tables::get_scale_min_k4(is + 1, scales, &sc, &m);
    const float d2 = d * static_cast<float>(sc);
    const float m2 = dmin * static_cast<float>(m);
    for (int l = 0; l < 32; ++l) {
      *y++ = d1 * static_cast<float>((ql[l] & 0x0FU) + ((qh[l] & u1) ? 16U : 0U)) - m1;
    }
    for (int l = 0; l < 32; ++l) {
      *y++ = d2 * static_cast<float>((ql[l] >> 4U) + ((qh[l] & u2) ? 16U : 0U)) - m2;
    }
    ql += 32;
    is += 2;
    u1 <<= 2U;
    u2 <<= 2U;
  }
}

void dequant_q6_k_block(const uint8_t* block210, float out256[256]) {
  const uint8_t* ql = block210;
  const uint8_t* qh = block210 + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(block210 + 192);
  const float d = ggml_tables::fp16_to_f32(ggml_tables::load_u16_le(block210 + 208));

  float* y = out256;
  for (int n = 0; n < 256; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int8_t q1 =
          static_cast<int8_t>((ql[l + 0] & 0x0FU) | (((qh[l] >> 0U) & 3U) << 4U)) - 32;
      const int8_t q2 =
          static_cast<int8_t>((ql[l + 32] & 0x0FU) | (((qh[l] >> 2U) & 3U) << 4U)) - 32;
      const int8_t q3 =
          static_cast<int8_t>((ql[l + 0] >> 4U) | (((qh[l] >> 4U) & 3U) << 4U)) - 32;
      const int8_t q4 =
          static_cast<int8_t>((ql[l + 32] >> 4U) | (((qh[l] >> 6U) & 3U) << 4U)) - 32;
      y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
      y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
      y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
      y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
    }
    y += 128;
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

void dequant_iq2_xxs_block(const uint8_t* block66, float out256[256]) {
  const float d = ggml_tables::fp16_to_f32(ggml_tables::load_u16_le(block66));
  const uint8_t* qs = block66 + 2;
  float* y = out256;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const uint32_t aux0 = ggml_tables::load_u32_le(qs + 8 * ib32 + 0);
    const uint32_t aux1 = ggml_tables::load_u32_le(qs + 8 * ib32 + 4);
    const float db = d * (0.5f + static_cast<float>(aux1 >> 28U)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const uint8_t grid_idx = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xFFU);
      const uint64_t grid = ggml_tables::k_iq2xxs_grid[grid_idx];
      const uint8_t signs = ggml_tables::k_ksigns_iq2xs[(aux1 >> (7 * l)) & 127U];
      for (int j = 0; j < 8; ++j) {
        const float gv = static_cast<float>((grid >> (8 * j)) & 0xFFU);
        y[j] = db * gv * ((signs & ggml_tables::k_kmask_iq2xs[j]) != 0U ? -1.0f : 1.0f);
      }
      y += 8;
    }
  }
}

void dequant_iq2_s_block(const uint8_t* block82, float out256[256]) {
  const float d = ggml_tables::fp16_to_f32(ggml_tables::load_u16_le(block82));
  const uint8_t* qs = block82 + 2;
  const uint8_t* signs = qs + 32;
  const uint8_t* qh = block82 + 66;
  const uint8_t* scales = block82 + 74;
  float* y = out256;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0x0FU)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4U)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const float dl = (l < 2) ? db0 : db1;
      const uint32_t idx =
          static_cast<uint32_t>(qs[l]) |
          ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300U);
      const uint64_t grid = ggml_tables::k_iq2s_grid[idx];
      for (int j = 0; j < 8; ++j) {
        const float gv = static_cast<float>((grid >> (8 * j)) & 0xFFU);
        y[j] = dl * gv * ((signs[l] & ggml_tables::k_kmask_iq2xs[j]) != 0U ? -1.0f : 1.0f);
      }
      y += 8;
    }
    qs += 4;
    signs += 4;
  }
}

void dequant_iq3_xxs_block(const uint8_t* block98, float out256[256]) {
  const float d = ggml_tables::fp16_to_f32(ggml_tables::load_u16_le(block98));
  const uint8_t* qs = block98 + 2;
  const uint8_t* scales_and_signs = qs + 64;
  float* y = out256;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const uint32_t aux32 = ggml_tables::load_u32_le(scales_and_signs + 4 * ib32);
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
      const uint8_t signs = ggml_tables::k_ksigns_iq2xs[(aux32 >> (7 * l)) & 127U];
      const uint32_t g1 = ggml_tables::k_iq3xxs_grid[qs[2 * l + 0]];
      const uint32_t g2 = ggml_tables::k_iq3xxs_grid[qs[2 * l + 1]];
      for (int j = 0; j < 4; ++j) {
        const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFU);
        const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFU);
        y[j + 0] =
            db * v1 * ((signs & ggml_tables::k_kmask_iq2xs[j + 0]) != 0U ? -1.0f : 1.0f);
        y[j + 4] =
            db * v2 * ((signs & ggml_tables::k_kmask_iq2xs[j + 4]) != 0U ? -1.0f : 1.0f);
      }
      y += 8;
    }
    qs += 8;
  }
}

void dequant_iq3_s_block(const uint8_t* block110, float out256[256]) {
  const float d = ggml_tables::fp16_to_f32(ggml_tables::load_u16_le(block110));
  const uint8_t* qs = block110 + 2;
  const uint8_t* qh = block110 + 66;
  const uint8_t* signs = block110 + 74;
  const uint8_t* scales = block110 + 106;
  float* y = out256;
  for (int ib32 = 0; ib32 < 8; ib32 += 2) {
    const float db1 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] & 0x0FU));
    const float db2 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] >> 4U));
    for (int l = 0; l < 4; ++l) {
      const uint32_t idx1 =
          static_cast<uint32_t>(qs[2 * l + 0]) |
          ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256U);
      const uint32_t idx2 =
          static_cast<uint32_t>(qs[2 * l + 1]) |
          ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256U);
      const uint32_t g1 = ggml_tables::k_iq3s_grid[idx1];
      const uint32_t g2 = ggml_tables::k_iq3s_grid[idx2];
      for (int j = 0; j < 4; ++j) {
        y[j + 0] = db1 * static_cast<float>((g1 >> (8 * j)) & 0xFFU) *
                   ((signs[l] & ggml_tables::k_kmask_iq2xs[j + 0]) != 0U ? -1.0f : 1.0f);
        y[j + 4] = db1 * static_cast<float>((g2 >> (8 * j)) & 0xFFU) *
                   ((signs[l] & ggml_tables::k_kmask_iq2xs[j + 4]) != 0U ? -1.0f : 1.0f);
      }
      y += 8;
    }
    qs += 8;
    signs += 4;
    for (int l = 0; l < 4; ++l) {
      const uint32_t idx1 =
          static_cast<uint32_t>(qs[2 * l + 0]) |
          ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256U);
      const uint32_t idx2 =
          static_cast<uint32_t>(qs[2 * l + 1]) |
          ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256U);
      const uint32_t g1 = ggml_tables::k_iq3s_grid[idx1];
      const uint32_t g2 = ggml_tables::k_iq3s_grid[idx2];
      for (int j = 0; j < 4; ++j) {
        y[j + 0] = db2 * static_cast<float>((g1 >> (8 * j)) & 0xFFU) *
                   ((signs[l] & ggml_tables::k_kmask_iq2xs[j + 0]) != 0U ? -1.0f : 1.0f);
        y[j + 4] = db2 * static_cast<float>((g2 >> (8 * j)) & 0xFFU) *
                   ((signs[l] & ggml_tables::k_kmask_iq2xs[j + 4]) != 0U ? -1.0f : 1.0f);
      }
      y += 8;
    }
    qh += 2;
    qs += 8;
    signs += 4;
  }
}

float decode_fp8_e4m3fn(uint8_t b) {
  return ggml_tables::fp8_e4m3fn_to_f32(b);
}

uint8_t encode_fp8_e4m3fn(float x) {
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 24U) & 0x80U;
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
    return static_cast<uint8_t>(sign | 0x7FU);
  }
  const float v = std::min(std::fabs(x), 448.0f);
  if (v == 0.0f) return static_cast<uint8_t>(sign);
  int e = std::ilogb(v);
  const int step = std::max(-9, e - 3);
  const int q = static_cast<int>(std::nearbyint(std::scalbn(v, -step)));
  const float rounded = std::scalbn(static_cast<float>(q), step);
  if (rounded < 0x1p-6f) {
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(std::min(q, 7)));
  }
  e = std::ilogb(rounded);
  const int m = static_cast<int>(std::nearbyint(std::scalbn(rounded, 3 - e))) - 8;
  const uint32_t exp_bits = static_cast<uint32_t>(std::clamp(e + 7, 1, 15));
  const uint32_t mant_bits = static_cast<uint32_t>(std::clamp(m, 0, (exp_bits == 15U) ? 6 : 7));
  return static_cast<uint8_t>(sign | (exp_bits << 3U) | mant_bits);
}

float decode_fp4_e2m1(uint8_t nib) {
  return ggml_tables::fp4_e2m1_to_f32(nib);
}

float e8m0_to_fp32_host(uint8_t x) {
  return ggml_tables::e8m0_to_fp32(x);
}

bool pack_hf_mxfp4_row_to_ggml(const uint8_t* hf_qs,
                               const uint8_t* hf_scales,
                               int64_t n_elems,
                               uint8_t* dst_ggml_row) {
  if (!hf_qs || !hf_scales || !dst_ggml_row || n_elems < 0 || (n_elems % 32) != 0) {
    return false;
  }
  const int64_t n_blocks = n_elems / 32;
  for (int64_t b = 0; b < n_blocks; ++b) {
    const uint8_t* in_qs = hf_qs + 16 * b;
    uint8_t* out_blk = dst_ggml_row + 17 * b;
    out_blk[0] = hf_scales[b];
    // Permute HF consecutive pairs -> GGML split-half nibbles:
    //   out[2*k]   = lo(e[2*k])   | hi(e[16+2*k])
    //   out[2*k+1] = lo(e[2*k+1]) | hi(e[16+2*k+1])
    for (int k = 0; k < 8; ++k) {
      const uint8_t lo_pair = in_qs[k];
      const uint8_t hi_pair = in_qs[8 + k];
      out_blk[1 + 2 * k] = static_cast<uint8_t>((lo_pair & 0x0FU) | ((hi_pair & 0x0FU) << 4U));
      out_blk[1 + 2 * k + 1] = static_cast<uint8_t>((lo_pair >> 4U) | (hi_pair & 0xF0U));
    }
  }
  return true;
}

bool pack_hf_fp8_row_to_ggml(const uint8_t* hf_fp8_row,
                             const uint8_t* hf_e8m0_scales,
                             int64_t n_elems,
                             uint8_t* dst_row) {
  if (!hf_fp8_row || !hf_e8m0_scales || !dst_row || n_elems < 0 || (n_elems % 32) != 0) {
    return false;
  }
  const int64_t n_blocks = n_elems / 32;
  for (int64_t b = 0; b < n_blocks; ++b) {
    uint8_t* out_blk = dst_row + 33 * b;
    out_blk[0] = hf_e8m0_scales[b];
    std::memcpy(out_blk + 1, hf_fp8_row + 32 * b, 32);
  }
  return true;
}

bool pack_hf_nvfp4_g16_row_to_ggml(const uint8_t* hf_qs,
                                   const uint8_t* hf_e4m3_scales,
                                   float weight_scale_2,
                                   int64_t n_elems,
                                   uint8_t* dst_row) {
  if (!hf_qs || !hf_e4m3_scales || !dst_row || n_elems < 0 || (n_elems % 16) != 0) {
    return false;
  }
  uint32_t s2_bits = 0;
  std::memcpy(&s2_bits, &weight_scale_2, sizeof(s2_bits));
  dst_row[0] = static_cast<uint8_t>(s2_bits & 0xFFU);
  dst_row[1] = static_cast<uint8_t>((s2_bits >> 8U) & 0xFFU);
  dst_row[2] = static_cast<uint8_t>((s2_bits >> 16U) & 0xFFU);
  dst_row[3] = static_cast<uint8_t>((s2_bits >> 24U) & 0xFFU);
  const int64_t n_groups = n_elems / 16;
  for (int64_t g = 0; g < n_groups; ++g) {
    uint8_t* out_blk = dst_row + 4 + 9 * g;
    out_blk[0] = hf_e4m3_scales[g];
    std::memcpy(out_blk + 1, hf_qs + 8 * g, 8);
  }
  return true;
}

void dequant_hf_fp8_e4m3_ue8m0_block(const uint8_t* block33, float out32[32]) {
  const float scale = ggml_tables::e8m0_to_fp32(block33[0]);
  for (int i = 0; i < 32; ++i) {
    out32[i] = ggml_tables::fp8_e4m3fn_to_f32(block33[1 + i]) * scale;
  }
}

bool dequant_hf_nvfp4_g16_row(const uint8_t* raw_row, int64_t n_elems, float* out) {
  if (!raw_row || !out || n_elems < 0 || (n_elems % 16) != 0) {
    return false;
  }
  const uint32_t s2_bits = ggml_tables::load_u32_le(raw_row);
  float s2 = 0.0f;
  std::memcpy(&s2, &s2_bits, sizeof(s2));
  const int64_t n_groups = n_elems / 16;
  for (int64_t g = 0; g < n_groups; ++g) {
    const uint8_t* blk = raw_row + 4 + 9 * g;
    const float sc = ggml_tables::fp8_e4m3fn_to_f32(blk[0]) * s2;
    for (int k = 0; k < 8; ++k) {
      const uint8_t packed = blk[1 + k];
      out[16 * g + 2 * k] = ggml_tables::fp4_e2m1_to_f32(packed & 0x0FU) * sc;
      out[16 * g + 2 * k + 1] = ggml_tables::fp4_e2m1_to_f32(packed >> 4U) * sc;
    }
  }
  return true;
}

bool dequant_ggml_row(uint32_t ggml_type,
                      const uint8_t* raw_row,
                      int64_t n_elems,
                      float* out) {
  if (n_elems < 0 || raw_row == nullptr || out == nullptr) {
    return false;
  }
  const auto t = static_cast<GgmlType>(ggml_type);
  switch (t) {
    case GgmlType::F32:
      std::memcpy(out, raw_row, static_cast<size_t>(n_elems) * sizeof(float));
      return true;
    case GgmlType::F16:
      for (int64_t i = 0; i < n_elems; ++i) {
        out[i] = ggml_tables::fp16_to_f32(ggml_tables::load_u16_le(raw_row + 2 * i));
      }
      return true;
    case GgmlType::BF16:
      for (int64_t i = 0; i < n_elems; ++i) {
        out[i] = ggml_tables::bf16_to_f32(ggml_tables::load_u16_le(raw_row + 2 * i));
      }
      return true;
    case GgmlType::Q8_0:
      if (n_elems % 32 != 0) return false;
      for (int64_t b = 0; b < n_elems / 32; ++b) dequant_q8_0_block(raw_row + 34 * b, out + 32 * b);
      return true;
    case GgmlType::MXFP4:
      if (n_elems % 32 != 0) return false;
      for (int64_t b = 0; b < n_elems / 32; ++b) dequant_mxfp4_block(raw_row + 17 * b, out + 32 * b);
      return true;
    case GgmlType::IQ4_NL:
      if (n_elems % 32 != 0) return false;
      for (int64_t b = 0; b < n_elems / 32; ++b) dequant_iq4_nl_block(raw_row + 18 * b, out + 32 * b);
      return true;
    case GgmlType::Q5_K:
      if (n_elems % 256 != 0) return false;
      for (int64_t b = 0; b < n_elems / 256; ++b) dequant_q5_k_block(raw_row + 176 * b, out + 256 * b);
      return true;
    case GgmlType::Q6_K:
      if (n_elems % 256 != 0) return false;
      for (int64_t b = 0; b < n_elems / 256; ++b) dequant_q6_k_block(raw_row + 210 * b, out + 256 * b);
      return true;
    case GgmlType::IQ2_XXS:
      if (n_elems % 256 != 0) return false;
      for (int64_t b = 0; b < n_elems / 256; ++b) dequant_iq2_xxs_block(raw_row + 66 * b, out + 256 * b);
      return true;
    case GgmlType::IQ2_S:
      if (n_elems % 256 != 0) return false;
      for (int64_t b = 0; b < n_elems / 256; ++b) dequant_iq2_s_block(raw_row + 82 * b, out + 256 * b);
      return true;
    case GgmlType::IQ3_XXS:
      if (n_elems % 256 != 0) return false;
      for (int64_t b = 0; b < n_elems / 256; ++b) dequant_iq3_xxs_block(raw_row + 98 * b, out + 256 * b);
      return true;
    case GgmlType::IQ3_S:
      if (n_elems % 256 != 0) return false;
      for (int64_t b = 0; b < n_elems / 256; ++b) dequant_iq3_s_block(raw_row + 110 * b, out + 256 * b);
      return true;
    case GgmlType::HF_FP8_E4M3_UE8M0:
      if (n_elems % 32 != 0) return false;
      for (int64_t b = 0; b < n_elems / 32; ++b) {
        dequant_hf_fp8_e4m3_ue8m0_block(raw_row + 33 * b, out + 32 * b);
      }
      return true;
    case GgmlType::HF_NVFP4_G16:
      return dequant_hf_nvfp4_g16_row(raw_row, n_elems, out);
    default:
      return false;
  }
}

void apply_rope_norm_ref(const float* x,
                         const float* cos_tbl,
                         const float* sin_tbl,
                         int seq_len,
                         int n_heads,
                         int head_dim,
                         int rope_dim,
                         int pos_offset,
                         int pos_stride,
                         bool inverse,
                         float* out) {
  const int nope_dim = head_dim - rope_dim;
  const int half = rope_dim / 2;
  const float sign_sin = inverse ? -1.0f : 1.0f;
  for (int t = 0; t < seq_len; ++t) {
    const int pos = pos_offset + t * pos_stride;
    const float* c_row = cos_tbl + static_cast<size_t>(pos) * half;
    const float* s_row = sin_tbl + static_cast<size_t>(pos) * half;
    for (int h = 0; h < n_heads; ++h) {
      const float* in_head = x + (static_cast<size_t>(t) * n_heads + h) * head_dim;
      float* out_head = out + (static_cast<size_t>(t) * n_heads + h) * head_dim;
      if (out_head != in_head && nope_dim > 0) {
        std::copy(in_head, in_head + nope_dim, out_head);
      }
      for (int p = 0; p < half; ++p) {
        const float re = in_head[nope_dim + 2 * p];
        const float im = in_head[nope_dim + 2 * p + 1];
        const float c = c_row[p];
        const float s = sign_sin * s_row[p];
        out_head[nope_dim + 2 * p] = re * c - im * s;
        out_head[nope_dim + 2 * p + 1] = re * s + im * c;
      }
    }
  }
}

void csa_compress_pool_ref(const float* x_kv,
                           const float* x_score,
                           const float* norm_weight,
                           int seq_len,
                           int head_dim,
                           int ratio,
                           int start_pos,
                           double eps,
                           float* partial_kv,
                           float* partial_score,
                           float* out_latents,
                           int* out_groups) {
  *out_groups = 0;
  if (ratio <= 0 || seq_len <= 0) return;
  if (ratio == 1) {
    for (int t = 0; t < seq_len; ++t) {
      rmsnorm_ref(x_kv + static_cast<size_t>(t) * head_dim,
                  norm_weight,
                  head_dim,
                  eps,
                  out_latents + static_cast<size_t>(t) * head_dim);
    }
    *out_groups = seq_len;
    return;
  }
  std::vector<float> pooled(static_cast<size_t>(head_dim), 0.0f);
  int produced = 0;
  for (int t = 0; t < seq_len; ++t) {
    const int pos = start_pos + t;
    const int slot = pos % ratio;
    const float* kv_t = x_kv + static_cast<size_t>(t) * head_dim;
    const float* sc_t = x_score + static_cast<size_t>(t) * head_dim;
    std::copy(kv_t, kv_t + head_dim, partial_kv + static_cast<size_t>(slot) * head_dim);
    std::copy(sc_t, sc_t + head_dim, partial_score + static_cast<size_t>(slot) * head_dim);
    if ((pos + 1) % ratio == 0) {
      for (int d = 0; d < head_dim; ++d) {
        float max_s = -std::numeric_limits<float>::infinity();
        for (int r = 0; r < ratio; ++r) {
          max_s = std::max(max_s, partial_score[static_cast<size_t>(r) * head_dim + d]);
        }
        double denom = 0.0;
        double acc = 0.0;
        for (int r = 0; r < ratio; ++r) {
          const double w =
              std::exp(static_cast<double>(partial_score[static_cast<size_t>(r) * head_dim + d]) -
                       static_cast<double>(max_s));
          denom += w;
          acc += w * static_cast<double>(partial_kv[static_cast<size_t>(r) * head_dim + d]);
        }
        pooled[static_cast<size_t>(d)] = static_cast<float>(acc / denom);
      }
      rmsnorm_ref(pooled.data(),
                  norm_weight,
                  head_dim,
                  eps,
                  out_latents + static_cast<size_t>(produced) * head_dim);
      ++produced;
    }
  }
  *out_groups = produced;
}

void lightning_indexer_step_ref(const float* q,
                                const float* k,
                                const float* proj_weights,
                                const uint8_t* candidate_mask,
                                int seq_len,
                                int compress_total,
                                int n_heads,
                                int idx_dim,
                                int start_pos,
                                int ratio,
                                int index_topk,
                                int kv_offset,
                                int* out_idxs,
                                int* out_topk,
                                float* out_scores) {
  if (compress_total <= 0 || index_topk <= 0 || seq_len <= 0) {
    if (out_topk != nullptr) *out_topk = 0;
    return;
  }
  const int topk = std::min(index_topk, compress_total);
  if (out_topk != nullptr) *out_topk = topk;
  const double weight_scale =
      (1.0 / std::sqrt(static_cast<double>(idx_dim))) *
      (1.0 / std::sqrt(static_cast<double>(n_heads)));

  std::vector<float> scores(static_cast<size_t>(compress_total));
  std::vector<int> order(static_cast<size_t>(compress_total));
  std::vector<int> kept;
  kept.reserve(static_cast<size_t>(topk));

  for (int t = 0; t < seq_len; ++t) {
    const int comp_vis = (start_pos + t + 1) / ratio;
    const float* pw_t = proj_weights + static_cast<size_t>(t) * n_heads;
    for (int c = 0; c < compress_total; ++c) {
      float score = -std::numeric_limits<float>::infinity();
      if (c < comp_vis &&
          (candidate_mask == nullptr ||
           candidate_mask[static_cast<size_t>(t) * compress_total + c] != 0U)) {
        const float* k_c = k + static_cast<size_t>(c) * idx_dim;
        double sum = 0.0;
        for (int h = 0; h < n_heads; ++h) {
          const float* q_th = q + (static_cast<size_t>(t) * n_heads + h) * idx_dim;
          double dot = 0.0;
          for (int d = 0; d < idx_dim; ++d) {
            dot += static_cast<double>(q_th[d]) * static_cast<double>(k_c[d]);
          }
          if (dot > 0.0) {
            sum += dot * (static_cast<double>(pw_t[h]) * weight_scale);
          }
        }
        score = static_cast<float>(sum);
      }
      scores[static_cast<size_t>(c)] = score;
      if (out_scores != nullptr) {
        out_scores[static_cast<size_t>(t) * compress_total + c] = score;
      }
    }

    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(),
                      order.begin() + topk,
                      order.end(),
                      [&](int a, int b) {
                        const float sa = scores[static_cast<size_t>(a)];
                        const float sb = scores[static_cast<size_t>(b)];
                        if (sa != sb) return sa > sb;
                        return a < b;
                      });
    kept.clear();
    for (int j = 0; j < topk; ++j) {
      const int idx = order[static_cast<size_t>(j)];
      if (idx < comp_vis && std::isfinite(scores[static_cast<size_t>(idx)])) {
        kept.push_back(idx + kv_offset);
      }
    }
    std::sort(kept.begin(), kept.end());
    int* dst = out_idxs + static_cast<size_t>(t) * topk;
    for (int j = 0; j < topk; ++j) {
      dst[j] = (j < static_cast<int>(kept.size())) ? kept[static_cast<size_t>(j)] : -1;
    }
  }
}

void sparse_attn_with_sink_ref(const float* q,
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
  std::vector<double> logits(static_cast<size_t>(std::max(0, topk_width)));
  std::vector<double> acc(static_cast<size_t>(head_dim));
  for (int t = 0; t < seq_len; ++t) {
    const int* row_idxs = topk_idxs + static_cast<size_t>(t) * topk_width;
    for (int h = 0; h < n_heads; ++h) {
      const float* q_th = q + (static_cast<size_t>(t) * n_heads + h) * head_dim;
      float* out_th = out + (static_cast<size_t>(t) * n_heads + h) * head_dim;
      double max_logit = -std::numeric_limits<double>::infinity();
      bool has_valid = false;
      for (int k = 0; k < topk_width; ++k) {
        const int idx = row_idxs[k];
        if (idx < 0 || idx >= kv_total) {
          logits[static_cast<size_t>(k)] = -std::numeric_limits<double>::infinity();
          continue;
        }
        const float* kv_i = kv + static_cast<size_t>(idx) * head_dim;
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(q_th[d]) * static_cast<double>(kv_i[d]);
        }
        const double s = dot * static_cast<double>(softmax_scale);
        logits[static_cast<size_t>(k)] = s;
        if (!has_valid || s > max_logit) {
          max_logit = s;
          has_valid = true;
        }
      }
      if (!has_valid) {
        std::fill(out_th, out_th + head_dim, 0.0f);
        continue;
      }
      const double max_all = std::max(max_logit, static_cast<double>(attn_sink[h]));
      double denom = std::exp(static_cast<double>(attn_sink[h]) - max_all);
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int k = 0; k < topk_width; ++k) {
        const int idx = row_idxs[k];
        if (idx < 0 || idx >= kv_total) continue;
        const double w = std::exp(logits[static_cast<size_t>(k)] - max_all);
        denom += w;
        const float* kv_i = kv + static_cast<size_t>(idx) * head_dim;
        for (int d = 0; d < head_dim; ++d) {
          acc[static_cast<size_t>(d)] += w * static_cast<double>(kv_i[d]);
        }
      }
      const double inv_denom = 1.0 / denom;
      for (int d = 0; d < head_dim; ++d) {
        out_th[d] = static_cast<float>(acc[static_cast<size_t>(d)] * inv_denom);
      }
    }
  }
}

}  // namespace ingine::model::deepseek
