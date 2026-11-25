#include "model/deepseek/scalar_ops.h"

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

}  // namespace ingine::model::deepseek
