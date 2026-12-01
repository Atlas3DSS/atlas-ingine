#include "glm5/glm5_ref_cpu.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace ingine::glm5 {
namespace {

inline float sigmoid_f32(double x) noexcept {
  return static_cast<float>(1.0 / (1.0 + std::exp(-x)));
}

inline float silu_f32(float x) noexcept {
  return x * sigmoid_f32(static_cast<double>(x));
}

// Matrix-vector/matrix multiply: W is [out, in] (GGML {in, out}), X is [T, in], Y is [T, out].
std::vector<float> matmul_wt_x(const std::vector<float>& w, int out_dim, int in_dim, const std::vector<float>& x,
                               int T) {
  std::vector<float> y(static_cast<std::size_t>(T) * static_cast<std::size_t>(out_dim));
  for (int t = 0; t < T; ++t) {
    const float* xt = x.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(in_dim);
    float* yt = y.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(out_dim);
    for (int o = 0; o < out_dim; ++o) {
      const float* wo = w.data() + static_cast<std::size_t>(o) * static_cast<std::size_t>(in_dim);
      double acc = 0.0;
      for (int i = 0; i < in_dim; ++i) acc += static_cast<double>(wo[i]) * static_cast<double>(xt[i]);
      yt[o] = static_cast<float>(acc);
    }
  }
  return y;
}

std::vector<float> rms_norm_rows(const float* x, const float* w, int dim, int n_rows, float eps) {
  std::vector<float> y(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(dim));
  for (int r = 0; r < n_rows; ++r) {
    const float* xr = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
    float* yr = y.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) ss += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(eps));
    for (int i = 0; i < dim; ++i) {
      const float scaled = static_cast<float>(static_cast<double>(xr[i]) * inv);
      yr[i] = w != nullptr ? static_cast<float>(scaled * w[i]) : scaled;
    }
  }
  return y;
}

std::vector<float> layer_norm_rows(const float* x, const float* w, const float* b, int dim, int n_rows, float eps) {
  std::vector<float> y(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(dim));
  for (int r = 0; r < n_rows; ++r) {
    const float* xr = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
    float* yr = y.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
    double sum = 0.0;
    for (int i = 0; i < dim; ++i) sum += static_cast<double>(xr[i]);
    const double mu = sum / static_cast<double>(dim);
    double var = 0.0;
    for (int i = 0; i < dim; ++i) {
      const double d = static_cast<double>(xr[i]) - mu;
      var += d * d;
    }
    var /= static_cast<double>(dim);
    const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
    for (int i = 0; i < dim; ++i) {
      float v = static_cast<float>((static_cast<double>(xr[i]) - mu) * inv);
      if (w != nullptr) v = static_cast<float>(v * w[i]);
      if (b != nullptr) v = static_cast<float>(v + b[i]);
      yr[i] = v;
    }
  }
  return y;
}

void gdn_l2_norm_inplace(float* x, int dim, float eps = 1e-6f) {
  double ss = 0.0;
  for (int i = 0; i < dim; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  const double inv = 1.0 / std::sqrt(ss + static_cast<double>(eps));
  for (int i = 0; i < dim; ++i) x[i] = static_cast<float>(static_cast<double>(x[i]) * inv);
}

std::vector<float> swiglu_clamp_vec(const float* gate, const float* up, int dim, float limit,
                                    const Glm5RefAblations& abl) {
  std::vector<float> out(static_cast<std::size_t>(dim));
  for (int i = 0; i < dim; ++i) {
    float g = gate[i];
    float u = up[i];
    if (!abl.no_swiglu_clamp) {
      g = std::min(g, limit);
      u = std::clamp(u, -limit, limit);
    }
    out[static_cast<std::size_t>(i)] = silu_f32(g) * u;
  }
  return out;
}

std::vector<int> top_k_desc(const float* scores, int n, int k) {
  const int take = std::min(n, k);
  std::vector<int> idx(static_cast<std::size_t>(n));
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
    return static_cast<double>(scores[a]) > static_cast<double>(scores[b]);
  });
  idx.resize(static_cast<std::size_t>(take));
  return idx;
}

void record_seam(Glm5ForwardTrace* trace, const std::string& key, const std::vector<float>& vals) {
  if (trace != nullptr) trace->seams[key] = vals;
}

std::vector<float> hc_sinkhorn_one(std::vector<float> comb, int hc, int iters, float eps,
                                   const Glm5RefAblations& abl) {
  // comb[dst + hc * src] matches glm.py (dst, src) column-major in src-major flat order.
  if (abl.skip_sinkhorn) return comb;

  // Softmax over dst for each src.
  for (int s = 0; s < hc; ++s) {
    double max_v = -std::numeric_limits<double>::infinity();
    for (int d = 0; d < hc; ++d) max_v = std::max(max_v, static_cast<double>(comb[d + hc * s]));
    double sum = 0.0;
    std::vector<double> e(static_cast<std::size_t>(hc));
    for (int d = 0; d < hc; ++d) {
      e[static_cast<std::size_t>(d)] = std::exp(static_cast<double>(comb[d + hc * s]) - max_v);
      sum += e[static_cast<std::size_t>(d)];
    }
    for (int d = 0; d < hc; ++d) {
      comb[d + hc * s] = static_cast<float>(e[static_cast<std::size_t>(d)] / sum) + eps;
    }
  }

  auto norm_dst = [&] {
    for (int d = 0; d < hc; ++d) {
      float sum = 0.0f;
      for (int s = 0; s < hc; ++s) sum += comb[d + hc * s];
      const float denom = sum + eps;
      for (int s = 0; s < hc; ++s) comb[d + hc * s] /= denom;
    }
  };
  auto norm_src = [&] {
    for (int s = 0; s < hc; ++s) {
      float sum = 0.0f;
      for (int d = 0; d < hc; ++d) sum += comb[d + hc * s];
      const float denom = sum + eps;
      for (int d = 0; d < hc; ++d) comb[d + hc * s] /= denom;
    }
  };

  norm_dst();
  for (int it = 1; it < iters; ++it) {
    norm_src();
    norm_dst();
  }
  return comb;
}

struct HcPreResult {
  std::vector<float> mixed;  // [T, n_embd]
  std::vector<float> post;   // [T, hc]
  std::vector<float> comb;   // [T, hc * hc] (comb[t*hc*hc + dst + hc*src])
};

HcPreResult run_hc_pre(const Glm5Config& cfg, const Glm5GgufSet& set, const std::vector<float>& R, int T, int il,
                       const std::string& half, Glm5ForwardTrace* trace, const Glm5RefAblations& abl) {
  const int H = cfg.n_embd;
  const int hc = cfg.hc_mult;
  const int hc_mix = cfg.hc_mix_dim();
  const std::string p = "blk." + std::to_string(il) + ".hc_" + half;
  const auto fn = set.read_f32(p + "_fn.weight");
  const auto base = set.read_f32(p + "_base.weight");
  const auto scale = set.read_f32(p + "_scale.weight");

  const std::vector<float> flat_norm =
      abl.per_stream_norm ? rms_norm_rows(R.data(), nullptr, H, T * hc, cfg.norm_rms_eps)
                          : rms_norm_rows(R.data(), nullptr, hc * H, T, cfg.norm_rms_eps);
  const std::vector<float> mixes = matmul_wt_x(fn, hc_mix, hc * H, flat_norm, T);
  record_seam(trace, "hc_mixes_" + half + "-" + std::to_string(il), mixes);

  HcPreResult res;
  res.mixed.assign(static_cast<std::size_t>(T) * H, 0.0f);
  res.post.resize(static_cast<std::size_t>(T) * hc);
  res.comb.resize(static_cast<std::size_t>(T) * hc * hc);
  std::vector<float> pre_all(static_cast<std::size_t>(T) * hc);

  for (int t = 0; t < T; ++t) {
    const float* mt = mixes.data() + static_cast<std::size_t>(t) * hc_mix;
    for (int s = 0; s < hc; ++s) {
      const float pre_s = sigmoid_f32(static_cast<double>(mt[s] * scale[0] + base[s])) + cfg.hc_eps;
      pre_all[static_cast<std::size_t>(t) * hc + s] = pre_s;
      const float* rs = R.data() + (static_cast<std::size_t>(t) * hc + s) * H;
      float* out = res.mixed.data() + static_cast<std::size_t>(t) * H;
      for (int e = 0; e < H; ++e) out[e] += rs[e] * pre_s;
    }
    for (int d = 0; d < hc; ++d) {
      res.post[static_cast<std::size_t>(t) * hc + d] =
          2.0f * sigmoid_f32(static_cast<double>(mt[hc + d] * scale[1] + base[hc + d]));
    }
    std::vector<float> comb_t(static_cast<std::size_t>(hc) * hc);
    for (int i = 0; i < hc * hc; ++i) {
      comb_t[static_cast<std::size_t>(i)] = mt[2 * hc + i] * scale[2] + base[2 * hc + i];
    }
    comb_t = hc_sinkhorn_one(std::move(comb_t), hc, cfg.hc_sinkhorn_iters, cfg.hc_eps, abl);
    std::copy(comb_t.begin(), comb_t.end(), res.comb.data() + static_cast<std::size_t>(t) * hc * hc);
  }

  record_seam(trace, "hc_pre_" + half + "-" + std::to_string(il), pre_all);
  record_seam(trace, "hc_post_" + half + "-" + std::to_string(il), res.post);
  record_seam(trace, "hc_comb_" + half + "-" + std::to_string(il), res.comb);
  return res;
}

std::vector<float> run_hc_post(const std::vector<float>& block_out, const std::vector<float>& residual,
                               const HcPreResult& pre, int T, int H, int hc) {
  std::vector<float> out(residual.size(), 0.0f);
  for (int t = 0; t < T; ++t) {
    const float* bo = block_out.data() + static_cast<std::size_t>(t) * H;
    const float* pt = pre.post.data() + static_cast<std::size_t>(t) * hc;
    const float* ct = pre.comb.data() + static_cast<std::size_t>(t) * hc * hc;
    for (int d = 0; d < hc; ++d) {
      float* dst = out.data() + (static_cast<std::size_t>(t) * hc + d) * H;
      for (int e = 0; e < H; ++e) dst[e] = bo[e] * pt[d];
      for (int s = 0; s < hc; ++s) {
        const float w = ct[d + hc * s];
        const float* rs = residual.data() + (static_cast<std::size_t>(t) * hc + s) * H;
        for (int e = 0; e < H; ++e) dst[e] += w * rs[e];
      }
    }
  }
  return out;
}

std::vector<float> conv1d_causal_silu(const std::vector<float>& x_proj, const std::vector<float>& conv_w, int d_inner,
                                      int d_conv, int T) {
  std::vector<float> out(static_cast<std::size_t>(T) * d_inner);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < d_inner; ++c) {
      double acc = 0.0;
      const float* wc = conv_w.data() + static_cast<std::size_t>(c) * d_conv;
      for (int tap = 0; tap < d_conv; ++tap) {
        const int src = t - (d_conv - 1) + tap;
        if (src >= 0) {
          acc += static_cast<double>(wc[tap]) * static_cast<double>(x_proj[static_cast<std::size_t>(src) * d_inner + c]);
        }
      }
      out[static_cast<std::size_t>(t) * d_inner + c] = silu_f32(static_cast<float>(acc));
    }
  }
  return out;
}

std::vector<float> run_kda_layer(const Glm5Config& cfg, const Glm5GgufSet& set, const std::vector<float>& cur, int T,
                                 int il, Glm5ForwardTrace* trace, const Glm5RefAblations& abl) {
  const int H = cfg.n_embd;
  const int nh = cfg.kda_num_heads;
  const int dk = cfg.kda_head_dim;
  const int d_inner = cfg.kda_inner_dim();
  const int d_conv = cfg.ssm_d_conv;
  const std::string p = "blk." + std::to_string(il) + ".";

  const auto wq = set.read_f32(p + "attn_q.weight");
  const auto wk = set.read_f32(p + "attn_k.weight");
  const auto wv = set.read_f32(p + "attn_v.weight");
  const auto cq = set.read_f32(p + "ssm_conv1d_q.weight");
  const auto ck = set.read_f32(p + "ssm_conv1d_k.weight");
  const auto cv = set.read_f32(p + "ssm_conv1d_v.weight");

  auto q_c = conv1d_causal_silu(matmul_wt_x(wq, d_inner, H, cur, T), cq, d_inner, d_conv, T);
  auto k_c = conv1d_causal_silu(matmul_wt_x(wk, d_inner, H, cur, T), ck, d_inner, d_conv, T);
  const auto v_c = conv1d_causal_silu(matmul_wt_x(wv, d_inner, H, cur, T), cv, d_inner, d_conv, T);
  record_seam(trace, "kda_q_conv-" + std::to_string(il), q_c);
  record_seam(trace, "kda_k_conv-" + std::to_string(il), k_c);
  record_seam(trace, "kda_v_conv-" + std::to_string(il), v_c);

  const auto fa = matmul_wt_x(set.read_f32(p + "ssm_f_a.weight"), dk, H, cur, T);
  auto g1_raw = matmul_wt_x(set.read_f32(p + "ssm_f_b.weight"), d_inner, dk, fa, T);
  const auto dt_bias = set.read_f32(p + "ssm_dt.bias");
  const auto ssm_a = set.read_f32(p + "ssm_a");
  std::vector<float> g1(static_cast<std::size_t>(T) * d_inner);
  for (int t = 0; t < T; ++t) {
    for (int h = 0; h < nh; ++h) {
      for (int i = 0; i < dk; ++i) {
        const int idx = h * dk + i;
        const double pre = -(static_cast<double>(g1_raw[static_cast<std::size_t>(t) * d_inner + idx]) +
                             static_cast<double>(dt_bias[idx])) *
                           static_cast<double>(ssm_a[h]);
        g1[static_cast<std::size_t>(t) * d_inner + idx] = cfg.kda_gate_lower_bound * sigmoid_f32(pre);
      }
    }
  }
  record_seam(trace, "kda_g1-" + std::to_string(il), g1);

  auto beta = matmul_wt_x(set.read_f32(p + "ssm_beta.weight"), nh, H, cur, T);
  for (float& b : beta) b = sigmoid_f32(static_cast<double>(b));
  record_seam(trace, "kda_beta-" + std::to_string(il), beta);

  for (int t = 0; t < T; ++t) {
    for (int h = 0; h < nh; ++h) {
      gdn_l2_norm_inplace(q_c.data() + (static_cast<std::size_t>(t) * nh + h) * dk, dk);
      gdn_l2_norm_inplace(k_c.data() + (static_cast<std::size_t>(t) * nh + h) * dk, dk);
    }
  }

  std::vector<float> o(static_cast<std::size_t>(T) * d_inner, 0.0f);
  const double scale = 1.0 / std::sqrt(static_cast<double>(dk));
  for (int h = 0; h < nh; ++h) {
    std::vector<double> S(static_cast<std::size_t>(dk) * dk, 0.0);
    std::vector<double> stk(static_cast<std::size_t>(dk));
    std::vector<double> delta(static_cast<std::size_t>(dk));
    for (int t = 0; t < T; ++t) {
      const float* qt = q_c.data() + (static_cast<std::size_t>(t) * nh + h) * dk;
      const float* kt = k_c.data() + (static_cast<std::size_t>(t) * nh + h) * dk;
      const float* vt = v_c.data() + (static_cast<std::size_t>(t) * nh + h) * dk;
      const float* g1t = g1.data() + (static_cast<std::size_t>(t) * nh + h) * dk;
      const double bt = static_cast<double>(beta[static_cast<std::size_t>(t) * nh + h]);

      for (int i = 0; i < dk; ++i) {
        const double decay = std::exp(static_cast<double>(g1t[i]));
        for (int j = 0; j < dk; ++j) S[static_cast<std::size_t>(i) * dk + j] *= decay;
      }
      for (int j = 0; j < dk; ++j) {
        double dot = 0.0;
        for (int i = 0; i < dk; ++i) dot += S[static_cast<std::size_t>(i) * dk + j] * static_cast<double>(kt[i]);
        stk[static_cast<std::size_t>(j)] = dot;
        const double target = abl.skip_kda_delta ? static_cast<double>(vt[j]) : (static_cast<double>(vt[j]) - dot);
        delta[static_cast<std::size_t>(j)] = target * bt;
      }
      for (int i = 0; i < dk; ++i) {
        const double ki = static_cast<double>(kt[i]);
        for (int j = 0; j < dk; ++j) S[static_cast<std::size_t>(i) * dk + j] += ki * delta[static_cast<std::size_t>(j)];
      }
      float* ot = o.data() + (static_cast<std::size_t>(t) * nh + h) * dk;
      for (int j = 0; j < dk; ++j) {
        double dot = 0.0;
        for (int i = 0; i < dk; ++i) dot += S[static_cast<std::size_t>(i) * dk + j] * static_cast<double>(qt[i]);
        ot[j] = static_cast<float>(dot * scale);
      }
    }
  }
  record_seam(trace, "kda_scan_out-" + std::to_string(il), o);

  const auto ga = matmul_wt_x(set.read_f32(p + "ssm_g_a.weight"), dk, H, cur, T);
  const auto g2 = matmul_wt_x(set.read_f32(p + "ssm_g_b.weight"), d_inner, dk, ga, T);
  record_seam(trace, "kda_g2-" + std::to_string(il), g2);

  const auto ssm_norm = set.read_f32(p + "ssm_norm.weight");
  std::vector<float> normed = rms_norm_rows(o.data(), ssm_norm.data(), dk, T * nh, cfg.norm_rms_eps);
  record_seam(trace, "kda_normed-" + std::to_string(il), normed);

  for (std::size_t i = 0; i < normed.size(); ++i) {
    normed[i] *= sigmoid_f32(static_cast<double>(g2[i]));
  }
  const auto out = matmul_wt_x(set.read_f32(p + "attn_output.weight"), H, d_inner, normed, T);
  record_seam(trace, "kda_out-" + std::to_string(il), out);
  return out;
}

std::vector<float> run_dsa_layer(const Glm5Config& cfg, const Glm5GgufSet& set, const std::vector<float>& cur, int T,
                                 int il, Glm5ForwardTrace* trace, const Glm5RefAblations& abl) {
  const int H = cfg.n_embd;
  const int nh = cfg.n_head;
  const int q_lora = cfg.q_lora_rank;
  const int kv_lora = cfg.kv_lora_rank;
  const int mla_k = cfg.qk_nope_head_dim;
  const int mla_v = cfg.v_head_dim;
  const int idx_h = cfg.idx_n_head;
  const int idx_d = cfg.idx_key_dim;
  const int kpool = cfg.idx_kpool;
  const std::string p = "blk." + std::to_string(il) + ".";

  const auto qr_proj = matmul_wt_x(set.read_f32(p + "attn_q_a.weight"), q_lora, H, cur, T);
  const auto qr = rms_norm_rows(qr_proj.data(), set.read_f32(p + "attn_q_a_norm.weight").data(), q_lora, T,
                                cfg.norm_rms_eps);
  record_seam(trace, "q_resid-" + std::to_string(il), qr);

  const auto q = matmul_wt_x(set.read_f32(p + "attn_q_b.weight"), nh * mla_k, q_lora, qr, T);

  const auto kv_proj = matmul_wt_x(set.read_f32(p + "attn_kv_a_mqa.weight"), kv_lora, H, cur, T);
  const auto kv_cmpr = rms_norm_rows(kv_proj.data(), set.read_f32(p + "attn_kv_a_norm.weight").data(), kv_lora, T,
                                     cfg.norm_rms_eps);
  record_seam(trace, "kv_cmpr-" + std::to_string(il), kv_cmpr);

  const auto wk_b = set.read_f32(p + "attn_k_b.weight");  // [nh, kv_lora, mla_k]
  std::vector<float> q_abs(static_cast<std::size_t>(T) * nh * kv_lora);
  for (int t = 0; t < T; ++t) {
    for (int h = 0; h < nh; ++h) {
      const float* qth = q.data() + (static_cast<std::size_t>(t) * nh + h) * mla_k;
      float* dst = q_abs.data() + (static_cast<std::size_t>(t) * nh + h) * kv_lora;
      for (int r = 0; r < kv_lora; ++r) {
        const float* wr = wk_b.data() + (static_cast<std::size_t>(h) * kv_lora + r) * mla_k;
        double acc = 0.0;
        for (int k = 0; k < mla_k; ++k) acc += static_cast<double>(wr[k]) * static_cast<double>(qth[k]);
        dst[r] = static_cast<float>(acc);
      }
    }
  }
  record_seam(trace, "q_absorbed-" + std::to_string(il), q_abs);

  // Lightning Indexer
  const auto iq = matmul_wt_x(set.read_f32(p + "indexer.attn_q_b.weight"), idx_h * idx_d, q_lora, qr, T);
  const auto ik_proj = matmul_wt_x(set.read_f32(p + "indexer.attn_k.weight"), idx_d, H, cur, T);
  const auto ik = layer_norm_rows(ik_proj.data(), set.read_f32(p + "indexer.k_norm.weight").data(),
                                  set.read_f32(p + "indexer.k_norm.bias").data(), idx_d, T, cfg.norm_eps);
  const auto ig = matmul_wt_x(set.read_f32(p + "indexer_compressor_gate.weight"), idx_d, H, cur, T);
  record_seam(trace, "indexer_q-" + std::to_string(il), iq);
  record_seam(trace, "indexer_k-" + std::to_string(il), ik);
  record_seam(trace, "indexer_gate-" + std::to_string(il), ig);

  const int n_pool_total = T / kpool;
  const auto ape = set.read_f32(p + "indexer_compressor_ape.weight");  // [kpool, idx_d]
  std::vector<float> pooled(static_cast<std::size_t>(std::max(n_pool_total, 1)) * idx_d, 0.0f);
  for (int pool = 0; pool < n_pool_total; ++pool) {
    for (int d = 0; d < idx_d; ++d) {
      double max_v = -std::numeric_limits<double>::infinity();
      std::vector<double> logits(static_cast<std::size_t>(kpool));
      for (int m = 0; m < kpool; ++m) {
        const int tok = pool * kpool + m;
        const double z = static_cast<double>(ig[static_cast<std::size_t>(tok) * idx_d + d]) +
                         static_cast<double>(ape[static_cast<std::size_t>(m) * idx_d + d]);
        logits[static_cast<std::size_t>(m)] = z;
        max_v = std::max(max_v, z);
      }
      double sum_e = 0.0;
      for (int m = 0; m < kpool; ++m) {
        logits[static_cast<std::size_t>(m)] = std::exp(logits[static_cast<std::size_t>(m)] - max_v);
        sum_e += logits[static_cast<std::size_t>(m)];
      }
      double avg = 0.0;
      for (int m = 0; m < kpool; ++m) {
        const int tok = pool * kpool + m;
        avg += static_cast<double>(ik[static_cast<std::size_t>(tok) * idx_d + d]) *
               (logits[static_cast<std::size_t>(m)] / sum_e);
      }
      pooled[static_cast<std::size_t>(pool) * idx_d + d] = static_cast<float>(avg);
    }
  }
  record_seam(trace, "indexer_pool_k-" + std::to_string(il), pooled);

  auto weights = matmul_wt_x(set.read_f32(p + "indexer.proj.weight"), idx_h, H, cur, T);
  const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_d * idx_h));
  for (float& w : weights) w *= w_scale;
  record_seam(trace, "indexer_weights-" + std::to_string(il), weights);

  std::vector<float> scores(static_cast<std::size_t>(T) * std::max(n_pool_total, 1), 0.0f);
  if (n_pool_total > 0) {
    for (int t = 0; t < T; ++t) {
      for (int pool = 0; pool < n_pool_total; ++pool) {
        double total = 0.0;
        const float* pk = pooled.data() + static_cast<std::size_t>(pool) * idx_d;
        for (int h = 0; h < idx_h; ++h) {
          const float* qh = iq.data() + (static_cast<std::size_t>(t) * idx_h + h) * idx_d;
          double dot = 0.0;
          for (int d = 0; d < idx_d; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(pk[d]);
          total += std::max(dot, 0.0) * static_cast<double>(weights[static_cast<std::size_t>(t) * idx_h + h]);
        }
        scores[static_cast<std::size_t>(t) * n_pool_total + pool] = static_cast<float>(total);
      }
    }
    record_seam(trace, "indexer_score-" + std::to_string(il), scores);
  }

  const auto wv_b = set.read_f32(p + "attn_v_b.weight");  // [nh, mla_v, kv_lora]
  const int n_top_pool = std::min(n_pool_total, cfg.idx_top_k / kpool);
  const bool select_tail = cfg.idx_kpool_select_tail && !abl.skip_dsa_tail;
  const double kq_scale = static_cast<double>(1.0f / std::sqrt(static_cast<float>(mla_k)));

  std::vector<float> kqv_out(static_cast<std::size_t>(T) * nh * mla_v, 0.0f);
  for (int t = 0; t < T; ++t) {
    const int n_vis = (t + 1) / kpool;
    std::vector<int> cells;
    if (n_vis > 0 && n_top_pool > 0) {
      const auto sel_pools = top_k_desc(scores.data() + static_cast<std::size_t>(t) * n_pool_total, n_vis, n_top_pool);
      cells.reserve(sel_pools.size() * kpool + kpool);
      for (int sp : sel_pools) {
        for (int m = 0; m < kpool; ++m) cells.push_back(sp * kpool + m);
      }
    }
    if (select_tail) {
      for (int c = n_vis * kpool; c <= t; ++c) cells.push_back(c);
    }
    if (cells.empty()) continue;

    for (int h = 0; h < nh; ++h) {
      const float* qh = q_abs.data() + (static_cast<std::size_t>(t) * nh + h) * kv_lora;
      std::vector<double> attn_logits(cells.size());
      double max_l = -std::numeric_limits<double>::infinity();
      for (std::size_t j = 0; j < cells.size(); ++j) {
        const float* kv = kv_cmpr.data() + static_cast<std::size_t>(cells[j]) * kv_lora;
        double dot = 0.0;
        for (int r = 0; r < kv_lora; ++r) dot += static_cast<double>(qh[r]) * static_cast<double>(kv[r]);
        const double sc = dot * kq_scale;
        attn_logits[j] = sc;
        max_l = std::max(max_l, sc);
      }
      double sum_e = 0.0;
      for (double& l : attn_logits) {
        l = std::exp(l - max_l);
        sum_e += l;
      }
      std::vector<double> ctx(static_cast<std::size_t>(kv_lora), 0.0);
      for (std::size_t j = 0; j < cells.size(); ++j) {
        const double prob = attn_logits[j] / sum_e;
        const float* kv = kv_cmpr.data() + static_cast<std::size_t>(cells[j]) * kv_lora;
        for (int r = 0; r < kv_lora; ++r) ctx[static_cast<std::size_t>(r)] += prob * static_cast<double>(kv[r]);
      }
      float* out_th = kqv_out.data() + (static_cast<std::size_t>(t) * nh + h) * mla_v;
      for (int v = 0; v < mla_v; ++v) {
        const float* wr = wv_b.data() + (static_cast<std::size_t>(h) * mla_v + v) * kv_lora;
        double acc = 0.0;
        for (int r = 0; r < kv_lora; ++r) acc += static_cast<double>(wr[r]) * ctx[static_cast<std::size_t>(r)];
        out_th[v] = static_cast<float>(acc);
      }
    }
  }
  record_seam(trace, "kqv_out-" + std::to_string(il), kqv_out);
  const auto out = matmul_wt_x(set.read_f32(p + "attn_output.weight"), H, nh * mla_v, kqv_out, T);
  record_seam(trace, "attn_out-" + std::to_string(il), out);
  return out;
}

std::vector<float> run_dense_ffn(const Glm5Config& cfg, const Glm5GgufSet& set, const std::vector<float>& cur, int T,
                                 int il, Glm5ForwardTrace* trace, const Glm5RefAblations& abl) {
  const int H = cfg.n_embd;
  const int n_ff = cfg.n_ff;
  const std::string p = "blk." + std::to_string(il) + ".";
  const auto gate = matmul_wt_x(set.read_f32(p + "ffn_gate.weight"), n_ff, H, cur, T);
  const auto up = matmul_wt_x(set.read_f32(p + "ffn_up.weight"), n_ff, H, cur, T);
  std::vector<float> act(static_cast<std::size_t>(T) * n_ff);
  for (int t = 0; t < T; ++t) {
    const auto sw = swiglu_clamp_vec(gate.data() + static_cast<std::size_t>(t) * n_ff,
                                     up.data() + static_cast<std::size_t>(t) * n_ff, n_ff, cfg.swiglu_limit_shexp, abl);
    std::copy(sw.begin(), sw.end(), act.data() + static_cast<std::size_t>(t) * n_ff);
  }
  const auto out = matmul_wt_x(set.read_f32(p + "ffn_down.weight"), H, n_ff, act, T);
  record_seam(trace, "ffn_out-" + std::to_string(il), out);
  return out;
}

std::vector<float> run_moe_ffn(const Glm5Config& cfg, const Glm5GgufSet& set, const std::vector<float>& cur, int T,
                               int il, Glm5ForwardTrace* trace, const Glm5RefAblations& abl,
                               const Glm5RouteOverrideSpec* route_overrides) {
  const int H = cfg.n_embd;
  const int ne = cfg.n_expert;
  const int k_used = cfg.n_expert_used;
  const int ff_exp = cfg.n_ff_exp_of(il);
  const std::string p = "blk." + std::to_string(il) + ".";

  const auto logits = matmul_wt_x(set.read_f32(p + "ffn_gate_inp.weight"), ne, H, cur, T);
  const auto bias = set.read_f32(p + "exp_probs_b.bias");
  std::vector<float> probs(logits.size());
  std::vector<float> sel_scores(logits.size());
  for (int t = 0; t < T; ++t) {
    for (int e = 0; e < ne; ++e) {
      const std::size_t idx = static_cast<std::size_t>(t) * ne + e;
      probs[idx] = sigmoid_f32(static_cast<double>(logits[idx]));
      sel_scores[idx] = probs[idx] + bias[static_cast<std::size_t>(e)];
    }
  }
  record_seam(trace, "ffn_moe_logits-" + std::to_string(il), logits);
  record_seam(trace, "ffn_moe_probs-" + std::to_string(il), probs);
  record_seam(trace, "ffn_moe_probs_biased-" + std::to_string(il), sel_scores);

  const auto gate_exps = set.read_f32(p + "ffn_gate_exps.weight");
  const auto up_exps = set.read_f32(p + "ffn_up_exps.weight");
  const auto down_exps = set.read_f32(p + "ffn_down_exps.weight");

  std::vector<std::int32_t> topk_all(static_cast<std::size_t>(T) * k_used);
  std::vector<float> weights_all(static_cast<std::size_t>(T) * k_used);
  std::vector<float> moe(static_cast<std::size_t>(T) * H, 0.0f);

  const std::size_t gu_stride = static_cast<std::size_t>(ff_exp) * H;
  const std::size_t dn_stride = static_cast<std::size_t>(H) * ff_exp;

  for (int t = 0; t < T; ++t) {
    std::vector<int> sel = top_k_desc(sel_scores.data() + static_cast<std::size_t>(t) * ne, ne, k_used);
    std::vector<float> w(static_cast<std::size_t>(k_used));
    const Glm5RouteOverrideEntry* ov =
        (route_overrides != nullptr) ? route_overrides->find(il, t) : nullptr;
    if (ov != nullptr) {
      if (static_cast<int>(ov->topk_ids.size()) != k_used) {
        throw std::invalid_argument("glm5_forward_cpu: route override topk_ids size mismatch at L" +
                                    std::to_string(il) + "/pos" + std::to_string(t));
      }
      std::vector<std::int32_t> native_sorted(sel.begin(), sel.end());
      std::vector<std::int32_t> oracle_sorted = ov->topk_ids;
      std::sort(native_sorted.begin(), native_sorted.end());
      std::sort(oracle_sorted.begin(), oracle_sorted.end());
      if (std::adjacent_find(oracle_sorted.begin(), oracle_sorted.end()) != oracle_sorted.end()) {
        throw std::invalid_argument("glm5_forward_cpu: duplicate expert id in route override at L" +
                                    std::to_string(il) + "/pos" + std::to_string(t));
      }
      if (!ov->expected_native_only_ids.empty() || !ov->expected_oracle_only_ids.empty()) {
        std::vector<std::int32_t> got_nat_only;
        std::vector<std::int32_t> got_ora_only;
        std::set_difference(native_sorted.begin(), native_sorted.end(), oracle_sorted.begin(), oracle_sorted.end(),
                            std::back_inserter(got_nat_only));
        std::set_difference(oracle_sorted.begin(), oracle_sorted.end(), native_sorted.begin(), native_sorted.end(),
                            std::back_inserter(got_ora_only));
        std::vector<std::int32_t> exp_nat_only = ov->expected_native_only_ids;
        std::vector<std::int32_t> exp_ora_only = ov->expected_oracle_only_ids;
        std::sort(exp_nat_only.begin(), exp_nat_only.end());
        std::sort(exp_ora_only.begin(), exp_ora_only.end());
        if (got_nat_only != exp_nat_only || got_ora_only != exp_ora_only) {
          throw std::runtime_error("glm5_forward_cpu: route override native-only/oracle-only expert set mismatch at L" +
                                   std::to_string(il) + "/pos" + std::to_string(t));
        }
      }
      for (int i = 0; i < k_used; ++i) {
        const std::int32_t eid = ov->topk_ids[static_cast<std::size_t>(i)];
        if (eid < 0 || eid >= ne) {
          throw std::out_of_range("glm5_forward_cpu: route override expert id out of range");
        }
        sel[static_cast<std::size_t>(i)] = static_cast<int>(eid);
      }
    }
    if (ov != nullptr && ov->use_oracle_weights) {
      if (static_cast<int>(ov->oracle_weights.size()) != k_used ||
          static_cast<int>(ov->oracle_weight_expert_ids.size()) != k_used) {
        throw std::invalid_argument("glm5_forward_cpu: route override oracle_weights/expert_ids size mismatch at L" +
                                    std::to_string(il) + "/pos" + std::to_string(t));
      }
      std::unordered_map<std::int32_t, float> wt_by_id;
      wt_by_id.reserve(static_cast<std::size_t>(k_used));
      for (int i = 0; i < k_used; ++i) {
        const std::int32_t wid = ov->oracle_weight_expert_ids[static_cast<std::size_t>(i)];
        const float wi = ov->oracle_weights[static_cast<std::size_t>(i)];
        if (!std::isfinite(wi) || !wt_by_id.emplace(wid, wi).second) {
          throw std::invalid_argument("glm5_forward_cpu: invalid or duplicate oracle weight expert id at L" +
                                      std::to_string(il) + "/pos" + std::to_string(t));
        }
      }
      for (int i = 0; i < k_used; ++i) {
        const std::int32_t eid = static_cast<std::int32_t>(sel[static_cast<std::size_t>(i)]);
        const auto it = wt_by_id.find(eid);
        if (it == wt_by_id.end()) {
          throw std::invalid_argument("glm5_forward_cpu: imposed expert id missing from oracle_weight_expert_ids at L" +
                                      std::to_string(il) + "/pos" + std::to_string(t));
        }
        topk_all[static_cast<std::size_t>(t) * k_used + i] = eid;
        w[static_cast<std::size_t>(i)] = it->second;
        weights_all[static_cast<std::size_t>(t) * k_used + i] = it->second;
      }
    } else {
      double w_sum = 0.0;
      for (int i = 0; i < k_used; ++i) {
        const int e = sel[static_cast<std::size_t>(i)];
        topk_all[static_cast<std::size_t>(t) * k_used + i] = e;
        const float raw_w = abl.biased_router_weights ? sel_scores[static_cast<std::size_t>(t) * ne + e]
                                                      : probs[static_cast<std::size_t>(t) * ne + e];
        w[static_cast<std::size_t>(i)] = raw_w;
        w_sum += static_cast<double>(raw_w);
      }
      if (cfg.expert_weights_norm) {
        const float denom = static_cast<float>(std::max(w_sum, 6.103515625e-5));
        for (float& wi : w) wi /= denom;
      }
      for (int i = 0; i < k_used; ++i) {
        w[static_cast<std::size_t>(i)] *= cfg.expert_weights_scale;
        weights_all[static_cast<std::size_t>(t) * k_used + i] = w[static_cast<std::size_t>(i)];
      }
    }

    const float* xt = cur.data() + static_cast<std::size_t>(t) * H;
    std::vector<double> acc(static_cast<std::size_t>(H), 0.0);
    std::vector<float> eg(static_cast<std::size_t>(ff_exp));
    std::vector<float> eu(static_cast<std::size_t>(ff_exp));
    for (int i = 0; i < k_used; ++i) {
      const int e = sel[static_cast<std::size_t>(i)];
      const float* wg = gate_exps.data() + static_cast<std::size_t>(e) * gu_stride;
      const float* wu = up_exps.data() + static_cast<std::size_t>(e) * gu_stride;
      const float* wd = down_exps.data() + static_cast<std::size_t>(e) * dn_stride;
      for (int f = 0; f < ff_exp; ++f) {
        const float* wgf = wg + static_cast<std::size_t>(f) * H;
        const float* wuf = wu + static_cast<std::size_t>(f) * H;
        double ag = 0.0;
        double au = 0.0;
        for (int j = 0; j < H; ++j) {
          ag += static_cast<double>(wgf[j]) * static_cast<double>(xt[j]);
          au += static_cast<double>(wuf[j]) * static_cast<double>(xt[j]);
        }
        eg[static_cast<std::size_t>(f)] = static_cast<float>(ag);
        eu[static_cast<std::size_t>(f)] = static_cast<float>(au);
      }
      const auto eh = swiglu_clamp_vec(eg.data(), eu.data(), ff_exp, cfg.swiglu_limit_exp, abl);
      const double wi = static_cast<double>(w[static_cast<std::size_t>(i)]);
      for (int o = 0; o < H; ++o) {
        const float* wdo = wd + static_cast<std::size_t>(o) * ff_exp;
        double ad = 0.0;
        for (int f = 0; f < ff_exp; ++f) ad += static_cast<double>(wdo[f]) * static_cast<double>(eh[static_cast<std::size_t>(f)]);
        acc[static_cast<std::size_t>(o)] += wi * ad;
      }
    }
    float* mt = moe.data() + static_cast<std::size_t>(t) * H;
    for (int o = 0; o < H; ++o) mt[o] = static_cast<float>(acc[static_cast<std::size_t>(o)]);
  }

  if (trace != nullptr) {
    trace->int_seams["ffn_moe_topk-" + std::to_string(il)] = std::move(topk_all);
  }
  record_seam(trace, "ffn_moe_weights-" + std::to_string(il), weights_all);
  record_seam(trace, "ffn_moe_out-" + std::to_string(il), moe);

  const int ff_sh = ff_exp * cfg.n_expert_shared;
  const auto sh_g = matmul_wt_x(set.read_f32(p + "ffn_gate_shexp.weight"), ff_sh, H, cur, T);
  const auto sh_u = matmul_wt_x(set.read_f32(p + "ffn_up_shexp.weight"), ff_sh, H, cur, T);
  std::vector<float> sh_act(static_cast<std::size_t>(T) * ff_sh);
  for (int t = 0; t < T; ++t) {
    const auto sw = swiglu_clamp_vec(sh_g.data() + static_cast<std::size_t>(t) * ff_sh,
                                     sh_u.data() + static_cast<std::size_t>(t) * ff_sh, ff_sh,
                                     cfg.swiglu_limit_shexp, abl);
    std::copy(sw.begin(), sw.end(), sh_act.data() + static_cast<std::size_t>(t) * ff_sh);
  }
  const auto shexp = matmul_wt_x(set.read_f32(p + "ffn_down_shexp.weight"), H, ff_sh, sh_act, T);
  record_seam(trace, "ffn_shexp-" + std::to_string(il), shexp);

  std::vector<float> out(moe.size());
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = moe[i] + shexp[i];
  record_seam(trace, "ffn_out-" + std::to_string(il), out);
  return out;
}

}  // namespace

Glm5SharedRouterResult glm5_eval_router_shared_inputs_cpu(
    const Glm5Config& cfg, const Glm5GgufSet& set, std::span<const float> shared_ffn_norm, int probes) {
  cfg.validate();
  const int n_moe = cfg.n_layers - cfg.n_layer_dense_lead;
  if (probes <= 0 || n_moe <= 0) {
    throw std::invalid_argument("glm5_eval_router_shared_inputs_cpu: probes and n_moe must be positive");
  }
  const int H = cfg.n_embd;
  const int ne = cfg.n_expert;
  const int k_used = cfg.n_expert_used;
  const std::size_t expected = static_cast<std::size_t>(probes) * static_cast<std::size_t>(n_moe) * static_cast<std::size_t>(H);
  if (shared_ffn_norm.size() != expected) {
    throw std::invalid_argument("glm5_eval_router_shared_inputs_cpu: shared_ffn_norm size mismatch");
  }

  Glm5SharedRouterResult out;
  out.probes = probes;
  out.n_moe = n_moe;
  out.n_expert = ne;
  out.k_used = k_used;
  out.dense_lead_layers = cfg.n_layer_dense_lead;
  const std::size_t total_score_elems =
      static_cast<std::size_t>(probes) * static_cast<std::size_t>(n_moe) * static_cast<std::size_t>(ne);
  const std::size_t total_topk_elems =
      static_cast<std::size_t>(probes) * static_cast<std::size_t>(n_moe) * static_cast<std::size_t>(k_used);
  out.logits.assign(total_score_elems, 0.0f);
  out.probs.assign(total_score_elems, 0.0f);
  out.biased_scores.assign(total_score_elems, 0.0f);
  out.topk_ids.assign(total_topk_elems, -1);
  out.topk_weights.assign(total_topk_elems, 0.0f);

  std::vector<float> layer_x(static_cast<std::size_t>(probes) * static_cast<std::size_t>(H));
  for (int m = 0; m < n_moe; ++m) {
    const int il = cfg.n_layer_dense_lead + m;
    const std::string p = "blk." + std::to_string(il) + ".";
    for (int pos = 0; pos < probes; ++pos) {
      const std::size_t src_off = (static_cast<std::size_t>(pos) * n_moe + static_cast<std::size_t>(m)) * H;
      std::copy_n(shared_ffn_norm.data() + src_off, H, layer_x.data() + static_cast<std::size_t>(pos) * H);
    }
    const auto logits = matmul_wt_x(set.read_f32(p + "ffn_gate_inp.weight"), ne, H, layer_x, probes);
    const auto bias = set.read_f32(p + "exp_probs_b.bias");
    for (int pos = 0; pos < probes; ++pos) {
      const std::size_t score_off = (static_cast<std::size_t>(pos) * n_moe + static_cast<std::size_t>(m)) * ne;
      for (int e = 0; e < ne; ++e) {
        const float lg = logits[static_cast<std::size_t>(pos) * ne + e];
        const float pr = sigmoid_f32(static_cast<double>(lg));
        out.logits[score_off + e] = lg;
        out.probs[score_off + e] = pr;
        out.biased_scores[score_off + e] = pr + bias[static_cast<std::size_t>(e)];
      }
      const auto sel = top_k_desc(out.biased_scores.data() + score_off, ne, k_used);
      const std::size_t tk_off = (static_cast<std::size_t>(pos) * n_moe + static_cast<std::size_t>(m)) * k_used;
      double w_sum = 0.0;
      for (int i = 0; i < k_used; ++i) {
        const int e = sel[static_cast<std::size_t>(i)];
        out.topk_ids[tk_off + i] = static_cast<std::int32_t>(e);
        const float raw_w = out.probs[score_off + e];
        out.topk_weights[tk_off + i] = raw_w;
        w_sum += static_cast<double>(raw_w);
      }
      if (cfg.expert_weights_norm) {
        const float denom = static_cast<float>(std::max(w_sum, 6.103515625e-5));
        for (int i = 0; i < k_used; ++i) out.topk_weights[tk_off + i] /= denom;
      }
      for (int i = 0; i < k_used; ++i) {
        out.topk_weights[tk_off + i] *= cfg.expert_weights_scale;
      }
    }
  }
  return out;
}

std::vector<float> glm5_forward_cpu(const Glm5Config& cfg, const Glm5GgufSet& set,
                                    std::span<const std::int32_t> tokens, Glm5ForwardTrace* trace,
                                    const Glm5RefAblations& abl,
                                    const Glm5RouteOverrideSpec* route_overrides) {
  cfg.validate();
  if (tokens.empty()) throw std::invalid_argument("glm5_forward_cpu: tokens cannot be empty");
  const int T = static_cast<int>(tokens.size());
  const int H = cfg.n_embd;
  const int hc = cfg.hc_mult;
  const int V = cfg.vocab_size;

  const auto emb = set.read_f32("token_embd.weight");
  std::vector<float> R(static_cast<std::size_t>(T) * hc * H);
  for (int t = 0; t < T; ++t) {
    const int tok = tokens[static_cast<std::size_t>(t)];
    if (tok < 0 || tok >= V) throw std::out_of_range("glm5_forward_cpu: token id out of vocab");
    const float* row = emb.data() + static_cast<std::size_t>(tok) * H;
    for (int s = 0; s < hc; ++s) {
      std::copy(row, row + H, R.data() + (static_cast<std::size_t>(t) * hc + s) * H);
    }
  }
  record_seam(trace, "hc_init", R);

  for (int il = 0; il < cfg.n_layers; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    std::vector<float> residual = R;
    const auto pre_attn = run_hc_pre(cfg, set, R, T, il, "attn", trace, abl);
    const auto attn_norm_w = set.read_f32(p + "attn_norm.weight");
    const auto cur_attn = rms_norm_rows(pre_attn.mixed.data(), attn_norm_w.data(), H, T, cfg.norm_rms_eps);
    record_seam(trace, "attn_norm-" + std::to_string(il), cur_attn);

    const auto attn_out = cfg.is_kda_layer(il) ? run_kda_layer(cfg, set, cur_attn, T, il, trace, abl)
                                               : run_dsa_layer(cfg, set, cur_attn, T, il, trace, abl);
    R = run_hc_post(attn_out, residual, pre_attn, T, H, hc);
    record_seam(trace, "hc_attn_post-" + std::to_string(il), R);

    residual = R;
    const auto pre_ffn = run_hc_pre(cfg, set, R, T, il, "ffn", trace, abl);
    const auto ffn_norm_w = set.read_f32(p + "ffn_norm.weight");
    const auto cur_ffn = rms_norm_rows(pre_ffn.mixed.data(), ffn_norm_w.data(), H, T, cfg.norm_rms_eps);
    record_seam(trace, "ffn_norm-" + std::to_string(il), cur_ffn);

    const auto ffn_out = cfg.is_dense_ffn_layer(il)
                             ? run_dense_ffn(cfg, set, cur_ffn, T, il, trace, abl)
                             : run_moe_ffn(cfg, set, cur_ffn, T, il, trace, abl, route_overrides);
    R = run_hc_post(ffn_out, residual, pre_ffn, T, H, hc);
    record_seam(trace, "l_out-" + std::to_string(il), R);
  }

  std::vector<float> head(static_cast<std::size_t>(T) * H, 0.0f);
  for (int t = 0; t < T; ++t) {
    float* ht = head.data() + static_cast<std::size_t>(t) * H;
    for (int s = 0; s < hc; ++s) {
      const float* rs = R.data() + (static_cast<std::size_t>(t) * hc + s) * H;
      for (int e = 0; e < H; ++e) ht[e] += rs[e];
    }
    for (int e = 0; e < H; ++e) ht[e] /= static_cast<float>(hc);
  }
  record_seam(trace, "hc_head", head);

  const auto out_norm_w = set.read_f32("output_norm.weight");
  const auto res_norm = rms_norm_rows(head.data(), out_norm_w.data(), H, T, cfg.norm_rms_eps);
  record_seam(trace, "result_norm", res_norm);

  const auto out_w = set.read_f32("output.weight");
  const auto logits = matmul_wt_x(out_w, V, H, res_norm, T);
  record_seam(trace, "result_output", logits);
  return logits;
}

}  // namespace ingine::glm5
