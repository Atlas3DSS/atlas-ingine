#include "backends/muse_glimmer/muse_glimmer_cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ingine::backends::muse_glimmer {

namespace {

inline float silu(float x) noexcept { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float gelu_erf(float x) noexcept { return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f)); }

void rms_norm_vec(const float* x, const float* w, int n, float eps, float* y) noexcept {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
  const float inv = static_cast<float>(1.0 / std::sqrt(ss / double(n) + double(eps)));
  if (w) {
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
  } else {
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
  }
}

void layer_norm_vec(const float* x, const float* w, const float* b, int n, float eps, float* y) noexcept {
  double mu = 0.0;
  for (int i = 0; i < n; ++i) mu += double(x[i]);
  mu /= double(n);
  double var = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = double(x[i]) - mu;
    var += d * d;
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(var / double(n) + double(eps)));
  for (int i = 0; i < n; ++i) {
    const float norm = (x[i] - static_cast<float>(mu)) * inv;
    y[i] = (w ? norm * w[i] : norm) + (b ? b[i] : 0.0f);
  }
}

// 1D RoPE supporting both half-split (HF rotate_half / NeoX: pairs (i, i + head_dim/2))
// and interleaved (GGUF llama.cpp normal RoPE: pairs (2*i, 2*i+1)).
void apply_rope_1d(float* vec, int n_heads, int head_dim, int pos, float rope_theta, bool interleaved) noexcept {
  if (rope_theta <= 0.0f) return;
  const int half = head_dim / 2;
  for (int h = 0; h < n_heads; ++h) {
    float* v = vec + static_cast<std::size_t>(h) * head_dim;
    for (int i = 0; i < half; ++i) {
      const double freq = std::pow(double(rope_theta), -double(2 * i) / double(head_dim));
      const double ang = double(pos) * freq;
      const float c = static_cast<float>(std::cos(ang));
      const float s = static_cast<float>(std::sin(ang));
      const int idx0 = interleaved ? (2 * i) : i;
      const int idx1 = interleaved ? (2 * i + 1) : (i + half);
      const float x0 = v[idx0];
      const float x1 = v[idx1];
      v[idx0] = x0 * c - x1 * s;
      v[idx1] = x1 * c + x0 * s;
    }
  }
}

// 2D Vision RoPE: first quarter of pairs uses pos_w (X), second quarter of pairs uses pos_h (Y).
// Supports both GGUF interleaved (pairs (2*i, 2*i+1)) and HF half-split (pairs (i, i+half)).
void apply_rope_2d(float* vec, int n_heads, int head_dim, int pos_w, int pos_h, float rope_theta,
                   bool interleaved) noexcept {
  const int half = head_dim / 2;
  const int qtr = half / 2;
  for (int h = 0; h < n_heads; ++h) {
    float* v = vec + static_cast<std::size_t>(h) * head_dim;
    for (int i = 0; i < qtr; ++i) {
      const double freq = std::pow(double(rope_theta), -double(2 * i) / double(half));
      const double aw = double(pos_w) * freq;
      const float cw = static_cast<float>(std::cos(aw)), sw = static_cast<float>(std::sin(aw));
      const int w_idx0 = interleaved ? (2 * i) : i;
      const int w_idx1 = interleaved ? (2 * i + 1) : (i + half);
      const float w0 = v[w_idx0], w1 = v[w_idx1];
      v[w_idx0] = w0 * cw - w1 * sw;
      v[w_idx1] = w1 * cw + w0 * sw;

      const double ah = double(pos_h) * freq;
      const float ch = static_cast<float>(std::cos(ah)), sh = static_cast<float>(std::sin(ah));
      const int h_pair = qtr + i;
      const int h_idx0 = interleaved ? (2 * h_pair) : h_pair;
      const int h_idx1 = interleaved ? (2 * h_pair + 1) : (h_pair + half);
      const float h0 = v[h_idx0], h1 = v[h_idx1];
      v[h_idx0] = h0 * ch - h1 * sh;
      v[h_idx1] = h1 * ch + h0 * sh;
    }
  }
}

void matvec_quant(const QuantMatrixView& w, const float* x, float* y, const LoraMatrixDelta* lora = nullptr) {
  const int rows = w.rows;
  const int cols = w.cols;
  constexpr int kChunk = 64;
  std::vector<float> row_buf(static_cast<std::size_t>(kChunk) * static_cast<std::size_t>(cols));
  for (int r0 = 0; r0 < rows; r0 += kChunk) {
    const int rc = std::min(kChunk, rows - r0);
    dequant_matrix_rows_f32(w, r0, rc, row_buf.data());
    for (int r = 0; r < rc; ++r) {
      const float* wr = row_buf.data() + static_cast<std::size_t>(r) * cols;
      double acc = 0.0;
      for (int c = 0; c < cols; ++c) acc += double(wr[c]) * double(x[c]);
      y[r0 + r] = static_cast<float>(acc);
    }
  }
  if (lora && lora->rank > 0) {
    if (lora->in_dim != cols || lora->out_dim != rows) {
      throw std::invalid_argument("muse_glimmer: LoRA matrix shape mismatch");
    }
    std::vector<double> tmp(static_cast<std::size_t>(lora->rank), 0.0);
    for (int r = 0; r < lora->rank; ++r) {
      const float* ar = lora->a.data() + static_cast<std::size_t>(r) * cols;
      double acc = 0.0;
      for (int c = 0; c < cols; ++c) acc += double(ar[c]) * double(x[c]);
      tmp[static_cast<std::size_t>(r)] = acc;
    }
    for (int o = 0; o < rows; ++o) {
      const float* br = lora->b.data() + static_cast<std::size_t>(o) * lora->rank;
      double acc = 0.0;
      for (int r = 0; r < lora->rank; ++r) acc += double(br[r]) * tmp[static_cast<std::size_t>(r)];
      y[o] += static_cast<float>(acc * double(lora->scale));
    }
  }
}

void maybe_quant_act(const float* in, int n, bool enable_int8, std::vector<float>& scratch, const float*& ptr) {
  if (!enable_int8) {
    ptr = in;
    return;
  }
  scratch.resize(static_cast<std::size_t>(n));
  quant_dequant_int8_per_token(in, n, scratch.data());
  ptr = scratch.data();
}

}  // namespace

// ---- Quantization reference primitives -------------------------------------------------------------------------

void quantize_fractional_q4_32(const float* src, int n, FractionalQ4Block32* dst) {
  if (n % 32 != 0) throw std::invalid_argument("quantize_fractional_q4_32: n must be multiple of 32");
  const int nb = n / 32;
  for (int b = 0; b < nb; ++b) {
    const float* x = src + b * 32;
    float low = x[0], high = x[0];
    for (int i = 1; i < 32; ++i) {
      low = std::min(low, x[i]);
      high = std::max(high, x[i]);
    }
    const float diff = high - low;
    const float span = (diff > 0.0f) ? diff : std::fabs(high);
    const float scale_raw = std::max(span / 15.0f, 0x1p-24f);
    const std::uint16_t scale_h = f32_to_f16_bits(scale_raw);
    const float scale = std::max(f16_bits_to_f32(scale_h), 0x1p-24f);
    const std::uint16_t offset_h = f32_to_f16_bits(low / scale);
    const float offset = f16_bits_to_f32(offset_h);

    dst[b].scale_f16 = scale_h;
    dst[b].offset_f16 = offset_h;
    for (int j = 0; j < 16; ++j) {
      const int q0 = std::clamp(static_cast<int>(std::nearbyint(x[2 * j] / scale - offset)), 0, 15);
      const int q1 = std::clamp(static_cast<int>(std::nearbyint(x[2 * j + 1] / scale - offset)), 0, 15);
      dst[b].qs[j] = static_cast<std::uint8_t>(q0 | (q1 << 4));
    }
  }
}

void dequantize_fractional_q4_32(const FractionalQ4Block32* src, int n, float* dst) {
  if (n % 32 != 0) throw std::invalid_argument("dequantize_fractional_q4_32: n must be multiple of 32");
  const int nb = n / 32;
  for (int b = 0; b < nb; ++b) {
    const float scale = f16_bits_to_f32(src[b].scale_f16);
    const float offset = f16_bits_to_f32(src[b].offset_f16);
    float* y = dst + b * 32;
    for (int j = 0; j < 16; ++j) {
      const std::uint8_t byte = src[b].qs[j];
      y[2 * j] = (float(byte & 0x0Fu) + offset) * scale;
      y[2 * j + 1] = (float(byte >> 4) + offset) * scale;
    }
  }
}

void quantize_q4_1_32(const float* src, int n, Q41Block32* dst) {
  if (n % 32 != 0) throw std::invalid_argument("quantize_q4_1_32: n must be multiple of 32");
  const int nb = n / 32;
  for (int b = 0; b < nb; ++b) {
    const float* x = src + b * 32;
    float mn = x[0], mx = x[0];
    for (int i = 1; i < 32; ++i) {
      mn = std::min(mn, x[i]);
      mx = std::max(mx, x[i]);
    }
    const float d_raw = (mx - mn) / 15.0f;
    const std::uint16_t d_h = f32_to_f16_bits(d_raw);
    const std::uint16_t m_h = f32_to_f16_bits(mn);
    const float d = f16_bits_to_f32(d_h);
    const float m = f16_bits_to_f32(m_h);
    const float id = d > 0.0f ? (1.0f / d) : 0.0f;
    dst[b].d_f16 = d_h;
    dst[b].m_f16 = m_h;
    for (int j = 0; j < 16; ++j) {
      const int q0 = std::clamp(static_cast<int>(std::nearbyint((x[j] - m) * id)), 0, 15);
      const int q1 = std::clamp(static_cast<int>(std::nearbyint((x[j + 16] - m) * id)), 0, 15);
      dst[b].qs[j] = static_cast<std::uint8_t>(q0 | (q1 << 4));
    }
  }
}

void dequantize_q4_1_32(const Q41Block32* src, int n, float* dst) {
  if (n % 32 != 0) throw std::invalid_argument("dequantize_q4_1_32: n must be multiple of 32");
  const int nb = n / 32;
  for (int b = 0; b < nb; ++b) {
    const float d = f16_bits_to_f32(src[b].d_f16);
    const float m = f16_bits_to_f32(src[b].m_f16);
    float* y = dst + b * 32;
    for (int j = 0; j < 16; ++j) {
      const std::uint8_t byte = src[b].qs[j];
      y[j] = float(byte & 0x0Fu) * d + m;
      y[j + 16] = float(byte >> 4) * d + m;
    }
  }
}

void quant_dequant_int8_per_token(const float* src, int n, float* dst) {
  float amax = 0.0f;
  for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(src[i]));
  const float scale = f16_bits_to_f32(f32_to_f16_bits(std::max(amax / 127.0f, 0x1p-24f)));
  const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
  for (int i = 0; i < n; ++i) {
    const int q = std::clamp(static_cast<int>(std::nearbyint(src[i] * inv)), -127, 127);
    dst[i] = float(q) * scale;
  }
}

// ---- LayerKvStateCpu & MuseGlimmerCpuState --------------------------------------------------------------------

void LayerKvStateCpu::init(bool global, int slots, int dim, int kind) {
  is_global = global;
  max_slots = std::max(1, slots);
  kv_dim = dim;
  storage_kind = kind;
  slot_pos.assign(static_cast<std::size_t>(max_slots), -1);
  k_bf16.clear(); v_bf16.clear();
  k_fq4.clear(); v_fq4.clear();
  k_q41.clear(); v_q41.clear();
  if (kind == 0) {
    k_bf16.assign(static_cast<std::size_t>(max_slots) * dim, 0);
    v_bf16.assign(static_cast<std::size_t>(max_slots) * dim, 0);
  } else if (kind == 1) {
    const std::size_t nb = static_cast<std::size_t>(dim / 32);
    k_fq4.resize(static_cast<std::size_t>(max_slots) * nb);
    v_fq4.resize(static_cast<std::size_t>(max_slots) * nb);
  } else {
    const std::size_t nb = static_cast<std::size_t>(dim / 32);
    k_q41.resize(static_cast<std::size_t>(max_slots) * nb);
    v_q41.resize(static_cast<std::size_t>(max_slots) * nb);
  }
}

void LayerKvStateCpu::reset() {
  std::fill(slot_pos.begin(), slot_pos.end(), -1);
}

void LayerKvStateCpu::store_token(int pos, const float* k_vec, const float* v_vec) {
  const int slot = is_global ? pos : (pos % max_slots);
  if (slot < 0 || slot >= max_slots) throw std::out_of_range("muse_glimmer KV slot out of range");
  slot_pos[static_cast<std::size_t>(slot)] = pos;
  if (storage_kind == 0) {
    std::uint16_t* kd = k_bf16.data() + static_cast<std::size_t>(slot) * kv_dim;
    std::uint16_t* vd = v_bf16.data() + static_cast<std::size_t>(slot) * kv_dim;
    for (int i = 0; i < kv_dim; ++i) {
      kd[i] = f32_to_bf16_bits(k_vec[i]);
      vd[i] = f32_to_bf16_bits(v_vec[i]);
    }
  } else if (storage_kind == 1) {
    const std::size_t nb = static_cast<std::size_t>(kv_dim / 32);
    quantize_fractional_q4_32(k_vec, kv_dim, k_fq4.data() + static_cast<std::size_t>(slot) * nb);
    quantize_fractional_q4_32(v_vec, kv_dim, v_fq4.data() + static_cast<std::size_t>(slot) * nb);
  } else {
    const std::size_t nb = static_cast<std::size_t>(kv_dim / 32);
    quantize_q4_1_32(k_vec, kv_dim, k_q41.data() + static_cast<std::size_t>(slot) * nb);
    quantize_q4_1_32(v_vec, kv_dim, v_q41.data() + static_cast<std::size_t>(slot) * nb);
  }
}

void LayerKvStateCpu::load_slot(int slot, float* k_out, float* v_out) const {
  if (storage_kind == 0) {
    const std::uint16_t* ks = k_bf16.data() + static_cast<std::size_t>(slot) * kv_dim;
    const std::uint16_t* vs = v_bf16.data() + static_cast<std::size_t>(slot) * kv_dim;
    for (int i = 0; i < kv_dim; ++i) {
      k_out[i] = bf16_bits_to_f32(ks[i]);
      v_out[i] = bf16_bits_to_f32(vs[i]);
    }
  } else if (storage_kind == 1) {
    const std::size_t nb = static_cast<std::size_t>(kv_dim / 32);
    dequantize_fractional_q4_32(k_fq4.data() + static_cast<std::size_t>(slot) * nb, kv_dim, k_out);
    dequantize_fractional_q4_32(v_fq4.data() + static_cast<std::size_t>(slot) * nb, kv_dim, v_out);
  } else {
    const std::size_t nb = static_cast<std::size_t>(kv_dim / 32);
    dequantize_q4_1_32(k_q41.data() + static_cast<std::size_t>(slot) * nb, kv_dim, k_out);
    dequantize_q4_1_32(v_q41.data() + static_cast<std::size_t>(slot) * nb, kv_dim, v_out);
  }
}

std::size_t LayerKvStateCpu::bytes() const noexcept {
  return (k_bf16.size() + v_bf16.size()) * sizeof(std::uint16_t) +
         (k_fq4.size() + v_fq4.size()) * sizeof(FractionalQ4Block32) +
         (k_q41.size() + v_q41.size()) * sizeof(Q41Block32);
}

void MuseGlimmerCpuState::init(const MuseGlimmerConfig& cfg, int ctx_len, HybridKvPolicy policy,
                               std::span<const int> dflash_tap_layers) {
  config = cfg;
  kv_policy = policy;
  max_ctx = ctx_len;
  seq_len = 0;
  capture_layer_ids.assign(dflash_tap_layers.begin(), dflash_tap_layers.end());
  captured_layer_outputs.resize(capture_layer_ids.size());

  const int local_kind = (policy == HybridKvPolicy::LocalQ4GlobalBf16 || policy == HybridKvPolicy::GlobalQ4LocalQ4) ? 2 : 0;
  const int global_kind = (policy == HybridKvPolicy::GlobalQ4LocalBf16 || policy == HybridKvPolicy::GlobalQ4LocalQ4) ? 1 : 0;

  layers.resize(static_cast<std::size_t>(cfg.num_hidden_layers));
  for (int il = 0; il < cfg.num_hidden_layers; ++il) {
    const bool g = cfg.is_global_layer(il);
    const int slots = g ? ctx_len : std::min(ctx_len, cfg.sliding_window);
    layers[static_cast<std::size_t>(il)].init(g, slots, cfg.kv_dim(), g ? global_kind : local_kind);
  }
}

void MuseGlimmerCpuState::reset() {
  seq_len = 0;
  for (auto& L : layers) L.reset();
  for (auto& c : captured_layer_outputs) c.clear();
}

void MuseGlimmerCpuState::truncate(int new_seq_len) {
  if (new_seq_len < 0 || new_seq_len > seq_len) throw std::out_of_range("muse_glimmer: invalid truncate length");
  for (auto& L : layers) {
    for (int& p : L.slot_pos) {
      if (p >= new_seq_len) p = -1;
    }
  }
  seq_len = new_seq_len;
}

std::size_t MuseGlimmerCpuState::state_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& L : layers) total += L.bytes();
  return total;
}

// ---- Muse-Glimmer Text Forward Pass (CPU Exact Reference) ------------------------------------------------------

std::vector<float> muse_glimmer_forward_cpu(const MuseGlimmerWeights& w, MuseGlimmerCpuState& state,
                                            std::span<const std::int32_t> tokens,
                                            const MuseGlimmerAdapterHooks* hooks,
                                            std::span<const float> input_embeds_override,
                                            bool all_logits) {
  const auto& c = w.config;
  const int n_tok = static_cast<int>(tokens.size());
  if (n_tok <= 0) throw std::invalid_argument("muse_glimmer_forward_cpu: empty token span");
  if (state.seq_len + n_tok > state.max_ctx) {
    throw std::invalid_argument("muse_glimmer_forward_cpu: sequence exceeds max_ctx");
  }

  const int H = c.hidden_size;
  const int I = c.intermediate_size;
  const int n_qh = c.num_attention_heads;
  const int n_kvh = c.num_key_value_heads;
  const int hd = c.head_dim;
  const int gqa_ratio = n_qh / n_kvh;
  const float kq_scale = 1.0f / std::sqrt(float(hd));

  for (auto& cap : state.captured_layer_outputs) {
    cap.assign(static_cast<std::size_t>(n_tok) * H, 0.0f);
  }

  // Embed tokens + weightless RMSNorm(eps=1e-5) per muse-glimmer.cpp
  std::vector<float> x(static_cast<std::size_t>(n_tok) * H, 0.0f);
  std::vector<float> raw_emb(static_cast<std::size_t>(H));
  for (int t = 0; t < n_tok; ++t) {
    if (!input_embeds_override.empty()) {
      std::memcpy(raw_emb.data(), input_embeds_override.data() + static_cast<std::size_t>(t) * H,
                  static_cast<std::size_t>(H) * sizeof(float));
    } else {
      const int tok = tokens[static_cast<std::size_t>(t)];
      if (tok < 0 || tok >= c.vocab_size) throw std::out_of_range("muse_glimmer: token id out of vocab range");
      dequant_matrix_rows_f32(w.token_embd, tok, 1, raw_emb.data());
    }
    rms_norm_vec(raw_emb.data(), nullptr, H, c.rms_norm_eps, x.data() + static_cast<std::size_t>(t) * H);
  }

  std::vector<float> norm_buf(static_cast<std::size_t>(H));
  std::vector<float> act_q_buf;
  std::vector<float> q_vec(static_cast<std::size_t>(c.q_dim()));
  std::vector<float> k_vec(static_cast<std::size_t>(c.kv_dim()));
  std::vector<float> v_vec(static_cast<std::size_t>(c.kv_dim()));
  std::vector<float> gate_vec(static_cast<std::size_t>(c.q_dim()));
  std::vector<float> attn_out(static_cast<std::size_t>(c.q_dim()));
  std::vector<float> proj_out(static_cast<std::size_t>(H));
  std::vector<float> post_buf(static_cast<std::size_t>(H));
  std::vector<float> ffn_gate(static_cast<std::size_t>(I));
  std::vector<float> ffn_up(static_cast<std::size_t>(I));
  std::vector<float> ffn_mid(static_cast<std::size_t>(I));
  std::vector<float> k_slot(static_cast<std::size_t>(c.kv_dim()));
  std::vector<float> v_slot(static_cast<std::size_t>(c.kv_dim()));

  for (int il = 0; il < c.num_hidden_layers; ++il) {
    const auto& Lw = w.layers[static_cast<std::size_t>(il)];
    auto& Lkv = state.layers[static_cast<std::size_t>(il)];
    const bool is_global = c.is_global_layer(il);
    const float layer_rope = c.rope_base_for_layer(il);
    const MuseGlimmerLayerLora* llora =
        (hooks && static_cast<std::size_t>(il) < hooks->layer_loras.size()) ? &hooks->layer_loras[static_cast<std::size_t>(il)] : nullptr;

    for (int t = 0; t < n_tok; ++t) {
      const int pos = state.seq_len + t;
      float* xt = x.data() + static_cast<std::size_t>(t) * H;

      // 1. Pre-attention RMSNorm (eps = 1e-5)
      rms_norm_vec(xt, Lw.attn_norm.data(), H, c.rms_norm_eps, norm_buf.data());
      const float* attn_in = nullptr;
      maybe_quant_act(norm_buf.data(), H, state.use_dynamic_int8_act, act_q_buf, attn_in);

      // 2. Q, K, V, Gate projections
      matvec_quant(Lw.wq, attn_in, q_vec.data(), (llora && llora->q_proj) ? &*llora->q_proj : nullptr);
      matvec_quant(Lw.wk, attn_in, k_vec.data(), (llora && llora->k_proj) ? &*llora->k_proj : nullptr);
      matvec_quant(Lw.wv, attn_in, v_vec.data(), (llora && llora->v_proj) ? &*llora->v_proj : nullptr);
      matvec_quant(Lw.wgate, attn_in, gate_vec.data(), (llora && llora->gate_proj) ? &*llora->gate_proj : nullptr);

      // 3. Per-head QK RMSNorm (Q multiplied by attn_q_norm = 3.87; K multiplied by attn_k_norm = 1.0)
      for (int h = 0; h < n_qh; ++h) {
        rms_norm_vec(q_vec.data() + h * hd, Lw.attn_q_norm.data(), hd, c.rms_norm_eps, q_vec.data() + h * hd);
      }
      for (int h = 0; h < n_kvh; ++h) {
        rms_norm_vec(k_vec.data() + h * hd, Lw.attn_k_norm.data(), hd, c.rms_norm_eps, k_vec.data() + h * hd);
      }

      // 4. Local-RoPE (SWA layers) vs Global-NoPE (full layers have layer_rope == 0)
      if (!is_global && layer_rope > 0.0f) {
        apply_rope_1d(q_vec.data(), n_qh, hd, pos, layer_rope, c.rope_interleaved);
        apply_rope_1d(k_vec.data(), n_kvh, hd, pos, layer_rope, c.rope_interleaved);
      }

      // 5. Store into Hybrid KV cache (immediately quantized per policy so SDPA sees exact cache precision!)
      Lkv.store_token(pos, k_vec.data(), v_vec.data());

      // 6. Causal SDPA (bounded by sliding_window on local layers, full [0..pos] on global layers)
      const int min_pos = is_global ? 0 : std::max(0, pos - c.sliding_window + 1);
      std::vector<int> valid_slots;
      valid_slots.reserve(static_cast<std::size_t>(pos - min_pos + 1));
      for (int p = min_pos; p <= pos; ++p) {
        const int s = is_global ? p : (p % Lkv.max_slots);
        if (Lkv.slot_pos[static_cast<std::size_t>(s)] == p) valid_slots.push_back(s);
      }
      const int n_kv = static_cast<int>(valid_slots.size());
      std::vector<float> scores(static_cast<std::size_t>(n_kv), 0.0f);
      std::vector<float> k_mat(static_cast<std::size_t>(n_kv) * c.kv_dim());
      std::vector<float> v_mat(static_cast<std::size_t>(n_kv) * c.kv_dim());
      for (int idx = 0; idx < n_kv; ++idx) {
        Lkv.load_slot(valid_slots[static_cast<std::size_t>(idx)],
                      k_mat.data() + static_cast<std::size_t>(idx) * c.kv_dim(),
                      v_mat.data() + static_cast<std::size_t>(idx) * c.kv_dim());
      }

      std::fill(attn_out.begin(), attn_out.end(), 0.0f);
      for (int qh = 0; qh < n_qh; ++qh) {
        const int kvh = qh / gqa_ratio;
        const float* qh_ptr = q_vec.data() + qh * hd;
        float max_s = -std::numeric_limits<float>::infinity();
        for (int idx = 0; idx < n_kv; ++idx) {
          const float* kh_ptr = k_mat.data() + static_cast<std::size_t>(idx) * c.kv_dim() + kvh * hd;
          double dot = 0.0;
          for (int d = 0; d < hd; ++d) dot += double(qh_ptr[d]) * double(kh_ptr[d]);
          const float sc = static_cast<float>(dot) * kq_scale;
          scores[static_cast<std::size_t>(idx)] = sc;
          max_s = std::max(max_s, sc);
        }
        double denom = 0.0;
        for (int idx = 0; idx < n_kv; ++idx) {
          scores[static_cast<std::size_t>(idx)] = std::exp(scores[static_cast<std::size_t>(idx)] - max_s);
          denom += double(scores[static_cast<std::size_t>(idx)]);
        }
        const float inv_d = static_cast<float>(1.0 / std::max(denom, 1e-30));
        float* oh = attn_out.data() + qh * hd;
        for (int idx = 0; idx < n_kv; ++idx) {
          const float p = scores[static_cast<std::size_t>(idx)] * inv_d;
          const float* vh_ptr = v_mat.data() + static_cast<std::size_t>(idx) * c.kv_dim() + kvh * hd;
          for (int d = 0; d < hd; ++d) oh[d] += p * vh_ptr[d];
        }
      }

      // 7. Attention output gate: sigmoid(gate) * attn_out -> o_proj
      for (int i = 0; i < c.q_dim(); ++i) attn_out[static_cast<std::size_t>(i)] *= sigmoid(gate_vec[static_cast<std::size_t>(i)]);
      const float* o_in = nullptr;
      maybe_quant_act(attn_out.data(), c.q_dim(), state.use_dynamic_int8_act, act_q_buf, o_in);
      matvec_quant(Lw.wo, o_in, proj_out.data(), (llora && llora->o_proj) ? &*llora->o_proj : nullptr);

      // 8. Post-attention RMSNorm (CRITICAL: post_norm_eps = 1e-8!) + residual
      rms_norm_vec(proj_out.data(), Lw.attn_post_norm.data(), H, c.post_norm_eps, post_buf.data());
      for (int i = 0; i < H; ++i) xt[i] += post_buf[static_cast<std::size_t>(i)];

      // 9. Pre-FFN RMSNorm (eps = 1e-5) + SwiGLU FFN
      rms_norm_vec(xt, Lw.ffn_norm.data(), H, c.rms_norm_eps, norm_buf.data());
      const float* ffn_in = nullptr;
      maybe_quant_act(norm_buf.data(), H, state.use_dynamic_int8_act, act_q_buf, ffn_in);
      matvec_quant(Lw.ffn_gate, ffn_in, ffn_gate.data(), (llora && llora->ffn_gate) ? &*llora->ffn_gate : nullptr);
      matvec_quant(Lw.ffn_up, ffn_in, ffn_up.data(), (llora && llora->ffn_up) ? &*llora->ffn_up : nullptr);
      for (int i = 0; i < I; ++i) ffn_mid[static_cast<std::size_t>(i)] = silu(ffn_gate[static_cast<std::size_t>(i)]) * ffn_up[static_cast<std::size_t>(i)];
      const float* down_in = nullptr;
      maybe_quant_act(ffn_mid.data(), I, state.use_dynamic_int8_act, act_q_buf, down_in);
      matvec_quant(Lw.ffn_down, down_in, proj_out.data(), (llora && llora->ffn_down) ? &*llora->ffn_down : nullptr);

      // 10. Post-FFN RMSNorm (post_norm_eps = 1e-8!) + residual
      rms_norm_vec(proj_out.data(), Lw.ffn_post_norm.data(), H, c.post_norm_eps, post_buf.data());
      for (int i = 0; i < H; ++i) xt[i] += post_buf[static_cast<std::size_t>(i)];
    }

    // Capture DFlash-2 target features (0-based layer output indices)
    for (std::size_t ci = 0; ci < state.capture_layer_ids.size(); ++ci) {
      if (state.capture_layer_ids[ci] == il) {
        std::memcpy(state.captured_layer_outputs[ci].data(), x.data(), x.size() * sizeof(float));
      }
    }
    // Emit Plato's Key / adapter residual taps if registered
    if (hooks && hooks->on_residual_tap) {
      if (std::find(hooks->plato_tap_layers.begin(), hooks->plato_tap_layers.end(), il) != hooks->plato_tap_layers.end()) {
        hooks->on_residual_tap(MuseGlimmerResidualTap{il, n_tok, H, x});
      }
    }
  }

  state.seq_len += n_tok;

  // Final RMSNorm (eps = 1e-5) + lm_head * output_multiplier + tanh softcap(20.0)
  const int out_toks = all_logits ? n_tok : 1;
  const int t0 = all_logits ? 0 : (n_tok - 1);
  std::vector<float> logits(static_cast<std::size_t>(out_toks) * c.vocab_size, 0.0f);
  for (int ot = 0; ot < out_toks; ++ot) {
    const float* xt = x.data() + static_cast<std::size_t>(t0 + ot) * H;
    rms_norm_vec(xt, w.output_norm.data(), H, c.rms_norm_eps, norm_buf.data());
    const float* head_in = nullptr;
    maybe_quant_act(norm_buf.data(), H, state.use_dynamic_int8_act, act_q_buf, head_in);
    float* lt = logits.data() + static_cast<std::size_t>(ot) * c.vocab_size;
    matvec_quant(w.lm_head, head_in, lt);
    for (int v = 0; v < c.vocab_size; ++v) {
      float val = lt[v] * c.output_multiplier;
      if (c.final_logit_softcapping > 0.0f) {
        val = c.final_logit_softcapping * std::tanh(val / c.final_logit_softcapping);
      }
      lt[v] = val;
    }
  }
  return logits;
}

// ---- DFlash-2 Auto-Bypass Controller & Drafter CPU Reference ---------------------------------------------------

void DFlash2BypassController::record_round(int drafted, int accepted) {
  if (drafted <= 0) return;
  accepted = std::clamp(accepted, 0, drafted);
  total_drafted_ += static_cast<std::uint64_t>(drafted);
  total_accepted_ += static_cast<std::uint64_t>(accepted);
  history_.emplace_back(drafted, accepted);
  while (history_.size() > window_rounds_) history_.pop_front();

  if (history_.size() >= min_rounds_) {
    const auto acc = acceptance_pct();
    if (acc && *acc < threshold_pct_) {
      bypassed_ = true;
      bypass_reason_ = "sliding_acceptance_below_" + std::to_string(int(std::lround(threshold_pct_))) + "pct";
    } else if (bypassed_ && acc && *acc >= threshold_pct_ + 5.0) {
      bypassed_ = false;
      bypass_reason_.clear();
    }
  }
}

std::optional<double> DFlash2BypassController::acceptance_pct() const noexcept {
  if (history_.empty()) return std::nullopt;
  double d_sum = 0.0, a_sum = 0.0;
  for (const auto& [d, a] : history_) {
    d_sum += double(d);
    a_sum += double(a);
  }
  if (d_sum <= 0.0) return std::nullopt;
  return std::round((100.0 * a_sum / d_sum) * 100.0) / 100.0;
}

void DFlash2CpuState::init(const MuseGlimmerDFlash2Config& cfg, int ctx_len) {
  config = cfg;
  max_ctx = std::max(1, std::min(ctx_len, cfg.sliding_window));
  injected_len = 0;
  const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
  k_cache.assign(static_cast<std::size_t>(cfg.num_hidden_layers),
                 std::vector<float>(static_cast<std::size_t>(max_ctx) * kv_dim, 0.0f));
  v_cache.assign(static_cast<std::size_t>(cfg.num_hidden_layers),
                 std::vector<float>(static_cast<std::size_t>(max_ctx) * kv_dim, 0.0f));
  slot_pos.assign(static_cast<std::size_t>(max_ctx), -1);
}

void DFlash2CpuState::reset() {
  injected_len = 0;
  std::fill(slot_pos.begin(), slot_pos.end(), -1);
}

void DFlash2CpuState::truncate(int new_injected_len) {
  for (int& p : slot_pos) {
    if (p >= new_injected_len) p = -1;
  }
  injected_len = new_injected_len;
}

namespace {

// Exact DFlash-2 dynamic depthwise block convolution (dflash2.cpp build_dflash2_conv).
// hidden: [block_size, hidden_size], dynamic: [block_size, 2 * kernel * n_groups], base: [2, kernel, hidden_size]
void apply_dflash2_conv(const float* hidden, const float* dynamic, const float* base, int block_size, int hidden_size,
                        int kernel_size, int group_size, int side, float* out) {
  const int n_groups = hidden_size / group_size;
  const int proj_stride = 2 * kernel_size * n_groups;
  const int base_side_off = side * kernel_size * hidden_size;
  const int n_taps = std::min(kernel_size, block_size);
  std::fill(out, out + static_cast<std::size_t>(block_size) * hidden_size, 0.0f);

  for (int pos = 0; pos < block_size; ++pos) {
    const float* dyn_row = dynamic + static_cast<std::size_t>(pos) * proj_stride + side * kernel_size * n_groups;
    float* out_row = out + static_cast<std::size_t>(pos) * hidden_size;
    for (int tap = 0; tap < n_taps; ++tap) {
      if (pos < tap) continue;  // zero left-padding
      const float* src_row = hidden + static_cast<std::size_t>(pos - tap) * hidden_size;
      const float* dyn_tap = dyn_row + tap * n_groups;
      const float* base_tap = base + base_side_off + tap * hidden_size;
      for (int g = 0; g < n_groups; ++g) {
        const float coeff = dyn_tap[g];
        const int c0 = g * group_size;
        for (int j = 0; j < group_size; ++j) {
          out_row[c0 + j] += (coeff + base_tap[c0 + j]) * src_row[c0 + j];
        }
      }
    }
  }
}

}  // namespace

void dflash2_inject_features_cpu(const MuseGlimmerDFlash2Weights& dw, DFlash2CpuState& ds,
                                 std::span<const float> concat_features, int n_tokens, int pos0) {
  const auto& c = dw.config;
  const int H = c.hidden_size;
  const int kv_dim = c.num_key_value_heads * c.head_dim;
  const int fc_in = c.fc_in_dim();
  if (static_cast<int>(concat_features.size()) < n_tokens * fc_in) {
    throw std::invalid_argument("dflash2_inject_features_cpu: concat_features buffer too small");
  }

  std::vector<float> fc_out(static_cast<std::size_t>(H));
  std::vector<float> inp_g(static_cast<std::size_t>(H));
  std::vector<float> k_vec(static_cast<std::size_t>(kv_dim));
  std::vector<float> v_vec(static_cast<std::size_t>(kv_dim));

  for (int t = 0; t < n_tokens; ++t) {
    const int pos = pos0 + t;
    const int slot = pos % ds.max_ctx;
    ds.slot_pos[static_cast<std::size_t>(slot)] = pos;
    matvec_quant(dw.fc, concat_features.data() + static_cast<std::size_t>(t) * fc_in, fc_out.data());
    rms_norm_vec(fc_out.data(), dw.hidden_norm.data(), H, c.rms_norm_eps, inp_g.data());

    for (int il = 0; il < c.num_hidden_layers; ++il) {
      const auto& L = dw.layers[static_cast<std::size_t>(il)];
      matvec_quant(L.wk, inp_g.data(), k_vec.data());
      matvec_quant(L.wv, inp_g.data(), v_vec.data());
      for (int h = 0; h < c.num_key_value_heads; ++h) {
        rms_norm_vec(k_vec.data() + h * c.head_dim, L.attn_k_norm.data(), c.head_dim, c.rms_norm_eps,
                     k_vec.data() + h * c.head_dim);
      }
      apply_rope_1d(k_vec.data(), c.num_key_value_heads, c.head_dim, pos, c.rope_theta, false);
      std::memcpy(ds.k_cache[static_cast<std::size_t>(il)].data() + static_cast<std::size_t>(slot) * kv_dim,
                  k_vec.data(), static_cast<std::size_t>(kv_dim) * sizeof(float));
      std::memcpy(ds.v_cache[static_cast<std::size_t>(il)].data() + static_cast<std::size_t>(slot) * kv_dim,
                  v_vec.data(), static_cast<std::size_t>(kv_dim) * sizeof(float));
    }
  }
  ds.injected_len = std::max(ds.injected_len, pos0 + n_tokens);
}

std::vector<std::int32_t> dflash2_draft_block_cpu(const MuseGlimmerDFlash2Weights& dw,
                                                  const MuseGlimmerWeights& target_w,
                                                  const DFlash2CpuState& ds, std::int32_t anchor_token,
                                                  int anchor_pos, int block_size_override) {
  const auto& c = dw.config;
  const int B = (block_size_override > 0) ? std::min(block_size_override, c.block_size) : c.block_size;
  if (B < 2) return {};
  const int H = c.hidden_size;
  const int I = c.intermediate_size;
  const int n_qh = c.num_attention_heads;
  const int n_kvh = c.num_key_value_heads;
  const int hd = c.head_dim;
  const int q_dim = n_qh * hd;
  const int kv_dim = n_kvh * hd;
  const int gqa_ratio = n_qh / n_kvh;
  const float kq_scale = 1.0f / std::sqrt(float(hd));

  // Build noise block tokens: [anchor_token, mask_token_id, ..., mask_token_id]
  std::vector<float> x(static_cast<std::size_t>(B) * H, 0.0f);
  for (int b = 0; b < B; ++b) {
    const std::int32_t tid = (b == 0) ? anchor_token : c.mask_token_id;
    dequant_matrix_rows_f32(target_w.token_embd, tid, 1, x.data() + static_cast<std::size_t>(b) * H);
  }

  // Collect valid injected KV cache slots within sliding window of anchor_pos
  std::vector<int> ctx_slots;
  const int min_ctx_pos = std::max(0, anchor_pos - c.sliding_window + 1);
  for (int s = 0; s < ds.max_ctx; ++s) {
    const int p = ds.slot_pos[static_cast<std::size_t>(s)];
    if (p >= min_ctx_pos && p < anchor_pos) ctx_slots.push_back(s);
  }

  std::vector<float> normed(static_cast<std::size_t>(B) * H);
  std::vector<float> conv_dyn(static_cast<std::size_t>(B) * c.conv_proj_dim());
  std::vector<float> conv_buf(static_cast<std::size_t>(B) * H);
  std::vector<float> q_blk(static_cast<std::size_t>(B) * q_dim);
  std::vector<float> k_blk(static_cast<std::size_t>(B) * kv_dim);
  std::vector<float> v_blk(static_cast<std::size_t>(B) * kv_dim);
  std::vector<float> attn_res(static_cast<std::size_t>(B) * H);
  std::vector<float> ffn_gate(static_cast<std::size_t>(I));
  std::vector<float> ffn_up(static_cast<std::size_t>(I));
  std::vector<float> ffn_mid(static_cast<std::size_t>(I));

  for (int il = 0; il < c.num_hidden_layers; ++il) {
    const auto& L = dw.layers[static_cast<std::size_t>(il)];

    for (int b = 0; b < B; ++b) {
      rms_norm_vec(x.data() + b * H, L.attn_norm.data(), H, c.rms_norm_eps, normed.data() + b * H);
      matvec_quant(L.attn_conv_proj, normed.data() + b * H, conv_dyn.data() + b * c.conv_proj_dim());
    }
    apply_dflash2_conv(normed.data(), conv_dyn.data(), L.attn_conv_base.data(), B, H, c.conv_kernel_size,
                       c.conv_group_size, /*side=*/0, conv_buf.data());

    for (int b = 0; b < B; ++b) {
      matvec_quant(L.wq, conv_buf.data() + b * H, q_blk.data() + b * q_dim);
      matvec_quant(L.wk, conv_buf.data() + b * H, k_blk.data() + b * kv_dim);
      matvec_quant(L.wv, conv_buf.data() + b * H, v_blk.data() + b * kv_dim);
      for (int h = 0; h < n_qh; ++h) {
        rms_norm_vec(q_blk.data() + b * q_dim + h * hd, L.attn_q_norm.data(), hd, c.rms_norm_eps,
                     q_blk.data() + b * q_dim + h * hd);
      }
      for (int h = 0; h < n_kvh; ++h) {
        rms_norm_vec(k_blk.data() + b * kv_dim + h * hd, L.attn_k_norm.data(), hd, c.rms_norm_eps,
                     k_blk.data() + b * kv_dim + h * hd);
      }
      apply_rope_1d(q_blk.data() + b * q_dim, n_qh, hd, anchor_pos + b, c.rope_theta, false);
      apply_rope_1d(k_blk.data() + b * kv_dim, n_kvh, hd, anchor_pos + b, c.rope_theta, false);
    }

    // Non-causal cache-aware attention over [ctx_slots..., block 0..B-1]
    const int n_ctx = static_cast<int>(ctx_slots.size());
    const int n_tot = n_ctx + B;
    std::vector<float> scores(static_cast<std::size_t>(n_tot));
    std::vector<float> head_out(static_cast<std::size_t>(q_dim));
    for (int b = 0; b < B; ++b) {
      std::fill(head_out.begin(), head_out.end(), 0.0f);
      for (int qh = 0; qh < n_qh; ++qh) {
        const int kvh = qh / gqa_ratio;
        const float* q_ptr = q_blk.data() + b * q_dim + qh * hd;
        float max_s = -std::numeric_limits<float>::infinity();
        for (int idx = 0; idx < n_tot; ++idx) {
          const float* k_ptr = (idx < n_ctx)
                                   ? (ds.k_cache[static_cast<std::size_t>(il)].data() +
                                      static_cast<std::size_t>(ctx_slots[static_cast<std::size_t>(idx)]) * kv_dim + kvh * hd)
                                   : (k_blk.data() + (idx - n_ctx) * kv_dim + kvh * hd);
          double dot = 0.0;
          for (int d = 0; d < hd; ++d) dot += double(q_ptr[d]) * double(k_ptr[d]);
          const float sc = static_cast<float>(dot) * kq_scale;
          scores[static_cast<std::size_t>(idx)] = sc;
          max_s = std::max(max_s, sc);
        }
        double denom = 0.0;
        for (int idx = 0; idx < n_tot; ++idx) {
          scores[static_cast<std::size_t>(idx)] = std::exp(scores[static_cast<std::size_t>(idx)] - max_s);
          denom += double(scores[static_cast<std::size_t>(idx)]);
        }
        const float inv_d = static_cast<float>(1.0 / std::max(denom, 1e-30));
        float* oh = head_out.data() + qh * hd;
        for (int idx = 0; idx < n_tot; ++idx) {
          const float p = scores[static_cast<std::size_t>(idx)] * inv_d;
          const float* v_ptr = (idx < n_ctx)
                                   ? (ds.v_cache[static_cast<std::size_t>(il)].data() +
                                      static_cast<std::size_t>(ctx_slots[static_cast<std::size_t>(idx)]) * kv_dim + kvh * hd)
                                   : (v_blk.data() + (idx - n_ctx) * kv_dim + kvh * hd);
          for (int d = 0; d < hd; ++d) oh[d] += p * v_ptr[d];
        }
      }
      matvec_quant(L.wo, head_out.data(), attn_res.data() + b * H);
    }
    apply_dflash2_conv(attn_res.data(), conv_dyn.data(), L.attn_conv_base.data(), B, H, c.conv_kernel_size,
                       c.conv_group_size, /*side=*/1, conv_buf.data());
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += conv_buf[i];

    // FFN + dynamic depthwise conv in/out
    for (int b = 0; b < B; ++b) {
      rms_norm_vec(x.data() + b * H, L.ffn_norm.data(), H, c.rms_norm_eps, normed.data() + b * H);
      matvec_quant(L.ffn_conv_proj, normed.data() + b * H, conv_dyn.data() + b * c.conv_proj_dim());
    }
    apply_dflash2_conv(normed.data(), conv_dyn.data(), L.ffn_conv_base.data(), B, H, c.conv_kernel_size,
                       c.conv_group_size, /*side=*/0, conv_buf.data());
    for (int b = 0; b < B; ++b) {
      matvec_quant(L.ffn_gate, conv_buf.data() + b * H, ffn_gate.data());
      matvec_quant(L.ffn_up, conv_buf.data() + b * H, ffn_up.data());
      for (int i = 0; i < I; ++i) ffn_mid[static_cast<std::size_t>(i)] = silu(ffn_gate[static_cast<std::size_t>(i)]) * ffn_up[static_cast<std::size_t>(i)];
      matvec_quant(L.ffn_down, ffn_mid.data(), attn_res.data() + b * H);
    }
    apply_dflash2_conv(attn_res.data(), conv_dyn.data(), L.ffn_conv_base.data(), B, H, c.conv_kernel_size,
                       c.conv_group_size, /*side=*/1, conv_buf.data());
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += conv_buf[i];
  }

  // Final norm + shared target lm_head + target logit scale/softcap + DFlash2 candidate_selector Viterbi lattice
  std::vector<float> final_h(static_cast<std::size_t>(B) * H);
  const int top_k = std::min(c.selector_top_k, c.vocab_size);
  const int rank = c.selector_rank;
  std::vector<std::vector<std::int32_t>> cand_ids(static_cast<std::size_t>(B), std::vector<std::int32_t>(static_cast<std::size_t>(top_k)));
  std::vector<std::vector<float>> cand_unary(static_cast<std::size_t>(B), std::vector<float>(static_cast<std::size_t>(top_k)));
  std::vector<std::vector<float>> gate_vecs(static_cast<std::size_t>(B), std::vector<float>(static_cast<std::size_t>(rank)));

  std::vector<float> logits(static_cast<std::size_t>(c.vocab_size));
  std::vector<std::int32_t> idx_buf(static_cast<std::size_t>(c.vocab_size));
  std::iota(idx_buf.begin(), idx_buf.end(), 0);

  for (int b = 1; b < B; ++b) {
    rms_norm_vec(x.data() + b * H, dw.output_norm.data(), H, c.rms_norm_eps, final_h.data() + b * H);
    matvec_quant(dw.selector_hidden, final_h.data() + b * H, gate_vecs[static_cast<std::size_t>(b)].data());
    matvec_quant(target_w.lm_head, final_h.data() + b * H, logits.data());
    for (int v = 0; v < c.vocab_size; ++v) {
      float val = logits[static_cast<std::size_t>(v)] * c.logit_scale;
      if (c.final_logit_softcapping > 0.0f) {
        val = c.final_logit_softcapping * std::tanh(val / c.final_logit_softcapping);
      }
      logits[static_cast<std::size_t>(v)] = val;
    }
    std::partial_sort(idx_buf.begin(), idx_buf.begin() + top_k, idx_buf.end(),
                      [&](std::int32_t a, std::int32_t b_id) { return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b_id)]; });
    for (int k = 0; k < top_k; ++k) {
      cand_ids[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] = idx_buf[static_cast<std::size_t>(k)];
      cand_unary[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] = logits[static_cast<std::size_t>(idx_buf[static_cast<std::size_t>(k)])];
    }
  }

  // Exact forward greedy chain walk over the top-k candidate lattice (positions 1 .. B-1, matching dflash2.cpp).
  std::vector<std::int32_t> draft(static_cast<std::size_t>(B - 1), 0);
  std::vector<float> prev_emb(static_cast<std::size_t>(rank));
  std::vector<float> next_emb(static_cast<std::size_t>(rank));

  std::int32_t pred_tok = anchor_token;
  for (int b = 1; b < B; ++b) {
    dequant_matrix_rows_f32(dw.selector_predecessor, pred_tok, 1, prev_emb.data());
    float best_v = -1e30f;
    int best_k = 0;
    for (int k = 0; k < top_k; ++k) {
      dequant_matrix_rows_f32(dw.selector_successor, cand_ids[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)], 1, next_emb.data());
      double pair = 0.0;
      for (int r = 0; r < rank; ++r) {
        pair += double(prev_emb[static_cast<std::size_t>(r)]) *
                double(gate_vecs[static_cast<std::size_t>(b)][static_cast<std::size_t>(r)]) *
                double(next_emb[static_cast<std::size_t>(r)]);
      }
      const float sc = cand_unary[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] + static_cast<float>(pair);
      if (sc > best_v) {
        best_v = sc;
        best_k = k;
      }
    }
    pred_tok = cand_ids[static_cast<std::size_t>(b)][static_cast<std::size_t>(best_k)];
    draft[static_cast<std::size_t>(b - 1)] = pred_tok;
  }
  return draft;
}

// ---- Vision mmproj (50L ViT-G/14 + 3-layer BF16 Projector) ----------------------------------------------------

VisionEncodeOutput muse_glimmer_vision_encode_cpu(const MuseGlimmerVisionWeights& vw,
                                                  std::span<const std::uint8_t> rgb, int width, int height) {
  const auto& vc = vw.config;
  const int P = vc.patch_size;
  const int ds = vc.spatial_merge_size;
  const int align_px = P * ds;
  if (width <= 0 || height <= 0 || static_cast<int>(rgb.size()) < width * height * 3) {
    throw std::invalid_argument("muse_glimmer_vision_encode_cpu: invalid RGB buffer");
  }
  const int pad_w = ((width + align_px - 1) / align_px) * align_px;
  const int pad_h = ((height + align_px - 1) / align_px) * align_px;
  const int nx = pad_w / P;
  const int ny = pad_h / P;
  const int n_tok = nx * ny;
  const int H = vc.hidden_size;
  const int I = vc.intermediate_size;
  const int n_heads = vc.num_attention_heads;
  const int hd = vc.head_dim;

  // 1. Patch embedding (sum t=0 and t=1 temporal kernels for static RGB frame)
  std::vector<float> x(static_cast<std::size_t>(n_tok) * H, 0.0f);
  const bool has_p1 = vw.patch_embd_1.size() == vw.patch_embd_0.size();
  const int patch_el = P * P * 3;
  for (int py = 0; py < ny; ++py) {
    for (int px = 0; px < nx; ++px) {
      float* dst = x.data() + static_cast<std::size_t>(py * nx + px) * H;
      for (int h = 0; h < H; ++h) {
        double acc = vw.patch_embd_bias.empty() ? 0.0 : double(vw.patch_embd_bias[static_cast<std::size_t>(h)]);
        const float* w0 = vw.patch_embd_0.data() + static_cast<std::size_t>(h) * patch_el;
        const float* w1 = has_p1 ? (vw.patch_embd_1.data() + static_cast<std::size_t>(h) * patch_el) : nullptr;
        for (int c = 0; c < 3; ++c) {
          for (int ky = 0; ky < P; ++ky) {
            const int iy = std::min(height - 1, py * P + ky);
            for (int kx = 0; kx < P; ++kx) {
              const int ix = std::min(width - 1, px * P + kx);
              const float pix = (float(rgb[(iy * width + ix) * 3 + c]) / 255.0f - vc.image_mean[static_cast<std::size_t>(c)]) /
                                vc.image_std[static_cast<std::size_t>(c)];
              const int widx = (c * P + ky) * P + kx;
              const float kw = w0[widx] + (w1 ? w1[widx] : 0.0f);
              acc += double(pix) * double(kw);
            }
          }
        }
        dst[h] = static_cast<float>(acc);
      }
    }
  }

  // 2. Bilinear-resized learned positional embedding (with height/width swapped per mtmd/muse-glimmer.cpp)
  const int g = vc.pos_emb_grid;
  for (int py = 0; py < ny; ++py) {
    for (int px = 0; px < nx; ++px) {
      const float gy = (ny > 1) ? (float(py) * float(g - 1) / float(ny - 1)) : 0.0f;
      const float gx = (nx > 1) ? (float(px) * float(g - 1) / float(nx - 1)) : 0.0f;
      const int y0 = std::min(g - 1, static_cast<int>(gy)), y1 = std::min(g - 1, y0 + 1);
      const int x0 = std::min(g - 1, static_cast<int>(gx)), x1 = std::min(g - 1, x0 + 1);
      const float wy = gy - float(y0), wx = gx - float(x0);
      float* dst = x.data() + static_cast<std::size_t>(py * nx + px) * H;
      for (int h = 0; h < H; ++h) {
        // Height/width swapped lookup matches trainer reference
        const float v00 = vw.pos_embd[static_cast<std::size_t>((x0 * g + y0) * H + h)];
        const float v01 = vw.pos_embd[static_cast<std::size_t>((x1 * g + y0) * H + h)];
        const float v10 = vw.pos_embd[static_cast<std::size_t>((x0 * g + y1) * H + h)];
        const float v11 = vw.pos_embd[static_cast<std::size_t>((x1 * g + y1) * H + h)];
        dst[h] += (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
      }
    }
  }

  // 3. Pre-LN
  for (int t = 0; t < n_tok; ++t) {
    layer_norm_vec(x.data() + t * H, vw.pre_ln_w.data(), vw.pre_ln_b.data(), H, vc.layer_norm_eps, x.data() + t * H);
  }

  // 4. 50-layer ViT with 2D RoPE + 3:1 window/global attention + exact ERF GELU
  const int win_x = std::max(1, (nx + vc.sparse_factor - 1) / vc.sparse_factor);
  const int win_y = std::max(1, (ny + vc.sparse_factor - 1) / vc.sparse_factor);
  std::vector<int> tok_win(static_cast<std::size_t>(n_tok));
  for (int py = 0; py < ny; ++py) {
    for (int px = 0; px < nx; ++px) {
      tok_win[static_cast<std::size_t>(py * nx + px)] = (py / win_y) * vc.sparse_factor + (px / win_x);
    }
  }

  const float scale = 1.0f / std::sqrt(float(hd));
  std::vector<float> ln_buf(static_cast<std::size_t>(H));
  std::vector<float> q_all(static_cast<std::size_t>(n_tok) * H);
  std::vector<float> k_all(static_cast<std::size_t>(n_tok) * H);
  std::vector<float> v_all(static_cast<std::size_t>(n_tok) * H);
  std::vector<float> attn_out(static_cast<std::size_t>(H));
  std::vector<float> proj_out(static_cast<std::size_t>(H));
  std::vector<float> ffn_mid(static_cast<std::size_t>(I));

  for (int il = 0; il < vc.num_hidden_layers; ++il) {
    const auto& L = vw.layers[static_cast<std::size_t>(il)];
    const bool is_global = vc.is_global_layer(il);

    for (int t = 0; t < n_tok; ++t) {
      layer_norm_vec(x.data() + t * H, L.ln1_w.data(), L.ln1_b.data(), H, vc.layer_norm_eps, ln_buf.data());
      matvec_quant(L.wq, ln_buf.data(), q_all.data() + t * H);
      matvec_quant(L.wk, ln_buf.data(), k_all.data() + t * H);
      matvec_quant(L.wv, ln_buf.data(), v_all.data() + t * H);
      for (int h = 0; h < H; ++h) {
        q_all[t * H + h] += L.bq[static_cast<std::size_t>(h)];
        k_all[t * H + h] += L.bk[static_cast<std::size_t>(h)];
        v_all[t * H + h] += L.bv[static_cast<std::size_t>(h)];
      }
      const int pw = (t % nx) + 1;  // 1-indexed 2D RoPE positions
      const int ph = (t / nx) + 1;
      apply_rope_2d(q_all.data() + t * H, n_heads, hd, pw, ph, vc.rope_theta, vc.rope_interleaved);
      apply_rope_2d(k_all.data() + t * H, n_heads, hd, pw, ph, vc.rope_theta, vc.rope_interleaved);
    }

    std::vector<float> scores(static_cast<std::size_t>(n_tok));
    for (int t = 0; t < n_tok; ++t) {
      std::fill(attn_out.begin(), attn_out.end(), 0.0f);
      for (int head = 0; head < n_heads; ++head) {
        const float* qp = q_all.data() + t * H + head * hd;
        float max_s = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < n_tok; ++j) {
          if (!is_global && tok_win[static_cast<std::size_t>(j)] != tok_win[static_cast<std::size_t>(t)]) {
            scores[static_cast<std::size_t>(j)] = -std::numeric_limits<float>::infinity();
            continue;
          }
          const float* kp = k_all.data() + j * H + head * hd;
          double dot = 0.0;
          for (int d = 0; d < hd; ++d) dot += double(qp[d]) * double(kp[d]);
          const float sc = static_cast<float>(dot) * scale;
          scores[static_cast<std::size_t>(j)] = sc;
          max_s = std::max(max_s, sc);
        }
        double denom = 0.0;
        for (int j = 0; j < n_tok; ++j) {
          scores[static_cast<std::size_t>(j)] =
              std::isfinite(scores[static_cast<std::size_t>(j)]) ? std::exp(scores[static_cast<std::size_t>(j)] - max_s) : 0.0f;
          denom += double(scores[static_cast<std::size_t>(j)]);
        }
        const float inv_d = static_cast<float>(1.0 / std::max(denom, 1e-30));
        float* oh = attn_out.data() + head * hd;
        for (int j = 0; j < n_tok; ++j) {
          const float p = scores[static_cast<std::size_t>(j)] * inv_d;
          if (p == 0.0f) continue;
          const float* vp = v_all.data() + j * H + head * hd;
          for (int d = 0; d < hd; ++d) oh[d] += p * vp[d];
        }
      }
      matvec_quant(L.wo, attn_out.data(), proj_out.data());
      for (int h = 0; h < H; ++h) x[t * H + h] += proj_out[static_cast<std::size_t>(h)] + L.bo[static_cast<std::size_t>(h)];

      layer_norm_vec(x.data() + t * H, L.ln2_w.data(), L.ln2_b.data(), H, vc.layer_norm_eps, ln_buf.data());
      matvec_quant(L.fc1, ln_buf.data(), ffn_mid.data());
      for (int i = 0; i < I; ++i) ffn_mid[static_cast<std::size_t>(i)] = gelu_erf(ffn_mid[static_cast<std::size_t>(i)] + L.bfc1[static_cast<std::size_t>(i)]);
      matvec_quant(L.fc2, ffn_mid.data(), proj_out.data());
      for (int h = 0; h < H; ++h) x[t * H + h] += proj_out[static_cast<std::size_t>(h)] + L.bfc2[static_cast<std::size_t>(h)];
    }
  }

  if (!vw.post_ln_w.empty()) {
    for (int t = 0; t < n_tok; ++t) {
      layer_norm_vec(x.data() + t * H, vw.post_ln_w.data(), vw.post_ln_b.data(), H, vc.layer_norm_eps, x.data() + t * H);
    }
  }

  // 5. Pixel-shuffle 2x2 downsample (channel-outer: out[c*(ds*ds) + s, o] = x[patch, c]) + mm.0 -> GELU -> mm.1 -> GELU -> mm.2
  const int ox = nx / ds;
  const int oy = ny / ds;
  const int n_out = ox * oy;
  const int merged_dim = H * ds * ds;
  VisionEncodeOutput out;
  out.num_visual_tokens = n_out;
  out.projection_dim = vc.projection_dim;
  out.embeddings.assign(static_cast<std::size_t>(n_out) * vc.projection_dim, 0.0f);

  std::vector<float> merged(static_cast<std::size_t>(merged_dim));
  std::vector<float> h0(static_cast<std::size_t>(vw.mm0.rows));
  std::vector<float> h1(static_cast<std::size_t>(vw.mm1.rows));

  for (int o = 0; o < n_out; ++o) {
    const int oy_i = o / ox;
    const int ox_i = o % ox;
    for (int sy = 0; sy < ds; ++sy) {
      for (int sx = 0; sx < ds; ++sx) {
        const int s = sy * ds + sx;
        const int patch_idx = (oy_i * ds + sy) * nx + (ox_i * ds + sx);
        const float* px = x.data() + static_cast<std::size_t>(patch_idx) * H;
        for (int c = 0; c < H; ++c) {
          merged[static_cast<std::size_t>(c * (ds * ds) + s)] = px[c];
        }
      }
    }
    matvec_quant(vw.mm0, merged.data(), h0.data());
    for (float& v : h0) v = gelu_erf(v);
    matvec_quant(vw.mm1, h0.data(), h1.data());
    for (float& v : h1) v = gelu_erf(v);
    matvec_quant(vw.mm2, h1.data(), out.embeddings.data() + static_cast<std::size_t>(o) * vc.projection_dim);
  }
  return out;
}

float muse_glimmer_av_lock_cosine(const VisionEncodeOutput& vis, std::span<const float> concept_vec) {
  if (vis.num_visual_tokens <= 0 || vis.projection_dim <= 0 ||
      static_cast<int>(concept_vec.size()) != vis.projection_dim) {
    return 0.0f;
  }
  std::vector<double> mean(static_cast<std::size_t>(vis.projection_dim), 0.0);
  for (int t = 0; t < vis.num_visual_tokens; ++t) {
    const float* row = vis.embeddings.data() + static_cast<std::size_t>(t) * vis.projection_dim;
    for (int d = 0; d < vis.projection_dim; ++d) mean[static_cast<std::size_t>(d)] += double(row[d]);
  }
  double dot = 0.0, na = 0.0, nb = 0.0;
  const double inv_n = 1.0 / double(vis.num_visual_tokens);
  for (int d = 0; d < vis.projection_dim; ++d) {
    const double a = mean[static_cast<std::size_t>(d)] * inv_n;
    const double b = double(concept_vec[static_cast<std::size_t>(d)]);
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  if (na <= 1e-24 || nb <= 1e-24) return 0.0f;
  return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

}  // namespace ingine::backends::muse_glimmer
