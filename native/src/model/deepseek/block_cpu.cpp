#include "model/deepseek/block_cpu.h"

#include "model/deepseek/engram.h"
#include "model/deepseek/scalar_ops.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <thread>
#include <unistd.h>

namespace ingine::model::deepseek {
namespace {

constexpr char kSliceMagic[12] = {'D', 'S', '4', '1', 'S', 'L', 'I', 'C', 'E', 'v', '1', '\0'};
constexpr uint32_t kSliceFormatVersion = 1U;

bool fail_msg(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

uint16_t encode_f32_to_fp16_rne(float val) {
  uint32_t fbits = 0;
  std::memcpy(&fbits, &val, sizeof(fbits));
  const uint32_t sign = (fbits >> 16U) & 0x8000U;
  const uint32_t abs_bits = fbits & 0x7FFFFFFFU;
  if (abs_bits > 0x7F800000U) {
    return static_cast<uint16_t>(sign | 0x7E00U);
  }
  if (abs_bits >= 0x47800000U) {
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  if (abs_bits < 0x38800000U) {
    return static_cast<uint16_t>(sign);
  }
  const uint32_t exp = (abs_bits >> 23U) - (127U - 15U);
  const uint32_t mant = (abs_bits >> 13U) & 0x03FFU;
  return static_cast<uint16_t>(sign | (exp << 10U) | mant);
}

int clamp_threads(int num_threads) {
  if (num_threads > 0) return std::min(num_threads, 32);
  const unsigned hw = std::thread::hardware_concurrency();
  return std::max(1, std::min(16, static_cast<int>(hw == 0 ? 4 : hw)));
}

template <typename Fn>
void parallel_for_rows(int64_t n_rows, int num_threads, Fn&& fn) {
  const int threads = (n_rows >= 64) ? std::min<int>(clamp_threads(num_threads), static_cast<int>(n_rows)) : 1;
  if (threads <= 1) {
    fn(int64_t{0}, n_rows);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(threads));
  const int64_t chunk = (n_rows + threads - 1) / threads;
  for (int t = 0; t < threads; ++t) {
    const int64_t lo = t * chunk;
    const int64_t hi = std::min(n_rows, lo + chunk);
    if (lo >= hi) break;
    workers.emplace_back([&, lo, hi]() { fn(lo, hi); });
  }
  for (auto& w : workers) w.join();
}

// Single-row or multi-token linear: x_in [m, k], w [n, k] -> out [m, n].
bool cpu_ggml_linear(const float* x_in,
                     const DeepSeekTensorSlice& w,
                     int m,
                     bool fp32_warp_sim,
                     int num_threads,
                     float* out,
                     std::string* err) {
  if (w.dims.size() < 2) {
    return fail_msg(err, "cpu_ggml_linear: weight '" + w.name + "' expected >= 2 dims");
  }
  const int64_t k = w.dims[0];
  const int64_t n = w.dims[1];
  const uint64_t rb = w.row_bytes();
  if (rb == 0 || w.raw_bytes.size() < static_cast<size_t>(n) * rb) {
    return fail_msg(err, "cpu_ggml_linear: truncated bytes on '" + w.name + "'");
  }

  bool ok = true;
  parallel_for_rows(n, num_threads, [&](int64_t r0, int64_t r1) {
    std::vector<float> w_row(static_cast<size_t>(k));
    std::array<float, 32> lane_acc{};
    for (int64_t r = r0; r < r1; ++r) {
      if (!dequant_ggml_row(static_cast<uint32_t>(w.ggml_type),
                            w.raw_bytes.data() + static_cast<size_t>(r) * rb,
                            k,
                            w_row.data())) {
        ok = false;
        return;
      }
      for (int t = 0; t < m; ++t) {
        const float* x_t = x_in + static_cast<size_t>(t) * k;
        if (!fp32_warp_sim) {
          double acc = 0.0;
          for (int64_t i = 0; i < k; ++i) {
            acc += static_cast<double>(x_t[i]) * static_cast<double>(w_row[static_cast<size_t>(i)]);
          }
          out[static_cast<size_t>(t) * n + r] = static_cast<float>(acc);
        } else {
          lane_acc.fill(0.0f);
          for (int lane = 0; lane < 32; ++lane) {
            float sum = 0.0f;
            for (int64_t i = lane; i < k; i += 32) {
              sum += x_t[i] * w_row[static_cast<size_t>(i)];
            }
            lane_acc[static_cast<size_t>(lane)] = sum;
          }
          for (int off = 16; off > 0; off >>= 1) {
            for (int l = 0; l < off; ++l) {
              lane_acc[static_cast<size_t>(l)] += lane_acc[static_cast<size_t>(l + off)];
            }
          }
          out[static_cast<size_t>(t) * n + r] = lane_acc[0];
        }
      }
    }
  });
  if (!ok) return fail_msg(err, "cpu_ggml_linear: dequant failure on '" + w.name + "'");
  return true;
}

// Single-expert slice [out_f, in_f] inside a 3D expert tensor at slot `expert_slot`.
bool cpu_ggml_expert_linear(const float* x_in,
                            const DeepSeekTensorSlice& exps,
                            int32_t expert_slot,
                            int out_f,
                            int in_f,
                            int m,
                            bool fp32_warp_sim,
                            int num_threads,
                            float* out,
                            std::string* err) {
  if (exps.dims.size() != 3 || exps.dims[0] != in_f || exps.dims[1] != out_f ||
      expert_slot < 0 || expert_slot >= exps.dims[2]) {
    return fail_msg(err, "cpu_ggml_expert_linear: invalid expert dims/slot on '" + exps.name + "'");
  }
  const uint64_t rb = exps.row_bytes();
  const uint64_t slot_bytes = static_cast<uint64_t>(out_f) * rb;
  const uint64_t base_off = static_cast<uint64_t>(expert_slot) * slot_bytes;
  if (rb == 0 || exps.raw_bytes.size() < base_off + slot_bytes) {
    return fail_msg(err, "cpu_ggml_expert_linear: out of bounds raw buffer on '" + exps.name + "'");
  }

  bool ok = true;
  parallel_for_rows(out_f, num_threads, [&](int64_t r0, int64_t r1) {
    std::vector<float> w_row(static_cast<size_t>(in_f));
    std::array<float, 32> lane_acc{};
    for (int64_t r = r0; r < r1; ++r) {
      if (!dequant_ggml_row(static_cast<uint32_t>(exps.ggml_type),
                            exps.raw_bytes.data() + base_off + static_cast<size_t>(r) * rb,
                            in_f,
                            w_row.data())) {
        ok = false;
        return;
      }
      for (int t = 0; t < m; ++t) {
        const float* x_t = x_in + static_cast<size_t>(t) * in_f;
        if (!fp32_warp_sim) {
          double acc = 0.0;
          for (int i = 0; i < in_f; ++i) {
            acc += static_cast<double>(x_t[i]) * static_cast<double>(w_row[static_cast<size_t>(i)]);
          }
          out[static_cast<size_t>(t) * out_f + r] = static_cast<float>(acc);
        } else {
          lane_acc.fill(0.0f);
          for (int lane = 0; lane < 32; ++lane) {
            float sum = 0.0f;
            for (int i = lane; i < in_f; i += 32) {
              sum += x_t[i] * w_row[static_cast<size_t>(i)];
            }
            lane_acc[static_cast<size_t>(lane)] = sum;
          }
          for (int off = 16; off > 0; off >>= 1) {
            for (int l = 0; l < off; ++l) {
              lane_acc[static_cast<size_t>(l)] += lane_acc[static_cast<size_t>(l + off)];
            }
          }
          out[static_cast<size_t>(t) * out_f + r] = lane_acc[0];
        }
      }
    }
  });
  if (!ok) return fail_msg(err, "cpu_ggml_expert_linear: dequant failure on '" + exps.name + "'");
  return true;
}

bool cpu_ggml_grouped_wo_a(const float* x_in,
                           const DeepSeekTensorSlice& w,
                           int m,
                           int o_groups,
                           int o_lora_rank,
                           int group_in_dim,
                           bool fp32_warp_sim,
                           int num_threads,
                           float* out,
                           std::string* err) {
  const int64_t total_rows = static_cast<int64_t>(o_groups) * o_lora_rank;
  if (w.dims.size() < 2 || w.dims[0] != group_in_dim || w.num_rows() != total_rows) {
    return fail_msg(err, "cpu_ggml_grouped_wo_a: shape mismatch on '" + w.name + "'");
  }
  const uint64_t rb = w.row_bytes();
  if (rb == 0 || w.raw_bytes.size() < static_cast<size_t>(total_rows) * rb) {
    return fail_msg(err, "cpu_ggml_grouped_wo_a: truncated bytes on '" + w.name + "'");
  }
  bool ok = true;
  parallel_for_rows(total_rows, num_threads, [&](int64_t gr0, int64_t gr1) {
    std::vector<float> w_row(static_cast<size_t>(group_in_dim));
    std::array<float, 32> lane_acc{};
    for (int64_t gr = gr0; gr < gr1; ++gr) {
      const int g = static_cast<int>(gr / o_lora_rank);
      if (!dequant_ggml_row(static_cast<uint32_t>(w.ggml_type),
                            w.raw_bytes.data() + static_cast<size_t>(gr) * rb,
                            group_in_dim,
                            w_row.data())) {
        ok = false;
        return;
      }
      for (int t = 0; t < m; ++t) {
        const float* xg = x_in + (static_cast<size_t>(t) * o_groups + g) * group_in_dim;
        if (!fp32_warp_sim) {
          double acc = 0.0;
          for (int d = 0; d < group_in_dim; ++d) {
            acc += static_cast<double>(xg[d]) * static_cast<double>(w_row[static_cast<size_t>(d)]);
          }
          out[static_cast<size_t>(t) * total_rows + gr] = static_cast<float>(acc);
        } else {
          lane_acc.fill(0.0f);
          for (int lane = 0; lane < 32; ++lane) {
            float sum = 0.0f;
            for (int d = lane; d < group_in_dim; d += 32) {
              sum += xg[d] * w_row[static_cast<size_t>(d)];
            }
            lane_acc[static_cast<size_t>(lane)] = sum;
          }
          for (int off = 16; off > 0; off >>= 1) {
            for (int l = 0; l < off; ++l) {
              lane_acc[static_cast<size_t>(l)] += lane_acc[static_cast<size_t>(l + off)];
            }
          }
          out[static_cast<size_t>(t) * total_rows + gr] = lane_acc[0];
        }
      }
    }
  });
  if (!ok) return fail_msg(err, "cpu_ggml_grouped_wo_a: dequant failure on '" + w.name + "'");
  return true;
}

void build_window_topk_idxs(int window_size, int seq_len, int start_pos, std::vector<int>* out_idxs) {
  const int width = (start_pos == 0) ? std::min(seq_len, window_size) : window_size;
  out_idxs->assign(static_cast<size_t>(seq_len) * width, -1);
  for (int t = 0; t < seq_len; ++t) {
    if (start_pos == 0) {
      const int start_idx = std::max(0, t - window_size + 1);
      for (int k = 0; k < width; ++k) {
        const int idx = start_idx + k;
        (*out_idxs)[static_cast<size_t>(t) * width + k] = (idx <= t) ? idx : -1;
      }
    } else {
      const int oldest = (start_pos % window_size) + 1;
      for (int k = 0; k < window_size; ++k) {
        const int slot = (oldest + k) % window_size;
        (*out_idxs)[static_cast<size_t>(t) * width + k] = (slot <= start_pos) ? slot : -1;
      }
    }
  }
}

struct CpuLayerState {
  std::vector<float> window_kv_cache;         // [window_size * head_dim]
  std::vector<float> compress_kv_cache;       // [max_comp * head_dim]
  std::vector<float> comp_partial_kv;         // [ratio * head_dim]
  std::vector<float> comp_partial_score;      // [ratio * head_dim]
  std::vector<float> indexer_k_cache;         // [max_comp * index_head_dim]
  int win_len_seen = 0;
  int comp_len_seen = 0;
};

struct CpuSharedAttnState {
  const std::vector<float>* compress_kv = nullptr;
  const std::vector<float>* index_k = nullptr;
  int compress_len = 0;
  std::vector<int> topk_idxs;
  int topk_width = 0;
  std::vector<uint8_t> candidate_mask;
  int cand_width = 0;
};

bool run_one_layer_step(const DeepSeekV41Config& cfg,
                        const DeepSeekBlockBundleHost& bundle,
                        const DeepSeekLayerWeightsHost& lw,
                        const float* cos_tbl,
                        const float* sin_tbl,
                        int seq_len,
                        int start_pos,
                        bool fp32_warp_sim,
                        int num_threads,
                        std::vector<float>* h_stream,   // [seq_len, hc_mult, dim]
                        std::vector<float>* pre_mix,    // [seq_len, hc_mult]
                        CpuLayerState* lst,
                        CpuSharedAttnState* shared,
                        std::vector<int32_t>* out_expert_idxs,
                        std::vector<float>* out_expert_weights,
                        std::set<int32_t>* dry_run_collect_experts,
                        std::string* err) {
  const int dim = cfg.hidden_size;
  const int hc = cfg.hc_mult;
  const int n_heads = cfg.num_attention_heads;
  const int head_dim = cfg.head_dim;
  const int rope_dim = cfg.qk_rope_head_dim;
  const int q_lora = cfg.q_lora_rank;
  const int o_groups = cfg.o_groups;
  const int o_lora = cfg.o_lora_rank;
  const int group_in = (n_heads * head_dim) / o_groups;
  const int inter_dim = cfg.moe_intermediate_size;
  const int hc_dim = hc * dim;

  // 1. Optional Engram lookup + residual gate (runs BEFORE Block hc_mixes & hc_pre).
  if (lw.has_engram) {
    const int eg_slot = cfg.engram_slot_index(lw.layer_idx);
    const int num_eg_slots = std::max(1, static_cast<int>(cfg.engram_layer_ids.size()));
    const int cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
    const int eg_dim = cfg.engram_head_dim;
    const int in_cols_dim = cols * eg_dim;

    std::vector<float> emb_concat(static_cast<size_t>(seq_len) * in_cols_dim, 0.0f);
    std::vector<uint8_t> mask_slice(static_cast<size_t>(seq_len), 1U);
    for (int t = 0; t < seq_len; ++t) {
      const int abs_t = start_pos + t;
      const uint8_t m =
          (abs_t < static_cast<int>(bundle.engram_mask.size())) ? bundle.engram_mask[static_cast<size_t>(abs_t)] : 1U;
      mask_slice[static_cast<size_t>(t)] = m;
      if (m == 0U || eg_slot < 0) continue;
      for (int c = 0; c < cols; ++c) {
        const size_t hidx =
            (static_cast<size_t>(abs_t) * static_cast<size_t>(num_eg_slots) + static_cast<size_t>(eg_slot)) *
                static_cast<size_t>(cols) +
            static_cast<size_t>(c);
        const int64_t row_id = (hidx < bundle.engram_hashes_flat.size()) ? bundle.engram_hashes_flat[hidx] : -1;
        if (row_id >= 0) {
          if (!bundle.engram_embd.dequantize_row_by_id(
                  row_id,
                  emb_concat.data() + static_cast<size_t>(t) * in_cols_dim + static_cast<size_t>(c) * eg_dim,
                  err)) {
            return false;
          }
        }
      }
    }

    std::vector<float> kv_proj(static_cast<size_t>(seq_len) * (hc + 1) * dim, 0.0f);
    if (!cpu_ggml_linear(emb_concat.data(), lw.engram_wkv, seq_len, fp32_warp_sim, num_threads, kv_proj.data(), err)) {
      return false;
    }
    std::vector<float> eg_key(static_cast<size_t>(seq_len) * hc_dim);
    std::vector<float> eg_val(static_cast<size_t>(seq_len) * dim);
    for (int t = 0; t < seq_len; ++t) {
      const float* row = kv_proj.data() + static_cast<size_t>(t) * (hc + 1) * dim;
      std::copy(row, row + hc_dim, eg_key.data() + static_cast<size_t>(t) * hc_dim);
      std::copy(row + hc_dim, row + (hc + 1) * dim, eg_val.data() + static_cast<size_t>(t) * dim);
    }

    std::vector<float> weight_qk;
    if (lw.schema_kind == GgufSchemaKind::SchemaB_Ple) {
      if (!lw.engram_gate.dequantize_all(&weight_qk, err)) return false;
    } else {
      std::vector<float> q_w;
      std::vector<float> k_w;
      if (!lw.engram_q.dequantize_all(&q_w, err) || !lw.engram_k.dequantize_all(&k_w, err)) return false;
      weight_qk.resize(q_w.size());
      for (size_t i = 0; i < q_w.size(); ++i) weight_qk[i] = q_w[i] * k_w[i];
    }

    std::vector<float> h_out(h_stream->size());
    engram_gate_ref(h_stream->data(),
                    eg_key.data(),
                    eg_val.data(),
                    weight_qk.data(),
                    mask_slice.data(),
                    seq_len,
                    hc,
                    dim,
                    cfg.rms_norm_eps,
                    1e-6f,
                    h_out.data(),
                    nullptr);
    *h_stream = std::move(h_out);
  }

  // Dequantize tiny 1D / HC vectors.
  std::vector<float> attn_norm_w, q_a_norm_w, kv_norm_w, sinks_w, ffn_norm_w, exp_bias_w;
  std::vector<float> hc_attn_base, hc_attn_scale, hc_ffn_base, hc_ffn_scale;
  if (!lw.attn_norm.dequantize_all(&attn_norm_w, err) ||
      !lw.attn_q_a_norm.dequantize_all(&q_a_norm_w, err) ||
      !lw.attn_kv_a_norm.dequantize_all(&kv_norm_w, err) ||
      !lw.attn_sinks.dequantize_all(&sinks_w, err) ||
      !lw.ffn_norm.dequantize_all(&ffn_norm_w, err) ||
      !lw.ffn_exp_probs_b.dequantize_all(&exp_bias_w, err) ||
      !lw.hc_attn_base.dequantize_all(&hc_attn_base, err) ||
      !lw.hc_attn_scale.dequantize_all(&hc_attn_scale, err) ||
      !lw.hc_ffn_base.dequantize_all(&hc_ffn_base, err) ||
      !lw.hc_ffn_scale.dequantize_all(&hc_ffn_scale, err)) {
    return false;
  }

  const auto compute_hc_mixes = [&](const std::vector<float>& stream,
                                    const DeepSeekTensorSlice& fn_w,
                                    const std::vector<float>& scale_w,
                                    const std::vector<float>& base_w,
                                    std::vector<float>* out_pre,
                                    std::vector<float>* out_post,
                                    std::vector<float>* out_comb) -> bool {
    const int mix_dim = (2 + hc) * hc;
    std::vector<float> ones(static_cast<size_t>(hc_dim), 1.0f);
    std::vector<float> normed(static_cast<size_t>(seq_len) * hc_dim);
    for (int t = 0; t < seq_len; ++t) {
      rmsnorm_ref(stream.data() + static_cast<size_t>(t) * hc_dim,
                  ones.data(),
                  hc_dim,
                  cfg.rms_norm_eps,
                  normed.data() + static_cast<size_t>(t) * hc_dim);
    }
    std::vector<float> mixes(static_cast<size_t>(seq_len) * mix_dim);
    if (!cpu_ggml_linear(normed.data(), fn_w, seq_len, fp32_warp_sim, num_threads, mixes.data(), err)) {
      return false;
    }
    out_pre->resize(static_cast<size_t>(seq_len) * hc);
    out_post->resize(static_cast<size_t>(seq_len) * hc);
    out_comb->resize(static_cast<size_t>(seq_len) * hc * hc);
    for (int t = 0; t < seq_len; ++t) {
      hc_split_sinkhorn_ref(mixes.data() + static_cast<size_t>(t) * mix_dim,
                            scale_w.data(),
                            base_w.data(),
                            hc,
                            cfg.hc_sinkhorn_iters,
                            cfg.hc_eps,
                            out_pre->data() + static_cast<size_t>(t) * hc,
                            out_post->data() + static_cast<size_t>(t) * hc,
                            out_comb->data() + static_cast<size_t>(t) * hc * hc);
    }
    return true;
  };

  // 2. Attention HC mix -> hc_pre -> attn_norm.
  std::vector<float> attn_pre, attn_post, attn_comb;
  if (!compute_hc_mixes(*h_stream, lw.hc_attn_fn, hc_attn_scale, hc_attn_base, &attn_pre, &attn_post, &attn_comb)) {
    return false;
  }
  std::vector<float> x_attn_in(static_cast<size_t>(seq_len) * dim);
  std::vector<float> x_attn_norm(static_cast<size_t>(seq_len) * dim);
  for (int t = 0; t < seq_len; ++t) {
    hc_pre_ref(h_stream->data() + static_cast<size_t>(t) * hc_dim,
               pre_mix->data() + static_cast<size_t>(t) * hc,
               hc,
               dim,
               x_attn_in.data() + static_cast<size_t>(t) * dim);
    rmsnorm_ref(x_attn_in.data() + static_cast<size_t>(t) * dim,
                attn_norm_w.data(),
                dim,
                cfg.rms_norm_eps,
                x_attn_norm.data() + static_cast<size_t>(t) * dim);
  }

  // 3. Attention Q & Window KV.
  std::vector<float> qr_raw(static_cast<size_t>(seq_len) * q_lora);
  std::vector<float> qr(static_cast<size_t>(seq_len) * q_lora);
  if (!cpu_ggml_linear(x_attn_norm.data(), lw.attn_q_a, seq_len, fp32_warp_sim, num_threads, qr_raw.data(), err)) {
    return false;
  }
  for (int t = 0; t < seq_len; ++t) {
    rmsnorm_ref(qr_raw.data() + static_cast<size_t>(t) * q_lora,
                q_a_norm_w.data(),
                q_lora,
                cfg.rms_norm_eps,
                qr.data() + static_cast<size_t>(t) * q_lora);
  }
  std::vector<float> q(static_cast<size_t>(seq_len) * n_heads * head_dim);
  if (!cpu_ggml_linear(qr.data(), lw.attn_q_b, seq_len, fp32_warp_sim, num_threads, q.data(), err)) {
    return false;
  }
  apply_rope_norm_ref(q.data(), cos_tbl, sin_tbl, seq_len, n_heads, head_dim, rope_dim, start_pos, 1, false, q.data());

  std::vector<float> wkv_raw(static_cast<size_t>(seq_len) * head_dim);
  std::vector<float> wkv(static_cast<size_t>(seq_len) * head_dim);
  if (!cpu_ggml_linear(x_attn_norm.data(), lw.attn_kv, seq_len, fp32_warp_sim, num_threads, wkv_raw.data(), err)) {
    return false;
  }
  for (int t = 0; t < seq_len; ++t) {
    rmsnorm_ref(wkv_raw.data() + static_cast<size_t>(t) * head_dim,
                kv_norm_w.data(),
                head_dim,
                cfg.rms_norm_eps,
                wkv.data() + static_cast<size_t>(t) * head_dim);
  }
  apply_rope_norm_ref(wkv.data(), cos_tbl, sin_tbl, seq_len, 1, head_dim, rope_dim, start_pos, 1, false, wkv.data());

  const int win = cfg.sliding_window;
  for (int t = 0; t < seq_len; ++t) {
    const int pos = start_pos + t;
    const int slot = pos % win;
    std::copy(wkv.data() + static_cast<size_t>(t) * head_dim,
              wkv.data() + static_cast<size_t>(t + 1) * head_dim,
              lst->window_kv_cache.data() + static_cast<size_t>(slot) * head_dim);
  }
  lst->win_len_seen = std::min(win, start_pos + seq_len);

  const float* win_view = (start_pos == 0) ? wkv.data() : lst->window_kv_cache.data();
  const int win_view_len = (start_pos == 0) ? seq_len : win;
  std::vector<int> win_idxs;
  build_window_topk_idxs(win, seq_len, start_pos, &win_idxs);
  const int win_width = static_cast<int>(win_idxs.size()) / seq_len;

  // 4. Optional Compressed KV + Lightning Indexer.
  std::vector<float> combined_kv;
  std::vector<int> combined_idxs;
  int combined_kv_len = win_view_len;
  int combined_topk_w = win_width;

  if (lw.compress_ratio > 0) {
    const int ratio = lw.compress_ratio;
    const int end_pos = start_pos + seq_len;
    const int compress_len = end_pos / ratio;

    std::vector<float> latent;
    int new_groups = 0;
    if (lw.is_kv_source) {
      std::vector<float> comp_norm_w;
      if (!lw.attn_compressor_norm.dequantize_all(&comp_norm_w, err)) return false;
      std::vector<float> c_kv(static_cast<size_t>(seq_len) * head_dim);
      if (!cpu_ggml_linear(x_attn_norm.data(), lw.attn_compressor_kv, seq_len, fp32_warp_sim, num_threads, c_kv.data(), err)) {
        return false;
      }
      std::vector<float> c_gate;
      if (ratio > 1) {
        c_gate.resize(static_cast<size_t>(seq_len) * head_dim);
        if (!cpu_ggml_linear(x_attn_norm.data(), lw.attn_compressor_gate, seq_len, fp32_warp_sim, num_threads, c_gate.data(), err)) {
          return false;
        }
      }
      latent.resize(static_cast<size_t>(seq_len) * head_dim);
      csa_compress_pool_ref(c_kv.data(),
                            (ratio > 1) ? c_gate.data() : nullptr,
                            comp_norm_w.data(),
                            seq_len,
                            head_dim,
                            ratio,
                            start_pos,
                            cfg.rms_norm_eps,
                            lst->comp_partial_kv.data(),
                            lst->comp_partial_score.data(),
                            latent.data(),
                            &new_groups);
      latent.resize(static_cast<size_t>(new_groups) * head_dim);
      shared->compress_kv = &lst->compress_kv_cache;
    }

    const int comp_write_off = start_pos / ratio;
    const int group_rope_pos0 = comp_write_off * ratio;

    // Indexer consumes pre-RoPE latent before compress_kv_cache writes rotated keys.
    if (compress_len > 0) {
      if (lw.is_kv_source && new_groups > 0) {
        std::vector<float> idx_k_norm_w;
        if (!lw.indexer_k_norm.dequantize_all(&idx_k_norm_w, err)) return false;
        std::vector<float> ik_raw(static_cast<size_t>(new_groups) * cfg.index_head_dim);
        if (!cpu_ggml_linear(latent.data(), lw.indexer_attn_k, new_groups, fp32_warp_sim, num_threads, ik_raw.data(), err)) {
          return false;
        }
        for (int g = 0; g < new_groups; ++g) {
          float* dst_k = lst->indexer_k_cache.data() + static_cast<size_t>(comp_write_off + g) * cfg.index_head_dim;
          rmsnorm_ref(ik_raw.data() + static_cast<size_t>(g) * cfg.index_head_dim,
                      idx_k_norm_w.data(),
                      cfg.index_head_dim,
                      cfg.rms_norm_eps,
                      dst_k);
        }
        apply_rope_norm_ref(lst->indexer_k_cache.data() + static_cast<size_t>(comp_write_off) * cfg.index_head_dim,
                            cos_tbl,
                            sin_tbl,
                            new_groups,
                            1,
                            cfg.index_head_dim,
                            rope_dim,
                            group_rope_pos0,
                            ratio,
                            false,
                            lst->indexer_k_cache.data() + static_cast<size_t>(comp_write_off) * cfg.index_head_dim);
      }
      if (lw.is_kv_source) {
        shared->index_k = &lst->indexer_k_cache;
      }

      if (lw.is_index_source) {
        if (shared->index_k == nullptr) {
          return fail_msg(err, "layer " + std::to_string(lw.layer_idx) + " index source missing index_k");
        }
        std::vector<float> idx_q(static_cast<size_t>(seq_len) * cfg.index_n_heads * cfg.index_head_dim);
        std::vector<float> idx_pw(static_cast<size_t>(seq_len) * cfg.index_n_heads);
        if (!cpu_ggml_linear(qr.data(), lw.indexer_attn_q_b, seq_len, fp32_warp_sim, num_threads, idx_q.data(), err) ||
            !cpu_ggml_linear(x_attn_norm.data(), lw.indexer_proj, seq_len, fp32_warp_sim, num_threads, idx_pw.data(), err)) {
          return false;
        }
        apply_rope_norm_ref(idx_q.data(), cos_tbl, sin_tbl, seq_len, cfg.index_n_heads, cfg.index_head_dim, rope_dim,
                            start_pos, 1, false, idx_q.data());

        const uint8_t* cand_ptr = nullptr;
        const bool is_cand_src = (lw.layer_idx == cfg.candidate_source_layer_id);
        const bool uses_cand = (0 <= cfg.candidate_source_layer_id && cfg.candidate_source_layer_id < lw.layer_idx);
        if (uses_cand && !shared->candidate_mask.empty() && shared->cand_width == compress_len) {
          cand_ptr = shared->candidate_mask.data();
        }
        std::vector<float> full_scores(static_cast<size_t>(seq_len) * compress_len);
        const int topk_cap = std::min(cfg.index_topk, compress_len);
        shared->topk_idxs.resize(static_cast<size_t>(seq_len) * topk_cap);
        lightning_indexer_step_ref(idx_q.data(),
                                   shared->index_k->data(),
                                   idx_pw.data(),
                                   cand_ptr,
                                   seq_len,
                                   compress_len,
                                   cfg.index_n_heads,
                                   cfg.index_head_dim,
                                   start_pos,
                                   ratio,
                                   cfg.index_topk,
                                   win_view_len,
                                   shared->topk_idxs.data(),
                                   &shared->topk_width,
                                   full_scores.data());
        if (is_cand_src && cfg.candidate_topk_blocks > 0 && cfg.candidate_block_size > 0) {
          shared->candidate_mask.resize(static_cast<size_t>(seq_len) * compress_len);
          shared->cand_width = compress_len;
          for (int t = 0; t < seq_len; ++t) {
            const int c_vis = (start_pos + t + 1) / ratio;
            std::vector<uint8_t> row_keep;
            select_candidate_blocks_ref(full_scores.data() + static_cast<size_t>(t) * compress_len,
                                        compress_len,
                                        c_vis,
                                        cfg.candidate_topk_blocks,
                                        cfg.candidate_block_size,
                                        &row_keep);
            std::copy(row_keep.begin(), row_keep.end(),
                      shared->candidate_mask.data() + static_cast<size_t>(t) * compress_len);
          }
        }
      }
      shared->compress_len = compress_len;
    } else {
      shared->topk_idxs.clear();
      shared->topk_width = 0;
      shared->compress_len = 0;
    }

    if (lw.is_kv_source && new_groups > 0) {
      apply_rope_norm_ref(latent.data(),
                          cos_tbl,
                          sin_tbl,
                          new_groups,
                          1,
                          head_dim,
                          rope_dim,
                          group_rope_pos0,
                          ratio,
                          false,
                          lst->compress_kv_cache.data() + static_cast<size_t>(comp_write_off) * head_dim);
      lst->comp_len_seen = std::max(lst->comp_len_seen, comp_write_off + new_groups);
    }

    if (compress_len > 0 && shared->compress_kv != nullptr) {
      combined_kv_len = win_view_len + compress_len;
      combined_kv.resize(static_cast<size_t>(combined_kv_len) * head_dim);
      std::copy(win_view, win_view + static_cast<size_t>(win_view_len) * head_dim, combined_kv.data());
      std::copy(shared->compress_kv->data(),
                shared->compress_kv->data() + static_cast<size_t>(compress_len) * head_dim,
                combined_kv.data() + static_cast<size_t>(win_view_len) * head_dim);
      combined_topk_w = win_width + shared->topk_width;
      combined_idxs.resize(static_cast<size_t>(seq_len) * combined_topk_w);
      for (int t = 0; t < seq_len; ++t) {
        std::copy(win_idxs.data() + static_cast<size_t>(t) * win_width,
                  win_idxs.data() + static_cast<size_t>(t + 1) * win_width,
                  combined_idxs.data() + static_cast<size_t>(t) * combined_topk_w);
        if (shared->topk_width > 0) {
          std::copy(shared->topk_idxs.data() + static_cast<size_t>(t) * shared->topk_width,
                    shared->topk_idxs.data() + static_cast<size_t>(t + 1) * shared->topk_width,
                    combined_idxs.data() + static_cast<size_t>(t) * combined_topk_w + win_width);
        }
      }
    }
  }

  const float* kv_ptr = combined_kv.empty() ? win_view : combined_kv.data();
  const int* idx_ptr = combined_idxs.empty() ? win_idxs.data() : combined_idxs.data();
  std::vector<float> attn_o(static_cast<size_t>(seq_len) * n_heads * head_dim, 0.0f);
  sparse_attn_with_sink_ref(q.data(),
                            kv_ptr,
                            sinks_w.data(),
                            idx_ptr,
                            seq_len,
                            n_heads,
                            head_dim,
                            combined_kv_len,
                            combined_topk_w,
                            1.0f / std::sqrt(static_cast<float>(head_dim)),
                            attn_o.data());
  apply_rope_norm_ref(attn_o.data(), cos_tbl, sin_tbl, seq_len, n_heads, head_dim, rope_dim, start_pos, 1, true, attn_o.data());

  std::vector<float> wo_a_out(static_cast<size_t>(seq_len) * o_groups * o_lora);
  std::vector<float> attn_proj_out(static_cast<size_t>(seq_len) * dim);
  if (!cpu_ggml_grouped_wo_a(attn_o.data(), lw.attn_output_a, seq_len, o_groups, o_lora, group_in, fp32_warp_sim, num_threads, wo_a_out.data(), err) ||
      !cpu_ggml_linear(wo_a_out.data(), lw.attn_output_b, seq_len, fp32_warp_sim, num_threads, attn_proj_out.data(), err)) {
    return false;
  }

  // Residual + hc_post after attention.
  std::vector<float> residual = *h_stream;
  for (int t = 0; t < seq_len; ++t) {
    hc_post_ref(attn_proj_out.data() + static_cast<size_t>(t) * dim,
                residual.data() + static_cast<size_t>(t) * hc_dim,
                attn_post.data() + static_cast<size_t>(t) * hc,
                attn_comb.data() + static_cast<size_t>(t) * hc * hc,
                hc,
                dim,
                h_stream->data() + static_cast<size_t>(t) * hc_dim);
  }

  // 5. FFN HC mix -> hc_pre(attn_pre) -> ffn_norm -> MoE -> hc_post.
  std::vector<float> ffn_pre, ffn_post, ffn_comb;
  if (!compute_hc_mixes(*h_stream, lw.hc_ffn_fn, hc_ffn_scale, hc_ffn_base, &ffn_pre, &ffn_post, &ffn_comb)) {
    return false;
  }
  std::vector<float> x_ffn_in(static_cast<size_t>(seq_len) * dim);
  std::vector<float> x_ffn_norm(static_cast<size_t>(seq_len) * dim);
  for (int t = 0; t < seq_len; ++t) {
    hc_pre_ref(h_stream->data() + static_cast<size_t>(t) * hc_dim,
               attn_pre.data() + static_cast<size_t>(t) * hc,
               hc,
               dim,
               x_ffn_in.data() + static_cast<size_t>(t) * dim);
    rmsnorm_ref(x_ffn_in.data() + static_cast<size_t>(t) * dim,
                ffn_norm_w.data(),
                dim,
                cfg.rms_norm_eps,
                x_ffn_norm.data() + static_cast<size_t>(t) * dim);
  }

  // Router.
  const int n_exp = cfg.n_routed_experts;
  const int topk = cfg.num_experts_per_tok;
  std::vector<float> gate_logits(static_cast<size_t>(seq_len) * n_exp);
  if (!cpu_ggml_linear(x_ffn_norm.data(), lw.ffn_gate_inp, seq_len, fp32_warp_sim, num_threads, gate_logits.data(), err)) {
    return false;
  }
  std::vector<int32_t> tok_exps(static_cast<size_t>(seq_len) * topk);
  std::vector<float> tok_weights(static_cast<size_t>(seq_len) * topk);
  for (int t = 0; t < seq_len; ++t) {
    moe_route_sqrtsoftplus_ref(gate_logits.data() + static_cast<size_t>(t) * n_exp,
                               exp_bias_w.data(),
                               n_exp,
                               topk,
                               cfg.norm_topk_prob,
                               cfg.routed_scaling_factor,
                               tok_exps.data() + static_cast<size_t>(t) * topk,
                               tok_weights.data() + static_cast<size_t>(t) * topk);
  }
  out_expert_idxs->insert(out_expert_idxs->end(), tok_exps.begin(), tok_exps.end());
  out_expert_weights->insert(out_expert_weights->end(), tok_weights.begin(), tok_weights.end());

  if (dry_run_collect_experts != nullptr) {
    for (int32_t eid : tok_exps) dry_run_collect_experts->insert(eid);
    return true;
  }

  // Shared expert.
  std::vector<float> sh_g(static_cast<size_t>(seq_len) * inter_dim);
  std::vector<float> sh_u(static_cast<size_t>(seq_len) * inter_dim);
  std::vector<float> sh_h(static_cast<size_t>(seq_len) * inter_dim);
  std::vector<float> moe_out(static_cast<size_t>(seq_len) * dim, 0.0f);
  if (!cpu_ggml_linear(x_ffn_norm.data(), lw.ffn_gate_shexp, seq_len, fp32_warp_sim, num_threads, sh_g.data(), err) ||
      !cpu_ggml_linear(x_ffn_norm.data(), lw.ffn_up_shexp, seq_len, fp32_warp_sim, num_threads, sh_u.data(), err)) {
    return false;
  }
  for (int t = 0; t < seq_len; ++t) {
    clamp_swiglu_ref(sh_g.data() + static_cast<size_t>(t) * inter_dim,
                     sh_u.data() + static_cast<size_t>(t) * inter_dim,
                     inter_dim,
                     cfg.swiglu_limit,
                     sh_h.data() + static_cast<size_t>(t) * inter_dim);
  }
  if (!cpu_ggml_linear(sh_h.data(), lw.ffn_down_shexp, seq_len, fp32_warp_sim, num_threads, moe_out.data(), err)) {
    return false;
  }

  // Routed experts (each selected expert activated per token; weight applied before down_proj).
  std::vector<float> exp_g(static_cast<size_t>(inter_dim));
  std::vector<float> exp_u(static_cast<size_t>(inter_dim));
  std::vector<float> exp_h(static_cast<size_t>(inter_dim));
  std::vector<float> exp_d(static_cast<size_t>(dim));
  for (int t = 0; t < seq_len; ++t) {
    const float* x_t = x_ffn_norm.data() + static_cast<size_t>(t) * dim;
    for (int k_i = 0; k_i < topk; ++k_i) {
      const int32_t eid = tok_exps[static_cast<size_t>(t) * topk + k_i];
      const float ew = tok_weights[static_cast<size_t>(t) * topk + k_i];
      const int32_t slot = lw.resolve_expert_slot(eid);
      if (slot < 0) {
        return fail_msg(err,
                        "layer " + std::to_string(lw.layer_idx) + " missing routed expert id " +
                            std::to_string(eid) + " in sparse slice");
      }
      if (!cpu_ggml_expert_linear(x_t, lw.ffn_gate_exps, slot, inter_dim, dim, 1, fp32_warp_sim, num_threads, exp_g.data(), err) ||
          !cpu_ggml_expert_linear(x_t, lw.ffn_up_exps, slot, inter_dim, dim, 1, fp32_warp_sim, num_threads, exp_u.data(), err)) {
        return false;
      }
      clamp_swiglu_ref(exp_g.data(), exp_u.data(), inter_dim, cfg.swiglu_limit, exp_h.data());
      for (int i = 0; i < inter_dim; ++i) exp_h[static_cast<size_t>(i)] *= ew;
      if (!cpu_ggml_expert_linear(exp_h.data(), lw.ffn_down_exps, slot, dim, inter_dim, 1, fp32_warp_sim, num_threads, exp_d.data(), err)) {
        return false;
      }
      float* dst = moe_out.data() + static_cast<size_t>(t) * dim;
      for (int d = 0; d < dim; ++d) dst[d] += exp_d[static_cast<size_t>(d)];
    }
  }

  residual = *h_stream;
  for (int t = 0; t < seq_len; ++t) {
    hc_post_ref(moe_out.data() + static_cast<size_t>(t) * dim,
                residual.data() + static_cast<size_t>(t) * hc_dim,
                ffn_post.data() + static_cast<size_t>(t) * hc,
                ffn_comb.data() + static_cast<size_t>(t) * hc * hc,
                hc,
                dim,
                h_stream->data() + static_cast<size_t>(t) * hc_dim);
  }
  *pre_mix = std::move(ffn_pre);
  return true;
}

void fill_prng_ggml_bytes(std::mt19937& rng,
                          GgmlType type,
                          const std::vector<int64_t>& dims,
                          float scale,
                          std::vector<uint8_t>* out_raw) {
  int64_t total_elems = 1;
  std::vector<uint64_t> udims;
  udims.reserve(dims.size());
  for (int64_t d : dims) {
    total_elems *= d;
    udims.push_back(static_cast<uint64_t>(d));
  }
  const uint64_t nbytes = compute_tensor_bytes(type, udims);
  out_raw->assign(static_cast<size_t>(nbytes), 0);
  std::uniform_real_distribution<float> dist(-scale, scale);

  if (type == GgmlType::F32) {
    float* p = reinterpret_cast<float*>(out_raw->data());
    for (int64_t i = 0; i < total_elems; ++i) p[i] = dist(rng);
    return;
  }
  if (type == GgmlType::F16) {
    for (int64_t i = 0; i < total_elems; ++i) {
      const uint16_t h = encode_f32_to_fp16_rne(dist(rng));
      (*out_raw)[2 * i] = static_cast<uint8_t>(h & 0xFFU);
      (*out_raw)[2 * i + 1] = static_cast<uint8_t>(h >> 8U);
    }
    return;
  }
  if (type == GgmlType::BF16) {
    for (int64_t i = 0; i < total_elems; ++i) {
      const uint16_t b = f32_to_bf16_rne(dist(rng));
      (*out_raw)[2 * i] = static_cast<uint8_t>(b & 0xFFU);
      (*out_raw)[2 * i + 1] = static_cast<uint8_t>(b >> 8U);
    }
    return;
  }

  const GgmlTypeTraits* tr = ggml_type_traits(type);
  const int64_t bs = static_cast<int64_t>(tr->block_size);
  const int64_t ts = static_cast<int64_t>(tr->type_size);
  const int64_t nblk = total_elems / bs;
  const uint16_t d16 = encode_f32_to_fp16_rne(scale * 0.08f);
  const uint16_t m16 = encode_f32_to_fp16_rne(scale * 0.02f);

  for (int64_t b = 0; b < nblk; ++b) {
    uint8_t* blk = out_raw->data() + static_cast<size_t>(b * ts);
    for (int64_t i = 0; i < ts; ++i) {
      blk[i] = static_cast<uint8_t>((rng() >> 16U) & 0xFFU);
    }
    if (type == GgmlType::MXFP4) {
      blk[0] = static_cast<uint8_t>(122U + (rng() % 3U));
    } else if (type == GgmlType::Q8_0) {
      blk[0] = static_cast<uint8_t>(d16 & 0xFFU);
      blk[1] = static_cast<uint8_t>(d16 >> 8U);
      for (int j = 2; j < 34; ++j) {
        blk[j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 65U) - 32));
      }
    } else if (type == GgmlType::Q6_K) {
      blk[208] = static_cast<uint8_t>(d16 & 0xFFU);
      blk[209] = static_cast<uint8_t>(d16 >> 8U);
      for (int s = 0; s < 16; ++s) {
        blk[192 + s] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 17U) - 8));
      }
    } else if (type == GgmlType::Q5_K) {
      blk[0] = static_cast<uint8_t>(d16 & 0xFFU);
      blk[1] = static_cast<uint8_t>(d16 >> 8U);
      blk[2] = static_cast<uint8_t>(m16 & 0xFFU);
      blk[3] = static_cast<uint8_t>(m16 >> 8U);
    } else {
      blk[0] = static_cast<uint8_t>(d16 & 0xFFU);
      blk[1] = static_cast<uint8_t>(d16 >> 8U);
    }
  }
}

DeepSeekTensorSlice make_synthetic_tensor(std::mt19937& rng,
                                          std::string name,
                                          GgmlType type,
                                          std::vector<int64_t> dims,
                                          float scale) {
  DeepSeekTensorSlice t;
  t.name = std::move(name);
  t.ggml_type = type;
  t.dims = std::move(dims);
  fill_prng_ggml_bytes(rng, t.ggml_type, t.dims, scale, &t.raw_bytes);
  t.sha256 = sha256_bytes(t.raw_bytes.data(), t.raw_bytes.size());
  return t;
}

DeepSeekTensorSlice make_const_f32_tensor(std::string name, std::vector<int64_t> dims, float val) {
  int64_t elems = 1;
  for (int64_t d : dims) elems *= d;
  DeepSeekTensorSlice t;
  t.name = std::move(name);
  t.ggml_type = GgmlType::F32;
  t.dims = std::move(dims);
  t.raw_bytes.resize(static_cast<size_t>(elems) * sizeof(float));
  float* p = reinterpret_cast<float*>(t.raw_bytes.data());
  std::fill(p, p + elems, val);
  t.sha256 = sha256_bytes(t.raw_bytes.data(), t.raw_bytes.size());
  return t;
}

bool read_tensor_full(const GgufPack& pack,
                      const std::string& name,
                      DeepSeekTensorSlice* out,
                      std::string* err) {
  const GgufTensorInfo* ti = pack.find_tensor(name);
  if (!ti) return fail_msg(err, "missing tensor in GGUF pack: " + name);
  out->name = name;
  out->ggml_type = ti->type;
  out->dims.clear();
  out->dims.reserve(ti->dims.size());
  for (uint64_t d : ti->dims) out->dims.push_back(static_cast<int64_t>(d));
  if (!read_gguf_tensor_slice_open_fd(pack, name, 0, ti->byte_size, &out->raw_bytes, err)) {
    return false;
  }
  out->sha256 = sha256_bytes(out->raw_bytes.data(), out->raw_bytes.size());
  return true;
}

bool read_sparse_rows_from_gguf(const GgufPack& pack,
                                const std::string& tensor_name,
                                const std::vector<int64_t>& sorted_ids,
                                DeepSeekSparseTableSlice* out,
                                std::string* err) {
  const GgufTensorInfo* ti = pack.find_tensor(tensor_name);
  if (!ti || ti->dims.size() < 2) {
    return fail_msg(err, "missing/invalid lookup table tensor: " + tensor_name);
  }
  out->name = tensor_name;
  out->ggml_type = ti->type;
  out->row_dim = static_cast<int64_t>(ti->dims[0]);
  out->row_ids = sorted_ids;
  const uint64_t rb = compute_tensor_bytes(ti->type, {ti->dims[0]});
  out->raw_rows.resize(sorted_ids.size() * rb);
  std::vector<uint8_t> tmp;
  for (size_t k = 0; k < sorted_ids.size(); ++k) {
    const int64_t rid = sorted_ids[k];
    if (rid < 0 || static_cast<uint64_t>(rid) >= ti->dims[1]) {
      return fail_msg(err, "lookup row id out of range in " + tensor_name + ": " + std::to_string(rid));
    }
    if (!read_gguf_tensor_slice_open_fd(pack, tensor_name, static_cast<uint64_t>(rid) * rb, rb, &tmp, err)) {
      return false;
    }
    std::memcpy(out->raw_rows.data() + k * rb, tmp.data(), rb);
  }
  return true;
}

bool read_sparse_experts_from_gguf(const GgufPack& pack,
                                   const std::string& tensor_name,
                                   const std::vector<int32_t>& expert_ids,
                                   DeepSeekTensorSlice* out,
                                   std::string* err) {
  const GgufTensorInfo* ti = pack.find_tensor(tensor_name);
  if (!ti || ti->dims.size() != 3) {
    return fail_msg(err, "missing/invalid 3D expert tensor: " + tensor_name);
  }
  const uint64_t slot_bytes = compute_tensor_bytes(ti->type, {ti->dims[0], ti->dims[1]});
  out->name = tensor_name;
  out->ggml_type = ti->type;
  out->dims = {static_cast<int64_t>(ti->dims[0]),
               static_cast<int64_t>(ti->dims[1]),
               static_cast<int64_t>(expert_ids.size())};
  out->raw_bytes.resize(expert_ids.size() * slot_bytes);
  std::vector<uint8_t> tmp;
  for (size_t s = 0; s < expert_ids.size(); ++s) {
    const int32_t eid = expert_ids[s];
    if (eid < 0 || static_cast<uint64_t>(eid) >= ti->dims[2]) {
      return fail_msg(err, "expert id out of bounds in " + tensor_name);
    }
    if (!read_gguf_tensor_slice_open_fd(pack, tensor_name, static_cast<uint64_t>(eid) * slot_bytes, slot_bytes, &tmp, err)) {
      return false;
    }
    std::memcpy(out->raw_bytes.data() + s * slot_bytes, tmp.data(), slot_bytes);
  }
  out->sha256 = sha256_bytes(out->raw_bytes.data(), out->raw_bytes.size());
  return true;
}

nlohmann::ordered_json append_tensor_json(const DeepSeekTensorSlice& t, std::vector<uint8_t>* blob) {
  nlohmann::ordered_json j;
  j["name"] = t.name;
  j["type"] = static_cast<uint32_t>(t.ggml_type);
  j["dims"] = t.dims;
  j["sha256"] = t.sha256;
  j["offset"] = blob->size();
  j["size"] = t.raw_bytes.size();
  blob->insert(blob->end(), t.raw_bytes.begin(), t.raw_bytes.end());
  return j;
}

bool read_tensor_from_blob(const nlohmann::json& j,
                           const std::vector<uint8_t>& blob,
                           DeepSeekTensorSlice* out,
                           std::string* err) {
  out->name = j.value("name", "");
  out->ggml_type = static_cast<GgmlType>(j.at("type").get<uint32_t>());
  out->dims = j.at("dims").get<std::vector<int64_t>>();
  out->sha256 = j.value("sha256", "");
  const uint64_t off = j.at("offset").get<uint64_t>();
  const uint64_t sz = j.at("size").get<uint64_t>();
  if (off > blob.size() || sz > blob.size() - off) {
    return fail_msg(err, "DS41SLICEv1 blob slice out of bounds for " + out->name);
  }
  out->raw_bytes.assign(blob.begin() + static_cast<ptrdiff_t>(off),
                        blob.begin() + static_cast<ptrdiff_t>(off + sz));
  if (!is_valid_sha256_hex(out->sha256)) {
    return fail_msg(err, "DS41SLICEv1 missing/invalid tensor SHA-256 for " + out->name);
  }
  if (sha256_bytes(out->raw_bytes.data(), out->raw_bytes.size()) != out->sha256) {
    return fail_msg(err, "DS41SLICEv1 tensor SHA-256 mismatch for " + out->name);
  }
  return true;
}

}  // namespace

int64_t DeepSeekTensorSlice::num_rows() const noexcept {
  if (dims.empty()) return 0;
  if (dims.size() == 1) return 1;
  int64_t p = 1;
  for (size_t i = 1; i < dims.size(); ++i) p *= dims[i];
  return p;
}

uint64_t DeepSeekTensorSlice::row_bytes() const noexcept {
  if (dims.empty() || dims[0] <= 0) return 0;
  return compute_tensor_bytes(ggml_type, {static_cast<uint64_t>(dims[0])});
}

bool DeepSeekTensorSlice::dequantize_all(std::vector<float>* out, std::string* err) const {
  const int64_t rows = num_rows();
  const int64_t cols = row_elems();
  if (rows <= 0 || cols <= 0) {
    return fail_msg(err, "dequantize_all: empty tensor '" + name + "'");
  }
  const uint64_t rb = row_bytes();
  if (rb == 0 || raw_bytes.size() < static_cast<size_t>(rows) * rb) {
    return fail_msg(err, "dequantize_all: byte buffer mismatch on '" + name + "'");
  }
  out->resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  for (int64_t r = 0; r < rows; ++r) {
    if (!dequant_ggml_row(static_cast<uint32_t>(ggml_type),
                          raw_bytes.data() + static_cast<size_t>(r) * rb,
                          cols,
                          out->data() + static_cast<size_t>(r) * cols)) {
      return fail_msg(err, "dequantize_all: decoder failure on '" + name + "'");
    }
  }
  return true;
}

bool DeepSeekTensorSlice::dequantize_row(int64_t row_idx, float* out, std::string* err) const {
  if (row_idx < 0 || row_idx >= num_rows() || out == nullptr) {
    return fail_msg(err, "dequantize_row: index out of bounds on '" + name + "'");
  }
  const uint64_t rb = row_bytes();
  if (rb == 0 || raw_bytes.size() < static_cast<size_t>(row_idx + 1) * rb) {
    return fail_msg(err, "dequantize_row: truncated buffer on '" + name + "'");
  }
  if (!dequant_ggml_row(static_cast<uint32_t>(ggml_type),
                        raw_bytes.data() + static_cast<size_t>(row_idx) * rb,
                        row_elems(),
                        out)) {
    return fail_msg(err, "dequantize_row: decode failed on '" + name + "'");
  }
  return true;
}

uint64_t DeepSeekSparseTableSlice::row_bytes() const noexcept {
  if (row_dim <= 0) return 0;
  return compute_tensor_bytes(ggml_type, {static_cast<uint64_t>(row_dim)});
}

const uint8_t* DeepSeekSparseTableSlice::find_raw_row(int64_t global_id) const noexcept {
  auto it = std::lower_bound(row_ids.begin(), row_ids.end(), global_id);
  if (it == row_ids.end() || *it != global_id) return nullptr;
  const size_t slot = static_cast<size_t>(it - row_ids.begin());
  const uint64_t rb = row_bytes();
  if (rb == 0 || raw_rows.size() < (slot + 1) * rb) return nullptr;
  return raw_rows.data() + slot * rb;
}

bool DeepSeekSparseTableSlice::dequantize_row_by_id(int64_t global_id, float* out, std::string* err) const {
  const uint8_t* raw = find_raw_row(global_id);
  if (raw == nullptr) {
    return fail_msg(err, "sparse lookup table '" + name + "' missing global row id " + std::to_string(global_id));
  }
  if (!dequant_ggml_row(static_cast<uint32_t>(ggml_type), raw, row_dim, out)) {
    return fail_msg(err, "sparse lookup table '" + name + "' dequant failed");
  }
  return true;
}

int32_t DeepSeekLayerWeightsHost::resolve_expert_slot(int32_t expert_id) const noexcept {
  if (expert_id < 0) return -1;
  if (sparse_expert_ids.empty()) {
    return (ffn_gate_exps.dims.size() == 3 && expert_id < ffn_gate_exps.dims[2]) ? expert_id : -1;
  }
  auto it = std::lower_bound(sparse_expert_ids.begin(), sparse_expert_ids.end(), expert_id);
  if (it == sparse_expert_ids.end() || *it != expert_id) return -1;
  return static_cast<int32_t>(it - sparse_expert_ids.begin());
}

uint64_t DeepSeekBlockBundleHost::total_raw_tensor_bytes() const noexcept {
  uint64_t sum = token_embd.raw_rows.size() + engram_embd.raw_rows.size();
  for (const auto& l : layers) {
    sum += l.attn_norm.raw_bytes.size() + l.attn_q_a.raw_bytes.size() + l.attn_q_a_norm.raw_bytes.size() +
           l.attn_q_b.raw_bytes.size() + l.attn_kv.raw_bytes.size() + l.attn_kv_a_norm.raw_bytes.size() +
           l.attn_sinks.raw_bytes.size() + l.attn_output_a.raw_bytes.size() + l.attn_output_b.raw_bytes.size() +
           l.hc_attn_fn.raw_bytes.size() + l.hc_attn_base.raw_bytes.size() + l.hc_attn_scale.raw_bytes.size() +
           l.hc_ffn_fn.raw_bytes.size() + l.hc_ffn_base.raw_bytes.size() + l.hc_ffn_scale.raw_bytes.size() +
           l.attn_compressor_norm.raw_bytes.size() + l.attn_compressor_kv.raw_bytes.size() +
           l.attn_compressor_gate.raw_bytes.size() + l.indexer_k_norm.raw_bytes.size() +
           l.indexer_attn_k.raw_bytes.size() + l.indexer_attn_q_b.raw_bytes.size() + l.indexer_proj.raw_bytes.size() +
           l.engram_wkv.raw_bytes.size() + l.engram_q.raw_bytes.size() + l.engram_k.raw_bytes.size() +
           l.engram_gate.raw_bytes.size() + l.ffn_norm.raw_bytes.size() + l.ffn_gate_inp.raw_bytes.size() +
           l.ffn_exp_probs_b.raw_bytes.size() + l.ffn_gate_shexp.raw_bytes.size() + l.ffn_up_shexp.raw_bytes.size() +
           l.ffn_down_shexp.raw_bytes.size() + l.ffn_gate_exps.raw_bytes.size() + l.ffn_up_exps.raw_bytes.size() +
           l.ffn_down_exps.raw_bytes.size();
  }
  for (const auto& p : extra_quant_probes) sum += p.raw_bytes.size();
  return sum;
}

bool simulate_warp_f32_ggml_linear(const float* x_in,
                                   const DeepSeekTensorSlice& w,
                                   int m,
                                   float* out,
                                   std::string* err) {
  return cpu_ggml_linear(x_in, w, m, /*fp32_warp_sim=*/true, /*num_threads=*/1, out, err);
}

bool simulate_warp_f32_grouped_wo_a(const float* x_in,
                                    const DeepSeekTensorSlice& w,
                                    int m,
                                    int o_groups,
                                    int o_lora_rank,
                                    int group_in_dim,
                                    float* out,
                                    std::string* err) {
  return cpu_ggml_grouped_wo_a(
      x_in, w, m, o_groups, o_lora_rank, group_in_dim, /*fp32_warp_sim=*/true, /*num_threads=*/1, out, err);
}

bool run_deepseek_blocks_cpu(const DeepSeekBlockBundleHost& bundle,
                             bool use_stepwise,
                             bool fp32_warp_sim,
                             int num_threads,
                             DeepSeekBlockRunOutput* out,
                             std::string* err) {
  if (out == nullptr) return fail_msg(err, "run_deepseek_blocks_cpu: null output");
  if (bundle.token_ids.empty() || bundle.layers.empty()) {
    return fail_msg(err, "run_deepseek_blocks_cpu: empty token_ids or layers");
  }
  const auto t0 = std::chrono::steady_clock::now();
  const DeepSeekV41Config& cfg = bundle.cfg;
  const int T = static_cast<int>(bundle.token_ids.size());
  const int L = static_cast<int>(bundle.layers.size());
  const int dim = cfg.hidden_size;
  const int hc = cfg.hc_mult;
  const int hc_dim = hc * dim;
  const int win = cfg.sliding_window;
  const int rope_dim = cfg.qk_rope_head_dim;

  // Build RoPE tables covering >= T positions for both SWA and Compressed layers.
  const int rope_len = std::max(T + 8, 64);
  std::vector<float> cos_swa, sin_swa, cos_cmp, sin_cmp;
  yarn_rope_freqs_ref(rope_dim, rope_len, 0, cfg.yarn.theta, cfg.yarn.factor, cfg.yarn.beta_fast, cfg.yarn.beta_slow, &cos_swa, &sin_swa);
  yarn_rope_freqs_ref(rope_dim,
                      rope_len,
                      static_cast<int>(cfg.yarn.original_max_position_embeddings),
                      cfg.compress_rope_theta,
                      cfg.yarn.factor,
                      cfg.yarn.beta_fast,
                      cfg.yarn.beta_slow,
                      &cos_cmp,
                      &sin_cmp);

  // Initialize [T, hc_mult, dim] residual stream from token_embd.
  std::vector<float> h_stream(static_cast<size_t>(T) * hc_dim, 0.0f);
  std::vector<float> emb_t(static_cast<size_t>(dim), 0.0f);
  for (int t = 0; t < T; ++t) {
    if (!bundle.token_embd.dequantize_row_by_id(bundle.token_ids[static_cast<size_t>(t)], emb_t.data(), err)) {
      return false;
    }
    for (int c = 0; c < hc; ++c) {
      std::copy(emb_t.begin(), emb_t.end(), h_stream.data() + (static_cast<size_t>(t) * hc + c) * dim);
    }
  }
  std::vector<float> pre_mix(static_cast<size_t>(T) * hc, 0.0f);
  for (int t = 0; t < T; ++t) pre_mix[static_cast<size_t>(t) * hc] = 1.0f;

  // Per-layer persistent KV / compressor / indexer states.
  std::vector<CpuLayerState> lst(static_cast<size_t>(L));
  for (int li = 0; li < L; ++li) {
    const auto& lw = bundle.layers[static_cast<size_t>(li)];
    lst[static_cast<size_t>(li)].window_kv_cache.assign(static_cast<size_t>(win) * cfg.head_dim, 0.0f);
    if (lw.compress_ratio > 0) {
      const int max_comp = std::max(1, T / lw.compress_ratio + 2);
      if (lw.is_kv_source) {
        lst[static_cast<size_t>(li)].compress_kv_cache.assign(static_cast<size_t>(max_comp) * cfg.head_dim, 0.0f);
        lst[static_cast<size_t>(li)].comp_partial_kv.assign(static_cast<size_t>(lw.compress_ratio) * cfg.head_dim, 0.0f);
        lst[static_cast<size_t>(li)].comp_partial_score.assign(
            static_cast<size_t>(lw.compress_ratio) * cfg.head_dim, -std::numeric_limits<float>::infinity());
        lst[static_cast<size_t>(li)].indexer_k_cache.assign(static_cast<size_t>(max_comp) * cfg.index_head_dim, 0.0f);
      }
    }
  }

  out->routed_expert_indices.assign(static_cast<size_t>(L), {});
  out->routed_expert_weights.assign(static_cast<size_t>(L), {});

  if (!use_stepwise) {
    CpuSharedAttnState shared;
    for (int li = 0; li < L; ++li) {
      const auto& lw = bundle.layers[static_cast<size_t>(li)];
      const bool use_cmp = (lw.compress_ratio > 0);
      if (!run_one_layer_step(cfg,
                              bundle,
                              lw,
                              use_cmp ? cos_cmp.data() : cos_swa.data(),
                              use_cmp ? sin_cmp.data() : sin_swa.data(),
                              T,
                              0,
                              fp32_warp_sim,
                              num_threads,
                              &h_stream,
                              &pre_mix,
                              &lst[static_cast<size_t>(li)],
                              &shared,
                              &out->routed_expert_indices[static_cast<size_t>(li)],
                              &out->routed_expert_weights[static_cast<size_t>(li)],
                              /*dry_run_collect_experts=*/nullptr,
                              err)) {
        return false;
      }
    }
  } else {
    for (int t = 0; t < T; ++t) {
      std::vector<float> h_tok(h_stream.data() + static_cast<size_t>(t) * hc_dim,
                               h_stream.data() + static_cast<size_t>(t + 1) * hc_dim);
      std::vector<float> pm_tok(pre_mix.data() + static_cast<size_t>(t) * hc,
                                pre_mix.data() + static_cast<size_t>(t + 1) * hc);
      CpuSharedAttnState shared;
      for (int li = 0; li < L; ++li) {
        const auto& lw = bundle.layers[static_cast<size_t>(li)];
        const bool use_cmp = (lw.compress_ratio > 0);
        if (!run_one_layer_step(cfg,
                                bundle,
                                lw,
                                use_cmp ? cos_cmp.data() : cos_swa.data(),
                                use_cmp ? sin_cmp.data() : sin_swa.data(),
                                1,
                                t,
                                fp32_warp_sim,
                                num_threads,
                                &h_tok,
                                &pm_tok,
                                &lst[static_cast<size_t>(li)],
                                &shared,
                                &out->routed_expert_indices[static_cast<size_t>(li)],
                                &out->routed_expert_weights[static_cast<size_t>(li)],
                                /*dry_run_collect_experts=*/nullptr,
                                err)) {
          return false;
        }
      }
      std::copy(h_tok.begin(), h_tok.end(), h_stream.data() + static_cast<size_t>(t) * hc_dim);
      std::copy(pm_tok.begin(), pm_tok.end(), pre_mix.data() + static_cast<size_t>(t) * hc);
    }
  }

  out->hidden_stream_seq = std::move(h_stream);
  out->final_pre_mix = std::move(pre_mix);
  out->final_collapsed.resize(static_cast<size_t>(T) * dim);
  for (int t = 0; t < T; ++t) {
    hc_pre_ref(out->hidden_stream_seq.data() + static_cast<size_t>(t) * hc_dim,
               out->final_pre_mix.data() + static_cast<size_t>(t) * hc,
               hc,
               dim,
               out->final_collapsed.data() + static_cast<size_t>(t) * dim);
  }

  out->window_kv_caches.resize(static_cast<size_t>(L));
  out->compress_kv_caches.resize(static_cast<size_t>(L));
  out->comp_partial_kv_states.resize(static_cast<size_t>(L));
  out->comp_partial_score_states.resize(static_cast<size_t>(L));
  out->indexer_k_caches.resize(static_cast<size_t>(L));
  for (int li = 0; li < L; ++li) {
    const auto& s = lst[static_cast<size_t>(li)];
    const int win_keep = std::min(win, s.win_len_seen);
    out->window_kv_caches[static_cast<size_t>(li)].assign(
        s.window_kv_cache.begin(),
        s.window_kv_cache.begin() + static_cast<ptrdiff_t>(win_keep) * cfg.head_dim);
    const int comp_keep = s.comp_len_seen;
    out->compress_kv_caches[static_cast<size_t>(li)].assign(
        s.compress_kv_cache.begin(),
        s.compress_kv_cache.begin() + static_cast<ptrdiff_t>(comp_keep) * cfg.head_dim);
    out->indexer_k_caches[static_cast<size_t>(li)].assign(
        s.indexer_k_cache.begin(),
        s.indexer_k_cache.begin() + static_cast<ptrdiff_t>(comp_keep) * cfg.index_head_dim);
    out->comp_partial_kv_states[static_cast<size_t>(li)] = s.comp_partial_kv;
    out->comp_partial_score_states[static_cast<size_t>(li)] = s.comp_partial_score;
  }

  const auto t1 = std::chrono::steady_clock::now();
  out->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  out->peak_vram_bytes = 0;
  return true;
}

bool make_synthetic_deepseek_bundle(DeepSeekSyntheticQuantProfile profile,
                                    std::span<const int32_t> token_ids,
                                    std::span<const uint8_t> engram_mask,
                                    uint32_t seed,
                                    DeepSeekBlockBundleHost* out,
                                    std::string* err) {
  if (!out || token_ids.empty()) {
    return fail_msg(err, "make_synthetic_deepseek_bundle: invalid input");
  }
  std::mt19937 rng(seed);
  out->layers.clear();
  out->extra_quant_probes.clear();

  DeepSeekV41Config cfg = DeepSeekV41Config::default_base();
  cfg.vocab_size = 64;
  cfg.hidden_size = 256;
  cfg.moe_intermediate_size = 256;
  cfg.num_hidden_layers = 3;
  cfg.num_attention_heads = 4;
  cfg.head_dim = 256;
  cfg.qk_rope_head_dim = 64;
  cfg.q_lora_rank = 256;
  cfg.o_groups = 4;
  cfg.o_lora_rank = 64;
  cfg.sliding_window = 16;
  cfg.n_routed_experts = 8;
  cfg.num_experts_per_tok = 2;
  cfg.compress_ratios = {0, 0, 2};
  cfg.kv_source_layer_ids = {2};
  cfg.index_source_layer_ids = {2};
  cfg.index_n_heads = 4;
  cfg.index_head_dim = 64;
  cfg.index_topk = 4;
  cfg.candidate_source_layer_id = -1;
  cfg.candidate_topk_blocks = 0;
  cfg.candidate_block_size = 0;
  cfg.hc_mult = 4;
  cfg.engram_layer_ids = {1};
  cfg.engram_num_embeddings = {128};
  cfg.engram_max_ngram_size = 3;
  cfg.engram_n_heads = 2;
  cfg.engram_head_dim = 64;  // cols * head_dim = 4 * 64 = 256 (K-quant/IQ-quant superblock aligned)
  cfg.engram_compressed_vocab_size = 32;
  cfg.gguf_engram_token_map.resize(64);
  for (int i = 0; i < 64; ++i) cfg.gguf_engram_token_map[static_cast<size_t>(i)] = (i % 30) + 1;
  cfg.gguf_engram_multipliers = {131, 257, 521};
  cfg.gguf_engram_primes = {29, 31, 29, 31};
  cfg.gguf_engram_offsets = {0, 32, 64, 96};
  cfg.schema_kind =
      (profile == DeepSeekSyntheticQuantProfile::Mix256gSchemaB) ? GgufSchemaKind::SchemaB_Ple : GgufSchemaKind::SchemaA_Engram;
  if (!cfg.validate(err)) return false;

  out->cfg = cfg;
  out->token_ids.assign(token_ids.begin(), token_ids.end());
  out->engram_mask.assign(token_ids.size(), 1U);
  if (engram_mask.size() == token_ids.size()) {
    out->engram_mask.assign(engram_mask.begin(), engram_mask.end());
  }
  out->source_dir = "synthetic";
  out->header_and_size_pins_verified = false;
  out->shard_digests_verified = false;

  EngramHashSession eg_sess;
  if (!eg_sess.init_from_config(cfg, err)) return false;
  if (!eg_sess.step(out->token_ids.data(), out->engram_mask.data(), out->token_ids.size(), &out->engram_hashes_flat, err)) {
    return false;
  }

  GgmlType emb_type = GgmlType::BF16;
  GgmlType dense_q_type = GgmlType::Q8_0;
  GgmlType q_b_type = GgmlType::Q8_0;
  GgmlType gate_inp_type = GgmlType::BF16;
  GgmlType shexp_gate_type = GgmlType::Q8_0;
  GgmlType shexp_up_type = GgmlType::Q8_0;
  GgmlType shexp_down_type = GgmlType::Q8_0;
  GgmlType exps_gate_type = GgmlType::MXFP4;
  GgmlType exps_up_type = GgmlType::MXFP4;
  GgmlType exps_down_type = GgmlType::MXFP4;
  GgmlType engram_embd_type = GgmlType::Q8_0;
  GgmlType engram_wkv_type = GgmlType::Q8_0;

  if (profile == DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4) {
    out->pack_id = "synthetic_mrfakename_q8_mxfp4";
  } else if (profile == DeepSeekSyntheticQuantProfile::Mix256gSchemaB) {
    out->pack_id = "synthetic_mix256g_schema_b";
    emb_type = GgmlType::Q6_K;
    dense_q_type = GgmlType::Q5_K;
    q_b_type = GgmlType::Q6_K;
    gate_inp_type = GgmlType::F32;
    shexp_gate_type = GgmlType::Q6_K;
    shexp_down_type = GgmlType::Q6_K;
    exps_gate_type = GgmlType::IQ2_S;
    exps_up_type = GgmlType::IQ2_S;
    exps_down_type = GgmlType::IQ3_XXS;
    engram_embd_type = GgmlType::IQ4_NL;
    engram_wkv_type = GgmlType::Q6_K;
  } else {
    out->pack_id = "synthetic_acrogenesis_iq2_xxs";
    exps_gate_type = GgmlType::IQ2_XXS;
    exps_up_type = GgmlType::IQ2_XXS;
    exps_down_type = GgmlType::IQ2_XXS;
  }

  // Build dense token_embd & engram_embd rows covering all synthetic IDs.
  out->token_embd.name = "token_embd.weight";
  out->token_embd.ggml_type = emb_type;
  out->token_embd.row_dim = cfg.hidden_size;
  out->token_embd.row_ids.resize(cfg.vocab_size);
  std::iota(out->token_embd.row_ids.begin(), out->token_embd.row_ids.end(), 0);
  fill_prng_ggml_bytes(rng, emb_type, {cfg.hidden_size, cfg.vocab_size}, 0.12f, &out->token_embd.raw_rows);

  out->engram_embd.name =
      (cfg.schema_kind == GgufSchemaKind::SchemaB_Ple) ? "per_layer_token_embd.weight" : "blk.1.engram_embd.weight";
  out->engram_embd.ggml_type = engram_embd_type;
  out->engram_embd.row_dim = cfg.engram_head_dim;
  out->engram_embd.row_ids.resize(128);
  std::iota(out->engram_embd.row_ids.begin(), out->engram_embd.row_ids.end(), 0);
  fill_prng_ggml_bytes(rng, engram_embd_type, {cfg.engram_head_dim, 128}, 0.12f, &out->engram_embd.raw_rows);

  const int dim = cfg.hidden_size;
  const int hc = cfg.hc_mult;
  const int hc_dim = hc * dim;
  const int mix_hc = (2 + hc) * hc;
  const int group_in = (cfg.num_attention_heads * cfg.head_dim) / cfg.o_groups;

  for (int il = 0; il < 3; ++il) {
    DeepSeekLayerWeightsHost lw;
    lw.layer_idx = il;
    lw.compress_ratio = cfg.compress_ratios[static_cast<size_t>(il)];
    lw.is_kv_source = cfg.is_kv_source_layer(il);
    lw.is_index_source = cfg.is_index_source_layer(il);
    lw.has_engram = cfg.is_engram_layer(il);
    lw.schema_kind = cfg.schema_kind;
    const std::string p = "blk." + std::to_string(il) + ".";

    lw.attn_norm = make_const_f32_tensor(p + "attn_norm.weight", {dim}, 1.0f);
    lw.attn_q_a = make_synthetic_tensor(rng, p + "attn_q_a.weight", dense_q_type, {dim, cfg.q_lora_rank}, 0.08f);
    lw.attn_q_a_norm = make_const_f32_tensor(p + "attn_q_a_norm.weight", {cfg.q_lora_rank}, 1.0f);
    lw.attn_q_b = make_synthetic_tensor(rng, p + "attn_q_b.weight", q_b_type, {cfg.q_lora_rank, cfg.num_attention_heads * cfg.head_dim}, 0.08f);
    lw.attn_kv = make_synthetic_tensor(rng, p + "attn_kv.weight", q_b_type, {dim, cfg.head_dim}, 0.08f);
    lw.attn_kv_a_norm = make_const_f32_tensor(p + "attn_kv_a_norm.weight", {cfg.head_dim}, 1.0f);
    lw.attn_sinks = make_synthetic_tensor(rng, p + "attn_sinks.weight", GgmlType::F32, {cfg.num_attention_heads}, 0.25f);
    lw.attn_output_a = make_synthetic_tensor(rng, p + "attn_output_a.weight", GgmlType::Q8_0, {group_in, cfg.o_lora_rank, cfg.o_groups}, 0.08f);
    lw.attn_output_b = make_synthetic_tensor(rng, p + "attn_output_b.weight", q_b_type, {cfg.o_groups * cfg.o_lora_rank, dim}, 0.08f);

    lw.hc_attn_fn = make_synthetic_tensor(rng, p + "hc_attn_fn.weight", GgmlType::F32, {hc_dim, mix_hc}, 0.05f);
    lw.hc_attn_base = make_synthetic_tensor(rng, p + "hc_attn_base.weight", GgmlType::F32, {mix_hc}, 0.1f);
    lw.hc_attn_scale = make_const_f32_tensor(p + "hc_attn_scale.weight", {3}, 0.5f);
    lw.hc_ffn_fn = make_synthetic_tensor(rng, p + "hc_ffn_fn.weight", GgmlType::F32, {hc_dim, mix_hc}, 0.05f);
    lw.hc_ffn_base = make_synthetic_tensor(rng, p + "hc_ffn_base.weight", GgmlType::F32, {mix_hc}, 0.1f);
    lw.hc_ffn_scale = make_const_f32_tensor(p + "hc_ffn_scale.weight", {3}, 0.5f);

    if (lw.is_kv_source) {
      lw.attn_compressor_norm = make_const_f32_tensor(p + "attn_compressor_norm.weight", {cfg.head_dim}, 1.0f);
      lw.attn_compressor_kv = make_synthetic_tensor(rng, p + "attn_compressor_kv.weight", GgmlType::BF16, {dim, cfg.head_dim}, 0.08f);
      lw.attn_compressor_gate = make_synthetic_tensor(rng, p + "attn_compressor_gate.weight", GgmlType::BF16, {dim, cfg.head_dim}, 0.08f);
      lw.indexer_k_norm = make_const_f32_tensor(p + "indexer.k_norm.weight", {cfg.index_head_dim}, 1.0f);
      lw.indexer_attn_k = make_synthetic_tensor(rng, p + "indexer.attn_k.weight", GgmlType::BF16, {cfg.head_dim, cfg.index_head_dim}, 0.08f);
    }
    if (lw.is_index_source) {
      lw.indexer_attn_q_b = make_synthetic_tensor(rng, p + "indexer.attn_q_b.weight", GgmlType::Q8_0, {cfg.q_lora_rank, cfg.index_n_heads * cfg.index_head_dim}, 0.08f);
      lw.indexer_proj = make_synthetic_tensor(rng, p + "indexer.proj.weight", GgmlType::BF16, {dim, cfg.index_n_heads}, 0.12f);
    }
    if (lw.has_engram) {
      const int eg_in = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim;
      lw.engram_wkv = make_synthetic_tensor(rng, p + "engram_wkv.weight", engram_wkv_type, {eg_in, (hc + 1) * dim}, 0.08f);
      if (cfg.schema_kind == GgufSchemaKind::SchemaB_Ple) {
        lw.engram_gate = make_synthetic_tensor(rng, p + "engram_gate.weight", GgmlType::F32, {dim, hc}, 0.2f);
      } else {
        lw.engram_q = make_synthetic_tensor(rng, p + "engram_q.weight", GgmlType::BF16, {dim, hc}, 0.2f);
        lw.engram_k = make_synthetic_tensor(rng, p + "engram_k.weight", GgmlType::BF16, {dim, hc}, 0.2f);
      }
    }

    lw.ffn_norm = make_const_f32_tensor(p + "ffn_norm.weight", {dim}, 1.0f);
    lw.ffn_gate_inp = make_synthetic_tensor(rng, p + "ffn_gate_inp.weight", gate_inp_type, {dim, cfg.n_routed_experts}, 0.12f);
    lw.ffn_exp_probs_b = make_synthetic_tensor(rng, p + "exp_probs_b.bias", GgmlType::F32, {cfg.n_routed_experts}, 0.05f);
    lw.ffn_gate_shexp = make_synthetic_tensor(rng, p + "ffn_gate_shexp.weight", shexp_gate_type, {dim, cfg.moe_intermediate_size}, 0.08f);
    lw.ffn_up_shexp = make_synthetic_tensor(rng, p + "ffn_up_shexp.weight", shexp_up_type, {dim, cfg.moe_intermediate_size}, 0.08f);
    lw.ffn_down_shexp = make_synthetic_tensor(rng, p + "ffn_down_shexp.weight", shexp_down_type, {cfg.moe_intermediate_size, dim}, 0.08f);

    const GgmlType down_t = (profile == DeepSeekSyntheticQuantProfile::Mix256gSchemaB && il == 2)
                                ? GgmlType::IQ3_S
                                : exps_down_type;
    lw.ffn_gate_exps = make_synthetic_tensor(rng, p + "ffn_gate_exps.weight", exps_gate_type, {dim, cfg.moe_intermediate_size, cfg.n_routed_experts}, 0.08f);
    lw.ffn_up_exps = make_synthetic_tensor(rng, p + "ffn_up_exps.weight", exps_up_type, {dim, cfg.moe_intermediate_size, cfg.n_routed_experts}, 0.08f);
    lw.ffn_down_exps = make_synthetic_tensor(rng, p + "ffn_down_exps.weight", down_t, {cfg.moe_intermediate_size, dim, cfg.n_routed_experts}, 0.08f);
    out->layers.push_back(std::move(lw));
  }

  out->source_weight_manifest_sha256 = sha256_bytes(out->pack_id.data(), out->pack_id.size());
  return true;
}

DeepSeekGate1UnitFixtures make_deepseek_gate1_unit_fixtures(uint32_t seed) {
  std::mt19937 rng(seed);
  DeepSeekGate1UnitFixtures fx;
  const std::vector<GgmlType> types = {
      GgmlType::F32,     GgmlType::F16,    GgmlType::BF16,    GgmlType::Q8_0,
      GgmlType::MXFP4,   GgmlType::IQ4_NL, GgmlType::Q5_K,    GgmlType::Q6_K,
      GgmlType::IQ2_XXS, GgmlType::IQ2_S,  GgmlType::IQ3_XXS, GgmlType::IQ3_S,
  };
  for (GgmlType t : types) {
    DeepSeekLinearQuantFixture lf;
    const GgmlTypeTraits* tr = ggml_type_traits(t);
    lf.type_name = tr ? tr->name : "UNKNOWN";
    lf.ggml_type = t;
    lf.m = 4;
    lf.n = 64;
    lf.k = 512;
    lf.x_f32.resize(static_cast<size_t>(lf.m) * lf.k);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (float& v : lf.x_f32) v = dist(rng);
    lf.weight = make_synthetic_tensor(rng, "unit_" + lf.type_name, t, {lf.k, lf.n}, 0.2f);
    lf.ref_f32.resize(static_cast<size_t>(lf.m) * lf.n);
    lf.warp_sim_f32.resize(static_cast<size_t>(lf.m) * lf.n);
    std::string err;
    cpu_ggml_linear(lf.x_f32.data(), lf.weight, lf.m, false, 1, lf.ref_f32.data(), &err);
    cpu_ggml_linear(lf.x_f32.data(), lf.weight, lf.m, true, 1, lf.warp_sim_f32.data(), &err);
    lf.ref_bf16.resize(lf.ref_f32.size());
    for (size_t i = 0; i < lf.ref_f32.size(); ++i) lf.ref_bf16[i] = f32_to_bf16_rne(lf.ref_f32[i]);
    fx.linear_fixtures.push_back(std::move(lf));
  }

  fx.wo_x_f32.resize(static_cast<size_t>(fx.wo_m) * fx.wo_groups * fx.wo_group_in);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  for (float& v : fx.wo_x_f32) v = dist(rng);
  fx.wo_a_weight = make_synthetic_tensor(rng, "unit_wo_a", GgmlType::Q8_0, {fx.wo_group_in, fx.wo_lora_rank, fx.wo_groups}, 0.2f);
  fx.wo_ref_f32.resize(static_cast<size_t>(fx.wo_m) * fx.wo_groups * fx.wo_lora_rank);
  std::string err;
  cpu_ggml_grouped_wo_a(fx.wo_x_f32.data(), fx.wo_a_weight, fx.wo_m, fx.wo_groups, fx.wo_lora_rank, fx.wo_group_in, false, 1, fx.wo_ref_f32.data(), &err);
  return fx;
}

bool extract_deepseek_real_slice_from_gguf(const std::string& gguf_dir,
                                           const std::string& pins_json_path,
                                           const std::string& pin_key,
                                           const std::vector<int32_t>& layer_indices,
                                           const std::vector<int32_t>& token_ids,
                                           bool verify_touched_shards,
                                           bool include_blk13_iq3s_probe,
                                           DeepSeekBlockBundleHost* out,
                                           std::string* err) {
  if (!out || token_ids.empty() || layer_indices.empty()) {
    return fail_msg(err, "extract_deepseek_real_slice_from_gguf: empty inputs");
  }
  out->layers.clear();
  out->extra_quant_probes.clear();

  GgufPack pack;
  if (!load_gguf_pack(gguf_dir, &pack, err)) return false;

  ExpectedGgufPackPin pin;
  if (!load_expected_pack_pin_from_json(pins_json_path, pin_key, &pin, err)) return false;

  if (pack.tensors.size() != pin.expected_tensor_count ||
      pack.shards.size() != pin.shards.size() ||
      pack.config.schema_kind != pin.expected_schema ||
      pack.config.variant != pin.expected_variant) {
    return fail_msg(err, "GGUF pack metadata/schema/tensor count does not match pin '" + pin_key + "'");
  }
  for (size_t s = 0; s < pack.shards.size(); ++s) {
    if (pack.shards[s].file_bytes != pin.shards[s].bytes) {
      return fail_msg(err, "GGUF shard byte size mismatch on " + pack.shards[s].path);
    }
  }

  out->pack_id = pin.pack_id;
  out->source_dir = gguf_dir;
  out->source_weight_manifest_sha256 = pack.weight_manifest_sha256;
  out->header_and_size_pins_verified = true;
  out->shard_digests_verified = false;
  out->cfg = pack.config;
  out->token_ids = token_ids;
  out->engram_mask.assign(token_ids.size(), 1U);
  if (token_ids.size() >= 2) out->engram_mask[1] = 0U;

  // Record touched shards to verify SHA-256 honestly if requested.
  std::set<size_t> touched_shards;
  const auto mark_touched = [&](const std::string& tname) {
    if (const GgufTensorInfo* ti = pack.find_tensor(tname)) touched_shards.insert(ti->shard_index);
  };

  EngramHashSession eg_sess;
  if (!eg_sess.init_from_config(pack.config, err)) return false;
  if (!eg_sess.step(out->token_ids.data(), out->engram_mask.data(), out->token_ids.size(), &out->engram_hashes_flat, err)) {
    return false;
  }

  std::set<int64_t> uniq_tok(token_ids.begin(), token_ids.end());
  std::vector<int64_t> sorted_tok(uniq_tok.begin(), uniq_tok.end());
  mark_touched("token_embd.weight");
  if (!read_sparse_rows_from_gguf(pack, "token_embd.weight", sorted_tok, &out->token_embd, err)) return false;

  const bool any_engram = std::any_of(layer_indices.begin(), layer_indices.end(), [&](int32_t il) {
    return pack.config.is_engram_layer(il);
  });
  if (any_engram) {
    const int eg_slot = 0;  // layer 1 is slot 0
    const int num_eg_slots = std::max(1, static_cast<int>(pack.config.engram_layer_ids.size()));
    const int cols = (pack.config.engram_max_ngram_size - 1) * pack.config.engram_n_heads;
    std::set<int64_t> uniq_eg;
    for (size_t t = 0; t < token_ids.size(); ++t) {
      if (out->engram_mask[t] == 0U) continue;
      for (int c = 0; c < cols; ++c) {
        const int64_t hid = out->engram_hashes_flat[(t * static_cast<size_t>(num_eg_slots) + eg_slot) * cols + c];
        if (hid >= 0) uniq_eg.insert(hid);
      }
    }
    std::vector<int64_t> sorted_eg(uniq_eg.begin(), uniq_eg.end());
    const std::string eg_name = (pack.config.schema_kind == GgufSchemaKind::SchemaB_Ple)
                                    ? "per_layer_token_embd.weight"
                                    : ("blk." + std::to_string(pack.config.engram_layer_ids[0]) + ".engram_embd.weight");
    mark_touched(eg_name);
    if (!read_sparse_rows_from_gguf(pack, eg_name, sorted_eg, &out->engram_embd, err)) return false;
  }

  // Prepare progressive host state across requested layers to discover exact activated routed experts.
  const int T = static_cast<int>(token_ids.size());
  const int dim = pack.config.hidden_size;
  const int hc = pack.config.hc_mult;
  const int hc_dim = hc * dim;
  const int rope_dim = pack.config.qk_rope_head_dim;
  const int rope_len = std::max(T + 8, 64);
  std::vector<float> cos_swa, sin_swa, cos_cmp, sin_cmp;
  yarn_rope_freqs_ref(rope_dim, rope_len, 0, pack.config.yarn.theta, pack.config.yarn.factor,
                      pack.config.yarn.beta_fast, pack.config.yarn.beta_slow, &cos_swa, &sin_swa);
  yarn_rope_freqs_ref(rope_dim, rope_len, static_cast<int>(pack.config.yarn.original_max_position_embeddings),
                      pack.config.compress_rope_theta, pack.config.yarn.factor, pack.config.yarn.beta_fast,
                      pack.config.yarn.beta_slow, &cos_cmp, &sin_cmp);

  std::vector<float> h_stream(static_cast<size_t>(T) * hc_dim, 0.0f);
  std::vector<float> emb_row(static_cast<size_t>(dim));
  for (int t = 0; t < T; ++t) {
    if (!out->token_embd.dequantize_row_by_id(token_ids[static_cast<size_t>(t)], emb_row.data(), err)) return false;
    for (int c = 0; c < hc; ++c) {
      std::copy(emb_row.begin(), emb_row.end(), h_stream.data() + (static_cast<size_t>(t) * hc + c) * dim);
    }
  }
  std::vector<float> pre_mix(static_cast<size_t>(T) * hc, 0.0f);
  for (int t = 0; t < T; ++t) pre_mix[static_cast<size_t>(t) * hc] = 1.0f;
  CpuSharedAttnState shared;

  for (int32_t il : layer_indices) {
    DeepSeekLayerWeightsHost lw;
    lw.layer_idx = il;
    lw.compress_ratio = pack.config.compress_ratios.at(static_cast<size_t>(il));
    lw.is_kv_source = pack.config.is_kv_source_layer(il);
    lw.is_index_source = pack.config.is_index_source_layer(il);
    lw.has_engram = pack.config.is_engram_layer(il);
    lw.schema_kind = pack.config.schema_kind;
    const std::string p = "blk." + std::to_string(il) + ".";

    const auto load_req = [&](const std::string& sfx, DeepSeekTensorSlice* dst) -> bool {
      const std::string name = p + sfx;
      mark_touched(name);
      return read_tensor_full(pack, name, dst, err);
    };

    if (!load_req("attn_norm.weight", &lw.attn_norm) ||
        !load_req("attn_q_a.weight", &lw.attn_q_a) ||
        !load_req("attn_q_a_norm.weight", &lw.attn_q_a_norm) ||
        !load_req("attn_q_b.weight", &lw.attn_q_b) ||
        !load_req("attn_kv.weight", &lw.attn_kv) ||
        !load_req("attn_kv_a_norm.weight", &lw.attn_kv_a_norm) ||
        !load_req("attn_sinks.weight", &lw.attn_sinks) ||
        !load_req("attn_output_a.weight", &lw.attn_output_a) ||
        !load_req("attn_output_b.weight", &lw.attn_output_b) ||
        !load_req("hc_attn_fn.weight", &lw.hc_attn_fn) ||
        !load_req("hc_attn_base.weight", &lw.hc_attn_base) ||
        !load_req("hc_attn_scale.weight", &lw.hc_attn_scale) ||
        !load_req("hc_ffn_fn.weight", &lw.hc_ffn_fn) ||
        !load_req("hc_ffn_base.weight", &lw.hc_ffn_base) ||
        !load_req("hc_ffn_scale.weight", &lw.hc_ffn_scale) ||
        !load_req("ffn_norm.weight", &lw.ffn_norm) ||
        !load_req("ffn_gate_inp.weight", &lw.ffn_gate_inp) ||
        !load_req("exp_probs_b.bias", &lw.ffn_exp_probs_b) ||
        !load_req("ffn_gate_shexp.weight", &lw.ffn_gate_shexp) ||
        !load_req("ffn_up_shexp.weight", &lw.ffn_up_shexp) ||
        !load_req("ffn_down_shexp.weight", &lw.ffn_down_shexp)) {
      return false;
    }

    if (lw.is_kv_source) {
      if (!load_req("attn_compressor_norm.weight", &lw.attn_compressor_norm) ||
          !load_req("attn_compressor_kv.weight", &lw.attn_compressor_kv) ||
          (lw.compress_ratio > 1 && !load_req("attn_compressor_gate.weight", &lw.attn_compressor_gate)) ||
          !load_req("indexer.k_norm.weight", &lw.indexer_k_norm) ||
          !load_req("indexer.attn_k.weight", &lw.indexer_attn_k)) {
        return false;
      }
    }
    if (lw.is_index_source) {
      if (!load_req("indexer.attn_q_b.weight", &lw.indexer_attn_q_b) ||
          !load_req("indexer.proj.weight", &lw.indexer_proj)) {
        return false;
      }
    }
    if (lw.has_engram) {
      if (lw.schema_kind == GgufSchemaKind::SchemaB_Ple) {
        if (!load_req("engram_kv.weight", &lw.engram_wkv) ||
            !load_req("engram_gate.weight", &lw.engram_gate)) {
          return false;
        }
      } else {
        if (!load_req("engram_wkv.weight", &lw.engram_wkv) ||
            !load_req("engram_q.weight", &lw.engram_q) ||
            !load_req("engram_k.weight", &lw.engram_k)) {
          return false;
        }
      }
    }

    // Dry-run pre-MoE + router on CPU to discover the exact sorted unique activated experts for
    // this layer's incoming residual stream (keeps slice packs <= 4 GiB total while testing real
    // full-router selection and exact un-modified routed expert blocks).
    CpuLayerState layer_state;
    layer_state.window_kv_cache.assign(static_cast<size_t>(pack.config.sliding_window) * pack.config.head_dim, 0.0f);
    if (lw.compress_ratio > 0 && lw.is_kv_source) {
      const int max_comp = std::max(1, T / lw.compress_ratio + 2);
      layer_state.compress_kv_cache.assign(static_cast<size_t>(max_comp) * pack.config.head_dim, 0.0f);
      layer_state.comp_partial_kv.assign(static_cast<size_t>(lw.compress_ratio) * pack.config.head_dim, 0.0f);
      layer_state.comp_partial_score.assign(
          static_cast<size_t>(lw.compress_ratio) * pack.config.head_dim, -std::numeric_limits<float>::infinity());
      layer_state.indexer_k_cache.assign(static_cast<size_t>(max_comp) * pack.config.index_head_dim, 0.0f);
    }

    const bool use_cmp = (lw.compress_ratio > 0);
    std::set<int32_t> active_exp_set;
    {
      std::vector<float> h_dry = h_stream;
      std::vector<float> pm_dry = pre_mix;
      CpuLayerState lst_dry = layer_state;
      CpuSharedAttnState shared_dry = shared;
      std::vector<int32_t> tmp_idx;
      std::vector<float> tmp_w;
      if (!run_one_layer_step(pack.config,
                              *out,
                              lw,
                              use_cmp ? cos_cmp.data() : cos_swa.data(),
                              use_cmp ? sin_cmp.data() : sin_swa.data(),
                              T,
                              0,
                              /*fp32_warp_sim=*/false,
                              /*num_threads=*/0,
                              &h_dry,
                              &pm_dry,
                              &lst_dry,
                              &shared_dry,
                              &tmp_idx,
                              &tmp_w,
                              &active_exp_set,
                              err)) {
        return false;
      }
    }

    lw.sparse_expert_ids.assign(active_exp_set.begin(), active_exp_set.end());
    const std::string g_name = p + "ffn_gate_exps.weight";
    const std::string u_name = p + "ffn_up_exps.weight";
    const std::string d_name = p + "ffn_down_exps.weight";
    mark_touched(g_name);
    mark_touched(u_name);
    mark_touched(d_name);
    if (!read_sparse_experts_from_gguf(pack, g_name, lw.sparse_expert_ids, &lw.ffn_gate_exps, err) ||
        !read_sparse_experts_from_gguf(pack, u_name, lw.sparse_expert_ids, &lw.ffn_up_exps, err) ||
        !read_sparse_experts_from_gguf(pack, d_name, lw.sparse_expert_ids, &lw.ffn_down_exps, err)) {
      return false;
    }

    // Advance stream and shared state through the complete layer so subsequent layers route accurately.
    {
      std::vector<int32_t> tmp_idx;
      std::vector<float> tmp_w;
      if (!run_one_layer_step(pack.config,
                              *out,
                              lw,
                              use_cmp ? cos_cmp.data() : cos_swa.data(),
                              use_cmp ? sin_cmp.data() : sin_swa.data(),
                              T,
                              0,
                              /*fp32_warp_sim=*/false,
                              /*num_threads=*/0,
                              &h_stream,
                              &pre_mix,
                              &layer_state,
                              &shared,
                              &tmp_idx,
                              &tmp_w,
                              /*dry_run_collect_experts=*/nullptr,
                              err)) {
        return false;
      }
    }

    out->layers.push_back(std::move(lw));
  }

  if (include_blk13_iq3s_probe) {
    const std::string probe_name = "blk.13.ffn_down_exps.weight";
    if (const GgufTensorInfo* ti = pack.find_tensor(probe_name)) {
      mark_touched(probe_name);
      DeepSeekTensorSlice probe;
      if (!read_sparse_experts_from_gguf(pack, probe_name, {0}, &probe, err)) return false;
      out->extra_quant_probes.push_back(std::move(probe));
    }
  }

  if (verify_touched_shards) {
    for (size_t s : touched_shards) {
      std::string hex;
      if (!sha256_file(pack.shards[s].path, &hex, err)) return false;
      if (hex != pin.shards[s].sha256) {
        return fail_msg(err, "SHA-256 mismatch on touched GGUF shard " + pack.shards[s].path);
      }
    }
    out->shard_digests_verified = true;
  }
  return true;
}

bool write_deepseek_slice_file_atomic(const DeepSeekBlockBundleHost& bundle,
                                      const std::string& path,
                                      std::string* out_sha256,
                                      std::string* err) {
  std::vector<uint8_t> blob;
  nlohmann::ordered_json meta;
  meta["pack_id"] = bundle.pack_id;
  meta["source_dir"] = bundle.source_dir;
  meta["source_weight_manifest_sha256"] = bundle.source_weight_manifest_sha256;
  meta["header_and_size_pins_verified"] = bundle.header_and_size_pins_verified;
  meta["shard_digests_verified"] = bundle.shard_digests_verified;
  meta["token_ids"] = bundle.token_ids;
  meta["engram_mask"] = bundle.engram_mask;
  meta["engram_hashes_flat"] = bundle.engram_hashes_flat;

  nlohmann::ordered_json jcfg;
  jcfg["architecture"] = bundle.cfg.architecture;
  jcfg["schema_kind"] = static_cast<int>(bundle.cfg.schema_kind);
  jcfg["variant"] = static_cast<int>(bundle.cfg.variant);
  jcfg["vocab_size"] = bundle.cfg.vocab_size;
  jcfg["hidden_size"] = bundle.cfg.hidden_size;
  jcfg["moe_intermediate_size"] = bundle.cfg.moe_intermediate_size;
  jcfg["num_hidden_layers"] = bundle.cfg.num_hidden_layers;
  jcfg["num_attention_heads"] = bundle.cfg.num_attention_heads;
  jcfg["head_dim"] = bundle.cfg.head_dim;
  jcfg["qk_rope_head_dim"] = bundle.cfg.qk_rope_head_dim;
  jcfg["q_lora_rank"] = bundle.cfg.q_lora_rank;
  jcfg["o_lora_rank"] = bundle.cfg.o_lora_rank;
  jcfg["o_groups"] = bundle.cfg.o_groups;
  jcfg["swiglu_limit"] = bundle.cfg.swiglu_limit;
  jcfg["rms_norm_eps"] = bundle.cfg.rms_norm_eps;
  jcfg["n_routed_experts"] = bundle.cfg.n_routed_experts;
  jcfg["num_experts_per_tok"] = bundle.cfg.num_experts_per_tok;
  jcfg["norm_topk_prob"] = bundle.cfg.norm_topk_prob;
  jcfg["routed_scaling_factor"] = bundle.cfg.routed_scaling_factor;
  jcfg["sliding_window"] = bundle.cfg.sliding_window;
  jcfg["compress_rope_theta"] = bundle.cfg.compress_rope_theta;
  jcfg["yarn_theta"] = bundle.cfg.yarn.theta;
  jcfg["yarn_factor"] = bundle.cfg.yarn.factor;
  jcfg["yarn_beta_fast"] = bundle.cfg.yarn.beta_fast;
  jcfg["yarn_beta_slow"] = bundle.cfg.yarn.beta_slow;
  jcfg["yarn_orig_ctx"] = bundle.cfg.yarn.original_max_position_embeddings;
  jcfg["compress_ratios"] = bundle.cfg.compress_ratios;
  jcfg["kv_source_layer_ids"] = bundle.cfg.kv_source_layer_ids;
  jcfg["index_source_layer_ids"] = bundle.cfg.index_source_layer_ids;
  jcfg["index_n_heads"] = bundle.cfg.index_n_heads;
  jcfg["index_head_dim"] = bundle.cfg.index_head_dim;
  jcfg["index_topk"] = bundle.cfg.index_topk;
  jcfg["candidate_source_layer_id"] = bundle.cfg.candidate_source_layer_id;
  jcfg["candidate_topk_blocks"] = bundle.cfg.candidate_topk_blocks;
  jcfg["candidate_block_size"] = bundle.cfg.candidate_block_size;
  jcfg["hc_mult"] = bundle.cfg.hc_mult;
  jcfg["hc_sinkhorn_iters"] = bundle.cfg.hc_sinkhorn_iters;
  jcfg["hc_eps"] = bundle.cfg.hc_eps;
  jcfg["engram_layer_ids"] = bundle.cfg.engram_layer_ids;
  jcfg["engram_num_embeddings"] = bundle.cfg.engram_num_embeddings;
  jcfg["engram_max_ngram_size"] = bundle.cfg.engram_max_ngram_size;
  jcfg["engram_n_heads"] = bundle.cfg.engram_n_heads;
  jcfg["engram_head_dim"] = bundle.cfg.engram_head_dim;
  meta["cfg"] = std::move(jcfg);

  const auto save_sparse = [&](const DeepSeekSparseTableSlice& s) {
    nlohmann::ordered_json js;
    js["name"] = s.name;
    js["type"] = static_cast<uint32_t>(s.ggml_type);
    js["row_dim"] = s.row_dim;
    js["row_ids"] = s.row_ids;
    js["offset"] = blob.size();
    js["size"] = s.raw_rows.size();
    blob.insert(blob.end(), s.raw_rows.begin(), s.raw_rows.end());
    return js;
  };
  meta["token_embd"] = save_sparse(bundle.token_embd);
  meta["engram_embd"] = save_sparse(bundle.engram_embd);

  nlohmann::ordered_json jlayers = nlohmann::ordered_json::array();
  for (const auto& l : bundle.layers) {
    nlohmann::ordered_json jl;
    jl["layer_idx"] = l.layer_idx;
    jl["compress_ratio"] = l.compress_ratio;
    jl["is_kv_source"] = l.is_kv_source;
    jl["is_index_source"] = l.is_index_source;
    jl["has_engram"] = l.has_engram;
    jl["schema_kind"] = static_cast<int>(l.schema_kind);
    jl["sparse_expert_ids"] = l.sparse_expert_ids;
    nlohmann::ordered_json jt;
    jt["attn_norm"] = append_tensor_json(l.attn_norm, &blob);
    jt["attn_q_a"] = append_tensor_json(l.attn_q_a, &blob);
    jt["attn_q_a_norm"] = append_tensor_json(l.attn_q_a_norm, &blob);
    jt["attn_q_b"] = append_tensor_json(l.attn_q_b, &blob);
    jt["attn_kv"] = append_tensor_json(l.attn_kv, &blob);
    jt["attn_kv_a_norm"] = append_tensor_json(l.attn_kv_a_norm, &blob);
    jt["attn_sinks"] = append_tensor_json(l.attn_sinks, &blob);
    jt["attn_output_a"] = append_tensor_json(l.attn_output_a, &blob);
    jt["attn_output_b"] = append_tensor_json(l.attn_output_b, &blob);
    jt["hc_attn_fn"] = append_tensor_json(l.hc_attn_fn, &blob);
    jt["hc_attn_base"] = append_tensor_json(l.hc_attn_base, &blob);
    jt["hc_attn_scale"] = append_tensor_json(l.hc_attn_scale, &blob);
    jt["hc_ffn_fn"] = append_tensor_json(l.hc_ffn_fn, &blob);
    jt["hc_ffn_base"] = append_tensor_json(l.hc_ffn_base, &blob);
    jt["hc_ffn_scale"] = append_tensor_json(l.hc_ffn_scale, &blob);
    if (l.is_kv_source) {
      jt["attn_compressor_norm"] = append_tensor_json(l.attn_compressor_norm, &blob);
      jt["attn_compressor_kv"] = append_tensor_json(l.attn_compressor_kv, &blob);
      jt["attn_compressor_gate"] = append_tensor_json(l.attn_compressor_gate, &blob);
      jt["indexer_k_norm"] = append_tensor_json(l.indexer_k_norm, &blob);
      jt["indexer_attn_k"] = append_tensor_json(l.indexer_attn_k, &blob);
    }
    if (l.is_index_source) {
      jt["indexer_attn_q_b"] = append_tensor_json(l.indexer_attn_q_b, &blob);
      jt["indexer_proj"] = append_tensor_json(l.indexer_proj, &blob);
    }
    if (l.has_engram) {
      jt["engram_wkv"] = append_tensor_json(l.engram_wkv, &blob);
      if (l.schema_kind == GgufSchemaKind::SchemaB_Ple) {
        jt["engram_gate"] = append_tensor_json(l.engram_gate, &blob);
      } else {
        jt["engram_q"] = append_tensor_json(l.engram_q, &blob);
        jt["engram_k"] = append_tensor_json(l.engram_k, &blob);
      }
    }
    jt["ffn_norm"] = append_tensor_json(l.ffn_norm, &blob);
    jt["ffn_gate_inp"] = append_tensor_json(l.ffn_gate_inp, &blob);
    jt["ffn_exp_probs_b"] = append_tensor_json(l.ffn_exp_probs_b, &blob);
    jt["ffn_gate_shexp"] = append_tensor_json(l.ffn_gate_shexp, &blob);
    jt["ffn_up_shexp"] = append_tensor_json(l.ffn_up_shexp, &blob);
    jt["ffn_down_shexp"] = append_tensor_json(l.ffn_down_shexp, &blob);
    jt["ffn_gate_exps"] = append_tensor_json(l.ffn_gate_exps, &blob);
    jt["ffn_up_exps"] = append_tensor_json(l.ffn_up_exps, &blob);
    jt["ffn_down_exps"] = append_tensor_json(l.ffn_down_exps, &blob);
    jl["tensors"] = std::move(jt);
    jlayers.push_back(std::move(jl));
  }
  meta["layers"] = std::move(jlayers);

  nlohmann::ordered_json jprobes = nlohmann::ordered_json::array();
  for (const auto& pr : bundle.extra_quant_probes) jprobes.push_back(append_tensor_json(pr, &blob));
  meta["extra_quant_probes"] = std::move(jprobes);

  const std::string meta_str = meta.dump();
  const uint64_t meta_len = meta_str.size();

  const std::filesystem::path target(path);
  if (!target.parent_path().empty()) {
    std::error_code ec;
    std::filesystem::create_directories(target.parent_path(), ec);
  }
  const std::string tmp_path = path + ".tmp";
  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return fail_msg(err, "failed to create temp slice file: " + tmp_path);

  IncrementalSha256 hasher;
  const auto write_chunk = [&](const void* ptr, size_t n) -> bool {
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    hasher.update(p, n);
    size_t off = 0;
    while (off < n) {
      const ssize_t w = ::write(fd, p + off, n - off);
      if (w < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      off += static_cast<size_t>(w);
    }
    return true;
  };

  uint8_t header[24];
  std::memcpy(header, kSliceMagic, 12);
  std::memcpy(header + 12, &kSliceFormatVersion, 4);
  std::memcpy(header + 16, &meta_len, 8);
  bool ok = write_chunk(header, sizeof(header)) &&
            write_chunk(meta_str.data(), meta_str.size()) &&
            (blob.empty() || write_chunk(blob.data(), blob.size()));
  if (ok) (void)::fsync(fd);
  ::close(fd);
  if (!ok) {
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    return fail_msg(err, "write failed for DS41SLICEv1 temp file: " + tmp_path);
  }
  std::error_code ec;
  std::filesystem::rename(tmp_path, target, ec);
  if (ec) {
    std::filesystem::remove(tmp_path, ec);
    return fail_msg(err, "atomic rename failed for DS41SLICEv1: " + path);
  }
  if (out_sha256) *out_sha256 = hasher.finish();
  return true;
}

bool read_deepseek_slice_file_verified(const std::string& path,
                                       const std::string& expected_sha256,
                                       DeepSeekBlockBundleHost* out,
                                       std::string* err) {
  if (!out) return fail_msg(err, "read_deepseek_slice_file_verified: null output");
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return fail_msg(err, "cannot open DS41SLICEv1 file: " + path);

  IncrementalSha256 hasher;
  const auto read_exact = [&](void* dst, size_t n) -> bool {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t off = 0;
    while (off < n) {
      const ssize_t r = ::read(fd, p + off, n - off);
      if (r < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (r == 0) return false;
      hasher.update(p + off, static_cast<size_t>(r));
      off += static_cast<size_t>(r);
    }
    return true;
  };

  uint8_t header[24];
  if (!read_exact(header, sizeof(header))) {
    ::close(fd);
    return fail_msg(err, "truncated DS41SLICEv1 header: " + path);
  }
  if (std::memcmp(header, kSliceMagic, 12) != 0) {
    ::close(fd);
    return fail_msg(err, "bad DS41SLICEv1 magic: " + path);
  }
  uint32_t ver = 0;
  uint64_t meta_len = 0;
  std::memcpy(&ver, header + 12, 4);
  std::memcpy(&meta_len, header + 16, 8);
  if (ver != kSliceFormatVersion || meta_len == 0 || meta_len > (64ULL << 20)) {
    ::close(fd);
    return fail_msg(err, "unsupported DS41SLICEv1 version/meta_len");
  }
  std::string meta_str(static_cast<size_t>(meta_len), '\0');
  if (!read_exact(meta_str.data(), static_cast<size_t>(meta_len))) {
    ::close(fd);
    return fail_msg(err, "truncated DS41SLICEv1 metadata");
  }

  std::vector<uint8_t> blob;
  std::array<uint8_t, 65536> buf{};
  while (true) {
    const ssize_t r = ::read(fd, buf.data(), buf.size());
    if (r < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return fail_msg(err, "read error in DS41SLICEv1 body");
    }
    if (r == 0) break;
    hasher.update(buf.data(), static_cast<size_t>(r));
    blob.insert(blob.end(), buf.data(), buf.data() + r);
  }
  ::close(fd);

  const std::string got_sha = hasher.finish();
  if (!expected_sha256.empty()) {
    if (!is_valid_sha256_hex(expected_sha256)) {
      return fail_msg(err, "invalid expected SHA-256 digest for " + path);
    }
    if (got_sha != expected_sha256) {
      return fail_msg(err, "DS41SLICEv1 SHA-256 mismatch on " + path + ": got " + got_sha);
    }
  }

  try {
    const auto meta = nlohmann::json::parse(meta_str);
    out->pack_id = meta.at("pack_id").get<std::string>();
    out->source_dir = meta.value("source_dir", "");
    out->source_weight_manifest_sha256 = meta.value("source_weight_manifest_sha256", "");
    out->header_and_size_pins_verified = meta.value("header_and_size_pins_verified", false);
    out->shard_digests_verified = meta.value("shard_digests_verified", false);
    out->token_ids = meta.at("token_ids").get<std::vector<int32_t>>();
    out->engram_mask = meta.at("engram_mask").get<std::vector<uint8_t>>();
    out->engram_hashes_flat = meta.at("engram_hashes_flat").get<std::vector<int64_t>>();

    const auto& jcfg = meta.at("cfg");
    DeepSeekV41Config cfg = DeepSeekV41Config::default_base();
    cfg.architecture = jcfg.at("architecture").get<std::string>();
    cfg.schema_kind = static_cast<GgufSchemaKind>(jcfg.at("schema_kind").get<int>());
    cfg.variant = static_cast<DeepSeekVariant>(jcfg.at("variant").get<int>());
    cfg.vocab_size = jcfg.at("vocab_size").get<int32_t>();
    cfg.hidden_size = jcfg.at("hidden_size").get<int32_t>();
    cfg.moe_intermediate_size = jcfg.at("moe_intermediate_size").get<int32_t>();
    cfg.num_hidden_layers = jcfg.at("num_hidden_layers").get<int32_t>();
    cfg.num_attention_heads = jcfg.at("num_attention_heads").get<int32_t>();
    cfg.head_dim = jcfg.at("head_dim").get<int32_t>();
    cfg.qk_rope_head_dim = jcfg.at("qk_rope_head_dim").get<int32_t>();
    cfg.q_lora_rank = jcfg.at("q_lora_rank").get<int32_t>();
    cfg.o_lora_rank = jcfg.at("o_lora_rank").get<int32_t>();
    cfg.o_groups = jcfg.at("o_groups").get<int32_t>();
    cfg.swiglu_limit = jcfg.at("swiglu_limit").get<float>();
    cfg.rms_norm_eps = jcfg.at("rms_norm_eps").get<double>();
    cfg.n_routed_experts = jcfg.at("n_routed_experts").get<int32_t>();
    cfg.num_experts_per_tok = jcfg.at("num_experts_per_tok").get<int32_t>();
    cfg.norm_topk_prob = jcfg.at("norm_topk_prob").get<bool>();
    cfg.routed_scaling_factor = jcfg.at("routed_scaling_factor").get<float>();
    cfg.sliding_window = jcfg.at("sliding_window").get<int32_t>();
    cfg.compress_rope_theta = jcfg.at("compress_rope_theta").get<float>();
    cfg.yarn.theta = jcfg.at("yarn_theta").get<float>();
    cfg.yarn.factor = jcfg.at("yarn_factor").get<float>();
    cfg.yarn.beta_fast = jcfg.at("yarn_beta_fast").get<float>();
    cfg.yarn.beta_slow = jcfg.at("yarn_beta_slow").get<float>();
    cfg.yarn.original_max_position_embeddings = jcfg.at("yarn_orig_ctx").get<uint32_t>();
    cfg.compress_ratios = jcfg.at("compress_ratios").get<std::vector<int32_t>>();
    cfg.kv_source_layer_ids = jcfg.at("kv_source_layer_ids").get<std::vector<int32_t>>();
    cfg.index_source_layer_ids = jcfg.at("index_source_layer_ids").get<std::vector<int32_t>>();
    cfg.index_n_heads = jcfg.at("index_n_heads").get<int32_t>();
    cfg.index_head_dim = jcfg.at("index_head_dim").get<int32_t>();
    cfg.index_topk = jcfg.at("index_topk").get<int32_t>();
    cfg.candidate_source_layer_id = jcfg.at("candidate_source_layer_id").get<int32_t>();
    cfg.candidate_topk_blocks = jcfg.at("candidate_topk_blocks").get<int32_t>();
    cfg.candidate_block_size = jcfg.at("candidate_block_size").get<int32_t>();
    cfg.hc_mult = jcfg.at("hc_mult").get<int32_t>();
    cfg.hc_sinkhorn_iters = jcfg.at("hc_sinkhorn_iters").get<int32_t>();
    cfg.hc_eps = jcfg.at("hc_eps").get<float>();
    cfg.engram_layer_ids = jcfg.at("engram_layer_ids").get<std::vector<int32_t>>();
    cfg.engram_num_embeddings = jcfg.at("engram_num_embeddings").get<std::vector<uint64_t>>();
    cfg.engram_max_ngram_size = jcfg.at("engram_max_ngram_size").get<int32_t>();
    cfg.engram_n_heads = jcfg.at("engram_n_heads").get<int32_t>();
    cfg.engram_head_dim = jcfg.at("engram_head_dim").get<int32_t>();
    out->cfg = std::move(cfg);

    const auto load_sparse = [&](const nlohmann::json& js, DeepSeekSparseTableSlice* dst) -> bool {
      dst->name = js.value("name", "");
      dst->ggml_type = static_cast<GgmlType>(js.at("type").get<uint32_t>());
      dst->row_dim = js.at("row_dim").get<int64_t>();
      dst->row_ids = js.at("row_ids").get<std::vector<int64_t>>();
      const uint64_t off = js.at("offset").get<uint64_t>();
      const uint64_t sz = js.at("size").get<uint64_t>();
      if (off > blob.size() || sz > blob.size() - off) return fail_msg(err, "sparse table slice OOB");
      dst->raw_rows.assign(blob.begin() + static_cast<ptrdiff_t>(off),
                           blob.begin() + static_cast<ptrdiff_t>(off + sz));
      return true;
    };
    if (!load_sparse(meta.at("token_embd"), &out->token_embd) ||
        !load_sparse(meta.at("engram_embd"), &out->engram_embd)) {
      return false;
    }

    out->layers.clear();
    for (const auto& jl : meta.at("layers")) {
      DeepSeekLayerWeightsHost l;
      l.layer_idx = jl.at("layer_idx").get<int32_t>();
      l.compress_ratio = jl.at("compress_ratio").get<int32_t>();
      l.is_kv_source = jl.at("is_kv_source").get<bool>();
      l.is_index_source = jl.at("is_index_source").get<bool>();
      l.has_engram = jl.at("has_engram").get<bool>();
      l.schema_kind = static_cast<GgufSchemaKind>(jl.at("schema_kind").get<int>());
      l.sparse_expert_ids = jl.at("sparse_expert_ids").get<std::vector<int32_t>>();
      const auto& jt = jl.at("tensors");
      if (!read_tensor_from_blob(jt.at("attn_norm"), blob, &l.attn_norm, err) ||
          !read_tensor_from_blob(jt.at("attn_q_a"), blob, &l.attn_q_a, err) ||
          !read_tensor_from_blob(jt.at("attn_q_a_norm"), blob, &l.attn_q_a_norm, err) ||
          !read_tensor_from_blob(jt.at("attn_q_b"), blob, &l.attn_q_b, err) ||
          !read_tensor_from_blob(jt.at("attn_kv"), blob, &l.attn_kv, err) ||
          !read_tensor_from_blob(jt.at("attn_kv_a_norm"), blob, &l.attn_kv_a_norm, err) ||
          !read_tensor_from_blob(jt.at("attn_sinks"), blob, &l.attn_sinks, err) ||
          !read_tensor_from_blob(jt.at("attn_output_a"), blob, &l.attn_output_a, err) ||
          !read_tensor_from_blob(jt.at("attn_output_b"), blob, &l.attn_output_b, err) ||
          !read_tensor_from_blob(jt.at("hc_attn_fn"), blob, &l.hc_attn_fn, err) ||
          !read_tensor_from_blob(jt.at("hc_attn_base"), blob, &l.hc_attn_base, err) ||
          !read_tensor_from_blob(jt.at("hc_attn_scale"), blob, &l.hc_attn_scale, err) ||
          !read_tensor_from_blob(jt.at("hc_ffn_fn"), blob, &l.hc_ffn_fn, err) ||
          !read_tensor_from_blob(jt.at("hc_ffn_base"), blob, &l.hc_ffn_base, err) ||
          !read_tensor_from_blob(jt.at("hc_ffn_scale"), blob, &l.hc_ffn_scale, err) ||
          !read_tensor_from_blob(jt.at("ffn_norm"), blob, &l.ffn_norm, err) ||
          !read_tensor_from_blob(jt.at("ffn_gate_inp"), blob, &l.ffn_gate_inp, err) ||
          !read_tensor_from_blob(jt.at("ffn_exp_probs_b"), blob, &l.ffn_exp_probs_b, err) ||
          !read_tensor_from_blob(jt.at("ffn_gate_shexp"), blob, &l.ffn_gate_shexp, err) ||
          !read_tensor_from_blob(jt.at("ffn_up_shexp"), blob, &l.ffn_up_shexp, err) ||
          !read_tensor_from_blob(jt.at("ffn_down_shexp"), blob, &l.ffn_down_shexp, err) ||
          !read_tensor_from_blob(jt.at("ffn_gate_exps"), blob, &l.ffn_gate_exps, err) ||
          !read_tensor_from_blob(jt.at("ffn_up_exps"), blob, &l.ffn_up_exps, err) ||
          !read_tensor_from_blob(jt.at("ffn_down_exps"), blob, &l.ffn_down_exps, err)) {
        return false;
      }
      if (l.is_kv_source) {
        if (!read_tensor_from_blob(jt.at("attn_compressor_norm"), blob, &l.attn_compressor_norm, err) ||
            !read_tensor_from_blob(jt.at("attn_compressor_kv"), blob, &l.attn_compressor_kv, err) ||
            !read_tensor_from_blob(jt.at("attn_compressor_gate"), blob, &l.attn_compressor_gate, err) ||
            !read_tensor_from_blob(jt.at("indexer_k_norm"), blob, &l.indexer_k_norm, err) ||
            !read_tensor_from_blob(jt.at("indexer_attn_k"), blob, &l.indexer_attn_k, err)) {
          return false;
        }
      }
      if (l.is_index_source) {
        if (!read_tensor_from_blob(jt.at("indexer_attn_q_b"), blob, &l.indexer_attn_q_b, err) ||
            !read_tensor_from_blob(jt.at("indexer_proj"), blob, &l.indexer_proj, err)) {
          return false;
        }
      }
      if (l.has_engram) {
        if (!read_tensor_from_blob(jt.at("engram_wkv"), blob, &l.engram_wkv, err)) return false;
        if (l.schema_kind == GgufSchemaKind::SchemaB_Ple) {
          if (!read_tensor_from_blob(jt.at("engram_gate"), blob, &l.engram_gate, err)) return false;
        } else {
          if (!read_tensor_from_blob(jt.at("engram_q"), blob, &l.engram_q, err) ||
              !read_tensor_from_blob(jt.at("engram_k"), blob, &l.engram_k, err)) {
            return false;
          }
        }
      }
      out->layers.push_back(std::move(l));
    }
    out->extra_quant_probes.clear();
    if (meta.contains("extra_quant_probes")) {
      for (const auto& jp : meta.at("extra_quant_probes")) {
        DeepSeekTensorSlice pr;
        if (!read_tensor_from_blob(jp, blob, &pr, err)) return false;
        out->extra_quant_probes.push_back(std::move(pr));
      }
    }
    return true;
  } catch (const std::exception& e) {
    return fail_msg(err, std::string("DS41SLICEv1 parse error: ") + e.what());
  }
}

bool resolve_engram_sparse_slots_for_layer(const DeepSeekBlockBundleHost& bundle,
                                           const DeepSeekLayerWeightsHost& lw,
                                           std::vector<int32_t>* out_slots,
                                           std::string* err) {
  if (out_slots == nullptr) return fail_msg(err, "resolve_engram_sparse_slots_for_layer: null output");
  out_slots->clear();
  if (!lw.has_engram) return true;

  const auto& cfg = bundle.cfg;
  if (cfg.engram_max_ngram_size <= 1 || cfg.engram_n_heads <= 0) {
    return fail_msg(err, "resolve_engram_sparse_slots_for_layer: invalid engram ngram/head config");
  }
  const int T = static_cast<int>(bundle.token_ids.size());
  if (T <= 0) return fail_msg(err, "resolve_engram_sparse_slots_for_layer: empty token_ids");

  const int cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
  const int eg_slot = cfg.engram_slot_index(lw.layer_idx);
  const int num_eg_slots = std::max(1, static_cast<int>(cfg.engram_layer_ids.size()));

  out_slots->assign(static_cast<size_t>(T) * static_cast<size_t>(cols), -1);
  if (eg_slot < 0) return true;

  for (int t = 0; t < T; ++t) {
    const uint8_t m =
        (t < static_cast<int>(bundle.engram_mask.size())) ? bundle.engram_mask[static_cast<size_t>(t)] : 1U;
    if (m == 0U || bundle.engram_hashes_flat.empty()) continue;
    for (int c = 0; c < cols; ++c) {
      const size_t hidx =
          (static_cast<size_t>(t) * static_cast<size_t>(num_eg_slots) + static_cast<size_t>(eg_slot)) *
              static_cast<size_t>(cols) +
          static_cast<size_t>(c);
      if (hidx >= bundle.engram_hashes_flat.size()) continue;
      const int64_t rid = bundle.engram_hashes_flat[hidx];
      if (rid < 0) continue;
      const uint8_t* raw = bundle.engram_embd.find_raw_row(rid);
      const uint64_t rb = bundle.engram_embd.row_bytes();
      if (raw == nullptr || rb == 0U) {
        return fail_msg(err,
                        "run_deepseek_blocks_gpu: engram hash missing from sparse engram_embd table (layer " +
                            std::to_string(lw.layer_idx) + ", row_id " + std::to_string(rid) + ")");
      }
      (*out_slots)[static_cast<size_t>(t) * static_cast<size_t>(cols) + static_cast<size_t>(c)] =
          static_cast<int32_t>(static_cast<uint64_t>(raw - bundle.engram_embd.raw_rows.data()) / rb);
    }
  }
  return true;
}

bool is_valid_sha256_hex(const std::string& hex) noexcept {
  if (hex.size() != 64) return false;
  for (char ch : hex) {
    const bool is_digit = (ch >= '0' && ch <= '9');
    const bool is_lower_hex = (ch >= 'a' && ch <= 'f');
    if (!is_digit && !is_lower_hex) return false;
  }
  return true;
}

bool load_and_verify_deepseek_slice_manifest(const std::string& manifest_path,
                                             const std::string& expected_manifest_sha256,
                                             bool require_pins,
                                             DeepSeekVerifiedSliceManifest* out,
                                             std::string* err) {
  if (!out) return fail_msg(err, "load_and_verify_deepseek_slice_manifest: null output");
  *out = DeepSeekVerifiedSliceManifest{};
  out->manifest_path = manifest_path;
  out->expected_manifest_sha256 = expected_manifest_sha256;

  const int fd = ::open(manifest_path.c_str(), O_RDONLY);
  if (fd < 0) return fail_msg(err, "cannot open slice manifest: " + manifest_path);

  std::string raw;
  std::array<char, 65536> buf{};
  while (true) {
    const ssize_t r = ::read(fd, buf.data(), buf.size());
    if (r < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return fail_msg(err, "read error reading slice manifest: " + manifest_path);
    }
    if (r == 0) break;
    raw.append(buf.data(), static_cast<size_t>(r));
  }
  ::close(fd);

  if (raw.empty()) return fail_msg(err, "empty slice manifest: " + manifest_path);

  out->manifest_sha256 = sha256_bytes(raw.data(), raw.size());
  if (require_pins) {
    if (!is_valid_sha256_hex(expected_manifest_sha256)) {
      return fail_msg(err, "expected slice manifest SHA-256 is empty or malformed");
    }
    if (out->manifest_sha256 != expected_manifest_sha256) {
      return fail_msg(err,
                      "slice manifest SHA-256 mismatch on " + manifest_path + ": expected " +
                          expected_manifest_sha256 + ", got " + out->manifest_sha256);
    }
    out->manifest_sha256_verified = true;
  } else if (!expected_manifest_sha256.empty()) {
    if (!is_valid_sha256_hex(expected_manifest_sha256)) {
      return fail_msg(err, "expected slice manifest SHA-256 is malformed");
    }
    if (out->manifest_sha256 != expected_manifest_sha256) {
      return fail_msg(err,
                      "slice manifest SHA-256 mismatch on " + manifest_path + ": expected " +
                          expected_manifest_sha256 + ", got " + out->manifest_sha256);
    }
    out->manifest_sha256_verified = true;
  }

  try {
    const auto m = nlohmann::json::parse(raw);
    if (!m.is_object()) return fail_msg(err, "slice manifest JSON root is not an object");
    if (m.at("format").get<std::string>() != "DS41SLICEv1_MANIFEST") {
      return fail_msg(err, "unexpected slice manifest format");
    }
    out->total_slice_bytes = m.at("total_slice_bytes").get<uint64_t>();
    if (out->total_slice_bytes == 0 || out->total_slice_bytes > (4ULL << 30)) {
      return fail_msg(err, "slice manifest total_slice_bytes out of bounds");
    }
    out->shard_digests_verified = m.value("shard_digests_verified", false);

    const auto& jslices = m.at("slices");
    if (!jslices.is_array() || jslices.empty()) {
      return fail_msg(err, "slice manifest contains no slices");
    }

    const std::filesystem::path manifest_dir = std::filesystem::path(manifest_path).parent_path();
    std::set<std::string> seen_aliases;
    uint64_t sum_bytes = 0;

    for (const auto& js : jslices) {
      DeepSeekSliceManifestEntry e;
      e.alias = js.at("alias").get<std::string>();
      e.pin_key = js.value("pin_key", "");
      e.pack_id = js.at("pack_id").get<std::string>();
      e.filename = js.value("filename", "");
      e.sha256 = js.at("sha256").get<std::string>();
      e.file_bytes = js.at("file_bytes").get<uint64_t>();

      if (e.alias.empty() || e.pack_id.empty() || e.file_bytes == 0) {
        return fail_msg(err, "slice manifest entry missing alias, pack_id, or positive file_bytes");
      }
      if (!seen_aliases.insert(e.alias).second) {
        return fail_msg(err, "duplicate slice manifest alias: " + e.alias);
      }
      if (require_pins) {
        if (!is_valid_sha256_hex(e.sha256)) {
          return fail_msg(err, "slice manifest entry missing or invalid sha256 for " + e.alias);
        }
      } else if (!e.sha256.empty() && !is_valid_sha256_hex(e.sha256)) {
        return fail_msg(err, "slice manifest entry invalid sha256 for " + e.alias);
      }

      if (!e.filename.empty() && !manifest_dir.empty()) {
        e.resolved_path = (manifest_dir / e.filename).string();
      } else if (js.contains("path") && js.at("path").is_string() && !js.at("path").get<std::string>().empty()) {
        e.resolved_path = js.at("path").get<std::string>();
      } else if (!e.filename.empty()) {
        e.resolved_path = e.filename;
      }
      if (e.resolved_path.empty()) {
        return fail_msg(err, "slice manifest entry cannot resolve path for " + e.alias);
      }
      if (e.file_bytes > std::numeric_limits<uint64_t>::max() - sum_bytes) {
        return fail_msg(err, "slice manifest file_bytes sum overflow");
      }
      sum_bytes += e.file_bytes;
      out->entries.push_back(std::move(e));
    }

    if (sum_bytes != out->total_slice_bytes) {
      return fail_msg(err, "slice manifest total_slice_bytes does not equal sum of slice file_bytes");
    }
    if (require_pins) {
      if (!seen_aliases.count("mrfakename") || !seen_aliases.count("mix256g") || !seen_aliases.count("acrogenesis")) {
        return fail_msg(err, "slice manifest missing required Gate 1 pack aliases (mrfakename, mix256g, acrogenesis)");
      }
    }
    return true;
  } catch (const std::exception& e) {
    return fail_msg(err, std::string("slice manifest JSON error: ") + e.what());
  }
}

DeepSeekBf16CompareStats compare_bf16_against_rounded_oracle_expected(
    std::span<const uint16_t> got_bf16_bits,
    std::span<const float> ref_f32,
    size_t expected_count,
    uint32_t max_ulp,
    float abs_floor) {
  DeepSeekBf16CompareStats st;
  st.got_count = got_bf16_bits.size();
  st.ref_count = ref_f32.size();
  if (expected_count == 0 || got_bf16_bits.size() != expected_count || ref_f32.size() != expected_count) {
    st.criterion_violations = std::max<size_t>(1U, std::max(got_bf16_bits.size(), ref_f32.size()));
    st.passed = false;
    return st;
  }
  st.size_matched = true;
  st.all_finite = true;
  st.max_abs_vs_bf16_oracle = 0.0f;
  st.max_bf16_ulp = 0U;
  st.max_bf16_ulp_above_floor = 0U;

  for (size_t i = 0; i < expected_count; ++i) {
    const float got_f = bf16_to_f32(got_bf16_bits[i]);
    const uint16_t ref_b = f32_to_bf16_rne(ref_f32[i]);
    const float ref_bf16_f = bf16_to_f32(ref_b);
    if (!std::isfinite(got_f) || !std::isfinite(ref_f32[i]) || !std::isfinite(ref_bf16_f)) {
      st.all_finite = false;
      st.max_abs_vs_bf16_oracle = std::numeric_limits<float>::infinity();
      st.max_bf16_ulp = std::numeric_limits<uint32_t>::max();
      st.max_bf16_ulp_above_floor = std::numeric_limits<uint32_t>::max();
      ++st.non_exact_bf16_count;
      ++st.criterion_violations;
      continue;
    }
    const float abs_diff = std::fabs(got_f - ref_bf16_f);
    if (st.all_finite) {
      st.max_abs_vs_bf16_oracle = std::max(st.max_abs_vs_bf16_oracle, abs_diff);
    }
    const uint32_t ulp = bf16_ulp_distance(got_bf16_bits[i], ref_b);
    st.max_bf16_ulp = std::max(st.max_bf16_ulp, ulp);
    if (ulp == 0U) {
      ++st.exact_bf16_matches;
    } else {
      ++st.non_exact_bf16_count;
      if (abs_diff > abs_floor) {
        st.max_bf16_ulp_above_floor = std::max(st.max_bf16_ulp_above_floor, ulp);
        if (ulp > max_ulp) ++st.criterion_violations;
      } else if (ulp > max_ulp) {
        ++st.floor_exempt_count;
      }
    }
  }
  st.passed = st.size_matched && st.all_finite && (st.criterion_violations == 0U);
  return st;
}

DeepSeekBf16CompareStats compare_bf16_against_rounded_oracle(std::span<const uint16_t> got_bf16_bits,
                                                              std::span<const float> ref_f32,
                                                              uint32_t max_ulp,
                                                              float abs_floor) {
  if (got_bf16_bits.empty() || got_bf16_bits.size() != ref_f32.size()) {
    DeepSeekBf16CompareStats st;
    st.got_count = got_bf16_bits.size();
    st.ref_count = ref_f32.size();
    st.criterion_violations = std::max<size_t>(1U, std::max(got_bf16_bits.size(), ref_f32.size()));
    return st;
  }
  return compare_bf16_against_rounded_oracle_expected(got_bf16_bits, ref_f32, ref_f32.size(), max_ulp, abs_floor);
}

DeepSeekVectorCompareStats compare_f32_vectors_expected(std::span<const float> got,
                                                        std::span<const float> ref,
                                                        size_t expected_count) {
  DeepSeekVectorCompareStats st;
  st.got_count = got.size();
  st.ref_count = ref.size();
  if (got.size() != expected_count || ref.size() != expected_count) {
    return st;
  }
  st.size_matched = true;
  if (expected_count == 0) {
    st.max_abs = 0.0f;
    st.ref_max_abs = 0.0f;
    st.rel_max_abs = 0.0f;
    st.rel_l2 = 0.0f;
    st.cosine_sim = 1.0;
    st.finite = true;
    return st;
  }

  st.max_abs = 0.0f;
  st.ref_max_abs = 0.0f;
  st.finite = true;

  double dot = 0.0;
  double norm_g = 0.0;
  double norm_r = 0.0;
  double diff_sq = 0.0;
  for (size_t i = 0; i < expected_count; ++i) {
    const float g = got[i];
    const float r = ref[i];
    if (!std::isfinite(g) || !std::isfinite(r)) {
      st.finite = false;
      st.max_abs = std::numeric_limits<float>::infinity();
      st.rel_max_abs = std::numeric_limits<float>::infinity();
      st.rel_l2 = std::numeric_limits<float>::infinity();
      st.cosine_sim = 0.0;
      return st;
    }
    const float ad = std::fabs(g - r);
    st.max_abs = std::max(st.max_abs, ad);
    st.ref_max_abs = std::max(st.ref_max_abs, std::fabs(r));
    dot += static_cast<double>(g) * static_cast<double>(r);
    norm_g += static_cast<double>(g) * static_cast<double>(g);
    norm_r += static_cast<double>(r) * static_cast<double>(r);
    const double d = static_cast<double>(g) - static_cast<double>(r);
    diff_sq += d * d;
  }
  st.rel_max_abs = st.max_abs / std::max(st.ref_max_abs, 1e-8f);
  st.rel_l2 = static_cast<float>(std::sqrt(diff_sq) / std::max(std::sqrt(norm_r), 1e-12));
  if (norm_g == 0.0 && norm_r == 0.0) {
    st.cosine_sim = 1.0;
  } else if (norm_g == 0.0 || norm_r == 0.0) {
    st.cosine_sim = 0.0;
  } else {
    st.cosine_sim = dot / (std::sqrt(norm_g) * std::sqrt(norm_r));
  }
  return st;
}

DeepSeekVectorCompareStats compare_f32_vectors(std::span<const float> got,
                                               std::span<const float> ref) {
  if (got.empty() || ref.empty() || got.size() != ref.size()) {
    DeepSeekVectorCompareStats st;
    st.got_count = got.size();
    st.ref_count = ref.size();
    return st;
  }
  return compare_f32_vectors_expected(got, ref, ref.size());
}

bool run_deepseek_csa_sublayer_cpu(const DeepSeekV41Config& cfg,
                                   const DeepSeekLayerWeightsHost& lw,
                                   std::span<const float> x_attn_in,
                                   int seq_len,
                                   bool fp32_warp_sim,
                                   int num_threads,
                                   DeepSeekCsaSublayerOutput* out,
                                   std::string* err) {
  if (!out) return fail_msg(err, "run_deepseek_csa_sublayer_cpu: null output");
  if (seq_len <= 0 || cfg.hidden_size <= 0 || cfg.head_dim <= 0 || cfg.num_attention_heads <= 0 ||
      cfg.o_groups <= 0 || cfg.o_lora_rank <= 0 || cfg.q_lora_rank <= 0 ||
      cfg.index_n_heads <= 0 || cfg.index_head_dim <= 0 || cfg.index_topk <= 0 ||
      cfg.sliding_window <= 0) {
    return fail_msg(err, "run_deepseek_csa_sublayer_cpu: invalid config or seq_len");
  }
  const int dim = cfg.hidden_size;
  if (x_attn_in.size() != static_cast<size_t>(seq_len) * static_cast<size_t>(dim)) {
    return fail_msg(err, "run_deepseek_csa_sublayer_cpu: x_attn_in size mismatch");
  }
  if (lw.compress_ratio <= 1 || !lw.is_kv_source || !lw.is_index_source) {
    return fail_msg(err, "run_deepseek_csa_sublayer_cpu: layer must be CSA(ratio>1)+Indexer source");
  }
  const int ratio = lw.compress_ratio;
  const int compress_len = seq_len / ratio;
  if (compress_len <= 0) {
    return fail_msg(err, "run_deepseek_csa_sublayer_cpu: seq_len < compress_ratio produces empty compress_len");
  }
  const int n_heads = cfg.num_attention_heads;
  const int head_dim = cfg.head_dim;
  const int rope_dim = cfg.qk_rope_head_dim;
  const int q_lora = cfg.q_lora_rank;
  const int o_groups = cfg.o_groups;
  const int o_lora = cfg.o_lora_rank;
  if ((n_heads * head_dim) % o_groups != 0) {
    return fail_msg(err, "run_deepseek_csa_sublayer_cpu: n_heads*head_dim not divisible by o_groups");
  }
  const int group_in = (n_heads * head_dim) / o_groups;

  const auto t0 = std::chrono::steady_clock::now();

  std::vector<float> attn_norm_w, q_a_norm_w, kv_norm_w, sinks_w, comp_norm_w, idx_k_norm_w;
  if (!lw.attn_norm.dequantize_all(&attn_norm_w, err) ||
      !lw.attn_q_a_norm.dequantize_all(&q_a_norm_w, err) ||
      !lw.attn_kv_a_norm.dequantize_all(&kv_norm_w, err) ||
      !lw.attn_sinks.dequantize_all(&sinks_w, err) ||
      !lw.attn_compressor_norm.dequantize_all(&comp_norm_w, err) ||
      !lw.indexer_k_norm.dequantize_all(&idx_k_norm_w, err)) {
    return false;
  }

  const int rope_len = std::max(seq_len + 8, 64);
  std::vector<float> cos_cmp, sin_cmp;
  yarn_rope_freqs_ref(rope_dim,
                      rope_len,
                      static_cast<int>(cfg.yarn.original_max_position_embeddings),
                      cfg.compress_rope_theta,
                      cfg.yarn.factor,
                      cfg.yarn.beta_fast,
                      cfg.yarn.beta_slow,
                      &cos_cmp,
                      &sin_cmp);

  std::vector<float> x_attn_norm(static_cast<size_t>(seq_len) * dim);
  for (int t = 0; t < seq_len; ++t) {
    rmsnorm_ref(x_attn_in.data() + static_cast<size_t>(t) * dim,
                attn_norm_w.data(),
                dim,
                cfg.rms_norm_eps,
                x_attn_norm.data() + static_cast<size_t>(t) * dim);
  }

  std::vector<float> qr_raw(static_cast<size_t>(seq_len) * q_lora);
  std::vector<float> qr(static_cast<size_t>(seq_len) * q_lora);
  if (!cpu_ggml_linear(x_attn_norm.data(), lw.attn_q_a, seq_len, fp32_warp_sim, num_threads, qr_raw.data(), err)) {
    return false;
  }
  for (int t = 0; t < seq_len; ++t) {
    rmsnorm_ref(qr_raw.data() + static_cast<size_t>(t) * q_lora,
                q_a_norm_w.data(),
                q_lora,
                cfg.rms_norm_eps,
                qr.data() + static_cast<size_t>(t) * q_lora);
  }

  std::vector<float> q(static_cast<size_t>(seq_len) * n_heads * head_dim);
  if (!cpu_ggml_linear(qr.data(), lw.attn_q_b, seq_len, fp32_warp_sim, num_threads, q.data(), err)) {
    return false;
  }
  apply_rope_norm_ref(q.data(), cos_cmp.data(), sin_cmp.data(), seq_len, n_heads, head_dim, rope_dim, 0, 1, false, q.data());

  std::vector<float> wkv_raw(static_cast<size_t>(seq_len) * head_dim);
  out->window_kv.resize(static_cast<size_t>(seq_len) * head_dim);
  if (!cpu_ggml_linear(x_attn_norm.data(), lw.attn_kv, seq_len, fp32_warp_sim, num_threads, wkv_raw.data(), err)) {
    return false;
  }
  for (int t = 0; t < seq_len; ++t) {
    rmsnorm_ref(wkv_raw.data() + static_cast<size_t>(t) * head_dim,
                kv_norm_w.data(),
                head_dim,
                cfg.rms_norm_eps,
                out->window_kv.data() + static_cast<size_t>(t) * head_dim);
  }
  apply_rope_norm_ref(out->window_kv.data(),
                      cos_cmp.data(),
                      sin_cmp.data(),
                      seq_len,
                      1,
                      head_dim,
                      rope_dim,
                      0,
                      1,
                      false,
                      out->window_kv.data());

  std::vector<float> c_kv(static_cast<size_t>(seq_len) * head_dim);
  std::vector<float> c_gate(static_cast<size_t>(seq_len) * head_dim);
  if (!cpu_ggml_linear(x_attn_norm.data(), lw.attn_compressor_kv, seq_len, fp32_warp_sim, num_threads, c_kv.data(), err) ||
      !cpu_ggml_linear(x_attn_norm.data(), lw.attn_compressor_gate, seq_len, fp32_warp_sim, num_threads, c_gate.data(), err)) {
    return false;
  }

  out->comp_partial_kv.assign(static_cast<size_t>(ratio) * head_dim, 0.0f);
  out->comp_partial_score.assign(static_cast<size_t>(ratio) * head_dim, -std::numeric_limits<float>::infinity());
  std::vector<float> latent(static_cast<size_t>(seq_len) * head_dim);
  int new_groups = 0;
  csa_compress_pool_ref(c_kv.data(),
                        c_gate.data(),
                        comp_norm_w.data(),
                        seq_len,
                        head_dim,
                        ratio,
                        0,
                        cfg.rms_norm_eps,
                        out->comp_partial_kv.data(),
                        out->comp_partial_score.data(),
                        latent.data(),
                        &new_groups);
  if (new_groups != compress_len) {
    return fail_msg(err, "run_deepseek_csa_sublayer_cpu: unexpected csa_compress_pool_ref group count");
  }
  latent.resize(static_cast<size_t>(compress_len) * head_dim);

  std::vector<float> ik_raw(static_cast<size_t>(compress_len) * cfg.index_head_dim);
  out->indexer_k.resize(static_cast<size_t>(compress_len) * cfg.index_head_dim);
  if (!cpu_ggml_linear(latent.data(), lw.indexer_attn_k, compress_len, fp32_warp_sim, num_threads, ik_raw.data(), err)) {
    return false;
  }
  for (int g = 0; g < compress_len; ++g) {
    rmsnorm_ref(ik_raw.data() + static_cast<size_t>(g) * cfg.index_head_dim,
                idx_k_norm_w.data(),
                cfg.index_head_dim,
                cfg.rms_norm_eps,
                out->indexer_k.data() + static_cast<size_t>(g) * cfg.index_head_dim);
  }
  apply_rope_norm_ref(out->indexer_k.data(),
                      cos_cmp.data(),
                      sin_cmp.data(),
                      compress_len,
                      1,
                      cfg.index_head_dim,
                      rope_dim,
                      0,
                      ratio,
                      false,
                      out->indexer_k.data());

  std::vector<float> idx_q(static_cast<size_t>(seq_len) * cfg.index_n_heads * cfg.index_head_dim);
  std::vector<float> idx_pw(static_cast<size_t>(seq_len) * cfg.index_n_heads);
  if (!cpu_ggml_linear(qr.data(), lw.indexer_attn_q_b, seq_len, fp32_warp_sim, num_threads, idx_q.data(), err) ||
      !cpu_ggml_linear(x_attn_norm.data(), lw.indexer_proj, seq_len, fp32_warp_sim, num_threads, idx_pw.data(), err)) {
    return false;
  }
  apply_rope_norm_ref(idx_q.data(),
                      cos_cmp.data(),
                      sin_cmp.data(),
                      seq_len,
                      cfg.index_n_heads,
                      cfg.index_head_dim,
                      rope_dim,
                      0,
                      1,
                      false,
                      idx_q.data());

  const int topk_cap = std::min(cfg.index_topk, compress_len);
  out->indexer_topk_idxs.resize(static_cast<size_t>(seq_len) * topk_cap);
  int topk_width = 0;
  lightning_indexer_step_ref(idx_q.data(),
                             out->indexer_k.data(),
                             idx_pw.data(),
                             nullptr,
                             seq_len,
                             compress_len,
                             cfg.index_n_heads,
                             cfg.index_head_dim,
                             0,
                             ratio,
                             cfg.index_topk,
                             seq_len,
                             out->indexer_topk_idxs.data(),
                             &topk_width,
                             nullptr);
  if (topk_width != topk_cap) {
    return fail_msg(err, "run_deepseek_csa_sublayer_cpu: unexpected indexer topk_width");
  }

  out->compress_kv.resize(static_cast<size_t>(compress_len) * head_dim);
  apply_rope_norm_ref(latent.data(),
                      cos_cmp.data(),
                      sin_cmp.data(),
                      compress_len,
                      1,
                      head_dim,
                      rope_dim,
                      0,
                      ratio,
                      false,
                      out->compress_kv.data());

  std::vector<int> win_idxs;
  build_window_topk_idxs(cfg.sliding_window, seq_len, 0, &win_idxs);
  const int win_width = static_cast<int>(win_idxs.size()) / seq_len;

  const int combined_kv_len = seq_len + compress_len;
  const int combined_topk_w = win_width + topk_width;
  std::vector<float> combined_kv(static_cast<size_t>(combined_kv_len) * head_dim);
  std::copy(out->window_kv.begin(), out->window_kv.end(), combined_kv.begin());
  std::copy(out->compress_kv.begin(),
            out->compress_kv.end(),
            combined_kv.begin() + static_cast<ptrdiff_t>(seq_len) * head_dim);

  std::vector<int> combined_idxs(static_cast<size_t>(seq_len) * combined_topk_w);
  for (int t = 0; t < seq_len; ++t) {
    std::copy(win_idxs.data() + static_cast<size_t>(t) * win_width,
              win_idxs.data() + static_cast<size_t>(t + 1) * win_width,
              combined_idxs.data() + static_cast<size_t>(t) * combined_topk_w);
    std::copy(out->indexer_topk_idxs.data() + static_cast<size_t>(t) * topk_width,
              out->indexer_topk_idxs.data() + static_cast<size_t>(t + 1) * topk_width,
              combined_idxs.data() + static_cast<size_t>(t) * combined_topk_w + win_width);
  }

  out->attn_o.assign(static_cast<size_t>(seq_len) * n_heads * head_dim, 0.0f);
  sparse_attn_with_sink_ref(q.data(),
                            combined_kv.data(),
                            sinks_w.data(),
                            combined_idxs.data(),
                            seq_len,
                            n_heads,
                            head_dim,
                            combined_kv_len,
                            combined_topk_w,
                            1.0f / std::sqrt(static_cast<float>(head_dim)),
                            out->attn_o.data());
  apply_rope_norm_ref(out->attn_o.data(),
                      cos_cmp.data(),
                      sin_cmp.data(),
                      seq_len,
                      n_heads,
                      head_dim,
                      rope_dim,
                      0,
                      1,
                      true,
                      out->attn_o.data());

  std::vector<float> wo_a_out(static_cast<size_t>(seq_len) * o_groups * o_lora);
  out->attn_proj_out.resize(static_cast<size_t>(seq_len) * dim);
  if (!cpu_ggml_grouped_wo_a(out->attn_o.data(),
                             lw.attn_output_a,
                             seq_len,
                             o_groups,
                             o_lora,
                             group_in,
                             fp32_warp_sim,
                             num_threads,
                             wo_a_out.data(),
                             err) ||
      !cpu_ggml_linear(wo_a_out.data(),
                       lw.attn_output_b,
                       seq_len,
                       fp32_warp_sim,
                       num_threads,
                       out->attn_proj_out.data(),
                       err)) {
    return false;
  }

  const auto t1 = std::chrono::steady_clock::now();
  out->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  out->peak_vram_bytes = 0;
  return true;
}

DeepSeekCsaSublayerParityResult evaluate_deepseek_csa_sublayer_parity(
    const DeepSeekV41Config& cfg,
    const DeepSeekLayerWeightsHost& lw,
    int seq_len,
    const DeepSeekCsaSublayerOutput& got,
    const DeepSeekCsaSublayerOutput& ref) {
  DeepSeekCsaSublayerParityResult res;
  res.criterion =
      "csa_sublayer cos >= 0.99999 && rel_l2 <= 5e-3 && bf16_ulp_above_1e-3 <= 2 && topk exact";
  if (seq_len <= 0 || lw.compress_ratio <= 1 || !lw.is_kv_source || !lw.is_index_source ||
      cfg.hidden_size <= 0 || cfg.head_dim <= 0 || cfg.num_attention_heads <= 0 ||
      cfg.index_head_dim <= 0 || cfg.index_topk <= 0) {
    return res;
  }

  const size_t T = static_cast<size_t>(seq_len);
  const size_t ratio = static_cast<size_t>(lw.compress_ratio);
  const size_t comp_len = T / ratio;
  if (comp_len == 0) return res;

  const size_t exp_wkv = T * static_cast<size_t>(cfg.head_dim);
  const size_t exp_ckv = comp_len * static_cast<size_t>(cfg.head_dim);
  const size_t exp_cp = ratio * static_cast<size_t>(cfg.head_dim);
  const size_t exp_ik = comp_len * static_cast<size_t>(cfg.index_head_dim);
  const size_t exp_topk = T * static_cast<size_t>(std::min(cfg.index_topk, static_cast<int32_t>(comp_len)));
  const size_t exp_ao = T * static_cast<size_t>(cfg.num_attention_heads) * static_cast<size_t>(cfg.head_dim);
  const size_t exp_proj = T * static_cast<size_t>(cfg.hidden_size);

  res.window_kv = compare_f32_vectors_expected(got.window_kv, ref.window_kv, exp_wkv);
  res.compress_kv = compare_f32_vectors_expected(got.compress_kv, ref.compress_kv, exp_ckv);
  res.comp_partial_kv = compare_f32_vectors_expected(got.comp_partial_kv, ref.comp_partial_kv, exp_cp);
  res.comp_partial_score = compare_f32_vectors_expected(got.comp_partial_score, ref.comp_partial_score, exp_cp);
  res.indexer_k = compare_f32_vectors_expected(got.indexer_k, ref.indexer_k, exp_ik);
  res.attn_o = compare_f32_vectors_expected(got.attn_o, ref.attn_o, exp_ao);
  res.attn_proj_out = compare_f32_vectors_expected(got.attn_proj_out, ref.attn_proj_out, exp_proj);

  std::vector<uint16_t> got_bf16(got.attn_proj_out.size());
  for (size_t i = 0; i < got.attn_proj_out.size(); ++i) got_bf16[i] = f32_to_bf16_rne(got.attn_proj_out[i]);
  res.attn_proj_out_bf16 = compare_bf16_against_rounded_oracle_expected(got_bf16, ref.attn_proj_out, exp_proj, 2U, 1e-3f);

  const bool topk_shape_ok = (got.indexer_topk_idxs.size() == exp_topk && ref.indexer_topk_idxs.size() == exp_topk);
  res.indexer_topk_exact = topk_shape_ok && (got.indexer_topk_idxs == ref.indexer_topk_idxs);

  res.shapes_valid = res.window_kv.size_matched && res.compress_kv.size_matched &&
                     res.comp_partial_kv.size_matched && res.comp_partial_score.size_matched &&
                     res.indexer_k.size_matched && res.attn_o.size_matched &&
                     res.attn_proj_out.size_matched && res.attn_proj_out_bf16.size_matched &&
                     topk_shape_ok;
  res.all_finite = res.window_kv.valid() && res.compress_kv.valid() &&
                   res.comp_partial_kv.valid() && res.comp_partial_score.valid() &&
                   res.indexer_k.valid() && res.attn_o.valid() &&
                   res.attn_proj_out.valid() && res.attn_proj_out_bf16.all_finite;

  res.passed = res.shapes_valid && res.all_finite && res.indexer_topk_exact &&
               res.window_kv.cosine_sim >= 0.99999 && res.window_kv.rel_l2 <= 5e-3f &&
               res.compress_kv.cosine_sim >= 0.99999 && res.compress_kv.rel_l2 <= 5e-3f &&
               res.comp_partial_kv.cosine_sim >= 0.99999 && res.comp_partial_kv.rel_l2 <= 5e-3f &&
               res.comp_partial_score.cosine_sim >= 0.99999 && res.comp_partial_score.rel_l2 <= 5e-3f &&
               res.indexer_k.cosine_sim >= 0.99999 && res.indexer_k.rel_l2 <= 5e-3f &&
               res.attn_o.cosine_sim >= 0.99999 && res.attn_o.rel_l2 <= 5e-3f &&
               res.attn_proj_out.cosine_sim >= 0.99999 && res.attn_proj_out.rel_l2 <= 5e-3f &&
               res.attn_proj_out_bf16.passed;
  return res;
}

DeepSeekBlockParityResult evaluate_deepseek_block_parity(const DeepSeekBlockBundleHost& bundle,
                                                         const DeepSeekBlockRunOutput& got,
                                                         const DeepSeekBlockRunOutput& ref,
                                                         DeepSeekBlockParityTier tier) {
  DeepSeekBlockParityResult res;
  const size_t T = bundle.token_ids.size();
  const size_t L = bundle.layers.size();
  if (T == 0 || L == 0 || bundle.cfg.hidden_size <= 0 || bundle.cfg.hc_mult <= 0 ||
      bundle.cfg.head_dim <= 0 || bundle.cfg.sliding_window <= 0 ||
      bundle.cfg.index_head_dim <= 0 || bundle.cfg.num_experts_per_tok <= 0) {
    res.state_shapes_valid = false;
    res.all_finite = false;
    res.router_indices_exact = false;
    res.passed = false;
    return res;
  }

  const size_t dim = static_cast<size_t>(bundle.cfg.hidden_size);
  const size_t hc = static_cast<size_t>(bundle.cfg.hc_mult);
  const size_t exp_hidden = T * hc * dim;
  const size_t exp_pre_mix = T * hc;
  const size_t exp_collapsed = T * dim;

  if (got.hidden_stream_seq.size() != exp_hidden ||
      ref.hidden_stream_seq.size() != exp_hidden ||
      got.final_pre_mix.size() != exp_pre_mix ||
      ref.final_pre_mix.size() != exp_pre_mix ||
      got.final_collapsed.size() != exp_collapsed ||
      ref.final_collapsed.size() != exp_collapsed ||
      got.window_kv_caches.size() != L || ref.window_kv_caches.size() != L ||
      got.compress_kv_caches.size() != L || ref.compress_kv_caches.size() != L ||
      got.comp_partial_kv_states.size() != L || ref.comp_partial_kv_states.size() != L ||
      got.comp_partial_score_states.size() != L || ref.comp_partial_score_states.size() != L ||
      got.indexer_k_caches.size() != L || ref.indexer_k_caches.size() != L ||
      got.routed_expert_indices.size() != L || ref.routed_expert_indices.size() != L ||
      got.routed_expert_weights.size() != L || ref.routed_expert_weights.size() != L) {
    res.state_shapes_valid = false;
    res.all_finite = false;
    res.router_indices_exact = false;
    res.passed = false;
    return res;
  }

  size_t exp_win_total = 0;
  size_t exp_comp_kv_total = 0;
  size_t exp_comp_partial_total = 0;
  size_t exp_idx_k_total = 0;
  size_t exp_routed_total = 0;
  res.router_indices_exact = true;

  for (size_t li = 0; li < L; ++li) {
    const auto& lw = bundle.layers[li];
    const size_t exp_win = static_cast<size_t>(std::min<int64_t>(bundle.cfg.sliding_window, static_cast<int64_t>(T))) *
                           static_cast<size_t>(bundle.cfg.head_dim);
    const bool has_comp_kv = (lw.compress_ratio > 0 && lw.is_kv_source);
    const size_t exp_comp_groups = has_comp_kv ? (T / static_cast<size_t>(lw.compress_ratio)) : 0U;
    const size_t exp_comp_kv = exp_comp_groups * static_cast<size_t>(bundle.cfg.head_dim);
    const size_t exp_idx_k = exp_comp_groups * static_cast<size_t>(bundle.cfg.index_head_dim);
    const size_t exp_comp_partial =
        has_comp_kv ? (static_cast<size_t>(lw.compress_ratio) * static_cast<size_t>(bundle.cfg.head_dim)) : 0U;
    const size_t exp_routed = T * static_cast<size_t>(bundle.cfg.num_experts_per_tok);

    if (got.window_kv_caches[li].size() != exp_win || ref.window_kv_caches[li].size() != exp_win ||
        got.compress_kv_caches[li].size() != exp_comp_kv || ref.compress_kv_caches[li].size() != exp_comp_kv ||
        got.comp_partial_kv_states[li].size() != exp_comp_partial ||
        ref.comp_partial_kv_states[li].size() != exp_comp_partial ||
        got.comp_partial_score_states[li].size() != exp_comp_partial ||
        ref.comp_partial_score_states[li].size() != exp_comp_partial ||
        got.indexer_k_caches[li].size() != exp_idx_k || ref.indexer_k_caches[li].size() != exp_idx_k ||
        got.routed_expert_indices[li].size() != exp_routed || ref.routed_expert_indices[li].size() != exp_routed ||
        got.routed_expert_weights[li].size() != exp_routed || ref.routed_expert_weights[li].size() != exp_routed) {
      res.state_shapes_valid = false;
      res.all_finite = false;
      res.router_indices_exact = false;
      res.passed = false;
      return res;
    }

    exp_win_total += exp_win;
    exp_comp_kv_total += exp_comp_kv;
    exp_comp_partial_total += exp_comp_partial;
    exp_idx_k_total += exp_idx_k;
    exp_routed_total += exp_routed;

    if (got.routed_expert_indices[li] != ref.routed_expert_indices[li]) {
      res.router_indices_exact = false;
    }
  }

  res.hidden_stream = compare_f32_vectors_expected(got.hidden_stream_seq, ref.hidden_stream_seq, exp_hidden);
  std::vector<uint16_t> got_bf16(got.hidden_stream_seq.size());
  for (size_t i = 0; i < got.hidden_stream_seq.size(); ++i) got_bf16[i] = f32_to_bf16_rne(got.hidden_stream_seq[i]);
  res.hidden_stream_bf16 =
      compare_bf16_against_rounded_oracle_expected(got_bf16, ref.hidden_stream_seq, exp_hidden, 2U, 1e-3f);
  res.final_pre_mix = compare_f32_vectors_expected(got.final_pre_mix, ref.final_pre_mix, exp_pre_mix);
  res.final_collapsed = compare_f32_vectors_expected(got.final_collapsed, ref.final_collapsed, exp_collapsed);

  const auto concat_vec = [](const std::vector<std::vector<float>>& vv) {
    std::vector<float> flat;
    for (const auto& v : vv) flat.insert(flat.end(), v.begin(), v.end());
    return flat;
  };
  res.window_kv = compare_f32_vectors_expected(concat_vec(got.window_kv_caches), concat_vec(ref.window_kv_caches), exp_win_total);
  res.compress_kv = compare_f32_vectors_expected(concat_vec(got.compress_kv_caches), concat_vec(ref.compress_kv_caches), exp_comp_kv_total);
  res.comp_partial_kv =
      compare_f32_vectors_expected(concat_vec(got.comp_partial_kv_states), concat_vec(ref.comp_partial_kv_states), exp_comp_partial_total);
  res.comp_partial_score = compare_f32_vectors_expected(
      concat_vec(got.comp_partial_score_states), concat_vec(ref.comp_partial_score_states), exp_comp_partial_total);
  res.indexer_k = compare_f32_vectors_expected(concat_vec(got.indexer_k_caches), concat_vec(ref.indexer_k_caches), exp_idx_k_total);
  res.router_weights =
      compare_f32_vectors_expected(concat_vec(got.routed_expert_weights), concat_vec(ref.routed_expert_weights), exp_routed_total);

  res.state_shapes_valid = res.hidden_stream.size_matched && res.hidden_stream_bf16.size_matched &&
                           res.final_pre_mix.size_matched && res.final_collapsed.size_matched &&
                           res.window_kv.size_matched && res.compress_kv.size_matched &&
                           res.comp_partial_kv.size_matched && res.comp_partial_score.size_matched &&
                           res.indexer_k.size_matched && res.router_weights.size_matched;

  res.all_finite = res.hidden_stream.valid() && res.hidden_stream_bf16.all_finite &&
                   res.final_pre_mix.valid() && res.final_collapsed.valid() &&
                   res.window_kv.valid() && res.compress_kv.valid() &&
                   res.comp_partial_kv.valid() && res.comp_partial_score.valid() &&
                   res.indexer_k.valid() && res.router_weights.valid();

  bool pass = res.state_shapes_valid && res.all_finite;
  switch (tier) {
    case DeepSeekBlockParityTier::SyntheticStrict:
      res.criterion = "cos >= 0.999999 && rel_l2 <= 5e-4 && bf16_ulp_above_1e-3 <= 2";
      pass = pass && res.router_indices_exact &&
             res.hidden_stream.cosine_sim >= 0.999999 && res.hidden_stream.rel_l2 <= 5e-4f &&
             res.final_collapsed.cosine_sim >= 0.999999 && res.final_collapsed.rel_l2 <= 5e-4f &&
             res.final_pre_mix.max_abs <= 1e-4f &&
             res.window_kv.cosine_sim >= 0.999999 && res.window_kv.rel_l2 <= 5e-4f &&
             res.compress_kv.cosine_sim >= 0.999999 && res.compress_kv.rel_l2 <= 5e-4f &&
             res.indexer_k.cosine_sim >= 0.999999 && res.indexer_k.rel_l2 <= 5e-4f &&
             res.comp_partial_kv.max_abs <= 1e-4f && res.comp_partial_score.max_abs <= 1e-4f &&
             res.router_weights.max_abs <= 1e-4f &&
             res.hidden_stream_bf16.passed;
      break;
    case DeepSeekBlockParityTier::RealMatchedWarpF32:
      res.criterion = "matched_warp_f32 cos >= 0.999999 && rel_l2 <= 1e-4 && states exact";
      pass = pass && res.router_indices_exact &&
             res.hidden_stream.cosine_sim >= 0.999999 && res.hidden_stream.rel_l2 <= 1e-4f &&
             res.final_collapsed.cosine_sim >= 0.999999 && res.final_collapsed.rel_l2 <= 1e-4f &&
             res.final_pre_mix.max_abs <= 1e-4f &&
             res.window_kv.cosine_sim >= 0.999999 && res.window_kv.rel_l2 <= 1e-4f &&
             res.compress_kv.cosine_sim >= 0.999999 && res.compress_kv.rel_l2 <= 1e-4f &&
             res.indexer_k.cosine_sim >= 0.999999 && res.indexer_k.rel_l2 <= 1e-4f &&
             res.comp_partial_kv.max_abs <= 1e-4f && res.comp_partial_score.max_abs <= 1e-4f &&
             res.router_weights.max_abs <= 1e-4f;
      break;
    case DeepSeekBlockParityTier::RealSingleLayer:
      res.criterion = "cos >= 0.99999 && rel_l2 <= 5e-3 && bf16_ulp_above_1e-3 <= 2";
      pass = pass && res.router_indices_exact &&
             res.hidden_stream.cosine_sim >= 0.99999 && res.hidden_stream.rel_l2 <= 5e-3f &&
             res.final_collapsed.cosine_sim >= 0.99999 && res.final_collapsed.rel_l2 <= 5e-3f &&
             res.final_pre_mix.max_abs <= 5e-4f &&
             res.window_kv.cosine_sim >= 0.99999 && res.compress_kv.cosine_sim >= 0.99999 &&
             res.indexer_k.cosine_sim >= 0.99999 && res.router_weights.max_abs <= 5e-4f &&
             res.hidden_stream_bf16.passed;
      break;
    case DeepSeekBlockParityTier::RealStacked3Layer:
      res.criterion = "cos >= 0.99995 && rel_l2 <= 1e-2 && states cos >= 0.99995";
      pass = pass && res.router_indices_exact &&
             res.hidden_stream.cosine_sim >= 0.99995 && res.hidden_stream.rel_l2 <= 1e-2f &&
             res.final_collapsed.cosine_sim >= 0.99995 && res.final_collapsed.rel_l2 <= 1e-2f &&
             res.final_pre_mix.max_abs <= 1e-3f &&
             res.window_kv.cosine_sim >= 0.99995 && res.compress_kv.cosine_sim >= 0.99995 &&
             res.indexer_k.cosine_sim >= 0.99995 && res.router_weights.max_abs <= 1e-3f;
      break;
    case DeepSeekBlockParityTier::StepwiseVsChunk:
      res.criterion = "stepwise vs chunk cos >= 0.99999 && rel_l2 <= 5e-4";
      pass = pass && res.router_indices_exact &&
             res.hidden_stream.cosine_sim >= 0.99999 && res.hidden_stream.rel_l2 <= 5e-4f &&
             res.final_collapsed.cosine_sim >= 0.99999 && res.final_collapsed.rel_l2 <= 5e-4f &&
             res.final_pre_mix.max_abs <= 5e-4f &&
             res.window_kv.cosine_sim >= 0.99999 && res.compress_kv.cosine_sim >= 0.99999 &&
             res.indexer_k.cosine_sim >= 0.99999 && res.comp_partial_kv.max_abs <= 5e-4f;
      break;
  }
  res.passed = pass;
  return res;
}

const std::vector<std::string>& deepseek_gate1_required_row_names() {
  static const std::vector<std::string> kRows = {
      // 24 multi-quant linear rows (12 GGML types x F32/BF16)
      "linear_f32_F32",     "linear_bf16_F32",
      "linear_f32_F16",     "linear_bf16_F16",
      "linear_f32_BF16",    "linear_bf16_BF16",
      "linear_f32_Q8_0",    "linear_bf16_Q8_0",
      "linear_f32_MXFP4",   "linear_bf16_MXFP4",
      "linear_f32_IQ4_NL",  "linear_bf16_IQ4_NL",
      "linear_f32_Q5_K",    "linear_bf16_Q5_K",
      "linear_f32_Q6_K",    "linear_bf16_Q6_K",
      "linear_f32_IQ2_XXS", "linear_bf16_IQ2_XXS",
      "linear_f32_IQ2_S",   "linear_bf16_IQ2_S",
      "linear_f32_IQ3_XXS", "linear_bf16_IQ3_XXS",
      "linear_f32_IQ3_S",   "linear_bf16_IQ3_S",
      // 14 DeepSeek-V4.1 core op unit rows
      "grouped_wo_a_q8_0",
      "rmsnorm_1e_20",
      "hc_split_sinkhorn_20",
      "hc_pre_and_post",
      "engram_gate_schema_a_masked",
      "engram_gate_schema_b_masked",
      "yarn_rope_norm_swa",
      "yarn_rope_norm_compressed",
      "csa_compress_pool_chunk",
      "csa_compress_pool_stepwise",
      "select_candidate_blocks_pin",
      "lightning_indexer_step",
      "sparse_attn_with_sink",
      "moe_router_and_clamp_swiglu",
      // 6 synthetic 3-layer parity rows (chunk + stepwise across all 3 pack quant families)
      "synth_3layer_chunk_mrfakename_q8_mxfp4",
      "synth_3layer_stepwise_mrfakename_q8_mxfp4",
      "synth_3layer_chunk_mix256g_schema_b",
      "synth_3layer_stepwise_mix256g_schema_b",
      "synth_3layer_chunk_acrogenesis_iq2xxs",
      "synth_3layer_stepwise_acrogenesis_iq2xxs",
      // 10 real-slice parity rows (mrfakename, Mix-256G + blk13 IQ3_S probe, acrogenesis)
      "real_mrfakename_l0_chunk_fp64",
      "real_mrfakename_l1_engram_chunk_fp64",
      "real_mrfakename_l2_csa_chunk_fp64",
      "real_mrfakename_stacked_l0_2_chunk_fp64",
      "real_mrfakename_stacked_l0_2_stepwise_fp64",
      "real_mrfakename_stacked_l0_2_matched_warp_f32",
      "real_mix256g_l1_l2_chunk_fp64",
      "real_mix256g_l1_l2_matched_warp_f32",
      "real_mix256g_blk13_iq3s_probe",
      "real_acrogenesis_l2_iq2xxs_chunk_fp64",
  };
  return kRows;
}

DeepSeekGate1CoverageSummary evaluate_deepseek_gate1_coverage(std::span<const DeepSeekGate1RowStatus> rows,
                                                              bool diagnostic_mode,
                                                              bool slice_pins_verified) {
  DeepSeekGate1CoverageSummary sum;
  sum.mode = diagnostic_mode ? "diagnostic" : "qualification";
  sum.slice_pins_verified = slice_pins_verified;
  const auto& req = deepseek_gate1_required_row_names();
  sum.required_row_count = req.size();
  sum.executed_checks_passed = true;

  for (const auto& r : rows) {
    if (r.status == "fail" || (!r.passed && r.status != "skipped_diagnostic")) {
      sum.executed_checks_passed = false;
      sum.failed_rows.push_back(r.name);
    }
  }
  for (const auto& name : req) {
    bool found = false;
    bool ok = false;
    for (const auto& r : rows) {
      if (r.name == name) {
        found = true;
        ok = (r.status == "pass" && r.passed);
        break;
      }
    }
    if (found && ok) {
      ++sum.passed_required_row_count;
    } else if (!found || !ok) {
      if (std::find(sum.failed_rows.begin(), sum.failed_rows.end(), name) == sum.failed_rows.end()) {
        sum.missing_required_rows.push_back(name);
      }
    }
  }

  sum.complete_coverage =
      (sum.passed_required_row_count == sum.required_row_count) && sum.missing_required_rows.empty();
  sum.qualification_passed =
      !diagnostic_mode && slice_pins_verified && sum.complete_coverage && sum.executed_checks_passed;
  sum.all_passed = sum.qualification_passed;
  if (!sum.executed_checks_passed) {
    sum.coverage_status = "failed";
  } else if (sum.qualification_passed) {
    sum.coverage_status = "complete_qualified";
  } else {
    sum.coverage_status = "incomplete_diagnostic";
  }
  return sum;
}

}  // namespace ingine::model::deepseek
