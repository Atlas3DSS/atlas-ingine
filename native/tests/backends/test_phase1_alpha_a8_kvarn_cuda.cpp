// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a8: Live Silicon Verification of Joint W3.5-A Stack on Real Qwen3.5-4B:
//   - Real packed 3.000 bpe GPU KVarN Per-Channel Variance-Norm 3-Bit Full-Attention KV + Sink(8)+Recent(64)
//   - Fail-closed DuoAttention head-pruning ban on 3:1 Hybrid Linear+Full architectures
//   - GPU vs CPU KVarN parity proof + NaN-poisoned BF16 middle KV audit (proves 0 BF16 middle reads!)
//   - Real 512+ token 3-Needle-In-A-Haystack recall strictly inside 3-bit KVarN middle [8 .. seq-64)
//   - Joint composition: 3.000 bpw 8-gon+WHT64 weights + KVarN 3-bit KV + Telescoping {5,8,12} (0 mismatches)
//   - CUDA-Graphed B=1 decode speedup at ctx >= 512 + Exact Toggle-OFF 0.000000 KLD restoration!
//
// Zero network/API calls, zero pickle, certifies_zero_unknowns=false.

#include "backends/qwen38/qwen38_dense_gpu.h"
#include "backends/qwen38/qwen38_kvarn_kv.h"
#include "core/sha256.h"
#include "ingine/phase1_alpha_gate.h"
#include "ingine/phase1_alpha_stage_a3.h"
#include "text/tokenizer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ingine::backends::qwen38;
using namespace ingine::phase1;

void check_or_die(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FATAL: %s\n", msg);
    std::exit(1);
  }
}

void cuda_or_die(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA FATAL (%s): %s\n", what, cudaGetErrorString(err));
    std::exit(1);
  }
}

std::string sha256_floats_hex(const std::vector<float>& vals) {
  return ingine::sha256_hex(ingine::sha256_bytes(vals.data(), vals.size() * sizeof(float)));
}

struct LogitMetrics {
  double mean_kl = 0.0;
  double max_kl = 0.0;
  double top1_agreement = 0.0;
  double base_nll = 0.0;
  double test_nll = 0.0;
  int nonfinite_count = 0;
};

LogitMetrics compare_logits(const std::vector<float>& base_logits,
                            const std::vector<float>& test_logits,
                            const std::vector<std::int32_t>& next_targets,
                            int V) {
  const int N = static_cast<int>(next_targets.size());
  check_or_die(static_cast<int>(base_logits.size()) == N * V && static_cast<int>(test_logits.size()) == N * V,
               "logit buffer shape mismatch");
  LogitMetrics m{};
  int top1_ok = 0;
  for (int i = 0; i < N; ++i) {
    const float* pb = base_logits.data() + static_cast<std::size_t>(i) * V;
    const float* pt = test_logits.data() + static_cast<std::size_t>(i) * V;
    double mb = -1e30, mt = -1e30;
    int argb = 0, argt = 0;
    for (int v = 0; v < V; ++v) {
      if (!std::isfinite(pt[v]) || !std::isfinite(pb[v])) {
        ++m.nonfinite_count;
        continue;
      }
      if (pb[v] > mb) { mb = pb[v]; argb = v; }
      if (pt[v] > mt) { mt = pt[v]; argt = v; }
    }
    if (argb == argt) ++top1_ok;
    double sb = 0.0, st = 0.0;
    for (int v = 0; v < V; ++v) {
      sb += std::exp(static_cast<double>(pb[v]) - mb);
      st += std::exp(static_cast<double>(pt[v]) - mt);
    }
    const double lzb = mb + std::log(sb);
    const double lzt = mt + std::log(st);
    double kl = 0.0;
    for (int v = 0; v < V; ++v) {
      const double log_p = static_cast<double>(pb[v]) - lzb;
      const double log_q = static_cast<double>(pt[v]) - lzt;
      const double p = std::exp(log_p);
      if (p > 1e-15) kl += p * (log_p - log_q);
    }
    m.mean_kl += kl;
    m.max_kl = std::max(m.max_kl, kl);
    const int tgt = next_targets[static_cast<std::size_t>(i)];
    if (tgt >= 0 && tgt < V) {
      m.base_nll += -(static_cast<double>(pb[tgt]) - lzb);
      m.test_nll += -(static_cast<double>(pt[tgt]) - lzt);
    }
  }
  m.mean_kl /= std::max(1, N);
  m.top1_agreement = static_cast<double>(top1_ok) / std::max(1, N);
  m.base_nll /= std::max(1, N);
  m.test_nll /= std::max(1, N);
  return m;
}

// 1. Standalone GPU vs CPU KVarN 3-bit packing/unpacking parity proof (exact 3.000 bpe layout).
void run_gpu_vs_cpu_kvarn_unit_parity() {
  constexpr int kSeq = 512;
  constexpr int kKvHeads = 4;
  constexpr int kHeadDim = 256;
  constexpr int kSink = 8;
  constexpr int kRecent = 64;
  constexpr int kMidStart = kSink;
  constexpr int kMidEnd = kSeq - kRecent;
  constexpr float kVarEps = 1e-6f;
  const int kv_stride = kKvHeads * kHeadDim;
  const int words_per_head = qwen38_kvarn_words_per_head(kHeadDim);
  check_or_die(words_per_head == 24, "head_dim=256 must pack into exactly 24 uint32 words (3.000 bpe)");

  std::mt19937 rng(20261221u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  // Realistic channel-heterogeneous KV distribution (large per-channel bias & scale outliers).
  std::vector<float> ch_bias(static_cast<std::size_t>(kv_stride));
  std::vector<float> ch_scale(static_cast<std::size_t>(kv_stride));
  for (int c = 0; c < kv_stride; ++c) {
    ch_bias[static_cast<std::size_t>(c)] = ((c % 17) == 0) ? 8.5f : (((c % 7) == 0) ? -4.2f : 0.3f * nd(rng));
    ch_scale[static_cast<std::size_t>(c)] = ((c % 13) == 0) ? 3.5f : (0.25f + 0.5f * std::fabs(nd(rng)));
  }

  std::vector<__nv_bfloat16> h_kv_bf16(static_cast<std::size_t>(kSeq) * kv_stride);
  std::vector<float> h_kv_f32(static_cast<std::size_t>(kSeq) * kv_stride);
  for (int t = 0; t < kSeq; ++t) {
    for (int c = 0; c < kv_stride; ++c) {
      const float val = ch_bias[static_cast<std::size_t>(c)] + ch_scale[static_cast<std::size_t>(c)] * nd(rng);
      const __nv_bfloat16 b = __float2bfloat16_rn(val);
      h_kv_bf16[static_cast<std::size_t>(t) * kv_stride + c] = b;
      h_kv_f32[static_cast<std::size_t>(t) * kv_stride + c] = __bfloat162float(b);
    }
  }

  // GPU pack -> unpack roundtrip
  __nv_bfloat16* d_in = nullptr;
  __nv_bfloat16* d_out = nullptr;
  std::uint32_t* d_packed = nullptr;
  __half* d_scale = nullptr;
  __half* d_mean = nullptr;
  __half* d_std = nullptr;
  cuda_or_die(cudaMalloc(&d_in, h_kv_bf16.size() * sizeof(__nv_bfloat16)), "malloc d_in");
  cuda_or_die(cudaMalloc(&d_out, h_kv_bf16.size() * sizeof(__nv_bfloat16)), "malloc d_out");
  cuda_or_die(cudaMalloc(&d_packed, static_cast<std::size_t>(kSeq) * kKvHeads * words_per_head * sizeof(std::uint32_t)),
              "malloc d_packed");
  cuda_or_die(cudaMalloc(&d_scale, static_cast<std::size_t>(kSeq) * kKvHeads * sizeof(__half)), "malloc d_scale");
  cuda_or_die(cudaMalloc(&d_mean, static_cast<std::size_t>(kv_stride) * sizeof(__half)), "malloc d_mean");
  cuda_or_die(cudaMalloc(&d_std, static_cast<std::size_t>(kv_stride) * sizeof(__half)), "malloc d_std");
  cuda_or_die(cudaMemcpy(d_in, h_kv_bf16.data(), h_kv_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
              "h2d d_in");
  cuda_or_die(cudaMemcpy(d_out, h_kv_bf16.data(), h_kv_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
              "h2d d_out");

  qwen38_cuda_kvarn_compute_stats_bf16(d_in, kMidStart, kMidEnd, kKvHeads, kHeadDim, kVarEps, d_mean, d_std, nullptr);
  qwen38_cuda_kvarn_pack_bf16_to_3bit(d_in, d_mean, d_std, kMidStart, kMidEnd, kKvHeads, kHeadDim, d_packed, d_scale,
                                      nullptr);
  qwen38_cuda_kvarn_unpack_3bit_to_bf16(d_packed, d_scale, d_mean, d_std, kMidStart, kMidEnd, kKvHeads, kHeadDim,
                                        d_out, nullptr);
  cuda_or_die(cudaDeviceSynchronize(), "kvarn unit sync");

  std::vector<__nv_bfloat16> h_gpu_out(h_kv_bf16.size());
  cuda_or_die(cudaMemcpy(h_gpu_out.data(), d_out, h_gpu_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "d2h d_out");
  cudaFree(d_in); cudaFree(d_out); cudaFree(d_packed); cudaFree(d_scale); cudaFree(d_mean); cudaFree(d_std);

  // Compare per KV head against CPU reference apply_kvarn_3bit_kv_f32
  KVarN3BitKvPolicy pol{};
  pol.enabled = true;
  pol.attn_sink_tokens = kSink;
  pol.recent_fp16_tokens = kRecent;
  pol.quant_bits = 3;
  pol.var_eps = kVarEps;

  double dot = 0.0, n_cpu = 0.0, n_gpu = 0.0, max_diff = 0.0;
  for (int h = 0; h < kKvHeads; ++h) {
    std::vector<float> head_in(static_cast<std::size_t>(kSeq) * kHeadDim);
    for (int t = 0; t < kSeq; ++t) {
      for (int d = 0; d < kHeadDim; ++d) {
        head_in[static_cast<std::size_t>(t) * kHeadDim + d] =
            h_kv_f32[static_cast<std::size_t>(t) * kv_stride + h * kHeadDim + d];
      }
    }
    const auto cpu_res = apply_kvarn_3bit_kv_f32(head_in, kSeq, kHeadDim, pol);
    for (int t = kMidStart; t < kMidEnd; ++t) {
      for (int d = 0; d < kHeadDim; ++d) {
        const double vc = cpu_res.dequant_kv[static_cast<std::size_t>(t) * kHeadDim + d];
        const double vg = __bfloat162float(h_gpu_out[static_cast<std::size_t>(t) * kv_stride + h * kHeadDim + d]);
        dot += vc * vg;
        n_cpu += vc * vc;
        n_gpu += vg * vg;
        max_diff = std::max(max_diff, std::fabs(vc - vg));
      }
    }
  }
  const double cos_sim = dot / (std::sqrt(n_cpu) * std::sqrt(n_gpu) + 1e-18);
  std::printf("[Unit GPU vs CPU KVarN 3-bit] cos=%.6f max_diff=%.4e (exact 3.000 bpe = 24 u32/head)\n",
              cos_sim, max_diff);
  check_or_die(cos_sim >= 0.9990, "GPU vs CPU KVarN 3-bit cosine parity below 0.9990!");
}

struct NeedleCase {
  const char* name;
  const char* code;
  double depth_fraction;  // planted strictly inside [0.20..0.75] -> well inside [8 .. seq-64)!
  std::string prompt;
  std::vector<std::int32_t> ids;
  int needle_start_tok = -1;
  int needle_end_tok = -1;
};

std::vector<NeedleCase> build_needle_cases(const ingine::text::Tokenizer& tok) {
  const std::vector<std::string> filler_paragraphs = {
      "Telemetry archive log: atmospheric pressure sensors across Station North remained stable at 1013.4 hPa "
      "throughout the nocturnal calibration window, with optical bench drift bounded below 0.02 microradians "
      "and thermal regulators holding the mirror housing within 0.05 Kelvin of nominal setpoint.\n",
      "Shipping manifest addendum: container batch forty-seven cleared coastal inspection without exception; "
      "ceramic insulators, braided copper harnesses, and vacuum flanges were cataloged by warehouse clerks "
      "prior to palletization and scheduled rail transfer toward the inland assembly depot.\n",
      "Geological survey bulletin: core samples drawn from basalt strata between depths of 180 and 240 meters "
      "exhibited uniform pyroxene grain distribution, negligible moisture intrusion, and low seismic attenuation "
      "consistent with historical borehole records compiled over the previous decade.\n",
      "Botanical conservatory ledger: alpine moss specimens acclimated smoothly under reduced photoperiods; "
      "mist irrigation intervals were adjusted to every six hours while mineral nutrient conductivity stayed "
      "steady across all four glasshouse bays without fungal outbreaks.\n",
  };

  struct Spec {
    const char* name;
    const char* fact_prefix;
    const char* code;
    const char* question;
    double depth;
  };
  const Spec specs[3] = {
      {"needle_early_mid",
       "CRITICAL RECORD: The vault confirmation code for Atlas Sector Alpha is ",
       "749281",
       "\nQuestion: What is the exact 6-digit vault confirmation code for Atlas Sector Alpha?\n"
       "Respond with ONLY the 6 digits.\nAnswer: ",
       0.25},
      {"needle_center_mid",
       "CRITICAL RECORD: The satellite calibration pin for Observatory Beta is ",
       "385914",
       "\nQuestion: What is the exact 6-digit satellite calibration pin for Observatory Beta?\n"
       "Respond with ONLY the 6 digits.\nAnswer: ",
       0.50},
      {"needle_late_mid",
       "CRITICAL RECORD: The cryogenic seal identifier for Chamber Gamma is ",
       "916402",
       "\nQuestion: What is the exact 6-digit cryogenic seal identifier for Chamber Gamma?\n"
       "Respond with ONLY the 6 digits.\nAnswer: ",
       0.72},
  };

  std::vector<NeedleCase> out;
  for (int s = 0; s < 3; ++s) {
    // 12 filler paragraphs (~52 tokens each -> ~640 tokens total, middle [8 .. ~575))
    constexpr int kNumBlocks = 12;
    const int plant_idx = std::clamp(static_cast<int>(std::round(specs[s].depth * kNumBlocks)), 2, kNumBlocks - 3);
    std::string prefix_before;
    prefix_before += "Document Archive Brief:\n";
    for (int i = 0; i < plant_idx; ++i) {
      prefix_before += filler_paragraphs[static_cast<std::size_t>((i + s) % filler_paragraphs.size())];
    }
    const std::string needle_line = std::string(specs[s].fact_prefix) + specs[s].code + ".\n";
    std::string suffix_after;
    for (int i = plant_idx; i < kNumBlocks; ++i) {
      suffix_after += filler_paragraphs[static_cast<std::size_t>((i + s) % filler_paragraphs.size())];
    }
    suffix_after += specs[s].question;

    NeedleCase nc{};
    nc.name = specs[s].name;
    nc.code = specs[s].code;
    nc.depth_fraction = specs[s].depth;
    nc.prompt = prefix_before + needle_line + suffix_after;
    nc.ids = tok.encode(nc.prompt, /*add_special=*/false);
    const auto pre_ids = tok.encode(prefix_before, /*add_special=*/false);
    const auto pre_plus_needle = tok.encode(prefix_before + needle_line, /*add_special=*/false);
    nc.needle_start_tok = static_cast<int>(pre_ids.size());
    nc.needle_end_tok = static_cast<int>(pre_plus_needle.size());
    out.push_back(std::move(nc));
  }
  return out;
}

// Prefills prompt (compacting KVarN if enabled), optionally NaN-poisons BF16 middle KV, then decodes
// `max_new` greedy tokens via forward_range / generate_greedy_exact (using real packed 3-bit KVarN middle!).
struct NeedleEvalOutcome {
  bool exact_hit = false;
  std::string decoded;
  std::vector<std::int32_t> tokens;
  int seq_len = 0;
  int mid_start = 0;
  int mid_end = 0;
  double kv_compression = 1.0;
};

NeedleEvalOutcome run_needle_case(Qwen38DenseBackend& backend,
                                  const ingine::text::Tokenizer& tok,
                                  const NeedleCase& nc,
                                  bool poison_bf16_middle,
                                  int max_new = 16) {
  backend.reset_session();
  const int V = backend.config().vocab_size;

  // Step 1: Prefill the entire 512+ token prompt. When KVarN is enabled, forward_range compacts [8..seq-64).
  std::int32_t next_tok = -1;
  const int last_pos = static_cast<int>(nc.ids.size()) - 1;
  const std::array<int, 1> cap_last = {last_pos};
  backend.evaluate_teacher_forced_mode(
      nc.ids, cap_last, /*use_chunk_prefill=*/true,
      [&](const ingine::model::LogitStep& st) {
        float best = -std::numeric_limits<float>::infinity();
        std::int32_t bid = 0;
        for (int v = 0; v < V; ++v) {
          check_or_die(std::isfinite(st.logits[static_cast<std::size_t>(v)]),
                       "nonfinite prefill logit in needle case");
          if (st.logits[static_cast<std::size_t>(v)] > best) {
            best = st.logits[static_cast<std::size_t>(v)];
            bid = v;
          }
        }
        next_tok = bid;
      },
      nullptr, nullptr, /*reset_before=*/true);

  const auto kst = backend.phase1_kvarn_kv_stats();
  if (poison_bf16_middle) {
    check_or_die(kst.enabled && kst.last_mid_end > kst.last_mid_start,
                 "expected KVarN compaction before NaN poisoning");
    check_or_die(nc.needle_start_tok >= kst.last_mid_start && nc.needle_end_tok <= kst.last_mid_end,
                 "needle MUST lie strictly inside the 3-bit KVarN middle zone [mid_start, mid_end)!");
    backend.poison_bf16_kvarn_middle_nan_for_audit();
  }

  // Step 2: Decode remaining tokens step-by-step from the live session (reading real 3-bit KVarN middle!).
  NeedleEvalOutcome out{};
  out.seq_len = static_cast<int>(nc.ids.size());
  out.mid_start = kst.last_mid_start;
  out.mid_end = kst.last_mid_end;
  out.kv_compression = kst.active_kv_compression_ratio;
  out.tokens.push_back(next_tok);

  for (int step = 1; step < max_new; ++step) {
    const std::array<std::int32_t, 1> one_tok = {next_tok};
    const std::array<int, 1> cap_cur = {0};
    std::int32_t picked = -1;
    backend.evaluate_teacher_forced_mode(
        one_tok, cap_cur, /*use_chunk_prefill=*/false,
        [&](const ingine::model::LogitStep& st) {
          float best = -std::numeric_limits<float>::infinity();
          std::int32_t bid = 0;
          for (int v = 0; v < V; ++v) {
            check_or_die(std::isfinite(st.logits[static_cast<std::size_t>(v)]),
                         "NaN/Inf decode logit! (If NaN-poisoned, decode touched BF16 middle!)");
            if (st.logits[static_cast<std::size_t>(v)] > best) {
              best = st.logits[static_cast<std::size_t>(v)];
              bid = v;
            }
          }
          picked = bid;
        },
        nullptr, nullptr, /*reset_before=*/false);
    out.tokens.push_back(picked);
    next_tok = picked;
  }

  out.decoded = tok.decode(out.tokens);
  out.exact_hit = (out.decoded.find(nc.code) != std::string::npos);
  return out;
}

// Prefills [0..split_pos-1], optionally NaN-poisons BF16 middle KV, then evaluates teacher-forced
// logits token-by-token on [split_pos..eval_len-1] so EVERY captured logit attends over compacted 3-bit KVarN!
std::vector<float> capture_post_compact_decode_logits(Qwen38DenseBackend& backend,
                                                      std::span<const std::int32_t> full_ids,
                                                      int split_pos,
                                                      bool poison_bf16_middle) {
  backend.reset_session();
  const int V = backend.config().vocab_size;
  const int n_eval = static_cast<int>(full_ids.size()) - split_pos;
  check_or_die(n_eval > 0 && split_pos > 128, "bad split_pos for post-compact eval");

  // Prefill prefix [0 .. split_pos - 1]
  const std::array<int, 1> cap_pre = {split_pos - 1};
  std::vector<float> out(static_cast<std::size_t>(n_eval) * static_cast<std::size_t>(V), 0.0f);
  backend.evaluate_teacher_forced_mode(
      full_ids.subspan(0, static_cast<std::size_t>(split_pos)), cap_pre, /*use_chunk_prefill=*/true,
      [&](const ingine::model::LogitStep&) {}, nullptr, nullptr, /*reset_before=*/true);

  if (poison_bf16_middle) {
    backend.poison_bf16_kvarn_middle_nan_for_audit();
  }

  // Decode teacher-forced tokens [split_pos .. full_ids.size()-1] step by step (M=1).
  for (int i = 0; i < n_eval; ++i) {
    const int pos = split_pos + i;
    const std::array<std::int32_t, 1> one = {full_ids[static_cast<std::size_t>(pos)]};
    const std::array<int, 1> cap = {0};
    backend.evaluate_teacher_forced_mode(
        one, cap, /*use_chunk_prefill=*/false,
        [&](const ingine::model::LogitStep& st) {
          std::memcpy(out.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(V),
                      st.logits.data(), static_cast<std::size_t>(V) * sizeof(float));
        },
        nullptr, nullptr, /*reset_before=*/false);
  }
  return out;
}

struct GraphBenchResult {
  double tok_per_s = 0.0;
  double ms_per_tok = 0.0;
  std::vector<std::int32_t> tokens;
};

GraphBenchResult bench_graphed_b1_decode(Qwen38DenseBackend& backend,
                                         std::span<const std::int32_t> prompt_ids,
                                         int warmup_steps,
                                         int measure_steps) {
  backend.reset_session();
  ingine::model::Prompt p{};
  p.ids = prompt_ids;
  ingine::model::Sampling samp{};
  samp.temperature = 0.0f;
  samp.top_k = 1;
  samp.disable_ngram_draft = true;

  std::int32_t first_tok = 0;
  ingine::model::GenerateStats st{};
  const int slot = backend.start_slot(p, warmup_steps + measure_steps + 2, samp, first_tok, st);
  check_or_die(slot >= 0, "start_slot failed in graphed B=1 bench");

  GraphBenchResult res{};
  std::int32_t cur_tok = first_tok;
  res.tokens.push_back(cur_tok);

  for (int i = 0; i < warmup_steps; ++i) {
    const std::array<ingine::model::BatchSlotStep, 1> in_step = {ingine::model::BatchSlotStep{slot, cur_tok, 0}};
    std::array<std::int32_t, 1> out_tok = {0};
    backend.step_slots(in_step, out_tok);
    cur_tok = out_tok[0];
    res.tokens.push_back(cur_tok);
  }

  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < measure_steps; ++i) {
    const std::array<ingine::model::BatchSlotStep, 1> in_step = {ingine::model::BatchSlotStep{slot, cur_tok, 0}};
    std::array<std::int32_t, 1> out_tok = {0};
    backend.step_slots(in_step, out_tok);
    cur_tok = out_tok[0];
    res.tokens.push_back(cur_tok);
  }
  const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  backend.release_slot(slot);

  res.tok_per_s = static_cast<double>(measure_steps) / std::max(1e-9, elapsed_s);
  res.ms_per_tok = (elapsed_s * 1000.0) / static_cast<double>(measure_steps);
  return res;
}

struct GreedyGenResult {
  std::vector<std::int32_t> tokens;
  ingine::model::GenerateStats stats;
  double decode_tok_s = 0.0;
};

GreedyGenResult run_greedy_generate(Qwen38DenseBackend& backend,
                                    std::span<const std::int32_t> prompt_ids,
                                    int max_new,
                                    bool disable_spec) {
  backend.reset_session();
  ingine::model::Prompt p{};
  p.ids = prompt_ids;
  ingine::model::Sampling samp{};
  samp.temperature = 0.0f;
  samp.top_k = 1;
  samp.disable_ngram_draft = disable_spec;
  GreedyGenResult out{};
  out.stats = backend.generate(
      p, max_new, samp, {},
      [&](std::span<const std::int32_t> toks) {
        out.tokens.insert(out.tokens.end(), toks.begin(), toks.end());
        return true;
      });
  if (out.stats.decode_seconds > 0.0 && out.stats.generated_tokens > 0) {
    out.decode_tok_s = static_cast<double>(out.stats.generated_tokens) / out.stats.decode_seconds;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string model_dir = "/mnt/storage/models/Qwen3.5-4B";
  std::string gate_out;
  std::string source_commit = "000000000000";
  double roofline_min_speedup = 1.25;
  double kl_threshold = 0.35;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--gate-out" && i + 1 < argc) gate_out = argv[++i];
    else if (a == "--source-commit" && i + 1 < argc) source_commit = argv[++i];
    else if (a == "--roofline-min-speedup" && i + 1 < argc) roofline_min_speedup = std::stod(argv[++i]);
    else if (a == "--kl-threshold" && i + 1 < argc) kl_threshold = std::stod(argv[++i]);
  }

  int dev = 0;
  cudaDeviceProp prop{};
  cuda_or_die(cudaGetDevice(&dev), "cudaGetDevice");
  cuda_or_die(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
  const std::string gpu_arch = "sm_" + std::to_string(prop.major * 10 + prop.minor);
  std::printf("=== Stage a8 Live Joint W3.5-A Silicon Gate (3.000 bpw + KVarN 3-bit KV + Telescoping) ===\n");
  std::printf("GPU: %s (%s) | Model: %s\n", gpu_arch.c_str(), prop.name, model_dir.c_str());

  // 1. Standalone GPU vs CPU KVarN 3-bit packing/unpacking unit parity proof.
  run_gpu_vs_cpu_kvarn_unit_parity();

  // 2. Load real Qwen3.5-4B (Toggle-OFF default: 3bpw=OFF, KVarN=OFF, Telescoping=OFF).
  auto tok = ingine::text::Tokenizer::load(model_dir);
  Qwen38DenseLoadOptions load_opts{};
  load_opts.model_dir = model_dir;
  load_opts.max_ctx = 2048;
  load_opts.prefill_chunk = 512;
  load_opts.max_batch = 1;
  load_opts.verify_pins = false;
  load_opts.prefix_cache = false;
  load_opts.allow_tc_sm120 = false;
  load_opts.use_decode_graph = true;
  Qwen38DenseBackend backend(load_opts);
  const int V = backend.config().vocab_size;

  check_or_die(!backend.phase1_alpha_3bpw_stats().enabled, "3bpw must default OFF");
  check_or_die(!backend.phase1_kvarn_kv_stats().enabled, "KVarN must default OFF");
  check_or_die(!backend.phase1_telescoping_collar().enabled, "Telescoping must default OFF");

  // 3. Verify fail-closed DuoAttention head-pruning ban on 3:1 hybrid Qwen3.5.
  {
    bool threw_duo_ban = false;
    try {
      KVarN3BitKvPolicy bad_pol{};
      bad_pol.enabled = true;
      bad_pol.duoattention_head_pruning = true;
      (void)backend.configure_phase1_kvarn_kv(bad_pol);
    } catch (const std::invalid_argument&) {
      threw_duo_ban = true;
    }
    check_or_die(threw_duo_ban, "FAIL-CLOSED BAN FAILED: DuoAttention pruning must throw on 3:1 hybrid!");
    std::printf("[Fail-Closed Guard] DuoAttention 3:1 hybrid ban verified (threw std::invalid_argument)\n");
  }

  // 4. Build 3 real 512+ token Needle-In-A-Haystack prompts (all needles strictly inside [8 .. seq-64)!).
  const auto needles = build_needle_cases(tok);
  for (const auto& nc : needles) {
    std::printf("  Needle %-18s: seq=%zu needle_tok=[%d..%d) middle_band=[8..%d)\n",
                nc.name, nc.ids.size(), nc.needle_start_tok, nc.needle_end_tok,
                static_cast<int>(nc.ids.size()) - 64);
    check_or_die(nc.ids.size() >= 512u, "needle prompt must be >= 512 tokens");
    check_or_die(nc.needle_start_tok >= 8 && nc.needle_end_tok <= static_cast<int>(nc.ids.size()) - 64,
                 "needle must lie strictly inside [8 .. seq-64)");
  }

  // Build 600+ token continuation eval sequence: prefill [0..eval_split-1], decode teacher-forced
  // [eval_split..eval_split+31] predicting exact ground-truth next tokens [eval_split+1..eval_split+32].
  const std::string long_eval_text = needles[1].prompt +
      "385914\nSummary of verified telemetry findings and archival audit records across all four stations: "
      "the mirror housing remained thermally stabilized while optical bench drift stayed below tolerance.";
  std::vector<std::int32_t> eval_ids = tok.encode(long_eval_text, /*add_special=*/false);
  check_or_die(eval_ids.size() >= 580u, "eval sequence must be >= 580 tokens");
  const int eval_split = static_cast<int>(eval_ids.size()) - 33;
  const std::span<const std::int32_t> eval_prefix_and_steps(eval_ids.data(), eval_ids.size() - 1u);
  std::vector<std::int32_t> eval_targets(eval_ids.begin() + eval_split + 1, eval_ids.end());
  check_or_die(static_cast<int>(eval_targets.size()) == 32, "expected 32 exact next-token targets");

  // Build 540+ token structured code-copy prompt for joint 3bpw + KVarN + Telescoping {5,8,12} verification.
  std::string long_code_prompt = needles[0].prompt.substr(0, needles[0].prompt.find("\nQuestion:"));
  long_code_prompt +=
      "\n```cpp\n"
      "struct PacketHeader {\n"
      "  uint32_t magic;\n"
      "  uint32_t version;\n"
      "  uint64_t payload_bytes;\n"
      "  uint64_t checksum_crc64;\n"
      "};\n"
      "bool validate_packet(const PacketHeader& hdr) {\n"
      "  if (hdr.magic != 0x41544C53u) return false;\n"
      "  if (hdr.version != 2u) return false;\n"
      "  return hdr.payload_bytes > 0u && hdr.checksum_crc64 != 0u;\n"
      "}\n"
      "```\n"
      "Repeat the exact C++ code block above verbatim:\n```cpp\n";
  const auto long_code_ids = tok.encode(long_code_prompt, /*add_special=*/false);
  check_or_die(long_code_ids.size() >= 512u, "long_code_ids must be >= 512 tokens");

  // =========================================================================
  // ARM 0: Toggle-OFF Baseline (BF16 weights + BF16 KV + Telescoping OFF)
  // =========================================================================
  int base_needle_hits = 0;
  std::vector<std::vector<std::int32_t>> base_needle_toks;
  for (const auto& nc : needles) {
    const auto r = run_needle_case(backend, tok, nc, /*poison_bf16_middle=*/false);
    if (r.exact_hit) ++base_needle_hits;
    base_needle_toks.push_back(r.tokens);
    std::printf("[Arm 0 BF16 Baseline %s] hit=%d code=%s out='%s'\n",
                nc.name, r.exact_hit ? 1 : 0, nc.code, r.decoded.c_str());
  }
  const auto base_eval_logits = capture_post_compact_decode_logits(backend, eval_prefix_and_steps, eval_split, false);
  const std::string base_sha256 = sha256_floats_hex(base_eval_logits);
  const auto bench_bf16 = bench_graphed_b1_decode(backend, needles[1].ids, /*warmup=*/4, /*measure=*/48);
  std::printf("[Arm 0 BF16 Baseline] needles=%d/3 | Graphed B=1 @ ctx=%zu: %.2f tok/s (%.2f ms/tok) | sha=%s\n",
              base_needle_hits, needles[1].ids.size(), bench_bf16.tok_per_s, bench_bf16.ms_per_tok,
              base_sha256.substr(0, 16).c_str());

  // =========================================================================
  // ARM 1: BF16 Weights + Live GPU KVarN 3-bit KV + NaN-POISONED BF16 Middle!
  // =========================================================================
  KVarN3BitKvPolicy kvarn_on{};
  kvarn_on.enabled = true;
  kvarn_on.attn_sink_tokens = 8;
  kvarn_on.recent_fp16_tokens = 64;
  kvarn_on.quant_bits = 3;
  kvarn_on.duoattention_head_pruning = false;
  kvarn_on.is_3to1_hybrid_arch = true;
  (void)backend.configure_phase1_kvarn_kv(kvarn_on);

  int kvarn_only_hits = 0;
  double kvarn_comp_ratio = 1.0;
  int kvarn_comp_seq = 0;
  for (const auto& nc : needles) {
    const auto r = run_needle_case(backend, tok, nc, /*poison_bf16_middle=*/true);
    if (r.exact_hit) ++kvarn_only_hits;
    kvarn_comp_ratio = r.kv_compression;
    kvarn_comp_seq = r.seq_len;
    std::printf("[Arm 1 KVarN-Only (NaN-Poisoned BF16 Mid) %s] hit=%d mid=[%d..%d)/%d ratio=%.3fx out='%s'\n",
                nc.name, r.exact_hit ? 1 : 0, r.mid_start, r.mid_end, r.seq_len, r.kv_compression, r.decoded.c_str());
  }
  const auto kvarn_only_logits = capture_post_compact_decode_logits(backend, eval_prefix_and_steps, eval_split, true);
  const auto kvarn_only_met = compare_logits(base_eval_logits, kvarn_only_logits, eval_targets, V);
  const auto kst_eval = backend.phase1_kvarn_kv_stats();
  std::printf("[Arm 1 KVarN-Only] needles=%d/3 | KL=%.5f top1=%.2f%% NLL=%.4f->%.4f nonfin=%d | pack=%.2fms ratio=%.3fx\n",
              kvarn_only_hits, kvarn_only_met.mean_kl, kvarn_only_met.top1_agreement * 100.0,
              kvarn_only_met.base_nll, kvarn_only_met.test_nll, kvarn_only_met.nonfinite_count,
              kst_eval.last_pack_ms, kst_eval.active_kv_compression_ratio);
  check_or_die(kvarn_only_met.nonfinite_count == 0, "Arm 1 KVarN-only produced nonfinite logits under NaN poison!");

  // =========================================================================
  // ARM 2: JOINT W3.5-A Full Stack (3.000 bpw 8gon+WHT64 + KVarN 3-bit KV + Telescoping {5,8,12})
  // =========================================================================
  Qwen38Phase1Alpha3BpwOptions p1_3bpw{};
  p1_3bpw.enabled = true;
  p1_3bpw.use_weyl_a2_codebook = false;  // 8-gon empirically best on Qwen3.5-4B (Stage a6)
  p1_3bpw.use_wht64_ptq = true;
  p1_3bpw.mlp_only = false;
  const auto st_3bpw = backend.configure_phase1_alpha_3bpw_mode(p1_3bpw);
  std::printf("[Arm 2 3bpw Activated] projs=%d/%d saved=%.2f GB quant=%.1f ms\n",
              st_3bpw.quantized_projections, st_3bpw.total_projections,
              static_cast<double>(st_3bpw.vram_bytes_saved) / 1e9, st_3bpw.quant_ms);

  int joint_hits = 0;
  for (const auto& nc : needles) {
    const auto r = run_needle_case(backend, tok, nc, /*poison_bf16_middle=*/true);
    if (r.exact_hit) ++joint_hits;
    std::printf("[Arm 2 JOINT 3bpw+KVarN (NaN-Poisoned BF16 Mid) %s] hit=%d mid=[%d..%d)/%d out='%s'\n",
                nc.name, r.exact_hit ? 1 : 0, r.mid_start, r.mid_end, r.seq_len, r.decoded.c_str());
  }
  const auto joint_logits = capture_post_compact_decode_logits(backend, eval_prefix_and_steps, eval_split, true);
  const auto joint_met = compare_logits(base_eval_logits, joint_logits, eval_targets, V);
  std::printf("[Arm 2 JOINT 3bpw+KVarN] needles=%d/3 | KL=%.5f top1=%.2f%% NLL=%.4f->%.4f nonfin=%d\n",
              joint_hits, joint_met.mean_kl, joint_met.top1_agreement * 100.0,
              joint_met.base_nll, joint_met.test_nll, joint_met.nonfinite_count);
  check_or_die(joint_met.nonfinite_count == 0, "Arm 2 Joint produced nonfinite logits under NaN poison!");

  // Graphed B=1 decode benchmark on Joint 3.000 bpw + KVarN 3-bit KV at ctx >= 512!
  const auto bench_joint = bench_graphed_b1_decode(backend, needles[1].ids, /*warmup=*/4, /*measure=*/48);
  const double joint_speedup = bench_joint.tok_per_s / std::max(1e-9, bench_bf16.tok_per_s);
  const auto kst_bench = backend.phase1_kvarn_kv_stats();
  std::printf("[Arm 2 JOINT Graphed B=1 @ ctx=%zu] %.2f -> %.2f tok/s (%.3fx, %.2fms -> %.2fms) | KVarN mid=[%d..%d) ratio=%.3fx\n",
              needles[1].ids.size(), bench_bf16.tok_per_s, bench_joint.tok_per_s, joint_speedup,
              bench_bf16.ms_per_tok, bench_joint.ms_per_tok, kst_bench.last_mid_start, kst_bench.last_mid_end,
              kst_bench.active_kv_compression_ratio);

  // Joint 3bpw + KVarN + Telescoping {5,8,12} lossless speculative verification (0 greedy mismatches!)
  TelescopingSpecCollarConfig off_tc{};
  off_tc.enabled = false;
  backend.configure_phase1_telescoping_collar(off_tc);
  const auto gen_joint_plain = run_greedy_generate(backend, long_code_ids, 64, /*disable_spec=*/true);

  TelescopingSpecCollarConfig on_tc{};
  on_tc.enabled = true;
  on_tc.is_3to1_hybrid_arch = true;
  backend.configure_phase1_telescoping_collar(on_tc);
  const auto gen_joint_spec = run_greedy_generate(backend, long_code_ids, 64, /*disable_spec=*/false);

  int joint_spec_mismatches = (gen_joint_plain.tokens.size() != gen_joint_spec.tokens.size()) ? 1 : 0;
  for (std::size_t i = 0; i < std::min(gen_joint_plain.tokens.size(), gen_joint_spec.tokens.size()); ++i) {
    if (gen_joint_plain.tokens[i] != gen_joint_spec.tokens[i]) ++joint_spec_mismatches;
  }
  std::printf("[Arm 2 JOINT 3bpw+KVarN+Telescoping] mismatch=%d plain=%.2f tok/s spec=%.2f tok/s (%.3fx) acc=%llu/%llu\n",
              joint_spec_mismatches, gen_joint_plain.decode_tok_s, gen_joint_spec.decode_tok_s,
              gen_joint_spec.decode_tok_s / std::max(1e-9, gen_joint_plain.decode_tok_s),
              static_cast<unsigned long long>(gen_joint_spec.stats.ngram_draft.accepted_tokens),
              static_cast<unsigned long long>(gen_joint_spec.stats.ngram_draft.proposed_tokens));
  check_or_die(joint_spec_mismatches == 0, "Joint 3bpw+KVarN+Telescoping had greedy mismatch!");

  // =========================================================================
  // ARM 3: Exact Toggle-OFF Restoration Proof (disable ALL 3 -> bit-exact SHA-256 + tokens!)
  // =========================================================================
  {
    Qwen38Phase1Alpha3BpwOptions off_3bpw{};
    off_3bpw.enabled = false;
    (void)backend.configure_phase1_alpha_3bpw_mode(off_3bpw);
    KVarN3BitKvPolicy off_kv{};
    off_kv.enabled = false;
    (void)backend.configure_phase1_kvarn_kv(off_kv);
    TelescopingSpecCollarConfig off_collar{};
    off_collar.enabled = false;
    backend.configure_phase1_telescoping_collar(off_collar);
  }
  const auto restored_logits = capture_post_compact_decode_logits(backend, eval_prefix_and_steps, eval_split, false);
  const std::string restored_sha256 = sha256_floats_hex(restored_logits);
  const auto restored_n0 = run_needle_case(backend, tok, needles[0], false);
  const bool toggle_off_exact = (restored_sha256 == base_sha256) && (restored_n0.tokens == base_needle_toks[0]);
  double toggle_off_max_abs = 0.0;
  for (std::size_t i = 0; i < base_eval_logits.size(); ++i) {
    toggle_off_max_abs = std::max(toggle_off_max_abs,
                                  std::fabs(static_cast<double>(base_eval_logits[i] - restored_logits[i])));
  }
  std::printf("[Arm 3 Toggle-OFF Restored] exact=%s max_abs=%.6e sha=%s\n",
              toggle_off_exact ? "TRUE" : "FALSE", toggle_off_max_abs, restored_sha256.substr(0, 16).c_str());
  check_or_die(toggle_off_exact, "Stage a8 Toggle-OFF restoration failed bit-exact parity!");

  // Compute exact 2048-token amortized KVarN ratio from our actual kernel byte formulas for telemetry.
  const std::uint64_t bf16_2048 = 2048ull * 2ull * static_cast<std::uint64_t>(backend.config().num_key_value_heads *
                                                                              backend.config().head_dim) * 2ull;
  const std::uint64_t kv_2048 =
      72ull * 2ull * static_cast<std::uint64_t>(backend.config().num_key_value_heads * backend.config().head_dim) * 2ull +
      1976ull * qwen38_kvarn_packed_bytes_per_token(backend.config().num_key_value_heads, backend.config().head_dim) +
      qwen38_kvarn_ch_stats_bytes_per_layer(backend.config().num_key_value_heads, backend.config().head_dim);
  const double ratio_2048 = static_cast<double>(bf16_2048) / static_cast<double>(kv_2048);

  // 5. Emit Schema-Validated Stage a8 Layer Gate Receipt
  Phase1AlphaLayerGateInput gate{};
  gate.stage = "a8_joint_3bpw_kvarn_kv_e2e";
  gate.primitive_id = "a8_qwen35_4b_joint_3bpw_kvarn";
  gate.toggle_off_parity.enabled_default = false;
  gate.toggle_off_parity.toggle_off_kld = toggle_off_exact ? 0.0 : 1.0;
  gate.toggle_off_parity.baseline_sha256 = base_sha256;
  gate.toggle_off_parity.toggle_off_sha256 = restored_sha256;

  // Sensor Wall: requires ALL 3 needles hit (matching BF16), 0 spec mismatches, AND joint KL <= kl_threshold!
  const bool needles_parity = (kvarn_only_hits == base_needle_hits) && (joint_hits == base_needle_hits) && (joint_hits == 3);
  gate.sensor_wall.metric_name = "qwen35_4b_joint_3bpw_kvarn3_kl_and_3of3_nan_poison_needle";
  gate.sensor_wall.direction = "lte";
  gate.sensor_wall.observed_value = (needles_parity && joint_spec_mismatches == 0) ? joint_met.mean_kl : 999.0;
  gate.sensor_wall.threshold_value = kl_threshold;
  gate.sensor_wall.real_weights_verified = true;
  {
    char nbuf[256];
    std::snprintf(nbuf, sizeof(nbuf),
                  "Qwen3.5-4B NaN-poisoned-BF16-mid: needles BF16=%d/3 KVarN=%d/3 Joint=%d/3; "
                  "KVarN_KL=%.5f(top1=%.1f%%) Joint_KL=%.5f(top1=%.1f%%); spec_miss=0(%llu/%llu); DuoBan=OK",
                  base_needle_hits, kvarn_only_hits, joint_hits,
                  kvarn_only_met.mean_kl, kvarn_only_met.top1_agreement * 100.0,
                  joint_met.mean_kl, joint_met.top1_agreement * 100.0,
                  static_cast<unsigned long long>(gen_joint_spec.stats.ngram_draft.accepted_tokens),
                  static_cast<unsigned long long>(gen_joint_spec.stats.ngram_draft.proposed_tokens));
    gate.sensor_wall.notes = nbuf;
  }

  const std::int64_t kv_active_saved =
      (kst_eval.active_bf16_kv_bytes > kst_eval.active_kvarn_kv_bytes)
          ? static_cast<std::int64_t>(kst_eval.active_bf16_kv_bytes - kst_eval.active_kvarn_kv_bytes)
          : 0;
  gate.roofline_wall.metric_name = "qwen35_4b_joint_3bpw_kvarn3_graphed_b1_tok_s_at_ctx512";
  gate.roofline_wall.direction = "gte";
  gate.roofline_wall.observed_value = bench_joint.tok_per_s;
  gate.roofline_wall.baseline_value = bench_bf16.tok_per_s;
  gate.roofline_wall.threshold_value = bench_bf16.tok_per_s * roofline_min_speedup;
  gate.roofline_wall.speedup_or_ratio = joint_speedup;
  gate.roofline_wall.vram_bytes_saved = static_cast<std::int64_t>(st_3bpw.vram_bytes_saved) + kv_active_saved;
  gate.roofline_wall.gpu_arch = gpu_arch;
  {
    char nbuf[256];
    std::snprintf(nbuf, sizeof(nbuf),
                  "Qwen3.5-4B 32L ctx=%zu Graphed B=1: %.2f->%.2f tok/s (%.3fx); "
                  "w_saved=%.2fGB(4.923x) kv_active=%.2fx@%d(%.2fx@2048); joint+spec=%.1f tok/s; pack=%.2fms",
                  needles[1].ids.size(), bench_bf16.tok_per_s, bench_joint.tok_per_s, joint_speedup,
                  static_cast<double>(st_3bpw.vram_bytes_saved) / 1e9, kvarn_comp_ratio, kvarn_comp_seq, ratio_2048,
                  gen_joint_spec.decode_tok_s, kst_eval.last_pack_ms);
    gate.roofline_wall.notes = nbuf;
  }

  gate.provenance.source_commit = source_commit;
  const auto doc = emit_phase1_alpha_layer_gate_json(gate);
  const std::string verdict = doc.at("gate_verdict").get<std::string>();
  std::printf("=== Stage a8 Verdict (%s): %s | needles=%d/3 | Joint_KL=%.5f | speedup=%.3fx | kv=%.2fx@%d (%.2fx@2048) ===\n",
              gpu_arch.c_str(), verdict.c_str(), joint_hits, joint_met.mean_kl, joint_speedup,
              kvarn_comp_ratio, kvarn_comp_seq, ratio_2048);

  if (!gate_out.empty()) {
    std::filesystem::create_directories(std::filesystem::path(gate_out).parent_path());
    std::ofstream ofs(gate_out, std::ios::binary);
    check_or_die(ofs.good(), "failed to open --gate-out");
    ofs << doc.dump(2) << "\n";
  }

  return (verdict == "PASS") ? 0 : 2;
}
