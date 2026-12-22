// SPDX-License-Identifier: Apache-2.0
#include "ingine/phase1_alpha_stage_a3.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ingine::phase1 {

// ============================================================================
// A3.1: KVarN (2026) Per-Channel Variance-Norm 3-Bit KV + DuoAttention 3:1 Ban
// ============================================================================

void validate_kvarn_kv_policy(const KVarN3BitKvPolicy& policy) {
  if (policy.is_3to1_hybrid_arch && policy.duoattention_head_pruning) {
    throw std::invalid_argument(
        "FAIL-CLOSED BAN (Wave-3 G6): zero-shot DuoAttention head pruning is banned on 3:1 Hybrid "
        "Linear+Full architectures (collapsed needle recall 9/9 -> 2/9); use KVarN 3-bit KV instead.");
  }
  if (policy.attn_sink_tokens < 0 || policy.recent_fp16_tokens < 0) {
    throw std::invalid_argument("KVarN attn_sink_tokens and recent_fp16_tokens must be >= 0");
  }
  if (policy.quant_bits < 2 || policy.quant_bits > 8) {
    throw std::invalid_argument("KVarN quant_bits must be in [2, 8]");
  }
  if (!std::isfinite(policy.var_eps) || policy.var_eps <= 0.0f) {
    throw std::invalid_argument("KVarN var_eps must be finite > 0");
  }
}

KVarNQuantizedKvResult apply_kvarn_3bit_kv_f32(std::span<const float> kv, int seq_len, int head_dim,
                                               const KVarN3BitKvPolicy& policy) {
  validate_kvarn_kv_policy(policy);
  if (seq_len <= 0 || head_dim <= 0 ||
      kv.size() != static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(head_dim)) {
    throw std::invalid_argument("apply_kvarn_3bit_kv_f32 shape mismatch");
  }

  KVarNQuantizedKvResult res;
  res.dequant_kv.assign(kv.begin(), kv.end());
  if (!policy.enabled) {
    res.fp16_kept_tokens = seq_len;
    res.int3_quant_tokens = 0;
    res.effective_bits_per_elem = 16.0;
    return res;  // Strict Toggle-OFF exact identity
  }

  const int mid_start = std::min(seq_len, policy.attn_sink_tokens);
  const int mid_end = std::max(mid_start, seq_len - policy.recent_fp16_tokens);
  const int mid_n = mid_end - mid_start;
  res.int3_quant_tokens = mid_n;
  res.fp16_kept_tokens = seq_len - mid_n;

  if (mid_n <= 0) {
    res.effective_bits_per_elem = 16.0;
    return res;
  }

  // Per-channel mean & standard deviation over middle quantized tokens
  std::vector<double> ch_mean(static_cast<std::size_t>(head_dim), 0.0);
  std::vector<double> ch_std(static_cast<std::size_t>(head_dim), 1.0);
  for (int t = mid_start; t < mid_end; ++t) {
    const std::size_t row = static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim);
    for (int c = 0; c < head_dim; ++c) {
      ch_mean[static_cast<std::size_t>(c)] += static_cast<double>(kv[row + static_cast<std::size_t>(c)]);
    }
  }
  const double inv_n = 1.0 / static_cast<double>(mid_n);
  for (int c = 0; c < head_dim; ++c) {
    ch_mean[static_cast<std::size_t>(c)] *= inv_n;
  }
  for (int t = mid_start; t < mid_end; ++t) {
    const std::size_t row = static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim);
    for (int c = 0; c < head_dim; ++c) {
      const double diff = static_cast<double>(kv[row + static_cast<std::size_t>(c)]) -
                          ch_mean[static_cast<std::size_t>(c)];
      ch_std[static_cast<std::size_t>(c)] += diff * diff;
    }
  }
  for (int c = 0; c < head_dim; ++c) {
    ch_std[static_cast<std::size_t>(c)] =
        std::sqrt(ch_std[static_cast<std::size_t>(c)] * inv_n + static_cast<double>(policy.var_eps));
  }

  const int qmax = (1 << (policy.quant_bits - 1)) - 1;  // 3 for 3-bit symmetric [-3..+3]
  for (int t = mid_start; t < mid_end; ++t) {
    const std::size_t row = static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim);
    double max_abs_z = 0.0;
    for (int c = 0; c < head_dim; ++c) {
      const double z = (static_cast<double>(kv[row + static_cast<std::size_t>(c)]) -
                        ch_mean[static_cast<std::size_t>(c)]) /
                       ch_std[static_cast<std::size_t>(c)];
      const double az = std::fabs(z);
      if (az > max_abs_z) max_abs_z = az;
    }
    const double scale = (max_abs_z > 1e-12) ? (max_abs_z / static_cast<double>(qmax)) : 1.0;
    for (int c = 0; c < head_dim; ++c) {
      const double z = (static_cast<double>(kv[row + static_cast<std::size_t>(c)]) -
                        ch_mean[static_cast<std::size_t>(c)]) /
                       ch_std[static_cast<std::size_t>(c)];
      const double q = std::clamp(std::round(z / scale), static_cast<double>(-qmax), static_cast<double>(qmax));
      const double z_hat = q * scale;
      res.dequant_kv[row + static_cast<std::size_t>(c)] =
          static_cast<float>(z_hat * ch_std[static_cast<std::size_t>(c)] + ch_mean[static_cast<std::size_t>(c)]);
    }
  }

  // Amortized bit budget: FP16 sink+recent + 3-bit payload + FP16 per-token scale + 2x FP16 channel stats
  const double total_elems = static_cast<double>(seq_len) * static_cast<double>(head_dim);
  const double bits_fp16_kept = static_cast<double>(res.fp16_kept_tokens) * static_cast<double>(head_dim) * 16.0;
  const double bits_quant = static_cast<double>(mid_n) * (static_cast<double>(head_dim) * policy.quant_bits + 16.0) +
                            static_cast<double>(head_dim) * 32.0;
  res.effective_bits_per_elem = (bits_fp16_kept + bits_quant) / total_elems;
  return res;
}

// ============================================================================
// A3.2: Exact Involutive Orthonormal WHT64 (PTQ ONLY)
// ============================================================================

std::vector<float> apply_wht64_f32(std::span<const float> x, bool enabled) {
  if (x.empty() || (x.size() % 64u) != 0u) {
    throw std::invalid_argument("apply_wht64_f32 requires non-empty input with size % 64 == 0");
  }
  std::vector<float> out(x.begin(), x.end());
  if (!enabled) {
    return out;  // Bit-exact Toggle-OFF / QAT bypass
  }
  const std::size_t n_blocks = x.size() / 64u;
  for (std::size_t b = 0; b < n_blocks; ++b) {
    float* blk = out.data() + b * 64u;
    for (std::size_t stride = 1u; stride < 64u; stride <<= 1u) {
      for (std::size_t i = 0; i < 64u; i += stride * 2u) {
        for (std::size_t j = 0; j < stride; ++j) {
          const float u = blk[i + j];
          const float v = blk[i + j + stride];
          blk[i + j] = u + v;
          blk[i + j + stride] = u - v;
        }
      }
    }
    for (std::size_t i = 0; i < 64u; ++i) {
      blk[i] *= 0.125f;  // 1 / sqrt(64)
    }
  }
  return out;
}

// ============================================================================
// A3.3: Middle-Layer Locked Zero-Sum Collar ISA
// ============================================================================

CollarExecutionPlan select_zerosum_middle_collar_plan(
    const ZeroSumMiddleCollarConfig& cfg,
    int layer_idx,
    float max_prob,
    float token_entropy,
    bool win_close_early_exit,
    int requested_blend_slot) noexcept {
  CollarExecutionPlan p;
  p.kv_write_required = true;  // INVARIANT: 0 KV holes across ALL layers & opcodes
  if (!cfg.enabled || !std::isfinite(max_prob) || !std::isfinite(token_entropy)) {
    p.opcode = CollarOpcode::Pass;
    p.run_ffn = true;
    p.run_loop2 = false;
    p.rmsnorm_depth_slot = 0;
    return p;
  }

  // HARD MIDDLE-LAYER LOCK (G4): 0x1 SKIP_FFN_LEAF is ONLY permitted in [skip_layer_min..skip_layer_max]
  const bool in_middle_band = (layer_idx >= cfg.skip_layer_min && layer_idx <= cfg.skip_layer_max);
  if (in_middle_band && max_prob >= cfg.skip_maxp_thresh) {
    p.opcode = CollarOpcode::SkipFfnLeaf;
    p.run_ffn = false;  // Skip FFN leaf ONLY; Attention + KV write ALWAYS executes!
    p.run_loop2 = false;
    p.rmsnorm_depth_slot = 0;
    return p;
  }

  if (token_entropy >= cfg.imply_ent_thresh && !win_close_early_exit) {
    if (cfg.enable_blend_init && requested_blend_slot >= 0 &&
        requested_blend_slot < static_cast<int>(kBlendInitSlots)) {
      p.opcode = CollarOpcode::BlendInit;
      p.run_blend_init = true;
      p.blend_slot = requested_blend_slot;
    } else {
      p.opcode = CollarOpcode::LoopSubset;
    }
    p.run_ffn = true;
    p.run_loop2 = true;
    p.rmsnorm_depth_slot = 1;
    return p;
  }

  p.opcode = CollarOpcode::Pass;
  p.run_ffn = true;
  p.run_loop2 = false;
  p.rmsnorm_depth_slot = 0;
  return p;
}

// ============================================================================
// A3.4: Lossless TelescopingSeedSpreader Speculative Collar
// ============================================================================

TelescopingSeedSpreaderSpecCollar::TelescopingSeedSpreaderSpecCollar(const TelescopingSpecCollarConfig& cfg)
    : cfg_(cfg) {
  if (cfg_.min_match_order == 0u || cfg_.max_match_order < cfg_.min_match_order) {
    throw std::invalid_argument("TelescopingSeedSpreader invalid match order bounds");
  }
  reset();
}

void TelescopingSeedSpreaderSpecCollar::reset() noexcept {
  rung_idx_ = 0;
  total_drafted_ = 0u;
  total_accepted_ = 0u;
}

TelescopingDraftProposal TelescopingSeedSpreaderSpecCollar::propose(
    std::span<const std::int32_t> history) const {
  TelescopingDraftProposal out;
  if (!cfg_.enabled || history.size() <= cfg_.min_match_order) {
    return out;  // Toggle-OFF or insufficient history -> stock 1-tok greedy
  }

  const std::size_t n = history.size();
  const std::size_t max_ord = std::min(cfg_.max_match_order, n - 1u);

  // Longest-match-first exact suffix search (0.0 MB draft VRAM, zero modulo-hash collisions)
  std::size_t best_pos = n;
  std::size_t best_ord = 0u;
  for (std::size_t ord = max_ord; ord >= cfg_.min_match_order; --ord) {
    // Search backward for most recent exact occurrence of history[n-ord .. n-1]
    for (std::size_t pos = n - ord; pos-- > 0u;) {
      bool match = true;
      for (std::size_t j = 0; j < ord; ++j) {
        if (history[pos + j] != history[n - ord + j]) {
          match = false;
          break;
        }
      }
      if (match && pos + ord < n) {
        best_pos = pos;
        best_ord = ord;
        break;
      }
    }
    if (best_ord > 0u) break;
    if (ord == cfg_.min_match_order) break;
  }

  if (best_ord == 0u) {
    return out;
  }

  // Stage a3 + W3.5-B: on 3:1 hybrid LLMs use empirically calibrated {5, 8, 12} ladder on match_n>=3
  // (1.389x overall, 1.889x code, 0/640 mismatches on real Qwen3.5-4B); otherwise {1, 3, 5, 12}.
  int rung_k = 0;
  if (cfg_.is_3to1_hybrid_arch && best_ord >= 3u) {
    const int hyb_idx = std::clamp(rung_idx_, 0, 2);
    rung_k = cfg_.hybrid_rungs[static_cast<std::size_t>(hyb_idx)];
  } else {
    const int eff_rung_idx = std::clamp(rung_idx_, 0, 3);
    rung_k = cfg_.mesh_rungs[static_cast<std::size_t>(eff_rung_idx)];
  }
  const std::size_t avail = n - (best_pos + best_ord);
  const std::size_t emit_n = std::min<std::size_t>(static_cast<std::size_t>(rung_k), avail);

  out.rung_k = rung_k;
  out.matched_order = best_ord;
  out.draft_tokens.reserve(emit_n);
  for (std::size_t i = 0; i < emit_n; ++i) {
    out.draft_tokens.push_back(history[best_pos + best_ord + i]);
  }
  return out;
}

TelescopingVerifyOutcome TelescopingSeedSpreaderSpecCollar::verify_and_advance(
    const TelescopingDraftProposal& proposal,
    std::span<const std::int32_t> target_greedy) {
  if (target_greedy.size() != proposal.draft_tokens.size() + 1u) {
    throw std::invalid_argument("target_greedy must have size draft_tokens.size() + 1");
  }

  TelescopingVerifyOutcome res;
  res.drafted_count = static_cast<int>(proposal.draft_tokens.size());
  total_drafted_ += static_cast<std::uint64_t>(res.drafted_count);

  int accepted = 0;
  for (std::size_t i = 0; i < proposal.draft_tokens.size(); ++i) {
    if (proposal.draft_tokens[i] == target_greedy[i]) {
      res.committed_tokens.push_back(proposal.draft_tokens[i]);
      ++accepted;
    } else {
      // Exact lossless rejection: commit target's true greedy token and stop
      res.committed_tokens.push_back(target_greedy[i]);
      break;
    }
  }
  const int max_idx = cfg_.is_3to1_hybrid_arch ? 2 : 3;
  if (accepted == res.drafted_count) {
    // All draft tokens accepted -> also commit bonus token!
    res.committed_tokens.push_back(target_greedy[proposal.draft_tokens.size()]);
    if (res.drafted_count > 0 && rung_idx_ < max_idx) {
      ++rung_idx_;
    }
  } else {
    rung_idx_ = std::max(0, rung_idx_ - 1);
  }

  res.accepted_count = accepted;
  res.next_rung_idx = rung_idx_;
  total_accepted_ += static_cast<std::uint64_t>(accepted);
  return res;
}

// ============================================================================
// Stage a7 (W10-11G): Fail-Closed 3.000 bpw WHT64+8-gon PTQ Eligibility Guard
// ============================================================================

Phase1Alpha3BpwPtqVerdict check_phase1_3bpw_ptq_eligibility(
    std::string_view model_family,
    bool has_qat_or_flea_weights,
    bool allow_experimental_ptq_override) {
  std::string lower;
  lower.reserve(model_family.size());
  for (char c : model_family) {
    lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
  }
  Phase1Alpha3BpwPtqVerdict v{};
  if (has_qat_or_flea_weights) {
    v.allowed = true;
    v.requires_qat_or_fleas = false;
    v.reason = "QAT/Flea 3.000 bpw weights verified eligible across model families";
    return v;
  }
  if (lower == "qwen3_5" || lower == "qwen3_5_text" || lower == "qwen38" || lower == "qwen38-dense") {
    v.allowed = true;
    v.requires_qat_or_fleas = false;
    v.empirical_kl_nats = 0.21625;
    v.reason = "W10-11G + Stage a6 verified: Qwen3.5 3.000 bpw WHT64+8-gon PTQ clean (KL 0.216..0.343)";
    return v;
  }
  if (lower == "qwen2" || lower == "qwen2_5" || lower == "qwen2.5") {
    v.allowed = true;
    v.requires_qat_or_fleas = false;
    v.empirical_kl_nats = 0.45974;
    v.reason = "W10-11G verified: Qwen2/2.5 3.000 bpw WHT64+8-gon PTQ eligible (KL 0.460)";
    return v;
  }
  if (lower == "llama" || lower == "llama3" || lower == "llama_3") {
    v.requires_qat_or_fleas = true;
    v.empirical_kl_nats = 1.66017;
    if (allow_experimental_ptq_override) {
      v.allowed = true;
      v.reason = "WARNING: explicit override bypassing W10-11G Llama-3 3bpw PTQ cliff (KL=1.660, PPL 48.8->266.1)";
    } else {
      v.allowed = false;
      v.reason = "FAIL-CLOSED BAN (W10-11G): raw 3.000 bpw PTQ on Llama-3 collapses PPL (48.77->266.06, "
                 "KL=1.66017 = 7.6x worse than Qwen3.5-4B); requires QAT/Flea weights.";
    }
    return v;
  }
  v.requires_qat_or_fleas = true;
  if (allow_experimental_ptq_override) {
    v.allowed = true;
    v.reason = "WARNING: explicit override enabling unverified 3.000 bpw PTQ on model family '" + lower + "'";
  } else {
    v.allowed = false;
    v.reason = "FAIL-CLOSED BAN (W10-11G): unverified model family '" + lower +
               "' is not certified for raw 3.000 bpw PTQ without QAT/Flea weights.";
  }
  return v;
}

void validate_phase1_3bpw_ptq_eligibility(
    std::string_view model_family,
    bool has_qat_or_flea_weights,
    bool allow_experimental_ptq_override) {
  const auto v = check_phase1_3bpw_ptq_eligibility(
      model_family, has_qat_or_flea_weights, allow_experimental_ptq_override);
  if (!v.allowed) {
    throw std::invalid_argument(v.reason);
  }
}

}  // namespace ingine::phase1
