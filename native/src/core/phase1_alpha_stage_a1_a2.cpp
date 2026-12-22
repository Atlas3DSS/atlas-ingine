// SPDX-License-Identifier: Apache-2.0
#include "ingine/phase1_alpha_stage_a1_a2.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ingine::phase1 {

// ============================================================================
// Stage a1: Separate RMSNorm Slot per Loop Depth + Gated Loop-2
// ============================================================================

LoopDepthRmsNormTable::LoopDepthRmsNormTable(const LoopDepthRmsNormConfig& cfg) : cfg_(cfg) {
  if (cfg_.n_layers <= 0 || cfg_.max_loop_depths <= 0 || cfg_.hidden_dim <= 0) {
    throw std::invalid_argument("LoopDepthRmsNormTable requires positive n_layers, max_loop_depths, hidden_dim");
  }
  if (!std::isfinite(cfg_.eps) || cfg_.eps <= 0.0f) {
    throw std::invalid_argument("LoopDepthRmsNormTable requires finite eps > 0");
  }
  const std::size_t total =
      static_cast<std::size_t>(cfg_.n_layers) * static_cast<std::size_t>(cfg_.max_loop_depths) *
      static_cast<std::size_t>(cfg_.hidden_dim);
  slots_.assign(total, 1.0f);
}

void LoopDepthRmsNormTable::set_slot_gamma(int layer_idx, int depth_slot, std::span<const float> gamma) {
  if (layer_idx < 0 || layer_idx >= cfg_.n_layers) {
    throw std::invalid_argument("layer_idx out of range");
  }
  if (depth_slot < 0 || depth_slot >= cfg_.max_loop_depths) {
    throw std::invalid_argument("depth_slot out of range");
  }
  if (static_cast<int>(gamma.size()) != cfg_.hidden_dim) {
    throw std::invalid_argument("gamma size mismatch");
  }
  const std::size_t offset =
      (static_cast<std::size_t>(layer_idx) * static_cast<std::size_t>(cfg_.max_loop_depths) +
       static_cast<std::size_t>(depth_slot)) *
      static_cast<std::size_t>(cfg_.hidden_dim);
  for (int i = 0; i < cfg_.hidden_dim; ++i) {
    if (!std::isfinite(gamma[static_cast<std::size_t>(i)])) {
      throw std::invalid_argument("non-finite gamma weight rejected");
    }
    slots_[offset + static_cast<std::size_t>(i)] = gamma[static_cast<std::size_t>(i)];
  }
}

std::span<const float> LoopDepthRmsNormTable::select_gamma(int layer_idx, int depth_slot) const {
  if (layer_idx < 0 || layer_idx >= cfg_.n_layers) {
    throw std::invalid_argument("layer_idx out of range");
  }
  // Toggle-OFF or Pass-1 ALWAYS selects depth_slot 0 -> pass1_invariance_diff == 0.0!
  const int eff_depth = (!cfg_.enabled || depth_slot <= 0)
                            ? 0
                            : std::min(depth_slot, cfg_.max_loop_depths - 1);
  const std::size_t offset =
      (static_cast<std::size_t>(layer_idx) * static_cast<std::size_t>(cfg_.max_loop_depths) +
       static_cast<std::size_t>(eff_depth)) *
      static_cast<std::size_t>(cfg_.hidden_dim);
  return std::span<const float>(slots_.data() + offset, static_cast<std::size_t>(cfg_.hidden_dim));
}

std::vector<float> LoopDepthRmsNormTable::apply_rmsnorm(int layer_idx, int depth_slot,
                                                        std::span<const float> x) const {
  if (static_cast<int>(x.size()) != cfg_.hidden_dim) {
    throw std::invalid_argument("input hidden_dim mismatch in apply_rmsnorm");
  }
  const auto gamma = select_gamma(layer_idx, depth_slot);
  double sq_sum = 0.0;
  for (int i = 0; i < cfg_.hidden_dim; ++i) {
    const double v = static_cast<double>(x[static_cast<std::size_t>(i)]);
    sq_sum += v * v;
  }
  const double inv_rms = 1.0 / std::sqrt(sq_sum / static_cast<double>(cfg_.hidden_dim) + static_cast<double>(cfg_.eps));
  std::vector<float> out(static_cast<std::size_t>(cfg_.hidden_dim), 0.0f);
  for (int i = 0; i < cfg_.hidden_dim; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    out[idx] = static_cast<float>(static_cast<double>(x[idx]) * inv_rms * static_cast<double>(gamma[idx]));
  }
  return out;
}

Loop2GateDecision evaluate_loop2_gate(const Loop2GateConfig& cfg, float token_entropy,
                                      bool win_close_fired, float win_close_conf) noexcept {
  Loop2GateDecision d;
  if (!cfg.enabled) {
    d.run_loop2 = false;
    d.reason = "toggle_off";
    return d;
  }
  if (!std::isfinite(token_entropy) || token_entropy < cfg.entropy_threshold) {
    d.run_loop2 = false;
    d.reason = "low_entropy_pass1_sufficient";
    return d;
  }
  if (win_close_fired && std::isfinite(win_close_conf) && win_close_conf >= cfg.win_close_early_exit_conf) {
    d.run_loop2 = false;
    d.skipped_by_win_close = true;
    d.reason = "win_close_early_exit";
    return d;
  }
  d.run_loop2 = true;
  d.reason = "high_entropy_loop2";
  return d;
}

// ============================================================================
// Stage a2: Bidirectional Collar Opcode ISA + 4-Slot r=4 BLEND_INIT
// ============================================================================

CollarExecutionPlan select_collar_plan(const CollarIsaConfig& cfg, float token_entropy,
                                       bool win_close_early_exit, int requested_blend_slot) noexcept {
  CollarExecutionPlan p;
  p.kv_write_required = true;  // INVARIANT: 0 KV holes across ALL opcodes
  if (!cfg.enabled || !std::isfinite(token_entropy)) {
    p.opcode = CollarOpcode::Pass;
    p.run_ffn = true;
    p.run_loop2 = false;
    p.run_blend_init = false;
    p.rmsnorm_depth_slot = 0;
    return p;
  }
  if (token_entropy <= cfg.skip_ffn_max_entropy) {
    p.opcode = CollarOpcode::SkipFfnLeaf;
    p.run_ffn = false;  // Skip FFN leaf ONLY; Attention + KV write stays true!
    p.run_loop2 = false;
    p.rmsnorm_depth_slot = 0;
    return p;
  }
  if (token_entropy >= cfg.loop_subset_min_entropy && !win_close_early_exit) {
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

void BlendInitRank4Table::init_zeros(int h) {
  if (h <= 0) throw std::invalid_argument("BlendInitRank4Table requires hidden_dim > 0");
  hidden_dim = h;
  for (std::size_t s = 0; s < kBlendInitSlots; ++s) {
    u_mats[s].assign(static_cast<std::size_t>(h) * kBlendInitRank, 0.0f);
    v_mats[s].assign(kBlendInitRank * static_cast<std::size_t>(h), 0.0f);
  }
}

std::vector<float> BlendInitRank4Table::apply(std::span<const float> h, int slot, float scale,
                                              bool enabled) const {
  if (static_cast<int>(h.size()) != hidden_dim) {
    throw std::invalid_argument("BlendInitRank4Table hidden_dim mismatch");
  }
  std::vector<float> out(h.begin(), h.end());
  if (!enabled || slot < 0 || slot >= static_cast<int>(kBlendInitSlots) || scale == 0.0f) {
    return out;  // Bit-exact Toggle-OFF identity
  }
  const auto& u = u_mats[static_cast<std::size_t>(slot)];
  const auto& v = v_mats[static_cast<std::size_t>(slot)];
  std::array<double, kBlendInitRank> proj{};
  for (std::size_t r = 0; r < kBlendInitRank; ++r) {
    double dot = 0.0;
    const std::size_t row_off = r * static_cast<std::size_t>(hidden_dim);
    for (int j = 0; j < hidden_dim; ++j) {
      dot += static_cast<double>(v[row_off + static_cast<std::size_t>(j)]) *
             static_cast<double>(h[static_cast<std::size_t>(j)]);
    }
    proj[r] = dot;
  }
  for (int i = 0; i < hidden_dim; ++i) {
    double delta = 0.0;
    const std::size_t u_off = static_cast<std::size_t>(i) * kBlendInitRank;
    for (std::size_t r = 0; r < kBlendInitRank; ++r) {
      delta += static_cast<double>(u[u_off + r]) * proj[r];
    }
    out[static_cast<std::size_t>(i)] = static_cast<float>(static_cast<double>(h[static_cast<std::size_t>(i)]) +
                                                          static_cast<double>(scale) * delta);
  }
  return out;
}

// ============================================================================
// Stage a2: M43 Persistent Distant-Copy 5-gram + Causal Ville e-Process Head
// ============================================================================

M43PersistentDistantCopyVilleHead::M43PersistentDistantCopyVilleHead(const M43VilleConfig& cfg)
    : cfg_(cfg) {
  if (cfg_.ngram_order == 0u) {
    throw std::invalid_argument("M43 ngram_order must be >= 1");
  }
  if (!std::isfinite(cfg_.copy_sharpness) || cfg_.copy_sharpness <= 0.0 || cfg_.copy_sharpness >= 1.0) {
    throw std::invalid_argument("M43 copy_sharpness must be in (0, 1)");
  }
  if (!std::isfinite(cfg_.ville_eta) || cfg_.ville_eta <= 0.0 || cfg_.ville_eta > 1.0) {
    throw std::invalid_argument("M43 ville_eta must be in (0, 1]");
  }
  if (!std::isfinite(cfg_.fixed_share) || cfg_.fixed_share < 0.0 || cfg_.fixed_share >= 1.0) {
    throw std::invalid_argument("M43 fixed_share must be in [0, 1)");
  }
  reset();
}

void M43PersistentDistantCopyVilleHead::reset() noexcept {
  history_.clear();
  ctx_last_pos_.clear();
  w_base_ = 0.5;
  w_copy_ = 0.5;
  log_wealth_base_ = 0.0;
  log_wealth_copy_ = 0.0;
  hits_total_ = 0u;
  hits_correct_ = 0u;
}

std::uint64_t M43PersistentDistantCopyVilleHead::hash_ctx(std::span<const std::int32_t> ctx) noexcept {
  std::uint64_t h = 14695981039346656037ULL ^ static_cast<std::uint64_t>(ctx.size());
  for (std::int32_t t : ctx) {
    h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(t));
    h *= 1099511628211ULL;
  }
  return h;
}

M43Prediction M43PersistentDistantCopyVilleHead::query_distant_copy() const noexcept {
  M43Prediction pred;
  pred.ville_copy_weight = cfg_.enabled ? w_copy_ : 0.0;
  if (!cfg_.enabled || history_.size() < cfg_.ngram_order) {
    return pred;
  }
  const std::size_t n = history_.size();
  const std::span<const std::int32_t> tail(history_.data() + (n - cfg_.ngram_order), cfg_.ngram_order);
  const std::uint64_t key = hash_ctx(tail);
  const auto it = ctx_last_pos_.find(key);
  if (it == ctx_last_pos_.end()) {
    return pred;
  }
  const std::size_t pos = it->second;
  if (pos + cfg_.ngram_order >= n) {
    return pred;
  }
  // Exact context verification (hash is index accelerator only, zero collision corruption!)
  for (std::size_t i = 0; i < cfg_.ngram_order; ++i) {
    if (history_[pos + i] != tail[i]) {
      return pred;
    }
  }
  const std::size_t dist = n - pos;
  if (dist < cfg_.min_distant_gap) {
    return pred;
  }
  pred.distant_hit = true;
  pred.predicted_token = history_[pos + cfg_.ngram_order];
  pred.copy_distance = dist;
  return pred;
}

std::vector<double> M43PersistentDistantCopyVilleHead::mix_probabilities(
    std::span<const double> base_probs, M43Prediction* out_pred) const {
  if (base_probs.empty()) {
    throw std::invalid_argument("base_probs must be non-empty");
  }
  std::vector<double> out(base_probs.begin(), base_probs.end());
  const M43Prediction pred = query_distant_copy();
  if (out_pred != nullptr) {
    *out_pred = pred;
  }
  if (!cfg_.enabled || !pred.distant_hit || pred.predicted_token < 0 ||
      static_cast<std::size_t>(pred.predicted_token) >= base_probs.size()) {
    return out;  // Strict Toggle-OFF / miss identity (0.000000 KLD)
  }
  const std::size_t v = base_probs.size();
  const double bg = (v > 1u) ? ((1.0 - cfg_.copy_sharpness) / static_cast<double>(v - 1u)) : 1.0;
  double sum = 0.0;
  for (std::size_t i = 0; i < v; ++i) {
    const double p_copy = (i == static_cast<std::size_t>(pred.predicted_token)) ? cfg_.copy_sharpness : bg;
    out[i] = w_base_ * base_probs[i] + w_copy_ * p_copy;
    sum += out[i];
  }
  if (sum > 0.0) {
    const double inv = 1.0 / sum;
    for (double& p : out) p *= inv;
  }
  return out;
}

void M43PersistentDistantCopyVilleHead::observe_and_update(std::int32_t actual_token,
                                                           std::span<const double> base_probs) {
  if (cfg_.enabled && !base_probs.empty() && actual_token >= 0 &&
      static_cast<std::size_t>(actual_token) < base_probs.size()) {
    M43Prediction pred;
    const auto mixed = mix_probabilities(base_probs, &pred);
    if (pred.distant_hit) {
      ++hits_total_;
      if (pred.predicted_token == actual_token) {
        ++hits_correct_;
      }
      const std::size_t v = base_probs.size();
      const double bg = (v > 1u) ? ((1.0 - cfg_.copy_sharpness) / static_cast<double>(v - 1u)) : 1.0;
      const double p_base = std::max(base_probs[static_cast<std::size_t>(actual_token)], 1e-12);
      const double p_copy = (actual_token == pred.predicted_token) ? cfg_.copy_sharpness : bg;
      const double p_mix = std::max(mixed[static_cast<std::size_t>(actual_token)], 1e-12);

      // Exact valid Ville e-value under p_mix: E_{p_mix}[(1 - eta) + eta * (p_i / p_mix)] == 1
      const double e_base = (1.0 - cfg_.ville_eta) + cfg_.ville_eta * (p_base / p_mix);
      const double e_copy = (1.0 - cfg_.ville_eta) + cfg_.ville_eta * (p_copy / p_mix);
      log_wealth_base_ += std::log(std::max(e_base, 1e-9));
      log_wealth_copy_ += std::log(std::max(e_copy, 1e-9));

      // Fixed-share convex mix prevents wealth extinction across regime shifts
      const double m = std::max(log_wealth_base_, log_wealth_copy_);
      const double rb = std::exp(log_wealth_base_ - m);
      const double rc = std::exp(log_wealth_copy_ - m);
      const double rs = rb + rc;
      w_base_ = (1.0 - cfg_.fixed_share) * (rb / rs) + cfg_.fixed_share * 0.5;
      w_copy_ = (1.0 - cfg_.fixed_share) * (rc / rs) + cfg_.fixed_share * 0.5;
      log_wealth_base_ = std::log(std::max(w_base_, 1e-12));
      log_wealth_copy_ = std::log(std::max(w_copy_, 1e-12));
    }
  }

  // Strictly causal F_{t-1} index insertion AFTER observation (persistent, zero epoch eviction)
  const std::size_t n = history_.size();
  if (n >= cfg_.ngram_order) {
    const std::span<const std::int32_t> ctx(history_.data() + (n - cfg_.ngram_order), cfg_.ngram_order);
    ctx_last_pos_[hash_ctx(ctx)] = n - cfg_.ngram_order;
  }
  history_.push_back(actual_token);
}

}  // namespace ingine::phase1
