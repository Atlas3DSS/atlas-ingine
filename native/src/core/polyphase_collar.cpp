// SPDX-License-Identifier: Apache-2.0
#include "ingine/atlas_polyphase_collar.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ingine::phase1 {

namespace {
constexpr double kTwoPi = 6.283185307179586476925286766559;
}  // namespace

const char* polyphase_mode_name(PolyphaseMode mode) noexcept {
  switch (mode) {
    case PolyphaseMode::Off: return "OFF";
    case PolyphaseMode::ParallelMixture: return "PARALLEL_MIXTURE";
    case PolyphaseMode::SequentialLimitCycle: return "SEQUENTIAL_LIMIT_CYCLE";
  }
  return "UNKNOWN";
}

float polyphase_rms(std::span<const float> x, float eps) {
  if (x.empty()) {
    throw std::invalid_argument("polyphase_rms: empty vector");
  }
  if (!std::isfinite(eps) || eps <= 0.0f) {
    throw std::invalid_argument("polyphase_rms: eps must be finite > 0");
  }
  double sq = 0.0;
  for (float v : x) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("polyphase_rms: non-finite input");
    }
    const double dv = static_cast<double>(v);
    sq += dv * dv;
  }
  return static_cast<float>(std::sqrt(sq / static_cast<double>(x.size()) + static_cast<double>(eps)));
}

void polyphase_rms_norm(std::span<const float> x, std::span<float> out, float eps) {
  if (x.size() != out.size() || x.empty()) {
    throw std::invalid_argument("polyphase_rms_norm: size mismatch");
  }
  const float r = polyphase_rms(x, eps);
  const float inv_r = 1.0f / r;
  for (std::size_t i = 0; i < x.size(); ++i) {
    out[i] = x[i] * inv_r;
  }
}

void polyphase_log_softmax(std::span<const float> logits, std::span<float> out_log_probs) {
  if (logits.empty() || logits.size() != out_log_probs.size()) {
    throw std::invalid_argument("polyphase_log_softmax: size mismatch");
  }
  double max_v = -std::numeric_limits<double>::infinity();
  for (float v : logits) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("polyphase_log_softmax: non-finite logit");
    }
    max_v = std::max(max_v, static_cast<double>(v));
  }
  double sum_exp = 0.0;
  for (float v : logits) {
    sum_exp += std::exp(static_cast<double>(v) - max_v);
  }
  const double lse = max_v + std::log(sum_exp);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    out_log_probs[i] = static_cast<float>(static_cast<double>(logits[i]) - lse);
  }
}

float polyphase_sigmoid(float z) noexcept {
  if (!std::isfinite(z)) return 0.0f;
  if (z >= 0.0f) {
    const double ez = std::exp(-static_cast<double>(z));
    return static_cast<float>(1.0 / (1.0 + ez));
  }
  const double ez = std::exp(static_cast<double>(z));
  return static_cast<float>(ez / (1.0 + ez));
}

AppendixELossResult compute_appendix_e_loss(std::span<const float> log_p0,
                                            std::span<const float> log_p2,
                                            std::span<const float> log_pK,
                                            float gate_prob, int target_token_id,
                                            float lam_gate, float rho) {
  if (log_p0.empty() || log_p0.size() != log_p2.size() || log_p0.size() != log_pK.size()) {
    throw std::invalid_argument("compute_appendix_e_loss: vocab size mismatch");
  }
  if (target_token_id < 0 || static_cast<std::size_t>(target_token_id) >= log_p0.size()) {
    throw std::invalid_argument("compute_appendix_e_loss: target_token_id out of range");
  }
  if (!std::isfinite(gate_prob) || gate_prob < 0.0f || gate_prob > 1.0f ||
      !std::isfinite(lam_gate) || lam_gate < 0.0f || !std::isfinite(rho) || rho < 0.0f || rho > 1.0f) {
    throw std::invalid_argument("compute_appendix_e_loss: invalid scalar hyperparameter");
  }
  const std::size_t tid = static_cast<std::size_t>(target_token_id);
  AppendixELossResult r;
  r.nll0 = -static_cast<double>(log_p0[tid]);
  r.nll2 = -static_cast<double>(log_p2[tid]);
  r.nllK = -static_cast<double>(log_pK[tid]);
  r.gate_prob = gate_prob;
  const double g = static_cast<double>(gate_prob);
  r.l_all = 0.25 * r.nll0 + 0.25 * r.nll2 + 0.50 * r.nllK;
  r.l_gate = (1.0 - g) * r.nll0 + g * r.nllK + static_cast<double>(lam_gate) * g;
  r.loss_total = (1.0 - static_cast<double>(rho)) * r.l_all + static_cast<double>(rho) * r.l_gate;
  return r;
}

PolyphaseCollarHead::PolyphaseCollarHead(const PolyphaseCollarConfig& cfg) : cfg_(cfg) {
  if (cfg_.d_model <= 0) {
    throw std::invalid_argument("PolyphaseCollarHead: d_model must be > 0");
  }
  if (cfg_.k_phases < 2) {
    throw std::invalid_argument("PolyphaseCollarHead: k_phases must be >= 2");
  }
  if (cfg_.mode == PolyphaseMode::ParallelMixture && (cfg_.k_phases % 2) != 0) {
    throw std::invalid_argument("PolyphaseCollarHead: ParallelMixture requires even k_phases >= 2");
  }
  if (!std::isfinite(cfg_.eps) || cfg_.eps <= 0.0f || !std::isfinite(cfg_.phi0_rad) ||
      !std::isfinite(cfg_.gate_threshold) || cfg_.gate_threshold < 0.0f || cfg_.gate_threshold > 1.0f) {
    throw std::invalid_argument("PolyphaseCollarHead: invalid eps/phi0/gate_threshold");
  }
  phase_a_.assign(static_cast<std::size_t>(cfg_.d_model), 0.0f);
  phase_b_.assign(static_cast<std::size_t>(cfg_.d_model), 0.0f);
  gate_w_.assign(static_cast<std::size_t>(cfg_.d_model), 0.0f);
}

void PolyphaseCollarHead::validate_finite_vec(std::span<const float> v, const char* name) const {
  if (static_cast<int>(v.size()) != cfg_.d_model) {
    throw std::invalid_argument(std::string("PolyphaseCollarHead: size mismatch for ") + name);
  }
  for (float x : v) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument(std::string("PolyphaseCollarHead: non-finite value in ") + name);
    }
  }
}

void PolyphaseCollarHead::set_phase_basis(std::span<const float> phase_a, std::span<const float> phase_b) {
  validate_finite_vec(phase_a, "phase_a");
  validate_finite_vec(phase_b, "phase_b");
  phase_a_.assign(phase_a.begin(), phase_a.end());
  phase_b_.assign(phase_b.begin(), phase_b.end());
}

void PolyphaseCollarHead::set_res_scale(float res_scale) {
  if (!std::isfinite(res_scale)) {
    throw std::invalid_argument("PolyphaseCollarHead: non-finite res_scale");
  }
  res_scale_ = res_scale;
}

void PolyphaseCollarHead::set_gate_params(std::span<const float> gate_w, float gate_c) {
  validate_finite_vec(gate_w, "gate_w");
  if (!std::isfinite(gate_c)) {
    throw std::invalid_argument("PolyphaseCollarHead: non-finite gate_c");
  }
  gate_w_.assign(gate_w.begin(), gate_w.end());
  gate_c_ = gate_c;
}

float PolyphaseCollarHead::evaluate_gate(std::span<const float> h_base) const {
  validate_finite_vec(h_base, "h_base");
  const float rms = polyphase_rms(h_base, cfg_.eps);
  const double inv_rms = 1.0 / static_cast<double>(rms);
  double dot = 0.0;
  for (int i = 0; i < cfg_.d_model; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    dot += (static_cast<double>(h_base[idx]) * inv_rms) * static_cast<double>(gate_w_[idx]);
  }
  return polyphase_sigmoid(static_cast<float>(dot + static_cast<double>(gate_c_)));
}

void PolyphaseCollarHead::compute_phase_shift(std::span<const float> h_state, int phase_idx,
                                              std::span<float> out_shift) const {
  validate_finite_vec(h_state, "h_state");
  if (static_cast<int>(out_shift.size()) != cfg_.d_model) {
    throw std::invalid_argument("compute_phase_shift: out_shift size mismatch");
  }
  const float rms = polyphase_rms(h_state, cfg_.eps);
  const double angle = static_cast<double>(cfg_.phi0_rad) +
                       kTwoPi * static_cast<double>(phase_idx) / static_cast<double>(cfg_.k_phases);
  const float ca = static_cast<float>(std::cos(angle));
  const float sa = static_cast<float>(std::sin(angle));
  for (int i = 0; i < cfg_.d_model; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    out_shift[idx] = rms * (ca * phase_a_[idx] + sa * phase_b_[idx]);
  }
}

void PolyphaseCollarHead::logsumexp_mix(const std::vector<std::vector<float>>& log_probs_list,
                                        std::vector<float>& out_mix) {
  const std::size_t K = log_probs_list.size();
  const std::size_t V = log_probs_list[0].size();
  const double log_k = std::log(static_cast<double>(K));
  out_mix.resize(V);
  for (std::size_t v = 0; v < V; ++v) {
    double max_lp = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k) {
      max_lp = std::max(max_lp, static_cast<double>(log_probs_list[k][v]));
    }
    double sum_e = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      sum_e += std::exp(static_cast<double>(log_probs_list[k][v]) - max_lp);
    }
    out_mix[v] = static_cast<float>(max_lp + std::log(sum_e) - log_k);
  }
}

PolyphaseOutput PolyphaseCollarHead::forward_parallel(std::span<const float> h_base,
                                                      const BlockFn& block_fn,
                                                      const DecodeFn& decode_fn) const {
  validate_finite_vec(h_base, "h_base");
  if ((cfg_.k_phases % 2) != 0) {
    throw std::invalid_argument("forward_parallel: requires even k_phases >= 2");
  }

  PolyphaseOutput out;
  out.kv_write_required = true;

  // Compute base distribution p_0 = softmax(decode_fn(h_base))
  const std::vector<float> logits0 = decode_fn(h_base);
  if (logits0.empty()) {
    throw std::invalid_argument("forward_parallel: empty logits from decode_fn");
  }
  const std::size_t V = logits0.size();
  out.log_p0.resize(V);
  polyphase_log_softmax(logits0, out.log_p0);
  out.decode_calls_executed = 1;

  // STRICT Toggle-OFF == 0.0 bypass
  if (!cfg_.enabled || cfg_.mode == PolyphaseMode::Off) {
    out.toggle_active = false;
    out.effective_mode = PolyphaseMode::Off;
    out.gate_prob = 0.0f;
    out.phase_blocks_executed = 0;
    out.log_p2 = out.log_p0;
    out.log_pK = out.log_p0;
    if (cfg_.compute_logit_avg_control) out.log_p_logit_avg = out.log_p0;
    return out;
  }

  out.toggle_active = true;
  out.effective_mode = PolyphaseMode::ParallelMixture;
  out.gate_prob = evaluate_gate(h_base);

  // Appendix E hard inference skip: 0 phase block/decode evaluations when g <= gate_threshold
  if (cfg_.hard_eval_skip && out.gate_prob <= cfg_.gate_threshold) {
    out.gate_skipped = true;
    out.phase_blocks_executed = 0;
    out.log_p2 = out.log_p0;
    out.log_pK = out.log_p0;
    if (cfg_.compute_logit_avg_control) out.log_p_logit_avg = out.log_p0;
    return out;
  }

  const int K = cfg_.k_phases;
  const int D = cfg_.d_model;
  std::vector<float> shift(static_cast<std::size_t>(D), 0.0f);
  std::vector<float> h_shifted(static_cast<std::size_t>(D), 0.0f);
  std::vector<float> h_in(static_cast<std::size_t>(D), 0.0f);
  std::vector<float> h_sum(static_cast<std::size_t>(D), 0.0f);
  std::vector<float> h_raw(static_cast<std::size_t>(D), 0.0f);
  std::vector<float> h_k(static_cast<std::size_t>(D), 0.0f);

  std::vector<std::vector<float>> lps_k(static_cast<std::size_t>(K), std::vector<float>(V, 0.0f));
  std::vector<double> logits_sum;
  if (cfg_.compute_logit_avg_control) {
    logits_sum.assign(V, 0.0);
  }

  for (int k = 0; k < K; ++k) {
    compute_phase_shift(h_base, k, shift);
    for (int i = 0; i < D; ++i) {
      h_shifted[static_cast<std::size_t>(i)] = h_base[static_cast<std::size_t>(i)] + shift[static_cast<std::size_t>(i)];
    }
    polyphase_rms_norm(h_shifted, h_in, cfg_.eps);
    const std::vector<float> delta = block_fn(h_in, k);
    validate_finite_vec(delta, "block_fn_delta");
    ++out.phase_blocks_executed;

    for (int i = 0; i < D; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      h_sum[idx] = h_base[idx] + res_scale_ * delta[idx];
    }
    polyphase_rms_norm(h_sum, h_raw, cfg_.eps);
    if (cfg_.apply_gate_to_state) {
      for (int i = 0; i < D; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        h_k[idx] = h_base[idx] + out.gate_prob * (h_raw[idx] - h_base[idx]);
      }
    } else {
      h_k = h_raw;
    }

    const std::vector<float> logits_k = decode_fn(h_k);
    if (logits_k.size() != V) {
      throw std::invalid_argument("forward_parallel: decode_fn vocab size drifted");
    }
    ++out.decode_calls_executed;
    polyphase_log_softmax(logits_k, lps_k[static_cast<std::size_t>(k)]);
    if (cfg_.compute_logit_avg_control) {
      for (std::size_t v = 0; v < V; ++v) {
        logits_sum[v] += static_cast<double>(logits_k[v]);
      }
    }
  }

  // Eq. (5) exact probability-space marginalization inside log
  logsumexp_mix(lps_k, out.log_pK);
  // Opposite phase pair (0, K/2) for Appendix E L_all
  const std::vector<std::vector<float>> pair_lps = {lps_k[0], lps_k[static_cast<std::size_t>(K / 2)]};
  logsumexp_mix(pair_lps, out.log_p2);

  if (cfg_.compute_logit_avg_control) {
    std::vector<float> avg_logits(V, 0.0f);
    const double inv_k = 1.0 / static_cast<double>(K);
    for (std::size_t v = 0; v < V; ++v) {
      avg_logits[v] = static_cast<float>(logits_sum[v] * inv_k);
    }
    out.log_p_logit_avg.resize(V);
    polyphase_log_softmax(avg_logits, out.log_p_logit_avg);
  }
  return out;
}

PolyphaseOutput PolyphaseCollarHead::forward_sequential_limit_cycle(
    std::span<const float> h_entry, const BlockFn& round_block_fn,
    const DecodeFn& decode_fn) const {
  validate_finite_vec(h_entry, "h_entry");
  const int K = cfg_.k_phases;
  const int D = cfg_.d_model;

  PolyphaseOutput out;
  out.kv_write_required = true;

  std::vector<float> h_cur(h_entry.begin(), h_entry.end());
  std::vector<float> h_in(static_cast<std::size_t>(D), 0.0f);
  std::vector<float> h_sum(static_cast<std::size_t>(D), 0.0f);
  std::vector<float> h_next(static_cast<std::size_t>(D), 0.0f);

  const bool active = cfg_.enabled && (cfg_.mode != PolyphaseMode::Off);
  const float g = active ? evaluate_gate(h_entry) : 0.0f;
  const bool skipped = active && cfg_.hard_eval_skip && (g <= cfg_.gate_threshold);

  // Toggle-OFF or Appendix E hard skip: run plain K sequential rounds with 0 phase injection, decode once!
  if (!active || skipped) {
    out.toggle_active = active;
    out.gate_skipped = skipped;
    out.effective_mode = active ? PolyphaseMode::SequentialLimitCycle : PolyphaseMode::Off;
    out.gate_prob = g;
    for (int k = 0; k < K; ++k) {
      polyphase_rms_norm(h_cur, h_in, cfg_.eps);
      const std::vector<float> delta = round_block_fn(h_in, k);
      validate_finite_vec(delta, "round_block_fn_delta");
      for (int i = 0; i < D; ++i) {
        h_sum[static_cast<std::size_t>(i)] = h_cur[static_cast<std::size_t>(i)] + res_scale_ * delta[static_cast<std::size_t>(i)];
      }
      polyphase_rms_norm(h_sum, h_cur, cfg_.eps);
    }
    const std::vector<float> logits = decode_fn(h_cur);
    if (logits.empty()) {
      throw std::invalid_argument("forward_sequential_limit_cycle: empty logits");
    }
    out.log_p0.resize(logits.size());
    polyphase_log_softmax(logits, out.log_p0);
    out.log_pK = out.log_p0;
    out.log_p2 = out.log_p0;
    out.phase_blocks_executed = 0;
    out.decode_calls_executed = 1;
    return out;
  }

  // Appendix D active period-K sequential limit cycle across last K loop rounds
  out.toggle_active = true;
  out.gate_skipped = false;
  out.effective_mode = PolyphaseMode::SequentialLimitCycle;
  out.gate_prob = g;

  std::vector<float> shift(static_cast<std::size_t>(D), 0.0f);
  std::vector<float> h_shifted(static_cast<std::size_t>(D), 0.0f);
  std::vector<std::vector<float>> lps_k;
  lps_k.reserve(static_cast<std::size_t>(K));
  std::size_t V = 0;
  std::vector<double> logits_sum;

  for (int k = 0; k < K; ++k) {
    compute_phase_shift(h_cur, k, shift);
    for (int i = 0; i < D; ++i) {
      h_shifted[static_cast<std::size_t>(i)] = h_cur[static_cast<std::size_t>(i)] + shift[static_cast<std::size_t>(i)];
    }
    polyphase_rms_norm(h_shifted, h_in, cfg_.eps);
    const std::vector<float> delta = round_block_fn(h_in, k);
    validate_finite_vec(delta, "round_block_fn_delta");
    ++out.phase_blocks_executed;

    for (int i = 0; i < D; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      h_sum[idx] = h_cur[idx] + res_scale_ * delta[idx];
    }
    polyphase_rms_norm(h_sum, h_next, cfg_.eps);
    if (cfg_.apply_gate_to_state) {
      for (int i = 0; i < D; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        h_cur[idx] = h_cur[idx] + g * (h_next[idx] - h_cur[idx]);
      }
    } else {
      h_cur = h_next;
    }

    const std::vector<float> logits_k = decode_fn(h_cur);
    if (k == 0) {
      if (logits_k.empty()) throw std::invalid_argument("forward_sequential_limit_cycle: empty logits");
      V = logits_k.size();
      if (cfg_.compute_logit_avg_control) logits_sum.assign(V, 0.0);
    } else if (logits_k.size() != V) {
      throw std::invalid_argument("forward_sequential_limit_cycle: decode_fn vocab size drifted");
    }
    ++out.decode_calls_executed;
    std::vector<float> lp(V, 0.0f);
    polyphase_log_softmax(logits_k, lp);
    lps_k.push_back(std::move(lp));
    if (cfg_.compute_logit_avg_control) {
      for (std::size_t v = 0; v < V; ++v) logits_sum[v] += static_cast<double>(logits_k[v]);
    }
  }

  // Last round's single-point distribution as reference p_0; full K-round probability-space mixture as p_K
  out.log_p0 = lps_k.back();
  logsumexp_mix(lps_k, out.log_pK);
  if ((K % 2) == 0) {
    const std::vector<std::vector<float>> pair_lps = {lps_k[0], lps_k[static_cast<std::size_t>(K / 2)]};
    logsumexp_mix(pair_lps, out.log_p2);
  } else {
    out.log_p2 = out.log_pK;
  }
  if (cfg_.compute_logit_avg_control) {
    std::vector<float> avg_logits(V, 0.0f);
    const double inv_k = 1.0 / static_cast<double>(K);
    for (std::size_t v = 0; v < V; ++v) avg_logits[v] = static_cast<float>(logits_sum[v] * inv_k);
    out.log_p_logit_avg.resize(V);
    polyphase_log_softmax(avg_logits, out.log_p_logit_avg);
  }
  return out;
}

}  // namespace ingine::phase1
