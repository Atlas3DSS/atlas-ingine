// SPDX-License-Identifier: Apache-2.0
#include "ingine/phase1_alpha_stage_a4.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ingine::phase1 {

void validate_stage_a4_config(const StageA4DecodeConfig& cfg) {
  if (cfg.n_layers < 4) {
    throw std::invalid_argument("StageA4DecodeConfig: n_layers must be >= 4");
  }
  if (cfg.hidden_dim <= 0 || (cfg.hidden_dim % 64) != 0) {
    throw std::invalid_argument("StageA4DecodeConfig: hidden_dim must be > 0 and divisible by 64");
  }
  if (cfg.ffn_dim <= 0 || (cfg.ffn_dim % 64) != 0) {
    throw std::invalid_argument("StageA4DecodeConfig: ffn_dim must be > 0 and divisible by 64");
  }
  if (cfg.head_dim <= 0 || cfg.n_kv_heads <= 0) {
    throw std::invalid_argument("StageA4DecodeConfig: head_dim and n_kv_heads must be > 0");
  }
  if (cfg.fused_gemv_max_m < 1 || cfg.fused_gemv_max_m > 8) {
    throw std::invalid_argument("StageA4DecodeConfig: fused_gemv_max_m must be in [1..8]");
  }

  // Propagate architecture flags consistently before checking KVarN fail-closed hybrid ban.
  KVarN3BitKvPolicy kv_check = cfg.kvarn_kv;
  if (cfg.is_3to1_hybrid_arch) {
    kv_check.is_3to1_hybrid_arch = true;
  }
  validate_kvarn_kv_policy(kv_check);

  // Stage a3.2 (G3): WHT64 is strictly PTQ-only; fail-closed reject during QAT/STE!
  if (cfg.enabled && cfg.enable_wht64_ptq && !ptq_wht64_eligible(cfg.is_qat_ste)) {
    throw std::invalid_argument(
        "StageA4DecodeConfig: WHT64 is PTQ-only and forbidden when is_qat_ste == true (G3)");
  }

  // Stage a3.3 (G4): Middle-layer skip lock MUST protect early [0..1] and late [n_layers-2..n_layers-1].
  if (cfg.enabled && cfg.collar_cfg.enabled) {
    if (cfg.collar_cfg.skip_layer_min < 2 ||
        cfg.collar_cfg.skip_layer_max > cfg.n_layers - 3 ||
        cfg.collar_cfg.skip_layer_min > cfg.collar_cfg.skip_layer_max) {
      throw std::invalid_argument(
          "StageA4DecodeConfig: 0x1 SKIP_FFN_LEAF must remain locked strictly to middle layers [2..n_layers-3] (G4)");
    }
  }

  for (int l : cfg.loop_subset_layers) {
    if (l < 0 || l >= cfg.n_layers) {
      throw std::invalid_argument("StageA4DecodeConfig: loop_subset_layers entry out of range");
    }
  }
}

StageA4StepPlan plan_stage_a4_multilayer_step(
    const StageA4DecodeConfig& cfg,
    int batch_tokens,
    float max_prob,
    float token_entropy,
    bool win_close_early_exit,
    int requested_blend_slot) {
  validate_stage_a4_config(cfg);
  if (batch_tokens <= 0) {
    throw std::invalid_argument("plan_stage_a4_multilayer_step: batch_tokens must be >= 1");
  }

  StageA4StepPlan plan;
  plan.stage_a4_active = cfg.enabled;
  plan.batch_tokens = batch_tokens;
  plan.kv_holes = 0;

  if (!cfg.enabled) {
    // Strict Toggle-OFF baseline: stock 1-pass FP16 across all layers, 0x0 PASS, depth_slot=0.
    plan.use_fused_gemv = false;
    plan.ops.reserve(static_cast<std::size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
      StageA4LayerOp op;
      op.layer_idx = l;
      op.pass_idx = 0;
      op.opcode = CollarOpcode::Pass;
      op.rmsnorm_depth_slot = 0;
      op.use_3bpw = false;
      op.use_wht64 = false;
      op.kv_write_required = true;
      op.run_ffn = true;
      op.run_blend_init = false;
      op.blend_slot = -1;
      plan.ops.push_back(op);
      ++plan.pass1_ffn_executed;
    }
    plan.pass1_ffn_skipped = 0;
    plan.pass2_loop_layers = 0;
    plan.effective_ffn_ratio = 1.0;
    return plan;
  }

  plan.use_fused_gemv = cfg.use_3bpw_weights && (batch_tokens <= cfg.fused_gemv_max_m);
  const bool wht_active = cfg.enable_wht64_ptq && ptq_wht64_eligible(cfg.is_qat_ste);
  bool trigger_loop2 = false;
  bool trigger_blend = false;
  int active_blend_slot = -1;

  // Pass-1 across all [0..n_layers-1]: ALWAYS writes KV (kv_holes == 0), uses depth_slot=0 RMSNorm.
  for (int l = 0; l < cfg.n_layers; ++l) {
    const CollarExecutionPlan cp = select_zerosum_middle_collar_plan(
        cfg.collar_cfg, l, max_prob, token_entropy, win_close_early_exit, requested_blend_slot);
    StageA4LayerOp op;
    op.layer_idx = l;
    op.pass_idx = 0;
    op.opcode = cp.opcode;
    op.rmsnorm_depth_slot = 0;  // Pass-1 ALWAYS uses slot 0 (pass1_invariance_diff == 0.0!)
    op.use_3bpw = cfg.use_3bpw_weights;
    op.use_wht64 = wht_active;
    op.kv_write_required = cp.kv_write_required;
    if (!op.kv_write_required) {
      ++plan.kv_holes;
    }
    op.run_ffn = cp.run_ffn;
    op.run_blend_init = false;
    op.blend_slot = -1;
    plan.ops.push_back(op);

    if (op.run_ffn) {
      ++plan.pass1_ffn_executed;
    } else {
      ++plan.pass1_ffn_skipped;
    }
    if (cp.run_loop2) {
      trigger_loop2 = true;
      if (cp.run_blend_init) {
        trigger_blend = true;
        active_blend_slot = cp.blend_slot;
      }
    }
  }

  // Pass-2 recurrent subset loop (e.g. layers {2, 4, 5}) with separate RMSNorm depth_slot=1
  // and optional 0x4 BLEND_INIT on the entry layer of the subset loop.
  if (trigger_loop2 && !cfg.loop_subset_layers.empty()) {
    const int depth_slot_loop2 = (cfg.rmsnorm_cfg.enabled && cfg.rmsnorm_cfg.max_loop_depths > 1) ? 1 : 0;
    for (std::size_t idx = 0; idx < cfg.loop_subset_layers.size(); ++idx) {
      StageA4LayerOp op;
      op.layer_idx = cfg.loop_subset_layers[idx];
      op.pass_idx = 1;
      op.opcode = trigger_blend ? CollarOpcode::BlendInit : CollarOpcode::LoopSubset;
      op.rmsnorm_depth_slot = depth_slot_loop2;
      op.use_3bpw = cfg.use_3bpw_weights;
      op.use_wht64 = wht_active;
      op.kv_write_required = true;  // Read-only / intact KV cache: 0 KV holes
      op.run_ffn = true;
      op.run_blend_init = trigger_blend && (idx == 0u);
      op.blend_slot = op.run_blend_init ? active_blend_slot : -1;
      plan.ops.push_back(op);
      ++plan.pass2_loop_layers;
    }
  }

  plan.effective_ffn_ratio =
      static_cast<double>(plan.pass1_ffn_executed + plan.pass2_loop_layers) /
      static_cast<double>(cfg.n_layers);
  return plan;
}

namespace {

TelescopingSpecCollarConfig make_effective_spec_cfg(const StageA4DecodeConfig& cfg) {
  TelescopingSpecCollarConfig sc = cfg.spec_cfg;
  if (!cfg.enabled) {
    sc.enabled = false;
  }
  if (cfg.is_3to1_hybrid_arch) {
    sc.is_3to1_hybrid_arch = true;
  }
  return sc;
}

M43VilleConfig make_effective_m43_cfg(const StageA4DecodeConfig& cfg) {
  M43VilleConfig mc = cfg.m43_ville_cfg;
  if (!cfg.enabled) {
    mc.enabled = false;
  }
  return mc;
}

}  // namespace

StageA4DecodeSession::StageA4DecodeSession(StageA4DecodeConfig cfg)
    : cfg_(std::move(cfg)),
      spec_(make_effective_spec_cfg(cfg_)),
      m43_(make_effective_m43_cfg(cfg_)) {
  validate_stage_a4_config(cfg_);
}

void StageA4DecodeSession::seed_prompt(std::span<const std::int32_t> prompt_tokens) {
  for (std::int32_t tok : prompt_tokens) {
    history_.push_back(tok);
    if (cfg_.enabled && cfg_.m43_ville_cfg.enabled) {
      // Seed persistent distant-copy table strictly causally with uniform dummy base prob
      // (wealth remains neutral while indexing prompt 5-grams).
      std::array<double, 2> neutral = {0.5, 0.5};
      m43_.observe_and_update(tok, neutral);
    }
  }
}

TelescopingDraftProposal StageA4DecodeSession::propose_spec_burst() const {
  if (!cfg_.enabled) {
    return TelescopingDraftProposal{};
  }
  return spec_.propose(history_);
}

StageA4StepPlan StageA4DecodeSession::plan_burst_forward(
    const TelescopingDraftProposal& proposal,
    float max_prob,
    float token_entropy,
    bool win_close_early_exit,
    int requested_blend_slot) const {
  const int batch_tokens = 1 + static_cast<int>(proposal.draft_tokens.size());
  return plan_stage_a4_multilayer_step(
      cfg_, batch_tokens, max_prob, token_entropy, win_close_early_exit, requested_blend_slot);
}

std::vector<double> StageA4DecodeSession::mix_head_probabilities(
    std::span<const double> base_probs,
    M43Prediction* out_pred) const {
  if (!cfg_.enabled) {
    if (out_pred != nullptr) {
      *out_pred = M43Prediction{};
    }
    return std::vector<double>(base_probs.begin(), base_probs.end());
  }
  return m43_.mix_probabilities(base_probs, out_pred);
}

TelescopingVerifyOutcome StageA4DecodeSession::commit_burst(
    const TelescopingDraftProposal& proposal,
    const StageA4StepPlan& plan,
    std::span<const std::int32_t> target_greedy,
    std::span<const double> last_base_probs) {
  TelescopingVerifyOutcome out = spec_.verify_and_advance(proposal, target_greedy);

  for (std::size_t i = 0; i < out.committed_tokens.size(); ++i) {
    const std::int32_t tok = out.committed_tokens[i];
    history_.push_back(tok);
    if (cfg_.enabled && cfg_.m43_ville_cfg.enabled && !last_base_probs.empty()) {
      m43_.observe_and_update(tok, last_base_probs);
    }
  }

  ++summary_.decode_steps;
  summary_.tokens_committed += static_cast<std::uint64_t>(out.committed_tokens.size());
  summary_.spec_drafted += static_cast<std::uint64_t>(out.drafted_count);
  summary_.spec_accepted += static_cast<std::uint64_t>(out.accepted_count);
  summary_.kv_holes_total += static_cast<std::uint64_t>(plan.kv_holes);
  summary_.ffn_layers_executed +=
      static_cast<std::uint64_t>(plan.pass1_ffn_executed + plan.pass2_loop_layers);
  summary_.ffn_layers_baseline += static_cast<std::uint64_t>(cfg_.n_layers);
  summary_.m43_hits = m43_.total_hits();
  summary_.m43_correct = m43_.correct_hits();
  if (cfg_.enabled && cfg_.enable_online_ttt_episodic && cfg_.ttt_sleep_boundary_bytes > 0u) {
    const std::uint64_t prev_epoch = summary_.ttt_bytes_processed / cfg_.ttt_sleep_boundary_bytes;
    summary_.ttt_bytes_processed +=
        static_cast<std::uint64_t>(out.committed_tokens.size()) *
        static_cast<std::uint64_t>(cfg_.ttt_bytes_per_token_est);
    const std::uint64_t new_epoch = summary_.ttt_bytes_processed / cfg_.ttt_sleep_boundary_bytes;
    if (new_epoch > prev_epoch) {
      summary_.ttt_sleep_consolidations += (new_epoch - prev_epoch);
    }
  }
  return out;
}

void StageA4DecodeSession::reset() noexcept {
  spec_.reset();
  m43_.reset();
  history_.clear();
  summary_ = StageA4SessionSummary{};
}

}  // namespace ingine::phase1
