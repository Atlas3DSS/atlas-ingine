// SPDX-License-Identifier: Apache-2.0
#include "ingine/phase1_alpha_gate.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include "core/sha256.h"

namespace ingine::phase1 {

namespace {

bool is_lower_hex(std::string_view s, std::size_t min_len, std::size_t max_len) noexcept {
  if (s.size() < min_len || s.size() > max_len) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool is_valid_stage(std::string_view s) noexcept {
  return s == "a0_bottom_prefill" || s == "a1_middle_loop" || s == "a2_top_head" ||
         s == "a4_e2e_multilayer_decode" || s == "a5_graphed_full_model_decode" ||
         s == "a6_real_qwen35_backend_e2e" || s == "a7_serve_cli_cross_scale_e2e" ||
         s == "a8_joint_3bpw_kvarn_kv_e2e" || s == "a9_streaming_compact_vram_e2e";
}

bool is_valid_primitive(std::string_view s) noexcept {
  return s == "p6v2_3bpw_lut_gemm" || s == "p3_radix_canonical_split" ||
         s == "p4_multiplicity_logk_dedup" || s == "p2_depth_ramp_kv_rim" ||
         s == "cubemap_droptank_async_refuel" || s == "stage_a1_separate_rmsnorm_loop" ||
         s == "stage_a2_bidir_collar_m43_ville" || s == "a3_kvarn_3bit_kv" ||
         s == "a3_wht64_8gon_ptq" || s == "a3_telescoping_spec_collar" ||
         s == "a3_zerosum_middle_collar" || s == "a4_multilayer_decode_poc" ||
         s == "a5_cuda_graph_multilayer_decode" || s == "a6_qwen35_4b_live_e2e" ||
         s == "a7_qwen35_serve_cross_scale" || s == "a8_qwen35_4b_joint_3bpw_kvarn" ||
         s == "a9_qwen35_4b_streaming_3bpw_kvarn";
}

bool is_valid_direction(std::string_view s) noexcept {
  return s == "lte" || s == "gte";
}

void require_finite(double v, const char* name) {
  if (!std::isfinite(v)) {
    throw std::invalid_argument(std::string(name) + " must be finite");
  }
}

bool eval_wall_pass(double obs, double thresh, std::string_view dir) noexcept {
  return (dir == "lte") ? (obs <= thresh) : (obs >= thresh);
}

std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

}  // namespace

nlohmann::json emit_phase1_alpha_layer_gate_json(const Phase1AlphaLayerGateInput& in) {
  if (!is_valid_stage(in.stage)) {
    throw std::invalid_argument("invalid stage: " + in.stage);
  }
  if (!is_valid_primitive(in.primitive_id)) {
    throw std::invalid_argument("invalid primitive_id: " + in.primitive_id);
  }
  if (!is_valid_direction(in.sensor_wall.direction)) {
    throw std::invalid_argument("invalid sensor_wall.direction");
  }
  if (!is_valid_direction(in.roofline_wall.direction)) {
    throw std::invalid_argument("invalid roofline_wall.direction");
  }
  if (in.sensor_wall.metric_name.empty() || in.sensor_wall.metric_name.size() > 128u ||
      in.sensor_wall.notes.empty() || in.sensor_wall.notes.size() > 256u) {
    throw std::invalid_argument("sensor_wall metric_name/notes out of bounds");
  }
  if (in.roofline_wall.metric_name.empty() || in.roofline_wall.metric_name.size() > 128u ||
      in.roofline_wall.gpu_arch.empty() || in.roofline_wall.gpu_arch.size() > 64u ||
      in.roofline_wall.notes.empty() || in.roofline_wall.notes.size() > 256u) {
    throw std::invalid_argument("roofline_wall fields out of bounds");
  }
  if (!is_lower_hex(in.toggle_off_parity.baseline_sha256, 64u, 64u) ||
      !is_lower_hex(in.toggle_off_parity.toggle_off_sha256, 64u, 64u)) {
    throw std::invalid_argument("toggle_off_parity SHA-256 digests must be 64 lowercase hex chars");
  }
  if (!is_lower_hex(in.provenance.source_commit, 7u, 40u)) {
    throw std::invalid_argument("provenance.source_commit must be 7..40 lowercase hex chars");
  }
  if (in.provenance.evidence_sha256.has_value() &&
      !is_lower_hex(*in.provenance.evidence_sha256, 64u, 64u)) {
    throw std::invalid_argument("provenance.evidence_sha256 must be 64 lowercase hex chars");
  }
  if (in.provenance.fixed_lag_det_sha256.has_value() &&
      !is_lower_hex(*in.provenance.fixed_lag_det_sha256, 16u, 64u)) {
    throw std::invalid_argument("provenance.fixed_lag_det_sha256 must be 16..64 lowercase hex chars");
  }

  require_finite(in.toggle_off_parity.toggle_off_kld, "toggle_off_kld");
  if (in.toggle_off_parity.toggle_off_kld < 0.0) {
    throw std::invalid_argument("toggle_off_kld must be >= 0.0");
  }
  require_finite(in.sensor_wall.observed_value, "sensor_wall.observed_value");
  require_finite(in.sensor_wall.threshold_value, "sensor_wall.threshold_value");
  require_finite(in.roofline_wall.observed_value, "roofline_wall.observed_value");
  require_finite(in.roofline_wall.baseline_value, "roofline_wall.baseline_value");
  require_finite(in.roofline_wall.threshold_value, "roofline_wall.threshold_value");
  require_finite(in.roofline_wall.speedup_or_ratio, "roofline_wall.speedup_or_ratio");
  if (in.roofline_wall.speedup_or_ratio <= 0.0) {
    throw std::invalid_argument("roofline_wall.speedup_or_ratio must be > 0");
  }
  if (in.roofline_wall.vram_bytes_saved < 0) {
    throw std::invalid_argument("roofline_wall.vram_bytes_saved must be >= 0");
  }

  // Fail-closed Toggle-OFF bit-exact verification: digest equality is checked, never trusted blind.
  const bool hashes_match = (in.toggle_off_parity.baseline_sha256 == in.toggle_off_parity.toggle_off_sha256);
  const bool bit_exact = in.toggle_off_parity.toggle_off_bit_exact && hashes_match;
  const bool toggle_off_ok =
      (!in.toggle_off_parity.enabled_default) && bit_exact && (in.toggle_off_parity.toggle_off_kld == 0.0);

  const bool sensor_pass = eval_wall_pass(
      in.sensor_wall.observed_value, in.sensor_wall.threshold_value, in.sensor_wall.direction);
  const bool roofline_pass = eval_wall_pass(
      in.roofline_wall.observed_value, in.roofline_wall.threshold_value, in.roofline_wall.direction);

  std::string verdict;
  if (!toggle_off_ok) {
    verdict = "FAIL_TOGGLE_OFF_PARITY";
  } else if (!sensor_pass) {
    verdict = "FAIL_SENSOR_WALL";
  } else if (!roofline_pass) {
    verdict = "FAIL_ROOFLINE_WALL";
  } else if (!in.sensor_wall.real_weights_verified) {
    verdict = "HOLD_SYNTHETIC_ONLY";
  } else {
    verdict = "PASS";
  }

  nlohmann::json prov = {
      {"source_commit", in.provenance.source_commit},
      {"evidence_sha256", in.provenance.evidence_sha256.has_value()
                              ? nlohmann::json(*in.provenance.evidence_sha256)
                              : nlohmann::json(nullptr)},
      {"fixed_lag_det_sha256", in.provenance.fixed_lag_det_sha256.has_value()
                                   ? nlohmann::json(*in.provenance.fixed_lag_det_sha256)
                                   : nlohmann::json(nullptr)},
  };

  return nlohmann::json{
      {"schema_version", "phase1_alpha_layer_gate/v1"},
      {"stage", in.stage},
      {"primitive_id", in.primitive_id},
      {"certifies_zero_unknowns", false},
      {"external_api_calls", 0},
      {"zero_pickle", true},
      {"toggle_off_parity",
       {
           {"enabled_default", in.toggle_off_parity.enabled_default},
           {"toggle_off_kld", in.toggle_off_parity.toggle_off_kld},
           {"toggle_off_bit_exact", bit_exact},
           {"baseline_sha256", in.toggle_off_parity.baseline_sha256},
           {"toggle_off_sha256", in.toggle_off_parity.toggle_off_sha256},
       }},
      {"sensor_wall",
       {
           {"metric_name", in.sensor_wall.metric_name},
           {"direction", in.sensor_wall.direction},
           {"observed_value", in.sensor_wall.observed_value},
           {"threshold_value", in.sensor_wall.threshold_value},
           {"wall_pass", sensor_pass},
           {"real_weights_verified", in.sensor_wall.real_weights_verified},
           {"notes", in.sensor_wall.notes},
       }},
      {"roofline_wall",
       {
           {"metric_name", in.roofline_wall.metric_name},
           {"direction", in.roofline_wall.direction},
           {"observed_value", in.roofline_wall.observed_value},
           {"baseline_value", in.roofline_wall.baseline_value},
           {"threshold_value", in.roofline_wall.threshold_value},
           {"speedup_or_ratio", in.roofline_wall.speedup_or_ratio},
           {"vram_bytes_saved", in.roofline_wall.vram_bytes_saved},
           {"gpu_arch", in.roofline_wall.gpu_arch},
           {"wall_pass", roofline_pass},
           {"notes", in.roofline_wall.notes},
       }},
      {"gate_verdict", verdict},
      {"provenance", std::move(prov)},
  };
}

// ============================================================================
// P4: Exact +log(k) Multiplicity-Weighted Attention Pointer Dedup
// ============================================================================

std::vector<float> attention_pointer_dedup_f32(std::span<const float> query,
                                               std::span<const DedupKvGroup> groups,
                                               bool use_log_k_bias) {
  if (query.empty() || groups.empty()) {
    throw std::invalid_argument("query and groups must be non-empty");
  }
  const std::size_t d = query.size();
  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));

  std::vector<double> logits(groups.size(), 0.0);
  double max_logit = -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < groups.size(); ++i) {
    if (groups[i].key.size() != d || groups[i].value.size() != d) {
      throw std::invalid_argument("DedupKvGroup key/value dimension mismatch");
    }
    if (groups[i].multiplicity == 0u) {
      throw std::invalid_argument("DedupKvGroup multiplicity must be >= 1");
    }
    double dot = 0.0;
    for (std::size_t j = 0; j < d; ++j) {
      dot += static_cast<double>(query[j]) * static_cast<double>(groups[i].key[j]);
    }
    double score = dot * inv_sqrt_d;
    if (use_log_k_bias && groups[i].multiplicity > 1u) {
      score += std::log(static_cast<double>(groups[i].multiplicity));
    }
    logits[i] = score;
    if (score > max_logit) max_logit = score;
  }

  double sum_exp = 0.0;
  std::vector<double> weights(groups.size(), 0.0);
  for (std::size_t i = 0; i < groups.size(); ++i) {
    weights[i] = std::exp(logits[i] - max_logit);
    sum_exp += weights[i];
  }
  const double inv_sum = 1.0 / sum_exp;

  std::vector<double> acc(d, 0.0);
  for (std::size_t i = 0; i < groups.size(); ++i) {
    const double w = weights[i] * inv_sum;
    for (std::size_t j = 0; j < d; ++j) {
      acc[j] += w * static_cast<double>(groups[i].value[j]);
    }
  }

  std::vector<float> out(d, 0.0f);
  for (std::size_t j = 0; j < d; ++j) {
    out[j] = static_cast<float>(acc[j]);
  }
  return out;
}

std::vector<float> attention_expanded_ref_f32(std::span<const float> query,
                                              std::span<const DedupKvGroup> groups) {
  if (query.empty() || groups.empty()) {
    throw std::invalid_argument("query and groups must be non-empty");
  }
  const std::size_t d = query.size();
  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));

  std::vector<double> scores;
  std::vector<const float*> val_ptrs;
  for (const auto& g : groups) {
    if (g.key.size() != d || g.value.size() != d || g.multiplicity == 0u) {
      throw std::invalid_argument("invalid DedupKvGroup in expanded reference");
    }
    double dot = 0.0;
    for (std::size_t j = 0; j < d; ++j) {
      dot += static_cast<double>(query[j]) * static_cast<double>(g.key[j]);
    }
    const double s = dot * inv_sqrt_d;
    for (std::uint32_t m = 0; m < g.multiplicity; ++m) {
      scores.push_back(s);
      val_ptrs.push_back(g.value.data());
    }
  }
  double max_s = *std::max_element(scores.begin(), scores.end());
  double sum_exp = 0.0;
  std::vector<double> exps(scores.size(), 0.0);
  for (std::size_t i = 0; i < scores.size(); ++i) {
    exps[i] = std::exp(scores[i] - max_s);
    sum_exp += exps[i];
  }
  std::vector<double> acc(d, 0.0);
  for (std::size_t i = 0; i < scores.size(); ++i) {
    const double w = exps[i] / sum_exp;
    for (std::size_t j = 0; j < d; ++j) {
      acc[j] += w * static_cast<double>(val_ptrs[i][j]);
    }
  }
  std::vector<float> out(d, 0.0f);
  for (std::size_t j = 0; j < d; ++j) {
    out[j] = static_cast<float>(acc[j]);
  }
  return out;
}

// ============================================================================
// P2: Depth-Ramp 2/8 -> 3/8 -> 4/8 KV Rim Allocation Schedule
// ============================================================================

double depth_ramp_kv_rim_fraction(const DepthRampKvRimPolicy& policy, int layer_idx,
                                  double fallback_flat_fraction) {
  if (!policy.enabled) {
    return fallback_flat_fraction;
  }
  if (policy.total_layers <= 0 || policy.rim_slots_denom <= 0) {
    throw std::invalid_argument("DepthRampKvRimPolicy total_layers and rim_slots_denom must be > 0");
  }
  if (layer_idx < 0 || layer_idx >= policy.total_layers) {
    throw std::invalid_argument("layer_idx out of range for DepthRampKvRimPolicy");
  }
  const int third1 = policy.total_layers / 3;
  const int third2 = (2 * policy.total_layers) / 3;
  int num = policy.deep_third_num;
  if (layer_idx < third1) {
    num = policy.early_third_num;
  } else if (layer_idx < third2) {
    num = policy.mid_third_num;
  }
  num = std::clamp(num, 0, policy.rim_slots_denom);
  return static_cast<double>(num) / static_cast<double>(policy.rim_slots_denom);
}

// ============================================================================
// A0.3: 6x8x8 (1,536 B) VL N-Gram Cube-Map Drop-Tank + Fixed-Lag Refuel
// ============================================================================

CubeMapCoord project_vl_ngram_to_cubemap(std::span<const std::int32_t> ngram_tokens) noexcept {
  std::uint64_t h = 14695981039346656037ULL ^ static_cast<std::uint64_t>(ngram_tokens.size());
  for (std::int32_t tok : ngram_tokens) {
    h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok));
    h *= 1099511628211ULL;
  }
  const std::uint64_t z = splitmix64(h);
  CubeMapCoord c;
  c.face = static_cast<std::uint8_t>(z % kCubeMapFaces);
  c.u = static_cast<std::uint8_t>((z >> 8) & 7ULL);
  c.v = static_cast<std::uint8_t>((z >> 16) & 7ULL);
  return c;
}

void CubeMapDropTank6x8x8::install_tank(const std::array<float, kCubeMapTexels>& texels,
                                        const std::array<float, kCubeMapTexels>& confidence,
                                        std::uint64_t epoch) {
  std::size_t nz = 0u;
  for (std::size_t i = 0; i < kCubeMapTexels; ++i) {
    if (!std::isfinite(texels[i]) || !std::isfinite(confidence[i]) ||
        confidence[i] < 0.0f || confidence[i] > 1.0f) {
      throw std::invalid_argument("CubeMapDropTank6x8x8 texel/confidence out of finite bounds");
    }
    if (texels[i] != 0.0f) ++nz;
  }
  texels_ = texels;
  confidence_ = confidence;
  nonzero_texels_ = nz;
  active_epoch_ = epoch;
  attached_ = true;
}

std::array<std::uint8_t, kCubeMapPayloadBytes> CubeMapDropTank6x8x8::serialize_payload_bytes() const noexcept {
  std::array<std::uint8_t, kCubeMapPayloadBytes> out{};
  for (std::size_t i = 0; i < kCubeMapTexels; ++i) {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &texels_[i], sizeof(bits));
    out[i * 4u + 0u] = static_cast<std::uint8_t>(bits & 0xFFu);
    out[i * 4u + 1u] = static_cast<std::uint8_t>((bits >> 8) & 0xFFu);
    out[i * 4u + 2u] = static_cast<std::uint8_t>((bits >> 16) & 0xFFu);
    out[i * 4u + 3u] = static_cast<std::uint8_t>((bits >> 24) & 0xFFu);
  }
  return out;
}

std::string CubeMapDropTank6x8x8::payload_sha256() const {
  const auto bytes = serialize_payload_bytes();
  return ingine::sha256_hex(ingine::sha256_bytes(bytes.data(), bytes.size()));
}

CubeMapLookupOutcome CubeMapDropTank6x8x8::lookup(std::span<const std::int32_t> ngram_tokens,
                                                  const WinCloseDualCollarConfig& collar) const noexcept {
  CubeMapLookupOutcome out;
  if (!attached_ || !collar.enabled || ngram_tokens.empty()) {
    return out;  // Exact zero drag on Toggle-OFF / jettison
  }
  out.coord = project_vl_ngram_to_cubemap(ngram_tokens);
  const std::size_t idx = out.coord.flat_index();
  const float raw_delta = texels_[idx];
  const float conf = confidence_[idx];
  if (raw_delta == 0.0f) {
    return out;
  }
  out.hit = true;
  if (std::fabs(raw_delta) < collar.fail_close_min_delta) {
    out.fail_close_rejected = true;
    out.logit_delta = 0.0f;
    return out;
  }
  if (conf < collar.win_close_conf_thresh) {
    out.fail_close_rejected = true;
    out.logit_delta = 0.0f;
    return out;
  }
  out.win_close_fired = true;
  out.logit_delta = std::clamp(raw_delta, -collar.max_abs_logit_delta, collar.max_abs_logit_delta);
  return out;
}

void CubeMapDropTank6x8x8::apply_logit_bias(std::span<float> logits, std::int32_t target_token,
                                            std::span<const std::int32_t> ngram_tokens,
                                            const WinCloseDualCollarConfig& collar) const noexcept {
  if (!attached_ || !collar.enabled || target_token < 0 ||
      static_cast<std::size_t>(target_token) >= logits.size()) {
    return;  // Strict 0-byte mutation on Toggle-OFF / jettison
  }
  const CubeMapLookupOutcome res = lookup(ngram_tokens, collar);
  if (res.win_close_fired && res.logit_delta != 0.0f) {
    logits[static_cast<std::size_t>(target_token)] += res.logit_delta;
  }
}

FixedLagRefuelSchedule::FixedLagRefuelSchedule(std::size_t lag_chunks) : lag_chunks_(lag_chunks) {
  if (lag_chunks_ == 0u) {
    throw std::invalid_argument("FixedLagRefuelSchedule requires lag_chunks >= 1");
  }
}

void FixedLagRefuelSchedule::submit_completed_tank(RefuelChunkSpec spec) {
  // Replace if same chunk_id already submitted; keep sorted by chunk_id for determinism.
  for (auto& item : pending_) {
    if (item.chunk_id == spec.chunk_id) {
      item = std::move(spec);
      return;
    }
  }
  pending_.push_back(std::move(spec));
  std::sort(pending_.begin(), pending_.end(),
            [](const RefuelChunkSpec& a, const RefuelChunkSpec& b) { return a.chunk_id < b.chunk_id; });
}

bool FixedLagRefuelSchedule::advance_and_install(std::uint64_t consume_chunk_id,
                                                 CubeMapDropTank6x8x8& tank) {
  if (consume_chunk_id < static_cast<std::uint64_t>(lag_chunks_)) {
    return false;
  }
  const std::uint64_t target_source = consume_chunk_id - static_cast<std::uint64_t>(lag_chunks_);
  for (auto it = pending_.begin(); it != pending_.end(); ++it) {
    if (it->chunk_id == target_source) {
      tank.install_tank(it->texels, it->confidence, consume_chunk_id);
      const std::string sha = tank.payload_sha256();
      transcript_ += std::to_string(consume_chunk_id) + ":" + std::to_string(target_source) + ":" + sha + "\n";
      pending_.erase(it);
      ++installs_completed_;
      return true;
    }
  }
  return false;
}

std::string FixedLagRefuelSchedule::fixed_lag_det_sha256() const {
  return ingine::sha256_hex(ingine::sha256_bytes(transcript_.data(), transcript_.size()));
}

}  // namespace ingine::phase1
