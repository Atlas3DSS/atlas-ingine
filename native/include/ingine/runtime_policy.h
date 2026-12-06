// Tri-State Runtime Policy Engine (Auto | ForceOn | ForceOff) — Human Always Wins.
//
// Strict precedence:
//   1. Per-request JSON body
//   2. Per-request HTTP header (X-Ingine-*)
//   3. Runtime session override (POST /v1/policy)
//   4. Server CLI default
//   5. Built-in default (Auto)
//
// Guarantees:
//   - Auto: enforces the #1339 zero-throwaway wall (Tier-0 zero-GPU O(1) checks and Tier-1 1.0x
//     zero-copy reuse activate cleanly; throwaway escalation requires r_esc < S_skip / (S_skip + C_throwaway)).
//   - ForceOn: fails loud (throws std::invalid_argument -> HTTP 400 / CLI exit 2) when the active
//     backend or model lacks the required capability; zero silent fallback.
//   - ForceOff: bit-exact 0-ULP / 0-diff bypass across every feature.
//
// Pure C++20 header (zero CUDA/HIP/POSIX dependencies): portable across CUDA, ROCm/HIP, CPU, and MSVC.
#pragma once

#include <array>
#include <cctype>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ingine::model {

enum class PolicyMode : std::uint8_t {
  Auto = 0,
  ForceOn = 1,
  ForceOff = 2,
};

inline constexpr const char* to_string(PolicyMode mode) noexcept {
  switch (mode) {
    case PolicyMode::ForceOn: return "force_on";
    case PolicyMode::ForceOff: return "force_off";
    default: return "auto";
  }
}

inline constexpr const char* to_short_string(PolicyMode mode) noexcept {
  switch (mode) {
    case PolicyMode::ForceOn: return "on";
    case PolicyMode::ForceOff: return "off";
    default: return "auto";
  }
}

inline PolicyMode parse_policy_mode(std::string_view raw) {
  std::string s;
  s.reserve(raw.size());
  for (char c : raw) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  if (s == "auto") return PolicyMode::Auto;
  if (s == "on" || s == "force_on" || s == "force-on" || s == "true" || s == "1") return PolicyMode::ForceOn;
  if (s == "off" || s == "force_off" || s == "force-off" || s == "false" || s == "0") return PolicyMode::ForceOff;
  throw std::invalid_argument("invalid policy mode '" + std::string(raw) +
                              "' (expected 'auto', 'on'/'force_on', or 'off'/'force_off')");
}

enum class PolicyFeature : std::uint8_t {
  NgramDraft = 0,
  VerifiedLedger = 1,
  PleOverlay = 2,
  LoopGuard = 3,
  KvFork = 4,
};

inline constexpr std::size_t kPolicyFeatureCount = 5;

inline constexpr std::array<PolicyFeature, kPolicyFeatureCount> kAllPolicyFeatures = {
    PolicyFeature::NgramDraft,
    PolicyFeature::VerifiedLedger,
    PolicyFeature::PleOverlay,
    PolicyFeature::LoopGuard,
    PolicyFeature::KvFork,
};

inline constexpr const char* to_string(PolicyFeature feature) noexcept {
  switch (feature) {
    case PolicyFeature::NgramDraft: return "ngram_draft";
    case PolicyFeature::VerifiedLedger: return "verified_ledger";
    case PolicyFeature::PleOverlay: return "ple_overlay";
    case PolicyFeature::LoopGuard: return "loop_guard";
    case PolicyFeature::KvFork: return "kv_fork";
  }
  return "unknown";
}

inline PolicyFeature parse_policy_feature(std::string_view raw) {
  std::string s;
  s.reserve(raw.size());
  for (char c : raw) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    s.push_back(lc == '-' ? '_' : lc);
  }
  if (s == "ngram_draft") return PolicyFeature::NgramDraft;
  if (s == "verified_ledger") return PolicyFeature::VerifiedLedger;
  if (s == "ple_overlay") return PolicyFeature::PleOverlay;
  if (s == "loop_guard") return PolicyFeature::LoopGuard;
  if (s == "kv_fork") return PolicyFeature::KvFork;
  throw std::invalid_argument("unknown policy feature '" + std::string(raw) +
                              "' (expected 'ngram_draft', 'verified_ledger', 'ple_overlay', 'loop_guard', or 'kv_fork')");
}

enum class PolicySource : std::uint8_t {
  BuiltInAuto = 0,
  CliFlag = 1,
  RuntimePolicy = 2,
  HttpHeader = 3,
  RequestBody = 4,
};

inline constexpr const char* to_string(PolicySource src) noexcept {
  switch (src) {
    case PolicySource::CliFlag: return "cli_flag";
    case PolicySource::RuntimePolicy: return "runtime_policy";
    case PolicySource::HttpHeader: return "http_header";
    case PolicySource::RequestBody: return "request_body";
    default: return "built_in_auto";
  }
}

// #1339 zero-throwaway profitability inequality for `auto` routing:
//   - Tier 0 (zero GPU, O(1) host work) and Tier 1 (1.0x zero-copy reuse) have C_throwaway == 0 -> always pass.
//   - Tier 2 / speculative escalation requires r_esc < S_skip / (S_skip + C_throwaway).
struct ZeroThrowawayMetrics {
  double skip_savings_ms = 0.0;
  double throwaway_cost_ms = 0.0;
  double escalation_rate = 0.0;  // observed or estimated fraction in [0, 1]
  bool tier0_zero_gpu = false;
  bool tier1_zero_copy = false;
};

inline constexpr bool passes_zero_throwaway_wall(const ZeroThrowawayMetrics& m) noexcept {
  if (m.tier0_zero_gpu && m.throwaway_cost_ms <= 0.0) return true;
  if (m.tier1_zero_copy && m.throwaway_cost_ms <= 0.0) return true;
  if (m.skip_savings_ms <= 0.0) return false;
  if (m.throwaway_cost_ms <= 0.0) return true;
  const double denom = m.skip_savings_ms + m.throwaway_cost_ms;
  if (denom <= 0.0) return false;
  const double threshold = m.skip_savings_ms / denom;
  return m.escalation_rate < threshold;
}

// Hardware / backend capability matrix used for fail-loud ForceOn validation and Auto eligibility.
struct PolicyCapabilities {
  bool supports_ngram_draft = false;
  bool supports_verified_ledger = false;
  bool supports_ple_overlay = false;
  bool ple_overlay_loaded = false;
  bool supports_loop_guard = true;
  bool supports_kv_fork = false;
  bool verifiable_request = false;
  std::string model_family;

  ZeroThrowawayMetrics ngram_metrics{};
  ZeroThrowawayMetrics ledger_metrics{};
  ZeroThrowawayMetrics kv_fork_metrics{};

  bool supports(PolicyFeature feature) const noexcept {
    switch (feature) {
      case PolicyFeature::NgramDraft: return supports_ngram_draft;
      case PolicyFeature::VerifiedLedger: return supports_verified_ledger;
      case PolicyFeature::PleOverlay: return supports_ple_overlay;
      case PolicyFeature::LoopGuard: return supports_loop_guard;
      case PolicyFeature::KvFork: return supports_kv_fork;
    }
    return false;
  }

  const char* missing_capability_reason(PolicyFeature feature) const noexcept {
    switch (feature) {
      case PolicyFeature::NgramDraft:
        return "backend does not have an active n-gram/speculative draft path";
      case PolicyFeature::VerifiedLedger:
        return "backend does not support verified-ledger widen/verification";
      case PolicyFeature::PleOverlay:
        return "model backend does not support Room-B PLE n-gram overlays";
      case PolicyFeature::LoopGuard:
        return "encoder-only backend does not run autoregressive decode loops";
      case PolicyFeature::KvFork:
        return "backend does not support in-place KV prefix rollback/fork";
    }
    return "unsupported feature";
  }
};

// One layer of overrides (CLI defaults, /v1/policy runtime overrides, HTTP headers, or JSON request body).
struct PolicyLayer {
  std::optional<PolicyMode> ngram_draft;
  std::optional<PolicyMode> verified_ledger;
  std::optional<PolicyMode> ple_overlay;
  std::optional<PolicyMode> loop_guard;
  std::optional<PolicyMode> kv_fork;

  std::optional<PolicyMode>& slot(PolicyFeature feature) noexcept {
    switch (feature) {
      case PolicyFeature::NgramDraft: return ngram_draft;
      case PolicyFeature::VerifiedLedger: return verified_ledger;
      case PolicyFeature::PleOverlay: return ple_overlay;
      case PolicyFeature::LoopGuard: return loop_guard;
      case PolicyFeature::KvFork: return kv_fork;
    }
    return loop_guard;
  }

  const std::optional<PolicyMode>& slot(PolicyFeature feature) const noexcept {
    switch (feature) {
      case PolicyFeature::NgramDraft: return ngram_draft;
      case PolicyFeature::VerifiedLedger: return verified_ledger;
      case PolicyFeature::PleOverlay: return ple_overlay;
      case PolicyFeature::LoopGuard: return loop_guard;
      case PolicyFeature::KvFork: return kv_fork;
    }
    return loop_guard;
  }

  bool any_set() const noexcept {
    return ngram_draft.has_value() || verified_ledger.has_value() || ple_overlay.has_value() ||
           loop_guard.has_value() || kv_fork.has_value();
  }

  void clear() noexcept {
    ngram_draft.reset();
    verified_ledger.reset();
    ple_overlay.reset();
    loop_guard.reset();
    kv_fork.reset();
  }
};

// Complete auditable receipt of how a single subsystem policy was resolved.
struct PolicyResolution {
  PolicyFeature feature = PolicyFeature::LoopGuard;
  PolicyMode requested_policy = PolicyMode::Auto;
  PolicySource source = PolicySource::BuiltInAuto;
  bool human_override = false;
  bool supported = true;
  bool effective_enabled = false;
  std::string effective_mode;  // "auto_active" | "auto_idle" | "forced_on" | "forced_off"
  std::string reason;
};

struct ResolvedRuntimePolicies {
  std::array<PolicyResolution, kPolicyFeatureCount> entries{};

  const PolicyResolution& get(PolicyFeature feature) const noexcept {
    return entries[static_cast<std::size_t>(feature)];
  }
  PolicyResolution& get(PolicyFeature feature) noexcept {
    return entries[static_cast<std::size_t>(feature)];
  }
  bool enabled(PolicyFeature feature) const noexcept {
    return get(feature).effective_enabled;
  }
  bool any_human_override() const noexcept {
    for (const auto& e : entries) {
      if (e.human_override) return true;
    }
    return false;
  }
};

// Resolves a single feature under strict 5-level precedence:
//   request_body > http_header > runtime_policy > cli_default > built-in auto.
// Throws std::invalid_argument (fail-loud, zero silent fallback) when ForceOn is requested
// for a capability not supported by the active backend.
inline PolicyResolution resolve_feature_policy(PolicyFeature feature, const PolicyCapabilities& caps,
                                               const PolicyLayer& cli_default, const PolicyLayer& runtime_policy,
                                               const PolicyLayer& http_header, const PolicyLayer& request_body) {
  PolicyResolution out;
  out.feature = feature;
  out.supported = caps.supports(feature);

  if (const auto m = request_body.slot(feature); m.has_value()) {
    out.requested_policy = *m;
    out.source = PolicySource::RequestBody;
  } else if (const auto m = http_header.slot(feature); m.has_value()) {
    out.requested_policy = *m;
    out.source = PolicySource::HttpHeader;
  } else if (const auto m = runtime_policy.slot(feature); m.has_value()) {
    out.requested_policy = *m;
    out.source = PolicySource::RuntimePolicy;
  } else if (const auto m = cli_default.slot(feature); m.has_value()) {
    out.requested_policy = *m;
    out.source = PolicySource::CliFlag;
  } else {
    out.requested_policy = PolicyMode::Auto;
    out.source = PolicySource::BuiltInAuto;
  }

  out.human_override = (out.requested_policy != PolicyMode::Auto);

  if (out.requested_policy == PolicyMode::ForceOff) {
    out.effective_enabled = false;
    out.effective_mode = "forced_off";
    out.reason = "human_override_force_off_zero_diff";
    return out;
  }

  if (out.requested_policy == PolicyMode::ForceOn) {
    if (!out.supported) {
      std::string msg = std::string("policy force_on rejected for '") + to_string(feature) + "': " +
                        caps.missing_capability_reason(feature);
      if (!caps.model_family.empty()) msg += " (model_family=" + caps.model_family + ")";
      throw std::invalid_argument(msg);
    }
    if (feature == PolicyFeature::PleOverlay && !caps.ple_overlay_loaded) {
      std::string msg = "policy force_on rejected for 'ple_overlay': no PLE overlay is currently loaded";
      if (!caps.model_family.empty()) msg += " (model_family=" + caps.model_family + ")";
      throw std::invalid_argument(msg);
    }
    out.effective_enabled = true;
    out.effective_mode = "forced_on";
    out.reason = "human_override_force_on";
    return out;
  }

  // PolicyMode::Auto — capability-gated and subject to the #1339 zero-throwaway wall.
  if (!out.supported) {
    out.effective_enabled = false;
    out.effective_mode = "auto_idle";
    out.reason = caps.missing_capability_reason(feature);
    return out;
  }

  switch (feature) {
    case PolicyFeature::LoopGuard: {
      ZeroThrowawayMetrics tier0;
      tier0.tier0_zero_gpu = true;
      tier0.throwaway_cost_ms = 0.0;
      out.effective_enabled = passes_zero_throwaway_wall(tier0);
      out.effective_mode = out.effective_enabled ? "auto_active" : "auto_idle";
      out.reason = "tier0_zero_gpu_exact_period_guard";
      break;
    }
    case PolicyFeature::PleOverlay: {
      if (caps.ple_overlay_loaded) {
        out.effective_enabled = true;
        out.effective_mode = "auto_active";
        out.reason = "tier1_zero_copy_ple_overlay_loaded";
      } else {
        out.effective_enabled = false;
        out.effective_mode = "auto_idle";
        out.reason = "no_ple_overlay_installed";
      }
      break;
    }
    case PolicyFeature::NgramDraft: {
      if (passes_zero_throwaway_wall(caps.ngram_metrics)) {
        out.effective_enabled = true;
        out.effective_mode = "auto_active";
        out.reason = "passes_zero_throwaway_wall";
      } else {
        out.effective_enabled = false;
        out.effective_mode = "auto_idle";
        out.reason = "gated_by_1339_zero_throwaway_wall";
      }
      break;
    }
    case PolicyFeature::VerifiedLedger: {
      if (!caps.verifiable_request && !caps.ledger_metrics.tier0_zero_gpu && !caps.ledger_metrics.tier1_zero_copy &&
          caps.ledger_metrics.skip_savings_ms <= 0.0) {
        out.effective_enabled = false;
        out.effective_mode = "auto_idle";
        out.reason = "unverifiable_turn_zero_overhead";
      } else if (passes_zero_throwaway_wall(caps.ledger_metrics)) {
        out.effective_enabled = true;
        out.effective_mode = "auto_active";
        out.reason = "verifiable_turn_passes_zero_throwaway_wall";
      } else {
        out.effective_enabled = false;
        out.effective_mode = "auto_idle";
        out.reason = "gated_by_1339_zero_throwaway_wall";
      }
      break;
    }
    case PolicyFeature::KvFork: {
      ZeroThrowawayMetrics m = caps.kv_fork_metrics;
      if (!m.tier0_zero_gpu && !m.tier1_zero_copy && m.skip_savings_ms <= 0.0 && m.throwaway_cost_ms <= 0.0) {
        m.tier1_zero_copy = true;
      }
      if (passes_zero_throwaway_wall(m)) {
        out.effective_enabled = true;
        out.effective_mode = "auto_active";
        out.reason = "tier1_kv_prefix_rollback_available";
      } else {
        out.effective_enabled = false;
        out.effective_mode = "auto_idle";
        out.reason = "gated_by_1339_zero_throwaway_wall";
      }
      break;
    }
  }
  return out;
}

inline ResolvedRuntimePolicies resolve_all_policies(const PolicyCapabilities& caps, const PolicyLayer& cli_default,
                                                    const PolicyLayer& runtime_policy = {},
                                                    const PolicyLayer& http_header = {},
                                                    const PolicyLayer& request_body = {}) {
  ResolvedRuntimePolicies out;
  for (PolicyFeature f : kAllPolicyFeatures) {
    out.get(f) = resolve_feature_policy(f, caps, cli_default, runtime_policy, http_header, request_body);
  }
  return out;
}

}  // namespace ingine::model
