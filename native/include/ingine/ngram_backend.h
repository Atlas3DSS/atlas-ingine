// Unified N-Gram acceleration, native PLE/Engram, and PLOVL01 overlay contract.
// Pure C++20 header with zero CUDA, HIP, or POSIX dependencies so core, engine, serve,
// portable, and all model-family backends share exact policy/capability/telemetry types.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ingine::ngram {

// Tri-state control shared by policy knobs (NGram, LoopGuard, Spec, CounterSNARK).
enum class PolicyMode : std::uint8_t {
  Auto = 0,      // Engine decides via calibrated zero-throwaway gain > cost gate
  ForceOn = 1,   // Unconditional human override: ON (fail-loud 400 / exit-2 if backend lacks capability)
  ForceOff = 2,  // Unconditional human override: OFF (0-ULP bit-exact bypass)
};

// Concrete n-gram acceleration / memory backend kind.
enum class NGramBackendKind : std::uint8_t {
  Off = 0,
  NativeEngram = 1,            // In-weights PLE / DeepSeek Engram + PLOVL01 read-only disk-paged overlay
  ExternalNGramDraft = 2,      // Model-agnostic lossless suffix-match speculative drafting (zero weight edits)
  ExternalVerifiedLedger = 3,  // Model-agnostic exact SQLite CAS + mutable n-gram alias recall + 1.0x logprob miss gate
  Hybrid = 4,                  // Combines all available layers (NativeEngram if present + ExternalNGramDraft + VerifiedLedger)
};

inline constexpr const char* to_string(PolicyMode mode) noexcept {
  switch (mode) {
    case PolicyMode::ForceOn: return "force_on";
    case PolicyMode::ForceOff: return "force_off";
    default: return "auto";
  }
}

inline constexpr const char* to_string(NGramBackendKind kind) noexcept {
  switch (kind) {
    case NGramBackendKind::NativeEngram: return "native";
    case NGramBackendKind::ExternalNGramDraft: return "draft";
    case NGramBackendKind::ExternalVerifiedLedger: return "ledger";
    case NGramBackendKind::Hybrid: return "hybrid";
    default: return "off";
  }
}

inline std::string to_lower_ascii_copy(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

inline PolicyMode parse_policy_mode(std::string_view s) {
  const std::string low = to_lower_ascii_copy(s);
  if (low == "auto") return PolicyMode::Auto;
  if (low == "force_on" || low == "force-on" || low == "on" || low == "true" || low == "1") {
    return PolicyMode::ForceOn;
  }
  if (low == "force_off" || low == "force-off" || low == "off" || low == "false" || low == "0") {
    return PolicyMode::ForceOff;
  }
  throw std::invalid_argument("invalid ngram policy '" + std::string(s) +
                              "' (expected 'auto', 'force_on'/'on', or 'force_off'/'off')");
}

inline NGramBackendKind parse_ngram_backend_kind(std::string_view s) {
  const std::string low = to_lower_ascii_copy(s);
  if (low == "off" || low == "none") return NGramBackendKind::Off;
  if (low == "native" || low == "native_engram" || low == "native-engram" || low == "engram" || low == "ple") {
    return NGramBackendKind::NativeEngram;
  }
  if (low == "draft" || low == "external_ngram_draft" || low == "external-ngram-draft") {
    return NGramBackendKind::ExternalNGramDraft;
  }
  if (low == "ledger" || low == "external_verified_ledger" || low == "external-verified-ledger") {
    return NGramBackendKind::ExternalVerifiedLedger;
  }
  if (low == "hybrid") return NGramBackendKind::Hybrid;
  throw std::invalid_argument("invalid ngram backend kind '" + std::string(s) +
                              "' (expected 'off', 'native', 'draft', 'ledger', or 'hybrid')");
}

// Parses CLI --ngram-mode values, where "auto" maps to std::nullopt (defer to PolicyMode::Auto resolution).
inline std::optional<NGramBackendKind> parse_ngram_mode_option(std::string_view s) {
  const std::string low = to_lower_ascii_copy(s);
  if (low.empty() || low == "auto") return std::nullopt;
  return parse_ngram_backend_kind(s);
}

struct NGramCapabilities {
  bool has_native_engram_table = false;       // true: Qwen4Exp (PLE), DeepSeekV4 (Engram), future Gemma4
  bool supports_plovl01_overlay = false;      // true: Qwen4Exp + DeepSeekV4
  bool supports_external_ngram_draft = false; // true on generative backends once suffix drafter is wired
  bool supports_verified_ledger = true;       // true on generative backends (server/host seam)
  bool supports_token_logprobs = true;        // true once token logprobs are wired
  int native_max_ngram_size = 0;              // 3 for Qwen4Exp, 4 for DeepSeekV4, 0 for non-PLE models
  int native_head_dim = 0;                    // 128/160 for Qwen4Exp, engram_head_dim for DeepSeekV4
  int native_table_layers = 0;                // 1 for Qwen4Exp / DeepSeek SchemaB, 2 for DeepSeek SchemaA
  std::uint64_t native_table_rows = 0;        // total flat PLOVL01-addressable rows across native tables
};

struct NGramTelemetry {
  NGramBackendKind active_kind = NGramBackendKind::Off;
  PolicyMode effective_policy = PolicyMode::Auto;
  bool human_override = false;
  // Native PLE/Engram + PLOVL01 counters
  std::uint64_t native_lookups = 0;
  std::uint64_t native_cache_hits = 0;
  std::uint64_t native_cache_misses = 0;
  std::uint64_t native_cache_evictions = 0;
  std::uint64_t overlay_hits = 0;
  std::uint64_t overlay_entries = 0;
  std::uint64_t base_table_edits = 0;  // invariant: base_table_edits == 0
  double native_lookup_ms_total = 0.0;
  // External lossless suffix n-gram drafter counters
  std::uint64_t draft_queries = 0;
  std::uint64_t draft_hits = 0;
  std::uint64_t draft_proposed_tokens = 0;
  std::uint64_t draft_accepted_tokens = 0;
  std::uint64_t draft_auto_cooloff_steps = 0;
  std::uint64_t draft_cost_guard_mutes = 0;
  std::uint64_t harvest_promoted_spans = 0;
  std::uint64_t harvest_rejected_spans = 0;
  std::uint64_t harvest_tombstone_blocks = 0;
  // External Verified Ledger / mutable n-gram recall counters
  std::uint64_t ledger_exact_hits = 0;
  std::uint64_t ledger_ngram_hits = 0;
  std::uint64_t ledger_misses = 0;
  std::uint64_t ledger_quarantine_blocks = 0;
};

struct NGramPolicyResolution {
  NGramBackendKind active_kind = NGramBackendKind::Off;
  PolicyMode effective_policy = PolicyMode::Auto;
  bool human_override = false;
  std::string reason;
};

// Fail-closed / fail-loud capability validation and policy resolution.
// Never silently downgrades PolicyMode::ForceOn, an explicit incompatible NGramBackendKind,
// or an overlay request on a backend lacking the required capability.
inline NGramPolicyResolution resolve_ngram_policy(PolicyMode requested_policy,
                                                  std::optional<NGramBackendKind> requested_kind,
                                                  const NGramCapabilities& caps,
                                                  bool has_overlay_request = false,
                                                  bool has_verified_ledger_db = false) {
  if (requested_policy == PolicyMode::ForceOff) {
    if (requested_kind.has_value() && *requested_kind != NGramBackendKind::Off) {
      throw std::invalid_argument("ngram policy conflict: force_off cannot be combined with explicit mode '" +
                                  std::string(to_string(*requested_kind)) + "'");
    }
    if (has_overlay_request) {
      throw std::invalid_argument("ngram policy conflict: --ple-overlay cannot be combined with force_off");
    }
    return NGramPolicyResolution{NGramBackendKind::Off, PolicyMode::ForceOff, true, "forced_off"};
  }

  if (requested_kind.has_value() && *requested_kind == NGramBackendKind::Off) {
    if (requested_policy == PolicyMode::ForceOn) {
      throw std::invalid_argument("ngram policy conflict: force_on cannot be combined with mode 'off'");
    }
    if (has_overlay_request) {
      throw std::invalid_argument("ngram policy conflict: --ple-overlay cannot be combined with mode 'off'");
    }
    return NGramPolicyResolution{NGramBackendKind::Off, PolicyMode::ForceOff, true, "explicit_off"};
  }

  if (has_overlay_request && (!caps.has_native_engram_table || !caps.supports_plovl01_overlay)) {
    throw std::invalid_argument(
        "PLOVL01 overlay requested but model backend lacks native Engram/PLE overlay capability "
        "(has_native_engram_table=" +
        std::string(caps.has_native_engram_table ? "true" : "false") +
        ", supports_plovl01_overlay=" + std::string(caps.supports_plovl01_overlay ? "true" : "false") + ")");
  }

  const bool is_force_on = (requested_policy == PolicyMode::ForceOn);

  if (requested_kind.has_value()) {
    switch (*requested_kind) {
      case NGramBackendKind::NativeEngram:
        if (!caps.has_native_engram_table) {
          throw std::invalid_argument(
              "ngram mode 'native' requested but model backend lacks capability 'has_native_engram_table'");
        }
        return NGramPolicyResolution{NGramBackendKind::NativeEngram,
                                     is_force_on ? PolicyMode::ForceOn : PolicyMode::Auto, true,
                                     is_force_on ? "forced_native_engram" : "explicit_native_engram"};

      case NGramBackendKind::ExternalNGramDraft:
        if (!caps.supports_external_ngram_draft) {
          throw std::invalid_argument(
              "ngram mode 'draft' requested but model backend lacks capability 'supports_external_ngram_draft'");
        }
        return NGramPolicyResolution{NGramBackendKind::ExternalNGramDraft,
                                     is_force_on ? PolicyMode::ForceOn : PolicyMode::Auto, true,
                                     is_force_on ? "forced_external_draft" : "explicit_external_draft"};

      case NGramBackendKind::ExternalVerifiedLedger:
        if (!caps.supports_verified_ledger || !has_verified_ledger_db) {
          throw std::invalid_argument(
              "ngram mode 'ledger' requested but backend lacks verified ledger support or no ledger database is configured");
        }
        return NGramPolicyResolution{NGramBackendKind::ExternalVerifiedLedger,
                                     is_force_on ? PolicyMode::ForceOn : PolicyMode::Auto, true,
                                     is_force_on ? "forced_verified_ledger" : "explicit_verified_ledger"};

      case NGramBackendKind::Hybrid: {
        const bool any_layer = caps.has_native_engram_table || caps.supports_external_ngram_draft ||
                               (caps.supports_verified_ledger && has_verified_ledger_db);
        if (!any_layer) {
          throw std::invalid_argument(
              "ngram mode 'hybrid' requested but model backend has no available native Engram table, "
              "external n-gram drafter, or configured verified ledger");
        }
        return NGramPolicyResolution{NGramBackendKind::Hybrid,
                                     is_force_on ? PolicyMode::ForceOn : PolicyMode::Auto, true,
                                     is_force_on ? "forced_hybrid" : "explicit_hybrid"};
      }

      case NGramBackendKind::Off:
        break;
    }
  }

  if (is_force_on) {
    if (caps.has_native_engram_table) {
      return NGramPolicyResolution{NGramBackendKind::NativeEngram, PolicyMode::ForceOn, true, "forced_on_native_engram"};
    }
    if (caps.supports_external_ngram_draft) {
      return NGramPolicyResolution{NGramBackendKind::ExternalNGramDraft, PolicyMode::ForceOn, true,
                                   "forced_on_external_draft"};
    }
    if (caps.supports_verified_ledger && has_verified_ledger_db) {
      return NGramPolicyResolution{NGramBackendKind::ExternalVerifiedLedger, PolicyMode::ForceOn, true,
                                   "forced_on_verified_ledger"};
    }
    throw std::invalid_argument(
        "ngram policy 'force_on' requested but model backend lacks 'has_native_engram_table', "
        "'supports_external_ngram_draft', and a configured verified ledger (fail-loud; no silent fallback)");
  }

  // PolicyMode::Auto with no explicit kind override.
  if (caps.has_native_engram_table) {
    return NGramPolicyResolution{NGramBackendKind::NativeEngram, PolicyMode::Auto, false, "auto_native_engram"};
  }
  return NGramPolicyResolution{NGramBackendKind::Off, PolicyMode::Auto, false, "auto_no_native_engram"};
}

}  // namespace ingine::ngram
