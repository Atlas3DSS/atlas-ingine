// SPDX-License-Identifier: Apache-2.0
// Pure C++20, CUDA-free Verified Ledger external recall contract, ASSUME_DEFAULT_CRAP
// prompt-injection quarantine, and free 1.0x 8-feature logprob miss-gate router.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::ledger {

// Tri-state recall control policy (X-Ingine-Recall: auto|on|off).
// Off is a strict 0-diff bypass: messages, prompt_ids, root_prefix_tokens, and sampling are untouched.
enum class RecallMode : std::uint8_t {
  Auto = 0,
  On = 1,
  Off = 2,
};

const char* to_string(RecallMode mode) noexcept;
std::optional<RecallMode> parse_recall_mode(std::string_view raw) noexcept;

// Entry class strictly separates exact typed variables (Var: zero n-gram fuzzing, immutable kind)
// from factual/prose entries (Fact/Prose: normalized 2..8-gram alias recall).
enum class LedgerEntryKind : std::uint8_t {
  Var = 0,
  Fact = 1,
  Prose = 2,
};

const char* to_string(LedgerEntryKind kind) noexcept;
std::optional<LedgerEntryKind> parse_entry_kind(std::string_view raw) noexcept;

struct QuarantineScanResult {
  bool clean = true;
  std::vector<std::string> matched_rules;
};

// Deterministic ASSUME_DEFAULT_CRAP prompt-injection, control-token, tool-directive, script/SQL,
// and hidden-Unicode scanner matching ledger/verified_engram/engram_ingest.py.
QuarantineScanResult scan_assume_default_crap(std::string_view text);

// Normalizes a query or alias into canonical space-separated lowercase [a-z0-9]+ tokens.
std::string normalize_ngram_key(std::string_view text);

// Extracts deterministic normalized token n-grams (longest/most-specific first), matching engram_store.py.
std::vector<std::string> extract_ngrams(std::string_view text, int min_n = 2, int max_n = 8);

// Single token logprob observation from one standard 1.0x pass (OpenAI logprobs=true, top_logprobs=5).
struct LogprobTokenSample {
  double logprob = -5.0;
  std::vector<double> top_logprobs;
};

// Free 1.0x 8-feature uncertainty profile matching engram_router.compute_logprob_uncertainty().
struct LogprobUncertainty1x {
  double mean_neg_logprob = 5.0;
  double max_neg_logprob = 5.0;
  double p90_neg_logprob = 5.0;
  double min_top1_top2_margin = 0.0;
  double mean_top1_top2_margin = 0.0;
  double mean_top5_entropy = 1.6094;
  double max_top5_entropy = 1.6094;
  double low_conf_token_frac = 1.0;
  double uncertainty_score = 1.0;
  int token_count = 0;
};

LogprobUncertainty1x compute_logprob_uncertainty_1x(std::span<const LogprobTokenSample> samples);

struct MissGateDecision {
  bool fire_recall = false;
  double uncertainty_score = 0.0;
  double threshold = 0.45;
  std::string reason;
  LogprobUncertainty1x features;
};

// Fires external recall/search strictly on verified exact keys, expired TTL, or 1.0x logprob uncertainty >= threshold.
MissGateDecision evaluate_miss_gate_1x(std::span<const LogprobTokenSample> samples, double threshold = 0.45,
                                       bool has_exact_key = false, bool expired_ttl = false);

struct VerifiedLedgerEntry {
  std::string ns = "default";
  std::string entity_key;
  LedgerEntryKind kind = LedgerEntryKind::Fact;
  std::string canonical_value;
  std::string value_type = "str";
  std::string status = "verified";
  std::uint64_t version = 1;
  std::string source_url;
  std::string fetched_utc;
  std::int64_t fetched_epoch_s = 0;
  std::int64_t ttl_s = 86400;
  int corroboration_count = 1;
  std::string excerpt_sha256;
  std::vector<std::string> aliases;  // MUST remain empty when kind == LedgerEntryKind::Var
};

struct RecallHit {
  VerifiedLedgerEntry entry;
  std::string match_kind;   // "exact_var_template" | "exact_var_key" | "exact_fact_key" | "ngram_alias"
  std::string matched_key;  // exact key or normalized n-gram that fired
};

struct RecallQueryResult {
  std::vector<RecallHit> hits;
  int quarantined_candidates = 0;
  int expired_skipped = 0;
  std::string formatted_block;  // compact read-only [VERIFIED_LEDGER] block; empty if hits.empty()
};

struct VerifiedLedgerStatus {
  bool loaded = false;
  bool chain_verified = false;
  RecallMode default_mode = RecallMode::Auto;
  std::string source_path;
  std::string journal_head_hash;
  std::string source_journal_head_hash;
  std::string ledger_sha256;
  std::uint64_t total_entries = 0;
  std::uint64_t var_entries = 0;
  std::uint64_t fact_prose_entries = 0;
  std::uint64_t ngram_aliases = 0;
  std::uint64_t journal_seq = 0;
  std::uint64_t queries_total = 0;
  std::uint64_t hits_total = 0;
  std::uint64_t bypass_off_total = 0;
  std::uint64_t quarantined_total = 0;
  std::uint64_t cas_conflicts_total = 0;
  std::uint64_t root_prefix_preserved_total = 0;
};

struct RecallRequestOutcome {
  RecallMode effective_mode = RecallMode::Auto;
  std::string mode_source = "auto";  // "auto" | "human_override"
  int hits = 0;
  int quarantined = 0;
  bool injected = false;
  bool root_prefix_preserved = true;
};

}  // namespace ingine::ledger
