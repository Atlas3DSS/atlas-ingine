// SPDX-License-Identifier: Apache-2.0
// LFG-v1.0-BestFit Live Opt-In Mode (default OFF = exact 0.000000 KLD parity).
//
// Strictly includes ONLY the 4 audited surviving components pinned in
// lfg_v1_bestfit_baseline_lock_20261215.json (sha256 bb90a5fa...):
//   1. Verified Ledger (SQLite CAS + SHA-256 hash chain + CALL/END_CALL exact state)
//   2. Monotonic Keep-Best deterministic verify-and-retry (SNARK-Kill + full-KV T1/T4 sparse poke, strict r_to_w == 0)
//   3. Optional 1-token Atlas/LFG-Critic-4B silent-failure escalation router (OOF-calibrated thresholds)
//   4. Exact Toggle-OFF parity (0.000000 KLD) + separate RMSNorm slot isolation
//
// Strictly excludes all 7 Brined Nogoods (brine_pool_lfg_killed_nogoods_20261215.json,
// sha256 2d66dcd8...): NOGOOD-LFG-01 through NOGOOD-LFG-07.
#pragma once

#include "ingine/generator.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ingine::serve {

using Json = nlohmann::ordered_json;

inline constexpr std::string_view kLfgBestFitVersion = "LFG-v1.0-BestFit";
inline constexpr std::string_view kLfgBestFitLockSchema = "atlas_lfg_bestfit_lock/v1";
inline constexpr std::string_view kLfgBestFitLockSha256 =
    "bb90a5fa27cc6331b767e894178a54f4f28c3197e09f8f1125f872e02b4f5f2e";
inline constexpr std::string_view kLfgBrinePoolSchema = "atlas_brine_pool_nogoods/v1";
inline constexpr std::string_view kLfgBrinePoolSha256 =
    "2d66dcd899a61352f8dc9fe58035770e071a556c5567deca50fec9e8047fdafa";
inline constexpr std::array<std::string_view, 7> kLfgExcludedNogoodIds = {
    "NOGOOD-LFG-01", "NOGOOD-LFG-02", "NOGOOD-LFG-03", "NOGOOD-LFG-04",
    "NOGOOD-LFG-05", "NOGOOD-LFG-06", "NOGOOD-LFG-07",
};
inline constexpr std::array<std::string_view, 14> kLfgV2PoppedNogoodIds = {
    "NG-POP-01", "NG-POP-02", "NG-POP-03", "NG-POP-04", "NG-POP-05",
    "NG-POP-06", "NG-POP-07", "NG-POP-08", "NG-POP-09", "NG-POP-10",
    "NOGOOD-W10-POKERMASK", "NOGOOD-W10-VOL-LR", "NOGOOD-W10-OP-ROLL-AUX000",
    "NOGOOD-A3-DUOATTENTION",
};

inline constexpr std::size_t kLfgMaxHopChain = 4u;
inline constexpr int kLfgDefaultMaxRetries = 2;
inline constexpr int kLfgMaxRetriesCeiling = 4;
inline constexpr double kLfgDefaultCriticThreshold = 0.50;
inline constexpr std::size_t kLfgMaxCriticResponseBytes = 256u * 1024u;
inline constexpr std::size_t kLfgMaxEscalateResponseBytes = 16u * 1024u * 1024u;
inline constexpr std::size_t kLfgMaxCriticPromptExcerptBytes = 8192u;
inline constexpr int kLfgMaxJsonDepth = 64;

enum class LfgVerifierMode : std::uint8_t {
  NonEmpty = 0,
  JsonObject = 1,
  Contains = 2,
  ExactMatch = 3,
  CodeBalanced = 4,
  CallEndCallBalanced = 5,
  LedgerConsistent = 6,
};

const char* to_string(LfgVerifierMode mode) noexcept;
LfgVerifierMode parse_lfg_verifier_mode(std::string_view raw);

enum class LfgSparsePokeMode : std::uint8_t {
  Off = 0,
  T1 = 1,
  T4 = 2,
  T1T4 = 3,
};

const char* to_string(LfgSparsePokeMode mode) noexcept;
LfgSparsePokeMode parse_lfg_sparse_poke_mode(std::string_view raw);

// Server-side endpoint for optional 1-token critic or escalation target.
// Endpoints are strictly operator-configured (never accepted from per-request JSON).
struct LfgEndpoint {
  std::string base_url;        // empty => unconfigured (zero outbound HTTP calls)
  std::string api_key;         // optional Bearer token; never logged or exposed in /health
  std::string model_override;  // optional model id rewrite on forwarded request
  int connect_timeout_ms = 2500;
  int read_timeout_ms = 5000;

  [[nodiscard]] bool configured() const noexcept { return !base_url.empty(); }
};

struct LfgBestFitOptions {
  // STRICTLY DEFAULT-OFF: default requests run the exact unmodified path (0.000000 KLD parity).
  bool enabled = false;
  int max_retries = kLfgDefaultMaxRetries;  // bounded [0, 4]
  bool snark_kill = true;
  LfgSparsePokeMode sparse_poke = LfgSparsePokeMode::T1T4;
  double critic_threshold = kLfgDefaultCriticThreshold;  // OOF-calibrated threshold in [0.0, 1.0]
  LfgEndpoint critic;
  LfgEndpoint escalate = {{}, {}, {}, 2500, 60000};
  // Loopback-only SSRF defense by default; non-loopback critic/escalate URLs require explicit opt-in.
  bool allow_remote_urls = false;
  // Separate RMSNorm slot isolation invariant (must remain true).
  bool require_separate_rmsnorm_slot = true;
};

struct LfgBestFitRequestConfig {
  bool enabled = true;
  std::optional<int> max_retries;
  std::optional<bool> snark_kill;
  std::optional<LfgSparsePokeMode> sparse_poke;
  LfgVerifierMode verifier_mode = LfgVerifierMode::NonEmpty;
  std::string expected;
  std::optional<double> critic_threshold;
  bool verifier_explicit = false;
};

struct LfgBrinedNogoodMatch {
  std::string_view nogood_id;
  std::string_view rule;
};

// Returns the matching Brine Pool nogood ID and rule if `key` attempts to enable a killed LFG mechanism.
std::optional<LfgBrinedNogoodMatch> match_lfg_brined_nogood_key(std::string_view key) noexcept;

// Checks whether a parsed upstream host is strictly loopback (localhost, 127.0.0.0/8, ::1, [::1]).
bool is_loopback_upstream_host(std::string_view host) noexcept;

// Validates server-side LfgBestFitOptions eagerly at startup (throws std::invalid_argument on violation).
void validate_lfg_bestfit_options(const LfgBestFitOptions& opts);

// Parses header value for X-Ingine-Lfg-Bestfit ("on"|"true"|"1" -> true; "off"|"false"|"0" -> false).
// Throws std::invalid_argument on any other value.
bool parse_lfg_toggle_header(std::string_view raw);

// Strict iterative JSON parser (depth <= max_depth, finite floats, optional duplicate-key rejection).
Json parse_lfg_strict_json(std::string_view text, int max_depth = kLfgMaxJsonDepth,
                           bool reject_duplicate_keys = true);

struct LfgVerifyOutcome {
  bool passed = false;
  std::string reason;
};

struct LfgSnarkOutcome {
  bool clean = true;
  std::string reason;
};

// Deterministic LIFO CALL / END_CALL frame-stack balance check.
// When `include_bare_call_words` is false, bare uppercase prose like "CALL NOW" is ignored unless
// END_CALL / [CALL:...] / CALL(...) structured markers appear in `text`.
bool check_call_end_call_balance(std::string_view text, bool* saw_markers_out = nullptr,
                                 std::string* reason_out = nullptr, bool include_bare_call_words = true);

// Deterministic balanced-delimiter and code-fence hygiene check (zero shell execution).
bool check_code_balanced(std::string_view text, std::string* reason_out = nullptr);

// SNARK-Kill gate: catches stopping loop events, error/loop finish reasons, empty collapse,
// and (when explicitly requested via CALL protocol mode) unbalanced CALL/END_CALL frames.
LfgSnarkOutcome evaluate_lfg_snark_kill(std::string_view content, bool has_tool_calls,
                                        const std::optional<std::string>& finish_reason, bool stopped_by_loop,
                                        int tool_loop_hits, bool check_call_markers = false);

// Deterministic output verifier for Monotonic Keep-Best.
LfgVerifyOutcome evaluate_lfg_verifier(LfgVerifierMode mode, std::string_view expected, std::string_view content,
                                       bool has_tool_calls,
                                       const std::vector<std::pair<std::string, std::string>>& recalled_ledger_vars);

// Deterministic full-KV T1/T4 sparse poke sampling preparation for retry attempt >= 1.
// Never truncates, mutates, or excises prompt_ids or root_prefix_tokens (NOGOOD-LFG-03/04 compliant).
struct LfgRetrySamplingPlan {
  model::Sampling sampling;
  std::string poke_label;
};
LfgRetrySamplingPlan prepare_lfg_retry_sampling(const model::Sampling& base_sampling,
                                                std::span<const std::int32_t> prompt_ids, int attempt_index,
                                                LfgSparsePokeMode poke_mode, bool snark_kill);

// Monotonic Keep-Best candidate record and commit-or-keep selector (strict r_to_w == 0 invariant).
struct LfgCandidateQuality {
  int attempt_index = 0;
  std::string source = "local";  // "local" | "escalate"
  std::string poke_label = "primary";
  bool verifier_passed = false;
  bool snark_clean = true;
  bool truncated = false;
  std::optional<double> critic_p_fail;
  int completion_tokens = 0;
  std::string output_sha256;
  std::string verifier_reason;
  std::string snark_reason;
};

struct LfgAttemptTraceEntry {
  int attempt_index = 0;
  std::string source;
  std::string poke_label;
  bool verifier_passed = false;
  bool snark_clean = true;
  bool truncated = false;
  bool committed = false;
  bool r_to_w_prevented = false;
  std::optional<double> critic_p_fail;
  int completion_tokens = 0;
  std::string output_sha256;
  std::string verifier_reason;
  std::string snark_reason;
  std::string decision_reason;
};

class MonotonicCandidateSelector {
 public:
  // Evaluates a candidate against the current incumbent under strict commit-or-keep monotonicity.
  // Returns true iff `cand` replaces the incumbent; guaranteed never to degrade a passing invariant (r_to_w == 0).
  bool consider(const LfgCandidateQuality& cand, bool escalated_after_critic_flag = false);

  // Records a critic score on the current incumbent without changing attempt ordering.
  void attach_incumbent_critic_score(double p_fail);

  // Records a hard-rejected candidate (e.g. schema-violating escalation under response_format) in trace
  // without ever installing or replacing `best_`; increments `r_to_w_prevented` when an incumbent exists.
  void record_rejected_candidate(const LfgCandidateQuality& cand, std::string_view decision_reason);

  [[nodiscard]] bool has_best() const noexcept { return best_.has_value(); }
  [[nodiscard]] const LfgCandidateQuality& best() const { return *best_; }
  [[nodiscard]] int selected_attempt() const noexcept { return best_ ? best_->attempt_index : -1; }
  [[nodiscard]] const std::vector<LfgAttemptTraceEntry>& trace() const noexcept { return trace_; }
  [[nodiscard]] std::uint64_t w_to_r_commits() const noexcept { return w_to_r_commits_; }
  [[nodiscard]] std::uint64_t r_to_w_prevented() const noexcept { return r_to_w_prevented_; }
  [[nodiscard]] std::uint64_t r_to_w_regressions() const noexcept { return r_to_w_regressions_; }
  [[nodiscard]] std::uint64_t snark_kills() const noexcept { return snark_kills_; }

 private:
  std::optional<LfgCandidateQuality> best_;
  std::vector<LfgAttemptTraceEntry> trace_;
  std::uint64_t w_to_r_commits_ = 0;
  std::uint64_t r_to_w_prevented_ = 0;
  std::uint64_t r_to_w_regressions_ = 0;
  std::uint64_t snark_kills_ = 0;
};

// 1-token Atlas/LFG-Critic-4B scoring outcome.
struct LfgCriticResult {
  bool ok = false;
  double p_fail = 0.0;
  std::string raw_token;
  std::string score_source;  // "logprobs" | "token_text"
  std::string error;
};

// Formats a candidate answer (including serialized tool_calls if present) for 1-token critic evaluation.
std::string format_lfg_candidate_for_critic(std::string_view content, const Json& tool_calls);

// Validates that an OpenAI tool_calls array contains only well-formed function calls with valid JSON arguments.
bool validate_lfg_tool_calls(const Json& tool_calls);

// Parses a 1-token OpenAI /v1/chat/completions response from Atlas/LFG-Critic-4B into calibrated p_fail in [0, 1].
LfgCriticResult parse_lfg_critic_response(const Json& resp_json);

// Calls the configured 1-token critic endpoint (strictly outside any server mutex). Fail-closed on any HTTP/parse error.
LfgCriticResult call_lfg_critic_1tok(const LfgEndpoint& critic_ep, std::string_view user_prompt,
                                     std::string_view candidate_content, std::string_view verifier_reason,
                                     const std::vector<std::pair<std::string, std::string>>& recalled_vars,
                                     std::string_view hop_token = "1");

struct LfgEscalateResult {
  bool ok = false;
  int http_status = 0;
  std::string model;
  std::string content;
  std::string reasoning_content;
  Json tool_calls = Json::array();
  std::optional<std::string> finish_reason;
  Json usage = Json::object();
  std::string error;
};

// Forwards a sanitized non-streaming OpenAI chat completion request to the configured escalation endpoint
// (strictly outside any server mutex). Fail-closed on any HTTP/parse error.
LfgEscalateResult call_lfg_escalate_completion(const LfgEndpoint& escalate_ep, const Json& incoming_body,
                                               std::string_view hop_token = "1");

struct LfgBestFitAggregateStats {
  std::uint64_t requests_total = 0;
  std::uint64_t toggle_off_bypasses_total = 0;
  std::uint64_t attempts_total = 0;
  std::uint64_t retries_total = 0;
  std::uint64_t verifier_passes_total = 0;
  std::uint64_t verifier_failures_total = 0;
  std::uint64_t snark_kills_total = 0;
  std::uint64_t w_to_r_commits_total = 0;
  std::uint64_t r_to_w_prevented_total = 0;
  std::uint64_t r_to_w_regressions_total = 0;  // strictly 0 by construction
  std::uint64_t critic_calls_total = 0;
  std::uint64_t critic_flags_total = 0;
  std::uint64_t critic_errors_total = 0;
  std::uint64_t escalations_attempted_total = 0;
  std::uint64_t escalations_committed_total = 0;
  std::uint64_t escalations_rejected_monotonic_total = 0;
  std::uint64_t nogood_rejections_total = 0;
};

// Serializes LFG-v1.0-BestFit status, lock provenance, excluded nogoods, RMSNorm slot isolation, and counters
// for GET /health and GET /stats (never leaks API keys or raw upstream URLs).
Json lfg_bestfit_status_json(const LfgBestFitOptions& opts, const LfgBestFitAggregateStats& stats,
                             bool verified_ledger_loaded, bool verified_ledger_chain_verified,
                             bool overlay_slot_isolated);

// Serializes per-request `lfg_bestfit_trace` JSON attached only when LFG-v1.0-BestFit was active on the request.
Json lfg_bestfit_trace_json(const MonotonicCandidateSelector& selector, LfgVerifierMode verifier_mode,
                            LfgSparsePokeMode poke_mode, bool snark_kill_enabled, bool critic_called,
                            bool critic_flagged, const std::optional<LfgCriticResult>& critic_res,
                            double critic_threshold, bool escalation_attempted, bool escalation_committed,
                            const std::string& escalation_note, bool verified_ledger_loaded,
                            bool verified_ledger_chain_verified, int verified_ledger_hits,
                            bool overlay_slot_isolated, bool separate_rmsnorm_slot_isolation);

}  // namespace ingine::serve
