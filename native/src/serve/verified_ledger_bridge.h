// SPDX-License-Identifier: Apache-2.0
// Thread-safe C++20 Verified Ledger external recall bridge for ingine-serve.
// Zero external database dependencies (pure C++20 + nlohmann::json + core/sha256.h);
// loads canonical JSON snapshots directly and verifies/exports live SQLite CAS ledgers
// via bounded read-only Python sqlite3 subprocess (fork/exec, never shell).
#pragma once

#include "ingine/deictic_frame_stack.h"
#include "ingine/ngram_drafter.h"
#include "ingine/verified_ledger_recall.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ingine::serve {

using Json = nlohmann::ordered_json;

struct VerifiedLedgerOptions {
  std::filesystem::path ledger_path;  // optional startup .json or .sqlite/.db Verified Ledger path
  ledger::RecallMode default_mode = ledger::RecallMode::Auto;
  std::string default_namespace = "default";
  int max_hits_per_turn = 6;
  double miss_gate_threshold = 0.45;
  bool include_provisional = false;
};

class VerifiedLedgerBridge {
 public:
  explicit VerifiedLedgerBridge(VerifiedLedgerOptions options = {});

  // Loads a canonical JSON snapshot string into memory (validating schema_version, verified_chain,
  // ASSUME_DEFAULT_CRAP quarantine, kind="var" zero-alias & immutability invariants).
  // Throws std::invalid_argument on schema/quarantine/integrity errors.
  ledger::VerifiedLedgerStatus load_snapshot_json(std::string_view json_text, bool replace_all = true);

  // Loads a startup .json snapshot or live .sqlite/.sqlite3/.db Verified Ledger file (fail-closed).
  ledger::VerifiedLedgerStatus load_file(const std::filesystem::path& path);

  // Optimistic CAS upsert for in-process mutations & deterministic unit/server testing.
  // expected_version == 0 requires new key; expected_version > 0 requires exact version match.
  // Enforces ASSUME_DEFAULT_CRAP quarantine, kind="var" zero-alias + immutability, and hash-chained journal.
  bool upsert_cas(const ledger::VerifiedLedgerEntry& entry, std::uint64_t expected_version,
                  std::string* error_out = nullptr);

  // Clears all in-memory entries and resets loaded state cleanly.
  ledger::VerifiedLedgerStatus clear();

  // Verifies SHA-256 hash-chained journal and live entry integrity (fail-closed).
  bool verify_integrity() const;

  // Queries the Verified Ledger for exact kind="var" matches (zero n-gram fuzzing) and normalized
  // 2..8-gram kind="fact"|"prose" alias matches. Throws std::runtime_error if integrity is compromised.
  ledger::RecallQueryResult query(std::string_view text, std::string_view ns = {}, std::int64_t now_epoch_s = 0,
                                  int max_hits = 0);

  // Host-side deterministic coordinate-bound exact kind="var" lookup (EXP3H SEAM-6).
  // Resolves the canonical entity_key purely on the host runtime without LLM-emitted coordinate strings.
  // Fails closed if either the HostFrameStack journal or VerifiedLedgerBridge chain is tampered.
  ledger::RecallQueryResult query_host_frame_var(
      const ledger::HostFrameStack& stack, std::string_view entity_name,
      ledger::FrameKeyMode mode = ledger::FrameKeyMode::FullCoordinate, std::string_view ns = {},
      std::int64_t now_epoch_s = 0);

  // Records a strict X-Ingine-Recall: off bypass or a verified root-prefix preservation event.
  void record_bypass_off();
  void record_root_prefix_preserved();

  bool is_loaded() const;
  ledger::RecallMode default_mode() const;
  ledger::VerifiedLedgerStatus status() const;
  std::vector<ledger::VerifiedLedgerEntry> snapshot_entries() const;

  // Test-only tamper hook to prove fail-closed TamperDetected refusal on subsequent query/verify.
  void tamper_entry_value_for_test(const std::string& ns, const std::string& entity_key,
                                   const std::string& corrupted_value);

  // Dual-Polarity O(1) N-gram custody (positive verified spans + state-scoped MVM_04 negative tombstones).
  // Attached ring is strictly tokenizer-pinned; all mutations pass ASSUME_DEFAULT_CRAP + <0 sentinel guards
  // and append to a dedicated SHA-256 hash-chained dual-polarity audit journal.
  void attach_dual_polarity_ring(std::shared_ptr<model::NgramCorpusRing> ring);
  std::shared_ptr<model::NgramCorpusRing> dual_polarity_ring() const;

  bool record_dual_polarity_positive_span(std::string_view source_key, std::span<const std::int32_t> tokens,
                                          std::size_t* indexed_out = nullptr, std::string* error_out = nullptr);
  bool record_dual_polarity_tombstone(std::string_view scope_id, std::string_view state_id,
                                      std::span<const std::int32_t> suffix_tokens, std::int32_t ban_token,
                                      std::uint64_t cas_epoch, bool eternal, std::string_view reason,
                                      bool* inserted_out = nullptr, std::string* error_out = nullptr);
  bool record_dual_polarity_retry(std::string_view scope_id, std::uint64_t new_cas_epoch, std::string_view state_id,
                                  model::DualPolarityScopeState* state_out = nullptr, std::string* error_out = nullptr);
  bool reset_dual_polarity_scope(std::string_view scope_id, std::string_view state_id,
                                 std::uint64_t expected_cas_epoch, std::string_view reason,
                                 std::size_t* cleared_out = nullptr, std::string* error_out = nullptr);
  bool verify_dual_polarity_journal() const;
  std::string dual_polarity_journal_head_hash() const;
  std::uint64_t dual_polarity_journal_seq() const;

 private:
  struct DualPolarityAuditRecord {
    std::uint64_t seq = 0;
    std::string prev_hash;
    std::string entry_hash;
    std::string op;  // "positive_span" | "tombstone" | "retry" | "scope_reset"
    std::string scope_id;
    std::string state_id;
    std::uint64_t cas_epoch = 0;
    std::int32_t ban_token = -1;
    bool eternal = false;
    std::string detail;
  };
  static std::string compute_dp_journal_hash(const DualPolarityAuditRecord& rec);
  bool verify_dp_journal_locked() const;
  struct JournalRecord {
    std::uint64_t seq = 0;
    std::string prev_hash;
    std::string entry_hash;
    std::string ns;
    std::string entity_key;
    ledger::LedgerEntryKind kind = ledger::LedgerEntryKind::Fact;
    std::uint64_t version = 0;
    std::string canonical_value;
    std::string status;
    std::string source_url;
    std::string fetched_utc;
  };

  static std::string make_composite_key(std::string_view ns, std::string_view key);
  static std::string compute_journal_hash(const JournalRecord& rec);
  static std::string compute_entries_digest(
      const std::unordered_map<std::string, ledger::VerifiedLedgerEntry>& entries);

  void rebuild_indexes_locked();
  bool verify_integrity_locked() const;
  ledger::VerifiedLedgerStatus status_locked() const;

  mutable std::mutex mu_;
  VerifiedLedgerOptions options_;
  bool loaded_ = false;
  bool chain_verified_ = false;
  std::string source_path_;
  std::string journal_head_hash_;
  std::string source_journal_head_hash_;
  std::string ledger_sha256_;
  std::unordered_map<std::string, ledger::VerifiedLedgerEntry> entries_;
  // Strict separation: var_keys_ ONLY stores kind="var" (exact lookup only, zero n-gram entries).
  std::unordered_map<std::string, std::string> var_exact_index_;
  // fact_exact_index_ and ngram_alias_index_ ONLY store kind in {"fact", "prose"}.
  std::unordered_map<std::string, std::string> fact_exact_index_;
  // Map from composite(ns, normalized_alias) -> list of composite entry keys (deterministic order).
  std::unordered_map<std::string, std::vector<std::string>> ngram_alias_index_;
  std::vector<JournalRecord> journal_;

  std::uint64_t queries_total_ = 0;
  std::uint64_t hits_total_ = 0;
  std::uint64_t bypass_off_total_ = 0;
  std::uint64_t quarantined_total_ = 0;
  std::uint64_t cas_conflicts_total_ = 0;
  std::uint64_t root_prefix_preserved_total_ = 0;

  std::shared_ptr<model::NgramCorpusRing> dual_polarity_ring_;
  std::string dp_journal_head_hash_;
  std::vector<DualPolarityAuditRecord> dp_journal_;
};

// Strict RFC 8259 duplicate JSON object-key detector (FS-0161: fail closed on duplicate keys anywhere in tree).
bool has_duplicate_json_key(std::string_view text, std::string* dup_key_out = nullptr);

// Extracts text from the latest `user` message (strictly after system/developer turns) for recall lookup.
std::string extract_latest_user_message_text(const Json& messages);

// Injects a formatted read-only [VERIFIED_LEDGER] block strictly AFTER the leading system/tools root prefix
// (into the latest `user` message, or as a trailing user message if none exists). Never mutates system/tools turns.
Json inject_recall_block_after_root_prefix(const Json& messages, const std::string& recall_block);

// JSON serializers for HTTP routes (/v1/ledger/status, /v1/ledger/query, /health, /stats).
Json verified_ledger_status_json(const ledger::VerifiedLedgerStatus& st);
Json recall_query_result_json(const ledger::RecallQueryResult& res);
Json logprob_uncertainty_1x_json(const ledger::LogprobUncertainty1x& feat);
Json miss_gate_decision_json(const ledger::MissGateDecision& dec);
Json dual_polarity_ring_stats_json(const model::DualPolarityRingStats& st);

}  // namespace ingine::serve
