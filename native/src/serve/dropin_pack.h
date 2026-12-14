// SPDX-License-Identifier: Apache-2.0
// Zero-Chrome Drop-In Repo/Pack Indexer, Portable .ong v2 Loader, Red/Yellow/Green VoI
// Ingress Gate, and 3-Speed Ladder Builder (L1 Open N-Gram Ring -> L2 Verified Ledger WAL
// -> L3 Optional PLOVL01 Overlay Hook). Pure C++20, 100% CUDA-free.
#pragma once

#include "ingine/ngram_drafter.h"
#include "ingine/verified_ledger_recall.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::serve {

using PackJson = nlohmann::ordered_json;

inline constexpr std::size_t kMaxStrictJsonDepth = 64u;

enum class VoiTier : std::uint8_t {
  Green = 0,
  Yellow = 1,
  Red = 2,
};

inline constexpr const char* to_string(VoiTier tier) noexcept {
  switch (tier) {
    case VoiTier::Green: return "green";
    case VoiTier::Yellow: return "yellow";
    case VoiTier::Red: return "red";
  }
  return "red";
}

struct VoiDecisionRecord {
  std::string path;
  VoiTier tier = VoiTier::Red;
  std::string reason;
  std::uint64_t bytes = 0;
};

struct VoiIngressStats {
  std::uint64_t green = 0;
  std::uint64_t yellow = 0;
  std::uint64_t red = 0;
  std::uint64_t total_seen = 0;
  std::uint64_t green_bytes = 0;
  std::uint64_t yellow_bytes = 0;

  // Red breakdown (hard-dropped on CPU, 0 GPU watts, never touches L1/L2/L3).
  std::uint64_t red_symlinks = 0;
  std::uint64_t red_hardlinks = 0;
  std::uint64_t red_special_files = 0;
  std::uint64_t red_traversal = 0;
  std::uint64_t red_ignored_dirs = 0;
  std::uint64_t red_binaries = 0;
  std::uint64_t red_secrets = 0;
  std::uint64_t red_quarantine_injection = 0;
  std::uint64_t red_too_large_hard_cap = 0;
  std::uint64_t red_invalid_utf8_filenames = 0;

  // Yellow breakdown (reversible Verified Ledger pointer + compact summary ONLY; 0 L1 N-gram tokens).
  std::uint64_t yellow_oversized = 0;
  std::uint64_t yellow_high_repetition = 0;
  std::uint64_t yellow_ambiguous = 0;

  // Explicit truncation telemetry (never silently drops entries past max_depth or max_files_seen).
  bool truncated_depth = false;
  std::uint64_t truncated_depth_count = 0;
  bool truncated_file_limit = false;
  std::uint64_t truncated_file_limit_count = 0;

  // Bounded audit sample of per-file decisions (capped to keep status JSON compact).
  std::vector<VoiDecisionRecord> decisions;
};

struct DropinPackOptions {
  std::size_t max_green_file_bytes = 64u * 1024u;        // > 64 KiB text -> YELLOW pointer+summary
  std::size_t max_yellow_file_bytes = 2u * 1024u * 1024u; // > 2 MiB file -> RED hard cap
  std::size_t max_green_total_bytes = 8u * 1024u * 1024u; // total L1 green text budget
  std::size_t max_ong_file_bytes = 32u * 1024u * 1024u;   // max single .ong container file size
  std::size_t max_files_seen = 4096u;
  int max_depth = 16;
  int ngram_min_n = 3;
  int ngram_max_n = 5;
  std::size_t ngram_max_entries = 262144u;
  double min_unique_line_ratio = 0.25;
  double min_unique_trigram_ratio = 0.15;
  std::size_t max_green_line_len = 4096u;
  std::size_t max_decision_audit_rows = 128u;
  std::string default_namespace = "default";
  // Optional explicit allowlist of canonical root directories for HTTP POST /v1/pack path loads.
  std::vector<std::filesystem::path> allowed_roots;
  // When true (HTTP POST /v1/pack), refuses system/virtual roots (/etc, /proc, /sys, /dev, ...)
  // and enforces allowed_roots if non-empty.
  bool enforce_safe_http_roots = false;
};

// Compiled eternal negative tombstone derived from an ONG2 portable pack ban entry.
struct PackBanEntry {
  std::string ban_id;
  std::string reason;
  std::vector<std::int32_t> suffix_tokens;
  std::int32_t ban_token = -1;
};

// Prepared off-lock artifact ready for atomic swap into ChatServer under policy_mu_.
struct PreparedDropinPack {
  std::string source_type;  // "directory" | "ong_file" | "inline_ong"
  std::string source_path;
  std::string pack_id;
  std::string pack_sha256;
  std::string raw_ong_file_sha256;
  std::string tokenizer_sha256;

  std::uint64_t indexed_files = 0;    // GREEN + YELLOW files represented in the ladder
  std::uint64_t indexed_bytes = 0;    // GREEN bytes directly indexed into L1+L2
  std::uint64_t indexed_snippets = 0; // GREEN snippets pushed to L1 ring
  double index_elapsed_ms = 0.0;

  VoiIngressStats voi{};

  // L1: ~100ns Open N-Gram Token Corpus Ring (built strictly from GREEN snippets, separated by -1).
  std::shared_ptr<const model::NgramCorpusRing> l1_ring;
  std::uint64_t l1_tokens = 0;
  std::uint64_t l1_entries = 0;
  double l1_probe_lookup_ns = 0.0;
  bool l1_probe_hit = false;
  std::vector<PackBanEntry> ong2_bans;

  // L2: Verified Ledger canonical entries & JSON snapshot (GREEN extracted facts + YELLOW reversible pointers
  //     + verified read-only SQLite WAL records if present).
  std::vector<ledger::VerifiedLedgerEntry> l2_entries;
  std::string l2_snapshot_json;
  bool l2_has_entries = false;
  bool l2_sqlite_wal_loaded = false;
  std::uint64_t l2_quarantined_entries = 0;

  // L3: Optional PLOVL01 overlay payload (binary PLOVL01\0 or JSON edits).
  bool l3_present = false;
  bool l3_is_binary = false;
  std::string l3_json;
  std::vector<std::uint8_t> l3_binary;
};

struct PackRuntimeStatus {
  bool loaded = false;
  std::uint64_t generation = 0;
  std::string source_type = "none";
  std::string source_path;
  std::string pack_id;
  std::string pack_sha256;
  std::string raw_ong_file_sha256;
  bool fs0075_enforced = true;

  std::uint64_t indexed_files = 0;
  std::uint64_t indexed_bytes = 0;
  std::uint64_t indexed_snippets = 0;
  double index_elapsed_ms = 0.0;
  VoiIngressStats voi{};

  // L1 telemetry
  bool l1_active = false;
  std::uint64_t l1_tokens = 0;
  std::uint64_t l1_entries = 0;
  std::uint64_t l1_tombstones_installed = 0;
  int l1_min_n = 3;
  int l1_max_n = 5;
  std::string l1_tokenizer_sha256;
  double l1_probe_lookup_ns = 0.0;
  bool l1_probe_hit = false;

  // L2 telemetry
  bool l2_active = false;
  bool l2_owned_by_pack = false;
  std::uint64_t l2_entries = 0;
  std::uint64_t l2_var_entries = 0;
  std::uint64_t l2_fact_prose_entries = 0;
  std::uint64_t l2_ngram_aliases = 0;
  std::uint64_t l2_quarantined = 0;
  bool l2_sqlite_wal_loaded = false;
  bool l2_chain_verified = false;
  std::string l2_ledger_sha256;
  std::string l2_journal_head_hash;

  // L3 telemetry
  std::string l3_status = "not_present";  // "not_present" | "active" | "unsupported_backend_skipped"
  bool l3_active = false;
  bool l3_owned_by_pack = false;
  bool l3_supported_by_backend = false;
  std::uint64_t l3_entry_count = 0;
  std::uint64_t l3_overlay_bytes = 0;
};

// Truncates UTF-8 text to at most max_bytes without ever splitting a multibyte UTF-8 codepoint.
std::string utf8_safe_prefix(std::string_view sv, std::size_t max_bytes);

// Iterative O(n), O(1)-stack pre-parse guard rejecting UTF-8 BOM and JSON nesting depth > max_depth.
// Must run before any recursive nlohmann::json parse or dump.
void validate_json_depth_iterative(std::string_view json_text, std::size_t max_depth = kMaxStrictJsonDepth);

// Rejects any JSON with UTF-8 BOM, nesting depth > kMaxStrictJsonDepth, duplicate keys at any depth,
// or non-finite numbers (FS-0161). Throws std::invalid_argument on failure.
void validate_strict_json_no_duplicates(std::string_view json_text);

// Global HTTP JSON parser choke point: enforces iterative O(n) pre-parse depth<=max_depth,
// rejects UTF-8 BOM / duplicate keys (optional) / JSON exceptions (incl. 1e400 out_of_range) /
// non-finite floats, and throws std::invalid_argument (never nlohmann::json::exception or SIGSEGV).
nlohmann::json parse_strict_http_json(std::string_view json_text, std::size_t max_depth = kMaxStrictJsonDepth,
                                      bool reject_duplicate_keys = false);

// Escapes any invalid UTF-8 bytes or ASCII control bytes into \xNN so JSON serialization never throws type_error.316.
std::string escape_non_utf8_ascii(std::string_view raw);

// Returns true if raw path is empty, contains NUL bytes, or contains a '..' traversal component.
bool has_path_traversal(std::string_view raw_path) noexcept;

// Returns true if a snippet label is empty, contains NUL/'..', or is an absolute path (/etc/shadow, C:\...).
bool has_unsafe_relative_label(std::string_view label) noexcept;

// Returns true if canonical path is a sensitive system/virtual root (/, /etc, /proc, /sys, /dev, /boot, /root, ...).
bool is_forbidden_http_pack_root(std::string_view canonical_path) noexcept;

// Checks secret filename / content heuristics, prompt-injection ingress guard, and UTF-8 validity.
bool is_secret_filename(std::string_view relpath) noexcept;
bool contains_secret_content(std::string_view text);
bool contains_pack_prompt_injection(std::string_view text);
bool is_valid_utf8_text(std::string_view bytes) noexcept;

// Serializes a verified ledger entry list into a canonical hash-chained JSON snapshot string.
std::string build_verified_ledger_snapshot_json(const std::vector<ledger::VerifiedLedgerEntry>& entries,
                                                const std::string& default_ns, const std::string& seed_sha256);

// Builds a prepared drop-in pack off-lock from a local directory or portable .ong file.
// Strictly enforces FS-0075 (descriptor-anchored openat/fstatat/O_NOFOLLOW + S_ISREG + st_nlink == 1)
// and the Red/Yellow/Green VoI ingress gate. Throws std::invalid_argument on invalid/hostile root paths.
PreparedDropinPack prepare_dropin_pack_from_path(const std::filesystem::path& path,
                                                 const text::Tokenizer& tokenizer,
                                                 const DropinPackOptions& options = {});

// Builds a prepared drop-in pack off-lock from an inline open-ngram-pack-v2 JSON object string.
PreparedDropinPack prepare_dropin_pack_from_inline_json(std::string_view json_text,
                                                        const text::Tokenizer& tokenizer,
                                                        const DropinPackOptions& options = {});

// Serializes PackRuntimeStatus to JSON for GET/POST/DELETE /v1/pack, /health, and /stats.
PackJson pack_runtime_status_json(const PackRuntimeStatus& st);

}  // namespace ingine::serve
