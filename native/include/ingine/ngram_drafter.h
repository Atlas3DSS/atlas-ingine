// Pure C++20 model-agnostic lossless O(1) suffix-match n-gram speculative drafter and verifier.
// Zero CUDA/HIP/POSIX dependencies: portable across CUDA, ROCm/HIP, Vulkan, Metal, CPU, and MSVC.
//
// Works on ANY generative model without native Engram/PLE weights (Qwen3.8, Qwen4Exp, GLM-5,
// Inkling-2-Mini, DeepSeekV4, Portable):
//   1. Zero-throwaway bypass on miss: when no trailing suffix n-gram matches, propose() returns 0
//      and the caller executes standard 1-token decode with zero wasted forward passes.
//   2. Lossless verification: greedy checks exact argmax equality (bit-identical to plain decode);
//      sampled verification uses exact rejection sampling for degenerate point-mass draft q(d)=1
//      (accept with prob p(d), else resample from p conditioned on v != d -> exact 0-KL target law).
//   3. Auto-mode EWMA accept-rate cooloff: in Policy::Auto, pauses drafting for `cooloff_steps`
//      when rolling acceptance rate drops below breakeven (respecting S_27 conservation of
//      verification work), while Policy::ForceOn overrides unconditionally and Policy::ForceOff
//      guarantees 0-ULP bit-exact bypass.
#pragma once

#include "ingine/logprobs.h"
#include "ingine/token_masker.h"
#include "ingine/ngram_self_healing.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ingine::model {

inline constexpr int kNgramDraftMaxN = 8;
inline constexpr int kNgramDraftMaxGamma = 8;
inline constexpr std::size_t kDualPolarityMaxBansPerLookup = 16;
inline constexpr std::size_t kDualPolarityMaxTableSlots = 1u << 20;

// Tri-state policy shared across CLI (--ngram-draft), per-request JSON, and HTTP headers.
enum class NgramDraftPolicy : std::uint8_t {
  ForceOff = 0,  // Unconditional 0-ULP bit-exact bypass
  Auto = 1,      // Engages on suffix hit; pauses via EWMA cooloff / concurrency cutoff below breakeven
  ForceOn = 2,   // Human override: always drafts on suffix hit (bypasses EWMA cooloff & concurrency cap)
};

inline const char* to_string(NgramDraftPolicy policy) noexcept {
  switch (policy) {
    case NgramDraftPolicy::Auto: return "auto";
    case NgramDraftPolicy::ForceOn: return "on";
    default: return "off";
  }
}

inline NgramDraftPolicy parse_ngram_draft_policy(std::string_view s) {
  std::string lower;
  lower.reserve(s.size());
  for (char c : s) {
    lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
  }
  if (lower == "off" || lower == "force_off" || lower == "false" || lower == "0") return NgramDraftPolicy::ForceOff;
  if (lower == "auto") return NgramDraftPolicy::Auto;
  if (lower == "on" || lower == "force_on" || lower == "true" || lower == "1") return NgramDraftPolicy::ForceOn;
  throw std::invalid_argument("invalid ngram_draft policy '" + std::string(s) +
                              "' (expected 'auto', 'on'/'force_on', or 'off'/'force_off')");
}

struct NgramDraftConfig {
  NgramDraftPolicy policy = NgramDraftPolicy::ForceOff;
  int min_n = 3;
  int max_n = 5;
  int gamma = 4;               // max draft tokens proposed per hit (1..kNgramDraftMaxGamma)
  int max_concurrency = 4;     // in Auto mode, bypass when live concurrency > max_concurrency (0 = no cap)
  float ewma_alpha = 0.25f;       // EWMA smoothing factor for per-round acceptance ratio
  float min_accept_rate = 0.25f;  // Auto-mode breakeven floor; below this triggers cooloff
  int min_ewma_rounds = 3;        // minimum verify rounds before Auto cooloff can trigger
  int cooloff_steps = 48;         // decode steps to skip drafting during Auto cooloff before re-probing
  std::size_t table_slots = 65536;  // power-of-two slots per n-gram length level
  // ONG-4 hardware-aware verify-cost auto-cooloff parameters (engaged when timed observations are provided)
  bool enable_hardware_cost_guard = true;
  float cost_guard_min_net_gain = 0.02f;
  float cost_guard_cusum_threshold = 0.35f;
  float cost_guard_max_overhead_budget = 0.003f;
  int cost_guard_min_cooloff_steps = 32;
  int cost_guard_max_cooloff_steps = 4096;

  [[nodiscard]] bool enabled() const noexcept { return policy != NgramDraftPolicy::ForceOff; }

  void validate() const {
    if (min_n < 1 || min_n > kNgramDraftMaxN) {
      throw std::invalid_argument("ngram_draft min_n must be in [1, " + std::to_string(kNgramDraftMaxN) + "]");
    }
    if (max_n < min_n || max_n > kNgramDraftMaxN) {
      throw std::invalid_argument("ngram_draft max_n must be in [min_n, " + std::to_string(kNgramDraftMaxN) + "]");
    }
    if (gamma < 1 || gamma > kNgramDraftMaxGamma) {
      throw std::invalid_argument("ngram_draft gamma must be in [1, " + std::to_string(kNgramDraftMaxGamma) + "]");
    }
    if (max_concurrency < 0) {
      throw std::invalid_argument("ngram_draft max_concurrency must be >= 0");
    }
    if (!std::isfinite(ewma_alpha) || ewma_alpha <= 0.0f || ewma_alpha > 1.0f) {
      throw std::invalid_argument("ngram_draft ewma_alpha must be in (0, 1]");
    }
    if (!std::isfinite(min_accept_rate) || min_accept_rate < 0.0f || min_accept_rate > 1.0f) {
      throw std::invalid_argument("ngram_draft min_accept_rate must be in [0, 1]");
    }
    if (min_ewma_rounds < 1) {
      throw std::invalid_argument("ngram_draft min_ewma_rounds must be >= 1");
    }
    if (cooloff_steps < 1) {
      throw std::invalid_argument("ngram_draft cooloff_steps must be >= 1");
    }
    if (table_slots < 64 || (table_slots & (table_slots - 1u)) != 0u) {
      throw std::invalid_argument("ngram_draft table_slots must be a power of two >= 64");
    }
    if (!std::isfinite(cost_guard_min_net_gain) || cost_guard_min_net_gain < 0.0f ||
        cost_guard_min_net_gain >= 0.95f) {
      throw std::invalid_argument("ngram_draft cost_guard_min_net_gain must be finite in [0, 0.95)");
    }
    if (!std::isfinite(cost_guard_cusum_threshold) || cost_guard_cusum_threshold <= 0.0f) {
      throw std::invalid_argument("ngram_draft cost_guard_cusum_threshold must be finite and > 0");
    }
    if (!std::isfinite(cost_guard_max_overhead_budget) || cost_guard_max_overhead_budget <= 0.0f ||
        cost_guard_max_overhead_budget > 0.25f) {
      throw std::invalid_argument("ngram_draft cost_guard_max_overhead_budget must be finite in (0, 0.25]");
    }
    if (cost_guard_min_cooloff_steps < 1 || cost_guard_max_cooloff_steps < cost_guard_min_cooloff_steps) {
      throw std::invalid_argument("ngram_draft cost_guard cooloff bounds invalid");
    }
  }
};

struct NgramDraftTelemetry {
  std::uint64_t queries = 0;
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t proposed_tokens = 0;
  std::uint64_t verify_rounds = 0;
  std::uint64_t accepted_tokens = 0;
  std::uint64_t auto_cooloff_steps = 0;
  std::uint64_t auto_cooloff_triggers = 0;
  std::uint64_t concurrency_bypass_steps = 0;
  std::uint64_t cost_guard_cooloff_triggers = 0;
  std::uint64_t cost_guard_muted_steps = 0;
  std::uint64_t cost_guard_probe_recoveries = 0;
  std::uint64_t governed_ring_hits = 0;
  float accept_rate_ewma = 1.0f;
  double ewma_verify_to_1tok_ratio = 1.0;
  double voi_net_us = 0.0;
  ingine::ngram::VoiState voi_state = ingine::ngram::VoiState::ProbeYellow;
  bool in_cooloff = false;
  std::uint64_t dual_polarity_lookups = 0;
  std::uint64_t positive_corpus_hits = 0;
  std::uint64_t tombstone_hits = 0;
  std::uint64_t tombstone_tokens_masked = 0;
  std::uint64_t positive_drafts_suppressed_by_tombstone = 0;
  std::uint64_t single_pass_verify_steps_saved = 0;
};

enum class DualPolarityKind : std::uint8_t {
  None = 0,
  Positive = 1,
  Negative = 2,
  Both = 3,
};

inline const char* to_string(DualPolarityKind k) noexcept {
  switch (k) {
    case DualPolarityKind::Positive: return "positive";
    case DualPolarityKind::Negative: return "negative";
    case DualPolarityKind::Both: return "both";
    default: return "none";
  }
}

struct DualPolarityScopeState {
  std::string scope_id;
  std::uint64_t cas_epoch = 0;
  std::uint64_t state_hash = 0;
  std::string state_id;
  std::uint64_t scope_generation = 0;
  std::uint64_t retries_preserved_tombstones = 0;
};

struct DualPolarityLookupResult {
  DualPolarityKind polarity = DualPolarityKind::None;
  int positive_count = 0;
  std::array<std::int32_t, kNgramDraftMaxGamma> positive_drafts{};
  int positive_matched_n = 0;
  int banned_count = 0;
  std::array<std::int32_t, kDualPolarityMaxBansPerLookup> banned_tokens{};
  int tombstone_matched_n = 0;
  bool positive_suppressed_by_tombstone = false;
  bool tokenizer_mismatch = false;

  [[nodiscard]] bool is_banned(std::int32_t tok) const noexcept {
    if (tok < 0) return false;
    for (int i = 0; i < banned_count; ++i) {
      if (banned_tokens[static_cast<std::size_t>(i)] == tok) return true;
    }
    return false;
  }
};

struct DualPolarityRingStats {
  std::string tokenizer_sha256;
  int min_n = 3;
  int max_n = 5;
  std::size_t positive_tokens = 0;
  std::size_t positive_spans_added = 0;
  std::size_t active_scoped_tombstones = 0;
  std::size_t active_eternal_tombstones = 0;
  std::size_t total_tombstones_inserted = 0;
  std::uint64_t lookups_total = 0;
  std::uint64_t positive_hits_total = 0;
  std::uint64_t tombstone_hits_total = 0;
  std::uint64_t positive_suppressed_total = 0;
  std::uint64_t retries_attempted_total = 0;
  std::uint64_t retries_preserving_tombstones_total = 0;
  std::uint64_t scope_resets_total = 0;
  std::uint64_t cas_rewinds_rejected_total = 0;
  std::uint64_t cas_conflicts_rejected_total = 0;
  std::uint64_t sentinel_rejections_total = 0;
  std::uint64_t prefix_cache_invalidations = 0;
};

namespace detail {

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27u)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31u);
}

inline std::uint64_t hash_ngram_slice(const std::int32_t* ptr, int n) noexcept {
  std::uint64_t h = splitmix64(static_cast<std::uint64_t>(n) * 0x517cc1b727220a95ULL);
  for (int i = 0; i < n; ++i) {
    h = splitmix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(ptr[i])));
  }
  return h == 0ULL ? 1ULL : h;  // 0 reserved for empty slot
}

struct TombstoneNode {
  std::uint64_t state_hash = 0;       // non-zero for state-scoped; 0 when eternal == true
  std::uint64_t suffix_hash = 0;      // non-zero suffix_hash of the n-gram
  std::array<std::int32_t, kNgramDraftMaxN> suffix_tokens{};
  int suffix_len = 0;
  std::int32_t ban_token = -1;        // strictly >= 0
  std::uint64_t cas_epoch = 0;        // MVM_04 monotone epoch
  std::uint64_t scope_generation = 0; // active generation for state_hash (incremented ONLY on explicit scope-reset)
  bool eternal = false;               // MVM_04 eternal tombstone: survives explicit scope-reset
  std::uint32_t next_in_slot = 0;     // 1-based index of next tombstone in same suffix slot (0 = end)
  std::string state_id;
  std::string reason;
};

struct NgramSlot {
  std::uint64_t hash = 0;
  std::uint32_t last_end = 0;  // 1-based end index into positive token buffer (0 = no positive span)
  std::uint32_t prev_end = 0;  // 1-based second-most-recent positive end index for exact same n-gram
  std::uint32_t neg_head = 0;  // 1-based head index into TombstoneNode pool (0 = no negative tombstones)
};

struct DualPolaritySlotHit {
  std::size_t pos_end = ~std::size_t(0);
  std::uint32_t neg_head = 0;
};

class NgramLevelTable {
 public:
  static constexpr std::size_t kMaxProbe = 16;

  void init(int n, std::size_t slots) {
    n_ = n;
    mask_ = slots - 1u;
    slots_.assign(slots, NgramSlot{});
    tombstones_.clear();
  }

  void clear() noexcept {
    std::fill(slots_.begin(), slots_.end(), NgramSlot{});
    tombstones_.clear();
  }

  void insert(const std::vector<std::int32_t>& buf, std::size_t end_pos) noexcept {
    if (n_ <= 0 || end_pos + 1u < static_cast<std::size_t>(n_) || slots_.empty()) return;
    const std::size_t start = end_pos + 1u - static_cast<std::size_t>(n_);
    const std::int32_t* key = buf.data() + start;
    const std::uint64_t h = hash_ngram_slice(key, n_);
    const std::uint32_t encoded = static_cast<std::uint32_t>(end_pos + 1u);

    std::size_t idx = static_cast<std::size_t>(h) & mask_;
    std::size_t evict_idx = idx;
    bool has_evictable = false;
    std::uint32_t oldest = std::numeric_limits<std::uint32_t>::max();

    for (std::size_t p = 0; p < kMaxProbe; ++p) {
      NgramSlot& s = slots_[idx];
      if (s.hash == 0ULL) {
        s.hash = h;
        s.last_end = encoded;
        s.prev_end = 0u;
        s.neg_head = 0u;
        return;
      }
      if (s.hash == h && slot_matches_key(buf, s, key)) {
        if (s.last_end != encoded) {
          s.prev_end = s.last_end;
          s.last_end = encoded;
        }
        return;
      }
      // Monotone MVM_04 safety: positive inserts MUST NEVER evict a slot holding negative tombstones.
      if (s.neg_head == 0u && s.last_end < oldest) {
        oldest = s.last_end;
        evict_idx = idx;
        has_evictable = true;
      }
      idx = (idx + 1u) & mask_;
    }

    if (!has_evictable) return;
    // Bounded O(1) eviction of the oldest positive-only slot in the probe window.
    NgramSlot& victim = slots_[evict_idx];
    victim.hash = h;
    victim.last_end = encoded;
    victim.prev_end = 0u;
  }

  // Monotone O(1) amortized tombstone insert into the SAME unified suffix slot table.
  // Never evicts or silently drops a tombstone; rehashes if probe window saturates, or throws fail-loud at cap.
  // Returns true if a new tombstone entry was added, false if an equivalent active tombstone already existed.
  bool insert_tombstone(const std::vector<std::int32_t>& buf, TombstoneNode node) {
    if (n_ <= 0 || node.suffix_len != n_ || node.ban_token < 0 || slots_.empty()) {
      throw std::invalid_argument("NgramLevelTable::insert_tombstone: invalid suffix length or negative ban_token");
    }
    const std::uint64_t h = hash_ngram_slice(node.suffix_tokens.data(), n_);
    node.suffix_hash = h;

    for (int attempt = 0; attempt < 8; ++attempt) {
      std::size_t idx = static_cast<std::size_t>(h) & mask_;
      for (std::size_t p = 0; p < kMaxProbe; ++p) {
        NgramSlot& s = slots_[idx];
        if (s.hash == 0ULL) {
          node.next_in_slot = 0u;
          tombstones_.push_back(std::move(node));
          s.hash = h;
          s.last_end = 0u;
          s.prev_end = 0u;
          s.neg_head = static_cast<std::uint32_t>(tombstones_.size());
          return true;
        }
        if (s.hash == h && slot_matches_key(buf, s, node.suffix_tokens.data())) {
          std::uint32_t cur = s.neg_head;
          while (cur > 0u) {
            TombstoneNode& existing = tombstones_[static_cast<std::size_t>(cur - 1u)];
            if (existing.eternal == node.eternal && existing.state_hash == node.state_hash &&
                existing.scope_generation == node.scope_generation && existing.ban_token == node.ban_token) {
              if (node.cas_epoch > existing.cas_epoch) existing.cas_epoch = node.cas_epoch;
              return false;  // Idempotent monotone set union
            }
            cur = existing.next_in_slot;
          }
          node.next_in_slot = s.neg_head;
          tombstones_.push_back(std::move(node));
          s.neg_head = static_cast<std::uint32_t>(tombstones_.size());
          return true;
        }
        idx = (idx + 1u) & mask_;
      }
      rehash_grow(buf);
    }
    throw std::runtime_error("NgramLevelTable::insert_tombstone: tombstone table saturated (fail-loud)");
  }

  // Returns a strictly-earlier 0-based `end_pos < cur_end` whose trailing n tokens match `query`,
  // or `kNoMatch` if no verified match exists.
  [[nodiscard]] std::size_t find_earlier(const std::vector<std::int32_t>& buf, const std::int32_t* query,
                                         std::size_t cur_end) const noexcept {
    if (n_ <= 0 || slots_.empty()) return kNoMatch;
    const std::uint64_t h = hash_ngram_slice(query, n_);
    std::size_t idx = static_cast<std::size_t>(h) & mask_;
    for (std::size_t p = 0; p < kMaxProbe; ++p) {
      const NgramSlot& s = slots_[idx];
      if (s.hash == 0ULL) return kNoMatch;
      if (s.hash == h) {
        if (s.last_end > 0u) {
          const std::size_t pos = static_cast<std::size_t>(s.last_end - 1u);
          if (pos < cur_end && exact_match(buf, pos, query)) return pos;
        }
        if (s.prev_end > 0u) {
          const std::size_t pos = static_cast<std::size_t>(s.prev_end - 1u);
          if (pos < cur_end && exact_match(buf, pos, query)) return pos;
        }
      }
      idx = (idx + 1u) & mask_;
    }
    return kNoMatch;
  }

  // ONE O(1) CPU lookup returning BOTH positive continuation end index and negative tombstone chain head.
  [[nodiscard]] DualPolaritySlotHit find_dual_polarity(const std::vector<std::int32_t>& corpus_buf,
                                                       const std::int32_t* query) const noexcept {
    DualPolaritySlotHit out;
    if (n_ <= 0 || slots_.empty()) return out;
    const std::uint64_t h = hash_ngram_slice(query, n_);
    std::size_t idx = static_cast<std::size_t>(h) & mask_;
    const bool can_pos = corpus_buf.size() > static_cast<std::size_t>(n_);
    const std::size_t max_valid_end = can_pos ? (corpus_buf.size() - 2u) : 0u;
    for (std::size_t p = 0; p < kMaxProbe; ++p) {
      const NgramSlot& s = slots_[idx];
      if (s.hash == 0ULL) return out;
      if (s.hash == h && slot_matches_key(corpus_buf, s, query)) {
        out.neg_head = s.neg_head;
        if (can_pos) {
          if (s.last_end > 0u) {
            const std::size_t pos = static_cast<std::size_t>(s.last_end - 1u);
            if (pos <= max_valid_end && exact_match(corpus_buf, pos, query)) {
              out.pos_end = pos;
              return out;
            }
          }
          if (s.prev_end > 0u) {
            const std::size_t pos = static_cast<std::size_t>(s.prev_end - 1u);
            if (pos <= max_valid_end && exact_match(corpus_buf, pos, query)) {
              out.pos_end = pos;
              return out;
            }
          }
        }
        return out;
      }
      idx = (idx + 1u) & mask_;
    }
    return out;
  }

  // Finds most recent match inside a separate read-only corpus buffer that has at least 1 following token.
  [[nodiscard]] std::size_t find_corpus(const std::vector<std::int32_t>& corpus_buf,
                                        const std::int32_t* query) const noexcept {
    return find_dual_polarity(corpus_buf, query).pos_end;
  }

  [[nodiscard]] const std::vector<TombstoneNode>& tombstones() const noexcept { return tombstones_; }
  [[nodiscard]] std::vector<TombstoneNode>& tombstones_mut() noexcept { return tombstones_; }

  static constexpr std::size_t kNoMatch = ~std::size_t(0);

 private:
  [[nodiscard]] bool exact_match(const std::vector<std::int32_t>& buf, std::size_t end_pos,
                                 const std::int32_t* query) const noexcept {
    if (end_pos >= buf.size() || end_pos + 1u < static_cast<std::size_t>(n_)) return false;
    const std::int32_t* base = buf.data() + (end_pos + 1u - static_cast<std::size_t>(n_));
    for (int i = 0; i < n_; ++i) {
      if (base[i] != query[i]) return false;
    }
    return true;
  }

  [[nodiscard]] bool exact_match_tombstone(std::size_t node_idx, const std::int32_t* query) const noexcept {
    if (node_idx >= tombstones_.size()) return false;
    const TombstoneNode& tb = tombstones_[node_idx];
    if (tb.suffix_len != n_) return false;
    for (int i = 0; i < n_; ++i) {
      if (tb.suffix_tokens[static_cast<std::size_t>(i)] != query[i]) return false;
    }
    return true;
  }

  [[nodiscard]] bool slot_matches_key(const std::vector<std::int32_t>& buf, const NgramSlot& s,
                                      const std::int32_t* query) const noexcept {
    if (s.last_end > 0u) return exact_match(buf, static_cast<std::size_t>(s.last_end - 1u), query);
    if (s.neg_head > 0u) return exact_match_tombstone(static_cast<std::size_t>(s.neg_head - 1u), query);
    return false;
  }

  void rehash_grow(const std::vector<std::int32_t>& buf) {
    const std::size_t new_cap = slots_.size() * 2u;
    if (new_cap > kDualPolarityMaxTableSlots || new_cap <= slots_.size()) {
      throw std::runtime_error("NgramLevelTable: maximum dual-polarity table capacity reached");
    }
    const std::size_t new_mask = new_cap - 1u;
    std::vector<NgramSlot> next(new_cap, NgramSlot{});
    for (const NgramSlot& s : slots_) {
      if (s.hash == 0ULL) continue;
      std::size_t idx = static_cast<std::size_t>(s.hash) & new_mask;
      bool placed = false;
      for (std::size_t p = 0; p < new_cap; ++p) {
        if (next[idx].hash == 0ULL) {
          next[idx] = s;
          placed = true;
          break;
        }
        idx = (idx + 1u) & new_mask;
      }
      if (!placed) throw std::runtime_error("NgramLevelTable: rehash placement failed");
    }
    (void)buf;
    slots_.swap(next);
    mask_ = new_mask;
  }

  int n_ = 0;
  std::size_t mask_ = 0;
  std::vector<NgramSlot> slots_;
  std::vector<TombstoneNode> tombstones_;
};

}  // namespace detail

// Deterministic non-zero 64-bit state hash for state-scoped negative tombstones (0 reserved for unscoped).
inline std::uint64_t hash_state_key(std::string_view state_id) noexcept {
  if (state_id.empty()) return 0ULL;
  std::uint64_t h = detail::splitmix64(static_cast<std::uint64_t>(state_id.size()) ^ 0x243f6a8885a308d3ULL);
  for (unsigned char c : state_id) {
    h = detail::splitmix64(h ^ static_cast<std::uint64_t>(c));
  }
  return h == 0ULL ? 1ULL : h;
}

// Thread-safe Dual-Polarity O(1) CPU N-gram Corpus Ring keyed strictly by tokenizer_sha256 (fail-closed on mismatch).
// Supports BOTH:
//   - Positive verified draft spans (lossless speculative continuation proposals), AND
//   - State-scoped negative tombstones ((state_hash, suffix_hash) -> ban_token, monotone MVM_04 CAS semantics)
// in ONE O(1) suffix lookup per order level without ever invalidating the KV prefix cache.
class NgramCorpusRing {
 public:
  NgramCorpusRing(std::string tokenizer_sha256, std::span<const std::int32_t> tokens = {}, int min_n = 3, int max_n = 5,
                  std::size_t table_slots = 65536)
      : tokenizer_sha256_(std::move(tokenizer_sha256)), min_n_(min_n), max_n_(max_n) {
    if (tokenizer_sha256_.empty()) {
      throw std::invalid_argument("NgramCorpusRing requires non-empty tokenizer_sha256 pin");
    }
    if (min_n < 1 || max_n < min_n || max_n > kNgramDraftMaxN) {
      throw std::invalid_argument("NgramCorpusRing invalid n-gram bounds");
    }
    if (table_slots < 64 || (table_slots & (table_slots - 1u)) != 0u) {
      throw std::invalid_argument("NgramCorpusRing table_slots must be power of two >= 64");
    }
    tokens_.assign(tokens.begin(), tokens.end());
    levels_.resize(static_cast<std::size_t>(max_n_ - min_n_ + 1));
    for (int n = min_n_; n <= max_n_; ++n) {
      auto& tbl = levels_[static_cast<std::size_t>(n - min_n_)];
      tbl.init(n, table_slots);
      for (std::size_t pos = static_cast<std::size_t>(n - 1); pos + 1u < tokens_.size(); ++pos) {
        // Never index n-gram keys or continuations spanning negative sentinel token IDs (< 0).
        bool has_sentinel = (tokens_[pos + 1u] < 0);
        for (int j = 0; !has_sentinel && j < n; ++j) {
          if (tokens_[pos - static_cast<std::size_t>(j)] < 0) has_sentinel = true;
        }
        if (has_sentinel) continue;
        tbl.insert(tokens_, pos);
      }
    }
    if (!tokens_.empty()) positive_spans_added_ = 1;
  }

  [[nodiscard]] const std::string& tokenizer_sha256() const noexcept { return tokenizer_sha256_; }
  [[nodiscard]] int min_n() const noexcept { return min_n_; }
  [[nodiscard]] int max_n() const noexcept { return max_n_; }
  [[nodiscard]] bool matches_tokenizer(std::string_view expected_sha256) const noexcept {
    return !expected_sha256.empty() && tokenizer_sha256_ == expected_sha256;
  }

  // Appends a verified positive draft span into the shared ring (separating spans with a <0 boundary sentinel so
  // n-grams never cross unrelated spans). Rejects negative sentinel tokens fail-closed; never evicts tombstones.
  std::size_t add_positive_span(std::span<const std::int32_t> span_tokens) {
    if (span_tokens.size() < static_cast<std::size_t>(min_n_ + 1)) {
      throw std::invalid_argument("NgramCorpusRing::add_positive_span requires at least min_n + 1 tokens");
    }
    for (std::int32_t tok : span_tokens) {
      if (tok < 0) {
        sentinel_rejections_total_.fetch_add(1, std::memory_order_relaxed);
        throw std::invalid_argument("NgramCorpusRing::add_positive_span: negative sentinel token ID rejected");
      }
    }
    std::unique_lock lock(mu_);
    if (!tokens_.empty() && tokens_.back() >= 0) {
      tokens_.push_back(-1);  // Hard span boundary sentinel preventing cross-span n-gram bleed
    }
    const std::size_t start_idx = tokens_.size();
    tokens_.insert(tokens_.end(), span_tokens.begin(), span_tokens.end());
    std::size_t indexed = 0;
    for (int n = min_n_; n <= max_n_; ++n) {
      if (span_tokens.size() < static_cast<std::size_t>(n + 1)) continue;
      auto& tbl = levels_[static_cast<std::size_t>(n - min_n_)];
      for (std::size_t off = static_cast<std::size_t>(n - 1); off + 1u < span_tokens.size(); ++off) {
        tbl.insert(tokens_, start_idx + off);
        ++indexed;
      }
    }
    ++positive_spans_added_;
    return indexed;
  }

  // Inserts a negative tombstone ((state_hash, suffix_hash) -> ban_token) under monotone MVM_04 CAS semantics.
  // Rejects <0 sentinel token IDs, CAS_REWIND (cas_epoch < scope.cas_epoch), and CAS_STATE_CONFLICT fail-closed.
  // Retrying the same state at a higher cas_epoch preserves all existing tombstones monotonically.
  bool add_tombstone(std::string_view state_id, std::span<const std::int32_t> suffix, std::int32_t ban_token,
                     std::uint64_t cas_epoch = 0, bool eternal = false, std::string_view reason = {},
                     std::string_view scope_id = "default") {
    if (ban_token < 0) {
      sentinel_rejections_total_.fetch_add(1, std::memory_order_relaxed);
      throw std::invalid_argument("NgramCorpusRing::add_tombstone: negative sentinel ban_token rejected");
    }
    const int slen = static_cast<int>(suffix.size());
    if (slen < min_n_ || slen > max_n_) {
      throw std::invalid_argument("NgramCorpusRing::add_tombstone: suffix length must be in [min_n, max_n]");
    }
    for (std::int32_t tok : suffix) {
      if (tok < 0) {
        sentinel_rejections_total_.fetch_add(1, std::memory_order_relaxed);
        throw std::invalid_argument("NgramCorpusRing::add_tombstone: negative sentinel token ID in suffix rejected");
      }
    }
    if (!eternal && state_id.empty()) {
      throw std::invalid_argument("NgramCorpusRing::add_tombstone: state-scoped tombstone requires non-empty state_id");
    }
    const std::uint64_t sh = eternal ? 0ULL : hash_state_key(state_id);
    const std::string skey = scope_id.empty() ? std::string("default") : std::string(scope_id);

    std::unique_lock lock(mu_);
    if (!eternal) {
      auto sit = scopes_.find(skey);
      if (sit != scopes_.end()) {
        DualPolarityScopeState& st = sit->second;
        if (cas_epoch < st.cas_epoch) {
          cas_rewinds_rejected_total_.fetch_add(1, std::memory_order_relaxed);
          throw std::invalid_argument("MVM_04 CAS_REWIND: cas_epoch cannot decrease");
        }
        if (cas_epoch == st.cas_epoch && st.state_hash != 0ULL && st.state_hash != sh) {
          cas_conflicts_rejected_total_.fetch_add(1, std::memory_order_relaxed);
          throw std::invalid_argument("MVM_04 CAS_STATE_CONFLICT: state_hash mismatch at same cas_epoch");
        }
        if (cas_epoch > st.cas_epoch && st.state_hash == sh) {
          st.cas_epoch = cas_epoch;
          ++st.retries_preserved_tombstones;
          retries_preserving_tombstones_total_.fetch_add(1, std::memory_order_relaxed);
        } else if (cas_epoch > st.cas_epoch) {
          st.cas_epoch = cas_epoch;
          st.state_hash = sh;
          st.state_id = std::string(state_id);
          st.scope_generation = state_generations_[sh];
        }
      } else {
        DualPolarityScopeState st;
        st.scope_id = skey;
        st.cas_epoch = cas_epoch;
        st.state_hash = sh;
        st.state_id = std::string(state_id);
        st.scope_generation = state_generations_[sh];
        scopes_.emplace(skey, std::move(st));
      }
    }

    detail::TombstoneNode node;
    node.state_hash = sh;
    node.suffix_len = slen;
    for (int i = 0; i < slen; ++i) node.suffix_tokens[static_cast<std::size_t>(i)] = suffix[static_cast<std::size_t>(i)];
    node.ban_token = ban_token;
    node.cas_epoch = cas_epoch;
    node.scope_generation = eternal ? 0ULL : state_generations_[sh];
    node.eternal = eternal;
    node.state_id = eternal ? std::string() : std::string(state_id);
    node.reason = std::string(reason);

    auto& tbl = levels_[static_cast<std::size_t>(slen - min_n_)];
    const bool inserted = tbl.insert_tombstone(tokens_, std::move(node));
    if (inserted) {
      ++total_tombstones_inserted_;
      if (eternal) ++active_eternal_tombstones_;
      else ++active_scoped_tombstones_;
    }
    return inserted;
  }

  // Monotone MVM_04 retry / epoch advance: retrying the same state preserves ALL tombstones (never erases).
  // Rejects CAS_REWIND and CAS_STATE_CONFLICT fail-closed.
  DualPolarityScopeState record_retry(std::string_view scope_id, std::uint64_t new_cas_epoch, std::string_view state_id) {
    if (state_id.empty()) {
      throw std::invalid_argument("NgramCorpusRing::record_retry: state_id must be non-empty");
    }
    const std::string skey = scope_id.empty() ? std::string("default") : std::string(scope_id);
    const std::uint64_t sh = hash_state_key(state_id);

    std::unique_lock lock(mu_);
    retries_attempted_total_.fetch_add(1, std::memory_order_relaxed);
    auto sit = scopes_.find(skey);
    if (sit == scopes_.end()) {
      DualPolarityScopeState st;
      st.scope_id = skey;
      st.cas_epoch = new_cas_epoch;
      st.state_hash = sh;
      st.state_id = std::string(state_id);
      st.scope_generation = state_generations_[sh];
      auto [it, _] = scopes_.emplace(skey, std::move(st));
      return it->second;
    }
    DualPolarityScopeState& st = sit->second;
    if (new_cas_epoch < st.cas_epoch) {
      cas_rewinds_rejected_total_.fetch_add(1, std::memory_order_relaxed);
      throw std::invalid_argument("MVM_04 CAS_REWIND: retry cas_epoch cannot be less than current cas_epoch");
    }
    if (new_cas_epoch == st.cas_epoch) {
      if (sh != st.state_hash) {
        cas_conflicts_rejected_total_.fetch_add(1, std::memory_order_relaxed);
        throw std::invalid_argument("MVM_04 CAS_STATE_CONFLICT: different state_id at identical cas_epoch");
      }
      ++st.retries_preserved_tombstones;
      retries_preserving_tombstones_total_.fetch_add(1, std::memory_order_relaxed);
      return st;
    }
    st.cas_epoch = new_cas_epoch;
    if (sh == st.state_hash) {
      // Same state retry: monotonically preserve every scoped and eternal tombstone!
      ++st.retries_preserved_tombstones;
      retries_preserving_tombstones_total_.fetch_add(1, std::memory_order_relaxed);
    } else {
      st.state_hash = sh;
      st.state_id = std::string(state_id);
      st.scope_generation = state_generations_[sh];
    }
    return st;
  }

  // Explicit authorized scope-reset: ONLY mechanism that clears non-eternal tombstones for `state_id`.
  // Requires matching expected_cas_epoch and non-empty reason; NEVER clears eternal tombstones (MVM_04 invariant).
  std::size_t reset_scope(std::string_view state_id, std::uint64_t expected_cas_epoch, std::string_view reason,
                          std::string_view scope_id = "default") {
    if (state_id.empty()) {
      throw std::invalid_argument("NgramCorpusRing::reset_scope: state_id must be non-empty");
    }
    if (reason.empty()) {
      throw std::invalid_argument("NgramCorpusRing::reset_scope: explicit non-empty reason is required");
    }
    const std::string skey = scope_id.empty() ? std::string("default") : std::string(scope_id);
    const std::uint64_t sh = hash_state_key(state_id);

    std::unique_lock lock(mu_);
    auto sit = scopes_.find(skey);
    if (sit != scopes_.end()) {
      if (sit->second.cas_epoch != expected_cas_epoch) {
        cas_conflicts_rejected_total_.fetch_add(1, std::memory_order_relaxed);
        throw std::invalid_argument("MVM_04 scope-reset CAS mismatch: expected_cas_epoch does not match current epoch");
      }
    } else if (expected_cas_epoch != 0ULL) {
      cas_conflicts_rejected_total_.fetch_add(1, std::memory_order_relaxed);
      throw std::invalid_argument("MVM_04 scope-reset CAS mismatch: unknown scope with non-zero expected_cas_epoch");
    }

    const std::uint64_t old_gen = state_generations_[sh];
    std::size_t cleared = 0;
    for (const auto& lvl : levels_) {
      for (const auto& tb : lvl.tombstones()) {
        if (!tb.eternal && tb.state_hash == sh && tb.scope_generation == old_gen) {
          ++cleared;
        }
      }
    }
    state_generations_[sh] = old_gen + 1u;
    if (cleared <= active_scoped_tombstones_) active_scoped_tombstones_ -= cleared;
    else active_scoped_tombstones_ = 0;

    if (sit != scopes_.end()) {
      sit->second.cas_epoch = expected_cas_epoch + 1u;
      if (sit->second.state_hash == sh) {
        sit->second.scope_generation = state_generations_[sh];
      }
    }
    scope_resets_total_.fetch_add(1, std::memory_order_relaxed);
    return cleared;
  }

  // ONE O(1) CPU lookup returning BOTH positive verified draft spans AND state-scoped negative tombstones.
  // Thread-safe under shared lock, <0 sentinel safe, fail-closed on tokenizer_sha256 mismatch.
  [[nodiscard]] DualPolarityLookupResult lookup_dual_polarity(std::span<const std::int32_t> context,
                                                              std::uint64_t state_hash, int min_n, int max_n,
                                                              int max_drafts,
                                                              std::string_view expected_tokenizer_sha256) const noexcept {
    DualPolarityLookupResult out;
    if (!matches_tokenizer(expected_tokenizer_sha256)) {
      out.tokenizer_mismatch = true;
      return out;
    }
    const int eff_min = std::max(min_n, min_n_);
    const int eff_max = std::min(max_n, max_n_);
    const int cap = std::clamp(max_drafts, 0, kNgramDraftMaxGamma);
    if (eff_min > eff_max || context.empty()) return out;

    std::shared_lock lock(mu_);
    lookups_total_.fetch_add(1, std::memory_order_relaxed);

    std::uint64_t active_gen = 0ULL;
    if (state_hash != 0ULL) {
      if (const auto git = state_generations_.find(state_hash); git != state_generations_.end()) {
        active_gen = git->second;
      }
    }

    auto collect_bans_for_head = [&](const detail::NgramLevelTable& tbl, std::uint32_t neg_head, int matched_n,
                                     DualPolarityLookupResult& dst) noexcept {
      const auto& pool = tbl.tombstones();
      std::uint32_t cur = neg_head;
      while (cur > 0u) {
        const detail::TombstoneNode& tb = pool[static_cast<std::size_t>(cur - 1u)];
        const bool active = tb.eternal ||
                            (state_hash != 0ULL && tb.state_hash == state_hash && tb.scope_generation == active_gen);
        if (active && tb.ban_token >= 0 && !dst.is_banned(tb.ban_token) &&
            static_cast<std::size_t>(dst.banned_count) < kDualPolarityMaxBansPerLookup) {
          dst.banned_tokens[static_cast<std::size_t>(dst.banned_count++)] = tb.ban_token;
          if (dst.tombstone_matched_n == 0) dst.tombstone_matched_n = matched_n;
        }
        cur = tb.next_in_slot;
      }
    };

    auto is_token_banned_after = [&](std::span<const std::int32_t> tail_ctx, std::int32_t cand) noexcept -> bool {
      if (cand < 0) return true;
      for (int n = eff_max; n >= eff_min; --n) {
        if (tail_ctx.size() < static_cast<std::size_t>(n)) continue;
        const std::int32_t* q = tail_ctx.data() + (tail_ctx.size() - static_cast<std::size_t>(n));
        bool has_neg = false;
        for (int j = 0; j < n; ++j) {
          if (q[j] < 0) {
            has_neg = true;
            break;
          }
        }
        if (has_neg) continue;
        const auto& tbl = levels_[static_cast<std::size_t>(n - min_n_)];
        const auto hit = tbl.find_dual_polarity(tokens_, q);
        std::uint32_t cur = hit.neg_head;
        const auto& pool = tbl.tombstones();
        while (cur > 0u) {
          const detail::TombstoneNode& tb = pool[static_cast<std::size_t>(cur - 1u)];
          const bool active = tb.eternal ||
                              (state_hash != 0ULL && tb.state_hash == state_hash && tb.scope_generation == active_gen);
          if (active && tb.ban_token == cand) return true;
          cur = tb.next_in_slot;
        }
      }
      return false;
    };

    std::size_t best_pos_end = detail::NgramLevelTable::kNoMatch;
    int best_pos_n = 0;

    // Scan longest-first collecting ALL active tombstones across [eff_min..eff_max] AND best positive span in ONE pass.
    for (int n = eff_max; n >= eff_min; --n) {
      if (context.size() < static_cast<std::size_t>(n)) continue;
      const std::int32_t* q = context.data() + (context.size() - static_cast<std::size_t>(n));
      bool query_has_sentinel = false;
      for (int j = 0; j < n; ++j) {
        if (q[j] < 0) {
          query_has_sentinel = true;
          break;
        }
      }
      if (query_has_sentinel) continue;
      const auto& tbl = levels_[static_cast<std::size_t>(n - min_n_)];
      const detail::DualPolaritySlotHit hit = tbl.find_dual_polarity(tokens_, q);
      if (hit.neg_head != 0u) {
        collect_bans_for_head(tbl, hit.neg_head, n, out);
      }
      if (cap > 0 && best_pos_end == detail::NgramLevelTable::kNoMatch &&
          hit.pos_end != detail::NgramLevelTable::kNoMatch) {
        best_pos_end = hit.pos_end;
        best_pos_n = n;
      }
    }

    // Materialize positive drafts ONLY for unbanned continuations (stopping cleanly at <0 sentinels or banned transitions).
    if (cap > 0 && best_pos_end != detail::NgramLevelTable::kNoMatch) {
      const std::size_t avail = tokens_.size() - (best_pos_end + 1u);
      const int take = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(cap), avail));
      std::array<std::int32_t, kNgramDraftMaxN + kNgramDraftMaxGamma> ext_buf{};
      const std::size_t ctx_keep = std::min<std::size_t>(context.size(), static_cast<std::size_t>(eff_max));
      for (std::size_t c = 0; c < ctx_keep; ++c) {
        ext_buf[c] = context[context.size() - ctx_keep + c];
      }
      std::size_t ext_len = ctx_keep;

      for (int i = 0; i < take; ++i) {
        const std::int32_t cand = tokens_[best_pos_end + 1u + static_cast<std::size_t>(i)];
        if (cand < 0) break;
        const bool banned_here = (i == 0)
                                     ? out.is_banned(cand)
                                     : is_token_banned_after(std::span<const std::int32_t>(ext_buf.data(), ext_len), cand);
        if (banned_here) {
          out.positive_suppressed_by_tombstone = true;
          break;
        }
        out.positive_drafts[static_cast<std::size_t>(out.positive_count++)] = cand;
        if (ext_len < ext_buf.size()) ext_buf[ext_len++] = cand;
      }
      if (out.positive_count > 0) {
        out.positive_matched_n = best_pos_n;
      }
    }

    if (out.positive_count > 0 && out.banned_count > 0) {
      out.polarity = DualPolarityKind::Both;
    } else if (out.positive_count > 0) {
      out.polarity = DualPolarityKind::Positive;
    } else if (out.banned_count > 0) {
      out.polarity = DualPolarityKind::Negative;
    } else {
      out.polarity = DualPolarityKind::None;
    }

    if (out.positive_count > 0) positive_hits_total_.fetch_add(1, std::memory_order_relaxed);
    if (out.banned_count > 0) tombstone_hits_total_.fetch_add(1, std::memory_order_relaxed);
    if (out.positive_suppressed_by_tombstone) positive_suppressed_total_.fetch_add(1, std::memory_order_relaxed);
    return out;
  }

  [[nodiscard]] int propose(std::span<const std::int32_t> context, int min_n, int max_n, int max_drafts,
                            std::span<std::int32_t> out_drafts, std::string_view expected_tokenizer_sha256,
                            std::uint64_t state_hash = 0ULL) const noexcept {
    const int cap = std::min(max_drafts, static_cast<int>(out_drafts.size()));
    if (cap <= 0) return 0;
    const DualPolarityLookupResult res =
        lookup_dual_polarity(context, state_hash, min_n, max_n, cap, expected_tokenizer_sha256);
    for (int i = 0; i < res.positive_count; ++i) {
      out_drafts[static_cast<std::size_t>(i)] = res.positive_drafts[static_cast<std::size_t>(i)];
    }
    return res.positive_count;
  }

  [[nodiscard]] std::size_t positive_token_count() const noexcept {
    std::shared_lock lock(mu_);
    return tokens_.size();
  }

  [[nodiscard]] std::size_t active_tombstone_count() const noexcept {
    std::shared_lock lock(mu_);
    return active_scoped_tombstones_ + active_eternal_tombstones_;
  }

  [[nodiscard]] DualPolarityRingStats stats() const {
    std::shared_lock lock(mu_);
    DualPolarityRingStats st;
    st.tokenizer_sha256 = tokenizer_sha256_;
    st.min_n = min_n_;
    st.max_n = max_n_;
    st.positive_tokens = tokens_.size();
    st.positive_spans_added = positive_spans_added_;
    st.active_scoped_tombstones = active_scoped_tombstones_;
    st.active_eternal_tombstones = active_eternal_tombstones_;
    st.total_tombstones_inserted = total_tombstones_inserted_;
    st.lookups_total = lookups_total_.load(std::memory_order_relaxed);
    st.positive_hits_total = positive_hits_total_.load(std::memory_order_relaxed);
    st.tombstone_hits_total = tombstone_hits_total_.load(std::memory_order_relaxed);
    st.positive_suppressed_total = positive_suppressed_total_.load(std::memory_order_relaxed);
    st.retries_attempted_total = retries_attempted_total_.load(std::memory_order_relaxed);
    st.retries_preserving_tombstones_total = retries_preserving_tombstones_total_.load(std::memory_order_relaxed);
    st.scope_resets_total = scope_resets_total_.load(std::memory_order_relaxed);
    st.cas_rewinds_rejected_total = cas_rewinds_rejected_total_.load(std::memory_order_relaxed);
    st.cas_conflicts_rejected_total = cas_conflicts_rejected_total_.load(std::memory_order_relaxed);
    st.sentinel_rejections_total = sentinel_rejections_total_.load(std::memory_order_relaxed);
    st.prefix_cache_invalidations = 0;  // TokenMasker -inf masking never mutates or invalidates KV prefix
    return st;
  }

 private:
  mutable std::shared_mutex mu_;
  std::string tokenizer_sha256_;
  int min_n_ = 3;
  int max_n_ = 5;
  std::vector<std::int32_t> tokens_;
  std::vector<detail::NgramLevelTable> levels_;
  std::size_t positive_spans_added_ = 0;
  std::size_t active_scoped_tombstones_ = 0;
  std::size_t active_eternal_tombstones_ = 0;
  std::size_t total_tombstones_inserted_ = 0;
  std::unordered_map<std::string, DualPolarityScopeState> scopes_;
  std::unordered_map<std::uint64_t, std::uint64_t> state_generations_;
  mutable std::atomic<std::uint64_t> lookups_total_{0};
  mutable std::atomic<std::uint64_t> positive_hits_total_{0};
  mutable std::atomic<std::uint64_t> tombstone_hits_total_{0};
  mutable std::atomic<std::uint64_t> positive_suppressed_total_{0};
  mutable std::atomic<std::uint64_t> retries_attempted_total_{0};
  mutable std::atomic<std::uint64_t> retries_preserving_tombstones_total_{0};
  mutable std::atomic<std::uint64_t> scope_resets_total_{0};
  mutable std::atomic<std::uint64_t> cas_rewinds_rejected_total_{0};
  mutable std::atomic<std::uint64_t> cas_conflicts_rejected_total_{0};
  mutable std::atomic<std::uint64_t> sentinel_rejections_total_{0};
};

// State-scoped Negative Tombstone TokenMasker: maps active (state_hash, suffix_hash) -> ban_token into
// bitmask 0 (logit = -inf) in O(1) CPU time with zero KV prefix invalidation and zero false bans on unrelated states.
class DualPolarityTokenMasker final : public TokenMasker {
 public:
  DualPolarityTokenMasker(std::shared_ptr<const NgramCorpusRing> ring, std::string tokenizer_sha256,
                          std::uint64_t state_hash, int vocab_size, std::span<const std::int32_t> prompt_ids,
                          int min_n = 3, int max_n = 5)
      : ring_(std::move(ring)),
        tokenizer_sha256_(std::move(tokenizer_sha256)),
        state_hash_(state_hash),
        vocab_size_(vocab_size),
        min_n_(min_n),
        max_n_(max_n) {
    if (!ring_) throw std::invalid_argument("DualPolarityTokenMasker requires non-null NgramCorpusRing");
    if (vocab_size_ <= 0) throw std::invalid_argument("DualPolarityTokenMasker requires vocab_size > 0");
    context_.assign(prompt_ids.begin(), prompt_ids.end());
    refresh();
  }

  int vocab_size() const override { return vocab_size_; }

  bool is_active() const override { return current_.banned_count > 0; }

  bool allows_ngram_draft() const override { return true; }

  bool fill_mask(std::uint32_t* words, std::size_t word_count) const override {
    if (current_.banned_count <= 0 || words == nullptr || word_count == 0u) return false;
    const std::size_t needed = mask_words();
    const std::size_t n_fill = std::min(word_count, needed);
    for (std::size_t i = 0; i < n_fill; ++i) words[i] = 0xFFFFFFFFu;
    const int rem_bits = vocab_size_ & 31;
    if (rem_bits != 0 && needed > 0u && needed <= word_count) {
      words[needed - 1u] = (1u << static_cast<unsigned>(rem_bits)) - 1u;
    }
    int masked_here = 0;
    for (int i = 0; i < current_.banned_count; ++i) {
      const std::int32_t b = current_.banned_tokens[static_cast<std::size_t>(i)];
      if (b < 0 || b >= vocab_size_) continue;  // <0 sentinel & OOB safe
      const std::size_t w = static_cast<std::size_t>(b) >> 5u;
      if (w < n_fill) {
        words[w] &= ~(1u << (static_cast<std::uint32_t>(b) & 31u));
        ++masked_here;
      }
    }
    return masked_here > 0;
  }

  void advance(std::int32_t token_id) override {
    context_.push_back(token_id);  // Safe even when token_id < 0 sentinel
    refresh();
  }

  [[nodiscard]] const DualPolarityLookupResult& current_lookup() const noexcept { return current_; }
  [[nodiscard]] std::uint64_t lookups() const noexcept { return lookups_; }
  [[nodiscard]] std::uint64_t tombstone_hits() const noexcept { return tombstone_hits_; }
  [[nodiscard]] std::uint64_t state_hash() const noexcept { return state_hash_; }

 private:
  void refresh() noexcept {
    ++lookups_;
    current_ = ring_->lookup_dual_polarity(context_, state_hash_, min_n_, max_n_, /*max_drafts=*/0, tokenizer_sha256_);
    if (current_.banned_count > 0) ++tombstone_hits_;
  }

  std::shared_ptr<const NgramCorpusRing> ring_;
  std::string tokenizer_sha256_;
  std::uint64_t state_hash_ = 0;
  int vocab_size_ = 0;
  int min_n_ = 3;
  int max_n_ = 5;
  std::vector<std::int32_t> context_;
  DualPolarityLookupResult current_{};
  std::uint64_t lookups_ = 0;
  std::uint64_t tombstone_hits_ = 0;
};

// Bitwise-AND composition of two TokenMaskers (e.g. JSON-Schema FSM + DualPolarityTokenMasker).
class CompositeTokenMasker final : public TokenMasker {
 public:
  CompositeTokenMasker(std::shared_ptr<TokenMasker> first, std::shared_ptr<TokenMasker> second)
      : first_(std::move(first)), second_(std::move(second)) {
    if (!first_ || !second_) throw std::invalid_argument("CompositeTokenMasker requires two non-null maskers");
    vocab_size_ = std::min(first_->vocab_size(), second_->vocab_size());
  }

  int vocab_size() const override { return vocab_size_; }

  bool is_active() const override { return first_->is_active() || second_->is_active(); }

  bool allows_ngram_draft() const override {
    return first_->allows_ngram_draft() && second_->allows_ngram_draft();
  }

  bool fill_mask(std::uint32_t* words, std::size_t word_count) const override {
    if (words == nullptr || word_count == 0u) return false;
    const bool a_act = first_->is_active();
    const bool b_act = second_->is_active();
    if (!a_act && !b_act) return false;
    if (a_act && !b_act) return first_->fill_mask(words, word_count);
    if (!a_act && b_act) return second_->fill_mask(words, word_count);
    std::vector<std::uint32_t> mask_a(word_count, 0u);
    std::vector<std::uint32_t> mask_b(word_count, 0u);
    const bool ok_a = first_->fill_mask(mask_a.data(), word_count);
    const bool ok_b = second_->fill_mask(mask_b.data(), word_count);
    if (!ok_a && !ok_b) return false;
    if (ok_a && !ok_b) {
      std::copy(mask_a.begin(), mask_a.end(), words);
      return true;
    }
    if (!ok_a && ok_b) {
      std::copy(mask_b.begin(), mask_b.end(), words);
      return true;
    }
    for (std::size_t i = 0; i < word_count; ++i) words[i] = mask_a[i] & mask_b[i];
    return true;
  }

  void advance(std::int32_t token_id) override {
    first_->advance(token_id);
    second_->advance(token_id);
  }

 private:
  std::shared_ptr<TokenMasker> first_;
  std::shared_ptr<TokenMasker> second_;
  int vocab_size_ = 0;
};

// Per-request O(1) lossless suffix-match n-gram drafter.
class SuffixNgramDrafter {
 public:
  explicit SuffixNgramDrafter(
      NgramDraftConfig cfg = {}, std::shared_ptr<const NgramCorpusRing> corpus = nullptr,
      std::string tokenizer_sha256 = {}, std::uint64_t dual_polarity_state_hash = 0ULL,
      std::shared_ptr<const ingine::ngram::OracleGatedNgramRing> governed_ring = nullptr)
      : cfg_(cfg),
        corpus_(std::move(corpus)),
        governed_ring_(std::move(governed_ring)),
        tokenizer_sha256_(std::move(tokenizer_sha256)),
        state_hash_(dual_polarity_state_hash),
        cost_guard_(make_cost_guard_cfg(cfg)) {
    init_levels();
  }

  SuffixNgramDrafter(NgramDraftConfig cfg, std::shared_ptr<const NgramCorpusRing> corpus,
                     std::string tokenizer_sha256,
                     std::shared_ptr<const ingine::ngram::OracleGatedNgramRing> governed_ring)
      : SuffixNgramDrafter(cfg, std::move(corpus), std::move(tokenizer_sha256), 0ULL, std::move(governed_ring)) {}

  void init_levels() {
    cfg_.validate();
    if (cfg_.enabled()) {
      levels_.resize(static_cast<std::size_t>(cfg_.max_n - cfg_.min_n + 1));
      for (int n = cfg_.min_n; n <= cfg_.max_n; ++n) {
        levels_[static_cast<std::size_t>(n - cfg_.min_n)].init(n, cfg_.table_slots);
      }
    }
  }

  void set_dual_polarity_state_hash(std::uint64_t state_hash) noexcept { state_hash_ = state_hash; }
  [[nodiscard]] std::uint64_t dual_polarity_state_hash() const noexcept { return state_hash_; }

  // Attaches an optional secondary positive L1 pack corpus ring (keyed by its own tokenizer pin, e.g.
  // --pack alongside an independent dual-polarity tombstone ring). All proposed tokens are still filtered
  // against `corpus_`'s active tombstones in `state_hash_`.
  void set_pack_corpus(std::shared_ptr<const NgramCorpusRing> pack_corpus, std::string pack_tokenizer_sha256) {
    pack_corpus_ = std::move(pack_corpus);
    pack_tokenizer_sha256_ = std::move(pack_tokenizer_sha256);
  }

  void reset() noexcept {
    tokens_.clear();
    for (auto& lvl : levels_) lvl.clear();
    telemetry_ = NgramDraftTelemetry{};
    ewma_rounds_ = 0;
    cooloff_remaining_ = 0;
    cost_guard_.reset();
  }

  // Indexes prompt tokens once after prefill in O(L) time. No-op when policy == ForceOff.
  void prime(std::span<const std::int32_t> prompt_ids) {
    reset();
    if (!cfg_.enabled()) return;
    tokens_.reserve(prompt_ids.size() + 256u);
    for (std::int32_t tok : prompt_ids) {
      append_indexed(tok);
    }
  }

  // Appends one committed token in O(1) time. No-op when policy == ForceOff.
  void append(std::int32_t tok) {
    if (!cfg_.enabled()) return;
    append_indexed(tok);
  }

  void append_span(std::span<const std::int32_t> toks) {
    if (!cfg_.enabled()) return;
    for (std::int32_t tok : toks) append_indexed(tok);
  }

  // Proposes up to min(cfg_.gamma, max_drafts) lossless suffix-match continuation tokens.
  // When a Dual-Polarity NgramCorpusRing is attached, performs ONE O(1) dual-polarity lookup so
  // positive drafts never emit a tombstoned token in `state_hash_`.
  // Returns 0 on ForceOff, Auto cooloff, concurrency bypass, or suffix miss (ZERO wasted verify work).
  [[nodiscard]] int propose(int max_drafts, std::span<std::int32_t> out_drafts,
                            int active_concurrency = 1,
                            DualPolarityLookupResult* out_dual_polarity = nullptr) noexcept {
    if (!cfg_.enabled()) return 0;
    const int cap = std::min({cfg_.gamma, max_drafts, static_cast<int>(out_drafts.size())});
    if (cap <= 0 || tokens_.empty()) return 0;

    ++telemetry_.queries;

    bool pending_cost_guard_probe = false;
    if (cfg_.policy == NgramDraftPolicy::Auto) {
      if (cfg_.max_concurrency > 0 && active_concurrency > cfg_.max_concurrency) {
        ++telemetry_.concurrency_bypass_steps;
        return 0;
      }
      if (cooloff_remaining_ > 0) {
        --cooloff_remaining_;
        ++telemetry_.auto_cooloff_steps;
        telemetry_.in_cooloff = (cooloff_remaining_ > 0);
        return 0;
      }
      if (cfg_.enable_hardware_cost_guard && cost_guard_.has_timing_baseline()) {
        if (cost_guard_.is_probe_ready()) {
          // Defer opening probe_rounds until a real suffix/corpus/ring hit is found (C1).
          pending_cost_guard_probe = true;
        } else if (!cost_guard_.should_allow_draft(/*force_on=*/false, /*force_off=*/false)) {
          telemetry_.cost_guard_muted_steps = cost_guard_.telemetry().cooloff_muted_steps;
          telemetry_.voi_state = cost_guard_.voi_state();
          telemetry_.in_cooloff = true;
          return 0;
        } else {
          telemetry_.voi_state = cost_guard_.voi_state();
        }
      }
    }
    telemetry_.in_cooloff = false;

    DualPolarityLookupResult dp_res;
    if (corpus_) {
      dp_res = corpus_->lookup_dual_polarity(tokens_, state_hash_, cfg_.min_n, cfg_.max_n, cap, tokenizer_sha256_);
      ++telemetry_.dual_polarity_lookups;
      if (dp_res.banned_count > 0) ++telemetry_.tombstone_hits;
      if (dp_res.positive_suppressed_by_tombstone) ++telemetry_.positive_drafts_suppressed_by_tombstone;
      if (out_dual_polarity) *out_dual_polarity = dp_res;
    }

    const std::size_t cur_end = tokens_.size() - 1u;
    for (int n = cfg_.max_n; n >= cfg_.min_n; --n) {
      if (tokens_.size() < static_cast<std::size_t>(n)) continue;
      const std::int32_t* q = tokens_.data() + (tokens_.size() - static_cast<std::size_t>(n));
      bool query_has_sentinel = false;
      for (int j = 0; j < n; ++j) {
        if (q[j] < 0) {
          query_has_sentinel = true;
          break;
        }
      }
      if (query_has_sentinel) continue;
      const auto& tbl = levels_[static_cast<std::size_t>(n - cfg_.min_n)];
      const std::size_t match_end = tbl.find_earlier(tokens_, q, cur_end);
      if (match_end != detail::NgramLevelTable::kNoMatch) {
        const std::size_t avail = cur_end - match_end;  // strictly >= 1 since match_end < cur_end
        const int take = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(cap), avail));
        int emitted = 0;
        for (int i = 0; i < take; ++i) {
          const std::int32_t cand = tokens_[match_end + 1u + static_cast<std::size_t>(i)];
          if (cand < 0) break;
          if (i == 0 && dp_res.is_banned(cand)) {
            ++telemetry_.positive_drafts_suppressed_by_tombstone;
            break;
          }
          if (i > 0 && corpus_) {
            std::array<std::int32_t, kNgramDraftMaxN + kNgramDraftMaxGamma> ext_buf{};
            const std::size_t ctx_keep = std::min<std::size_t>(tokens_.size(), static_cast<std::size_t>(cfg_.max_n));
            for (std::size_t c = 0; c < ctx_keep; ++c) ext_buf[c] = tokens_[tokens_.size() - ctx_keep + c];
            std::size_t ext_len = ctx_keep;
            for (int m = 0; m < emitted && ext_len < ext_buf.size(); ++m) {
              ext_buf[ext_len++] = out_drafts[static_cast<std::size_t>(m)];
            }
            const auto step_dp = corpus_->lookup_dual_polarity(
                std::span<const std::int32_t>(ext_buf.data(), ext_len), state_hash_, cfg_.min_n, cfg_.max_n, 0,
                tokenizer_sha256_);
            if (step_dp.is_banned(cand)) {
              ++telemetry_.positive_drafts_suppressed_by_tombstone;
              break;
            }
          }
          out_drafts[static_cast<std::size_t>(emitted++)] = cand;
        }
        if (emitted > 0) {
          if (pending_cost_guard_probe) {
            cost_guard_.begin_probe_round();
            telemetry_.voi_state = cost_guard_.voi_state();
          }
          ++telemetry_.hits;
          telemetry_.proposed_tokens += static_cast<std::uint64_t>(emitted);
          return emitted;
        }
        break;
      }
    }

    if (corpus_ && dp_res.positive_count > 0) {
      for (int i = 0; i < dp_res.positive_count; ++i) {
        out_drafts[static_cast<std::size_t>(i)] = dp_res.positive_drafts[static_cast<std::size_t>(i)];
      }
      if (pending_cost_guard_probe) {
        cost_guard_.begin_probe_round();
        telemetry_.voi_state = cost_guard_.voi_state();
      }
      ++telemetry_.hits;
      ++telemetry_.positive_corpus_hits;
      telemetry_.proposed_tokens += static_cast<std::uint64_t>(dp_res.positive_count);
      return dp_res.positive_count;
    }

    if (pack_corpus_ && pack_corpus_.get() != corpus_.get()) {
      const auto pack_res =
          pack_corpus_->lookup_dual_polarity(tokens_, 0ULL, cfg_.min_n, cfg_.max_n, cap, pack_tokenizer_sha256_);
      if (pack_res.positive_count > 0) {
        int emitted = 0;
        for (int i = 0; i < pack_res.positive_count; ++i) {
          const std::int32_t cand = pack_res.positive_drafts[static_cast<std::size_t>(i)];
          if (cand < 0) break;
          if (corpus_) {
            if (i == 0 && dp_res.is_banned(cand)) {
              ++telemetry_.positive_drafts_suppressed_by_tombstone;
              break;
            }
            if (i > 0) {
              std::array<std::int32_t, kNgramDraftMaxN + kNgramDraftMaxGamma> ext_buf{};
              const std::size_t ctx_keep = std::min<std::size_t>(tokens_.size(), static_cast<std::size_t>(cfg_.max_n));
              for (std::size_t c = 0; c < ctx_keep; ++c) ext_buf[c] = tokens_[tokens_.size() - ctx_keep + c];
              std::size_t ext_len = ctx_keep;
              for (int m = 0; m < emitted && ext_len < ext_buf.size(); ++m) {
                ext_buf[ext_len++] = out_drafts[static_cast<std::size_t>(m)];
              }
              const auto step_dp = corpus_->lookup_dual_polarity(
                  std::span<const std::int32_t>(ext_buf.data(), ext_len), state_hash_, cfg_.min_n, cfg_.max_n, 0,
                  tokenizer_sha256_);
              if (step_dp.is_banned(cand)) {
                ++telemetry_.positive_drafts_suppressed_by_tombstone;
                break;
              }
            }
          }
          out_drafts[static_cast<std::size_t>(emitted++)] = cand;
        }
        if (emitted > 0) {
          if (pending_cost_guard_probe) {
            cost_guard_.begin_probe_round();
            telemetry_.voi_state = cost_guard_.voi_state();
          }
          ++telemetry_.hits;
          ++telemetry_.positive_corpus_hits;
          telemetry_.proposed_tokens += static_cast<std::uint64_t>(emitted);
          return emitted;
        }
      }
    }

    if (governed_ring_) {
      int k = governed_ring_->propose(tokens_, cap, out_drafts, tokenizer_sha256_);
      if (k > 0 && corpus_) {
        int emitted = 0;
        for (int i = 0; i < k; ++i) {
          const std::int32_t cand = out_drafts[static_cast<std::size_t>(i)];
          if (i == 0 && dp_res.is_banned(cand)) {
            ++telemetry_.positive_drafts_suppressed_by_tombstone;
            break;
          }
          if (i > 0) {
            std::array<std::int32_t, kNgramDraftMaxN + kNgramDraftMaxGamma> ext_buf{};
            const std::size_t ctx_keep = std::min<std::size_t>(tokens_.size(), static_cast<std::size_t>(cfg_.max_n));
            for (std::size_t c = 0; c < ctx_keep; ++c) ext_buf[c] = tokens_[tokens_.size() - ctx_keep + c];
            std::size_t ext_len = ctx_keep;
            for (int m = 0; m < emitted && ext_len < ext_buf.size(); ++m) {
              ext_buf[ext_len++] = out_drafts[static_cast<std::size_t>(m)];
            }
            const auto step_dp = corpus_->lookup_dual_polarity(
                std::span<const std::int32_t>(ext_buf.data(), ext_len), state_hash_, cfg_.min_n, cfg_.max_n, 0,
                tokenizer_sha256_);
            if (step_dp.is_banned(cand)) {
              ++telemetry_.positive_drafts_suppressed_by_tombstone;
              break;
            }
          }
          out_drafts[static_cast<std::size_t>(emitted++)] = cand;
        }
        k = emitted;
      }
      if (k > 0) {
        if (pending_cost_guard_probe) {
          cost_guard_.begin_probe_round();
          telemetry_.voi_state = cost_guard_.voi_state();
        }
        ++telemetry_.hits;
        ++telemetry_.governed_ring_hits;
        telemetry_.proposed_tokens += static_cast<std::uint64_t>(k);
        return k;
      }
    }

    if (pending_cost_guard_probe) {
      telemetry_.in_cooloff = true;
      telemetry_.voi_state = cost_guard_.voi_state();
    }
    ++telemetry_.misses;
    return 0;
  }

  // Records a 1-token baseline step timing (microseconds) for hardware-aware Auto-Cooloff.
  void record_one_token_time_us(double t1_us) {
    if (!cfg_.enabled() || !cfg_.enable_hardware_cost_guard) return;
    cost_guard_.record_one_token_time_us(t1_us);
    telemetry_.ewma_verify_to_1tok_ratio = cost_guard_.telemetry().ewma_cost_ratio;
  }

  // Updates acceptance telemetry AND hardware-aware EWMA/CUSUM verify-cost guard with exact runtime timing.
  void record_verification_timed(int proposed, int accepted, double verify_time_us, double one_tok_time_us = -1.0) {
    if (!cfg_.enabled() || proposed <= 0) return;
    if (cfg_.enable_hardware_cost_guard) {
      cost_guard_.record_verify_round(proposed, accepted, verify_time_us, one_tok_time_us);
      const auto& ct = cost_guard_.telemetry();
      telemetry_.cost_guard_cooloff_triggers = ct.cooloff_triggers;
      telemetry_.cost_guard_muted_steps = ct.cooloff_muted_steps;
      telemetry_.cost_guard_probe_recoveries = ct.probe_recoveries;
      telemetry_.ewma_verify_to_1tok_ratio = ct.ewma_cost_ratio;
      telemetry_.voi_net_us = ct.voi_net_us;
      if (cfg_.policy == NgramDraftPolicy::ForceOn) {
        telemetry_.voi_state = ingine::ngram::VoiState::ActFast;
        telemetry_.in_cooloff = false;
      } else {
        telemetry_.voi_state = ct.voi_state;
        telemetry_.in_cooloff = ct.muted;
      }
      // Record basic acceptance counters without double-triggering legacy fixed-step cooloff.
      const int clamped_acc = std::clamp(accepted, 0, proposed);
      ++telemetry_.verify_rounds;
      telemetry_.accepted_tokens += static_cast<std::uint64_t>(clamped_acc);
      const float rate = static_cast<float>(clamped_acc) / static_cast<float>(proposed);
      if (ewma_rounds_ == 0) {
        telemetry_.accept_rate_ewma = rate;
      } else {
        telemetry_.accept_rate_ewma =
            (1.0f - cfg_.ewma_alpha) * telemetry_.accept_rate_ewma + cfg_.ewma_alpha * rate;
      }
      ++ewma_rounds_;
      return;
    }
    record_verification(proposed, accepted);
  }

  [[nodiscard]] const ingine::ngram::VerifyCostGuardTelemetry& cost_guard_telemetry() const noexcept {
    return cost_guard_.telemetry();
  }

  // Updates acceptance telemetry and Auto-mode EWMA cooloff state after a verify round.
  void record_verification(int proposed, int accepted) noexcept {
    if (!cfg_.enabled() || proposed <= 0) return;
    const int clamped_acc = std::clamp(accepted, 0, proposed);
    ++telemetry_.verify_rounds;
    telemetry_.accepted_tokens += static_cast<std::uint64_t>(clamped_acc);

    const float rate = static_cast<float>(clamped_acc) / static_cast<float>(proposed);
    if (ewma_rounds_ == 0) {
      telemetry_.accept_rate_ewma = rate;
    } else {
      telemetry_.accept_rate_ewma =
          (1.0f - cfg_.ewma_alpha) * telemetry_.accept_rate_ewma + cfg_.ewma_alpha * rate;
    }
    ++ewma_rounds_;

    if (cfg_.policy == NgramDraftPolicy::Auto && ewma_rounds_ >= cfg_.min_ewma_rounds &&
        telemetry_.accept_rate_ewma < cfg_.min_accept_rate) {
      cooloff_remaining_ = cfg_.cooloff_steps;
      ewma_rounds_ = 0;  // fresh probe window after cooloff expires
      ++telemetry_.auto_cooloff_triggers;
      telemetry_.in_cooloff = true;
    }
  }

  [[nodiscard]] const NgramDraftConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const NgramDraftTelemetry& telemetry() const noexcept { return telemetry_; }
  [[nodiscard]] std::size_t length() const noexcept { return tokens_.size(); }

 private:
  void append_indexed(std::int32_t tok) {
    const std::size_t pos = tokens_.size();
    tokens_.push_back(tok);
    if (tok < 0) return;
    for (int n = cfg_.min_n; n <= cfg_.max_n; ++n) {
      if (pos + 1u >= static_cast<std::size_t>(n)) {
        bool has_neg = false;
        for (int j = 0; j < n; ++j) {
          if (tokens_[pos - static_cast<std::size_t>(j)] < 0) {
            has_neg = true;
            break;
          }
        }
        if (!has_neg) {
          levels_[static_cast<std::size_t>(n - cfg_.min_n)].insert(tokens_, pos);
        }
      }
    }
  }

  static ingine::ngram::VerifyCostGuardConfig make_cost_guard_cfg(const NgramDraftConfig& c) {
    c.validate();
    ingine::ngram::VerifyCostGuardConfig g;
    g.ewma_alpha = static_cast<double>(c.ewma_alpha);
    g.min_net_gain_margin = static_cast<double>(c.cost_guard_min_net_gain);
    g.cusum_threshold = static_cast<double>(c.cost_guard_cusum_threshold);
    g.max_overhead_budget = static_cast<double>(c.cost_guard_max_overhead_budget);
    g.min_cooloff_steps = c.cost_guard_min_cooloff_steps;
    g.max_cooloff_steps = c.cost_guard_max_cooloff_steps;
    return g;
  }

  NgramDraftConfig cfg_;
  std::shared_ptr<const NgramCorpusRing> corpus_;
  std::shared_ptr<const NgramCorpusRing> pack_corpus_;
  std::shared_ptr<const ingine::ngram::OracleGatedNgramRing> governed_ring_;
  std::string tokenizer_sha256_;
  std::string pack_tokenizer_sha256_;
  std::uint64_t state_hash_ = 0ULL;
  ingine::ngram::HardwareVerifyCostGuard cost_guard_;
  std::vector<std::int32_t> tokens_;
  std::vector<detail::NgramLevelTable> levels_;
  NgramDraftTelemetry telemetry_{};
  int ewma_rounds_ = 0;
  int cooloff_remaining_ = 0;
};

// Sampling parameters for lossless verification of proposed n-gram drafts.
struct NgramVerifySampling {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  std::span<const std::int32_t> banned_tokens;
  bool want_logprobs = false;
  int top_logprobs = 0;
  std::span<const std::int32_t> forced_remaining;  // optional teacher-forced replay window
  TokenMasker* logit_masker = nullptr;             // optional TokenMasker (e.g. DualPolarityTokenMasker)
  std::uint64_t* out_masked_steps = nullptr;       // optional counter incremented on each active mask step
};

struct NgramVerifyResult {
  std::array<std::int32_t, kNgramDraftMaxGamma + 1> emitted{};
  std::array<TokenLogprob, kNgramDraftMaxGamma + 1> logprobs{};
  int count = 0;           // total emitted tokens in emitted[0..count-1] (1..k+1)
  int accepted = 0;        // number of draft tokens accepted (0..k)
  bool all_accepted = false;
};

namespace detail {

inline std::int32_t sample_filtered_probs(std::span<const float> logits, int vocab_size, float temperature,
                                          float top_p, int top_k, std::span<const std::int32_t> banned_tokens,
                                          std::vector<std::pair<std::int32_t, double>>& out_dist,
                                          std::span<const std::uint32_t> mask_words = {}) {
  out_dist.clear();
  if (temperature <= 0.0f || top_k == 1) {
    float best_v = -std::numeric_limits<float>::infinity();
    std::int32_t best_id = 0;
    bool found = false;
    for (int i = 0; i < vocab_size; ++i) {
      if (is_token_banned_or_masked(i, banned_tokens, mask_words)) continue;
      const float lv = logits[static_cast<std::size_t>(i)];
      if (!std::isfinite(lv)) throw std::runtime_error("verify_ngram_drafts: nonfinite logit");
      if (!found || lv > best_v) {
        best_v = lv;
        best_id = i;
        found = true;
      }
    }
    if (!found) throw std::invalid_argument("verify_ngram_drafts: all tokens banned");
    out_dist.emplace_back(best_id, 1.0);
    return best_id;
  }

  std::vector<std::pair<float, std::int32_t>> cands;
  cands.reserve(static_cast<std::size_t>(top_k > 0 ? std::min(top_k, vocab_size) : vocab_size));
  const float inv_t = 1.0f / temperature;
  for (int i = 0; i < vocab_size; ++i) {
    if (is_token_banned_or_masked(i, banned_tokens, mask_words)) continue;
    const float lv = logits[static_cast<std::size_t>(i)];
    if (!std::isfinite(lv)) throw std::runtime_error("verify_ngram_drafts: nonfinite logit");
    cands.emplace_back(lv * inv_t, i);
  }
  if (cands.empty()) throw std::invalid_argument("verify_ngram_drafts: all tokens banned");

  const std::size_t k = (top_k > 0 && static_cast<std::size_t>(top_k) < cands.size())
                            ? static_cast<std::size_t>(top_k)
                            : cands.size();
  auto cmp = [](const auto& a, const auto& b) {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
  };
  if (k < cands.size()) {
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(), cmp);
    cands.resize(k);
  } else {
    std::sort(cands.begin(), cands.end(), cmp);
  }

  const double max_l = static_cast<double>(cands[0].first);
  std::vector<double> probs(cands.size());
  double sum = 0.0;
  for (std::size_t i = 0; i < cands.size(); ++i) {
    probs[i] = std::exp(static_cast<double>(cands[i].first) - max_l);
    sum += probs[i];
  }
  std::size_t keep = cands.size();
  if (top_p > 0.0f && top_p < 1.0f) {
    double cum = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
      cum += probs[i] / sum;
      if (cum >= static_cast<double>(top_p)) {
        keep = i + 1u;
        break;
      }
    }
  }
  double keep_sum = 0.0;
  for (std::size_t i = 0; i < keep; ++i) keep_sum += probs[i];
  out_dist.reserve(keep);
  for (std::size_t i = 0; i < keep; ++i) {
    out_dist.emplace_back(cands[i].second, probs[i] / keep_sum);
  }
  return cands[0].second;
}

inline std::int32_t draw_from_dist(const std::vector<std::pair<std::int32_t, double>>& dist,
                                   std::int32_t exclude_id, std::mt19937_64& rng) noexcept {
  double total = 0.0;
  for (const auto& [id, p] : dist) {
    if (id != exclude_id) total += p;
  }
  if (total <= 0.0) return dist.front().first;
  double r = std::uniform_real_distribution<double>(0.0, total)(rng);
  std::int32_t last_valid = dist.front().first;
  for (const auto& [id, p] : dist) {
    if (id == exclude_id) continue;
    last_valid = id;
    r -= p;
    if (r <= 0.0) return id;
  }
  return last_valid;
}

}  // namespace detail

// Losslessly verifies `draft_tokens[0..k-1]` against target logits `flat_logits[(k+1)*vocab_size]`:
//   - Row `i` (0 <= i < k) predicts token after `[anchor, draft[0..i-1]]` (compared against `draft[i]`).
//   - Row `k` predicts the bonus token after `[anchor, draft[0..k-1]]` when all `k` drafts are accepted.
// Strictly preserves the exact target distribution (0-ULP greedy / 0-KL rejection sampling for point-mass q).
inline NgramVerifyResult verify_ngram_drafts(std::span<const std::int32_t> draft_tokens,
                                             std::span<const float> flat_logits, int vocab_size,
                                             const NgramVerifySampling& samp, std::mt19937_64& rng) {
  const int k = static_cast<int>(draft_tokens.size());
  if (k < 1 || k > kNgramDraftMaxGamma) {
    throw std::invalid_argument("verify_ngram_drafts: draft_tokens length must be in [1, 8]");
  }
  if (vocab_size <= 0 || flat_logits.size() < static_cast<std::size_t>(k + 1) * static_cast<std::size_t>(vocab_size)) {
    throw std::invalid_argument("verify_ngram_drafts: flat_logits too small for (k+1) * vocab_size");
  }

  NgramVerifyResult res;
  const bool greedy = (samp.temperature <= 0.0f || samp.top_k == 1);
  const bool forced = !samp.forced_remaining.empty();
  std::vector<std::pair<std::int32_t, double>> dist;
  std::vector<std::uint32_t> mask_words;
  auto current_mask = [&]() -> std::span<const std::uint32_t> {
    if (samp.logit_masker && samp.logit_masker->is_active() &&
        samp.logit_masker->vocab_size() > 0 && samp.logit_masker->vocab_size() <= vocab_size) {
      const std::size_t words_for_vocab = (static_cast<std::size_t>(vocab_size) + 31u) / 32u;
      mask_words.assign(words_for_vocab, 0u);
      if (samp.logit_masker->fill_mask(mask_words.data(), samp.logit_masker->mask_words())) {
        if (samp.out_masked_steps) ++(*samp.out_masked_steps);
        return std::span<const std::uint32_t>(mask_words);
      }
    }
    return {};
  };

  for (int i = 0; i < k; ++i) {
    const auto row = flat_logits.subspan(static_cast<std::size_t>(i) * static_cast<std::size_t>(vocab_size),
                                         static_cast<std::size_t>(vocab_size));
    const std::int32_t draft_id = draft_tokens[static_cast<std::size_t>(i)];
    const std::span<const std::uint32_t> mspan = current_mask();

    if (forced) {
      if (static_cast<std::size_t>(i) >= samp.forced_remaining.size()) break;
      const std::int32_t ftok = samp.forced_remaining[static_cast<std::size_t>(i)];
      res.emitted[static_cast<std::size_t>(res.count)] = ftok;
      if (samp.want_logprobs) {
        res.logprobs[static_cast<std::size_t>(res.count)] =
            compute_token_logprob(row, ftok, samp.top_logprobs, samp.banned_tokens, mspan);
      }
      ++res.count;
      if (samp.logit_masker) samp.logit_masker->advance(ftok);
      if (ftok == draft_id) {
        ++res.accepted;
        continue;
      }
      res.all_accepted = false;
      return res;
    }

    if (greedy) {
      const std::int32_t target_id =
          detail::sample_filtered_probs(row, vocab_size, 0.0f, 1.0f, 1, samp.banned_tokens, dist, mspan);
      res.emitted[static_cast<std::size_t>(res.count)] = target_id;
      if (samp.want_logprobs) {
        res.logprobs[static_cast<std::size_t>(res.count)] =
            compute_token_logprob(row, target_id, samp.top_logprobs, samp.banned_tokens, mspan);
      }
      ++res.count;
      if (samp.logit_masker) samp.logit_masker->advance(target_id);
      if (target_id == draft_id) {
        ++res.accepted;
        continue;
      }
      res.all_accepted = false;
      return res;
    }

    // Sampled lossless rejection sampling for degenerate point-mass draft q(draft_id) = 1.0:
    // Accept draft_id with probability p(draft_id); otherwise resample from p(v | v != draft_id).
    (void)detail::sample_filtered_probs(row, vocab_size, samp.temperature, samp.top_p, samp.top_k, samp.banned_tokens,
                                        dist, mspan);
    double p_draft = 0.0;
    for (const auto& [id, p] : dist) {
      if (id == draft_id) {
        p_draft = p;
        break;
      }
    }
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    if (u < p_draft) {
      res.emitted[static_cast<std::size_t>(res.count)] = draft_id;
      if (samp.want_logprobs) {
        res.logprobs[static_cast<std::size_t>(res.count)] =
            compute_token_logprob(row, draft_id, samp.top_logprobs, samp.banned_tokens, mspan);
      }
      ++res.count;
      if (samp.logit_masker) samp.logit_masker->advance(draft_id);
      ++res.accepted;
      continue;
    }

    const std::int32_t corr = detail::draw_from_dist(dist, draft_id, rng);
    res.emitted[static_cast<std::size_t>(res.count)] = corr;
    if (samp.want_logprobs) {
      res.logprobs[static_cast<std::size_t>(res.count)] =
          compute_token_logprob(row, corr, samp.top_logprobs, samp.banned_tokens, mspan);
    }
    ++res.count;
    if (samp.logit_masker) samp.logit_masker->advance(corr);
    res.all_accepted = false;
    return res;
  }

  // All `k` drafts accepted: emit exact bonus token from row `k` (if within forced window).
  res.all_accepted = true;
  if (forced && static_cast<std::size_t>(k) >= samp.forced_remaining.size()) {
    return res;
  }
  const auto bonus_row = flat_logits.subspan(static_cast<std::size_t>(k) * static_cast<std::size_t>(vocab_size),
                                             static_cast<std::size_t>(vocab_size));
  const std::span<const std::uint32_t> bonus_mspan = current_mask();
  std::int32_t bonus_id = 0;
  if (forced) {
    bonus_id = samp.forced_remaining[static_cast<std::size_t>(k)];
  } else if (greedy) {
    bonus_id = detail::sample_filtered_probs(bonus_row, vocab_size, 0.0f, 1.0f, 1, samp.banned_tokens, dist, bonus_mspan);
  } else {
    (void)detail::sample_filtered_probs(bonus_row, vocab_size, samp.temperature, samp.top_p, samp.top_k,
                                        samp.banned_tokens, dist, bonus_mspan);
    bonus_id = detail::draw_from_dist(dist, -1, rng);
  }
  res.emitted[static_cast<std::size_t>(res.count)] = bonus_id;
  if (samp.want_logprobs) {
    res.logprobs[static_cast<std::size_t>(res.count)] =
        compute_token_logprob(bonus_row, bonus_id, samp.top_logprobs, samp.banned_tokens, bonus_mspan);
  }
  ++res.count;
  if (samp.logit_masker) samp.logit_masker->advance(bonus_id);
  return res;
}

// Cap scaled elastic-KV suffix tables at 524,288 slots/level (~24 MiB host RAM across 3 levels, zero VRAM)
// so 131K..512K+ prompts retain early-file context without unbounded memory growth.
inline constexpr std::size_t kElasticNgramMaxTableSlots = 524288u;

struct ElasticNgramStepPlan {
  int k = 0;         // number of draft tokens to verify (0 => single width-1 decode step)
  int chosen_m = 1;  // Runtime verify width M >= 1 + k (1 on miss/fallback)
};

// Resolve effective NgramDraftConfig for >131K elastic-arm3 decode: applies per-request policy override,
// Inkling Auto breakeven floor matching dense decode, and power-of-two table scaling up to 524,288 slots.
[[nodiscard]] inline NgramDraftConfig resolve_elastic_ngram_config(
    const NgramDraftConfig& base_cfg, std::optional<NgramDraftPolicy> req_policy, std::size_t prompt_len,
    bool apply_auto_floor = true) {
  NgramDraftConfig cfg = base_cfg;
  if (req_policy.has_value()) {
    cfg.policy = *req_policy;
  }
  if (cfg.policy == NgramDraftPolicy::Auto && apply_auto_floor) {
    cfg.min_accept_rate = std::max(cfg.min_accept_rate, 0.50f);
    cfg.min_ewma_rounds = std::min(cfg.min_ewma_rounds, 3);
    cfg.cooloff_steps = std::max(cfg.cooloff_steps, 64);
  }
  if (cfg.enabled() && prompt_len > cfg.table_slots) {
    std::size_t slots = cfg.table_slots;
    while (slots < prompt_len && slots < kElasticNgramMaxTableSlots) {
      slots <<= 1u;
    }
    cfg.table_slots = std::min(slots, kElasticNgramMaxTableSlots);
  }
  cfg.validate();
  return cfg;
}

// Returns true iff elastic-arm3 speculative suffix drafting should engage for this request.
// ForceOff, /v1/policy disable_ngram_draft, TokenMasker constrained decoding, or absent verify widths
// all preserve the exact 1-token path.
[[nodiscard]] inline bool elastic_ngram_draft_active(const NgramDraftConfig& eff_cfg, bool disable_ngram_draft,
                                                     bool has_logit_masker, bool has_verify_widths) noexcept {
  return eff_cfg.enabled() && !disable_ngram_draft && !has_logit_masker && has_verify_widths;
}

// Choose Runtime verify width M for an elastic-arm3 step bounded by both physical VRAM slots (`phys_room =
// max_ctx - active_len`) and logical context headroom (`logical_room = max_model_len - logical_pos`).
[[nodiscard]] inline ElasticNgramStepPlan select_elastic_ngram_verify_width(
    int proposed_k, int remaining_tokens, int phys_room, int logical_room,
    std::span<const int> verify_widths) noexcept {
  const int step_room = std::min(phys_room, logical_room);
  if (proposed_k <= 0 || remaining_tokens < 2 || step_room < 2 || verify_widths.empty()) {
    return ElasticNgramStepPlan{0, 1};
  }
  int k = std::min({proposed_k, remaining_tokens - 1, step_room - 1, kNgramDraftMaxGamma});
  if (k <= 0) return ElasticNgramStepPlan{0, 1};

  int chosen_m = 0;
  for (int w : verify_widths) {
    if (w >= 1 + k && w <= step_room) {
      if (chosen_m == 0 || w < chosen_m) chosen_m = w;
    }
  }
  if (chosen_m >= 1 + k) {
    return ElasticNgramStepPlan{k, chosen_m};
  }

  int best_w = 0;
  for (int w : verify_widths) {
    if (w >= 2 && w <= step_room && w > best_w) best_w = w;
  }
  if (best_w >= 2) {
    return ElasticNgramStepPlan{std::min(k, best_w - 1), best_w};
  }
  return ElasticNgramStepPlan{0, 1};
}

// Compute the number of verified rows [anchor, d_0, ..., d_{accepted-1}] to commit before rollback.
// Clamped to [1, chosen_m] so Runtime::rollback never receives an out-of-range commit count.
[[nodiscard]] inline int elastic_ngram_commit_count(int accepted, int emitted_this_round, bool ending,
                                                    int chosen_m) noexcept {
  const int raw = ending ? emitted_this_round : (1 + accepted);
  return std::clamp(raw, 1, std::max(1, chosen_m));
}

}  // namespace ingine::model
