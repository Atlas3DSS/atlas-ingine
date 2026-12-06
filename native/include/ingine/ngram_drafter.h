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
//      when rolling acceptance rate drops below breakeven (respecting #1339 / S_27 conservation of
//      verification work), while Policy::ForceOn overrides unconditionally and Policy::ForceOff
//      guarantees 0-ULP bit-exact bypass.
#pragma once

#include "ingine/logprobs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ingine::model {

inline constexpr int kNgramDraftMaxN = 8;
inline constexpr int kNgramDraftMaxGamma = 8;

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
  float accept_rate_ewma = 1.0f;
  bool in_cooloff = false;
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

struct NgramSlot {
  std::uint64_t hash = 0;
  std::uint32_t last_end = 0;  // 1-based end index into token buffer (0 = empty)
  std::uint32_t prev_end = 0;  // 1-based second-most-recent end index for exact same n-gram
};

class NgramLevelTable {
 public:
  static constexpr std::size_t kMaxProbe = 16;

  void init(int n, std::size_t slots) {
    n_ = n;
    mask_ = slots - 1u;
    slots_.assign(slots, NgramSlot{});
  }

  void clear() noexcept {
    std::fill(slots_.begin(), slots_.end(), NgramSlot{});
  }

  void insert(const std::vector<std::int32_t>& buf, std::size_t end_pos) noexcept {
    if (n_ <= 0 || end_pos + 1u < static_cast<std::size_t>(n_) || slots_.empty()) return;
    const std::size_t start = end_pos + 1u - static_cast<std::size_t>(n_);
    const std::int32_t* key = buf.data() + start;
    const std::uint64_t h = hash_ngram_slice(key, n_);
    const std::uint32_t encoded = static_cast<std::uint32_t>(end_pos + 1u);

    std::size_t idx = static_cast<std::size_t>(h) & mask_;
    std::size_t evict_idx = idx;
    std::uint32_t oldest = std::numeric_limits<std::uint32_t>::max();

    for (std::size_t p = 0; p < kMaxProbe; ++p) {
      NgramSlot& s = slots_[idx];
      if (s.hash == 0ULL) {
        s.hash = h;
        s.last_end = encoded;
        s.prev_end = 0u;
        return;
      }
      if (s.hash == h && exact_match(buf, s.last_end - 1u, key)) {
        if (s.last_end != encoded) {
          s.prev_end = s.last_end;
          s.last_end = encoded;
        }
        return;
      }
      if (s.last_end < oldest) {
        oldest = s.last_end;
        evict_idx = idx;
      }
      idx = (idx + 1u) & mask_;
    }

    // Bounded O(1) eviction of the oldest slot in the probe window.
    NgramSlot& victim = slots_[evict_idx];
    victim.hash = h;
    victim.last_end = encoded;
    victim.prev_end = 0u;
  }

  // Returns a strictly-earlier 0-based `end_pos < cur_end` whose trailing n tokens match `query`,
  // or `std::nullopt` (represented as `npos`) if no verified match exists.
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

  // Finds most recent match inside a separate read-only corpus buffer that has at least 1 following token.
  [[nodiscard]] std::size_t find_corpus(const std::vector<std::int32_t>& corpus_buf,
                                        const std::int32_t* query) const noexcept {
    if (n_ <= 0 || slots_.empty() || corpus_buf.size() <= static_cast<std::size_t>(n_)) return kNoMatch;
    const std::uint64_t h = hash_ngram_slice(query, n_);
    std::size_t idx = static_cast<std::size_t>(h) & mask_;
    const std::size_t max_valid_end = corpus_buf.size() - 2u;  // must have at least 1 continuation token
    for (std::size_t p = 0; p < kMaxProbe; ++p) {
      const NgramSlot& s = slots_[idx];
      if (s.hash == 0ULL) return kNoMatch;
      if (s.hash == h) {
        if (s.last_end > 0u) {
          const std::size_t pos = static_cast<std::size_t>(s.last_end - 1u);
          if (pos <= max_valid_end && exact_match(corpus_buf, pos, query)) return pos;
        }
        if (s.prev_end > 0u) {
          const std::size_t pos = static_cast<std::size_t>(s.prev_end - 1u);
          if (pos <= max_valid_end && exact_match(corpus_buf, pos, query)) return pos;
        }
      }
      idx = (idx + 1u) & mask_;
    }
    return kNoMatch;
  }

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

  int n_ = 0;
  std::size_t mask_ = 0;
  std::vector<NgramSlot> slots_;
};

}  // namespace detail

// Optional read-only domain/repo token-ID ring keyed strictly by tokenizer_sha256 (fail-closed on mismatch).
class NgramCorpusRing {
 public:
  NgramCorpusRing(std::string tokenizer_sha256, std::span<const std::int32_t> tokens, int min_n = 3, int max_n = 5,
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
  }

  [[nodiscard]] const std::string& tokenizer_sha256() const noexcept { return tokenizer_sha256_; }
  [[nodiscard]] bool matches_tokenizer(std::string_view expected_sha256) const noexcept {
    return !expected_sha256.empty() && tokenizer_sha256_ == expected_sha256;
  }

  [[nodiscard]] int propose(std::span<const std::int32_t> context, int min_n, int max_n, int max_drafts,
                            std::span<std::int32_t> out_drafts, std::string_view expected_tokenizer_sha256) const noexcept {
    if (!matches_tokenizer(expected_tokenizer_sha256)) return 0;
    const int eff_min = std::max(min_n, min_n_);
    const int eff_max = std::min(max_n, max_n_);
    const int cap = std::min(max_drafts, static_cast<int>(out_drafts.size()));
    if (cap <= 0 || eff_min > eff_max) return 0;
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
      const std::size_t match_end = tbl.find_corpus(tokens_, q);
      if (match_end != detail::NgramLevelTable::kNoMatch) {
        const std::size_t avail = tokens_.size() - (match_end + 1u);
        const int take = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(cap), avail));
        int emitted = 0;
        for (int i = 0; i < take; ++i) {
          const std::int32_t cand = tokens_[match_end + 1u + static_cast<std::size_t>(i)];
          if (cand < 0) break;
          out_drafts[static_cast<std::size_t>(emitted++)] = cand;
        }
        if (emitted > 0) return emitted;
      }
    }
    return 0;
  }

 private:
  std::string tokenizer_sha256_;
  int min_n_ = 3;
  int max_n_ = 5;
  std::vector<std::int32_t> tokens_;
  std::vector<detail::NgramLevelTable> levels_;
};

// Per-request O(1) lossless suffix-match n-gram drafter.
class SuffixNgramDrafter {
 public:
  explicit SuffixNgramDrafter(NgramDraftConfig cfg = {}, std::shared_ptr<const NgramCorpusRing> corpus = nullptr,
                              std::string tokenizer_sha256 = {})
      : cfg_(cfg), corpus_(std::move(corpus)), tokenizer_sha256_(std::move(tokenizer_sha256)) {
    cfg_.validate();
    if (cfg_.enabled()) {
      levels_.resize(static_cast<std::size_t>(cfg_.max_n - cfg_.min_n + 1));
      for (int n = cfg_.min_n; n <= cfg_.max_n; ++n) {
        levels_[static_cast<std::size_t>(n - cfg_.min_n)].init(n, cfg_.table_slots);
      }
    }
  }

  void reset() noexcept {
    tokens_.clear();
    for (auto& lvl : levels_) lvl.clear();
    telemetry_ = NgramDraftTelemetry{};
    ewma_rounds_ = 0;
    cooloff_remaining_ = 0;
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
  // Returns 0 on ForceOff, Auto cooloff, concurrency bypass, or suffix miss (ZERO wasted verify work).
  [[nodiscard]] int propose(int max_drafts, std::span<std::int32_t> out_drafts,
                            int active_concurrency = 1) noexcept {
    if (!cfg_.enabled()) return 0;
    const int cap = std::min({cfg_.gamma, max_drafts, static_cast<int>(out_drafts.size())});
    if (cap <= 0 || tokens_.empty()) return 0;

    ++telemetry_.queries;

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
    }
    telemetry_.in_cooloff = false;

    const std::size_t cur_end = tokens_.size() - 1u;
    for (int n = cfg_.max_n; n >= cfg_.min_n; --n) {
      if (tokens_.size() < static_cast<std::size_t>(n)) continue;
      const std::int32_t* q = tokens_.data() + (tokens_.size() - static_cast<std::size_t>(n));
      const auto& tbl = levels_[static_cast<std::size_t>(n - cfg_.min_n)];
      const std::size_t match_end = tbl.find_earlier(tokens_, q, cur_end);
      if (match_end != detail::NgramLevelTable::kNoMatch) {
        const std::size_t avail = cur_end - match_end;  // strictly >= 1 since match_end < cur_end
        const int take = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(cap), avail));
        for (int i = 0; i < take; ++i) {
          out_drafts[static_cast<std::size_t>(i)] = tokens_[match_end + 1u + static_cast<std::size_t>(i)];
        }
        ++telemetry_.hits;
        telemetry_.proposed_tokens += static_cast<std::uint64_t>(take);
        return take;
      }
    }

    if (corpus_) {
      const int k = corpus_->propose(tokens_, cfg_.min_n, cfg_.max_n, cap, out_drafts, tokenizer_sha256_);
      if (k > 0) {
        ++telemetry_.hits;
        telemetry_.proposed_tokens += static_cast<std::uint64_t>(k);
        return k;
      }
    }

    ++telemetry_.misses;
    return 0;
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
    for (int n = cfg_.min_n; n <= cfg_.max_n; ++n) {
      if (pos + 1u >= static_cast<std::size_t>(n)) {
        levels_[static_cast<std::size_t>(n - cfg_.min_n)].insert(tokens_, pos);
      }
    }
  }

  NgramDraftConfig cfg_;
  std::shared_ptr<const NgramCorpusRing> corpus_;
  std::string tokenizer_sha256_;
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
                                          std::vector<std::pair<std::int32_t, double>>& out_dist) {
  out_dist.clear();
  if (temperature <= 0.0f || top_k == 1) {
    float best_v = -std::numeric_limits<float>::infinity();
    std::int32_t best_id = 0;
    bool found = false;
    for (int i = 0; i < vocab_size; ++i) {
      if (is_token_banned_or_masked(i, banned_tokens, nullptr, 0)) continue;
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
    if (is_token_banned_or_masked(i, banned_tokens, nullptr, 0)) continue;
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

  for (int i = 0; i < k; ++i) {
    const auto row = flat_logits.subspan(static_cast<std::size_t>(i) * static_cast<std::size_t>(vocab_size),
                                         static_cast<std::size_t>(vocab_size));
    const std::int32_t draft_id = draft_tokens[static_cast<std::size_t>(i)];

    if (forced) {
      if (static_cast<std::size_t>(i) >= samp.forced_remaining.size()) break;
      const std::int32_t ftok = samp.forced_remaining[static_cast<std::size_t>(i)];
      res.emitted[static_cast<std::size_t>(res.count)] = ftok;
      if (samp.want_logprobs) {
        res.logprobs[static_cast<std::size_t>(res.count)] =
            compute_token_logprob(row, ftok, samp.top_logprobs, samp.banned_tokens);
      }
      ++res.count;
      if (ftok == draft_id) {
        ++res.accepted;
        continue;
      }
      res.all_accepted = false;
      return res;
    }

    if (greedy) {
      const std::int32_t target_id =
          detail::sample_filtered_probs(row, vocab_size, 0.0f, 1.0f, 1, samp.banned_tokens, dist);
      res.emitted[static_cast<std::size_t>(res.count)] = target_id;
      if (samp.want_logprobs) {
        res.logprobs[static_cast<std::size_t>(res.count)] =
            compute_token_logprob(row, target_id, samp.top_logprobs, samp.banned_tokens);
      }
      ++res.count;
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
                                        dist);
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
            compute_token_logprob(row, draft_id, samp.top_logprobs, samp.banned_tokens);
      }
      ++res.count;
      ++res.accepted;
      continue;
    }

    const std::int32_t corr = detail::draw_from_dist(dist, draft_id, rng);
    res.emitted[static_cast<std::size_t>(res.count)] = corr;
    if (samp.want_logprobs) {
      res.logprobs[static_cast<std::size_t>(res.count)] =
          compute_token_logprob(row, corr, samp.top_logprobs, samp.banned_tokens);
    }
    ++res.count;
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
  std::int32_t bonus_id = 0;
  if (forced) {
    bonus_id = samp.forced_remaining[static_cast<std::size_t>(k)];
  } else if (greedy) {
    bonus_id = detail::sample_filtered_probs(bonus_row, vocab_size, 0.0f, 1.0f, 1, samp.banned_tokens, dist);
  } else {
    (void)detail::sample_filtered_probs(bonus_row, vocab_size, samp.temperature, samp.top_p, samp.top_k,
                                        samp.banned_tokens, dist);
    bonus_id = detail::draw_from_dist(dist, -1, rng);
  }
  res.emitted[static_cast<std::size_t>(res.count)] = bonus_id;
  if (samp.want_logprobs) {
    res.logprobs[static_cast<std::size_t>(res.count)] =
        compute_token_logprob(bonus_row, bonus_id, samp.top_logprobs, samp.banned_tokens);
  }
  ++res.count;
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
