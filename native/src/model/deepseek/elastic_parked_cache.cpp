#include "model/deepseek/elastic_parked_cache.h"

#include <algorithm>
#include <limits>

namespace ingine::model::deepseek {

std::size_t DeepSeekParkedEntry::compute_bytes() const noexcept {
  std::size_t total = tokens.size() * sizeof(std::int32_t) + token_mask.size() * sizeof(std::uint8_t);
  for (const auto& lk : layers) {
    total += lk.bytes();
  }
  return total;
}

int compute_deepseek_park_target(int prompt_len,
                                 int prefill_chunk,
                                 int configured_q_tail,
                                 const char* env_override) noexcept {
  if (prompt_len <= 1) return 0;
  const int q_tail = ingine::model::resolve_elastic_q_tail_tokens(
      configured_q_tail, prompt_len, std::max(1, prefill_chunk), env_override);
  if (q_tail > 0 && prompt_len > q_tail + 1) {
    return prompt_len - q_tail;
  }
  return prompt_len - 1;
}

DeepSeekParkedCache::DeepSeekParkedCache(std::size_t budget_bytes) noexcept
    : budget_bytes_(budget_bytes) {
  stats_.host_budget_bytes = budget_bytes_;
}

void DeepSeekParkedCache::reset_budget(std::size_t budget_bytes) noexcept {
  clear();
  budget_bytes_ = budget_bytes;
  stats_ = ingine::model::PrefixCacheStats{};
  stats_.host_budget_bytes = budget_bytes_;
}

void DeepSeekParkedCache::clear() noexcept {
  entries_.clear();
  used_bytes_ = 0;
  stats_.host_used_bytes = 0;
  stats_.host_entries = 0;
  stats_.root_entries = 0;
}

ingine::model::PrefixCacheStats DeepSeekParkedCache::stats() const noexcept {
  return stats_;
}

const DeepSeekParkedEntry* DeepSeekParkedCache::find_longest_prefix(
    const ingine::model::BackendStateIdentity& req_identity,
    std::span<const std::int32_t> prompt_ids,
    std::span<const std::uint8_t> prompt_mask,
    std::size_t max_prefix_len) noexcept {
  if (budget_bytes_ == 0 || entries_.empty() || prompt_ids.empty() || max_prefix_len == 0) {
    return nullptr;
  }
  const std::size_t cap = std::min(max_prefix_len, prompt_ids.size());
  const bool has_query_mask = !prompt_mask.empty();
  if (has_query_mask && prompt_mask.size() != prompt_ids.size()) {
    return nullptr;
  }

  std::size_t best_idx = std::numeric_limits<std::size_t>::max();
  std::size_t best_len = 0;
  std::uint64_t best_tick = 0;

  for (std::size_t i = 0; i < entries_.size(); ++i) {
    const auto& e = entries_[i];
    if (!req_identity.is_reusable_with(e.identity)) continue;
    const std::size_t elen = e.tokens.size();
    if (elen == 0 || elen > cap) continue;
    if (elen < best_len) continue;
    if (elen == best_len && e.last_used_tick <= best_tick) continue;
    if (!std::equal(e.tokens.begin(), e.tokens.end(), prompt_ids.begin())) continue;
    if (has_query_mask) {
      if (e.token_mask.size() != elen) continue;
      if (!std::equal(e.token_mask.begin(), e.token_mask.end(), prompt_mask.begin())) continue;
    } else if (!e.token_mask.empty()) {
      const bool all_ones = std::all_of(e.token_mask.begin(), e.token_mask.end(),
                                        [](std::uint8_t v) { return v == 1U; });
      if (!all_ones) continue;
    }
    best_idx = i;
    best_len = elen;
    best_tick = e.last_used_tick;
  }

  if (best_idx == std::numeric_limits<std::size_t>::max()) return nullptr;
  entries_[best_idx].last_used_tick = ++clock_;
  return &entries_[best_idx];
}

bool DeepSeekParkedCache::insert(DeepSeekParkedEntry entry) {
  if (budget_bytes_ == 0 || !entry.identity.is_reusable_with(entry.identity)) return false;
  if (entry.tokens.empty()) return false;
  if (entry.token_mask.empty()) {
    entry.token_mask.assign(entry.tokens.size(), 1U);
  } else if (entry.token_mask.size() != entry.tokens.size()) {
    return false;
  }
  if (entry.bytes == 0) {
    entry.bytes = entry.compute_bytes();
  }
  if (entry.bytes == 0 || entry.bytes > budget_bytes_) return false;

  // Deduplicate exact (identity, tokens, token_mask).
  for (auto& existing : entries_) {
    if (existing.identity == entry.identity &&
        existing.tokens.size() == entry.tokens.size() &&
        existing.tokens == entry.tokens &&
        existing.token_mask == entry.token_mask) {
      existing.last_used_tick = ++clock_;
      if (entry.is_root_prefix && !existing.is_root_prefix) {
        existing.is_root_prefix = true;
        ++stats_.root_entries;
      }
      return true;
    }
  }

  // Evict LRU non-root entries first, then LRU root entries if strictly needed.
  while (!entries_.empty() && used_bytes_ + entry.bytes > budget_bytes_) {
    std::size_t victim_idx = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].is_root_prefix) continue;
      if (victim_idx == std::numeric_limits<std::size_t>::max() ||
          entries_[i].last_used_tick < entries_[victim_idx].last_used_tick) {
        victim_idx = i;
      }
    }
    if (victim_idx == std::numeric_limits<std::size_t>::max()) {
      for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (victim_idx == std::numeric_limits<std::size_t>::max() ||
            entries_[i].last_used_tick < entries_[victim_idx].last_used_tick) {
          victim_idx = i;
        }
      }
    }
    const auto& v = entries_[victim_idx];
    used_bytes_ -= v.bytes;
    if (v.is_root_prefix && stats_.root_entries > 0) --stats_.root_entries;
    entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(victim_idx));
    ++stats_.host_evictions;
  }

  if (used_bytes_ + entry.bytes > budget_bytes_) return false;

  entry.last_used_tick = ++clock_;
  used_bytes_ += entry.bytes;
  if (entry.is_root_prefix) ++stats_.root_entries;
  stats_.d2h_park_bytes += entry.bytes;
  entries_.push_back(std::move(entry));
  stats_.host_used_bytes = used_bytes_;
  stats_.host_peak_bytes = std::max(stats_.host_peak_bytes, used_bytes_);
  stats_.host_entries = entries_.size();
  return true;
}

void DeepSeekParkedCache::record_h2d_restore(std::size_t bytes) noexcept {
  stats_.h2d_restore_bytes += bytes;
}

}  // namespace ingine::model::deepseek
