#include "backends/qwen38/qwen38_parked_cache.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace ingine::backends::qwen38 {

namespace {

bool prefix_matches_opt_mask(std::span<const std::int32_t> cached_ids, std::span<const std::uint8_t> cached_mask,
                             std::span<const std::int32_t> prompt_ids, std::span<const std::uint8_t> prompt_mask,
                             std::size_t prefix_len) noexcept {
  if (cached_mask.empty() && prompt_mask.empty()) {
    return ingine::model::prefix_matches_exact(cached_ids, prompt_ids, prefix_len);
  }
  if (cached_mask.empty() != prompt_mask.empty()) return false;
  return ingine::model::prefix_matches_exact_with_mask(cached_ids, cached_mask, prompt_ids, prompt_mask, prefix_len);
}

}  // namespace

Qwen38ParkedAllocator make_cpu_parked_allocator() {
  Qwen38ParkedAllocator a;
  a.alloc_vram = [](std::size_t bytes) -> void* { return bytes > 0 ? std::malloc(bytes) : nullptr; };
  a.free_vram = [](void* p) { std::free(p); };
  a.alloc_host = [](std::size_t bytes) -> void* { return bytes > 0 ? std::malloc(bytes) : nullptr; };
  a.free_host = [](void* p) { std::free(p); };
  a.copy_vram_to_host = [](void* dst, const void* src, std::size_t bytes) -> bool {
    if (!dst || !src) return false;
    if (bytes > 0) std::memcpy(dst, src, bytes);
    return true;
  };
  return a;
}

Qwen38ParkedCache::Qwen38ParkedCache(std::size_t vram_budget_bytes, std::size_t host_budget_bytes,
                                     Qwen38ParkedAllocator alloc)
    : vram_budget_bytes_(vram_budget_bytes), host_budget_bytes_(host_budget_bytes), alloc_(std::move(alloc)) {
  stats_.vram_budget_bytes = vram_budget_bytes_;
  stats_.host_budget_bytes = host_budget_bytes_;
}

Qwen38ParkedCache::~Qwen38ParkedCache() { clear(); }

void Qwen38ParkedCache::free_entry_buffer(Qwen38ParkedEntry& e) noexcept {
  if (!e.payload.ptr) return;
  if (e.in_vram) {
    if (alloc_.free_vram) alloc_.free_vram(e.payload.ptr);
  } else {
    if (alloc_.free_host) alloc_.free_host(e.payload.ptr);
  }
  e.payload.ptr = nullptr;
}

void Qwen38ParkedCache::refresh_counts() noexcept {
  stats_.vram_entries = vram_entries_.size();
  stats_.host_entries = host_entries_.size();
  std::uint64_t roots = 0;
  for (const auto& e : vram_entries_) {
    if (e.is_root_prefix) ++roots;
  }
  for (const auto& e : host_entries_) {
    if (e.is_root_prefix) ++roots;
  }
  stats_.root_entries = roots;
  stats_.vram_peak_bytes = std::max(stats_.vram_peak_bytes, stats_.vram_used_bytes);
  stats_.host_peak_bytes = std::max(stats_.host_peak_bytes, stats_.host_used_bytes);
}

std::list<Qwen38ParkedEntry>::iterator Qwen38ParkedCache::pick_lru_victim(
    std::list<Qwen38ParkedEntry>& tier) noexcept {
  auto victim = tier.end();
  // Prefer evicting non-root entries first so shared system+tools root prefixes remain warm.
  for (auto it = tier.begin(); it != tier.end(); ++it) {
    if (it->is_root_prefix) continue;
    if (victim == tier.end() || it->last_use_seq < victim->last_use_seq) victim = it;
  }
  if (victim != tier.end()) return victim;
  for (auto it = tier.begin(); it != tier.end(); ++it) {
    if (victim == tier.end() || it->last_use_seq < victim->last_use_seq) victim = it;
  }
  return victim;
}

bool Qwen38ParkedCache::evict_one_host(int* evictions_out) {
  if (host_entries_.empty()) return false;
  auto victim = pick_lru_victim(host_entries_);
  if (victim == host_entries_.end()) return false;
  const std::size_t bytes = static_cast<std::size_t>(victim->payload.total_bytes());
  free_entry_buffer(*victim);
  host_entries_.erase(victim);
  stats_.host_used_bytes = (stats_.host_used_bytes >= bytes) ? (stats_.host_used_bytes - bytes) : 0;
  ++stats_.host_evictions;
  if (evictions_out) ++(*evictions_out);
  refresh_counts();
  return true;
}

bool Qwen38ParkedCache::evict_one_vram(bool allow_demote, bool pressure_release, int* evictions_out) {
  if (vram_entries_.empty()) return false;
  auto victim = pick_lru_victim(vram_entries_);
  if (victim == vram_entries_.end()) return false;

  Qwen38ParkedEntry moved = std::move(*victim);
  vram_entries_.erase(victim);
  const std::size_t bytes = static_cast<std::size_t>(moved.payload.total_bytes());
  stats_.vram_used_bytes = (stats_.vram_used_bytes >= bytes) ? (stats_.vram_used_bytes - bytes) : 0;

  bool demoted = false;
  if (allow_demote && host_budget_bytes_ >= bytes && alloc_.alloc_host && alloc_.copy_vram_to_host && bytes > 0) {
    while (stats_.host_used_bytes + bytes > host_budget_bytes_ && !host_entries_.empty()) {
      if (!evict_one_host(evictions_out)) break;
    }
    if (stats_.host_used_bytes + bytes <= host_budget_bytes_) {
      void* host_buf = alloc_.alloc_host(bytes);
      if (host_buf != nullptr) {
        if (alloc_.copy_vram_to_host(host_buf, moved.payload.ptr, bytes)) {
          if (alloc_.free_vram) alloc_.free_vram(moved.payload.ptr);
          moved.payload.ptr = host_buf;
          moved.in_vram = false;
          stats_.d2h_park_bytes += bytes;
          stats_.host_used_bytes += bytes;
          ++stats_.host_demotions;
          host_entries_.push_back(std::move(moved));
          demoted = true;
        } else {
          if (alloc_.free_host) alloc_.free_host(host_buf);
          ++stats_.host_alloc_failures;
        }
      } else {
        ++stats_.host_alloc_failures;
      }
    }
  }

  if (!demoted) {
    free_entry_buffer(moved);
    ++stats_.vram_evictions;
    if (evictions_out) ++(*evictions_out);
  }
  if (pressure_release) ++stats_.vram_pressure_releases;
  refresh_counts();
  return true;
}

bool Qwen38ParkedCache::erase_exact_locked(const ingine::model::BackendStateIdentity& id,
                                           std::span<const std::int32_t> tokens,
                                           std::span<const std::uint8_t> token_mask) noexcept {
  auto matches = [&](const Qwen38ParkedEntry& e) {
    return e.tokens.size() == tokens.size() && e.token_mask.size() == token_mask.size() &&
           e.identity.is_reusable_with(id) &&
           prefix_matches_opt_mask(e.tokens, e.token_mask, tokens, token_mask, tokens.size());
  };
  bool erased = false;
  for (auto it = vram_entries_.begin(); it != vram_entries_.end();) {
    if (matches(*it)) {
      const std::size_t bytes = static_cast<std::size_t>(it->payload.total_bytes());
      free_entry_buffer(*it);
      it = vram_entries_.erase(it);
      stats_.vram_used_bytes = (stats_.vram_used_bytes >= bytes) ? (stats_.vram_used_bytes - bytes) : 0;
      erased = true;
    } else {
      ++it;
    }
  }
  for (auto it = host_entries_.begin(); it != host_entries_.end();) {
    if (matches(*it)) {
      const std::size_t bytes = static_cast<std::size_t>(it->payload.total_bytes());
      free_entry_buffer(*it);
      it = host_entries_.erase(it);
      stats_.host_used_bytes = (stats_.host_used_bytes >= bytes) ? (stats_.host_used_bytes - bytes) : 0;
      erased = true;
    } else {
      ++it;
    }
  }
  if (erased) refresh_counts();
  return erased;
}

bool Qwen38ParkedCache::contains_exact(const ingine::model::BackendStateIdentity& id,
                                       std::span<const std::int32_t> tokens,
                                       std::span<const std::uint8_t> token_mask) const noexcept {
  if (!id.is_reusable_with(id) || tokens.empty()) return false;
  auto matches = [&](const Qwen38ParkedEntry& e) {
    return e.tokens.size() == tokens.size() && e.token_mask.size() == token_mask.size() &&
           e.identity.is_reusable_with(id) &&
           prefix_matches_opt_mask(e.tokens, e.token_mask, tokens, token_mask, tokens.size());
  };
  for (const auto& e : vram_entries_) {
    if (matches(e)) return true;
  }
  for (const auto& e : host_entries_) {
    if (matches(e)) return true;
  }
  return false;
}

Qwen38ParkedLookup Qwen38ParkedCache::find_longest_prefix(const ingine::model::BackendStateIdentity& query_id,
                                                          std::span<const std::int32_t> prompt_ids,
                                                          std::span<const std::uint8_t> token_mask,
                                                          std::size_t min_len) noexcept {
  if (!query_id.is_reusable_with(query_id) || prompt_ids.size() < min_len) {
    return {};
  }

  Qwen38ParkedEntry* best = nullptr;
  bool best_vram = false;

  auto scan = [&](std::list<Qwen38ParkedEntry>& tier, bool is_vram) {
    for (auto& e : tier) {
      if (!e.payload.ptr) continue;
      const std::size_t n = e.tokens.size();
      if (n < min_len || n > prompt_ids.size()) continue;
      if (best != nullptr) {
        if (n < best->tokens.size()) continue;
        if (n == best->tokens.size()) {
          if (best_vram && !is_vram) continue;
          if (best_vram == is_vram && e.last_use_seq <= best->last_use_seq) continue;
        }
      }
      if (!e.identity.is_reusable_with(query_id)) continue;
      if (!prefix_matches_opt_mask(e.tokens, e.token_mask, prompt_ids, token_mask, n)) {
        continue;
      }
      best = &e;
      best_vram = is_vram;
    }
  };

  scan(vram_entries_, true);
  scan(host_entries_, false);
  if (best != nullptr) {
    best->last_use_seq = ++use_seq_;
  }
  return Qwen38ParkedLookup{best, best_vram};
}

void* Qwen38ParkedCache::reserve_vram_buffer(std::size_t bytes, int* evictions_out) {
  if (bytes == 0 || bytes > vram_budget_bytes_ || !alloc_.alloc_vram) return nullptr;
  while (stats_.vram_used_bytes + bytes > vram_budget_bytes_ && !vram_entries_.empty()) {
    if (!evict_one_vram(/*allow_demote=*/true, /*pressure_release=*/false, evictions_out)) break;
  }
  if (stats_.vram_used_bytes + bytes > vram_budget_bytes_) return nullptr;

  void* ptr = alloc_.alloc_vram(bytes);
  while (ptr == nullptr && !vram_entries_.empty()) {
    if (!evict_one_vram(/*allow_demote=*/true, /*pressure_release=*/true, evictions_out)) break;
    ptr = alloc_.alloc_vram(bytes);
  }
  return ptr;
}

void* Qwen38ParkedCache::reserve_host_buffer(std::size_t bytes, int* evictions_out) {
  if (bytes == 0 || bytes > host_budget_bytes_ || !alloc_.alloc_host) return nullptr;
  while (stats_.host_used_bytes + bytes > host_budget_bytes_ && !host_entries_.empty()) {
    if (!evict_one_host(evictions_out)) break;
  }
  if (stats_.host_used_bytes + bytes > host_budget_bytes_) return nullptr;

  void* ptr = alloc_.alloc_host(bytes);
  while (ptr == nullptr && !host_entries_.empty()) {
    if (!evict_one_host(evictions_out)) break;
    ptr = alloc_.alloc_host(bytes);
  }
  if (ptr == nullptr) ++stats_.host_alloc_failures;
  return ptr;
}

void Qwen38ParkedCache::release_uncommitted_buffer(void* ptr, bool is_vram) noexcept {
  if (!ptr) return;
  if (is_vram) {
    if (alloc_.free_vram) alloc_.free_vram(ptr);
  } else {
    if (alloc_.free_host) alloc_.free_host(ptr);
  }
}

bool Qwen38ParkedCache::commit_entry(Qwen38ParkedEntry&& entry, int* evictions_out) {
  const std::size_t bytes = static_cast<std::size_t>(entry.payload.total_bytes());
  if (!entry.payload.ptr || bytes == 0 || entry.tokens.empty() || !entry.identity.is_reusable_with(entry.identity)) {
    free_entry_buffer(entry);
    return false;
  }
  // Remove any prior duplicate of the exact same (identity, tokens, token_mask).
  erase_exact_locked(entry.identity, entry.tokens, entry.token_mask);

  entry.last_use_seq = ++use_seq_;
  if (entry.in_vram) {
    if (bytes > vram_budget_bytes_) {
      free_entry_buffer(entry);
      return false;
    }
    while (stats_.vram_used_bytes + bytes > vram_budget_bytes_ && !vram_entries_.empty()) {
      if (!evict_one_vram(/*allow_demote=*/true, /*pressure_release=*/false, evictions_out)) break;
    }
    if (stats_.vram_used_bytes + bytes > vram_budget_bytes_) {
      free_entry_buffer(entry);
      return false;
    }
    stats_.vram_used_bytes += bytes;
    stats_.d2d_park_bytes += bytes;
    vram_entries_.push_back(std::move(entry));
  } else {
    if (bytes > host_budget_bytes_) {
      free_entry_buffer(entry);
      return false;
    }
    while (stats_.host_used_bytes + bytes > host_budget_bytes_ && !host_entries_.empty()) {
      if (!evict_one_host(evictions_out)) break;
    }
    if (stats_.host_used_bytes + bytes > host_budget_bytes_) {
      free_entry_buffer(entry);
      return false;
    }
    stats_.host_used_bytes += bytes;
    stats_.d2h_park_bytes += bytes;
    host_entries_.push_back(std::move(entry));
  }
  refresh_counts();
  return true;
}

std::size_t Qwen38ParkedCache::evict_vram(std::size_t target_free_bytes, bool allow_demote, bool pressure_release) {
  const std::size_t before = stats_.vram_used_bytes;
  if (vram_entries_.empty()) return 0;
  const bool evict_all = (target_free_bytes == 0);
  while (!vram_entries_.empty() && (evict_all || (before - stats_.vram_used_bytes) < target_free_bytes)) {
    if (!evict_one_vram(allow_demote, pressure_release, nullptr)) break;
  }
  return before - stats_.vram_used_bytes;
}

std::size_t Qwen38ParkedCache::evict_host(std::size_t target_free_bytes) {
  const std::size_t before = stats_.host_used_bytes;
  if (host_entries_.empty()) return 0;
  const bool evict_all = (target_free_bytes == 0);
  while (!host_entries_.empty() && (evict_all || (before - stats_.host_used_bytes) < target_free_bytes)) {
    if (!evict_one_host(nullptr)) break;
  }
  return before - stats_.host_used_bytes;
}

void Qwen38ParkedCache::clear() noexcept {
  for (auto& e : vram_entries_) free_entry_buffer(e);
  vram_entries_.clear();
  for (auto& e : host_entries_) free_entry_buffer(e);
  host_entries_.clear();
  stats_.vram_used_bytes = 0;
  stats_.host_used_bytes = 0;
  refresh_counts();
}

}  // namespace ingine::backends::qwen38
