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
  for (int i = 0; i < 8; ++i) {
    spare_rollback_nodes_.emplace_back();
  }
}

Qwen38ParkedCache::~Qwen38ParkedCache() { clear(); }

void Qwen38ParkedCache::free_entry_payload_throwing(Qwen38ParkedEntry& e) {
  if (e.payload.ptr) {
    if (e.in_vram) {
      if (alloc_.free_vram) alloc_.free_vram(e.payload.ptr);
    } else {
      if (alloc_.free_host) alloc_.free_host(e.payload.ptr);
    }
    e.payload.ptr = nullptr;
  }
}

bool Qwen38ParkedCache::take_or_alloc_spare_node(std::list<Qwen38ParkedEntry>& out) noexcept {
  if (!spare_rollback_nodes_.empty()) {
    out.splice(out.end(), spare_rollback_nodes_, spare_rollback_nodes_.begin());
    return true;
  }
  try {
    out.emplace_back();
    return true;
  } catch (...) {
    return false;
  }
}

void Qwen38ParkedCache::recycle_spare_node_noexcept(std::list<Qwen38ParkedEntry>& node) noexcept {
  if (node.empty()) return;
  node.front() = Qwen38ParkedEntry{};
  if (spare_rollback_nodes_.size() < 32u) {
    spare_rollback_nodes_.splice(spare_rollback_nodes_.end(), node);
  } else {
    node.clear();
  }
}

void Qwen38ParkedCache::charge_quarantine_entry_noexcept(Qwen38ParkedEntry& e, std::size_t bytes,
                                                         bool overflow) noexcept {
  constexpr std::size_t kMaxSz = ~std::size_t{0};
  std::size_t& tier_used = e.in_vram ? stats_.vram_used_bytes : stats_.host_used_bytes;
  std::size_t& overflow_cnt = e.in_vram ? overflow_quarantine_vram_count_ : overflow_quarantine_host_count_;
  if (overflow || bytes > kMaxSz - tier_used) {
    // Unrepresentable or overflowing quarantine size: preserve exact live accounting and block
    // new admissions on this tier until the quarantined entry is drained and freed.
    e.quarantine_bytes = 0;
    e.quarantine_overflow = true;
    ++overflow_cnt;
  } else {
    e.quarantine_bytes = bytes;
    e.quarantine_overflow = false;
    tier_used += bytes;
  }
}

void Qwen38ParkedCache::free_or_retain_staged_noexcept(std::list<Qwen38ParkedEntry>& staged) noexcept {
  if (staged.empty()) return;
  Qwen38ParkedEntry& e = staged.front();
  e.thermal.reset();
  if (!e.payload.ptr) {
    recycle_spare_node_noexcept(staged);
    return;
  }
  auto quarantine_node = [&]() noexcept {
    std::size_t bytes = 0;
    const bool ok = e.payload.total_bytes_checked(bytes);
    if (!ok) {
      e.payload.gdn_conv_bytes = 0;
      e.payload.gdn_rec_bytes = 0;
      e.payload.kv_v_bytes = 0;
      e.payload.kv_k_bytes = 0;
    }
    charge_quarantine_entry_noexcept(e, ok ? bytes : 0u, !ok);
    failed_releases_.splice(failed_releases_.end(), staged);
    refresh_counts();
  };
  if (e.needs_drain) {
    quarantine_node();
    return;
  }
  try {
    free_entry_payload_throwing(e);
    recycle_spare_node_noexcept(staged);
  } catch (...) {
    // Keep failed rollback allocation owned and accounted for future retry via zero-alloc noexcept splice.
    quarantine_node();
  }
}

void Qwen38ParkedCache::retain_failed_raw_noexcept(void* ptr, std::size_t bytes, bool is_vram,
                                                   bool needs_drain) noexcept {
  if (!ptr) return;
  if (spare_rollback_nodes_.empty()) {
    try {
      spare_rollback_nodes_.emplace_back();
    } catch (...) {
      return;
    }
  }
  auto it = spare_rollback_nodes_.begin();
  *it = Qwen38ParkedEntry{};
  it->payload.ptr = ptr;
  it->payload.kv_k_bytes = bytes;
  it->in_vram = is_vram;
  it->needs_drain = needs_drain;
  charge_quarantine_entry_noexcept(*it, bytes, false);
  failed_releases_.splice(failed_releases_.end(), spare_rollback_nodes_, it);
  refresh_counts();
}

bool Qwen38ParkedCache::retry_failed_releases(bool* freed_vram_out) noexcept {
  if (freed_vram_out) *freed_vram_out = false;
  if (failed_releases_.empty()) return false;
  bool freed_any = false;
  bool drain_attempted = false;
  bool drain_ok = false;
  for (auto it = failed_releases_.begin(); it != failed_releases_.end();) {
    if (it->needs_drain) {
      if (!drain_attempted) {
        drain_attempted = true;
        if (!alloc_.drain_stream) {
          drain_ok = false;
        } else {
          try {
            drain_ok = alloc_.drain_stream();
          } catch (...) {
            drain_ok = false;
          }
        }
      }
      if (!drain_ok) {
        ++it;
        continue;
      }
      it->needs_drain = false;
    }
    const std::size_t bytes = it->quarantine_bytes;
    const bool q_overflow = it->quarantine_overflow;
    const bool in_vram = it->in_vram;
    try {
      free_entry_payload_throwing(*it);
    } catch (...) {
      ++it;
      continue;
    }
    auto next = std::next(it);
    if (spare_rollback_nodes_.size() < 32u) {
      *it = Qwen38ParkedEntry{};
      spare_rollback_nodes_.splice(spare_rollback_nodes_.end(), failed_releases_, it);
    } else {
      failed_releases_.erase(it);
    }
    it = next;
    if (in_vram) {
      if (q_overflow) {
        if (overflow_quarantine_vram_count_ > 0) --overflow_quarantine_vram_count_;
      } else {
        stats_.vram_used_bytes = (stats_.vram_used_bytes >= bytes) ? (stats_.vram_used_bytes - bytes) : 0;
      }
      if (freed_vram_out) *freed_vram_out = true;
    } else {
      if (q_overflow) {
        if (overflow_quarantine_host_count_ > 0) --overflow_quarantine_host_count_;
      } else {
        stats_.host_used_bytes = (stats_.host_used_bytes >= bytes) ? (stats_.host_used_bytes - bytes) : 0;
      }
    }
    freed_any = true;
  }
  if (freed_any) refresh_counts();
  return freed_any;
}

void Qwen38ParkedCache::release_thermal_accounting(Qwen38ParkedEntry& e) noexcept {
  if (!e.is_thermal || !e.thermal.has_value()) return;
  const std::uint64_t sb = e.thermal->store_ram_bytes;
  const std::uint64_t cur = thermal_store_used_bytes_.load(std::memory_order_relaxed);
  thermal_store_used_bytes_.store((cur >= sb) ? (cur - sb) : 0, std::memory_order_relaxed);
  e.thermal->store_ram_bytes = 0;
}

void Qwen38ParkedCache::refresh_counts() noexcept {
  stats_.vram_entries = vram_entries_.size();
  stats_.host_entries = host_entries_.size();
  std::uint64_t roots = 0;
  std::size_t thermals = 0;
  for (const auto& e : vram_entries_) {
    if (e.is_root_prefix) ++roots;
    if (e.is_thermal) ++thermals;
  }
  for (const auto& e : host_entries_) {
    if (e.is_root_prefix) ++roots;
    if (e.is_thermal) ++thermals;
  }
  stats_.root_entries = roots;
  thermal_entries_count_ = thermals;
  constexpr std::size_t kMaxSz = ~std::size_t{0};
  const std::size_t total_vram = (stats_.vram_used_bytes > kMaxSz - pending_vram_bytes_)
                                     ? kMaxSz
                                     : (stats_.vram_used_bytes + pending_vram_bytes_);
  vram_used_bytes_atomic_.store(total_vram, std::memory_order_relaxed);
  vram_admission_blocked_atomic_.store(overflow_quarantine_vram_count_ > 0, std::memory_order_relaxed);
  stats_.vram_peak_bytes = std::max(stats_.vram_peak_bytes, stats_.vram_used_bytes);
  stats_.host_peak_bytes = std::max(stats_.host_peak_bytes, stats_.host_used_bytes);
}

namespace {
constexpr std::size_t kMinSupersededPrefixTokens = 256u;

bool is_strict_prefix_of_hint(const Qwen38ParkedEntry& e, const Qwen38PrefixHint* hint) noexcept {
  if (!hint || !hint->id || e.is_root_prefix || e.is_intermediate) return false;
  const std::size_t n = e.tokens.size();
  if (n < kMinSupersededPrefixTokens || n >= hint->tokens.size()) return false;
  if (!e.identity.is_reusable_with(*hint->id)) return false;
  return prefix_matches_opt_mask(e.tokens, e.token_mask, hint->tokens, hint->token_mask, n);
}

// Eviction priority: 0 = superseded ancestor tip, 1 = intermediate fallback stop,
// 2 = active non-root conversation tip, 3 = shared root prefix (evict last).
int entry_eviction_rank(const Qwen38ParkedEntry& e, const Qwen38PrefixHint* hint) noexcept {
  if (e.is_root_prefix) return 3;
  if (!e.is_intermediate && (e.is_superseded || is_strict_prefix_of_hint(e, hint))) return 0;
  if (e.is_intermediate) return 1;
  return 2;
}
}  // namespace

std::list<Qwen38ParkedEntry>::iterator Qwen38ParkedCache::pick_lru_victim(
    std::list<Qwen38ParkedEntry>& tier, const Qwen38PrefixHint* hint,
    const Qwen38ParkedEntry* exclude_entry) noexcept {
  auto victim = tier.end();
  int best_rank = 4;
  for (auto it = tier.begin(); it != tier.end(); ++it) {
    if (&(*it) == exclude_entry) continue;
    const int rk = entry_eviction_rank(*it, hint);
    if (victim == tier.end() || rk < best_rank || (rk == best_rank && it->last_use_seq < victim->last_use_seq)) {
      victim = it;
      best_rank = rk;
    }
  }
  return victim;
}

bool Qwen38ParkedCache::evict_one_host(int* evictions_out, const Qwen38PrefixHint* hint,
                                       const Qwen38ParkedEntry* exclude_entry) {
  struct RefreshGuard {
    Qwen38ParkedCache* self;
    ~RefreshGuard() { self->refresh_counts(); }
  } refresh_guard{this};
  if (host_entries_.empty()) return false;
  auto victim = pick_lru_victim(host_entries_, hint, exclude_entry);
  if (victim == host_entries_.end()) return false;
  const std::size_t bytes = static_cast<std::size_t>(victim->payload.total_bytes());
  free_entry_payload_throwing(*victim);
  release_thermal_accounting(*victim);
  victim->thermal.reset();
  host_entries_.erase(victim);
  stats_.host_used_bytes = (stats_.host_used_bytes >= bytes) ? (stats_.host_used_bytes - bytes) : 0;
  ++stats_.host_evictions;
  if (evictions_out) ++(*evictions_out);
  return true;
}

bool Qwen38ParkedCache::evict_one_vram(bool allow_demote, bool pressure_release, int* evictions_out,
                                       const Qwen38PrefixHint* hint, bool allow_host_evict_for_demote,
                                       const Qwen38ParkedEntry* exclude_entry) {
  struct RefreshGuard {
    Qwen38ParkedCache* self;
    ~RefreshGuard() { self->refresh_counts(); }
  } refresh_guard{this};
  if (vram_entries_.empty()) return false;
  auto victim = pick_lru_victim(vram_entries_, hint, exclude_entry);
  if (victim == vram_entries_.end()) return false;

  const std::size_t bytes = static_cast<std::size_t>(victim->payload.total_bytes());
  const bool victim_superseded =
      !victim->is_root_prefix && !victim->is_intermediate &&
      (victim->is_superseded || is_strict_prefix_of_hint(*victim, hint));
  bool demoted = false;

  // Verify before allocating/copying that eligible (non-excluded) Host entries can bring
  // host_used_bytes back within host_budget_bytes_ after demoting `victim`.
  std::size_t evictable_host_bytes = 0;
  if (allow_host_evict_for_demote) {
    for (const auto& e : host_entries_) {
      if (&e == exclude_entry) continue;
      evictable_host_bytes += static_cast<std::size_t>(e.payload.total_bytes());
    }
  }
  const std::size_t non_evictable_host_used =
      (stats_.host_used_bytes >= evictable_host_bytes) ? (stats_.host_used_bytes - evictable_host_bytes) : 0u;
  auto sum3_exceeds = [](std::size_t a, std::size_t b, std::size_t c, std::size_t budget) noexcept -> bool {
    if (a > budget) return true;
    const std::size_t r1 = budget - a;
    if (b > r1) return true;
    return c > (r1 - b);
  };
  const bool host_can_fit =
      (overflow_quarantine_host_count_ == 0) && (host_budget_bytes_ >= bytes) &&
      (allow_host_evict_for_demote ? !sum3_exceeds(non_evictable_host_used, pending_host_bytes_, bytes, host_budget_bytes_)
                                   : !sum3_exceeds(stats_.host_used_bytes, pending_host_bytes_, bytes, host_budget_bytes_));
  if (allow_demote && !victim_superseded && host_can_fit && alloc_.alloc_host && alloc_.copy_vram_to_host &&
      bytes > 0) {
    // Claim a dedicated rollback node BEFORE host allocation so even a throwing Host free_host keeps ownership.
    std::list<Qwen38ParkedEntry> host_rollback_node;
    const bool have_rollback_node = take_or_alloc_spare_node(host_rollback_node);
    const bool need_host_staging = sum3_exceeds(stats_.host_used_bytes, pending_host_bytes_, bytes, host_budget_bytes_);
    void* host_buf = nullptr;
    if (have_rollback_node) {
      if (need_host_staging && alloc_.alloc_host_staging) {
        host_buf = alloc_.alloc_host_staging(bytes);
      } else {
        host_buf = alloc_.alloc_host(bytes);
      }
    }
    if (host_buf == nullptr) {
      recycle_spare_node_noexcept(host_rollback_node);
    }
    if (host_buf != nullptr) {
      struct HostBufGuard {
        Qwen38ParkedCache* self = nullptr;
        std::list<Qwen38ParkedEntry>* rollback_node = nullptr;
        void* ptr = nullptr;
        std::size_t bytes = 0;
        void release() noexcept { ptr = nullptr; }
        ~HostBufGuard() {
          if (ptr && self && rollback_node && !rollback_node->empty()) {
            auto& rec = rollback_node->front();
            rec.payload.ptr = ptr;
            rec.payload.kv_k_bytes = bytes;
            rec.in_vram = false;
            self->free_or_retain_staged_noexcept(*rollback_node);
          }
        }
      } hguard{this, &host_rollback_node, host_buf, bytes};
      if (alloc_.copy_vram_to_host(host_buf, victim->payload.ptr, bytes)) {
        void* old_vram = victim->payload.ptr;
        if (alloc_.free_vram) alloc_.free_vram(old_vram);
        victim->payload.ptr = host_buf;
        victim->in_vram = false;
        hguard.release();
        if (!host_rollback_node.empty() && spare_rollback_nodes_.size() < 32u) {
          host_rollback_node.front() = Qwen38ParkedEntry{};
          spare_rollback_nodes_.splice(spare_rollback_nodes_.end(), host_rollback_node);
        }
        // List splice is noexcept and zero-allocation: victim never loses ownership during demotion.
        // Keep incoming `bytes` separate from `stats_.host_used_bytes` until Host trimming succeeds so
        // near-SIZE_MAX usage never wraps before the budget check or during exception unwind.
        auto demoted_it = victim;
        const Qwen38ParkedEntry* demoted_ptr = &(*demoted_it);
        host_entries_.splice(host_entries_.end(), vram_entries_, demoted_it);
        stats_.vram_used_bytes = (stats_.vram_used_bytes >= bytes) ? (stats_.vram_used_bytes - bytes) : 0;
        stats_.d2h_park_bytes += bytes;
        ++stats_.host_demotions;
        if (pressure_release) ++stats_.vram_pressure_releases;
        demoted = true;
        auto unwind_demoted = [&]() noexcept {
          std::list<Qwen38ParkedEntry> unwind;
          unwind.splice(unwind.end(), host_entries_, demoted_it);
          release_thermal_accounting(unwind.front());
          if (stats_.host_demotions > 0) --stats_.host_demotions;
          ++stats_.vram_evictions;
          if (evictions_out) ++(*evictions_out);
          free_or_retain_staged_noexcept(unwind);
        };
        try {
          while (sum3_exceeds(stats_.host_used_bytes, pending_host_bytes_, bytes, host_budget_bytes_)) {
            auto hv = host_entries_.end();
            int best_rk = 4;
            for (auto it = host_entries_.begin(); it != host_entries_.end(); ++it) {
              if (&(*it) == demoted_ptr || &(*it) == exclude_entry) continue;
              const int rk = entry_eviction_rank(*it, hint);
              if (hv == host_entries_.end() || rk < best_rk || (rk == best_rk && it->last_use_seq < hv->last_use_seq)) {
                hv = it;
                best_rk = rk;
              }
            }
            if (hv == host_entries_.end()) break;
            const std::size_t hbytes = static_cast<std::size_t>(hv->payload.total_bytes());
            free_entry_payload_throwing(*hv);
            release_thermal_accounting(*hv);
            hv->thermal.reset();
            host_entries_.erase(hv);
            stats_.host_used_bytes = (stats_.host_used_bytes >= hbytes) ? (stats_.host_used_bytes - hbytes) : 0;
            ++stats_.host_evictions;
            if (evictions_out) ++(*evictions_out);
            refresh_counts();
          }
        } catch (...) {
          if (overflow_quarantine_host_count_ > 0 ||
              sum3_exceeds(stats_.host_used_bytes, pending_host_bytes_, bytes, host_budget_bytes_)) {
            unwind_demoted();
          } else {
            stats_.host_used_bytes += bytes;
            refresh_counts();
          }
          throw;
        }
        if (overflow_quarantine_host_count_ > 0 ||
            sum3_exceeds(stats_.host_used_bytes, pending_host_bytes_, bytes, host_budget_bytes_)) {
          unwind_demoted();
        } else {
          stats_.host_used_bytes += bytes;
          refresh_counts();
        }
      } else {
        ++stats_.host_alloc_failures;
      }
    } else {
      ++stats_.host_alloc_failures;
    }
  }

  if (!demoted) {
    free_entry_payload_throwing(*victim);
    release_thermal_accounting(*victim);
    victim->thermal.reset();
    vram_entries_.erase(victim);
    stats_.vram_used_bytes = (stats_.vram_used_bytes >= bytes) ? (stats_.vram_used_bytes - bytes) : 0;
    ++stats_.vram_evictions;
    if (pressure_release) ++stats_.vram_pressure_releases;
    if (evictions_out) ++(*evictions_out);
  }
  return true;
}

bool Qwen38ParkedCache::erase_exact_throwing(const ingine::model::BackendStateIdentity& id,
                                             std::span<const std::int32_t> tokens,
                                             std::span<const std::uint8_t> token_mask, bool is_thermal) {
  struct RefreshGuard {
    Qwen38ParkedCache* self;
    ~RefreshGuard() { self->refresh_counts(); }
  } refresh_guard{this};
  auto matches = [&](const Qwen38ParkedEntry& e) {
    return e.is_thermal == is_thermal && e.tokens.size() == tokens.size() && e.token_mask.size() == token_mask.size() &&
           e.identity.is_reusable_with(id) &&
           prefix_matches_opt_mask(e.tokens, e.token_mask, tokens, token_mask, tokens.size());
  };
  bool erased = false;
  for (auto it = vram_entries_.begin(); it != vram_entries_.end();) {
    if (matches(*it)) {
      const std::size_t bytes = static_cast<std::size_t>(it->payload.total_bytes());
      free_entry_payload_throwing(*it);
      release_thermal_accounting(*it);
      it->thermal.reset();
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
      free_entry_payload_throwing(*it);
      release_thermal_accounting(*it);
      it->thermal.reset();
      it = host_entries_.erase(it);
      stats_.host_used_bytes = (stats_.host_used_bytes >= bytes) ? (stats_.host_used_bytes - bytes) : 0;
      erased = true;
    } else {
      ++it;
    }
  }
  return erased;
}

const Qwen38ParkedEntry* Qwen38ParkedCache::find_exact_entry(const ingine::model::BackendStateIdentity& id,
                                                             std::span<const std::int32_t> tokens,
                                                             std::span<const std::uint8_t> token_mask,
                                                             bool is_thermal) const noexcept {
  if (!id.is_reusable_with(id) || tokens.empty()) return nullptr;
  auto matches = [&](const Qwen38ParkedEntry& e) {
    return e.is_thermal == is_thermal && e.tokens.size() == tokens.size() && e.token_mask.size() == token_mask.size() &&
           e.identity.is_reusable_with(id) &&
           prefix_matches_opt_mask(e.tokens, e.token_mask, tokens, token_mask, tokens.size());
  };
  for (const auto& e : vram_entries_) {
    if (matches(e)) return &e;
  }
  for (const auto& e : host_entries_) {
    if (matches(e)) return &e;
  }
  return nullptr;
}

bool Qwen38ParkedCache::contains_exact(const ingine::model::BackendStateIdentity& id,
                                       std::span<const std::int32_t> tokens,
                                       std::span<const std::uint8_t> token_mask) const noexcept {
  return find_exact_entry(id, tokens, token_mask, /*is_thermal=*/false) != nullptr;
}

bool Qwen38ParkedCache::upgrade_exact_metadata(const ingine::model::BackendStateIdentity& id,
                                               std::span<const std::int32_t> tokens,
                                               std::span<const std::uint8_t> token_mask, bool is_root_prefix,
                                               bool is_intermediate, int tip_logits_pos,
                                               std::span<const float> tip_logits, bool supersede_ancestors) {
  if (!id.is_reusable_with(id) || tokens.empty()) return false;
  auto matches = [&](const Qwen38ParkedEntry& e) {
    return !e.is_thermal && e.tokens.size() == tokens.size() && e.token_mask.size() == token_mask.size() &&
           e.identity.is_reusable_with(id) &&
           prefix_matches_opt_mask(e.tokens, e.token_mask, tokens, token_mask, tokens.size());
  };
  auto upgrade_tier = [&](std::list<Qwen38ParkedEntry>& tier) -> bool {
    for (auto& e : tier) {
      if (!matches(e)) continue;
      const bool need_logits =
          !tip_logits.empty() && tip_logits_pos == static_cast<int>(tokens.size()) - 1 &&
          (!e.has_tip_logits || e.tip_logits.size() != tip_logits.size() || e.tip_logits_pos != tip_logits_pos);
      // Perform potentially throwing logits allocation before mutating any metadata flags.
      std::vector<float> new_logits;
      if (need_logits) {
        new_logits.assign(tip_logits.begin(), tip_logits.end());
      }
      if (is_root_prefix) e.is_root_prefix = true;
      if (!is_intermediate) {
        e.is_intermediate = false;
        e.is_superseded = false;
      }
      if (need_logits) {
        e.tip_logits = std::move(new_logits);
        e.tip_logits_pos = tip_logits_pos;
        e.has_tip_logits = true;
      }
      e.last_use_seq = ++use_seq_;
      return true;
    }
    return false;
  };
  const bool upgraded = upgrade_tier(vram_entries_) || upgrade_tier(host_entries_);
  if (upgraded) {
    if (supersede_ancestors && !is_root_prefix && !is_intermediate) {
      demote_superseded_prefixes(id, tokens, token_mask);
    }
    refresh_counts();
  }
  return upgraded;
}

void Qwen38ParkedCache::demote_superseded_prefixes(const ingine::model::BackendStateIdentity& id,
                                                   std::span<const std::int32_t> tokens,
                                                   std::span<const std::uint8_t> token_mask) noexcept {
  if (!id.is_reusable_with(id) || tokens.size() <= kMinSupersededPrefixTokens) return;
  auto mark_tier = [&](std::list<Qwen38ParkedEntry>& tier) {
    for (auto& e : tier) {
      if (e.is_root_prefix || e.is_intermediate || e.is_superseded) continue;
      const std::size_t n = e.tokens.size();
      if (n < kMinSupersededPrefixTokens || n >= tokens.size()) continue;
      if (!e.identity.is_reusable_with(id)) continue;
      if (prefix_matches_opt_mask(e.tokens, e.token_mask, tokens, token_mask, n)) {
        e.is_superseded = true;
      }
    }
  };
  mark_tier(vram_entries_);
  mark_tier(host_entries_);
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
      if (e.is_thermal || !e.payload.ptr) continue;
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
    best->is_superseded = false;
    best->last_use_seq = ++use_seq_;
  }
  return Qwen38ParkedLookup{best, best_vram};
}

Qwen38ParkedLookup Qwen38ParkedCache::find_longest_thermal_prefix(
    const ingine::model::BackendStateIdentity& query_id, std::span<const std::int32_t> ctx_ids,
    std::span<const std::uint8_t> ctx_mask, int micro_page_tokens, int n_sinks, std::uint8_t rope_mode,
    bool hadamard_h256_kv, int phys_cap, int exact_max_active_len, std::size_t min_len) noexcept {
  if (!query_id.is_reusable_with(query_id) || ctx_ids.size() < min_len || phys_cap <= 0) {
    return {};
  }

  Qwen38ParkedEntry* best = nullptr;
  bool best_vram = false;

  auto scan = [&](std::list<Qwen38ParkedEntry>& tier, bool is_vram) {
    for (auto& e : tier) {
      if (!e.payload.ptr) continue;
      const std::size_t n = e.tokens.size();
      if (n < min_len || n > ctx_ids.size()) continue;
      if (e.is_thermal) {
        if (!e.thermal.has_value() || !e.thermal->store_owner) continue;
        const auto& snap = *e.thermal;
        if (snap.micro_page_tokens != micro_page_tokens || snap.n_sinks != n_sinks || snap.rope_mode != rope_mode ||
            snap.hadamard_h256_kv != hadamard_h256_kv) {
          continue;
        }
        if (snap.active_len <= 0 || snap.active_len > phys_cap) continue;
        if (n == ctx_ids.size() && snap.active_len > exact_max_active_len) continue;
      } else {
        // Dense->Thermal promotion: active dense slots [0..n) must fit physical VRAM (and exact cap if no streaming).
        if (n > static_cast<std::size_t>(phys_cap)) continue;
        if (n == ctx_ids.size() && n > static_cast<std::size_t>(exact_max_active_len)) continue;
      }
      if (best != nullptr) {
        if (n < best->tokens.size()) continue;
        if (n == best->tokens.size()) {
          if (best->is_thermal && !e.is_thermal) continue;
          if (best->is_thermal == e.is_thermal) {
            if (best_vram && !is_vram) continue;
            if (best_vram == is_vram && e.last_use_seq <= best->last_use_seq) continue;
          }
        }
      }
      if (!e.identity.is_reusable_with(query_id)) continue;
      if (!prefix_matches_opt_mask(e.tokens, e.token_mask, ctx_ids, ctx_mask, n)) continue;
      best = &e;
      best_vram = is_vram;
    }
  };

  scan(vram_entries_, true);
  scan(host_entries_, false);
  if (best != nullptr) {
    best->is_superseded = false;
    best->last_use_seq = ++use_seq_;
  }
  return Qwen38ParkedLookup{best, best_vram};
}

std::shared_ptr<void> Qwen38ParkedCache::detach_thermal_store(const Qwen38ParkedEntry* entry_ptr) noexcept {
  if (!entry_ptr) return nullptr;
  auto detach_from = [&](std::list<Qwen38ParkedEntry>& tier, std::size_t& used_bytes) -> std::shared_ptr<void> {
    for (auto it = tier.begin(); it != tier.end(); ++it) {
      if (&(*it) != entry_ptr) continue;
      if (!it->is_thermal || !it->thermal.has_value()) return nullptr;
      const std::size_t bytes = static_cast<std::size_t>(it->payload.total_bytes());
      // Free the active payload BEFORE moving store_owner, debiting accounting, or erasing so a failed
      // release leaves the entry intact and still owned by the cache for retry.
      try {
        free_entry_payload_throwing(*it);
      } catch (...) {
        return nullptr;
      }
      std::shared_ptr<void> out = std::move(it->thermal->store_owner);
      release_thermal_accounting(*it);
      it->thermal.reset();
      tier.erase(it);
      used_bytes = (used_bytes >= bytes) ? (used_bytes - bytes) : 0;
      refresh_counts();
      return out;
    }
    return nullptr;
  };
  if (auto out = detach_from(vram_entries_, stats_.vram_used_bytes)) return out;
  return detach_from(host_entries_, stats_.host_used_bytes);
}

bool Qwen38ParkedCache::evict_one_thermal_store(int* evictions_out, const Qwen38PrefixHint* hint,
                                                const Qwen38ParkedEntry* exclude_entry) {
  struct RefreshGuard {
    Qwen38ParkedCache* self;
    ~RefreshGuard() { self->refresh_counts(); }
  } refresh_guard{this};
  std::list<Qwen38ParkedEntry>* best_tier = nullptr;
  std::list<Qwen38ParkedEntry>::iterator best_it;
  int best_rank = 4;
  bool best_is_host = false;
  auto consider = [&](std::list<Qwen38ParkedEntry>& tier, bool is_host) {
    for (auto it = tier.begin(); it != tier.end(); ++it) {
      if (!it->is_thermal || &(*it) == exclude_entry) continue;
      const int rk = entry_eviction_rank(*it, hint);
      const bool better =
          (best_tier == nullptr) || (rk < best_rank) ||
          (rk == best_rank && (it->last_use_seq < best_it->last_use_seq ||
                               (it->last_use_seq == best_it->last_use_seq && is_host && !best_is_host)));
      if (better) {
        best_tier = &tier;
        best_it = it;
        best_rank = rk;
        best_is_host = is_host;
      }
    }
  };
  consider(host_entries_, true);
  consider(vram_entries_, false);
  if (best_tier == nullptr) return false;

  auto* tier = best_tier;
  auto it = best_it;
  const bool is_vram = (tier == &vram_entries_);
  const std::size_t bytes = static_cast<std::size_t>(it->payload.total_bytes());
  free_entry_payload_throwing(*it);
  release_thermal_accounting(*it);
  it->thermal.reset();
  tier->erase(it);
  if (is_vram) {
    stats_.vram_used_bytes = (stats_.vram_used_bytes >= bytes) ? (stats_.vram_used_bytes - bytes) : 0;
    ++stats_.vram_evictions;
  } else {
    stats_.host_used_bytes = (stats_.host_used_bytes >= bytes) ? (stats_.host_used_bytes - bytes) : 0;
    ++stats_.host_evictions;
  }
  if (evictions_out) ++(*evictions_out);
  return true;
}

bool Qwen38ParkedCache::evict_one_vram_for_external(int* evictions_out) {
  bool freed_vram = false;
  retry_failed_releases(&freed_vram);
  if (freed_vram) return true;
  // Do NOT evict healthy VRAM entries or thermal stores while an unreleased overflow quarantine
  // continues to block VRAM admission anyway.
  if (overflow_quarantine_vram_count_ > 0) return false;
  if (!vram_entries_.empty()) {
    return evict_one_vram(/*allow_demote=*/true, /*pressure_release=*/false, evictions_out);
  }
  if (thermal_entries_count_ > 0) {
    return evict_one_thermal_store(evictions_out);
  }
  return false;
}

void* Qwen38ParkedCache::reserve_vram_buffer(std::size_t bytes, int* evictions_out,
                                             const Qwen38PrefixHint* incoming_hint,
                                             const Qwen38ParkedEntry* exclude_entry) {
  retry_failed_releases();
  if (bytes == 0 || bytes > vram_budget_bytes_ || !alloc_.alloc_vram || overflow_quarantine_vram_count_ > 0) {
    return nullptr;
  }
  auto exceeds_vram_budget = [&]() noexcept -> bool {
    const std::uint64_t b = static_cast<std::uint64_t>(vram_budget_bytes_);
    const std::uint64_t a0 = static_cast<std::uint64_t>(stats_.vram_used_bytes);
    if (a0 > b) return true;
    const std::uint64_t r1 = b - a0;
    const std::uint64_t a1 = static_cast<std::uint64_t>(pending_vram_bytes_);
    if (a1 > r1) return true;
    const std::uint64_t r2 = r1 - a1;
    const std::uint64_t a2 = external_vram_used_bytes();
    if (a2 > r2) return true;
    return static_cast<std::uint64_t>(bytes) > (r2 - a2);
  };
  while (exceeds_vram_budget() && !vram_entries_.empty()) {
    if (!evict_one_vram(/*allow_demote=*/true, /*pressure_release=*/false, evictions_out, incoming_hint,
                        /*allow_host_evict_for_demote=*/true, exclude_entry)) {
      break;
    }
  }
  while (exceeds_vram_budget() && thermal_entries_count_ > 0) {
    if (!evict_one_thermal_store(evictions_out, incoming_hint, exclude_entry)) break;
  }
  if (exceeds_vram_budget()) {
    return nullptr;
  }
  // Claim a dedicated rollback node BEFORE acquiring physical VRAM and attach it to `pending_reservations_`
  // so no other demotion can consume it while this reservation is outstanding.
  std::list<Qwen38ParkedEntry> res_node;
  if (!take_or_alloc_spare_node(res_node)) return nullptr;

  void* ptr = alloc_.alloc_vram(bytes);
  while (ptr == nullptr && (!vram_entries_.empty() || thermal_entries_count_ > 0)) {
    bool evicted = false;
    if (!vram_entries_.empty()) {
      evicted = evict_one_vram(/*allow_demote=*/true, /*pressure_release=*/true, evictions_out, incoming_hint,
                               /*allow_host_evict_for_demote=*/true, exclude_entry);
    }
    if (!evicted && thermal_entries_count_ > 0) {
      evicted = evict_one_thermal_store(evictions_out, incoming_hint, exclude_entry);
    }
    if (!evicted) break;
    ptr = alloc_.alloc_vram(bytes);
  }
  if (ptr != nullptr) {
    res_node.front() = Qwen38ParkedEntry{};
    res_node.front().payload.ptr = ptr;
    res_node.front().payload.kv_k_bytes = bytes;
    res_node.front().in_vram = true;
    pending_reservations_.splice(pending_reservations_.end(), res_node);
    pending_vram_bytes_ += bytes;
    refresh_counts();
  } else {
    recycle_spare_node_noexcept(res_node);
  }
  return ptr;
}

void* Qwen38ParkedCache::reserve_host_buffer(std::size_t bytes, int* evictions_out,
                                             const Qwen38PrefixHint* incoming_hint,
                                             const Qwen38ParkedEntry* exclude_entry) {
  retry_failed_releases();
  if (bytes == 0 || bytes > host_budget_bytes_ || !alloc_.alloc_host || overflow_quarantine_host_count_ > 0) {
    return nullptr;
  }
  auto exceeds_host_budget = [&]() noexcept -> bool {
    if (stats_.host_used_bytes > host_budget_bytes_) return true;
    const std::size_t r1 = host_budget_bytes_ - stats_.host_used_bytes;
    if (pending_host_bytes_ > r1) return true;
    return bytes > (r1 - pending_host_bytes_);
  };
  while (exceeds_host_budget() && !host_entries_.empty()) {
    if (!evict_one_host(evictions_out, incoming_hint, exclude_entry)) break;
  }
  if (exceeds_host_budget()) {
    return nullptr;
  }
  std::list<Qwen38ParkedEntry> res_node;
  if (!take_or_alloc_spare_node(res_node)) return nullptr;

  void* ptr = alloc_.alloc_host(bytes);
  while (ptr == nullptr && !host_entries_.empty()) {
    if (!evict_one_host(evictions_out, incoming_hint, exclude_entry)) break;
    ptr = alloc_.alloc_host(bytes);
  }
  if (ptr != nullptr) {
    res_node.front() = Qwen38ParkedEntry{};
    res_node.front().payload.ptr = ptr;
    res_node.front().payload.kv_k_bytes = bytes;
    res_node.front().in_vram = false;
    pending_reservations_.splice(pending_reservations_.end(), res_node);
    pending_host_bytes_ += bytes;
    refresh_counts();
  } else {
    ++stats_.host_alloc_failures;
    recycle_spare_node_noexcept(res_node);
  }
  return ptr;
}

void Qwen38ParkedCache::release_uncommitted_buffer(void* ptr, bool is_vram, std::size_t bytes,
                                                   bool sync_failed) noexcept {
  if (!ptr) return;
  std::list<Qwen38ParkedEntry> staged;
  std::size_t auth_bytes = bytes;
  bool auth_vram = is_vram;
  for (auto it = pending_reservations_.begin(); it != pending_reservations_.end(); ++it) {
    if (it->payload.ptr == ptr) {
      auth_bytes = static_cast<std::size_t>(it->payload.kv_k_bytes);
      auth_vram = it->in_vram;
      if (auth_vram) {
        pending_vram_bytes_ = (pending_vram_bytes_ >= auth_bytes) ? (pending_vram_bytes_ - auth_bytes) : 0u;
      } else {
        pending_host_bytes_ = (pending_host_bytes_ >= auth_bytes) ? (pending_host_bytes_ - auth_bytes) : 0u;
      }
      staged.splice(staged.end(), pending_reservations_, it);
      break;
    }
  }
  if (sync_failed) {
    // Quarantine unproven DMA target directly in `failed_releases_` with `needs_drain=true` so retry
    // requires confirmed stream drain before releasing or retiring its quarantine charge.
    if (!staged.empty()) {
      staged.front() = Qwen38ParkedEntry{};
      staged.front().payload.ptr = ptr;
      staged.front().payload.kv_k_bytes = auth_bytes;
      staged.front().in_vram = auth_vram;
      staged.front().needs_drain = true;
      charge_quarantine_entry_noexcept(staged.front(), auth_bytes, false);
      failed_releases_.splice(failed_releases_.end(), staged);
      refresh_counts();
    } else {
      retain_failed_raw_noexcept(ptr, auth_bytes, auth_vram, true);
    }
    return;
  }
  try {
    if (auth_vram) {
      if (alloc_.free_vram) alloc_.free_vram(ptr);
    } else {
      if (alloc_.free_host) alloc_.free_host(ptr);
    }
    recycle_spare_node_noexcept(staged);
    refresh_counts();
  } catch (...) {
    if (!staged.empty()) {
      staged.front() = Qwen38ParkedEntry{};
      staged.front().payload.ptr = ptr;
      staged.front().payload.kv_k_bytes = auth_bytes;
      staged.front().in_vram = auth_vram;
      charge_quarantine_entry_noexcept(staged.front(), auth_bytes, false);
      failed_releases_.splice(failed_releases_.end(), staged);
      refresh_counts();
    } else {
      retain_failed_raw_noexcept(ptr, auth_bytes, auth_vram, false);
    }
  }
}

bool Qwen38ParkedCache::commit_entry(Qwen38ParkedEntry&& entry, int* evictions_out) {
  retry_failed_releases();
  struct RefreshGuard {
    Qwen38ParkedCache* self;
    ~RefreshGuard() { self->refresh_counts(); }
  } refresh_guard{this};

  // Claim this reservation's dedicated node via noexcept splice BEFORE taking ownership so rollback splicing
  // into `failed_releases_` never allocates on any return or exception exit.
  std::list<Qwen38ParkedEntry> staged;
  bool matched_reservation = false;
  std::size_t reserved_bytes = 0;
  bool reserved_in_vram = false;
  if (entry.payload.ptr != nullptr) {
    for (auto it = pending_reservations_.begin(); it != pending_reservations_.end(); ++it) {
      if (it->payload.ptr == entry.payload.ptr) {
        matched_reservation = true;
        reserved_bytes = static_cast<std::size_t>(it->payload.kv_k_bytes);
        reserved_in_vram = it->in_vram;
        if (reserved_in_vram) {
          pending_vram_bytes_ = (pending_vram_bytes_ >= reserved_bytes) ? (pending_vram_bytes_ - reserved_bytes) : 0u;
        } else {
          pending_host_bytes_ = (pending_host_bytes_ >= reserved_bytes) ? (pending_host_bytes_ - reserved_bytes) : 0u;
        }
        staged.splice(staged.end(), pending_reservations_, it);
        break;
      }
    }
  }
  std::size_t caller_bytes = 0;
  const bool caller_bytes_ok = entry.payload.total_bytes_checked(caller_bytes);
  if (matched_reservation &&
      (!caller_bytes_ok || entry.in_vram != reserved_in_vram || caller_bytes != reserved_bytes)) {
    // Reject mismatched or overflowing caller metadata and clean up (or quarantine if needs_drain)
    // using the authoritative reservation tier & size.
    staged.front().payload = Qwen38ParkedPayload{};
    staged.front().payload.ptr = entry.payload.ptr;
    staged.front().payload.kv_k_bytes = reserved_bytes;
    staged.front().in_vram = reserved_in_vram;
    staged.front().needs_drain = entry.needs_drain;
    entry.payload.ptr = nullptr;
    entry.thermal.reset();
    free_or_retain_staged_noexcept(staged);
    return false;
  }
  if (staged.empty() && !take_or_alloc_spare_node(staged)) {
    // Host OOM with no spare rollback node: do not assume ownership; leave `entry.payload.ptr` intact
    // for BOTH needs_drain and normal entries so the caller retains unambiguous ownership.
    return false;
  }
  staged.front() = std::move(entry);
  entry.payload.ptr = nullptr;
  Qwen38ParkedEntry& st = staged.front();

  // Declare `staged` BEFORE `guard` so C++ LIFO destruction ALWAYS runs `~EntryGuard()` while
  // `staged.front()` is still alive on every return or exception exit.
  struct EntryGuard {
    Qwen38ParkedCache* self = nullptr;
    std::list<Qwen38ParkedEntry>* list = nullptr;
    void release() noexcept { list = nullptr; }
    ~EntryGuard() {
      if (list && !list->empty() && self) self->free_or_retain_staged_noexcept(*list);
    }
  } guard{this, &staged};

  std::size_t bytes = 0;
  if (st.needs_drain || !st.payload.total_bytes_checked(bytes) || !st.payload.ptr || bytes == 0 || st.tokens.empty() ||
      !st.identity.is_reusable_with(st.identity)) {
    return false;
  }
  std::uint64_t thermal_bytes = 0;
  if (st.is_thermal) {
    if (!st.thermal.has_value() || !st.thermal->store_owner || st.thermal->active_len <= 0 ||
        st.thermal->logical_len != static_cast<std::int64_t>(st.tokens.size())) {
      return false;
    }
    thermal_bytes = st.thermal->store_ram_bytes;
    if (thermal_store_budget_bytes_ > 0 && thermal_bytes > thermal_store_budget_bytes_) {
      return false;
    }
  }
  if (st.in_vram ? (bytes > vram_budget_bytes_) : (bytes > host_budget_bytes_)) {
    return false;
  }
  // Fail fast before evicting any healthy cached entries when the target tier is blocked by an
  // unreleased overflow quarantine; EntryGuard still cleans up or quarantines `staged`.
  if (st.in_vram ? (overflow_quarantine_vram_count_ > 0) : (overflow_quarantine_host_count_ > 0)) {
    return false;
  }

  auto matches_exact = [&](const Qwen38ParkedEntry& e) noexcept {
    return e.is_thermal == st.is_thermal && e.tokens.size() == st.tokens.size() &&
           e.token_mask.size() == st.token_mask.size() && e.identity.is_reusable_with(st.identity) &&
           prefix_matches_opt_mask(e.tokens, e.token_mask, st.tokens, st.token_mask, st.tokens.size());
  };
  const Qwen38ParkedEntry* existing_dup = nullptr;
  for (const auto& e : vram_entries_) {
    if (matches_exact(e)) {
      existing_dup = &e;
      break;
    }
  }
  if (!existing_dup) {
    for (const auto& e : host_entries_) {
      if (matches_exact(e)) {
        existing_dup = &e;
        break;
      }
    }
  }

  auto dup_vram_bytes = [&]() noexcept -> std::size_t {
    std::size_t sum = 0;
    for (const auto& e : vram_entries_) {
      if (matches_exact(e)) sum += static_cast<std::size_t>(e.payload.total_bytes());
    }
    return sum;
  };
  auto dup_host_bytes = [&]() noexcept -> std::size_t {
    std::size_t sum = 0;
    for (const auto& e : host_entries_) {
      if (matches_exact(e)) sum += static_cast<std::size_t>(e.payload.total_bytes());
    }
    return sum;
  };
  auto dup_thermal_bytes = [&]() noexcept -> std::uint64_t {
    if (!st.is_thermal || external_thermal_host_used_fn_) return 0ull;
    std::uint64_t sum = 0;
    for (const auto& e : vram_entries_) {
      if (matches_exact(e) && e.thermal.has_value()) sum += e.thermal->store_ram_bytes;
    }
    for (const auto& e : host_entries_) {
      if (matches_exact(e) && e.thermal.has_value()) sum += e.thermal->store_ram_bytes;
    }
    return sum;
  };

  const Qwen38PrefixHint commit_hint{&st.identity, st.tokens, st.token_mask};
  const bool publish_superseded = st.supersede_ancestors && !st.is_root_prefix && !st.is_intermediate;
  const Qwen38PrefixHint* hint_ptr = publish_superseded ? &commit_hint : nullptr;

  if (st.is_thermal && thermal_store_budget_bytes_ > 0) {
    const std::uint64_t add_host = external_thermal_host_used_fn_ ? 0ull : thermal_bytes;
    auto exceeds_thermal_budget = [&]() noexcept -> bool {
      const std::uint64_t u = thermal_store_used_bytes();
      const std::uint64_t d = dup_thermal_bytes();
      const std::uint64_t net = (u >= d) ? (u - d) : 0ull;
      if (net > thermal_store_budget_bytes_) return true;
      return add_host > (thermal_store_budget_bytes_ - net);
    };
    while (exceeds_thermal_budget() && thermal_entries_count_ > 0) {
      if (!evict_one_thermal_store(evictions_out, hint_ptr, existing_dup)) break;
    }
    if (exceeds_thermal_budget()) {
      return false;
    }
  }

  st.last_use_seq = ++use_seq_;
  if (st.in_vram) {
    auto exceeds_commit_vram = [&]() noexcept -> bool {
      if (overflow_quarantine_vram_count_ > 0) return true;
      const std::uint64_t b = static_cast<std::uint64_t>(vram_budget_bytes_);
      const std::uint64_t d = static_cast<std::uint64_t>(dup_vram_bytes());
      const std::uint64_t used_net =
          (stats_.vram_used_bytes >= d) ? (static_cast<std::uint64_t>(stats_.vram_used_bytes) - d) : 0ull;
      if (used_net > b) return true;
      const std::uint64_t r1 = b - used_net;
      const std::uint64_t pend = static_cast<std::uint64_t>(pending_vram_bytes_);
      if (pend > r1) return true;
      const std::uint64_t r2 = r1 - pend;
      const std::uint64_t ext = external_vram_used_bytes();
      if (ext > r2) return true;
      return static_cast<std::uint64_t>(bytes) > (r2 - ext);
    };
    while (exceeds_commit_vram() && !vram_entries_.empty()) {
      if (!evict_one_vram(/*allow_demote=*/true, /*pressure_release=*/false, evictions_out, hint_ptr,
                          /*allow_host_evict_for_demote=*/true, existing_dup)) {
        break;
      }
    }
    while (exceeds_commit_vram() && thermal_entries_count_ > 0) {
      if (!evict_one_thermal_store(evictions_out, hint_ptr, existing_dup)) break;
    }
    if (exceeds_commit_vram()) {
      return false;
    }
    // Retire exact duplicate(s) before noexcept splice so any release failure preserves the existing entry.
    erase_exact_throwing(st.identity, st.tokens, st.token_mask, st.is_thermal);
    vram_entries_.splice(vram_entries_.end(), staged);
    guard.release();
    const Qwen38ParkedEntry* committed_entry = &vram_entries_.back();
    stats_.vram_used_bytes += bytes;
    stats_.d2d_park_bytes += bytes;
    if (thermal_bytes > 0) thermal_store_used_bytes_.fetch_add(thermal_bytes, std::memory_order_relaxed);
    if (publish_superseded) {
      demote_superseded_prefixes(committed_entry->identity, committed_entry->tokens, committed_entry->token_mask);
    }
  } else {
    auto exceeds_commit_host = [&]() noexcept -> bool {
      if (overflow_quarantine_host_count_ > 0) return true;
      const std::size_t d = dup_host_bytes();
      const std::size_t used_net = (stats_.host_used_bytes >= d) ? (stats_.host_used_bytes - d) : 0u;
      if (used_net > host_budget_bytes_) return true;
      const std::size_t r1 = host_budget_bytes_ - used_net;
      if (pending_host_bytes_ > r1) return true;
      return bytes > (r1 - pending_host_bytes_);
    };
    while (exceeds_commit_host() && !host_entries_.empty()) {
      if (!evict_one_host(evictions_out, hint_ptr, existing_dup)) break;
    }
    if (exceeds_commit_host()) {
      return false;
    }
    erase_exact_throwing(st.identity, st.tokens, st.token_mask, st.is_thermal);
    host_entries_.splice(host_entries_.end(), staged);
    guard.release();
    const Qwen38ParkedEntry* committed_entry = &host_entries_.back();
    stats_.host_used_bytes += bytes;
    stats_.d2h_park_bytes += bytes;
    if (thermal_bytes > 0) thermal_store_used_bytes_.fetch_add(thermal_bytes, std::memory_order_relaxed);
    if (publish_superseded) {
      demote_superseded_prefixes(committed_entry->identity, committed_entry->tokens, committed_entry->token_mask);
    }
  }
  refresh_counts();
  return true;
}

std::size_t Qwen38ParkedCache::evict_vram(std::size_t target_free_bytes, bool allow_demote, bool pressure_release,
                                          bool allow_host_evict_for_demote) {
  const std::size_t before = stats_.vram_used_bytes;
  retry_failed_releases();
  if (vram_entries_.empty()) return (before >= stats_.vram_used_bytes) ? (before - stats_.vram_used_bytes) : 0;
  const bool evict_all = (target_free_bytes == 0);
  while (!vram_entries_.empty() &&
         (evict_all || (before >= stats_.vram_used_bytes && (before - stats_.vram_used_bytes) < target_free_bytes))) {
    if (!evict_one_vram(allow_demote, pressure_release, nullptr, nullptr, allow_host_evict_for_demote)) break;
  }
  return (before >= stats_.vram_used_bytes) ? (before - stats_.vram_used_bytes) : 0;
}

std::size_t Qwen38ParkedCache::evict_host(std::size_t target_free_bytes) {
  const std::size_t before = stats_.host_used_bytes;
  retry_failed_releases();
  if (host_entries_.empty()) return (before >= stats_.host_used_bytes) ? (before - stats_.host_used_bytes) : 0;
  const bool evict_all = (target_free_bytes == 0);
  while (!host_entries_.empty() &&
         (evict_all || (before >= stats_.host_used_bytes && (before - stats_.host_used_bytes) < target_free_bytes))) {
    if (!evict_one_host(nullptr)) break;
  }
  return (before >= stats_.host_used_bytes) ? (before - stats_.host_used_bytes) : 0;
}

void Qwen38ParkedCache::clear() noexcept {
  retry_failed_releases();
  auto drain_tier = [&](std::list<Qwen38ParkedEntry>& tier) {
    while (!tier.empty()) {
      auto it = tier.begin();
      release_thermal_accounting(*it);
      it->thermal.reset();
      try {
        free_entry_payload_throwing(*it);
        tier.erase(it);
      } catch (...) {
        std::size_t b = 0;
        const bool ok = it->payload.total_bytes_checked(b);
        it->quarantine_bytes = ok ? b : 0u;
        it->quarantine_overflow = !ok;
        failed_releases_.splice(failed_releases_.end(), tier, it);
      }
    }
  };
  drain_tier(vram_entries_);
  drain_tier(host_entries_);
  stats_.vram_used_bytes = 0;
  stats_.host_used_bytes = 0;
  overflow_quarantine_vram_count_ = 0;
  overflow_quarantine_host_count_ = 0;
  for (auto& e : failed_releases_) {
    charge_quarantine_entry_noexcept(e, e.quarantine_bytes, e.quarantine_overflow);
  }
  thermal_store_used_bytes_.store(0, std::memory_order_relaxed);
  refresh_counts();
}

}  // namespace ingine::backends::qwen38
