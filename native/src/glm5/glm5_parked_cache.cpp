#include "glm5/glm5_parked_cache.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ingine::glm5 {

Glm5ParkedAllocator make_cpu_glm5_parked_allocator() {
  Glm5ParkedAllocator a;
  a.alloc_vram = [](std::size_t bytes) -> void* { return bytes > 0 ? std::malloc(bytes) : nullptr; };
  a.free_vram = [](void* ptr, std::size_t) { std::free(ptr); };
  a.alloc_host = [](std::size_t bytes) -> void* { return bytes > 0 ? std::malloc(bytes) : nullptr; };
  a.free_host = [](void* ptr, std::size_t) { std::free(ptr); };
  a.copy_d2h = [](void* dst, const void* src, std::size_t bytes) -> bool {
    if (bytes == 0) return true;
    if (!dst || !src) return false;
    std::memcpy(dst, src, bytes);
    return true;
  };
  return a;
}

Glm5ParkedBlobLayout compute_glm5_parked_blob_layout(const Glm5Config& cfg, int active_tokens,
                                                     std::size_t kv_elem_bytes, std::size_t idx_elem_bytes,
                                                     std::uint32_t kv_storage_format,
                                                     std::uint32_t indexer_storage_format) {
  cfg.validate();
  if (active_tokens < 0) throw std::invalid_argument("compute_glm5_parked_blob_layout: negative active_tokens");
  if (kv_elem_bytes == 0 || idx_elem_bytes == 0) {
    throw std::invalid_argument("compute_glm5_parked_blob_layout: element bytes must be positive");
  }
  Glm5ParkedBlobLayout l;
  l.n_kda_layers = cfg.num_kda_layers();
  l.n_dsa_layers = cfg.num_dsa_layers();
  l.active_tokens = active_tokens;
  l.active_pools = active_tokens / cfg.idx_kpool;
  l.kv_storage_format = kv_storage_format;
  l.indexer_storage_format = indexer_storage_format;

  l.kda_s_per_layer =
      static_cast<std::size_t>(cfg.kda_num_heads) * static_cast<std::size_t>(cfg.kda_head_dim) *
      static_cast<std::size_t>(cfg.kda_head_dim) * sizeof(float);
  l.kda_conv_per_layer =
      static_cast<std::size_t>(cfg.ssm_d_conv - 1) * static_cast<std::size_t>(cfg.kda_inner_dim()) * sizeof(float);
  l.dsa_ckv_per_layer =
      static_cast<std::size_t>(active_tokens) * static_cast<std::size_t>(cfg.kv_lora_rank) * kv_elem_bytes;
  l.dsa_idx_per_layer =
      static_cast<std::size_t>(active_tokens) * static_cast<std::size_t>(cfg.idx_key_dim) * idx_elem_bytes;
  l.dsa_pool_per_layer =
      static_cast<std::size_t>(l.active_pools) * static_cast<std::size_t>(cfg.idx_key_dim) * idx_elem_bytes;

  const std::size_t kda_bytes =
      static_cast<std::size_t>(l.n_kda_layers) * (l.kda_s_per_layer + 3u * l.kda_conv_per_layer);
  const std::size_t dsa_bytes =
      static_cast<std::size_t>(l.n_dsa_layers) * (l.dsa_ckv_per_layer + 2u * l.dsa_idx_per_layer + l.dsa_pool_per_layer);
  l.total_bytes = kda_bytes + dsa_bytes;
  return l;
}

Glm5ParkedCache::Glm5ParkedCache(std::size_t vram_budget_bytes, std::size_t host_budget_bytes,
                                 Glm5ParkedAllocator alloc)
    : vram_budget_bytes_(vram_budget_bytes),
      host_budget_bytes_(host_budget_bytes),
      alloc_(std::move(alloc)) {
  stats_.vram_budget_bytes = vram_budget_bytes_;
  stats_.host_budget_bytes = host_budget_bytes_;
}

Glm5ParkedCache::~Glm5ParkedCache() { clear(); }

void Glm5ParkedCache::free_entry_buffer(Glm5ParkedEntry& e) noexcept {
  if (e.payload_ptr != nullptr) {
    if (e.in_vram) {
      if (alloc_.free_vram) alloc_.free_vram(e.payload_ptr, e.payload_bytes);
    } else {
      if (alloc_.free_host) alloc_.free_host(e.payload_ptr, e.payload_bytes);
    }
    e.payload_ptr = nullptr;
  }
  e.payload_bytes = 0;
}

void Glm5ParkedCache::refresh_counts() noexcept {
  stats_.vram_used_bytes = vram_used_bytes_;
  stats_.host_used_bytes = host_used_bytes_;
  stats_.vram_peak_bytes = std::max(stats_.vram_peak_bytes, vram_used_bytes_);
  stats_.host_peak_bytes = std::max(stats_.host_peak_bytes, host_used_bytes_);
  stats_.vram_entries = vram_entries_.size();
  stats_.host_entries = host_entries_.size();
  std::uint64_t roots = 0;
  for (const auto& e : vram_entries_) {
    if (e.is_root) ++roots;
  }
  for (const auto& e : host_entries_) {
    if (e.is_root) ++roots;
  }
  stats_.root_entries = roots;
}

std::list<Glm5ParkedEntry>::iterator Glm5ParkedCache::pick_lru_victim(std::list<Glm5ParkedEntry>& tier) noexcept {
  // Prefer evicting non-root entries first; only evict pinned roots if all entries are roots.
  auto best_non_root = tier.end();
  auto best_any = tier.end();
  for (auto it = tier.begin(); it != tier.end(); ++it) {
    if (best_any == tier.end() || it->last_use_seq < best_any->last_use_seq) {
      best_any = it;
    }
    if (!it->is_root) {
      if (best_non_root == tier.end() || it->last_use_seq < best_non_root->last_use_seq) {
        best_non_root = it;
      }
    }
  }
  return (best_non_root != tier.end()) ? best_non_root : best_any;
}

bool Glm5ParkedCache::evict_one_host() {
  if (host_entries_.empty()) return false;
  auto it = pick_lru_victim(host_entries_);
  const std::size_t freed = it->payload_bytes;
  free_entry_buffer(*it);
  host_entries_.erase(it);
  host_used_bytes_ = (host_used_bytes_ >= freed) ? (host_used_bytes_ - freed) : 0;
  ++stats_.host_evictions;
  refresh_counts();
  return true;
}

bool Glm5ParkedCache::evict_one_vram(bool allow_demote, bool pressure_release) {
  if (vram_entries_.empty()) return false;
  auto it = pick_lru_victim(vram_entries_);
  const std::size_t bytes = it->payload_bytes;

  bool demoted = false;
  if (allow_demote && host_budget_bytes_ >= bytes && bytes > 0 && alloc_.alloc_host && alloc_.copy_d2h) {
    while (host_used_bytes_ + bytes > host_budget_bytes_ && !host_entries_.empty()) {
      if (!evict_one_host()) break;
    }
    if (host_used_bytes_ + bytes <= host_budget_bytes_) {
      void* host_ptr = alloc_.alloc_host(bytes);
      if (host_ptr != nullptr) {
        if (alloc_.copy_d2h(host_ptr, it->payload_ptr, bytes)) {
          Glm5ParkedEntry moved = std::move(*it);
          // Free the VRAM payload before switching pointer to Host RAM.
          if (alloc_.free_vram) alloc_.free_vram(moved.payload_ptr, bytes);
          moved.payload_ptr = host_ptr;
          moved.payload_bytes = bytes;
          moved.in_vram = false;
          vram_entries_.erase(it);
          vram_used_bytes_ = (vram_used_bytes_ >= bytes) ? (vram_used_bytes_ - bytes) : 0;
          host_entries_.push_back(std::move(moved));
          host_used_bytes_ += bytes;
          ++stats_.host_demotions;
          stats_.d2h_park_bytes += bytes;
          if (pressure_release) ++stats_.vram_pressure_releases;
          demoted = true;
        } else {
          if (alloc_.free_host) alloc_.free_host(host_ptr, bytes);
          ++stats_.host_alloc_failures;
        }
      } else {
        ++stats_.host_alloc_failures;
      }
    }
  }

  if (!demoted) {
    free_entry_buffer(*it);
    vram_entries_.erase(it);
    vram_used_bytes_ = (vram_used_bytes_ >= bytes) ? (vram_used_bytes_ - bytes) : 0;
    ++stats_.vram_evictions;
    if (pressure_release) ++stats_.vram_pressure_releases;
  }
  refresh_counts();
  return true;
}

void Glm5ParkedCache::erase_exact(const ingine::model::BackendStateIdentity& identity,
                                  std::span<const std::int32_t> tokens) noexcept {
  auto scan = [&](std::list<Glm5ParkedEntry>& tier, std::size_t& used) {
    for (auto it = tier.begin(); it != tier.end();) {
      if (it->tokens.size() == tokens.size() && it->identity.is_reusable_with(identity) &&
          std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin())) {
        const std::size_t b = it->payload_bytes;
        free_entry_buffer(*it);
        it = tier.erase(it);
        used = (used >= b) ? (used - b) : 0;
      } else {
        ++it;
      }
    }
  };
  scan(vram_entries_, vram_used_bytes_);
  scan(host_entries_, host_used_bytes_);
  refresh_counts();
}

Glm5ParkedLookupResult Glm5ParkedCache::lookup_longest_prefix(
    const ingine::model::BackendStateIdentity& identity, std::span<const std::int32_t> prompt_tokens,
    std::size_t max_prefix_len) noexcept {
  Glm5ParkedLookupResult best{};
  const std::size_t cap = std::min(prompt_tokens.size(), max_prefix_len);
  if (cap == 0) return best;

  Glm5ParkedEntry* best_mut = nullptr;
  bool best_in_vram = false;
  auto consider = [&](std::list<Glm5ParkedEntry>& tier, bool is_vram) {
    for (auto& e : tier) {
      const std::size_t n = e.tokens.size();
      if (n == 0 || n > cap) continue;
      // Prefer longer prefix; break ties in favor of Tier-0 VRAM over Tier-1 Host RAM.
      if (n < best.matched_tokens) continue;
      if (n == best.matched_tokens && best_in_vram && !is_vram) continue;
      if (!e.identity.is_reusable_with(identity)) continue;
      if (!std::equal(e.tokens.begin(), e.tokens.end(), prompt_tokens.begin())) continue;
      best_mut = &e;
      best_in_vram = is_vram;
      best.entry = &e;
      best.matched_tokens = n;
      best.exact_match = (n == prompt_tokens.size());
    }
  };
  consider(vram_entries_, true);
  consider(host_entries_, false);
  if (best_mut != nullptr) {
    best_mut->last_use_seq = ++use_seq_;
  }
  return best;
}

bool Glm5ParkedCache::contains_exact(const ingine::model::BackendStateIdentity& identity,
                                     std::span<const std::int32_t> tokens) const noexcept {
  auto has_in = [&](const std::list<Glm5ParkedEntry>& tier) {
    for (const auto& e : tier) {
      if (e.tokens.size() == tokens.size() && e.identity.is_reusable_with(identity) &&
          std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) {
        return true;
      }
    }
    return false;
  };
  return has_in(vram_entries_) || has_in(host_entries_);
}

void* Glm5ParkedCache::reserve_vram_buffer(std::size_t bytes) {
  if (bytes == 0 || bytes > vram_budget_bytes_ || !alloc_.alloc_vram) return nullptr;
  while (vram_used_bytes_ + bytes > vram_budget_bytes_ && !vram_entries_.empty()) {
    if (!evict_one_vram(/*allow_demote=*/true, /*pressure_release=*/false)) break;
  }
  if (vram_used_bytes_ + bytes > vram_budget_bytes_) return nullptr;
  void* ptr = alloc_.alloc_vram(bytes);
  if (ptr == nullptr) {
    // Retry once after freeing additional VRAM under device allocation pressure.
    while (!vram_entries_.empty() && ptr == nullptr) {
      if (!evict_one_vram(/*allow_demote=*/true, /*pressure_release=*/true)) break;
      ptr = alloc_.alloc_vram(bytes);
    }
  }
  return ptr;
}

void* Glm5ParkedCache::reserve_host_buffer(std::size_t bytes) {
  if (bytes == 0 || bytes > host_budget_bytes_ || !alloc_.alloc_host) return nullptr;
  while (host_used_bytes_ + bytes > host_budget_bytes_ && !host_entries_.empty()) {
    if (!evict_one_host()) break;
  }
  if (host_used_bytes_ + bytes > host_budget_bytes_) return nullptr;
  void* ptr = alloc_.alloc_host(bytes);
  if (ptr == nullptr) ++stats_.host_alloc_failures;
  return ptr;
}

void Glm5ParkedCache::release_uncommitted_buffer(void* ptr, std::size_t bytes, bool is_vram) noexcept {
  if (ptr == nullptr) return;
  if (is_vram) {
    if (alloc_.free_vram) alloc_.free_vram(ptr, bytes);
  } else {
    if (alloc_.free_host) alloc_.free_host(ptr, bytes);
  }
}

bool Glm5ParkedCache::commit_entry(Glm5ParkedEntry&& entry) {
  if (entry.tokens.empty() || entry.payload_ptr == nullptr || entry.payload_bytes == 0) {
    free_entry_buffer(entry);
    return false;
  }
  erase_exact(entry.identity, entry.tokens);
  entry.prefix_sha256 = sha256_token_prefix(entry.tokens);
  entry.last_use_seq = ++use_seq_;

  const std::size_t bytes = entry.payload_bytes;
  if (entry.in_vram) {
    if (bytes > vram_budget_bytes_) {
      free_entry_buffer(entry);
      return false;
    }
    while (vram_used_bytes_ + bytes > vram_budget_bytes_ && !vram_entries_.empty()) {
      if (!evict_one_vram(/*allow_demote=*/true, /*pressure_release=*/false)) break;
    }
    if (vram_used_bytes_ + bytes > vram_budget_bytes_) {
      free_entry_buffer(entry);
      return false;
    }
    vram_entries_.push_back(std::move(entry));
    vram_used_bytes_ += bytes;
  } else {
    if (bytes > host_budget_bytes_) {
      free_entry_buffer(entry);
      return false;
    }
    while (host_used_bytes_ + bytes > host_budget_bytes_ && !host_entries_.empty()) {
      if (!evict_one_host()) break;
    }
    if (host_used_bytes_ + bytes > host_budget_bytes_) {
      free_entry_buffer(entry);
      return false;
    }
    host_entries_.push_back(std::move(entry));
    host_used_bytes_ += bytes;
  }
  refresh_counts();
  return true;
}

std::size_t Glm5ParkedCache::evict_vram(std::size_t target_free_bytes, bool allow_demote, bool pressure_release) {
  const std::size_t before = vram_used_bytes_;
  while (!vram_entries_.empty() && (before - vram_used_bytes_) < target_free_bytes) {
    if (!evict_one_vram(allow_demote, pressure_release)) break;
  }
  return before - vram_used_bytes_;
}

std::size_t Glm5ParkedCache::evict_host(std::size_t target_free_bytes) {
  const std::size_t before = host_used_bytes_;
  while (!host_entries_.empty() && (before - host_used_bytes_) < target_free_bytes) {
    if (!evict_one_host()) break;
  }
  return before - host_used_bytes_;
}

void Glm5ParkedCache::clear() noexcept {
  for (auto& e : vram_entries_) free_entry_buffer(e);
  vram_entries_.clear();
  for (auto& e : host_entries_) free_entry_buffer(e);
  host_entries_.clear();
  vram_used_bytes_ = 0;
  host_used_bytes_ = 0;
  refresh_counts();
}

ingine::thermal_multi::ThermalKvGeometry glm5_build_thermal_geometry(const Glm5Config& cfg) {
  cfg.validate();
  return ingine::thermal_multi::ThermalKvGeometry::from_glm5_params(
      cfg.num_dsa_layers(), cfg.num_kda_layers(), cfg.n_head, cfg.kv_lora_rank, cfg.idx_key_dim, cfg.kda_num_heads,
      cfg.kda_head_dim, cfg.ssm_d_conv, cfg.max_position_embeddings);
}

int glm5_pack_dsa_micro_page_to_thermal(ingine::thermal_multi::DeepMetalMultiStore& store, const Glm5Config& cfg,
                                        std::int64_t logical_start, int n_tokens,
                                        const std::vector<std::vector<float>>& dsa_c_kv,
                                        const std::vector<std::vector<float>>& dsa_ik,
                                        const std::vector<std::vector<float>>& dsa_ig, double thermal_score,
                                        const std::vector<std::int32_t>* page_token_ids) {
  const int n_dsa = cfg.num_dsa_layers();
  if (n_tokens <= 0 || n_dsa <= 0) return -1;
  if (static_cast<int>(dsa_c_kv.size()) != n_dsa) return -1;
  const std::size_t kv_need = static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(cfg.kv_lora_rank);
  const std::size_t idx_need = static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(cfg.idx_key_dim);

  const bool pack_aux = (store.geometry().aux_idx_dim > 0);
  if (pack_aux) {
    if (static_cast<int>(dsa_ik.size()) != n_dsa || static_cast<int>(dsa_ig.size()) != n_dsa) return -1;
    if (store.geometry().aux_idx_dim != 2 * cfg.idx_key_dim) return -1;
  }

  std::vector<const float*> k_ptrs(static_cast<std::size_t>(n_dsa), nullptr);
  std::vector<const float*> v_ptrs;  // unused when mla_shared_kv == true
  std::vector<std::vector<float>> aux_interleaved;
  std::vector<const float*> aux_ptrs;
  if (pack_aux) {
    aux_interleaved.resize(static_cast<std::size_t>(n_dsa));
    aux_ptrs.resize(static_cast<std::size_t>(n_dsa), nullptr);
  }

  for (int d = 0; d < n_dsa; ++d) {
    const auto du = static_cast<std::size_t>(d);
    if (dsa_c_kv[du].size() != kv_need) return -1;
    k_ptrs[du] = dsa_c_kv[du].data();
    if (pack_aux) {
      if (dsa_ik[du].size() != idx_need || dsa_ig[du].size() != idx_need) return -1;
      auto& aux = aux_interleaved[du];
      aux.resize(static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(2 * cfg.idx_key_dim));
      for (int t = 0; t < n_tokens; ++t) {
        const std::size_t dst_row = static_cast<std::size_t>(t) * static_cast<std::size_t>(2 * cfg.idx_key_dim);
        const std::size_t src_row = static_cast<std::size_t>(t) * static_cast<std::size_t>(cfg.idx_key_dim);
        std::copy_n(dsa_ik[du].data() + src_row, cfg.idx_key_dim, aux.data() + dst_row);
        std::copy_n(dsa_ig[du].data() + src_row, cfg.idx_key_dim, aux.data() + dst_row + cfg.idx_key_dim);
      }
      aux_ptrs[du] = aux.data();
    }
  }

  return store.park_page_pre_rope_f32(logical_start, n_tokens, k_ptrs, v_ptrs, pack_aux ? &aux_ptrs : nullptr,
                                      thermal_score, page_token_ids);
}

bool glm5_rehydrate_dsa_micro_page_from_thermal(const ingine::thermal_multi::DeepMetalMultiStore& store,
                                                const Glm5Config& cfg, int page_id,
                                                std::vector<std::vector<float>>& out_dsa_c_kv,
                                                std::vector<std::vector<float>>& out_dsa_ik,
                                                std::vector<std::vector<float>>& out_dsa_ig) {
  const int n_dsa = cfg.num_dsa_layers();
  if (n_dsa <= 0) return false;
  std::vector<std::vector<float>> unused_v;
  std::vector<std::vector<float>> aux_out;
  const bool has_aux = (store.geometry().aux_idx_dim > 0);
  if (!store.rehydrate_page_f32(page_id, out_dsa_c_kv, unused_v, has_aux ? &aux_out : nullptr)) {
    return false;
  }
  if (static_cast<int>(out_dsa_c_kv.size()) != n_dsa) return false;
  out_dsa_ik.assign(static_cast<std::size_t>(n_dsa), {});
  out_dsa_ig.assign(static_cast<std::size_t>(n_dsa), {});
  if (!has_aux) return true;
  if (static_cast<int>(aux_out.size()) != n_dsa || store.geometry().aux_idx_dim != 2 * cfg.idx_key_dim) return false;
  for (int d = 0; d < n_dsa; ++d) {
    const auto du = static_cast<std::size_t>(d);
    const std::size_t stride = static_cast<std::size_t>(2 * cfg.idx_key_dim);
    if (stride == 0 || (aux_out[du].size() % stride) != 0) return false;
    const std::size_t n_tok = aux_out[du].size() / stride;
    out_dsa_ik[du].resize(n_tok * static_cast<std::size_t>(cfg.idx_key_dim));
    out_dsa_ig[du].resize(n_tok * static_cast<std::size_t>(cfg.idx_key_dim));
    for (std::size_t t = 0; t < n_tok; ++t) {
      std::copy_n(aux_out[du].data() + t * stride, cfg.idx_key_dim,
                  out_dsa_ik[du].data() + t * static_cast<std::size_t>(cfg.idx_key_dim));
      std::copy_n(aux_out[du].data() + t * stride + cfg.idx_key_dim, cfg.idx_key_dim,
                  out_dsa_ig[du].data() + t * static_cast<std::size_t>(cfg.idx_key_dim));
    }
  }
  return true;
}

}  // namespace ingine::glm5
