#include "glm5/glm5_runtime_backend.h"

#include "core/host_memory.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {
namespace {

Glm5KvFormat kv_format_from_mode(std::string_view kv_cache_mode) {
  if (kv_cache_mode == "kda_f32_dsa_bf16") return Glm5KvFormat::BF16;
  if (kv_cache_mode == "kda_f32_dsa_fp16") return Glm5KvFormat::FP16;
  if (kv_cache_mode == "kda_f32_dsa_fp8_e4m3") return Glm5KvFormat::FP8_E4M3;
  if (kv_cache_mode == "kda_f32_dsa_thermal_q4") return Glm5KvFormat::Q4_0;
  throw std::invalid_argument("Glm5RuntimeBackend: unsupported kv_cache_mode '" + std::string(kv_cache_mode) + "'");
}

Glm5CacheProfile build_cache_profile(const Glm5RuntimeBackendConfig& bcfg) {
  Glm5CacheProfile prof;
  prof.max_ctx = bcfg.max_ctx;
  prof.prefill_chunk = bcfg.prefill_chunk;
  prof.act_dtype = bcfg.act_dtype;
  prof.kv_format = kv_format_from_mode(bcfg.kv_cache_mode);
  prof.indexer_format = bcfg.indexer_format;
  prof.kda_state_dtype = Glm5KdaStateDtype::FP32;
  prof.runtime_profile = bcfg.runtime_profile;
  prof.mtp_enabled = false;
  prof.cache_namespace = bcfg.cache_namespace;
  return prof;
}

Glm5ParkedAllocator make_cuda_glm5_parked_allocator(int device_id) {
  Glm5ParkedAllocator alloc;
  alloc.alloc_vram = [device_id](std::size_t bytes) -> void* {
    if (bytes == 0) return nullptr;
    Glm5ScopedCudaDeviceGuard guard(device_id);
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return ptr;
  };
  alloc.free_vram = [device_id](void* ptr, std::size_t) {
    if (ptr == nullptr) return;
    int prev = 0;
    bool restore = false;
    if (cudaGetDevice(&prev) == cudaSuccess && prev != device_id) {
      if (cudaSetDevice(device_id) == cudaSuccess) restore = true;
    }
    (void)cudaFree(ptr);
    if (restore) (void)cudaSetDevice(prev);
  };
  alloc.alloc_host = [](std::size_t bytes) -> void* {
    if (bytes == 0) return nullptr;
    return std::malloc(bytes);
  };
  alloc.free_host = [](void* ptr, std::size_t) { std::free(ptr); };
  alloc.copy_d2h = [device_id](void* dst_host, const void* src_vram, std::size_t bytes) -> bool {
    if (bytes == 0) return true;
    if (!dst_host || !src_vram) return false;
    try {
      Glm5ScopedCudaDeviceGuard guard(device_id);
      if (cudaMemcpy(dst_host, src_vram, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      return true;
    } catch (...) {
      return false;
    }
  };
  return alloc;
}

std::map<std::string, std::array<std::uint8_t, 32>> load_glm5_pin_map_from_json(const std::filesystem::path& pin_path,
                                                                                const std::string& pin_key) {
  std::ifstream in(pin_path);
  if (!in) {
    throw std::runtime_error("glm5-cuda: cannot open pin JSON '" + pin_path.string() + "'");
  }
  const nlohmann::json root = nlohmann::json::parse(in);
  const nlohmann::json* node = &root;
  if (root.contains("profiles") && root["profiles"].is_object()) {
    const auto& profiles = root["profiles"];
    if (!profiles.contains(pin_key)) {
      throw std::runtime_error("glm5-cuda: pin key '" + pin_key + "' not found in profiles of '" +
                               pin_path.string() + "'");
    }
    node = &profiles.at(pin_key);
  }
  std::map<std::string, std::array<std::uint8_t, 32>> expected;
  if (node->contains("shards") && (*node)["shards"].is_array()) {
    for (const auto& s : (*node)["shards"]) {
      expected.emplace(s.at("filename").get<std::string>(), sha256_from_hex(s.at("sha256").get<std::string>()));
    }
  } else if (node->contains("files") && (*node)["files"].is_object()) {
    for (const auto& [fname, hex] : (*node)["files"].items()) {
      expected.emplace(fname, sha256_from_hex(hex.get<std::string>()));
    }
  } else {
    throw std::runtime_error("glm5-cuda: unsupported pin JSON format in '" + pin_path.string() + "'");
  }
  if (expected.empty()) {
    throw std::runtime_error("glm5-cuda: empty shard pin map in '" + pin_path.string() + "'");
  }
  return expected;
}

}  // namespace

Glm5LiveSession::Glm5LiveSession(ingine::model::BackendStateIdentity identity, std::shared_ptr<const Glm5GgufSet> gguf,
                                 Glm5CudaRunner* runner_opt, std::size_t state_bytes, std::size_t max_checkpoints,
                                 int device_id, bool allow_unverified, int slot)
    : identity_(std::move(identity)),
      gguf_(std::move(gguf)),
      runner_(runner_opt),
      slot_(slot),
      state_bytes_(state_bytes),
      max_checkpoints_(std::max<std::size_t>(1, max_checkpoints)),
      device_id_(runner_ != nullptr ? runner_->device_id() : device_id),
      allow_unverified_(allow_unverified) {
  if (!gguf_) {
    throw std::invalid_argument("Glm5LiveSession: non-null Glm5GgufSet is required");
  }
}

Glm5LiveSession::Glm5LiveSession(ingine::model::BackendStateIdentity identity,
                                 std::shared_ptr<const Glm5SafetensorsSet> safetensors, Glm5CudaRunner* runner_opt,
                                 std::size_t state_bytes, std::size_t max_checkpoints, int device_id,
                                 bool allow_unverified, int slot)
    : identity_(std::move(identity)),
      safetensors_(std::move(safetensors)),
      runner_(runner_opt),
      slot_(slot),
      state_bytes_(state_bytes),
      max_checkpoints_(std::max<std::size_t>(1, max_checkpoints)),
      device_id_(runner_ != nullptr ? runner_->device_id() : device_id),
      allow_unverified_(allow_unverified) {
  if (!safetensors_) {
    throw std::invalid_argument("Glm5LiveSession: non-null Glm5SafetensorsSet is required");
  }
}

void Glm5LiveSession::ensure_backing_unchanged() const {
  if (gguf_) {
    if (gguf_->is_mutated()) {
      throw std::runtime_error("Glm5LiveSession: backing GGUF set was mutated");
    }
    if (!allow_unverified_) {
      if (!gguf_->is_verified()) {
        throw std::runtime_error("Glm5LiveSession: backing GGUF set is unverified or mutated");
      }
      if (!gguf_->fast_stat_unchanged()) {
        (void)gguf_->revalidate_verified();
      }
    } else if (!gguf_->fast_stat_unchanged()) {
      throw std::runtime_error("Glm5LiveSession: unverified backing GGUF stat changed on disk");
    }
    return;
  }
  if (safetensors_) {
    if (safetensors_->is_mutated()) {
      throw std::runtime_error("Glm5LiveSession: backing safetensors set was mutated");
    }
    if (!allow_unverified_) {
      if (!safetensors_->is_verified()) {
        throw std::runtime_error("Glm5LiveSession: backing safetensors set is unverified or mutated");
      }
      if (!safetensors_->fast_stat_unchanged()) {
        (void)safetensors_->revalidate_verified();
      }
    } else if (!safetensors_->fast_stat_unchanged()) {
      throw std::runtime_error("Glm5LiveSession: unverified backing safetensors stat changed on disk");
    }
    return;
  }
  throw std::runtime_error("Glm5LiveSession: missing backing checkpoint set");
}

bool Glm5LiveSession::backing_valid_fast() const noexcept {
  if (allow_unverified_) return false;
  if (gguf_) {
    return !gguf_->is_mutated() && gguf_->is_verified() && gguf_->fast_stat_unchanged();
  }
  if (safetensors_) {
    return !safetensors_->is_mutated() && safetensors_->is_verified() && safetensors_->fast_stat_unchanged();
  }
  return false;
}

void Glm5LiveSession::reset() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  committed_tokens_.clear();
  checkpoints_.clear();
  pinned_root_len_.reset();
  last_restored_bytes_ = 0;
  last_restore_seconds_ = 0.0;
  if (runner_ != nullptr) {
    runner_->reset_slot(slot_);
  }
}

void Glm5LiveSession::reset_for_namespace(std::string cache_namespace) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  reset();
  identity_.cache_namespace = std::move(cache_namespace);
}

void Glm5LiveSession::set_identity_namespace(std::string cache_namespace) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (identity_.cache_namespace != cache_namespace) {
    committed_tokens_.clear();
    checkpoints_.clear();
    pinned_root_len_.reset();
    identity_.cache_namespace = std::move(cache_namespace);
  }
}

void Glm5LiveSession::clear_metadata() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  committed_tokens_.clear();
  checkpoints_.clear();
  pinned_root_len_.reset();
  last_restored_bytes_ = 0;
  last_restore_seconds_ = 0.0;
}

void Glm5LiveSession::save_checkpoint(bool pin_root) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (allow_unverified_) return;
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  ensure_backing_unchanged();
  if (runner_ == nullptr) {
    throw std::logic_error("Glm5LiveSession::save_checkpoint: session has no attached CUDA runner");
  }
  sync_committed_from_runner();
  if (committed_tokens_.empty()) return;
  Glm5StateCheckpoint ckpt = runner_->capture_checkpoint_slot(slot_);
  const std::size_t key = ckpt.tokens.size();
  checkpoints_.insert_or_assign(key, std::move(ckpt));
  if (pin_root) {
    pinned_root_len_ = key;
  }
  while (checkpoints_.size() > max_checkpoints_) {
    auto victim = checkpoints_.begin();
    if (pinned_root_len_ && victim->first == *pinned_root_len_ && checkpoints_.size() > 1) {
      ++victim;
    }
    checkpoints_.erase(victim);
  }
}

void Glm5LiveSession::sync_committed_from_runner() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (runner_ == nullptr) return;
  const auto live = runner_->committed_tokens_slot(slot_);
  committed_tokens_.assign(live.begin(), live.end());
}

std::size_t Glm5LiveSession::restorable_prefix_len(std::size_t max_prefix_len) const noexcept {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (!backing_valid_fast()) return 0;
  const std::size_t tip = committed_tokens_.size();
  const std::size_t cap = std::min(max_prefix_len, tip);
  if (cap == 0) return 0;
  if (cap == tip && runner_ != nullptr) return tip;
  auto it = checkpoints_.upper_bound(cap);
  if (it == checkpoints_.begin()) return 0;
  --it;
  return it->first;
}

void Glm5LiveSession::truncate(std::size_t new_token_count) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (allow_unverified_) {
    throw std::logic_error("Glm5LiveSession::truncate: prefix cache disabled for unverified checkpoints");
  }
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  ensure_backing_unchanged();
  if (new_token_count == 0 || new_token_count > committed_tokens_.size()) {
    throw std::logic_error("Glm5LiveSession::truncate: invalid prefix length");
  }
  if (new_token_count == committed_tokens_.size() && runner_ != nullptr) {
    const auto live = runner_->committed_tokens_slot(slot_);
    if (live.size() == new_token_count && std::equal(live.begin(), live.end(), committed_tokens_.begin())) {
      last_restored_bytes_ = 0;
      last_restore_seconds_ = 0.0;
      return;
    }
  }
  const auto it = checkpoints_.find(new_token_count);
  if (it == checkpoints_.end()) {
    throw std::logic_error("Glm5LiveSession::truncate: no saved checkpoint at requested prefix length");
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (runner_ != nullptr) {
    runner_->restore_checkpoint_slot(slot_, it->second);
  }
  last_restore_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  last_restored_bytes_ = it->second.byte_size();
  committed_tokens_ = it->second.tokens;
  for (auto erase_it = checkpoints_.upper_bound(new_token_count); erase_it != checkpoints_.end();) {
    erase_it = checkpoints_.erase(erase_it);
  }
}

bool Glm5LiveSession::try_restore_prefix(std::size_t prefix_len) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (allow_unverified_) return false;
  try {
    ensure_backing_unchanged();
  } catch (...) {
    return false;
  }
  if (prefix_len == 0 || prefix_len > committed_tokens_.size()) return false;
  if (prefix_len == committed_tokens_.size() && runner_ != nullptr) {
    const auto live = runner_->committed_tokens_slot(slot_);
    if (live.size() == prefix_len && std::equal(live.begin(), live.end(), committed_tokens_.begin())) {
      last_restored_bytes_ = 0;
      last_restore_seconds_ = 0.0;
      return true;
    }
  }
  if (restorable_prefix_len(prefix_len) != prefix_len) return false;
  try {
    truncate(prefix_len);
  } catch (const std::logic_error&) {
    return false;
  }
  return committed_tokens_.size() == prefix_len;
}

Glm5RuntimeBackend::Glm5RuntimeBackend(const Glm5Config& cfg, std::shared_ptr<const Glm5GgufSet> gguf,
                                       const Glm5VerifiedCheckpoint& checkpoint, Glm5RuntimeBackendConfig backend_cfg)
    : gguf_(std::move(gguf)), cfg_(cfg), checkpoint_(checkpoint), bcfg_(std::move(backend_cfg)) {
  if (!gguf_ || gguf_->is_mutated()) {
    throw std::invalid_argument("Glm5RuntimeBackend: requires an open unmutated Glm5GgufSet");
  }
  init_common(/*from_safetensors=*/false);
}

Glm5RuntimeBackend::Glm5RuntimeBackend(const Glm5Config& cfg, std::shared_ptr<const Glm5SafetensorsSet> safetensors,
                                       const Glm5VerifiedCheckpoint& checkpoint, Glm5RuntimeBackendConfig backend_cfg)
    : safetensors_(std::move(safetensors)), cfg_(cfg), checkpoint_(checkpoint), bcfg_(std::move(backend_cfg)) {
  if (!safetensors_ || safetensors_->is_mutated()) {
    throw std::invalid_argument("Glm5RuntimeBackend: requires an open unmutated Glm5SafetensorsSet");
  }
  init_common(/*from_safetensors=*/true);
}

void Glm5RuntimeBackend::init_common(bool from_safetensors) {
  cfg_.validate();
  if (!bcfg_.model_id.empty()) {
    cfg_.model_name = bcfg_.model_id;
  }
  if (bcfg_.max_ctx <= 0 || bcfg_.prefill_chunk <= 0) {
    throw std::invalid_argument("Glm5RuntimeBackend: max_ctx and prefill_chunk must be positive");
  }
  if (bcfg_.max_batch < 1 || bcfg_.max_batch > kGlm5MaxSupportedBatch) {
    throw std::invalid_argument("Glm5RuntimeBackend: max_batch out of [1, " + std::to_string(kGlm5MaxSupportedBatch) +
                                "]");
  }
  if (bcfg_.kv_cache_mode == "kda_f32_dsa_thermal_q4") {
    bcfg_.thermal_enabled = true;
    if (bcfg_.gear == "dense") bcfg_.gear = "elastic";
  }

  const Glm5CacheProfile cprof = build_cache_profile(bcfg_);
  if (bcfg_.allow_unverified) {
    // Explicit --deep-allow-unverified path: never forge PinnedVerified and keep prefix-cache strictly disabled.
    bcfg_.prefix_cache = false;
    Glm5VerifiedCheckpoint synth_ckpt;
    synth_ckpt.manifest_sha256.fill(0x01u);  // temporary placeholder strictly for profile layout; cleared below
    const std::size_t n_shards = from_safetensors ? safetensors_->shards().size() : gguf_->shards().size();
    synth_ckpt.shard_count = static_cast<std::uint32_t>(std::max<std::size_t>(1, n_shards));
    synth_ckpt.source_format = from_safetensors ? "safetensors" : "gguf";
    synth_ckpt.weight_backing = Glm5WeightBacking::DiskBackedOpenSet;
    synth_ckpt.verified = true;
    worker_profile_ = make_glm5_worker_profile(cfg_, synth_ckpt, cprof, bcfg_.kv_cache_mode, bcfg_.gear,
                                               bcfg_.max_batch, /*enable_phase2_tier_and_park=*/true);
    worker_profile_.capabilities.supports_prefix_cache = false;
    worker_profile_.state_identity.checkpoint.verification_level = ingine::model::VerificationLevel::Unverified;
    worker_profile_.state_identity.checkpoint.weight_manifest_verified = false;
    worker_profile_.state_identity.checkpoint.shard_digests_verified = false;
    worker_profile_.state_identity.checkpoint.shard_set_sha256.fill(0u);
    checkpoint_.verified = false;
    checkpoint_.manifest_sha256.fill(0u);
  } else {
    if (from_safetensors) {
      if (!safetensors_->is_verified()) {
        throw std::invalid_argument("Glm5RuntimeBackend: requires an open verified unmutated Glm5SafetensorsSet");
      }
      checkpoint_.validate();
      if (safetensors_->shards().size() != checkpoint_.shard_count ||
          safetensors_->verified_manifest_sha256() != checkpoint_.manifest_sha256) {
        throw std::invalid_argument("Glm5RuntimeBackend: checkpoint digest disagrees with open Glm5SafetensorsSet");
      }
    } else {
      if (!gguf_->is_verified()) {
        throw std::invalid_argument("Glm5RuntimeBackend: requires an open verified unmutated Glm5GgufSet");
      }
      checkpoint_.validate();
      if (gguf_->shards().size() != checkpoint_.shard_count ||
          gguf_->verified_manifest_sha256() != checkpoint_.manifest_sha256) {
        throw std::invalid_argument("Glm5RuntimeBackend: checkpoint digest disagrees with open Glm5GgufSet");
      }
    }
    worker_profile_ = make_glm5_worker_profile(cfg_, checkpoint_, cprof, bcfg_.kv_cache_mode, bcfg_.gear,
                                               bcfg_.max_batch, /*enable_phase2_tier_and_park=*/true);
  }

  Glm5RunnerConfig rcfg;
  rcfg.device_id = bcfg_.device_id;
  rcfg.max_ctx = bcfg_.max_ctx;
  rcfg.max_batch = bcfg_.max_batch;
  if (bcfg_.kv_cache_mode == "kda_f32_dsa_thermal_q4") {
    rcfg.kv_storage = bcfg_.active_kv_fp8 ? Glm5DsaStorageFormat::FP8_E4M3 : Glm5DsaStorageFormat::BF16;
  } else {
    rcfg.kv_storage = dsa_storage_from_kv_format(cprof.kv_format);
  }
  rcfg.indexer_storage = dsa_storage_from_indexer_format(cprof.indexer_format);
  rcfg.use_quantized_weights = bcfg_.use_quantized_weights;
  rcfg.vram_budget_is_total = bcfg_.vram_budget_is_total;
  rcfg.kv_workspace_reserve_bytes = bcfg_.kv_workspace_reserve_bytes;
  rcfg.tier_config = bcfg_.tier_config;
  rcfg.thermal_enabled = bcfg_.thermal_enabled;
  rcfg.thermal_vram_max_tokens = bcfg_.thermal_vram_max_tokens;
  rcfg.thermal_vram_target_tokens = bcfg_.thermal_vram_target_tokens;
  rcfg.thermal_host_ram_cap_bytes = bcfg_.thermal_host_ram_cap_bytes;

  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  if (from_safetensors) {
    runner_ = std::make_unique<Glm5CudaRunner>(cfg_, *safetensors_, std::move(rcfg));
  } else {
    runner_ = std::make_unique<Glm5CudaRunner>(cfg_, *gguf_, std::move(rcfg));
  }

  const auto est = estimate_residency(cfg_, runner_->slot_dsa_cap(),
                                      glm5_dsa_storage_elem_bytes(runner_->kv_storage_format()),
                                      glm5_dsa_storage_elem_bytes(runner_->indexer_storage_format()));
  if (from_safetensors) {
    session_ = std::make_unique<Glm5LiveSession>(worker_profile_.state_identity, safetensors_, runner_.get(),
                                                 static_cast<std::size_t>(est.total_session_bytes),
                                                 bcfg_.max_checkpoints_per_session, bcfg_.device_id,
                                                 bcfg_.allow_unverified, 0);
  } else {
    session_ = std::make_unique<Glm5LiveSession>(worker_profile_.state_identity, gguf_, runner_.get(),
                                                 static_cast<std::size_t>(est.total_session_bytes),
                                                 bcfg_.max_checkpoints_per_session, bcfg_.device_id,
                                                 bcfg_.allow_unverified, 0);
  }

  batch_slots_.resize(static_cast<std::size_t>(bcfg_.max_batch));
  init_parked_cache();
}

void Glm5RuntimeBackend::init_parked_cache() {
  std::size_t vram_budget = 0;
  if (bcfg_.park_mb > 0) {
    vram_budget = static_cast<std::size_t>(bcfg_.park_mb) << 20;
  } else if (bcfg_.park_mb < 0) {
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      constexpr std::size_t kReserveHeadroom = 4ull << 30;
      constexpr std::size_t kAutoCap = 3ull << 30;
      if (free_b > kReserveHeadroom) {
        vram_budget = std::min(kAutoCap, free_b - kReserveHeadroom);
      }
    }
  }
  const std::size_t host_budget =
      (bcfg_.park_host_mb > 0) ? (static_cast<std::size_t>(bcfg_.park_host_mb) << 20) : 0ull;
  if (bcfg_.allow_unverified || !bcfg_.prefix_cache) {
    vram_budget = 0;
  }
  parked_cache_ = std::make_unique<Glm5ParkedCache>(vram_budget, bcfg_.allow_unverified ? 0ull : host_budget,
                                                    make_cuda_glm5_parked_allocator(bcfg_.device_id));
}

void Glm5RuntimeBackend::ensure_backing_unchanged() const {
  if (gguf_) {
    if (gguf_->is_mutated()) {
      throw std::runtime_error("Glm5RuntimeBackend: backing GGUF set invalidated");
    }
    if (!bcfg_.allow_unverified) {
      if (!gguf_->is_verified()) {
        throw std::runtime_error("Glm5RuntimeBackend: backing GGUF set invalidated");
      }
      if (!gguf_->fast_stat_unchanged()) {
        (void)gguf_->revalidate_verified();
      }
    } else if (!gguf_->fast_stat_unchanged()) {
      throw std::runtime_error("Glm5RuntimeBackend: unverified backing GGUF stat changed on disk");
    }
    return;
  }
  if (safetensors_) {
    if (safetensors_->is_mutated()) {
      throw std::runtime_error("Glm5RuntimeBackend: backing safetensors set invalidated");
    }
    if (!bcfg_.allow_unverified) {
      if (!safetensors_->is_verified()) {
        throw std::runtime_error("Glm5RuntimeBackend: backing safetensors set invalidated");
      }
      if (!safetensors_->fast_stat_unchanged()) {
        (void)safetensors_->revalidate_verified();
      }
    } else if (!safetensors_->fast_stat_unchanged()) {
      throw std::runtime_error("Glm5RuntimeBackend: unverified backing safetensors stat changed on disk");
    }
    return;
  }
  throw std::runtime_error("Glm5RuntimeBackend: missing backing checkpoint set");
}

bool Glm5RuntimeBackend::park_slot_state(int slot, const ingine::model::BackendStateIdentity& id, bool is_root) {
  if (bcfg_.allow_unverified || !bcfg_.prefix_cache || !parked_cache_) return false;
  if (parked_cache_->vram_budget_bytes() == 0 && parked_cache_->host_budget_bytes() == 0) return false;
  if (!id.is_reusable_with(id)) return false;

  const auto toks = runner_->committed_tokens_slot(slot);
  if (toks.empty()) return false;
  if (parked_cache_->contains_exact(id, toks)) return true;

  const Glm5ParkedBlobLayout layout = compute_glm5_parked_blob_layout(
      cfg_, runner_->active_len_slot(slot), glm5_dsa_storage_elem_bytes(runner_->kv_storage_format()),
      glm5_dsa_storage_elem_bytes(runner_->indexer_storage_format()),
      static_cast<std::uint32_t>(runner_->kv_storage_format()),
      static_cast<std::uint32_t>(runner_->indexer_storage_format()));
  if (layout.total_bytes == 0) return false;

  bool in_vram = false;
  void* ptr = parked_cache_->reserve_vram_buffer(layout.total_bytes);
  if (ptr != nullptr) {
    in_vram = true;
  } else {
    ptr = parked_cache_->reserve_host_buffer(layout.total_bytes);
    if (ptr == nullptr) return false;
  }

  try {
    const Glm5ParkedBlobLayout packed = runner_->pack_slot_to_blob(slot, ptr, in_vram);
    if (in_vram) {
      parked_cache_->record_d2d_park(packed.total_bytes);
    } else {
      parked_cache_->record_d2h_park(packed.total_bytes);
    }
    Glm5ParkedEntry entry;
    entry.identity = id;
    entry.tokens.assign(toks.begin(), toks.end());
    entry.layout = packed;
    entry.payload_ptr = ptr;
    entry.payload_bytes = packed.total_bytes;
    entry.in_vram = in_vram;
    entry.is_root = is_root;
    entry.thermal_active = runner_->slot_thermal_active(slot);
    const auto lpos = runner_->active_logical_positions_slot(slot);
    entry.active_logical_positions.assign(lpos.begin(), lpos.end());
    entry.thermal_store = runner_->slot_thermal_store_clone(slot);
    return parked_cache_->commit_entry(std::move(entry));
  } catch (...) {
    parked_cache_->release_uncommitted_buffer(ptr, layout.total_bytes, in_vram);
    return false;
  }
}

std::size_t Glm5RuntimeBackend::restore_slot_from_parked(int slot, const ingine::model::BackendStateIdentity& id,
                                                         std::span<const std::int32_t> lookup_tokens,
                                                         ingine::model::GenerateStats& stats) {
  if (bcfg_.allow_unverified || !bcfg_.prefix_cache || !parked_cache_ || lookup_tokens.empty()) return 0;
  const auto res = parked_cache_->lookup_longest_prefix(id, lookup_tokens, lookup_tokens.size());
  if (res.entry == nullptr || res.matched_tokens == 0) return 0;

  const auto& e = *res.entry;
  const auto t0 = std::chrono::steady_clock::now();
  runner_->unpack_slot_from_blob(slot, e.payload_ptr, e.in_vram, e.layout, e.tokens, e.active_logical_positions,
                                 e.thermal_active, e.thermal_store);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (e.in_vram) {
    parked_cache_->record_d2d_restore(e.payload_bytes);
  } else {
    parked_cache_->record_h2d_restore(e.payload_bytes);
  }
  stats.reuse = !e.in_vram ? ingine::model::Reuse::HostParked
                           : (e.is_root ? ingine::model::Reuse::RootCheckpoint : ingine::model::Reuse::Parked);
  stats.reused_tokens = static_cast<int>(res.matched_tokens);
  stats.restored_bytes = static_cast<std::uint64_t>(e.payload_bytes);
  stats.restore_seconds = sec;
  return res.matched_tokens;
}

ingine::model::ElasticKvAdmission Glm5RuntimeBackend::check_kv_admission(int prompt_tokens, int max_new_tokens) const {
  return ingine::model::evaluate_elastic_kv_admission(
      prompt_tokens, dense_max_model_len(), max_model_len(), /*strict_dense=*/!elastic_kv_enabled(),
      elastic_kv_enabled(), /*available_host_ram_bytes=*/bcfg_.thermal_host_ram_cap_bytes,
      /*reserve_tokens=*/std::max(1, max_new_tokens));
}

ingine::model::PrefixCacheStats Glm5RuntimeBackend::cache_stats() const {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  return parked_cache_ ? parked_cache_->stats() : ingine::model::PrefixCacheStats{};
}

void Glm5RuntimeBackend::reset_session() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  ensure_backing_unchanged();
  session_->reset();
  for (int s = 0; s < bcfg_.max_batch; ++s) {
    if (s > 0) runner_->reset_slot(s);
    batch_slots_[static_cast<std::size_t>(s)].reset_active();
    batch_slots_[static_cast<std::size_t>(s)].live_id = ingine::model::BackendStateIdentity{};
  }
  if (parked_cache_) {
    parked_cache_->clear();
  }
}

std::unique_ptr<ingine::model::BackendSession> Glm5RuntimeBackend::create_session() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  ensure_backing_unchanged();
  if (safetensors_) {
    return std::make_unique<Glm5LiveSession>(worker_profile_.state_identity, safetensors_, nullptr,
                                             session_->state_bytes(), bcfg_.max_checkpoints_per_session,
                                             bcfg_.device_id, bcfg_.allow_unverified, 0);
  }
  return std::make_unique<Glm5LiveSession>(worker_profile_.state_identity, gguf_, nullptr, session_->state_bytes(),
                                           bcfg_.max_checkpoints_per_session, bcfg_.device_id, bcfg_.allow_unverified,
                                           0);
}

ingine::model::BackendSession* Glm5RuntimeBackend::acquire_session(int slot) {
  if (slot != 0) return nullptr;
  return session_.get();
}

void Glm5RuntimeBackend::release_session(int /*slot*/) {}

bool Glm5RuntimeBackend::can_admit_slot(int prompt_tokens, int max_new_tokens) const {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (prompt_tokens <= 0 || prompt_tokens >= bcfg_.max_ctx) return false;
  (void)max_new_tokens;
  for (const auto& bs : batch_slots_) {
    if (!bs.in_use) return true;
  }
  return false;
}

bool Glm5RuntimeBackend::can_admit_slot(const ingine::model::Prompt& prompt, int max_new_tokens,
                                        const ingine::model::Sampling& /*sampling*/) const {
  if (!prompt.images.empty()) return false;
  return can_admit_slot(static_cast<int>(prompt.ids.size()), max_new_tokens);
}

int Glm5RuntimeBackend::begin_slot_prefill(const ingine::model::Prompt& prompt, int max_new_tokens,
                                           const ingine::model::Sampling& sampling) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  ensure_backing_unchanged();
  ingine::model::validate_request_against_capabilities(capabilities(), max_model_len(), prompt, max_new_tokens,
                                                       sampling);
  for (std::int32_t tok : prompt.ids) {
    if (tok < 0 || tok >= cfg_.vocab_size) {
      throw std::out_of_range("Glm5RuntimeBackend::begin_slot_prefill: prompt token id out of vocab");
    }
  }
  int eff_max_new =
      sampling.forced.empty() ? max_new_tokens : std::min(max_new_tokens, static_cast<int>(sampling.forced.size()));
  const int prompt_len = static_cast<int>(prompt.ids.size());
  if (prompt_len + eff_max_new > bcfg_.max_ctx) {
    eff_max_new = bcfg_.max_ctx - prompt_len;
    if (eff_max_new <= 0) {
      throw std::invalid_argument("Glm5RuntimeBackend::begin_slot_prefill: prompt fills max_ctx completely");
    }
  }

  int slot_id = -1;
  for (int s = 0; s < bcfg_.max_batch; ++s) {
    if (!batch_slots_[static_cast<std::size_t>(s)].in_use) {
      slot_id = s;
      break;
    }
  }
  if (slot_id < 0) return -1;

  if (slot_id == 0 && session_ != nullptr) {
    session_->clear_metadata();
  }

  auto& bs = batch_slots_[static_cast<std::size_t>(slot_id)];
  bs.reset_active();

  const std::string effective_ns =
      !prompt.cache_namespace.empty() ? prompt.cache_namespace : bcfg_.cache_namespace;
  bs.req_id = worker_profile_.state_identity;
  bs.req_id.cache_namespace = effective_ns;

  bs.owned_ids.assign(prompt.ids.begin(), prompt.ids.end());
  bs.sampling = sampling;
  if (!sampling.forced.empty()) {
    bs.forced_owned.assign(sampling.forced.begin(), sampling.forced.end());
    bs.sampling.forced = bs.forced_owned;
  }
  bs.rng.seed(sampling.seed.value_or(bcfg_.default_rng_seed));
  bs.max_new_tokens = eff_max_new;
  bs.allow_reuse = !bcfg_.allow_unverified && bcfg_.prefix_cache && !prompt.bypass_prefix_cache;
  bs.can_save_ckpt = bs.allow_reuse && bs.req_id.is_reusable_with(bs.req_id);
  bs.stats.prompt_tokens = prompt_len;

  std::size_t reused = 0;
  if (bs.allow_reuse && bs.owned_ids.size() > 1) {
    const std::span<const std::int32_t> lookup_span(bs.owned_ids.data(), bs.owned_ids.size() - 1);

    // Check if this slot's live VRAM state already holds an exact extendable prefix.
    std::size_t live_extend_len = 0;
    const auto live_toks = runner_->committed_tokens_slot(slot_id);
    if (!live_toks.empty() && live_toks.size() <= lookup_span.size() &&
        bs.live_id.is_reusable_with(bs.req_id) &&
        ingine::model::prefix_matches_exact(live_toks, lookup_span, live_toks.size())) {
      live_extend_len = live_toks.size();
    }

    // Check 2-tier parked LRU cache without mutating unrelated conversations.
    Glm5ParkedLookupResult parked_res{};
    if (parked_cache_) {
      parked_res = parked_cache_->lookup_longest_prefix(bs.req_id, lookup_span, lookup_span.size());
    }

    if (parked_res.entry != nullptr && parked_res.matched_tokens > live_extend_len) {
      reused = restore_slot_from_parked(slot_id, bs.req_id, lookup_span, bs.stats);
      bs.live_id = bs.req_id;
    } else if (live_extend_len > 0) {
      reused = live_extend_len;
      bs.stats.reuse = ingine::model::Reuse::Extend;
      bs.stats.reused_tokens = static_cast<int>(live_extend_len);
      bs.stats.restored_bytes = 0ull;
      bs.stats.restore_seconds = 0.0;
      bs.live_id = bs.req_id;
    } else {
      runner_->reset_slot(slot_id);
      bs.live_id = bs.req_id;
      bs.stats.reuse = ingine::model::Reuse::None;
      bs.stats.reused_tokens = 0;
      bs.stats.restored_bytes = 0ull;
      bs.stats.restore_seconds = 0.0;
    }
  } else {
    runner_->reset_slot(slot_id);
    bs.live_id = ingine::model::BackendStateIdentity{};
    bs.stats.reuse = ingine::model::Reuse::None;
    bs.stats.reused_tokens = 0;
    bs.stats.restored_bytes = 0ull;
    bs.stats.restore_seconds = 0.0;
  }

  bs.cursor = reused;
  bs.root_pos =
      (bs.can_save_ckpt && prompt.root_prefix_tokens > 0 &&
       static_cast<std::size_t>(prompt.root_prefix_tokens) < bs.owned_ids.size())
          ? static_cast<std::size_t>(prompt.root_prefix_tokens)
          : 0u;
  bs.root_parked = (bs.root_pos == 0 || bs.root_pos <= bs.cursor);
  bs.in_use = true;
  bs.prefill_done = false;
  return slot_id;
}

int Glm5RuntimeBackend::slot_prefill_remaining_tokens(int slot) const {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (slot < 0 || slot >= bcfg_.max_batch) return 0;
  const auto& bs = batch_slots_[static_cast<std::size_t>(slot)];
  if (!bs.in_use || bs.prefill_done) return 0;
  return static_cast<int>(bs.owned_ids.size() - std::min(bs.cursor, bs.owned_ids.size()));
}

int Glm5RuntimeBackend::slot_max_new_tokens(int slot, int requested_max_new) const {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (slot < 0 || slot >= bcfg_.max_batch) return requested_max_new;
  const auto& bs = batch_slots_[static_cast<std::size_t>(slot)];
  if (!bs.in_use || bs.max_new_tokens <= 0) return requested_max_new;
  return std::min(requested_max_new, bs.max_new_tokens);
}

bool Glm5RuntimeBackend::step_slot_prefill(int slot, std::int32_t& first_token, ingine::model::GenerateStats& stats) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  ensure_backing_unchanged();
  if (slot < 0 || slot >= bcfg_.max_batch) {
    throw std::invalid_argument("Glm5RuntimeBackend::step_slot_prefill: slot out of range");
  }
  auto& bs = batch_slots_[static_cast<std::size_t>(slot)];
  if (!bs.in_use || bs.prefill_done) {
    throw std::logic_error("Glm5RuntimeBackend::step_slot_prefill: slot is not in prefill state");
  }

  const std::size_t S = bs.owned_ids.size();
  int eff_chunk = bcfg_.prefill_chunk;
  if (runner_->thermal_enabled()) {
    eff_chunk = std::min(eff_chunk, std::max(1, runner_->slot_dsa_cap() / 2));
  }
  std::size_t chunk_len = std::min(static_cast<std::size_t>(eff_chunk), S - bs.cursor);
  if (!bs.root_parked && bs.cursor < bs.root_pos && bs.cursor + chunk_len > bs.root_pos) {
    chunk_len = bs.root_pos - bs.cursor;
  }
  const bool is_final = (bs.cursor + chunk_len >= S);
  const std::span<const std::int32_t> slice(bs.owned_ids.data() + bs.cursor, chunk_len);

  const auto t0 = std::chrono::steady_clock::now();
  if (!is_final) {
    (void)runner_->forward_chunk_slot(slot, slice, true, false);
    bs.cursor += chunk_len;
    if (!bs.root_parked && bs.cursor == bs.root_pos) {
      if (bs.can_save_ckpt) {
        (void)park_slot_state(slot, bs.req_id, /*is_root=*/true);
      }
      bs.root_parked = true;
    }
    bs.prefill_work_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return false;
  }

  const std::vector<float> logits = runner_->forward_chunk_slot(slot, slice, true, true);
  bs.cursor += chunk_len;
  if (bs.can_save_ckpt) {
    (void)park_slot_state(slot, bs.req_id, /*is_root=*/false);
  }
  bs.prefill_work_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const std::int32_t forced_t = bs.sampling.forced.empty() ? -1 : bs.sampling.forced[0];
  first_token = sample_next_token(logits, bs.sampling, bs.rng, forced_t);
  if (first_token < 0 || first_token >= cfg_.vocab_size) {
    throw std::out_of_range("Glm5RuntimeBackend::step_slot_prefill: forced token id out of vocab");
  }
  if (bs.sampling.logit_masker) {
    bs.sampling.logit_masker->advance(first_token);
  }
  bs.stats.prefill_seconds = bs.prefill_work_seconds;
  bs.stats.kv_mode = runner_->slot_thermal_active(slot) ? "elastic-arm3" : "dense";
  bs.stats.elastic_compactions = runner_->slot_thermal_compactions(slot);
  bs.stats.elastic_parked_ram_bytes = runner_->slot_thermal_ram_bytes(slot);
  bs.generated_steps = 1;
  bs.prefill_done = true;
  stats = bs.stats;
  return true;
}

int Glm5RuntimeBackend::start_slot(const ingine::model::Prompt& prompt, int max_new_tokens,
                                   const ingine::model::Sampling& sampling, std::int32_t& first_token,
                                   ingine::model::GenerateStats& stats) {
  const int slot = begin_slot_prefill(prompt, max_new_tokens, sampling);
  if (slot < 0) return -1;
  try {
    while (!step_slot_prefill(slot, first_token, stats)) {
    }
    return slot;
  } catch (...) {
    release_slot(slot);
    throw;
  }
}

void Glm5RuntimeBackend::step_slots(std::span<const ingine::model::BatchSlotStep> inputs,
                                    std::span<std::int32_t> out_tokens) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  ensure_backing_unchanged();
  if (inputs.empty()) return;
  if (out_tokens.size() < inputs.size()) {
    throw std::invalid_argument("Glm5RuntimeBackend::step_slots: out_tokens smaller than inputs");
  }

  const int V = cfg_.vocab_size;
  const std::size_t B = inputs.size();
  std::vector<int> slot_ids(B);
  std::vector<std::int32_t> in_toks(B);
  for (std::size_t i = 0; i < B; ++i) {
    const int sid = inputs[i].slot;
    if (sid < 0 || sid >= bcfg_.max_batch) {
      throw std::invalid_argument("Glm5RuntimeBackend::step_slots: slot out of range");
    }
    const auto& bs = batch_slots_[static_cast<std::size_t>(sid)];
    if (!bs.in_use || !bs.prefill_done) {
      throw std::logic_error("Glm5RuntimeBackend::step_slots: slot is not active in decode phase");
    }
    slot_ids[i] = sid;
    in_toks[i] = inputs[i].token;
  }

  const std::vector<float> logits_bv = runner_->forward_batched_decode_slots(slot_ids, in_toks);
  for (std::size_t i = 0; i < B; ++i) {
    auto& bs = batch_slots_[static_cast<std::size_t>(slot_ids[i])];
    const std::span<const float> row_logits(logits_bv.data() + i * static_cast<std::size_t>(V),
                                            static_cast<std::size_t>(V));
    const std::int32_t forced_t =
        (!bs.sampling.forced.empty() && bs.generated_steps < static_cast<int>(bs.sampling.forced.size()))
            ? bs.sampling.forced[static_cast<std::size_t>(bs.generated_steps)]
            : -1;
    const std::int32_t next_tok = sample_next_token(row_logits, bs.sampling, bs.rng, forced_t);
    if (next_tok < 0 || next_tok >= V) {
      throw std::out_of_range("Glm5RuntimeBackend::step_slots: forced token id out of vocab");
    }
    if (bs.sampling.logit_masker) {
      bs.sampling.logit_masker->advance(next_tok);
    }
    out_tokens[i] = next_tok;
    ++bs.generated_steps;
  }
}

void Glm5RuntimeBackend::release_slot(int slot) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (slot < 0 || slot >= bcfg_.max_batch) return;
  auto& bs = batch_slots_[static_cast<std::size_t>(slot)];
  if (bs.in_use && bs.prefill_done && bs.can_save_ckpt) {
    try {
      Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
      (void)park_slot_state(slot, bs.req_id, /*is_root=*/false);
    } catch (...) {
      // Best-effort parking on slot retirement; never throw from release_slot.
    }
  }
  bs.reset_active();
}

std::int32_t Glm5RuntimeBackend::sample_next_token(std::span<const float> logits,
                                                   const ingine::model::Sampling& sampling,
                                                   std::mt19937_64& rng,
                                                   std::int32_t forced_token) const {
  const int V = cfg_.vocab_size;
  if (static_cast<int>(logits.size()) != V) {
    throw std::invalid_argument("Glm5RuntimeBackend::sample_next_token: logit length != vocab_size");
  }
  auto is_banned = [&](std::int32_t tok) {
    return std::find(sampling.banned_tokens.begin(), sampling.banned_tokens.end(), tok) !=
           sampling.banned_tokens.end();
  };

  std::vector<std::uint32_t> mask_words;
  bool use_mask = false;
  if (sampling.logit_masker && sampling.logit_masker->is_active() && sampling.logit_masker->vocab_size() == V) {
    mask_words.assign(sampling.logit_masker->mask_words(), 0u);
    use_mask = sampling.logit_masker->fill_mask(mask_words.data(), mask_words.size());
  }
  const std::span<const std::uint32_t> mask_span =
      use_mask ? std::span<const std::uint32_t>(mask_words) : std::span<const std::uint32_t>{};

  auto emit_lp = [&](std::int32_t chosen) {
    if (sampling.logprobs && sampling.on_logprob) {
      sampling.on_logprob(ingine::model::compute_token_logprob(
          logits, chosen, sampling.top_logprobs, sampling.banned_tokens, mask_span));
    }
  };

  if (forced_token >= 0) {
    if (forced_token >= V) {
      throw std::out_of_range("Glm5RuntimeBackend: forced token id out of vocab");
    }
    emit_lp(forced_token);
    return forced_token;
  }

  auto is_masked = [&](int tok) -> bool {
    if (is_banned(tok)) return true;
    if (use_mask) {
      const std::size_t w = static_cast<std::size_t>(tok) >> 5;
      const std::uint32_t bit = 1u << (static_cast<std::uint32_t>(tok) & 31u);
      if ((mask_words[w] & bit) == 0u) return true;
    }
    return false;
  };

  for (int i = 0; i < V; ++i) {
    if (!std::isfinite(logits[i])) {
      throw std::runtime_error("Glm5RuntimeBackend: non-finite logit encountered at token index " + std::to_string(i));
    }
  }

  if (sampling.temperature <= 0.0f) {
    int best_id = -1;
    float best_val = 0.0f;
    for (int i = 0; i < V; ++i) {
      if (is_masked(i)) continue;
      if (best_id < 0 || logits[i] > best_val) {
        best_id = i;
        best_val = logits[i];
      }
    }
    if (best_id < 0) {
      throw std::invalid_argument("Glm5RuntimeBackend: all vocabulary tokens banned or masked");
    }
    emit_lp(best_id);
    return best_id;
  }

  std::vector<std::pair<int, float>> cands;
  cands.reserve(static_cast<std::size_t>(V));
  const float inv_t = 1.0f / sampling.temperature;
  for (int i = 0; i < V; ++i) {
    if (!is_masked(i)) {
      cands.emplace_back(i, logits[i] * inv_t);
    }
  }
  if (cands.empty()) {
    throw std::invalid_argument("Glm5RuntimeBackend: all vocabulary tokens banned or masked");
  }

  const int k = (sampling.top_k > 0 && sampling.top_k < static_cast<int>(cands.size()))
                    ? sampling.top_k
                    : static_cast<int>(cands.size());
  std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                    [](const auto& a, const auto& b) {
                      return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
                    });
  cands.resize(static_cast<std::size_t>(k));

  const double max_s = static_cast<double>(cands[0].second);
  std::vector<double> probs(cands.size());
  double sum_p = 0.0;
  for (std::size_t i = 0; i < cands.size(); ++i) {
    probs[i] = std::exp(static_cast<double>(cands[i].second) - max_s);
    sum_p += probs[i];
  }
  for (double& p : probs) p /= sum_p;

  std::size_t keep = cands.size();
  if (sampling.top_p > 0.0f && sampling.top_p < 1.0f) {
    double cum = 0.0;
    keep = 0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
      cum += probs[i];
      ++keep;
      if (cum >= static_cast<double>(sampling.top_p)) break;
    }
  }

  double norm_keep = 0.0;
  for (std::size_t i = 0; i < keep; ++i) norm_keep += probs[i];
  const double u = std::uniform_real_distribution<double>(0.0, norm_keep)(rng);
  double acc = 0.0;
  std::int32_t chosen = cands[0].first;
  for (std::size_t i = 0; i < keep; ++i) {
    acc += probs[i];
    if (u <= acc || i + 1 == keep) {
      chosen = cands[i].first;
      break;
    }
  }
  emit_lp(chosen);
  return chosen;
}

ingine::model::GenerateStats Glm5RuntimeBackend::generate(
    std::span<const std::int32_t> prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  return generate(ingine::model::Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens, {});
}

ingine::model::GenerateStats Glm5RuntimeBackend::generate(
    const ingine::model::Prompt& prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  return generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, ingine::model::PrefillCallback{});
}

ingine::model::GenerateStats Glm5RuntimeBackend::generate(
    const ingine::model::Prompt& prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
    const ingine::model::PrefillCallback& on_prefill) {
  ingine::model::BackendRequest req;
  req.prompt = prompt;
  req.use_prefix_cache = bcfg_.prefix_cache && !prompt.bypass_prefix_cache;
  req.cache_namespace = prompt.cache_namespace;
  return generate_request(req, max_new_tokens, sampling, stop_ids, on_tokens, on_prefill);
}

ingine::model::GenerateStats Glm5RuntimeBackend::generate_request(
    const ingine::model::BackendRequest& req, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
    const ingine::model::PrefillCallback& on_prefill) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (!batch_slots_.empty() && batch_slots_[0].in_use) {
    throw std::logic_error("Glm5RuntimeBackend::generate_request: slot 0 is currently in use by batched prefill/decode");
  }
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  ensure_backing_unchanged();
  ingine::model::validate_request_against_capabilities(capabilities(), max_model_len(), req.prompt, max_new_tokens,
                                                       sampling);
  if (!req.token_mask.empty()) {
    throw std::invalid_argument("Glm5RuntimeBackend: non-empty token_mask is not supported");
  }
  for (std::int32_t tok : req.prompt.ids) {
    if (tok < 0 || tok >= cfg_.vocab_size) {
      throw std::out_of_range("Glm5RuntimeBackend: prompt token id out of vocab");
    }
  }
  if (!batch_slots_.empty()) {
    batch_slots_[0].live_id = ingine::model::BackendStateIdentity{};
  }

  int eff_max_new =
      sampling.forced.empty() ? max_new_tokens : std::min(max_new_tokens, static_cast<int>(sampling.forced.size()));
  const int prompt_len = static_cast<int>(req.prompt.ids.size());
  if (prompt_len + eff_max_new > bcfg_.max_ctx) {
    eff_max_new = bcfg_.max_ctx - prompt_len;
    if (eff_max_new <= 0) {
      throw std::invalid_argument("Glm5RuntimeBackend: prompt fills max_ctx completely");
    }
  }

  ingine::model::GenerateStats stats;
  stats.prompt_tokens = prompt_len;

  const bool allow_save = !bcfg_.allow_unverified && bcfg_.prefix_cache && !req.prompt.bypass_prefix_cache;
  const bool allow_restore = allow_save && req.use_prefix_cache;
  const std::string effective_ns =
      !req.cache_namespace.empty()
          ? req.cache_namespace
          : (!req.prompt.cache_namespace.empty() ? req.prompt.cache_namespace : bcfg_.cache_namespace);

  ingine::model::BackendStateIdentity req_id = worker_profile_.state_identity;
  req_id.cache_namespace = effective_ns;

  std::size_t reused = 0;
  if (allow_restore && req.prompt.ids.size() > 1) {
    const auto lookup_span = req.prompt.ids.first(req.prompt.ids.size() - 1);
    ingine::model::SessionLookupQuery q;
    q.identity = req_id;
    q.prompt_ids = lookup_span;
    q.use_prefix_cache = true;
    const auto live_res = ingine::model::lookup_session_prefix(*session_, q);

    Glm5ParkedLookupResult parked_res{};
    if (parked_cache_) {
      parked_res = parked_cache_->lookup_longest_prefix(req_id, lookup_span, lookup_span.size());
    }

    const std::size_t live_len = live_res.hit ? live_res.reused_tokens : 0u;
    const std::size_t parked_len = (parked_res.entry != nullptr) ? parked_res.matched_tokens : 0u;

    if (parked_len > live_len) {
      reused = restore_slot_from_parked(0, req_id, lookup_span, stats);
      if (reused == 0) {
        session_->reset_for_namespace(effective_ns);
      } else {
        // Clear stale live-session checkpoints/metadata (including same-namespace checkpoints from
        // the evicted conversation) before re-syncing committed tokens from the restored slot.
        session_->clear_metadata();
        session_->set_identity_namespace(effective_ns);
        session_->sync_committed_from_runner();
      }
    } else if (live_res.hit) {
      const auto res = ingine::model::restore_session_prefix(*session_, q);
      if (res.hit) {
        reused = res.reused_tokens;
        stats.reuse = res.reuse;
        stats.reused_tokens = static_cast<int>(reused);
        if (res.reuse == ingine::model::Reuse::Checkpoint) {
          stats.restored_bytes = session_->last_restored_bytes();
          stats.restore_seconds = session_->last_restore_seconds();
        }
      } else {
        session_->reset_for_namespace(effective_ns);
      }
    } else {
      session_->reset_for_namespace(effective_ns);
    }
  } else {
    session_->reset_for_namespace(effective_ns);
  }

  const std::size_t root_pos =
      (allow_save && req.prompt.root_prefix_tokens > 0 &&
       static_cast<std::size_t>(req.prompt.root_prefix_tokens) < req.prompt.ids.size())
          ? static_cast<std::size_t>(req.prompt.root_prefix_tokens)
          : 0;
  const bool need_root_ckpt = (root_pos > 0 && root_pos > reused && session_->restorable_prefix_len(root_pos) != root_pos);

  int eff_chunk = bcfg_.prefill_chunk;
  if (runner_->thermal_enabled()) {
    eff_chunk = std::min(eff_chunk, std::max(1, runner_->slot_dsa_cap() / 2));
  }

  const auto t_prefill0 = std::chrono::steady_clock::now();
  std::vector<float> cur_logits;
  std::size_t cursor = reused;
  while (cursor < req.prompt.ids.size()) {
    std::size_t chunk_len = std::min(static_cast<std::size_t>(eff_chunk), req.prompt.ids.size() - cursor);
    if (need_root_ckpt && cursor < root_pos && cursor + chunk_len > root_pos) {
      chunk_len = root_pos - cursor;
    }
    const bool is_final_chunk = (cursor + chunk_len >= req.prompt.ids.size());
    if (is_final_chunk) {
      cur_logits = runner_->forward_chunk_last_logits(req.prompt.ids.subspan(cursor, chunk_len));
    } else {
      runner_->forward_chunk_no_logits(req.prompt.ids.subspan(cursor, chunk_len));
    }
    cursor += chunk_len;
    if (need_root_ckpt && cursor == root_pos) {
      session_->save_checkpoint(/*pin_root=*/true);
      (void)park_slot_state(0, req_id, /*is_root=*/true);
    }
  }
  if (allow_save) {
    session_->save_checkpoint();
    (void)park_slot_state(0, req_id, /*is_root=*/false);
  } else {
    session_->sync_committed_from_runner();
  }
  stats.prefill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefill0).count();
  stats.kv_mode = runner_->slot_thermal_active(0) ? "elastic-arm3" : "dense";
  stats.elastic_compactions = runner_->slot_thermal_compactions(0);
  stats.elastic_parked_ram_bytes = runner_->slot_thermal_ram_bytes(0);

  if (on_prefill) on_prefill(stats);

  ingine::model::StopChannelTracker stop_tracker(sampling.stop_channel);
  stop_tracker.prime(req.prompt.ids);
  auto is_stop = [&](std::int32_t tok) {
    return stop_tracker.should_stop(tok, stop_ids);
  };
  ingine::model::LoopDetectorConfig loop_cfg = sampling.loop_guard;
  loop_cfg.backend_supports_ban = true;
  loop_cfg.backend_supports_rollback = false;
  ingine::model::ExactTokenLoopDetector loop_det(loop_cfg);
  ingine::model::Sampling step_sampling = sampling;
  std::optional<std::int32_t> pending_ban;
  std::mt19937_64 rng(sampling.seed.value_or(bcfg_.default_rng_seed));

  const auto t_decode0 = std::chrono::steady_clock::now();
  auto check_loop = [&](std::int32_t tok) -> bool {
    if (!loop_cfg.enabled()) return false;
    const auto dec = loop_det.push(tok, {stop_tracker.in_thinking(), false, false});
    if (!dec.triggered) return false;
    ++stats.loop_events;
    stats.loop_witness = dec.witness;
    stats.loop_bans_applied = loop_det.bans_applied();
    stats.loop_rollbacks_applied = loop_det.rollbacks_applied();
    if (dec.ban_token.has_value()) pending_ban = dec.ban_token;
    if (dec.should_stop) {
      stats.stopped_by_loop = true;
      return true;
    }
    return false;
  };

  ingine::model::NgramDraftConfig nd_cfg = bcfg_.ngram_draft;
  if (sampling.ngram_draft_policy.has_value()) {
    nd_cfg.policy = *sampling.ngram_draft_policy;
  }
  const bool use_ngram_draft =
      nd_cfg.enabled() && !sampling.disable_ngram_draft && !sampling.logit_masker && !runner_->slot_thermal_active(0);
  ingine::model::SuffixNgramDrafter drafter(use_ngram_draft ? nd_cfg : ingine::model::NgramDraftConfig{});
  if (use_ngram_draft) {
    drafter.prime(req.prompt.ids);
  }

  std::array<std::int32_t, ingine::model::kNgramDraftMaxGamma> draft_buf{};
  std::vector<std::int32_t> verify_in;
  int step = 0;
  bool have_anchor = false;
  std::int32_t anchor_tok = 0;

  while (step < eff_max_new) {
    if (!have_anchor) {
      const std::int32_t forced_t =
          sampling.forced.empty() ? -1 : sampling.forced[static_cast<std::size_t>(step)];
      if (forced_t < 0 && pending_ban.has_value()) {
        step_sampling.banned_tokens.push_back(*pending_ban);
        anchor_tok = sample_next_token(cur_logits, step_sampling, rng, forced_t);
        step_sampling.banned_tokens.pop_back();
        pending_ban.reset();
      } else {
        anchor_tok = sample_next_token(cur_logits, sampling, rng, forced_t);
        pending_ban.reset();
      }
      if (anchor_tok < 0 || anchor_tok >= cfg_.vocab_size) {
        throw std::out_of_range("Glm5RuntimeBackend: forced token id out of vocab");
      }
      if (sampling.logit_masker) {
        sampling.logit_masker->advance(anchor_tok);
      }
      ++step;
      stats.generated_tokens = step;
      const std::int32_t emitted[1] = {anchor_tok};
      const bool keep_going = on_tokens ? on_tokens(emitted) : true;
      if (!keep_going || is_stop(anchor_tok) || check_loop(anchor_tok) || step >= eff_max_new ||
          static_cast<int>(runner_->committed_tokens().size()) >= bcfg_.max_ctx) {
        break;
      }
      if (use_ngram_draft) drafter.append(anchor_tok);
      have_anchor = true;
    }

    const int remaining = eff_max_new - step;
    const int ctx_room = bcfg_.max_ctx - static_cast<int>(runner_->committed_tokens().size());
    int k = 0;
    if (use_ngram_draft && !pending_ban.has_value() && remaining >= 2 && ctx_room >= 2) {
      const int max_k = std::min({remaining - 1, ctx_room - 1, ingine::model::kNgramDraftMaxGamma});
      k = drafter.propose(max_k, draft_buf, /*active_concurrency=*/1);
    }

    if (k <= 0) {
      // Zero-throwaway miss bypass: standard 1-token decode.
      const std::int32_t step_in[1] = {anchor_tok};
      cur_logits = runner_->forward_chunk_last_logits(step_in);
      session_->sync_committed_from_runner();
      have_anchor = false;
      continue;
    }

    // Lossless W = 1 + k verification with exact checkpoint rollback on partial accept.
    const int pos_before = static_cast<int>(runner_->committed_tokens().size());
    const Glm5StateCheckpoint pre_snap = runner_->capture_checkpoint();
    verify_in.resize(static_cast<std::size_t>(1 + k));
    verify_in[0] = anchor_tok;
    for (int j = 0; j < k; ++j) verify_in[static_cast<std::size_t>(1 + j)] = draft_buf[static_cast<std::size_t>(j)];
    const std::vector<float> verify_logits = runner_->forward_chunk(verify_in);

    ingine::model::NgramVerifySampling vsamp;
    vsamp.temperature = sampling.temperature;
    vsamp.top_p = sampling.top_p;
    vsamp.top_k = sampling.top_k;
    vsamp.banned_tokens = sampling.banned_tokens;
    vsamp.want_logprobs = sampling.logprobs && static_cast<bool>(sampling.on_logprob);
    vsamp.top_logprobs = sampling.top_logprobs;
    if (!sampling.forced.empty() && static_cast<std::size_t>(step) < sampling.forced.size()) {
      vsamp.forced_remaining = sampling.forced.subspan(static_cast<std::size_t>(step));
    }

    const ingine::model::NgramVerifyResult vres = ingine::model::verify_ngram_drafts(
        std::span<const std::int32_t>(draft_buf.data(), static_cast<std::size_t>(k)), verify_logits,
        cfg_.vocab_size, vsamp, rng);

    drafter.record_verification(k, vres.accepted);
    stats.spec_rounds += 1;
    stats.spec_accepted += vres.accepted;

    std::array<std::int32_t, ingine::model::kNgramDraftMaxGamma + 1> emit_buf{};
    int take = 0;
    bool stopped = false;
    for (int j = 0; j < vres.count && step < eff_max_new; ++j) {
      const std::int32_t tok = vres.emitted[static_cast<std::size_t>(j)];
      if (vsamp.want_logprobs) sampling.on_logprob(vres.logprobs[static_cast<std::size_t>(j)]);
      emit_buf[static_cast<std::size_t>(take++)] = tok;
      ++step;
      if (is_stop(tok) || check_loop(tok)) {
        stopped = true;
        break;
      }
    }
    stats.generated_tokens = step;
    const bool keep_going =
        (take > 0 && on_tokens)
            ? on_tokens(std::span<const std::int32_t>(emit_buf.data(), static_cast<std::size_t>(take)))
            : true;
    const int post_commit_pos = pos_before + 1 + vres.accepted;
    if (!keep_going || stopped || step >= eff_max_new || post_commit_pos >= bcfg_.max_ctx) {
      if (!vres.all_accepted || take < vres.count) {
        runner_->restore_checkpoint(pre_snap);
      }
      session_->sync_committed_from_runner();
      break;
    }

    for (int j = 0; j < take; ++j) drafter.append(emit_buf[static_cast<std::size_t>(j)]);

    if (vres.all_accepted) {
      session_->sync_committed_from_runner();
      anchor_tok = emit_buf[static_cast<std::size_t>(take - 1)];
      have_anchor = true;
    } else {
      runner_->restore_checkpoint(pre_snap);
      verify_in.resize(static_cast<std::size_t>(1 + vres.accepted + 1));
      verify_in[0] = anchor_tok;
      for (int j = 0; j < vres.accepted; ++j) {
        verify_in[static_cast<std::size_t>(1 + j)] = draft_buf[static_cast<std::size_t>(j)];
      }
      verify_in[static_cast<std::size_t>(1 + vres.accepted)] = emit_buf[static_cast<std::size_t>(take - 1)];
      cur_logits = runner_->forward_chunk_last_logits(verify_in);
      session_->sync_committed_from_runner();
      have_anchor = false;
    }
  }
  if (use_ngram_draft) {
    stats.ngram_draft = drafter.telemetry();
  }
  if (allow_save) {
    session_->save_checkpoint();
    (void)park_slot_state(0, req_id, /*is_root=*/false);
  } else {
    session_->sync_committed_from_runner();
  }
  stats.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_decode0).count();
  stats.kv_mode = runner_->slot_thermal_active(0) ? "elastic-arm3" : "dense";
  stats.elastic_compactions = runner_->slot_thermal_compactions(0);
  stats.elastic_parked_ram_bytes = runner_->slot_thermal_ram_bytes(0);
  return stats;
}

void Glm5RuntimeBackend::evaluate_teacher_forced_impl(std::span<const std::int32_t> token_ids,
                                                      std::span<const int> capture_positions, bool use_prefix_cache,
                                                      const std::string& cache_namespace,
                                                      const ingine::model::LogitCallback& on_logits,
                                                      std::span<const std::uint8_t> token_mask,
                                                      bool bypass_prefix_cache) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (!batch_slots_.empty() && batch_slots_[0].in_use) {
    throw std::logic_error(
        "Glm5RuntimeBackend::evaluate_teacher_forced: slot 0 is currently in use by batched prefill/decode");
  }
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  ensure_backing_unchanged();
  if (!token_mask.empty()) {
    throw std::invalid_argument("Glm5RuntimeBackend::evaluate_teacher_forced: token_mask is not supported");
  }
  if (token_ids.empty()) {
    throw std::invalid_argument("Glm5RuntimeBackend::evaluate_teacher_forced: token_ids cannot be empty");
  }
  if (static_cast<int>(token_ids.size()) > bcfg_.max_ctx) {
    throw std::invalid_argument("Glm5RuntimeBackend::evaluate_teacher_forced: token_ids exceed max_ctx");
  }
  for (std::int32_t tok : token_ids) {
    if (tok < 0 || tok >= cfg_.vocab_size) {
      throw std::out_of_range("Glm5RuntimeBackend::evaluate_teacher_forced: token id out of vocab");
    }
  }
  if (!batch_slots_.empty()) {
    batch_slots_[0].live_id = ingine::model::BackendStateIdentity{};
  }
  int min_cap_pos = static_cast<int>(token_ids.size());
  for (int pos : capture_positions) {
    if (pos < 0 || pos >= static_cast<int>(token_ids.size())) {
      throw std::out_of_range("Glm5RuntimeBackend::evaluate_teacher_forced: capture_position out of range");
    }
    min_cap_pos = std::min(min_cap_pos, pos);
  }

  const bool allow_save = !bcfg_.allow_unverified && bcfg_.prefix_cache && !bypass_prefix_cache;
  const bool allow_restore = allow_save && use_prefix_cache;
  const std::string effective_ns = cache_namespace.empty() ? bcfg_.cache_namespace : cache_namespace;

  std::size_t reused = 0;
  if (allow_restore && min_cap_pos > 0) {
    ingine::model::SessionLookupQuery q;
    q.identity = worker_profile_.state_identity;
    q.identity.cache_namespace = effective_ns;
    q.prompt_ids = token_ids.first(static_cast<std::size_t>(min_cap_pos));
    q.use_prefix_cache = true;
    const auto res = ingine::model::restore_session_prefix(*session_, q);
    if (res.hit) {
      reused = res.reused_tokens;
    } else {
      session_->reset_for_namespace(effective_ns);
    }
  } else {
    session_->reset_for_namespace(effective_ns);
  }

  std::vector<int> sorted_caps(capture_positions.begin(), capture_positions.end());
  std::sort(sorted_caps.begin(), sorted_caps.end());
  std::size_t cap_idx = 0;

  int eff_chunk = bcfg_.prefill_chunk;
  if (runner_->thermal_enabled()) {
    eff_chunk = std::min(eff_chunk, std::max(1, runner_->slot_dsa_cap() / 2));
  }

  std::size_t cursor = reused;
  while (cursor < token_ids.size()) {
    const std::size_t chunk_len = std::min(static_cast<std::size_t>(eff_chunk), token_ids.size() - cursor);
    const int chunk_start = static_cast<int>(cursor);
    const int chunk_end = static_cast<int>(cursor + chunk_len);
    const bool need_logits =
        (cap_idx < sorted_caps.size() && sorted_caps[cap_idx] >= chunk_start && sorted_caps[cap_idx] < chunk_end);
    if (need_logits) {
      const std::vector<float> logits = runner_->forward_chunk(token_ids.subspan(cursor, chunk_len));
      while (cap_idx < sorted_caps.size() && sorted_caps[cap_idx] < chunk_end) {
        const int pos = sorted_caps[cap_idx];
        const std::size_t row = static_cast<std::size_t>(pos - chunk_start);
        if (on_logits) {
          const float* row_ptr = logits.data() + row * static_cast<std::size_t>(cfg_.vocab_size);
          on_logits(ingine::model::LogitStep{pos, std::span<const float>(row_ptr, cfg_.vocab_size)});
        }
        ++cap_idx;
      }
    } else {
      (void)runner_->forward_chunk_last_logits(token_ids.subspan(cursor, chunk_len));
    }
    cursor += chunk_len;
  }
  if (allow_save) {
    session_->save_checkpoint();
  } else {
    session_->sync_committed_from_runner();
  }
}

void Glm5RuntimeBackend::evaluate_teacher_forced(std::span<const std::int32_t> token_ids,
                                                 std::span<const int> capture_positions, bool use_prefix_cache,
                                                 const ingine::model::LogitCallback& on_logits,
                                                 std::span<const std::uint8_t> token_mask) {
  evaluate_teacher_forced_impl(token_ids, capture_positions, use_prefix_cache, bcfg_.cache_namespace, on_logits,
                               token_mask);
}

void Glm5RuntimeBackend::evaluate_teacher_forced(const ingine::model::BackendRequest& req,
                                                 std::span<const int> capture_positions,
                                                 const ingine::model::LogitCallback& on_logits) {
  if (!req.prompt.images.empty()) {
    throw std::invalid_argument("Glm5RuntimeBackend: images are not supported");
  }
  const std::string effective_ns =
      !req.cache_namespace.empty()
          ? req.cache_namespace
          : (!req.prompt.cache_namespace.empty() ? req.prompt.cache_namespace : bcfg_.cache_namespace);
  evaluate_teacher_forced_impl(req.prompt.ids, capture_positions,
                               req.use_prefix_cache && !req.prompt.bypass_prefix_cache, effective_ns, on_logits,
                               req.token_mask, req.prompt.bypass_prefix_cache);
}

ingine::model::ResidencyReport Glm5RuntimeBackend::residency_report() const {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  ingine::model::ResidencyReport r = runner_->residency_report();
  if (parked_cache_) {
    const auto ps = parked_cache_->stats();
    r.cache_device_bytes += ps.vram_used_bytes;
    r.device_bytes += ps.vram_used_bytes;
    r.host_ram_bytes += ps.host_used_bytes;
  }
  return r;
}

ingine::model::AdmissionEstimate Glm5RuntimeBackend::admission_estimate(int max_ctx, int max_batch) const {
  return estimate_glm5_admission(cfg_, max_ctx, max_batch, 0);
}

void Glm5RuntimeBackend::park_weights() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  (void)runner_->park_weights(0);
}

std::uint64_t Glm5RuntimeBackend::evict_caches(std::uint64_t target_free_bytes) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  std::uint64_t freed = 0;
  if (parked_cache_) {
    const std::size_t need =
        (target_free_bytes > 0) ? static_cast<std::size_t>(target_free_bytes) : parked_cache_->vram_budget_bytes();
    freed += parked_cache_->evict_vram(need, /*allow_demote=*/true, /*pressure_release=*/true);
  }
  if (target_free_bytes == 0 || freed < target_free_bytes) {
    const std::uint64_t rem = (target_free_bytes > freed) ? (target_free_bytes - freed) : 0ull;
    freed += runner_->evict_caches(rem);
  }
  return freed;
}

void register_glm5_cuda_backend() {
  static std::once_flag once;
  std::call_once(once, []() {
    auto& reg = ingine::model::BackendRegistry::instance();
    if (reg.find(ingine::model::ModelFamily::GlmFlash).has_value()) return;
    reg.register_backend(ingine::model::BackendRegistration{
        ingine::model::ModelFamily::GlmFlash,
        "glm5-cuda",
        [](const ingine::model::RuntimeOptions& rt) -> std::unique_ptr<ingine::model::ModelBackend> {
          if (rt.device_ids.size() > 1) {
            throw std::invalid_argument(
                "glm5-cuda supports single-GPU 3-tier placement (--deep-devices / --devices with 1 device id)");
          }

          const bool is_st = is_glm5_safetensors_dir(rt.model_dir);
          std::map<std::string, std::array<std::uint8_t, 32>> expected_map;
          std::shared_ptr<Glm5GgufSet> gguf;
          std::shared_ptr<Glm5SafetensorsSet> st;
          bool unverified_mode = false;

          if (!rt.deep_pins_json.empty()) {
            const std::string key =
                rt.deep_pin_key.empty() ? (is_st ? "nvfp4" : "maya_xs_iq1_s") : rt.deep_pin_key;
            expected_map = load_glm5_pin_map_from_json(rt.deep_pins_json, key);
            if (is_st) {
              st = std::make_shared<Glm5SafetensorsSet>(Glm5SafetensorsSet::open_verified(rt.model_dir, expected_map));
            } else {
              gguf = std::make_shared<Glm5GgufSet>(Glm5GgufSet::open_verified(rt.model_dir, expected_map));
            }
          } else if (rt.deep_allow_unverified) {
            // Keep unverified checkpoints strictly unverified: do NOT self-hash/forge PinnedVerified.
            if (is_st) {
              st = std::make_shared<Glm5SafetensorsSet>(rt.model_dir);
            } else {
              gguf = std::make_shared<Glm5GgufSet>(rt.model_dir);
            }
            unverified_mode = true;
          } else {
            throw std::invalid_argument(
                "glm5-cuda requires --deep-pins-json (pinned verification) or explicit --deep-allow-unverified");
          }

          const Glm5Config cfg = is_st ? st->config() : Glm5Config::from_gguf_metadata(gguf->metadata());
          Glm5VerifiedCheckpoint ckpt;
          if (!unverified_mode) {
            ckpt = is_st ? st->make_verified_checkpoint() : Glm5VerifiedCheckpoint::from_gguf_set(*gguf, expected_map);
          } else {
            ckpt.shard_count = static_cast<std::uint32_t>(is_st ? st->shards().size() : gguf->shards().size());
            ckpt.source_format = is_st ? "safetensors" : "gguf";
            ckpt.weight_backing = Glm5WeightBacking::DiskBackedOpenSet;
            ckpt.verified = false;
          }
          validate_glm5_runtime_options(cfg, rt, /*enable_phase2_tier_and_park=*/true);

          Glm5RuntimeBackendConfig bcfg;
          bcfg.device_id = rt.device_ids.empty() ? 0 : rt.device_ids[0];
          bcfg.model_id =
              rt.model_dir.filename().string().empty() ? "glm-5.3-flash" : rt.model_dir.filename().string();
          bcfg.max_ctx = rt.max_ctx > 0 ? rt.max_ctx : 8192;
          bcfg.max_batch = std::max(1, rt.max_batch);
          bcfg.prefill_chunk = rt.prefill_chunk > 0 ? std::min(rt.prefill_chunk, 2048) : 256;
          bcfg.thermal_enabled = glm5_should_enable_thermal(cfg, rt);
          bcfg.kv_cache_mode = glm5_resolve_kv_cache_mode(cfg, rt, /*enable_phase2_tier_and_park=*/true);
          bcfg.active_kv_fp8 = rt.kv_fp8;
          bcfg.indexer_format = rt.kv_fp8 ? Glm5IndexerFormat::FP8_E4M3 : Glm5IndexerFormat::BF16;
          bcfg.gear = bcfg.thermal_enabled ? "elastic" : "dense";
          bcfg.runtime_profile = is_st ? "phase3_nvfp4_serve" : "phase2_quant_tiered";
          bcfg.use_quantized_weights = true;
          bcfg.vram_budget_is_total = true;
          bcfg.allow_unverified = unverified_mode;
          bcfg.prefix_cache = !unverified_mode && rt.prefix_cache;
          bcfg.max_checkpoints_per_session = 8;
          bcfg.park_mb = rt.park_mb;
          bcfg.park_host_mb = rt.park_host_mb;
          bcfg.ngram_draft = rt.ngram_draft;
          bcfg.thermal_vram_max_tokens = rt.elastic_vram_max_tokens;
          bcfg.thermal_vram_target_tokens = rt.elastic_vram_target_tokens;
          const int ram_cap_gib =
              (rt.elastic_ram_q4_cap_gib > 0) ? rt.elastic_ram_q4_cap_gib : rt.elastic_host_ram_cap_gib;
          if (ram_cap_gib > 0) {
            bcfg.thermal_host_ram_cap_bytes = static_cast<std::uint64_t>(ram_cap_gib) << 30;
          }
          bcfg.tier_config.hot_vram_budget_bytes =
              rt.deep_vram_budget_bytes > 0 ? rt.deep_vram_budget_bytes : std::numeric_limits<std::uint64_t>::max();
          if (rt.deep_host_ram_budget_bytes == 0) {
            // Match CLI --deep-host-ram-gb contract (0 = auto MemAvailable minus 32 GiB safety reserve
            // on large hosts, continuously ramping down via min(avail/2, avail - 4 GiB) below 64 GiB
            // with zero discontinuity so VRAM-overflowing experts pin into WARM HostRegion).
            const std::uint64_t avail_ram = ingine::mem_available_bytes();
            constexpr std::uint64_t kLargeHostThreshold = 64ULL << 30;
            constexpr std::uint64_t kHostSafetyReserve = 32ULL << 30;
            constexpr std::uint64_t kSmallHostReserve = 4ULL << 30;
            if (avail_ram > kLargeHostThreshold) {
              bcfg.tier_config.warm_ram_budget_bytes = avail_ram - kHostSafetyReserve;
            } else if (avail_ram > kSmallHostReserve) {
              bcfg.tier_config.warm_ram_budget_bytes =
                  std::min<std::uint64_t>(avail_ram / 2u, avail_ram - kSmallHostReserve);
            } else {
              bcfg.tier_config.warm_ram_budget_bytes = 0ULL;
            }
          } else {
            bcfg.tier_config.warm_ram_budget_bytes = rt.deep_host_ram_budget_bytes;
          }
          if (rt.deep_kv_reserve_bytes > 0) {
            bcfg.kv_workspace_reserve_bytes = rt.deep_kv_reserve_bytes;
          }
          if (rt.deep_lru_min_slots > 0) {
            bcfg.tier_config.min_lru_slots = static_cast<int>(rt.deep_lru_min_slots);
          }
          const auto prof_path = rt.model_dir / "expert-profile-glm.bin";
          if (std::filesystem::is_regular_file(prof_path)) {
            bcfg.tier_config.expert_profile_path = prof_path;
          }
          if (is_st) {
            return std::make_unique<Glm5RuntimeBackend>(cfg, std::move(st), ckpt, std::move(bcfg));
          }
          return std::make_unique<Glm5RuntimeBackend>(cfg, std::move(gguf), ckpt, std::move(bcfg));
        },
    });
  });
}

}  // namespace ingine::glm5
