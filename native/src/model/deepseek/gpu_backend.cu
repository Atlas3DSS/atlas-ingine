#include "model/deepseek/gpu_backend.h"

#include "core/hal.h"
#include "engine/log.h"
#include "model/deepseek/cuda_ops.h"
#include "model/deepseek/ggml_tables.h"
#include "model/deepseek/safetensors_reader.h"
#include "model/deepseek/scalar_ops.h"

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace ingine::model::deepseek {
namespace {

std::string blk_name(int32_t layer_idx, const char* suffix) {
  return "blk." + std::to_string(layer_idx) + "." + suffix;
}

uint64_t expert_lru_key(int32_t layer_idx, int32_t expert_id) noexcept {
  return (static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)) << 16) |
         static_cast<uint64_t>(static_cast<uint32_t>(expert_id));
}

struct ScopedCudaDeviceGuard {
  int prev_device = -1;
  bool switched = false;

  explicit ScopedCudaDeviceGuard(int target_device) {
    if (target_device < 0) return;
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaSuccess && cur == target_device) {
      return;
    }
    const cudaError_t err = cudaSetDevice(target_device);
    if (err != cudaSuccess) {
      throw std::runtime_error("cudaSetDevice(" + std::to_string(target_device) +
                               ") failed: " + cudaGetErrorString(err));
    }
    prev_device = cur;
    switched = true;
  }

  ~ScopedCudaDeviceGuard() {
    if (switched && prev_device >= 0) {
      (void)cudaSetDevice(prev_device);
    }
  }

  ScopedCudaDeviceGuard(const ScopedCudaDeviceGuard&) = delete;
  ScopedCudaDeviceGuard& operator=(const ScopedCudaDeviceGuard&) = delete;
};

int32_t sample_token_id(std::span<const float> logits,
                        const ingine::model::Sampling& sampling,
                        std::mt19937_64& rng,
                        int32_t forced_token = -1) {
  const int V = static_cast<int>(logits.size());
  if (V <= 0) return 0;

  std::vector<std::uint32_t> mask_words;
  bool use_mask = false;
  const bool has_masker = sampling.logit_masker != nullptr && sampling.logit_masker->is_active();
  if (has_masker) {
    mask_words.assign(sampling.logit_masker->mask_words(), 0U);
    use_mask = sampling.logit_masker->fill_mask(mask_words.data(), mask_words.size());
  }
  const std::span<const std::uint32_t> mask_span =
      use_mask ? std::span<const std::uint32_t>(mask_words) : std::span<const std::uint32_t>{};

  auto emit_lp = [&](int32_t chosen) {
    if (sampling.logprobs && sampling.on_logprob) {
      sampling.on_logprob(ingine::model::compute_token_logprob(
          logits, chosen, sampling.top_logprobs, sampling.banned_tokens, mask_span));
    }
  };

  if (forced_token >= 0) {
    emit_lp(forced_token);
    return forced_token;
  }

  std::vector<float> work;
  const float* ptr = logits.data();
  if (!sampling.banned_tokens.empty() || use_mask) {
    work.assign(logits.begin(), logits.end());
    for (int32_t bid : sampling.banned_tokens) {
      if (bid >= 0 && bid < V) work[bid] = -std::numeric_limits<float>::infinity();
    }
    if (use_mask) {
      const int mv = std::min(V, sampling.logit_masker->vocab_size());
      for (int v = 0; v < mv; ++v) {
        if (((mask_words[static_cast<size_t>(v >> 5)] >> (v & 31)) & 1U) == 0U) {
          work[static_cast<size_t>(v)] = -std::numeric_limits<float>::infinity();
        }
      }
    }
    ptr = work.data();
  }

  if (sampling.temperature <= 0.0f || sampling.top_k == 1) {
    int32_t best_id = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < V; ++v) {
      if (ptr[v] > best_v) {
        best_v = ptr[v];
        best_id = v;
      }
    }
    emit_lp(best_id);
    return best_id;
  }

  float max_v = -std::numeric_limits<float>::infinity();
  for (int v = 0; v < V; ++v) max_v = std::max(max_v, ptr[v]);
  const float inv_t = 1.0f / std::max(1e-5f, sampling.temperature);

  struct Cand {
    int32_t id;
    double prob;
  };
  std::vector<Cand> cands;
  cands.reserve(V);
  double sum_p = 0.0;
  for (int v = 0; v < V; ++v) {
    if (!std::isfinite(ptr[v])) continue;
    const double p = std::exp((static_cast<double>(ptr[v]) - static_cast<double>(max_v)) * inv_t);
    cands.push_back({v, p});
    sum_p += p;
  }
  if (cands.empty() || sum_p <= 0.0) {
    emit_lp(0);
    return 0;
  }

  std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    return (a.prob != b.prob) ? (a.prob > b.prob) : (a.id < b.id);
  });

  if (sampling.top_k > 0 && static_cast<int>(cands.size()) > sampling.top_k) {
    cands.resize(static_cast<size_t>(sampling.top_k));
  }
  if (sampling.top_p > 0.0f && sampling.top_p < 1.0f) {
    double total = 0.0;
    for (const auto& c : cands) total += c.prob;
    double cum = 0.0;
    size_t keep = 0;
    for (; keep < cands.size(); ++keep) {
      cum += cands[keep].prob / total;
      if (cum >= sampling.top_p) {
        ++keep;
        break;
      }
    }
    cands.resize(std::max<size_t>(1, keep));
  }

  double norm = 0.0;
  for (const auto& c : cands) norm += c.prob;
  std::uniform_real_distribution<double> uni(0.0, norm);
  const double draw = uni(rng);
  double acc = 0.0;
  int32_t chosen = cands.back().id;
  for (const auto& c : cands) {
    acc += c.prob;
    if (draw <= acc) {
      chosen = c.id;
      break;
    }
  }
  emit_lp(chosen);
  return chosen;
}

struct ColdExtHandle {
  enum class Kind : uint8_t { Vram = 0, Nvme = 1 };
  Kind kind = Kind::Vram;
  void* d_ptr = nullptr;
  uint64_t nvme_off = 0;
  size_t bytes = 0;
};

bool pwrite_all_fd(int fd, const void* buf, size_t n, uint64_t off) noexcept {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t done = 0;
  while (done < n) {
    const ssize_t w = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    done += static_cast<size_t>(w);
  }
  return true;
}

bool pread_all_fd(int fd, void* buf, size_t n, uint64_t off) noexcept {
  auto* p = static_cast<uint8_t*>(buf);
  size_t done = 0;
  while (done < n) {
    const ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

}  // namespace

struct DeepSeekColdTierState {
  int device_id = -1;
  cudaStream_t transfer_stream = nullptr;
  std::mutex transfer_mu;
  std::atomic<uint64_t> vram_budget_bytes{0};
  std::atomic<uint64_t> ram_cap_bytes{64ULL << 30};
  std::atomic<uint64_t> live_vram_bytes{0};
  std::atomic<uint64_t> live_host_bytes{0};
  std::atomic<uint64_t> live_nvme_bytes{0};
  std::atomic<uint64_t> vram_uploads{0};
  std::atomic<uint64_t> vram_downloads{0};
  std::atomic<uint64_t> nvme_writes{0};
  std::atomic<uint64_t> nvme_reads{0};
  std::atomic<uint64_t> host_fallbacks{0};
  std::mutex nvme_alloc_mu;
  std::atomic<uint64_t> nvme_cursor{0};
  int nvme_fd = -1;
  std::filesystem::path nvme_path;

  ~DeepSeekColdTierState() {
    if (transfer_stream != nullptr && device_id >= 0) {
      (void)cudaSetDevice(device_id);
      (void)cudaStreamDestroy(transfer_stream);
      transfer_stream = nullptr;
    }
    if (nvme_fd >= 0) {
      ::close(nvme_fd);
      nvme_fd = -1;
    }
    if (!nvme_path.empty()) {
      std::error_code ec;
      std::filesystem::remove(nvme_path, ec);
    }
  }
};

DeepSeekGpuSession::DeepSeekGpuSession(ingine::model::BackendStateIdentity identity,
                                       const DeepSeekV41Config& config,
                                       int max_ctx,
                                       cudaStream_t compute_stream,
                                       const DeepSeekThermalConfig& thermal_cfg,
                                       std::shared_ptr<ingine::thermal_multi::ColdPayloadTier> cold_tier)
    : identity_(std::move(identity)),
      config_(config),
      thermal_cfg_(thermal_cfg),
      cold_tier_(std::move(cold_tier)),
      max_ctx_(std::max(1, max_ctx)),
      compute_stream_(compute_stream) {
  std::string err;
  if (!engram_.init_from_config(config_, &err)) {
    throw std::invalid_argument("DeepSeekGpuSession: " + err);
  }
  std::lock_guard<std::mutex> lock(session_mu_);
  (void)cudaGetDevice(&device_id_);
  allocate_gpu_kv_locked();
  init_thermal_stores_locked();
  owned_bytes_.store(compute_state_bytes_locked(), std::memory_order_relaxed);
}

void DeepSeekGpuSession::init_thermal_stores_locked() {
  if (!thermal_cfg_.enabled) return;
  for (int l = 0; l < config_.num_hidden_layers; ++l) {
    auto& lk = layer_kv_[static_cast<size_t>(l)];
    if (!lk.is_kv_source || lk.compress_ratio <= 0) continue;
    ingine::thermal_multi::ThermalKvGeometry geom;
    geom.model_family = "deepseek_v41";
    geom.num_full_layers = 1;
    geom.num_q_heads = config_.num_attention_heads;
    geom.num_kv_heads = 1;
    geom.head_dim = config_.head_dim;
    geom.rotary_dim = config_.qk_rope_head_dim;
    geom.rope_theta = config_.compress_rope_theta;
    geom.native_max_ctx = static_cast<int>(config_.max_position_embeddings);
    geom.aux_idx_dim = config_.index_head_dim;
    geom.mla_shared_kv = true;
    const int mp = std::max(4, thermal_cfg_.micro_page_tokens);
    int sb = std::max(1, std::min(mp, thermal_cfg_.sub_block_tokens));
    while (sb > 1 && (mp % sb) != 0) --sb;
    geom.micro_page_tokens = mp;
    geom.sub_block_tokens = sb;
    const uint64_t cap = (thermal_cfg_.ram_q4_cap_bytes > 0)
                             ? std::max<uint64_t>(thermal_cfg_.ram_q4_cap_bytes, 64ULL << 20)
                             : ingine::thermal_multi::kDefaultHostRamCapBytes;
    lk.thermal_store = std::make_shared<ingine::thermal_multi::DeepMetalMultiStore>(geom, cap);
    if (cold_tier_) lk.thermal_store->set_cold_payload_tier(cold_tier_);
  }
}

uint64_t DeepSeekGpuSession::total_thermal_parked_pages() const noexcept {
  std::lock_guard<std::mutex> lock(session_mu_);
  uint64_t tot = 0;
  for (const auto& lk : layer_kv_) {
    if (lk.thermal_store) tot += lk.thermal_store->page_count();
  }
  return tot;
}

void DeepSeekGpuSession::allocate_gpu_kv_locked() {
  const int L = config_.num_hidden_layers;
  const int win = std::max(1, config_.sliding_window);
  const int hd = config_.head_dim;
  const int idx_d = config_.index_head_dim;
  layer_kv_.resize(static_cast<size_t>(L));
  for (int l = 0; l < L; ++l) {
    auto& lk = layer_kv_[static_cast<size_t>(l)];
    lk.is_kv_source = config_.is_kv_source_layer(l);
    lk.compress_ratio = (static_cast<size_t>(l) < config_.compress_ratios.size())
                            ? config_.compress_ratios[static_cast<size_t>(l)]
                            : 0;
    lk.window_kv_cache = ingine::DeviceBuffer(static_cast<size_t>(win) * hd * sizeof(float));
    lk.window_kv_cache.fill(0);
    if (lk.is_kv_source && lk.compress_ratio > 0) {
      lk.max_comp = std::max(1, (max_ctx_ + lk.compress_ratio - 1) / lk.compress_ratio);
      lk.compress_kv_cache = ingine::DeviceBuffer(static_cast<size_t>(lk.max_comp) * hd * sizeof(float));
      lk.comp_partial_kv = ingine::DeviceBuffer(static_cast<size_t>(lk.compress_ratio) * hd * sizeof(float));
      lk.comp_partial_score = ingine::DeviceBuffer(static_cast<size_t>(lk.compress_ratio) * hd * sizeof(float));
      lk.indexer_k_cache = ingine::DeviceBuffer(static_cast<size_t>(lk.max_comp) * idx_d * sizeof(float));
      lk.compress_kv_cache.fill(0);
      lk.comp_partial_kv.fill(0);
      lk.comp_partial_score.fill(0);
      lk.indexer_k_cache.fill(0);
    }
    lk.win_len_seen = 0;
    lk.comp_len_seen = 0;
  }
}

std::string DeepSeekGpuSession::compute_prefix_digest(std::size_t len) const {
  IncrementalSha256 sha;
  for (std::size_t i = 0; i < len; ++i) {
    const std::int32_t tok = committed_tokens_[i];
    const std::uint8_t mask = committed_token_mask_[i];
    sha.update(&tok, sizeof(tok));
    sha.update(&mask, sizeof(mask));
  }
  return sha.finish();
}

std::size_t DeepSeekGpuSession::compute_state_bytes_locked() const noexcept {
  std::size_t bytes = committed_tokens_.capacity() * sizeof(std::int32_t) +
                      committed_token_mask_.capacity() * sizeof(std::uint8_t) +
                      engram_.allocated_bytes();
  for (const auto& lk : layer_kv_) {
    bytes += lk.window_kv_cache.bytes + lk.compress_kv_cache.bytes +
             lk.comp_partial_kv.bytes + lk.comp_partial_score.bytes + lk.indexer_k_cache.bytes;
  }
  for (const auto& ck : checkpoints_) {
    bytes += ck.total_snapshot_bytes;
  }
  return bytes;
}

std::size_t DeepSeekGpuSession::state_bytes() const noexcept {
  return owned_bytes_.load(std::memory_order_relaxed);
}

void DeepSeekGpuSession::reset_locked() {
  committed_tokens_.clear();
  committed_token_mask_.clear();
  checkpoints_.clear();
  engram_.reset();
  for (auto& lk : layer_kv_) {
    lk.win_len_seen = 0;
    lk.comp_len_seen = 0;
    lk.comp_evicted_groups = 0;
    lk.comp_rehydrated_groups = 0;
    lk.comp_rope_pos.clear();
    lk.comp_group_tokens.clear();
    lk.comp_is_rehydrated.clear();
    lk.parked_page_rope_pos.clear();
    if (lk.thermal_store) lk.thermal_store->clear();
    if (lk.window_kv_cache.p) {
      CUDA_CHECK(cudaMemsetAsync(lk.window_kv_cache.p, 0, lk.window_kv_cache.bytes, compute_stream_));
    }
    if (lk.compress_kv_cache.p) {
      CUDA_CHECK(cudaMemsetAsync(lk.compress_kv_cache.p, 0, lk.compress_kv_cache.bytes, compute_stream_));
    }
    if (lk.comp_partial_kv.p) {
      CUDA_CHECK(cudaMemsetAsync(lk.comp_partial_kv.p, 0, lk.comp_partial_kv.bytes, compute_stream_));
    }
    if (lk.comp_partial_score.p) {
      CUDA_CHECK(cudaMemsetAsync(lk.comp_partial_score.p, 0, lk.comp_partial_score.bytes, compute_stream_));
    }
    if (lk.indexer_k_cache.p) {
      CUDA_CHECK(cudaMemsetAsync(lk.indexer_k_cache.p, 0, lk.indexer_k_cache.bytes, compute_stream_));
    }
  }
  if (compute_stream_) CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  owned_bytes_.store(compute_state_bytes_locked(), std::memory_order_relaxed);
}

void DeepSeekGpuSession::reset() {
  std::lock_guard<std::mutex> lock(session_mu_);
  ScopedCudaDeviceGuard dev_guard(device_id_);
  reset_locked();
}

bool DeepSeekGpuSession::has_compacted_or_rehydrated_kv_locked() const noexcept {
  for (const auto& lk : layer_kv_) {
    if (lk.comp_evicted_groups > 0 || lk.comp_rehydrated_groups > 0) return true;
  }
  return false;
}

std::size_t DeepSeekGpuSession::save_checkpoint() {
  std::lock_guard<std::mutex> lock(session_mu_);
  ScopedCudaDeviceGuard dev_guard(device_id_);
  const std::size_t len = committed_tokens_.size();
  if (len == 0 || has_compacted_or_rehydrated_kv_locked()) return 0;

  if (compute_stream_) CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

  const std::string digest = compute_prefix_digest(len);
  for (const auto& ck : checkpoints_) {
    if (ck.token_count == len && ck.prefix_digest_sha256 == digest) return len;
  }

  GpuCheckpointEntry entry;
  entry.token_count = len;
  entry.prefix_digest_sha256 = digest;
  const size_t L = layer_kv_.size();
  entry.window_kv_snapshots.resize(L);
  entry.comp_partial_kv_snaps.resize(L);
  entry.comp_partial_score_snaps.resize(L);

  const int hd = config_.head_dim;
  for (size_t l = 0; l < L; ++l) {
    const auto& lk = layer_kv_[l];
    const size_t win_floats = static_cast<size_t>(std::max(0, lk.win_len_seen)) * hd;
    if (win_floats > 0) {
      entry.window_kv_snapshots[l].resize(win_floats);
      lk.window_kv_cache.copy_to_host(entry.window_kv_snapshots[l].data(), win_floats * sizeof(float));
      entry.total_snapshot_bytes += win_floats * sizeof(float);
    }
    if (lk.is_kv_source && lk.compress_ratio > 0) {
      const size_t part_floats = static_cast<size_t>(lk.compress_ratio) * hd;
      entry.comp_partial_kv_snaps[l].resize(part_floats);
      entry.comp_partial_score_snaps[l].resize(part_floats);
      lk.comp_partial_kv.copy_to_host(entry.comp_partial_kv_snaps[l].data(), part_floats * sizeof(float));
      lk.comp_partial_score.copy_to_host(entry.comp_partial_score_snaps[l].data(), part_floats * sizeof(float));
      entry.total_snapshot_bytes += 2ULL * part_floats * sizeof(float);
    }
  }

  checkpoints_.push_back(std::move(entry));
  owned_bytes_.store(compute_state_bytes_locked(), std::memory_order_relaxed);
  return len;
}

std::vector<std::size_t> DeepSeekGpuSession::saved_checkpoint_lengths() const {
  std::lock_guard<std::mutex> lock(session_mu_);
  std::vector<std::size_t> out;
  out.reserve(checkpoints_.size());
  for (const auto& ck : checkpoints_) out.push_back(ck.token_count);
  return out;
}

bool DeepSeekGpuSession::has_saved_checkpoint(std::size_t len) const noexcept {
  std::lock_guard<std::mutex> lock(session_mu_);
  for (const auto& ck : checkpoints_) {
    if (ck.token_count == len) return true;
  }
  return false;
}

uint64_t DeepSeekGpuSession::latest_checkpoint_bytes() const noexcept {
  std::lock_guard<std::mutex> lock(session_mu_);
  return checkpoints_.empty() ? 0ULL : checkpoints_.back().total_snapshot_bytes;
}

void DeepSeekGpuSession::set_cache_namespace(std::string cache_namespace) {
  std::lock_guard<std::mutex> lock(session_mu_);
  identity_.cache_namespace = std::move(cache_namespace);
}

DeepSeekParkedEntry DeepSeekGpuSession::capture_parked_snapshot(
    const ingine::model::BackendStateIdentity& req_identity,
    bool is_root_prefix) const {
  std::lock_guard<std::mutex> lock(session_mu_);
  if (has_compacted_or_rehydrated_kv_locked()) return DeepSeekParkedEntry{};
  ScopedCudaDeviceGuard dev_guard(device_id_);
  if (compute_stream_) CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

  DeepSeekParkedEntry entry;
  entry.identity = req_identity;
  entry.tokens = committed_tokens_;
  entry.token_mask = committed_token_mask_;
  entry.prefix_digest_sha256 = compute_prefix_digest(committed_tokens_.size());
  entry.is_root_prefix = is_root_prefix;

  const size_t L = layer_kv_.size();
  const int hd = config_.head_dim;
  const int idx_d = config_.index_head_dim;
  entry.layers.resize(L);
  for (size_t l = 0; l < L; ++l) {
    const auto& lk = layer_kv_[l];
    auto& dst = entry.layers[l];
    dst.win_len_seen = lk.win_len_seen;
    dst.comp_len_seen = lk.comp_len_seen;
    const size_t win_floats = static_cast<size_t>(std::max(0, lk.win_len_seen)) * hd;
    if (win_floats > 0) {
      dst.window_kv.resize(win_floats);
      lk.window_kv_cache.copy_to_host(dst.window_kv.data(), win_floats * sizeof(float));
    }
    if (lk.is_kv_source && lk.compress_ratio > 0) {
      const size_t comp_floats = static_cast<size_t>(std::max(0, lk.comp_len_seen)) * hd;
      if (comp_floats > 0) {
        dst.compress_kv.resize(comp_floats);
        lk.compress_kv_cache.copy_to_host(dst.compress_kv.data(), comp_floats * sizeof(float));
      }
      const size_t idx_floats = static_cast<size_t>(std::max(0, lk.comp_len_seen)) * idx_d;
      if (idx_floats > 0) {
        dst.indexer_k.resize(idx_floats);
        lk.indexer_k_cache.copy_to_host(dst.indexer_k.data(), idx_floats * sizeof(float));
      }
      const size_t part_floats = static_cast<size_t>(lk.compress_ratio) * hd;
      if (part_floats > 0) {
        dst.comp_partial_kv.resize(part_floats);
        dst.comp_partial_score.resize(part_floats);
        lk.comp_partial_kv.copy_to_host(dst.comp_partial_kv.data(), part_floats * sizeof(float));
        lk.comp_partial_score.copy_to_host(dst.comp_partial_score.data(), part_floats * sizeof(float));
      }
    }
  }
  entry.bytes = entry.compute_bytes();
  return entry;
}

bool DeepSeekGpuSession::restore_parked_snapshot(const DeepSeekParkedEntry& entry,
                                                 std::size_t* out_h2d_bytes) {
  std::lock_guard<std::mutex> lock(session_mu_);
  ScopedCudaDeviceGuard dev_guard(device_id_);
  if (entry.tokens.empty() || entry.tokens.size() != entry.token_mask.size()) return false;
  if (entry.tokens.size() > static_cast<size_t>(max_ctx_)) return false;
  if (entry.layers.size() != layer_kv_.size()) return false;

  reset_locked();
  std::size_t h2d_bytes = 0;
  for (size_t l = 0; l < layer_kv_.size(); ++l) {
    auto& lk = layer_kv_[l];
    const auto& src = entry.layers[l];
    lk.win_len_seen = src.win_len_seen;
    lk.comp_len_seen = src.comp_len_seen;
    if (!src.window_kv.empty()) {
      const size_t b = src.window_kv.size() * sizeof(float);
      if (b > lk.window_kv_cache.bytes) { reset_locked(); return false; }
      lk.window_kv_cache.copy_from_host(src.window_kv.data(), b);
      h2d_bytes += b;
    }
    if (lk.is_kv_source && lk.compress_ratio > 0) {
      if (!src.compress_kv.empty()) {
        const size_t b = src.compress_kv.size() * sizeof(float);
        if (b > lk.compress_kv_cache.bytes) { reset_locked(); return false; }
        lk.compress_kv_cache.copy_from_host(src.compress_kv.data(), b);
        h2d_bytes += b;
      }
      if (!src.indexer_k.empty()) {
        const size_t b = src.indexer_k.size() * sizeof(float);
        if (b > lk.indexer_k_cache.bytes) { reset_locked(); return false; }
        lk.indexer_k_cache.copy_from_host(src.indexer_k.data(), b);
        h2d_bytes += b;
      }
      if (!src.comp_partial_kv.empty()) {
        const size_t b = src.comp_partial_kv.size() * sizeof(float);
        if (b > lk.comp_partial_kv.bytes) { reset_locked(); return false; }
        lk.comp_partial_kv.copy_from_host(src.comp_partial_kv.data(), b);
        h2d_bytes += b;
      }
      if (!src.comp_partial_score.empty()) {
        const size_t b = src.comp_partial_score.size() * sizeof(float);
        if (b > lk.comp_partial_score.bytes) { reset_locked(); return false; }
        lk.comp_partial_score.copy_from_host(src.comp_partial_score.data(), b);
        h2d_bytes += b;
      }
    }
  }
  if (compute_stream_) CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

  committed_tokens_ = entry.tokens;
  committed_token_mask_ = entry.token_mask;
  identity_ = entry.identity;

  std::vector<int64_t> discard_hashes;
  std::string err;
  if (!engram_.step(committed_tokens_.data(), committed_token_mask_.data(),
                    committed_tokens_.size(), &discard_hashes, &err)) {
    reset_locked();
    return false;
  }

  // Record a matching in-session checkpoint at the restored boundary so subsequent live truncations work.
  GpuCheckpointEntry ck;
  ck.token_count = committed_tokens_.size();
  ck.prefix_digest_sha256 = compute_prefix_digest(ck.token_count);
  ck.window_kv_snapshots.resize(layer_kv_.size());
  ck.comp_partial_kv_snaps.resize(layer_kv_.size());
  ck.comp_partial_score_snaps.resize(layer_kv_.size());
  for (size_t l = 0; l < layer_kv_.size(); ++l) {
    ck.window_kv_snapshots[l] = entry.layers[l].window_kv;
    ck.comp_partial_kv_snaps[l] = entry.layers[l].comp_partial_kv;
    ck.comp_partial_score_snaps[l] = entry.layers[l].comp_partial_score;
    ck.total_snapshot_bytes += (ck.window_kv_snapshots[l].size() +
                                ck.comp_partial_kv_snaps[l].size() +
                                ck.comp_partial_score_snaps[l].size()) *
                               sizeof(float);
  }
  checkpoints_.push_back(std::move(ck));
  owned_bytes_.store(compute_state_bytes_locked(), std::memory_order_relaxed);
  if (out_h2d_bytes) *out_h2d_bytes = h2d_bytes;
  return true;
}

std::size_t DeepSeekGpuSession::restorable_prefix_len(std::size_t max_prefix_len) const noexcept {
  std::lock_guard<std::mutex> lock(session_mu_);
  if (has_compacted_or_rehydrated_kv_locked()) return 0;
  const std::size_t tip = committed_tokens_.size();
  if (tip > 0 && max_prefix_len >= tip) return tip;
  std::size_t best = 0;
  for (const auto& ck : checkpoints_) {
    if (ck.token_count <= max_prefix_len && ck.token_count <= tip &&
        compute_prefix_digest(ck.token_count) == ck.prefix_digest_sha256) {
      best = std::max(best, ck.token_count);
    }
  }
  return best;
}

void DeepSeekGpuSession::truncate(std::size_t new_token_count) {
  std::lock_guard<std::mutex> lock(session_mu_);
  ScopedCudaDeviceGuard dev_guard(device_id_);
  const std::size_t tip = committed_tokens_.size();
  if (new_token_count > tip) {
    throw std::invalid_argument("DeepSeekGpuSession::truncate: new_token_count exceeds committed tokens");
  }
  if (new_token_count == tip) return;
  if (has_compacted_or_rehydrated_kv_locked()) {
    throw std::logic_error(
        "DeepSeekGpuSession::truncate: cannot truncate compacted or rehydrated Thermal KV session");
  }

  const GpuCheckpointEntry* matched = nullptr;
  const std::string want_digest = compute_prefix_digest(new_token_count);
  for (const auto& ck : checkpoints_) {
    if (ck.token_count == new_token_count && ck.prefix_digest_sha256 == want_digest) {
      matched = &ck;
      break;
    }
  }
  if (!matched) {
    throw std::logic_error("DeepSeekGpuSession::truncate: no saved checkpoint at requested prefix_len");
  }

  if (compute_stream_) CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  const int win = config_.sliding_window;
  for (size_t l = 0; l < layer_kv_.size(); ++l) {
    auto& lk = layer_kv_[l];
    lk.win_len_seen = std::min<int>(win, static_cast<int>(new_token_count));
    if (!matched->window_kv_snapshots[l].empty()) {
      lk.window_kv_cache.copy_from_host(
          matched->window_kv_snapshots[l].data(),
          matched->window_kv_snapshots[l].size() * sizeof(float));
    }
    if (lk.is_kv_source && lk.compress_ratio > 0) {
      lk.comp_len_seen = static_cast<int>(new_token_count) / lk.compress_ratio;
      if (!matched->comp_partial_kv_snaps[l].empty()) {
        lk.comp_partial_kv.copy_from_host(
            matched->comp_partial_kv_snaps[l].data(),
            matched->comp_partial_kv_snaps[l].size() * sizeof(float));
        lk.comp_partial_score.copy_from_host(
            matched->comp_partial_score_snaps[l].data(),
            matched->comp_partial_score_snaps[l].size() * sizeof(float));
      }
    }
  }

  committed_tokens_.resize(new_token_count);
  committed_token_mask_.resize(new_token_count);
  engram_.truncate(new_token_count);
  checkpoints_.erase(
      std::remove_if(checkpoints_.begin(), checkpoints_.end(),
                     [new_token_count](const GpuCheckpointEntry& ck) {
                       return ck.token_count > new_token_count;
                     }),
      checkpoints_.end());
  owned_bytes_.store(compute_state_bytes_locked(), std::memory_order_relaxed);
}

DeepSeekGpuBackend::DeepSeekGpuBackend(GgufPack pack,
                                       ingine::model::RuntimeOptions options,
                                       DeepSeekBackendProfileOptions profile,
                                       DeepSeekGpuRuntimeConfig gpu_cfg)
    : pack_(std::move(pack)),
      options_(std::move(options)),
      profile_(std::move(profile)),
      gpu_cfg_(std::move(gpu_cfg)),
      ctx_([&]() {
        if (gpu_cfg_.require_verified_pack && !pack_.is_verified_for_reuse()) {
          throw std::runtime_error("DeepSeekGpuBackend requires verified GGUF pack (fail-closed)");
        }
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
          throw std::runtime_error("DeepSeekGpuBackend: no CUDA GPU device available");
        }
        if (gpu_cfg_.device_id < 0 || gpu_cfg_.device_id >= dev_count) {
          throw std::out_of_range("DeepSeekGpuBackend: device_id out of range");
        }
        return gpu_cfg_.device_id;
      }()) {
  ctx_.bind_to_current_thread();
  const auto t_init0 = std::chrono::steady_clock::now();
  const ingine::hal::DeviceCaps dev_caps = ingine::hal::query_device_caps(ctx_.device);
  backend_name_ = ingine::hal::backend_name(dev_caps.backend);
  device_arch_ = dev_caps.arch_name;

  if (gpu_cfg_.max_ctx > 0) {
    options_.max_ctx = gpu_cfg_.max_ctx;
  } else {
    gpu_cfg_.max_ctx = options_.max_ctx;
  }
  if (gpu_cfg_.prefill_chunk > 0) {
    options_.prefill_chunk = std::min(options_.prefill_chunk, gpu_cfg_.prefill_chunk);
  }
  options_.prefill_chunk = std::max(1, std::min(options_.prefill_chunk, gpu_cfg_.max_ctx));
  gpu_cfg_.prefill_chunk = options_.prefill_chunk;

  if (options_.max_batch <= 0) options_.max_batch = 1;
  validate_deepseek_runtime_options(pack_.config, options_, kDeepSeekGpuMaxSupportedBatch);

  // Resolve Thermal KV configuration defaults when enabled.
  if (!options_.strict_dense && (gpu_cfg_.thermal.enabled || options_.elastic_vram_max_tokens > 0 ||
                                 options_.elastic_vram_target_tokens > 0 || !options_.elastic_nvme_spill_file.empty() ||
                                 options_.elastic_ram_q4_cap_gib > 0 || options_.kv_q4)) {
    gpu_cfg_.thermal.enabled = true;
  }
  if (gpu_cfg_.thermal.enabled) {
    if (gpu_cfg_.thermal.vram_max_tokens <= 0) {
      gpu_cfg_.thermal.vram_max_tokens =
          (options_.elastic_vram_max_tokens > 0) ? options_.elastic_vram_max_tokens : gpu_cfg_.max_ctx;
    }
    gpu_cfg_.thermal.vram_max_tokens = std::min(gpu_cfg_.thermal.vram_max_tokens, gpu_cfg_.max_ctx);
    if (gpu_cfg_.thermal.vram_target_tokens <= 0) {
      gpu_cfg_.thermal.vram_target_tokens =
          (options_.elastic_vram_target_tokens > 0)
              ? options_.elastic_vram_target_tokens
              : std::max(8, (gpu_cfg_.thermal.vram_max_tokens * 3) / 4);
    }
    if (gpu_cfg_.thermal.vram_target_tokens >= gpu_cfg_.thermal.vram_max_tokens) {
      gpu_cfg_.thermal.vram_target_tokens = std::max(4, gpu_cfg_.thermal.vram_max_tokens - 4);
    }
    if (gpu_cfg_.thermal.nvme_spill_file.empty() && !options_.elastic_nvme_spill_file.empty()) {
      gpu_cfg_.thermal.nvme_spill_file = options_.elastic_nvme_spill_file;
    }
    if (options_.elastic_ram_q4_cap_gib > 0 ||
        (options_.elastic_ram_q4_cap_gib == 0 && !options_.elastic_nvme_spill_file.empty())) {
      gpu_cfg_.thermal.ram_q4_cap_bytes = static_cast<uint64_t>(options_.elastic_ram_q4_cap_gib) << 30;
    }
    if (options_.elastic_q_tail_tokens > 0) {
      gpu_cfg_.thermal.q_tail_tokens = options_.elastic_q_tail_tokens;
    }
    if (gpu_cfg_.thermal.vram_cold_budget_bytes == 0 && options_.park_mb > 0) {
      gpu_cfg_.thermal.vram_cold_budget_bytes = static_cast<uint64_t>(options_.park_mb) << 20;
    }
    gpu_cfg_.thermal.elastic_max_ctx = std::max(
        gpu_cfg_.max_ctx,
        std::min(gpu_cfg_.thermal.elastic_max_ctx, static_cast<int>(pack_.config.max_position_embeddings)));
    if (profile_.kv_cache_mode == "csa_window128_bf16") {
      profile_.kv_cache_mode = "csa_window128_thermal_q4";
    }
  }

  capabilities_ = deepseek_capabilities(pack_.config, std::max(kDeepSeekGpuMaxSupportedBatch, options_.max_batch));
  state_identity_ = make_deepseek_state_identity(pack_, profile_, options_, kDeepSeekGpuMaxSupportedBatch);
  worker_profile_ = make_deepseek_worker_profile(pack_, profile_, options_, kDeepSeekGpuMaxSupportedBatch);
  const std::size_t host_park_budget =
      (options_.prefix_cache && options_.park_host_mb > 0)
          ? (static_cast<std::size_t>(options_.park_host_mb) << 20)
          : 0ULL;
  parked_cache_.reset_budget(host_park_budget);

  size_t free_v = 0, tot_v = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_v, &tot_v));
  baseline_free_vram_ = free_v;
  total_vram_ = tot_v;

  if (gpu_cfg_.placement.vram_budget_bytes == 0) {
    gpu_cfg_.placement.vram_budget_bytes = free_v;
  }
  const uint64_t avail_ram = ingine::mem_available_bytes();
  if (gpu_cfg_.placement.host_ram_budget_bytes == 0) {
    constexpr uint64_t kHostSafetyReserve = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    gpu_cfg_.placement.host_ram_budget_bytes =
        (avail_ram > kHostSafetyReserve) ? (avail_ram - kHostSafetyReserve) : (avail_ram / 2);
  } else if (avail_ram > 0 && gpu_cfg_.placement.host_ram_budget_bytes > avail_ram) {
    throw std::runtime_error(
        "DeepSeekGpuBackend: requested host_ram_budget_bytes (" +
        std::to_string(gpu_cfg_.placement.host_ram_budget_bytes >> 30) + " GiB) exceeds live MemAvailable (" +
        std::to_string(avail_ram >> 30) + " GiB)");
  }

  if (gpu_cfg_.placement.engram_cache_bytes == 0 && options_.ple_cache_mb > 0) {
    gpu_cfg_.placement.engram_cache_bytes = static_cast<uint64_t>(options_.ple_cache_mb) << 20;
  }

  std::string err;
  if (!host_store_.init(pack_, gpu_cfg_.placement, gpu_cfg_.require_verified_pack, &err)) {
    throw std::runtime_error("DeepSeekGpuBackend: host store init failed: " + err);
  }
  {
    const auto ng_caps = host_store_.engram_ngram_capabilities();
    const auto ng_res = ingine::ngram::resolve_ngram_policy(
        options_.ngram_policy, options_.ngram_kind, ng_caps, !options_.ple_overlay_path.empty());
    ngram_policy_ = ng_res.effective_policy;
    ngram_human_override_ = ng_res.human_override;
  }
  if (!options_.ple_overlay_path.empty()) {
    (void)host_store_.load_engram_overlay_file(options_.ple_overlay_path);
  }
  {
    const auto& pl = host_store_.plan();
    const uint64_t total_model_bytes = pl.vram_dense_bytes + pl.vram_static_routed_bytes + pl.host_routed_bytes;
    if (total_model_bytes >= (64ULL << 20)) {
      ingine::engine::server_log().info(
          "deepseek-v41-cuda: placement on device {} ({}, arch={}): dense_vram={:.2f} GiB, static_routed_vram={:.2f} GiB, "
          "vram_lru_slots={}, host_routed_ram={:.2f} GiB, engram_mmap={:.2f} GiB (verified_pack={})",
          ctx_.device, dev_caps.name, device_arch_,
          double(pl.vram_dense_bytes) / double(1ULL << 30),
          double(pl.vram_static_routed_bytes) / double(1ULL << 30),
          pl.vram_lru_num_slots,
          double(pl.host_routed_bytes) / double(1ULL << 30),
          double(pl.nvme_engram_bytes) / double(1ULL << 30),
          pack_.verified_pack ? "true" : "false");
    }
  }

  CUDA_CHECK(cudaEventCreateWithFlags(&compute_done_ev_, cudaEventDisableTiming));
  for (int i = 0; i < kDmaTimerSlots; ++i) {
    CUDA_CHECK(cudaEventCreate(&dma_t_start_[i]));
    CUDA_CHECK(cudaEventCreate(&dma_t_stop_[i]));
    dma_t_pending_[i] = false;
  }
  const int n_ready_ev = std::max(16, pack_.config.num_experts_per_tok);
  dma_ready_ev_.resize(static_cast<size_t>(n_ready_ev), nullptr);
  for (int i = 0; i < n_ready_ev; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&dma_ready_ev_[static_cast<size_t>(i)], cudaEventDisableTiming));
  }
  expert_hit_freq_.assign(
      static_cast<size_t>(pack_.config.num_hidden_layers) * static_cast<size_t>(pack_.config.n_routed_experts),
      0U);

  if (gpu_cfg_.thermal.enabled) {
    init_cold_payload_tier();
  }
  if (gpu_cfg_.enable_tc_gemm) {
    std::string tc_err;
    if (!tc_gemm_.init(ctx_.device, 16ULL << 20, 32ULL << 20, &tc_err)) {
      throw std::runtime_error("DeepSeekGpuBackend: cuBLASLt TC GEMM init failed: " + tc_err);
    }
  }

  upload_static_weights_and_alloc();
  prewarm_lru_slab();

  telemetry_.shard_digests_verified = pack_.shard_digests_verified;
  telemetry_.csa_candidates_max_context = 0;

  const int n_slots = std::max(1, options_.max_batch);
  sessions_.reserve(static_cast<size_t>(n_slots));
  for (int s = 0; s < n_slots; ++s) {
    sessions_.push_back(std::make_unique<DeepSeekGpuSession>(
        state_identity_, pack_.config, gpu_cfg_.max_ctx, ctx_.stream, gpu_cfg_.thermal, cold_payload_tier_));
  }
  session_in_use_.assign(static_cast<size_t>(n_slots), false);
  batch_slots_.resize(static_cast<size_t>(n_slots));
  update_peak_vram_and_rss();
  {
    const auto& pl = host_store_.plan();
    const uint64_t total_model_bytes = pl.vram_dense_bytes + pl.vram_static_routed_bytes + pl.host_routed_bytes;
    if (total_model_bytes >= (64ULL << 20)) {
      const double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();
      ingine::engine::server_log().info(
          "deepseek-v41-cuda: ready in {:.1f}s (backend={}, arch={}, dense_vram={:.2f} GiB, host_routed={:.2f} GiB, max_ctx={})",
          init_s, backend_name_, device_arch_,
          double(dense_vram_bytes_) / double(1ULL << 30),
          double(pl.host_routed_bytes) / double(1ULL << 30),
          gpu_cfg_.max_ctx);
    }
  }
}

void DeepSeekGpuBackend::init_cold_payload_tier() {
  auto st = std::make_shared<DeepSeekColdTierState>();
  st->device_id = ctx_.device;
  st->vram_budget_bytes.store(gpu_cfg_.thermal.vram_cold_budget_bytes, std::memory_order_relaxed);
  st->ram_cap_bytes.store(gpu_cfg_.thermal.ram_q4_cap_bytes, std::memory_order_relaxed);
  CUDA_CHECK(cudaStreamCreateWithFlags(&st->transfer_stream, cudaStreamNonBlocking));

  if (!gpu_cfg_.thermal.nvme_spill_file.empty()) {
    const std::string sp = gpu_cfg_.thermal.nvme_spill_file.string();
    const int fd = ::open(sp.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
      throw std::runtime_error("DeepSeekGpuBackend: cannot open --nvme-spill-file '" + sp + "': " +
                               std::strerror(errno));
    }
    st->nvme_fd = fd;
    st->nvme_path = gpu_cfg_.thermal.nvme_spill_file;
  }

  auto tier = std::make_shared<ingine::thermal_multi::ColdPayloadTier>();
  tier->alloc_payload = [st](std::size_t bytes) -> void* {
    if (bytes == 0) return nullptr;
    // 1. Try Tier-0 VRAM Q4_0 cold backing if budgeted.
    const uint64_t v_budget = st->vram_budget_bytes.load(std::memory_order_relaxed);
    if (v_budget > 0 && bytes <= v_budget && st->transfer_stream != nullptr) {
      uint64_t cur = st->live_vram_bytes.load(std::memory_order_relaxed);
      bool reserved = false;
      while (cur + bytes <= v_budget) {
        if (st->live_vram_bytes.compare_exchange_weak(cur, cur + bytes, std::memory_order_relaxed)) {
          reserved = true;
          break;
        }
      }
      if (reserved) {
        if (cudaSetDevice(st->device_id) == cudaSuccess) {
          void* d_ptr = nullptr;
          if (cudaMalloc(&d_ptr, bytes) == cudaSuccess && d_ptr != nullptr) {
            return new ColdExtHandle{ColdExtHandle::Kind::Vram, d_ptr, 0, bytes};
          }
          (void)cudaGetLastError();
        }
        st->live_vram_bytes.fetch_sub(bytes, std::memory_order_relaxed);
      }
    }
    // 2. If Tier-3 NVMe spill is configured and Host RAM cap is reached, spill to NVMe scratch file.
    if (st->nvme_fd >= 0) {
      const uint64_t rcap = st->ram_cap_bytes.load(std::memory_order_relaxed);
      const uint64_t cur_host = st->live_host_bytes.load(std::memory_order_relaxed);
      if (rcap == 0 || cur_host + bytes > rcap) {
        std::lock_guard<std::mutex> nlk(st->nvme_alloc_mu);
        const uint64_t off = st->nvme_cursor.fetch_add(bytes, std::memory_order_relaxed);
        st->live_nvme_bytes.fetch_add(bytes, std::memory_order_relaxed);
        return new ColdExtHandle{ColdExtHandle::Kind::Nvme, nullptr, off, bytes};
      }
    }
    // 3. Otherwise fall back transparently to Tier-1 Host RAM Q4_0 inside DeepMetalMultiStore.
    st->host_fallbacks.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  };
  tier->free_payload = [st](void* ptr, std::size_t bytes) noexcept {
    auto* h = static_cast<ColdExtHandle*>(ptr);
    if (!h) return;
    if (h->kind == ColdExtHandle::Kind::Vram) {
      if (h->d_ptr) {
        (void)cudaSetDevice(st->device_id);
        (void)cudaFree(h->d_ptr);
      }
      uint64_t cur = st->live_vram_bytes.load(std::memory_order_relaxed);
      while (!st->live_vram_bytes.compare_exchange_weak(cur, (cur >= bytes) ? (cur - bytes) : 0ULL,
                                                        std::memory_order_relaxed)) {}
    } else {
      std::lock_guard<std::mutex> nlk(st->nvme_alloc_mu);
      const uint64_t cur = st->live_nvme_bytes.load(std::memory_order_relaxed);
      const uint64_t next = (cur >= bytes) ? (cur - bytes) : 0ULL;
      st->live_nvme_bytes.store(next, std::memory_order_relaxed);
      if (next == 0ULL && st->nvme_fd >= 0) {
        st->nvme_cursor.store(0ULL, std::memory_order_relaxed);
        if (::ftruncate(st->nvme_fd, 0) != 0) {}
      }
    }
    delete h;
  };
  tier->upload_payload = [st](void* dst_ext, const void* src_host, std::size_t bytes) -> bool {
    auto* h = static_cast<ColdExtHandle*>(dst_ext);
    if (!h || !src_host) return false;
    if (h->kind == ColdExtHandle::Kind::Vram) {
      std::lock_guard<std::mutex> lk(st->transfer_mu);
      if (cudaSetDevice(st->device_id) != cudaSuccess ||
          cudaMemcpyAsync(h->d_ptr, src_host, bytes, cudaMemcpyHostToDevice, st->transfer_stream) != cudaSuccess ||
          cudaStreamSynchronize(st->transfer_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      st->vram_uploads.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    if (st->nvme_fd < 0) return false;
    if (!pwrite_all_fd(st->nvme_fd, src_host, bytes, h->nvme_off)) return false;
    st->nvme_writes.fetch_add(1, std::memory_order_relaxed);
    return true;
  };
  tier->download_payload = [st](void* dst_host, const void* src_ext, std::size_t bytes) -> bool {
    const auto* h = static_cast<const ColdExtHandle*>(src_ext);
    if (!h || !dst_host) return false;
    if (h->kind == ColdExtHandle::Kind::Vram) {
      std::lock_guard<std::mutex> lk(st->transfer_mu);
      if (cudaSetDevice(st->device_id) != cudaSuccess ||
          cudaMemcpyAsync(dst_host, h->d_ptr, bytes, cudaMemcpyDeviceToHost, st->transfer_stream) != cudaSuccess ||
          cudaStreamSynchronize(st->transfer_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      st->vram_downloads.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    if (st->nvme_fd < 0) return false;
    if (!pread_all_fd(st->nvme_fd, dst_host, bytes, h->nvme_off)) return false;
    st->nvme_reads.fetch_add(1, std::memory_order_relaxed);
    return true;
  };
  tier->on_page_host_alloc = [st](uint64_t hb) noexcept {
    st->live_host_bytes.fetch_add(hb, std::memory_order_relaxed);
  };
  tier->on_page_host_free = [st](uint64_t hb) noexcept {
    uint64_t cur = st->live_host_bytes.load(std::memory_order_relaxed);
    while (!st->live_host_bytes.compare_exchange_weak(cur, (cur >= hb) ? (cur - hb) : 0ULL,
                                                      std::memory_order_relaxed)) {}
  };
  cold_tier_state_ = std::move(st);
  cold_payload_tier_ = std::move(tier);
}

void DeepSeekGpuBackend::ensure_rope_table_len(int needed_pos) {
  if (needed_pos + 8 <= rope_table_len_) return;
  const auto& cfg = pack_.config;
  const int new_len = std::max({needed_pos + 64, rope_table_len_ * 2, 64});
  std::vector<float> cos_swa, sin_swa;
  yarn_rope_freqs_ref(cfg.qk_rope_head_dim, new_len, 0, cfg.yarn.theta, cfg.yarn.factor,
                      cfg.yarn.beta_fast, cfg.yarn.beta_slow, &cos_swa, &sin_swa);
  yarn_rope_freqs_ref(cfg.qk_rope_head_dim, new_len,
                      static_cast<int>(cfg.yarn.original_max_position_embeddings),
                      cfg.compress_rope_theta, cfg.yarn.factor,
                      cfg.yarn.beta_fast, cfg.yarn.beta_slow, &h_cos_cmp_, &h_sin_cmp_);
  auto up_rope = [&](const std::vector<float>& src, ingine::DeviceBuffer* dst) {
    if (dst->bytes > 0 && dense_vram_bytes_ >= dst->bytes) dense_vram_bytes_ -= dst->bytes;
    *dst = ingine::DeviceBuffer(src.size() * sizeof(float));
    dst->copy_from_host(src.data(), dst->bytes);
    dense_vram_bytes_ += dst->bytes;
  };
  up_rope(cos_swa, &d_cos_swa_);
  up_rope(sin_swa, &d_sin_swa_);
  up_rope(h_cos_cmp_, &d_cos_cmp_);
  up_rope(h_sin_cmp_, &d_sin_cmp_);
  rope_table_len_ = new_len;
}

DeepSeekGpuBackend::~DeepSeekGpuBackend() {
  ctx_.bind_to_current_thread_noexcept();
  if (ctx_.stream) (void)cudaStreamSynchronize(ctx_.stream);
  dma_.synchronize();
  harvest_dma_timers(/*wait_all=*/true);
  sessions_.clear();
  tc_gemm_.destroy();
  cold_payload_tier_.reset();
  cold_tier_state_.reset();
  if (compute_done_ev_) (void)cudaEventDestroy(compute_done_ev_);
  for (int i = 0; i < kDmaTimerSlots; ++i) {
    if (dma_t_start_[i]) (void)cudaEventDestroy(dma_t_start_[i]);
    if (dma_t_stop_[i]) (void)cudaEventDestroy(dma_t_stop_[i]);
  }
  for (cudaEvent_t ev : dma_ready_ev_) {
    if (ev) (void)cudaEventDestroy(ev);
  }
}

void DeepSeekGpuBackend::upload_static_weights_and_alloc() {
  const auto& cfg = pack_.config;
  const auto& plan = host_store_.plan();
  std::string err;

  auto upload_raw = [&](const std::string& name, ingine::DeviceBuffer* dst, GgmlType* out_type, uint64_t* out_row_bytes = nullptr) {
    std::vector<uint8_t> raw;
    GgufTensorInfo info;
    if (!host_store_.read_tensor_raw(name, &raw, &info, &err)) {
      throw std::runtime_error("upload_raw failed on " + name + ": " + err);
    }
    if (!ggml_type_gpu_supported(info.type)) {
      throw std::runtime_error("Unsupported GGML GPU tensor type on " + name);
    }
    if (out_type) *out_type = info.type;
    if (out_row_bytes && !info.dims.empty()) {
      *out_row_bytes = compute_tensor_bytes(info.type, {info.dims[0]});
    }
    *dst = ingine::DeviceBuffer(raw.size());
    dst->copy_from_host(raw.data(), raw.size());
    dense_vram_bytes_ += raw.size();
  };

  auto load_f32_vec = [&](const std::string& name) -> std::vector<float> {
    std::vector<uint8_t> raw;
    GgufTensorInfo info;
    if (!host_store_.read_tensor_raw(name, &raw, &info, &err)) {
      throw std::runtime_error("load_f32_vec failed on " + name + ": " + err);
    }
    DeepSeekTensorSlice sl;
    sl.name = name;
    sl.ggml_type = info.type;
    for (uint64_t d : info.dims) sl.dims.push_back(static_cast<int64_t>(d));
    sl.raw_bytes = std::move(raw);
    std::vector<float> vals;
    if (!sl.dequantize_all(&vals, &err)) {
      throw std::runtime_error("dequantize_all failed on " + name + ": " + err);
    }
    return vals;
  };

  auto upload_f32 = [&](const std::string& name, ingine::DeviceBuffer* dst) {
    const std::vector<float> vals = load_f32_vec(name);
    *dst = ingine::DeviceBuffer(vals.size() * sizeof(float));
    dst->copy_from_host(vals.data(), vals.size() * sizeof(float));
    dense_vram_bytes_ += dst->bytes;
  };

  upload_raw("token_embd.weight", &d_token_embd_, &tok_emb_type_, &tok_emb_row_bytes_);
  upload_f32("output_norm.weight", &d_output_norm_);
  upload_raw("output.weight", &d_output_, &output_type_);

  d_layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    auto& dl = d_layers_[static_cast<size_t>(l)];
    upload_f32(blk_name(l, "attn_norm.weight"), &dl.attn_norm);
    upload_raw(blk_name(l, "attn_q_a.weight"), &dl.attn_q_a, &dl.q_a_type);
    upload_f32(blk_name(l, "attn_q_a_norm.weight"), &dl.attn_q_a_norm);
    upload_raw(blk_name(l, "attn_q_b.weight"), &dl.attn_q_b, &dl.q_b_type);
    upload_raw(blk_name(l, "attn_kv.weight"), &dl.attn_kv, &dl.kv_type);
    upload_f32(blk_name(l, "attn_kv_a_norm.weight"), &dl.attn_kv_a_norm);
    upload_f32(blk_name(l, "attn_sinks.weight"), &dl.attn_sinks);
    upload_raw(blk_name(l, "attn_output_a.weight"), &dl.attn_output_a, &dl.wo_a_type);
    upload_raw(blk_name(l, "attn_output_b.weight"), &dl.attn_output_b, &dl.wo_b_type);

    upload_raw(blk_name(l, "hc_attn_fn.weight"), &dl.hc_attn_fn, &dl.hc_attn_fn_type);
    upload_f32(blk_name(l, "hc_attn_base.weight"), &dl.hc_attn_base);
    upload_f32(blk_name(l, "hc_attn_scale.weight"), &dl.hc_attn_scale);
    upload_raw(blk_name(l, "hc_ffn_fn.weight"), &dl.hc_ffn_fn, &dl.hc_ffn_fn_type);
    upload_f32(blk_name(l, "hc_ffn_base.weight"), &dl.hc_ffn_base);
    upload_f32(blk_name(l, "hc_ffn_scale.weight"), &dl.hc_ffn_scale);

    upload_f32(blk_name(l, "ffn_norm.weight"), &dl.ffn_norm);
    upload_raw(blk_name(l, "ffn_gate_inp.weight"), &dl.ffn_gate_inp, &dl.gate_inp_type);
    upload_f32(blk_name(l, "exp_probs_b.bias"), &dl.ffn_exp_probs_b);
    upload_raw(blk_name(l, "ffn_gate_shexp.weight"), &dl.ffn_gate_shexp, &dl.sh_g_type);
    upload_raw(blk_name(l, "ffn_up_shexp.weight"), &dl.ffn_up_shexp, &dl.sh_u_type);
    upload_raw(blk_name(l, "ffn_down_shexp.weight"), &dl.ffn_down_shexp, &dl.sh_d_type);

    if (cfg.is_kv_source_layer(l)) {
      upload_f32(blk_name(l, "attn_compressor_norm.weight"), &dl.attn_compressor_norm);
      upload_raw(blk_name(l, "attn_compressor_kv.weight"), &dl.attn_compressor_kv, &dl.comp_kv_type);
      const int ratio = (static_cast<size_t>(l) < cfg.compress_ratios.size()) ? cfg.compress_ratios[l] : 1;
      if (ratio > 1) {
        upload_raw(blk_name(l, "attn_compressor_gate.weight"), &dl.attn_compressor_gate, &dl.comp_gate_type);
      }
      upload_f32(blk_name(l, "indexer.k_norm.weight"), &dl.indexer_k_norm);
      upload_raw(blk_name(l, "indexer.attn_k.weight"), &dl.indexer_attn_k, &dl.idx_k_type);
    }
    if (cfg.is_index_source_layer(l)) {
      upload_raw(blk_name(l, "indexer.attn_q_b.weight"), &dl.indexer_attn_q_b, &dl.idx_qb_type);
      upload_raw(blk_name(l, "indexer.proj.weight"), &dl.indexer_proj, &dl.idx_proj_type);
    }
    if (cfg.is_engram_layer(l)) {
      if (cfg.schema_kind == GgufSchemaKind::SchemaA_Engram) {
        upload_raw(blk_name(l, "engram_wkv.weight"), &dl.engram_wkv, &dl.engram_wkv_type);
        std::vector<float> eq = load_f32_vec(blk_name(l, "engram_q.weight"));
        const std::vector<float> ek = load_f32_vec(blk_name(l, "engram_k.weight"));
        for (size_t i = 0; i < eq.size() && i < ek.size(); ++i) eq[i] *= ek[i];
        dl.engram_weight_qk = ingine::DeviceBuffer(eq.size() * sizeof(float));
        dl.engram_weight_qk.copy_from_host(eq.data(), dl.engram_weight_qk.bytes);
        dense_vram_bytes_ += dl.engram_weight_qk.bytes;
      } else {
        upload_raw(blk_name(l, "engram_kv.weight"), &dl.engram_wkv, &dl.engram_wkv_type);
        upload_f32(blk_name(l, "engram_gate.weight"), &dl.engram_weight_qk);
      }
    }
  }

  // RoPE tables covering up to max_ctx + 8 (lazily extended if Thermal KV exceeds max_ctx).
  ensure_rope_table_len(gpu_cfg_.max_ctx);

  // Preallocated scratch buffers (zero per-step cudaMalloc/cudaFree; sized for max(prefill_chunk, max_batch)).
  const size_t max_b = static_cast<size_t>(std::max(1, options_.max_batch));
  const size_t mc = std::max(static_cast<size_t>(gpu_cfg_.prefill_chunk), max_b);
  const size_t mctx = static_cast<size_t>(gpu_cfg_.max_ctx);
  const size_t H = static_cast<size_t>(cfg.hidden_size);
  const size_t V = static_cast<size_t>(cfg.vocab_size);
  const size_t hc = static_cast<size_t>(cfg.hc_mult);
  const size_t hc_dim = hc * H;
  const size_t mix_hc = (2ULL + hc) * hc;
  const size_t hd = static_cast<size_t>(cfg.head_dim);
  const size_t nh = static_cast<size_t>(cfg.num_attention_heads);
  const size_t ql = static_cast<size_t>(cfg.q_lora_rank);
  const size_t og_ol = static_cast<size_t>(cfg.o_groups) * static_cast<size_t>(cfg.o_lora_rank);
  const size_t win = static_cast<size_t>(cfg.sliding_window);
  const size_t inter = static_cast<size_t>(cfg.moe_intermediate_size);
  const size_t ne = static_cast<size_t>(cfg.n_routed_experts);
  const size_t topk = static_cast<size_t>(cfg.num_experts_per_tok);
  const size_t idx_h = static_cast<size_t>(cfg.index_n_heads);
  const size_t idx_d = static_cast<size_t>(cfg.index_head_dim);
  const size_t idx_k = static_cast<size_t>(cfg.index_topk);
  const size_t eg_cols = static_cast<size_t>(std::max(1, cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads);
  const size_t eg_dim = static_cast<size_t>(cfg.engram_head_dim);

  ws_.token_ids_dev = ingine::DeviceBuffer(mc * sizeof(int32_t));
  ws_.tok_emb_f32 = ingine::DeviceBuffer(mc * H * sizeof(float));
  ws_.h_stream = ingine::DeviceBuffer(mc * hc_dim * sizeof(float));
  ws_.pre_mix = ingine::DeviceBuffer(mc * hc * sizeof(float));
  ws_.collapsed = ingine::DeviceBuffer(mc * H * sizeof(float));
  ws_.normed_out = ingine::DeviceBuffer(max_b * H * sizeof(float));
  ws_.logits_f32 = ingine::DeviceBuffer(max_b * V * sizeof(float));
  ws_.argmax_i32 = ingine::DeviceBuffer(sizeof(int32_t));

  ws_.res = ingine::DeviceBuffer(mc * hc_dim * sizeof(float));
  ws_.norm_hc = ingine::DeviceBuffer(mc * hc_dim * sizeof(float));
  ws_.mixes = ingine::DeviceBuffer(mc * mix_hc * sizeof(float));
  ws_.attn_pre = ingine::DeviceBuffer(mc * hc * sizeof(float));
  ws_.attn_post = ingine::DeviceBuffer(mc * hc * sizeof(float));
  ws_.attn_comb = ingine::DeviceBuffer(mc * hc * hc * sizeof(float));
  ws_.ffn_pre = ingine::DeviceBuffer(mc * hc * sizeof(float));
  ws_.ffn_post = ingine::DeviceBuffer(mc * hc * sizeof(float));
  ws_.ffn_comb = ingine::DeviceBuffer(mc * hc * hc * sizeof(float));
  ws_.x_sub = ingine::DeviceBuffer(mc * H * sizeof(float));
  ws_.x_norm = ingine::DeviceBuffer(mc * H * sizeof(float));
  ws_.qr_raw = ingine::DeviceBuffer(mc * ql * sizeof(float));
  ws_.qr = ingine::DeviceBuffer(mc * ql * sizeof(float));
  ws_.q = ingine::DeviceBuffer(mc * nh * hd * sizeof(float));
  ws_.wkv_raw = ingine::DeviceBuffer(mc * hd * sizeof(float));
  ws_.wkv = ingine::DeviceBuffer(mc * hd * sizeof(float));
  ws_.win_seq = ingine::DeviceBuffer((win + mc) * hd * sizeof(float));
  ws_.win_idxs = ingine::DeviceBuffer(mc * win * sizeof(int32_t));
  ws_.ckv = ingine::DeviceBuffer(mc * hd * sizeof(float));
  ws_.cgate = ingine::DeviceBuffer(mc * hd * sizeof(float));
  ws_.latent = ingine::DeviceBuffer(mc * hd * sizeof(float));
  ws_.idx_k_raw = ingine::DeviceBuffer(mc * idx_d * sizeof(float));
  ws_.idx_q = ingine::DeviceBuffer(mc * idx_h * idx_d * sizeof(float));
  ws_.idx_pw = ingine::DeviceBuffer(mc * idx_h * sizeof(float));
  ws_.scores_ws = ingine::DeviceBuffer(mc * mctx * sizeof(float));
  const size_t max_blk = (mctx + static_cast<size_t>(std::max(1, cfg.candidate_block_size)) - 1) /
                         static_cast<size_t>(std::max(1, cfg.candidate_block_size));
  ws_.bmax_ws = ingine::DeviceBuffer(mc * std::max<size_t>(1, max_blk) * sizeof(float));
  ws_.cand_mask = ingine::DeviceBuffer(mc * mctx);
  ws_.topk_idxs = ingine::DeviceBuffer(mc * std::max<size_t>(1, idx_k) * sizeof(int32_t));
  ws_.combined_kv = ingine::DeviceBuffer((win + mc + mctx) * hd * sizeof(float));
  ws_.combined_idxs = ingine::DeviceBuffer(mc * (win + idx_k) * sizeof(int32_t));
  ws_.attn_o = ingine::DeviceBuffer(mc * nh * hd * sizeof(float));
  ws_.wo_a = ingine::DeviceBuffer(mc * og_ol * sizeof(float));
  ws_.attn_proj = ingine::DeviceBuffer(mc * H * sizeof(float));

  ws_.gate_logits = ingine::DeviceBuffer(mc * ne * sizeof(float));
  ws_.tok_exps = ingine::DeviceBuffer(mc * topk * sizeof(int32_t));
  ws_.tok_w = ingine::DeviceBuffer(mc * topk * sizeof(float));
  ws_.sh_g = ingine::DeviceBuffer(mc * inter * sizeof(float));
  ws_.sh_u = ingine::DeviceBuffer(mc * inter * sizeof(float));
  ws_.sh_h = ingine::DeviceBuffer(mc * inter * sizeof(float));
  ws_.moe_out = ingine::DeviceBuffer(mc * H * sizeof(float));
  const size_t moe_rows_cap = std::max<size_t>(mc * topk, topk);
  ws_.exp_tok_rows = ingine::DeviceBuffer(moe_rows_cap * sizeof(int32_t));
  ws_.exp_weights = ingine::DeviceBuffer(moe_rows_cap * sizeof(float));
  h_exp_tok_rows_ = ingine::MappedHostBuffer(moe_rows_cap * sizeof(int32_t));
  h_exp_weights_ = ingine::MappedHostBuffer(moe_rows_cap * sizeof(float));
  ws_.exp_in = ingine::DeviceBuffer(mc * H * sizeof(float));
  ws_.exp_g = ingine::DeviceBuffer(mc * inter * sizeof(float));
  ws_.exp_u = ingine::DeviceBuffer(mc * inter * sizeof(float));
  ws_.exp_h = ingine::DeviceBuffer(mc * inter * sizeof(float));
  ws_.exp_d = ingine::DeviceBuffer(mc * H * sizeof(float));

  // Worst-case 4B per elem for Engram raw upload staging.
  ws_.eg_raw = ingine::DeviceBuffer(mc * eg_cols * eg_dim * sizeof(float));
  ws_.eg_mask = ingine::DeviceBuffer(mc);
  ws_.eg_emb = ingine::DeviceBuffer(mc * eg_cols * eg_dim * sizeof(float));
  ws_.eg_kv_all = ingine::DeviceBuffer(mc * (hc + 1) * H * sizeof(float));
  ws_.eg_k = ingine::DeviceBuffer(mc * hc_dim * sizeof(float));
  ws_.eg_v = ingine::DeviceBuffer(mc * H * sizeof(float));
  ws_.h_next = ingine::DeviceBuffer(mc * hc_dim * sizeof(float));

  h_logits_staging_.resize(max_b * V);

  // Optional static VRAM overflow layers + dynamic VRAM LRU slab + Tier 1 HostRegion + PinnedBounceRing.
  if (plan.vram_static_routed_bytes > 0) {
    d_static_routed_ = ingine::DeviceBuffer(plan.vram_static_routed_bytes);
    dense_vram_bytes_ += d_static_routed_.bytes;
  }
  lru_slab_ = ingine::VramLruSlab(static_cast<int>(plan.vram_lru_num_slots), plan.vram_lru_slot_bytes);
  if (plan.host_routed_bytes > 0) {
    host_region_ = ingine::HostRegion(plan.host_routed_bytes);
    if (!host_store_.populate_routed_host_buffer(host_region_.data(), host_region_.size(), &err)) {
      throw std::runtime_error("populate_routed_host_buffer failed: " + err);
    }
    if (gpu_cfg_.pin_host_region) {
      (void)host_region_.register_with_cuda();
    }
  }
  bounce_ring_ = ingine::PinnedBounceRing(std::max(1, gpu_cfg_.bounce_ring_slots), plan.vram_lru_slot_bytes);
  h_bounce_staging_.resize(plan.vram_lru_slot_bytes);

  if (plan.vram_static_routed_bytes > 0) {
    auto* d_base = static_cast<uint8_t*>(d_static_routed_.p);
    for (const auto& lay : plan.layer_experts) {
      if (!lay.placed_in_vram_static) continue;
      for (int32_t e = 0; e < lay.n_experts; ++e) {
        auto bslot = bounce_ring_.acquire();
        if (!host_store_.read_routed_expert_packed_from_disk(
                lay.layer_idx, e, bslot.ptr, bounce_ring_.slot_bytes(), &err)) {
          throw std::runtime_error("static VRAM layer preload failed: " + err);
        }
        uint8_t* dst = d_base + lay.vram_static_base_offset + static_cast<uint64_t>(e) * lay.slot_bytes;
        dma_.copy_h2d_async(dst, bslot.ptr, lay.slot_bytes);
        bounce_ring_.mark_submitted(bslot.index, dma_.stream());
      }
    }
    dma_.synchronize();
  }
}

void DeepSeekGpuBackend::prewarm_lru_slab() {
  if (gpu_cfg_.prewarm_experts_per_layer <= 0) return;
  const auto& lays = host_store_.plan().layer_experts;
  int remaining = lru_slab_.capacity();
  for (size_t l = 0; l < lays.size() && remaining > 0; ++l) {
    if (lays[l].placed_in_vram_static) continue;
    const int k = std::min({gpu_cfg_.prewarm_experts_per_layer, lays[l].n_experts, remaining});
    for (int e = 0; e < k && remaining > 0; ++e) {
      (void)acquire_routed_expert_device_ptr(static_cast<int>(l), e);
      --remaining;
    }
  }
  dma_.synchronize();
  CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));
  // Reset counters after cold warmup so telemetry reflects actual inference hits/misses.
  reset_telemetry();
}

void DeepSeekGpuBackend::harvest_dma_timers(bool wait_all) const {
  for (int i = 0; i < kDmaTimerSlots; ++i) {
    if (!dma_t_pending_[i]) continue;
    if (wait_all) {
      CUDA_CHECK(cudaEventSynchronize(dma_t_stop_[i]));
    } else if (cudaEventQuery(dma_t_stop_[i]) != cudaSuccess) {
      continue;
    }
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, dma_t_start_[i], dma_t_stop_[i]));
    telemetry_.pcie_h2d_ms += static_cast<double>(ms);
    dma_t_pending_[i] = false;
  }
}

void DeepSeekGpuBackend::enqueue_expert_dma(int layer_idx,
                                            int expert_id,
                                            uint8_t* dst_vram,
                                            cudaEvent_t ready_ev) {
  const auto& lay = host_store_.plan().layer_experts[static_cast<size_t>(layer_idx)];
  const void* h_src = nullptr;
  int bounce_idx = -1;
  std::string err;

  if (lay.placed_in_host_ram && host_region_.registered()) {
    h_src = reinterpret_cast<const uint8_t*>(host_region_.data()) +
            lay.host_region_base_offset + static_cast<uint64_t>(expert_id) * lay.slot_bytes;
  } else {
    auto bslot = bounce_ring_.acquire();
    bounce_idx = bslot.index;
    bool from_host = false;
    if (!host_store_.fetch_routed_expert_packed(
            layer_idx, expert_id,
            host_region_.data(), host_region_.size(),
            bslot.ptr, bounce_ring_.slot_bytes(), &from_host, &err)) {
      throw std::runtime_error("fetch_routed_expert_packed failed: " + err);
    }
    if (!from_host) ++telemetry_.nvme_expert_fallbacks;
    h_src = bslot.ptr;
  }

  harvest_dma_timers(/*wait_all=*/false);
  const int tslot = dma_t_cursor_;
  dma_t_cursor_ = (dma_t_cursor_ + 1) % kDmaTimerSlots;
  if (dma_t_pending_[tslot]) {
    CUDA_CHECK(cudaEventSynchronize(dma_t_stop_[tslot]));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, dma_t_start_[tslot], dma_t_stop_[tslot]));
    telemetry_.pcie_h2d_ms += static_cast<double>(ms);
    dma_t_pending_[tslot] = false;
  }

  CUDA_CHECK(cudaEventRecord(dma_t_start_[tslot], dma_.stream()));
  dma_.copy_h2d_async(dst_vram, h_src, lay.slot_bytes);
  CUDA_CHECK(cudaEventRecord(dma_t_stop_[tslot], dma_.stream()));
  dma_t_pending_[tslot] = true;
  if (bounce_idx >= 0) bounce_ring_.mark_submitted(bounce_idx, dma_.stream());
  if (ready_ev != nullptr) {
    CUDA_CHECK(cudaEventRecord(ready_ev, dma_.stream()));
  }
  telemetry_.pcie_h2d_gb += static_cast<double>(lay.slot_bytes) / 1e9;
}

const uint8_t* DeepSeekGpuBackend::acquire_routed_expert_device_ptr(int layer_idx, int expert_id) {
  const auto& lay = host_store_.plan().layer_experts[static_cast<size_t>(layer_idx)];
  if (lay.placed_in_vram_static) {
    ++telemetry_.lru_hits;
    return static_cast<const uint8_t*>(d_static_routed_.p) +
           lay.vram_static_base_offset + static_cast<uint64_t>(expert_id) * lay.slot_bytes;
  }
  const uint64_t key = expert_lru_key(layer_idx, expert_id);
  const auto acq = lru_slab_.acquire(key, ++pin_gen_, /*priority=*/false);
  if (acq.hit) {
    ++telemetry_.lru_hits;
    return acq.vram_ptr;
  }
  ++telemetry_.lru_misses;
  if (acq.evicted) ++telemetry_.lru_evictions;

  CUDA_CHECK(cudaEventRecord(compute_done_ev_, ctx_.stream));
  CUDA_CHECK(cudaStreamWaitEvent(dma_.stream(), compute_done_ev_, 0));
  enqueue_expert_dma(layer_idx, expert_id, acq.vram_ptr, dma_ready_ev_[0]);
  CUDA_CHECK(cudaStreamWaitEvent(ctx_.stream, dma_ready_ev_[0], 0));
  return acq.vram_ptr;
}

cudaError_t DeepSeekGpuBackend::dispatch_linear_f32(GgmlType type,
                                                    const void* d_w_raw,
                                                    const float* d_x,
                                                    int m,
                                                    int out_f,
                                                    int in_f,
                                                    float* d_out) {
  if (gpu_cfg_.enable_tc_gemm && tc_gemm_.initialized() && m >= 2) {
    return tc_gemm_.launch_tc_linear_f32(type, d_w_raw, d_x, m, out_f, in_f, d_out, ctx_.stream);
  }
  return launch_ggml_linear_f32(type, d_w_raw, d_x, m, out_f, in_f, d_out, ctx_.stream);
}

cudaError_t DeepSeekGpuBackend::dispatch_grouped_wo_a_f32(GgmlType type,
                                                          const void* d_w_raw,
                                                          const float* d_x,
                                                          int m,
                                                          int o_groups,
                                                          int o_lora_rank,
                                                          int group_in_dim,
                                                          float* d_out) {
  if (gpu_cfg_.enable_tc_gemm && tc_gemm_.initialized() && m >= 2) {
    return tc_gemm_.launch_tc_grouped_wo_a_f32(type, d_w_raw, d_x, m, o_groups, o_lora_rank,
                                               group_in_dim, d_out, ctx_.stream);
  }
  return launch_ggml_grouped_wo_a_f32(type, d_w_raw, d_x, m, o_groups, o_lora_rank,
                                      group_in_dim, d_out, ctx_.stream);
}

void DeepSeekGpuBackend::maybe_compact_kv_source_layer(DeepSeekGpuSession& sess,
                                                       int layer_idx,
                                                       int incoming_groups) {
  if (!gpu_cfg_.thermal.enabled) return;
  auto& lk = sess.layer_kv_[static_cast<size_t>(layer_idx)];
  if (!lk.is_kv_source || !lk.thermal_store || lk.compress_ratio <= 0) return;

  const int ratio = lk.compress_ratio;
  const int inc = std::max(0, incoming_groups);
  const int comp_vram_max = std::min(lk.max_comp, std::max(4, gpu_cfg_.thermal.vram_max_tokens / ratio));
  if (lk.comp_len_seen + inc <= comp_vram_max && lk.comp_len_seen + inc <= lk.max_comp) return;

  const int comp_vram_target = std::min(comp_vram_max - 1, std::max(2, gpu_cfg_.thermal.vram_target_tokens / ratio));
  const int n_sinks = std::max(1, std::min(gpu_cfg_.thermal.n_sinks / std::max(1, ratio), comp_vram_target / 4));
  const int max_evictable = lk.comp_len_seen - n_sinks - 1;
  if (max_evictable <= 0) return;
  const int need_for_target = lk.comp_len_seen + inc - comp_vram_target;
  const int need_for_cap = lk.comp_len_seen + inc - lk.max_comp;
  const int n_evict = std::min(max_evictable, std::max({1, need_for_target, need_for_cap}));

  const auto& cfg = pack_.config;
  const int hd = cfg.head_dim;
  const int idx_d = cfg.index_head_dim;
  const int rope_dim = cfg.qk_rope_head_dim;

  // Ensure sidecar metadata vectors cover all active physical slots.
  if (lk.comp_is_rehydrated.size() < static_cast<size_t>(lk.comp_len_seen)) {
    lk.comp_is_rehydrated.resize(static_cast<size_t>(lk.comp_len_seen), 0U);
  }

  // Copy evicted region [n_sinks, n_sinks + n_evict) and surviving tail to host.
  const int tail_len = lk.comp_len_seen - (n_sinks + n_evict);
  std::vector<float> h_evict_kv(static_cast<size_t>(n_evict) * hd);
  std::vector<float> h_evict_ik(static_cast<size_t>(n_evict) * idx_d);
  std::vector<float> h_tail_kv(static_cast<size_t>(tail_len) * hd);
  std::vector<float> h_tail_ik(static_cast<size_t>(tail_len) * idx_d);

  const float* d_kv = static_cast<const float*>(lk.compress_kv_cache.p);
  const float* d_ik = static_cast<const float*>(lk.indexer_k_cache.p);
  CUDA_CHECK(cudaMemcpyAsync(h_evict_kv.data(), d_kv + static_cast<size_t>(n_sinks) * hd,
                             h_evict_kv.size() * sizeof(float), cudaMemcpyDeviceToHost, ctx_.stream));
  CUDA_CHECK(cudaMemcpyAsync(h_evict_ik.data(), d_ik + static_cast<size_t>(n_sinks) * idx_d,
                             h_evict_ik.size() * sizeof(float), cudaMemcpyDeviceToHost, ctx_.stream));
  if (tail_len > 0) {
    CUDA_CHECK(cudaMemcpyAsync(h_tail_kv.data(), d_kv + static_cast<size_t>(n_sinks + n_evict) * hd,
                               h_tail_kv.size() * sizeof(float), cudaMemcpyDeviceToHost, ctx_.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_tail_ik.data(), d_ik + static_cast<size_t>(n_sinks + n_evict) * idx_d,
                               h_tail_ik.size() * sizeof(float), cudaMemcpyDeviceToHost, ctx_.stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));

  // Partition evicted slots into un-parked live slots (to inverse-RoPE & park) vs already-parked
  // rehydrated slots (drop from VRAM cleanly without duplicate parking and decrement comp_rehydrated_groups).
  std::vector<float> h_live_kv;
  std::vector<float> h_live_ik;
  std::vector<int32_t> live_toks;
  std::vector<int32_t> live_rpos;
  h_live_kv.reserve(h_evict_kv.size());
  h_live_ik.reserve(h_evict_ik.size());
  live_toks.reserve(static_cast<size_t>(n_evict));
  live_rpos.reserve(static_cast<size_t>(n_evict));
  int dropped_rehydrated = 0;

  for (int g = 0; g < n_evict; ++g) {
    const size_t sidx = static_cast<size_t>(n_sinks + g);
    if (sidx < lk.comp_is_rehydrated.size() && lk.comp_is_rehydrated[sidx] != 0U) {
      ++dropped_rehydrated;
      continue;
    }
    const int rpos = (sidx < lk.comp_rope_pos.size())
                         ? lk.comp_rope_pos[sidx]
                         : static_cast<int>((lk.comp_evicted_groups + static_cast<int>(live_rpos.size())) * ratio);
    ensure_rope_table_len(rpos + 2);
    const size_t kv_off = h_live_kv.size();
    const size_t ik_off = h_live_ik.size();
    h_live_kv.resize(kv_off + static_cast<size_t>(hd));
    h_live_ik.resize(ik_off + static_cast<size_t>(idx_d));
    apply_rope_norm_ref(h_evict_kv.data() + static_cast<size_t>(g) * hd,
                        h_cos_cmp_.data(), h_sin_cmp_.data(),
                        1, 1, hd, rope_dim, rpos, 1, /*inverse=*/true,
                        h_live_kv.data() + kv_off);
    apply_rope_norm_ref(h_evict_ik.data() + static_cast<size_t>(g) * idx_d,
                        h_cos_cmp_.data(), h_sin_cmp_.data(),
                        1, 1, idx_d, rope_dim, rpos, 1, /*inverse=*/true,
                        h_live_ik.data() + ik_off);
    live_toks.push_back(sidx < lk.comp_group_tokens.size() ? lk.comp_group_tokens[sidx] : 0);
    live_rpos.push_back(rpos);
  }

  // Park only newly evicted live slots into DeepMetalMultiStore (Tier-0 VRAM -> Tier-1 Host RAM -> Tier-3 NVMe).
  const int n_live = static_cast<int>(live_rpos.size());
  const int mp = std::max(1, lk.thermal_store->geometry().micro_page_tokens);
  int parked_now = 0;
  for (int off = 0; off < n_live; off += mp) {
    const int plen = std::min(mp, n_live - off);
    const int64_t logical_start = static_cast<int64_t>(lk.comp_evicted_groups + off);
    std::vector<const float*> k_ptrs = {h_live_kv.data() + static_cast<size_t>(off) * hd};
    std::vector<const float*> v_ptrs;
    std::vector<const float*> aux_ptrs = {h_live_ik.data() + static_cast<size_t>(off) * idx_d};
    std::vector<int32_t> page_toks(live_toks.begin() + off, live_toks.begin() + off + plen);
    std::vector<int32_t> page_rpos(live_rpos.begin() + off, live_rpos.begin() + off + plen);
    const int pid = lk.thermal_store->park_page_pre_rope_f32(
        logical_start, plen, k_ptrs, v_ptrs, &aux_ptrs, /*thermal_score=*/1.0, &page_toks);
    if (pid >= 0) {
      lk.parked_page_rope_pos[logical_start] = std::move(page_rpos);
      ++parked_now;
    }
  }

  // Compact surviving hot tail down to [n_sinks .. n_sinks + tail_len).
  // CSA window_kv_cache, comp_partial_kv, and comp_partial_score remain 100% untouched.
  if (tail_len > 0) {
    float* d_kv_mut = static_cast<float*>(lk.compress_kv_cache.p);
    float* d_ik_mut = static_cast<float*>(lk.indexer_k_cache.p);
    CUDA_CHECK(cudaMemcpyAsync(d_kv_mut + static_cast<size_t>(n_sinks) * hd, h_tail_kv.data(),
                               h_tail_kv.size() * sizeof(float), cudaMemcpyHostToDevice, ctx_.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ik_mut + static_cast<size_t>(n_sinks) * idx_d, h_tail_ik.data(),
                               h_tail_ik.size() * sizeof(float), cudaMemcpyHostToDevice, ctx_.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));
  }
  lk.comp_len_seen = n_sinks + tail_len;
  lk.comp_evicted_groups += n_live;
  lk.comp_rehydrated_groups = std::max(0, lk.comp_rehydrated_groups - dropped_rehydrated);
  if (static_cast<size_t>(n_sinks + n_evict) <= lk.comp_rope_pos.size()) {
    lk.comp_rope_pos.erase(lk.comp_rope_pos.begin() + n_sinks, lk.comp_rope_pos.begin() + n_sinks + n_evict);
  }
  if (static_cast<size_t>(n_sinks + n_evict) <= lk.comp_group_tokens.size()) {
    lk.comp_group_tokens.erase(lk.comp_group_tokens.begin() + n_sinks, lk.comp_group_tokens.begin() + n_sinks + n_evict);
  }
  if (static_cast<size_t>(n_sinks + n_evict) <= lk.comp_is_rehydrated.size()) {
    lk.comp_is_rehydrated.erase(lk.comp_is_rehydrated.begin() + n_sinks, lk.comp_is_rehydrated.begin() + n_sinks + n_evict);
  }
  ++thermal_compactions_;
  thermal_pages_parked_ += static_cast<uint64_t>(parked_now);
}

void DeepSeekGpuBackend::maybe_rehydrate_kv_source_layer(DeepSeekGpuSession& sess,
                                                         int layer_idx,
                                                         const float* d_q_pre_rope,
                                                         int n_q_tokens,
                                                         std::span<const std::int32_t> query_tokens,
                                                         int reserve_new_groups) {
  if (!gpu_cfg_.thermal.enabled || n_q_tokens <= 0 || !d_q_pre_rope) return;
  auto& lk = sess.layer_kv_[static_cast<size_t>(layer_idx)];
  if (!lk.is_kv_source || !lk.thermal_store || lk.thermal_store->page_count() == 0 ||
      lk.comp_rehydrated_groups > 0) {
    return;
  }
  const int avail = lk.max_comp - lk.comp_len_seen - std::max(0, reserve_new_groups);
  if (avail <= 0) return;

  const auto& cfg = pack_.config;
  const int nh = cfg.num_attention_heads;
  const int hd = cfg.head_dim;
  const int idx_d = cfg.index_head_dim;
  const int rope_dim = cfg.qk_rope_head_dim;

  const int probe_q = std::min(n_q_tokens, std::max(1, gpu_cfg_.thermal.q_tail_tokens));
  const int q_off = n_q_tokens - probe_q;
  std::vector<float> h_q(static_cast<size_t>(probe_q) * nh * hd);
  CUDA_CHECK(cudaMemcpyAsync(h_q.data(), d_q_pre_rope + static_cast<size_t>(q_off) * nh * hd,
                             h_q.size() * sizeof(float), cudaMemcpyDeviceToHost, ctx_.stream));
  CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));

  std::vector<int32_t> q_tok_ids;
  if (!query_tokens.empty()) {
    const size_t q_take = std::min<size_t>(query_tokens.size(), static_cast<size_t>(probe_q));
    q_tok_ids.assign(query_tokens.end() - static_cast<std::ptrdiff_t>(q_take), query_tokens.end());
  }

  const std::vector<std::vector<float>> q_layers = {h_q};
  const auto hits = lk.thermal_store->retrieve_top_k_v3(
      q_layers, probe_q, std::max(1, gpu_cfg_.thermal.rehydrate_top_k),
      gpu_cfg_.thermal.retrieval_opts, q_tok_ids.empty() ? nullptr : &q_tok_ids);

  std::vector<float> rehy_kv;
  std::vector<float> rehy_ik;
  std::vector<int32_t> rehy_rpos;
  int added_groups = 0;
  int pages_ok = 0;

  for (const auto& hit : hits) {
    if (added_groups >= avail) break;
    std::vector<std::vector<float>> out_k, out_v, out_aux;
    if (!lk.thermal_store->rehydrate_page_f32(hit.page_id, out_k, out_v, &out_aux)) {
      throw std::runtime_error("DeepSeekGpuBackend Thermal KV CRC32C rehydrate failed on page " +
                               std::to_string(hit.page_id));
    }
    if (out_k.empty() || out_aux.empty()) continue;
    const int plen = static_cast<int>(out_k[0].size() / static_cast<size_t>(hd));
    const int take = std::min(plen, avail - added_groups);
    if (take <= 0) break;

    auto rp_it = lk.parked_page_rope_pos.find(hit.logical_start);
    for (int g = 0; g < take; ++g) {
      const int rpos = (rp_it != lk.parked_page_rope_pos.end() && static_cast<size_t>(g) < rp_it->second.size())
                           ? rp_it->second[static_cast<size_t>(g)]
                           : static_cast<int>((hit.logical_start + g) * lk.compress_ratio);
      ensure_rope_table_len(rpos + 2);
      apply_rope_norm_ref(out_k[0].data() + static_cast<size_t>(g) * hd,
                          h_cos_cmp_.data(), h_sin_cmp_.data(),
                          1, 1, hd, rope_dim, rpos, 1, /*inverse=*/false,
                          out_k[0].data() + static_cast<size_t>(g) * hd);
      apply_rope_norm_ref(out_aux[0].data() + static_cast<size_t>(g) * idx_d,
                          h_cos_cmp_.data(), h_sin_cmp_.data(),
                          1, 1, idx_d, rope_dim, rpos, 1, /*inverse=*/false,
                          out_aux[0].data() + static_cast<size_t>(g) * idx_d);
      rehy_rpos.push_back(rpos);
    }
    rehy_kv.insert(rehy_kv.end(), out_k[0].begin(), out_k[0].begin() + static_cast<std::ptrdiff_t>(take) * hd);
    rehy_ik.insert(rehy_ik.end(), out_aux[0].begin(), out_aux[0].begin() + static_cast<std::ptrdiff_t>(take) * idx_d);
    added_groups += take;
    ++pages_ok;
  }

  if (added_groups > 0) {
    float* d_kv = static_cast<float*>(lk.compress_kv_cache.p) + static_cast<size_t>(lk.comp_len_seen) * hd;
    float* d_ik = static_cast<float*>(lk.indexer_k_cache.p) + static_cast<size_t>(lk.comp_len_seen) * idx_d;
    CUDA_CHECK(cudaMemcpyAsync(d_kv, rehy_kv.data(), rehy_kv.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx_.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ik, rehy_ik.data(), rehy_ik.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx_.stream));
    const size_t old_len = static_cast<size_t>(lk.comp_len_seen);
    if (lk.comp_rope_pos.size() < old_len) lk.comp_rope_pos.resize(old_len, 0);
    if (lk.comp_group_tokens.size() < old_len) lk.comp_group_tokens.resize(old_len, 0);
    if (lk.comp_is_rehydrated.size() < old_len) lk.comp_is_rehydrated.resize(old_len, 0U);
    lk.comp_len_seen += added_groups;
    lk.comp_rehydrated_groups += added_groups;
    lk.comp_rope_pos.insert(lk.comp_rope_pos.end(), rehy_rpos.begin(), rehy_rpos.end());
    lk.comp_group_tokens.resize(static_cast<size_t>(lk.comp_len_seen), 0);
    lk.comp_is_rehydrated.resize(static_cast<size_t>(lk.comp_len_seen), 1U);
    thermal_pages_rehydrated_ += static_cast<uint64_t>(pages_ok);
    active_comp_slots_peak_ = std::max<uint64_t>(active_comp_slots_peak_, static_cast<uint64_t>(lk.comp_len_seen));
  }
}

bool DeepSeekGpuBackend::run_chunk_forward(
    DeepSeekGpuSession& sess,
    std::span<const std::int32_t> chunk_tokens,
    std::span<const std::uint8_t> chunk_mask,
    int start_pos,
    bool compute_last_logits_only,
    std::span<const int> local_capture_indices,
    const std::function<void(int, std::span<const float>)>& on_local_logits,
    bool allow_thermal_rehydrate) {
  ensure_rope_table_len(start_pos + static_cast<int>(chunk_tokens.size()));
  const int seq_len = static_cast<int>(chunk_tokens.size());
  if (seq_len <= 0) return true;

  const auto& cfg = pack_.config;
  const int L = cfg.num_hidden_layers;
  const int dim = cfg.hidden_size;
  const int hc = cfg.hc_mult;
  const int hc_dim = hc * dim;
  const int mix_hc = (2 + hc) * hc;
  const int nh = cfg.num_attention_heads;
  const int hd = cfg.head_dim;
  const int ql = cfg.q_lora_rank;
  const int og = cfg.o_groups;
  const int ol = cfg.o_lora_rank;
  const int group_in = (nh * hd) / og;
  const int win = cfg.sliding_window;
  const int rope_dim = cfg.qk_rope_head_dim;
  const int inter_dim = cfg.moe_intermediate_size;
  const int n_exp = cfg.n_routed_experts;
  const int topk = cfg.num_experts_per_tok;

  // 1. Update rolling Engram session hashes for this chunk.
  std::vector<int64_t> chunk_hashes;
  std::string err;
  if (!sess.engram_.step(chunk_tokens.data(),
                          chunk_mask.empty() ? nullptr : chunk_mask.data(),
                          chunk_tokens.size(), &chunk_hashes, &err)) {
    throw std::runtime_error("EngramHashSession::step failed: " + err);
  }
  sess.committed_tokens_.insert(sess.committed_tokens_.end(), chunk_tokens.begin(), chunk_tokens.end());
  if (chunk_mask.empty()) {
    sess.committed_token_mask_.insert(sess.committed_token_mask_.end(), chunk_tokens.size(), 1U);
  } else {
    sess.committed_token_mask_.insert(sess.committed_token_mask_.end(), chunk_mask.begin(), chunk_mask.end());
  }

  // Gather decoded F32 Engram rows (PLOVL01 overlay -> 4-way host LRU -> NVMe mmap + posix_fadvise prefetch).
  const int eg_cols = sess.engram_.cols_per_layer();
  const int n_eg_slots = sess.engram_.num_layers();
  std::vector<std::vector<float>> slot_eg_f32(static_cast<size_t>(n_eg_slots));
  for (int s = 0; s < n_eg_slots; ++s) {
    std::vector<int64_t> slot_ids(static_cast<size_t>(seq_len) * eg_cols, -1LL);
    for (int t = 0; t < seq_len; ++t) {
      const uint8_t m = chunk_mask.empty() ? 1U : chunk_mask[static_cast<size_t>(t)];
      if (m == 0U) continue;
      for (int c = 0; c < eg_cols; ++c) {
        slot_ids[static_cast<size_t>(t) * eg_cols + c] =
            chunk_hashes[(static_cast<size_t>(t) * n_eg_slots + s) * eg_cols + c];
      }
    }
    uint64_t maj_d = 0, min_d = 0;
    if (!host_store_.gather_engram_rows_f32(s, slot_ids, &slot_eg_f32[s], &maj_d, &min_d, &err,
                                            bypass_ple_overlay_)) {
      throw std::runtime_error("gather_engram_rows_f32 failed: " + err);
    }
    telemetry_.engram_page_faults += maj_d;
  }
  // Engram mmap RSS (/proc/self/smaps) is sampled at request and telemetry() boundaries
  // rather than per decode token to avoid O(resident pages) kernel page-table walks in decode.

  // 2. Embed tokens & initialize [seq_len, hc, dim] stream + [1,0,0,0] pre_mix.
  CUDA_CHECK(cudaMemcpyAsync(ws_.token_ids_dev.p, chunk_tokens.data(),
                             static_cast<size_t>(seq_len) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, ctx_.stream));
  CUDA_CHECK(launch_dequant_ggml_rows_f32(
      tok_emb_type_, d_token_embd_.p, tok_emb_row_bytes_,
      static_cast<const int32_t*>(ws_.token_ids_dev.p), nullptr, 1, seq_len, dim,
      static_cast<float*>(ws_.tok_emb_f32.p), ctx_.stream));
  CUDA_CHECK(launch_repeat_tokens_to_hc_f32(
      static_cast<const float*>(ws_.tok_emb_f32.p), seq_len, hc, dim,
      static_cast<float*>(ws_.h_stream.p), ctx_.stream));
  CUDA_CHECK(launch_init_pre_mix_f32(
      seq_len, hc, static_cast<float*>(ws_.pre_mix.p), ctx_.stream));

  if (!chunk_mask.empty()) {
    CUDA_CHECK(cudaMemcpyAsync(ws_.eg_mask.p, chunk_mask.data(), seq_len, cudaMemcpyHostToDevice, ctx_.stream));
  } else {
    CUDA_CHECK(cudaMemsetAsync(ws_.eg_mask.p, 1, seq_len, ctx_.stream));
  }

  const float* shared_compress_kv = nullptr;
  const float* shared_index_k = nullptr;
  const uint8_t* shared_cand_mask = nullptr;
  int shared_cand_width = 0;
  int shared_topk_width = 0;
  int shared_comp_len = 0;
  int shared_evicted_groups = 0;
  int shared_rehydrated_groups = 0;

  for (int li = 0; li < L; ++li) {
    const auto& dl = d_layers_[static_cast<size_t>(li)];
    auto& lk = sess.layer_kv_[static_cast<size_t>(li)];
    const int ratio = (static_cast<size_t>(li) < cfg.compress_ratios.size()) ? cfg.compress_ratios[li] : 0;
    const bool is_kv_src = lk.is_kv_source;
    const bool is_idx_src = cfg.is_index_source_layer(li);
    const bool is_cand_src = (li == cfg.candidate_source_layer_id);
    const bool use_cmp_rope = (ratio > 0);
    const float* d_cos = use_cmp_rope ? static_cast<const float*>(d_cos_cmp_.p)
                                      : static_cast<const float*>(d_cos_swa_.p);
    const float* d_sin = use_cmp_rope ? static_cast<const float*>(d_sin_cmp_.p)
                                      : static_cast<const float*>(d_sin_swa_.p);

    // Optional Engram gate on layers {1, 14}.
    const int32_t eg_slot = cfg.engram_slot_index(li);
    if (eg_slot >= 0) {
      const size_t s_idx = static_cast<size_t>(eg_slot);
      if (!slot_eg_f32[s_idx].empty()) {
        CUDA_CHECK(cudaMemcpyAsync(ws_.eg_emb.p, slot_eg_f32[s_idx].data(),
                                   slot_eg_f32[s_idx].size() * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx_.stream));
      }
      CUDA_CHECK(dispatch_linear_f32(
          dl.engram_wkv_type, dl.engram_wkv.p,
          static_cast<const float*>(ws_.eg_emb.p), seq_len, (hc + 1) * dim,
          eg_cols * cfg.engram_head_dim,
          static_cast<float*>(ws_.eg_kv_all.p)));
      CUDA_CHECK(launch_split_engram_kv_f32(
          static_cast<const float*>(ws_.eg_kv_all.p), seq_len, hc, dim,
          static_cast<float*>(ws_.eg_k.p), static_cast<float*>(ws_.eg_v.p), ctx_.stream));
      CUDA_CHECK(launch_engram_gate_f32(
          static_cast<const float*>(ws_.h_stream.p),
          static_cast<const float*>(ws_.eg_k.p),
          static_cast<const float*>(ws_.eg_v.p),
          static_cast<const float*>(dl.engram_weight_qk.p),
          static_cast<const uint8_t*>(ws_.eg_mask.p),
          seq_len, hc, dim, cfg.rms_norm_eps, 1e-6f,
          static_cast<float*>(ws_.h_next.p), nullptr, ctx_.stream));
      CUDA_CHECK(cudaMemcpyAsync(ws_.h_stream.p, ws_.h_next.p,
                                 static_cast<size_t>(seq_len) * hc_dim * sizeof(float),
                                 cudaMemcpyDeviceToDevice, ctx_.stream));
    }

    // Attention HC + pre + norm.
    CUDA_CHECK(cudaMemcpyAsync(ws_.res.p, ws_.h_stream.p,
                               static_cast<size_t>(seq_len) * hc_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx_.stream));
    CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.h_stream.p), nullptr,
                                  seq_len, hc_dim, cfg.rms_norm_eps,
                                  static_cast<float*>(ws_.norm_hc.p), ctx_.stream));
    CUDA_CHECK(dispatch_linear_f32(dl.hc_attn_fn_type, dl.hc_attn_fn.p,
                                   static_cast<const float*>(ws_.norm_hc.p), seq_len, mix_hc, hc_dim,
                                   static_cast<float*>(ws_.mixes.p)));
    CUDA_CHECK(launch_hc_split_sinkhorn_f32(
        static_cast<const float*>(ws_.mixes.p),
        static_cast<const float*>(dl.hc_attn_scale.p),
        static_cast<const float*>(dl.hc_attn_base.p),
        seq_len, hc, cfg.hc_sinkhorn_iters, cfg.hc_eps,
        static_cast<float*>(ws_.attn_pre.p),
        static_cast<float*>(ws_.attn_post.p),
        static_cast<float*>(ws_.attn_comb.p), ctx_.stream));
    CUDA_CHECK(launch_hc_pre_f32(
        static_cast<const float*>(ws_.h_stream.p), static_cast<const float*>(ws_.pre_mix.p),
        seq_len, hc, dim, static_cast<float*>(ws_.x_sub.p), ctx_.stream));
    CUDA_CHECK(launch_rmsnorm_f32(
        static_cast<const float*>(ws_.x_sub.p), static_cast<const float*>(dl.attn_norm.p),
        seq_len, dim, cfg.rms_norm_eps, static_cast<float*>(ws_.x_norm.p), ctx_.stream));

    // Q & Window KV + RoPE.
    CUDA_CHECK(dispatch_linear_f32(dl.q_a_type, dl.attn_q_a.p,
                                   static_cast<const float*>(ws_.x_norm.p), seq_len, ql, dim,
                                   static_cast<float*>(ws_.qr_raw.p)));
    CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.qr_raw.p),
                                  static_cast<const float*>(dl.attn_q_a_norm.p),
                                  seq_len, ql, cfg.rms_norm_eps,
                                  static_cast<float*>(ws_.qr.p), ctx_.stream));
    CUDA_CHECK(dispatch_linear_f32(dl.q_b_type, dl.attn_q_b.p,
                                   static_cast<const float*>(ws_.qr.p), seq_len, nh * hd, ql,
                                   static_cast<float*>(ws_.q.p)));
    if (allow_thermal_rehydrate && is_kv_src && lk.thermal_store && lk.thermal_store->page_count() > 0) {
      const int reserve_new = (ratio > 0) ? (((start_pos + seq_len) / ratio) - (start_pos / ratio)) : 0;
      maybe_rehydrate_kv_source_layer(sess, li, static_cast<const float*>(ws_.q.p), seq_len, chunk_tokens, reserve_new);
    }
    CUDA_CHECK(launch_apply_rope_norm_f32(static_cast<float*>(ws_.q.p), d_cos, d_sin,
                                           seq_len, nh, hd, rope_dim, start_pos, 1, false, ctx_.stream));
    CUDA_CHECK(dispatch_linear_f32(dl.kv_type, dl.attn_kv.p,
                                   static_cast<const float*>(ws_.x_norm.p), seq_len, hd, dim,
                                   static_cast<float*>(ws_.wkv_raw.p)));
    CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.wkv_raw.p),
                                  static_cast<const float*>(dl.attn_kv_a_norm.p),
                                  seq_len, hd, cfg.rms_norm_eps,
                                  static_cast<float*>(ws_.wkv.p), ctx_.stream));
    CUDA_CHECK(launch_apply_rope_norm_f32(static_cast<float*>(ws_.wkv.p), d_cos, d_sin,
                                           seq_len, 1, hd, rope_dim, start_pos, 1, false, ctx_.stream));

    // Chronological sliding window assembly + causal indices + cache update.
    const int hist_keep = std::min(lk.win_len_seen, std::max(0, win - 1));
    const int win_view_len = hist_keep + seq_len;
    const int win_width = std::min(win, win_view_len);
    CUDA_CHECK(launch_assemble_window_kv_f32(
        static_cast<const float*>(lk.window_kv_cache.p), lk.win_len_seen,
        static_cast<const float*>(ws_.wkv.p), seq_len, win, hd, win_width,
        static_cast<float*>(ws_.win_seq.p), static_cast<int32_t*>(ws_.win_idxs.p), ctx_.stream));
    CUDA_CHECK(launch_update_window_kv_cache_f32(
        static_cast<const float*>(ws_.win_seq.p), hist_keep, seq_len, win, hd,
        static_cast<float*>(lk.window_kv_cache.p), ctx_.stream));
    lk.win_len_seen = std::min(win, start_pos + seq_len);

    // Optional Compressor + Lightning Indexer + Candidate mask propagation.
    const float* d_kv_ptr = static_cast<const float*>(ws_.win_seq.p);
    const int32_t* d_idx_ptr = static_cast<const int32_t*>(ws_.win_idxs.p);
    int kv_total_len = win_view_len;
    int topk_total_w = win_width;

    if (ratio > 0) {
      const int end_pos = start_pos + seq_len;
      const int logical_write_off = start_pos / ratio;
      const int rope_pos0 = logical_write_off * ratio;
      int new_groups = 0;

      if (is_kv_src) {
        CUDA_CHECK(dispatch_linear_f32(dl.comp_kv_type, dl.attn_compressor_kv.p,
                                       static_cast<const float*>(ws_.x_norm.p), seq_len, hd, dim,
                                       static_cast<float*>(ws_.ckv.p)));
        if (ratio > 1) {
          CUDA_CHECK(dispatch_linear_f32(dl.comp_gate_type, dl.attn_compressor_gate.p,
                                         static_cast<const float*>(ws_.x_norm.p), seq_len, hd, dim,
                                         static_cast<float*>(ws_.cgate.p)));
        }
        CUDA_CHECK(launch_csa_compress_pool_f32(
            static_cast<const float*>(ws_.ckv.p),
            static_cast<const float*>(ws_.cgate.p),
            static_cast<const float*>(dl.attn_compressor_norm.p),
            seq_len, hd, ratio, start_pos, cfg.rms_norm_eps,
            static_cast<float*>(lk.comp_partial_kv.p),
            static_cast<float*>(lk.comp_partial_score.p),
            static_cast<float*>(ws_.latent.p), &new_groups, ctx_.stream));
        if (new_groups > 0) {
          if (gpu_cfg_.thermal.enabled && lk.comp_len_seen + new_groups > lk.max_comp) {
            maybe_compact_kv_source_layer(sess, li, new_groups);
          }
          const int phys_write_off = (lk.comp_evicted_groups == 0 && lk.comp_rehydrated_groups == 0)
                                         ? logical_write_off
                                         : lk.comp_len_seen;
          if (phys_write_off + new_groups > lk.max_comp) {
            throw std::runtime_error("DeepSeekGpuBackend: compressed KV cache exceeded max_comp (" +
                                     std::to_string(lk.max_comp) + ") at layer " + std::to_string(li));
          }
          float* d_ik_dst = static_cast<float*>(lk.indexer_k_cache.p) +
                            static_cast<size_t>(phys_write_off) * cfg.index_head_dim;
          CUDA_CHECK(dispatch_linear_f32(dl.idx_k_type, dl.indexer_attn_k.p,
                                         static_cast<const float*>(ws_.latent.p),
                                         new_groups, cfg.index_head_dim, hd,
                                         static_cast<float*>(ws_.idx_k_raw.p)));
          CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.idx_k_raw.p),
                                        static_cast<const float*>(dl.indexer_k_norm.p),
                                        new_groups, cfg.index_head_dim, cfg.rms_norm_eps,
                                        d_ik_dst, ctx_.stream));
          CUDA_CHECK(launch_apply_rope_norm_f32(d_ik_dst, d_cos, d_sin,
                                                 new_groups, 1, cfg.index_head_dim, rope_dim,
                                                 rope_pos0, ratio, false, ctx_.stream));

          float* d_ckv_dst = static_cast<float*>(lk.compress_kv_cache.p) +
                             static_cast<size_t>(phys_write_off) * hd;
          CUDA_CHECK(cudaMemcpyAsync(d_ckv_dst, ws_.latent.p,
                                     static_cast<size_t>(new_groups) * hd * sizeof(float),
                                     cudaMemcpyDeviceToDevice, ctx_.stream));
          CUDA_CHECK(launch_apply_rope_norm_f32(d_ckv_dst, d_cos, d_sin,
                                                 new_groups, 1, hd, rope_dim,
                                                 rope_pos0, ratio, false, ctx_.stream));
          const int new_len = std::max(lk.comp_len_seen, phys_write_off + new_groups);
          if (gpu_cfg_.thermal.enabled) {
            if (static_cast<size_t>(new_len) > lk.comp_rope_pos.size()) {
              lk.comp_rope_pos.resize(static_cast<size_t>(new_len), 0);
              lk.comp_group_tokens.resize(static_cast<size_t>(new_len), 0);
              lk.comp_is_rehydrated.resize(static_cast<size_t>(new_len), 0U);
            }
            for (int g = 0; g < new_groups; ++g) {
              const size_t sidx = static_cast<size_t>(phys_write_off + g);
              lk.comp_rope_pos[sidx] = rope_pos0 + g * ratio;
              const int tok_rel = std::min(seq_len - 1, std::max(0, (rope_pos0 + g * ratio) - start_pos));
              lk.comp_group_tokens[sidx] = chunk_tokens[static_cast<size_t>(tok_rel)];
              lk.comp_is_rehydrated[sidx] = 0U;
            }
          }
          lk.comp_len_seen = new_len;
          active_comp_slots_peak_ = std::max<uint64_t>(active_comp_slots_peak_, static_cast<uint64_t>(lk.comp_len_seen));
        }
        shared_compress_kv = static_cast<const float*>(lk.compress_kv_cache.p);
        shared_index_k = static_cast<const float*>(lk.indexer_k_cache.p);
        shared_comp_len = lk.comp_len_seen;
        shared_evicted_groups = lk.comp_evicted_groups;
        shared_rehydrated_groups = lk.comp_rehydrated_groups;
        shared_topk_width = 0;
      }

      const int compress_len = (shared_compress_kv != nullptr) ? shared_comp_len : (end_pos / ratio);
      const int eff_start_pos =
          std::max(0, start_pos + (shared_rehydrated_groups - shared_evicted_groups) * ratio);

      if (compress_len > 0 && is_idx_src && shared_index_k != nullptr) {
        CUDA_CHECK(dispatch_linear_f32(dl.idx_qb_type, dl.indexer_attn_q_b.p,
                                       static_cast<const float*>(ws_.qr.p),
                                       seq_len, cfg.index_n_heads * cfg.index_head_dim, ql,
                                       static_cast<float*>(ws_.idx_q.p)));
        CUDA_CHECK(launch_apply_rope_norm_f32(static_cast<float*>(ws_.idx_q.p), d_cos, d_sin,
                                               seq_len, cfg.index_n_heads, cfg.index_head_dim, rope_dim,
                                               start_pos, 1, false, ctx_.stream));
        CUDA_CHECK(dispatch_linear_f32(dl.idx_proj_type, dl.indexer_proj.p,
                                       static_cast<const float*>(ws_.x_norm.p),
                                       seq_len, cfg.index_n_heads, dim,
                                       static_cast<float*>(ws_.idx_pw.p)));

        uint8_t* out_cmask = (is_cand_src && cfg.candidate_topk_blocks > 0 && cfg.candidate_block_size > 0)
                                 ? static_cast<uint8_t*>(ws_.cand_mask.p)
                                 : nullptr;
        const bool uses_cand = (0 <= cfg.candidate_source_layer_id && cfg.candidate_source_layer_id < li);
        const uint8_t* in_cmask = (uses_cand && shared_cand_mask != nullptr && shared_cand_width == compress_len)
                                      ? shared_cand_mask
                                      : nullptr;
        if (in_cmask != nullptr) {
          telemetry_.csa_candidates_used = true;
          const uint64_t kept_cap =
              static_cast<uint64_t>(cfg.candidate_topk_blocks) * static_cast<uint64_t>(cfg.candidate_block_size);
          csa_kept_tokens_sum_ += std::min<uint64_t>(static_cast<uint64_t>(compress_len), kept_cap);
          ++csa_kept_tokens_samples_;
          telemetry_.csa_candidates_avg_kept_tokens = csa_kept_tokens_sum_ / csa_kept_tokens_samples_;
          telemetry_.csa_candidates_max_context =
              std::max<uint64_t>(telemetry_.csa_candidates_max_context, static_cast<uint64_t>(end_pos));
        }
        CUDA_CHECK(launch_lightning_indexer_step_ws_f32(
            static_cast<const float*>(ws_.idx_q.p), shared_index_k,
            static_cast<const float*>(ws_.idx_pw.p), in_cmask,
            seq_len, compress_len, cfg.index_n_heads, cfg.index_head_dim,
            eff_start_pos, ratio, cfg.index_topk, win_view_len,
            static_cast<float*>(ws_.scores_ws.p), static_cast<float*>(ws_.bmax_ws.p),
            cfg.candidate_topk_blocks, cfg.candidate_block_size, out_cmask,
            static_cast<int32_t*>(ws_.topk_idxs.p), &shared_topk_width, ctx_.stream));
        last_indexer_comp_vis_ = static_cast<uint64_t>((eff_start_pos + seq_len) / ratio);
        last_indexer_comp_len_ = static_cast<uint64_t>(compress_len);
        if (out_cmask != nullptr) {
          shared_cand_mask = out_cmask;
          shared_cand_width = compress_len;
        }
      }

      if (compress_len > 0 && shared_compress_kv != nullptr) {
        kv_total_len = win_view_len + compress_len;
        topk_total_w = win_width + shared_topk_width;
        CUDA_CHECK(cudaMemcpyAsync(ws_.combined_kv.p, ws_.win_seq.p,
                                   static_cast<size_t>(win_view_len) * hd * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx_.stream));
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<float*>(ws_.combined_kv.p) + static_cast<size_t>(win_view_len) * hd,
            shared_compress_kv,
            static_cast<size_t>(compress_len) * hd * sizeof(float),
            cudaMemcpyDeviceToDevice, ctx_.stream));
        CUDA_CHECK(launch_concat_idx_rows_i32(
            static_cast<const int32_t*>(ws_.win_idxs.p), win_width,
            static_cast<const int32_t*>(ws_.topk_idxs.p), shared_topk_width,
            seq_len, static_cast<int32_t*>(ws_.combined_idxs.p), ctx_.stream));
        d_kv_ptr = static_cast<const float*>(ws_.combined_kv.p);
        d_idx_ptr = static_cast<const int32_t*>(ws_.combined_idxs.p);
      }
    }

    CUDA_CHECK(launch_sparse_attn_with_sink_f32(
        static_cast<const float*>(ws_.q.p), d_kv_ptr,
        static_cast<const float*>(dl.attn_sinks.p), d_idx_ptr,
        seq_len, nh, hd, kv_total_len, topk_total_w,
        1.0f / std::sqrt(static_cast<float>(hd)),
        static_cast<float*>(ws_.attn_o.p), ctx_.stream));
    CUDA_CHECK(launch_apply_rope_norm_f32(
        static_cast<float*>(ws_.attn_o.p), d_cos, d_sin,
        seq_len, nh, hd, rope_dim, start_pos, 1, true, ctx_.stream));
    CUDA_CHECK(dispatch_grouped_wo_a_f32(
        dl.wo_a_type, dl.attn_output_a.p, static_cast<const float*>(ws_.attn_o.p),
        seq_len, og, ol, group_in, static_cast<float*>(ws_.wo_a.p)));
    CUDA_CHECK(dispatch_linear_f32(
        dl.wo_b_type, dl.attn_output_b.p, static_cast<const float*>(ws_.wo_a.p),
        seq_len, dim, og * ol, static_cast<float*>(ws_.attn_proj.p)));
    CUDA_CHECK(launch_hc_post_f32(
        static_cast<const float*>(ws_.attn_proj.p), static_cast<const float*>(ws_.res.p),
        static_cast<const float*>(ws_.attn_post.p), static_cast<const float*>(ws_.attn_comb.p),
        seq_len, hc, dim, static_cast<float*>(ws_.h_stream.p), ctx_.stream));

    // FFN HC + pre + ffn_norm.
    CUDA_CHECK(cudaMemcpyAsync(ws_.res.p, ws_.h_stream.p,
                               static_cast<size_t>(seq_len) * hc_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx_.stream));
    CUDA_CHECK(launch_rmsnorm_f32(
        static_cast<const float*>(ws_.h_stream.p), nullptr, seq_len, hc_dim, cfg.rms_norm_eps,
        static_cast<float*>(ws_.norm_hc.p), ctx_.stream));
    CUDA_CHECK(dispatch_linear_f32(
        dl.hc_ffn_fn_type, dl.hc_ffn_fn.p, static_cast<const float*>(ws_.norm_hc.p),
        seq_len, mix_hc, hc_dim, static_cast<float*>(ws_.mixes.p)));
    CUDA_CHECK(launch_hc_split_sinkhorn_f32(
        static_cast<const float*>(ws_.mixes.p),
        static_cast<const float*>(dl.hc_ffn_scale.p),
        static_cast<const float*>(dl.hc_ffn_base.p),
        seq_len, hc, cfg.hc_sinkhorn_iters, cfg.hc_eps,
        static_cast<float*>(ws_.ffn_pre.p),
        static_cast<float*>(ws_.ffn_post.p),
        static_cast<float*>(ws_.ffn_comb.p), ctx_.stream));
    CUDA_CHECK(launch_hc_pre_f32(
        static_cast<const float*>(ws_.h_stream.p), static_cast<const float*>(ws_.attn_pre.p),
        seq_len, hc, dim, static_cast<float*>(ws_.x_sub.p), ctx_.stream));
    CUDA_CHECK(launch_rmsnorm_f32(
        static_cast<const float*>(ws_.x_sub.p), static_cast<const float*>(dl.ffn_norm.p),
        seq_len, dim, cfg.rms_norm_eps, static_cast<float*>(ws_.x_norm.p), ctx_.stream));

    // Router + Shared Expert.
    CUDA_CHECK(dispatch_linear_f32(
        dl.gate_inp_type, dl.ffn_gate_inp.p, static_cast<const float*>(ws_.x_norm.p),
        seq_len, n_exp, dim, static_cast<float*>(ws_.gate_logits.p)));
    CUDA_CHECK(launch_moe_route_sqrtsoftplus_f32(
        static_cast<const float*>(ws_.gate_logits.p),
        static_cast<const float*>(dl.ffn_exp_probs_b.p),
        seq_len, n_exp, topk, cfg.norm_topk_prob, cfg.routed_scaling_factor,
        static_cast<int32_t*>(ws_.tok_exps.p), static_cast<float*>(ws_.tok_w.p), ctx_.stream));

    std::vector<int32_t> h_exps(static_cast<size_t>(seq_len) * topk);
    std::vector<float> h_ws(static_cast<size_t>(seq_len) * topk);
    CUDA_CHECK(cudaMemcpyAsync(h_exps.data(), ws_.tok_exps.p, h_exps.size() * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, ctx_.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_ws.data(), ws_.tok_w.p, h_ws.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, ctx_.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));

    const auto& lay = host_store_.plan().layer_experts[static_cast<size_t>(li)];
    if (seq_len == 1) {
      std::vector<std::pair<int32_t, float>> sorted_exps(static_cast<size_t>(topk));
      for (int k_i = 0; k_i < topk; ++k_i) {
        sorted_exps[static_cast<size_t>(k_i)] = {h_exps[static_cast<size_t>(k_i)],
                                                 h_ws[static_cast<size_t>(k_i)]};
      }
      std::sort(sorted_exps.begin(), sorted_exps.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });

      std::vector<const uint8_t*> exp_ptrs(static_cast<size_t>(topk), nullptr);
      std::vector<uint8_t> exp_missed(static_cast<size_t>(topk), 0U);
      if (lay.placed_in_vram_static) {
        const auto* d_static_base =
            static_cast<const uint8_t*>(d_static_routed_.p) + lay.vram_static_base_offset;
        for (int k_i = 0; k_i < topk; ++k_i) {
          const int32_t eid = sorted_exps[static_cast<size_t>(k_i)].first;
          exp_ptrs[static_cast<size_t>(k_i)] = d_static_base + static_cast<uint64_t>(eid) * lay.slot_bytes;
          ++telemetry_.lru_hits;
        }
      } else {
        const uint64_t step_pin = ++pin_gen_;
        bool recorded_compute_wait = false;
        for (int k_i = 0; k_i < topk; ++k_i) {
          const int32_t eid = sorted_exps[static_cast<size_t>(k_i)].first;
          const size_t fidx = static_cast<size_t>(li) * static_cast<size_t>(lay.n_experts) +
                              static_cast<size_t>(eid);
          const bool prio = (++expert_hit_freq_[fidx] >= 2U);
          const auto acq = lru_slab_.acquire(expert_lru_key(li, eid), step_pin, prio);
          exp_ptrs[static_cast<size_t>(k_i)] = acq.vram_ptr;
          if (acq.hit) {
            ++telemetry_.lru_hits;
          } else {
            ++telemetry_.lru_misses;
            if (acq.evicted) ++telemetry_.lru_evictions;
            exp_missed[static_cast<size_t>(k_i)] = 1U;
            if (!recorded_compute_wait) {
              CUDA_CHECK(cudaEventRecord(compute_done_ev_, ctx_.stream));
              CUDA_CHECK(cudaStreamWaitEvent(dma_.stream(), compute_done_ev_, 0));
              recorded_compute_wait = true;
            }
            enqueue_expert_dma(
                li, eid, acq.vram_ptr,
                dma_ready_ev_[static_cast<size_t>(k_i) % dma_ready_ev_.size()]);
          }
        }
      }

      // Compute shared expert + row/weight H2D on ctx_.stream while dma_.stream() streams routed misses.
      auto* h_rows = static_cast<int32_t*>(h_exp_tok_rows_.data());
      auto* h_weights = static_cast<float*>(h_exp_weights_.data());
      h_rows[0] = 0;
      for (int k_i = 0; k_i < topk; ++k_i) {
        h_weights[k_i] = sorted_exps[static_cast<size_t>(k_i)].second;
      }
      CUDA_CHECK(cudaMemcpyAsync(ws_.exp_tok_rows.p, h_rows, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, ctx_.stream));
      CUDA_CHECK(cudaMemcpyAsync(ws_.exp_weights.p, h_weights,
                                 static_cast<size_t>(topk) * sizeof(float),
                                 cudaMemcpyHostToDevice, ctx_.stream));
      CUDA_CHECK(dispatch_linear_f32(
          dl.sh_g_type, dl.ffn_gate_shexp.p, static_cast<const float*>(ws_.x_norm.p),
          seq_len, inter_dim, dim, static_cast<float*>(ws_.sh_g.p)));
      CUDA_CHECK(dispatch_linear_f32(
          dl.sh_u_type, dl.ffn_up_shexp.p, static_cast<const float*>(ws_.x_norm.p),
          seq_len, inter_dim, dim, static_cast<float*>(ws_.sh_u.p)));
      CUDA_CHECK(launch_clamp_swiglu_f32(
          static_cast<const float*>(ws_.sh_g.p), static_cast<const float*>(ws_.sh_u.p),
          seq_len * inter_dim, cfg.swiglu_limit, static_cast<float*>(ws_.sh_h.p), ctx_.stream));
      CUDA_CHECK(dispatch_linear_f32(
          dl.sh_d_type, dl.ffn_down_shexp.p, static_cast<const float*>(ws_.sh_h.p),
          seq_len, dim, inter_dim, static_cast<float*>(ws_.moe_out.p)));

      for (int k_i = 0; k_i < topk; ++k_i) {
        if (exp_missed[static_cast<size_t>(k_i)] != 0U) {
          CUDA_CHECK(cudaStreamWaitEvent(
              ctx_.stream, dma_ready_ev_[static_cast<size_t>(k_i) % dma_ready_ev_.size()], 0));
        }
        const uint8_t* exp_ptr = exp_ptrs[static_cast<size_t>(k_i)];
        CUDA_CHECK(launch_ggml_linear_f32(
            lay.gate_type, exp_ptr + lay.gate_off, static_cast<const float*>(ws_.x_norm.p),
            1, inter_dim, dim, static_cast<float*>(ws_.exp_g.p), ctx_.stream));
        CUDA_CHECK(launch_ggml_linear_f32(
            lay.up_type, exp_ptr + lay.up_off, static_cast<const float*>(ws_.x_norm.p),
            1, inter_dim, dim, static_cast<float*>(ws_.exp_u.p), ctx_.stream));
        CUDA_CHECK(launch_clamp_swiglu_f32(
            static_cast<const float*>(ws_.exp_g.p), static_cast<const float*>(ws_.exp_u.p),
            inter_dim, cfg.swiglu_limit, static_cast<float*>(ws_.exp_h.p), ctx_.stream));
        CUDA_CHECK(launch_ggml_linear_f32(
            lay.down_type, exp_ptr + lay.down_off, static_cast<const float*>(ws_.exp_h.p),
            1, dim, inter_dim, static_cast<float*>(ws_.exp_d.p), ctx_.stream));
        CUDA_CHECK(launch_scatter_weighted_add_f32(
            static_cast<const float*>(ws_.exp_d.p),
            static_cast<const int32_t*>(ws_.exp_tok_rows.p),
            static_cast<const float*>(ws_.exp_weights.p) + k_i,
            1, dim, static_cast<float*>(ws_.moe_out.p), ctx_.stream));
      }
    } else {
      CUDA_CHECK(dispatch_linear_f32(
          dl.sh_g_type, dl.ffn_gate_shexp.p, static_cast<const float*>(ws_.x_norm.p),
          seq_len, inter_dim, dim, static_cast<float*>(ws_.sh_g.p)));
      CUDA_CHECK(dispatch_linear_f32(
          dl.sh_u_type, dl.ffn_up_shexp.p, static_cast<const float*>(ws_.x_norm.p),
          seq_len, inter_dim, dim, static_cast<float*>(ws_.sh_u.p)));
      CUDA_CHECK(launch_clamp_swiglu_f32(
          static_cast<const float*>(ws_.sh_g.p), static_cast<const float*>(ws_.sh_u.p),
          seq_len * inter_dim, cfg.swiglu_limit, static_cast<float*>(ws_.sh_h.p), ctx_.stream));
      CUDA_CHECK(dispatch_linear_f32(
          dl.sh_d_type, dl.ffn_down_shexp.p, static_cast<const float*>(ws_.sh_h.p),
          seq_len, dim, inter_dim, static_cast<float*>(ws_.moe_out.p)));

      std::unordered_map<int32_t, std::vector<std::pair<int32_t, float>>> grouped;
      std::vector<int32_t> order;
      for (int t = 0; t < seq_len; ++t) {
        for (int k_i = 0; k_i < topk; ++k_i) {
          const int32_t eid = h_exps[static_cast<size_t>(t) * topk + k_i];
          const float ew = h_ws[static_cast<size_t>(t) * topk + k_i];
          auto it = grouped.find(eid);
          if (it == grouped.end()) {
            order.push_back(eid);
            grouped.emplace(eid, std::vector<std::pair<int32_t, float>>{{t, ew}});
          } else {
            it->second.emplace_back(t, ew);
          }
        }
      }
      std::sort(order.begin(), order.end());

      auto* h_rows = static_cast<int32_t*>(h_exp_tok_rows_.data());
      auto* h_weights = static_cast<float*>(h_exp_weights_.data());
      std::vector<int> exp_off(order.size(), 0);
      std::vector<int> exp_cnt(order.size(), 0);
      int total_assignments = 0;
      for (size_t idx = 0; idx < order.size(); ++idx) {
        const auto& batch = grouped[order[idx]];
        exp_off[idx] = total_assignments;
        exp_cnt[idx] = static_cast<int>(batch.size());
        for (const auto& [tok_r, ew] : batch) {
          h_rows[total_assignments] = tok_r;
          h_weights[total_assignments] = ew;
          ++total_assignments;
        }
      }
      if (total_assignments > 0) {
        CUDA_CHECK(cudaMemcpyAsync(ws_.exp_tok_rows.p, h_rows,
                                   static_cast<size_t>(total_assignments) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx_.stream));
        CUDA_CHECK(cudaMemcpyAsync(ws_.exp_weights.p, h_weights,
                                   static_cast<size_t>(total_assignments) * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx_.stream));
      }

      if (lay.placed_in_vram_static) {
        const auto* d_static_base =
            static_cast<const uint8_t*>(d_static_routed_.p) + lay.vram_static_base_offset;
        for (size_t idx = 0; idx < order.size(); ++idx) {
          const uint8_t* exp_ptr =
              d_static_base + static_cast<uint64_t>(order[idx]) * lay.slot_bytes;
          ++telemetry_.lru_hits;
          const int m_e = exp_cnt[idx];
          const int32_t* d_rows_e = static_cast<const int32_t*>(ws_.exp_tok_rows.p) + exp_off[idx];
          const float* d_w_e = static_cast<const float*>(ws_.exp_weights.p) + exp_off[idx];
          CUDA_CHECK(launch_gather_rows_f32(
              static_cast<const float*>(ws_.x_norm.p), d_rows_e, m_e, dim,
              static_cast<float*>(ws_.exp_in.p), ctx_.stream));
          if (gpu_cfg_.enable_tc_gemm && tc_gemm_.initialized() && m_e >= 2) {
            CUDA_CHECK(tc_gemm_.launch_grouped_moe_expert_f32(
                lay.gate_type, exp_ptr + lay.gate_off, lay.up_type, exp_ptr + lay.up_off,
                lay.down_type, exp_ptr + lay.down_off, static_cast<const float*>(ws_.exp_in.p),
                m_e, dim, inter_dim, cfg.swiglu_limit,
                static_cast<float*>(ws_.exp_g.p), static_cast<float*>(ws_.exp_u.p),
                static_cast<float*>(ws_.exp_h.p), static_cast<float*>(ws_.exp_d.p), ctx_.stream));
          } else {
            CUDA_CHECK(launch_ggml_linear_f32(
                lay.gate_type, exp_ptr + lay.gate_off, static_cast<const float*>(ws_.exp_in.p),
                m_e, inter_dim, dim, static_cast<float*>(ws_.exp_g.p), ctx_.stream));
            CUDA_CHECK(launch_ggml_linear_f32(
                lay.up_type, exp_ptr + lay.up_off, static_cast<const float*>(ws_.exp_in.p),
                m_e, inter_dim, dim, static_cast<float*>(ws_.exp_u.p), ctx_.stream));
            CUDA_CHECK(launch_clamp_swiglu_f32(
                static_cast<const float*>(ws_.exp_g.p), static_cast<const float*>(ws_.exp_u.p),
                m_e * inter_dim, cfg.swiglu_limit, static_cast<float*>(ws_.exp_h.p), ctx_.stream));
            CUDA_CHECK(launch_ggml_linear_f32(
                lay.down_type, exp_ptr + lay.down_off, static_cast<const float*>(ws_.exp_h.p),
                m_e, dim, inter_dim, static_cast<float*>(ws_.exp_d.p), ctx_.stream));
          }
          CUDA_CHECK(launch_scatter_weighted_add_f32(
              static_cast<const float*>(ws_.exp_d.p), d_rows_e, d_w_e, m_e, dim,
              static_cast<float*>(ws_.moe_out.p), ctx_.stream));
        }
      } else if (!order.empty() && lru_slab_.capacity() >= 2) {
        const size_t ev_mod = dma_ready_ev_.size();
        uint64_t cur_key = expert_lru_key(li, order[0]);
        auto cur_acq = lru_slab_.acquire(cur_key, ++pin_gen_, /*priority=*/false);
        bool cur_missed = false;
        if (cur_acq.hit) {
          ++telemetry_.lru_hits;
        } else {
          ++telemetry_.lru_misses;
          if (cur_acq.evicted) ++telemetry_.lru_evictions;
          cur_missed = true;
          CUDA_CHECK(cudaEventRecord(compute_done_ev_, ctx_.stream));
          CUDA_CHECK(cudaStreamWaitEvent(dma_.stream(), compute_done_ev_, 0));
          enqueue_expert_dma(li, order[0], cur_acq.vram_ptr, dma_ready_ev_[0]);
        }

        for (size_t idx = 0; idx < order.size(); ++idx) {
          uint64_t next_key = 0;
          ingine::VramLruSlab::AcquireResult next_acq{};
          bool next_missed = false;
          if (idx + 1 < order.size()) {
            const uint64_t pair_pin = ++pin_gen_;
            (void)lru_slab_.touch_and_pin(cur_key, pair_pin, /*priority=*/false);
            const int32_t next_eid = order[idx + 1];
            next_key = expert_lru_key(li, next_eid);
            next_acq = lru_slab_.acquire(next_key, pair_pin, /*priority=*/false);
            if (next_acq.hit) {
              ++telemetry_.lru_hits;
            } else {
              ++telemetry_.lru_misses;
              if (next_acq.evicted) ++telemetry_.lru_evictions;
              next_missed = true;
              CUDA_CHECK(cudaEventRecord(compute_done_ev_, ctx_.stream));
              CUDA_CHECK(cudaStreamWaitEvent(dma_.stream(), compute_done_ev_, 0));
              enqueue_expert_dma(li, next_eid, next_acq.vram_ptr,
                                 dma_ready_ev_[(idx + 1) % ev_mod]);
            }
          }

          if (cur_missed) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx_.stream, dma_ready_ev_[idx % ev_mod], 0));
          }
          const uint8_t* exp_ptr = cur_acq.vram_ptr;
          const int m_e = exp_cnt[idx];
          const int32_t* d_rows_e = static_cast<const int32_t*>(ws_.exp_tok_rows.p) + exp_off[idx];
          const float* d_w_e = static_cast<const float*>(ws_.exp_weights.p) + exp_off[idx];
          CUDA_CHECK(launch_gather_rows_f32(
              static_cast<const float*>(ws_.x_norm.p), d_rows_e, m_e, dim,
              static_cast<float*>(ws_.exp_in.p), ctx_.stream));
          if (gpu_cfg_.enable_tc_gemm && tc_gemm_.initialized() && m_e >= 2) {
            CUDA_CHECK(tc_gemm_.launch_grouped_moe_expert_f32(
                lay.gate_type, exp_ptr + lay.gate_off, lay.up_type, exp_ptr + lay.up_off,
                lay.down_type, exp_ptr + lay.down_off, static_cast<const float*>(ws_.exp_in.p),
                m_e, dim, inter_dim, cfg.swiglu_limit,
                static_cast<float*>(ws_.exp_g.p), static_cast<float*>(ws_.exp_u.p),
                static_cast<float*>(ws_.exp_h.p), static_cast<float*>(ws_.exp_d.p), ctx_.stream));
          } else {
            CUDA_CHECK(launch_ggml_linear_f32(
                lay.gate_type, exp_ptr + lay.gate_off, static_cast<const float*>(ws_.exp_in.p),
                m_e, inter_dim, dim, static_cast<float*>(ws_.exp_g.p), ctx_.stream));
            CUDA_CHECK(launch_ggml_linear_f32(
                lay.up_type, exp_ptr + lay.up_off, static_cast<const float*>(ws_.exp_in.p),
                m_e, inter_dim, dim, static_cast<float*>(ws_.exp_u.p), ctx_.stream));
            CUDA_CHECK(launch_clamp_swiglu_f32(
                static_cast<const float*>(ws_.exp_g.p), static_cast<const float*>(ws_.exp_u.p),
                m_e * inter_dim, cfg.swiglu_limit, static_cast<float*>(ws_.exp_h.p), ctx_.stream));
            CUDA_CHECK(launch_ggml_linear_f32(
                lay.down_type, exp_ptr + lay.down_off, static_cast<const float*>(ws_.exp_h.p),
                m_e, dim, inter_dim, static_cast<float*>(ws_.exp_d.p), ctx_.stream));
          }
          CUDA_CHECK(launch_scatter_weighted_add_f32(
              static_cast<const float*>(ws_.exp_d.p), d_rows_e, d_w_e, m_e, dim,
              static_cast<float*>(ws_.moe_out.p), ctx_.stream));

          if (idx + 1 < order.size()) {
            cur_key = next_key;
            cur_acq = next_acq;
            cur_missed = next_missed;
          }
        }
      } else {
        for (size_t idx = 0; idx < order.size(); ++idx) {
          const uint8_t* exp_ptr = acquire_routed_expert_device_ptr(li, order[idx]);
          const int m_e = exp_cnt[idx];
          const int32_t* d_rows_e = static_cast<const int32_t*>(ws_.exp_tok_rows.p) + exp_off[idx];
          const float* d_w_e = static_cast<const float*>(ws_.exp_weights.p) + exp_off[idx];
          CUDA_CHECK(launch_gather_rows_f32(
              static_cast<const float*>(ws_.x_norm.p), d_rows_e, m_e, dim,
              static_cast<float*>(ws_.exp_in.p), ctx_.stream));
          if (gpu_cfg_.enable_tc_gemm && tc_gemm_.initialized() && m_e >= 2) {
            CUDA_CHECK(tc_gemm_.launch_grouped_moe_expert_f32(
                lay.gate_type, exp_ptr + lay.gate_off, lay.up_type, exp_ptr + lay.up_off,
                lay.down_type, exp_ptr + lay.down_off, static_cast<const float*>(ws_.exp_in.p),
                m_e, dim, inter_dim, cfg.swiglu_limit,
                static_cast<float*>(ws_.exp_g.p), static_cast<float*>(ws_.exp_u.p),
                static_cast<float*>(ws_.exp_h.p), static_cast<float*>(ws_.exp_d.p), ctx_.stream));
          } else {
            CUDA_CHECK(launch_ggml_linear_f32(
                lay.gate_type, exp_ptr + lay.gate_off, static_cast<const float*>(ws_.exp_in.p),
                m_e, inter_dim, dim, static_cast<float*>(ws_.exp_g.p), ctx_.stream));
            CUDA_CHECK(launch_ggml_linear_f32(
                lay.up_type, exp_ptr + lay.up_off, static_cast<const float*>(ws_.exp_in.p),
                m_e, inter_dim, dim, static_cast<float*>(ws_.exp_u.p), ctx_.stream));
            CUDA_CHECK(launch_clamp_swiglu_f32(
                static_cast<const float*>(ws_.exp_g.p), static_cast<const float*>(ws_.exp_u.p),
                m_e * inter_dim, cfg.swiglu_limit, static_cast<float*>(ws_.exp_h.p), ctx_.stream));
            CUDA_CHECK(launch_ggml_linear_f32(
                lay.down_type, exp_ptr + lay.down_off, static_cast<const float*>(ws_.exp_h.p),
                m_e, dim, inter_dim, static_cast<float*>(ws_.exp_d.p), ctx_.stream));
          }
          CUDA_CHECK(launch_scatter_weighted_add_f32(
              static_cast<const float*>(ws_.exp_d.p), d_rows_e, d_w_e, m_e, dim,
              static_cast<float*>(ws_.moe_out.p), ctx_.stream));
        }
      }
    }

    CUDA_CHECK(launch_hc_post_f32(
        static_cast<const float*>(ws_.moe_out.p), static_cast<const float*>(ws_.res.p),
        static_cast<const float*>(ws_.ffn_post.p), static_cast<const float*>(ws_.ffn_comb.p),
        seq_len, hc, dim, static_cast<float*>(ws_.h_stream.p), ctx_.stream));
    CUDA_CHECK(cudaMemcpyAsync(ws_.pre_mix.p, ws_.ffn_pre.p,
                               static_cast<size_t>(seq_len) * hc * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx_.stream));
  }

  // Post-chunk Thermal KV compaction across kv_source layers (never touches window_kv_cache or comp_partial_*).
  if (gpu_cfg_.thermal.enabled && !allow_thermal_rehydrate) {
    for (int li = 0; li < L; ++li) {
      if (sess.layer_kv_[static_cast<size_t>(li)].is_kv_source) {
        maybe_compact_kv_source_layer(sess, li);
      }
    }
  }

  // Collapse [seq_len, hc, dim] -> [seq_len, dim] and compute logits for requested token(s).
  CUDA_CHECK(launch_hc_pre_f32(
      static_cast<const float*>(ws_.h_stream.p), static_cast<const float*>(ws_.pre_mix.p),
      seq_len, hc, dim, static_cast<float*>(ws_.collapsed.p), ctx_.stream));

  auto emit_pos = [&](int local_t) {
    const float* d_col = static_cast<const float*>(ws_.collapsed.p) + static_cast<size_t>(local_t) * dim;
    CUDA_CHECK(launch_rmsnorm_f32(
        d_col, static_cast<const float*>(d_output_norm_.p), 1, dim, cfg.rms_norm_eps,
        static_cast<float*>(ws_.normed_out.p), ctx_.stream));
    CUDA_CHECK(launch_ggml_linear_f32(
        output_type_, d_output_.p, static_cast<const float*>(ws_.normed_out.p),
        1, cfg.vocab_size, dim, static_cast<float*>(ws_.logits_f32.p), ctx_.stream));
    if (on_local_logits) {
      const size_t v_elems = static_cast<size_t>(cfg.vocab_size);
      CUDA_CHECK(cudaMemcpyAsync(h_logits_staging_.data(), ws_.logits_f32.p,
                                 v_elems * sizeof(float),
                                 cudaMemcpyDeviceToHost, ctx_.stream));
      CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));
      on_local_logits(local_t, std::span<const float>(h_logits_staging_.data(), v_elems));
    }
  };

  if (compute_last_logits_only) {
    emit_pos(seq_len - 1);
  } else {
    for (int lt : local_capture_indices) {
      if (lt >= 0 && lt < seq_len) emit_pos(lt);
    }
  }
  return true;
}

void DeepSeekGpuBackend::run_batched_decode_step(std::span<const int> slot_ids,
                                                 std::span<const std::int32_t> tokens,
                                                 std::vector<float>* out_logits_bv) {
  const int B = static_cast<int>(slot_ids.size());
  if (B <= 0 || !out_logits_bv) return;
  const auto& cfg = pack_.config;
  const int L = cfg.num_hidden_layers;
  const int dim = cfg.hidden_size;
  const int V = cfg.vocab_size;
  const int hc = cfg.hc_mult;
  const int hc_dim = hc * dim;
  const int mix_hc = (2 + hc) * hc;
  const int nh = cfg.num_attention_heads;
  const int hd = cfg.head_dim;
  const int ql = cfg.q_lora_rank;
  const int og = cfg.o_groups;
  const int ol = cfg.o_lora_rank;
  const int group_in = (nh * hd) / og;
  const int win = cfg.sliding_window;
  const int rope_dim = cfg.qk_rope_head_dim;
  const int inter_dim = cfg.moe_intermediate_size;
  const int n_exp = cfg.n_routed_experts;
  const int topk = cfg.num_experts_per_tok;

  std::vector<int> slot_pos(static_cast<size_t>(B), 0);
  int max_pos = 0;
  for (int b = 0; b < B; ++b) {
    auto& sess = *sessions_[static_cast<size_t>(slot_ids[static_cast<size_t>(b)])];
    slot_pos[static_cast<size_t>(b)] = static_cast<int>(sess.committed_tokens_.size());
    max_pos = std::max(max_pos, slot_pos[static_cast<size_t>(b)]);
  }
  ensure_rope_table_len(max_pos + 2);

  // 1. Update each slot's isolated Engram hash session and gather decoded F32 Engram rows for [B, eg_cols].
  const int eg_cols = sessions_[0]->engram_.cols_per_layer();
  const int n_eg_slots = sessions_[0]->engram_.num_layers();
  std::vector<std::vector<float>> slot_eg_f32(static_cast<size_t>(n_eg_slots));
  std::vector<std::vector<int64_t>> batch_slot_ids(
      static_cast<size_t>(n_eg_slots), std::vector<int64_t>(static_cast<size_t>(B) * eg_cols, -1LL));
  std::string err;
  for (int b = 0; b < B; ++b) {
    auto& sess = *sessions_[static_cast<size_t>(slot_ids[static_cast<size_t>(b)])];
    const int32_t tok = tokens[static_cast<size_t>(b)];
    const uint8_t m = 1U;
    std::vector<int64_t> hashes;
    if (!sess.engram_.step(&tok, &m, 1, &hashes, &err)) {
      throw std::runtime_error("run_batched_decode_step Engram step failed: " + err);
    }
    sess.committed_tokens_.push_back(tok);
    sess.committed_token_mask_.push_back(1U);
    for (int s = 0; s < n_eg_slots; ++s) {
      for (int c = 0; c < eg_cols; ++c) {
        batch_slot_ids[static_cast<size_t>(s)][static_cast<size_t>(b) * eg_cols + c] =
            hashes[static_cast<size_t>(s) * eg_cols + c];
      }
    }
  }
  bool all_same_bypass = true;
  const bool first_bypass = batch_slots_[static_cast<size_t>(slot_ids[0])].sampling.disable_ple_overlay;
  for (int b = 1; b < B; ++b) {
    if (batch_slots_[static_cast<size_t>(slot_ids[static_cast<size_t>(b)])].sampling.disable_ple_overlay !=
        first_bypass) {
      all_same_bypass = false;
      break;
    }
  }
  for (int s = 0; s < n_eg_slots; ++s) {
    uint64_t maj_d = 0, min_d = 0;
    if (all_same_bypass) {
      if (!host_store_.gather_engram_rows_f32(s, batch_slot_ids[static_cast<size_t>(s)],
                                              &slot_eg_f32[static_cast<size_t>(s)],
                                              &maj_d, &min_d, &err, first_bypass)) {
        throw std::runtime_error("run_batched_decode_step gather_engram_rows_f32 failed: " + err);
      }
      telemetry_.engram_page_faults += maj_d;
    } else {
      auto& dst = slot_eg_f32[static_cast<size_t>(s)];
      dst.clear();
      std::vector<float> row_buf;
      for (int b = 0; b < B; ++b) {
        const bool slot_bypass =
            batch_slots_[static_cast<size_t>(slot_ids[static_cast<size_t>(b)])].sampling.disable_ple_overlay;
        const auto sp = std::span<const int64_t>(batch_slot_ids[static_cast<size_t>(s)])
                            .subspan(static_cast<size_t>(b) * static_cast<size_t>(eg_cols),
                                     static_cast<size_t>(eg_cols));
        uint64_t b_maj = 0, b_min = 0;
        if (!host_store_.gather_engram_rows_f32(s, sp, &row_buf, &b_maj, &b_min, &err, slot_bypass)) {
          throw std::runtime_error("run_batched_decode_step gather_engram_rows_f32 failed: " + err);
        }
        telemetry_.engram_page_faults += b_maj;
        if (b == 0) dst.reserve(row_buf.size() * static_cast<size_t>(B));
        dst.insert(dst.end(), row_buf.begin(), row_buf.end());
      }
    }
  }

  // 2. Batched token embedding + HC stream init [B, hc, dim].
  CUDA_CHECK(cudaMemcpyAsync(ws_.token_ids_dev.p, tokens.data(),
                             static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, ctx_.stream));
  CUDA_CHECK(launch_dequant_ggml_rows_f32(
      tok_emb_type_, d_token_embd_.p, tok_emb_row_bytes_,
      static_cast<const int32_t*>(ws_.token_ids_dev.p), nullptr, 1, B, dim,
      static_cast<float*>(ws_.tok_emb_f32.p), ctx_.stream));
  CUDA_CHECK(launch_repeat_tokens_to_hc_f32(
      static_cast<const float*>(ws_.tok_emb_f32.p), B, hc, dim,
      static_cast<float*>(ws_.h_stream.p), ctx_.stream));
  CUDA_CHECK(launch_init_pre_mix_f32(B, hc, static_cast<float*>(ws_.pre_mix.p), ctx_.stream));
  CUDA_CHECK(cudaMemsetAsync(ws_.eg_mask.p, 1, static_cast<size_t>(B), ctx_.stream));

  // Per-slot shared CSA pointers across layers.
  std::vector<const float*> slot_shared_ckv(static_cast<size_t>(B), nullptr);
  std::vector<const float*> slot_shared_ik(static_cast<size_t>(B), nullptr);
  std::vector<int> slot_shared_clen(static_cast<size_t>(B), 0);
  std::vector<int> slot_shared_evict(static_cast<size_t>(B), 0);
  std::vector<int> slot_shared_rehy(static_cast<size_t>(B), 0);
  std::vector<int> slot_shared_topkw(static_cast<size_t>(B), 0);
  std::vector<std::vector<uint8_t>> slot_cand_host(static_cast<size_t>(B));
  std::vector<int> slot_cand_width(static_cast<size_t>(B), 0);
  std::vector<std::vector<int32_t>> slot_topk_host(static_cast<size_t>(B));

  for (int li = 0; li < L; ++li) {
    const auto& dl = d_layers_[static_cast<size_t>(li)];
    const int ratio = (static_cast<size_t>(li) < cfg.compress_ratios.size()) ? cfg.compress_ratios[static_cast<size_t>(li)] : 0;
    const bool is_kv_src = cfg.is_kv_source_layer(li);
    const bool is_idx_src = cfg.is_index_source_layer(li);
    const bool is_cand_src = (li == cfg.candidate_source_layer_id);
    const int eg_slot = cfg.engram_slot_index(li);
    const bool use_cmp_rope = cfg.uses_compressed_rope(li);
    const float* d_cos = static_cast<const float*>(use_cmp_rope ? d_cos_cmp_.p : d_cos_swa_.p);
    const float* d_sin = static_cast<const float*>(use_cmp_rope ? d_sin_cmp_.p : d_sin_swa_.p);

    // Optional Engram residual injection (batched m = B).
    if (eg_slot >= 0) {
      const auto& eg_f32 = slot_eg_f32[static_cast<size_t>(eg_slot)];
      if (!eg_f32.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(ws_.eg_emb.p, eg_f32.data(), eg_f32.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx_.stream));
      }
      CUDA_CHECK(dispatch_linear_f32(dl.engram_wkv_type, dl.engram_wkv.p,
                                     static_cast<const float*>(ws_.eg_emb.p), B, (hc + 1) * dim,
                                     eg_cols * cfg.engram_head_dim, static_cast<float*>(ws_.eg_kv_all.p)));
      CUDA_CHECK(launch_split_engram_kv_f32(static_cast<const float*>(ws_.eg_kv_all.p), B, hc, dim,
                                            static_cast<float*>(ws_.eg_k.p), static_cast<float*>(ws_.eg_v.p),
                                            ctx_.stream));
      CUDA_CHECK(launch_engram_gate_f32(static_cast<const float*>(ws_.h_stream.p),
                                        static_cast<const float*>(ws_.eg_k.p),
                                        static_cast<const float*>(ws_.eg_v.p),
                                        static_cast<const float*>(dl.engram_weight_qk.p),
                                        static_cast<const uint8_t*>(ws_.eg_mask.p),
                                        B, hc, dim, cfg.rms_norm_eps, 1e-6f,
                                        static_cast<float*>(ws_.h_next.p), nullptr, ctx_.stream));
      CUDA_CHECK(cudaMemcpyAsync(ws_.h_stream.p, ws_.h_next.p,
                                 static_cast<size_t>(B) * hc_dim * sizeof(float),
                                 cudaMemcpyDeviceToDevice, ctx_.stream));
    }

    // Batched Attention HC + Norm + Q/KV projections (m = B -> TC GEMM when B >= 2!).
    CUDA_CHECK(cudaMemcpyAsync(ws_.res.p, ws_.h_stream.p,
                               static_cast<size_t>(B) * hc_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx_.stream));
    CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.h_stream.p), nullptr,
                                  B, hc_dim, cfg.rms_norm_eps, static_cast<float*>(ws_.norm_hc.p), ctx_.stream));
    CUDA_CHECK(dispatch_linear_f32(dl.hc_attn_fn_type, dl.hc_attn_fn.p,
                                   static_cast<const float*>(ws_.norm_hc.p), B, mix_hc, hc_dim,
                                   static_cast<float*>(ws_.mixes.p)));
    CUDA_CHECK(launch_hc_split_sinkhorn_f32(static_cast<const float*>(ws_.mixes.p),
                                            static_cast<const float*>(dl.hc_attn_scale.p),
                                            static_cast<const float*>(dl.hc_attn_base.p),
                                            B, hc, cfg.hc_sinkhorn_iters, cfg.hc_eps,
                                            static_cast<float*>(ws_.attn_pre.p),
                                            static_cast<float*>(ws_.attn_post.p),
                                            static_cast<float*>(ws_.attn_comb.p), ctx_.stream));
    CUDA_CHECK(launch_hc_pre_f32(static_cast<const float*>(ws_.h_stream.p),
                                 static_cast<const float*>(ws_.pre_mix.p), B, hc, dim,
                                 static_cast<float*>(ws_.x_sub.p), ctx_.stream));
    CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.x_sub.p),
                                  static_cast<const float*>(dl.attn_norm.p), B, dim, cfg.rms_norm_eps,
                                  static_cast<float*>(ws_.x_norm.p), ctx_.stream));
    CUDA_CHECK(dispatch_linear_f32(dl.q_a_type, dl.attn_q_a.p, static_cast<const float*>(ws_.x_norm.p),
                                   B, ql, dim, static_cast<float*>(ws_.qr_raw.p)));
    CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.qr_raw.p),
                                  static_cast<const float*>(dl.attn_q_a_norm.p), B, ql, cfg.rms_norm_eps,
                                  static_cast<float*>(ws_.qr.p), ctx_.stream));
    CUDA_CHECK(dispatch_linear_f32(dl.q_b_type, dl.attn_q_b.p, static_cast<const float*>(ws_.qr.p),
                                   B, nh * hd, ql, static_cast<float*>(ws_.q.p)));
    CUDA_CHECK(dispatch_linear_f32(dl.kv_type, dl.attn_kv.p, static_cast<const float*>(ws_.x_norm.p),
                                   B, hd, dim, static_cast<float*>(ws_.wkv_raw.p)));
    CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.wkv_raw.p),
                                  static_cast<const float*>(dl.attn_kv_a_norm.p), B, hd, cfg.rms_norm_eps,
                                  static_cast<float*>(ws_.wkv.p), ctx_.stream));

    if (ratio > 0 && is_kv_src) {
      CUDA_CHECK(dispatch_linear_f32(dl.comp_kv_type, dl.attn_compressor_kv.p,
                                     static_cast<const float*>(ws_.x_norm.p), B, hd, dim,
                                     static_cast<float*>(ws_.ckv.p)));
      if (ratio > 1) {
        CUDA_CHECK(dispatch_linear_f32(dl.comp_gate_type, dl.attn_compressor_gate.p,
                                       static_cast<const float*>(ws_.x_norm.p), B, hd, dim,
                                       static_cast<float*>(ws_.cgate.p)));
      }
    }
    if (ratio > 0 && is_idx_src) {
      CUDA_CHECK(dispatch_linear_f32(dl.idx_qb_type, dl.indexer_attn_q_b.p,
                                     static_cast<const float*>(ws_.qr.p), B,
                                     cfg.index_n_heads * cfg.index_head_dim, ql,
                                     static_cast<float*>(ws_.idx_q.p)));
      CUDA_CHECK(dispatch_linear_f32(dl.idx_proj_type, dl.indexer_proj.p,
                                     static_cast<const float*>(ws_.x_norm.p), B,
                                     cfg.index_n_heads, dim, static_cast<float*>(ws_.idx_pw.p)));
    }

    // Per-slot isolated RoPE + CSA Window/Compressor/Indexer/Sparse-Attention + Inverse RoPE.
    for (int b = 0; b < B; ++b) {
      auto& sess = *sessions_[static_cast<size_t>(slot_ids[static_cast<size_t>(b)])];
      auto& lk = sess.layer_kv_[static_cast<size_t>(li)];
      const int sp = slot_pos[static_cast<size_t>(b)];
      float* d_q_b = static_cast<float*>(ws_.q.p) + static_cast<size_t>(b) * nh * hd;
      float* d_wkv_b = static_cast<float*>(ws_.wkv.p) + static_cast<size_t>(b) * hd;
      float* d_ao_b = static_cast<float*>(ws_.attn_o.p) + static_cast<size_t>(b) * nh * hd;

      CUDA_CHECK(launch_apply_rope_norm_f32(d_q_b, d_cos, d_sin, 1, nh, hd, rope_dim, sp, 1, false, ctx_.stream));
      CUDA_CHECK(launch_apply_rope_norm_f32(d_wkv_b, d_cos, d_sin, 1, 1, hd, rope_dim, sp, 1, false, ctx_.stream));

      const int hist_keep = std::min(lk.win_len_seen, std::max(0, win - 1));
      const int win_view_len = hist_keep + 1;
      const int win_width = std::min(win, win_view_len);
      CUDA_CHECK(launch_assemble_window_kv_f32(
          static_cast<const float*>(lk.window_kv_cache.p), lk.win_len_seen, d_wkv_b, 1, win, hd, win_width,
          static_cast<float*>(ws_.win_seq.p), static_cast<int32_t*>(ws_.win_idxs.p), ctx_.stream));
      CUDA_CHECK(launch_update_window_kv_cache_f32(
          static_cast<const float*>(ws_.win_seq.p), hist_keep, 1, win, hd,
          static_cast<float*>(lk.window_kv_cache.p), ctx_.stream));
      lk.win_len_seen = std::min(win, sp + 1);

      const float* d_kv_ptr = static_cast<const float*>(ws_.win_seq.p);
      const int32_t* d_idx_ptr = static_cast<const int32_t*>(ws_.win_idxs.p);
      int kv_total_len = win_view_len;
      int topk_total_w = win_width;

      if (ratio > 0) {
        const int logical_write_off = sp / ratio;
        const int rope_pos0 = logical_write_off * ratio;
        int new_groups = 0;

        if (is_kv_src) {
          CUDA_CHECK(launch_csa_compress_pool_f32(
              static_cast<const float*>(ws_.ckv.p) + static_cast<size_t>(b) * hd,
              static_cast<const float*>(ws_.cgate.p) + static_cast<size_t>(b) * hd,
              static_cast<const float*>(dl.attn_compressor_norm.p),
              1, hd, ratio, sp, cfg.rms_norm_eps,
              static_cast<float*>(lk.comp_partial_kv.p),
              static_cast<float*>(lk.comp_partial_score.p),
              static_cast<float*>(ws_.latent.p), &new_groups, ctx_.stream));
          if (new_groups > 0) {
            if (gpu_cfg_.thermal.enabled && lk.comp_len_seen + new_groups > lk.max_comp) {
              maybe_compact_kv_source_layer(sess, li, new_groups);
            }
            const int phys_write_off = (lk.comp_evicted_groups == 0 && lk.comp_rehydrated_groups == 0)
                                           ? logical_write_off
                                           : lk.comp_len_seen;
            if (phys_write_off + new_groups > lk.max_comp) {
              throw std::runtime_error("run_batched_decode_step: compressed KV cache exceeded max_comp");
            }
            float* d_ik_dst = static_cast<float*>(lk.indexer_k_cache.p) +
                              static_cast<size_t>(phys_write_off) * cfg.index_head_dim;
            CUDA_CHECK(launch_ggml_linear_f32(dl.idx_k_type, dl.indexer_attn_k.p,
                                              static_cast<const float*>(ws_.latent.p),
                                              new_groups, cfg.index_head_dim, hd,
                                              static_cast<float*>(ws_.idx_k_raw.p), ctx_.stream));
            CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.idx_k_raw.p),
                                          static_cast<const float*>(dl.indexer_k_norm.p),
                                          new_groups, cfg.index_head_dim, cfg.rms_norm_eps,
                                          d_ik_dst, ctx_.stream));
            CUDA_CHECK(launch_apply_rope_norm_f32(d_ik_dst, d_cos, d_sin,
                                                   new_groups, 1, cfg.index_head_dim, rope_dim,
                                                   rope_pos0, ratio, false, ctx_.stream));
            float* d_ckv_dst = static_cast<float*>(lk.compress_kv_cache.p) +
                               static_cast<size_t>(phys_write_off) * hd;
            CUDA_CHECK(cudaMemcpyAsync(d_ckv_dst, ws_.latent.p,
                                       static_cast<size_t>(new_groups) * hd * sizeof(float),
                                       cudaMemcpyDeviceToDevice, ctx_.stream));
            CUDA_CHECK(launch_apply_rope_norm_f32(d_ckv_dst, d_cos, d_sin,
                                                   new_groups, 1, hd, rope_dim,
                                                   rope_pos0, ratio, false, ctx_.stream));
            const int new_len = std::max(lk.comp_len_seen, phys_write_off + new_groups);
            if (gpu_cfg_.thermal.enabled) {
              if (static_cast<size_t>(new_len) > lk.comp_rope_pos.size()) {
                lk.comp_rope_pos.resize(static_cast<size_t>(new_len), 0);
                lk.comp_group_tokens.resize(static_cast<size_t>(new_len), 0);
                lk.comp_is_rehydrated.resize(static_cast<size_t>(new_len), 0U);
              }
              lk.comp_rope_pos[static_cast<size_t>(phys_write_off)] = rope_pos0;
              lk.comp_group_tokens[static_cast<size_t>(phys_write_off)] = tokens[static_cast<size_t>(b)];
              lk.comp_is_rehydrated[static_cast<size_t>(phys_write_off)] = 0U;
            }
            lk.comp_len_seen = new_len;
          }
          slot_shared_ckv[static_cast<size_t>(b)] = static_cast<const float*>(lk.compress_kv_cache.p);
          slot_shared_ik[static_cast<size_t>(b)] = static_cast<const float*>(lk.indexer_k_cache.p);
          slot_shared_clen[static_cast<size_t>(b)] = lk.comp_len_seen;
          slot_shared_evict[static_cast<size_t>(b)] = lk.comp_evicted_groups;
          slot_shared_rehy[static_cast<size_t>(b)] = lk.comp_rehydrated_groups;
          slot_shared_topkw[static_cast<size_t>(b)] = 0;
        }

        const int clen = slot_shared_clen[static_cast<size_t>(b)];
        const int eff_sp = std::max(0, sp + (slot_shared_rehy[static_cast<size_t>(b)] -
                                             slot_shared_evict[static_cast<size_t>(b)]) * ratio);

        if (clen > 0 && is_idx_src && slot_shared_ik[static_cast<size_t>(b)] != nullptr) {
          float* d_iq_b = static_cast<float*>(ws_.idx_q.p) +
                          static_cast<size_t>(b) * cfg.index_n_heads * cfg.index_head_dim;
          const float* d_ipw_b = static_cast<const float*>(ws_.idx_pw.p) +
                                 static_cast<size_t>(b) * cfg.index_n_heads;
          CUDA_CHECK(launch_apply_rope_norm_f32(d_iq_b, d_cos, d_sin, 1, cfg.index_n_heads,
                                                 cfg.index_head_dim, rope_dim, sp, 1, false, ctx_.stream));
          uint8_t* out_cmask = (is_cand_src && cfg.candidate_topk_blocks > 0 && cfg.candidate_block_size > 0)
                                   ? static_cast<uint8_t*>(ws_.cand_mask.p)
                                   : nullptr;
          const bool uses_cand = (0 <= cfg.candidate_source_layer_id && cfg.candidate_source_layer_id < li);
          const uint8_t* in_cmask = nullptr;
          if (uses_cand && slot_cand_width[static_cast<size_t>(b)] == clen &&
              !slot_cand_host[static_cast<size_t>(b)].empty()) {
            CUDA_CHECK(cudaMemcpyAsync(ws_.cand_mask.p, slot_cand_host[static_cast<size_t>(b)].data(),
                                       static_cast<size_t>(clen), cudaMemcpyHostToDevice, ctx_.stream));
            in_cmask = static_cast<const uint8_t*>(ws_.cand_mask.p);
          }
          int topkw = 0;
          CUDA_CHECK(launch_lightning_indexer_step_ws_f32(
              d_iq_b, slot_shared_ik[static_cast<size_t>(b)], d_ipw_b, in_cmask,
              1, clen, cfg.index_n_heads, cfg.index_head_dim,
              eff_sp, ratio, cfg.index_topk, win_view_len,
              static_cast<float*>(ws_.scores_ws.p), static_cast<float*>(ws_.bmax_ws.p),
              cfg.candidate_topk_blocks, cfg.candidate_block_size, out_cmask,
              static_cast<int32_t*>(ws_.topk_idxs.p), &topkw, ctx_.stream));
          last_indexer_comp_vis_ = static_cast<uint64_t>((eff_sp + 1) / ratio);
          last_indexer_comp_len_ = static_cast<uint64_t>(clen);
          slot_shared_topkw[static_cast<size_t>(b)] = topkw;
          if (B > 1 && topkw > 0) {
            slot_topk_host[static_cast<size_t>(b)].resize(static_cast<size_t>(topkw));
            CUDA_CHECK(cudaMemcpyAsync(slot_topk_host[static_cast<size_t>(b)].data(), ws_.topk_idxs.p,
                                       static_cast<size_t>(topkw) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, ctx_.stream));
          }
          if (out_cmask != nullptr) {
            slot_cand_host[static_cast<size_t>(b)].resize(static_cast<size_t>(clen));
            CUDA_CHECK(cudaMemcpyAsync(slot_cand_host[static_cast<size_t>(b)].data(), out_cmask,
                                       static_cast<size_t>(clen), cudaMemcpyDeviceToHost, ctx_.stream));
            slot_cand_width[static_cast<size_t>(b)] = clen;
          }
          if (B > 1) CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));
        } else if (clen > 0 && B > 1 && slot_shared_topkw[static_cast<size_t>(b)] > 0) {
          CUDA_CHECK(cudaMemcpyAsync(ws_.topk_idxs.p, slot_topk_host[static_cast<size_t>(b)].data(),
                                     static_cast<size_t>(slot_shared_topkw[static_cast<size_t>(b)]) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, ctx_.stream));
        }

        if (clen > 0 && slot_shared_ckv[static_cast<size_t>(b)] != nullptr) {
          const int topkw = slot_shared_topkw[static_cast<size_t>(b)];
          kv_total_len = win_view_len + clen;
          topk_total_w = win_width + topkw;
          CUDA_CHECK(cudaMemcpyAsync(ws_.combined_kv.p, ws_.win_seq.p,
                                     static_cast<size_t>(win_view_len) * hd * sizeof(float),
                                     cudaMemcpyDeviceToDevice, ctx_.stream));
          CUDA_CHECK(cudaMemcpyAsync(
              static_cast<float*>(ws_.combined_kv.p) + static_cast<size_t>(win_view_len) * hd,
              slot_shared_ckv[static_cast<size_t>(b)],
              static_cast<size_t>(clen) * hd * sizeof(float),
              cudaMemcpyDeviceToDevice, ctx_.stream));
          CUDA_CHECK(launch_concat_idx_rows_i32(
              static_cast<const int32_t*>(ws_.win_idxs.p), win_width,
              static_cast<const int32_t*>(ws_.topk_idxs.p), topkw,
              1, static_cast<int32_t*>(ws_.combined_idxs.p), ctx_.stream));
          d_kv_ptr = static_cast<const float*>(ws_.combined_kv.p);
          d_idx_ptr = static_cast<const int32_t*>(ws_.combined_idxs.p);
        }
      }

      CUDA_CHECK(launch_sparse_attn_with_sink_f32(
          d_q_b, d_kv_ptr, static_cast<const float*>(dl.attn_sinks.p), d_idx_ptr,
          1, nh, hd, kv_total_len, topk_total_w, 1.0f / std::sqrt(static_cast<float>(hd)),
          d_ao_b, ctx_.stream));
      CUDA_CHECK(launch_apply_rope_norm_f32(d_ao_b, d_cos, d_sin, 1, nh, hd, rope_dim, sp, 1, true, ctx_.stream));
    }

    // Batched Attention Output Projection + HC post (m = B -> TC GEMM when B >= 2!).
    CUDA_CHECK(dispatch_grouped_wo_a_f32(dl.wo_a_type, dl.attn_output_a.p,
                                         static_cast<const float*>(ws_.attn_o.p),
                                         B, og, ol, group_in, static_cast<float*>(ws_.wo_a.p)));
    CUDA_CHECK(dispatch_linear_f32(dl.wo_b_type, dl.attn_output_b.p,
                                   static_cast<const float*>(ws_.wo_a.p),
                                   B, dim, og * ol, static_cast<float*>(ws_.attn_proj.p)));
    CUDA_CHECK(launch_hc_post_f32(static_cast<const float*>(ws_.attn_proj.p),
                                  static_cast<const float*>(ws_.res.p),
                                  static_cast<const float*>(ws_.attn_post.p),
                                  static_cast<const float*>(ws_.attn_comb.p),
                                  B, hc, dim, static_cast<float*>(ws_.h_stream.p), ctx_.stream));

    // Batched FFN HC + Norm + Router + Shared Expert (m = B).
    CUDA_CHECK(cudaMemcpyAsync(ws_.res.p, ws_.h_stream.p,
                               static_cast<size_t>(B) * hc_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx_.stream));
    CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.h_stream.p), nullptr,
                                  B, hc_dim, cfg.rms_norm_eps, static_cast<float*>(ws_.norm_hc.p), ctx_.stream));
    CUDA_CHECK(dispatch_linear_f32(dl.hc_ffn_fn_type, dl.hc_ffn_fn.p,
                                   static_cast<const float*>(ws_.norm_hc.p), B, mix_hc, hc_dim,
                                   static_cast<float*>(ws_.mixes.p)));
    CUDA_CHECK(launch_hc_split_sinkhorn_f32(static_cast<const float*>(ws_.mixes.p),
                                            static_cast<const float*>(dl.hc_ffn_scale.p),
                                            static_cast<const float*>(dl.hc_ffn_base.p),
                                            B, hc, cfg.hc_sinkhorn_iters, cfg.hc_eps,
                                            static_cast<float*>(ws_.ffn_pre.p),
                                            static_cast<float*>(ws_.ffn_post.p),
                                            static_cast<float*>(ws_.ffn_comb.p), ctx_.stream));
    CUDA_CHECK(launch_hc_pre_f32(static_cast<const float*>(ws_.h_stream.p),
                                 static_cast<const float*>(ws_.attn_pre.p), B, hc, dim,
                                 static_cast<float*>(ws_.x_sub.p), ctx_.stream));
    CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.x_sub.p),
                                  static_cast<const float*>(dl.ffn_norm.p), B, dim, cfg.rms_norm_eps,
                                  static_cast<float*>(ws_.x_norm.p), ctx_.stream));
    CUDA_CHECK(dispatch_linear_f32(dl.gate_inp_type, dl.ffn_gate_inp.p,
                                   static_cast<const float*>(ws_.x_norm.p), B, n_exp, dim,
                                   static_cast<float*>(ws_.gate_logits.p)));
    CUDA_CHECK(launch_moe_route_sqrtsoftplus_f32(static_cast<const float*>(ws_.gate_logits.p),
                                                 static_cast<const float*>(dl.ffn_exp_probs_b.p),
                                                 B, n_exp, topk, cfg.norm_topk_prob, cfg.routed_scaling_factor,
                                                 static_cast<int32_t*>(ws_.tok_exps.p),
                                                 static_cast<float*>(ws_.tok_w.p), ctx_.stream));

    std::vector<int32_t> h_exps(static_cast<size_t>(B) * topk);
    std::vector<float> h_ws(static_cast<size_t>(B) * topk);
    CUDA_CHECK(cudaMemcpyAsync(h_exps.data(), ws_.tok_exps.p, h_exps.size() * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, ctx_.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_ws.data(), ws_.tok_w.p, h_ws.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, ctx_.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));

    // Shared expert (batched m = B).
    CUDA_CHECK(dispatch_linear_f32(dl.sh_g_type, dl.ffn_gate_shexp.p,
                                   static_cast<const float*>(ws_.x_norm.p), B, inter_dim, dim,
                                   static_cast<float*>(ws_.sh_g.p)));
    CUDA_CHECK(dispatch_linear_f32(dl.sh_u_type, dl.ffn_up_shexp.p,
                                   static_cast<const float*>(ws_.x_norm.p), B, inter_dim, dim,
                                   static_cast<float*>(ws_.sh_u.p)));
    CUDA_CHECK(launch_clamp_swiglu_f32(static_cast<const float*>(ws_.sh_g.p),
                                       static_cast<const float*>(ws_.sh_u.p),
                                       B * inter_dim, cfg.swiglu_limit,
                                       static_cast<float*>(ws_.sh_h.p), ctx_.stream));
    CUDA_CHECK(dispatch_linear_f32(dl.sh_d_type, dl.ffn_down_shexp.p,
                                   static_cast<const float*>(ws_.sh_h.p), B, dim, inter_dim,
                                   static_cast<float*>(ws_.moe_out.p)));

    // Group B * topk token-expert assignments by expert_id for grouped MoE TC GEMM & weight reuse!
    std::unordered_map<int32_t, std::vector<std::pair<int32_t, float>>> buckets;
    for (int b = 0; b < B; ++b) {
      for (int k_i = 0; k_i < topk; ++k_i) {
        const int32_t eid = h_exps[static_cast<size_t>(b) * topk + k_i];
        const float w = h_ws[static_cast<size_t>(b) * topk + k_i];
        buckets[eid].push_back({b, w});
      }
    }
    std::vector<int32_t> order;
    order.reserve(buckets.size());
    for (const auto& kv : buckets) order.push_back(kv.first);
    std::sort(order.begin(), order.end());

    auto* h_rows = static_cast<int32_t*>(h_exp_tok_rows_.data());
    auto* h_wts = static_cast<float*>(h_exp_weights_.data());
    std::vector<int> exp_off(order.size(), 0);
    std::vector<int> exp_cnt(order.size(), 0);
    int total_pairs = 0;
    for (size_t idx = 0; idx < order.size(); ++idx) {
      exp_off[idx] = total_pairs;
      const auto& vec = buckets.at(order[idx]);
      exp_cnt[idx] = static_cast<int>(vec.size());
      for (const auto& pr : vec) {
        h_rows[total_pairs] = pr.first;
        h_wts[total_pairs] = pr.second;
        ++total_pairs;
      }
    }
    if (total_pairs > 0) {
      CUDA_CHECK(cudaMemcpyAsync(ws_.exp_tok_rows.p, h_rows, static_cast<size_t>(total_pairs) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, ctx_.stream));
      CUDA_CHECK(cudaMemcpyAsync(ws_.exp_weights.p, h_wts, static_cast<size_t>(total_pairs) * sizeof(float),
                                 cudaMemcpyHostToDevice, ctx_.stream));
    }

    const auto& lay = host_store_.plan().layer_experts[static_cast<size_t>(li)];
    for (size_t idx = 0; idx < order.size(); ++idx) {
      const uint8_t* exp_ptr = acquire_routed_expert_device_ptr(li, order[idx]);
      const int m_e = exp_cnt[idx];
      const int32_t* d_rows_e = static_cast<const int32_t*>(ws_.exp_tok_rows.p) + exp_off[idx];
      const float* d_w_e = static_cast<const float*>(ws_.exp_weights.p) + exp_off[idx];
      CUDA_CHECK(launch_gather_rows_f32(static_cast<const float*>(ws_.x_norm.p), d_rows_e, m_e, dim,
                                        static_cast<float*>(ws_.exp_in.p), ctx_.stream));
      if (gpu_cfg_.enable_tc_gemm && tc_gemm_.initialized() && m_e >= 2) {
        CUDA_CHECK(tc_gemm_.launch_grouped_moe_expert_f32(
            lay.gate_type, exp_ptr + lay.gate_off, lay.up_type, exp_ptr + lay.up_off,
            lay.down_type, exp_ptr + lay.down_off, static_cast<const float*>(ws_.exp_in.p),
            m_e, dim, inter_dim, cfg.swiglu_limit,
            static_cast<float*>(ws_.exp_g.p), static_cast<float*>(ws_.exp_u.p),
            static_cast<float*>(ws_.exp_h.p), static_cast<float*>(ws_.exp_d.p), ctx_.stream));
      } else {
        CUDA_CHECK(launch_ggml_linear_f32(lay.gate_type, exp_ptr + lay.gate_off,
                                          static_cast<const float*>(ws_.exp_in.p),
                                          m_e, inter_dim, dim, static_cast<float*>(ws_.exp_g.p), ctx_.stream));
        CUDA_CHECK(launch_ggml_linear_f32(lay.up_type, exp_ptr + lay.up_off,
                                          static_cast<const float*>(ws_.exp_in.p),
                                          m_e, inter_dim, dim, static_cast<float*>(ws_.exp_u.p), ctx_.stream));
        CUDA_CHECK(launch_clamp_swiglu_f32(static_cast<const float*>(ws_.exp_g.p),
                                           static_cast<const float*>(ws_.exp_u.p),
                                           m_e * inter_dim, cfg.swiglu_limit,
                                           static_cast<float*>(ws_.exp_h.p), ctx_.stream));
        CUDA_CHECK(launch_ggml_linear_f32(lay.down_type, exp_ptr + lay.down_off,
                                          static_cast<const float*>(ws_.exp_h.p),
                                          m_e, dim, inter_dim, static_cast<float*>(ws_.exp_d.p), ctx_.stream));
      }
      CUDA_CHECK(launch_scatter_weighted_add_f32(static_cast<const float*>(ws_.exp_d.p), d_rows_e, d_w_e,
                                                 m_e, dim, static_cast<float*>(ws_.moe_out.p), ctx_.stream));
    }

    CUDA_CHECK(launch_hc_post_f32(static_cast<const float*>(ws_.moe_out.p),
                                  static_cast<const float*>(ws_.res.p),
                                  static_cast<const float*>(ws_.ffn_post.p),
                                  static_cast<const float*>(ws_.ffn_comb.p),
                                  B, hc, dim, static_cast<float*>(ws_.h_stream.p), ctx_.stream));
    CUDA_CHECK(cudaMemcpyAsync(ws_.pre_mix.p, ws_.ffn_pre.p,
                               static_cast<size_t>(B) * hc * sizeof(float),
                               cudaMemcpyDeviceToDevice, ctx_.stream));
  }

  // Batched Final Collapse + Output Norm + LM Head (m = B -> single [B, dim]x[V, dim]^T TC GEMM!).
  CUDA_CHECK(launch_hc_pre_f32(static_cast<const float*>(ws_.h_stream.p),
                               static_cast<const float*>(ws_.pre_mix.p), B, hc, dim,
                               static_cast<float*>(ws_.collapsed.p), ctx_.stream));
  CUDA_CHECK(launch_rmsnorm_f32(static_cast<const float*>(ws_.collapsed.p),
                                static_cast<const float*>(d_output_norm_.p), B, dim, cfg.rms_norm_eps,
                                static_cast<float*>(ws_.normed_out.p), ctx_.stream));
  CUDA_CHECK(dispatch_linear_f32(output_type_, d_output_.p,
                                 static_cast<const float*>(ws_.normed_out.p), B, V, dim,
                                 static_cast<float*>(ws_.logits_f32.p)));

  out_logits_bv->resize(static_cast<size_t>(B) * static_cast<size_t>(V));
  CUDA_CHECK(cudaMemcpyAsync(out_logits_bv->data(), ws_.logits_f32.p,
                             out_logits_bv->size() * sizeof(float), cudaMemcpyDeviceToHost, ctx_.stream));
  CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));
}

void DeepSeekGpuBackend::update_peak_vram_and_rss() {
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  size_t free_v = 0, tot_v = 0;
  if (cudaMemGetInfo(&free_v, &tot_v) == cudaSuccess) {
    const uint64_t used_v = (tot_v >= free_v) ? (tot_v - free_v) : 0ULL;
    const uint64_t base_used = (total_vram_ >= baseline_free_vram_) ? (total_vram_ - baseline_free_vram_) : 0ULL;
    const uint64_t delta = (used_v >= base_used) ? (used_v - base_used) : used_v;
    telemetry_.peak_vram_bytes = std::max(telemetry_.peak_vram_bytes, std::max(delta, dense_vram_bytes_ + lru_slab_.total_bytes()));
  }
  telemetry_.peak_rss_bytes = std::max(telemetry_.peak_rss_bytes, ingine::process_rss_bytes());
  telemetry_.engram_mmap_rss_bytes = host_store_.engram_mmap_rss_bytes();
  if (!sessions_.empty() && sessions_[0]) {
    telemetry_.prefix_checkpoint_bytes = std::max(telemetry_.prefix_checkpoint_bytes,
                                                  sessions_[0]->latest_checkpoint_bytes());
  }
}

void DeepSeekGpuBackend::validate_prompt_or_throw(const ingine::model::Prompt& prompt,
                                                  int max_new_tokens,
                                                  const ingine::model::Sampling& sampling,
                                                  std::span<const std::uint8_t> token_mask) const {
  if (!token_mask.empty() && token_mask.size() != prompt.ids.size()) {
    throw std::invalid_argument("DeepSeekGpuBackend: token_mask length must equal prompt.ids length");
  }
  ingine::model::validate_request_against_capabilities(
      capabilities_, max_model_len(), prompt, max_new_tokens, sampling);
}

std::string DeepSeekGpuBackend::model_id() const {
  return profile_.model_id.empty() ? "deepseek-v4.1-flash-gpu" : profile_.model_id;
}

bool DeepSeekGpuBackend::elastic_kv_enabled() const {
  return gpu_cfg_.thermal.enabled;
}

int DeepSeekGpuBackend::dense_max_model_len() const {
  return gpu_cfg_.thermal.enabled
             ? std::min(options_.max_ctx, std::max(1, gpu_cfg_.thermal.vram_max_tokens))
             : options_.max_ctx;
}

int DeepSeekGpuBackend::max_model_len() const {
  return gpu_cfg_.thermal.enabled
             ? std::max(options_.max_ctx, gpu_cfg_.thermal.elastic_max_ctx)
             : options_.max_ctx;
}

ingine::model::ElasticKvAdmission DeepSeekGpuBackend::check_kv_admission(int prompt_tokens,
                                                                         int max_new_tokens) const {
  ingine::model::ElasticKvTuning tuning;
  if (gpu_cfg_.thermal.enabled) {
    tuning.vram_max_tokens = gpu_cfg_.thermal.vram_max_tokens;
    tuning.vram_target_tokens = gpu_cfg_.thermal.vram_target_tokens;
    tuning.nvme_spill = !gpu_cfg_.thermal.nvme_spill_file.empty();
    tuning.ram_q4_cap_bytes = gpu_cfg_.thermal.ram_q4_cap_bytes;
  }
  return ingine::model::evaluate_elastic_kv_admission(
      prompt_tokens, dense_max_model_len(), max_model_len(),
      options_.strict_dense, gpu_cfg_.thermal.enabled,
      ingine::mem_available_bytes(), /*reserve_tokens=*/0,
      gpu_cfg_.prefill_chunk, std::max(0, max_new_tokens),
      /*kv_fp8=*/false, tuning);
}

std::string DeepSeekGpuBackend::offload_summary() const {
  const auto& p = host_store_.plan();
  std::ostringstream oss;
  oss << "vram_dense_mb=" << (p.vram_dense_bytes / (1024 * 1024));
  if (p.vram_static_routed_bytes > 0) {
    oss << ",vram_static_routed_mb=" << (p.vram_static_routed_bytes / (1024 * 1024));
  }
  oss << ",vram_lru_slots=" << p.vram_lru_num_slots
      << ",host_routed_mb=" << (p.host_routed_bytes / (1024 * 1024))
      << ",nvme_routed_mb=" << (p.nvme_routed_bytes / (1024 * 1024))
      << ",nvme_engram_mb=" << (p.nvme_engram_bytes / (1024 * 1024))
      << ",host_pinned=" << (host_region_.registered() ? "true" : "false")
      << ",format=" << ((pack_.source_format == PackSourceFormat::Safetensors) ? "safetensors" : "gguf")
      << ",max_batch=" << sessions_.size()
      << ",thermal_kv=" << (gpu_cfg_.thermal.enabled ? "true" : "false")
      << ",tc_gemm=" << (tc_gemm_.initialized() ? (tc_gemm_.uses_bf16_tc() ? "bf16_tc" : "fp32_lt") : "gemv");
  return oss.str();
}

bool DeepSeekGpuBackend::can_admit_slot(int prompt_tokens, int max_new_tokens) const {
  if (prompt_tokens <= 0 || max_new_tokens < 0) return false;
  if (!gpu_cfg_.thermal.enabled && prompt_tokens + max_new_tokens > options_.max_ctx) return false;
  if (gpu_cfg_.thermal.enabled) {
    const auto adm = check_kv_admission(prompt_tokens, std::max(1, max_new_tokens));
    if (adm.decision == ingine::model::ElasticKvDecision::Refuse) return false;
  }
  std::lock_guard<std::mutex> lock(exec_mu_);
  for (size_t s = 0; s < sessions_.size(); ++s) {
    if (!session_in_use_[s] && !batch_slots_[s].in_use) return true;
  }
  return false;
}

bool DeepSeekGpuBackend::can_admit_slot(const ingine::model::Prompt& prompt,
                                        int max_new_tokens,
                                        const ingine::model::Sampling& /*sampling*/) const {
  return can_admit_slot(static_cast<int>(prompt.ids.size()), max_new_tokens);
}

int DeepSeekGpuBackend::begin_slot_prefill(const ingine::model::Prompt& prompt,
                                           int max_new_tokens,
                                           const ingine::model::Sampling& sampling) {
  std::lock_guard<std::mutex> lock(exec_mu_);
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  validate_prompt_or_throw(prompt, std::max(1, max_new_tokens), sampling, {});

  int slot = -1;
  for (size_t s = 0; s < sessions_.size(); ++s) {
    if (!session_in_use_[s] && !batch_slots_[s].in_use) {
      slot = static_cast<int>(s);
      break;
    }
  }
  if (slot < 0) return -1;

  const int n_prompt = static_cast<int>(prompt.ids.size());
  const int limit = max_model_len();
  int eff_max_new = std::max(1, std::min(max_new_tokens, std::max(1, limit - n_prompt)));
  if (!sampling.forced.empty()) eff_max_new = std::min(eff_max_new, static_cast<int>(sampling.forced.size()));

  auto& bs = batch_slots_[static_cast<size_t>(slot)];
  auto& sess = *sessions_[static_cast<size_t>(slot)];
  bs.reset_meta();
  bs.in_use = true;
  bs.prefill_done = false;
  bs.prompt_ids.assign(prompt.ids.begin(), prompt.ids.end());
  bs.prompt_mask.assign(prompt.ids.size(), 1U);
  bs.admitted_max_new = eff_max_new;
  bs.generated_steps = 0;
  bs.sampling = sampling;
  bs.rng.seed(sampling.seed.value_or(0x44533431ULL ^ static_cast<uint64_t>(slot)));
  bs.stats = {};
  bs.stats.prompt_tokens = n_prompt;
  bs.prefill_t0 = std::chrono::steady_clock::now();

  bs.req_identity = state_identity_;
  if (!prompt.cache_namespace.empty()) bs.req_identity.cache_namespace = prompt.cache_namespace;

  const bool has_loaded_overlay = host_store_.has_engram_table() && host_store_.engram_overlay_status().active;
  const bool effective_prefix_cache =
      options_.prefix_cache && !prompt.bypass_prefix_cache && !(sampling.disable_ple_overlay && has_loaded_overlay);
  std::size_t reused = 0;
  if (effective_prefix_cache && n_prompt > 1) {
    const std::size_t max_reusable = static_cast<std::size_t>(n_prompt - 1);
    const DeepSeekParkedEntry* parked_hit =
        parked_cache_.find_longest_prefix(bs.req_identity, bs.prompt_ids, bs.prompt_mask, max_reusable);
    if (parked_hit && !parked_hit->tokens.empty()) {
      const auto res_t0 = std::chrono::steady_clock::now();
      std::size_t h2d_bytes = 0;
      if (sess.restore_parked_snapshot(*parked_hit, &h2d_bytes)) {
        parked_cache_.record_h2d_restore(h2d_bytes);
        reused = parked_hit->tokens.size();
        bs.stats.reuse = ingine::model::Reuse::HostParked;
        bs.stats.restore_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - res_t0).count();
      } else {
        sess.reset();
        sess.set_cache_namespace(bs.req_identity.cache_namespace);
      }
    } else {
      sess.reset();
      sess.set_cache_namespace(bs.req_identity.cache_namespace);
    }
  } else {
    sess.reset();
    sess.set_cache_namespace(bs.req_identity.cache_namespace);
  }
  bs.pos = static_cast<int>(reused);
  bs.stats.reused_tokens = static_cast<int>(reused);

  bs.allow_park = effective_prefix_cache && parked_cache_.budget_bytes() > 0 && !gpu_cfg_.thermal.enabled;
  const int raw_root = ingine::model::validate_root_prefix_tokens(bs.prompt_ids, prompt.images, prompt.root_prefix_tokens);
  bs.root_target = (raw_root > 0 && raw_root < n_prompt && raw_root > bs.pos) ? raw_root : 0;
  const int raw_park = compute_deepseek_park_target(
      n_prompt, gpu_cfg_.prefill_chunk, options_.elastic_q_tail_tokens, std::getenv("INGINE_ELASTIC_Q_TAIL"));
  bs.park_target = (raw_park > 0 && raw_park < n_prompt && raw_park > bs.pos) ? raw_park : 0;
  return slot;
}

int DeepSeekGpuBackend::slot_prefill_remaining_tokens(int slot) const {
  std::lock_guard<std::mutex> lock(exec_mu_);
  if (slot < 0 || static_cast<size_t>(slot) >= batch_slots_.size()) return 0;
  const auto& bs = batch_slots_[static_cast<size_t>(slot)];
  if (!bs.in_use || bs.prefill_done) return 0;
  return std::max(0, static_cast<int>(bs.prompt_ids.size()) - bs.pos);
}

int DeepSeekGpuBackend::slot_max_new_tokens(int slot, int requested_max_new) const {
  std::lock_guard<std::mutex> lock(exec_mu_);
  if (slot < 0 || static_cast<size_t>(slot) >= batch_slots_.size()) return requested_max_new;
  const auto& bs = batch_slots_[static_cast<size_t>(slot)];
  if (!bs.in_use) return requested_max_new;
  return std::min(requested_max_new, bs.admitted_max_new);
}

bool DeepSeekGpuBackend::step_slot_prefill(int slot,
                                           std::int32_t& first_token,
                                           ingine::model::GenerateStats& stats) {
  std::lock_guard<std::mutex> lock(exec_mu_);
  if (slot < 0 || static_cast<size_t>(slot) >= batch_slots_.size()) {
    throw std::invalid_argument("DeepSeekGpuBackend::step_slot_prefill: invalid slot");
  }
  auto& bs = batch_slots_[static_cast<size_t>(slot)];
  if (!bs.in_use || bs.prefill_done) {
    throw std::logic_error("DeepSeekGpuBackend::step_slot_prefill: slot is not in prefill state");
  }
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  struct PleBypassGuard {
    bool& flag;
    bool prev;
    explicit PleBypassGuard(bool& f, bool next) : flag(f), prev(f) { flag = next; }
    ~PleBypassGuard() { flag = prev; }
  } ple_bypass_guard(bypass_ple_overlay_, bs.sampling.disable_ple_overlay);
  auto& sess = *sessions_[static_cast<size_t>(slot)];
  const int n_prompt = static_cast<int>(bs.prompt_ids.size());
  const int chunk_cap = gpu_cfg_.prefill_chunk;
  int len = std::min(chunk_cap, n_prompt - bs.pos);
  if (bs.root_target > bs.pos && bs.pos + len > bs.root_target) len = bs.root_target - bs.pos;
  if (bs.park_target > bs.pos && bs.pos + len > bs.park_target) len = bs.park_target - bs.pos;
  const bool is_last = (bs.pos + len == n_prompt);

  const auto tok_sp = std::span<const int32_t>(bs.prompt_ids).subspan(static_cast<size_t>(bs.pos), static_cast<size_t>(len));
  const auto mask_sp = std::span<const uint8_t>(bs.prompt_mask).subspan(static_cast<size_t>(bs.pos), static_cast<size_t>(len));
  int32_t sampled = 0;
  const int32_t forced0 = bs.sampling.forced.empty() ? -1 : bs.sampling.forced[0];
  run_chunk_forward(
      sess, tok_sp, mask_sp, bs.pos,
      /*compute_last_logits_only=*/is_last, {},
      [&](int /*local_t*/, std::span<const float> logits) {
        if (is_last && bs.sampling.capture_first_logits) {
          bs.stats.first_step_logits.assign(logits.begin(), logits.end());
        }
        sampled = sample_token_id(logits, bs.sampling, bs.rng, forced0);
      },
      /*allow_thermal_rehydrate=*/is_last);
  bs.pos += len;

  if (bs.allow_park && bs.root_target > 0 && bs.pos == bs.root_target) {
    parked_cache_.insert(sess.capture_parked_snapshot(bs.req_identity, /*is_root_prefix=*/true));
  }
  if (bs.allow_park && bs.park_target > 0 && bs.pos == bs.park_target && bs.park_target != bs.root_target) {
    parked_cache_.insert(sess.capture_parked_snapshot(bs.req_identity, /*is_root_prefix=*/false));
  }

  if (!is_last) return false;

  first_token = sampled;
  if (bs.sampling.logit_masker != nullptr && bs.sampling.logit_masker->is_active()) {
    bs.sampling.logit_masker->advance(first_token);
  }
  bs.generated_steps = 1;
  bs.prefill_done = true;
  bs.stats.generated_tokens = 1;
  bs.stats.elastic_parked_ram_bytes = parked_cache_.used_bytes();
  bs.stats.prefill_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - bs.prefill_t0).count();
  stats = bs.stats;
  update_peak_vram_and_rss();
  return true;
}

int DeepSeekGpuBackend::start_slot(const ingine::model::Prompt& prompt,
                                   int max_new_tokens,
                                   const ingine::model::Sampling& sampling,
                                   std::int32_t& first_token,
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

void DeepSeekGpuBackend::step_slots(std::span<const ingine::model::BatchSlotStep> inputs,
                                    std::span<std::int32_t> out_tokens) {
  if (inputs.empty()) return;
  if (out_tokens.size() < inputs.size()) {
    throw std::invalid_argument("DeepSeekGpuBackend::step_slots: out_tokens smaller than inputs");
  }
  std::lock_guard<std::mutex> lock(exec_mu_);
  ScopedCudaDeviceGuard dev_guard(ctx_.device);

  const int V = pack_.config.vocab_size;
  const size_t n = inputs.size();
  std::vector<int> slot_ids(n);
  std::vector<int32_t> in_toks(n);
  for (size_t i = 0; i < n; ++i) {
    const int sid = inputs[i].slot;
    if (sid < 0 || static_cast<size_t>(sid) >= batch_slots_.size()) {
      throw std::invalid_argument("DeepSeekGpuBackend::step_slots: slot out of range");
    }
    const auto& bs = batch_slots_[static_cast<size_t>(sid)];
    if (!bs.in_use || !bs.prefill_done) {
      throw std::logic_error("DeepSeekGpuBackend::step_slots: slot is not active in decode phase");
    }
    slot_ids[i] = sid;
    in_toks[i] = inputs[i].token;
  }

  std::vector<float> logits_bv;
  run_batched_decode_step(slot_ids, in_toks, &logits_bv);

  for (size_t i = 0; i < n; ++i) {
    auto& bs = batch_slots_[static_cast<size_t>(slot_ids[i])];
    const std::span<const float> row_logits(
        logits_bv.data() + i * static_cast<size_t>(V), static_cast<size_t>(V));
    const int32_t forced_t =
        (!bs.sampling.forced.empty() && bs.generated_steps < static_cast<int>(bs.sampling.forced.size()))
            ? bs.sampling.forced[static_cast<size_t>(bs.generated_steps)]
            : -1;
    const int32_t chosen = sample_token_id(row_logits, bs.sampling, bs.rng, forced_t);
    if (bs.sampling.logit_masker != nullptr && bs.sampling.logit_masker->is_active()) {
      bs.sampling.logit_masker->advance(chosen);
    }
    out_tokens[i] = chosen;
    ++bs.generated_steps;
    ++bs.pos;
  }
}

void DeepSeekGpuBackend::release_slot(int slot) {
  std::lock_guard<std::mutex> lock(exec_mu_);
  if (slot < 0 || static_cast<size_t>(slot) >= batch_slots_.size()) return;
  batch_slots_[static_cast<size_t>(slot)].reset_meta();
}

void DeepSeekGpuBackend::reset_session() {
  std::lock_guard<std::mutex> lock(exec_mu_);
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  for (size_t s = 0; s < sessions_.size(); ++s) {
    if (sessions_[s]) sessions_[s]->reset();
    batch_slots_[s].reset_meta();
  }
  parked_cache_.clear();
}

std::unique_ptr<ingine::model::BackendSession> DeepSeekGpuBackend::create_session() {
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  return std::make_unique<DeepSeekGpuSession>(
      state_identity_, pack_.config, gpu_cfg_.max_ctx, ctx_.stream, gpu_cfg_.thermal, cold_payload_tier_);
}

ingine::model::BackendSession* DeepSeekGpuBackend::acquire_session(int slot) {
  if (slot < 0 || static_cast<size_t>(slot) >= sessions_.size()) {
    throw std::out_of_range("DeepSeekGpuBackend::acquire_session slot out of range");
  }
  std::lock_guard<std::mutex> lock(exec_mu_);
  if (session_in_use_[static_cast<size_t>(slot)]) return nullptr;
  session_in_use_[static_cast<size_t>(slot)] = true;
  return sessions_[static_cast<size_t>(slot)].get();
}

void DeepSeekGpuBackend::release_session(int slot) {
  std::lock_guard<std::mutex> lock(exec_mu_);
  if (slot < 0 || static_cast<size_t>(slot) >= sessions_.size()) return;
  session_in_use_[static_cast<size_t>(slot)] = false;
}

std::size_t DeepSeekGpuBackend::save_session_checkpoint(int slot) {
  std::lock_guard<std::mutex> lock(exec_mu_);
  if (slot < 0 || static_cast<size_t>(slot) >= sessions_.size() || !sessions_[static_cast<size_t>(slot)]) return 0;
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  const std::size_t len = sessions_[static_cast<size_t>(slot)]->save_checkpoint();
  telemetry_.prefix_checkpoint_bytes = std::max(telemetry_.prefix_checkpoint_bytes,
                                                sessions_[static_cast<size_t>(slot)]->latest_checkpoint_bytes());
  return len;
}

DeepSeekThermalStats DeepSeekGpuBackend::thermal_stats() const {
  std::lock_guard<std::mutex> lock(exec_mu_);
  DeepSeekThermalStats s;
  s.compactions = thermal_compactions_;
  s.pages_parked = thermal_pages_parked_;
  s.pages_rehydrated = thermal_pages_rehydrated_;
  s.active_compressed_slots_peak = active_comp_slots_peak_;
  s.last_indexer_comp_vis = last_indexer_comp_vis_;
  s.last_indexer_comp_len = last_indexer_comp_len_;
  for (const auto& sess : sessions_) {
    if (!sess) continue;
    for (const auto& lk : sess->layer_kv_) {
      s.live_rehydrated_groups =
          std::max<uint64_t>(s.live_rehydrated_groups, static_cast<uint64_t>(std::max(0, lk.comp_rehydrated_groups)));
    }
  }
  if (cold_tier_state_) {
    s.vram_cold_bytes = cold_tier_state_->live_vram_bytes.load(std::memory_order_relaxed);
    s.host_cold_bytes = cold_tier_state_->live_host_bytes.load(std::memory_order_relaxed);
    s.nvme_spill_bytes = cold_tier_state_->live_nvme_bytes.load(std::memory_order_relaxed);
    s.nvme_spill_cursor_bytes = cold_tier_state_->nvme_cursor.load(std::memory_order_relaxed);
    s.vram_uploads = cold_tier_state_->vram_uploads.load(std::memory_order_relaxed);
    s.vram_downloads = cold_tier_state_->vram_downloads.load(std::memory_order_relaxed);
    s.nvme_writes = cold_tier_state_->nvme_writes.load(std::memory_order_relaxed);
    s.nvme_reads = cold_tier_state_->nvme_reads.load(std::memory_order_relaxed);
    s.host_fallbacks = cold_tier_state_->host_fallbacks.load(std::memory_order_relaxed);
  }
  return s;
}

DeepSeekTcGemmStats DeepSeekGpuBackend::tc_gemm_stats() const {
  std::lock_guard<std::mutex> lock(exec_mu_);
  return tc_gemm_.stats();
}

void DeepSeekGpuBackend::reset_tc_gemm_stats() {
  std::lock_guard<std::mutex> lock(exec_mu_);
  tc_gemm_.reset_stats();
}

void DeepSeekGpuBackend::evaluate_teacher_forced(
    std::span<const std::int32_t> token_ids,
    std::span<const int> capture_positions,
    bool use_prefix_cache,
    const ingine::model::LogitCallback& on_logits,
    std::span<const std::uint8_t> token_mask) {
  ingine::model::BackendRequest req;
  req.prompt.ids = token_ids;
  req.token_mask = token_mask;
  req.use_prefix_cache = use_prefix_cache;
  evaluate_teacher_forced(req, capture_positions, on_logits);
}

void DeepSeekGpuBackend::evaluate_teacher_forced(
    const ingine::model::BackendRequest& req,
    std::span<const int> capture_positions,
    const ingine::model::LogitCallback& on_logits) {
  std::lock_guard<std::mutex> lock(exec_mu_);
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  if (req.prompt.ids.empty()) throw std::invalid_argument("evaluate_teacher_forced: empty token_ids");
  validate_prompt_or_throw(req.prompt, /*max_new_tokens=*/1, ingine::model::Sampling{}, req.token_mask);

  const int T = static_cast<int>(req.prompt.ids.size());
  std::vector<int> caps(capture_positions.begin(), capture_positions.end());
  std::sort(caps.begin(), caps.end());
  caps.erase(std::unique(caps.begin(), caps.end()), caps.end());
  for (int cp : caps) {
    if (cp < 0 || cp >= T) throw std::out_of_range("evaluate_teacher_forced: capture_position out of range");
  }

  const bool effective_prefix_cache =
      options_.prefix_cache && req.use_prefix_cache && !req.prompt.bypass_prefix_cache;
  ingine::model::BackendStateIdentity req_identity = state_identity_;
  if (!req.cache_namespace.empty()) {
    req_identity.cache_namespace = req.cache_namespace;
  } else if (!req.prompt.cache_namespace.empty()) {
    req_identity.cache_namespace = req.prompt.cache_namespace;
  }

  std::size_t reused = 0;
  bool restored_ck = false;
  if (effective_prefix_cache) {
    const int min_cap = caps.empty() ? T : caps.front();
    std::vector<std::uint8_t> default_mask;
    std::span<const std::uint8_t> eff_mask = req.token_mask;
    if (eff_mask.empty()) {
      default_mask.assign(req.prompt.ids.size(), 1U);
      eff_mask = default_mask;
    }
    ingine::model::SessionLookupQuery q{req_identity, req.prompt.ids, eff_mask, req.prompt.images, true};
    auto res = ingine::model::lookup_session_prefix(*sessions_[0], q);
    if (res.hit && res.reused_tokens > 0) {
      std::size_t target = std::min<std::size_t>(res.reused_tokens, static_cast<std::size_t>(min_cap));
      target = sessions_[0]->restorable_prefix_len(target);
      if (target > 0 && sessions_[0]->try_restore_prefix(target)) {
        reused = target;
        restored_ck = true;
      } else {
        sessions_[0]->reset();
        sessions_[0]->set_cache_namespace(req_identity.cache_namespace);
      }
    } else {
      sessions_[0]->reset();
      sessions_[0]->set_cache_namespace(req_identity.cache_namespace);
    }
  } else {
    sessions_[0]->reset();
    sessions_[0]->set_cache_namespace(req_identity.cache_namespace);
  }
  last_eval_restored_checkpoint_ = restored_ck;
  last_eval_reused_tokens_ = reused;

  const int chunk_cap = gpu_cfg_.prefill_chunk;
  int pos = static_cast<int>(reused);
  const auto t0 = std::chrono::steady_clock::now();
  while (pos < T) {
    const int len = std::min(chunk_cap, T - pos);
    std::vector<int> local_caps;
    for (int cp : caps) {
      if (cp >= pos && cp < pos + len) local_caps.push_back(cp - pos);
    }
    const auto tok_sp = req.prompt.ids.subspan(static_cast<size_t>(pos), static_cast<size_t>(len));
    const auto mask_sp = req.token_mask.empty()
                             ? std::span<const uint8_t>{}
                             : req.token_mask.subspan(static_cast<size_t>(pos), static_cast<size_t>(len));
    run_chunk_forward(
        *sessions_[0], tok_sp, mask_sp, pos,
        /*compute_last_logits_only=*/false, local_caps,
        [&](int local_t, std::span<const float> logits) {
          if (on_logits) {
            on_logits(ingine::model::LogitStep{pos + local_t, logits});
          }
        });
    pos += len;
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const int processed = T - static_cast<int>(reused);
  if (sec > 0.0 && processed > 0) {
    telemetry_.prefill_tok_s = static_cast<double>(processed) / sec;
  }
  update_peak_vram_and_rss();
}

ingine::model::GenerateStats DeepSeekGpuBackend::generate(
    std::span<const std::int32_t> prompt,
    int max_new_tokens,
    const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids,
    const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  ingine::model::Prompt p;
  p.ids = prompt;
  return generate(p, max_new_tokens, sampling, stop_ids, on_tokens, {});
}

ingine::model::GenerateStats DeepSeekGpuBackend::generate(
    const ingine::model::Prompt& prompt,
    int max_new_tokens,
    const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids,
    const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  return generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, {});
}

ingine::model::GenerateStats DeepSeekGpuBackend::generate(
    const ingine::model::Prompt& prompt,
    int max_new_tokens,
    const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids,
    const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
    const ingine::model::PrefillCallback& on_prefill) {
  ingine::model::BackendRequest req;
  req.prompt = prompt;
  req.use_prefix_cache = options_.prefix_cache && !prompt.bypass_prefix_cache;
  req.cache_namespace = prompt.cache_namespace;
  return generate_request(req, max_new_tokens, sampling, stop_ids, on_tokens, on_prefill);
}

ingine::model::GenerateStats DeepSeekGpuBackend::generate_request(
    const ingine::model::BackendRequest& req,
    int max_new_tokens,
    const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids,
    const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
    const ingine::model::PrefillCallback& on_prefill) {
  std::lock_guard<std::mutex> lock(exec_mu_);
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  struct PleBypassGuard {
    bool& flag;
    bool prev;
    explicit PleBypassGuard(bool& f, bool next) : flag(f), prev(f) { flag = next; }
    ~PleBypassGuard() { flag = prev; }
  } ple_bypass_guard(bypass_ple_overlay_, sampling.disable_ple_overlay);
  validate_prompt_or_throw(req.prompt, max_new_tokens, sampling, req.token_mask);

  const int n_prompt = static_cast<int>(req.prompt.ids.size());
  ingine::model::GenerateStats stats;
  stats.prompt_tokens = n_prompt;

  const auto req_start = std::chrono::steady_clock::now();
  const bool has_loaded_overlay = host_store_.has_engram_table() && host_store_.engram_overlay_status().active;
  const bool effective_prefix_cache =
      options_.prefix_cache && req.use_prefix_cache && !req.prompt.bypass_prefix_cache &&
      !(sampling.disable_ple_overlay && has_loaded_overlay);
  ingine::model::BackendStateIdentity req_identity = state_identity_;
  if (!req.cache_namespace.empty()) {
    req_identity.cache_namespace = req.cache_namespace;
  } else if (!req.prompt.cache_namespace.empty()) {
    req_identity.cache_namespace = req.prompt.cache_namespace;
  }

  std::vector<std::uint8_t> default_mask;
  std::span<const std::uint8_t> eff_mask = req.token_mask;
  if (eff_mask.empty()) {
    default_mask.assign(req.prompt.ids.size(), 1U);
    eff_mask = default_mask;
  }

  std::size_t reused = 0;
  if (effective_prefix_cache && n_prompt > 0) {
    const std::size_t max_reusable = static_cast<std::size_t>(n_prompt - 1);
    ingine::model::SessionLookupQuery q{req_identity, req.prompt.ids, eff_mask, req.prompt.images, true};
    const auto live_probe = ingine::model::lookup_session_prefix(*sessions_[0], q);
    std::size_t live_reusable = 0;
    if (live_probe.hit && live_probe.reused_tokens > 0) {
      live_reusable = (live_probe.reused_tokens == static_cast<std::size_t>(n_prompt))
                          ? sessions_[0]->restorable_prefix_len(max_reusable)
                          : live_probe.reused_tokens;
    }
    const DeepSeekParkedEntry* parked_hit =
        req.prompt.images.empty()
            ? parked_cache_.find_longest_prefix(req_identity, req.prompt.ids, eff_mask, max_reusable)
            : nullptr;
    const std::size_t parked_len = parked_hit ? parked_hit->tokens.size() : 0ULL;

    if (parked_hit && parked_len > live_reusable) {
      const auto res_t0 = std::chrono::steady_clock::now();
      std::size_t h2d_bytes = 0;
      if (sessions_[0]->restore_parked_snapshot(*parked_hit, &h2d_bytes)) {
        parked_cache_.record_h2d_restore(h2d_bytes);
        reused = parked_len;
        stats.reuse = ingine::model::Reuse::HostParked;
        stats.restore_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - res_t0).count();
      } else {
        sessions_[0]->reset();
        sessions_[0]->set_cache_namespace(req_identity.cache_namespace);
      }
    } else if (live_reusable > 0) {
      if (live_probe.reused_tokens == static_cast<std::size_t>(n_prompt)) {
        if (sessions_[0]->try_restore_prefix(live_reusable)) {
          reused = live_reusable;
          stats.reuse = ingine::model::Reuse::Checkpoint;
        } else {
          sessions_[0]->reset();
          sessions_[0]->set_cache_namespace(req_identity.cache_namespace);
        }
      } else {
        const auto res = ingine::model::restore_session_prefix(*sessions_[0], q);
        if (res.hit && res.reused_tokens > 0) {
          reused = res.reused_tokens;
          stats.reuse = res.reuse;
        } else {
          sessions_[0]->reset();
          sessions_[0]->set_cache_namespace(req_identity.cache_namespace);
        }
      }
    } else {
      sessions_[0]->reset();
      sessions_[0]->set_cache_namespace(req_identity.cache_namespace);
    }
  } else {
    sessions_[0]->reset();
    sessions_[0]->set_cache_namespace(req_identity.cache_namespace);
  }
  stats.reused_tokens = static_cast<int>(reused);

  std::mt19937_64 rng(sampling.seed.value_or(0x44533431ULL));
  int32_t next_tok = 0;
  const int chunk_cap = gpu_cfg_.prefill_chunk;
  int pos = static_cast<int>(reused);

  // Persistent multi-session host-RAM parking (bounded by park_host_mb, q_tail=24 pre-tail boundary).
  const bool allow_park = effective_prefix_cache && !gpu_cfg_.thermal.enabled &&
                          parked_cache_.budget_bytes() > 0 &&
                          req.prompt.images.empty() && req_identity.is_reusable_with(req_identity);
  const int root_target =
      (allow_park && req.prompt.root_prefix_tokens > static_cast<int>(reused) &&
       req.prompt.root_prefix_tokens < n_prompt)
          ? req.prompt.root_prefix_tokens
          : 0;
  const int raw_park_target =
      allow_park ? compute_deepseek_park_target(n_prompt, chunk_cap, options_.elastic_q_tail_tokens,
                                                std::getenv("INGINE_ELASTIC_Q_TAIL"))
                 : 0;
  const int park_target =
      (allow_park && raw_park_target > static_cast<int>(reused) && raw_park_target < n_prompt)
          ? raw_park_target
          : 0;

  const auto pf_t0 = std::chrono::steady_clock::now();
  while (pos < n_prompt) {
    int len = std::min(chunk_cap, n_prompt - pos);
    if (root_target > pos && pos + len > root_target) len = root_target - pos;
    if (park_target > pos && pos + len > park_target) len = park_target - pos;
    const bool is_last_chunk = (pos + len == n_prompt);
    const auto tok_sp = req.prompt.ids.subspan(static_cast<size_t>(pos), static_cast<size_t>(len));
    const auto mask_sp = req.token_mask.empty()
                             ? std::span<const uint8_t>{}
                             : req.token_mask.subspan(static_cast<size_t>(pos), static_cast<size_t>(len));
    const bool fast_greedy = is_last_chunk && sampling.temperature <= 0.0f &&
                             sampling.banned_tokens.empty() && sampling.forced.empty() &&
                             !sampling.capture_first_logits &&
                             !sampling.logprobs && sampling.logit_masker == nullptr;
    if (fast_greedy) {
      run_chunk_forward(
          *sessions_[0], tok_sp, mask_sp, pos,
          /*compute_last_logits_only=*/true, {}, {},
          /*allow_thermal_rehydrate=*/is_last_chunk);
      CUDA_CHECK(launch_argmax_f32(static_cast<const float*>(ws_.logits_f32.p),
                                   pack_.config.vocab_size,
                                   static_cast<int32_t*>(ws_.argmax_i32.p), ctx_.stream));
      CUDA_CHECK(cudaMemcpyAsync(&next_tok, ws_.argmax_i32.p, sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, ctx_.stream));
      CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));
    } else {
      const int32_t forced0 = sampling.forced.empty() ? -1 : sampling.forced[0];
      run_chunk_forward(
          *sessions_[0], tok_sp, mask_sp, pos,
          /*compute_last_logits_only=*/is_last_chunk, {},
          [&](int /*local_t*/, std::span<const float> logits) {
            if (is_last_chunk && sampling.capture_first_logits) {
              stats.first_step_logits.assign(logits.begin(), logits.end());
            }
            next_tok = sample_token_id(logits, sampling, rng, forced0);
          },
          /*allow_thermal_rehydrate=*/is_last_chunk);
    }
    pos += len;
    if (allow_park && root_target > 0 && pos == root_target) {
      parked_cache_.insert(sessions_[0]->capture_parked_snapshot(req_identity, /*is_root_prefix=*/true));
    }
    if (allow_park && park_target > 0 && pos == park_target && park_target != root_target) {
      parked_cache_.insert(sessions_[0]->capture_parked_snapshot(req_identity, /*is_root_prefix=*/false));
    }
  }
  stats.elastic_parked_ram_bytes = parked_cache_.used_bytes();
  stats.prefill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - pf_t0).count();
  const int prefilled = n_prompt - static_cast<int>(reused);
  if (stats.prefill_seconds > 0.0 && prefilled > 0) {
    telemetry_.prefill_tok_s = static_cast<double>(prefilled) / stats.prefill_seconds;
  }

  int limit = max_new_tokens;
  if (!sampling.forced.empty()) limit = std::min(limit, static_cast<int>(sampling.forced.size()));

  ingine::model::StopChannelTracker stop_tracker(sampling.stop_channel);
  stop_tracker.prime(req.prompt.ids);
  ingine::model::LoopDetectorConfig loop_cfg = sampling.loop_guard;
  loop_cfg.backend_supports_ban = true;
  loop_cfg.backend_supports_rollback = false;
  ingine::model::ExactTokenLoopDetector loop_det(loop_cfg);
  ingine::model::Sampling step_sampling = sampling;
  std::optional<std::int32_t> pending_ban;

  const auto dec_t0 = std::chrono::steady_clock::now();
  if (on_prefill) on_prefill(stats);

  auto check_loop = [&](int32_t tok) -> bool {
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

  ingine::model::NgramDraftConfig nd_cfg = options_.ngram_draft;
  if (sampling.ngram_draft_policy.has_value()) {
    nd_cfg.policy = *sampling.ngram_draft_policy;
  }
  const bool use_ngram_draft = nd_cfg.enabled() && !sampling.disable_ngram_draft &&
                               sampling.logit_masker == nullptr &&
                               chunk_cap >= (1 + ingine::model::kNgramDraftMaxGamma);
  ingine::model::SuffixNgramDrafter drafter(use_ngram_draft ? nd_cfg : ingine::model::NgramDraftConfig{});
  if (use_ngram_draft) {
    drafter.prime(req.prompt.ids);
  }

  std::array<int32_t, ingine::model::kNgramDraftMaxGamma> draft_buf{};
  std::vector<int32_t> verify_in;
  std::vector<uint8_t> verify_mask;
  std::vector<int> local_caps;
  std::vector<float> verify_logits;
  const int V = pack_.config.vocab_size;

  int step = 0;
  bool have_anchor = false;
  int32_t anchor_tok = 0;

  while (step < limit) {
    if (!have_anchor) {
      anchor_tok = next_tok;
      if (sampling.logit_masker != nullptr && sampling.logit_masker->is_active()) {
        sampling.logit_masker->advance(anchor_tok);
      }
      ++step;
      stats.generated_tokens = step;
      if (step == 1) {
        telemetry_.ttft_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_start).count();
      }
      const int32_t one[1] = {anchor_tok};
      const bool keep_going = on_tokens ? on_tokens(one) : true;
      const bool is_stop = stop_tracker.should_stop(anchor_tok, stop_ids) || check_loop(anchor_tok);
      if (step >= limit || is_stop || !keep_going) break;
      if (pos >= max_model_len()) break;
      if (use_ngram_draft) drafter.append(anchor_tok);
      have_anchor = true;
    }

    const int remaining = limit - step;
    const int ctx_room = max_model_len() - pos;
    int k = 0;
    const bool thermal_compacted = sessions_[0]->has_compacted_or_rehydrated_kv_locked();
    if (use_ngram_draft && !pending_ban.has_value() && !thermal_compacted && remaining >= 2 && ctx_room >= 2) {
      const int max_k = std::min({remaining - 1, ctx_room - 1, ingine::model::kNgramDraftMaxGamma});
      k = drafter.propose(max_k, draft_buf, /*active_concurrency=*/1);
    }

    if (k <= 0) {
      // Zero-throwaway miss bypass: standard 1-token decode.
      const std::array<int32_t, 1> in_arr = {anchor_tok};
      const std::array<uint8_t, 1> m_arr = {1U};
      const bool fast_greedy = sampling.temperature <= 0.0f && sampling.banned_tokens.empty() &&
                               sampling.forced.empty() && !sampling.logprobs && sampling.logit_masker == nullptr &&
                               !pending_ban.has_value();
      if (fast_greedy) {
        run_chunk_forward(
            *sessions_[0], in_arr, m_arr, pos,
            /*compute_last_logits_only=*/true, {}, {});
        CUDA_CHECK(launch_argmax_f32(static_cast<const float*>(ws_.logits_f32.p),
                                     V,
                                     static_cast<int32_t*>(ws_.argmax_i32.p), ctx_.stream));
        CUDA_CHECK(cudaMemcpyAsync(&next_tok, ws_.argmax_i32.p, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, ctx_.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));
      } else {
        const int32_t forced_t =
            (!sampling.forced.empty() && static_cast<size_t>(step) < sampling.forced.size())
                ? sampling.forced[static_cast<size_t>(step)]
                : -1;
        run_chunk_forward(
            *sessions_[0], in_arr, m_arr, pos,
            /*compute_last_logits_only=*/true, {},
            [&](int /*local_t*/, std::span<const float> logits) {
              if (forced_t < 0 && pending_ban.has_value()) {
                step_sampling.banned_tokens.push_back(*pending_ban);
                next_tok = sample_token_id(logits, step_sampling, rng, forced_t);
                step_sampling.banned_tokens.pop_back();
                pending_ban.reset();
              } else {
                next_tok = sample_token_id(logits, sampling, rng, forced_t);
                pending_ban.reset();
              }
            });
      }
      ++pos;
      have_anchor = false;
      continue;
    }

    // Lossless W = 1 + k verification with checkpoint rollback on partial accept.
    const int pos_before = pos;
    (void)sessions_[0]->save_checkpoint();
    const int W = 1 + k;
    verify_in.resize(static_cast<size_t>(W));
    verify_in[0] = anchor_tok;
    for (int j = 0; j < k; ++j) verify_in[static_cast<size_t>(1 + j)] = draft_buf[static_cast<size_t>(j)];
    verify_mask.assign(static_cast<size_t>(W), 1U);
    local_caps.resize(static_cast<size_t>(W));
    for (int j = 0; j < W; ++j) local_caps[static_cast<size_t>(j)] = j;

    verify_logits.assign(static_cast<size_t>(W) * static_cast<size_t>(V), 0.0f);
    run_chunk_forward(
        *sessions_[0], verify_in, verify_mask, pos_before,
        /*compute_last_logits_only=*/false, local_caps,
        [&](int local_t, std::span<const float> logits) {
          if (local_t >= 0 && local_t < W) {
            std::memcpy(verify_logits.data() + static_cast<size_t>(local_t) * static_cast<size_t>(V),
                        logits.data(), static_cast<size_t>(V) * sizeof(float));
          }
        });
    pos = pos_before + W;

    ingine::model::NgramVerifySampling vsamp;
    vsamp.temperature = sampling.temperature;
    vsamp.top_p = sampling.top_p;
    vsamp.top_k = sampling.top_k;
    vsamp.banned_tokens = sampling.banned_tokens;
    vsamp.want_logprobs = sampling.logprobs && static_cast<bool>(sampling.on_logprob);
    vsamp.top_logprobs = sampling.top_logprobs;
    if (!sampling.forced.empty() && static_cast<size_t>(step) < sampling.forced.size()) {
      vsamp.forced_remaining = sampling.forced.subspan(static_cast<size_t>(step));
    }

    const ingine::model::NgramVerifyResult vres = ingine::model::verify_ngram_drafts(
        std::span<const int32_t>(draft_buf.data(), static_cast<size_t>(k)), verify_logits, V, vsamp, rng);

    drafter.record_verification(k, vres.accepted);
    stats.spec_rounds += 1;
    stats.spec_accepted += vres.accepted;

    std::array<int32_t, ingine::model::kNgramDraftMaxGamma + 1> emit_buf{};
    int take = 0;
    bool stopped = false;
    for (int j = 0; j < vres.count && step < limit; ++j) {
      const int32_t tok = vres.emitted[static_cast<size_t>(j)];
      if (vsamp.want_logprobs) sampling.on_logprob(vres.logprobs[static_cast<size_t>(j)]);
      emit_buf[static_cast<size_t>(take++)] = tok;
      ++step;
      if (stop_tracker.should_stop(tok, stop_ids) || check_loop(tok)) {
        stopped = true;
        break;
      }
    }
    stats.generated_tokens = step;
    const bool keep_going =
        (take > 0 && on_tokens)
            ? on_tokens(std::span<const int32_t>(emit_buf.data(), static_cast<size_t>(take)))
            : true;
    const int post_commit_pos = pos_before + 1 + vres.accepted;
    if (!keep_going || stopped || step >= limit || post_commit_pos >= max_model_len()) {
      if (!vres.all_accepted || take < vres.count) {
        sessions_[0]->truncate(static_cast<size_t>(pos_before));
        pos = pos_before;
      }
      break;
    }

    for (int j = 0; j < take; ++j) drafter.append(emit_buf[static_cast<size_t>(j)]);

    if (vres.all_accepted) {
      anchor_tok = emit_buf[static_cast<size_t>(take - 1)];
      have_anchor = true;
    } else {
      sessions_[0]->truncate(static_cast<size_t>(pos_before));
      pos = pos_before;
      const int commit_len = 1 + vres.accepted + 1;
      verify_in.resize(static_cast<size_t>(commit_len));
      verify_in[0] = anchor_tok;
      for (int j = 0; j < vres.accepted; ++j) {
        verify_in[static_cast<size_t>(1 + j)] = draft_buf[static_cast<size_t>(j)];
      }
      verify_in[static_cast<size_t>(1 + vres.accepted)] = emit_buf[static_cast<size_t>(take - 1)];
      verify_mask.assign(static_cast<size_t>(commit_len), 1U);
      const int32_t forced_t =
          (!sampling.forced.empty() && static_cast<size_t>(step) < sampling.forced.size())
              ? sampling.forced[static_cast<size_t>(step)]
              : -1;
      run_chunk_forward(
          *sessions_[0], verify_in, verify_mask, pos_before,
          /*compute_last_logits_only=*/true, {},
          [&](int /*local_t*/, std::span<const float> logits) {
            if (forced_t < 0 && pending_ban.has_value()) {
              step_sampling.banned_tokens.push_back(*pending_ban);
              next_tok = sample_token_id(logits, step_sampling, rng, forced_t);
              step_sampling.banned_tokens.pop_back();
              pending_ban.reset();
            } else {
              next_tok = sample_token_id(logits, sampling, rng, forced_t);
              pending_ban.reset();
            }
          });
      pos = pos_before + commit_len;
      have_anchor = false;
    }
  }
  if (use_ngram_draft) {
    stats.ngram_draft = drafter.telemetry();
  }

  stats.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - dec_t0).count();
  if (stats.decode_seconds > 0.0 && stats.generated_tokens > 0) {
    telemetry_.decode_tok_s = static_cast<double>(stats.generated_tokens) / stats.decode_seconds;
  }
  update_peak_vram_and_rss();
  return stats;
}

bool DeepSeekGpuBackend::last_eval_restored_checkpoint() const noexcept {
  std::lock_guard<std::mutex> lock(exec_mu_);
  return last_eval_restored_checkpoint_;
}

std::size_t DeepSeekGpuBackend::last_eval_reused_tokens() const noexcept {
  std::lock_guard<std::mutex> lock(exec_mu_);
  return last_eval_reused_tokens_;
}

DeepSeekPhase2Telemetry DeepSeekGpuBackend::telemetry() const {
  std::lock_guard<std::mutex> lock(exec_mu_);
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  harvest_dma_timers(/*wait_all=*/true);
  auto out = telemetry_;
  out.engram_mmap_rss_bytes = host_store_.engram_mmap_rss_bytes();
  return out;
}

void DeepSeekGpuBackend::reset_telemetry() {
  std::lock_guard<std::mutex> lock(exec_mu_);
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  harvest_dma_timers(/*wait_all=*/true);
  csa_kept_tokens_sum_ = 0;
  csa_kept_tokens_samples_ = 0;
  telemetry_ = DeepSeekPhase2Telemetry{};
  telemetry_.shard_digests_verified = pack_.shard_digests_verified;
}

ingine::model::PrefixCacheStats DeepSeekGpuBackend::cache_stats() const {
  std::lock_guard<std::mutex> lock(exec_mu_);
  return parked_cache_.stats();
}

ingine::model::ResidencyReport DeepSeekGpuBackend::residency_report() const {
  std::lock_guard<std::mutex> lock(exec_mu_);
  const auto& p = host_store_.plan();
  ingine::model::ResidencyReport r;
  r.weights_device_bytes = dense_vram_bytes_ + lru_slab_.total_bytes();
  uint64_t state_b = 0;
  for (const auto& s : sessions_) {
    if (s) state_b += s->state_bytes();
  }
  const uint64_t cold_vram = cold_tier_state_ ? cold_tier_state_->live_vram_bytes.load(std::memory_order_relaxed) : 0ULL;
  const uint64_t cold_host = cold_tier_state_ ? cold_tier_state_->live_host_bytes.load(std::memory_order_relaxed) : 0ULL;
  r.state_device_bytes = state_b + cold_vram;
  r.cache_device_bytes = lru_slab_.total_bytes() + cold_vram;
  r.device_bytes = r.weights_device_bytes + r.state_device_bytes;
  r.host_ram_bytes = host_region_.size() + parked_cache_.used_bytes() + cold_host;
  r.mmap_bytes = p.nvme_engram_bytes + p.nvme_routed_bytes;
  r.process_rss_bytes = ingine::process_rss_bytes();
  return r;
}

ingine::model::AdmissionEstimate DeepSeekGpuBackend::admission_estimate(int max_ctx, int max_batch) const {
  return make_deepseek_admission_estimate(pack_, profile_, max_ctx, max_batch, kDeepSeekGpuMaxSupportedBatch);
}

void DeepSeekGpuBackend::invalidate_prefix_caches_locked() {
  ScopedCudaDeviceGuard dev_guard(ctx_.device);
  for (size_t s = 0; s < sessions_.size(); ++s) {
    if (sessions_[s]) sessions_[s]->reset();
    batch_slots_[s].reset_meta();
  }
  parked_cache_.clear();
  prefix_cache_invalidations_.fetch_add(1u, std::memory_order_relaxed);
}

bool DeepSeekGpuBackend::supports_ple_overlay() const {
  return ngram_policy_ != ingine::ngram::PolicyMode::ForceOff && host_store_.has_engram_table();
}

ingine::model::PleOverlayStatus DeepSeekGpuBackend::ple_overlay_status() const {
  auto st = host_store_.engram_overlay_status(prefix_cache_invalidations_.load(std::memory_order_relaxed));
  if (ngram_policy_ == ingine::ngram::PolicyMode::ForceOff) {
    st.supported = false;
  }
  return st;
}

ingine::model::PleOverlayStatus DeepSeekGpuBackend::install_ple_overlay_json(std::string_view json_body) {
  if (!supports_ple_overlay()) {
    throw std::invalid_argument("ple_overlay: disabled or no Engram table in DeepSeek checkpoint");
  }
  std::lock_guard<std::mutex> lock(exec_mu_);
  (void)host_store_.install_engram_overlay_json(json_body);
  invalidate_prefix_caches_locked();
  return ple_overlay_status();
}

ingine::model::PleOverlayStatus DeepSeekGpuBackend::install_ple_overlay_binary(std::span<const std::uint8_t> bytes) {
  if (!supports_ple_overlay()) {
    throw std::invalid_argument("ple_overlay: disabled or no Engram table in DeepSeek checkpoint");
  }
  std::lock_guard<std::mutex> lock(exec_mu_);
  (void)host_store_.install_engram_overlay_binary(bytes);
  invalidate_prefix_caches_locked();
  return ple_overlay_status();
}

std::optional<std::vector<std::uint8_t>> DeepSeekGpuBackend::export_ple_overlay_binary() const {
  if (!supports_ple_overlay()) {
    throw std::invalid_argument("ple_overlay: disabled or no Engram table in DeepSeek checkpoint");
  }
  return host_store_.export_engram_overlay_binary();
}

ingine::model::PleOverlayStatus DeepSeekGpuBackend::clear_ple_overlay() {
  if (!supports_ple_overlay()) {
    throw std::invalid_argument("ple_overlay: disabled or no Engram table in DeepSeek checkpoint");
  }
  std::lock_guard<std::mutex> lock(exec_mu_);
  (void)host_store_.clear_engram_overlay();
  invalidate_prefix_caches_locked();
  return ple_overlay_status();
}

void DeepSeekGpuBackend::load_ple_overlay_file(const std::filesystem::path& path) {
  if (!supports_ple_overlay()) {
    throw std::invalid_argument("ple_overlay: disabled or no Engram table in DeepSeek checkpoint");
  }
  std::lock_guard<std::mutex> lock(exec_mu_);
  (void)host_store_.load_engram_overlay_file(path);
  invalidate_prefix_caches_locked();
}

ingine::ngram::NGramCapabilities DeepSeekGpuBackend::ngram_capabilities() const {
  return host_store_.engram_ngram_capabilities();
}

ingine::ngram::NGramTelemetry DeepSeekGpuBackend::ngram_telemetry() const {
  return host_store_.engram_ngram_telemetry(ngram_policy_, ngram_human_override_);
}

void register_deepseek_cuda_backend() {
  static std::once_flag once;
  std::call_once(once, []() {
    auto& reg = ingine::model::BackendRegistry::instance();
    if (reg.find(ingine::model::ModelFamily::DeepSeekV4).has_value()) return;
    reg.register_backend(ingine::model::BackendRegistration{
        ingine::model::ModelFamily::DeepSeekV4,
        "deepseek-v41-cuda",
        [](const ingine::model::RuntimeOptions& rt) -> std::unique_ptr<ingine::model::ModelBackend> {
          if (rt.device_ids.size() > 1) {
            throw std::invalid_argument(
                "deepseek-v41-cuda supports single-GPU 3-tier placement (--deep-devices / --devices with 1 device id)");
          }
          DeepSeekGpuRuntimeConfig gpu_cfg;
          gpu_cfg.device_id = rt.device_ids.empty() ? 0 : rt.device_ids[0];
          gpu_cfg.max_ctx = rt.max_ctx > 0 ? rt.max_ctx : 4096;
          gpu_cfg.prefill_chunk = rt.prefill_chunk > 0 ? std::min(rt.prefill_chunk, 1024) : 256;
          gpu_cfg.placement.vram_budget_bytes = rt.deep_vram_budget_bytes;
          gpu_cfg.placement.host_ram_budget_bytes = rt.deep_host_ram_budget_bytes;
          if (rt.deep_kv_reserve_bytes > 0) {
            gpu_cfg.placement.kv_workspace_reserve_bytes = rt.deep_kv_reserve_bytes;
          } else {
            gpu_cfg.placement.kv_workspace_reserve_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
          }
          if (rt.deep_lru_min_slots > 0) {
            gpu_cfg.placement.min_lru_slots = rt.deep_lru_min_slots;
          }
          if (rt.ple_cache_mb > 0) {
            gpu_cfg.placement.engram_cache_bytes = static_cast<uint64_t>(rt.ple_cache_mb) << 20;
          }
          gpu_cfg.placement.allow_routed_nvme_mmap = true;
          gpu_cfg.placement.allow_engram_nvme_mmap = true;
          gpu_cfg.require_verified_pack = !rt.deep_allow_unverified;

          // Wire ThermalKvMulti configuration from RuntimeOptions.
          gpu_cfg.thermal.enabled = !rt.strict_dense;
          gpu_cfg.thermal.vram_max_tokens = rt.elastic_vram_max_tokens;
          gpu_cfg.thermal.vram_target_tokens = rt.elastic_vram_target_tokens;
          gpu_cfg.thermal.nvme_spill_file = rt.elastic_nvme_spill_file;
          if (rt.elastic_ram_q4_cap_gib > 0 ||
              (rt.elastic_ram_q4_cap_gib == 0 && !rt.elastic_nvme_spill_file.empty())) {
            gpu_cfg.thermal.ram_q4_cap_bytes = static_cast<uint64_t>(rt.elastic_ram_q4_cap_gib) << 30;
          }
          if (rt.elastic_q_tail_tokens > 0) {
            gpu_cfg.thermal.q_tail_tokens = rt.elastic_q_tail_tokens;
          }
          if (rt.park_mb > 0) {
            gpu_cfg.thermal.vram_cold_budget_bytes = static_cast<uint64_t>(rt.park_mb) << 20;
          }
          if (rt.elastic_retrieval.rehydrate_top_k.has_value() && *rt.elastic_retrieval.rehydrate_top_k > 0) {
            gpu_cfg.thermal.rehydrate_top_k = *rt.elastic_retrieval.rehydrate_top_k;
          }

          if (rt.deep_pins_json.empty() && !rt.deep_allow_unverified) {
            throw std::invalid_argument(
                "deepseek-v41-cuda requires --deep-pins-json (pinned verification) or explicit --deep-allow-unverified");
          }

          const bool is_st = is_deepseek_safetensors_dir(rt.model_dir.string());
          GgufPack pack;
          std::string err;
          if (!rt.deep_pins_json.empty()) {
            ExpectedGgufPackPin pin;
            const std::string key = rt.deep_pin_key.empty() ? "primary" : rt.deep_pin_key;
            if (!load_expected_pack_pin_from_json(rt.deep_pins_json.string(), key, &pin, &err)) {
              throw std::runtime_error("deepseek-v41-cuda: failed to load pin JSON '" +
                                       rt.deep_pins_json.string() + "': " + err);
            }
            if (!load_deepseek_pack_auto(rt.model_dir.string(), &pin, /*allow_unverified=*/false, &pack, &err)) {
              throw std::runtime_error(std::string("deepseek-v41-cuda: ") +
                                       (is_st ? "Safetensors" : "GGUF") + " pack verification failed: " + err);
            }
          } else {
            if (!load_deepseek_pack_auto(rt.model_dir.string(), nullptr, /*allow_unverified=*/true, &pack, &err)) {
              throw std::runtime_error(std::string("deepseek-v41-cuda: ") +
                                       (is_st ? "Safetensors" : "GGUF") + " pack load failed: " + err);
            }
          }

          DeepSeekBackendProfileOptions profile;
          return std::make_unique<DeepSeekGpuBackend>(std::move(pack), rt, std::move(profile), gpu_cfg);
        },
    });
  });
}

}  // namespace ingine::model::deepseek
