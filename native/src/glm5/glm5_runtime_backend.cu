#include "glm5/glm5_runtime_backend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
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

}  // namespace

Glm5LiveSession::Glm5LiveSession(ingine::model::BackendStateIdentity identity, std::shared_ptr<const Glm5GgufSet> gguf,
                                 Glm5CudaRunner* runner_opt, std::size_t state_bytes, std::size_t max_checkpoints,
                                 int device_id, bool allow_unverified)
    : identity_(std::move(identity)),
      gguf_(std::move(gguf)),
      runner_(runner_opt),
      state_bytes_(state_bytes),
      max_checkpoints_(std::max<std::size_t>(1, max_checkpoints)),
      device_id_(runner_ != nullptr ? runner_->device_id() : device_id),
      allow_unverified_(allow_unverified) {
  if (!gguf_) {
    throw std::invalid_argument("Glm5LiveSession: non-null Glm5GgufSet is required");
  }
}

void Glm5LiveSession::ensure_backing_unchanged() const {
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
    runner_->reset();
  }
}

void Glm5LiveSession::reset_for_namespace(std::string cache_namespace) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  reset();
  identity_.cache_namespace = std::move(cache_namespace);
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
  Glm5StateCheckpoint ckpt = runner_->capture_checkpoint();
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
  const auto live = runner_->committed_tokens();
  committed_tokens_.assign(live.begin(), live.end());
}

std::size_t Glm5LiveSession::restorable_prefix_len(std::size_t max_prefix_len) const noexcept {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (allow_unverified_ || gguf_->is_mutated() || !gguf_->is_verified() || !gguf_->fast_stat_unchanged()) return 0;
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
  if (new_token_count == committed_tokens_.size() && runner_ != nullptr &&
      runner_->committed_tokens().size() == new_token_count) {
    last_restored_bytes_ = 0;
    last_restore_seconds_ = 0.0;
    return;
  }
  const auto it = checkpoints_.find(new_token_count);
  if (it == checkpoints_.end()) {
    throw std::logic_error("Glm5LiveSession::truncate: no saved checkpoint at requested prefix length");
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (runner_ != nullptr) {
    runner_->restore_checkpoint(it->second);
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
  if (prefix_len == committed_tokens_.size() && runner_ != nullptr &&
      runner_->committed_tokens().size() == prefix_len) {
    last_restored_bytes_ = 0;
    last_restore_seconds_ = 0.0;
    return true;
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
                                       const Glm5VerifiedCheckpoint& checkpoint,
                                       Glm5RuntimeBackendConfig backend_cfg)
    : gguf_(std::move(gguf)), cfg_(cfg), checkpoint_(checkpoint), bcfg_(std::move(backend_cfg)) {
  cfg_.validate();
  if (!bcfg_.model_id.empty()) {
    cfg_.model_name = bcfg_.model_id;
  }
  if (!gguf_ || gguf_->is_mutated()) {
    throw std::invalid_argument("Glm5RuntimeBackend: requires an open unmutated Glm5GgufSet");
  }
  if (bcfg_.max_ctx <= 0 || bcfg_.prefill_chunk <= 0) {
    throw std::invalid_argument("Glm5RuntimeBackend: max_ctx and prefill_chunk must be positive");
  }
  const Glm5CacheProfile cprof = build_cache_profile(bcfg_);
  if (bcfg_.allow_unverified) {
    // Explicit --deep-allow-unverified path: never forge PinnedVerified and keep prefix-cache strictly disabled.
    bcfg_.prefix_cache = false;
    Glm5VerifiedCheckpoint synth_ckpt;
    synth_ckpt.manifest_sha256.fill(0x01u);  // temporary placeholder strictly for profile layout; cleared below
    synth_ckpt.shard_count = static_cast<std::uint32_t>(std::max<std::size_t>(1, gguf_->shards().size()));
    synth_ckpt.source_format = "gguf";
    synth_ckpt.weight_backing = Glm5WeightBacking::DiskBackedOpenSet;
    synth_ckpt.verified = true;
    worker_profile_ = make_glm5_worker_profile(cfg_, synth_ckpt, cprof, bcfg_.kv_cache_mode, bcfg_.gear, 1, true);
    worker_profile_.capabilities.supports_prefix_cache = false;
    worker_profile_.state_identity.checkpoint.verification_level = ingine::model::VerificationLevel::Unverified;
    worker_profile_.state_identity.checkpoint.weight_manifest_verified = false;
    worker_profile_.state_identity.checkpoint.shard_digests_verified = false;
    worker_profile_.state_identity.checkpoint.shard_set_sha256.fill(0u);
    checkpoint_.verified = false;
    checkpoint_.manifest_sha256.fill(0u);
  } else {
    if (!gguf_->is_verified()) {
      throw std::invalid_argument("Glm5RuntimeBackend: requires an open verified unmutated Glm5GgufSet");
    }
    checkpoint_.validate();
    if (gguf_->shards().size() != checkpoint_.shard_count ||
        gguf_->verified_manifest_sha256() != checkpoint_.manifest_sha256) {
      throw std::invalid_argument("Glm5RuntimeBackend: checkpoint digest disagrees with open Glm5GgufSet");
    }
    worker_profile_ = make_glm5_worker_profile(cfg_, checkpoint_, cprof, bcfg_.kv_cache_mode, bcfg_.gear, 1, true);
  }

  Glm5RunnerConfig rcfg;
  rcfg.device_id = bcfg_.device_id;
  rcfg.max_ctx = bcfg_.max_ctx;
  rcfg.kv_storage = dsa_storage_from_kv_format(cprof.kv_format);
  rcfg.indexer_storage = dsa_storage_from_indexer_format(cprof.indexer_format);
  rcfg.use_quantized_weights = bcfg_.use_quantized_weights;
  rcfg.vram_budget_is_total = bcfg_.vram_budget_is_total;
  rcfg.kv_workspace_reserve_bytes = bcfg_.kv_workspace_reserve_bytes;
  rcfg.tier_config = bcfg_.tier_config;

  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  runner_ = std::make_unique<Glm5CudaRunner>(cfg_, *gguf_, std::move(rcfg));

  const auto est = estimate_residency(cfg_, bcfg_.max_ctx, glm5_dsa_storage_elem_bytes(rcfg.kv_storage),
                                      glm5_dsa_storage_elem_bytes(rcfg.indexer_storage));
  session_ = std::make_unique<Glm5LiveSession>(worker_profile_.state_identity, gguf_, runner_.get(),
                                               static_cast<std::size_t>(est.total_session_bytes),
                                               bcfg_.max_checkpoints_per_session, bcfg_.device_id,
                                               bcfg_.allow_unverified);
}

void Glm5RuntimeBackend::ensure_backing_unchanged() const {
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
}

void Glm5RuntimeBackend::reset_session() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  ensure_backing_unchanged();
  session_->reset();
}

std::unique_ptr<ingine::model::BackendSession> Glm5RuntimeBackend::create_session() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Glm5ScopedCudaDeviceGuard dev_guard(bcfg_.device_id);
  ensure_backing_unchanged();
  return std::make_unique<Glm5LiveSession>(worker_profile_.state_identity, gguf_, nullptr, session_->state_bytes(),
                                           bcfg_.max_checkpoints_per_session, bcfg_.device_id,
                                           bcfg_.allow_unverified);
}

ingine::model::BackendSession* Glm5RuntimeBackend::acquire_session(int slot) {
  if (slot != 0) return nullptr;
  return session_.get();
}

void Glm5RuntimeBackend::release_session(int /*slot*/) {}

std::int32_t Glm5RuntimeBackend::sample_next_token(std::span<const float> logits,
                                                   const ingine::model::Sampling& sampling,
                                                   std::mt19937_64& rng) const {
  const int V = cfg_.vocab_size;
  if (static_cast<int>(logits.size()) != V) {
    throw std::invalid_argument("Glm5RuntimeBackend::sample_next_token: logit length != vocab_size");
  }
  auto is_banned = [&](std::int32_t tok) {
    return std::find(sampling.banned_tokens.begin(), sampling.banned_tokens.end(), tok) !=
           sampling.banned_tokens.end();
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
      if (is_banned(i)) continue;
      if (best_id < 0 || logits[i] > best_val) {
        best_id = i;
        best_val = logits[i];
      }
    }
    if (best_id < 0) {
      throw std::invalid_argument("Glm5RuntimeBackend: all vocabulary tokens banned");
    }
    return best_id;
  }

  std::vector<std::pair<int, float>> cands;
  cands.reserve(static_cast<std::size_t>(V));
  const float inv_t = 1.0f / sampling.temperature;
  for (int i = 0; i < V; ++i) {
    if (!is_banned(i)) {
      cands.emplace_back(i, logits[i] * inv_t);
    }
  }
  if (cands.empty()) {
    throw std::invalid_argument("Glm5RuntimeBackend: all vocabulary tokens banned");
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
  for (std::size_t i = 0; i < keep; ++i) {
    acc += probs[i];
    if (u <= acc || i + 1 == keep) return cands[i].first;
  }
  return cands[0].first;
}

ingine::model::GenerateStats Glm5RuntimeBackend::generate(
    std::span<const std::int32_t> prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  return generate(ingine::model::Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens, {});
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

  const bool allow_save =
      !bcfg_.allow_unverified && bcfg_.prefix_cache && !req.prompt.bypass_prefix_cache;
  const bool allow_restore = allow_save && req.use_prefix_cache;
  const std::string effective_ns =
      !req.cache_namespace.empty()
          ? req.cache_namespace
          : (!req.prompt.cache_namespace.empty() ? req.prompt.cache_namespace : bcfg_.cache_namespace);

  std::size_t reused = 0;
  if (allow_restore && req.prompt.ids.size() > 1) {
    ingine::model::SessionLookupQuery q;
    q.identity = worker_profile_.state_identity;
    q.identity.cache_namespace = effective_ns;
    q.prompt_ids = req.prompt.ids.first(req.prompt.ids.size() - 1);
    q.use_prefix_cache = true;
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

  const std::size_t root_pos =
      (allow_save && req.prompt.root_prefix_tokens > 0 &&
       static_cast<std::size_t>(req.prompt.root_prefix_tokens) < req.prompt.ids.size())
          ? static_cast<std::size_t>(req.prompt.root_prefix_tokens)
          : 0;
  const bool need_root_ckpt = (root_pos > 0 && session_->restorable_prefix_len(root_pos) != root_pos);

  const auto t_prefill0 = std::chrono::steady_clock::now();
  std::vector<float> cur_logits;
  std::size_t cursor = reused;
  while (cursor < req.prompt.ids.size()) {
    std::size_t chunk_len =
        std::min(static_cast<std::size_t>(bcfg_.prefill_chunk), req.prompt.ids.size() - cursor);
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
    }
  }
  if (allow_save) {
    session_->save_checkpoint();
  } else {
    session_->sync_committed_from_runner();
  }
  stats.prefill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefill0).count();

  if (on_prefill) on_prefill(stats);

  auto is_stop = [&](std::int32_t tok) {
    return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
  };
  std::mt19937_64 rng(sampling.seed.value_or(bcfg_.default_rng_seed));

  const auto t_decode0 = std::chrono::steady_clock::now();
  for (int step = 0; step < eff_max_new; ++step) {
    const std::int32_t sampled = sample_next_token(cur_logits, sampling, rng);
    const std::int32_t next_tok = sampling.forced.empty() ? sampled : sampling.forced[static_cast<std::size_t>(step)];
    if (next_tok < 0 || next_tok >= cfg_.vocab_size) {
      throw std::out_of_range("Glm5RuntimeBackend: forced token id out of vocab");
    }

    stats.generated_tokens = step + 1;
    const std::int32_t emitted[1] = {next_tok};
    const bool keep_going = on_tokens ? on_tokens(emitted) : true;
    if (!keep_going || is_stop(next_tok) || step + 1 >= eff_max_new ||
        static_cast<int>(runner_->committed_tokens().size()) >= bcfg_.max_ctx) {
      break;
    }

    const std::int32_t step_in[1] = {next_tok};
    cur_logits = runner_->forward_chunk_last_logits(step_in);
    session_->sync_committed_from_runner();
  }
  if (allow_save) {
    session_->save_checkpoint();
  } else {
    session_->sync_committed_from_runner();
  }
  stats.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_decode0).count();
  return stats;
}

void Glm5RuntimeBackend::evaluate_teacher_forced_impl(std::span<const std::int32_t> token_ids,
                                                      std::span<const int> capture_positions, bool use_prefix_cache,
                                                      const std::string& cache_namespace,
                                                      const ingine::model::LogitCallback& on_logits,
                                                      std::span<const std::uint8_t> token_mask,
                                                      bool bypass_prefix_cache) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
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

  std::size_t cursor = reused;
  while (cursor < token_ids.size()) {
    const std::size_t chunk_len =
        std::min(static_cast<std::size_t>(bcfg_.prefill_chunk), token_ids.size() - cursor);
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
  return runner_->residency_report();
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
  return runner_->evict_caches(target_free_bytes);
}

namespace {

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
          std::map<std::string, std::array<std::uint8_t, 32>> expected_map;
          std::shared_ptr<Glm5GgufSet> gguf;
          bool unverified_mode = false;
          if (!rt.deep_pins_json.empty()) {
            const std::string key = rt.deep_pin_key.empty() ? "maya_xs_iq1_s" : rt.deep_pin_key;
            expected_map = load_glm5_pin_map_from_json(rt.deep_pins_json, key);
            gguf = std::make_shared<Glm5GgufSet>(Glm5GgufSet::open_verified(rt.model_dir, expected_map));
          } else if (rt.deep_allow_unverified) {
            // Keep unverified checkpoints strictly unverified: do NOT self-hash/forge PinnedVerified.
            gguf = std::make_shared<Glm5GgufSet>(rt.model_dir);
            unverified_mode = true;
          } else {
            throw std::invalid_argument(
                "glm5-cuda requires --deep-pins-json (pinned verification) or explicit --deep-allow-unverified");
          }

          const Glm5Config cfg = Glm5Config::from_gguf_metadata(gguf->metadata());
          Glm5VerifiedCheckpoint ckpt;
          if (!unverified_mode) {
            ckpt = Glm5VerifiedCheckpoint::from_gguf_set(*gguf, expected_map);
          } else {
            ckpt.shard_count = static_cast<std::uint32_t>(gguf->shards().size());
            ckpt.source_format = "gguf";
            ckpt.weight_backing = Glm5WeightBacking::DiskBackedOpenSet;
            ckpt.verified = false;
          }
          validate_glm5_runtime_options(cfg, rt, /*enable_phase2_tier_and_park=*/true);

          Glm5RuntimeBackendConfig bcfg;
          bcfg.device_id = rt.device_ids.empty() ? 0 : rt.device_ids[0];
          bcfg.model_id = rt.model_dir.filename().string().empty() ? "glm-5.3-flash"
                                                                  : rt.model_dir.filename().string();
          bcfg.max_ctx = rt.max_ctx > 0 ? rt.max_ctx : 8192;
          bcfg.prefill_chunk = rt.prefill_chunk > 0 ? std::min(rt.prefill_chunk, 1024) : 256;
          bcfg.use_quantized_weights = true;
          bcfg.vram_budget_is_total = true;
          bcfg.allow_unverified = unverified_mode;
          bcfg.prefix_cache = !unverified_mode && rt.prefix_cache;
          bcfg.max_checkpoints_per_session = 8;
          bcfg.tier_config.hot_vram_budget_bytes =
              rt.deep_vram_budget_bytes > 0 ? rt.deep_vram_budget_bytes : std::numeric_limits<std::uint64_t>::max();
          bcfg.tier_config.warm_ram_budget_bytes = rt.deep_host_ram_budget_bytes;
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
          return std::make_unique<Glm5RuntimeBackend>(cfg, std::move(gguf), ckpt, std::move(bcfg));
        },
    });
  });
}

}  // namespace ingine::glm5
