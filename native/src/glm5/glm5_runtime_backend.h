// Live #821 ModelBackend & BackendSession implementation for quantized tiered GLM-5.3-Flash
// (GGUF + ModelOpt NVFP4 Safetensors, FP8 DSA KV, 2-tier LRU parking, Thermal KV Q4_0, and SRPT continuous batching).
#pragma once

#include "glm5/glm5_backend.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_cuda_runner.h"
#include "glm5/glm5_gguf.h"
#include "glm5/glm5_parked_cache.h"
#include "glm5/glm5_safetensors.h"
#include "ingine/model_backend.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace ingine::glm5 {

struct Glm5RuntimeBackendConfig {
  int device_id = 0;
  std::string model_id;
  int max_ctx = 4096;
  int max_batch = 1;
  int prefill_chunk = 256;
  std::string kv_cache_mode = "kda_f32_dsa_bf16";
  std::string gear = "dense";
  std::string runtime_profile = "phase2_quant_tiered";
  std::string cache_namespace;
  Glm5ActDtype act_dtype = Glm5ActDtype::FP32;
  Glm5IndexerFormat indexer_format = Glm5IndexerFormat::BF16;
  bool active_kv_fp8 = false;
  bool use_quantized_weights = true;
  bool vram_budget_is_total = false;
  bool prefix_cache = true;
  bool allow_unverified = false;
  std::uint64_t kv_workspace_reserve_bytes = 2ULL << 30;
  Glm5ExpertTierConfig tier_config{};
  std::size_t max_checkpoints_per_session = 32;
  std::uint64_t default_rng_seed = 20261125ull;
  int park_mb = -1;
  int park_host_mb = 0;
  bool thermal_enabled = false;
  int thermal_vram_max_tokens = 0;
  int thermal_vram_target_tokens = 0;
  std::uint64_t thermal_host_ram_cap_bytes = kGlm5DefaultThermalHostRamCapBytes;
  ingine::model::NgramDraftConfig ngram_draft;
};

class Glm5LiveSession final : public ingine::model::BackendSession {
 public:
  Glm5LiveSession(ingine::model::BackendStateIdentity identity, std::shared_ptr<const Glm5GgufSet> gguf,
                  Glm5CudaRunner* runner_opt, std::size_t state_bytes, std::size_t max_checkpoints = 32,
                  int device_id = 0, bool allow_unverified = false, int slot = 0);

  Glm5LiveSession(ingine::model::BackendStateIdentity identity, std::shared_ptr<const Glm5SafetensorsSet> safetensors,
                  Glm5CudaRunner* runner_opt, std::size_t state_bytes, std::size_t max_checkpoints = 32,
                  int device_id = 0, bool allow_unverified = false, int slot = 0);

  void reset() override;
  int device_id() const noexcept { return device_id_; }
  int slot_id() const noexcept { return slot_; }
  std::size_t state_bytes() const noexcept override { return state_bytes_; }
  std::span<const std::int32_t> committed_tokens() const noexcept override { return committed_tokens_; }
  const ingine::model::BackendStateIdentity& identity() const noexcept override { return identity_; }
  void truncate(std::size_t new_token_count) override;
  std::size_t restorable_prefix_len(std::size_t max_prefix_len) const noexcept override;
  bool try_restore_prefix(std::size_t prefix_len) override;

  // Live runner synchronization + #827 checkpoint management.
  void reset_for_namespace(std::string cache_namespace);
  void set_identity_namespace(std::string cache_namespace);
  void clear_metadata();
  void save_checkpoint(bool pin_root = false);
  void sync_committed_from_runner();
  std::size_t checkpoint_count() const noexcept { return checkpoints_.size(); }
  std::uint64_t last_restored_bytes() const noexcept { return last_restored_bytes_; }
  double last_restore_seconds() const noexcept { return last_restore_seconds_; }

 private:
  void ensure_backing_unchanged() const;
  bool backing_valid_fast() const noexcept;

  ingine::model::BackendStateIdentity identity_;
  std::shared_ptr<const Glm5GgufSet> gguf_;
  std::shared_ptr<const Glm5SafetensorsSet> safetensors_;
  Glm5CudaRunner* runner_ = nullptr;
  int slot_ = 0;
  std::size_t state_bytes_ = 0;
  std::size_t max_checkpoints_ = 32;
  std::vector<std::int32_t> committed_tokens_;
  std::map<std::size_t, Glm5StateCheckpoint> checkpoints_;
  std::optional<std::size_t> pinned_root_len_;
  std::uint64_t last_restored_bytes_ = 0;
  double last_restore_seconds_ = 0.0;
  int device_id_ = 0;
  bool allow_unverified_ = false;
  mutable std::recursive_mutex mu_;
};

class Glm5RuntimeBackend final : public ingine::model::ModelBackend {
 public:
  Glm5RuntimeBackend(const Glm5Config& cfg, std::shared_ptr<const Glm5GgufSet> gguf,
                     const Glm5VerifiedCheckpoint& checkpoint, Glm5RuntimeBackendConfig backend_cfg);

  Glm5RuntimeBackend(const Glm5Config& cfg, std::shared_ptr<const Glm5SafetensorsSet> safetensors,
                     const Glm5VerifiedCheckpoint& checkpoint, Glm5RuntimeBackendConfig backend_cfg);

  std::string model_id() const override { return worker_profile_.model_id; }
  std::string model_family() const override { return "glm_flash"; }
  int loop_passes() const override { return 1; }
  bool supports_kv_rollback() const override { return false; }
  bool handles_loop_guard_internally() const override { return true; }
  ingine::model::NgramDraftPolicy ngram_draft_policy() const override { return bcfg_.ngram_draft.policy; }
  int max_model_len() const override { return bcfg_.max_ctx; }
  bool elastic_kv_enabled() const override { return runner_ && runner_->thermal_enabled(); }
  int dense_max_model_len() const override { return runner_ ? runner_->slot_dsa_cap() : bcfg_.max_ctx; }
  ingine::model::ElasticKvAdmission check_kv_admission(int prompt_tokens, int max_new_tokens = 1) const override;
  ingine::model::PrefixCacheStats cache_stats() const override;

  using ingine::model::ModelBackend::generate;

  ingine::model::GenerateStats generate(
      std::span<const std::int32_t> prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override;

  ingine::model::GenerateStats generate(
      const ingine::model::Prompt& prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override;

  ingine::model::GenerateStats generate(
      const ingine::model::Prompt& prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
      const ingine::model::PrefillCallback& on_prefill) override;

  const ingine::model::BackendCapabilities& capabilities() const override { return worker_profile_.capabilities; }
  const ingine::model::WorkerProfile& worker_profile() const override { return worker_profile_; }
  const ingine::model::BackendStateIdentity& state_identity() const override { return worker_profile_.state_identity; }
  void reset_session() override;

  std::unique_ptr<ingine::model::BackendSession> create_session() override;
  ingine::model::BackendSession* acquire_session(int slot = 0) override;
  void release_session(int slot = 0) override;

  // Continuous batching & SRPT chunked-prefill Generator overrides (Gap 4).
  int max_batch_size() const override { return bcfg_.max_batch; }
  bool supports_chunked_prefill() const override { return bcfg_.max_batch > 1; }
  bool can_admit_slot(int prompt_tokens, int max_new_tokens) const override;
  bool can_admit_slot(const ingine::model::Prompt& prompt, int max_new_tokens,
                      const ingine::model::Sampling& sampling) const override;
  int begin_slot_prefill(const ingine::model::Prompt& prompt, int max_new_tokens,
                         const ingine::model::Sampling& sampling) override;
  int slot_prefill_remaining_tokens(int slot) const override;
  int slot_max_new_tokens(int slot, int requested_max_new) const override;
  bool step_slot_prefill(int slot, std::int32_t& first_token, ingine::model::GenerateStats& stats) override;
  int start_slot(const ingine::model::Prompt& prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
                 std::int32_t& first_token, ingine::model::GenerateStats& stats) override;
  void step_slots(std::span<const ingine::model::BatchSlotStep> inputs,
                  std::span<std::int32_t> out_tokens) override;
  void release_slot(int slot) override;

  ingine::model::GenerateStats generate_request(
      const ingine::model::BackendRequest& req, int max_new_tokens, const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
      const ingine::model::PrefillCallback& on_prefill = {}) override;

  void evaluate_teacher_forced(std::span<const std::int32_t> token_ids, std::span<const int> capture_positions,
                               bool use_prefix_cache, const ingine::model::LogitCallback& on_logits,
                               std::span<const std::uint8_t> token_mask = {}) override;

  void evaluate_teacher_forced(const ingine::model::BackendRequest& req, std::span<const int> capture_positions,
                               const ingine::model::LogitCallback& on_logits) override;

  ingine::model::ResidencyReport residency_report() const override;
  ingine::model::AdmissionEstimate admission_estimate(int max_ctx, int max_batch) const override;
  void park_weights() override;
  std::uint64_t evict_caches(std::uint64_t target_free_bytes) override;

  Glm5CudaRunner& runner() noexcept { return *runner_; }
  const Glm5CudaRunner& runner() const noexcept { return *runner_; }
  Glm5LiveSession& live_session() noexcept { return *session_; }
  const Glm5Config& config() const noexcept { return cfg_; }
  Glm5ExpertTierStats tier_stats() const noexcept { return runner_->tier_stats(); }
  std::uint64_t peak_device_bytes() const noexcept { return runner_->peak_device_bytes(); }
  std::uint64_t thermal_host_ram_cap_bytes() const noexcept { return bcfg_.thermal_host_ram_cap_bytes; }

 private:
  struct BatchSlotMeta {
    bool in_use = false;
    bool prefill_done = false;
    bool allow_reuse = false;
    bool can_save_ckpt = false;
    bool root_parked = false;
    int max_new_tokens = 0;
    int generated_steps = 0;
    std::size_t cursor = 0;
    std::size_t root_pos = 0;
    double prefill_work_seconds = 0.0;
    std::vector<std::int32_t> owned_ids;
    std::vector<std::int32_t> forced_owned;
    ingine::model::Sampling sampling;
    std::mt19937_64 rng;
    ingine::model::BackendStateIdentity req_id;
    ingine::model::BackendStateIdentity live_id;
    ingine::model::GenerateStats stats;

    void reset_active() {
      in_use = false;
      prefill_done = false;
      allow_reuse = false;
      can_save_ckpt = false;
      root_parked = false;
      max_new_tokens = 0;
      generated_steps = 0;
      cursor = 0;
      root_pos = 0;
      prefill_work_seconds = 0.0;
      owned_ids.clear();
      forced_owned.clear();
      sampling = ingine::model::Sampling{};
      stats = ingine::model::GenerateStats{};
    }
  };

  void init_common(bool from_safetensors);
  void init_parked_cache();
  void ensure_backing_unchanged() const;
  bool park_slot_state(int slot, const ingine::model::BackendStateIdentity& id, bool is_root);
  std::size_t restore_slot_from_parked(int slot, const ingine::model::BackendStateIdentity& id,
                                       std::span<const std::int32_t> lookup_tokens,
                                       ingine::model::GenerateStats& stats);
  void evaluate_teacher_forced_impl(std::span<const std::int32_t> token_ids, std::span<const int> capture_positions,
                                    bool use_prefix_cache, const std::string& cache_namespace,
                                    const ingine::model::LogitCallback& on_logits,
                                    std::span<const std::uint8_t> token_mask,
                                    bool bypass_prefix_cache = false);
  std::int32_t sample_next_token(std::span<const float> logits, const ingine::model::Sampling& sampling,
                                 std::mt19937_64& rng, std::int32_t forced_token = -1) const;

  std::shared_ptr<const Glm5GgufSet> gguf_;
  std::shared_ptr<const Glm5SafetensorsSet> safetensors_;
  Glm5Config cfg_;
  Glm5VerifiedCheckpoint checkpoint_;
  Glm5RuntimeBackendConfig bcfg_;
  ingine::model::WorkerProfile worker_profile_;
  std::unique_ptr<Glm5CudaRunner> runner_;
  std::unique_ptr<Glm5LiveSession> session_;
  std::unique_ptr<Glm5ParkedCache> parked_cache_;
  std::vector<BatchSlotMeta> batch_slots_;
  mutable std::recursive_mutex mu_;
};

void register_glm5_cuda_backend();

}  // namespace ingine::glm5
