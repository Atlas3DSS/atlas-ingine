#pragma once

// Zero-CUDA CPU host adapter binding DeepSeek-V4.1-Flash (#833) to the frozen #821
// ingine::model::ModelBackend contract.

#include "ingine/model_backend.h"
#include "model/deepseek/elastic_parked_cache.h"
#include "model/deepseek/engram.h"
#include "model/deepseek/gguf_reader.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::model::deepseek {

struct DeepSeekBackendProfileOptions {
  std::string model_id;
  std::string revision;
  std::string gear = "moe_tiered_v1";
  std::string kv_cache_mode = "csa_window128_bf16";
  std::string weight_precision;  // Auto-inferred from GGUF tensor types when empty.
  ingine::model::ActivationDtype act_dtype = ingine::model::ActivationDtype::Bf16;
  std::string router_bias_mode = "exp_probs_b";
  std::string cache_namespace;
  std::string rendering_fingerprint = "deepseek_v41_dsml_nothink_v1";
  std::optional<std::array<std::uint8_t, 32>> config_sha256;
  std::optional<std::array<std::uint8_t, 32>> tokenizer_sha256;
  std::optional<std::array<std::uint8_t, 32>> chat_template_sha256;
  std::uint64_t vram_budget_bytes = 96ULL * 1024ULL * 1024ULL * 1024ULL;
  std::uint64_t host_ram_budget_bytes = 512ULL * 1024ULL * 1024ULL * 1024ULL;
  std::uint64_t kv_workspace_reserve_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
};

const char* deepseek_schema_variant_name(GgufSchemaKind schema) noexcept;
std::string deepseek_config_fingerprint_hex(const DeepSeekV41Config& config);
std::string infer_deepseek_weight_precision(const GgufPack& pack);

// Converts a #821 binary CheckpointPinSpec into DeepSeek's open-FD pack verification pin.
ExpectedGgufPackPin to_deepseek_pack_pin(const ingine::model::CheckpointPinSpec& spec,
                                         std::string_view pack_id,
                                         GgufSchemaKind expected_schema,
                                         DeepSeekVariant expected_variant,
                                         std::uint64_t expected_tensor_count);

ingine::model::BackendCapabilities deepseek_capabilities(const DeepSeekV41Config& config,
                                                         int max_supported_batch = 1);

inline constexpr int kDeepSeekGpuMaxSupportedBatch = 16;

void validate_deepseek_runtime_options(const DeepSeekV41Config& config,
                                       const ingine::model::RuntimeOptions& options,
                                       int max_supported_batch = 1);

ingine::model::CheckpointIdentity make_deepseek_checkpoint_identity(
    const GgufPack& pack,
    const DeepSeekBackendProfileOptions& profile = {});

ingine::model::BackendStateIdentity make_deepseek_state_identity(
    const GgufPack& pack,
    const DeepSeekBackendProfileOptions& profile,
    const ingine::model::RuntimeOptions& options,
    int max_supported_batch = 1);

ingine::model::WorkerProfile make_deepseek_worker_profile(
    const GgufPack& pack,
    const DeepSeekBackendProfileOptions& profile,
    const ingine::model::RuntimeOptions& options,
    int max_supported_batch = 1);

ingine::model::AdmissionEstimate make_deepseek_admission_estimate(
    const GgufPack& pack,
    const DeepSeekBackendProfileOptions& profile,
    int max_ctx,
    int max_batch,
    int max_supported_batch = 1);

// Opaque CPU session tracking committed tokens, per-token Engram mask, rolling Engram
// history, and explicit restorable prefix checkpoints for CSA/sliding-window safety.
class DeepSeekSession : public ingine::model::BackendSession {
 public:
  DeepSeekSession(ingine::model::BackendStateIdentity identity, const DeepSeekV41Config& config);

  void reset() override;
  // Returns retained host session-buffer capacity (vector capacity*sizeof, including static Engram tables).
  std::size_t state_bytes() const noexcept override;
  std::span<const std::int32_t> committed_tokens() const noexcept override { return committed_tokens_; }
  std::span<const std::uint8_t> committed_token_mask() const noexcept override {
    return committed_token_mask_;
  }
  const ingine::model::BackendStateIdentity& identity() const noexcept override { return identity_; }
  void truncate(std::size_t new_token_count) override;
  std::size_t restorable_prefix_len(std::size_t max_prefix_len) const noexcept override;
  std::size_t max_ctx() const noexcept { return max_ctx_; }

  // Atomically updates Engram hash history + committed token/mask vectors, rejecting commits
  // that would exceed `max_ctx` before mutating session or Engram history.
  // Empty `token_mask` defaults to all-1s (every token valid for Engram lookup).
  bool commit_tokens(std::span<const std::int32_t> token_ids,
                     std::span<const std::uint8_t> token_mask = {},
                     std::vector<std::int64_t>* out_engram_hashes = nullptr,
                     std::string* err = nullptr);

  // Records a restorable checkpoint at the current committed prefix length (no-op if empty).
  std::size_t save_checkpoint();
  void clear_checkpoints();
  std::vector<std::size_t> saved_checkpoint_lengths() const;
  void set_cache_namespace(std::string cache_namespace);
  DeepSeekParkedEntry capture_parked_snapshot(const ingine::model::BackendStateIdentity& req_identity,
                                              bool is_root_prefix = false) const;
  bool restore_parked_snapshot(const DeepSeekParkedEntry& entry, std::string* err = nullptr);

  const EngramHashSession& engram_session() const noexcept { return engram_; }
  bool has_engram_session() const noexcept { return has_engram_; }

 private:
  struct SavedCheckpoint {
    std::size_t token_count = 0;
    std::string prefix_digest_sha256;
  };

  std::string compute_prefix_digest(std::size_t len) const;
  std::size_t compute_owned_bytes_locked() const noexcept;
  void reset_locked();

  ingine::model::BackendStateIdentity identity_;
  int32_t vocab_size_ = 0;
  std::size_t max_ctx_ = 0;
  mutable std::mutex session_mu_;
  std::vector<std::int32_t> committed_tokens_;
  std::vector<std::uint8_t> committed_token_mask_;
  std::vector<SavedCheckpoint> checkpoints_;
  EngramHashSession engram_;
  bool has_engram_ = false;
  std::atomic<std::size_t> owned_bytes_{0};
};

// Phase 0 CPU host ModelBackend adapter implementing capability admission, verified identity,
// tiered residency estimates, session ownership, and fail-closed restore_session_prefix().
class DeepSeekHostBackend final : public ingine::model::ModelBackend {
 public:
  explicit DeepSeekHostBackend(GgufPack pack,
                               ingine::model::RuntimeOptions options = {},
                               DeepSeekBackendProfileOptions profile = {});

  std::string model_id() const override;
  int max_model_len() const override;
  bool supports_images() const override { return capabilities_.supports_images; }
  std::string offload_summary() const override;
  int max_batch_size() const override;
  bool can_admit_slot(int prompt_tokens, int max_new_tokens) const override;

  ingine::model::GenerateStats generate(
      std::span<const std::int32_t> prompt,
      int max_new_tokens,
      const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override;

  ingine::model::GenerateStats generate(
      const ingine::model::Prompt& prompt,
      int max_new_tokens,
      const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override;

  ingine::model::GenerateStats generate(
      const ingine::model::Prompt& prompt,
      int max_new_tokens,
      const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
      const ingine::model::PrefillCallback& on_prefill) override;

  ingine::model::GenerateStats generate_request(
      const ingine::model::BackendRequest& req,
      int max_new_tokens,
      const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
      const ingine::model::PrefillCallback& on_prefill = {}) override;

  const ingine::model::BackendCapabilities& capabilities() const override { return capabilities_; }
  const ingine::model::WorkerProfile& worker_profile() const override { return worker_profile_; }
  const ingine::model::BackendStateIdentity& state_identity() const override { return state_identity_; }
  void reset_session() override;

  std::unique_ptr<ingine::model::BackendSession> create_session() override;
  ingine::model::BackendSession* acquire_session(int slot = 0) override;
  void release_session(int slot = 0) override;

  ingine::model::PrefixCacheStats cache_stats() const override;
  bool park_session_prefix(int slot = 0, std::string cache_namespace = {}, bool is_root_prefix = false);
  ingine::model::SessionLookupResult prepare_request_prefix(const ingine::model::BackendRequest& req,
                                                            int slot = 0);

  void evaluate_teacher_forced(const ingine::model::BackendRequest& req,
                               std::span<const int> capture_positions,
                               const ingine::model::LogitCallback& on_logits) override;

  void evaluate_teacher_forced(std::span<const std::int32_t> token_ids,
                               std::span<const int> capture_positions,
                               bool use_prefix_cache,
                               const ingine::model::LogitCallback& on_logits,
                               std::span<const std::uint8_t> token_mask = {}) override;

  ingine::model::ResidencyReport residency_report() const override;
  ingine::model::AdmissionEstimate admission_estimate(int max_ctx, int max_batch) const override;
  ingine::ngram::NGramCapabilities ngram_capabilities() const override;
  ingine::ngram::NGramTelemetry ngram_telemetry() const override;

  const GgufPack& pack() const noexcept { return pack_; }

 private:
  struct SlotState {
    std::unique_ptr<DeepSeekSession> session;
    bool in_use = false;
  };

  void validate_prompt_or_throw(const ingine::model::Prompt& prompt,
                                int max_new_tokens,
                                const ingine::model::Sampling& sampling,
                                std::span<const std::uint8_t> token_mask) const;

  GgufPack pack_;
  ingine::model::RuntimeOptions options_;
  DeepSeekBackendProfileOptions profile_;
  ingine::model::BackendCapabilities capabilities_;
  ingine::model::BackendStateIdentity state_identity_;
  ingine::model::WorkerProfile worker_profile_;
  mutable std::mutex slots_mu_;
  std::vector<SlotState> slots_;
  DeepSeekParkedCache parked_cache_;
};

}  // namespace ingine::model::deepseek
