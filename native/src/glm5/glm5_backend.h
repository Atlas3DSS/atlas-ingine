// Shared #821 ModelBackend contract adapters and tip-only fail-closed session for GLM-5.3-Flash.
#pragma once

#include "glm5/glm5_config.h"
#include "glm5/glm5_gguf.h"
#include "ingine/model_backend.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ingine::glm5 {

inline constexpr int kGlm5MaxSupportedBatch = 32;
inline constexpr int kGlm5DefaultThermalVramMax = 65536;
inline constexpr int kGlm5DefaultThermalVramTarget = 49152;
inline constexpr std::uint64_t kGlm5DefaultThermalHostRamCapBytes = 64ull << 30;

// True when RuntimeOptions request Thermal KV Q4_0 cold DSA compaction for GLM-5.3-Flash.
bool glm5_should_enable_thermal(const Glm5Config& cfg, const ingine::model::RuntimeOptions& options) noexcept;

// Resolves canonical kv_cache_mode string and Glm5KvFormat from validated RuntimeOptions.
std::string glm5_resolve_kv_cache_mode(const Glm5Config& cfg, const ingine::model::RuntimeOptions& options,
                                       bool enable_phase2_tier_and_park);

// Conservative Phase 0/Phase 1 capabilities for native GLM-5.3-Flash text workers,
// with optional Phase 2+ tiered-residency, multi-conversation parking, Thermal KV, and continuous batching.
ingine::model::BackendCapabilities glm5_flash_capabilities(const Glm5Config& cfg, int max_supported_batch = 1,
                                                           bool enable_phase2_tier_and_park = false);

// Fail-closed validation rejecting unsupported options (images, Inkling spec, persona hooks,
// ablation, and unimplemented Q4 KV / continuous batching / paged modes, plus offload/park unless Phase 2).
void validate_glm5_runtime_options(const Glm5Config& cfg, const ingine::model::RuntimeOptions& options,
                                   bool enable_phase2_tier_and_park = false);
void validate_glm5_runtime_options(const Glm5Config& cfg, const ingine::model::WorkerProfile& profile,
                                   const ingine::model::RuntimeOptions& options,
                                   bool enable_phase2_tier_and_park = false);

// Builds an exact #821 BackendStateIdentity binding Glm5VerifiedCheckpoint, effective_config_sha256,
// validated numeric/KV formats, advertised kv_cache_mode/gear, and family_state_fingerprint().
ingine::model::BackendStateIdentity make_glm5_backend_state_identity(
    const Glm5Config& cfg, const Glm5VerifiedCheckpoint& checkpoint, const Glm5CacheProfile& profile,
    std::string_view kv_cache_mode = "kda_f32_dsa_bf16", std::string_view gear = "dense",
    bool enable_phase2_tier_and_park = false);

// Builds a host-visible WorkerProfile for #821/#822 dispatch.
ingine::model::WorkerProfile make_glm5_worker_profile(
    const Glm5Config& cfg, const Glm5VerifiedCheckpoint& checkpoint, const Glm5CacheProfile& profile,
    std::string_view kv_cache_mode = "kda_f32_dsa_bf16", std::string_view gear = "dense", int max_batch = 1,
    bool enable_phase2_tier_and_park = false);

// Derives and publishes a WorkerProfile directly from validated effective RuntimeOptions so
// published max_ctx, prefill_chunk, kv_cache_mode/kv_format, and effective config match by construction.
ingine::model::WorkerProfile make_glm5_worker_profile_for_runtime(
    const Glm5Config& cfg, const Glm5VerifiedCheckpoint& checkpoint,
    const ingine::model::RuntimeOptions& options, Glm5ActDtype act_dtype,
    Glm5IndexerFormat indexer_format, std::string_view runtime_profile,
    std::string_view kv_cache_mode = "kda_f32_dsa_bf16", std::string_view gear = "dense",
    std::string_view cache_namespace = {}, bool enable_phase2_tier_and_park = false);

// Computes #836 admission memory estimate from exact GLM-5.3-Flash KDA + DSA + dense/expert sizes.
ingine::model::AdmissionEstimate estimate_glm5_admission(
    const Glm5Config& cfg, int max_ctx, int max_batch, std::uint64_t device_budget_bytes = 0);

// Tip-only BackendSession enforcing #821 restorable_prefix_len() / try_restore_prefix() semantics.
// Both BackendStateIdentity and Glm5WeightBacking are derived atomically from (cfg, checkpoint, profile).
// DiskBackedOpenSet requires a GGUF checkpoint and a live verified open_set matching checkpoint.shard_count
// and checkpoint.manifest_sha256 (throwing on nullptr, unverified/mutated, or mismatched open_set);
// ImmutableResident rejects any non-null open_set.
class Glm5TipOnlySession final : public ingine::model::BackendSession {
 public:
  Glm5TipOnlySession(const Glm5Config& cfg, const Glm5VerifiedCheckpoint& checkpoint,
                     const Glm5CacheProfile& profile, std::size_t state_bytes,
                     const Glm5GgufSet* open_set = nullptr,
                     std::string_view kv_cache_mode = "kda_f32_dsa_bf16",
                     std::string_view gear = "dense");

  void commit_tokens(std::span<const std::int32_t> tokens);

  void reset() override;
  std::size_t state_bytes() const noexcept override { return state_bytes_; }
  std::span<const std::int32_t> committed_tokens() const noexcept override { return committed_tokens_; }
  const ingine::model::BackendStateIdentity& identity() const noexcept override { return identity_; }
  Glm5WeightBacking weight_backing() const noexcept { return weight_backing_; }

  std::size_t restorable_prefix_len(std::size_t max_prefix_len) const noexcept override;
  bool try_restore_prefix(std::size_t prefix_len) override;

 private:
  ingine::model::BackendStateIdentity identity_;
  Glm5WeightBacking weight_backing_ = Glm5WeightBacking::Unspecified;
  std::size_t state_bytes_ = 0;
  const Glm5GgufSet* open_set_ = nullptr;
  std::vector<std::int32_t> committed_tokens_;
};

}  // namespace ingine::glm5
