// Native CUDA ModelBackend for Qwen3.8-Flash-Next (qwen4exp, #849).
// Architecture:
//   - 4.95B dense backbone (HC, 36x GDN, 12x FullAttn+QSA, L1 PLE proj, MoE routers & shared experts,
//     lm_head/token_embd) 100% resident in GPU VRAM.
//   - 51.20B PLE n-gram table (per_layer_token_embd.weight, 54.4 GB Q8_0) 100% in host mmap/pread
//     (0 GB VRAM; O(1) 16-row gather + 10 KB H2D per token).
//   - 120.80B routed MoE experts (48 layers x 512 experts, top-10 active):
//       * AllResident in VRAM when GPU has headroom (e.g. Elastic NVFP4/ATLAS3/ATLAS2 on 80-96 GB GPUs,
//         or small synthetic checkpoints on any GPU).
//       * TieredExpertCache (LRU GPU cache + pinned-host async staging from mmap/pread) when GPU VRAM
//         is smaller than total expert bytes (enables serving 177B UD-Q6_K_XL on 24-32 GB GPUs!).
#pragma once

#include "backends/qwen4exp/qwen4exp_config.h"
#include "backends/qwen4exp/qwen4exp_gguf.h"
#include "ingine/model_backend.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ingine::backends::qwen4exp {

// Per-hop startup P2P probe outcome for consecutive pipeline stages (stage_src -> stage_dst).
struct Qwen4ExpPpHopStatus {
  int stage_src = 0;
  int stage_dst = 0;
  int src_dev = 0;
  int dst_dev = 0;
  bool peer_capable = false;
  bool p2p_enabled = false;
  bool corrupted = false;
  std::size_t mismatches = 0;
  std::string detail;
};

// Deterministic non-zero 32-bit probe word for source device `src_dev` at word index `k`.
constexpr std::uint32_t qwen4exp_pp_p2p_probe_word(int src_dev, std::size_t k) noexcept {
  return 0xA5C30000u ^ (static_cast<std::uint32_t>(src_dev + 1) * 0x01010101u) ^
         static_cast<std::uint32_t>(k * 2654435761u);
}

// Runs a byte-exact 4 KiB poison+verify cudaMemcpyPeer probe for a single pipeline hop (src_dev -> dst_dev).
// On copy error or any byte mismatch (e.g. Linux VT-d/AMD-Vi IOMMU translation-mode silent DMAR fault),
// disables peer access on this hop (fail-closed) and falls back cleanly to pinned host staging without
// disturbing independently verified NVLink hops on other device pairs.
Qwen4ExpPpHopStatus probe_qwen4exp_pp_hop(int stage_src, int stage_dst, int src_dev, int dst_dev,
                                          bool disable_p2p = false, bool force_fail = false);

struct Qwen4ExpGpuLoadOptions {
  std::filesystem::path model_dir;
  int max_ctx = 4096;
  int device_id = 0;
  // Optional multi-GPU pipeline-parallel device list (e.g. {0, 1, 2, 3} on heterogeneous 2x32GB+2x16GB V100s).
  // Empty or size 1 uses `device_id` (single-GPU mode). Size >= 2 enables pipeline parallelism across stages.
  std::vector<int> device_ids;
  // Pipeline split boundary for 2-GPU PP: layers [0, split_layer) live on device_ids[0],
  // layers [split_layer, num_hidden_layers) + output head live on device_ids[1].
  // 0 = auto-select balanced split via exact minimax-headroom DP from live cudaMemGetInfo() on each GPU.
  int split_layer = 0;
  bool verify_pins = false;
  bool prefix_cache = true;
  // Store FullAttn K/V and QSA idx_k caches in 16-bit BF16 (27 KiB/tok vs 54 KiB/tok in FP32:
  // 6.75 GiB vs 13.50 GiB at 262K; storage-only bit cast works across sm_70 Volta through sm_120a Blackwell).
  // Set false for exact FP32 KV parity against the FP32 CPU reference.
  bool kv_bf16 = true;
  // Maximum tokens processed per batched prefill chunk (1 falls back to single-token sequential prefill).
  int prefill_chunk = 128;
  // Enable 16-bit TensorCore prefill (FP16->FP32 cuBLASLt + WMMA on sm_70/75; BF16->FP32 on sm_80+) when m >= 16.
  // Default false keeps FP32 unit/parity tests bit-unchanged; register_qwen4exp_cuda_backend() enables true.
  bool use_tc_prefill = false;
  // Explicit kill-switch disabling all inter-GPU P2P and forcing pinned host staging across pipeline hops.
  // Also honored via INGINE_PP_DISABLE_P2P=1.
  bool disable_p2p = false;
  // Optional per-stage VRAM cap in bytes (length == device_ids.size()) for mixed-VRAM budgeting/testing
  // (e.g. simulating 2x32GB + 2x16GB on homogeneous 32GB GPUs). Also honored via INGINE_PP_VRAM_CAPS_MB.
  std::vector<std::uint64_t> stage_vram_cap_bytes;
  // Optional cap in bytes for the GPU expert LRU cache (0 = auto-size from free VRAM).
  std::uint64_t expert_cache_bytes = 0;
  std::optional<ingine::model::CheckpointPinSpec> expected_pins;
};

struct Qwen4ExpGpuLoadStats {
  double load_ms = 0.0;
  std::uint64_t dense_device_bytes = 0;
  std::uint64_t expert_device_bytes = 0;
  std::uint64_t expert_cache_slots = 0;
  std::uint64_t kv_state_device_bytes = 0;
  std::uint64_t scratch_device_bytes = 0;
  bool all_experts_resident = false;
  bool pins_verified = false;
  int split_layer = 0;
  bool peer_access_enabled = false;
  bool p2p_disabled_by_user = false;
  std::vector<int> device_ids;
  std::vector<int> stage_layer_counts;
  std::vector<std::uint64_t> per_device_bytes;
  std::vector<Qwen4ExpPpHopStatus> pp_hops;
};

struct Qwen4ExpExpertCacheStats {
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t slots_capacity = 0;
  std::uint64_t slots_used = 0;
};

class Qwen4ExpGpuBackend;

class Qwen4ExpGpuSession final : public ingine::model::BackendSession {
 public:
  ~Qwen4ExpGpuSession() override;

  void reset() override;
  std::size_t state_bytes() const noexcept override;
  std::span<const std::int32_t> committed_tokens() const noexcept override;
  std::span<const std::uint8_t> committed_token_mask() const noexcept override;
  const ingine::model::BackendStateIdentity& identity() const noexcept override;
  void truncate(std::size_t new_token_count) override;
  std::size_t restorable_prefix_len(std::size_t max_prefix_len) const noexcept override;
  bool try_restore_prefix(std::size_t token_count) override;

 private:
  friend class Qwen4ExpGpuBackend;
  explicit Qwen4ExpGpuSession(Qwen4ExpGpuBackend& owner);

  struct StateImpl;
  Qwen4ExpGpuBackend& owner_;
  std::unique_ptr<StateImpl> state_;
};

class Qwen4ExpGpuBackend final : public ingine::model::ModelBackend {
 public:
  explicit Qwen4ExpGpuBackend(const Qwen4ExpGpuLoadOptions& options);
  ~Qwen4ExpGpuBackend() override;

  Qwen4ExpGpuBackend(const Qwen4ExpGpuBackend&) = delete;
  Qwen4ExpGpuBackend& operator=(const Qwen4ExpGpuBackend&) = delete;

  [[nodiscard]] const Qwen4ExpConfig& config() const noexcept;
  [[nodiscard]] const Qwen4ExpGpuLoadStats& load_stats() const noexcept { return load_stats_; }
  [[nodiscard]] Qwen4ExpExpertCacheStats expert_cache_stats() const noexcept;

  // ingine::model::Generator
  std::string model_id() const override;
  std::string model_family() const override { return "qwen4exp"; }
  int max_model_len() const override;
  bool supports_logit_masker() const override { return false; }
  std::vector<ingine::model::KvCacheMode> supported_kv_cache_modes() const override {
    return {ingine::model::KvCacheMode::PerPass};
  }
  int loop_passes() const override { return 1; }
  ingine::model::PrefixCacheStats cache_stats() const override;

  using ingine::model::ModelBackend::generate;
  ingine::model::GenerateStats generate(std::span<const std::int32_t> prompt, int max_new_tokens,
                                        const ingine::model::Sampling& sampling,
                                        std::span<const std::int32_t> stop_ids,
                                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override;
  ingine::model::GenerateStats generate(const ingine::model::Prompt& prompt, int max_new_tokens,
                                        const ingine::model::Sampling& sampling,
                                        std::span<const std::int32_t> stop_ids,
                                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                                        const ingine::model::PrefillCallback& on_prefill = {}) override;

  // ingine::model::ModelBackend
  const ingine::model::BackendCapabilities& capabilities() const override { return profile_.capabilities; }
  const ingine::model::WorkerProfile& worker_profile() const override { return profile_; }
  const ingine::model::BackendStateIdentity& state_identity() const override { return profile_.state_identity; }
  void reset_session() override;

  std::unique_ptr<ingine::model::BackendSession> create_session() override;
  ingine::model::BackendSession* acquire_session(int slot = 0) override;
  void release_session(int slot = 0) override;

  ingine::model::GenerateStats generate_request(const ingine::model::BackendRequest& req, int max_new_tokens,
                                                const ingine::model::Sampling& sampling,
                                                std::span<const std::int32_t> stop_ids,
                                                const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                                                const ingine::model::PrefillCallback& on_prefill = {}) override;

  ingine::model::ResidencyReport residency_report() const override;
  ingine::model::AdmissionEstimate admission_estimate(int max_ctx, int max_batch) const override;
  std::uint64_t evict_caches(std::uint64_t target_free_bytes) override;

  void evaluate_teacher_forced(std::span<const std::int32_t> token_ids, std::span<const int> capture_positions,
                               bool use_prefix_cache, const ingine::model::LogitCallback& on_logits,
                               std::span<const std::uint8_t> token_mask = {}) override;
  void evaluate_teacher_forced(const ingine::model::BackendRequest& req, std::span<const int> capture_positions,
                               const ingine::model::LogitCallback& on_logits) override;

  // Direct single-token step for deterministic GPU-vs-CPU full-model parity tests.
  std::vector<float> forward_token_logits_gpu(Qwen4ExpGpuSession& session, std::int32_t token_id,
                                              bool compute_logits = true);

  // Batched chunked-prefill forward step (automatically sub-chunks spans larger than `options.prefill_chunk`).
  // When `compute_last_logits` is true, writes the final token's [vocab_size] logits to `last_logits_out` (if non-null)
  // and caches them in `session`.
  void forward_chunk_gpu(Qwen4ExpGpuSession& session, std::span<const std::int32_t> token_ids,
                         bool compute_last_logits = false, std::vector<float>* last_logits_out = nullptr);

 private:
  void forward_chunk_step_gpu(Qwen4ExpGpuSession& session, std::span<const std::int32_t> token_ids,
                              bool compute_last_logits, std::vector<float>* last_logits_out);
  friend class Qwen4ExpGpuSession;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  ingine::model::WorkerProfile profile_;
  Qwen4ExpGpuLoadStats load_stats_;
};

// Idempotent registration of ModelFamily::Qwen4Exp into ingine::model::BackendRegistry.
void register_qwen4exp_cuda_backend();

}  // namespace ingine::backends::qwen4exp
