#pragma once

// Full-model GPU ModelBackend adapter for DeepSeek-V4.1-Flash-1017 (#833 Phase 2).
// Combines DeviceContext + VramLruSlab + registered HostRegion + TieredDmaStream + PinnedBounceRing
// with DeepSeekTieredHostStore (POSIX mmap Engram) under the frozen #821 ModelBackend contract.

#include "core/arena.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/paged_tier.h"
#include "ingine/model_backend.h"
#include "model/deepseek/backend.h"
#include "model/deepseek/elastic_parked_cache.h"
#include "model/deepseek/engram.h"
#include "model/deepseek/gguf_reader.h"
#include "model/deepseek/phase2_eval.h"
#include "model/deepseek/tiered_weights.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace ingine::model::deepseek {

struct DeepSeekGpuRuntimeConfig {
  DeepSeekPlacementOptions placement;
  int device_id = 0;
  int max_ctx = 4096;
  int prefill_chunk = 256;
  bool pin_host_region = true;
  bool require_verified_pack = true;
  int bounce_ring_slots = 8;
  int prewarm_experts_per_layer = 0;
};

class DeepSeekGpuBackend;

// GPU session holding live sliding-window / compressed / indexer KV state, Engram rolling
// n-gram hash state, and exact D2H/H2D checkpoints for fail-closed #827 truncation.
class DeepSeekGpuSession final : public ingine::model::BackendSession {
 public:
  DeepSeekGpuSession(ingine::model::BackendStateIdentity identity,
                     const DeepSeekV41Config& config,
                     int max_ctx,
                     cudaStream_t compute_stream);

  void reset() override;
  std::size_t state_bytes() const noexcept override;
  std::span<const std::int32_t> committed_tokens() const noexcept override { return committed_tokens_; }
  std::span<const std::uint8_t> committed_token_mask() const noexcept override {
    return committed_token_mask_;
  }
  const ingine::model::BackendStateIdentity& identity() const noexcept override { return identity_; }
  void truncate(std::size_t new_token_count) override;
  std::size_t restorable_prefix_len(std::size_t max_prefix_len) const noexcept override;

  std::size_t save_checkpoint();
  std::vector<std::size_t> saved_checkpoint_lengths() const;
  bool has_saved_checkpoint(std::size_t len) const noexcept;
  void set_cache_namespace(std::string cache_namespace);
  DeepSeekParkedEntry capture_parked_snapshot(const ingine::model::BackendStateIdentity& req_identity,
                                              bool is_root_prefix = false) const;
  bool restore_parked_snapshot(const DeepSeekParkedEntry& entry, std::size_t* out_h2d_bytes = nullptr);
  const EngramHashSession& engram_session() const noexcept { return engram_; }
  uint64_t latest_checkpoint_bytes() const noexcept;

 private:
  friend class DeepSeekGpuBackend;

  struct LayerGpuKvState {
    ingine::DeviceBuffer window_kv_cache;      // [W, head_dim]
    ingine::DeviceBuffer compress_kv_cache;    // [max_comp, head_dim] (kv_source layers)
    ingine::DeviceBuffer comp_partial_kv;      // [ratio, head_dim]
    ingine::DeviceBuffer comp_partial_score;   // [ratio, head_dim]
    ingine::DeviceBuffer indexer_k_cache;      // [max_comp, index_head_dim]
    int win_len_seen = 0;
    int comp_len_seen = 0;
    int max_comp = 0;
    int compress_ratio = 0;
    bool is_kv_source = false;
  };

  struct GpuCheckpointEntry {
    std::size_t token_count = 0;
    std::string prefix_digest_sha256;
    std::vector<std::vector<float>> window_kv_snapshots;      // [L]
    std::vector<std::vector<float>> comp_partial_kv_snaps;    // [L]
    std::vector<std::vector<float>> comp_partial_score_snaps; // [L]
    uint64_t total_snapshot_bytes = 0;
  };

  std::string compute_prefix_digest(std::size_t len) const;
  std::size_t compute_state_bytes_locked() const noexcept;
  void allocate_gpu_kv_locked();
  void reset_locked();

  ingine::model::BackendStateIdentity identity_;
  DeepSeekV41Config config_;
  int max_ctx_ = 4096;
  cudaStream_t compute_stream_ = nullptr;
  int device_id_ = -1;
  mutable std::mutex session_mu_;

  std::vector<std::int32_t> committed_tokens_;
  std::vector<std::uint8_t> committed_token_mask_;
  EngramHashSession engram_;
  std::vector<LayerGpuKvState> layer_kv_;
  std::vector<GpuCheckpointEntry> checkpoints_;
  std::atomic<std::size_t> owned_bytes_{0};
};

class DeepSeekGpuBackend final : public ingine::model::ModelBackend {
 public:
  explicit DeepSeekGpuBackend(GgufPack pack,
                              ingine::model::RuntimeOptions options = {},
                              DeepSeekBackendProfileOptions profile = {},
                              DeepSeekGpuRuntimeConfig gpu_cfg = {});
  ~DeepSeekGpuBackend() override;

  std::string model_id() const override;
  std::string model_family() const override { return "deepseek_v4"; }
  int max_model_len() const override;
  bool supports_images() const override { return capabilities_.supports_images; }
  std::string offload_summary() const override;
  int max_batch_size() const override { return capabilities_.max_supported_batch; }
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

  void evaluate_teacher_forced(const ingine::model::BackendRequest& req,
                               std::span<const int> capture_positions,
                               const ingine::model::LogitCallback& on_logits) override;

  void evaluate_teacher_forced(std::span<const std::int32_t> token_ids,
                               std::span<const int> capture_positions,
                               bool use_prefix_cache,
                               const ingine::model::LogitCallback& on_logits,
                               std::span<const std::uint8_t> token_mask = {}) override;

  ingine::model::PrefixCacheStats cache_stats() const override;
  ingine::model::ResidencyReport residency_report() const override;
  ingine::model::AdmissionEstimate admission_estimate(int max_ctx, int max_batch) const override;

  // Phase 2 explicit checkpoint & observability APIs.
  std::size_t save_session_checkpoint(int slot = 0);
  bool last_eval_restored_checkpoint() const noexcept;
  std::size_t last_eval_reused_tokens() const noexcept;
  DeepSeekPhase2Telemetry telemetry() const;
  void reset_telemetry();
  const DeepSeekTierPlacementPlan& placement_plan() const noexcept { return host_store_.plan(); }
  bool host_region_registered() const noexcept { return host_region_.registered(); }
  const GgufPack& pack() const noexcept { return pack_; }

 private:
  struct LayerDenseGpu {
    GgmlType q_a_type = GgmlType::Q8_0, q_b_type = GgmlType::Q8_0, kv_type = GgmlType::Q8_0;
    GgmlType wo_a_type = GgmlType::Q8_0, wo_b_type = GgmlType::Q8_0;
    GgmlType hc_attn_fn_type = GgmlType::F32, hc_ffn_fn_type = GgmlType::F32;
    GgmlType gate_inp_type = GgmlType::F32;
    GgmlType sh_g_type = GgmlType::Q8_0, sh_u_type = GgmlType::Q8_0, sh_d_type = GgmlType::Q8_0;
    GgmlType comp_kv_type = GgmlType::Q8_0, comp_gate_type = GgmlType::Q8_0;
    GgmlType idx_k_type = GgmlType::BF16, idx_qb_type = GgmlType::Q8_0, idx_proj_type = GgmlType::BF16;
    GgmlType engram_wkv_type = GgmlType::Q8_0;

    ingine::DeviceBuffer attn_norm, attn_q_a, attn_q_a_norm, attn_q_b, attn_kv, attn_kv_a_norm;
    ingine::DeviceBuffer attn_sinks, attn_output_a, attn_output_b;
    ingine::DeviceBuffer hc_attn_fn, hc_attn_base, hc_attn_scale;
    ingine::DeviceBuffer hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    ingine::DeviceBuffer attn_compressor_norm, attn_compressor_kv, attn_compressor_gate;
    ingine::DeviceBuffer indexer_k_norm, indexer_attn_k, indexer_attn_q_b, indexer_proj;
    ingine::DeviceBuffer engram_wkv, engram_weight_qk;
    ingine::DeviceBuffer ffn_norm, ffn_gate_inp, ffn_exp_probs_b;
    ingine::DeviceBuffer ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
  };

  struct ScratchBuffers {
    ingine::DeviceBuffer token_ids_dev;      // [max_chunk]
    ingine::DeviceBuffer tok_emb_f32;        // [max_chunk, H]
    ingine::DeviceBuffer h_stream;           // [max_chunk, hc, H]
    ingine::DeviceBuffer pre_mix;            // [max_chunk, hc]
    ingine::DeviceBuffer collapsed;          // [max_chunk, H]
    ingine::DeviceBuffer normed_out;         // [H]
    ingine::DeviceBuffer logits_f32;         // [V]
    ingine::DeviceBuffer argmax_i32;         // [1]

    // Layer step activations.
    ingine::DeviceBuffer res;                // [max_chunk, hc, H]
    ingine::DeviceBuffer norm_hc;            // [max_chunk, hc, H]
    ingine::DeviceBuffer mixes;              // [max_chunk, mix_hc]
    ingine::DeviceBuffer attn_pre, attn_post, attn_comb;
    ingine::DeviceBuffer ffn_pre, ffn_post, ffn_comb;
    ingine::DeviceBuffer x_sub, x_norm;
    ingine::DeviceBuffer qr_raw, qr, q;
    ingine::DeviceBuffer wkv_raw, wkv;
    ingine::DeviceBuffer win_seq;            // [W - 1 + max_chunk, head_dim]
    ingine::DeviceBuffer win_idxs;           // [max_chunk, W]
    ingine::DeviceBuffer ckv, cgate, latent;
    ingine::DeviceBuffer idx_k_raw, idx_q, idx_pw;
    ingine::DeviceBuffer scores_ws;          // [max_chunk, max_ctx]
    ingine::DeviceBuffer bmax_ws;            // [max_chunk, max_blocks]
    ingine::DeviceBuffer cand_mask;          // [max_chunk, max_ctx]
    ingine::DeviceBuffer topk_idxs;          // [max_chunk, index_topk]
    ingine::DeviceBuffer combined_kv;        // [W + max_chunk + max_ctx, head_dim]
    ingine::DeviceBuffer combined_idxs;      // [max_chunk, W + index_topk]
    ingine::DeviceBuffer attn_o, wo_a, attn_proj;

    // MoE buffers.
    ingine::DeviceBuffer gate_logits, tok_exps, tok_w;
    ingine::DeviceBuffer sh_g, sh_u, sh_h, moe_out;
    ingine::DeviceBuffer exp_tok_rows, exp_weights;
    ingine::DeviceBuffer exp_in, exp_g, exp_u, exp_h, exp_d;

    // Engram buffers.
    ingine::DeviceBuffer eg_raw;             // [max_chunk * cols * max_row_bytes]
    ingine::DeviceBuffer eg_mask;            // [max_chunk]
    ingine::DeviceBuffer eg_emb;             // [max_chunk, cols * eg_dim]
    ingine::DeviceBuffer eg_kv_all, eg_k, eg_v, h_next;
  };

  void validate_prompt_or_throw(const ingine::model::Prompt& prompt,
                                int max_new_tokens,
                                const ingine::model::Sampling& sampling,
                                std::span<const std::uint8_t> token_mask) const;
  void upload_static_weights_and_alloc();
  void prewarm_lru_slab();
  void enqueue_expert_dma(int layer_idx, int expert_id, uint8_t* dst_vram, cudaEvent_t ready_ev);
  void harvest_dma_timers(bool wait_all) const;
  const uint8_t* acquire_routed_expert_device_ptr(int layer_idx, int expert_id);
  bool run_chunk_forward(DeepSeekGpuSession& sess,
                         std::span<const std::int32_t> chunk_tokens,
                         std::span<const std::uint8_t> chunk_mask,
                         int start_pos,
                         bool compute_last_logits_only,
                         std::span<const int> local_capture_indices,
                         const std::function<void(int, std::span<const float>)>& on_local_logits);
  void update_peak_vram_and_rss();

  GgufPack pack_;
  ingine::model::RuntimeOptions options_;
  DeepSeekBackendProfileOptions profile_;
  DeepSeekGpuRuntimeConfig gpu_cfg_;

  ingine::model::BackendCapabilities capabilities_;
  ingine::model::BackendStateIdentity state_identity_;
  ingine::model::WorkerProfile worker_profile_;

  ingine::DeviceContext ctx_;
  DeepSeekTieredHostStore host_store_;
  ingine::HostRegion host_region_;
  ingine::DeviceBuffer d_static_routed_;
  ingine::VramLruSlab lru_slab_;
  ingine::PinnedBounceRing bounce_ring_;
  ingine::TieredDmaStream dma_;
  cudaEvent_t compute_done_ev_ = nullptr;
  static constexpr int kDmaTimerSlots = 64;
  cudaEvent_t dma_t_start_[kDmaTimerSlots]{};
  cudaEvent_t dma_t_stop_[kDmaTimerSlots]{};
  mutable bool dma_t_pending_[kDmaTimerSlots]{};
  int dma_t_cursor_ = 0;
  std::vector<cudaEvent_t> dma_ready_ev_;
  std::vector<uint32_t> expert_hit_freq_;

  GgmlType tok_emb_type_ = GgmlType::BF16;
  GgmlType output_type_ = GgmlType::BF16;
  uint64_t tok_emb_row_bytes_ = 0;
  ingine::DeviceBuffer d_token_embd_, d_output_norm_, d_output_;
  ingine::DeviceBuffer d_cos_swa_, d_sin_swa_, d_cos_cmp_, d_sin_cmp_;
  std::vector<LayerDenseGpu> d_layers_;
  ScratchBuffers ws_;
  ingine::MappedHostBuffer h_exp_tok_rows_;
  ingine::MappedHostBuffer h_exp_weights_;
  std::vector<uint8_t> h_bounce_staging_;
  std::vector<float> h_logits_staging_;

  mutable std::mutex exec_mu_;
  uint64_t dense_vram_bytes_ = 0;
  uint64_t pin_gen_ = 1;
  uint64_t baseline_free_vram_ = 0;
  uint64_t total_vram_ = 0;
  uint64_t csa_kept_tokens_sum_ = 0;
  uint64_t csa_kept_tokens_samples_ = 0;
  mutable DeepSeekPhase2Telemetry telemetry_;

  std::unique_ptr<DeepSeekGpuSession> default_session_;
  DeepSeekParkedCache parked_cache_;
  bool default_session_in_use_ = false;
  bool last_eval_restored_checkpoint_ = false;
  std::size_t last_eval_reused_tokens_ = 0;
};

void register_deepseek_cuda_backend();

}  // namespace ingine::model::deepseek
