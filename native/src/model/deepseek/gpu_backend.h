#pragma once

// Full-model GPU ModelBackend adapter for DeepSeek-V4.1-Flash-1017.
// Combines DeviceContext + VramLruSlab + registered HostRegion + TieredDmaStream + PinnedBounceRing
// + DeepSeekTieredHostStore (POSIX mmap Engram, GGUF & HF Safetensors) + ThermalKvMulti (Tier-0 VRAM
// Q4_0 + Host RAM + CRC32C NVMe spill) + B=1..16 multi-slot chunked-prefill SRPT pool + cuBLASLt
// Tensor-Core dense/grouped-MoE GEMMs under the frozen #821 ModelBackend contract.

#include "core/arena.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/paged_tier.h"
#include "ingine/model_backend.h"
#include "ingine/thermal_kv_multi.h"
#include "model/deepseek/backend.h"
#include "model/deepseek/cuda_tc_gemm.h"
#include "model/deepseek/elastic_parked_cache.h"
#include "model/deepseek/engram.h"
#include "model/deepseek/gguf_reader.h"
#include "model/deepseek/phase2_eval.h"
#include "model/deepseek/tiered_weights.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace ingine::model::deepseek {

struct DeepSeekThermalConfig {
  bool enabled = false;
  int vram_max_tokens = 0;         // 0 => derived from max_ctx
  int vram_target_tokens = 0;      // 0 => derived (~75% of vram_max_tokens)
  int elastic_max_ctx = 1048576;   // Native 1M YaRN logical ceiling
  int n_sinks = 16;                // Always-hot initial compressed sink groups
  int micro_page_tokens = 64;      // Compressed groups per parked Q4_0 micro-page
  int sub_block_tokens = 16;       // Sub-block granularity inside parked page
  int q_tail_tokens = 24;          // Query-tail probe tokens for causal retrieval & prefix park
  int rehydrate_top_k = 4;         // Top-K cold pages rehydrated per kv_source layer
  uint64_t vram_cold_budget_bytes = 0;           // Tier-0 VRAM Q4_0 cold backing cap (0 = skip VRAM tier)
  uint64_t ram_q4_cap_bytes = 64ULL << 30;       // Tier-1 Host RAM Q4_0 cap before Tier-3 NVMe spill
  std::filesystem::path nvme_spill_file;         // Optional Tier-3 CRC32C-checked NVMe spill scratch file
  ingine::thermal_multi::MultiRetrievalOptions retrieval_opts;
};

struct DeepSeekThermalStats {
  uint64_t compactions = 0;
  uint64_t pages_parked = 0;
  uint64_t pages_rehydrated = 0;
  uint64_t vram_cold_bytes = 0;
  uint64_t host_cold_bytes = 0;
  uint64_t nvme_spill_bytes = 0;
  uint64_t vram_uploads = 0;
  uint64_t vram_downloads = 0;
  uint64_t nvme_writes = 0;
  uint64_t nvme_reads = 0;
  uint64_t host_fallbacks = 0;
  uint64_t active_compressed_slots_peak = 0;
  uint64_t last_indexer_comp_vis = 0;
  uint64_t last_indexer_comp_len = 0;
  uint64_t live_rehydrated_groups = 0;
  uint64_t nvme_spill_cursor_bytes = 0;
};

struct DeepSeekGpuRuntimeConfig {
  DeepSeekPlacementOptions placement;
  DeepSeekThermalConfig thermal;
  int device_id = 0;
  int max_ctx = 4096;
  int prefill_chunk = 256;
  bool pin_host_region = true;
  bool require_verified_pack = true;
  bool enable_tc_gemm = true;
  int bounce_ring_slots = 8;
  int prewarm_experts_per_layer = 0;
};

class DeepSeekGpuBackend;
struct DeepSeekColdTierState;

// GPU session holding live sliding-window / compressed / indexer KV state, Engram rolling
// n-gram hash state, per-kv_source DeepMetalMultiStore thermal backing, and exact D2H/H2D checkpoints.
class DeepSeekGpuSession final : public ingine::model::BackendSession {
 public:
  DeepSeekGpuSession(ingine::model::BackendStateIdentity identity,
                     const DeepSeekV41Config& config,
                     int max_ctx,
                     cudaStream_t compute_stream,
                     const DeepSeekThermalConfig& thermal_cfg = {},
                     std::shared_ptr<ingine::thermal_multi::ColdPayloadTier> cold_tier = nullptr);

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
  uint64_t total_thermal_parked_pages() const noexcept;

 private:
  friend class DeepSeekGpuBackend;

  struct LayerGpuKvState {
    ingine::DeviceBuffer window_kv_cache;      // [W, head_dim] (ALWAYS untouched & exact in VRAM)
    ingine::DeviceBuffer compress_kv_cache;    // [max_comp, head_dim] (kv_source layers)
    ingine::DeviceBuffer comp_partial_kv;      // [ratio, head_dim] (ALWAYS untouched & exact in VRAM)
    ingine::DeviceBuffer comp_partial_score;   // [ratio, head_dim] (ALWAYS untouched & exact in VRAM)
    ingine::DeviceBuffer indexer_k_cache;      // [max_comp, index_head_dim] (kv_source layers)
    int win_len_seen = 0;
    int comp_len_seen = 0;                     // Active physical compressed slots currently in VRAM
    int max_comp = 0;
    int compress_ratio = 0;
    bool is_kv_source = false;

    // Thermal KV per-kv_source-layer state (empty/0 when uncompacted -> zero-overhead dense path).
    int comp_evicted_groups = 0;               // Total cold compressed groups evicted to thermal_store
    int comp_rehydrated_groups = 0;            // Cold compressed groups rehydrated into VRAM for query
    std::vector<int32_t> comp_rope_pos;        // Exact original compressed RoPE pos for each active slot
    std::vector<int32_t> comp_group_tokens;    // Representative token id per active compressed slot
    std::vector<uint8_t> comp_is_rehydrated;   // 1 if slot was rehydrated from thermal_store (already parked)
    std::unordered_map<int64_t, std::vector<int32_t>> parked_page_rope_pos;
    std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> thermal_store;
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
  void init_thermal_stores_locked();
  void reset_locked();
  bool has_compacted_or_rehydrated_kv_locked() const noexcept;

  ingine::model::BackendStateIdentity identity_;
  DeepSeekV41Config config_;
  DeepSeekThermalConfig thermal_cfg_;
  std::shared_ptr<ingine::thermal_multi::ColdPayloadTier> cold_tier_;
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
  std::string backend_name() const override { return backend_name_; }
  std::string device_arch() const override { return device_arch_; }
  int max_model_len() const override;
  bool elastic_kv_enabled() const override;
  int dense_max_model_len() const override;
  ingine::model::ElasticKvAdmission check_kv_admission(int prompt_tokens, int max_new_tokens = 1) const override;
  bool supports_images() const override { return capabilities_.supports_images; }
  bool supports_kv_rollback() const override { return false; }
  bool handles_loop_guard_internally() const override { return true; }
  ingine::model::NgramDraftPolicy ngram_draft_policy() const override { return options_.ngram_draft.policy; }
  std::string offload_summary() const override;

  // Multi-slot continuous batching + chunked-prefill SRPT scheduler interface.
  int max_batch_size() const override { return static_cast<int>(sessions_.size()); }
  bool supports_chunked_prefill() const override { return true; }
  bool can_admit_slot(int prompt_tokens, int max_new_tokens) const override;
  bool can_admit_slot(const ingine::model::Prompt& prompt,
                      int max_new_tokens,
                      const ingine::model::Sampling& sampling) const override;
  int begin_slot_prefill(const ingine::model::Prompt& prompt,
                         int max_new_tokens,
                         const ingine::model::Sampling& sampling) override;
  int slot_prefill_remaining_tokens(int slot) const override;
  int slot_max_new_tokens(int slot, int requested_max_new) const override;
  bool step_slot_prefill(int slot,
                         std::int32_t& first_token,
                         ingine::model::GenerateStats& stats) override;
  int start_slot(const ingine::model::Prompt& prompt,
                 int max_new_tokens,
                 const ingine::model::Sampling& sampling,
                 std::int32_t& first_token,
                 ingine::model::GenerateStats& stats) override;
  void step_slots(std::span<const ingine::model::BatchSlotStep> inputs,
                  std::span<std::int32_t> out_tokens) override;
  void release_slot(int slot) override;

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

  // Live Room-B PLOVL01 Engram n-gram overlay + N-Gram capabilities/telemetry (parity with Qwen4Exp).
  bool supports_ple_overlay() const override;
  ingine::model::PleOverlayStatus ple_overlay_status() const override;
  ingine::model::PleOverlayStatus install_ple_overlay_json(std::string_view json_body) override;
  ingine::model::PleOverlayStatus install_ple_overlay_binary(std::span<const std::uint8_t> bytes) override;
  std::optional<std::vector<std::uint8_t>> export_ple_overlay_binary() const override;
  ingine::model::PleOverlayStatus clear_ple_overlay() override;
  void load_ple_overlay_file(const std::filesystem::path& path);
  ingine::ngram::NGramCapabilities ngram_capabilities() const override;
  ingine::ngram::NGramTelemetry ngram_telemetry() const override;

  // Observability and diagnostic APIs.
  std::size_t save_session_checkpoint(int slot = 0);
  bool last_eval_restored_checkpoint() const noexcept;
  std::size_t last_eval_reused_tokens() const noexcept;
  DeepSeekPhase2Telemetry telemetry() const;
  void reset_telemetry();
  DeepSeekThermalStats thermal_stats() const;
  DeepSeekTcGemmStats tc_gemm_stats() const;
  void reset_tc_gemm_stats();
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
    ingine::DeviceBuffer normed_out;         // [max_batch, H]
    ingine::DeviceBuffer logits_f32;         // [max_batch, V]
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

  struct BatchSlotState {
    bool in_use = false;
    bool prefill_done = false;
    std::vector<std::int32_t> prompt_ids;
    std::vector<std::uint8_t> prompt_mask;
    int pos = 0;
    int admitted_max_new = 0;
    int generated_steps = 0;
    int root_target = 0;
    int park_target = 0;
    bool allow_park = false;
    ingine::model::BackendStateIdentity req_identity;
    ingine::model::Sampling sampling;
    std::mt19937_64 rng;
    ingine::model::GenerateStats stats;
    std::chrono::steady_clock::time_point prefill_t0{};
    void reset_meta() {
      in_use = false;
      prefill_done = false;
      prompt_ids.clear();
      prompt_mask.clear();
      pos = 0;
      admitted_max_new = 0;
      generated_steps = 0;
      root_target = 0;
      park_target = 0;
      allow_park = false;
      sampling = {};
      stats = {};
    }
  };

  void validate_prompt_or_throw(const ingine::model::Prompt& prompt,
                                int max_new_tokens,
                                const ingine::model::Sampling& sampling,
                                std::span<const std::uint8_t> token_mask) const;
  void init_cold_payload_tier();
  void ensure_rope_table_len(int needed_pos);
  void upload_static_weights_and_alloc();
  void prewarm_lru_slab();
  void enqueue_expert_dma(int layer_idx, int expert_id, uint8_t* dst_vram, cudaEvent_t ready_ev);
  void harvest_dma_timers(bool wait_all) const;
  const uint8_t* acquire_routed_expert_device_ptr(int layer_idx, int expert_id);

  // Thermal KV compaction + query-tail pre-RoPE retrieval/rehydration on kv_source layers
  // (keeps CSA window_kv_cache + comp_partial_kv + comp_partial_score 100% untouched & exact).
  void maybe_compact_kv_source_layer(DeepSeekGpuSession& sess, int layer_idx, int incoming_groups = 0);
  void maybe_rehydrate_kv_source_layer(DeepSeekGpuSession& sess,
                                       int layer_idx,
                                       const float* d_q_pre_rope,
                                       int n_q_tokens,
                                       std::span<const std::int32_t> query_tokens,
                                       int reserve_new_groups = 0);

  // Linear dispatch: routes m >= 2 through cuBLASLt Tensor Cores when enabled, m == 1 to warp GEMV.
  cudaError_t dispatch_linear_f32(GgmlType type,
                                  const void* d_w_raw,
                                  const float* d_x,
                                  int m,
                                  int out_f,
                                  int in_f,
                                  float* d_out);
  cudaError_t dispatch_grouped_wo_a_f32(GgmlType type,
                                        const void* d_w_raw,
                                        const float* d_x,
                                        int m,
                                        int o_groups,
                                        int o_lora_rank,
                                        int group_in_dim,
                                        float* d_out);

  bool run_chunk_forward(DeepSeekGpuSession& sess,
                         std::span<const std::int32_t> chunk_tokens,
                         std::span<const std::uint8_t> chunk_mask,
                         int start_pos,
                         bool compute_last_logits_only,
                         std::span<const int> local_capture_indices,
                         const std::function<void(int, std::span<const float>)>& on_local_logits,
                         bool allow_thermal_rehydrate = false);

  // True batched B-token decode (B >= 1): single [B,K]x[N,K]^T dense TC GEMMs + expert-grouped MoE
  // across all active batch slots + strictly isolated per-slot CSA/Thermal KV & Engram state.
  void run_batched_decode_step(std::span<const int> slot_ids,
                               std::span<const std::int32_t> tokens,
                               std::vector<float>* out_logits_bv);

  void update_peak_vram_and_rss();
  void invalidate_prefix_caches_locked();

  GgufPack pack_;
  ingine::model::RuntimeOptions options_;
  DeepSeekBackendProfileOptions profile_;
  DeepSeekGpuRuntimeConfig gpu_cfg_;

  ingine::model::BackendCapabilities capabilities_;
  ingine::model::BackendStateIdentity state_identity_;
  ingine::model::WorkerProfile worker_profile_;
  std::string backend_name_;
  std::string device_arch_;

  ingine::DeviceContext ctx_;
  DeepSeekTieredHostStore host_store_;
  ingine::HostRegion host_region_;
  ingine::DeviceBuffer d_static_routed_;
  ingine::VramLruSlab lru_slab_;
  ingine::PinnedBounceRing bounce_ring_;
  ingine::TieredDmaStream dma_;
  DeepSeekTcGemmContext tc_gemm_;

  std::shared_ptr<DeepSeekColdTierState> cold_tier_state_;
  std::shared_ptr<ingine::thermal_multi::ColdPayloadTier> cold_payload_tier_;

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
  int rope_table_len_ = 0;
  ingine::DeviceBuffer d_cos_swa_, d_sin_swa_, d_cos_cmp_, d_sin_cmp_;
  std::vector<float> h_cos_cmp_, h_sin_cmp_;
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
  mutable uint64_t thermal_compactions_ = 0;
  mutable uint64_t thermal_pages_parked_ = 0;
  mutable uint64_t thermal_pages_rehydrated_ = 0;
  mutable uint64_t active_comp_slots_peak_ = 0;
  mutable uint64_t last_indexer_comp_vis_ = 0;
  mutable uint64_t last_indexer_comp_len_ = 0;

  std::vector<std::unique_ptr<DeepSeekGpuSession>> sessions_;
  std::vector<bool> session_in_use_;
  std::vector<BatchSlotState> batch_slots_;
  DeepSeekParkedCache parked_cache_;
  std::atomic<std::uint64_t> prefix_cache_invalidations_{0};
  ingine::ngram::PolicyMode ngram_policy_ = ingine::ngram::PolicyMode::Auto;
  bool ngram_human_override_ = false;
  bool bypass_ple_overlay_ = false;
  bool last_eval_restored_checkpoint_ = false;
  std::size_t last_eval_reused_tokens_ = 0;
};

void register_deepseek_cuda_backend();

}  // namespace ingine::model::deepseek
