// Stateful native CUDA runner for GLM-5.3-Flash supporting Phase 1 FP32 parity,
// Phase 2 raw quantized GGUF + compressed DSA caches + 3-tier MoE + #827 checkpoints,
// and Phase 3 ModelOpt NVFP4 Safetensors + Blackwell TC + multi-slot continuous batching + Thermal KV Q4_0 compaction.
#pragma once

#include "core/arena.h"
#include "glm5/glm5_backend.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_cuda_quant.h"
#include "glm5/glm5_cuda_tc.h"
#include "glm5/glm5_expert_tier.h"
#include "glm5/glm5_gguf.h"
#include "glm5/glm5_parked_cache.h"
#include "glm5/glm5_ref_cpu.h"
#include "glm5/glm5_safetensors.h"
#include "ingine/model_backend.h"
#include "ingine/thermal_kv_multi.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::glm5 {

struct Glm5RunnerConfig {
  int device_id = 0;
  int max_ctx = 0;
  int max_batch = 1;
  Glm5DsaStorageFormat kv_storage = Glm5DsaStorageFormat::BF16;
  Glm5DsaStorageFormat indexer_storage = Glm5DsaStorageFormat::BF16;
  bool use_quantized_weights = true;
  bool vram_budget_is_total = false;
  std::uint64_t kv_workspace_reserve_bytes = 2ULL << 30;
  Glm5ExpertTierConfig tier_config{};
  bool thermal_enabled = false;
  int thermal_vram_max_tokens = 0;
  int thermal_vram_target_tokens = 0;
  std::uint64_t thermal_host_ram_cap_bytes = kGlm5DefaultThermalHostRamCapBytes;
};

class Glm5ScopedCudaDeviceGuard {
 public:
  explicit Glm5ScopedCudaDeviceGuard(int target_device_id);
  ~Glm5ScopedCudaDeviceGuard();
  Glm5ScopedCudaDeviceGuard(const Glm5ScopedCudaDeviceGuard&) = delete;
  Glm5ScopedCudaDeviceGuard& operator=(const Glm5ScopedCudaDeviceGuard&) = delete;

 private:
  int prev_device_ = 0;
  bool restore_ = false;
};

Glm5DsaStorageFormat dsa_storage_from_kv_format(Glm5KvFormat fmt);
Glm5DsaStorageFormat dsa_storage_from_indexer_format(Glm5IndexerFormat fmt);

struct Glm5StateCheckpoint {
  std::vector<std::int32_t> tokens;
  std::vector<std::int64_t> active_logical_positions;
  int active_len = 0;
  bool thermal_active = false;
  int thermal_compactions = 0;
  std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> thermal_store;
  Glm5DsaStorageFormat kv_storage = Glm5DsaStorageFormat::FP32;
  Glm5DsaStorageFormat indexer_storage = Glm5DsaStorageFormat::FP32;
  std::vector<std::vector<std::byte>> kda_S;
  std::vector<std::vector<std::byte>> kda_conv_q;
  std::vector<std::vector<std::byte>> kda_conv_k;
  std::vector<std::vector<std::byte>> kda_conv_v;
  std::vector<std::vector<std::byte>> dsa_c_kv;
  std::vector<std::vector<std::byte>> dsa_ik;
  std::vector<std::vector<std::byte>> dsa_ig;
  std::vector<std::vector<std::byte>> dsa_pooled_k;

  std::uint64_t byte_size() const noexcept;
};

class Glm5CudaRunner final {
 public:
  // Preserved Phase 1 FP32 parity constructor.
  Glm5CudaRunner(const Glm5Config& cfg, const Glm5GgufSet& set, int max_ctx);
  // Phase 2 quantized + tiered GGUF constructor.
  Glm5CudaRunner(const Glm5Config& cfg, const Glm5GgufSet& set, Glm5RunnerConfig runner_cfg);
  // Phase 3 Hugging Face Safetensors (ModelOpt NVFP4 + BF16) constructor.
  Glm5CudaRunner(const Glm5Config& cfg, const Glm5SafetensorsSet& set, Glm5RunnerConfig runner_cfg);
  ~Glm5CudaRunner();

  Glm5CudaRunner(const Glm5CudaRunner&) = delete;
  Glm5CudaRunner& operator=(const Glm5CudaRunner&) = delete;

  // Single-slot (slot 0) compatibility API.
  void reset();
  std::vector<float> forward_chunk(std::span<const std::int32_t> tokens, Glm5ForwardTrace* trace = nullptr,
                                   const Glm5RouteOverrideSpec* route_overrides = nullptr);
  std::vector<float> forward_chunk_last_logits(std::span<const std::int32_t> tokens);
  void forward_chunk_no_logits(std::span<const std::int32_t> tokens);

  // Multi-slot continuous-batching API (slots 0..max_batch()-1).
  void reset_slot(int slot);
  std::vector<float> forward_chunk_slot(int slot, std::span<const std::int32_t> tokens, bool last_token_only,
                                        bool compute_logits, Glm5ForwardTrace* trace = nullptr,
                                        const Glm5RouteOverrideSpec* route_overrides = nullptr);
  // Runs a single batched M=B decode step across distinct active slots; returns [B * vocab_size] FP32 logits.
  std::vector<float> forward_batched_decode_slots(std::span<const int> slot_ids,
                                                  std::span<const std::int32_t> tokens);

  // Diagnostic shared-router-input replay using production CUDA router weights/kernels across all MoE layers.
  Glm5SharedRouterResult eval_router_on_shared_ffn_norm(std::span<const float> shared_ffn_norm, int probes);

  // Per-slot checkpoint & flat parked-blob capture/restore (D2D / D2H / H2D).
  Glm5StateCheckpoint capture_checkpoint() const;
  void restore_checkpoint(const Glm5StateCheckpoint& ckpt);
  Glm5StateCheckpoint capture_checkpoint_slot(int slot) const;
  void restore_checkpoint_slot(int slot, const Glm5StateCheckpoint& ckpt);

  Glm5ParkedBlobLayout pack_slot_to_blob(int slot, void* dst_ptr, bool dst_is_vram) const;
  void unpack_slot_from_blob(int slot, const void* src_ptr, bool src_is_vram, const Glm5ParkedBlobLayout& layout,
                             std::span<const std::int32_t> tokens,
                             std::span<const std::int64_t> active_logical_positions, bool thermal_active,
                             std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> thermal_store);

  std::uint64_t park_weights(std::uint64_t target_free_bytes = 0);
  std::uint64_t evict_caches(std::uint64_t target_free_bytes = 0);

  int device_id() const noexcept { return device_id_; }
  int max_ctx() const noexcept { return max_ctx_; }
  int max_batch() const noexcept { return max_batch_; }
  int slot_dsa_cap() const noexcept { return slot_dsa_cap_; }
  bool thermal_enabled() const noexcept { return thermal_enabled_; }
  int thermal_vram_max_tokens() const noexcept { return thermal_vram_max_tokens_; }
  int thermal_vram_target_tokens() const noexcept { return thermal_vram_target_tokens_; }
  std::uint64_t thermal_host_ram_cap_bytes() const noexcept { return thermal_host_ram_cap_bytes_; }
  Glm5DsaStorageFormat kv_storage_format() const noexcept { return kv_storage_; }
  Glm5DsaStorageFormat indexer_storage_format() const noexcept { return indexer_storage_; }
  std::span<const std::int32_t> committed_tokens() const noexcept { return slots_[0].committed_tokens; }
  std::span<const std::int32_t> committed_tokens_slot(int slot) const;
  std::span<const std::int64_t> active_logical_positions_slot(int slot) const;
  int active_len_slot(int slot) const;
  bool slot_thermal_active(int slot) const;
  int slot_thermal_compactions(int slot) const;
  std::uint64_t slot_thermal_ram_bytes(int slot) const;
  std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> slot_thermal_store_clone(int slot) const;
  int tc_device_arch() const noexcept { return tc_ctx_ ? tc_ctx_->device_arch() : 0; }
  bool tc_bf16_active() const noexcept { return tc_ctx_ && tc_ctx_->tc_bf16_supported(); }
  bool blackwell_fp4_active() const noexcept { return tc_ctx_ && tc_ctx_->blackwell_fp4_supported(); }

  ingine::model::ResidencyReport residency_report() const;
  Glm5ExpertTierStats tier_stats() const noexcept;
  std::uint64_t peak_device_bytes() const noexcept { return peak_device_bytes_; }

 private:
  struct QuantDeviceTensor {
    ingine::DeviceBuffer buf;
    std::uint32_t type_id = 0;
  };

  struct HcHalfWeights {
    QuantDeviceTensor fn;
    ingine::DeviceBuffer base;
    ingine::DeviceBuffer scale;
  };

  struct LayerWeights {
    bool is_kda = false;
    bool is_dense_ffn = false;
    int ff_exp = 0;

    HcHalfWeights hc_attn;
    ingine::DeviceBuffer attn_norm;

    // KDA weights
    QuantDeviceTensor attn_q;
    QuantDeviceTensor attn_k;
    QuantDeviceTensor attn_v;
    ingine::DeviceBuffer conv_q;
    ingine::DeviceBuffer conv_k;
    ingine::DeviceBuffer conv_v;
    QuantDeviceTensor ssm_f_a;
    QuantDeviceTensor ssm_f_b;
    ingine::DeviceBuffer ssm_dt_bias;
    ingine::DeviceBuffer ssm_a;
    QuantDeviceTensor ssm_beta;
    QuantDeviceTensor ssm_g_a;
    QuantDeviceTensor ssm_g_b;
    ingine::DeviceBuffer ssm_norm;

    // DSA / NoPE-MLA weights
    QuantDeviceTensor attn_q_a;
    ingine::DeviceBuffer attn_q_a_norm;
    QuantDeviceTensor attn_q_b;
    QuantDeviceTensor attn_kv_a_mqa;
    ingine::DeviceBuffer attn_kv_a_norm;
    QuantDeviceTensor attn_k_b;
    QuantDeviceTensor attn_v_b;
    QuantDeviceTensor idx_q_b;
    QuantDeviceTensor idx_k;
    ingine::DeviceBuffer idx_k_norm_w;
    ingine::DeviceBuffer idx_k_norm_b;
    QuantDeviceTensor idx_gate;
    ingine::DeviceBuffer idx_ape;
    QuantDeviceTensor idx_proj;

    QuantDeviceTensor attn_output;

    HcHalfWeights hc_ffn;
    ingine::DeviceBuffer ffn_norm;

    // Dense FFN weights
    QuantDeviceTensor ffn_gate;
    QuantDeviceTensor ffn_up;
    QuantDeviceTensor ffn_down;

    // MoE + shared expert weights
    QuantDeviceTensor ffn_gate_inp;
    ingine::DeviceBuffer exp_probs_b;
    ingine::DeviceBuffer ffn_gate_exps;  // Phase 1 FP32 fallback only when expert_tier_ == nullptr
    ingine::DeviceBuffer ffn_up_exps;
    ingine::DeviceBuffer ffn_down_exps;
    QuantDeviceTensor ffn_gate_shexp;
    QuantDeviceTensor ffn_up_shexp;
    QuantDeviceTensor ffn_down_shexp;
  };

  struct LayerState {
    // KDA state
    ingine::DeviceBuffer S;
    ingine::DeviceBuffer conv_q;
    ingine::DeviceBuffer conv_k;
    ingine::DeviceBuffer conv_v;

    // DSA state
    ingine::DeviceBuffer c_kv;
    ingine::DeviceBuffer ik;
    ingine::DeviceBuffer ig;
    ingine::DeviceBuffer pooled_k;
  };

  struct SlotState {
    std::vector<LayerState> layers;
    std::vector<std::int32_t> committed_tokens;
    std::vector<std::int64_t> active_logical_positions;
    int active_len = 0;
    bool thermal_active = false;
    int thermal_compactions = 0;
    std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> thermal_store;
  };

  void validate_common_and_alloc_slots();
  void init_from_gguf(const Glm5GgufSet& set);
  void init_from_safetensors(const Glm5SafetensorsSet& set);
  void ensure_scratch(int T, int total_pools, int logits_rows_needed);
  void release_scratch();
  void update_peak_device_bytes() noexcept;
  void check_slot_id(int slot) const;
  void run_linear_dev(const QuantDeviceTensor& w, const float* x, float* y, int rows, int out_dim, int in_dim);
  void compact_slot_thermal_if_needed(int slot, int incoming_T);
  void upload_tokens_pinned_async(std::span<const std::int32_t> tokens);
  std::vector<float> download_logits_pinned(std::size_t count);

  ingine::DeviceBuffer upload_f32_tensor(const Glm5GgufSet& set, const std::string& name);
  QuantDeviceTensor upload_weight_matrix(const Glm5GgufSet& set, const std::string& name);

  ingine::DeviceBuffer upload_st_f32_vec(std::span<const float> host);
  ingine::DeviceBuffer upload_st_f32_tensor(const Glm5SafetensorsSet& set, std::string_view name);
  QuantDeviceTensor upload_st_bf16_vec(std::span<const std::uint16_t> host);
  QuantDeviceTensor upload_st_matrix_exact(const Glm5SafetensorsSet& set, std::string_view tensor_name);
  QuantDeviceTensor upload_st_proj(const Glm5SafetensorsSet& set, std::string_view proj_prefix, int expected_out_dim,
                                   int expected_in_dim);

  std::vector<float> forward_chunk_impl(int slot, std::span<const std::int32_t> tokens, bool last_token_only,
                                        bool compute_logits, Glm5ForwardTrace* trace,
                                        const Glm5RouteOverrideSpec* route_overrides);

  Glm5Config cfg_;
  Glm5RunnerConfig rcfg_;
  int device_id_ = 0;
  int max_ctx_ = 0;
  int max_batch_ = 1;
  int slot_dsa_cap_ = 0;
  bool thermal_enabled_ = false;
  int thermal_vram_max_tokens_ = 0;
  int thermal_vram_target_tokens_ = 0;
  std::uint64_t thermal_host_ram_cap_bytes_ = kGlm5DefaultThermalHostRamCapBytes;
  Glm5DsaStorageFormat kv_storage_ = Glm5DsaStorageFormat::FP32;
  Glm5DsaStorageFormat indexer_storage_ = Glm5DsaStorageFormat::FP32;
  bool quantized_weights_ = false;
  int max_cells_ = 0;
  int max_ff_exp_ = 0;
  cudaStream_t stream_ = nullptr;
  std::unique_ptr<Glm5TcContext> tc_ctx_;

  QuantDeviceTensor token_embd_;
  ingine::DeviceBuffer output_norm_;
  QuantDeviceTensor output_weight_;
  std::vector<LayerWeights> layers_;
  std::vector<SlotState> slots_;
  std::unique_ptr<Glm5ExpertTierManager> expert_tier_;

  // Reusable scratch buffers
  int scratch_T_cap_ = 0;
  int scratch_pool_cap_ = 0;
  int scratch_logits_rows_cap_ = 0;
  ingine::DeviceBuffer d_tokens_;
  ingine::DeviceBuffer d_R_a_;
  ingine::DeviceBuffer d_R_b_;
  ingine::DeviceBuffer d_hc_flat_;
  ingine::DeviceBuffer d_hc_mixes_;
  ingine::DeviceBuffer d_hc_pre_;
  ingine::DeviceBuffer d_hc_post_;
  ingine::DeviceBuffer d_hc_comb_;
  ingine::DeviceBuffer d_mixed_;
  ingine::DeviceBuffer d_normed_;
  ingine::DeviceBuffer d_block_out_;
  ingine::DeviceBuffer d_q_proj_;
  ingine::DeviceBuffer d_k_proj_;
  ingine::DeviceBuffer d_v_proj_;
  ingine::DeviceBuffer d_q_conv_;
  ingine::DeviceBuffer d_k_conv_;
  ingine::DeviceBuffer d_v_conv_;
  ingine::DeviceBuffer d_fa_;
  ingine::DeviceBuffer d_g1_;
  ingine::DeviceBuffer d_beta_;
  ingine::DeviceBuffer d_kda_o_;
  ingine::DeviceBuffer d_ga_;
  ingine::DeviceBuffer d_g2_;
  ingine::DeviceBuffer d_kda_normed_;
  ingine::DeviceBuffer d_qr_proj_;
  ingine::DeviceBuffer d_qr_;
  ingine::DeviceBuffer d_q_mla_;
  ingine::DeviceBuffer d_kv_proj_;
  ingine::DeviceBuffer d_kv_cmpr_;
  ingine::DeviceBuffer d_q_abs_;
  ingine::DeviceBuffer d_iq_;
  ingine::DeviceBuffer d_ik_proj_;
  ingine::DeviceBuffer d_ik_;
  ingine::DeviceBuffer d_ig_;
  ingine::DeviceBuffer d_idx_weights_;
  ingine::DeviceBuffer d_idx_scores_;
  ingine::DeviceBuffer d_pool_used_;
  ingine::DeviceBuffer d_cell_counts_;
  ingine::DeviceBuffer d_cell_indices_;
  ingine::DeviceBuffer d_attn_logits_;
  ingine::DeviceBuffer d_kqv_out_;
  ingine::DeviceBuffer d_ffn_gate_;
  ingine::DeviceBuffer d_ffn_up_;
  ingine::DeviceBuffer d_ffn_act_;
  ingine::DeviceBuffer d_moe_logits_;
  ingine::DeviceBuffer d_moe_probs_;
  ingine::DeviceBuffer d_moe_biased_;
  ingine::DeviceBuffer d_topk_ids_;
  ingine::DeviceBuffer d_topk_weights_;
  ingine::DeviceBuffer d_exp_hidden_;
  ingine::DeviceBuffer d_moe_out_;
  ingine::DeviceBuffer d_shexp_out_;
  ingine::DeviceBuffer d_logits_;

  // Reusable pinned host staging buffers for low-overhead decode token H2D / logits D2H.
  std::size_t h_tokens_cap_ = 0;
  ingine::MappedHostBuffer h_tokens_pinned_;
  std::size_t h_logits_cap_ = 0;
  ingine::MappedHostBuffer h_logits_pinned_;

  std::uint64_t fixed_weights_device_bytes_ = 0;
  std::uint64_t state_device_bytes_ = 0;
  std::uint64_t scratch_device_bytes_ = 0;
  std::uint64_t mmap_backed_bytes_ = 0;
  std::uint64_t peak_device_bytes_ = 0;
};

}  // namespace ingine::glm5
