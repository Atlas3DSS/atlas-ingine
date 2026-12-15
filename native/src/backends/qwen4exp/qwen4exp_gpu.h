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
#include "ingine/loop_detector.h"
#include "ingine/model_backend.h"
#include "ingine/qsa_sidecar.h"
#include "ingine/stop_channel.h"
#include "ingine/thermal_kv_multi.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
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
  // Opt-in 4-bit symmetric Q4_0 K/V cache (3.56x smaller than BF16; requires head_dim == 256; also INGINE_QWEN4EXP_KV_Q4=1).
  bool kv_q4 = false;
  // Zero-FLOP & fused CUDA runtime paths (all 0-ULP or <1e-5 vs fallback, with explicit env kill switches):
  bool use_qsa_k_only_below_2k = true;  // INGINE_QWEN4EXP_QSA_K_ONLY_BELOW_2K=0
  bool use_qsa_pooled_cache = true;     // INGINE_QWEN4EXP_QSA_POOLED_CACHE=0
  bool use_qsa_splitk = true;           // INGINE_QWEN4EXP_QSA_SPLITK=0
  bool use_fused_ple_kv = true;         // INGINE_QWEN4EXP_FUSED_PLE_KV=0
  bool use_ple_conv_ring = true;        // INGINE_QWEN4EXP_PLE_CONV_RING=0
  bool use_fused_in_proj_ba = true;     // INGINE_QWEN4EXP_FUSED_IN_PROJ_BA=0
  bool use_gdn_conv_ring = true;        // INGINE_QWEN4EXP_GDN_CONV_RING=0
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
  // Optional cap in bytes for the host RAM decoded-F32 PLE row cache
  // (0 = default 524,288 rows / ~320 MiB at ple_head_dim=160).
  // Allocations <= 512 MiB use pinned cudaHostAlloc; larger caps fall back to pageable
  // host RAM and stage hits through the pinned PLE H2D ring before async GPU copies.
  std::uint64_t ple_cache_bytes = 0;
  // Optional startup Room-B PLE overlay file (.pleovl binary or .json).
  std::filesystem::path ple_overlay_path;
  // Unified N-Gram acceleration / memory policy (Auto | ForceOn | ForceOff) and explicit kind override.
  ingine::ngram::PolicyMode ngram_policy = ingine::ngram::PolicyMode::Auto;
  std::optional<ingine::ngram::NGramBackendKind> ngram_kind;
  // Optional Qwen 4 loop overrides (-1 / 0 = preserve model checkpoint config, which defaults 0, 0, 1 on QNF).
  int loop_start_layer = -1;
  int loop_end_layer = -1;
  int loop_passes = 0;
  // Optional QSA sparse-decode budget and policy overrides (-1 = preserve checkpoint config; 0 = Full Dense override).
  int qsa_top_k = -1;
  int qsa_sink_tokens = 0;
  int qsa_local_tokens = 0;
  std::string qsa_widen_schedule;
  // Multi-session conversation parking budgets (bytes; 0 = disabled).
  std::uint64_t park_vram_bytes = 0;
  std::uint64_t park_host_bytes = 0;
  // Model-agnostic lossless O(1) suffix n-gram speculative drafting (default ForceOff = 0-ULP baseline).
  ingine::model::NgramDraftConfig ngram_draft{};
  std::optional<ingine::model::CheckpointPinSpec> expected_pins;
};

struct Qwen4ExpGpuLoadStats {
  double load_ms = 0.0;
  std::uint64_t dense_device_bytes = 0;
  std::uint64_t expert_device_bytes = 0;
  std::uint64_t expert_cache_slots = 0;
  std::uint64_t ple_cache_slots = 0;
  std::uint64_t ple_cache_bytes = 0;
  bool ple_mmap_active = false;
  std::uint64_t ple_mmap_bytes = 0;
  bool ple_cache_pinned = false;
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

struct Qwen4ExpThermalConfig {
  ingine::thermal_multi::SparseRopeMode rope_mode = ingine::thermal_multi::SparseRopeMode::CompactSlotPos;
  int vram_max_tokens = 24576;      // active physical KV slot ceiling during streaming (must leave query headroom <= max_ctx)
  int vram_target_tokens = 16384;   // post-compaction active KV watermark
  int n_sinks = 64;                 // pinned leading sink tokens
  int recent_tail = 4096;           // recent tail preserved during compaction & query splice
  int micro_page_tokens = 256;      // tokens per DeepMetal Q4_0 parked micro-page
  int rehydrate_top_k = 8;          // top-K primary pages retrieved (+ optional P+1 continuation halo)
  int max_query_probe_tokens = 32;  // tail query tokens tapped for pre-RoPE Q probe
  bool async_compaction = true;     // overlap Q4_0 host packing with subsequent GPU prefill chunks (0-ULP bit-exact)
  ingine::thermal_multi::MultiRetrievalOptions retrieval{};
  std::uint64_t host_ram_cap_bytes = ingine::thermal_multi::kDefaultHostRamCapBytes;
  ingine::model::StopChannelConfig stop_channel{};
  ingine::model::LoopDetectorConfig loop_guard{};
};

struct Qwen4ExpThermalStats {
  std::int64_t logical_tokens_streamed = 0;
  int active_vram_tokens = 0;
  std::int64_t parked_ram_tokens = 0;
  int compactions = 0;
  int pages_parked = 0;
  int pages_rehydrated = 0;
  int tokens_rehydrated = 0;
  std::uint64_t parked_ram_bytes = 0;
  double stream_prefill_ms = 0.0;
  double compact_ms = 0.0;
  double async_park_ms = 0.0;
  double async_wait_ms = 0.0;
  double query_probe_ms = 0.0;
  double retrieve_ms = 0.0;
  double rehydrate_splice_ms = 0.0;
  double query_answer_prefill_ms = 0.0;
  double decode_ms = 0.0;
  int finite_decode_steps = 0;
  int nonfinite_decode_steps = 0;
  std::vector<ingine::thermal_multi::MultiRetrievalHit> retrieved_hits;
  ingine::thermal_multi::MultiRetrievalStats retrieval_stats;
  ingine::thermal_multi::MultiMemoryFootprint footprint;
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
  // Captures a compact recurrent/conv snapshot (0 B KV copy) at committed_tokens().size() for O(1) truncate().
  void save_recurrent_snapshot();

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
  [[nodiscard]] std::size_t ple_cache_slots() const noexcept;
  [[nodiscard]] std::uint64_t ple_cache_bytes() const noexcept;
  [[nodiscard]] bool supports_ple_overlay() const override;
  [[nodiscard]] ingine::model::PleOverlayStatus ple_overlay_status() const override;
  [[nodiscard]] ingine::ngram::NGramCapabilities ngram_capabilities() const override;
  [[nodiscard]] ingine::ngram::NGramTelemetry ngram_telemetry() const override;
  ingine::model::PleOverlayStatus install_ple_overlay_json(std::string_view json_body) override;
  ingine::model::PleOverlayStatus install_ple_overlay_binary(std::span<const std::uint8_t> bytes) override;
  [[nodiscard]] std::optional<std::vector<std::uint8_t>> export_ple_overlay_binary() const override;
  ingine::model::PleOverlayStatus clear_ple_overlay() override;
  void load_ple_overlay_file(const std::filesystem::path& path);
  [[nodiscard]] ingine::QsaDecodeStats qsa_decode_stats() const override;
  [[nodiscard]] bool supports_qsa_widen() const override { return true; }
  [[nodiscard]] std::uint64_t last_widen_snapshot_device_bytes() const noexcept;
  [[nodiscard]] std::uint64_t session_kv_cache_device_bytes(const Qwen4ExpGpuSession* session = nullptr) const noexcept;
  void reset_qsa_decode_stats() noexcept;
  void set_qsa_top_k_override(std::optional<int> budget_tokens);

  // Deterministic Widen-on-Fail QSA decode ladder (e.g. 128 -> 512 -> 2048 -> dense):
  //   Prefills prompt[0..S-2] once, snapshots ONLY compact recurrent/conv states (ple_conv, gdn_conv, gdn_rec;
  //   zero GPU KV prefix duplication — decode retries truncate committed_tokens & idx_k_pooled_valid_blocks in place),
  //   and escalates ONLY when `is_verifiable == true` and `verifier_fn` returns Fail. On unverifiable prompts,
  //   executes only the initial rung with `widen_fires == 0` and never invokes `verifier_fn`.
  ingine::QsaWidenAuditTrace generate_with_qsa_widen(
      std::span<const std::int32_t> prompt_ids, int max_new_tokens, const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids, bool is_verifiable,
      const std::function<std::string(std::span<const std::int32_t>)>& detokenize_fn,
      const std::function<ingine::QsaVerifyOutcome(const std::string&)>& verifier_fn,
      const ingine::QsaWidenSchedule* schedule_override = nullptr, Qwen4ExpGpuSession* session = nullptr,
      std::vector<std::int32_t>* out_generated_tokens = nullptr,
      ingine::model::GenerateStats* out_stats = nullptr);

  // ingine::model::Generator QSA Widen-on-Fail virtual hook (used by ChatServer HTTP serving).
  ingine::QsaWidenAuditTrace generate_with_qsa_widen(
      const ingine::model::Prompt& prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids, bool is_verifiable,
      const std::function<std::string(std::span<const std::int32_t>)>& detokenize_fn,
      const std::function<ingine::QsaVerifyOutcome(const std::string&)>& verifier_fn,
      const ingine::QsaWidenSchedule* schedule_override,
      std::vector<std::int32_t>* out_generated_tokens,
      ingine::model::GenerateStats* out_stats) override;

  // ingine::model::Generator
  std::string model_id() const override;
  std::string model_family() const override { return "qwen4exp"; }
  int max_model_len() const override;
  bool supports_logit_masker() const override { return true; }
  bool supports_kv_rollback() const override { return false; }  // Qwen4Exp lacks arbitrary KV truncate rollback
  bool handles_loop_guard_internally() const override { return true; }
  ingine::model::NgramDraftPolicy ngram_draft_policy() const override;
  std::vector<ingine::model::KvCacheMode> supported_kv_cache_modes() const override {
    return {ingine::model::KvCacheMode::PerPass};
  }
  int loop_passes() const override { return config().loop_passes; }
  ingine::model::PrefixCacheStats cache_stats() const override;

  // Zone-1/2/3 representation tap hooks + batched embedding interface (/v1/embeddings; reuses dedicated embed_session).
  bool supports_embeddings() const override { return true; }
  int embedding_dim() const override { return config().hidden_size; }
  int tap_embedding_dim() const override { return config().hidden_size; }
  int num_tap_layers() const override { return config().total_visits(); }
  ingine::model::EmbeddingResult embed(const ingine::model::EmbeddingRequest& req) override;

  using ingine::model::ModelBackend::generate;
  ingine::model::GenerateStats generate(std::span<const std::int32_t> prompt, int max_new_tokens,
                                        const ingine::model::Sampling& sampling,
                                        std::span<const std::int32_t> stop_ids,
                                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override;
  ingine::model::GenerateStats generate(const ingine::model::Prompt& prompt, int max_new_tokens,
                                        const ingine::model::Sampling& sampling,
                                        std::span<const std::int32_t> stop_ids,
                                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override;
  ingine::model::GenerateStats generate(const ingine::model::Prompt& prompt, int max_new_tokens,
                                        const ingine::model::Sampling& sampling,
                                        std::span<const std::int32_t> stop_ids,
                                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                                        const ingine::model::PrefillCallback& on_prefill) override;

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

  // Visit-indexed Zone-1/2/3 representation tap execution (zero overhead when on_tap == nullptr).
  void forward_chunk_with_taps(Qwen4ExpGpuSession& session, std::span<const std::int32_t> token_ids,
                               const Qwen4ExpVisitTapCallback& on_tap, bool compute_last_logits = false,
                               std::vector<float>* last_logits_out = nullptr, int stop_visit = -1,
                               std::vector<float>* final_hidden_out = nullptr);

  // Phase 2b Thermal KV / DeepMetal v3 streaming prefill + query-time pre-RoPE retrieval & rehydration.
  // Requires `options.kv_bf16 == true`. Supports arbitrary logical lengths (64K -> 5M+) inside bounded
  // physical KV VRAM (`cfg.vram_max_tokens <= max_ctx`) including QSA `idx_k` parking/compaction/rehydration.
  void stream_prefill_thermal(Qwen4ExpGpuSession& session, std::span<const std::int32_t> tokens,
                              const Qwen4ExpThermalConfig& cfg,
                              ingine::thermal_multi::DeepMetalMultiStore& store,
                              Qwen4ExpThermalStats& stats, bool reset_first = true);

  void rehydrate_and_generate_thermal(Qwen4ExpGpuSession& session, std::span<const std::int32_t> query_tokens,
                                      int max_new_tokens, std::span<const std::int32_t> stop_ids,
                                      const Qwen4ExpThermalConfig& cfg,
                                      const ingine::thermal_multi::DeepMetalMultiStore& store,
                                      std::vector<std::int32_t>& out_tokens, Qwen4ExpThermalStats& stats);

  struct ThermalSessionSnapshot {
    bool thermal_active = false;
    std::int64_t thermal_logical_len = 0;
    int thermal_active_len = 0;
    std::vector<std::int64_t> thermal_slot_logical_pos;
    std::vector<std::int64_t> thermal_slot_rope_pos;
    std::vector<std::int32_t> thermal_slot_token_ids;
    std::vector<std::int32_t> ple_token_history;
    std::vector<std::int64_t> ple_conv_ring_pos;
    std::vector<std::vector<std::uint8_t>> k_active_bytes;
    std::vector<std::vector<std::uint8_t>> v_active_bytes;
    std::vector<std::vector<std::uint8_t>> idx_active_bytes;
    std::vector<std::vector<std::uint8_t>> ple_conv_bytes;
    std::vector<std::vector<std::uint8_t>> gdn_conv_bytes;
    std::vector<std::vector<std::uint8_t>> gdn_rec_bytes;
    std::uint64_t total_bytes = 0;
    std::uint32_t state_crc32c = 0;
  };
  [[nodiscard]] ThermalSessionSnapshot snapshot_thermal_session(const Qwen4ExpGpuSession& session) const;
  void restore_thermal_session(Qwen4ExpGpuSession& session, const ThermalSessionSnapshot& snap) const;

 private:
  void forward_chunk_step_gpu(Qwen4ExpGpuSession& session, std::span<const std::int32_t> token_ids,
                              bool compute_last_logits, std::vector<float>* last_logits_out);
  void forward_chunk_step_impl(Qwen4ExpGpuSession& session, std::span<const std::int32_t> token_ids, int phys_pos,
                               std::int64_t rope_pos, bool update_committed_tokens, bool compute_last_logits,
                               std::vector<float>* last_logits_out, const std::vector<int>* full_visit_to_store_idx,
                               std::vector<std::vector<float>>* q_pre_rope_tap_out, std::size_t tap_row_offset,
                               bool use_slot_rope_pos_for_qsa,
                               const Qwen4ExpVisitTapCallback* on_visit_tap = nullptr, int stop_visit = -1,
                               std::vector<float>* final_hidden_out = nullptr,
                               std::vector<float>* all_logits_out = nullptr);
  friend class Qwen4ExpGpuSession;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  ingine::model::WorkerProfile profile_;
  Qwen4ExpGpuLoadStats load_stats_;
};

// Idempotent registration of ModelFamily::Qwen4Exp into ingine::model::BackendRegistry.
void register_qwen4exp_cuda_backend();

}  // namespace ingine::backends::qwen4exp
