#pragma once

#include "backends/qwen38/qwen38_backend.h"
#include "backends/qwen38/qwen38_config.h"
#include "backends/qwen38/qwen38_gate3_metrics.h"
#include "backends/qwen38/qwen38_manifest.h"
#include "ingine/loop_detector.h"
#include "ingine/model_backend.h"
#include "ingine/phase1_alpha_stage_a3.h"
#include "ingine/platos_key.h"
#include "ingine/qsa_sidecar.h"
#include "ingine/stop_channel.h"
#include "ingine/thermal_kv_multi.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ingine::backends::qwen38 {

enum class Qwen38ShifterMode : std::uint8_t {
  Off = 0,
  Sq4W4A8 = 1,          // SQ4-G8-A1S1 W4A8 (INT8 TC prefill + __dp4a decode + 6*RMS outlier protection)
  Shi4W4A8 = 2,         // SHI4-G8 W4A8 (INT8 TC prefill + __dp4a decode + 6*RMS outlier protection)
  Shi4E0M3_3P_Phased = 3,  // SHI4-G8 phased: SM120 E0M3 3-pass A4 on prefill (M>=16) + A8 on decode (M<16)
  Shi4E0M3_2P_Phased = 4,  // SHI4-G8 phased: SM120 E0M3 2-pass A4 on prefill (M>=16) + A8 on decode (M<16)
  Shi4E0M3_3P_All = 5,     // SHI4-G8 E0M3 3-pass A4 on all M (diagnostic)
  Shi4E0M3_2P_All = 6,     // SHI4-G8 E0M3 2-pass A4 on all M (diagnostic)
};

const char* to_string(Qwen38ShifterMode mode) noexcept;
Qwen38ShifterMode parse_qwen38_shifter_mode(const std::string& s);

struct Qwen38ShifterStats {
  Qwen38ShifterMode mode = Qwen38ShifterMode::Off;
  int fitted_projections = 0;
  int total_projections = 0;
  bool mlp_only = false;
  bool e0m3_active = false;
  std::uint32_t protection_cap = 0;
  int fit_iters = 0;
  double fit_ms = 0.0;
  std::uint64_t resident_bytes = 0;
  std::uint64_t workspace_bytes = 0;
  std::string prefill_route;
  std::string decode_route;
};

// Phase 1 Alpha Stage a6: Opt-in zero-spill 3.000 bpw Weyl-A2/8-gon LUT + PTQ-only WHT64 runtime mode.
// Default OFF -> Toggle-OFF bit-exact native BF16/FP8/NVFP4 dispatch with 0 bytes allocated.
struct Qwen38Phase1Alpha3BpwOptions {
  bool enabled = false;
  bool use_weyl_a2_codebook = true;  // true: 64-pt hexagonal Weyl-A2; false: 8-gon 64-pt
  bool use_wht64_ptq = true;         // PTQ-only orthonormal WHT64 rotation (strictly OFF on QAT/STE)
  bool mlp_only = false;             // false: all eligible layer projections (N>=64, K%64==0); true: MLP only
  int fused_gemv_max_m = 0;          // 0 => arch-optimal (SM120: 4, SM86/SM89: 8)
  bool streaming_load = false;       // true (opt-in at load): stream-quant BF16 directly via ~45MiB stage -> ~5.2GiB peak VRAM cut
};

struct Qwen38Phase1Alpha3BpwStats {
  bool enabled = false;
  bool use_weyl_a2_codebook = true;
  bool use_wht64_ptq = true;
  bool mlp_only = false;
  bool streaming_loaded = false;
  bool source_weights_released = false;
  int fused_gemv_max_m = 0;
  int quantized_projections = 0;
  int total_projections = 0;
  double quant_ms = 0.0;
  std::uint64_t original_bf16_bytes = 0;
  std::uint64_t resident_3bpw_bytes = 0;
  std::uint64_t vram_bytes_saved = 0;
};

// Phase 1 Alpha Stage a8: Live GPU KVarN (2026) per-channel variance-norm 3-bit full-attention KV
// (Attn-Sink(8) + Recent(64) BF16 + exact 3.000 bpe packed middle; default OFF -> 0-ULP Toggle-OFF).
struct Qwen38Phase1AlphaKVarNStats {
  bool enabled = false;
  int attn_sink_tokens = 8;
  int recent_fp16_tokens = 64;
  int quant_bits = 3;
  int last_seq_len = 0;
  int last_mid_start = 0;
  int last_mid_end = 0;
  std::uint64_t pack_events = 0;
  double last_pack_ms = 0.0;
  std::uint64_t active_bf16_kv_bytes = 0;
  std::uint64_t active_kvarn_kv_bytes = 0;
  double active_kv_compression_ratio = 1.0;
  std::uint64_t packed_arena_bytes = 0;
};

struct Qwen38TcSm120DispatchStats {
  bool enabled = false;
  std::uint64_t target_nvfp4_calls = 0;
  std::uint64_t target_fp8_calls = 0;
};

struct Qwen38DenseLoadOptions {
  std::filesystem::path model_dir;
  int max_ctx = 4224;             // physical VRAM KV slot capacity
  int logical_max_ctx = 0;        // logical max context (0 => max_ctx; up to 5M in Thermal KV mode)
  int prefill_chunk = 256;
  bool verify_pins = true;
  bool use_calibrated_fp8 = true;
  bool prefix_cache = true;
  bool pre_suffix_checkpoint = true;
  bool use_fast_attn = true;
  bool use_tc_prefill = true;     // cuBLASLt BF16-dequant TensorCore prefill for m >= 16 (SM >= 80, auto-guarded)
  bool allow_tc_sm120 = true;     // native Blackwell sm_120a TensorCore MMA (FP8 m16n8k32 + NVFP4 m16n8k16)
  bool use_chunkwise_gdn = true;  // Phase 3 WY + cuBLASLt batched FP32 GDN prefill for m >= 16 (exact CUBLAS_COMPUTE_32F)
  int max_batch = 1;              // Phase 4 continuous batching + chunked-prefill interleaving slots (1..32)
  bool use_attn_tc = true;        // Phase 4 tiled cuBLASLt FlashAttention-2 prefill (SM>=80 BF16, SM70 FP16)
  bool use_gpu_thermal_pack = true;  // Phase 4 GPU-direct Tier-0 VRAM Thermal Q4_0 + H256 + CRC32C compaction
  bool use_gpu_thermal_rehyd = true;  // Phase 5 GPU-direct Tier-0 VRAM Thermal Q4_0 + H256 + CRC32C rehydration
  bool use_fp8_prefill = true;        // Phase 5 native cuBLASLt FP8 E4M3 prefill on SM >= 89 (auto-fallback to BF16)
  bool use_gdn_tf32 = true;           // Phase 5 TF32 TensorCore GDN WY batched GEMMs on SM >= 80 (SM70 stays FP32)
  bool use_decode_graph = true;       // Phase 5 CUDA Graph capture for batched decode (B < 16; INGINE_QWEN38_DECODE_GRAPH=0 off)
  bool use_fused_in_proj_ba = true;   // Fused BF16 in_proj_a+in_proj_b GEMV across GDN layers (INGINE_QWEN38_FUSED_IN_PROJ_BA=0 off)
  bool use_gdn_conv_ring = true;      // Coalesced zero-copy 3-tap GDN conv1d ring (INGINE_QWEN38_GDN_CONV_RING=0 off)
  int park_mb = 0;                // Tier-0 VRAM conversation parking + cold Q4 pool MiB (-1 auto, 0 off, >0 cap)
  int park_host_mb = 0;           // Tier-1 pinned host RAM conversation parking MiB (0 off, >0 cap)
  bool kv_fp8 = false;            // Native FP8 E4M3 full-attention active & parked KV cache (half VRAM/bandwidth)
  bool use_park_gdn_int8 = true;  // Per-(head,k) INT8 GDN recurrent-state compression (~3.88x smaller at v_dim=128; conv+KV separate)
  bool thermal_enabled = false;   // Phase 2 H256 rotated Q4_0 Thermal KV overflow (up to 5M logical context)
  bool auto_size_dense_window = false;  // Scale hot dense window from free VRAM; escalate to Thermal only on overflow
  int dense_vram_max_tokens = 0;  // When > 0, active dense window ceiling before Thermal overflow triggers
  int thermal_vram_max_tokens = kQwen38DefaultThermalVramMax;
  int thermal_vram_target_tokens = kQwen38DefaultThermalVramTarget;
  int thermal_q_tail_tokens = kQwen38DefaultThermalQTail;
  int thermal_checkpoint_stride = 4096;          // Phase 3 intermediate GDN+Thermal block-boundary checkpoint stride (<=0 off)
  int thermal_max_intermediate_checkpoints = 2;  // Phase 3 max trailing intermediate checkpoints saved per prompt (0 off)
  std::uint64_t thermal_host_ram_cap_bytes = ingine::thermal_multi::kDefaultHostRamCapBytes;
  std::string revision = "482ca0f";
  int device_id = 0;
  std::optional<ingine::model::CheckpointPinSpec> expected_pins;
  std::filesystem::path platos_key;
  std::filesystem::path platos_key_metadata;
  std::filesystem::path qsa_sidecar;
  int qsa_top_k = ingine::kQsaDefaultTopKTokens;
  int qsa_block_size = 0;  // 0 => sidecar metadata / default 4
  int qsa_sink_tokens = ingine::kQsaDefaultSinkTokens;
  int qsa_local_tokens = ingine::kQsaDefaultLocalTokens;
  std::string qsa_widen_schedule;
  ingine::model::NgramDraftConfig ngram_draft;
  ingine::phase1::TelescopingSpecCollarConfig phase1_telescoping_collar{};
  ingine::phase1::KVarN3BitKvPolicy phase1_kvarn_kv{};
  Qwen38Phase1Alpha3BpwOptions phase1_3bpw{};
};

struct Qwen38DenseLoadStats {
  double cold_manifest_sha_ms = 0.0;
  double cold_safetensors_load_ms = 0.0;
  std::uint64_t weights_device_bytes = 0;
  std::uint64_t state_device_bytes = 0;
  std::uint64_t scratch_device_bytes = 0;
  std::uint64_t peak_vram_bytes = 0;
  std::uint64_t host_rss_bytes = 0;
  bool pins_verified = false;
  bool tc_prefill_active = false;
  bool tc_sm120_enabled = false;
  int tc_sm120_repacked_nvfp4 = 0;
  int tc_sm120_repacked_fp8 = 0;
  std::uint64_t tc_sm120_repack_peak_vram_bytes = 0;
  std::uint64_t park_vram_budget_bytes = 0;
  std::uint64_t park_host_budget_bytes = 0;
};

struct Qwen38GemmParityReport {
  float nvfp4_max_abs = 0.0f;
  float fp8_cal_max_abs = 0.0f;
  float bf16_max_abs = 0.0f;
  float batch_invariance_max_abs = 0.0f;
  float gdn_prefill_vs_step_max_abs = 0.0f;
  float gdn_batch_invariance_max_abs = 0.0f;
  float attn_fast_vs_ref_max_abs = 0.0f;
  float attn_batch_invariance_max_abs = 0.0f;
  bool passed = false;
};

struct Qwen38ThermalConfig {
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

struct Qwen38ThermalStats {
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
  double compact_gpu_ms = 0.0;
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

class Qwen38DenseBackend;

class Qwen38DenseSession final : public ingine::model::BackendSession {
 public:
  ~Qwen38DenseSession() override;

  void reset() override;
  std::size_t state_bytes() const noexcept override;
  std::span<const std::int32_t> committed_tokens() const noexcept override;
  std::span<const std::uint8_t> committed_token_mask() const noexcept override;
  const ingine::model::BackendStateIdentity& identity() const noexcept override;
  void truncate(std::size_t new_token_count) override;
  std::size_t restorable_prefix_len(std::size_t max_prefix_len) const noexcept override;
  bool try_restore_prefix(std::size_t prefix_len) override;

  // Test/telemetry helpers for Gate 3 checkpoint inspection and capacity control.
  [[nodiscard]] const Qwen38CheckpointIndex& checkpoint_index() const noexcept;
  [[nodiscard]] std::uint64_t saved_checkpoint_bytes() const noexcept;
  [[nodiscard]] std::uint64_t last_restore_bytes() const noexcept;
  [[nodiscard]] double last_restore_seconds() const noexcept;
  [[nodiscard]] double last_reset_ms() const noexcept;
  int save_checkpoint();
  std::optional<std::uint64_t> evict_one_checkpoint();
  std::uint64_t evict_checkpoints();

 private:
  friend class Qwen38DenseBackend;
  explicit Qwen38DenseSession(Qwen38DenseBackend& owner, std::size_t max_checkpoints = 4,
                              int kv_capacity_override = 0);

  struct StateImpl;
  Qwen38DenseBackend& owner_;
  std::unique_ptr<StateImpl> state_;
};

class Qwen38DenseBackend final : public ingine::model::ModelBackend {
 public:
  explicit Qwen38DenseBackend(const Qwen38DenseLoadOptions& options);
  ~Qwen38DenseBackend() override;

  Qwen38DenseBackend(const Qwen38DenseBackend&) = delete;
  Qwen38DenseBackend& operator=(const Qwen38DenseBackend&) = delete;

  // Lightweight unit check comparing batched FP32 GEMM + GDN exact recurrent prefill against M=1 and Gate 1 kernels.
  static Qwen38GemmParityReport self_check_gemm_parity(int device_id = 0);
  static void self_check_phase5_proj_guards(int device_id = 0);

  // Shifter Quant (yufenghuang/shifter Apache-2.0) runtime integration (#984).
  // Re-quantizes eligible loaded linear projections (K % 512 == 0, N % 128 == 0) calibration-free on GPU
  // without reloading weights from disk; pass Off to restore native Atlas Elastic/FP8/BF16 dispatch.
  static bool shifter_quant_compiled_in() noexcept;
  Qwen38ShifterStats configure_shifter_mode(Qwen38ShifterMode mode, int fit_iters = 4, bool mlp_only = false,
                                            std::uint32_t protection_cap = 16, float a4_clipping_factor = 1.0f);
  [[nodiscard]] const Qwen38ShifterStats& shifter_stats() const noexcept;

  // Phase 1 Alpha Stage a6/a8 runtime controls (default OFF -> Toggle-OFF bit-exact restoration).
  Qwen38Phase1Alpha3BpwStats configure_phase1_alpha_3bpw_mode(const Qwen38Phase1Alpha3BpwOptions& options);
  [[nodiscard]] const Qwen38Phase1Alpha3BpwStats& phase1_alpha_3bpw_stats() const noexcept;
  void configure_phase1_telescoping_collar(const ingine::phase1::TelescopingSpecCollarConfig& cfg);
  [[nodiscard]] const ingine::phase1::TelescopingSpecCollarConfig& phase1_telescoping_collar() const noexcept;
  Qwen38Phase1AlphaKVarNStats configure_phase1_kvarn_kv(const ingine::phase1::KVarN3BitKvPolicy& policy);
  [[nodiscard]] const Qwen38Phase1AlphaKVarNStats& phase1_kvarn_kv_stats() const noexcept;
  // Audit helper: overwrites BF16 middle KV slots [mid_start, mid_end) with quiet NaN (0x7fc0) to prove
  // decode reads 100% real packed 3-bit KVarN KV (0 BF16 middle reads).
  void poison_bf16_kvarn_middle_nan_for_audit(Qwen38DenseSession* session = nullptr);

  [[nodiscard]] const Qwen38Manifest& manifest() const noexcept;
  [[nodiscard]] const Qwen38Config& config() const noexcept { return manifest().config; }
  [[nodiscard]] const Qwen38DenseLoadStats& load_stats() const noexcept { return load_stats_; }

  // ingine::model::Generator
  std::string model_id() const override;
  std::string model_family() const override { return "qwen3_5"; }
  std::string backend_name() const override;
  std::string device_arch() const override;
  int max_model_len() const override;
  bool elastic_kv_enabled() const override;
  int dense_max_model_len() const override;
  ingine::model::ElasticKvAdmission check_kv_admission(int prompt_tokens, int max_new_tokens = 1) const override;
  bool supports_logit_masker() const override { return true; }
  bool supports_kv_rollback() const override { return false; }
  bool handles_loop_guard_internally() const override { return true; }
  ingine::model::NgramDraftPolicy ngram_draft_policy() const override;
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
  ingine::model::GenerateStats warm_start(const ingine::model::Prompt& prompt,
                                          const ingine::model::Sampling& sampling) override;
  bool supports_embeddings() const override { return true; }
  int embedding_dim() const override { return config().hidden_size; }
  int num_tap_layers() const override { return config().num_hidden_layers; }
  bool has_platos_key() const override;
  int platos_key_out_dim() const override;
  std::string platos_key_tap_spec() const override;
  std::shared_ptr<const PlatosKey> platos_key() const override;
  ingine::model::EmbeddingResult embed(const ingine::model::EmbeddingRequest& req) override;

  // ingine::model::ModelBackend
  const ingine::model::BackendCapabilities& capabilities() const override { return profile_.capabilities; }
  const ingine::model::WorkerProfile& worker_profile() const override { return profile_; }
  const ingine::model::BackendStateIdentity& state_identity() const override { return profile_.state_identity; }
  void reset_session() override;

  std::unique_ptr<ingine::model::BackendSession> create_session() override;
  ingine::model::BackendSession* acquire_session(int slot = 0) override;
  void release_session(int slot = 0) override;

  // ingine::model::Generator continuous batching & chunked-prefill interleaving (Phase 4)
  int max_batch_size() const override;
  bool supports_chunked_prefill() const override;
  bool can_admit_slot(int prompt_tokens, int max_new_tokens) const override;
  bool can_admit_slot(const ingine::model::Prompt& prompt, int max_new_tokens,
                      const ingine::model::Sampling& sampling) const override;
  int begin_slot_prefill(const ingine::model::Prompt& prompt, int max_new_tokens,
                         const ingine::model::Sampling& sampling) override;
  int slot_prefill_remaining_tokens(int slot) const override;
  int slot_max_new_tokens(int slot, int requested_max_new) const override;
  bool step_slot_prefill(int slot, std::int32_t& first_token, ingine::model::GenerateStats& stats) override;
  bool step_slot_prefill_budget(int slot, int max_chunk_tokens, std::int32_t& first_token,
                                ingine::model::GenerateStats& stats) override;
  int start_slot(const ingine::model::Prompt& prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
                 std::int32_t& first_token, ingine::model::GenerateStats& stats) override;
  void step_slots(std::span<const ingine::model::BatchSlotStep> inputs,
                  std::span<std::int32_t> out_tokens) override;
  void release_slot(int slot) override;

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

  // Session-targeted helpers and reuse telemetry for Gate 3 verification.
  ingine::model::GenerateStats generate_request_on_session(
      Qwen38DenseSession& sess, const ingine::model::BackendRequest& req, int max_new_tokens,
      const ingine::model::Sampling& sampling, std::span<const std::int32_t> stop_ids,
      const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
      const ingine::model::PrefillCallback& on_prefill = {},
      const ingine::model::LogitCallback& on_step_logits = {});
  void evaluate_teacher_forced_on_session(Qwen38DenseSession& sess, const ingine::model::BackendRequest& req,
                                          std::span<const int> capture_positions,
                                          const ingine::model::LogitCallback& on_logits,
                                          double* prefill_ms_out = nullptr);

  [[nodiscard]] const ingine::model::SessionLookupResult& last_lookup() const noexcept;
  [[nodiscard]] double last_lookup_ms() const noexcept;
  [[nodiscard]] double last_reset_ms() const noexcept;
  [[nodiscard]] Qwen38TcSm120DispatchStats tc_sm120_stats() const noexcept;
  void reset_tc_sm120_stats() noexcept;

  // Test/benchmark-only A/B toggle for #883 (resets default session and updates numeric_abi fail-closed).
  void configure_883_ablation(bool pre_suffix_checkpoint, bool use_fast_attn);

  // Explicit mode entry points for Gate 2 chunked-vs-stepwise parity & telemetry.
  void evaluate_teacher_forced_mode(std::span<const std::int32_t> token_ids, std::span<const int> capture_positions,
                                    bool use_chunk_prefill, const ingine::model::LogitCallback& on_logits,
                                    double* prefill_ms_out = nullptr, Qwen38DenseSession* session = nullptr,
                                    bool reset_before = true);

  void generate_greedy_exact(std::span<const std::int32_t> prompt_ids, int max_new_tokens, bool use_chunk_prefill,
                             bool stop_on_eos, std::vector<std::int32_t>& out_tokens,
                             double* prefill_ms_out = nullptr, double* decode_ms_out = nullptr,
                             Qwen38DenseSession* session = nullptr,
                             const ingine::model::LogitCallback& on_step_logits = {});

  // Phase 1 Thermal KV / DeepMetal v3 streaming prefill + query-time pre-RoPE retrieval & rehydration.
  // Supports arbitrary logical lengths (64K -> 5M+) inside bounded physical KV VRAM (`cfg.vram_max_tokens <= max_ctx`)
  // with selectable `SparseRopeMode::RawLogicalPos` vs `SparseRopeMode::CompactSlotPos`.
  void stream_prefill_thermal(Qwen38DenseSession& session, std::span<const std::int32_t> tokens,
                              const Qwen38ThermalConfig& cfg,
                              ingine::thermal_multi::DeepMetalMultiStore& store,
                              Qwen38ThermalStats& stats, bool reset_first = true);

  void rehydrate_and_generate_thermal(Qwen38DenseSession& session, std::span<const std::int32_t> query_tokens,
                                      int max_new_tokens, std::span<const std::int32_t> stop_ids,
                                      const Qwen38ThermalConfig& cfg,
                                      const ingine::thermal_multi::DeepMetalMultiStore& store,
                                      std::vector<std::int32_t>& out_tokens, Qwen38ThermalStats& stats);

  // Model-agnostic QSA FP32 sidecar sparse-page decode & optional Verified-Ledger widen-on-fail hooks.
  [[nodiscard]] bool has_qsa_sidecar() const noexcept;
  [[nodiscard]] ingine::QsaDecodeStats qsa_decode_stats() const noexcept override;
  void reset_qsa_decode_stats() noexcept;
  // Temporarily overrides the active QSA token budget (0 => dense fallback, nullopt => configured default).
  void set_qsa_top_k_override(std::optional<int> budget_tokens);
  // Exact SHA-256 digest of all GPU-resident base model weight arenas (excludes QSA sidecar weights).
  [[nodiscard]] std::string core_weights_sha256() const;
  // Runs generation with optional Verified-Ledger widen-on-fail escalation (zero re-prefill on widen retries;
  // strictly 0 widen fires and 0 verifier overhead when `is_verifiable == false`).
  using ingine::model::Generator::generate_with_qsa_widen;
  ingine::QsaWidenAuditTrace generate_with_qsa_widen(
      std::span<const std::int32_t> prompt_ids, int max_new_tokens, const ingine::model::Sampling& sampling,
      std::span<const std::int32_t> stop_ids, bool is_verifiable,
      const std::function<std::string(std::span<const std::int32_t>)>& detokenize_fn,
      const std::function<ingine::QsaVerifyOutcome(const std::string&)>& verifier_fn,
      const ingine::QsaWidenSchedule* schedule_override = nullptr, Qwen38DenseSession* session = nullptr);

 private:
  friend class Qwen38DenseSession;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  ingine::model::WorkerProfile profile_;
  Qwen38DenseLoadStats load_stats_;
};

// Idempotent registration of ModelFamily::Qwen3_5 into ingine::model::BackendRegistry.
void register_qwen38_cuda_backend();

}  // namespace ingine::backends::qwen38
