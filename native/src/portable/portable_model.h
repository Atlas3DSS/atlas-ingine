// CUDA-free portable Inkling-2-Mini execution engine (CPU/NEON + KleidiAI and Vulkan 1.1 compute).
// Supports on-demand bounded-RAM EXL3 2/3-bit streaming, FP8 E4M3 / BF16 / FP16 dense projections,
// Q4_0 token embeddings, #829 last_full 4-slot full-KV mode, and #827/#829 INGCKPT1 disk checkpoints.
#pragma once

#include "core/act.h"
#include "core/arena.h"
#include "core/ops.h"
#include "model/model_data.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ingine {
class SafetensorsModel;
}

namespace ingine::portable {

inline constexpr int kDefaultPrefillChunk = 8;

enum class PortableKvFormat : std::uint32_t {
  Act = 0,   // native 16-bit ActT (BF16 or FP16 when INGINE_ACT_FP16=1)
  Fp8 = 1,   // float8_e4m3fn without scale (1024 B/tok/slot)
  Q4_0 = 2,  // Q4_0 per-32-block quantized (576 B/tok/slot)
};

struct PortableConfig {
  int max_ctx = 4096;
  bool kv_last_full = true;  // #829: 4 full slots instead of 8 (50% full-KV memory saving)
  PortableKvFormat kv_format = PortableKvFormat::Fp8;
  int prefill_chunk = kDefaultPrefillChunk;
  std::size_t expert_cache_mb = 512;  // bounded LRU RAM cache for EXL3 experts
  int num_threads = 0;                // 0 = auto (up to 8 host workers)
  // Quantize FP8 dense projections + unembed to per-32-block Q4_0 on upload (44% fewer DRAM bytes,
  // ~857 MiB RAM saved on Inkling-2-Mini). Also overridable via INGINE_PORTABLE_DENSE_Q4=1/0.
  bool dense_q4 = false;
  // Optional 64-hex pre-verified INGINE_MODEL_PKG_V2 package SHA-256 from a caller-validated
  // local receipt (skips full 9.63 GB re-hash on repeat cold starts while keeping KV identity).
  std::string verified_package_sha256_hex;
  // Optional determinate load progress callback invoked on the calling thread:
  // (stage_id, done_bytes, total_bytes).
  std::function<void(const char*, std::uint64_t, std::uint64_t)> load_progress_cb;
};

struct PortableSampling {
  float temperature = 0.0f;  // <= 0.0f => greedy argmax
  int top_k = 0;             // <= 0 => disabled
  float top_p = 1.0f;        // >= 1.0f => disabled
  std::uint64_t seed = 42;
  std::vector<std::int32_t> banned_tokens;
};

struct PortableState {
  int max_ctx = 0;
  bool kv_last_full = true;
  PortableKvFormat kv_format = PortableKvFormat::Fp8;
  int unpadded_vocab_size = model::UNPADDED_VOCAB;
  int length = 0;

  // Streaming/sliding rings: [40, 1024, 1024] in ActT (16-bit), ring_pos: [40, 1024] int64 (-1 empty)
  std::vector<std::uint16_t> k_ring;
  std::vector<std::uint16_t> v_ring;
  std::vector<std::int64_t> ring_pos;

  // Full attention KV: [num_full_slots(), max_ctx, full_row_bytes()]
  std::vector<std::uint8_t> k_full;
  std::vector<std::uint8_t> v_full;

  // Short conv states (oldest first): [48, 3, width]
  std::vector<float> conv_k;     // width = KV_DIM (1024)
  std::vector<float> conv_v;     // width = KV_DIM (1024)
  std::vector<float> conv_attn;  // width = HIDDEN (2304)
  std::vector<float> conv_mlp;   // width = HIDDEN (2304)

  // Last computed logits for INGCKPT1 checkpoint continuity
  std::vector<float> last_logits;
  bool has_logits = false;

  // Exact token history reflected by the current KV cache state
  std::vector<std::int32_t> history_tokens;

  // Causal thermal page heat (#1034): [max_pages] FP32 updated on full-attention layers (L5/11/17/23)
  static constexpr int kThermalPage = 16;
  static constexpr float kThermalDecay = 0.85f;
  std::vector<float> thermal_heat;
  int thermal_min_qpos = 0;

  int thermal_max_pages() const noexcept { return static_cast<int>(thermal_heat.size()); }

  int num_full_slots() const noexcept { return model::full_slot_count(kv_last_full); }
  int full_slot(int visit) const noexcept { return model::full_slot_index(visit, kv_last_full); }

  std::size_t full_row_bytes() const noexcept {
    switch (kv_format) {
      case PortableKvFormat::Q4_0: return static_cast<std::size_t>(model::KV_Q4_ROW_BYTES);
      case PortableKvFormat::Fp8: return static_cast<std::size_t>(model::KV_DIM);
      case PortableKvFormat::Act: return static_cast<std::size_t>(model::KV_DIM) * 2u;
    }
    return static_cast<std::size_t>(model::KV_DIM);
  }

  std::uint16_t* k_ring_at(int ring) noexcept {
    return k_ring.data() + static_cast<std::size_t>(ring) * model::WINDOW * model::KV_DIM;
  }
  const std::uint16_t* k_ring_at(int ring) const noexcept {
    return k_ring.data() + static_cast<std::size_t>(ring) * model::WINDOW * model::KV_DIM;
  }
  std::uint16_t* v_ring_at(int ring) noexcept {
    return v_ring.data() + static_cast<std::size_t>(ring) * model::WINDOW * model::KV_DIM;
  }
  const std::uint16_t* v_ring_at(int ring) const noexcept {
    return v_ring.data() + static_cast<std::size_t>(ring) * model::WINDOW * model::KV_DIM;
  }
  std::int64_t* ring_pos_at(int ring) noexcept {
    return ring_pos.data() + static_cast<std::size_t>(ring) * model::WINDOW;
  }
  const std::int64_t* ring_pos_at(int ring) const noexcept {
    return ring_pos.data() + static_cast<std::size_t>(ring) * model::WINDOW;
  }

  std::uint8_t* k_full_at(int slot) noexcept {
    return k_full.data() + static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_ctx) * full_row_bytes();
  }
  const std::uint8_t* k_full_at(int slot) const noexcept {
    return k_full.data() + static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_ctx) * full_row_bytes();
  }
  std::uint8_t* v_full_at(int slot) noexcept {
    return v_full.data() + static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_ctx) * full_row_bytes();
  }
  const std::uint8_t* v_full_at(int slot) const noexcept {
    return v_full.data() + static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_ctx) * full_row_bytes();
  }

  float* conv_k_at(int v) noexcept { return conv_k.data() + static_cast<std::size_t>(v) * 3 * model::KV_DIM; }
  float* conv_v_at(int v) noexcept { return conv_v.data() + static_cast<std::size_t>(v) * 3 * model::KV_DIM; }
  float* conv_attn_at(int v) noexcept { return conv_attn.data() + static_cast<std::size_t>(v) * 3 * model::HIDDEN; }
  float* conv_mlp_at(int v) noexcept { return conv_mlp.data() + static_cast<std::size_t>(v) * 3 * model::HIDDEN; }

  void reset() noexcept;
  std::size_t allocated_bytes() const noexcept;
};

struct PortableKvCheckpointInfo {
  int pos = 0;
  int max_ctx_at_save = 0;
  std::uint32_t act_dtype = 0;
  PortableKvFormat kv_format = PortableKvFormat::Fp8;
  bool kv_last_full = true;
  int num_full_slots = model::NUM_FULL_SLOTS_LAST_FULL;
  bool has_logits = false;
  bool has_producer_identity = false;
  bool producer_dense_fp8 = true;
  int producer_prefill_chunk = 1;
  std::array<std::uint8_t, 32> prompt_sha256{};
  std::array<std::uint8_t, 32> model_sha256{};
  std::array<std::uint8_t, 32> producer_sha256{};
};

struct PortableProducerIdentity {
  bool valid = false;
  std::array<std::uint8_t, 32> config_sha256{};   // legacy config.json SHA-256
  std::array<std::uint8_t, 32> package_sha256{};  // INGINE_MODEL_PKG_V2 or in-memory weights digest
  std::uint32_t act_dtype = 0;                    // 0 = BF16, 1 = FP16
  bool dense_fp8 = true;
  PortableKvFormat kv_format = PortableKvFormat::Fp8;
  int prefill_chunk = kDefaultPrefillChunk;
  bool kv_last_full = true;
  std::string backend_name;
  std::array<std::uint8_t, 32> producer_sha256{};
};

struct PortableKvLoadResult {
  bool loaded = false;
  int pos = 0;
  std::string reject_reason;
  PortableKvCheckpointInfo info;
};

std::array<std::uint8_t, 32> compute_portable_tensor_sha256(
    std::string_view name,
    std::string_view dtype,
    std::span<const std::int64_t> shape,
    const void* data,
    std::uint64_t bytes) noexcept;

std::array<std::uint8_t, 32> compute_portable_model_package_sha256(
    const SafetensorsModel& opened_model,
    const std::optional<std::string>& config_bytes,
    const std::optional<std::string>& quant_bytes,
    const std::optional<std::string>& index_bytes,
    const std::map<std::string, std::array<std::uint8_t, 32>>& precomputed_tensor_shas = {},
    int num_threads = 0,
    const std::function<void(std::uint64_t, std::uint64_t)>& progress_cb = {});

std::array<std::uint8_t, 32> compute_portable_producer_sha256(const PortableProducerIdentity& id) noexcept;

PortableKvCheckpointInfo inspect_portable_kv_checkpoint(const std::filesystem::path& path);

void save_portable_kv_checkpoint(const PortableState& st,
                                 std::span<const std::int32_t> prompt_prefix,
                                 const std::filesystem::path& out_path,
                                 const PortableProducerIdentity& producer);

PortableKvLoadResult load_portable_kv_checkpoint_checked(PortableState& st,
                                                         std::span<const std::int32_t> full_prompt,
                                                         const std::filesystem::path& path,
                                                         const PortableProducerIdentity& expected_producer);

int load_portable_kv_checkpoint(PortableState& st,
                                std::span<const std::int32_t> full_prompt,
                                const std::filesystem::path& path,
                                const PortableProducerIdentity& expected_producer);

struct PortableDenseMatrix {
  int rows = 0;
  int cols = 0;
  bool is_fp8 = true;
  bool is_q4 = false;
  // FP8 E4M3FN row-major [rows, cols] + row_scales [rows] stored in DeviceBuffer (for Vulkan/CPU ops)
  DeviceBuffer fp8_weights;
  DeviceBuffer fp8_scales;
  // Q4_0 split nibbles [rows, cols/2] + FP16 block scales [rows, cols/32] in DeviceBuffer
  DeviceBuffer q4_nibbles;
  DeviceBuffer q4_scales;
  // Optional BF16/ActT row-major fallback [rows, cols] for synthetic BF16 tests
  std::vector<std::uint16_t> act_weights;
};

struct PortableExperts {
  int w13_bits = 2;
  int w2_bits = 3;
  // Synthetic in-memory experts (empty when backed by lazy SafetensorsModel streaming cache)
  std::vector<std::uint8_t> w13_codes;
  std::vector<std::uint16_t> w13_rin;
  std::vector<std::uint16_t> w13_rout;
  std::vector<std::uint8_t> w2_codes;
  std::vector<std::uint16_t> w2_rin;
  std::vector<std::uint16_t> w2_rout;
};

struct PortableLayerWeights {
  int idx = 0;
  bool full = false;
  bool loop = false;

  std::vector<float> q_scale;       // [24 * 128]
  std::vector<float> r_scale;       // [24 * 16]
  std::vector<float> rel_proj;      // [16 * 1024]
  std::vector<float> rel_proj_rounded;  // pre-rounded act_round(rel_proj) for fast attn
  std::vector<float> k_static;      // [4 * 1024] (full)
  std::vector<float> v_static;      // [4 * 1024] (full)
  std::vector<float> k_conv;        // [1024 * 4] (sliding)
  std::vector<float> v_conv;        // [1024 * 4] (sliding)
  DeviceBuffer d_q_scale;
  DeviceBuffer d_r_scale;
  DeviceBuffer d_rel_proj_rounded;
  DeviceBuffer d_k_cw;              // k_static (full) or k_conv (sliding)
  DeviceBuffer d_v_cw;              // v_static (full) or v_conv (sliding)
  std::vector<float> attn_conv;     // [2304 * 4]
  std::vector<float> mlp_conv;      // [2304 * 4]
  DeviceBuffer d_attn_conv_w;       // persistent GPU copy of attn_conv uploaded once at load
  DeviceBuffer d_mlp_conv_w;        // persistent GPU copy of mlp_conv uploaded once at load
  std::vector<std::uint16_t> router_act;  // [128 * 2304] ActT
  std::vector<float> router_bias;   // [128]
  DeviceBuffer d_router_act;
  DeviceBuffer d_router_bias;
  std::vector<float> attn_query;    // [Q * 2304] (layers > 0; Q=3 full, 1 sliding)
  std::vector<float> mlp_query;     // [2304]
  DeviceBuffer d_attn_query;
  DeviceBuffer d_mlp_query;

  // Stacked norm weights
  std::vector<float> attn_norm_mix;  // [3 * 2304] (full) or [2304] (sliding)
  std::vector<float> attn_norm3;     // [3 * 2304]
  std::vector<float> mlp_norm1;      // [2304]
  DeviceBuffer d_attn_norm_mix;
  DeviceBuffer d_attn_norm3;
  DeviceBuffer d_mlp_norm1;

  // Loop message gates (loop layers 6..17 only)
  std::vector<std::uint16_t> qkv_gate_down;     // [3 * 64 * 4608] ActT
  std::vector<std::uint16_t> qkv_gate_forget16; // [3 * 2304 * 64] ActT
  std::vector<std::uint16_t> qkv_gate_gain16;   // [3 * 2304 * 64] ActT
  std::vector<std::uint16_t> mlp_gate_down;     // [64 * 4608] ActT
  std::vector<std::uint16_t> mlp_gate_forget16; // [2304 * 64] ActT
  std::vector<std::uint16_t> mlp_gate_gain16;   // [2304 * 64] ActT
  DeviceBuffer d_qkv_gate_down;
  DeviceBuffer d_qkv_gate_forget16;
  DeviceBuffer d_qkv_gate_gain16;
  DeviceBuffer d_mlp_gate_down;
  DeviceBuffer d_mlp_gate_forget16;
  DeviceBuffer d_mlp_gate_gain16;

  // Projections grouped by input index so every DeviceBuffer starts at offset 0:
  //   wproj_full_all: all R rows (8600 sliding single path or full synthetic)
  //   wproj_qgrs: rows [0..6552) (Q|GATE|REL|SINK, xin[0])
  //   wproj_k:    rows [6552..7576) (K, xin[1])
  //   wproj_v:    rows [7576..8600) (V, xin[2])
  //   wproj_kdyn: rows [8600..8632) (K_DYN, full xin[1])
  //   wproj_vdyn: rows [8632..8664) (V_DYN, full xin[2])
  PortableDenseMatrix wproj_all;
  PortableDenseMatrix wproj_qgrs;
  PortableDenseMatrix wproj_k;
  PortableDenseMatrix wproj_v;
  PortableDenseMatrix wproj_kdyn;
  PortableDenseMatrix wproj_vdyn;
  PortableDenseMatrix wo;

  PortableExperts experts;
};

struct PortableWeights {
  int vocab_size = model::VOCAB;
  int unpadded_vocab_size = model::UNPADDED_VOCAB;
  int num_experts = model::EXPERTS;
  bool embed_is_q4 = true;
  bool dense_fp8 = true;
  std::vector<std::uint8_t> embed_q4;    // [vocab_size * 1296] when embed_is_q4
  std::vector<std::uint16_t> embed_act;  // [vocab_size * 2304] when !embed_is_q4
  std::vector<float> embed_norm;         // [2304]
  std::vector<float> message_queries;    // [12 * 4 * 2304]
  std::vector<float> final_query;        // [2304]
  std::vector<float> final_norm;         // [2304]
  std::vector<PortableLayerWeights> layers;
  std::vector<PortableDenseMatrix> unembed_slabs;  // <= 32768 rows/slab (< 76 MiB each)
  std::array<std::uint8_t, 32> config_sha256{};
  std::array<std::uint8_t, 32> package_sha256{};
};

std::array<std::uint8_t, 32> compute_portable_weights_content_sha256(const PortableWeights& w);

struct ExpertCacheStats {
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t disk_read_bytes = 0;
  std::size_t resident_bytes = 0;
  std::size_t resident_entries = 0;
};

struct PortableGenerateStats {
  int prompt_tokens = 0;
  int reused_kv_tokens = 0;
  int generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double decode_tok_s = 0.0;
  int kv_cursor_pos = 0;
  bool kv_last_full = true;
  PortableKvFormat kv_format = PortableKvFormat::Fp8;
  std::string backend_name;
  std::string device_name;
  std::uint64_t expert_cache_hits = 0;
  std::uint64_t expert_cache_misses = 0;
  std::uint64_t expert_disk_read_bytes = 0;
  std::size_t expert_cache_resident_bytes = 0;
  std::string finish_reason;
  bool checkpoint_saved = false;
  std::string kv_resume_status = "none";
  std::string kv_resume_reason;
  double stage_embed_ms = 0.0;
  double stage_dense_ms = 0.0;
  double stage_attn_ms = 0.0;
  double stage_moe_fetch_ms = 0.0;
  double stage_moe_upload_ms = 0.0;
  double stage_moe_gpu_ms = 0.0;
  double stage_unembed_ms = 0.0;
  double stage_misc_ms = 0.0;
  double decode_stage_embed_ms = 0.0;
  double decode_stage_dense_ms = 0.0;
  double decode_stage_attn_ms = 0.0;
  double decode_stage_moe_fetch_ms = 0.0;
  double decode_stage_moe_upload_ms = 0.0;
  double decode_stage_moe_gpu_ms = 0.0;
  double decode_stage_unembed_ms = 0.0;
  double decode_stage_misc_ms = 0.0;
  std::uint64_t decode_expert_cache_hits = 0;
  std::uint64_t decode_expert_cache_misses = 0;
  std::uint64_t decode_expert_disk_read_bytes = 0;
  std::vector<text::ToolCall> tool_calls;
};

struct PortableStageTimings {
  double embed_ms = 0.0;
  double dense_ms = 0.0;
  double attn_ms = 0.0;
  double moe_fetch_ms = 0.0;
  double moe_upload_ms = 0.0;
  double moe_gpu_ms = 0.0;
  double unembed_ms = 0.0;
  double misc_ms = 0.0;
};

struct PortableVerifySnapshot {
  int pos0 = 0;
  int M = 0;
  bool gpu_resident = false;
  std::vector<float> orig_conv_k;
  std::vector<float> orig_conv_v;
  std::vector<float> orig_conv_attn;
  std::vector<float> orig_conv_mlp;
  std::vector<std::uint16_t> orig_ring_k;
  std::vector<std::uint16_t> orig_ring_v;
  std::vector<std::int64_t> orig_ring_pos;
  std::vector<float> hist_k;
  std::vector<float> hist_v;
  std::vector<float> hist_attn;
  std::vector<float> hist_mlp;
};

struct PortableSpecTimings {
  double draft_ms = 0.0;
  double commit_ms = 0.0;
  double verify_ms = 0.0;
  double rollback_ms = 0.0;
  int rounds = 0;
  int accepted_drafts = 0;
  int emitted_tokens = 0;
};

class PortableEngine {
 public:
  ~PortableEngine();
  PortableEngine(const PortableEngine&) = delete;
  PortableEngine& operator=(const PortableEngine&) = delete;

  static std::unique_ptr<PortableEngine> load(const std::filesystem::path& model_dir,
                                              const PortableConfig& cfg = {});

  static std::unique_ptr<PortableEngine> create_for_test(PortableWeights&& weights,
                                                         const PortableConfig& cfg = {},
                                                         std::optional<text::ChatFormat> chat = std::nullopt);

  PortableState make_state(int max_ctx_override = 0) const;

  PortableProducerIdentity producer_identity(const PortableState& st) const noexcept;

  void save_kv_checkpoint(const PortableState& st,
                          std::span<const std::int32_t> prompt_prefix,
                          const std::filesystem::path& out_path) const;

  PortableKvLoadResult try_load_kv_checkpoint(PortableState& st,
                                              std::span<const std::int32_t> full_prompt,
                                              const std::filesystem::path& path) const;

  int load_kv_checkpoint(PortableState& st,
                         std::span<const std::int32_t> full_prompt,
                         const std::filesystem::path& path) const;

  bool prefill(PortableState& st,
               std::span<const std::int32_t> tokens,
               int pos0,
               float* out_last_logits = nullptr,
               const std::atomic<bool>* cancel_flag = nullptr);

  // Prefill with optional 4-tap capture ([T, 4, H] ActT at visits {5, 23, 41} + final xf) and
  // causal L5/11/17/23 thermal page heat accumulation (#1034).
  bool prefill_with_taps(PortableState& st,
                         std::span<const std::int32_t> tokens,
                         int pos0,
                         float* out_last_logits,
                         std::vector<std::uint16_t>* out_taps_act,
                         bool track_thermal_heat = true,
                         const std::atomic<bool>* cancel_flag = nullptr);

  // Parallel M-token target verification (1 <= M <= 8): emits all M logit rows [M, V] and
  // 4-tap features [M, 4, H] ActT while recording rollback history in `snap`.
  bool verify_block(PortableState& st,
                    std::span<const std::int32_t> tokens,
                    int pos0,
                    float* out_all_logits,
                    std::uint16_t* out_taps_act,
                    PortableVerifySnapshot& snap,
                    bool track_thermal_heat = true,
                    PortableStageTimings* timings = nullptr);

  // Rolls back state + GPU KV/conv caches after verify_block when n_keep < snap.M (1 <= n_keep <= snap.M).
  // When accepted_last_logits is non-null (pointing to row n_keep - 1 from verify_block's out_all_logits),
  // restores st.last_logits and sets st.has_logits = true; otherwise invalidates st.has_logits = false.
  void rollback_verify(PortableState& st,
                       const PortableVerifySnapshot& snap,
                       int n_keep,
                       const float* accepted_last_logits = nullptr);

  // Synchronizes GPU KV/conv state if needed after direct state mutations.
  void invalidate_gpu_kv_cache() noexcept {
    gpu_kv_owner_ = nullptr;
    gpu_kv_next_pos_ = -1;
  }

  hal::StreamHandle stream_handle() const noexcept { return stream_.handle(); }
  void sync_stream() { stream_.synchronize(); }

  void decode_step(PortableState& st,
                   std::int32_t token,
                   int pos,
                   float* out_logits,
                   PortableStageTimings* timings = nullptr);

  std::int32_t sample_token(const float* logits,
                            int vocab_size,
                            const PortableSampling& params,
                            std::uint64_t& rng_counter) const;

  PortableGenerateStats generate_chat(
      PortableState& st,
      const nlohmann::ordered_json& messages,
      const std::string& thinking_effort,
      int max_new_tokens,
      const PortableSampling& sampling,
      const std::function<bool(const text::Delta&, double live_tok_s)>& on_delta,
      const std::atomic<bool>* cancel_flag = nullptr,
      const std::filesystem::path& kv_ckpt_path = {},
      const nlohmann::ordered_json* tools = nullptr);

  const std::string& backend_name() const noexcept { return backend_name_; }
  const std::string& device_name() const noexcept { return device_name_; }
  const std::filesystem::path& model_dir() const noexcept { return model_dir_; }
  const PortableConfig& config() const noexcept { return cfg_; }
  const PortableWeights& weights() const noexcept { return weights_; }
  std::string package_sha256_hex() const;
  bool has_chat_format() const noexcept { return chat_.has_value(); }
  const text::ChatFormat& chat_format() const;
  ExpertCacheStats expert_cache_stats() const noexcept;

 private:
  struct ExpertBacking;
  using StageTimings = PortableStageTimings;
  PortableEngine(PortableWeights&& weights,
                 PortableConfig cfg,
                 std::filesystem::path model_dir,
                 std::optional<text::ChatFormat> chat,
                 std::unique_ptr<ExpertBacking> backing);

  struct SpecRunOptions {
    float* out_all_logits = nullptr;         // [M, V] if non-null
    std::uint16_t* out_taps_act = nullptr;   // [M, 4, H] ActT if non-null
    PortableVerifySnapshot* snapshot = nullptr;  // record orig + hist for rollback if non-null
    bool track_thermal_heat = false;
    bool track_thermal_all_tokens = false;   // true in prefill (pos >= thermal_min_qpos), false in verify (m==0 only)
    bool decay_thermal_before = false;       // true in verify (0.85x decay before anchor accumulation)
  };

  bool run_tokens(PortableState& st,
                  std::span<const std::int32_t> tokens,
                  int pos0,
                  float* out_last_logits,
                  const std::atomic<bool>* cancel_flag = nullptr,
                  StageTimings* timings = nullptr,
                  const SpecRunOptions* spec_opts = nullptr);

  void run_dense_gemv(const PortableDenseMatrix& mat,
                      const std::uint16_t* x_act,
                      int M,
                      float* out_f32_act_rounded,
                      int y_stride);

  void run_layer_moe(int layer_idx,
                     int visit_idx,
                     int M,
                     const std::uint16_t* xm_act,
                     const std::int32_t* expert_idx,
                     const float* router_wts,
                     PortableState& st,
                     float* y2_f32,
                     StageTimings* timings = nullptr,
                     float* hist_mlp_out = nullptr);

  PortableWeights weights_;
  PortableConfig cfg_;
  std::filesystem::path model_dir_;
  std::optional<text::ChatFormat> chat_;
  std::unique_ptr<ExpertBacking> backing_;
  hal::Stream stream_;
  std::string backend_name_;
  std::string device_name_;
  std::size_t max_storage_range_ = 128ull << 20;

  // Reusable small device buffers (< 64 MiB) so hot decoding allocates minimal device memory.
  DeviceBuffer d_embed_norm_;
  DeviceBuffer d_embed_tok_;
  DeviceBuffer d_embed_q4_;
  DeviceBuffer d_embed_out_;
  DeviceBuffer d_x_act_;
  DeviceBuffer d_y_f32_;
  DeviceBuffer d_moe_x_;
  DeviceBuffer d_moe_idx_;
  DeviceBuffer d_moe_wts_;
  DeviceBuffer d_moe_act_;
  DeviceBuffer d_moe_conv_w_;
  DeviceBuffer d_moe_conv_state_;
  DeviceBuffer d_moe_out_;
  DeviceBuffer d_moe_w13_codes_;
  DeviceBuffer d_moe_w13_rin_;
  DeviceBuffer d_moe_w13_rout_;
  DeviceBuffer d_moe_w2_codes_;
  DeviceBuffer d_moe_w2_rin_;
  DeviceBuffer d_moe_w2_rout_;

  // Persistent GPU buffers for M==1 fused decode pipeline (Track 2 Iter 4)
  DeviceBuffer d_message_queries_;
  DeviceBuffer d_final_query_;
  DeviceBuffer d_final_norm_;
  DeviceBuffer d_state_f32_;     // [20 * 2304] residual blocks + scratch slots
  DeviceBuffer d_conv_attn_;     // [48 * 3 * 2304]
  DeviceBuffer d_conv_mlp_;      // [48 * 3 * 2304]
  DeviceBuffer d_gate_cat_;      // [3 * 4608]
  DeviceBuffer d_gate_g_;        // [3 * 64]
  DeviceBuffer d_gate_gated_;    // [3 * 2304]
  DeviceBuffer d_router_sb_;     // [2 * max(256, num_experts)]

  // Persistent GPU KV cache & attention scratch for M==1..8 fused decode/verify
  DeviceBuffer d_attn_q_;        // [24 * 128]
  DeviceBuffer d_attn_rel_;      // [24 * 1024]
  DeviceBuffer d_attn_out_;      // [M * 24 * 128] ActT
  DeviceBuffer d_conv_k_;        // [48 * 3 * 1024]
  DeviceBuffer d_conv_v_;        // [48 * 3 * 1024]
  DeviceBuffer d_k_ring_;        // [40 * 1024 * 1024] ActT
  DeviceBuffer d_v_ring_;        // [40 * 1024 * 1024] ActT
  DeviceBuffer d_ring_pos_;      // [40 * 1024] int32
  DeviceBuffer d_k_full_;        // [full_slots * max_ctx * full_row_bytes]
  DeviceBuffer d_v_full_;        // [full_slots * max_ctx * full_row_bytes]
  DeviceBuffer d_thermal_heat_q8_;  // [max_pages] uint32 Q24.8 causal thermal heat accumulator
  DeviceBuffer d_taps_f32_;      // [8 * 3 * H] FP32 interior taps (visits 5, 23, 41)
  DeviceBuffer d_hist_k_;        // [48 * 8 * KV_DIM] FP32 conv rollback history
  DeviceBuffer d_hist_v_;        // [48 * 8 * KV_DIM] FP32
  DeviceBuffer d_hist_attn_;     // [48 * 8 * H] FP32
  DeviceBuffer d_hist_mlp_;      // [48 * 8 * H] FP32
  DeviceBuffer d_moe_hist_;      // [4 * H] FP32 fallback sub-batch hist buffer
  mutable const PortableState* gpu_kv_owner_ = nullptr;
  mutable int gpu_kv_next_pos_ = -1;
  int gpu_kv_max_ctx_ = 0;
  int gpu_kv_full_slots_ = 0;
  PortableKvFormat gpu_kv_format_ = PortableKvFormat::Fp8;

  // Reusable host scratch buffers to avoid per-layer/per-token heap churn.
  std::vector<float> dense_tmp_;
  std::vector<float> sub_wts_;
  std::vector<std::int32_t> local_idx_;

  struct RunScratch {
    int cap_m = 0;
    std::vector<float> B0, B1;
    std::array<std::vector<float>, model::PASSES> B2, E;
    std::vector<float> hid, part, y, y2;
    std::vector<std::uint16_t> xin, xm, attn_out, xf;
    std::vector<float> mixf, msgs, mixm, proj_full, attn_proj_f32, wts, raw_logits;
    std::vector<std::int32_t> idx;
    void ensure(int M, int V);
  };
  RunScratch scratch_;
};

}  // namespace ingine::portable
