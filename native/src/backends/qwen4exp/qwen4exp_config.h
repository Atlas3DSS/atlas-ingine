// Qwen3.8-Flash-Next (GGUF general.architecture == "qwen4exp") execution config & validator (#849).
// Strictly CUDA-free host header.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace ingine::backends::qwen4exp {

enum class Qwen4ExpLayerKind : std::uint8_t {
  LinearAttention = 0,
  FullAttention = 1,
};

const char* to_string(Qwen4ExpLayerKind kind) noexcept;

// Topological zone of a layer/visit in a loop-capable Qwen4/QNF schedule:
//   Prologue (Zone 1): [0, loop_start_layer) (or all layers when no loop window is configured)
//   LoopBody (Zone 2): [loop_start_layer, loop_end_layer) executed `loop_passes` times
//   Epilogue (Zone 3): [loop_end_layer, num_hidden_layers)
enum class Qwen4ExpLoopZone : std::uint8_t {
  Prologue = 1,
  LoopBody = 2,
  Epilogue = 3,
};

const char* to_string(Qwen4ExpLoopZone zone) noexcept;

struct Qwen4ExpVisitStep {
  int visit = 0;  // 0-based execution visit index in [0, total_visits)
  int layer = 0;  // 0-based physical layer index in [0, num_hidden_layers)
  int pass = 0;   // 0-based pass index inside Zone 2; 0 outside Zone 2
  Qwen4ExpLoopZone zone = Qwen4ExpLoopZone::Prologue;
};

// Zone-1/2/3 visit-indexed representation tap payload for Multi-Chart Atlas / MoE Cleaving / Woodbury Grafting.
struct Qwen4ExpVisitTap {
  int visit = 0;
  int layer = 0;
  int pass = 0;
  Qwen4ExpLoopZone zone = Qwen4ExpLoopZone::Prologue;
  int hc_mult = 0;
  int hidden_size = 0;
  int num_tokens = 0;
  std::span<const float> hidden_states;  // [num_tokens, hidden_size] stream-mean reduced representation
  std::span<const float> hc_streams;     // [num_tokens, hc_mult, hidden_size] full HC residual streams
};

using Qwen4ExpVisitTapCallback = std::function<void(const Qwen4ExpVisitTap&)>;

struct Qwen4ExpConfig {
  std::string architecture = "qwen4exp";
  std::string model_name;
  int vocab_size = 0;
  int hidden_size = 0;         // embedding_length (2560)
  int num_hidden_layers = 0;   // block_count (48)
  int max_position_embeddings = 0;  // context_length (262144)
  float rms_norm_eps = 1e-6f;

  // Hyper-Connections (low-rank multi-stream residual mixer).
  int hc_mult = 0;      // hyper_connection.count (4)
  int hc_low_rank = 0;  // hyper_connection.low_rank (320)

  // Full attention + partial IMRoPE / NeoX + QSA block-sparse indexer.
  int full_attention_interval = 4;
  int num_attention_heads = 0;      // 24
  int num_key_value_heads = 0;      // 2
  int head_dim = 0;                 // 256 (key_length == value_length)
  float rope_theta = 10000000.0f;
  int rotary_dim = 64;
  std::array<int, 4> rope_sections{11, 11, 10, 0};

  int indexer_head_count = 0;       // 4
  int indexer_key_length = 0;       // 128
  int indexer_top_k = 0;            // 2048
  std::vector<int> compress_ratios; // length == num_hidden_layers (4 on full-attn layers, 0 elsewhere)

  // Gated DeltaNet (linear attention; sigmoid output gate vs Qwen3.5 silu).
  int ssm_conv_kernel = 4;
  int ssm_state_size = 128;         // head_k_dim == head_v_dim
  int ssm_group_count = 16;         // num_k_heads
  int ssm_time_step_rank = 48;      // num_v_heads
  int ssm_inner_size = 6144;        // num_v_heads * head_v_dim
  // false => legacy GGUF/ggml_repeat_4d head mapping (kh = vh % num_k_heads).
  // true  => native HF Qwen4MoeTextGatedDeltaNet repeat_interleave (kh = vh / (num_v_heads / num_k_heads)).
  bool gdn_repeat_interleave = false;
  // false => legacy fixed-width QSA selection (top_k + cr - 1).
  // true  => native Qwen4 select_compression_indices(..., include_tail=True): pure top-(budget/cr) complete blocks +
  //          only the 0..(cr-1) trailing incomplete tokens outside budget.
  bool qsa_exact_tail_only = false;

  // MoE + sigmoid-gated shared expert.
  int expert_count = 0;             // 512
  int expert_used_count = 0;        // 10
  int expert_ffn_length = 0;        // 640
  int shared_expert_ffn_length = 0; // 640
  float expert_weights_scale = 1.0f;

  // Per-Layer N-Gram Embeddings (PLE / Engram hash table).
  std::vector<int> ple_layers;      // e.g. {1}
  int ple_ngram_size = 0;           // 3
  int ple_heads_per_ngram = 0;      // 8
  int ple_conv_kernel = 0;          // 4
  int ple_head_dim = 0;             // 160 (embedding_length_per_layer_input)
  std::int32_t ple_eos_token_id = 248044;
  std::int32_t ple_image_token_id = 0;
  std::vector<std::uint64_t> ple_layer_multipliers;
  std::vector<std::uint64_t> ple_head_offsets;
  std::vector<std::uint64_t> ple_head_vocab_sizes;

  // Recurrent loop window (Qwen 4 loop-ready; defaults non-looped on Qwen3.8-Flash-Next with zero overhead).
  int loop_start_layer = 0;
  int loop_end_layer = 0;
  int loop_passes = 1;

  // Derived layer schedule.
  std::vector<Qwen4ExpLayerKind> layer_types;
  std::vector<std::uint8_t> is_ple_layer;
  int num_linear_layers = 0;
  int num_full_layers = 0;

  [[nodiscard]] int hc_dim() const noexcept { return hc_mult * hidden_size; }
  [[nodiscard]] int gdn_key_dim() const noexcept { return ssm_group_count * ssm_state_size; }
  [[nodiscard]] int gdn_value_dim() const noexcept { return ssm_time_step_rank * ssm_state_size; }
  [[nodiscard]] int gdn_conv_dim() const noexcept { return gdn_key_dim() * 2 + gdn_value_dim(); }
  [[nodiscard]] int full_q_out_dim() const noexcept { return num_attention_heads * head_dim * 2; }
  [[nodiscard]] int full_kv_out_dim() const noexcept { return num_key_value_heads * head_dim; }
  [[nodiscard]] int ple_n_heads() const noexcept {
    if (ple_layers.empty() || ple_ngram_size < 2 || ple_heads_per_ngram <= 0) return 0;
    const std::int64_t n =
        static_cast<std::int64_t>(ple_ngram_size - 1) * static_cast<std::int64_t>(ple_heads_per_ngram);
    return (n > 0 && n <= std::numeric_limits<int>::max()) ? static_cast<int>(n) : 0;
  }
  [[nodiscard]] int ple_conv_history_cols() const noexcept {
    if (ple_layers.empty() || ple_conv_kernel <= 1 || ple_ngram_size <= 0) return 0;
    const std::int64_t cols =
        static_cast<std::int64_t>(ple_conv_kernel - 1) * static_cast<std::int64_t>(ple_ngram_size);
    return (cols > 0 && cols <= std::numeric_limits<int>::max()) ? static_cast<int>(cols) : 0;
  }
  [[nodiscard]] bool is_ple(int layer) const noexcept {
    return layer >= 0 && static_cast<std::size_t>(layer) < is_ple_layer.size() && is_ple_layer[layer] != 0;
  }
  [[nodiscard]] bool is_linear(int layer) const noexcept {
    return layer >= 0 && static_cast<std::size_t>(layer) < layer_types.size() &&
           layer_types[layer] == Qwen4ExpLayerKind::LinearAttention;
  }
  [[nodiscard]] bool has_qsa(int layer) const noexcept {
    return layer >= 0 && static_cast<std::size_t>(layer) < compress_ratios.size() && compress_ratios[layer] > 0 &&
           indexer_head_count > 0 && indexer_key_length > 0 && indexer_top_k > 0;
  }
  [[nodiscard]] bool has_loop_window() const noexcept { return loop_end_layer > loop_start_layer; }
  [[nodiscard]] bool is_looped() const noexcept { return has_loop_window() && loop_passes > 1; }
  [[nodiscard]] int total_visits() const noexcept {
    if (!has_loop_window()) return num_hidden_layers;
    const int body = loop_end_layer - loop_start_layer;
    return loop_start_layer + loop_passes * body + (num_hidden_layers - loop_end_layer);
  }
  [[nodiscard]] std::vector<Qwen4ExpVisitStep> visit_schedule() const;

  // Canonical fingerprint string bound into BackendStateIdentity::family_state_fingerprint.
  [[nodiscard]] std::string canonical_fingerprint() const;

  // Canonical validated profile for Qwen/Qwen4-35B-A3B-FP8 (H=2048, L=40 [30 GDN + 10 QSA], E=256, top_k=8,
  // 16Q/2KV, 32V, inter=512, hc_count=4, hc_lowrank=256, ple_head_dim=128, max_pos=1048576).
  [[nodiscard]] static Qwen4ExpConfig qwen4_35b_a3b_profile();

  void finalize_and_validate();
};

// Per-layer recurrent + KV/QSA state byte footprint (FP32, BF16, or Q4_0 KV + optional pooled QSA cache).
[[nodiscard]] std::uint64_t qwen4exp_layer_kv_state_bytes(const Qwen4ExpConfig& c, int il, int max_ctx,
                                                          bool kv_bf16, bool kv_q4 = false,
                                                          bool use_qsa_pooled_cache = false) noexcept;
// Per-visit state byte footprint under PerPass recurrent/KV ownership (counts PLE conv state only on pass == 0).
[[nodiscard]] std::uint64_t qwen4exp_visit_kv_state_bytes(const Qwen4ExpConfig& c, const Qwen4ExpVisitStep& vs,
                                                          int max_ctx, bool kv_bf16, bool kv_q4 = false,
                                                          bool use_qsa_pooled_cache = false) noexcept;

struct Qwen4ExpPpStagePlan {
  std::vector<int> layer_stage;              // size == n_layers; stage index in [0, n_stages)
  std::vector<int> stage_layer_counts;       // number of layers assigned to each stage
  std::vector<std::uint64_t> stage_bytes;    // estimated resident + KV + fixed bytes on each stage
  std::vector<std::int64_t> stage_headroom;  // stage_free_bytes[s] - stage_bytes[s]
  std::int64_t min_headroom_bytes = 0;
  int split_layer = 0;                       // first layer on stage 1 (0 when n_stages <= 1)
};

// Exact minimax-headroom contiguous pipeline-stage partitioner for arbitrary mixed-VRAM stage topologies
// (e.g. [32G, 32G, 16G, 16G] or [32G, 16G, 32G, 16G] at 262K). Places `embed_cost` on stage 0,
// `head_cost` on stage n_stages-1, and `fixed_stage_overhead` on every stage, maximizing
// `min_s (stage_free_bytes[s] - stage_bytes[s])` across all non-empty contiguous partitions.
// When `n_stages == 2 && explicit_split_layer > 0`, respects `explicit_split_layer` verbatim.
[[nodiscard]] Qwen4ExpPpStagePlan plan_qwen4exp_pp_stages(std::span<const std::uint64_t> layer_cost,
                                                          std::uint64_t embed_cost, std::uint64_t head_cost,
                                                          std::uint64_t fixed_stage_overhead,
                                                          std::span<const std::uint64_t> stage_free_bytes,
                                                          int explicit_split_layer = 0);

// Parse comma-separated positive per-stage VRAM caps in MiB (e.g. "32000,32000,16000,16000").
// Throws std::invalid_argument on empty tokens, non-integers, or values <= 0.
[[nodiscard]] std::vector<int> parse_pp_vram_caps_mb_csv(const std::string& csv,
                                                         const char* flag_name = "--pp-vram-cap-mb");

struct Qwen4ExpPrefetchExtent {
  int fd = -1;
  std::uint64_t offset = 0;
  std::uint64_t length = 0;
};

// Sorts valid extents by (fd, offset), coalesces overlapping/adjacent 4 KiB OS pages, and issues
// non-blocking POSIX_FADV_WILLNEED hints. Returns the number of posix_fadvise() syscalls issued.
std::size_t qwen4exp_prefetch_extents(std::span<const Qwen4ExpPrefetchExtent> extents) noexcept;

struct Qwen4ExpPleCacheGeometry {
  std::size_t num_sets = 0;
  std::size_t num_slots = 0;
  std::size_t ways = 4u;
  std::uint64_t alloc_bytes = 0;
};

// Computes 4-way set-associative host PLE cache geometry.
// `requested_bytes == 0` preserves the default 131,072 sets x 4 ways = 524,288 rows (~320 MiB at ple_head_dim=160).
[[nodiscard]] Qwen4ExpPleCacheGeometry compute_ple_cache_geometry(int ple_head_dim,
                                                                  std::uint64_t requested_bytes) noexcept;

// Maps a PLE row index deterministically into [0, num_sets).
[[nodiscard]] std::size_t qwen4exp_ple_cache_set(std::uint64_t row_idx, std::size_t num_sets) noexcept;

}  // namespace ingine::backends::qwen4exp
