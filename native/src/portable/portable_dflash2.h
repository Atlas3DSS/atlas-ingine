// CUDA-free portable DFlash2 speculative drafter with #1034 Hook B (thermal_dflash2_compact_512):
// - Streams and quantizes Inkling-2-Mini-DFlash2 linear weights to Q4_0 (~220 MB) or FP8 (~440 MB)
//   so total mobile RSS stays well below Android lmkd pressure.
// - Reads candidate_selector codebooks on demand via pread (0 MB anonymous RAM).
// - Runs linear projections on Vulkan/CPU via ops::run_q4_row_gemv (q4_row_gemm_m8 8x weight reuse)
//   or ops::run_fp8_row_gemv, and compact_512 virtual-RoPE attention over an E4M3FN FP8 KV archive.
#pragma once

#include "ingine/loop_detector.h"
#include "ingine/stop_channel.h"
#include "portable/portable_model.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ingine::portable {

struct PortableDFlash2Config {
  int max_ctx = 4096;
  int shortlist_rows = 16384;
  int thermal_budget = 512;               // 0 = stock 2048 local window; >0 = #1034 thermal-sparse
  std::string thermal_rope_mode = "compact";  // "compact" (#1034 Hook B), "post", or "window"
  bool quant_q4 = true;                   // true = Q4_0 linear weights (~220 MB), false = FP8 (~440 MB)
  int num_threads = 0;                    // 0 = auto
};

struct SpecGenerateResult {
  std::vector<std::int32_t> tokens;
  int prompt_tokens = 0;
  int generated_tokens = 0;
  int rounds = 0;
  int accepted_drafts = 0;
  double tau = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double decode_tok_s = 0.0;
  double draft_ms = 0.0;
  double commit_ms = 0.0;
  double verify_ms = 0.0;
  double rollback_ms = 0.0;
  PortableStageTimings verify_stages;
  std::uint64_t expert_hits = 0;
  std::uint64_t expert_misses = 0;
  std::uint64_t expert_disk_bytes = 0;
  std::optional<model::LoopWitness> loop_witness;
  int loop_events = 0;
  bool stopped_by_loop = false;
};

class PortableDFlash2Drafter {
 public:
  static constexpr int kLayers = 5;
  static constexpr int kHidden = model::HIDDEN;      // 2304
  static constexpr int kInter = 6912;
  static constexpr int kHeads = 32;
  static constexpr int kKvHeads = model::KV_HEADS;   // 8
  static constexpr int kHeadDim = model::HEAD_DIM;   // 128
  static constexpr int kQDim = kHeads * kHeadDim;    // 4096
  static constexpr int kKvDim = kKvHeads * kHeadDim; // 1024
  static constexpr int kQkvRows = kQDim + 2 * kKvDim; // 6144
  static constexpr int kWindow = 2048;
  static constexpr int kBlock = 8;
  static constexpr int kGamma = 7;
  static constexpr int kConvGroup = 16;
  static constexpr int kConvGroups = kHidden / kConvGroup;  // 144
  static constexpr int kConvProjRows = 4 * kConvGroups;     // 576
  static constexpr int kRank = 256;
  static constexpr int kTopK = 16;
  static constexpr int kThermalPage = 16;
  static constexpr int kMaxBudgetPages = 256;
  static constexpr int kContextRows = 2048;

  ~PortableDFlash2Drafter();
  PortableDFlash2Drafter(const PortableDFlash2Drafter&) = delete;
  PortableDFlash2Drafter& operator=(const PortableDFlash2Drafter&) = delete;

  static std::unique_ptr<PortableDFlash2Drafter> load(
      const std::filesystem::path& dflash2_dir,
      const PortableEngine& target,
      const PortableDFlash2Config& cfg = {});

  // Test-only factory that drives generate_speculative_greedy with scripted draft blocks.
  static std::unique_ptr<PortableDFlash2Drafter> create_scripted_for_test(
      int vocab_size,
      std::function<std::array<std::int32_t, kGamma>(std::int32_t, int)> draft_fn);

  // Deterministic thermal page selector matching kernels/draft/thermal.cu bit-for-bit.
  static std::vector<std::int32_t> select_thermal_pages(
      std::span<const float> heat,
      int P,
      int ctx,
      int budget_pages,
      int sink_pages,
      int recent_pages,
      int window_limit,
      bool include_block_pages = false);

  void reset();
  void note_tokens(std::span<const std::int32_t> ids);

  // Commits `n` target 4-tap feature rows ([n, 4, H] ActT) starting at context position `start`.
  void commit_taps(const std::uint16_t* taps_act, int n, int start);

  // Drafts GAMMA = 7 tokens conditioned on `anchor_token` at target context length `P`.
  std::array<std::int32_t, kGamma> draft(
      std::int32_t anchor_token,
      int P,
      std::span<const float> thermal_heat);

  int length() const noexcept { return length_; }
  int vocab_size() const noexcept { return vocab_size_; }
  int thermal_budget_pages() const noexcept { return thermal_budget_pages_; }
  bool compact_rope() const noexcept { return compact_rope_; }
  std::size_t resident_weight_bytes() const noexcept { return resident_weight_bytes_; }
  std::size_t resident_kv_bytes() const noexcept { return resident_kv_bytes_; }

 private:
  struct Layer {
    std::vector<float> in_norm;         // [2304]
    std::vector<float> post_norm;       // [2304]
    std::vector<float> q_norm;          // [128]
    std::vector<float> k_norm;          // [128]
    std::vector<float> attn_conv_base;  // [4 * 2304] ([2 sides, 2 taps, H])
    std::vector<float> mlp_conv_base;   // [4 * 2304]

    PortableDenseMatrix attn_conv_proj; // [576, 2304]
    PortableDenseMatrix qkv;            // [6144, 2304]
    PortableDenseMatrix wo;             // [2304, 4096]
    PortableDenseMatrix mlp_conv_proj;  // [576, 2304]
    PortableDenseMatrix gate_up;        // [13824, 2304]
    PortableDenseMatrix w_down;         // [2304, 6912]

    // Local BF16/ActT ring (used only when thermal_budget == 0)
    std::vector<std::uint16_t> k_local; // [2048, 1024]
    std::vector<std::uint16_t> v_local; // [2048, 1024]
    std::vector<std::int32_t> ctx_pos;  // [2048]

    // Global E4M3FN FP8 archive (used when thermal_budget > 0)
    std::vector<std::uint8_t> k_global_fp8; // [ctx, 1024]
    std::vector<std::uint8_t> v_global_fp8; // [ctx, 1024]
  };

  PortableDFlash2Drafter() = default;

  void run_linear(const PortableDenseMatrix& mat,
                  const std::uint16_t* x_act,
                  int M,
                  float* out_f32,
                  int active_rows = 0);

  void read_codebook_row(std::uint64_t base_off, std::int32_t tok, float out_256[kRank]) const;

  const PortableEngine* target_ = nullptr;
  PortableDFlash2Config cfg_;
  int ctx_ = 4096;
  int vocab_size_ = model::UNPADDED_VOCAB;
  int mask_token_id_ = 200056;
  float rope_theta_ = 10000.0f;
  float softcap_ = 30.0f;
  bool softcap_after_correction_ = true;

  int thermal_budget_pages_ = 0;
  int thermal_sink_pages_ = 0;
  int thermal_recent_pages_ = 0;
  bool compact_rope_ = false;
  bool window_only_ = false;
  int length_ = 0;

  std::vector<float> hidden_norm_;      // [2304]
  std::vector<float> final_norm_;       // [2304]
  std::vector<float> mask_embed_f32_;   // [2304] pre-normalized ActT-rounded mask embedding
  PortableDenseMatrix fc_;              // [2304, 9216]
  PortableDenseMatrix wkv_all_;         // [5 * 2048, 2304] stacked k_proj|v_proj across 5 layers
  PortableDenseMatrix sel_proj_;        // [256, 2304]
  std::array<Layer, kLayers> layers_;

  // Shortlist unembed head copied from target's unembed_slabs (Q4_0 or FP8)
  PortableDenseMatrix short_head_;
  int short_K_ = 0;
  int short_E_ = 0;
  std::vector<std::uint8_t> short_in_;
  std::vector<std::int32_t> short_map_;  // [short_K_ + kContextRows] -> target token id

  // On-demand pread descriptor for model.safetensors codebooks (0 MB RssAnon)
  int cb_fd_ = -1;
  std::uint64_t pred_cb_off_ = 0;
  std::uint64_t succ_cb_off_ = 0;

  // Reusable GPU/host scratch buffers
  hal::Stream stream_;
  DeviceBuffer d_x_act_;
  DeviceBuffer d_y_f32_;
  std::vector<float> inv_freq_;         // [HEAD_DIM / 2] = 64

  std::size_t resident_weight_bytes_ = 0;
  std::size_t resident_kv_bytes_ = 0;
  std::function<std::array<std::int32_t, kGamma>(std::int32_t, int)> scripted_draft_fn_;
};

// Validated prefill snapshot shared across arms; uses state->last_logits as the single logits source.
struct SpecPrefillCache {
  const PortableState* state = nullptr;
  std::span<const std::uint16_t> taps_act;
  double prefill_ms = 0.0;
};

// Lossless greedy speculative decoding loop: guaranteed 100% bit-exact with autoregressive greedy M=1!
SpecGenerateResult generate_speculative_greedy(
    PortableEngine& engine,
    PortableState& st,
    PortableDFlash2Drafter& drafter,
    std::span<const std::int32_t> prompt_tokens,
    int max_new_tokens,
    std::span<const std::int32_t> stop_ids = {},
    const SpecPrefillCache* prefill_cache = nullptr,
    const model::StopChannelConfig& stop_channel = {},
    const model::LoopDetectorConfig& loop_guard = {});

}  // namespace ingine::portable
