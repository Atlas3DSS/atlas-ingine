// Pure CPU planning helpers for batched speculative verify widths, fail-closed VRAM lease accounting,
// and exact staggered arrival benchmarks.
// CUDA-free so both BatchGenerator (production) and CPU unit tests (test_batch_scheduler) execute the exact same logic.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace ingine::model {

struct VerifySlotInput {
  int lead_confident = 0;       // leading drafts strictly exceeding spec_threshold (0..7)
  int remaining_emissions = 1;  // remaining token budget for this slot
  int pos = 0;                  // current slot position before this verify step
  int max_ctx = 0;              // model context limit
  int max_pos_res = 0;          // reserved page-aligned lifetime position ceiling
  int current_pages = 0;        // pages currently attached to this slot
  int step_max_tokens = 0;      // optional per-step cap (0 = unconstrained; >0 clamps w_cap <= step_max_tokens)
};

struct VerifyWidthPlan {
  std::vector<int> w_cap;      // exact per-slot active verify width in [1, max_verify_width] (1 anchor + w_cap-1 drafts)
  int W_batch = 1;             // shared canonical launch bucket in {1, 2, 4, 8}
  int total_extra_pages = 0;   // total additional KV pages required across all slots in this batch
};

// Returns the smallest canonical verify launch width in {1, 2, 4, 8} that is >= max_w_active
// and <= max_verify_width (used ONLY for the shared launch bucket shape, never to inflate an individual slot's drafts).
inline int canonical_verify_width(int max_w_active, int max_verify_width) {
  int W_batch = std::max(1, max_verify_width);
  for (int cw : {8, 4, 2, 1}) {
    if (cw <= max_verify_width && cw >= max_w_active) W_batch = cw;
  }
  return std::clamp(W_batch, 1, std::max(1, max_verify_width));
}

inline int pages_needed_for_tokens(int total_tokens, int page_size) {
  return (total_tokens + page_size - 1) / page_size;
}

// Default active-slot cutoff for --mtp-max-concurrency: batched speculative/MTP decoding
// accelerates low-concurrency traffic (C=1..3) and flips to compute/bandwidth saturation at C>=4.
inline constexpr int kDefaultMtpMaxConcurrency = 3;

// Returns true when batched speculative/MTP decoding should run for a step of `active_concurrency`
// live slots under the configured `--mtp-max-concurrency` cutoff.
// Policy: cutoff == 0 disables the cutoff (always on); cutoff > 0 runs MTP iff 1 <= active_concurrency <= cutoff.
inline bool should_use_mtp_for_concurrency(int active_concurrency, int mtp_max_concurrency) noexcept {
  if (active_concurrency <= 0) return false;
  if (mtp_max_concurrency <= 0) return true;
  return active_concurrency <= mtp_max_concurrency;
}

// Fail-closed VRAM lease check: std::nullopt means unbounded; a present value (including 0!) is a hard ceiling.
struct VramLeaseCheck {
  bool ok = true;
  std::size_t planned_bytes = 0;
  std::size_t remaining_bytes = 0;
};

inline VramLeaseCheck check_vram_lease_fit(std::optional<std::size_t> remaining_budget, std::size_t planned_bytes) {
  if (!remaining_budget.has_value()) return {true, planned_bytes, 0};
  return {planned_bytes <= *remaining_budget, planned_bytes, *remaining_budget};
}

// Conservative preflight peak VRAM bound for load_weights() BEFORE any GPU tensor is allocated.
// Accounts for all non-vision checkpoint tensors plus transient BF16->FP8 quantization coexistence (unembed + layer)
// and CUDA runtime/allocator overhead.
inline std::size_t estimate_weights_peak_bytes(std::size_t safetensors_non_vision_bytes, bool dense_fp8, int vocab,
                                               int hidden) {
  const std::size_t transient_fp8 =
      dense_fp8 ? (std::size_t(vocab) * std::size_t(hidden) * 2 + (std::size_t(128) << 20)) : 0;
  const std::size_t runtime_slack = std::size_t(256) << 20;
  return safetensors_non_vision_bytes + transient_fp8 + runtime_slack;
}

// Opt-in Split-K FlashDecoding workspace sizing (shared single source of truth between Prefiller and VRAM preflight).
// Default OFF (0) to preserve bit-exact FP32 logit parity with stock single-pass attention and zero extra VRAM overhead;
// enabled only when INGINE_PREFILL_ATTN_SPLIT_K is "auto" or an integer >= 2 on resident cards with chunk <= 3072.
inline int prefill_attn_split_max_for_env(bool expert_cache, int prefill_chunk) {
  if (expert_cache || prefill_chunk > 3072) return 0;
  const char* e = std::getenv("INGINE_PREFILL_ATTN_SPLIT_K");
  if (!e || e[0] == '\0') return 0;
  if (std::strcmp(e, "auto") == 0) return 4;
  const int v = std::atoi(e);
  return v >= 2 ? 4 : 0;
}

// Conservative preflight peak VRAM bound for Prefiller + auxiliary prefill buffers + cuBLASLt workspace.
// Mirrors Prefiller::Prefiller() exact allocation geometry (persistent buffers, Phase A + optional Split-K,
// Phase B + EXL3 scratch/pre-rotate, and message-gate scratch) plus pk::Gemm (32 MiB), aux buffers, and allocator slack.
inline std::size_t estimate_prefiller_peak_bytes(int prefill_chunk, int vocab, int max_batch,
                                                 bool dense_wscratch = false, bool has_exl3 = false,
                                                 bool expert_cache = false, int split_max = -1,
                                                 int loop_passes = 3, bool loopcd_adaptive = false) {
  constexpr std::size_t H = 2304;
  constexpr std::size_t HEADS = 24;
  constexpr std::size_t HEAD_DIM = 128;
  constexpr std::size_t KV_DIM = 1024;
  constexpr std::size_t D_REL = 16;
  constexpr std::size_t REL_EXTENT = 1024;
  constexpr std::size_t WINDOW = 1024;
  constexpr std::size_t PROJ_ROWS_FULL = 8248;
  constexpr std::size_t GATE_RANK = 64;
  constexpr std::size_t EXPERTS = 128;
  constexpr std::size_t TOP_K = 8;
  constexpr std::size_t INTER = 1152;
  constexpr std::size_t CONV_K = 4;
  constexpr std::size_t kAttnKeyTile = 64;

  const std::size_t C = std::size_t(std::max(1, prefill_chunk));
  const std::size_t passes = std::size_t(std::max(1, loop_passes));
  const std::size_t kpos_rows = (WINDOW + C + kAttnKeyTile - 1) / kAttnKeyTile * kAttnKeyTile;
  const int eff_split_max =
      split_max >= 0 ? split_max : prefill_attn_split_max_for_env(expert_cache, std::max(1, prefill_chunk));

  auto align256 = [](std::size_t n) { return (n + 255) / 256 * 256; };

  // Persistent Prefiller buffers (prefill.cpp:85-100)
  std::size_t persist = (10 + 2 * passes) * C * H * 4;
  persist += kpos_rows * 4 + (kpos_rows / kAttnKeyTile) * 16;
  persist += C * GATE_RANK * 2;
  if (dense_wscratch) {
    persist += std::max(PROJ_ROWS_FULL * H, H * HEADS * HEAD_DIM) * 2;
  }
  if (loopcd_adaptive) {
    persist += std::size_t(std::max(1, vocab)) * 4 + std::size_t(1024) * 4;
  }
  persist += (CONV_K - 1) * H * 4 + C * 8;

  // Phase A (prefill.cpp:117-154)
  std::size_t off_a = 0;
  auto take_a = [&](std::size_t bytes) { off_a = align256(off_a + bytes); };
  take_a(3 * C * H * 4);
  take_a(3 * C * H * 2);
  const std::size_t a_prefix_end = off_a;
  take_a(C * HEADS * REL_EXTENT * 2);
  take_a(C * PROJ_ROWS_FULL * 2);
  take_a(C * HEADS * HEAD_DIM * 2);
  take_a(C * HEADS * D_REL * 2);
  take_a(C * HEADS * HEAD_DIM * 2);
  take_a(C * H * 2);
  take_a(kpos_rows * KV_DIM * 2);
  take_a(kpos_rows * KV_DIM * 2);
  if (eff_split_max > 0) {
    take_a(std::size_t(eff_split_max) * C * HEADS * HEAD_DIM * 4);
    take_a(std::size_t(eff_split_max) * C * HEADS * 2 * 4);
  }

  // Phase B (prefill.cpp:127-160), including separately enlarged EXL3 scratch + pre-rotate buffers.
  std::size_t off_b = 0;
  auto take_b = [&](std::size_t bytes) { off_b = align256(off_b + bytes); };
  take_b(C * H * 4);
  take_b(C * H * 2);
  take_b(C * H * 2);
  take_b(C * EXPERTS * 4);
  take_b(C * TOP_K * 4);
  take_b(C * TOP_K * 4);
  take_b(EXPERTS * 4);
  take_b(4);
  take_b(C * TOP_K * 4);
  take_b(C * TOP_K * 4);
  const std::size_t tiles_cap = (C * TOP_K + 31) / 32 + EXPERTS;
  take_b(tiles_cap * 16);
  const std::size_t b_prefix_end = off_b;
  take_b(C * TOP_K * INTER * 2);
  take_b(C * TOP_K * H * 2);
  if (expert_cache && has_exl3) take_b(C * TOP_K * H * 2);  // exl3_scratch_ when offloaded
  if (has_exl3) take_b(C * TOP_K * H * 2);                  // exl3_a_rot_ pre-rotated activations
  take_b(C * H * 2);

  // Message-gate scratch (prefill.cpp:163-171)
  std::size_t off_g = std::max(a_prefix_end, b_prefix_end);
  auto take_g = [&](std::size_t bytes) { off_g = align256(off_g + bytes); };
  take_g(3 * C * 2 * H * 2);
  take_g(C * H * 4);
  take_g(C * H * 4);

  const std::size_t arena = std::max({off_a, off_b, off_g});
  const std::size_t gemm_workspace = std::size_t(32) << 20;  // mandatory pk::Gemm workspace
  const std::size_t aux = C * sizeof(int) + std::size_t(vocab) * sizeof(float) +
                          std::size_t(std::max(1, max_batch)) * sizeof(int);
  const std::size_t allocator_slack = std::size_t(64) << 20;
  return persist + arena + gemm_workspace + aux + allocator_slack;
}

struct DrafterGeometry {
  // Exact production geometry from kernels/draft/draft.h, batch_draft.h, and model/batch_drafter.cpp.
  std::size_t H = 2304;
  std::size_t rank = 256;
  std::size_t gamma = 7;
  std::size_t block = 8;
  std::size_t q_dim = 3072;
  std::size_t kv_dim = 1024;
  std::size_t local_slots = 1024 + 8;  // kd::WINDOW + kd::BLOCK
  std::size_t global_slot_bytes = 1024;
  std::size_t max_slot_extra = 2048;   // kd::kMaxSlotExtra
  std::size_t short_chunk = 16384;     // kShortChunk
  std::size_t commit_piece = 1024;     // COMMIT_PIECE
  std::size_t gemm_workspace_bytes = std::size_t(32) << 20;  // pk::Gemm workspace
};

struct DrafterVramPeakEstimate {
  std::size_t cat_bytes = 0;         // transient concat buffer 2 * inter * H * 2 (81 MiB for [9216, 2304])
  std::size_t load_peak_bytes = 0;   // peak while pk::Gemm + raw mtp.safetensors + cat + persistent MTP weights + fold_head coexist
  std::size_t steady_bytes = 0;      // steady-state pk::Gemm + resident MTP weights + shortlist + KV rings + scratch + accept bufs
  std::size_t peak_bytes = 0;        // max(load_peak_bytes, steady_bytes)
};

// Conservative preflight peak VRAM bound for BatchDrafter BEFORE allocating pk::Gemm or the raw mtp.safetensors buffer.
// Matches BatchDrafter::load() and BatchDrafter::BatchDrafter() exact production buffer geometry.
inline DrafterVramPeakEstimate estimate_drafter_peak_bytes(std::size_t mtp_raw_bytes, int inter, int max_batch,
                                                           int draft_ctx, int vocab, int shortlist_rows,
                                                           int max_verify_width, bool fp8_head,
                                                           const DrafterGeometry& g = DrafterGeometry{}) {
  const std::size_t kQkvRows = g.q_dim + 2 * g.kv_dim;
  const std::size_t B = std::size_t(std::max(1, max_batch));
  const std::size_t I = std::size_t(std::max(1, inter));
  const std::size_t V = std::size_t(std::max(1, vocab));
  const std::size_t W = std::size_t(std::max(1, max_verify_width));
  const std::size_t ctx = std::size_t(std::max(16, draft_ctx));
  const std::size_t short_K = std::size_t(std::max(0, shortlist_rows)) + 256;

  // During BatchDrafter::load(), pk::Gemm (32 MiB), `raw` (mtp_raw_bytes), and `cat` (2 * I * H * 2 = 81 MiB for
  // [9216, 2304]) coexist with all persisted MTP weights (<= mtp_raw_bytes + 16 MiB for wkv_all FP8) + fold_w_/fold_b_.
  const std::size_t cat_bytes = 2 * I * g.H * 2;
  const std::size_t persistent_mtp_upper = mtp_raw_bytes + (std::size_t(16) << 20);
  const std::size_t fold_head_bytes = V * (g.rank + 1) * 2;
  const std::size_t slack = std::size_t(64) << 20;
  const std::size_t load_peak =
      g.gemm_workspace_bytes + mtp_raw_bytes + cat_bytes + persistent_mtp_upper + fold_head_bytes + slack;

  // Steady-state after `raw` and `cat` are freed:
  const std::size_t shortlist_bytes = short_K * (fp8_head ? (g.H + 4) : (2 * g.H)) + short_K * 8;
  const std::size_t local_kv = B * 4 * g.local_slots * g.kv_dim * 2 + B * 2 * (g.local_slots - g.block) * 4;
  const std::size_t global_kv = B * 2 * ctx * g.global_slot_bytes;
  const std::size_t max_rows = B * g.block;
  const std::size_t max_gamma = B * g.gamma;
  const std::size_t max_commit = B * W;
  const std::size_t wscratch_elems = std::max({kQkvRows * g.H, 2 * I * g.H, g.H * g.q_dim, g.H * I, g.short_chunk * g.H});
  const std::size_t act_scratch =
      max_rows * (2 * g.H + 2 * g.q_dim + I + kQkvRows + g.H + 2 * I) * 2 +
      max_gamma * (g.H + g.short_chunk) * 2 +
      max_gamma * (short_K + g.max_slot_extra) * 4 +
      wscratch_elems * 2 +
      g.commit_piece * (g.H + 2 * g.kv_dim) * 2 +
      max_commit * (3 * g.H + 2 * g.kv_dim) * 2 +
      (std::size_t(32) << 20);  // attn_ws + topk_ws + candidates + f32 small-batch buffers
  const std::size_t accept_bufs = (g.block + g.gamma + 1) * V * 4 + (std::size_t(16) << 20);
  const std::size_t steady =
      g.gemm_workspace_bytes + persistent_mtp_upper + fold_head_bytes + shortlist_bytes + local_kv + global_kv +
      act_scratch + accept_bufs + slack;

  return {cat_bytes, load_peak, steady, std::max(load_peak, steady)};
}

// Exact VRAM bytes allocated for batched thermal-sparse drafting (BatchStatePool::thermal_heat + BatchDrafter active_pages).
inline std::size_t estimate_batch_thermal_bytes(int max_batch, int max_ctx, int draft_thermal_budget) {
  if (draft_thermal_budget <= 0 || max_batch <= 0 || max_ctx <= 0) return 0;
  constexpr int kThermalPage = 16;
  constexpr int kThermalMaxBudgetPages = 256;
  const std::size_t max_pages = (std::size_t(max_ctx) + kThermalPage - 1) / kThermalPage;
  const int budget_pages =
      std::min(kThermalMaxBudgetPages, std::max(4, (draft_thermal_budget + kThermalPage - 1) / kThermalPage));
  const std::size_t heat_bytes = std::size_t(max_batch) * max_pages * sizeof(float);
  const std::size_t active_bytes = std::size_t(max_batch) * std::size_t(budget_pages) * sizeof(std::int32_t);
  return heat_bytes + active_bytes;
}

// Canonical CUDA-graph batch bucket count matching BatchDecoder::build_batch_buckets(max_batch).
inline int batch_decoder_bucket_count(int max_batch) {
  static constexpr int kCanonical[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64};
  int count = 0;
  for (int b : kCanonical) {
    if (b < max_batch) ++count;
  }
  for (int b = 128; b < max_batch; b <<= 1) ++count;
  return count + 1;  // +1 for max_batch itself
}

// Shared draft context sizing rule matching BatchDrafter::choose_draft_ctx().
inline int choose_draft_ctx_for_free_bytes(int max_batch, int max_ctx, std::size_t free_bytes) {
  int cap = 4096;
  if (max_batch <= 8 && free_bytes > (std::size_t(12) << 30)) cap = 65536;
  else if (free_bytes > (std::size_t(48) << 30)) cap = 16384;
  else if (free_bytes > (std::size_t(18) << 30)) cap = 8192;
  else if (free_bytes < (std::size_t(6) << 30)) cap = 2048;
  return std::max(std::min(max_ctx, 1024), std::min(max_ctx, cap));
}

struct BatchDecoderGeometry {
  std::size_t hidden = 2304;
  std::size_t vocab = 200058;
  std::size_t heads = 24;
  std::size_t head_dim = 128;
  std::size_t kv_dim = 1024;
  std::size_t inter = 1152;
  std::size_t top_k = 8;
  std::size_t proj_rows_full = 11712;
  std::size_t gate_rank = 64;
  std::size_t head_chunk = 16384;
  std::size_t num_taps = 4;
  std::size_t num_visits = 48;
  std::size_t num_sliding_visits = 40;
  std::size_t act_bytes = 2;
  std::size_t gemm_workspace_bytes = std::size_t(32) << 20;
  std::size_t bytes_per_captured_graph = std::size_t(16) << 20;
};

// Conservative VRAM estimate for BatchDecoder buffers + pk::Gemm workspace + bucket-scaled CUDA graphs.
inline std::size_t estimate_batch_decoder_bytes(int max_batch, int max_verify_width, bool dense_fp8, bool spec_enabled,
                                                std::size_t attn_ws_bytes,
                                                const BatchDecoderGeometry& g = BatchDecoderGeometry{}) {
  const std::size_t B = std::size_t(std::max(1, max_batch));
  const std::size_t W = std::size_t(spec_enabled ? std::max(1, max_verify_width) : 1);
  const std::size_t M = B * W;
  std::size_t bytes = 0;
  bytes += M * (20 * g.hidden * sizeof(float) + 5 * g.hidden * g.act_bytes);
  bytes += M * g.vocab * sizeof(float);
  bytes += M * (g.heads * g.head_dim + g.top_k * (g.inter + g.hidden) + g.hidden) * g.act_bytes;
  bytes += M * (g.proj_rows_full + g.hidden + 3 * 16) * sizeof(float);
  bytes += M * (3 * 2 * g.hidden + 3 * g.gate_rank) * g.act_bytes;
  if (M >= 2) bytes += std::size_t(3) * 8 * g.hidden * g.act_bytes;
  if (M > 8) bytes += M * g.head_chunk * sizeof(float);
  if (dense_fp8 && M > 32) bytes += g.head_chunk * g.hidden * g.act_bytes;
  bytes += attn_ws_bytes;
  if (spec_enabled) {
    bytes += M * g.num_taps * g.hidden * g.act_bytes;
    if (W > 1) {
      bytes += B * g.num_visits * 2 * (2 * g.kv_dim + 2 * g.hidden) * sizeof(float);
      bytes += B * g.num_sliding_visits * W * (2 * g.kv_dim * g.act_bytes + sizeof(std::int64_t));
      bytes += g.num_visits * M * (2 * g.kv_dim + 2 * g.hidden) * sizeof(float);
    }
  }
  bytes += g.gemm_workspace_bytes;
  // Scale graph memory with the exact captured bucket count plus lazy/verify graph headroom.
  const std::size_t n_buckets = std::size_t(batch_decoder_bucket_count(int(B)));
  bytes += n_buckets * g.bytes_per_captured_graph;
  bytes += std::size_t(spec_enabled ? 256 : 64) << 20;
  return bytes;
}

struct BatchPoolSizingInput {
  int max_batch = 1;
  int max_ctx = 0;
  bool kv_fp8 = false;
  int max_kv_tokens = 0;  // 0 = auto-size unified ring/KV pool; >0 = dedicated max_batch rings + explicit KV pages
  std::size_t free_bytes = 0;
  std::size_t decoder_reserve_bytes = 0;
  std::optional<std::size_t> vram_budget_bytes = std::nullopt;
  bool prefix_cache = true;
  int park_mb = -1;  // 0 = disabled, >0 = explicit MiB, <0 = auto

  // Model geometry defaults (Inkling-2-Mini).
  int page_size = 64;
  int window = 1024;
  int conv_k = 4;
  int num_visits = 48;
  int num_full_visits = 8;
  int num_sliding_visits = 40;
  int kv_dim = 1024;
  int hidden = 2304;
  std::size_t act_bytes = 2;
};

struct BatchPoolSizingPlan {
  bool ok = false;
  bool unified_ring_blocks = false;
  int max_pages_per_slot = 0;
  int pages_per_ring_block = 0;
  int total_pool_pages = 0;      // physical pages in k_full_pool & v_full_pool (covers KV pages + ring blocks)
  int kv_page_cap = -1;          // >=0 in explicit max_kv_tokens mode; -1 in unified mode
  int num_ring_blocks = 0;       // unified block count (unified mode) or max_batch dedicated ring blocks (explicit mode)
  int tail_kv_pages = 0;         // permanent KV-only pages at pool bottom (remainder < pages_per_ring_block)
  std::size_t page_one_side_bytes = 0;
  std::size_t bytes_per_page = 0;
  std::size_t fixed_small_bytes = 0;   // ring_pos + conv_* + slot_pos + page_table + ring ptr tables (NO scratch_full!)
  std::size_t runtime_slack_bytes = 0;
  std::size_t total_planned_bytes = 0;
  std::size_t min_required_bytes = 0;
  std::size_t effective_budget_bytes = 0;
};

// Pure-CPU sizing for BatchStatePool:
//   - Eliminates upfront [max_batch, 40, 1024, 1024] sliding rings in auto mode by sharing k_full_pool/v_full_pool
//     as 160 MiB unified blocks (160 FP8 pages or 80 FP16 pages = 1 sliding ring pair).
//   - Eliminates the double-counted 2.5 GiB base_reserve on top of decoder_reserve_bytes.
//   - Fails closed whenever even 1 full-context slot (1 ring + max_pages_per_slot) cannot fit with decoder_reserve_bytes,
//     preventing silent over-allocation that previously caused cudaGraphInstantiate OOM.
inline BatchPoolSizingPlan plan_batch_pool_sizing(const BatchPoolSizingInput& in) {
  BatchPoolSizingPlan out{};
  if (in.max_batch < 1 || in.max_ctx < 1 || in.page_size < 1) return out;
  const std::size_t B = std::size_t(in.max_batch);
  const std::size_t es = in.kv_fp8 ? 1 : 2;
  out.max_pages_per_slot = pages_needed_for_tokens(in.max_ctx, in.page_size);
  out.page_one_side_bytes =
      std::size_t(in.num_full_visits) * std::size_t(in.page_size) * std::size_t(in.kv_dim) * es;
  out.bytes_per_page = 2 * out.page_one_side_bytes;

  const std::size_t ring_one_side_bytes =
      std::size_t(in.num_sliding_visits) * std::size_t(in.window) * std::size_t(in.kv_dim) * in.act_bytes;
  if (out.page_one_side_bytes == 0 || (ring_one_side_bytes % out.page_one_side_bytes) != 0) return out;
  out.pages_per_ring_block = int(ring_one_side_bytes / out.page_one_side_bytes);

  const std::size_t ring_pos_slot_stride = std::size_t(in.num_sliding_visits) * std::size_t(in.window);
  const std::size_t conv_kv_slot_stride =
      std::size_t(in.num_visits) * std::size_t(in.conv_k - 1) * std::size_t(in.kv_dim);
  const std::size_t conv_h_slot_stride =
      std::size_t(in.num_visits) * std::size_t(in.conv_k - 1) * std::size_t(in.hidden);
  out.fixed_small_bytes =
      B * ring_pos_slot_stride * sizeof(std::int64_t) +
      2 * B * conv_kv_slot_stride * sizeof(float) +
      2 * B * conv_h_slot_stride * sizeof(float) +
      B * sizeof(std::int64_t) +
      B * std::size_t(out.max_pages_per_slot) * sizeof(std::int32_t) +
      2 * B * sizeof(void*);  // k_ring_slot_ptrs + v_ring_slot_ptrs

  out.effective_budget_bytes =
      in.vram_budget_bytes.has_value() ? std::min(in.free_bytes, *in.vram_budget_bytes) : in.free_bytes;

  const int max_possible_kv_pages = in.max_batch * out.max_pages_per_slot;
  if (in.max_kv_tokens > 0) {
    out.unified_ring_blocks = false;
    const int req_kv_pages = pages_needed_for_tokens(in.max_kv_tokens, in.page_size);
    const int kv_pages = std::min(max_possible_kv_pages, std::max(out.max_pages_per_slot, req_kv_pages));
    out.kv_page_cap = kv_pages;
    out.num_ring_blocks = in.max_batch;
    out.tail_kv_pages = kv_pages;
    out.total_pool_pages = kv_pages + in.max_batch * out.pages_per_ring_block;
    out.runtime_slack_bytes = 0;
    out.total_planned_bytes =
        out.fixed_small_bytes + std::size_t(out.total_pool_pages) * out.bytes_per_page + in.decoder_reserve_bytes;
    out.min_required_bytes = out.total_planned_bytes;
    out.ok = check_vram_lease_fit(in.vram_budget_bytes, out.total_planned_bytes).ok &&
             (in.free_bytes == 0 || out.total_planned_bytes <= in.free_bytes);
    return out;
  }

  // Auto-sized unified ring/KV block pool mode: every 160 MiB block dynamically serves as 1 sliding ring OR P KV pages.
  out.unified_ring_blocks = true;
  out.kv_page_cap = -1;
  const int min_required_pages = out.pages_per_ring_block + out.max_pages_per_slot;  // 1 ring + 1 full-ctx slot
  const std::size_t min_pool_bytes = std::size_t(min_required_pages) * out.bytes_per_page;

  std::size_t base_slack = 0;
  std::size_t park_reserve = 0;
  if (in.prefix_cache && in.park_mb > 0) {
    park_reserve = std::size_t(in.park_mb) << 20;
  }
  if (!in.vram_budget_bytes.has_value()) {
    base_slack = std::min<std::size_t>(std::size_t(384) << 20, in.free_bytes / 8);
    if (in.prefix_cache && in.park_mb < 0) {
      // Reserve modest auto-park headroom ONLY from surplus above minimum 1-slot pool + base slack.
      const std::size_t floor_needed = out.fixed_small_bytes + in.decoder_reserve_bytes + base_slack + min_pool_bytes;
      if (out.effective_budget_bytes > floor_needed + (std::size_t(512) << 20)) {
        const std::size_t surplus = out.effective_budget_bytes - floor_needed;
        park_reserve = std::min<std::size_t>(std::size_t(512) << 20, surplus / 4);
      }
    }
  }
  out.runtime_slack_bytes = base_slack + park_reserve;

  const std::size_t non_pool_bytes = out.fixed_small_bytes + in.decoder_reserve_bytes + out.runtime_slack_bytes;
  out.min_required_bytes = non_pool_bytes + min_pool_bytes;
  if (out.effective_budget_bytes < out.min_required_bytes) {
    out.ok = false;
    return out;
  }

  const std::size_t avail = out.effective_budget_bytes - non_pool_bytes;
  const int fit_pages = int(avail / out.bytes_per_page);
  const int max_useful_pages = in.max_batch * out.pages_per_ring_block + max_possible_kv_pages;
  out.total_pool_pages = std::min(max_useful_pages, fit_pages);
  out.num_ring_blocks = out.total_pool_pages / out.pages_per_ring_block;
  out.tail_kv_pages = out.total_pool_pages % out.pages_per_ring_block;
  if (out.total_pool_pages < min_required_pages || out.num_ring_blocks < 1) {
    out.ok = false;
    return out;
  }
  out.total_planned_bytes =
      out.fixed_small_bytes + std::size_t(out.total_pool_pages) * out.bytes_per_page + in.decoder_reserve_bytes;
  out.ok = check_vram_lease_fit(in.vram_budget_bytes, out.total_planned_bytes).ok;
  return out;
}

// Selects the largest speculative verify width W in {8, 4, 2} that leaves enough VRAM for BatchDrafter steady state
// AND a valid BatchStatePool (at least 1 ring + max_pages_per_slot, or explicit max_kv_tokens) + BatchDecoder(W).
template <typename DecoderEstFn>
inline int choose_batch_verify_width(const BatchPoolSizingInput& base_pool_in, std::size_t drafter_steady_bytes,
                                     DecoderEstFn&& decoder_est_bytes_fn) {
  int chosen = 2;
  for (int cand_w : {8, 4, 2}) {
    BatchPoolSizingInput probe = base_pool_in;
    probe.free_bytes =
        base_pool_in.free_bytes > drafter_steady_bytes ? (base_pool_in.free_bytes - drafter_steady_bytes) : 0;
    if (base_pool_in.vram_budget_bytes.has_value()) {
      const std::size_t b = *base_pool_in.vram_budget_bytes;
      probe.vram_budget_bytes = b > drafter_steady_bytes ? (b - drafter_steady_bytes) : 0;
    }
    probe.decoder_reserve_bytes = decoder_est_bytes_fn(cand_w);
    const BatchPoolSizingPlan plan = plan_batch_pool_sizing(probe);
    if (plan.ok) {
      chosen = cand_w;
      break;
    }
    chosen = cand_w;
  }
  return chosen;
}

// Plans per-slot active verify widths w_cap[b] and shared launch bucket W_batch.
// Invariants:
//   - Each active slot is clamped to lead_confident + 1 (at most lead_confident active drafts).
//   - Each slot respects remaining_emissions, step_max_tokens, max_ctx, and its reserved lifetime page ceiling.
//   - Aggregate extra KV page demand never exceeds spec_page_budget.
//   - Shared launch bucket W_batch in {1, 2, 4, 8} pads only the shared launch shape >= max_b(w_cap[b]).
inline VerifyWidthPlan plan_batch_verify_widths(std::span<const VerifySlotInput> slots, int max_verify_width,
                                                int page_size, int spec_page_budget) {
  VerifyWidthPlan plan;
  const int B = int(slots.size());
  const int max_w = std::max(1, max_verify_width);
  plan.w_cap.assign(static_cast<std::size_t>(B), 1);
  if (B == 0) return plan;

  for (int b = 0; b < B; ++b) {
    const VerifySlotInput& s = slots[std::size_t(b)];
    int w_lim = std::min(max_w, std::max(0, s.lead_confident) + 1);
    if (s.remaining_emissions > 0) {
      w_lim = std::min(w_lim, s.remaining_emissions);
    } else {
      w_lim = 1;
    }
    if (s.step_max_tokens > 0) {
      w_lim = std::min(w_lim, s.step_max_tokens);
    }
    if (s.max_ctx > 0) {
      w_lim = std::min(w_lim, std::max(1, s.max_ctx - s.pos));
    }
    if (s.max_pos_res > 0) {
      w_lim = std::min(w_lim, std::max(1, s.max_pos_res - s.pos));
    }
    plan.w_cap[std::size_t(b)] = std::clamp(w_lim, 1, max_w);
  }

  auto extra_for = [&](int b) -> int {
    const VerifySlotInput& s = slots[std::size_t(b)];
    const int need = pages_needed_for_tokens(s.pos + plan.w_cap[std::size_t(b)], page_size);
    return need > s.current_pages ? (need - s.current_pages) : 0;
  };
  auto calc_total_extra = [&]() -> int {
    int sum = 0;
    for (int b = 0; b < B; ++b) sum += extra_for(b);
    return sum;
  };

  int total_extra = calc_total_extra();
  const int budget = std::max(0, spec_page_budget);
  while (total_extra > budget) {
    int best_b = -1;
    int best_w = 1;
    for (int b = 0; b < B; ++b) {
      if (extra_for(b) > 0 && plan.w_cap[std::size_t(b)] > best_w) {
        best_w = plan.w_cap[std::size_t(b)];
        best_b = b;
      }
    }
    if (best_b < 0) break;
    const VerifySlotInput& s = slots[std::size_t(best_b)];
    const int fit_in_cur_pages = s.current_pages * page_size - s.pos;
    plan.w_cap[std::size_t(best_b)] = std::max(1, std::min(plan.w_cap[std::size_t(best_b)] - 1, fit_in_cur_pages));
    total_extra = calc_total_extra();
  }

  int max_w_active = 1;
  for (int b = 0; b < B; ++b) max_w_active = std::max(max_w_active, plan.w_cap[std::size_t(b)]);
  plan.W_batch = canonical_verify_width(max_w_active, max_w);
  plan.total_extra_pages = total_extra;
  return plan;
}

// Deterministic staggered arrival controller supporting TWO exact modes:
//   1. Exact emission-point mode (default): caps each cohort-1 request's per-step width so every cohort-1
//      request lands on EXACTLY `join_tokens_per_req` (zero overshoot between 1 tok/round plain and k tok/round spec!),
//      then offers cohort 2 at the exact common emission state.
//   2. External arrival-trace mode: replays an identical frozen arrival schedule `arrival_ms[0..C-1]` (in ms from t=0)
//      across both plain and spec arms without artificial step caps.
// Zero-result steps below token budget are classified separately in `aborted_zero_result` (never `completed`).
struct StaggeredBenchmarkState {
  int total_requests = 0;
  int cohort1_size = 0;
  int join_tokens_per_req = 0;
  int join_milestone_tokens = 0;
  bool use_external_trace = false;
  std::vector<double> arrival_ms;
  int next_trace_idx = 0;
  bool cohort2_offered = false;

  int offered = 0;
  int admitted = 0;
  int completed = 0;
  int aborted_zero_result = 0;
  int dropped = 0;
  int deferred_attempts = 0;
  int eos_first_token = 0;
  int eos_stopped = 0;
  int max_token_stopped = 0;

  int cohort1_emitted = 0;
  int cohort1_emitted_at_join = 0;
  int cohort1_active_at_join = 0;
  int cohort1_parked_steps = 0;
  int join_round = -1;
  double join_elapsed_ms = 0.0;

  std::deque<int> pending;

  void init(int C, int tokens_per_req, int join_per_req = 0) {
    *this = StaggeredBenchmarkState{};
    total_requests = std::max(0, C);
    cohort1_size = std::max(1, total_requests / 2);
    if (cohort1_size > total_requests) cohort1_size = total_requests;
    join_tokens_per_req = join_per_req > 0 ? join_per_req : std::max(1, tokens_per_req / 4);
    join_tokens_per_req = std::min(join_tokens_per_req, std::max(1, tokens_per_req));
    join_milestone_tokens = cohort1_size * join_tokens_per_req;
    for (int i = 0; i < cohort1_size; ++i) {
      pending.push_back(i);
      ++offered;
    }
    if (cohort1_size >= total_requests) cohort2_offered = true;
  }

  void init_external_trace(std::vector<double> trace_ms) {
    for (std::size_t i = 0; i < trace_ms.size(); ++i) {
      if (!std::isfinite(trace_ms[i]) || trace_ms[i] < 0.0) {
        throw std::invalid_argument("arrival trace timestamps must be finite and >= 0");
      }
      if (i > 0 && trace_ms[i] < trace_ms[i - 1]) {
        throw std::invalid_argument("arrival trace timestamps must be nondecreasing");
      }
    }
    *this = StaggeredBenchmarkState{};
    use_external_trace = true;
    arrival_ms = std::move(trace_ms);
    total_requests = int(arrival_ms.size());
    cohort1_size = 0;
    for (double t : arrival_ms)
      if (t <= 0.0) ++cohort1_size;
    if (cohort1_size == 0 && total_requests > 0) cohort1_size = 1;
    next_trace_idx = 0;
    offer_arrivals_at_ms(0.0, 0, 0);
  }

  // Returns true when cohort-1 lane `req_idx` has already reached `join_tokens_per_req` and must be parked
  // until the rest of cohort 1 catches up so heterogeneous acceptance widths NEVER overshoot the join milestone.
  // Never parks while cohort-1 requests remain deferred in `pending` (admitted < cohort1_size) to prevent deadlock.
  bool is_parked_at_milestone(int req_idx, int generated) const {
    if (use_external_trace || cohort2_offered) return false;
    if (!pending.empty() || admitted < cohort1_size) return false;
    return req_idx < cohort1_size && generated >= join_tokens_per_req;
  }

  bool should_step_lane(int req_idx, int generated) const { return !is_parked_at_milestone(req_idx, generated); }

  // Per-step emission cap for slot `req_idx` (currently at `generated` tokens).
  // In exact emission-point mode, caps cohort-1 slots before join so they NEVER overshoot `join_tokens_per_req`.
  // Parked lanes must be excluded from stepping via `should_step_lane()`. Returns 0 when unconstrained.
  int step_max_tokens_for(int req_idx, int generated) const {
    if (use_external_trace || cohort2_offered) return 0;
    if (req_idx >= cohort1_size) return 0;
    if (!pending.empty() || admitted < cohort1_size) return 0;
    if (generated >= join_tokens_per_req) return 0;
    return join_tokens_per_req - generated;
  }

  // Offers arrivals due at `elapsed_ms` (external trace mode).
  void offer_arrivals_at_ms(double elapsed_ms, int current_round, int cohort1_active_now) {
    if (!use_external_trace) return;
    while (next_trace_idx < total_requests && arrival_ms[std::size_t(next_trace_idx)] <= elapsed_ms) {
      if (!cohort2_offered && next_trace_idx >= cohort1_size) {
        cohort2_offered = true;
        cohort1_emitted_at_join = cohort1_emitted;
        cohort1_active_at_join = cohort1_active_now;
        join_round = current_round;
        join_elapsed_ms = elapsed_ms;
      }
      pending.push_back(next_trace_idx);
      ++offered;
      ++next_trace_idx;
    }
    if (next_trace_idx >= total_requests) cohort2_offered = true;
  }

  // In exact emission-point mode, offers cohort 2 as soon as every live cohort-1 slot has reached
  // `join_tokens_per_req` (so total cohort-1 emissions equal EXACTLY `join_milestone_tokens` when none hit early EOS),
  // or when cohort 1 has drained early.
  void maybe_offer_cohort2(int current_round, int cohort1_active_now, int cohort1_below_join_now,
                           double elapsed_ms = 0.0) {
    if (use_external_trace) {
      offer_arrivals_at_ms(elapsed_ms, current_round, cohort1_active_now);
      return;
    }
    if (cohort2_offered) return;
    if (pending.empty() && cohort1_below_join_now == 0) {
      cohort2_offered = true;
      cohort1_emitted_at_join = cohort1_emitted;
      cohort1_active_at_join = cohort1_active_now;
      join_round = current_round;
      join_elapsed_ms = elapsed_ms;
      for (int i = cohort1_size; i < total_requests; ++i) {
        pending.push_back(i);
        ++offered;
      }
    }
  }

  bool has_unoffered() const {
    return use_external_trace ? (next_trace_idx < total_requests) : !cohort2_offered;
  }

  double next_arrival_ms() const {
    if (use_external_trace && next_trace_idx < total_requests) return arrival_ms[std::size_t(next_trace_idx)];
    return 0.0;
  }

  void note_emitted(int req_idx, int count) {
    if (req_idx < cohort1_size) cohort1_emitted += count;
  }

  bool accounting_consistent() const {
    return offered == total_requests && (admitted + dropped) == offered &&
           (completed + aborted_zero_result) == admitted && pending.empty() && !has_unoffered();
  }
};

}  // namespace ingine::model
