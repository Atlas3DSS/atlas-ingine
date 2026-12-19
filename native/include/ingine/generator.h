// The token generator interface the server drives (mirror of engine.Engine.generate). CUDA-free so the
// scheduler, the HTTP layer and their tests build without the model; ingine_model implements make_generator.
#pragma once

#include "ingine/elastic_kv_policy.h"
#include "ingine/logprobs.h"
#include "ingine/loop_detector.h"
#include "ingine/ngram_backend.h"
#include "ingine/ngram_drafter.h"
#include "ingine/persona.h"
#include "ingine/platos_key.h"
#include "ingine/prefix_cache.h"
#include "ingine/qsa_sidecar.h"
#include "ingine/runtime_policy.h"
#include "ingine/stop_channel.h"
#include "ingine/token_masker.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::model {

// Full-attention KV cache sharing mode across loop passes (layers 11 and 17).
// PerPass (default): all 8 full-attention visits (L5, L11x3, L17x3, L23) have independent KV slots.
// LastFull (opt-in): L11 passes 0..2 share one slot and L17 passes 0..2 share one slot (4 full slots total);
// prior tokens use the final pass's persisted KV while sliding rings (40) and conv states (48) stay pass-local.
enum class KvCacheMode : std::uint8_t {
  PerPass = 0,
  LastFull = 1,
};

inline const char* to_string(KvCacheMode mode) {
  switch (mode) {
    case KvCacheMode::LastFull: return "last_full";
    default: return "per_pass";
  }
}

inline KvCacheMode parse_kv_cache_mode(std::string_view s) {
  if (s == "per_pass") return KvCacheMode::PerPass;
  if (s == "last_full") return KvCacheMode::LastFull;
  throw std::invalid_argument("invalid kv_cache_mode '" + std::string(s) + "' (expected 'per_pass' or 'last_full')");
}

// Training-free Loop-wise Contrastive Decoding (Apple LoopCD, arXiv:2610.02185) for looped architectures (L >= 2).
// Off (default): standard decoding from final pass h_L (zero overhead, 100% bit-identical to baseline).
// LogitsAdaptive: fused single-pass dual-vector lm_head GEMV over h_L and h_{L-1} with adaptive omega = omega_max * (1 - (p1 - p2)).
// Hidden: pre-coda hidden-state extrapolation h' = h_L + omega * (h_L - h_{L-1}) before coda layers 18..23.
enum class LoopCdMode : std::uint8_t {
  Off = 0,
  LogitsAdaptive = 1,
  Hidden = 2,
};

inline const char* to_string(LoopCdMode mode) {
  switch (mode) {
    case LoopCdMode::LogitsAdaptive: return "logits-adaptive";
    case LoopCdMode::Hidden: return "hidden";
    default: return "off";
  }
}

inline LoopCdMode parse_loopcd_mode(std::string_view s) {
  if (s == "off") return LoopCdMode::Off;
  if (s == "logits-adaptive") return LoopCdMode::LogitsAdaptive;
  if (s == "hidden") return LoopCdMode::Hidden;
  throw std::invalid_argument("invalid loopcd mode '" + std::string(s) +
                              "' (expected 'off', 'logits-adaptive', or 'hidden')");
}

inline constexpr float default_loopcd_omega(LoopCdMode mode) noexcept {
  switch (mode) {
    case LoopCdMode::LogitsAdaptive: return 0.5f;
    case LoopCdMode::Hidden: return 0.3f;
    default: return 0.0f;
  }
}

inline constexpr float effective_loopcd_omega(LoopCdMode mode, float requested) noexcept {
  if (mode == LoopCdMode::Off) return 0.0f;
  return requested >= 0.0f ? requested : default_loopcd_omega(mode);
}

// Opt-in attention projection requantization (#888): applies only to Inkling-2-Mini attention projections
// (wproj + wo). Off (default) preserves baseline BF16/FP8 bit-for-bit.
enum class AttnRequantMode : std::uint8_t {
  Off = 0,
  Q5K = 1,
};

inline const char* to_string(AttnRequantMode mode) {
  switch (mode) {
    case AttnRequantMode::Q5K: return "q5_k";
    default: return "off";
  }
}

inline AttnRequantMode parse_attn_requant_mode(std::string_view s) {
  if (s == "off") return AttnRequantMode::Off;
  if (s == "q5_k") return AttnRequantMode::Q5K;
  throw std::invalid_argument("invalid attn_requant mode '" + std::string(s) +
                              "' (expected 'off' or 'q5_k')");
}

struct Sampling {
  float temperature = 1.0f;  // 0 => greedy
  float top_p = 1.0f;
  int top_k = 0;  // 0 => disabled
  std::optional<uint64_t> seed;
  // Token ids masked to -inf before argmax/sampling (e.g. <|content_invoke_tool_json|> when no tools are provided).
  std::vector<int32_t> banned_tokens;
  // Teacher-forced replay (test/benchmark only; empty = off): generate() emits exactly these tokens
  // (max_new_tokens is capped at their count), running its real loop along them: plain decoding samples as
  // usual and then takes the forced token; speculative decoding accepts a draft iff it equals the forced token
  // and continues with the forced token after the accepted run. Fills GenerateStats::spec_trace.
  std::span<const int32_t> forced;
  // Optional resolved persona/mech-interp profile for this request (nullptr => unhooked fast path).
  std::shared_ptr<const persona::PersonaProfile> persona;
  // Optional token-level constrained decoding masker (e.g. JSON / JSON-Schema FSM; nullptr => zero overhead).
  std::shared_ptr<TokenMasker> logit_masker;
  // Opt-in first-step FP32 logits capture in GenerateStats::first_step_logits (default false => zero overhead).
  bool capture_first_logits = false;
  // Opt-in OpenAI-compatible token logprobs (default false => zero overhead).
  bool logprobs = false;
  int top_logprobs = 0;  // 0..20 when logprobs == true
  // Per-token logprob sink attached by Scheduler when logprobs == true (empty => zero overhead).
  std::function<void(TokenLogprob)> on_logprob;
  // Optional per-request lossless suffix n-gram speculative drafting override (nullopt => server default).
  std::optional<NgramDraftPolicy> ngram_draft_policy;
  // Optional shared dual-polarity corpus ring (positive verified draft spans + state-scoped tombstones).
  std::shared_ptr<const NgramCorpusRing> ngram_corpus_ring;
  std::string ngram_tokenizer_sha256;
  std::uint64_t dual_polarity_state_hash = 0;  // 0 => unscoped (matches eternal tombstones only)
  // Optional channel-scoped stop-token filter (suppresses non-EOS turn stops inside <think>...</think>).
  StopChannelConfig stop_channel{};
  // Exact deterministic loop detector configuration (ForceOff guarantees bit-exact 0-ULP bypass).
  LoopDetectorConfig loop_guard{};
  // Per-request execution bypass flags resolved by runtime_policy.h (true => 0-diff bypass).
  bool disable_ngram_draft = false;
  bool disable_ple_overlay = false;
  bool disable_verified_ledger = false;
};

// The token whose embedding an image token replaces (<|unused_200054|>, the chat template's image placeholder).
inline constexpr std::int32_t IMAGE_PLACEHOLDER_ID = 200054;

// One image of a prompt. The chat template marks an image with one placeholder token; the prompt holds
// tokens() ids in its place, one per 40x40-pixel tile in raster order, whose embeddings the vision tower
// computes from the pixels. These ids are negative (never a vocabulary id) and a function of the image
// content and the tile index (image::token_id), so prompts compare equal exactly when their images do.
struct PromptImage {
  int pos = 0;                                           // prompt position of the image's first token
  int height = 0, width = 0;                             // pixels
  std::shared_ptr<const std::vector<std::uint8_t>> rgb;  // [height, width, 3]
  [[nodiscard]] int rows() const { return (height + 39) / 40; }
  [[nodiscard]] int cols() const { return (width + 39) / 40; }
  [[nodiscard]] int tokens() const { return rows() * cols(); }
};

// A prompt: token ids, images in position order (without overlap), optional verified root-prefix snapshot
// boundary hint (0 = none; never a trust key), optional cache isolation namespace, per-request bypass,
// and optional verified pre-<think> dual-snapshot boundary hint (0 = none; strictly inside (0, ids.size())).
struct Prompt {
  std::span<const std::int32_t> ids;
  std::span<const PromptImage> images;
  int root_prefix_tokens = 0;
  std::string cache_namespace;
  bool bypass_prefix_cache = false;
  int pre_think_prefix_tokens = 0;
};

// Validates that `root_prefix_tokens` lies inside [0, ids.size()] and does not straddle any PromptImage.
// Returns the validated boundary (or 0 if invalid/out-of-range).
inline int validate_root_prefix_tokens(std::span<const std::int32_t> ids, std::span<const PromptImage> images,
                                       int root_prefix_tokens) noexcept {
  if (root_prefix_tokens <= 0 || std::size_t(root_prefix_tokens) > ids.size()) return 0;
  for (const PromptImage& img : images) {
    if (img.pos < root_prefix_tokens && img.pos + img.tokens() > root_prefix_tokens) return 0;
  }
  return root_prefix_tokens;
}

// Validates that `pre_think_prefix_tokens` lies strictly inside (0, ids.size()) and does not straddle any
// PromptImage. Returns the validated boundary (or 0 if invalid/out-of-range).
inline int validate_pre_think_prefix_tokens(std::span<const std::int32_t> ids, std::span<const PromptImage> images,
                                            int pre_think_prefix_tokens) noexcept {
  if (pre_think_prefix_tokens <= 0 || std::size_t(pre_think_prefix_tokens) >= ids.size()) return 0;
  for (const PromptImage& img : images) {
    if (img.pos < pre_think_prefix_tokens && img.pos + img.tokens() > pre_think_prefix_tokens) return 0;
  }
  return pre_think_prefix_tokens;
}

// How the prompt reused the state of earlier requests (reused_tokens were not prefilled again).
enum class Reuse {
  None,            // empty state, the whole prompt prefilled
  Extend,          // the prompt extends the tokens in the state (previous prompt + processed generated tokens)
  Checkpoint,      // restored the checkpoint taken after the previous prompt's prefill (a prefix of this prompt)
  Parked,          // restored a parked conversation's checkpoint in VRAM (a prefix of this prompt; RuntimeOptions::park_mb)
  RootCheckpoint,  // restored a verified root-prefix (system+tools) checkpoint
  HostParked,      // restored a parked conversation's checkpoint from pinned host RAM
  PagedPrefix,     // restored a shared paged full-KV + recurrent prefix checkpoint (batched B>1)
};
inline const char* to_string(Reuse reuse) {
  switch (reuse) {
    case Reuse::Extend: return "extend";
    case Reuse::Checkpoint: return "checkpoint";
    case Reuse::Parked: return "parked";
    case Reuse::RootCheckpoint: return "root_checkpoint";
    case Reuse::HostParked: return "host_parked";
    case Reuse::PagedPrefix: return "paged_prefix";
    default: return "none";
  }
}

// One speculative round of a forced replay: verify width, accepted drafts, the drafts that would have been
// accepted had all 7 been verified, and GPU time of the round's verify (+ acceptance) and of its draft.
struct SpecRoundRecord {
  int width = 0, accepted = 0, accepted_all = 0;
  float verify_ms = 0, draft_ms = 0;
};

struct GenerateStats {
  int prompt_tokens = 0, reused_tokens = 0, generated_tokens = 0;
  Reuse reuse = Reuse::None;
  // Actual bytes copied to restore reused model state, restore time, and cache evictions during this request.
  // std::nullopt means the backend/path did not measure the metric (never reported as a synthetic zero).
  std::optional<std::uint64_t> restored_bytes;
  std::optional<double> restore_seconds;
  std::optional<int> cache_evictions;
  double prefill_seconds = 0, decode_seconds = 0;
  int spec_rounds = 0, spec_accepted = 0;
  std::vector<SpecRoundRecord> spec_trace;  // forced replay only
  // Images: tokens of the prompt's images, how many images the vision tower encoded for this request (those
  // not inside the reused prefix) and its time (part of prefill_seconds).
  int image_tokens = 0, images_encoded = 0;
  double vision_seconds = 0;
  // Elastic KV mode telemetry ("dense" when prompt fits dense VRAM, "elastic-arm3" when Arm3 overflow engaged).
  std::string kv_mode = "dense";
  std::string kv_warning;
  std::uint64_t elastic_parked_ram_bytes = 0;
  std::uint64_t elastic_ram_q4_bytes = 0;
  int elastic_compactions = 0;
  int elastic_rehydrated_pages = 0;
  // Tier-3 NVMe spill of this request (all zero unless --nvme-spill-file is configured).
  std::uint64_t elastic_spilled_pages = 0;
  std::uint64_t elastic_spilled_disk_bytes = 0;
  std::uint64_t elastic_spill_rehydrated_pages = 0;
  // Populated only when Sampling::capture_first_logits is true (empty by default).
  std::vector<float> first_step_logits;
  // Model-agnostic lossless suffix n-gram speculative drafting telemetry (all zero when disabled).
  NgramDraftTelemetry ngram_draft{};
  // Exact deterministic loop detector telemetry (empty / zero when ForceOff or no loop detected).
  std::optional<LoopWitness> loop_witness;
  int loop_events = 0;
  int loop_bans_applied = 0;
  int loop_rollbacks_applied = 0;
  bool stopped_by_loop = false;
};

// Runtime status & counters for live Room-B PLE / DeepSeek Engram n-gram overlay patching (PLOVL01).
struct PleOverlayStatus {
  bool supported = false;
  bool active = false;
  std::uint64_t entry_count = 0;
  std::uint64_t overlay_bytes = 0;
  std::uint64_t serialized_bytes = 0;
  std::uint64_t overlay_hits = 0;
  std::uint64_t base_ple_edits = 0;
  std::uint64_t ple_cache_hits = 0;
  std::uint64_t ple_cache_misses = 0;
  std::uint64_t ple_cache_evictions = 0;
  std::uint64_t ple_cache_bytes = 0;
  std::uint64_t ple_cache_slots = 0;
  std::uint64_t ple_mmap_bytes = 0;
  std::uint64_t ple_table_rows = 0;
  int ple_head_dim = 0;
  int ple_n_heads = 0;
  std::uint64_t prefix_cache_invalidations = 0;
};

// Result of a zero-copy Copy-on-Write KV fork of an active batch slot (CowContextNode::cow_fork).
struct CowForkSlotResult {
  int child_slot = -1;
  int shared_committed_pages = 0;
  std::uint64_t parent_kv_bytes_copied = 0;  // strictly 0 B for shared committed parent KV pages
  int forked_tokens = 0;
};

// Result of snapping an active slot's KV tape back to an earlier loop-entry checkpoint `t_entry`.
struct CowSnapBackSlotResult {
  int slot = -1;
  int t_entry = 0;
  int pages_reclaimed = 0;
  std::uint64_t parent_kv_bytes_copied = 0;
  std::int32_t banned_token = -1;
};

// Aggregate allocator-verified CoW KV fork / snap-back telemetry exposed via /health and /stats.
struct CowForkGeneratorStats {
  bool supported = false;
  std::uint64_t cow_forks_total = 0;
  std::uint64_t parent_pages_shared = 0;
  std::uint64_t parent_kv_bytes_copied_on_fork = 0;
  std::uint64_t private_pages_allocated = 0;
  std::uint64_t snapbacks_total = 0;
  std::uint64_t pages_reclaimed_total = 0;
};

// Snapshot of 3-tier KV residency (Tier-1 GPU, Tier-2 Host RAM Q4_0, Tier-3 NVMe spill).
struct ElasticKvTierCounters {
  int prompt_tokens = 0;
  int tier1_active_tokens = 0;
  std::uint64_t tier1_active_kv_bytes = 0;
  std::uint64_t tier2_ram_q4_pages = 0;
  std::uint64_t tier2_ram_q4_bytes = 0;
  std::uint64_t tier2_ram_index_bytes = 0;
  std::uint64_t tier2_ram_total_bytes = 0;
  std::uint64_t tier3_nvme_spilled_pages = 0;
  std::uint64_t tier3_nvme_spilled_bytes = 0;
  std::uint64_t tier3_nvme_rehydrated_pages = 0;
  std::uint64_t tier3_nvme_crc_errors = 0;
  std::uint64_t tier3_nvme_io_errors = 0;
  int compactions = 0;
  int rehydrated_pages = 0;
};

// Thread-safe Elastic KV telemetry reported by GET /health and startup logs.
// Live counters update during compaction/rehydration; last_request and cumulative persist after
// each request completes (even after an unlink-on-close NVMe scratch file is removed).
struct ElasticKvTelemetry {
  bool enabled = false;
  std::string mode = "dense";  // "dense" or "elastic-arm3"
  int tier1_max_ctx_tokens = 0;
  int tier1_vram_max_tokens = 0;
  int tier1_vram_target_tokens = 0;
  std::string tier1_kv_format;
  std::uint64_t tier1_allocated_kv_bytes = 0;
  std::optional<std::uint64_t> tier2_ram_q4_cap_bytes;
  bool tier3_nvme_enabled = false;
  std::string tier3_nvme_spill_path;
  bool tier3_nvme_unlink_on_close = true;
  bool retrieval_v3_preset = false;
  bool request_active = false;
  ElasticKvTierCounters live;
  bool has_last_request = false;
  ElasticKvTierCounters last_request;
  std::uint64_t cumulative_requests = 0;
  std::uint64_t cumulative_compactions = 0;
  std::uint64_t cumulative_spilled_pages = 0;
  std::uint64_t cumulative_spilled_bytes = 0;
  std::uint64_t cumulative_spill_rehydrated_pages = 0;
  std::uint64_t cumulative_crc_errors = 0;
  std::uint64_t cumulative_io_errors = 0;
};

using PrefillCallback = std::function<void(const GenerateStats&)>;

struct RuntimeOptions {
  std::filesystem::path model_dir, ablation;  // empty ablation: original model
  int max_ctx = 65536;
  // Tokens per prefill chunk. 3072 (the largest the sliding attention takes) reads a long prompt 6-10% faster
  // than 2048 for 0.38 GB more scratch; results differ between chunk sizes only by rounding.
  int prefill_chunk = 3072;
  bool dense_fp8 = true, kv_fp8 = false, kv_q4 = false, spec = false;
  // FP4 (E2M1) full-attention values with FP8 keys in the TP batch pool (needs kv_fp8): 0.75 of the FP8 pool.
  bool kv_fp4v = false;
  std::filesystem::path dflash2_dir;  // optional DFlash2DraftModel dir (implies native DFlash2 drafter when spec=true)
  // Thermal-Sparse Speculative Drafting (#1034):
  //   draft_thermal_budget < 0:  unset (uses INGINE_DRAFT_THERMAL_BUDGET if > 0, else 0 = off).
  //   draft_thermal_budget == 0: explicitly disabled (stock drafter, overrides INGINE_DRAFT_THERMAL_BUDGET).
  //   draft_thermal_budget > 0:  restricts drafter context attention to top-K thermal pages (PAGE=16) + sinks +
  //                              recent tail (tokens, rounded up to multiple of 16, max 4096). Target verifier
  //                              still verifies over full KV; token-level parity depends on target verification
  //                              precision and determinism.
  //   draft_thermal_rope:        DFlash2 Hook B RoPE mode: "" (unset -> INGINE_DF2_THERMAL_ROPE or "post"),
  //                              "post", "compact", or "window".
  int draft_thermal_budget = -1;
  std::string draft_thermal_rope;
  KvCacheMode kv_cache_mode = KvCacheMode::PerPass;
  float spec_threshold = 0.8f;
  // Auto-disable batched speculative/MTP decoding when live concurrency exceeds this threshold.
  // Default 3; 0 disables the cutoff (legacy always-on behavior).
  int mtp_max_concurrency = 3;
  // Model-agnostic lossless O(1) suffix n-gram speculative drafting (works on any generative backend).
  // Default ForceOff preserves 0-ULP baseline behavior unless --ngram-draft auto|on is passed.
  NgramDraftConfig ngram_draft{};
  // Conversation parking: device memory (MiB) for the checkpoints of conversations displaced by another
  // one, least recently used evicted, all released when a device allocation fails; 0 disables; negative:
  // min(3072, free memory after start-up - 4096), at least 0.
  int park_mb = -1;
  // Bounded pinned host-RAM parking tier (MiB) for checkpoints evicted from VRAM or parked when park_mb=0
  // (LRU eviction, graceful fallback under host memory pressure; default 0 = opt-in).
  int park_host_mb = 0;
  // Symmetric prefix-cache toggle for both B=1 and B>1 (false = cache-off parity baseline, zero reuse).
  bool prefix_cache = true;
  // Image input: load the vision tower (636 MB of the checkpoint, resident) and accept prompts with images.
  bool vision = false;
  // Audio input: load the audio tower (for multimodal encoders such as EmbeddingGemma 2).
  bool audio = false;
  // Dynamic 3-tier MoE expert offloading (atlas-6g-homology):
  //   offload_vram_mb == 0: disabled (all experts resident in VRAM).
  //   offload_vram_mb > 0:  target VRAM cap in MiB (e.g. 6144 for 6 GB GPUs); non-expert weights, KV cache,
  //                         and static homology-pinned HOT experts + dynamic LRU pool stay inside this cap.
  //   offload_ram_mb:       pinned host RAM cap in MiB for WARM experts (default 12288 inside 16 GB RAM);
  //                         any remaining COLD experts stream on demand from read-only NVMe mmap.
  //   offload_mode:         "auto" (dma-lru), "dma-lru" (3-tier async PCIe DMA + dynamic VRAM LRU), or
  //                         "uva" (2-tier HOT VRAM + zero-copy UVA pinned RAM, CUDA-graph capturable).
  int offload_vram_mb = 0;
  int offload_ram_mb = 12288;
  // qwen4exp / deepseek_v4: host RAM cap in MiB for the decoded-F32 PLE/Engram row cache
  // (0 = default 524,288 rows / ~320 MiB at head_dim=160).
  int ple_cache_mb = 0;
  // qwen4exp / deepseek_v4: optional startup Room-B PLOVL01 n-gram overlay file (.pleovl binary or .json).
  std::filesystem::path ple_overlay_path;
  // Unified N-Gram acceleration / memory policy (Auto | ForceOn | ForceOff) and explicit backend override.
  ngram::PolicyMode ngram_policy = ngram::PolicyMode::Auto;
  std::optional<ngram::NGramBackendKind> ngram_kind;
  std::string offload_mode = "auto";
  std::filesystem::path expert_ranking;     // optional JSON per-layer [24][128] homology/frequency scores
  std::filesystem::path dump_router_stats;  // optional JSON output path for observed [24][128] router hits
  // GPU-side Paged Experts + Next-Layer Predicted Pre-Copy + Paper 2 Domain-Warm Residency (#815; default OFF):
  //   enable_paged_experts:       K GPU resident slots/layer + pinned UVA host store; 100% CUDA-graph capturable.
  //   paged_experts_slots:        resident GPU slots K per layer (0 = auto from VRAM cap or 64; valid 8..128).
  //   paged_experts_precopy:      overlap next-layer predicted experts on side stream (default true when paged).
  //   paged_experts_max_precopy:  max predicted misses pre-copied per layer (default 1: fits 1-layer compute window).
  //   paged_experts_precopy_margin: minimum score margin above top-(k+1) for pre-copy (default 0.05).
  //   expert_warm_atlas:          optional Paper 2 expert_cleave_atlas.json (or [24][128] scores) for warm slot seed.
  //   expert_warm_domain:         domain energy ranking key in warm atlas (cm|prose|all|orth_cm|orth_prose).
  bool enable_paged_experts = false;
  int paged_experts_slots = 0;
  bool paged_experts_precopy = true;
  int paged_experts_max_precopy = 1;
  float paged_experts_precopy_margin = 0.05f;
  std::filesystem::path expert_warm_atlas;
  std::string expert_warm_domain = "cm";
  // 3-tier paged Q4_0 full-attention KV cache (for 1M context on <= 12 GB and <= 6 GB GPUs):
  //   kv_paged / kv_vram_mb > 0: keeps hot 4096-token KV pages in VRAM, overflows warm pages to lazy
  //   pinned UVA HostRegion slabs (<= kv_ram_mb), and spills cold pages to a crash-safe NVMe SwapFile.
  bool kv_paged = false;
  int kv_vram_mb = 0;               // 0 = auto when kv_paged (256 MiB with offload, 1536 MiB otherwise)
  int kv_ram_mb = 12288;            // pinned UVA host RAM cap in MiB before spilling to NVMe SwapFile
  std::filesystem::path kv_swap_dir;  // optional directory for Tier-2 NVMe KV swap file
  // Atomic streaming disk checkpoint & resume for long-context (1M+) prefill runs:
  std::filesystem::path kv_ckpt_path;    // path for periodic & SIGTERM atomic KV checkpoints (auto-resumes if prefix matches)
  int kv_ckpt_every = 0;                 // save atomic checkpoint every N tokens during prefill (e.g. 131072; 0 = SIGTERM/manual only)
  std::filesystem::path kv_ckpt_resume;  // explicit checkpoint path to resume from (fails loudly if missing or mismatched)
  // Continuous batching: max concurrent sequences (1 = single-request EngineGenerator, zero B=1 regression).
  int max_batch = 1;
  // Shared paged full-attention KV pool capacity in tokens (0 = auto-size from free VRAM).
  int max_kv_tokens = 0;
  // Number of recurrent passes over layers 6..17 (default 3 = 48 visits; 1..8 supported for varloop models).
  int loop_passes = 3;
  // Loop-wise Contrastive Decoding (arXiv:2610.02185): opt-in off|logits-adaptive|hidden (requires loop_passes >= 2).
  LoopCdMode loopcd_mode = LoopCdMode::Off;
  // Contrastive strength omega_max (logits-adaptive) or omega (hidden); < 0 uses mode default (0.5 / 0.3), 0 = no-op control.
  float loopcd_omega = -1.0f;
  // Opt-in small-card knobs (#888, all default off / 0 so unmodified behavior is 0-ULP preserved):
  //   loop_bf16:     elide unused FP32 controller & router duplicates (-81.0 MiB persistent VRAM, 0-ULP parity).
  //   attn_requant:  opt-in GGML Q5_K (5.50 b/w) requantization of attention wproj + wo (-193.5 MiB vs FP8).
  //   expert_swaps:  bounded async GPU<->RAM HOT-promotion swap queue capacity (0 = disabled/default, >0 = opt-in;
  //                  strictly NO expert dropping / tail-skip).
  bool loop_bf16 = false;
  AttnRequantMode attn_requant = AttnRequantMode::Off;
  int expert_swaps = 0;
  // Optional VRAM lease cap in MiB for batched pool/drafter/prefix-cache auto-sizing (0 = unbounded).
  int vram_limit_mb = 0;
  // True when caller explicitly passed --loop-passes (non-looped backends reject explicit loop overrides fail-closed).
  bool loop_passes_explicit = false;
  // Mech-interp / persona hook options: pre-capture hooked CUDA graphs when enabled, and enforce refusal map.
  bool enable_persona_hooks = false;
  std::filesystem::path refusal_map;
  // Optional Plato's Key projection (.safetensors + optional sidecar JSON metadata) for /v1/embeddings.
  std::filesystem::path platos_key;
  std::filesystem::path platos_key_metadata;
  // Optional multi-GPU pipeline-parallel device ids and split layer (e.g. {0, 1} + split_layer=18 for qwen4exp PP=2).
  // Empty uses default single-GPU device 0; split_layer == 0 auto-balances across devices using live cudaMemGetInfo().
  std::vector<int> device_ids;
  int split_layer = 0;
  // Disable CUDA P2P across pipeline-parallel hops (also controllable via INGINE_PP_DISABLE_P2P=1).
  bool disable_p2p = false;
  // Optional per-stage VRAM caps in MiB for PP auto-balancing & expert cache sizing (e.g. {32000,32000,16000,16000}).
  std::vector<int> pp_vram_caps_mb;
  // Zero-flag Arm3 elastic KV (default ON for Inkling-2-Mini B=1 up to 2M tokens; Repulsor strictly OFF).
  // strict_dense=true (--strict-dense) opts out and enforces dense-only max_ctx.
  bool strict_dense = false;
  int elastic_max_ctx = kElasticKvDefaultMaxCtx;
  int elastic_host_ram_cap_gib = 0;  // 0 => auto-derived from live MemAvailable (<=80% admission gate)
  // Optional elastic tuning, off by default (ElasticKvTuning in elastic_kv_policy.h).
  // Active window: compact whenever active full-KV rows exceed elastic_vram_max_tokens, down to at most
  // elastic_vram_target_tokens (0 => derived from max_ctx). The State is still sized by max_ctx.
  int elastic_vram_max_tokens = 0;
  int elastic_vram_target_tokens = 0;
  // Tier-3 spill: parked Q4_0 payloads beyond elastic_ram_q4_cap_gib GiB of host RAM are written to this file
  // (CRC32C-checked on read). Empty => off. The file is scratch: recreated per request and removed afterwards.
  std::filesystem::path elastic_nvme_spill_file;
  int elastic_ram_q4_cap_gib = 0;
  // Arm3 trailing query-tail probe length in tokens (0 => default 24 or INGINE_ELASTIC_Q_TAIL; valid range 1..256).
  int elastic_q_tail_tokens = 0;
  // Arm3 v3 rare-IDF + two-hop + continuation-halo retrieval options (neutral flat defaults; opt-in via --elastic-v3-preset or --v3-*).
  ElasticRetrievalConfig elastic_retrieval;
  // Optional 3-tier placement caps & GGUF verification controls (DeepSeek-V4.1-Flash / GLM-5.3-Flash, #1030).
  std::uint64_t deep_host_ram_budget_bytes = 0;
  std::uint64_t deep_vram_budget_bytes = 0;
  std::uint64_t deep_kv_reserve_bytes = 0;
  std::uint64_t deep_lru_min_slots = 0;
  std::filesystem::path deep_pins_json;
  std::string deep_pin_key = "primary";
  bool deep_allow_unverified = false;
  // Optional model-agnostic QSA FP32 sidecar indexer (.safetensors) for fused sparse-page decode
  // and opt-in Verified-Ledger widen-on-fail escalation (empty => off, 0-ULP identical to dense).
  std::filesystem::path qsa_sidecar;
  int qsa_top_k = kQsaDefaultTopKTokens;
  bool qsa_top_k_explicit = false;
  int qsa_block_size = 0;  // 0 => use sidecar metadata / default 4
  int qsa_sink_tokens = kQsaDefaultSinkTokens;
  int qsa_local_tokens = kQsaDefaultLocalTokens;
  bool qsa_sink_explicit = false;
  bool qsa_local_explicit = false;
  std::string qsa_widen_schedule;
  // Phase 1 Alpha Stage a6/a7/a8 opt-in acceleration knobs (all default OFF -> 0-ULP Toggle-OFF):
  //   phase1_3bpw_mode: "off" (default), "8gon", or "weyl_a2" (PTQ-only WHT64 + 3.000 bpw LUT on Qwen3.5).
  //   phase1_3bpw_mlp_only: quantize MLP projections only (false = all eligible N>=64, K%64==0 projections).
  //   phase1_3bpw_wht64: apply orthonormal block-64 WHT PTQ rotation (default true when phase1_3bpw_mode != "off").
  //   phase1_telescoping_collar: opt-in W3.5-B {5,8,12} hybrid lossless speculative collar (0 MB draft VRAM).
  //   phase1_kvarn_kv: opt-in W3.5-A live GPU KVarN per-channel variance-norm 3-bit full-attention KV
  //                    (Attn-Sink(8)+Recent(64), fail-closed DuoAttention 3:1 hybrid ban; default false).
  std::string phase1_3bpw_mode = "off";
  bool phase1_3bpw_mlp_only = false;
  bool phase1_3bpw_wht64 = true;
  bool phase1_telescoping_collar = false;
  bool phase1_kvarn_kv = false;
  int phase1_kvarn_sink = 8;
  int phase1_kvarn_recent = 64;
  // Muse-Glimmer-1.5-30B full-suite options: 3:1 hybrid KV policy, mmproj ViT-G/14 path, reasoning budget guard.
  std::string kv_hybrid_policy;        // "", "dense_bf16", "global_q4_local_bf16", "local_q4_global_bf16", "global_q4_local_q4"
  std::filesystem::path mmproj_path;   // optional mmproj GGUF or HF directory
  int reasoning_budget_tokens = 2048;  // <= 0 disables reasoning burnout guard
};

inline int effective_draft_thermal_budget(const RuntimeOptions& opt) noexcept {
  if (opt.draft_thermal_budget == 0) return 0;
  if (opt.draft_thermal_budget > 0) return opt.draft_thermal_budget;
  if (const char* env = std::getenv("INGINE_DRAFT_THERMAL_BUDGET"); env && env[0] != '\0') {
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end != env) {
      while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') ++end;
      if (*end == '\0' && v > 0) {
        return v > 65536 ? 65536 : int(v);
      }
    }
  }
  return 0;
}

inline std::string effective_draft_thermal_rope(const RuntimeOptions& opt) {
  if (!opt.draft_thermal_rope.empty()) return opt.draft_thermal_rope;
  if (const char* env = std::getenv("INGINE_DF2_THERMAL_ROPE"); env && env[0] != '\0') {
    return std::string(env);
  }
  return "post";
}

// Pooling strategy for POST /v1/embeddings (zero-KV, no-lm_head prefill path).
enum class EmbeddingPooling : std::uint8_t {
  Mean = 0,
  LastToken = 1,
  Cls = 2,
};

inline const char* to_string(EmbeddingPooling p) noexcept {
  switch (p) {
    case EmbeddingPooling::LastToken: return "last_token";
    case EmbeddingPooling::Cls: return "cls";
    default: return "mean";
  }
}

inline EmbeddingPooling parse_embedding_pooling(std::string_view s) {
  if (s == "mean") return EmbeddingPooling::Mean;
  if (s == "last_token") return EmbeddingPooling::LastToken;
  if (s == "cls") return EmbeddingPooling::Cls;
  throw std::invalid_argument("invalid pooling '" + std::string(s) +
                              "' (expected 'mean', 'last_token', or 'cls')");
}

struct EmbeddingImage {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb;  // [height, width, 3] raw RGB bytes
  int max_soft_tokens = 280;      // {70, 140, 280, 560, 1120}; default 280 images, 140 video frames
  bool is_video_frame = false;    // true -> expands <|video|>, false -> <|image|>
};

struct EmbeddingAudio {
  int sample_rate = 16000;        // Hz (normalized to 16000 Hz mono by decoder)
  std::vector<float> samples;     // mono PCM normalized to [-1, 1]
};

struct EmbeddingRequest {
  std::vector<std::vector<std::int32_t>> inputs;  // non-empty batch of non-empty token-id sequences
  // Optional per-item multimodal images / video frames (empty for text-only requests; when non-empty,
  // images.size() == inputs.size() and total soft tokens per item equals <|image|>/<|video|> placeholders).
  std::vector<std::vector<EmbeddingImage>> images;
  // Optional per-item multimodal audio clips (empty for non-audio requests; when non-empty,
  // audios.size() == inputs.size() and total audio soft tokens per item equals <|audio|> placeholders).
  std::vector<std::vector<EmbeddingAudio>> audios;
  EmbeddingPooling pooling = EmbeddingPooling::Mean;
  bool normalize = true;
  // Optional early-exit layer/visit index (0-based). std::nullopt = full forward pass + final norm.
  std::optional<int> tap_layer;
  // Opt-in in-GPU Plato's Key projection (requires server started with --platos-key).
  bool use_platos_key = false;
  // Optional #964 cartridge identity pins verified fail-closed against the loaded Plato's Key.
  std::optional<std::string> cartridge_id;
  std::optional<std::string> cartridge_sha256;
  // Optional Matryoshka output dimension (OpenAI "dimensions"); truncation happens before L2 re-normalization.
  std::optional<int> dimensions;
  // Optional named task prefix applied before tokenization (e.g. "SearchQuery", "Document" on EmbeddingGemma 2).
  std::optional<std::string> prompt_name;
};

struct EmbeddingStats {
  int total_prompt_tokens = 0;
  double prefill_seconds = 0.0;
  double platos_key_seconds = 0.0;
  int effective_tap_layer = -1;  // -1 = full depth (final normed hidden), else 0-based early-exit layer/visit
  int output_dim = 0;
  int kv_slots_allocated = 0;
  bool lm_head_skipped = true;
};

struct EmbeddingResult {
  std::vector<std::vector<float>> embeddings;  // [inputs.size()][output_dim]
  EmbeddingStats stats;
};

// One active sequence entering a batched decode step (continuous batching).
struct BatchSlotStep {
  int slot = -1;
  int32_t token = 0;
  // Optional per-step emission cap (0 = unconstrained; >0 clamps this slot's verify width w_cap <= max_tokens).
  int max_tokens = 0;
};

// Thrown by step_slots() when core batched decode & token publication committed cleanly for every slot,
// but a post-commit per-slot external callback (masker advance or on_logprob) threw for one or more slots.
// Healthy sibling slots remain valid with their committed tokens already written to out_tokens.
struct BatchPostCommitError : std::runtime_error {
  std::vector<int> failed_slots;
  BatchPostCommitError(const std::string& msg, std::vector<int> slots)
      : std::runtime_error(msg), failed_slots(std::move(slots)) {}
};

// Runtime telemetry for the --mtp-max-concurrency automatic batched speculation cutoff.
struct MtpCutoffStats {
  bool active = false;                    // true when batched speculative/MTP decoding is enabled
  int max_concurrency = 0;                // configured cutoff (0 = always on / cutoff disabled)
  std::uint64_t spec_steps = 0;           // batched decode steps executed with draft+verify
  std::uint64_t cutoff_bypass_steps = 0;  // batched decode steps bypassed to plain 1-token decode (B > cutoff)
};

// Output of one batched speculative (or plain 1-token) decode step for one slot.
struct BatchSlotResult {
  static constexpr int kMaxTokens = 8;
  int32_t tokens[kMaxTokens] = {};
  int count = 0;          // number of emitted tokens in tokens[0..count-1] (1..kMaxTokens)
  int spec_rounds = 0;    // 1 if speculative verification ran on this slot, else 0
  int spec_accepted = 0;  // accepted draft count (0..count-1)
};

class Generator {
 public:
  virtual ~Generator() = default;
  virtual std::string model_id() const = 0;  // "inkling-2-mini-abliterated" with an ablation, else "inkling-2-mini"
  virtual int max_model_len() const = 0;     // = max_ctx (or elastic 2M ceiling when elastic_kv_enabled())
  // Zero-flag elastic KV (Arm3) capabilities and upfront host-RAM admission check.
  virtual bool elastic_kv_enabled() const { return false; }
  virtual int dense_max_model_len() const { return max_model_len(); }
  virtual ElasticKvAdmission check_kv_admission(int prompt_tokens, int /*max_new_tokens*/ = 1) const {
    return evaluate_elastic_kv_admission(prompt_tokens, dense_max_model_len(), max_model_len(),
                                         /*strict_dense=*/!elastic_kv_enabled(), elastic_kv_enabled(),
                                         /*available_host_ram_bytes=*/0, /*reserve_tokens=*/0);
  }
  // Thread-safe 3-tier KV telemetry snapshot for GET /health and startup diagnostics.
  virtual std::optional<ElasticKvTelemetry> elastic_kv_telemetry() const { return std::nullopt; }
  // One request at a time. Emits sampled tokens in order through on_tokens (a speculative round emits several);
  // stops after a token in stop_ids, after max_new_tokens, or when on_tokens returns false (cancel).
  // Throws std::invalid_argument when the prompt does not fit max_ctx (reserve as engine.py does).
  virtual GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens) = 0;
  // The same for a prompt with images. Generators without image input take prompts without images only.
  virtual GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens) {
    if (!prompt.images.empty()) throw std::invalid_argument("this generator does not take images");
    return generate(prompt.ids, max_new_tokens, sampling, stop_ids, on_tokens);
  }
  // Variant that delivers completed prefill stats through `on_prefill` strictly before the first token is
  // emitted via `on_tokens`, so request threads that stop early (e.g. stop strings) still observe exact
  // prefill/cache accounting. Subclasses that do not override this fall back to firing `on_prefill` on return.
  virtual GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                 const PrefillCallback& on_prefill) {
    GenerateStats stats = generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens);
    if (on_prefill) on_prefill(stats);
    return stats;
  }
  // Pre-prefills `prompt` into the backend prefix cache at startup without emitting output tokens (#887).
  // Defaults fail-closed to unsupported so generators without a verified prefix cache cannot advertise warm_start=true.
  virtual GenerateStats warm_start(const Prompt& /*prompt*/, const Sampling& /*sampling*/) {
    throw std::invalid_argument("warm_start is not supported by this generator backend (no prefix cache)");
  }
  virtual bool supports_images() const { return false; }
  virtual bool supports_audio() const { return false; }
  virtual bool is_encoder_only() const { return false; }
  virtual bool supports_logit_masker() const { return true; }
  virtual bool supports_kv_rollback() const { return false; }
  virtual bool supports_ngram_draft() const { return false; }
  virtual bool handles_loop_guard_internally() const { return false; }
  virtual std::string model_family() const { return "inkling2"; }
  virtual KvCacheMode kv_cache_mode() const { return KvCacheMode::PerPass; }
  // Modes supported by this worker's execution profile (e.g. {"per_pass", "last_full"} for B=1 non-spec TP=1 L=3,
  // or {"per_pass"} for speculative, continuous-batch B>1, TP>1, or --loop-passes != 3 workers). Active mode is fixed
  // at worker init.
  virtual std::vector<KvCacheMode> supported_kv_cache_modes() const { return {kv_cache_mode()}; }
  virtual int loop_passes() const { return 3; }
  virtual LoopCdMode loopcd_mode() const { return LoopCdMode::Off; }
  virtual NgramDraftPolicy ngram_draft_policy() const { return NgramDraftPolicy::ForceOff; }
  virtual AttnRequantMode attn_requant_mode() const { return AttnRequantMode::Off; }
  virtual std::string backend_name() const { return {}; }
  virtual std::string device_arch() const { return {}; }
  // Optional backend-specific structured telemetry JSON (e.g. atlas-muse-glimmer-telemetry/v1).
  virtual std::string telemetry_json() const { return {}; }
  virtual std::optional<std::string> content_sha256() const { return std::nullopt; }
  virtual std::string offload_summary() const { return {}; }
  virtual PrefixCacheStats cache_stats() const { return {}; }

  // ---- Optional QSA Widen-on-Fail interface (used by ChatServer when per-request qsa_widen is requested)
  virtual bool supports_qsa_widen() const { return false; }
  virtual QsaDecodeStats qsa_decode_stats() const { return {}; }
  virtual QsaWidenAuditTrace generate_with_qsa_widen(
      const Prompt& /*prompt*/, int /*max_new_tokens*/, const Sampling& /*sampling*/,
      std::span<const std::int32_t> /*stop_ids*/, bool /*is_verifiable*/,
      const std::function<std::string(std::span<const std::int32_t>)>& /*detokenize_fn*/,
      const std::function<QsaVerifyOutcome(const std::string&)>& /*verifier_fn*/,
      const QsaWidenSchedule* /*schedule_override*/,
      std::vector<std::int32_t>* /*out_generated_tokens*/,
      GenerateStats* /*out_stats*/) {
    throw std::invalid_argument("qsa_widen is not supported by this generator backend");
  }

  // ---- Optional live Room-B PLE / Engram n-gram overlay & N-Gram telemetry interface
  virtual bool supports_ple_overlay() const { return false; }
  virtual PleOverlayStatus ple_overlay_status() const { return {}; }
  virtual ngram::NGramCapabilities ngram_capabilities() const { return {}; }
  virtual ngram::NGramTelemetry ngram_telemetry() const { return {}; }
  virtual PleOverlayStatus install_ple_overlay_json(std::string_view /*json_body*/) {
    throw std::invalid_argument("ple_overlay is not supported by this generator backend");
  }
  virtual PleOverlayStatus install_ple_overlay_binary(std::span<const std::uint8_t> /*bytes*/) {
    throw std::invalid_argument("ple_overlay is not supported by this generator backend");
  }
  virtual std::optional<std::vector<std::uint8_t>> export_ple_overlay_binary() const {
    throw std::invalid_argument("ple_overlay is not supported by this generator backend");
  }
  virtual PleOverlayStatus clear_ple_overlay() {
    throw std::invalid_argument("ple_overlay is not supported by this generator backend");
  }

  // ---- Optional L1 Open N-Gram token corpus ring attachment (tokenizer-pinned, fail-closed on mismatch)
  virtual void set_ngram_corpus_ring(std::shared_ptr<const NgramCorpusRing> ring,
                                     std::string tokenizer_sha256) {
    std::lock_guard<std::mutex> lk(base_ngram_corpus_mu_);
    base_ngram_corpus_ring_ = std::move(ring);
    base_ngram_corpus_tokenizer_sha256_ = std::move(tokenizer_sha256);
  }
  virtual void clear_ngram_corpus_ring() {
    std::lock_guard<std::mutex> lk(base_ngram_corpus_mu_);
    base_ngram_corpus_ring_.reset();
    base_ngram_corpus_tokenizer_sha256_.clear();
  }
  virtual std::shared_ptr<const NgramCorpusRing> ngram_corpus_ring() const {
    std::lock_guard<std::mutex> lk(base_ngram_corpus_mu_);
    return base_ngram_corpus_ring_;
  }
  virtual std::string ngram_corpus_tokenizer_sha256() const {
    std::lock_guard<std::mutex> lk(base_ngram_corpus_mu_);
    return base_ngram_corpus_tokenizer_sha256_;
  }

 private:
  mutable std::mutex base_ngram_corpus_mu_;
  std::shared_ptr<const NgramCorpusRing> base_ngram_corpus_ring_;
  std::string base_ngram_corpus_tokenizer_sha256_;

 public:

  // Runtime capability snapshot consumed by runtime_policy.h (fail-loud ForceOn & Auto gating).
  PolicyCapabilities policy_capabilities(bool verifiable_request = false) const {
    PolicyCapabilities caps;
    caps.supports_ngram_draft = supports_ngram_draft();
    caps.supports_verified_ledger = supports_qsa_widen();
    caps.supports_ple_overlay = supports_ple_overlay();
    caps.ple_overlay_loaded = caps.supports_ple_overlay && ple_overlay_status().active;
    caps.supports_loop_guard = !is_encoder_only();
    caps.supports_kv_fork = supports_kv_rollback();
    caps.verifiable_request = verifiable_request;
    caps.model_family = model_family();
    if (caps.supports_kv_fork) caps.kv_fork_metrics.tier1_zero_copy = true;
    if (caps.supports_ngram_draft) {
      caps.ngram_metrics.tier1_zero_copy = true;
      caps.ngram_metrics.throwaway_cost_ms = 0.0;
    }
    if (verifiable_request && caps.supports_verified_ledger) {
      caps.ledger_metrics.tier1_zero_copy = true;
      caps.ledger_metrics.throwaway_cost_ms = 0.0;
    }
    return caps;
  }

  // ---- Zero-KV, no-lm_head batched embedding interface (POST /v1/embeddings)
  virtual bool supports_embeddings() const { return false; }
  virtual int embedding_dim() const { return 0; }
  // Hidden width at intermediate early-exit tap layers (equals embedding_dim() on models without post-pool projection;
  // differs on EmbeddingGemma 2 where hidden_size=512 at tap layers and embedding_dim=768 after embedding_projection).
  virtual int tap_embedding_dim() const { return embedding_dim(); }
  virtual int num_tap_layers() const { return 0; }
  virtual std::vector<int> matryoshka_dims() const { return {}; }
  virtual std::map<std::string, std::string> embedding_prompt_prefixes() const { return {}; }
  virtual bool has_platos_key() const { return false; }
  virtual int platos_key_out_dim() const { return 0; }
  virtual std::string platos_key_tap_spec() const { return {}; }
  virtual std::shared_ptr<const PlatosKey> platos_key() const { return nullptr; }
  virtual EmbeddingResult embed(const EmbeddingRequest& /*req*/) {
    throw std::runtime_error("embeddings are not supported by this generator backend");
  }

  // ---- Optional continuous-batching interface (used by Scheduler and ingine-bench when max_batch_size() > 1)
  virtual int max_batch_size() const { return 1; }
  virtual bool can_admit_slot(int /*prompt_tokens*/, int /*max_new_tokens*/) const { return false; }
  // Prompt-aware admission check accounting for reusable shared committed KV pages (defaults to cold estimate).
  virtual bool can_admit_slot(const Prompt& prompt, int max_new_tokens, const Sampling& /*sampling*/) const {
    return can_admit_slot(int(prompt.ids.size()), max_new_tokens);
  }
  // Allocates a free slot, prefills `prompt`, samples `first_token` and fills `stats`. Returns slot id >= 0,
  // or -1 if no slot / KV pages are currently available. Throws std::invalid_argument on invalid prompt.
  virtual int start_slot(const Prompt& /*prompt*/, int /*max_new_tokens*/, const Sampling& /*sampling*/,
                         int32_t& /*first_token*/, GenerateStats& /*stats*/) {
    throw std::logic_error("this generator does not support batched decoding");
  }
  // Runs one batched decode step across `inputs` (1..max_batch_size() active slots), sampling each slot's
  // next token into `out_tokens[i]` and advancing each slot's position.
  virtual void step_slots(std::span<const BatchSlotStep> /*inputs*/, std::span<int32_t> /*out_tokens*/) {
    throw std::logic_error("this generator does not support batched decoding");
  }
  // True when batched multi-token speculative decoding (step_slots_multi) is active.
  virtual bool supports_batched_spec() const { return false; }
  // Current --mtp-max-concurrency cutoff configuration and step counters (active=false when batched spec is off).
  virtual MtpCutoffStats mtp_cutoff_stats() const { return {}; }
  // Runs one batched speculative (or plain 1-token) step across `inputs`, emitting 1..8 tokens per slot.
  // Default wraps step_slots() so non-spec generators and CPU fakes require zero changes.
  virtual void step_slots_multi(std::span<const BatchSlotStep> inputs, std::span<BatchSlotResult> out) {
    if (out.size() < inputs.size()) throw std::invalid_argument("step_slots_multi: out too small");
    std::vector<int32_t> toks(inputs.size(), 0);
    try {
      step_slots(inputs, toks);
    } catch (const BatchPostCommitError& e) {
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        const int sid = inputs[i].slot;
        if (std::find(e.failed_slots.begin(), e.failed_slots.end(), sid) != e.failed_slots.end()) continue;
        out[i] = BatchSlotResult{};
        out[i].tokens[0] = toks[i];
        out[i].count = 1;
      }
      throw;
    }
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      out[i] = BatchSlotResult{};
      out[i].tokens[0] = toks[i];
      out[i].count = 1;
    }
  }
  // ---- Optional chunked-prefill interleaving interface (used by Scheduler::loop_batched when true)
  // Allows admitting multiple prompts concurrently and interleaving single prefill chunks (selected by
  // shortest remaining prefill tokens) with batched decode steps on already-live slots.
  virtual bool supports_chunked_prefill() const { return false; }
  // Non-blocking slot admission & prefix-cache lookup without executing forward passes yet.
  // Returns slot id >= 0, or -1 if no slot/KV budget is currently available.
  virtual int begin_slot_prefill(const Prompt& /*prompt*/, int /*max_new_tokens*/, const Sampling& /*sampling*/) {
    throw std::logic_error("this generator does not support chunked prefill");
  }
  // Remaining prompt tokens to prefill on `slot` (used by Scheduler SRPT selection).
  virtual int slot_prefill_remaining_tokens(int /*slot*/) const { return 0; }
  // Effective decode token cap admitted for an active slot (backends whose physical KV window is
  // smaller than logical max_model_len may clamp below requested_max_new).
  virtual int slot_max_new_tokens(int /*slot*/, int requested_max_new) const { return requested_max_new; }
  // Advances `slot` by at most one prefill chunk. Returns true when prefill is complete and
  // `first_token` and `stats` are populated; returns false when more chunks remain.
  virtual bool step_slot_prefill(int /*slot*/, int32_t& /*first_token*/, GenerateStats& /*stats*/) {
    throw std::logic_error("this generator does not support chunked prefill");
  }
  // Optional budgeted chunked-prefill hook: max_chunk_tokens > 0 caps this prefill step
  // (e.g. smaller chunks while decode slots are live); <= 0 uses full prefill_chunk.
  virtual bool step_slot_prefill_budget(int slot, int /*max_chunk_tokens*/, int32_t& first_token,
                                        GenerateStats& stats) {
    return step_slot_prefill(slot, first_token, stats);
  }

  // Releases `slot` and returns its KV pages immediately. Safe to call on any active slot.
  virtual void release_slot(int /*slot*/) {}

  // ---- Optional Copy-on-Write (CoW) KV fork & loop-witness snap-back hooks (generalized MonkeySNARK)
  virtual bool supports_cow_fork() const { return false; }
  virtual CowForkSlotResult cow_fork_slot(int /*parent_slot*/, int /*fork_at_tokens*/ = -1) {
    throw std::logic_error("cow_fork_slot is not supported by this generator backend");
  }
  virtual CowSnapBackSlotResult cow_snap_back_slot(int /*slot*/, int /*t_entry*/,
                                                   std::int32_t /*banned_reentry_token*/ = -1) {
    throw std::logic_error("cow_snap_back_slot is not supported by this generator backend");
  }
  virtual CowForkGeneratorStats cow_fork_stats() const { return {}; }

  // Shared single-request lifecycle over the continuous-batching slot API (used by BatchGenerator::generate()
  // and unit tests so slot/KV-page exception cleanup is tested directly through the production path).
  GenerateStats generate_from_slots(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                                    std::span<const int32_t> stop_ids,
                                    const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                    const PrefillCallback& on_prefill) {
    GenerateStats stats;
    std::int32_t token = 0;
    const int n = int(full_prompt.ids.size());
    if (!sampling.forced.empty()) max_new_tokens = std::min(max_new_tokens, int(sampling.forced.size()));
    const int max_len = max_model_len();
    if (n + max_new_tokens > max_len) {
      max_new_tokens = max_len - n;
      if (max_new_tokens <= 0)
        throw std::invalid_argument("prompt of " + std::to_string(n) + " tokens does not fit max_ctx " +
                                    std::to_string(max_len));
    }
    const int s = start_slot(full_prompt, max_new_tokens, sampling, token, stats);
    if (s < 0) throw std::runtime_error("BatchGenerator::generate: no free batch slot");
    StopChannelTracker stop_tracker(sampling.stop_channel);
    stop_tracker.prime(full_prompt.ids);
    LoopDetectorConfig loop_cfg = sampling.loop_guard;
    loop_cfg.backend_supports_ban = false;
    loop_cfg.backend_supports_rollback = false;
    ExactTokenLoopDetector loop_det(loop_cfg);
    auto record_loop = [&](std::int32_t tok) -> bool {
      if (!loop_cfg.enabled()) return false;
      const LoopStepDecision dec = loop_det.push(tok, LoopTokenContext{stop_tracker.in_thinking(), false, false});
      if (dec.triggered) {
        ++stats.loop_events;
        stats.loop_witness = dec.witness;
        stats.loop_bans_applied = loop_det.bans_applied();
        stats.loop_rollbacks_applied = loop_det.rollbacks_applied();
        if (dec.should_stop) {
          stats.stopped_by_loop = true;
          return true;
        }
      }
      return false;
    };
    const auto t0 = std::chrono::steady_clock::now();
    try {
      if (on_prefill) on_prefill(stats);
      int emitted = 1;
      stats.generated_tokens = 1;
      const std::int32_t first_out[1] = {token};
      bool go_on = on_tokens(first_out);
      bool stopped = stop_tracker.should_stop(token, stop_ids) || record_loop(token);
      const bool use_multi = supports_batched_spec() && !sampling.disable_ngram_draft;
      while (go_on && emitted < max_new_tokens && !stopped) {
        const BatchSlotStep step[1] = {{s, token}};
        if (use_multi) {
          BatchSlotResult res[1] = {};
          step_slots_multi(step, res);
          stats.spec_rounds += res[0].spec_rounds;
          stats.spec_accepted += res[0].spec_accepted;
          int take = 0;
          for (int k = 0; k < res[0].count && emitted < max_new_tokens; ++k) {
            ++emitted;
            ++take;
            if (stop_tracker.should_stop(res[0].tokens[k], stop_ids) || record_loop(res[0].tokens[k])) {
              stopped = true;
              break;
            }
          }
          stats.generated_tokens = emitted;
          if (take > 0) {
            go_on = on_tokens(std::span<const std::int32_t>(res[0].tokens, std::size_t(take)));
            token = res[0].tokens[take - 1];
          }
          if (stopped || take == 0) break;
        } else {
          std::int32_t next[1] = {0};
          step_slots(step, next);
          token = next[0];
          ++emitted;
          stats.generated_tokens = emitted;
          const std::int32_t out[1] = {token};
          go_on = on_tokens(out);
          stopped = stop_tracker.should_stop(token, stop_ids) || record_loop(token);
        }
      }
    } catch (...) {
      release_slot(s);
      throw;
    }
    stats.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    release_slot(s);
    return stats;
  }
};

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options);  // the model (ingine_model)

}  // namespace ingine::model
