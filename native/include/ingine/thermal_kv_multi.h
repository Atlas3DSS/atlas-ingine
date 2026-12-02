// Multi-model Thermal KV / DeepMetal v3 core (CUDA-free, pure C++20 stdlib).
// Generalizes Series-C v3 (#1021) to arbitrary hybrid/MoE/MLA attention geometries:
//   - Qwen3.8-27B (qwen38: 48 GDN + 16 full attn, 4 kv_h x 256 hd, 64 rotary / 192 NoPE, 262K native)
//   - Qwen3.8-Flash-Next (qwen4exp: 36 GDN + 12 full attn, 2 kv_h x 256 hd, 64 rotary / 192 NoPE + 128 QSA idx_k)
//   - DeepSeek-V4.1-Flash (#833: 40 MLA layers, 1 kv_h x 512 latent + 64 qk_rope, 1M YaRN native)
//   - GLM-5.3-Flash (#834) & Inkling-2-Mini (0-regression compatibility)
//
// Invariants:
//   - #880 compliance: parked keys & K-centroids MUST be pre-RoPE (post-k_norm, before rotary transform).
//   - FP64 mod-2*pi phase reduction for all RoPE rotate/unrotate/rerotate operations (exact past 2^24).
//   - CRC32C verified fail-closed Q4_0 Host-RAM parking & rehydration.
//   - Strictly causal generic retrieval (centered KV sub-block MaxSim + scale-invariant rare-IDF +
//     2-hop rare-IDF bridge + O(1) chronological P->P+1 continuation halo; zero keywords/regex/future leakage).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ingine::thermal_multi {

inline constexpr int kDefaultMicroPageTokens = 256;
inline constexpr int kDefaultSubBlockTokens = 64;
inline constexpr int kCoarseBins = 512;
inline constexpr std::uint64_t kDefaultHostRamCapBytes = 128ULL << 30;  // 128 GiB

enum class SparseRopeMode : std::uint8_t {
  RawLogicalPos = 0,   // Apply FP64 RoPE at true logical token position (extrapolation baseline past native_max_ctx)
  CompactSlotPos = 1,  // Re-index active VRAM slots to contiguous [0, active_len) (always strictly <= 65536 << 262K)
};

const char* to_string(SparseRopeMode mode) noexcept;
SparseRopeMode parse_sparse_rope_mode(const std::string& s);

struct ThermalKvGeometry {
  std::string model_family;
  int num_full_layers = 0;        // layers with global KV cache (16 qwen38, 12 qwen4exp, 8 inkling, 40 dsv41)
  int num_q_heads = 0;            // Q heads per full layer
  int num_kv_heads = 0;           // KV heads per full layer
  int head_dim = 0;               // per-head dimension
  int rotary_dim = 0;             // NeoX partial RoPE dim (0 = NoPE/rel-bias; 64 for qwen38/qwen4exp)
  double rope_theta = 10000000.0; // RoPE base frequency
  int native_max_ctx = 262144;    // native trained context length
  int aux_idx_dim = 0;            // optional auxiliary per-layer pre-RoPE key dim (128 for qwen4exp QSA idx_k; 64 for MLA k_pe)
  bool mla_shared_kv = false;     // true when compressed KV latent is stored once per layer instead of separate K & V
  bool hadamard_h256_kv = false;  // apply self-inverse normalized H256 FWHT per 256-dim block on Q4_0 K/V park & thaw (0 extra bytes; requires head_dim % 256 == 0)
  int micro_page_tokens = kDefaultMicroPageTokens;
  int sub_block_tokens = kDefaultSubBlockTokens;
  std::uint64_t o1_recurrent_state_bytes = 0;  // fixed O(1) GDN/SWA/conv VRAM bytes

  [[nodiscard]] int kv_dim() const noexcept { return num_kv_heads * head_dim; }
  [[nodiscard]] int gqa_group() const noexcept { return num_kv_heads > 0 ? (num_q_heads / num_kv_heads) : 0; }
  [[nodiscard]] std::size_t sub_stride() const noexcept {
    return static_cast<std::size_t>(num_full_layers) * static_cast<std::size_t>(kv_dim());
  }
  [[nodiscard]] std::size_t q4_row_bytes() const noexcept {
    return static_cast<std::size_t>(kv_dim() / 32) * 18u;
  }
  [[nodiscard]] std::size_t aux_q4_row_bytes() const noexcept {
    return static_cast<std::size_t>(aux_idx_dim / 32) * 18u;
  }
  [[nodiscard]] std::size_t parked_q4_bytes_per_token() const noexcept {
    const std::size_t kv_sides = mla_shared_kv ? 1u : 2u;
    return static_cast<std::size_t>(num_full_layers) * (kv_sides * q4_row_bytes() + aux_q4_row_bytes());
  }
  [[nodiscard]] std::size_t active_bf16_bytes_per_token() const noexcept {
    const std::size_t kv_sides = mla_shared_kv ? 1u : 2u;
    return static_cast<std::size_t>(num_full_layers) *
           (kv_sides * static_cast<std::size_t>(kv_dim()) + static_cast<std::size_t>(aux_idx_dim)) * 2u;
  }
  [[nodiscard]] std::size_t active_fp8_bytes_per_token() const noexcept {
    const std::size_t kv_sides = mla_shared_kv ? 1u : 2u;
    return static_cast<std::size_t>(num_full_layers) *
           (kv_sides * static_cast<std::size_t>(kv_dim()) + static_cast<std::size_t>(aux_idx_dim));
  }

  void validate() const;

  // Canonical verified presets matching atlas-ingine backend configs.
  static ThermalKvGeometry inkling2_mini();
  static ThermalKvGeometry qwen38_27b();
  static ThermalKvGeometry qwen4exp_flash_next();
  static ThermalKvGeometry deepseek_v41_flash();
  static ThermalKvGeometry glm53_flash();
  static ThermalKvGeometry from_glm5_params(int n_dsa_layers, int n_kda_layers, int n_head, int kv_lora_rank,
                                            int idx_key_dim, int kda_num_heads, int kda_head_dim, int ssm_d_conv,
                                            int native_max_ctx = 1048576);
};

// ---- Pure-Stdlib IEEE FP16, CRC32C, and Arbitrary-Dim Q4_0 Quantization ----
std::uint32_t crc32c(const void* data, std::size_t len) noexcept;
std::uint16_t f32_to_fp16_bits(float x) noexcept;
float fp16_bits_to_f32(std::uint16_t h) noexcept;

// Q4_0 SoA row pack/unpack for any dim % 32 == 0: [dim/2 packed nibbles | (dim/32) FP16 scales] = (dim/32)*18 bytes.
void pack_q4_0_vec(const float* src_f32, int dim, std::uint8_t* dst_bytes);
void unpack_q4_0_vec(const std::uint8_t* src_bytes, int dim, float* dst_f32);

// Self-inverse normalized Sylvester Fast Walsh-Hadamard Transform of size 256 (1/16 * H_256 * x).
void fwht_256_inplace(float* x) noexcept;
void fwht_256_blocks_inplace(float* x, int dim);

// ---- FP64 Mod-2*Pi Partial NeoX RoPE Helpers (Pre-RoPE Un-Rotate / Re-Rotate / Compaction) ----
void rope_neox_cos_sin_fp64(std::int64_t pos, int pair_idx, int rotary_dim, double rope_theta,
                            double& out_cos, double& out_sin) noexcept;

// Applies forward (inverse=false) or exact inverse (inverse=true) partial NeoX RoPE to dims [0, rotary_dim)
// of each head in `vec` ([num_heads, head_dim]), leaving NoPE dims [rotary_dim, head_dim) untouched.
void apply_partial_rope_neox_f32(float* vec, int num_heads, int head_dim, int rotary_dim,
                                 std::int64_t pos, double rope_theta, bool inverse = false) noexcept;

// Single-step exact rotation from `old_pos` to `new_pos` using fused delta = new_pos - old_pos in FP64.
void rerotate_partial_rope_neox_f32(float* vec, int num_heads, int head_dim, int rotary_dim,
                                    std::int64_t old_pos, std::int64_t new_pos, double rope_theta) noexcept;

// Maps active VRAM logical token positions -> effective RoPE positions under `mode`.
// Throws std::invalid_argument if `logical_positions` is not strictly increasing.
std::vector<std::int64_t> compute_active_rope_positions(const std::vector<std::int64_t>& logical_positions,
                                                        SparseRopeMode mode);

// ---- Memory Footprint Accounting ----
struct MultiMemoryFootprint {
  std::string model_family;
  std::int64_t logical_tokens = 0;
  std::int64_t active_vram_tokens = 0;
  std::int64_t parked_ram_tokens = 0;
  std::uint64_t o1_recurrent_vram_bytes = 0;
  std::uint64_t active_kv_vram_bytes = 0;
  std::uint64_t total_vram_state_bytes = 0;
  std::uint64_t parked_q4_ram_bytes = 0;
  std::uint64_t centroid_index_ram_bytes = 0;
  std::uint64_t total_host_ram_bytes = 0;
  std::uint64_t uncompacted_kv_vram_bytes = 0;
  double kv_compression_ratio = 1.0;
};

MultiMemoryFootprint compute_multi_footprint(const ThermalKvGeometry& geom, std::int64_t logical_tokens,
                                             std::int64_t active_vram_tokens, std::int64_t parked_ram_tokens,
                                             bool active_vram_fp8 = false);

// ---- Multi-Geometry DeepMetal v3 Parked KV Page Store (Series C Build 3 synced: ab6a10c0) ----
struct MultiRetrievalOptions {
  double idf_weight = 0.6;
  bool inverse_sqrt_df_selectivity = true;   // fallback p=0.5 when idf_df_power <= 0
  double idf_df_power = 1.0;                 // Series-C Build 3 default: w = idf / df^p (1.0 => IDF/df)
  double min_idf_ratio = 0.45;               // 0 => off; >0 => prune primary/bridge hits below min_idf_ratio * peak_idf
  bool two_hop_bridge = true;                // Series-C v3 general Pass-2 rare-IDF bridge from surviving Pass-1 pages
  int two_hop_pass1_k = 0;                   // 0 => auto max(2, top_k / 2)
  int continuation_halo_pages = 1;           // 0 => off; 1 => append contiguous P+1 continuation page
  int max_rehydrate_pages = 8;               // Series-C Build 3 default: hard <=8 page budget (0 => top_k*(1+halo))
  int coarse_scan_threshold = 24000;         // >24K pages: inverted rare-IDF + coarse shortlist -> exact fine
  int coarse_shortlist_k = 512;
  int max_posting_df = 512;
  bool nope_only_scoring = false;            // optional ablation: restrict KV cosine to pure NoPE dims [rotary_dim, head_dim)
};

struct MultiRetrievalHit {
  int page_id = -1;
  std::int64_t logical_start = 0;
  std::int64_t logical_end = 0;
  double kv_score = 0.0;
  double idf_score = 0.0;
  double final_score = 0.0;
  int hop_pass = 1;  // 1 = direct, 2 = rare-IDF 2-hop bridge, 3 = chronological P+1 continuation halo
};

struct MultiRetrievalStats {
  bool used_coarse_shortlist = false;
  std::size_t pages_total = 0;
  std::size_t candidates_scored = 0;
  int primary_hits = 0;
  int continuation_hits = 0;
};

// Optional external backing tier (e.g. GPU Tier-0 VRAM) for immutable Q4_0 cold page payloads,
// plus optional deduplicated host-bytes accounting hooks invoked once per unique MultiParkedPage lifetime.
struct ColdPayloadTier {
  // Allocate `bytes` in external tier; return nullptr to fall back transparently to Host RAM.
  std::function<void*(std::size_t bytes)> alloc_payload;
  // Release a previously allocated external payload buffer.
  std::function<void(void* ptr, std::size_t bytes)> free_payload;
  // Copy `bytes` from host `src` into external `dst`. Returns false on transfer failure.
  std::function<bool(void* dst_ext, const void* src_host, std::size_t bytes)> upload_payload;
  // Copy `bytes` from external `src` into host `dst`. Returns false on transfer failure.
  std::function<bool(void* dst_host, const void* src_ext, std::size_t bytes)> download_payload;
  // Deduplicated Host-RAM residency hooks (called once per unique MultiParkedPage creation / final destruction).
  std::function<void(std::uint64_t host_bytes)> on_page_host_alloc;
  std::function<void(std::uint64_t host_bytes)> on_page_host_free;
};

struct MultiParkedPage {
  int page_id = -1;
  std::int64_t logical_start = 0;
  std::int64_t logical_end = 0;
  int n_tokens = 0;
  double thermal_score = 0.0;
  std::uint32_t payload_crc32c = 0;
  int n_sub_blocks = 0;
  std::vector<std::uint16_t> k_centroid_fp16;       // [n_sub_blocks * num_full_layers * kv_dim]
  std::array<std::uint16_t, kCoarseBins> coarse_k_fp16{};
  std::vector<std::int32_t> unique_token_ids;
  // Packed Q4_0 payload: [K: L * n_tok * q4_row] + [V: L * n_tok * q4_row (if !mla_shared_kv)] +
  //                      [aux_idx: L * n_tok * aux_q4_row (if aux_idx_dim > 0)].
  // Empty when `external_payload` holds the Q4_0 bytes in Tier-0 VRAM.
  std::vector<std::uint8_t> q4_payload;
  std::shared_ptr<void> external_payload;
  std::size_t external_payload_bytes = 0;
  std::uint64_t host_ram_bytes = 0;

  [[nodiscard]] bool is_externally_backed() const noexcept {
    return external_payload != nullptr && external_payload_bytes > 0;
  }
  [[nodiscard]] std::size_t payload_bytes() const noexcept {
    return is_externally_backed() ? external_payload_bytes : q4_payload.size();
  }
};

class DeepMetalMultiStore {
 public:
  explicit DeepMetalMultiStore(ThermalKvGeometry geom, std::uint64_t max_ram_bytes = kDefaultHostRamCapBytes);

  // Park one micro-page of strictly PRE-ROPE FP32 K, V (optional if mla_shared_kv), and optional aux_idx_k.
  // `k_pre_rope[l]` has [n_tokens * kv_dim] FP32; `v_f32[l]` has [n_tokens * kv_dim] FP32 (when !mla_shared_kv);
  // `aux_idx_pre_rope` (if non-null and geom.aux_idx_dim > 0) has [num_full_layers] pointers to [n_tokens * aux_idx_dim].
  // Returns page_id >= 0, or -1 fail-closed on invalid sizes / RAM cap exceeded.
  int park_page_pre_rope_f32(std::int64_t logical_start, int n_tokens,
                             const std::vector<const float*>& k_pre_rope,
                             const std::vector<const float*>& v_f32,
                             const std::vector<const float*>* aux_idx_pre_rope,
                             double thermal_score,
                             const std::vector<std::int32_t>* page_token_ids = nullptr);

  // Parks a micro-page whose Q4_0 payload was quantized directly into an externally-backed buffer
  // (e.g. GPU Tier-0 VRAM) with precomputed pre-RoPE FP16 centroids and Castagnoli CRC32C.
  // Returns page_id >= 0, or -1 fail-closed on size/cap mismatch.
  int park_page_prepacked_external(std::int64_t logical_start, int n_tokens,
                                   std::shared_ptr<void> external_payload, std::size_t external_payload_bytes,
                                   std::uint32_t payload_crc32c,
                                   std::vector<std::uint16_t> k_centroid_fp16,
                                   double thermal_score,
                                   const std::vector<std::int32_t>* page_token_ids = nullptr);

  // CRC32C-verified fail-closed rehydration back to pre-RoPE FP32 arrays.
  bool rehydrate_page_f32(int page_id,
                          std::vector<std::vector<float>>& out_k_pre_rope,
                          std::vector<std::vector<float>>& out_v,
                          std::vector<std::vector<float>>* out_aux_idx_pre_rope = nullptr) const;

  // Strictly causal Series-C v3 (Build 3 ab6a10c0) Top-K retrieval using live PRE-ROPE query vectors
  // `q_pre_rope[l]` ([n_q_tokens * num_q_heads * head_dim] FP32), optional query token IDs, and optional
  // IDF-gated active-VRAM gap continuation starts (`active_gap_next_starts`).
  std::vector<MultiRetrievalHit> retrieve_top_k_v3(
      const std::vector<std::vector<float>>& q_pre_rope, int n_q_tokens, int top_k,
      const MultiRetrievalOptions& opts,
      const std::vector<std::int32_t>* query_token_ids = nullptr,
      MultiRetrievalStats* out_stats = nullptr,
      const std::vector<std::int64_t>* active_gap_next_starts = nullptr) const;

  // Build 3 (ab6a10c0) IDF-gated active-VRAM gap continuation collector: finds kept-hot active-VRAM segments
  // immediately preceding a parked P+1 page whose rare-token IDF overlap passes max(0.35, opts.min_idf_ratio)
  // (up to 2 highest-IDF gap starts). Strictly causal, zero domain/pack rules.
  std::vector<std::int64_t> collect_active_gap_next_starts(
      const std::vector<std::int64_t>& active_logical_pos,
      const std::vector<std::int32_t>& active_token_ids,
      const std::vector<std::int32_t>& query_token_ids,
      int n_sinks, int micro_page_tokens,
      const MultiRetrievalOptions& opts) const;

  int find_page_by_logical_start(std::int64_t logical_start) const noexcept;
  std::uint32_t token_doc_freq(std::int32_t tid) const noexcept;
  bool corrupt_byte_for_test(int page_id, std::size_t byte_offset);

  void set_cold_payload_tier(std::shared_ptr<ColdPayloadTier> tier) noexcept { cold_tier_ = std::move(tier); }
  [[nodiscard]] std::shared_ptr<ColdPayloadTier> cold_payload_tier() const noexcept { return cold_tier_; }

  // Creates a shallow clone sharing immutable MultiParkedPage handles (zero copy of Q4_0 payloads,
  // Tier-0 VRAM buffers, centroids, or unique token vectors) while isolating future page appends.
  [[nodiscard]] std::shared_ptr<DeepMetalMultiStore> clone_shared() const {
    return std::make_shared<DeepMetalMultiStore>(*this);
  }

  const ThermalKvGeometry& geometry() const noexcept { return geom_; }
  std::size_t page_count() const noexcept { return pages_.size(); }
  std::int64_t total_parked_tokens() const noexcept { return total_tokens_; }
  std::uint64_t used_ram_bytes() const noexcept { return used_bytes_; }
  std::uint64_t used_external_bytes() const noexcept { return used_external_bytes_; }
  std::uint64_t total_payload_bytes() const noexcept { return used_bytes_ + used_external_bytes_; }
  std::uint64_t max_ram_bytes() const noexcept { return max_ram_bytes_; }
  const MultiParkedPage& page(int page_id) const { return *pages_.at(static_cast<std::size_t>(page_id)); }
  void clear();

 private:
  ThermalKvGeometry geom_;
  std::uint64_t max_ram_bytes_ = kDefaultHostRamCapBytes;
  std::uint64_t used_bytes_ = 0;
  std::uint64_t used_external_bytes_ = 0;
  std::int64_t total_tokens_ = 0;
  std::uint64_t total_sub_blocks_ = 0;
  struct LexicalIndex {
    std::unordered_map<std::int32_t, std::uint32_t> token_df;
    std::unordered_map<std::int32_t, std::vector<std::int32_t>> posting_list;
    std::unordered_map<std::int64_t, int> logical_start_to_page_id;
  };
  void detach_lex_index();

  std::vector<double> bg_k_sum_;     // [num_full_layers * kv_dim]
  std::vector<double> bg_k_sq_sum_;  // [num_full_layers * kv_dim]
  std::shared_ptr<LexicalIndex> lex_index_;
  std::shared_ptr<ColdPayloadTier> cold_tier_;
  std::vector<std::shared_ptr<MultiParkedPage>> pages_;
};

}  // namespace ingine::thermal_multi
