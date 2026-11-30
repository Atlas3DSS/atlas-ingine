// #1021 Thermal KV Compaction (256K -> 1M -> 2M -> 5M) for Inkling-2-Mini.
//
// Exploits Inkling-2-Mini's native attention geometry:
//   - 40 / 48 unrolled visits are fixed WINDOW=1024 sliding-window attention (O(1) 160 MiB forever).
//   - Only 8 / 48 unrolled visits (physical layers 5, 11x3, 17x3, 23) are global full attention
//     (16 KiB/tok FP8, 9 KiB/tok Q4_0, 32 KiB/tok BF16).
//   - Global visits carry NO RoPE on keys: relative position bias `rel_proj` applies strictly to
//     distances 0 <= d < 1024, and query-side log-scaling `tau(p) = 1 + 0.1 * log(max((p+1)/8192, 1))`
//     depends only on query position. Keeping the recent 1024-token tail exact preserves all d < 1024
//     relative biases identically, while older frozen keys at d >= 1024 have zero relative-position term.
//
// Strictly honors:
//   - #880 negative result: ZERO post-RoPE or loop-pass raw-key topological homology ranking.
//   - #983 / #1009 thermal_route_983.v1 byte-compatible receipt contract (storage_action outside findings;
//     unresolved/conflicting => routing_tag=null, destination=verified_ledger, retained/parked, never dropped;
//     commit + verified roundtrip required before FLAT_LEDGER_EVICT).
//   - #965 anti_cart contract: d=2304 MlpWrite residual space enforces U_bad[2027,:] = 0; separate KV-space
//     repulsor (d=1024 per visit) fitted independently; disabled (beta=0) is bit-exact no-op; rank/site/beta-
//     matched random orthonormal basis control is first-class.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ingine::model::thermal1021 {

// ---- Exact Inkling-2-Mini Geometry Constants ----
inline constexpr int kNumVisits = 48;
inline constexpr int kNumSlidingVisits = 40;
inline constexpr int kNumFullVisits = 8;
inline constexpr int kSlidingWindow = 1024;
inline constexpr int kRelExtent = 1024;
inline constexpr int kQHeads = 24;
inline constexpr int kKvHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kKvDim = kKvHeads * kHeadDim;  // 1024
inline constexpr int kHidden = 2304;
inline constexpr int kForbiddenCoord = 2027;
inline constexpr int kQ4RowBytes = 576;             // 512B nibbles + 64B FP16 scales
inline constexpr int kDefaultSinks = 64;            // pins Inkling system+user chat header across 0..5M
inline constexpr int kDefaultRecentTail = 1024;     // exact Inkling REL_EXTENT
inline constexpr int kDefaultMicroPageTokens = 256;
inline constexpr int kSubBlockTokens = 64;          // 4x64-tok sub-blocks per 256-tok page (scale-matched to spans)
inline constexpr std::uint64_t kDefaultHostRamCapBytes = 128ULL << 30;  // 128 GiB

struct FullVisitDesc {
  int full_idx;        // 0..7
  int physical_layer;  // 5, 11, 17, 23
  int unrolled_visit;  // 5, 11, 17, 23, 29, 35, 41, 47
  int loop_pass;       // 0, 1, 2
};

inline constexpr std::array<FullVisitDesc, kNumFullVisits> kFullVisits = {{
    {0, 5, 5, 0},
    {1, 11, 11, 0},
    {2, 17, 17, 0},
    {3, 11, 23, 1},
    {4, 17, 29, 1},
    {5, 11, 35, 2},
    {6, 17, 41, 2},
    {7, 23, 47, 0},
}};

enum class ActiveKvFormat : std::uint8_t {
  BF16 = 0,  // 32 KiB/tok across 8 global visits
  FP8 = 1,   // 16 KiB/tok across 8 global visits
  Q4_0 = 2,  //  9 KiB/tok across 8 global visits
};

enum class CompactionArm : std::uint8_t {
  DenseReference = 0,            // uncompacted reference (262K on <=96G GPUs; up to 5M on B300 HBM3e)
  Fifo = 1,                      // Arm 1: sliding FIFO eviction of oldest aging pages (0 GiB Host RAM)
  H2oSnapKv = 2,                 // Arm 2: causal heavy-hitter observation-window eviction (0 GiB Host RAM)
  ThermalLedgerDeepMetal = 3,    // Arm 3: pre-position thermal + Verified Ledger + Host-RAM Q4_0 parking
  FullThermalRepulsor = 4,       // Arm 4: Arm 3 + #965 basin repulsors (fitted) + rotational baton handoff
  FullRandomControl = 5,         // Arm 4-Ctrl: Arm 4 with rank/site/beta-matched random orthonormal repulsor
  HostOffloadFifoCentroid = 6,   // B1: matched-RAM FIFO offload to DeepMetal Q4_0 + centroid retrieval (no thermal, no ledger)
  ThermalDeepMetalNoLedger = 7,  // B1b: matched-RAM thermal + DeepMetal Q4_0 + hybrid retrieval (no Verified Ledger)
  TextChunkBm25Rag = 8,          // B2: matched-stream standard Okapi BM25 RAG over 256-tok text chunks (no KV park/ledger)
};

const char* arm_name(CompactionArm arm) noexcept;
const char* kv_format_name(ActiveKvFormat fmt) noexcept;

enum class StorageAction : std::uint8_t {
  HotVram = 0,              // stays resident in active VRAM
  WarmHostRamPark = 1,      // Q4_0 + CRC32C parked in Host-RAM Deep-Metal tier
  FlatLedgerEvict = 2,      // verified Ledger commit + roundtrip OK -> safe to evict KV
  RepulsorSuppressPark = 3, // BASIN_REPULSION tagged -> suppressed from rehydration & parked/evicted
  UnresolvedRetainOrPark = 4,  // null routing_tag / unverified Ledger -> never dropped blindly
  EvictDiscard = 5,         // FIFO / H2O destructive discard
};

const char* storage_action_name(StorageAction a) noexcept;

// ---- Exact Memory Footprint Accounting (Projected Active KV vs Allocated Device Storage) ----
struct MemoryFootprint {
  std::int64_t logical_tokens = 0;
  std::int64_t active_vram_tokens = 0;
  std::int64_t allocated_state_cap_tokens = 0;  // physical State capacity (includes chunk + rehydrate + headroom rows)
  std::int64_t parked_ram_tokens = 0;
  std::int64_t ledger_evicted_tokens = 0;
  ActiveKvFormat vram_fmt = ActiveKvFormat::FP8;
  std::uint64_t swa_vram_bytes = 0;                     // fixed O(1) 40 sliding rings + ring_pos (168,099,840 B)
  std::uint64_t conv_state_vram_bytes = 0;              // fixed O(1) 48 conv_k/v/attn/mlp states (3,833,856 B)
  std::uint64_t global_vram_bytes = 0;                  // projected active global KV rows in VRAM
  std::uint64_t total_kv_vram_bytes = 0;                // projected active KV: swa + active global
  std::uint64_t allocated_global_vram_bytes = 0;        // allocated device global KV: state_cap * bpt
  std::uint64_t allocated_state_total_vram_bytes = 0;   // allocated device State: swa + conv + allocated global
  std::uint64_t parked_q4_ram_bytes = 0;                // Q4_0 payload in Host-RAM Deep-Metal
  std::uint64_t centroid_index_ram_bytes = 0;           // FP16 K-centroid index in Host RAM
  std::uint64_t total_host_ram_bytes = 0;               // parked_q4 + centroid_index
  std::uint64_t uncompacted_global_vram_bytes = 0;      // logical_tokens * bpt
  std::uint64_t uncompacted_total_kv_vram_bytes = 0;    // swa + uncompacted global
  double global_only_compression_ratio = 1.0;           // uncompacted_global / active_global (e.g. 76.29x at 5M/65536)
  double inclusive_total_kv_compression_ratio = 1.0;    // uncompacted_total_kv / total_kv (e.g. 66.10x at 5M/65536)
  double allocated_state_compression_ratio = 1.0;       // (uncompacted_total_kv + conv) / allocated_state_total
  double vram_compression_ratio = 1.0;                  // alias of inclusive_total_kv_compression_ratio
};

std::uint64_t global_kv_bytes_per_token(ActiveKvFormat fmt) noexcept;
MemoryFootprint compute_memory_footprint(std::int64_t logical_tokens, std::int64_t active_vram_tokens,
                                         std::int64_t parked_ram_tokens, std::int64_t ledger_evicted_tokens,
                                         ActiveKvFormat vram_fmt, int micro_page_tokens = kDefaultMicroPageTokens,
                                         std::int64_t allocated_state_cap_tokens = -1);

// ---- Hashing & Integrity Primitives (Pure Stdlib, Zero External Deps) ----
std::uint32_t crc32c(const void* data, std::size_t len) noexcept;
std::string sha256_hex(const void* data, std::size_t len);
std::string sha256_hex(const std::string& s);

// Streaming FIPS 180-4 SHA-256 hasher (for 100%-byte full-state digests with zero sampling).
class Sha256Hasher {
 public:
  Sha256Hasher() noexcept = default;
  void update(const void* data, std::size_t len) noexcept;
  std::string final_hex();
  std::uint64_t bytes_hashed() const noexcept { return bytes_; }

 private:
  void transform(const std::uint8_t block[64]) noexcept;
  std::uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::uint64_t bitlen_ = 0;
  std::uint64_t bytes_ = 0;
  std::uint8_t buf_[64]{};
  std::size_t buflen_ = 0;
};

// Fail-closed pre-outcome fit-tap alignment check: verifies `span_start <= tap_tok_pos < pre_outcome_end <= span_end`
// and, if `tap_tok_pos` falls in `[chunk_pos0, chunk_pos0 + chunk_len)`, returns its exact local row `tap_tok_pos - chunk_pos0`.
// Throws `std::invalid_argument` if `tap_tok_pos` violates span or pre-outcome bounds.
std::optional<int> resolve_fit_tap_in_chunk(int chunk_pos0, int chunk_len, int span_start, int pre_outcome_end,
                                            int span_end, int tap_tok_pos);

// ---- IEEE FP16 / FP8 / Q4_0 Exact Quantizers (matching atlas-ingine rows.cu) ----
std::uint16_t f32_to_fp16_bits(float x) noexcept;
float fp16_bits_to_f32(std::uint16_t h) noexcept;
void pack_q4_0_row(const float* src_f32, std::uint8_t* dst_576);
void unpack_q4_0_row(const std::uint8_t* src_576, float* dst_f32);

// ---- Pure-FP32 Reference Inkling Global Attention (for d>=1024 Invariance Tests) ----
// Computes exact single-visit Inkling global attention for one query token `q_logical_pos`:
//   - Applies tau(q_logical_pos) = 1 + 0.1 * log(max((p+1)/8192, 1)) to Q and rel_logits.
//   - Adds rel_logits[h, d] ONLY when 0 <= d < 1024 where d = q_logical_pos - k_logical_pos[j].
//   - Folds per-head sink_logit into softmax denominator identically to flex.attend / attention.cu.
// Inputs:
//   q_pre_tau: [24 * 128] FP32 post-clip Q before tau scaling
//   k_rows:    [L * 8 * 128] FP32 keys
//   v_rows:    [L * 8 * 128] FP32 values
//   k_pos:     [L] logical token positions
//   rel_pre_tau: [24 * 1024] FP32 relative bias logits before tau scaling
//   sink_logit:  [24] FP32 sink logits
// Output:
//   out:       [24 * 128] FP32 attention output
double inkling_log_scale_tau(std::int64_t logical_pos) noexcept;
std::vector<float> reference_full_attention_step(const std::vector<float>& q_pre_tau, const std::vector<float>& k_rows,
                                                 const std::vector<float>& v_rows,
                                                 const std::vector<std::int64_t>& k_pos, std::int64_t q_logical_pos,
                                                 const std::vector<float>& rel_pre_tau,
                                                 const std::vector<float>& sink_logit);

// ---- #983 / #1009 thermal_route_983.v1 Byte-Compatible Evidence & Receipt ----
struct RegionIdentity {
  std::string case_id;
  std::string region_id;
  std::vector<int> physical_layers;   // e.g. {5, 11, 17, 23}
  std::vector<int> unrolled_visits;   // e.g. {5, 11, 17, 23, 29, 35, 41, 47}
  std::int64_t tok_start = 0;         // inclusive logical token start
  std::int64_t tok_end = 0;           // exclusive logical token end
  std::int64_t byte_start = -1;       // optional UTF-8 source byte offset (-1 if N/A)
  std::int64_t byte_end = -1;
  std::int64_t query_pos = 0;
  std::string model_sha256;
  std::string tokenizer_sha256;
  std::string cache_format;           // e.g. "fp8_e4m3_vram_q4_0_ram"
  std::string tensor_tap;             // e.g. "full_kv_post_conv_pre_pos"
};

struct ThermalFindings {
  bool measurement_complete = false;  // MUST be true; never encode missing measurement as all-false!
  bool ridge_steerable = false;
  bool basin_repulsion = false;
  bool flat_irreducible = false;
};

struct ThermalRouteReceipt {
  std::string schema = "thermal_route_983.v1";
  std::string case_id;
  std::string region_id;
  std::string request_sha256;
  std::string policy_sha256;
  std::string evidence_sha256;        // SHA-256 over exact canonical evidence_json bytes
  std::optional<std::string> routing_tag;  // "RIDGE_STEERABLE", "BASIN_REPULSION", "FLAT_IRREDUCIBLE", or nullopt
  std::string destination;            // "ridge_cartridge", "anti_cart", "verified_ledger"
  std::string reason;                 // "classified", "no_positive_finding", "conflicting_findings"
  // Separate #1021 fields (strictly outside thermal_route_983.v1 findings):
  StorageAction storage_action = StorageAction::UnresolvedRetainOrPark;
  std::string evidence_json;          // exact JSON bytes fed to thermal_route_983.py
};

// Returns deterministic policy hash for #1021 page-local pre-position thermal proxy (distinct from 3-fwd #983).
std::string thermal_kv_1021_policy_sha256();

// Emits exact thermal_route_983.v1 evidence JSON and derives matching receipt.
// Fails closed (returns std::nullopt) on missing measurement or invalid metadata/hex hashes.
std::optional<ThermalRouteReceipt> build_thermal_route_receipt(const RegionIdentity& region,
                                                               const std::string& request_sha256,
                                                               const std::string& policy_sha256,
                                                               const ThermalFindings& findings,
                                                               StorageAction storage_action,
                                                               double attn_heat, double kv_salience,
                                                               double basin_score, bool ledger_verified,
                                                               int forward_passes_used = 1,
                                                               double scoring_ms = 0.0);

// ---- Deterministic Host Verified Ledger (Commit + Roundtrip Verification Gate) ----
struct LedgerRecord {
  std::string record_id;
  std::string entity_key;
  std::string attribute;
  std::string value;
  int version = 1;
  std::int64_t logical_pos = 0;
  std::string status = "COMMITTED";  // COMMITTED | SUPERSEDED | REFUTED
  std::string span_sha256;
};

class VerifiedLedger1021 {
 public:
  // Commit a record and immediately verify exact roundtrip retrieval.
  // Returns true ONLY if committed AND roundtrip lookup returns byte-identical value & version.
  bool commit_and_verify(const LedgerRecord& rec);

  // Deterministically extract structured [VERIFIED_LEDGER] / BIND / OVERRIDE lines from span text.
  // Only records that pass commit_and_verify() count as verified. Returns {extracted, all_verified}.
  std::pair<int, bool> ingest_text_span(const std::string& span_text, std::int64_t logical_start_pos);

  std::optional<LedgerRecord> lookup_latest(const std::string& entity_key, const std::string& attribute) const;
  std::optional<LedgerRecord> lookup_version(const std::string& entity_key, const std::string& attribute,
                                             int version) const;
  std::optional<LedgerRecord> lookup_by_id(const std::string& record_id) const;

  // Resolve a chain of BIND records (e.g., NODE_E -> NODE_D -> ... -> value) with cycle protection.
  std::optional<std::string> resolve_bind_chain(const std::string& start_symbol, int max_hops = 32) const;

  // Deterministic query-time recall helper: scans `question_text` for committed entity/symbol keys
  // and returns verified ledger recall lines (empty if no committed keys match).
  std::vector<std::string> recall_for_question(const std::string& question_text) const;

  std::size_t record_count() const noexcept { return by_id_.size(); }
  std::string state_digest_sha256() const;
  void clear();

 private:
  // (entity_key, attribute) -> ordered version -> LedgerRecord
  std::map<std::pair<std::string, std::string>, std::map<int, LedgerRecord>> entries_;
  std::map<std::string, LedgerRecord> by_id_;
};

// ---- #965 Anti-Ridge / Basin Repulsor (Residual d=2304 & Separate KV d=1024 + Matched Random Control) ----
enum class RepulsorControlKind : std::uint8_t {
  Disabled = 0,       // beta == 0.0 -> exact 0.0 bit-identical no-op
  Fitted = 1,         // FP64 fit-only contrastive nullspace / bad-basin SVD
  MatchedRandom = 2,  // rank/site/beta-matched seeded random orthonormal basis
};

const char* repulsor_control_name(RepulsorControlKind kind) noexcept;

struct RepulsorBasis {
  int dim = 0;                   // 2304 (MlpWrite residual) or 1024 (separate KV-centroid space)
  int rank = 0;                  // 0..64
  int forbidden_coord = -1;      // 2027 for Inkling residual d=2304; -1 for KV space
  int hook_visit = -1;           // unrolled visit (or full_idx for KV space)
  std::string space_tag;         // "inkling_mlp_write_2304" or "inkling_kv_centroid_1024_fi<n>"
  RepulsorControlKind control_kind = RepulsorControlKind::Disabled;
  std::vector<double> mu_good;   // [dim] FP64 fit-benign mean
  std::vector<double> u_bad;     // [rank * dim] row-major orthonormal rows (each row is a unit column of U_bad)
  std::string basis_sha256;      // SHA-256 over (dim, rank, forbidden_coord, mu_good, u_bad)

  bool verify_invariants(double ortho_tol = 1e-10) const;
};

struct RepulsorApplyTelemetry {
  std::string space_tag;
  std::string basis_sha256;
  int hook_visit = -1;
  int rank = 0;
  double beta = 0.0;
  RepulsorControlKind control_kind = RepulsorControlKind::Disabled;
  double unit_beta_score = 0.0;        // ||(h - mu) U_bad||^2 / max(||h - mu||^2, 1e-30)
  double removed_norm_sq = 0.0;        // beta^2 * ||(h - mu) U_bad||^2
  double centered_norm_sq = 0.0;       // ||h - mu||^2
  double removed_energy_ratio = 0.0;   // removed_norm_sq / max(centered_norm_sq, 1e-30)
};

// Fit orthonormal U_bad [rank, dim] strictly on fit-only benign vs dead-end vectors in FP64.
// Projects bad_vecs orthogonal to the fit-benign top variance subspace (when available) or computes
// top singular vectors of (bad - mu_good), strictly zeroing `forbidden_coord` before orthogonalization.
RepulsorBasis fit_repulsor_basis_fp64(const std::vector<std::vector<double>>& good_vecs,
                                      const std::vector<std::vector<double>>& bad_vecs, int dim, int rank,
                                      int forbidden_coord, int hook_visit, const std::string& space_tag);

// Construct a deterministic rank/site/forbidden-coord-matched random orthonormal basis control.
RepulsorBasis make_matched_random_basis_fp64(const RepulsorBasis& fitted_ref, std::uint64_t seed);

// Compute unit-beta basin score ||(h - mu_good) U_bad||^2 / max(||h - mu_good||^2, 1e-30) in FP64.
double repulsor_unit_beta_score(const float* h, const RepulsorBasis& basis);

// Apply h_clean = h - beta * ((h - mu_good) @ U_bad) @ U_bad^T (matching cartridge_schema.py::apply_anti_cart_numpy).
// When control_kind == Disabled or beta == 0.0 or rank == 0: writes ZERO modifications (bitwise identical!).
RepulsorApplyTelemetry apply_repulsor_f32(float* h_inout, const RepulsorBasis& basis, double beta);

// ---- 128 GiB Host-RAM Deep-Metal Parked KV Page Store (Q4_0 + CRC32C + Fast Query Rehydration) ----
inline constexpr int kCoarsePageDims = 512;  // 8 visits x 64 pooled dims (1 KiB/page coarse stage-1 summary for 100K+ pages)

// Coordinate-wise OasisKV Eq.3 (arXiv:2608.08097v2) quantized sub-block midpoint c_b=(k_max+k_min)/2
// and non-negative half-radius r_b=(k_max-k_min)/2: ~64.5 KiB per 256-tok page (int8/uint8 + per-head FP16 scale).
struct OasisSubblockQuant {
  std::vector<std::int8_t> c_i8;              // [n_sub * 8 * 1024] symmetric int8 midpoint
  std::vector<std::uint16_t> c_scale_fp16;    // [n_sub * 8 * 8] per-head FP16 scale (dequant = c_i8 * scale / 127)
  std::vector<std::uint8_t> r_u8;             // [n_sub * 8 * 1024] unsigned uint8 half-radius (>= 0)
  std::vector<std::uint16_t> r_scale_fp16;    // [n_sub * 8 * 8] per-head FP16 scale (dequant = r_u8 * scale / 255)
};

// Pack coordinate-wise OasisKV Eq.3 (c_b, r_b) for a page from FP32 keys [8][n_tokens * 1024].
OasisSubblockQuant pack_oasis_subblock_quant_f32(const std::array<const float*, kNumFullVisits>& k_f32, int n_tokens);

struct ParkedPageRecord {
  int page_id = -1;
  std::int64_t logical_start = 0;
  std::int64_t logical_end = 0;
  int n_tokens = 0;
  double thermal_score = 0.0;
  double basin_score = 0.0;
  StorageAction storage_action = StorageAction::WarmHostRamPark;
  std::optional<std::string> routing_tag;
  bool taboo_suppressed = false;
  std::uint32_t payload_crc32c = 0;
  // Compact FP16 sub-block K-centroids: [n_sub_blocks * 8 * 1024] (64 KiB/256-tok page) for
  // centered L2-normalized content-query MaxSim retrieval and scale-matched #965 basin scoring.
  int n_sub_blocks = 1;
  std::vector<std::uint16_t> k_centroid_fp16;
  // Coordinate-wise OasisKV Eq.3 quantized midpoint c_b and non-negative half-radius r_b.
  OasisSubblockQuant k_oasis;
  // Coarse 1-vector/page FP16 summaries [512] for stage-1 candidate shortlist (mean, Oasis c_b, Oasis r_b).
  std::array<std::uint16_t, kCoarsePageDims> coarse_k_fp16{};
  std::array<std::uint16_t, kCoarsePageDims> coarse_c_fp16{};
  std::array<std::uint16_t, kCoarsePageDims> coarse_r_fp16{};
  bool has_coarse_oasis = false;
  // Sorted unique token IDs belonging to this parked page (~600 B/page -> ~11 MiB at 5M) for strictly
  // causal generic token-IDF hybrid retrieval alongside KV sub-block cosine (zero keywords/regex!).
  std::vector<std::int32_t> unique_token_ids;
  // Optional (token_id, term_freq) sorted pairs populated only for BM25 text-chunk RAG arm (B2).
  std::vector<std::pair<std::int32_t, std::uint16_t>> token_tf;
  // Exact Q4_0 K/V bytes across all 8 visits: [8 * n_tokens * 576] for K followed by [8 * n_tokens * 576] for V.
  // Empty when spilled to Tier-3 NVMe backing file (spill_offset >= 0).
  std::vector<std::uint8_t> q4_kv_payload;
  std::int64_t spill_offset = -1;
  std::uint32_t spill_size = 0;
};

struct PageRetrievalHit {
  int page_id = -1;
  std::int64_t logical_start = 0;
  std::int64_t logical_end = 0;
  double raw_query_score = 0.0;
  double repulsor_penalty = 0.0;
  double final_score = 0.0;
  bool suppressed = false;
  int hop_pass = 1;  // 1 = direct retrieval, 2 = v3 general rare-IDF bridge expansion, 3 = P+1 continuation halo
};

// Strictly causal, domain-agnostic v3 retrieval options (defaults reproduce exact v2/Series-A behavior).
struct RetrievalOptions {
  double idf_weight = 0.6;
  bool inverse_sqrt_df_selectivity = false;  // scale-invariant IDF selectivity (p=0.5 when idf_df_power==0)
  double idf_df_power = 0.0;                 // general rare-term selectivity exponent p: w = idf / df^p (0 => off, 1.0 => idf/df)
  double min_idf_ratio = 0.0;                // 0 => off; >0 => prune primary/bridge hits below min_idf_ratio * top1_idf
  bool two_hop_bridge = false;       // general Pass-2 rare-IDF bridge expansion from surviving Pass-1 pages
  int two_hop_pass1_k = 0;           // 0 => auto max(2, top_k / 2)
  int continuation_halo_pages = 0;   // 0 => off; 1 => append contiguous P+1 continuation page per surviving/active-gap hit
  int max_rehydrate_pages = 0;       // 0 => top_k (or top_k*(1+halo)); >0 => hard rehydration page budget cap
  int coarse_scan_threshold = 24000; // >24K pages (~6.1M+ tok): inverted rare-IDF + coarse stage-1 shortlist -> exact fine
  int coarse_shortlist_k = 512;      // stage-1 shortlist size when coarse_scan_threshold exceeded
  int max_posting_df = 512;          // inverted posting list df cap (prevents stopword bloat at 100K+ pages)
  bool use_head_weights = false;     // CompilerKV-inspired (arXiv:2602.08686) O(1) [8][8] retrieval-head table
  std::array<float, kNumFullVisits * kKvHeads> head_weights{};  // normalized to sum 1.0 when enabled
  // v4/v5 retrieval improvements (#1447 coordinate-wise OasisKV Eq.3 + #1337 online txt_pool + Pass-2 relative knee; 0/false => exact ab6a10c0):
  double oasis_radius_weight = 0.0;     // coordinate-wise Eq.3 alpha (q_su_ph.c + alpha * q_au_ph.r in Stage-1 & Stage-2)
  double soft_query_pool_weight = 0.0;  // #1337 B_plus_0.5Ctxt_fix beta using causal prefill txt_pool (0.50 confirmed)
  bool bridge_relative_idf_knee = false;  // scale-invariant Pass-2 bridge knee (min_idf_ratio * peak_b_idf) + fine KV score
};

struct RetrievalStats {
  bool used_coarse_shortlist = false;
  std::size_t pages_total = 0;
  std::size_t candidates_scored = 0;
  int primary_hits = 0;
  int continuation_hits = 0;
};

class DeepMetalRamStore {
 public:
  explicit DeepMetalRamStore(std::uint64_t max_ram_bytes = kDefaultHostRamCapBytes);
  ~DeepMetalRamStore();
  DeepMetalRamStore(const DeepMetalRamStore&) = delete;
  DeepMetalRamStore& operator=(const DeepMetalRamStore&) = delete;

  // Enable Tier-3 NVMe/disk cold spill for Q4_0 payloads once RAM Q4 exceeds `ram_q4_cap_bytes`.
  // Keeps all centroids, OasisKV radii, coarse summaries, and IDF postings hot in RAM; CRC32C-verified on pread.
  bool configure_nvme_spill(const std::string& spill_path, std::uint64_t ram_q4_cap_bytes,
                            bool unlink_on_close = true);

  // Park one micro-page (n_tokens <= kDefaultMicroPageTokens) of all 8 global visits from FP32 K/V [8][n_tokens*1024].
  // Computes Q4_0 payload, CRC32C checksum, FP16 K-centroid, and OasisKV sub-block radii. Fails closed if RAM cap exceeded.
  int park_page_f32(std::int64_t logical_start, int n_tokens,
                    const std::array<const float*, kNumFullVisits>& k_f32,
                    const std::array<const float*, kNumFullVisits>& v_f32,
                    double thermal_score, double basin_score, StorageAction action,
                    std::optional<std::string> routing_tag, bool taboo_suppressed,
                    const std::vector<std::int32_t>* page_token_ids = nullptr);

  // Park pre-packed Q4_0 K/V directly (zero requantization drift when active VRAM is already Q4_0).
  int park_page_q4(std::int64_t logical_start, int n_tokens,
                   const std::vector<std::uint8_t>& packed_q4_kv,
                   const std::vector<std::uint16_t>& k_centroid_fp16,
                   double thermal_score, double basin_score, StorageAction action,
                   std::optional<std::string> routing_tag, bool taboo_suppressed,
                   const std::vector<std::int32_t>* page_token_ids = nullptr,
                   const OasisSubblockQuant* oasis_quant = nullptr);

  // Causally observe prefill context queries (zero cross-question leak) for #1337 B_plus_0.5Ctxt_fix txt_pool.
  void observe_prefill_queries(const std::array<std::vector<float>, kNumFullVisits>& q_visits, int n_tokens);
  std::uint64_t observed_prefill_query_count() const noexcept { return bg_q_count_; }

  // Park a text-only chunk for standard Okapi BM25 RAG baseline (B2, zero KV payload bytes).
  int park_text_chunk_bm25(std::int64_t logical_start, int n_tokens,
                           const std::vector<std::int32_t>& page_token_ids);

  // Verify CRC32C and re-hydrate exact packed Q4_0 bytes (0-bit-diff guarantee; fails closed on bit-flip!).
  bool rehydrate_page_q4(int page_id, std::vector<std::uint8_t>& out_q4_kv) const;

  // Verify CRC32C and unpack directly into FP32 [8][n_tokens * 1024] for K and V.
  bool rehydrate_page_f32(int page_id, std::array<std::vector<float>, kNumFullVisits>& out_k,
                          std::array<std::vector<float>, kNumFullVisits>& out_v) const;

  // Fast live-query Top-K retrieval over ALL parked pages using FP16 K-centroids across all 8 global visits
  // plus optional strictly causal generic token-IDF hybrid scoring (zero keywords/regex/future leakage).
  // `q_visits[fi]` has shape [n_q_tokens * 24 * 128] FP32 (post-prep live question queries).
  // Optional `kv_repulsors` + `repulsor_beta` applies #965-style repulsion in KV-centroid space (Arm 4 vs Ctrl).
  std::vector<PageRetrievalHit> retrieve_top_k(
      const std::array<std::vector<float>, kNumFullVisits>& q_visits, int n_q_tokens, int top_k,
      bool skip_taboo_suppressed,
      const std::array<RepulsorBasis, kNumFullVisits>* kv_repulsors = nullptr,
      double repulsor_beta = 0.0, double basin_penalty_weight = 0.0,
      const std::vector<std::int32_t>* query_token_ids = nullptr, double idf_weight = 0.6) const;

  // Extended v3 retrieval entry point (supports 100K+ coarse stage-1 shortlist, 2-hop rare-IDF bridge,
  // scale-invariant inverse-sqrt-df selectivity, contiguous P+1 continuation halo, and CompilerKV O(1)
  // per-head weight table while defaulting identically to Series A / v2).
  std::vector<PageRetrievalHit> retrieve_top_k_v3(
      const std::array<std::vector<float>, kNumFullVisits>& q_visits, int n_q_tokens, int top_k,
      bool skip_taboo_suppressed, const RetrievalOptions& opts,
      const std::array<RepulsorBasis, kNumFullVisits>* kv_repulsors = nullptr,
      double repulsor_beta = 0.0, double basin_penalty_weight = 0.0,
      const std::vector<std::int32_t>* query_token_ids = nullptr,
      RetrievalStats* out_stats = nullptr,
      const std::vector<std::int64_t>* active_gap_next_starts = nullptr) const;
  std::uint32_t token_doc_freq(std::int32_t tid) const noexcept;

  // Standard Okapi BM25 (k1=1.2, b=0.75) retrieval over parked text chunks (B2 matched-stream RAG baseline).
  std::vector<PageRetrievalHit> retrieve_bm25_top_k(const std::vector<std::int32_t>& query_token_ids, int top_k,
                                                    double k1 = 1.2, double b = 0.75) const;

  // Trace helpers for active-window / suppressed-page audit & 2x2 fixed-evidence causal replay.
  std::vector<std::int64_t> suppressed_logical_starts() const;
  std::vector<int> find_pages_overlapping(std::int64_t tok_start, std::int64_t tok_end) const;
  int find_page_by_logical_start(std::int64_t logical_start) const noexcept;

  // Test hook for negative integrity testing: corrupt one byte of stored payload.
  bool corrupt_byte_for_test(int page_id, std::size_t byte_offset);

  std::size_t page_count() const noexcept { return pages_.size(); }
  std::size_t spilled_page_count() const noexcept { return spilled_pages_; }
  std::uint64_t spilled_disk_bytes() const noexcept { return spilled_disk_bytes_; }
  std::uint64_t ram_q4_bytes() const noexcept { return ram_q4_used_bytes_; }
  std::int64_t total_parked_tokens() const noexcept { return total_tokens_; }
  std::uint64_t used_ram_bytes() const noexcept { return used_bytes_; }
  std::uint64_t max_ram_bytes() const noexcept { return max_ram_bytes_; }
  const ParkedPageRecord& page(int page_id) const { return pages_.at(std::size_t(page_id)); }
  std::string index_digest_sha256() const;
  void clear();

 private:
  static constexpr std::uint32_t kDefaultMaxPostingDf = 512u;
  std::uint64_t max_ram_bytes_ = kDefaultHostRamCapBytes;
  std::uint64_t used_bytes_ = 0;
  std::uint64_t ram_q4_cap_bytes_ = ~std::uint64_t(0);
  std::uint64_t ram_q4_used_bytes_ = 0;
  std::uint64_t spilled_disk_bytes_ = 0;
  std::size_t spilled_pages_ = 0;
  int spill_fd_ = -1;
  std::string spill_path_;
  bool spill_unlink_on_close_ = true;
  std::int64_t total_tokens_ = 0;
  std::uint64_t total_sub_blocks_ = 0;
  std::vector<double> bg_k_sum_;     // [kNumFullVisits * kKvDim] streaming causal background K sum
  std::vector<double> bg_k_sq_sum_;  // [kNumFullVisits * kKvDim] streaming causal background K^2 sum
  std::vector<double> bg_q_sum_;     // [kNumFullVisits * kKvDim] streaming causal prefill query mean (#1337 txt_pool)
  std::uint64_t bg_q_count_ = 0;
  std::unordered_map<std::int32_t, std::uint32_t> token_df_;  // strictly causal document frequency across parked pages
  std::unordered_map<std::int32_t, std::vector<std::int32_t>> posting_list_;  // rare-token inverted index (df <= cap)
  std::unordered_map<std::int64_t, int> logical_start_to_page_id_;  // O(1) chronological continuation lookup
  std::vector<ParkedPageRecord> pages_;
};

// ---- Pre-Position Thermal Page Scorer & 4-Arm Compaction Planner (Fit-Calibrated, Zero #880 Homology) ----
struct CompactionPolicyConfig {
  CompactionArm arm = CompactionArm::ThermalLedgerDeepMetal;
  int n_sinks = kDefaultSinks;
  int recent_tail = kDefaultRecentTail;
  int micro_page_tokens = kDefaultMicroPageTokens;
  int vram_max_tokens = 65536;     // compact whenever active_len > vram_max_tokens
  int vram_target_tokens = 32768;  // compact down to <= vram_target_tokens
  int rehydrate_top_k_pages = 8;   // 8 * 256 = 2,048 high-precision tokens rehydrated chronologically at query time
  // Fit-calibrated thresholds (strictly fitted on fit split, never tuned on holdout):
  double hot_thermal_cutoff = 0.65;      // normalized thermal score cutoff for RIDGE_STEERABLE
  double basin_repulsion_cutoff = 0.35;  // unit-beta KV basin score cutoff for BASIN_REPULSION
  double kv_repulsor_beta = 1.0;
  double kv_basin_penalty_weight = 2.0;
  double residual_repulsor_beta = 1.0;
  bool use_post_rope_homology = false;   // MUST ALWAYS BE FALSE (#880 negative result invariant)
};

struct AgingPageInput {
  int local_page_idx = 0;           // index within aging region [n_sinks, active_len - recent_tail)
  std::int64_t logical_start = 0;
  std::int64_t logical_end = 0;
  double h2o_attn_score = 0.0;      // strictly causal observation-window attention score
  double kv_salience_score = 0.0;   // pre-position centered key deviation * value contrast
  double kv_basin_score = 0.0;      // unit-beta KV-space basin score (Arm 4 / Ctrl)
  bool has_structured_ledger_tag = false;
  bool ledger_commit_verified = false;  // MUST be true before FLAT_LEDGER_EVICT
  bool explicit_dead_end_tag = false;   // refuted/failed trajectory marker in stream
  bool measurement_complete = true;     // false => missing measurement (fail-closed, no receipt)
};

struct PageCompactionDecision {
  int local_page_idx = 0;
  std::int64_t logical_start = 0;
  std::int64_t logical_end = 0;
  double thermal_score = 0.0;
  StorageAction action = StorageAction::HotVram;
  std::optional<ThermalRouteReceipt> receipt;  // populated for Thermal arms when measurement_complete
};

struct CompactionPlan {
  CompactionArm arm = CompactionArm::Fifo;
  int active_tokens_before = 0;
  int active_tokens_after = 0;
  int kept_hot_pages = 0;
  int parked_warm_pages = 0;
  int ledger_evicted_pages = 0;
  int repulsor_suppressed_pages = 0;
  int unresolved_parked_pages = 0;
  int discarded_pages = 0;
  std::vector<PageCompactionDecision> decisions;
};

// Plan one streaming compaction step over aging pages. Strictly enforces:
//   - config.use_post_rope_homology == false (throws if violated!)
//   - Sinks [0, n_sinks) and exact recent tail [active_len - recent_tail, active_len) NEVER evicted
//   - FLAT_LEDGER_EVICT requires ledger_commit_verified == true
//   - Missing measurement / unresolved / conflicting findings NEVER discarded silently in thermal arms
CompactionPlan plan_compaction_step(const CompactionPolicyConfig& cfg, int active_len,
                                    const std::vector<AgingPageInput>& aging_pages,
                                    const std::string& case_id, const std::string& request_sha256,
                                    const std::string& model_sha256, const std::string& tokenizer_sha256,
                                    std::int64_t query_pos);

// Compute normalized pre-position thermal scores (`0.5 * a_norm + 0.5 * s_norm`) shared identically
// by fit-only cutoff calibration and streaming compaction planning.
std::vector<double> compute_normalized_thermal_scores(const std::vector<AgingPageInput>& aging_pages);

// Fit-only threshold calibration (computes hot_thermal_cutoff and basin_repulsion_cutoff strictly from
// labeled fit pages, never inspecting holdout).
void calibrate_policy_cutoffs_fit_only(CompactionPolicyConfig& cfg,
                                       const std::vector<double>& fit_evidence_thermal_scores,
                                       const std::vector<double>& fit_filler_thermal_scores,
                                       const std::vector<double>& fit_benign_basin_scores,
                                       const std::vector<double>& fit_deadend_basin_scores);

// ---- Rotational Baton Handoff Frame (Array Continual-Batching Slot Migration) ----
struct RotationalBaton {
  std::uint32_t magic = 0x31323031u;  // "1021"
  std::uint32_t version = 1;
  int source_slot_id = 0;
  int target_slot_id = 1;
  std::int64_t logical_pos = 0;
  int active_len = 0;
  std::int64_t full_active_offset = 0;
  ActiveKvFormat vram_fmt = ActiveKvFormat::FP8;
  std::string ledger_digest_sha256;
  std::string ram_index_digest_sha256;
  std::string repulsor_basis_sha256;
  // Compacted active VRAM tensors + fixed O(1) 40 SWA rings + 48 conv states:
  std::vector<std::uint8_t> k_full_active;
  std::vector<std::uint8_t> v_full_active;
  std::vector<std::uint8_t> k_ring_bytes;
  std::vector<std::uint8_t> v_ring_bytes;
  std::vector<std::uint8_t> ring_pos_bytes;
  std::vector<std::uint8_t> conv_k_bytes;
  std::vector<std::uint8_t> conv_v_bytes;
  std::vector<std::uint8_t> conv_attn_bytes;
  std::vector<std::uint8_t> conv_mlp_bytes;
  std::uint32_t payload_crc32c = 0;
  std::string frame_sha256;

  void seal();
  bool verify() const;
  std::vector<std::uint8_t> serialize() const;
  static std::optional<RotationalBaton> deserialize_and_verify(const std::vector<std::uint8_t>& blob);
};

}  // namespace ingine::model::thermal1021
