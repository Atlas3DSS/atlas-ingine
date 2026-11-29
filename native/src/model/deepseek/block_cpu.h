#pragma once

#include "model/deepseek/config.h"
#include "model/deepseek/gguf_reader.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace ingine::model::deepseek {

enum class DeepSeekSyntheticQuantProfile {
  MrfakenameQ8Mxfp4,
  Mix256gSchemaB,
  AcrogenesisIq2xxs,
};

struct DeepSeekTensorSlice {
  std::string name;
  GgmlType ggml_type = GgmlType::F32;
  std::vector<int64_t> dims;  // GGUF dims order: dims[0]=in_features, dims[1]=out_features, dims[2]=count
  std::vector<uint8_t> raw_bytes;
  std::string sha256;

  int64_t row_elems() const noexcept { return dims.empty() ? 0 : dims[0]; }
  int64_t num_rows() const noexcept;
  uint64_t row_bytes() const noexcept;
  bool empty() const noexcept { return raw_bytes.empty() || dims.empty(); }

  bool dequantize_all(std::vector<float>* out, std::string* err) const;
  bool dequantize_row(int64_t row_idx, float* out, std::string* err) const;
};

struct DeepSeekSparseTableSlice {
  std::string name;
  GgmlType ggml_type = GgmlType::BF16;
  int64_t row_dim = 0;
  std::vector<int64_t> row_ids;   // strictly ascending unique global IDs
  std::vector<uint8_t> raw_rows;  // row k occupies [k * row_bytes(), (k + 1) * row_bytes())

  uint64_t row_bytes() const noexcept;
  const uint8_t* find_raw_row(int64_t global_id) const noexcept;
  bool dequantize_row_by_id(int64_t global_id, float* out, std::string* err) const;
};

struct DeepSeekLayerWeightsHost {
  int32_t layer_idx = 0;
  int32_t compress_ratio = 0;
  bool is_kv_source = false;
  bool is_index_source = false;
  bool has_engram = false;
  GgufSchemaKind schema_kind = GgufSchemaKind::SchemaA_Engram;

  // Dense attention, projections, norms, sinks, and Hyper-Connections.
  DeepSeekTensorSlice attn_norm;
  DeepSeekTensorSlice attn_q_a;
  DeepSeekTensorSlice attn_q_a_norm;
  DeepSeekTensorSlice attn_q_b;
  DeepSeekTensorSlice attn_kv;
  DeepSeekTensorSlice attn_kv_a_norm;
  DeepSeekTensorSlice attn_sinks;
  DeepSeekTensorSlice attn_output_a;
  DeepSeekTensorSlice attn_output_b;

  DeepSeekTensorSlice hc_attn_fn;
  DeepSeekTensorSlice hc_attn_base;
  DeepSeekTensorSlice hc_attn_scale;
  DeepSeekTensorSlice hc_ffn_fn;
  DeepSeekTensorSlice hc_ffn_base;
  DeepSeekTensorSlice hc_ffn_scale;

  // Optional CSA compressor (when is_kv_source).
  DeepSeekTensorSlice attn_compressor_norm;
  DeepSeekTensorSlice attn_compressor_kv;
  DeepSeekTensorSlice attn_compressor_gate;

  // Optional Lightning Indexer (wk/k_norm when is_kv_source; wq_b/proj when is_index_source).
  DeepSeekTensorSlice indexer_k_norm;
  DeepSeekTensorSlice indexer_attn_k;
  DeepSeekTensorSlice indexer_attn_q_b;
  DeepSeekTensorSlice indexer_proj;

  // Optional Engram module (when has_engram).
  DeepSeekTensorSlice engram_wkv;   // Schema A: engram_wkv; Schema B: engram_kv
  DeepSeekTensorSlice engram_q;     // Schema A only
  DeepSeekTensorSlice engram_k;     // Schema A only
  DeepSeekTensorSlice engram_gate;  // Schema B only (pre-multiplied product)

  // MoE + shared expert.
  DeepSeekTensorSlice ffn_norm;
  DeepSeekTensorSlice ffn_gate_inp;
  DeepSeekTensorSlice ffn_exp_probs_b;
  DeepSeekTensorSlice ffn_gate_shexp;
  DeepSeekTensorSlice ffn_up_shexp;
  DeepSeekTensorSlice ffn_down_shexp;

  // Empty sparse_expert_ids means dense indexing [0, cfg.n_routed_experts).
  // Non-empty sorted global IDs mean slice k in ffn_*_exps stores sparse_expert_ids[k].
  std::vector<int32_t> sparse_expert_ids;
  DeepSeekTensorSlice ffn_gate_exps;
  DeepSeekTensorSlice ffn_up_exps;
  DeepSeekTensorSlice ffn_down_exps;

  int32_t resolve_expert_slot(int32_t expert_id) const noexcept;
};

struct DeepSeekBlockBundleHost {
  std::string pack_id;
  std::string source_dir;
  std::string source_weight_manifest_sha256;
  bool header_and_size_pins_verified = false;
  bool shard_digests_verified = false;

  DeepSeekV41Config cfg;
  std::vector<int32_t> token_ids;
  std::vector<uint8_t> engram_mask;
  // Flat hash IDs shaped [token_ids.size(), engram_layer_slots, cols_per_layer].
  std::vector<int64_t> engram_hashes_flat;

  DeepSeekSparseTableSlice token_embd;
  DeepSeekSparseTableSlice engram_embd;
  std::vector<DeepSeekLayerWeightsHost> layers;
  std::vector<DeepSeekTensorSlice> extra_quant_probes;

  uint64_t total_raw_tensor_bytes() const noexcept;
};

struct DeepSeekBlockRunOutput {
  std::vector<float> hidden_stream_seq;  // [T, hc_mult, dim]
  std::vector<float> final_pre_mix;      // [T, hc_mult]
  std::vector<float> final_collapsed;    // [T, dim]
  std::vector<std::vector<float>> window_kv_caches;
  std::vector<std::vector<float>> compress_kv_caches;
  std::vector<std::vector<float>> comp_partial_kv_states;
  std::vector<std::vector<float>> comp_partial_score_states;
  std::vector<std::vector<float>> indexer_k_caches;
  std::vector<std::vector<int32_t>> routed_expert_indices;
  std::vector<std::vector<float>> routed_expert_weights;
  double elapsed_ms = 0.0;
  uint64_t peak_vram_bytes = 0;
};

// Simulates the exact 32-lane warp strided FP32 accumulation + butterfly reduction order of cuda_ops.cu.
bool simulate_warp_f32_ggml_linear(const float* x_in,
                                   const DeepSeekTensorSlice& w,
                                   int m,
                                   float* out,
                                   std::string* err);
bool simulate_warp_f32_grouped_wo_a(const float* x_in,
                                    const DeepSeekTensorSlice& w,
                                    int m,
                                    int o_groups,
                                    int o_lora_rank,
                                    int group_in_dim,
                                    float* out,
                                    std::string* err);

// Executes block stack on CPU with deterministic row-partitioned multi-threading.
// fp32_warp_sim=false runs FP64 inner accumulations; fp32_warp_sim=true matches GPU warp reduction order.
bool run_deepseek_blocks_cpu(const DeepSeekBlockBundleHost& bundle,
                             bool use_stepwise,
                             bool fp32_warp_sim,
                             int num_threads,
                             DeepSeekBlockRunOutput* out,
                             std::string* err);

// Deterministic compact 3-layer synthetic bundle across all 3 real-pack quant layouts (dim=256).
bool make_synthetic_deepseek_bundle(DeepSeekSyntheticQuantProfile profile,
                                    std::span<const int32_t> token_ids,
                                    std::span<const uint8_t> engram_mask,
                                    uint32_t seed,
                                    DeepSeekBlockBundleHost* out,
                                    std::string* err);

struct DeepSeekLinearQuantFixture {
  std::string type_name;
  GgmlType ggml_type = GgmlType::F32;
  int m = 4;
  int n = 64;
  int k = 512;
  std::vector<float> x_f32;
  DeepSeekTensorSlice weight;
  std::vector<float> ref_f32;
  std::vector<uint16_t> ref_bf16;
  std::vector<float> warp_sim_f32;
};

struct DeepSeekGate1UnitFixtures {
  std::vector<DeepSeekLinearQuantFixture> linear_fixtures;  // all 12 GGML types
  int wo_m = 4;
  int wo_groups = 4;
  int wo_lora_rank = 64;
  int wo_group_in = 256;
  std::vector<float> wo_x_f32;
  DeepSeekTensorSlice wo_a_weight;
  std::vector<float> wo_ref_f32;
};

DeepSeekGate1UnitFixtures make_deepseek_gate1_unit_fixtures(uint32_t seed = 20261125U);

// Extracts a compact verified slice (dense layers + activated routed experts + touched lookup rows +
// optional blk.13 IQ3_S expert-0 probe) directly from a GGUF pack via open-FD pread.
bool extract_deepseek_real_slice_from_gguf(const std::string& gguf_dir,
                                           const std::string& pins_json_path,
                                           const std::string& pin_key,
                                           const std::vector<int32_t>& layer_indices,
                                           const std::vector<int32_t>& token_ids,
                                           bool verify_touched_shards,
                                           bool include_blk13_iq3s_probe,
                                           DeepSeekBlockBundleHost* out,
                                           std::string* err);

inline constexpr const char* kPinnedGate1SliceManifestSha256 =
    "96d012ccfaed2b7281464ee1a2df272c00c25b0a04be8a83dea9a1e651a17d3d";
inline constexpr uint64_t kPinnedGate1SliceTotalBytes = 2956186968ULL;

struct DeepSeekSliceManifestEntry {
  std::string alias;
  std::string pin_key;
  std::string pack_id;
  std::string filename;
  std::string resolved_path;
  std::string sha256;
  uint64_t file_bytes = 0;
};

struct DeepSeekVerifiedSliceManifest {
  std::string manifest_path;
  std::string manifest_sha256;
  std::string expected_manifest_sha256;
  bool manifest_sha256_verified = false;
  uint64_t total_slice_bytes = 0;
  bool shard_digests_verified = false;
  std::vector<DeepSeekSliceManifestEntry> entries;
};

bool is_valid_sha256_hex(const std::string& hex) noexcept;

// Resolves compact sparse-table row slots [T * cols] for a single layer.
// Returns true with empty out_slots when !lw.has_engram (allowing bundles with empty engram_embd).
// Fails closed if lw.has_engram is true and any unmasked hash is missing from engram_embd.
bool resolve_engram_sparse_slots_for_layer(const DeepSeekBlockBundleHost& bundle,
                                           const DeepSeekLayerWeightsHost& lw,
                                           std::vector<int32_t>* out_slots,
                                           std::string* err);

bool load_and_verify_deepseek_slice_manifest(const std::string& manifest_path,
                                             const std::string& expected_manifest_sha256,
                                             bool require_pins,
                                             DeepSeekVerifiedSliceManifest* out,
                                             std::string* err);

// Atomic streaming-SHA-256 binary serializer (`DS41SLICEv1`).
bool write_deepseek_slice_file_atomic(const DeepSeekBlockBundleHost& bundle,
                                      const std::string& path,
                                      std::string* out_sha256,
                                      std::string* err);
bool read_deepseek_slice_file_verified(const std::string& path,
                                       const std::string& expected_sha256,
                                       DeepSeekBlockBundleHost* out,
                                       std::string* err);

struct DeepSeekBf16CompareStats {
  size_t got_count = 0;
  size_t ref_count = 0;
  bool size_matched = false;
  bool all_finite = false;
  float max_abs_vs_bf16_oracle = std::numeric_limits<float>::infinity();
  uint32_t max_bf16_ulp = std::numeric_limits<uint32_t>::max();
  uint32_t max_bf16_ulp_above_floor = std::numeric_limits<uint32_t>::max();
  size_t exact_bf16_matches = 0;
  size_t non_exact_bf16_count = 0;
  size_t floor_exempt_count = 0;
  size_t criterion_violations = 0;
  bool passed = false;
};

DeepSeekBf16CompareStats compare_bf16_against_rounded_oracle_expected(
    std::span<const uint16_t> got_bf16_bits,
    std::span<const float> ref_f32,
    size_t expected_count,
    uint32_t max_ulp = 1U,
    float abs_floor = 1e-3f);

DeepSeekBf16CompareStats compare_bf16_against_rounded_oracle(std::span<const uint16_t> got_bf16_bits,
                                                              std::span<const float> ref_f32,
                                                              uint32_t max_ulp = 1U,
                                                              float abs_floor = 1e-3f);

struct DeepSeekVectorCompareStats {
  size_t got_count = 0;
  size_t ref_count = 0;
  bool size_matched = false;
  float max_abs = std::numeric_limits<float>::infinity();
  float ref_max_abs = 0.0f;
  float rel_max_abs = std::numeric_limits<float>::infinity();
  float rel_l2 = std::numeric_limits<float>::infinity();
  double cosine_sim = 0.0;
  bool finite = false;

  bool valid() const noexcept { return size_matched && finite; }
};

DeepSeekVectorCompareStats compare_f32_vectors_expected(std::span<const float> got,
                                                        std::span<const float> ref,
                                                        size_t expected_count);

DeepSeekVectorCompareStats compare_f32_vectors(std::span<const float> got,
                                               std::span<const float> ref);

struct DeepSeekCsaSublayerOutput {
  std::vector<float> window_kv;            // [T, head_dim]
  std::vector<float> compress_kv;          // [T / ratio, head_dim]
  std::vector<float> comp_partial_kv;      // [ratio, head_dim]
  std::vector<float> comp_partial_score;   // [ratio, head_dim]
  std::vector<float> indexer_k;            // [T / ratio, index_head_dim]
  std::vector<int32_t> indexer_topk_idxs;  // [T, min(index_topk, T / ratio)]
  std::vector<float> attn_o;               // [T, n_heads * head_dim]
  std::vector<float> attn_proj_out;        // [T, dim]
  double elapsed_ms = 0.0;
  uint64_t peak_vram_bytes = 0;
};

struct DeepSeekCsaSublayerParityResult {
  DeepSeekVectorCompareStats window_kv;
  DeepSeekVectorCompareStats compress_kv;
  DeepSeekVectorCompareStats comp_partial_kv;
  DeepSeekVectorCompareStats comp_partial_score;
  DeepSeekVectorCompareStats indexer_k;
  DeepSeekVectorCompareStats attn_o;
  DeepSeekVectorCompareStats attn_proj_out;
  DeepSeekBf16CompareStats attn_proj_out_bf16;
  bool indexer_topk_exact = false;
  bool shapes_valid = false;
  bool all_finite = false;
  std::string criterion;
  bool passed = false;
};

bool run_deepseek_csa_sublayer_cpu(const DeepSeekV41Config& cfg,
                                   const DeepSeekLayerWeightsHost& lw,
                                   std::span<const float> x_attn_in,
                                   int seq_len,
                                   bool fp32_warp_sim,
                                   int num_threads,
                                   DeepSeekCsaSublayerOutput* out,
                                   std::string* err);

DeepSeekCsaSublayerParityResult evaluate_deepseek_csa_sublayer_parity(
    const DeepSeekV41Config& cfg,
    const DeepSeekLayerWeightsHost& lw,
    int seq_len,
    const DeepSeekCsaSublayerOutput& got,
    const DeepSeekCsaSublayerOutput& ref);

enum class DeepSeekBlockParityTier {
  SyntheticStrict,
  RealSingleLayer,
  RealStacked3Layer,
  RealMatchedWarpF32,
  StepwiseVsChunk,
};

struct DeepSeekBlockParityResult {
  DeepSeekVectorCompareStats hidden_stream;
  DeepSeekBf16CompareStats hidden_stream_bf16;
  DeepSeekVectorCompareStats final_pre_mix;
  DeepSeekVectorCompareStats final_collapsed;
  DeepSeekVectorCompareStats window_kv;
  DeepSeekVectorCompareStats compress_kv;
  DeepSeekVectorCompareStats comp_partial_kv;
  DeepSeekVectorCompareStats comp_partial_score;
  DeepSeekVectorCompareStats indexer_k;
  bool state_shapes_valid = false;
  bool all_finite = false;
  bool router_indices_exact = false;
  DeepSeekVectorCompareStats router_weights;
  std::string criterion;
  bool passed = false;
};

DeepSeekBlockParityResult evaluate_deepseek_block_parity(const DeepSeekBlockBundleHost& bundle,
                                                         const DeepSeekBlockRunOutput& got,
                                                         const DeepSeekBlockRunOutput& ref,
                                                         DeepSeekBlockParityTier tier);

struct DeepSeekGate1RowStatus {
  std::string name;
  std::string status;  // "pass", "fail", "skipped_diagnostic", or "missing_checkpoint"
  bool passed = false;
};

struct DeepSeekGate1CoverageSummary {
  std::string mode;             // "qualification" or "diagnostic"
  std::string coverage_status;  // "complete_qualified", "incomplete_diagnostic", or "failed"
  bool complete_coverage = false;
  bool executed_checks_passed = false;
  bool slice_pins_verified = false;
  bool qualification_passed = false;
  bool all_passed = false;
  size_t required_row_count = 0;
  size_t passed_required_row_count = 0;
  std::vector<std::string> missing_required_rows;
  std::vector<std::string> failed_rows;
};

const std::vector<std::string>& deepseek_gate1_required_row_names();
DeepSeekGate1CoverageSummary evaluate_deepseek_gate1_coverage(std::span<const DeepSeekGate1RowStatus> rows,
                                                              bool diagnostic_mode,
                                                              bool slice_pins_verified);

}  // namespace ingine::model::deepseek
