// Model-agnostic QSA (Qwen Sparse Attention) FP32 sidecar loader, top-K page selector,
// and optional Verified-Ledger widen-on-fail escalation controller.
//
// Attribution:
//   - Thin FP32 MQA block-indexer architecture and safetensors sidecar schema adapted from
//     higa2515 / kuraneko1 (@_ryu15_, Apache-2.0): qsa-indexer-forge, Qwen3.8-27B-QSA-BF16,
//     and Qwen3.8-27B-QSA-GGUF (arXiv:2608.30320).
//   - Dense look-alike structured ledger evaluation informed by @net_termina (https://x.com/net_termina).
//
// This header is strictly CUDA-header-free so CPU-only targets, serving code, and unit tests
// share the exact same sidecar validation, scoring oracle, and widen controller as CUDA backends.
#pragma once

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
#include <unordered_map>
#include <vector>

namespace ingine {

// Sentinel budget indicating full dense attention (no page skipping) in a widen-on-fail schedule.
inline constexpr int kQsaBudgetDense = 0;

// Default foveated attention partition parameters matching QSA block-4 sidecars.
inline constexpr int kQsaDefaultTopKTokens = 2048;
inline constexpr int kQsaDefaultBlockSize = 4;
inline constexpr int kQsaDefaultSinkTokens = 16;
inline constexpr int kQsaDefaultLocalTokens = 64;
inline constexpr int kQsaNativeSinkTokens = 0;
inline constexpr int kQsaNativeLocalTokens = 0;
inline constexpr const char* kQsaDefaultWidenLadder = "128,512,2048,dense";

struct QsaSidecarMetadata {
  std::string file_sha256;          // lowercase 64-hex SHA-256 of raw safetensors bytes (or index.json for dirs)
  std::string schema_variant;       // detected tensor naming convention (e.g. "vlm_qsa_indexer", "qwen4_native_vlm_indexer", "causallm_qsa_indexer", "compact_qsa", "custom_layer_map")
  std::string architecture;         // optional __metadata__["qsa_architecture"]
  std::string schema_version;       // optional __metadata__["qsa_schema_version"]
  int hidden_size = 0;
  int num_heads = 0;                // indexer query heads H_idx (e.g. 4)
  int head_dim = 0;                 // indexer head width D_idx (e.g. 128)
  int rope_dim = 64;                // partial NeoX RoPE channels (<= head_dim, even)
  int block_size = kQsaDefaultBlockSize;
  float norm_eps = 1e-6f;
  bool zero_centered_norm = true;   // true => scale is (1 + weight), false => scale is weight
  bool skip_pre_pool_k_norm = false;  // true => native Qwen4 order: mean(raw_k) -> k_layernorm -> RoPE
  float logit_scale = 0.0f;         // default: 1 / sqrt(head_dim)
  std::uint64_t total_params = 0;
  std::uint64_t total_bytes = 0;
  std::vector<int> layer_indices;   // ascending model layer indices present in the sidecar
  std::map<std::string, std::string> raw_metadata;
};

// Immutable FP32 QSA indexer weights for one full-attention layer.
struct QsaLayerWeights {
  int layer_index = -1;
  int hidden_size = 0;
  int num_heads = 0;
  int head_dim = 0;
  int rope_dim = 64;
  int block_size = kQsaDefaultBlockSize;
  float norm_eps = 1e-6f;
  bool zero_centered_norm = true;
  bool skip_pre_pool_k_norm = false;  // true => project_k_cpu skips k_norm; pool_k_block_cpu applies k_block_norm once
  float logit_scale = 0.0f;
  bool has_k_block_norm = false;

  std::vector<float> q_proj;        // row-major [num_heads * head_dim, hidden_size]
  std::vector<float> k_proj;        // row-major [head_dim, hidden_size]
  std::vector<float> q_norm;        // [head_dim]
  std::vector<float> k_norm;        // [head_dim]
  std::vector<float> k_block_norm;  // [head_dim] (zeros when zero_centered & absent; ones when !zero_centered & absent)

  // Exact CPU reference operators (FP32 accumulation, FP64 RoPE trigonometry).
  // `hidden_row` is post-input_layernorm [hidden_size].
  void project_q_cpu(const float* hidden_row, std::int64_t pos, float rope_theta, float* q_rot_out) const;
  void project_k_cpu(const float* hidden_row, float* k_normed_out) const;
  void pool_k_block_cpu(const float* k_normed_block, int eff_block_size, std::int64_t block_start_pos,
                        float rope_theta, float* k_block_rot_out) const;
  // Scores `n_complete_blocks` pre-pooled rotated key blocks `[n_complete_blocks, head_dim]`
  // against rotated query `q_rot [num_heads, head_dim]`:
  //   score[b] = sum_{h=0..num_heads-1} max(0, dot(q_rot[h], k_blocks_rot[b])) * logit_scale.
  void score_blocks_cpu(const float* q_rot, const float* k_blocks_rot, int n_complete_blocks,
                        float* scores_out) const;
};

// Immutable CPU-resident FP32 QSA sidecar pack. Leaves base model weights completely untouched.
class QsaSidecar {
 public:
  // Loads and fail-closed validates an external FP32 `.safetensors` QSA sidecar pack
  // (or native Qwen4 fused `self_attn.indexer.index_qk_proj` + `q_layernorm` / `k_layernorm` pack).
  // If `expected_hidden_size > 0`, fails closed on hidden-dimension mismatch.
  static std::shared_ptr<const QsaSidecar> load(const std::filesystem::path& safetensors_path,
                                                int expected_hidden_size = 0);

  // Extracts and validates native Qwen4 QSA indexer weights directly from a sharded or single-file
  // HuggingFace checkpoint directory (reads only shards containing `self_attn.indexer.*` tensors).
  static std::shared_ptr<const QsaSidecar> load_from_checkpoint_dir(const std::filesystem::path& checkpoint_dir,
                                                                    int expected_hidden_size = 0);

  // Fail-closed binding check against any target model architecture (Qwen3.8-27B, Qwen3.5-4B,
  // Inkling-2-Mini, Qwen4-Dense, or custom full/hybrid transformer).
  // Verifies hidden_size match, all sidecar layers lie in [0, model_num_layers), and every
  // `full_attention_layers` entry is covered by the sidecar.
  void validate_binding(int model_num_layers, int model_hidden_size,
                        std::span<const int> full_attention_layers) const;

  [[nodiscard]] const std::filesystem::path& source_path() const noexcept { return source_path_; }
  [[nodiscard]] const QsaSidecarMetadata& metadata() const noexcept { return meta_; }
  [[nodiscard]] const std::vector<int>& layer_indices() const noexcept { return meta_.layer_indices; }
  [[nodiscard]] const std::vector<QsaLayerWeights>& layers() const noexcept { return layers_; }
  [[nodiscard]] const QsaLayerWeights* find_layer(int layer_index) const noexcept;
  [[nodiscard]] int slot_for_layer(int layer_index) const noexcept;

 private:
  QsaSidecar() = default;

  std::filesystem::path source_path_;
  QsaSidecarMetadata meta_;
  std::vector<QsaLayerWeights> layers_;
  std::unordered_map<int, int> layer_to_slot_;
};

// Result of selecting sink + recent local + top-K foveal KV page/block IDs for one decode step.
struct QsaPageSelection {
  std::vector<std::int32_t> block_ids;  // strictly ascending unique block indices in [0, total_blocks)
  int total_blocks = 0;
  int kv_len = 0;
  int block_size = 0;
  int sink_blocks = 0;
  int local_blocks = 0;
  int foveal_blocks = 0;
  int attended_tokens = 0;
  bool dense_fallback = false;

  [[nodiscard]] double kv_read_fraction() const noexcept {
    return kv_len > 0 ? static_cast<double>(attended_tokens) / static_cast<double>(kv_len) : 1.0;
  }
};

// Deterministic CPU reference top-K page selector (sink + recent local + mutually disjoint top-K foveal).
// When `sink_tokens == 0 && local_tokens == 0`, matches native Qwen4 `select_compression_indices(..., include_tail=True)`:
// selects pure causal top-(top_k_tokens / block_size) complete blocks plus ONLY the trailing incomplete block
// (`kv_len % block_size` tokens, if non-zero) outside the token budget.
// Tie-breaks equal scores by ascending block index so CPU and GPU radix selection match bit-for-bit.
QsaPageSelection select_qsa_pages_cpu(const float* block_scores, int n_complete_blocks, int block_size, int kv_len,
                                      int top_k_tokens, int sink_tokens = kQsaDefaultSinkTokens,
                                      int local_tokens = kQsaDefaultLocalTokens);

// Strictly increasing Verified-Ledger widen-on-fail budget ladder (e.g. "128,256,512,dense").
// `kQsaBudgetDense` (0) represents full dense attention and may only appear as the terminal rung.
class QsaWidenSchedule {
 public:
  QsaWidenSchedule() = default;

  // Parses a comma-separated ladder such as "128,256,512,dense". Empty string yields an empty schedule.
  // Throws std::invalid_argument on malformed, non-positive, duplicate, or non-monotonic entries.
  static QsaWidenSchedule parse(std::string_view spec);

  [[nodiscard]] bool empty() const noexcept { return rungs_.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return rungs_.size(); }
  [[nodiscard]] const std::vector<int>& rungs() const noexcept { return rungs_; }
  [[nodiscard]] int initial_budget() const noexcept { return rungs_.empty() ? kQsaBudgetDense : rungs_.front(); }
  [[nodiscard]] std::string to_string() const;

 private:
  std::vector<int> rungs_;
};

// Hash-chained fail-closed audit record written for every rejected (S=0) or committed (S=1) attempt.
struct QsaWidenLedgerEntry {
  int attempt_index = 0;
  int budget_tokens = 0;          // 0 => dense
  bool verifier_passed = false;   // S bit: 1 = commit, 0 = tombstone
  std::string output_sha256;      // SHA-256 of candidate output payload
  std::string reason;
  std::string parent_root;
  std::string entry_root;
};

struct QsaWidenAuditTrace {
  bool verifiable_query = false;
  bool committed = false;         // true iff verifiable_query && a rung returned S=1
  bool used_dense_fallback = false;
  int attempts = 0;
  int widen_fires = 0;            // strictly 0 on unverifiable queries or first-try commits
  int final_budget_tokens = 0;
  std::string final_output;
  std::string genesis_root;
  std::string head_root;
  std::vector<QsaWidenLedgerEntry> entries;
};

// Result returned by a caller-supplied generation attempt callback for a given QSA token budget.
struct QsaWidenAttemptResult {
  std::string output_text;
  std::uint64_t attended_kv_tokens = 0;
  std::uint64_t dense_kv_tokens = 0;
};

// Deterministic fail-closed verifier result returned by a caller/tool verifier (S in {0, 1}).
struct QsaVerifyOutcome {
  bool passed = false;  // S=1 => commit; S=0 => write tombstone & escalate
  std::string reason;
};

// Executes the opt-in Verified-Ledger widen-on-fail ladder:
//   - If `is_verifiable == false`: runs ONLY the initial rung once, never invokes `verifier`,
//     records `widen_fires == 0`, `attempts == 1`, zero retry overhead.
//   - If `is_verifiable == true`: runs rungs in ascending order; stops on first `S=1` commit;
//     on `S=0` records a hash-chained tombstone and widens to the next rung; if all rungs fail,
//     fails closed (`committed == false`, 0 false commits).
QsaWidenAuditTrace run_qsa_widen_on_fail(
    const QsaWidenSchedule& schedule, bool is_verifiable,
    const std::function<QsaWidenAttemptResult(int budget_tokens)>& run_attempt,
    const std::function<QsaVerifyOutcome(const std::string& output_text)>& verifier);

// Independent fail-closed tamper verifier for a QsaWidenAuditTrace hash chain.
// Returns empty string on pass, or a descriptive error message on any hash/S-bit/resurrection tamper.
std::string verify_qsa_widen_audit_trace(const QsaWidenAuditTrace& trace);

// Runtime telemetry counters for QSA sparse-page decode & optional widen-on-fail.
struct QsaDecodeStats {
  bool enabled = false;
  std::string sidecar_sha256;
  std::string schema_variant;
  int num_sidecar_layers = 0;
  int top_k_tokens = 0;
  int block_size = 0;
  int sink_tokens = 0;
  int local_tokens = 0;
  std::uint64_t sidecar_device_bytes = 0;
  std::uint64_t decode_steps = 0;
  std::uint64_t sparse_decode_steps = 0;
  std::uint64_t dense_fallback_steps = 0;
  std::uint64_t attended_kv_tokens = 0;
  std::uint64_t dense_kv_tokens = 0;
  std::uint64_t widen_queries = 0;
  std::uint64_t widen_fires = 0;
  std::uint64_t widen_commits = 0;
  std::uint64_t widen_tombstones = 0;
  std::uint64_t widen_dense_fallbacks = 0;

  [[nodiscard]] double decode_kv_read_fraction() const noexcept {
    return dense_kv_tokens > 0 ? static_cast<double>(attended_kv_tokens) / static_cast<double>(dense_kv_tokens) : 1.0;
  }
};

// Lowercase 64-hex SHA-256 helper over raw bytes (used for sidecar pinning & audit chains).
std::string qsa_sha256_hex(const void* data, std::size_t len);
std::string qsa_sha256_file_hex(const std::filesystem::path& path);

}  // namespace ingine
