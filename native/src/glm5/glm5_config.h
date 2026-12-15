// GLM-5.3-Flash configuration, quantization metadata, residency estimation, and #827 cache identity.
#pragma once

#include "glm5/glm5_gguf.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace ingine::glm5 {

struct Glm5Config {
  std::string model_name = "glm5-next";
  std::string source_format = "hf";  // "hf" | "gguf"

  // Backbone
  int n_embd = 4096;
  int n_layers = 45;
  int n_head = 64;
  std::vector<int> n_head_kv_per_layer;  // 0 = KDA recurrent layer, >0 = NoPE-MLA + DSA layer
  int vocab_size = 154880;
  int max_position_embeddings = 1048576;
  float norm_rms_eps = 1e-5f;
  float norm_eps = 1e-5f;

  // NoPE-MLA
  int q_lora_rank = 1536;
  int kv_lora_rank = 512;
  int qk_nope_head_dim = 256;
  int qk_rope_head_dim = 0;
  int v_head_dim = 256;
  bool mla_use_nope = true;

  // KDA linear attention
  int ssm_d_conv = 4;
  int kda_head_dim = 128;
  int kda_num_heads = 64;
  float kda_gate_lower_bound = -5.0f;

  // MoE + dense lead
  int n_expert = 288;
  int n_expert_used = 8;
  int n_expert_shared = 1;
  int n_layer_dense_lead = 3;
  int n_ff = 12288;
  std::vector<int> n_ff_exp_per_layer;
  float expert_weights_scale = 2.5f;
  bool expert_weights_norm = true;
  std::string scoring_func = "sigmoid";
  std::string topk_method = "noaux_tc";
  float swiglu_limit_exp = 10.0f;
  float swiglu_limit_shexp = 10.0f;

  // Lightning DSA indexer
  int idx_n_head = 32;
  int idx_key_dim = 128;
  int idx_top_k = 2048;
  int idx_kpool = 4;
  bool idx_kpool_select_tail = true;
  std::vector<bool> idx_full_per_layer;

  // Manifold-constrained hyper-connections (mHC)
  int hc_mult = 4;
  int hc_sinkhorn_iters = 20;
  float hc_eps = 1e-6f;

  // MTP / tokens
  int num_nextn_predict_layers = 1;
  std::vector<std::int32_t> eos_token_ids = {154820, 154827, 154829};

  bool is_kda_layer(int il) const { return n_head_kv_per_layer.at(static_cast<std::size_t>(il)) == 0; }
  bool is_dsa_layer(int il) const { return !is_kda_layer(il); }
  bool is_dense_ffn_layer(int il) const { return il < n_layer_dense_lead; }
  bool is_indexer_full(int il) const {
    return idx_full_per_layer.empty() ? true : idx_full_per_layer.at(static_cast<std::size_t>(il));
  }
  int n_ff_exp_of(int il) const {
    return n_ff_exp_per_layer.at(static_cast<std::size_t>(il));
  }

  int num_kda_layers() const noexcept;
  int num_dsa_layers() const noexcept;
  int num_moe_layers() const noexcept;
  int kda_inner_dim() const noexcept { return kda_num_heads * kda_head_dim; }
  int hc_mix_dim() const noexcept { return (2 + hc_mult) * hc_mult; }

  void validate() const;
  std::array<std::uint8_t, 32> layer_schedule_sha256() const;
  std::array<std::uint8_t, 32> effective_config_sha256() const;

  static Glm5Config from_hf_json(const nlohmann::json& root);
  static Glm5Config from_hf_file(const std::filesystem::path& config_json_path);
  static Glm5Config from_hf_dir(const std::filesystem::path& model_dir);
  static Glm5Config from_gguf_metadata(const Glm5GgufMetadata& meta);
};

struct Glm5QuantAlgoCount {
  std::string algo;
  std::vector<int> block_size;
  int group_size = 0;
  int count = 0;
};

struct Glm5QuantSpec {
  std::string quant_method;
  std::string quant_algo;
  std::string kv_cache_quant_algo;
  int group_size = 0;
  std::vector<int> weight_block_size;
  std::vector<std::string> exclude_modules;
  std::map<std::string, int> layer_algo_counts;
  bool mixed_precision = false;

  static Glm5QuantSpec from_hf_quant_config(const nlohmann::json& quant_json);
  static Glm5QuantSpec from_hf_config(const nlohmann::json& config_json);
  static Glm5QuantSpec load_from_dir(const std::filesystem::path& model_dir);
};

struct Glm5ResidencyEstimate {
  std::uint64_t kda_state_bytes = 0;        // fixed recurrent S across all KDA layers (FP32)
  std::uint64_t kda_conv_bytes = 0;         // fixed causal conv history across all KDA layers (FP32)
  std::uint64_t fixed_session_bytes = 0;    // kda_state_bytes + kda_conv_bytes
  std::uint64_t dsa_latent_kv_bytes = 0;    // context * kv_lora_rank * num_dsa_layers * kv_elem_bytes
  std::uint64_t dsa_indexer_bytes = 0;      // context * (2*idx_key_dim + idx_key_dim/idx_kpool) * num_dsa_layers * idx_elem_bytes
  std::uint64_t total_session_bytes = 0;    // fixed_session_bytes + dsa_latent_kv_bytes + dsa_indexer_bytes
  std::uint64_t routed_expert_params = 0;
  std::uint64_t non_expert_params = 0;
  std::uint64_t total_params = 0;
};

Glm5ResidencyEstimate estimate_residency(const Glm5Config& cfg, int max_ctx, std::size_t kv_elem_bytes = 2,
                                           std::size_t idx_elem_bytes = 2);

inline constexpr std::uint32_t kGlm5StateAbiVersion = 1;

// Explicit, mutually distinct numeric formats (BF16 != FP16; Unspecified=0 fails closed).
enum class Glm5ActDtype : std::uint32_t { Unspecified = 0, BF16 = 1, FP16 = 2, FP32 = 3 };
enum class Glm5KvFormat : std::uint32_t { Unspecified = 0, BF16 = 1, FP16 = 2, FP8_E4M3 = 3, Q4_0 = 4 };
enum class Glm5IndexerFormat : std::uint32_t { Unspecified = 0, BF16 = 1, FP16 = 2, FP8_E4M3 = 3, FP32 = 4 };
enum class Glm5KdaStateDtype : std::uint32_t { Unspecified = 0, FP32 = 1 };
enum class Glm5WeightBacking : std::uint32_t { Unspecified = 0, DiskBackedOpenSet = 1, ImmutableResident = 2 };

bool is_valid(Glm5ActDtype v) noexcept;
bool is_valid(Glm5KvFormat v) noexcept;
bool is_valid(Glm5IndexerFormat v) noexcept;
bool is_valid(Glm5KdaStateDtype v) noexcept;
bool is_valid(Glm5WeightBacking v) noexcept;
const char* to_string(Glm5ActDtype v) noexcept;
const char* to_string(Glm5KvFormat v) noexcept;
const char* to_string(Glm5IndexerFormat v) noexcept;
const char* to_string(Glm5KdaStateDtype v) noexcept;
const char* to_string(Glm5WeightBacking v) noexcept;

// Cryptographically verified checkpoint identity required before constructing a cache key.
struct Glm5VerifiedCheckpoint {
  std::array<std::uint8_t, 32> manifest_sha256{};
  std::uint32_t shard_count = 0;
  std::string source_format;  // "gguf" | "safetensors"
  Glm5WeightBacking weight_backing = Glm5WeightBacking::Unspecified;
  bool verified = false;

  bool is_valid() const noexcept;
  void validate() const;
#if __cplusplus >= 202002L
  bool operator==(const Glm5VerifiedCheckpoint&) const = default;
#else
  bool operator==(const Glm5VerifiedCheckpoint& o) const noexcept {
    return manifest_sha256 == o.manifest_sha256 && shard_count == o.shard_count &&
           source_format == o.source_format && weight_backing == o.weight_backing && verified == o.verified;
  }
  bool operator!=(const Glm5VerifiedCheckpoint& o) const noexcept { return !(*this == o); }
#endif

  static Glm5VerifiedCheckpoint from_gguf_set(
      const Glm5GgufSet& set,
      const std::map<std::string, std::array<std::uint8_t, 32>>& expected_by_filename);
  static Glm5VerifiedCheckpoint from_verified_digest(
      const std::array<std::uint8_t, 32>& manifest_sha256,
      std::uint32_t shard_count,
      std::string source_format,
      Glm5WeightBacking weight_backing = Glm5WeightBacking::ImmutableResident);
};

// Runtime state/format profile required to bind #827 cache compatibility.
struct Glm5CacheProfile {
  int max_ctx = 0;
  int prefill_chunk = 0;
  Glm5ActDtype act_dtype = Glm5ActDtype::Unspecified;
  Glm5KvFormat kv_format = Glm5KvFormat::Unspecified;
  Glm5IndexerFormat indexer_format = Glm5IndexerFormat::Unspecified;
  Glm5KdaStateDtype kda_state_dtype = Glm5KdaStateDtype::Unspecified;
  std::uint32_t state_abi_version = kGlm5StateAbiVersion;
  std::string runtime_profile;
  bool mtp_enabled = false;
  std::uint64_t persona_key = 0;
  std::string persona_fingerprint;
  std::string cache_namespace;
};

// Complete fail-closed cache/checkpoint compatibility identity (#827 alignment).
// Refuses unverified/zero digests, max_ctx <= 0, prefill_chunk <= 0, unknown/unspecified formats,
// empty runtime_profile, and binds every validated state-affecting Glm5Config field;
// distinguishes BF16 from FP16 on every format axis.
struct Glm5CacheIdentity {
  std::array<std::uint8_t, 32> manifest_sha256{};
  std::uint32_t shard_count = 0;
  std::string source_format;
  bool checkpoint_verified = false;
  std::array<std::uint8_t, 32> layer_schedule_sha256{};
  std::array<std::uint8_t, 32> effective_config_sha256{};
  int n_layers = 0;
  int n_embd = 0;
  int n_head = 0;
  int vocab_size = 0;
  int max_position_embeddings = 0;
  float norm_rms_eps = 0.0f;
  float norm_eps = 0.0f;
  int n_ff = 0;
  int n_layer_dense_lead = 0;
  int n_expert = 0;
  int n_expert_used = 0;
  int n_expert_shared = 0;
  float expert_weights_scale = 0.0f;
  bool expert_weights_norm = false;
  std::string scoring_func;
  std::string topk_method;
  float swiglu_limit_exp = 0.0f;
  float swiglu_limit_shexp = 0.0f;
  int hc_mult = 0;
  int hc_sinkhorn_iters = 0;
  float hc_eps = 0.0f;
  int ssm_d_conv = 0;
  int kda_num_heads = 0;
  int kda_head_dim = 0;
  float kda_gate_lower_bound = 0.0f;
  int q_lora_rank = 0;
  int kv_lora_rank = 0;
  int qk_nope_head_dim = 0;
  int qk_rope_head_dim = 0;
  int v_head_dim = 0;
  bool mla_use_nope = false;
  int idx_n_head = 0;
  int idx_key_dim = 0;
  int idx_kpool = 0;
  int idx_top_k = 0;
  bool idx_kpool_select_tail = false;
  int num_nextn_predict_layers = 0;
  std::uint32_t state_abi_version = 0;
  std::string runtime_profile;
  int max_ctx = 0;
  int prefill_chunk = 0;
  Glm5ActDtype act_dtype = Glm5ActDtype::Unspecified;
  Glm5KvFormat kv_format = Glm5KvFormat::Unspecified;
  Glm5IndexerFormat indexer_format = Glm5IndexerFormat::Unspecified;
  Glm5KdaStateDtype kda_state_dtype = Glm5KdaStateDtype::Unspecified;
  Glm5WeightBacking weight_backing = Glm5WeightBacking::Unspecified;
  bool mtp_enabled = false;
  std::uint64_t persona_key = 0;
  std::string persona_fingerprint;
  std::string cache_namespace;

#if __cplusplus >= 202002L
  bool operator==(const Glm5CacheIdentity&) const = default;
#else
  bool operator==(const Glm5CacheIdentity& o) const noexcept {
    return manifest_sha256 == o.manifest_sha256 && shard_count == o.shard_count &&
           source_format == o.source_format && checkpoint_verified == o.checkpoint_verified &&
           layer_schedule_sha256 == o.layer_schedule_sha256 &&
           effective_config_sha256 == o.effective_config_sha256 && n_layers == o.n_layers &&
           n_embd == o.n_embd && n_head == o.n_head && vocab_size == o.vocab_size &&
           max_position_embeddings == o.max_position_embeddings && norm_rms_eps == o.norm_rms_eps &&
           norm_eps == o.norm_eps && n_ff == o.n_ff && n_layer_dense_lead == o.n_layer_dense_lead &&
           n_expert == o.n_expert && n_expert_used == o.n_expert_used && n_expert_shared == o.n_expert_shared &&
           expert_weights_scale == o.expert_weights_scale && expert_weights_norm == o.expert_weights_norm &&
           scoring_func == o.scoring_func && topk_method == o.topk_method &&
           swiglu_limit_exp == o.swiglu_limit_exp && swiglu_limit_shexp == o.swiglu_limit_shexp &&
           hc_mult == o.hc_mult && hc_sinkhorn_iters == o.hc_sinkhorn_iters && hc_eps == o.hc_eps &&
           ssm_d_conv == o.ssm_d_conv && kda_num_heads == o.kda_num_heads && kda_head_dim == o.kda_head_dim &&
           kda_gate_lower_bound == o.kda_gate_lower_bound && q_lora_rank == o.q_lora_rank &&
           kv_lora_rank == o.kv_lora_rank && qk_nope_head_dim == o.qk_nope_head_dim &&
           qk_rope_head_dim == o.qk_rope_head_dim && v_head_dim == o.v_head_dim &&
           mla_use_nope == o.mla_use_nope && idx_n_head == o.idx_n_head && idx_key_dim == o.idx_key_dim &&
           idx_kpool == o.idx_kpool && idx_top_k == o.idx_top_k &&
           idx_kpool_select_tail == o.idx_kpool_select_tail &&
           num_nextn_predict_layers == o.num_nextn_predict_layers &&
           state_abi_version == o.state_abi_version && runtime_profile == o.runtime_profile &&
           max_ctx == o.max_ctx && prefill_chunk == o.prefill_chunk && act_dtype == o.act_dtype &&
           kv_format == o.kv_format && indexer_format == o.indexer_format &&
           kda_state_dtype == o.kda_state_dtype && weight_backing == o.weight_backing &&
           mtp_enabled == o.mtp_enabled && persona_key == o.persona_key &&
           persona_fingerprint == o.persona_fingerprint && cache_namespace == o.cache_namespace;
  }
  bool operator!=(const Glm5CacheIdentity& o) const noexcept { return !(*this == o); }
#endif
  void validate() const;
  bool is_valid() const noexcept;
  // Index hash ONLY (never used without validate()/is_valid() + operator== + exact token prefix).
  std::uint64_t hash() const noexcept;
  // Canonical 64-hex SHA-256 over GLM state ABI + validated effective config + layer schedule + distinct formats
  // (suitable for #821 BackendStateIdentity::family_state_fingerprint).
  std::string family_state_fingerprint() const;
  static Glm5CacheIdentity from_config(const Glm5Config& cfg,
                                       const Glm5VerifiedCheckpoint& checkpoint,
                                       const Glm5CacheProfile& profile);
};

// Cached prefix snapshot metadata & #827 exact-prefix fail-closed gate.
struct Glm5PrefixSnapshotMeta {
  Glm5CacheIdentity identity;
  std::vector<std::int32_t> prefix_tokens;
  std::array<std::uint8_t, 32> prefix_sha256{};
  bool has_media = false;
  bool has_logits = false;
};

std::array<std::uint8_t, 32> sha256_token_prefix(std::span<const std::int32_t> tokens) noexcept;
// Index hash ONLY (never used for equality without exact std::equal on prefix_tokens).
std::uint64_t hash_token_prefix(std::span<const std::int32_t> tokens) noexcept;
Glm5PrefixSnapshotMeta make_prefix_snapshot_meta(const Glm5CacheIdentity& identity,
                                                 std::vector<std::int32_t> prefix_tokens,
                                                 bool has_logits,
                                                 bool has_media = false);
// Unambiguous live disk-backed GGUF prefix reuse gate: requires DiskBackedOpenSet backing,
// exact identity/effective-config/prefix match, and live revalidation of open_set.
bool glm5_can_reuse_prefix(const Glm5PrefixSnapshotMeta& cached,
                           const Glm5CacheIdentity& req_identity,
                           const Glm5GgufSet& open_set,
                           std::span<const std::int32_t> req_tokens,
                           bool req_has_media = false) noexcept;

// Metadata-only prefix reuse comparison STRICTLY for verified immutable resident snapshots
// (weight_backing == Glm5WeightBacking::ImmutableResident). Fails closed (false) on any
// DiskBackedOpenSet identity (including anything constructed by from_gguf_set()).
bool glm5_can_reuse_resident_prefix(const Glm5PrefixSnapshotMeta& cached,
                                    const Glm5CacheIdentity& req_identity,
                                    std::span<const std::int32_t> req_tokens,
                                    bool req_has_media = false) noexcept;

}  // namespace ingine::glm5
