#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ingine::model::deepseek {

enum class GgufSchemaKind {
  Unknown,
  SchemaA_Engram,  // deepseek41.engram.* + blk.{1,14}.engram_embd/wkv/q/k
  SchemaB_Ple,     // deepseek41.ple.* + per_layer_token_embd + blk.{1,14}.engram_{kv,gate}
};

enum class DeepSeekVariant {
  Unknown,
  BaseV41Flash,  // arch = deepseek41 (40 layers)
  DSparkMtp,     // arch = dflash (3 MTP layers)
};

struct YarnRopeConfig {
  std::string type = "yarn";
  float theta = 10000.0f;
  float factor = 16.0f;
  float beta_fast = 32.0f;
  float beta_slow = 1.0f;
  uint32_t original_max_position_embeddings = 65536;
};

// Static architectural configuration for DeepSeek-V4.1-Flash and DSpark MTP.
struct DeepSeekV41Config {
  std::string architecture = "deepseek41";
  GgufSchemaKind schema_kind = GgufSchemaKind::Unknown;
  DeepSeekVariant variant = DeepSeekVariant::BaseV41Flash;
  bool abliterated = false;

  // Backbone dimensions.
  int32_t vocab_size = 129280;
  int32_t hidden_size = 5120;
  int32_t moe_intermediate_size = 2304;
  int32_t num_hidden_layers = 40;
  int32_t num_attention_heads = 64;
  int32_t num_key_value_heads = 1;
  int32_t head_dim = 512;
  int32_t qk_rope_head_dim = 64;
  int32_t q_lora_rank = 1280;
  int32_t o_lora_rank = 1024;
  int32_t o_groups = 8;
  float swiglu_limit = 10.0f;
  double rms_norm_eps = 1e-20;
  uint32_t max_position_embeddings = 1048576;

  // Special tokens.
  int32_t bos_token_id = 0;
  int32_t eos_token_id = 1;
  int32_t pad_token_id = 2;
  int32_t image_token_id = 129264;

  // MoE routing.
  int32_t n_routed_experts = 384;
  int32_t n_shared_experts = 1;
  int32_t num_experts_per_tok = 6;
  std::string scoring_func = "sqrtsoftplus";
  int32_t expert_gating_func = 4;  // GGML/llama.cpp enum for sqrt(softplus)
  bool norm_topk_prob = true;
  float routed_scaling_factor = 1.5f;

  // RoPE + CSA + Lightning Indexer.
  int32_t sliding_window = 128;
  float compress_rope_theta = 160000.0f;
  YarnRopeConfig yarn;
  std::vector<int32_t> compress_ratios;
  std::vector<int32_t> kv_source_layer_ids = {2, 8, 14, 20};
  std::vector<int32_t> index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
  int32_t index_n_heads = 32;
  int32_t index_head_dim = 128;
  int32_t index_topk = 512;
  int32_t candidate_source_layer_id = 20;
  int32_t candidate_topk_blocks = 2048;
  int32_t candidate_block_size = 8;

  // Hyper-Connections.
  int32_t hc_mult = 4;
  int32_t hc_sinkhorn_iters = 20;
  float hc_eps = 1e-6f;

  // Engram (N-gram PLE lookup).
  std::vector<int32_t> engram_layer_ids = {1, 14};
  std::vector<uint64_t> engram_num_embeddings = {384006168ULL, 384016682ULL};
  int32_t engram_max_ngram_size = 4;
  int64_t engram_vocab_size = 16000000;
  int32_t engram_n_heads = 8;
  int32_t engram_head_dim = 256;
  int32_t engram_pad_token_id = 2;
  int32_t engram_compressed_vocab_size = 99092;

  // Optional DSpark MTP metadata.
  int32_t num_nextn_predict_layers = 3;
  int32_t dspark_block_size = 5;
  int32_t dspark_noise_token_id = 128799;
  std::vector<int32_t> dspark_target_layer_ids = {37, 38, 39};
  int32_t dspark_markov_rank = 256;
  int32_t dspark_n_routed_experts = 128;
  int32_t dspark_num_experts_per_tok = 3;

  // GGUF-embedded Engram hash parameters (populated when reading GGUF).
  std::vector<int64_t> gguf_engram_multipliers;
  std::vector<int64_t> gguf_engram_primes;
  std::vector<int64_t> gguf_engram_offsets;
  std::vector<int32_t> gguf_engram_token_map;

  static DeepSeekV41Config default_base();

  bool validate(std::string* err = nullptr) const;
  bool uses_compressed_rope(int32_t layer_idx) const;
  float rope_freq_base_for_layer(int32_t layer_idx) const;
  uint32_t rope_orig_ctx_for_layer(int32_t layer_idx) const;
  bool is_kv_source_layer(int32_t layer_idx) const;
  bool is_index_source_layer(int32_t layer_idx) const;
  bool is_engram_layer(int32_t layer_idx) const;
  int32_t engram_slot_index(int32_t layer_idx) const;
  uint64_t candidate_activation_tokens() const;

  static bool parse_hf_config_json(const std::string& json_text, DeepSeekV41Config* out, std::string* err);
  static bool load_hf_config_file(const std::string& path, DeepSeekV41Config* out, std::string* err);
};

}  // namespace ingine::model::deepseek
