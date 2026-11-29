#include "model/deepseek/config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <sstream>

namespace ingine::model::deepseek {
namespace {

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

std::vector<int32_t> default_compress_ratios() {
  std::vector<int32_t> out;
  out.reserve(43);
  out.push_back(0);
  out.push_back(0);
  for (int i = 2; i < 20; ++i) out.push_back(2);
  for (int i = 20; i < 40; ++i) out.push_back(1);
  for (int i = 0; i < 3; ++i) out.push_back(0);
  return out;
}

template <typename T>
void read_if(const nlohmann::json& j, const char* key, T* dst) {
  auto it = j.find(key);
  if (it != j.end() && !it->is_null()) *dst = it->get<T>();
}

void read_i32_vec(const nlohmann::json& j, const char* key, std::vector<int32_t>* dst) {
  auto it = j.find(key);
  if (it != j.end() && it->is_array()) *dst = it->get<std::vector<int32_t>>();
}

void read_u64_vec(const nlohmann::json& j, const char* key, std::vector<uint64_t>* dst) {
  auto it = j.find(key);
  if (it != j.end() && it->is_array()) *dst = it->get<std::vector<uint64_t>>();
}

bool contains_layer(const std::vector<int32_t>& ids, int32_t layer_idx) {
  return std::find(ids.begin(), ids.end(), layer_idx) != ids.end();
}

}  // namespace

DeepSeekV41Config DeepSeekV41Config::default_base() {
  DeepSeekV41Config cfg;
  cfg.compress_ratios = default_compress_ratios();
  return cfg;
}

bool DeepSeekV41Config::validate(std::string* err) const {
  if (vocab_size <= 0 || hidden_size <= 0 || moe_intermediate_size <= 0) {
    return fail(err, "DeepSeekV41Config: dimensions must be positive");
  }
  if (num_hidden_layers <= 0 || num_attention_heads <= 0 || num_key_value_heads <= 0) {
    return fail(err, "DeepSeekV41Config: layer/head counts must be positive");
  }
  if (head_dim <= 0 || qk_rope_head_dim <= 0 || qk_rope_head_dim > head_dim) {
    return fail(err, "DeepSeekV41Config: invalid head_dim / qk_rope_head_dim");
  }
  if (hc_mult != 4 || hc_sinkhorn_iters <= 0 || hc_eps <= 0.0f) {
    return fail(err, "DeepSeekV41Config: Hyper-Connections requires hc_mult == 4 and positive iters/eps");
  }
  if (rms_norm_eps <= 0.0) {
    return fail(err, "DeepSeekV41Config: rms_norm_eps must be positive");
  }
  if (static_cast<int32_t>(compress_ratios.size()) < num_hidden_layers) {
    return fail(err, "DeepSeekV41Config: compress_ratios shorter than num_hidden_layers");
  }
  if (variant == DeepSeekVariant::BaseV41Flash) {
    if (n_routed_experts <= 0 || num_experts_per_tok <= 0 || num_experts_per_tok > n_routed_experts) {
      return fail(err, "DeepSeekV41Config: invalid MoE expert counts");
    }
    if (engram_max_ngram_size < 2 || engram_n_heads <= 0 || engram_head_dim <= 0) {
      return fail(err, "DeepSeekV41Config: invalid Engram dimensions");
    }
    if (!engram_layer_ids.empty() && !engram_num_embeddings.empty() &&
        engram_layer_ids.size() != engram_num_embeddings.size()) {
      return fail(err, "DeepSeekV41Config: engram_layer_ids and engram_num_embeddings size mismatch");
    }
  } else if (variant == DeepSeekVariant::DSparkMtp) {
    if (dspark_block_size <= 0 || dspark_n_routed_experts <= 0 ||
        dspark_num_experts_per_tok <= 0 || dspark_num_experts_per_tok > dspark_n_routed_experts) {
      return fail(err, "DeepSeekV41Config: invalid DSpark MTP configuration");
    }
  } else {
    return fail(err, "DeepSeekV41Config: unknown model variant");
  }
  return true;
}

bool DeepSeekV41Config::uses_compressed_rope(int32_t layer_idx) const {
  if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= compress_ratios.size()) return false;
  return compress_ratios[static_cast<size_t>(layer_idx)] > 0;
}

float DeepSeekV41Config::rope_freq_base_for_layer(int32_t layer_idx) const {
  return uses_compressed_rope(layer_idx) ? compress_rope_theta : yarn.theta;
}

uint32_t DeepSeekV41Config::rope_orig_ctx_for_layer(int32_t layer_idx) const {
  return uses_compressed_rope(layer_idx) ? yarn.original_max_position_embeddings : 0U;
}

bool DeepSeekV41Config::is_kv_source_layer(int32_t layer_idx) const {
  return contains_layer(kv_source_layer_ids, layer_idx);
}

bool DeepSeekV41Config::is_index_source_layer(int32_t layer_idx) const {
  return contains_layer(index_source_layer_ids, layer_idx);
}

bool DeepSeekV41Config::is_engram_layer(int32_t layer_idx) const {
  return engram_slot_index(layer_idx) >= 0;
}

int32_t DeepSeekV41Config::engram_slot_index(int32_t layer_idx) const {
  for (size_t i = 0; i < engram_layer_ids.size(); ++i) {
    if (engram_layer_ids[i] == layer_idx) return static_cast<int32_t>(i);
  }
  return -1;
}

uint64_t DeepSeekV41Config::candidate_activation_tokens() const {
  if (candidate_topk_blocks <= 0 || candidate_block_size <= 0) return 0;
  return static_cast<uint64_t>(candidate_topk_blocks) * static_cast<uint64_t>(candidate_block_size);
}

bool DeepSeekV41Config::parse_hf_config_json(const std::string& json_text,
                                             DeepSeekV41Config* out,
                                             std::string* err) {
  if (!out) return fail(err, "DeepSeekV41Config::parse_hf_config_json: null output");
  nlohmann::json root;
  try {
    root = nlohmann::json::parse(json_text);
  } catch (const std::exception& e) {
    return fail(err, std::string("Invalid config JSON: ") + e.what());
  }
  if (!root.is_object()) return fail(err, "DeepSeek config root must be a JSON object");

  DeepSeekV41Config cfg = DeepSeekV41Config::default_base();

  // Support both HF wrapper config.json (nested text_config) and inference/config.json (flat).
  read_if(root, "bos_token_id", &cfg.bos_token_id);
  read_if(root, "eos_token_id", &cfg.eos_token_id);
  read_if(root, "pad_token_id", &cfg.pad_token_id);
  read_if(root, "image_token_id", &cfg.image_token_id);

  const nlohmann::json& tc =
      (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"] : root;

  read_if(tc, "vocab_size", &cfg.vocab_size);
  read_if(tc, "hidden_size", &cfg.hidden_size);
  read_if(tc, "dim", &cfg.hidden_size);
  read_if(tc, "moe_intermediate_size", &cfg.moe_intermediate_size);
  read_if(tc, "moe_inter_dim", &cfg.moe_intermediate_size);
  read_if(tc, "num_hidden_layers", &cfg.num_hidden_layers);
  read_if(tc, "n_layers", &cfg.num_hidden_layers);
  read_if(tc, "num_attention_heads", &cfg.num_attention_heads);
  read_if(tc, "n_heads", &cfg.num_attention_heads);
  read_if(tc, "num_key_value_heads", &cfg.num_key_value_heads);
  read_if(tc, "head_dim", &cfg.head_dim);
  read_if(tc, "qk_rope_head_dim", &cfg.qk_rope_head_dim);
  read_if(tc, "rope_head_dim", &cfg.qk_rope_head_dim);
  read_if(tc, "q_lora_rank", &cfg.q_lora_rank);
  read_if(tc, "o_lora_rank", &cfg.o_lora_rank);
  read_if(tc, "o_groups", &cfg.o_groups);
  read_if(tc, "swiglu_limit", &cfg.swiglu_limit);
  read_if(tc, "rms_norm_eps", &cfg.rms_norm_eps);
  read_if(tc, "norm_eps", &cfg.rms_norm_eps);
  read_if(tc, "max_position_embeddings", &cfg.max_position_embeddings);
  read_if(tc, "image_token_id", &cfg.image_token_id);

  read_if(tc, "n_routed_experts", &cfg.n_routed_experts);
  read_if(tc, "n_shared_experts", &cfg.n_shared_experts);
  read_if(tc, "num_experts_per_tok", &cfg.num_experts_per_tok);
  read_if(tc, "n_activated_experts", &cfg.num_experts_per_tok);
  read_if(tc, "scoring_func", &cfg.scoring_func);
  read_if(tc, "score_func", &cfg.scoring_func);
  read_if(tc, "norm_topk_prob", &cfg.norm_topk_prob);
  read_if(tc, "routed_scaling_factor", &cfg.routed_scaling_factor);
  read_if(tc, "route_scale", &cfg.routed_scaling_factor);
  cfg.expert_gating_func = (cfg.scoring_func == "sqrtsoftplus") ? 4 : 0;

  read_if(tc, "sliding_window", &cfg.sliding_window);
  read_if(tc, "window_size", &cfg.sliding_window);
  read_if(tc, "compress_rope_theta", &cfg.compress_rope_theta);
  read_i32_vec(tc, "compress_ratios", &cfg.compress_ratios);
  read_i32_vec(tc, "kv_source_layer_ids", &cfg.kv_source_layer_ids);
  read_i32_vec(tc, "kv_source_layers", &cfg.kv_source_layer_ids);
  read_i32_vec(tc, "index_source_layer_ids", &cfg.index_source_layer_ids);
  read_i32_vec(tc, "index_source_layers", &cfg.index_source_layer_ids);
  read_if(tc, "index_n_heads", &cfg.index_n_heads);
  read_if(tc, "index_head_dim", &cfg.index_head_dim);
  read_if(tc, "index_topk", &cfg.index_topk);
  read_if(tc, "candidate_source_layer_id", &cfg.candidate_source_layer_id);
  read_if(tc, "candidate_source_layer", &cfg.candidate_source_layer_id);
  read_if(tc, "candidate_topk_blocks", &cfg.candidate_topk_blocks);
  read_if(tc, "candidate_block_size", &cfg.candidate_block_size);

  read_if(tc, "rope_theta", &cfg.yarn.theta);
  read_if(tc, "original_seq_len", &cfg.yarn.original_max_position_embeddings);
  read_if(tc, "rope_factor", &cfg.yarn.factor);
  read_if(tc, "beta_fast", &cfg.yarn.beta_fast);
  read_if(tc, "beta_slow", &cfg.yarn.beta_slow);
  if (auto rs = tc.find("rope_scaling"); rs != tc.end() && rs->is_object()) {
    read_if(*rs, "rope_type", &cfg.yarn.type);
    read_if(*rs, "factor", &cfg.yarn.factor);
    read_if(*rs, "beta_fast", &cfg.yarn.beta_fast);
    read_if(*rs, "beta_slow", &cfg.yarn.beta_slow);
    read_if(*rs, "original_max_position_embeddings", &cfg.yarn.original_max_position_embeddings);
  }

  read_if(tc, "hc_mult", &cfg.hc_mult);
  read_if(tc, "hc_sinkhorn_iters", &cfg.hc_sinkhorn_iters);
  read_if(tc, "hc_eps", &cfg.hc_eps);

  read_i32_vec(tc, "engram_layer_ids", &cfg.engram_layer_ids);
  read_u64_vec(tc, "engram_num_embeddings", &cfg.engram_num_embeddings);
  read_if(tc, "engram_max_ngram_size", &cfg.engram_max_ngram_size);
  read_if(tc, "engram_vocab_size", &cfg.engram_vocab_size);
  read_if(tc, "engram_n_heads", &cfg.engram_n_heads);
  read_if(tc, "engram_head_dim", &cfg.engram_head_dim);
  read_if(tc, "engram_pad_token_id", &cfg.engram_pad_token_id);
  read_if(tc, "engram_pad_id", &cfg.engram_pad_token_id);
  read_if(tc, "engram_compressed_vocab_size", &cfg.engram_compressed_vocab_size);

  read_if(tc, "num_nextn_predict_layers", &cfg.num_nextn_predict_layers);
  read_if(tc, "n_mtp_layers", &cfg.num_nextn_predict_layers);
  read_if(tc, "dspark_block_size", &cfg.dspark_block_size);
  read_if(tc, "dspark_noise_token_id", &cfg.dspark_noise_token_id);
  read_i32_vec(tc, "dspark_target_layer_ids", &cfg.dspark_target_layer_ids);
  read_if(tc, "dspark_markov_rank", &cfg.dspark_markov_rank);
  read_if(tc, "dspark_n_routed_experts", &cfg.dspark_n_routed_experts);
  read_if(tc, "dspark_num_experts_per_tok", &cfg.dspark_num_experts_per_tok);
  read_if(tc, "dspark_n_activated_experts", &cfg.dspark_num_experts_per_tok);

  if (!cfg.validate(err)) return false;
  *out = std::move(cfg);
  return true;
}

bool DeepSeekV41Config::load_hf_config_file(const std::string& path,
                                            DeepSeekV41Config* out,
                                            std::string* err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return fail(err, "Cannot open DeepSeek config file: " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return parse_hf_config_json(ss.str(), out, err);
}

}  // namespace ingine::model::deepseek
