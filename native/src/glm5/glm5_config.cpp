#include "glm5/glm5_config.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace ingine::glm5 {
namespace {

using Json = nlohmann::json;

Json read_json_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open JSON file: " + path.string());
  return Json::parse(in);
}

void mix_bytes(std::uint64_t& h, const void* data, std::size_t n) noexcept {
  const auto* p = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < n; ++i) {
    h ^= std::uint64_t(p[i]);
    h *= 1099511628211ull;
  }
}

bool is_lower_hex_64(std::string_view s) noexcept {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool is_visible_ascii(std::string_view s) noexcept {
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (c < 0x21u || c > 0x7Eu) return false;
  }
  return true;
}

bool is_printable_optional(std::string_view s) noexcept {
  for (unsigned char c : s) {
    if (c < 0x20u || c > 0x7Eu) return false;
  }
  return true;
}

void push_u32_le(std::vector<std::uint8_t>& buf, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

void push_i32_le(std::vector<std::uint8_t>& buf, std::int32_t v) {
  push_u32_le(buf, static_cast<std::uint32_t>(v));
}

void push_u64_le(std::vector<std::uint8_t>& buf, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

void push_str_len_prefixed(std::vector<std::uint8_t>& buf, std::string_view s) {
  push_u64_le(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

std::uint32_t float_to_canonical_u32(float v) noexcept {
  if (v == 0.0f) return 0u;
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

void push_f32_canonical(std::vector<std::uint8_t>& buf, float v) {
  push_u32_le(buf, float_to_canonical_u32(v));
}

void push_bool_u8(std::vector<std::uint8_t>& buf, bool v) {
  buf.push_back(v ? 1u : 0u);
}

struct EffectiveConfigHashInputs {
  const std::array<std::uint8_t, 32>& layer_schedule_sha256;
  int n_layers;
  int n_embd;
  int n_head;
  int vocab_size;
  int max_position_embeddings;
  float norm_rms_eps;
  float norm_eps;
  int q_lora_rank;
  int kv_lora_rank;
  int qk_nope_head_dim;
  int qk_rope_head_dim;
  int v_head_dim;
  bool mla_use_nope;
  int ssm_d_conv;
  int kda_num_heads;
  int kda_head_dim;
  float kda_gate_lower_bound;
  int n_expert;
  int n_expert_used;
  int n_expert_shared;
  int n_layer_dense_lead;
  int n_ff;
  float expert_weights_scale;
  bool expert_weights_norm;
  std::string_view scoring_func;
  std::string_view topk_method;
  float swiglu_limit_exp;
  float swiglu_limit_shexp;
  int idx_n_head;
  int idx_key_dim;
  int idx_top_k;
  int idx_kpool;
  bool idx_kpool_select_tail;
  int hc_mult;
  int hc_sinkhorn_iters;
  float hc_eps;
  int num_nextn_predict_layers;
};

std::array<std::uint8_t, 32> compute_effective_config_sha256_impl(const EffectiveConfigHashInputs& in) {
  std::vector<std::uint8_t> buf;
  static constexpr std::string_view kDomain = "INGINE_GLM5_EFFECTIVE_CONFIG_V1\n";
  buf.reserve(256);
  buf.insert(buf.end(), kDomain.begin(), kDomain.end());
  buf.insert(buf.end(), in.layer_schedule_sha256.begin(), in.layer_schedule_sha256.end());
  push_i32_le(buf, in.n_layers);
  push_i32_le(buf, in.n_embd);
  push_i32_le(buf, in.n_head);
  push_i32_le(buf, in.vocab_size);
  push_i32_le(buf, in.max_position_embeddings);
  push_f32_canonical(buf, in.norm_rms_eps);
  push_f32_canonical(buf, in.norm_eps);
  push_i32_le(buf, in.q_lora_rank);
  push_i32_le(buf, in.kv_lora_rank);
  push_i32_le(buf, in.qk_nope_head_dim);
  push_i32_le(buf, in.qk_rope_head_dim);
  push_i32_le(buf, in.v_head_dim);
  push_bool_u8(buf, in.mla_use_nope);
  push_i32_le(buf, in.ssm_d_conv);
  push_i32_le(buf, in.kda_num_heads);
  push_i32_le(buf, in.kda_head_dim);
  push_f32_canonical(buf, in.kda_gate_lower_bound);
  push_i32_le(buf, in.n_expert);
  push_i32_le(buf, in.n_expert_used);
  push_i32_le(buf, in.n_expert_shared);
  push_i32_le(buf, in.n_layer_dense_lead);
  push_i32_le(buf, in.n_ff);
  push_f32_canonical(buf, in.expert_weights_scale);
  push_bool_u8(buf, in.expert_weights_norm);
  push_str_len_prefixed(buf, in.scoring_func);
  push_str_len_prefixed(buf, in.topk_method);
  push_f32_canonical(buf, in.swiglu_limit_exp);
  push_f32_canonical(buf, in.swiglu_limit_shexp);
  push_i32_le(buf, in.idx_n_head);
  push_i32_le(buf, in.idx_key_dim);
  push_i32_le(buf, in.idx_top_k);
  push_i32_le(buf, in.idx_kpool);
  push_bool_u8(buf, in.idx_kpool_select_tail);
  push_i32_le(buf, in.hc_mult);
  push_i32_le(buf, in.hc_sinkhorn_iters);
  push_f32_canonical(buf, in.hc_eps);
  push_i32_le(buf, in.num_nextn_predict_layers);
  return sha256_bytes(buf.data(), buf.size());
}

std::array<std::uint8_t, 32> compute_effective_config_sha256_from_identity(const Glm5CacheIdentity& id) {
  return compute_effective_config_sha256_impl(EffectiveConfigHashInputs{
      id.layer_schedule_sha256,
      id.n_layers,
      id.n_embd,
      id.n_head,
      id.vocab_size,
      id.max_position_embeddings,
      id.norm_rms_eps,
      id.norm_eps,
      id.q_lora_rank,
      id.kv_lora_rank,
      id.qk_nope_head_dim,
      id.qk_rope_head_dim,
      id.v_head_dim,
      id.mla_use_nope,
      id.ssm_d_conv,
      id.kda_num_heads,
      id.kda_head_dim,
      id.kda_gate_lower_bound,
      id.n_expert,
      id.n_expert_used,
      id.n_expert_shared,
      id.n_layer_dense_lead,
      id.n_ff,
      id.expert_weights_scale,
      id.expert_weights_norm,
      id.scoring_func,
      id.topk_method,
      id.swiglu_limit_exp,
      id.swiglu_limit_shexp,
      id.idx_n_head,
      id.idx_key_dim,
      id.idx_top_k,
      id.idx_kpool,
      id.idx_kpool_select_tail,
      id.hc_mult,
      id.hc_sinkhorn_iters,
      id.hc_eps,
      id.num_nextn_predict_layers,
  });
}

std::array<std::uint8_t, 32> compute_layer_schedule_sha256(const Glm5Config& cfg) {
  std::vector<std::uint8_t> buf;
  static constexpr std::string_view kDomain = "INGINE_GLM5_LAYER_SCHEDULE_V1\n";
  buf.insert(buf.end(), kDomain.begin(), kDomain.end());
  push_i32_le(buf, cfg.n_layers);
  for (int il = 0; il < cfg.n_layers; ++il) {
    push_i32_le(buf, cfg.n_head_kv_per_layer[static_cast<std::size_t>(il)]);
    push_i32_le(buf, cfg.n_ff_exp_per_layer[static_cast<std::size_t>(il)]);
    buf.push_back(cfg.is_indexer_full(il) ? 1u : 0u);
  }
  return sha256_bytes(buf.data(), buf.size());
}

template <typename T>
void mix_pod(std::uint64_t& h, const T& v) noexcept {
  mix_bytes(h, &v, sizeof(T));
}

void mix_str(std::uint64_t& h, std::string_view s) noexcept {
  const std::size_t len = s.size();
  mix_pod(h, len);
  if (len > 0) mix_bytes(h, s.data(), len);
}

int meta_int(const Glm5GgufMetadata& meta, const std::string& prefix, const std::string& key, int def) {
  const auto it = meta.find(prefix + key);
  if (it == meta.end()) return def;
  return static_cast<int>(it->second.as_i64());
}

float meta_float(const Glm5GgufMetadata& meta, const std::string& prefix, const std::string& key, float def) {
  const auto it = meta.find(prefix + key);
  if (it == meta.end()) return def;
  return static_cast<float>(it->second.as_f64());
}

bool meta_bool(const Glm5GgufMetadata& meta, const std::string& prefix, const std::string& key, bool def) {
  const auto it = meta.find(prefix + key);
  if (it == meta.end()) return def;
  return it->second.as_bool();
}

float meta_float_scalar_or_first(const Glm5GgufMetadata& meta, const std::string& prefix, const std::string& key,
                                 int trunk_layers, int raw_block_count, float def) {
  const auto it = meta.find(prefix + key);
  if (it == meta.end()) return def;
  if (it->second.is_array()) {
    const auto arr = it->second.as_f64_array();
    if (arr.empty()) throw std::invalid_argument(prefix + key + " array is empty");
    const std::size_t limit =
        (static_cast<int>(arr.size()) == raw_block_count && trunk_layers > 0)
            ? static_cast<std::size_t>(trunk_layers)
            : arr.size();
    const float first = static_cast<float>(arr[0]);
    for (std::size_t i = 1; i < limit; ++i) {
      if (static_cast<float>(arr[i]) != first) {
        throw std::invalid_argument(prefix + key + " has non-uniform per-layer values");
      }
    }
    return first;
  }
  return static_cast<float>(it->second.as_f64());
}

}  // namespace

int Glm5Config::num_kda_layers() const noexcept {
  int c = 0;
  for (int v : n_head_kv_per_layer) {
    if (v == 0) ++c;
  }
  return c;
}

int Glm5Config::num_dsa_layers() const noexcept {
  int c = 0;
  for (int v : n_head_kv_per_layer) {
    if (v != 0) ++c;
  }
  return c;
}

int Glm5Config::num_moe_layers() const noexcept {
  return n_layers > n_layer_dense_lead ? (n_layers - n_layer_dense_lead) : 0;
}

void Glm5Config::validate() const {
  if (source_format != "hf" && source_format != "gguf") {
    throw std::invalid_argument("Glm5Config: unsupported source_format '" + source_format + "'");
  }
  if (n_embd <= 0) throw std::invalid_argument("Glm5Config: n_embd must be positive");
  if (n_layers <= 0) throw std::invalid_argument("Glm5Config: n_layers must be positive");
  if (n_head <= 0) throw std::invalid_argument("Glm5Config: n_head must be positive");
  if (vocab_size <= 0) throw std::invalid_argument("Glm5Config: vocab_size must be positive");
  if (max_position_embeddings <= 0) {
    throw std::invalid_argument("Glm5Config: max_position_embeddings must be positive");
  }
  if (!std::isfinite(norm_rms_eps) || !(norm_rms_eps > 0.0f)) {
    throw std::invalid_argument("Glm5Config: norm_rms_eps must be finite and positive");
  }
  if (!std::isfinite(norm_eps) || !(norm_eps > 0.0f)) {
    throw std::invalid_argument("Glm5Config: norm_eps must be finite and positive");
  }
  if (static_cast<int>(n_head_kv_per_layer.size()) != n_layers) {
    throw std::invalid_argument("Glm5Config: n_head_kv_per_layer length != n_layers");
  }
  if (static_cast<int>(n_ff_exp_per_layer.size()) != n_layers) {
    throw std::invalid_argument("Glm5Config: n_ff_exp_per_layer length != n_layers");
  }
  if (!idx_full_per_layer.empty() && static_cast<int>(idx_full_per_layer.size()) != n_layers) {
    throw std::invalid_argument("Glm5Config: idx_full_per_layer length != n_layers");
  }
  if (!mla_use_nope || qk_rope_head_dim != 0) {
    throw std::invalid_argument("Glm5Config: GLM-5.3-Flash requires nope-only MLA (mla_use_nope=true, qk_rope_head_dim=0)");
  }
  if (q_lora_rank <= 0 || kv_lora_rank <= 0 || qk_nope_head_dim <= 0 || v_head_dim <= 0) {
    throw std::invalid_argument("Glm5Config: MLA dimensions must be positive");
  }
  if (kda_num_heads <= 0 || kda_head_dim <= 0 || ssm_d_conv < 2) {
    throw std::invalid_argument("Glm5Config: KDA heads/head_dim/conv_kernel invalid");
  }
  if (!(kda_gate_lower_bound < 0.0f) || !std::isfinite(kda_gate_lower_bound)) {
    throw std::invalid_argument("Glm5Config: kda_gate_lower_bound must be finite and negative");
  }
  if (hc_mult < 1 || hc_sinkhorn_iters < 1 || !std::isfinite(hc_eps) || !(hc_eps > 0.0f)) {
    throw std::invalid_argument("Glm5Config: invalid hyper_connection configuration");
  }
  if (n_layer_dense_lead < 0 || n_layer_dense_lead > n_layers) {
    throw std::invalid_argument("Glm5Config: invalid n_layer_dense_lead");
  }
  if (n_ff <= 0) {
    throw std::invalid_argument("Glm5Config: n_ff must be positive");
  }
  if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert || n_expert_shared < 0) {
    throw std::invalid_argument("Glm5Config: invalid n_expert / n_expert_used / n_expert_shared");
  }
  if (!std::isfinite(expert_weights_scale) || !(expert_weights_scale > 0.0f)) {
    throw std::invalid_argument("Glm5Config: expert_weights_scale must be finite and positive");
  }
  if (scoring_func != "sigmoid" || topk_method != "noaux_tc") {
    throw std::invalid_argument("Glm5Config: unsupported MoE routing (expected sigmoid + noaux_tc)");
  }
  if (!std::isfinite(swiglu_limit_exp) || !(swiglu_limit_exp > 0.0f) || !std::isfinite(swiglu_limit_shexp) ||
      !(swiglu_limit_shexp > 0.0f)) {
    throw std::invalid_argument("Glm5Config: swiglu limits must be finite and positive");
  }
  if (idx_n_head <= 0 || idx_key_dim <= 0 || idx_kpool <= 0 || idx_top_k <= 0 || (idx_top_k % idx_kpool) != 0) {
    throw std::invalid_argument("Glm5Config: invalid DSA k-pool indexer parameters");
  }
  if (num_nextn_predict_layers < 0) {
    throw std::invalid_argument("Glm5Config: num_nextn_predict_layers must be non-negative");
  }
  for (int il = 0; il < n_layers; ++il) {
    if (n_head_kv_per_layer[static_cast<std::size_t>(il)] < 0) {
      throw std::invalid_argument("Glm5Config: negative n_head_kv_per_layer");
    }
    if (!is_kda_layer(il) && !is_indexer_full(il)) {
      throw std::invalid_argument("Glm5Config: shared (non-full) DSA indexer layer is not supported");
    }
    if (n_ff_exp_of(il) <= 0) {
      throw std::invalid_argument("Glm5Config: expert intermediate size must be positive");
    }
  }
}

std::array<std::uint8_t, 32> Glm5Config::layer_schedule_sha256() const {
  validate();
  return compute_layer_schedule_sha256(*this);
}

std::array<std::uint8_t, 32> Glm5Config::effective_config_sha256() const {
  validate();
  const auto sched = compute_layer_schedule_sha256(*this);
  return compute_effective_config_sha256_impl(EffectiveConfigHashInputs{
      sched,
      n_layers,
      n_embd,
      n_head,
      vocab_size,
      max_position_embeddings,
      norm_rms_eps,
      norm_eps,
      q_lora_rank,
      kv_lora_rank,
      qk_nope_head_dim,
      qk_rope_head_dim,
      v_head_dim,
      mla_use_nope,
      ssm_d_conv,
      kda_num_heads,
      kda_head_dim,
      kda_gate_lower_bound,
      n_expert,
      n_expert_used,
      n_expert_shared,
      n_layer_dense_lead,
      n_ff,
      expert_weights_scale,
      expert_weights_norm,
      scoring_func,
      topk_method,
      swiglu_limit_exp,
      swiglu_limit_shexp,
      idx_n_head,
      idx_key_dim,
      idx_top_k,
      idx_kpool,
      idx_kpool_select_tail,
      hc_mult,
      hc_sinkhorn_iters,
      hc_eps,
      num_nextn_predict_layers,
  });
}

Glm5Config Glm5Config::from_hf_json(const Json& root) {
  if (!root.is_object()) throw std::invalid_argument("HF config.json must be a JSON object");

  // Validate top-level architecture / model_type if present.
  if (root.contains("architectures") && root["architectures"].is_array() && !root["architectures"].empty()) {
    bool found = false;
    for (const auto& a : root["architectures"]) {
      if (a.is_string() && a.get<std::string>() == "Glm5NextForConditionalGeneration") found = true;
    }
    if (!found) {
      throw std::invalid_argument("HF config.json architecture is not Glm5NextForConditionalGeneration");
    }
  }
  if (root.contains("model_type") && root["model_type"].is_string()) {
    const std::string mt = root["model_type"].get<std::string>();
    if (mt != "glm5_next" && mt != "glm5_next_text" && mt != "glm5-next") {
      throw std::invalid_argument("HF config.json unsupported model_type: " + mt);
    }
  }

  const Json& tc = root.contains("text_config") && root["text_config"].is_object() ? root["text_config"] : root;
  if (tc.contains("model_type") && tc["model_type"].is_string()) {
    const std::string mt = tc["model_type"].get<std::string>();
    if (mt != "glm5_next_text" && mt != "glm5_next" && mt != "glm5-next") {
      throw std::invalid_argument("HF text_config unsupported model_type: " + mt);
    }
  }

  Glm5Config cfg;
  cfg.source_format = "hf";
  cfg.model_name = root.value("_name_or_path", tc.value("model_type", std::string("glm5_next")));
  cfg.n_embd = tc.at("hidden_size").get<int>();
  cfg.n_layers = tc.at("num_hidden_layers").get<int>();
  cfg.n_head = tc.at("num_attention_heads").get<int>();
  cfg.vocab_size = tc.value("vocab_size", 154880);
  cfg.max_position_embeddings = tc.value("max_position_embeddings", 1048576);
  cfg.norm_rms_eps = tc.value("rms_norm_eps", 1e-5f);
  cfg.norm_eps = tc.value("layer_norm_eps", cfg.norm_rms_eps);

  cfg.q_lora_rank = tc.value("q_lora_rank", 1536);
  cfg.kv_lora_rank = tc.value("kv_lora_rank", 512);
  cfg.qk_nope_head_dim = tc.value("qk_nope_head_dim", 256);
  cfg.qk_rope_head_dim = tc.value("qk_rope_head_dim", 0);
  cfg.v_head_dim = tc.value("v_head_dim", 256);
  cfg.mla_use_nope = tc.value("mla_use_nope", cfg.qk_rope_head_dim == 0);

  // KDA parameters appear nested under linear_attn_config (zai-org) OR flat (autotrust E192).
  if (tc.contains("linear_attn_config") && tc["linear_attn_config"].is_object()) {
    const Json& lac = tc["linear_attn_config"];
    cfg.kda_num_heads = lac.value("num_heads", cfg.n_head);
    cfg.kda_head_dim = lac.value("head_dim", 128);
    cfg.ssm_d_conv = lac.value("short_conv_kernel_size", 4);
    cfg.kda_gate_lower_bound = lac.value("gate_lower_bound", -5.0f);
  } else {
    cfg.kda_num_heads = tc.value("linear_num_heads", cfg.n_head);
    cfg.kda_head_dim = tc.value("linear_head_dim", 128);
    cfg.ssm_d_conv = tc.value("linear_conv_kernel_dim", 4);
    cfg.kda_gate_lower_bound = tc.value("linear_lower_bound", -5.0f);
  }

  const int n_kv = tc.value("num_key_value_heads", cfg.n_head);
  if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
    const auto& lt = tc["layer_types"];
    if (static_cast<int>(lt.size()) != cfg.n_layers) {
      throw std::invalid_argument("HF text_config.layer_types length mismatch");
    }
    cfg.n_head_kv_per_layer.reserve(static_cast<std::size_t>(cfg.n_layers));
    for (const auto& entry : lt) {
      const std::string s = entry.get<std::string>();
      if (s == "linear_attention") {
        cfg.n_head_kv_per_layer.push_back(0);
      } else if (s == "deepseek_sparse_attention" || s == "full_attention") {
        cfg.n_head_kv_per_layer.push_back(n_kv);
      } else {
        throw std::invalid_argument("HF config unsupported layer_type: " + s);
      }
    }
  } else {
    cfg.n_head_kv_per_layer.assign(static_cast<std::size_t>(cfg.n_layers), 0);
    for (int il = 3; il < cfg.n_layers; il += 4) cfg.n_head_kv_per_layer[static_cast<std::size_t>(il)] = n_kv;
  }

  cfg.n_expert = tc.value("n_routed_experts", 288);
  cfg.n_expert_used = tc.value("num_experts_per_tok", 8);
  cfg.n_expert_shared = tc.value("n_shared_experts", 1);
  cfg.n_layer_dense_lead = tc.value("first_k_dense_replace", 3);
  cfg.n_ff = tc.value("intermediate_size", 12288);
  const int moe_inter = tc.value("moe_intermediate_size", 2048);
  cfg.n_ff_exp_per_layer.assign(static_cast<std::size_t>(cfg.n_layers), moe_inter);
  if (tc.contains("mlp_layer_types") && tc["mlp_layer_types"].is_array()) {
    const auto& mlt = tc["mlp_layer_types"];
    if (static_cast<int>(mlt.size()) != cfg.n_layers) {
      throw std::invalid_argument("HF text_config.mlp_layer_types length mismatch");
    }
    for (int il = 0; il < cfg.n_layers; ++il) {
      const std::string t = mlt[static_cast<std::size_t>(il)].get<std::string>();
      const bool expect_dense = (il < cfg.n_layer_dense_lead);
      if ((t == "dense") != expect_dense && (t != "sparse" || expect_dense)) {
        throw std::invalid_argument("HF mlp_layer_types disagrees with first_k_dense_replace at layer " +
                                    std::to_string(il));
      }
    }
  }
  cfg.expert_weights_scale = tc.value("routed_scaling_factor", 2.5f);
  cfg.expert_weights_norm = tc.value("norm_topk_prob", true);
  cfg.scoring_func = tc.value("scoring_func", std::string("sigmoid"));
  cfg.topk_method = tc.value("topk_method", std::string("noaux_tc"));
  cfg.swiglu_limit_exp = tc.value("swiglu_limit", 10.0f);
  cfg.swiglu_limit_shexp = cfg.swiglu_limit_exp;

  cfg.idx_n_head = tc.value("index_n_heads", 32);
  cfg.idx_key_dim = tc.value("index_head_dim", 128);
  cfg.idx_top_k = tc.value("index_topk", 2048);
  cfg.idx_kpool = tc.value("index_kpool", 4);
  cfg.idx_kpool_select_tail = tc.value("index_kpool_always_select_tail", true);
  if (tc.contains("indexer_types") && tc["indexer_types"].is_array()) {
    cfg.idx_full_per_layer.clear();
    for (const auto& entry : tc["indexer_types"]) {
      cfg.idx_full_per_layer.push_back(entry.is_string() && entry.get<std::string>() == "full");
    }
  } else {
    cfg.idx_full_per_layer.assign(static_cast<std::size_t>(cfg.n_layers), true);
  }

  if (tc.contains("mhc") && !tc["mhc"].get<bool>()) {
    throw std::invalid_argument("HF config: mhc=false is unsupported for glm5_next");
  }
  cfg.hc_mult = tc.value("hc_mult", 4);
  cfg.hc_sinkhorn_iters = tc.value("hc_sinkhorn_iters", 20);
  cfg.hc_eps = tc.value("hc_eps", 1e-6f);
  cfg.num_nextn_predict_layers = tc.value("num_nextn_predict_layers", 1);

  if (tc.contains("eos_token_id")) {
    cfg.eos_token_ids.clear();
    if (tc["eos_token_id"].is_array()) {
      for (const auto& v : tc["eos_token_id"]) cfg.eos_token_ids.push_back(v.get<std::int32_t>());
    } else if (tc["eos_token_id"].is_number_integer()) {
      cfg.eos_token_ids.push_back(tc["eos_token_id"].get<std::int32_t>());
    }
  }

  cfg.validate();
  return cfg;
}

Glm5Config Glm5Config::from_hf_file(const std::filesystem::path& config_json_path) {
  return from_hf_json(read_json_file(config_json_path));
}

Glm5Config Glm5Config::from_hf_dir(const std::filesystem::path& model_dir) {
  return from_hf_file(model_dir / "config.json");
}

Glm5Config Glm5Config::from_gguf_metadata(const Glm5GgufMetadata& meta) {
  const auto arch_it = meta.find("general.architecture");
  if (arch_it == meta.end() ||
      (arch_it->second.as_string() != "glm5-next" && arch_it->second.as_string() != "glm5next")) {
    throw std::invalid_argument("GGUF general.architecture is not glm5-next");
  }
  const std::string arch_prefix = arch_it->second.as_string() + ".";
  Glm5Config cfg;
  cfg.source_format = "gguf";
  if (const auto name_it = meta.find("general.name"); name_it != meta.end() && name_it->second.is_string()) {
    cfg.model_name = name_it->second.as_string();
  }
  cfg.n_embd = meta_int(meta, arch_prefix, "embedding_length", 4096);
  const int raw_block_count = meta_int(meta, arch_prefix, "block_count", 45);
  const int nextn_layers = meta_int(meta, arch_prefix, "nextn_predict_layers", 0);
  if (nextn_layers < 0) {
    throw std::invalid_argument("GGUF " + arch_prefix + "nextn_predict_layers must be non-negative");
  }
  if (raw_block_count <= nextn_layers) {
    throw std::invalid_argument("GGUF " + arch_prefix + "block_count must exceed nextn_predict_layers");
  }
  cfg.num_nextn_predict_layers = nextn_layers;
  cfg.n_layers = raw_block_count - nextn_layers;
  cfg.n_head = meta_int(meta, arch_prefix, "attention.head_count", 64);
  cfg.kda_num_heads = cfg.n_head;

  if (const auto v_it = meta.find(arch_prefix + "vocab_size"); v_it != meta.end()) {
    cfg.vocab_size = static_cast<int>(v_it->second.as_i64());
  } else if (const auto t_it = meta.find("tokenizer.ggml.tokens"); t_it != meta.end() && t_it->second.is_array()) {
    cfg.vocab_size = static_cast<int>(t_it->second.as_string_array().size());
  }
  cfg.max_position_embeddings = meta_int(meta, arch_prefix, "context_length", 1048576);

  cfg.qk_nope_head_dim = meta_int(meta, arch_prefix, "attention.key_length_mla", 256);
  cfg.v_head_dim = meta_int(meta, arch_prefix, "attention.value_length_mla", 256);
  cfg.q_lora_rank = meta_int(meta, arch_prefix, "attention.q_lora_rank", 1536);
  cfg.kv_lora_rank = meta_int(meta, arch_prefix, "attention.kv_lora_rank", 512);
  cfg.qk_rope_head_dim = meta_int(meta, arch_prefix, "rope.dimension_count", 0);
  cfg.mla_use_nope = (cfg.qk_rope_head_dim == 0);

  if (const auto kl_it = meta.find(arch_prefix + "attention.key_length"); kl_it != meta.end()) {
    const int kl = static_cast<int>(kl_it->second.as_i64());
    if (kl != cfg.kv_lora_rank) {
      throw std::invalid_argument("GGUF " + arch_prefix +
                                  "attention.key_length != kv_lora_rank (rope tail unsupported)");
    }
  }

  cfg.ssm_d_conv = meta_int(meta, arch_prefix, "ssm.conv_kernel", 4);
  cfg.kda_head_dim = meta_int(meta, arch_prefix, "kda.head_dim", 128);
  cfg.kda_gate_lower_bound = meta_float(meta, arch_prefix, "kda.gate_lower_bound", -5.0f);

  cfg.n_expert = meta_int(meta, arch_prefix, "expert_count", 288);
  cfg.n_expert_used = meta_int(meta, arch_prefix, "expert_used_count", 8);
  cfg.n_expert_shared = meta_int(meta, arch_prefix, "expert_shared_count", 1);
  cfg.n_layer_dense_lead = meta_int(meta, arch_prefix, "leading_dense_block_count", 3);
  cfg.n_ff = meta_int(meta, arch_prefix, "feed_forward_length", 12288);
  cfg.expert_weights_scale = meta_float(meta, arch_prefix, "expert_weights_scale", 1.0f);
  cfg.expert_weights_norm = meta_bool(meta, arch_prefix, "expert_weights_norm", false);
  if (const auto gf_it = meta.find(arch_prefix + "expert_gating_func"); gf_it != meta.end()) {
    const int gf = static_cast<int>(gf_it->second.as_i64());
    cfg.scoring_func = (gf == 2) ? "sigmoid" : ("gating_func_" + std::to_string(gf));
  }

  if (const auto ff_it = meta.find(arch_prefix + "expert_feed_forward_length"); ff_it != meta.end()) {
    if (ff_it->second.is_array()) {
      const auto arr = ff_it->second.as_i64_array();
      if (static_cast<int>(arr.size()) != cfg.n_layers && static_cast<int>(arr.size()) != raw_block_count) {
        throw std::invalid_argument("GGUF " + arch_prefix + "expert_feed_forward_length length mismatch");
      }
      cfg.n_ff_exp_per_layer.reserve(static_cast<std::size_t>(cfg.n_layers));
      for (int i = 0; i < cfg.n_layers; ++i) {
        cfg.n_ff_exp_per_layer.push_back(static_cast<int>(arr[static_cast<std::size_t>(i)]));
      }
    } else {
      cfg.n_ff_exp_per_layer.assign(static_cast<std::size_t>(cfg.n_layers),
                                    static_cast<int>(ff_it->second.as_i64()));
    }
  } else {
    cfg.n_ff_exp_per_layer.assign(static_cast<std::size_t>(cfg.n_layers), 2048);
  }

  if (const auto kv_it = meta.find(arch_prefix + "attention.head_count_kv"); kv_it != meta.end()) {
    if (kv_it->second.is_array()) {
      const auto arr = kv_it->second.as_i64_array();
      if (static_cast<int>(arr.size()) != cfg.n_layers && static_cast<int>(arr.size()) != raw_block_count) {
        throw std::invalid_argument("GGUF " + arch_prefix + "attention.head_count_kv length mismatch");
      }
      cfg.n_head_kv_per_layer.reserve(static_cast<std::size_t>(cfg.n_layers));
      for (int i = 0; i < cfg.n_layers; ++i) {
        cfg.n_head_kv_per_layer.push_back(static_cast<int>(arr[static_cast<std::size_t>(i)]));
      }
    } else {
      cfg.n_head_kv_per_layer.assign(static_cast<std::size_t>(cfg.n_layers),
                                     static_cast<int>(kv_it->second.as_i64()));
    }
  } else {
    cfg.n_head_kv_per_layer.assign(static_cast<std::size_t>(cfg.n_layers), 0);
  }

  cfg.idx_n_head = meta_int(meta, arch_prefix, "attention.indexer.head_count", 32);
  cfg.idx_key_dim = meta_int(meta, arch_prefix, "attention.indexer.key_length", 128);
  cfg.idx_top_k = meta_int(meta, arch_prefix, "attention.indexer.top_k", 2048);
  cfg.idx_kpool = meta_int(meta, arch_prefix, "attention.indexer.kpool", 4);
  cfg.idx_kpool_select_tail = meta_bool(meta, arch_prefix, "attention.indexer.kpool_select_tail", true);
  if (const auto idx_it = meta.find(arch_prefix + "attention.indexer.types");
      idx_it != meta.end() && idx_it->second.is_array()) {
    const auto arr = idx_it->second.as_i64_array();
    if (static_cast<int>(arr.size()) != cfg.n_layers && static_cast<int>(arr.size()) != raw_block_count) {
      throw std::invalid_argument("GGUF " + arch_prefix + "attention.indexer.types length mismatch");
    }
    cfg.idx_full_per_layer.reserve(static_cast<std::size_t>(cfg.n_layers));
    for (int i = 0; i < cfg.n_layers; ++i) {
      cfg.idx_full_per_layer.push_back(arr[static_cast<std::size_t>(i)] != 0);
    }
  } else {
    cfg.idx_full_per_layer.assign(static_cast<std::size_t>(cfg.n_layers), true);
  }

  cfg.hc_mult = meta_int(meta, arch_prefix, "hyper_connection.count", 4);
  cfg.hc_sinkhorn_iters = meta_int(meta, arch_prefix, "hyper_connection.sinkhorn_iterations", 20);
  cfg.hc_eps = meta_float(meta, arch_prefix, "hyper_connection.epsilon", 1e-6f);
  cfg.norm_rms_eps = meta_float(meta, arch_prefix, "attention.layer_norm_rms_epsilon", 1e-5f);
  cfg.norm_eps = meta_float(meta, arch_prefix, "attention.layer_norm_epsilon", 1e-5f);
  cfg.swiglu_limit_exp =
      meta_float_scalar_or_first(meta, arch_prefix, "swiglu_clamp_exp", cfg.n_layers, raw_block_count, 10.0f);
  cfg.swiglu_limit_shexp = meta_float_scalar_or_first(
      meta, arch_prefix, "swiglu_clamp_shexp", cfg.n_layers, raw_block_count, cfg.swiglu_limit_exp);

  cfg.validate();
  return cfg;
}

Glm5QuantSpec Glm5QuantSpec::from_hf_quant_config(const Json& qj) {
  if (!qj.is_object()) throw std::invalid_argument("hf_quant_config.json must be an object");
  Glm5QuantSpec spec;
  spec.quant_method = qj.value("quant_method", std::string{});
  const Json& inner = (qj.contains("quantization") && qj["quantization"].is_object()) ? qj["quantization"] : qj;
  if (spec.quant_method.empty() && qj.contains("producer") && qj["producer"].is_object()) {
    spec.quant_method = qj["producer"].value("name", std::string{});
  }
  spec.quant_algo = inner.value("quant_algo", std::string{});
  spec.kv_cache_quant_algo = inner.value("kv_cache_quant_algo", std::string{});
  spec.group_size = inner.value("group_size", 0);
  if (inner.contains("weight_block_size") && inner["weight_block_size"].is_array()) {
    for (const auto& x : inner["weight_block_size"]) spec.weight_block_size.push_back(x.get<int>());
  }
  if (inner.contains("exclude_modules") && inner["exclude_modules"].is_array()) {
    for (const auto& m : inner["exclude_modules"]) spec.exclude_modules.push_back(m.get<std::string>());
  }
  if (inner.contains("quantized_layers") && inner["quantized_layers"].is_object()) {
    for (const auto& item : inner["quantized_layers"].items()) {
      if (item.value().is_object() && item.value().contains("quant_algo")) {
        const std::string a = item.value()["quant_algo"].get<std::string>();
        spec.layer_algo_counts[a] += 1;
      }
    }
  }
  spec.mixed_precision = (spec.quant_algo == "MIXED_PRECISION" || spec.layer_algo_counts.size() > 1);
  if (spec.quant_algo.empty() && spec.layer_algo_counts.empty()) {
    throw std::invalid_argument("hf_quant_config.json lacks quant_algo and quantized_layers");
  }
  return spec;
}

Glm5QuantSpec Glm5QuantSpec::from_hf_config(const Json& cj) {
  Glm5QuantSpec spec;
  if (!cj.contains("quantization_config") || !cj["quantization_config"].is_object()) {
    spec.quant_algo = "BF16";
    return spec;
  }
  const Json& qc = cj["quantization_config"];
  spec.quant_method = qc.value("quant_method", std::string{});
  spec.quant_algo = qc.value("quant_algo", qc.value("fmt", spec.quant_method));
  if (qc.contains("weight_block_size") && qc["weight_block_size"].is_array()) {
    for (const auto& x : qc["weight_block_size"]) spec.weight_block_size.push_back(x.get<int>());
  }
  if (qc.contains("modules_to_not_convert") && qc["modules_to_not_convert"].is_array()) {
    for (const auto& m : qc["modules_to_not_convert"]) spec.exclude_modules.push_back(m.get<std::string>());
  }
  return spec;
}

Glm5QuantSpec Glm5QuantSpec::load_from_dir(const std::filesystem::path& model_dir) {
  const auto qpath = model_dir / "hf_quant_config.json";
  if (std::filesystem::is_regular_file(qpath)) {
    return from_hf_quant_config(read_json_file(qpath));
  }
  return from_hf_config(read_json_file(model_dir / "config.json"));
}

Glm5ResidencyEstimate estimate_residency(const Glm5Config& cfg, int max_ctx, std::size_t kv_elem_bytes,
                                           std::size_t idx_elem_bytes) {
  cfg.validate();
  if (max_ctx < 0) throw std::invalid_argument("max_ctx must be non-negative");
  Glm5ResidencyEstimate r;
  const std::uint64_t n_kda = static_cast<std::uint64_t>(cfg.num_kda_layers());
  const std::uint64_t n_dsa = static_cast<std::uint64_t>(cfg.num_dsa_layers());
  const std::uint64_t dk = static_cast<std::uint64_t>(cfg.kda_head_dim);
  const std::uint64_t nh = static_cast<std::uint64_t>(cfg.kda_num_heads);
  const std::uint64_t d_inner = static_cast<std::uint64_t>(cfg.kda_inner_dim());
  const std::uint64_t hist = static_cast<std::uint64_t>(cfg.ssm_d_conv - 1);

  r.kda_state_bytes = n_kda * nh * dk * dk * sizeof(float);
  r.kda_conv_bytes = n_kda * 3ull * hist * d_inner * sizeof(float);
  r.fixed_session_bytes = r.kda_state_bytes + r.kda_conv_bytes;

  const std::uint64_t ctx = static_cast<std::uint64_t>(max_ctx);
  r.dsa_latent_kv_bytes = ctx * n_dsa * static_cast<std::uint64_t>(cfg.kv_lora_rank) * kv_elem_bytes;
  const std::uint64_t idx_d = static_cast<std::uint64_t>(cfg.idx_key_dim);
  const std::uint64_t kpool = static_cast<std::uint64_t>(cfg.idx_kpool);
  const std::uint64_t idx_tokens_per_layer = ctx * 2ull + (ctx / kpool);
  r.dsa_indexer_bytes = n_dsa * idx_tokens_per_layer * idx_d * idx_elem_bytes;
  r.total_session_bytes = r.fixed_session_bytes + r.dsa_latent_kv_bytes + r.dsa_indexer_bytes;

  const std::uint64_t H = static_cast<std::uint64_t>(cfg.n_embd);
  const std::uint64_t V = static_cast<std::uint64_t>(cfg.vocab_size);
  r.non_expert_params = 2ull * V * H;
  for (int il = 0; il < cfg.n_layers; ++il) {
    if (cfg.is_dense_ffn_layer(il)) {
      r.non_expert_params += 3ull * H * static_cast<std::uint64_t>(cfg.n_ff);
    } else {
      const std::uint64_t ff_exp = static_cast<std::uint64_t>(cfg.n_ff_exp_of(il));
      r.routed_expert_params += 3ull * static_cast<std::uint64_t>(cfg.n_expert) * H * ff_exp;
      r.non_expert_params += 3ull * static_cast<std::uint64_t>(cfg.n_expert_shared) * H * ff_exp;
      r.non_expert_params += static_cast<std::uint64_t>(cfg.n_expert) * H;
    }
    if (cfg.is_kda_layer(il)) {
      r.non_expert_params += 4ull * H * d_inner + 4ull * dk * (H + d_inner);
    } else {
      r.non_expert_params += H * static_cast<std::uint64_t>(cfg.q_lora_rank) +
                             static_cast<std::uint64_t>(cfg.q_lora_rank) * static_cast<std::uint64_t>(cfg.n_head) *
                                 static_cast<std::uint64_t>(cfg.qk_nope_head_dim) +
                             H * static_cast<std::uint64_t>(cfg.kv_lora_rank) +
                             static_cast<std::uint64_t>(cfg.n_head) * static_cast<std::uint64_t>(cfg.kv_lora_rank) *
                                 (static_cast<std::uint64_t>(cfg.qk_nope_head_dim) +
                                  static_cast<std::uint64_t>(cfg.v_head_dim)) +
                             static_cast<std::uint64_t>(cfg.n_head) * static_cast<std::uint64_t>(cfg.v_head_dim) * H;
    }
  }
  r.total_params = r.non_expert_params + r.routed_expert_params;
  return r;
}

bool is_valid(Glm5ActDtype v) noexcept {
  return v == Glm5ActDtype::BF16 || v == Glm5ActDtype::FP16 || v == Glm5ActDtype::FP32;
}

bool is_valid(Glm5KvFormat v) noexcept {
  return v == Glm5KvFormat::BF16 || v == Glm5KvFormat::FP16 || v == Glm5KvFormat::FP8_E4M3 ||
         v == Glm5KvFormat::Q4_0;
}

bool is_valid(Glm5IndexerFormat v) noexcept {
  return v == Glm5IndexerFormat::BF16 || v == Glm5IndexerFormat::FP16 || v == Glm5IndexerFormat::FP8_E4M3 ||
         v == Glm5IndexerFormat::FP32;
}

bool is_valid(Glm5KdaStateDtype v) noexcept { return v == Glm5KdaStateDtype::FP32; }

bool is_valid(Glm5WeightBacking v) noexcept {
  return v == Glm5WeightBacking::DiskBackedOpenSet || v == Glm5WeightBacking::ImmutableResident;
}

const char* to_string(Glm5ActDtype v) noexcept {
  switch (v) {
    case Glm5ActDtype::BF16: return "bf16";
    case Glm5ActDtype::FP16: return "fp16";
    case Glm5ActDtype::FP32: return "fp32";
    default: return "unspecified";
  }
}

const char* to_string(Glm5KvFormat v) noexcept {
  switch (v) {
    case Glm5KvFormat::BF16: return "bf16";
    case Glm5KvFormat::FP16: return "fp16";
    case Glm5KvFormat::FP8_E4M3: return "fp8_e4m3";
    case Glm5KvFormat::Q4_0: return "q4_0";
    default: return "unspecified";
  }
}

const char* to_string(Glm5IndexerFormat v) noexcept {
  switch (v) {
    case Glm5IndexerFormat::BF16: return "bf16";
    case Glm5IndexerFormat::FP16: return "fp16";
    case Glm5IndexerFormat::FP8_E4M3: return "fp8_e4m3";
    case Glm5IndexerFormat::FP32: return "fp32";
    default: return "unspecified";
  }
}

const char* to_string(Glm5KdaStateDtype v) noexcept {
  switch (v) {
    case Glm5KdaStateDtype::FP32: return "fp32";
    default: return "unspecified";
  }
}

const char* to_string(Glm5WeightBacking v) noexcept {
  switch (v) {
    case Glm5WeightBacking::DiskBackedOpenSet: return "disk_backed_open_set";
    case Glm5WeightBacking::ImmutableResident: return "immutable_resident";
    default: return "unspecified";
  }
}

void Glm5VerifiedCheckpoint::validate() const {
  if (!verified) {
    throw std::invalid_argument("Glm5VerifiedCheckpoint: checkpoint digests must be explicitly verified");
  }
  if (!is_nonzero_sha256(manifest_sha256)) {
    throw std::invalid_argument("Glm5VerifiedCheckpoint: manifest_sha256 must not be all-zero");
  }
  if (shard_count == 0) {
    throw std::invalid_argument("Glm5VerifiedCheckpoint: shard_count must be positive");
  }
  if (source_format != "gguf" && source_format != "safetensors") {
    throw std::invalid_argument("Glm5VerifiedCheckpoint: unsupported source_format '" + source_format + "'");
  }
  if (!::ingine::glm5::is_valid(weight_backing)) {
    throw std::invalid_argument("Glm5VerifiedCheckpoint: weight_backing must be explicitly specified");
  }
}

bool Glm5VerifiedCheckpoint::is_valid() const noexcept {
  return verified && is_nonzero_sha256(manifest_sha256) && shard_count > 0 &&
         (source_format == "gguf" || source_format == "safetensors") &&
         ::ingine::glm5::is_valid(weight_backing);
}

Glm5VerifiedCheckpoint Glm5VerifiedCheckpoint::from_gguf_set(
    const Glm5GgufSet& set,
    const std::map<std::string, std::array<std::uint8_t, 32>>& expected_by_filename) {
  Glm5VerifiedCheckpoint cp;
  cp.manifest_sha256 = set.verify_digests(expected_by_filename);
  cp.shard_count = static_cast<std::uint32_t>(set.shards().size());
  cp.source_format = "gguf";
  cp.weight_backing = Glm5WeightBacking::DiskBackedOpenSet;
  cp.verified = true;
  cp.validate();
  return cp;
}

Glm5VerifiedCheckpoint Glm5VerifiedCheckpoint::from_verified_digest(
    const std::array<std::uint8_t, 32>& manifest_sha256, std::uint32_t shard_count, std::string source_format,
    Glm5WeightBacking weight_backing) {
  Glm5VerifiedCheckpoint cp;
  cp.manifest_sha256 = manifest_sha256;
  cp.shard_count = shard_count;
  cp.source_format = std::move(source_format);
  cp.weight_backing = weight_backing;
  cp.verified = true;
  cp.validate();
  return cp;
}

void Glm5CacheIdentity::validate() const {
  if (!checkpoint_verified || !is_nonzero_sha256(manifest_sha256) || shard_count == 0 ||
      (source_format != "gguf" && source_format != "safetensors")) {
    throw std::invalid_argument("Glm5CacheIdentity: verified non-zero checkpoint identity is required");
  }
  if (!is_nonzero_sha256(layer_schedule_sha256)) {
    throw std::invalid_argument("Glm5CacheIdentity: layer_schedule_sha256 must not be all-zero");
  }
  if (!is_nonzero_sha256(effective_config_sha256)) {
    throw std::invalid_argument("Glm5CacheIdentity: effective_config_sha256 must not be all-zero");
  }
  if (n_layers <= 0 || n_embd <= 0 || n_head <= 0 || vocab_size <= 0 || max_position_embeddings <= 0 ||
      n_ff <= 0 || n_layer_dense_lead < 0 || n_layer_dense_lead > n_layers || n_expert <= 0 ||
      n_expert_used <= 0 || n_expert_used > n_expert || n_expert_shared < 0 || hc_mult < 1 ||
      hc_sinkhorn_iters < 1 || ssm_d_conv < 2 || kda_num_heads <= 0 || kda_head_dim <= 0 ||
      q_lora_rank <= 0 || kv_lora_rank <= 0 || qk_nope_head_dim <= 0 || qk_rope_head_dim != 0 ||
      !mla_use_nope || v_head_dim <= 0 || idx_n_head <= 0 || idx_key_dim <= 0 || idx_kpool <= 0 ||
      idx_top_k <= 0 || (idx_top_k % idx_kpool) != 0 || num_nextn_predict_layers < 0) {
    throw std::invalid_argument("Glm5CacheIdentity: invalid GLM-5 model geometry");
  }
  if (!std::isfinite(norm_rms_eps) || !(norm_rms_eps > 0.0f) || !std::isfinite(norm_eps) || !(norm_eps > 0.0f) ||
      !std::isfinite(hc_eps) || !(hc_eps > 0.0f) || !std::isfinite(kda_gate_lower_bound) ||
      !(kda_gate_lower_bound < 0.0f) || !std::isfinite(expert_weights_scale) || !(expert_weights_scale > 0.0f) ||
      !std::isfinite(swiglu_limit_exp) || !(swiglu_limit_exp > 0.0f) || !std::isfinite(swiglu_limit_shexp) ||
      !(swiglu_limit_shexp > 0.0f)) {
    throw std::invalid_argument("Glm5CacheIdentity: invalid GLM-5 numeric hyperparameters");
  }
  if (scoring_func != "sigmoid" || topk_method != "noaux_tc") {
    throw std::invalid_argument("Glm5CacheIdentity: unsupported MoE routing (expected sigmoid + noaux_tc)");
  }
  if (mtp_enabled && num_nextn_predict_layers <= 0) {
    throw std::invalid_argument("Glm5CacheIdentity: mtp_enabled requires num_nextn_predict_layers > 0");
  }
  if (effective_config_sha256 != compute_effective_config_sha256_from_identity(*this)) {
    throw std::invalid_argument("Glm5CacheIdentity: effective_config_sha256 mismatches config fields");
  }
  if (state_abi_version != kGlm5StateAbiVersion) {
    throw std::invalid_argument("Glm5CacheIdentity: unsupported state_abi_version " +
                                std::to_string(state_abi_version));
  }
  if (!is_visible_ascii(runtime_profile)) {
    throw std::invalid_argument("Glm5CacheIdentity: runtime_profile must be non-empty visible ASCII");
  }
  if (max_ctx <= 0 || max_ctx > max_position_embeddings) {
    throw std::invalid_argument("Glm5CacheIdentity: max_ctx must be in [1, max_position_embeddings] (got " +
                                std::to_string(max_ctx) + ")");
  }
  if (prefill_chunk <= 0) {
    throw std::invalid_argument("Glm5CacheIdentity: prefill_chunk must be positive (got " +
                                std::to_string(prefill_chunk) + ")");
  }
  if (!::ingine::glm5::is_valid(act_dtype)) {
    throw std::invalid_argument("Glm5CacheIdentity: act_dtype must be specified and valid");
  }
  if (!::ingine::glm5::is_valid(kv_format)) {
    throw std::invalid_argument("Glm5CacheIdentity: kv_format must be specified and valid");
  }
  if (!::ingine::glm5::is_valid(indexer_format)) {
    throw std::invalid_argument("Glm5CacheIdentity: indexer_format must be specified and valid");
  }
  if (!::ingine::glm5::is_valid(kda_state_dtype)) {
    throw std::invalid_argument("Glm5CacheIdentity: kda_state_dtype must be specified and valid");
  }
  if (!::ingine::glm5::is_valid(weight_backing)) {
    throw std::invalid_argument("Glm5CacheIdentity: weight_backing must be specified and valid");
  }
  if (persona_key == 0) {
    if (!persona_fingerprint.empty()) {
      throw std::invalid_argument("Glm5CacheIdentity: persona_fingerprint must be empty when persona_key == 0");
    }
  } else {
    if (!is_lower_hex_64(persona_fingerprint)) {
      throw std::invalid_argument(
          "Glm5CacheIdentity: persona_fingerprint must be 64 lowercase hex chars when persona_key != 0");
    }
  }
  if (!is_printable_optional(cache_namespace)) {
    throw std::invalid_argument("Glm5CacheIdentity: cache_namespace contains non-printable control characters");
  }
}

bool Glm5CacheIdentity::is_valid() const noexcept {
  try {
    validate();
    return true;
  } catch (...) {
    return false;
  }
}

std::uint64_t Glm5CacheIdentity::hash() const noexcept {
  std::uint64_t h = 14695981039346656037ull;
  mix_bytes(h, manifest_sha256.data(), manifest_sha256.size());
  mix_pod(h, shard_count);
  mix_str(h, source_format);
  mix_pod(h, checkpoint_verified);
  mix_bytes(h, layer_schedule_sha256.data(), layer_schedule_sha256.size());
  mix_bytes(h, effective_config_sha256.data(), effective_config_sha256.size());
  mix_pod(h, n_layers);
  mix_pod(h, n_embd);
  mix_pod(h, n_head);
  mix_pod(h, vocab_size);
  mix_pod(h, max_position_embeddings);
  mix_pod(h, float_to_canonical_u32(norm_rms_eps));
  mix_pod(h, float_to_canonical_u32(norm_eps));
  mix_pod(h, n_ff);
  mix_pod(h, n_layer_dense_lead);
  mix_pod(h, n_expert);
  mix_pod(h, n_expert_used);
  mix_pod(h, n_expert_shared);
  mix_pod(h, float_to_canonical_u32(expert_weights_scale));
  mix_pod(h, expert_weights_norm);
  mix_str(h, scoring_func);
  mix_str(h, topk_method);
  mix_pod(h, float_to_canonical_u32(swiglu_limit_exp));
  mix_pod(h, float_to_canonical_u32(swiglu_limit_shexp));
  mix_pod(h, hc_mult);
  mix_pod(h, hc_sinkhorn_iters);
  mix_pod(h, float_to_canonical_u32(hc_eps));
  mix_pod(h, ssm_d_conv);
  mix_pod(h, kda_num_heads);
  mix_pod(h, kda_head_dim);
  mix_pod(h, float_to_canonical_u32(kda_gate_lower_bound));
  mix_pod(h, q_lora_rank);
  mix_pod(h, kv_lora_rank);
  mix_pod(h, qk_nope_head_dim);
  mix_pod(h, qk_rope_head_dim);
  mix_pod(h, v_head_dim);
  mix_pod(h, mla_use_nope);
  mix_pod(h, idx_n_head);
  mix_pod(h, idx_key_dim);
  mix_pod(h, idx_kpool);
  mix_pod(h, idx_top_k);
  mix_pod(h, idx_kpool_select_tail);
  mix_pod(h, num_nextn_predict_layers);
  mix_pod(h, state_abi_version);
  mix_str(h, runtime_profile);
  mix_pod(h, max_ctx);
  mix_pod(h, prefill_chunk);
  mix_pod(h, act_dtype);
  mix_pod(h, kv_format);
  mix_pod(h, indexer_format);
  mix_pod(h, kda_state_dtype);
  mix_pod(h, weight_backing);
  mix_pod(h, mtp_enabled);
  mix_pod(h, persona_key);
  mix_str(h, persona_fingerprint);
  mix_str(h, cache_namespace);
  return h;
}

std::string Glm5CacheIdentity::family_state_fingerprint() const {
  validate();
  std::vector<std::uint8_t> buf;
  static constexpr std::string_view kDomain = "INGINE_GLM5_STATE_FINGERPRINT_V2\n";
  buf.insert(buf.end(), kDomain.begin(), kDomain.end());
  push_u32_le(buf, state_abi_version);
  push_str_len_prefixed(buf, source_format);
  push_u32_le(buf, shard_count);
  push_str_len_prefixed(buf, runtime_profile);
  push_i32_le(buf, max_ctx);
  push_i32_le(buf, prefill_chunk);
  push_u32_le(buf, static_cast<std::uint32_t>(act_dtype));
  push_u32_le(buf, static_cast<std::uint32_t>(kv_format));
  push_u32_le(buf, static_cast<std::uint32_t>(indexer_format));
  push_u32_le(buf, static_cast<std::uint32_t>(kda_state_dtype));
  push_u32_le(buf, static_cast<std::uint32_t>(weight_backing));
  push_bool_u8(buf, mtp_enabled);
  buf.insert(buf.end(), layer_schedule_sha256.begin(), layer_schedule_sha256.end());
  buf.insert(buf.end(), effective_config_sha256.begin(), effective_config_sha256.end());
  push_i32_le(buf, n_layers);
  push_i32_le(buf, n_embd);
  push_i32_le(buf, n_head);
  push_i32_le(buf, vocab_size);
  push_i32_le(buf, max_position_embeddings);
  push_f32_canonical(buf, norm_rms_eps);
  push_f32_canonical(buf, norm_eps);
  push_i32_le(buf, n_ff);
  push_i32_le(buf, n_layer_dense_lead);
  push_i32_le(buf, n_expert);
  push_i32_le(buf, n_expert_used);
  push_i32_le(buf, n_expert_shared);
  push_f32_canonical(buf, expert_weights_scale);
  push_bool_u8(buf, expert_weights_norm);
  push_str_len_prefixed(buf, scoring_func);
  push_str_len_prefixed(buf, topk_method);
  push_f32_canonical(buf, swiglu_limit_exp);
  push_f32_canonical(buf, swiglu_limit_shexp);
  push_i32_le(buf, hc_mult);
  push_i32_le(buf, hc_sinkhorn_iters);
  push_f32_canonical(buf, hc_eps);
  push_i32_le(buf, ssm_d_conv);
  push_i32_le(buf, kda_num_heads);
  push_i32_le(buf, kda_head_dim);
  push_f32_canonical(buf, kda_gate_lower_bound);
  push_i32_le(buf, q_lora_rank);
  push_i32_le(buf, kv_lora_rank);
  push_i32_le(buf, qk_nope_head_dim);
  push_i32_le(buf, qk_rope_head_dim);
  push_i32_le(buf, v_head_dim);
  push_bool_u8(buf, mla_use_nope);
  push_i32_le(buf, idx_n_head);
  push_i32_le(buf, idx_key_dim);
  push_i32_le(buf, idx_kpool);
  push_i32_le(buf, idx_top_k);
  push_bool_u8(buf, idx_kpool_select_tail);
  push_i32_le(buf, num_nextn_predict_layers);
  return sha256_to_hex(sha256_bytes(buf.data(), buf.size()));
}

Glm5CacheIdentity Glm5CacheIdentity::from_config(const Glm5Config& cfg,
                                                 const Glm5VerifiedCheckpoint& checkpoint,
                                                 const Glm5CacheProfile& profile) {
  cfg.validate();
  checkpoint.validate();
  if ((cfg.source_format == "gguf" && checkpoint.source_format != "gguf") ||
      (cfg.source_format == "hf" && checkpoint.source_format != "safetensors")) {
    throw std::invalid_argument("Glm5CacheIdentity: config source_format '" + cfg.source_format +
                                "' mismatches checkpoint source_format '" + checkpoint.source_format + "'");
  }
  if (profile.max_ctx <= 0 || profile.max_ctx > cfg.max_position_embeddings) {
    throw std::invalid_argument("Glm5CacheIdentity: max_ctx must be in [1, max_position_embeddings]");
  }
  if (profile.mtp_enabled && cfg.num_nextn_predict_layers <= 0) {
    throw std::invalid_argument("Glm5CacheIdentity: mtp_enabled requires num_nextn_predict_layers > 0");
  }

  Glm5CacheIdentity id;
  id.manifest_sha256 = checkpoint.manifest_sha256;
  id.shard_count = checkpoint.shard_count;
  id.source_format = checkpoint.source_format;
  id.checkpoint_verified = checkpoint.verified;
  id.layer_schedule_sha256 = compute_layer_schedule_sha256(cfg);
  id.effective_config_sha256 = cfg.effective_config_sha256();
  id.n_layers = cfg.n_layers;
  id.n_embd = cfg.n_embd;
  id.n_head = cfg.n_head;
  id.vocab_size = cfg.vocab_size;
  id.max_position_embeddings = cfg.max_position_embeddings;
  id.norm_rms_eps = cfg.norm_rms_eps;
  id.norm_eps = cfg.norm_eps;
  id.n_ff = cfg.n_ff;
  id.n_layer_dense_lead = cfg.n_layer_dense_lead;
  id.n_expert = cfg.n_expert;
  id.n_expert_used = cfg.n_expert_used;
  id.n_expert_shared = cfg.n_expert_shared;
  id.expert_weights_scale = cfg.expert_weights_scale;
  id.expert_weights_norm = cfg.expert_weights_norm;
  id.scoring_func = cfg.scoring_func;
  id.topk_method = cfg.topk_method;
  id.swiglu_limit_exp = cfg.swiglu_limit_exp;
  id.swiglu_limit_shexp = cfg.swiglu_limit_shexp;
  id.hc_mult = cfg.hc_mult;
  id.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters;
  id.hc_eps = cfg.hc_eps;
  id.ssm_d_conv = cfg.ssm_d_conv;
  id.kda_num_heads = cfg.kda_num_heads;
  id.kda_head_dim = cfg.kda_head_dim;
  id.kda_gate_lower_bound = cfg.kda_gate_lower_bound;
  id.q_lora_rank = cfg.q_lora_rank;
  id.kv_lora_rank = cfg.kv_lora_rank;
  id.qk_nope_head_dim = cfg.qk_nope_head_dim;
  id.qk_rope_head_dim = cfg.qk_rope_head_dim;
  id.v_head_dim = cfg.v_head_dim;
  id.mla_use_nope = cfg.mla_use_nope;
  id.idx_n_head = cfg.idx_n_head;
  id.idx_key_dim = cfg.idx_key_dim;
  id.idx_kpool = cfg.idx_kpool;
  id.idx_top_k = cfg.idx_top_k;
  id.idx_kpool_select_tail = cfg.idx_kpool_select_tail;
  id.num_nextn_predict_layers = cfg.num_nextn_predict_layers;
  id.state_abi_version = profile.state_abi_version;
  id.runtime_profile = profile.runtime_profile;
  id.max_ctx = profile.max_ctx;
  id.prefill_chunk = profile.prefill_chunk;
  id.act_dtype = profile.act_dtype;
  id.kv_format = profile.kv_format;
  id.indexer_format = profile.indexer_format;
  id.kda_state_dtype = profile.kda_state_dtype;
  id.weight_backing = checkpoint.weight_backing;
  id.mtp_enabled = profile.mtp_enabled;
  id.persona_key = profile.persona_key;
  id.persona_fingerprint = profile.persona_fingerprint;
  id.cache_namespace = profile.cache_namespace;
  id.validate();
  return id;
}

std::array<std::uint8_t, 32> sha256_token_prefix(std::span<const std::int32_t> tokens) noexcept {
  std::vector<std::uint8_t> buf;
  static constexpr std::string_view kDomain = "INGINE_GLM5_PREFIX_TOKENS_V1\n";
  buf.reserve(kDomain.size() + 8 + tokens.size() * 4);
  buf.insert(buf.end(), kDomain.begin(), kDomain.end());
  push_u64_le(buf, tokens.size());
  for (std::int32_t t : tokens) push_i32_le(buf, t);
  return sha256_bytes(buf.data(), buf.size());
}

std::uint64_t hash_token_prefix(std::span<const std::int32_t> tokens) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  const std::size_t n = tokens.size();
  mix_pod(h, n);
  if (!tokens.empty()) mix_bytes(h, tokens.data(), tokens.size_bytes());
  return h;
}

Glm5PrefixSnapshotMeta make_prefix_snapshot_meta(const Glm5CacheIdentity& identity,
                                                 std::vector<std::int32_t> prefix_tokens, bool has_logits,
                                                 bool has_media) {
  identity.validate();
  if (prefix_tokens.empty()) {
    throw std::invalid_argument("Glm5PrefixSnapshotMeta: prefix_tokens must not be empty");
  }
  if (prefix_tokens.size() > static_cast<std::size_t>(identity.max_ctx)) {
    throw std::invalid_argument("Glm5PrefixSnapshotMeta: prefix length exceeds identity.max_ctx");
  }
  Glm5PrefixSnapshotMeta meta;
  meta.identity = identity;
  meta.prefix_tokens = std::move(prefix_tokens);
  meta.prefix_sha256 = sha256_token_prefix(meta.prefix_tokens);
  meta.has_media = has_media;
  meta.has_logits = has_logits;
  return meta;
}

namespace {

bool glm5_metadata_and_prefix_match(const Glm5PrefixSnapshotMeta& cached, const Glm5CacheIdentity& req_identity,
                                    std::span<const std::int32_t> req_tokens, bool req_has_media) noexcept {
  if (!cached.identity.is_valid() || !req_identity.is_valid()) return false;
  if (!(cached.identity == req_identity)) return false;
  if (cached.has_media || req_has_media) return false;
  if (cached.prefix_tokens.empty()) return false;
  if (cached.prefix_tokens.size() > req_tokens.size()) return false;
  if (cached.prefix_tokens.size() > static_cast<std::size_t>(req_identity.max_ctx)) return false;
  if (cached.prefix_tokens.size() == req_tokens.size() && !cached.has_logits) return false;
  if (cached.prefix_sha256 != sha256_token_prefix(cached.prefix_tokens)) return false;
  return std::equal(cached.prefix_tokens.begin(), cached.prefix_tokens.end(), req_tokens.begin());
}

}  // namespace

bool glm5_can_reuse_prefix(const Glm5PrefixSnapshotMeta& cached, const Glm5CacheIdentity& req_identity,
                           const Glm5GgufSet& open_set, std::span<const std::int32_t> req_tokens,
                           bool req_has_media) noexcept {
  if (!glm5_metadata_and_prefix_match(cached, req_identity, req_tokens, req_has_media)) return false;
  if (req_identity.weight_backing != Glm5WeightBacking::DiskBackedOpenSet) return false;
  if (req_identity.source_format != "gguf") return false;
  if (open_set.shards().size() != req_identity.shard_count) return false;
  if (open_set.is_mutated() || !open_set.is_verified()) return false;
  try {
    return open_set.revalidate_verified() == req_identity.manifest_sha256;
  } catch (...) {
    return false;
  }
}

bool glm5_can_reuse_resident_prefix(const Glm5PrefixSnapshotMeta& cached, const Glm5CacheIdentity& req_identity,
                                    std::span<const std::int32_t> req_tokens, bool req_has_media) noexcept {
  if (cached.identity.weight_backing != Glm5WeightBacking::ImmutableResident ||
      req_identity.weight_backing != Glm5WeightBacking::ImmutableResident) {
    return false;
  }
  return glm5_metadata_and_prefix_match(cached, req_identity, req_tokens, req_has_media);
}

}  // namespace ingine::glm5
