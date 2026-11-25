#include "model/deepseek/gguf_reader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <unordered_set>

namespace ingine::model::deepseek {
namespace fs = std::filesystem;

namespace {

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

constexpr uint32_t kGgufMagic = 0x46554747U;  // "GGUF" little-endian
constexpr uint64_t kMaxStrLen = 16ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMaxArrLen = 4ULL * 1024ULL * 1024ULL;

// GGUF metadata value types.
enum GgufValType : uint32_t {
  GGUF_TYPE_UINT8 = 0,
  GGUF_TYPE_INT8 = 1,
  GGUF_TYPE_UINT16 = 2,
  GGUF_TYPE_INT16 = 3,
  GGUF_TYPE_UINT32 = 4,
  GGUF_TYPE_INT32 = 5,
  GGUF_TYPE_FLOAT32 = 6,
  GGUF_TYPE_BOOL = 7,
  GGUF_TYPE_STRING = 8,
  GGUF_TYPE_ARRAY = 9,
  GGUF_TYPE_UINT64 = 10,
  GGUF_TYPE_INT64 = 11,
  GGUF_TYPE_FLOAT64 = 12,
};

template <typename T>
bool read_pod(std::ifstream& f, uint64_t file_size, T* out) {
  auto pos = f.tellg();
  if (pos < 0 || static_cast<uint64_t>(pos) + sizeof(T) > file_size) return false;
  return static_cast<bool>(f.read(reinterpret_cast<char*>(out), sizeof(T)));
}

bool read_gguf_str(std::ifstream& f, uint64_t file_size, std::string* out) {
  uint64_t len = 0;
  if (!read_pod(f, file_size, &len) || len > kMaxStrLen) return false;
  auto pos = f.tellg();
  if (pos < 0 || static_cast<uint64_t>(pos) + len > file_size) return false;
  out->resize(static_cast<size_t>(len));
  if (len > 0 && !f.read(out->data(), static_cast<std::streamsize>(len))) return false;
  return true;
}

bool read_scalar_into(std::ifstream& f, uint64_t file_size, uint32_t vtype, GgufKvEntry* out) {
  switch (vtype) {
    case GGUF_TYPE_UINT8: {
      uint8_t v = 0;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Uint64;
      out->u64 = v;
      out->i64 = v;
      return true;
    }
    case GGUF_TYPE_INT8: {
      int8_t v = 0;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Int64;
      out->i64 = v;
      out->u64 = static_cast<uint64_t>(v);
      return true;
    }
    case GGUF_TYPE_UINT16: {
      uint16_t v = 0;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Uint64;
      out->u64 = v;
      out->i64 = v;
      return true;
    }
    case GGUF_TYPE_INT16: {
      int16_t v = 0;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Int64;
      out->i64 = v;
      out->u64 = static_cast<uint64_t>(v);
      return true;
    }
    case GGUF_TYPE_UINT32: {
      uint32_t v = 0;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Uint64;
      out->u64 = v;
      out->i64 = v;
      return true;
    }
    case GGUF_TYPE_INT32: {
      int32_t v = 0;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Int64;
      out->i64 = v;
      out->u64 = static_cast<uint64_t>(v);
      return true;
    }
    case GGUF_TYPE_FLOAT32: {
      float v = 0.0f;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Float64;
      out->f64 = v;
      return true;
    }
    case GGUF_TYPE_BOOL: {
      uint8_t v = 0;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Bool;
      out->b = (v != 0);
      return true;
    }
    case GGUF_TYPE_UINT64: {
      uint64_t v = 0;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Uint64;
      out->u64 = v;
      out->i64 = static_cast<int64_t>(v);
      return true;
    }
    case GGUF_TYPE_INT64: {
      int64_t v = 0;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Int64;
      out->i64 = v;
      out->u64 = static_cast<uint64_t>(v);
      return true;
    }
    case GGUF_TYPE_FLOAT64: {
      double v = 0.0;
      if (!read_pod(f, file_size, &v)) return false;
      out->kind = GgufKvEntry::Kind::Float64;
      out->f64 = v;
      return true;
    }
    case GGUF_TYPE_STRING: {
      out->kind = GgufKvEntry::Kind::String;
      return read_gguf_str(f, file_size, &out->str);
    }
    default:
      return false;
  }
}

bool read_kv_value(std::ifstream& f, uint64_t file_size, uint32_t vtype, GgufKvEntry* out) {
  if (vtype != GGUF_TYPE_ARRAY) return read_scalar_into(f, file_size, vtype, out);

  uint32_t elem_type = 0;
  uint64_t arr_len = 0;
  if (!read_pod(f, file_size, &elem_type) || !read_pod(f, file_size, &arr_len)) return false;
  if (arr_len > kMaxArrLen) return false;

  switch (elem_type) {
    case GGUF_TYPE_STRING: {
      out->kind = GgufKvEntry::Kind::StringArray;
      out->str_arr.reserve(static_cast<size_t>(std::min<uint64_t>(arr_len, 4096ULL)));
      for (uint64_t i = 0; i < arr_len; ++i) {
        std::string s;
        if (!read_gguf_str(f, file_size, &s)) return false;
        out->str_arr.push_back(std::move(s));
      }
      return true;
    }
    case GGUF_TYPE_FLOAT32:
    case GGUF_TYPE_FLOAT64: {
      out->kind = GgufKvEntry::Kind::Float64Array;
      out->f64_arr.reserve(static_cast<size_t>(arr_len));
      for (uint64_t i = 0; i < arr_len; ++i) {
        GgufKvEntry tmp;
        if (!read_scalar_into(f, file_size, elem_type, &tmp)) return false;
        out->f64_arr.push_back(tmp.f64);
      }
      return true;
    }
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_BOOL: {
      out->kind = GgufKvEntry::Kind::Uint64Array;
      out->u64_arr.reserve(static_cast<size_t>(arr_len));
      for (uint64_t i = 0; i < arr_len; ++i) {
        GgufKvEntry tmp;
        if (!read_scalar_into(f, file_size, elem_type, &tmp)) return false;
        out->u64_arr.push_back(tmp.kind == GgufKvEntry::Kind::Bool ? (tmp.b ? 1ULL : 0ULL) : tmp.u64);
      }
      return true;
    }
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_INT16:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_INT64: {
      out->kind = GgufKvEntry::Kind::Int64Array;
      out->i64_arr.reserve(static_cast<size_t>(arr_len));
      for (uint64_t i = 0; i < arr_len; ++i) {
        GgufKvEntry tmp;
        if (!read_scalar_into(f, file_size, elem_type, &tmp)) return false;
        out->i64_arr.push_back(tmp.i64);
      }
      return true;
    }
    default:
      return false;
  }
}

const GgufKvEntry* find_kv(const std::unordered_map<std::string, GgufKvEntry>& kv,
                           const std::string& key) {
  auto it = kv.find(key);
  return it == kv.end() ? nullptr : &it->second;
}

bool get_i64(const std::unordered_map<std::string, GgufKvEntry>& kv,
             const std::string& key,
             int64_t* out) {
  const auto* e = find_kv(kv, key);
  if (!e) return false;
  if (e->kind == GgufKvEntry::Kind::Int64) { *out = e->i64; return true; }
  if (e->kind == GgufKvEntry::Kind::Uint64) { *out = static_cast<int64_t>(e->u64); return true; }
  return false;
}

bool get_f64(const std::unordered_map<std::string, GgufKvEntry>& kv,
             const std::string& key,
             double* out) {
  const auto* e = find_kv(kv, key);
  if (!e || e->kind != GgufKvEntry::Kind::Float64) return false;
  *out = e->f64;
  return true;
}

bool get_bool(const std::unordered_map<std::string, GgufKvEntry>& kv,
              const std::string& key,
              bool* out) {
  const auto* e = find_kv(kv, key);
  if (!e) return false;
  if (e->kind == GgufKvEntry::Kind::Bool) { *out = e->b; return true; }
  if (e->kind == GgufKvEntry::Kind::Uint64) { *out = (e->u64 != 0); return true; }
  return false;
}

bool get_str(const std::unordered_map<std::string, GgufKvEntry>& kv,
             const std::string& key,
             std::string* out) {
  const auto* e = find_kv(kv, key);
  if (!e || e->kind != GgufKvEntry::Kind::String) return false;
  *out = e->str;
  return true;
}

bool get_i64_vec(const std::unordered_map<std::string, GgufKvEntry>& kv,
                 const std::string& key,
                 std::vector<int64_t>* out) {
  const auto* e = find_kv(kv, key);
  if (!e) return false;
  if (e->kind == GgufKvEntry::Kind::Int64Array) { *out = e->i64_arr; return true; }
  if (e->kind == GgufKvEntry::Kind::Uint64Array) {
    out->clear();
    out->reserve(e->u64_arr.size());
    for (uint64_t u : e->u64_arr) out->push_back(static_cast<int64_t>(u));
    return true;
  }
  return false;
}

std::vector<int32_t> to_i32_vec(const std::vector<int64_t>& src) {
  std::vector<int32_t> out;
  out.reserve(src.size());
  for (int64_t v : src) out.push_back(static_cast<int32_t>(v));
  return out;
}

void read_i32_kv(const std::unordered_map<std::string, GgufKvEntry>& kv,
                 const std::string& key,
                 int32_t* dst) {
  int64_t v = 0;
  if (get_i64(kv, key, &v)) *dst = static_cast<int32_t>(v);
}

void read_u32_kv(const std::unordered_map<std::string, GgufKvEntry>& kv,
                 const std::string& key,
                 uint32_t* dst) {
  int64_t v = 0;
  if (get_i64(kv, key, &v) && v >= 0) *dst = static_cast<uint32_t>(v);
}

void read_f32_kv(const std::unordered_map<std::string, GgufKvEntry>& kv,
                 const std::string& key,
                 float* dst) {
  double v = 0.0;
  if (get_f64(kv, key, &v)) *dst = static_cast<float>(v);
}

bool apply_gguf_kv(const GgufPack& pack, DeepSeekV41Config* cfg, std::string* err) {
  const auto& kv = pack.kv;
  std::string arch;
  if (!get_str(kv, "general.architecture", &arch)) {
    return fail(err, "GGUF missing general.architecture");
  }
  *cfg = DeepSeekV41Config::default_base();
  cfg->architecture = arch;
  if (arch == "deepseek41") {
    cfg->variant = DeepSeekVariant::BaseV41Flash;
  } else if (arch == "dflash") {
    cfg->variant = DeepSeekVariant::DSparkMtp;
  } else {
    return fail(err, "Unsupported DeepSeek GGUF architecture: " + arch);
  }

  std::string gen_name;
  if (get_str(kv, "general.name", &gen_name)) {
    if (gen_name.find("abliterated") != std::string::npos ||
        gen_name.find("Abliterated") != std::string::npos) {
      cfg->abliterated = true;
    }
  }

  const std::string p = arch + ".";
  read_u32_kv(kv, p + "context_length", &cfg->max_position_embeddings);
  read_i32_kv(kv, p + "embedding_length", &cfg->hidden_size);
  read_i32_kv(kv, p + "block_count", &cfg->num_hidden_layers);
  read_i32_kv(kv, p + "attention.head_count", &cfg->num_attention_heads);
  read_i32_kv(kv, p + "attention.head_count_kv", &cfg->num_key_value_heads);
  read_i32_kv(kv, p + "attention.key_length", &cfg->head_dim);
  read_i32_kv(kv, p + "attention.q_lora_rank", &cfg->q_lora_rank);
  read_i32_kv(kv, p + "attention.output_lora_rank", &cfg->o_lora_rank);
  read_i32_kv(kv, p + "attention.output_group_count", &cfg->o_groups);
  read_i32_kv(kv, p + "attention.sliding_window", &cfg->sliding_window);
  read_f32_kv(kv, p + "attention.compress_rope_freq_base", &cfg->compress_rope_theta);
  read_i32_kv(kv, p + "attention.indexer.head_count", &cfg->index_n_heads);
  read_i32_kv(kv, p + "attention.indexer.key_length", &cfg->index_head_dim);
  read_i32_kv(kv, p + "attention.indexer.top_k", &cfg->index_topk);
  read_i32_kv(kv, p + "attention.indexer.candidate_source_layer", &cfg->candidate_source_layer_id);
  read_i32_kv(kv, p + "attention.indexer.candidate_top_k_blocks", &cfg->candidate_topk_blocks);
  read_i32_kv(kv, p + "attention.indexer.candidate_block_size", &cfg->candidate_block_size);

  double rms_eps = 0.0;
  if (get_f64(kv, p + "attention.layer_norm_rms_epsilon", &rms_eps)) cfg->rms_norm_eps = rms_eps;

  read_i32_kv(kv, p + "rope.dimension_count", &cfg->qk_rope_head_dim);
  read_f32_kv(kv, p + "rope.freq_base", &cfg->yarn.theta);
  read_f32_kv(kv, p + "rope.scaling.factor", &cfg->yarn.factor);
  read_u32_kv(kv, p + "rope.scaling.original_context_length",
              &cfg->yarn.original_max_position_embeddings);
  read_f32_kv(kv, p + "rope.scaling.yarn_beta_fast", &cfg->yarn.beta_fast);
  read_f32_kv(kv, p + "rope.scaling.yarn_beta_slow", &cfg->yarn.beta_slow);
  get_str(kv, p + "rope.scaling.type", &cfg->yarn.type);

  read_i32_kv(kv, p + "expert_count", cfg->variant == DeepSeekVariant::DSparkMtp
                                            ? &cfg->dspark_n_routed_experts
                                            : &cfg->n_routed_experts);
  read_i32_kv(kv, p + "expert_used_count", cfg->variant == DeepSeekVariant::DSparkMtp
                                                 ? &cfg->dspark_num_experts_per_tok
                                                 : &cfg->num_experts_per_tok);
  read_i32_kv(kv, p + "expert_shared_count", &cfg->n_shared_experts);
  read_i32_kv(kv, p + "expert_feed_forward_length", &cfg->moe_intermediate_size);
  read_i32_kv(kv, p + "expert_gating_func", &cfg->expert_gating_func);
  get_bool(kv, p + "expert_weights_norm", &cfg->norm_topk_prob);
  read_f32_kv(kv, p + "expert_weights_scale", &cfg->routed_scaling_factor);

  read_i32_kv(kv, p + "hyper_connection.count", &cfg->hc_mult);
  read_i32_kv(kv, p + "hyper_connection.sinkhorn_iterations", &cfg->hc_sinkhorn_iters);
  read_f32_kv(kv, p + "hyper_connection.epsilon", &cfg->hc_eps);

  std::vector<int64_t> tmp_arr;
  if (get_i64_vec(kv, p + "attention.compress_ratios", &tmp_arr)) {
    cfg->compress_ratios = to_i32_vec(tmp_arr);
  }
  if (get_i64_vec(kv, p + "attention.kv_source_layers", &tmp_arr)) {
    cfg->kv_source_layer_ids = to_i32_vec(tmp_arr);
  }
  if (get_i64_vec(kv, p + "attention.indexer.source_layers", &tmp_arr)) {
    cfg->index_source_layer_ids = to_i32_vec(tmp_arr);
  }
  if (auto* tm = find_kv(kv, p + "swiglu_clamp_exp");
      tm && tm->kind == GgufKvEntry::Kind::Float64Array && !tm->f64_arr.empty()) {
    cfg->swiglu_limit = static_cast<float>(tm->f64_arr[0]);
  }

  if (cfg->variant == DeepSeekVariant::DSparkMtp) {
    read_i32_kv(kv, p + "block_size", &cfg->dspark_block_size);
    if (get_i64_vec(kv, p + "target_layers", &tmp_arr)) {
      cfg->dspark_target_layer_ids = to_i32_vec(tmp_arr);
    }
    return cfg->validate(err);
  }

  // Schema detection: Schema A (deepseek41.engram.*) vs Schema B (deepseek41.ple.*).
  if (find_kv(kv, p + "ple.layers") != nullptr ||
      pack.find_tensor("per_layer_token_embd.weight") != nullptr) {
    cfg->schema_kind = GgufSchemaKind::SchemaB_Ple;
    if (get_i64_vec(kv, p + "ple.layers", &tmp_arr)) cfg->engram_layer_ids = to_i32_vec(tmp_arr);
    read_i32_kv(kv, p + "ple.ngram_size", &cfg->engram_max_ngram_size);
    read_i32_kv(kv, p + "ple.heads_per_ngram", &cfg->engram_n_heads);
    read_i32_kv(kv, p + "embedding_length_per_layer_input", &cfg->engram_head_dim);
    read_i32_kv(kv, p + "engram.pad_token_id", &cfg->engram_pad_token_id);
    read_i32_kv(kv, p + "engram.pad_id", &cfg->engram_pad_token_id);
    get_i64_vec(kv, p + "ple.layer_multipliers", &cfg->gguf_engram_multipliers);
    get_i64_vec(kv, p + "ple.head_vocab_sizes", &cfg->gguf_engram_primes);
    get_i64_vec(kv, p + "ple.head_offsets", &cfg->gguf_engram_offsets);
  } else if (find_kv(kv, p + "engram.layer_ids") != nullptr ||
             find_kv(kv, p + "engram.multipliers") != nullptr) {
    cfg->schema_kind = GgufSchemaKind::SchemaA_Engram;
    if (get_i64_vec(kv, p + "engram.layer_ids", &tmp_arr)) {
      cfg->engram_layer_ids = to_i32_vec(tmp_arr);
    }
    read_i32_kv(kv, p + "engram.max_ngram_size", &cfg->engram_max_ngram_size);
    read_i32_kv(kv, p + "engram.head_count", &cfg->engram_n_heads);
    read_i32_kv(kv, p + "engram.key_length", &cfg->engram_head_dim);
    read_i32_kv(kv, p + "engram.pad_id", &cfg->engram_pad_token_id);
    read_i32_kv(kv, p + "engram.pad_token_id", &cfg->engram_pad_token_id);
    get_i64_vec(kv, p + "engram.multipliers", &cfg->gguf_engram_multipliers);
    get_i64_vec(kv, p + "engram.primes", &cfg->gguf_engram_primes);
    get_i64_vec(kv, p + "engram.offsets", &cfg->gguf_engram_offsets);
  } else {
    cfg->schema_kind = GgufSchemaKind::Unknown;
  }

  if (get_i64_vec(kv, p + "engram.token_map", &tmp_arr)) {
    cfg->gguf_engram_token_map = to_i32_vec(tmp_arr);
    cfg->vocab_size = static_cast<int32_t>(cfg->gguf_engram_token_map.size());
    int32_t max_cid = -1;
    for (int32_t c : cfg->gguf_engram_token_map) max_cid = std::max(max_cid, c);
    if (max_cid >= 0) cfg->engram_compressed_vocab_size = max_cid + 1;
  }

  // Extract engram embedding table dimensions directly from tensor headers if present.
  if (cfg->schema_kind == GgufSchemaKind::SchemaA_Engram && !cfg->engram_layer_ids.empty()) {
    std::vector<uint64_t> counts;
    for (int32_t lid : cfg->engram_layer_ids) {
      const auto* t = pack.find_tensor("blk." + std::to_string(lid) + ".engram_embd.weight");
      if (t && t->dims.size() >= 2) counts.push_back(t->dims[1]);
    }
    if (counts.size() == cfg->engram_layer_ids.size()) {
      cfg->engram_num_embeddings = std::move(counts);
    }
  } else if (cfg->schema_kind == GgufSchemaKind::SchemaB_Ple &&
             cfg->gguf_engram_primes.size() >= 24 && !cfg->engram_layer_ids.empty()) {
    const size_t cols_per_layer =
        static_cast<size_t>(cfg->engram_max_ngram_size - 1) * static_cast<size_t>(cfg->engram_n_heads);
    if (cfg->gguf_engram_primes.size() == cfg->engram_layer_ids.size() * cols_per_layer) {
      cfg->engram_num_embeddings.clear();
      for (size_t li = 0; li < cfg->engram_layer_ids.size(); ++li) {
        uint64_t sum = 0;
        for (size_t c = 0; c < cols_per_layer; ++c) {
          sum += static_cast<uint64_t>(cfg->gguf_engram_primes[li * cols_per_layer + c]);
        }
        cfg->engram_num_embeddings.push_back(sum);
      }
    }
  }

  return cfg->validate(err);
}

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

struct Sha256Ctx {
  uint32_t state[8] = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                       0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  uint64_t bitlen = 0;
  uint8_t buf[64]{};
  size_t buf_len = 0;

  void compress(const uint8_t block[64]) {
    static constexpr uint32_t K[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
        0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
        0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
        0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
        0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
        0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
        0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
        0xc67178f2U};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
             (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = h + S1 + ch + K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
  }

  void update(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf[buf_len++] = data[i];
      if (buf_len == 64) {
        compress(buf);
        bitlen += 512;
        buf_len = 0;
      }
    }
  }

  std::string finish() {
    uint64_t total_bits = bitlen + buf_len * 8ULL;
    buf[buf_len++] = 0x80U;
    if (buf_len > 56) {
      while (buf_len < 64) buf[buf_len++] = 0;
      compress(buf);
      buf_len = 0;
    }
    while (buf_len < 56) buf[buf_len++] = 0;
    for (int i = 7; i >= 0; --i) buf[buf_len++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFU);
    compress(buf);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 8; ++j) {
        out[i * 8 + j] = kHex[(state[i] >> ((7 - j) * 4)) & 0xFU];
      }
    }
    return out;
  }
};

bool normalize_sha256_hex(const std::string& in, std::string* out) {
  if (in.size() != 64) return false;
  std::string lower(64, '0');
  bool any_nonzero = false;
  for (size_t i = 0; i < 64; ++i) {
    unsigned char c = static_cast<unsigned char>(in[i]);
    if (!std::isxdigit(c)) return false;
    char lc = static_cast<char>(std::tolower(c));
    if (lc != '0') any_nonzero = true;
    lower[i] = lc;
  }
  if (!any_nonzero) return false;
  *out = std::move(lower);
  return true;
}

template <typename T>
void sha_mix_pod(Sha256Ctx* ctx, const T& val) {
  ctx->update(reinterpret_cast<const uint8_t*>(&val), sizeof(T));
}

std::string compute_weight_manifest_sha256(const GgufPack& pack) {
  std::vector<const GgufTensorInfo*> sorted;
  sorted.reserve(pack.tensors.size());
  for (const auto& t : pack.tensors) sorted.push_back(&t);
  std::sort(sorted.begin(), sorted.end(), [](const GgufTensorInfo* a, const GgufTensorInfo* b) {
    return a->name < b->name;
  });

  Sha256Ctx ctx;
  ctx.update(reinterpret_cast<const uint8_t*>(pack.config.architecture.data()),
             pack.config.architecture.size());
  const uint8_t nul = 0;
  ctx.update(&nul, 1);
  const uint32_t sk = static_cast<uint32_t>(pack.config.schema_kind);
  const uint32_t vr = static_cast<uint32_t>(pack.config.variant);
  const uint64_t sc = static_cast<uint64_t>(pack.shards.size());
  const uint64_t tc = static_cast<uint64_t>(sorted.size());
  sha_mix_pod(&ctx, sk);
  sha_mix_pod(&ctx, vr);
  sha_mix_pod(&ctx, sc);
  sha_mix_pod(&ctx, tc);
  for (const GgufTensorInfo* t : sorted) {
    ctx.update(reinterpret_cast<const uint8_t*>(t->name.data()), t->name.size());
    ctx.update(&nul, 1);
    const uint32_t nd = static_cast<uint32_t>(t->dims.size());
    sha_mix_pod(&ctx, nd);
    for (uint64_t d : t->dims) sha_mix_pod(&ctx, d);
    const uint32_t gt = static_cast<uint32_t>(t->type);
    sha_mix_pod(&ctx, gt);
    sha_mix_pod(&ctx, t->byte_size);
    sha_mix_pod(&ctx, t->shard_index);
    sha_mix_pod(&ctx, t->relative_offset);
  }
  return ctx.finish();
}

}  // namespace

const GgmlTypeTraits* ggml_type_traits(GgmlType t) {
  static constexpr GgmlTypeTraits kTable[] = {
      {GgmlType::F32, "F32", 1, 4},         {GgmlType::F16, "F16", 1, 2},
      {GgmlType::Q4_0, "Q4_0", 32, 18},     {GgmlType::Q4_1, "Q4_1", 32, 20},
      {GgmlType::Q5_0, "Q5_0", 32, 22},     {GgmlType::Q5_1, "Q5_1", 32, 24},
      {GgmlType::Q8_0, "Q8_0", 32, 34},     {GgmlType::Q8_1, "Q8_1", 32, 36},
      {GgmlType::Q2_K, "Q2_K", 256, 84},    {GgmlType::Q3_K, "Q3_K", 256, 110},
      {GgmlType::Q4_K, "Q4_K", 256, 144},   {GgmlType::Q5_K, "Q5_K", 256, 176},
      {GgmlType::Q6_K, "Q6_K", 256, 210},   {GgmlType::Q8_K, "Q8_K", 256, 292},
      {GgmlType::IQ2_XXS, "IQ2_XXS", 256, 66}, {GgmlType::IQ2_XS, "IQ2_XS", 256, 74},
      {GgmlType::IQ3_XXS, "IQ3_XXS", 256, 98}, {GgmlType::IQ1_S, "IQ1_S", 256, 50},
      {GgmlType::IQ4_NL, "IQ4_NL", 32, 18}, {GgmlType::IQ3_S, "IQ3_S", 256, 110},
      {GgmlType::IQ2_S, "IQ2_S", 256, 82},  {GgmlType::IQ4_XS, "IQ4_XS", 256, 136},
      {GgmlType::I8, "I8", 1, 1},           {GgmlType::I16, "I16", 1, 2},
      {GgmlType::I32, "I32", 1, 4},         {GgmlType::I64, "I64", 1, 8},
      {GgmlType::F64, "F64", 1, 8},         {GgmlType::IQ1_M, "IQ1_M", 256, 56},
      {GgmlType::BF16, "BF16", 1, 2},       {GgmlType::TQ1_0, "TQ1_0", 256, 54},
      {GgmlType::TQ2_0, "TQ2_0", 256, 66},  {GgmlType::MXFP4, "MXFP4", 32, 17},
      {GgmlType::NVFP4, "NVFP4", 64, 36},   {GgmlType::Q1_0, "Q1_0", 128, 18},
      {GgmlType::Q2_0, "Q2_0", 64, 18},
  };
  for (const auto& entry : kTable) {
    if (entry.type == t) return &entry;
  }
  return nullptr;
}

uint64_t compute_tensor_bytes(GgmlType t, const std::vector<uint64_t>& dims, bool* ok) {
  const GgmlTypeTraits* tr = ggml_type_traits(t);
  if (!tr || dims.empty() || dims[0] == 0 || (dims[0] % tr->block_size) != 0) {
    if (ok) *ok = false;
    return 0;
  }
  __uint128_t rows = 1;
  for (size_t i = 1; i < dims.size(); ++i) rows *= dims[i];
  __uint128_t bytes = (static_cast<__uint128_t>(dims[0]) / tr->block_size) * tr->type_size * rows;
  if (bytes > std::numeric_limits<uint64_t>::max()) {
    if (ok) *ok = false;
    return 0;
  }
  if (ok) *ok = true;
  return static_cast<uint64_t>(bytes);
}

const GgufTensorInfo* GgufPack::find_tensor(const std::string& name) const {
  auto it = tensor_index.find(name);
  return it == tensor_index.end() ? nullptr : &tensors[it->second];
}

bool discover_gguf_shards(const std::string& path_or_dir,
                          std::vector<std::string>* out_paths,
                          std::string* err) {
  out_paths->clear();
  std::error_code ec;
  if (!fs::exists(path_or_dir, ec)) {
    return fail(err, "GGUF path does not exist: " + path_or_dir);
  }
  if (fs::is_directory(path_or_dir, ec)) {
    for (const auto& entry : fs::directory_iterator(path_or_dir, ec)) {
      if (entry.path().extension() == ".gguf") {
        out_paths->push_back(entry.path().string());
      }
    }
    std::sort(out_paths->begin(), out_paths->end());
    if (out_paths->empty()) return fail(err, "No .gguf files found in directory: " + path_or_dir);
    return true;
  }

  fs::path p(path_or_dir);
  std::string fname = p.filename().string();
  static const std::regex split_re(R"((.+)-(\d{5})-of-(\d{5})\.gguf)");
  std::smatch m;
  if (std::regex_match(fname, m, split_re)) {
    const std::string prefix = m[1].str();
    const std::string total_str = m[3].str();
    const int total = std::stoi(total_str);
    if (total <= 0) return fail(err, "Invalid split count in filename: " + fname);
    for (int i = 1; i <= total; ++i) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, total);
      fs::path shard_path = p.parent_path() / (prefix + buf);
      if (!fs::exists(shard_path, ec)) {
        return fail(err, "Missing GGUF shard: " + shard_path.string());
      }
      out_paths->push_back(shard_path.string());
    }
    return true;
  }

  out_paths->push_back(path_or_dir);
  return true;
}

bool parse_gguf_header(const std::string& path,
                       uint32_t shard_index,
                       GgufShardInfo* out_shard,
                       std::unordered_map<std::string, GgufKvEntry>* out_kv,
                       std::vector<GgufTensorInfo>* out_tensors,
                       std::string* err) {
  std::error_code ec;
  uint64_t fsize = fs::file_size(path, ec);
  if (ec) return fail(err, "Cannot stat GGUF file: " + path);

  std::ifstream f(path, std::ios::binary);
  if (!f) return fail(err, "Cannot open GGUF file: " + path);

  uint32_t magic = 0;
  uint32_t version = 0;
  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;
  if (!read_pod(f, fsize, &magic) || magic != kGgufMagic) {
    return fail(err, "Invalid GGUF magic in " + path);
  }
  if (!read_pod(f, fsize, &version) || version < 2 || version > 3) {
    return fail(err, "Unsupported GGUF version in " + path);
  }
  if (!read_pod(f, fsize, &n_tensors) || !read_pod(f, fsize, &n_kv)) {
    return fail(err, "Truncated GGUF header in " + path);
  }
  if (n_tensors > 1000000ULL || n_kv > 1000000ULL) {
    return fail(err, "Unreasonable GGUF counts in " + path);
  }

  GgufShardInfo shard;
  shard.path = path;
  shard.version = version;
  shard.tensor_count = n_tensors;
  shard.kv_count = n_kv;
  shard.file_bytes = fsize;

  std::unordered_map<std::string, GgufKvEntry> local_kv;
  local_kv.reserve(static_cast<size_t>(n_kv));
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string k;
    uint32_t vtype = 0;
    if (!read_gguf_str(f, fsize, &k) || !read_pod(f, fsize, &vtype)) {
      return fail(err, "Truncated GGUF KV key in " + path);
    }
    GgufKvEntry val;
    if (!read_kv_value(f, fsize, vtype, &val)) {
      return fail(err, "Invalid GGUF KV value for '" + k + "' in " + path);
    }
    local_kv.emplace(std::move(k), std::move(val));
  }

  int64_t align_i64 = 32;
  if (get_i64(local_kv, "general.alignment", &align_i64) && align_i64 > 0 &&
      (align_i64 & (align_i64 - 1)) == 0) {
    shard.alignment = static_cast<uint32_t>(align_i64);
  }
  get_i64(local_kv, "split.no", &shard.split_no);
  get_i64(local_kv, "split.count", &shard.split_count);
  get_i64(local_kv, "split.tensors.count", &shard.split_tensors_count);

  std::vector<GgufTensorInfo> local_tensors;
  local_tensors.reserve(static_cast<size_t>(n_tensors));
  for (uint64_t i = 0; i < n_tensors; ++i) {
    GgufTensorInfo ti;
    uint32_t n_dims = 0;
    uint32_t raw_type = 0;
    if (!read_gguf_str(f, fsize, &ti.name) || !read_pod(f, fsize, &n_dims) || n_dims == 0 ||
        n_dims > 8) {
      return fail(err, "Invalid tensor descriptor in " + path);
    }
    ti.dims.resize(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) {
      if (!read_pod(f, fsize, &ti.dims[d])) return fail(err, "Truncated tensor dims in " + path);
    }
    if (!read_pod(f, fsize, &raw_type) || !read_pod(f, fsize, &ti.relative_offset)) {
      return fail(err, "Truncated tensor type/offset in " + path);
    }
    ti.type = static_cast<GgmlType>(raw_type);
    ti.shard_index = shard_index;
    bool ok_bytes = false;
    ti.byte_size = compute_tensor_bytes(ti.type, ti.dims, &ok_bytes);
    if (!ok_bytes) {
      return fail(err, "Unsupported or invalid GGML type/dims for tensor " + ti.name);
    }
    local_tensors.push_back(std::move(ti));
  }

  auto pos = f.tellg();
  if (pos < 0) return fail(err, "Failed tellg in " + path);
  uint64_t cur = static_cast<uint64_t>(pos);
  uint64_t align_mask = shard.alignment - 1ULL;
  shard.data_offset = (cur + align_mask) & ~align_mask;

  for (auto& ti : local_tensors) {
    ti.file_data_offset = shard.data_offset + ti.relative_offset;
    if (ti.file_data_offset + ti.byte_size > fsize) {
      return fail(err, "Tensor extends past EOF: " + ti.name + " in " + path);
    }
  }

  *out_shard = std::move(shard);
  if (out_kv) {
    for (auto& [k, v] : local_kv) out_kv->emplace(k, std::move(v));
  }
  if (out_tensors) {
    for (auto& t : local_tensors) out_tensors->push_back(std::move(t));
  }
  return true;
}

bool load_gguf_pack(const std::string& path_or_dir, GgufPack* out_pack, std::string* err) {
  if (!out_pack) return fail(err, "load_gguf_pack: null output");
  std::vector<std::string> paths;
  if (!discover_gguf_shards(path_or_dir, &paths, err)) return false;

  GgufPack pack;
  pack.shards.reserve(paths.size());
  int64_t expected_split_count = -1;
  int64_t expected_total_tensors = -1;

  for (size_t i = 0; i < paths.size(); ++i) {
    GgufShardInfo shard;
    if (!parse_gguf_header(paths[i], static_cast<uint32_t>(i), &shard,
                           i == 0 ? &pack.kv : nullptr, &pack.tensors, err)) {
      return false;
    }
    if (shard.split_count > 0) {
      if (expected_split_count < 0) expected_split_count = shard.split_count;
      if (shard.split_count != expected_split_count) {
        return fail(err, "Inconsistent split.count across GGUF shards");
      }
      if (shard.split_no != static_cast<int64_t>(i)) {
        return fail(err, "Shard split.no mismatch for " + paths[i]);
      }
    }
    if (shard.split_tensors_count > 0) {
      if (expected_total_tensors < 0) expected_total_tensors = shard.split_tensors_count;
      if (shard.split_tensors_count != expected_total_tensors) {
        return fail(err, "Inconsistent split.tensors.count across GGUF shards");
      }
    }
    pack.shards.push_back(std::move(shard));
  }

  if (expected_split_count > 0 &&
      static_cast<int64_t>(pack.shards.size()) != expected_split_count) {
    return fail(err, "Incomplete GGUF shard pack: missing shards");
  }
  if (expected_total_tensors > 0 &&
      static_cast<int64_t>(pack.tensors.size()) != expected_total_tensors) {
    return fail(err, "GGUF shard tensor count mismatch vs split.tensors.count");
  }

  pack.tensor_index.reserve(pack.tensors.size());
  for (size_t i = 0; i < pack.tensors.size(); ++i) {
    if (!pack.tensor_index.emplace(pack.tensors[i].name, i).second) {
      return fail(err, "Duplicate tensor name across GGUF pack: " + pack.tensors[i].name);
    }
  }

  get_str(pack.kv, "tokenizer.chat_template", &pack.chat_template);
  if (!apply_gguf_kv(pack, &pack.config, err)) return false;
  pack.weight_manifest_sha256 = compute_weight_manifest_sha256(pack);
  pack.shard_set_sha256.clear();
  pack.verified_pack = false;
  pack.shard_digests_verified = false;

  *out_pack = std::move(pack);
  return true;
}

bool verify_gguf_pack(GgufPack* pack, const ExpectedGgufPackPin& pin, std::string* err) {
  if (!pack) return fail(err, "verify_gguf_pack: null pack");
  pack->verified_pack = false;
  pack->shard_digests_verified = false;
  pack->shard_set_sha256.clear();
  for (auto& s : pack->shards) s.verified_sha256.clear();

  if (pin.shards.empty()) return fail(err, "verify_gguf_pack: empty expected shard pin list");
  if (pack->shards.empty()) return fail(err, "verify_gguf_pack: pack has zero shards");
  if (pack->weight_manifest_sha256.size() != 64) {
    pack->weight_manifest_sha256 = compute_weight_manifest_sha256(*pack);
  }

  if (pin.expected_variant != DeepSeekVariant::Unknown &&
      pack->config.variant != pin.expected_variant) {
    return fail(err, "verify_gguf_pack: model variant mismatch against expected pin");
  }
  if (pin.expected_schema != GgufSchemaKind::Unknown &&
      pack->config.schema_kind != pin.expected_schema) {
    return fail(err, "verify_gguf_pack: GGUF schema mismatch against expected pin");
  }
  if (pin.expected_tensor_count != 0 && pack->tensors.size() != pin.expected_tensor_count) {
    return fail(err, "verify_gguf_pack: tensor count mismatch against expected pin");
  }
  if (pack->shards.size() != pin.shards.size()) {
    return fail(err, "verify_gguf_pack: shard count mismatch (" +
                         std::to_string(pack->shards.size()) + " vs expected " +
                         std::to_string(pin.shards.size()) + ")");
  }

  struct NormExpected {
    uint64_t bytes = 0;
    std::string sha256;
  };
  std::unordered_map<std::string, NormExpected> expected_by_name;
  expected_by_name.reserve(pin.shards.size());
  for (const auto& es : pin.shards) {
    if (es.filename.empty() || es.bytes == 0) {
      return fail(err, "verify_gguf_pack: pin shard missing filename or positive byte count");
    }
    std::string norm_sha;
    if (!normalize_sha256_hex(es.sha256, &norm_sha)) {
      return fail(err, "verify_gguf_pack: invalid or zero expected SHA-256 for shard " + es.filename);
    }
    if (!expected_by_name.emplace(es.filename, NormExpected{es.bytes, std::move(norm_sha)}).second) {
      return fail(err, "verify_gguf_pack: duplicate expected shard filename " + es.filename);
    }
  }

  std::unordered_set<std::string> seen;
  struct CanonicalRow {
    std::string name;
    uint64_t bytes = 0;
    std::string sha256;
  };
  std::vector<CanonicalRow> verified_rows;
  verified_rows.reserve(pack->shards.size());
  std::vector<std::string> computed_hashes(pack->shards.size());

  for (size_t i = 0; i < pack->shards.size(); ++i) {
    const auto& shard = pack->shards[i];
    const std::string fname = fs::path(shard.path).filename().string();
    auto it = expected_by_name.find(fname);
    if (it == expected_by_name.end()) {
      return fail(err, "verify_gguf_pack: unexpected shard filename " + fname);
    }
    if (!seen.insert(fname).second) {
      return fail(err, "verify_gguf_pack: duplicate loaded shard filename " + fname);
    }
    if (shard.file_bytes != it->second.bytes) {
      return fail(err, "verify_gguf_pack: byte size mismatch for " + fname + " (got " +
                           std::to_string(shard.file_bytes) + ", expected " +
                           std::to_string(it->second.bytes) + ")");
    }
    std::string actual_sha;
    if (!sha256_file(shard.path, &actual_sha, err)) return false;
    if (actual_sha != it->second.sha256) {
      return fail(err, "verify_gguf_pack: SHA-256 mismatch for " + fname + " (got " + actual_sha +
                           ", expected " + it->second.sha256 + ")");
    }
    computed_hashes[i] = actual_sha;
    verified_rows.push_back({fname, shard.file_bytes, std::move(actual_sha)});
  }

  std::sort(verified_rows.begin(), verified_rows.end(),
            [](const CanonicalRow& a, const CanonicalRow& b) { return a.name < b.name; });
  Sha256Ctx set_ctx;
  for (const auto& r : verified_rows) {
    const std::string line = r.name + '\0' + std::to_string(r.bytes) + '\0' + r.sha256 + '\n';
    set_ctx.update(reinterpret_cast<const uint8_t*>(line.data()), line.size());
  }

  for (size_t i = 0; i < pack->shards.size(); ++i) {
    pack->shards[i].verified_sha256 = std::move(computed_hashes[i]);
  }
  pack->shard_set_sha256 = set_ctx.finish();
  pack->shard_digests_verified = true;
  pack->verified_pack = true;
  return true;
}

bool load_verified_gguf_pack(const std::string& path_or_dir,
                             const ExpectedGgufPackPin& pin,
                             GgufPack* out_pack,
                             std::string* err) {
  if (!out_pack) return fail(err, "load_verified_gguf_pack: null output");
  GgufPack candidate;
  if (!load_gguf_pack(path_or_dir, &candidate, err)) return false;
  if (!verify_gguf_pack(&candidate, pin, err)) return false;
  *out_pack = std::move(candidate);
  return true;
}

bool load_expected_pack_pin_from_json(const std::string& pins_json_path,
                                      const std::string& checkpoint_key,
                                      ExpectedGgufPackPin* out_pin,
                                      std::string* err) {
  if (!out_pin) return fail(err, "load_expected_pack_pin_from_json: null output");
  std::ifstream in(pins_json_path, std::ios::binary);
  if (!in) return fail(err, "Cannot open pins JSON: " + pins_json_path);
  std::ostringstream ss;
  ss << in.rdbuf();

  nlohmann::json root;
  try {
    root = nlohmann::json::parse(ss.str());
  } catch (const std::exception& e) {
    return fail(err, std::string("Invalid pins JSON: ") + e.what());
  }
  if (!root.contains("checkpoints") || !root["checkpoints"].contains(checkpoint_key)) {
    return fail(err, "Pins JSON missing checkpoint key: " + checkpoint_key);
  }
  const auto& ckpt = root["checkpoints"][checkpoint_key];

  ExpectedGgufPackPin pin;
  pin.pack_id = ckpt.value("id", checkpoint_key);
  pin.expected_tensor_count = ckpt.value("tensor_count", uint64_t{0});
  const std::string arch = ckpt.value("arch", std::string{"deepseek41"});
  pin.expected_variant = (arch == "dflash") ? DeepSeekVariant::DSparkMtp : DeepSeekVariant::BaseV41Flash;
  const std::string schema_s = ckpt.value("schema", std::string{});
  if (schema_s.rfind("A", 0) == 0) pin.expected_schema = GgufSchemaKind::SchemaA_Engram;
  else if (schema_s.rfind("B", 0) == 0) pin.expected_schema = GgufSchemaKind::SchemaB_Ple;
  else pin.expected_schema = GgufSchemaKind::Unknown;

  if (ckpt.contains("shards") && ckpt["shards"].is_array()) {
    for (const auto& s : ckpt["shards"]) {
      ExpectedShardPin sp;
      sp.filename = s.value("file", std::string{});
      sp.bytes = s.value("bytes", uint64_t{0});
      std::string raw_sha = s.value("sha256", std::string{});
      if (sp.filename.empty() || sp.bytes == 0 || !normalize_sha256_hex(raw_sha, &sp.sha256)) {
        return fail(err, "Checkpoint pin shard missing valid SHA-256/bytes: " + sp.filename);
      }
      pin.shards.push_back(std::move(sp));
    }
  } else {
    ExpectedShardPin sp;
    sp.filename = fs::path(ckpt.value("path", std::string{})).filename().string();
    sp.bytes = ckpt.value("bytes", uint64_t{0});
    std::string raw_sha = ckpt.value("sha256", std::string{});
    if (sp.filename.empty() || sp.bytes == 0 || !normalize_sha256_hex(raw_sha, &sp.sha256)) {
      return fail(err, "Single-shard checkpoint pin missing valid SHA-256: " + checkpoint_key);
    }
    pin.shards.push_back(std::move(sp));
  }

  if (pin.shards.empty()) return fail(err, "Checkpoint pin contains zero shards: " + checkpoint_key);
  *out_pin = std::move(pin);
  return true;
}

DeepSeekResidencyReport estimate_residency(const GgufPack& pack,
                                           uint64_t vram_budget_bytes,
                                           uint64_t kv_workspace_reserve_bytes) {
  DeepSeekResidencyReport rep;
  for (const auto& t : pack.tensors) {
    const std::string& n = t.name;
    rep.total_tensor_data.bytes += t.byte_size;
    if (n.find("engram_embd") != std::string::npos ||
        n.find("per_layer_token_embd") != std::string::npos) {
      rep.engram_table.bytes += t.byte_size;
    } else if (n.find("engram_") != std::string::npos) {
      rep.engram_proj.bytes += t.byte_size;
    } else if (n.find("_exps.") != std::string::npos) {
      rep.routed_experts.bytes += t.byte_size;
    } else if (n.find("_shexp.") != std::string::npos ||
               n.find("ffn_gate_inp") != std::string::npos ||
               n.find("exp_probs_b") != std::string::npos) {
      rep.shared_experts_router.bytes += t.byte_size;
    } else if (n.find("attn_") != std::string::npos ||
               n.find("indexer.") != std::string::npos) {
      rep.attn_mla_csa.bytes += t.byte_size;
    } else if (n.find("token_embd") != std::string::npos ||
               n.find("output.") != std::string::npos ||
               n.find("output_norm") != std::string::npos) {
      rep.embed_output.bytes += t.byte_size;
    } else {
      rep.hc_norms_other.bytes += t.byte_size;
    }
  }
  rep.non_engram_total.bytes = rep.total_tensor_data.bytes - rep.engram_table.bytes;
  rep.dense_backbone_excl_routed.bytes = rep.non_engram_total.bytes - rep.routed_experts.bytes;

  rep.vram_fixed_dense = rep.dense_backbone_excl_routed;
  rep.vram_kv_workspace_reserve.bytes = kv_workspace_reserve_bytes;
  uint64_t fixed_plus_kv = rep.vram_fixed_dense.bytes + rep.vram_kv_workspace_reserve.bytes;
  uint64_t avail_for_experts =
      vram_budget_bytes > fixed_plus_kv ? (vram_budget_bytes - fixed_plus_kv) : 0ULL;
  rep.vram_hot_routed_experts.bytes = std::min(avail_for_experts, rep.routed_experts.bytes);
  rep.host_ram_cold_routed_experts.bytes =
      rep.routed_experts.bytes - rep.vram_hot_routed_experts.bytes;
  rep.nvme_mmap_engram = rep.engram_table;
  rep.fits_all_non_engram_in_vram = (rep.host_ram_cold_routed_experts.bytes == 0);
  return rep;
}

std::string sha256_bytes(const void* data, size_t len) {
  Sha256Ctx ctx;
  ctx.update(static_cast<const uint8_t*>(data), len);
  return ctx.finish();
}

bool sha256_file(const std::string& path, std::string* hex_out, std::string* err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return fail(err, "Cannot open file for SHA-256: " + path);
  Sha256Ctx ctx;
  std::vector<uint8_t> buf(1024ULL * 1024ULL);
  while (f) {
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    std::streamsize got = f.gcount();
    if (got > 0) ctx.update(buf.data(), static_cast<size_t>(got));
  }
  if (f.bad()) return fail(err, "Read error during SHA-256 of " + path);
  *hex_out = ctx.finish();
  return true;
}

}  // namespace ingine::model::deepseek
