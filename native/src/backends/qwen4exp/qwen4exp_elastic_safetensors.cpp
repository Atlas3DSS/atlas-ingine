#include "backends/qwen4exp/qwen4exp_elastic_safetensors.h"
#include "backends/qwen4exp/qwen4exp_gguf.h"

#include <nlohmann/json.hpp>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace ingine::backends::qwen4exp {
namespace {

constexpr float kE2M1Host[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

float decode_e4m3fn_host(std::uint8_t b) noexcept {
  const std::uint32_t s = (b >> 7) & 1u;
  const std::uint32_t e = (b >> 3) & 0xfu;
  const std::uint32_t m = b & 0x7u;
  float v = 0.0f;
  if (e == 0) {
    v = std::ldexp(static_cast<float>(m), -9);
  } else if (e == 15 && m == 7) {
    return 0.0f;
  } else {
    v = std::ldexp(static_cast<float>(8u + m), static_cast<int>(e) - 10);
  }
  return s ? -v : v;
}

void dequant_nvfp4_row_host(std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
                            float scale2, std::span<float> out) noexcept {
  const std::size_t n_blocks = scales.size();
  for (std::size_t b = 0; b < n_blocks; ++b) {
    const float sc = decode_e4m3fn_host(scales[b]) * scale2;
    for (int i = 0; i < 8; ++i) {
      const std::uint8_t pb = codes[b * 8u + static_cast<std::size_t>(i)];
      out[b * 16u + static_cast<std::size_t>(2 * i)] = kE2M1Host[pb & 0x0fu] * sc;
      out[b * 16u + static_cast<std::size_t>(2 * i + 1)] = kE2M1Host[pb >> 4] * sc;
    }
  }
}

float bf16_to_f32_host(std::uint16_t b) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

std::uint64_t checked_mul_u64(std::uint64_t a, std::uint64_t b, const char* what) {
  if (b != 0 && a > std::numeric_limits<std::uint64_t>::max() / b) {
    throw std::overflow_error(std::string("qwen4exp elastic: integer overflow in ") + what);
  }
  return a * b;
}

std::uint64_t checked_add_u64(std::uint64_t a, std::uint64_t b, const char* what) {
  if (a > std::numeric_limits<std::uint64_t>::max() - b) {
    throw std::overflow_error(std::string("qwen4exp elastic: integer overflow in ") + what);
  }
  return a + b;
}

std::filesystem::path validate_shard_path(const std::filesystem::path& dir,
                                          const std::filesystem::path& canonical_dir,
                                          const std::string& shard_name) {
  if (shard_name.empty() || shard_name == "." || shard_name == ".." ||
      shard_name.find('/') != std::string::npos || shard_name.find('\\') != std::string::npos ||
      shard_name.find('\0') != std::string::npos) {
    throw std::invalid_argument("invalid elastic shard filename: '" + shard_name + "'");
  }
  const std::filesystem::path rel(shard_name);
  if (rel.is_absolute() || rel.has_parent_path() || rel.filename().string() != shard_name) {
    throw std::invalid_argument("elastic shard path must be a plain filename: '" + shard_name + "'");
  }
  const std::filesystem::path sp = dir / rel;
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(sp, ec);
  if (ec || !std::filesystem::exists(sp, ec)) {
    throw std::invalid_argument("elastic shard does not exist: " + sp.string());
  }
  if (std::filesystem::is_symlink(st)) {
    const auto canon_sp = std::filesystem::canonical(sp, ec);
    if (ec || canon_sp.parent_path() != canonical_dir) {
      throw std::invalid_argument("elastic shard symlink escapes checkpoint directory: " + shard_name);
    }
  }
  if (!std::filesystem::is_regular_file(sp, ec) || ec) {
    throw std::invalid_argument("elastic shard is not a regular file: " + sp.string());
  }
  return sp;
}

ElasticTensorKind parse_algo(const std::string& algo, const std::string& layer_name) {
  if (algo == "FP8") return ElasticTensorKind::Fp8;
  if (algo == "NVFP4") return ElasticTensorKind::Nvfp4;
  if (algo == "ATLAS3") return ElasticTensorKind::Atlas3;
  if (algo == "ATLAS2") return ElasticTensorKind::Atlas2;
  if (algo == "BF16") return ElasticTensorKind::Bf16;
  if (algo == "F32") return ElasticTensorKind::F32;
  throw std::invalid_argument("unsupported quant_algo '" + algo + "' for layer '" + layer_name + "'");
}

bool is_packed_codebook_kind(ElasticTensorKind kind) noexcept {
  return kind == ElasticTensorKind::Nvfp4 || kind == ElasticTensorKind::Atlas3 || kind == ElasticTensorKind::Atlas2;
}

std::string strip_weight_suffix(const std::string& name) {
  if (name.size() > 7 && name.ends_with(".weight")) {
    return name.substr(0, name.size() - 7);
  }
  return name;
}

std::uint64_t packed_code_width_for_kind(ElasticTensorKind kind, int in_features, const std::string& ctx) {
  if (in_features <= 0) {
    throw std::invalid_argument(ctx + ": in_features must be positive");
  }
  const std::uint64_t in_u = static_cast<std::uint64_t>(in_features);
  if (kind == ElasticTensorKind::Nvfp4) {
    if ((in_u % 16u) != 0) {
      throw std::invalid_argument(ctx + ": NVFP4 in_features (" + std::to_string(in_features) +
                                  ") must be divisible by 16");
    }
    return in_u / 2u;
  }
  if (kind == ElasticTensorKind::Atlas3) {
    // ATLAS3 kernel packs 32 elements into 12-byte pairs (lo0[4B], lo1[4B], hi01[4B]).
    if ((in_u % 32u) != 0) {
      throw std::invalid_argument(ctx + ": ATLAS3 in_features (" + std::to_string(in_features) +
                                  ") must be divisible by 32");
    }
    return checked_mul_u64(in_u / 8u, 3u, "atlas3 packed width");
  }
  if (kind == ElasticTensorKind::Atlas2) {
    if ((in_u % 16u) != 0) {
      throw std::invalid_argument(ctx + ": ATLAS2 in_features (" + std::to_string(in_features) +
                                  ") must be divisible by 16");
    }
    return in_u / 4u;
  }
  throw std::invalid_argument(ctx + ": expected packed codebook format (NVFP4/ATLAS3/ATLAS2)");
}

void validate_scalar_entry(const SafetensorsEntry& e, const std::string& ctx) {
  if (e.dtype != "F32" && e.dtype != "BF16") {
    throw std::invalid_argument(ctx + ": scalar '" + e.name + "' must be F32 or BF16, got '" + e.dtype + "'");
  }
  const bool valid_shape = e.shape.empty() || (e.shape.size() == 1 && e.shape[0] == 1);
  if (!valid_shape) {
    throw std::invalid_argument(ctx + ": scalar '" + e.name + "' must have shape [] or [1]");
  }
  const std::uint64_t elem_bytes = (e.dtype == "F32") ? 4u : 2u;
  if (e.byte_size != elem_bytes) {
    throw std::invalid_argument(ctx + ": scalar '" + e.name + "' byte size mismatch (" +
                                std::to_string(e.byte_size) + " != " + std::to_string(elem_bytes) + ")");
  }
}

bool is_hf_qwen4_moe_tag(const std::string& tag) {
  std::string lower = tag;
  for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return lower == "qwen4_moe" || lower == "qwen4_moe_text" ||
         lower == "qwen4moeforconditionalgeneration" || lower == "qwen4moeforcausallm";
}

bool parse_nonneg_int(std::string_view s, int& out) noexcept {
  if (s.empty()) return false;
  std::int64_t val = 0;
  for (char ch : s) {
    if (ch < '0' || ch > '9') return false;
    val = val * 10 + (ch - '0');
    if (val > std::numeric_limits<int>::max()) return false;
  }
  out = static_cast<int>(val);
  return true;
}

std::vector<std::uint64_t> read_i64_entry_as_u64(const ingine::SafetensorsFile& sf, const ingine::SafetensorsTensor& t) {
  if (t.dtype != "I64" && t.dtype != "I32") {
    throw std::invalid_argument("HF Qwen4 PLE buffer '" + t.name + "' expected I64 or I32, got '" + t.dtype + "'");
  }
  std::vector<std::uint8_t> raw(static_cast<std::size_t>(t.bytes));
  if (!raw.empty()) sf.read_range(t.offset, raw.size(), raw.data());
  std::vector<std::uint64_t> out;
  if (t.dtype == "I64") {
    const std::size_t n = raw.size() / sizeof(std::int64_t);
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::int64_t v = 0;
      std::memcpy(&v, raw.data() + i * sizeof(std::int64_t), sizeof(std::int64_t));
      if (v < 0) throw std::invalid_argument("HF Qwen4 PLE buffer '" + t.name + "' contains negative integer");
      out[i] = static_cast<std::uint64_t>(v);
    }
  } else {
    const std::size_t n = raw.size() / sizeof(std::int32_t);
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::int32_t v = 0;
      std::memcpy(&v, raw.data() + i * sizeof(std::int32_t), sizeof(std::int32_t));
      if (v < 0) throw std::invalid_argument("HF Qwen4 PLE buffer '" + t.name + "' contains negative integer");
      out[i] = static_cast<std::uint64_t>(v);
    }
  }
  return out;
}

}  // namespace

MappedShardRegion::MappedShardRegion(int fd, std::uint64_t file_size) noexcept {
#if defined(__linux__)
  if (fd < 0 || file_size == 0 || file_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    return;
  }
  void* p = ::mmap(nullptr, static_cast<std::size_t>(file_size), PROT_READ, MAP_SHARED, fd, 0);
  if (p != MAP_FAILED) {
    base = static_cast<const std::uint8_t*>(p);
    size = static_cast<std::size_t>(file_size);
    (void)::madvise(p, size, MADV_RANDOM);
  }
#else
  (void)fd;
  (void)file_size;
#endif
}

MappedShardRegion::~MappedShardRegion() {
#if defined(__linux__)
  if (base != nullptr && size > 0) {
    (void)::munmap(const_cast<std::uint8_t*>(base), size);
    base = nullptr;
    size = 0;
  }
#endif
}

bool Qwen4ExpElasticSet::is_elastic_dir(const std::filesystem::path& path) {
  return std::filesystem::is_directory(path) && std::filesystem::is_regular_file(path / "hf_quant_config.json") &&
         std::filesystem::is_regular_file(path / "model.safetensors.index.json") &&
         std::filesystem::is_regular_file(path / "config.json");
}

bool Qwen4ExpElasticSet::is_hf_qwen4_moe_dir(const std::filesystem::path& path) {
  if (!std::filesystem::is_directory(path) || is_elastic_dir(path)) return false;
  const auto cfg_path = path / "config.json";
  if (!std::filesystem::is_regular_file(cfg_path)) return false;
  const bool has_index = std::filesystem::is_regular_file(path / "model.safetensors.index.json");
  const bool has_single = std::filesystem::is_regular_file(path / "model.safetensors");
  if (!has_index && !has_single) return false;
  try {
    std::ifstream in(cfg_path);
    if (!in) return false;
    const auto cfg_j = nlohmann::json::parse(in);
    if (!cfg_j.is_object()) return false;
    if (cfg_j.contains("model_type") && cfg_j["model_type"].is_string() &&
        is_hf_qwen4_moe_tag(cfg_j["model_type"].get<std::string>())) {
      return true;
    }
    if (cfg_j.contains("text_config") && cfg_j["text_config"].is_object() &&
        cfg_j["text_config"].contains("model_type") && cfg_j["text_config"]["model_type"].is_string() &&
        is_hf_qwen4_moe_tag(cfg_j["text_config"]["model_type"].get<std::string>())) {
      return true;
    }
    if (cfg_j.contains("architectures") && cfg_j["architectures"].is_array()) {
      for (const auto& a : cfg_j["architectures"]) {
        if (a.is_string() && is_hf_qwen4_moe_tag(a.get<std::string>())) return true;
      }
    }
  } catch (...) {
    return false;
  }
  return false;
}

bool Qwen4ExpElasticSet::is_safetensors_dir(const std::filesystem::path& path) {
  return is_elastic_dir(path) || is_hf_qwen4_moe_dir(path);
}

Qwen4ExpElasticSet Qwen4ExpElasticSet::inspect_headers(const std::filesystem::path& dir) {
  if (is_hf_qwen4_moe_dir(dir)) {
    return inspect_hf_qwen4_moe_headers(dir);
  }
  if (!is_elastic_dir(dir)) {
    throw std::invalid_argument("not a Qwen4Exp Elastic or HuggingFace qwen4_moe safetensors directory: " +
                                dir.string());
  }
  auto read_json = [](const std::filesystem::path& p) {
    std::ifstream in(p);
    if (!in) throw std::invalid_argument("cannot open " + p.string());
    return nlohmann::json::parse(in);
  };

  const auto cfg_j = read_json(dir / "config.json");
  const auto qcfg_j = read_json(dir / "hf_quant_config.json");
  const auto idx_j = read_json(dir / "model.safetensors.index.json");

  if (!cfg_j.is_object()) {
    throw std::invalid_argument("config.json is not a JSON object");
  }
  if (!qcfg_j.is_object() || !qcfg_j.contains("atlas_elastic") || !qcfg_j["atlas_elastic"].is_object()) {
    throw std::invalid_argument("hf_quant_config.json missing atlas_elastic section");
  }
  if (!idx_j.is_object() || !idx_j.contains("weight_map") || !idx_j["weight_map"].is_object() ||
      idx_j["weight_map"].empty()) {
    throw std::invalid_argument("model.safetensors.index.json missing non-empty weight_map object");
  }

  const auto& ae = qcfg_j["atlas_elastic"];
  if (ae.value("family", std::string{}) != "qwen4exp") {
    throw std::invalid_argument("hf_quant_config.json atlas_elastic.family != qwen4exp");
  }

  Qwen4ExpElasticSet set;
  set.profile_ = ae.value("profile", std::string("elastic"));
  if (ae.contains("ple")) {
    if (!ae["ple"].is_object()) {
      throw std::invalid_argument("hf_quant_config.json atlas_elastic.ple must be an object");
    }
    set.ple_format_ = ae["ple"].value("format", std::string("external"));
    set.ple_num_shards_ = ae["ple"].value("num_shards", 0);
    set.ple_chunk_rows_ = ae["ple"].value("chunk_rows", 2000000ull);
    if (set.ple_num_shards_ < 0) {
      throw std::invalid_argument("hf_quant_config.json atlas_elastic.ple.num_shards must be >= 0");
    }
    if (set.ple_format_ != "external" && set.ple_format_ != "nvfp4" &&
        set.ple_format_ != "nvfp4_interleaved" && set.ple_format_ != "q8_0" && set.ple_format_ != "f32") {
      throw std::invalid_argument("unsupported atlas_elastic.ple.format: '" + set.ple_format_ + "'");
    }
    if (set.ple_format_ == "external" && set.ple_num_shards_ > 0) {
      throw std::invalid_argument("hf_quant_config.json atlas_elastic.ple.format == external with num_shards > 0");
    }
    if (set.ple_num_shards_ > 0 && set.ple_format_ != "external" && set.ple_chunk_rows_ == 0) {
      throw std::invalid_argument("hf_quant_config.json atlas_elastic.ple.chunk_rows must be > 0");
    }
  }

  // Populate Qwen4ExpConfig from config.json["gguf_kv"].
  if (!cfg_j.contains("gguf_kv") || !cfg_j["gguf_kv"].is_object()) {
    throw std::invalid_argument("config.json missing gguf_kv metadata for qwen4exp Elastic checkpoint");
  }
  const auto& kv = cfg_j["gguf_kv"];
  auto& c = set.config_;
  c.architecture = kv.value("general.architecture", std::string("qwen4exp"));
  c.model_name = kv.value("general.name", std::string("Qwen3.8-Flash-Next"));
  const std::string p = c.architecture + ".";
  c.num_hidden_layers = kv.at(p + "block_count").get<int>();
  c.hidden_size = kv.at(p + "embedding_length").get<int>();
  c.max_position_embeddings = kv.at(p + "context_length").get<int>();
  c.rms_norm_eps = kv.at(p + "attention.layer_norm_rms_epsilon").get<float>();
  c.hc_mult = kv.at(p + "hyper_connection.count").get<int>();
  c.hc_low_rank = kv.at(p + "hyper_connection.low_rank").get<int>();
  c.num_attention_heads = kv.at(p + "attention.head_count").get<int>();
  c.num_key_value_heads = kv.at(p + "attention.head_count_kv").get<int>();
  c.head_dim = kv.at(p + "attention.key_length").get<int>();
  c.full_attention_interval = kv.value(p + "full_attention_interval", 4);
  c.rope_theta = kv.value(p + "rope.freq_base", 10000000.0f);
  c.rotary_dim = kv.value(p + "rope.dimension_count", 64);
  if (kv.contains(p + "rope.dimension_sections") && kv[p + "rope.dimension_sections"].is_array()) {
    const auto& rs = kv[p + "rope.dimension_sections"];
    for (std::size_t i = 0; i < std::min<std::size_t>(4, rs.size()); ++i) c.rope_sections[i] = rs[i].get<int>();
  }
  c.indexer_head_count = kv.value(p + "attention.indexer.head_count", 0);
  c.indexer_key_length = kv.value(p + "attention.indexer.key_length", 0);
  c.indexer_top_k = kv.value(p + "attention.indexer.top_k", 0);
  if (kv.contains(p + "attention.compress_ratios") && kv[p + "attention.compress_ratios"].is_array()) {
    c.compress_ratios = kv[p + "attention.compress_ratios"].get<std::vector<int>>();
  }
  c.ssm_conv_kernel = kv.at(p + "ssm.conv_kernel").get<int>();
  c.ssm_state_size = kv.at(p + "ssm.state_size").get<int>();
  c.ssm_group_count = kv.at(p + "ssm.group_count").get<int>();
  c.ssm_time_step_rank = kv.at(p + "ssm.time_step_rank").get<int>();
  c.ssm_inner_size = kv.at(p + "ssm.inner_size").get<int>();
  c.expert_count = kv.at(p + "expert_count").get<int>();
  c.expert_used_count = kv.at(p + "expert_used_count").get<int>();
  c.expert_ffn_length = kv.at(p + "expert_feed_forward_length").get<int>();
  c.shared_expert_ffn_length = kv.value(p + "expert_shared_feed_forward_length", 0);
  c.expert_weights_scale = kv.value(p + "expert_weights_scale", 1.0f);
  if (c.expert_weights_scale == 0.0f) c.expert_weights_scale = 1.0f;
  c.loop_start_layer = kv.value(p + "loop_start_layer", 0);
  c.loop_end_layer = kv.value(p + "loop_end_layer", 0);
  c.loop_passes = kv.value(p + "loop_passes", 1);

  if (kv.contains(p + "ple.layers")) {
    if (!kv[p + "ple.layers"].is_array()) {
      throw std::invalid_argument("config.json ple.layers must be an array");
    }
    c.ple_layers = kv[p + "ple.layers"].get<std::vector<int>>();
    if (!c.ple_layers.empty()) {
      c.ple_ngram_size = kv.at(p + "ple.ngram_size").get<int>();
      c.ple_heads_per_ngram = kv.at(p + "ple.heads_per_ngram").get<int>();
      c.ple_conv_kernel = kv.at(p + "ple.conv_kernel").get<int>();
      c.ple_head_dim = kv.at(p + "embedding_length_per_layer_input").get<int>();
      c.ple_eos_token_id = kv.at(p + "ple.eos_token_id").get<std::int32_t>();
      c.ple_image_token_id = kv.value(p + "ple.image_token_id", 0);
      c.ple_layer_multipliers = kv.at(p + "ple.layer_multipliers").get<std::vector<std::uint64_t>>();
      c.ple_head_offsets = kv.at(p + "ple.head_offsets").get<std::vector<std::uint64_t>>();
      c.ple_head_vocab_sizes = kv.at(p + "ple.head_vocab_sizes").get<std::vector<std::uint64_t>>();
    }
  }

  // Parse quantized_layers map fail-closed (no silent fallback on unknown quant_algo or group_size != 16).
  if (qcfg_j.contains("quantization") && qcfg_j["quantization"].is_object() &&
      qcfg_j["quantization"].contains("quantized_layers") && qcfg_j["quantization"]["quantized_layers"].is_object()) {
    for (const auto& [k, v] : qcfg_j["quantization"]["quantized_layers"].items()) {
      if (!v.is_object()) {
        throw std::invalid_argument("hf_quant_config.json quantized_layers entry is not an object: " + k);
      }
      if (!v.contains("quant_algo") || !v["quant_algo"].is_string()) {
        throw std::invalid_argument("hf_quant_config.json quantized_layers entry missing string quant_algo: " + k);
      }
      const ElasticTensorKind kind = parse_algo(v["quant_algo"].get<std::string>(), k);
      if (is_packed_codebook_kind(kind) && v.contains("group_size")) {
        if (!v["group_size"].is_number_integer() || v["group_size"].get<int>() != 16) {
          throw std::invalid_argument("hf_quant_config.json layer '" + k + "' requires group_size == 16");
        }
      }
      set.layer_kinds_[k] = kind;
    }
  }

  // Validate weight_map shard filenames and inspect every referenced shard via ingine::SafetensorsFile.
  std::error_code ec;
  const std::filesystem::path canonical_dir = std::filesystem::canonical(dir, ec);
  if (ec) {
    throw std::invalid_argument("cannot canonicalize elastic checkpoint directory: " + dir.string());
  }

  std::set<std::string> shard_names;
  std::unordered_map<std::string, std::string> declared_map;
  for (const auto& [tname, sname_val] : idx_j.at("weight_map").items()) {
    if (tname.empty() || !sname_val.is_string()) {
      throw std::invalid_argument("invalid weight_map entry in model.safetensors.index.json: '" + tname + "'");
    }
    const std::string sname = sname_val.get<std::string>();
    (void)validate_shard_path(dir, canonical_dir, sname);
    shard_names.insert(sname);
    declared_map.emplace(tname, sname);
  }

  for (const std::string& sname : shard_names) {
    const std::filesystem::path sp = validate_shard_path(dir, canonical_dir, sname);
    auto sf = std::make_shared<ingine::SafetensorsFile>(sp);
    if (!sf->open_stat().valid) {
      throw std::invalid_argument("elastic shard is not a regular file: " + sp.string());
    }
    if (sf->is_weight_pack()) {
      throw std::invalid_argument("elastic shard unexpectedly uses INGPACK1 format: " + sp.string());
    }

    ElasticShardInfo si;
    si.filename = sname;
    si.full_path = sp;
    si.file_size = sf->file_size();
    si.data_start = sf->data_offset();
    si.file = sf;

    const std::size_t sidx = set.shards_.size();
    for (const ingine::SafetensorsTensor& t : sf->tensors()) {
      // Fail closed on unknown/unsupported dtypes (SafetensorsFile skips size check when dtype is unknown).
      const std::size_t elem_bytes = ingine::safetensors_dtype_size(t.dtype);
      std::uint64_t expected_bytes = static_cast<std::uint64_t>(elem_bytes);
      for (const std::int64_t dim : t.shape) {
        if (dim < 0) {
          throw std::invalid_argument("tensor '" + t.name + "' has negative/overflowed dimension in " + sname);
        }
        expected_bytes = checked_mul_u64(expected_bytes, static_cast<std::uint64_t>(dim), "tensor shape bytes");
      }
      if (t.bytes != expected_bytes) {
        throw std::invalid_argument("tensor '" + t.name + "' byte size " + std::to_string(t.bytes) +
                                    " disagrees with dtype/shape size " + std::to_string(expected_bytes) + " in " +
                                    sname);
      }
      if (t.offset < si.data_start || t.offset > si.file_size || t.bytes > si.file_size - t.offset) {
        throw std::invalid_argument("tensor '" + t.name + "' span out of bounds in " + sname);
      }

      SafetensorsEntry e;
      e.name = t.name;
      e.dtype = t.dtype;
      e.shape = t.shape;
      e.shard_index = sidx;
      e.data_offset = t.offset;
      e.byte_size = t.bytes;

      set.total_tensor_bytes_ = checked_add_u64(set.total_tensor_bytes_, e.byte_size, "total_tensor_bytes");
      if (!set.tensors_.emplace(e.name, std::move(e)).second) {
        throw std::invalid_argument("duplicate tensor '" + t.name + "' across elastic safetensors shards");
      }
    }
    set.shards_.push_back(std::move(si));
  }

  // Verify every tensor listed in weight_map actually resides in its declared shard.
  for (const auto& [tname, expected_shard] : declared_map) {
    const auto* e = set.find_tensor(tname);
    if (!e) {
      throw std::invalid_argument("weight_map tensor '" + tname + "' missing from shard '" + expected_shard + "'");
    }
    if (set.shards_.at(e->shard_index).filename != expected_shard) {
      throw std::invalid_argument("weight_map tensor '" + tname + "' declared in '" + expected_shard +
                                  "' but found in '" + set.shards_.at(e->shard_index).filename + "'");
    }
  }

  // Derive vocab_size from token_embd.weight and validate config.
  const auto& te = set.require_tensor("token_embd.weight");
  if (te.shape.size() != 2 || te.shape[0] <= 0 ||
      te.shape[0] > static_cast<std::int64_t>(std::numeric_limits<int>::max()) || te.shape[1] <= 0) {
    throw std::invalid_argument("token_embd.weight must have a valid positive 2D shape");
  }
  c.vocab_size = static_cast<int>(te.shape[0]);
  c.finalize_and_validate();

  // Validate full consumer-expected model tensor schema (global dense, per-layer dense/norm/conv,
  // per-layer routed MoE gate/up/down formats/shapes/scale counts/packed spans).
  set.validate_qwen4exp_tensor_schema();

  const ElasticLinearLayout emb_lay = set.validate_dense_linear("token_embd.weight", c.vocab_size, c.hidden_size);
  set.embed_kind_ = emb_lay.kind;
  if (emb_lay.kind == ElasticTensorKind::Fp8) {
    set.embed_scale_ = set.read_scalar_f32(*emb_lay.scale);
  } else if (emb_lay.kind == ElasticTensorKind::Nvfp4) {
    set.embed_scale_ = set.read_scalar_f32(*emb_lay.scale_2);
  } else {
    set.embed_scale_ = 1.0f;
  }

  // Validate embedded host-only PLE shard tensors at ingress against config PLE geometry and row bounds.
  if (set.ple_num_shards_ > 0 && set.ple_format_ != "external") {
    if (c.ple_layers.empty()) {
      throw std::invalid_argument("embedded PLE shards require non-empty ple.layers in config.json");
    }
    const std::int64_t ple_heads_64 =
        (c.ple_ngram_size >= 2 && c.ple_heads_per_ngram > 0)
            ? static_cast<std::int64_t>(c.ple_ngram_size - 1) * static_cast<std::int64_t>(c.ple_heads_per_ngram)
            : 0;
    if (ple_heads_64 <= 0 || ple_heads_64 > 64 || c.ple_head_dim <= 0) {
      throw std::invalid_argument(
          "embedded PLE shards require valid PLE config (ple_n_heads in [1, 64] and ple_head_dim > 0)");
    }
    const std::size_t n_ple_heads = static_cast<std::size_t>(ple_heads_64);
    if (c.ple_head_offsets.size() != n_ple_heads || c.ple_head_vocab_sizes.size() != n_ple_heads) {
      throw std::invalid_argument(
          "embedded PLE shards require ple_head_offsets and ple_head_vocab_sizes length == ple_n_heads");
    }
    const std::int64_t ple_dim = static_cast<std::int64_t>(c.ple_head_dim);
    std::uint64_t total_ple_rows = 0;

    auto check_chunk_rows = [&](const std::string& pref, int idx, std::int64_t rows) {
      if (rows <= 0) {
        throw std::invalid_argument(pref + ": PLE chunk row count must be positive");
      }
      const std::uint64_t rows_u = static_cast<std::uint64_t>(rows);
      if (idx + 1 < set.ple_num_shards_) {
        if (rows_u != set.ple_chunk_rows_) {
          throw std::invalid_argument(pref + ": non-final PLE chunk rows (" + std::to_string(rows_u) +
                                      ") != chunk_rows (" + std::to_string(set.ple_chunk_rows_) + ")");
        }
      } else if (rows_u > set.ple_chunk_rows_) {
        throw std::invalid_argument(pref + ": final PLE chunk rows (" + std::to_string(rows_u) +
                                    ") exceeds chunk_rows (" + std::to_string(set.ple_chunk_rows_) + ")");
      }
      total_ple_rows = checked_add_u64(total_ple_rows, rows_u, "total_ple_rows");
      set.ple_total_rows_ = total_ple_rows;
    };

    if (set.ple_format_ == "nvfp4" || set.ple_format_ == "nvfp4_interleaved") {
      if ((c.ple_head_dim % 16) != 0) {
        throw std::invalid_argument("NVFP4 PLE requires ple_head_dim divisible by 16");
      }
      const std::int64_t interleaved_cols = (ple_dim / 2) + (ple_dim / 16);
      set.ple_chunk_scale2_.resize(static_cast<std::size_t>(set.ple_num_shards_), 1.0f);
      for (int i = 0; i < set.ple_num_shards_; ++i) {
        const std::string pref = "ple.chunk_" + std::to_string(i);
        const auto* inter = set.find_tensor(pref + ".nvfp4_interleaved");
        const auto* w = set.find_tensor(pref + ".weight");
        const auto* sc = set.find_tensor(pref + ".weight_scale");
        const auto& sc2 = set.require_tensor(pref + ".weight_scale_2");
        if (set.ple_format_ == "nvfp4_interleaved") {
          if (inter == nullptr) {
            throw std::invalid_argument(pref + ".nvfp4_interleaved missing for ple.format == nvfp4_interleaved");
          }
          if (w != nullptr || sc != nullptr) {
            throw std::invalid_argument(
                pref + ": split weight/weight_scale disallowed for ple.format == nvfp4_interleaved");
          }
        } else {
          if (inter != nullptr && (w != nullptr || sc != nullptr)) {
            throw std::invalid_argument(pref + ": mixes nvfp4_interleaved and split weight/weight_scale tensors");
          }
        }
        if (inter != nullptr) {
          if (inter->dtype != "U8" || inter->shape.size() != 2 || inter->shape[1] != interleaved_cols) {
            throw std::invalid_argument(pref + ".nvfp4_interleaved dtype/shape mismatch against ple_head_dim");
          }
          check_chunk_rows(pref, i, inter->shape[0]);
        } else {
          const auto& rw = set.require_tensor(pref + ".weight");
          const auto& rsc = set.require_tensor(pref + ".weight_scale");
          if (rw.dtype != "U8" || rw.shape.size() != 2 || rw.shape[1] != ple_dim / 2) {
            throw std::invalid_argument(pref + ".weight NVFP4 dtype/shape mismatch against ple_head_dim");
          }
          check_chunk_rows(pref, i, rw.shape[0]);
          if (rsc.dtype != "F8_E4M3" || rsc.shape.size() != 2 || rsc.shape[0] != rw.shape[0] ||
              rsc.shape[1] != ple_dim / 16) {
            throw std::invalid_argument(pref + ".weight_scale NVFP4 dtype/shape mismatch against ple_head_dim");
          }
        }
        validate_scalar_entry(sc2, pref);
        set.ple_chunk_scale2_[static_cast<std::size_t>(i)] = set.read_scalar_f32(sc2);
      }
    } else if (set.ple_format_ == "q8_0") {
      if ((c.ple_head_dim % 32) != 0) {
        throw std::invalid_argument("Q8_0 PLE requires ple_head_dim divisible by 32");
      }
      const std::int64_t expected_row_bytes = (ple_dim / 32) * 34;
      for (int i = 0; i < set.ple_num_shards_; ++i) {
        const std::string pref = "ple.chunk_" + std::to_string(i);
        const auto& raw = set.require_tensor(pref + ".q8_0_raw");
        if (raw.dtype != "U8" || raw.shape.size() != 2 || raw.shape[1] != expected_row_bytes) {
          throw std::invalid_argument(pref + ".q8_0_raw dtype/shape mismatch against ple_head_dim");
        }
        check_chunk_rows(pref, i, raw.shape[0]);
      }
    } else if (set.ple_format_ == "f32") {
      for (int i = 0; i < set.ple_num_shards_; ++i) {
        const std::string pref = "ple.chunk_" + std::to_string(i);
        const auto& f32 = set.require_tensor(pref + ".f32");
        if (f32.dtype != "F32" || f32.shape.size() != 2 || f32.shape[1] != ple_dim) {
          throw std::invalid_argument(pref + ".f32 dtype/shape mismatch against ple_head_dim");
        }
        check_chunk_rows(pref, i, f32.shape[0]);
      }
    }

    for (std::size_t h = 0; h < n_ple_heads; ++h) {
      const std::uint64_t end_row = checked_add_u64(
          c.ple_head_offsets[h],
          c.ple_head_vocab_sizes[h],
          "ple head end_row");
      if (end_row > total_ple_rows) {
        throw std::invalid_argument("PLE head vocab exceeds embedded PLE shard row count");
      }
    }
  }

  set.identity_.format = ingine::model::CheckpointFormat::Safetensors;
  set.identity_.schema_variant = "qwen4exp_atlas_elastic_" + set.profile_;
  set.identity_.model_id = c.model_name;
  set.identity_.shard_count = static_cast<std::uint32_t>(set.shards_.size());
  set.identity_.weight_manifest_verified = true;
  set.identity_.verification_level = ingine::model::VerificationLevel::HeadersOnly;
  set.resolve_cached_entries();
  set.map_ple_shards();
  return set;
}

Qwen4ExpElasticSet Qwen4ExpElasticSet::inspect_hf_qwen4_moe_headers(const std::filesystem::path& dir) {
  auto read_json = [](const std::filesystem::path& p) {
    std::ifstream in(p);
    if (!in) throw std::invalid_argument("cannot open " + p.string());
    return nlohmann::json::parse(in);
  };

  const auto cfg_j = read_json(dir / "config.json");
  if (!cfg_j.is_object()) {
    throw std::invalid_argument("HF qwen4_moe config.json is not a JSON object");
  }
  const auto& tc = (cfg_j.contains("text_config") && cfg_j["text_config"].is_object()) ? cfg_j["text_config"] : cfg_j;

  Qwen4ExpElasticSet set;
  set.is_hf_qwen4_moe_ = true;
  set.profile_ = "hf_qwen4_moe_fp8";

  if (cfg_j.contains("quantization_config") && cfg_j["quantization_config"].is_object()) {
    const auto& qc = cfg_j["quantization_config"];
    if (qc.contains("weight_block_size") && qc["weight_block_size"].is_array() &&
        qc["weight_block_size"].size() == 2) {
      set.fp8_block_n_ = qc["weight_block_size"][0].get<int>();
      set.fp8_block_k_ = qc["weight_block_size"][1].get<int>();
      if (set.fp8_block_n_ <= 0 || set.fp8_block_k_ <= 0) {
        throw std::invalid_argument("HF qwen4_moe quantization_config.weight_block_size must be positive");
      }
    }
  }

  auto& c = set.config_;
  c.architecture = "qwen4exp";
  c.model_name = dir.filename().empty() ? std::string("Qwen4-35B-A3B-FP8") : dir.filename().string();
  c.vocab_size = tc.at("vocab_size").get<int>();
  c.hidden_size = tc.at("hidden_size").get<int>();
  c.num_hidden_layers = tc.at("num_hidden_layers").get<int>();
  c.max_position_embeddings = tc.value("max_position_embeddings", 1048576);
  c.rms_norm_eps = tc.value("rms_norm_eps", 1e-6f);
  c.hc_mult = tc.at("hc_count").get<int>();
  c.hc_low_rank = tc.at("hc_lowrank").get<int>();
  c.full_attention_interval = tc.value("full_attention_interval", 4);
  c.num_attention_heads = tc.at("num_attention_heads").get<int>();
  c.num_key_value_heads = tc.at("num_key_value_heads").get<int>();
  c.head_dim = tc.at("head_dim").get<int>();

  double partial_rotary_factor = tc.value("partial_rotary_factor", 0.25);
  c.rope_theta = tc.value("rope_theta", 10000000.0f);
  if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
    const auto& rp = tc["rope_parameters"];
    if (rp.contains("rope_theta") && rp["rope_theta"].is_number()) c.rope_theta = rp["rope_theta"].get<float>();
    if (rp.contains("partial_rotary_factor") && rp["partial_rotary_factor"].is_number()) {
      partial_rotary_factor = rp["partial_rotary_factor"].get<double>();
    }
    if (rp.contains("mrope_section") && rp["mrope_section"].is_array()) {
      const auto& rs = rp["mrope_section"];
      for (std::size_t i = 0; i < std::min<std::size_t>(4, rs.size()); ++i) c.rope_sections[i] = rs[i].get<int>();
    }
  }
  c.rotary_dim = static_cast<int>(std::lround(static_cast<double>(c.head_dim) * partial_rotary_factor));

  if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
    c.layer_types.clear();
    c.layer_types.reserve(tc["layer_types"].size());
    for (const auto& lt : tc["layer_types"]) {
      const std::string s = lt.get<std::string>();
      if (s == "linear_attention") {
        c.layer_types.push_back(Qwen4ExpLayerKind::LinearAttention);
      } else if (s == "full_attention" || s == "indexed_attention") {
        c.layer_types.push_back(Qwen4ExpLayerKind::FullAttention);
      } else {
        throw std::invalid_argument("HF qwen4_moe unsupported layer_type '" + s + "'");
      }
    }
  } else {
    c.layer_types.resize(static_cast<std::size_t>(c.num_hidden_layers));
    for (int i = 0; i < c.num_hidden_layers; ++i) {
      c.layer_types[static_cast<std::size_t>(i)] =
          ((i + 1) % c.full_attention_interval == 0) ? Qwen4ExpLayerKind::FullAttention
                                                     : Qwen4ExpLayerKind::LinearAttention;
    }
  }

  c.indexer_head_count = tc.value("indexer_n_heads", 0);
  c.indexer_key_length = tc.value("indexer_head_dim", 0);
  c.indexer_top_k = tc.value("indexer_budget", 0);
  const int idx_cr = tc.value("indexer_compress_ratio", 4);
  c.compress_ratios.assign(static_cast<std::size_t>(c.num_hidden_layers), 0);
  if (c.indexer_head_count > 0 && c.indexer_key_length > 0 && c.indexer_top_k > 0) {
    for (int i = 0; i < c.num_hidden_layers; ++i) {
      if (c.layer_types[static_cast<std::size_t>(i)] == Qwen4ExpLayerKind::FullAttention) {
        c.compress_ratios[static_cast<std::size_t>(i)] = idx_cr;
      }
    }
  }

  c.ssm_conv_kernel = tc.value("linear_conv_kernel_dim", 4);
  c.ssm_state_size = tc.value("linear_key_head_dim", 128);
  c.ssm_group_count = tc.value("linear_num_key_heads", 16);
  c.ssm_time_step_rank = tc.value("linear_num_value_heads", 32);
  const int val_head_dim = tc.value("linear_value_head_dim", c.ssm_state_size);
  if (val_head_dim != c.ssm_state_size) {
    throw std::invalid_argument("HF qwen4_moe linear_value_head_dim must equal linear_key_head_dim");
  }
  c.ssm_inner_size = c.ssm_time_step_rank * val_head_dim;
  c.gdn_repeat_interleave = true;
  c.qsa_exact_tail_only = true;

  c.expert_count = tc.at("num_experts").get<int>();
  c.expert_used_count = tc.at("num_experts_per_tok").get<int>();
  c.expert_ffn_length = tc.at("moe_intermediate_size").get<int>();
  c.shared_expert_ffn_length = tc.value("shared_expert_intermediate_size", 0);
  c.expert_weights_scale = 1.0f;

  if (tc.contains("ple_layer_ids") && tc["ple_layer_ids"].is_array() && !tc["ple_layer_ids"].empty()) {
    for (const auto& lid : tc["ple_layer_ids"]) {
      const int one_based = lid.get<int>();
      if (one_based < 1 || one_based > c.num_hidden_layers) {
        throw std::invalid_argument("HF qwen4_moe ple_layer_ids entry out of 1-based range: " +
                                    std::to_string(one_based));
      }
      c.ple_layers.push_back(one_based - 1);
    }
    c.ple_ngram_size = tc.value("ngram_size", 3);
    c.ple_heads_per_ngram = tc.value("heads_per_ngram", 8);
    c.ple_conv_kernel = tc.value("ple_conv_kernel_size", 4);
    const int n_ple_heads = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram;
    const int ple_embed_dim = tc.value("ple_embed_dim", c.hidden_size);
    if (n_ple_heads <= 0 || (ple_embed_dim % n_ple_heads) != 0) {
      throw std::invalid_argument("HF qwen4_moe invalid ple_embed_dim / ngram_size / heads_per_ngram");
    }
    c.ple_head_dim = ple_embed_dim / n_ple_heads;
    if (tc.contains("eos_token_id")) {
      if (tc["eos_token_id"].is_number_integer()) {
        c.ple_eos_token_id = tc["eos_token_id"].get<std::int32_t>();
      } else if (tc["eos_token_id"].is_array() && !tc["eos_token_id"].empty()) {
        c.ple_eos_token_id = tc["eos_token_id"][0].get<std::int32_t>();
      }
    }
    c.ple_image_token_id = cfg_j.value("image_token_id", 0);
  }

  std::error_code ec;
  const std::filesystem::path canonical_dir = std::filesystem::canonical(dir, ec);
  if (ec) {
    throw std::invalid_argument("cannot canonicalize HF qwen4_moe directory: " + dir.string());
  }

  std::set<std::string> shard_names;
  if (std::filesystem::is_regular_file(dir / "model.safetensors.index.json")) {
    const auto idx_j = read_json(dir / "model.safetensors.index.json");
    if (!idx_j.is_object() || !idx_j.contains("weight_map") || !idx_j["weight_map"].is_object() ||
        idx_j["weight_map"].empty()) {
      throw std::invalid_argument("HF qwen4_moe model.safetensors.index.json missing weight_map");
    }
    for (const auto& [tname, sname_val] : idx_j.at("weight_map").items()) {
      if (tname.empty() || !sname_val.is_string()) {
        throw std::invalid_argument("HF qwen4_moe invalid weight_map entry: '" + tname + "'");
      }
      const std::string sname = sname_val.get<std::string>();
      (void)validate_shard_path(dir, canonical_dir, sname);
      shard_names.insert(sname);
    }
  } else {
    shard_names.insert("model.safetensors");
  }

  auto insert_canon = [&](const std::string& cname, SafetensorsEntry e) {
    e.name = cname;
    set.total_tensor_bytes_ = checked_add_u64(set.total_tensor_bytes_, e.byte_size, "hf total_tensor_bytes");
    if (!set.tensors_.emplace(cname, std::move(e)).second) {
      throw std::invalid_argument("HF qwen4_moe duplicate canonical tensor '" + cname + "'");
    }
  };

  std::map<int, SafetensorsEntry> ple_shards_map;
  std::optional<float> ple_scale_opt;
  std::string ple_shard_dtype;
  bool any_fp8_block_experts = false;

  for (const std::string& sname : shard_names) {
    const std::filesystem::path sp = validate_shard_path(dir, canonical_dir, sname);
    auto sf = std::make_shared<ingine::SafetensorsFile>(sp);
    if (!sf->open_stat().valid || sf->is_weight_pack()) {
      throw std::invalid_argument("HF qwen4_moe invalid safetensors shard: " + sp.string());
    }
    ElasticShardInfo si;
    si.filename = sname;
    si.full_path = sp;
    si.file_size = sf->file_size();
    si.data_start = sf->data_offset();
    si.file = sf;
    const std::size_t sidx = set.shards_.size();

    for (const ingine::SafetensorsTensor& t : sf->tensors()) {
      const std::string_view tn(t.name);
      if (tn.starts_with("visual.") || tn.starts_with("model.visual.") || tn.starts_with("mtp.")) {
        continue;
      }

      // Validate byte span & shape integrity against dtype.
      const std::size_t elem_bytes = ingine::safetensors_dtype_size(t.dtype);
      std::uint64_t expected_bytes = static_cast<std::uint64_t>(elem_bytes);
      for (const std::int64_t dim : t.shape) {
        if (dim < 0) throw std::invalid_argument("HF qwen4_moe negative dim in tensor '" + t.name + "'");
        expected_bytes = checked_mul_u64(expected_bytes, static_cast<std::uint64_t>(dim), "hf tensor shape bytes");
      }
      if (t.bytes != expected_bytes || t.offset < si.data_start || t.offset > si.file_size ||
          t.bytes > si.file_size - t.offset) {
        throw std::invalid_argument("HF qwen4_moe tensor span/size mismatch on '" + t.name + "'");
      }

      SafetensorsEntry base_e;
      base_e.name = t.name;
      base_e.dtype = t.dtype;
      base_e.shape = t.shape;
      base_e.shard_index = sidx;
      base_e.data_offset = t.offset;
      base_e.byte_size = t.bytes;

      // Global tensors.
      if (tn == "model.language_model.embed_tokens.weight" || tn == "model.embed_tokens.weight") {
        insert_canon("token_embd.weight", std::move(base_e));
        continue;
      }
      if (tn == "lm_head.weight") {
        insert_canon("output.weight", std::move(base_e));
        continue;
      }
      if (tn == "model.language_model.hyper_connection_mixer.hc_norm.weight" ||
          tn == "model.hyper_connection_mixer.hc_norm.weight") {
        base_e.transform = TensorReadTransform::AddOne;
        insert_canon("output_hc_norm.weight", std::move(base_e));
        continue;
      }
      if (tn == "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight" ||
          tn == "model.hyper_connection_mixer.input_mix_weight_down.weight") {
        insert_canon("output_hc_down.weight", std::move(base_e));
        continue;
      }
      if (tn == "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight" ||
          tn == "model.hyper_connection_mixer.input_mix_weight_up.weight") {
        insert_canon("output_hc_up.weight", std::move(base_e));
        continue;
      }

      // Layer-scoped tensors: model.language_model.layers.<il>.<rest> or model.layers.<il>.<rest>.
      std::string_view rest;
      if (tn.starts_with("model.language_model.layers.")) {
        rest = tn.substr(std::strlen("model.language_model.layers."));
      } else if (tn.starts_with("model.layers.")) {
        rest = tn.substr(std::strlen("model.layers."));
      } else {
        continue;
      }
      const std::size_t dot = rest.find('.');
      int il = -1;
      if (dot == std::string_view::npos || !parse_nonneg_int(rest.substr(0, dot), il) || il < 0 ||
          il >= c.num_hidden_layers) {
        continue;
      }
      const std::string_view sub = rest.substr(dot + 1);
      const std::string p = "blk." + std::to_string(il) + ".";

      // Hyper-Connections.
      if (sub == "attn_hyper_connection.hc_norm.weight") {
        base_e.transform = TensorReadTransform::AddOne;
        insert_canon(p + "hc_attn_norm.weight", std::move(base_e));
      } else if (sub == "attn_hyper_connection.input_mix_weight_down.weight") {
        insert_canon(p + "hc_attn_down.weight", std::move(base_e));
      } else if (sub == "attn_hyper_connection.input_mix_weight_up.weight") {
        insert_canon(p + "hc_attn_up.weight", std::move(base_e));
      } else if (sub == "attn_hyper_connection.block_inject_weight.weight") {
        insert_canon(p + "hc_attn_inject.weight", std::move(base_e));
      } else if (sub == "mlp_hyper_connection.hc_norm.weight") {
        base_e.transform = TensorReadTransform::AddOne;
        insert_canon(p + "hc_ffn_norm.weight", std::move(base_e));
      } else if (sub == "mlp_hyper_connection.input_mix_weight_down.weight") {
        insert_canon(p + "hc_ffn_down.weight", std::move(base_e));
      } else if (sub == "mlp_hyper_connection.input_mix_weight_up.weight") {
        insert_canon(p + "hc_ffn_up.weight", std::move(base_e));
      } else if (sub == "mlp_hyper_connection.block_inject_weight.weight") {
        insert_canon(p + "hc_ffn_inject.weight", std::move(base_e));
      }
      // PLE layer & n-gram embedding shards.
      else if (sub == "ple.key_proj.weight") {
        insert_canon(p + "ple_key.weight", std::move(base_e));
      } else if (sub == "ple.value_proj.weight") {
        insert_canon(p + "ple_value.weight", std::move(base_e));
      } else if (sub == "ple.norm_key.weight") {
        base_e.transform = TensorReadTransform::AddOne;
        insert_canon(p + "ple_norm_key.weight", std::move(base_e));
      } else if (sub == "ple.norm_query.weight") {
        base_e.transform = TensorReadTransform::AddOne;
        insert_canon(p + "ple_norm_query.weight", std::move(base_e));
      } else if (sub == "ple.norm_conv.weight") {
        base_e.transform = TensorReadTransform::AddOne;
        insert_canon(p + "ple_norm_conv.weight", std::move(base_e));
      } else if (sub == "ple.conv1d.weight") {
        if (base_e.shape.size() == 3 && base_e.shape[1] == 1) {
          base_e.shape = {base_e.shape[0], base_e.shape[2]};
        }
        insert_canon(p + "ple_conv1d.weight", std::move(base_e));
      } else if (sub == "ple.ple_embedding.layer_multipliers") {
        c.ple_layer_multipliers = read_i64_entry_as_u64(*sf, t);
      } else if (sub == "ple.ple_embedding.ngram_heads_offsets") {
        c.ple_head_offsets = read_i64_entry_as_u64(*sf, t);
      } else if (sub == "ple.ple_embedding.ngram_heads_vocab_sizes") {
        c.ple_head_vocab_sizes = read_i64_entry_as_u64(*sf, t);
      } else if (sub == "ple.ple_embedding.ngram_embedding.weight_scale") {
        validate_scalar_entry(base_e, "ple.weight_scale");
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(t.bytes));
        sf->read_range(t.offset, raw.size(), raw.data());
        if (t.dtype == "F32") {
          float sc = 1.0f;
          std::memcpy(&sc, raw.data(), sizeof(float));
          ple_scale_opt = sc;
        } else {
          std::uint16_t b = 0;
          std::memcpy(&b, raw.data(), 2);
          ple_scale_opt = bf16_to_f32_host(b);
        }
      } else if (sub == "ple.ple_embedding.ngram_embedding.weight") {
        ple_shard_dtype = t.dtype;
        ple_shards_map[0] = std::move(base_e);
      } else if (sub.starts_with("ple.ple_embedding.ngram_embedding.shard_") && sub.ends_with(".weight")) {
        const std::string_view mid = sub.substr(
            std::strlen("ple.ple_embedding.ngram_embedding.shard_"),
            sub.size() - std::strlen("ple.ple_embedding.ngram_embedding.shard_") - std::strlen(".weight"));
        int shard_idx = -1;
        if (!parse_nonneg_int(mid, shard_idx)) {
          throw std::invalid_argument("HF qwen4_moe invalid PLE shard index in '" + t.name + "'");
        }
        if (ple_shard_dtype.empty()) {
          ple_shard_dtype = t.dtype;
        } else if (ple_shard_dtype != t.dtype) {
          throw std::invalid_argument("HF qwen4_moe inconsistent PLE shard dtypes");
        }
        ple_shards_map[shard_idx] = std::move(base_e);
      }
      // GDN linear attention.
      else if (sub == "linear_attn.in_proj_qkv.weight") {
        insert_canon(p + "attn_qkv.weight", std::move(base_e));
      } else if (sub == "linear_attn.in_proj_z.weight") {
        insert_canon(p + "attn_gate.weight", std::move(base_e));
      } else if (sub == "linear_attn.in_proj_a.weight") {
        insert_canon(p + "ssm_alpha.weight", std::move(base_e));
      } else if (sub == "linear_attn.in_proj_b.weight") {
        insert_canon(p + "ssm_beta.weight", std::move(base_e));
      } else if (sub == "linear_attn.out_proj.weight") {
        insert_canon(p + "ssm_out.weight", std::move(base_e));
      } else if (sub == "linear_attn.conv1d.weight") {
        if (base_e.shape.size() == 3 && base_e.shape[1] == 1) {
          base_e.shape = {base_e.shape[0], base_e.shape[2]};
        }
        insert_canon(p + "ssm_conv1d.weight", std::move(base_e));
      } else if (sub == "linear_attn.dt_bias") {
        insert_canon(p + "ssm_dt.bias", std::move(base_e));
      } else if (sub == "linear_attn.A_log") {
        base_e.transform = TensorReadTransform::NegExp;
        insert_canon(p + "ssm_a", std::move(base_e));
      } else if (sub == "linear_attn.norm.weight") {
        // Qwen4MoeTextRMSNormGated uses raw weight (NO +1 fold!).
        insert_canon(p + "ssm_norm.weight", std::move(base_e));
      }
      // Full attention + fused QSA indexer (Delta 1 zero-copy slice).
      else if (sub == "self_attn.q_proj.weight") {
        insert_canon(p + "attn_q.weight", std::move(base_e));
      } else if (sub == "self_attn.k_proj.weight") {
        insert_canon(p + "attn_k.weight", std::move(base_e));
      } else if (sub == "self_attn.v_proj.weight") {
        insert_canon(p + "attn_v.weight", std::move(base_e));
      } else if (sub == "self_attn.o_proj.weight") {
        insert_canon(p + "attn_output.weight", std::move(base_e));
      } else if (sub == "self_attn.q_norm.weight") {
        base_e.transform = TensorReadTransform::AddOne;
        insert_canon(p + "attn_q_norm.weight", std::move(base_e));
      } else if (sub == "self_attn.k_norm.weight") {
        base_e.transform = TensorReadTransform::AddOne;
        insert_canon(p + "attn_k_norm.weight", std::move(base_e));
      } else if (sub == "self_attn.indexer.index_qk_proj.weight") {
        if (base_e.dtype != "BF16" && base_e.dtype != "F32") {
          throw std::invalid_argument("HF qwen4_moe index_qk_proj must be BF16 or F32, got '" + base_e.dtype + "'");
        }
        const std::int64_t q_rows =
            static_cast<std::int64_t>(c.indexer_head_count) * static_cast<std::int64_t>(c.indexer_key_length);
        const std::int64_t k_rows = static_cast<std::int64_t>(c.indexer_key_length);
        if (base_e.shape.size() != 2 || base_e.shape[0] != (q_rows + k_rows) || base_e.shape[1] != c.hidden_size) {
          throw std::invalid_argument("HF qwen4_moe index_qk_proj shape mismatch at layer " + std::to_string(il));
        }
        const std::uint64_t eb = (base_e.dtype == "BF16") ? 2u : 4u;
        const std::uint64_t q_bytes =
            checked_mul_u64(checked_mul_u64(static_cast<std::uint64_t>(q_rows),
                                            static_cast<std::uint64_t>(c.hidden_size), "qsa q_proj numel"),
                            eb, "qsa q_proj bytes");
        const std::uint64_t k_bytes =
            checked_mul_u64(checked_mul_u64(static_cast<std::uint64_t>(k_rows),
                                            static_cast<std::uint64_t>(c.hidden_size), "qsa k_proj numel"),
                            eb, "qsa k_proj bytes");
        SafetensorsEntry qe = base_e;
        qe.shape = {q_rows, c.hidden_size};
        qe.byte_size = q_bytes;
        SafetensorsEntry ke = base_e;
        ke.shape = {k_rows, c.hidden_size};
        ke.data_offset = checked_add_u64(base_e.data_offset, q_bytes, "qsa k_proj offset");
        ke.byte_size = k_bytes;
        insert_canon(p + "indexer.q_proj.weight", std::move(qe));
        insert_canon(p + "indexer.k_proj.weight", std::move(ke));
      } else if (sub == "self_attn.indexer.q_layernorm.weight") {
        base_e.transform = TensorReadTransform::AddOne;
        insert_canon(p + "indexer.q_norm.weight", std::move(base_e));
      } else if (sub == "self_attn.indexer.k_layernorm.weight") {
        base_e.transform = TensorReadTransform::AddOne;
        insert_canon(p + "indexer.k_norm.weight", std::move(base_e));
      }
      // MoE router + shared expert + per-expert 128x128 block-FP8 weights.
      else if (sub == "mlp.gate.weight") {
        insert_canon(p + "ffn_gate_inp.weight", std::move(base_e));
      } else if (sub == "mlp.shared_expert_gate.weight") {
        if (base_e.shape.size() == 2 && base_e.shape[0] == 1) {
          base_e.shape = {base_e.shape[1]};
        }
        insert_canon(p + "ffn_gate_inp_shexp.weight", std::move(base_e));
      } else if (sub == "mlp.shared_expert.gate_proj.weight") {
        insert_canon(p + "ffn_gate_shexp.weight", std::move(base_e));
      } else if (sub == "mlp.shared_expert.up_proj.weight") {
        insert_canon(p + "ffn_up_shexp.weight", std::move(base_e));
      } else if (sub == "mlp.shared_expert.down_proj.weight") {
        insert_canon(p + "ffn_down_shexp.weight", std::move(base_e));
      } else if (sub.starts_with("mlp.experts.")) {
        const std::string_view erest = sub.substr(std::strlen("mlp.experts."));
        const std::size_t edot = erest.find('.');
        int e_idx = -1;
        if (edot != std::string_view::npos && parse_nonneg_int(erest.substr(0, edot), e_idx) && e_idx >= 0 &&
            e_idx < c.expert_count) {
          const std::string_view esub = erest.substr(edot + 1);
          const std::string es = std::to_string(e_idx);
          if (esub == "gate_proj.weight") {
            if (base_e.dtype == "F8_E4M3") {
              set.layer_kinds_[p + "ffn_gate_exps"] = ElasticTensorKind::Fp8Block128;
              any_fp8_block_experts = true;
            }
            insert_canon(p + "ffn_gate_exps." + es + ".weight", std::move(base_e));
          } else if (esub == "gate_proj.weight_scale_inv") {
            insert_canon(p + "ffn_gate_exps." + es + ".weight_scale_inv", std::move(base_e));
          } else if (esub == "up_proj.weight") {
            if (base_e.dtype == "F8_E4M3") {
              set.layer_kinds_[p + "ffn_up_exps"] = ElasticTensorKind::Fp8Block128;
              any_fp8_block_experts = true;
            }
            insert_canon(p + "ffn_up_exps." + es + ".weight", std::move(base_e));
          } else if (esub == "up_proj.weight_scale_inv") {
            insert_canon(p + "ffn_up_exps." + es + ".weight_scale_inv", std::move(base_e));
          } else if (esub == "down_proj.weight") {
            if (base_e.dtype == "F8_E4M3") {
              set.layer_kinds_[p + "ffn_down_exps"] = ElasticTensorKind::Fp8Block128;
              any_fp8_block_experts = true;
            }
            insert_canon(p + "ffn_down_exps." + es + ".weight", std::move(base_e));
          } else if (esub == "down_proj.weight_scale_inv") {
            insert_canon(p + "ffn_down_exps." + es + ".weight_scale_inv", std::move(base_e));
          }
        }
      }
    }
    set.shards_.push_back(std::move(si));
  }

  // Register PLE shards (FP8/BF16/F32) under canonical ple.chunk_{i}.{fp8|bf16|f32} names.
  if (!ple_shards_map.empty()) {
    set.ple_num_shards_ = static_cast<int>(ple_shards_map.size());
    std::string ext;
    if (ple_shard_dtype == "F8_E4M3") {
      set.ple_format_ = "fp8";
      ext = ".fp8";
      if (!ple_scale_opt.has_value()) {
        throw std::invalid_argument("HF qwen4_moe FP8 PLE shards missing ngram_embedding.weight_scale");
      }
    } else if (ple_shard_dtype == "BF16") {
      set.ple_format_ = "bf16";
      ext = ".bf16";
    } else if (ple_shard_dtype == "F32") {
      set.ple_format_ = "f32";
      ext = ".f32";
    } else {
      throw std::invalid_argument("HF qwen4_moe unsupported PLE shard dtype '" + ple_shard_dtype + "'");
    }
    const float ple_scale = ple_scale_opt.value_or(1.0f);
    set.ple_chunk_scale2_.assign(static_cast<std::size_t>(set.ple_num_shards_), ple_scale);
    std::uint64_t total_ple_rows = 0;
    for (int i = 0; i < set.ple_num_shards_; ++i) {
      auto it = ple_shards_map.find(i);
      if (it == ple_shards_map.end()) {
        throw std::invalid_argument("HF qwen4_moe non-contiguous PLE shard index missing shard_" + std::to_string(i));
      }
      auto& e = it->second;
      if (e.shape.size() != 2 || e.shape[0] <= 0 || e.shape[1] != c.ple_head_dim) {
        throw std::invalid_argument("HF qwen4_moe PLE shard_" + std::to_string(i) + " shape mismatch");
      }
      const std::uint64_t rows = static_cast<std::uint64_t>(e.shape[0]);
      if (i == 0) {
        set.ple_chunk_rows_ = rows;
      } else if (i + 1 < set.ple_num_shards_ && rows != set.ple_chunk_rows_) {
        throw std::invalid_argument("HF qwen4_moe non-final PLE shard_" + std::to_string(i) + " row count mismatch");
      } else if (rows > set.ple_chunk_rows_) {
        throw std::invalid_argument("HF qwen4_moe final PLE shard_" + std::to_string(i) + " exceeds chunk_rows");
      }
      total_ple_rows = checked_add_u64(total_ple_rows, rows, "hf total_ple_rows");
      insert_canon("ple.chunk_" + std::to_string(i) + ext, std::move(e));
    }
    set.ple_total_rows_ = total_ple_rows;
    // Check PLE head ranges fit inside total_ple_rows.
    const std::size_t n_ple_heads = static_cast<std::size_t>(std::max(0, c.ple_n_heads()));
    if (c.ple_head_offsets.size() == n_ple_heads && c.ple_head_vocab_sizes.size() == n_ple_heads) {
      for (std::size_t h = 0; h < n_ple_heads; ++h) {
        if (checked_add_u64(c.ple_head_offsets[h], c.ple_head_vocab_sizes[h], "hf ple end_row") > total_ple_rows) {
          throw std::invalid_argument("HF qwen4_moe PLE head vocab exceeds PLE shard row count");
        }
      }
    }
  } else {
    set.ple_format_ = "external";
    set.ple_num_shards_ = 0;
  }

  const auto& te = set.require_tensor("token_embd.weight");
  if (te.shape.size() != 2 || te.shape[0] <= 0 || te.shape[1] != c.hidden_size) {
    throw std::invalid_argument("HF qwen4_moe embed_tokens.weight shape mismatch");
  }
  c.vocab_size = static_cast<int>(te.shape[0]);
  c.finalize_and_validate();

  set.validate_qwen4exp_tensor_schema();
  const ElasticLinearLayout emb_lay = set.validate_dense_linear("token_embd.weight", c.vocab_size, c.hidden_size);
  set.embed_kind_ = emb_lay.kind;
  set.embed_scale_ = 1.0f;

  set.profile_ = any_fp8_block_experts ? "hf_qwen4_moe_fp8" : "hf_qwen4_moe_bf16";
  set.identity_.format = ingine::model::CheckpointFormat::Safetensors;
  set.identity_.schema_variant = any_fp8_block_experts ? "qwen4_moe_hf_fp8_block128" : "qwen4_moe_hf_bf16";
  set.identity_.model_id = c.model_name;
  set.identity_.shard_count = static_cast<std::uint32_t>(set.shards_.size());
  set.identity_.weight_manifest_verified = true;
  set.identity_.verification_level = ingine::model::VerificationLevel::HeadersOnly;
  set.resolve_cached_entries();
  set.map_ple_shards();
  return set;
}

Qwen4ExpElasticSet::Qwen4ExpElasticSet(const Qwen4ExpElasticSet& other)
    : config_(other.config_),
      identity_(other.identity_),
      profile_(other.profile_),
      ple_format_(other.ple_format_),
      is_hf_qwen4_moe_(other.is_hf_qwen4_moe_),
      fp8_block_n_(other.fp8_block_n_),
      fp8_block_k_(other.fp8_block_k_),
      ple_mmap_active_(other.ple_mmap_active_),
      ple_mmap_bytes_(other.ple_mmap_bytes_),
      ple_num_shards_(other.ple_num_shards_),
      ple_chunk_rows_(other.ple_chunk_rows_),
      total_tensor_bytes_(other.total_tensor_bytes_),
      shards_(other.shards_),
      tensors_(other.tensors_),
      layer_kinds_(other.layer_kinds_),
      ple_chunk_scale2_(other.ple_chunk_scale2_),
      embed_scale_(other.embed_scale_),
      embed_kind_(other.embed_kind_) {
  resolve_cached_entries();
}

Qwen4ExpElasticSet& Qwen4ExpElasticSet::operator=(const Qwen4ExpElasticSet& other) {
  if (this == &other) return *this;
  config_ = other.config_;
  identity_ = other.identity_;
  profile_ = other.profile_;
  ple_format_ = other.ple_format_;
  is_hf_qwen4_moe_ = other.is_hf_qwen4_moe_;
  fp8_block_n_ = other.fp8_block_n_;
  fp8_block_k_ = other.fp8_block_k_;
  ple_mmap_active_ = other.ple_mmap_active_;
  ple_mmap_bytes_ = other.ple_mmap_bytes_;
  ple_num_shards_ = other.ple_num_shards_;
  ple_chunk_rows_ = other.ple_chunk_rows_;
  total_tensor_bytes_ = other.total_tensor_bytes_;
  shards_ = other.shards_;
  tensors_ = other.tensors_;
  layer_kinds_ = other.layer_kinds_;
  ple_chunk_scale2_ = other.ple_chunk_scale2_;
  embed_scale_ = other.embed_scale_;
  embed_kind_ = other.embed_kind_;
  resolve_cached_entries();
  return *this;
}

void Qwen4ExpElasticSet::resolve_cached_entries() {
  embed_weight_entry_ = find_tensor("token_embd.weight");
  embed_scale_entry_ = (embed_kind_ == ElasticTensorKind::Nvfp4) ? find_tensor("token_embd.weight_scale") : nullptr;
  ple_chunk_entries_.clear();
  if (ple_num_shards_ <= 0 || ple_format_ == "external") return;
  ple_chunk_entries_.resize(static_cast<std::size_t>(ple_num_shards_));
  for (int i = 0; i < ple_num_shards_; ++i) {
    const std::string pref = "ple.chunk_" + std::to_string(i);
    auto& dst = ple_chunk_entries_[static_cast<std::size_t>(i)];
    if (ple_format_ == "f32") {
      dst.f32 = find_tensor(pref + ".f32");
    } else if (ple_format_ == "bf16") {
      dst.bf16 = find_tensor(pref + ".bf16");
    } else if (ple_format_ == "fp8") {
      dst.fp8 = find_tensor(pref + ".fp8");
      dst.scale2 = (static_cast<std::size_t>(i) < ple_chunk_scale2_.size())
                       ? ple_chunk_scale2_[static_cast<std::size_t>(i)]
                       : 1.0f;
    } else if (ple_format_ == "q8_0") {
      dst.q8_0_raw = find_tensor(pref + ".q8_0_raw");
    } else if (ple_format_ == "nvfp4" || ple_format_ == "nvfp4_interleaved") {
      dst.nvfp4_interleaved = find_tensor(pref + ".nvfp4_interleaved");
      if (dst.nvfp4_interleaved == nullptr) {
        dst.codes = find_tensor(pref + ".weight");
        dst.scales = find_tensor(pref + ".weight_scale");
      }
      dst.scale2 = (static_cast<std::size_t>(i) < ple_chunk_scale2_.size())
                       ? ple_chunk_scale2_[static_cast<std::size_t>(i)]
                       : 1.0f;
    }
  }
}

void Qwen4ExpElasticSet::map_ple_shards() noexcept {
  ple_mmap_active_ = false;
  ple_mmap_bytes_ = 0;
  if (ple_chunk_entries_.empty()) return;
  std::set<std::size_t> ple_shard_ids;
  auto collect = [&](const SafetensorsEntry* e) {
    if (e != nullptr && e->shard_index < shards_.size()) ple_shard_ids.insert(e->shard_index);
  };
  for (const auto& ch : ple_chunk_entries_) {
    collect(ch.f32);
    collect(ch.bf16);
    collect(ch.fp8);
    collect(ch.q8_0_raw);
    collect(ch.nvfp4_interleaved);
    collect(ch.codes);
    collect(ch.scales);
  }
  for (std::size_t sidx : ple_shard_ids) {
    auto& si = shards_[sidx];
    if (!si.file || si.file->is_weight_pack() || si.file->fd() < 0 || si.file_size == 0) continue;
    if (!si.mmap) {
      auto region = std::make_shared<MappedShardRegion>(si.file->fd(), si.file_size);
      if (region->base != nullptr) {
        si.mmap = std::move(region);
      }
    }
    if (si.mmap && si.mmap->base != nullptr) {
      ple_mmap_active_ = true;
      ple_mmap_bytes_ += static_cast<std::uint64_t>(si.mmap->size);
    }
  }
}

const std::uint8_t* Qwen4ExpElasticSet::try_mmap_ptr(const SafetensorsEntry& entry, std::uint64_t rel_offset,
                                                     std::size_t len) const noexcept {
  if (entry.shard_index >= shards_.size()) return nullptr;
  const auto& si = shards_[entry.shard_index];
  if (!si.mmap || si.mmap->base == nullptr) return nullptr;
  if (rel_offset > entry.byte_size || len > entry.byte_size - rel_offset) return nullptr;
  if (entry.data_offset > std::numeric_limits<std::uint64_t>::max() - rel_offset) return nullptr;
  const std::uint64_t abs_off = entry.data_offset + rel_offset;
  if (abs_off > si.mmap->size || len > si.mmap->size - abs_off) return nullptr;
  return si.mmap->base + abs_off;
}

const SafetensorsEntry* Qwen4ExpElasticSet::find_tensor(const std::string& name) const noexcept {
  const auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const SafetensorsEntry& Qwen4ExpElasticSet::require_tensor(const std::string& name) const {
  const auto* e = find_tensor(name);
  if (!e) throw std::invalid_argument("missing Elastic safetensors entry: " + name);
  return *e;
}

std::optional<ElasticTensorKind> Qwen4ExpElasticSet::find_layer_kind(const std::string& prefix) const noexcept {
  const auto it = layer_kinds_.find(prefix);
  if (it == layer_kinds_.end()) return std::nullopt;
  return it->second;
}

ElasticTensorKind Qwen4ExpElasticSet::layer_kind(const std::string& prefix) const noexcept {
  const auto it = layer_kinds_.find(prefix);
  return it == layer_kinds_.end() ? ElasticTensorKind::F32 : it->second;
}

const SafetensorsEntry& Qwen4ExpElasticSet::validate_f32_tensor(
    const std::string& name, std::span<const std::int64_t> expected_shape) const {
  const auto& e = require_tensor(name);
  if (e.dtype != "F32" && e.dtype != "BF16") {
    throw std::invalid_argument("tensor '" + name + "' expected F32 or BF16 dtype, got '" + e.dtype + "'");
  }
  const std::string prefix = strip_weight_suffix(name);
  if (const auto declared = find_layer_kind(prefix); declared.has_value()) {
    if (*declared == ElasticTensorKind::F32 && e.dtype != "F32") {
      throw std::invalid_argument("tensor '" + name + "' declared F32 in quantized_layers but stored as '" + e.dtype +
                                  "'");
    }
    if (*declared == ElasticTensorKind::Bf16 && e.dtype != "BF16") {
      throw std::invalid_argument("tensor '" + name + "' declared BF16 in quantized_layers but stored as '" + e.dtype +
                                  "'");
    }
    if (*declared != ElasticTensorKind::F32 && *declared != ElasticTensorKind::Bf16) {
      throw std::invalid_argument("tensor '" + name + "' unexpectedly marked with quantized algo in quantized_layers");
    }
  }
  if (e.shape.size() != expected_shape.size()) {
    throw std::invalid_argument("tensor '" + name + "' rank mismatch: expected " +
                                std::to_string(expected_shape.size()) + ", got " + std::to_string(e.shape.size()));
  }
  std::uint64_t numel = 1;
  for (std::size_t i = 0; i < expected_shape.size(); ++i) {
    if (expected_shape[i] <= 0) {
      throw std::invalid_argument("tensor '" + name + "' invalid expected dim[" + std::to_string(i) + "]");
    }
    if (e.shape[i] != expected_shape[i]) {
      throw std::invalid_argument("tensor '" + name + "' dim[" + std::to_string(i) + "] mismatch: expected " +
                                  std::to_string(expected_shape[i]) + ", got " + std::to_string(e.shape[i]));
    }
    numel = checked_mul_u64(numel, static_cast<std::uint64_t>(expected_shape[i]), "validate_f32_tensor numel");
  }
  const std::uint64_t elem_bytes = (e.dtype == "F32") ? 4u : 2u;
  const std::uint64_t expected_bytes = checked_mul_u64(numel, elem_bytes, "validate_f32_tensor bytes");
  if (e.byte_size != expected_bytes) {
    throw std::invalid_argument("tensor '" + name + "' byte size mismatch: expected " +
                                std::to_string(expected_bytes) + ", got " + std::to_string(e.byte_size));
  }
  return e;
}

ElasticLinearLayout Qwen4ExpElasticSet::validate_dense_linear(const std::string& weight_name, int expected_out_features,
                                                              int expected_in_features) const {
  if (expected_out_features <= 0 || expected_in_features <= 0) {
    throw std::invalid_argument("validate_dense_linear invalid expected dimensions on '" + weight_name + "'");
  }
  const std::string prefix = strip_weight_suffix(weight_name);
  const auto declared = find_layer_kind(prefix);
  const auto& ew = require_tensor(weight_name);
  const std::uint64_t out_u = static_cast<std::uint64_t>(expected_out_features);
  const std::uint64_t in_u = static_cast<std::uint64_t>(expected_in_features);

  ElasticLinearLayout lay;
  lay.weight = &ew;
  lay.out_features = expected_out_features;
  lay.in_features = expected_in_features;

  if (declared.has_value() && *declared == ElasticTensorKind::Fp8Block128) {
    if (ew.dtype != "F8_E4M3") {
      throw std::invalid_argument("dense block-FP8 weight '" + weight_name + "' must have dtype F8_E4M3, got '" +
                                  ew.dtype + "'");
    }
    if (ew.shape.size() != 2 || ew.shape[0] != expected_out_features || ew.shape[1] != expected_in_features) {
      throw std::invalid_argument("dense block-FP8 weight '" + weight_name + "' shape mismatch");
    }
    const std::uint64_t expected_w_bytes = checked_mul_u64(out_u, in_u, "dense block fp8 bytes");
    if (ew.byte_size != expected_w_bytes) {
      throw std::invalid_argument("dense block-FP8 weight '" + weight_name + "' byte size mismatch");
    }
    const int s_rows = (expected_out_features + fp8_block_n_ - 1) / fp8_block_n_;
    const int s_cols = (expected_in_features + fp8_block_k_ - 1) / fp8_block_k_;
    const auto& esc = require_tensor(prefix + ".weight_scale_inv");
    if ((esc.dtype != "F32" && esc.dtype != "BF16") || esc.shape.size() != 2 || esc.shape[0] != s_rows ||
        esc.shape[1] != s_cols) {
      throw std::invalid_argument("dense block-FP8 scale '" + esc.name + "' shape/dtype mismatch");
    }
    const std::uint64_t scale_elems = checked_mul_u64(static_cast<std::uint64_t>(s_rows),
                                                      static_cast<std::uint64_t>(s_cols), "dense block fp8 scale elems");
    const std::uint64_t eb = (esc.dtype == "F32") ? 4u : 2u;
    if (esc.byte_size != checked_mul_u64(scale_elems, eb, "dense block fp8 scale bytes")) {
      throw std::invalid_argument("dense block-FP8 scale '" + esc.name + "' byte size mismatch");
    }
    lay.kind = ElasticTensorKind::Fp8Block128;
    lay.scale = &esc;
    lay.expected_weight_bytes = expected_w_bytes;
    lay.expected_scale_bytes = checked_mul_u64(scale_elems, sizeof(float), "dense block fp8 f32 scale bytes");
    return lay;
  }

  if (declared.has_value() && *declared == ElasticTensorKind::Fp8) {
    if (ew.dtype != "F8_E4M3") {
      throw std::invalid_argument("dense FP8 weight '" + weight_name + "' must have dtype F8_E4M3, got '" + ew.dtype +
                                  "'");
    }
    if (ew.shape.size() != 2 || ew.shape[0] != expected_out_features || ew.shape[1] != expected_in_features) {
      throw std::invalid_argument("dense FP8 weight '" + weight_name + "' shape mismatch against expected [" +
                                  std::to_string(expected_out_features) + ", " + std::to_string(expected_in_features) +
                                  "]");
    }
    const std::uint64_t expected_w_bytes = checked_mul_u64(out_u, in_u, "dense fp8 bytes");
    if (ew.byte_size != expected_w_bytes) {
      throw std::invalid_argument("dense FP8 weight '" + weight_name + "' byte size mismatch");
    }
    const auto& esc = require_tensor(prefix + ".weight_scale");
    validate_scalar_entry(esc, prefix);
    lay.kind = ElasticTensorKind::Fp8;
    lay.scale = &esc;
    lay.expected_weight_bytes = expected_w_bytes;
    lay.expected_scale_bytes = esc.byte_size;
    return lay;
  }

  if (declared.has_value() && is_packed_codebook_kind(*declared)) {
    const std::uint64_t packed_in = packed_code_width_for_kind(*declared, expected_in_features, prefix);
    const std::uint64_t scale_in = in_u / 16u;
    if (ew.dtype != "U8") {
      throw std::invalid_argument("dense packed weight '" + weight_name + "' must have dtype U8, got '" + ew.dtype +
                                  "'");
    }
    if (ew.shape.size() != 2 || ew.shape[0] != expected_out_features ||
        ew.shape[1] != static_cast<std::int64_t>(packed_in)) {
      throw std::invalid_argument("dense packed weight '" + weight_name + "' shape mismatch against expected [" +
                                  std::to_string(expected_out_features) + ", " + std::to_string(packed_in) + "]");
    }
    const std::uint64_t expected_w_bytes = checked_mul_u64(out_u, packed_in, "dense packed weight bytes");
    if (ew.byte_size != expected_w_bytes) {
      throw std::invalid_argument("dense packed weight '" + weight_name + "' byte size mismatch");
    }

    const auto& esc = require_tensor(prefix + ".weight_scale");
    if (esc.dtype != "F8_E4M3") {
      throw std::invalid_argument("dense packed scale '" + esc.name + "' must have dtype F8_E4M3, got '" + esc.dtype +
                                  "'");
    }
    if (esc.shape.size() != 2 || esc.shape[0] != expected_out_features ||
        esc.shape[1] != static_cast<std::int64_t>(scale_in)) {
      throw std::invalid_argument("dense packed scale '" + esc.name + "' shape mismatch against expected [" +
                                  std::to_string(expected_out_features) + ", " + std::to_string(scale_in) + "]");
    }
    const std::uint64_t expected_s_bytes = checked_mul_u64(out_u, scale_in, "dense packed scale bytes");
    if (esc.byte_size != expected_s_bytes) {
      throw std::invalid_argument("dense packed scale '" + esc.name + "' byte size mismatch");
    }

    const auto& esc2 = require_tensor(prefix + ".weight_scale_2");
    validate_scalar_entry(esc2, prefix);

    lay.kind = *declared;
    lay.scale = &esc;
    lay.scale_2 = &esc2;
    lay.expected_weight_bytes = expected_w_bytes;
    lay.expected_scale_bytes = expected_s_bytes;
    return lay;
  }

  // Unquantized 2D dense weight: strictly F32 or BF16 only (never treat arbitrary non-BF16 dtypes as F32).
  if (ew.dtype != "F32" && ew.dtype != "BF16") {
    throw std::invalid_argument("dense weight '" + weight_name + "' unsupported unquantized dtype '" + ew.dtype +
                                "' (expected F32 or BF16)");
  }
  if (declared.has_value()) {
    if (*declared == ElasticTensorKind::F32 && ew.dtype != "F32") {
      throw std::invalid_argument("dense weight '" + weight_name + "' declared F32 but stored as '" + ew.dtype + "'");
    }
    if (*declared == ElasticTensorKind::Bf16 && ew.dtype != "BF16") {
      throw std::invalid_argument("dense weight '" + weight_name + "' declared BF16 but stored as '" + ew.dtype + "'");
    }
  }
  if (ew.shape.size() != 2 || ew.shape[0] != expected_out_features || ew.shape[1] != expected_in_features) {
    throw std::invalid_argument("dense weight '" + weight_name + "' shape mismatch against expected [" +
                                std::to_string(expected_out_features) + ", " + std::to_string(expected_in_features) +
                                "]");
  }
  const std::uint64_t elem_bytes = (ew.dtype == "BF16") ? 2u : 4u;
  const std::uint64_t expected_w_bytes =
      checked_mul_u64(checked_mul_u64(out_u, in_u, "dense numel"), elem_bytes, "dense bytes");
  if (ew.byte_size != expected_w_bytes) {
    throw std::invalid_argument("dense weight '" + weight_name + "' byte size mismatch");
  }
  lay.kind = (ew.dtype == "BF16") ? ElasticTensorKind::Bf16 : ElasticTensorKind::F32;
  lay.expected_weight_bytes = expected_w_bytes;
  lay.expected_scale_bytes = 0;
  return lay;
}

ElasticExpertLayout Qwen4ExpElasticSet::validate_moe_experts(const std::string& prefix, int expected_expert_count,
                                                             int expected_out_features,
                                                             int expected_in_features) const {
  if (expected_expert_count <= 0 || expected_out_features <= 0 || expected_in_features <= 0) {
    throw std::invalid_argument("validate_moe_experts invalid expected dimensions on '" + prefix + "'");
  }
  const auto declared = find_layer_kind(prefix);
  if (declared.has_value() && *declared == ElasticTensorKind::Fp8Block128) {
    const std::uint64_t out_u = static_cast<std::uint64_t>(expected_out_features);
    const std::uint64_t in_u = static_cast<std::uint64_t>(expected_in_features);
    const int bn = fp8_block_n_;
    const int bk = fp8_block_k_;
    const int s_rows = (expected_out_features + bn - 1) / bn;
    const int s_cols = (expected_in_features + bk - 1) / bk;
    const std::uint64_t per_exp_code_bytes = checked_mul_u64(out_u, in_u, "moe fp8 block code bytes");
    const std::uint64_t per_exp_scale_elems =
        checked_mul_u64(static_cast<std::uint64_t>(s_rows), static_cast<std::uint64_t>(s_cols),
                        "moe fp8 block scale elems");
    const std::uint64_t per_exp_scale_f32_bytes =
        checked_mul_u64(per_exp_scale_elems, sizeof(float), "moe fp8 block scale bytes");

    ElasticExpertLayout lay;
    lay.kind = ElasticTensorKind::Fp8Block128;
    lay.expert_count = expected_expert_count;
    lay.out_features = expected_out_features;
    lay.in_features = expected_in_features;
    lay.block_n = bn;
    lay.block_k = bk;
    lay.per_expert_code_bytes = per_exp_code_bytes;
    lay.per_expert_scale_bytes = per_exp_scale_f32_bytes;

    if (find_tensor(prefix + ".0.weight") != nullptr) {
      lay.per_expert_weights.reserve(static_cast<std::size_t>(expected_expert_count));
      lay.per_expert_scales.reserve(static_cast<std::size_t>(expected_expert_count));
      for (int e = 0; e < expected_expert_count; ++e) {
        const std::string ep = prefix + "." + std::to_string(e);
        const auto& ew = require_tensor(ep + ".weight");
        if (ew.dtype != "F8_E4M3" || ew.shape.size() != 2 || ew.shape[0] != expected_out_features ||
            ew.shape[1] != expected_in_features || ew.byte_size != per_exp_code_bytes) {
          throw std::invalid_argument("MoE FP8 block weight mismatch on '" + ew.name + "'");
        }
        const auto& esc = require_tensor(ep + ".weight_scale_inv");
        if ((esc.dtype != "F32" && esc.dtype != "BF16") || esc.shape.size() != 2 || esc.shape[0] != s_rows ||
            esc.shape[1] != s_cols) {
          throw std::invalid_argument("MoE FP8 block weight_scale_inv mismatch on '" + esc.name + "'");
        }
        const std::uint64_t eb = (esc.dtype == "F32") ? 4u : 2u;
        if (esc.byte_size != checked_mul_u64(per_exp_scale_elems, eb, "moe fp8 scale bytes")) {
          throw std::invalid_argument("MoE FP8 block weight_scale_inv byte size mismatch on '" + esc.name + "'");
        }
        lay.per_expert_weights.push_back(&ew);
        lay.per_expert_scales.push_back(&esc);
      }
      lay.weight = lay.per_expert_weights.front();
      lay.scale = lay.per_expert_scales.front();
      return lay;
    }

    const std::uint64_t e_u = static_cast<std::uint64_t>(expected_expert_count);
    const auto& ew = require_tensor(prefix + ".weight");
    if (ew.dtype != "F8_E4M3" || ew.shape.size() != 3 || ew.shape[0] != expected_expert_count ||
        ew.shape[1] != expected_out_features || ew.shape[2] != expected_in_features ||
        ew.byte_size != checked_mul_u64(e_u, per_exp_code_bytes, "moe fp8 3d weight bytes")) {
      throw std::invalid_argument("MoE stacked FP8 block weight mismatch on '" + ew.name + "'");
    }
    const auto& esc = require_tensor(prefix + ".weight_scale_inv");
    if ((esc.dtype != "F32" && esc.dtype != "BF16") || esc.shape.size() != 3 ||
        esc.shape[0] != expected_expert_count || esc.shape[1] != s_rows || esc.shape[2] != s_cols) {
      throw std::invalid_argument("MoE stacked FP8 block scale mismatch on '" + esc.name + "'");
    }
    lay.weight = &ew;
    lay.scale = &esc;
    return lay;
  }

  if (!declared.has_value() || !is_packed_codebook_kind(*declared)) {
    throw std::invalid_argument("MoE expert tensor '" + prefix +
                                "' must declare quant_algo in {NVFP4, ATLAS3, ATLAS2, Fp8Block128}");
  }

  const std::uint64_t e_u = static_cast<std::uint64_t>(expected_expert_count);
  const std::uint64_t out_u = static_cast<std::uint64_t>(expected_out_features);
  const std::uint64_t in_u = static_cast<std::uint64_t>(expected_in_features);
  const std::uint64_t packed_in = packed_code_width_for_kind(*declared, expected_in_features, prefix);
  const std::uint64_t scale_in = in_u / 16u;

  const std::uint64_t per_exp_code_bytes = checked_mul_u64(out_u, packed_in, "moe per-expert code bytes");
  const std::uint64_t total_code_bytes = checked_mul_u64(e_u, per_exp_code_bytes, "moe total code bytes");
  const std::uint64_t per_exp_scale_bytes = checked_mul_u64(out_u, scale_in, "moe per-expert scale bytes");
  const std::uint64_t total_scale_bytes = checked_mul_u64(e_u, per_exp_scale_bytes, "moe total scale bytes");

  const auto& ew = require_tensor(prefix + ".weight");
  if (ew.dtype != "U8") {
    throw std::invalid_argument("MoE weight '" + ew.name + "' must have dtype U8, got '" + ew.dtype + "'");
  }
  if (ew.shape.size() != 3 || ew.shape[0] != expected_expert_count || ew.shape[1] != expected_out_features ||
      ew.shape[2] != static_cast<std::int64_t>(packed_in)) {
    throw std::invalid_argument("MoE weight '" + ew.name + "' shape mismatch against expected [" +
                                std::to_string(expected_expert_count) + ", " + std::to_string(expected_out_features) +
                                ", " + std::to_string(packed_in) + "]");
  }
  if (ew.byte_size != total_code_bytes) {
    throw std::invalid_argument("MoE weight '" + ew.name + "' byte size mismatch: expected " +
                                std::to_string(total_code_bytes) + ", got " + std::to_string(ew.byte_size));
  }

  const auto& esc = require_tensor(prefix + ".weight_scale");
  if (esc.dtype != "F8_E4M3") {
    throw std::invalid_argument("MoE scale '" + esc.name + "' must have dtype F8_E4M3, got '" + esc.dtype + "'");
  }
  if (esc.shape.size() != 3 || esc.shape[0] != expected_expert_count || esc.shape[1] != expected_out_features ||
      esc.shape[2] != static_cast<std::int64_t>(scale_in)) {
    throw std::invalid_argument("MoE scale '" + esc.name + "' shape mismatch against expected [" +
                                std::to_string(expected_expert_count) + ", " + std::to_string(expected_out_features) +
                                ", " + std::to_string(scale_in) + "]");
  }
  if (esc.byte_size != total_scale_bytes) {
    throw std::invalid_argument("MoE scale '" + esc.name + "' byte size mismatch: expected " +
                                std::to_string(total_scale_bytes) + ", got " + std::to_string(esc.byte_size));
  }

  const auto& esc2 = require_tensor(prefix + ".weight_scale_2");
  if (esc2.dtype != "F32" && esc2.dtype != "BF16") {
    throw std::invalid_argument("MoE scale_2 '" + esc2.name + "' must have dtype F32 or BF16, got '" + esc2.dtype +
                                "'");
  }
  if (esc2.shape.size() != 1 || esc2.shape[0] != expected_expert_count) {
    throw std::invalid_argument("MoE scale_2 '" + esc2.name + "' shape mismatch against expected [" +
                                std::to_string(expected_expert_count) + "]");
  }
  const std::uint64_t esc2_elem_bytes = (esc2.dtype == "F32") ? 4u : 2u;
  const std::uint64_t expected_esc2_bytes = checked_mul_u64(e_u, esc2_elem_bytes, "moe scale_2 bytes");
  if (esc2.byte_size != expected_esc2_bytes) {
    throw std::invalid_argument("MoE scale_2 '" + esc2.name + "' byte size mismatch");
  }

  ElasticExpertLayout lay;
  lay.kind = *declared;
  lay.weight = &ew;
  lay.scale = &esc;
  lay.scale_2 = &esc2;
  lay.expert_count = expected_expert_count;
  lay.out_features = expected_out_features;
  lay.in_features = expected_in_features;
  lay.per_expert_code_bytes = per_exp_code_bytes;
  lay.per_expert_scale_bytes = per_exp_scale_bytes;
  return lay;
}

void Qwen4ExpElasticSet::validate_qwen4exp_tensor_schema() const {
  const auto& c = config_;
  const int H = c.hidden_size;
  const int V = c.vocab_size;
  const int hc = c.hc_mult;
  const int hc_dim = c.hc_dim();
  const int hc_lr = c.hc_low_rank;
  const int E = c.expert_count;
  const int ff_e = c.expert_ffn_length;
  const int ff_s = c.shared_expert_ffn_length;
  const int conv_dim = c.gdn_conv_dim();
  const int val_dim = c.gdn_value_dim();
  const int v_heads = c.ssm_time_step_rank;

  const auto check_1d = [&](const std::string& name, int n) {
    const std::array<std::int64_t, 1> sh{static_cast<std::int64_t>(n)};
    (void)validate_f32_tensor(name, sh);
  };
  const auto check_2d_f32 = [&](const std::string& name, int d0, int d1) {
    const std::array<std::int64_t, 2> sh{static_cast<std::int64_t>(d0), static_cast<std::int64_t>(d1)};
    (void)validate_f32_tensor(name, sh);
  };

  // Global tensors.
  const ElasticLinearLayout emb = validate_dense_linear("token_embd.weight", V, H);
  if (emb.kind != ElasticTensorKind::F32 && emb.kind != ElasticTensorKind::Bf16 &&
      emb.kind != ElasticTensorKind::Fp8 && emb.kind != ElasticTensorKind::Nvfp4) {
    throw std::invalid_argument("token_embd.weight supports only F32, BF16, FP8, or NVFP4");
  }
  check_1d("output_hc_norm.weight", hc_dim);
  (void)validate_dense_linear("output_hc_down.weight", hc_lr, hc_dim);
  (void)validate_dense_linear("output_hc_up.weight", hc_dim, hc_lr);
  if (find_tensor("output.weight") != nullptr) {
    (void)validate_dense_linear("output.weight", V, H);
  }

  for (int il = 0; il < c.num_hidden_layers; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";

    check_1d(p + "hc_attn_norm.weight", hc_dim);
    (void)validate_dense_linear(p + "hc_attn_down.weight", hc_lr, hc_dim);
    (void)validate_dense_linear(p + "hc_attn_up.weight", hc_dim, hc_lr);
    (void)validate_dense_linear(p + "hc_attn_inject.weight", hc, hc_dim);
    check_1d(p + "hc_ffn_norm.weight", hc_dim);
    (void)validate_dense_linear(p + "hc_ffn_down.weight", hc_lr, hc_dim);
    (void)validate_dense_linear(p + "hc_ffn_up.weight", hc_dim, hc_lr);
    (void)validate_dense_linear(p + "hc_ffn_inject.weight", hc, hc_dim);

    if (c.is_ple(il)) {
      (void)validate_dense_linear(p + "ple_key.weight", hc_dim, H);
      (void)validate_dense_linear(p + "ple_value.weight", H, H);
      check_1d(p + "ple_norm_key.weight", hc_dim);
      check_1d(p + "ple_norm_query.weight", hc_dim);
      check_1d(p + "ple_norm_conv.weight", hc_dim);
      check_2d_f32(p + "ple_conv1d.weight", hc_dim, c.ple_conv_kernel);
    }

    if (c.is_linear(il)) {
      (void)validate_dense_linear(p + "attn_qkv.weight", conv_dim, H);
      (void)validate_dense_linear(p + "attn_gate.weight", val_dim, H);
      (void)validate_dense_linear(p + "ssm_alpha.weight", v_heads, H);
      (void)validate_dense_linear(p + "ssm_beta.weight", v_heads, H);
      (void)validate_dense_linear(p + "ssm_out.weight", H, val_dim);
      check_2d_f32(p + "ssm_conv1d.weight", conv_dim, c.ssm_conv_kernel);
      check_1d(p + "ssm_dt.bias", v_heads);
      check_1d(p + "ssm_a", v_heads);
      check_1d(p + "ssm_norm.weight", c.ssm_state_size);
    } else {
      (void)validate_dense_linear(p + "attn_q.weight", c.full_q_out_dim(), H);
      (void)validate_dense_linear(p + "attn_k.weight", c.full_kv_out_dim(), H);
      (void)validate_dense_linear(p + "attn_v.weight", c.full_kv_out_dim(), H);
      (void)validate_dense_linear(p + "attn_output.weight", H, c.num_attention_heads * c.head_dim);
      check_1d(p + "attn_q_norm.weight", c.head_dim);
      check_1d(p + "attn_k_norm.weight", c.head_dim);
      if (c.has_qsa(il)) {
        (void)validate_dense_linear(p + "indexer.q_proj.weight", c.indexer_head_count * c.indexer_key_length, H);
        (void)validate_dense_linear(p + "indexer.k_proj.weight", c.indexer_key_length, H);
        check_1d(p + "indexer.q_norm.weight", c.indexer_key_length);
        check_1d(p + "indexer.k_norm.weight", c.indexer_key_length);
      }
    }

    (void)validate_dense_linear(p + "ffn_gate_inp.weight", E, H);
    if (ff_s > 0) {
      check_1d(p + "ffn_gate_inp_shexp.weight", H);
      (void)validate_dense_linear(p + "ffn_gate_shexp.weight", ff_s, H);
      (void)validate_dense_linear(p + "ffn_up_shexp.weight", ff_s, H);
      (void)validate_dense_linear(p + "ffn_down_shexp.weight", H, ff_s);
    }

    (void)validate_moe_experts(p + "ffn_gate_exps", E, ff_e, H);
    (void)validate_moe_experts(p + "ffn_up_exps", E, ff_e, H);
    (void)validate_moe_experts(p + "ffn_down_exps", E, H, ff_e);
  }
}

void Qwen4ExpElasticSet::read_tensor_bytes(const SafetensorsEntry& entry, std::uint64_t rel_offset,
                                           std::span<std::uint8_t> dst) const {
  if (entry.shard_index >= shards_.size() || !shards_[entry.shard_index].file) {
    throw std::out_of_range("read_tensor_bytes invalid shard index on " + entry.name);
  }
  if (rel_offset > entry.byte_size || dst.size() > entry.byte_size - rel_offset) {
    throw std::out_of_range("read_tensor_bytes out of bounds on " + entry.name);
  }
  const std::uint64_t abs_off = checked_add_u64(entry.data_offset, rel_offset, "read_tensor_bytes offset");
  if (dst.empty()) return;
  shards_[entry.shard_index].file->read_range(abs_off, dst.size(), dst.data());
}

std::vector<std::uint8_t> Qwen4ExpElasticSet::read_tensor_raw(const SafetensorsEntry& entry) const {
  if (entry.byte_size > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("read_tensor_raw size exceeds address space on " + entry.name);
  }
  std::vector<std::uint8_t> out(static_cast<std::size_t>(entry.byte_size));
  read_tensor_bytes(entry, 0, out);
  return out;
}

std::vector<float> Qwen4ExpElasticSet::read_tensor_f32(const SafetensorsEntry& entry) const {
  std::vector<float> out;
  if (entry.dtype == "F32") {
    if ((entry.byte_size % sizeof(float)) != 0) {
      throw std::invalid_argument("read_tensor_f32 misaligned F32 byte size (" + std::to_string(entry.byte_size) +
                                  ") on " + entry.name);
    }
    const auto raw = read_tensor_raw(entry);
    out.resize(raw.size() / sizeof(float));
    if (!raw.empty()) {
      std::memcpy(out.data(), raw.data(), raw.size());
    }
  } else if (entry.dtype == "BF16") {
    if ((entry.byte_size % 2u) != 0) {
      throw std::invalid_argument("read_tensor_f32 misaligned BF16 byte size (" + std::to_string(entry.byte_size) +
                                  ") on " + entry.name);
    }
    const auto raw = read_tensor_raw(entry);
    const std::size_t n = raw.size() / 2u;
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t b = 0;
      std::memcpy(&b, raw.data() + 2 * i, 2);
      out[i] = bf16_to_f32_host(b);
    }
  } else {
    throw std::invalid_argument("read_tensor_f32 unsupported dtype '" + entry.dtype + "' on " + entry.name);
  }
  if (entry.transform == TensorReadTransform::AddOne) {
    for (float& v : out) v += 1.0f;
  } else if (entry.transform == TensorReadTransform::NegExp) {
    for (float& v : out) v = -std::exp(v);
  }
  return out;
}

float Qwen4ExpElasticSet::read_scalar_f32(const SafetensorsEntry& entry) const {
  validate_scalar_entry(entry, "read_scalar_f32");
  const auto v = read_tensor_f32(entry);
  if (v.size() != 1) throw std::invalid_argument("expected scalar F32 on " + entry.name);
  return v[0];
}

void Qwen4ExpElasticSet::read_embed_row_f32(std::uint64_t row_idx, std::span<float> out) const {
  const std::size_t H = out.size();
  if (row_idx >= static_cast<std::uint64_t>(config_.vocab_size) ||
      H != static_cast<std::size_t>(config_.hidden_size)) {
    throw std::out_of_range("read_embed_row_f32 row or hidden size out of range");
  }
  const SafetensorsEntry& w = embed_weight_entry_ ? *embed_weight_entry_ : require_tensor("token_embd.weight");
  if (embed_kind_ == ElasticTensorKind::Nvfp4) {
    if ((H % 16) != 0) {
      throw std::invalid_argument("read_embed_row_f32 NVFP4 hidden size must be divisible by 16");
    }
    const SafetensorsEntry& sc_e =
        embed_scale_entry_ ? *embed_scale_entry_ : require_tensor("token_embd.weight_scale");
    std::array<std::uint8_t, 4096> codes_stack{};
    std::array<std::uint8_t, 512> scales_stack{};
    std::vector<std::uint8_t> codes_heap, scales_heap;
    std::span<std::uint8_t> codes;
    std::span<std::uint8_t> scales;
    if (H / 2 <= codes_stack.size() && H / 16 <= scales_stack.size()) {
      codes = std::span<std::uint8_t>(codes_stack.data(), H / 2);
      scales = std::span<std::uint8_t>(scales_stack.data(), H / 16);
    } else {
      codes_heap.resize(H / 2);
      scales_heap.resize(H / 16);
      codes = codes_heap;
      scales = scales_heap;
    }
    read_tensor_bytes(w, checked_mul_u64(row_idx, H / 2, "embed nvfp4 code offset"), codes);
    read_tensor_bytes(sc_e, checked_mul_u64(row_idx, H / 16, "embed nvfp4 scale offset"), scales);
    dequant_nvfp4_row_host(codes, scales, embed_scale_, out);
    return;
  }
  if (embed_kind_ == ElasticTensorKind::Fp8) {
    std::array<std::uint8_t, 8192> row_stack{};
    std::vector<std::uint8_t> row_heap;
    std::span<std::uint8_t> row;
    if (H <= row_stack.size()) {
      row = std::span<std::uint8_t>(row_stack.data(), H);
    } else {
      row_heap.resize(H);
      row = row_heap;
    }
    read_tensor_bytes(w, checked_mul_u64(row_idx, H, "embed fp8 offset"), row);
    for (std::size_t i = 0; i < H; ++i) out[i] = decode_e4m3fn_host(row[i]) * embed_scale_;
    return;
  }
  if (w.dtype != "F32" && w.dtype != "BF16") {
    throw std::invalid_argument("read_embed_row_f32 unsupported dense dtype '" + w.dtype + "'");
  }
  if (w.dtype == "F32") {
    const std::uint64_t row_bytes = checked_mul_u64(H, 4u, "embed dense row bytes");
    read_tensor_bytes(
        w, checked_mul_u64(row_idx, row_bytes, "embed dense offset"),
        std::span<std::uint8_t>(reinterpret_cast<std::uint8_t*>(out.data()), static_cast<std::size_t>(row_bytes)));
  } else {
    const std::uint64_t row_bytes = checked_mul_u64(H, 2u, "embed dense row bytes");
    std::array<std::uint8_t, 16384> row_stack{};
    std::vector<std::uint8_t> row_heap;
    std::span<std::uint8_t> row;
    if (row_bytes <= row_stack.size()) {
      row = std::span<std::uint8_t>(row_stack.data(), static_cast<std::size_t>(row_bytes));
    } else {
      row_heap.resize(static_cast<std::size_t>(row_bytes));
      row = row_heap;
    }
    read_tensor_bytes(w, checked_mul_u64(row_idx, row_bytes, "embed dense offset"), row);
    for (std::size_t i = 0; i < H; ++i) {
      std::uint16_t b = 0;
      std::memcpy(&b, row.data() + 2 * i, 2);
      out[i] = bf16_to_f32_host(b);
    }
  }
}

void Qwen4ExpElasticSet::read_ple_row_f32(std::uint64_t row_idx, std::span<float> out) const {
  if (ple_num_shards_ <= 0 || ple_chunk_rows_ == 0 || ple_format_ == "external") {
    throw std::invalid_argument("read_ple_row_f32 called without embedded PLE shards");
  }
  const std::size_t D = out.size();
  if (config_.ple_head_dim <= 0 || D != static_cast<std::size_t>(config_.ple_head_dim)) {
    throw std::invalid_argument("read_ple_row_f32 output span size disagrees with ple_head_dim");
  }
  const std::uint64_t si_u64 = row_idx / ple_chunk_rows_;
  const std::uint64_t local_row = row_idx % ple_chunk_rows_;
  if (si_u64 >= static_cast<std::uint64_t>(ple_num_shards_) ||
      si_u64 >= static_cast<std::uint64_t>(ple_chunk_entries_.size())) {
    throw std::out_of_range("read_ple_row_f32 row_idx exceeds embedded PLE shard range");
  }
  const auto& chunk = ple_chunk_entries_[static_cast<std::size_t>(si_u64)];
  if (chunk.fp8 != nullptr) {
    const auto& e = *chunk.fp8;
    if (local_row >= static_cast<std::uint64_t>(e.shape.at(0)) ||
        static_cast<std::int64_t>(D) != e.shape.at(1)) {
      throw std::out_of_range("read_ple_row_f32 fp8 row/dim mismatch");
    }
    const std::uint64_t rel_off = checked_mul_u64(local_row, D, "ple fp8 offset");
    ple_read_calls_.calls.fetch_add(1u, std::memory_order_relaxed);
    if (const std::uint8_t* mp = try_mmap_ptr(e, rel_off, D)) {
      for (std::size_t i = 0; i < D; ++i) out[i] = decode_e4m3fn_host(mp[i]) * chunk.scale2;
      return;
    }
    std::array<std::uint8_t, 512> raw_stack{};
    std::vector<std::uint8_t> raw_heap;
    std::span<std::uint8_t> raw;
    if (D <= raw_stack.size()) {
      raw = std::span<std::uint8_t>(raw_stack.data(), D);
    } else {
      raw_heap.resize(D);
      raw = raw_heap;
    }
    read_tensor_bytes(e, rel_off, raw);
    for (std::size_t i = 0; i < D; ++i) out[i] = decode_e4m3fn_host(raw[i]) * chunk.scale2;
    return;
  }
  if (chunk.bf16 != nullptr) {
    const auto& e = *chunk.bf16;
    if (local_row >= static_cast<std::uint64_t>(e.shape.at(0)) ||
        static_cast<std::int64_t>(D) != e.shape.at(1)) {
      throw std::out_of_range("read_ple_row_f32 bf16 row/dim mismatch");
    }
    const std::uint64_t row_bytes = checked_mul_u64(D, 2u, "ple bf16 row bytes");
    const std::uint64_t rel_off = checked_mul_u64(local_row, row_bytes, "ple bf16 offset");
    ple_read_calls_.calls.fetch_add(1u, std::memory_order_relaxed);
    if (const std::uint8_t* mp = try_mmap_ptr(e, rel_off, static_cast<std::size_t>(row_bytes))) {
      for (std::size_t i = 0; i < D; ++i) {
        std::uint16_t b = 0;
        std::memcpy(&b, mp + 2 * i, 2);
        out[i] = bf16_to_f32_host(b);
      }
      return;
    }
    std::array<std::uint8_t, 1024> raw_stack{};
    std::vector<std::uint8_t> raw_heap;
    std::span<std::uint8_t> raw;
    if (row_bytes <= raw_stack.size()) {
      raw = std::span<std::uint8_t>(raw_stack.data(), static_cast<std::size_t>(row_bytes));
    } else {
      raw_heap.resize(static_cast<std::size_t>(row_bytes));
      raw = raw_heap;
    }
    read_tensor_bytes(e, rel_off, raw);
    for (std::size_t i = 0; i < D; ++i) {
      std::uint16_t b = 0;
      std::memcpy(&b, raw.data() + 2 * i, 2);
      out[i] = bf16_to_f32_host(b);
    }
    return;
  }
  if (chunk.f32 != nullptr) {
    const auto& e = *chunk.f32;
    if (local_row >= static_cast<std::uint64_t>(e.shape.at(0)) ||
        static_cast<std::int64_t>(D) != e.shape.at(1)) {
      throw std::out_of_range("read_ple_row_f32 f32 row/dim mismatch");
    }
    const std::uint64_t row_bytes = checked_mul_u64(D, sizeof(float), "ple f32 row bytes");
    const std::uint64_t rel_off = checked_mul_u64(local_row, row_bytes, "ple f32 offset");
    ple_read_calls_.calls.fetch_add(1u, std::memory_order_relaxed);
    if (const std::uint8_t* mp = try_mmap_ptr(e, rel_off, static_cast<std::size_t>(row_bytes))) {
      std::memcpy(out.data(), mp, static_cast<std::size_t>(row_bytes));
      return;
    }
    read_tensor_bytes(
        e, rel_off,
        std::span<std::uint8_t>(reinterpret_cast<std::uint8_t*>(out.data()), static_cast<std::size_t>(row_bytes)));
    return;
  }
  if (chunk.q8_0_raw != nullptr) {
    const auto& e = *chunk.q8_0_raw;
    if (local_row >= static_cast<std::uint64_t>(e.shape.at(0)) || (D % 32) != 0) {
      throw std::out_of_range("read_ple_row_f32 q8_0 row/dim mismatch");
    }
    const std::size_t rb = static_cast<std::size_t>(e.shape.at(1));
    if (rb != (D / 32) * 34) {
      throw std::invalid_argument("read_ple_row_f32 q8_0 row byte width mismatch");
    }
    const std::uint64_t rel_off = checked_mul_u64(local_row, rb, "ple q8_0 offset");
    ple_read_calls_.calls.fetch_add(1u, std::memory_order_relaxed);
    if (const std::uint8_t* mp = try_mmap_ptr(e, rel_off, rb)) {
      dequantize_row_to_f32(8u, std::span<const std::uint8_t>(mp, rb), out);
      return;
    }
    std::array<std::uint8_t, 1024> raw_stack{};
    std::vector<std::uint8_t> raw_heap;
    std::span<std::uint8_t> raw;
    if (rb <= raw_stack.size()) {
      raw = std::span<std::uint8_t>(raw_stack.data(), rb);
    } else {
      raw_heap.resize(rb);
      raw = raw_heap;
    }
    read_tensor_bytes(e, rel_off, raw);
    dequantize_row_to_f32(8u, raw, out);
    return;
  }
  if (chunk.nvfp4_interleaved != nullptr) {
    const auto& e = *chunk.nvfp4_interleaved;
    const std::size_t code_bytes = D / 2u;
    const std::size_t scale_bytes = D / 16u;
    const std::size_t row_bytes = code_bytes + scale_bytes;
    if ((D % 16) != 0 || local_row >= static_cast<std::uint64_t>(e.shape.at(0)) ||
        static_cast<std::int64_t>(row_bytes) != e.shape.at(1)) {
      throw std::out_of_range("read_ple_row_f32 nvfp4_interleaved row/dim mismatch");
    }
    const std::uint64_t rel_off = checked_mul_u64(local_row, row_bytes, "ple nvfp4_interleaved offset");
    ple_read_calls_.calls.fetch_add(1u, std::memory_order_relaxed);
    if (const std::uint8_t* mp = try_mmap_ptr(e, rel_off, row_bytes)) {
      dequant_nvfp4_row_host(std::span<const std::uint8_t>(mp, code_bytes),
                             std::span<const std::uint8_t>(mp + code_bytes, scale_bytes), chunk.scale2, out);
      return;
    }
    std::array<std::uint8_t, 576> raw_stack{};
    std::vector<std::uint8_t> raw_heap;
    std::span<std::uint8_t> raw;
    if (row_bytes <= raw_stack.size()) {
      raw = std::span<std::uint8_t>(raw_stack.data(), row_bytes);
    } else {
      raw_heap.resize(row_bytes);
      raw = raw_heap;
    }
    read_tensor_bytes(e, rel_off, raw);
    dequant_nvfp4_row_host(raw.first(code_bytes), raw.subspan(code_bytes, scale_bytes), chunk.scale2, out);
    return;
  }
  if (chunk.codes == nullptr || chunk.scales == nullptr) {
    throw std::invalid_argument("read_ple_row_f32 missing pre-resolved PLE chunk entries");
  }
  if ((D % 16) != 0) {
    throw std::invalid_argument("read_ple_row_f32 NVFP4 dim must be divisible by 16");
  }
  const auto& w = *chunk.codes;
  const auto& sc_e = *chunk.scales;
  if (local_row >= static_cast<std::uint64_t>(w.shape.at(0)) ||
      static_cast<std::int64_t>(D / 2) != w.shape.at(1) ||
      static_cast<std::int64_t>(D / 16) != sc_e.shape.at(1)) {
    throw std::out_of_range("read_ple_row_f32 NVFP4 row/dim mismatch");
  }
  std::array<std::uint8_t, 512> codes_stack{};
  std::array<std::uint8_t, 64> scales_stack{};
  std::vector<std::uint8_t> codes_heap, scales_heap;
  std::span<std::uint8_t> codes;
  std::span<std::uint8_t> scales;
  if (D / 2 <= codes_stack.size() && D / 16 <= scales_stack.size()) {
    codes = std::span<std::uint8_t>(codes_stack.data(), D / 2);
    scales = std::span<std::uint8_t>(scales_stack.data(), D / 16);
  } else {
    codes_heap.resize(D / 2);
    scales_heap.resize(D / 16);
    codes = codes_heap;
    scales = scales_heap;
  }
  ple_read_calls_.calls.fetch_add(2u, std::memory_order_relaxed);
  read_tensor_bytes(w, checked_mul_u64(local_row, D / 2, "ple nvfp4 code offset"), codes);
  read_tensor_bytes(sc_e, checked_mul_u64(local_row, D / 16, "ple nvfp4 scale offset"), scales);
  dequant_nvfp4_row_host(codes, scales, chunk.scale2, out);
}

std::size_t Qwen4ExpElasticSet::prefetch_ple_rows(std::span<const std::uint64_t> row_indices) const noexcept {
  if (ple_num_shards_ <= 0 || ple_chunk_rows_ == 0 || ple_format_ == "external" || row_indices.empty()) {
    return 0;
  }
  if (config_.ple_head_dim <= 0) return 0;
  try {
  const std::uint64_t D = static_cast<std::uint64_t>(config_.ple_head_dim);
  std::vector<Qwen4ExpPrefetchExtent> extents;
  extents.reserve(row_indices.size() * 2u);
  struct MmapExtent {
    std::size_t shard_index = 0;
    std::uint64_t offset = 0;
    std::uint64_t length = 0;
  };
  std::vector<MmapExtent> mmap_extents;
  mmap_extents.reserve(row_indices.size() * 2u);

  auto push_entry_extent = [&](const SafetensorsEntry& e, std::uint64_t rel_off, std::uint64_t len) noexcept {
    if (e.shard_index >= shards_.size() || !shards_[e.shard_index].file) return;
    if (rel_off > e.byte_size || len == 0 || len > e.byte_size - rel_off) return;
    if (e.data_offset > std::numeric_limits<std::uint64_t>::max() - rel_off) return;
    const auto& si = shards_[e.shard_index];
    if (si.mmap && si.mmap->base != nullptr) {
      mmap_extents.push_back(MmapExtent{e.shard_index, e.data_offset + rel_off, len});
      return;
    }
    const auto& sf = *si.file;
    if (sf.is_weight_pack() || sf.fd() < 0) return;
    extents.push_back(Qwen4ExpPrefetchExtent{sf.fd(), e.data_offset + rel_off, len});
  };

  for (std::uint64_t row_idx : row_indices) {
    const std::uint64_t si_u64 = row_idx / ple_chunk_rows_;
    const std::uint64_t local_row = row_idx % ple_chunk_rows_;
    if (si_u64 >= static_cast<std::uint64_t>(ple_num_shards_) ||
        si_u64 >= static_cast<std::uint64_t>(ple_chunk_entries_.size())) {
      continue;
    }
    const auto& chunk = ple_chunk_entries_[static_cast<std::size_t>(si_u64)];
    if (chunk.fp8 != nullptr) {
      if (local_row <= std::numeric_limits<std::uint64_t>::max() / D) {
        push_entry_extent(*chunk.fp8, local_row * D, D);
      }
    } else if (chunk.bf16 != nullptr) {
      const std::uint64_t rb = D * 2u;
      if (local_row <= std::numeric_limits<std::uint64_t>::max() / rb) {
        push_entry_extent(*chunk.bf16, local_row * rb, rb);
      }
    } else if (chunk.f32 != nullptr) {
      const std::uint64_t rb = D * sizeof(float);
      if (local_row <= std::numeric_limits<std::uint64_t>::max() / rb) {
        push_entry_extent(*chunk.f32, local_row * rb, rb);
      }
    } else if (chunk.q8_0_raw != nullptr) {
      if ((D % 32u) != 0) continue;
      const std::uint64_t rb = (D / 32u) * 34u;
      if (local_row <= std::numeric_limits<std::uint64_t>::max() / rb) {
        push_entry_extent(*chunk.q8_0_raw, local_row * rb, rb);
      }
    } else if (chunk.nvfp4_interleaved != nullptr) {
      if ((D % 16u) != 0) continue;
      const std::uint64_t rb = (D / 2u) + (D / 16u);
      if (local_row <= std::numeric_limits<std::uint64_t>::max() / rb) {
        push_entry_extent(*chunk.nvfp4_interleaved, local_row * rb, rb);
      }
    } else if (chunk.codes != nullptr && chunk.scales != nullptr) {
      if ((D % 16u) != 0) continue;
      const std::uint64_t c_rb = D / 2u;
      const std::uint64_t s_rb = D / 16u;
      if (local_row <= std::numeric_limits<std::uint64_t>::max() / c_rb &&
          local_row <= std::numeric_limits<std::uint64_t>::max() / s_rb) {
        push_entry_extent(*chunk.codes, local_row * c_rb, c_rb);
        push_entry_extent(*chunk.scales, local_row * s_rb, s_rb);
      }
    }
  }
  std::size_t issued = qwen4exp_prefetch_extents(extents);
#if defined(__linux__)
  if (!mmap_extents.empty()) {
    std::sort(mmap_extents.begin(), mmap_extents.end(), [](const MmapExtent& a, const MmapExtent& b) {
      if (a.shard_index != b.shard_index) return a.shard_index < b.shard_index;
      return a.offset < b.offset;
    });
    const long ps_raw = ::sysconf(_SC_PAGESIZE);
    const std::uint64_t page_sz = (ps_raw > 0) ? static_cast<std::uint64_t>(ps_raw) : 4096ull;
    const std::uint64_t page_mask = page_sz - 1ull;
    std::size_t cur_s = std::numeric_limits<std::size_t>::max();
    std::uint64_t cur_b = 0;
    std::uint64_t cur_e = 0;
    auto flush_mm = [&]() noexcept {
      if (cur_s < shards_.size() && cur_e > cur_b) {
        const auto& mm = shards_[cur_s].mmap;
        if (mm && mm->base != nullptr && cur_b < mm->size) {
          const std::uint64_t clamped_e = std::min<std::uint64_t>(cur_e, mm->size);
          if (clamped_e > cur_b) {
            (void)::madvise(const_cast<std::uint8_t*>(mm->base) + cur_b, static_cast<std::size_t>(clamped_e - cur_b),
                            MADV_WILLNEED);
            ++issued;
          }
        }
      }
      cur_s = std::numeric_limits<std::size_t>::max();
      cur_b = 0;
      cur_e = 0;
    };
    for (const auto& me : mmap_extents) {
      const std::uint64_t pb = me.offset & ~page_mask;
      const std::uint64_t pe = (me.offset + me.length + page_mask) & ~page_mask;
      if (me.shard_index == cur_s && pb <= cur_e) {
        cur_e = std::max(cur_e, pe);
      } else {
        flush_mm();
        cur_s = me.shard_index;
        cur_b = pb;
        cur_e = pe;
      }
    }
    flush_mm();
  }
#endif
  return issued;
  } catch (...) {
    return 0;
  }
}

}  // namespace ingine::backends::qwen4exp
