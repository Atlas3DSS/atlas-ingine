#include "core/exl3_checkpoint.h"

#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>

namespace ingine::model {
namespace {

bool starts_with(const std::string& s, const char* prefix) {
  const std::size_t n = std::char_traits<char>::length(prefix);
  return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool ends_with(const std::string& s, const char* suffix) {
  const std::size_t n = std::char_traits<char>::length(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

nlohmann::json read_json_file(const std::filesystem::path& path, const char* label) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error(std::string("exl3_checkpoint: cannot open ") + label + " at " + path.string());
  }
  return nlohmann::json::parse(in);
}

}  // namespace

Exl3CheckpointSummary inspect_exl3_checkpoint_dir(const std::filesystem::path& model_dir) {
  if (!std::filesystem::is_directory(model_dir)) {
    throw std::runtime_error("exl3_checkpoint: model_dir does not exist: " + model_dir.string());
  }

  const nlohmann::json cfg = read_json_file(model_dir / "config.json", "config.json");
  const nlohmann::json& text_cfg = cfg.contains("text_config") ? cfg.at("text_config") : cfg;

  Exl3CheckpointSummary summary;
  summary.model_type = cfg.value("model_type", "");
  summary.hidden_size = text_cfg.at("hidden_size").get<int>();
  summary.inter_size = text_cfg.at("intermediate_size").get<int>();
  summary.vocab_size = text_cfg.at("vocab_size").get<int>();
  summary.unpadded_vocab_size = text_cfg.value("unpadded_vocab_size", summary.vocab_size);
  summary.num_layers = text_cfg.at("num_hidden_layers").get<int>();
  summary.num_experts = text_cfg.at("n_routed_experts").get<int>();
  summary.top_k = text_cfg.at("num_experts_per_tok").get<int>();
  if (text_cfg.contains("loop_config")) {
    const auto& lc = text_cfg.at("loop_config");
    summary.loop_start = lc.value("core_start", 0);
    summary.loop_end = lc.value("core_end", 0);
    summary.num_passes = lc.value("num_passes", 1);
  }

  if (summary.num_layers != 24) {
    throw std::runtime_error("exl3_checkpoint: expected 24 layers, got " + std::to_string(summary.num_layers));
  }
  if (summary.hidden_size <= 0 || (summary.hidden_size % 128) != 0 ||
      summary.inter_size <= 0 || (summary.inter_size % 128) != 0) {
    throw std::runtime_error("exl3_checkpoint: hidden_size and inter_size must be multiples of 128");
  }

  std::set<int> full_layers = {5, 11, 17, 23};
  if (text_cfg.contains("local_layer_ids")) {
    std::set<int> local_ids;
    for (const auto& v : text_cfg.at("local_layer_ids")) {
      local_ids.insert(v.get<int>());
    }
    full_layers.clear();
    for (int l = 0; l < summary.num_layers; ++l) {
      if (local_ids.find(l) == local_ids.end()) full_layers.insert(l);
    }
  }

  for (int l = 0; l < 24; ++l) {
    summary.layers[l].layer_idx = l;
    summary.layers[l].is_full_attn = full_layers.count(l) != 0;
    summary.layers[l].is_loop = (l >= summary.loop_start && l < summary.loop_end);
  }

  const nlohmann::json qcfg = read_json_file(model_dir / "hf_quant_config.json", "hf_quant_config.json");
  std::set<std::string> exl3_2_tensors;
  std::set<std::string> exl3_3_tensors;
  std::set<std::string> fp8_tensors;
  std::set<std::string> q4_tensors;

  for (const auto& group : qcfg.at("model").at("parameter_groups")) {
    const std::string dt = group.at("compute_dtype").get<std::string>();
    const auto& tensors = group.at("tensors");
    if (dt == "exl3_2") {
      summary.exl3_2_count += static_cast<int>(tensors.size());
      for (const auto& t : tensors) exl3_2_tensors.insert(t.get<std::string>());
    } else if (dt == "exl3_3") {
      summary.exl3_3_count += static_cast<int>(tensors.size());
      for (const auto& t : tensors) exl3_3_tensors.insert(t.get<std::string>());
    } else if (dt == "fp8_e4m3") {
      summary.fp8_row_count += static_cast<int>(tensors.size());
      for (const auto& t : tensors) fp8_tensors.insert(t.get<std::string>());
    } else if (dt == "q4_0") {
      summary.q4_0_count += static_cast<int>(tensors.size());
      for (const auto& t : tensors) q4_tensors.insert(t.get<std::string>());
    }
  }

  const SafetensorsModel model(model_dir);
  summary.tensor_count = model.size();

  // Verify Q4_0 embed.weight layout.
  const std::string embed_name = "model.llm.embed.weight";
  const SafetensorsRef embed_ref = model.find(embed_name);
  if (!embed_ref) {
    throw std::runtime_error("exl3_checkpoint: missing " + embed_name);
  }
  const std::int64_t expected_q4_row_bytes =
      static_cast<std::int64_t>(summary.hidden_size / 2) +
      static_cast<std::int64_t>(summary.hidden_size / 32) * 2;
  if (embed_ref->dtype != "U8" || embed_ref->shape.size() != 2 ||
      embed_ref->shape[0] != summary.vocab_size || embed_ref->shape[1] != expected_q4_row_bytes) {
    throw std::runtime_error("exl3_checkpoint: embed.weight does not match expected Q4_0 [vocab, 1296] shape");
  }

  // Verify per-row FP8 E4M3 weights pair cleanly with matching *_scale F32 tensors.
  for (const std::string& tname : fp8_tensors) {
    const SafetensorsRef wref = model.find(tname);
    const SafetensorsRef sref = model.find(tname + "_scale");
    if (!wref || !sref) {
      throw std::runtime_error("exl3_checkpoint: missing FP8 weight or scale tensor for " + tname);
    }
    if (wref->dtype != "F8_E4M3" || sref->dtype != "F32" ||
        wref->shape.size() != 2 || sref->shape.size() != 1 || wref->shape[0] != sref->shape[0]) {
      throw std::runtime_error("exl3_checkpoint: invalid FP8/scale layout on " + tname);
    }
  }

  // Classify payload bytes across Dense Core, MoE Experts, and Vision Tower.
  for (const std::string& name : model.names()) {
    const SafetensorsRef ref = model.at(name);
    summary.total_payload_bytes += ref->bytes;

    if (starts_with(name, "model.visual.") || starts_with(name, "model.vision.")) {
      summary.vision_bytes += ref->bytes;
      continue;
    }

    int layer_idx = -1;
    if (starts_with(name, "model.llm.layers.")) {
      const std::size_t pfx_len = 17;  // strlen("model.llm.layers.")
      const std::size_t dot = name.find('.', pfx_len);
      if (dot != std::string::npos) {
        layer_idx = std::stoi(name.substr(pfx_len, dot - pfx_len));
      }
    }

    if (name.find(".mlp.experts.") != std::string::npos) {
      summary.moe_experts_bytes += ref->bytes;
      if (layer_idx >= 0 && layer_idx < 24) {
        auto& ls = summary.layers[layer_idx];
        const bool is_w13_group = (name.find("w13") != std::string::npos);
        const bool is_w2_group = (name.find("w2") != std::string::npos);
        if (is_w13_group) ls.w13_bytes += ref->bytes;
        if (is_w2_group) ls.w2_bytes += ref->bytes;

        if (ends_with(name, ".w13_weight")) {
          const int bits = exl3_3_tensors.count(name) ? 3 : (exl3_2_tensors.count(name) ? 2 : 0);
          if (bits == 0) {
            throw std::runtime_error("exl3_checkpoint: w13 tensor missing from EXL3 quant groups: " + name);
          }
          if (ref->shape.size() != 4 || ref->shape[0] != summary.num_experts ||
              ref->shape[1] != (2 * summary.inter_size) / 16 || ref->shape[2] != summary.hidden_size / 16 ||
              ref->shape[3] != 32 * bits) {
            throw std::runtime_error("exl3_checkpoint: unexpected shape for " + name);
          }
          ls.w13_bits = bits;
          summary.max_layer_expert_tensor_bytes = std::max(summary.max_layer_expert_tensor_bytes, ref->bytes);
          summary.max_single_expert_bytes =
              std::max(summary.max_single_expert_bytes, ref->bytes / static_cast<std::uint64_t>(summary.num_experts));
        } else if (ends_with(name, ".w2_weight")) {
          const int bits = exl3_3_tensors.count(name) ? 3 : (exl3_2_tensors.count(name) ? 2 : 0);
          if (bits == 0) {
            throw std::runtime_error("exl3_checkpoint: w2 tensor missing from EXL3 quant groups: " + name);
          }
          if (ref->shape.size() != 4 || ref->shape[0] != summary.num_experts ||
              ref->shape[1] != summary.hidden_size / 16 || ref->shape[2] != summary.inter_size / 16 ||
              ref->shape[3] != 32 * bits) {
            throw std::runtime_error("exl3_checkpoint: unexpected shape for " + name);
          }
          ls.w2_bits = bits;
          summary.max_layer_expert_tensor_bytes = std::max(summary.max_layer_expert_tensor_bytes, ref->bytes);
          summary.max_single_expert_bytes =
              std::max(summary.max_single_expert_bytes, ref->bytes / static_cast<std::uint64_t>(summary.num_experts));
        }
      }
    } else {
      summary.dense_core_bytes += ref->bytes;
      if (layer_idx >= 0 && layer_idx < 24) {
        summary.layers[layer_idx].dense_bytes += ref->bytes;
      }
    }
  }

  for (int l = 0; l < 24; ++l) {
    if (summary.layers[l].w13_bits == 0 || summary.layers[l].w2_bits == 0) {
      throw std::runtime_error("exl3_checkpoint: missing EXL3 expert weights for layer " + std::to_string(l));
    }
  }

  return summary;
}

bool fits_mobile_streaming_budget(const Exl3CheckpointSummary& summary,
                                  std::uint64_t hard_process_budget_bytes,
                                  std::uint64_t staging_ring_bytes,
                                  std::uint64_t kv_plus_graph_plus_reserve_bytes,
                                  std::string* reason) {
  if (summary.max_single_expert_bytes == 0) {
    if (reason) *reason = "invalid EXL3 summary: max_single_expert_bytes == 0";
    return false;
  }
  if (staging_ring_bytes < summary.max_single_expert_bytes * 2u) {
    if (reason) *reason = "staging_ring_bytes too small to hold even double-buffered EXL3 expert matrices";
    return false;
  }
  if (summary.dense_core_bytes > hard_process_budget_bytes ||
      staging_ring_bytes > hard_process_budget_bytes - summary.dense_core_bytes ||
      kv_plus_graph_plus_reserve_bytes >
          hard_process_budget_bytes - summary.dense_core_bytes - staging_ring_bytes) {
    if (reason) *reason = "dense_core + staging_ring + kv/graph/reserve exceeds hard_process_budget_bytes";
    return false;
  }
  if (reason) *reason = "ok";
  return true;
}

}  // namespace ingine::model
