#include "backends/muse_glimmer/muse_glimmer_config.h"

#include "core/gguf.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ingine::backends::muse_glimmer {

namespace {

double kv_quant_bpe(std::string_view q) noexcept {
  if (q == "bf16" || q == "fp16") return 2.0;
  if (q == "fp8") return 1.0;
  if (q == "q4_0") return 18.0 / 32.0;
  if (q == "q4_1" || q == "fractional_q4") return 20.0 / 32.0;
  return 2.0;
}

std::string read_text_file(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("muse_glimmer_config: cannot open " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

const char* to_string(HybridKvPolicy p) noexcept {
  switch (p) {
    case HybridKvPolicy::DenseBf16: return "dense_bf16";
    case HybridKvPolicy::GlobalQ4LocalBf16: return "global_q4_local_bf16";
    case HybridKvPolicy::LocalQ4GlobalBf16: return "local_q4_global_bf16";
    case HybridKvPolicy::GlobalQ4LocalQ4: return "global_q4_local_q4";
    default: return "global_q4_local_bf16";
  }
}

const char* local_kv_quant_name(HybridKvPolicy p) noexcept {
  switch (p) {
    case HybridKvPolicy::DenseBf16:
    case HybridKvPolicy::GlobalQ4LocalBf16: return "bf16";
    case HybridKvPolicy::LocalQ4GlobalBf16:
    case HybridKvPolicy::GlobalQ4LocalQ4: return "q4_1";
    default: return "bf16";
  }
}

const char* global_kv_quant_name(HybridKvPolicy p) noexcept {
  switch (p) {
    case HybridKvPolicy::DenseBf16:
    case HybridKvPolicy::LocalQ4GlobalBf16: return "bf16";
    case HybridKvPolicy::GlobalQ4LocalBf16:
    case HybridKvPolicy::GlobalQ4LocalQ4: return "fractional_q4";
    default: return "fractional_q4";
  }
}

HybridKvPolicy parse_hybrid_kv_policy(std::string_view s) {
  if (s == "dense_bf16" || s == "dense") return HybridKvPolicy::DenseBf16;
  if (s == "global_q4_local_bf16" || s == "qat" || s == "auto") return HybridKvPolicy::GlobalQ4LocalBf16;
  if (s == "local_q4_global_bf16" || s == "spectral") return HybridKvPolicy::LocalQ4GlobalBf16;
  if (s == "global_q4_local_q4" || s == "all_q4") return HybridKvPolicy::GlobalQ4LocalQ4;
  throw std::invalid_argument("invalid Muse-Glimmer hybrid KV policy '" + std::string(s) +
                              "' (expected dense_bf16, global_q4_local_bf16, local_q4_global_bf16, or global_q4_local_q4)");
}

double compute_hybrid_kv_saved_pct(HybridKvPolicy policy, int layers_total, int global_layers, int sliding_window,
                                   int eval_ctx) noexcept {
  const int local_layers = std::max(0, layers_total - global_layers);
  const int local_toks = std::min(std::max(1, eval_ctx), std::max(1, sliding_window));
  const int global_toks = std::max(1, eval_ctx);
  const double dense_cost = (double(local_layers) * local_toks + double(global_layers) * global_toks) * 2.0;
  if (dense_cost <= 0.0) return 0.0;
  const double actual_cost =
      double(local_layers) * local_toks * kv_quant_bpe(local_kv_quant_name(policy)) +
      double(global_layers) * global_toks * kv_quant_bpe(global_kv_quant_name(policy));
  const double saved = std::clamp(100.0 * (1.0 - actual_cost / dense_cost), 0.0, 100.0);
  return std::round(saved * 100.0) / 100.0;
}

const char* to_string(WeightFormat f) noexcept {
  switch (f) {
    case WeightFormat::Gguf: return "gguf";
    case WeightFormat::FractionalQ4: return "fractional_q4";
    case WeightFormat::Nvfp4: return "nvfp4";
    case WeightFormat::Bf16: return "bf16";
    case WeightFormat::Ingpack1: return "ingpack1";
    case WeightFormat::Exl3: return "exl3";
    default: return "gguf";
  }
}

const char* to_string(QuantRegime r) noexcept {
  switch (r) {
    case QuantRegime::Qad: return "qad";
    case QuantRegime::Ptq: return "ptq";
    case QuantRegime::Bf16: return "bf16";
    default: return "unknown";
  }
}

MuseGlimmerConfig MuseGlimmerConfig::canonical_30b() {
  MuseGlimmerConfig c;
  c.finalize_and_validate();
  return c;
}

void MuseGlimmerConfig::finalize_and_validate() {
  if (vocab_size <= 0 || hidden_size <= 0 || intermediate_size <= 0 || num_hidden_layers <= 0) {
    throw std::invalid_argument("muse_glimmer: invalid model dimensions");
  }
  if (num_attention_heads <= 0 || num_key_value_heads <= 0 || head_dim <= 0 ||
      (num_attention_heads % num_key_value_heads) != 0) {
    throw std::invalid_argument("muse_glimmer: invalid GQA head configuration");
  }
  if (sliding_window <= 0 || max_position_embeddings <= 0) {
    throw std::invalid_argument("muse_glimmer: invalid sliding_window or max_position_embeddings");
  }
  if (rms_norm_eps <= 0.0f || post_norm_eps <= 0.0f) {
    throw std::invalid_argument("muse_glimmer: norm epsilons must be > 0");
  }
  if (layer_is_global.empty()) {
    layer_is_global.resize(static_cast<std::size_t>(num_hidden_layers), 0u);
    for (int i = 0; i < num_hidden_layers; ++i) {
      layer_is_global[static_cast<std::size_t>(i)] = ((i % 4) == 3) ? 1u : 0u;
    }
  }
  if (static_cast<int>(layer_is_global.size()) != num_hidden_layers) {
    throw std::invalid_argument("muse_glimmer: layer_is_global length mismatch");
  }
  if (layer_rope_theta.empty()) {
    layer_rope_theta.resize(static_cast<std::size_t>(num_hidden_layers), 0.0f);
    for (int i = 0; i < num_hidden_layers; ++i) {
      layer_rope_theta[static_cast<std::size_t>(i)] = layer_is_global[static_cast<std::size_t>(i)] ? 0.0f : rope_theta;
    }
  }
  if (static_cast<int>(layer_rope_theta.size()) != num_hidden_layers) {
    throw std::invalid_argument("muse_glimmer: layer_rope_theta length mismatch");
  }
  num_global_layers = 0;
  num_local_layers = 0;
  for (std::uint8_t g : layer_is_global) {
    if (g) ++num_global_layers;
    else ++num_local_layers;
  }
}

std::string MuseGlimmerConfig::canonical_fingerprint() const {
  std::ostringstream ss;
  ss << "muse_glimmer_v1:L=" << num_hidden_layers << ":H=" << hidden_size << ":I=" << intermediate_size
     << ":Q=" << num_attention_heads << ":KV=" << num_key_value_heads << ":D=" << head_dim
     << ":G=" << num_global_layers << ":SWA=" << sliding_window << ":V=" << vocab_size;
  return ss.str();
}

void MuseGlimmerDFlash2Config::finalize_and_validate() {
  if (num_hidden_layers <= 0 || hidden_size <= 0 || intermediate_size <= 0 ||
      num_attention_heads <= 0 || num_key_value_heads <= 0 || head_dim <= 0) {
    throw std::invalid_argument("muse_glimmer_dflash2: invalid dimensions");
  }
  if (block_size < 2 || block_size > 64) {
    throw std::invalid_argument("muse_glimmer_dflash2: block_size must be in [2, 64]");
  }
  if (conv_kernel_size <= 0 || conv_group_size <= 0 || (hidden_size % conv_group_size) != 0) {
    throw std::invalid_argument("muse_glimmer_dflash2: hidden_size must be divisible by conv_group_size");
  }
  if (selector_rank <= 0 || selector_top_k <= 0) {
    throw std::invalid_argument("muse_glimmer_dflash2: invalid selector_rank or selector_top_k");
  }
  if (target_layer_output_ids.empty()) {
    throw std::invalid_argument("muse_glimmer_dflash2: target_layer_output_ids cannot be empty");
  }
}

void MuseGlimmerVisionConfig::finalize_and_validate() {
  if (num_hidden_layers <= 0 || hidden_size <= 0 || intermediate_size <= 0 ||
      num_attention_heads <= 0 || (hidden_size % num_attention_heads) != 0) {
    throw std::invalid_argument("muse_glimmer_vision: invalid dimensions");
  }
  head_dim = hidden_size / num_attention_heads;
  if (patch_size <= 0 || spatial_merge_size <= 0 || sparse_factor <= 0) {
    throw std::invalid_argument("muse_glimmer_vision: invalid patch/merge/sparse params");
  }
}

nlohmann::json MuseGlimmerTelemetry::to_json() const {
  nlohmann::json qm = nlohmann::json::object();
  for (const auto& [k, v] : quant_mix) qm[k] = v;

  nlohmann::json warn_arr = nlohmann::json::array();
  for (std::size_t i = 0; i < warnings.size() && i < 32u; ++i) {
    warn_arr.push_back(warnings[i].substr(0, 240));
  }
  nlohmann::json mk_arr = nlohmann::json::array();
  for (const auto& m : microkernel_routed) {
    if (m == "ipa_lexicon" || m == "verified_ledger" || m == "av_lock") mk_arr.push_back(m);
  }

  return nlohmann::json{
      {"schema_version", "atlas-muse-glimmer-telemetry/v1"},
      {"model_family", "muse_glimmer"},
      {"certifies_zero_unknowns", false},
      {"hybrid_kv",
       {{"pattern", "3:1_local_rope_global_nope"},
        {"policy", to_string(kv_policy)},
        {"local_quant", local_kv_quant_name(kv_policy)},
        {"global_quant", global_kv_quant_name(kv_policy)},
        {"kv_mem_saved_pct", kv_mem_saved_pct},
        {"layers_total", layers_total},
        {"global_layers", global_layers},
        {"sliding_window", sliding_window}}},
      {"drafter",
       {{"kind", drafter_enabled ? "dflash2" : "none"},
        {"enabled", drafter_enabled},
        {"active", drafter_active},
        {"block_size", drafter_block_size},
        {"acceptance_pct", drafter_acceptance_pct ? nlohmann::json(*drafter_acceptance_pct) : nlohmann::json(nullptr)},
        {"auto_bypass_threshold_pct", drafter_auto_bypass_threshold_pct},
        {"bypass_reason", drafter_bypass_reason ? nlohmann::json(*drafter_bypass_reason) : nlohmann::json(nullptr)},
        {"tok_per_s", drafter_tok_per_s ? nlohmann::json(*drafter_tok_per_s) : nlohmann::json(nullptr)}}},
      {"vision_mmproj",
       {{"loaded", vision_loaded},
        {"kind", vision_loaded ? "vit_g14" : "none"},
        {"vram_mib", vision_vram_mib ? nlohmann::json(*vision_vram_mib) : nlohmann::json(nullptr)},
        {"mm2_erank", vision_mm2_erank ? nlohmann::json(*vision_mm2_erank) : nlohmann::json(nullptr)},
        {"image_prefill_tok_s",
         vision_image_prefill_tok_s ? nlohmann::json(*vision_image_prefill_tok_s) : nlohmann::json(nullptr)},
        {"advisory_only", true}}},
      {"preflight_quant",
       {{"format", to_string(format)},
        {"gguf_version", gguf_version ? nlohmann::json(*gguf_version) : nlohmann::json(nullptr)},
        {"quant_mix", std::move(qm)},
        {"regime", to_string(regime)},
        {"median_eff_kurtosis",
         median_eff_kurtosis ? nlohmann::json(*median_eff_kurtosis) : nlohmann::json(nullptr)},
        {"p999_over_med", p999_over_med ? nlohmann::json(*p999_over_med) : nlohmann::json(nullptr)},
        {"vram_est_mib", vram_est_mib},
        {"warnings", std::move(warn_arr)}}},
      {"reasoning_guard",
       {{"reasoning_budget_tokens",
         reasoning_budget_tokens ? nlohmann::json(*reasoning_budget_tokens) : nlohmann::json(nullptr)},
        {"tokens_burned", tokens_burned},
        {"empty_content_triggered", empty_content_triggered},
        {"microkernel_routed", std::move(mk_arr)}}},
  };
}

MuseGlimmerConfig load_muse_glimmer_config_from_hf(const std::filesystem::path& model_dir) {
  const auto root = nlohmann::json::parse(read_text_file(model_dir / "config.json"));
  const auto& tc = root.contains("text_config") && root["text_config"].is_object() ? root["text_config"] : root;

  MuseGlimmerConfig c;
  c.norm_add_one = true;
  c.has_explicit_qk_norm_weights = false;
  c.rope_interleaved = false;
  c.vocab_size = tc.value("vocab_size", c.vocab_size);
  c.hidden_size = tc.value("hidden_size", c.hidden_size);
  c.intermediate_size = tc.value("intermediate_size", c.intermediate_size);
  c.num_hidden_layers = tc.value("num_hidden_layers", c.num_hidden_layers);
  c.num_attention_heads = tc.value("num_attention_heads", c.num_attention_heads);
  c.num_key_value_heads = tc.value("num_key_value_heads", c.num_key_value_heads);
  c.head_dim = tc.value("head_dim", c.head_dim);
  c.max_position_embeddings = tc.value("max_position_embeddings", c.max_position_embeddings);
  c.sliding_window = tc.value("sliding_window", c.sliding_window);
  c.rms_norm_eps = tc.value("rms_norm_eps", c.rms_norm_eps);
  c.post_norm_eps = tc.value("post_norm_eps", c.post_norm_eps);
  c.qk_scale_factor = tc.value("qk_scale_factor", c.qk_scale_factor);
  c.output_multiplier = tc.value("output_multiplier", c.output_multiplier);
  c.final_logit_softcapping = tc.value("final_logit_softcapping", c.final_logit_softcapping);
  c.tie_word_embeddings = tc.value("tie_word_embeddings", false);
  c.bos_token_id = tc.value("bos_token_id", c.bos_token_id);
  c.eos_token_id = tc.value("eos_token_id", c.eos_token_id);
  c.pad_token_id = tc.value("pad_token_id", c.pad_token_id);
  c.image_token_id = root.value("image_token_id", c.image_token_id);
  c.video_token_id = root.value("video_token_id", c.video_token_id);
  if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
    c.rope_theta = tc["rope_parameters"].value("rope_theta", c.rope_theta);
  }
  if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
    c.layer_is_global.clear();
    for (const auto& lt : tc["layer_types"]) {
      c.layer_is_global.push_back(lt.get<std::string>() == "full_attention" ? 1u : 0u);
    }
  }
  if (tc.contains("layer_rope_theta") && tc["layer_rope_theta"].is_array()) {
    c.layer_rope_theta.clear();
    for (const auto& rt : tc["layer_rope_theta"]) {
      c.layer_rope_theta.push_back(rt.get<float>());
    }
  }
  c.finalize_and_validate();
  return c;
}

MuseGlimmerConfig load_muse_glimmer_config_from_gguf(const ingine::GgufFile& gguf) {
  const std::string arch = gguf.get_string("general.architecture").value_or("");
  if (arch != "muse-glimmer" && arch != "muse_glimmer") {
    throw std::invalid_argument("muse_glimmer: unexpected GGUF architecture '" + arch + "'");
  }
  const std::string pfx = arch + ".";
  MuseGlimmerConfig c;
  c.architecture = arch;
  c.model_name = gguf.get_string("general.name").value_or(c.model_name);
  c.norm_add_one = false;
  c.has_explicit_qk_norm_weights = true;
  c.rope_interleaved = true;

  c.num_hidden_layers = int(gguf.get_int(pfx + "block_count").value_or(c.num_hidden_layers));
  c.hidden_size = int(gguf.get_int(pfx + "embedding_length").value_or(c.hidden_size));
  c.intermediate_size = int(gguf.get_int(pfx + "feed_forward_length").value_or(c.intermediate_size));
  c.num_attention_heads = int(gguf.get_int(pfx + "attention.head_count").value_or(c.num_attention_heads));
  c.num_key_value_heads = int(gguf.get_int(pfx + "attention.head_count_kv").value_or(c.num_key_value_heads));
  c.head_dim = int(gguf.get_int(pfx + "attention.key_length").value_or(c.head_dim));
  c.vocab_size = int(gguf.get_int(pfx + "vocab_size").value_or(c.vocab_size));
  c.max_position_embeddings = int(gguf.get_int(pfx + "context_length").value_or(c.max_position_embeddings));
  c.sliding_window = int(gguf.get_int(pfx + "attention.sliding_window").value_or(c.sliding_window));
  c.rms_norm_eps = float(gguf.get_float(pfx + "attention.layer_norm_rms_epsilon").value_or(c.rms_norm_eps));
  c.rope_theta = float(gguf.get_float(pfx + "rope.freq_base").value_or(c.rope_theta));
  c.output_multiplier = float(gguf.get_float(pfx + "logit_scale").value_or(c.output_multiplier));
  c.final_logit_softcapping = float(gguf.get_float(pfx + "final_logit_softcapping").value_or(c.final_logit_softcapping));
  c.bos_token_id = int(gguf.get_int("tokenizer.ggml.bos_token_id").value_or(c.bos_token_id));
  c.eos_token_id = int(gguf.get_int("tokenizer.ggml.eos_token_id").value_or(c.eos_token_id));
  c.pad_token_id = int(gguf.get_int("tokenizer.ggml.padding_token_id").value_or(c.pad_token_id));

  if (const auto swa_pat = gguf.get_int_array(pfx + "attention.sliding_window_pattern");
      swa_pat.has_value() && static_cast<int>(swa_pat->size()) == c.num_hidden_layers) {
    c.layer_is_global.clear();
    for (std::int64_t is_swa : *swa_pat) {
      c.layer_is_global.push_back(is_swa == 0 ? 1u : 0u);
    }
  }
  c.finalize_and_validate();
  return c;
}

MuseGlimmerDFlash2Config load_dflash2_config_from_hf(const std::filesystem::path& drafter_dir) {
  const auto root = nlohmann::json::parse(read_text_file(drafter_dir / "config.json"));
  MuseGlimmerDFlash2Config c;
  c.norm_add_one = false;  // DFlash2 uses Qwen3-style standard RMSNorm weights (verified against model_type="qwen3")
  c.num_hidden_layers = root.value("num_hidden_layers", c.num_hidden_layers);
  c.hidden_size = root.value("hidden_size", c.hidden_size);
  c.intermediate_size = root.value("intermediate_size", c.intermediate_size);
  c.num_attention_heads = root.value("num_attention_heads", c.num_attention_heads);
  c.num_key_value_heads = root.value("num_key_value_heads", c.num_key_value_heads);
  c.head_dim = root.value("head_dim", c.head_dim);
  c.vocab_size = root.value("vocab_size", c.vocab_size);
  c.sliding_window = root.value("sliding_window", c.sliding_window);
  c.rms_norm_eps = root.value("rms_norm_eps", c.rms_norm_eps);
  c.is_causal = root.value("is_causal", false);
  if (root.contains("rope_parameters") && root["rope_parameters"].is_object()) {
    c.rope_theta = root["rope_parameters"].value("rope_theta", c.rope_theta);
  }
  if (root.contains("dflash_config") && root["dflash_config"].is_object()) {
    const auto& df = root["dflash_config"];
    c.block_size = df.value("block_size", c.block_size);
    c.mask_token_id = df.value("mask_token_id", c.mask_token_id);
    c.conv_kernel_size = df.value("conv_kernel_size", c.conv_kernel_size);
    c.conv_group_size = df.value("conv_group_size", c.conv_group_size);
    c.selector_rank = df.value("selector_rank", c.selector_rank);
    c.selector_top_k = df.value("selector_top_k", c.selector_top_k);
    if (df.contains("target_layer_ids") && df["target_layer_ids"].is_array()) {
      c.target_layer_output_ids.clear();
      for (const auto& lid : df["target_layer_ids"]) c.target_layer_output_ids.push_back(lid.get<int>());
    }
  }
  c.finalize_and_validate();
  return c;
}

MuseGlimmerDFlash2Config load_dflash2_config_from_gguf(const ingine::GgufFile& gguf) {
  const std::string arch = gguf.get_string("general.architecture").value_or("");
  if (arch != "dflash") {
    throw std::invalid_argument("muse_glimmer_dflash2: unexpected GGUF architecture '" + arch + "'");
  }
  MuseGlimmerDFlash2Config c;
  c.norm_add_one = false;
  c.num_hidden_layers = int(gguf.get_int("dflash.block_count").value_or(c.num_hidden_layers));
  c.hidden_size = int(gguf.get_int("dflash.embedding_length").value_or(c.hidden_size));
  c.intermediate_size = int(gguf.get_int("dflash.feed_forward_length").value_or(c.intermediate_size));
  c.num_attention_heads = int(gguf.get_int("dflash.attention.head_count").value_or(c.num_attention_heads));
  c.num_key_value_heads = int(gguf.get_int("dflash.attention.head_count_kv").value_or(c.num_key_value_heads));
  c.head_dim = int(gguf.get_int("dflash.attention.key_length").value_or(c.head_dim));
  c.sliding_window = int(gguf.get_int("dflash.attention.sliding_window").value_or(c.sliding_window));
  c.rms_norm_eps = float(gguf.get_float("dflash.attention.layer_norm_rms_epsilon").value_or(c.rms_norm_eps));
  c.rope_theta = float(gguf.get_float("dflash.rope.freq_base").value_or(c.rope_theta));
  c.block_size = int(gguf.get_int("dflash.block_size").value_or(c.block_size));
  c.conv_kernel_size = int(gguf.get_int("dflash.conv_kernel_size").value_or(c.conv_kernel_size));
  c.conv_group_size = int(gguf.get_int("dflash.conv_group_size").value_or(c.conv_group_size));
  c.selector_rank = int(gguf.get_int("dflash.selector_rank").value_or(c.selector_rank));
  c.selector_top_k = int(gguf.get_int("dflash.selector_top_k").value_or(c.selector_top_k));
  if (const auto ls = gguf.get_float("dflash.logit_scale"); ls.has_value() && *ls != 0.0f) {
    c.logit_scale = float(*ls);
  }
  if (const auto sc = gguf.get_float("dflash.final_logit_softcapping"); sc.has_value() && *sc > 0.0f) {
    c.final_logit_softcapping = float(*sc);
  }
  // CRITICAL: GGUF dflash.target_layers stores t_layer_inp indices (e.g. [2, 14, 26, 38, 50]), which correspond
  // to 0-based layer OUTPUT indices [1, 13, 25, 37, 49] (t_layer_inp[k] == output of layer k-1).
  if (const auto tl = gguf.get_int_array("dflash.target_layers"); tl.has_value() && !tl->empty()) {
    c.target_layer_output_ids.clear();
    for (std::int64_t inp_idx : *tl) {
      if (inp_idx <= 0) throw std::invalid_argument("muse_glimmer_dflash2: GGUF target_layers index must be >= 1");
      c.target_layer_output_ids.push_back(static_cast<int>(inp_idx - 1));
    }
  }
  c.finalize_and_validate();
  return c;
}

MuseGlimmerVisionConfig load_vision_config_from_hf(const std::filesystem::path& model_dir) {
  const auto root = nlohmann::json::parse(read_text_file(model_dir / "config.json"));
  const auto& vc = root.contains("vision_config") && root["vision_config"].is_object() ? root["vision_config"] : root;
  MuseGlimmerVisionConfig c;
  c.rope_interleaved = false;
  c.num_hidden_layers = vc.value("num_hidden_layers", c.num_hidden_layers);
  c.hidden_size = vc.value("hidden_size", c.hidden_size);
  c.intermediate_size = vc.value("intermediate_size", c.intermediate_size);
  c.num_attention_heads = vc.value("num_attention_heads", c.num_attention_heads);
  c.patch_size = vc.value("patch_size", c.patch_size);
  c.temporal_patch_size = vc.value("temporal_patch_size", c.temporal_patch_size);
  c.spatial_merge_size = vc.value("spatial_merge_size", c.spatial_merge_size);
  c.layer_norm_eps = vc.value("layer_norm_eps", c.layer_norm_eps);
  c.projector_hidden_size = root.value("projector_hidden_size", c.projector_hidden_size);
  if (root.contains("text_config") && root["text_config"].is_object()) {
    c.projection_dim = root["text_config"].value("hidden_size", c.projection_dim);
  }
  c.finalize_and_validate();
  return c;
}

MuseGlimmerVisionConfig load_vision_config_from_gguf(const ingine::GgufFile& gguf) {
  MuseGlimmerVisionConfig c;
  c.rope_interleaved = true;
  c.num_hidden_layers = int(gguf.get_int("clip.vision.block_count").value_or(c.num_hidden_layers));
  c.hidden_size = int(gguf.get_int("clip.vision.embedding_length").value_or(c.hidden_size));
  c.intermediate_size = int(gguf.get_int("clip.vision.feed_forward_length").value_or(c.intermediate_size));
  c.num_attention_heads = int(gguf.get_int("clip.vision.attention.head_count").value_or(c.num_attention_heads));
  c.patch_size = int(gguf.get_int("clip.vision.patch_size").value_or(c.patch_size));
  c.spatial_merge_size = int(gguf.get_int("clip.vision.spatial_merge_size").value_or(c.spatial_merge_size));
  c.image_size = int(gguf.get_int("clip.vision.image_size").value_or(c.image_size));
  c.projection_dim = int(gguf.get_int("clip.vision.projection_dim").value_or(c.projection_dim));
  c.layer_norm_eps = float(gguf.get_float("clip.vision.attention.layer_norm_epsilon").value_or(c.layer_norm_eps));
  if (const auto* pos = gguf.find("v.position_embd.weight"); pos && pos->ne.size() >= 2) {
    c.pos_emb_grid = int(std::lround(std::sqrt(double(pos->ne[1]))));
  }
  c.finalize_and_validate();
  return c;
}

}  // namespace ingine::backends::muse_glimmer
