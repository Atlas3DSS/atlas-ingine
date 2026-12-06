#include "model/deepseek/backend.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace ingine::model::deepseek {
namespace {

namespace fs = std::filesystem;

void mix_bytes(std::vector<std::uint8_t>& buf, const void* data, std::size_t n) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  buf.insert(buf.end(), p, p + n);
}

template <typename T>
void mix_pod(std::vector<std::uint8_t>& buf, const T& v) {
  mix_bytes(buf, &v, sizeof(T));
}

void mix_str(std::vector<std::uint8_t>& buf, std::string_view s) {
  const std::uint64_t len = static_cast<std::uint64_t>(s.size());
  mix_pod(buf, len);
  if (len > 0) mix_bytes(buf, s.data(), static_cast<std::size_t>(len));
}

template <typename T>
void mix_vec(std::vector<std::uint8_t>& buf, const std::vector<T>& v) {
  const std::uint64_t len = static_cast<std::uint64_t>(v.size());
  mix_pod(buf, len);
  for (const T& item : v) mix_pod(buf, item);
}

std::string sha256_bytes_to_hex(const std::array<std::uint8_t, 32>& d) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (std::size_t i = 0; i < 32; ++i) {
    out[2 * i] = kHex[(d[i] >> 4) & 0xFU];
    out[2 * i + 1] = kHex[d[i] & 0xFU];
  }
  return out;
}

bool is_zero_digest(const std::array<std::uint8_t, 32>& d) noexcept {
  for (std::uint8_t b : d) {
    if (b != 0) return false;
  }
  return true;
}

bool contains_string(const std::vector<std::string>& items, std::string_view needle) noexcept {
  return std::find(items.begin(), items.end(), needle) != items.end();
}

std::uint64_t read_process_rss_bytes() noexcept {
  std::ifstream in("/proc/self/statm");
  if (!in) return 0;
  std::uint64_t total_pages = 0;
  std::uint64_t resident_pages = 0;
  if (!(in >> total_pages >> resident_pages)) return 0;
  const long page_sz = ::sysconf(_SC_PAGESIZE);
  if (page_sz <= 0) return 0;
  return resident_pages * static_cast<std::uint64_t>(page_sz);
}

}  // namespace

const char* deepseek_schema_variant_name(GgufSchemaKind schema) noexcept {
  switch (schema) {
    case GgufSchemaKind::SchemaA_Engram: return "schema_a_engram";
    case GgufSchemaKind::SchemaB_Ple: return "schema_b_ple";
    default: return "";
  }
}

std::string deepseek_config_fingerprint_hex(const DeepSeekV41Config& config) {
  std::vector<std::uint8_t> buf;
  buf.reserve(4096);
  mix_str(buf, config.architecture);
  const auto sk = static_cast<std::uint32_t>(config.schema_kind);
  const auto vr = static_cast<std::uint32_t>(config.variant);
  const std::uint8_t abl = config.abliterated ? 1 : 0;
  mix_pod(buf, sk);
  mix_pod(buf, vr);
  mix_pod(buf, abl);
  mix_pod(buf, config.vocab_size);
  mix_pod(buf, config.hidden_size);
  mix_pod(buf, config.moe_intermediate_size);
  mix_pod(buf, config.num_hidden_layers);
  mix_pod(buf, config.num_attention_heads);
  mix_pod(buf, config.num_key_value_heads);
  mix_pod(buf, config.head_dim);
  mix_pod(buf, config.qk_rope_head_dim);
  mix_pod(buf, config.q_lora_rank);
  mix_pod(buf, config.o_lora_rank);
  mix_pod(buf, config.o_groups);
  mix_pod(buf, config.swiglu_limit);
  mix_pod(buf, config.rms_norm_eps);
  mix_pod(buf, config.max_position_embeddings);
  mix_pod(buf, config.bos_token_id);
  mix_pod(buf, config.eos_token_id);
  mix_pod(buf, config.pad_token_id);
  mix_pod(buf, config.image_token_id);
  mix_pod(buf, config.n_routed_experts);
  mix_pod(buf, config.n_shared_experts);
  mix_pod(buf, config.num_experts_per_tok);
  mix_str(buf, config.scoring_func);
  mix_pod(buf, config.expert_gating_func);
  const std::uint8_t ntk = config.norm_topk_prob ? 1 : 0;
  mix_pod(buf, ntk);
  mix_pod(buf, config.routed_scaling_factor);
  mix_pod(buf, config.sliding_window);
  mix_pod(buf, config.compress_rope_theta);
  mix_str(buf, config.yarn.type);
  mix_pod(buf, config.yarn.theta);
  mix_pod(buf, config.yarn.factor);
  mix_pod(buf, config.yarn.beta_fast);
  mix_pod(buf, config.yarn.beta_slow);
  mix_pod(buf, config.yarn.original_max_position_embeddings);
  mix_vec(buf, config.compress_ratios);
  mix_vec(buf, config.kv_source_layer_ids);
  mix_vec(buf, config.index_source_layer_ids);
  mix_pod(buf, config.index_n_heads);
  mix_pod(buf, config.index_head_dim);
  mix_pod(buf, config.index_topk);
  mix_pod(buf, config.candidate_source_layer_id);
  mix_pod(buf, config.candidate_topk_blocks);
  mix_pod(buf, config.candidate_block_size);
  mix_pod(buf, config.hc_mult);
  mix_pod(buf, config.hc_sinkhorn_iters);
  mix_pod(buf, config.hc_eps);
  mix_vec(buf, config.engram_layer_ids);
  mix_vec(buf, config.engram_num_embeddings);
  mix_pod(buf, config.engram_max_ngram_size);
  mix_pod(buf, config.engram_vocab_size);
  mix_pod(buf, config.engram_n_heads);
  mix_pod(buf, config.engram_head_dim);
  mix_pod(buf, config.engram_pad_token_id);
  mix_pod(buf, config.engram_compressed_vocab_size);
  mix_vec(buf, config.gguf_engram_multipliers);
  mix_vec(buf, config.gguf_engram_primes);
  mix_vec(buf, config.gguf_engram_offsets);
  mix_vec(buf, config.gguf_engram_token_map);
  return sha256_bytes(buf.data(), buf.size());
}

std::string infer_deepseek_weight_precision(const GgufPack& pack) {
  bool has_iq2_xxs = false;
  bool has_iq3_or_iq2s = false;
  bool has_iq4_nl = false;
  bool has_mxfp4 = false;
  bool has_nvfp4 = false;
  bool has_hf_fp8 = false;
  bool has_q8_0 = false;
  for (const auto& t : pack.tensors) {
    if (t.name.find("_exps.") != std::string::npos) {
      if (t.type == GgmlType::IQ2_XXS) has_iq2_xxs = true;
      else if (t.type == GgmlType::IQ3_XXS || t.type == GgmlType::IQ3_S || t.type == GgmlType::IQ2_S) {
        has_iq3_or_iq2s = true;
      } else if (t.type == GgmlType::MXFP4) {
        has_mxfp4 = true;
      } else if (t.type == GgmlType::HF_NVFP4_G16) {
        has_nvfp4 = true;
      }
    }
    if (t.type == GgmlType::IQ4_NL) has_iq4_nl = true;
    if (t.type == GgmlType::Q8_0) has_q8_0 = true;
    if (t.type == GgmlType::HF_FP8_E4M3_UE8M0) has_hf_fp8 = true;
  }

  if (pack.config.schema_kind == GgufSchemaKind::SchemaB_Ple || has_iq3_or_iq2s || has_iq4_nl) {
    return "mix_iq4nl_ple_mxfp4_iq3_iq2s";
  }
  if (has_nvfp4 && has_hf_fp8) return "hf_fp8_nvfp4_mxfp4_engram";
  if (has_mxfp4 && has_hf_fp8) return "hf_fp8_mxfp4_fp8_engram";
  if (has_iq2_xxs) return "iq2_xxs_experts_q8_engram_q8_dense";
  if (has_mxfp4 && has_q8_0) return "mxfp4_experts_q8_engram_q8_dense";
  if (has_mxfp4) return "mxfp4_experts";
  if (has_q8_0) return "q8_0";
  if (!pack.tensors.empty()) {
    const GgmlTypeTraits* tr = ggml_type_traits(pack.tensors.front().type);
    if (tr && tr->name) return std::string("gguf_") + tr->name;
  }
  return "gguf_unknown";
}

ExpectedGgufPackPin to_deepseek_pack_pin(const ingine::model::CheckpointPinSpec& spec,
                                         std::string_view pack_id,
                                         GgufSchemaKind expected_schema,
                                         DeepSeekVariant expected_variant,
                                         std::uint64_t expected_tensor_count) {
  ExpectedGgufPackPin pin;
  pin.pack_id = std::string(pack_id);
  pin.expected_schema = expected_schema;
  pin.expected_variant = expected_variant;
  pin.expected_tensor_count = expected_tensor_count;
  pin.shards.reserve(spec.shards.size());
  for (const auto& s : spec.shards) {
    ExpectedShardPin sp;
    sp.filename = s.filename;
    sp.bytes = s.byte_size;
    sp.sha256 = sha256_bytes_to_hex(s.sha256);
    pin.shards.push_back(std::move(sp));
  }
  return pin;
}

ingine::model::BackendCapabilities deepseek_capabilities(const DeepSeekV41Config& config,
                                                         int max_supported_batch) {
  if (config.variant != DeepSeekVariant::BaseV41Flash) {
    throw std::invalid_argument("deepseek-v41-flash backend requires BaseV41Flash config (dflash MTP is auxiliary)");
  }
  std::string cfg_err;
  if (!config.validate(&cfg_err)) {
    throw std::invalid_argument("deepseek-v41-flash invalid config: " + cfg_err);
  }
  ingine::model::BackendCapabilities caps;
  caps.family = ingine::model::ModelFamily::DeepSeekV4;
  caps.backend_name = "deepseek-v41-flash";
  caps.architecture = "DeepseekV41ForCausalLM";
  caps.supports_text = true;
  caps.supports_images = false;
  caps.supports_speculation = false;
  caps.supports_ngram_draft = true;
  caps.supports_continuous_batching = max_supported_batch > 1;
  caps.max_supported_batch = max_supported_batch > 0 ? max_supported_batch : 1;
  caps.supports_prefix_cache = true;
  caps.supports_host_park = true;
  caps.supports_weight_parking = false;
  caps.supports_tiered_residency = true;
  caps.supports_disk_checkpoint = false;
  caps.supports_persona_hooks = false;
  caps.supports_ablation = false;
  caps.supports_logit_capture = true;
  caps.supports_mtp = false;
  caps.supports_ple_overlay = !config.engram_layer_ids.empty() && config.engram_head_dim > 0;
  caps.supported_gears = {"moe_tiered_v1"};
  caps.supported_kv_cache_modes = {"csa_window128_bf16", "csa_window128_thermal_q4"};
  if (config.schema_kind == GgufSchemaKind::SchemaB_Ple) {
    caps.supported_quant_layouts = {"mix_iq4nl_ple_mxfp4_iq3_iq2s"};
  } else {
    caps.supported_quant_layouts = {
        "mxfp4_experts_q8_engram_q8_dense",
        "iq2_xxs_experts_q8_engram_q8_dense",
        "hf_fp8_nvfp4_mxfp4_engram",
        "hf_fp8_mxfp4_fp8_engram",
    };
  }
  if (config.image_token_id >= 0) {
    caps.media_token_ids = {config.image_token_id};
  }
  caps.vocab_size = config.vocab_size;
  caps.max_position_embeddings = static_cast<int>(config.max_position_embeddings);
  return caps;
}

void validate_deepseek_runtime_options(const DeepSeekV41Config& config,
                                       const ingine::model::RuntimeOptions& options,
                                       int max_supported_batch) {
  const auto caps = deepseek_capabilities(config, max_supported_batch);
  ingine::model::validate_runtime_options_against_capabilities(caps, options);

  if (options.kv_fp8) {
    throw std::invalid_argument("deepseek-v41-flash does not support kv_fp8");
  }
  if (options.kv_q4 && max_supported_batch <= 1) {
    throw std::invalid_argument("deepseek-v41-flash does not support kv_q4");
  }
  if (options.kv_paged) {
    throw std::invalid_argument("deepseek-v41-flash does not support generic paged full-KV mode (uses CSA window128+compressed KV)");
  }
  if (options.kv_vram_mb != 0 || !options.kv_swap_dir.empty()) {
    throw std::invalid_argument("deepseek-v41-flash does not support generic kv_vram_mb or kv_swap_dir options");
  }
  if (options.park_mb > 0 && max_supported_batch <= 1) {
    throw std::invalid_argument("deepseek-v41-flash does not support conversation parking yet");
  }
  if (options.elastic_vram_max_tokens < 0 || options.elastic_vram_target_tokens < 0) {
    throw std::invalid_argument("deepseek-v41-flash elastic_vram_max_tokens/target_tokens must be >= 0");
  }
  if (options.elastic_vram_max_tokens > 0 && options.elastic_vram_target_tokens > 0 &&
      options.elastic_vram_target_tokens >= options.elastic_vram_max_tokens) {
    throw std::invalid_argument("deepseek-v41-flash elastic_vram_target_tokens must be < elastic_vram_max_tokens");
  }
  if (options.strict_dense && (options.elastic_vram_max_tokens > 0 || options.elastic_vram_target_tokens > 0 ||
                               options.elastic_ram_q4_cap_gib > 0 || !options.elastic_nvme_spill_file.empty())) {
    throw std::invalid_argument("deepseek-v41-flash --strict-dense cannot be combined with Thermal KV window/spill options");
  }
  if (options.max_kv_tokens != 0) {
    throw std::invalid_argument("deepseek-v41-flash does not support max_kv_tokens shared pool");
  }
  if (options.offload_vram_mb < 0 || options.offload_ram_mb < 0) {
    throw std::invalid_argument("deepseek-v41-flash offload budgets must be non-negative");
  }
  if (!options.expert_ranking.empty() || !options.dump_router_stats.empty()) {
    throw std::invalid_argument("deepseek-v41-flash Phase 0 host adapter does not support router dump/ranking files");
  }
  if (!options.refusal_map.empty()) {
    throw std::invalid_argument("deepseek-v41-flash does not support refusal_map hooks");
  }
  if (options.ple_cache_mb < 0) {
    throw std::invalid_argument("deepseek-v41-flash ple_cache_mb must be >= 0");
  }
  ingine::ngram::NGramCapabilities ng_caps{};
  const bool has_engram = !config.engram_layer_ids.empty() && config.engram_head_dim > 0;
  ng_caps.has_native_engram_table = has_engram;
  ng_caps.supports_plovl01_overlay = has_engram;
  ng_caps.supports_external_ngram_draft = false;
  ng_caps.supports_verified_ledger = true;
  ng_caps.supports_token_logprobs = true;
  ng_caps.native_max_ngram_size = has_engram ? config.engram_max_ngram_size : 0;
  ng_caps.native_head_dim = has_engram ? config.engram_head_dim : 0;
  ng_caps.native_table_layers = has_engram ? static_cast<int>(config.engram_layer_ids.size()) : 0;
  (void)ingine::ngram::resolve_ngram_policy(options.ngram_policy, options.ngram_kind, ng_caps,
                                            !options.ple_overlay_path.empty());
}

ingine::model::CheckpointIdentity make_deepseek_checkpoint_identity(
    const GgufPack& pack,
    const DeepSeekBackendProfileOptions& profile) {
  ingine::model::CheckpointIdentity cid;
  cid.format = pack.shards.empty()
                   ? ingine::model::CheckpointFormat::Unknown
                   : ((pack.source_format == PackSourceFormat::Safetensors)
                          ? ingine::model::CheckpointFormat::Safetensors
                          : ingine::model::CheckpointFormat::Gguf);
  cid.schema_variant = deepseek_schema_variant_name(pack.config.schema_kind);
  cid.model_id = profile.model_id;
  if (cid.model_id.empty()) {
    auto it = pack.kv.find("general.name");
    if (it != pack.kv.end() && it->second.kind == GgufKvEntry::Kind::String && !it->second.str.empty()) {
      cid.model_id = it->second.str;
    } else if (!pack.shards.empty()) {
      cid.model_id = fs::path(pack.shards.front().path).stem().string();
    } else {
      cid.model_id = "deepseek-v41-flash";
    }
  }
  cid.revision = profile.revision;
  cid.shard_count = static_cast<std::uint32_t>(pack.shards.size());
  if (profile.config_sha256.has_value()) cid.config_sha256 = *profile.config_sha256;
  if (profile.tokenizer_sha256.has_value()) cid.tokenizer_sha256 = *profile.tokenizer_sha256;
  if (profile.chat_template_sha256.has_value()) {
    cid.chat_template_sha256 = *profile.chat_template_sha256;
  } else if (!pack.chat_template.empty()) {
    const std::string ct_hex = sha256_bytes(pack.chat_template.data(), pack.chat_template.size());
    cid.chat_template_sha256 = ingine::model::parse_sha256_hex(ct_hex);
  }

  // Recompute live weight manifest digest so in-memory tensor/shard/config mutations revoke
  // reuse fail-closed instead of honoring stale verification fields.
  const std::string live_manifest_hex = compute_weight_manifest_sha256(pack);
  bool manifest_ok = !pack.shards.empty() && !pack.tensors.empty() &&
                     pack.config.variant == DeepSeekVariant::BaseV41Flash &&
                     !cid.schema_variant.empty() &&
                     pack.config.validate(nullptr) &&
                     pack.weight_manifest_sha256 == live_manifest_hex;
  if (manifest_ok) {
    try {
      cid.weight_manifest_sha256 = ingine::model::parse_sha256_hex(live_manifest_hex);
      manifest_ok = !is_zero_digest(cid.weight_manifest_sha256);
    } catch (const std::invalid_argument&) {
      manifest_ok = false;
      cid.weight_manifest_sha256 = {};
    }
  }
  cid.weight_manifest_verified = manifest_ok;

  if (manifest_ok && pack.is_verified_for_reuse()) {
    try {
      const auto set_sha = ingine::model::parse_sha256_hex(pack.shard_set_sha256);
      if (!is_zero_digest(set_sha)) {
        cid.shard_set_sha256 = set_sha;
        cid.shard_digests_verified = true;
        cid.verification_level = ingine::model::VerificationLevel::PinnedVerified;
        return cid;
      }
    } catch (const std::invalid_argument&) {
    }
  }

  cid.shard_digests_verified = false;
  cid.shard_set_sha256 = {};
  cid.verification_level = (!pack.shards.empty() && !pack.tensors.empty())
                               ? ingine::model::VerificationLevel::HeadersOnly
                               : ingine::model::VerificationLevel::Unverified;
  return cid;
}

ingine::model::BackendStateIdentity make_deepseek_state_identity(
    const GgufPack& pack,
    const DeepSeekBackendProfileOptions& profile,
    const ingine::model::RuntimeOptions& options,
    int max_supported_batch) {
  validate_deepseek_runtime_options(pack.config, options, max_supported_batch);
  const auto caps = deepseek_capabilities(pack.config, max_supported_batch);
  if (!contains_string(caps.supported_gears, profile.gear)) {
    throw std::invalid_argument("deepseek-v41-flash unsupported gear: '" + profile.gear + "'");
  }
  if (!contains_string(caps.supported_kv_cache_modes, profile.kv_cache_mode)) {
    throw std::invalid_argument("deepseek-v41-flash unsupported kv_cache_mode: '" + profile.kv_cache_mode + "'");
  }
  if (profile.act_dtype == ingine::model::ActivationDtype::Unknown) {
    throw std::invalid_argument("deepseek-v41-flash requires explicit non-Unknown ActivationDtype");
  }
  if (profile.router_bias_mode.empty()) {
    throw std::invalid_argument("deepseek-v41-flash requires non-empty router_bias_mode");
  }

  const std::string eff_weight_prec =
      profile.weight_precision.empty() ? infer_deepseek_weight_precision(pack) : profile.weight_precision;
  const std::string cfg_hex = deepseek_config_fingerprint_hex(pack.config);

  ingine::model::BackendStateIdentity id;
  id.family = ingine::model::ModelFamily::DeepSeekV4;
  id.backend_name = "deepseek-v41-flash";
  id.checkpoint = make_deepseek_checkpoint_identity(pack, profile);
  id.state_layout_id = "dsv41_csa_w128_hc4_" +
                       std::string(id.checkpoint.schema_variant.empty() ? "unknown" : id.checkpoint.schema_variant) +
                       "_v1";
  id.act_dtype = profile.act_dtype;
  id.numeric_abi = std::string("act=") + ingine::model::to_string(profile.act_dtype) +
                   ";weight=" + eff_weight_prec +
                   ";accum=fp32;kv=" + profile.kv_cache_mode +
                   ";bias=" + profile.router_bias_mode +
                   ";dense_fp8=" + (options.dense_fp8 ? "1" : "0") +
                   ";vram_mb=" + std::to_string(options.offload_vram_mb) +
                   ";ram_mb=" + std::to_string(options.offload_ram_mb);
  id.weight_precision = eff_weight_prec;
  id.kv_format = "csa_window128_compressed_r2r1_idx512";
  id.kv_cache_mode = profile.kv_cache_mode;
  id.gear = profile.gear;
  id.max_ctx = options.max_ctx;
  id.prefill_chunk = options.prefill_chunk;
  id.spec_enabled = false;
  id.mtp_enabled = false;
  id.media_enabled = false;
  id.persona_key = 0;
  id.persona_fingerprint.clear();
  id.cache_namespace = profile.cache_namespace;
  id.rendering_fingerprint = profile.rendering_fingerprint.empty() ? "deepseek_v41_dsml_nothink_v1"
                                                                   : profile.rendering_fingerprint;
  id.family_state_fingerprint =
      "cfg=" + cfg_hex + ";bias=" + profile.router_bias_mode + ";schema=" + id.checkpoint.schema_variant;
  return id;
}

ingine::model::WorkerProfile make_deepseek_worker_profile(
    const GgufPack& pack,
    const DeepSeekBackendProfileOptions& profile,
    const ingine::model::RuntimeOptions& options,
    int max_supported_batch) {
  const auto id = make_deepseek_state_identity(pack, profile, options, max_supported_batch);
  ingine::model::WorkerProfile wp;
  wp.family = ingine::model::ModelFamily::DeepSeekV4;
  wp.model_id = id.checkpoint.model_id;
  wp.gear = id.gear;
  wp.kv_cache_mode = id.kv_cache_mode;
  wp.tokenizer_format = "deepseek_v41_3stage_bpe";
  wp.chat_template_family = "deepseek_v41_dsml";
  wp.max_ctx = options.max_ctx;
  wp.max_batch = std::max(1, options.max_batch);
  wp.capabilities = deepseek_capabilities(pack.config, std::max(max_supported_batch, options.max_batch));
  wp.state_identity = id;
  return wp;
}

ingine::model::AdmissionEstimate make_deepseek_admission_estimate(
    const GgufPack& pack,
    const DeepSeekBackendProfileOptions& profile,
    int max_ctx,
    int max_batch,
    int max_supported_batch) {
  ingine::model::AdmissionEstimate est;
  if (max_ctx <= 0 || max_batch <= 0) {
    est.fits_current_budget = false;
    est.reason = "max_ctx and max_batch must be positive";
    return est;
  }
  const auto caps = deepseek_capabilities(pack.config, max_supported_batch);
  const DeepSeekResidencyReport drep =
      estimate_residency(pack, profile.vram_budget_bytes, profile.kv_workspace_reserve_bytes);
  est.required_device_bytes = drep.vram_fixed_dense.bytes + drep.vram_hot_routed_experts.bytes +
                              drep.vram_kv_workspace_reserve.bytes;
  est.required_host_ram_bytes = drep.host_ram_cold_routed_experts.bytes;
  est.required_mmap_bytes = drep.nvme_mmap_engram.bytes;
  est.required_nvme_swap_bytes = 0;

  const bool batch_ok =
      (max_batch == 1) || (caps.supports_continuous_batching && max_batch <= caps.max_supported_batch);
  const bool ctx_ok = max_ctx <= static_cast<int>(pack.config.max_position_embeddings);
  const bool vram_ok = est.required_device_bytes <= profile.vram_budget_bytes;
  const bool ram_ok = est.required_host_ram_bytes <= profile.host_ram_budget_bytes;
  est.fits_current_budget = batch_ok && ctx_ok && vram_ok && ram_ok;
  if (!batch_ok) {
    est.reason = "requested max_batch exceeds supported backend max_supported_batch (" +
                 std::to_string(caps.max_supported_batch) + ")";
  } else if (!ctx_ok) {
    est.reason = "requested max_ctx exceeds model max_position_embeddings";
  } else if (!vram_ok) {
    est.reason = "required dense+KV VRAM exceeds configured vram_budget_bytes";
  } else if (!ram_ok) {
    est.reason = "required cold routed experts exceed configured host_ram_budget_bytes";
  } else {
    est.reason = "fits_tiered_vram_host_mmap_budget";
  }
  return est;
}

// --- DeepSeekSession ---

DeepSeekSession::DeepSeekSession(ingine::model::BackendStateIdentity identity,
                                 const DeepSeekV41Config& config)
    : identity_(std::move(identity)), vocab_size_(config.vocab_size) {
  const std::size_t model_limit =
      config.max_position_embeddings > 0 ? static_cast<std::size_t>(config.max_position_embeddings) : 0;
  if (identity_.max_ctx > 0) {
    const std::size_t cfg_ctx = static_cast<std::size_t>(identity_.max_ctx);
    max_ctx_ = model_limit > 0 ? std::min(cfg_ctx, model_limit) : cfg_ctx;
  } else {
    max_ctx_ = model_limit;
  }
  if (!config.gguf_engram_token_map.empty()) {
    std::string err;
    if (!engram_.init_from_config(config, &err)) {
      throw std::invalid_argument("DeepSeekSession failed to initialize EngramHashSession: " + err);
    }
    has_engram_ = true;
  }
  owned_bytes_.store(compute_owned_bytes_locked(), std::memory_order_release);
}

std::size_t DeepSeekSession::compute_owned_bytes_locked() const noexcept {
  const std::size_t sso_cap = std::string().capacity();
  std::size_t bytes = committed_tokens_.capacity() * sizeof(std::int32_t) +
                      committed_token_mask_.capacity() * sizeof(std::uint8_t) +
                      checkpoints_.capacity() * sizeof(SavedCheckpoint);
  for (const auto& cp : checkpoints_) {
    if (cp.prefix_digest_sha256.capacity() > sso_cap) {
      bytes += cp.prefix_digest_sha256.capacity() + 1;
    }
  }
  if (has_engram_) {
    bytes += engram_.allocated_bytes();
  }
  return bytes;
}

void DeepSeekSession::reset_locked() {
  std::vector<std::int32_t>().swap(committed_tokens_);
  std::vector<std::uint8_t>().swap(committed_token_mask_);
  std::vector<SavedCheckpoint>().swap(checkpoints_);
  if (has_engram_) engram_.reset();
  owned_bytes_.store(compute_owned_bytes_locked(), std::memory_order_release);
}

void DeepSeekSession::reset() {
  std::lock_guard<std::mutex> lock(session_mu_);
  reset_locked();
}

std::size_t DeepSeekSession::state_bytes() const noexcept {
  return owned_bytes_.load(std::memory_order_acquire);
}

std::size_t DeepSeekSession::restorable_prefix_len(std::size_t max_prefix_len) const noexcept {
  std::lock_guard<std::mutex> lock(session_mu_);
  const std::size_t tip = committed_tokens_.size();
  if (tip == 0 || max_prefix_len == 0) return 0;
  if (max_prefix_len >= tip) return tip;
  std::size_t best = 0;
  for (const auto& cp : checkpoints_) {
    if (cp.token_count > 0 && cp.token_count <= max_prefix_len && cp.token_count < tip &&
        cp.token_count > best) {
      best = cp.token_count;
    }
  }
  return best;
}

void DeepSeekSession::truncate(std::size_t new_token_count) {
  std::lock_guard<std::mutex> lock(session_mu_);
  const std::size_t tip = committed_tokens_.size();
  if (new_token_count > tip) {
    throw std::out_of_range("DeepSeekSession::truncate past committed token length");
  }
  if (new_token_count == tip) return;
  if (new_token_count == 0) {
    reset_locked();
    return;
  }
  auto it = std::find_if(checkpoints_.begin(), checkpoints_.end(), [&](const SavedCheckpoint& cp) {
    return cp.token_count == new_token_count;
  });
  if (it == checkpoints_.end() || it->prefix_digest_sha256 != compute_prefix_digest(new_token_count)) {
    throw std::logic_error(
        "DeepSeekSession::truncate requires a saved CSA/window checkpoint at target prefix length");
  }
  committed_tokens_.resize(new_token_count);
  committed_token_mask_.resize(new_token_count);
  if (has_engram_) engram_.truncate(new_token_count);
  checkpoints_.erase(
      std::remove_if(checkpoints_.begin(), checkpoints_.end(),
                     [&](const SavedCheckpoint& cp) { return cp.token_count > new_token_count; }),
      checkpoints_.end());
  owned_bytes_.store(compute_owned_bytes_locked(), std::memory_order_release);
}

bool DeepSeekSession::commit_tokens(std::span<const std::int32_t> token_ids,
                                    std::span<const std::uint8_t> token_mask,
                                    std::vector<std::int64_t>* out_engram_hashes,
                                    std::string* err) {
  std::lock_guard<std::mutex> lock(session_mu_);
  if (!token_mask.empty() && token_mask.size() != token_ids.size()) {
    if (err) *err = "DeepSeekSession::commit_tokens: token_mask size mismatch";
    return false;
  }
  if (max_ctx_ > 0 &&
      (token_ids.size() > max_ctx_ || committed_tokens_.size() > max_ctx_ - token_ids.size())) {
    if (err) {
      *err = "DeepSeekSession::commit_tokens: commit would exceed max_ctx (" +
             std::to_string(max_ctx_) + ")";
    }
    return false;
  }
  for (std::size_t i = 0; i < token_ids.size(); ++i) {
    const std::int32_t tid = token_ids[i];
    if (tid < 0 || (vocab_size_ > 0 && tid >= vocab_size_)) {
      if (err) *err = "DeepSeekSession::commit_tokens: token id out of vocab range";
      return false;
    }
  }
  if (token_ids.empty()) {
    if (out_engram_hashes) out_engram_hashes->clear();
    return true;
  }

  std::vector<std::int64_t> step_hashes;
  if (has_engram_) {
    const std::uint8_t* mask_ptr = token_mask.empty() ? nullptr : token_mask.data();
    if (!engram_.step(token_ids.data(), mask_ptr, token_ids.size(), &step_hashes, err)) {
      return false;
    }
  }
  committed_tokens_.insert(committed_tokens_.end(), token_ids.begin(), token_ids.end());
  if (token_mask.empty()) {
    committed_token_mask_.insert(committed_token_mask_.end(), token_ids.size(), 1U);
  } else {
    committed_token_mask_.insert(committed_token_mask_.end(), token_mask.begin(), token_mask.end());
  }
  owned_bytes_.store(compute_owned_bytes_locked(), std::memory_order_release);
  if (out_engram_hashes) *out_engram_hashes = std::move(step_hashes);
  return true;
}

std::size_t DeepSeekSession::save_checkpoint() {
  std::lock_guard<std::mutex> lock(session_mu_);
  const std::size_t len = committed_tokens_.size();
  if (len == 0) return 0;
  for (const auto& cp : checkpoints_) {
    if (cp.token_count == len) return len;
  }
  checkpoints_.push_back(SavedCheckpoint{len, compute_prefix_digest(len)});
  std::sort(checkpoints_.begin(), checkpoints_.end(),
            [](const SavedCheckpoint& a, const SavedCheckpoint& b) {
              return a.token_count < b.token_count;
            });
  owned_bytes_.store(compute_owned_bytes_locked(), std::memory_order_release);
  return len;
}

void DeepSeekSession::clear_checkpoints() {
  std::lock_guard<std::mutex> lock(session_mu_);
  std::vector<SavedCheckpoint>().swap(checkpoints_);
  owned_bytes_.store(compute_owned_bytes_locked(), std::memory_order_release);
}

std::vector<std::size_t> DeepSeekSession::saved_checkpoint_lengths() const {
  std::lock_guard<std::mutex> lock(session_mu_);
  std::vector<std::size_t> out;
  out.reserve(checkpoints_.size());
  for (const auto& cp : checkpoints_) out.push_back(cp.token_count);
  return out;
}

void DeepSeekSession::set_cache_namespace(std::string cache_namespace) {
  std::lock_guard<std::mutex> lock(session_mu_);
  identity_.cache_namespace = std::move(cache_namespace);
}

DeepSeekParkedEntry DeepSeekSession::capture_parked_snapshot(
    const ingine::model::BackendStateIdentity& req_identity,
    bool is_root_prefix) const {
  std::lock_guard<std::mutex> lock(session_mu_);
  DeepSeekParkedEntry entry;
  entry.identity = req_identity;
  entry.tokens = committed_tokens_;
  entry.token_mask = committed_token_mask_;
  entry.prefix_digest_sha256 = compute_prefix_digest(committed_tokens_.size());
  entry.is_root_prefix = is_root_prefix;
  entry.bytes = entry.compute_bytes();
  return entry;
}

bool DeepSeekSession::restore_parked_snapshot(const DeepSeekParkedEntry& entry, std::string* err) {
  std::lock_guard<std::mutex> lock(session_mu_);
  if (entry.tokens.empty() || entry.tokens.size() != entry.token_mask.size()) {
    if (err) *err = "DeepSeekSession::restore_parked_snapshot: empty or mismatched snapshot";
    return false;
  }
  if (max_ctx_ > 0 && entry.tokens.size() > max_ctx_) {
    if (err) *err = "DeepSeekSession::restore_parked_snapshot: snapshot exceeds max_ctx";
    return false;
  }
  reset_locked();
  if (has_engram_) {
    std::vector<std::int64_t> discard;
    if (!engram_.step(entry.tokens.data(), entry.token_mask.data(), entry.tokens.size(), &discard, err)) {
      reset_locked();
      return false;
    }
  }
  identity_ = entry.identity;
  committed_tokens_ = entry.tokens;
  committed_token_mask_ = entry.token_mask;
  checkpoints_.push_back(SavedCheckpoint{committed_tokens_.size(), compute_prefix_digest(committed_tokens_.size())});
  owned_bytes_.store(compute_owned_bytes_locked(), std::memory_order_release);
  return true;
}

std::string DeepSeekSession::compute_prefix_digest(std::size_t len) const {
  std::vector<std::uint8_t> buf;
  buf.reserve(len * (sizeof(std::int32_t) + sizeof(std::uint8_t)));
  if (len > 0) {
    mix_bytes(buf, committed_tokens_.data(), len * sizeof(std::int32_t));
    mix_bytes(buf, committed_token_mask_.data(), len * sizeof(std::uint8_t));
  }
  return sha256_bytes(buf.data(), buf.size());
}

// --- DeepSeekHostBackend ---

DeepSeekHostBackend::DeepSeekHostBackend(GgufPack pack,
                                         ingine::model::RuntimeOptions options,
                                         DeepSeekBackendProfileOptions profile)
    : pack_(std::move(pack)),
      options_(std::move(options)),
      profile_(std::move(profile)),
      capabilities_(deepseek_capabilities(pack_.config, options_.max_batch)),
      state_identity_(make_deepseek_state_identity(pack_, profile_, options_)),
      worker_profile_(make_deepseek_worker_profile(pack_, profile_, options_)),
      parked_cache_((options_.prefix_cache && options_.park_host_mb > 0)
                        ? (static_cast<std::size_t>(options_.park_host_mb) << 20)
                        : 0ULL) {
  const int nslots = std::max(1, options_.max_batch);
  slots_.resize(static_cast<std::size_t>(nslots));
  for (auto& slot : slots_) {
    slot.session = std::make_unique<DeepSeekSession>(state_identity_, pack_.config);
  }
}

std::string DeepSeekHostBackend::model_id() const { return state_identity_.checkpoint.model_id; }

int DeepSeekHostBackend::max_model_len() const { return options_.max_ctx; }

std::string DeepSeekHostBackend::offload_summary() const {
  const auto live = residency_report();
  const auto proj = admission_estimate(options_.max_ctx, std::max(1, options_.max_batch));
  char buf[320];
  std::snprintf(buf, sizeof(buf),
                "deepseek-v41-flash live: device=0 B, host_state=%llu B, rss=%.2f MiB; "
                "projected admission: device=%.2f GiB, host_ram=%.2f GiB, mmap=%.2f GiB",
                static_cast<unsigned long long>(live.host_ram_bytes),
                static_cast<double>(live.process_rss_bytes) / (1024.0 * 1024.0),
                static_cast<double>(proj.required_device_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(proj.required_host_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(proj.required_mmap_bytes) / (1024.0 * 1024.0 * 1024.0));
  return buf;
}

int DeepSeekHostBackend::max_batch_size() const { return std::max(1, options_.max_batch); }

bool DeepSeekHostBackend::can_admit_slot(int prompt_tokens, int max_new_tokens) const {
  if (prompt_tokens <= 0 || max_new_tokens <= 0 || prompt_tokens >= options_.max_ctx) return false;
  std::lock_guard<std::mutex> lock(slots_mu_);
  for (const auto& s : slots_) {
    if (!s.in_use) return true;
  }
  return false;
}

void DeepSeekHostBackend::validate_prompt_or_throw(const ingine::model::Prompt& prompt,
                                                   int max_new_tokens,
                                                   const ingine::model::Sampling& sampling,
                                                   std::span<const std::uint8_t> token_mask) const {
  if (!token_mask.empty() && token_mask.size() != prompt.ids.size()) {
    throw std::invalid_argument("DeepSeekHostBackend: token_mask length must equal prompt.ids length");
  }
  ingine::model::validate_request_against_capabilities(
      capabilities_, options_.max_ctx, prompt, max_new_tokens, sampling);
}

ingine::model::GenerateStats DeepSeekHostBackend::generate(
    std::span<const std::int32_t> prompt,
    int max_new_tokens,
    const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids,
    const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  ingine::model::Prompt p;
  p.ids = prompt;
  return generate(p, max_new_tokens, sampling, stop_ids, on_tokens, {});
}

ingine::model::GenerateStats DeepSeekHostBackend::generate(
    const ingine::model::Prompt& prompt,
    int max_new_tokens,
    const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids,
    const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  return generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, {});
}

ingine::model::GenerateStats DeepSeekHostBackend::generate(
    const ingine::model::Prompt& prompt,
    int max_new_tokens,
    const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> /*stop_ids*/,
    const std::function<bool(std::span<const std::int32_t>)>& /*on_tokens*/,
    const ingine::model::PrefillCallback& /*on_prefill*/) {
  validate_prompt_or_throw(prompt, max_new_tokens, sampling, {});
  throw std::logic_error("deepseek-v41-flash: Phase 0 CPU host scaffold has no GPU execution kernels");
}

ingine::model::GenerateStats DeepSeekHostBackend::generate_request(
    const ingine::model::BackendRequest& req,
    int max_new_tokens,
    const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> /*stop_ids*/,
    const std::function<bool(std::span<const std::int32_t>)>& /*on_tokens*/,
    const ingine::model::PrefillCallback& /*on_prefill*/) {
  validate_prompt_or_throw(req.prompt, max_new_tokens, sampling, req.token_mask);
  throw std::logic_error("deepseek-v41-flash: Phase 0 CPU host scaffold has no GPU execution kernels");
}

void DeepSeekHostBackend::reset_session() {
  std::lock_guard<std::mutex> lock(slots_mu_);
  for (const auto& slot : slots_) {
    if (slot.in_use) {
      throw std::logic_error(
          "DeepSeekHostBackend::reset_session: cannot reset while a session slot is acquired; "
          "release all slots first");
    }
  }
  for (auto& slot : slots_) {
    if (slot.session) slot.session->reset();
  }
  parked_cache_.clear();
}

std::unique_ptr<ingine::model::BackendSession> DeepSeekHostBackend::create_session() {
  return std::make_unique<DeepSeekSession>(state_identity_, pack_.config);
}

ingine::model::BackendSession* DeepSeekHostBackend::acquire_session(int slot) {
  std::lock_guard<std::mutex> lock(slots_mu_);
  if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) return nullptr;
  auto& st = slots_[static_cast<std::size_t>(slot)];
  if (!st.session || st.in_use) return nullptr;
  st.in_use = true;
  return st.session.get();
}

void DeepSeekHostBackend::release_session(int slot) {
  std::lock_guard<std::mutex> lock(slots_mu_);
  if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) return;
  slots_[static_cast<std::size_t>(slot)].in_use = false;
}

ingine::model::PrefixCacheStats DeepSeekHostBackend::cache_stats() const {
  std::lock_guard<std::mutex> lock(slots_mu_);
  return parked_cache_.stats();
}

bool DeepSeekHostBackend::park_session_prefix(int slot, std::string cache_namespace, bool is_root_prefix) {
  std::lock_guard<std::mutex> lock(slots_mu_);
  if (!options_.prefix_cache || parked_cache_.budget_bytes() == 0) return false;
  if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size() ||
      !slots_[static_cast<std::size_t>(slot)].session) {
    return false;
  }
  auto& sess = *slots_[static_cast<std::size_t>(slot)].session;
  ingine::model::BackendStateIdentity id = state_identity_;
  if (!cache_namespace.empty()) {
    id.cache_namespace = std::move(cache_namespace);
  } else if (!sess.identity().cache_namespace.empty()) {
    id.cache_namespace = sess.identity().cache_namespace;
  }
  return parked_cache_.insert(sess.capture_parked_snapshot(id, is_root_prefix));
}

ingine::model::SessionLookupResult DeepSeekHostBackend::prepare_request_prefix(
    const ingine::model::BackendRequest& req,
    int slot) {
  validate_prompt_or_throw(req.prompt, 1, ingine::model::Sampling{}, req.token_mask);

  std::vector<std::uint8_t> default_mask;
  std::span<const std::uint8_t> eff_mask = req.token_mask;
  if (eff_mask.empty()) {
    default_mask.assign(req.prompt.ids.size(), 1U);
    eff_mask = default_mask;
  }

  const bool effective_use_cache =
      options_.prefix_cache && req.use_prefix_cache && !req.prompt.bypass_prefix_cache;

  ingine::model::SessionLookupQuery q;
  q.identity = state_identity_;
  if (!req.cache_namespace.empty()) {
    q.identity.cache_namespace = req.cache_namespace;
  } else if (!req.prompt.cache_namespace.empty()) {
    q.identity.cache_namespace = req.prompt.cache_namespace;
  }
  q.prompt_ids = req.prompt.ids;
  q.prompt_mask = eff_mask;
  q.images = req.prompt.images;
  q.use_prefix_cache = effective_use_cache;

  std::lock_guard<std::mutex> lock(slots_mu_);
  if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size() ||
      !slots_[static_cast<std::size_t>(slot)].session) {
    return ingine::model::SessionLookupResult{
        false, 0, ingine::model::Reuse::None, "invalid_session_slot"};
  }
  auto& sess = *slots_[static_cast<std::size_t>(slot)].session;
  const auto live_probe = ingine::model::lookup_session_prefix(sess, q);
  const DeepSeekParkedEntry* parked =
      (effective_use_cache && req.prompt.images.empty())
          ? parked_cache_.find_longest_prefix(q.identity, req.prompt.ids, eff_mask, req.prompt.ids.size())
          : nullptr;
  const std::size_t parked_len = parked ? parked->tokens.size() : 0ULL;
  if (parked && (!live_probe.hit || parked_len > live_probe.reused_tokens)) {
    std::string restore_err;
    if (sess.restore_parked_snapshot(*parked, &restore_err)) {
      parked_cache_.record_h2d_restore(parked->bytes);
      return ingine::model::SessionLookupResult{
          true, parked_len, ingine::model::Reuse::HostParked, "hit_host_parked"};
    }
  }
  const auto res = ingine::model::restore_session_prefix(sess, q);
  if (!res.hit) {
    sess.set_cache_namespace(q.identity.cache_namespace);
  }
  return res;
}

void DeepSeekHostBackend::evaluate_teacher_forced(
    const ingine::model::BackendRequest& req,
    std::span<const int> capture_positions,
    const ingine::model::LogitCallback& on_logits) {
  (void)capture_positions;
  (void)on_logits;
  validate_prompt_or_throw(req.prompt, 1, ingine::model::Sampling{}, req.token_mask);
  throw std::logic_error("deepseek-v41-flash: Phase 0 CPU host scaffold has no GPU execution kernels");
}

void DeepSeekHostBackend::evaluate_teacher_forced(
    std::span<const std::int32_t> token_ids,
    std::span<const int> capture_positions,
    bool /*use_prefix_cache*/,
    const ingine::model::LogitCallback& on_logits,
    std::span<const std::uint8_t> token_mask) {
  ingine::model::Prompt p;
  p.ids = token_ids;
  ingine::model::BackendRequest req;
  req.prompt = p;
  req.token_mask = token_mask;
  evaluate_teacher_forced(req, capture_positions, on_logits);
}

ingine::model::ResidencyReport DeepSeekHostBackend::residency_report() const {
  ingine::model::ResidencyReport rep;
  // CPU-only Phase 0 host adapter allocates no device weights/KV/cache, mmap weights, or swap;
  // report strictly retained host session-buffer capacity bytes and live process RSS.
  {
    std::lock_guard<std::mutex> lock(slots_mu_);
    for (const auto& slot : slots_) {
      if (slot.session) rep.host_ram_bytes += slot.session->state_bytes();
    }
    rep.host_ram_bytes += parked_cache_.used_bytes();
  }
  rep.process_rss_bytes = read_process_rss_bytes();
  return rep;
}

ingine::model::AdmissionEstimate DeepSeekHostBackend::admission_estimate(int max_ctx,
                                                                       int max_batch) const {
  auto est = make_deepseek_admission_estimate(pack_, profile_, max_ctx, max_batch);
  if (est.fits_current_budget && max_batch > 1 &&
      (!capabilities_.supports_continuous_batching ||
       max_batch > capabilities_.max_supported_batch)) {
    est.fits_current_budget = false;
    est.reason = "requested max_batch exceeds supported backend max_supported_batch (" +
                 std::to_string(capabilities_.max_supported_batch) + ")";
  }
  return est;
}

ingine::ngram::NGramCapabilities DeepSeekHostBackend::ngram_capabilities() const {
  ingine::ngram::NGramCapabilities caps{};
  const bool has_engram = !pack_.config.engram_layer_ids.empty() && pack_.config.engram_head_dim > 0;
  caps.has_native_engram_table = has_engram;
  caps.supports_plovl01_overlay = has_engram;
  caps.supports_external_ngram_draft = false;
  caps.supports_verified_ledger = true;
  caps.supports_token_logprobs = true;
  if (has_engram) {
    caps.native_max_ngram_size = pack_.config.engram_max_ngram_size;
    caps.native_head_dim = pack_.config.engram_head_dim;
    caps.native_table_layers =
        (pack_.config.schema_kind == GgufSchemaKind::SchemaB_Ple)
            ? 1
            : static_cast<int>(pack_.config.engram_layer_ids.size());
    std::uint64_t total_rows = 0;
    for (std::uint64_t n : pack_.config.engram_num_embeddings) total_rows += n;
    caps.native_table_rows = total_rows;
  }
  return caps;
}

ingine::ngram::NGramTelemetry DeepSeekHostBackend::ngram_telemetry() const {
  const auto caps = ngram_capabilities();
  const auto res = ingine::ngram::resolve_ngram_policy(options_.ngram_policy, options_.ngram_kind, caps,
                                                       !options_.ple_overlay_path.empty());
  ingine::ngram::NGramTelemetry tel{};
  tel.active_kind = res.active_kind;
  tel.effective_policy = res.effective_policy;
  tel.human_override = res.human_override;
  tel.base_table_edits = 0;
  return tel;
}

}  // namespace ingine::model::deepseek
