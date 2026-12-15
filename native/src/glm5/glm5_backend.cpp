#include "glm5/glm5_backend.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {
namespace {

bool contains_mode(const std::vector<std::string>& allowed, std::string_view value) noexcept {
  return std::find(allowed.begin(), allowed.end(), value) != allowed.end();
}

bool is_lower_hex_64(std::string_view s) noexcept {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool is_zero_sha256(const std::array<std::uint8_t, 32>& d) noexcept {
  return !is_nonzero_sha256(d);
}

std::string expected_model_id_for_config(const Glm5Config& cfg) {
  return !cfg.model_name.empty() ? cfg.model_name : std::string("glm5-next");
}

Glm5KvFormat kv_format_for_mode(std::string_view kv_cache_mode) {
  if (kv_cache_mode == "kda_f32_dsa_bf16") return Glm5KvFormat::BF16;
  if (kv_cache_mode == "kda_f32_dsa_fp16") return Glm5KvFormat::FP16;
  if (kv_cache_mode == "kda_f32_dsa_fp8_e4m3") return Glm5KvFormat::FP8_E4M3;
  if (kv_cache_mode == "kda_f32_dsa_thermal_q4") return Glm5KvFormat::Q4_0;
  throw std::invalid_argument("glm5-flash unsupported kv_cache_mode: '" + std::string(kv_cache_mode) + "'");
}

ingine::model::ActivationDtype map_act_dtype(Glm5ActDtype dt) {
  switch (dt) {
    case Glm5ActDtype::BF16: return ingine::model::ActivationDtype::Bf16;
    case Glm5ActDtype::FP16: return ingine::model::ActivationDtype::Fp16;
    case Glm5ActDtype::FP32: return ingine::model::ActivationDtype::Fp32;
    default: throw std::invalid_argument("glm5-flash: unspecified Glm5ActDtype");
  }
}

void validate_kv_mode_consistency(Glm5KvFormat kv_format, std::string_view kv_cache_mode) {
  if (kv_cache_mode == "kda_f32_dsa_bf16" && kv_format == Glm5KvFormat::BF16) return;
  if (kv_cache_mode == "kda_f32_dsa_fp16" && kv_format == Glm5KvFormat::FP16) return;
  if (kv_cache_mode == "kda_f32_dsa_fp8_e4m3" && kv_format == Glm5KvFormat::FP8_E4M3) return;
  if (kv_cache_mode == "kda_f32_dsa_thermal_q4" && kv_format == Glm5KvFormat::Q4_0) return;
  throw std::invalid_argument("glm5-flash: kv_cache_mode '" + std::string(kv_cache_mode) +
                              "' disagrees with kv_format '" + to_string(kv_format) + "'");
}

void validate_profile_selection(const ingine::model::BackendCapabilities& caps, Glm5KvFormat kv_format,
                                std::string_view kv_cache_mode, std::string_view gear, bool mtp_enabled,
                                std::uint64_t persona_key, std::string_view persona_fingerprint) {
  if (!contains_mode(caps.supported_kv_cache_modes, kv_cache_mode)) {
    throw std::invalid_argument("glm5-flash unsupported kv_cache_mode: '" + std::string(kv_cache_mode) + "'");
  }
  if (!contains_mode(caps.supported_gears, gear)) {
    throw std::invalid_argument("glm5-flash unsupported gear: '" + std::string(gear) + "'");
  }
  if (mtp_enabled && !caps.supports_mtp) {
    throw std::invalid_argument("glm5-flash Phase 1 does not support MTP");
  }
  if ((persona_key != 0 || !persona_fingerprint.empty()) && !caps.supports_persona_hooks) {
    throw std::invalid_argument("glm5-flash Phase 1 does not support persona hooks");
  }
  validate_kv_mode_consistency(kv_format, kv_cache_mode);
}

void validate_runtime_options_kv_mode(std::string_view kv_cache_mode, const ingine::model::RuntimeOptions& options,
                                      bool enable_phase2_tier_and_park) {
  if (kv_cache_mode == "kda_f32_dsa_thermal_q4") {
    if (!enable_phase2_tier_and_park) {
      throw std::invalid_argument("glm5-flash Phase 1 does not support kda_f32_dsa_thermal_q4");
    }
    const bool thermal_req = options.kv_q4 || options.elastic_vram_max_tokens > 0 ||
                             options.elastic_vram_target_tokens > 0 || options.elastic_ram_q4_cap_gib > 0;
    if (!thermal_req || options.strict_dense) {
      throw std::invalid_argument(
          "glm5-flash: profile kv_cache_mode 'kda_f32_dsa_thermal_q4' requires Thermal KV options and strict_dense=false");
    }
    return;
  }
  if (kv_cache_mode == "kda_f32_dsa_fp8_e4m3") {
    if (!options.kv_fp8 || options.kv_q4) {
      throw std::invalid_argument(
          "glm5-flash: profile kv_cache_mode 'kda_f32_dsa_fp8_e4m3' requires kv_fp8=true and kv_q4=false");
    }
    return;
  }
  if (kv_cache_mode == "kda_f32_dsa_bf16" || kv_cache_mode == "kda_f32_dsa_fp16") {
    if (options.kv_fp8 || options.kv_q4) {
      throw std::invalid_argument("glm5-flash: profile kv_cache_mode '" + std::string(kv_cache_mode) +
                                  "' requires kv_fp8=false and kv_q4=false");
    }
    return;
  }
  throw std::invalid_argument("glm5-flash unsupported profile kv_cache_mode: '" + std::string(kv_cache_mode) + "'");
}

constexpr std::string_view kGlm5TokenizerFormat = "chatglm4_bpe_ignore_merges";
constexpr std::string_view kGlm5ChatTemplateFamily = "glm5_xml_tool_call";

void validate_capabilities_match(const ingine::model::BackendCapabilities& actual,
                                 const ingine::model::BackendCapabilities& expected) {
  if (actual.family != expected.family || actual.backend_name != expected.backend_name ||
      actual.architecture != expected.architecture || actual.supports_text != expected.supports_text ||
      actual.supports_images != expected.supports_images ||
      actual.supports_speculation != expected.supports_speculation ||
      actual.supports_ngram_draft != expected.supports_ngram_draft ||
      actual.supports_continuous_batching != expected.supports_continuous_batching ||
      actual.max_supported_batch != expected.max_supported_batch ||
      actual.supports_prefix_cache != expected.supports_prefix_cache ||
      actual.supports_host_park != expected.supports_host_park ||
      actual.supports_weight_parking != expected.supports_weight_parking ||
      actual.supports_tiered_residency != expected.supports_tiered_residency ||
      actual.supports_disk_checkpoint != expected.supports_disk_checkpoint ||
      actual.supports_persona_hooks != expected.supports_persona_hooks ||
      actual.supports_ablation != expected.supports_ablation ||
      actual.supports_logit_capture != expected.supports_logit_capture ||
      actual.supports_mtp != expected.supports_mtp || actual.supported_gears != expected.supported_gears ||
      actual.supported_kv_cache_modes != expected.supported_kv_cache_modes ||
      actual.supported_quant_layouts != expected.supported_quant_layouts ||
      actual.media_token_ids != expected.media_token_ids ||
      actual.vocab_size != expected.vocab_size ||
      actual.max_position_embeddings != expected.max_position_embeddings) {
    throw std::invalid_argument("glm5-flash: WorkerProfile capabilities disagree with Phase 1 backend contract");
  }
}

}  // namespace

bool glm5_should_enable_thermal(const Glm5Config& /*cfg*/, const ingine::model::RuntimeOptions& options) noexcept {
  if (options.strict_dense) return false;
  return options.kv_q4 || options.elastic_vram_max_tokens > 0 || options.elastic_vram_target_tokens > 0 ||
         options.elastic_ram_q4_cap_gib > 0;
}

std::string glm5_resolve_kv_cache_mode(const Glm5Config& cfg, const ingine::model::RuntimeOptions& options,
                                       bool enable_phase2_tier_and_park) {
  if (enable_phase2_tier_and_park && glm5_should_enable_thermal(cfg, options)) {
    return "kda_f32_dsa_thermal_q4";
  }
  if (options.kv_fp8) {
    return "kda_f32_dsa_fp8_e4m3";
  }
  return "kda_f32_dsa_bf16";
}

ingine::model::BackendCapabilities glm5_flash_capabilities(const Glm5Config& cfg, int max_supported_batch,
                                                           bool enable_phase2_tier_and_park) {
  cfg.validate();
  if (!enable_phase2_tier_and_park && max_supported_batch != 1) {
    throw std::invalid_argument(
        "glm5_flash_capabilities: glm5-flash Phase 1 supports max_supported_batch == 1 only");
  }
  if (max_supported_batch < 1 || max_supported_batch > kGlm5MaxSupportedBatch) {
    throw std::invalid_argument(
        "glm5_flash_capabilities: max_supported_batch must be in [1, 32]");
  }
  ingine::model::BackendCapabilities caps;
  caps.family = ingine::model::ModelFamily::GlmFlash;
  caps.backend_name = "glm5-flash";
  caps.architecture = "Glm5NextForConditionalGeneration";
  caps.supports_text = true;
  caps.supports_images = false;
  caps.supports_speculation = false;
  caps.supports_ngram_draft = true;
  caps.supports_continuous_batching = enable_phase2_tier_and_park && (max_supported_batch > 1);
  caps.max_supported_batch = max_supported_batch;
  caps.supports_prefix_cache = true;
  caps.supports_host_park = enable_phase2_tier_and_park;
  caps.supports_weight_parking = enable_phase2_tier_and_park;
  caps.supports_tiered_residency = enable_phase2_tier_and_park;
  caps.supports_disk_checkpoint = false;
  caps.supports_persona_hooks = false;
  caps.supports_ablation = false;
  caps.supports_logit_capture = true;
  caps.supports_mtp = false;
  caps.supported_gears = {"dense"};
  caps.supported_kv_cache_modes = {"kda_f32_dsa_bf16", "kda_f32_dsa_fp16", "kda_f32_dsa_fp8_e4m3"};
  if (enable_phase2_tier_and_park) {
    caps.supported_gears.push_back("elastic");
    caps.supported_kv_cache_modes.push_back("kda_f32_dsa_thermal_q4");
  }
  if (cfg.source_format == "gguf") {
    caps.supported_quant_layouts = {"gguf_iq_q"};
  } else {
    caps.supported_quant_layouts = {"fp8_e4m3", "nvfp4_w4a16", "mxfp8"};
  }
  caps.vocab_size = cfg.vocab_size;
  caps.max_position_embeddings = cfg.max_position_embeddings;
  return caps;
}

void validate_glm5_runtime_options(const Glm5Config& cfg, const ingine::model::RuntimeOptions& options,
                                   bool enable_phase2_tier_and_park) {
  const int cap_batch = enable_phase2_tier_and_park ? kGlm5MaxSupportedBatch : 1;
  const auto caps = glm5_flash_capabilities(cfg, cap_batch, enable_phase2_tier_and_park);
  ingine::model::validate_runtime_options_against_capabilities(caps, options);

  if (!enable_phase2_tier_and_park && options.kv_q4) {
    throw std::invalid_argument("glm5-flash Phase 1 does not support kv_q4");
  }
  if (options.strict_dense && (options.kv_q4 || options.elastic_vram_max_tokens > 0 ||
                               options.elastic_vram_target_tokens > 0 || options.elastic_ram_q4_cap_gib > 0)) {
    throw std::invalid_argument("glm5-flash: --strict-dense cannot be combined with --kv-q4 / Thermal KV options");
  }
  if (options.elastic_vram_max_tokens < 0 || options.elastic_vram_target_tokens < 0 ||
      options.elastic_ram_q4_cap_gib < 0) {
    throw std::invalid_argument("glm5-flash: Thermal KV token/RAM budgets must be non-negative");
  }
  if (options.elastic_vram_max_tokens > 0 && options.elastic_vram_target_tokens >= options.elastic_vram_max_tokens) {
    throw std::invalid_argument("glm5-flash: --vram-target-tokens must be < --vram-max-tokens");
  }
  if (!options.elastic_nvme_spill_file.empty()) {
    throw std::invalid_argument("glm5-flash does not yet support --nvme-spill-file");
  }
  if (options.kv_paged || options.kv_vram_mb != 0 || !options.kv_swap_dir.empty()) {
    throw std::invalid_argument("glm5-flash Phase 1 does not support paged/tiered KV swap options");
  }
  if (options.kv_ckpt_every != 0) {
    throw std::invalid_argument("glm5-flash: disk KV checkpoints are not supported");
  }
  if (!enable_phase2_tier_and_park && options.offload_vram_mb != 0) {
    throw std::invalid_argument("glm5-flash Phase 1 does not support offload_vram_mb");
  }
  if (!enable_phase2_tier_and_park && options.park_mb > 0) {
    throw std::invalid_argument("glm5-flash Phase 1 does not support host/VRAM conversation parking");
  }
  if (enable_phase2_tier_and_park && (options.park_mb < -1 || options.park_host_mb < 0)) {
    throw std::invalid_argument("glm5-flash requires --park-mb >= -1 and --park-host-mb >= 0");
  }
  if (options.max_kv_tokens != 0) {
    throw std::invalid_argument("glm5-flash Phase 1 does not support max_kv_tokens");
  }
  if (!options.expert_ranking.empty() || !options.dump_router_stats.empty()) {
    throw std::invalid_argument("glm5-flash Phase 1 does not support MoE router ranking hooks");
  }
  if (!options.refusal_map.empty()) {
    throw std::invalid_argument("glm5-flash does not support refusal_map hooks");
  }
}

void validate_glm5_runtime_options(const Glm5Config& cfg, const ingine::model::WorkerProfile& profile,
                                   const ingine::model::RuntimeOptions& options,
                                   bool enable_phase2_tier_and_park) {
  validate_glm5_runtime_options(cfg, options, enable_phase2_tier_and_park);
  const int expected_batch = enable_phase2_tier_and_park ? profile.max_batch : 1;
  const auto expected_caps = glm5_flash_capabilities(cfg, expected_batch, enable_phase2_tier_and_park);
  if (profile.family != ingine::model::ModelFamily::GlmFlash ||
      profile.capabilities.family != ingine::model::ModelFamily::GlmFlash ||
      (!enable_phase2_tier_and_park && profile.max_batch != 1) ||
      profile.max_batch < 1 || profile.max_batch > kGlm5MaxSupportedBatch) {
    throw std::invalid_argument("glm5-flash: WorkerProfile must declare GlmFlash and valid max_batch");
  }
  if (profile.tokenizer_format != kGlm5TokenizerFormat ||
      profile.chat_template_family != kGlm5ChatTemplateFamily) {
    throw std::invalid_argument(
        "glm5-flash: WorkerProfile tokenizer_format or chat_template_family disagrees with canonical descriptor");
  }
  validate_capabilities_match(profile.capabilities, expected_caps);
  ingine::model::validate_runtime_options_against_capabilities(profile.capabilities, options);

  if (!contains_mode(expected_caps.supported_gears, profile.gear) ||
      !contains_mode(expected_caps.supported_kv_cache_modes, profile.kv_cache_mode)) {
    throw std::invalid_argument("glm5-flash: WorkerProfile selects unsupported gear or kv_cache_mode");
  }

  const auto& sid = profile.state_identity;
  if (!sid.is_reusable_with(sid)) {
    throw std::invalid_argument("glm5-flash: WorkerProfile state_identity is invalid or unverified");
  }
  if (sid.family != ingine::model::ModelFamily::GlmFlash || sid.backend_name != expected_caps.backend_name) {
    throw std::invalid_argument("glm5-flash: WorkerProfile state_identity family/backend mismatch");
  }
  if (sid.spec_enabled || sid.mtp_enabled || sid.media_enabled || !is_zero_sha256(sid.media_sha256)) {
    throw std::invalid_argument("glm5-flash: WorkerProfile state_identity enables unsupported spec/MTP/media");
  }
  if (sid.persona_key != 0 || !sid.persona_fingerprint.empty()) {
    throw std::invalid_argument("glm5-flash: WorkerProfile state_identity enables unsupported persona hooks");
  }
  const std::string expected_layout =
      (profile.kv_cache_mode == "kda_f32_dsa_thermal_q4") ? "glm5_kda_f32_dsa_thermal_q4_v2" : "glm5_kda_f32_dsa_mla_v1";
  if (sid.state_layout_id != expected_layout || sid.rendering_fingerprint != "glm5_chat_v1") {
    throw std::invalid_argument("glm5-flash: WorkerProfile state_identity layout or rendering fingerprint mismatch");
  }
  if (!is_lower_hex_64(sid.family_state_fingerprint)) {
    throw std::invalid_argument("glm5-flash: WorkerProfile state_identity lacks 64-hex family_state_fingerprint");
  }
  const Glm5KvFormat expected_kv_fmt = kv_format_for_mode(profile.kv_cache_mode);
  if (sid.gear != profile.gear || sid.kv_cache_mode != profile.kv_cache_mode || sid.max_ctx != profile.max_ctx ||
      sid.kv_format != to_string(expected_kv_fmt)) {
    throw std::invalid_argument("glm5-flash: WorkerProfile disagrees with its own state_identity");
  }

  const auto expected_ckpt_fmt = (cfg.source_format == "gguf") ? ingine::model::CheckpointFormat::Gguf
                                                               : ingine::model::CheckpointFormat::Safetensors;
  const std::string expected_schema =
      "glm5-next-e" + std::to_string(cfg.n_expert) + "-l" + std::to_string(cfg.n_layers);
  const std::string expected_model_id = expected_model_id_for_config(cfg);
  const std::string expected_weight_prec = (cfg.source_format == "gguf") ? "gguf_quant" : "safetensors_mixed";
  if (sid.checkpoint.format != expected_ckpt_fmt || sid.checkpoint.schema_variant != expected_schema ||
      profile.model_id != expected_model_id || sid.checkpoint.model_id != expected_model_id ||
      sid.weight_precision != expected_weight_prec) {
    throw std::invalid_argument("glm5-flash: WorkerProfile state_identity disagrees with effective model metadata");
  }
  if (sid.checkpoint.config_sha256 != cfg.effective_config_sha256()) {
    throw std::invalid_argument("glm5-flash: effective Glm5Config digest disagrees with WorkerProfile state_identity");
  }
  if (sid.checkpoint.weight_manifest_sha256 != cfg.layer_schedule_sha256()) {
    throw std::invalid_argument(
        "glm5-flash: effective Glm5Config layer_schedule_sha256 disagrees with WorkerProfile state_identity");
  }

  if (options.max_batch != profile.max_batch) {
    throw std::invalid_argument("glm5-flash: options.max_batch disagrees with profile.max_batch");
  }
  if (options.max_ctx != sid.max_ctx) {
    throw std::invalid_argument("glm5-flash: options.max_ctx disagrees with frozen state_identity.max_ctx");
  }
  if (options.prefill_chunk != sid.prefill_chunk) {
    throw std::invalid_argument(
        "glm5-flash: options.prefill_chunk disagrees with frozen state_identity.prefill_chunk");
  }
  validate_runtime_options_kv_mode(profile.kv_cache_mode, options, enable_phase2_tier_and_park);
}

ingine::model::BackendStateIdentity make_glm5_backend_state_identity(
    const Glm5Config& cfg, const Glm5VerifiedCheckpoint& checkpoint, const Glm5CacheProfile& profile,
    std::string_view kv_cache_mode, std::string_view gear, bool enable_phase2_tier_and_park) {
  const Glm5CacheIdentity glm5_id = Glm5CacheIdentity::from_config(cfg, checkpoint, profile);
  const auto caps = glm5_flash_capabilities(cfg, 1, enable_phase2_tier_and_park);
  validate_profile_selection(caps, profile.kv_format, kv_cache_mode, gear, profile.mtp_enabled, profile.persona_key,
                             profile.persona_fingerprint);

  ingine::model::BackendStateIdentity id;
  id.family = ingine::model::ModelFamily::GlmFlash;
  id.backend_name = caps.backend_name;
  id.checkpoint.format = (cfg.source_format == "gguf") ? ingine::model::CheckpointFormat::Gguf
                                                       : ingine::model::CheckpointFormat::Safetensors;
  id.checkpoint.verification_level = ingine::model::VerificationLevel::PinnedVerified;
  id.checkpoint.schema_variant =
      "glm5-next-e" + std::to_string(cfg.n_expert) + "-l" + std::to_string(cfg.n_layers);
  id.checkpoint.model_id = expected_model_id_for_config(cfg);
  id.checkpoint.shard_count = checkpoint.shard_count;
  id.checkpoint.shard_set_sha256 = checkpoint.manifest_sha256;
  id.checkpoint.config_sha256 = glm5_id.effective_config_sha256;
  id.checkpoint.weight_manifest_sha256 = glm5_id.layer_schedule_sha256;
  id.checkpoint.weight_manifest_verified = true;
  id.checkpoint.shard_digests_verified = true;

  id.state_layout_id =
      (kv_cache_mode == "kda_f32_dsa_thermal_q4") ? "glm5_kda_f32_dsa_thermal_q4_v2" : "glm5_kda_f32_dsa_mla_v1";
  id.act_dtype = map_act_dtype(profile.act_dtype);
  id.numeric_abi = std::string("act=") + to_string(profile.act_dtype) + ";kv=" + to_string(profile.kv_format) +
                   ";idx=" + to_string(profile.indexer_format) + ";kda=" + to_string(profile.kda_state_dtype) +
                   ";backing=" + to_string(checkpoint.weight_backing) + ";prof=" + profile.runtime_profile;
  id.weight_precision = (cfg.source_format == "gguf") ? "gguf_quant" : "safetensors_mixed";
  id.kv_format = to_string(profile.kv_format);
  id.kv_cache_mode = std::string(kv_cache_mode);
  id.gear = std::string(gear);
  id.max_ctx = glm5_id.max_ctx;
  id.prefill_chunk = glm5_id.prefill_chunk;
  id.spec_enabled = false;
  id.mtp_enabled = glm5_id.mtp_enabled;
  id.media_enabled = false;
  id.persona_key = glm5_id.persona_key;
  id.persona_fingerprint = glm5_id.persona_fingerprint;
  id.cache_namespace = glm5_id.cache_namespace;
  id.rendering_fingerprint = "glm5_chat_v1";
  id.family_state_fingerprint = glm5_id.family_state_fingerprint();
  return id;
}

ingine::model::WorkerProfile make_glm5_worker_profile(
    const Glm5Config& cfg, const Glm5VerifiedCheckpoint& checkpoint, const Glm5CacheProfile& profile,
    std::string_view kv_cache_mode, std::string_view gear, int max_batch,
    bool enable_phase2_tier_and_park) {
  if (!enable_phase2_tier_and_park && max_batch != 1) {
    throw std::invalid_argument(
        "make_glm5_worker_profile: glm5-flash Phase 1 supports max_batch == 1 only");
  }
  if (max_batch < 1 || max_batch > kGlm5MaxSupportedBatch) {
    throw std::invalid_argument(
        "make_glm5_worker_profile: max_batch must be in [1, 32]");
  }
  auto caps = glm5_flash_capabilities(cfg, max_batch, enable_phase2_tier_and_park);
  validate_profile_selection(caps, profile.kv_format, kv_cache_mode, gear, profile.mtp_enabled, profile.persona_key,
                             profile.persona_fingerprint);
  auto state_id =
      make_glm5_backend_state_identity(cfg, checkpoint, profile, kv_cache_mode, gear, enable_phase2_tier_and_park);

  ingine::model::WorkerProfile wp;
  wp.family = ingine::model::ModelFamily::GlmFlash;
  wp.model_id = state_id.checkpoint.model_id;
  wp.gear = std::string(gear);
  wp.kv_cache_mode = std::string(kv_cache_mode);
  wp.tokenizer_format = std::string(kGlm5TokenizerFormat);
  wp.chat_template_family = std::string(kGlm5ChatTemplateFamily);
  wp.max_ctx = state_id.max_ctx;
  wp.max_batch = max_batch;
  wp.capabilities = std::move(caps);
  wp.state_identity = std::move(state_id);
  return wp;
}

ingine::model::WorkerProfile make_glm5_worker_profile_for_runtime(
    const Glm5Config& cfg, const Glm5VerifiedCheckpoint& checkpoint,
    const ingine::model::RuntimeOptions& options, Glm5ActDtype act_dtype, Glm5IndexerFormat indexer_format,
    std::string_view runtime_profile, std::string_view kv_cache_mode, std::string_view gear,
    std::string_view cache_namespace, bool enable_phase2_tier_and_park) {
  validate_glm5_runtime_options(cfg, options, enable_phase2_tier_and_park);
  validate_runtime_options_kv_mode(kv_cache_mode, options, enable_phase2_tier_and_park);

  Glm5CacheProfile prof;
  prof.max_ctx = options.max_ctx;
  prof.prefill_chunk = options.prefill_chunk;
  prof.act_dtype = act_dtype;
  prof.kv_format = kv_format_for_mode(kv_cache_mode);
  prof.indexer_format = indexer_format;
  prof.kda_state_dtype = Glm5KdaStateDtype::FP32;
  prof.runtime_profile = std::string(runtime_profile);
  prof.mtp_enabled = false;
  prof.cache_namespace = std::string(cache_namespace);

  auto wp = make_glm5_worker_profile(cfg, checkpoint, prof, kv_cache_mode, gear, options.max_batch,
                                     enable_phase2_tier_and_park);
  validate_glm5_runtime_options(cfg, wp, options, enable_phase2_tier_and_park);
  return wp;
}

ingine::model::AdmissionEstimate estimate_glm5_admission(
    const Glm5Config& cfg, int max_ctx, int max_batch, std::uint64_t device_budget_bytes) {
  cfg.validate();
  if (max_ctx <= 0 || max_ctx > cfg.max_position_embeddings) {
    throw std::invalid_argument("estimate_glm5_admission: max_ctx out of [1, max_position_embeddings]");
  }
  if (max_batch < 1) {
    throw std::invalid_argument("estimate_glm5_admission: max_batch must be positive");
  }
  const Glm5ResidencyEstimate r = estimate_residency(cfg, max_ctx, 2, 2);
  ingine::model::AdmissionEstimate est;
  est.required_device_bytes = r.total_session_bytes * static_cast<std::uint64_t>(max_batch);
  if (device_budget_bytes > 0) {
    est.fits_current_budget = est.required_device_bytes <= device_budget_bytes;
    est.reason = est.fits_current_budget ? "fits_session_state_budget" : "exceeds_session_state_budget";
  } else {
    est.fits_current_budget = true;
    est.reason = "session_state_only_no_budget_cap";
  }
  return est;
}

Glm5TipOnlySession::Glm5TipOnlySession(const Glm5Config& cfg, const Glm5VerifiedCheckpoint& checkpoint,
                                       const Glm5CacheProfile& profile, std::size_t state_bytes,
                                       const Glm5GgufSet* open_set, std::string_view kv_cache_mode,
                                       std::string_view gear)
    : identity_(make_glm5_backend_state_identity(cfg, checkpoint, profile, kv_cache_mode, gear)),
      weight_backing_(checkpoint.weight_backing),
      state_bytes_(state_bytes),
      open_set_(open_set) {
  if (!is_valid(weight_backing_)) {
    throw std::invalid_argument("Glm5TipOnlySession: explicit Glm5WeightBacking is required");
  }
  if (identity_.checkpoint.verification_level != ingine::model::VerificationLevel::PinnedVerified ||
      identity_.max_ctx <= 0) {
    throw std::invalid_argument("Glm5TipOnlySession: PinnedVerified identity with positive max_ctx is required");
  }
  if (weight_backing_ == Glm5WeightBacking::DiskBackedOpenSet) {
    if (identity_.checkpoint.format != ingine::model::CheckpointFormat::Gguf) {
      throw std::invalid_argument("Glm5TipOnlySession: DiskBackedOpenSet requires a GGUF checkpoint");
    }
    if (open_set_ == nullptr) {
      throw std::invalid_argument("Glm5TipOnlySession: DiskBackedOpenSet requires a live verified Glm5GgufSet");
    }
    if (open_set_->is_mutated() || !open_set_->is_verified()) {
      throw std::invalid_argument("Glm5TipOnlySession: DiskBackedOpenSet Glm5GgufSet must be verified and unmutated");
    }
    if (open_set_->shards().size() != identity_.checkpoint.shard_count) {
      throw std::invalid_argument("Glm5TipOnlySession: open_set shard count disagrees with checkpoint identity");
    }
    if (open_set_->revalidate_verified() != identity_.checkpoint.shard_set_sha256) {
      throw std::invalid_argument("Glm5TipOnlySession: open_set manifest_sha256 disagrees with checkpoint identity");
    }
  } else if (weight_backing_ == Glm5WeightBacking::ImmutableResident) {
    if (open_set_ != nullptr) {
      throw std::invalid_argument("Glm5TipOnlySession: ImmutableResident session must not bind a live Glm5GgufSet");
    }
  }
}

void Glm5TipOnlySession::commit_tokens(std::span<const std::int32_t> tokens) {
  if (committed_tokens_.size() + tokens.size() > static_cast<std::size_t>(identity_.max_ctx)) {
    throw std::invalid_argument("Glm5TipOnlySession: committed token count exceeds max_ctx");
  }
  committed_tokens_.insert(committed_tokens_.end(), tokens.begin(), tokens.end());
}

void Glm5TipOnlySession::reset() { committed_tokens_.clear(); }

std::size_t Glm5TipOnlySession::restorable_prefix_len(std::size_t max_prefix_len) const noexcept {
  const std::size_t tip = committed_tokens_.size();
  if (tip == 0 || max_prefix_len < tip) return 0;
  if (weight_backing_ == Glm5WeightBacking::DiskBackedOpenSet) {
    if (identity_.checkpoint.format != ingine::model::CheckpointFormat::Gguf) return 0;
    if (open_set_ == nullptr || open_set_->is_mutated() || !open_set_->is_verified()) return 0;
    if (open_set_->shards().size() != identity_.checkpoint.shard_count) return 0;
    try {
      if (open_set_->revalidate_verified() != identity_.checkpoint.shard_set_sha256) return 0;
    } catch (...) {
      return 0;
    }
  }
  return tip;
}

bool Glm5TipOnlySession::try_restore_prefix(std::size_t prefix_len) {
  const std::size_t tip = committed_tokens_.size();
  if (prefix_len == 0 || prefix_len != tip) return false;
  return restorable_prefix_len(prefix_len) == prefix_len;
}

}  // namespace ingine::glm5
