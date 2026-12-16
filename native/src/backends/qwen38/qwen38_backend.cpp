#include "backends/qwen38/qwen38_backend.h"

#include <algorithm>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ingine::backends::qwen38 {

namespace {

void validate_qwen38_profile_selection(const ingine::model::BackendCapabilities& caps, std::string_view kv_cache_mode,
                                       std::string_view gear) {
  if (std::find(caps.supported_kv_cache_modes.begin(), caps.supported_kv_cache_modes.end(), kv_cache_mode) ==
      caps.supported_kv_cache_modes.end()) {
    throw std::invalid_argument("qwen38-dense unsupported kv_cache_mode: " + std::string(kv_cache_mode));
  }
  if (std::find(caps.supported_gears.begin(), caps.supported_gears.end(), gear) == caps.supported_gears.end()) {
    throw std::invalid_argument("qwen38-dense unsupported gear: " + std::string(gear));
  }
}

}  // namespace

bool qwen38_should_enable_thermal(const Qwen38Config& config, const ingine::model::RuntimeOptions& options) noexcept {
  if (options.strict_dense) return false;
  if (options.kv_q4 || options.elastic_vram_max_tokens > 0 || options.elastic_vram_target_tokens > 0 ||
      options.kv_vram_mb > 0 || options.elastic_ram_q4_cap_gib > 0.0) {
    return true;
  }
  // Auto-enable Thermal KV on production checkpoints (max_position_embeddings >= 32K) whenever requested
  // logical context exceeds native dense window (e.g. --max-ctx 589824 or 5242880).
  if (config.max_position_embeddings >= 32768 && options.max_ctx > config.max_position_embeddings) return true;
  return false;
}

ingine::model::BackendCapabilities qwen38_dense_capabilities(const Qwen38Config& config, int max_supported_batch) {
  ingine::model::BackendCapabilities caps;
  caps.family = ingine::model::ModelFamily::Qwen3_5;
  caps.backend_name = "qwen38-dense";
  caps.architecture = config.architectures.empty() ? "Qwen3_5ForConditionalGeneration" : config.architectures.front();
  caps.supports_text = true;
  caps.supports_images = false;
  caps.supports_audio = false;
  caps.supports_speculation = false;
  caps.supports_ngram_draft = true;
  caps.supports_continuous_batching = (max_supported_batch > 1);
  caps.max_supported_batch = std::max(1, max_supported_batch);
  caps.supports_prefix_cache = true;
  caps.supports_host_park = true;
  caps.supports_weight_parking = false;
  caps.supports_tiered_residency = true;
  caps.supports_disk_checkpoint = false;
  caps.supports_persona_hooks = false;
  caps.supports_ablation = false;
  caps.supports_logit_capture = true;
  caps.supports_mtp = false;
  caps.supported_gears = {"dense"};
  caps.supported_kv_cache_modes = {"dense_bf16", "dense_fp8", "thermal_q4"};
  if (config.weight_precision == Qwen38WeightPrecision::MixedFp8Nvfp4) {
    caps.supported_quant_layouts = {"mixed_fp8_nvfp4_w4a16"};
  } else {
    caps.supported_quant_layouts = {"bf16"};
  }
  if (config.vocab_size > 248057) {
    caps.media_token_ids = {248053, 248054, 248055, 248056, 248057};
  }
  caps.vocab_size = config.vocab_size;
  caps.max_position_embeddings = config.max_position_embeddings;
  return caps;
}

ingine::model::BackendStateIdentity make_qwen38_state_identity(const Qwen38Manifest& manifest,
                                                              const ingine::model::RuntimeOptions& options,
                                                              std::string_view kv_cache_mode, std::string_view gear,
                                                              std::string_view cache_namespace) {
  validate_qwen38_runtime_options(manifest.config, options);
  const auto caps = qwen38_dense_capabilities(manifest.config, options.max_batch);
  const std::string eff_kv_mode =
      (options.kv_fp8 && kv_cache_mode == "dense_bf16") ? std::string("dense_fp8") : std::string(kv_cache_mode);
  validate_qwen38_profile_selection(caps, eff_kv_mode, gear);
  if ((eff_kv_mode == "dense_fp8" || options.kv_fp8) && !options.qsa_sidecar.empty()) {
    throw std::invalid_argument("qwen38-dense --kv-fp8 cannot yet be combined with --qsa-sidecar");
  }

  const auto live_cfg_fp = qwen38_config_fingerprint(manifest.config);
  const std::string live_cfg_hex = qwen38_config_fingerprint_hex(manifest.config);
  const bool is_thermal = (eff_kv_mode == "thermal_q4");
  const bool is_kv_fp8 = options.kv_fp8 || (eff_kv_mode == "dense_fp8");

  ingine::model::BackendStateIdentity id;
  id.family = ingine::model::ModelFamily::Qwen3_5;
  id.backend_name = "qwen38-dense";
  id.checkpoint = manifest.checkpoint;
  if (manifest.parsed_config_fingerprint != live_cfg_fp) {
    id.checkpoint.verification_level = ingine::model::VerificationLevel::Unverified;
    id.checkpoint.shard_digests_verified = false;
  }
  id.state_layout_id = is_thermal ? (is_kv_fp8 ? "qwen3_5_gdn_thermal_q4_kvfp8_v2" : "qwen3_5_gdn_thermal_q4_v2")
                                  : (is_kv_fp8 ? "qwen3_5_gdn_kv_fp8_v1" : "qwen3_5_gdn_kv_v1");
  id.act_dtype = ingine::model::ActivationDtype::Bf16;
  const std::string kv_abi = is_thermal ? (is_kv_fp8 ? "kv=thermal_q4_h256_actfp8" : "kv=thermal_q4_h256")
                                        : (is_kv_fp8 ? "kv=fp8_e4m3" : "kv=bf16");
  id.numeric_abi = (manifest.config.weight_precision == Qwen38WeightPrecision::MixedFp8Nvfp4
                        ? "act=bf16;attn=fp8_e4m3_cal;mlp=nvfp4_w4a16;gdn=f32;"
                        : "act=bf16;attn=bf16;mlp=bf16;gdn=f32;") +
                   kv_abi;
  id.weight_precision = to_string(manifest.config.weight_precision);
  id.kv_format = is_thermal ? (is_kv_fp8 ? "gdn_f32_conv_f32_thermal_q4_h256_kv_fp8" : "gdn_f32_conv_f32_thermal_q4_h256")
                            : (is_kv_fp8 ? "gdn_f32_conv_bf16_kv_fp8" : "gdn_f32_conv_bf16_kv_bf16");
  id.kv_cache_mode = eff_kv_mode;
  id.gear = std::string(gear);
  id.max_ctx = options.max_ctx;
  id.prefill_chunk = options.prefill_chunk;
  id.spec_enabled = false;
  id.mtp_enabled = false;
  id.media_enabled = false;
  id.persona_key = 0;
  id.persona_fingerprint = "";
  id.cache_namespace = std::string(cache_namespace);
  id.family_state_fingerprint = "gdn" + std::to_string(manifest.config.num_linear_layers) + "_full" +
                                std::to_string(manifest.config.num_full_layers) + "_conv" +
                                std::to_string(manifest.config.linear_conv_kernel_dim) + "_rope" +
                                std::to_string(manifest.config.rotary_dim) + "_v1_cfg_" + live_cfg_hex;
  return id;
}

ingine::model::WorkerProfile make_qwen38_worker_profile(const Qwen38Manifest& manifest,
                                                        const ingine::model::RuntimeOptions& options,
                                                        std::string_view kv_cache_mode, std::string_view gear) {
  validate_qwen38_runtime_options(manifest.config, options);
  const std::string eff_kv_mode =
      (options.kv_fp8 && kv_cache_mode == "dense_bf16") ? std::string("dense_fp8") : std::string(kv_cache_mode);
  if ((eff_kv_mode == "dense_fp8" || options.kv_fp8) && !options.qsa_sidecar.empty()) {
    throw std::invalid_argument("qwen38-dense --kv-fp8 cannot yet be combined with --qsa-sidecar");
  }
  ingine::model::WorkerProfile prof;
  prof.family = ingine::model::ModelFamily::Qwen3_5;
  prof.model_id = manifest.checkpoint.model_id;
  prof.gear = std::string(gear);
  prof.kv_cache_mode = eff_kv_mode;
  prof.tokenizer_format = "qwen2_bpe_nfc";
  prof.chat_template_family = "qwen3_5_chatml_xml";
  prof.max_ctx = options.max_ctx;
  prof.max_batch = options.max_batch;
  prof.capabilities = qwen38_dense_capabilities(manifest.config, options.max_batch);
  validate_qwen38_profile_selection(prof.capabilities, eff_kv_mode, gear);
  if (!manifest.media_token_ids.empty()) {
    prof.capabilities.media_token_ids.insert(prof.capabilities.media_token_ids.end(),
                                             manifest.media_token_ids.begin(), manifest.media_token_ids.end());
    std::sort(prof.capabilities.media_token_ids.begin(), prof.capabilities.media_token_ids.end());
    prof.capabilities.media_token_ids.erase(
        std::unique(prof.capabilities.media_token_ids.begin(), prof.capabilities.media_token_ids.end()),
        prof.capabilities.media_token_ids.end());
  }
  prof.state_identity = make_qwen38_state_identity(manifest, options, eff_kv_mode, gear);
  return prof;
}

void validate_qwen38_runtime_options(const Qwen38Config& config, const ingine::model::RuntimeOptions& options) {
  auto caps = qwen38_dense_capabilities(config, kQwen38MaxSupportedBatch);
  const bool thermal = qwen38_should_enable_thermal(config, options);
  if (thermal) {
    if (options.max_ctx > kQwen38ThermalMaxCtx) {
      throw std::invalid_argument("qwen38-dense Thermal KV max_ctx " + std::to_string(options.max_ctx) +
                                  " exceeds ceiling " + std::to_string(kQwen38ThermalMaxCtx));
    }
    caps.max_position_embeddings = std::max(caps.max_position_embeddings, kQwen38ThermalMaxCtx);
  }
  ingine::model::validate_runtime_options_against_capabilities(caps, options);

  if (config.weight_precision == Qwen38WeightPrecision::MixedFp8Nvfp4 && !options.dense_fp8) {
    throw std::invalid_argument("qwen38-dense MixedFp8Nvfp4 requires dense_fp8=true (attention uses calibrated FP8)");
  }
  if (config.weight_precision == Qwen38WeightPrecision::Bf16 && options.dense_fp8) {
    throw std::invalid_argument("qwen38-dense BF16 checkpoint rejects dense_fp8=true (effective numeric ABI mismatch)");
  }
  if (options.loop_passes_explicit || options.loop_passes != 3) {
    throw std::invalid_argument("qwen38-dense is a non-looped dense architecture and does not support --loop-passes");
  }
  if (options.kv_cache_mode != ingine::model::KvCacheMode::PerPass) {
    throw std::invalid_argument("qwen38-dense does not support kv_cache_mode '" +
                                std::string(ingine::model::to_string(options.kv_cache_mode)) +
                                "' (only per_pass is supported)");
  }
  if (options.strict_dense && (options.kv_q4 || options.elastic_vram_max_tokens > 0 ||
                               options.elastic_vram_target_tokens > 0 || options.kv_vram_mb > 0 ||
                               options.elastic_ram_q4_cap_gib > 0.0)) {
    throw std::invalid_argument("qwen38-dense --strict-dense cannot be combined with --kv-q4 / Thermal KV options");
  }
  if (!options.elastic_nvme_spill_file.empty()) {
    throw std::invalid_argument("qwen38-dense does not yet support --nvme-spill-file");
  }
  if (options.kv_fp4v) {
    throw std::invalid_argument("qwen38-dense does not yet support kv_fp4v");
  }
  if (options.kv_fp8 && !options.qsa_sidecar.empty()) {
    throw std::invalid_argument("qwen38-dense does not yet support combining --kv-fp8 with --qsa-sidecar");
  }
  if (options.kv_paged && options.kv_vram_mb <= 0) {
    throw std::invalid_argument("qwen38-dense requires contiguous or Thermal KV slots (kv_paged unsupported)");
  }
  if (!options.kv_swap_dir.empty()) {
    throw std::invalid_argument("qwen38-dense does not support legacy kv_swap_dir");
  }
  if (options.kv_vram_mb < 0) {
    throw std::invalid_argument("qwen38-dense kv_vram_mb must be >= 0");
  }
  if (options.offload_vram_mb != 0) {
    throw std::invalid_argument("qwen38-dense does not support Inkling MoE offload_vram_mb");
  }
  if (options.park_mb < -1) {
    throw std::invalid_argument("qwen38-dense park_mb must be >= -1");
  }
  if (options.park_host_mb < 0) {
    throw std::invalid_argument("qwen38-dense park_host_mb must be >= 0");
  }
  if (options.elastic_vram_max_tokens < 0 || options.elastic_vram_target_tokens < 0) {
    throw std::invalid_argument("qwen38-dense elastic_vram_max_tokens/target_tokens must be >= 0");
  }
  if (options.elastic_vram_max_tokens > 0 && options.elastic_vram_target_tokens > 0 &&
      options.elastic_vram_target_tokens >= options.elastic_vram_max_tokens) {
    throw std::invalid_argument("qwen38-dense elastic_vram_target_tokens must be < elastic_vram_max_tokens");
  }
  if (options.max_kv_tokens != 0) {
    throw std::invalid_argument("qwen38-dense does not support shared paged pool max_kv_tokens");
  }
  if (!options.expert_ranking.empty() || !options.dump_router_stats.empty()) {
    throw std::invalid_argument("qwen38-dense has no MoE router/expert ranking hooks");
  }
  if (!options.refusal_map.empty()) {
    throw std::invalid_argument("qwen38-dense does not support refusal_map hooks");
  }
  if (!options.dflash2_dir.empty()) {
    throw std::invalid_argument("qwen38-dense DFlash2 speculative decoding is gated behind a separate optional flag");
  }
  if (options.loopcd_mode != ingine::model::LoopCdMode::Off) {
    throw std::invalid_argument("qwen38-dense is a non-looped dense architecture and does not support --loopcd");
  }
  if (options.loop_bf16) {
    throw std::invalid_argument("qwen38-dense is a non-looped dense architecture and does not support --loop-bf16");
  }
  if (options.attn_requant != ingine::model::AttnRequantMode::Off) {
    throw std::invalid_argument("qwen38-dense does not support --attn-requant");
  }
  if (options.expert_swaps != 0) {
    throw std::invalid_argument("qwen38-dense has no MoE experts and does not support --expert-swaps");
  }
  if (options.qsa_top_k < 0) {
    throw std::invalid_argument("qwen38-dense --qsa-top-k must be >= 0");
  }
  if (options.qsa_block_size < 0) {
    throw std::invalid_argument("qwen38-dense --qsa-block-size must be >= 0");
  }
  if (options.qsa_sink_tokens < 0) {
    throw std::invalid_argument("qwen38-dense --qsa-sink must be >= 0");
  }
  if (options.qsa_local_tokens < 0) {
    throw std::invalid_argument("qwen38-dense --qsa-local must be >= 0");
  }
  if (!options.qsa_widen_schedule.empty()) {
    (void)ingine::QsaWidenSchedule::parse(options.qsa_widen_schedule);
  }
}

Qwen38RuntimeDispatchPlan resolve_qwen38_runtime_options(const ingine::model::RuntimeOptions& options,
                                                         bool allow_unpinned) {
  if (options.loopcd_mode != ingine::model::LoopCdMode::Off) {
    throw std::invalid_argument("qwen38-dense is a non-looped dense architecture and does not support --loopcd");
  }
  if (options.model_dir.empty()) {
    throw std::invalid_argument("qwen38-dense dispatch requires a non-empty model_dir");
  }
  const Qwen38Config config = Qwen38Config::load(options.model_dir / "config.json");
  ingine::model::RuntimeOptions normalized = options;
  if (config.weight_precision == Qwen38WeightPrecision::MixedFp8Nvfp4) {
    normalized.dense_fp8 = true;
  }
  validate_qwen38_runtime_options(config, normalized);

  Qwen38RuntimeDispatchPlan plan;
  plan.normalized_options = normalized;
  plan.max_ctx = normalized.max_ctx;
  plan.prefill_chunk = normalized.prefill_chunk;
  plan.max_batch = normalized.max_batch;
  plan.verify_pins = !allow_unpinned;
  plan.use_calibrated_fp8 = (config.weight_precision == Qwen38WeightPrecision::MixedFp8Nvfp4);
  plan.prefix_cache = normalized.prefix_cache;
  plan.park_mb = normalized.park_mb;
  plan.park_host_mb = normalized.park_host_mb;
  plan.kv_fp8 = normalized.kv_fp8;
  plan.thermal_enabled = qwen38_should_enable_thermal(config, normalized);
  const bool explicit_thermal_window = normalized.kv_q4 || normalized.elastic_vram_max_tokens > 0 ||
                                       normalized.elastic_vram_target_tokens > 0 || normalized.kv_vram_mb > 0;
  plan.auto_size_dense_window = plan.thermal_enabled && !explicit_thermal_window;
  plan.kv_cache_mode = plan.thermal_enabled ? "thermal_q4" : (plan.kv_fp8 ? "dense_fp8" : "dense_bf16");
  plan.qsa_sidecar = normalized.qsa_sidecar;
  plan.qsa_top_k = normalized.qsa_top_k;
  plan.qsa_block_size = normalized.qsa_block_size;
  plan.qsa_sink_tokens = normalized.qsa_sink_tokens;
  plan.qsa_local_tokens = normalized.qsa_local_tokens;
  plan.qsa_widen_schedule = normalized.qsa_widen_schedule;
  plan.ngram_draft = normalized.ngram_draft;

  if (const char* env_tc = std::getenv("INGINE_QWEN38_TC_PREFILL"); env_tc && env_tc[0] == '0') {
    plan.use_tc_prefill = false;
  }
  if (const char* env_sm120 = std::getenv("INGINE_QWEN38_TC_SM120"); env_sm120 && env_sm120[0] == '0') {
    plan.allow_tc_sm120 = false;
  }

  if (plan.thermal_enabled) {
    int vram_max = normalized.elastic_vram_max_tokens;
    if (vram_max <= 0 && normalized.kv_vram_mb > 0) {
      const std::uint64_t kv_elem_bytes = normalized.kv_fp8 ? 1ull : 2ull;
      const std::uint64_t bytes_per_tok =
          static_cast<std::uint64_t>(std::max(1, config.num_full_layers)) * 2ull *
          static_cast<std::uint64_t>(std::max(1, config.full_kv_proj_out_dim())) * kv_elem_bytes;
      const std::uint64_t budget_bytes = static_cast<std::uint64_t>(normalized.kv_vram_mb) << 20;
      const std::uint64_t toks = budget_bytes / std::max<std::uint64_t>(1ull, bytes_per_tok);
      const std::uint64_t hi_ctx = static_cast<std::uint64_t>(plan.max_ctx);
      const std::uint64_t lo_ctx = std::min<std::uint64_t>(1024ull, hi_ctx);
      vram_max = static_cast<int>(std::clamp<std::uint64_t>(toks, lo_ctx, hi_ctx));
    }
    if (vram_max <= 0) {
      vram_max = std::min(kQwen38DefaultThermalVramMax, plan.max_ctx);
    }
    vram_max = std::min(vram_max, plan.max_ctx);

    int vram_target = normalized.elastic_vram_target_tokens;
    if (vram_target <= 0) {
      vram_target = std::min(kQwen38DefaultThermalVramTarget, std::max(64, (vram_max * 2) / 3));
    }
    if (vram_target >= vram_max && vram_max > 64) {
      vram_target = std::max(64, (vram_max * 2) / 3);
    }

    const int headroom = std::max(8192, plan.prefill_chunk + 512);
    plan.thermal_vram_max_tokens = vram_max;
    plan.thermal_vram_target_tokens = vram_target;
    plan.thermal_q_tail_tokens =
        (normalized.elastic_q_tail_tokens > 0) ? normalized.elastic_q_tail_tokens : kQwen38DefaultThermalQTail;
    plan.thermal_host_ram_cap_bytes =
        (normalized.elastic_ram_q4_cap_gib > 0.0)
            ? static_cast<std::uint64_t>(normalized.elastic_ram_q4_cap_gib * double(1ull << 30))
            : (64ull << 30);
    plan.phys_max_ctx = std::min(plan.max_ctx, vram_max + headroom);
    plan.prefill_chunk = std::min(plan.prefill_chunk, std::max(1, plan.phys_max_ctx));
  } else {
    plan.phys_max_ctx = plan.max_ctx;
  }
  return plan;
}

std::size_t find_qwen35_pre_suffix_checkpoint(std::span<const std::int32_t> prompt_ids) noexcept {
  constexpr std::int32_t kImStart = 248045;
  constexpr std::int32_t kImEnd = 248046;
  constexpr std::int32_t kAssistant = 74455;
  constexpr std::int32_t kNewline = 198;
  constexpr std::int32_t kDoubleNewline = 271;
  constexpr std::int32_t kThink = 248068;
  constexpr std::int32_t kEndThink = 248069;

  auto match_tail = [&](std::initializer_list<std::int32_t> suffix) -> std::size_t {
    const std::size_t slen = suffix.size();
    if (prompt_ids.size() <= slen) return 0;
    const std::size_t start = prompt_ids.size() - slen;
    std::size_t idx = start;
    for (std::int32_t expected : suffix) {
      if (prompt_ids[idx++] != expected) return 0;
    }
    if (start >= 2 && prompt_ids[start - 1] == kNewline && prompt_ids[start - 2] == kImEnd) {
      return start;
    }
    if (start >= 1 && prompt_ids[start - 1] == kImEnd) {
      return start;
    }
    return 0;
  };

  if (const std::size_t p =
          match_tail({kImStart, kAssistant, kNewline, kThink, kDoubleNewline, kEndThink, kDoubleNewline});
      p > 0) {
    return p;
  }
  if (const std::size_t p = match_tail({kImStart, kAssistant, kNewline, kThink, kNewline}); p > 0) {
    return p;
  }
  if (const std::size_t p = match_tail({kImStart, kAssistant, kNewline, kThink}); p > 0) {
    return p;
  }
  if (const std::size_t p = match_tail({kImStart, kAssistant, kNewline}); p > 0) {
    return p;
  }
  return 0;
}

}  // namespace ingine::backends::qwen38
