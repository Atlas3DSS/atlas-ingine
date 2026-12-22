// First-class Atlas Platonic Manifold-Aware Model Catalog, Suggestion Engine, and
// Zero-Pickle Sidecar Inspector (.bullion / .ngflea / platonic_multiscript_v2 / .kkvz / .w2.xz).
//
// Emits fail-closed Draft 2020-12 `platonic_catalog/v1` JSON (schemas/platonic-catalog.schema.json)
// for ingine-serve (/v1/platonic/catalog & /v1/models capability summary), ingine-wave37-emit CLI,
// Zero-Chrome / Omni UX, and full-weight multi-size x multi-quant factory pack ingestion.
//
// Zero network/API calls, CUDA-free, zero pickle, deterministic, and fail-closed.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace ingine::wave37 {

struct PlatonicSuggestionQuery {
  double vram_gb = 24.0;
  int sm_arch = 89;  // 0 => CPU / unknown; 70=V100, 86=Ampere, 89=Ada, 100=B200, 120=Blackwell
  std::optional<std::string> family_filter;
  bool prefer_multiscript = false;
  std::optional<double> static_model_params_m;  // <25.0 enables optional quotient_v3_optional_lt25m
  bool require_full_weight_only = false;
};

struct PlatonicPackVariant {
  std::string size_tier;   // "nano", "small", "base"
  std::string quant_tier;  // "weyl_a2_3bpw", "balanced_awq_int4_g64", "fp8_e4m3", "bf16_mixed"
  std::string pack_status; // "full_weight_verified", "reference_slice_only", "queued_factory_pack"
  bool default_download_ready = false;
  double estimated_vram_gb = 0.0;
  std::optional<std::int64_t> pack_bytes;
  std::optional<std::string> artifact_sha256;
  bool sha256_verified = false;
  std::string note;
};

struct PlatonicFamilyCatalogEntry {
  std::string family;
  std::string category;  // "llm_backbone", "embedding_encoder", "vision_encoder", "diffusion_vae", "audio_speech"
  std::vector<std::string> supported_sizes;
  std::vector<std::string> supported_quants;
  std::vector<std::string> blocked_quants;
  std::string default_quant;
  std::string default_tokenizer;
  std::vector<std::string> supported_tokenizers;
  std::vector<std::string> supported_sidecars;
  bool supports_ddb_opcode_pop = true;
  std::vector<PlatonicPackVariant> variants;
};

struct PlatonicSuggestionItem {
  std::string family;
  std::string recommended_size;
  std::string recommended_quant;
  std::string recommended_tokenizer;
  std::vector<std::string> recommended_sidecars;
  bool ddb_opcode_pop_enabled = true;
  std::string pack_status;
  std::string belnap;  // "10" if full_weight_verified, "00" if reference_slice_only / queued_factory_pack
  double estimated_vram_gb = 0.0;
  std::string reason;
};

// Canonical first-class Atlas Platonic model family catalog across all ingine-supported families
// plus Platonic multimodal backbones. Wave-2 reference-slice packs are honestly marked
// `reference_slice_only` / `queued_factory_pack` until full-weight factory packs pass SHA-256 verification.
std::vector<PlatonicFamilyCatalogEntry> default_platonic_family_catalog();

// Hardware- and architecture-aware deterministic recommendation engine.
std::vector<PlatonicSuggestionItem> suggest_platonic_profiles(
    const PlatonicSuggestionQuery& query,
    const std::vector<PlatonicFamilyCatalogEntry>& catalog);

// Emit fail-closed Draft 2020-12 `platonic_catalog/v1` JSON (validates all schema invariants).
nlohmann::json emit_platonic_catalog_json(const PlatonicSuggestionQuery& query = {});

// Compact first-class Platonic capability summary embedded inside `/v1/models` model_card().
nlohmann::json platonic_model_card_support_json(std::string_view model_family);

// Platonic Controls (`platonic_controls/v1`, schemas/platonic-controls.schema.json) payload & emitter
// aligned 1:1 with platonic_studio_ux (127.0.0.1:8791) and Zero-Chrome Omni controls.
struct PlatonicRadioTunerState {
  std::string station = "10_fm101_surgical_lock";
  double frequency_mhz = 101.7;
  double fine_tune_dial = 0.685;
  double alpha_effective = 1.0;
  std::string algo = "orth_nogood_flea_int4";
  int rank = 4;
  std::int64_t flea_packed_bytes = 840;
  std::optional<std::string> flea_sha256;
  double nogood_suppression_pct = 100.0;
  double pos_preserved_pct = 99.99;
};

struct PlatonicSchmittState {
  std::string initial_polarity = "nogood";
  std::string active_polarity = "greedy";
  double high_thresh = 0.85;
  double low_thresh = 0.25;
  double signal = 0.91;
  bool popped_1bit = true;
  std::int64_t flips_count = 1;
  std::optional<std::string> last_flip_reason = "1bit_pop_knee";
};

struct PlatonicMonkeyBallState {
  std::string monkey_ball_mode = "11_both_ratchet";
  std::string belnap_bits = "11";
  double lowdin_nram_erank = 5.91;
  PlatonicSchmittState schmitt;
};

struct PlatonicTokenizerModeCounts {
  std::int64_t or_count = 0;
  std::int64_t either_count = 0;
  std::int64_t nor_count = 0;
};

struct PlatonicSizeQuantTokenizerState {
  std::string model_size = "small";
  std::string quant_tier = "balanced_awq_int4_g64";
  double bits_per_weight = 4.25;
  std::string container_format = ".safetensors";
  std::string tokenizer_id = "flat_bpe_default";
  std::string tokenizer_suggestion_reason =
      "Stage 3D-2 law: flat-BPE default for general / >=46M models; quotient_v3_static_lt25m optional only for <25M static.";
  std::optional<bool> hzx_zero_lossless;
  std::optional<PlatonicTokenizerModeCounts> tokenizer_modes;
};

struct PlatonicBroadcastDelayBufferState {
  int subspace_rank = 8;
  int lookahead_frames = 4;
  bool causal_invariant_ok = true;
  std::int64_t queries_to_pop = 27;
  std::int64_t ddb_revisit_violations = 0;
  std::int64_t pops_caught_before_emit = 1;
  std::int64_t frames_emitted = 8;
  std::string badge_state = "POP_REPAIRED_IN_BUFFER";
  std::optional<bool> vl_lzp_bit_exact = true;
};

struct PlatonicScalingLawTierState {
  std::string tier = "FLEA";  // "PLANCK", "FLEA", or "ANT"
  std::int64_t empirical_knee_bytes = 1920;
  double cpu_us_at_knee = 14.46;
  std::optional<std::string> router_artifact_sha256;
  bool cpu_capable = true;
};

struct PlatonicControlsPayload {
  std::string schema_version = "platonic_controls/v1";
  bool certifies_zero_unknowns = false;
  int external_api_calls = 0;
  PlatonicRadioTunerState radio_tuner;
  PlatonicMonkeyBallState monkey_ball_ratchet;
  PlatonicSizeQuantTokenizerState size_quant_tokenizer;
  PlatonicBroadcastDelayBufferState broadcast_delay_buffer;
  std::optional<PlatonicScalingLawTierState> scaling_law_tier;
};

// Build a canonical live-computed PlatonicControlsPayload from real FM station, Monkey-Ball mode,
// Size/Quant/Tokenizer selection, and live Schmitt + DDB + BroadcastDelayBuffer4Lane execution.
PlatonicControlsPayload build_platonic_controls_preset(
    double frequency_mhz = 101.7,
    std::string_view monkey_ball_mode = "11_both_ratchet",
    std::string_view model_size = "small",
    std::string_view quant_tier = "balanced_awq_int4_g64",
    std::string_view tokenizer_id = "flat_bpe_default",
    int subspace_rank = 8,
    int lookahead_frames = 4);

// Validate all locked Draft 2020-12 invariants fail-closed and serialize to `platonic_controls/v1` JSON.
nlohmann::json emit_platonic_controls_json(const PlatonicControlsPayload& payload);

// Zero-pickle offline sidecar/tokenizer inspectors with FIPS 180-4 SHA-256 verification.
nlohmann::json inspect_bullion_file(const std::filesystem::path& path);
nlohmann::json inspect_ngflea_file(const std::filesystem::path& path);
nlohmann::json inspect_multiscript_tokenizer_file(const std::filesystem::path& path);

}  // namespace ingine::wave37
