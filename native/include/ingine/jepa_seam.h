#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

namespace ingine::wave37 {

inline constexpr std::string_view kJepaDecisionSchema = "atlas.jepa.v1";
inline constexpr std::string_view kJepaContextSchema = "atlas.jepa.context.v1";
inline constexpr std::string_view kJepaPredictionSchema = "atlas.jepa.prediction.v1";
inline constexpr std::string_view kJepaTaskMaskedPrediction = "masked_prediction";
inline constexpr std::string_view kJepaDtypeFloat32 = "float32";

inline constexpr std::size_t kJepaGridPatches = 64u;
inline constexpr std::size_t kJepaVisiblePatches = 28u;
inline constexpr std::size_t kJepaQueryPatches = 36u;
inline constexpr std::size_t kJepaPatchRgbPlanarBytes = 48u;  // 3 channels * 4 * 4 uint8
inline constexpr std::size_t kJepaEmbedDim = 192u;
inline constexpr std::size_t kJepaContextFloats = kJepaVisiblePatches * kJepaEmbedDim;      // 5376
inline constexpr std::size_t kJepaPredictionFloats = kJepaQueryPatches * kJepaEmbedDim;     // 6912
inline constexpr std::size_t kJepaMaxDecisionBytes = 2048u;
inline constexpr std::size_t kJepaMaxContextBytes = 16384u;
inline constexpr std::size_t kJepaMaxPayloadBytes = 16384u;

// Host-pinned allowlist of trusted SHA-256 digests (64 lowercase hex).
// Neither untrusted model weights nor unverified receipts/canonical decision pins may activate a challenger.
struct JepaHostTrustPins {
  std::unordered_set<std::string> trusted_model_sha256;
  std::unordered_set<std::string> trusted_receipt_sha256;
  std::unordered_set<std::string> trusted_decision_sha256;  // optional canonical decision pins (parity.json)

  bool has_trusted_model(std::string_view model_sha256) const;
  bool is_trusted(std::string_view model_sha256,
                  std::string_view receipt_sha256,
                  std::string_view canonical_decision_sha256 = {}) const;
};

// Exact 11-key read-only decision contract (atlas.jepa.v1).
// Zero embeddings, user content, or foreign code on wire. live_activation is always false.
struct JepaDecision {
  std::string schema = std::string(kJepaDecisionSchema);
  std::string modality;        // "image" | "speech"
  std::string architecture;    // "dense" | "looped_ternary" | "speech16"
  std::string task = std::string(kJepaTaskMaskedPrediction);
  std::string reference;
  std::string challenger;
  std::string evidence;        // "T" | "F" | "B" | "U"
  std::string selected;
  std::string model_sha256;    // 64 lower hex
  std::string receipt_sha256;  // 64 lower hex
  bool live_activation = false;

  bool operator==(const JepaDecision& other) const = default;
};

// Result of host-gated opt-in evaluation resolution.
// Default-OFF identity ALWAYS returns reference without consulting challenger.
struct JepaResolution {
  std::string selected;
  bool used_challenger = false;
  bool private_eval_enabled = false;
  bool host_pins_verified = false;
  bool live_activation = false;
  std::string reason;
  JepaDecision decision;
};

// Exact 5-key native compute input (atlas.jepa.context.v1).
// visible (28) and query (36) must be a disjoint exact partition of 0..63.
// pixels holds uint8 [28, 48] RGB planar 4x4 in visible order (zero target pixels).
struct JepaContextInput {
  std::string schema = std::string(kJepaContextSchema);
  std::string model_sha256;
  std::array<std::uint8_t, kJepaVisiblePatches> visible{};
  std::array<std::uint8_t, kJepaQueryPatches> query{};
  std::array<std::array<std::uint8_t, kJepaPatchRgbPlanarBytes>, kJepaVisiblePatches> pixels{};

  bool operator==(const JepaContextInput& other) const = default;
};

// Exact 7-key native compute output (atlas.jepa.prediction.v1).
// Hashes are computed over little-endian C-contiguous float32 buffers; no raw tensors on telemetry.
struct JepaPredictionOutput {
  std::string schema = std::string(kJepaPredictionSchema);
  std::string model_sha256;
  std::array<std::int64_t, 2> context_shape{
      static_cast<std::int64_t>(kJepaVisiblePatches),
      static_cast<std::int64_t>(kJepaEmbedDim)};
  std::array<std::int64_t, 2> prediction_shape{
      static_cast<std::int64_t>(kJepaQueryPatches),
      static_cast<std::int64_t>(kJepaEmbedDim)};
  std::string dtype = std::string(kJepaDtypeFloat32);
  std::string context_sha256;
  std::string prediction_sha256;

  bool operator==(const JepaPredictionOutput& other) const = default;
};

// In-memory CPU predictor output buffers (never serialized to telemetry wire).
struct JepaCpuBuffers {
  std::vector<float> context_f32;     // exact length 28 * 192 = 5376
  std::vector<float> prediction_f32;  // exact length 36 * 192 = 6912
};

using JepaCpuPredictorFn = std::function<JepaCpuBuffers(const JepaContextInput&)>;

// Validates ^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$ using explicit ASCII byte ranges.
bool is_valid_jepa_identifier(std::string_view value) noexcept;

// Validates exact 64-character lowercase hexadecimal SHA-256 string.
bool is_valid_jepa_sha256(std::string_view value) noexcept;

// Validates every field & cross-field invariant of atlas.jepa.v1.
// By default enforces wire invariant: B/F/U => selected == reference; T => selected == challenger.
// Set allow_t_reference_fallback=true only when validating default-OFF identity snapshots.
void validate_jepa_decision(const JepaDecision& decision,
                            bool allow_t_reference_fallback = false);

nlohmann::json emit_jepa_decision_json(const JepaDecision& decision,
                                       bool allow_t_reference_fallback = false);

// Canonical SHA-256 over sorted-key compact JSON encoding of atlas.jepa.v1 (matches seam.py parity pins).
std::string canonical_jepa_decision_sha256(const JepaDecision& decision,
                                           bool allow_t_reference_fallback = false);

// Strict SAX JSON decoder rejecting duplicate keys, floats, wrong types, extra keys,
// non-false live_activation, or mismatched host pins (when host_pins != nullptr).
JepaDecision decode_jepa_decision_json(std::string_view payload,
                                       const JepaHostTrustPins* host_pins = nullptr,
                                       bool allow_t_reference_fallback = false);

// Host-pinned opt-in evaluation gate:
// - private_eval_enabled == false (default OFF): ALWAYS returns reference (exact identity).
// - private_eval_enabled == true: selects challenger ONLY when evidence == "T" AND both
//   model_sha256 and receipt_sha256 are present in host_pins (B/F/U or unpinned => reference).
JepaResolution resolve_jepa_decision(const JepaDecision& decision,
                                     const JepaHostTrustPins& host_pins,
                                     bool private_eval_enabled = false);

// Validates atlas.jepa.context.v1 including exact disjoint partition of 0..63.
void validate_jepa_context(const JepaContextInput& input);
nlohmann::json emit_jepa_context_json(const JepaContextInput& input);
JepaContextInput decode_jepa_context_json(std::string_view payload,
                                          const JepaHostTrustPins* host_pins = nullptr);

// Computes lowercase 64-hex SHA-256 over explicit little-endian C-contiguous IEEE-754 float32 bytes.
// Rejects non-finite floats (NaN/Inf).
std::string hash_jepa_f32_le_buffer(const float* data, std::size_t count);

// Builds a validated hash-only atlas.jepa.prediction.v1 payload from exact [28,192] & [36,192] buffers.
JepaPredictionOutput build_jepa_prediction_from_buffers(
    std::string_view model_sha256,
    const std::vector<float>& context_f32,
    const std::vector<float>& prediction_f32);

void validate_jepa_prediction(const JepaPredictionOutput& output);
nlohmann::json emit_jepa_prediction_json(const JepaPredictionOutput& output);
JepaPredictionOutput decode_jepa_prediction_json(std::string_view payload,
                                                 const JepaHostTrustPins* host_pins = nullptr);

// Runs an opt-in CPU predictor behind the native seam.
// Returns std::nullopt without invoking predictor when private_eval_enabled == false (default OFF).
// Throws std::invalid_argument if model_sha256 is not host-pinned or buffer shapes/finiteness fail.
std::optional<JepaPredictionOutput> execute_jepa_cpu_seam(
    const JepaContextInput& input,
    const JepaHostTrustPins& host_pins,
    const JepaCpuPredictorFn& predictor,
    bool private_eval_enabled = false);

// Builds a separate, complete atlas.learner.v1 microsecond latency cost cell
// (exact 11-key scope, literal bools, unit="us", certifies_zero_unknowns=false)
// without coupling raw JEPA tensors onto the learner wire.
nlohmann::json build_jepa_cost_cell_us(std::string_view modality,
                                       std::string_view architecture,
                                       std::string_view reference,
                                       std::string_view challenger,
                                       std::int64_t seed,
                                       std::int64_t reference_us,
                                       std::int64_t challenger_us);

// Deterministic offline self-test/probe bundle for CLI & read-only HTTP telemetry.
// Default private_eval_enabled=false exercises exact default-OFF identity (selected == reference).
nlohmann::json run_jepa_seam_probe(bool private_eval_enabled = false);

}  // namespace ingine::wave37

#ifdef __cplusplus
extern "C" {
#endif

// Real CPU predictor callback signature for Python ctypes / native C conformance harnesses.
// Receives validated atlas.jepa.context.v1 JSON bytes (zero target pixels) and writes exact
// [28,192] and [36,192] C-contiguous IEEE-754 float32 outputs. Returns 0 on success.
typedef int (*IngineJepaCpuPredictorCallback)(
    const char* context_json,
    std::size_t context_json_len,
    float* out_context_f32,
    std::size_t context_floats_cap,
    float* out_prediction_f32,
    std::size_t prediction_floats_cap,
    void* user_data);

// Native C ABI entry point for real opt-in CPU predictor execution.
// - private_eval_enabled == 0: validates context_json, NEVER invokes callback, writes "null", returns 0.
// - private_eval_enabled != 0: enforces pinned_model_sha256, invokes callback, checks finiteness,
//   computes FIPS SHA-256 over LE float32 bytes, writes exact 7-key atlas.jepa.prediction.v1 JSON.
int ingine_jepa_execute_cpu_seam_c(
    const char* context_json,
    std::size_t context_json_len,
    const char* pinned_model_sha256,
    int private_eval_enabled,
    IngineJepaCpuPredictorCallback callback,
    void* user_data,
    char* out_json,
    std::size_t out_json_cap);

// Native C ABI entry point for outer atlas.jepa.v1 decision validation & host-pinned resolution.
// Writes selected ASCII id to out_selected (always reference when private_eval_enabled == 0).
int ingine_jepa_resolve_decision_c(
    const char* decision_json,
    std::size_t decision_json_len,
    const char* pinned_model_sha256,
    const char* pinned_decision_sha256,
    int private_eval_enabled,
    char* out_selected,
    std::size_t out_selected_cap);

#ifdef __cplusplus
}
#endif
