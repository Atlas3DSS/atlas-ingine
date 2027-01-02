#include "ingine/jepa_seam.h"

#include "core/sha256.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace ingine::wave37 {

namespace {

constexpr std::size_t kMaxJsonDepth = 16u;
constexpr std::int64_t kLearnerBound = 2147483647LL;

constexpr std::array<std::string_view, 11> kDecisionKeys = {
    "schema",         "modality",  "architecture", "task",
    "reference",      "challenger","evidence",     "selected",
    "model_sha256",   "receipt_sha256", "live_activation",
};

constexpr std::array<std::string_view, 5> kContextKeys = {
    "schema", "model_sha256", "visible", "query", "pixels",
};

constexpr std::array<std::string_view, 7> kPredictionKeys = {
    "schema", "model_sha256", "context_shape", "prediction_shape",
    "dtype",  "context_sha256", "prediction_sha256",
};

// Strict SAX parser rejecting duplicate keys, floating-point values, binary values,
// trailing tokens, and excessive nesting depth.
class StrictJepaJsonSax : public nlohmann::json_sax<nlohmann::json> {
 public:
  bool null() override { return push_scalar(nlohmann::json(nullptr)); }
  bool boolean(bool val) override { return push_scalar(nlohmann::json(val)); }

  bool number_integer(number_integer_t val) override {
    return push_scalar(nlohmann::json(static_cast<std::int64_t>(val)));
  }

  bool number_unsigned(number_unsigned_t val) override {
    if (val > static_cast<number_unsigned_t>(std::numeric_limits<std::int64_t>::max())) {
      error_ = "Integer exceeds int64 range";
      return false;
    }
    return push_scalar(nlohmann::json(static_cast<std::int64_t>(val)));
  }

  bool number_float(number_float_t /*val*/, const string_t& /*s*/) override {
    error_ = "Floating-point values are forbidden on JEPA wire";
    return false;
  }

  bool string(string_t& val) override { return push_scalar(nlohmann::json(val)); }

  bool binary(binary_t& /*val*/) override {
    error_ = "Binary JSON values rejected";
    return false;
  }

  bool start_object(std::size_t /*elements*/) override {
    if (stack_.size() >= kMaxJsonDepth) {
      error_ = "JSON depth limit exceeded";
      return false;
    }
    stack_.push_back(Frame{nlohmann::json::object(), {}, true, {}});
    return true;
  }

  bool key(string_t& val) override {
    if (stack_.empty() || !stack_.back().is_object) {
      error_ = "Unexpected object key";
      return false;
    }
    if (!stack_.back().seen_keys.insert(val).second) {
      error_ = "Duplicate JSON key: " + val;
      return false;
    }
    stack_.back().pending_key = val;
    return true;
  }

  bool end_object() override { return pop_container(true); }

  bool start_array(std::size_t /*elements*/) override {
    if (stack_.size() >= kMaxJsonDepth) {
      error_ = "JSON depth limit exceeded";
      return false;
    }
    stack_.push_back(Frame{nlohmann::json::array(), {}, false, {}});
    return true;
  }

  bool end_array() override { return pop_container(false); }

  bool parse_error(std::size_t /*position*/,
                   const std::string& /*last_token*/,
                   const nlohmann::detail::exception& ex) override {
    error_ = ex.what();
    return false;
  }

  bool has_root() const noexcept { return has_root_ && stack_.empty(); }
  const nlohmann::json& root() const noexcept { return root_; }
  const std::string& error() const noexcept { return error_; }

 private:
  struct Frame {
    nlohmann::json value;
    std::unordered_set<std::string> seen_keys;
    bool is_object = false;
    std::string pending_key;
  };

  bool push_scalar(nlohmann::json val) {
    if (stack_.empty()) {
      if (has_root_) {
        error_ = "Trailing JSON value";
        return false;
      }
      root_ = std::move(val);
      has_root_ = true;
      return true;
    }
    auto& top = stack_.back();
    if (top.is_object) {
      top.value[top.pending_key] = std::move(val);
    } else {
      top.value.push_back(std::move(val));
    }
    return true;
  }

  bool pop_container(bool expect_object) {
    if (stack_.empty() || stack_.back().is_object != expect_object) {
      error_ = "Mismatched JSON container";
      return false;
    }
    nlohmann::json finished = std::move(stack_.back().value);
    stack_.pop_back();
    return push_scalar(std::move(finished));
  }

  std::vector<Frame> stack_;
  nlohmann::json root_;
  bool has_root_ = false;
  std::string error_;
};

nlohmann::json parse_strict_jepa_json(std::string_view payload,
                                      std::size_t max_bytes = kJepaMaxPayloadBytes) {
  if (payload.empty() || payload.size() > max_bytes) {
    throw std::invalid_argument("Invalid JEPA payload: empty or exceeds byte limit");
  }
  StrictJepaJsonSax sax;
  const bool ok = nlohmann::json::sax_parse(
      payload.begin(), payload.end(), &sax, nlohmann::json::input_format_t::json, true);
  if (!ok || !sax.has_root()) {
    throw std::invalid_argument("Invalid JEPA payload: " +
                                (sax.error().empty() ? std::string("strict JSON parse failed") : sax.error()));
  }
  return sax.root();
}

template <std::size_t N>
void require_exact_keys(const nlohmann::json& obj,
                        const std::array<std::string_view, N>& keys,
                        const char* schema_label) {
  if (!obj.is_object() || obj.size() != N) {
    throw std::invalid_argument(std::string("Invalid ") + schema_label + ": exact key set size mismatch");
  }
  for (const auto k : keys) {
    if (!obj.contains(std::string(k))) {
      throw std::invalid_argument(std::string("Invalid ") + schema_label + ": missing key '" + std::string(k) + "'");
    }
  }
}

std::string require_str(const nlohmann::json& j, const char* label) {
  if (!j.is_string()) {
    throw std::invalid_argument(std::string("Invalid JEPA payload: expected string for ") + label);
  }
  return j.get<std::string>();
}

bool require_bool(const nlohmann::json& j, const char* label) {
  if (!j.is_boolean()) {
    throw std::invalid_argument(std::string("Invalid JEPA payload: expected literal bool for ") + label);
  }
  return j.get<bool>();
}

std::int64_t require_int_range(const nlohmann::json& j,
                               std::int64_t lo,
                               std::int64_t hi,
                               const char* label) {
  if (j.is_boolean() || !j.is_number_integer()) {
    throw std::invalid_argument(std::string("Invalid JEPA payload: expected integer for ") + label);
  }
  std::int64_t v = 0;
  if (j.is_number_unsigned()) {
    const auto u = j.get<std::uint64_t>();
    if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      throw std::invalid_argument(std::string("Invalid JEPA payload: integer overflow for ") + label);
    }
    v = static_cast<std::int64_t>(u);
  } else {
    v = j.get<std::int64_t>();
  }
  if (v < lo || v > hi) {
    throw std::invalid_argument(std::string("Invalid JEPA payload: integer out of range for ") + label);
  }
  return v;
}

bool is_allowed_modality_arch(std::string_view m, std::string_view a) noexcept {
  return (m == "image" && (a == "dense" || a == "looped_ternary")) ||
         (m == "speech" && a == "speech16");
}

bool is_allowed_evidence(std::string_view e) noexcept {
  return e == "T" || e == "F" || e == "B" || e == "U";
}

}  // namespace

bool JepaHostTrustPins::has_trusted_model(std::string_view model_sha256) const {
  if (!is_valid_jepa_sha256(model_sha256)) {
    return false;
  }
  return trusted_model_sha256.find(std::string(model_sha256)) != trusted_model_sha256.end();
}

bool JepaHostTrustPins::is_trusted(std::string_view model_sha256,
                                   std::string_view receipt_sha256,
                                   std::string_view canonical_decision_sha256) const {
  if (!is_valid_jepa_sha256(model_sha256) || !is_valid_jepa_sha256(receipt_sha256)) {
    return false;
  }
  if (trusted_model_sha256.find(std::string(model_sha256)) == trusted_model_sha256.end()) {
    return false;
  }
  if (!trusted_receipt_sha256.empty() &&
      trusted_receipt_sha256.find(std::string(receipt_sha256)) == trusted_receipt_sha256.end()) {
    return false;
  }
  if (!trusted_decision_sha256.empty()) {
    if (!is_valid_jepa_sha256(canonical_decision_sha256) ||
        trusted_decision_sha256.find(std::string(canonical_decision_sha256)) ==
            trusted_decision_sha256.end()) {
      return false;
    }
  }
  return !trusted_receipt_sha256.empty() || !trusted_decision_sha256.empty();
}

bool is_valid_jepa_identifier(std::string_view value) noexcept {
  if (value.empty() || value.size() > 64u) {
    return false;
  }
  auto is_alnum = [](unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
  };
  if (!is_alnum(static_cast<unsigned char>(value[0]))) {
    return false;
  }
  for (std::size_t i = 1; i < value.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(value[i]);
    if (!is_alnum(c) && c != '_' && c != '.' && c != '-') {
      return false;
    }
  }
  return true;
}

bool is_valid_jepa_sha256(std::string_view value) noexcept {
  if (value.size() != 64u) {
    return false;
  }
  for (char ch : value) {
    const unsigned char c = static_cast<unsigned char>(ch);
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!ok) {
      return false;
    }
  }
  return true;
}

void validate_jepa_decision(const JepaDecision& decision,
                            bool allow_t_reference_fallback) {
  if (decision.schema != kJepaDecisionSchema) {
    throw std::invalid_argument("Invalid atlas.jepa.v1: schema must be 'atlas.jepa.v1'");
  }
  if (!is_allowed_modality_arch(decision.modality, decision.architecture)) {
    throw std::invalid_argument(
        "Invalid atlas.jepa.v1: (modality, architecture) must be (image,dense)|(image,looped_ternary)|(speech,speech16)");
  }
  if (decision.task != kJepaTaskMaskedPrediction) {
    throw std::invalid_argument("Invalid atlas.jepa.v1: task must be 'masked_prediction'");
  }
  if (!is_valid_jepa_identifier(decision.reference)) {
    throw std::invalid_argument("Invalid atlas.jepa.v1: invalid reference identifier");
  }
  if (!is_valid_jepa_identifier(decision.challenger)) {
    throw std::invalid_argument("Invalid atlas.jepa.v1: invalid challenger identifier");
  }
  if (decision.reference == decision.challenger) {
    throw std::invalid_argument("Invalid atlas.jepa.v1: reference and challenger must differ");
  }
  if (!is_allowed_evidence(decision.evidence)) {
    throw std::invalid_argument("Invalid atlas.jepa.v1: evidence must be T|F|B|U");
  }
  if (!is_valid_jepa_identifier(decision.selected)) {
    throw std::invalid_argument("Invalid atlas.jepa.v1: invalid selected identifier");
  }
  if (decision.evidence == "T") {
    const bool ok = (decision.selected == decision.challenger) ||
                    (allow_t_reference_fallback && decision.selected == decision.reference);
    if (!ok) {
      throw std::invalid_argument("Invalid atlas.jepa.v1: evidence 'T' must select challenger");
    }
  } else {
    if (decision.selected != decision.reference) {
      throw std::invalid_argument("Invalid atlas.jepa.v1: evidence B/F/U must select reference");
    }
  }
  if (!is_valid_jepa_sha256(decision.model_sha256)) {
    throw std::invalid_argument("Invalid atlas.jepa.v1: model_sha256 must be 64 lowercase hex");
  }
  if (!is_valid_jepa_sha256(decision.receipt_sha256)) {
    throw std::invalid_argument("Invalid atlas.jepa.v1: receipt_sha256 must be 64 lowercase hex");
  }
  if (decision.live_activation) {
    throw std::invalid_argument("Invalid atlas.jepa.v1: live_activation must be literal false");
  }
}

nlohmann::json emit_jepa_decision_json(const JepaDecision& decision,
                                       bool allow_t_reference_fallback) {
  validate_jepa_decision(decision, allow_t_reference_fallback);
  return nlohmann::json{
      {"schema", decision.schema},
      {"modality", decision.modality},
      {"architecture", decision.architecture},
      {"task", decision.task},
      {"reference", decision.reference},
      {"challenger", decision.challenger},
      {"evidence", decision.evidence},
      {"selected", decision.selected},
      {"model_sha256", decision.model_sha256},
      {"receipt_sha256", decision.receipt_sha256},
      {"live_activation", false},
  };
}

std::string canonical_jepa_decision_sha256(const JepaDecision& decision,
                                           bool allow_t_reference_fallback) {
  const std::string compact = emit_jepa_decision_json(decision, allow_t_reference_fallback).dump();
  return ingine::sha256_hex(ingine::sha256_bytes(compact.data(), compact.size()));
}

JepaDecision decode_jepa_decision_json(std::string_view payload,
                                       const JepaHostTrustPins* host_pins,
                                       bool allow_t_reference_fallback) {
  const nlohmann::json j = parse_strict_jepa_json(payload, kJepaMaxDecisionBytes);
  require_exact_keys(j, kDecisionKeys, "atlas.jepa.v1");

  JepaDecision d;
  d.schema = require_str(j.at("schema"), "schema");
  d.modality = require_str(j.at("modality"), "modality");
  d.architecture = require_str(j.at("architecture"), "architecture");
  d.task = require_str(j.at("task"), "task");
  d.reference = require_str(j.at("reference"), "reference");
  d.challenger = require_str(j.at("challenger"), "challenger");
  d.evidence = require_str(j.at("evidence"), "evidence");
  d.selected = require_str(j.at("selected"), "selected");
  d.model_sha256 = require_str(j.at("model_sha256"), "model_sha256");
  d.receipt_sha256 = require_str(j.at("receipt_sha256"), "receipt_sha256");
  d.live_activation = require_bool(j.at("live_activation"), "live_activation");

  validate_jepa_decision(d, allow_t_reference_fallback);
  if (host_pins != nullptr) {
    const std::string canon_sha = canonical_jepa_decision_sha256(d, allow_t_reference_fallback);
    if (!host_pins->is_trusted(d.model_sha256, d.receipt_sha256, canon_sha)) {
      throw std::invalid_argument("Untrusted atlas.jepa.v1: model/receipt/decision pin mismatch");
    }
  }
  return d;
}

JepaResolution resolve_jepa_decision(const JepaDecision& decision,
                                     const JepaHostTrustPins& host_pins,
                                     bool private_eval_enabled) {
  validate_jepa_decision(decision, /*allow_t_reference_fallback=*/true);
  const std::string canon_sha = canonical_jepa_decision_sha256(decision, true);

  JepaResolution res;
  res.private_eval_enabled = private_eval_enabled;
  res.live_activation = false;
  res.decision = decision;
  res.host_pins_verified = host_pins.is_trusted(decision.model_sha256, decision.receipt_sha256, canon_sha);

  if (!private_eval_enabled) {
    res.selected = decision.reference;
    res.used_challenger = false;
    res.reason = "default_off_identity";
    return res;
  }
  if (!res.host_pins_verified) {
    res.selected = decision.reference;
    res.used_challenger = false;
    res.reason = "host_pins_unverified_fail_closed";
    return res;
  }
  if (decision.evidence == "T" && decision.selected == decision.challenger) {
    res.selected = decision.challenger;
    res.used_challenger = true;
    res.reason = "opt_in_verified_T";
    return res;
  }
  res.selected = decision.reference;
  res.used_challenger = false;
  res.reason = (decision.evidence == "T") ? "explicit_reference_fallback" : "non_T_evidence_selects_reference";
  return res;
}

void validate_jepa_context(const JepaContextInput& input) {
  if (input.schema != kJepaContextSchema) {
    throw std::invalid_argument("Invalid atlas.jepa.context.v1: schema mismatch");
  }
  if (!is_valid_jepa_sha256(input.model_sha256)) {
    throw std::invalid_argument("Invalid atlas.jepa.context.v1: model_sha256 must be 64 lowercase hex");
  }
  std::array<bool, kJepaGridPatches> seen{};
  for (std::uint8_t id : input.visible) {
    if (id >= kJepaGridPatches) {
      throw std::invalid_argument("Invalid atlas.jepa.context.v1: visible patch id out of 0..63");
    }
    if (seen[id]) {
      throw std::invalid_argument("Invalid atlas.jepa.context.v1: duplicate patch id in visible");
    }
    seen[id] = true;
  }
  for (std::uint8_t id : input.query) {
    if (id >= kJepaGridPatches) {
      throw std::invalid_argument("Invalid atlas.jepa.context.v1: query patch id out of 0..63");
    }
    if (seen[id]) {
      throw std::invalid_argument("Invalid atlas.jepa.context.v1: query overlaps visible or duplicates id");
    }
    seen[id] = true;
  }
  for (std::size_t i = 0; i < kJepaGridPatches; ++i) {
    if (!seen[i]) {
      throw std::invalid_argument("Invalid atlas.jepa.context.v1: visible + query does not partition 0..63");
    }
  }
}

nlohmann::json emit_jepa_context_json(const JepaContextInput& input) {
  validate_jepa_context(input);
  nlohmann::json vis = nlohmann::json::array();
  for (std::uint8_t id : input.visible) vis.push_back(static_cast<int>(id));
  nlohmann::json qry = nlohmann::json::array();
  for (std::uint8_t id : input.query) qry.push_back(static_cast<int>(id));
  nlohmann::json pix = nlohmann::json::array();
  for (const auto& patch : input.pixels) {
    nlohmann::json row = nlohmann::json::array();
    for (std::uint8_t b : patch) row.push_back(static_cast<int>(b));
    pix.push_back(std::move(row));
  }
  return nlohmann::json{
      {"schema", input.schema},
      {"model_sha256", input.model_sha256},
      {"visible", std::move(vis)},
      {"query", std::move(qry)},
      {"pixels", std::move(pix)},
  };
}

JepaContextInput decode_jepa_context_json(std::string_view payload,
                                          const JepaHostTrustPins* host_pins) {
  const nlohmann::json j = parse_strict_jepa_json(payload);
  require_exact_keys(j, kContextKeys, "atlas.jepa.context.v1");

  JepaContextInput out;
  out.schema = require_str(j.at("schema"), "schema");
  out.model_sha256 = require_str(j.at("model_sha256"), "model_sha256");

  const auto& vis = j.at("visible");
  const auto& qry = j.at("query");
  const auto& pix = j.at("pixels");
  if (!vis.is_array() || vis.size() != kJepaVisiblePatches) {
    throw std::invalid_argument("Invalid atlas.jepa.context.v1: visible must have 28 elements");
  }
  if (!qry.is_array() || qry.size() != kJepaQueryPatches) {
    throw std::invalid_argument("Invalid atlas.jepa.context.v1: query must have 36 elements");
  }
  if (!pix.is_array() || pix.size() != kJepaVisiblePatches) {
    throw std::invalid_argument("Invalid atlas.jepa.context.v1: pixels must have 28 rows (no target pixels)");
  }

  for (std::size_t i = 0; i < kJepaVisiblePatches; ++i) {
    out.visible[i] = static_cast<std::uint8_t>(require_int_range(vis[i], 0, 63, "visible[i]"));
  }
  for (std::size_t i = 0; i < kJepaQueryPatches; ++i) {
    out.query[i] = static_cast<std::uint8_t>(require_int_range(qry[i], 0, 63, "query[i]"));
  }
  for (std::size_t i = 0; i < kJepaVisiblePatches; ++i) {
    if (!pix[i].is_array() || pix[i].size() != kJepaPatchRgbPlanarBytes) {
      throw std::invalid_argument("Invalid atlas.jepa.context.v1: each pixels row must have 48 uint8 bytes");
    }
    for (std::size_t k = 0; k < kJepaPatchRgbPlanarBytes; ++k) {
      out.pixels[i][k] = static_cast<std::uint8_t>(require_int_range(pix[i][k], 0, 255, "pixels[i][k]"));
    }
  }

  validate_jepa_context(out);
  if (host_pins != nullptr && !host_pins->has_trusted_model(out.model_sha256)) {
    throw std::invalid_argument("Untrusted atlas.jepa.context.v1: model_sha256 not in host trust pins");
  }
  return out;
}

std::string hash_jepa_f32_le_buffer(const float* data, std::size_t count) {
  if (count == 0u || data == nullptr) {
    throw std::invalid_argument("JEPA float32 buffer must be non-empty");
  }
  static_assert(sizeof(float) == 4u, "IEEE-754 32-bit float required");
  ingine::Sha256 hasher;
  std::array<std::uint8_t, 256> chunk{};
  std::size_t chunk_len = 0u;
  for (std::size_t i = 0; i < count; ++i) {
    const float f = data[i];
    if (!std::isfinite(f)) {
      throw std::invalid_argument("JEPA float32 buffer contains non-finite value (NaN/Inf rejected)");
    }
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    chunk[chunk_len++] = static_cast<std::uint8_t>(bits & 0xffu);
    chunk[chunk_len++] = static_cast<std::uint8_t>((bits >> 8) & 0xffu);
    chunk[chunk_len++] = static_cast<std::uint8_t>((bits >> 16) & 0xffu);
    chunk[chunk_len++] = static_cast<std::uint8_t>((bits >> 24) & 0xffu);
    if (chunk_len == chunk.size()) {
      hasher.update(chunk.data(), chunk_len);
      chunk_len = 0u;
    }
  }
  if (chunk_len > 0u) {
    hasher.update(chunk.data(), chunk_len);
  }
  return ingine::sha256_hex(hasher.finish());
}

JepaPredictionOutput build_jepa_prediction_from_buffers(
    std::string_view model_sha256,
    const std::vector<float>& context_f32,
    const std::vector<float>& prediction_f32) {
  if (!is_valid_jepa_sha256(model_sha256)) {
    throw std::invalid_argument("Invalid atlas.jepa.prediction.v1: model_sha256 must be 64 lowercase hex");
  }
  if (context_f32.size() != kJepaContextFloats) {
    throw std::invalid_argument("Invalid JEPA context buffer: expected exactly 28*192=5376 float32 values");
  }
  if (prediction_f32.size() != kJepaPredictionFloats) {
    throw std::invalid_argument("Invalid JEPA prediction buffer: expected exactly 36*192=6912 float32 values");
  }

  JepaPredictionOutput out;
  out.schema = std::string(kJepaPredictionSchema);
  out.model_sha256 = std::string(model_sha256);
  out.context_shape = {static_cast<std::int64_t>(kJepaVisiblePatches),
                       static_cast<std::int64_t>(kJepaEmbedDim)};
  out.prediction_shape = {static_cast<std::int64_t>(kJepaQueryPatches),
                          static_cast<std::int64_t>(kJepaEmbedDim)};
  out.dtype = std::string(kJepaDtypeFloat32);
  out.context_sha256 = hash_jepa_f32_le_buffer(context_f32.data(), context_f32.size());
  out.prediction_sha256 = hash_jepa_f32_le_buffer(prediction_f32.data(), prediction_f32.size());
  validate_jepa_prediction(out);
  return out;
}

void validate_jepa_prediction(const JepaPredictionOutput& output) {
  if (output.schema != kJepaPredictionSchema) {
    throw std::invalid_argument("Invalid atlas.jepa.prediction.v1: schema mismatch");
  }
  if (!is_valid_jepa_sha256(output.model_sha256)) {
    throw std::invalid_argument("Invalid atlas.jepa.prediction.v1: model_sha256 must be 64 lowercase hex");
  }
  if (output.context_shape[0] != static_cast<std::int64_t>(kJepaVisiblePatches) ||
      output.context_shape[1] != static_cast<std::int64_t>(kJepaEmbedDim)) {
    throw std::invalid_argument("Invalid atlas.jepa.prediction.v1: context_shape must be [28, 192]");
  }
  if (output.prediction_shape[0] != static_cast<std::int64_t>(kJepaQueryPatches) ||
      output.prediction_shape[1] != static_cast<std::int64_t>(kJepaEmbedDim)) {
    throw std::invalid_argument("Invalid atlas.jepa.prediction.v1: prediction_shape must be [36, 192]");
  }
  if (output.dtype != kJepaDtypeFloat32) {
    throw std::invalid_argument("Invalid atlas.jepa.prediction.v1: dtype must be 'float32'");
  }
  if (!is_valid_jepa_sha256(output.context_sha256)) {
    throw std::invalid_argument("Invalid atlas.jepa.prediction.v1: context_sha256 must be 64 lowercase hex");
  }
  if (!is_valid_jepa_sha256(output.prediction_sha256)) {
    throw std::invalid_argument("Invalid atlas.jepa.prediction.v1: prediction_sha256 must be 64 lowercase hex");
  }
}

nlohmann::json emit_jepa_prediction_json(const JepaPredictionOutput& output) {
  validate_jepa_prediction(output);
  return nlohmann::json{
      {"schema", output.schema},
      {"model_sha256", output.model_sha256},
      {"context_shape", nlohmann::json::array({output.context_shape[0], output.context_shape[1]})},
      {"prediction_shape", nlohmann::json::array({output.prediction_shape[0], output.prediction_shape[1]})},
      {"dtype", output.dtype},
      {"context_sha256", output.context_sha256},
      {"prediction_sha256", output.prediction_sha256},
  };
}

JepaPredictionOutput decode_jepa_prediction_json(std::string_view payload,
                                                 const JepaHostTrustPins* host_pins) {
  const nlohmann::json j = parse_strict_jepa_json(payload);
  require_exact_keys(j, kPredictionKeys, "atlas.jepa.prediction.v1");

  JepaPredictionOutput out;
  out.schema = require_str(j.at("schema"), "schema");
  out.model_sha256 = require_str(j.at("model_sha256"), "model_sha256");

  const auto& cs = j.at("context_shape");
  const auto& ps = j.at("prediction_shape");
  if (!cs.is_array() || cs.size() != 2u || !ps.is_array() || ps.size() != 2u) {
    throw std::invalid_argument("Invalid atlas.jepa.prediction.v1: shape fields must be 2-element integer arrays");
  }
  out.context_shape[0] = require_int_range(cs[0], 1, 1000000, "context_shape[0]");
  out.context_shape[1] = require_int_range(cs[1], 1, 1000000, "context_shape[1]");
  out.prediction_shape[0] = require_int_range(ps[0], 1, 1000000, "prediction_shape[0]");
  out.prediction_shape[1] = require_int_range(ps[1], 1, 1000000, "prediction_shape[1]");
  out.dtype = require_str(j.at("dtype"), "dtype");
  out.context_sha256 = require_str(j.at("context_sha256"), "context_sha256");
  out.prediction_sha256 = require_str(j.at("prediction_sha256"), "prediction_sha256");

  validate_jepa_prediction(out);
  if (host_pins != nullptr && !host_pins->has_trusted_model(out.model_sha256)) {
    throw std::invalid_argument("Untrusted atlas.jepa.prediction.v1: model_sha256 not in host trust pins");
  }
  return out;
}

std::optional<JepaPredictionOutput> execute_jepa_cpu_seam(
    const JepaContextInput& input,
    const JepaHostTrustPins& host_pins,
    const JepaCpuPredictorFn& predictor,
    bool private_eval_enabled) {
  validate_jepa_context(input);
  if (!private_eval_enabled) {
    return std::nullopt;  // Exact default-OFF no-op identity: predictor is never invoked.
  }
  if (!host_pins.has_trusted_model(input.model_sha256)) {
    throw std::invalid_argument("JEPA CPU seam blocked: model_sha256 not in host trust pins");
  }
  if (!predictor) {
    throw std::invalid_argument("JEPA CPU seam blocked: no CPU predictor callback bound");
  }
  const JepaCpuBuffers bufs = predictor(input);
  return build_jepa_prediction_from_buffers(input.model_sha256, bufs.context_f32, bufs.prediction_f32);
}

nlohmann::json build_jepa_cost_cell_us(std::string_view modality,
                                       std::string_view architecture,
                                       std::string_view reference,
                                       std::string_view challenger,
                                       std::int64_t seed,
                                       std::int64_t reference_us,
                                       std::int64_t challenger_us) {
  if (!is_allowed_modality_arch(modality, architecture)) {
    throw std::invalid_argument(
        "Invalid JEPA cost cell: (modality, architecture) must be (image,dense)|(image,looped_ternary)|(speech,speech16)");
  }
  if (!is_valid_jepa_identifier(reference) || !is_valid_jepa_identifier(challenger) ||
      reference == challenger) {
    throw std::invalid_argument("Invalid JEPA cost cell: reference and challenger must be distinct valid ASCII ids");
  }
  if (seed < 0 || seed > kLearnerBound) {
    throw std::invalid_argument("Invalid JEPA cost cell: seed out of [0, 2147483647]");
  }
  if (reference_us < 0 || reference_us > kLearnerBound ||
      challenger_us < 0 || challenger_us > kLearnerBound) {
    throw std::invalid_argument("Invalid JEPA cost cell: microsecond timings must be in [0, 2147483647]");
  }
  // Exact atlas.learner.v1 semantics: x and y both in microseconds; net = x - y (positive means
  // challenger is faster than reference in microseconds).
  const std::int64_t x = reference_us;
  const std::int64_t y = challenger_us;
  const std::int64_t net = x - y;
  const std::int64_t gain = std::max<std::int64_t>(x, 0) + std::max<std::int64_t>(-y, 0);
  const std::int64_t tax = std::max<std::int64_t>(y, 0) + std::max<std::int64_t>(-x, 0);
  const bool support = (net > 0);
  const bool opposition = (net < 0);
  const char* state = support ? "T" : (opposition ? "F" : "U");
  const bool all_positive = (net > 0);

  return nlohmann::json{
      {"schema", "atlas.learner.v1"},
      {"scope",
       {
           {"modality", std::string(modality)},
           {"task", "masked_prediction"},
           {"architecture", std::string(architecture)},
           {"representation", "jepa_cpu_seam"},
           {"metric", "latency"},
           {"unit", "microseconds"},
           {"budget", "opt_in_cpu_eval"},
           {"stage", "offline_seam"},
           {"anchor", "host_pinned"},
           {"reference", std::string(reference)},
           {"challenger", std::string(challenger)},
       }},
      {"samples",
       nlohmann::json::array({nlohmann::json{
           {"seed", seed},
           {"x", x},
           {"y", y},
           {"net", net},
           {"gain", gain},
           {"tax", tax},
       }})},
      {"support", support},
      {"opposition", opposition},
      {"state", state},
      {"floor", net},
      {"all_positive", all_positive},
      {"certifies_zero_unknowns", false},
  };
}

nlohmann::json run_jepa_seam_probe(bool private_eval_enabled) {
  // Deterministic synthetic offline probe fixture (zero user content, zero live activation).
  const std::string model_sha(64u, '1');
  const std::string receipt_sha(64u, '2');
  JepaHostTrustPins pins;
  pins.trusted_model_sha256.insert(model_sha);
  pins.trusted_receipt_sha256.insert(receipt_sha);

  const std::array<std::string_view, 4> evidences = {"T", "F", "B", "U"};
  nlohmann::json decisions = nlohmann::json::array();
  bool off_identity = true;
  for (const auto ev : evidences) {
    JepaDecision d;
    d.modality = "image";
    d.architecture = "looped_ternary";
    d.task = std::string(kJepaTaskMaskedPrediction);
    d.reference = "ingine_dense_ref";
    d.challenger = "jepa_lt_v1";
    d.evidence = std::string(ev);
    d.selected = (ev == "T") ? d.challenger : d.reference;
    d.model_sha256 = model_sha;
    d.receipt_sha256 = receipt_sha;
    d.live_activation = false;

    const JepaResolution res = resolve_jepa_decision(d, pins, private_eval_enabled);
    const auto off = resolve_jepa_decision(d, pins, false);
    off_identity = off_identity && off.selected == d.reference && !off.used_challenger;
    decisions.push_back(nlohmann::json{
        {"wire_decision", emit_jepa_decision_json(d)},
        {"effective_selected", res.selected},
        {"used_challenger", res.used_challenger},
        {"host_pins_verified", res.host_pins_verified},
        {"reason", res.reason},
    });
  }

  // Deterministic valid 28/36 partition context & zero-buffer hash probe (no raw tensors emitted).
  JepaContextInput ctx;
  ctx.model_sha256 = model_sha;
  for (std::size_t i = 0; i < kJepaVisiblePatches; ++i) {
    ctx.visible[i] = static_cast<std::uint8_t>(i);
    for (std::size_t k = 0; k < kJepaPatchRgbPlanarBytes; ++k) {
      ctx.pixels[i][k] = static_cast<std::uint8_t>((i * 7u + k * 3u) & 0xffu);
    }
  }
  for (std::size_t j = 0; j < kJepaQueryPatches; ++j) {
    ctx.query[j] = static_cast<std::uint8_t>(kJepaVisiblePatches + j);
  }
  validate_jepa_context(ctx);

  // Offline deterministic CPU probe predictor (only called when private_eval_enabled == true).
  bool predictor_invoked = false;
  const JepaCpuPredictorFn probe_predictor = [&](const JepaContextInput& in) -> JepaCpuBuffers {
    predictor_invoked = true;
    JepaCpuBuffers bufs;
    bufs.context_f32.resize(kJepaContextFloats, 0.0f);
    bufs.prediction_f32.resize(kJepaPredictionFloats, 0.0f);
    for (std::size_t i = 0; i < kJepaVisiblePatches; ++i) {
      const float base = static_cast<float>(in.pixels[i][0]) * (1.0f / 256.0f);
      for (std::size_t d = 0; d < kJepaEmbedDim; ++d) {
        bufs.context_f32[i * kJepaEmbedDim + d] = base + static_cast<float>(d) * (1.0f / 1024.0f);
      }
    }
    for (std::size_t q = 0; q < kJepaQueryPatches; ++q) {
      const float base = static_cast<float>(in.query[q]) * (1.0f / 64.0f);
      for (std::size_t d = 0; d < kJepaEmbedDim; ++d) {
        bufs.prediction_f32[q * kJepaEmbedDim + d] = base - static_cast<float>(d) * (1.0f / 1024.0f);
      }
    }
    return bufs;
  };

  const auto pred = execute_jepa_cpu_seam(ctx, pins, probe_predictor, private_eval_enabled);
  const nlohmann::json cost_cell = build_jepa_cost_cell_us(
      "image", "looped_ternary", "ingine_dense_ref", "jepa_lt_v1", 0, 1200, 1200);

  return nlohmann::json{
      {"seam", "atlas.jepa.native_cpu_seam.v1"},
      {"private_eval_enabled", private_eval_enabled},
      {"live_activation", false},
      {"default_off", true},
      {"toggle_off_exact_diff", off_identity && (private_eval_enabled || !predictor_invoked) ? 0.0 : 1.0},
      {"default_off_identity_preserved", !private_eval_enabled && !predictor_invoked && off_identity},
      {"predictor_invoked", predictor_invoked},
      {"context_partition_ok", true},
      {"prediction", pred.has_value() ? emit_jepa_prediction_json(*pred) : nlohmann::json(nullptr)},
      {"decisions", std::move(decisions)},
      {"cost_cell_us", cost_cell},
      {"raw_tensors_on_telemetry", false},
      {"certifies_zero_unknowns", false},
  };
}

}  // namespace ingine::wave37

extern "C" {

int ingine_jepa_execute_cpu_seam_c(
    const char* context_json,
    std::size_t context_json_len,
    const char* pinned_model_sha256,
    int private_eval_enabled,
    IngineJepaCpuPredictorCallback callback,
    void* user_data,
    char* out_json,
    std::size_t out_json_cap) {
  using namespace ingine::wave37;
  if (context_json == nullptr || context_json_len == 0u ||
      pinned_model_sha256 == nullptr || out_json == nullptr || out_json_cap == 0u) {
    return 2;
  }
  try {
    const std::string_view raw(context_json, context_json_len);
    const std::string_view model_pin(pinned_model_sha256);
    if (!is_valid_jepa_sha256(model_pin)) {
      return 3;
    }
    JepaHostTrustPins pins;
    pins.trusted_model_sha256.insert(std::string(model_pin));

    const JepaContextInput ctx = decode_jepa_context_json(raw, &pins);
    const std::string canonical_ctx = emit_jepa_context_json(ctx).dump();

    JepaCpuPredictorFn fn;
    if (callback != nullptr) {
      fn = [&](const JepaContextInput& /*validated*/) -> JepaCpuBuffers {
        JepaCpuBuffers bufs;
        bufs.context_f32.resize(kJepaContextFloats, 0.0f);
        bufs.prediction_f32.resize(kJepaPredictionFloats, 0.0f);
        const int rc = callback(canonical_ctx.data(),
                                canonical_ctx.size(),
                                bufs.context_f32.data(),
                                bufs.context_f32.size(),
                                bufs.prediction_f32.data(),
                                bufs.prediction_f32.size(),
                                user_data);
        if (rc != 0) {
          throw std::runtime_error("JEPA C predictor callback returned non-zero status");
        }
        return bufs;
      };
    }

    const auto pred = execute_jepa_cpu_seam(ctx, pins, fn, private_eval_enabled != 0);
    const std::string serialized =
        pred.has_value() ? emit_jepa_prediction_json(*pred).dump() : std::string("null");
    if (serialized.size() + 1u > out_json_cap) {
      return 4;
    }
    std::memcpy(out_json, serialized.data(), serialized.size() + 1u);
    return 0;
  } catch (...) {
    return 1;
  }
}

int ingine_jepa_resolve_decision_c(
    const char* decision_json,
    std::size_t decision_json_len,
    const char* pinned_model_sha256,
    const char* pinned_decision_sha256,
    int private_eval_enabled,
    char* out_selected,
    std::size_t out_selected_cap) {
  using namespace ingine::wave37;
  if (decision_json == nullptr || decision_json_len == 0u ||
      pinned_model_sha256 == nullptr || pinned_decision_sha256 == nullptr ||
      out_selected == nullptr || out_selected_cap == 0u) {
    return 2;
  }
  try {
    const std::string_view raw(decision_json, decision_json_len);
    const std::string_view model_pin(pinned_model_sha256);
    const std::string_view dec_pin(pinned_decision_sha256);
    if (!is_valid_jepa_sha256(model_pin) || !is_valid_jepa_sha256(dec_pin)) {
      return 3;
    }
    JepaHostTrustPins pins;
    pins.trusted_model_sha256.insert(std::string(model_pin));
    pins.trusted_decision_sha256.insert(std::string(dec_pin));

    const JepaDecision d = decode_jepa_decision_json(raw, &pins);
    const JepaResolution res = resolve_jepa_decision(d, pins, private_eval_enabled != 0);
    if (res.selected.size() + 1u > out_selected_cap) {
      return 4;
    }
    std::memcpy(out_selected, res.selected.data(), res.selected.size() + 1u);
    return 0;
  } catch (...) {
    return 1;
  }
}

}  // extern "C"
