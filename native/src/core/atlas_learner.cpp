#include "ingine/atlas_learner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace ingine::wave37 {

namespace {

constexpr std::size_t kMaxJsonDepth = 16u;

constexpr std::array<std::string_view, kAtlasLearnerScopeKeyCount> kScopeKeys = {
    "modality",       "task",   "architecture", "representation", "metric", "unit",
    "budget",         "stage",  "anchor",       "reference",      "challenger",
};

std::atomic<std::uint64_t> g_next_session_id{1u};

std::int64_t check_int_range(std::int64_t value,
                             std::int64_t low = -kAtlasLearnerMax,
                             std::int64_t high = kAtlasLearnerMax,
                             const char* label = "integer") {
  if (value < low || value > high) {
    throw std::invalid_argument(std::string("Invalid learner record: ") + label + " out of range");
  }
  return value;
}

std::int64_t require_json_int(const nlohmann::json& j,
                              std::int64_t low = -kAtlasLearnerMax,
                              std::int64_t high = kAtlasLearnerMax,
                              const char* label = "integer") {
  if (j.is_boolean() || !j.is_number_integer()) {
    throw std::invalid_argument(std::string("Invalid learner record: expected integer for ") + label);
  }
  if (j.is_number_unsigned()) {
    const auto u = j.get<std::uint64_t>();
    if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      throw std::invalid_argument(std::string("Invalid learner record: unsigned overflow for ") + label);
    }
    return check_int_range(static_cast<std::int64_t>(u), low, high, label);
  }
  return check_int_range(j.get<std::int64_t>(), low, high, label);
}

bool require_json_bool(const nlohmann::json& j, const char* label) {
  if (!j.is_boolean()) {
    throw std::invalid_argument(std::string("Invalid learner record: expected literal bool for ") + label);
  }
  return j.get<bool>();
}

std::string require_json_string(const nlohmann::json& j, const char* label) {
  if (!j.is_string()) {
    throw std::invalid_argument(std::string("Invalid learner record: expected string for ") + label);
  }
  return j.get<std::string>();
}

// Strict SAX parser rejecting duplicate object keys, floats/exponents, deep nesting, and invalid JSON.
class StrictIntegerJsonSax : public nlohmann::json_sax<nlohmann::json> {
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
    error_ = "Expected integer telemetry (float rejected)";
    return false;
  }

  bool string(string_t& val) override { return push_scalar(nlohmann::json(val)); }

  bool binary(binary_t& /*val*/) override {
    error_ = "Binary JSON values rejected";
    return false;
  }

  bool start_object(std::size_t /*elements*/) override {
    if (stack_.size() >= kMaxJsonDepth) {
      error_ = "Invalid depth";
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
      error_ = "Invalid depth";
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

nlohmann::json parse_strict_integer_json(std::string_view payload) {
  if (payload.empty() || payload.size() > kAtlasLearnerMaxPayloadBytes) {
    throw std::invalid_argument("Invalid learner record: payload empty or exceeds 131072 bytes");
  }
  StrictIntegerJsonSax sax;
  const bool ok = nlohmann::json::sax_parse(
      payload.begin(), payload.end(), &sax, nlohmann::json::input_format_t::json, true);
  if (!ok || !sax.has_root()) {
    throw std::invalid_argument("Invalid learner record: " +
                                (sax.error().empty() ? std::string("strict JSON parse failed") : sax.error()));
  }
  return sax.root();
}

LearnerScope parse_scope_json(const nlohmann::json& j) {
  if (!j.is_object() || j.size() != kAtlasLearnerScopeKeyCount) {
    throw std::invalid_argument("Invalid learner record: scope must be an object with exactly 11 keys");
  }
  for (const auto key : kScopeKeys) {
    if (!j.contains(std::string(key))) {
      throw std::invalid_argument(std::string("Invalid learner record: missing scope key ") + std::string(key));
    }
  }
  LearnerScope s;
  s.modality = require_json_string(j.at("modality"), "scope.modality");
  s.task = require_json_string(j.at("task"), "scope.task");
  s.architecture = require_json_string(j.at("architecture"), "scope.architecture");
  s.representation = require_json_string(j.at("representation"), "scope.representation");
  s.metric = require_json_string(j.at("metric"), "scope.metric");
  s.unit = require_json_string(j.at("unit"), "scope.unit");
  s.budget = require_json_string(j.at("budget"), "scope.budget");
  s.stage = require_json_string(j.at("stage"), "scope.stage");
  s.anchor = require_json_string(j.at("anchor"), "scope.anchor");
  s.reference = require_json_string(j.at("reference"), "scope.reference");
  s.challenger = require_json_string(j.at("challenger"), "scope.challenger");
  validate_learner_scope(s);
  return s;
}

nlohmann::json emit_scope_json(const LearnerScope& s) {
  return nlohmann::json{
      {"modality", s.modality},
      {"task", s.task},
      {"architecture", s.architecture},
      {"representation", s.representation},
      {"metric", s.metric},
      {"unit", s.unit},
      {"budget", s.budget},
      {"stage", s.stage},
      {"anchor", s.anchor},
      {"reference", s.reference},
      {"challenger", s.challenger},
  };
}

std::pair<std::int64_t, std::int64_t> sum_path_steps_checked(const std::vector<LearnerStepDelta>& steps) {
  if (steps.empty() || steps.size() > kAtlasLearnerMaxSteps) {
    throw std::invalid_argument("Invalid learner record: steps count must be in [1, 256]");
  }
  std::int64_t x = 0;
  std::int64_t y = 0;
  for (const auto& step : steps) {
    x += check_int_range(step.dx, -kAtlasLearnerMax, kAtlasLearnerMax, "dx");
    y += check_int_range(step.dy, -kAtlasLearnerMax, kAtlasLearnerMax, "dy");
  }
  check_int_range(x, -kAtlasLearnerMax, kAtlasLearnerMax, "path_delta.x");
  check_int_range(y, -kAtlasLearnerMax, kAtlasLearnerMax, "path_delta.y");
  return {x, y};
}

}  // namespace

bool is_valid_learner_identifier(std::string_view value) noexcept {
  if (value.empty() || value.size() > 64u) {
    return false;
  }
  auto is_alnum_ascii = [](unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
  };
  if (!is_alnum_ascii(static_cast<unsigned char>(value[0]))) {
    return false;
  }
  for (std::size_t i = 1; i < value.size(); ++i) {
    const auto c = static_cast<unsigned char>(value[i]);
    if (!is_alnum_ascii(c) && c != '_' && c != '.' && c != '-') {
      return false;
    }
  }
  return true;
}

void validate_learner_scope(const LearnerScope& scope) {
  const std::array<std::string_view, kAtlasLearnerScopeKeyCount> vals = {
      scope.modality,       scope.task,   scope.architecture, scope.representation,
      scope.metric,         scope.unit,   scope.budget,       scope.stage,
      scope.anchor,         scope.reference, scope.challenger,
  };
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (!is_valid_learner_identifier(vals[i])) {
      throw std::invalid_argument(std::string("Invalid learner record: invalid scope identifier for ") +
                                  std::string(kScopeKeys[i]));
    }
  }
  if (scope.reference == scope.challenger) {
    throw std::invalid_argument("Invalid learner record: reference and challenger must differ");
  }
}

LearnerCell build_learner_cell(const LearnerScope& scope,
                               const std::vector<LearnerSampleInput>& samples) {
  validate_learner_scope(scope);
  if (samples.size() > kAtlasLearnerMaxSamples) {
    throw std::invalid_argument("Invalid learner record: more than 256 samples");
  }

  std::unordered_set<std::int64_t> seen_seeds;
  seen_seeds.reserve(samples.size());

  LearnerCell out;
  out.schema = std::string(kAtlasLearnerSchema);
  out.scope = scope;
  out.samples.reserve(samples.size());

  bool positive = false;
  bool negative = false;
  std::optional<std::int64_t> floor_val;

  for (const auto& raw : samples) {
    const std::int64_t seed = check_int_range(raw.seed, 0, kAtlasLearnerMax, "seed");
    if (!seen_seeds.insert(seed).second) {
      throw std::invalid_argument("Invalid learner record: duplicate seed");
    }
    const std::int64_t x = check_int_range(raw.x, -kAtlasLearnerMax, kAtlasLearnerMax, "x");
    const std::int64_t y = check_int_range(raw.y, -kAtlasLearnerMax, kAtlasLearnerMax, "y");
    const std::int64_t net = x - y;
    const std::int64_t gain = std::max<std::int64_t>(x, 0) + std::max<std::int64_t>(-y, 0);
    const std::int64_t tax = std::max<std::int64_t>(y, 0) + std::max<std::int64_t>(-x, 0);

    out.samples.push_back(LearnerSampleRow{seed, x, y, net, gain, tax});
    if (net > 0) positive = true;
    if (net < 0) negative = true;
    if (!floor_val.has_value() || net < *floor_val) {
      floor_val = net;
    }
  }

  out.support = positive;
  out.opposition = negative;
  constexpr std::array<const char*, 4> kStates = {"U", "T", "F", "B"};
  out.state = kStates[static_cast<std::size_t>(positive ? 1 : 0) +
                      static_cast<std::size_t>(negative ? 2 : 0)];
  out.floor = floor_val;
  out.all_positive = floor_val.has_value() && (*floor_val > 0);
  out.certifies_zero_unknowns = false;
  return out;
}

nlohmann::json emit_learner_cell_json(const LearnerCell& cell) {
  // Re-verify invariants before emitting so corrupted structs cannot escape.
  std::vector<LearnerSampleInput> inputs;
  inputs.reserve(cell.samples.size());
  for (const auto& row : cell.samples) {
    inputs.push_back(LearnerSampleInput{row.seed, row.x, row.y});
  }
  const LearnerCell verified = build_learner_cell(cell.scope, inputs);
  if (verified != cell) {
    throw std::invalid_argument("Invalid learner record: derived cell fields inconsistent with inputs");
  }

  nlohmann::json sample_rows = nlohmann::json::array();
  for (const auto& row : verified.samples) {
    sample_rows.push_back(nlohmann::json{
        {"seed", row.seed},
        {"x", row.x},
        {"y", row.y},
        {"net", row.net},
        {"gain", row.gain},
        {"tax", row.tax},
    });
  }

  nlohmann::json floor_json = verified.floor.has_value() ? nlohmann::json(*verified.floor) : nlohmann::json(nullptr);
  return nlohmann::json{
      {"schema", verified.schema},
      {"scope", emit_scope_json(verified.scope)},
      {"samples", std::move(sample_rows)},
      {"support", verified.support},
      {"opposition", verified.opposition},
      {"state", verified.state},
      {"floor", std::move(floor_json)},
      {"all_positive", verified.all_positive},
      {"certifies_zero_unknowns", false},
  };
}

LearnerCell build_learner_cell_from_input_json(std::string_view payload) {
  const nlohmann::json root = parse_strict_integer_json(payload);
  if (!root.is_object() || root.size() != 2u || !root.contains("scope") || !root.contains("samples")) {
    throw std::invalid_argument("Invalid learner record: input must have exact keys {scope, samples}");
  }
  const LearnerScope scope = parse_scope_json(root.at("scope"));
  const auto& samples_j = root.at("samples");
  if (!samples_j.is_array() || samples_j.size() > kAtlasLearnerMaxSamples) {
    throw std::invalid_argument("Invalid learner record: samples must be an array of length <= 256");
  }
  std::vector<LearnerSampleInput> samples;
  samples.reserve(samples_j.size());
  for (const auto& item : samples_j) {
    if (!item.is_object() || item.size() != 3u || !item.contains("seed") || !item.contains("x") ||
        !item.contains("y")) {
      throw std::invalid_argument("Invalid learner record: sample must have exact keys {seed, x, y}");
    }
    samples.push_back(LearnerSampleInput{
        require_json_int(item.at("seed"), 0, kAtlasLearnerMax, "seed"),
        require_json_int(item.at("x"), -kAtlasLearnerMax, kAtlasLearnerMax, "x"),
        require_json_int(item.at("y"), -kAtlasLearnerMax, kAtlasLearnerMax, "y"),
    });
  }
  return build_learner_cell(scope, samples);
}

LearnerCell decode_learner_cell_json(std::string_view payload) {
  const nlohmann::json value = parse_strict_integer_json(payload);
  if (!value.is_object() || value.size() != 9u) {
    throw std::invalid_argument("Invalid learner record: root must be an object with 9 keys");
  }
  constexpr std::array<const char*, 9> kRootKeys = {
      "schema", "scope", "samples", "support", "opposition",
      "state",  "floor", "all_positive", "certifies_zero_unknowns",
  };
  for (const char* k : kRootKeys) {
    if (!value.contains(k)) {
      throw std::invalid_argument(std::string("Invalid learner record: missing key ") + k);
    }
  }

  // Enforce strict literal JSON types before recomputing.
  if (require_json_string(value.at("schema"), "schema") != kAtlasLearnerSchema) {
    throw std::invalid_argument("Invalid learner record: schema must be atlas.learner.v1");
  }
  (void)require_json_bool(value.at("support"), "support");
  (void)require_json_bool(value.at("opposition"), "opposition");
  (void)require_json_bool(value.at("all_positive"), "all_positive");
  if (require_json_bool(value.at("certifies_zero_unknowns"), "certifies_zero_unknowns") != false) {
    throw std::invalid_argument("Invalid learner record: certifies_zero_unknowns must be false");
  }
  (void)require_json_string(value.at("state"), "state");
  if (!value.at("floor").is_null()) {
    (void)require_json_int(value.at("floor"), -2 * kAtlasLearnerMax, 2 * kAtlasLearnerMax, "floor");
  }

  const LearnerScope scope = parse_scope_json(value.at("scope"));
  const auto& samples_j = value.at("samples");
  if (!samples_j.is_array() || samples_j.size() > kAtlasLearnerMaxSamples) {
    throw std::invalid_argument("Invalid learner record: samples must be array <= 256");
  }

  std::vector<LearnerSampleInput> raw_samples;
  raw_samples.reserve(samples_j.size());
  for (const auto& r : samples_j) {
    if (!r.is_object() || r.size() != 6u || !r.contains("seed") || !r.contains("x") ||
        !r.contains("y") || !r.contains("net") || !r.contains("gain") || !r.contains("tax")) {
      throw std::invalid_argument("Invalid learner record: sample row must have 6 keys");
    }
    const std::int64_t seed = require_json_int(r.at("seed"), 0, kAtlasLearnerMax, "seed");
    const std::int64_t x = require_json_int(r.at("x"), -kAtlasLearnerMax, kAtlasLearnerMax, "x");
    const std::int64_t y = require_json_int(r.at("y"), -kAtlasLearnerMax, kAtlasLearnerMax, "y");
    (void)require_json_int(r.at("net"), -2 * kAtlasLearnerMax, 2 * kAtlasLearnerMax, "net");
    (void)require_json_int(r.at("gain"), 0, 2 * kAtlasLearnerMax, "gain");
    (void)require_json_int(r.at("tax"), 0, 2 * kAtlasLearnerMax, "tax");
    raw_samples.push_back(LearnerSampleInput{seed, x, y});
  }

  const LearnerCell expected = build_learner_cell(scope, raw_samples);
  const nlohmann::json expected_json = emit_learner_cell_json(expected);
  // Canonical sorted-key serialized equality mirrors Python's json.dumps(..., sort_keys=True).
  if (value.dump() != expected_json.dump()) {
    throw std::invalid_argument("Invalid learner record: derived fields do not match recomputed cell");
  }
  return expected;
}

std::int64_t learner_room(std::int64_t replay,
                          std::int64_t capture,
                          std::int64_t restore,
                          std::int64_t probes) {
  const std::int64_t r = check_int_range(replay, 0, kAtlasLearnerMax, "replay");
  const std::int64_t c = check_int_range(capture, 0, kAtlasLearnerMax, "capture");
  const std::int64_t s = check_int_range(restore, 0, kAtlasLearnerMax, "restore");
  const std::int64_t p = check_int_range(probes, 0, kAtlasLearnerMax, "probes");
  return r - (c + s + p);
}

LearnerCell learner_path_delta(const LearnerScope& scope,
                               std::int64_t seed,
                               const std::vector<LearnerStepDelta>& steps) {
  const auto [x, y] = sum_path_steps_checked(steps);
  return build_learner_cell(scope, {LearnerSampleInput{seed, x, y}});
}

LearnerCell learner_path_delta_from_input_json(std::string_view payload) {
  const nlohmann::json root = parse_strict_integer_json(payload);
  if (!root.is_object() || root.size() != 3u || !root.contains("scope") || !root.contains("seed") ||
      !root.contains("steps")) {
    throw std::invalid_argument("Invalid learner record: path_delta input requires {scope, seed, steps}");
  }
  const LearnerScope scope = parse_scope_json(root.at("scope"));
  const std::int64_t seed = require_json_int(root.at("seed"), 0, kAtlasLearnerMax, "seed");
  const auto& steps_j = root.at("steps");
  if (!steps_j.is_array() || steps_j.empty() || steps_j.size() > kAtlasLearnerMaxSteps) {
    throw std::invalid_argument("Invalid learner record: steps must be array of length [1, 256]");
  }
  std::vector<LearnerStepDelta> steps;
  steps.reserve(steps_j.size());
  for (const auto& st : steps_j) {
    if (!st.is_object() || st.size() != 2u || !st.contains("dx") || !st.contains("dy")) {
      throw std::invalid_argument("Invalid learner record: each step requires exact keys {dx, dy}");
    }
    steps.push_back(LearnerStepDelta{
        require_json_int(st.at("dx"), -kAtlasLearnerMax, kAtlasLearnerMax, "dx"),
        require_json_int(st.at("dy"), -kAtlasLearnerMax, kAtlasLearnerMax, "dy"),
    });
  }
  return learner_path_delta(scope, seed, steps);
}

std::vector<LearnerCell> canonical_learner_fixtures() {
  auto make_scope = [](const char* stage) {
    return LearnerScope{
        "synthetic", "comparison", "demo", "counts", "size", "bytes",
        "fixed",     stage,        "fixture", "A",   "B",
    };
  };
  return {
      build_learner_cell(make_scope("s0"), {{0, 5, 3}, {1, 4, 1}}),
      build_learner_cell(make_scope("s1"), {{0, 1, 5}}),
      build_learner_cell(make_scope("s2"), {{0, 4, 1}, {1, -2, -1}}),
      build_learner_cell(make_scope("s3"), {}),
      build_learner_cell(make_scope("s4"), {{0, 0, 0}}),
      build_learner_cell(make_scope("s5"), {{0, 1, 1}, {1, 5, 1}}),
  };
}

LearnerSession::LearnerSession(const LearnerSessionConfig& config)
    : cfg_(config),
      session_id_(g_next_session_id.fetch_add(1u, std::memory_order_relaxed)),
      enabled_(config.enabled) {
  (void)check_int_range(cfg_.ttl, 1, kAtlasLearnerMax, "ttl");
  (void)check_int_range(cfg_.capacity, 2, static_cast<std::int64_t>(kAtlasLearnerMaxSamples), "capacity");
  (void)check_int_range(cfg_.confirmations, 2, cfg_.capacity, "confirmations");
  (void)check_int_range(cfg_.reserve, 0, kAtlasLearnerMax, "reserve");
}

void LearnerSession::clear_locked() noexcept {
  fixed_.reset();
  pending_ = LearnerTicket{};
  last_tick_ = -1;
  last_witness_ = -1;
  signs_.clear();
}

void LearnerSession::reset(bool enabled) {
  std::lock_guard<std::mutex> lock(mu_);
  clear_locked();
  enabled_ = enabled;
}

bool LearnerSession::enabled() const {
  std::lock_guard<std::mutex> lock(mu_);
  return enabled_;
}

std::size_t LearnerSession::retained_sign_count() const {
  std::lock_guard<std::mutex> lock(mu_);
  return signs_.size();
}

bool LearnerSession::has_pending_ticket() const {
  std::lock_guard<std::mutex> lock(mu_);
  return pending_.valid();
}

std::pair<std::string, LearnerTicket> LearnerSession::begin(const LearnerScope& scope,
                                                            std::int64_t tick,
                                                            std::string_view reference,
                                                            std::string_view challenger) {
  std::lock_guard<std::mutex> lock(mu_);
  pending_ = LearnerTicket{};
  if (!enabled_) {
    return {std::string(reference), LearnerTicket{}};
  }
  validate_learner_scope(scope);
  const std::int64_t checked_tick = check_int_range(tick, 0, kAtlasLearnerMax, "tick");
  if (checked_tick <= last_tick_) {
    throw std::invalid_argument("Invalid learner record: tick must strictly increase");
  }
  if (!fixed_.has_value() || !(*fixed_ == scope)) {
    signs_.clear();
    last_witness_ = -1;
  }
  fixed_ = scope;
  last_tick_ = checked_tick;
  while (!signs_.empty() && (checked_tick - signs_.front().first) > cfg_.ttl) {
    signs_.pop_front();
  }
  const bool eligible =
      static_cast<std::int64_t>(signs_.size()) >= cfg_.confirmations &&
      std::all_of(signs_.begin(), signs_.end(), [](const auto& entry) { return entry.second; });
  pending_ = LearnerTicket{session_id_, ++next_nonce_};
  return {std::string(eligible ? challenger : reference), pending_};
}

bool LearnerSession::observe(LearnerTicket ticket,
                             std::int64_t witness,
                             std::int64_t x,
                             std::int64_t y,
                             bool confirmed) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!enabled_ || !ticket.valid() || !(ticket == pending_)) {
    return false;
  }
  pending_ = LearnerTicket{};
  if (!confirmed) {
    return false;
  }
  const std::int64_t checked_witness = check_int_range(witness, 0, kAtlasLearnerMax, "witness");
  if (checked_witness <= last_witness_) {
    return false;
  }
  const std::int64_t cx = check_int_range(x, -kAtlasLearnerMax, kAtlasLearnerMax, "x");
  const std::int64_t cy = check_int_range(y, -kAtlasLearnerMax, kAtlasLearnerMax, "y");
  const std::int64_t net = cx - cy;
  if (signs_.size() == static_cast<std::size_t>(cfg_.capacity)) {
    signs_.pop_front();
  }
  signs_.emplace_back(last_tick_, net > cfg_.reserve);
  last_witness_ = checked_witness;
  return true;
}

bool LearnerSession::observe_path_delta(LearnerTicket ticket,
                                        std::int64_t witness,
                                        const std::vector<LearnerStepDelta>& steps,
                                        bool confirmed) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!enabled_ || !ticket.valid() || !(ticket == pending_)) {
    return false;
  }
  pending_ = LearnerTicket{};
  if (!confirmed) {
    return false;
  }
  const std::int64_t checked_witness = check_int_range(witness, 0, kAtlasLearnerMax, "witness");
  if (checked_witness <= last_witness_) {
    return false;
  }
  const auto [x, y] = sum_path_steps_checked(steps);
  const std::int64_t net = x - y;
  if (signs_.size() == static_cast<std::size_t>(cfg_.capacity)) {
    signs_.pop_front();
  }
  signs_.emplace_back(last_tick_, net > cfg_.reserve);
  last_witness_ = checked_witness;
  return true;
}

std::string_view to_string(LearnerConsumer consumer) noexcept {
  switch (consumer) {
    case LearnerConsumer::Ingine:
      return "ingine";
    case LearnerConsumer::OmniByAtlas:
      return "omni_by_atlas";
    case LearnerConsumer::ZeroChrome:
      return "zerochrome";
  }
  return "ingine";
}

LearnerConsumer parse_learner_consumer(std::string_view name) {
  if (name == "ingine") return LearnerConsumer::Ingine;
  if (name == "omni" || name == "omni_by_atlas") return LearnerConsumer::OmniByAtlas;
  if (name == "zerochrome" || name == "zero_chrome") return LearnerConsumer::ZeroChrome;
  throw std::invalid_argument("Unknown learner consumer: " + std::string(name));
}

LearnerScope default_consumer_learner_scope(LearnerConsumer consumer) {
  switch (consumer) {
    case LearnerConsumer::Ingine:
      return LearnerScope{
          "text",        "decode_route", "ingine",       "counts",
          "latency_net", "us",           "fixed",        "ephemeral_probe",
          "ingine_v1",   "baseline_path","candidate_path",
      };
    case LearnerConsumer::OmniByAtlas:
      return LearnerScope{
          "multimodal",    "authoring_route", "omni_by_atlas",     "counts",
          "frame_budget",  "us",              "fixed",             "ephemeral_probe",
          "omni_v1",       "baseline_pipeline","candidate_pipeline",
      };
    case LearnerConsumer::ZeroChrome:
      return LearnerScope{
          "browser_ui",    "ephemeral_runtime", "zerochrome",    "counts",
          "turn_budget",   "us",                "fixed",         "ephemeral_probe",
          "zerochrome_v1", "baseline_route",    "ephemeral_route",
      };
  }
  return default_consumer_learner_scope(LearnerConsumer::Ingine);
}

EphemeralRuntimeAdapter::EphemeralRuntimeAdapter(LearnerConsumer consumer,
                                                 std::string context_id,
                                                 const LearnerSessionConfig& config)
    : consumer_(consumer), context_id_(std::move(context_id)), session_(config) {
  if (!is_valid_learner_identifier(context_id_)) {
    throw std::invalid_argument("Invalid learner context_id: must be ASCII identifier [1..64]");
  }
}

std::pair<std::string, LearnerTicket> EphemeralRuntimeAdapter::begin(const LearnerScope& scope,
                                                                     std::int64_t tick,
                                                                     std::string_view reference,
                                                                     std::string_view challenger) {
  return session_.begin(scope, tick, reference, challenger);
}

bool EphemeralRuntimeAdapter::observe(LearnerTicket ticket,
                                      std::int64_t witness,
                                      std::int64_t x,
                                      std::int64_t y,
                                      bool confirmed) {
  return session_.observe(ticket, witness, x, y, confirmed);
}

bool EphemeralRuntimeAdapter::observe_path_delta(LearnerTicket ticket,
                                                 std::int64_t witness,
                                                 const std::vector<LearnerStepDelta>& steps,
                                                 bool confirmed) {
  return session_.observe_path_delta(ticket, witness, steps, confirmed);
}

void EphemeralRuntimeAdapter::on_disconnect() { session_.reset(false); }
void EphemeralRuntimeAdapter::on_replace() { session_.reset(false); }
void EphemeralRuntimeAdapter::reset(bool enabled) { session_.reset(enabled); }

EphemeralAdapterStatus EphemeralRuntimeAdapter::status() const {
  return EphemeralAdapterStatus{
      std::string(to_string(consumer_)),
      context_id_,
      session_.enabled(),
      false,
      session_.has_pending_ticket(),
      session_.retained_sign_count(),
      "none",
      false,
  };
}

nlohmann::json run_learner_ephemeral_probe(LearnerConsumer consumer, bool enabled) {
  const LearnerScope scope = default_consumer_learner_scope(consumer);
  const std::string ctx_id = std::string(to_string(consumer)) + "_ctx_0";
  const std::vector<LearnerStepDelta> pivot_steps = {{1, 4}, {7, 2}};

  const LearnerCell step1_cell = learner_path_delta(scope, 1, {pivot_steps[0]});
  const LearnerCell full_pivot_cell = learner_path_delta(scope, 1, pivot_steps);

  LearnerSessionConfig cfg;
  cfg.ttl = 4;
  cfg.capacity = 3;
  cfg.confirmations = 2;
  cfg.reserve = 0;
  cfg.enabled = enabled;

  EphemeralRuntimeAdapter adapter(consumer, ctx_id, cfg);
  const auto [pick0, t0] = adapter.begin(scope, 0, scope.reference, scope.challenger);
  const bool obs0 = adapter.observe_path_delta(t0, 1, pivot_steps, true);

  const auto [pick1, t1] = adapter.begin(scope, 1, scope.reference, scope.challenger);
  const bool obs1 = adapter.observe_path_delta(t1, 2, pivot_steps, true);

  const auto [pick2, t2] = adapter.begin(scope, 2, scope.reference, scope.challenger);
  const std::size_t signs_before_contradiction = adapter.status().retained_sign_count;

  // Negative/contradictory observation causes immediate abstention back to reference.
  const bool obs2 = adapter.observe(t2, 3, 1, 5, true);
  const auto [pick3, t3] = adapter.begin(scope, 3, scope.reference, scope.challenger);
  (void)t3;

  adapter.on_disconnect();
  const EphemeralAdapterStatus after_disconnect = adapter.status();

  return nlohmann::json{
      {"probe_schema", "atlas.learner.ephemeral_probe.v1"},
      {"wire_schema", std::string(kAtlasLearnerSchema)},
      {"upstream_snapshot", "snap-a7084b10c7548b4a84eda1bc"},
      {"consumer", std::string(to_string(consumer))},
      {"context_id", ctx_id},
      {"enabled_requested", enabled},
      {"default_enabled", false},
      {"live_traffic_activation", false},
      {"persistence", "none"},
      {"external_api_calls", 0},
      {"gpu_count", 0},
      {"certifies_zero_unknowns", false},
      {"cache_room_demo", learner_room(8, 1, 2, 4)},
      {"step1_pivot_cell", emit_learner_cell_json(step1_cell)},
      {"full_pivot_cell", emit_learner_cell_json(full_pivot_cell)},
      {"trace",
       {
           {"tick0_choice", pick0},
           {"tick0_observed", obs0},
           {"tick1_choice", pick1},
           {"tick1_observed", obs1},
           {"tick2_choice_after_2_confirmations", pick2},
           {"retained_signs_at_tick2", signs_before_contradiction},
           {"tick2_contradiction_observed", obs2},
           {"tick3_choice_after_contradiction", pick3},
           {"post_disconnect_enabled", after_disconnect.enabled},
           {"post_disconnect_retained_signs", after_disconnect.retained_sign_count},
           {"post_disconnect_has_pending_ticket", after_disconnect.has_pending_ticket},
       }},
  };
}

}  // namespace ingine::wave37
