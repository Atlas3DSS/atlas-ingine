#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace ingine::wave37 {

inline constexpr std::string_view kAtlasLearnerSchema = "atlas.learner.v1";
inline constexpr std::int64_t kAtlasLearnerMax = 2147483647LL;
inline constexpr std::size_t kAtlasLearnerMaxSamples = 256u;
inline constexpr std::size_t kAtlasLearnerMaxSteps = 256u;
inline constexpr std::size_t kAtlasLearnerMaxPayloadBytes = 131072u;
inline constexpr std::size_t kAtlasLearnerScopeKeyCount = 11u;

struct LearnerScope {
  std::string modality;
  std::string task;
  std::string architecture;
  std::string representation;
  std::string metric;
  std::string unit;
  std::string budget;
  std::string stage;
  std::string anchor;
  std::string reference;
  std::string challenger;

  bool operator==(const LearnerScope& other) const = default;
};

struct LearnerSampleInput {
  std::int64_t seed = 0;
  std::int64_t x = 0;
  std::int64_t y = 0;
};

struct LearnerSampleRow {
  std::int64_t seed = 0;
  std::int64_t x = 0;
  std::int64_t y = 0;
  std::int64_t net = 0;
  std::int64_t gain = 0;
  std::int64_t tax = 0;

  bool operator==(const LearnerSampleRow& other) const = default;
};

struct LearnerStepDelta {
  std::int64_t dx = 0;
  std::int64_t dy = 0;
};

struct LearnerCell {
  std::string schema = std::string(kAtlasLearnerSchema);
  LearnerScope scope;
  std::vector<LearnerSampleRow> samples;
  bool support = false;
  bool opposition = false;
  std::string state = "U";
  std::optional<std::int64_t> floor;
  bool all_positive = false;
  bool certifies_zero_unknowns = false;

  bool operator==(const LearnerCell& other) const = default;
};

// Validates ^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$ using explicit ASCII byte ranges.
bool is_valid_learner_identifier(std::string_view value) noexcept;

// Throws std::invalid_argument on any invalid identifier or reference == challenger.
void validate_learner_scope(const LearnerScope& scope);

// Computes an atlas.learner.v1 cell using exact int64 intermediate arithmetic.
LearnerCell build_learner_cell(const LearnerScope& scope,
                               const std::vector<LearnerSampleInput>& samples);

// Serializes a validated LearnerCell into canonical atlas.learner.v1 JSON
// (support/opposition/all_positive/certifies_zero_unknowns are literal JSON booleans).
nlohmann::json emit_learner_cell_json(const LearnerCell& cell);

// Parses and validates raw input JSON {"scope": {...}, "samples": [{"seed","x","y"}, ...]}.
// Rejects duplicate keys, floats, out-of-range integers, and non-conforming scopes.
LearnerCell build_learner_cell_from_input_json(std::string_view payload);

// Strictly validates a complete atlas.learner.v1 JSON payload by rejecting duplicate keys,
// floats, non-integer numbers, trailing data, and recomputing every derived field.
LearnerCell decode_learner_cell_json(std::string_view payload);

// Remaining budget after cache capture/restore/probe costs in one caller-defined unit.
std::int64_t learner_room(std::int64_t replay,
                          std::int64_t capture,
                          std::int64_t restore,
                          std::int64_t probes);

// Sums paired, non-overlapping path increments (dx, dy) in int64 and builds a 1-sample cell.
LearnerCell learner_path_delta(const LearnerScope& scope,
                               std::int64_t seed,
                               const std::vector<LearnerStepDelta>& steps);

// Parses {"scope": {...}, "seed": int, "steps": [{"dx": int, "dy": int}, ...]} strictly.
LearnerCell learner_path_delta_from_input_json(std::string_view payload);

// Returns the 6 canonical synthetic fixtures matching chemistry snap-a7084b10c7548b4a84eda1bc.
std::vector<LearnerCell> canonical_learner_fixtures();

struct LearnerSessionConfig {
  std::int64_t ttl = 8;
  std::int64_t capacity = 4;
  std::int64_t confirmations = 2;
  std::int64_t reserve = 0;
  bool enabled = false;  // Disabled by default: zero live activation unless caller opts in.
};

struct LearnerTicket {
  std::uint64_t session_id = 0;
  std::uint64_t nonce = 0;

  bool valid() const noexcept { return session_id != 0 && nonce != 0; }
  bool operator==(const LearnerTicket& other) const = default;
};

// Ephemeral, memory-only, non-copyable, non-serializable session-local selector.
// Retains ONLY bounded (tick, positive_above_reserve) sign pairs; stores zero raw samples or text.
class LearnerSession {
 public:
  explicit LearnerSession(const LearnerSessionConfig& config);
  ~LearnerSession() = default;

  LearnerSession(const LearnerSession&) = delete;
  LearnerSession& operator=(const LearnerSession&) = delete;
  LearnerSession(LearnerSession&&) = delete;
  LearnerSession& operator=(LearnerSession&&) = delete;

  void reset(bool enabled = false);
  bool enabled() const;
  std::size_t retained_sign_count() const;
  bool has_pending_ticket() const;

  // Decide before observing. Any new begin() immediately invalidates a prior unconsumed ticket.
  // When disabled, returns {reference, invalid ticket} without mutating state or validating scope/tick.
  std::pair<std::string, LearnerTicket> begin(const LearnerScope& scope,
                                              std::int64_t tick,
                                              std::string_view reference,
                                              std::string_view challenger);

  // Records one confirmed paired observation against the active one-shot ticket.
  bool observe(LearnerTicket ticket,
               std::int64_t witness,
               std::int64_t x,
               std::int64_t y,
               bool confirmed);

  // Consumes paired multi-step increments (pivot vs straight) and records whole-path signed net.
  bool observe_path_delta(LearnerTicket ticket,
                          std::int64_t witness,
                          const std::vector<LearnerStepDelta>& steps,
                          bool confirmed);

 private:
  void clear_locked() noexcept;

  LearnerSessionConfig cfg_;
  std::uint64_t session_id_ = 0;
  mutable std::mutex mu_;
  bool enabled_ = false;
  std::optional<LearnerScope> fixed_;
  std::int64_t last_tick_ = -1;
  std::int64_t last_witness_ = -1;
  std::uint64_t next_nonce_ = 0;
  LearnerTicket pending_;
  std::deque<std::pair<std::int64_t, bool>> signs_;
};

enum class LearnerConsumer {
  Ingine,
  OmniByAtlas,
  ZeroChrome,
};

std::string_view to_string(LearnerConsumer consumer) noexcept;
LearnerConsumer parse_learner_consumer(std::string_view name);
LearnerScope default_consumer_learner_scope(LearnerConsumer consumer);

struct EphemeralAdapterStatus {
  std::string consumer;
  std::string context_id;
  bool enabled = false;
  bool live_traffic_activation = false;
  bool has_pending_ticket = false;
  std::size_t retained_sign_count = 0;
  std::string persistence = "none";
  bool certifies_zero_unknowns = false;
};

// Consumer-scoped ephemeral runtime adapter for Ingine, Omni by Atlas, and ZeroChrome.
// Starts disabled, performs zero logging/persistence, and drops all evidence on disconnect/replace/reset.
class EphemeralRuntimeAdapter {
 public:
  EphemeralRuntimeAdapter(LearnerConsumer consumer,
                          std::string context_id,
                          const LearnerSessionConfig& config = {});

  EphemeralRuntimeAdapter(const EphemeralRuntimeAdapter&) = delete;
  EphemeralRuntimeAdapter& operator=(const EphemeralRuntimeAdapter&) = delete;

  std::pair<std::string, LearnerTicket> begin(const LearnerScope& scope,
                                              std::int64_t tick,
                                              std::string_view reference,
                                              std::string_view challenger);
  bool observe(LearnerTicket ticket,
               std::int64_t witness,
               std::int64_t x,
               std::int64_t y,
               bool confirmed);
  bool observe_path_delta(LearnerTicket ticket,
                          std::int64_t witness,
                          const std::vector<LearnerStepDelta>& steps,
                          bool confirmed);

  void on_disconnect();
  void on_replace();
  void reset(bool enabled = false);

  EphemeralAdapterStatus status() const;

 private:
  LearnerConsumer consumer_;
  std::string context_id_;
  LearnerSession session_;
};

// Deterministic offline verification probe for Ingine, Omni by Atlas, and ZeroChrome.
// Default enabled=false (identity); zero live traffic activation; embeds strict atlas.learner.v1 cells.
nlohmann::json run_learner_ephemeral_probe(LearnerConsumer consumer, bool enabled = false);

}  // namespace ingine::wave37
