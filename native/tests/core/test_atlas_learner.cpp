#include "ingine/atlas_learner.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

using namespace ingine::wave37;

template <typename Fn>
void expect_throws(Fn&& fn, const char* label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  if (!threw) {
    std::cerr << "FAIL: expected std::invalid_argument for: " << label << '\n';
    std::abort();
  }
}

LearnerScope fixture_scope() {
  return LearnerScope{
      "synthetic", "comparison", "demo", "counts", "size", "bytes",
      "fixed",     "s0",         "fixture", "A",   "B",
  };
}

LearnerSessionConfig make_test_cfg(std::int64_t confirmations = 2, std::int64_t reserve = 0, bool enabled = true) {
  LearnerSessionConfig cfg;
  cfg.ttl = 4;
  cfg.capacity = 3;
  cfg.confirmations = confirmations;
  cfg.reserve = reserve;
  cfg.enabled = enabled;
  return cfg;
}

void test_pivot_increments() {
  const auto scope = fixture_scope();
  const std::vector<LearnerStepDelta> steps = {{1, 4}, {7, 2}};
  const auto step1 = learner_path_delta(scope, 1, {steps[0]});
  assert(step1.floor.has_value() && *step1.floor == -3);
  assert(step1.state == "F");
  assert(step1.support == false && step1.opposition == true && step1.all_positive == false);

  const auto full = learner_path_delta(scope, 1, steps);
  assert(full.floor.has_value() && *full.floor == 2);
  assert(full.state == "T");
  assert(full.support == true && full.opposition == false && full.all_positive == true);

  std::vector<LearnerStepDelta> zero_steps = steps;
  zero_steps.push_back({0, 2});
  const auto zero_net = learner_path_delta(scope, 1, zero_steps);
  assert(zero_net.state == "U");
  assert(zero_net.floor.has_value() && *zero_net.floor == 0);
  assert(zero_net.all_positive == false);

  expect_throws([&]() { (void)learner_path_delta(scope, 1, {{kAtlasLearnerMax, 0}, {kAtlasLearnerMax, 0}}); },
                "path_delta overflow > MAX");
  expect_throws([&]() { (void)learner_path_delta(scope, 1, {}); }, "path_delta empty steps");
  std::vector<LearnerStepDelta> too_many(257, {0, 0});
  expect_throws([&]() { (void)learner_path_delta(scope, 1, too_many); }, "path_delta > 256 steps");
}

void test_wire_and_fixtures() {
  const auto fixtures = canonical_learner_fixtures();
  assert(fixtures.size() == 6u);
  const std::array<const char*, 6> expected_states = {"T", "F", "B", "U", "U", "T"};
  const std::array<bool, 6> expected_all_pos = {true, false, false, false, false, false};

  for (std::size_t i = 0; i < fixtures.size(); ++i) {
    const nlohmann::json j = emit_learner_cell_json(fixtures[i]);
    // Literal JSON bool enforcement (preflight compatibility catch).
    assert(j.at("support").is_boolean());
    assert(j.at("opposition").is_boolean());
    assert(j.at("all_positive").is_boolean());
    assert(j.at("certifies_zero_unknowns").is_boolean() && j.at("certifies_zero_unknowns").get<bool>() == false);
    assert(j.at("state").get<std::string>() == expected_states[i]);
    assert(j.at("all_positive").get<bool>() == expected_all_pos[i]);

    const LearnerCell decoded = decode_learner_cell_json(j.dump());
    assert(decoded == fixtures[i]);
  }
  // Fixture s3 empty -> floor is null; s4 zero -> floor 0, U; s5 mixed 0 and +4 -> T, floor 0, all_positive false.
  assert(!fixtures[3].floor.has_value());
  assert(fixtures[4].floor.has_value() && *fixtures[4].floor == 0 && fixtures[4].state == "U");
  assert(fixtures[5].floor.has_value() && *fixtures[5].floor == 0 && fixtures[5].state == "T" &&
         fixtures[5].support == true && fixtures[5].opposition == false && fixtures[5].all_positive == false);
}

void test_exact_bounds() {
  const auto scope = fixture_scope();
  const auto extreme = build_learner_cell(scope, {{kAtlasLearnerMax, kAtlasLearnerMax, -kAtlasLearnerMax}});
  assert(extreme.floor.has_value() && *extreme.floor == 2LL * kAtlasLearnerMax);
  assert(extreme.samples[0].gain == 2LL * kAtlasLearnerMax);
  assert(extreme.samples[0].tax == 0);
  assert(extreme.all_positive == true);

  const std::array<std::int64_t, 3> vals = {-kAtlasLearnerMax, 0, kAtlasLearnerMax};
  for (const std::int64_t i : vals) {
    for (const std::int64_t j : vals) {
      const auto row = build_learner_cell(scope, {{0, i, j}}).samples[0];
      assert(row.net == row.gain - row.tax);
      assert(row.gain >= 0 && row.tax >= 0);
      assert(row.net == i - j);
    }
  }
}

void test_reject_mutation() {
  const nlohmann::json base = emit_learner_cell_json(canonical_learner_fixtures()[0]);
  const std::string raw = base.dump();

  // Duplicate key at root.
  {
    const auto pos = raw.find("\"scope\":");
    assert(pos != std::string::npos);
    std::string dup = raw;
    dup.insert(pos, "\"scope\":0,");
    expect_throws([&]() { (void)decode_learner_cell_json(dup); }, "duplicate root key");
  }
  // Duplicate key inside scope.
  {
    const auto pos = raw.find("\"task\":");
    assert(pos != std::string::npos);
    std::string dup = raw;
    dup.insert(pos, "\"task\":\"x\",");
    expect_throws([&]() { (void)decode_learner_cell_json(dup); }, "duplicate scope key");
  }
  // Support as integer 1 instead of literal bool true.
  {
    const auto pos = raw.find("\"support\":true");
    assert(pos != std::string::npos);
    std::string bad = raw;
    bad.replace(pos, 14, "\"support\":1");
    expect_throws([&]() { (void)decode_learner_cell_json(bad); }, "support as integer 1");
  }
  // Truncated and trailing garbage.
  expect_throws([&]() { (void)decode_learner_cell_json(raw.substr(0, raw.size() - 1)); }, "truncated json");
  expect_throws([&]() { (void)decode_learner_cell_json(raw + "[]"); }, "trailing json");
  // Float in floor.
  {
    const auto pos = raw.find("\"floor\":2");
    assert(pos != std::string::npos);
    std::string bad = raw;
    bad.replace(pos, 9, "\"floor\":2.0");
    expect_throws([&]() { (void)decode_learner_cell_json(bad); }, "float floor 2.0");
  }
  // Deep nesting rejection & payload > 131072 bytes rejection.
  {
    std::string deep(40, '[');
    deep.append(40, ']');
    expect_throws([&]() { (void)decode_learner_cell_json(deep); }, "deep nesting");
    std::string huge(kAtlasLearnerMaxPayloadBytes + 1u, ' ');
    expect_throws([&]() { (void)decode_learner_cell_json(huge); }, "payload > 131072 bytes");
  }
  // Missing each required top-level key.
  for (const auto& [k, _] : base.items()) {
    nlohmann::json bad = base;
    bad.erase(k);
    expect_throws([&]() { (void)decode_learner_cell_json(bad.dump()); }, "missing root key");
  }
  // Extra top-level key.
  {
    nlohmann::json bad = base;
    bad["extra"] = 1;
    expect_throws([&]() { (void)decode_learner_cell_json(bad.dump()); }, "extra root key");
  }
  // Bad x values: bool, null, float, out-of-range, string.
  const std::vector<nlohmann::json> bad_vals = {
      true, nullptr, 1.0, -kAtlasLearnerMax - 1LL, kAtlasLearnerMax + 1LL, "5",
  };
  for (const auto& v : bad_vals) {
    nlohmann::json bad = base;
    bad["samples"][0]["x"] = v;
    expect_throws([&]() { (void)decode_learner_cell_json(bad.dump()); }, "bad sample x");
  }
  // certifies_zero_unknowns: true rejected.
  {
    nlohmann::json bad = base;
    bad["certifies_zero_unknowns"] = true;
    expect_throws([&]() { (void)decode_learner_cell_json(bad.dump()); }, "certifies_zero_unknowns=true");
  }
}

void test_pair_scope() {
  const auto scope = fixture_scope();
  const std::vector<std::string> bad_labels = {
      "", "a/b", "u\nv", std::string(65, 'x'), "-lead", ".lead", "_lead", "\xF0\x9F\x92\xBB",
  };
  for (const auto& lbl : bad_labels) {
    LearnerScope s = scope;
    s.task = lbl;
    expect_throws([&]() { (void)build_learner_cell(s, {}); }, "invalid ASCII label");
  }
  expect_throws([&]() { (void)build_learner_cell(scope, {{1, 3, 2}, {1, 3, 2}}); }, "duplicate seed");
  expect_throws([&]() { (void)build_learner_cell(scope, {{-1, 3, 2}}); }, "negative seed");
  std::vector<LearnerSampleInput> too_many;
  for (int i = 0; i < 257; ++i) too_many.push_back({i, 3, 2});
  expect_throws([&]() { (void)build_learner_cell(scope, too_many); }, "257 samples");

  LearnerScope same_pair = scope;
  same_pair.reference = same_pair.challenger;
  expect_throws([&]() { (void)build_learner_cell(same_pair, {}); }, "reference == challenger");
}

void test_off_default_identity() {
  static_assert(!std::is_copy_constructible_v<LearnerSession>);
  static_assert(!std::is_move_constructible_v<LearnerSession>);

  LearnerSessionConfig cfg;
  cfg.ttl = 1;
  cfg.capacity = 2;
  assert(cfg.enabled == false);  // default OFF!
  LearnerSession s(cfg);
  // Even with invalid/empty scope and negative tick, disabled session returns reference & invalid ticket.
  LearnerScope invalid_scope{};
  const auto [chosen, t] = s.begin(invalid_scope, -99, "ref_obj", "cand_obj");
  assert(chosen == "ref_obj");
  assert(!t.valid());
  assert(!s.observe(t, 1, 100, 0, true));
  assert(s.retained_sign_count() == 0u);
}

void test_session_isolation() {
  const auto scope = fixture_scope();
  LearnerSession s(make_test_cfg());
  LearnerSession z(make_test_cfg());

  for (int i = 0; i < 2; ++i) {
    const auto [chosen, t] = s.begin(scope, i, "a", "b");
    assert(chosen == "a");
    assert(!z.observe(t, i, 3, 1, true));  // cross-session ticket rejected!
    assert(s.observe(t, i, 3, 1, true));
    assert(!s.observe(t, i + 1, 3, 1, true));  // one-shot ticket rejected on reuse!
  }
  assert(z.begin(scope, 2, "a", "b").first == "a");
  assert(s.begin(scope, 2, "a", "b").first == "b");

  LearnerScope other_anchor = scope;
  other_anchor.anchor = "other";
  assert(s.begin(other_anchor, 3, "a", "b").first == "a");
  assert(s.begin(scope, 4, "a", "b").first == "a");
}

void test_confirmation_and_witness() {
  const auto scope = fixture_scope();
  LearnerSession s(make_test_cfg());
  for (int i = 0; i < 3; ++i) {
    const auto [ref, t] = s.begin(scope, i, "0", "1");
    assert(ref == "0");
    // i=0 confirmed witness=1 -> true; i=1 unconfirmed -> false; i=2 reused witness=1 -> false!
    assert(s.observe(t, 1, 3, 1, i != 1) == (i == 0));
  }
  assert(s.begin(scope, 3, "0", "1").first == "0");
}

void test_time_and_reset() {
  const auto scope = fixture_scope();
  LearnerSession s(make_test_cfg());
  const auto [c0, stale] = s.begin(scope, 0, "0", "1");
  (void)c0;
  const auto [c1, fresh] = s.begin(scope, 1, "0", "1");
  (void)c1;
  assert(!s.observe(stale, 1, 1, 0, true));
  assert(s.observe(fresh, 2, 1, 0, true));
  expect_throws([&]() { (void)s.begin(scope, 1, "0", "1"); }, "non-monotonic tick");

  const auto [c2, a] = s.begin(scope, 2, "0", "1");
  (void)c2;
  assert(s.observe(a, 3, 1, 0, true));
  assert(s.begin(scope, 5, "0", "1").first == "1");  // age 5-1=4 <= ttl(4)
  const auto [choice, b] = s.begin(scope, 6, "0", "1");
  assert(choice == "0");  // age 6-1=5 > ttl(4) -> expired!

  s.reset(true);
  assert(!s.observe(b, 4, 9, 0, true));
  assert(s.begin(scope, 1, "0", "1").first == "0");
}

void test_reserve_negative_and_room() {
  const auto scope = fixture_scope();
  LearnerSession s(make_test_cfg(/*confirmations=*/3, /*reserve=*/2, /*enabled=*/true));
  for (int i = 0; i < 5; ++i) {
    const auto [pick, t] = s.begin(scope, i, "0", "1");
    assert(pick == (i == 3 ? "1" : "0"));
    assert(s.observe(t, i, 4, (i == 3 ? 2 : 1), true));
  }
  assert(learner_room(8, 1, 2, 4) == 1);
  assert(learner_room(8, 1, 2, 6) == -1);
  expect_throws([&]() { (void)learner_room(8, 1, 2, -1); }, "negative probes in room");
}

void test_consumer_ephemeral_adapters_and_zerochrome() {
  for (const auto consumer :
       {LearnerConsumer::Ingine, LearnerConsumer::OmniByAtlas, LearnerConsumer::ZeroChrome}) {
    // Default disabled probe: identity on every tick, 0 observations, 0 retained signs.
    const auto off_probe = run_learner_ephemeral_probe(consumer, false);
    assert(off_probe.at("default_enabled") == false);
    assert(off_probe.at("live_traffic_activation") == false);
    assert(off_probe.at("persistence") == "none");
    assert(off_probe.at("certifies_zero_unknowns") == false);
    assert(off_probe.at("trace").at("tick0_observed") == false);
    assert(off_probe.at("trace").at("tick2_choice_after_2_confirmations") ==
           default_consumer_learner_scope(consumer).reference);
    assert(off_probe.at("trace").at("retained_signs_at_tick2") == 0);

    // Opt-in probe: 2 confirmed pivot path_delta runs unlock challenger; contradiction abstains; disconnect wipes!
    const auto on_probe = run_learner_ephemeral_probe(consumer, true);
    assert(on_probe.at("step1_pivot_cell").at("floor") == -3);
    assert(on_probe.at("full_pivot_cell").at("floor") == 2);
    assert(on_probe.at("full_pivot_cell").at("all_positive") == true);
    assert(on_probe.at("trace").at("tick0_observed") == true);
    assert(on_probe.at("trace").at("tick1_observed") == true);
    assert(on_probe.at("trace").at("tick2_choice_after_2_confirmations") ==
           default_consumer_learner_scope(consumer).challenger);
    assert(on_probe.at("trace").at("retained_signs_at_tick2") == 2);
    assert(on_probe.at("trace").at("tick3_choice_after_contradiction") ==
           default_consumer_learner_scope(consumer).reference);
    assert(on_probe.at("trace").at("post_disconnect_enabled") == false);
    assert(on_probe.at("trace").at("post_disconnect_retained_signs") == 0);
    assert(on_probe.at("trace").at("post_disconnect_has_pending_ticket") == false);

    // Every embedded cell strictly decodes!
    (void)decode_learner_cell_json(on_probe.at("step1_pivot_cell").dump());
    (void)decode_learner_cell_json(on_probe.at("full_pivot_cell").dump());
  }

  // ZeroChrome explicit replace/disconnect lifecycle + concurrency smoke test.
  LearnerSessionConfig cfg;
  cfg.ttl = 8;
  cfg.capacity = 4;
  cfg.confirmations = 2;
  cfg.reserve = 0;
  cfg.enabled = false;
  EphemeralRuntimeAdapter zc(LearnerConsumer::ZeroChrome, "zc_tab_42", cfg);
  assert(zc.status().enabled == false);
  zc.reset(true);
  const auto scope = default_consumer_learner_scope(LearnerConsumer::ZeroChrome);
  const auto [p0, t0] = zc.begin(scope, 10, scope.reference, scope.challenger);
  assert(p0 == scope.reference);
  assert(zc.observe_path_delta(t0, 1, {{1, 4}, {7, 2}}, true));
  zc.on_replace();
  assert(zc.status().enabled == false);
  assert(zc.status().retained_sign_count == 0u);
  assert(!zc.observe(t0, 2, 10, 0, true));

  // Concurrent status/begin/observe thread-safety smoke (disabled vs enabled).
  zc.reset(true);
  std::thread t_reader([&]() {
    for (int i = 0; i < 64; ++i) {
      const auto st = zc.status();
      assert(st.persistence == "none");
      assert(st.live_traffic_activation == false);
    }
  });
  for (int i = 1; i <= 32; ++i) {
    const auto [choice, tk] = zc.begin(scope, i, scope.reference, scope.challenger);
    (void)choice;
    (void)zc.observe(tk, i, 5, 1, true);
  }
  t_reader.join();
  zc.on_disconnect();
  assert(zc.status().retained_sign_count == 0u);
}

}  // namespace

int main() {
  test_pivot_increments();
  test_wire_and_fixtures();
  test_exact_bounds();
  test_reject_mutation();
  test_pair_scope();
  test_off_default_identity();
  test_session_isolation();
  test_confirmation_and_witness();
  test_time_and_reset();
  test_reserve_negative_and_room();
  test_consumer_ephemeral_adapters_and_zerochrome();
  std::cout << "PASS: core_atlas_learner (11/11 suites, 0 GPUs, zero live activation)\n";
  return 0;
}
