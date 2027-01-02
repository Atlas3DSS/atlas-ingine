#include "ingine/jepa_seam.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ingine::wave37;

void require(bool cond, const char* msg) {
  if (!cond) {
    throw std::runtime_error(std::string("ASSERTION FAILED: ") + msg);
  }
}

template <typename Fn>
void require_throws(Fn&& fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error(std::string("EXPECTED std::invalid_argument: ") + msg);
  }
}

JepaDecision make_valid_decision(std::string_view ev) {
  JepaDecision d;
  d.modality = "image";
  d.architecture = "looped_ternary";
  d.task = "masked_prediction";
  d.reference = "ref_dense_v1";
  d.challenger = "jepa_lt_v1";
  d.evidence = std::string(ev);
  d.selected = (ev == "T") ? d.challenger : d.reference;
  d.model_sha256 = std::string(64u, 'a');
  d.receipt_sha256 = std::string(64u, 'b');
  d.live_activation = false;
  return d;
}

JepaContextInput make_valid_context() {
  JepaContextInput ctx;
  ctx.model_sha256 = std::string(64u, 'a');
  for (std::size_t i = 0; i < kJepaVisiblePatches; ++i) {
    ctx.visible[i] = static_cast<std::uint8_t>(i * 2u);  // evens 0..54
    for (std::size_t k = 0; k < kJepaPatchRgbPlanarBytes; ++k) {
      ctx.pixels[i][k] = static_cast<std::uint8_t>((i + k) & 0xffu);
    }
  }
  std::size_t q = 0;
  for (std::uint8_t id = 0; id < 64u; ++id) {
    const bool is_vis = (id % 2u == 0u) && (id / 2u < kJepaVisiblePatches);
    if (!is_vis) {
      ctx.query[q++] = id;
    }
  }
  require(q == kJepaQueryPatches, "query partition count == 36");
  return ctx;
}

void test_decision_roundtrip_and_host_pinning() {
  JepaHostTrustPins pins;
  pins.trusted_model_sha256.insert(std::string(64u, 'a'));
  pins.trusted_receipt_sha256.insert(std::string(64u, 'b'));

  for (const auto ev : {"T", "F", "B", "U"}) {
    const JepaDecision d = make_valid_decision(ev);
    const nlohmann::json j = emit_jepa_decision_json(d);
    require(j.size() == 11u, "exact 11 keys on atlas.jepa.v1");
    require(j.at("live_activation").is_boolean() && !j.at("live_activation").get<bool>(),
            "literal false live_activation");

    const JepaDecision decoded = decode_jepa_decision_json(j.dump(), &pins);
    require(decoded == d, "decision roundtrip exact");

    // Default OFF identity MUST ALWAYS select reference, even for T.
    const JepaResolution off_res = resolve_jepa_decision(decoded, pins, /*private_eval_enabled=*/false);
    require(off_res.selected == d.reference, "default-OFF always selects reference");
    require(!off_res.used_challenger, "default-OFF never uses challenger");
    require(!off_res.live_activation, "live_activation always false");

    // Opt-in eval selects challenger ONLY for T with verified pins.
    const JepaResolution on_res = resolve_jepa_decision(decoded, pins, /*private_eval_enabled=*/true);
    if (std::string_view(ev) == "T") {
      require(on_res.selected == d.challenger && on_res.used_challenger, "opt-in T selects challenger");
    } else {
      require(on_res.selected == d.reference && !on_res.used_challenger, "opt-in B/F/U selects reference");
    }
  }

  // Unpinned hash fails closed even when private_eval_enabled == true and evidence == T.
  const JepaDecision dt = make_valid_decision("T");
  JepaHostTrustPins wrong_pins;
  wrong_pins.trusted_model_sha256.insert(std::string(64u, 'f'));
  wrong_pins.trusted_receipt_sha256.insert(std::string(64u, 'b'));
  require_throws([&] { (void)decode_jepa_decision_json(emit_jepa_decision_json(dt).dump(), &wrong_pins); },
                 "reject unpinned model_sha256");
  const JepaResolution unpinned = resolve_jepa_decision(dt, wrong_pins, /*private_eval_enabled=*/true);
  require(unpinned.selected == dt.reference && !unpinned.used_challenger && !unpinned.host_pins_verified,
          "unpinned resolves fail-closed to reference");
}

void test_decision_hostile_rejections() {
  const nlohmann::json base = emit_jepa_decision_json(make_valid_decision("T"));

  // live_activation: true rejected
  {
    auto bad = base;
    bad["live_activation"] = true;
    require_throws([&] { (void)decode_jepa_decision_json(bad.dump()); }, "reject live_activation=true");
  }
  // live_activation: 0 (int instead of literal bool) rejected
  {
    auto bad = base;
    bad["live_activation"] = 0;
    require_throws([&] { (void)decode_jepa_decision_json(bad.dump()); }, "reject live_activation=0");
  }
  // Extra key (e.g. embedding leak) rejected
  {
    auto bad = base;
    bad["embeddings"] = nlohmann::json::array({1, 2, 3});
    require_throws([&] { (void)decode_jepa_decision_json(bad.dump()); }, "reject extra key");
  }
  // B/F/U selecting challenger rejected
  for (const auto ev : {"F", "B", "U"}) {
    auto bad = base;
    bad["evidence"] = ev;
    bad["selected"] = "jepa_lt_v1";
    require_throws([&] { (void)decode_jepa_decision_json(bad.dump()); }, "reject B/F/U selecting challenger");
  }
  // reference == challenger rejected
  {
    auto bad = base;
    bad["challenger"] = bad["reference"];
    bad["selected"] = bad["reference"];
    require_throws([&] { (void)decode_jepa_decision_json(bad.dump()); }, "reject reference==challenger");
  }
  // Uppercase hex SHA rejected
  {
    auto bad = base;
    bad["model_sha256"] = std::string(64u, 'A');
    require_throws([&] { (void)decode_jepa_decision_json(bad.dump()); }, "reject uppercase SHA-256");
  }
  // Duplicate JSON key rejected
  {
    const std::string dup =
        R"({"schema":"atlas.jepa.v1","schema":"atlas.jepa.v1","modality":"image","architecture":"dense","task":"masked_prediction","reference":"a","challenger":"b","evidence":"U","selected":"a","model_sha256":")" +
        std::string(64u, 'a') + R"(","receipt_sha256":")" + std::string(64u, 'b') +
        R"(","live_activation":false})";
    require_throws([&] { (void)decode_jepa_decision_json(dup); }, "reject duplicate JSON keys");
  }
  // Invalid ASCII identifier rejected
  {
    auto bad = base;
    bad["reference"] = "../escape";
    require_throws([&] { (void)decode_jepa_decision_json(bad.dump()); }, "reject path traversal id");
  }
  // Mismatched (modality, architecture) pair rejected
  {
    auto bad = base;
    bad["modality"] = "speech";
    bad["architecture"] = "dense";
    require_throws([&] { (void)decode_jepa_decision_json(bad.dump()); }, "reject (speech, dense)");
  }
  {
    auto bad = base;
    bad["modality"] = "image";
    bad["architecture"] = "speech16";
    require_throws([&] { (void)decode_jepa_decision_json(bad.dump()); }, "reject (image, speech16)");
  }
}

void test_context_partition_and_pixel_validation() {
  const JepaContextInput ctx = make_valid_context();
  const nlohmann::json j = emit_jepa_context_json(ctx);
  require(j.size() == 5u, "exact 5 keys on atlas.jepa.context.v1");

  JepaHostTrustPins pins;
  pins.trusted_model_sha256.insert(ctx.model_sha256);
  const JepaContextInput decoded = decode_jepa_context_json(j.dump(), &pins);
  require(decoded == ctx, "context roundtrip exact");

  // Overlapping visible & query rejected
  {
    auto bad = j;
    bad["query"][0] = bad["visible"][0];
    require_throws([&] { (void)decode_jepa_context_json(bad.dump()); }, "reject overlapping visible/query");
  }
  // Pixel value 256 rejected
  {
    auto bad = j;
    bad["pixels"][0][0] = 256;
    require_throws([&] { (void)decode_jepa_context_json(bad.dump()); }, "reject pixel > 255");
  }
  // Float pixel rejected
  {
    std::string s = j.dump();
    auto pos = s.find("[0,1,2");
    require(pos != std::string::npos, "find pixel row");
    s.replace(pos + 1, 1, "0.0");
    require_throws([&] { (void)decode_jepa_context_json(s); }, "reject float pixel");
  }
  // Target pixels leaked (29 rows instead of 28) rejected
  {
    auto bad = j;
    bad["pixels"].push_back(bad["pixels"][0]);
    require_throws([&] { (void)decode_jepa_context_json(bad.dump()); }, "reject >28 pixel rows");
  }
}

void test_prediction_le_f32_hash_and_cpu_seam() {
  const JepaContextInput ctx = make_valid_context();
  JepaHostTrustPins pins;
  pins.trusted_model_sha256.insert(ctx.model_sha256);

  // Verify exact known IEEE-754 little-endian SHA-256 of 4 zero bytes (0.0f):
  // sha256(b"\x00\x00\x00\x00") == df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119
  const float zero = 0.0f;
  require(hash_jepa_f32_le_buffer(&zero, 1u) ==
              "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
          "IEEE-754 LE float32 SHA-256 matches FIPS vector");

  // Reject NaN/Inf
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  require_throws([&] { (void)hash_jepa_f32_le_buffer(&nan_v, 1u); }, "reject NaN");

  int call_count = 0;
  const JepaCpuPredictorFn pred_fn = [&](const JepaContextInput& /*in*/) -> JepaCpuBuffers {
    ++call_count;
    JepaCpuBuffers b;
    b.context_f32.assign(kJepaContextFloats, 0.25f);
    b.prediction_f32.assign(kJepaPredictionFloats, -0.5f);
    return b;
  };

  // Default OFF MUST NOT invoke predictor
  const auto off = execute_jepa_cpu_seam(ctx, pins, pred_fn, /*private_eval_enabled=*/false);
  require(!off.has_value() && call_count == 0, "default-OFF never invokes CPU predictor");

  // Opt-in eval invokes predictor and emits 7-key hash-only prediction (zero raw tensors)
  const auto on = execute_jepa_cpu_seam(ctx, pins, pred_fn, /*private_eval_enabled=*/true);
  require(on.has_value() && call_count == 1, "opt-in eval invokes CPU predictor once");
  const nlohmann::json pj = emit_jepa_prediction_json(*on);
  require(pj.size() == 7u, "exact 7 keys on atlas.jepa.prediction.v1");
  require(decode_jepa_prediction_json(pj.dump(), &pins) == *on, "prediction roundtrip exact");

  // Cost cell in microseconds conforms to atlas.learner.v1
  const nlohmann::json cc = build_jepa_cost_cell_us(
      "image", "looped_ternary", "ref_dense_v1", "jepa_lt_v1", 7, 1500, 1200);
  require(cc.at("schema") == "atlas.learner.v1", "cost cell schema");
  require(cc.at("scope").at("unit") == "microseconds", "cost cell unit microseconds");
  require(cc.at("state") == "T" && cc.at("support").get<bool>() && !cc.at("opposition").get<bool>() &&
              cc.at("all_positive").get<bool>() && !cc.at("certifies_zero_unknowns").get<bool>(),
          "cost cell derived fields exact");
  require(cc.at("samples")[0].at("net").get<std::int64_t>() == 300, "cost cell net = ref_us - chal_us");

  // Probe bundle checks both OFF and ON
  const nlohmann::json p_off = run_jepa_seam_probe();
  require(p_off.at("default_off") == true && p_off.at("toggle_off_exact_diff") == 0.0, "identity by default");
  require(p_off.at("default_off_identity_preserved").get<bool>() &&
              !p_off.at("predictor_invoked").get<bool>() && p_off.at("prediction").is_null(),
          "probe OFF identity");
  const nlohmann::json p_on = run_jepa_seam_probe(true);
  require(p_on.at("predictor_invoked").get<bool>() && p_on.at("prediction").is_object() &&
              !p_on.at("raw_tensors_on_telemetry").get<bool>(),
          "probe ON hash-only");
}

}  // namespace

int main() {
  test_decision_roundtrip_and_host_pinning();
  test_decision_hostile_rejections();
  test_context_partition_and_pixel_validation();
  test_prediction_le_f32_hash_and_cpu_seam();
  std::cout << "CORE_JEPA_SEAM_TESTS_OK\n";
  return 0;
}
