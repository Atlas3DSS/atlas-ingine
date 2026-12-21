// SPDX-License-Identifier: Apache-2.0
// Offline C++20 CTest suite for Phase 1 Alpha Stage a0:
//   - A0.0: phase1_alpha_layer_gate/v1 M87 Dual-Wall + Exact Toggle-OFF fail-closed emitter
//   - A0.2: P3 canonical-prefix/dynamic-suffix split, P4 +log(k) multiplicity pointer dedup,
//           P2 depth-ramp 2/8 -> 3/8 -> 4/8 KV rim schedule
//   - A0.3: 6x8x8 (1,536 B) VL N-Gram Cube-Map Drop-Tank + Fixed-Lag Refuel + Win-Close Bolt + O(1) jettison
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/sha256.h"
#include "ingine/phase1_alpha_gate.h"
#include "ingine/prefix_cache.h"

namespace {

using ingine::model::CanonicalPrefixSplitPolicy;
using ingine::phase1::CubeMapCoord;
using ingine::phase1::CubeMapDropTank6x8x8;
using ingine::phase1::DedupKvGroup;
using ingine::phase1::DepthRampKvRimPolicy;
using ingine::phase1::FixedLagRefuelSchedule;
using ingine::phase1::Phase1AlphaLayerGateInput;
using ingine::phase1::RefuelChunkSpec;
using ingine::phase1::WinCloseDualCollarConfig;

#define REQUIRE(cond)                                                            \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

template <typename Fn>
void require_throws(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  std::fprintf(stderr, "FAIL: expected exception for %s\n", label);
  std::exit(1);
}

void test_gate_emitter_dual_wall_and_toggle_off() {
  const std::string sha_a(64u, 'a');
  const std::string sha_b(64u, 'b');

  Phase1AlphaLayerGateInput ok;
  ok.stage = "a0_bottom_prefill";
  ok.primitive_id = "p6v2_3bpw_lut_gemm";
  ok.toggle_off_parity = {false, 0.0, true, sha_a, sha_a};
  ok.sensor_wall = {"droptank_rel_l2_err", "lte", 0.0, 1e-5, true, "Bit-exact FP16 Drop-Tank dequant."};
  ok.roofline_wall = {"m1_speedup_vs_cublas", "gte", 1.918, 1.0, 1.25, 1.918, 862320000LL, "sm_120", "Cold-HBM ring."};
  ok.provenance = {"4810be0d94a583b77fbcb9cce0cf36de68db2fad", sha_a, std::nullopt};

  const nlohmann::json j_ok = ingine::phase1::emit_phase1_alpha_layer_gate_json(ok);
  REQUIRE(j_ok.at("schema_version") == "phase1_alpha_layer_gate/v1");
  REQUIRE(j_ok.at("certifies_zero_unknowns") == false);
  REQUIRE(j_ok.at("external_api_calls") == 0);
  REQUIRE(j_ok.at("zero_pickle") == true);
  REQUIRE(j_ok.at("gate_verdict") == "PASS");

  // Toggle-OFF SHA mismatch MUST fail closed to FAIL_TOGGLE_OFF_PARITY even if caller claims bit_exact=true
  Phase1AlphaLayerGateInput bad_sha = ok;
  bad_sha.toggle_off_parity.toggle_off_sha256 = sha_b;
  const nlohmann::json j_bad_sha = ingine::phase1::emit_phase1_alpha_layer_gate_json(bad_sha);
  REQUIRE(j_bad_sha.at("gate_verdict") == "FAIL_TOGGLE_OFF_PARITY");
  REQUIRE(j_bad_sha.at("toggle_off_parity").at("toggle_off_bit_exact") == false);

  // Non-zero Toggle-OFF KLD fails closed
  Phase1AlphaLayerGateInput bad_kld = ok;
  bad_kld.toggle_off_parity.toggle_off_kld = 1e-7;
  REQUIRE(ingine::phase1::emit_phase1_alpha_layer_gate_json(bad_kld).at("gate_verdict") == "FAIL_TOGGLE_OFF_PARITY");

  // Synthetic-only weights (like P2 V100 probe) MUST hold at HOLD_SYNTHETIC_ONLY, never PASS
  Phase1AlphaLayerGateInput synth = ok;
  synth.primitive_id = "p2_depth_ramp_kv_rim";
  synth.sensor_wall.real_weights_verified = false;
  REQUIRE(ingine::phase1::emit_phase1_alpha_layer_gate_json(synth).at("gate_verdict") == "HOLD_SYNTHETIC_ONLY");

  // Sensor Wall breach
  Phase1AlphaLayerGateInput bad_sens = ok;
  bad_sens.sensor_wall.observed_value = 0.05;
  REQUIRE(ingine::phase1::emit_phase1_alpha_layer_gate_json(bad_sens).at("gate_verdict") == "FAIL_SENSOR_WALL");

  // Roofline Wall breach
  Phase1AlphaLayerGateInput bad_roof = ok;
  bad_roof.roofline_wall.observed_value = 0.90;
  REQUIRE(ingine::phase1::emit_phase1_alpha_layer_gate_json(bad_roof).at("gate_verdict") == "FAIL_ROOFLINE_WALL");

  // Non-finite input throws fail-closed
  Phase1AlphaLayerGateInput bad_nan = ok;
  bad_nan.sensor_wall.observed_value = std::numeric_limits<double>::quiet_NaN();
  require_throws([&]() { (void)ingine::phase1::emit_phase1_alpha_layer_gate_json(bad_nan); }, "nan_sensor");
}

void test_p3_p4_p2_prefill_contracts() {
  // P3: Canonical-Prefix / Dynamic-Suffix Radix Split
  std::vector<std::int32_t> prompt(64u, 7);
  prompt[35] = 9001;
  prompt[36] = 9002;
  const std::vector<std::int32_t> sentinel = {9001, 9002};

  // Toggle-OFF default -> returns 0 (zero mutation to legacy prefix path)
  CanonicalPrefixSplitPolicy p3_off;
  REQUIRE(ingine::model::find_canonical_prefix_split_boundary(prompt, sentinel, p3_off) == 0u);

  // Enabled with block_align=16 -> floors pos=35 down to exact block boundary 32
  CanonicalPrefixSplitPolicy p3_on;
  p3_on.enabled = true;
  p3_on.block_align = 16u;
  REQUIRE(ingine::model::find_canonical_prefix_split_boundary(prompt, sentinel, p3_on) == 32u);

  // P4: Exact +log(k) multiplicity-weighted pointer dedup (8.50x KV ratio: 544 -> 64 unique slots!)
  constexpr std::size_t kDim = 64u;
  std::vector<float> q(kDim);
  std::uint64_t rng = 0x20261221ULL;
  auto next_f = [&]() -> float {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    const std::uint32_t u = static_cast<std::uint32_t>((rng * 2685821657736338717ULL) >> 32);
    return (static_cast<float>(u & 2047u) - 1024.0f) / 1024.0f;
  };
  for (std::size_t j = 0; j < kDim; ++j) q[j] = next_f();

  std::vector<DedupKvGroup> groups(64u);
  std::size_t expanded_total = 0u;
  for (std::size_t i = 0; i < 64u; ++i) {
    groups[i].key.resize(kDim);
    groups[i].value.resize(kDim);
    for (std::size_t j = 0; j < kDim; ++j) {
      groups[i].key[j] = next_f();
      groups[i].value[j] = next_f();
    }
    groups[i].multiplicity = (i < 4u) ? 100u : ((i < 24u) ? 5u : 1u);
    expanded_total += groups[i].multiplicity;
  }
  REQUIRE(expanded_total == 540u);

  const auto ref = ingine::phase1::attention_expanded_ref_f32(q, groups);
  const auto exact = ingine::phase1::attention_pointer_dedup_f32(q, groups, true);
  const auto naive = ingine::phase1::attention_pointer_dedup_f32(q, groups, false);

  auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
      num += d * d;
      den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return std::sqrt(num / (den + 1e-18));
  };
  const double err_exact = rel_l2(ref, exact);
  const double err_naive = rel_l2(ref, naive);
  REQUIRE(err_exact < 1e-5);
  REQUIRE(err_naive > 0.20);  // Confirms naive unweighted dedup corrupts attention badly

  // P2: Depth-ramp 2/8 -> 3/8 -> 4/8 KV rim + Toggle-OFF exact bypass
  DepthRampKvRimPolicy p2_off;
  REQUIRE(ingine::phase1::depth_ramp_kv_rim_fraction(p2_off, 0, 1.0) == 1.0);
  REQUIRE(ingine::phase1::depth_ramp_kv_rim_fraction(p2_off, 11, 1.0) == 1.0);

  DepthRampKvRimPolicy p2_on;
  p2_on.enabled = true;
  p2_on.total_layers = 12;
  REQUIRE(std::fabs(ingine::phase1::depth_ramp_kv_rim_fraction(p2_on, 0) - 0.25) < 1e-12);
  REQUIRE(std::fabs(ingine::phase1::depth_ramp_kv_rim_fraction(p2_on, 3) - 0.25) < 1e-12);
  REQUIRE(std::fabs(ingine::phase1::depth_ramp_kv_rim_fraction(p2_on, 4) - 0.375) < 1e-12);
  REQUIRE(std::fabs(ingine::phase1::depth_ramp_kv_rim_fraction(p2_on, 7) - 0.375) < 1e-12);
  REQUIRE(std::fabs(ingine::phase1::depth_ramp_kv_rim_fraction(p2_on, 8) - 0.50) < 1e-12);
  REQUIRE(std::fabs(ingine::phase1::depth_ramp_kv_rim_fraction(p2_on, 11) - 0.50) < 1e-12);
}

void test_cubemap_droptank_and_fixed_lag_refuel() {
  static_assert(CubeMapDropTank6x8x8::payload_bytes() == 1536u);
  CubeMapDropTank6x8x8 tank;
  REQUIRE(!tank.is_attached());

  const std::vector<std::int32_t> ng_good = {101, 202, 303};
  const std::vector<std::int32_t> ng_weak = {404, 505};
  const std::vector<std::int32_t> ng_lowc = {606, 707};

  const CubeMapCoord c_good = ingine::phase1::project_vl_ngram_to_cubemap(ng_good);
  const CubeMapCoord c_weak = ingine::phase1::project_vl_ngram_to_cubemap(ng_weak);
  const CubeMapCoord c_lowc = ingine::phase1::project_vl_ngram_to_cubemap(ng_lowc);
  REQUIRE(c_good.face < 6u && c_good.u < 8u && c_good.v < 8u);

  std::array<float, ingine::phase1::kCubeMapTexels> tex{};
  std::array<float, ingine::phase1::kCubeMapTexels> conf{};
  tex[c_good.flat_index()] = 0.90f;
  conf[c_good.flat_index()] = 0.95f;
  tex[c_weak.flat_index()] = 0.02f;
  conf[c_weak.flat_index()] = 0.99f;
  tex[c_lowc.flat_index()] = 1.25f;
  conf[c_lowc.flat_index()] = 0.40f;

  // Fixed-lag refuel schedule determinism (same SHA regardless of out-of-order submit)
  FixedLagRefuelSchedule s1(1u);
  FixedLagRefuelSchedule s2(1u);
  RefuelChunkSpec sp0{0u, tex, conf};
  RefuelChunkSpec sp1{1u, tex, conf};
  sp1.texels[c_good.flat_index()] = 1.15f;

  s1.submit_completed_tank(sp0);
  s1.submit_completed_tank(sp1);
  s2.submit_completed_tank(sp1);  // reversed completion order!
  s2.submit_completed_tank(sp0);

  CubeMapDropTank6x8x8 t1, t2;
  REQUIRE(!s1.advance_and_install(0u, t1));
  REQUIRE(!s2.advance_and_install(0u, t2));
  REQUIRE(s1.advance_and_install(1u, t1));
  REQUIRE(s2.advance_and_install(1u, t2));
  REQUIRE(s1.advance_and_install(2u, t1));
  REQUIRE(s2.advance_and_install(2u, t2));
  REQUIRE(s1.fixed_lag_det_sha256() == s2.fixed_lag_det_sha256());
  REQUIRE(t1.payload_sha256() == t2.payload_sha256());

  // Toggle-OFF default collar -> exact 0-byte mutation
  std::vector<float> logits = {0.25f, -0.50f, 1.00f, 0.0f};
  const std::vector<float> base = logits;
  WinCloseDualCollarConfig collar_off;
  t1.apply_logit_bias(logits, 2, ng_good, collar_off);
  REQUIRE(logits == base);

  // Active Win-Close dual collar
  WinCloseDualCollarConfig collar_on;
  collar_on.enabled = true;
  REQUIRE(t1.lookup(ng_good, collar_on).win_close_fired);
  REQUIRE(t1.lookup(ng_weak, collar_on).fail_close_rejected);
  REQUIRE(t1.lookup(ng_lowc, collar_on).fail_close_rejected);
  t1.apply_logit_bias(logits, 2, ng_good, collar_on);
  REQUIRE(std::fabs(logits[2] - 2.15f) < 1e-5f);

  // Exact O(1) jettison -> exact 0-byte mutation even with collar_on=true
  t1.jettison();
  REQUIRE(!t1.is_attached());
  logits = base;
  t1.apply_logit_bias(logits, 2, ng_good, collar_on);
  REQUIRE(logits == base);
}

}  // namespace

int main() {
  test_gate_emitter_dual_wall_and_toggle_off();
  test_p3_p4_p2_prefill_contracts();
  test_cubemap_droptank_and_fixed_lag_refuel();
  std::printf("core_phase1_alpha_stage_a0: ALL PASS\n");
  return 0;
}
