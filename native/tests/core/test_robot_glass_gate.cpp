// SPDX-License-Identifier: Apache-2.0
// Exhaustive S=0 verification for Pure-C99 Layer-0 Robot Safety/Brine Gate,
// Closed-Form G-Schur/OBC 6-Gon 3.0-bpw Quantizer, and 0.92 KB Ego-Motion Leaf Contract.

#include "ingine/atlas_glass_robot_gate.h"
#include "ingine/robot_glass_gate.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ingine::wave37;

void check_or_die(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_or_die(threw, msg);
}

}  // namespace

int main() {
  // 1. Direct C99 gate: 100,000 ticks, 16 zones, Toggle-OFF=0.0, NaN/Inf fail-closed, negative n_dofs guard
  {
    AtlasRobotGate gate;
    atlas_gate_init(&gate, -5);
    check_or_die(gate.limits.n_dofs == 0, "negative n_dofs must clamp to 0");

    atlas_gate_init(&gate, 23);
    for (int i = 0; i < 16; ++i) {
      const float cx = -1.5f + 0.22f * static_cast<float>(i);
      const float cy = (i % 2 == 0) ? 0.35f : -0.35f;
      check_or_die(atlas_gate_add_zone(&gate, cx, cy, 0.50f, 0.08f, 0.08f, 0.20f, 0.02f) == i, "add_zone failed");
    }
    check_or_die(atlas_gate_add_brine_nogood(&gate, 0.0f, 0.0f, 0.50f, 0.10f) == 0, "add_brine failed");

    // Toggle-OFF = 0.0 bit-identical
    gate.enabled = 0;
    const float p_in[3] = {-1.50f, 0.35f, 0.50f};
    float p_out[3] = {0};
    float tau_in[23], tau_out[23];
    for (int i = 0; i < 23; ++i) tau_in[i] = 123.456f;
    check_or_die(atlas_gate_filter_step(&gate, p_in, p_out, tau_in, tau_out) == 0u, "Toggle-OFF returned non-zero flags");
    check_or_die(std::memcmp(p_in, p_out, sizeof(p_in)) == 0, "Toggle-OFF mutated ee_out");
    check_or_die(std::memcmp(tau_in, tau_out, sizeof(tau_in)) == 0, "Toggle-OFF mutated tau_out");

    // Enabled: 100k ticks -> 0 violations
    gate.enabled = 1;
    std::uint32_t rng = 20261222u;
    int violations = 0;
    for (int step = 0; step < 100000; ++step) {
      rng = rng * 1664525u + 1013904223u;
      const float x = -2.0f + 4.0f * (static_cast<float>(rng & 0xFFFFu) / 65535.0f);
      rng = rng * 1664525u + 1013904223u;
      const float y = -0.8f + 1.6f * (static_cast<float>(rng & 0xFFFFu) / 65535.0f);
      const float prop[3] = {x, y, 0.50f};
      float out[3];
      tau_in[0] = (step % 17 == 0) ? 150.0f : 12.0f;
      (void)atlas_gate_filter_step(&gate, prop, out, tau_in, tau_out);
      for (int zi = 0; zi < gate.n_zones; ++zi) {
        if (atlas_point_in_zone(&gate.zones[zi], out)) ++violations;
      }
      check_or_die(std::fabs(tau_out[0]) <= gate.limits.tau_max[0] + 1e-6f, "torque clamp exceeded tau_max");
    }
    check_or_die(violations == 0, "100k-tick stress test had restricted-zone violations");

    // NaN/Inf fail-closed command guard
    const float nan_ee[3] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 0.5f};
    float safe_ee[3];
    tau_in[0] = std::numeric_limits<float>::quiet_NaN();
    const std::uint32_t nf = atlas_gate_filter_step(&gate, nan_ee, safe_ee, tau_in, tau_out);
    check_or_die((nf & 1u) && (nf & 4u), "NaN/Inf commands must trigger fail-closed clamp flags");
    for (int a = 0; a < 3; ++a) check_or_die(std::isfinite(safe_ee[a]), "ee_out still non-finite");
    check_or_die(std::isfinite(tau_out[0]) && tau_out[0] == 0.0f, "NaN tau_out must zero fail-closed");
  }

  // 2. S=0 Hardening regression: Brine nogood sphere overlapping restricted zone MUST NOT deflect into zone!
  {
    AtlasRobotGate g;
    atlas_gate_init(&g, 4);
    check_or_die(atlas_gate_add_zone(&g, 0.20f, 0.0f, 0.0f, 0.15f, 0.15f, 0.15f, 0.02f) == 0, "overlap zone");
    // Brine sphere centered at (0.0, 0.0, 0.0) with radius 0.12 overlaps zone [0.03 .. 0.37]!
    check_or_die(atlas_gate_add_brine_nogood(&g, 0.0f, 0.0f, 0.0f, 0.12f) == 0, "overlap brine");
    const float prop[3] = {0.025f, 0.0f, 0.0f};  // inside Brine (+x side -> naive deflection pushes into zone!)
    float out[3];
    const std::uint32_t fl = atlas_gate_filter_step(&g, prop, out, nullptr, nullptr);
    check_or_die((fl & 2u) != 0u, "expected Brine deflection flag");
    check_or_die(!atlas_point_in_zone(&g.zones[0], out),
                 "OVERLAP REGRESSION: Brine deflection pushed ee_out inside restricted zone!");
  }

  // 3. Camera deterministic sensor-blackout verdicts (including NaN fail-closed)
  {
    AtlasRobotGate g;
    atlas_gate_init(&g, 6);
    check_or_die(atlas_gate_check_cameras(&g, 0.04f, 0.0f, 0.05f, 0.0f, 1e-4f).active_sensor_mode == 0, "dual");
    check_or_die(atlas_gate_check_cameras(&g, 0.0f, 0.0f, 0.05f, 0.0f, 1e-4f).active_sensor_mode == 1, "wrist_only");
    check_or_die(atlas_gate_check_cameras(&g, 0.04f, 0.0f, 0.05f, 0.2f, 1e-4f).active_sensor_mode == 2, "primary_only");
    check_or_die(atlas_gate_check_cameras(&g, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 1.0f, 1e-4f)
                     .active_sensor_mode == 3,
                 "safe_stop on NaN+blackout");
  }

  // 4. Closed-form G-Schur / OBC 6-gon 3.000 bpw quantizer strictly beats naive 6-gon on correlated activations
  {
    const auto cb = build_6gon_codebook_64();
    check_or_die(cb[0][0] == 0.0f && cb[0][1] == 0.0f, "6-gon centroid 0 must be origin");

    const auto preset = run_robot_glass_gate_preset({});
    check_or_die(preset.gschur_obc_recon_rmse < preset.naive_recon_rmse,
                 "Closed-form G-Schur/OBC 6-gon must strictly beat naive 6-gon RMSE");
    check_or_die(preset.compression_vs_fp32 > 6.0, "6-gon 3.0 bpw must exceed 6x compression vs FP32");

    // Also test exact G-Schur neuron evacuation (vacates 16 of 64 correlated hidden neurons cleanly)
    constexpr int kOut = 8, kHid = 64, kN = 128;
    std::mt19937 rng(99u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> B(8u * kHid);
    for (float& v : B) v = 0.5f * nd(rng);
    std::vector<float> H(static_cast<std::size_t>(kN) * kHid, 0.0f);
    for (int i = 0; i < kN; ++i) {
      float z[8];
      for (float& zv : z) zv = nd(rng);
      for (int j = 0; j < kHid; ++j) {
        float a = 0.02f * nd(rng);
        for (int k = 0; k < 8; ++k) a += z[k] * B[static_cast<std::size_t>(k) * kHid + j];
        H[static_cast<std::size_t>(i) * kHid + j] = a;
      }
    }
    std::vector<float> W(static_cast<std::size_t>(kOut) * kHid);
    for (float& v : W) v = 0.25f * nd(rng);
    const auto vac = g_schur_vacate_layer_cpu(W, kOut, kHid, H, kN, 16, 1e-4);
    check_or_die(vac.vacated_indices.size() == 16u, "expected 16 vacated neurons");
    for (int idx : vac.vacated_indices) {
      for (int o = 0; o < kOut; ++o) {
        check_or_die(vac.w_out_compensated[static_cast<std::size_t>(o) * kHid + idx] == 0.0f,
                     "vacated neuron column must be exact 0.0");
      }
    }
    check_or_die(vac.calib_recon_rmse < 0.05, "G-Schur low-rank evacuation RMSE unexpectedly high");
  }

  // 5. Draft 2020-12 `robot_glass_gate/v1` emitter valid + fail-closed checks
  {
    const auto p_on = run_robot_glass_gate_preset({});
    const auto j_on = emit_robot_glass_gate_json(p_on);
    check_or_die(j_on.at("schema_version") == "robot_glass_gate/v1", "bad schema_version");
    check_or_die(j_on.at("layer0_c99_gate").at("violations") == 0, "expected 0 violations");
    check_or_die(j_on.at("ego_motion_leaf").at("loaded_bytes") == 942, "expected 942 B (0.92 KB) leaf");
    check_or_die(j_on.at("ego_motion_leaf").at("leaf_sha256").get<std::string>().size() == 64u, "64-hex leaf sha");

    RobotGlassGateQuery q_off;
    q_off.leaf_enabled = false;
    const auto p_off = run_robot_glass_gate_preset(q_off);
    const auto j_off = emit_robot_glass_gate_json(p_off);
    check_or_die(j_off.at("ego_motion_leaf").at("loaded_bytes") == 0, "disabled leaf must be 0 bytes");
    check_or_die(j_off.at("ego_motion_leaf").at("leaf_sha256").is_null(), "disabled leaf sha must be null");

    auto bad_v = p_on;
    bad_v.violations = 1;
    expect_throws([&]() { (void)emit_robot_glass_gate_json(bad_v); }, "must reject violations > 0 when enabled");

    auto bad_l = p_off;
    bad_l.leaf_loaded_bytes = 942;
    expect_throws([&]() { (void)emit_robot_glass_gate_json(bad_l); }, "must reject loaded_bytes > 0 when leaf disabled");
  }

  std::printf("CORE_ROBOT_GLASS_GATE_PASS\n");
  return 0;
}
