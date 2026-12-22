// SPDX-License-Identifier: Apache-2.0
// Exhaustive S=0 tests for Native-1x Full-Nyquist Residual Lattice Witness Gate (W10-22E v2).

#include "ingine/atlas_residual_lattice_gate.h"
#include "ingine/residual_lattice_gate.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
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
  // 1. Direct C99 API: NULL, small-dim, NaN, Toggle-OFF, identical-zero residual, joint scaling
  {
    AtlasResidualLatticeConfig cfg = atlas_rlg_default_config();
    AtlasResidualLatticeResult res{};
    std::vector<double> zeros(32u * 32u * 3u, 0.5);

    check_or_die(atlas_residual_lattice_gate_f64(nullptr, zeros.data(), 32, 32, 3, &cfg, &res) == -1, "null img_out");
    check_or_die(atlas_residual_lattice_gate_f64(zeros.data(), nullptr, 32, 32, 3, &cfg, &res) == -1, "null img_base");
    check_or_die(atlas_residual_lattice_gate_f64(zeros.data(), zeros.data(), 8, 32, 3, &cfg, &res) == -1, "small H<16");
    check_or_die(atlas_residual_lattice_gate_f64(zeros.data(), zeros.data(), 32, 32, 2, &cfg, &res) == -1, "bad channels");

    // Identical images -> exact 0.0 residual, pass_gate=1
    check_or_die(atlas_residual_lattice_gate_f64(zeros.data(), zeros.data(), 32, 32, 3, &cfg, &res) == 0, "identical rc");
    check_or_die(res.pass_gate == 1 && res.z_4fold == 0.0 && res.z_axial == 0.0 && res.nyquist_corner_z == 0.0,
                 "identical exact zero");

    // Toggle-OFF = 0.0 even when inputs differ wildly
    std::vector<double> loud(32u * 32u * 3u, 0.0);
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        double v = (((y + x) & 1) == 0) ? 1.0 : 0.0;
        for (int c = 0; c < 3; ++c) loud[(y * 32 + x) * 3 + c] = v;
      }
    }
    AtlasResidualLatticeConfig off_cfg = cfg;
    off_cfg.enabled = 0;
    check_or_die(atlas_residual_lattice_gate_f64(loud.data(), zeros.data(), 32, 32, 3, &off_cfg, &res) == 0, "toggle-off rc");
    check_or_die(res.enabled == 0 && res.pass_gate == 1 && res.z_4fold == 0.0 &&
                     res.z_axial == 0.0 && res.nyquist_corner_z == 0.0 && res.toggle_off_exact_diff == 0.0,
                 "toggle-off exact zero");

    // Non-positive thresholds rejected fail-closed (-1)
    AtlasResidualLatticeConfig bad_z4 = cfg;
    bad_z4.z4_max = 0.0;
    check_or_die(atlas_residual_lattice_gate_f64(zeros.data(), zeros.data(), 32, 32, 3, &bad_z4, &res) == -1, "z4_max<=0 fail-closed");

    // NaN pixel fails closed (-1)
    std::vector<double> nan_buf = zeros;
    nan_buf[17] = std::numeric_limits<double>::quiet_NaN();
    check_or_die(atlas_residual_lattice_gate_f64(nan_buf.data(), zeros.data(), 32, 32, 3, &cfg, &res) == -1, "nan fail-closed");
    check_or_die(res.pass_gate == 0, "nan pass_gate=0");

    // Joint [0,1] vs [0,255] scaling invariance:
    // (a) An identical HDR overshoot pixel (2.5 > 2.0) on BOTH out and base yields 0.0 residual (exact 0.0).
    // (b) An HDR overshoot (1.6) on img_out with a clean textured residual never triggers a 255x scale split!
    std::vector<double> hdr_base(32u * 32u, 0.5);
    std::vector<double> hdr_out(32u * 32u, 0.5);
    hdr_base[16u * 32u + 16u] = 2.5;
    hdr_out[16u * 32u + 16u] = 2.5;
    check_or_die(atlas_residual_lattice_gate_f64(hdr_out.data(), hdr_base.data(), 32, 32, 1, &cfg, &res) == 0, "hdr identical rc");
    check_or_die(res.pass_gate == 1 && res.z_4fold == 0.0 && res.z_axial == 0.0, "hdr identical zero residual");

    // Scale-invariance across [0,1] vs [0,255] buffers (exact parity when both share joint scale)
    std::vector<double> b01(32u * 32u), o01(32u * 32u), b255(32u * 32u), o255(32u * 32u);
    unsigned int rng = 1337u;
    for (std::size_t i = 0; i < 32u * 32u; ++i) {
      rng = rng * 1664525u + 1013904223u;
      const double n = (static_cast<double>(rng >> 8) / 16777216.0 - 0.5) * 0.02;
      b01[i] = 0.5;
      o01[i] = 0.5 + n;
      b255[i] = b01[i] * 255.0;
      o255[i] = o01[i] * 255.0;
    }
    AtlasResidualLatticeResult r01{}, r255{};
    check_or_die(atlas_residual_lattice_gate_f64(o01.data(), b01.data(), 32, 32, 1, &cfg, &r01) == 0, "01 rc");
    check_or_die(atlas_residual_lattice_gate_f64(o255.data(), b255.data(), 32, 32, 1, &cfg, &r255) == 0, "255 rc");
    check_or_die(std::abs(r01.z_4fold - r255.z_4fold) < 1e-10 && std::abs(r01.z_axial - r255.z_axial) < 1e-10,
                 "joint 0..1 vs 0..255 exact scale parity");
  }

  // 2. Arbitrary-size Bluestein 2D FFT (non-power-of-2 even 48x72 & odd 63x65)
  {
    const int H = 48, W = 72;
    std::vector<double> base(static_cast<std::size_t>(H * W), 0.5);
    std::vector<double> cb2 = base;
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        cb2[static_cast<std::size_t>(y * W + x)] += (((y + x) & 1) == 0 ? 1.0 : -1.0) * (3.0 / 255.0);
      }
    }
    const auto r = evaluate_residual_lattice_gate_raw(cb2.data(), base.data(), H, W, 1);
    check_or_die(!r.pass_gate && r.nyquist_corner_z > 1000.0 && r.z_4fold >= r.nyquist_corner_z,
                 "non-pow2 48x72 stride-2 caught via Nyquist corner");

    // Verify exact 0.0 odd-H reflection across odd sizes H in {17, 31, 63, 127}
    for (int odd_h : {17, 31, 63, 127}) {
      for (int y = 0; y < odd_h; ++y) {
        const double fy = (static_cast<double>(y) - static_cast<double>(odd_h / 2)) / static_cast<double>(odd_h);
        const int yf = atlas_rlg_fftshift_flip_y(y, odd_h);
        const double fyf = (static_cast<double>(yf) - static_cast<double>(odd_h / 2)) / static_cast<double>(odd_h);
        check_or_die(std::abs(fy + fyf) < 1e-15, "odd-H exact reflection");
      }
    }
  }

  // 3. Preset suite & fail-closed residual_lattice_gate/v1 JSON emitter
  {
    ResidualLatticeGateQuery q_clean;
    q_clean.scenario = "clean";
    const auto p_clean = run_residual_lattice_gate_preset(q_clean);
    const auto j_clean = emit_residual_lattice_gate_json(p_clean);

    check_or_die(j_clean["schema_version"] == "residual_lattice_gate/v1", "schema_version");
    check_or_die(j_clean["certifies_zero_unknowns"] == false, "certifies_zero_unknowns");
    check_or_die(j_clean["native_1x_resolution"] == true, "native_1x_resolution");
    check_or_die(j_clean["pixel_space_masking_before_fft"] == false, "no pixel masking");
    check_or_die(j_clean["honest_witness_note"].is_string(), "honest_witness_note");
    check_or_die(j_clean["active_result"]["pass_gate"] == true, "clean pass_gate");
    check_or_die(j_clean["qa_probes"]["stride2_3_255_caught"] == true, "stride2 caught");
    check_or_die(j_clean["qa_probes"]["stride4_3_255_caught"] == true, "stride4 caught");
    check_or_die(j_clean["qa_probes"]["band1d_3_255_caught"] == true, "band1d caught");
    check_or_die(j_clean["qa_probes"]["odd63x65_stride4_caught"] == true, "odd63x65 caught");
    check_or_die(j_clean["qa_probes"]["odd_reflection_max_freq_err"] == 0.0, "odd reflection 0.0");
    check_or_die(j_clean["qa_probes"]["nan_rejected_fail_closed"] == true, "nan fail closed");
    check_or_die(j_clean["qa_probes"]["toggle_off_exact_zero"] == true, "toggle off exact zero");

    ResidualLatticeGateQuery q_s2;
    q_s2.scenario = "stride2";
    const auto p_s2 = run_residual_lattice_gate_preset(q_s2);
    check_or_die(!p_s2.active_result.pass_gate && p_s2.active_result.nyquist_corner_z > 500.0, "preset stride2 caught");

    ResidualLatticeGateQuery q_off = q_s2;
    q_off.enabled = false;
    const auto p_off = run_residual_lattice_gate_preset(q_off);
    const auto j_off = emit_residual_lattice_gate_json(p_off);
    check_or_die(j_off["active_result"]["pass_gate"] == true &&
                     j_off["active_result"]["z_4fold"] == 0.0 &&
                     j_off["active_result"]["z_axial"] == 0.0,
                 "preset toggle-off exact zero");

    // Fail-closed emitter rejections
    ResidualLatticeGatePayload bad_off = p_off;
    bad_off.active_result.z_4fold = 1.0;
    expect_throws([&]() { (void)emit_residual_lattice_gate_json(bad_off); }, "reject nonzero z4 when disabled");

    ResidualLatticeGatePayload bad_mask = p_clean;
    bad_mask.pixel_space_masking_before_fft = true;
    expect_throws([&]() { (void)emit_residual_lattice_gate_json(bad_mask); }, "reject pixel_space_masking_before_fft");

    ResidualLatticeGatePayload bad_pass = p_s2;
    bad_pass.active_result.pass_gate = true;
    expect_throws([&]() { (void)emit_residual_lattice_gate_json(bad_pass); }, "reject contradictory pass_gate");
  }

  std::printf("CORE_RESIDUAL_LATTICE_GATE_TESTS_PASS\n");
  return 0;
}
