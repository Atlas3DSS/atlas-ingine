// SPDX-License-Identifier: Apache-2.0
#include "ingine/residual_lattice_gate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::wave37 {
namespace {

constexpr double kPi = 3.14159265358979323846;

struct SplitMix64 {
  std::uint64_t state;
  explicit SplitMix64(std::uint64_t seed) : state(seed) {}
  std::uint64_t next_u64() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform01() {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }
  double normal01() {
    const double u1 = std::max(uniform01(), 1e-12);
    const double u2 = uniform01();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
  }
};

ImageF64 make_synthetic_anchor(int h, int w) {
  ImageF64 img;
  img.height = h;
  img.width = w;
  img.data.resize(static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 3u);
  for (int y = 0; y < h; ++y) {
    const double fy = static_cast<double>(y) / static_cast<double>(std::max(h - 1, 1));
    for (int x = 0; x < w; ++x) {
      const double fx = static_cast<double>(x) / static_cast<double>(std::max(w - 1, 1));
      const std::size_t idx = (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                               static_cast<std::size_t>(x)) * 3u;
      const double cx = fx - 0.5;
      const double cy = fy - 0.5;
      const double rad = std::sqrt(cx * cx + cy * cy);
      img.data[idx + 0u] = std::clamp(0.18 + 0.65 * fx + 0.12 * std::sin(5.0 * rad), 0.0, 1.0);
      img.data[idx + 1u] = std::clamp(0.15 + 0.55 * fy + 0.18 * std::cos(4.0 * fx - 3.0 * fy), 0.0, 1.0);
      img.data[idx + 2u] = std::clamp(0.80 - 0.50 * rad, 0.0, 1.0);
    }
  }
  return img;
}

ImageF64 add_clean_noise(const ImageF64& base, std::uint64_t seed) {
  SplitMix64 rng(seed);
  ImageF64 out = base;
  for (double& v : out.data) {
    v = std::clamp(v + 0.01 * rng.normal01(), 0.0, 1.0);
  }
  return out;
}

ImageF64 inject_stride2_checker(const ImageF64& clean, double amp) {
  ImageF64 out = clean;
  for (int y = 0; y < out.height; ++y) {
    for (int x = 0; x < out.width; ++x) {
      const double sgn = (((y + x) & 1) == 0) ? 1.0 : -1.0;
      const std::size_t idx = (static_cast<std::size_t>(y) * static_cast<std::size_t>(out.width) +
                               static_cast<std::size_t>(x)) * 3u;
      for (std::size_t c = 0; c < 3u; ++c) {
        out.data[idx + c] = std::clamp(out.data[idx + c] + amp * sgn, 0.0, 1.0);
      }
    }
  }
  return out;
}

ImageF64 inject_stride4_checker(const ImageF64& clean, double amp) {
  ImageF64 out = clean;
  for (int y = 0; y < out.height; ++y) {
    const double cy = std::cos(2.0 * kPi * static_cast<double>(y) / 4.0);
    for (int x = 0; x < out.width; ++x) {
      const double cx = std::cos(2.0 * kPi * static_cast<double>(x) / 4.0);
      const double delta = amp * cx * cy;
      const std::size_t idx = (static_cast<std::size_t>(y) * static_cast<std::size_t>(out.width) +
                               static_cast<std::size_t>(x)) * 3u;
      for (std::size_t c = 0; c < 3u; ++c) {
        out.data[idx + c] = std::clamp(out.data[idx + c] + delta, 0.0, 1.0);
      }
    }
  }
  return out;
}

ImageF64 inject_1d_banding(const ImageF64& clean, double amp) {
  ImageF64 out = clean;
  for (int y = 0; y < out.height; ++y) {
    const double delta = amp * std::cos(2.0 * kPi * static_cast<double>(y) / 4.0);
    for (int x = 0; x < out.width; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * static_cast<std::size_t>(out.width) +
                               static_cast<std::size_t>(x)) * 3u;
      for (std::size_t c = 0; c < 3u; ++c) {
        out.data[idx + c] = std::clamp(out.data[idx + c] + delta, 0.0, 1.0);
      }
    }
  }
  return out;
}

}  // namespace

ResidualLatticeGateResult evaluate_residual_lattice_gate_raw(
    const double* img_out,
    const double* img_base,
    int height,
    int width,
    int channels,
    const ResidualLatticeGateConfig& cfg) {
  AtlasResidualLatticeConfig c_cfg;
  c_cfg.enabled = cfg.enabled ? 1 : 0;
  c_cfg.z4_max = cfg.z4_max;
  c_cfg.z_axial_max = cfg.z_axial_max;
  c_cfg.n_rings = cfg.n_rings;

  AtlasResidualLatticeResult c_res{};
  const auto t0 = std::chrono::steady_clock::now();
  const int rc = atlas_residual_lattice_gate_f64(img_out, img_base, height, width, channels, &c_cfg, &c_res);
  const auto t1 = std::chrono::steady_clock::now();
  if (rc == -1) {
    throw std::invalid_argument("atlas_residual_lattice_gate_f64 rejected invalid arguments or non-finite pixels");
  }
  if (rc != 0) {
    throw std::runtime_error("atlas_residual_lattice_gate_f64 allocation failure");
  }

  ResidualLatticeGateResult out;
  out.enabled = (c_res.enabled != 0);
  out.z_4fold = c_res.z_4fold;
  out.z_axial = c_res.z_axial;
  out.nyquist_corner_z = c_res.nyquist_corner_z;
  out.pass_gate = (c_res.pass_gate != 0);
  out.toggle_off_exact_diff = c_res.toggle_off_exact_diff;
  out.eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return out;
}

ResidualLatticeGateResult evaluate_residual_lattice_gate(
    const ImageF64& img_out,
    const ImageF64& img_base,
    const ResidualLatticeGateConfig& cfg) {
  if (img_out.height != img_base.height || img_out.width != img_base.width) {
    throw std::invalid_argument("residual_lattice_gate ImageF64 shape mismatch");
  }
  const std::size_t expected = static_cast<std::size_t>(std::max(img_out.height, 0)) *
                               static_cast<std::size_t>(std::max(img_out.width, 0)) * 3u;
  if (img_out.data.size() != expected || img_base.data.size() != expected) {
    throw std::invalid_argument("residual_lattice_gate ImageF64 buffer size mismatch");
  }
  return evaluate_residual_lattice_gate_raw(
      img_out.data.data(), img_base.data.data(), img_out.height, img_out.width, 3, cfg);
}

ResidualLatticeGateResult evaluate_residual_lattice_gate(
    const ImageU8& img_out,
    const ImageU8& img_base,
    const ResidualLatticeGateConfig& cfg) {
  if (img_out.height != img_base.height || img_out.width != img_base.width) {
    throw std::invalid_argument("residual_lattice_gate ImageU8 shape mismatch");
  }
  const std::size_t expected = static_cast<std::size_t>(std::max(img_out.height, 0)) *
                               static_cast<std::size_t>(std::max(img_out.width, 0)) * 3u;
  if (img_out.data.size() != expected || img_base.data.size() != expected) {
    throw std::invalid_argument("residual_lattice_gate ImageU8 buffer size mismatch");
  }
  ImageF64 f_out{img_out.height, img_out.width, std::vector<double>(expected)};
  ImageF64 f_base{img_base.height, img_base.width, std::vector<double>(expected)};
  for (std::size_t i = 0; i < expected; ++i) {
    f_out.data[i] = static_cast<double>(img_out.data[i]) / 255.0;
    f_base.data[i] = static_cast<double>(img_base.data[i]) / 255.0;
  }
  return evaluate_residual_lattice_gate(f_out, f_base, cfg);
}

ResidualLatticeGatePayload run_residual_lattice_gate_preset(const ResidualLatticeGateQuery& query) {
  if (query.scenario != "clean" && query.scenario != "stride2" &&
      query.scenario != "stride4" && query.scenario != "band1d" &&
      query.scenario != "framer4mat" && query.scenario != "odd63x65") {
    throw std::invalid_argument("unknown residual_lattice_gate scenario: " + query.scenario);
  }
  if (!std::isfinite(query.z4_max) || query.z4_max <= 0.0 ||
      !std::isfinite(query.z_axial_max) || query.z_axial_max <= 0.0) {
    throw std::invalid_argument("z4_max and z_axial_max must be finite > 0");
  }
  if (query.n_rings < 1 || query.n_rings > 128) {
    throw std::invalid_argument("n_rings must be in [1, 128]");
  }

  ResidualLatticeGatePayload out;
  out.scenario = query.scenario;
  out.config.enabled = query.enabled;
  out.config.z4_max = query.z4_max;
  out.config.z_axial_max = query.z_axial_max;
  out.config.n_rings = query.n_rings;

  ResidualLatticeGateConfig probe_cfg;
  probe_cfg.enabled = true;
  probe_cfg.z4_max = query.z4_max;
  probe_cfg.z_axial_max = query.z_axial_max;
  probe_cfg.n_rings = query.n_rings;

  const ImageF64 base64 = make_synthetic_anchor(64, 64);
  const ImageF64 clean64 = add_clean_noise(base64, 20261222ULL);
  const ImageF64 s2_64 = inject_stride2_checker(clean64, 3.0 / 255.0);
  const ImageF64 s4_64 = inject_stride4_checker(clean64, 3.0 / 255.0);
  const ImageF64 b1_64 = inject_1d_banding(clean64, 3.0 / 255.0);

  // Live Framer 4-Mat Dicke Switch (visual_diphthongs.h) native-1x QA integration
  const ImageF64 ycc64 = rgb_to_ycocg_float(base64);
  const auto sb64 = cdf53_2d_fwd_float(ycc64);
  const auto mats64 = build_4_mottled_mat_leaves(sb64.ll);
  const auto framer_res = framers_4mat_dicke_ker_ll_blend(base64, mats64, {0.25, 0.25, 0.25, 0.25}, 1.0, true);

  // Odd 63x65 probe proving S=0 odd-H reflection accuracy
  const ImageF64 base_odd = make_synthetic_anchor(63, 65);
  const ImageF64 clean_odd = add_clean_noise(base_odd, 20261223ULL);
  const ImageF64 s4_odd = inject_stride4_checker(clean_odd, 3.0 / 255.0);

  const auto r_clean = evaluate_residual_lattice_gate(clean64, base64, probe_cfg);
  const auto r_s2 = evaluate_residual_lattice_gate(s2_64, base64, probe_cfg);
  const auto r_s4 = evaluate_residual_lattice_gate(s4_64, base64, probe_cfg);
  const auto r_b1 = evaluate_residual_lattice_gate(b1_64, base64, probe_cfg);
  const auto r_fr = evaluate_residual_lattice_gate(framer_res.rgb01_pre_downcast, base64, probe_cfg);
  const auto r_odd = evaluate_residual_lattice_gate(s4_odd, base_odd, probe_cfg);

  out.clean_z4 = r_clean.z_4fold;
  out.clean_pass = r_clean.pass_gate;
  out.stride2_3_255_z4 = r_s2.z_4fold;
  out.stride2_3_255_caught = !r_s2.pass_gate;
  out.stride4_3_255_z4 = r_s4.z_4fold;
  out.stride4_3_255_caught = !r_s4.pass_gate;
  out.band1d_3_255_z_axial = r_b1.z_axial;
  out.band1d_3_255_caught = !r_b1.pass_gate;
  out.framer4mat_z4 = r_fr.z_4fold;
  out.framer4mat_pass = r_fr.pass_gate;
  out.odd63x65_stride4_z4 = r_odd.z_4fold;
  out.odd63x65_stride4_caught = !r_odd.pass_gate;

  // Verify exact 0.0 odd-H frequency reflection error on H=63
  double max_odd_ref_err = 0.0;
  constexpr int kOddH = 63;
  for (int y = 0; y < kOddH; ++y) {
    const double fy = (static_cast<double>(y) - static_cast<double>(kOddH / 2)) / static_cast<double>(kOddH);
    const int yf = atlas_rlg_fftshift_flip_y(y, kOddH);
    const double fyf = (static_cast<double>(yf) - static_cast<double>(kOddH / 2)) / static_cast<double>(kOddH);
    max_odd_ref_err = std::max(max_odd_ref_err, std::abs(fy + fyf));
  }
  out.odd_reflection_max_freq_err = (max_odd_ref_err < 1e-15) ? 0.0 : max_odd_ref_err;

  // Verify fail-closed NaN rejection
  ImageF64 nan_img = clean64;
  nan_img.data[0] = std::numeric_limits<double>::quiet_NaN();
  bool nan_caught = false;
  try {
    (void)evaluate_residual_lattice_gate(nan_img, base64, probe_cfg);
  } catch (const std::invalid_argument&) {
    nan_caught = true;
  }
  out.nan_rejected_fail_closed = nan_caught;

  // Verify exact Toggle-OFF = 0.0
  ResidualLatticeGateConfig off_cfg = probe_cfg;
  off_cfg.enabled = false;
  const auto r_off = evaluate_residual_lattice_gate(s2_64, base64, off_cfg);
  out.toggle_off_exact_zero = (!r_off.enabled && r_off.z_4fold == 0.0 && r_off.z_axial == 0.0 &&
                               r_off.nyquist_corner_z == 0.0 && r_off.pass_gate &&
                               r_off.toggle_off_exact_diff == 0.0);

  // Active scenario evaluation under caller's exact config
  if (query.scenario == "odd63x65") {
    out.height = 63;
    out.width = 65;
    out.active_result = evaluate_residual_lattice_gate(s4_odd, base_odd, out.config);
  } else {
    out.height = 64;
    out.width = 64;
    if (query.scenario == "clean") {
      out.active_result = evaluate_residual_lattice_gate(clean64, base64, out.config);
    } else if (query.scenario == "stride2") {
      out.active_result = evaluate_residual_lattice_gate(s2_64, base64, out.config);
    } else if (query.scenario == "stride4") {
      out.active_result = evaluate_residual_lattice_gate(s4_64, base64, out.config);
    } else if (query.scenario == "band1d") {
      out.active_result = evaluate_residual_lattice_gate(b1_64, base64, out.config);
    } else {
      out.active_result = evaluate_residual_lattice_gate(framer_res.rgb01_pre_downcast, base64, out.config);
    }
  }
  return out;
}

nlohmann::json emit_residual_lattice_gate_json(const ResidualLatticeGatePayload& p) {
  if (p.schema_version != "residual_lattice_gate/v1") {
    throw std::invalid_argument("schema_version must be residual_lattice_gate/v1");
  }
  if (p.certifies_zero_unknowns || p.external_api_calls != 0 || !p.zero_pickle) {
    throw std::invalid_argument("epistemic/offline/zero_pickle invariants violated");
  }
  if (!p.native_1x_resolution || p.pixel_space_masking_before_fft) {
    throw std::invalid_argument("native_1x_resolution must be true and pixel_space_masking_before_fft must be false");
  }
  if (p.honest_witness_note.empty() || p.honest_witness_note.size() > 512u) {
    throw std::invalid_argument("honest_witness_note must have length in [1, 512]");
  }
  if (!std::isfinite(p.config.z4_max) || p.config.z4_max <= 0.0 ||
      !std::isfinite(p.config.z_axial_max) || p.config.z_axial_max <= 0.0) {
    throw std::invalid_argument("z4_max and z_axial_max must be finite > 0");
  }
  if (p.active_result.toggle_off_exact_diff != 0.0) {
    throw std::invalid_argument("toggle_off_exact_diff must be 0.0");
  }
  if (!p.active_result.enabled) {
    if (p.active_result.z_4fold != 0.0 || p.active_result.z_axial != 0.0 ||
        p.active_result.nyquist_corner_z != 0.0 || !p.active_result.pass_gate) {
      throw std::invalid_argument("disabled residual_lattice_gate must emit 0.0 metrics and pass_gate=true");
    }
  } else {
    if (p.active_result.z_4fold < p.active_result.nyquist_corner_z) {
      throw std::invalid_argument("enabled residual_lattice_gate requires z_4fold >= nyquist_corner_z");
    }
    const bool expected_pass = (p.active_result.z_4fold <= p.config.z4_max &&
                                p.active_result.z_axial <= p.config.z_axial_max);
    if (p.active_result.pass_gate != expected_pass) {
      throw std::invalid_argument("enabled residual_lattice_gate pass_gate contradicts thresholds");
    }
  }
  if (!p.clean_pass || !p.stride2_3_255_caught || !p.stride4_3_255_caught ||
      !p.band1d_3_255_caught || !p.odd63x65_stride4_caught ||
      p.odd_reflection_max_freq_err != 0.0 || !p.nan_rejected_fail_closed ||
      !p.toggle_off_exact_zero) {
    throw std::invalid_argument("residual_lattice_gate QA probes failed fail-closed invariants");
  }

  return nlohmann::json{
      {"schema_version", p.schema_version},
      {"certifies_zero_unknowns", p.certifies_zero_unknowns},
      {"external_api_calls", p.external_api_calls},
      {"zero_pickle", p.zero_pickle},
      {"source_repo", p.source_repo},
      {"source_commit", p.source_commit},
      {"native_1x_resolution", p.native_1x_resolution},
      {"pixel_space_masking_before_fft", p.pixel_space_masking_before_fft},
      {"honest_witness_note", p.honest_witness_note},
      {"config",
       {
           {"scenario", p.scenario},
           {"enabled", p.config.enabled},
           {"z4_max", p.config.z4_max},
           {"z_axial_max", p.config.z_axial_max},
           {"n_rings", p.config.n_rings},
           {"height", p.height},
           {"width", p.width},
       }},
      {"active_result",
       {
           {"enabled", p.active_result.enabled},
           {"z_4fold", p.active_result.z_4fold},
           {"z_axial", p.active_result.z_axial},
           {"nyquist_corner_z", p.active_result.nyquist_corner_z},
           {"pass_gate", p.active_result.pass_gate},
           {"toggle_off_exact_diff", p.active_result.toggle_off_exact_diff},
           {"eval_ms", p.active_result.eval_ms},
       }},
      {"qa_probes",
       {
           {"clean_z4", p.clean_z4},
           {"clean_pass", p.clean_pass},
           {"stride2_3_255_z4", p.stride2_3_255_z4},
           {"stride2_3_255_caught", p.stride2_3_255_caught},
           {"stride4_3_255_z4", p.stride4_3_255_z4},
           {"stride4_3_255_caught", p.stride4_3_255_caught},
           {"band1d_3_255_z_axial", p.band1d_3_255_z_axial},
           {"band1d_3_255_caught", p.band1d_3_255_caught},
           {"framer4mat_z4", p.framer4mat_z4},
           {"framer4mat_pass", p.framer4mat_pass},
           {"odd63x65_stride4_z4", p.odd63x65_stride4_z4},
           {"odd63x65_stride4_caught", p.odd63x65_stride4_caught},
           {"odd_reflection_max_freq_err", p.odd_reflection_max_freq_err},
           {"nan_rejected_fail_closed", p.nan_rejected_fail_closed},
           {"toggle_off_exact_zero", p.toggle_off_exact_zero},
       }},
  };
}

}  // namespace ingine::wave37
