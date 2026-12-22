// SPDX-License-Identifier: Apache-2.0
// Native C++20 Wrapper for W10-22E v2 Native-1x Full-Nyquist Residual Lattice QA Gate
//   Upstream: Atlas3DSS/visual-diphthongs (main @ d7357cfa7e19, W10-22E v2.1)
//   Contract: schemas/residual-lattice-gate.schema.json (residual_lattice_gate/v1)
//
// Strictly native-1x pixels, smooth Hann window ONLY (zero pixel-space masking before FFT),
// Toggle-OFF = 0.0, zero external API calls, zero pickle.
#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ingine/atlas_residual_lattice_gate.h"
#include "ingine/visual_diphthongs.h"

namespace ingine::wave37 {

struct ResidualLatticeGateConfig {
  bool enabled = true;
  double z4_max = 25.0;
  double z_axial_max = 600.0;
  int n_rings = 24;
};

struct ResidualLatticeGateResult {
  bool enabled = true;
  double z_4fold = 0.0;
  double z_axial = 0.0;
  double nyquist_corner_z = 0.0;
  bool pass_gate = true;
  double toggle_off_exact_diff = 0.0;
  double eval_ms = 0.0;
};

// Direct VAE / Platonic key minting QA hooks on native-1x ImageF64 or ImageU8 frames.
ResidualLatticeGateResult evaluate_residual_lattice_gate(
    const ImageF64& img_out,
    const ImageF64& img_base,
    const ResidualLatticeGateConfig& cfg = {});

ResidualLatticeGateResult evaluate_residual_lattice_gate(
    const ImageU8& img_out,
    const ImageU8& img_base,
    const ResidualLatticeGateConfig& cfg = {});

ResidualLatticeGateResult evaluate_residual_lattice_gate_raw(
    const double* img_out,
    const double* img_base,
    int height,
    int width,
    int channels,
    const ResidualLatticeGateConfig& cfg = {});

struct ResidualLatticeGateQuery {
  std::string scenario = "clean";  // clean | stride2 | stride4 | band1d | framer4mat | odd63x65
  bool enabled = true;
  double z4_max = 25.0;
  double z_axial_max = 600.0;
  int n_rings = 24;
};

struct ResidualLatticeGatePayload {
  std::string schema_version = "residual_lattice_gate/v1";
  bool certifies_zero_unknowns = false;
  int external_api_calls = 0;
  bool zero_pickle = true;
  std::string source_repo = "Atlas3DSS/visual-diphthongs";
  std::string source_commit = "d7357cfa7e19";
  bool native_1x_resolution = true;
  bool pixel_space_masking_before_fft = false;
  std::string honest_witness_note =
      "Subspace witness/flag, NOT a zero-FP oracle: Kodak24 96-checkerboard AUROC=0.9900 (s2=1.0, s3=1.0, s4=0.9965, s6=0.9635), "
      "1D banding AUROC=0.9557, 7/7 clean v2 VAEs <20, while Kodak24 faithful max_z4=54.26 > 25.0 (high-texture natural lattices).";

  std::string scenario = "clean";
  ResidualLatticeGateConfig config;
  int height = 64;
  int width = 64;
  ResidualLatticeGateResult active_result;

  // Deterministic QA falsifier probes
  double clean_z4 = 0.0;
  bool clean_pass = true;
  double stride2_3_255_z4 = 0.0;
  bool stride2_3_255_caught = false;
  double stride4_3_255_z4 = 0.0;
  bool stride4_3_255_caught = false;
  double band1d_3_255_z_axial = 0.0;
  bool band1d_3_255_caught = false;
  double framer4mat_z4 = 0.0;
  bool framer4mat_pass = true;
  double odd63x65_stride4_z4 = 0.0;
  bool odd63x65_stride4_caught = false;
  double odd_reflection_max_freq_err = 0.0;
  bool nan_rejected_fail_closed = false;
  bool toggle_off_exact_zero = false;
};

ResidualLatticeGatePayload run_residual_lattice_gate_preset(const ResidualLatticeGateQuery& query = {});
nlohmann::json emit_residual_lattice_gate_json(const ResidualLatticeGatePayload& payload);

}  // namespace ingine::wave37
