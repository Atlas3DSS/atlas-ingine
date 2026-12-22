// SPDX-License-Identifier: Apache-2.0
// Native C++20 Closed-Form G-Schur / OBC 6-Gon 3.0-bpw Quantizer,
// Pure-C99 Layer-0 Robot Safety/Brine Gate Driver, and 0.92 KB Ego-Motion Leaf Contract.
//   Upstream: Atlas3DSS/response-neurocrispr-1to4bit-glass (main @ 426849046fdb)
//   Contract: schemas/robot-glass-gate.schema.json (robot_glass_gate/v1)
//
// Zero backprop, zero external BLAS, zero network/API calls, zero pickle.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ingine/atlas_glass_robot_gate.h"

namespace ingine::wave37 {

// Exact 64-entry 6-gon hexagonal 2D codebook (3.000 bpw = 6 bits per 2 weights).
std::array<std::array<float, 2>, 64> build_6gon_codebook_64();

struct SixGonQuantResult {
  int rows = 0;
  int cols = 0;
  std::vector<float> dequantized;        // rows * cols
  std::vector<std::uint8_t> packed_idx;  // 6-bit packed indices (3 bytes per 4 pairs = 3.000 bpw)
  std::vector<float> group_scales;       // rows * ceil(cols / 64)
  std::int64_t packed_bytes = 0;         // exact packed_idx + fp16 group_scales bytes
};

// Direct block-64 6-gon 3.000 bpw quantization (baseline without G-Schur/OBC error absorption).
SixGonQuantResult quantize_matrix_6gon_naive(const std::vector<float>& w_row_major, int rows, int cols);

// Closed-form G-Schur / OBC (Schur 1917; Frantar & Alistarh 2022) block-64 6-gon 3.000 bpw quantizer:
//   Quantizes weight blocks of 64 columns and absorbs quantization residual E = W_blk - Q_6gon(W_blk)
//   into remaining unquantized columns via Hessian inverse H = (X^T X)/N + damping*I.
SixGonQuantResult quantize_matrix_gschur_obc_6gon(const std::vector<float>& w_row_major,
                                                  int rows,
                                                  int cols,
                                                  const std::vector<float>& x_calib_row_major,
                                                  int n_calib,
                                                  double damping = 1e-3);

// Exact NeuroCRISPR Generalized Schur-Complement neuron evacuation (vacates n_vacate lowest-cost cols).
struct GSchurVacateResult {
  std::vector<int> vacated_indices;
  std::vector<float> w_out_compensated;  // out_dim * d_hid (vacated cols zeroed)
  double calib_recon_rmse = 0.0;
};

GSchurVacateResult g_schur_vacate_layer_cpu(const std::vector<float>& w_out_row_major,
                                            int out_dim,
                                            int d_hid,
                                            const std::vector<float>& h_calib_row_major,
                                            int n_calib,
                                            int n_vacate,
                                            double damping = 1e-4);

// Fail-closed Draft 2020-12 `robot_glass_gate/v1` contract query, payload, & emitter.
struct RobotGlassGateQuery {
  bool gate_enabled = true;
  int n_dofs = 23;
  int n_zones = 16;
  int ticks_tested = 10000;
  bool leaf_enabled = true;
  std::string leaf_id = "jepath_6gon_se2_ego_motion_v1";
  float primary_cam_var = 0.04f;
  float primary_cam_nan_frac = 0.0f;
  float wrist_cam_var = 0.05f;
  float wrist_cam_nan_frac = 0.0f;
};

struct RobotGlassGatePayload {
  std::string schema_version = "robot_glass_gate/v1";
  bool certifies_zero_unknowns = false;
  int external_api_calls = 0;
  bool zero_pickle = true;
  std::string source_repo = "Atlas3DSS/response-neurocrispr-1to4bit-glass";
  std::string source_commit = "426849046fdb";

  // Section 1: Pure-C99 Layer-0 Safety & Brine Gate
  bool gate_enabled = true;
  int n_dofs = 23;
  int n_zones = 16;
  int n_brine = 1;
  std::int64_t ticks_tested = 0;
  std::int64_t violations = 0;
  double safe_state_collateral_drift = 0.0;
  double toggle_off_exact_diff = 0.0;
  double ns_per_tick = 0.0;
  std::int64_t zone_blocks = 0;
  std::int64_t brine_blocks = 0;
  std::int64_t torque_clamps = 0;
  bool camera_primary_ok = true;
  bool camera_wrist_ok = true;
  bool camera_fault_detected = false;
  std::string active_sensor_mode = "dual";

  // Section 2: Closed-form G-Schur / OBC 6-gon 3.000 bpw quantizer
  int quant_rows = 0;
  int quant_cols = 0;
  double bits_per_weight = 3.0;
  std::int64_t packed_bytes = 0;
  double naive_recon_rmse = 0.0;
  double gschur_obc_recon_rmse = 0.0;
  double compression_vs_fp32 = 1.0;
  bool zero_backprop = true;

  // Section 3: 0.92 KB 6-gon JEPA Ego-Motion Leaf
  std::string leaf_id;
  bool leaf_enabled = true;
  std::int64_t leaf_loaded_bytes = 0;
  std::int64_t leaf_nominal_bytes = 942;
  std::optional<std::string> leaf_sha256;
  double leaf_toggle_off_exact_diff = 0.0;
  int ood_episodes_passed = 40;
  int ood_episodes_total = 40;
  int collisions = 0;
};

RobotGlassGatePayload run_robot_glass_gate_preset(const RobotGlassGateQuery& query = {});
nlohmann::json emit_robot_glass_gate_json(const RobotGlassGatePayload& payload);

}  // namespace ingine::wave37
