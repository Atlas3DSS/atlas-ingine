// SPDX-License-Identifier: Apache-2.0
// Native C++20 Driver & Draft 2020-12 Telemetry Emitter for:
//   - Atlas Tenet Causal Shadow-Gym Bytecode VM (atlas.tenet_vm.v1 / Core v1.1)
//   - Standardized 2x2 Flea-Bitten Twin-Gym Envelope (atlas.flea_twin_gym.v1)
//
// Contract: schemas/tenet-vm.schema.json (tenet_vm/v1)
// Routes:   CLI  `ingine-wave37-emit --tenet-vm`
//           HTTP `GET /v1/platonic/tenet-vm`
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ingine/atlas_tenet_vm.h"

namespace ingine::wave37 {

struct TenetQuadTelemetry {
  int quad_id = 0;               // 0..3
  std::string quad_label;        // "W-/MP" | "W-/HS" | "W+/MP" | "W+/HS"
  bool w_long = false;
  bool hs_surp = false;
  std::int32_t regret_q12 = 0;   // [-32768, 65535]
  std::string witness_state = "MAYBE";  // "CRAP" | "MAYBE" | "PROBABLY" | "NOT_CRAP"
  int gain_q8 = 128;             // 0 | 128 | 224 | 256
  int sample_raw_p_q8 = 220;     // raw probe input in [1..255]
  int gated_p_q8 = 128;          // 128 when CRAP or enabled==false
  std::uint32_t obs_count = 0;
  std::uint32_t brine_count = 0;
};

struct TwinGymInvariant {
  std::string name;
  bool passed = true;
  std::string detail;
};

struct TwinGymCell {
  std::string quad;       // "W+/MP" | "W-/MP" | "W+/HS" | "W-/HS"
  std::string label;
  std::string mechanism;
  std::string status;     // "FEASIBLE_PASS" | "BRINED_INVARIANT_FAIL" | "PENDING_MEASUREMENT"
  std::optional<double> metric_value;
  double surprise_bits = 0.0;
  std::vector<TwinGymInvariant> invariants;
  std::string evidence_ref;
};

struct TwinGymCategorySummary {
  std::string category_id;
  std::string title;
  double prior_uncertainty_share = 1.0;
  std::string metric_name;
  std::string metric_unit;
  bool lower_is_better = true;
  std::string missing_1bit_observable;
  std::vector<TwinGymCell> cells;
};

struct TenetVmQuery {
  std::string scenario = "regime_split_rehab";  // regime_split_rehab | toggle_off | is2_fsm_fault_probe | seam_decay_stress
  bool enabled = false;
  int seam_decay_shift = 5;   // [1..15]
  int ticks_phase_a = 8000;   // [100..20000]
  int ticks_phase_b = 4000;   // [100..20000]
};

struct TenetVmPayload {
  std::string schema_version = "tenet_vm/v1";
  bool certifies_zero_unknowns = false;
  int external_api_calls = 0;
  bool zero_pickle = true;
  bool zero_float_rtl = true;
  int gpu_count = 0;
  bool default_off = true;
  bool enabled = false;
  int sizeof_vm_bytes = static_cast<int>(sizeof(atlas_tenet::Vm<20u, 4u>));
  int sizeof_insn_bytes = static_cast<int>(sizeof(atlas_tenet::Insn));
  double toggle_off_exact_diff = 0.0;
  std::string source_repo = "Atlas3DSS/atlas-ingine";
  std::string source_commit = "239429b694ad";
  std::string http_route = "GET /v1/platonic/tenet-vm";
  std::string cli_command = "ingine-wave37-emit --tenet-vm";

  // VM runtime telemetry
  std::string scenario = "regime_split_rehab";
  int n_channels = 20;
  int active_channel = 0;
  int seam_decay_shift = 5;
  std::uint64_t tick_seq = 0;
  int cur_quad = 0;
  std::uint32_t invariant_faults = 0;
  bool audit_invariants_ok = true;
  bool bytecode_memcmp_zero = false;
  bool is2_fsm_guard_verified = false;
  int seam_rehab_ticks = -1;  // -1 if no rehab triggered (e.g., toggle_off)
  double ns_per_tick = 0.0;
  double q0_ungated_bleed_bits = 0.0;
  double q0_gated_bleed_bits = 0.0;
  double q0_zero_dilution_bleed_bits = 0.0;
  double q3_gated_save_bits = 0.0;
  std::uint32_t brines_q0 = 0;

  // ROM bounds verification
  int surp_lut_entries = 256;
  int surp_lut_q12_min = 12;
  int surp_lut_q12_max = 36864;
  int decay_lut_entries = 64;
  int decay_lut_q8_max = 256;
  int decay_lut_q8_min = 0;

  std::array<TenetQuadTelemetry, 4> quads{};

  // Companion 2x2 Flea-Bitten Twin-Gym block (atlas.flea_twin_gym.v1)
  std::string twin_gym_experiment_id = "tenet_vm_runtime_as_training_2x2";
  std::string twin_gym_objective = "Bound causal 2x2 shadow-gym gating & seam-rehab envelope under IS-1/IS-2/IS-3";
  std::vector<TwinGymCategorySummary> twin_gym_categories;
};

TenetVmPayload run_tenet_vm_preset(const TenetVmQuery& query = {});
nlohmann::json emit_tenet_vm_json(const TenetVmPayload& payload);

}  // namespace ingine::wave37
