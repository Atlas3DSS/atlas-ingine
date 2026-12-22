// Offline C++20 Wave 37 fold-back functionals and fail-closed Draft 2020-12 contract emitters:
//   - flat_proj_gate/v1 (schemas/flat-proj-gate.schema.json)
//   - sheet_deck/v1     (schemas/sheet-deck.schema.json)
//
// Invariants enforced fail-closed at emission time:
//   1. certifies_zero_unknowns == false, external_api_calls == 0 (never silent)
//   2. Finite-only floating-point numbers (rejects NaN / +-Inf)
//   3. core_vertices_count <= n_vertices
//   4. GLOBAL_VETO or belnap == "11" <-> whitespace-trimmed non-empty wall_touch_statement (1..512 chars)
//   5. Lossless KKVZ rank == 0 normalized to null to match sheet_deck/v1 rank: null | 1..256
//   6. sha256_verified == false -> tier_honesty_badge == "TIER_3_WALL_TOUCH"
//   7. Round-trip verification callers must pass intrinsic chart coordinates (e.g. U[:,:r]*S[:r]),
//      never truncated ambient slices.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "ingine/graph_peel.h"

namespace ingine::wave37 {

using NodeId = std::variant<std::int64_t, std::string>;

struct PrecomputeGateResult {
  std::int64_t n_vertices = 0;
  std::int64_t core_vertices_count = 0;
  double peel_ratio = 0.0;
  bool peel_worthwhile = false;
  double compute_ratio_remaining = 0.0;
  double stall_ratio = 0.0;
  std::vector<Edge> mirror_twin_pairs;
  std::int64_t stalled_classes_count = 0;
  std::vector<std::int64_t> next_probe_candidates;
  std::string m39_trigger;
  std::string belnap;
  std::string belnap_label;
  std::optional<std::string> hole_option;
  std::string recommended_action;
  bool certifies_zero_unknowns = false;
};

struct RoundtripOptions {
  std::optional<std::vector<Edge>> edges_reconstructed;
  std::optional<std::vector<std::vector<double>>> coords_flat;
  std::optional<std::vector<std::vector<double>>> coords_reconstructed;
  double collapse_eps = 1e-6;
  double max_phantom_edge_rate = 0.05;
  double max_edge_loss_rate = 0.05;
  bool reject_planar_crossings = false;
};

struct RoundtripResult {
  std::int64_t n_vertices = 0;
  std::int64_t projected_dim = 0;
  std::int64_t flat_edges = 0;
  std::int64_t reconstructed_edges = 0;
  std::int64_t collapsed_pairs = 0;
  std::int64_t planar_crossing_artifacts = 0;
  std::int64_t phantom_edges = 0;
  std::int64_t lost_edges = 0;
  double phantom_edge_rate = 0.0;
  double edge_loss_rate = 0.0;
  std::optional<double> rel_l2;
  std::string belnap;
  std::string belnap_label;
  std::string verdict;  // "PASS_ROUNDTRIP" or "REJECT_PROJECTION_ARTIFACT"
  std::vector<std::string> failure_reasons;
  bool certifies_zero_unknowns = false;
};

struct FlatProjGatePayload {
  std::string schema_version = "flat_proj_gate/v1";
  bool certifies_zero_unknowns = false;
  std::int64_t n_vertices = 0;
  std::int64_t core_vertices_count = 0;
  double peel_ratio = 0.0;
  bool peel_worthwhile = false;
  double compute_ratio_remaining = 0.0;
  std::optional<double> gate_overhead_ms;
  std::string recommended_action;
  std::optional<std::string> roundtrip_verdict;
  std::optional<double> phantom_edge_rate;
  std::optional<double> edge_loss_rate;
  std::optional<std::int64_t> planar_crossing_artifacts;
  std::optional<std::int64_t> collapsed_pairs;
  std::optional<double> rel_l2;
  std::vector<std::string> failure_reasons;
  double stall_ratio = 0.0;
  std::vector<std::pair<NodeId, NodeId>> mirror_twin_pairs;
  std::int64_t stalled_classes_count = 0;
  std::vector<NodeId> next_probe_candidates;
  std::string belnap;
  std::optional<std::string> hole_option;
  std::string m39_trigger;
  std::optional<std::string> wall_touch_statement;
};

struct SheetDeckPayload {
  std::string schema_version = "sheet_deck/v1";
  bool certifies_zero_unknowns = false;
  std::string deck_kind;  // "int4_bullion_slide_deck", "branchless_rank6_microfiche", "kkvz_voice_cartridge"
  std::optional<std::string> quality_dial_bits;  // "00", "01", "10", "11", or nullopt
  // Raw rank input: 0 is normalized to nullopt when emitting lossless sheet_deck/v1 payloads.
  std::optional<std::int64_t> rank;
  std::int64_t card_bytes = 0;
  std::string payload_sha256;
  bool sha256_verified = false;
  std::optional<double> rel_l2;
  std::optional<double> mean_cosine;
  int external_api_calls = 0;
  std::optional<std::string> pronunciation_ledger_sha256;
  std::string tier_honesty_badge;  // "TIER_0_PRUNED", "TIER_1_LOSSY_MEASURED", "TIER_2_PROBE_NEEDED", "TIER_3_WALL_TOUCH"
};

// Layer-1 pre-compute pruning + symmetry-wall gate (exact parity with frm-tools@6bf53b1).
PrecomputeGateResult precompute_graph_gate(
    const std::vector<Edge>& edges,
    const std::map<std::int64_t, std::string>& seed_map = {},
    int rounds = 2,
    double min_peel_savings = 0.15,
    std::optional<std::int64_t> n_vertices = std::nullopt);

PrecomputeGateResult precompute_graph_gate_seed_list(
    const std::vector<Edge>& edges,
    const std::vector<std::int64_t>& seeds,
    int rounds = 2,
    double min_peel_savings = 0.15,
    std::optional<std::int64_t> n_vertices = std::nullopt);

// Strict 2D planar crossing count between non-incident edges.
std::int64_t count_planar_crossings(const std::vector<Edge>& edges,
                                    const std::vector<std::vector<double>>& coords_2d);

// Round-trip projection falsifier (must receive intrinsic chart coordinates, not ambient slices).
RoundtripResult verify_projection_roundtrip(
    const std::vector<Edge>& edges_flat,
    const std::vector<std::vector<double>>& coords_projected,
    const RoundtripOptions& opts = {});

// Adapt PrecomputeGateResult + optional RoundtripResult into a validated FlatProjGatePayload.
FlatProjGatePayload build_flat_proj_payload(
    const PrecomputeGateResult& gate,
    std::optional<double> gate_overhead_ms = std::nullopt,
    const std::optional<RoundtripResult>& roundtrip = std::nullopt,
    std::optional<std::string> wall_touch_statement = std::nullopt);

// Validate all locked schema + UX lockstep invariants fail-closed and serialize to JSON.
nlohmann::json emit_flat_proj_gate_json(const FlatProjGatePayload& payload);

// Normalize lossless rank=0 -> nullopt, validate all locked invariants fail-closed, and serialize to JSON.
nlohmann::json emit_sheet_deck_json(const SheetDeckPayload& payload);

// Offline KKVZ0001 binary cartridge inspector: verifies magic, header JSON, and FIPS 180-4 SHA-256
// over the raw compressed payload, normalizes lossless rank=0 -> nullopt, and emits sheet_deck/v1.
// Tampered payload SHA-256 sets sha256_verified=false and forces tier_honesty_badge="TIER_3_WALL_TOUCH".
SheetDeckPayload inspect_kkvz_bytes(
    const std::uint8_t* data,
    std::size_t size,
    std::optional<double> rel_l2 = std::nullopt,
    std::optional<double> mean_cosine = std::nullopt,
    std::optional<std::string> pronunciation_ledger_sha256 = std::nullopt);

SheetDeckPayload inspect_kkvz_file(
    const std::filesystem::path& path,
    std::optional<double> rel_l2 = std::nullopt,
    std::optional<double> mean_cosine = std::nullopt,
    std::optional<std::string> pronunciation_ledger_sha256 = std::nullopt);

}  // namespace ingine::wave37
