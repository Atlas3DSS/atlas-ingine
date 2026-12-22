// Offline C++20 port of frm-tools@6bf53b1 Layer-0 atomics:
//   - graph_peel: O(n + |E|) 2-core leaf peeling, seed-anchored 1-WL color refinement,
//     stop-at-first-discrepancy invariant checks, and bounded symmetry breaking
//   - belnap: 4-valued epistemic logic ("00", "01", "10", "11")
//   - holes: fuzz-bounded 5-option hole remediation classifier
//   - quotient: quantized projection fiber ker(Pi) collision defect
//
// Zero network/API calls, CUDA-free, deterministic, and fail-closed.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ingine::wave37 {

using Edge = std::pair<std::int64_t, std::int64_t>;

struct NormalizedGraph {
  std::int64_t n_vertices = 0;
  std::vector<std::vector<std::int64_t>> adj;
};

struct Peel2CoreResult {
  std::int64_t n_vertices = 0;
  std::vector<std::vector<std::int64_t>> leaf_layers;
  std::int64_t peeled_count = 0;
  double peel_ratio = 0.0;
  std::vector<std::int64_t> core_vertices;
  std::vector<Edge> core_edges;
  bool has_cycle_core = false;
};

struct RefineResult {
  std::int64_t n_vertices = 0;
  int rounds = 0;
  std::vector<int> colors;
  int n_classes = 0;
  std::vector<std::int64_t> identifiable_vertices;
  std::vector<std::vector<std::int64_t>> stalled_classes;
  std::vector<Edge> mirror_twin_pairs;
  double stall_ratio = 0.0;
  std::string m39_trigger;  // "NONE", "TARGETED_PROBE", or "GLOBAL_VETO"
  std::vector<std::int64_t> next_probe_candidates;
};

struct DiscrepancyResult {
  std::string status;  // "DISCREPANCY", "SYMMETRY_WALL_UNRESOLVED", or "CANONICAL_MATCH"
  std::string stage;   // "vertex_count", "edge_count", "degree_multiset", "peel_2core",
                       // "color_histogram", "edge_color_signature", "refine_from_seeds"
  std::int64_t n_vertices = 0;
  double stall_ratio_g = 0.0;
  double stall_ratio_h = 0.0;
  std::string m39_trigger;
  std::vector<std::int64_t> next_probe_candidates_g;
};

struct SymmetryBreakResult {
  std::string status;  // "DISCREPANCY", "EXCEEDED_BOUND", or "NO_1BIT_DISCREPANCY"
  std::string stage;   // "vertex_count", "bfs_distance_and_bipartite_profile",
                       // "1bit_individualization_refinement", or ""
  std::int64_t n_vertices = 0;
  std::int64_t max_vertices = 0;
  bool certifies_zero_unknowns = false;
};

struct HoleClassification {
  std::string option;  // "MORE_POLICY", "LESS_POLICY", "MORE_AUDITORS", "FEWER_AUDITORS", "COMBO"
  std::string reason;
  double threshold = 0.25;
  double more_policy = 0.0;
  double less_policy = 0.0;
  double more_auditors = 0.0;
  double fewer_auditors = 0.0;
  bool policy_active = false;
  bool auditors_active = false;
};

struct QuotientCollisionResult {
  std::int64_t n_items = 0;
  std::int64_t n_fibers = 0;
  std::int64_t same_fiber_pairs = 0;
  std::int64_t discordant_pairs = 0;
  double collision_defect_rate = 0.0;
  std::int64_t colliding_fiber_count = 0;
  bool is_label_consistent = true;
};

// Round-half-to-even matching Python's round(x, decimals) with -0.0 normalized to +0.0.
double round_decimals(double val, int decimals);

// Validate and normalize a 2-bit Belnap code ("00", "01", "10", "11", or bracketed "[10]").
std::string belnap_validate(std::string_view code);
std::string belnap_classify(bool has_support, bool has_refutation);
std::string belnap_label(std::string_view code);

// Deterministic 5-option hole classifier (exact parity with frm_tools.atomics.holes.classify_hole).
HoleClassification classify_hole(double policy_defect_rate,
                                 double overconstraint_rate,
                                 double auditor_coverage,
                                 double auditor_redundancy,
                                 double threshold = 0.25);

// Validate and canonicalize a simple undirected graph into sorted adjacency lists.
NormalizedGraph normalize_graph(const std::vector<Edge>& edges,
                                std::optional<std::int64_t> n_vertices = std::nullopt);

// Iteratively peel degree <= 1 leaves in O(n + |E|) to isolate the irreducible 2-core.
Peel2CoreResult peel_2core(const std::vector<Edge>& edges,
                           std::optional<std::int64_t> n_vertices = std::nullopt);

// Deterministic seed-anchored 1-WL color refinement using explicit vertex->label map.
RefineResult refine_from_seeds(const std::vector<Edge>& edges,
                               const std::map<std::int64_t, std::string>& seed_map,
                               int rounds = 2,
                               std::optional<std::int64_t> n_vertices = std::nullopt);

// Convenience overload matching Python list-of-seeds -> "S0", "S1", ...
RefineResult refine_from_seed_list(const std::vector<Edge>& edges,
                                   const std::vector<std::int64_t>& seeds,
                                   int rounds = 2,
                                   std::optional<std::int64_t> n_vertices = std::nullopt);

// Compare G and H through ordered linear invariant checks, stopping at the exact first discrepancy.
DiscrepancyResult first_discrepancy(const std::vector<Edge>& edges_g,
                                    const std::vector<Edge>& edges_h,
                                    const std::map<std::int64_t, std::string>& seeds_g = {},
                                    const std::map<std::int64_t, std::string>& seeds_h = {},
                                    int rounds = 2,
                                    std::optional<std::int64_t> n_vertices = std::nullopt);

// Escalation check on small stalled cores (e.g. Cube Q3 vs. Mobius Ladder M8).
SymmetryBreakResult bounded_symmetry_break(const std::vector<Edge>& edges_g,
                                           const std::vector<Edge>& edges_h,
                                           std::int64_t max_vertices = 32,
                                           std::optional<std::int64_t> n_vertices = std::nullopt);

// Compute exact ker(Pi) collision defect over coordinates quantized to `quantize_decimals` (4dp default)
// with distinct vertex labels 0..n-1.
QuotientCollisionResult quotient_collision_defect_coords(
    const std::vector<std::vector<double>>& coords_projected,
    int quantize_decimals = 4);

}  // namespace ingine::wave37
