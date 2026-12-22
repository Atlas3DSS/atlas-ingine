#include "ingine/wave37_contracts.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/sha256.h"

namespace ingine::wave37 {

namespace {

constexpr const char* kDefaultWallTouchStatement =
    "M39 symmetry wall reached: unseeded local refinement stalled; exact escalation required.";

std::string trim_whitespace(std::string_view sv) {
  std::size_t start = 0;
  std::size_t end = sv.size();
  while (start < end && std::isspace(static_cast<unsigned char>(sv[start]))) {
    ++start;
  }
  while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) {
    --end;
  }
  return std::string(sv.substr(start, end - start));
}

bool is_lower_sha256_hex(std::string_view s) noexcept {
  if (s.size() != 64u) {
    return false;
  }
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
      return false;
    }
  }
  return true;
}

double require_finite(double v, const char* name) {
  if (!std::isfinite(v)) {
    throw std::invalid_argument(std::string(name) + " must be finite (NaN/Inf rejected)");
  }
  return v;
}

double require_nonneg(double v, const char* name) {
  require_finite(v, name);
  if (v < 0.0) {
    throw std::invalid_argument(std::string(name) + " must be >= 0.0");
  }
  return v;
}

double require_unit_range(double v, const char* name) {
  require_finite(v, name);
  if (v < 0.0 || v > 1.0) {
    throw std::invalid_argument(std::string(name) + " must be in [0.0, 1.0]");
  }
  return v;
}

nlohmann::json node_id_to_json(const NodeId& id, const char* field_name) {
  if (std::holds_alternative<std::int64_t>(id)) {
    const std::int64_t v = std::get<std::int64_t>(id);
    if (v < 0) {
      throw std::invalid_argument(std::string(field_name) + " integer node_id must be >= 0");
    }
    return v;
  }
  const std::string& s = std::get<std::string>(id);
  if (s.empty() || s.size() > 128u) {
    throw std::invalid_argument(std::string(field_name) + " string node_id must be 1..128 bytes");
  }
  return s;
}

double orient2d(double ax, double ay, double bx, double by, double cx, double cy) noexcept {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

bool segments_strictly_cross(double p1x, double p1y, double p2x, double p2y,
                             double p3x, double p3y, double p4x, double p4y,
                             double eps = 1e-9) noexcept {
  const double o1 = orient2d(p1x, p1y, p2x, p2y, p3x, p3y);
  const double o2 = orient2d(p1x, p1y, p2x, p2y, p4x, p4y);
  const double o3 = orient2d(p3x, p3y, p4x, p4y, p1x, p1y);
  const double o4 = orient2d(p3x, p3y, p4x, p4y, p2x, p2y);
  return (o1 * o2 < -eps) && (o3 * o4 < -eps);
}

bool is_valid_recommended_action(std::string_view s) noexcept {
  return s == "PRUNE_TO_2CORE" || s == "RUN_FULL_GRAPH" || s == "PROBE_MIRROR_TWINS" ||
         s == "PROBE_STALLED_CLASS" || s == "ESCALATE_M39_EXACT";
}

bool is_valid_failure_reason(std::string_view s) noexcept {
  return s == "KER_PI_VERTEX_COLLAPSE" || s == "PHANTOM_EDGE_RATE_EXCEEDED" ||
         s == "EDGE_LOSS_RATE_EXCEEDED" || s == "PLANAR_CROSSING_ARTIFACT";
}

bool is_valid_hole_option(std::string_view s) noexcept {
  return s == "MORE_POLICY" || s == "LESS_POLICY" || s == "MORE_AUDITORS" ||
         s == "FEWER_AUDITORS" || s == "COMBO";
}

bool is_valid_m39_trigger(std::string_view s) noexcept {
  return s == "NONE" || s == "TARGETED_PROBE" || s == "GLOBAL_VETO";
}

bool is_valid_deck_kind(std::string_view s) noexcept {
  return s == "int4_bullion_slide_deck" || s == "branchless_rank6_microfiche" ||
         s == "kkvz_voice_cartridge";
}

bool is_valid_dial_bits(std::string_view s) noexcept {
  return s == "00" || s == "01" || s == "10" || s == "11";
}

bool is_valid_tier_badge(std::string_view s) noexcept {
  return s == "TIER_0_PRUNED" || s == "TIER_1_LOSSY_MEASURED" ||
         s == "TIER_2_PROBE_NEEDED" || s == "TIER_3_WALL_TOUCH";
}

}  // namespace

PrecomputeGateResult precompute_graph_gate(const std::vector<Edge>& edges,
                                           const std::map<std::int64_t, std::string>& seed_map,
                                           int rounds,
                                           double min_peel_savings,
                                           std::optional<std::int64_t> n_vertices) {
  require_unit_range(min_peel_savings, "min_peel_savings");
  const Peel2CoreResult peel = peel_2core(edges, n_vertices);
  const std::int64_t n = peel.n_vertices;
  const RefineResult ref = refine_from_seeds(edges, seed_map, rounds, n);

  const bool peel_worthwhile = (peel.peel_ratio >= min_peel_savings);
  const double compute_ratio_remaining =
      (n > 0) ? round_decimals(static_cast<double>(peel.core_vertices.size()) / static_cast<double>(n), 6) : 0.0;

  PrecomputeGateResult out;
  out.n_vertices = n;
  out.core_vertices_count = static_cast<std::int64_t>(peel.core_vertices.size());
  out.peel_ratio = peel.peel_ratio;
  out.peel_worthwhile = peel_worthwhile;
  out.compute_ratio_remaining = compute_ratio_remaining;
  out.stall_ratio = ref.stall_ratio;
  out.mirror_twin_pairs = ref.mirror_twin_pairs;
  out.stalled_classes_count = static_cast<std::int64_t>(ref.stalled_classes.size());
  out.next_probe_candidates = ref.next_probe_candidates;
  out.m39_trigger = ref.m39_trigger;
  out.certifies_zero_unknowns = false;

  if (ref.m39_trigger == "GLOBAL_VETO") {
    out.belnap = belnap_validate("11");
    out.recommended_action = "ESCALATE_M39_EXACT";
    out.hole_option = classify_hole(1.0, 0.0, 0.0, 0.0).option;
  } else if (!ref.mirror_twin_pairs.empty() || !ref.stalled_classes.empty()) {
    out.belnap = belnap_validate("00");
    out.recommended_action = !ref.mirror_twin_pairs.empty() ? "PROBE_MIRROR_TWINS" : "PROBE_STALLED_CLASS";
    out.hole_option = classify_hole(0.0, 0.0, std::max(0.0, 1.0 - ref.stall_ratio), 0.0).option;
  } else {
    out.belnap = belnap_validate("10");
    out.recommended_action = peel_worthwhile ? "PRUNE_TO_2CORE" : "RUN_FULL_GRAPH";
    out.hole_option = std::nullopt;
  }
  out.belnap_label = belnap_label(out.belnap);
  return out;
}

PrecomputeGateResult precompute_graph_gate_seed_list(const std::vector<Edge>& edges,
                                                     const std::vector<std::int64_t>& seeds,
                                                     int rounds,
                                                     double min_peel_savings,
                                                     std::optional<std::int64_t> n_vertices) {
  std::map<std::int64_t, std::string> seed_map;
  for (std::size_t idx = 0; idx < seeds.size(); ++idx) {
    seed_map[seeds[idx]] = "S" + std::to_string(idx);
  }
  return precompute_graph_gate(edges, seed_map, rounds, min_peel_savings, n_vertices);
}

std::int64_t count_planar_crossings(const std::vector<Edge>& edges,
                                    const std::vector<std::vector<double>>& coords_2d) {
  const std::int64_t n = static_cast<std::int64_t>(coords_2d.size());
  for (const auto& pt : coords_2d) {
    if (pt.size() < 2u || !std::isfinite(pt[0]) || !std::isfinite(pt[1])) {
      throw std::invalid_argument("coords_2d entries must have at least 2 finite coordinates");
    }
  }
  const NormalizedGraph g = normalize_graph(edges, n);
  std::vector<Edge> edge_list;
  for (std::int64_t u = 0; u < n; ++u) {
    for (std::int64_t v : g.adj[static_cast<std::size_t>(u)]) {
      if (u < v) {
        edge_list.emplace_back(u, v);
      }
    }
  }
  std::int64_t crossings = 0;
  for (std::size_t i = 0; i < edge_list.size(); ++i) {
    const auto [u1, v1] = edge_list[i];
    for (std::size_t j = i + 1; j < edge_list.size(); ++j) {
      const auto [u2, v2] = edge_list[j];
      if (u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2) {
        continue;
      }
      const auto& p1 = coords_2d[static_cast<std::size_t>(u1)];
      const auto& p2 = coords_2d[static_cast<std::size_t>(v1)];
      const auto& p3 = coords_2d[static_cast<std::size_t>(u2)];
      const auto& p4 = coords_2d[static_cast<std::size_t>(v2)];
      if (segments_strictly_cross(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1], p4[0], p4[1])) {
        ++crossings;
      }
    }
  }
  return crossings;
}

RoundtripResult verify_projection_roundtrip(const std::vector<Edge>& edges_flat,
                                            const std::vector<std::vector<double>>& coords_projected,
                                            const RoundtripOptions& opts) {
  require_nonneg(opts.collapse_eps, "collapse_eps");
  require_nonneg(opts.max_phantom_edge_rate, "max_phantom_edge_rate");
  require_nonneg(opts.max_edge_loss_rate, "max_edge_loss_rate");

  if (coords_projected.empty()) {
    throw std::invalid_argument("coords_projected must be non-empty");
  }
  const std::int64_t n = static_cast<std::int64_t>(coords_projected.size());
  const NormalizedGraph g_flat = normalize_graph(edges_flat, n);
  const std::size_t dim = coords_projected[0].size();
  if (dim == 0u) {
    throw std::invalid_argument("all projected coordinates must share a positive dimension");
  }
  for (const auto& row : coords_projected) {
    if (row.size() != dim) {
      throw std::invalid_argument("all projected coordinates must share a positive dimension");
    }
    for (double x : row) {
      require_finite(x, "coords_projected");
    }
  }

  // 1. Pairwise ker(Pi) vertex collapse check in intrinsic projected chart coordinates.
  std::int64_t collapsed_pairs = 0;
  const double eps2 = opts.collapse_eps * opts.collapse_eps;
  for (std::int64_t i = 0; i < n; ++i) {
    const auto& pi = coords_projected[static_cast<std::size_t>(i)];
    for (std::int64_t j = i + 1; j < n; ++j) {
      const auto& pj = coords_projected[static_cast<std::size_t>(j)];
      double d2 = 0.0;
      for (std::size_t k = 0; k < dim; ++k) {
        const double diff = pi[k] - pj[k];
        d2 += diff * diff;
      }
      if (d2 <= eps2) {
        ++collapsed_pairs;
      }
    }
  }

  // 2. Planar crossing artifacts when projected chart is 2D.
  const std::int64_t planar_crossings = (dim == 2u) ? count_planar_crossings(edges_flat, coords_projected) : 0;

  // 3. Flat vs reconstructed edge drift.
  std::set<Edge> flat_set;
  for (std::int64_t u = 0; u < n; ++u) {
    for (std::int64_t v : g_flat.adj[static_cast<std::size_t>(u)]) {
      if (u < v) flat_set.insert({u, v});
    }
  }
  std::set<Edge> rec_set;
  if (opts.edges_reconstructed.has_value()) {
    const NormalizedGraph g_rec = normalize_graph(*opts.edges_reconstructed, n);
    for (std::int64_t u = 0; u < n; ++u) {
      for (std::int64_t v : g_rec.adj[static_cast<std::size_t>(u)]) {
        if (u < v) rec_set.insert({u, v});
      }
    }
  } else {
    rec_set = flat_set;
  }

  std::int64_t phantom_edges = 0;
  for (const auto& e : rec_set) {
    if (flat_set.find(e) == flat_set.end()) ++phantom_edges;
  }
  std::int64_t lost_edges = 0;
  for (const auto& e : flat_set) {
    if (rec_set.find(e) == rec_set.end()) ++lost_edges;
  }
  const double denom = static_cast<double>(std::max<std::size_t>(flat_set.size(), 1u));
  const double phantom_rate = round_decimals(static_cast<double>(phantom_edges) / denom, 6);
  const double loss_rate = round_decimals(static_cast<double>(lost_edges) / denom, 6);

  // 4. Quantized projection fiber collision check via Layer-0 quotient atomic (4dp).
  const QuotientCollisionResult col_info = quotient_collision_defect_coords(coords_projected, 4);

  // 5. Optional relative L2 reconstruction metric (aligned with frm-tools main@6bf53b1).
  std::optional<double> rel_l2;
  if (opts.coords_flat.has_value() || opts.coords_reconstructed.has_value()) {
    if (!opts.coords_flat.has_value() || !opts.coords_reconstructed.has_value()) {
      throw std::invalid_argument("coords_flat and coords_reconstructed must both be provided together");
    }
    const auto& cf = *opts.coords_flat;
    const auto& cr = *opts.coords_reconstructed;
    if (static_cast<std::int64_t>(cf.size()) != n || static_cast<std::int64_t>(cr.size()) != n) {
      throw std::invalid_argument("coords_flat and coords_reconstructed must match n_vertices");
    }
    double num_sq = 0.0;
    double den_sq = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
      const auto& rf = cf[static_cast<std::size_t>(i)];
      const auto& rr = cr[static_cast<std::size_t>(i)];
      if (rf.size() != rr.size()) {
        throw std::invalid_argument("coords_flat and coords_reconstructed row dimensions must match");
      }
      for (std::size_t k = 0; k < rf.size(); ++k) {
        const double xf = require_finite(rf[k], "coords_flat");
        const double xr = require_finite(rr[k], "coords_reconstructed");
        const double df = xf - xr;
        num_sq += df * df;
        den_sq += xf * xf;
      }
    }
    rel_l2 = round_decimals(std::sqrt(num_sq) / std::max(std::sqrt(den_sq), 1e-12), 6);
  }

  std::vector<std::string> reasons;
  if (collapsed_pairs > 0 || col_info.discordant_pairs > 0) {
    reasons.emplace_back("KER_PI_VERTEX_COLLAPSE");
  }
  if (phantom_rate > opts.max_phantom_edge_rate) {
    reasons.emplace_back("PHANTOM_EDGE_RATE_EXCEEDED");
  }
  if (loss_rate > opts.max_edge_loss_rate) {
    reasons.emplace_back("EDGE_LOSS_RATE_EXCEEDED");
  }
  if (opts.reject_planar_crossings && planar_crossings > 0) {
    reasons.emplace_back("PLANAR_CROSSING_ARTIFACT");
  }

  const bool passed = reasons.empty();
  const std::string b_code = belnap_classify(passed, !passed);
  RoundtripResult res;
  res.n_vertices = n;
  res.projected_dim = static_cast<std::int64_t>(dim);
  res.flat_edges = static_cast<std::int64_t>(flat_set.size());
  res.reconstructed_edges = static_cast<std::int64_t>(rec_set.size());
  res.collapsed_pairs = collapsed_pairs;
  res.planar_crossing_artifacts = planar_crossings;
  res.phantom_edges = phantom_edges;
  res.lost_edges = lost_edges;
  res.phantom_edge_rate = phantom_rate;
  res.edge_loss_rate = loss_rate;
  res.rel_l2 = rel_l2;
  res.belnap = b_code;
  res.belnap_label = belnap_label(b_code);
  res.verdict = passed ? "PASS_ROUNDTRIP" : "REJECT_PROJECTION_ARTIFACT";
  res.failure_reasons = std::move(reasons);
  res.certifies_zero_unknowns = false;
  return res;
}

FlatProjGatePayload build_flat_proj_payload(const PrecomputeGateResult& gate,
                                            std::optional<double> gate_overhead_ms,
                                            const std::optional<RoundtripResult>& roundtrip,
                                            std::optional<std::string> wall_touch_statement) {
  FlatProjGatePayload p;
  p.schema_version = "flat_proj_gate/v1";
  p.certifies_zero_unknowns = false;
  p.n_vertices = gate.n_vertices;
  p.core_vertices_count = gate.core_vertices_count;
  p.peel_ratio = gate.peel_ratio;
  p.peel_worthwhile = gate.peel_worthwhile;
  p.compute_ratio_remaining = gate.compute_ratio_remaining;
  p.gate_overhead_ms = gate_overhead_ms;
  p.recommended_action = gate.recommended_action;

  if (roundtrip.has_value()) {
    p.roundtrip_verdict = roundtrip->verdict;
    p.phantom_edge_rate = roundtrip->phantom_edge_rate;
    p.edge_loss_rate = roundtrip->edge_loss_rate;
    p.planar_crossing_artifacts = roundtrip->planar_crossing_artifacts;
    p.collapsed_pairs = roundtrip->collapsed_pairs;
    p.rel_l2 = roundtrip->rel_l2;
    p.failure_reasons = roundtrip->failure_reasons;
  }

  p.stall_ratio = gate.stall_ratio;
  const std::size_t twin_cap = std::min<std::size_t>(gate.mirror_twin_pairs.size(), 64u);
  p.mirror_twin_pairs.reserve(twin_cap);
  for (std::size_t i = 0; i < twin_cap; ++i) {
    p.mirror_twin_pairs.emplace_back(NodeId(gate.mirror_twin_pairs[i].first),
                                     NodeId(gate.mirror_twin_pairs[i].second));
  }
  p.stalled_classes_count = gate.stalled_classes_count;
  const std::size_t probe_cap = std::min<std::size_t>(gate.next_probe_candidates.size(), 16u);
  p.next_probe_candidates.reserve(probe_cap);
  for (std::size_t i = 0; i < probe_cap; ++i) {
    p.next_probe_candidates.emplace_back(NodeId(gate.next_probe_candidates[i]));
  }

  p.belnap = gate.belnap;
  p.hole_option = gate.hole_option;
  p.m39_trigger = gate.m39_trigger;

  const bool is_wall = (gate.m39_trigger == "GLOBAL_VETO" || gate.belnap == "11");
  if (is_wall) {
    if (!wall_touch_statement.has_value() || trim_whitespace(*wall_touch_statement).empty()) {
      p.wall_touch_statement = kDefaultWallTouchStatement;
    } else {
      p.wall_touch_statement = trim_whitespace(*wall_touch_statement);
    }
  } else {
    p.wall_touch_statement = std::nullopt;
  }
  return p;
}

nlohmann::json emit_flat_proj_gate_json(const FlatProjGatePayload& payload) {
  if (payload.schema_version != "flat_proj_gate/v1") {
    throw std::invalid_argument("schema_version must be 'flat_proj_gate/v1'");
  }
  if (payload.certifies_zero_unknowns != false) {
    throw std::invalid_argument("certifies_zero_unknowns must be false");
  }
  if (payload.n_vertices < 0 || payload.core_vertices_count < 0) {
    throw std::invalid_argument("n_vertices and core_vertices_count must be >= 0");
  }
  if (payload.core_vertices_count > payload.n_vertices) {
    throw std::invalid_argument("core_vertices_count must be <= n_vertices");
  }
  const double peel_ratio = require_unit_range(payload.peel_ratio, "peel_ratio");
  const double compute_ratio_remaining =
      require_unit_range(payload.compute_ratio_remaining, "compute_ratio_remaining");
  const double stall_ratio = require_unit_range(payload.stall_ratio, "stall_ratio");
  if (payload.gate_overhead_ms.has_value()) {
    require_nonneg(*payload.gate_overhead_ms, "gate_overhead_ms");
  }
  if (!is_valid_recommended_action(payload.recommended_action)) {
    throw std::invalid_argument("invalid recommended_action");
  }
  if (payload.recommended_action == "PRUNE_TO_2CORE") {
    if (!payload.peel_worthwhile || peel_ratio < 0.15) {
      throw std::invalid_argument("PRUNE_TO_2CORE requires peel_worthwhile=true and peel_ratio >= 0.15");
    }
  }
  if (payload.stalled_classes_count < 0) {
    throw std::invalid_argument("stalled_classes_count must be >= 0");
  }
  if (payload.mirror_twin_pairs.size() > 64u) {
    throw std::invalid_argument("mirror_twin_pairs exceeds maxItems 64");
  }
  if (payload.next_probe_candidates.size() > 16u) {
    throw std::invalid_argument("next_probe_candidates exceeds maxItems 16");
  }
  if (!is_valid_dial_bits(payload.belnap)) {
    throw std::invalid_argument("belnap must be one of 00, 01, 10, 11");
  }
  if (payload.hole_option.has_value() && !is_valid_hole_option(*payload.hole_option)) {
    throw std::invalid_argument("invalid hole_option");
  }
  if (!is_valid_m39_trigger(payload.m39_trigger)) {
    throw std::invalid_argument("invalid m39_trigger");
  }

  // Round-trip cross-field invariants.
  if (!payload.roundtrip_verdict.has_value()) {
    if (payload.phantom_edge_rate.has_value() || payload.edge_loss_rate.has_value() ||
        payload.planar_crossing_artifacts.has_value() || payload.collapsed_pairs.has_value() ||
        payload.rel_l2.has_value() || !payload.failure_reasons.empty()) {
      throw std::invalid_argument(
          "null roundtrip_verdict requires all roundtrip metrics null and failure_reasons empty");
    }
  } else {
    const std::string& rv = *payload.roundtrip_verdict;
    if (rv != "PASS_ROUNDTRIP" && rv != "REJECT_PROJECTION_ARTIFACT") {
      throw std::invalid_argument("invalid roundtrip_verdict");
    }
    if (payload.phantom_edge_rate.has_value()) {
      require_nonneg(*payload.phantom_edge_rate, "phantom_edge_rate");
    }
    if (payload.edge_loss_rate.has_value()) {
      require_unit_range(*payload.edge_loss_rate, "edge_loss_rate");
    }
    if (payload.planar_crossing_artifacts.has_value() && *payload.planar_crossing_artifacts < 0) {
      throw std::invalid_argument("planar_crossing_artifacts must be >= 0");
    }
    if (payload.collapsed_pairs.has_value() && *payload.collapsed_pairs < 0) {
      throw std::invalid_argument("collapsed_pairs must be >= 0");
    }
    if (payload.rel_l2.has_value()) {
      require_nonneg(*payload.rel_l2, "rel_l2");
    }
    if (payload.failure_reasons.size() > 4u) {
      throw std::invalid_argument("failure_reasons exceeds maxItems 4");
    }
    std::set<std::string> seen_reasons;
    for (const auto& r : payload.failure_reasons) {
      if (!is_valid_failure_reason(r)) {
        throw std::invalid_argument("invalid failure_reason");
      }
      if (!seen_reasons.insert(r).second) {
        throw std::invalid_argument("duplicate failure_reason");
      }
    }
    if (rv == "PASS_ROUNDTRIP") {
      if (!payload.failure_reasons.empty()) {
        throw std::invalid_argument("PASS_ROUNDTRIP requires empty failure_reasons");
      }
      if (!payload.collapsed_pairs.has_value() || *payload.collapsed_pairs != 0) {
        throw std::invalid_argument("PASS_ROUNDTRIP requires collapsed_pairs == 0");
      }
    } else if (rv == "REJECT_PROJECTION_ARTIFACT") {
      if (payload.failure_reasons.empty()) {
        throw std::invalid_argument("REJECT_PROJECTION_ARTIFACT requires at least one failure_reason");
      }
    }
  }

  // Wall-touch invariant (lockstep: whitespace-trimmed non-empty on GLOBAL_VETO/11, null otherwise).
  const bool is_wall = (payload.m39_trigger == "GLOBAL_VETO" || payload.belnap == "11");
  nlohmann::json wall_json = nullptr;
  if (is_wall) {
    if (!payload.wall_touch_statement.has_value()) {
      throw std::invalid_argument("GLOBAL_VETO / belnap=11 requires non-empty wall_touch_statement");
    }
    const std::string trimmed = trim_whitespace(*payload.wall_touch_statement);
    if (trimmed.empty() || trimmed.size() > 512u) {
      throw std::invalid_argument("wall_touch_statement must be trimmed non-empty and <= 512 chars");
    }
    wall_json = trimmed;
  } else if (payload.wall_touch_statement.has_value()) {
    throw std::invalid_argument("wall_touch_statement must be null unless GLOBAL_VETO or belnap=11");
  }

  nlohmann::json twins = nlohmann::json::array();
  for (const auto& [a, b] : payload.mirror_twin_pairs) {
    twins.push_back(nlohmann::json::array({node_id_to_json(a, "mirror_twin_pairs"),
                                           node_id_to_json(b, "mirror_twin_pairs")}));
  }
  nlohmann::json probes = nlohmann::json::array();
  for (const auto& nid : payload.next_probe_candidates) {
    probes.push_back(node_id_to_json(nid, "next_probe_candidates"));
  }

  nlohmann::json j;
  j["schema_version"] = payload.schema_version;
  j["certifies_zero_unknowns"] = false;
  j["n_vertices"] = payload.n_vertices;
  j["core_vertices_count"] = payload.core_vertices_count;
  j["peel_ratio"] = peel_ratio;
  j["peel_worthwhile"] = payload.peel_worthwhile;
  j["compute_ratio_remaining"] = compute_ratio_remaining;
  j["gate_overhead_ms"] = payload.gate_overhead_ms.has_value() ? nlohmann::json(*payload.gate_overhead_ms) : nlohmann::json(nullptr);
  j["recommended_action"] = payload.recommended_action;
  j["roundtrip_verdict"] = payload.roundtrip_verdict.has_value() ? nlohmann::json(*payload.roundtrip_verdict) : nlohmann::json(nullptr);
  j["phantom_edge_rate"] = payload.phantom_edge_rate.has_value() ? nlohmann::json(*payload.phantom_edge_rate) : nlohmann::json(nullptr);
  j["edge_loss_rate"] = payload.edge_loss_rate.has_value() ? nlohmann::json(*payload.edge_loss_rate) : nlohmann::json(nullptr);
  j["planar_crossing_artifacts"] = payload.planar_crossing_artifacts.has_value() ? nlohmann::json(*payload.planar_crossing_artifacts) : nlohmann::json(nullptr);
  j["collapsed_pairs"] = payload.collapsed_pairs.has_value() ? nlohmann::json(*payload.collapsed_pairs) : nlohmann::json(nullptr);
  j["rel_l2"] = payload.rel_l2.has_value() ? nlohmann::json(*payload.rel_l2) : nlohmann::json(nullptr);
  j["failure_reasons"] = payload.failure_reasons;
  j["stall_ratio"] = stall_ratio;
  j["mirror_twin_pairs"] = std::move(twins);
  j["stalled_classes_count"] = payload.stalled_classes_count;
  j["next_probe_candidates"] = std::move(probes);
  j["belnap"] = payload.belnap;
  j["hole_option"] = payload.hole_option.has_value() ? nlohmann::json(*payload.hole_option) : nlohmann::json(nullptr);
  j["m39_trigger"] = payload.m39_trigger;
  j["wall_touch_statement"] = std::move(wall_json);
  return j;
}

nlohmann::json emit_sheet_deck_json(const SheetDeckPayload& payload) {
  if (payload.schema_version != "sheet_deck/v1") {
    throw std::invalid_argument("schema_version must be 'sheet_deck/v1'");
  }
  if (payload.certifies_zero_unknowns != false) {
    throw std::invalid_argument("certifies_zero_unknowns must be false");
  }
  if (payload.external_api_calls != 0) {
    throw std::invalid_argument("external_api_calls must be 0");
  }
  if (!is_valid_deck_kind(payload.deck_kind)) {
    throw std::invalid_argument("invalid deck_kind");
  }
  if (payload.quality_dial_bits.has_value() && !is_valid_dial_bits(*payload.quality_dial_bits)) {
    throw std::invalid_argument("quality_dial_bits must be 00, 01, 10, 11, or null");
  }

  // Lockstep rule: normalize lossless rank == 0 -> null (matches sheet_deck/v1 rank: null | 1..256).
  std::optional<std::int64_t> norm_rank = payload.rank;
  if (norm_rank.has_value()) {
    if (*norm_rank == 0) {
      norm_rank = std::nullopt;
    } else if (*norm_rank < 1 || *norm_rank > 256) {
      throw std::invalid_argument("rank must be null (or 0 normalized to null) or in [1, 256]");
    }
  }

  if (payload.card_bytes < 0) {
    throw std::invalid_argument("card_bytes must be >= 0");
  }
  if (!is_lower_sha256_hex(payload.payload_sha256)) {
    throw std::invalid_argument("payload_sha256 must be 64 lowercase hex characters");
  }
  if (payload.rel_l2.has_value()) {
    require_nonneg(*payload.rel_l2, "rel_l2");
  }
  if (payload.mean_cosine.has_value()) {
    const double mc = require_finite(*payload.mean_cosine, "mean_cosine");
    if (mc < -1.0 || mc > 1.0) {
      throw std::invalid_argument("mean_cosine must be in [-1.0, 1.0]");
    }
  }
  if (payload.pronunciation_ledger_sha256.has_value() &&
      !is_lower_sha256_hex(*payload.pronunciation_ledger_sha256)) {
    throw std::invalid_argument("pronunciation_ledger_sha256 must be 64 lowercase hex characters");
  }
  if (!is_valid_tier_badge(payload.tier_honesty_badge)) {
    throw std::invalid_argument("invalid tier_honesty_badge");
  }
  if (!payload.sha256_verified && payload.tier_honesty_badge != "TIER_3_WALL_TOUCH") {
    throw std::invalid_argument("sha256_verified=false requires tier_honesty_badge=TIER_3_WALL_TOUCH");
  }

  nlohmann::json j;
  j["schema_version"] = payload.schema_version;
  j["certifies_zero_unknowns"] = false;
  j["deck_kind"] = payload.deck_kind;
  j["quality_dial_bits"] = payload.quality_dial_bits.has_value() ? nlohmann::json(*payload.quality_dial_bits) : nlohmann::json(nullptr);
  j["rank"] = norm_rank.has_value() ? nlohmann::json(*norm_rank) : nlohmann::json(nullptr);
  j["card_bytes"] = payload.card_bytes;
  j["payload_sha256"] = payload.payload_sha256;
  j["sha256_verified"] = payload.sha256_verified;
  j["rel_l2"] = payload.rel_l2.has_value() ? nlohmann::json(*payload.rel_l2) : nlohmann::json(nullptr);
  j["mean_cosine"] = payload.mean_cosine.has_value() ? nlohmann::json(*payload.mean_cosine) : nlohmann::json(nullptr);
  j["external_api_calls"] = 0;
  j["pronunciation_ledger_sha256"] = payload.pronunciation_ledger_sha256.has_value()
                                         ? nlohmann::json(*payload.pronunciation_ledger_sha256)
                                         : nlohmann::json(nullptr);
  j["tier_honesty_badge"] = payload.tier_honesty_badge;
  return j;
}

SheetDeckPayload inspect_kkvz_bytes(const std::uint8_t* data,
                                    std::size_t size,
                                    std::optional<double> rel_l2,
                                    std::optional<double> mean_cosine,
                                    std::optional<std::string> pronunciation_ledger_sha256) {
  static constexpr std::string_view kMagic = "KKVZ0001";
  if (data == nullptr || size < kMagic.size() + 4u ||
      std::memcmp(data, kMagic.data(), kMagic.size()) != 0) {
    throw std::invalid_argument("Invalid .kkvz magic header (expected KKVZ0001)");
  }
  const std::size_t off = kMagic.size();
  const std::uint32_t hlen =
      static_cast<std::uint32_t>(data[off]) |
      (static_cast<std::uint32_t>(data[off + 1u]) << 8u) |
      (static_cast<std::uint32_t>(data[off + 2u]) << 16u) |
      (static_cast<std::uint32_t>(data[off + 3u]) << 24u);
  if (hlen == 0u || off + 4u + static_cast<std::size_t>(hlen) > size) {
    throw std::invalid_argument("Corrupt .kkvz header length");
  }

  const std::string header_str(reinterpret_cast<const char*>(data + off + 4u), hlen);
  const nlohmann::json header = nlohmann::json::parse(header_str);
  if (!header.is_object() || header.value("format", "") != "kkvz") {
    throw std::invalid_argument("Invalid .kkvz JSON header");
  }

  const std::uint8_t* raw_payload = data + off + 4u + hlen;
  const std::size_t raw_payload_len = size - (off + 4u + hlen);
  const std::string actual_sha = ingine::sha256_hex(ingine::sha256_bytes(raw_payload, raw_payload_len));

  bool sha_ok = false;
  if (header.contains("payload_sha256") && header["payload_sha256"].is_string()) {
    sha_ok = (header["payload_sha256"].get<std::string>() == actual_sha);
  }

  std::optional<std::string> dial_bits;
  if (header.contains("bits_dial") && header["bits_dial"].is_string()) {
    const std::string bd = header["bits_dial"].get<std::string>();
    if (is_valid_dial_bits(bd)) {
      dial_bits = bd;
    }
  }

  std::optional<std::int64_t> rank;
  if (header.contains("rank") && header["rank"].is_number_integer()) {
    const std::int64_t r = header["rank"].get<std::int64_t>();
    if (r == 0) {
      rank = std::nullopt;  // lossless_fp32 normalized rank=0 -> null
    } else {
      rank = r;
    }
  }

  const std::string mode = header.value("mode", "");
  SheetDeckPayload out;
  out.schema_version = "sheet_deck/v1";
  out.certifies_zero_unknowns = false;
  out.deck_kind = "kkvz_voice_cartridge";
  out.quality_dial_bits = dial_bits;
  out.rank = rank;
  out.card_bytes = static_cast<std::int64_t>(size);
  out.payload_sha256 = actual_sha;
  out.sha256_verified = sha_ok;
  out.rel_l2 = rel_l2;
  out.mean_cosine = mean_cosine;
  out.external_api_calls = 0;
  out.pronunciation_ledger_sha256 = std::move(pronunciation_ledger_sha256);

  if (!sha_ok) {
    out.tier_honesty_badge = "TIER_3_WALL_TOUCH";
  } else if (mode == "lossless_fp32" || !rank.has_value()) {
    out.tier_honesty_badge = "TIER_0_PRUNED";
  } else {
    out.tier_honesty_badge = "TIER_1_LOSSY_MEASURED";
  }
  // Validate invariants before returning.
  (void)emit_sheet_deck_json(out);
  return out;
}

SheetDeckPayload inspect_kkvz_file(const std::filesystem::path& path,
                                   std::optional<double> rel_l2,
                                   std::optional<double> mean_cosine,
                                   std::optional<std::string> pronunciation_ledger_sha256) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    throw std::runtime_error("Cannot open .kkvz file: " + path.string());
  }
  const std::streamsize sz = ifs.tellg();
  if (sz < 0) {
    throw std::runtime_error("Cannot determine size of .kkvz file: " + path.string());
  }
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
    throw std::runtime_error("Failed reading .kkvz file: " + path.string());
  }
  return inspect_kkvz_bytes(buf.data(), buf.size(), rel_l2, mean_cosine,
                            std::move(pronunciation_ledger_sha256));
}

}  // namespace ingine::wave37
