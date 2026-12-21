// Offline C++20 CTest suite for Wave 37 fold-back atomics (graph_peel) and fail-closed
// Draft 2020-12 contract emitters (flat_proj_gate/v1, sheet_deck/v1, KKVZ inspector).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/sha256.h"
#include "ingine/graph_peel.h"
#include "ingine/wave37_contracts.h"

namespace {

using ingine::wave37::DiscrepancyResult;
using ingine::wave37::Edge;
using ingine::wave37::FlatProjGatePayload;
using ingine::wave37::HoleClassification;
using ingine::wave37::NodeId;
using ingine::wave37::Peel2CoreResult;
using ingine::wave37::PrecomputeGateResult;
using ingine::wave37::RefineResult;
using ingine::wave37::RoundtripOptions;
using ingine::wave37::RoundtripResult;
using ingine::wave37::SheetDeckPayload;
using ingine::wave37::SymmetryBreakResult;

constexpr double kPi = 3.14159265358979323846;

#define REQUIRE(cond)                                                              \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

template <typename Fn>
void require_throws_invalid_arg(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  std::fprintf(stderr, "FAIL: expected std::invalid_argument for %s\n", label);
  std::exit(1);
}

std::vector<std::uint8_t> make_synthetic_kkvz(const std::string& bits_dial,
                                              std::int64_t rank,
                                              const std::string& mode,
                                              const std::vector<std::uint8_t>& payload,
                                              bool corrupt_sha = false) {
  std::string sha = ingine::sha256_hex(ingine::sha256_bytes(payload.data(), payload.size()));
  if (corrupt_sha) {
    sha[0] = (sha[0] == 'a') ? 'b' : 'a';
  }
  nlohmann::json hdr = {
      {"format", "kkvz"},
      {"version", 1},
      {"bits_dial", bits_dial},
      {"mode", mode},
      {"rank", rank},
      {"shape", {510, 1, 256}},
      {"payload_sha256", sha},
  };
  const std::string hstr = hdr.dump();
  const std::uint32_t hlen = static_cast<std::uint32_t>(hstr.size());
  std::vector<std::uint8_t> blob;
  const char magic[] = "KKVZ0001";
  blob.insert(blob.end(), magic, magic + 8);
  blob.push_back(static_cast<std::uint8_t>(hlen & 0xffu));
  blob.push_back(static_cast<std::uint8_t>((hlen >> 8u) & 0xffu));
  blob.push_back(static_cast<std::uint8_t>((hlen >> 16u) & 0xffu));
  blob.push_back(static_cast<std::uint8_t>((hlen >> 24u) & 0xffu));
  blob.insert(blob.end(), hstr.begin(), hstr.end());
  blob.insert(blob.end(), payload.begin(), payload.end());
  return blob;
}

void test_graph_peel_and_symmetry_break() {
  // 1. Triangle + 3-leaf tail: 3/6 vertices peeled (peel_ratio=0.5), 2-core={0,1,2}.
  const std::vector<Edge> sparse = {{0, 1}, {1, 2}, {2, 0}, {2, 3}, {3, 4}, {4, 5}};
  const Peel2CoreResult p = ingine::wave37::peel_2core(sparse, 6);
  REQUIRE(p.n_vertices == 6);
  REQUIRE(p.peeled_count == 3);
  REQUIRE(p.peel_ratio == 0.5);
  REQUIRE(p.core_vertices == (std::vector<std::int64_t>{0, 1, 2}));
  REQUIRE(p.core_edges.size() == 3);
  REQUIRE(p.has_cycle_core);

  // 2. Cube Q3 vs Mobius Ladder M8: both 8-vertex 3-regular -> 1-WL stalls at 100% GLOBAL_VETO,
  //    then bounded_symmetry_break catches exact discrepancy via bfs_distance_and_bipartite_profile.
  const std::vector<Edge> q3 = {
      {0, 1}, {1, 2}, {2, 3}, {3, 0},
      {4, 5}, {5, 6}, {6, 7}, {7, 4},
      {0, 4}, {1, 5}, {2, 6}, {3, 7},
  };
  const std::vector<Edge> m8 = {
      {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 0},
      {0, 4}, {1, 5}, {2, 6}, {3, 7},
  };
  const RefineResult rq3 = ingine::wave37::refine_from_seeds(q3, {}, 3, 8);
  REQUIRE(rq3.stall_ratio == 1.0);
  REQUIRE(rq3.m39_trigger == "GLOBAL_VETO");
  REQUIRE(rq3.stalled_classes.size() == 1);

  const DiscrepancyResult fd = ingine::wave37::first_discrepancy(q3, m8, {}, {}, 2, 8);
  REQUIRE(fd.status == "SYMMETRY_WALL_UNRESOLVED");
  REQUIRE(fd.m39_trigger == "GLOBAL_VETO");

  const SymmetryBreakResult sb = ingine::wave37::bounded_symmetry_break(q3, m8, 32, 8);
  REQUIRE(sb.status == "DISCREPANCY");
  REQUIRE(sb.stage == "bfs_distance_and_bipartite_profile");
  REQUIRE(!sb.certifies_zero_unknowns);

  const SymmetryBreakResult sb_self = ingine::wave37::bounded_symmetry_break(q3, q3, 32, 8);
  REQUIRE(sb_self.status == "NO_1BIT_DISCREPANCY");
  REQUIRE(!sb_self.certifies_zero_unknowns);

  const SymmetryBreakResult sb_bound = ingine::wave37::bounded_symmetry_break(q3, m8, 4, 8);
  REQUIRE(sb_bound.status == "EXCEEDED_BOUND");

  // 3. Invalid self-loop and negative vertex rejected fail-closed.
  require_throws_invalid_arg([&]() { (void)ingine::wave37::peel_2core({{0, 0}}); }, "self_loop");
  require_throws_invalid_arg([&]() { (void)ingine::wave37::peel_2core({{-1, 2}}); }, "neg_vertex");

  // 4. Holes 5-option classifier checks.
  const HoleClassification h1 = ingine::wave37::classify_hole(1.0, 0.0, 0.0, 0.0);
  REQUIRE(h1.option == "COMBO");
  const HoleClassification h2 = ingine::wave37::classify_hole(0.0, 0.0, 0.5, 0.0);
  REQUIRE(h2.option == "MORE_AUDITORS");
  const HoleClassification h3 = ingine::wave37::classify_hole(0.4, 0.0, 1.0, 0.0);
  REQUIRE(h3.option == "MORE_POLICY");
}

void test_flat_proj_gate_and_emitters() {
  // 1. Dense auto-bypass: K4 seeded on [0,1,2] has peel_ratio=0.0 < 0.15 -> RUN_FULL_GRAPH.
  const std::vector<Edge> k4 = {{0, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}, {2, 3}};
  const PrecomputeGateResult g_full = ingine::wave37::precompute_graph_gate_seed_list(k4, {0, 1, 2}, 2, 0.15, 4);
  REQUIRE(!g_full.peel_worthwhile);
  REQUIRE(g_full.recommended_action == "RUN_FULL_GRAPH");
  REQUIRE(g_full.belnap == "10");
  REQUIRE(!g_full.hole_option.has_value());

  // 2. Mirror twin hinge: K4 seeded on [0,1] leaves {2,3} as mirror twins -> PROBE_MIRROR_TWINS.
  const PrecomputeGateResult g_twin = ingine::wave37::precompute_graph_gate_seed_list(k4, {0, 1}, 2, 0.15, 4);
  REQUIRE(g_twin.recommended_action == "PROBE_MIRROR_TWINS");
  REQUIRE(g_twin.belnap == "00");
  REQUIRE(g_twin.mirror_twin_pairs == (std::vector<Edge>{{2, 3}}));
  REQUIRE(g_twin.hole_option.has_value() && *g_twin.hole_option == "MORE_AUDITORS");

  // 3. C5 4D orthogonal lift passes roundtrip with rel_l2=0.0; pentagram on 2D pentagon rejects with 5 crossings.
  std::vector<Edge> c5_edges;
  std::vector<Edge> star_edges;
  std::vector<std::vector<double>> c5_4d;
  std::vector<std::vector<double>> pentagon_2d;
  for (int i = 0; i < 5; ++i) {
    c5_edges.emplace_back(i, (i + 1) % 5);
    star_edges.emplace_back(i, (i + 2) % 5);
    const double t1 = 2.0 * kPi * static_cast<double>(i) / 5.0;
    const double t2 = 4.0 * kPi * static_cast<double>(i) / 5.0;
    c5_4d.push_back({std::cos(t1), std::sin(t1), std::cos(t2), std::sin(t2)});
    pentagon_2d.push_back({std::cos(t1), std::sin(t1)});
  }

  RoundtripOptions opts_pass;
  opts_pass.edges_reconstructed = c5_edges;
  opts_pass.coords_flat = c5_4d;
  opts_pass.coords_reconstructed = c5_4d;
  const RoundtripResult rt_pass = ingine::wave37::verify_projection_roundtrip(c5_edges, c5_4d, opts_pass);
  REQUIRE(rt_pass.verdict == "PASS_ROUNDTRIP");
  REQUIRE(rt_pass.collapsed_pairs == 0);
  REQUIRE(rt_pass.rel_l2.has_value() && *rt_pass.rel_l2 == 0.0);
  REQUIRE(rt_pass.failure_reasons.empty());

  RoundtripOptions opts_rej;
  opts_rej.edges_reconstructed = c5_edges;
  opts_rej.reject_planar_crossings = true;
  const RoundtripResult rt_rej = ingine::wave37::verify_projection_roundtrip(star_edges, pentagon_2d, opts_rej);
  REQUIRE(rt_rej.verdict == "REJECT_PROJECTION_ARTIFACT");
  REQUIRE(rt_rej.planar_crossing_artifacts == 5);
  REQUIRE(!rt_rej.rel_l2.has_value());
  REQUIRE(rt_rej.failure_reasons.size() == 3);

  // 4. Collapsed vertices (ker(Pi) collapse) fail closed even with identical edges.
  std::vector<std::vector<double>> collapsed_coords = c5_4d;
  collapsed_coords[1] = collapsed_coords[0];
  const RoundtripResult rt_col = ingine::wave37::verify_projection_roundtrip(c5_edges, collapsed_coords);
  REQUIRE(rt_col.verdict == "REJECT_PROJECTION_ARTIFACT");
  REQUIRE(rt_col.collapsed_pairs == 1);
  REQUIRE(rt_col.failure_reasons.size() == 1 && rt_col.failure_reasons[0] == "KER_PI_VERTEX_COLLAPSE");

  // 5. Non-finite coordinates fail closed.
  std::vector<std::vector<double>> nan_coords = c5_4d;
  nan_coords[0][0] = std::numeric_limits<double>::quiet_NaN();
  require_throws_invalid_arg([&]() { (void)ingine::wave37::verify_projection_roundtrip(c5_edges, nan_coords); },
                             "nan_coords");

  // 6. Emit flat_proj_gate/v1 JSON and test lockstep fail-closed guards.
  const std::vector<Edge> sparse = {{0, 1}, {1, 2}, {2, 0}, {2, 3}, {3, 4}, {4, 5}};
  const PrecomputeGateResult g_sparse = ingine::wave37::precompute_graph_gate_seed_list(sparse, {0, 1}, 3, 0.15, 6);
  FlatProjGatePayload p_ok = ingine::wave37::build_flat_proj_payload(g_sparse, 1.19, rt_pass);
  const nlohmann::json j_ok = ingine::wave37::emit_flat_proj_gate_json(p_ok);
  REQUIRE(j_ok.at("schema_version") == "flat_proj_gate/v1");
  REQUIRE(j_ok.at("certifies_zero_unknowns") == false);
  REQUIRE(j_ok.at("recommended_action") == "PRUNE_TO_2CORE");
  REQUIRE(j_ok.at("wall_touch_statement").is_null());

  // String node IDs accepted cleanly.
  FlatProjGatePayload p_str = ingine::wave37::build_flat_proj_payload(g_twin, 0.31);
  p_str.mirror_twin_pairs = {{NodeId("PRM-AUD-002"), NodeId("PRM-VER-001")}};
  p_str.next_probe_candidates = {NodeId("PRM-AUD-002")};
  const nlohmann::json j_str = ingine::wave37::emit_flat_proj_gate_json(p_str);
  REQUIRE(j_str.at("mirror_twin_pairs")[0][0] == "PRM-AUD-002");

  // Negative lockstep guards:
  // (a) core_vertices_count > n_vertices
  FlatProjGatePayload p_bad_core = p_ok;
  p_bad_core.core_vertices_count = p_bad_core.n_vertices + 1;
  require_throws_invalid_arg([&]() { (void)ingine::wave37::emit_flat_proj_gate_json(p_bad_core); },
                             "core_gt_n_vertices");

  // (b) whitespace-only wall_touch_statement on GLOBAL_VETO rejected
  const std::vector<Edge> q3 = {
      {0, 1}, {1, 2}, {2, 3}, {3, 0},
      {4, 5}, {5, 6}, {6, 7}, {7, 4},
      {0, 4}, {1, 5}, {2, 6}, {3, 7},
  };
  const PrecomputeGateResult g_q3 = ingine::wave37::precompute_graph_gate(q3, {}, 2, 0.15, 8);
  FlatProjGatePayload p_wall = ingine::wave37::build_flat_proj_payload(g_q3, 0.25);
  p_wall.wall_touch_statement = "   \t\n  ";
  require_throws_invalid_arg([&]() { (void)ingine::wave37::emit_flat_proj_gate_json(p_wall); },
                             "whitespace_only_wall_stmt");

  // (c) NaN gate_overhead_ms rejected
  FlatProjGatePayload p_nan = p_ok;
  p_nan.gate_overhead_ms = std::numeric_limits<double>::infinity();
  require_throws_invalid_arg([&]() { (void)ingine::wave37::emit_flat_proj_gate_json(p_nan); },
                             "inf_overhead_ms");

  // (d) PRUNE_TO_2CORE with peel_ratio < 0.15 rejected
  FlatProjGatePayload p_low_peel = p_ok;
  p_low_peel.peel_ratio = 0.08;
  require_throws_invalid_arg([&]() { (void)ingine::wave37::emit_flat_proj_gate_json(p_low_peel); },
                             "prune_below_0p15");

  // (e) certifies_zero_unknowns = true rejected
  FlatProjGatePayload p_czu = p_ok;
  p_czu.certifies_zero_unknowns = true;
  require_throws_invalid_arg([&]() { (void)ingine::wave37::emit_flat_proj_gate_json(p_czu); },
                             "certifies_zero_unknowns_true");
}

void test_sheet_deck_and_kkvz() {
  const std::vector<std::uint8_t> raw_payload = {0x78, 0x9c, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06};

  // 1. Lossless KKVZ (rank=0) -> rank normalized to null, TIER_0_PRUNED, sha256_verified=true.
  const auto blob_lossless = make_synthetic_kkvz("11", 0, "lossless_fp32", raw_payload, false);
  const SheetDeckPayload sd_lossless = ingine::wave37::inspect_kkvz_bytes(
      blob_lossless.data(), blob_lossless.size(), 0.0, 1.0);
  const nlohmann::json j_lossless = ingine::wave37::emit_sheet_deck_json(sd_lossless);
  REQUIRE(j_lossless.at("schema_version") == "sheet_deck/v1");
  REQUIRE(j_lossless.at("rank").is_null());
  REQUIRE(j_lossless.at("sha256_verified") == true);
  REQUIRE(j_lossless.at("tier_honesty_badge") == "TIER_0_PRUNED");
  REQUIRE(j_lossless.at("external_api_calls") == 0);
  REQUIRE(j_lossless.at("certifies_zero_unknowns") == false);

  // 2. Balanced INT8 KKVZ (rank=4) -> rank=4, TIER_1_LOSSY_MEASURED.
  const auto blob_bal = make_synthetic_kkvz("01", 4, "int8", raw_payload, false);
  const SheetDeckPayload sd_bal = ingine::wave37::inspect_kkvz_bytes(
      blob_bal.data(), blob_bal.size(), 0.012, 0.9999);
  const nlohmann::json j_bal = ingine::wave37::emit_sheet_deck_json(sd_bal);
  REQUIRE(j_bal.at("rank") == 4);
  REQUIRE(j_bal.at("quality_dial_bits") == "01");
  REQUIRE(j_bal.at("tier_honesty_badge") == "TIER_1_LOSSY_MEASURED");

  // 3. Tampered KKVZ SHA-256 -> sha256_verified=false AND tier_honesty_badge=TIER_3_WALL_TOUCH.
  const auto blob_bad = make_synthetic_kkvz("00", 2, "int8", raw_payload, true);
  const SheetDeckPayload sd_bad = ingine::wave37::inspect_kkvz_bytes(blob_bad.data(), blob_bad.size());
  const nlohmann::json j_bad = ingine::wave37::emit_sheet_deck_json(sd_bad);
  REQUIRE(j_bad.at("sha256_verified") == false);
  REQUIRE(j_bad.at("tier_honesty_badge") == "TIER_3_WALL_TOUCH");

  // 4. Direct emitter normalization rank=0 -> null + negative fail-closed guards.
  SheetDeckPayload sd_direct = sd_bal;
  sd_direct.rank = 0;
  const nlohmann::json j_norm = ingine::wave37::emit_sheet_deck_json(sd_direct);
  REQUIRE(j_norm.at("rank").is_null());

  SheetDeckPayload sd_bad_badge = sd_bad;
  sd_bad_badge.tier_honesty_badge = "TIER_1_LOSSY_MEASURED";
  require_throws_invalid_arg([&]() { (void)ingine::wave37::emit_sheet_deck_json(sd_bad_badge); },
                             "unverified_non_wall_badge");

  SheetDeckPayload sd_bad_api = sd_bal;
  sd_bad_api.external_api_calls = 1;
  require_throws_invalid_arg([&]() { (void)ingine::wave37::emit_sheet_deck_json(sd_bad_api); },
                             "external_api_calls_nonzero");

  SheetDeckPayload sd_bad_cos = sd_bal;
  sd_bad_cos.mean_cosine = std::numeric_limits<double>::quiet_NaN();
  require_throws_invalid_arg([&]() { (void)ingine::wave37::emit_sheet_deck_json(sd_bad_cos); },
                             "nan_mean_cosine");
}

}  // namespace

int main() {
  test_graph_peel_and_symmetry_break();
  test_flat_proj_gate_and_emitters();
  test_sheet_deck_and_kkvz();
  std::printf("core_wave37_contracts: ALL PASS\n");
  return 0;
}
