// Offline C++20 Wave 37 contract emitter CLI (zero API calls, zero GPU required).
//
// Modes:
//   --golden-bundle <out_dir>   Write canonical flat_proj_gate/v1 + sheet_deck/v1 JSON artifacts.
//   --inspect-kkvz <path>       Inspect a .kkvz binary cartridge and print sheet_deck/v1 JSON.
//   --flat-proj-stdin           Read a JSON graph/roundtrip request from stdin and print flat_proj_gate/v1 JSON.
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "ingine/atlas_learner.h"
#include "ingine/belief_isa.h"
#include "ingine/graph_peel.h"
#include "ingine/jepa_seam.h"
#include "ingine/platonic_catalog.h"
#include "ingine/residual_lattice_gate.h"
#include "ingine/robot_glass_gate.h"
#include "ingine/speculative_cascade.h"
#include "ingine/stack_opt_runtime.h"
#include "ingine/tenet_vm.h"
#include "ingine/visual_diphthongs.h"
#include "ingine/wave37_contracts.h"
#include "ingine/weyl_a2_container.h"

namespace {

using ingine::wave37::Edge;
using ingine::wave37::FlatProjGatePayload;
using ingine::wave37::NodeId;
using ingine::wave37::PrecomputeGateResult;
using ingine::wave37::RoundtripOptions;
using ingine::wave37::RoundtripResult;
using ingine::wave37::SheetDeckPayload;

constexpr double kPi = 3.14159265358979323846;

void write_json_file(const std::filesystem::path& p, const nlohmann::json& j) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    throw std::runtime_error("Cannot open output file: " + p.string());
  }
  ofs << j.dump(2) << '\n';
}

int run_golden_bundle(const std::filesystem::path& out_dir) {
  // 1. Tier-0 sparse graph + C5 4D orthogonal lift (passes roundtrip)
  const std::vector<Edge> sparse_edges = {{0, 1}, {1, 2}, {2, 0}, {2, 3}, {3, 4}, {4, 5}};
  const PrecomputeGateResult gate_sparse =
      ingine::wave37::precompute_graph_gate_seed_list(sparse_edges, {0, 1}, 3, 0.15, 6);
  std::vector<Edge> c5_edges;
  std::vector<std::vector<double>> c5_4d;
  for (int i = 0; i < 5; ++i) {
    c5_edges.emplace_back(i, (i + 1) % 5);
    const double t1 = 2.0 * kPi * static_cast<double>(i) / 5.0;
    const double t2 = 4.0 * kPi * static_cast<double>(i) / 5.0;
    c5_4d.push_back({std::cos(t1), std::sin(t1), std::cos(t2), std::sin(t2)});
  }
  RoundtripOptions rt_pass_opts;
  rt_pass_opts.edges_reconstructed = c5_edges;
  rt_pass_opts.coords_flat = c5_4d;
  rt_pass_opts.coords_reconstructed = c5_4d;
  const RoundtripResult rt_pass = ingine::wave37::verify_projection_roundtrip(c5_edges, c5_4d, rt_pass_opts);
  const FlatProjGatePayload ex_tier0 =
      ingine::wave37::build_flat_proj_payload(gate_sparse, 1.19, rt_pass, std::nullopt);
  write_json_file(out_dir / "flat_proj_tier0_prune_and_pass.json",
                  ingine::wave37::emit_flat_proj_gate_json(ex_tier0));

  // 2. Tier-1 crossing artifact rejection (pentagram on convex pentagon)
  std::vector<Edge> star_edges;
  std::vector<std::vector<double>> pentagon_2d;
  for (int i = 0; i < 5; ++i) {
    star_edges.emplace_back(i, (i + 2) % 5);
    const double t1 = 2.0 * kPi * static_cast<double>(i) / 5.0;
    pentagon_2d.push_back({std::cos(t1), std::sin(t1)});
  }
  const PrecomputeGateResult gate_c5 =
      ingine::wave37::precompute_graph_gate_seed_list(star_edges, {0, 1}, 2, 0.15, 5);
  RoundtripOptions rt_rej_opts;
  rt_rej_opts.edges_reconstructed = c5_edges;
  rt_rej_opts.reject_planar_crossings = true;
  const RoundtripResult rt_reject =
      ingine::wave37::verify_projection_roundtrip(star_edges, pentagon_2d, rt_rej_opts);
  const FlatProjGatePayload ex_tier1 =
      ingine::wave37::build_flat_proj_payload(gate_c5, 0.42, rt_reject, std::nullopt);
  write_json_file(out_dir / "flat_proj_tier1_crossing_reject.json",
                  ingine::wave37::emit_flat_proj_gate_json(ex_tier1));

  // 3. Tier-2 dense mirror-twin probe (peel_worthwhile=false auto-bypass)
  const std::vector<Edge> hinge_edges = {{0, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}, {2, 3}};
  const PrecomputeGateResult gate_twin =
      ingine::wave37::precompute_graph_gate_seed_list(hinge_edges, {0, 1}, 2, 0.15, 4);
  const FlatProjGatePayload ex_tier2 =
      ingine::wave37::build_flat_proj_payload(gate_twin, 0.31, std::nullopt, std::nullopt);
  write_json_file(out_dir / "flat_proj_tier2_mirror_twin.json",
                  ingine::wave37::emit_flat_proj_gate_json(ex_tier2));

  // 4. Tier-3 M39 global veto symmetry wall (unseeded Cube Q3)
  const std::vector<Edge> q3_edges = {
      {0, 1}, {1, 2}, {2, 3}, {3, 0},
      {4, 5}, {5, 6}, {6, 7}, {7, 4},
      {0, 4}, {1, 5}, {2, 6}, {3, 7},
  };
  const PrecomputeGateResult gate_q3 =
      ingine::wave37::precompute_graph_gate(q3_edges, {}, 2, 0.15, 8);
  const FlatProjGatePayload ex_tier3 = ingine::wave37::build_flat_proj_payload(
      gate_q3, 0.25, std::nullopt,
      "Unseeded 3-regular symmetry wall (Q3 vs M8 class): 1-WL stalled at 100%; bounded_symmetry_break required.");
  write_json_file(out_dir / "flat_proj_tier3_m39_global_veto.json",
                  ingine::wave37::emit_flat_proj_gate_json(ex_tier3));

  // 5. Sheet Deck golden cards (Bullion INT4 r=2, Branchless Rank-6 Microfiche r=1, KKVZ lossless rank=0->null)
  const std::string z_sha(64, 'a');
  const std::string p_sha(64, 'b');

  SheetDeckPayload bullion;
  bullion.deck_kind = "int4_bullion_slide_deck";
  bullion.quality_dial_bits = "10";
  bullion.rank = 2;
  bullion.card_bytes = 94240;
  bullion.payload_sha256 = z_sha;
  bullion.sha256_verified = true;
  bullion.rel_l2 = 0.0412;
  bullion.mean_cosine = 0.0412;
  bullion.tier_honesty_badge = "TIER_1_LOSSY_MEASURED";
  write_json_file(out_dir / "sheet_deck_int4_bullion_r2.json",
                  ingine::wave37::emit_sheet_deck_json(bullion));

  SheetDeckPayload mf;
  mf.deck_kind = "branchless_rank6_microfiche";
  mf.quality_dial_bits = "11";
  mf.rank = 1;
  mf.card_bytes = 26656;
  mf.payload_sha256 = z_sha;
  mf.sha256_verified = true;
  mf.mean_cosine = 0.0;
  mf.pronunciation_ledger_sha256 = p_sha;
  mf.tier_honesty_badge = "TIER_0_PRUNED";
  write_json_file(out_dir / "sheet_deck_branchless_rank6_mf_r1.json",
                  ingine::wave37::emit_sheet_deck_json(mf));

  SheetDeckPayload kkvz_lossless;
  kkvz_lossless.deck_kind = "kkvz_voice_cartridge";
  kkvz_lossless.quality_dial_bits = "11";
  kkvz_lossless.rank = 0;  // normalized to null on emit
  kkvz_lossless.card_bytes = 32768;
  kkvz_lossless.payload_sha256 = z_sha;
  kkvz_lossless.sha256_verified = true;
  kkvz_lossless.rel_l2 = 0.0;
  kkvz_lossless.mean_cosine = 1.0;
  kkvz_lossless.pronunciation_ledger_sha256 = p_sha;
  kkvz_lossless.tier_honesty_badge = "TIER_0_PRUNED";
  write_json_file(out_dir / "sheet_deck_kkvz_lossless_rank0_norm.json",
                  ingine::wave37::emit_sheet_deck_json(kkvz_lossless));

  return 0;
}

std::vector<Edge> parse_edges(const nlohmann::json& j) {
  if (!j.is_array()) {
    throw std::invalid_argument("edges must be a JSON array of [u, v] pairs");
  }
  std::vector<Edge> out;
  out.reserve(j.size());
  for (const auto& item : j) {
    if (!item.is_array() || item.size() != 2u || !item[0].is_number_integer() || !item[1].is_number_integer()) {
      throw std::invalid_argument("each edge must be [int, int]");
    }
    out.emplace_back(item[0].get<std::int64_t>(), item[1].get<std::int64_t>());
  }
  return out;
}

std::vector<std::vector<double>> parse_coords(const nlohmann::json& j) {
  if (!j.is_array()) {
    throw std::invalid_argument("coords must be a 2D JSON array of numbers");
  }
  std::vector<std::vector<double>> out;
  out.reserve(j.size());
  for (const auto& row : j) {
    if (!row.is_array()) {
      throw std::invalid_argument("each coords row must be an array");
    }
    std::vector<double> r;
    r.reserve(row.size());
    for (const auto& x : row) {
      if (!x.is_number()) {
        throw std::invalid_argument("coords entries must be numbers");
      }
      r.push_back(x.get<double>());
    }
    out.push_back(std::move(r));
  }
  return out;
}

int run_flat_proj_stdin() {
  const nlohmann::json req = nlohmann::json::parse(std::cin);
  if (!req.is_object()) {
    throw std::invalid_argument("stdin request must be a JSON object");
  }
  const std::vector<Edge> edges = parse_edges(req.at("edges"));
  std::optional<std::int64_t> n_vertices;
  if (req.contains("n_vertices") && !req["n_vertices"].is_null()) {
    n_vertices = req["n_vertices"].get<std::int64_t>();
  }
  const int rounds = req.value("rounds", 2);
  const double min_peel_savings = req.value("min_peel_savings", 0.15);

  std::map<std::int64_t, std::string> seed_map;
  if (req.contains("seeds") && !req["seeds"].is_null()) {
    const auto& s = req["seeds"];
    if (s.is_array()) {
      for (std::size_t idx = 0; idx < s.size(); ++idx) {
        seed_map[s[idx].get<std::int64_t>()] = "S" + std::to_string(idx);
      }
    } else if (s.is_object()) {
      for (const auto& [k, v] : s.items()) {
        seed_map[std::stoll(k)] = v.get<std::string>();
      }
    } else {
      throw std::invalid_argument("seeds must be null, array, or object");
    }
  }

  const PrecomputeGateResult gate =
      ingine::wave37::precompute_graph_gate(edges, seed_map, rounds, min_peel_savings, n_vertices);

  std::optional<RoundtripResult> rt;
  if (req.contains("roundtrip") && !req["roundtrip"].is_null()) {
    const auto& rj = req["roundtrip"];
    const std::vector<Edge> rt_edges =
        rj.contains("edges_flat") ? parse_edges(rj.at("edges_flat")) : edges;
    const auto coords_proj = parse_coords(rj.at("coords_projected"));
    RoundtripOptions opts;
    if (rj.contains("edges_reconstructed") && !rj["edges_reconstructed"].is_null()) {
      opts.edges_reconstructed = parse_edges(rj["edges_reconstructed"]);
    }
    if (rj.contains("coords_flat") && !rj["coords_flat"].is_null()) {
      opts.coords_flat = parse_coords(rj["coords_flat"]);
    }
    if (rj.contains("coords_reconstructed") && !rj["coords_reconstructed"].is_null()) {
      opts.coords_reconstructed = parse_coords(rj["coords_reconstructed"]);
    }
    opts.collapse_eps = rj.value("collapse_eps", 1e-6);
    opts.max_phantom_edge_rate = rj.value("max_phantom_edge_rate", 0.05);
    opts.max_edge_loss_rate = rj.value("max_edge_loss_rate", 0.05);
    opts.reject_planar_crossings = rj.value("reject_planar_crossings", false);
    rt = ingine::wave37::verify_projection_roundtrip(rt_edges, coords_proj, opts);
  }

  std::optional<double> overhead_ms;
  if (req.contains("gate_overhead_ms") && !req["gate_overhead_ms"].is_null()) {
    overhead_ms = req["gate_overhead_ms"].get<double>();
  }
  std::optional<std::string> wall_stmt;
  if (req.contains("wall_touch_statement") && !req["wall_touch_statement"].is_null()) {
    wall_stmt = req["wall_touch_statement"].get<std::string>();
  }

  const FlatProjGatePayload payload =
      ingine::wave37::build_flat_proj_payload(gate, overhead_ms, rt, wall_stmt);
  std::cout << ingine::wave37::emit_flat_proj_gate_json(payload).dump(2) << '\n';
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::cerr << "Usage: ingine-wave37-emit [--golden-bundle <dir> | --inspect-kkvz <file> | "
                   "--flat-proj-stdin | --inspect-w2xz <file> | --dump-w2-tensor <file> <name> <out_f32>]\n";
      return 2;
    }
    const std::string_view cmd = argv[1];
    if (cmd == "--golden-bundle") {
      if (argc < 3) {
        std::cerr << "--golden-bundle requires <out_dir>\n";
        return 2;
      }
      return run_golden_bundle(argv[2]);
    }
    if (cmd == "--inspect-kkvz") {
      if (argc < 3) {
        std::cerr << "--inspect-kkvz requires <path>\n";
        return 2;
      }
      const SheetDeckPayload sd = ingine::wave37::inspect_kkvz_file(argv[2]);
      std::cout << ingine::wave37::emit_sheet_deck_json(sd).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--flat-proj-stdin") {
      return run_flat_proj_stdin();
    }
    if (cmd == "--inspect-w2xz") {
      if (argc < 3) {
        std::cerr << "--inspect-w2xz requires <path>\n";
        return 2;
      }
      const ingine::wave37::W2Container c = ingine::wave37::load_w2_xz_file(argv[2]);
      std::cout << ingine::wave37::summarize_w2_container_json(c).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--dump-w2-tensor") {
      if (argc < 5) {
        std::cerr << "--dump-w2-tensor requires <w2xz_path> <tensor_name> <out_f32_path>\n";
        return 2;
      }
      const ingine::wave37::W2Container c = ingine::wave37::load_w2_xz_file(argv[2]);
      const std::string_view target = argv[3];
      for (const auto& ent : c.entries) {
        if (ent.name == target) {
          const std::vector<float> vals = ingine::wave37::dequantize_w2_entry_f32(ent);
          std::ofstream ofs(argv[4], std::ios::binary | std::ios::trunc);
          if (!ofs.is_open()) {
            throw std::runtime_error("Cannot open dump output file");
          }
          ofs.write(reinterpret_cast<const char*>(vals.data()),
                    static_cast<std::streamsize>(vals.size() * sizeof(float)));
          return 0;
        }
      }
      std::cerr << "Tensor not found in .w2.xz: " << target << '\n';
      return 1;
    }
    if (cmd == "--platonic-catalog") {
      ingine::wave37::PlatonicSuggestionQuery q;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--vram-gb" && i + 1 < argc) {
          q.vram_gb = std::stod(argv[++i]);
        } else if (arg == "--sm" && i + 1 < argc) {
          q.sm_arch = std::stoi(argv[++i]);
        } else if (arg == "--family" && i + 1 < argc) {
          q.family_filter = argv[++i];
        } else if (arg == "--multiscript") {
          q.prefer_multiscript = true;
        } else if (arg == "--static-params-m" && i + 1 < argc) {
          q.static_model_params_m = std::stod(argv[++i]);
        } else if (arg == "--require-full-weight-only") {
          q.require_full_weight_only = true;
        } else {
          std::cerr << "Unknown --platonic-catalog option: " << arg << '\n';
          return 2;
        }
      }
      std::cout << ingine::wave37::emit_platonic_catalog_json(q).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--platonic-controls") {
      double freq = 101.7;
      std::string mode = "11_both_ratchet";
      std::string sz = "small";
      std::string qt = "balanced_awq_int4_g64";
      std::string tok = "flat_bpe_default";
      int rank = 8;
      int la = 4;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--frequency-mhz" && i + 1 < argc) freq = std::stod(argv[++i]);
        else if (arg == "--monkey-ball-mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--model-size" && i + 1 < argc) sz = argv[++i];
        else if (arg == "--quant-tier" && i + 1 < argc) qt = argv[++i];
        else if (arg == "--tokenizer-id" && i + 1 < argc) tok = argv[++i];
        else if (arg == "--subspace-rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
        else if (arg == "--lookahead-frames" && i + 1 < argc) la = std::stoi(argv[++i]);
        else {
          std::cerr << "Unknown --platonic-controls option: " << arg << '\n';
          return 2;
        }
      }
      const auto p = ingine::wave37::build_platonic_controls_preset(freq, mode, sz, qt, tok, rank, la);
      std::cout << ingine::wave37::emit_platonic_controls_json(p).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--inspect-bullion") {
      if (argc < 3) { std::cerr << "--inspect-bullion requires <path>\n"; return 2; }
      std::cout << ingine::wave37::inspect_bullion_file(argv[2]).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--inspect-ngflea") {
      if (argc < 3) { std::cerr << "--inspect-ngflea requires <path>\n"; return 2; }
      std::cout << ingine::wave37::inspect_ngflea_file(argv[2]).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--inspect-multiscript-tok") {
      if (argc < 3) { std::cerr << "--inspect-multiscript-tok requires <path>\n"; return 2; }
      std::cout << ingine::wave37::inspect_multiscript_tokenizer_file(argv[2]).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--visual-diphthongs") {
      ingine::wave37::VisualDiphthongsQuery q;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--anchor-id" && i + 1 < argc) q.anchor_id = argv[++i];
        else if (arg == "--dicke-polarity" && i + 1 < argc) q.dicke_polarity = std::stod(argv[++i]);
        else if (arg == "--w0" && i + 1 < argc) q.simplex_weights[0] = std::stod(argv[++i]);
        else if (arg == "--w1" && i + 1 < argc) q.simplex_weights[1] = std::stod(argv[++i]);
        else if (arg == "--w2" && i + 1 < argc) q.simplex_weights[2] = std::stod(argv[++i]);
        else if (arg == "--w3" && i + 1 < argc) q.simplex_weights[3] = std::stod(argv[++i]);
        else if (arg == "--no-layer0") q.enable_layer0_opcodes = false;
        else if (arg == "--pack-id" && i + 1 < argc) q.pack_id = argv[++i];
        else if (arg == "--consent" && i + 1 < argc) {
          const std::string_view v = argv[++i];
          q.consent_granted = (v == "1" || v == "true");
        } else {
          std::cerr << "Unknown --visual-diphthongs option: " << arg << '\n';
          return 2;
        }
      }
      const auto p = ingine::wave37::run_visual_diphthongs_preset(q);
      std::cout << ingine::wave37::emit_visual_diphthongs_json(p).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--robot-glass-gate") {
      ingine::wave37::RobotGlassGateQuery q;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--enabled" && i + 1 < argc) {
          const std::string_view v = argv[++i];
          q.gate_enabled = (v == "1" || v == "true");
        } else if (arg == "--n-dofs" && i + 1 < argc) q.n_dofs = std::stoi(argv[++i]);
        else if (arg == "--n-zones" && i + 1 < argc) q.n_zones = std::stoi(argv[++i]);
        else if (arg == "--ticks" && i + 1 < argc) q.ticks_tested = std::stoi(argv[++i]);
        else if (arg == "--leaf-enabled" && i + 1 < argc) {
          const std::string_view v = argv[++i];
          q.leaf_enabled = (v == "1" || v == "true");
        } else if (arg == "--leaf-id" && i + 1 < argc) q.leaf_id = argv[++i];
        else {
          std::cerr << "Unknown --robot-glass-gate option: " << arg << '\n';
          return 2;
        }
      }
      const auto p = ingine::wave37::run_robot_glass_gate_preset(q);
      std::cout << ingine::wave37::emit_robot_glass_gate_json(p).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--belief-isa") {
      ingine::wave37::BeliefIsaQuery q;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--ticks" && i + 1 < argc) q.ticks_tested = std::stoi(argv[++i]);
        else if (arg == "--clamp-enabled" && i + 1 < argc) {
          const std::string_view v = argv[++i];
          q.clamp_enabled = !(v == "0" || v == "false");
        } else if (arg == "--forbidden-mask" && i + 1 < argc) {
          const long long v = std::stoll(argv[++i]);
          if (v < 0 || v > 65535) throw std::invalid_argument("forbidden-mask must be in [0, 65535]");
          q.forbidden_action_mask = static_cast<std::uint32_t>(v);
        } else if (arg == "--leaf-enabled" && i + 1 < argc) {
          const std::string_view v = argv[++i];
          q.leaf_enabled = !(v == "0" || v == "false");
        } else if (arg == "--baird-centered" && i + 1 < argc) {
          const std::string_view v = argv[++i];
          q.baird_advantage_centered = !(v == "0" || v == "false");
        } else if (arg == "--leaf-id" && i + 1 < argc) {
          q.leaf_id = argv[++i];
        } else {
          std::cerr << "Unknown --belief-isa option: " << arg << '\n';
          return 2;
        }
      }
      const auto p = ingine::wave37::run_belief_isa_preset(q);
      std::cout << ingine::wave37::emit_belief_isa_json(p).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--residual-lattice-gate") {
      ingine::wave37::ResidualLatticeGateQuery q;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--scenario" && i + 1 < argc) q.scenario = argv[++i];
        else if (arg == "--enabled" && i + 1 < argc) {
          const std::string_view v = argv[++i];
          q.enabled = !(v == "0" || v == "false");
        } else if (arg == "--z4-max" && i + 1 < argc) q.z4_max = std::stod(argv[++i]);
        else if (arg == "--z-axial-max" && i + 1 < argc) q.z_axial_max = std::stod(argv[++i]);
        else if (arg == "--n-rings" && i + 1 < argc) q.n_rings = std::stoi(argv[++i]);
        else {
          std::cerr << "Unknown --residual-lattice-gate option: " << arg << '\n';
          return 2;
        }
      }
      const auto p = ingine::wave37::run_residual_lattice_gate_preset(q);
      std::cout << ingine::wave37::emit_residual_lattice_gate_json(p).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--residual-lattice-eval-bin") {
      if (argc < 7) {
        std::cerr << "--residual-lattice-eval-bin requires <H> <W> <C> <out_f64> <base_f64>\n";
        return 2;
      }
      const int H = std::stoi(argv[2]);
      const int W = std::stoi(argv[3]);
      const int C = std::stoi(argv[4]);
      const std::size_t n = static_cast<std::size_t>(H) * static_cast<std::size_t>(W) * static_cast<std::size_t>(C);
      std::vector<double> out_buf(n), base_buf(n);
      std::ifstream f1(argv[5], std::ios::binary);
      std::ifstream f2(argv[6], std::ios::binary);
      if (!f1.read(reinterpret_cast<char*>(out_buf.data()), static_cast<std::streamsize>(n * sizeof(double))) ||
          !f2.read(reinterpret_cast<char*>(base_buf.data()), static_cast<std::streamsize>(n * sizeof(double)))) {
        throw std::runtime_error("Failed reading f64 binary image inputs");
      }
      const auto r = ingine::wave37::evaluate_residual_lattice_gate_raw(out_buf.data(), base_buf.data(), H, W, C);
      std::cout << nlohmann::json{
          {"enabled", r.enabled},
          {"z_4fold", r.z_4fold},
          {"z_axial", r.z_axial},
          {"nyquist_corner_z", r.nyquist_corner_z},
          {"pass_gate", r.pass_gate},
          {"toggle_off_exact_diff", r.toggle_off_exact_diff},
      }.dump(2) << '\n';
      return 0;
    }
    if (cmd == "--speculative-cascade") {
      ingine::wave37::SpeculativeCascadeQuery q;
      bool seen_enabled = false;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--profile" && i + 1 < argc) q.profile = argv[++i];
        else if (arg == "--enabled" && i + 1 < argc) {
          if (seen_enabled) throw std::invalid_argument("duplicate --enabled");
          seen_enabled = true;
          const std::string_view v = argv[++i];
          if (v == "1" || v == "true") q.enabled = true;
          else if (v == "0" || v == "false") q.enabled = false;
          else throw std::invalid_argument("enabled must be 0|1|false|true");
        } else if (arg == "--warm-rel-bpt-thresh" && i + 1 < argc) {
          q.knee_dials.warm_rel_bpt_thresh = std::stod(argv[++i]);
        } else if (arg == "--recal-lr" && i + 1 < argc) {
          q.knee_dials.recal_lr = std::stod(argv[++i]);
        } else if (arg == "--type4-min-mi-bits" && i + 1 < argc) {
          q.knee_dials.type4_min_mi_bits = std::stod(argv[++i]);
        } else if (arg == "--max-draft-k" && i + 1 < argc) {
          q.max_draft_k = std::stoi(argv[++i]);
        } else {
          std::cerr << "Unknown --speculative-cascade option: " << arg << '\n';
          return 2;
        }
      }
      const auto p = ingine::wave37::run_speculative_cascade_preset(q);
      std::cout << ingine::wave37::emit_speculative_cascade_json(p).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--tenet-vm") {
      ingine::wave37::TenetVmQuery q;
      bool seen_enabled = false;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--scenario" && i + 1 < argc) q.scenario = argv[++i];
        else if (arg == "--enabled" && i + 1 < argc) {
          if (seen_enabled) throw std::invalid_argument("duplicate --enabled");
          seen_enabled = true;
          const std::string_view v = argv[++i];
          if (v == "1" || v == "true") q.enabled = true;
          else if (v == "0" || v == "false") q.enabled = false;
          else throw std::invalid_argument("enabled must be 0|1|false|true");
        } else if (arg == "--seam-decay-shift" && i + 1 < argc) {
          q.seam_decay_shift = std::stoi(argv[++i]);
        } else if (arg == "--ticks-phase-a" && i + 1 < argc) {
          q.ticks_phase_a = std::stoi(argv[++i]);
        } else if (arg == "--ticks-phase-b" && i + 1 < argc) {
          q.ticks_phase_b = std::stoi(argv[++i]);
        } else {
          std::cerr << "Unknown --tenet-vm option: " << arg << '\n';
          return 2;
        }
      }
      const auto p = ingine::wave37::run_tenet_vm_preset(q);
      std::cout << ingine::wave37::emit_tenet_vm_json(p).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--jepa-seam-probe") {
      bool enabled = false;
      bool seen_enabled = false;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--enabled" && i + 1 < argc) {
          if (seen_enabled) throw std::invalid_argument("duplicate --enabled");
          seen_enabled = true;
          const std::string_view v = argv[++i];
          if (v == "1" || v == "true") {
            enabled = true;
          } else if (v == "0" || v == "false") {
            enabled = false;
          } else {
            throw std::invalid_argument("--enabled must be 0|1|false|true");
          }
        } else {
          std::cerr << "Unknown --jepa-seam-probe option: " << arg << '\n';
          return 2;
        }
      }
      std::cout << ingine::wave37::run_jepa_seam_probe(enabled).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--jepa-decision-decode-stdin") {
      ingine::wave37::JepaHostTrustPins pins;
      bool use_pins = false;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--pin-model" && i + 1 < argc) {
          pins.trusted_model_sha256.insert(argv[++i]);
          use_pins = true;
        } else if (arg == "--pin-receipt" && i + 1 < argc) {
          pins.trusted_receipt_sha256.insert(argv[++i]);
          use_pins = true;
        } else if (arg == "--pin-decision" && i + 1 < argc) {
          pins.trusted_decision_sha256.insert(argv[++i]);
          use_pins = true;
        } else {
          std::cerr << "Unknown --jepa-decision-decode-stdin option: " << arg << '\n';
          return 2;
        }
      }
      const std::string raw((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
      const auto d = ingine::wave37::decode_jepa_decision_json(raw, use_pins ? &pins : nullptr);
      std::cout << ingine::wave37::emit_jepa_decision_json(d).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--jepa-context-decode-stdin") {
      ingine::wave37::JepaHostTrustPins pins;
      bool use_pins = false;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--pin-model" && i + 1 < argc) {
          pins.trusted_model_sha256.insert(argv[++i]);
          use_pins = true;
        } else {
          std::cerr << "Unknown --jepa-context-decode-stdin option: " << arg << '\n';
          return 2;
        }
      }
      const std::string raw((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
      const auto c = ingine::wave37::decode_jepa_context_json(raw, use_pins ? &pins : nullptr);
      std::cout << ingine::wave37::emit_jepa_context_json(c).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--jepa-prediction-decode-stdin") {
      ingine::wave37::JepaHostTrustPins pins;
      bool use_pins = false;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--pin-model" && i + 1 < argc) {
          pins.trusted_model_sha256.insert(argv[++i]);
          use_pins = true;
        } else {
          std::cerr << "Unknown --jepa-prediction-decode-stdin option: " << arg << '\n';
          return 2;
        }
      }
      const std::string raw((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
      const auto p = ingine::wave37::decode_jepa_prediction_json(raw, use_pins ? &pins : nullptr);
      std::cout << ingine::wave37::emit_jepa_prediction_json(p).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--jepa-hash-f32-buffers") {
      if (argc < 5) {
        std::cerr << "--jepa-hash-f32-buffers requires <model_sha256> <context_f32_path> <prediction_f32_path>\n";
        return 2;
      }
      const std::string_view model_sha = argv[2];
      std::vector<float> ctx_buf(ingine::wave37::kJepaContextFloats);
      std::vector<float> pred_buf(ingine::wave37::kJepaPredictionFloats);
      std::ifstream fc(argv[3], std::ios::binary | std::ios::ate);
      std::ifstream fp(argv[4], std::ios::binary | std::ios::ate);
      if (!fc || !fp) {
        throw std::runtime_error("Cannot open float32 buffer inputs");
      }
      const auto ctx_bytes = static_cast<std::streamsize>(ctx_buf.size() * sizeof(float));
      const auto pred_bytes = static_cast<std::streamsize>(pred_buf.size() * sizeof(float));
      if (fc.tellg() != ctx_bytes || fp.tellg() != pred_bytes) {
        throw std::invalid_argument("Float32 buffer byte sizes do not match exact [28,192] / [36,192]");
      }
      fc.seekg(0, std::ios::beg);
      fp.seekg(0, std::ios::beg);
      if (!fc.read(reinterpret_cast<char*>(ctx_buf.data()), ctx_bytes) ||
          !fp.read(reinterpret_cast<char*>(pred_buf.data()), pred_bytes)) {
        throw std::runtime_error("Failed reading float32 buffer inputs");
      }
      const auto out = ingine::wave37::build_jepa_prediction_from_buffers(model_sha, ctx_buf, pred_buf);
      std::cout << ingine::wave37::emit_jepa_prediction_json(out).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--atlas-learner-fixtures") {
      const auto fixtures = ingine::wave37::canonical_learner_fixtures();
      nlohmann::json arr = nlohmann::json::array();
      for (const auto& cell : fixtures) {
        arr.push_back(ingine::wave37::emit_learner_cell_json(cell));
      }
      std::cout << arr.dump(2) << '\n';
      return 0;
    }
    if (cmd == "--atlas-learner-decode-stdin" || cmd == "--atlas-learner-cell-stdin" ||
        cmd == "--atlas-learner-path-delta-stdin") {
      std::string raw;
      raw.reserve(4096);
      char buf[4096];
      constexpr std::size_t kCap = ingine::wave37::kAtlasLearnerMaxPayloadBytes;
      while (std::cin.read(buf, sizeof(buf)) || std::cin.gcount() > 0) {
        const auto got = static_cast<std::size_t>(std::cin.gcount());
        if (raw.size() + got > kCap) {
          throw std::invalid_argument("stdin payload exceeds 131072 bytes");
        }
        raw.append(buf, got);
        if (std::cin.eof()) break;
      }
      ingine::wave37::LearnerCell cell;
      if (cmd == "--atlas-learner-decode-stdin") {
        cell = ingine::wave37::decode_learner_cell_json(raw);
      } else if (cmd == "--atlas-learner-cell-stdin") {
        cell = ingine::wave37::build_learner_cell_from_input_json(raw);
      } else {
        cell = ingine::wave37::learner_path_delta_from_input_json(raw);
      }
      std::cout << ingine::wave37::emit_learner_cell_json(cell).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--atlas-learner-ephemeral-probe") {
      ingine::wave37::LearnerConsumer consumer = ingine::wave37::LearnerConsumer::Ingine;
      bool enabled = false;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--consumer" && i + 1 < argc) {
          consumer = ingine::wave37::parse_learner_consumer(argv[++i]);
        } else if (arg == "--enabled" && i + 1 < argc) {
          const std::string_view v = argv[++i];
          if (v == "0" || v == "false") {
            enabled = false;
          } else if (v == "1" || v == "true") {
            enabled = true;
          } else {
            throw std::invalid_argument("Invalid --enabled value (expected 0|1|false|true)");
          }
        } else {
          std::cerr << "Unknown --atlas-learner-ephemeral-probe option: " << arg << '\n';
          return 2;
        }
      }
      std::cout << ingine::wave37::run_learner_ephemeral_probe(consumer, enabled).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--stack-opt-probe") {
      std::string arch = "sm89";
      bool enabled = false;
      for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--arch" && i + 1 < argc) {
          arch = argv[++i];
        } else if (arg == "--enabled" && i + 1 < argc) {
          const std::string_view v = argv[++i];
          if (v == "1" || v == "true") enabled = true;
          else if (v == "0" || v == "false") enabled = false;
          else throw std::invalid_argument("--enabled must be 0|1|false|true");
        } else {
          std::cerr << "Unknown --stack-opt-probe option: " << arg << '\n';
          return 2;
        }
      }
      std::cout << ingine::wave37::run_stack_opt_runtime_probe(arch, enabled).dump(2) << '\n';
      return 0;
    }
    if (cmd == "--budget-select") {
      if (argc < 9) {
        std::cerr << "--budget-select requires <profile.json> <task> <model> <objective> <max_diffused> <lookup_cost> <full_cost>\n";
        return 2;
      }
      const auto prof = ingine::wave37::load_verified_speech_budget_profile(argv[2]);
      const auto route = ingine::wave37::select_monotonic_budget_route(
          prof, argv[3], argv[4], argv[5], std::stoi(argv[6]), std::stoll(argv[7]), std::stoll(argv[8]));
      std::cout << nlohmann::json{
          {"selected", route.has_value() ? nlohmann::json(*route) : nlohmann::json(nullptr)},
          {"profile_sha256_pin", std::string(ingine::wave37::kSpeechBudgetProfilePin)},
          {"monotonic_all_cheaper_checked", true},
          {"certifies_zero_unknowns", false},
      }.dump(2) << '\n';
      return 0;
    }
    std::cerr << "Unknown option: " << cmd << '\n';
    return 2;
  } catch (const std::exception& ex) {
    std::cerr << "ingine-wave37-emit error: " << ex.what() << '\n';
    return 1;
  }
}
