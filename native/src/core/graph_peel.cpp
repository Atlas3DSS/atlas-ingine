#include "ingine/graph_peel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace ingine::wave37 {

namespace {

double require_unit(double val, const char* name) {
  if (!std::isfinite(val) || val < 0.0 || val > 1.0) {
    throw std::invalid_argument(std::string(name) + " must be finite in [0, 1]");
  }
  return val;
}

using EdgeColorEntry = std::array<std::int64_t, 3>;

std::vector<EdgeColorEntry> edge_color_sig(const std::vector<std::vector<std::int64_t>>& adj,
                                           const std::vector<int>& colors) {
  std::map<std::pair<int, int>, std::int64_t> counts;
  const std::int64_t n = static_cast<std::int64_t>(adj.size());
  for (std::int64_t u = 0; u < n; ++u) {
    for (std::int64_t w : adj[static_cast<std::size_t>(u)]) {
      if (u < w) {
        int a = colors[static_cast<std::size_t>(u)];
        int b = colors[static_cast<std::size_t>(w)];
        if (a > b) {
          std::swap(a, b);
        }
        ++counts[{a, b}];
      }
    }
  }
  std::vector<EdgeColorEntry> out;
  out.reserve(counts.size());
  for (const auto& [k, cnt] : counts) {
    out.push_back({static_cast<std::int64_t>(k.first), static_cast<std::int64_t>(k.second), cnt});
  }
  return out;
}

std::pair<std::vector<std::int64_t>, bool> bfs_distance_profile(
    std::int64_t n,
    const std::vector<std::vector<std::int64_t>>& adj,
    std::int64_t root) {
  std::vector<int> dist(static_cast<std::size_t>(n), -1);
  dist[static_cast<std::size_t>(root)] = 0;
  std::deque<std::int64_t> q;
  q.push_back(root);
  bool bipartite = true;
  int max_d = 0;
  while (!q.empty()) {
    const std::int64_t u = q.front();
    q.pop_front();
    const int du = dist[static_cast<std::size_t>(u)];
    for (std::int64_t w : adj[static_cast<std::size_t>(u)]) {
      int& dw = dist[static_cast<std::size_t>(w)];
      if (dw == -1) {
        dw = du + 1;
        if (dw > max_d) {
          max_d = dw;
        }
        q.push_back(w);
      } else if ((dw & 1) == (du & 1)) {
        bipartite = false;
      }
    }
  }
  std::vector<std::int64_t> hist(static_cast<std::size_t>(max_d) + 1u, 0);
  for (int d : dist) {
    if (d >= 0) {
      ++hist[static_cast<std::size_t>(d)];
    }
  }
  return {std::move(hist), bipartite};
}

}  // namespace

double round_decimals(double val, int decimals) {
  if (!std::isfinite(val)) {
    throw std::invalid_argument("round_decimals requires finite input");
  }
  const double scale = std::pow(10.0, static_cast<double>(decimals));
  double r = std::nearbyint(val * scale) / scale;
  if (r == 0.0) {
    r = 0.0;
  }
  return r;
}

std::string belnap_validate(std::string_view code) {
  std::size_t start = 0;
  std::size_t end = code.size();
  while (start < end && (code[start] == ' ' || code[start] == '\t' || code[start] == '\n' || code[start] == '\r')) {
    ++start;
  }
  while (end > start && (code[end - 1] == ' ' || code[end - 1] == '\t' || code[end - 1] == '\n' || code[end - 1] == '\r')) {
    --end;
  }
  std::string_view raw = code.substr(start, end - start);
  if (raw.size() == 4 && raw.front() == '[' && raw.back() == ']') {
    raw = raw.substr(1, 2);
  }
  if (raw == "00" || raw == "01" || raw == "10" || raw == "11") {
    return std::string(raw);
  }
  throw std::invalid_argument("Invalid Belnap code; expected one of 00, 01, 10, 11");
}

std::string belnap_classify(bool has_support, bool has_refutation) {
  std::string out(2, '0');
  out[0] = has_support ? '1' : '0';
  out[1] = has_refutation ? '1' : '0';
  return out;
}

std::string belnap_label(std::string_view code) {
  const std::string c = belnap_validate(code);
  if (c == "10") return "VERIFIED";
  if (c == "01") return "FALSIFIED";
  if (c == "00") return "HOLE_UNKNOWN";
  return "CONTRADICTION_TENSION";
}

HoleClassification classify_hole(double policy_defect_rate,
                                 double overconstraint_rate,
                                 double auditor_coverage,
                                 double auditor_redundancy,
                                 double threshold) {
  const double p_def = require_unit(policy_defect_rate, "policy_defect_rate");
  const double p_ovr = require_unit(overconstraint_rate, "overconstraint_rate");
  const double a_cov = require_unit(auditor_coverage, "auditor_coverage");
  const double a_red = require_unit(auditor_redundancy, "auditor_redundancy");
  const double thr = require_unit(threshold, "threshold");
  if (thr <= 0.0) {
    throw std::invalid_argument("threshold must be in (0, 1]");
  }

  const double a_gap = 1.0 - a_cov;
  const bool more_p = p_def >= thr;
  const bool less_p = p_ovr >= thr;
  const bool more_a = a_gap >= thr;
  const bool fewer_a = a_red >= thr;

  const bool policy_active = more_p || less_p;
  const bool auditor_active = more_a || fewer_a;

  HoleClassification res;
  res.threshold = thr;
  res.more_policy = round_decimals(p_def, 6);
  res.less_policy = round_decimals(p_ovr, 6);
  res.more_auditors = round_decimals(a_gap, 6);
  res.fewer_auditors = round_decimals(a_red, 6);
  res.policy_active = policy_active;
  res.auditors_active = auditor_active;

  if ((policy_active && auditor_active) || (more_p && less_p) || (more_a && fewer_a)) {
    res.option = "COMBO";
    res.reason = "MULTIPLE_CONCURRENT_AXES_ACTIVE";
  } else if (more_p) {
    res.option = "MORE_POLICY";
    res.reason = "POLICY_DEFECT_ABOVE_THRESHOLD";
  } else if (less_p) {
    res.option = "LESS_POLICY";
    res.reason = "OVERCONSTRAINT_ABOVE_THRESHOLD";
  } else if (more_a) {
    res.option = "MORE_AUDITORS";
    res.reason = "AUDITOR_COVERAGE_GAP_ABOVE_THRESHOLD";
  } else if (fewer_a) {
    res.option = "FEWER_AUDITORS";
    res.reason = "AUDITOR_REDUNDANCY_ABOVE_THRESHOLD";
  } else {
    const std::array<std::pair<const char*, double>, 4> scores = {{
        {"MORE_POLICY", p_def},
        {"LESS_POLICY", p_ovr},
        {"MORE_AUDITORS", a_gap},
        {"FEWER_AUDITORS", a_red},
    }};
    double max_val = scores[0].second;
    for (const auto& kv : scores) {
      if (kv.second > max_val) {
        max_val = kv.second;
      }
    }
    std::vector<const char*> tied;
    for (const auto& kv : scores) {
      if (kv.second == max_val) {
        tied.push_back(kv.first);
      }
    }
    if (tied.size() > 1) {
      res.option = "COMBO";
      res.reason = "SUBTHRESHOLD_TIE_ACROSS_AXES";
    } else {
      res.option = tied[0];
      res.reason = "DOMINANT_SUBTHRESHOLD_SIGNAL";
    }
  }
  return res;
}

NormalizedGraph normalize_graph(const std::vector<Edge>& edges,
                                std::optional<std::int64_t> n_vertices) {
  std::set<Edge> seen_pairs;
  std::int64_t max_v = -1;
  for (const auto& [u, v] : edges) {
    if (u < 0 || v < 0 || u == v) {
      throw std::invalid_argument("simple graph requires distinct non-negative vertices");
    }
    const std::int64_t a = std::min(u, v);
    const std::int64_t b = std::max(u, v);
    seen_pairs.insert({a, b});
    if (b > max_v) {
      max_v = b;
    }
  }
  const std::int64_t n = n_vertices.has_value() ? *n_vertices : (max_v + 1);
  if (n < 0 || (max_v >= 0 && n <= max_v)) {
    throw std::invalid_argument("invalid n_vertices for graph edge endpoints");
  }
  NormalizedGraph g;
  g.n_vertices = n;
  g.adj.resize(static_cast<std::size_t>(n));
  for (const auto& [a, b] : seen_pairs) {
    g.adj[static_cast<std::size_t>(a)].push_back(b);
    g.adj[static_cast<std::size_t>(b)].push_back(a);
  }
  return g;
}

Peel2CoreResult peel_2core(const std::vector<Edge>& edges,
                           std::optional<std::int64_t> n_vertices) {
  const NormalizedGraph g = normalize_graph(edges, n_vertices);
  const std::int64_t n = g.n_vertices;
  std::vector<std::int64_t> deg(static_cast<std::size_t>(n), 0);
  std::vector<std::uint8_t> alive(static_cast<std::size_t>(n), 1u);
  std::vector<std::int64_t> frontier;
  for (std::int64_t u = 0; u < n; ++u) {
    deg[static_cast<std::size_t>(u)] = static_cast<std::int64_t>(g.adj[static_cast<std::size_t>(u)].size());
    if (deg[static_cast<std::size_t>(u)] <= 1) {
      frontier.push_back(u);
    }
  }

  Peel2CoreResult res;
  res.n_vertices = n;
  while (!frontier.empty()) {
    res.leaf_layers.push_back(frontier);
    std::set<std::int64_t> next_set;
    for (std::int64_t u : frontier) {
      if (!alive[static_cast<std::size_t>(u)]) {
        continue;
      }
      alive[static_cast<std::size_t>(u)] = 0u;
      ++res.peeled_count;
      for (std::int64_t w : g.adj[static_cast<std::size_t>(u)]) {
        if (alive[static_cast<std::size_t>(w)]) {
          --deg[static_cast<std::size_t>(w)];
          if (deg[static_cast<std::size_t>(w)] <= 1) {
            next_set.insert(w);
          }
        }
      }
    }
    frontier.clear();
    for (std::int64_t w : next_set) {
      if (alive[static_cast<std::size_t>(w)]) {
        frontier.push_back(w);
      }
    }
  }

  for (std::int64_t u = 0; u < n; ++u) {
    if (alive[static_cast<std::size_t>(u)]) {
      res.core_vertices.push_back(u);
    }
  }
  for (std::int64_t u : res.core_vertices) {
    for (std::int64_t w : g.adj[static_cast<std::size_t>(u)]) {
      if (alive[static_cast<std::size_t>(w)] && u < w) {
        res.core_edges.emplace_back(u, w);
      }
    }
  }
  res.peel_ratio = (n > 0) ? round_decimals(static_cast<double>(res.peeled_count) / static_cast<double>(n), 6) : 0.0;
  res.has_cycle_core = !res.core_vertices.empty();
  return res;
}

RefineResult refine_from_seeds(const std::vector<Edge>& edges,
                               const std::map<std::int64_t, std::string>& seed_map,
                               int rounds,
                               std::optional<std::int64_t> n_vertices) {
  if (rounds < 0) {
    throw std::invalid_argument("rounds must be a non-negative int");
  }
  const NormalizedGraph g = normalize_graph(edges, n_vertices);
  const std::int64_t n = g.n_vertices;
  for (const auto& [k, _] : seed_map) {
    if (k < 0 || k >= n) {
      throw std::invalid_argument("seed vertex out of range [0, n)");
    }
  }

  using InitSig = std::pair<std::size_t, std::string>;
  std::vector<InitSig> init_sigs;
  init_sigs.reserve(static_cast<std::size_t>(n));
  std::set<InitSig> init_unique;
  for (std::int64_t u = 0; u < n; ++u) {
    auto it = seed_map.find(u);
    InitSig sig{g.adj[static_cast<std::size_t>(u)].size(), (it != seed_map.end()) ? it->second : std::string()};
    init_unique.insert(sig);
    init_sigs.push_back(std::move(sig));
  }

  std::map<InitSig, int> init_palette;
  int next_color = 0;
  for (const auto& s : init_unique) {
    init_palette[s] = next_color++;
  }
  std::vector<int> colors(static_cast<std::size_t>(n), 0);
  for (std::int64_t u = 0; u < n; ++u) {
    colors[static_cast<std::size_t>(u)] = init_palette[init_sigs[static_cast<std::size_t>(u)]];
  }

  using RoundSig = std::pair<int, std::vector<int>>;
  for (int r = 0; r < rounds; ++r) {
    std::vector<RoundSig> sigs;
    sigs.reserve(static_cast<std::size_t>(n));
    std::set<RoundSig> unique_sigs;
    for (std::int64_t u = 0; u < n; ++u) {
      std::vector<int> nbr_colors;
      nbr_colors.reserve(g.adj[static_cast<std::size_t>(u)].size());
      for (std::int64_t w : g.adj[static_cast<std::size_t>(u)]) {
        nbr_colors.push_back(colors[static_cast<std::size_t>(w)]);
      }
      std::sort(nbr_colors.begin(), nbr_colors.end());
      RoundSig sig{colors[static_cast<std::size_t>(u)], std::move(nbr_colors)};
      unique_sigs.insert(sig);
      sigs.push_back(std::move(sig));
    }
    std::map<RoundSig, int> pal;
    int idx = 0;
    for (const auto& s : unique_sigs) {
      pal[s] = idx++;
    }
    std::vector<int> new_colors(static_cast<std::size_t>(n), 0);
    for (std::int64_t u = 0; u < n; ++u) {
      new_colors[static_cast<std::size_t>(u)] = pal[sigs[static_cast<std::size_t>(u)]];
    }
    if (new_colors == colors) {
      break;
    }
    colors = std::move(new_colors);
  }

  std::map<int, std::vector<std::int64_t>> classes;
  for (std::int64_t u = 0; u < n; ++u) {
    classes[colors[static_cast<std::size_t>(u)]].push_back(u);
  }

  RefineResult res;
  res.n_vertices = n;
  res.rounds = rounds;
  res.colors = std::move(colors);
  res.n_classes = static_cast<int>(classes.size());
  for (auto& [_, vs] : classes) {
    std::sort(vs.begin(), vs.end());
    if (vs.size() == 1) {
      res.identifiable_vertices.push_back(vs[0]);
    } else {
      res.stalled_classes.push_back(std::move(vs));
    }
  }
  std::sort(res.identifiable_vertices.begin(), res.identifiable_vertices.end());
  std::sort(res.stalled_classes.begin(), res.stalled_classes.end(),
            [](const std::vector<std::int64_t>& a, const std::vector<std::int64_t>& b) {
              if (a.size() != b.size()) return a.size() > b.size();
              return a.front() < b.front();
            });

  std::int64_t stalled_nodes = 0;
  for (const auto& grp : res.stalled_classes) {
    stalled_nodes += static_cast<std::int64_t>(grp.size());
    if (grp.size() == 2) {
      res.mirror_twin_pairs.emplace_back(grp[0], grp[1]);
    }
  }
  res.stall_ratio = (n > 0) ? round_decimals(static_cast<double>(stalled_nodes) / static_cast<double>(n), 6) : 0.0;
  if (stalled_nodes == 0) {
    res.m39_trigger = "NONE";
  } else if (res.stall_ratio >= 0.75 && res.stalled_classes.size() == 1) {
    res.m39_trigger = "GLOBAL_VETO";
  } else {
    res.m39_trigger = "TARGETED_PROBE";
  }

  const std::size_t probe_n = std::min<std::size_t>(res.stalled_classes.size(), 4u);
  res.next_probe_candidates.reserve(probe_n);
  for (std::size_t i = 0; i < probe_n; ++i) {
    res.next_probe_candidates.push_back(res.stalled_classes[i][0]);
  }
  return res;
}

RefineResult refine_from_seed_list(const std::vector<Edge>& edges,
                                   const std::vector<std::int64_t>& seeds,
                                   int rounds,
                                   std::optional<std::int64_t> n_vertices) {
  std::map<std::int64_t, std::string> seed_map;
  for (std::size_t idx = 0; idx < seeds.size(); ++idx) {
    seed_map[seeds[idx]] = "S" + std::to_string(idx);
  }
  return refine_from_seeds(edges, seed_map, rounds, n_vertices);
}

DiscrepancyResult first_discrepancy(const std::vector<Edge>& edges_g,
                                    const std::vector<Edge>& edges_h,
                                    const std::map<std::int64_t, std::string>& seeds_g,
                                    const std::map<std::int64_t, std::string>& seeds_h,
                                    int rounds,
                                    std::optional<std::int64_t> n_vertices) {
  const NormalizedGraph gg = normalize_graph(edges_g, n_vertices);
  const NormalizedGraph gh = normalize_graph(edges_h, n_vertices);
  if (gg.n_vertices != gh.n_vertices) {
    return {"DISCREPANCY", "vertex_count", gg.n_vertices, 0.0, 0.0, "", {}};
  }
  const std::int64_t n = gg.n_vertices;

  std::int64_t eg = 0;
  std::int64_t eh = 0;
  std::vector<std::size_t> dg(static_cast<std::size_t>(n));
  std::vector<std::size_t> dh(static_cast<std::size_t>(n));
  for (std::int64_t u = 0; u < n; ++u) {
    dg[static_cast<std::size_t>(u)] = gg.adj[static_cast<std::size_t>(u)].size();
    dh[static_cast<std::size_t>(u)] = gh.adj[static_cast<std::size_t>(u)].size();
    eg += static_cast<std::int64_t>(dg[static_cast<std::size_t>(u)]);
    eh += static_cast<std::int64_t>(dh[static_cast<std::size_t>(u)]);
  }
  eg /= 2;
  eh /= 2;
  if (eg != eh) {
    return {"DISCREPANCY", "edge_count", n, 0.0, 0.0, "", {}};
  }

  std::sort(dg.begin(), dg.end());
  std::sort(dh.begin(), dh.end());
  if (dg != dh) {
    return {"DISCREPANCY", "degree_multiset", n, 0.0, 0.0, "", {}};
  }

  const Peel2CoreResult pg = peel_2core(edges_g, n);
  const Peel2CoreResult ph = peel_2core(edges_h, n);
  std::vector<std::size_t> lg_sizes;
  std::vector<std::size_t> lh_sizes;
  for (const auto& lay : pg.leaf_layers) lg_sizes.push_back(lay.size());
  for (const auto& lay : ph.leaf_layers) lh_sizes.push_back(lay.size());
  if (lg_sizes != lh_sizes || pg.core_vertices.size() != ph.core_vertices.size()) {
    return {"DISCREPANCY", "peel_2core", n, 0.0, 0.0, "", {}};
  }

  const RefineResult rg = refine_from_seeds(edges_g, seeds_g, rounds, n);
  const RefineResult rh = refine_from_seeds(edges_h, seeds_h, rounds, n);
  auto color_hist = [](const std::vector<int>& cols) {
    std::map<int, std::int64_t> cnt;
    for (int c : cols) ++cnt[c];
    std::vector<std::int64_t> vals;
    vals.reserve(cnt.size());
    for (const auto& [_, v] : cnt) vals.push_back(v);
    std::sort(vals.begin(), vals.end());
    return vals;
  };
  if (color_hist(rg.colors) != color_hist(rh.colors)) {
    return {"DISCREPANCY", "color_histogram", n, 0.0, 0.0, "", {}};
  }

  if (edge_color_sig(gg.adj, rg.colors) != edge_color_sig(gh.adj, rh.colors)) {
    return {"DISCREPANCY", "edge_color_signature", n, 0.0, 0.0, "", {}};
  }

  if (!rg.stalled_classes.empty() || !rh.stalled_classes.empty()) {
    return {"SYMMETRY_WALL_UNRESOLVED", "refine_from_seeds", n, rg.stall_ratio, rh.stall_ratio,
            rg.m39_trigger, rg.next_probe_candidates};
  }
  return {"CANONICAL_MATCH", "edge_color_signature", n, 0.0, 0.0, "NONE", {}};
}

SymmetryBreakResult bounded_symmetry_break(const std::vector<Edge>& edges_g,
                                           const std::vector<Edge>& edges_h,
                                           std::int64_t max_vertices,
                                           std::optional<std::int64_t> n_vertices) {
  const NormalizedGraph gg = normalize_graph(edges_g, n_vertices);
  const NormalizedGraph gh = normalize_graph(edges_h, n_vertices);
  if (gg.n_vertices != gh.n_vertices) {
    return {"DISCREPANCY", "vertex_count", gg.n_vertices, max_vertices, false};
  }
  const std::int64_t n = gg.n_vertices;
  if (n > max_vertices) {
    return {"EXCEEDED_BOUND", "", n, max_vertices, false};
  }

  using Profile = std::pair<std::vector<std::int64_t>, bool>;
  std::vector<Profile> prof_g;
  std::vector<Profile> prof_h;
  prof_g.reserve(static_cast<std::size_t>(n));
  prof_h.reserve(static_cast<std::size_t>(n));
  for (std::int64_t u = 0; u < n; ++u) {
    prof_g.push_back(bfs_distance_profile(n, gg.adj, u));
    prof_h.push_back(bfs_distance_profile(n, gh.adj, u));
  }
  std::sort(prof_g.begin(), prof_g.end());
  std::sort(prof_h.begin(), prof_h.end());
  if (prof_g != prof_h) {
    return {"DISCREPANCY", "bfs_distance_and_bipartite_profile", n, max_vertices, false};
  }

  std::vector<std::vector<EdgeColorEntry>> sig_g;
  std::vector<std::vector<EdgeColorEntry>> sig_h;
  sig_g.reserve(static_cast<std::size_t>(n));
  sig_h.reserve(static_cast<std::size_t>(n));
  for (std::int64_t u = 0; u < n; ++u) {
    const RefineResult rg = refine_from_seed_list(edges_g, {u}, 3, n);
    const RefineResult rh = refine_from_seed_list(edges_h, {u}, 3, n);
    sig_g.push_back(edge_color_sig(gg.adj, rg.colors));
    sig_h.push_back(edge_color_sig(gh.adj, rh.colors));
  }
  std::sort(sig_g.begin(), sig_g.end());
  std::sort(sig_h.begin(), sig_h.end());
  if (sig_g != sig_h) {
    return {"DISCREPANCY", "1bit_individualization_refinement", n, max_vertices, false};
  }
  return {"NO_1BIT_DISCREPANCY", "", n, max_vertices, false};
}

QuotientCollisionResult quotient_collision_defect_coords(
    const std::vector<std::vector<double>>& coords_projected,
    int quantize_decimals) {
  std::map<std::vector<double>, std::int64_t> fiber_sizes;
  for (const auto& row : coords_projected) {
    std::vector<double> key;
    key.reserve(row.size());
    for (double x : row) {
      if (!std::isfinite(x)) {
        throw std::invalid_argument("coords_projected must contain only finite floats");
      }
      key.push_back(round_decimals(x, quantize_decimals));
    }
    ++fiber_sizes[std::move(key)];
  }
  // Distinct vertex labels 0..n-1: every pair in a fiber of size m >= 2 is discordant.
  QuotientCollisionResult res;
  res.n_items = static_cast<std::int64_t>(coords_projected.size());
  res.n_fibers = static_cast<std::int64_t>(fiber_sizes.size());
  for (const auto& [_, m] : fiber_sizes) {
    if (m >= 2) {
      const std::int64_t pairs = (m * (m - 1)) / 2;
      res.same_fiber_pairs += pairs;
      res.discordant_pairs += pairs;
      ++res.colliding_fiber_count;
    }
  }
  res.collision_defect_rate = (res.same_fiber_pairs > 0)
                                  ? static_cast<double>(res.discordant_pairs) /
                                        static_cast<double>(res.same_fiber_pairs)
                                  : 0.0;
  res.is_label_consistent = (res.discordant_pairs == 0);
  return res;
}

}  // namespace ingine::wave37
