#include "glm5/glm5_gate1_metrics.h"
#include "glm5/glm5_gguf.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {
namespace {

double sorted_quantile(const std::vector<double>& sorted, double q) noexcept {
  if (sorted.empty()) return 0.0;
  if (sorted.size() == 1) return sorted.front();
  const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(sorted.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  if (lo == hi) return sorted[lo];
  if (!std::isfinite(sorted[lo]) || !std::isfinite(sorted[hi])) return sorted[hi];
  const double frac = pos - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

nlohmann::ordered_json json_f64_or_null(double v) {
  return std::isfinite(v) ? nlohmann::ordered_json(v) : nlohmann::ordered_json(nullptr);
}

bool is_valid_sha256_hex(std::string_view s) noexcept {
  if (s.size() != 64) return false;
  for (unsigned char c : s) {
    if (!std::isxdigit(c)) return false;
  }
  return true;
}

std::filesystem::path resolve_safe_relative_file(const std::filesystem::path& base_dir, std::string_view rel_str) {
  if (rel_str.empty()) {
    throw std::invalid_argument("oracle route trace manifest contains empty relative file path");
  }
  const std::filesystem::path rel(rel_str);
  if (rel.is_absolute()) {
    throw std::invalid_argument("oracle route trace manifest forbids absolute file path: " + std::string(rel_str));
  }
  for (const auto& part : rel) {
    if (part == "..") {
      throw std::invalid_argument("oracle route trace manifest forbids parent traversal: " + std::string(rel_str));
    }
  }
  const std::filesystem::path full = base_dir / rel;
  std::error_code ec;
  if (!std::filesystem::is_regular_file(full, ec) || ec) {
    throw std::runtime_error("missing or non-regular oracle route trace file: " + full.string());
  }
  return full;
}

template <typename T>
std::vector<T> read_typed_file_strict(const std::filesystem::path& path, std::size_t expected_elems, const char* tag) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec) || ec) {
    throw std::runtime_error(std::string(tag) + ": missing or non-regular file " + path.string());
  }
  const std::uintmax_t byte_size = std::filesystem::file_size(path, ec);
  if (ec) {
    throw std::runtime_error(std::string(tag) + ": cannot stat " + path.string() + ": " + ec.message());
  }
  if (byte_size == 0) {
    throw std::invalid_argument(std::string(tag) + ": empty dump file " + path.string());
  }
  if ((byte_size % sizeof(T)) != 0) {
    throw std::invalid_argument(std::string(tag) + ": malformed byte count " + std::to_string(byte_size) +
                                " (not a multiple of " + std::to_string(sizeof(T)) + ") in " + path.string());
  }
  if (byte_size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()) ||
      (byte_size / sizeof(T)) > std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument(std::string(tag) + ": dump file too large " + path.string());
  }
  const std::size_t elems = static_cast<std::size_t>(byte_size / sizeof(T));
  if (expected_elems > 0 && elems != expected_elems) {
    throw std::invalid_argument(std::string(tag) + ": element count mismatch in " + path.string() + " (got " +
                                std::to_string(elems) + " elems / " + std::to_string(byte_size) + " bytes, expected " +
                                std::to_string(expected_elems) + " elems)");
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error(std::string(tag) + ": cannot open " + path.string());
  }
  std::vector<T> out(elems);
  const auto want_bytes = static_cast<std::streamsize>(elems * sizeof(T));
  if (!in.read(reinterpret_cast<char*>(out.data()), want_bytes) || in.gcount() != want_bytes) {
    throw std::runtime_error(std::string(tag) + ": short read on " + path.string());
  }
  if (in.get() != std::ifstream::traits_type::eof()) {
    throw std::invalid_argument(std::string(tag) + ": unexpected trailing bytes in " + path.string());
  }
  return out;
}

nlohmann::ordered_json route_audit_summary_fields(const Glm5RouteDivergenceAudit& a) {
  nlohmann::ordered_json leaving_scores = nlohmann::ordered_json::array();
  for (double sc : a.first_divergent_leaving_ref_scores) leaving_scores.push_back(json_f64_or_null(sc));
  nlohmann::ordered_json entering_scores = nlohmann::ordered_json::array();
  for (double sc : a.first_divergent_entering_ref_scores) entering_scores.push_back(json_f64_or_null(sc));
  return nlohmann::ordered_json{
      {"expected_layer_count", a.expected_layer_count},
      {"checked_layer_count", a.checked_layer_count},
      {"all_layers_checked", a.all_layers_checked},
      {"valid_ref_layer_count", a.valid_ref_layer_count},
      {"valid_gpu_layer_count", a.valid_gpu_layer_count},
      {"checked_layers", a.checked_layers},
      {"route_diverged", a.route_diverged},
      {"explained_by_boundary", a.explained_by_boundary},
      {"explanation_status", a.explanation_status},
      {"divergent_layer_count", a.divergent_layer_count},
      {"first_divergent_layer", a.first_divergent_layer},
      {"first_divergent_ref_set_valid", a.first_divergent_ref_set_valid},
      {"first_divergent_gpu_set_valid", a.first_divergent_gpu_set_valid},
      {"first_divergent_ref_gap", json_f64_or_null(a.first_divergent_ref_gap)},
      {"first_divergent_actual_exchange_ref_gap", json_f64_or_null(a.first_divergent_actual_exchange_ref_gap)},
      {"first_divergent_gpu_gap", json_f64_or_null(a.first_divergent_gpu_gap)},
      {"first_divergent_gpu_topk", a.first_divergent_gpu_topk},
      {"first_divergent_ref_topk", a.first_divergent_ref_topk},
      {"first_divergent_leaving_ids", a.first_divergent_leaving_ids},
      {"first_divergent_entering_ids", a.first_divergent_entering_ids},
      {"first_divergent_leaving_ref_scores", leaving_scores},
      {"first_divergent_entering_ref_scores", entering_scores},
      {"min_gpu_boundary_layer_observation", a.min_gpu_boundary_layer},
      {"min_gpu_boundary_gap_observation", json_f64_or_null(a.min_gpu_boundary_gap_all_layers)},
  };
}

}  // namespace

std::span<const std::int32_t> Glm5OracleRouteTrace::topk_row(int moe_idx, int pos) const {
  if (moe_idx < 0 || moe_idx >= n_moe_layers || pos < 0 || pos >= n_tokens) {
    throw std::out_of_range("Glm5OracleRouteTrace::topk_row index out of range");
  }
  const std::size_t off = (static_cast<std::size_t>(moe_idx) * static_cast<std::size_t>(n_tokens) +
                           static_cast<std::size_t>(pos)) *
                          static_cast<std::size_t>(n_expert_used);
  return std::span<const std::int32_t>(oracle_topk.data() + off, static_cast<std::size_t>(n_expert_used));
}

std::span<const float> Glm5OracleRouteTrace::probs_biased_row(int moe_idx, int pos) const {
  if (moe_idx < 0 || moe_idx >= n_moe_layers || pos < 0 || pos >= n_tokens) {
    throw std::out_of_range("Glm5OracleRouteTrace::probs_biased_row index out of range");
  }
  const std::size_t off = (static_cast<std::size_t>(moe_idx) * static_cast<std::size_t>(n_tokens) +
                           static_cast<std::size_t>(pos)) *
                          static_cast<std::size_t>(n_expert);
  return std::span<const float>(oracle_probs_biased.data() + off, static_cast<std::size_t>(n_expert));
}

Glm5LogitParityMetrics compute_logit_parity(std::span<const float> got, std::span<const float> want, int n_tokens,
                                            int vocab_size) {
  if (n_tokens <= 0 || vocab_size <= 0) {
    throw std::invalid_argument("compute_logit_parity: n_tokens and vocab_size must be positive");
  }
  const std::size_t expected = static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(vocab_size);
  if (got.size() != expected || want.size() != expected) {
    throw std::invalid_argument("compute_logit_parity: tensor size does not match n_tokens * vocab_size");
  }

  Glm5LogitParityMetrics out;
  out.n_tokens = n_tokens;
  out.vocab_size = vocab_size;
  out.min_cosine = 1.0;

  std::vector<double> col_max_abs;
  std::vector<double> kls;
  col_max_abs.reserve(static_cast<std::size_t>(n_tokens));
  kls.reserve(static_cast<std::size_t>(n_tokens));

  double cosine_sum = 0.0;
  for (int t = 0; t < n_tokens; ++t) {
    const std::size_t row_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(vocab_size);
    const float* g_row = got.data() + row_off;
    const float* w_row = want.data() + row_off;

    bool row_finite = true;
    double row_max_diff = 0.0;
    double max_g = -std::numeric_limits<double>::infinity();
    double max_w = -std::numeric_limits<double>::infinity();
    double second_g = -std::numeric_limits<double>::infinity();
    double second_w = -std::numeric_limits<double>::infinity();
    std::int32_t argmax_g = 0;
    std::int32_t argmax_w = 0;
    double dot_gw = 0.0;
    double norm_g2 = 0.0;
    double norm_w2 = 0.0;

    for (int v = 0; v < vocab_size; ++v) {
      const float gv_f = g_row[v];
      const float wv_f = w_row[v];
      if (!std::isfinite(gv_f) || !std::isfinite(wv_f)) {
        row_finite = false;
        ++out.non_finite_count;
        continue;
      }
      const double gv = static_cast<double>(gv_f);
      const double wv = static_cast<double>(wv_f);
      row_max_diff = std::max(row_max_diff, std::fabs(gv - wv));
      dot_gw += gv * wv;
      norm_g2 += gv * gv;
      norm_w2 += wv * wv;

      if (v == 0 || gv > max_g) {
        if (v > 0) second_g = max_g;
        max_g = gv;
        argmax_g = v;
      } else if (gv > second_g) {
        second_g = gv;
      }

      if (v == 0 || wv > max_w) {
        if (v > 0) second_w = max_w;
        max_w = wv;
        argmax_w = v;
      } else if (wv > second_w) {
        second_w = wv;
      }
    }

    double row_kl = std::numeric_limits<double>::infinity();
    double row_cos = 0.0;
    if (row_finite) {
      double sum_eg = 0.0;
      double sum_ew = 0.0;
      for (int v = 0; v < vocab_size; ++v) {
        sum_eg += std::exp(static_cast<double>(g_row[v]) - max_g);
        sum_ew += std::exp(static_cast<double>(w_row[v]) - max_w);
      }
      const double log_zg = max_g + std::log(sum_eg);
      const double log_zw = max_w + std::log(sum_ew);
      double kl_acc = 0.0;
      for (int v = 0; v < vocab_size; ++v) {
        const double gv = static_cast<double>(g_row[v]);
        const double wv = static_cast<double>(w_row[v]);
        const double p_w = std::exp(wv - max_w) / sum_ew;
        if (p_w > 0.0) {
          kl_acc += p_w * ((wv - log_zw) - (gv - log_zg));
        }
      }
      row_kl = std::max(0.0, kl_acc);
      if (norm_g2 > 0.0 && norm_w2 > 0.0) {
        row_cos = std::clamp(dot_gw / (std::sqrt(norm_g2) * std::sqrt(norm_w2)), -1.0, 1.0);
      } else if (norm_g2 == 0.0 && norm_w2 == 0.0) {
        row_cos = 1.0;
      }
    } else {
      row_max_diff = std::numeric_limits<double>::infinity();
    }

    col_max_abs.push_back(row_max_diff);
    kls.push_back(row_kl);
    out.max_abs_diff = std::max(out.max_abs_diff, row_max_diff);
    out.kl_max = std::max(out.kl_max, row_kl);
    out.min_cosine = std::min(out.min_cosine, row_cos);
    cosine_sum += row_cos;

    if (row_finite && argmax_g == argmax_w) {
      ++out.top1_matches;
    } else {
      const double want_margin =
          (vocab_size > 1 && std::isfinite(second_w)) ? (max_w - second_w) : std::numeric_limits<double>::infinity();
      const double got_margin =
          (vocab_size > 1 && std::isfinite(second_g)) ? (max_g - second_g) : std::numeric_limits<double>::infinity();
      out.mismatches.push_back(Glm5Top1Mismatch{
          t,
          row_finite ? argmax_g : -1,
          row_finite ? argmax_w : -1,
          want_margin,
          got_margin,
          row_kl,
      });
    }
  }

  std::sort(col_max_abs.begin(), col_max_abs.end());
  std::sort(kls.begin(), kls.end());
  out.median_col_max_abs = sorted_quantile(col_max_abs, 0.50);
  out.p99_col_max_abs = sorted_quantile(col_max_abs, 0.99);
  out.kl_p50 = sorted_quantile(kls, 0.50);
  out.kl_p99 = sorted_quantile(kls, 0.99);
  out.top1_agreement = static_cast<double>(out.top1_matches) / static_cast<double>(n_tokens);
  out.mean_cosine = cosine_sum / static_cast<double>(n_tokens);
  return out;
}

double compute_max_abs_diff(std::span<const float> a, std::span<const float> b) noexcept {
  if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return std::numeric_limits<double>::infinity();
    }
    m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return m;
}

Glm5NegativeControlResult evaluate_negative_control_shift(std::span<const float> perturbed,
                                                        std::span<const float> baseline, double min_shift) {
  if (!std::isfinite(min_shift) || min_shift <= 0.0) {
    throw std::invalid_argument("evaluate_negative_control_shift: min_shift must be finite and positive");
  }

  Glm5NegativeControlResult out;
  out.baseline_size = baseline.size();
  out.perturbed_size = perturbed.size();
  out.min_shift = min_shift;
  out.non_empty = (!baseline.empty() && !perturbed.empty());
  out.same_size = (out.non_empty && baseline.size() == perturbed.size());

  auto all_finite_nonempty = [](std::span<const float> s) noexcept {
    if (s.empty()) return false;
    for (float v : s) {
      if (!std::isfinite(v)) return false;
    }
    return true;
  };
  out.baseline_finite = all_finite_nonempty(baseline);
  out.perturbed_finite = all_finite_nonempty(perturbed);

  if (!out.non_empty) {
    out.reason = "empty baseline or perturbed output";
    return out;
  }
  if (!out.baseline_finite || !out.perturbed_finite) {
    out.reason = "non-finite element in baseline or perturbed output";
    return out;
  }
  if (!out.same_size) {
    out.reason = "baseline and perturbed output sizes differ (" + std::to_string(out.baseline_size) + " vs " +
                 std::to_string(out.perturbed_size) + ")";
    return out;
  }

  double max_diff = 0.0;
  for (std::size_t i = 0; i < baseline.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(static_cast<double>(perturbed[i]) - static_cast<double>(baseline[i])));
  }
  out.shift_finite = std::isfinite(max_diff);
  if (!out.shift_finite) {
    out.reason = "computed shift is non-finite";
    return out;
  }
  out.max_abs_shift = max_diff;
  if (!(max_diff > min_shift)) {
    out.reason = "measured finite shift does not exceed threshold";
    return out;
  }
  out.passed = true;
  out.reason = "ok";
  return out;
}

std::vector<float> read_f32_file_strict(const std::filesystem::path& path, std::size_t expected_elems) {
  auto out = read_typed_file_strict<float>(path, expected_elems, "read_f32_file_strict");
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (!std::isfinite(out[i])) {
      throw std::invalid_argument("read_f32_file_strict: non-finite float in " + path.string() + " at index " +
                                  std::to_string(i));
    }
  }
  return out;
}

std::vector<std::int32_t> read_i32_file_strict(const std::filesystem::path& path, std::size_t expected_elems) {
  return read_typed_file_strict<std::int32_t>(path, expected_elems, "read_i32_file_strict");
}

bool bitwise_equal_f32(std::span<const float> a, std::span<const float> b) noexcept {
  if (a.size() != b.size()) return false;
  if (a.empty()) return true;
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

double min_router_boundary_gap(std::span<const float> biased_probs_row, int n_expert, int k_used) {
  if (n_expert <= 0 || k_used <= 0) {
    throw std::invalid_argument("min_router_boundary_gap: n_expert and k_used must be positive");
  }
  if (biased_probs_row.size() != static_cast<std::size_t>(n_expert)) {
    throw std::invalid_argument("min_router_boundary_gap: row size must equal n_expert");
  }
  if (k_used >= n_expert) {
    return std::numeric_limits<double>::infinity();
  }
  std::vector<double> sorted(static_cast<std::size_t>(n_expert));
  for (int e = 0; e < n_expert; ++e) {
    if (!std::isfinite(biased_probs_row[static_cast<std::size_t>(e)])) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    sorted[static_cast<std::size_t>(e)] = static_cast<double>(biased_probs_row[static_cast<std::size_t>(e)]);
  }
  std::sort(sorted.begin(), sorted.end(), std::greater<double>());
  return sorted[static_cast<std::size_t>(k_used - 1)] - sorted[static_cast<std::size_t>(k_used)];
}

bool moe_topk_valid_for_scores(std::span<const std::int32_t> topk, std::span<const float> biased_scores,
                               int n_expert, int k_used) {
  if (n_expert <= 0 || k_used <= 0 || k_used > n_expert) return false;
  if (topk.size() != static_cast<std::size_t>(k_used) ||
      biased_scores.size() != static_cast<std::size_t>(n_expert)) {
    return false;
  }
  for (int e = 0; e < n_expert; ++e) {
    if (!std::isfinite(biased_scores[static_cast<std::size_t>(e)])) return false;
  }
  std::vector<std::uint8_t> selected(static_cast<std::size_t>(n_expert), 0);
  double min_sel = std::numeric_limits<double>::infinity();
  for (std::int32_t id : topk) {
    if (id < 0 || id >= n_expert) return false;
    const auto idx = static_cast<std::size_t>(id);
    if (selected[idx] != 0) return false;
    selected[idx] = 1;
    min_sel = std::min(min_sel, static_cast<double>(biased_scores[idx]));
  }
  if (k_used == n_expert) return true;
  double max_unsel = -std::numeric_limits<double>::infinity();
  for (int e = 0; e < n_expert; ++e) {
    if (selected[static_cast<std::size_t>(e)] == 0) {
      max_unsel = std::max(max_unsel, static_cast<double>(biased_scores[static_cast<std::size_t>(e)]));
    }
  }
  return min_sel >= max_unsel;
}

bool moe_expert_sets_equal(std::span<const std::int32_t> gpu_topk, std::span<const std::int32_t> ref_topk,
                           int n_expert, int k_used) {
  if (n_expert <= 0 || k_used <= 0 || k_used > n_expert) {
    throw std::invalid_argument("moe_expert_sets_equal: invalid n_expert/k_used");
  }
  if (gpu_topk.size() != static_cast<std::size_t>(k_used) ||
      ref_topk.size() != static_cast<std::size_t>(k_used)) {
    throw std::invalid_argument("moe_expert_sets_equal: topk span length does not match k_used");
  }
  auto normalize = [&](std::span<const std::int32_t> ids, const char* tag) {
    std::vector<std::int32_t> sorted(ids.begin(), ids.end());
    for (std::int32_t id : sorted) {
      if (id < 0 || id >= n_expert) {
        throw std::invalid_argument(std::string("moe_expert_sets_equal: out-of-range expert id in ") + tag);
      }
    }
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
      throw std::invalid_argument(std::string("moe_expert_sets_equal: duplicate expert id in ") + tag);
    }
    return sorted;
  };
  return normalize(gpu_topk, "gpu_topk") == normalize(ref_topk, "ref_topk");
}

Glm5RouteDivergenceAudit audit_moe_route_divergence(int pos, std::span<const Glm5RouteLayerTrace> layers,
                                                    double boundary_margin_max, int expected_layer_count) {
  if (pos < 0) {
    throw std::invalid_argument("audit_moe_route_divergence: pos must be non-negative");
  }
  if (!std::isfinite(boundary_margin_max) || boundary_margin_max <= 0.0) {
    throw std::invalid_argument("audit_moe_route_divergence: boundary_margin_max must be finite and positive");
  }
  if (expected_layer_count < 0) {
    throw std::invalid_argument("audit_moe_route_divergence: expected_layer_count must be non-negative");
  }

  const int want_layers =
      (expected_layer_count > 0) ? expected_layer_count : static_cast<int>(layers.size());
  Glm5RouteDivergenceAudit out;
  out.pos = pos;
  out.expected_layer_count = want_layers;
  out.checked_layer_count = static_cast<int>(layers.size());
  out.checked_layers.reserve(layers.size());

  bool layers_order_valid = !layers.empty();
  int prev_layer = -1;

  for (const auto& lt : layers) {
    out.checked_layers.push_back(lt.layer);
    if (lt.layer < 0 || lt.layer <= prev_layer) {
      layers_order_valid = false;
    }
    prev_layer = lt.layer;

    const std::size_t ne_sz = lt.ref_biased_scores.size();
    const std::size_t k_sz = lt.ref_topk.size();
    const bool dims_ok = (ne_sz > 0 && lt.gpu_biased_scores.size() == ne_sz && k_sz > 0 && lt.gpu_topk.size() == k_sz &&
                          k_sz <= ne_sz && ne_sz <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
    bool ref_valid = false;
    bool gpu_valid = false;
    bool sets_equal = lt.expert_sets_equal;
    double ref_gap = lt.ref_boundary_gap;
    double gpu_gap = lt.gpu_boundary_gap;

    if (dims_ok) {
      const int n_expert = static_cast<int>(ne_sz);
      const int k_used = static_cast<int>(k_sz);
      ref_valid = moe_topk_valid_for_scores(lt.ref_topk, lt.ref_biased_scores, n_expert, k_used);
      gpu_valid = moe_topk_valid_for_scores(lt.gpu_topk, lt.gpu_biased_scores, n_expert, k_used);
      if (ref_valid) ++out.valid_ref_layer_count;
      if (gpu_valid) ++out.valid_gpu_layer_count;
      if (ref_valid && gpu_valid) {
        sets_equal = moe_expert_sets_equal(lt.gpu_topk, lt.ref_topk, n_expert, k_used);
        ref_gap = min_router_boundary_gap(lt.ref_biased_scores, n_expert, k_used);
        gpu_gap = min_router_boundary_gap(lt.gpu_biased_scores, n_expert, k_used);
      }
    }

    if (std::isfinite(gpu_gap) && gpu_gap >= 0.0 && gpu_gap < out.min_gpu_boundary_gap_all_layers) {
      out.min_gpu_boundary_gap_all_layers = gpu_gap;
      out.min_gpu_boundary_layer = lt.layer;
    }
    if (!sets_equal) {
      ++out.divergent_layer_count;
      if (out.first_divergent_layer < 0) {
        out.first_divergent_layer = lt.layer;
        out.first_divergent_ref_gap = ref_gap;
        out.first_divergent_gpu_gap = gpu_gap;
        out.first_divergent_gpu_topk = lt.gpu_topk;
        out.first_divergent_ref_topk = lt.ref_topk;
        out.first_divergent_ref_set_valid = ref_valid;
        out.first_divergent_gpu_set_valid = gpu_valid;

        if (dims_ok) {
          const int n_expert = static_cast<int>(ne_sz);
          auto sorted_unique_in_range = [&](std::span<const std::int32_t> ids, std::vector<std::int32_t>& sorted_out) {
            sorted_out.assign(ids.begin(), ids.end());
            for (std::int32_t id : sorted_out) {
              if (id < 0 || id >= n_expert) return false;
            }
            std::sort(sorted_out.begin(), sorted_out.end());
            return std::adjacent_find(sorted_out.begin(), sorted_out.end()) == sorted_out.end();
          };
          std::vector<std::int32_t> ref_sorted;
          std::vector<std::int32_t> gpu_sorted;
          if (sorted_unique_in_range(lt.ref_topk, ref_sorted) && sorted_unique_in_range(lt.gpu_topk, gpu_sorted)) {
            std::set_difference(ref_sorted.begin(), ref_sorted.end(), gpu_sorted.begin(), gpu_sorted.end(),
                                std::back_inserter(out.first_divergent_leaving_ids));
            std::set_difference(gpu_sorted.begin(), gpu_sorted.end(), ref_sorted.begin(), ref_sorted.end(),
                                std::back_inserter(out.first_divergent_entering_ids));
            bool ref_scores_finite = true;
            for (std::int32_t id : out.first_divergent_leaving_ids) {
              const float sc = lt.ref_biased_scores[static_cast<std::size_t>(id)];
              if (!std::isfinite(sc)) ref_scores_finite = false;
              out.first_divergent_leaving_ref_scores.push_back(static_cast<double>(sc));
            }
            for (std::int32_t id : out.first_divergent_entering_ids) {
              const float sc = lt.ref_biased_scores[static_cast<std::size_t>(id)];
              if (!std::isfinite(sc)) ref_scores_finite = false;
              out.first_divergent_entering_ref_scores.push_back(static_cast<double>(sc));
            }
            if (ref_scores_finite && !out.first_divergent_leaving_ref_scores.empty() &&
                out.first_divergent_leaving_ref_scores.size() == out.first_divergent_entering_ref_scores.size()) {
              const double max_leaving = *std::max_element(out.first_divergent_leaving_ref_scores.begin(),
                                                           out.first_divergent_leaving_ref_scores.end());
              const double min_entering = *std::min_element(out.first_divergent_entering_ref_scores.begin(),
                                                            out.first_divergent_entering_ref_scores.end());
              out.first_divergent_actual_exchange_ref_gap = max_leaving - min_entering;
            }
          }
        }
      }
    }
  }

  out.all_layers_checked = (want_layers > 0 && out.checked_layer_count == want_layers && layers_order_valid);
  out.route_diverged = (out.divergent_layer_count > 0);
  if (!out.all_layers_checked) {
    out.explanation_status = "unexplained_incomplete_layer_trace";
    out.explained_by_boundary = false;
    return out;
  }
  if (out.valid_ref_layer_count != want_layers || out.valid_gpu_layer_count != want_layers) {
    out.explanation_status = "unexplained_invalid_topk_vs_scores";
    out.explained_by_boundary = false;
    return out;
  }
  if (!out.route_diverged) {
    out.explanation_status = "unexplained_no_route_divergence";
    out.explained_by_boundary = false;
    return out;
  }
  if (!out.first_divergent_ref_set_valid || !out.first_divergent_gpu_set_valid ||
      out.first_divergent_leaving_ids.empty() ||
      out.first_divergent_leaving_ids.size() != out.first_divergent_entering_ids.size()) {
    out.explanation_status = "unexplained_invalid_topk_vs_scores";
    out.explained_by_boundary = false;
    return out;
  }
  if (std::isfinite(out.first_divergent_ref_gap) && out.first_divergent_ref_gap >= 0.0 &&
      out.first_divergent_ref_gap < boundary_margin_max &&
      std::isfinite(out.first_divergent_actual_exchange_ref_gap) &&
      out.first_divergent_actual_exchange_ref_gap >= 0.0 &&
      out.first_divergent_actual_exchange_ref_gap < boundary_margin_max) {
    out.explanation_status = "explained_boundary_exchange";
    out.explained_by_boundary = true;
    return out;
  }
  out.explanation_status = "unexplained_non_boundary_exchange";
  out.explained_by_boundary = false;
  return out;
}

std::string resolve_oracle_trace_manifest_pin(std::string_view live_fixture_gguf_sha256,
                                              std::string_view expected_manifest_sha256) {
  if (!is_valid_sha256_hex(live_fixture_gguf_sha256)) {
    throw std::invalid_argument("live_fixture_gguf_sha256 must be a 64-hex SHA-256 digest");
  }
  if (!expected_manifest_sha256.empty()) {
    if (!is_valid_sha256_hex(expected_manifest_sha256)) {
      throw std::invalid_argument("expected_manifest_sha256 must be a 64-hex SHA-256 digest");
    }
    return std::string(expected_manifest_sha256);
  }
  if (live_fixture_gguf_sha256 == kPinnedGlm5BigGgufSha256) {
    return std::string(kPinnedGlm5BigOracleTraceManifestSha256);
  }
  throw std::invalid_argument(
      "oracle route trace for non-canonical fixture requires explicit expected_manifest_sha256");
}

Glm5OracleRouteTrace load_and_verify_oracle_route_trace(const std::filesystem::path& manifest_path,
                                                        const Glm5Config& cfg,
                                                        std::string_view live_fixture_gguf_sha256,
                                                        std::span<const std::int32_t> tokens,
                                                        std::span<const float> golden_logits,
                                                        std::string_view expected_manifest_sha256) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(manifest_path, ec) || ec) {
    throw std::runtime_error("oracle route trace manifest missing or non-regular: " + manifest_path.string());
  }
  if (!is_valid_sha256_hex(live_fixture_gguf_sha256)) {
    throw std::invalid_argument("live_fixture_gguf_sha256 must be a 64-hex SHA-256 digest");
  }
  if (!is_valid_sha256_hex(expected_manifest_sha256)) {
    throw std::invalid_argument(
        "expected_manifest_sha256 is required and must be a 64-hex SHA-256 digest");
  }
  if (tokens.empty() || cfg.vocab_size <= 0 || cfg.n_layers <= cfg.n_layer_dense_lead || cfg.n_layer_dense_lead < 0 ||
      cfg.n_expert <= 0 || cfg.n_expert_used <= 0 || cfg.n_expert_used > cfg.n_expert) {
    throw std::invalid_argument("invalid Glm5Config or empty tokens for oracle route trace verification");
  }
  if (golden_logits.size() != tokens.size() * static_cast<std::size_t>(cfg.vocab_size)) {
    throw std::invalid_argument("golden_logits size does not match tokens.size() * cfg.vocab_size");
  }

  const std::string live_manifest_sha256 = sha256_to_hex(sha256_file(manifest_path));
  if (live_manifest_sha256 != expected_manifest_sha256) {
    throw std::runtime_error("oracle route trace manifest SHA-256 mismatch: got " + live_manifest_sha256 +
                             ", expected " + std::string(expected_manifest_sha256));
  }

  std::ifstream in(manifest_path);
  if (!in) {
    throw std::runtime_error("cannot open oracle route trace manifest: " + manifest_path.string());
  }
  const nlohmann::json j = nlohmann::json::parse(in);
  if (!j.is_object()) {
    throw std::runtime_error("oracle route trace manifest root must be a JSON object");
  }
  if (j.at("schema").get<std::string>() != "glm5_oracle_route_trace_v1") {
    throw std::runtime_error("unsupported oracle route trace schema");
  }

  Glm5OracleRouteTrace out;
  out.manifest_path = manifest_path;
  out.manifest_sha256 = live_manifest_sha256;
  out.oracle_source = j.at("oracle_source").get<std::string>();
  out.oracle_script_sha256 = j.at("oracle_script_sha256").get<std::string>();
  out.fixture_generator_sha256 = j.at("fixture_generator_sha256").get<std::string>();
  out.fixture_name = j.at("fixture_name").get<std::string>();
  out.fixture_seed = j.at("fixture_seed").get<int>();
  out.fixture_gguf_sha256 = j.at("fixture_gguf_sha256").get<std::string>();
  out.golden_logits_sha256 = j.at("golden_logits_sha256").get<std::string>();
  out.tokens_sha256 = j.at("tokens_sha256").get<std::string>();
  out.oracle_logits_sha256 = j.at("oracle_logits_sha256").get<std::string>();
  out.n_tokens = j.at("n_tokens").get<int>();
  out.vocab_size = j.at("vocab_size").get<int>();
  out.n_layers = j.at("n_layers").get<int>();
  out.n_layer_dense_lead = j.at("n_layer_dense_lead").get<int>();
  out.n_moe_layers = j.at("n_moe_layers").get<int>();
  out.n_expert = j.at("n_expert").get<int>();
  out.n_expert_used = j.at("n_expert_used").get<int>();
  out.oracle_vs_golden_top1_matches = j.at("oracle_vs_golden_top1_matches").get<int>();
  out.oracle_vs_golden_max_abs = j.at("oracle_vs_golden_max_abs").get<double>();
  out.oracle_vs_golden_kl_p99 = j.at("oracle_vs_golden_kl_p99").get<double>();

  if (!is_valid_sha256_hex(out.oracle_script_sha256) || !is_valid_sha256_hex(out.fixture_generator_sha256) ||
      !is_valid_sha256_hex(out.fixture_gguf_sha256) || !is_valid_sha256_hex(out.golden_logits_sha256) ||
      !is_valid_sha256_hex(out.tokens_sha256) || !is_valid_sha256_hex(out.oracle_logits_sha256)) {
    throw std::runtime_error("oracle route trace manifest contains malformed SHA-256 digest");
  }

  const int expected_moe_layers = cfg.n_layers - cfg.n_layer_dense_lead;
  if (out.n_tokens != static_cast<int>(tokens.size()) || out.vocab_size != cfg.vocab_size ||
      out.n_layers != cfg.n_layers || out.n_layer_dense_lead != cfg.n_layer_dense_lead ||
      out.n_moe_layers != expected_moe_layers || out.n_expert != cfg.n_expert ||
      out.n_expert_used != cfg.n_expert_used) {
    throw std::runtime_error("oracle route trace geometry does not match model config / token count");
  }
  if (out.oracle_vs_golden_top1_matches != out.n_tokens) {
    throw std::runtime_error("oracle route trace manifest does not attest full top-1 match with golden");
  }
  if (out.fixture_gguf_sha256 != live_fixture_gguf_sha256) {
    throw std::runtime_error("oracle route trace fixture GGUF SHA-256 mismatch: trace=" + out.fixture_gguf_sha256 +
                             ", live=" + std::string(live_fixture_gguf_sha256));
  }

  const std::string live_tokens_sha256 =
      sha256_to_hex(sha256_bytes(tokens.data(), tokens.size() * sizeof(std::int32_t)));
  if (out.tokens_sha256 != live_tokens_sha256) {
    throw std::runtime_error("oracle route trace input tokens SHA-256 mismatch: trace=" + out.tokens_sha256 +
                             ", live=" + live_tokens_sha256);
  }
  const std::string live_golden_sha256 =
      sha256_to_hex(sha256_bytes(golden_logits.data(), golden_logits.size() * sizeof(float)));
  if (out.golden_logits_sha256 != live_golden_sha256) {
    throw std::runtime_error("oracle route trace golden logits SHA-256 mismatch: trace=" + out.golden_logits_sha256 +
                             ", live=" + live_golden_sha256);
  }

  const auto& files = j.at("files");
  const std::filesystem::path base_dir = manifest_path.parent_path();

  auto verify_file_entry = [&](const char* key, std::size_t expected_elems, std::string& digest_out) {
    const auto& entry = files.at(key);
    const std::string rel_path = entry.at("path").get<std::string>();
    const std::size_t elems = entry.at("elems").get<std::size_t>();
    const std::uintmax_t bytes = entry.at("bytes").get<std::uintmax_t>();
    const std::string want_sha = entry.at("sha256").get<std::string>();
    if (!is_valid_sha256_hex(want_sha) || elems != expected_elems || bytes != expected_elems * 4) {
      throw std::runtime_error(std::string("invalid manifest file descriptor for ") + key);
    }
    const std::filesystem::path full = resolve_safe_relative_file(base_dir, rel_path);
    std::error_code f_ec;
    if (std::filesystem::file_size(full, f_ec) != bytes || f_ec) {
      throw std::runtime_error(std::string("oracle route trace byte size mismatch for ") + key);
    }
    const std::string live_sha = sha256_to_hex(sha256_file(full));
    if (live_sha != want_sha) {
      throw std::runtime_error(std::string("oracle route trace file SHA-256 mismatch for ") + key + ": live=" +
                               live_sha + ", manifest=" + want_sha);
    }
    digest_out = live_sha;
    return full;
  };

  const std::size_t n_tok_sz = static_cast<std::size_t>(out.n_tokens);
  const std::size_t n_moe_sz = static_cast<std::size_t>(out.n_moe_layers);
  const std::size_t topk_elems = n_moe_sz * n_tok_sz * static_cast<std::size_t>(out.n_expert_used);
  const std::size_t probs_elems = n_moe_sz * n_tok_sz * static_cast<std::size_t>(out.n_expert);

  const std::filesystem::path argmax_path = verify_file_entry("oracle_argmax_i32", n_tok_sz, out.oracle_argmax_sha256);
  const std::filesystem::path topk_path = verify_file_entry("oracle_topk_i32", topk_elems, out.oracle_topk_sha256);
  const std::filesystem::path probs_path =
      verify_file_entry("oracle_probs_biased_f32", probs_elems, out.oracle_probs_biased_sha256);

  out.oracle_argmax = read_i32_file_strict(argmax_path, n_tok_sz);
  out.oracle_topk = read_i32_file_strict(topk_path, topk_elems);
  out.oracle_probs_biased = read_f32_file_strict(probs_path, probs_elems);

  for (int t = 0; t < out.n_tokens; ++t) {
    const float* row = golden_logits.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(out.vocab_size);
    std::int32_t golden_am = 0;
    if (!std::isfinite(row[0])) {
      throw std::runtime_error("non-finite golden logit during oracle route trace verification");
    }
    for (int v = 1; v < out.vocab_size; ++v) {
      if (!std::isfinite(row[v])) {
        throw std::runtime_error("non-finite golden logit during oracle route trace verification");
      }
      if (row[v] > row[golden_am]) golden_am = v;
    }
    if (out.oracle_argmax[static_cast<std::size_t>(t)] != golden_am) {
      throw std::runtime_error("oracle_argmax disagrees with golden_logits at pos=" + std::to_string(t) +
                               " (oracle=" + std::to_string(out.oracle_argmax[static_cast<std::size_t>(t)]) +
                               ", golden=" + std::to_string(golden_am) + ")");
    }
  }

  std::size_t valid_rows = 0;
  for (int l = 0; l < out.n_moe_layers; ++l) {
    for (int t = 0; t < out.n_tokens; ++t) {
      if (!moe_topk_valid_for_scores(out.topk_row(l, t), out.probs_biased_row(l, t), out.n_expert,
                                     out.n_expert_used)) {
        throw std::runtime_error("oracle route trace topk violates its own biased scores at layer=" +
                                 std::to_string(out.n_layer_dense_lead + l) + " pos=" + std::to_string(t));
      }
      ++valid_rows;
    }
  }
  out.verified_rows = valid_rows;
  return out;
}

Glm5MismatchQualificationRecord qualify_suite3_mismatch(
    const Glm5Config& cfg, const Glm5Top1Mismatch& mm, const Glm5OracleRouteTrace& oracle_trace,
    const Glm5ForwardTrace& gpu_trace, int prefix_len, const Glm5ForwardTrace* cpp_trace,
    std::int32_t cpp_ref_argmax, double boundary_margin_max,
    std::span<const float> gpu_logits_row, std::span<const float> cpp_logits_row, double max_cpp_logit_kl) {
  const int expected_moe_layers = cfg.n_layers - cfg.n_layer_dense_lead;
  if (expected_moe_layers <= 0 || prefix_len <= 0 || mm.pos < 0 || mm.pos >= prefix_len ||
      mm.pos >= oracle_trace.n_tokens) {
    throw std::invalid_argument("qualify_suite3_mismatch: invalid pos/prefix/config geometry");
  }
  if (oracle_trace.n_moe_layers != expected_moe_layers || oracle_trace.n_expert != cfg.n_expert ||
      oracle_trace.n_expert_used != cfg.n_expert_used) {
    throw std::invalid_argument("qualify_suite3_mismatch: oracle_trace geometry does not match cfg");
  }
  if (gpu_logits_row.empty() != cpp_logits_row.empty()) {
    throw std::invalid_argument("qualify_suite3_mismatch: gpu_logits_row and cpp_logits_row must both be provided or empty");
  }
  if (!gpu_logits_row.empty()) {
    if (gpu_logits_row.size() != static_cast<std::size_t>(cfg.vocab_size) ||
        cpp_logits_row.size() != static_cast<std::size_t>(cfg.vocab_size)) {
      throw std::invalid_argument("qualify_suite3_mismatch: logit row size must equal cfg.vocab_size");
    }
    if (!std::isfinite(max_cpp_logit_kl) || max_cpp_logit_kl <= 0.0) {
      throw std::invalid_argument("qualify_suite3_mismatch: max_cpp_logit_kl must be finite and positive");
    }
  }

  Glm5MismatchQualificationRecord rec;
  rec.pos = mm.pos;
  rec.got_argmax = mm.got_argmax;
  rec.want_argmax = mm.want_argmax;
  rec.oracle_argmax = oracle_trace.oracle_argmax.at(static_cast<std::size_t>(mm.pos));
  rec.oracle_matches_golden_argmax = (rec.oracle_argmax == mm.want_argmax);
  rec.has_cpp_trace = (cpp_trace != nullptr);
  rec.cpp_ref_argmax = cpp_ref_argmax;
  rec.gpu_matches_cpp_ref_argmax = (cpp_trace != nullptr && cpp_ref_argmax == mm.got_argmax);
  rec.want_top1_margin = mm.want_top1_margin;
  rec.got_margin = mm.got_margin;
  rec.kl = mm.kl;
  rec.trace_complete = true;

  const std::size_t exp_topk_elems =
      static_cast<std::size_t>(prefix_len) * static_cast<std::size_t>(cfg.n_expert_used);
  const std::size_t exp_prob_elems = static_cast<std::size_t>(prefix_len) * static_cast<std::size_t>(cfg.n_expert);
  const std::size_t topk_off = static_cast<std::size_t>(mm.pos) * static_cast<std::size_t>(cfg.n_expert_used);
  const std::size_t prob_off = static_cast<std::size_t>(mm.pos) * static_cast<std::size_t>(cfg.n_expert);

  std::vector<Glm5RouteLayerTrace> oracle_vs_gpu_traces;
  std::vector<Glm5RouteLayerTrace> cpp_vs_gpu_traces;
  oracle_vs_gpu_traces.reserve(static_cast<std::size_t>(expected_moe_layers));
  if (cpp_trace != nullptr) cpp_vs_gpu_traces.reserve(static_cast<std::size_t>(expected_moe_layers));
  rec.layers.reserve(static_cast<std::size_t>(expected_moe_layers));

  bool cpp_complete = (cpp_trace != nullptr);
  double max_cpp_score_diff = 0.0;

  for (int il = cfg.n_layer_dense_lead; il < cfg.n_layers; ++il) {
    const int moe_idx = il - cfg.n_layer_dense_lead;
    const std::string topk_key = "ffn_moe_topk-" + std::to_string(il);
    const std::string prob_key = "ffn_moe_probs_biased-" + std::to_string(il);

    const auto gpu_tk_it = gpu_trace.int_seams.find(topk_key);
    const auto gpu_pr_it = gpu_trace.seams.find(prob_key);
    if (gpu_tk_it == gpu_trace.int_seams.end() || gpu_pr_it == gpu_trace.seams.end() ||
        gpu_tk_it->second.size() != exp_topk_elems || gpu_pr_it->second.size() != exp_prob_elems) {
      rec.trace_complete = false;
      continue;
    }

    const auto ora_tk = oracle_trace.topk_row(moe_idx, mm.pos);
    const auto ora_sc = oracle_trace.probs_biased_row(moe_idx, mm.pos);

    Glm5RouteLayerTrace lt;
    lt.layer = il;
    lt.ref_topk.assign(ora_tk.begin(), ora_tk.end());
    lt.ref_biased_scores.assign(ora_sc.begin(), ora_sc.end());
    lt.gpu_topk.assign(gpu_tk_it->second.begin() + static_cast<std::ptrdiff_t>(topk_off),
                       gpu_tk_it->second.begin() + static_cast<std::ptrdiff_t>(topk_off + cfg.n_expert_used));
    lt.gpu_biased_scores.assign(gpu_pr_it->second.begin() + static_cast<std::ptrdiff_t>(prob_off),
                                gpu_pr_it->second.begin() + static_cast<std::ptrdiff_t>(prob_off + cfg.n_expert));
    const bool ora_valid =
        moe_topk_valid_for_scores(lt.ref_topk, lt.ref_biased_scores, cfg.n_expert, cfg.n_expert_used);
    const bool gpu_valid =
        moe_topk_valid_for_scores(lt.gpu_topk, lt.gpu_biased_scores, cfg.n_expert, cfg.n_expert_used);
    lt.expert_sets_equal =
        (ora_valid && gpu_valid) ? moe_expert_sets_equal(lt.gpu_topk, lt.ref_topk, cfg.n_expert, cfg.n_expert_used)
                                 : false;
    lt.ref_boundary_gap = min_router_boundary_gap(lt.ref_biased_scores, cfg.n_expert, cfg.n_expert_used);
    lt.gpu_boundary_gap = min_router_boundary_gap(lt.gpu_biased_scores, cfg.n_expert, cfg.n_expert_used);

    Glm5MismatchLayerRecord lr;
    lr.layer = il;
    lr.oracle_vs_gpu_sets_equal = lt.expert_sets_equal;
    lr.oracle_boundary_gap = lt.ref_boundary_gap;
    lr.gpu_boundary_gap = lt.gpu_boundary_gap;
    lr.oracle_topk = lt.ref_topk;
    lr.gpu_topk = lt.gpu_topk;
    lr.oracle_biased_scores = lt.ref_biased_scores;
    lr.gpu_biased_scores = lt.gpu_biased_scores;

    if (cpp_trace != nullptr) {
      const auto cpp_tk_it = cpp_trace->int_seams.find(topk_key);
      const auto cpp_pr_it = cpp_trace->seams.find(prob_key);
      if (cpp_tk_it == cpp_trace->int_seams.end() || cpp_pr_it == cpp_trace->seams.end() ||
          cpp_tk_it->second.size() != exp_topk_elems || cpp_pr_it->second.size() != exp_prob_elems) {
        cpp_complete = false;
      } else {
        lr.has_cpp_trace = true;
        lr.cpp_topk.assign(cpp_tk_it->second.begin() + static_cast<std::ptrdiff_t>(topk_off),
                           cpp_tk_it->second.begin() + static_cast<std::ptrdiff_t>(topk_off + cfg.n_expert_used));
        lr.cpp_biased_scores.assign(cpp_pr_it->second.begin() + static_cast<std::ptrdiff_t>(prob_off),
                                    cpp_pr_it->second.begin() + static_cast<std::ptrdiff_t>(prob_off + cfg.n_expert));
        const bool cpp_valid =
            moe_topk_valid_for_scores(lr.cpp_topk, lr.cpp_biased_scores, cfg.n_expert, cfg.n_expert_used);
        lr.cpp_boundary_gap = min_router_boundary_gap(lr.cpp_biased_scores, cfg.n_expert, cfg.n_expert_used);
        lr.gpu_vs_cpp_max_score_abs_diff = compute_max_abs_diff(lr.gpu_biased_scores, lr.cpp_biased_scores);
        lr.gpu_vs_cpp_sets_equal =
            (gpu_valid && cpp_valid) ? moe_expert_sets_equal(lr.gpu_topk, lr.cpp_topk, cfg.n_expert, cfg.n_expert_used)
                                     : false;
        if (lr.gpu_vs_cpp_sets_equal) ++rec.gpu_vs_cpp_equal_layer_count;
        max_cpp_score_diff = std::max(max_cpp_score_diff, lr.gpu_vs_cpp_max_score_abs_diff);

        Glm5RouteLayerTrace ct;
        ct.layer = il;
        ct.expert_sets_equal = lr.gpu_vs_cpp_sets_equal;
        ct.ref_boundary_gap = lr.cpp_boundary_gap;
        ct.gpu_boundary_gap = lr.gpu_boundary_gap;
        ct.ref_topk = lr.cpp_topk;
        ct.gpu_topk = lr.gpu_topk;
        ct.ref_biased_scores = lr.cpp_biased_scores;
        ct.gpu_biased_scores = lr.gpu_biased_scores;
        cpp_vs_gpu_traces.push_back(std::move(ct));
      }
    }

    oracle_vs_gpu_traces.push_back(std::move(lt));
    rec.layers.push_back(std::move(lr));
  }

  rec.oracle_audit =
      audit_moe_route_divergence(mm.pos, oracle_vs_gpu_traces, boundary_margin_max, expected_moe_layers);
  if (cpp_trace != nullptr) {
    rec.gpu_vs_cpp_audit =
        audit_moe_route_divergence(mm.pos, cpp_vs_gpu_traces, boundary_margin_max, expected_moe_layers);
    rec.gpu_vs_cpp_max_score_abs_diff =
        cpp_complete ? max_cpp_score_diff : std::numeric_limits<double>::infinity();
  }

  if (cpp_trace == nullptr) {
    rec.output_causality_verified = false;
    rec.output_causality_status = "unverified_missing_routed_reference";
  } else if (!cpp_complete || !rec.gpu_vs_cpp_audit.all_layers_checked ||
             rec.gpu_vs_cpp_audit.valid_ref_layer_count != expected_moe_layers ||
             rec.gpu_vs_cpp_audit.valid_gpu_layer_count != expected_moe_layers) {
    rec.output_causality_verified = false;
    rec.output_causality_status = "unverified_incomplete_or_invalid_cpp_trace";
  } else if (rec.gpu_vs_cpp_audit.divergent_layer_count != 0 ||
             rec.gpu_vs_cpp_equal_layer_count != expected_moe_layers) {
    rec.output_causality_verified = false;
    rec.output_causality_status = "unverified_gpu_routes_diverge_from_cpp_reference";
  } else {
    bool logits_ok = true;
    if (!gpu_logits_row.empty()) {
      rec.gpu_vs_cpp_logits_checked = true;
      const auto lp = compute_logit_parity(gpu_logits_row, cpp_logits_row, 1, cfg.vocab_size);
      rec.gpu_vs_cpp_logit_max_abs = lp.max_abs_diff;
      rec.gpu_vs_cpp_logit_kl = lp.kl_max;
      std::int32_t gpu_row_am = -1;
      std::int32_t cpp_row_am = -1;
      if (lp.non_finite_count == 0) {
        gpu_row_am = 0;
        cpp_row_am = 0;
        for (int v = 1; v < cfg.vocab_size; ++v) {
          if (gpu_logits_row[static_cast<std::size_t>(v)] > gpu_logits_row[static_cast<std::size_t>(gpu_row_am)]) {
            gpu_row_am = v;
          }
          if (cpp_logits_row[static_cast<std::size_t>(v)] > cpp_logits_row[static_cast<std::size_t>(cpp_row_am)]) {
            cpp_row_am = v;
          }
        }
      }
      logits_ok = (lp.non_finite_count == 0 && lp.top1_matches == 1 && gpu_row_am == mm.got_argmax &&
                   cpp_row_am == cpp_ref_argmax && std::isfinite(lp.kl_max) && lp.kl_max < max_cpp_logit_kl);
    }
    if (!rec.gpu_matches_cpp_ref_argmax || !logits_ok) {
      rec.output_causality_verified = false;
      rec.output_causality_status = "unexplained_output_diverges_from_route_matched_cpp_reference";
    } else {
      rec.output_causality_verified = true;
      rec.output_causality_status = "verified_by_route_matched_cpp_reference";
    }
  }

  rec.qualified = (rec.trace_complete && rec.oracle_matches_golden_argmax && rec.oracle_audit.all_layers_checked &&
                   rec.oracle_audit.explained_by_boundary && rec.output_causality_verified);
  if (rec.qualified) {
    rec.qualification_reason = "ok";
  } else if (!rec.trace_complete || !rec.oracle_audit.all_layers_checked) {
    rec.qualification_reason = rec.oracle_audit.explanation_status;
  } else if (!rec.oracle_matches_golden_argmax) {
    rec.qualification_reason = "unexplained_oracle_argmax_mismatch";
  } else if (!rec.oracle_audit.explained_by_boundary) {
    rec.qualification_reason = rec.oracle_audit.explanation_status;
  } else {
    rec.qualification_reason = rec.output_causality_status;
  }
  return rec;
}

nlohmann::ordered_json oracle_route_trace_json(const Glm5OracleRouteTrace& t) {
  return nlohmann::ordered_json{
      {"verified", true},
      {"manifest_path", t.manifest_path.string()},
      {"manifest_sha256", t.manifest_sha256},
      {"oracle_source", t.oracle_source},
      {"oracle_script_sha256", t.oracle_script_sha256},
      {"fixture_generator_sha256", t.fixture_generator_sha256},
      {"fixture_name", t.fixture_name},
      {"fixture_seed", t.fixture_seed},
      {"fixture_gguf_sha256", t.fixture_gguf_sha256},
      {"golden_logits_sha256", t.golden_logits_sha256},
      {"tokens_sha256", t.tokens_sha256},
      {"oracle_logits_sha256", t.oracle_logits_sha256},
      {"oracle_argmax_sha256", t.oracle_argmax_sha256},
      {"oracle_topk_sha256", t.oracle_topk_sha256},
      {"oracle_probs_biased_sha256", t.oracle_probs_biased_sha256},
      {"n_tokens", t.n_tokens},
      {"vocab_size", t.vocab_size},
      {"n_layers", t.n_layers},
      {"n_layer_dense_lead", t.n_layer_dense_lead},
      {"n_moe_layers", t.n_moe_layers},
      {"n_expert", t.n_expert},
      {"n_expert_used", t.n_expert_used},
      {"oracle_vs_golden_top1_matches", t.oracle_vs_golden_top1_matches},
      {"oracle_vs_golden_max_abs", t.oracle_vs_golden_max_abs},
      {"oracle_vs_golden_kl_p99", t.oracle_vs_golden_kl_p99},
      {"verified_rows", t.verified_rows},
  };
}

nlohmann::ordered_json mismatch_qualification_json(const Glm5MismatchQualificationRecord& rec) {
  nlohmann::ordered_json doc = {
      {"pos", rec.pos},
      {"got_argmax", rec.got_argmax},
      {"want_argmax", rec.want_argmax},
      {"oracle_argmax", rec.oracle_argmax},
      {"oracle_matches_golden_argmax", rec.oracle_matches_golden_argmax},
      {"cpp_ref_argmax", rec.has_cpp_trace ? nlohmann::ordered_json(rec.cpp_ref_argmax) : nlohmann::ordered_json(nullptr)},
      {"gpu_matches_cpp_ref_argmax", rec.gpu_matches_cpp_ref_argmax},
      {"want_top1_margin", json_f64_or_null(rec.want_top1_margin)},
      {"got_margin", json_f64_or_null(rec.got_margin)},
      {"kl", json_f64_or_null(rec.kl)},
      {"comparator_source", "hash_bound_oracle_route_trace"},
      {"trace_complete", rec.trace_complete},
      {"qualified", rec.qualified},
      {"output_causality_verified", rec.output_causality_verified},
      {"output_causality_status", rec.output_causality_status},
      {"qualification_reason", rec.qualification_reason},
  };
  doc.update(route_audit_summary_fields(rec.oracle_audit));

  nlohmann::ordered_json cpp_agreement = {
      {"checked", rec.has_cpp_trace},
      {"expected_layer_count", rec.has_cpp_trace ? rec.gpu_vs_cpp_audit.expected_layer_count : 0},
      {"checked_layer_count", rec.has_cpp_trace ? rec.gpu_vs_cpp_audit.checked_layer_count : 0},
      {"all_layers_checked", rec.has_cpp_trace && rec.gpu_vs_cpp_audit.all_layers_checked},
      {"equal_layer_count", rec.gpu_vs_cpp_equal_layer_count},
      {"divergent_layer_count", rec.has_cpp_trace ? rec.gpu_vs_cpp_audit.divergent_layer_count : 0},
      {"valid_cpp_layer_count", rec.has_cpp_trace ? rec.gpu_vs_cpp_audit.valid_ref_layer_count : 0},
      {"valid_gpu_layer_count", rec.has_cpp_trace ? rec.gpu_vs_cpp_audit.valid_gpu_layer_count : 0},
      {"max_score_abs_diff", rec.has_cpp_trace ? json_f64_or_null(rec.gpu_vs_cpp_max_score_abs_diff)
                                               : nlohmann::ordered_json(nullptr)},
      {"logits_checked", rec.gpu_vs_cpp_logits_checked},
      {"logit_max_abs", rec.gpu_vs_cpp_logits_checked ? json_f64_or_null(rec.gpu_vs_cpp_logit_max_abs)
                                                      : nlohmann::ordered_json(nullptr)},
      {"logit_kl", rec.gpu_vs_cpp_logits_checked ? json_f64_or_null(rec.gpu_vs_cpp_logit_kl)
                                                 : nlohmann::ordered_json(nullptr)},
  };
  doc["gpu_vs_cpp_agreement"] = std::move(cpp_agreement);

  nlohmann::ordered_json layers_json = nlohmann::ordered_json::array();
  for (const auto& lr : rec.layers) {
    nlohmann::ordered_json row = {
        {"layer", lr.layer},
        {"oracle_vs_gpu_sets_equal", lr.oracle_vs_gpu_sets_equal},
        {"oracle_boundary_gap", json_f64_or_null(lr.oracle_boundary_gap)},
        {"gpu_boundary_gap", json_f64_or_null(lr.gpu_boundary_gap)},
        {"oracle_topk", lr.oracle_topk},
        {"gpu_topk", lr.gpu_topk},
        {"oracle_biased_scores", lr.oracle_biased_scores},
        {"gpu_biased_scores", lr.gpu_biased_scores},
    };
    if (lr.has_cpp_trace) {
      row["gpu_vs_cpp_sets_equal"] = lr.gpu_vs_cpp_sets_equal;
      row["cpp_boundary_gap"] = json_f64_or_null(lr.cpp_boundary_gap);
      row["gpu_vs_cpp_max_score_abs_diff"] = json_f64_or_null(lr.gpu_vs_cpp_max_score_abs_diff);
      row["cpp_topk"] = lr.cpp_topk;
      row["cpp_biased_scores"] = lr.cpp_biased_scores;
    }
    layers_json.push_back(std::move(row));
  }
  doc["layers"] = std::move(layers_json);
  return doc;
}

bool evaluate_gate1_logit_parity(const Glm5LogitParityMetrics& m, double kl_p99_max, double top1_min) noexcept {
  if (m.n_tokens <= 0 || m.vocab_size <= 0) return false;
  if (m.non_finite_count != 0) return false;
  if (!std::isfinite(m.kl_p99) || m.kl_p99 >= kl_p99_max) return false;
  if (!std::isfinite(m.top1_agreement) || m.top1_agreement < top1_min) return false;
  return true;
}

Glm5Gate1QualificationSummary evaluate_gate1_qualification(const Glm5SuiteRunState& suite1_units,
                                                           const Glm5SuiteRunState& suite2_synth,
                                                           const Glm5SuiteRunState& suite3_big, int total_failures,
                                                           int stop_signal) {
  Glm5Gate1QualificationSummary out;
  out.all_three_suites_ran = suite1_units.ran && !suite1_units.skipped && suite2_synth.ran && !suite2_synth.skipped &&
                             suite3_big.ran && !suite3_big.skipped;

  if (stop_signal != 0) {
    out.reason = "interrupted by stop signal";
    return out;
  }
  if (!out.all_three_suites_ran) {
    out.reason = "incomplete qualification: all three suites (units, glm5-synth, glm5-big) are required";
    return out;
  }
  if (!suite1_units.passed || !suite2_synth.passed || !suite3_big.passed) {
    out.reason = "one or more suites failed";
    return out;
  }
  if (total_failures != 0) {
    out.reason = "nonzero check failures (" + std::to_string(total_failures) + ")";
    return out;
  }
  out.qualified = true;
  out.reason = "ok";
  return out;
}

bool write_json_atomic(const std::filesystem::path& target, const nlohmann::ordered_json& doc) {
  if (target.empty()) return false;
  const std::filesystem::path parent = target.parent_path();
  if (!parent.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
    if (ec) return false;
  }
  const std::string payload = doc.dump(2) + "\n";
  const std::filesystem::path tmp =
      target.string() + ".tmp." + std::to_string(static_cast<long>(::getpid()));
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;

  std::size_t off = 0;
  while (off < payload.size()) {
    const ssize_t w = ::write(fd, payload.data() + off, payload.size() - off);
    if (w < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      std::error_code ec;
      std::filesystem::remove(tmp, ec);
      return false;
    }
    off += static_cast<std::size_t>(w);
  }
  if (::fsync(fd) != 0) {
    ::close(fd);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    return false;
  }
  if (::close(fd) != 0) {
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp, target, ec);
  if (ec) {
    std::error_code rm_ec;
    std::filesystem::remove(tmp, rm_ec);
    return false;
  }
  return true;
}

}  // namespace ingine::glm5
