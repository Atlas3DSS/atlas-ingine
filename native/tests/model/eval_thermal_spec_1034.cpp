// #1034 Thermal-Sparse Speculative Drafting — Unit, Scorer, Cache-Isolation & CUDA Parity/Performance Gate.
// Covers:
//   --mode scorer-unit  : CPU unit checks for non-finite rejection, equal-length checks, zero-arm gate, separate reports
//   --mode unit         : scorer-unit + CPU-reference exactness for thermal_select_pages + sparse attention parity
//   --mode cache-aba    : GPU BatchGenerator A/B/A reused-slot exact & partial prefix-hit heat + selected-pages check
//   --mode hook-a-b1    : B=1 Stock Target vs Stock DSpark vs Thermal-Sparse DSpark across contexts
//   --mode hook-a-batch : B>1 Stock Target vs Stock BatchDrafter vs Thermal-Sparse BatchDrafter
//   --mode hook-b       : B=1 Stock Target vs Stock DFlash2 vs Thermal-Sparse DFlash2 (post|compact|window)
#include "core/act.h"
#include "core/arena.h"
#include "core/device.h"
#include "ingine/generator.h"
#include "kernels/draft/batch_draft.h"
#include "kernels/draft/draft.h"
#include "text/chat.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::model {
bool copy_batch_slot_thermal_heat_for_test(const Generator& gen, int slot, std::vector<float>& out);
bool copy_batch_last_selected_pages_for_test(const Generator& gen, int lane_idx, std::vector<std::int32_t>& out);
}  // namespace ingine::model

using namespace ingine;
using namespace ingine::model;
namespace kd = ingine::kernels::draft;

namespace {

std::vector<int> parse_csv_ints(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stoi(item));
  }
  return out;
}

std::vector<std::string> parse_csv_strs(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

struct FiniteDiffResult {
  bool ok = false;
  bool same_length = false;
  std::size_t nonfinite_count = 0;
  std::size_t first_nonfinite_idx = 0;
  float max_abs_diff = 0.0f;
};

FiniteDiffResult checked_max_abs_diff(const std::vector<float>& got, const std::vector<float>& ref, float tol) {
  FiniteDiffResult r;
  r.same_length = (got.size() == ref.size());
  if (!r.same_length || got.empty()) return r;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
      if (r.nonfinite_count == 0) r.first_nonfinite_idx = i;
      ++r.nonfinite_count;
      continue;
    }
    const float d = std::fabs(got[i] - ref[i]);
    if (!std::isfinite(d)) {
      if (r.nonfinite_count == 0) r.first_nonfinite_idx = i;
      ++r.nonfinite_count;
      continue;
    }
    if (d > r.max_abs_diff) r.max_abs_diff = d;
  }
  r.ok = (r.nonfinite_count == 0 && std::isfinite(r.max_abs_diff) && r.max_abs_diff <= tol);
  return r;
}

FiniteDiffResult checked_max_abs_diff_act(const std::vector<ActT>& got, const std::vector<ActT>& ref, float tol) {
  std::vector<float> fg(got.size()), fr(ref.size());
  for (std::size_t i = 0; i < got.size(); ++i) fg[i] = act::host_to_float(got[i]);
  for (std::size_t i = 0; i < ref.size(); ++i) fr[i] = act::host_to_float(ref[i]);
  return checked_max_abs_diff(fg, fr, tol);
}

struct TokenMatchReport {
  bool compared = false;
  int matched = 0;
  int got_len = 0;
  int ref_len = 0;
  int first_diff = -1;
  bool exact = false;

  nlohmann::json to_json() const {
    return {
        {"compared", compared},
        {"matched", matched},
        {"got_len", got_len},
        {"ref_len", ref_len},
        {"first_diff", first_diff},
        {"exact", exact},
    };
  }
};

TokenMatchReport compare_token_vectors(const std::vector<std::int32_t>& got, const std::vector<std::int32_t>& ref) {
  TokenMatchReport r;
  r.compared = true;
  r.got_len = int(got.size());
  r.ref_len = int(ref.size());
  const std::size_t lim = std::min(got.size(), ref.size());
  for (std::size_t i = 0; i < lim; ++i) {
    if (got[i] == ref[i]) {
      ++r.matched;
    } else if (r.first_diff < 0) {
      r.first_diff = int(i);
    }
  }
  if (r.first_diff < 0 && got.size() != ref.size()) {
    r.first_diff = int(lim);
  }
  r.exact = (!got.empty() && got.size() == ref.size() && r.matched == int(got.size()));
  return r;
}

struct BatchMatchReport {
  bool compared = false;
  int exact_slots = 0;
  int total_slots = 0;
  int exact_tokens = 0;
  int total_tokens = 0;
  bool exact = false;
  std::vector<TokenMatchReport> per_slot;

  nlohmann::json to_json() const {
    nlohmann::json slots = nlohmann::json::array();
    for (const auto& s : per_slot) slots.push_back(s.to_json());
    return {
        {"compared", compared},
        {"exact_slots", exact_slots},
        {"total_slots", total_slots},
        {"exact_tokens", exact_tokens},
        {"total_tokens", total_tokens},
        {"exact", exact},
        {"per_slot", slots},
    };
  }
};

BatchMatchReport compare_batch_slot_vectors(const std::vector<std::vector<std::int32_t>>& got,
                                            const std::vector<std::vector<std::int32_t>>& ref) {
  BatchMatchReport r;
  r.compared = true;
  r.total_slots = int(std::max(got.size(), ref.size()));
  const std::size_t lim = std::min(got.size(), ref.size());
  r.per_slot.reserve(std::size_t(r.total_slots));
  for (std::size_t b = 0; b < lim; ++b) {
    const TokenMatchReport sr = compare_token_vectors(got[b], ref[b]);
    r.exact_tokens += sr.matched;
    r.total_tokens += std::max(sr.got_len, sr.ref_len);
    if (sr.exact) ++r.exact_slots;
    r.per_slot.push_back(sr);
  }
  for (std::size_t b = lim; b < got.size(); ++b) {
    TokenMatchReport sr;
    sr.compared = true;
    sr.got_len = int(got[b].size());
    sr.ref_len = 0;
    sr.first_diff = 0;
    sr.exact = false;
    r.total_tokens += sr.got_len;
    r.per_slot.push_back(sr);
  }
  for (std::size_t b = lim; b < ref.size(); ++b) {
    TokenMatchReport sr;
    sr.compared = true;
    sr.got_len = 0;
    sr.ref_len = int(ref[b].size());
    sr.first_diff = 0;
    sr.exact = false;
    r.total_tokens += sr.ref_len;
    r.per_slot.push_back(sr);
  }
  r.exact = (!got.empty() && got.size() == ref.size() && r.exact_slots == int(got.size()) && r.total_tokens > 0);
  return r;
}

struct ParitySummary {
  int completed_stock_vs_target = 0;
  int passed_stock_vs_target = 0;
  int completed_thermal_vs_target = 0;
  int passed_thermal_vs_target = 0;
  int completed_thermal_vs_stock = 0;
  int passed_thermal_vs_stock = 0;

  void record_stock_vs_target(bool exact) {
    ++completed_stock_vs_target;
    if (exact) ++passed_stock_vs_target;
  }
  void record_thermal(bool vs_target_exact, bool vs_stock_exact) {
    ++completed_thermal_vs_target;
    if (vs_target_exact) ++passed_thermal_vs_target;
    ++completed_thermal_vs_stock;
    if (vs_stock_exact) ++passed_thermal_vs_stock;
  }
  bool stock_vs_target_ok() const {
    return completed_stock_vs_target > 0 && passed_stock_vs_target == completed_stock_vs_target;
  }
  bool thermal_vs_target_ok() const {
    return completed_thermal_vs_target > 0 && passed_thermal_vs_target == completed_thermal_vs_target;
  }
  bool thermal_vs_stock_ok() const {
    return completed_thermal_vs_stock > 0 && passed_thermal_vs_stock == completed_thermal_vs_stock;
  }
  bool all_ok() const { return stock_vs_target_ok() && thermal_vs_target_ok() && thermal_vs_stock_ok(); }

  nlohmann::json to_json() const {
    return {
        {"stock_vs_target",
         {{"completed", completed_stock_vs_target},
          {"passed", passed_stock_vs_target},
          {"all_exact", stock_vs_target_ok()}}},
        {"thermal_vs_target",
         {{"completed", completed_thermal_vs_target},
          {"passed", passed_thermal_vs_target},
          {"all_exact", thermal_vs_target_ok()}}},
        {"thermal_vs_stock",
         {{"completed", completed_thermal_vs_stock},
          {"passed", passed_thermal_vs_stock},
          {"all_exact", thermal_vs_stock_ok()}}},
        {"all_exact", all_ok()},
    };
  }
};

nlohmann::json run_scorer_unit_tests() {
  auto require = [](bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("scorer-unit check failed: ") + msg);
  };

  // 1. Non-finite rejection BEFORE max-diff reduction.
  {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    const auto r_nan_got = checked_max_abs_diff({0.0f, nan_v, 0.0f}, {0.0f, 0.0f, 0.0f}, 1e-2f);
    require(!r_nan_got.ok && r_nan_got.nonfinite_count == 1 && r_nan_got.first_nonfinite_idx == 1,
            "NaN in got must fail before max-diff");
    const auto r_nan_ref = checked_max_abs_diff({0.0f, 0.0f}, {nan_v, 0.0f}, 1e-2f);
    require(!r_nan_ref.ok && r_nan_ref.nonfinite_count == 1 && r_nan_ref.first_nonfinite_idx == 0,
            "NaN in ref must fail before max-diff");
    const auto r_inf = checked_max_abs_diff({0.0f, -inf_v}, {0.0f, -inf_v}, 1e-2f);
    require(!r_inf.ok && r_inf.nonfinite_count == 1, "Inf must fail even if matching Inf");
    const auto r_empty = checked_max_abs_diff({}, {}, 1e-2f);
    require(!r_empty.ok, "empty attention vector must fail");
    const auto r_len = checked_max_abs_diff({0.0f}, {0.0f, 0.0f}, 1e-2f);
    require(!r_len.ok && !r_len.same_length, "mismatched attention lengths must fail");
    const auto r_ok = checked_max_abs_diff({1.0f, -2.0f}, {1.005f, -2.0f}, 1e-2f);
    require(r_ok.ok && r_ok.nonfinite_count == 0 && r_ok.max_abs_diff <= 1e-2f, "finite within tol must pass");
    const auto r_hi = checked_max_abs_diff({1.0f, -2.0f}, {1.05f, -2.0f}, 1e-2f);
    require(!r_hi.ok && r_hi.nonfinite_count == 0, "finite above tol must fail");
  }

  // 2. Equal-length token vector comparisons (B=1).
  {
    const auto eq = compare_token_vectors({10, 20, 30}, {10, 20, 30});
    require(eq.exact && eq.matched == 3 && eq.got_len == 3 && eq.ref_len == 3 && eq.first_diff == -1,
            "identical vectors must pass");
    const auto shorter = compare_token_vectors({10, 20}, {10, 20, 30});
    require(!shorter.exact && shorter.matched == 2 && shorter.got_len == 2 && shorter.ref_len == 3 &&
                shorter.first_diff == 2,
            "shorter prefix vector must fail equal-length check");
    const auto longer = compare_token_vectors({10, 20, 30, 40}, {10, 20, 30});
    require(!longer.exact && longer.matched == 3 && longer.got_len == 4 && longer.ref_len == 3 &&
                longer.first_diff == 3,
            "longer vector must fail equal-length check");
    const auto empty = compare_token_vectors({}, {});
    require(!empty.exact, "empty token vectors must not pass");
  }

  // 3. Per-slot batch comparisons (B>1).
  {
    const auto ok_b = compare_batch_slot_vectors({{1, 2, 3}, {4, 5}}, {{1, 2, 3}, {4, 5}});
    require(ok_b.exact && ok_b.exact_slots == 2 && ok_b.total_slots == 2 && ok_b.exact_tokens == 5 &&
                ok_b.total_tokens == 5,
            "exact batch vectors must pass");
    const auto len_b = compare_batch_slot_vectors({{1, 2, 3}, {4}}, {{1, 2, 3}, {4, 5}});
    require(!len_b.exact && len_b.exact_slots == 1 && len_b.total_slots == 2 && len_b.exact_tokens == 4 &&
                len_b.total_tokens == 5,
            "truncated batch slot must fail");
    const auto empty_b = compare_batch_slot_vectors({}, {});
    require(!empty_b.exact, "empty batch must fail");
  }

  // 4. Zero-completed-arm gate and independent stock-target / thermal-target / thermal-stock tracking.
  {
    ParitySummary zero;
    require(!zero.all_ok() && !zero.stock_vs_target_ok() && !zero.thermal_vs_target_ok() && !zero.thermal_vs_stock_ok(),
            "zero completed arms must NOT pass");

    ParitySummary stock_drifted;
    stock_drifted.record_stock_vs_target(false);
    stock_drifted.record_thermal(false, true);  // thermal == stock, both != target
    require(!stock_drifted.stock_vs_target_ok() && !stock_drifted.thermal_vs_target_ok() &&
                stock_drifted.thermal_vs_stock_ok() && !stock_drifted.all_ok(),
            "thermal==stock with stock!=target must fail overall");

    ParitySummary thermal_matched_target_only;
    thermal_matched_target_only.record_stock_vs_target(false);
    thermal_matched_target_only.record_thermal(true, false);  // thermal == target, stock != target
    require(!thermal_matched_target_only.stock_vs_target_ok() && thermal_matched_target_only.thermal_vs_target_ok() &&
                !thermal_matched_target_only.thermal_vs_stock_ok() && !thermal_matched_target_only.all_ok(),
            "separate flags must distinguish thermal==target from stock!=target");

    ParitySummary clean;
    clean.record_stock_vs_target(true);
    clean.record_thermal(true, true);
    require(clean.all_ok(), "all three exact with completed > 0 must pass");
  }

  std::printf("PASS unit scorer_unit (nonfinite, equal-length, zero-arm, separate-comparison gates)\n");
  return {{"passed", true}, {"checks", 4}};
}

std::vector<std::int32_t> cpu_reference_select_pages(const std::vector<float>& heat, int P, int ctx, int budget_pages,
                                                     int sink_pages, int recent_pages, int window_limit,
                                                     bool include_block_pages) {
  const int eff_P = include_block_pages ? (P + kd::BLOCK) : P;
  int p_begin = 0;
  if (ctx > 0 && eff_P > ctx) {
    p_begin = std::max(p_begin, (eff_P - ctx + kd::THERMAL_PAGE - 1) / kd::THERMAL_PAGE);
  }
  if (window_limit > 0 && P > window_limit) {
    p_begin = std::max(p_begin, (P - window_limit + kd::THERMAL_PAGE - 1) / kd::THERMAL_PAGE);
  }
  const int p_end = eff_P > 0 ? ((eff_P + kd::THERMAL_PAGE - 1) / kd::THERMAL_PAGE) : 0;
  p_begin = std::min(p_begin, p_end);
  const int total_pages = std::max(0, p_end - p_begin);

  std::vector<std::int32_t> out(std::size_t(budget_pages), -1);
  if (total_pages <= budget_pages) {
    for (int i = 0; i < total_pages; ++i) out[std::size_t(i)] = p_begin + i;
    return out;
  }

  std::vector<std::int32_t> pinned;
  const int n_sink = (p_begin == 0) ? std::min(std::max(0, sink_pages), std::max(0, budget_pages - 1)) : 0;
  const int s_end = std::min(p_end, p_begin + n_sink);
  for (int p = p_begin; p < s_end; ++p) pinned.push_back(p);
  const int n_recent = std::min(std::max(0, recent_pages), std::max(1, budget_pages - n_sink));
  const int r_begin = std::max(s_end, p_end - n_recent);
  for (int p = r_begin; p < p_end; ++p) pinned.push_back(p);

  const int K_mid = std::max(0, budget_pages - int(pinned.size()));
  std::vector<std::pair<float, int>> mid;
  for (int p = s_end; p < r_begin; ++p) {
    const float h = (p >= 0 && p < int(heat.size())) ? heat[std::size_t(p)] : 0.f;
    mid.emplace_back(h, p);
  }
  // Tie-break matches thermal.cu: highest (most-recent) page id wins equal heat.
  std::sort(mid.begin(), mid.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second > b.second;
  });
  std::vector<std::int32_t> picked = pinned;
  for (int i = 0; i < K_mid && i < int(mid.size()); ++i) picked.push_back(mid[std::size_t(i)].second);
  std::sort(picked.begin(), picked.end());
  for (int i = 0; i < int(picked.size()) && i < budget_pages; ++i) out[std::size_t(i)] = picked[std::size_t(i)];
  return out;
}

nlohmann::json run_unit_tests() {
  nlohmann::json rep;
  rep["suite"] = "unit";
  rep["scorer_unit"] = run_scorer_unit_tests();

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  // 1. Exact radix top-K verification of thermal_select_pages vs CPU oracle across edge cases & 64K.
  struct SelectCase {
    std::string name;
    int P, ctx, budget, sinks, recents, win;
    bool ties;
  };
  const std::vector<SelectCase> cases = {
      {"short_P_le_budget", 192, 65536, 16, 2, 4, 65528, false},
      {"exact_boundary_4k", 4096, 65536, 32, 2, 8, 65528, false},
      {"mid_16k_sparse_needles", 16387, 65536, 64, 2, 8, 65528, false},
      {"long_64k_ties", 65000, 65536, 128, 2, 8, 65528, true},
      {"window_2048_subbudget", 32768, 65536, 32, 2, 8, 2048, false},
      {"wraparound_ctx", 70000, 65536, 64, 2, 8, 65528, false},
  };
  const int max_pages = 8192;
  DeviceBuffer d_heat(std::size_t(max_pages) * sizeof(float));
  DeviceBuffer d_params(sizeof(kd::DraftParams));
  DeviceBuffer d_out(std::size_t(kd::THERMAL_MAX_BUDGET_PAGES) * sizeof(std::int32_t));

  int select_pass = 0;
  for (const auto& tc : cases) {
    std::mt19937 rng(1034 + tc.P);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h_heat(std::size_t(max_pages), 0.f);
    for (int i = 0; i < max_pages; ++i) {
      if (tc.ties) {
        h_heat[std::size_t(i)] = float(rng() % 5);
      } else {
        h_heat[std::size_t(i)] = dist(rng) * 0.05f;
      }
    }
    if (tc.P > 512) {
      h_heat[35] = 42.5f;
      h_heat[111] = 19.25f;
      h_heat[std::min(max_pages - 1, (tc.P / 16) / 2)] = 88.0f;
    }
    d_heat.copy_from_host(h_heat.data(), h_heat.size() * sizeof(float));
    kd::set_draft_inputs(static_cast<kd::DraftParams*>(d_params.p), 0, tc.P, 0.f, stream);
    kd::thermal_select_pages(static_cast<const float*>(d_heat.p), max_pages,
                             static_cast<const kd::DraftParams*>(d_params.p), tc.ctx, tc.budget, tc.sinks, tc.recents,
                             tc.win, false, static_cast<std::int32_t*>(d_out.p), stream);
    std::vector<std::int32_t> gpu(std::size_t(tc.budget), -999);
    CUDA_CHECK(cudaMemcpyAsync(gpu.data(), d_out.p, std::size_t(tc.budget) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto cpu = cpu_reference_select_pages(h_heat, tc.P, tc.ctx, tc.budget, tc.sinks, tc.recents, tc.win, false);
    if (gpu != cpu) {
      std::fprintf(stderr, "FAIL thermal_select_pages [%s]: mismatch\n", tc.name.c_str());
      for (int i = 0; i < tc.budget; ++i) {
        if (gpu[std::size_t(i)] != cpu[std::size_t(i)]) {
          std::fprintf(stderr, "  first diff at idx=%d: gpu=%d cpu=%d\n", i, gpu[std::size_t(i)], cpu[std::size_t(i)]);
          break;
        }
      }
      throw std::runtime_error("thermal_select_pages parity failed on " + tc.name);
    }
    ++select_pass;
    std::printf("PASS unit thermal_select_pages [%s] (%d pages)\n", tc.name.c_str(), tc.budget);
  }

  // 2. Exact numerical parity of block_attention_sparse vs stock block_attention when P <= budget (FP8).
  for (int P : {307, 320}) {
    const int ctx = 1024;
    const int budget_pages = 32;  // 512 >= P
    std::mt19937 rng(20261034 + P);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<ActT> h_q(std::size_t(kd::BLOCK) * kd::Q_DIM);
    for (auto& v : h_q) v = act::host_from_float(dist(rng));
    std::vector<std::uint8_t> h_k(std::size_t(ctx) * kd::KV_DIM), h_v(std::size_t(ctx) * kd::KV_DIM);
    for (std::size_t i = 0; i < h_k.size(); ++i) {
      h_k[i] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(dist(rng), __NV_SATFINITE, __NV_E4M3));
      h_v[i] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(dist(rng), __NV_SATFINITE, __NV_E4M3));
    }
    DeviceBuffer dq(h_q.size() * sizeof(ActT)), dk(h_k.size()), dv(h_v.size());
    dq.copy_from_host(h_q.data(), dq.bytes);
    dk.copy_from_host(h_k.data(), dk.bytes);
    dv.copy_from_host(h_v.data(), dv.bytes);
    DeviceBuffer dws(kd::attention_workspace_floats(ctx) * sizeof(float));
    DeviceBuffer dout_ref(h_q.size() * sizeof(ActT)), dout_sp(h_q.size() * sizeof(ActT));

    kd::set_draft_inputs(static_cast<kd::DraftParams*>(d_params.p), 0, P, 0.f, stream);
    d_heat.fill(0);
    kd::thermal_select_pages(static_cast<const float*>(d_heat.p), max_pages,
                             static_cast<const kd::DraftParams*>(d_params.p), ctx, budget_pages, 2, 8, ctx - kd::BLOCK,
                             false, static_cast<std::int32_t*>(d_out.p), stream);
    kd::block_attention(static_cast<const ActT*>(dq.p), dk.p, dv.p, ctx, nullptr, true,
                        static_cast<const kd::DraftParams*>(d_params.p), static_cast<float*>(dws.p),
                        static_cast<ActT*>(dout_ref.p), stream);
    kd::block_attention_sparse(static_cast<const ActT*>(dq.p), dk.p, dv.p, static_cast<const std::int32_t*>(d_out.p),
                               budget_pages, ctx, true, static_cast<const kd::DraftParams*>(d_params.p),
                               static_cast<float*>(dws.p), static_cast<ActT*>(dout_sp.p), stream);
    std::vector<ActT> ref(h_q.size()), sp(h_q.size());
    CUDA_CHECK(cudaMemcpyAsync(ref.data(), dout_ref.p, dout_ref.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(sp.data(), dout_sp.p, dout_sp.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const FiniteDiffResult fd = checked_max_abs_diff_act(sp, ref, 1e-2f);
    if (!fd.ok) {
      throw std::runtime_error("block_attention_sparse failed (nonfinite=" + std::to_string(fd.nonfinite_count) +
                               ", max_abs_diff=" + std::to_string(fd.max_abs_diff) + ")");
    }
    std::printf("PASS unit block_attention_sparse (P=%d <= budget=%d): max_abs_diff=%.6g (finite)\n", P,
                budget_pages * 16, fd.max_abs_diff);
    rep["dspark_b1_sparse_max_diff"] = fd.max_abs_diff;
  }

  // 3. Exact parity of batch_block_attention_sparse vs stock batch_block_attention (B=8, heterogeneous P <= budget).
  {
    const int B = 8;
    const int ctx = 1024;
    const int budget_pages = 32;
    std::mt19937 rng(10348);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<ActT> h_q(std::size_t(B) * kd::BLOCK * kd::Q_DIM);
    for (auto& v : h_q) v = act::host_from_float(dist(rng));
    const std::size_t slot_bytes = std::size_t(ctx) * kd::KV_DIM;
    std::vector<std::uint8_t> h_k(std::size_t(B) * slot_bytes), h_v(std::size_t(B) * slot_bytes);
    for (std::size_t i = 0; i < h_k.size(); ++i) {
      h_k[i] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(dist(rng), __NV_SATFINITE, __NV_E4M3));
      h_v[i] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(dist(rng), __NV_SATFINITE, __NV_E4M3));
    }
    std::vector<kd::BatchSlotDraftMeta> meta(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) {
      meta[std::size_t(b)].slot = b;
      meta[std::size_t(b)].P = 64 + b * 47;
    }
    DeviceBuffer dq(h_q.size() * sizeof(ActT)), dk(h_k.size()), dv(h_v.size());
    DeviceBuffer dmeta(meta.size() * sizeof(kd::BatchSlotDraftMeta));
    DeviceBuffer dheat_b(std::size_t(B) * max_pages * sizeof(float));
    DeviceBuffer dap(std::size_t(B) * budget_pages * sizeof(std::int32_t));
    DeviceBuffer dws(kd::batch_attention_workspace_floats(B, ctx) * sizeof(float));
    DeviceBuffer dref(h_q.size() * sizeof(ActT)), dsp(h_q.size() * sizeof(ActT));
    dq.copy_from_host(h_q.data(), dq.bytes);
    dk.copy_from_host(h_k.data(), dk.bytes);
    dv.copy_from_host(h_v.data(), dv.bytes);
    dmeta.copy_from_host(meta.data(), dmeta.bytes);
    dheat_b.fill(0);
    kd::batch_thermal_select_pages(static_cast<const float*>(dheat_b.p), max_pages,
                                   static_cast<const kd::BatchSlotDraftMeta*>(dmeta.p), B, ctx, budget_pages, 2, 8,
                                   static_cast<std::int32_t*>(dap.p), stream);
    kd::batch_block_attention(static_cast<const ActT*>(dq.p), dk.p, dv.p, slot_bytes, ctx, nullptr, true,
                              static_cast<const kd::BatchSlotDraftMeta*>(dmeta.p), B, static_cast<float*>(dws.p),
                              static_cast<ActT*>(dref.p), stream);
    kd::batch_block_attention_sparse(static_cast<const ActT*>(dq.p), dk.p, dv.p, slot_bytes,
                                     static_cast<const std::int32_t*>(dap.p), budget_pages, ctx, true,
                                     static_cast<const kd::BatchSlotDraftMeta*>(dmeta.p), B,
                                     static_cast<float*>(dws.p), static_cast<ActT*>(dsp.p), stream);
    std::vector<ActT> ref(h_q.size()), sp(h_q.size());
    CUDA_CHECK(cudaMemcpyAsync(ref.data(), dref.p, dref.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(sp.data(), dsp.p, dsp.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const FiniteDiffResult fd = checked_max_abs_diff_act(sp, ref, 1e-2f);
    if (!fd.ok) {
      throw std::runtime_error("batch_block_attention_sparse failed (nonfinite=" + std::to_string(fd.nonfinite_count) +
                               ", max_abs_diff=" + std::to_string(fd.max_abs_diff) + ")");
    }
    std::printf("PASS unit batch_block_attention_sparse (B=%d): max_abs_diff=%.6g (finite)\n", B, fd.max_abs_diff);
    rep["dspark_batch_sparse_max_diff"] = fd.max_abs_diff;
  }

  // 4. Exact parity of dflash2_block_attention_thermal vs stock dflash2_block_attention when P <= budget (post-RoPE).
  {
    const int P = 307;
    const int ctx = 2048;
    const int budget_pages = 32;  // 512 >= 307
    std::mt19937 rng(103499);
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
    std::vector<ActT> h_q(std::size_t(kd::BLOCK) * kd::DF2_Q_DIM);
    for (auto& v : h_q) v = act::host_from_float(dist(rng));
    std::vector<ActT> h_k_ring(std::size_t(kd::DF2_LOCAL_SLOTS) * kd::KV_DIM, act::host_from_float(0.f));
    std::vector<ActT> h_v_ring(std::size_t(kd::DF2_LOCAL_SLOTS) * kd::KV_DIM, act::host_from_float(0.f));
    std::vector<std::uint8_t> h_k_fp8(std::size_t(ctx) * kd::KV_DIM, 0);
    std::vector<std::uint8_t> h_v_fp8(std::size_t(ctx) * kd::KV_DIM, 0);
    std::vector<std::int32_t> h_pos(kd::DF2_WINDOW, -1);
    for (int pos = 0; pos < P; ++pos) {
      h_pos[std::size_t(pos)] = pos;
      for (int c = 0; c < kd::KV_DIM; ++c) {
        const std::size_t idx = std::size_t(pos) * kd::KV_DIM + c;
        const float kv = dist(rng), vv = dist(rng);
        const auto ke = __nv_cvt_float_to_fp8(kv, __NV_SATFINITE, __NV_E4M3);
        const auto ve = __nv_cvt_float_to_fp8(vv, __NV_SATFINITE, __NV_E4M3);
        h_k_fp8[idx] = static_cast<std::uint8_t>(ke);
        h_v_fp8[idx] = static_cast<std::uint8_t>(ve);
        h_k_ring[idx] = act::host_from_float(__half2float(__half(__nv_cvt_fp8_to_halfraw(ke, __NV_E4M3))));
        h_v_ring[idx] = act::host_from_float(__half2float(__half(__nv_cvt_fp8_to_halfraw(ve, __NV_E4M3))));
      }
    }
    for (int r = 0; r < kd::BLOCK; ++r) {
      for (int c = 0; c < kd::KV_DIM; ++c) {
        const std::size_t idx = std::size_t(kd::DF2_WINDOW + r) * kd::KV_DIM + c;
        h_k_ring[idx] = act::host_from_float(dist(rng));
        h_v_ring[idx] = act::host_from_float(dist(rng));
      }
    }
    DeviceBuffer dq(h_q.size() * sizeof(ActT));
    DeviceBuffer dkr(h_k_ring.size() * sizeof(ActT)), dvr(h_v_ring.size() * sizeof(ActT));
    DeviceBuffer dkf(h_k_fp8.size()), dvf(h_v_fp8.size()), dpos(h_pos.size() * sizeof(std::int32_t));
    DeviceBuffer dws(std::max(kd::dflash2_attention_workspace_floats(),
                              kd::dflash2_thermal_attention_workspace_floats(budget_pages)) *
                     sizeof(float));
    DeviceBuffer dref(h_q.size() * sizeof(ActT)), dth(h_q.size() * sizeof(ActT));
    dq.copy_from_host(h_q.data(), dq.bytes);
    dkr.copy_from_host(h_k_ring.data(), dkr.bytes);
    dvr.copy_from_host(h_v_ring.data(), dvr.bytes);
    dkf.copy_from_host(h_k_fp8.data(), dkf.bytes);
    dvf.copy_from_host(h_v_fp8.data(), dvf.bytes);
    dpos.copy_from_host(h_pos.data(), dpos.bytes);

    kd::set_draft_inputs(static_cast<kd::DraftParams*>(d_params.p), 0, P, 0.f, stream);
    d_heat.fill(0);
    kd::thermal_select_pages(static_cast<const float*>(d_heat.p), max_pages,
                             static_cast<const kd::DraftParams*>(d_params.p), ctx, budget_pages, 2, 8, ctx, false,
                             static_cast<std::int32_t*>(d_out.p), stream);
    kd::dflash2_block_attention(static_cast<const ActT*>(dq.p), static_cast<const ActT*>(dkr.p),
                                static_cast<const ActT*>(dvr.p), static_cast<const std::int32_t*>(dpos.p),
                                static_cast<const kd::DraftParams*>(d_params.p), static_cast<float*>(dws.p),
                                static_cast<ActT*>(dref.p), stream);
    kd::dflash2_block_attention_thermal(static_cast<const ActT*>(dq.p), dkf.p, dvf.p, static_cast<const ActT*>(dkr.p),
                                        static_cast<const ActT*>(dvr.p), static_cast<const std::int32_t*>(d_out.p),
                                        budget_pages, ctx, kd::DF2_ROPE_THETA, false,
                                        static_cast<const kd::DraftParams*>(d_params.p), static_cast<float*>(dws.p),
                                        static_cast<ActT*>(dth.p), stream);
    std::vector<ActT> ref(h_q.size()), th(h_q.size());
    CUDA_CHECK(cudaMemcpyAsync(ref.data(), dref.p, dref.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(th.data(), dth.p, dth.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const FiniteDiffResult fd = checked_max_abs_diff_act(th, ref, 1e-2f);
    if (!fd.ok) {
      throw std::runtime_error("dflash2_block_attention_thermal failed (nonfinite=" +
                               std::to_string(fd.nonfinite_count) +
                               ", max_abs_diff=" + std::to_string(fd.max_abs_diff) + ")");
    }
    std::printf("PASS unit dflash2_block_attention_thermal (P=%d <= budget=%d): max_abs_diff=%.6g (finite)\n", P,
                budget_pages * 16, fd.max_abs_diff);
    rep["dflash2_thermal_max_diff"] = fd.max_abs_diff;
  }

  CUDA_CHECK(cudaStreamDestroy(stream));
  rep["select_cases_passed"] = select_pass;
  rep["passed"] = true;
  return rep;
}

// Builds a realistic long-range code/spec recall prompt of exact length `target_ctx` tokens.
// Plants a structured specification & C++ snippet around token `needle_offset` (default ~450)
// and asks the model at the end to reproduce the exact specification and code.
std::vector<std::int32_t> build_long_range_recall_prompt(const ingine::text::ChatFormat& fmt, int target_ctx,
                                                         int variant = 0, int needle_offset = 450) {
  const auto& tok = fmt.tokenizer();
  const std::string tag = "V" + std::to_string(variant + 1);
  const std::string needle =
      "\n=== PROTOCOL SPECIFICATION " + tag + " (AUTHORITATIVE RECORD) ===\n"
      "module_id: atlas_thermal_router_" + tag + "\n"
      "magic_header: 0x41544C" + std::to_string(10 + variant) + "\n"
      "page_stride_tokens: 16\n"
      "sink_pages: 2\n"
      "tail_pages: 8\n"
      "decay_factor: 0.85\n"
      "```cpp\n"
      "struct ThermalRouteHeader_" + tag + " {\n"
      "  uint32_t magic = 0x41544C" + std::to_string(10 + variant) + ";\n"
      "  uint16_t page_stride = 16;\n"
      "  uint16_t sink_pages = 2;\n"
      "  uint16_t tail_pages = 8;\n"
      "  float decay = 0.85f;\n"
      "  uint32_t checksum(uint32_t epoch) const noexcept {\n"
      "    return (magic ^ (epoch * 2654435761u)) + uint32_t(page_stride * 31 + tail_pages);\n"
      "  }\n"
      "};\n"
      "```\n"
      "=== END SPECIFICATION " + tag + " ===\n";

  const std::string question =
      "\n\nTask: Reproduce the exact `PROTOCOL SPECIFICATION " + tag +
      "` fields (module_id, magic_header, page_stride_tokens, sink_pages, tail_pages, decay_factor) "
      "and the complete C++ struct `ThermalRouteHeader_" + tag +
      "` verbatim from the authoritative record earlier in the document, followed by a brief 2-sentence explanation "
      "of how `checksum(epoch)` works.";

  const std::vector<std::string> fillers = {
      "Section log: During routine telemetry auditing, workers inspect ring buffers, allocator watermarks, and "
      "DMA staging queues across distributed compute nodes without modifying persistent state tables.\n",
      "Operations note: Storage clusters rotate diagnostic journals on hourly boundaries while keeping read-only "
      "snapshots immutable so offline replay pipelines reproduce deterministic checksums across hardware revisions.\n",
      "Engineering digest: Scheduling controllers partition memory bandwidth between prefill stages and decode loops, "
      "recording queue latency histograms, thermal throttling events, and cache hit ratios for capacity planning.\n",
      "Compiler memo: Instruction scheduling passes balance register occupancy against shared memory bank conflicts, "
      "favoring vectorized 128-bit loads whenever alignment invariants hold across warp tiles.\n",
  };

  std::vector<int> f_lens;
  for (const auto& f : fillers) f_lens.push_back(int(tok.encode(f, false).size()));
  const int needle_len = int(tok.encode(needle, false).size());
  const int q_len = int(tok.encode(question, false).size());

  std::string body;
  body.reserve(std::size_t(target_ctx) * 6);
  int approx_toks = 0;
  int idx = variant * 7;
  while (approx_toks < needle_offset) {
    const int k = idx % int(fillers.size());
    body += "[Entry " + std::to_string(idx) + "] " + fillers[std::size_t(k)];
    approx_toks += f_lens[std::size_t(k)] + 4;
    ++idx;
  }
  body += needle;
  approx_toks += needle_len;
  const int target_body = std::max(approx_toks + q_len, target_ctx - 48);
  while (approx_toks + q_len < target_body) {
    const int k = idx % int(fillers.size());
    body += "[Entry " + std::to_string(idx) + "] " + fillers[std::size_t(k)];
    approx_toks += f_lens[std::size_t(k)] + 4;
    ++idx;
  }
  body += question;

  ingine::text::ChatOptions chat;
  chat.reasoning_effort = "none";
  const nlohmann::ordered_json msgs = nlohmann::ordered_json::array({{{"role", "user"}, {"content", body}}});
  std::vector<std::int32_t> ids = fmt.render(msgs, nlohmann::ordered_json(), chat).ids;
  if (int(ids.size()) > target_ctx) {
    const int keep_head = std::min(int(ids.size()), needle_offset + needle_len + 256);
    const int keep_tail = target_ctx - keep_head;
    if (keep_tail > 0) {
      std::vector<std::int32_t> trimmed;
      trimmed.reserve(std::size_t(target_ctx));
      trimmed.insert(trimmed.end(), ids.begin(), ids.begin() + keep_head);
      trimmed.insert(trimmed.end(), ids.end() - keep_tail, ids.end());
      ids = std::move(trimmed);
    } else {
      ids.resize(std::size_t(target_ctx));
    }
  }
  return ids;
}

nlohmann::json run_cache_aba_test(const RuntimeOptions& base_opt, const ingine::text::ChatFormat& fmt) {
  auto require = [](bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("cache-aba failed: " + msg);
  };

  RuntimeOptions opt = base_opt;
  opt.max_ctx = std::min(base_opt.max_ctx, 4096);
  opt.max_batch = 2;
  opt.spec = true;
  opt.dflash2_dir.clear();
  opt.draft_thermal_budget = 256;  // 16 pages (strictly < 96 pages of prompt A -> selective thermal top-K)
  opt.spec_threshold = 0.0f;
  opt.prefix_cache = true;
  opt.park_mb = 512;
  opt.max_kv_tokens = 0;

  auto gen = make_generator(opt);
  require(gen->supports_batched_spec(), "BatchGenerator must enable batched speculation");

  // Prompt A (~1536 tok, early needle), A_partial = A + ~128 suffix tok (~1664 tok),
  // Prompt B (~2560 tok, late needle at ~1700 so B dirties both < live_pages_A and >= live_pages_A_partial).
  const std::vector<std::int32_t> prompt_A = build_long_range_recall_prompt(fmt, 1536, 0, 320);
  const std::vector<std::int32_t> suffix_toks = fmt.tokenizer().encode(
      "\nAdditional verification request: also list the exact decimal value of `page_stride * 31 + tail_pages` "
      "and confirm whether `decay_factor` is 0.85, then repeat `module_id` and `magic_header` on the final line.\n",
      false);
  std::vector<std::int32_t> prompt_A_partial = prompt_A;
  prompt_A_partial.insert(prompt_A_partial.end(), suffix_toks.begin(), suffix_toks.end());
  const std::vector<std::int32_t> prompt_B = build_long_range_recall_prompt(fmt, 2560, 9, 1750);

  const int live_pages_A = (int(prompt_A.size()) + kd::THERMAL_PAGE - 1) / kd::THERMAL_PAGE;
  const int live_pages_A_partial = (int(prompt_A_partial.size()) + kd::THERMAL_PAGE - 1) / kd::THERMAL_PAGE;
  const int live_pages_B = (int(prompt_B.size()) + kd::THERMAL_PAGE - 1) / kd::THERMAL_PAGE;
  require(live_pages_A > 16 && live_pages_A_partial > live_pages_A && live_pages_B > live_pages_A_partial + 16,
          "test prompt page geometry invalid");

  struct ProbeOut {
    int slot = -1;
    GenerateStats stats;
    std::vector<float> heat;
    std::vector<std::int32_t> selected_pages;
    std::vector<std::int32_t> tokens;
  };
  auto run_probe = [&](const std::vector<std::int32_t>& ids, const std::string& ns, bool bypass) -> ProbeOut {
    ProbeOut po;
    Prompt p;
    p.ids = ids;
    p.cache_namespace = ns;
    p.bypass_prefix_cache = bypass;
    Sampling samp;
    samp.temperature = 0.0f;
    std::int32_t first_tok = 0;
    po.slot = gen->start_slot(p, 16, samp, first_tok, po.stats);
    require(po.slot >= 0, "start_slot returned -1");
    require(copy_batch_slot_thermal_heat_for_test(*gen, po.slot, po.heat), "copy_batch_slot_thermal_heat_for_test");
    po.tokens.push_back(first_tok);
    BatchSlotStep step[1] = {{po.slot, first_tok, 8}};
    BatchSlotResult res[1] = {};
    gen->step_slots_multi(step, res);
    require(copy_batch_last_selected_pages_for_test(*gen, 0, po.selected_pages),
            "copy_batch_last_selected_pages_for_test");
    for (int k = 0; k < res[0].count; ++k) po.tokens.push_back(res[0].tokens[k]);
    gen->release_slot(po.slot);
    return po;
  };

  auto max_in_range = [](const std::vector<float>& v, int lo, int hi) {
    float m = 0.0f;
    for (int i = lo; i < hi && i < int(v.size()); ++i) m = std::max(m, v[std::size_t(i)]);
    return m;
  };

  // 1. Clean references in ns_clean: A_cold -> A_partial_clean (never touched by B).
  const ProbeOut a_cold = run_probe(prompt_A, "ns_clean", false);
  require(a_cold.slot == 0 && a_cold.stats.reused_tokens == 0, "A_cold must be cold miss on slot 0");
  const float a_cold_max = max_in_range(a_cold.heat, 0, live_pages_A);
  require(std::isfinite(a_cold_max) && a_cold_max > 0.0f, "A_cold thermal heat must be positive and finite");

  const ProbeOut a_part_clean = run_probe(prompt_A_partial, "ns_clean", false);
  require(a_part_clean.slot == 0 && a_part_clean.stats.reused_tokens == int(prompt_A.size()) &&
              a_part_clean.stats.reuse == Reuse::PagedPrefix,
          "A_partial_clean must be partial prefix hit on A in ns_clean");

  // 2. Seed A in ns_dirty, then dirty slot 0 with longer prompt B.
  const ProbeOut a_seed = run_probe(prompt_A, "ns_dirty", false);
  require(a_seed.slot == 0 && a_seed.stats.reused_tokens == 0, "A_seed must be cold miss on slot 0");
  const float seed_diff = checked_max_abs_diff(a_seed.heat, a_cold.heat, 1e-2f * std::max(1.0f, a_cold_max)).max_abs_diff;
  require(a_seed.selected_pages == a_cold.selected_pages, "A_seed selected pages must match A_cold");

  const ProbeOut b_dirty1 = run_probe(prompt_B, "ns_b", true);
  require(b_dirty1.slot == 0 && b_dirty1.stats.reused_tokens == 0, "B_dirty1 must recycle slot 0");
  const float b_tail_max = max_in_range(b_dirty1.heat, live_pages_A_partial, int(b_dirty1.heat.size()));
  require(b_tail_max > 0.0f, "B_dirty1 must write non-zero thermal heat beyond A_partial length");
  require(b_dirty1.selected_pages != a_seed.selected_pages, "B selected pages must differ from A selected pages");

  // 3. A/B/A EXACT prefix hit on recycled slot 0: heat MUST match A_seed bit-for-bit (0-ULP D2D restore + zero tail)!
  const ProbeOut a_exact = run_probe(prompt_A, "ns_dirty", false);
  require(a_exact.slot == 0 && a_exact.stats.reused_tokens == int(prompt_A.size()) &&
              a_exact.stats.reuse == Reuse::PagedPrefix,
          "A_exact must be exact prefix hit on recycled slot 0");
  const FiniteDiffResult exact_heat_fd = checked_max_abs_diff(a_exact.heat, a_seed.heat, 0.0f);
  require(exact_heat_fd.ok, "A/B/A exact-hit thermal heat diverged from A_seed (max_diff=" +
                                std::to_string(exact_heat_fd.max_abs_diff) + ")");
  const float a_exact_tail = max_in_range(a_exact.heat, live_pages_A, int(a_exact.heat.size()));
  require(a_exact_tail == 0.0f, "A/B/A exact-hit left non-zero tail heat from B");
  require(a_exact.selected_pages == a_seed.selected_pages, "A/B/A exact-hit selected pages mismatch");
  require(a_exact.selected_pages != b_dirty1.selected_pages, "A/B/A exact-hit leaked B selected pages");
  require(compare_token_vectors(a_exact.tokens, a_seed.tokens).exact, "A/B/A exact-hit tokens mismatch");
  require(a_exact.stats.restored_bytes.has_value() &&
              *a_exact.stats.restored_bytes >= std::uint64_t(live_pages_A) * sizeof(float),
          "A/B/A exact-hit restored_bytes missing thermal heat");

  // 4. Re-dirty recycled slot 0 with B, then run A/B/A PARTIAL prefix hit on A_partial in ns_dirty.
  const ProbeOut b_dirty2 = run_probe(prompt_B, "ns_b", true);
  require(b_dirty2.slot == 0 && b_dirty2.stats.reused_tokens == 0, "B_dirty2 must recycle slot 0");
  const float b2_tail_max = max_in_range(b_dirty2.heat, live_pages_A_partial, int(b_dirty2.heat.size()));
  require(b2_tail_max > 0.0f, "B_dirty2 must re-dirty tail heat beyond A_partial");

  const ProbeOut a_part_dirty = run_probe(prompt_A_partial, "ns_dirty", false);
  require(a_part_dirty.slot == 0 && a_part_dirty.stats.reused_tokens == int(prompt_A.size()) &&
              a_part_dirty.stats.reuse == Reuse::PagedPrefix,
          "A_partial_dirty must be partial prefix hit on A in ns_dirty on recycled slot 0");
  const float a_part_tail = max_in_range(a_part_dirty.heat, live_pages_A_partial, int(a_part_dirty.heat.size()));
  require(a_part_tail == 0.0f, "A/B/A partial-hit leaked non-zero B tail heat beyond A_partial");
  const float a_part_scale = std::max(1.0f, max_in_range(a_part_clean.heat, 0, live_pages_A_partial));
  const FiniteDiffResult part_heat_fd = checked_max_abs_diff(a_part_dirty.heat, a_part_clean.heat, 1e-3f * a_part_scale);
  require(part_heat_fd.ok, "A/B/A partial-hit thermal heat diverged from clean partial hit (max_diff=" +
                               std::to_string(part_heat_fd.max_abs_diff) + ")");
  require(a_part_dirty.selected_pages == a_part_clean.selected_pages,
          "A/B/A partial-hit selected pages diverged from clean partial hit");
  require(a_part_dirty.selected_pages != b_dirty2.selected_pages, "A/B/A partial-hit leaked B selected pages");
  require(compare_token_vectors(a_part_dirty.tokens, a_part_clean.tokens).exact,
          "A/B/A partial-hit tokens diverged from clean partial hit");

  const PrefixCacheStats cs = gen->cache_stats();
  require(cs.vram_used_bytes > 0 && cs.vram_entries >= 2 && cs.d2d_restore_bytes > 0 && cs.d2d_park_bytes > 0,
          "prefix cache stats must record entries, private VRAM, and D2D park/restore bytes");

  std::printf("PASS cache-aba exact+partial recycled slot 0: exact_heat_diff=%.6g partial_heat_diff=%.6g "
              "B_tail=%.4f A_exact_tail=%.4f A_partial_tail=%.4f (selected pages & tokens exact)\n",
              exact_heat_fd.max_abs_diff, part_heat_fd.max_abs_diff, b_tail_max, a_exact_tail, a_part_tail);
  return {
      {"passed", true},
      {"prompt_A_len", int(prompt_A.size())},
      {"prompt_A_partial_len", int(prompt_A_partial.size())},
      {"prompt_B_len", int(prompt_B.size())},
      {"seed_heat_diff", seed_diff},
      {"exact_hit_heat_max_diff", exact_heat_fd.max_abs_diff},
      {"partial_hit_heat_max_diff", part_heat_fd.max_abs_diff},
      {"B_tail_heat_max", b_tail_max},
      {"A_exact_tail_heat_max", a_exact_tail},
      {"A_partial_tail_heat_max", a_part_tail},
      {"A_selected_pages", a_seed.selected_pages},
      {"A_partial_selected_pages", a_part_dirty.selected_pages},
      {"B_selected_pages", b_dirty1.selected_pages},
      {"cache_vram_entries", cs.vram_entries},
      {"cache_vram_used_bytes", cs.vram_used_bytes},
      {"cache_d2d_park_bytes", cs.d2d_park_bytes},
      {"cache_d2d_restore_bytes", cs.d2d_restore_bytes},
  };
}

struct B1ArmMetrics {
  std::vector<std::int32_t> tokens;
  double prefill_s = 0.0;
  double decode_s = 0.0;
  double decode_tok_s = 0.0;
  double prefill_tok_s = 0.0;
  int spec_rounds = 0;
  int spec_accepted = 0;
  double mean_tau = 1.0;
  double mean_draft_ms = 0.0;
  double mean_verify_ms = 0.0;
  TokenMatchReport vs_stock_spec;
  TokenMatchReport vs_target;
};

B1ArmMetrics run_b1_prompt(Generator& gen, const std::vector<std::int32_t>& prompt_ids, int gen_tokens, bool spec,
                           const std::vector<std::int32_t>* stock_spec_ref,
                           const std::vector<std::int32_t>* target_ref) {
  Prompt p;
  p.ids = prompt_ids;
  p.bypass_prefix_cache = true;
  Sampling samp;
  samp.temperature = 0.0f;

  B1ArmMetrics m;
  GenerateStats st = gen.generate(p, gen_tokens, samp, {}, [&](std::span<const std::int32_t> toks) {
    m.tokens.insert(m.tokens.end(), toks.begin(), toks.end());
    return true;
  });
  m.prefill_s = st.prefill_seconds;
  m.decode_s = st.decode_seconds;
  m.prefill_tok_s = m.prefill_s > 0.0 ? double(st.prompt_tokens) / m.prefill_s : 0.0;
  m.decode_tok_s = m.decode_s > 0.0 ? double(std::max(1, st.generated_tokens - 1)) / m.decode_s : 0.0;
  m.spec_rounds = st.spec_rounds;
  m.spec_accepted = st.spec_accepted;
  m.mean_tau = st.spec_rounds > 0 ? (1.0 + double(st.spec_accepted) / double(st.spec_rounds)) : 1.0;

  if (stock_spec_ref) m.vs_stock_spec = compare_token_vectors(m.tokens, *stock_spec_ref);
  if (target_ref) m.vs_target = compare_token_vectors(m.tokens, *target_ref);

  if (spec && !m.tokens.empty()) {
    Prompt fp = p;
    fp.bypass_prefix_cache = false;
    Sampling fsamp;
    fsamp.temperature = 0.0f;
    fsamp.forced = m.tokens;
    GenerateStats fst = gen.generate(fp, int(m.tokens.size()), fsamp, {},
                                     [](std::span<const std::int32_t>) { return true; });
    if (!fst.spec_trace.empty()) {
      double dm = 0.0, vm = 0.0;
      for (const auto& r : fst.spec_trace) {
        dm += r.draft_ms;
        vm += r.verify_ms;
      }
      m.mean_draft_ms = dm / double(fst.spec_trace.size());
      m.mean_verify_ms = vm / double(fst.spec_trace.size());
    }
  }
  return m;
}

std::unique_ptr<Generator> make_b1_generator(const RuntimeOptions& base_opt, bool spec, const std::string& dflash2_dir,
                                             int thermal_budget, const std::string& rope_mode, float spec_threshold) {
  RuntimeOptions opt = base_opt;
  opt.spec = spec;
  opt.dflash2_dir = dflash2_dir;
  opt.draft_thermal_budget = thermal_budget;  // explicit 0 overrides INGINE_DRAFT_THERMAL_BUDGET
  opt.draft_thermal_rope = rope_mode;
  opt.spec_threshold = spec_threshold;
  opt.prefix_cache = true;
  opt.park_mb = 0;
  opt.max_batch = 1;
  return make_generator(opt);
}

nlohmann::json metrics_to_json(const std::string& label, const B1ArmMetrics& m, int gen_tokens) {
  return {
      {"label", label},
      {"generated_tokens", int(m.tokens.size())},
      {"target_gen_tokens", gen_tokens},
      {"prefill_s", m.prefill_s},
      {"prefill_tok_s", m.prefill_tok_s},
      {"decode_s", m.decode_s},
      {"decode_tok_s", m.decode_tok_s},
      {"spec_rounds", m.spec_rounds},
      {"spec_accepted", m.spec_accepted},
      {"mean_tau", m.mean_tau},
      {"mean_draft_ms", m.mean_draft_ms},
      {"mean_verify_ms", m.mean_verify_ms},
      {"vs_stock_spec", m.vs_stock_spec.to_json()},
      {"vs_target", m.vs_target.to_json()},
      {"exact_vs_stock_spec", m.vs_stock_spec.compared ? m.vs_stock_spec.matched : -1},
      {"exact_vs_target", m.vs_target.compared ? m.vs_target.matched : -1},
  };
}

struct BatchArmResult {
  bool skipped = false;
  std::string skip_reason;
  std::vector<std::vector<std::int32_t>> slot_tokens;
  double decode_s = 0.0;
  double agg_decode_tok_s = 0.0;
  int total_emitted = 0;
  int total_rounds = 0;
  int total_accepted = 0;
  double mean_tau = 1.0;
  BatchMatchReport vs_stock_spec;
  BatchMatchReport vs_target;
};

BatchArmResult run_batch_arm(const RuntimeOptions& base_opt, int B, const std::vector<std::vector<std::int32_t>>& prompts,
                             int gen_tokens, bool spec, int thermal_budget,
                             const std::vector<std::vector<std::int32_t>>* stock_spec_ref,
                             const std::vector<std::vector<std::int32_t>>* target_ref) {
  BatchArmResult r;
  RuntimeOptions opt = base_opt;
  int max_plen = 0;
  for (const auto& pr : prompts) max_plen = std::max(max_plen, int(pr.size()));
  const int cell_ctx = std::max(1024, ((max_plen + gen_tokens + 1023) / 1024) * 1024);
  opt.max_ctx = std::min(base_opt.max_ctx, cell_ctx);
  opt.max_batch = B;
  opt.spec = spec;
  opt.dflash2_dir.clear();
  opt.draft_thermal_budget = thermal_budget;  // explicit 0 overrides INGINE_DRAFT_THERMAL_BUDGET
  opt.spec_threshold = 0.0f;
  opt.prefix_cache = false;
  opt.park_mb = 0;
  opt.max_kv_tokens = 0;

  std::unique_ptr<Generator> gen;
  try {
    gen = make_generator(opt);
  } catch (const std::exception& e) {
    r.skipped = true;
    r.skip_reason = std::string("init_failed: ") + e.what();
    return r;
  }

  Sampling samp;
  samp.temperature = 0.0f;
  std::vector<int> slots(std::size_t(B), -1);
  r.slot_tokens.assign(std::size_t(B), {});

  for (int b = 0; b < B; ++b) {
    Prompt p;
    p.ids = prompts[std::size_t(b)];
    p.bypass_prefix_cache = true;
    std::int32_t first_tok = 0;
    GenerateStats st;
    if (!gen->can_admit_slot(p, gen_tokens, samp)) {
      for (int j = 0; j < b; ++j) gen->release_slot(slots[std::size_t(j)]);
      r.skipped = true;
      r.skip_reason = "kv_pool_capacity_exceeded_at_slot_" + std::to_string(b);
      return r;
    }
    const int s = gen->start_slot(p, gen_tokens, samp, first_tok, st);
    if (s < 0) {
      for (int j = 0; j < b; ++j) gen->release_slot(slots[std::size_t(j)]);
      r.skipped = true;
      r.skip_reason = "start_slot_returned_-1_at_slot_" + std::to_string(b);
      return r;
    }
    slots[std::size_t(b)] = s;
    r.slot_tokens[std::size_t(b)].push_back(first_tok);
  }

  const bool use_multi = gen->supports_batched_spec();
  const auto t0 = std::chrono::steady_clock::now();
  while (true) {
    std::vector<BatchSlotStep> steps;
    std::vector<int> active_idx;
    for (int b = 0; b < B; ++b) {
      const int rem = gen_tokens - int(r.slot_tokens[std::size_t(b)].size());
      if (rem > 0) {
        steps.push_back(BatchSlotStep{slots[std::size_t(b)], r.slot_tokens[std::size_t(b)].back(), rem});
        active_idx.push_back(b);
      }
    }
    if (steps.empty()) break;
    if (use_multi) {
      std::vector<BatchSlotResult> out(steps.size());
      gen->step_slots_multi(steps, out);
      for (std::size_t i = 0; i < steps.size(); ++i) {
        const int b = active_idx[i];
        r.total_rounds += out[i].spec_rounds;
        r.total_accepted += out[i].spec_accepted;
        for (int k = 0; k < out[i].count && int(r.slot_tokens[std::size_t(b)].size()) < gen_tokens; ++k) {
          r.slot_tokens[std::size_t(b)].push_back(out[i].tokens[k]);
          ++r.total_emitted;
        }
      }
    } else {
      std::vector<std::int32_t> next(steps.size(), 0);
      gen->step_slots(steps, next);
      for (std::size_t i = 0; i < steps.size(); ++i) {
        const int b = active_idx[i];
        r.slot_tokens[std::size_t(b)].push_back(next[i]);
        ++r.total_emitted;
      }
    }
  }
  r.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  r.agg_decode_tok_s = r.decode_s > 0.0 ? double(r.total_emitted) / r.decode_s : 0.0;
  r.mean_tau = r.total_rounds > 0 ? (1.0 + double(r.total_accepted) / double(r.total_rounds)) : 1.0;

  for (int b = 0; b < B; ++b) gen->release_slot(slots[std::size_t(b)]);

  if (stock_spec_ref) r.vs_stock_spec = compare_batch_slot_vectors(r.slot_tokens, *stock_spec_ref);
  if (target_ref) r.vs_target = compare_batch_slot_vectors(r.slot_tokens, *target_ref);
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string mode = "all";
    std::string model_dir;
    std::string dflash2_dir;
    std::string out_path;
    std::string ctxs_csv = "4096,16384,32768,64512";
    std::string budgets_a_csv = "256,512,1024,2048";
    std::string budgets_b_csv = "512,1024,2048";
    std::string ropes_csv = "post,compact,window";
    std::string batches_csv = "8,24";
    int max_ctx = 65536;
    int gen_tokens = 128;
    bool kv_fp8 = true;
    bool dense_fp8 = true;
    float spec_th = 0.0f;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing arg for " + a);
        return argv[++i];
      };
      if (a == "--mode") mode = next();
      else if (a == "--model-dir") model_dir = next();
      else if (a == "--dflash2-dir") dflash2_dir = next();
      else if (a == "--out") out_path = next();
      else if (a == "--ctxs") ctxs_csv = next();
      else if (a == "--budgets-a") budgets_a_csv = next();
      else if (a == "--budgets-b") budgets_b_csv = next();
      else if (a == "--ropes") ropes_csv = next();
      else if (a == "--batches") batches_csv = next();
      else if (a == "--max-ctx") max_ctx = std::stoi(next());
      else if (a == "--gen-tokens") gen_tokens = std::stoi(next());
      else if (a == "--spec-threshold") spec_th = std::stof(next());
      else if (a == "--kv-bf16") kv_fp8 = false;
      else if (a == "--no-dense-fp8") dense_fp8 = false;
      else throw std::invalid_argument("unknown flag: " + a);
    }

    const bool valid_mode = (mode == "scorer-unit" || mode == "unit" || mode == "cache-aba" || mode == "hook-a-b1" ||
                             mode == "hook-a-batch" || mode == "hook-b" || mode == "all");
    if (!valid_mode) throw std::invalid_argument("unknown --mode: " + mode);

    nlohmann::json report;
    report["mode"] = mode;
    report["max_ctx"] = max_ctx;
    report["gen_tokens"] = gen_tokens;
    report["kv_fp8"] = kv_fp8;
    report["dense_fp8"] = dense_fp8;
    report["spec_threshold"] = spec_th;

    if (mode == "scorer-unit") {
      report["scorer_unit"] = run_scorer_unit_tests();
      if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << report.dump(2) << "\n";
      }
      return 0;
    }

    if (mode == "unit" || mode == "all") {
      report["unit"] = run_unit_tests();
    }
    if (mode == "unit") {
      if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << report.dump(2) << "\n";
      }
      return 0;
    }

    if (model_dir.empty()) throw std::invalid_argument("--model-dir is required for mode=" + mode);
    const auto fmt = ingine::text::ChatFormat::load(model_dir);

    RuntimeOptions base_opt;
    base_opt.model_dir = model_dir;
    base_opt.max_ctx = max_ctx;
    base_opt.kv_fp8 = kv_fp8;
    base_opt.dense_fp8 = dense_fp8;
    base_opt.prefill_chunk = 2048;

    if (mode == "cache-aba") {
      report["cache_aba"] = run_cache_aba_test(base_opt, fmt);
      if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << report.dump(2) << "\n";
      }
      return 0;
    }

    if (mode == "hook-b" && dflash2_dir.empty()) {
      throw std::invalid_argument("--dflash2-dir is required for mode=hook-b");
    }

    const auto ctxs = parse_csv_ints(ctxs_csv);
    const auto budgets_a = parse_csv_ints(budgets_a_csv);
    const auto budgets_b = parse_csv_ints(budgets_b_csv);
    const auto ropes = parse_csv_strs(ropes_csv);
    const auto batches = parse_csv_ints(batches_csv);

    ParitySummary parity;

    if (mode == "hook-a-b1" || mode == "all") {
      std::vector<std::vector<std::int32_t>> prompts;
      for (int ctx : ctxs) {
        if (ctx + gen_tokens + 16 > max_ctx) continue;
        prompts.push_back(build_long_range_recall_prompt(fmt, ctx, 0));
      }
      const std::size_t NC = prompts.size();
      std::vector<nlohmann::json> rows(NC);
      for (std::size_t ci = 0; ci < NC; ++ci) {
        rows[ci]["ctx"] = int(prompts[ci].size());
        rows[ci]["arms"] = nlohmann::json::array();
      }
      std::vector<B1ArmMetrics> target_m(NC), stock_m(NC);
      if (NC > 0) {
        {
          auto gen = make_b1_generator(base_opt, false, "", 0, "post", spec_th);
          for (std::size_t ci = 0; ci < NC; ++ci) {
            target_m[ci] = run_b1_prompt(*gen, prompts[ci], gen_tokens, false, nullptr, nullptr);
            std::printf("  [ctx=%5zu] target        : %.2f tok/s | prefill %.1f tok/s | len=%zu\n", prompts[ci].size(),
                        target_m[ci].decode_tok_s, target_m[ci].prefill_tok_s, target_m[ci].tokens.size());
            std::fflush(stdout);
            rows[ci]["arms"].push_back(metrics_to_json("stock_target", target_m[ci], gen_tokens));
          }
        }
        {
          auto gen = make_b1_generator(base_opt, true, "", 0, "post", spec_th);
          for (std::size_t ci = 0; ci < NC; ++ci) {
            stock_m[ci] = run_b1_prompt(*gen, prompts[ci], gen_tokens, true, nullptr, &target_m[ci].tokens);
            parity.record_stock_vs_target(stock_m[ci].vs_target.exact);
            std::printf("  [ctx=%5zu] dspark_stock  : %.2f tok/s | tau=%.3f | draft=%.3fms verify=%.3fms | "
                        "vs_target=%d/%d (got=%d) %s\n",
                        prompts[ci].size(), stock_m[ci].decode_tok_s, stock_m[ci].mean_tau, stock_m[ci].mean_draft_ms,
                        stock_m[ci].mean_verify_ms, stock_m[ci].vs_target.matched, stock_m[ci].vs_target.ref_len,
                        stock_m[ci].vs_target.got_len, stock_m[ci].vs_target.exact ? "EXACT" : "DIFF!");
            std::fflush(stdout);
            rows[ci]["arms"].push_back(metrics_to_json("stock_dspark", stock_m[ci], gen_tokens));
          }
        }
        for (int b : budgets_a) {
          auto gen = make_b1_generator(base_opt, true, "", b, "post", spec_th);
          for (std::size_t ci = 0; ci < NC; ++ci) {
            const auto m_th =
                run_b1_prompt(*gen, prompts[ci], gen_tokens, true, &stock_m[ci].tokens, &target_m[ci].tokens);
            parity.record_thermal(m_th.vs_target.exact, m_th.vs_stock_spec.exact);
            std::printf("  [ctx=%5zu] dspark_th_%-4d: %.2f tok/s | tau=%.3f | draft=%.3fms verify=%.3fms | "
                        "vs_target=%d/%d (got=%d) %s | vs_stock=%d/%d (got=%d) %s\n",
                        prompts[ci].size(), b, m_th.decode_tok_s, m_th.mean_tau, m_th.mean_draft_ms,
                        m_th.mean_verify_ms, m_th.vs_target.matched, m_th.vs_target.ref_len, m_th.vs_target.got_len,
                        m_th.vs_target.exact ? "EXACT" : "DIFF!", m_th.vs_stock_spec.matched,
                        m_th.vs_stock_spec.ref_len, m_th.vs_stock_spec.got_len,
                        m_th.vs_stock_spec.exact ? "EXACT" : "DIFF!");
            std::fflush(stdout);
            rows[ci]["arms"].push_back(metrics_to_json("thermal_dspark_" + std::to_string(b), m_th, gen_tokens));
          }
        }
      }
      nlohmann::json arr = nlohmann::json::array();
      for (auto& r : rows) arr.push_back(std::move(r));
      report["hook_a_b1"] = arr;
    }

    if (mode == "hook-a-batch" || mode == "all") {
      nlohmann::json arr = nlohmann::json::array();
      for (int B : batches) {
        for (int ctx : ctxs) {
          if (ctx + gen_tokens + 16 > max_ctx) continue;
          std::vector<std::vector<std::int32_t>> prompts;
          prompts.reserve(std::size_t(B));
          for (int b = 0; b < B; ++b) prompts.push_back(build_long_range_recall_prompt(fmt, ctx, b));
          std::printf("\n=== HOOK A (Batch B=%d DSpark) ctx=%zu ===\n", B, prompts[0].size());
          std::fflush(stdout);

          nlohmann::json row;
          row["B"] = B;
          row["ctx"] = int(prompts[0].size());
          row["arms"] = nlohmann::json::array();

          const auto m_target = run_batch_arm(base_opt, B, prompts, gen_tokens, false, 0, nullptr, nullptr);
          if (m_target.skipped) {
            std::printf("  target        : SKIPPED (%s)\n", m_target.skip_reason.c_str());
            row["skipped"] = true;
            row["skip_reason"] = m_target.skip_reason;
            arr.push_back(row);
            continue;
          }
          std::printf("  target        : %.2f agg tok/s (%.2fs)\n", m_target.agg_decode_tok_s, m_target.decode_s);
          row["arms"].push_back({{"label", "stock_target"},
                                 {"agg_decode_tok_s", m_target.agg_decode_tok_s},
                                 {"decode_s", m_target.decode_s},
                                 {"total_emitted", m_target.total_emitted}});

          const auto m_stock =
              run_batch_arm(base_opt, B, prompts, gen_tokens, true, 0, nullptr, &m_target.slot_tokens);
          if (m_stock.skipped) {
            std::printf("  dspark_stock  : SKIPPED (%s)\n", m_stock.skip_reason.c_str());
            row["arms"].push_back({{"label", "stock_dspark"}, {"skipped", true}, {"skip_reason", m_stock.skip_reason}});
            arr.push_back(row);
            continue;
          }
          parity.record_stock_vs_target(m_stock.vs_target.exact);
          std::printf("  dspark_stock  : %.2f agg tok/s | tau=%.3f | vs_target=%d/%d toks (%d/%d slots) %s\n",
                      m_stock.agg_decode_tok_s, m_stock.mean_tau, m_stock.vs_target.exact_tokens,
                      m_stock.vs_target.total_tokens, m_stock.vs_target.exact_slots, m_stock.vs_target.total_slots,
                      m_stock.vs_target.exact ? "EXACT" : "DIFF!");
          row["arms"].push_back({{"label", "stock_dspark"},
                                 {"agg_decode_tok_s", m_stock.agg_decode_tok_s},
                                 {"decode_s", m_stock.decode_s},
                                 {"mean_tau", m_stock.mean_tau},
                                 {"vs_target", m_stock.vs_target.to_json()}});

          for (int tb : budgets_a) {
            const auto m_th = run_batch_arm(base_opt, B, prompts, gen_tokens, true, tb, &m_stock.slot_tokens,
                                            &m_target.slot_tokens);
            if (m_th.skipped) {
              std::printf("  dspark_th_%-4d: SKIPPED (%s)\n", tb, m_th.skip_reason.c_str());
              row["arms"].push_back({{"label", "thermal_dspark_" + std::to_string(tb)},
                                     {"skipped", true},
                                     {"skip_reason", m_th.skip_reason}});
              continue;
            }
            parity.record_thermal(m_th.vs_target.exact, m_th.vs_stock_spec.exact);
            std::printf("  dspark_th_%-4d: %.2f agg tok/s | tau=%.3f | vs_target=%d/%d (%d/%d slots) %s | "
                        "vs_stock=%d/%d (%d/%d slots) %s\n",
                        tb, m_th.agg_decode_tok_s, m_th.mean_tau, m_th.vs_target.exact_tokens,
                        m_th.vs_target.total_tokens, m_th.vs_target.exact_slots, m_th.vs_target.total_slots,
                        m_th.vs_target.exact ? "EXACT" : "DIFF!", m_th.vs_stock_spec.exact_tokens,
                        m_th.vs_stock_spec.total_tokens, m_th.vs_stock_spec.exact_slots,
                        m_th.vs_stock_spec.total_slots, m_th.vs_stock_spec.exact ? "EXACT" : "DIFF!");
            std::fflush(stdout);
            row["arms"].push_back({{"label", "thermal_dspark_" + std::to_string(tb)},
                                   {"agg_decode_tok_s", m_th.agg_decode_tok_s},
                                   {"decode_s", m_th.decode_s},
                                   {"mean_tau", m_th.mean_tau},
                                   {"vs_target", m_th.vs_target.to_json()},
                                   {"vs_stock_spec", m_th.vs_stock_spec.to_json()}});
          }
          arr.push_back(row);
        }
      }
      report["hook_a_batch"] = arr;
    }

    if ((mode == "hook-b" || mode == "all") && !dflash2_dir.empty()) {
      std::vector<std::vector<std::int32_t>> prompts;
      for (int ctx : ctxs) {
        if (ctx + gen_tokens + 16 > max_ctx) continue;
        prompts.push_back(build_long_range_recall_prompt(fmt, ctx, 0));
      }
      const std::size_t NC = prompts.size();
      std::vector<nlohmann::json> rows(NC);
      for (std::size_t ci = 0; ci < NC; ++ci) {
        rows[ci]["ctx"] = int(prompts[ci].size());
        rows[ci]["arms"] = nlohmann::json::array();
      }
      std::vector<B1ArmMetrics> target_m(NC), stock_m(NC);
      if (NC > 0) {
        {
          auto gen = make_b1_generator(base_opt, false, "", 0, "post", spec_th);
          for (std::size_t ci = 0; ci < NC; ++ci) {
            target_m[ci] = run_b1_prompt(*gen, prompts[ci], gen_tokens, false, nullptr, nullptr);
            std::printf("  [ctx=%5zu] target             : %.2f tok/s | prefill %.1f tok/s | len=%zu\n",
                        prompts[ci].size(), target_m[ci].decode_tok_s, target_m[ci].prefill_tok_s,
                        target_m[ci].tokens.size());
            std::fflush(stdout);
            rows[ci]["arms"].push_back(metrics_to_json("stock_target", target_m[ci], gen_tokens));
          }
        }
        {
          auto gen = make_b1_generator(base_opt, true, dflash2_dir, 0, "post", spec_th);
          for (std::size_t ci = 0; ci < NC; ++ci) {
            stock_m[ci] = run_b1_prompt(*gen, prompts[ci], gen_tokens, true, nullptr, &target_m[ci].tokens);
            parity.record_stock_vs_target(stock_m[ci].vs_target.exact);
            std::printf("  [ctx=%5zu] dflash2_stock      : %.2f tok/s | tau=%.3f | draft=%.3fms verify=%.3fms | "
                        "vs_target=%d/%d (got=%d) %s\n",
                        prompts[ci].size(), stock_m[ci].decode_tok_s, stock_m[ci].mean_tau, stock_m[ci].mean_draft_ms,
                        stock_m[ci].mean_verify_ms, stock_m[ci].vs_target.matched, stock_m[ci].vs_target.ref_len,
                        stock_m[ci].vs_target.got_len, stock_m[ci].vs_target.exact ? "EXACT" : "DIFF!");
            std::fflush(stdout);
            rows[ci]["arms"].push_back(metrics_to_json("stock_dflash2", stock_m[ci], gen_tokens));
          }
        }
        for (const auto& rm : ropes) {
          for (int b : budgets_b) {
            if (rm == "window" && b >= 2048) continue;
            auto gen = make_b1_generator(base_opt, true, dflash2_dir, b, rm, spec_th);
            const std::string lbl = "thermal_dflash2_" + rm + "_" + std::to_string(b);
            for (std::size_t ci = 0; ci < NC; ++ci) {
              const auto m_th =
                  run_b1_prompt(*gen, prompts[ci], gen_tokens, true, &stock_m[ci].tokens, &target_m[ci].tokens);
              parity.record_thermal(m_th.vs_target.exact, m_th.vs_stock_spec.exact);
              std::printf("  [ctx=%5zu] %-19s: %.2f tok/s | tau=%.3f (d_tau=%+.3f) | draft=%.3fms verify=%.3fms | "
                          "vs_target=%d/%d (got=%d) %s | vs_stock=%d/%d (got=%d) %s\n",
                          prompts[ci].size(), lbl.c_str(), m_th.decode_tok_s, m_th.mean_tau,
                          m_th.mean_tau - stock_m[ci].mean_tau, m_th.mean_draft_ms, m_th.mean_verify_ms,
                          m_th.vs_target.matched, m_th.vs_target.ref_len, m_th.vs_target.got_len,
                          m_th.vs_target.exact ? "EXACT" : "DIFF!", m_th.vs_stock_spec.matched,
                          m_th.vs_stock_spec.ref_len, m_th.vs_stock_spec.got_len,
                          m_th.vs_stock_spec.exact ? "EXACT" : "DIFF!");
              std::fflush(stdout);
              rows[ci]["arms"].push_back(metrics_to_json(lbl, m_th, gen_tokens));
            }
          }
        }
      }
      nlohmann::json arr = nlohmann::json::array();
      for (auto& r : rows) arr.push_back(std::move(r));
      report["hook_b"] = arr;
    }

    report["parity_summary"] = parity.to_json();
    report["all_bit_exact_parity"] = parity.all_ok();
    if (!out_path.empty()) {
      std::ofstream f(out_path);
      f << report.dump(2) << "\n";
      std::printf("\nWrote report -> %s\n", out_path.c_str());
    }
    std::printf("\nPARITY SUMMARY: stock_vs_target=%d/%d (%s) | thermal_vs_target=%d/%d (%s) | "
                "thermal_vs_stock=%d/%d (%s) | OVERALL=%s\n",
                parity.passed_stock_vs_target, parity.completed_stock_vs_target,
                parity.stock_vs_target_ok() ? "PASS" : "FAIL", parity.passed_thermal_vs_target,
                parity.completed_thermal_vs_target, parity.thermal_vs_target_ok() ? "PASS" : "FAIL",
                parity.passed_thermal_vs_stock, parity.completed_thermal_vs_stock,
                parity.thermal_vs_stock_ok() ? "PASS" : "FAIL", parity.all_ok() ? "PASS" : "FAIL");
    return parity.all_ok() ? 0 : 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eval_thermal_spec_1034 error: %s\n", e.what());
    return 1;
  }
}
