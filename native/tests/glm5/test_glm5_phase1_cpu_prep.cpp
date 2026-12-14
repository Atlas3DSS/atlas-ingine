#include "common/home_path.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_gate1_metrics.h"
#include "glm5/glm5_gguf.h"
#include "glm5/glm5_ref_cpu.h"

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ingine::glm5;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

template <typename Fn>
void expect_throw(Fn&& fn, const std::string& msg) {
  ++g_checks;
  try {
    fn();
    ++g_failures;
    std::cerr << "FAIL (expected throw): " << msg << "\n";
  } catch (const std::invalid_argument&) {
  } catch (const std::exception&) {
  }
}

struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(std::string_view suffix)
      : dir(std::filesystem::temp_directory_path() /
            ("ingine_" + std::string(suffix) + "_" + std::to_string(static_cast<long>(::getpid())))) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
  }
  ~TempDirGuard() { std::filesystem::remove_all(dir); }
};

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path maya_dir = ingine::test::home_path("dev_genius/engines/atlas-v6-refs/project-maya");
  if (const char* env = std::getenv("GLM5_MAYA_DIR"); env != nullptr && *env) maya_dir = env;
  bool require_fixtures = false;
  if (const char* env = std::getenv("GLM5_REQUIRE_FIXTURES");
      env != nullptr && (std::string_view(env) == "1" || std::string_view(env) == "true")) {
    require_fixtures = true;
  }
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--require-fixtures") {
      require_fixtures = true;
    } else if (arg == "--maya-dir" && i + 1 < argc) {
      maya_dir = argv[++i];
    } else {
      std::fprintf(stderr, "Usage: %s [--maya-dir DIR] [--require-fixtures]\n", argv[0]);
      return 2;
    }
  }

  bool missing_synth_fixtures = false;
  bool missing_big_fixtures = false;
  const Glm5Gate1Thresholds thr;

  // 1. Unit tests for Gate 1 logit parity scorer, router-margin helper, bitwise comparator, and atomic JSON.
  {
    const std::vector<float> want = {
        3.0f, 1.0f, -1.0f, 0.0f,  //
        0.5f, 4.0f, 0.0f,  -2.0f, //
    };
    const auto m_exact = compute_logit_parity(want, want, 2, 4);
    check(m_exact.non_finite_count == 0 && m_exact.kl_p99 == 0.0 && m_exact.top1_matches == 2 &&
              m_exact.top1_agreement == 1.0 && std::fabs(m_exact.min_cosine - 1.0) < 1e-12,
          "exact logits give zero KL, 1.0 top-1 agreement, and unit cosine");
    check(evaluate_gate1_logit_parity(m_exact, thr.kl_p99_max, thr.top1_min),
          "exact logits pass Gate 1 parity threshold");

    std::vector<float> near_got = want;
    near_got[0] += 1e-5f;
    near_got[5] -= 1e-5f;
    const auto m_near = compute_logit_parity(near_got, want, 2, 4);
    check(evaluate_gate1_logit_parity(m_near, thr.kl_p99_max, thr.top1_min),
          "tiny 1e-5 perturbation remains within KL < 1e-5");

    std::vector<float> nan_got = want;
    nan_got[2] = std::numeric_limits<float>::quiet_NaN();
    const auto m_nan = compute_logit_parity(nan_got, want, 2, 4);
    check(m_nan.non_finite_count == 1 && !evaluate_gate1_logit_parity(m_nan, thr.kl_p99_max, thr.top1_min),
          "NaN logit triggers non_finite_count and fails Gate 1");

    std::vector<float> big_kl_got = want;
    big_kl_got[0] = 2.0f;
    const auto m_kl = compute_logit_parity(big_kl_got, want, 2, 4);
    check(m_kl.kl_p99 >= thr.kl_p99_max && !evaluate_gate1_logit_parity(m_kl, thr.kl_p99_max, thr.top1_min),
          "KL >= 1e-5 fails Gate 1");

    std::vector<float> flip_got = want;
    flip_got[1] = 3.5f;  // flips row 0 argmax from 0 to 1
    const auto m_flip = compute_logit_parity(flip_got, want, 2, 4);
    check(m_flip.top1_matches == 1 && m_flip.mismatches.size() == 1 && m_flip.mismatches[0].pos == 0 &&
              m_flip.mismatches[0].want_argmax == 0 && m_flip.mismatches[0].got_argmax == 1 &&
              !evaluate_gate1_logit_parity(m_flip, 1.0, thr.top1_min),
          "top-1 flip below top1_min fails Gate 1 and records mismatch detail");

    expect_throw([&] { (void)compute_logit_parity(want, want, 0, 4); }, "reject n_tokens <= 0");
    expect_throw([&] { (void)compute_logit_parity(want, want, 2, 3); }, "reject mismatched tensor size");
  }

  {
    const std::vector<float> near_tie = {0.9f, 0.8f, 0.70005f, 0.70000f, 0.1f};
    const double gap_tie = min_router_boundary_gap(near_tie, 5, 3);
    check(gap_tie >= 0.0 && gap_tie < 1e-4, "min_router_boundary_gap detects < 1e-4 near-tie at k=3");

    const std::vector<float> clear_sep = {0.9f, 0.8f, 0.7f, 0.2f, 0.1f};
    const double gap_sep = min_router_boundary_gap(clear_sep, 5, 3);
    check(std::fabs(gap_sep - 0.5) < 1e-6, "min_router_boundary_gap computes exact rank k vs k+1 gap");
    check(std::isinf(min_router_boundary_gap(clear_sep, 5, 5)), "k_used == n_expert gives +inf gap");
    expect_throw([&] { (void)min_router_boundary_gap(clear_sep, 4, 2); }, "reject wrong router row size");
  }

  {
    const std::vector<float> a = {1.0f, 2.0f};
    std::vector<float> b = {1.0f, 2.0f};
    check(bitwise_equal_f32(a, b), "bitwise_equal_f32 true for identical spans");
    b[1] = std::nextafter(2.0f, 3.0f);
    check(!bitwise_equal_f32(a, b), "bitwise_equal_f32 false for 1-ULP difference");
    check(compute_max_abs_diff(a, b) > 0.0 && compute_max_abs_diff(a, b) < 1e-5, "max_abs_diff tracks 1-ULP");
    b[0] = std::numeric_limits<float>::infinity();
    check(std::isinf(compute_max_abs_diff(a, b)), "compute_max_abs_diff returns +inf on Inf");
  }

  {
    TempDirGuard tg("glm5_gate1_json");
    const std::filesystem::path jpath = tg.dir / "sub" / "gate1.json";
    nlohmann::ordered_json doc = {{"gate", "glm5_gate1"}, {"passed", true}, {"checks", 42}};
    check(write_json_atomic(jpath, doc), "write_json_atomic succeeds");
    check(std::filesystem::is_regular_file(jpath), "atomic json file created");
    std::size_t file_count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(jpath.parent_path())) {
      (void)entry;
      ++file_count;
    }
    check(file_count == 1, "write_json_atomic leaves no stale temp files");
    std::ifstream in(jpath);
    const auto parsed = nlohmann::json::parse(in);
    check(parsed.at("gate") == "glm5_gate1" && parsed.at("passed") == true, "written JSON round-trips");
    check(!write_json_atomic(std::filesystem::path{}, doc), "empty path rejected by write_json_atomic");
  }

  // 2. End-to-end Gate 1 scorer & 4 KB mutation-sensitivity check against glm5-synth.gguf.
  const std::filesystem::path synth = maya_dir / "data" / "glm5-synth.gguf";
  const std::filesystem::path dump8 = maya_dir / "data" / "glm5-synth-dumps" / "result_output.f32";
  const std::filesystem::path dump12 = maya_dir / "data" / "glm5-synth-dumps12" / "result_output.f32";

  if (!std::filesystem::is_regular_file(synth) || !std::filesystem::is_regular_file(dump8) ||
      !std::filesystem::is_regular_file(dump12)) {
    missing_synth_fixtures = true;
    std::fprintf(stderr, "SKIP/MISSING: glm5-synth fixture or dumps missing under %s\n", maya_dir.string().c_str());
    if (require_fixtures) {
      check(false, "required glm5-synth fixture or dumps missing under " + maya_dir.string());
    }
  } else {
    const Glm5GgufSet set(synth);
    const Glm5Config cfg = Glm5Config::from_gguf_metadata(set.metadata());
    const std::vector<std::int32_t> p8 = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<float> logits8 = glm5_forward_cpu(cfg, set, p8);
    const std::vector<float> oracle8 =
        read_f32_file_strict(dump8, 8 * static_cast<std::size_t>(cfg.vocab_size));
    const auto m8 = compute_logit_parity(logits8, oracle8, 8, cfg.vocab_size);
    check(evaluate_gate1_logit_parity(m8, thr.kl_p99_max, 1.0),
          "CPU oracle matches glm5-synth 8-token dump under Gate 1 scorer");

    const std::vector<std::int32_t> p12 = {1, 2, 3, 4, 5, 6, 7, 8, 98, 162, 57, 401};
    const std::vector<float> logits12 = glm5_forward_cpu(cfg, set, p12);
    const std::vector<float> oracle12 =
        read_f32_file_strict(dump12, 12 * static_cast<std::size_t>(cfg.vocab_size));
    const auto m12 = compute_logit_parity(logits12, oracle12, 12, cfg.vocab_size);
    check(evaluate_gate1_logit_parity(m12, thr.kl_p99_max, 1.0),
          "CPU oracle matches glm5-synth 12-token dump under Gate 1 scorer");

    TempDirGuard tg_mut("glm5_prep_mut4k");
    const std::filesystem::path mut_gguf = tg_mut.dir / "glm5-synth.gguf";
    std::filesystem::copy_file(synth, mut_gguf, std::filesystem::copy_options::overwrite_existing);
    {
      const auto& sh0 = set.shards().at(0);
      const std::uint64_t payload_bytes = sh0.file_size() - sh0.data_start();
      const std::uint64_t corrupt_bytes = std::min<std::uint64_t>(4096, std::max<std::uint64_t>(1, payload_bytes / 2));
      const std::uint64_t corrupt_off = sh0.data_start() + (payload_bytes / 2);
      std::fstream f(mut_gguf, std::ios::in | std::ios::out | std::ios::binary);
      check(static_cast<bool>(f), "open copied synth GGUF for 4 KB corruption");
      f.seekp(static_cast<std::streamoff>(corrupt_off), std::ios::beg);
      std::vector<char> ones(static_cast<std::size_t>(corrupt_bytes), 0x3f);
      f.write(ones.data(), static_cast<std::streamsize>(ones.size()));
      f.flush();
      check(static_cast<bool>(f), "flush 4 KB corruption to synth GGUF");
    }
    const Glm5GgufSet mut_set(mut_gguf);
    const std::vector<float> mut_logits = glm5_forward_cpu(cfg, mut_set, p8);
    const Glm5NegativeControlResult mut_ctrl =
        evaluate_negative_control_shift(mut_logits, logits8, thr.mutation_min_shift);
    check(mut_ctrl.passed,
          "4 KB mid-file weight corruption shifts finite same-sized logits > 1e-2");
  }

  // 3. Regressions for att-e163449a: strict negative controls, strict f32 reader, reference route audit,
  //    and mandatory 3-suite qualification gate.
  {
    const std::vector<float> base = {0.1f, -0.2f, 0.3f, 0.4f};
    const std::vector<float> ok_shifted = {0.1f, 0.05f, 0.3f, 0.4f};
    const auto nc_ok = evaluate_negative_control_shift(ok_shifted, base, thr.mutation_min_shift);
    check(nc_ok.passed && nc_ok.non_empty && nc_ok.same_size && nc_ok.baseline_finite && nc_ok.perturbed_finite &&
              nc_ok.shift_finite && std::fabs(nc_ok.max_abs_shift - 0.25) < 1e-6,
          "negative control accepts finite same-size shift > 0.01");

    const std::vector<float> tiny_shifted = {0.1f, -0.195f, 0.3f, 0.4f};
    const auto nc_tiny = evaluate_negative_control_shift(tiny_shifted, base, thr.mutation_min_shift);
    check(!nc_tiny.passed && nc_tiny.shift_finite, "negative control rejects finite shift <= 0.01");

    std::vector<float> nan_pert = ok_shifted;
    nan_pert[0] = std::numeric_limits<float>::quiet_NaN();
    const auto nc_nan = evaluate_negative_control_shift(nan_pert, base, thr.mutation_min_shift);
    check(!nc_nan.passed && !nc_nan.perturbed_finite && !nc_nan.shift_finite,
          "negative control rejects NaN even when another element shifted > 0.01");

    std::vector<float> inf_pert = ok_shifted;
    inf_pert[1] = std::numeric_limits<float>::infinity();
    const auto nc_inf = evaluate_negative_control_shift(inf_pert, base, thr.mutation_min_shift);
    check(!nc_inf.passed && !nc_inf.perturbed_finite && !nc_inf.shift_finite,
          "negative control rejects +Inf output instead of passing +inf > 0.01");

    std::vector<float> ninf_base = base;
    ninf_base[2] = -std::numeric_limits<float>::infinity();
    const auto nc_base_inf = evaluate_negative_control_shift(ok_shifted, ninf_base, thr.mutation_min_shift);
    check(!nc_base_inf.passed && !nc_base_inf.baseline_finite, "negative control rejects non-finite baseline");

    const std::vector<float> short_pert = {0.5f, 0.6f};
    const auto nc_short = evaluate_negative_control_shift(short_pert, base, thr.mutation_min_shift);
    check(!nc_short.passed && !nc_short.same_size && !nc_short.shift_finite,
          "negative control rejects short output instead of passing +inf > 0.01");

    const std::vector<float> empty_vec;
    const auto nc_empty = evaluate_negative_control_shift(empty_vec, base, thr.mutation_min_shift);
    check(!nc_empty.passed && !nc_empty.non_empty, "negative control rejects empty perturbed output");
    check(!evaluate_negative_control_shift(empty_vec, empty_vec, thr.mutation_min_shift).passed,
          "negative control rejects empty baseline and empty perturbed output");

    expect_throw([&] { (void)evaluate_negative_control_shift(ok_shifted, base, 0.0); },
                 "reject zero min_shift in negative control");
    expect_throw([&] {
                   (void)evaluate_negative_control_shift(ok_shifted, base, std::numeric_limits<double>::quiet_NaN());
                 },
                 "reject NaN min_shift in negative control");
  }

  {
    TempDirGuard tg_f32("glm5_prep_strict_f32");
    const std::filesystem::path p_ok = tg_f32.dir / "ok.f32";
    {
      std::ofstream out(p_ok, std::ios::binary);
      const float vals[3] = {1.25f, -2.5f, 3.75f};
      out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    const auto loaded = read_f32_file_strict(p_ok, 3);
    check(loaded.size() == 3 && loaded[0] == 1.25f && loaded[1] == -2.5f && loaded[2] == 3.75f,
          "read_f32_file_strict reads valid 12-byte oracle dump");
    check(read_f32_file_strict(p_ok).size() == 3, "read_f32_file_strict accepts valid aligned file with expected=0");
    expect_throw([&] { (void)read_f32_file_strict(p_ok, 4); },
                 "read_f32_file_strict rejects mismatched expected element count");

    const std::filesystem::path p_empty = tg_f32.dir / "empty.f32";
    { std::ofstream out(p_empty, std::ios::binary); }
    expect_throw([&] { (void)read_f32_file_strict(p_empty); }, "read_f32_file_strict rejects 0-byte file");

    for (std::size_t bad_len : {std::size_t{1}, std::size_t{3}, std::size_t{5}, std::size_t{7}}) {
      const std::filesystem::path p_bad = tg_f32.dir / ("bad_" + std::to_string(bad_len) + ".f32");
      std::ofstream out(p_bad, std::ios::binary);
      const std::vector<char> bytes(bad_len, 0x11);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      out.close();
      expect_throw([&] { (void)read_f32_file_strict(p_bad); },
                   "read_f32_file_strict rejects malformed byte count (" + std::to_string(bad_len) + ")");
    }

    const std::filesystem::path p_nan = tg_f32.dir / "nan.f32";
    {
      std::ofstream out(p_nan, std::ios::binary);
      const float vals[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
      out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    expect_throw([&] { (void)read_f32_file_strict(p_nan, 2); }, "read_f32_file_strict rejects non-finite oracle float");
    expect_throw([&] { (void)read_f32_file_strict(tg_f32.dir); }, "read_f32_file_strict rejects directory path");
    expect_throw([&] { (void)read_f32_file_strict(tg_f32.dir / "missing.f32"); },
                 "read_f32_file_strict rejects missing file");

    const std::filesystem::path p_i32 = tg_f32.dir / "ok.i32";
    {
      std::ofstream out(p_i32, std::ios::binary);
      const std::int32_t vals[3] = {4, 18, 24};
      out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    const auto i32_loaded = read_i32_file_strict(p_i32, 3);
    check(i32_loaded == std::vector<std::int32_t>{4, 18, 24}, "read_i32_file_strict reads valid 12-byte int32 file");
    expect_throw([&] { (void)read_i32_file_strict(p_i32, 2); }, "read_i32_file_strict rejects element count mismatch");
    expect_throw([&] { (void)read_i32_file_strict(p_empty); }, "read_i32_file_strict rejects 0-byte file");
    expect_throw([&] { (void)read_i32_file_strict(tg_f32.dir / "bad_3.f32"); },
                 "read_i32_file_strict rejects non-4-byte-aligned file");
    expect_throw([&] { (void)read_i32_file_strict(tg_f32.dir / "missing.i32"); },
                 "read_i32_file_strict rejects missing file");
  }

  {
    const std::vector<std::int32_t> tk_a = {3, 1, 7};
    const std::vector<std::int32_t> tk_a_perm = {7, 3, 1};
    const std::vector<std::int32_t> tk_b = {3, 2, 7};
    check(moe_expert_sets_equal(tk_a, tk_a_perm, 12, 3),
          "moe_expert_sets_equal treats permuted identical top-k expert sets as equal");
    check(!moe_expert_sets_equal(tk_a, tk_b, 12, 3), "moe_expert_sets_equal detects expert ID divergence");
    expect_throw([&] { (void)moe_expert_sets_equal(std::vector<std::int32_t>{3, 3, 7}, tk_a, 12, 3); },
                 "moe_expert_sets_equal rejects duplicate expert IDs");
    expect_throw([&] { (void)moe_expert_sets_equal(std::vector<std::int32_t>{3, 12, 7}, tk_a, 12, 3); },
                 "moe_expert_sets_equal rejects out-of-range expert IDs");

    // Small GPU/ref boundary gap with identical expert sets is an observation ONLY, not route divergence.
    const std::vector<float> ref_sc_obs = {0.0f, 0.8f, 0.7000000f, 0.9f, 0.0f, 0.0f, 0.0f, 0.7000001f};
    const std::vector<float> ref_sc_wide = {0.0f, 0.8f, 0.70f, 0.9f, 0.0f, 0.0f, 0.0f, 0.75f};
    const std::vector<Glm5RouteLayerTrace> obs_only = {
        Glm5RouteLayerTrace{3, true, 1e-7, 1e-7, tk_a, tk_a_perm, ref_sc_obs, ref_sc_obs},
        Glm5RouteLayerTrace{4, true, 0.05, 0.05, tk_a, tk_a, ref_sc_wide, ref_sc_wide},
    };
    const auto audit_obs = audit_moe_route_divergence(10, obs_only, thr.router_boundary_margin_max);
    check(!audit_obs.route_diverged && !audit_obs.explained_by_boundary &&
              audit_obs.explanation_status == "unexplained_no_route_divergence" &&
              audit_obs.min_gpu_boundary_layer == 3 && audit_obs.min_gpu_boundary_gap_all_layers < 1e-6,
          "tiny GPU-side boundary gap with matching reference expert IDs does not pass as route divergence");

    // Genuine expert flip at wide reference boundary >= 1e-4 cannot be masked by tiny GPU gap or tiny downstream gap.
    const std::vector<float> wide_ref_sc = {0.0f, 0.90f, 0.60f, 0.80f, 0.0f, 0.0f, 0.0f, 0.70f};
    const std::vector<float> wide_gpu_sc = {0.0f, 0.599995f, 0.60f, 0.80f, 0.0f, 0.0f, 0.0f, 0.70f};
    const std::vector<float> tight_ref_sc = {0.0f, 0.70005f, 0.70000f, 0.90f, 0.0f, 0.0f, 0.0f, 0.80f};
    const std::vector<float> tight_gpu_sc = {0.0f, 0.70000f, 0.70004f, 0.90f, 0.0f, 0.0f, 0.0f, 0.80f};
    const std::vector<Glm5RouteLayerTrace> wide_flip = {
        Glm5RouteLayerTrace{3, false, 0.10, 5e-6, tk_b, tk_a, wide_ref_sc, wide_gpu_sc},
        Glm5RouteLayerTrace{4, false, 5e-5, 4e-5, tk_b, tk_a, tight_ref_sc, tight_gpu_sc},
    };
    const auto audit_wide = audit_moe_route_divergence(11, wide_flip, thr.router_boundary_margin_max);
    check(audit_wide.route_diverged && audit_wide.first_divergent_layer == 3 && !audit_wide.explained_by_boundary &&
              audit_wide.explanation_status == "unexplained_non_boundary_exchange",
          "wide reference gap at first divergent layer fails route-boundary justification even when GPU gap is tiny");

    // Genuine earliest expert flip with narrow reference boundary < 1e-4 passes audit when both sets match scores.
    const std::vector<Glm5RouteLayerTrace> true_flip = {
        Glm5RouteLayerTrace{3, true, 0.1, 0.1, tk_a, tk_a, wide_ref_sc, wide_ref_sc},
        Glm5RouteLayerTrace{4, false, 5e-5, 4e-5, tk_b, tk_a, tight_ref_sc, tight_gpu_sc},
        Glm5RouteLayerTrace{5, false, 0.2, 0.2, tk_b, tk_a, wide_ref_sc, wide_gpu_sc},
    };
    const auto audit_true = audit_moe_route_divergence(12, true_flip, thr.router_boundary_margin_max);
    check(audit_true.route_diverged && audit_true.first_divergent_layer == 4 && audit_true.explained_by_boundary &&
              audit_true.first_divergent_ref_set_valid && audit_true.first_divergent_gpu_set_valid &&
              audit_true.explanation_status == "explained_boundary_exchange",
          "verified GPU-vs-reference expert flip at < 1e-4 reference boundary passes route-divergence audit");

    // Regression (att-27105184): far-substitution & score-row validation.
    const std::vector<float> exact_ref_scores = {0.90f, 0.70002f, 0.70000f, 0.20f};
    const std::vector<std::int32_t> exact_ref_topk = {0, 1};
    check(moe_topk_valid_for_scores(exact_ref_topk, exact_ref_scores, 4, 2),
          "moe_topk_valid_for_scores accepts valid {0,1} for [0.90,0.70002,0.70000,0.20]");
    check(!moe_topk_valid_for_scores(std::vector<std::int32_t>{0, 2}, exact_ref_scores, 4, 2),
          "moe_topk_valid_for_scores rejects {0,2} for [0.90,0.70002,0.70000,0.20]");
    check(!moe_topk_valid_for_scores(std::vector<std::int32_t>{0, 0}, exact_ref_scores, 4, 2),
          "moe_topk_valid_for_scores rejects duplicate expert ID");

    // Boundary swap {0,1} -> {0,2} with valid GPU scores where rank-2 and rank-3 swapped (~2e-5 <= 1e-4)
    {
      const std::vector<float> valid_gpu_swap = {0.90f, 0.70000f, 0.70002f, 0.20f};
      const std::vector<Glm5RouteLayerTrace> swap_1_2 = {Glm5RouteLayerTrace{
          15, false, min_router_boundary_gap(exact_ref_scores, 4, 2), min_router_boundary_gap(valid_gpu_swap, 4, 2),
          std::vector<std::int32_t>{0, 2}, exact_ref_topk, exact_ref_scores, valid_gpu_swap}};
      const auto a_1_2 = audit_moe_route_divergence(250, swap_1_2, thr.router_boundary_margin_max);
      check(a_1_2.explained_by_boundary && a_1_2.first_divergent_ref_set_valid && a_1_2.first_divergent_gpu_set_valid &&
                a_1_2.first_divergent_leaving_ids == std::vector<std::int32_t>{1} &&
                a_1_2.first_divergent_entering_ids == std::vector<std::int32_t>{2} &&
                a_1_2.first_divergent_actual_exchange_ref_gap < thr.router_boundary_margin_max &&
                a_1_2.explanation_status == "explained_boundary_exchange",
            "boundary swap 1->2 (gap ~2e-5) with valid score rows passes as explained_boundary_exchange");
    }

    // Far substitution {0,1} -> {0,3}: global K/K+1 gap is ~2e-5 (<1e-4), but actual exchange is 0.50002!
    {
      const std::vector<float> valid_gpu_far = {0.90f, 0.20f, 0.19f, 0.70f};
      const std::vector<Glm5RouteLayerTrace> swap_1_3 = {Glm5RouteLayerTrace{
          15, false, min_router_boundary_gap(exact_ref_scores, 4, 2), min_router_boundary_gap(valid_gpu_far, 4, 2),
          std::vector<std::int32_t>{0, 3}, exact_ref_topk, exact_ref_scores, valid_gpu_far}};
      const auto a_1_3 = audit_moe_route_divergence(250, swap_1_3, thr.router_boundary_margin_max);
      check(a_1_3.route_diverged && !a_1_3.explained_by_boundary && a_1_3.first_divergent_ref_set_valid &&
                a_1_3.first_divergent_gpu_set_valid &&
                a_1_3.first_divergent_leaving_ids == std::vector<std::int32_t>{1} &&
                a_1_3.first_divergent_entering_ids == std::vector<std::int32_t>{3} &&
                a_1_3.first_divergent_ref_gap < thr.router_boundary_margin_max &&
                std::fabs(a_1_3.first_divergent_actual_exchange_ref_gap - 0.50002) < 1e-4 &&
                a_1_3.explanation_status == "unexplained_non_boundary_exchange",
            "far substitution 1->3 (exchange 0.50002 despite K/K+1 2e-5) rejected as unexplained_non_boundary_exchange");
    }

    // Unsupported GPU topk {0,2} paired with GPU score row that prefers {0,1}
    {
      const std::vector<Glm5RouteLayerTrace> bad_gpu_set = {Glm5RouteLayerTrace{
          15, false, min_router_boundary_gap(exact_ref_scores, 4, 2), min_router_boundary_gap(exact_ref_scores, 4, 2),
          std::vector<std::int32_t>{0, 2}, exact_ref_topk, exact_ref_scores, exact_ref_scores}};
      const auto a_bad = audit_moe_route_divergence(250, bad_gpu_set, thr.router_boundary_margin_max);
      check(a_bad.route_diverged && !a_bad.explained_by_boundary && a_bad.first_divergent_ref_set_valid &&
                !a_bad.first_divergent_gpu_set_valid &&
                a_bad.explanation_status == "unexplained_invalid_topk_vs_scores",
            "unsupported GPU topk vs its score row rejected as unexplained_invalid_topk_vs_scores");
    }

    // Missing biased score rows fail closed
    {
      const std::vector<Glm5RouteLayerTrace> no_scores = {
          Glm5RouteLayerTrace{15, false, 2e-5, 2e-5, std::vector<std::int32_t>{0, 2}, exact_ref_topk}};
      const auto a_empty = audit_moe_route_divergence(250, no_scores, thr.router_boundary_margin_max);
      check(!a_empty.explained_by_boundary &&
                a_empty.explanation_status == "unexplained_invalid_topk_vs_scores",
            "missing biased score rows fail closed as unexplained_invalid_topk_vs_scores");
    }

    const Glm5SuiteRunState s_ok{true, false, true};
    const Glm5SuiteRunState s_skip{false, true, false};
    const Glm5SuiteRunState s_fail{true, false, false};
    check(evaluate_gate1_qualification(s_ok, s_ok, s_ok, 0, 0).qualified,
          "qualification passes when all 3 suites ran and passed");
    check(!evaluate_gate1_qualification(s_ok, s_skip, s_ok, 0, 0).qualified,
          "qualification fails closed when Suite 2 (synth) is skipped");
    check(!evaluate_gate1_qualification(s_ok, s_ok, s_skip, 0, 0).qualified,
          "qualification fails closed when Suite 3 (big) is skipped");
    check(!evaluate_gate1_qualification(s_ok, s_fail, s_ok, 0, 0).qualified,
          "qualification fails closed when any suite fails");
    check(!evaluate_gate1_qualification(s_ok, s_ok, s_ok, 1, 0).qualified,
          "qualification fails closed when total_failures > 0");
    check(!evaluate_gate1_qualification(s_ok, s_ok, s_ok, 0, 15).qualified,
          "qualification fails closed on stop signal");
  }

  // 4. Regressions for att-7d697201: hash-bound companion oracle route trace, complete 42-layer
  //    replayable mismatch qualification (including GPU/C++ agreement), real pos=250 positive + far-swap
  //    negative, and fail-closed binding/completeness/score-row checks.
  {
    auto write_bin_raw = [](const std::filesystem::path& p, const void* data, std::size_t nbytes) {
      std::ofstream out(p, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
      out.flush();
    };

    // 4a. Real pinned glm5-big companion trace + pos=250 C++ replay qualification
#ifdef GLM5_TEST_FIXTURES_DIR
    const std::filesystem::path fix_dir = std::filesystem::path(GLM5_TEST_FIXTURES_DIR) / "glm5_big_oracle_routes";
    const std::filesystem::path man_path = fix_dir / "manifest.json";
    const std::filesystem::path cpp_replay_json_path = fix_dir / "cpp_pos250_replay.json";
    const std::filesystem::path big_dump = maya_dir / "data" / "glm5-big-dumps" / "result_output.f32";

    check(std::filesystem::is_regular_file(man_path), "pinned glm5_big_oracle_routes/manifest.json exists");
    check(std::filesystem::is_regular_file(cpp_replay_json_path),
          "pinned glm5_big_oracle_routes/cpp_pos250_replay.json exists");

    if (!std::filesystem::is_regular_file(big_dump)) {
      missing_big_fixtures = true;
      std::fprintf(stderr, "SKIP/MISSING: glm5-big golden dump missing at %s\n", big_dump.string().c_str());
      if (require_fixtures) {
        check(false, "required glm5-big golden dump missing at " + big_dump.string());
      }
    } else if (std::filesystem::is_regular_file(man_path) && std::filesystem::is_regular_file(cpp_replay_json_path)) {
      Glm5Config cfg_big;
      cfg_big.model_name = "glm5-synth";
      cfg_big.n_embd = 256;
      cfg_big.n_layers = 45;
      cfg_big.vocab_size = 512;
      cfg_big.n_head = 8;
      cfg_big.kda_head_dim = 32;
      cfg_big.kda_num_heads = 8;
      cfg_big.q_lora_rank = 256;
      cfg_big.kv_lora_rank = 128;
      cfg_big.qk_nope_head_dim = 64;
      cfg_big.v_head_dim = 64;
      cfg_big.n_expert = 32;
      cfg_big.n_expert_used = 8;
      cfg_big.n_expert_shared = 1;
      cfg_big.n_layer_dense_lead = 3;
      cfg_big.n_ff = 512;
      cfg_big.n_ff_exp_per_layer.assign(45, 256);
      cfg_big.n_head_kv_per_layer.resize(45);
      for (int il = 0; il < 45; ++il) cfg_big.n_head_kv_per_layer[static_cast<std::size_t>(il)] = (il % 4 == 3) ? 1 : 0;

      std::vector<std::int32_t> tokens512(512);
      for (int i = 0; i < 512; ++i) tokens512[static_cast<std::size_t>(i)] = (i % 511) + 1;
      const auto want512 = read_f32_file_strict(big_dump, 512 * 512);
      check(sha256_to_hex(sha256_bytes(want512.data(), want512.size() * sizeof(float))) == kPinnedGlm5BigGoldenSha256,
            "result_output.f32 matches pinned golden SHA-256");

      const auto oracle_trace = load_and_verify_oracle_route_trace(
          man_path, cfg_big, kPinnedGlm5BigGgufSha256, tokens512, want512, kPinnedGlm5BigOracleTraceManifestSha256);
      check(oracle_trace.golden_logits_sha256 == kPinnedGlm5BigGoldenSha256 &&
                oracle_trace.oracle_vs_golden_top1_matches == 512 &&
                oracle_trace.verified_rows == static_cast<std::size_t>(42 * 512) &&
                oracle_trace.oracle_argmax.at(250) == 378,
            "pinned glm5-big companion oracle trace verifies 512/512 golden argmaxes and all 21,504 route rows");

      // Hash-binding negative checks on real companion trace
      expect_throw(
          [&] {
            (void)load_and_verify_oracle_route_trace(
                man_path, cfg_big, "0000000000000000000000000000000000000000000000000000000000000000", tokens512,
                want512, kPinnedGlm5BigOracleTraceManifestSha256);
          },
          "oracle trace rejects mismatched fixture GGUF SHA-256");
      {
        auto bad_want = want512;
        bad_want[0] += 0.001f;
        expect_throw(
            [&] {
              (void)load_and_verify_oracle_route_trace(man_path, cfg_big, kPinnedGlm5BigGgufSha256, tokens512, bad_want,
                                                       kPinnedGlm5BigOracleTraceManifestSha256);
            },
            "oracle trace rejects mutated golden_logits");
      }
      {
        auto bad_toks = tokens512;
        bad_toks[250] += 1;
        expect_throw(
            [&] {
              (void)load_and_verify_oracle_route_trace(man_path, cfg_big, kPinnedGlm5BigGgufSha256, bad_toks, want512,
                                                       kPinnedGlm5BigOracleTraceManifestSha256);
            },
            "oracle trace rejects mutated token sequence");
      }
      expect_throw(
          [&] {
            (void)load_and_verify_oracle_route_trace(
                man_path, cfg_big, kPinnedGlm5BigGgufSha256, tokens512, want512,
                "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff");
          },
          "oracle trace rejects mismatched manifest SHA-256 pin");
      expect_throw(
          [&] {
            (void)load_and_verify_oracle_route_trace(man_path, cfg_big, kPinnedGlm5BigGgufSha256, tokens512, want512, "");
          },
          "oracle trace rejects empty manifest SHA-256 pin");

      // Relocated manifest pin & non-canonical explicit pin regressions (att-d7709058)
      check(resolve_oracle_trace_manifest_pin(kPinnedGlm5BigGgufSha256, "") == kPinnedGlm5BigOracleTraceManifestSha256,
            "resolve_oracle_trace_manifest_pin preserves canonical pin when expected pin omitted");
      expect_throw(
          [&] {
            (void)resolve_oracle_trace_manifest_pin(
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "");
          },
          "resolve_oracle_trace_manifest_pin rejects non-canonical fixture without explicit manifest pin");
      {
        TempDirGuard tg_reloc("glm5_reloc_ora");
        for (const char* fname : {"manifest.json", "oracle_argmax.i32", "oracle_topk.i32", "oracle_probs_biased.f32"}) {
          std::filesystem::copy_file(fix_dir / fname, tg_reloc.dir / fname,
                                     std::filesystem::copy_options::overwrite_existing);
        }
        const auto reloc_pin = resolve_oracle_trace_manifest_pin(kPinnedGlm5BigGgufSha256, "");
        const auto reloc_ok = load_and_verify_oracle_route_trace(
            tg_reloc.dir / "manifest.json", cfg_big, kPinnedGlm5BigGgufSha256, tokens512, want512, reloc_pin);
        check(reloc_ok.verified_rows == static_cast<std::size_t>(42 * 512),
              "relocated exact-byte canonical fixture passes with preserved canonical manifest pin");

        // Reserialize with extra whitespace: identical JSON values & hashes, different manifest bytes
        std::ifstream m_in(tg_reloc.dir / "manifest.json");
        const nlohmann::json m_parsed = nlohmann::json::parse(m_in);
        m_in.close();
        {
          std::ofstream m_out(tg_reloc.dir / "manifest.json", std::ios::trunc);
          m_out << m_parsed.dump(4) << "\n";
        }
        expect_throw(
            [&] {
              const auto p = resolve_oracle_trace_manifest_pin(kPinnedGlm5BigGgufSha256, "");
              (void)load_and_verify_oracle_route_trace(
                  tg_reloc.dir / "manifest.json", cfg_big, kPinnedGlm5BigGgufSha256, tokens512, want512, p);
            },
            "relocated canonical fixture rejects whitespace-reserialized manifest via preserved canonical pin");
      }

      // Load real C++ pos=250 replay fixture and construct prefix_len=251 Glm5ForwardTrace
      std::ifstream cr_in(cpp_replay_json_path);
      const nlohmann::json cr_json = nlohmann::json::parse(cr_in);
      const std::filesystem::path cpp_tk_path = fix_dir / "cpp_pos250_topk.i32";
      const std::filesystem::path cpp_sc_path = fix_dir / "cpp_pos250_probs_biased.f32";
      const std::filesystem::path cpp_lg_path = fix_dir / "cpp_pos250_logits.f32";
      check(sha256_to_hex(sha256_file(cpp_tk_path)) == cr_json.at("topk_sha256").get<std::string>() &&
                sha256_to_hex(sha256_file(cpp_sc_path)) == cr_json.at("probs_biased_sha256").get<std::string>() &&
                sha256_to_hex(sha256_file(cpp_lg_path)) == cr_json.at("logits_sha256").get<std::string>(),
            "cpp_pos250 replay binary files match pinned SHA-256 digests");
      const auto cpp_tk_250 = read_i32_file_strict(cpp_tk_path, 42 * 8);
      const auto cpp_sc_250 = read_f32_file_strict(cpp_sc_path, 42 * 32);
      const auto cpp_logits_250 = read_f32_file_strict(cpp_lg_path, 512);
      check(static_cast<int>(std::max_element(cpp_logits_250.begin(), cpp_logits_250.end()) - cpp_logits_250.begin()) == 421,
            "pinned cpp_pos250_logits.f32 argmax equals 421");

      constexpr int kPrefixLen = 251;
      constexpr int kPos = 250;
      Glm5ForwardTrace base_trace;
      for (int idx = 0; idx < 42; ++idx) {
        const int il = 3 + idx;
        std::vector<std::int32_t> tk_seam(static_cast<std::size_t>(kPrefixLen) * 8, 0);
        std::vector<float> sc_seam(static_cast<std::size_t>(kPrefixLen) * 32, 0.0f);
        std::copy(cpp_tk_250.begin() + static_cast<std::ptrdiff_t>(idx * 8),
                  cpp_tk_250.begin() + static_cast<std::ptrdiff_t>((idx + 1) * 8),
                  tk_seam.begin() + static_cast<std::ptrdiff_t>(kPos * 8));
        std::copy(cpp_sc_250.begin() + static_cast<std::ptrdiff_t>(idx * 32),
                  cpp_sc_250.begin() + static_cast<std::ptrdiff_t>((idx + 1) * 32),
                  sc_seam.begin() + static_cast<std::ptrdiff_t>(kPos * 32));
        base_trace.int_seams["ffn_moe_topk-" + std::to_string(il)] = std::move(tk_seam);
        base_trace.seams["ffn_moe_probs_biased-" + std::to_string(il)] = std::move(sc_seam);
      }

      const Glm5Top1Mismatch mm_250{
          kPos,
          cr_json.at("got_argmax").get<std::int32_t>(),
          cr_json.at("want_argmax").get<std::int32_t>(),
          cr_json.at("want_top1_margin").get<double>(),
          cr_json.at("got_margin").get<double>(),
          cr_json.at("kl").get<double>(),
      };

      // Positive: real pos=250 L15 boundary flip 24->7 + causal token 421 passes qualification with complete 42-layer JSON
      {
        std::vector<float> got_421 = want512;
        std::copy(cpp_logits_250.begin(), cpp_logits_250.end(),
                  got_421.begin() + static_cast<std::ptrdiff_t>(kPos * 512));
        const auto p_421 = compute_logit_parity(got_421, want512, 512, 512);
        check(evaluate_gate1_logit_parity(p_421, thr.kl_p99_max, thr.top1_min) && p_421.mismatches.size() == 1 &&
                  p_421.mismatches[0].pos == kPos && p_421.mismatches[0].got_argmax == 421 &&
                  p_421.mismatches[0].want_argmax == 378,
              "paired 421 replay matches expected 511/512 parity with sole pos=250 mismatch 421 vs 378");

        const auto rec_pos = qualify_suite3_mismatch(cfg_big, p_421.mismatches[0], oracle_trace, base_trace, kPrefixLen,
                                                     &base_trace, 421, thr.router_boundary_margin_max,
                                                     cpp_logits_250, cpp_logits_250, thr.kl_p99_max);
        check(rec_pos.qualified && rec_pos.output_causality_verified &&
                  rec_pos.output_causality_status == "verified_by_route_matched_cpp_reference" &&
                  rec_pos.qualification_reason == "ok" && rec_pos.gpu_vs_cpp_logits_checked &&
                  rec_pos.gpu_vs_cpp_logit_kl < thr.kl_p99_max && rec_pos.trace_complete &&
                  rec_pos.oracle_argmax == 378 && rec_pos.oracle_matches_golden_argmax &&
                  rec_pos.cpp_ref_argmax == 421 && rec_pos.gpu_matches_cpp_ref_argmax &&
                  rec_pos.oracle_audit.expected_layer_count == 42 &&
                  rec_pos.oracle_audit.checked_layer_count == 42 && rec_pos.oracle_audit.all_layers_checked &&
                  rec_pos.oracle_audit.valid_ref_layer_count == 42 &&
                  rec_pos.oracle_audit.valid_gpu_layer_count == 42 &&
                  rec_pos.oracle_audit.first_divergent_layer == 15 &&
                  rec_pos.oracle_audit.first_divergent_leaving_ids == std::vector<std::int32_t>{24} &&
                  rec_pos.oracle_audit.first_divergent_entering_ids == std::vector<std::int32_t>{7} &&
                  rec_pos.oracle_audit.first_divergent_ref_gap < thr.router_boundary_margin_max &&
                  rec_pos.oracle_audit.first_divergent_actual_exchange_ref_gap < thr.router_boundary_margin_max &&
                  rec_pos.oracle_audit.explanation_status == "explained_boundary_exchange" &&
                  rec_pos.gpu_vs_cpp_equal_layer_count == 42 &&
                  rec_pos.gpu_vs_cpp_audit.divergent_layer_count == 0 && rec_pos.layers.size() == 42,
              "real pos=250 L15 boundary flip (24->7) + causal token 421 qualifies with 42/42 checked layers and 42/42 GPU/C++ agreement");

        const auto j_pos = mismatch_qualification_json(rec_pos);
        check(j_pos.at("comparator_source") == "hash_bound_oracle_route_trace" &&
                  j_pos.at("output_causality_verified") == true &&
                  j_pos.at("output_causality_status") == "verified_by_route_matched_cpp_reference" &&
                  j_pos.at("qualification_reason") == "ok" && j_pos.at("checked_layer_count") == 42 &&
                  j_pos.at("all_layers_checked") == true &&
                  j_pos.at("gpu_vs_cpp_agreement").at("equal_layer_count") == 42 &&
                  j_pos.at("gpu_vs_cpp_agreement").at("logits_checked") == true &&
                  j_pos.at("layers").size() == 42 && j_pos.at("layers").at(0).at("layer") == 3 &&
                  j_pos.at("layers").at(0).at("oracle_vs_gpu_sets_equal") == true &&
                  j_pos.at("layers").at(0).at("gpu_vs_cpp_sets_equal") == true &&
                  j_pos.at("layers").at(0).at("gpu_topk").size() == 8 &&
                  j_pos.at("layers").at(0).at("gpu_biased_scores").size() == 32 &&
                  j_pos.at("layers").at(12).at("layer") == 15 &&
                  j_pos.at("layers").at(12).at("oracle_vs_gpu_sets_equal") == false,
              "mismatch_qualification_json records complete 42-layer replayable rows and output causality fields");
      }

      // Paired negative (att-d7709058): post-router logit swap 421 <-> 17 with identical 42 routes MUST fail closed
      {
        std::vector<float> bad_17_row = cpp_logits_250;
        std::swap(bad_17_row[421], bad_17_row[17]);
        std::vector<float> got_17 = want512;
        std::copy(bad_17_row.begin(), bad_17_row.end(),
                  got_17.begin() + static_cast<std::ptrdiff_t>(kPos * 512));
        const auto p_17 = compute_logit_parity(got_17, want512, 512, 512);
        check(evaluate_gate1_logit_parity(p_17, thr.kl_p99_max, thr.top1_min) && p_17.mismatches.size() == 1 &&
                  p_17.mismatches[0].pos == kPos && p_17.mismatches[0].got_argmax == 17 &&
                  p_17.mismatches[0].want_argmax == 378,
              "injected post-router swap 421<->17 still passes aggregate 511/512 parity as negative test setup");

        const auto rec_17_id_only = qualify_suite3_mismatch(cfg_big, p_17.mismatches[0], oracle_trace, base_trace,
                                                            kPrefixLen, &base_trace, 421, thr.router_boundary_margin_max);
        const auto rec_17_full = qualify_suite3_mismatch(cfg_big, p_17.mismatches[0], oracle_trace, base_trace,
                                                         kPrefixLen, &base_trace, 421, thr.router_boundary_margin_max,
                                                         bad_17_row, cpp_logits_250, thr.kl_p99_max);
        check(!rec_17_id_only.qualified && !rec_17_id_only.output_causality_verified &&
                  !rec_17_id_only.gpu_matches_cpp_ref_argmax && rec_17_id_only.gpu_vs_cpp_equal_layer_count == 42 &&
                  rec_17_id_only.oracle_audit.explained_by_boundary &&
                  rec_17_id_only.output_causality_status ==
                      "unexplained_output_diverges_from_route_matched_cpp_reference",
              "post-router token 17 fails closed even without logit rows despite valid L15 route boundary");
        check(!rec_17_full.qualified && !rec_17_full.output_causality_verified &&
                  rec_17_full.gpu_vs_cpp_logits_checked &&
                  rec_17_full.output_causality_status ==
                      "unexplained_output_diverges_from_route_matched_cpp_reference",
              "post-router token 17 fails closed with full logit-row causality check");
        const auto j_17 = mismatch_qualification_json(rec_17_full);
        check(j_17.at("qualified") == false && j_17.at("output_causality_verified") == false &&
                  j_17.at("got_argmax") == 17 && j_17.at("cpp_ref_argmax") == 421,
              "mismatch_qualification_json records qualified=false for post-router output token 17");
      }

      // Post-router non-top1 logit corruption (same argmax 421, identical 42 routes, KL >= 1e-5) fails closed
      {
        std::vector<float> bad_non_top1 = cpp_logits_250;
        bad_non_top1[17] += 0.5f;
        const int am = static_cast<int>(std::max_element(bad_non_top1.begin(), bad_non_top1.end()) - bad_non_top1.begin());
        const auto rec_kl = qualify_suite3_mismatch(cfg_big, mm_250, oracle_trace, base_trace, kPrefixLen, &base_trace,
                                                    421, thr.router_boundary_margin_max, bad_non_top1, cpp_logits_250,
                                                    thr.kl_p99_max);
        check(am == 421 && !rec_kl.qualified && !rec_kl.output_causality_verified &&
                  rec_kl.gpu_vs_cpp_logits_checked && rec_kl.gpu_vs_cpp_logit_kl >= thr.kl_p99_max &&
                  rec_kl.output_causality_status == "unexplained_output_diverges_from_route_matched_cpp_reference",
              "same-argmax post-router logit corruption (KL >= 1e-5) fails closed");
      }

      // Missing routed C++ reference fails closed
      {
        const auto rec_no_cpp = qualify_suite3_mismatch(cfg_big, mm_250, oracle_trace, base_trace, kPrefixLen, nullptr,
                                                        -1, thr.router_boundary_margin_max);
        check(!rec_no_cpp.qualified && !rec_no_cpp.output_causality_verified &&
                  rec_no_cpp.oracle_audit.explained_by_boundary &&
                  rec_no_cpp.output_causality_status == "unverified_missing_routed_reference",
              "missing routed C++ reference fails closed as unverified_missing_routed_reference");
      }

      // GPU routes diverging from C++ at L16 fails output causality even when L15 matches 24->7
      {
        Glm5ForwardTrace l16_div = base_trace;
        auto& tk16 = l16_div.int_seams.at("ffn_moe_topk-16");
        auto& sc16 = l16_div.seams.at("ffn_moe_probs_biased-16");
        bool sel_mask[32] = {};
        int min_k = 0;
        for (int k = 0; k < 8; ++k) {
          const int id = tk16[static_cast<std::size_t>(kPos * 8 + k)];
          sel_mask[id] = true;
          if (sc16[static_cast<std::size_t>(kPos * 32 + id)] <
              sc16[static_cast<std::size_t>(kPos * 32 + tk16[static_cast<std::size_t>(kPos * 8 + min_k)])]) {
            min_k = k;
          }
        }
        int alt = -1;
        for (int e = 0; e < 32; ++e) {
          if (!sel_mask[e]) {
            alt = e;
            break;
          }
        }
        const int drop = tk16[static_cast<std::size_t>(kPos * 8 + min_k)];
        tk16[static_cast<std::size_t>(kPos * 8 + min_k)] = alt;
        sc16[static_cast<std::size_t>(kPos * 32 + alt)] = sc16[static_cast<std::size_t>(kPos * 32 + drop)] + 0.01f;
        const auto rec_div = qualify_suite3_mismatch(cfg_big, mm_250, oracle_trace, l16_div, kPrefixLen, &base_trace,
                                                     421, thr.router_boundary_margin_max);
        check(alt >= 0 && !rec_div.qualified && !rec_div.output_causality_verified &&
                  rec_div.oracle_audit.explained_by_boundary && rec_div.gpu_vs_cpp_equal_layer_count == 41 &&
                  rec_div.output_causality_status == "unverified_gpu_routes_diverge_from_cpp_reference",
              "GPU-vs-C++ route divergence at L16 fails closed as unverified_gpu_routes_diverge_from_cpp_reference");
      }

      // Far-swap negative at real pos=250 L15: swap 24 -> 8 (oracle score gap ~0.599 >> 1e-4) while L15 cutoff gap is 2.38e-7
      {
        Glm5ForwardTrace far_trace = base_trace;
        auto& tk15 = far_trace.int_seams.at("ffn_moe_topk-15");
        auto& sc15 = far_trace.seams.at("ffn_moe_probs_biased-15");
        bool replaced = false;
        for (int k = 0; k < 8; ++k) {
          if (tk15[static_cast<std::size_t>(kPos * 8 + k)] == 7) {
            tk15[static_cast<std::size_t>(kPos * 8 + k)] = 8;
            replaced = true;
            break;
          }
        }
        sc15[static_cast<std::size_t>(kPos * 32 + 8)] = 0.6772f;
        const auto rec_far = qualify_suite3_mismatch(cfg_big, mm_250, oracle_trace, far_trace, kPrefixLen, &base_trace,
                                                     421, thr.router_boundary_margin_max);
        check(replaced && !rec_far.qualified && rec_far.oracle_audit.all_layers_checked &&
                  rec_far.oracle_audit.checked_layer_count == 42 && rec_far.oracle_audit.first_divergent_layer == 15 &&
                  rec_far.oracle_audit.first_divergent_ref_set_valid &&
                  rec_far.oracle_audit.first_divergent_gpu_set_valid &&
                  rec_far.oracle_audit.first_divergent_ref_gap < thr.router_boundary_margin_max &&
                  rec_far.oracle_audit.first_divergent_actual_exchange_ref_gap > 0.5 &&
                  rec_far.oracle_audit.first_divergent_leaving_ids == std::vector<std::int32_t>{24} &&
                  rec_far.oracle_audit.first_divergent_entering_ids == std::vector<std::int32_t>{8} &&
                  rec_far.oracle_audit.explanation_status == "unexplained_non_boundary_exchange",
              "real pos=250 L15 far substitution (24->8, ~0.599 oracle gap) fails closed despite tiny K/K+1 cutoff gap");
      }

      // Incomplete layer trace negative (41/42 layers: drop layer 44)
      {
        Glm5ForwardTrace inc_trace = base_trace;
        inc_trace.int_seams.erase("ffn_moe_topk-44");
        const auto rec_inc = qualify_suite3_mismatch(cfg_big, mm_250, oracle_trace, inc_trace, kPrefixLen, &base_trace,
                                                     421, thr.router_boundary_margin_max);
        check(!rec_inc.qualified && !rec_inc.trace_complete && rec_inc.oracle_audit.expected_layer_count == 42 &&
                  rec_inc.oracle_audit.checked_layer_count == 41 && !rec_inc.oracle_audit.all_layers_checked &&
                  rec_inc.oracle_audit.explanation_status == "unexplained_incomplete_layer_trace",
              "incomplete 41/42 layer trace fails closed as unexplained_incomplete_layer_trace");
      }

      // Invalid GPU score row on an agreeing layer (layer 3 matches oracle IDs, unselected expert boosted above topk)
      {
        Glm5ForwardTrace bad_l3 = base_trace;
        const auto& tk3 = bad_l3.int_seams.at("ffn_moe_topk-3");
        int unsel = -1;
        for (int e = 0; e < 32; ++e) {
          bool in_tk = false;
          for (int k = 0; k < 8; ++k) {
            if (tk3[static_cast<std::size_t>(kPos * 8 + k)] == e) in_tk = true;
          }
          if (!in_tk) {
            unsel = e;
            break;
          }
        }
        bad_l3.seams.at("ffn_moe_probs_biased-3")[static_cast<std::size_t>(kPos * 32 + unsel)] = 0.999f;
        const auto rec_bad_l3 = qualify_suite3_mismatch(cfg_big, mm_250, oracle_trace, bad_l3, kPrefixLen, &base_trace,
                                                        421, thr.router_boundary_margin_max);
        check(unsel >= 0 && !rec_bad_l3.qualified && rec_bad_l3.oracle_audit.valid_gpu_layer_count == 41 &&
                  rec_bad_l3.oracle_audit.explanation_status == "unexplained_invalid_topk_vs_scores",
              "invalid GPU score row on agreeing layer 3 fails closed as unexplained_invalid_topk_vs_scores");
      }

      // No route divergence negative (GPU matches oracle at all 42 layers yet argmax mismatch still reported)
      {
        Glm5ForwardTrace same_trace = base_trace;
        for (int idx = 0; idx < 42; ++idx) {
          const int il = 3 + idx;
          const auto ora_tk = oracle_trace.topk_row(idx, kPos);
          const auto ora_sc = oracle_trace.probs_biased_row(idx, kPos);
          auto& dst_tk = same_trace.int_seams.at("ffn_moe_topk-" + std::to_string(il));
          auto& dst_sc = same_trace.seams.at("ffn_moe_probs_biased-" + std::to_string(il));
          std::copy(ora_tk.begin(), ora_tk.end(), dst_tk.begin() + static_cast<std::ptrdiff_t>(kPos * 8));
          std::copy(ora_sc.begin(), ora_sc.end(), dst_sc.begin() + static_cast<std::ptrdiff_t>(kPos * 32));
        }
        const auto rec_same = qualify_suite3_mismatch(cfg_big, mm_250, oracle_trace, same_trace, kPrefixLen, &base_trace,
                                                      421, thr.router_boundary_margin_max);
        check(!rec_same.qualified && rec_same.oracle_audit.all_layers_checked && !rec_same.oracle_audit.route_diverged &&
                  rec_same.oracle_audit.explanation_status == "unexplained_no_route_divergence",
              "matching oracle routes at all 42 layers fails closed as unexplained_no_route_divergence");
      }
    }
#endif

    // 4b. Self-contained synthetic temp-dir companion trace negative tests (always run)
    {
      TempDirGuard tg_ora("glm5_ora_synth");
      Glm5Config cfg_s;
      cfg_s.n_layers = 3;
      cfg_s.n_layer_dense_lead = 1;  // 2 MoE layers: 1, 2
      cfg_s.vocab_size = 4;
      cfg_s.n_expert = 4;
      cfg_s.n_expert_used = 2;
      cfg_s.n_ff_exp_per_layer = {16, 16, 16};
      cfg_s.n_head_kv_per_layer = {0, 0, 0};

      const std::vector<std::int32_t> toks = {1, 2};
      const std::vector<float> golden = {0.1f, 2.0f, 0.2f, -0.5f, 3.0f, 0.1f, 0.2f, 0.0f};
      const std::vector<std::int32_t> am_ok = {1, 0};
      const std::vector<std::int32_t> tk_ok = {0, 1, 2, 3, 1, 2, 0, 3};  // [2 layers, 2 toks, 2]
      const std::vector<float> sc_ok = {
          0.9f, 0.7f, 0.2f, 0.1f,  // L1 pos0 -> {0,1}
          0.1f, 0.2f, 0.8f, 0.9f,  // L1 pos1 -> {2,3}
          0.2f, 0.9f, 0.8f, 0.1f,  // L2 pos0 -> {1,2}
          0.9f, 0.1f, 0.2f, 0.8f,  // L2 pos1 -> {0,3}
      };

      const std::string fake_gguf_sha = "1111111111111111111111111111111111111111111111111111111111111111";
      const std::string zeros_sha = "0000000000000000000000000000000000000000000000000000000000000000";
      const auto p_am = tg_ora.dir / "oracle_argmax.i32";
      const auto p_tk = tg_ora.dir / "oracle_topk.i32";
      const auto p_sc = tg_ora.dir / "oracle_probs_biased.f32";
      const auto p_man = tg_ora.dir / "manifest.json";

      auto write_synth_bundle = [&](const std::vector<std::int32_t>& am, const std::vector<std::int32_t>& tk,
                                    const std::vector<float>& sc) {
        write_bin_raw(p_am, am.data(), am.size() * sizeof(std::int32_t));
        write_bin_raw(p_tk, tk.data(), tk.size() * sizeof(std::int32_t));
        write_bin_raw(p_sc, sc.data(), sc.size() * sizeof(float));
        nlohmann::ordered_json m = {
            {"schema", "glm5_oracle_route_trace_v1"},
            {"oracle_source", "synthetic-test"},
            {"oracle_script_sha256", zeros_sha},
            {"fixture_generator_sha256", zeros_sha},
            {"fixture_name", "synth-tiny"},
            {"fixture_seed", 1},
            {"fixture_gguf_sha256", fake_gguf_sha},
            {"golden_logits_sha256", sha256_to_hex(sha256_bytes(golden.data(), golden.size() * sizeof(float)))},
            {"tokens_sha256", sha256_to_hex(sha256_bytes(toks.data(), toks.size() * sizeof(std::int32_t)))},
            {"oracle_logits_sha256", zeros_sha},
            {"oracle_vs_golden_top1_matches", 2},
            {"oracle_vs_golden_max_abs", 0.0},
            {"oracle_vs_golden_kl_p99", 0.0},
            {"n_tokens", 2},
            {"vocab_size", 4},
            {"n_layers", 3},
            {"n_layer_dense_lead", 1},
            {"n_moe_layers", 2},
            {"n_expert", 4},
            {"n_expert_used", 2},
            {"files",
             {
                 {"oracle_argmax_i32",
                  {{"path", "oracle_argmax.i32"},
                   {"elems", am.size()},
                   {"bytes", am.size() * 4},
                   {"sha256", sha256_to_hex(sha256_file(p_am))}}},
                 {"oracle_topk_i32",
                  {{"path", "oracle_topk.i32"},
                   {"elems", tk.size()},
                   {"bytes", tk.size() * 4},
                   {"sha256", sha256_to_hex(sha256_file(p_tk))}}},
                 {"oracle_probs_biased_f32",
                  {{"path", "oracle_probs_biased.f32"},
                   {"elems", sc.size()},
                   {"bytes", sc.size() * 4},
                   {"sha256", sha256_to_hex(sha256_file(p_sc))}}},
             }},
        };
        write_json_atomic(p_man, m);
      };

      write_synth_bundle(am_ok, tk_ok, sc_ok);
      const std::string man_ok_sha = sha256_to_hex(sha256_file(p_man));
      const auto ok_loaded =
          load_and_verify_oracle_route_trace(p_man, cfg_s, fake_gguf_sha, toks, golden, man_ok_sha);
      check(ok_loaded.verified_rows == 4, "synthetic companion oracle trace verifies 4/4 rows");

      expect_throw([&] { (void)load_and_verify_oracle_route_trace(p_man, cfg_s, fake_gguf_sha, toks, golden, ""); },
                   "synthetic oracle trace rejects empty manifest pin");

      // Tamper oracle_topk.i32 without updating manifest -> SHA mismatch
      {
        auto tk_bad = tk_ok;
        tk_bad[1] = 2;
        write_bin_raw(p_tk, tk_bad.data(), tk_bad.size() * sizeof(std::int32_t));
        expect_throw(
            [&] { (void)load_and_verify_oracle_route_trace(p_man, cfg_s, fake_gguf_sha, toks, golden, man_ok_sha); },
            "synthetic oracle trace rejects unhashed topk file tamper");
      }

      // Re-hashed manifest with disagreeing oracle_argmax[0] -> golden argmax check rejects
      {
        auto am_bad = am_ok;
        am_bad[0] = 3;
        write_synth_bundle(am_bad, tk_ok, sc_ok);
        const std::string man_bad_am_sha = sha256_to_hex(sha256_file(p_man));
        expect_throw(
            [&] {
              (void)load_and_verify_oracle_route_trace(p_man, cfg_s, fake_gguf_sha, toks, golden, man_bad_am_sha);
            },
            "synthetic oracle trace rejects oracle_argmax disagreeing with golden logits");
      }

      // Re-hashed manifest with topk inconsistent with oracle_probs_biased -> all-row validity check rejects
      {
        auto tk_bad_scores = tk_ok;
        tk_bad_scores[1] = 2;  // {0,2} on [0.9, 0.7, 0.2, 0.1]
        write_synth_bundle(am_ok, tk_bad_scores, sc_ok);
        const std::string man_bad_sc_sha = sha256_to_hex(sha256_file(p_man));
        expect_throw(
            [&] {
              (void)load_and_verify_oracle_route_trace(p_man, cfg_s, fake_gguf_sha, toks, golden, man_bad_sc_sha);
            },
            "synthetic oracle trace rejects topk violating its own score row");
      }
    }
  }

  const bool any_missing_fixtures = missing_synth_fixtures || missing_big_fixtures;
  std::printf("glm5_phase1_cpu_prep: %d checks, %d failures, real_fixtures=%s\n", g_checks, g_failures,
              any_missing_fixtures ? "skipped_missing_maya" : "verified");
  if (g_failures != 0) return 1;
  if (any_missing_fixtures) return 77;
  return 0;
}
