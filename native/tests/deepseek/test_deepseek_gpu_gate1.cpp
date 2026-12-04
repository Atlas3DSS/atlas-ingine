#include "model/deepseek/block_cpu.h"
#include "model/deepseek/cuda_ops.h"
#include "model/deepseek/scalar_ops.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace ingine::model::deepseek;

volatile std::sig_atomic_t g_stop_signal = 0;

void handle_stop_signal(int sig) { g_stop_signal = sig; }

void install_stop_signal_handlers() {
  struct sigaction sa {};
  sa.sa_handler = handle_stop_signal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGTERM, &sa, nullptr);
  ::sigaction(SIGINT, &sa, nullptr);
}

bool write_json_atomic(const std::string& path_str, const nlohmann::ordered_json& doc) {
  if (path_str.empty()) return true;
  const std::string payload = doc.dump(2) + "\n";
  const std::filesystem::path target(path_str);
  if (!target.parent_path().empty()) {
    std::error_code ec;
    std::filesystem::create_directories(target.parent_path(), ec);
    if (ec) return false;
  }
  const std::string tmp_str = path_str + ".tmp";
  const int fd = ::open(tmp_str.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  size_t off = 0;
  while (off < payload.size()) {
    const ssize_t w = ::write(fd, payload.data() + off, payload.size() - off);
    if (w < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      std::error_code ec;
      std::filesystem::remove(tmp_str, ec);
      return false;
    }
    off += static_cast<size_t>(w);
  }
  if (::fsync(fd) != 0) {
    ::close(fd);
    std::error_code ec;
    std::filesystem::remove(tmp_str, ec);
    return false;
  }
  if (::close(fd) != 0) {
    std::error_code ec;
    std::filesystem::remove(tmp_str, ec);
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp_str, target, ec);
  if (ec) {
    std::error_code ec_rm;
    std::filesystem::remove(tmp_str, ec_rm);
    return false;
  }
  return true;
}

template <typename T>
struct GpuBuf {
  T* ptr = nullptr;
  size_t count = 0;
  cudaError_t status = cudaSuccess;

  GpuBuf() = default;
  explicit GpuBuf(size_t n) : count(n) {
    if (n > 0) {
      status = cudaMalloc(&ptr, n * sizeof(T));
      if (status != cudaSuccess) {
        ptr = nullptr;
        count = 0;
      }
    }
  }
  explicit GpuBuf(const std::vector<T>& h) : GpuBuf(h.size()) {
    if (status == cudaSuccess && count > 0 && ptr != nullptr) {
      status = cudaMemcpy(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice);
    }
  }
  ~GpuBuf() {
    if (ptr) (void)cudaFree(ptr);
  }
  GpuBuf(const GpuBuf&) = delete;
  GpuBuf& operator=(const GpuBuf&) = delete;

  bool ok() const noexcept { return status == cudaSuccess && (count == 0 || ptr != nullptr); }

  bool zero() {
    if (!ok()) return false;
    if (count == 0) return true;
    status = cudaMemset(ptr, 0, count * sizeof(T));
    return status == cudaSuccess;
  }

  bool download(std::vector<T>* out) const {
    if (!ok() || out == nullptr) {
      if (out) out->clear();
      return false;
    }
    out->resize(count);
    if (count > 0) {
      const cudaError_t st = cudaMemcpy(out->data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost);
      if (st != cudaSuccess) {
        out->clear();
        return false;
      }
    }
    return true;
  }
};

struct Gate1Context {
  std::string json_out_path;
  bool diagnostic_mode = false;
  bool slice_pins_verified = false;
  bool json_write_error = false;
  nlohmann::ordered_json root;
  std::vector<DeepSeekGate1RowStatus> rows;

  void record_row(const std::string& name, bool passed, const nlohmann::ordered_json& details) {
    const std::string status = passed ? "pass" : "fail";
    rows.push_back({name, status, passed});
    nlohmann::ordered_json entry = details;
    entry["name"] = name;
    entry["status"] = status;
    entry["passed"] = passed;
    root["rows"].push_back(std::move(entry));
    std::printf("[%s] %s\n", passed ? "PASS" : "FAIL", name.c_str());
    (void)checkpoint(false);
  }

  void record_skip(const std::string& name, const std::string& reason) {
    rows.push_back({name, "skipped_diagnostic", false});
    nlohmann::ordered_json entry;
    entry["name"] = name;
    entry["status"] = "skipped_diagnostic";
    entry["passed"] = false;
    entry["reason"] = reason;
    root["rows"].push_back(std::move(entry));
    std::printf("[SKIP_DIAG] %s (%s)\n", name.c_str(), reason.c_str());
    (void)checkpoint(false);
  }

  bool checkpoint(bool terminated_early) {
    const auto cov = evaluate_deepseek_gate1_coverage(rows, diagnostic_mode, slice_pins_verified);
    root["mode"] = cov.mode;
    root["coverage_status"] = cov.coverage_status;
    root["complete_coverage"] = cov.complete_coverage;
    root["executed_checks_passed"] = cov.executed_checks_passed;
    root["slice_pins_verified"] = cov.slice_pins_verified;
    root["required_row_count"] = cov.required_row_count;
    root["passed_required_row_count"] = cov.passed_required_row_count;
    root["missing_required_rows"] = cov.missing_required_rows;
    root["failed_rows"] = cov.failed_rows;
    root["terminated_early"] = terminated_early;
    root["qualification_passed"] = !terminated_early && cov.qualification_passed;
    if (!write_json_atomic(json_out_path, root)) {
      json_write_error = true;
      std::fprintf(stderr, "Failed atomic JSON write to: %s\n", json_out_path.c_str());
      return false;
    }
    return true;
  }
};

nlohmann::ordered_json parity_to_json(const DeepSeekBlockParityResult& pr,
                                      const DeepSeekBlockRunOutput& gpu_out) {
  nlohmann::ordered_json j;
  j["criterion"] = pr.criterion;
  j["hidden_cos"] = pr.hidden_stream.cosine_sim;
  j["hidden_rel_l2"] = pr.hidden_stream.rel_l2;
  j["hidden_max_abs"] = pr.hidden_stream.max_abs;
  j["hidden_bf16_max_ulp"] = pr.hidden_stream_bf16.max_bf16_ulp;
  j["hidden_bf16_max_ulp_above_floor"] = pr.hidden_stream_bf16.max_bf16_ulp_above_floor;
  j["hidden_bf16_floor_exempt"] = pr.hidden_stream_bf16.floor_exempt_count;
  j["collapsed_cos"] = pr.final_collapsed.cosine_sim;
  j["pre_mix_max_abs"] = pr.final_pre_mix.max_abs;
  j["window_kv_cos"] = pr.window_kv.cosine_sim;
  j["compress_kv_cos"] = pr.compress_kv.cosine_sim;
  j["comp_partial_kv_cos"] = pr.comp_partial_kv.cosine_sim;
  j["comp_partial_score_cos"] = pr.comp_partial_score.cosine_sim;
  j["indexer_k_cos"] = pr.indexer_k.cosine_sim;
  j["router_indices_exact"] = pr.router_indices_exact;
  j["router_weights_max_abs"] = pr.router_weights.max_abs;
  j["state_shapes_valid"] = pr.state_shapes_valid;
  j["all_finite"] = pr.all_finite;
  j["elapsed_ms"] = gpu_out.elapsed_ms;
  j["peak_vram_bytes"] = gpu_out.peak_vram_bytes;
  return j;
}

bool check_stop(Gate1Context& ctx) {
  if (g_stop_signal != 0) {
    ctx.root["stop_signal"] = static_cast<int>(g_stop_signal);
    (void)ctx.checkpoint(true);
    return true;
  }
  return false;
}

bool run_linear_and_core_ops(Gate1Context& ctx) {
  const auto fx = make_deepseek_gate1_unit_fixtures(20261125U);
  for (const auto& lf : fx.linear_fixtures) {
    if (check_stop(ctx)) return false;
    const size_t exp_out = static_cast<size_t>(lf.m) * static_cast<size_t>(lf.n);

    GpuBuf<uint8_t> d_w(lf.weight.raw_bytes);
    GpuBuf<float> d_x(lf.x_f32);
    GpuBuf<float> d_out(exp_out);
    std::vector<float> got_f32;
    bool ok = d_w.ok() && d_x.ok() && d_out.ok() &&
              (launch_ggml_linear_f32(lf.ggml_type, d_w.ptr, d_x.ptr, lf.m, lf.n, lf.k, d_out.ptr) == cudaSuccess) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              d_out.download(&got_f32);
    DeepSeekVectorCompareStats vs_fp64{}, vs_warp{};
    if (ok) {
      vs_fp64 = compare_f32_vectors_expected(got_f32, lf.ref_f32, exp_out);
      vs_warp = compare_f32_vectors_expected(got_f32, lf.warp_sim_f32, exp_out);
      ok = vs_fp64.valid() && vs_fp64.cosine_sim >= 0.999999 && vs_fp64.rel_l2 <= 5e-4f &&
           vs_warp.valid() && vs_warp.max_abs <= 1e-4f;
    }
    ctx.record_row("linear_f32_" + lf.type_name,
                   ok,
                   {{"cos_fp64", vs_fp64.cosine_sim},
                    {"rel_l2_fp64", vs_fp64.rel_l2},
                    {"max_abs_warp", vs_warp.max_abs},
                    {"shape_ok", vs_fp64.size_matched && vs_warp.size_matched},
                    {"all_finite", vs_fp64.finite && vs_warp.finite}});

    // BF16 input/output variant.
    std::vector<uint16_t> x_bf16(lf.x_f32.size());
    for (size_t i = 0; i < lf.x_f32.size(); ++i) x_bf16[i] = f32_to_bf16_rne(lf.x_f32[i]);
    std::vector<float> x_bf16_f32(lf.x_f32.size());
    for (size_t i = 0; i < lf.x_f32.size(); ++i) x_bf16_f32[i] = bf16_to_f32(x_bf16[i]);
    std::vector<float> ref_bf16_in(exp_out);
    std::string err;
    const bool ok_ref_b = simulate_warp_f32_ggml_linear(x_bf16_f32.data(), lf.weight, lf.m, ref_bf16_in.data(), &err);

    GpuBuf<uint16_t> d_x_b(x_bf16);
    GpuBuf<uint16_t> d_out_b(exp_out);
    std::vector<uint16_t> got_b;
    DeepSeekBf16CompareStats bs{};
    bool ok_b = ok_ref_b && d_w.ok() && d_x_b.ok() && d_out_b.ok() &&
                (launch_ggml_linear_bf16(lf.ggml_type, d_w.ptr, d_x_b.ptr, lf.m, lf.n, lf.k, d_out_b.ptr) == cudaSuccess) &&
                (cudaDeviceSynchronize() == cudaSuccess) &&
                d_out_b.download(&got_b);
    if (ok_b) {
      bs = compare_bf16_against_rounded_oracle_expected(got_b, ref_bf16_in, exp_out, 1U, 1e-3f);
      ok_b = bs.passed;
    }
    ctx.record_row("linear_bf16_" + lf.type_name,
                   ok_b,
                   {{"max_bf16_ulp", bs.max_bf16_ulp},
                    {"max_bf16_ulp_above_floor", bs.max_bf16_ulp_above_floor},
                    {"floor_exempt_count", bs.floor_exempt_count},
                    {"violations", bs.criterion_violations},
                    {"size_matched", bs.size_matched},
                    {"all_finite", bs.all_finite}});
  }

  // Grouped wo_a
  {
    const size_t exp_out = fx.wo_ref_f32.size();
    GpuBuf<uint8_t> d_w(fx.wo_a_weight.raw_bytes);
    GpuBuf<float> d_x(fx.wo_x_f32);
    GpuBuf<float> d_out(exp_out);
    std::vector<float> got;
    bool ok = d_w.ok() && d_x.ok() && d_out.ok() &&
              (launch_ggml_grouped_wo_a_f32(
                   GgmlType::Q8_0, d_w.ptr, d_x.ptr, fx.wo_m, fx.wo_groups, fx.wo_lora_rank, fx.wo_group_in, d_out.ptr) ==
               cudaSuccess) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              d_out.download(&got);
    DeepSeekVectorCompareStats vs{};
    if (ok) {
      vs = compare_f32_vectors_expected(got, fx.wo_ref_f32, exp_out);
      ok = vs.valid() && vs.cosine_sim >= 0.999999 && vs.max_abs < 1e-4f;
    }
    ctx.record_row("grouped_wo_a_q8_0",
                   ok,
                   {{"cos", vs.cosine_sim}, {"max_abs", vs.max_abs}, {"size_matched", vs.size_matched}, {"finite", vs.finite}});
  }

  // RMSNorm 1e-20
  {
    constexpr int kRows = 2, kDim = 20480;
    constexpr size_t kElems = static_cast<size_t>(kRows) * kDim;
    std::vector<float> x(kElems), w(kDim, 1.0f), ref(kElems);
    for (size_t i = 0; i < kElems; ++i) x[i] = 1e-12f * std::sin(0.03f * static_cast<float>(i));
    for (int r = 0; r < kRows; ++r) rmsnorm_ref(x.data() + r * kDim, w.data(), kDim, 1e-20, ref.data() + r * kDim);
    GpuBuf<float> dx(x), dw(w), dout(kElems);
    std::vector<float> got;
    bool ok = dx.ok() && dw.ok() && dout.ok() &&
              (launch_rmsnorm_f32(dx.ptr, dw.ptr, kRows, kDim, 1e-20, dout.ptr) == cudaSuccess) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              dout.download(&got);
    DeepSeekVectorCompareStats vs{};
    if (ok) {
      vs = compare_f32_vectors_expected(got, ref, kElems);
      ok = vs.valid() && vs.rel_l2 < 1e-6f;
    }
    ctx.record_row("rmsnorm_1e_20",
                   ok,
                   {{"cos", vs.cosine_sim}, {"rel_l2", vs.rel_l2}, {"size_matched", vs.size_matched}, {"finite", vs.finite}});
  }

  // hc_split_sinkhorn_20 & hc_pre_and_post
  {
    constexpr int kRows = 3, kHc = 4, kMix = (2 + kHc) * kHc, kDim = 256;
    std::vector<float> mixes(kRows * kMix), scale = {0.4f, 0.5f, 0.6f}, base(kMix, 0.1f);
    for (int i = 0; i < kRows * kMix; ++i) mixes[i] = std::cos(0.19f * static_cast<float>(i));
    std::vector<float> ref_pre(kRows * kHc), ref_post(kRows * kHc), ref_comb(kRows * kHc * kHc);
    for (int r = 0; r < kRows; ++r) {
      hc_split_sinkhorn_ref(mixes.data() + r * kMix,
                            scale.data(),
                            base.data(),
                            kHc,
                            20,
                            1e-6f,
                            ref_pre.data() + r * kHc,
                            ref_post.data() + r * kHc,
                            ref_comb.data() + r * kHc * kHc);
    }
    GpuBuf<float> dm(mixes), ds(scale), db(base), dp(ref_pre.size()), dpo(ref_post.size()), dc(ref_comb.size());
    std::vector<float> got_p, got_po, got_c;
    bool ok = dm.ok() && ds.ok() && db.ok() && dp.ok() && dpo.ok() && dc.ok() &&
              (launch_hc_split_sinkhorn_f32(dm.ptr, ds.ptr, db.ptr, kRows, kHc, 20, 1e-6f, dp.ptr, dpo.ptr, dc.ptr) ==
               cudaSuccess) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              dp.download(&got_p) && dpo.download(&got_po) && dc.download(&got_c);
    DeepSeekVectorCompareStats vp{}, vpo{}, vc{};
    if (ok) {
      vp = compare_f32_vectors_expected(got_p, ref_pre, ref_pre.size());
      vpo = compare_f32_vectors_expected(got_po, ref_post, ref_post.size());
      vc = compare_f32_vectors_expected(got_c, ref_comb, ref_comb.size());
      ok = vp.valid() && vpo.valid() && vc.valid() && vp.max_abs < 1e-6f && vpo.max_abs < 1e-6f && vc.max_abs < 1e-5f;
    }
    ctx.record_row("hc_split_sinkhorn_20",
                   ok,
                   {{"pre_max_abs", vp.max_abs},
                    {"post_max_abs", vpo.max_abs},
                    {"comb_max_abs", vc.max_abs},
                    {"all_valid", vp.valid() && vpo.valid() && vc.valid()}});

    std::vector<float> stream(kRows * kHc * kDim), sub(kRows * kDim), ref_pre_out(kRows * kDim), ref_post_out(kRows * kHc * kDim);
    for (size_t i = 0; i < stream.size(); ++i) stream[i] = std::sin(0.07f * static_cast<float>(i));
    for (int r = 0; r < kRows; ++r) {
      hc_pre_ref(stream.data() + r * kHc * kDim, ref_pre.data() + r * kHc, kHc, kDim, ref_pre_out.data() + r * kDim);
      for (int d = 0; d < kDim; ++d) sub[r * kDim + d] = ref_pre_out[r * kDim + d] * 0.5f;
      hc_post_ref(sub.data() + r * kDim,
                  stream.data() + r * kHc * kDim,
                  ref_post.data() + r * kHc,
                  ref_comb.data() + r * kHc * kHc,
                  kHc,
                  kDim,
                  ref_post_out.data() + r * kHc * kDim);
    }
    GpuBuf<float> dstr(stream), dsub(sub), drp(ref_pre), drpo(ref_post), drc(ref_comb);
    GpuBuf<float> dpo1(ref_pre_out.size()), dpo2(ref_post_out.size());
    std::vector<float> got_1, got_2;
    bool ok2 = dstr.ok() && dsub.ok() && drp.ok() && drpo.ok() && drc.ok() && dpo1.ok() && dpo2.ok() &&
               (launch_hc_pre_f32(dstr.ptr, drp.ptr, kRows, kHc, kDim, dpo1.ptr) == cudaSuccess) &&
               (launch_hc_post_f32(dsub.ptr, dstr.ptr, drpo.ptr, drc.ptr, kRows, kHc, kDim, dpo2.ptr) == cudaSuccess) &&
               (cudaDeviceSynchronize() == cudaSuccess) &&
               dpo1.download(&got_1) && dpo2.download(&got_2);
    DeepSeekVectorCompareStats v1{}, v2{};
    if (ok2) {
      v1 = compare_f32_vectors_expected(got_1, ref_pre_out, ref_pre_out.size());
      v2 = compare_f32_vectors_expected(got_2, ref_post_out, ref_post_out.size());
      ok2 = v1.valid() && v2.valid() && v1.max_abs < 1e-5f && v2.max_abs < 1e-5f;
    }
    ctx.record_row("hc_pre_and_post",
                   ok2,
                   {{"pre_max_abs", v1.max_abs},
                    {"post_max_abs", v2.max_abs},
                    {"all_valid", v1.valid() && v2.valid()}});
  }

  // Engram gate Schema A & Schema B masked
  for (int sc = 0; sc < 2; ++sc) {
    constexpr int kRows = 4, kHc = 4, kDim = 256;
    std::vector<float> x(kRows * kHc * kDim), k(kRows * kHc * kDim), v(kRows * kDim), wqk(kHc * kDim);
    std::vector<uint8_t> mask = {1U, 0U, 1U, 1U};
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = std::sin(0.05f * static_cast<float>(i));
      k[i] = std::cos(0.09f * static_cast<float>(i + sc));
    }
    for (size_t i = 0; i < v.size(); ++i) v[i] = 0.25f * std::sin(0.11f * static_cast<float>(i));
    for (size_t i = 0; i < wqk.size(); ++i) wqk[i] = (sc == 0) ? 1.0f : (0.5f + 0.1f * std::cos(0.03f * static_cast<float>(i)));
    std::vector<float> ref(x.size());
    engram_gate_ref(x.data(), k.data(), v.data(), wqk.data(), mask.data(), kRows, kHc, kDim, 1e-20, 1e-6f, ref.data(), nullptr);
    GpuBuf<float> dx(x), dk(k), dv(v), dw(wqk), dout(x.size());
    GpuBuf<uint8_t> dm(mask);
    std::vector<float> got;
    bool ok = dx.ok() && dk.ok() && dv.ok() && dw.ok() && dout.ok() && dm.ok() &&
              (launch_engram_gate_f32(dx.ptr, dk.ptr, dv.ptr, dw.ptr, dm.ptr, kRows, kHc, kDim, 1e-20, 1e-6f, dout.ptr, nullptr) ==
               cudaSuccess) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              dout.download(&got);
    DeepSeekVectorCompareStats vs{};
    if (ok) {
      vs = compare_f32_vectors_expected(got, ref, ref.size());
      ok = vs.valid() && vs.max_abs < 1e-5f;
    }
    ctx.record_row(sc == 0 ? "engram_gate_schema_a_masked" : "engram_gate_schema_b_masked",
                   ok,
                   {{"max_abs", vs.max_abs}, {"size_matched", vs.size_matched}, {"finite", vs.finite}});
  }

  // RoPE SWA & Compressed
  for (int cmp = 0; cmp < 2; ++cmp) {
    std::vector<float> cos_t, sin_t;
    yarn_rope_freqs_ref(64, 16, cmp ? 65536 : 0, cmp ? 160000.0f : 10000.0f, 16.0f, 32.0f, 1.0f, &cos_t, &sin_t);
    std::vector<float> x(3 * 4 * 128);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.07f * static_cast<float>(i));
    std::vector<float> ref = x;
    apply_rope_norm_ref(ref.data(), cos_t.data(), sin_t.data(), 3, 4, 128, 64, 0, cmp ? 2 : 1, cmp == 1, ref.data());
    GpuBuf<float> dx(x), dc(cos_t), ds(sin_t);
    std::vector<float> got;
    bool ok = dx.ok() && dc.ok() && ds.ok() &&
              (launch_apply_rope_norm_f32(dx.ptr, dc.ptr, ds.ptr, 3, 4, 128, 64, 0, cmp ? 2 : 1, cmp == 1) == cudaSuccess) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              dx.download(&got);
    DeepSeekVectorCompareStats vs{};
    if (ok) {
      vs = compare_f32_vectors_expected(got, ref, ref.size());
      ok = vs.valid() && vs.max_abs < 1e-5f;
    }
    ctx.record_row(cmp == 0 ? "yarn_rope_norm_swa" : "yarn_rope_norm_compressed",
                   ok,
                   {{"max_abs", vs.max_abs}, {"size_matched", vs.size_matched}, {"finite", vs.finite}});
  }

  // CSA compress pool chunk & stepwise (check latents AND partial states!)
  {
    constexpr int kSeq = 5, kDim = 128, kRatio = 2;
    constexpr int kExpGroups = kSeq / kRatio;
    constexpr size_t kPartialElems = static_cast<size_t>(kRatio) * kDim;
    constexpr size_t kOutElems = static_cast<size_t>(kExpGroups) * kDim;
    std::vector<float> xkv(kSeq * kDim), xsc(kSeq * kDim), nw(kDim, 1.0f);
    for (int i = 0; i < kSeq * kDim; ++i) {
      xkv[i] = std::sin(0.03f * static_cast<float>(i));
      xsc[i] = std::cos(0.05f * static_cast<float>(i));
    }
    std::vector<float> pkv_r(kPartialElems, 0.0f), psc_r(kPartialElems, -1e30f), out_r(kSeq * kDim, 0.0f);
    int gr = 0;
    csa_compress_pool_ref(xkv.data(), xsc.data(), nw.data(), kSeq, kDim, kRatio, 0, 1e-20, pkv_r.data(), psc_r.data(), out_r.data(), &gr);
    out_r.resize(kOutElems);

    const std::vector<float> init_inf(kPartialElems, -1e30f);
    GpuBuf<float> dkv(xkv), dsc(xsc), dnw(nw), dpkv(kPartialElems), dpsc(init_inf), dout(kOutElems);
    int gg = 0;
    std::vector<float> got_out, got_pkv, got_psc;
    bool ok = dkv.ok() && dsc.ok() && dnw.ok() && dpkv.zero() && dpsc.ok() && dout.ok() &&
              (gr == kExpGroups) &&
              (launch_csa_compress_pool_f32(dkv.ptr, dsc.ptr, dnw.ptr, kSeq, kDim, kRatio, 0, 1e-20, dpkv.ptr, dpsc.ptr, dout.ptr, &gg) ==
               cudaSuccess) &&
              (gg == gr) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              dout.download(&got_out) && dpkv.download(&got_pkv) && dpsc.download(&got_psc);
    DeepSeekVectorCompareStats vs{}, vpkv{}, vpsc{};
    if (ok) {
      vs = compare_f32_vectors_expected(got_out, out_r, kOutElems);
      vpkv = compare_f32_vectors_expected(got_pkv, pkv_r, kPartialElems);
      vpsc = compare_f32_vectors_expected(got_psc, psc_r, kPartialElems);
      ok = vs.valid() && vs.max_abs < 1e-5f && vpkv.valid() && vpkv.max_abs < 1e-5f && vpsc.valid() && vpsc.max_abs < 1e-5f;
    }
    ctx.record_row("csa_compress_pool_chunk",
                   ok,
                   {{"max_abs", vs.max_abs},
                    {"partial_kv_max_abs", vpkv.max_abs},
                    {"partial_score_max_abs", vpsc.max_abs},
                    {"all_valid", vs.valid() && vpkv.valid() && vpsc.valid()}});

    // Stepwise
    std::vector<float> out_g_s, got_pkvs, got_pscs;
    GpuBuf<float> dpkvs(kPartialElems), dpscs(init_inf), dstep(kDim);
    bool oks = dkv.ok() && dsc.ok() && dnw.ok() && dpkvs.zero() && dpscs.ok() && dstep.ok() && (gr == kExpGroups);
    for (int t = 0; oks && t < kSeq; ++t) {
      int gs = 0;
      oks = (launch_csa_compress_pool_f32(dkv.ptr + t * kDim, dsc.ptr + t * kDim, dnw.ptr, 1, kDim, kRatio, t, 1e-20, dpkvs.ptr, dpscs.ptr, dstep.ptr, &gs) ==
             cudaSuccess) &&
            (cudaDeviceSynchronize() == cudaSuccess);
      if (oks && gs > 0) {
        std::vector<float> h;
        oks = dstep.download(&h) && (h.size() == static_cast<size_t>(kDim));
        if (oks) out_g_s.insert(out_g_s.end(), h.begin(), h.end());
      }
    }
    oks = oks && dpkvs.download(&got_pkvs) && dpscs.download(&got_pscs);
    DeepSeekVectorCompareStats vss{}, vpks{}, vpscs{};
    if (oks) {
      vss = compare_f32_vectors_expected(out_g_s, out_r, kOutElems);
      vpks = compare_f32_vectors_expected(got_pkvs, pkv_r, kPartialElems);
      vpscs = compare_f32_vectors_expected(got_pscs, psc_r, kPartialElems);
      oks = vss.valid() && vss.max_abs < 1e-5f && vpks.valid() && vpks.max_abs < 1e-5f && vpscs.valid() && vpscs.max_abs < 1e-5f;
    }
    ctx.record_row("csa_compress_pool_stepwise",
                   oks,
                   {{"max_abs", vss.max_abs},
                    {"partial_kv_max_abs", vpks.max_abs},
                    {"partial_score_max_abs", vpscs.max_abs},
                    {"all_valid", vss.valid() && vpks.valid() && vpscs.valid()}});
  }

  // select_candidate_blocks_pin + lightning_indexer_step
  {
    std::vector<float> logits(20, 0.1f);
    logits[0] = 5.0f;
    logits[18] = -1e30f;
    logits[19] = -1e30f;
    logits[12] = -5.0f;  // inside newest block (vis=14, blk=1 for block_size=8) -> pinned!
    std::vector<uint8_t> keep_ref;
    select_candidate_blocks_ref(logits.data(), 20, 14, 1, 8, &keep_ref);
    GpuBuf<float> dl(logits);
    GpuBuf<uint8_t> dkeep(20);
    std::vector<uint8_t> got_keep;
    bool ok = dl.ok() && dkeep.ok() &&
              (launch_select_candidate_blocks(dl.ptr, 1, 20, 14, nullptr, 1, 8, dkeep.ptr) == cudaSuccess) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              dkeep.download(&got_keep) &&
              (keep_ref.size() == 20) &&
              (got_keep.size() == 20) &&
              (got_keep == keep_ref);
    ctx.record_row("select_candidate_blocks_pin", ok, {{"exact_match", ok}});

    constexpr int kSeq = 4, kComp = 2, kHeads = 4, kIdxDim = 64, kRatio = 2, kTopk = 2;
    std::vector<float> iq(kSeq * kHeads * kIdxDim), ik(kComp * kIdxDim), ipw(kSeq * kHeads, 0.5f);
    for (size_t i = 0; i < iq.size(); ++i) iq[i] = std::sin(0.13f * static_cast<float>(i));
    for (size_t i = 0; i < ik.size(); ++i) ik[i] = std::cos(0.17f * static_cast<float>(i));
    std::vector<int> idx_ref(kSeq * kTopk);
    int tw = 0;
    lightning_indexer_step_ref(iq.data(), ik.data(), ipw.data(), nullptr, kSeq, kComp, kHeads, kIdxDim, 0, kRatio, kTopk, 4, idx_ref.data(), &tw);
    GpuBuf<float> diq(iq), dik(ik), dipw(ipw);
    GpuBuf<int32_t> didx(kSeq * kTopk);
    std::vector<int32_t> got_idx;
    int gtw = 0;
    bool ok2 = diq.ok() && dik.ok() && dipw.ok() && didx.ok() &&
               (launch_lightning_indexer_step_f32(diq.ptr, dik.ptr, dipw.ptr, nullptr, kSeq, kComp, kHeads, kIdxDim, 0, kRatio, kTopk, 4, didx.ptr, &gtw) ==
                cudaSuccess) &&
               (cudaDeviceSynchronize() == cudaSuccess) &&
               (gtw == kTopk) && (tw == kTopk) &&
               didx.download(&got_idx) &&
               (got_idx.size() == static_cast<size_t>(kSeq) * kTopk) &&
               (got_idx == idx_ref);
    ctx.record_row("lightning_indexer_step", ok2, {{"exact_match", ok2}});
  }

  // sparse_attn_with_sink
  {
    constexpr int kSeq = 3, kHeads = 4, kDim = 128, kKv = 4, kTw = 4;
    std::vector<float> q(kSeq * kHeads * kDim), kv(kKv * kDim), sink(kHeads, -0.5f), ref(kSeq * kHeads * kDim);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(0.05f * static_cast<float>(i));
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = std::cos(0.09f * static_cast<float>(i));
    std::vector<int> idxs = {-1, -1, -1, -1, 0, 1, -1, -1, 0, 1, 2, -1};
    sparse_attn_with_sink_ref(q.data(), kv.data(), sink.data(), idxs.data(), kSeq, kHeads, kDim, kKv, kTw, 1.0f / std::sqrt(float(kDim)), ref.data());
    GpuBuf<float> dq(q), dkv(kv), ds(sink), dout(ref.size());
    GpuBuf<int32_t> di(idxs);
    std::vector<float> got;
    bool ok = dq.ok() && dkv.ok() && ds.ok() && dout.ok() && di.ok() &&
              (launch_sparse_attn_with_sink_f32(dq.ptr, dkv.ptr, ds.ptr, di.ptr, kSeq, kHeads, kDim, kKv, kTw, 1.0f / std::sqrt(float(kDim)), dout.ptr) ==
               cudaSuccess) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              dout.download(&got);
    DeepSeekVectorCompareStats vs{};
    if (ok) {
      vs = compare_f32_vectors_expected(got, ref, ref.size());
      ok = vs.valid() && vs.max_abs < 1e-5f;
    }
    ctx.record_row("sparse_attn_with_sink",
                   ok,
                   {{"max_abs", vs.max_abs}, {"size_matched", vs.size_matched}, {"finite", vs.finite}});
  }

  // moe_router_and_clamp_swiglu
  {
    constexpr int kRows = 4, kExp = 16, kTopk = 4, kInter = 256;
    std::vector<float> logits(kRows * kExp), bias(kExp, 0.01f), gate(kInter), up(kInter);
    for (int i = 0; i < kRows * kExp; ++i) logits[i] = std::sin(0.21f * static_cast<float>(i));
    for (int i = 0; i < kInter; ++i) {
      gate[i] = 15.0f * std::sin(0.11f * static_cast<float>(i));
      up[i] = 15.0f * std::cos(0.17f * static_cast<float>(i));
    }
    std::vector<int32_t> ref_i(kRows * kTopk);
    std::vector<float> ref_w(kRows * kTopk), ref_s(kInter);
    for (int r = 0; r < kRows; ++r) {
      moe_route_sqrtsoftplus_ref(logits.data() + r * kExp, bias.data(), kExp, kTopk, true, 1.5f, ref_i.data() + r * kTopk, ref_w.data() + r * kTopk);
    }
    clamp_swiglu_ref(gate.data(), up.data(), kInter, 10.0f, ref_s.data());

    GpuBuf<float> dlg(logits), db(bias), dw(ref_w.size()), dg(gate), du(up), ds(kInter);
    GpuBuf<int32_t> di(ref_i.size());
    std::vector<int32_t> got_i;
    std::vector<float> got_w, got_s;
    bool ok = dlg.ok() && db.ok() && dw.ok() && dg.ok() && du.ok() && ds.ok() && di.ok() &&
              (launch_moe_route_sqrtsoftplus_f32(dlg.ptr, db.ptr, kRows, kExp, kTopk, true, 1.5f, di.ptr, dw.ptr) ==
               cudaSuccess) &&
              (launch_clamp_swiglu_f32(dg.ptr, du.ptr, kInter, 10.0f, ds.ptr) == cudaSuccess) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              di.download(&got_i) && dw.download(&got_w) && ds.download(&got_s);
    DeepSeekVectorCompareStats vw{}, vs{};
    if (ok) {
      vw = compare_f32_vectors_expected(got_w, ref_w, ref_w.size());
      vs = compare_f32_vectors_expected(got_s, ref_s, ref_s.size());
      ok = (got_i.size() == ref_i.size()) && (got_i == ref_i) && vw.valid() && vw.max_abs < 1e-5f && vs.valid() &&
           vs.max_abs < 1e-5f;
    }
    ctx.record_row("moe_router_and_clamp_swiglu",
                   ok,
                   {{"weights_max_abs", vw.max_abs},
                    {"swiglu_max_abs", vs.max_abs},
                    {"all_valid", vw.valid() && vs.valid()}});
  }
  return true;
}

bool run_synthetic_suite(Gate1Context& ctx) {
  const std::vector<int32_t> tokens = {1, 5, 11, 19};
  const std::vector<uint8_t> mask = {1U, 0U, 1U, 1U};
  struct Case {
    DeepSeekSyntheticQuantProfile prof;
    std::string tag;
  };
  const Case cases[3] = {
      {DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4, "mrfakename_q8_mxfp4"},
      {DeepSeekSyntheticQuantProfile::Mix256gSchemaB, "mix256g_schema_b"},
      {DeepSeekSyntheticQuantProfile::AcrogenesisIq2xxs, "acrogenesis_iq2xxs"},
  };

  for (const auto& c : cases) {
    if (check_stop(ctx)) return false;
    DeepSeekBlockBundleHost bundle;
    std::string err;
    if (!make_synthetic_deepseek_bundle(c.prof, tokens, mask, 20261125U, &bundle, &err)) {
      ctx.record_row("synth_3layer_chunk_" + c.tag, false, {{"error", err}});
      ctx.record_row("synth_3layer_stepwise_" + c.tag, false, {{"error", err}});
      continue;
    }

    DeepSeekBlockRunOutput cpu_chunk, cpu_step, gpu_chunk, gpu_step;
    const bool ok_cpu = run_deepseek_blocks_cpu(bundle, false, false, 4, &cpu_chunk, &err) &&
                        run_deepseek_blocks_cpu(bundle, true, false, 4, &cpu_step, &err);
    const bool ok_gpu_c = ok_cpu && run_deepseek_blocks_gpu(bundle, false, &gpu_chunk, &err);
    const auto p_c = ok_gpu_c ? evaluate_deepseek_block_parity(bundle, gpu_chunk, cpu_chunk, DeepSeekBlockParityTier::SyntheticStrict)
                              : DeepSeekBlockParityResult{};
    ctx.record_row("synth_3layer_chunk_" + c.tag, ok_gpu_c && p_c.passed, parity_to_json(p_c, gpu_chunk));

    const bool ok_gpu_s = ok_cpu && run_deepseek_blocks_gpu(bundle, true, &gpu_step, &err);
    const auto p_s = ok_gpu_s ? evaluate_deepseek_block_parity(bundle, gpu_step, cpu_step, DeepSeekBlockParityTier::SyntheticStrict)
                              : DeepSeekBlockParityResult{};
    ctx.record_row("synth_3layer_stepwise_" + c.tag, ok_gpu_s && p_s.passed, parity_to_json(p_s, gpu_step));
  }
  return true;
}

bool run_real_slice_suite(Gate1Context& ctx,
                          const std::string& manifest_path,
                          const std::string& expected_manifest_sha256,
                          bool no_verify_pins) {
  DeepSeekVerifiedSliceManifest verified_manifest;
  std::string err;
  if (!load_and_verify_deepseek_slice_manifest(
          manifest_path, expected_manifest_sha256, !no_verify_pins, &verified_manifest, &err)) {
    std::fprintf(stderr, "Slice manifest verification failed: %s\n", err.c_str());
    ctx.root["slice_manifest_sha256"] = verified_manifest.manifest_sha256;
    ctx.root["slice_manifest_sha256_verified"] = false;
    ctx.root["slice_manifest_error"] = err;
    (void)ctx.checkpoint(true);
    return false;
  }

  ctx.root["slice_manifest_sha256"] = verified_manifest.manifest_sha256;
  ctx.root["slice_manifest_sha256_verified"] = verified_manifest.manifest_sha256_verified;
  ctx.root["slice_total_bytes"] = verified_manifest.total_slice_bytes;
  ctx.root["slice_shard_digests_verified"] = verified_manifest.shard_digests_verified;

  nlohmann::ordered_json jslices = nlohmann::ordered_json::array();
  std::map<std::string, DeepSeekBlockBundleHost> loaded;
  bool all_pins_ok = !no_verify_pins && verified_manifest.manifest_sha256_verified &&
                     verified_manifest.total_slice_bytes > 0 &&
                     verified_manifest.total_slice_bytes <= (4ULL << 30);

  for (const auto& entry : verified_manifest.entries) {
    if (!no_verify_pins) {
      if (!is_valid_sha256_hex(entry.sha256)) {
        std::fprintf(stderr, "Slice entry %s missing valid SHA-256\n", entry.alias.c_str());
        ctx.root["slice_manifest_error"] = "missing valid SHA-256 for " + entry.alias;
        (void)ctx.checkpoint(true);
        return false;
      }
      std::error_code ec;
      const uint64_t disk_bytes = std::filesystem::file_size(entry.resolved_path, ec);
      if (ec || disk_bytes != entry.file_bytes) {
        std::fprintf(stderr, "Slice entry %s byte size mismatch\n", entry.alias.c_str());
        ctx.root["slice_manifest_error"] = "byte size mismatch for " + entry.alias;
        (void)ctx.checkpoint(true);
        return false;
      }
    }

    const std::string sha = no_verify_pins ? std::string() : entry.sha256;
    DeepSeekBlockBundleHost b;
    if (!read_deepseek_slice_file_verified(entry.resolved_path, sha, &b, &err)) {
      std::fprintf(stderr, "Failed loading verified slice %s: %s\n", entry.alias.c_str(), err.c_str());
      ctx.root["slice_manifest_error"] = err;
      (void)ctx.checkpoint(true);
      return false;
    }
    if (!no_verify_pins && !b.header_and_size_pins_verified) {
      std::fprintf(stderr, "Slice %s header_and_size_pins_verified=false\n", entry.alias.c_str());
      ctx.root["slice_manifest_error"] = "header_and_size_pins_verified=false for " + entry.alias;
      (void)ctx.checkpoint(true);
      return false;
    }
    if (!b.header_and_size_pins_verified) all_pins_ok = false;

    nlohmann::ordered_json js;
    js["alias"] = entry.alias;
    js["filename"] = entry.filename;
    js["file_bytes"] = entry.file_bytes;
    js["sha256"] = entry.sha256;
    js["header_and_size_pins_verified"] = b.header_and_size_pins_verified;
    js["shard_digests_verified"] = b.shard_digests_verified;
    jslices.push_back(std::move(js));

    loaded.emplace(entry.alias, std::move(b));
  }
  ctx.root["slices"] = std::move(jslices);
  ctx.slice_pins_verified = !no_verify_pins && all_pins_ok;

  const auto run_and_record = [&](const std::string& row_name,
                                  const DeepSeekBlockBundleHost& sub,
                                  bool stepwise,
                                  bool warp_sim,
                                  DeepSeekBlockParityTier tier) {
    if (check_stop(ctx)) return;
    DeepSeekBlockRunOutput ref, gpu;
    std::string run_err;
    const bool ok_ref = run_deepseek_blocks_cpu(sub, stepwise, warp_sim, 8, &ref, &run_err);
    const bool ok_gpu = ok_ref && run_deepseek_blocks_gpu(sub, stepwise, &gpu, &run_err);
    const auto pr = ok_gpu ? evaluate_deepseek_block_parity(sub, gpu, ref, tier) : DeepSeekBlockParityResult{};
    nlohmann::ordered_json details = parity_to_json(pr, gpu);
    if (!run_err.empty()) details["error"] = run_err;
    ctx.record_row(row_name, ok_gpu && pr.passed, details);
  };

  // mrfakename slices
  if (loaded.count("mrfakename")) {
    const auto& mr = loaded.at("mrfakename");
    DeepSeekBlockBundleHost sub_l0 = mr;
    sub_l0.layers = {mr.layers.at(0)};
    run_and_record("real_mrfakename_l0_chunk_fp64", sub_l0, false, false, DeepSeekBlockParityTier::RealSingleLayer);

    DeepSeekBlockBundleHost sub_l0_1 = mr;
    sub_l0_1.layers = {mr.layers.at(0), mr.layers.at(1)};
    run_and_record("real_mrfakename_l1_engram_chunk_fp64", sub_l0_1, false, false, DeepSeekBlockParityTier::RealStacked3Layer);

    // Full independent FP64 L2 CSA + Lightning Indexer + Sparse Attention + RoPE + Wo sublayer parity.
    {
      const int T = static_cast<int>(mr.token_ids.size());
      const int dim = mr.cfg.hidden_size;
      std::vector<float> x_attn_in(static_cast<size_t>(T) * dim, 0.0f);
      std::string csa_err;
      bool ok_csa = !mr.layers.empty() && (mr.layers.size() > 2);
      for (int t = 0; ok_csa && t < T; ++t) {
        ok_csa = mr.token_embd.dequantize_row_by_id(
            mr.token_ids[static_cast<size_t>(t)], x_attn_in.data() + static_cast<size_t>(t) * dim, &csa_err);
      }
      DeepSeekCsaSublayerOutput cpu_csa, gpu_csa;
      const bool ok_cpu =
          ok_csa && run_deepseek_csa_sublayer_cpu(mr.cfg, mr.layers.at(2), x_attn_in, T, false, 8, &cpu_csa, &csa_err);
      const bool ok_gpu =
          ok_cpu && run_deepseek_csa_sublayer_gpu(mr.cfg, mr.layers.at(2), x_attn_in, T, &gpu_csa, &csa_err);
      const auto csa_pr = ok_gpu ? evaluate_deepseek_csa_sublayer_parity(mr.cfg, mr.layers.at(2), T, gpu_csa, cpu_csa)
                                 : DeepSeekCsaSublayerParityResult{};
      nlohmann::ordered_json details = {
          {"criterion", csa_pr.criterion},
          {"attn_proj_cos", csa_pr.attn_proj_out.cosine_sim},
          {"attn_proj_rel_l2", csa_pr.attn_proj_out.rel_l2},
          {"attn_proj_bf16_max_ulp_above_floor", csa_pr.attn_proj_out_bf16.max_bf16_ulp_above_floor},
          {"attn_o_cos", csa_pr.attn_o.cosine_sim},
          {"window_kv_cos", csa_pr.window_kv.cosine_sim},
          {"compress_kv_cos", csa_pr.compress_kv.cosine_sim},
          {"comp_partial_kv_cos", csa_pr.comp_partial_kv.cosine_sim},
          {"comp_partial_score_cos", csa_pr.comp_partial_score.cosine_sim},
          {"indexer_k_cos", csa_pr.indexer_k.cosine_sim},
          {"indexer_topk_exact", csa_pr.indexer_topk_exact},
          {"shapes_valid", csa_pr.shapes_valid},
          {"all_finite", csa_pr.all_finite},
          {"elapsed_ms", gpu_csa.elapsed_ms},
          {"peak_vram_bytes", gpu_csa.peak_vram_bytes},
      };
      if (!csa_err.empty()) details["error"] = csa_err;
      ctx.record_row("real_mrfakename_l2_csa_chunk_fp64", ok_gpu && csa_pr.passed, details);
    }

    run_and_record("real_mrfakename_stacked_l0_2_chunk_fp64", mr, false, false, DeepSeekBlockParityTier::RealStacked3Layer);
    run_and_record("real_mrfakename_stacked_l0_2_stepwise_fp64", mr, true, false, DeepSeekBlockParityTier::RealStacked3Layer);
    run_and_record("real_mrfakename_stacked_l0_2_matched_warp_f32", mr, false, true, DeepSeekBlockParityTier::RealMatchedWarpF32);
  }

  // Mix-256G slices + blk13 IQ3_S probe
  if (loaded.count("mix256g")) {
    const auto& mx = loaded.at("mix256g");
    run_and_record("real_mix256g_l1_l2_chunk_fp64", mx, false, false, DeepSeekBlockParityTier::RealStacked3Layer);
    run_and_record("real_mix256g_l1_l2_matched_warp_f32", mx, false, true, DeepSeekBlockParityTier::RealMatchedWarpF32);

    bool probe_ok = false;
    DeepSeekVectorCompareStats v_fp64{}, v_warp{};
    if (!mx.extra_quant_probes.empty()) {
      const auto& pr = mx.extra_quant_probes[0];
      if (pr.dims.size() >= 2 && pr.dims[0] > 0 && pr.dims[1] > 0) {
        DeepSeekTensorSlice single_slot = pr;
        single_slot.dims = {pr.dims[0], pr.dims[1]};
        const int k = static_cast<int>(single_slot.dims[0]);
        const int n = static_cast<int>(single_slot.dims[1]);
        std::vector<float> x(static_cast<size_t>(k));
        for (int i = 0; i < k; ++i) x[i] = 0.05f * std::sin(0.03f * static_cast<float>(i));
        std::vector<float> ref_warp(static_cast<size_t>(n));
        std::vector<float> ref_fp64(static_cast<size_t>(n));
        std::vector<float> w_f32, got;
        std::string probe_err;
        if (single_slot.dequantize_all(&w_f32, &probe_err) &&
            simulate_warp_f32_ggml_linear(x.data(), single_slot, 1, ref_warp.data(), &probe_err)) {
          for (int r = 0; r < n; ++r) {
            double acc = 0.0;
            for (int c = 0; c < k; ++c) {
              acc += static_cast<double>(x[static_cast<size_t>(c)]) *
                     static_cast<double>(w_f32[static_cast<size_t>(r) * k + c]);
            }
            ref_fp64[static_cast<size_t>(r)] = static_cast<float>(acc);
          }
          GpuBuf<uint8_t> dw(single_slot.raw_bytes);
          GpuBuf<float> dx(x), dout(static_cast<size_t>(n));
          if (dw.ok() && dx.ok() && dout.ok() &&
              (launch_ggml_linear_f32(single_slot.ggml_type, dw.ptr, dx.ptr, 1, n, k, dout.ptr) == cudaSuccess) &&
              (cudaDeviceSynchronize() == cudaSuccess) &&
              dout.download(&got)) {
            v_fp64 = compare_f32_vectors_expected(got, ref_fp64, static_cast<size_t>(n));
            v_warp = compare_f32_vectors_expected(got, ref_warp, static_cast<size_t>(n));
            probe_ok = v_fp64.valid() && v_fp64.cosine_sim >= 0.99999 &&
                       v_warp.valid() && v_warp.max_abs < 1e-4f;
          }
        }
      }
    }
    ctx.record_row("real_mix256g_blk13_iq3s_probe",
                   probe_ok,
                   {{"cos_fp64", v_fp64.cosine_sim},
                    {"max_abs_warp", v_warp.max_abs},
                    {"all_valid", v_fp64.valid() && v_warp.valid()}});
  }

  // acrogenesis L2 IQ2_XXS
  if (loaded.count("acrogenesis")) {
    const auto& ac = loaded.at("acrogenesis");
    run_and_record("real_acrogenesis_l2_iq2xxs_chunk_fp64", ac, false, false, DeepSeekBlockParityTier::RealSingleLayer);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  std::setvbuf(stderr, nullptr, _IOLBF, 0);

  std::string slice_manifest = "/mnt/storage/deepseek833_gate1_slices/slice_manifest.json";
  if (const char* env = std::getenv("INGINE_DEEPSEEK_SLICE_MANIFEST"); env != nullptr && *env != '\0') {
    slice_manifest = env;
  }
  std::string expected_manifest_sha256 = kPinnedGate1SliceManifestSha256;
  std::string json_out;
  bool diagnostic_mode = false;
  bool skip_real = false;
  bool no_verify_pins = false;
  bool explicit_cli = false;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--slice-manifest") == 0 && i + 1 < argc) {
      slice_manifest = argv[++i];
      explicit_cli = true;
    } else if (std::strcmp(argv[i], "--slice-manifest-sha256") == 0 && i + 1 < argc) {
      expected_manifest_sha256 = argv[++i];
      explicit_cli = true;
    } else if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
      json_out = argv[++i];
      explicit_cli = true;
    } else if (std::strcmp(argv[i], "--diagnostic") == 0) {
      diagnostic_mode = true;
      explicit_cli = true;
    } else if (std::strcmp(argv[i], "--skip-real") == 0) {
      skip_real = true;
      explicit_cli = true;
    } else if (std::strcmp(argv[i], "--no-verify-pins") == 0) {
      no_verify_pins = true;
      explicit_cli = true;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      return 2;
    }
  }

  if (!diagnostic_mode && (skip_real || no_verify_pins)) {
    std::fprintf(stderr, "Refusing --skip-real / --no-verify-pins without --diagnostic in qualification mode.\n");
    return 2;
  }
  if (!no_verify_pins && !is_valid_sha256_hex(expected_manifest_sha256)) {
    std::fprintf(stderr, "Invalid --slice-manifest-sha256 digest: %s\n", expected_manifest_sha256.c_str());
    return 2;
  }
  if (!diagnostic_mode && expected_manifest_sha256 != kPinnedGate1SliceManifestSha256) {
    std::fprintf(stderr,
                 "Refusing non-pinned --slice-manifest-sha256 in qualification mode (expected %s).\n",
                 kPinnedGate1SliceManifestSha256);
    return 2;
  }

  int dev_count = 0;
  const cudaError_t dev_st = cudaGetDeviceCount(&dev_count);
  if (dev_st == cudaErrorNoDevice || dev_st == cudaErrorInsufficientDriver || dev_count <= 0) {
    std::printf("SKIP: no CUDA GPU available (%s, device_count=%d)\n", cudaGetErrorString(dev_st), dev_count);
    return 77;
  }
  if (dev_st != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(dev_st));
    return 1;
  }

  cudaDeviceProp prop{};
  int drv_ver = 0, rt_ver = 0;
  if (cudaSetDevice(0) != cudaSuccess ||
      cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
      cudaDriverGetVersion(&drv_ver) != cudaSuccess ||
      cudaRuntimeGetVersion(&rt_ver) != cudaSuccess) {
    std::fprintf(stderr, "Failed querying CUDA device 0 properties/versions.\n");
    return 1;
  }

  install_stop_signal_handlers();

  Gate1Context ctx;
  ctx.json_out_path = json_out;
  ctx.diagnostic_mode = diagnostic_mode;
  ctx.root["suite"] = "deepseek_gpu_gate1";
  ctx.root["device_name"] = prop.name;
  ctx.root["compute_capability"] = std::to_string(prop.major) + "." + std::to_string(prop.minor);
  ctx.root["total_global_mem_bytes"] = static_cast<uint64_t>(prop.totalGlobalMem);
  ctx.root["cuda_driver_version"] = drv_ver;
  ctx.root["cuda_runtime_version"] = rt_ver;
  ctx.root["slice_manifest"] = slice_manifest;
  ctx.root["expected_slice_manifest_sha256"] = expected_manifest_sha256;
  ctx.root["rows"] = nlohmann::ordered_json::array();
  if (!ctx.checkpoint(false)) return 1;

  std::printf("DeepSeek-V4.1 Gate 1 on %s (sm_%d%d, %.2f GiB VRAM, mode=%s)\n",
              prop.name,
              prop.major,
              prop.minor,
              static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
              diagnostic_mode ? "diagnostic" : "qualification");

  if (!run_linear_and_core_ops(ctx)) {
    (void)ctx.checkpoint(true);
    return 1;
  }
  if (!run_synthetic_suite(ctx)) {
    (void)ctx.checkpoint(true);
    return 1;
  }

  if (!skip_real) {
    if (!explicit_cli && !std::filesystem::is_regular_file(slice_manifest)) {
      std::printf("SKIP: DeepSeek Gate 1 real slice manifest absent at %s "
                  "(set INGINE_DEEPSEEK_SLICE_MANIFEST or pass --slice-manifest); synthetic CUDA checks passed.\n",
                  slice_manifest.c_str());
      return 77;
    }
    if (!run_real_slice_suite(ctx, slice_manifest, expected_manifest_sha256, no_verify_pins)) {
      (void)ctx.checkpoint(true);
      return 1;
    }
  } else {
    for (const auto& name : deepseek_gate1_required_row_names()) {
      if (name.rfind("real_", 0) == 0) ctx.record_skip(name, "--skip-real diagnostic flag");
    }
  }

  const auto cov = evaluate_deepseek_gate1_coverage(ctx.rows, ctx.diagnostic_mode, ctx.slice_pins_verified);
  if (!ctx.checkpoint(false) || ctx.json_write_error) return 1;
  std::printf("Coverage: status=%s passed=%zu/%zu qualification_passed=%s\n",
              cov.coverage_status.c_str(),
              cov.passed_required_row_count,
              cov.required_row_count,
              cov.qualification_passed ? "true" : "false");

  if (diagnostic_mode) {
    return cov.executed_checks_passed ? 0 : 1;
  }
  return cov.qualification_passed ? 0 : 1;
}
