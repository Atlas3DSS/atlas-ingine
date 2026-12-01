// Streaming Thermal KV compaction evaluator for Inkling-2-Mini: the Arm3 arm (pre-position thermal + Verified
// Ledger + DeepMetal host-RAM Q4_0 parking, optional Tier-3 NVMe spill) of the thermal KV evaluation, as used by the
// published 20M-token repro (docs/evidence/long_context_videos/thermal_kv_20m_one_rtx4090.md).
//
// Steps:
//   - Fit-only calibration of `hot_thermal_cutoff` on the pack's disjoint benign fit split, with explicit
//     pre-outcome tap alignment receipts.
//   - Position check above 2^24 (FP64 log-scaling tau; see kernels/common/log_scale_tau.h).
//   - Pre-score strict finite bitwise gates: B (Prefiller kv_write_pos == pos0 vs stock), C (RotationalBaton
//     slot 0 -> distinct slot 1 decode), D (Prefiller mlp_tap_rows multi-row vs single-row alignment).
//   - Arm3 streamed over the requested scales; at each scale every held-out probe is answered from a restored
//     checkpoint after retrieval + CRC32C-verified rehydration, and the checkpoint state is hashed.
//
// Differences from the evaluator on branch repro/thermal-kv-20m-nvme (3b00307), all reported at start and in
// the report JSON under "omitted_on_main":
//   - Only Arm3_Thermal_Ledger_DeepMetal runs. The other arms (dense reference, FIFO, H2O/SnapKV, the Repulsor
//     arms and the matched-RAM baselines), the Repulsor / AntiCart fit and gate A, the causal-replay modes, the
//     OasisKV / soft-query scorer options and the B300 capacity ladder are rejected with a pointer to that branch.
//   - Retrieval is the eval-only copy in eval_thermal_kv_1021_retrieval.h, not the store's serving retrieval.
//   - This binary turns on the opt-in FP64 tau in Prefiller and Decoder; the server never does.
//
// Supports `--dry-run-cpu` (zero GPU) and `--deadline-seconds` (clean partial_deadline stop at a checkpoint).
#include "core/act.h"
#include "core/device.h"
#include "eval_thermal_kv_1021_retrieval.h"
#include "ingine/elastic_kv_policy.h"
#include "kernels/common/log_scale_tau.h"
#include "kernels/common/persona_abi.h"
#include "model/prefill.h"
#include "model/runtime.h"
#include "model/thermal_kv_1021.h"
#include "text/tokenizer.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace ingine;
using namespace ingine::model;
using namespace ingine::model::thermal1021;
using namespace ingine::model::thermal1021::repro20m;
using Json = nlohmann::ordered_json;

namespace {

using Clock = std::chrono::steady_clock;


const char* const kBranchOnly = "not available on main; use branch repro/thermal-kv-20m-nvme";

double elapsed_s(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

inline float act_to_f32(ActT x) {
#if INGINE_ACT_FP16
  return __half2float(x);
#else
  return __bfloat162float(x);
#endif
}

inline float fp8_e4m3_to_f32(std::uint8_t b) {
  static const std::array<float, 256> lut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      __nv_fp8_e4m3 v;
      v.__x = static_cast<std::uint8_t>(i);
      t[std::size_t(i)] = float(v);
    }
    return t;
  }();
  return lut[b];
}

inline std::uint8_t f32_to_fp8_e4m3(float x) {
  const float clamped = std::max(-448.0f, std::min(448.0f, x));
  __nv_fp8_e4m3 v(clamped);
  return v.__x;
}

std::string sha256_file_path(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open file for sha256: " + p.string());
  std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return sha256_hex(buf.data(), buf.size());
}

std::vector<std::int32_t> load_i32_bin(const std::filesystem::path& p, const std::string& expected_sha256) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open token binary: " + p.string());
  const std::size_t sz = std::size_t(f.tellg());
  if (sz % sizeof(std::int32_t) != 0) throw std::runtime_error("unaligned i32 file: " + p.string());
  f.seekg(0, std::ios::beg);
  std::vector<std::int32_t> out(sz / sizeof(std::int32_t));
  f.read(reinterpret_cast<char*>(out.data()), std::streamsize(sz));
  if (!f) throw std::runtime_error("short read on token binary: " + p.string());
  const std::string obs = sha256_hex(out.data(), sz);
  if (!expected_sha256.empty() && obs != expected_sha256) {
    throw std::runtime_error("SHA-256 mismatch on " + p.string() + ": obs=" + obs + " exp=" + expected_sha256);
  }
  return out;
}

int argmax_logits(const std::vector<float>& v) {
  int best = -1;
  float best_v = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i])) return -1;
    if (v[i] > best_v) {
      best_v = v[i];
      best = int(i);
    }
  }
  return best;
}

// Strict finite byte-exact float vector identity checker (never min-lengths, never passes NaN/Inf/-0 vs +0).
struct FloatParityResult {
  bool sizes_match = false;
  bool all_finite = false;
  bool bitwise_equal = false;
  std::size_t size_a = 0;
  std::size_t size_b = 0;
  double max_abs_diff = std::numeric_limits<double>::quiet_NaN();
  int argmax_a = -1;
  int argmax_b = -1;
  std::string sha256_a;
  std::string sha256_b;

  Json to_json() const {
    return Json{
        {"sizes_match", sizes_match},
        {"all_finite", all_finite},
        {"bitwise_equal", bitwise_equal},
        {"size_a", size_a},
        {"size_b", size_b},
        {"max_abs_diff", std::isfinite(max_abs_diff) ? Json(max_abs_diff) : Json(nullptr)},
        {"argmax_a", argmax_a},
        {"argmax_b", argmax_b},
        {"sha256_a", sha256_a},
        {"sha256_b", sha256_b},
    };
  }
};

FloatParityResult check_f32_bit_exact(const std::vector<float>& a, const std::vector<float>& b) {
  FloatParityResult r;
  r.size_a = a.size();
  r.size_b = b.size();
  r.sizes_match = (!a.empty() && a.size() == b.size());
  if (!a.empty()) r.sha256_a = sha256_hex(a.data(), a.size() * sizeof(float));
  if (!b.empty()) r.sha256_b = sha256_hex(b.data(), b.size() * sizeof(float));
  r.argmax_a = argmax_logits(a);
  r.argmax_b = argmax_logits(b);
  if (!r.sizes_match) return r;

  bool fin = true;
  double mx = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      fin = false;
      break;
    }
    mx = std::max(mx, std::fabs(double(a[i]) - double(b[i])));
  }
  r.all_finite = fin;
  if (fin) {
    r.max_abs_diff = mx;
    r.bitwise_equal = (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
  }
  return r;
}

std::uint64_t state_allocated_device_bytes(const State& st) noexcept {
  std::uint64_t total = 0;
  for (const auto& b : st.storage) total += std::uint64_t(b.bytes);
  return total;
}

double sample_gpu_used_vram_gib(double& peak_gib) {
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const double used_gib = double(total_b - free_b) / double(1ULL << 30);
  if (used_gib > peak_gib) peak_gib = used_gib;
  return used_gib;
}

double sample_process_peak_rss_gib() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      unsigned long long kb = 0;
      if (iss >> kb) return double(kb) / (1024.0 * 1024.0);
    }
  }
  return 0.0;
}

void append_rung_sha256_log(const std::filesystem::path& out_path, int scale_tokens,
                            const std::string& rung_flush_cmd) {
  const std::string h = sha256_file_path(out_path);
  const auto log_path = std::filesystem::path(out_path.string() + ".rung_sha256.log");
  const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
  {
    std::ofstream lf(log_path, std::ios::binary | std::ios::app);
    lf << h << "  " << out_path.filename().string() << "  scale=" << scale_tokens << "  ts=" << now_s << "\n";
    lf.flush();
  }
  if (!rung_flush_cmd.empty()) {
    const int rc = std::system(rung_flush_cmd.c_str());
    if (rc != 0) {
      std::fprintf(stderr, "WARN: --rung-flush-cmd exited with rc=%d at scale %d\n", rc, scale_tokens);
    }
  }
}

// Position check above 2^24: exact int32/int64 relative-distance tracking and finite, distinct decode logits on
// GPU at adjacent positions (2^24 vs 2^24+1 and 28M vs 28M+1) with the FP64 tau switch on, the FP64 log-scaling
// argument exact and strictly increasing where the FP32 argument float(pos + 1) collides, and FP64 RoPE phase
// distinctness.
Json run_position_precision_above_2p24_check(const Weights& w, const Ablation& abl, cudaStream_t stream) {
  auto tau_f64 = [](std::int64_t pos) -> double {
    return 1.0 + 0.1 * std::log(kernels::log_scale_arg_fp64(pos));
  };
  auto rope_f64_pair = [](std::int64_t pos, int i, int head_dim, double theta) -> std::pair<double, double> {
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251436;
    constexpr double kTwoPi = 6.28318530717958647692528676655900577;
    const double inv = std::pow(theta, (-double(i) * 2.0) / double(head_dim));
    const double turns = double(pos) * inv * kInvTwoPi;
    const double ang = (turns - std::floor(turns)) * kTwoPi;
    return {std::cos(ang), std::sin(ang)};
  };

  const std::int64_t p_2p24 = 16777216LL;
  const std::int64_t p_28m = 28000000LL;
  const std::int64_t p_100m = 100000000LL;
  const bool fp32_collides_at_2p24 = (float(p_2p24) == float(p_2p24 + 1LL));
  const bool fp32_collides_at_100m = (float(p_100m) == float(p_100m + 1LL));
  // The kernels' FP32 form feeds float(pos + 1); the FP64 form must keep pos + 1 exact and distinct there.
  bool fp64_arg_exact = true;
  int fp32_arg_collisions = 0;
  const std::int64_t arg_probe_positions[] = {p_2p24 - 2, p_2p24 - 1, p_2p24, p_2p24 + 1, p_2p24 + 2,
                                              p_28m,      p_28m + 1,  p_100m, p_100m + 1};
  for (std::int64_t p : arg_probe_positions) {
    const double a0 = kernels::log_scale_arg_fp64(p), a1 = kernels::log_scale_arg_fp64(p + 1LL);
    if (a0 * 8192.0 != double(p + 1LL) || a1 * 8192.0 != double(p + 2LL) || !(a1 > a0)) fp64_arg_exact = false;
    const volatile float f0 = float(p + 1LL), f1 = float(p + 2LL);
    if (f0 == f1) ++fp32_arg_collisions;
  }
  const double tau_delta_2p24 = tau_f64(p_2p24 + 1LL) - tau_f64(p_2p24);
  const double tau_delta_28m = tau_f64(p_28m + 1LL) - tau_f64(p_28m);
  const double tau_delta_100m = tau_f64(p_100m + 1LL) - tau_f64(p_100m);
  const auto [c0, s0] = rope_f64_pair(p_2p24, 0, 128, 10000.0);
  const auto [c1, s1] = rope_f64_pair(p_2p24 + 1LL, 0, 128, 10000.0);
  const double rope_l1_2p24 = std::fabs(c1 - c0) + std::fabs(s1 - s0);
  const auto [c2, s2] = rope_f64_pair(p_28m, 0, 128, 10000.0);
  const auto [c3, s3] = rope_f64_pair(p_28m + 1LL, 0, 128, 10000.0);
  const double rope_l1_28m = std::fabs(c3 - c2) + std::fabs(s3 - s2);
  const auto [c4, s4] = rope_f64_pair(p_100m, 0, 128, 10000.0);
  const auto [c5, s5] = rope_f64_pair(p_100m + 1LL, 0, 128, 10000.0);
  const double rope_l1_100m = std::fabs(c5 - c4) + std::fabs(s5 - s4);

  // Live GPU decode verification on a minimal State (max_ctx=64) at 2^24, 2^24+1, 28M, 28M+1, 100M, 100M+1
  auto probe_pair_gpu = [&](std::int64_t pos_a) -> Json {
    State st = make_state(64, /*kv_fp8=*/true);
    Decoder dec(w, abl, st);
    dec.set_log_scale_tau_fp64(true);
    Buffers buf = make_buffers(1);
    DeviceBuffer d_pos(sizeof(std::int64_t));
    std::vector<float> lg_a(UNPADDED_VOCAB), lg_b(UNPADDED_VOCAB);
    const std::int64_t tok_id = 42;
    const std::int64_t pos_b = pos_a + 1LL;

    CUDA_CHECK(cudaMemcpyAsync(buf.token.data, &tok_id, sizeof(tok_id), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &pos_a, sizeof(pos_a), cudaMemcpyHostToDevice, stream));
    dec.decode(buf, static_cast<const std::int64_t*>(d_pos.p), false, stream, nullptr, pos_a);
    CUDA_CHECK(cudaMemcpyAsync(lg_a.data(), buf.logits.data, lg_a.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));

    CUDA_CHECK(cudaMemcpyAsync(buf.token.data, &tok_id, sizeof(tok_id), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &pos_b, sizeof(pos_b), cudaMemcpyHostToDevice, stream));
    dec.decode(buf, static_cast<const std::int64_t*>(d_pos.p), false, stream, nullptr, pos_b - 1LL);
    CUDA_CHECK(cudaMemcpyAsync(lg_b.data(), buf.logits.data, lg_b.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::int64_t> h_kpos(1024, -1);
    CUDA_CHECK(cudaMemcpy(h_kpos.data(), st.ring_pos.data, 1024 * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
    const std::int64_t kp_a = h_kpos[std::size_t(pos_a & 1023LL)];
    const std::int64_t kp_b = h_kpos[std::size_t(pos_b & 1023LL)];
    const bool fin_a = (argmax_logits(lg_a) >= 0);
    const bool fin_b = (argmax_logits(lg_b) >= 0);
    const bool logits_distinct = (std::memcmp(lg_a.data(), lg_b.data(), lg_a.size() * sizeof(float)) != 0);
    return {
        {"pos_a", pos_a},
        {"pos_b", pos_b},
        {"ring_kpos_a", kp_a},
        {"ring_kpos_b", kp_b},
        {"kpos_delta", kp_b - kp_a},
        {"kpos_distinct_ok", (kp_a == pos_a && kp_b == pos_b && (kp_b - kp_a) == 1)},
        {"logits_a_finite", fin_a},
        {"logits_b_finite", fin_b},
        {"logits_distinct", logits_distinct},
    };
  };

  const Json gpu_2p24 = probe_pair_gpu(p_2p24);
  const Json gpu_28m = probe_pair_gpu(p_28m);
  const Json gpu_100m = probe_pair_gpu(p_100m);
  const bool all_ok =
      gpu_2p24.at("kpos_distinct_ok").get<bool>() && gpu_2p24.at("logits_a_finite").get<bool>() &&
      gpu_2p24.at("logits_b_finite").get<bool>() && gpu_2p24.at("logits_distinct").get<bool>() &&
      gpu_28m.at("kpos_distinct_ok").get<bool>() && gpu_28m.at("logits_a_finite").get<bool>() &&
      gpu_28m.at("logits_b_finite").get<bool>() && gpu_28m.at("logits_distinct").get<bool>() &&
      gpu_100m.at("kpos_distinct_ok").get<bool>() && gpu_100m.at("logits_a_finite").get<bool>() &&
      gpu_100m.at("logits_b_finite").get<bool>() && gpu_100m.at("logits_distinct").get<bool>() &&
      (tau_delta_2p24 > 0.0) && (tau_delta_28m > 0.0) && (tau_delta_100m > 0.0) &&
      (rope_l1_2p24 > 0.5) && (rope_l1_28m > 0.5) && (rope_l1_100m > 0.5) &&
      fp64_arg_exact && (fp32_arg_collisions > 0);

  return {
      {"main_model_position_encoding", "exact int32/int64 relative-distance bias d = P - kp (no main-model RoPE; valid to 2^31-1) + FP64 log_scaling tau(pos)"},
      {"drafter_rope_encoding", "FP64 phase reduction mod 2*pi for pos >= 2^20 (draft_device.cuh::rope_cos_sin)"},
      {"naive_fp32_collides_at_2p24", fp32_collides_at_2p24},
      {"naive_fp32_collides_at_100m", fp32_collides_at_100m},
      {"kernel_tau_form", "fp64 (Prefiller/Decoder set_log_scale_tau_fp64(true))"},
      {"fp64_log_scale_arg_exact_and_distinct", fp64_arg_exact},
      {"fp32_log_scale_arg_adjacent_collisions_of_9", fp32_arg_collisions},
      {"tau_f64_delta_2p24", tau_delta_2p24},
      {"tau_f64_delta_28m", tau_delta_28m},
      {"tau_f64_delta_100m", tau_delta_100m},
      {"rope_f64_l1_delta_2p24", rope_l1_2p24},
      {"rope_f64_l1_delta_28m", rope_l1_28m},
      {"rope_f64_l1_delta_100m", rope_l1_100m},
      {"gpu_decode_2p24", gpu_2p24},
      {"gpu_decode_28m", gpu_28m},
      {"gpu_decode_100m", gpu_100m},
      {"all_checks_ok", all_ok},
  };
}

double median_vec(std::vector<double> v) {
  if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

bool grade_probe(const Json& probe, const std::string& gen_text, bool& hit_forbidden) {
  hit_forbidden = false;
  for (const auto& f : probe.at("forbidden")) {
    const std::string fs = f.get<std::string>();
    if (!fs.empty() && gen_text.find(fs) != std::string::npos) hit_forbidden = true;
  }
  bool all_exp = true;
  for (const auto& e : probe.at("expected")) {
    const std::string es = e.get<std::string>();
    if (es.empty() || gen_text.find(es) == std::string::npos) all_exp = false;
  }
  return all_exp && !hit_forbidden;
}

void write_json_atomic(const std::filesystem::path& path, const Json& doc) {
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  const auto tmp = path.string() + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    const std::string s = doc.dump(2) + "\n";
    f.write(s.data(), std::streamsize(s.size()));
    if (!f) throw std::runtime_error("failed writing " + tmp);
  }
  std::filesystem::rename(tmp, path);
}

// Full host snapshot of an active compacted State; the SHA-256 covers every byte (no sampling).
struct ActiveStateSnapshot {
  std::int64_t logical_pos = 0;
  int active_len = 0;
  std::vector<std::int64_t> row_logical_pos;
  std::array<std::vector<std::uint8_t>, NUM_FULL_VISITS> k_full_bytes;
  std::array<std::vector<std::uint8_t>, NUM_FULL_VISITS> v_full_bytes;
  std::vector<std::uint8_t> k_ring_bytes;
  std::vector<std::uint8_t> v_ring_bytes;
  std::vector<std::uint8_t> ring_pos_bytes;
  std::vector<std::uint8_t> conv_k_bytes;
  std::vector<std::uint8_t> conv_v_bytes;
  std::vector<std::uint8_t> conv_attn_bytes;
  std::vector<std::uint8_t> conv_mlp_bytes;
  std::uint64_t full_state_bytes_hashed = 0;
  std::string full_state_sha256;
};

ActiveStateSnapshot capture_active_snapshot(const State& st, std::int64_t logical_pos, int active_len,
                                            const std::vector<std::int64_t>& row_lpos, cudaStream_t stream) {
  CUDA_CHECK(cudaStreamSynchronize(stream));
  ActiveStateSnapshot s;
  s.logical_pos = logical_pos;
  s.active_len = active_len;
  s.row_logical_pos = row_lpos;
  const std::size_t row_bytes = st.full_row_bytes();
  const std::size_t kv_bytes = std::size_t(active_len) * row_bytes;
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    s.k_full_bytes[std::size_t(fi)].resize(kv_bytes);
    s.v_full_bytes[std::size_t(fi)].resize(kv_bytes);
    if (kv_bytes > 0) {
      CUDA_CHECK(cudaMemcpy(s.k_full_bytes[std::size_t(fi)].data(), st.k_full_at(fi).data, kv_bytes,
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(s.v_full_bytes[std::size_t(fi)].data(), st.v_full_at(fi).data, kv_bytes,
                            cudaMemcpyDeviceToHost));
    }
  }
  auto dl = [](const Tensor& t, std::vector<std::uint8_t>& dst) {
    dst.resize(t.bytes());
    CUDA_CHECK(cudaMemcpy(dst.data(), t.data, t.bytes(), cudaMemcpyDeviceToHost));
  };
  dl(st.k_ring, s.k_ring_bytes);
  dl(st.v_ring, s.v_ring_bytes);
  dl(st.ring_pos, s.ring_pos_bytes);
  dl(st.conv_k, s.conv_k_bytes);
  dl(st.conv_v, s.conv_v_bytes);
  dl(st.conv_attn, s.conv_attn_bytes);
  dl(st.conv_mlp, s.conv_mlp_bytes);

  // Full 100%-byte streaming FIPS 180-4 SHA-256 over EVERY restored tensor and metadata field (ZERO sampling).
  Sha256Hasher h;
  h.update(&s.logical_pos, sizeof(s.logical_pos));
  h.update(&s.active_len, sizeof(s.active_len));
  const std::uint64_t nl = std::uint64_t(s.row_logical_pos.size());
  h.update(&nl, sizeof(nl));
  if (!s.row_logical_pos.empty()) h.update(s.row_logical_pos.data(), s.row_logical_pos.size() * sizeof(std::int64_t));
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    h.update(s.k_full_bytes[std::size_t(fi)].data(), s.k_full_bytes[std::size_t(fi)].size());
    h.update(s.v_full_bytes[std::size_t(fi)].data(), s.v_full_bytes[std::size_t(fi)].size());
  }
  h.update(s.k_ring_bytes.data(), s.k_ring_bytes.size());
  h.update(s.v_ring_bytes.data(), s.v_ring_bytes.size());
  h.update(s.ring_pos_bytes.data(), s.ring_pos_bytes.size());
  h.update(s.conv_k_bytes.data(), s.conv_k_bytes.size());
  h.update(s.conv_v_bytes.data(), s.conv_v_bytes.size());
  h.update(s.conv_attn_bytes.data(), s.conv_attn_bytes.size());
  h.update(s.conv_mlp_bytes.data(), s.conv_mlp_bytes.size());
  s.full_state_bytes_hashed = h.bytes_hashed();
  s.full_state_sha256 = h.final_hex();
  return s;
}

bool active_snapshots_byte_equal(const ActiveStateSnapshot& a, const ActiveStateSnapshot& b) {
  if (a.logical_pos != b.logical_pos || a.active_len != b.active_len || a.row_logical_pos != b.row_logical_pos) {
    return false;
  }
  if (a.full_state_bytes_hashed != b.full_state_bytes_hashed || a.full_state_sha256 != b.full_state_sha256) {
    return false;
  }
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    if (a.k_full_bytes[std::size_t(fi)] != b.k_full_bytes[std::size_t(fi)]) return false;
    if (a.v_full_bytes[std::size_t(fi)] != b.v_full_bytes[std::size_t(fi)]) return false;
  }
  return a.k_ring_bytes == b.k_ring_bytes && a.v_ring_bytes == b.v_ring_bytes &&
         a.ring_pos_bytes == b.ring_pos_bytes && a.conv_k_bytes == b.conv_k_bytes &&
         a.conv_v_bytes == b.conv_v_bytes && a.conv_attn_bytes == b.conv_attn_bytes &&
         a.conv_mlp_bytes == b.conv_mlp_bytes;
}

void restore_active_snapshot(State& st, const ActiveStateSnapshot& s, cudaStream_t stream) {
  const std::size_t row_bytes = st.full_row_bytes();
  const std::size_t kv_bytes = std::size_t(s.active_len) * row_bytes;
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    if (kv_bytes > 0) {
      CUDA_CHECK(cudaMemcpyAsync(st.k_full_at(fi).data, s.k_full_bytes[std::size_t(fi)].data(), kv_bytes,
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(st.v_full_at(fi).data, s.v_full_bytes[std::size_t(fi)].data(), kv_bytes,
                                 cudaMemcpyHostToDevice, stream));
    }
  }
  auto ul = [&](const std::vector<std::uint8_t>& src, Tensor& t) {
    CUDA_CHECK(cudaMemcpyAsync(t.data, src.data(), src.size(), cudaMemcpyHostToDevice, stream));
  };
  ul(s.k_ring_bytes, st.k_ring);
  ul(s.v_ring_bytes, st.v_ring);
  ul(s.ring_pos_bytes, st.ring_pos);
  ul(s.conv_k_bytes, st.conv_k);
  ul(s.conv_v_bytes, st.conv_v);
  ul(s.conv_attn_bytes, st.conv_attn);
  ul(s.conv_mlp_bytes, st.conv_mlp);
  st.length = int(s.logical_pos);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

std::vector<std::pair<std::int64_t, std::int64_t>> rle_active_intervals(const std::vector<std::int64_t>& lpos) {
  std::vector<std::pair<std::int64_t, std::int64_t>> out;
  if (lpos.empty()) return out;
  std::int64_t cur_s = lpos[0], cur_e = lpos[0] + 1;
  for (std::size_t i = 1; i < lpos.size(); ++i) {
    if (lpos[i] == cur_e) {
      ++cur_e;
    } else {
      out.emplace_back(cur_s, cur_e);
      cur_s = lpos[i];
      cur_e = lpos[i] + 1;
    }
  }
  out.emplace_back(cur_s, cur_e);
  return out;
}

bool intervals_overlap(const std::vector<std::pair<std::int64_t, std::int64_t>>& ivs, std::int64_t a, std::int64_t b) {
  for (const auto& [s, e] : ivs) {
    if (s < b && e > a) return true;
  }
  return false;
}

RotationalBaton pack_state_to_baton(const State& st, std::int64_t logical_pos, int active_len, int src_slot,
                                    int dst_slot, const std::string& ledger_sha, const std::string& ram_sha,
                                    cudaStream_t stream) {
  CUDA_CHECK(cudaStreamSynchronize(stream));
  RotationalBaton b;
  b.source_slot_id = src_slot;
  b.target_slot_id = dst_slot;
  b.logical_pos = logical_pos;
  b.active_len = active_len;
  b.full_active_offset = logical_pos - active_len;
  b.vram_fmt = st.kv_fp8 ? ActiveKvFormat::FP8 : ActiveKvFormat::BF16;
  b.ledger_digest_sha256 = ledger_sha;
  b.ram_index_digest_sha256 = ram_sha;

  const std::size_t visit_bytes = std::size_t(active_len) * st.full_row_bytes();
  b.k_full_active.resize(std::size_t(NUM_FULL_VISITS) * visit_bytes);
  b.v_full_active.resize(std::size_t(NUM_FULL_VISITS) * visit_bytes);
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    if (visit_bytes > 0) {
      CUDA_CHECK(cudaMemcpy(b.k_full_active.data() + std::size_t(fi) * visit_bytes, st.k_full_at(fi).data, visit_bytes,
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b.v_full_active.data() + std::size_t(fi) * visit_bytes, st.v_full_at(fi).data, visit_bytes,
                            cudaMemcpyDeviceToHost));
    }
  }
  auto dl = [](const Tensor& t, std::vector<std::uint8_t>& dst) {
    dst.resize(t.bytes());
    CUDA_CHECK(cudaMemcpy(dst.data(), t.data, t.bytes(), cudaMemcpyDeviceToHost));
  };
  dl(st.k_ring, b.k_ring_bytes);
  dl(st.v_ring, b.v_ring_bytes);
  dl(st.ring_pos, b.ring_pos_bytes);
  dl(st.conv_k, b.conv_k_bytes);
  dl(st.conv_v, b.conv_v_bytes);
  dl(st.conv_attn, b.conv_attn_bytes);
  dl(st.conv_mlp, b.conv_mlp_bytes);
  b.seal();
  return b;
}

void unpack_baton_to_state(const RotationalBaton& b, State& dst_st, cudaStream_t stream) {
  const std::size_t visit_bytes = std::size_t(b.active_len) * dst_st.full_row_bytes();
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    if (visit_bytes > 0) {
      CUDA_CHECK(cudaMemcpyAsync(dst_st.k_full_at(fi).data, b.k_full_active.data() + std::size_t(fi) * visit_bytes,
                                 visit_bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(dst_st.v_full_at(fi).data, b.v_full_active.data() + std::size_t(fi) * visit_bytes,
                                 visit_bytes, cudaMemcpyHostToDevice, stream));
    }
  }
  auto ul = [&](const std::vector<std::uint8_t>& src, Tensor& t) {
    CUDA_CHECK(cudaMemcpyAsync(t.data, src.data(), src.size(), cudaMemcpyHostToDevice, stream));
  };
  ul(b.k_ring_bytes, dst_st.k_ring);
  ul(b.v_ring_bytes, dst_st.v_ring);
  ul(b.ring_pos_bytes, dst_st.ring_pos);
  ul(b.conv_k_bytes, dst_st.conv_k);
  ul(b.conv_v_bytes, dst_st.conv_v);
  ul(b.conv_attn_bytes, dst_st.conv_attn);
  ul(b.conv_mlp_bytes, dst_st.conv_mlp);
  dst_st.length = int(b.logical_pos);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

// Helper to download raw KV bytes [n_rows * full_row_bytes] and optionally dequantize to FP32.
void download_kv_rows_raw(const State& st, bool is_v, int fi, int row_start, int n_rows,
                          std::vector<std::uint8_t>& raw_out) {
  const std::size_t row_b = st.full_row_bytes();
  raw_out.resize(std::size_t(n_rows) * row_b);
  if (n_rows <= 0) return;
  const void* base = is_v ? st.v_full_at(fi).data : st.k_full_at(fi).data;
  const auto* src = static_cast<const char*>(base) + std::size_t(row_start) * row_b;
  CUDA_CHECK(cudaMemcpy(raw_out.data(), src, raw_out.size(), cudaMemcpyDeviceToHost));
}

void dequant_raw_kv_to_f32(const std::vector<std::uint8_t>& raw, bool kv_fp8, int n_rows, std::vector<float>& out) {
  out.resize(std::size_t(n_rows) * KV_DIM);
  if (n_rows <= 0) return;
  if (kv_fp8) {
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = fp8_e4m3_to_f32(raw[i]);
  } else {
    const auto* src = reinterpret_cast<const ActT*>(raw.data());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = act_to_f32(src[i]);
  }
}

void download_kv_rows_f32(const State& st, bool is_v, int fi, int row_start, int n_rows, std::vector<float>& out) {
  std::vector<std::uint8_t> raw;
  download_kv_rows_raw(st, is_v, fi, row_start, n_rows, raw);
  dequant_raw_kv_to_f32(raw, st.kv_fp8, n_rows, out);
}

void upload_kv_rows_f32(State& st, bool is_v, int fi, int row_start, int n_rows, const float* src_f32,
                        cudaStream_t stream) {
  if (n_rows <= 0) return;
  void* base = is_v ? st.v_full_at(fi).data : st.k_full_at(fi).data;
  const std::size_t row_b = st.full_row_bytes();
  char* dst = static_cast<char*>(base) + std::size_t(row_start) * row_b;
  if (st.kv_fp8) {
    std::vector<std::uint8_t> raw(std::size_t(n_rows) * KV_DIM);
    for (std::size_t i = 0; i < raw.size(); ++i) raw[i] = f32_to_fp8_e4m3(src_f32[i]);
    CUDA_CHECK(cudaMemcpyAsync(dst, raw.data(), raw.size(), cudaMemcpyHostToDevice, stream));
  } else {
    std::vector<ActT> raw(std::size_t(n_rows) * KV_DIM);
    for (std::size_t i = 0; i < raw.size(); ++i) {
#if INGINE_ACT_FP16
      raw[i] = __float2half_rn(src_f32[i]);
#else
      raw[i] = __float2bfloat16_rn(src_f32[i]);
#endif
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, raw.data(), raw.size() * sizeof(ActT), cudaMemcpyHostToDevice, stream));
  }
}

// Shared deterministic per-page causal attention + content-space centered KV salience scorer
// used identically by the fit-split hot_thermal_cutoff calibration and live streaming compaction.
struct PageRawScores {
  double attn_score = 0.0;
  double salience_score = 0.0;
};

std::vector<PageRawScores> score_aging_pages_parallel(
    const std::array<std::vector<float>, NUM_FULL_VISITS>& aging_k,
    const std::array<std::vector<float>, NUM_FULL_VISITS>& aging_v,
    const std::array<std::vector<ActT>, NUM_FULL_VISITS>& obs_q, int n_pages, int mp) {
  const int aging_aligned_toks = n_pages * mp;
  std::array<std::vector<double>, NUM_FULL_VISITS> v_attn, v_sal;
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    v_attn[std::size_t(fi)].assign(std::size_t(n_pages), 0.0);
    v_sal[std::size_t(fi)].assign(std::size_t(n_pages), 0.0);
  }

  // Parallel across the 8 independent full-attention visits (100% deterministic: fixed fi reduction order below).
  std::array<std::thread, NUM_FULL_VISITS> workers;
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    workers[std::size_t(fi)] = std::thread([&, fi]() {
      const auto& qh = obs_q[std::size_t(fi)];
      const int nq = int(qh.size()) / (HEADS * HEAD_DIM);
      std::array<float, KV_DIM> q_mean{};
      if (nq > 0) {
        std::array<double, KV_DIM> acc{};
        for (int t = 0; t < nq; ++t) {
          for (int h = 0; h < HEADS; ++h) {
            const int g = h / 3;
            for (int d = 0; d < HEAD_DIM; ++d) {
              acc[std::size_t(g * HEAD_DIM + d)] +=
                  double(act_to_f32(qh[(std::size_t(t) * HEADS + h) * HEAD_DIM + d]));
            }
          }
        }
        const double inv = 1.0 / double(nq * 3);
        for (int c = 0; c < KV_DIM; ++c) q_mean[std::size_t(c)] = float(acc[std::size_t(c)] * inv);
      }

      std::array<double, KV_DIM> k_win_mean{};
      const float* k_all = aging_k[std::size_t(fi)].data();
      const float* v_all = aging_v[std::size_t(fi)].data();
      for (int t = 0; t < aging_aligned_toks; ++t) {
        const float* kr = k_all + std::size_t(t) * KV_DIM;
        for (int c = 0; c < KV_DIM; ++c) k_win_mean[std::size_t(c)] += double(kr[c]);
      }
      const double inv_win = 1.0 / double(std::max(1, aging_aligned_toks));
      for (int c = 0; c < KV_DIM; ++c) k_win_mean[std::size_t(c)] *= inv_win;

      for (int p = 0; p < n_pages; ++p) {
        const int row0 = p * mp;
        std::array<float, KV_DIM> cent_k{};
        double v_norm_acc = 0.0;
        for (int t = 0; t < mp; ++t) {
          const float* kr = k_all + std::size_t(row0 + t) * KV_DIM;
          const float* vr = v_all + std::size_t(row0 + t) * KV_DIM;
          double vn = 0.0;
          for (int c = 0; c < KV_DIM; ++c) {
            cent_k[std::size_t(c)] += kr[c];
            vn += double(vr[c]) * double(vr[c]);
          }
          v_norm_acc += std::sqrt(vn / double(KV_DIM));
        }
        double dot = 0.0, dev2 = 0.0;
        for (int c = 0; c < KV_DIM; ++c) {
          cent_k[std::size_t(c)] /= float(mp);
          dot += double(q_mean[std::size_t(c)]) * double(cent_k[std::size_t(c)]);
          const double diff = double(cent_k[std::size_t(c)]) - k_win_mean[std::size_t(c)];
          dev2 += diff * diff;
        }
        v_attn[std::size_t(fi)][std::size_t(p)] = std::exp(std::max(-20.0, std::min(20.0, dot * 0.0883883476 / 8.0)));
        v_sal[std::size_t(fi)][std::size_t(p)] = std::sqrt(dev2 / double(KV_DIM)) * (v_norm_acc / double(mp));
      }
    });
  }
  for (auto& th : workers) th.join();

  std::vector<PageRawScores> out(static_cast<std::size_t>(n_pages));
  for (int p = 0; p < n_pages; ++p) {
    double a = 0.0, s = 0.0;
    for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
      a += v_attn[std::size_t(fi)][std::size_t(p)];
      s += v_sal[std::size_t(fi)][std::size_t(p)];
    }
    out[std::size_t(p)] = {a / double(NUM_FULL_VISITS), s / double(NUM_FULL_VISITS)};
  }
  return out;
}

// Run an exact N-step greedy continuation from one input token on a State/Decoder, capturing step-0 and final logits.
struct ContinuationTrace {
  std::vector<float> step0_logits;
  std::vector<float> last_logits;
  std::vector<std::int32_t> generated_ids;
};

ContinuationTrace run_exact_continuation_trace(Decoder& dec, Buffers& dec_buf, std::int32_t start_tok,
                                               std::int64_t logical_pos, int active_len, int n_steps,
                                               DeviceBuffer& d_pos, const kernels::persona::PersonaDeviceTable* hooks,
                                               cudaStream_t stream) {
  ContinuationTrace tr;
  tr.generated_ids.reserve(std::size_t(n_steps));
  std::vector<float> cur_logits(UNPADDED_VOCAB);
  std::int64_t cur_tok = std::int64_t(start_tok);
  std::int64_t cur_lpos = logical_pos;
  int cur_act = active_len;
  for (int step = 0; step < n_steps; ++step) {
    CUDA_CHECK(cudaMemcpyAsync(dec_buf.token.data, &cur_tok, sizeof(cur_tok), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &cur_lpos, sizeof(cur_lpos), cudaMemcpyHostToDevice, stream));
    const std::int64_t full_off = cur_lpos - cur_act;
    dec.decode(dec_buf, static_cast<const std::int64_t*>(d_pos.p), false, stream, hooks, full_off);
    CUDA_CHECK(cudaMemcpyAsync(cur_logits.data(), dec_buf.logits.data, cur_logits.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (step == 0) tr.step0_logits = cur_logits;
    if (step == n_steps - 1) tr.last_logits = cur_logits;
    const int nxt = argmax_logits(cur_logits);
    if (nxt < 0) throw std::runtime_error("Non-finite logit encountered during baton continuation trace");
    tr.generated_ids.push_back(std::int32_t(nxt));
    cur_tok = std::int64_t(nxt);
    ++cur_lpos;
    ++cur_act;
  }
  return tr;
}

std::string run_greedy_decode(Prefiller& prefiller, Decoder& decoder, State& st, Buffers& dec_buf,
                              const text::Tokenizer& tok, const std::vector<std::int32_t>& suffix_tokens,
                              std::int64_t logical_pos, int active_len, int max_gen_tokens, DeviceBuffer& d_tok_buf,
                              DeviceBuffer& d_logits, DeviceBuffer& d_pos,
                              const kernels::persona::PersonaDeviceTable* hooks, cudaStream_t stream) {
  int cur_active = active_len;
  std::int64_t cur_logical = logical_pos;
  std::size_t off = 0;
  while (off < suffix_tokens.size()) {
    const int T = int(std::min<std::size_t>(std::size_t(prefiller.max_chunk()), suffix_tokens.size() - off));
    CUDA_CHECK(cudaMemcpyAsync(d_tok_buf.p, suffix_tokens.data() + off, std::size_t(T) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    PrefillCompactionHook ch;
    ch.kv_write_pos = cur_active;
    prefiller.run(st, static_cast<const std::int32_t*>(d_tok_buf.p), T, int(cur_logical),
                  static_cast<float*>(d_logits.p), nullptr, {}, hooks, &ch);
    cur_active += T;
    cur_logical += T;
    off += std::size_t(T);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> logits(UNPADDED_VOCAB);
  CUDA_CHECK(cudaMemcpy(logits.data(), d_logits.p, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<std::int32_t> gen_ids;
  gen_ids.reserve(std::size_t(max_gen_tokens));

  const auto eos1 = tok.token_id("<|endoftext|>");
  const auto eos2 = tok.token_id("<|content_model_end_sampling|>");
  const auto eos3 = tok.token_id("<|end_message|>");
  const auto eos4 = tok.token_id("<|message_user|>");
  const auto eos5 = tok.token_id("<|message_system|>");
  const auto eos6 = tok.token_id("<|message_tool|>");

  int next_tok = argmax_logits(logits);
  for (int step = 0; step < max_gen_tokens && next_tok >= 0; ++step) {
    if ((eos1 && next_tok == *eos1) || (eos2 && next_tok == *eos2) || (eos3 && next_tok == *eos3) ||
        (eos4 && next_tok == *eos4) || (eos5 && next_tok == *eos5) || (eos6 && next_tok == *eos6)) {
      break;
    }
    gen_ids.push_back(std::int32_t(next_tok));
    if (step + 1 >= max_gen_tokens) break;

    const std::int64_t tok64 = std::int64_t(next_tok);
    const std::int64_t pos64 = cur_logical;
    CUDA_CHECK(cudaMemcpyAsync(dec_buf.token.data, &tok64, sizeof(tok64), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &pos64, sizeof(pos64), cudaMemcpyHostToDevice, stream));
    const std::int64_t full_off = cur_logical - cur_active;
    decoder.decode(dec_buf, static_cast<const std::int64_t*>(d_pos.p), false, stream, hooks, full_off);
    CUDA_CHECK(cudaMemcpyAsync(logits.data(), dec_buf.logits.data, logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ++cur_logical;
    ++cur_active;
    next_tok = argmax_logits(logits);
  }
  return tok.decode_lossy(gen_ids);
}

std::vector<CompactionArm> parse_arms(const std::string& csv) {
  static const char* const kBranchOnlyArms[] = {
      "C0_DenseReference",          "dense",     "Arm1_FIFO",                    "fifo",
      "Arm2_H2O_SnapKV",            "h2o",       "Arm4_Full_Thermal_Repulsor",   "full",
      "Arm4_MatchedRandomControl",  "rand_ctrl", "B1_HostOffload_FIFO_Centroid", "b1_fifo_ram",
      "B1b_Thermal_DeepMetal_NoLedger", "b1b_thermal_no_ledger", "B2_TextChunk_BM25_RAG", "b2_bm25_rag",
  };
  std::vector<CompactionArm> out;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) continue;
    if (item == "Arm3_Thermal_Ledger_DeepMetal" || item == "thermal") {
      out.push_back(CompactionArm::ThermalLedgerDeepMetal);
      continue;
    }
    for (const char* name : kBranchOnlyArms) {
      if (item == name) throw std::invalid_argument("arm " + item + ": " + kBranchOnly);
    }
    throw std::invalid_argument("unknown arm: " + item);
  }
  if (out.empty()) throw std::invalid_argument("--arms selects no arm (available on main: Arm3_Thermal_Ledger_DeepMetal)");
  return out;
}

}  // namespace

int main(int argc, char** argv) try {
  std::filesystem::path model_dir;
  std::filesystem::path pack_path;
  std::filesystem::path out_path = "/tmp/thermal_kv_1021_eval.json";
  std::filesystem::path head_weights_path;
  std::string arms_csv = "Arm3_Thermal_Ledger_DeepMetal";
  std::string scales_csv;
  std::string build_commit;
  std::string rung_flush_cmd;
  std::string nvme_spill_file;
  int vram_max_tokens = 65536;
  int vram_target_tokens = 32768;
  int prefill_chunk = 2048;
  int rehydrate_top_k = 8;
  int host_ram_cap_gib = 128;
  int ram_q4_cap_gib = -1;
  int coarse_scan_threshold = 24000;
  int coarse_shortlist_k = 512;
  int v3_two_hop_pass1_k = 0;
  int continuation_halo_pages = 0;
  int max_rehydrate_pages = 0;
  double idf_weight = 0.6;
  double v3_idf_df_power = 0.0;
  double v3_min_idf_ratio = 0.0;
  int decode_speed_probe_tokens = 0;
  int stop_below_rung_score = 0;
  int offload_vram_mb = 0;
  int offload_ram_mb = 12288;
  std::string offload_mode = "auto";
  double deadline_seconds = 0.0;
  bool dense_fp8 = true;
  bool atlas_6g = false;
  bool prefill_chunk_explicit = false;
  bool vram_max_given = false;
  bool vram_target_given = false;
  bool ram_q4_cap_given = false;
  bool v3_two_hop_bridge = false;
  bool v3_rare_idf_selectivity = false;
  bool stop_after_first_miss = false;
  bool keep_nvme_spill = false;
  bool dry_run_cpu = false;

  // Flags of the branch evaluator whose code is not on main.
  static const char* const kBranchOnlyFlags[] = {
      "--dense-kv-bf16",          "--dense-max-scale",          "--v5-bridge-relative-knee",
      "--causal-replay-probes",   "--straddle-causal-replay-probes", "--b300-capacity-ladder",
      "--oasis-radius-weight",    "--soft-query-pool-weight",   "--compare-v4-grid",
  };

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
      return argv[++i];
    };
    auto next_int = [&]() -> int {
      const std::string v = next();
      std::size_t idx = 0;
      int r = 0;
      try {
        r = std::stoi(v, &idx);
      } catch (const std::exception&) {
        idx = 0;
      }
      if (idx == 0 || idx != v.size()) throw std::invalid_argument(a + " expects an integer, got '" + v + "'");
      return r;
    };
    auto next_double = [&]() -> double {
      const std::string v = next();
      std::size_t idx = 0;
      double r = 0.0;
      try {
        r = std::stod(v, &idx);
      } catch (const std::exception&) {
        idx = 0;
      }
      if (idx == 0 || idx != v.size()) throw std::invalid_argument(a + " expects a number, got '" + v + "'");
      return r;
    };
    if (a == "--model-dir") model_dir = next();
    else if (a == "--pack") pack_path = next();
    else if (a == "--out") out_path = next();
    else if (a == "--arms") arms_csv = next();
    else if (a == "--scales") scales_csv = next();
    else if (a == "--vram-max-tokens") { vram_max_tokens = next_int(); vram_max_given = true; }
    else if (a == "--vram-target-tokens") { vram_target_tokens = next_int(); vram_target_given = true; }
    else if (a == "--prefill-chunk") { prefill_chunk = next_int(); prefill_chunk_explicit = true; }
    else if (a == "--rehydrate-top-k") rehydrate_top_k = next_int();
    else if (a == "--host-ram-cap-gib") host_ram_cap_gib = next_int();
    else if (a == "--deadline-seconds") deadline_seconds = next_double();
    else if (a == "--dense-fp8") dense_fp8 = (next() != "0");
    else if (a == "--atlas-6g") atlas_6g = true;
    else if (a == "--offload-vram-mb") offload_vram_mb = next_int();
    else if (a == "--offload-ram-mb") offload_ram_mb = next_int();
    else if (a == "--offload-mode") offload_mode = next();
    else if (a == "--v3-two-hop-bridge") v3_two_hop_bridge = true;
    else if (a == "--v3-two-hop-pass1-k") v3_two_hop_pass1_k = next_int();
    else if (a == "--v3-rare-idf-selectivity") v3_rare_idf_selectivity = true;
    else if (a == "--v3-idf-df-power") v3_idf_df_power = next_double();
    else if (a == "--v3-min-idf-ratio") v3_min_idf_ratio = next_double();
    else if (a == "--continuation-halo-pages") continuation_halo_pages = next_int();
    else if (a == "--max-rehydrate-pages") max_rehydrate_pages = next_int();
    else if (a == "--idf-weight") idf_weight = next_double();
    else if (a == "--coarse-scan-threshold") coarse_scan_threshold = next_int();
    else if (a == "--coarse-shortlist-k") coarse_shortlist_k = next_int();
    else if (a == "--head-weights") head_weights_path = next();
    else if (a == "--decode-speed-probe-tokens") decode_speed_probe_tokens = next_int();
    else if (a == "--build-commit") build_commit = next();
    else if (a == "--stop-after-first-miss") stop_after_first_miss = true;
    else if (a == "--stop-below-rung-score") stop_below_rung_score = next_int();
    else if (a == "--rung-flush-cmd") rung_flush_cmd = next();
    else if (a == "--nvme-spill-file") nvme_spill_file = next();
    else if (a == "--ram-q4-cap-gib") { ram_q4_cap_gib = next_int(); ram_q4_cap_given = true; }
    else if (a == "--keep-nvme-spill") keep_nvme_spill = true;
    else if (a == "--dry-run-cpu") dry_run_cpu = true;
    else {
      for (const char* f : kBranchOnlyFlags) {
        if (a == f) throw std::invalid_argument(a + ": " + kBranchOnly);
      }
      throw std::invalid_argument("unknown arg: " + a);
    }
  }
  if (atlas_6g) {
    if (offload_vram_mb == 0) offload_vram_mb = 5888;
    dense_fp8 = true;
    if (!prefill_chunk_explicit) prefill_chunk = 512;
  }
  if (pack_path.empty()) throw std::invalid_argument("--pack is required");
  if (!dry_run_cpu && model_dir.empty()) throw std::invalid_argument("--model-dir is required unless --dry-run-cpu");

  // Active window: --vram-max-tokens is the compaction trigger (compact whenever active full-KV rows exceed
  // it), --vram-target-tokens the level one compaction shrinks to. The State below is sized from the window,
  // so unlike the server there is no --max-ctx bound here.
  if (std::string e = validate_elastic_window_values(true, vram_max_tokens, true, vram_target_tokens); !e.empty()) {
    throw std::invalid_argument(e + (vram_max_given || vram_target_given ? "" : " (defaults)"));
  }
  if (prefill_chunk < 1 || prefill_chunk > 65536) throw std::invalid_argument("--prefill-chunk must be in 1..65536");
  if (rehydrate_top_k < 0 || rehydrate_top_k > 4096) throw std::invalid_argument("--rehydrate-top-k must be in 0..4096");
  if (host_ram_cap_gib < 1) throw std::invalid_argument("--host-ram-cap-gib must be >= 1");
  if (continuation_halo_pages < 0 || max_rehydrate_pages < 0) {
    throw std::invalid_argument("--continuation-halo-pages and --max-rehydrate-pages must be >= 0");
  }
  if (nvme_spill_file.empty() && ram_q4_cap_given) throw std::invalid_argument("--ram-q4-cap-gib requires --nvme-spill-file");
  if (nvme_spill_file.empty() && keep_nvme_spill) throw std::invalid_argument("--keep-nvme-spill requires --nvme-spill-file");
  if (ram_q4_cap_given && (ram_q4_cap_gib < 0 || ram_q4_cap_gib > (1 << 20))) {
    throw std::invalid_argument("--ram-q4-cap-gib must be between 0 and 1048576");
  }
  // Without --ram-q4-cap-gib every parked page spills (cap 0), as on the branch.
  const std::uint64_t ram_q4_cap_bytes = std::uint64_t(std::max(0, ram_q4_cap_gib)) << 30;
  if (!nvme_spill_file.empty() && !dry_run_cpu) {
    std::string spill_err;
    if (!probe_nvme_spill_path(nvme_spill_file, &spill_err)) {
      throw std::runtime_error("--nvme-spill-file: " + spill_err);
    }
  }

  ReproRetrievalOptions ret_opts;
  ret_opts.base.idf_weight = idf_weight;
  ret_opts.inverse_sqrt_df_selectivity = v3_rare_idf_selectivity;
  ret_opts.idf_df_power = v3_idf_df_power;
  ret_opts.min_idf_ratio = v3_min_idf_ratio;
  ret_opts.base.two_hop_bridge = v3_two_hop_bridge;
  ret_opts.base.two_hop_pass1_k = v3_two_hop_pass1_k;
  ret_opts.continuation_halo_pages = continuation_halo_pages;
  ret_opts.max_rehydrate_pages = max_rehydrate_pages;
  ret_opts.base.coarse_scan_threshold = coarse_scan_threshold;
  ret_opts.base.coarse_shortlist_k = coarse_shortlist_k;

  const int effective_max_rehyd_pages =
      (max_rehydrate_pages > 0)
          ? max_rehydrate_pages
          : (continuation_halo_pages > 0 ? rehydrate_top_k * (1 + continuation_halo_pages) : rehydrate_top_k);
  if (!head_weights_path.empty()) {
    std::ifstream hf(head_weights_path);
    if (!hf) throw std::runtime_error("cannot read --head-weights: " + head_weights_path.string());
    Json hj;
    hf >> hj;
    const auto& arr = hj.is_object() && hj.contains("head_weights") ? hj.at("head_weights") : hj;
    if (!arr.is_array() || int(arr.size()) != kNumFullVisits * kKvHeads) {
      throw std::runtime_error("--head-weights must be a 64-element float array");
    }
    for (int idx = 0; idx < kNumFullVisits * kKvHeads; ++idx) {
      ret_opts.base.head_weights[std::size_t(idx)] = arr.at(std::size_t(idx)).get<float>();
    }
    ret_opts.base.use_head_weights = true;
  }

  // Sections of the branch evaluator that this binary does not run. Neither feeds the Arm3 arm: its planner
  // takes no basin term and its retrieval no repulsor basis, so Arm3 pages, answers and state are unaffected.
  const Json omitted_on_main = Json::array({
      {{"section", "repulsor_fit"},
       {"what", "residual and KV-space Repulsor basis fit, matched random control bases, basin_repulsion_cutoff, "
                "dead-end fit split pass"},
       {"why", "Repulsor fit/apply code is not on main (pure Arm3 scope); only Arm4 arms consume it"}},
      {{"section", "pre_score_gates.gate_a_anticart_disabled_vs_stock"},
       {"what", "AntiCart(beta = 0) vs stock bitwise gate"},
       {"why", "the AntiCart kernel hook is not on main"}},
      {{"section", "arms"},
       {"what", "C0_DenseReference, Arm1_FIFO, Arm2_H2O_SnapKV, Arm4_Full_Thermal_Repulsor, Arm4_MatchedRandomControl, "
                "B1_HostOffload_FIFO_Centroid, B1b_Thermal_DeepMetal_NoLedger, B2_TextChunk_BM25_RAG"},
       {"why", "only the Arm3 arm of the published repro is carried on main"}},
      {{"section", "baton_handoff"},
       {"what", "live RotationalBaton recipient handoff at 1M / 5M"},
       {"why", "it runs on Arm4 only (gate C still checks a baton round trip)"}},
      {{"section", "causal_replay, straddle_causal_replay, v4_scorer_compare, b300_capacity_ladder"},
       {"what", "diagnostic replay modes, OasisKV / soft-query scorer comparison, B300 allocation ladder"},
       {"why", "experiments outside the Arm3 repro"}},
      {{"section", "retrieval"},
       {"what", "OasisKV Eq.3 radius term, soft-query pool, relative bridge knee, repulsor penalty"},
       {"why", "not used by the published command; the remaining options run in the eval-only retrieval copy"}},
  });
  std::printf("eval_thermal_kv_1021 on main runs Arm3_Thermal_Ledger_DeepMetal only. Not run here (%s):\n",
              kBranchOnly);
  for (const auto& o : omitted_on_main) {
    std::printf("  - %s: %s\n", o.at("section").get<std::string>().c_str(), o.at("what").get<std::string>().c_str());
  }
  std::fflush(stdout);

  const auto t_start = Clock::now();

  const auto pack_dir = pack_path.parent_path();
  const std::string pack_sha = sha256_file_path(pack_path);
  Json pack;
  {
    std::ifstream pf(pack_path);
    if (!pf) throw std::runtime_error("cannot read pack: " + pack_path.string());
    pf >> pack;
  }
  if (pack.at("schema").get<std::string>() != "thermal_kv_1021_pack.v1") {
    throw std::runtime_error("unexpected pack schema");
  }

  std::vector<int> scales;
  if (!scales_csv.empty()) {
    std::stringstream ss(scales_csv);
    std::string tok_s;
    while (std::getline(ss, tok_s, ',')) {
      if (!tok_s.empty()) scales.push_back(std::stoi(tok_s));
    }
  } else {
    scales = pack.at("scales").get<std::vector<int>>();
  }
  if (scales.empty()) throw std::invalid_argument("--scales selects no scale");
  for (std::size_t si = 0; si < scales.size(); ++si) {
    if (scales[si] <= 0 || (si > 0 && scales[si] <= scales[si - 1])) {
      throw std::invalid_argument("--scales must be positive and strictly increasing");
    }
  }
  // A scale with no probes would score 0 of 0 and count as a clean rung.
  for (int sc : scales) {
    bool has_probe = false;
    for (const auto& pr : pack.at("probes")) {
      if (pr.at("checkpoint_scale").get<int>() == sc) {
        has_probe = true;
        break;
      }
    }
    if (!has_probe) {
      throw std::invalid_argument("scale " + std::to_string(sc) + " has no probes in the pack; build the pack with this scale");
    }
  }
  const auto arms = parse_arms(arms_csv);
  const int max_rehydrate_toks = effective_max_rehyd_pages * kDefaultMicroPageTokens;
  const int state_cap = vram_max_tokens + prefill_chunk + max_rehydrate_toks + 2048;

  // Load and SHA-256 verify fit + 5M binary token streams
  const auto& fit_ben = pack.at("fit_split").at("benign");
  const auto& fit_bad = pack.at("fit_split").at("deadend");
  const auto fit_ben_ids = load_i32_bin(pack_dir / fit_ben.at("file").get<std::string>(), fit_ben.at("sha256"));
  const auto fit_bad_ids = load_i32_bin(pack_dir / fit_bad.at("file").get<std::string>(), fit_bad.at("sha256"));
  const auto& es = pack.at("eval_stream");
  const auto eval_ids = load_i32_bin(pack_dir / es.at("file").get<std::string>(), es.at("sha256"));
  if (int(eval_ids.size()) < scales.back()) {
    throw std::runtime_error("eval_stream shorter than max requested scale");
  }

  // Verify all fit pre-outcome tap positions and token IDs upfront (CPU dry run and live GPU alike).
  auto verify_fit_tap_schedule = [&](const std::vector<std::int32_t>& ids, const Json& spans_json) -> int {
    int verified = 0;
    for (const auto& sp : spans_json) {
      const int s0 = sp.at("tok_start").get<int>();
      const int pre1 = sp.at("pre_outcome_tok_end").get<int>();
      const int s1 = sp.at("tok_end").get<int>();
      const int tap_pos = sp.at("tap_tok_pos").get<int>();
      const int exp_tid = sp.at("tap_token_id").get<int>();
      const int chunk_pos0 = (tap_pos / prefill_chunk) * prefill_chunk;
      const int chunk_len = std::min(prefill_chunk, int(ids.size()) - chunk_pos0);
      auto loc = resolve_fit_tap_in_chunk(chunk_pos0, chunk_len, s0, pre1, s1, tap_pos);
      if (!loc.has_value()) throw std::runtime_error("fit tap failed to resolve in its owning chunk");
      if (ids[std::size_t(tap_pos)] != exp_tid) {
        throw std::runtime_error("fit tap token_id mismatch at pos " + std::to_string(tap_pos));
      }
      ++verified;
    }
    if (verified < 8) throw std::runtime_error("expected >= 8 verified fit spans per polarity");
    return verified;
  };
  const int fit_ben_taps_ok = verify_fit_tap_schedule(fit_ben_ids, fit_ben.at("spans"));
  const int fit_bad_taps_ok = verify_fit_tap_schedule(fit_bad_ids, fit_bad.at("spans"));

  // Memory footprint pre-flight check across all scales (projected active KV kept apart from the allocated State).
  Json mem_table = Json::array();
  for (int sc : scales) {
    const auto fp = compute_memory_footprint(sc, vram_max_tokens, std::max(0, sc - vram_target_tokens), 0,
                                             ActiveKvFormat::FP8, kDefaultMicroPageTokens, state_cap);
    const std::uint64_t effective_ram_bytes =
        nvme_spill_file.empty()
            ? (fp.total_host_ram_bytes + fp.centroid_index_ram_bytes)
            : (std::min(fp.parked_q4_ram_bytes, ram_q4_cap_bytes) +
               2ULL * fp.centroid_index_ram_bytes);
    if (effective_ram_bytes > (std::uint64_t(host_ram_cap_gib) << 30)) {
      throw std::runtime_error("Host RAM footprint exceeds cap at scale " + std::to_string(sc));
    }
    mem_table.push_back({
        {"scale_tokens", sc},
        {"swa_vram_mib", double(fp.swa_vram_bytes) / double(1ULL << 20)},
        {"conv_state_vram_mib", double(fp.conv_state_vram_bytes) / double(1ULL << 20)},
        {"projected_active_global_vram_gib", double(fp.global_vram_bytes) / double(1ULL << 30)},
        {"projected_active_total_kv_vram_gib", double(fp.total_kv_vram_bytes) / double(1ULL << 30)},
        {"allocated_state_cap_tokens", state_cap},
        {"allocated_state_total_vram_gib", double(fp.allocated_state_total_vram_bytes) / double(1ULL << 30)},
        {"global_only_compression_ratio", fp.global_only_compression_ratio},
        {"inclusive_total_kv_compression_ratio", fp.inclusive_total_kv_compression_ratio},
        {"allocated_state_compression_ratio", fp.allocated_state_compression_ratio},
        {"max_host_ram_deep_metal_gib", double(fp.total_host_ram_bytes) / double(1ULL << 30)},
    });
  }

  Json report;
  report["schema"] = "thermal_kv_1021_eval.v1";
  report["mode"] = dry_run_cpu ? "dry_run_cpu" : "live_gpu";
  report["run_status"] = "in_progress";
  report["pack_path"] = pack_path.string();
  report["pack_sha256"] = pack_sha;
  report["stream_sha256"] = es.at("sha256").get<std::string>();
  report["tokenizer_sha256"] = pack.at("tokenizer_sha256").get<std::string>();
  report["policy_sha256"] = thermal_kv_1021_policy_sha256();
  report["uses_post_rope_homology"] = false;
  report["scales"] = scales;
  report["requested_arms"] = Json::array();
  for (CompactionArm a : arms) report["requested_arms"].push_back(arm_name(a));
  report["completed_arms"] = Json::array();
  report["incomplete_arms"] = Json::array();
  std::string self_binary_sha256;
  try {
    if (std::filesystem::exists("/proc/self/exe")) {
      self_binary_sha256 = sha256_file_path(std::filesystem::read_symlink("/proc/self/exe"));
    }
  } catch (...) {
  }
  report["binary_sha256"] = self_binary_sha256.empty() ? Json(nullptr) : Json(self_binary_sha256);
  report["build_commit"] = build_commit.empty() ? Json(nullptr) : Json(build_commit);
  report["config"] = {
      {"n_sinks", kDefaultSinks},
      {"recent_tail", kDefaultRecentTail},
      {"micro_page_tokens", kDefaultMicroPageTokens},
      {"vram_max_tokens", vram_max_tokens},
      {"vram_target_tokens", vram_target_tokens},
      {"allocated_state_cap_tokens", state_cap},
      {"prefill_chunk", prefill_chunk},
      {"rehydrate_top_k", rehydrate_top_k},
      {"host_ram_cap_gib", host_ram_cap_gib},
      {"deadline_seconds", deadline_seconds},
      {"dense_fp8", dense_fp8},
      {"atlas_6g", atlas_6g},
      {"offload_vram_mb", offload_vram_mb},
      {"offload_ram_mb", offload_ram_mb},
      {"offload_mode", offload_mode},
      {"active_kv_format", "fp8_e4m3"},
      {"parked_kv_format", "q4_0"},
      {"nvme_spill_file", nvme_spill_file.empty() ? Json(nullptr) : Json(nvme_spill_file)},
      {"ram_q4_cap_gib", nvme_spill_file.empty() ? Json(nullptr) : Json(std::max(0, ram_q4_cap_gib))},
      {"log_scale_tau", "fp64"},
      {"idf_weight", idf_weight},
      {"v3_rare_idf_selectivity", v3_rare_idf_selectivity},
      {"v3_idf_df_power", v3_idf_df_power},
      {"v3_min_idf_ratio", v3_min_idf_ratio},
      {"v3_two_hop_bridge", v3_two_hop_bridge},
      {"v3_two_hop_pass1_k", v3_two_hop_pass1_k},
      {"continuation_halo_pages", continuation_halo_pages},
      {"max_rehydrate_pages", max_rehydrate_pages},
      {"effective_rehydrate_max_pages", effective_max_rehyd_pages},
      {"effective_rehydrate_max_tokens", effective_max_rehyd_pages * kDefaultMicroPageTokens},
      {"coarse_scan_threshold", coarse_scan_threshold},
      {"coarse_shortlist_k", ret_opts.base.coarse_shortlist_k},
      {"use_head_weights", ret_opts.base.use_head_weights},
      {"decode_speed_probe_tokens", decode_speed_probe_tokens},
      {"stop_after_first_miss", stop_after_first_miss},
      {"stop_below_rung_score", stop_below_rung_score},
  };
  report["retrieval_impl"] = "eval-only copy (tests/model/eval_thermal_kv_1021_retrieval.cpp), not the serving retrieval";
  report["omitted_on_main"] = omitted_on_main;
  report["memory_budget_audit"] = mem_table;

  if (dry_run_cpu) {
    const std::filesystem::path tok_path =
        model_dir.empty() ? std::filesystem::path(pack.at("tokenizer_path").get<std::string>())
                          : (model_dir / "tokenizer.json");
    const std::string obs_tok_sha = sha256_file_path(tok_path);
    if (obs_tok_sha != pack.at("tokenizer_sha256").get<std::string>()) {
      throw std::runtime_error("tokenizer SHA-256 mismatch in dry_run_cpu");
    }
    VerifiedLedger1021 dry_ledger;
    int ledger_spans_verified = 0;
    for (const auto& sp : pack.at("injected_spans")) {
      if (sp.at("is_ledger").get<bool>()) {
        auto [cnt, ok] =
            dry_ledger.ingest_text_span(sp.at("text").get<std::string>(), sp.at("tok_start").get<std::int64_t>());
        if (cnt <= 0 || !ok) throw std::runtime_error("dry_run_cpu ledger ingestion failed");
        ++ledger_spans_verified;
      }
    }
    int ledger_probes_recalled = 0;
    for (const auto& pr : pack.at("probes")) {
      if (pr.at("family").get<std::string>() == "exact_ledger_needle") {
        auto rec = dry_ledger.recall_for_question(pr.at("question").get<std::string>());
        bool found = false;
        for (const auto& line : rec) {
          if (line.find(pr.at("expected")[0].get<std::string>()) != std::string::npos) found = true;
        }
        if (!found) throw std::runtime_error("dry_run_cpu ledger recall missed " + pr.at("probe_id").get<std::string>());
        ++ledger_probes_recalled;
      }
    }
    report["run_status"] = "complete";
    report["dry_run_checks"] = {
        {"pack_verified", true},
        {"fit_benign_tokens", fit_ben_ids.size()},
        {"fit_deadend_tokens", fit_bad_ids.size()},
        {"fit_benign_pre_outcome_taps_verified", fit_ben_taps_ok},
        {"fit_deadend_pre_outcome_taps_verified", fit_bad_taps_ok},
        {"eval_stream_tokens", eval_ids.size()},
        {"ledger_spans_verified", ledger_spans_verified},
        {"ledger_probes_recalled", ledger_probes_recalled},
        {"elapsed_seconds", elapsed_s(t_start)},
    };
    write_json_atomic(out_path, report);
    std::printf(
        "eval_thermal_kv_1021 --dry-run-cpu OK (5M stream=%zu tok, fit_taps=%d+%d, ledger_spans=%d, ledger_recalls=%d, %.2fs)\n",
        eval_ids.size(), fit_ben_taps_ok, fit_bad_taps_ok, ledger_spans_verified, ledger_probes_recalled,
        elapsed_s(t_start));
    return 0;
  }

  // ---- LIVE GPU EXECUTION ----
  const std::string tok_sha = sha256_file_path(model_dir / "tokenizer.json");
  if (tok_sha != pack.at("tokenizer_sha256").get<std::string>()) {
    throw std::runtime_error("Model tokenizer SHA-256 mismatch vs pack pin");
  }
  const std::string model_cfg_sha = sha256_file_path(model_dir / "config.json");
  auto tok = text::Tokenizer::load(model_dir);

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  double peak_gpu_used_vram_gib = 0.0;
  const auto t_load = Clock::now();
  OffloadConfig offload_cfg;
  offload_cfg.vram_mb = offload_vram_mb;
  offload_cfg.ram_mb = offload_ram_mb;
  offload_cfg.mode = offload_mode;
  offload_cfg.max_ctx = state_cap;
  offload_cfg.prefill_chunk = prefill_chunk;
  offload_cfg.kv_fp8 = true;
  Weights w = load_weights(model_dir, dense_fp8, stream, offload_cfg);
  Ablation abl;
  Prefiller prefiller(w, abl, prefill_chunk, stream);
  // Contexts in this evaluation pass 2^24 tokens, where the default FP32 tau argument cannot hold every position.
  // Every Decoder below is switched the same way.
  prefiller.set_log_scale_tau_fp64(true);
  const double load_s = elapsed_s(t_load);

  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  sample_gpu_used_vram_gib(peak_gpu_used_vram_gib);
  report["model_config_sha256"] = model_cfg_sha;
  report["load_seconds"] = load_s;
  report["gpu_vram_total_gib"] = double(total_b) / double(1ULL << 30);
  report["gpu_vram_free_after_weights_gib"] = double(free_b) / double(1ULL << 30);
  report["gpu_vram_used_after_weights_gib"] = double(total_b - free_b) / double(1ULL << 30);

  DeviceBuffer d_tok_buf(std::size_t(prefill_chunk) * sizeof(std::int32_t));
  DeviceBuffer d_logits(std::size_t(UNPADDED_VOCAB) * sizeof(float));
  DeviceBuffer d_pos(sizeof(std::int64_t));
  Buffers dec_buf = make_buffers(1);

  // ---- STEP 0: Fit-Only Calibration (benign fit split) ----
  // Computes fit-split evidence vs filler thermal scores to calibrate `hot_thermal_cutoff`, and captures the
  // pre-outcome d=2304 rows (`mlp_tap_rows`) only to emit their per-span alignment receipts.
  const auto t_fit = Clock::now();
  CompactionPolicyConfig base_cfg;
  base_cfg.vram_max_tokens = vram_max_tokens;
  base_cfg.vram_target_tokens = vram_target_tokens;
  base_cfg.rehydrate_top_k_pages = rehydrate_top_k;
  base_cfg.use_post_rope_homology = false;

  std::vector<double> fit_ev_tscores, fit_fi_tscores;
  Json tap_alignment_receipts = Json::array();
  {
    // Window sized over both fit files, as on the branch, so the benign pass sees identical windows.
    const int max_fit_len = int(std::max(fit_ben_ids.size(), fit_bad_ids.size()));
    const int fit_win_cap = std::min(max_fit_len, vram_max_tokens);
    State st_fit = make_state(fit_win_cap + 256, /*kv_fp8=*/true);
    sample_gpu_used_vram_gib(peak_gpu_used_vram_gib);

    auto collect_fit = [&](const std::vector<std::int32_t>& ids, const Json& spans_json) {
      int captured_spans = 0;

      for (int w0 = 0; w0 < int(ids.size()); w0 += fit_win_cap) {
        const int w1 = std::min(int(ids.size()), w0 + fit_win_cap);
        const int win_len = w1 - w0;
        reset_state(st_fit, stream);
        std::array<std::vector<ActT>, NUM_FULL_VISITS> win_obs_q;

        int local_pos = 0;
        while (local_pos < win_len) {
          const int T = std::min(prefill_chunk, win_len - local_pos);
          const bool is_last_chunk = (local_pos + T == win_len);
          CUDA_CHECK(cudaMemcpyAsync(d_tok_buf.p, ids.data() + w0 + local_pos, std::size_t(T) * sizeof(std::int32_t),
                                     cudaMemcpyHostToDevice, stream));

          struct TapMeta {
            const Json* sp;
            int tap_pos;
            int local_row;
            int token_id;
          };
          std::vector<TapMeta> chunk_taps;
          PrefillCompactionHook hook;
          std::vector<float> mlp_vecs;
          for (const auto& sp : spans_json) {
            const int s0 = sp.at("tok_start").get<int>();
            const int pre1 = sp.at("pre_outcome_tok_end").get<int>();
            const int s1 = sp.at("tok_end").get<int>();
            const int tap_pos = sp.at("tap_tok_pos").get<int>();
            const int exp_tid = sp.at("tap_token_id").get<int>();
            auto loc = resolve_fit_tap_in_chunk(w0 + local_pos, T, s0, pre1, s1, tap_pos);
            if (loc.has_value()) {
              if (ids[std::size_t(tap_pos)] != exp_tid) {
                throw std::runtime_error("Live fit tap token_id mismatch at pos " + std::to_string(tap_pos));
              }
              hook.mlp_tap_rows.push_back(*loc);
              chunk_taps.push_back({&sp, tap_pos, *loc, exp_tid});
            }
          }
          if (!hook.mlp_tap_rows.empty()) {
            hook.mlp_tap_visit = 41;
            hook.mlp_tap_host = &mlp_vecs;
          }
          if (is_last_chunk) {
            hook.capture_q_tail = std::min(T, 64);
            hook.q_tail_host = &win_obs_q;
          }

          prefiller.run(st_fit, static_cast<const std::int32_t*>(d_tok_buf.p), T, local_pos,
                        static_cast<float*>(d_logits.p), nullptr, {}, nullptr, &hook);
          CUDA_CHECK(cudaStreamSynchronize(stream));

          if (mlp_vecs.size() != chunk_taps.size() * std::size_t(HIDDEN)) {
            throw std::runtime_error("Captured mlp_tap_host size mismatch");
          }
          for (std::size_t ri = 0; ri < chunk_taps.size(); ++ri) {
            const float* row_ptr = mlp_vecs.data() + ri * std::size_t(HIDDEN);
            double norm2 = 0.0;
            for (int c = 0; c < HIDDEN; ++c) {
              if (!std::isfinite(row_ptr[c])) throw std::runtime_error("Non-finite d=2304 fit tap value");
              norm2 += double(row_ptr[c]) * double(row_ptr[c]);
            }
            const std::string vsha = sha256_hex(row_ptr, std::size_t(HIDDEN) * sizeof(float));
            const auto& sp = *chunk_taps[ri].sp;
            tap_alignment_receipts.push_back({
                {"span_id", sp.at("span_id")},
                {"kind", sp.at("kind")},
                {"tok_start", sp.at("tok_start")},
                {"pre_outcome_tok_end", sp.at("pre_outcome_tok_end")},
                {"tok_end", sp.at("tok_end")},
                {"tap_tok_pos", chunk_taps[ri].tap_pos},
                {"chunk_pos0", w0 + local_pos},
                {"local_row", chunk_taps[ri].local_row},
                {"token_id", chunk_taps[ri].token_id},
                {"inside_span", true},
                {"pre_outcome_strict", true},
                {"vec_l2_norm", std::sqrt(norm2)},
                {"vec_sha256", vsha},
            });
            ++captured_spans;
          }
          local_pos += T;
        }

        // Download aging region [n_sinks, win_len - recent_tail) for this window
        const int aging_begin = base_cfg.n_sinks;
        const int aging_end = win_len - base_cfg.recent_tail;
        const int mp = base_cfg.micro_page_tokens;
        const int w_pages = std::max(0, (aging_end - aging_begin) / mp);
        const int aligned = w_pages * mp;
        std::array<std::vector<float>, NUM_FULL_VISITS> wk, wv;
        if (aligned > 0) {
          for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
            download_kv_rows_f32(st_fit, false, fi, aging_begin, aligned, wk[std::size_t(fi)]);
            download_kv_rows_f32(st_fit, true, fi, aging_begin, aligned, wv[std::size_t(fi)]);
          }
        }

        if (w_pages > 0) {
          auto raw_s = score_aging_pages_parallel(wk, wv, win_obs_q, w_pages, mp);
          std::vector<AgingPageInput> ap(static_cast<std::size_t>(w_pages));
          for (int p = 0; p < w_pages; ++p) {
            const std::int64_t l0 = w0 + aging_begin + p * mp;
            const std::int64_t l1 = l0 + mp;
            ap[std::size_t(p)] = {p, l0, l1, raw_s[std::size_t(p)].attn_score, raw_s[std::size_t(p)].salience_score,
                                  false, false, true};
          }
          const auto tscores = compute_normalized_thermal_scores(ap);
          for (int p = 0; p < w_pages; ++p) {
            const int l0 = w0 + aging_begin + p * mp;
            const int l1 = l0 + mp;
            bool overlaps_evidence = false;
            for (const auto& sp : spans_json) {
              const int s0 = sp.at("tok_start").get<int>(), s1 = sp.at("tok_end").get<int>();
              if (s0 < l1 && s1 > l0) {
                overlaps_evidence = true;
                break;
              }
            }
            if (overlaps_evidence) fit_ev_tscores.push_back(tscores[std::size_t(p)]);
            else fit_fi_tscores.push_back(tscores[std::size_t(p)]);
          }
        }
      }
      if (captured_spans != int(spans_json.size())) {
        throw std::runtime_error("Fit pre-outcome tap count mismatch: captured=" + std::to_string(captured_spans) +
                                 " expected=" + std::to_string(spans_json.size()));
      }
    };
    collect_fit(fit_ben_ids, fit_ben.at("spans"));
  }

  if (fit_ev_tscores.empty() || fit_fi_tscores.empty()) {
    throw std::runtime_error("Fit-only thermal calibration produced empty evidence or filler page scores");
  }

  calibrate_policy_cutoffs_fit_only(base_cfg, fit_ev_tscores, fit_fi_tscores);

  report["fit_calibration"] = {
      {"fit_seconds", elapsed_s(t_fit)},
      {"fit_split", "benign"},
      {"tap_alignment_receipts", tap_alignment_receipts},
      {"hot_cutoff_calibrated_from_fit", true},
      {"n_fit_evidence_pages", fit_ev_tscores.size()},
      {"n_fit_filler_pages", fit_fi_tscores.size()},
      {"fit_evidence_thermal_median", median_vec(fit_ev_tscores)},
      {"fit_filler_thermal_median", median_vec(fit_fi_tscores)},
      {"hot_thermal_cutoff", base_cfg.hot_thermal_cutoff},
      {"repulsor_fit", "omitted on main (see omitted_on_main)"},
  };

  // Mandatory position check above 2^24 on live GPU with the FP64 tau switch on.
  report["position_precision_above_2p24"] = run_position_precision_above_2p24_check(w, abl, stream);
  if (!report["position_precision_above_2p24"].at("all_checks_ok").get<bool>()) {
    throw std::runtime_error("Position precision above 2^24 check FAILED");
  }
  std::printf("  Position precision above 2^24 verified on GPU (FP64 tau; 2^24 & 28M kpos delta=1, finite & distinct logits)\n");
  std::fflush(stdout);

  // ---- STEP 1: Mandatory Pre-Score Strict Finite Bitwise Parity & Alignment Gates ----
  {
    const int gate_len = 256;
    State st_g0 = make_state(1024, /*kv_fp8=*/true);
    State st_g1 = make_state(1024, /*kv_fp8=*/true);
    Decoder dec_g0(w, abl, st_g0);
    Decoder dec_g1(w, abl, st_g1);
    dec_g0.set_log_scale_tau_fp64(true);
    dec_g1.set_log_scale_tau_fp64(true);
    CUDA_CHECK(cudaMemcpyAsync(d_tok_buf.p, fit_ben_ids.data(), std::size_t(gate_len) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));

    // Stock logits
    prefiller.run(st_g0, static_cast<const std::int32_t*>(d_tok_buf.p), gate_len, 0, static_cast<float*>(d_logits.p),
                  nullptr, {}, nullptr, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> logits_stock(UNPADDED_VOCAB);
    CUDA_CHECK(cudaMemcpy(logits_stock.data(), d_logits.p, logits_stock.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Gate B: Prefiller kv_write_pos == pos0 strict bitwise
    reset_state(st_g1, stream);
    PrefillCompactionHook ch;
    ch.kv_write_pos = 0;
    prefiller.run(st_g1, static_cast<const std::int32_t*>(d_tok_buf.p), gate_len, 0, static_cast<float*>(d_logits.p),
                  nullptr, {}, nullptr, &ch);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> logits_kvp(UNPADDED_VOCAB);
    CUDA_CHECK(cudaMemcpy(logits_kvp.data(), d_logits.p, logits_kvp.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const auto gate_b = check_f32_bit_exact(logits_stock, logits_kvp);

    // Gate C: Live RotationalBaton Handoff Slot 0 -> distinct Slot 1 strict finite bitwise decode + 4-step continuation
    auto baton = pack_state_to_baton(st_g0, gate_len, gate_len, 0, 1, sha256_hex("gate_ledger"), sha256_hex("gate_ram"),
                                     stream);
    auto blob = baton.serialize();
    auto restored = RotationalBaton::deserialize_and_verify(blob);
    if (!restored.has_value()) throw std::runtime_error("Gate C baton deserialize failed");
    reset_state(st_g1, stream);
    unpack_baton_to_state(*restored, st_g1, stream);

    const std::int32_t gate_tok = std::int32_t(argmax_logits(logits_stock));
    auto tr0 = run_exact_continuation_trace(dec_g0, dec_buf, gate_tok, gate_len, gate_len, 4, d_pos, nullptr, stream);
    auto tr1 = run_exact_continuation_trace(dec_g1, dec_buf, gate_tok, gate_len, gate_len, 4, d_pos, nullptr, stream);
    const auto gate_c0 = check_f32_bit_exact(tr0.step0_logits, tr1.step0_logits);
    const auto gate_c_last = check_f32_bit_exact(tr0.last_logits, tr1.last_logits);
    const bool gate_c_cont_ok = (tr0.generated_ids == tr1.generated_ids);

    // Gate D: Prefiller explicit `mlp_tap_rows` alignment gate: {0, 37, 255} vs {37} bit-exact, and row 37 != row 255.
    reset_state(st_g1, stream);
    PrefillCompactionHook h_multi, h_single;
    std::vector<float> v_multi, v_single;
    h_multi.mlp_tap_visit = 41;
    h_multi.mlp_tap_rows = {0, 37, gate_len - 1};
    h_multi.mlp_tap_host = &v_multi;
    prefiller.run(st_g1, static_cast<const std::int32_t*>(d_tok_buf.p), gate_len, 0, static_cast<float*>(d_logits.p),
                  nullptr, {}, nullptr, &h_multi);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    reset_state(st_g1, stream);
    h_single.mlp_tap_visit = 41;
    h_single.mlp_tap_rows = {37};
    h_single.mlp_tap_host = &v_single;
    prefiller.run(st_g1, static_cast<const std::int32_t*>(d_tok_buf.p), gate_len, 0, static_cast<float*>(d_logits.p),
                  nullptr, {}, nullptr, &h_single);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> multi_row37(v_multi.begin() + HIDDEN, v_multi.begin() + 2 * HIDDEN);
    std::vector<float> multi_row255(v_multi.begin() + 2 * HIDDEN, v_multi.begin() + 3 * HIDDEN);
    const auto gate_d_match = check_f32_bit_exact(multi_row37, v_single);
    const auto gate_d_distinct_from_tail = check_f32_bit_exact(multi_row37, multi_row255);
    const bool gate_d_ok = gate_d_match.bitwise_equal && gate_d_distinct_from_tail.all_finite &&
                           !gate_d_distinct_from_tail.bitwise_equal && gate_d_distinct_from_tail.max_abs_diff > 1e-3;

    report["pre_score_gates"] = {
        {"gate_a_anticart_disabled_vs_stock", "omitted on main (see omitted_on_main)"},
        {"gate_b_prefill_kv_write_pos_vs_stock", gate_b.to_json()},
        {"gate_c_rotational_baton_step0", gate_c0.to_json()},
        {"gate_c_rotational_baton_step3", gate_c_last.to_json()},
        {"gate_c_continuation_exact_match", gate_c_cont_ok},
        {"gate_c_baton_frame_sha256", baton.frame_sha256},
        {"gate_d_mlp_tap_row37_vs_single", gate_d_match.to_json()},
        {"gate_d_row37_distinct_from_tail_diff", gate_d_distinct_from_tail.max_abs_diff},
        {"gate_d_mlp_tap_rows_alignment_pass", gate_d_ok},
    };
    if (!gate_b.bitwise_equal || !gate_c0.bitwise_equal || !gate_c_last.bitwise_equal ||
        !gate_c_cont_ok || !gate_d_ok) {
      report["run_status"] = "failed_pre_score_gate";
      write_json_atomic(out_path, report);
      throw std::runtime_error("Pre-score strict bitwise parity/alignment gate FAILED");
    }
  }

  std::map<int, std::vector<Json>> probes_by_scale;
  for (const auto& pr : pack.at("probes")) {
    probes_by_scale[pr.at("checkpoint_scale").get<int>()].push_back(pr);
  }

  report["arms"] = Json::object();
  write_json_atomic(out_path, report);

  auto deadline_exceeded = [&]() -> bool { return deadline_seconds > 0.0 && elapsed_s(t_start) >= deadline_seconds; };

  bool hit_deadline = false;
  std::vector<std::string> completed_arms, incomplete_arms;

  // ---- STEP 2 & 3: Evaluate Requested Arms ----
  for (std::size_t arm_idx = 0; arm_idx < arms.size(); ++arm_idx) {
    const CompactionArm arm = arms[arm_idx];
    const std::string aname = arm_name(arm);
    if (deadline_exceeded()) {
      hit_deadline = true;
      for (std::size_t j = arm_idx; j < arms.size(); ++j) incomplete_arms.push_back(arm_name(arms[j]));
      break;
    }

    const auto t_arm = Clock::now();
    std::printf("== Running %s (elapsed=%.1fs) ==\n", aname.c_str(), elapsed_s(t_start));
    std::fflush(stdout);

    // Streaming bounded-VRAM Arm3 compaction across the requested scales.
    if (arm != CompactionArm::ThermalLedgerDeepMetal) throw std::logic_error("only Arm3 is carried on main");
    CompactionPolicyConfig cfg = base_cfg;
    cfg.arm = arm;
    const kernels::persona::PersonaDeviceTable* const active_hooks = nullptr;  // no decode hook in the Arm3 arm

    auto st_ptr = std::make_unique<State>(make_state(state_cap, /*kv_fp8=*/true));
    auto dec_ptr = std::make_unique<Decoder>(w, abl, *st_ptr);
    dec_ptr->set_log_scale_tau_fp64(true);
    const int current_slot_id = 0;
    const std::uint64_t slot_alloc_b = state_allocated_device_bytes(*st_ptr);
    sample_gpu_used_vram_gib(peak_gpu_used_vram_gib);

    VerifiedLedger1021 ledger;
    DeepMetalRamStore ram_store(std::uint64_t(host_ram_cap_gib) << 30);
    PageStartIndex page_start_index;
    if (!nvme_spill_file.empty()) {
      std::string spill_err;
      if (!ram_store.configure_nvme_spill(nvme_spill_file, ram_q4_cap_bytes, !keep_nvme_spill, &spill_err)) {
        throw std::runtime_error("--nvme-spill-file: " + spill_err);
      }
      std::printf("  [%s] Tier-3 NVMe cold-page spill ENABLED: file=%s ram_q4_cap_gib=%d host_ram_cap_gib=%d\n",
                  aname.c_str(), nvme_spill_file.c_str(), std::max(0, ram_q4_cap_gib), host_ram_cap_gib);
      std::fflush(stdout);
    }

    std::int64_t logical_pos = 0;
    int active_len = 0;
    std::vector<std::int64_t> active_lpos;
    active_lpos.reserve(std::size_t(state_cap));

    int compactions_done = 0;
    std::int64_t ledger_evicted_toks = 0;
    std::uint64_t crc_checks_passed = 0;
    std::uint64_t crc_checks_failed = 0;
    double compact_total_s = 0.0;
    double prefill_total_s = 0.0;
    double rung_start_prefill_s = 0.0;
    double rung_start_compact_s = 0.0;
    std::int64_t rung_start_pos = 0;
    std::int64_t next_progress_pos = 1000000LL;

    Json checkpoints_json = Json::object();
    Json not_run_rungs_json = Json::object();
    std::size_t next_scale_idx = 0;
    std::array<std::vector<ActT>, NUM_FULL_VISITS> last_obs_q;
    bool arm_stopped_partial = false;
    bool arm_stopped_first_miss = false;
    bool arm_stopped_below_score = false;
    bool arm_stopped_host_ram = false;
    std::string arm_stop_reason;
    int highest_clean_scale = 0;
    int first_failure_scale = 0;

    while (next_scale_idx < scales.size()) {
      const int target_scale = scales[next_scale_idx];
      // Pre-rung host RAM cap check: stop cleanly at host_ram_cap_gib rather than risk a kernel OOM kill.
      if (next_scale_idx > 0 && logical_pos < target_scale) {
        const double cur_parked_gib = double(ram_store.used_ram_bytes()) / double(1ULL << 30);
        const double proj_add_gib = double(target_scale - logical_pos) * (8.63 / 1e6);
        double proj_total_gib = cur_parked_gib + proj_add_gib;
        if (!nvme_spill_file.empty()) {
          const auto fp_next = compute_memory_footprint(
              target_scale, vram_max_tokens, std::max(0, target_scale - vram_target_tokens), 0,
              ActiveKvFormat::FP8, kDefaultMicroPageTokens, state_cap);
          const double proj_nvme_ram_gib =
              double(std::min(fp_next.parked_q4_ram_bytes, ram_q4_cap_bytes) + 2ULL * fp_next.centroid_index_ram_bytes) /
              double(1ULL << 30);
          proj_total_gib = std::max(cur_parked_gib, proj_nvme_ram_gib);
        }
        if (proj_total_gib > double(host_ram_cap_gib)) {
          arm_stopped_host_ram = true;
          arm_stop_reason = "host_ram_cap_gib";
          for (std::size_t r = next_scale_idx; r < scales.size(); ++r) {
            not_run_rungs_json[std::to_string(scales[r])] = "not run: host RAM";
          }
          std::printf("  [%s] Clean stop before scale %d: projected parked %.2f GiB (cur %.2f + %.2f) > host_ram_cap_gib=%d\n",
                      aname.c_str(), target_scale, proj_total_gib, cur_parked_gib,
                      std::max(0.0, proj_total_gib - cur_parked_gib), host_ram_cap_gib);
          std::fflush(stdout);
          break;
        }
      }
      const int T = int(std::min<std::int64_t>(prefill_chunk, target_scale - logical_pos));
      if (T > 0) {
        const auto t_pf = Clock::now();
        CUDA_CHECK(cudaMemcpyAsync(d_tok_buf.p, eval_ids.data() + logical_pos, std::size_t(T) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        PrefillCompactionHook ch;
        ch.kv_write_pos = active_len;
        const bool will_compact = (active_len + T > vram_max_tokens);
        if (will_compact) {
          ch.capture_q_tail = std::min(T, 64);
          ch.q_tail_host = &last_obs_q;
        }
        prefiller.run(*st_ptr, static_cast<const std::int32_t*>(d_tok_buf.p), T, int(logical_pos),
                      static_cast<float*>(d_logits.p), nullptr, {}, nullptr, &ch);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        prefill_total_s += elapsed_s(t_pf);

        for (int t = 0; t < T; ++t) active_lpos.push_back(logical_pos + t);
        // Streaming idempotent Verified Ledger ingestion over each newly prefilled chunk (with 16-tok overlap
        // so [VERIFIED_LEDGER] lines straddling chunk/page boundaries or remaining in hot VRAM are never missed).
        {
          const std::int64_t scan_lo = std::max<std::int64_t>(0, logical_pos - 16);
          const std::int64_t scan_hi = std::min<std::int64_t>(std::int64_t(eval_ids.size()), logical_pos + T + 48);
          const std::string chunk_txt = tok.decode_lossy(
              std::span<const std::int32_t>(eval_ids.data() + scan_lo, std::size_t(scan_hi - scan_lo)));
          if (chunk_txt.find("[VERIFIED_LEDGER]") != std::string::npos) {
            (void)ledger.ingest_text_span(chunk_txt, scan_lo);
          }
        }
        logical_pos += T;
        active_len += T;

        if (active_len > vram_max_tokens) {
          const auto t_cmp = Clock::now();
          const int aging_begin = cfg.n_sinks;
          const int aging_end = active_len - cfg.recent_tail;
          const int aging_toks = aging_end - aging_begin;
          const int mp = cfg.micro_page_tokens;
          const int n_pages = aging_toks / mp;
          const int aging_aligned_toks = n_pages * mp;
          const int tail_start = aging_begin + aging_aligned_toks;
          const int tail_len = active_len - tail_start;
          const std::size_t row_b = st_ptr->full_row_bytes();
          // Download raw aging KV bytes once per compaction across all 8 full visits
          std::array<std::vector<std::uint8_t>, NUM_FULL_VISITS> raw_k, raw_v;
          for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
            download_kv_rows_raw(*st_ptr, false, fi, aging_begin, aging_aligned_toks, raw_k[std::size_t(fi)]);
            download_kv_rows_raw(*st_ptr, true, fi, aging_begin, aging_aligned_toks, raw_v[std::size_t(fi)]);
          }
          // Parallel FP8->FP32 dequant across 8 independent visits
          std::array<std::vector<float>, NUM_FULL_VISITS> aging_k, aging_v;
          {
            std::array<std::thread, NUM_FULL_VISITS> dworkers;
            for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
              dworkers[std::size_t(fi)] = std::thread([&, fi]() {
                dequant_raw_kv_to_f32(raw_k[std::size_t(fi)], st_ptr->kv_fp8, aging_aligned_toks,
                                      aging_k[std::size_t(fi)]);
                dequant_raw_kv_to_f32(raw_v[std::size_t(fi)], st_ptr->kv_fp8, aging_aligned_toks,
                                      aging_v[std::size_t(fi)]);
              });
            }
            for (auto& th : dworkers) th.join();
          }

          // Shared deterministic parallel scorer (no post-RoPE homology ranking).
          const std::vector<PageRawScores> raw_scores =
              score_aging_pages_parallel(aging_k, aging_v, last_obs_q, n_pages, mp);

          std::vector<AgingPageInput> page_inputs(static_cast<std::size_t>(n_pages));
          std::vector<std::string> ledger_span_texts(static_cast<std::size_t>(n_pages));
          std::vector<std::int64_t> ledger_span_lo(static_cast<std::size_t>(n_pages), 0);
          {
            const unsigned hw_l = std::thread::hardware_concurrency();
            const std::size_t nl_threads =
                std::min<std::size_t>(std::size_t(n_pages), std::max<std::size_t>(1, std::min<std::size_t>(16, hw_l ? hw_l : 8)));
            std::vector<std::thread> lworkers;
            lworkers.reserve(nl_threads);
            for (std::size_t ti = 0; ti < nl_threads; ++ti) {
              lworkers.emplace_back([&, ti]() {
                for (int p = int(ti); p < n_pages; p += int(nl_threads)) {
                  const int row0 = p * mp;
                  const std::int64_t l0 = active_lpos[std::size_t(aging_begin + row0)];
                  const std::int64_t s_lo = std::max<std::int64_t>(0, l0 - 16);
                  const std::int64_t s_hi = std::min<std::int64_t>(std::int64_t(eval_ids.size()), l0 + mp + 48);
                  std::string span_txt = tok.decode_lossy(
                      std::span<const std::int32_t>(eval_ids.data() + s_lo, std::size_t(s_hi - s_lo)));
                  if (span_txt.find("[VERIFIED_LEDGER]") != std::string::npos) {
                    ledger_span_lo[std::size_t(p)] = s_lo;
                    ledger_span_texts[std::size_t(p)] = std::move(span_txt);
                  }
                }
              });
            }
            for (auto& th : lworkers) th.join();
          }
          for (int p = 0; p < n_pages; ++p) {
            const int row0 = p * mp;
            const std::int64_t l0 = active_lpos[std::size_t(aging_begin + row0)];
            const std::int64_t l1 = active_lpos[std::size_t(aging_begin + row0 + mp - 1)] + 1;
            bool has_ledger = false;
            bool ledger_ok = false;
            if (!ledger_span_texts[std::size_t(p)].empty()) {
              has_ledger = true;
              auto [cnt, ok] = ledger.ingest_text_span(ledger_span_texts[std::size_t(p)], ledger_span_lo[std::size_t(p)]);
              ledger_ok = (cnt > 0 && ok);
            }
            page_inputs[std::size_t(p)] = {
                p,
                l0,
                l1,
                raw_scores[std::size_t(p)].attn_score,
                raw_scores[std::size_t(p)].salience_score,
                has_ledger,
                ledger_ok,
                true,
            };
          }

          auto plan = plan_compaction_step(cfg, active_len, page_inputs, aname, es.at("sha256").get<std::string>(),
                                           model_cfg_sha, tok_sha, logical_pos);

          std::vector<int> keep_pages, park_pages;
          for (int p = 0; p < n_pages; ++p) {
            const auto& dec = plan.decisions[std::size_t(p)];
            if (dec.action == StorageAction::HotVram) {
              keep_pages.push_back(p);
            } else if (dec.action == StorageAction::FlatLedgerEvict) {
              ledger_evicted_toks += mp;
            } else if (dec.action == StorageAction::WarmHostRamPark ||
                       dec.action == StorageAction::UnresolvedRetainOrPark) {
              park_pages.push_back(p);
            }
          }

          // Parallel deterministic Q4_0 + 4x64-tok sub-block FP16-centroid packing across available CPU cores.
          if (!park_pages.empty()) {
            const std::size_t n_pk = park_pages.size();
            const int n_sub = (mp + kSubBlockTokens - 1) / kSubBlockTokens;
            const std::size_t half_b = std::size_t(NUM_FULL_VISITS) * std::size_t(mp) * std::size_t(kQ4RowBytes);
            std::vector<std::vector<std::uint8_t>> packed_list(n_pk);
            std::vector<std::vector<std::uint16_t>> cent_list(n_pk);
            const unsigned hw_pk = std::thread::hardware_concurrency();
            const std::size_t n_threads =
                std::min<std::size_t>(n_pk, std::max<std::size_t>(8, std::min<std::size_t>(32, hw_pk ? hw_pk : 8)));
            std::vector<std::thread> pworkers;
            pworkers.reserve(n_threads);
            for (std::size_t ti = 0; ti < n_threads; ++ti) {
              pworkers.emplace_back([&, ti]() {
                for (std::size_t idx = ti; idx < n_pk; idx += n_threads) {
                  const int p = park_pages[idx];
                  auto& packed = packed_list[idx];
                  auto& cent = cent_list[idx];
                  packed.resize(half_b * 2);
                  // Layout: [n_sub][NUM_FULL_VISITS][KV_DIM] matching DeepMetalRamStore::park_page_q4
                  cent.resize(std::size_t(n_sub) * std::size_t(NUM_FULL_VISITS) * std::size_t(KV_DIM), 0);
                  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
                    const float* kf = aging_k[std::size_t(fi)].data() + std::size_t(p * mp) * KV_DIM;
                    const float* vf = aging_v[std::size_t(fi)].data() + std::size_t(p * mp) * KV_DIM;
                    std::uint8_t* kdst = packed.data() + std::size_t(fi) * std::size_t(mp) * std::size_t(kQ4RowBytes);
                    std::uint8_t* vdst =
                        packed.data() + half_b + std::size_t(fi) * std::size_t(mp) * std::size_t(kQ4RowBytes);
                    for (int t = 0; t < mp; ++t) {
                      const float* kr = kf + std::size_t(t) * KV_DIM;
                      const float* vr = vf + std::size_t(t) * KV_DIM;
                      pack_q4_0_row(kr, kdst + std::size_t(t) * kQ4RowBytes);
                      pack_q4_0_row(vr, vdst + std::size_t(t) * kQ4RowBytes);
                    }
                    for (int sb = 0; sb < n_sub; ++sb) {
                      const int t0 = sb * kSubBlockTokens;
                      const int t1 = std::min(mp, t0 + kSubBlockTokens);
                      std::array<double, KV_DIM> mean_k{};
                      for (int t = t0; t < t1; ++t) {
                        const float* kr = kf + std::size_t(t) * KV_DIM;
                        for (int c = 0; c < KV_DIM; ++c) mean_k[std::size_t(c)] += double(kr[c]);
                      }
                      const double inv_n = 1.0 / double(std::max(1, t1 - t0));
                      std::uint16_t* cdst =
                          cent.data() + (std::size_t(sb) * std::size_t(NUM_FULL_VISITS) + std::size_t(fi)) * KV_DIM;
                      for (int c = 0; c < KV_DIM; ++c) {
                        cdst[c] = f32_to_fp16_bits(float(mean_k[std::size_t(c)] * inv_n));
                      }
                    }
                  }
                }
              });
            }
            for (auto& th : pworkers) th.join();

            for (std::size_t idx = 0; idx < n_pk; ++idx) {
              const int p = park_pages[idx];
              const auto& dec = plan.decisions[std::size_t(p)];
              const auto tag = dec.receipt.has_value() ? dec.receipt->routing_tag : std::nullopt;
              const std::int64_t tok_hi = std::min<std::int64_t>(std::int64_t(eval_ids.size()), dec.logical_start + mp);
              std::vector<std::int32_t> page_toks;
              if (dec.logical_start >= 0 && tok_hi > dec.logical_start) {
                page_toks.assign(eval_ids.data() + dec.logical_start, eval_ids.data() + tok_hi);
              }
              const std::uint64_t spill_io_before = ram_store.spill_io_errors();
              const int pid = ram_store.park_page_q4(dec.logical_start, mp, packed_list[idx], cent_list[idx],
                                                     dec.thermal_score, /*basin_score=*/0.0, dec.action, tag,
                                                     /*taboo_suppressed=*/false, &page_toks);
              if (pid < 0 && ram_store.spill_io_errors() != spill_io_before) {
                throw std::runtime_error("NVMe spill write failed while parking a page at logical_pos " +
                                         std::to_string(logical_pos) + " (" + nvme_spill_file + ")");
              }
              if (pid < 0) {
                arm_stopped_host_ram = true;
                arm_stop_reason = "host_ram_cap_gib";
                for (std::size_t r = next_scale_idx; r < scales.size(); ++r) {
                  not_run_rungs_json[std::to_string(scales[r])] = "not run: host RAM";
                }
                std::printf("  [%s] Clean stop during compaction at logical_pos=%lld: DeepMetalRamStore reached host_ram_cap_gib=%d\n",
                            aname.c_str(), static_cast<long long>(logical_pos), host_ram_cap_gib);
                std::fflush(stdout);
                break;
              }
            }
            if (arm_stopped_host_ram) break;
          }

          // Build compacted active VRAM directly from exact raw bytes (no FP8 requantization drift on kept rows).
          const int new_active_len = cfg.n_sinks + int(keep_pages.size()) * mp + tail_len;
          std::vector<std::int64_t> new_lpos;
          new_lpos.reserve(std::size_t(new_active_len));
          for (int i = 0; i < cfg.n_sinks; ++i) new_lpos.push_back(active_lpos[std::size_t(i)]);
          for (int kp : keep_pages) {
            for (int t = 0; t < mp; ++t) new_lpos.push_back(active_lpos[std::size_t(aging_begin + kp * mp + t)]);
          }
          for (int i = 0; i < tail_len; ++i) new_lpos.push_back(active_lpos[std::size_t(tail_start + i)]);

          const std::size_t kept_and_tail_b = std::size_t(int(keep_pages.size()) * mp + tail_len) * row_b;
          const std::size_t tail_b = std::size_t(tail_len) * row_b;
          const std::size_t page_b = std::size_t(mp) * row_b;
          std::vector<std::uint8_t> dst_k_buf(kept_and_tail_b), dst_v_buf(kept_and_tail_b);
          for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
            char* kc = static_cast<char*>(st_ptr->k_full_at(fi).data);
            char* vc = static_cast<char*>(st_ptr->v_full_at(fi).data);
            std::size_t off_b = 0;
            for (int kp : keep_pages) {
              std::memcpy(dst_k_buf.data() + off_b, raw_k[std::size_t(fi)].data() + std::size_t(kp) * page_b, page_b);
              std::memcpy(dst_v_buf.data() + off_b, raw_v[std::size_t(fi)].data() + std::size_t(kp) * page_b, page_b);
              off_b += page_b;
            }
            CUDA_CHECK(cudaMemcpy(dst_k_buf.data() + off_b, kc + std::size_t(tail_start) * row_b, tail_b,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(dst_v_buf.data() + off_b, vc + std::size_t(tail_start) * row_b, tail_b,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpyAsync(kc + std::size_t(cfg.n_sinks) * row_b, dst_k_buf.data(), kept_and_tail_b,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(vc + std::size_t(cfg.n_sinks) * row_b, dst_v_buf.data(), kept_and_tail_b,
                                       cudaMemcpyHostToDevice, stream));
          }
          CUDA_CHECK(cudaStreamSynchronize(stream));
          active_len = new_active_len;
          active_lpos = std::move(new_lpos);
          ++compactions_done;
          compact_total_s += elapsed_s(t_cmp);
          if (logical_pos >= next_progress_pos) {
            std::printf(
                "  [%s] progress pos=%lld/%d (%.1f%%) pf_tps=%.0f cmp_s=%.1f pages=%zu spilled=%zu (%.2f GiB) ram=%.2f GiB rss=%.2f GiB elapsed=%.0fs\n",
                aname.c_str(), static_cast<long long>(logical_pos), scales.back(),
                100.0 * double(logical_pos) / double(scales.back()),
                double(logical_pos) / std::max(prefill_total_s, 1e-6), compact_total_s, ram_store.page_count(),
                ram_store.spilled_page_count(), double(ram_store.spilled_disk_bytes()) / double(1ULL << 30),
                double(ram_store.used_ram_bytes()) / double(1ULL << 30), sample_process_peak_rss_gib(),
                elapsed_s(t_arm));
            std::fflush(stdout);
            while (next_progress_pos <= logical_pos) next_progress_pos += 1000000LL;
          }
          if (deadline_exceeded()) {
            arm_stopped_partial = true;
            hit_deadline = true;
            report["arms"][aname] = {
                {"arm", aname},
                {"arm_status", "partial_deadline"},
                {"stopped_at_logical_pos", logical_pos},
                {"checkpoints", checkpoints_json},
                {"prefill_seconds", prefill_total_s},
                {"prefill_tok_per_s", double(logical_pos) / std::max(prefill_total_s, 1e-6)},
                {"compaction_seconds", compact_total_s},
                {"crc_checks_passed", crc_checks_passed},
                {"crc_checks_failed", crc_checks_failed},
                {"arm_seconds", elapsed_s(t_arm)},
            };
            for (std::size_t j = arm_idx; j < arms.size(); ++j) incomplete_arms.push_back(arm_name(arms[j]));
            break;
          }
        }
      }

      if (logical_pos == target_scale) {
        std::printf(
            "  [%s] Scale %d reached (slot=%d, active=%d, parked=%zu, ledger=%zu, compactions=%d, pf=%.1fs, cmp=%.1fs)\n",
            aname.c_str(), target_scale, current_slot_id, active_len, ram_store.page_count(), ledger.record_count(),
            compactions_done, prefill_total_s, compact_total_s);
        std::fflush(stdout);

        auto ckpt_snap = capture_active_snapshot(*st_ptr, logical_pos, active_len, active_lpos, stream);

        const Json baton_check = Json(nullptr);  // live recipient handoff runs on Arm4 only (omitted_on_main)

        // Active-window & suppressed-page exact span trace (lossless RLE intervals + pack span mapping).
        const auto active_ivs = rle_active_intervals(active_lpos);
        const auto supp_lstarts = ram_store.suppressed_logical_starts();
        Json active_spans_json = Json::array();
        for (const auto& [s, e] : active_ivs) active_spans_json.push_back({s, e});
        Json active_injected_json = Json::array();
        Json suppressed_injected_json = Json::array();
        if (pack.contains("injected_spans") && pack.at("injected_spans").is_array()) {
          for (const auto& sp : pack.at("injected_spans")) {
            const std::int64_t a = sp.at("tok_start").get<std::int64_t>();
            const std::int64_t b = sp.at("tok_end").get<std::int64_t>();
            const int sc_sp = sp.at("checkpoint_scale").get<int>();
            const std::string role = sp.at("role").get<std::string>();
            if (intervals_overlap(active_ivs, a, b)) {
              active_injected_json.push_back({{"scale", sc_sp}, {"role", role}, {"tok_start", a}, {"tok_end", b}});
            }
            for (std::int64_t ls : supp_lstarts) {
              if (ls < b && (ls + cfg.micro_page_tokens) > a) {
                suppressed_injected_json.push_back(
                    {{"scale", sc_sp}, {"role", role}, {"tok_start", a}, {"tok_end", b}, {"page_logical_start", ls}});
                break;
              }
            }
          }
        }

        // Helper: rehydrate a specific list of parked page_ids chronologically into active VRAM right before recent_tail.
        auto inject_rehydrated_pages = [&](const std::vector<PageRetrievalHit>& hits_in, int& out_rehyd_pages,
                                           Json& out_lstarts, bool count_crc) -> int {
          std::vector<PageRetrievalHit> sorted_hits = hits_in;
          std::stable_sort(sorted_hits.begin(), sorted_hits.end(), [](const PageRetrievalHit& a, const PageRetrievalHit& b) {
            if (a.logical_start != b.logical_start) return a.logical_start < b.logical_start;
            return a.page_id < b.page_id;
          });
          if (sorted_hits.empty()) return active_len;
          const int tail_n = cfg.recent_tail;
          const int insert_at = active_len - tail_n;
          const std::size_t row_b = st_ptr->full_row_bytes();
          std::vector<std::array<std::vector<float>, NUM_FULL_VISITS>> rk_list, rv_list;
          int add_toks = 0;
          for (const auto& hit : sorted_hits) {
            std::array<std::vector<float>, NUM_FULL_VISITS> ok_k, ok_v;
            if (ram_store.rehydrate_page_f32(hit.page_id, ok_k, ok_v)) {
              if (count_crc) ++crc_checks_passed;
              add_toks += ram_store.page(hit.page_id).n_tokens;
              rk_list.push_back(std::move(ok_k));
              rv_list.push_back(std::move(ok_v));
              out_lstarts.push_back(hit.logical_start);
              ++out_rehyd_pages;
            } else {
              // A page that fails its CRC32C or cannot be read back is never injected.
              std::fprintf(stderr,
                           "ERROR: page %d (logical_start %lld) failed rehydration: %s; spill_crc_errors=%llu "
                           "spill_io_errors=%llu\n",
                           hit.page_id, static_cast<long long>(hit.logical_start),
                           ram_store.page_is_spilled(hit.page_id) ? "NVMe spill CRC32C mismatch or short read"
                                                                  : "host-RAM CRC32C mismatch",
                           static_cast<unsigned long long>(ram_store.spill_crc_errors()),
                           static_cast<unsigned long long>(ram_store.spill_io_errors()));
              if (count_crc) ++crc_checks_failed;
            }
          }
          if (add_toks > 0 && active_len + add_toks + 512 < state_cap) {
            std::vector<std::uint8_t> tail_k(std::size_t(tail_n) * row_b), tail_v(std::size_t(tail_n) * row_b);
            for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
              char* kc = static_cast<char*>(st_ptr->k_full_at(fi).data);
              char* vc = static_cast<char*>(st_ptr->v_full_at(fi).data);
              CUDA_CHECK(cudaMemcpy(tail_k.data(), kc + std::size_t(insert_at) * row_b, tail_k.size(),
                                    cudaMemcpyDeviceToHost));
              CUDA_CHECK(cudaMemcpy(tail_v.data(), vc + std::size_t(insert_at) * row_b, tail_v.size(),
                                    cudaMemcpyDeviceToHost));
              int cur_r = insert_at;
              for (std::size_t hi = 0; hi < rk_list.size(); ++hi) {
                const int nt = int(rk_list[hi][std::size_t(fi)].size()) / KV_DIM;
                upload_kv_rows_f32(*st_ptr, false, fi, cur_r, nt, rk_list[hi][std::size_t(fi)].data(), stream);
                upload_kv_rows_f32(*st_ptr, true, fi, cur_r, nt, rv_list[hi][std::size_t(fi)].data(), stream);
                cur_r += nt;
              }
              CUDA_CHECK(cudaMemcpyAsync(kc + std::size_t(cur_r) * row_b, tail_k.data(), tail_k.size(),
                                         cudaMemcpyHostToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(vc + std::size_t(cur_r) * row_b, tail_v.data(), tail_v.size(),
                                         cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return active_len + add_toks;
          }
          return active_len;
        };

        auto append_question_tokens = [&](const Json& pr, std::vector<std::int32_t>& dst) {
          if (pr.contains("question_prefix_ids") && pr.contains("question_content_ids") &&
              pr.contains("question_turn_close_ids")) {
            const auto q_pre = pr.at("question_prefix_ids").get<std::vector<std::int32_t>>();
            const auto q_cnt = pr.at("question_content_ids").get<std::vector<std::int32_t>>();
            const auto q_cls = pr.at("question_turn_close_ids").get<std::vector<std::int32_t>>();
            dst.insert(dst.end(), q_pre.begin(), q_pre.end());
            dst.insert(dst.end(), q_cnt.begin(), q_cnt.end());
            dst.insert(dst.end(), q_cls.begin(), q_cls.end());
          } else {
            const auto q_ids = pr.at("question_ids").get<std::vector<std::int32_t>>();
            dst.insert(dst.end(), q_ids.begin(), q_ids.end());
          }
        };

        // Evaluate all held-out probes for this checkpoint scale.
        Json probe_rows = Json::array();
        int n_pass = 0;
        int rung_coarse_probes = 0;
        std::uint64_t rung_cand_sum = 0;
        int rung_ret_probes = 0;
        for (const auto& pr : probes_by_scale[target_scale]) {
          restore_active_snapshot(*st_ptr, ckpt_snap, stream);
          const auto t_q = Clock::now();
          int probe_active_len = active_len;
          std::vector<std::int32_t> suffix_ids;
          int rehydrated_pages = 0;
          int ledger_recalls = 0;
          double retrieve_ms = 0.0;
          Json rehydrated_lstarts = Json::array();
          std::vector<PageRetrievalHit> natural_hits;
          ReproRetrievalStats ret_stats;

          {
            if (ram_store.page_count() > 0 && cfg.rehydrate_top_k_pages > 0) {
              // Strictly generic content-token query selection (strips ONLY fixed template/turn-header tokens).
              const auto q_ret_ids = (pr.contains("question_content_ids") ? pr.at("question_content_ids") : pr.at("question_ids"))
                                         .get<std::vector<std::int32_t>>();
              const int qT = int(std::min<std::size_t>(std::size_t(prefill_chunk), q_ret_ids.size()));
              CUDA_CHECK(cudaMemcpyAsync(d_tok_buf.p, q_ret_ids.data(), std::size_t(qT) * sizeof(std::int32_t),
                                         cudaMemcpyHostToDevice, stream));
              std::array<std::vector<ActT>, NUM_FULL_VISITS> q_cap_act;
              PrefillCompactionHook qh;
              qh.kv_write_pos = active_len;
              qh.capture_q_tail = qT;
              qh.q_tail_host = &q_cap_act;
              prefiller.run(*st_ptr, static_cast<const std::int32_t*>(d_tok_buf.p), qT, int(logical_pos),
                            static_cast<float*>(d_logits.p), nullptr, {}, nullptr, &qh);
              CUDA_CHECK(cudaStreamSynchronize(stream));
              restore_active_snapshot(*st_ptr, ckpt_snap, stream);

              std::array<std::vector<float>, NUM_FULL_VISITS> q_cap_f32;
              for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
                q_cap_f32[std::size_t(fi)].resize(q_cap_act[std::size_t(fi)].size());
                for (std::size_t i = 0; i < q_cap_act[std::size_t(fi)].size(); ++i)
                  q_cap_f32[std::size_t(fi)][i] = act_to_f32(q_cap_act[std::size_t(fi)][i]);
              }
              const ReproRetrievalOptions& arm_ret = ret_opts;
              std::vector<std::int64_t> active_gap_next_starts;
              if (arm_ret.continuation_halo_pages > 0 && !q_ret_ids.empty() &&
                  int(active_lpos.size()) > cfg.n_sinks + cfg.recent_tail) {
                page_start_index.sync(ram_store);
                std::vector<std::int32_t> uniq_q = q_ret_ids;
                std::sort(uniq_q.begin(), uniq_q.end());
                uniq_q.erase(std::unique(uniq_q.begin(), uniq_q.end()), uniq_q.end());
                const int n_act = int(active_lpos.size());
                struct ActiveGapSeg {
                  std::int64_t next_ls;
                  int seg0;
                  int seg1;
                };
                std::vector<ActiveGapSeg> gap_segs;
                std::unordered_map<std::int32_t, std::uint32_t> act_df;
                for (int ai = cfg.n_sinks; ai + 1 < n_act; ++ai) {
                  if (active_lpos[std::size_t(ai + 1)] == active_lpos[std::size_t(ai)] + 1) continue;
                  const std::int64_t next_ls = active_lpos[std::size_t(ai)] + 1;
                  if (page_start_index.find(next_ls) < 0) continue;
                  const int seg0 = std::max(cfg.n_sinks, ai - cfg.micro_page_tokens + 1);
                  gap_segs.push_back({next_ls, seg0, ai});
                  std::vector<std::int32_t> seg_q;
                  for (int aj = seg0; aj <= ai; ++aj) {
                    const std::int64_t lp = active_lpos[std::size_t(aj)];
                    if (lp >= 0 && std::size_t(lp) < eval_ids.size()) {
                      const std::int32_t tid = eval_ids[std::size_t(lp)];
                      if (std::binary_search(uniq_q.begin(), uniq_q.end(), tid)) seg_q.push_back(tid);
                    }
                  }
                  std::sort(seg_q.begin(), seg_q.end());
                  seg_q.erase(std::unique(seg_q.begin(), seg_q.end()), seg_q.end());
                  for (std::int32_t tid : seg_q) act_df[tid] += 1u;
                }
                if (!gap_segs.empty()) {
                  const double n_docs = double(std::max<std::size_t>(1, ram_store.page_count() + gap_segs.size()));
                  std::vector<std::pair<std::int32_t, double>> q_weights;
                  double q_w_sum = 0.0;
                  for (std::int32_t tid : uniq_q) {
                    const std::uint32_t df_p = ram_store.token_doc_freq(tid);
                    auto ait = act_df.find(tid);
                    const std::uint32_t df_a = (ait != act_df.end()) ? ait->second : 0u;
                    const std::uint32_t df_tot = df_p + df_a;
                    if (df_tot == 0u) continue;
                    double w = std::log((1.0 + n_docs) / (1.0 + double(df_tot)));
                    if (arm_ret.idf_df_power > 0.0) w /= std::pow(double(df_tot), arm_ret.idf_df_power);
                    if (w > 0.0) {
                      q_weights.emplace_back(tid, w);
                      q_w_sum += w;
                    }
                  }
                  if (q_w_sum > 1e-12) {
                    const double min_seg_idf = std::max(0.35, arm_ret.min_idf_ratio);
                    std::vector<std::pair<double, std::int64_t>> scored_gaps;
                    for (const auto& gs : gap_segs) {
                      std::vector<std::int32_t> seg_tids;
                      seg_tids.reserve(std::size_t(gs.seg1 - gs.seg0 + 1));
                      for (int aj = gs.seg0; aj <= gs.seg1; ++aj) {
                        const std::int64_t lp = active_lpos[std::size_t(aj)];
                        if (lp >= 0 && std::size_t(lp) < eval_ids.size()) seg_tids.push_back(eval_ids[std::size_t(lp)]);
                      }
                      std::sort(seg_tids.begin(), seg_tids.end());
                      seg_tids.erase(std::unique(seg_tids.begin(), seg_tids.end()), seg_tids.end());
                      double mw = 0.0;
                      for (const auto& [tid, w] : q_weights) {
                        if (std::binary_search(seg_tids.begin(), seg_tids.end(), tid)) mw += w;
                      }
                      const double seg_idf = mw / q_w_sum;
                      if (seg_idf >= min_seg_idf) scored_gaps.emplace_back(seg_idf, gs.next_ls);
                    }
                    std::sort(scored_gaps.begin(), scored_gaps.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (std::size_t gi = 0; gi < scored_gaps.size() && gi < 2; ++gi) {
                      active_gap_next_starts.push_back(scored_gaps[gi].second);
                    }
                  }
                }
              }
              const auto t_ret = Clock::now();
              natural_hits = retrieve_top_k(
                  ram_store, page_start_index, q_cap_f32, qT, cfg.rehydrate_top_k_pages,
                  /*skip_taboo_suppressed=*/false, arm_ret, &q_ret_ids, &ret_stats,
                  active_gap_next_starts.empty() ? nullptr : &active_gap_next_starts);
              retrieve_ms = elapsed_s(t_ret) * 1000.0;
              ++rung_ret_probes;
              if (ret_stats.used_coarse_shortlist) ++rung_coarse_probes;
              rung_cand_sum += std::uint64_t(ret_stats.candidates_scored);
              probe_active_len = inject_rehydrated_pages(natural_hits, rehydrated_pages, rehydrated_lstarts, true);
            }

            // Neutral Verified Committed Records placed cleanly INSIDE the user turn (before the question & turn close).
            {
              auto rec_lines = ledger.recall_for_question(pr.at("question").get<std::string>());
              if (!rec_lines.empty()) {
                ledger_recalls = int(rec_lines.size());
                std::string block = "\n\nVerified Committed Records:\n";
                for (const auto& ln : rec_lines) block += ln + "\n";
                auto r_ids = tok.encode(block, false);
                suffix_ids.insert(suffix_ids.end(), r_ids.begin(), r_ids.end());
              }
            }
          }

          append_question_tokens(pr, suffix_ids);

          const std::string gen = run_greedy_decode(
              prefiller, *dec_ptr, *st_ptr, dec_buf, tok, suffix_ids, logical_pos, probe_active_len,
              pr.at("max_gen_tokens").get<int>(), d_tok_buf, d_logits, d_pos, active_hooks, stream);
          bool hit_forb = false;
          const bool ok = grade_probe(pr, gen, hit_forb);
          if (ok) ++n_pass;
          probe_rows.push_back({
              {"probe_id", pr.at("probe_id").get<std::string>()},
              {"family", pr.at("family")},
              {"depth_band", pr.value("depth_band", "band")},
              {"passed", ok},
              {"hit_forbidden_trap", hit_forb},
              {"rehydrated_pages", rehydrated_pages},
              {"rehydrated_logical_starts", rehydrated_lstarts},
              {"retrieve_ms", retrieve_ms},
              {"ledger_recalls", ledger_recalls},
              {"generated", gen},
              {"probe_seconds", elapsed_s(t_q)},
          });
        }

        // Optional standalone post-rehydration decode speed probe (pure GPU decode tok/s, zero rehydration/restore mixed in).
        Json standalone_decode_json = nullptr;
        if (decode_speed_probe_tokens > 0) {
          restore_active_snapshot(*st_ptr, ckpt_snap, stream);
          int bench_rp = 0;
          Json bench_ls = Json::array();
          std::vector<PageRetrievalHit> bench_hits;
          if (ram_store.page_count() > 0 && effective_max_rehyd_pages > 0) {
            const int take = std::min<int>(effective_max_rehyd_pages, int(ram_store.page_count()));
            for (int pi = 0; pi < take; ++pi) {
              const auto& rec = ram_store.page(pi);
              PageRetrievalHit h;
              h.page_id = rec.page_id;
              h.logical_start = rec.logical_start;
              h.logical_end = rec.logical_end;
              h.suppressed = rec.taboo_suppressed;
              bench_hits.push_back(h);
            }
          }
          const int bench_alen = inject_rehydrated_pages(bench_hits, bench_rp, bench_ls, false);
          // 4 untimed warmup steps + N timed pure decode steps (matching greedy decode loop; fail-closed finiteness check)
          constexpr int kWarmup = 4;
          constexpr std::int64_t kStartTok = 42;
          std::vector<float> tmp_logits(UNPADDED_VOCAB);
          std::int64_t cur_tok = kStartTok;
          std::int64_t cur_lpos = logical_pos;
          int cur_act = bench_alen;
          int finite_steps = 0;
          bool all_logits_finite = true;
          auto step_one = [&]() {
            CUDA_CHECK(cudaMemcpyAsync(dec_buf.token.data, &cur_tok, sizeof(cur_tok), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &cur_lpos, sizeof(cur_lpos), cudaMemcpyHostToDevice, stream));
            const std::int64_t full_off = cur_lpos - cur_act;
            dec_ptr->decode(dec_buf, static_cast<const std::int64_t*>(d_pos.p), false, stream, active_hooks, full_off);
            CUDA_CHECK(cudaMemcpyAsync(tmp_logits.data(), dec_buf.logits.data, tmp_logits.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int nxt = argmax_logits(tmp_logits);
            if (nxt >= 0) {
              ++finite_steps;
              cur_tok = std::int64_t(nxt);
            } else {
              all_logits_finite = false;
              cur_tok = kStartTok;
            }
            ++cur_lpos;
            ++cur_act;
          };
          for (int wi = 0; wi < kWarmup; ++wi) step_one();
          const auto t_dec0 = Clock::now();
          for (int di = 0; di < decode_speed_probe_tokens; ++di) step_one();
          const double dec_s = elapsed_s(t_dec0);
          standalone_decode_json = {
              {"start_token_id", kStartTok},
              {"tokens", decode_speed_probe_tokens},
              {"warmup_tokens", kWarmup},
              {"total_steps_checked", kWarmup + decode_speed_probe_tokens},
              {"finite_steps", finite_steps},
              {"all_logits_finite", all_logits_finite},
              {"active_len_pre_rehydrate", active_len},
              {"active_len_post_rehydrate", bench_alen},
              {"rehydrated_pages", bench_rp},
              {"decode_seconds", dec_s},
              {"decode_tok_per_s", double(decode_speed_probe_tokens) / std::max(dec_s, 1e-9)},
              {"avg_decode_ms", 1000.0 * dec_s / double(decode_speed_probe_tokens)},
          };
          std::printf("  [%s] Scale %d standalone decode (%d tok, active=%d->%d, finite=%s): %.2f tok/s (%.2f ms/tok)\n",
                      aname.c_str(), target_scale, decode_speed_probe_tokens, active_len, bench_alen,
                      all_logits_finite ? "true" : "false",
                      standalone_decode_json["decode_tok_per_s"].get<double>(),
                      standalone_decode_json["avg_decode_ms"].get<double>());
          std::fflush(stdout);
        }

        // Restore the clean stream state and verify full-state restore identity over every byte before advancing.
        restore_active_snapshot(*st_ptr, ckpt_snap, stream);
        auto post_snap = capture_active_snapshot(*st_ptr, logical_pos, active_len, active_lpos, stream);
        const bool restore_ok = active_snapshots_byte_equal(post_snap, ckpt_snap);
        if (!restore_ok) {
          throw std::runtime_error("Checkpoint 100%-byte restore identity FAILED at scale " +
                                   std::to_string(target_scale));
        }

        const auto fp = compute_memory_footprint(logical_pos, active_len, ram_store.total_parked_tokens(),
                                                 ledger_evicted_toks, ActiveKvFormat::FP8, cfg.micro_page_tokens,
                                                 state_cap);
        const double cur_used_vram = sample_gpu_used_vram_gib(peak_gpu_used_vram_gib);
        const double peak_rss_gib = sample_process_peak_rss_gib();
        const double rung_pf_s = prefill_total_s - rung_start_prefill_s;
        const double rung_cmp_s = compact_total_s - rung_start_compact_s;
        const std::int64_t rung_toks = logical_pos - rung_start_pos;
        std::uint64_t spill_file_stat_bytes = 0;
        if (!nvme_spill_file.empty()) {
          std::error_code ec;
          const auto fsz = std::filesystem::file_size(nvme_spill_file, ec);
          if (!ec) spill_file_stat_bytes = std::uint64_t(fsz);
        }
        const std::string ret_path_label = (rung_coarse_probes > 0) ? "coarse retrieval path" : "exact full scan";
        checkpoints_json[std::to_string(target_scale)] = {
            {"scale_tokens", target_scale},
            {"active_slot_id", current_slot_id},
            {"active_len", active_len},
            {"parked_ram_pages", ram_store.page_count()},
            {"spilled_nvme_pages", ram_store.spilled_page_count()},
            {"spilled_nvme_bytes", ram_store.spilled_disk_bytes()},
            {"spilled_nvme_gib", double(ram_store.spilled_disk_bytes()) / double(1ULL << 30)},
            {"nvme_spill_file_stat_bytes", spill_file_stat_bytes},
            {"ram_q4_gib", double(ram_store.ram_q4_bytes()) / double(1ULL << 30)},
            {"parked_ram_tokens", ram_store.total_parked_tokens()},
            {"parked_ram_gib", double(ram_store.used_ram_bytes()) / double(1ULL << 30)},
            {"spill_rehydrated_pages", ram_store.spill_rehydrated_pages()},
            {"spill_crc_errors", ram_store.spill_crc_errors()},
            {"spill_io_errors", ram_store.spill_io_errors()},
            {"ram_index_digest_sha256", ram_store.index_digest_sha256()},
            {"process_peak_rss_gib", peak_rss_gib},
            {"cumulative_prefill_seconds", prefill_total_s},
            {"cumulative_prefill_tok_per_s", double(logical_pos) / std::max(prefill_total_s, 1e-6)},
            {"cumulative_compaction_seconds", compact_total_s},
            {"rung_tokens", rung_toks},
            {"rung_prefill_seconds", rung_pf_s},
            {"rung_prefill_tok_per_s", double(rung_toks) / std::max(rung_pf_s, 1e-6)},
            {"rung_compaction_seconds", rung_cmp_s},
            {"elapsed_seconds_since_arm_start", elapsed_s(t_arm)},
            {"retrieval_path", ret_path_label},
            {"coarse_scan_threshold", coarse_scan_threshold},
            {"coarse_shortlist_probes", rung_coarse_probes},
            {"mean_candidates_scored", rung_ret_probes > 0 ? double(rung_cand_sum) / double(rung_ret_probes) : 0.0},
            {"past_fp32_position_boundary", target_scale > 16777216},
            {"effective_rehydrate_max_pages", effective_max_rehyd_pages},
            {"effective_rehydrate_max_tokens", effective_max_rehyd_pages * cfg.micro_page_tokens},
            {"ledger_records", ledger.record_count()},
            {"ledger_evicted_tokens", ledger_evicted_toks},
            {"compactions_done", compactions_done},
            {"projected_active_global_vram_gib", double(fp.global_vram_bytes) / double(1ULL << 30)},
            {"projected_active_total_kv_vram_gib", double(fp.total_kv_vram_bytes) / double(1ULL << 30)},
            {"allocated_state_cap_tokens", state_cap},
            {"allocated_state_device_gib", double(slot_alloc_b) / double(1ULL << 30)},
            {"measured_gpu_used_vram_gib", cur_used_vram},
            {"global_only_compression_ratio", fp.global_only_compression_ratio},
            {"inclusive_total_kv_compression_ratio", fp.inclusive_total_kv_compression_ratio},
            {"allocated_state_compression_ratio", fp.allocated_state_compression_ratio},
            {"full_state_sha256", post_snap.full_state_sha256},
            {"full_state_bytes_hashed", post_snap.full_state_bytes_hashed},
            {"restore_identity_ok", restore_ok},
            {"baton_handoff", baton_check},
            {"passed", n_pass},
            {"total", int(probe_rows.size())},
            {"active_window_spans", active_spans_json},
            {"suppressed_logical_starts", supp_lstarts},
            {"active_injected_spans", active_injected_json},
            {"suppressed_injected_spans", suppressed_injected_json},
            {"standalone_decode_probe", standalone_decode_json},
            {"probes", probe_rows},
        };
        int rung_traps = 0;
        for (const auto& pr_row : probe_rows) {
          if (pr_row.value("hit_forbidden_trap", false)) ++rung_traps;
        }
        const bool decode_finite_ok =
            (decode_speed_probe_tokens <= 0) ||
            (standalone_decode_json.is_object() && standalone_decode_json.value("all_logits_finite", false));
        const bool rung_clean =
            (n_pass == int(probe_rows.size())) && (rung_traps == 0) && (crc_checks_failed == 0) && decode_finite_ok;
        if (first_failure_scale == 0) {
          if (rung_clean) {
            highest_clean_scale = target_scale;
          } else {
            first_failure_scale = target_scale;
          }
        }
        const bool will_stop_first_miss = stop_after_first_miss && (first_failure_scale > 0);
        if (will_stop_first_miss) {
          arm_stopped_first_miss = true;
          arm_stop_reason = "first_miss";
        }
        const bool will_stop_below_score = (stop_below_rung_score > 0 && n_pass < stop_below_rung_score);
        if (will_stop_below_score) {
          arm_stopped_below_score = true;
          arm_stop_reason = "rung_score_below_threshold";
          for (std::size_t r = next_scale_idx + 1; r < scales.size(); ++r) {
            not_run_rungs_json[std::to_string(scales[r])] =
                "not run: stopping rule (prior rung scored " + std::to_string(n_pass) + "/" +
                std::to_string(probe_rows.size()) + " < " + std::to_string(stop_below_rung_score) + ")";
          }
        }

        const std::string cur_status =
            will_stop_below_score
                ? "complete_stopped_on_score_threshold"
                : (will_stop_first_miss
                       ? "complete_stopped_on_first_miss"
                       : ((next_scale_idx + 1 == scales.size()) ? "complete" : "in_progress"));
        report["arms"][aname] = {
            {"arm", aname},
            {"arm_status", cur_status},
            {"stop_after_first_miss_enabled", stop_after_first_miss},
            {"stopped_after_first_miss", arm_stopped_first_miss},
            {"stop_below_rung_score", stop_below_rung_score},
            {"stopped_below_rung_score", arm_stopped_below_score},
            {"stopped_on_host_ram_cap", arm_stopped_host_ram},
            {"stop_reason", arm_stop_reason.empty() ? Json(nullptr) : Json(arm_stop_reason)},
            {"not_run_rungs", not_run_rungs_json},
            {"highest_clean_scale", highest_clean_scale},
            {"first_failure_scale", first_failure_scale > 0 ? Json(first_failure_scale) : Json(nullptr)},
            {"checkpoints", checkpoints_json},
            {"prefill_seconds", prefill_total_s},
            {"prefill_tok_per_s", double(logical_pos) / std::max(prefill_total_s, 1e-6)},
            {"compaction_seconds", compact_total_s},
            {"crc_checks_passed", crc_checks_passed},
            {"crc_checks_failed", crc_checks_failed},
            {"arm_seconds", elapsed_s(t_arm)},
        };
        report["peak_gpu_used_vram_gib"] = peak_gpu_used_vram_gib;
        write_json_atomic(out_path, report);
        append_rung_sha256_log(out_path, target_scale, rung_flush_cmd);
        rung_start_prefill_s = prefill_total_s;
        rung_start_compact_s = compact_total_s;
        rung_start_pos = logical_pos;
        ++next_scale_idx;

        if (will_stop_below_score) {
          std::printf("  [%s] --stop-below-rung-score=%d triggered at scale %d (passed=%d/%d, highest_clean_scale=%d)\n",
                      aname.c_str(), stop_below_rung_score, target_scale, n_pass, int(probe_rows.size()), highest_clean_scale);
          std::fflush(stdout);
          break;
        }
        if (will_stop_first_miss) {
          std::printf("  [%s] --stop-after-first-miss triggered at scale %d (passed=%d/%d, highest_clean_scale=%d)\n",
                      aname.c_str(), target_scale, n_pass, int(probe_rows.size()), highest_clean_scale);
          std::fflush(stdout);
          break;
        }

        if (next_scale_idx < scales.size() && deadline_exceeded()) {
          arm_stopped_partial = true;
          hit_deadline = true;
          report["arms"][aname]["arm_status"] = "partial_deadline";
          for (std::size_t j = arm_idx; j < arms.size(); ++j) incomplete_arms.push_back(arm_name(arms[j]));
          break;
        }
      }
    }

    if (arm_stopped_host_ram) {
      report["arms"][aname] = {
          {"arm", aname},
          {"arm_status", "complete_stopped_on_host_ram_cap"},
          {"stop_after_first_miss_enabled", stop_after_first_miss},
          {"stopped_after_first_miss", arm_stopped_first_miss},
          {"stop_below_rung_score", stop_below_rung_score},
          {"stopped_below_rung_score", arm_stopped_below_score},
          {"stopped_on_host_ram_cap", true},
          {"stop_reason", arm_stop_reason},
          {"not_run_rungs", not_run_rungs_json},
          {"highest_clean_scale", highest_clean_scale},
          {"first_failure_scale", first_failure_scale > 0 ? Json(first_failure_scale) : Json(nullptr)},
          {"checkpoints", checkpoints_json},
          {"prefill_seconds", prefill_total_s},
          {"prefill_tok_per_s", double(logical_pos) / std::max(prefill_total_s, 1e-6)},
          {"compaction_seconds", compact_total_s},
          {"crc_checks_passed", crc_checks_passed},
          {"crc_checks_failed", crc_checks_failed},
          {"arm_seconds", elapsed_s(t_arm)},
      };
      report["peak_gpu_used_vram_gib"] = peak_gpu_used_vram_gib;
      write_json_atomic(out_path, report);
      append_rung_sha256_log(out_path, int(logical_pos), rung_flush_cmd);
    }

    if (!arm_stopped_partial) {
      completed_arms.push_back(aname);
      report["completed_arms"] = completed_arms;
      write_json_atomic(out_path, report);
    } else {
      break;
    }
  }

  report["completed_arms"] = completed_arms;
  report["incomplete_arms"] = incomplete_arms;
  report["peak_gpu_used_vram_gib"] = peak_gpu_used_vram_gib;
  report["run_status"] = hit_deadline ? "partial_deadline" : "complete";
  if (hit_deadline) report["partial_reason"] = "wall_deadline_reached";
  report["total_elapsed_seconds"] = elapsed_s(t_start);
  write_json_atomic(out_path, report);
  CUDA_CHECK(cudaStreamDestroy(stream));
  std::printf("eval_thermal_kv_1021 FINISHED status=%s (%.1fs) -> %s\n",
              hit_deadline ? "partial_deadline" : "complete", elapsed_s(t_start), out_path.c_str());
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "eval_thermal_kv_1021: error: %s\n", e.what());
  return 2;
}
