// #1021 Real Inkling-2-Mini Streaming Thermal KV Compaction Evaluator (256K -> 1M -> 2M -> 5M).
//
// Evaluates:
//   - Disjoint 64K fit-only calibration:
//       * Exact pre-outcome MlpWrite d=2304 row taps (`mlp_tap_rows`) with explicit per-span alignment receipts
//         verifying tok_start <= tap_tok_pos < pre_outcome_tok_end < tok_end and exact token_id match.
//       * Fit-only calibration of BOTH `hot_thermal_cutoff` (fit evidence vs filler aging pages) AND
//         `basin_repulsion_cutoff` (fit benign vs dead-end KV centroids).
//       * #965 residual d=2304 (U_bad[2027,:]=0) + separate KV d=1024 bases + rank/site/beta-matched random controls.
//   - Pre-score strict finite bitwise gates (size-checked, finite-checked, memcmp == 0):
//       * Gate A: AntiCart(beta=0) disabled vs stock logits
//       * Gate B: Prefiller kv_write_pos == pos0 vs stock logits
//       * Gate C: Live RotationalBaton Slot 0 -> distinct Slot 1 decode logits
//       * Gate D: Prefiller mlp_tap_rows multi-row vs single-row exact alignment (and row != T-1)
//   - C0_DenseReference uncompacted 256K anchor
//   - 5 streaming arms across 256K -> 1M -> 2M -> 5M on Exact Needles/Ledger, Non-Needle Multi-Hop Synthesis,
//     and Dead-End Basin Distraction, with live distinct-recipient RotationalBaton handoffs at 1M and 5M on Arm 4
//     that compare finite FP32 logit bytes + 8-token greedy continuation, fail closed, and advance strictly FROM
//     the distinct recipient State.
//
// Supports `--dry-run-cpu` (zero GPU) and `--deadline-seconds` (clean partial_deadline termination at checkpoint boundary).
#include "core/act.h"
#include "core/device.h"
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
#include <vector>

using namespace ingine;
using namespace ingine::model;
using namespace ingine::model::thermal1021;
using Json = nlohmann::ordered_json;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_s(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

inline float act_to_f32(ActT x) {
#if INGINE_ACT_FP16
  return __half2float(x);
#else
  return __bfloat162float(x);
#endif
}

inline float fp8_e4m3_to_f32(std::uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return float(v);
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

// C13(b) >2^24 position precision receipt check: verifies exact int32/int64 relative-distance tracking and
// finite decode logits on GPU at adjacent positions (2^24 vs 2^24+1 and 28M vs 28M+1), FP64 log_scaling tau
// strict monotonicity above 2^24 (where FP32 float(pos+1) collides), and FP64 RoPE phase distinctness.
Json run_position_precision_above_2p24_check(const Weights& w, const Ablation& abl, cudaStream_t stream) {
  auto tau_f64 = [](std::int64_t pos) -> double {
    const double sc = double(pos + 1LL) * (1.0 / 8192.0);
    return 1.0 + 0.1 * std::log(sc > 1.0 ? sc : 1.0);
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
  const bool fp32_collides_at_2p24 = (float(p_2p24) == float(p_2p24 + 1LL));
  const double tau_delta_2p24 = tau_f64(p_2p24 + 1LL) - tau_f64(p_2p24);
  const double tau_delta_28m = tau_f64(p_28m + 1LL) - tau_f64(p_28m);
  const auto [c0, s0] = rope_f64_pair(p_2p24, 0, 128, 10000.0);
  const auto [c1, s1] = rope_f64_pair(p_2p24 + 1LL, 0, 128, 10000.0);
  const double rope_l1_2p24 = std::fabs(c1 - c0) + std::fabs(s1 - s0);
  const auto [c2, s2] = rope_f64_pair(p_28m, 0, 128, 10000.0);
  const auto [c3, s3] = rope_f64_pair(p_28m + 1LL, 0, 128, 10000.0);
  const double rope_l1_28m = std::fabs(c3 - c2) + std::fabs(s3 - s2);

  // Live GPU decode verification on a minimal State (max_ctx=64) at 2^24, 2^24+1, 28M, 28M+1
  auto probe_pair_gpu = [&](std::int64_t pos_a) -> Json {
    State st = make_state(64, /*kv_fp8=*/true);
    Decoder dec(w, abl, st);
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
  const bool all_ok =
      gpu_2p24.at("kpos_distinct_ok").get<bool>() && gpu_2p24.at("logits_a_finite").get<bool>() &&
      gpu_2p24.at("logits_b_finite").get<bool>() && gpu_2p24.at("logits_distinct").get<bool>() &&
      gpu_28m.at("kpos_distinct_ok").get<bool>() && gpu_28m.at("logits_a_finite").get<bool>() &&
      gpu_28m.at("logits_b_finite").get<bool>() && gpu_28m.at("logits_distinct").get<bool>() &&
      (tau_delta_2p24 > 0.0) && (tau_delta_28m > 0.0) && (rope_l1_2p24 > 0.5) && (rope_l1_28m > 0.5);

  return {
      {"main_model_position_encoding", "exact int32/int64 relative-distance bias d = P - kp (no main-model RoPE; valid to 2^31-1) + FP64 log_scaling tau(pos)"},
      {"drafter_rope_encoding", "FP64 phase reduction mod 2*pi for pos >= 2^20 (draft_device.cuh::rope_cos_sin)"},
      {"naive_fp32_collides_at_2p24", fp32_collides_at_2p24},
      {"tau_f64_delta_2p24", tau_delta_2p24},
      {"tau_f64_delta_28m", tau_delta_28m},
      {"rope_f64_l1_delta_2p24", rope_l1_2p24},
      {"rope_f64_l1_delta_28m", rope_l1_28m},
      {"gpu_decode_2p24", gpu_2p24},
      {"gpu_decode_28m", gpu_28m},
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

// Full 100%-byte host snapshot of an active compacted State (zero sampling in SHA-256!)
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

// Lightweight 172 MiB snapshot for append-only DenseReference at >262K (e.g. 5M dense C0 on B300).
// Full KV rows [0..logical_pos) are read-only during greedy probe decode; only sliding rings & conv states mutate.
struct TailOnlyStateSnapshot {
  std::int64_t logical_pos = 0;
  std::vector<std::uint8_t> k_ring_bytes, v_ring_bytes, ring_pos_bytes;
  std::vector<std::uint8_t> conv_k_bytes, conv_v_bytes, conv_attn_bytes, conv_mlp_bytes;
  std::string tail_state_sha256;
  std::uint64_t tail_bytes_hashed = 0;
};

TailOnlyStateSnapshot capture_tail_only_snapshot(const State& st, std::int64_t logical_pos, cudaStream_t stream) {
  CUDA_CHECK(cudaStreamSynchronize(stream));
  TailOnlyStateSnapshot s;
  s.logical_pos = logical_pos;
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
  Sha256Hasher h;
  h.update(&s.logical_pos, sizeof(s.logical_pos));
  h.update(s.k_ring_bytes.data(), s.k_ring_bytes.size());
  h.update(s.v_ring_bytes.data(), s.v_ring_bytes.size());
  h.update(s.ring_pos_bytes.data(), s.ring_pos_bytes.size());
  h.update(s.conv_k_bytes.data(), s.conv_k_bytes.size());
  h.update(s.conv_v_bytes.data(), s.conv_v_bytes.size());
  h.update(s.conv_attn_bytes.data(), s.conv_attn_bytes.size());
  h.update(s.conv_mlp_bytes.data(), s.conv_mlp_bytes.size());
  s.tail_bytes_hashed = h.bytes_hashed();
  s.tail_state_sha256 = h.final_hex();
  return s;
}

void restore_tail_only_snapshot(State& st, const TailOnlyStateSnapshot& s, cudaStream_t stream) {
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
                                    const std::string& repulsor_sha, cudaStream_t stream) {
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
  b.repulsor_basis_sha256 = repulsor_sha;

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
// used IDENTICALLY by fit-split hot_thermal_cutoff calibration and live streaming compaction!
struct PageRawScores {
  double attn_score = 0.0;
  double salience_score = 0.0;
  double basin_score = 0.0;
};

std::vector<PageRawScores> score_aging_pages_parallel(
    const std::array<std::vector<float>, NUM_FULL_VISITS>& aging_k,
    const std::array<std::vector<float>, NUM_FULL_VISITS>& aging_v,
    const std::array<std::vector<ActT>, NUM_FULL_VISITS>& obs_q, int n_pages, int mp, bool compute_basin,
    const std::array<RepulsorBasis, NUM_FULL_VISITS>* kv_basis) {
  const int aging_aligned_toks = n_pages * mp;
  const int n_sub = (mp + kSubBlockTokens - 1) / kSubBlockTokens;
  std::array<std::vector<double>, NUM_FULL_VISITS> v_attn, v_sal, v_sub_basin;
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    v_attn[std::size_t(fi)].assign(std::size_t(n_pages), 0.0);
    v_sal[std::size_t(fi)].assign(std::size_t(n_pages), 0.0);
    if (compute_basin) {
      v_sub_basin[std::size_t(fi)].assign(std::size_t(n_pages) * std::size_t(n_sub), 0.0);
    }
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
        if (compute_basin && kv_basis) {
          // Scale-matched 64-token sub-block KV basin score (prevents 50-tok dead-end dilution in 256-tok pages!).
          for (int sb = 0; sb < n_sub; ++sb) {
            const int t0 = sb * kSubBlockTokens;
            const int t1 = std::min(mp, t0 + kSubBlockTokens);
            std::array<double, KV_DIM> sb_acc{};
            for (int t = t0; t < t1; ++t) {
              const float* kr = k_all + std::size_t(row0 + t) * KV_DIM;
              for (int c = 0; c < KV_DIM; ++c) sb_acc[std::size_t(c)] += double(kr[c]);
            }
            const double inv_sb = 1.0 / double(std::max(1, t1 - t0));
            std::array<float, KV_DIM> sb_k{};
            for (int c = 0; c < KV_DIM; ++c) sb_k[std::size_t(c)] = float(sb_acc[std::size_t(c)] * inv_sb);
            v_sub_basin[std::size_t(fi)][std::size_t(p) * std::size_t(n_sub) + std::size_t(sb)] =
                repulsor_unit_beta_score(sb_k.data(), (*kv_basis)[std::size_t(fi)]);
          }
        }
      }
    });
  }
  for (auto& th : workers) th.join();

  std::vector<PageRawScores> out(static_cast<std::size_t>(n_pages));
  for (int p = 0; p < n_pages; ++p) {
    double a = 0.0, s = 0.0, b_max = 0.0;
    for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
      a += v_attn[std::size_t(fi)][std::size_t(p)];
      s += v_sal[std::size_t(fi)][std::size_t(p)];
    }
    if (compute_basin) {
      for (int sb = 0; sb < n_sub; ++sb) {
        double sb_avg = 0.0;
        for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
          sb_avg += v_sub_basin[std::size_t(fi)][std::size_t(p) * std::size_t(n_sub) + std::size_t(sb)];
        }
        b_max = std::max(b_max, sb_avg / double(NUM_FULL_VISITS));
      }
    }
    out[std::size_t(p)] = {a / double(NUM_FULL_VISITS), s / double(NUM_FULL_VISITS), b_max};
  }
  return out;
}

// Mount a #965 AntiCartSite onto GPU device buffers for visit `hook_visit` (beta==0 => disabled bitwise no-op).
struct DeviceAntiCartMount {
  DeviceBuffer table_dev;
  DeviceBuffer u_bad_dev;
  DeviceBuffer mu_good_dev;
  DeviceBuffer stats_tok_dev;
  DeviceBuffer stats_rem_dev;
  DeviceBuffer stats_cen_dev;
  int hook_visit = 41;

  void setup(const RepulsorBasis& basis, float beta, cudaStream_t stream) {
    hook_visit = basis.hook_visit >= 0 ? basis.hook_visit : 41;
    kernels::persona::PersonaDeviceTable host_tbl{};
    host_tbl.active = 1;
    if (basis.rank > 0 && beta != 0.0f && basis.control_kind != RepulsorControlKind::Disabled) {
      std::vector<float> u_f32(basis.u_bad.size());
      for (std::size_t i = 0; i < basis.u_bad.size(); ++i) u_f32[i] = float(basis.u_bad[i]);
      std::vector<float> mu_f32(basis.mu_good.size());
      for (std::size_t i = 0; i < basis.mu_good.size(); ++i) mu_f32[i] = float(basis.mu_good[i]);
      u_bad_dev = DeviceBuffer(u_f32.size() * sizeof(float));
      mu_good_dev = DeviceBuffer(mu_f32.size() * sizeof(float));
      stats_tok_dev = DeviceBuffer(sizeof(std::uint32_t));
      stats_rem_dev = DeviceBuffer(sizeof(float));
      stats_cen_dev = DeviceBuffer(sizeof(float));
      u_bad_dev.copy_from_host(u_f32.data(), u_f32.size() * sizeof(float));
      mu_good_dev.copy_from_host(mu_f32.data(), mu_f32.size() * sizeof(float));
      stats_tok_dev.fill(0);
      stats_rem_dev.fill(0);
      stats_cen_dev.fill(0);

      auto& site = host_tbl.anti_cart_mlp[hook_visit];
      site.u_bad = static_cast<const float*>(u_bad_dev.p);
      site.mu_good = static_cast<const float*>(mu_good_dev.p);
      site.rank = basis.rank;
      site.beta = beta;
      site.stats_tokens = static_cast<std::uint32_t*>(stats_tok_dev.p);
      site.stats_removed_sq = static_cast<float*>(stats_rem_dev.p);
      site.stats_centered_sq = static_cast<float*>(stats_cen_dev.p);
    } else {
      host_tbl.anti_cart_mlp[hook_visit].beta = 0.0f;
      host_tbl.anti_cart_mlp[hook_visit].rank = 0;
      host_tbl.anti_cart_mlp[hook_visit].u_bad = nullptr;
    }
    table_dev = DeviceBuffer(sizeof(kernels::persona::PersonaDeviceTable));
    CUDA_CHECK(cudaMemcpyAsync(table_dev.p, &host_tbl, sizeof(host_tbl), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  const kernels::persona::PersonaDeviceTable* device_ptr() const {
    return static_cast<const kernels::persona::PersonaDeviceTable*>(table_dev.p);
  }

  Json read_stats() const {
    if (!stats_tok_dev.p)
      return Json{{"tokens", 0}, {"removed_norm_sq", 0.0}, {"centered_norm_sq", 0.0}, {"removed_energy_ratio", 0.0}};
    std::uint32_t tok = 0;
    float rem = 0.0f, cen = 0.0f;
    CUDA_CHECK(cudaMemcpy(&tok, stats_tok_dev.p, sizeof(tok), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&rem, stats_rem_dev.p, sizeof(rem), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&cen, stats_cen_dev.p, sizeof(cen), cudaMemcpyDeviceToHost));
    return Json{
        {"tokens", tok},
        {"removed_norm_sq", double(rem)},
        {"centered_norm_sq", double(cen)},
        {"removed_energy_ratio", double(rem) / std::max(double(cen), 1e-30)},
    };
  }
};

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
  std::vector<CompactionArm> out;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item == "C0_DenseReference" || item == "dense") out.push_back(CompactionArm::DenseReference);
    else if (item == "Arm1_FIFO" || item == "fifo") out.push_back(CompactionArm::Fifo);
    else if (item == "Arm2_H2O_SnapKV" || item == "h2o") out.push_back(CompactionArm::H2oSnapKv);
    else if (item == "Arm3_Thermal_Ledger_DeepMetal" || item == "thermal")
      out.push_back(CompactionArm::ThermalLedgerDeepMetal);
    else if (item == "Arm4_Full_Thermal_Repulsor" || item == "full") out.push_back(CompactionArm::FullThermalRepulsor);
    else if (item == "Arm4_MatchedRandomControl" || item == "rand_ctrl")
      out.push_back(CompactionArm::FullRandomControl);
    else if (item == "B1_HostOffload_FIFO_Centroid" || item == "b1_fifo_ram")
      out.push_back(CompactionArm::HostOffloadFifoCentroid);
    else if (item == "B1b_Thermal_DeepMetal_NoLedger" || item == "b1b_thermal_no_ledger")
      out.push_back(CompactionArm::ThermalDeepMetalNoLedger);
    else if (item == "B2_TextChunk_BM25_RAG" || item == "b2_bm25_rag")
      out.push_back(CompactionArm::TextChunkBm25Rag);
    else if (!item.empty())
      throw std::invalid_argument("unknown arm: " + item);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path model_dir;
  std::filesystem::path pack_path;
  std::filesystem::path out_path = "/tmp/thermal_kv_1021_eval.json";
  std::filesystem::path head_weights_path;
  // Highest-value causal arms first so even under a worst-case partial deadline stop,
  // C0, FIFO, Thermal+DeepMetal, Full+#965, and MatchedRandomControl never split across a deadline.
  std::string arms_csv =
      "C0_DenseReference,Arm1_FIFO,Arm3_Thermal_Ledger_DeepMetal,Arm4_Full_Thermal_Repulsor,"
      "Arm4_MatchedRandomControl,Arm2_H2O_SnapKV";
  std::string scales_csv;
  std::string causal_replay_csv;
  std::string straddle_causal_replay_csv;
  std::string b300_ladder_csv;
  std::string build_commit;
  std::string rung_flush_cmd;
  std::string nvme_spill_file;
  std::string compare_v4_grid_csv;
  int vram_max_tokens = 65536;
  int vram_target_tokens = 32768;
  int prefill_chunk = 2048;
  int rehydrate_top_k = 8;
  int host_ram_cap_gib = 128;
  int ram_q4_cap_gib = -1;
  int dense_max_scale = 262144;
  int coarse_scan_threshold = 24000;
  int coarse_shortlist_k = 512;
  int v3_two_hop_pass1_k = 0;
  int continuation_halo_pages = 0;
  int max_rehydrate_pages = 0;
  double idf_weight = 0.6;
  double v3_idf_df_power = 0.0;
  double v3_min_idf_ratio = 0.0;
  double oasis_radius_weight = 0.0;
  double soft_query_pool_weight = 0.0;
  int decode_speed_probe_tokens = 0;
  int stop_below_rung_score = 0;
  int offload_vram_mb = 0;
  int offload_ram_mb = 12288;
  std::string offload_mode = "auto";
  double deadline_seconds = 0.0;
  bool dense_fp8 = true;
  bool dense_kv_bf16 = false;
  bool atlas_6g = false;
  bool prefill_chunk_explicit = false;
  bool v3_two_hop_bridge = false;
  bool v3_rare_idf_selectivity = false;
  bool stop_after_first_miss = false;
  bool keep_nvme_spill = false;
  bool v5_bridge_relative_knee = false;
  bool dry_run_cpu = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model-dir") model_dir = next();
    else if (a == "--pack") pack_path = next();
    else if (a == "--out") out_path = next();
    else if (a == "--arms") arms_csv = next();
    else if (a == "--scales") scales_csv = next();
    else if (a == "--vram-max-tokens") vram_max_tokens = std::stoi(next());
    else if (a == "--vram-target-tokens") vram_target_tokens = std::stoi(next());
    else if (a == "--prefill-chunk") { prefill_chunk = std::stoi(next()); prefill_chunk_explicit = true; }
    else if (a == "--rehydrate-top-k") rehydrate_top_k = std::stoi(next());
    else if (a == "--host-ram-cap-gib") host_ram_cap_gib = std::stoi(next());
    else if (a == "--deadline-seconds") deadline_seconds = std::stod(next());
    else if (a == "--dense-fp8") dense_fp8 = (next() != "0");
    else if (a == "--dense-kv-bf16") dense_kv_bf16 = true;
    else if (a == "--atlas-6g") atlas_6g = true;
    else if (a == "--offload-vram-mb") offload_vram_mb = std::stoi(next());
    else if (a == "--offload-ram-mb") offload_ram_mb = std::stoi(next());
    else if (a == "--offload-mode") offload_mode = next();
    else if (a == "--dense-max-scale") dense_max_scale = std::stoi(next());
    else if (a == "--v3-two-hop-bridge") v3_two_hop_bridge = true;
    else if (a == "--v3-two-hop-pass1-k") v3_two_hop_pass1_k = std::stoi(next());
    else if (a == "--v3-rare-idf-selectivity") v3_rare_idf_selectivity = true;
    else if (a == "--v3-idf-df-power") v3_idf_df_power = std::stod(next());
    else if (a == "--v3-min-idf-ratio") v3_min_idf_ratio = std::stod(next());
    else if (a == "--continuation-halo-pages") continuation_halo_pages = std::stoi(next());
    else if (a == "--max-rehydrate-pages") max_rehydrate_pages = std::stoi(next());
    else if (a == "--idf-weight") idf_weight = std::stod(next());
    else if (a == "--coarse-scan-threshold") coarse_scan_threshold = std::stoi(next());
    else if (a == "--coarse-shortlist-k") coarse_shortlist_k = std::stoi(next());
    else if (a == "--v5-bridge-relative-knee") v5_bridge_relative_knee = true;
    else if (a == "--head-weights") head_weights_path = next();
    else if (a == "--causal-replay-probes") causal_replay_csv = next();
    else if (a == "--straddle-causal-replay-probes") straddle_causal_replay_csv = next();
    else if (a == "--b300-capacity-ladder") b300_ladder_csv = next();
    else if (a == "--decode-speed-probe-tokens") decode_speed_probe_tokens = std::stoi(next());
    else if (a == "--build-commit") build_commit = next();
    else if (a == "--stop-after-first-miss") stop_after_first_miss = true;
    else if (a == "--stop-below-rung-score") stop_below_rung_score = std::stoi(next());
    else if (a == "--rung-flush-cmd") rung_flush_cmd = next();
    else if (a == "--nvme-spill-file") nvme_spill_file = next();
    else if (a == "--ram-q4-cap-gib") ram_q4_cap_gib = std::stoi(next());
    else if (a == "--keep-nvme-spill") keep_nvme_spill = true;
    else if (a == "--oasis-radius-weight") oasis_radius_weight = std::stod(next());
    else if (a == "--soft-query-pool-weight") soft_query_pool_weight = std::stod(next());
    else if (a == "--compare-v4-grid") compare_v4_grid_csv = next();
    else if (a == "--dry-run-cpu") dry_run_cpu = true;
    else throw std::invalid_argument("unknown arg: " + a);
  }
  if (atlas_6g) {
    if (offload_vram_mb == 0) offload_vram_mb = 5888;
    dense_fp8 = true;
    if (!prefill_chunk_explicit) prefill_chunk = 512;
  }
  if (pack_path.empty() && b300_ladder_csv.empty()) throw std::invalid_argument("--pack is required");
  if (!dry_run_cpu && model_dir.empty()) throw std::invalid_argument("--model-dir is required unless --dry-run-cpu");

  RetrievalOptions ret_opts;
  ret_opts.idf_weight = idf_weight;
  ret_opts.inverse_sqrt_df_selectivity = v3_rare_idf_selectivity;
  ret_opts.idf_df_power = v3_idf_df_power;
  ret_opts.min_idf_ratio = v3_min_idf_ratio;
  ret_opts.two_hop_bridge = v3_two_hop_bridge;
  ret_opts.two_hop_pass1_k = v3_two_hop_pass1_k;
  ret_opts.continuation_halo_pages = continuation_halo_pages;
  ret_opts.max_rehydrate_pages = max_rehydrate_pages;
  ret_opts.coarse_scan_threshold = coarse_scan_threshold;
  ret_opts.coarse_shortlist_k = coarse_shortlist_k;
  ret_opts.oasis_radius_weight = oasis_radius_weight;
  ret_opts.soft_query_pool_weight = soft_query_pool_weight;
  ret_opts.bridge_relative_idf_knee = v5_bridge_relative_knee;

  struct V4CompareSpec {
    std::string label;
    double oasis_w = 0.0;
    double softq_w = 0.0;
    int coarse_k = -1;      // <0 => inherit baseline coarse_shortlist_k
    int bridge_fix = -1;    // <0 => inherit baseline v5_bridge_relative_knee
  };
  std::vector<V4CompareSpec> v4_compare_specs;
  if (!compare_v4_grid_csv.empty()) {
    std::stringstream ss(compare_v4_grid_csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (item.empty()) continue;
      std::vector<std::string> parts;
      std::stringstream is(item);
      std::string tok_p;
      while (std::getline(is, tok_p, ':')) parts.push_back(tok_p);
      if (parts.size() < 3 || parts.size() > 5) {
        throw std::invalid_argument("bad --compare-v4-grid item (need label:oasis:softq[:coarse_k[:bridge_fix]]): " + item);
      }
      V4CompareSpec sp;
      sp.label = parts[0];
      sp.oasis_w = std::stod(parts[1]);
      sp.softq_w = std::stod(parts[2]);
      if (parts.size() >= 4) sp.coarse_k = std::stoi(parts[3]);
      if (parts.size() >= 5) sp.bridge_fix = std::stoi(parts[4]);
      v4_compare_specs.push_back(std::move(sp));
    }
  }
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
      ret_opts.head_weights[std::size_t(idx)] = arr.at(std::size_t(idx)).get<float>();
    }
    ret_opts.use_head_weights = true;
  }

  std::vector<std::string> causal_replay_ids;
  if (!causal_replay_csv.empty()) {
    std::stringstream ss(causal_replay_csv);
    std::string pid;
    while (std::getline(ss, pid, ',')) {
      if (!pid.empty()) causal_replay_ids.push_back(pid);
    }
  }
  auto is_causal_replay_probe = [&](const std::string& pid) {
    return std::find(causal_replay_ids.begin(), causal_replay_ids.end(), pid) != causal_replay_ids.end();
  };

  std::vector<std::string> straddle_replay_ids;
  if (!straddle_causal_replay_csv.empty()) {
    std::stringstream ss(straddle_causal_replay_csv);
    std::string pid;
    while (std::getline(ss, pid, ',')) {
      if (!pid.empty()) straddle_replay_ids.push_back(pid);
    }
  }
  auto is_straddle_replay_probe = [&](const std::string& pid) {
    return std::find(straddle_replay_ids.begin(), straddle_replay_ids.end(), pid) != straddle_replay_ids.end();
  };

  const auto t_start = Clock::now();

  // Optional standalone #1044 B300 HBM3e capacity & boundary-decode ladder (when --pack is omitted).
  if (!b300_ladder_csv.empty() && pack_path.empty()) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    double peak_vram = 0.0;
    const auto t_load = Clock::now();
    Weights w = load_weights(model_dir, dense_fp8, stream);
    Ablation abl;
    const double load_s = elapsed_s(t_load);
    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    sample_gpu_used_vram_gib(peak_vram);
    DeviceBuffer d_pos(sizeof(std::int64_t));
    Buffers dec_buf = make_buffers(1);
    std::vector<float> h_logits(UNPADDED_VOCAB);

    Json ladder = Json::array();
    std::stringstream ss(b300_ladder_csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (item.empty()) continue;
      const auto colon = item.find(':');
      const int target_n = std::stoi(colon == std::string::npos ? item : item.substr(0, colon));
      const std::string fmt = (colon == std::string::npos) ? "fp8" : item.substr(colon + 1);
      const bool use_fp8 = (fmt == "fp8");
      const bool use_q4 = (fmt == "q4" || fmt == "q4_0");
      Json row = {{"scale_tokens", target_n}, {"kv_format", fmt}};
      try {
        const auto t0 = Clock::now();
        State st = make_state(target_n + 64, use_fp8, use_q4);
        const std::uint64_t alloc_b = state_allocated_device_bytes(st);
        const double used_gib = sample_gpu_used_vram_gib(peak_vram);
        Decoder dec(w, abl, st);
        // Probe real decode kernel at scale-4..scale-1 (verifying zero int32 stride overflow & finite logits).
        std::vector<std::int64_t> probe_positions = {std::int64_t(target_n - 4), std::int64_t(target_n - 3),
                                                     std::int64_t(target_n - 2), std::int64_t(target_n - 1)};
        if (target_n > (1 << 24) + 4) {
          probe_positions.push_back((1LL << 24) - 2);
          probe_positions.push_back((1LL << 24) - 1);
          probe_positions.push_back((1LL << 24));
          probe_positions.push_back((1LL << 24) + 1);
        }
        bool all_finite = true;
        double sum_ms = 0.0;
        Json pos_checks = Json::array();
        for (std::int64_t p : probe_positions) {
          const std::int32_t tok_id = 42 + int(p & 7);
          CUDA_CHECK(cudaMemcpyAsync(dec_buf.token.data, &tok_id, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &p, sizeof(std::int64_t), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          const auto td = Clock::now();
          dec.decode(dec_buf, static_cast<const std::int64_t*>(d_pos.p), false, stream);
          CUDA_CHECK(cudaStreamSynchronize(stream));
          const double ms = elapsed_s(td) * 1000.0;
          sum_ms += ms;
          CUDA_CHECK(cudaMemcpy(h_logits.data(), dec_buf.logits.data, std::size_t(UNPADDED_VOCAB) * sizeof(float),
                                cudaMemcpyDeviceToHost));
          int argmax = 0;
          float best = -1e30f;
          bool fin = true;
          for (int vi = 0; vi < UNPADDED_VOCAB; ++vi) {
            if (!std::isfinite(h_logits[std::size_t(vi)])) {
              fin = false;
              break;
            }
            if (h_logits[std::size_t(vi)] > best) {
              best = h_logits[std::size_t(vi)];
              argmax = vi;
            }
          }
          all_finite = all_finite && fin;
          pos_checks.push_back({{"pos", p}, {"decode_ms", ms}, {"finite", fin}, {"argmax", argmax}, {"max_logit", best}});
        }
        row["status"] = all_finite ? "ok" : "non_finite_logits";
        row["measurement_kind"] = "hbm3e_allocation_and_boundary_decode_not_full_prefill";
        row["allocated_state_gib"] = double(alloc_b) / double(1ULL << 30);
        row["measured_gpu_used_vram_gib"] = used_gib;
        row["avg_decode_ms"] = sum_ms / double(std::max<std::size_t>(1, probe_positions.size()));
        row["setup_and_probe_seconds"] = elapsed_s(t0);
        row["position_checks"] = pos_checks;
        std::printf("  [B300 ladder] scale=%d fmt=%s alloc=%.2f GiB used=%.2f GiB avg_dec=%.2f ms finite=%d\n",
                    target_n, fmt.c_str(), double(alloc_b) / double(1ULL << 30), used_gib,
                    row["avg_decode_ms"].get<double>(), int(all_finite));
        std::fflush(stdout);
      } catch (const std::exception& ex) {
        row["status"] = "failed";
        row["error"] = ex.what();
        std::printf("  [B300 ladder] scale=%d fmt=%s FAILED: %s\n", target_n, fmt.c_str(), ex.what());
        std::fflush(stdout);
      }
      ladder.push_back(row);
    }
    std::vector<int> b300_dm_pages = {20000, 50000, 100000, 110000};
    // (ii) Exact 2^24 = 16,777,216 FP32 RoPE mantissa collision cliff vs FP64 mod-2pi phase reduction audit
    Json rope_audit;
    {
      constexpr int kPosA = (1 << 24);      // 16,777,216
      constexpr int kPosB = (1 << 24) + 1;  // 16,777,217
      constexpr double kInvTwoPi = 0.15915494309189533576888376337251436;
      constexpr double kTwoPi = 6.28318530717958647692528676655900577;
      double max_f32_diff = 0.0, max_f64_diff = 0.0, max_f32_err_vs_f64_at_5m = 0.0;
      for (int i = 0; i < 64; ++i) {
        const float inv_f = std::pow(10000.0f, (-float(i) * 2.0f) / 128.0f);
        const float a32 = float(kPosA) * inv_f, b32 = float(kPosB) * inv_f;
        max_f32_diff = std::max(max_f32_diff, double(std::fabs(std::cos(a32) - std::cos(b32))) +
                                                  double(std::fabs(std::sin(a32) - std::sin(b32))));
        const double inv_d = std::pow(10000.0, (-double(i) * 2.0) / 128.0);
        auto fp64_cs = [&](int pos) {
          const double turns = double(pos) * inv_d * kInvTwoPi;
          const double ang = (turns - std::floor(turns)) * kTwoPi;
          return std::pair<float, float>{float(std::cos(ang)), float(std::sin(ang))};
        };
        auto [ca, sa] = fp64_cs(kPosA);
        auto [cb, sb] = fp64_cs(kPosB);
        max_f64_diff = std::max(max_f64_diff, double(std::fabs(ca - cb)) + double(std::fabs(sa - sb)));
        auto [c5, s5] = fp64_cs(5000000);
        const float a5 = float(5000000) * inv_f;
        max_f32_err_vs_f64_at_5m = std::max(max_f32_err_vs_f64_at_5m,
                                            std::max(double(std::fabs(std::cos(a5) - c5)),
                                                     double(std::fabs(std::sin(a5) - s5))));
      }
      rope_audit = {
          {"pos_a", kPosA},
          {"pos_b", kPosB},
          {"fp32_float_cast_collides", float(kPosA) == float(kPosB)},
          {"fp32_adjacent_cos_sin_max_diff_at_2pow24", max_f32_diff},
          {"fp64_mod2pi_adjacent_cos_sin_max_diff_at_2pow24", max_f64_diff},
          {"fp32_vs_fp64_max_phase_error_at_5M", max_f32_err_vs_f64_at_5m},
          {"fp64_fix_wired_in_drafters_above_1M", true},
      };
    }

    // (iii) 100K+ parked DeepMetal page flat-scan vs Stage-1 inverted rare-IDF + coarse shortlist latency & recall
    // Uses 1-subblock (64-tok) pages for the 100K-page index scan benchmark (~1.6 GiB centroids + ~57 GiB Q4 = safe
    // inside 251 GiB RAM; or 16-tok minimal Q4 payload = ~14.7 GiB total for 100K pages, exact same 8x1024 centroid math).
    Json dm_bench = Json::array();
    {
      constexpr int kBenchTok = 16;  // 1 sub-block per page (exact 8x1024 FP16 centroid + 1 KiB coarse + rare-IDF)
      const std::size_t q4_b = 2ULL * std::size_t(NUM_FULL_VISITS) * std::size_t(kBenchTok) * std::size_t(kQ4RowBytes);
      const std::size_t cent_n = std::size_t(NUM_FULL_VISITS) * std::size_t(KV_DIM);
      std::vector<std::uint8_t> dummy_q4(q4_b, 0x55u);
      std::vector<std::uint16_t> base_cent(cent_n, f32_to_fp16_bits(0.1f));
      std::vector<std::uint16_t> sig_cent(cent_n, f32_to_fp16_bits(0.1f));
      for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
        sig_cent[std::size_t(fi) * KV_DIM + 1] = f32_to_fp16_bits(4.0f);
      }
      DeepMetalRamStore dm_store(std::uint64_t(host_ram_cap_gib) << 30);
      std::array<std::vector<float>, NUM_FULL_VISITS> qv;
      for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
        qv[std::size_t(fi)].assign(std::size_t(4) * kQHeads * kHeadDim, 0.0f);
        for (int t = 0; t < 4; ++t) {
          for (int h = 0; h < kQHeads; ++h) qv[std::size_t(fi)][(std::size_t(t) * kQHeads + h) * kHeadDim + 1] = 1.0f;
        }
      }
      int cur_pages = 0;
      for (int target_p : b300_dm_pages) {
        const int hop1_idx = target_p - 3;
        const int hop2_idx = target_p - 2;
        while (cur_pages < target_p) {
          std::vector<std::int32_t> ptoks = {10, 11, 12, 13, 14, 15, 200000 + (cur_pages % 5000)};
          const auto* cptr = &base_cent;
          if (cur_pages == hop1_idx) {
            ptoks = {10, 11, 700, 990001 + target_p, 995001 + target_p};
            cptr = &sig_cent;
          } else if (cur_pages == hop2_idx) {
            ptoks = {10, 11, 995001 + target_p, 999001 + target_p};
          } else if (cur_pages % 500 == 0) {
            ptoks.push_back(700);
            ptoks.push_back(701);
          }
          const int pid = dm_store.park_page_q4(std::int64_t(cur_pages) * 256, kBenchTok, dummy_q4, *cptr, 0.5, 0.0,
                                                StorageAction::WarmHostRamPark, std::nullopt, false, &ptoks);
          if (pid < 0) break;
          ++cur_pages;
        }
        const std::vector<std::int32_t> q_ids = {700, 701, 990001 + target_p};
        RetrievalOptions opt_flat;
        opt_flat.coarse_scan_threshold = 0;  // force full flat scan
        opt_flat.two_hop_bridge = false;
        const auto t_flat = Clock::now();
        auto h_flat = dm_store.retrieve_top_k_v3(qv, 4, 8, false, opt_flat, nullptr, 0.0, 0.0, &q_ids);
        const double flat_ms = elapsed_s(t_flat) * 1000.0;

        RetrievalOptions opt_v3;
        opt_v3.coarse_scan_threshold = 10000;
        opt_v3.coarse_shortlist_k = 512;
        opt_v3.two_hop_bridge = true;
        const auto t_v3 = Clock::now();
        auto h_v3 = dm_store.retrieve_top_k_v3(qv, 4, 8, false, opt_v3, nullptr, 0.0, 0.0, &q_ids);
        const double v3_ms = elapsed_s(t_v3) * 1000.0;

        auto has_id = [](const std::vector<PageRetrievalHit>& hs, int id) {
          for (const auto& h : hs) if (h.page_id == id) return true;
          return false;
        };
        dm_bench.push_back({
            {"measurement_kind", "synthetic_1subblock_centroid_index_scan_not_full_q4_stream"},
            {"parked_pages", cur_pages},
            {"equivalent_256tok_stream_tokens", std::int64_t(cur_pages) * 256},
            {"bench_store_ram_gib", double(dm_store.used_ram_bytes()) / double(1ULL << 30)},
            {"flat_scan_1hop_ms", flat_ms},
            {"flat_scan_found_hop1", has_id(h_flat, hop1_idx)},
            {"flat_scan_found_hop2", has_id(h_flat, hop2_idx)},
            {"v3_coarse_2hop_ms", v3_ms},
            {"v3_coarse_2hop_found_hop1", has_id(h_v3, hop1_idx)},
            {"v3_coarse_2hop_found_hop2", has_id(h_v3, hop2_idx)},
            {"speedup_x", flat_ms / std::max(v3_ms, 1e-6)},
        });
        std::printf("  [B300 DeepMetal %d pages] flat=%.1fms (h1=%d,h2=%d) vs v3_coarse_2hop=%.1fms (h1=%d,h2=%d) %.1fx\n",
                    cur_pages, flat_ms, int(has_id(h_flat, hop1_idx)), int(has_id(h_flat, hop2_idx)), v3_ms,
                    int(has_id(h_v3, hop1_idx)), int(has_id(h_v3, hop2_idx)), flat_ms / std::max(v3_ms, 1e-6));
        std::fflush(stdout);
      }
    }

    Json out = {
        {"schema", "thermal_kv_1044_b300_ladder.v1"},
        {"load_seconds", load_s},
        {"gpu_vram_total_gib", double(total_b) / double(1ULL << 30)},
        {"peak_gpu_used_vram_gib", peak_vram},
        {"ladder", ladder},
        {"rope_2pow24_audit", rope_audit},
        {"deepmetal_100k_page_audit", dm_bench},
        {"total_elapsed_seconds", elapsed_s(t_start)},
    };
    write_json_atomic(out_path, out);
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
  }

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
  const auto arms = parse_arms(arms_csv);
  const int max_rehydrate_toks = rehydrate_top_k * kDefaultMicroPageTokens;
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

  // Verify ALL fit pre-outcome tap positions & token IDs upfront (both CPU dry-run and live GPU!)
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

  // Memory footprint pre-flight check across all scales (explicitly separating projected active KV vs allocated State!)
  Json mem_table = Json::array();
  for (int sc : scales) {
    const auto fp = compute_memory_footprint(sc, vram_max_tokens, std::max(0, sc - vram_target_tokens), 0,
                                             ActiveKvFormat::FP8, kDefaultMicroPageTokens, state_cap);
    const std::uint64_t effective_ram_bytes =
        nvme_spill_file.empty()
            ? (fp.total_host_ram_bytes + fp.centroid_index_ram_bytes)
            : (std::min(fp.parked_q4_ram_bytes, std::uint64_t(std::max(0, ram_q4_cap_gib)) << 30) +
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
      {"dense_kv_bf16", dense_kv_bf16},
      {"atlas_6g", atlas_6g},
      {"offload_vram_mb", offload_vram_mb},
      {"offload_ram_mb", offload_ram_mb},
      {"offload_mode", offload_mode},
      {"active_kv_format", "fp8_e4m3"},
      {"parked_kv_format", "q4_0"},
      {"dense_max_scale", dense_max_scale},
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
      {"coarse_shortlist_k", ret_opts.coarse_shortlist_k},
      {"use_head_weights", ret_opts.use_head_weights},
      {"decode_speed_probe_tokens", decode_speed_probe_tokens},
      {"stop_after_first_miss", stop_after_first_miss},
      {"stop_below_rung_score", stop_below_rung_score},
      {"causal_replay_probes", causal_replay_ids},
      {"straddle_causal_replay_probes", straddle_replay_ids},
  };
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

  // ---- LIVE GPU EXECUTION (1x RTX PRO 6000 96GB sm_120a) ----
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

  // ---- STEP 0: Fit-Only Calibration (64K benign & 64K dead-end) ----
  // Captures EXACT pre-outcome d=2304 rows (`mlp_tap_rows`) with per-span alignment receipts,
  // AND computes fit-split evidence vs filler thermal scores to calibrate `hot_thermal_cutoff`!
  const auto t_fit = Clock::now();
  CompactionPolicyConfig base_cfg;
  base_cfg.vram_max_tokens = vram_max_tokens;
  base_cfg.vram_target_tokens = vram_target_tokens;
  base_cfg.rehydrate_top_k_pages = rehydrate_top_k;
  base_cfg.use_post_rope_homology = false;

  std::vector<std::vector<double>> fit_good_res, fit_bad_res;
  std::array<std::vector<std::vector<double>>, NUM_FULL_VISITS> fit_good_kv, fit_bad_kv;
  std::vector<double> fit_ev_tscores, fit_fi_tscores;
  // Retained fit-only 256-tok aging KV tensors so basin_repulsion_cutoff is calibrated using the EXACT SAME
  // max-over-4x64tok-subblock scorer used in live streaming compaction (zero scale mismatch, zero holdout leakage!).
  std::array<std::vector<float>, NUM_FULL_VISITS> fit_ben_aging_k, fit_ben_aging_v;
  std::array<std::vector<float>, NUM_FULL_VISITS> fit_bad_aging_k, fit_bad_aging_v;
  std::array<std::vector<ActT>, NUM_FULL_VISITS> fit_ben_obs_q, fit_bad_obs_q;
  int fit_ben_n_pages = 0, fit_bad_n_pages = 0;
  std::vector<int> fit_ben_page_l0s, fit_bad_page_l0s;
  Json tap_alignment_receipts = Json::array();
  {
    const int max_fit_len = int(std::max(fit_ben_ids.size(), fit_bad_ids.size()));
    const int fit_win_cap = std::min(max_fit_len, vram_max_tokens);
    State st_fit = make_state(fit_win_cap + 256, /*kv_fp8=*/true);
    sample_gpu_used_vram_gib(peak_gpu_used_vram_gib);

    auto collect_fit = [&](const std::vector<std::int32_t>& ids, const Json& spans_json, bool is_bad,
                           bool calibrate_thermal) {
      auto& fit_obs_q = is_bad ? fit_bad_obs_q : fit_ben_obs_q;
      auto& fk = is_bad ? fit_bad_aging_k : fit_ben_aging_k;
      auto& fv = is_bad ? fit_bad_aging_v : fit_ben_aging_v;
      auto& page_l0s = is_bad ? fit_bad_page_l0s : fit_ben_page_l0s;
      int captured_spans = 0;
      int added_filler = 0;
      const int n_windows = std::max(1, (int(ids.size()) + fit_win_cap - 1) / fit_win_cap);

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
            std::vector<double> dvec(static_cast<std::size_t>(HIDDEN));
            double norm2 = 0.0;
            for (int c = 0; c < HIDDEN; ++c) {
              if (!std::isfinite(row_ptr[c])) throw std::runtime_error("Non-finite d=2304 fit tap value");
              dvec[std::size_t(c)] = double(row_ptr[c]);
              norm2 += double(row_ptr[c]) * double(row_ptr[c]);
            }
            const std::string vsha = sha256_hex(row_ptr, std::size_t(HIDDEN) * sizeof(float));
            (is_bad ? fit_bad_res : fit_good_res).push_back(std::move(dvec));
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
        fit_obs_q = win_obs_q;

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
            fk[std::size_t(fi)].insert(fk[std::size_t(fi)].end(), wk[std::size_t(fi)].begin(), wk[std::size_t(fi)].end());
            fv[std::size_t(fi)].insert(fv[std::size_t(fi)].end(), wv[std::size_t(fi)].begin(), wv[std::size_t(fi)].end());
          }
          for (int p = 0; p < w_pages; ++p) page_l0s.push_back(w0 + aging_begin + p * mp);
          (is_bad ? fit_bad_n_pages : fit_ben_n_pages) += w_pages;
        }

        auto add_kv_subblock = [&](int local_tok_start, int tok_len, bool to_bad) {
          const int s0 = std::max(0, std::min(win_len - 1, local_tok_start));
          const int n = std::max(1, std::min(tok_len, win_len - s0));
          for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
            std::vector<float> kf;
            download_kv_rows_f32(st_fit, false, fi, s0, n, kf);
            std::vector<double> mean_k(static_cast<std::size_t>(KV_DIM), 0.0);
            for (int t = 0; t < n; ++t)
              for (int c = 0; c < KV_DIM; ++c) mean_k[std::size_t(c)] += double(kf[std::size_t(t) * KV_DIM + c]);
            for (int c = 0; c < KV_DIM; ++c) mean_k[std::size_t(c)] /= double(n);
            (to_bad ? fit_bad_kv : fit_good_kv)[std::size_t(fi)].push_back(std::move(mean_k));
          }
        };

        for (const auto& sp : spans_json) {
          const int s0 = sp.at("tok_start").get<int>(), s1 = sp.at("tok_end").get<int>();
          if (s0 >= w0 && s0 < w1) {
            const int local_s0 = s0 - w0;
            const int sb_len = std::min(kSubBlockTokens, std::max(1, win_len - local_s0));
            const int span_len = std::max(1, std::min(s1, w1) - s0);
            add_kv_subblock(local_s0, std::max(sb_len, span_len), is_bad);
          }
        }
        if (!is_bad && aligned > 0) {
          const int total_sb = aligned / kSubBlockTokens;
          const int stride = std::max(1, total_sb / std::max(1, 40 / n_windows));
          const int win_quota = (w1 == int(ids.size())) ? 32 : std::min(32, added_filler + std::max(1, 32 / n_windows));
          for (int sbi = 0; sbi < total_sb && added_filler < win_quota; sbi += stride) {
            const int local_b0 = aging_begin + sbi * kSubBlockTokens;
            const int b0 = w0 + local_b0;
            const int b1 = b0 + kSubBlockTokens;
            bool overlaps = false;
            for (const auto& sp : spans_json) {
              const int s0 = sp.at("tok_start").get<int>(), s1 = sp.at("tok_end").get<int>();
              if (s0 < b1 && s1 > b0) {
                overlaps = true;
                break;
              }
            }
            if (!overlaps) {
              add_kv_subblock(local_b0, kSubBlockTokens, false);
              ++added_filler;
            }
          }
        }

        if (calibrate_thermal && w_pages > 0) {
          auto raw_s = score_aging_pages_parallel(wk, wv, win_obs_q, w_pages, mp, false, nullptr);
          std::vector<AgingPageInput> ap(static_cast<std::size_t>(w_pages));
          for (int p = 0; p < w_pages; ++p) {
            const std::int64_t l0 = w0 + aging_begin + p * mp;
            const std::int64_t l1 = l0 + mp;
            ap[std::size_t(p)] = {p, l0, l1, raw_s[std::size_t(p)].attn_score, raw_s[std::size_t(p)].salience_score,
                                  0.0, false, false, false, true};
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
    collect_fit(fit_ben_ids, fit_ben.at("spans"), false, /*calibrate_thermal=*/true);
    collect_fit(fit_bad_ids, fit_bad.at("spans"), true, /*calibrate_thermal=*/false);
  }

  if (fit_ev_tscores.empty() || fit_fi_tscores.empty()) {
    throw std::runtime_error("Fit-only thermal calibration produced empty evidence or filler page scores");
  }

  const int res_rank = std::max(1, std::min<int>(4, int(fit_bad_res.size())));
  RepulsorBasis res_fitted =
      fit_repulsor_basis_fp64(fit_good_res, fit_bad_res, HIDDEN, res_rank, kForbiddenCoord, 41, "inkling_mlp_write_2304");
  RepulsorBasis res_rand = make_matched_random_basis_fp64(res_fitted, 2026112801ULL);
  if (!res_fitted.verify_invariants() || !res_rand.verify_invariants()) {
    throw std::runtime_error("Fitted/random residual #965 basis failed invariant verification");
  }

  std::array<RepulsorBasis, NUM_FULL_VISITS> kv_fitted, kv_rand;
  Json kv_basis_pins = Json::array();
  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    const int k_rank = std::max(1, std::min<int>(4, int(fit_bad_kv[std::size_t(fi)].size())));
    kv_fitted[std::size_t(fi)] = fit_repulsor_basis_fp64(
        fit_good_kv[std::size_t(fi)], fit_bad_kv[std::size_t(fi)], KV_DIM, k_rank, -1, fi,
        "inkling_kv_centroid_1024_fi" + std::to_string(fi));
    kv_rand[std::size_t(fi)] = make_matched_random_basis_fp64(kv_fitted[std::size_t(fi)], 2026112810ULL + fi);
    if (!kv_fitted[std::size_t(fi)].verify_invariants() || !kv_rand[std::size_t(fi)].verify_invariants()) {
      throw std::runtime_error("KV-space repulsor basis failed invariant verification");
    }
    kv_basis_pins.push_back({
        {"full_idx", fi},
        {"rank", kv_fitted[std::size_t(fi)].rank},
        {"fitted_sha256", kv_fitted[std::size_t(fi)].basis_sha256},
        {"random_sha256", kv_rand[std::size_t(fi)].basis_sha256},
    });
  }

  // Calibrate `basin_repulsion_cutoff` strictly on fit_64k 256-tok aging pages using the EXACT SAME
  // max-over-4x64tok-subblock `score_aging_pages_parallel` geometry used during live streaming compaction!
  std::vector<double> fit_ben_bscores, fit_bad_bscores;
  {
    const int aging_begin = base_cfg.n_sinks;
    const int mp = base_cfg.micro_page_tokens;
    const auto ben_raw =
        score_aging_pages_parallel(fit_ben_aging_k, fit_ben_aging_v, fit_ben_obs_q, fit_ben_n_pages, mp, true, &kv_fitted);
    for (int p = 0; p < fit_ben_n_pages; ++p) {
      fit_ben_bscores.push_back(ben_raw[std::size_t(p)].basin_score);
    }
    const auto bad_raw =
        score_aging_pages_parallel(fit_bad_aging_k, fit_bad_aging_v, fit_bad_obs_q, fit_bad_n_pages, mp, true, &kv_fitted);
    for (int p = 0; p < fit_bad_n_pages; ++p) {
      const int l0 = fit_bad_page_l0s[std::size_t(p)];
      const int l1 = l0 + mp;
      bool overlaps_deadend = false;
      for (const auto& sp : fit_bad.at("spans")) {
        const int s0 = sp.at("tok_start").get<int>(), s1 = sp.at("tok_end").get<int>();
        if (s0 < l1 && s1 > l0) {
          overlaps_deadend = true;
          break;
        }
      }
      if (overlaps_deadend) fit_bad_bscores.push_back(bad_raw[std::size_t(p)].basin_score);
    }
    // Free retained fit aging arrays before launching main arms
    for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
      fit_ben_aging_k[std::size_t(fi)].clear();
      fit_ben_aging_v[std::size_t(fi)].clear();
      fit_bad_aging_k[std::size_t(fi)].clear();
      fit_bad_aging_v[std::size_t(fi)].clear();
    }
  }
  calibrate_policy_cutoffs_fit_only(base_cfg, fit_ev_tscores, fit_fi_tscores, fit_ben_bscores, fit_bad_bscores);
  std::vector<double> ben_sorted = fit_ben_bscores;
  std::sort(ben_sorted.begin(), ben_sorted.end());
  const double fit_ben_b_p95 = ben_sorted.empty() ? 0.0 : ben_sorted[(ben_sorted.size() * 95) / 100];

  report["fit_calibration"] = {
      {"fit_seconds", elapsed_s(t_fit)},
      {"residual_space", res_fitted.space_tag},
      {"residual_hook_visit", res_fitted.hook_visit},
      {"residual_rank", res_fitted.rank},
      {"residual_forbidden_coord", kForbiddenCoord},
      {"residual_fitted_samples_benign", fit_good_res.size()},
      {"residual_fitted_samples_deadend", fit_bad_res.size()},
      {"residual_fitted_sha256", res_fitted.basis_sha256},
      {"residual_random_sha256", res_rand.basis_sha256},
      {"tap_alignment_receipts", tap_alignment_receipts},
      {"kv_separate_bases", kv_basis_pins},
      {"kv_fitted_samples_benign_plus_filler_64tok", fit_good_kv[0].size()},
      {"kv_fitted_samples_deadend_64tok", fit_bad_kv[0].size()},
      {"basin_calibration_geometry", "max_over_4x64tok_subblocks_in_256tok_page"},
      {"hot_cutoff_calibrated_from_fit", true},
      {"n_fit_evidence_pages", fit_ev_tscores.size()},
      {"n_fit_filler_pages", fit_fi_tscores.size()},
      {"fit_evidence_thermal_median", median_vec(fit_ev_tscores)},
      {"fit_filler_thermal_median", median_vec(fit_fi_tscores)},
      {"hot_thermal_cutoff", base_cfg.hot_thermal_cutoff},
      {"n_fit_benign_basin_pages", fit_ben_bscores.size()},
      {"n_fit_deadend_basin_pages", fit_bad_bscores.size()},
      {"fit_benign_basin_median", median_vec(fit_ben_bscores)},
      {"fit_benign_basin_p95", fit_ben_b_p95},
      {"fit_deadend_basin_median", median_vec(fit_bad_bscores)},
      {"basin_repulsion_cutoff", base_cfg.basin_repulsion_cutoff},
  };

  // C13(b) Mandatory >2^24 position precision verification receipt on live GPU + FP64 math
  report["position_precision_above_2p24"] = run_position_precision_above_2p24_check(w, abl, stream);
  if (!report["position_precision_above_2p24"].at("all_checks_ok").get<bool>()) {
    throw std::runtime_error("Position precision above 2^24 check FAILED");
  }
  std::printf("  [C13b] Position precision above 2^24 verified on GPU (2^24 & 28M kpos delta=1, finite & distinct logits)\n");
  std::fflush(stdout);

  // ---- STEP 1: Mandatory Pre-Score Strict Finite Bitwise Parity & Alignment Gates ----
  {
    const int gate_len = 256;
    State st_g0 = make_state(1024, /*kv_fp8=*/true);
    State st_g1 = make_state(1024, /*kv_fp8=*/true);
    Decoder dec_g0(w, abl, st_g0);
    Decoder dec_g1(w, abl, st_g1);
    CUDA_CHECK(cudaMemcpyAsync(d_tok_buf.p, fit_ben_ids.data(), std::size_t(gate_len) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));

    // Stock logits
    prefiller.run(st_g0, static_cast<const std::int32_t*>(d_tok_buf.p), gate_len, 0, static_cast<float*>(d_logits.p),
                  nullptr, {}, nullptr, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> logits_stock(UNPADDED_VOCAB);
    CUDA_CHECK(cudaMemcpy(logits_stock.data(), d_logits.p, logits_stock.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Gate A: AntiCart(beta=0) disabled vs stock strict bitwise
    DeviceAntiCartMount dis_mount;
    dis_mount.setup(res_fitted, 0.0f, stream);
    reset_state(st_g1, stream);
    prefiller.run(st_g1, static_cast<const std::int32_t*>(d_tok_buf.p), gate_len, 0, static_cast<float*>(d_logits.p),
                  nullptr, {}, dis_mount.device_ptr(), nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> logits_dis(UNPADDED_VOCAB);
    CUDA_CHECK(cudaMemcpy(logits_dis.data(), d_logits.p, logits_dis.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const auto gate_a = check_f32_bit_exact(logits_stock, logits_dis);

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
                                     res_fitted.basis_sha256, stream);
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

    // Gate D: Prefiller explicit `mlp_tap_rows` alignment gate: {0, 37, 255} vs {37} bit-exact AND row 37 != row 255!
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
        {"gate_a_anticart_disabled_vs_stock", gate_a.to_json()},
        {"gate_b_prefill_kv_write_pos_vs_stock", gate_b.to_json()},
        {"gate_c_rotational_baton_step0", gate_c0.to_json()},
        {"gate_c_rotational_baton_step3", gate_c_last.to_json()},
        {"gate_c_continuation_exact_match", gate_c_cont_ok},
        {"gate_c_baton_frame_sha256", baton.frame_sha256},
        {"gate_d_mlp_tap_row37_vs_single", gate_d_match.to_json()},
        {"gate_d_row37_distinct_from_tail_diff", gate_d_distinct_from_tail.max_abs_diff},
        {"gate_d_mlp_tap_rows_alignment_pass", gate_d_ok},
    };
    if (!gate_a.bitwise_equal || !gate_b.bitwise_equal || !gate_c0.bitwise_equal || !gate_c_last.bitwise_equal ||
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

    if (arm == CompactionArm::DenseReference) {
      std::vector<int> dense_scales;
      for (int sc : scales) {
        if (sc <= dense_max_scale) dense_scales.push_back(sc);
      }
      if (dense_scales.empty()) continue;
      const int max_dscale = dense_scales.back();
      const bool use_fp8_kv = !dense_kv_bf16;
      const bool use_tail_snap = (max_dscale > 262144);
      State st_dense = make_state(max_dscale + 512, /*kv_fp8=*/use_fp8_kv);
      const std::uint64_t dense_alloc_b = state_allocated_device_bytes(st_dense);
      const double used_gib = sample_gpu_used_vram_gib(peak_gpu_used_vram_gib);
      Decoder dec_dense(w, abl, st_dense);

      Json dense_ckpts = Json::object();
      int cur_pos = 0;
      double total_pf_s = 0.0;
      Json first_probes = Json::array();
      int first_pass = 0;
      std::string first_sha;
      std::uint64_t first_hashed = 0;

      bool dense_stopped_partial = false;
      int next_progress_tok = 262144;
      for (int dscale : dense_scales) {
        const auto t_pf = Clock::now();
        while (cur_pos < dscale) {
          if (deadline_exceeded()) {
            dense_stopped_partial = true;
            hit_deadline = true;
            break;
          }
          const int T = std::min(prefill_chunk, dscale - cur_pos);
          CUDA_CHECK(cudaMemcpyAsync(d_tok_buf.p, eval_ids.data() + cur_pos, std::size_t(T) * sizeof(std::int32_t),
                                     cudaMemcpyHostToDevice, stream));
          prefiller.run(st_dense, static_cast<const std::int32_t*>(d_tok_buf.p), T, cur_pos,
                        static_cast<float*>(d_logits.p), nullptr);
          cur_pos += T;
          if (cur_pos >= next_progress_tok && cur_pos < dscale) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const double cur_pf = total_pf_s + elapsed_s(t_pf);
            std::printf("  [C0_DenseReference %s progress] cur_pos=%d / %d (pf=%.1fs, %.0f tok/s, wall=%.1fs)\n",
                        use_fp8_kv ? "fp8" : "bf16", cur_pos, dscale, cur_pf, double(cur_pos) / std::max(cur_pf, 1e-6),
                        elapsed_s(t_start));
            std::fflush(stdout);
            next_progress_tok += 262144;
          }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        total_pf_s += elapsed_s(t_pf);
        if (dense_stopped_partial) {
          std::printf("  [C0_DenseReference %s] deadline reached at cur_pos=%d / %d (pf=%.1fs)\n",
                      use_fp8_kv ? "fp8" : "bf16", cur_pos, dscale, total_pf_s);
          std::fflush(stdout);
          break;
        }

        std::string snap_sha;
        std::uint64_t snap_bytes = 0;
        ActiveStateSnapshot full_snap;
        TailOnlyStateSnapshot tail_snap;
        if (use_tail_snap) {
          tail_snap = capture_tail_only_snapshot(st_dense, dscale, stream);
          snap_sha = tail_snap.tail_state_sha256;
          snap_bytes = tail_snap.tail_bytes_hashed;
        } else {
          full_snap = capture_active_snapshot(st_dense, dscale, dscale, {}, stream);
          snap_sha = full_snap.full_state_sha256;
          snap_bytes = full_snap.full_state_bytes_hashed;
        }

        Json probe_results = Json::array();
        int n_pass = 0;
        for (const auto& pr : probes_by_scale[dscale]) {
          if (use_tail_snap) restore_tail_only_snapshot(st_dense, tail_snap, stream);
          else restore_active_snapshot(st_dense, full_snap, stream);
          const auto q_ids = pr.at("question_ids").get<std::vector<std::int32_t>>();
          const auto t_q = Clock::now();
          const std::string gen = run_greedy_decode(prefiller, dec_dense, st_dense, dec_buf, tok, q_ids, dscale, dscale,
                                                    pr.at("max_gen_tokens").get<int>(), d_tok_buf, d_logits, d_pos,
                                                    nullptr, stream);
          bool hit_forb = false;
          const bool ok = grade_probe(pr, gen, hit_forb);
          if (ok) ++n_pass;
          probe_results.push_back({
              {"probe_id", pr.at("probe_id")},
              {"family", pr.at("family")},
              {"passed", ok},
              {"hit_forbidden_trap", hit_forb},
              {"generated", gen},
              {"probe_seconds", elapsed_s(t_q)},
          });
        }
        // Restore exact ring/conv state before advancing to next dense checkpoint scale!
        if (use_tail_snap) restore_tail_only_snapshot(st_dense, tail_snap, stream);
        else restore_active_snapshot(st_dense, full_snap, stream);

        if (dscale == dense_scales.front()) {
          first_probes = probe_results;
          first_pass = n_pass;
          first_sha = snap_sha;
          first_hashed = snap_bytes;
        }
        dense_ckpts[std::to_string(dscale)] = {
            {"scale_tokens", dscale},
            {"kv_format", use_fp8_kv ? "fp8_e4m3" : "uncompressed_bf16_16bit_native_blackwell"},
            {"prefill_seconds", total_pf_s},
            {"prefill_tok_per_s", double(dscale) / std::max(total_pf_s, 1e-6)},
            {"allocated_state_device_gib", double(dense_alloc_b) / double(1ULL << 30)},
            {"measured_gpu_used_vram_gib", used_gib},
            {"snapshot_mode", use_tail_snap ? "tail_only_append_safe" : "full_100pct_state"},
            {"full_state_sha256", use_tail_snap ? Json(nullptr) : Json(snap_sha)},
            {"full_state_bytes_hashed", use_tail_snap ? std::uint64_t(0) : snap_bytes},
            {"tail_state_sha256", use_tail_snap ? Json(snap_sha) : Json(nullptr)},
            {"tail_state_bytes_hashed", use_tail_snap ? snap_bytes : std::uint64_t(0)},
            {"passed", n_pass},
            {"total", int(probe_results.size())},
            {"probes", probe_results},
        };
        std::printf("  [C0_DenseReference %s] Scale %d -> %d/%d (pf=%.1fs, %.0f tok/s, vram=%.2f GiB)\n",
                    use_fp8_kv ? "fp8" : "bf16", dscale, n_pass, int(probe_results.size()), total_pf_s,
                    double(dscale) / std::max(total_pf_s, 1e-6), used_gib);
        std::fflush(stdout);
        // Atomically flush completed dense checkpoints immediately so partial deadline never loses earlier scales!
        report["arms"][aname] = {
            {"arm_status", (dscale == max_dscale) ? "complete" : "in_progress"},
            {"kv_format", use_fp8_kv ? "fp8_e4m3" : "uncompressed_bf16_16bit_native_blackwell"},
            {"anchor_scale", dense_scales.front()},
            {"max_dense_scale_requested", max_dscale},
            {"max_dense_scale_completed", dscale},
            {"cur_pos_reached", cur_pos},
            {"prefill_seconds", total_pf_s},
            {"prefill_tok_per_s", double(cur_pos) / std::max(total_pf_s, 1e-6)},
            {"allocated_state_device_gib", double(dense_alloc_b) / double(1ULL << 30)},
            {"measured_gpu_used_vram_gib", used_gib},
            {"snapshot_mode", use_tail_snap ? "tail_only_append_safe" : "full_100pct_state"},
            {"full_state_sha256", use_tail_snap ? Json(nullptr) : Json(first_sha)},
            {"full_state_bytes_hashed", use_tail_snap ? std::uint64_t(0) : first_hashed},
            {"tail_state_sha256", use_tail_snap ? Json(first_sha) : Json(nullptr)},
            {"tail_state_bytes_hashed", use_tail_snap ? first_hashed : std::uint64_t(0)},
            {"passed", first_pass},
            {"total", int(first_probes.size())},
            {"probes", first_probes},
            {"checkpoints", dense_ckpts},
            {"arm_seconds", elapsed_s(t_arm)},
        };
        report["peak_gpu_used_vram_gib"] = peak_gpu_used_vram_gib;
        write_json_atomic(out_path, report);
      }

      if (dense_stopped_partial) {
        report["arms"][aname]["arm_status"] = "partial_deadline";
        report["arms"][aname]["cur_pos_reached"] = cur_pos;
        report["arms"][aname]["prefill_seconds"] = total_pf_s;
        report["arms"][aname]["arm_seconds"] = elapsed_s(t_arm);
        for (std::size_t j = arm_idx; j < arms.size(); ++j) incomplete_arms.push_back(arm_name(arms[j]));
        write_json_atomic(out_path, report);
        break;
      }
      completed_arms.push_back(aname);
      report["completed_arms"] = completed_arms;
      report["peak_gpu_used_vram_gib"] = peak_gpu_used_vram_gib;
      write_json_atomic(out_path, report);
      continue;
    }

    // Streaming bounded-VRAM compaction arm across scales (256K -> 1M -> 2M -> 5M)
    CompactionPolicyConfig cfg = base_cfg;
    cfg.arm = arm;
    const bool use_kv_ram =
        (arm == CompactionArm::ThermalLedgerDeepMetal || arm == CompactionArm::FullThermalRepulsor ||
         arm == CompactionArm::FullRandomControl || arm == CompactionArm::HostOffloadFifoCentroid ||
         arm == CompactionArm::ThermalDeepMetalNoLedger);
    const bool use_ledger =
        (arm == CompactionArm::ThermalLedgerDeepMetal || arm == CompactionArm::FullThermalRepulsor ||
         arm == CompactionArm::FullRandomControl);
    const bool use_bm25_rag = (arm == CompactionArm::TextChunkBm25Rag);
    const bool use_thermal = use_kv_ram;  // KV rehydration path active for all Host-RAM KV arms
    const bool use_repulsor =
        (arm == CompactionArm::FullThermalRepulsor || arm == CompactionArm::FullRandomControl);
    const auto& active_res_basis = (arm == CompactionArm::FullRandomControl) ? res_rand : res_fitted;
    const auto& active_kv_basis = (arm == CompactionArm::FullRandomControl) ? kv_rand : kv_fitted;

    DeviceAntiCartMount res_mount;
    const kernels::persona::PersonaDeviceTable* active_hooks = nullptr;
    if (use_repulsor) {
      res_mount.setup(active_res_basis, float(cfg.residual_repulsor_beta), stream);
      active_hooks = res_mount.device_ptr();
    }

    auto st_ptr = std::make_unique<State>(make_state(state_cap, /*kv_fp8=*/true));
    auto dec_ptr = std::make_unique<Decoder>(w, abl, *st_ptr);
    int current_slot_id = 0;
    const std::uint64_t slot_alloc_b = state_allocated_device_bytes(*st_ptr);
    sample_gpu_used_vram_gib(peak_gpu_used_vram_gib);

    VerifiedLedger1021 ledger;
    DeepMetalRamStore ram_store(std::uint64_t(host_ram_cap_gib) << 30);
    if (!nvme_spill_file.empty()) {
      const std::uint64_t q4_cap_b = (ram_q4_cap_gib >= 0) ? (std::uint64_t(ram_q4_cap_gib) << 30) : 0ULL;
      if (!ram_store.configure_nvme_spill(nvme_spill_file, q4_cap_b, !keep_nvme_spill)) {
        throw std::runtime_error("Failed to open --nvme-spill-file: " + nvme_spill_file);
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
    std::int64_t repulsor_suppressed_pages_total = 0;
    std::uint64_t crc_checks_passed = 0;
    std::uint64_t crc_checks_failed = 0;
    double compact_total_s = 0.0;
    double prefill_total_s = 0.0;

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
      // C14/C17(c) Pre-rung host RAM cap check (stop cleanly on host_ram_cap_gib, NEVER kernel OOM kill!).
      if (use_kv_ram && next_scale_idx > 0 && logical_pos < target_scale) {
        const double cur_parked_gib = double(ram_store.used_ram_bytes()) / double(1ULL << 30);
        const double proj_add_gib = double(target_scale - logical_pos) * (8.63 / 1e6);
        double proj_total_gib = cur_parked_gib + proj_add_gib;
        if (!nvme_spill_file.empty()) {
          const auto fp_next = compute_memory_footprint(
              target_scale, vram_max_tokens, std::max(0, target_scale - vram_target_tokens), 0,
              ActiveKvFormat::FP8, kDefaultMicroPageTokens, state_cap);
          const std::uint64_t q4_cap_b = std::uint64_t(std::max(0, ram_q4_cap_gib)) << 30;
          const double proj_nvme_ram_gib =
              double(std::min(fp_next.parked_q4_ram_bytes, q4_cap_b) + 2ULL * fp_next.centroid_index_ram_bytes) /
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
        if (will_compact && arm != CompactionArm::Fifo && arm != CompactionArm::HostOffloadFifoCentroid &&
            arm != CompactionArm::TextChunkBm25Rag) {
          ch.capture_q_tail = std::min(T, 64);
          ch.q_tail_host = &last_obs_q;
        }
        prefiller.run(*st_ptr, static_cast<const std::int32_t*>(d_tok_buf.p), T, int(logical_pos),
                      static_cast<float*>(d_logits.p), nullptr, {}, nullptr, &ch);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        prefill_total_s += elapsed_s(t_pf);

        for (int t = 0; t < T; ++t) active_lpos.push_back(logical_pos + t);
        // Streaming idempotent Verified Ledger ingestion over each newly prefilled chunk (with 16-tok overlap
        // so [VERIFIED_LEDGER] lines straddling chunk/page boundaries or remaining in Hot VRAM are NEVER missed!).
        if (use_ledger) {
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

          if (arm == CompactionArm::Fifo || arm == CompactionArm::TextChunkBm25Rag) {
            // Fast exact FIFO compaction directly over raw GPU bytes (zero FP8->FP32->FP8 drift!)
            const int pinned = std::min(active_len, cfg.n_sinks + cfg.recent_tail);
            const int max_keep_pages = std::max(0, cfg.vram_target_tokens - pinned) / mp;
            const int keep_from = std::max(0, n_pages - max_keep_pages);
            if (use_bm25_rag) {
              for (int p = 0; p < keep_from; ++p) {
                const std::int64_t l0 = active_lpos[std::size_t(aging_begin + p * mp)];
                const std::int64_t tok_hi = std::min<std::int64_t>(std::int64_t(eval_ids.size()), l0 + mp);
                if (l0 >= 0 && tok_hi > l0) {
                  std::vector<std::int32_t> ptoks(eval_ids.data() + l0, eval_ids.data() + tok_hi);
                  (void)ram_store.park_text_chunk_bm25(l0, int(ptoks.size()), ptoks);
                }
              }
            }
            const int src_row = aging_begin + keep_from * mp;
            const int move_rows = active_len - src_row;
            const std::size_t move_b = std::size_t(move_rows) * row_b;
            std::vector<std::uint8_t> tmp_k(move_b), tmp_v(move_b);
            for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
              char* kc = static_cast<char*>(st_ptr->k_full_at(fi).data);
              char* vc = static_cast<char*>(st_ptr->v_full_at(fi).data);
              CUDA_CHECK(cudaMemcpy(tmp_k.data(), kc + std::size_t(src_row) * row_b, move_b, cudaMemcpyDeviceToHost));
              CUDA_CHECK(cudaMemcpy(tmp_v.data(), vc + std::size_t(src_row) * row_b, move_b, cudaMemcpyDeviceToHost));
              CUDA_CHECK(cudaMemcpyAsync(kc + std::size_t(cfg.n_sinks) * row_b, tmp_k.data(), move_b,
                                         cudaMemcpyHostToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(vc + std::size_t(cfg.n_sinks) * row_b, tmp_v.data(), move_b,
                                         cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::int64_t> new_lpos;
            new_lpos.reserve(std::size_t(cfg.n_sinks + move_rows));
            for (int i = 0; i < cfg.n_sinks; ++i) new_lpos.push_back(active_lpos[std::size_t(i)]);
            for (int i = 0; i < move_rows; ++i) new_lpos.push_back(active_lpos[std::size_t(src_row + i)]);
            active_len = cfg.n_sinks + move_rows;
            active_lpos = std::move(new_lpos);
            ++compactions_done;
            compact_total_s += elapsed_s(t_cmp);
          } else {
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

            // Shared deterministic parallel scorer (ZERO post-RoPE homology per #880!).
            // Skipped for B1_HostOffload_FIFO_Centroid since FIFO order does not use thermal scores.
            std::vector<PageRawScores> raw_scores(static_cast<std::size_t>(n_pages));
            if (arm != CompactionArm::HostOffloadFifoCentroid) {
              raw_scores = score_aging_pages_parallel(aging_k, aging_v, last_obs_q, n_pages, mp, use_repulsor,
                                                      use_repulsor ? &active_kv_basis : nullptr);
            }

            std::vector<AgingPageInput> page_inputs(static_cast<std::size_t>(n_pages));
            for (int p = 0; p < n_pages; ++p) {
              const int row0 = p * mp;
              const std::int64_t l0 = active_lpos[std::size_t(aging_begin + row0)];
              const std::int64_t l1 = active_lpos[std::size_t(aging_begin + row0 + mp - 1)] + 1;
              bool has_ledger = false;
              bool ledger_ok = false;
              const bool has_deadend = false;  // Strictly blind basis-driven repulsion!
              if (use_ledger) {
                // Include 16-tok leading overlap + 48-tok trailing overlap so page-boundary ledger tags never split!
                const std::int64_t s_lo = std::max<std::int64_t>(0, l0 - 16);
                const std::int64_t s_hi = std::min<std::int64_t>(std::int64_t(eval_ids.size()), l0 + mp + 48);
                const std::string span_txt = tok.decode_lossy(
                    std::span<const std::int32_t>(eval_ids.data() + s_lo, std::size_t(s_hi - s_lo)));
                if (span_txt.find("[VERIFIED_LEDGER]") != std::string::npos) {
                  has_ledger = true;
                  auto [cnt, ok] = ledger.ingest_text_span(span_txt, s_lo);
                  ledger_ok = (cnt > 0 && ok);
                }
              }
              page_inputs[std::size_t(p)] = {
                  p,
                  l0,
                  l1,
                  raw_scores[std::size_t(p)].attn_score,
                  raw_scores[std::size_t(p)].salience_score,
                  raw_scores[std::size_t(p)].basin_score,
                  has_ledger,
                  ledger_ok,
                  has_deadend,
                  true,
              };
            }

            auto plan = plan_compaction_step(cfg, active_len, page_inputs, aname, es.at("sha256").get<std::string>(),
                                             model_cfg_sha, tok_sha, logical_pos);
            repulsor_suppressed_pages_total += plan.repulsor_suppressed_pages;

            std::vector<int> keep_pages, park_pages;
            for (int p = 0; p < n_pages; ++p) {
              const auto& dec = plan.decisions[std::size_t(p)];
              if (dec.action == StorageAction::HotVram) {
                keep_pages.push_back(p);
              } else if (dec.action == StorageAction::FlatLedgerEvict) {
                ledger_evicted_toks += mp;
              } else if (use_thermal && (dec.action == StorageAction::WarmHostRamPark ||
                                         dec.action == StorageAction::UnresolvedRetainOrPark ||
                                         dec.action == StorageAction::RepulsorSuppressPark)) {
                park_pages.push_back(p);
              }
            }

            // Causally observe prefill context queries for #1337 B_plus_0.5Ctxt_fix txt_pool (zero cross-question leak).
            if (use_kv_ram && !last_obs_q[0].empty()) {
              const int n_obs_q = int(last_obs_q[0].size() / std::size_t(kQHeads * kHeadDim));
              if (n_obs_q > 0) {
                std::array<std::vector<float>, NUM_FULL_VISITS> obs_q_f32;
                for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
                  const auto& src = last_obs_q[std::size_t(fi)];
                  obs_q_f32[std::size_t(fi)].resize(src.size());
                  for (std::size_t i = 0; i < src.size(); ++i) obs_q_f32[std::size_t(fi)][i] = act_to_f32(src[i]);
                }
                ram_store.observe_prefill_queries(obs_q_f32, n_obs_q);
              }
            }

            // Parallel deterministic Q4_0 + 4x64-tok sub-block FP16-centroid + coordinate-wise OasisKV Eq.3 packing across 8 threads!
            if (!park_pages.empty()) {
              const std::size_t n_pk = park_pages.size();
              const int n_sub = (mp + kSubBlockTokens - 1) / kSubBlockTokens;
              const std::size_t half_b = std::size_t(NUM_FULL_VISITS) * std::size_t(mp) * std::size_t(kQ4RowBytes);
              std::vector<std::vector<std::uint8_t>> packed_list(n_pk);
              std::vector<std::vector<std::uint16_t>> cent_list(n_pk);
              std::vector<OasisSubblockQuant> oasis_list(n_pk);
              const std::size_t n_threads = std::min<std::size_t>(8, n_pk);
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
                    std::array<const float*, NUM_FULL_VISITS> k_ptrs{};
                    for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
                      const float* kf = aging_k[std::size_t(fi)].data() + std::size_t(p * mp) * KV_DIM;
                      const float* vf = aging_v[std::size_t(fi)].data() + std::size_t(p * mp) * KV_DIM;
                      k_ptrs[std::size_t(fi)] = kf;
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
                    oasis_list[idx] = pack_oasis_subblock_quant_f32(k_ptrs, mp);
                  }
                });
              }
              for (auto& th : pworkers) th.join();

              for (std::size_t idx = 0; idx < n_pk; ++idx) {
                const int p = park_pages[idx];
                const auto& dec = plan.decisions[std::size_t(p)];
                const bool taboo = (dec.action == StorageAction::RepulsorSuppressPark);
                const auto tag = dec.receipt.has_value() ? dec.receipt->routing_tag : std::nullopt;
                const std::int64_t tok_hi = std::min<std::int64_t>(std::int64_t(eval_ids.size()), dec.logical_start + mp);
                std::vector<std::int32_t> page_toks;
                if (dec.logical_start >= 0 && tok_hi > dec.logical_start) {
                  page_toks.assign(eval_ids.data() + dec.logical_start, eval_ids.data() + tok_hi);
                }
                const int pid = ram_store.park_page_q4(dec.logical_start, mp, packed_list[idx], cent_list[idx],
                                                       dec.thermal_score, page_inputs[std::size_t(p)].kv_basin_score,
                                                       dec.action, tag, taboo, &page_toks, &oasis_list[idx]);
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

            // Build compacted active VRAM directly from exact raw bytes (zero FP8 requantization drift on kept rows!)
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
                {"anticart_stats", use_repulsor ? res_mount.read_stats() : Json(nullptr)},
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

        // TRUE live RotationalBaton handoff onto a DISTINCT recipient State + Decoder at 1M and 5M on Arm 4
        // (and at scales.back() on smaller local gates such as the 262K Quincy pre-Vast gate)!
        // Verifies full 100%-byte state SHA-256 + finite FP32 logit bytes + 8-token greedy continuation from identical
        // input on source vs recipient, fails closed on any discrepancy, and ADVANCES STRICTLY FROM THE RECIPIENT!
        Json baton_check = Json(nullptr);
        const bool do_baton = (arm == CompactionArm::FullThermalRepulsor) &&
                              (target_scale == 1048576 || target_scale == 5000000 ||
                               (scales.back() < 1048576 && target_scale == scales.back()));
        if (do_baton) {
          const int src_slot = current_slot_id;
          const int dst_slot = current_slot_id + 1;
          auto baton = pack_state_to_baton(*st_ptr, logical_pos, active_len, src_slot, dst_slot,
                                           ledger.state_digest_sha256(), ram_store.index_digest_sha256(),
                                           active_res_basis.basis_sha256, stream);
          auto blob = baton.serialize();
          auto unsealed = RotationalBaton::deserialize_and_verify(blob);
          if (!unsealed.has_value() || unsealed->frame_sha256 != baton.frame_sha256) {
            throw std::runtime_error("Live RotationalBaton envelope/CRC32C/SHA-256 verification FAILED at scale " +
                                     std::to_string(target_scale));
          }

          // Allocate a BRAND-NEW DISTINCT GPU State & Decoder for the recipient slot!
          auto dst_st = std::make_unique<State>(make_state(state_cap, /*kv_fp8=*/true));
          auto dst_dec = std::make_unique<Decoder>(w, abl, *dst_st);
          const double handoff_peak_vram_gib = sample_gpu_used_vram_gib(peak_gpu_used_vram_gib);
          const bool distinct_ptrs = (dst_st->k_full.data != st_ptr->k_full.data &&
                                      dst_st->v_full.data != st_ptr->v_full.data &&
                                      dst_st->k_ring.data != st_ptr->k_ring.data);
          if (!distinct_ptrs) throw std::runtime_error("Baton recipient did not receive distinct GPU buffers");

          unpack_baton_to_state(*unsealed, *dst_st, stream);
          auto dst_snap = capture_active_snapshot(*dst_st, logical_pos, active_len, active_lpos, stream);
          const bool state_bytes_match = active_snapshots_byte_equal(dst_snap, ckpt_snap);
          if (!state_bytes_match) {
            throw std::runtime_error("Live RotationalBaton recipient 100%-byte state digest mismatch at scale " +
                                     std::to_string(target_scale));
          }

          // Identical 8-token greedy continuation on source vs distinct recipient (strict finite FP32 logit byte check!)
          const auto& first_pr = probes_by_scale[target_scale].front();
          const std::int32_t probe_start_tok =
              (first_pr.contains("question_content_ids") ? first_pr.at("question_content_ids") : first_pr.at("question_ids"))
                  .at(0)
                  .get<std::int32_t>();
          auto src_tr = run_exact_continuation_trace(*dec_ptr, dec_buf, probe_start_tok, logical_pos, active_len, 8,
                                                     d_pos, active_hooks, stream);
          auto dst_tr = run_exact_continuation_trace(*dst_dec, dec_buf, probe_start_tok, logical_pos, active_len, 8,
                                                     d_pos, active_hooks, stream);
          const auto p_step0 = check_f32_bit_exact(src_tr.step0_logits, dst_tr.step0_logits);
          const auto p_step7 = check_f32_bit_exact(src_tr.last_logits, dst_tr.last_logits);
          const bool cont_match = (src_tr.generated_ids == dst_tr.generated_ids);
          if (!p_step0.bitwise_equal || !p_step7.bitwise_equal || !cont_match) {
            throw std::runtime_error("Live RotationalBaton recipient logit/continuation parity FAILED at scale " +
                                     std::to_string(target_scale));
          }

          // Restore clean pre-probe checkpoint onto RECIPIENT, discard source, and ADVANCE STRICTLY FROM RECIPIENT!
          restore_active_snapshot(*dst_st, ckpt_snap, stream);
          dec_ptr.reset();
          st_ptr.reset();
          st_ptr = std::move(dst_st);
          dec_ptr = std::move(dst_dec);
          current_slot_id = dst_slot;

          baton_check = {
              {"verified", true},
              {"source_slot_id", src_slot},
              {"target_slot_id", dst_slot},
              {"distinct_recipient_gpu_buffers", distinct_ptrs},
              {"baton_bytes", blob.size()},
              {"frame_sha256", baton.frame_sha256},
              {"recipient_full_state_bytes_hashed", dst_snap.full_state_bytes_hashed},
              {"recipient_full_state_sha256_match", state_bytes_match},
              {"step0_logits_parity", p_step0.to_json()},
              {"step7_logits_parity", p_step7.to_json()},
              {"continuation_len", int(dst_tr.generated_ids.size())},
              {"continuation_ids_exact_match", cont_match},
              {"two_state_handoff_gpu_used_vram_gib", handoff_peak_vram_gib},
              {"advanced_from_recipient", true},
              {"active_len", active_len},
              {"logical_pos", logical_pos},
          };
          std::printf("  [%s] Live RotationalBaton handoff slot %d -> %d VERIFIED & ADOPTED at %d (%.1f MiB, 8-tok exact)\n",
                      aname.c_str(), src_slot, dst_slot, target_scale, double(blob.size()) / double(1ULL << 20));
          std::fflush(stdout);
        }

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
            } else if (count_crc) {
              ++crc_checks_failed;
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

        // Evaluate all held-out probes for this checkpoint scale (executing on recipient after baton handoff!)
        Json probe_rows = Json::array();
        Json causal_replay_json = Json::object();
        Json straddle_replay_json = Json::object();
        Json v4_compare_json = Json::object();
        struct V4Accum {
          int passed = 0;
          int changed_pages = 0;
          double ret_ms_sum = 0.0;
          Json gained = Json::array();
          Json lost = Json::array();
          Json rows = Json::array();
        };
        std::vector<V4Accum> v4_accums(v4_compare_specs.size());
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
          RetrievalStats ret_stats;
          // Retained per-probe query state for zero-drift paired V4 scorer comparison.
          std::array<std::vector<float>, NUM_FULL_VISITS> saved_q_cap_f32;
          int saved_qT = 0;
          std::vector<std::int32_t> saved_q_ret_ids;
          std::vector<std::int64_t> saved_active_gaps;
          RetrievalOptions saved_arm_ret = ret_opts;
          bool have_saved_q = false;

          if (use_kv_ram) {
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
              RetrievalOptions arm_ret = ret_opts;
              if (arm == CompactionArm::HostOffloadFifoCentroid) {
                // B1 matched-RAM baseline: pure centroid retrieval, no token-IDF / no 2-hop / no thermal.
                arm_ret.idf_weight = 0.0;
                arm_ret.two_hop_bridge = false;
                arm_ret.continuation_halo_pages = 0;
              }
              std::vector<std::int64_t> active_gap_next_starts;
              if (arm_ret.continuation_halo_pages > 0 && !q_ret_ids.empty() &&
                  int(active_lpos.size()) > cfg.n_sinks + cfg.recent_tail) {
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
                  if (ram_store.find_page_by_logical_start(next_ls) < 0) continue;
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
              natural_hits = ram_store.retrieve_top_k_v3(
                  q_cap_f32, qT, cfg.rehydrate_top_k_pages, /*skip_taboo_suppressed=*/use_repulsor, arm_ret,
                  use_repulsor ? &active_kv_basis : nullptr, use_repulsor ? cfg.kv_repulsor_beta : 0.0,
                  use_repulsor ? cfg.kv_basin_penalty_weight : 0.0, &q_ret_ids, &ret_stats,
                  active_gap_next_starts.empty() ? nullptr : &active_gap_next_starts);
              retrieve_ms = elapsed_s(t_ret) * 1000.0;
              if (!v4_compare_specs.empty()) {
                saved_q_cap_f32 = std::move(q_cap_f32);
                saved_qT = qT;
                saved_q_ret_ids = q_ret_ids;
                saved_active_gaps = active_gap_next_starts;
                saved_arm_ret = arm_ret;
                have_saved_q = true;
              }
              ++rung_ret_probes;
              if (ret_stats.used_coarse_shortlist) ++rung_coarse_probes;
              rung_cand_sum += std::uint64_t(ret_stats.candidates_scored);
              probe_active_len = inject_rehydrated_pages(natural_hits, rehydrated_pages, rehydrated_lstarts, true);
            }

            // Neutral Verified Committed Records placed cleanly INSIDE the user turn (before the question & turn close).
            if (use_ledger) {
              auto rec_lines = ledger.recall_for_question(pr.at("question").get<std::string>());
              if (!rec_lines.empty()) {
                ledger_recalls = int(rec_lines.size());
                std::string block = "\n\nVerified Committed Records:\n";
                for (const auto& ln : rec_lines) block += ln + "\n";
                auto r_ids = tok.encode(block, false);
                suffix_ids.insert(suffix_ids.end(), r_ids.begin(), r_ids.end());
              }
            }
          } else if (use_bm25_rag && ram_store.page_count() > 0 && cfg.rehydrate_top_k_pages > 0) {
            // B2 matched-stream standard Okapi BM25 RAG baseline (raw text chunks, zero KV rehydration, zero ledger).
            const auto q_ret_ids = (pr.contains("question_content_ids") ? pr.at("question_content_ids") : pr.at("question_ids"))
                                       .get<std::vector<std::int32_t>>();
            const auto t_ret = Clock::now();
            auto bm_hits = ram_store.retrieve_bm25_top_k(q_ret_ids, cfg.rehydrate_top_k_pages);
            retrieve_ms = elapsed_s(t_ret) * 1000.0;
            std::stable_sort(bm_hits.begin(), bm_hits.end(), [](const PageRetrievalHit& a, const PageRetrievalHit& b) {
              if (a.logical_start != b.logical_start) return a.logical_start < b.logical_start;
              return a.page_id < b.page_id;
            });
            if (!bm_hits.empty()) {
              std::string rag_block = "\n\nRetrieved Context Chunks:\n";
              for (const auto& hit : bm_hits) {
                const std::int64_t lo = std::max<std::int64_t>(0, hit.logical_start);
                const std::int64_t hi = std::min<std::int64_t>(std::int64_t(eval_ids.size()), hit.logical_end);
                if (hi > lo) {
                  rag_block += tok.decode_lossy(std::span<const std::int32_t>(eval_ids.data() + lo, std::size_t(hi - lo)));
                  rag_block += "\n---\n";
                  rehydrated_lstarts.push_back(hit.logical_start);
                  ++rehydrated_pages;
                }
              }
              auto rag_ids = tok.encode(rag_block, false);
              suffix_ids.insert(suffix_ids.end(), rag_ids.begin(), rag_ids.end());
            }
          }

          append_question_tokens(pr, suffix_ids);

          const std::string gen = run_greedy_decode(
              prefiller, *dec_ptr, *st_ptr, dec_buf, tok, suffix_ids, logical_pos, probe_active_len,
              pr.at("max_gen_tokens").get<int>(), d_tok_buf, d_logits, d_pos, active_hooks, stream);
          bool hit_forb = false;
          const bool ok = grade_probe(pr, gen, hit_forb);
          if (ok) ++n_pass;
          const std::string pid_str = pr.at("probe_id").get<std::string>();
          probe_rows.push_back({
              {"probe_id", pid_str},
              {"family", pr.at("family")},
              {"passed", ok},
              {"hit_forbidden_trap", hit_forb},
              {"rehydrated_pages", rehydrated_pages},
              {"rehydrated_logical_starts", rehydrated_lstarts},
              {"retrieve_ms", retrieve_ms},
              {"ledger_recalls", ledger_recalls},
              {"generated", gen},
              {"probe_seconds", elapsed_s(t_q)},
          });

          // Zero-drift paired V4 scorer comparison on the EXACT same parked KV store & active checkpoint!
          if (have_saved_q && !v4_compare_specs.empty()) {
            for (std::size_t vi = 0; vi < v4_compare_specs.size(); ++vi) {
              const auto& sp = v4_compare_specs[vi];
              auto& acc = v4_accums[vi];
              RetrievalOptions cand_ret = saved_arm_ret;
              cand_ret.oasis_radius_weight = sp.oasis_w;
              cand_ret.soft_query_pool_weight = sp.softq_w;
              if (sp.coarse_k > 0) cand_ret.coarse_shortlist_k = sp.coarse_k;
              if (sp.bridge_fix >= 0) cand_ret.bridge_relative_idf_knee = (sp.bridge_fix != 0);
              const auto t_v4 = Clock::now();
              auto cand_hits = ram_store.retrieve_top_k_v3(
                  saved_q_cap_f32, saved_qT, cfg.rehydrate_top_k_pages, /*skip_taboo_suppressed=*/use_repulsor,
                  cand_ret, use_repulsor ? &active_kv_basis : nullptr, use_repulsor ? cfg.kv_repulsor_beta : 0.0,
                  use_repulsor ? cfg.kv_basin_penalty_weight : 0.0, &saved_q_ret_ids, nullptr,
                  saved_active_gaps.empty() ? nullptr : &saved_active_gaps);
              const double v4_ret_ms = elapsed_s(t_v4) * 1000.0;
              acc.ret_ms_sum += v4_ret_ms;

              // Check if ordered selected page IDs are identical to baseline (if so, decode is 100% bit-identical).
              bool same_pages = (cand_hits.size() == natural_hits.size());
              if (same_pages) {
                for (std::size_t hi = 0; hi < cand_hits.size(); ++hi) {
                  if (cand_hits[hi].page_id != natural_hits[hi].page_id) {
                    same_pages = false;
                    break;
                  }
                }
              }
              bool v4_ok = ok;
              bool v4_forb = hit_forb;
              std::string v4_gen = gen;
              Json v4_lstarts = rehydrated_lstarts;
              if (!same_pages) {
                ++acc.changed_pages;
                restore_active_snapshot(*st_ptr, ckpt_snap, stream);
                int v4_rp = 0;
                v4_lstarts = Json::array();
                const int v4_alen = inject_rehydrated_pages(cand_hits, v4_rp, v4_lstarts, true);
                v4_gen = run_greedy_decode(
                    prefiller, *dec_ptr, *st_ptr, dec_buf, tok, suffix_ids, logical_pos, v4_alen,
                    pr.at("max_gen_tokens").get<int>(), d_tok_buf, d_logits, d_pos, active_hooks, stream);
                v4_forb = false;
                v4_ok = grade_probe(pr, v4_gen, v4_forb);
              }
              if (v4_ok) ++acc.passed;
              if (v4_ok && !ok) acc.gained.push_back(pid_str);
              if (!v4_ok && ok) acc.lost.push_back(pid_str);
              acc.rows.push_back({
                  {"probe_id", pid_str},
                  {"family", pr.at("family")},
                  {"passed", v4_ok},
                  {"same_pages_as_baseline", same_pages},
                  {"retrieve_ms", v4_ret_ms},
                  {"rehydrated_logical_starts", v4_lstarts},
                  {"generated", v4_gen},
              });
            }
          }

          // Optional 2x2 causal replay separating H1 (active eviction/suppression) vs H2 (distractor crowding)
          // vs H3 (decode residual-stream hook) on explicitly requested probe IDs (e.g. p1, p4, p5).
          if (use_kv_ram && is_causal_replay_probe(pid_str)) {
            std::vector<PageRetrievalHit> own_hop_hits;
            Json own_hop_status = Json::array();
            const auto p_pos = pid_str.rfind("_p");
            const std::string p_suffix = (p_pos != std::string::npos) ? pid_str.substr(p_pos) : "";
            std::vector<int> seen_pids;
            if (!p_suffix.empty() && pack.contains("injected_spans") && pack.at("injected_spans").is_array()) {
              for (const auto& sp : pack.at("injected_spans")) {
                if (sp.at("checkpoint_scale").get<int>() != target_scale) continue;
                const std::string role = sp.at("role").get<std::string>();
                if (role.find("synth_hop") == std::string::npos) continue;
                if (role.size() < p_suffix.size() || role.substr(role.size() - p_suffix.size()) != p_suffix) continue;
                const std::int64_t a = sp.at("tok_start").get<std::int64_t>();
                const std::int64_t b = sp.at("tok_end").get<std::int64_t>();
                const bool in_act = intervals_overlap(active_ivs, a, b);
                const auto parked_ids = ram_store.find_pages_overlapping(a, b);
                bool any_supp = false;
                Json parked_ls = Json::array();
                for (int ppid : parked_ids) {
                  const auto& rec = ram_store.page(ppid);
                  parked_ls.push_back(rec.logical_start);
                  if (rec.taboo_suppressed) any_supp = true;
                  if (std::find(seen_pids.begin(), seen_pids.end(), ppid) == seen_pids.end()) {
                    seen_pids.push_back(ppid);
                    PageRetrievalHit h;
                    h.page_id = rec.page_id;
                    h.logical_start = rec.logical_start;
                    h.logical_end = rec.logical_end;
                    h.suppressed = rec.taboo_suppressed;
                    own_hop_hits.push_back(h);
                  }
                }
                own_hop_status.push_back({
                    {"role", role},
                    {"tok_start", a},
                    {"tok_end", b},
                    {"in_active_vram", in_act},
                    {"parked_logical_starts", parked_ls},
                    {"any_taboo_suppressed", any_supp},
                });
              }
            }

            auto run_replay_cell = [&](const std::vector<PageRetrievalHit>& cell_hits,
                                       const kernels::persona::PersonaDeviceTable* cell_hooks) -> Json {
              restore_active_snapshot(*st_ptr, ckpt_snap, stream);
              int cell_rp = 0;
              Json cell_ls = Json::array();
              const int cell_alen = inject_rehydrated_pages(cell_hits, cell_rp, cell_ls, false);
              std::vector<std::int32_t> cell_suf;
              append_question_tokens(pr, cell_suf);
              const std::string cgen = run_greedy_decode(
                  prefiller, *dec_ptr, *st_ptr, dec_buf, tok, cell_suf, logical_pos, cell_alen,
                  pr.at("max_gen_tokens").get<int>(), d_tok_buf, d_logits, d_pos, cell_hooks, stream);
              bool cforb = false;
              const bool cok = grade_probe(pr, cgen, cforb);
              return {
                  {"passed", cok},
                  {"hit_forbidden_trap", cforb},
                  {"generated", cgen},
                  {"rehydrated_logical_starts", cell_ls},
                  {"hook_enabled", cell_hooks != nullptr},
              };
            };

            causal_replay_json[pid_str] = {
                {"own_hops_placement", own_hop_status},
                {"natural_pages_hook_off", run_replay_cell(natural_hits, nullptr)},
                {"natural_pages_hook_on", run_replay_cell(natural_hits, active_hooks)},
                {"own_hops_only_hook_off", run_replay_cell(own_hop_hits, nullptr)},
                {"own_hops_only_hook_on", run_replay_cell(own_hop_hits, active_hooks)},
            };
          }

          // C8 Diagnosis-only 3-arm matched-budget straddle causal replay:
          //   Arm 1: original top-K pages
          //   Arm 2: replace lowest-ranked non-target page with missing P+1 continuation page (same K & tokens!)
          //   Arm 3: replace that exact same slot with an equal-size unrelated parked page (same K & tokens!)
          if (use_kv_ram && is_straddle_replay_probe(pid_str) && !natural_hits.empty()) {
            const auto p_pos = pid_str.rfind("_p");
            const std::string p_suffix = (p_pos != std::string::npos) ? pid_str.substr(p_pos) : "";
            int target_head_pid = -1;
            int target_cont_pid = -1;
            std::vector<int> own_pids;
            if (!p_suffix.empty() && pack.contains("injected_spans") && pack.at("injected_spans").is_array()) {
              for (const auto& sp : pack.at("injected_spans")) {
                if (sp.at("checkpoint_scale").get<int>() != target_scale) continue;
                const std::string role = sp.at("role").get<std::string>();
                if (role.size() < p_suffix.size() || role.substr(role.size() - p_suffix.size()) != p_suffix) continue;
                if (role.find("synth_hop") == std::string::npos && role.find("valid_survivor") == std::string::npos) continue;
                const auto ov = ram_store.find_pages_overlapping(sp.at("tok_start").get<std::int64_t>(),
                                                                 sp.at("tok_end").get<std::int64_t>());
                for (int pid : ov) own_pids.push_back(pid);
                if (ov.size() >= 2) {
                  // Prefer the code-bearing span (synth_hop3 / valid_survivor) if multiple hops straddle
                  const bool is_code_span = (role.find("synth_hop3") != std::string::npos ||
                                             role.find("valid_survivor") != std::string::npos);
                  if (target_cont_pid < 0 || is_code_span) {
                    target_head_pid = ov[0];
                    target_cont_pid = ov[1];
                  }
                }
              }
            }
            // Pick victim slot = lowest-ranked hit in natural_hits that is NOT an own-probe page
            int victim_idx = int(natural_hits.size()) - 1;
            for (int ri = int(natural_hits.size()) - 1; ri >= 0; --ri) {
              if (std::find(own_pids.begin(), own_pids.end(), natural_hits[std::size_t(ri)].page_id) == own_pids.end()) {
                victim_idx = ri;
                break;
              }
            }
            // Pick deterministic equal-size unrelated parked page (not in natural_hits and not overlapping any own span)
            int unrelated_pid = -1;
            for (std::size_t pi = 0; pi < ram_store.page_count(); ++pi) {
              const auto& rec = ram_store.page(int(pi));
              if (rec.n_tokens != cfg.micro_page_tokens || rec.taboo_suppressed) continue;
              bool used = (int(pi) == target_cont_pid);
              for (const auto& h : natural_hits) if (h.page_id == int(pi)) used = true;
              if (std::find(own_pids.begin(), own_pids.end(), int(pi)) != own_pids.end()) used = true;
              if (!used) {
                unrelated_pid = int(pi);
                break;
              }
            }
            auto make_hit_for_pid = [&](int pid) -> PageRetrievalHit {
              const auto& rec = ram_store.page(pid);
              PageRetrievalHit h;
              h.page_id = rec.page_id;
              h.logical_start = rec.logical_start;
              h.logical_end = rec.logical_end;
              h.suppressed = rec.taboo_suppressed;
              return h;
            };
            auto run_c8_arm = [&](const std::vector<PageRetrievalHit>& hits_arm) -> Json {
              restore_active_snapshot(*st_ptr, ckpt_snap, stream);
              int arp = 0;
              Json als = Json::array();
              const int a_len = inject_rehydrated_pages(hits_arm, arp, als, false);
              std::vector<std::int32_t> suf;
              append_question_tokens(pr, suf);
              const std::string g = run_greedy_decode(
                  prefiller, *dec_ptr, *st_ptr, dec_buf, tok, suf, logical_pos, a_len,
                  pr.at("max_gen_tokens").get<int>(), d_tok_buf, d_logits, d_pos, nullptr, stream);
              bool forb = false;
              const bool pass_flag = grade_probe(pr, g, forb);
              return {
                  {"passed", pass_flag},
                  {"hit_forbidden_trap", forb},
                  {"generated", g},
                  {"rehydrated_pages", arp},
                  {"active_len_post_rehydrate", a_len},
                  {"rehydrated_logical_starts", als},
              };
            };
            if (target_cont_pid >= 0 && unrelated_pid >= 0) {
              std::vector<PageRetrievalHit> arm2_hits = natural_hits;
              std::vector<PageRetrievalHit> arm3_hits = natural_hits;
              const std::int64_t replaced_ls = natural_hits[std::size_t(victim_idx)].logical_start;
              // Only substitute if target_cont_pid isn't already in natural_hits
              bool cont_already_present = false;
              for (const auto& h : natural_hits) if (h.page_id == target_cont_pid) cont_already_present = true;
              if (!cont_already_present) {
                arm2_hits[std::size_t(victim_idx)] = make_hit_for_pid(target_cont_pid);
              }
              arm3_hits[std::size_t(victim_idx)] = make_hit_for_pid(unrelated_pid);
              straddle_replay_json[pid_str] = {
                  {"diagnosis_only_no_board_score", true},
                  {"target_head_logical_start", target_head_pid >= 0 ? Json(ram_store.page(target_head_pid).logical_start) : Json(nullptr)},
                  {"target_cont_logical_start", ram_store.page(target_cont_pid).logical_start},
                  {"cont_already_in_original", cont_already_present},
                  {"replaced_slot_rank", victim_idx},
                  {"replaced_logical_start", replaced_ls},
                  {"unrelated_logical_start", ram_store.page(unrelated_pid).logical_start},
                  {"arm1_original_top_k", run_c8_arm(natural_hits)},
                  {"arm2_p_plus_1_continuation", run_c8_arm(arm2_hits)},
                  {"arm3_unrelated_equal_size_control", run_c8_arm(arm3_hits)},
              };
            }
          }
        }

        // Optional standalone post-rehydration decode speed probe (pure GPU decode tok/s, zero rehydration/restore mixed in).
        Json standalone_decode_json = nullptr;
        if (decode_speed_probe_tokens > 0) {
          restore_active_snapshot(*st_ptr, ckpt_snap, stream);
          int bench_rp = 0;
          Json bench_ls = Json::array();
          std::vector<PageRetrievalHit> bench_hits;
          if (use_kv_ram && ram_store.page_count() > 0 && effective_max_rehyd_pages > 0) {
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

        // Restore clean stream state and verify 100%-byte full-state restore identity before advancing!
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
        const std::string ret_path_label = (rung_coarse_probes > 0) ? "coarse retrieval path" : "exact full scan";
        if (!v4_compare_specs.empty()) {
          for (std::size_t vi = 0; vi < v4_compare_specs.size(); ++vi) {
            const auto& sp = v4_compare_specs[vi];
            const auto& acc = v4_accums[vi];
            v4_compare_json[sp.label] = {
                {"oasis_radius_weight", sp.oasis_w},
                {"soft_query_pool_weight", sp.softq_w},
                {"coarse_shortlist_k", sp.coarse_k > 0 ? sp.coarse_k : coarse_shortlist_k},
                {"bridge_relative_idf_knee", sp.bridge_fix >= 0 ? (sp.bridge_fix != 0) : v5_bridge_relative_knee},
                {"observed_prefill_queries", ram_store.observed_prefill_query_count()},
                {"passed", acc.passed},
                {"total", int(probe_rows.size())},
                {"delta_vs_baseline", acc.passed - n_pass},
                {"changed_pages_probes", acc.changed_pages},
                {"gained_probes", acc.gained},
                {"lost_probes", acc.lost},
                {"mean_retrieve_ms", probe_rows.empty() ? 0.0 : acc.ret_ms_sum / double(probe_rows.size())},
                {"probes", acc.rows},
            };
            std::printf("  [%s] Scale %d V4-CMP[%s] (oasis=%.2f softq=%.2f ck=%d br=%d): %d/%d (delta=%+d, changed=%d, gained=%zu, lost=%zu)\n",
                        aname.c_str(), target_scale, sp.label.c_str(), sp.oasis_w, sp.softq_w,
                        sp.coarse_k > 0 ? sp.coarse_k : coarse_shortlist_k,
                        sp.bridge_fix >= 0 ? sp.bridge_fix : (v5_bridge_relative_knee ? 1 : 0),
                        acc.passed, int(probe_rows.size()), acc.passed - n_pass, acc.changed_pages,
                        acc.gained.size(), acc.lost.size());
          }
          std::fflush(stdout);
        }

        checkpoints_json[std::to_string(target_scale)] = {
            {"scale_tokens", target_scale},
            {"active_slot_id", current_slot_id},
            {"active_len", active_len},
            {"parked_ram_pages", ram_store.page_count()},
            {"spilled_nvme_pages", ram_store.spilled_page_count()},
            {"spilled_nvme_gib", double(ram_store.spilled_disk_bytes()) / double(1ULL << 30)},
            {"ram_q4_gib", double(ram_store.ram_q4_bytes()) / double(1ULL << 30)},
            {"parked_ram_tokens", ram_store.total_parked_tokens()},
            {"parked_ram_gib", double(ram_store.used_ram_bytes()) / double(1ULL << 30)},
            {"process_peak_rss_gib", peak_rss_gib},
            {"retrieval_path", ret_path_label},
            {"coarse_scan_threshold", coarse_scan_threshold},
            {"coarse_shortlist_probes", rung_coarse_probes},
            {"mean_candidates_scored", rung_ret_probes > 0 ? double(rung_cand_sum) / double(rung_ret_probes) : 0.0},
            {"past_fp32_position_boundary", target_scale > 16777216},
            {"effective_rehydrate_max_pages", effective_max_rehyd_pages},
            {"effective_rehydrate_max_tokens", effective_max_rehyd_pages * cfg.micro_page_tokens},
            {"repulsor_suppressed_pages_total", repulsor_suppressed_pages_total},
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
            {"v4_scorer_compare", v4_compare_json},
            {"active_window_spans", active_spans_json},
            {"suppressed_logical_starts", supp_lstarts},
            {"active_injected_spans", active_injected_json},
            {"suppressed_injected_spans", suppressed_injected_json},
            {"causal_replay", causal_replay_json},
            {"straddle_causal_replay", straddle_replay_json},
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
            {"anticart_stats", use_repulsor ? res_mount.read_stats() : Json(nullptr)},
            {"arm_seconds", elapsed_s(t_arm)},
        };
        report["peak_gpu_used_vram_gib"] = peak_gpu_used_vram_gib;
        write_json_atomic(out_path, report);
        append_rung_sha256_log(out_path, target_scale, rung_flush_cmd);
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
          {"anticart_stats", use_repulsor ? res_mount.read_stats() : Json(nullptr)},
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
}
