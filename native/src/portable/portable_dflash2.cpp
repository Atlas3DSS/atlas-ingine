#include "portable/portable_dflash2.h"

#include "core/act.h"
#include "core/ops.h"
#include "core/safetensors.h"
#include "portable/portable_ops.h"

namespace ingine::portable::detail {
std::span<const std::uint32_t> portable_draft_shortlist_ranks();
}

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace ingine::portable {
namespace {

constexpr float kEps = 1e-6f;
constexpr float kInvSqrtHeadDim = 0.08838834764831844296f;  // 1 / sqrt(128)
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

inline float bf16_to_f32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

const std::array<float, 256>& df2_fp8_lut() noexcept {
  static const std::array<float, 256> kLut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = ops::decode_fp8_e4m3fn(static_cast<std::uint8_t>(i));
    return t;
  }();
  return kLut;
}

inline float dot_f32_128(const float* a, const float* b) noexcept {
#if defined(__aarch64__)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  for (int i = 0; i < 128; i += 16) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i + 0), vld1q_f32(b + i + 0));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#else
  float s = 0.0f;
  for (int i = 0; i < 128; ++i) s += a[i] * b[i];
  return s;
#endif
}

inline void axpy_f32_128(float* dst, float alpha, const float* src) noexcept {
#if defined(__aarch64__)
  const float32x4_t va = vdupq_n_f32(alpha);
  for (int i = 0; i < 128; i += 8) {
    vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), va, vld1q_f32(src + i)));
    vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), va, vld1q_f32(src + i + 4)));
  }
#else
  for (int i = 0; i < 128; ++i) dst[i] += alpha * src[i];
#endif
}

inline void scale_f32_128(float* dst, float alpha) noexcept {
#if defined(__aarch64__)
  const float32x4_t va = vdupq_n_f32(alpha);
  for (int i = 0; i < 128; i += 8) {
    vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), va));
    vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(dst + i + 4), va));
  }
#else
  for (int i = 0; i < 128; ++i) dst[i] *= alpha;
#endif
}

inline void rmsnorm_row_to_act(const float* in, const float* w, int n, std::uint16_t* out) noexcept {
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += in[i] * in[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + kEps);
  for (int i = 0; i < n; ++i) {
    out[i] = detail::float_to_act(in[i] * inv * w[i]);
  }
}

inline void rmsnorm_head_f32(const float* in, const float* w, float* out) noexcept {
  float ss = 0.0f;
  for (int d = 0; d < PortableDFlash2Drafter::kHeadDim; ++d) ss += in[d] * in[d];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(PortableDFlash2Drafter::kHeadDim) + kEps);
  for (int d = 0; d < PortableDFlash2Drafter::kHeadDim; ++d) {
    out[d] = detail::act_round(in[d] * inv * w[d]);
  }
}

inline void apply_rope_head_inplace(float* x, int pos, const float* inv_freq) noexcept {
  constexpr int half = PortableDFlash2Drafter::kHeadDim / 2;
  const float fp = static_cast<float>(pos);
  for (int i = 0; i < half; ++i) {
    const float ang = fp * inv_freq[i];
    const float c = std::cos(ang);
    const float s = std::sin(ang);
    const float x1 = x[i];
    const float x2 = x[i + half];
    x[i] = detail::act_round(x1 * c - x2 * s);
    x[i + half] = detail::act_round(x2 * c + x1 * s);
  }
}

inline void apply_rope_head_tbl_inplace(float* x, const float* cos_row, const float* sin_row) noexcept {
  constexpr int half = PortableDFlash2Drafter::kHeadDim / 2;
  for (int i = 0; i < half; ++i) {
    const float c = cos_row[i];
    const float s = sin_row[i];
    const float x1 = x[i];
    const float x2 = x[i + half];
    x[i] = detail::act_round(x1 * c - x2 * s);
    x[i + half] = detail::act_round(x2 * c + x1 * s);
  }
}

std::vector<float> read_bf16_f32(const SafetensorsFile& f, const std::string& name,
                                 std::initializer_list<std::int64_t> expected_shape) {
  const SafetensorsTensor& t = f.at(name);
  if (t.dtype != "BF16") throw std::runtime_error("DFlash2: tensor " + name + " must be BF16");
  if (t.shape.size() != expected_shape.size() ||
      !std::equal(t.shape.begin(), t.shape.end(), expected_shape.begin())) {
    throw std::runtime_error("DFlash2: unexpected shape for " + name);
  }
  const std::size_t n = static_cast<std::size_t>(t.numel());
  std::vector<std::uint16_t> raw(n);
  f.read_range(t.offset, t.bytes, raw.data());
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(raw[i]);
  return out;
}

PortableDenseMatrix load_quantized_linear(
    const SafetensorsFile& f,
    std::initializer_list<std::pair<std::string, std::int64_t>> parts,
    std::int64_t cols,
    bool quant_q4,
    std::size_t& total_bytes_out) {
  std::int64_t total_rows = 0;
  for (const auto& [name, r] : parts) {
    const SafetensorsTensor& t = f.at(name);
    if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[0] != r || t.shape[1] != cols) {
      throw std::runtime_error("DFlash2: unexpected linear tensor " + name);
    }
    total_rows += r;
  }
  if ((cols % 32) != 0) throw std::invalid_argument("DFlash2: cols must be divisible by 32");

  PortableDenseMatrix d;
  d.rows = static_cast<int>(total_rows);
  d.cols = static_cast<int>(cols);
  if (quant_q4) {
    d.is_q4 = true;
    d.is_fp8 = false;
    const std::size_t cols32 = static_cast<std::size_t>(cols / 32);
    const std::size_t nib_bytes = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols / 2);
    const std::size_t sc_bytes = static_cast<std::size_t>(total_rows) * cols32 * sizeof(std::uint16_t);
    d.q4_nibbles = DeviceBuffer(nib_bytes);
    d.q4_scales = DeviceBuffer(sc_bytes);
    total_bytes_out += nib_bytes + sc_bytes;

    auto* dst_nib = static_cast<std::uint8_t*>(d.q4_nibbles.p);
    auto* dst_sc = static_cast<std::uint16_t*>(d.q4_scales.p);
    std::int64_t row_off = 0;
    std::vector<std::uint16_t> raw;
    for (const auto& [name, r] : parts) {
      const SafetensorsTensor& t = f.at(name);
      raw.resize(static_cast<std::size_t>(r) * static_cast<std::size_t>(cols));
      f.read_range(t.offset, t.bytes, raw.data());
      for (std::int64_t rr = 0; rr < r; ++rr) {
        const std::uint16_t* src_row = raw.data() + static_cast<std::size_t>(rr) * static_cast<std::size_t>(cols);
        std::uint8_t* n_row = dst_nib + static_cast<std::size_t>(row_off + rr) * static_cast<std::size_t>(cols / 2);
        std::uint16_t* s_row = dst_sc + static_cast<std::size_t>(row_off + rr) * cols32;
        for (std::size_t b = 0; b < cols32; ++b) {
          float vals[32];
          float max_abs = 0.0f;
          for (int i = 0; i < 32; ++i) {
            const float v = bf16_to_f32(src_row[b * 32u + i]);
            vals[i] = v;
            const float av = std::fabs(v);
            if (av > max_abs) max_abs = av;
          }
          const std::uint16_t sc16 = act::host_float_to_fp16_bits(max_abs * (1.0f / 7.0f));
          const float sc_eff = act::host_fp16_bits_to_float(sc16);
          const float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
          s_row[b] = sc16;
          std::uint8_t* nb = n_row + b * 16u;
          for (int i = 0; i < 16; ++i) {
            int q0 = static_cast<int>(std::lrintf(vals[2 * i] * inv_sc)) + 8;
            int q1 = static_cast<int>(std::lrintf(vals[2 * i + 1] * inv_sc)) + 8;
            q0 = std::clamp(q0, 0, 15);
            q1 = std::clamp(q1, 0, 15);
            nb[i] = static_cast<std::uint8_t>(q0 | (q1 << 4));
          }
        }
      }
      row_off += r;
    }
    d.q4_nibbles.flush_host_writes(nib_bytes);
    d.q4_scales.flush_host_writes(sc_bytes);
  } else {
    d.is_fp8 = true;
    d.is_q4 = false;
    const std::size_t w_bytes = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
    const std::size_t s_bytes = static_cast<std::size_t>(total_rows) * sizeof(float);
    d.fp8_weights = DeviceBuffer(w_bytes);
    d.fp8_scales = DeviceBuffer(s_bytes);
    total_bytes_out += w_bytes + s_bytes;

    auto* dst_w = static_cast<std::uint8_t*>(d.fp8_weights.p);
    auto* dst_s = static_cast<float*>(d.fp8_scales.p);
    std::int64_t row_off = 0;
    std::vector<std::uint16_t> raw;
    for (const auto& [name, r] : parts) {
      const SafetensorsTensor& t = f.at(name);
      raw.resize(static_cast<std::size_t>(r) * static_cast<std::size_t>(cols));
      f.read_range(t.offset, t.bytes, raw.data());
      for (std::int64_t rr = 0; rr < r; ++rr) {
        const std::uint16_t* src_row = raw.data() + static_cast<std::size_t>(rr) * static_cast<std::size_t>(cols);
        float max_abs = 0.0f;
        for (std::int64_t c = 0; c < cols; ++c) {
          const float av = std::fabs(bf16_to_f32(src_row[c]));
          if (av > max_abs) max_abs = av;
        }
        const float rs = (max_abs > 0.0f) ? (max_abs / model::FP8_MAX) : 1.0f;
        const float inv_rs = (max_abs > 0.0f) ? (model::FP8_MAX / max_abs) : 0.0f;
        dst_s[row_off + rr] = rs;
        std::uint8_t* w_row = dst_w + static_cast<std::size_t>(row_off + rr) * static_cast<std::size_t>(cols);
        for (std::int64_t c = 0; c < cols; ++c) {
          w_row[c] = detail::float_to_fp8_e4m3fn_sat(bf16_to_f32(src_row[c]) * inv_rs);
        }
      }
      row_off += r;
    }
    d.fp8_weights.flush_host_writes(w_bytes);
    d.fp8_scales.flush_host_writes(s_bytes);
  }
  return d;
}

void copy_target_unembed_row(const PortableWeights& tw, int tok, PortableDenseMatrix& dst, int dst_row) {
  int base = 0;
  for (const auto& slab : tw.unembed_slabs) {
    if (tok < base + slab.rows) {
      const int lr = tok - base;
      if (dst.is_q4) {
        const std::size_t nib_row = static_cast<std::size_t>(dst.cols / 2);
        const std::size_t sc_row = static_cast<std::size_t>(dst.cols / 32) * sizeof(std::uint16_t);
        std::memcpy(static_cast<std::uint8_t*>(dst.q4_nibbles.p) + static_cast<std::size_t>(dst_row) * nib_row,
                    static_cast<const std::uint8_t*>(slab.q4_nibbles.p) + static_cast<std::size_t>(lr) * nib_row,
                    nib_row);
        std::memcpy(static_cast<std::uint8_t*>(dst.q4_scales.p) + static_cast<std::size_t>(dst_row) * sc_row,
                    static_cast<const std::uint8_t*>(slab.q4_scales.p) + static_cast<std::size_t>(lr) * sc_row,
                    sc_row);
      } else if (dst.is_fp8) {
        const std::size_t w_row = static_cast<std::size_t>(dst.cols);
        std::memcpy(static_cast<std::uint8_t*>(dst.fp8_weights.p) + static_cast<std::size_t>(dst_row) * w_row,
                    static_cast<const std::uint8_t*>(slab.fp8_weights.p) + static_cast<std::size_t>(lr) * w_row,
                    w_row);
        static_cast<float*>(dst.fp8_scales.p)[dst_row] = static_cast<const float*>(slab.fp8_scales.p)[lr];
      } else {
        std::memcpy(dst.act_weights.data() + static_cast<std::size_t>(dst_row) * dst.cols,
                    slab.act_weights.data() + static_cast<std::size_t>(lr) * slab.cols,
                    static_cast<std::size_t>(dst.cols) * sizeof(std::uint16_t));
      }
      return;
    }
    base += slab.rows;
  }
  throw std::out_of_range("DFlash2: shortlist token out of unembed slab range");
}

void df2_conv_prepare(const std::uint16_t* x_act, const float* base_k, const float* dyn, int rows,
                      std::uint16_t* out_act) noexcept {
  constexpr int H = PortableDFlash2Drafter::kHidden;
  constexpr int G = PortableDFlash2Drafter::kConvGroups;
  constexpr int P = PortableDFlash2Drafter::kConvProjRows;
  for (int r = 0; r < rows; ++r) {
    const std::uint16_t* cur = x_act + static_cast<std::size_t>(r) * H;
    const std::uint16_t* prev = (r > 0) ? (x_act + static_cast<std::size_t>(r - 1) * H) : nullptr;
    const float* dr = dyn + static_cast<std::size_t>(r) * P;
    std::uint16_t* dst = out_act + static_cast<std::size_t>(r) * H;
    for (int g = 0; g < G; ++g) {
      const float d0 = dr[g];
      const float d1 = dr[G + g];
      const int c0 = g * 16;
      for (int j = 0; j < 16; ++j) {
        const int c = c0 + j;
        float y = (base_k[c] + d0) * detail::act_to_float(cur[c]);
        if (prev != nullptr) {
          y += (base_k[H + c] + d1) * detail::act_to_float(prev[c]);
        }
        dst[c] = detail::float_to_act(y);
      }
    }
  }
}

void df2_conv_finish_add_rmsnorm(float* res_f32, const float* delta, const float* base_k, const float* dyn,
                                 const float* norm_w, int rows, std::uint16_t* xn_out) noexcept {
  constexpr int H = PortableDFlash2Drafter::kHidden;
  constexpr int G = PortableDFlash2Drafter::kConvGroups;
  constexpr int P = PortableDFlash2Drafter::kConvProjRows;
  for (int r = 0; r < rows; ++r) {
    float* rv = res_f32 + static_cast<std::size_t>(r) * H;
    const float* dc = delta + static_cast<std::size_t>(r) * H;
    const float* dp = (r > 0) ? (delta + static_cast<std::size_t>(r - 1) * H) : nullptr;
    const float* dr = dyn + static_cast<std::size_t>(r) * P;
    for (int g = 0; g < G; ++g) {
      const float d0 = dr[2 * G + g];
      const float d1 = dr[3 * G + g];
      const int c0 = g * 16;
      for (int j = 0; j < 16; ++j) {
        const int c = c0 + j;
        float conv = (base_k[2 * H + c] + d0) * dc[c];
        if (dp != nullptr) {
          conv += (base_k[3 * H + c] + d1) * dp[c];
        }
        rv[c] = detail::act_round(rv[c] + conv);
      }
    }
    rmsnorm_row_to_act(rv, norm_w, H, xn_out + static_cast<std::size_t>(r) * H);
  }
}

inline std::int32_t greedy_argmax(const float* logits, int V) noexcept {
  int best = 0;
  float best_v = logits[0];
  for (int i = 1; i < V; ++i) {
    if (logits[i] > best_v) {
      best_v = logits[i];
      best = i;
    }
  }
  return best;
}

}  // namespace

PortableDFlash2Drafter::~PortableDFlash2Drafter() {
  if (cb_fd_ >= 0) {
    ::close(cb_fd_);
    cb_fd_ = -1;
  }
}

std::vector<std::int32_t> PortableDFlash2Drafter::select_thermal_pages(
    std::span<const float> heat,
    int P,
    int ctx,
    int budget_pages,
    int sink_pages,
    int recent_pages,
    int window_limit,
    bool include_block_pages) {
  const int eff_P = include_block_pages ? (P + kBlock) : P;
  int p_begin = 0;
  if (ctx > 0 && eff_P > ctx) {
    p_begin = std::max(p_begin, (eff_P - ctx + kThermalPage - 1) / kThermalPage);
  }
  if (window_limit > 0 && P > window_limit) {
    p_begin = std::max(p_begin, (P - window_limit + kThermalPage - 1) / kThermalPage);
  }
  const int p_end = (eff_P > 0) ? ((eff_P + kThermalPage - 1) / kThermalPage) : 0;
  p_begin = std::min(p_begin, p_end);
  const int total_pages = std::max(0, p_end - p_begin);

  std::vector<std::int32_t> out(static_cast<std::size_t>(budget_pages), -1);
  if (total_pages <= budget_pages) {
    for (int i = 0; i < total_pages; ++i) out[static_cast<std::size_t>(i)] = p_begin + i;
    return out;
  }

  std::vector<std::int32_t> pinned;
  pinned.reserve(static_cast<std::size_t>(budget_pages));
  const int n_sink = (p_begin == 0) ? std::min(std::max(0, sink_pages), std::max(0, budget_pages - 1)) : 0;
  const int s_end = std::min(p_end, p_begin + n_sink);
  for (int p = p_begin; p < s_end; ++p) pinned.push_back(p);
  const int n_recent = std::min(std::max(0, recent_pages), std::max(1, budget_pages - n_sink));
  const int r_begin = std::max(s_end, p_end - n_recent);
  for (int p = r_begin; p < p_end; ++p) pinned.push_back(p);

  const int K_mid = std::max(0, budget_pages - static_cast<int>(pinned.size()));
  std::vector<std::pair<float, int>> mid;
  mid.reserve(static_cast<std::size_t>(std::max(0, r_begin - s_end)));
  for (int p = s_end; p < r_begin; ++p) {
    const float h = (p >= 0 && p < static_cast<int>(heat.size())) ? heat[static_cast<std::size_t>(p)] : 0.0f;
    mid.emplace_back(h, p);
  }
  if (K_mid > 0 && !mid.empty()) {
    const int nth = std::min(K_mid, static_cast<int>(mid.size()));
    std::nth_element(mid.begin(), mid.begin() + nth, mid.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second > b.second;  // highest (most recent) page id breaks ties, matching thermal.cu
    });
    for (int i = 0; i < nth; ++i) pinned.push_back(mid[static_cast<std::size_t>(i)].second);
  }
  std::sort(pinned.begin(), pinned.end());
  for (int i = 0; i < static_cast<int>(pinned.size()) && i < budget_pages; ++i) {
    out[static_cast<std::size_t>(i)] = pinned[static_cast<std::size_t>(i)];
  }
  return out;
}

std::unique_ptr<PortableDFlash2Drafter> PortableDFlash2Drafter::load(
    const std::filesystem::path& dflash2_dir,
    const PortableEngine& target,
    const PortableDFlash2Config& cfg) {
  auto d = std::unique_ptr<PortableDFlash2Drafter>(new PortableDFlash2Drafter());
  d->target_ = &target;
  d->cfg_ = cfg;
  d->ctx_ = std::max(2 * kBlock, cfg.max_ctx);
  d->vocab_size_ = target.weights().unpadded_vocab_size;

  // 1. Validate config.json
  {
    const auto cfg_path = dflash2_dir / "config.json";
    std::ifstream in(cfg_path);
    if (!in) throw std::runtime_error("DFlash2: cannot open " + cfg_path.string());
    const nlohmann::json j = nlohmann::json::parse(in);
    auto req = [&](const nlohmann::json& obj, const char* k, int expect) {
      if (!obj.contains(k) || !obj.at(k).is_number_integer() || obj.at(k).get<int>() != expect) {
        throw std::runtime_error(std::string("DFlash2: expected ") + k + "=" + std::to_string(expect));
      }
    };
    req(j, "hidden_size", kHidden);
    req(j, "num_hidden_layers", kLayers);
    req(j, "num_attention_heads", kHeads);
    req(j, "num_key_value_heads", kKvHeads);
    req(j, "head_dim", kHeadDim);
    req(j, "intermediate_size", kInter);
    req(j, "sliding_window", kWindow);
    if (auto rp = j.find("rope_parameters"); rp != j.end() && rp->is_object() && rp->contains("rope_theta")) {
      d->rope_theta_ = rp->at("rope_theta").get<float>();
    } else if (j.contains("rope_theta") && j.at("rope_theta").is_number()) {
      d->rope_theta_ = j.at("rope_theta").get<float>();
    }
    const auto& dc = j.at("dflash_config");
    req(dc, "block_size", kBlock);
    req(dc, "conv_kernel_size", 2);
    req(dc, "conv_group_size", kConvGroup);
    req(dc, "selector_rank", kRank);
    req(dc, "selector_top_k", kTopK);
    d->mask_token_id_ = dc.value("mask_token_id", 200056);
    d->softcap_ = dc.value("final_logit_softcapping", 30.0f);
    const std::string sc_mode = dc.value("selector_softcap_mode", std::string("after_correction"));
    d->softcap_after_correction_ = (sc_mode == "after_correction");
  }

  // 2. Thermal-sparse config (#1034 Hook B)
  if (cfg.thermal_budget > 0) {
    d->thermal_budget_pages_ = std::min(
        kMaxBudgetPages, std::max(4, (cfg.thermal_budget + kThermalPage - 1) / kThermalPage));
    d->thermal_sink_pages_ = std::min(2, d->thermal_budget_pages_ / 4);
    d->thermal_recent_pages_ = std::min(8, std::max(2, d->thermal_budget_pages_ / 4));
    d->compact_rope_ = (cfg.thermal_rope_mode == "compact");
    d->window_only_ = (cfg.thermal_rope_mode == "window");
  }

  // 3. Precompute RoPE inverse frequencies
  d->inv_freq_.resize(kHeadDim / 2);
  for (int i = 0; i < kHeadDim / 2; ++i) {
    d->inv_freq_[static_cast<std::size_t>(i)] =
        std::pow(d->rope_theta_, (-static_cast<float>(i) * 2.0f) / static_cast<float>(kHeadDim));
  }

  // 4. Open model.safetensors and stream/quantize linear weights to Q4_0 or FP8
  const auto st_path = dflash2_dir / "model.safetensors";
  SafetensorsFile sf(st_path);
  std::size_t w_bytes = 0;

  d->fc_ = load_quantized_linear(sf, {{"fc.weight", kHidden}}, 4 * kHidden, cfg.quant_q4, w_bytes);
  d->hidden_norm_ = read_bf16_f32(sf, "hidden_norm.weight", {kHidden});
  d->final_norm_ = read_bf16_f32(sf, "norm.weight", {kHidden});

  auto kv_name = [](int l, const char* which) {
    return "layers." + std::to_string(l) + ".self_attn." + which + "_proj.weight";
  };
  d->wkv_all_ = load_quantized_linear(
      sf,
      {{kv_name(0, "k"), kKvDim}, {kv_name(0, "v"), kKvDim},
       {kv_name(1, "k"), kKvDim}, {kv_name(1, "v"), kKvDim},
       {kv_name(2, "k"), kKvDim}, {kv_name(2, "v"), kKvDim},
       {kv_name(3, "k"), kKvDim}, {kv_name(3, "v"), kKvDim},
       {kv_name(4, "k"), kKvDim}, {kv_name(4, "v"), kKvDim}},
      kHidden, cfg.quant_q4, w_bytes);

  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    const std::string a = p + "self_attn.";
    Layer& L = d->layers_[static_cast<std::size_t>(l)];
    L.in_norm = read_bf16_f32(sf, p + "input_layernorm.weight", {kHidden});
    L.post_norm = read_bf16_f32(sf, p + "post_attention_layernorm.weight", {kHidden});
    L.q_norm = read_bf16_f32(sf, a + "q_norm.weight", {kHeadDim});
    L.k_norm = read_bf16_f32(sf, a + "k_norm.weight", {kHeadDim});
    L.attn_conv_base = read_bf16_f32(sf, p + "attention_conv.base_kernel", {2, 2, kHidden});
    L.mlp_conv_base = read_bf16_f32(sf, p + "mlp_conv.base_kernel", {2, 2, kHidden});
    L.attn_conv_proj = load_quantized_linear(
        sf, {{p + "attention_conv.kernel_projection.weight", kConvProjRows}}, kHidden, cfg.quant_q4, w_bytes);
    L.mlp_conv_proj = load_quantized_linear(
        sf, {{p + "mlp_conv.kernel_projection.weight", kConvProjRows}}, kHidden, cfg.quant_q4, w_bytes);
    L.qkv = load_quantized_linear(
        sf, {{a + "q_proj.weight", kQDim}, {a + "k_proj.weight", kKvDim}, {a + "v_proj.weight", kKvDim}},
        kHidden, cfg.quant_q4, w_bytes);
    L.wo = load_quantized_linear(sf, {{a + "o_proj.weight", kHidden}}, kQDim, cfg.quant_q4, w_bytes);
    L.gate_up = load_quantized_linear(
        sf, {{p + "mlp.gate_proj.weight", kInter}, {p + "mlp.up_proj.weight", kInter}}, kHidden, cfg.quant_q4, w_bytes);
    L.w_down = load_quantized_linear(sf, {{p + "mlp.down_proj.weight", kHidden}}, kInter, cfg.quant_q4, w_bytes);
  }

  d->sel_proj_ = load_quantized_linear(
      sf, {{"candidate_selector.hidden_projection.weight", kRank}}, kHidden, cfg.quant_q4, w_bytes);

  // 5. Open read-only fd for on-demand codebook pread (0 MB anonymous RAM!)
  {
    const SafetensorsTensor& pred = sf.at("candidate_selector.predecessor_codebook");
    const SafetensorsTensor& succ = sf.at("candidate_selector.successor_codebook");
    if (pred.dtype != "BF16" || pred.shape.size() != 2 || pred.shape[1] != kRank || pred.shape[0] < d->vocab_size_) {
      throw std::runtime_error("DFlash2: invalid predecessor_codebook shape/dtype");
    }
    if (succ.dtype != "BF16" || succ.shape.size() != 2 || succ.shape[1] != kRank || succ.shape[0] < d->vocab_size_) {
      throw std::runtime_error("DFlash2: invalid successor_codebook shape/dtype");
    }
    d->pred_cb_off_ = pred.offset;
    d->succ_cb_off_ = succ.offset;
    d->cb_fd_ = ::open(st_path.c_str(), O_RDONLY);
    if (d->cb_fd_ < 0) throw std::runtime_error("DFlash2: failed to open codebook fd for " + st_path.string());
#if defined(POSIX_FADV_RANDOM)
    (void)::posix_fadvise(d->cb_fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
  }

  // 6. Build 16K + 2K context shortlist head copied directly from target's unembed slabs
  {
    const PortableWeights& tw = target.weights();
    const int V = tw.unpadded_vocab_size;
    d->short_in_.assign(static_cast<std::size_t>(V), 0u);
    int taken = 0;
    for (std::uint32_t t : detail::portable_draft_shortlist_ranks()) {
      if (taken < cfg.shortlist_rows && t < static_cast<std::uint32_t>(V) && !d->short_in_[t]) {
        d->short_in_[t] = 1u;
        ++taken;
      }
    }
    for (int t = 199990; t < V; ++t) d->short_in_[static_cast<std::size_t>(t)] = 1u;
    std::vector<std::int32_t> list;
    list.reserve(static_cast<std::size_t>(taken + 1024));
    for (int t = 0; t < V; ++t) {
      if (d->short_in_[static_cast<std::size_t>(t)]) list.push_back(t);
    }
    d->short_K_ = static_cast<int>(list.size());
    const int cap_rows = d->short_K_ + kContextRows;
    d->short_map_.assign(static_cast<std::size_t>(cap_rows), -1);
    for (int i = 0; i < d->short_K_; ++i) d->short_map_[static_cast<std::size_t>(i)] = list[static_cast<std::size_t>(i)];

    const bool use_q4_head = !tw.unembed_slabs.empty() && tw.unembed_slabs[0].is_q4;
    const bool use_fp8_head = !tw.unembed_slabs.empty() && tw.unembed_slabs[0].is_fp8;
    d->short_head_.rows = cap_rows;
    d->short_head_.cols = kHidden;
    d->short_head_.is_q4 = use_q4_head;
    d->short_head_.is_fp8 = use_fp8_head;
    if (use_q4_head) {
      const std::size_t nb = static_cast<std::size_t>(cap_rows) * static_cast<std::size_t>(kHidden / 2);
      const std::size_t sb = static_cast<std::size_t>(cap_rows) * static_cast<std::size_t>(kHidden / 32) * sizeof(std::uint16_t);
      d->short_head_.q4_nibbles = DeviceBuffer(nb);
      d->short_head_.q4_scales = DeviceBuffer(sb);
      w_bytes += nb + sb;
    } else if (use_fp8_head) {
      const std::size_t wb = static_cast<std::size_t>(cap_rows) * kHidden;
      const std::size_t sb = static_cast<std::size_t>(cap_rows) * sizeof(float);
      d->short_head_.fp8_weights = DeviceBuffer(wb);
      d->short_head_.fp8_scales = DeviceBuffer(sb);
      w_bytes += wb + sb;
    } else {
      d->short_head_.act_weights.resize(static_cast<std::size_t>(cap_rows) * kHidden);
      w_bytes += d->short_head_.act_weights.size() * sizeof(std::uint16_t);
    }
    for (int i = 0; i < d->short_K_; ++i) {
      copy_target_unembed_row(tw, list[static_cast<std::size_t>(i)], d->short_head_, i);
    }
    if (use_q4_head) {
      d->short_head_.q4_nibbles.flush_host_writes(static_cast<std::size_t>(d->short_K_) * (kHidden / 2));
      d->short_head_.q4_scales.flush_host_writes(static_cast<std::size_t>(d->short_K_) * (kHidden / 32) * sizeof(std::uint16_t));
    } else if (use_fp8_head) {
      d->short_head_.fp8_weights.flush_host_writes(static_cast<std::size_t>(d->short_K_) * kHidden);
      d->short_head_.fp8_scales.flush_host_writes(static_cast<std::size_t>(d->short_K_) * sizeof(float));
    }
  }

  // 7. Precompute normalized mask_embed from target's embedding table + embed_norm
  {
    const PortableWeights& tw = target.weights();
    d->mask_embed_f32_.resize(kHidden);
    if (tw.embed_is_q4) {
      const std::uint8_t* row_q4 =
          tw.embed_q4.data() + static_cast<std::size_t>(d->mask_token_id_) * model::EMBED_Q4_ROW_BYTES;
      ops::decode_q4_0_row(row_q4, kHidden, d->mask_embed_f32_.data());
    } else {
      const std::uint16_t* row16 = tw.embed_act.data() + static_cast<std::size_t>(d->mask_token_id_) * kHidden;
      for (int c = 0; c < kHidden; ++c) d->mask_embed_f32_[c] = detail::act_to_float(row16[c]);
    }
    float ss = 0.0f;
    for (int c = 0; c < kHidden; ++c) ss += d->mask_embed_f32_[c] * d->mask_embed_f32_[c];
    const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(kHidden) + model::EPS);
    for (int c = 0; c < kHidden; ++c) {
      d->mask_embed_f32_[c] = detail::act_round(d->mask_embed_f32_[c] * rinv * tw.embed_norm[c]);
    }
  }

  // 8. Allocate KV caches (either global FP8 archive for #1034 thermal mode or local 2048 ring for stock)
  std::size_t kv_bytes = 0;
  for (int l = 0; l < kLayers; ++l) {
    Layer& L = d->layers_[static_cast<std::size_t>(l)];
    if (d->thermal_budget_pages_ > 0) {
      const std::size_t gbytes = static_cast<std::size_t>(d->ctx_) * kKvDim;
      L.k_global_fp8.assign(gbytes, 0u);
      L.v_global_fp8.assign(gbytes, 0u);
      kv_bytes += 2u * gbytes;
    } else {
      L.k_local.assign(static_cast<std::size_t>(kWindow) * kKvDim, 0u);
      L.v_local.assign(static_cast<std::size_t>(kWindow) * kKvDim, 0u);
      L.ctx_pos.assign(static_cast<std::size_t>(kWindow), -1);
      kv_bytes += static_cast<std::size_t>(kWindow) * kKvDim * 4u + static_cast<std::size_t>(kWindow) * 4u;
    }
  }

  d->resident_weight_bytes_ = w_bytes;
  d->resident_kv_bytes_ = kv_bytes;
  return d;
}

std::unique_ptr<PortableDFlash2Drafter> PortableDFlash2Drafter::create_scripted_for_test(
    int vocab_size,
    std::function<std::array<std::int32_t, kGamma>(std::int32_t, int)> draft_fn) {
  if (vocab_size <= 0 || !draft_fn) {
    throw std::invalid_argument("PortableDFlash2Drafter::create_scripted_for_test: invalid args");
  }
  auto d = std::unique_ptr<PortableDFlash2Drafter>(new PortableDFlash2Drafter());
  d->vocab_size_ = vocab_size;
  d->scripted_draft_fn_ = std::move(draft_fn);
  return d;
}

void PortableDFlash2Drafter::reset() {
  if (scripted_draft_fn_) {
    length_ = 0;
    return;
  }
  for (Layer& L : layers_) {
    if (!L.ctx_pos.empty()) std::fill(L.ctx_pos.begin(), L.ctx_pos.end(), -1);
  }
  for (int i = 0; i < short_E_; ++i) {
    const int tok = short_map_[static_cast<std::size_t>(short_K_ + i)];
    if (tok >= 0 && tok < static_cast<int>(short_in_.size())) short_in_[static_cast<std::size_t>(tok)] = 0u;
    short_map_[static_cast<std::size_t>(short_K_ + i)] = -1;
  }
  short_E_ = 0;
  length_ = 0;
}

void PortableDFlash2Drafter::note_tokens(std::span<const std::int32_t> ids) {
  if (scripted_draft_fn_) return;
  const PortableWeights& tw = target_->weights();
  const int V = vocab_size_;
  const int start_E = short_E_;
  for (std::int32_t t : ids) {
    if (t >= 0 && t < V && !short_in_[static_cast<std::size_t>(t)] && short_E_ < kContextRows) {
      short_in_[static_cast<std::size_t>(t)] = 1u;
      const int dst_row = short_K_ + short_E_;
      short_map_[static_cast<std::size_t>(dst_row)] = t;
      copy_target_unembed_row(tw, t, short_head_, dst_row);
      ++short_E_;
    }
  }
  const int added = short_E_ - start_E;
  if (added <= 0) return;
  if (short_head_.is_q4) {
    const std::size_t nib_row = static_cast<std::size_t>(kHidden / 2);
    const std::size_t sc_row = static_cast<std::size_t>(kHidden / 32) * sizeof(std::uint16_t);
    short_head_.q4_nibbles.flush_host_writes(static_cast<std::size_t>(added) * nib_row,
                                             static_cast<std::size_t>(short_K_ + start_E) * nib_row);
    short_head_.q4_scales.flush_host_writes(static_cast<std::size_t>(added) * sc_row,
                                            static_cast<std::size_t>(short_K_ + start_E) * sc_row);
  } else if (short_head_.is_fp8) {
    short_head_.fp8_weights.flush_host_writes(static_cast<std::size_t>(added) * kHidden,
                                              static_cast<std::size_t>(short_K_ + start_E) * kHidden);
    short_head_.fp8_scales.flush_host_writes(static_cast<std::size_t>(added) * sizeof(float),
                                             static_cast<std::size_t>(short_K_ + start_E) * sizeof(float));
  }
}

void PortableDFlash2Drafter::run_linear(const PortableDenseMatrix& mat,
                                        const std::uint16_t* x_act,
                                        int M,
                                        float* out_f32,
                                        int active_rows) {
  const int rows = (active_rows > 0) ? active_rows : mat.rows;
  const std::size_t x_bytes = static_cast<std::size_t>(M) * mat.cols * sizeof(std::uint16_t);
  const std::size_t y_bytes = static_cast<std::size_t>(M) * rows * sizeof(float);
  if (mat.is_q4 || mat.is_fp8) {
    if (d_x_act_.bytes < x_bytes) d_x_act_ = DeviceBuffer(x_bytes);
    if (d_y_f32_.bytes < y_bytes) d_y_f32_ = DeviceBuffer(y_bytes);
    std::memcpy(d_x_act_.p, x_act, x_bytes);
    d_x_act_.flush_host_writes(x_bytes);
    if (mat.is_q4) {
      ops::Q4RowGemvDesc desc;
      desc.M = M;
      desc.rows = rows;
      desc.cols = mat.cols;
      desc.x_stride = mat.cols;
      desc.k_stride = mat.cols;
      desc.y_stride = rows;
      desc.input_dtype = kActDType;
      desc.output_dtype = DType::FP32;
      desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
      ops::Q4RowGemvArgs args{d_x_act_.p, mat.q4_nibbles.p,
                              static_cast<const std::uint16_t*>(mat.q4_scales.p), d_y_f32_.p};
      ops::run_q4_row_gemv(desc, args, stream_.handle());
    } else {
      ops::Fp8RowGemvDesc desc;
      desc.M = M;
      desc.rows = rows;
      desc.cols = mat.cols;
      desc.x_stride = mat.cols;
      desc.k_stride = mat.cols;
      desc.y_stride = rows;
      desc.input_dtype = kActDType;
      desc.output_dtype = DType::FP32;
      desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
      ops::Fp8RowGemvArgs args{d_x_act_.p, mat.fp8_weights.p,
                               static_cast<const float*>(mat.fp8_scales.p), d_y_f32_.p};
      ops::run_fp8_row_gemv(desc, args, stream_.handle());
    }
    stream_.synchronize();
    d_y_f32_.invalidate_host_reads(y_bytes);
    std::memcpy(out_f32, d_y_f32_.p, y_bytes);
  } else {
    for (int m = 0; m < M; ++m) {
      const std::uint16_t* xm = x_act + static_cast<std::size_t>(m) * mat.cols;
      float* ym = out_f32 + static_cast<std::size_t>(m) * rows;
      for (int r = 0; r < rows; ++r) {
        const std::uint16_t* wr = mat.act_weights.data() + static_cast<std::size_t>(r) * mat.cols;
        float s = 0.0f;
        for (int c = 0; c < mat.cols; ++c) s += detail::act_to_float(xm[c]) * detail::act_to_float(wr[c]);
        ym[r] = detail::act_round(s);
      }
    }
  }
}

void PortableDFlash2Drafter::read_codebook_row(std::uint64_t base_off, std::int32_t tok, float out_256[kRank]) const {
  std::uint16_t raw[kRank];
  const std::uint64_t off = base_off + static_cast<std::uint64_t>(tok) * kRank * sizeof(std::uint16_t);
  std::size_t done = 0;
  while (done < sizeof(raw)) {
    const ssize_t n = ::pread(cb_fd_, reinterpret_cast<std::uint8_t*>(raw) + done, sizeof(raw) - done,
                              static_cast<off_t>(off + done));
    if (n <= 0) throw std::runtime_error("DFlash2: codebook pread failed");
    done += static_cast<std::size_t>(n);
  }
  for (int i = 0; i < kRank; ++i) out_256[i] = bf16_to_f32(raw[i]);
}

void PortableDFlash2Drafter::commit_taps(const std::uint16_t* taps_act, int n, int start) {
  if (n <= 0) return;
  if (scripted_draft_fn_) {
    length_ = start + n;
    return;
  }
  constexpr int kChunk = 64;
  std::vector<float> fc_out;
  std::vector<std::uint16_t> ctx_c;
  std::vector<float> kv_all;

  for (int r0 = 0; r0 < n; r0 += kChunk) {
    const int k = std::min(kChunk, n - r0);
    fc_out.resize(static_cast<std::size_t>(k) * kHidden);
    ctx_c.resize(static_cast<std::size_t>(k) * kHidden);
    kv_all.resize(static_cast<std::size_t>(k) * kLayers * 2u * kKvDim);

    run_linear(fc_, taps_act + static_cast<std::size_t>(r0) * 4u * kHidden, k, fc_out.data());
    for (int r = 0; r < k; ++r) {
      rmsnorm_row_to_act(fc_out.data() + static_cast<std::size_t>(r) * kHidden, hidden_norm_.data(), kHidden,
                         ctx_c.data() + static_cast<std::size_t>(r) * kHidden);
    }
    run_linear(wkv_all_, ctx_c.data(), k, kv_all.data());

    for (int r = 0; r < k; ++r) {
      const int pos = start + r0 + r;
      const float* row_all = kv_all.data() + static_cast<std::size_t>(r) * kLayers * 2u * kKvDim;
      for (int l = 0; l < kLayers; ++l) {
        Layer& L = layers_[static_cast<std::size_t>(l)];
        const float* kl_src = row_all + static_cast<std::size_t>(l) * 2u * kKvDim;
        const float* vl_src = kl_src + kKvDim;
        float k_head[kHeadDim];
        if (thermal_budget_pages_ > 0) {
          const int gslot = pos % ctx_;
          std::uint8_t* kdst = L.k_global_fp8.data() + static_cast<std::size_t>(gslot) * kKvDim;
          std::uint8_t* vdst = L.v_global_fp8.data() + static_cast<std::size_t>(gslot) * kKvDim;
          for (int g = 0; g < kKvHeads; ++g) {
            rmsnorm_head_f32(kl_src + g * kHeadDim, L.k_norm.data(), k_head);
            if (!compact_rope_) apply_rope_head_inplace(k_head, pos, inv_freq_.data());
            for (int d = 0; d < kHeadDim; ++d) {
              kdst[g * kHeadDim + d] = detail::float_to_fp8_e4m3fn_sat(k_head[d]);
              vdst[g * kHeadDim + d] = detail::float_to_fp8_e4m3fn_sat(vl_src[g * kHeadDim + d]);
            }
          }
        } else {
          const int slot = pos % kWindow;
          std::uint16_t* kdst = L.k_local.data() + static_cast<std::size_t>(slot) * kKvDim;
          std::uint16_t* vdst = L.v_local.data() + static_cast<std::size_t>(slot) * kKvDim;
          for (int g = 0; g < kKvHeads; ++g) {
            rmsnorm_head_f32(kl_src + g * kHeadDim, L.k_norm.data(), k_head);
            apply_rope_head_inplace(k_head, pos, inv_freq_.data());
            for (int d = 0; d < kHeadDim; ++d) {
              kdst[g * kHeadDim + d] = detail::float_to_act(k_head[d]);
              vdst[g * kHeadDim + d] = detail::float_to_act(vl_src[g * kHeadDim + d]);
            }
          }
          L.ctx_pos[static_cast<std::size_t>(slot)] = pos;
        }
      }
    }
  }
  length_ = start + n;
}

std::array<std::int32_t, PortableDFlash2Drafter::kGamma> PortableDFlash2Drafter::draft(
    std::int32_t anchor_token,
    int P,
    std::span<const float> thermal_heat) {
  if (scripted_draft_fn_) {
    return scripted_draft_fn_(anchor_token, P);
  }
  const PortableWeights& tw = target_->weights();
  const auto& fp8_lut = df2_fp8_lut();

  // 1. Seed block input rows: row 0 = normalized anchor embed, rows 1..7 = mask_embed
  std::vector<float> res(static_cast<std::size_t>(kBlock) * kHidden);
  if (tw.embed_is_q4) {
    const std::uint8_t* row_q4 =
        tw.embed_q4.data() + static_cast<std::size_t>(anchor_token) * model::EMBED_Q4_ROW_BYTES;
    ops::decode_q4_0_row(row_q4, kHidden, res.data());
  } else {
    const std::uint16_t* row16 = tw.embed_act.data() + static_cast<std::size_t>(anchor_token) * kHidden;
    for (int c = 0; c < kHidden; ++c) res[c] = detail::act_to_float(row16[c]);
  }
  {
    float ss = 0.0f;
    for (int c = 0; c < kHidden; ++c) ss += res[c] * res[c];
    const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(kHidden) + model::EPS);
    for (int c = 0; c < kHidden; ++c) {
      res[c] = detail::act_round(res[c] * rinv * tw.embed_norm[c]);
    }
  }
  for (int r = 1; r < kBlock; ++r) {
    std::memcpy(res.data() + static_cast<std::size_t>(r) * kHidden, mask_embed_f32_.data(),
                static_cast<std::size_t>(kHidden) * sizeof(float));
  }

  std::vector<std::uint16_t> xn(static_cast<std::size_t>(kBlock) * kHidden);
  for (int r = 0; r < kBlock; ++r) {
    rmsnorm_row_to_act(res.data() + static_cast<std::size_t>(r) * kHidden, layers_[0].in_norm.data(), kHidden,
                       xn.data() + static_cast<std::size_t>(r) * kHidden);
  }

  // 2. Thermal page selection (#1034 Hook B)
  std::vector<std::int32_t> active_pages;
  const int budget_keys = thermal_budget_pages_ * kThermalPage;
  const int compact_budget = (thermal_budget_pages_ > 0 && compact_rope_) ? budget_keys : 0;
  std::vector<float> compact_cos;
  std::vector<float> compact_sin;
  if (thermal_budget_pages_ > 0) {
    const int win_lim = window_only_ ? kWindow : ctx_;
    active_pages = select_thermal_pages(thermal_heat, P, ctx_, thermal_budget_pages_, thermal_sink_pages_,
                                        thermal_recent_pages_, win_lim, false);
    if (compact_rope_ && P > budget_keys) {
      compact_cos.resize(static_cast<std::size_t>(budget_keys) * (kHeadDim / 2));
      compact_sin.resize(static_cast<std::size_t>(budget_keys) * (kHeadDim / 2));
      for (int vp = 0; vp < budget_keys; ++vp) {
        const float fvp = static_cast<float>(vp);
        for (int i = 0; i < kHeadDim / 2; ++i) {
          const float ang = fvp * inv_freq_[static_cast<std::size_t>(i)];
          compact_cos[static_cast<std::size_t>(vp) * (kHeadDim / 2) + i] = std::cos(ang);
          compact_sin[static_cast<std::size_t>(vp) * (kHeadDim / 2) + i] = std::sin(ang);
        }
      }
    }
  }

  // Reusable layer scratch
  std::vector<float> dyn(static_cast<std::size_t>(kBlock) * kConvProjRows);
  std::vector<std::uint16_t> conv_in(static_cast<std::size_t>(kBlock) * kHidden);
  std::vector<float> qkv_out(static_cast<std::size_t>(kBlock) * kQkvRows);
  std::vector<float> q_buf(static_cast<std::size_t>(kBlock) * kQDim);
  std::vector<float> k_blk(static_cast<std::size_t>(kBlock) * kKvDim);
  std::vector<float> v_blk(static_cast<std::size_t>(kBlock) * kKvDim);
  std::vector<std::uint16_t> attn_o(static_cast<std::size_t>(kBlock) * kQDim);
  std::vector<float> delta(static_cast<std::size_t>(kBlock) * kHidden);
  std::vector<float> gu_out(static_cast<std::size_t>(kBlock) * 2u * kInter);
  std::vector<std::uint16_t> mlp_act(static_cast<std::size_t>(kBlock) * kInter);

  int nw = cfg_.num_threads > 0 ? cfg_.num_threads : static_cast<int>(std::thread::hardware_concurrency());
  nw = std::clamp(nw > 0 ? nw : 4, 1, kKvHeads);

  // 3. Five DFlash2 sliding/thermal attention + dynamic conv + SwiGLU layers
  for (int l = 0; l < kLayers; ++l) {
    const Layer& L = layers_[static_cast<std::size_t>(l)];

    // 3a. Attention dynamic causal conv prepare + QKV projection
    run_linear(L.attn_conv_proj, xn.data(), kBlock, dyn.data());
    df2_conv_prepare(xn.data(), L.attn_conv_base.data(), dyn.data(), kBlock, conv_in.data());
    run_linear(L.qkv, conv_in.data(), kBlock, qkv_out.data());

    // 3b. Q/K RMSNorm + RoPE (with compact virtual position matching dflash2.cu:336-339)
    for (int r = 0; r < kBlock; ++r) {
      int pos_r = P + r;
      if (compact_budget > 0 && P > compact_budget) {
        const int rem = ((P - 1) & 15) + 1;
        pos_r = (compact_budget - 16) + rem + r;
      }
      const float* row = qkv_out.data() + static_cast<std::size_t>(r) * kQkvRows;
      for (int h = 0; h < kHeads; ++h) {
        float* qdst = q_buf.data() + (static_cast<std::size_t>(r) * kHeads + h) * kHeadDim;
        rmsnorm_head_f32(row + h * kHeadDim, L.q_norm.data(), qdst);
        apply_rope_head_inplace(qdst, pos_r, inv_freq_.data());
      }
      for (int g = 0; g < kKvHeads; ++g) {
        float* kdst = k_blk.data() + (static_cast<std::size_t>(r) * kKvHeads + g) * kHeadDim;
        rmsnorm_head_f32(row + kQDim + g * kHeadDim, L.k_norm.data(), kdst);
        apply_rope_head_inplace(kdst, pos_r, inv_freq_.data());
        std::memcpy(v_blk.data() + (static_cast<std::size_t>(r) * kKvHeads + g) * kHeadDim,
                    row + kQDim + kKvDim + g * kHeadDim, static_cast<std::size_t>(kHeadDim) * sizeof(float));
      }
    }

    // 3c. Bidirectional block attention across 8 KV heads (QH = 4 query heads/KV head x 8 block rows = 32 queries)
    auto run_kv_heads = [&](int g0, int g1) {
      constexpr int QH = kHeads / kKvHeads;  // 4
      constexpr int NQ = QH * kBlock;        // 32
      float row_max[NQ];
      float row_sum[NQ];
      float oacc[NQ][kHeadDim];
      float k_vec[kHeadDim];
      float v_vec[kHeadDim];

      for (int g = g0; g < g1; ++g) {
        for (int q = 0; q < NQ; ++q) {
          row_max[q] = kNegInf;
          row_sum[q] = 0.0f;
          std::fill(oacc[q], oacc[q] + kHeadDim, 0.0f);
        }

        auto attend_key_all_queries = [&](const float* kv, const float* vv) {
          for (int hh = 0; hh < QH; ++hh) {
            const int h = g * QH + hh;
            for (int r = 0; r < kBlock; ++r) {
              const int qi = hh * kBlock + r;
              const float* qr = q_buf.data() + (static_cast<std::size_t>(r) * kHeads + h) * kHeadDim;
              const float s = dot_f32_128(qr, kv) * kInvSqrtHeadDim;
              if (s > row_max[qi]) {
                const float alpha = (row_max[qi] == kNegInf) ? 0.0f : std::exp(row_max[qi] - s);
                row_sum[qi] *= alpha;
                scale_f32_128(oacc[qi], alpha);
                row_max[qi] = s;
              }
              const float w = std::exp(s - row_max[qi]);
              row_sum[qi] += w;
              axpy_f32_128(oacc[qi], w, vv);
            }
          }
        };

        if (thermal_budget_pages_ > 0) {
          const bool use_compact_tbl = compact_rope_ && (P > budget_keys);
          for (int pi = 0; pi < thermal_budget_pages_; ++pi) {
            const int page_id = active_pages[static_cast<std::size_t>(pi)];
            if (page_id < 0) continue;
            const int t0 = pi * kThermalPage;
            for (int kl = 0; kl < kThermalPage; ++kl) {
              const int kp = page_id * kThermalPage + kl;
              if (kp >= P) break;
              const int phys = kp % ctx_;
              const std::uint8_t* kr = L.k_global_fp8.data() + (static_cast<std::size_t>(phys) * kKvHeads + g) * kHeadDim;
              const std::uint8_t* vr = L.v_global_fp8.data() + (static_cast<std::size_t>(phys) * kKvHeads + g) * kHeadDim;
              for (int d = 0; d < kHeadDim; ++d) {
                k_vec[d] = fp8_lut[kr[d]];
                v_vec[d] = fp8_lut[vr[d]];
              }
              if (compact_rope_) {
                if (use_compact_tbl) {
                  const int vp = t0 + kl;
                  apply_rope_head_tbl_inplace(
                      k_vec, compact_cos.data() + static_cast<std::size_t>(vp) * (kHeadDim / 2),
                      compact_sin.data() + static_cast<std::size_t>(vp) * (kHeadDim / 2));
                } else {
                  apply_rope_head_inplace(k_vec, kp, inv_freq_.data());
                }
              }
              attend_key_all_queries(k_vec, v_vec);
            }
          }
        } else {
          // Stock 2048 local sliding window
          for (int slot = 0; slot < kWindow; ++slot) {
            const int kp = L.ctx_pos[static_cast<std::size_t>(slot)];
            if (kp < 0 || kp >= P) continue;
            const std::uint16_t* kr = L.k_local.data() + (static_cast<std::size_t>(slot) * kKvHeads + g) * kHeadDim;
            const std::uint16_t* vr = L.v_local.data() + (static_cast<std::size_t>(slot) * kKvHeads + g) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
              k_vec[d] = detail::act_to_float(kr[d]);
              v_vec[d] = detail::act_to_float(vr[d]);
            }
            for (int hh = 0; hh < QH; ++hh) {
              const int h = g * QH + hh;
              for (int r = 0; r < kBlock; ++r) {
                if ((P + r) - kp >= kWindow) continue;
                const int qi = hh * kBlock + r;
                const float* qr = q_buf.data() + (static_cast<std::size_t>(r) * kHeads + h) * kHeadDim;
                const float s = dot_f32_128(qr, k_vec) * kInvSqrtHeadDim;
                if (s > row_max[qi]) {
                  const float alpha = (row_max[qi] == kNegInf) ? 0.0f : std::exp(row_max[qi] - s);
                  row_sum[qi] *= alpha;
                  scale_f32_128(oacc[qi], alpha);
                  row_max[qi] = s;
                }
                const float w = std::exp(s - row_max[qi]);
                row_sum[qi] += w;
                axpy_f32_128(oacc[qi], w, v_vec);
              }
            }
          }
        }

        // Attend over the 8 bidirectional block keys
        for (int rb = 0; rb < kBlock; ++rb) {
          const float* kb = k_blk.data() + (static_cast<std::size_t>(rb) * kKvHeads + g) * kHeadDim;
          const float* vb = v_blk.data() + (static_cast<std::size_t>(rb) * kKvHeads + g) * kHeadDim;
          attend_key_all_queries(kb, vb);
        }

        // Write normalized attention outputs as ActT
        for (int hh = 0; hh < QH; ++hh) {
          const int h = g * QH + hh;
          for (int r = 0; r < kBlock; ++r) {
            const int qi = hh * kBlock + r;
            const float inv_l = (row_sum[qi] > 0.0f) ? (1.0f / row_sum[qi]) : 0.0f;
            std::uint16_t* dst = attn_o.data() + (static_cast<std::size_t>(r) * kHeads + h) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
              dst[d] = detail::float_to_act(oacc[qi][d] * inv_l);
            }
          }
        }
      }
    };

    if (nw > 1 && P >= 32) {
      std::vector<std::future<void>> futs;
      futs.reserve(static_cast<std::size_t>(nw));
      for (int tid = 0; tid < nw; ++tid) {
        const int g0 = (kKvHeads * tid) / nw;
        const int g1 = (kKvHeads * (tid + 1)) / nw;
        futs.push_back(std::async(std::launch::async, [&, g0, g1]() { run_kv_heads(g0, g1); }));
      }
      for (auto& fu : futs) fu.get();
    } else {
      run_kv_heads(0, kKvHeads);
    }

    // 3d. Output projection + dynamic causal conv finish + residual add + post_norm
    run_linear(L.wo, attn_o.data(), kBlock, delta.data());
    df2_conv_finish_add_rmsnorm(res.data(), delta.data(), L.attn_conv_base.data(), dyn.data(),
                                L.post_norm.data(), kBlock, xn.data());

    // 3e. MLP dynamic causal conv prepare + gate/up + SiLU*up + down + conv finish + next norm
    run_linear(L.mlp_conv_proj, xn.data(), kBlock, dyn.data());
    df2_conv_prepare(xn.data(), L.mlp_conv_base.data(), dyn.data(), kBlock, conv_in.data());
    run_linear(L.gate_up, conv_in.data(), kBlock, gu_out.data());
    for (int r = 0; r < kBlock; ++r) {
      const float* gate = gu_out.data() + static_cast<std::size_t>(r) * 2u * kInter;
      const float* up = gate + kInter;
      std::uint16_t* dst = mlp_act.data() + static_cast<std::size_t>(r) * kInter;
      for (int i = 0; i < kInter; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        dst[i] = detail::float_to_act(silu * up[i]);
      }
    }
    run_linear(L.w_down, mlp_act.data(), kBlock, delta.data());
    const float* next_norm = (l < kLayers - 1) ? layers_[static_cast<std::size_t>(l + 1)].in_norm.data() : final_norm_.data();
    df2_conv_finish_add_rmsnorm(res.data(), delta.data(), L.mlp_conv_base.data(), dyn.data(),
                                next_norm, kBlock, xn.data());
  }

  // 4. Shortlist head + exact top-16 + rank-256 left-to-right conditional path selector on rows 1..7
  const std::uint16_t* h_gamma = xn.data() + kHidden;
  const int active_short = short_K_ + short_E_;
  std::vector<float> base_logits(static_cast<std::size_t>(kGamma) * active_short);
  run_linear(short_head_, h_gamma, kGamma, base_logits.data(), active_short);

  std::vector<float> g_proj(static_cast<std::size_t>(kGamma) * kRank);
  run_linear(sel_proj_, h_gamma, kGamma, g_proj.data());

  float cand_val[kGamma][kTopK];
  std::int32_t cand_idx[kGamma][kTopK];
  for (int i = 0; i < kGamma; ++i) {
    const float* row = base_logits.data() + static_cast<std::size_t>(i) * active_short;
    std::array<std::pair<float, std::int32_t>, kTopK> top{};
    for (int k = 0; k < kTopK; ++k) top[k] = {kNegInf, std::numeric_limits<std::int32_t>::max()};
    for (int r = 0; r < active_short; ++r) {
      const float v = row[r];
      const std::int32_t tok = short_map_[static_cast<std::size_t>(r)];
      if (v > top[kTopK - 1].first || (v == top[kTopK - 1].first && tok < top[kTopK - 1].second)) {
        int pos = kTopK - 1;
        while (pos > 0 && (v > top[pos - 1].first || (v == top[pos - 1].first && tok < top[pos - 1].second))) {
          top[pos] = top[pos - 1];
          --pos;
        }
        top[pos] = {v, tok};
      }
    }
    for (int k = 0; k < kTopK; ++k) {
      cand_val[i][k] = top[k].first;
      cand_idx[i][k] = top[k].second;
    }
  }

  std::array<std::int32_t, kGamma> drafts{};
  std::int32_t prev = anchor_token;
  float pred_row[kRank];
  float pg[kRank];
  float succ_row[kRank];
  for (int i = 0; i < kGamma; ++i) {
    read_codebook_row(pred_cb_off_, prev, pred_row);
    const float* gi = g_proj.data() + static_cast<std::size_t>(i) * kRank;
    for (int d = 0; d < kRank; ++d) pg[d] = pred_row[d] * gi[d];

    int best_c = 0;
    float best_logit = kNegInf;
    for (int c = 0; c < kTopK; ++c) {
      read_codebook_row(succ_cb_off_, cand_idx[i][c], succ_row);
      float edge = 0.0f;
      for (int d = 0; d < kRank; ++d) edge += pg[d] * succ_row[d];
      float u = cand_val[i][c];
      if (!softcap_after_correction_ && softcap_ > 0.0f) {
        u = softcap_ * std::tanh(u / softcap_);
      }
      const float raw = u + edge;
      const float logit = (softcap_after_correction_ && softcap_ > 0.0f) ? (softcap_ * std::tanh(raw / softcap_)) : raw;
      if (logit > best_logit) {
        best_logit = logit;
        best_c = c;
      }
    }
    drafts[static_cast<std::size_t>(i)] = cand_idx[i][best_c];
    prev = drafts[static_cast<std::size_t>(i)];
  }
  return drafts;
}

SpecGenerateResult generate_speculative_greedy(
    PortableEngine& engine,
    PortableState& st,
    PortableDFlash2Drafter& drafter,
    std::span<const std::int32_t> prompt_tokens,
    int max_new_tokens,
    std::span<const std::int32_t> stop_ids,
    const SpecPrefillCache* prefill_cache,
    const model::StopChannelConfig& stop_channel,
    const model::LoopDetectorConfig& loop_guard) {
  if (prompt_tokens.empty()) throw std::invalid_argument("generate_speculative_greedy: empty prompt");
  if (max_new_tokens < 1) throw std::invalid_argument("generate_speculative_greedy: max_new_tokens < 1");
  auto elapsed_ms = [](std::chrono::steady_clock::time_point t0) -> double {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  model::StopChannelTracker stop_tracker(stop_channel);
  stop_tracker.prime(prompt_tokens);
  model::LoopDetectorConfig loop_cfg = loop_guard;
  loop_cfg.backend_supports_ban = false;
  loop_cfg.backend_supports_rollback = false;
  model::ExactTokenLoopDetector loop_det(loop_cfg);

  SpecGenerateResult res;
  res.prompt_tokens = static_cast<int>(prompt_tokens.size());
  res.tokens.reserve(static_cast<std::size_t>(max_new_tokens));
  auto check_loop = [&](std::int32_t tok) -> bool {
    if (!loop_cfg.enabled()) return false;
    const auto dec = loop_det.push(tok, model::LoopTokenContext{stop_tracker.in_thinking(), false, false});
    if (!dec.triggered) return false;
    ++res.loop_events;
    res.loop_witness = dec.witness;
    if (dec.should_stop) {
      res.stopped_by_loop = true;
      return true;
    }
    return false;
  };

  const int V = engine.weights().unpadded_vocab_size;
  std::vector<float> logits(static_cast<std::size_t>(V));
  std::vector<std::uint16_t> prompt_taps;

  if (prefill_cache != nullptr) {
    if (prefill_cache->state == nullptr) {
      throw std::invalid_argument("generate_speculative_greedy: prefill_cache->state is null");
    }
    const PortableState& cst = *prefill_cache->state;
    const std::size_t expected_taps =
        prompt_tokens.size() * 4u * static_cast<std::size_t>(PortableDFlash2Drafter::kHidden);
    if (cst.length != static_cast<int>(prompt_tokens.size())) {
      throw std::invalid_argument("generate_speculative_greedy: prefill_cache state length != prompt_tokens.size()");
    }
    if (cst.history_tokens.size() != prompt_tokens.size() ||
        !std::equal(prompt_tokens.begin(), prompt_tokens.end(), cst.history_tokens.begin())) {
      throw std::invalid_argument("generate_speculative_greedy: prefill_cache history_tokens != prompt_tokens");
    }
    if (cst.unpadded_vocab_size != V) {
      throw std::invalid_argument("generate_speculative_greedy: prefill_cache vocab size mismatch");
    }
    if (!cst.has_logits || cst.last_logits.size() != static_cast<std::size_t>(V)) {
      throw std::invalid_argument("generate_speculative_greedy: prefill_cache state missing valid last_logits");
    }
    if (cst.max_ctx < cst.length + max_new_tokens - 1) {
      throw std::invalid_argument("generate_speculative_greedy: prefill_cache max_ctx too small for max_new_tokens");
    }
    if (prefill_cache->taps_act.size() != expected_taps) {
      throw std::invalid_argument("generate_speculative_greedy: prefill_cache taps_act size mismatch");
    }
    st = cst;
    engine.invalidate_gpu_kv_cache();
    drafter.reset();
    std::memcpy(logits.data(), cst.last_logits.data(), static_cast<std::size_t>(V) * sizeof(float));
    drafter.note_tokens(prompt_tokens);
    const auto t_c0 = std::chrono::steady_clock::now();
    drafter.commit_taps(prefill_cache->taps_act.data(), static_cast<int>(prompt_tokens.size()), 0);
    res.commit_ms += elapsed_ms(t_c0);
    res.prefill_ms = prefill_cache->prefill_ms + res.commit_ms;
  } else {
    st.reset();
    engine.invalidate_gpu_kv_cache();
    drafter.reset();

    const auto t_pre0 = std::chrono::steady_clock::now();
    engine.prefill_with_taps(st, prompt_tokens, 0, logits.data(), &prompt_taps, /*track_thermal_heat=*/true);
    drafter.note_tokens(prompt_tokens);
    const auto t_c0 = std::chrono::steady_clock::now();
    drafter.commit_taps(prompt_taps.data(), static_cast<int>(prompt_tokens.size()), 0);
    res.commit_ms += elapsed_ms(t_c0);
    res.prefill_ms = elapsed_ms(t_pre0);
  }

  const std::int32_t tok0 = greedy_argmax(logits.data(), V);
  res.tokens.push_back(tok0);
  drafter.note_tokens(std::span<const std::int32_t>{&tok0, 1});
  if (stop_tracker.should_stop(tok0, stop_ids) || check_loop(tok0) ||
      static_cast<int>(res.tokens.size()) >= max_new_tokens) {
    res.generated_tokens = static_cast<int>(res.tokens.size());
    return res;
  }

  std::vector<float> all_logits(static_cast<std::size_t>(PortableDFlash2Drafter::kBlock) * V);
  std::vector<std::uint16_t> verify_taps(
      static_cast<std::size_t>(PortableDFlash2Drafter::kBlock) * 4u * PortableDFlash2Drafter::kHidden);
  PortableVerifySnapshot snap;

  const auto ec0 = engine.expert_cache_stats();
  const auto t_dec0 = std::chrono::steady_clock::now();
  while (static_cast<int>(res.tokens.size()) < max_new_tokens) {
    const int rem = max_new_tokens - static_cast<int>(res.tokens.size());
    const int M = std::min(PortableDFlash2Drafter::kBlock, rem);
    const std::int32_t anchor = res.tokens.back();
    const int P = st.length;

    std::array<std::int32_t, PortableDFlash2Drafter::kBlock> block{};
    block[0] = anchor;
    if (M > 1) {
      const auto t_d0 = std::chrono::steady_clock::now();
      const auto drafts = drafter.draft(anchor, P, st.thermal_heat);
      res.draft_ms += elapsed_ms(t_d0);
      for (int i = 0; i < M - 1; ++i) block[static_cast<std::size_t>(i + 1)] = drafts[static_cast<std::size_t>(i)];
    }

    const auto t_v0 = std::chrono::steady_clock::now();
    engine.verify_block(st, std::span<const std::int32_t>(block.data(), static_cast<std::size_t>(M)), P,
                        all_logits.data(), verify_taps.data(), snap, /*track_thermal_heat=*/true, &res.verify_stages);
    res.verify_ms += elapsed_ms(t_v0);

    int acc = 0;
    std::int32_t next_tok = greedy_argmax(all_logits.data(), V);
    bool next_is_stop = stop_tracker.should_stop(next_tok, stop_ids) || check_loop(next_tok);
    // Stop advancing the accepted prefix as soon as a stop token or exact loop is detected so tokens
    // after it are rolled back cleanly and never remain committed in target state.
    while (acc < M - 1 && !next_is_stop && next_tok == block[static_cast<std::size_t>(acc + 1)]) {
      ++acc;
      next_tok = greedy_argmax(all_logits.data() + static_cast<std::size_t>(acc) * V, V);
      next_is_stop = stop_tracker.should_stop(next_tok, stop_ids) || check_loop(next_tok);
    }

    const int n_keep = acc + 1;
    const float* kept_last_logits = all_logits.data() + static_cast<std::size_t>(n_keep - 1) * V;
    if (n_keep < M) {
      const auto t_rb0 = std::chrono::steady_clock::now();
      engine.rollback_verify(st, snap, n_keep, kept_last_logits);
      res.rollback_ms += elapsed_ms(t_rb0);
    }

    ++res.rounds;
    res.accepted_drafts += acc;

    std::vector<std::int32_t> newly_emitted;
    newly_emitted.reserve(static_cast<std::size_t>(n_keep));
    for (int i = 0; i < acc; ++i) {
      const std::int32_t tok = block[static_cast<std::size_t>(i + 1)];
      res.tokens.push_back(tok);
      newly_emitted.push_back(tok);
    }
    res.tokens.push_back(next_tok);
    newly_emitted.push_back(next_tok);

    if (next_is_stop || static_cast<int>(res.tokens.size()) >= max_new_tokens) {
      break;
    }

    drafter.note_tokens(newly_emitted);
    const auto t_c1 = std::chrono::steady_clock::now();
    drafter.commit_taps(verify_taps.data(), n_keep, P);
    res.commit_ms += elapsed_ms(t_c1);
  }
  res.decode_ms = elapsed_ms(t_dec0);
  const auto ec1 = engine.expert_cache_stats();
  res.expert_hits = ec1.hits - ec0.hits;
  res.expert_misses = ec1.misses - ec0.misses;
  res.expert_disk_bytes = ec1.disk_read_bytes - ec0.disk_read_bytes;
  res.generated_tokens = static_cast<int>(res.tokens.size());
  // Decode throughput over the post-prefill tokens (tok0 was produced by prefill).
  const int decode_toks = std::max(0, res.generated_tokens - 1);
  res.decode_tok_s = (res.decode_ms > 0.0) ? (1000.0 * static_cast<double>(decode_toks) / res.decode_ms) : 0.0;
  res.tau = (res.rounds > 0) ? (static_cast<double>(decode_toks) / static_cast<double>(res.rounds)) : 0.0;
  return res;
}

}  // namespace ingine::portable
