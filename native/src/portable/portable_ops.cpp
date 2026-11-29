#include "portable/portable_ops.h"

#include "core/ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <thread>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace ingine::portable::detail {
namespace {

constexpr int H = model::HIDDEN;
constexpr int HQ = model::HEADS;
constexpr int HKV = model::KV_HEADS;
constexpr int D = model::HEAD_DIM;
constexpr int DREL = model::D_REL;
constexpr int EXT = model::REL_EXTENT;
constexpr int WIN = model::WINDOW;
constexpr int GQA = HQ / HKV;
constexpr int CONV_C = model::KV_DIM;
constexpr float kEps = model::EPS;
constexpr float kClipQk = 22.627416997969522f;
constexpr float kClipRel = 8.0f;
constexpr float kInvSqrt5 = 0.44721359549995793928f;
constexpr float kInvSqrtH = 1.0f / 48.0f;
constexpr float kInvSqrtD = 0.08838834764831844296f;
constexpr float kInv3 = 1.0f / 3.0f;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

float dot_f32(const float* a, const float* b, int n) noexcept {
#if defined(__aarch64__)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
#else
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
#endif
}

float sumsq_f32(const float* a, int n) noexcept {
#if defined(__aarch64__)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t v0 = vld1q_f32(a + i);
    const float32x4_t v1 = vld1q_f32(a + i + 4);
    acc0 = vfmaq_f32(acc0, v0, v0);
    acc1 = vfmaq_f32(acc1, v1, v1);
  }
  float ss = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; i < n; ++i) ss += a[i] * a[i];
  return ss;
#else
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += a[i] * a[i];
  return ss;
#endif
}

// Fast SIMD dot product between 16-bit ActT (BF16 or FP16) row and FP32 vector.
// Zero temporary host buffer allocation; exact BF16 shift-left-16 / FP16 conversion.
float dot_act_f32(const std::uint16_t* w_act, const float* x_f32, int n) noexcept {
#if defined(__aarch64__)
  if constexpr (!kActIsFP16) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
      const uint16x8_t w16 = vld1q_u16(w_act + i);
      const float32x4_t wf0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w16), 16));
      const float32x4_t wf1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w16), 16));
      acc0 = vfmaq_f32(acc0, wf0, vld1q_f32(x_f32 + i));
      acc1 = vfmaq_f32(acc1, wf1, vld1q_f32(x_f32 + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += act_to_float(w_act[i]) * x_f32[i];
    return sum;
  } else {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
      const uint16x8_t w16 = vld1q_u16(w_act + i);
      const float32x4_t wf0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w16)));
      const float32x4_t wf1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w16)));
      acc0 = vfmaq_f32(acc0, wf0, vld1q_f32(x_f32 + i));
      acc1 = vfmaq_f32(acc1, wf1, vld1q_f32(x_f32 + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += act_to_float(w_act[i]) * x_f32[i];
    return sum;
  }
#else
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) sum += act_to_float(w_act[i]) * x_f32[i];
  return sum;
#endif
}

void axpy_f32(float* dst, float alpha, const float* src, int n) noexcept {
#if defined(__aarch64__)
  const float32x4_t va = vdupq_n_f32(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), va, vld1q_f32(src + i)));
    vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), va, vld1q_f32(src + i + 4)));
  }
  for (; i < n; ++i) dst[i] += alpha * src[i];
#else
  for (int i = 0; i < n; ++i) dst[i] += alpha * src[i];
#endif
}

void axpy_act_f32(float* dst, float alpha, const std::uint16_t* src_act, int n) noexcept {
#if defined(__aarch64__)
  const float32x4_t va = vdupq_n_f32(alpha);
  if constexpr (!kActIsFP16) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
      const uint16x8_t v16 = vld1q_u16(src_act + i);
      const float32x4_t vf0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v16), 16));
      const float32x4_t vf1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v16), 16));
      vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), va, vf0));
      vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), va, vf1));
    }
    for (; i < n; ++i) dst[i] += alpha * act_to_float(src_act[i]);
  } else {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
      const uint16x8_t v16 = vld1q_u16(src_act + i);
      const float32x4_t vf0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(v16)));
      const float32x4_t vf1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(v16)));
      vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), va, vf0));
      vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), va, vf1));
    }
    for (; i < n; ++i) dst[i] += alpha * act_to_float(src_act[i]);
  }
#else
  for (int i = 0; i < n; ++i) dst[i] += alpha * act_to_float(src_act[i]);
#endif
}

void scale_f32(float* dst, float alpha, int n) noexcept {
#if defined(__aarch64__)
  const float32x4_t va = vdupq_n_f32(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), va));
    vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(dst + i + 4), va));
  }
  for (; i < n; ++i) dst[i] *= alpha;
#else
  for (int i = 0; i < n; ++i) dst[i] *= alpha;
#endif
}

inline float clip_factor(float ss, float threshold) noexcept {
  const float norm = std::sqrt(ss) + 1e-6f;
  return norm > threshold ? (threshold / norm) : 1.0f;
}

const std::array<float, 256>& fp8_lut() noexcept {
  static const std::array<float, 256> kLut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = ops::decode_fp8_e4m3fn(static_cast<std::uint8_t>(i));
    return t;
  }();
  return kLut;
}

std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

std::uint64_t random64(std::uint64_t seed, std::uint64_t counter, std::uint32_t row, std::uint32_t index) noexcept {
  const std::uint64_t k = splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ull));
  return splitmix64(k ^ ((static_cast<std::uint64_t>(row) << 32) | index));
}

int count_lz64(std::uint64_t k) noexcept {
  if (k == 0) return 64;
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_clzll(k);
#else
  int c = 0;
  while ((k & (1ull << 63)) == 0) {
    k <<= 1;
    ++c;
  }
  return c;
#endif
}

float gumbel_noise(std::uint64_t seed, std::uint64_t counter, std::uint32_t row, std::uint32_t index) noexcept {
  const std::uint64_t k = random64(seed, counter, row, index);
  const int z = std::min(count_lz64(k), 40);
  const float m = static_cast<float>(static_cast<std::uint32_t>(k >> (40 - z))) + (z == 40 ? 0.5f : 0.0f);
  const std::uint32_t exp_bits = static_cast<std::uint32_t>(127 - 24 - z) << 23;
  float scale = 0.0f;
  std::memcpy(&scale, &exp_bits, sizeof(scale));
  const float v = m * scale;
  const float e = v < 0.5f ? -std::log1p(-v) : -std::log(1.0f - v);
  return -std::log(e);
}

bool is_banned(int token, std::span<const std::int32_t> banned) noexcept {
  for (std::int32_t id : banned) {
    if (id == token) return true;
  }
  return false;
}

}  // namespace

std::uint8_t float_to_fp8_e4m3fn_sat(float x) noexcept {
  if (std::isnan(x)) return 0x7fu;
  const std::uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
  float ax = std::fabs(x);
  if (ax > 448.0f) ax = 448.0f;
  if (ax == 0.0f) return sign;

  // Subnormal range [0, 2^-6): 7 evenly spaced subnormals m * 2^-9, q=8 promotes to 0x08 (1.0 * 2^-6).
  if (ax < 0.015625f) {
    const float scaled = ax * 512.0f;
    int q = static_cast<int>(std::floor(scaled));
    const float rem = scaled - static_cast<float>(q);
    if (rem > 0.5f || (rem == 0.5f && (q & 1) != 0)) ++q;
    return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(q));
  }

  std::uint32_t w = 0;
  std::memcpy(&w, &ax, sizeof(w));
  const int exp_unbiased = static_cast<int>((w >> 23) & 0xffu) - 127;
  int e4 = exp_unbiased + 7;  // in [1..15]
  int m = static_cast<int>((w >> 20) & 0x7u);
  const std::uint32_t rem = w & 0xfffffu;
  if (rem > 0x80000u || (rem == 0x80000u && (m & 1) != 0)) {
    ++m;
    if (m == 8) {
      m = 0;
      ++e4;
    }
  }
  if (e4 > 15 || (e4 == 15 && m > 6)) {
    e4 = 15;
    m = 6;
  }
  return static_cast<std::uint8_t>(sign | (static_cast<std::uint32_t>(e4) << 3) | static_cast<std::uint32_t>(m));
}

void quantize_q4_0_kv_row(const float* in_1024, std::uint8_t* out_576, float* out_dequant_1024) noexcept {
  // Exact layout of attn.cu:826-852: [8 heads * 64B nibble pairs | 8 heads * 4 * 2B FP16 scales]
  std::memset(out_576, 0, model::KV_Q4_ROW_BYTES);
  std::uint8_t* scales_base = out_576 + model::KV_Q4_NIBBLE_BYTES;
  for (int g = 0; g < HKV; ++g) {
    const float* src_head = in_1024 + g * D;
    std::uint8_t* dst_nib = out_576 + g * 64;
    std::uint8_t* dst_sc = scales_base + g * 8;
    float* dq_head = out_dequant_1024 ? (out_dequant_1024 + g * D) : nullptr;
    for (int blk = 0; blk < 4; ++blk) {
      const float* bsrc = src_head + blk * 32;
      float bv[32];
      float mx = 0.0f;
      for (int i = 0; i < 32; ++i) {
        const float v = act_round(bsrc[i]);
        bv[i] = v;
        const float av = std::fabs(v);
        const float amx = std::fabs(mx);
        if (av > amx || (av == amx && v < mx)) mx = v;
      }
      const std::uint16_t d_bits = act::host_float_to_fp16_bits(mx * (-0.125f));
      std::memcpy(dst_sc + blk * 2, &d_bits, sizeof(d_bits));
      const float d_raw = act::host_fp16_bits_to_float(d_bits);
      const float d = std::isfinite(d_raw) ? d_raw : 0.0f;
      const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
      const float neg8d = -8.0f * d;
      for (int i = 0; i < 32; i += 2) {
        int q0 = static_cast<int>(std::lrintf(bv[i] * id));
        int q1 = static_cast<int>(std::lrintf(bv[i + 1] * id));
        q0 = std::clamp(q0, -8, 7) + 8;
        q1 = std::clamp(q1, -8, 7) + 8;
        dst_nib[(blk * 32 + i) / 2] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        if (dq_head) {
          dq_head[blk * 32 + i] = std::fmaf(static_cast<float>(q0), d, neg8d);
          dq_head[blk * 32 + i + 1] = std::fmaf(static_cast<float>(q1), d, neg8d);
        }
      }
    }
  }
}

void dequantize_q4_0_kv_row(const std::uint8_t* in_576, float* out_1024) noexcept {
  const std::uint8_t* scales_base = in_576 + model::KV_Q4_NIBBLE_BYTES;
  for (int g = 0; g < HKV; ++g) {
    const std::uint8_t* src_nib = in_576 + g * 64;
    const std::uint8_t* src_sc = scales_base + g * 8;
    float* dst = out_1024 + g * D;
    for (int blk = 0; blk < 4; ++blk) {
      std::uint16_t d_bits = 0;
      std::memcpy(&d_bits, src_sc + blk * 2, sizeof(d_bits));
      const float d_raw = act::host_fp16_bits_to_float(d_bits);
      const float d = std::isfinite(d_raw) ? d_raw : 0.0f;
      const float neg8d = -8.0f * d;
      for (int i = 0; i < 32; i += 2) {
        const std::uint8_t byte = src_nib[(blk * 32 + i) / 2];
        const std::uint32_t q0 = byte & 0x0fu;
        const std::uint32_t q1 = (byte >> 4) & 0x0fu;
        dst[blk * 32 + i] = std::fmaf(static_cast<float>(q0), d, neg8d);
        dst[blk * 32 + i + 1] = std::fmaf(static_cast<float>(q1), d, neg8d);
      }
    }
  }
}

void portable_mix(std::span<const float* const> blocks,
                  const float* base,
                  const float* write,
                  float* partial_out,
                  const float* queries,
                  int Q,
                  const float* norm_w,
                  int M,
                  std::uint16_t* out_act,
                  float* out_f32) noexcept {
  const int nblocks = static_cast<int>(blocks.size());
  const bool skip = (nblocks == 0 && Q == 1 && queries == nullptr);
  const int ns = nblocks + 1;
  float nw[H];
  float mixed[H];
  float stack_norm_states[6 * H];
  std::vector<float> heap_norm_states;
  float* norm_states = stack_norm_states;
  if (ns > 6) {
    heap_norm_states.resize(static_cast<std::size_t>(ns) * H);
    norm_states = heap_norm_states.data();
  }
  float stack_logits[16];
  float stack_weights[16];
  std::vector<float> heap_lw;
  float* logits = stack_logits;
  float* weights = stack_weights;
  if (ns > 16) {
    heap_lw.resize(static_cast<std::size_t>(ns) * 2u);
    logits = heap_lw.data();
    weights = heap_lw.data() + ns;
  }

  for (int m = 0; m < M; ++m) {
    const std::size_t row = static_cast<std::size_t>(m) * H;
    if (base && write) {
      for (int c = 0; c < H; ++c) nw[c] = base[row + c] + write[row + c];
    } else if (base) {
      std::memcpy(nw, base + row, H * sizeof(float));
    } else if (write) {
      std::memcpy(nw, write + row, H * sizeof(float));
    } else {
      std::memset(nw, 0, sizeof(nw));
    }
    if (partial_out) std::memcpy(partial_out + row, nw, H * sizeof(float));

    if (skip) {
      if (out_f32) std::memcpy(out_f32 + row, nw, H * sizeof(float));
      if (out_act) {
        const float ss = sumsq_f32(nw, H);
        const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(H) + kEps);
        for (int c = 0; c < H; ++c) {
          out_act[row + c] = float_to_act(nw[c] * rinv * norm_w[c]);
        }
      }
      continue;
    }

    for (int i = 0; i < nblocks; ++i) {
      const float* blk = blocks[i] + row;
      const float ss = sumsq_f32(blk, H);
      const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(H) + kEps);
      float* dst = norm_states + static_cast<std::size_t>(i) * H;
      for (int c = 0; c < H; ++c) dst[c] = blk[c] * rinv;
    }
    {
      const float ss = sumsq_f32(nw, H);
      const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(H) + kEps);
      float* dst = norm_states + static_cast<std::size_t>(nblocks) * H;
      for (int c = 0; c < H; ++c) dst[c] = nw[c] * rinv;
    }

    for (int q = 0; q < Q; ++q) {
      const float* qv = queries + static_cast<std::size_t>(q) * H;
      float mx = kNegInf;
      for (int i = 0; i < ns; ++i) {
        const float* st_norm = norm_states + static_cast<std::size_t>(i) * H;
        logits[i] = dot_f32(qv, st_norm, H) * kInvSqrtH;
        mx = std::max(mx, logits[i]);
      }
      float den = 0.0f;
      for (int i = 0; i < ns; ++i) {
        logits[i] = std::exp(logits[i] - mx);
        den += logits[i];
      }
      for (int i = 0; i < ns; ++i) weights[i] = logits[i] / den;

      std::memset(mixed, 0, sizeof(mixed));
      for (int i = 0; i < ns; ++i) {
        axpy_f32(mixed, weights[i], norm_states + static_cast<std::size_t>(i) * H, H);
      }

      const std::size_t q_off = (static_cast<std::size_t>(q) * M + m) * H;
      if (out_f32) std::memcpy(out_f32 + q_off, mixed, H * sizeof(float));
      if (out_act) {
        const float ss = sumsq_f32(mixed, H);
        const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(H) + kEps);
        const float* nw_q = norm_w + static_cast<std::size_t>(q) * H;
        for (int c = 0; c < H; ++c) {
          out_act[q_off + c] = float_to_act(mixed[c] * rinv * nw_q[c]);
        }
      }
    }
  }
}

void portable_message_gates(const float* h,
                            bool h_shared,
                            const float* msg,
                            int G,
                            int M,
                            const std::uint16_t* w_down,
                            const std::uint16_t* w_forget16,
                            const std::uint16_t* w_gain16,
                            const float* norm_w,
                            std::uint16_t* out_act,
                            ParallelForFn pfor,
                            void* pfor_ctx) noexcept {
  constexpr int kRank = model::GATE_RANK;
  auto run_one_gate = [&](int g) {
    float cat_f32[2 * H];
    float g_vec[kRank];
    float gated[H];
    const float* hg_base = h + (h_shared ? 0u : static_cast<std::size_t>(g) * M * H);
    const float* mg_base = msg + static_cast<std::size_t>(g) * M * H;
    const std::uint16_t* wd_g = w_down + static_cast<std::size_t>(g) * kRank * (2 * H);
    const std::uint16_t* wf_g = w_forget16 + static_cast<std::size_t>(g) * H * kRank;
    const std::uint16_t* wn_g = w_gain16 + static_cast<std::size_t>(g) * H * kRank;
    const float* norm_g = norm_w + static_cast<std::size_t>(g) * H;
    std::uint16_t* out_g = out_act + static_cast<std::size_t>(g) * M * H;

    for (int m = 0; m < M; ++m) {
      const float* hm = hg_base + static_cast<std::size_t>(m) * H;
      const float* mm = mg_base + static_cast<std::size_t>(m) * H;
      const float rh = 1.0f / std::sqrt(sumsq_f32(hm, H) / static_cast<float>(H) + kEps);
      const float rm = 1.0f / std::sqrt(sumsq_f32(mm, H) / static_cast<float>(H) + kEps);
      for (int c = 0; c < H; ++c) {
        cat_f32[c] = act_round(hm[c] * rh);
        cat_f32[H + c] = act_round(mm[c] * rm);
      }
      for (int r = 0; r < kRank; ++r) {
        const std::uint16_t* wr = wd_g + static_cast<std::size_t>(r) * (2 * H);
        g_vec[r] = act_round(dot_act_f32(wr, cat_f32, 2 * H));
      }
      if (G == 1 && pfor != nullptr) {
        struct RowCtx {
          const std::uint16_t* wf_g;
          const std::uint16_t* wn_g;
          const float* g_vec;
          const float* hm;
          const float* mm;
          float* gated;
        } rctx{wf_g, wn_g, g_vec, hm, mm, gated};
        pfor(pfor_ctx, 4, [](void* raw, int chunk) {
          const auto* rc = static_cast<const RowCtx*>(raw);
          const int c0 = (H * chunk) / 4;
          const int c1 = (H * (chunk + 1)) / 4;
          for (int c = c0; c < c1; ++c) {
            const float df = dot_act_f32(rc->wf_g + static_cast<std::size_t>(c) * model::GATE_RANK, rc->g_vec, model::GATE_RANK);
            const float dg = dot_act_f32(rc->wn_g + static_cast<std::size_t>(c) * model::GATE_RANK, rc->g_vec, model::GATE_RANK);
            rc->gated[c] = (1.0f - std::tanh(df)) * rc->hm[c] + std::tanh(dg) * rc->mm[c];
          }
        }, &rctx);
      } else {
        for (int c = 0; c < H; ++c) {
          const float df = dot_act_f32(wf_g + static_cast<std::size_t>(c) * kRank, g_vec, kRank);
          const float dg = dot_act_f32(wn_g + static_cast<std::size_t>(c) * kRank, g_vec, kRank);
          gated[c] = (1.0f - std::tanh(df)) * hm[c] + std::tanh(dg) * mm[c];
        }
      }
      const float r_out = 1.0f / std::sqrt(sumsq_f32(gated, H) / static_cast<float>(H) + kEps);
      std::uint16_t* out_m = out_g + static_cast<std::size_t>(m) * H;
      for (int c = 0; c < H; ++c) {
        out_m[c] = float_to_act(gated[c] * r_out * norm_g[c]);
      }
    }
  };

  if (G > 1 && pfor != nullptr) {
    struct GateCtx {
      decltype(run_one_gate)* fn;
    } gctx{&run_one_gate};
    pfor(pfor_ctx, G, [](void* raw, int g) { (*static_cast<GateCtx*>(raw)->fn)(g); }, &gctx);
  } else {
    for (int g = 0; g < G; ++g) run_one_gate(g);
  }
}

void portable_router(const std::uint16_t* xm_act,
                     int M,
                     int num_experts,
                     const std::uint16_t* w_bf16,
                     const float* bias,
                     std::int32_t* out_idx,
                     float* out_wts,
                     ParallelForFn pfor,
                     void* pfor_ctx) noexcept {
  const int top_k = std::min(model::TOP_K, num_experts);
  float xf[H];
  float stack_scores[256];
  float stack_biased[256];
  int stack_order[256];
  std::vector<float> heap_sb;
  std::vector<int> heap_ord;
  float* scores = stack_scores;
  float* biased = stack_biased;
  int* order = stack_order;
  if (num_experts > 256) {
    heap_sb.resize(static_cast<std::size_t>(num_experts) * 2u);
    heap_ord.resize(static_cast<std::size_t>(num_experts));
    scores = heap_sb.data();
    biased = heap_sb.data() + num_experts;
    order = heap_ord.data();
  }

  for (int m = 0; m < M; ++m) {
    const std::uint16_t* xr = xm_act + static_cast<std::size_t>(m) * H;
    for (int c = 0; c < H; ++c) xf[c] = act_to_float(xr[c]);

    if (pfor != nullptr && num_experts >= 32) {
      struct RouterCtx {
        const std::uint16_t* w_bf16;
        const float* xf;
        const float* bias;
        float* scores;
        float* biased;
        int* order;
        int num_experts;
      } rctx{w_bf16, xf, bias, scores, biased, order, num_experts};
      pfor(pfor_ctx, 4, [](void* raw, int chunk) {
        const auto* rc = static_cast<const RouterCtx*>(raw);
        const int e0 = (rc->num_experts * chunk) / 4;
        const int e1 = (rc->num_experts * (chunk + 1)) / 4;
        for (int e = e0; e < e1; ++e) {
          const std::uint16_t* wr = rc->w_bf16 + static_cast<std::size_t>(e) * H;
          const float logit = dot_act_f32(wr, rc->xf, H);
          const float s = 1.0f / (1.0f + std::exp(-logit));
          rc->scores[e] = s;
          rc->biased[e] = s + rc->bias[e];
          rc->order[e] = e;
        }
      }, &rctx);
    } else {
      for (int e = 0; e < num_experts; ++e) {
        const std::uint16_t* wr = w_bf16 + static_cast<std::size_t>(e) * H;
        const float logit = dot_act_f32(wr, xf, H);
        const float s = 1.0f / (1.0f + std::exp(-logit));
        scores[e] = s;
        biased[e] = s + bias[e];
        order[e] = e;
      }
    }

    std::partial_sort(order, order + top_k, order + num_experts, [&](int a, int b) {
      if (biased[a] != biased[b]) return biased[a] > biased[b];
      return a < b;
    });

    float s_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) s_sum += scores[order[k]];
    const float scale = model::ROUTE_SCALE / (s_sum + 1e-20f);
    for (int k = 0; k < model::TOP_K; ++k) {
      const int idx_k = (k < top_k) ? order[k] : 0;
      const float wts_k = (k < top_k) ? (scores[idx_k] * scale) : 0.0f;
      out_idx[m * model::TOP_K + k] = idx_k;
      out_wts[m * model::TOP_K + k] = wts_k;
    }
  }
}

void portable_attn_step(const PortableLayerWeights& layer,
                        int visit_idx,
                        PortableState& st,
                        const float* proj_f32,
                        int R,
                        int M,
                        int pos0,
                        std::uint16_t* out_act,
                        int num_threads,
                        ParallelForFn pfor,
                        void* pfor_ctx,
                        float* thermal_heat,
                        int thermal_max_pages,
                        int thermal_qpos_min,
                        int thermal_qpos_max) {
  const bool full = layer.full;
  const int full_slot = full ? st.full_slot(visit_idx) : -1;
  const int ring_idx = full ? -1 : model::RING_INDEX[visit_idx];

  // 1. Prepare Q, rel_logits, conv_k/v and stage new KV rows for all M tokens.
  // Use stack storage for M == 1 decode (zero heap allocations across all 48 layers/token!).
  float q_stack[HQ * D];
  float rel_stack[HQ * EXT];
  std::uint16_t k_ring_stack[CONV_C];
  std::uint16_t v_ring_stack[CONV_C];
  std::vector<float> q_heap;
  std::vector<float> rel_heap;
  std::vector<std::uint16_t> k_ring_heap;
  std::vector<std::uint16_t> v_ring_heap;
  float* q_data = q_stack;
  float* rel_data = rel_stack;
  std::uint16_t* k_ring_data = k_ring_stack;
  std::uint16_t* v_ring_data = v_ring_stack;
  if (M > 1) {
    q_heap.resize(static_cast<std::size_t>(M) * HQ * D);
    rel_heap.resize(static_cast<std::size_t>(M) * HQ * EXT);
    q_data = q_heap.data();
    rel_data = rel_heap.data();
    if (!full) {
      k_ring_heap.resize(static_cast<std::size_t>(M) * CONV_C);
      v_ring_heap.resize(static_cast<std::size_t>(M) * CONV_C);
      k_ring_data = k_ring_heap.data();
      v_ring_data = v_ring_heap.data();
    }
  }

  float* conv_k_st = st.conv_k_at(visit_idx);
  float* conv_v_st = st.conv_v_at(visit_idx);
  const auto& lut = fp8_lut();

  for (int m = 0; m < M; ++m) {
    const int p = pos0 + m;
    const float* pm = proj_f32 + static_cast<std::size_t>(m) * R;
    const float tau = full ? (1.0f + 0.1f * std::log(std::max(static_cast<float>(p + 1) / 8192.0f, 1.0f))) : 1.0f;

    // Q post-processing
    const float* pq = pm + model::SEG_BEGIN[model::SEG_Q];
    float* qm = q_data + static_cast<std::size_t>(m) * HQ * D;
    for (int h = 0; h < HQ; ++h) {
      const float* qh = pq + h * D;
      const float* qs = layer.q_scale.data() + h * D;
      float* dst = qm + h * D;
      float ss = 0.0f;
      for (int d = 0; d < D; ++d) {
        const float v = qh[d] * qs[d];
        dst[d] = v;
        ss += v * v;
      }
      const float cf = clip_factor(ss, kClipQk);
      for (int d = 0; d < D; ++d) {
        float y = act_round(dst[d] * cf);
        if (full) y = act_round(y * tau);
        dst[d] = y;
      }
    }

    // Rel post-processing & rel_logits
    const float* prel = pm + model::SEG_BEGIN[model::SEG_REL];
    float* rlm = rel_data + static_cast<std::size_t>(m) * HQ * EXT;
    float rel_tmp[HQ * DREL];
    for (int h = 0; h < HQ; ++h) {
      const float* rh = prel + h * DREL;
      const float* rs = layer.r_scale.data() + h * DREL;
      float ss = 0.0f;
      for (int j = 0; j < DREL; ++j) {
        const float v = rh[j] * rs[j];
        rel_tmp[h * DREL + j] = v;
        ss += v * v;
      }
      const float cf = clip_factor(ss, kClipRel);
      for (int j = 0; j < DREL; ++j) {
        float y = act_round(rel_tmp[h * DREL + j] * cf);
        if (full) y = act_round(y * tau);
        rel_tmp[h * DREL + j] = y;
      }
    }
    const int rel_extent_used = std::min(EXT, p + 1);
    const float* rp_base = layer.rel_proj_rounded.empty() ? nullptr : layer.rel_proj_rounded.data();
    float rp_tmp[DREL * EXT];
    if (rp_base == nullptr) {
      for (int j = 0; j < DREL; ++j) {
        const float* rp_src = layer.rel_proj.data() + static_cast<std::size_t>(j) * EXT;
        float* rp_dst = rp_tmp + static_cast<std::size_t>(j) * EXT;
        for (int d = 0; d < rel_extent_used; ++d) rp_dst[d] = act_round(rp_src[d]);
      }
      rp_base = rp_tmp;
    }
    for (int h = 0; h < HQ; ++h) {
      const float* rh = rel_tmp + h * DREL;
      float* out_rl = rlm + h * EXT;
      std::memset(out_rl, 0, static_cast<std::size_t>(rel_extent_used) * sizeof(float));
      for (int j = 0; j < DREL; ++j) {
        axpy_f32(out_rl, rh[j], rp_base + static_cast<std::size_t>(j) * EXT, rel_extent_used);
      }
      for (int d = 0; d < rel_extent_used; ++d) out_rl[d] = act_round(out_rl[d]);
    }

    // K / V conv + post-processing + cache write
    const float* pk = pm + model::SEG_BEGIN[model::SEG_K];
    const float* pv = pm + model::SEG_BEGIN[model::SEG_V];
    float k_new[CONV_C];
    float v_new[CONV_C];

    if (full) {
      const float* pk_dyn = pm + model::SEG_BEGIN[model::SEG_K_DYN];
      const float* pv_dyn = pm + model::SEG_BEGIN[model::SEG_V_DYN];
      for (int c = 0; c < CONV_C; ++c) {
        const int g = c / D;
        const float xk0 = pk[c];
        const float xv0 = pv[c];
        const float rk =
            (layer.k_static[0 * CONV_C + c] + pk_dyn[g * 4 + 0]) * xk0 +
            (layer.k_static[1 * CONV_C + c] + pk_dyn[g * 4 + 1]) * conv_k_st[2 * CONV_C + c] +
            (layer.k_static[2 * CONV_C + c] + pk_dyn[g * 4 + 2]) * conv_k_st[1 * CONV_C + c] +
            (layer.k_static[3 * CONV_C + c] + pk_dyn[g * 4 + 3]) * conv_k_st[0 * CONV_C + c];
        const float rv =
            (layer.v_static[0 * CONV_C + c] + pv_dyn[g * 4 + 0]) * xv0 +
            (layer.v_static[1 * CONV_C + c] + pv_dyn[g * 4 + 1]) * conv_v_st[2 * CONV_C + c] +
            (layer.v_static[2 * CONV_C + c] + pv_dyn[g * 4 + 2]) * conv_v_st[1 * CONV_C + c] +
            (layer.v_static[3 * CONV_C + c] + pv_dyn[g * 4 + 3]) * conv_v_st[0 * CONV_C + c];
        k_new[c] = act_round((rk + xk0) * kInv3);
        v_new[c] = act_round((rv + xv0) * kInv3);
        conv_k_st[0 * CONV_C + c] = conv_k_st[1 * CONV_C + c];
        conv_k_st[1 * CONV_C + c] = conv_k_st[2 * CONV_C + c];
        conv_k_st[2 * CONV_C + c] = xk0;
        conv_v_st[0 * CONV_C + c] = conv_v_st[1 * CONV_C + c];
        conv_v_st[1 * CONV_C + c] = conv_v_st[2 * CONV_C + c];
        conv_v_st[2 * CONV_C + c] = xv0;
      }
    } else {
      for (int c = 0; c < CONV_C; ++c) {
        const float xk0 = pk[c];
        const float xv0 = pv[c];
        const float* cwk = layer.k_conv.data() + c * 4;
        const float* cwv = layer.v_conv.data() + c * 4;
        const float rk = cwk[0] * conv_k_st[0 * CONV_C + c] + cwk[1] * conv_k_st[1 * CONV_C + c] +
                         cwk[2] * conv_k_st[2 * CONV_C + c] + cwk[3] * xk0;
        const float rv = cwv[0] * conv_v_st[0 * CONV_C + c] + cwv[1] * conv_v_st[1 * CONV_C + c] +
                         cwv[2] * conv_v_st[2 * CONV_C + c] + cwv[3] * xv0;
        k_new[c] = act_round((rk + xk0) * kInvSqrt5);
        v_new[c] = act_round((rv + xv0) * kInvSqrt5);
        conv_k_st[0 * CONV_C + c] = conv_k_st[1 * CONV_C + c];
        conv_k_st[1 * CONV_C + c] = conv_k_st[2 * CONV_C + c];
        conv_k_st[2 * CONV_C + c] = xk0;
        conv_v_st[0 * CONV_C + c] = conv_v_st[1 * CONV_C + c];
        conv_v_st[1 * CONV_C + c] = conv_v_st[2 * CONV_C + c];
        conv_v_st[2 * CONV_C + c] = xv0;
      }
    }

    for (int g = 0; g < HKV; ++g) {
      float* kh = k_new + g * D;
      float* vh = v_new + g * D;
      const float kcf = clip_factor(sumsq_f32(kh, D), kClipQk);
      const float vrinv = 1.0f / std::sqrt(sumsq_f32(vh, D) / static_cast<float>(D) + kEps);
      for (int d = 0; d < D; ++d) {
        kh[d] = act_round(kh[d] * kcf);
        vh[d] = act_round(vh[d] * vrinv);
      }
    }

    if (full) {
      const std::size_t row_b = st.full_row_bytes();
      std::uint8_t* kdst = st.k_full_at(full_slot) + static_cast<std::size_t>(p) * row_b;
      std::uint8_t* vdst = st.v_full_at(full_slot) + static_cast<std::size_t>(p) * row_b;
      if (st.kv_format == PortableKvFormat::Fp8) {
        for (int c = 0; c < CONV_C; ++c) {
          kdst[c] = float_to_fp8_e4m3fn_sat(k_new[c]);
          vdst[c] = float_to_fp8_e4m3fn_sat(v_new[c]);
        }
      } else if (st.kv_format == PortableKvFormat::Q4_0) {
        quantize_q4_0_kv_row(k_new, kdst);
        quantize_q4_0_kv_row(v_new, vdst);
      } else {
        auto* k16 = reinterpret_cast<std::uint16_t*>(kdst);
        auto* v16 = reinterpret_cast<std::uint16_t*>(vdst);
        for (int c = 0; c < CONV_C; ++c) {
          k16[c] = float_to_act(k_new[c]);
          v16[c] = float_to_act(v_new[c]);
        }
      }
    } else {
      // Stage post-conv/normalized sliding KV rows locally; commit slot (p % WIN) one token at a time
      // immediately before that token's attention pass so a later token never clobbers a still-visible
      // entry within WIN = 1024 when the ring wraps.
      std::uint16_t* kdst = k_ring_data + static_cast<std::size_t>(m) * CONV_C;
      std::uint16_t* vdst = v_ring_data + static_cast<std::size_t>(m) * CONV_C;
      for (int c = 0; c < CONV_C; ++c) {
        kdst[c] = float_to_act(k_new[c]);
        vdst[c] = float_to_act(v_new[c]);
      }
    }
  }

  // 2. Causal GQA attention (parallelized across the 8 KV heads)
  const std::size_t row_b = full ? st.full_row_bytes() : 0u;
  const std::uint8_t* kfull_base = full ? st.k_full_at(full_slot) : nullptr;
  const std::uint8_t* vfull_base = full ? st.v_full_at(full_slot) : nullptr;
  std::uint16_t* kring_base = full ? nullptr : st.k_ring_at(ring_idx);
  std::uint16_t* vring_base = full ? nullptr : st.v_ring_at(ring_idx);
  std::int64_t* rpos = full ? nullptr : st.ring_pos_at(ring_idx);

  const bool do_heat = (full && thermal_heat != nullptr && thermal_max_pages > 0 &&
                        (pos0 + M - 1) >= thermal_qpos_min &&
                        (thermal_qpos_max < 0 || pos0 <= thermal_qpos_max));
  std::vector<float> per_head_heat;
  if (do_heat) {
    per_head_heat.assign(static_cast<std::size_t>(HKV) * static_cast<std::size_t>(thermal_max_pages), 0.0f);
  }
  constexpr float kLog2e = 1.4426950408889634f;

  auto run_kv_head_token_range = [&](int m_beg, int m_end, int g0, int g1) {
    float k_buf[D];
    float v_buf[D];
    std::vector<float> full_k_row;
    std::vector<float> full_v_row;
    if (full && st.kv_format == PortableKvFormat::Q4_0) {
      full_k_row.resize(CONV_C);
      full_v_row.resize(CONV_C);
    }

    for (int m = m_beg; m < m_end; ++m) {
      const int p = pos0 + m;
      const float* pm = proj_f32 + static_cast<std::size_t>(m) * R;
      const float* pgate = pm + model::SEG_BEGIN[model::SEG_GATE];
      const float* psink = pm + model::SEG_BEGIN[model::SEG_SINK];
      const float* qm = q_data + static_cast<std::size_t>(m) * HQ * D;
      const float* rlm = rel_data + static_cast<std::size_t>(m) * HQ * EXT;
      std::uint16_t* out_m = out_act + static_cast<std::size_t>(m) * HQ * D;
      const bool track_this_tok = do_heat && (p >= thermal_qpos_min) && (thermal_qpos_max < 0 || p <= thermal_qpos_max);

      for (int g = g0; g < g1; ++g) {
        float row_max[GQA];
        float row_sum[GQA];
        float acc[GQA][D];
        for (int qi = 0; qi < GQA; ++qi) {
          row_max[qi] = kNegInf;
          row_sum[qi] = 0.0f;
          std::fill(acc[qi], acc[qi] + D, 0.0f);
        }
        float* g_heat = track_this_tok
                            ? (per_head_heat.data() + static_cast<std::size_t>(g) * static_cast<std::size_t>(thermal_max_pages))
                            : nullptr;

        auto accum_kv = [&](int kp, int d_dist) {
          const float* rk = k_buf;
          const float* rv = v_buf;
          float rel_max = kNegInf;
          for (int qi = 0; qi < GQA; ++qi) {
            const int h = g * GQA + qi;
            const float* qh = qm + h * D;
            float s = dot_f32(qh, rk, D) * kInvSqrtD;
            if (d_dist < EXT) s += rlm[h * EXT + d_dist];
            if (g_heat != nullptr) {
              const float r = (s - psink[h]) * kLog2e;
              if (r > rel_max) rel_max = r;
            }
            if (s > row_max[qi]) {
              const float alpha = std::exp(row_max[qi] - s);
              row_sum[qi] *= alpha;
              scale_f32(acc[qi], alpha, D);
              row_max[qi] = s;
            }
            const float w = std::exp(s - row_max[qi]);
            row_sum[qi] += w;
            axpy_f32(acc[qi], w, rv, D);
          }
          if (g_heat != nullptr && rel_max > -12.0f) {
            const int pg = kp >> 4;
            if (pg >= 0 && pg < thermal_max_pages) {
              g_heat[pg] += std::exp2(std::min(8.0f, rel_max));
            }
          }
        };

        if (full) {
          for (int kp = 0; kp <= p; ++kp) {
            const std::size_t off = static_cast<std::size_t>(kp) * row_b;
            if (st.kv_format == PortableKvFormat::Fp8) {
              const std::uint8_t* kr = kfull_base + off + g * D;
              const std::uint8_t* vr = vfull_base + off + g * D;
              for (int d = 0; d < D; ++d) {
                k_buf[d] = lut[kr[d]];
                v_buf[d] = lut[vr[d]];
              }
              accum_kv(kp, p - kp);
            } else if (st.kv_format == PortableKvFormat::Q4_0) {
              dequantize_q4_0_kv_row(kfull_base + off, full_k_row.data());
              dequantize_q4_0_kv_row(vfull_base + off, full_v_row.data());
              std::memcpy(k_buf, full_k_row.data() + g * D, D * sizeof(float));
              std::memcpy(v_buf, full_v_row.data() + g * D, D * sizeof(float));
              accum_kv(kp, p - kp);
            } else {
              const auto* kr = reinterpret_cast<const std::uint16_t*>(kfull_base + off) + g * D;
              const auto* vr = reinterpret_cast<const std::uint16_t*>(vfull_base + off) + g * D;
              const int d_dist = p - kp;
              float rel_max = kNegInf;
              for (int qi = 0; qi < GQA; ++qi) {
                const int h = g * GQA + qi;
                const float* qh = qm + h * D;
                float s = dot_act_f32(kr, qh, D) * kInvSqrtD;
                if (d_dist < EXT) s += rlm[h * EXT + d_dist];
                if (g_heat != nullptr) {
                  const float r = (s - psink[h]) * kLog2e;
                  if (r > rel_max) rel_max = r;
                }
                if (s > row_max[qi]) {
                  const float alpha = std::exp(row_max[qi] - s);
                  row_sum[qi] *= alpha;
                  scale_f32(acc[qi], alpha, D);
                  row_max[qi] = s;
                }
                const float w = std::exp(s - row_max[qi]);
                row_sum[qi] += w;
                axpy_act_f32(acc[qi], w, vr, D);
              }
              if (g_heat != nullptr && rel_max > -12.0f) {
                const int pg = kp >> 4;
                if (pg >= 0 && pg < thermal_max_pages) {
                  g_heat[pg] += std::exp2(std::min(8.0f, rel_max));
                }
              }
            }
          }
        } else {
          const int slot_lim = (p < WIN) ? (p + 1) : WIN;
          for (int slot = 0; slot < slot_lim; ++slot) {
            const std::int64_t kp = rpos[slot];
            if (kp < 0 || kp > p) continue;
            const std::int64_t dist = static_cast<std::int64_t>(p) - kp;
            if (dist >= WIN) continue;
            const std::uint16_t* kr = kring_base + static_cast<std::size_t>(slot) * CONV_C + g * D;
            const std::uint16_t* vr = vring_base + static_cast<std::size_t>(slot) * CONV_C + g * D;
            const int d_dist = static_cast<int>(dist);
            for (int qi = 0; qi < GQA; ++qi) {
              const int h = g * GQA + qi;
              const float* qh = qm + h * D;
              float s = dot_act_f32(kr, qh, D) * kInvSqrtD;
              if (d_dist < EXT) s += rlm[h * EXT + d_dist];
              if (s > row_max[qi]) {
                const float alpha = std::exp(row_max[qi] - s);
                row_sum[qi] *= alpha;
                scale_f32(acc[qi], alpha, D);
                row_max[qi] = s;
              }
              const float w = std::exp(s - row_max[qi]);
              row_sum[qi] += w;
              axpy_act_f32(acc[qi], w, vr, D);
            }
          }
        }

        for (int qi = 0; qi < GQA; ++qi) {
          const int h = g * GQA + qi;
          const float sink = psink[h];
          const float mx = std::max(row_max[qi], sink);
          const float scale_acc = (row_max[qi] > kNegInf) ? std::exp(row_max[qi] - mx) : 0.0f;
          const float denom = row_sum[qi] * scale_acc + std::exp(sink - mx);
          const float inv_den = scale_acc / denom;
          const float* gh = pgate + h * D;
          std::uint16_t* dst = out_m + h * D;
          for (int d = 0; d < D; ++d) {
            const float o = act_round(acc[qi][d] * inv_den);
            const float gate = 1.0f / (1.0f + std::exp(-gh[d]));
            dst[d] = float_to_act(o * gate);
          }
        }
      }
    }
  };

  int nw = num_threads > 0 ? num_threads : static_cast<int>(std::thread::hardware_concurrency());
  nw = std::clamp(nw > 0 ? nw : 4, 1, HKV);

  if (full) {
    const bool need_parallel = (pfor != nullptr)
        ? (pos0 + M >= 32)
        : (nw > 1 && pos0 + M > 32 && M * (pos0 + 1) >= 64);
    if (!need_parallel) {
      run_kv_head_token_range(0, M, 0, HKV);
    } else if (pfor != nullptr) {
      struct AttnFullCtx {
        decltype(run_kv_head_token_range)* fn;
        int M;
      } ctx{&run_kv_head_token_range, M};
      pfor(pfor_ctx, HKV, [](void* raw, int g) {
        const auto* c = static_cast<const AttnFullCtx*>(raw);
        (*c->fn)(0, c->M, g, g + 1);
      }, &ctx);
    } else {
      std::vector<std::future<void>> workers;
      workers.reserve(nw);
      for (int tid = 0; tid < nw; ++tid) {
        const int g0 = (HKV * tid) / nw;
        const int g1 = (HKV * (tid + 1)) / nw;
        workers.push_back(std::async(std::launch::async, [&, g0, g1]() { run_kv_head_token_range(0, M, g0, g1); }));
      }
      for (auto& w : workers) w.get();
    }
    if (do_heat) {
      for (int g = 0; g < HKV; ++g) {
        const float* src = per_head_heat.data() + static_cast<std::size_t>(g) * static_cast<std::size_t>(thermal_max_pages);
        for (int pg = 0; pg < thermal_max_pages; ++pg) {
          thermal_heat[pg] += src[pg];
        }
      }
    }
  } else {
    for (int m = 0; m < M; ++m) {
      const int p = pos0 + m;
      const int slot = p % WIN;
      std::memcpy(kring_base + static_cast<std::size_t>(slot) * CONV_C,
                  k_ring_data + static_cast<std::size_t>(m) * CONV_C,
                  static_cast<std::size_t>(CONV_C) * sizeof(std::uint16_t));
      std::memcpy(vring_base + static_cast<std::size_t>(slot) * CONV_C,
                  v_ring_data + static_cast<std::size_t>(m) * CONV_C,
                  static_cast<std::size_t>(CONV_C) * sizeof(std::uint16_t));
      rpos[slot] = p;

      const int ctx_len = std::min(p + 1, WIN);
      const bool need_parallel = (pfor != nullptr) ? (ctx_len >= 48) : (nw > 1 && ctx_len >= 256);
      if (!need_parallel) {
        run_kv_head_token_range(m, m + 1, 0, HKV);
      } else if (pfor != nullptr) {
        struct AttnSlideCtx {
          decltype(run_kv_head_token_range)* fn;
          int m;
        } ctx{&run_kv_head_token_range, m};
        pfor(pfor_ctx, HKV, [](void* raw, int g) {
          const auto* c = static_cast<const AttnSlideCtx*>(raw);
          (*c->fn)(c->m, c->m + 1, g, g + 1);
        }, &ctx);
      } else {
        std::vector<std::future<void>> workers;
        workers.reserve(nw);
        for (int tid = 0; tid < nw; ++tid) {
          const int g0 = (HKV * tid) / nw;
          const int g1 = (HKV * (tid + 1)) / nw;
          workers.push_back(std::async(std::launch::async, [&, m, g0, g1]() {
            run_kv_head_token_range(m, m + 1, g0, g1);
          }));
        }
        for (auto& w : workers) w.get();
      }
    }
  }
}

void portable_static_conv(const float* in_act_f32,
                          int cols,
                          int M,
                          const float* conv_w,
                          float* conv_state,
                          float* out_f32) noexcept {
  for (int c = 0; c < cols; ++c) {
    float st0 = conv_state[0 * cols + c];
    float st1 = conv_state[1 * cols + c];
    float st2 = conv_state[2 * cols + c];
    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];
    for (int m = 0; m < M; ++m) {
      const float x = in_act_f32[static_cast<std::size_t>(m) * cols + c];
      const float s = w0 * st0 + w1 * st1 + w2 * st2 + w3 * x;
      out_f32[static_cast<std::size_t>(m) * cols + c] = (s + x) * kInvSqrt5;
      st0 = st1;
      st1 = st2;
      st2 = x;
    }
    conv_state[0 * cols + c] = st0;
    conv_state[1 * cols + c] = st1;
    conv_state[2 * cols + c] = st2;
  }
}

void portable_logit_softcap(const float* raw_act_rounded, int rows, int V, float* out_logits,
                            ParallelForFn pfor, void* pfor_ctx) noexcept {
  for (int r = 0; r < rows; ++r) {
    const float* src = raw_act_rounded + static_cast<std::size_t>(r) * V;
    float* dst = out_logits + static_cast<std::size_t>(r) * V;
    if (pfor != nullptr && V >= 16384) {
      struct SoftcapCtx {
        const float* src;
        float* dst;
        int V;
      } sctx{src, dst, V};
      pfor(pfor_ctx, 4, [](void* raw, int chunk) {
        const auto* sc = static_cast<const SoftcapCtx*>(raw);
        const int v0 = (sc->V * chunk) / 4;
        const int v1 = (sc->V * (chunk + 1)) / 4;
        for (int v = v0; v < v1; ++v) {
          sc->dst[v] = 30.0f * std::tanh(act_round(sc->src[v]) / 30.0f);
        }
      }, &sctx);
    } else {
      for (int v = 0; v < V; ++v) {
        dst[v] = 30.0f * std::tanh(act_round(src[v]) / 30.0f);
      }
    }
  }
}

std::int32_t portable_sample(const float* logits,
                             int vocab_size,
                             const PortableSampling& params,
                             std::uint64_t& rng_counter) noexcept {
  if (vocab_size <= 0) return 0;
  if (params.temperature <= 0.0f) {
    float bv = kNegInf;
    int bi = -1;
    for (int v = 0; v < vocab_size; ++v) {
      if (is_banned(v, params.banned_tokens)) continue;
      const float val = logits[v];
      if (val > bv || (val == bv && (bi < 0 || v < bi))) {
        bv = val;
        bi = v;
      }
    }
    return bi >= 0 ? bi : 0;
  }

  const float inv_t = 1.0f / params.temperature;
  std::vector<std::pair<float, int>> candidates;
  candidates.reserve(static_cast<std::size_t>(vocab_size));
  for (int v = 0; v < vocab_size; ++v) {
    if (is_banned(v, params.banned_tokens)) continue;
    candidates.emplace_back(logits[v] * inv_t, v);
  }
  if (candidates.empty()) return 0;

  std::size_t keep = candidates.size();
  if (params.top_k > 0 && static_cast<std::size_t>(params.top_k) < keep) {
    keep = static_cast<std::size_t>(params.top_k);
  }
  std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  });

  // Keep tie boundary around top_k matching engine._probs
  if (keep < candidates.size()) {
    const float kth = candidates[keep - 1].first;
    while (keep < candidates.size() && candidates[keep].first == kth) ++keep;
  }

  const float zmax = candidates[0].first;
  double sum_exp = 0.0;
  for (std::size_t i = 0; i < keep; ++i) {
    sum_exp += std::exp(static_cast<double>(candidates[i].first - zmax));
  }

  std::size_t final_keep = keep;
  if (params.top_p > 0.0f && params.top_p < 1.0f) {
    double cum = 0.0;
    final_keep = 0;
    for (std::size_t i = 0; i < keep; ++i) {
      const double p = std::exp(static_cast<double>(candidates[i].first - zmax)) / sum_exp;
      cum += p;
      ++final_keep;
      if (cum > static_cast<double>(params.top_p)) break;
    }
    if (final_keep == 0) final_keep = 1;
  }

  const std::uint64_t ctr = rng_counter++;
  float best_score = kNegInf;
  int best_id = candidates[0].second;
  for (std::size_t i = 0; i < final_keep; ++i) {
    const int id = candidates[i].second;
    const float g = gumbel_noise(params.seed, ctr, 0u, static_cast<std::uint32_t>(id));
    const float score = candidates[i].first + g;
    if (score > best_score || (score == best_score && id < best_id)) {
      best_score = score;
      best_id = id;
    }
  }
  return best_id;
}

}  // namespace ingine::portable::detail
