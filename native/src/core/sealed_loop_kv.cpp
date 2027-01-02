// SPDX-License-Identifier: Apache-2.0
#include "ingine/atlas_sealed_loop_kv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ingine::kv {

const char* sealed_kv_mode_name(SealedKvMode mode) noexcept {
  switch (mode) {
    case SealedKvMode::Fp16Exact: return "FP16_EXACT";
    case SealedKvMode::Q4_0Legacy: return "Q4_0_LEGACY";
    case SealedKvMode::Balanced3Bit: return "BALANCED_3BIT";
    case SealedKvMode::BalancedAsymK3V2: return "BALANCED_ASYM_K3V2";
    case SealedKvMode::Compact2Bit: return "COMPACT_2BIT";
  }
  return "UNKNOWN";
}

const char* quant_codebook_name(QuantCodebook cb) noexcept {
  switch (cb) {
    case QuantCodebook::LloydMaxRms: return "LLOYD_MAX_RMS";
    case QuantCodebook::UniformAmax: return "UNIFORM_AMAX";
    case QuantCodebook::WhtLloydMaxRms: return "WHT_LLOYD_MAX_RMS";
  }
  return "UNKNOWN";
}

// IEEE-754 round-to-nearest-even binary32 -> binary16.
std::uint16_t f32_to_fp16_ieee(float x) noexcept {
  std::uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::uint32_t exp = (bits >> 23) & 0xFFu;
  std::uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 0xFFu) {
    if (mant != 0u) return static_cast<std::uint16_t>(sign | 0x7E00u);  // quiet NaN
    return static_cast<std::uint16_t>(sign | 0x7C00u);                  // Inf
  }
  const int new_exp = static_cast<int>(exp) - 127 + 15;
  if (new_exp >= 31) {
    // Clamp finite overflow to largest finite FP16 (65504.0) to prevent Inf poisoning in scales.
    return static_cast<std::uint16_t>(sign | 0x7BFFu);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<std::uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - new_exp;
    const std::uint32_t half_lsb = 1u << (shift - 1);
    const std::uint32_t frac = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    const std::uint32_t round_up = (rem > half_lsb || (rem == half_lsb && (frac & 1u) != 0u)) ? 1u : 0u;
    return static_cast<std::uint16_t>(sign | (frac + round_up));
  }
  const std::uint32_t frac = mant >> 13;
  const std::uint32_t rem = mant & 0x1FFFu;
  const std::uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (frac & 1u) != 0u)) ? 1u : 0u;
  std::uint32_t out_mant = frac + round_up;
  std::uint32_t out_exp = static_cast<std::uint32_t>(new_exp);
  if (out_mant == 0x400u) {
    out_mant = 0u;
    out_exp += 1u;
    if (out_exp >= 31u) return static_cast<std::uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<std::uint16_t>(sign | (out_exp << 10) | (out_mant & 0x3FFu));
}

float fp16_to_f32_ieee(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  std::uint32_t mant = h & 0x3FFu;
  std::uint32_t out = 0u;

  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      int e = -14;
      while ((mant & 0x400u) == 0u) {
        mant <<= 1;
        --e;
      }
      mant &= 0x3FFu;
      out = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

InklingKvBudget compute_inkling_kv_budget(const InklingKvBudgetConfig& cfg, SealedKvMode mode) noexcept {
  InklingKvBudget b;
  b.mode = mode;
  b.context_tokens = std::max(0, cfg.context_tokens);
  b.full_slots = std::max(1, cfg.full_slots);

  const std::uint64_t kv_dim = static_cast<std::uint64_t>(cfg.kv_heads) * static_cast<std::uint64_t>(cfg.head_dim);
  const std::uint64_t fp16_row_bytes = kv_dim * 2ULL;  // K or V in FP16
  const std::uint64_t fp16_tok_per_slot = 2ULL * fp16_row_bytes;

  // 40 sliding-window rings stay exact FP16 (O(1) memory, zero local loop feedback).
  const std::uint64_t eff_swa_tokens = static_cast<std::uint64_t>(std::min(b.context_tokens, cfg.sliding_window));
  b.swa_ring_bytes =
      static_cast<std::uint64_t>(cfg.sliding_visits) * eff_swa_tokens * fp16_tok_per_slot;

  const std::uint64_t fp16_global_bytes =
      static_cast<std::uint64_t>(b.full_slots) * static_cast<std::uint64_t>(b.context_tokens) * fp16_tok_per_slot;
  b.fp16_baseline_total_bytes = b.swa_ring_bytes + fp16_global_bytes;

  if (mode == SealedKvMode::Fp16Exact) {
    b.exact_tokens = b.context_tokens;
    b.sealed_tokens = 0;
    b.sealed_blocks_per_slot = 0;
    b.global_exact_bytes = fp16_global_bytes;
    b.total_global_kv_bytes = fp16_global_bytes;
    b.total_kv_bytes = b.fp16_baseline_total_bytes;
    b.compression_ratio_vs_fp16 = 1.0;
    return b;
  }

  if (mode == SealedKvMode::Q4_0Legacy) {
    // Existing atlas-ingine Q4_0 full-attention rows (576 B/row = 1152 B/tok/slot).
    b.exact_tokens = 0;
    b.sealed_tokens = b.context_tokens;
    b.sealed_blocks_per_slot = 0;
    const std::uint64_t q4_row = static_cast<std::uint64_t>(cfg.kv_heads) *
                                 (static_cast<std::uint64_t>(cfg.head_dim) / 2ULL +
                                  (static_cast<std::uint64_t>(cfg.head_dim) / 32ULL) * 2ULL);
    b.global_sealed_payload_bytes =
        static_cast<std::uint64_t>(b.full_slots) * static_cast<std::uint64_t>(b.context_tokens) * 2ULL * q4_row;
    b.global_sealed_stats_bytes = 0;
    b.total_global_kv_bytes = b.global_sealed_payload_bytes;
    b.total_kv_bytes = b.swa_ring_bytes + b.total_global_kv_bytes;
    b.compression_ratio_vs_fp16 =
        (b.total_kv_bytes > 0)
            ? (static_cast<double>(b.fp16_baseline_total_bytes) / static_cast<double>(b.total_kv_bytes))
            : 1.0;
    return b;
  }

  const int keep_exact = std::min(b.context_tokens, std::max(0, cfg.sink_tokens) + std::max(0, cfg.recent_tokens));
  const int middle_avail = std::max(0, b.context_tokens - keep_exact);
  const int blk_toks = std::max(1, cfg.block_tokens);
  b.sealed_blocks_per_slot = middle_avail / blk_toks;
  b.sealed_tokens = b.sealed_blocks_per_slot * blk_toks;
  b.exact_tokens = b.context_tokens - b.sealed_tokens;

  int k_bits = 3;
  int v_bits = 3;
  if (mode == SealedKvMode::BalancedAsymK3V2) {
    k_bits = 3;
    v_bits = 2;
  } else if (mode == SealedKvMode::Compact2Bit) {
    k_bits = 2;
    v_bits = 2;
  }

  const std::uint64_t k_row_b = packed_row_bytes(cfg.kv_heads, cfg.head_dim, k_bits);
  const std::uint64_t v_row_b = packed_row_bytes(cfg.kv_heads, cfg.head_dim, v_bits);
  const std::uint64_t stats_kv_per_block = 2ULL * block_stats_bytes(cfg.kv_heads, cfg.head_dim);

  b.global_exact_bytes =
      static_cast<std::uint64_t>(b.full_slots) * static_cast<std::uint64_t>(b.exact_tokens) * fp16_tok_per_slot;
  b.global_sealed_payload_bytes =
      static_cast<std::uint64_t>(b.full_slots) * static_cast<std::uint64_t>(b.sealed_tokens) * (k_row_b + v_row_b);
  b.global_sealed_stats_bytes = static_cast<std::uint64_t>(b.full_slots) *
                                static_cast<std::uint64_t>(b.sealed_blocks_per_slot) * stats_kv_per_block;
  b.total_global_kv_bytes = b.global_exact_bytes + b.global_sealed_payload_bytes + b.global_sealed_stats_bytes;
  b.total_kv_bytes = b.swa_ring_bytes + b.total_global_kv_bytes;
  b.compression_ratio_vs_fp16 =
      (b.total_kv_bytes > 0)
          ? (static_cast<double>(b.fp16_baseline_total_bytes) / static_cast<double>(b.total_kv_bytes))
          : 1.0;
  return b;
}

SealedLoopCollarDecision resolve_sealed_loop_kv_policy(const SealedLoopCollarPolicyConfig& cfg,
                                                       const InklingKvBudgetConfig& geom,
                                                       int target_context_tokens,
                                                       bool draft_head_loaded) noexcept {
  SealedLoopCollarDecision d;
  InklingKvBudgetConfig g = geom;
  g.context_tokens = std::max(0, target_context_tokens);
  g.full_slots = cfg.allow_last_full_sharing ? kInklingLastFullSlots : geom.full_slots;
  d.effective_full_slots = g.full_slots;
  d.per_pass_stats_isolated = !cfg.allow_last_full_sharing;
  d.keep_sliding_rings_exact = true;
  d.kv_write_required = true;

  if (!cfg.enabled) {
    d.toggle_enable = false;
    d.effective_kv_mode = SealedKvMode::Fp16Exact;
    d.spec_draft_enabled = draft_head_loaded;
    d.projected_total_kv_bytes = compute_inkling_kv_budget(g, SealedKvMode::Fp16Exact).total_kv_bytes;
    d.reason = "toggle_off";
    return d;
  }

  d.toggle_enable = true;
  const SealedKvMode balanced_tier =
      cfg.prefer_asym_balanced ? SealedKvMode::BalancedAsymK3V2 : SealedKvMode::Balanced3Bit;

  SealedKvMode chosen = SealedKvMode::Fp16Exact;
  switch (cfg.requested_mode) {
    case SealedKvRequestMode::Fp16:
      chosen = SealedKvMode::Fp16Exact;
      d.reason = "explicit_fp16";
      break;
    case SealedKvRequestMode::Balanced:
      chosen = SealedKvMode::Balanced3Bit;
      d.reason = "explicit_balanced_3bit";
      break;
    case SealedKvRequestMode::BalancedAsym:
      chosen = SealedKvMode::BalancedAsymK3V2;
      d.reason = "explicit_balanced_asym_k3v2";
      break;
    case SealedKvRequestMode::Compact:
      chosen = SealedKvMode::Compact2Bit;
      d.reason = "explicit_compact_2bit";
      break;
    case SealedKvRequestMode::Auto: {
      if (g.context_tokens <= cfg.auto_fp16_max_tokens) {
        chosen = SealedKvMode::Fp16Exact;
        d.reason = "auto_short_fp16";
      } else if (g.context_tokens < cfg.auto_compact_min_tokens) {
        chosen = balanced_tier;
        d.reason = "auto_balanced_below_96k";
      } else {
        chosen = SealedKvMode::Compact2Bit;
        d.reason = "auto_compact_ge_96k";
      }
      if (cfg.kv_memory_budget_bytes > 0) {
        if (compute_inkling_kv_budget(g, chosen).total_kv_bytes > cfg.kv_memory_budget_bytes &&
            chosen == SealedKvMode::Fp16Exact) {
          chosen = balanced_tier;
          d.reason = "auto_budget_downgrade_balanced";
        }
        if (compute_inkling_kv_budget(g, chosen).total_kv_bytes > cfg.kv_memory_budget_bytes &&
            (chosen == SealedKvMode::Balanced3Bit || chosen == SealedKvMode::BalancedAsymK3V2)) {
          chosen = SealedKvMode::Compact2Bit;
          d.reason = "auto_budget_downgrade_compact";
        }
      }
      break;
    }
  }

  d.effective_kv_mode = chosen;
  d.projected_total_kv_bytes = compute_inkling_kv_budget(g, chosen).total_kv_bytes;
  // Step aside speculative draft head above 32K context knee or when KV exceeds 85% of budget.
  const bool over_spec_ctx = (cfg.spec_draft_max_tokens > 0 && g.context_tokens > cfg.spec_draft_max_tokens);
  const bool tight_budget =
      (cfg.kv_memory_budget_bytes > 0 &&
       d.projected_total_kv_bytes * 100ULL > cfg.kv_memory_budget_bytes * 85ULL);
  d.spec_draft_enabled = draft_head_loaded && !over_spec_ctx && !tight_budget;
  return d;
}

std::size_t SealedKvBlock::stored_bytes() const noexcept {
  if (bits == 0) {
    return exact_passthrough.size() * sizeof(float);
  }
  return ch_mean_fp16.size() * sizeof(std::uint16_t) +
         ch_std_fp16.size() * sizeof(std::uint16_t) +
         packed_words.size() * sizeof(std::uint32_t) +
         tok_scale_fp16.size() * sizeof(std::uint16_t);
}

namespace {

inline std::uint32_t quantize_lloyd_max_2(float u) noexcept {
  if (u < kLloydMax2Thresh[0]) return 0u;
  if (u < kLloydMax2Thresh[1]) return 1u;
  if (u < kLloydMax2Thresh[2]) return 2u;
  return 3u;
}

inline std::uint32_t quantize_lloyd_max_3(float u) noexcept {
  if (u < kLloydMax3Thresh[3]) {
    if (u < kLloydMax3Thresh[1]) return (u < kLloydMax3Thresh[0]) ? 0u : 1u;
    return (u < kLloydMax3Thresh[2]) ? 2u : 3u;
  }
  if (u < kLloydMax3Thresh[5]) return (u < kLloydMax3Thresh[4]) ? 4u : 5u;
  return (u < kLloydMax3Thresh[6]) ? 6u : 7u;
}

inline void write_packed_code(std::uint32_t* head_words, int d, int bits, std::uint32_t code) noexcept {
  if (bits == 2) {
    const int word = d >> 4;
    const int shift = (d & 15) * 2;
    head_words[word] |= (code & 0x3u) << shift;
  } else {
    // Exact 3-bit packing across 32-bit words: bit_pos = 3 * d.
    const int bit_pos = d * 3;
    const int word = bit_pos >> 5;
    const int shift = bit_pos & 31;
    head_words[word] |= (code & 0x7u) << shift;
    if (shift > 29) {
      head_words[word + 1] |= (code & 0x7u) >> (32 - shift);
    }
  }
}

inline std::uint32_t read_packed_code(const std::uint32_t* head_words, int d, int bits) noexcept {
  if (bits == 2) {
    const int word = d >> 4;
    const int shift = (d & 15) * 2;
    return (head_words[word] >> shift) & 0x3u;
  }
  const int bit_pos = d * 3;
  const int word = bit_pos >> 5;
  const int shift = bit_pos & 31;
  std::uint32_t code = head_words[word] >> shift;
  if (shift > 29) {
    code |= head_words[word + 1] << (32 - shift);
  }
  return code & 0x7u;
}

// Self-inverse orthonormal Walsh-Hadamard transform (Sylvester 1867 / Walsh 1923) for power-of-2 n.
inline void fwht_orthonormal_inplace(float* v, int n) noexcept {
  for (int len = 1; len < n; len <<= 1) {
    for (int i = 0; i < n; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float a = v[i + j];
        const float b = v[i + j + len];
        v[i + j] = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
  const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
  for (int i = 0; i < n; ++i) {
    v[i] *= inv_sqrt_n;
  }
}

inline bool is_power_of_two(int n) noexcept {
  return n > 0 && (n & (n - 1)) == 0;
}

SealedKvBlock pack_with_stats_impl(std::span<const float> src_f32, int num_tokens, int num_kv_heads,
                                   int head_dim, int bits, QuantCodebook codebook,
                                   std::vector<std::uint16_t> mean_fp16,
                                   std::vector<std::uint16_t> std_fp16, int visit_id,
                                   int physical_layer, int loop_pass, int block_start_pos,
                                   std::uint64_t state_epoch_id) {
  if (codebook == QuantCodebook::WhtLloydMaxRms && !is_power_of_two(head_dim)) {
    throw std::invalid_argument("WhtLloydMaxRms requires power-of-2 head_dim");
  }
  const std::size_t row_dim = static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(head_dim);
  const std::size_t wph = packed_words_per_head(head_dim, bits);

  SealedKvBlock blk;
  blk.visit_id = visit_id;
  blk.physical_layer = physical_layer;
  blk.loop_pass = loop_pass;
  blk.block_start_pos = block_start_pos;
  blk.num_tokens = num_tokens;
  blk.num_kv_heads = num_kv_heads;
  blk.head_dim = head_dim;
  blk.bits = bits;
  blk.codebook = codebook;
  blk.state_epoch_id = state_epoch_id;
  blk.ch_mean_fp16 = std::move(mean_fp16);
  blk.ch_std_fp16 = std::move(std_fp16);
  blk.packed_words.assign(static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(num_kv_heads) * wph, 0u);
  blk.tok_scale_fp16.assign(static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(num_kv_heads), 0u);

  std::vector<float> z_buf(static_cast<std::size_t>(head_dim), 0.0f);

  for (int t = 0; t < num_tokens; ++t) {
    const float* row = src_f32.data() + static_cast<std::size_t>(t) * row_dim;
    for (int h = 0; h < num_kv_heads; ++h) {
      const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
      for (int d = 0; d < head_dim; ++d) {
        const float mu = fp16_to_f32_ieee(blk.ch_mean_fp16[h_off + static_cast<std::size_t>(d)]);
        const float sd = std::max(fp16_to_f32_ieee(blk.ch_std_fp16[h_off + static_cast<std::size_t>(d)]), 1e-6f);
        z_buf[static_cast<std::size_t>(d)] = (row[h_off + static_cast<std::size_t>(d)] - mu) / sd;
      }

      if (codebook == QuantCodebook::WhtLloydMaxRms) {
        // Orthonormal WHT disperses dynamic per-token heavy-tail spikes into N(0,1) before Lloyd-Max.
        fwht_orthonormal_inplace(z_buf.data(), head_dim);
      }

      double sum_sq = 0.0;
      float amax = 0.0f;
      for (int d = 0; d < head_dim; ++d) {
        const float z = z_buf[static_cast<std::size_t>(d)];
        sum_sq += static_cast<double>(z) * static_cast<double>(z);
        amax = std::max(amax, std::fabs(z));
      }

      const std::size_t th_idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(num_kv_heads) +
                                 static_cast<std::size_t>(h);
      std::uint32_t* head_words = blk.packed_words.data() + th_idx * wph;

      if (codebook == QuantCodebook::LloydMaxRms || codebook == QuantCodebook::WhtLloydMaxRms) {
        const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(head_dim) + 1e-8));
        const std::uint16_t scale_h = f32_to_fp16_ieee(rms);
        blk.tok_scale_fp16[th_idx] = scale_h;
        const float eff_scale = std::max(fp16_to_f32_ieee(scale_h), 1e-6f);
        const float inv_scale = 1.0f / eff_scale;
        for (int d = 0; d < head_dim; ++d) {
          const float u = z_buf[static_cast<std::size_t>(d)] * inv_scale;
          const std::uint32_t code = (bits == 2) ? quantize_lloyd_max_2(u) : quantize_lloyd_max_3(u);
          write_packed_code(head_words, d, bits, code);
        }
      } else {
        // Uniform amax comparator: symmetric levels {-1.5,-0.5,+0.5,+1.5} (2-bit) or {-3..+3} (3-bit).
        const float denom = (bits == 2) ? 1.5f : 3.0f;
        const float step = std::max(amax / denom, 1e-6f);
        const std::uint16_t scale_h = f32_to_fp16_ieee(step);
        blk.tok_scale_fp16[th_idx] = scale_h;
        const float eff_step = std::max(fp16_to_f32_ieee(scale_h), 1e-6f);
        const float inv_step = 1.0f / eff_step;
        for (int d = 0; d < head_dim; ++d) {
          const float scaled = z_buf[static_cast<std::size_t>(d)] * inv_step;
          std::uint32_t code = 0u;
          if (bits == 2) {
            const int q = std::clamp(static_cast<int>(std::floor(scaled + 2.0f)), 0, 3);
            code = static_cast<std::uint32_t>(q);
          } else {
            const int q = std::clamp(static_cast<int>(std::lrint(scaled)), -3, 3);
            code = static_cast<std::uint32_t>(q + 3);
          }
          write_packed_code(head_words, d, bits, code);
        }
      }
    }
  }
  return blk;
}

}  // namespace

SealedKvBlock seal_kv_block_f32(std::span<const float> src_f32, int num_tokens, int num_kv_heads,
                                int head_dim, int bits, QuantCodebook codebook, bool toggle_enable,
                                int visit_id, int physical_layer, int loop_pass,
                                int block_start_pos, std::uint64_t state_epoch_id, float var_eps) {
  if (num_tokens <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0) {
    throw std::invalid_argument("seal_kv_block_f32: invalid geometry (head_dim must be positive multiple of 32)");
  }
  const std::size_t row_dim = static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(head_dim);
  if (src_f32.size() != static_cast<std::size_t>(num_tokens) * row_dim) {
    throw std::invalid_argument("seal_kv_block_f32: src_f32 size mismatch");
  }
  for (float v : src_f32) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("seal_kv_block_f32: non-finite input rejected fail-closed");
    }
  }

  // STRICT Toggle-OFF == 0.0: bypass quantization completely.
  if (!toggle_enable || bits == 0) {
    SealedKvBlock blk;
    blk.visit_id = visit_id;
    blk.physical_layer = physical_layer;
    blk.loop_pass = loop_pass;
    blk.block_start_pos = block_start_pos;
    blk.num_tokens = num_tokens;
    blk.num_kv_heads = num_kv_heads;
    blk.head_dim = head_dim;
    blk.bits = 0;
    blk.codebook = codebook;
    blk.state_epoch_id = state_epoch_id;
    blk.exact_passthrough.assign(src_f32.begin(), src_f32.end());
    return blk;
  }

  if (bits != 2 && bits != 3) {
    throw std::invalid_argument("seal_kv_block_f32: bits must be 0, 2, or 3");
  }
  if (!std::isfinite(var_eps) || var_eps <= 0.0f) {
    throw std::invalid_argument("seal_kv_block_f32: var_eps must be finite > 0");
  }

  // FP64-accumulated per-channel (mean, std) strictly inside this (visit_id, layer, pass, block).
  std::vector<std::uint16_t> mean_fp16(row_dim, 0u);
  std::vector<std::uint16_t> std_fp16(row_dim, 0u);
  const double inv_n = 1.0 / static_cast<double>(num_tokens);
  for (std::size_t c = 0; c < row_dim; ++c) {
    double sum = 0.0;
    for (int t = 0; t < num_tokens; ++t) {
      sum += static_cast<double>(src_f32[static_cast<std::size_t>(t) * row_dim + c]);
    }
    const double mu = sum * inv_n;
    double var_sum = 0.0;
    for (int t = 0; t < num_tokens; ++t) {
      const double diff = static_cast<double>(src_f32[static_cast<std::size_t>(t) * row_dim + c]) - mu;
      var_sum += diff * diff;
    }
    const double sd = std::sqrt(var_sum * inv_n + static_cast<double>(var_eps));
    mean_fp16[c] = f32_to_fp16_ieee(static_cast<float>(mu));
    std_fp16[c] = f32_to_fp16_ieee(static_cast<float>(sd));
  }

  return pack_with_stats_impl(src_f32, num_tokens, num_kv_heads, head_dim, bits, codebook,
                              std::move(mean_fp16), std::move(std_fp16), visit_id, physical_layer,
                              loop_pass, block_start_pos, state_epoch_id);
}

SealedKvBlock seal_kv_block_with_external_stats_f32(
    std::span<const float> src_f32, int num_tokens, int num_kv_heads, int head_dim, int bits,
    QuantCodebook codebook, std::span<const std::uint16_t> ext_mean_fp16,
    std::span<const std::uint16_t> ext_std_fp16, int visit_id, int physical_layer, int loop_pass,
    int block_start_pos, std::uint64_t state_epoch_id) {
  const std::size_t row_dim = static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(head_dim);
  if (num_tokens <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0 ||
      (bits != 2 && bits != 3) || src_f32.size() != static_cast<std::size_t>(num_tokens) * row_dim ||
      ext_mean_fp16.size() != row_dim || ext_std_fp16.size() != row_dim) {
    throw std::invalid_argument("seal_kv_block_with_external_stats_f32: invalid args");
  }
  return pack_with_stats_impl(src_f32, num_tokens, num_kv_heads, head_dim, bits, codebook,
                              std::vector<std::uint16_t>(ext_mean_fp16.begin(), ext_mean_fp16.end()),
                              std::vector<std::uint16_t>(ext_std_fp16.begin(), ext_std_fp16.end()),
                              visit_id, physical_layer, loop_pass, block_start_pos, state_epoch_id);
}

void unpack_kv_block_f32(const SealedKvBlock& blk, std::span<float> dst_f32) {
  const std::size_t row_dim = static_cast<std::size_t>(blk.num_kv_heads) * static_cast<std::size_t>(blk.head_dim);
  if (dst_f32.size() != static_cast<std::size_t>(blk.num_tokens) * row_dim) {
    throw std::invalid_argument("unpack_kv_block_f32: dst_f32 size mismatch");
  }
  if (blk.bits == 0) {
    if (blk.exact_passthrough.size() != dst_f32.size()) {
      throw std::invalid_argument("unpack_kv_block_f32: exact_passthrough size mismatch");
    }
    std::memcpy(dst_f32.data(), blk.exact_passthrough.data(), dst_f32.size() * sizeof(float));
    return;
  }

  const std::size_t wph = packed_words_per_head(blk.head_dim, blk.bits);
  std::vector<float> tmp_head(static_cast<std::size_t>(blk.head_dim), 0.0f);
  for (int t = 0; t < blk.num_tokens; ++t) {
    float* out_row = dst_f32.data() + static_cast<std::size_t>(t) * row_dim;
    for (int h = 0; h < blk.num_kv_heads; ++h) {
      const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(blk.head_dim);
      const std::size_t th_idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(blk.num_kv_heads) +
                                 static_cast<std::size_t>(h);
      const std::uint32_t* head_words = blk.packed_words.data() + th_idx * wph;
      const float scale = fp16_to_f32_ieee(blk.tok_scale_fp16[th_idx]);

      for (int d = 0; d < blk.head_dim; ++d) {
        const std::uint32_t code = read_packed_code(head_words, d, blk.bits);
        float qval = 0.0f;
        if (blk.codebook == QuantCodebook::LloydMaxRms || blk.codebook == QuantCodebook::WhtLloydMaxRms) {
          qval = (blk.bits == 2) ? kLloydMax2Centroids[code] : kLloydMax3Centroids[code];
        } else {
          qval = (blk.bits == 2) ? (static_cast<float>(code) - 1.5f)
                                 : (static_cast<float>(static_cast<int>(code) - 3));
        }
        tmp_head[static_cast<std::size_t>(d)] = qval * scale;
      }
      if (blk.codebook == QuantCodebook::WhtLloydMaxRms) {
        fwht_orthonormal_inplace(tmp_head.data(), blk.head_dim);
      }
      for (int d = 0; d < blk.head_dim; ++d) {
        const float mu = fp16_to_f32_ieee(blk.ch_mean_fp16[h_off + static_cast<std::size_t>(d)]);
        const float sd = fp16_to_f32_ieee(blk.ch_std_fp16[h_off + static_cast<std::size_t>(d)]);
        out_row[h_off + static_cast<std::size_t>(d)] = tmp_head[static_cast<std::size_t>(d)] * sd + mu;
      }
    }
  }
}

void roundtrip_q4_0_g32_f32(std::span<const float> src_f32, std::span<float> dst_f32) {
  if (src_f32.size() != dst_f32.size() || (src_f32.size() % 32u) != 0u) {
    throw std::invalid_argument("roundtrip_q4_0_g32_f32: size must match and be a multiple of 32");
  }
  for (std::size_t g = 0; g < src_f32.size(); g += 32u) {
    float amax = 0.0f;
    for (std::size_t i = 0; i < 32u; ++i) {
      amax = std::max(amax, std::fabs(src_f32[g + i]));
    }
    const float d_raw = amax / 7.5f;
    const float d = fp16_to_f32_ieee(f32_to_fp16_ieee(d_raw));
    const float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    for (std::size_t i = 0; i < 32u; ++i) {
      const int q = std::clamp(static_cast<int>(std::floor(src_f32[g + i] * inv_d + 8.5f)), 0, 15);
      dst_f32[g + i] = static_cast<float>(q - 8) * d;
    }
  }
}

AttentionQualityMetrics evaluate_single_head_attention_f32(
    std::span<const float> q_head, std::span<const float> k_ref_head,
    std::span<const float> v_ref_head, std::span<const float> k_hat_head,
    std::span<const float> v_hat_head, int seq_len, int head_dim) {
  if (seq_len <= 0 || head_dim <= 0 || q_head.size() != static_cast<std::size_t>(head_dim) ||
      k_ref_head.size() != static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(head_dim) ||
      v_ref_head.size() != k_ref_head.size() || k_hat_head.size() != k_ref_head.size() ||
      v_hat_head.size() != k_ref_head.size()) {
    throw std::invalid_argument("evaluate_single_head_attention_f32: shape mismatch");
  }
  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(head_dim));
  std::vector<double> l_ref(static_cast<std::size_t>(seq_len), 0.0);
  std::vector<double> l_hat(static_cast<std::size_t>(seq_len), 0.0);
  double max_ref = -std::numeric_limits<double>::infinity();
  double max_hat = -std::numeric_limits<double>::infinity();
  int argmax_ref = 0;
  int argmax_hat = 0;

  for (int t = 0; t < seq_len; ++t) {
    double dr = 0.0;
    double dh = 0.0;
    const std::size_t base = static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim);
    for (int d = 0; d < head_dim; ++d) {
      const double qv = static_cast<double>(q_head[static_cast<std::size_t>(d)]);
      dr += qv * static_cast<double>(k_ref_head[base + static_cast<std::size_t>(d)]);
      dh += qv * static_cast<double>(k_hat_head[base + static_cast<std::size_t>(d)]);
    }
    dr *= inv_sqrt_d;
    dh *= inv_sqrt_d;
    l_ref[static_cast<std::size_t>(t)] = dr;
    l_hat[static_cast<std::size_t>(t)] = dh;
    if (dr > max_ref) {
      max_ref = dr;
      argmax_ref = t;
    }
    if (dh > max_hat) {
      max_hat = dh;
      argmax_hat = t;
    }
  }

  double sum_ref = 0.0;
  double sum_hat = 0.0;
  std::vector<double> p_ref(static_cast<std::size_t>(seq_len), 0.0);
  std::vector<double> p_hat(static_cast<std::size_t>(seq_len), 0.0);
  for (int t = 0; t < seq_len; ++t) {
    p_ref[static_cast<std::size_t>(t)] = std::exp(l_ref[static_cast<std::size_t>(t)] - max_ref);
    p_hat[static_cast<std::size_t>(t)] = std::exp(l_hat[static_cast<std::size_t>(t)] - max_hat);
    sum_ref += p_ref[static_cast<std::size_t>(t)];
    sum_hat += p_hat[static_cast<std::size_t>(t)];
  }
  double kl = 0.0;
  for (int t = 0; t < seq_len; ++t) {
    p_ref[static_cast<std::size_t>(t)] /= sum_ref;
    p_hat[static_cast<std::size_t>(t)] /= sum_hat;
    const double pr = p_ref[static_cast<std::size_t>(t)];
    const double ph = std::max(p_hat[static_cast<std::size_t>(t)], 1e-30);
    if (pr > 1e-30) {
      kl += pr * std::log(pr / ph);
    }
  }

  std::vector<double> out_ref(static_cast<std::size_t>(head_dim), 0.0);
  std::vector<double> out_hat(static_cast<std::size_t>(head_dim), 0.0);
  for (int t = 0; t < seq_len; ++t) {
    const double pr = p_ref[static_cast<std::size_t>(t)];
    const double ph = p_hat[static_cast<std::size_t>(t)];
    const std::size_t base = static_cast<std::size_t>(t) * static_cast<std::size_t>(head_dim);
    for (int d = 0; d < head_dim; ++d) {
      out_ref[static_cast<std::size_t>(d)] += pr * static_cast<double>(v_ref_head[base + static_cast<std::size_t>(d)]);
      out_hat[static_cast<std::size_t>(d)] += ph * static_cast<double>(v_hat_head[base + static_cast<std::size_t>(d)]);
    }
  }
  double err_sq = 0.0;
  double ref_sq = 0.0;
  for (int d = 0; d < head_dim; ++d) {
    const double diff = out_hat[static_cast<std::size_t>(d)] - out_ref[static_cast<std::size_t>(d)];
    err_sq += diff * diff;
    ref_sq += out_ref[static_cast<std::size_t>(d)] * out_ref[static_cast<std::size_t>(d)];
  }

  AttentionQualityMetrics m;
  m.kl_nats = std::max(0.0, kl);
  m.output_rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-24));
  m.ref_argmax_pos = argmax_ref;
  m.hat_argmax_pos = argmax_hat;
  return m;
}

}  // namespace ingine::kv
