#include "ingine/direct_range_coder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ingine::wave37 {

namespace {

bool is_power_of_two(std::uint32_t x) noexcept {
  return x >= 2u && (x & (x - 1u)) == 0u;
}

void quantize_case_exact(const float* p4, int k_valid, std::uint32_t tot_scale,
                         std::uint32_t* f4, std::uint32_t* c4) {
  const std::uint32_t rem = tot_scale - static_cast<std::uint32_t>(k_valid);
  double z = 0.0;
  for (int i = 0; i < k_valid; ++i) {
    if (!std::isfinite(p4[i])) {
      throw std::invalid_argument("non-finite case probability rejected");
    }
    z += std::max<double>(p4[i], 0.0);
  }
  if (z <= 1e-12) {
    z = 1.0;
  }
  std::uint32_t sum = 0;
  std::uint32_t max_f = 0;
  int max_i = 0;
  for (int i = 0; i < k_valid; ++i) {
    const std::uint32_t f = 1u + static_cast<std::uint32_t>((std::max<double>(p4[i], 0.0) / z) * rem);
    f4[i] = f;
    sum += f;
    if (f > max_f) {
      max_f = f;
      max_i = i;
    }
  }
  if (sum < tot_scale) {
    f4[max_i] += (tot_scale - sum);
  } else if (sum > tot_scale) {
    std::uint32_t excess = sum - tot_scale;
    for (int i = max_i; excess > 0; i = (i + 1) % k_valid) {
      if (f4[i] > 1u) {
        const std::uint32_t take = std::min(excess, f4[i] - 1u);
        f4[i] -= take;
        excess -= take;
      }
    }
  }
  std::uint32_t c = 0;
  for (int i = 0; i < k_valid; ++i) {
    c4[i] = c;
    c += f4[i];
  }
  c4[k_valid] = c;
}

}  // namespace

void RangeEncoder64::reset() {
  low = 0;
  range = ~0ULL;
  finished = false;
  out.clear();
}

void RangeEncoder64::encode_freq(std::uint32_t cum, std::uint32_t freq, std::uint32_t tot) {
  if (finished) {
    throw std::logic_error("cannot encode into finished RangeEncoder64");
  }
  if (tot == 0u || freq == 0u || cum > tot || freq > tot - cum) {
    throw std::invalid_argument("invalid range coder symbol interval (cum, freq, tot)");
  }
  range /= static_cast<std::uint64_t>(tot);
  low += static_cast<std::uint64_t>(cum) * range;
  range *= static_cast<std::uint64_t>(freq);
  while ((low ^ (low + range)) < kDrcTop ||
         (range < kDrcBot && ((range = (0ULL - low) & (kDrcBot - 1ULL)), true))) {
    out.push_back(static_cast<std::uint8_t>(low >> 56));
    range <<= 8;
    low <<= 8;
  }
}

void RangeEncoder64::finish() {
  if (finished) {
    return;
  }
  finished = true;
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::uint8_t>(low >> 56));
    low <<= 8;
  }
}

void RangeDecoder64::init(const std::uint8_t* data, std::size_t n) {
  low = 0;
  range = ~0ULL;
  code = 0;
  ptr = data;
  end = (data != nullptr) ? (data + n) : nullptr;
  for (int i = 0; i < 8; ++i) {
    code = (code << 8) | (ptr < end ? static_cast<std::uint64_t>(*ptr++) : 0ULL);
  }
}

std::uint32_t RangeDecoder64::get_freq(std::uint32_t tot) {
  if (tot == 0u) {
    throw std::invalid_argument("RangeDecoder64 tot must be > 0");
  }
  range /= static_cast<std::uint64_t>(tot);
  const std::uint64_t v = (code - low) / range;
  return v >= tot ? (tot - 1u) : static_cast<std::uint32_t>(v);
}

void RangeDecoder64::update(std::uint32_t cum, std::uint32_t freq) {
  low += static_cast<std::uint64_t>(cum) * range;
  range *= static_cast<std::uint64_t>(freq);
  while ((low ^ (low + range)) < kDrcTop ||
         (range < kDrcBot && ((range = (0ULL - low) & (kDrcBot - 1ULL)), true))) {
    code = (code << 8) | (ptr < end ? static_cast<std::uint64_t>(*ptr++) : 0ULL);
    range <<= 8;
    low <<= 8;
  }
}

std::uint32_t CausalMatchCache::hash32(std::uint32_t x) noexcept {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

int CausalMatchCache::bucket_for_len(std::uint32_t mlen) noexcept {
  if (mlen == 0u) return 0;
  if (mlen == 1u) return 1;
  if (mlen == 2u) return 2;
  if (mlen == 3u) return 3;
  if (mlen <= 5u) return 4;
  if (mlen <= 9u) return 5;
  if (mlen <= 18u) return 6;
  return 7;
}

double CausalMatchCache::gate_for_bucket(int bucket) const noexcept {
  if (bucket <= 0 || bucket >= kNumBuckets) {
    return 0.0;
  }
  const double z = std::clamp(bucket_logit_[static_cast<std::size_t>(bucket)], -7.0, 3.2);
  return 1.0 / (1.0 + std::exp(-z));
}

void CausalMatchCache::init(int batch_size, std::uint32_t ht_size) {
  if (batch_size < 1 || batch_size > 255) {
    throw std::invalid_argument("CausalMatchCache batch_size must be in [1, 255]");
  }
  if (!is_power_of_two(ht_size)) {
    throw std::invalid_argument("CausalMatchCache ht_size must be a power of two >= 2");
  }
  batch_size_ = batch_size;
  ht_mask_ = ht_size - 1u;
  lanes_.assign(static_cast<std::size_t>(batch_size), {});
  ht3_.assign(ht_size, 0u);
  ht6_.assign(ht_size, 0u);
  lane_msrc_.assign(static_cast<std::size_t>(batch_size), -1);
  lane_mpos_.assign(static_cast<std::size_t>(batch_size), 0u);
  lane_mlen_.assign(static_cast<std::size_t>(batch_size), 0u);

  static constexpr double kInitG[kNumBuckets] = {0.0, 0.04, 0.12, 0.28, 0.48, 0.65, 0.78, 0.88};
  for (int i = 0; i < kNumBuckets; ++i) {
    const double g = std::clamp(kInitG[i], 1e-4, 0.96);
    bucket_logit_[static_cast<std::size_t>(i)] = std::log(g / (1.0 - g));
  }
  match_proposals_ = 0;
  match_hits_ = 0;
}

bool CausalMatchCache::query(int lane, std::uint16_t& pred_tok, double& g_out, int& bucket_out) {
  const auto b = static_cast<std::size_t>(lane);
  const int ms = lane_msrc_[b];
  const std::uint32_t mp = lane_mpos_[b];
  const std::uint32_t ml = lane_mlen_[b];
  if (ms >= 0 && ml > 0u && mp < lanes_[static_cast<std::size_t>(ms)].size()) {
    pred_tok = lanes_[static_cast<std::size_t>(ms)][mp];
    bucket_out = bucket_for_len(ml);
    g_out = gate_for_bucket(bucket_out);
    ++match_proposals_;
    return true;
  }

  const auto& cur = lanes_[b];
  const std::size_t n = cur.size();
  if (n >= 3u) {
    const std::uint16_t t1 = cur[n - 1u];
    const std::uint16_t t2 = cur[n - 2u];
    const std::uint16_t t3 = cur[n - 3u];
    const std::uint32_t h3 =
        hash32((std::uint32_t(t1) << 16) ^ (std::uint32_t(t2) << 8) ^ std::uint32_t(t3)) & ht_mask_;

    int found_lane = -1;
    std::uint32_t found_pos = 0u;
    std::uint32_t init_len = 0u;

    if (n >= 6u) {
      const std::uint16_t t4 = cur[n - 4u];
      const std::uint16_t t5 = cur[n - 5u];
      const std::uint16_t t6 = cur[n - 6u];
      const std::uint32_t h6 =
          hash32(h3 ^ (std::uint32_t(t4) << 17) ^ (std::uint32_t(t5) << 9) ^ std::uint32_t(t6)) & ht_mask_;
      const std::uint32_t pk = ht6_[h6];
      if (pk != 0u) {
        const int sl = static_cast<int>(pk >> 24);
        const std::uint32_t sp = (pk & 0x00FFFFFFu) - 1u;
        if (sl >= 0 && sl < batch_size_ && sp >= 6u && sp < lanes_[static_cast<std::size_t>(sl)].size()) {
          const auto& src = lanes_[static_cast<std::size_t>(sl)];
          if (src[sp - 1u] == t1 && src[sp - 2u] == t2 && src[sp - 3u] == t3 &&
              src[sp - 4u] == t4 && src[sp - 5u] == t5 && src[sp - 6u] == t6) {
            found_lane = sl;
            found_pos = sp;
            init_len = 6u;
          }
        }
      }
    }
    if (found_lane < 0) {
      const std::uint32_t pk = ht3_[h3];
      if (pk != 0u) {
        const int sl = static_cast<int>(pk >> 24);
        const std::uint32_t sp = (pk & 0x00FFFFFFu) - 1u;
        if (sl >= 0 && sl < batch_size_ && sp >= 3u && sp < lanes_[static_cast<std::size_t>(sl)].size()) {
          const auto& src = lanes_[static_cast<std::size_t>(sl)];
          if (src[sp - 1u] == t1 && src[sp - 2u] == t2 && src[sp - 3u] == t3) {
            found_lane = sl;
            found_pos = sp;
            init_len = 3u;
          }
        }
      }
    }
    if (found_lane >= 0) {
      lane_msrc_[b] = found_lane;
      lane_mpos_[b] = found_pos;
      lane_mlen_[b] = init_len;
      pred_tok = lanes_[static_cast<std::size_t>(found_lane)][found_pos];
      bucket_out = bucket_for_len(init_len);
      g_out = gate_for_bucket(bucket_out);
      ++match_proposals_;
      return true;
    }
  }
  pred_tok = 0u;
  bucket_out = 0;
  g_out = 0.0;
  return false;
}

void CausalMatchCache::update(int lane, std::uint16_t actual_tok, bool had_match,
                              std::uint16_t pred_tok, int bucket, double p_nn_actual) {
  const auto b = static_cast<std::size_t>(lane);
  if (had_match && bucket > 0 && bucket < kNumBuckets) {
    const bool hit = (actual_tok == pred_tok);
    if (hit) {
      ++match_hits_;
    }
    const double g = gate_for_bucket(bucket);
    const double indicator = hit ? 1.0 : 0.0;
    const double p_mix = std::max(1e-9, (1.0 - g) * p_nn_actual + g * indicator);
    const double grad = -g * (1.0 - g) * (indicator - p_nn_actual) / p_mix;
    auto& logit = bucket_logit_[static_cast<std::size_t>(bucket)];
    logit = std::clamp(logit - 0.05 * grad, -7.0, 3.2);

    if (hit) {
      lane_mpos_[b] += 1u;
      lane_mlen_[b] = std::min<std::uint32_t>(lane_mlen_[b] + 1u, 64u);
    } else {
      lane_msrc_[b] = -1;
      lane_mpos_[b] = 0u;
      lane_mlen_[b] = 0u;
    }
  }

  auto& cur = lanes_[b];
  const std::size_t n = cur.size();
  if (n >= 3u && n < 0x00FFFFF0u) {
    const std::uint16_t t1 = cur[n - 1u];
    const std::uint16_t t2 = cur[n - 2u];
    const std::uint16_t t3 = cur[n - 3u];
    const std::uint32_t h3 =
        hash32((std::uint32_t(t1) << 16) ^ (std::uint32_t(t2) << 8) ^ std::uint32_t(t3)) & ht_mask_;
    const std::uint32_t pk = (static_cast<std::uint32_t>(lane) << 24) | static_cast<std::uint32_t>(n + 1u);
    ht3_[h3] = pk;
    if (n >= 6u) {
      const std::uint16_t t4 = cur[n - 4u];
      const std::uint16_t t5 = cur[n - 5u];
      const std::uint16_t t6 = cur[n - 6u];
      const std::uint32_t h6 =
          hash32(h3 ^ (std::uint32_t(t4) << 17) ^ (std::uint32_t(t5) << 9) ^ std::uint32_t(t6)) & ht_mask_;
      ht6_[h6] = pk;
    }
  }
  cur.push_back(actual_tok);
}

void quantize_probs_exact(const float* probs, int vocab_size, std::uint32_t tot_scale,
                          bool use_match, std::uint16_t match_tok, double g,
                          std::uint32_t* freqs_out, std::uint32_t* cum_out) {
  if (probs == nullptr || freqs_out == nullptr || cum_out == nullptr) {
    throw std::invalid_argument("quantize_probs_exact received null pointer");
  }
  if (vocab_size < 2 || static_cast<std::uint32_t>(vocab_size) >= tot_scale) {
    throw std::invalid_argument("invalid vocab_size relative to tot_scale");
  }
  const std::uint32_t rem = tot_scale - static_cast<std::uint32_t>(vocab_size);
  const double scale_nn = (1.0 - g) * static_cast<double>(rem);
  const double bonus_m = g * static_cast<double>(rem);

  std::uint32_t sum = 0u;
  std::uint32_t max_f = 0u;
  int max_i = 0;
  for (int i = 0; i < vocab_size; ++i) {
    const float pv = probs[i];
    if (!std::isfinite(pv) || pv < 0.0f) {
      throw std::invalid_argument("probabilities must be finite and non-negative");
    }
    double mass = static_cast<double>(pv) * scale_nn;
    if (use_match && i == static_cast<int>(match_tok)) {
      mass += bonus_m;
    }
    const std::uint32_t f = 1u + static_cast<std::uint32_t>(mass);
    freqs_out[i] = f;
    sum += f;
    if (f > max_f) {
      max_f = f;
      max_i = i;
    }
  }
  if (sum < tot_scale) {
    freqs_out[max_i] += (tot_scale - sum);
  } else if (sum > tot_scale) {
    std::uint32_t excess = sum - tot_scale;
    for (int i = max_i; excess > 0u; i = (i + 1) % vocab_size) {
      if (freqs_out[i] > 1u) {
        const std::uint32_t take = std::min(excess, freqs_out[i] - 1u);
        freqs_out[i] -= take;
        excess -= take;
      }
    }
  }
  std::uint32_t c = 0u;
  for (int i = 0; i < vocab_size; ++i) {
    cum_out[i] = c;
    c += freqs_out[i];
  }
  cum_out[vocab_size] = c;
}

void quantize_probs_o1_exact(const float* probs, int vocab_size,
                             std::uint32_t* freqs_out, std::uint32_t* cum_out) {
  quantize_probs_exact(probs, vocab_size, kDrcO1NnTot, false, 0u, 0.0, freqs_out, cum_out);
}

DirectRangeCoder DirectRangeCoder::create_encoder(int batch_size, int vocab_size, bool enable_match,
                                                  std::uint32_t ht_size) {
  if (batch_size < 1 || batch_size > 255) {
    throw std::invalid_argument("DirectRangeCoder batch_size must be in [1, 255]");
  }
  if (vocab_size < 2 || vocab_size > 65536) {
    throw std::invalid_argument("DirectRangeCoder vocab_size must be in [2, 65536]");
  }
  DirectRangeCoder st;
  st.batch_size_ = batch_size;
  st.vocab_size_ = vocab_size;
  st.enable_match_ = enable_match;
  st.is_decoder_ = false;
  st.enc_.reset();
  st.mc_.init(batch_size, ht_size);
  st.freqs_.resize(static_cast<std::size_t>(vocab_size));
  st.cum_.resize(static_cast<std::size_t>(vocab_size) + 1u);
  return st;
}

DirectRangeCoder DirectRangeCoder::create_decoder(int batch_size, int vocab_size, bool enable_match,
                                                  const std::uint8_t* data, std::size_t nbytes,
                                                  std::uint32_t ht_size) {
  if (batch_size < 1 || batch_size > 255) {
    throw std::invalid_argument("DirectRangeCoder batch_size must be in [1, 255]");
  }
  if (vocab_size < 2 || vocab_size > 65536) {
    throw std::invalid_argument("DirectRangeCoder vocab_size must be in [2, 65536]");
  }
  DirectRangeCoder st;
  st.batch_size_ = batch_size;
  st.vocab_size_ = vocab_size;
  st.enable_match_ = enable_match;
  st.is_decoder_ = true;
  st.dec_.init(data, nbytes);
  st.mc_.init(batch_size, ht_size);
  st.freqs_.resize(static_cast<std::size_t>(vocab_size));
  st.cum_.resize(static_cast<std::size_t>(vocab_size) + 1u);
  return st;
}

void DirectRangeCoder::encode_step(const float* probs_tok, const std::uint16_t* toks,
                                   const float* probs_case, const std::uint8_t* cases,
                                   const std::uint8_t* n_alphas) {
  if (is_decoder_) {
    throw std::logic_error("cannot call encode_step on decoder instance");
  }
  for (int b = 0; b < batch_size_; ++b) {
    const float* p = probs_tok + static_cast<std::size_t>(b) * static_cast<std::size_t>(vocab_size_);
    const std::uint16_t tok = toks[b];
    if (static_cast<int>(tok) >= vocab_size_) {
      throw std::invalid_argument("token id out of vocab range");
    }
    std::uint16_t mtok = 0u;
    double g = 0.0;
    int bk = 0;
    const bool has_m = enable_match_ ? mc_.query(b, mtok, g, bk) : false;

    quantize_probs_exact(p, vocab_size_, kDrcTotScale, has_m, mtok, g, freqs_.data(), cum_.data());
    enc_.encode_freq(cum_[tok], freqs_[tok], kDrcTotScale);

    const double p_nn = std::max<double>(p[tok], 1e-12);
    total_nn_bits_ += -std::log2(p_nn);
    total_mix_bits_ += -std::log2(static_cast<double>(freqs_[tok]) / static_cast<double>(kDrcTotScale));

    if (enable_match_) {
      mc_.update(b, tok, has_m, mtok, bk, p_nn);
    }
  }

  if (probs_case != nullptr && cases != nullptr && n_alphas != nullptr) {
    std::uint32_t f4[4];
    std::uint32_t c4[5];
    for (int b = 0; b < batch_size_; ++b) {
      const std::uint8_t na = n_alphas[b];
      if (na == 0u) continue;
      const int k_valid = (na == 1u) ? 2 : 4;
      const std::uint8_t cv = cases[b];
      if (static_cast<int>(cv) >= k_valid) {
        throw std::invalid_argument("case symbol out of valid range");
      }
      quantize_case_exact(probs_case + static_cast<std::size_t>(b) * 4u, k_valid, kDrcTotScale, f4, c4);
      enc_.encode_freq(c4[cv], f4[cv], kDrcTotScale);
      total_case_bits_ += -std::log2(static_cast<double>(f4[cv]) / static_cast<double>(kDrcTotScale));
    }
  }
}

void DirectRangeCoder::decode_tok_step(const float* probs_tok, std::uint16_t* toks_out) {
  if (!is_decoder_) {
    throw std::logic_error("cannot call decode_tok_step on encoder instance");
  }
  for (int b = 0; b < batch_size_; ++b) {
    const float* p = probs_tok + static_cast<std::size_t>(b) * static_cast<std::size_t>(vocab_size_);
    std::uint16_t mtok = 0u;
    double g = 0.0;
    int bk = 0;
    const bool has_m = enable_match_ ? mc_.query(b, mtok, g, bk) : false;

    quantize_probs_exact(p, vocab_size_, kDrcTotScale, has_m, mtok, g, freqs_.data(), cum_.data());
    const std::uint32_t val = dec_.get_freq(kDrcTotScale);
    int lo = 0;
    int hi = vocab_size_;
    while (lo + 1 < hi) {
      const int mid = (lo + hi) >> 1;
      if (cum_[static_cast<std::size_t>(mid)] <= val) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const std::uint16_t tok = static_cast<std::uint16_t>(lo);
    dec_.update(cum_[tok], freqs_[tok]);
    toks_out[b] = tok;

    if (enable_match_) {
      const double p_nn = std::max<double>(p[tok], 1e-12);
      mc_.update(b, tok, has_m, mtok, bk, p_nn);
    }
  }
}

void DirectRangeCoder::decode_case_step(const float* probs_case, const std::uint8_t* n_alphas,
                                        std::uint8_t* cases_out) {
  if (!is_decoder_) {
    throw std::logic_error("cannot call decode_case_step on encoder instance");
  }
  std::uint32_t f4[4];
  std::uint32_t c4[5];
  for (int b = 0; b < batch_size_; ++b) {
    const std::uint8_t na = n_alphas[b];
    if (na == 0u) {
      cases_out[b] = 0u;
      continue;
    }
    const int k_valid = (na == 1u) ? 2 : 4;
    quantize_case_exact(probs_case + static_cast<std::size_t>(b) * 4u, k_valid, kDrcTotScale, f4, c4);
    const std::uint32_t val = dec_.get_freq(kDrcTotScale);
    int sym = 0;
    while (sym + 1 < k_valid && c4[sym + 1] <= val) {
      ++sym;
    }
    dec_.update(c4[sym], f4[sym]);
    cases_out[b] = static_cast<std::uint8_t>(sym);
  }
}

void DirectRangeCoder::encode_segment_o1(int seg_len,
                                         const std::uint16_t* toks,
                                         const std::uint32_t* cum_tok,
                                         const std::uint32_t* freq_tok,
                                         const std::uint8_t* cases,
                                         const std::uint8_t* n_alphas,
                                         const std::uint32_t* cum_case,
                                         const std::uint32_t* freq_case) {
  if (is_decoder_) {
    throw std::logic_error("cannot call encode_segment_o1 on decoder instance");
  }
  if (seg_len < 0) {
    throw std::invalid_argument("seg_len must be >= 0");
  }
  for (int t = 0; t < seg_len; ++t) {
    const std::size_t row = static_cast<std::size_t>(t) * static_cast<std::size_t>(batch_size_);
    for (int b = 0; b < batch_size_; ++b) {
      const std::size_t idx = row + static_cast<std::size_t>(b);
      const std::uint16_t tok = toks[idx];
      if (static_cast<int>(tok) >= vocab_size_) {
        throw std::invalid_argument("token id out of vocab range");
      }
      const std::uint32_t ct = cum_tok[idx];
      const std::uint32_t ft = freq_tok[idx];
      std::uint16_t mtok = 0u;
      double g = 0.0;
      int bk = 0;
      const bool has_m = enable_match_ ? mc_.query(b, mtok, g, bk) : false;

      const double p_nn = static_cast<double>(ft) / static_cast<double>(kDrcO1NnTot);
      total_nn_bits_ += -std::log2(std::max(p_nn, 1e-12));

      if (has_m && g > 1e-5) {
        const std::uint32_t g_scale = static_cast<std::uint32_t>(
            std::round(static_cast<double>(kDrcO1NnTot) * (g / std::max(1.0 - g, 0.05))));
        const std::uint32_t tot = kDrcO1NnTot + g_scale;
        const std::uint32_t c_eff = (tok > mtok) ? (ct + g_scale) : ct;
        const std::uint32_t f_eff = (tok == mtok) ? (ft + g_scale) : ft;
        enc_.encode_freq(c_eff, f_eff, tot);
        total_mix_bits_ += -std::log2(static_cast<double>(f_eff) / static_cast<double>(tot));
      } else {
        enc_.encode_freq(ct, ft, kDrcO1NnTot);
        total_mix_bits_ += -std::log2(std::max(p_nn, 1e-12));
      }
      if (enable_match_) {
        mc_.update(b, tok, has_m, mtok, bk, p_nn);
      }
    }
    if (cases != nullptr && n_alphas != nullptr && cum_case != nullptr && freq_case != nullptr) {
      for (int b = 0; b < batch_size_; ++b) {
        const std::size_t idx = row + static_cast<std::size_t>(b);
        if (n_alphas[idx] == 0u) continue;
        const std::uint32_t fc = freq_case[idx];
        enc_.encode_freq(cum_case[idx], fc, kDrcO1NnTot);
        total_case_bits_ += -std::log2(static_cast<double>(fc) / static_cast<double>(kDrcO1NnTot));
      }
    }
  }
}

void DirectRangeCoder::decode_tok_step_o1(const std::uint32_t* cum_nn, const std::uint32_t* freq_nn,
                                          std::uint16_t* toks_out) {
  if (!is_decoder_) {
    throw std::logic_error("cannot call decode_tok_step_o1 on encoder instance");
  }
  for (int b = 0; b < batch_size_; ++b) {
    const std::uint32_t* cn = cum_nn + static_cast<std::size_t>(b) * (static_cast<std::size_t>(vocab_size_) + 1u);
    const std::uint32_t* fn = freq_nn + static_cast<std::size_t>(b) * static_cast<std::size_t>(vocab_size_);
    std::uint16_t mtok = 0u;
    double g = 0.0;
    int bk = 0;
    const bool has_m = enable_match_ ? mc_.query(b, mtok, g, bk) : false;

    std::uint16_t tok = 0u;
    if (has_m && g > 1e-5) {
      const std::uint32_t g_scale = static_cast<std::uint32_t>(
          std::round(static_cast<double>(kDrcO1NnTot) * (g / std::max(1.0 - g, 0.05))));
      const std::uint32_t tot = kDrcO1NnTot + g_scale;
      const std::uint32_t val = dec_.get_freq(tot);
      const std::uint32_t c_m = cn[mtok];
      const std::uint32_t f_m = fn[mtok];
      if (val < c_m) {
        int lo = 0;
        int hi = static_cast<int>(mtok);
        while (lo + 1 < hi) {
          const int mid = (lo + hi) >> 1;
          if (cn[mid] <= val) lo = mid; else hi = mid;
        }
        tok = static_cast<std::uint16_t>(lo);
        dec_.update(cn[tok], fn[tok]);
      } else if (val < c_m + f_m + g_scale) {
        tok = mtok;
        dec_.update(c_m, f_m + g_scale);
      } else {
        const std::uint32_t adj = val - g_scale;
        int lo = static_cast<int>(mtok) + 1;
        int hi = vocab_size_;
        while (lo + 1 < hi) {
          const int mid = (lo + hi) >> 1;
          if (cn[mid] <= adj) lo = mid; else hi = mid;
        }
        tok = static_cast<std::uint16_t>(lo);
        dec_.update(cn[tok] + g_scale, fn[tok]);
      }
    } else {
      const std::uint32_t val = dec_.get_freq(kDrcO1NnTot);
      int lo = 0;
      int hi = vocab_size_;
      while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cn[mid] <= val) lo = mid; else hi = mid;
      }
      tok = static_cast<std::uint16_t>(lo);
      dec_.update(cn[tok], fn[tok]);
    }
    toks_out[b] = tok;
    if (enable_match_) {
      const double p_nn = static_cast<double>(fn[tok]) / static_cast<double>(kDrcO1NnTot);
      mc_.update(b, tok, has_m, mtok, bk, p_nn);
    }
  }
}

void DirectRangeCoder::decode_case_step_o1(const std::uint32_t* cum_c4, const std::uint32_t* freq_c4,
                                           const std::uint8_t* n_alphas, std::uint8_t* cases_out) {
  if (!is_decoder_) {
    throw std::logic_error("cannot call decode_case_step_o1 on encoder instance");
  }
  for (int b = 0; b < batch_size_; ++b) {
    const std::uint8_t na = n_alphas[b];
    if (na == 0u) {
      cases_out[b] = 0u;
      continue;
    }
    const int k_valid = (na == 1u) ? 2 : 4;
    const std::uint32_t* cc = cum_c4 + static_cast<std::size_t>(b) * 5u;
    const std::uint32_t* fc = freq_c4 + static_cast<std::size_t>(b) * 4u;
    const std::uint32_t val = dec_.get_freq(kDrcO1NnTot);
    int sym = 0;
    while (sym + 1 < k_valid && cc[sym + 1] <= val) {
      ++sym;
    }
    dec_.update(cc[sym], fc[sym]);
    cases_out[b] = static_cast<std::uint8_t>(sym);
  }
}

std::vector<std::uint8_t> DirectRangeCoder::finish_and_take() {
  if (is_decoder_) {
    throw std::logic_error("cannot call finish_and_take on decoder instance");
  }
  enc_.finish();
  return enc_.out;
}

DirectRangeStats DirectRangeCoder::stats() const noexcept {
  return {
      total_nn_bits_,
      total_mix_bits_,
      total_case_bits_,
      mc_.match_hits(),
      mc_.match_proposals(),
      enc_.out.size(),
  };
}

}  // namespace ingine::wave37
