// Offline C++20 O(1) 64-bit Direct Range Coder + causal rolling exact-match mixer.
//
// Folded in from Exp 11 Stage 3D / Stage 3D-2 (100% deterministic blind decode, sha256_exact=true,
// tokenizer-agnostic flat-BPE default with optional case side-channel for <25M static quotient-v3).
//
// Zero network/API calls, CUDA-free, deterministic, and fail-closed.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ingine::wave37 {

inline constexpr std::uint64_t kDrcTop = 1ULL << 56;
inline constexpr std::uint64_t kDrcBot = 1ULL << 40;
inline constexpr std::uint32_t kDrcTotScale = 1u << 22;   // full-prob path
inline constexpr std::uint32_t kDrcO1NnTot = 1u << 20;    // O(1) segment path (1,048,576)
inline constexpr std::uint32_t kDrcDefaultHtSize = 1u << 23;  // 8M buckets (64 MB across ht3+ht6)

struct DirectRangeStats {
  double total_nn_bits = 0.0;
  double total_mix_bits = 0.0;
  double total_case_bits = 0.0;
  std::uint64_t match_hits = 0;
  std::uint64_t match_proposals = 0;
  std::size_t encoded_bytes = 0;
};

struct RangeEncoder64 {
  std::uint64_t low = 0;
  std::uint64_t range = ~0ULL;
  bool finished = false;
  std::vector<std::uint8_t> out;

  void reset();
  void encode_freq(std::uint32_t cum, std::uint32_t freq, std::uint32_t tot);
  void finish();
};

struct RangeDecoder64 {
  std::uint64_t low = 0;
  std::uint64_t range = ~0ULL;
  std::uint64_t code = 0;
  const std::uint8_t* ptr = nullptr;
  const std::uint8_t* end = nullptr;

  void init(const std::uint8_t* data, std::size_t n);
  std::uint32_t get_freq(std::uint32_t tot);
  void update(std::uint32_t cum, std::uint32_t freq);
};

// Cross-lane & same-lane 3/6-token exact-match pointer cache with conservatively initialized
// online log-loss GD convex gate g in [0, 0.96] per match-length bucket.
class CausalMatchCache {
 public:
  static constexpr int kNumBuckets = 8;

  void init(int batch_size, std::uint32_t ht_size = kDrcDefaultHtSize);
  bool query(int lane, std::uint16_t& pred_tok, double& g_out, int& bucket_out);
  void update(int lane, std::uint16_t actual_tok, bool had_match, std::uint16_t pred_tok,
              int bucket, double p_nn_actual);

  [[nodiscard]] std::uint64_t match_hits() const noexcept { return match_hits_; }
  [[nodiscard]] std::uint64_t match_proposals() const noexcept { return match_proposals_; }
  [[nodiscard]] double gate_for_bucket(int bucket) const noexcept;

 private:
  static std::uint32_t hash32(std::uint32_t x) noexcept;
  static int bucket_for_len(std::uint32_t mlen) noexcept;

  int batch_size_ = 1;
  std::uint32_t ht_mask_ = kDrcDefaultHtSize - 1u;
  std::vector<std::vector<std::uint16_t>> lanes_;
  std::vector<std::uint32_t> ht3_;
  std::vector<std::uint32_t> ht6_;
  std::vector<int> lane_msrc_;
  std::vector<std::uint32_t> lane_mpos_;
  std::vector<std::uint32_t> lane_mlen_;
  std::array<double, kNumBuckets> bucket_logit_{};
  std::uint64_t match_proposals_ = 0;
  std::uint64_t match_hits_ = 0;
};

// Exact integer quantization of a probability distribution p[0..V-1] summing to `tot_scale`
// with floor >= 1 per symbol (matches Exp 11 GPU/CPU quantizers bit-for-bit).
void quantize_probs_exact(const float* probs, int vocab_size, std::uint32_t tot_scale,
                          bool use_match, std::uint16_t match_tok, double g,
                          std::uint32_t* freqs_out, std::uint32_t* cum_out);

// O(1)-path helper matching gpu_quantize_probs_full / gpu_quantize_probs_gather (O1_NN_TOT = 1<<20).
void quantize_probs_o1_exact(const float* probs, int vocab_size,
                             std::uint32_t* freqs_out, std::uint32_t* cum_out);

// Tokenizer-agnostic O(1) 64-bit Direct Range Coder + causal match mixer.
// Flat-BPE default: pass nullptr for optional case side-channel arrays.
class DirectRangeCoder {
 public:
  static DirectRangeCoder create_encoder(int batch_size, int vocab_size, bool enable_match = true,
                                         std::uint32_t ht_size = kDrcDefaultHtSize);
  static DirectRangeCoder create_decoder(int batch_size, int vocab_size, bool enable_match,
                                         const std::uint8_t* data, std::size_t nbytes,
                                         std::uint32_t ht_size = kDrcDefaultHtSize);

  // Full-probability step encode/decode (uses kDrcTotScale = 1<<22).
  void encode_step(const float* probs_tok, const std::uint16_t* toks,
                   const float* probs_case = nullptr, const std::uint8_t* cases = nullptr,
                   const std::uint8_t* n_alphas = nullptr);
  void decode_tok_step(const float* probs_tok, std::uint16_t* toks_out);
  void decode_case_step(const float* probs_case, const std::uint8_t* n_alphas,
                        std::uint8_t* cases_out);

  // O(1)-per-token segment encoder (time-major [seg_len, B], uses kDrcO1NnTot = 1<<20).
  void encode_segment_o1(int seg_len,
                         const std::uint16_t* toks,
                         const std::uint32_t* cum_tok,
                         const std::uint32_t* freq_tok,
                         const std::uint8_t* cases = nullptr,
                         const std::uint8_t* n_alphas = nullptr,
                         const std::uint32_t* cum_case = nullptr,
                         const std::uint32_t* freq_case = nullptr);

  // Standalone blind O(log V) decoder matching encode_segment_o1 bit-for-bit.
  void decode_tok_step_o1(const std::uint32_t* cum_nn, const std::uint32_t* freq_nn,
                          std::uint16_t* toks_out);
  void decode_case_step_o1(const std::uint32_t* cum_c4, const std::uint32_t* freq_c4,
                           const std::uint8_t* n_alphas, std::uint8_t* cases_out);

  std::vector<std::uint8_t> finish_and_take();
  [[nodiscard]] DirectRangeStats stats() const noexcept;
  [[nodiscard]] int batch_size() const noexcept { return batch_size_; }
  [[nodiscard]] int vocab_size() const noexcept { return vocab_size_; }
  [[nodiscard]] bool is_decoder() const noexcept { return is_decoder_; }

 private:
  DirectRangeCoder() = default;

  int batch_size_ = 1;
  int vocab_size_ = 256;
  bool enable_match_ = true;
  bool is_decoder_ = false;
  RangeEncoder64 enc_;
  RangeDecoder64 dec_;
  CausalMatchCache mc_;
  std::vector<std::uint32_t> freqs_;
  std::vector<std::uint32_t> cum_;
  double total_nn_bits_ = 0.0;
  double total_mix_bits_ = 0.0;
  double total_case_bits_ = 0.0;
};

}  // namespace ingine::wave37
