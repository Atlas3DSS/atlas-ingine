#include "core/ops.h"
#include "core/ops_exl3_host.h"

#include "core/act.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace ingine::ops {

ActRounding default_act_rounding() noexcept {
  return kActIsFP16 ? ActRounding::Fp16RnSat : ActRounding::Bf16Rn;
}

EmbedQ4RmsNormDesc make_inkling_embed_q4_desc(int tokens, int vocab_size, bool allow_pdl) noexcept {
  EmbedQ4RmsNormDesc desc;
  desc.tokens = tokens;
  desc.vocab_size = vocab_size;
  desc.hidden_size = 2304;
  desc.token_dtype = DType::I64;
  desc.weight_storage_dtype = DType::U8;
  desc.weight_layout = PackedLayout::Q4_0_SoA_1296;
  desc.weight_row_bytes = 1296;
  desc.norm_weight_dtype = DType::FP32;
  desc.output_dtype = DType::FP32;
  desc.accumulator_dtype = DType::FP32;
  desc.output_rounding = default_act_rounding();
  desc.out_row_stride = 2304;
  desc.eps = 1e-6f;
  desc.allow_pdl = allow_pdl;
  return desc;
}

void validate_embed_q4_rmsnorm_desc(const EmbedQ4RmsNormDesc& desc) {
  if (desc.tokens < 1) throw std::invalid_argument("embed_q4_rmsnorm: tokens must be >= 1");
  if (desc.vocab_size < 1) throw std::invalid_argument("embed_q4_rmsnorm: vocab_size must be >= 1");
  if (desc.hidden_size <= 0 || (desc.hidden_size % 32) != 0) {
    throw std::invalid_argument("embed_q4_rmsnorm: hidden_size must be positive and a multiple of 32");
  }
  if (desc.token_dtype != DType::I64) throw std::invalid_argument("embed_q4_rmsnorm: token_dtype must be I64");
  if (desc.weight_storage_dtype != DType::U8 || desc.weight_layout != PackedLayout::Q4_0_SoA_1296) {
    throw std::invalid_argument("embed_q4_rmsnorm: weight layout must be U8 Q4_0_SoA_1296");
  }
  const std::size_t expect_row_bytes =
      static_cast<std::size_t>(desc.hidden_size / 2) + static_cast<std::size_t>(desc.hidden_size / 32) * 2;
  if (desc.weight_row_bytes != expect_row_bytes) {
    throw std::invalid_argument("embed_q4_rmsnorm: unexpected weight_row_bytes " +
                                std::to_string(desc.weight_row_bytes));
  }
  if (desc.norm_weight_dtype != DType::FP32) {
    throw std::invalid_argument("embed_q4_rmsnorm: norm_weight_dtype must be FP32");
  }
  if (desc.output_dtype != DType::FP32 || desc.accumulator_dtype != DType::FP32) {
    throw std::invalid_argument("embed_q4_rmsnorm: output and accumulator dtypes must be FP32");
  }
  if (desc.out_row_stride < desc.hidden_size) {
    throw std::invalid_argument("embed_q4_rmsnorm: out_row_stride must be >= hidden_size");
  }
  if (!(desc.eps > 0.f) || !std::isfinite(desc.eps)) {
    throw std::invalid_argument("embed_q4_rmsnorm: eps must be finite and positive");
  }
}

void validate_dense_gemm_desc(const DenseGemmDesc& desc) {
  if (desc.M <= 0 || desc.N <= 0 || desc.K <= 0) {
    throw std::invalid_argument("dense_gemm: M, N, K must be positive");
  }
  if (desc.lda < desc.K || desc.ldb < desc.K || desc.ldc < desc.N) {
    throw std::invalid_argument("dense_gemm: invalid leading dimension stride");
  }
  if (desc.input_dtype != DType::BF16 && desc.input_dtype != DType::FP16) {
    throw std::invalid_argument("dense_gemm: input_dtype must be BF16 or FP16");
  }
  if (desc.output_dtype != desc.input_dtype && desc.output_dtype != DType::FP32) {
    throw std::invalid_argument("dense_gemm: output_dtype must match input_dtype or be FP32");
  }
  if (desc.accumulator_dtype != DType::FP32) {
    throw std::invalid_argument("dense_gemm: accumulator_dtype must be FP32");
  }
  if (desc.max_workspace_bytes == 0) {
    throw std::invalid_argument("dense_gemm: max_workspace_bytes must be positive");
  }
}

void validate_token_ids(const std::int64_t* host_token_ids, int tokens, int vocab_size) {
  if (vocab_size < 1) throw std::invalid_argument("token bounds: vocab_size must be >= 1");
  if (tokens < 0) throw std::invalid_argument("token bounds: tokens must be >= 0");
  if (tokens == 0) return;
  if (!host_token_ids) throw std::invalid_argument("token bounds: null host_token_ids");
  for (int m = 0; m < tokens; ++m) {
    const std::int64_t tok = host_token_ids[m];
    if (tok < 0 || tok >= static_cast<std::int64_t>(vocab_size)) {
      throw std::out_of_range("embed_q4_rmsnorm: token id " + std::to_string(tok) +
                              " out of vocabulary range [0, " + std::to_string(vocab_size) + ")");
    }
  }
}

void validate_token_ids_i32(const std::int32_t* host_token_ids, int tokens, int vocab_size) {
  if (vocab_size < 1) throw std::invalid_argument("token bounds: vocab_size must be >= 1");
  if (tokens < 0) throw std::invalid_argument("token bounds: tokens must be >= 0");
  if (tokens == 0) return;
  if (!host_token_ids) throw std::invalid_argument("token bounds: null host_token_ids");
  for (int m = 0; m < tokens; ++m) {
    const std::int32_t tok = host_token_ids[m];
    if (tok < 0 || tok >= vocab_size) {
      throw std::out_of_range("token id " + std::to_string(tok) + " out of vocabulary range [0, " +
                              std::to_string(vocab_size) + ")");
    }
  }
}

void check_deferred_token_bounds(std::uint32_t invalid_token_flag, int vocab_size) {
  if (invalid_token_flag != 0u) {
    throw std::out_of_range("embed_q4_rmsnorm: deferred token-bounds check failed for vocabulary range [0, " +
                            std::to_string(vocab_size) + ")");
  }
}

void decode_q4_0_row(const std::uint8_t* row_bytes, int hidden_size, float* out_f32) {
  if (!row_bytes || !out_f32) throw std::invalid_argument("decode_q4_0_row: null pointer");
  if (hidden_size <= 0 || (hidden_size % 32) != 0) {
    throw std::invalid_argument("decode_q4_0_row: hidden_size must be a positive multiple of 32");
  }
  const int nib_bytes = hidden_size / 2;
  const int blocks = hidden_size / 32;
  const std::uint8_t* scales = row_bytes + nib_bytes;
  for (int b = 0; b < blocks; ++b) {
    std::uint16_t d_bits = 0;
    std::memcpy(&d_bits, scales + std::size_t(b) * 2, 2);
    const float d_raw = act::host_fp16_bits_to_float(d_bits);
    const float d = std::isfinite(d_raw) ? d_raw : 0.f;
    const float m8d = -8.0f * d;
    const int base = b * 32;
    for (int j = 0; j < 32; ++j) {
      const std::uint8_t byte = row_bytes[(base + j) >> 1];
      const std::uint8_t nib = ((j & 1) != 0) ? (byte >> 4) : (byte & 0x0fu);
      out_f32[base + j] = std::fmaf(static_cast<float>(nib), d, m8d);
    }
  }
}

namespace {

float round_output(float x, ActRounding rounding) noexcept {
  switch (rounding) {
    case ActRounding::None: return x;
    case ActRounding::Bf16Rn: return act::host_bf16_bits_to_float(act::host_float_to_bf16_bits(x));
    case ActRounding::Fp16RnSat: return act::host_fp16_bits_to_float(act::host_float_to_fp16_bits(x));
  }
  return x;
}

}  // namespace

DispatchPath run_embed_q4_rmsnorm_fallback(const EmbedQ4RmsNormDesc& desc, const EmbedQ4RmsNormArgs& args,
                                           hal::StreamHandle stream) {
  validate_embed_q4_rmsnorm_desc(desc);
  if (!args.token_ids || !args.table_q4 || !args.norm_weight || !args.out) {
    throw std::invalid_argument("embed_q4_rmsnorm: null buffer argument");
  }
  if (hal::is_stream_capturing(stream)) {
    throw std::runtime_error("embed_q4_rmsnorm portable fallback cannot run inside graph capture");
  }
  if (desc.token_bounds == TokenBoundsMode::DeferredFlag && args.invalid_token_flag == nullptr) {
    throw std::invalid_argument("embed_q4_rmsnorm: TokenBoundsMode::DeferredFlag requires invalid_token_flag");
  }

  const int M = desc.tokens;
  const int H = desc.hidden_size;
  std::vector<std::int64_t> host_tokens(static_cast<std::size_t>(M));
  std::vector<float> host_norm(static_cast<std::size_t>(H));
  hal::memcpy_d2h_async(host_tokens.data(), args.token_ids, host_tokens.size() * sizeof(std::int64_t), stream);
  hal::memcpy_d2h_async(host_norm.data(), args.norm_weight, host_norm.size() * sizeof(float), stream);
  hal::stream_synchronize(stream);

  auto set_flag = [&](std::uint32_t value) {
    if (args.invalid_token_flag != nullptr) {
      hal::memcpy_h2d_async(args.invalid_token_flag, &value, sizeof(value), stream);
      hal::stream_synchronize(stream);
    }
  };

  try {
    validate_token_ids(host_tokens.data(), M, desc.vocab_size);
    set_flag(0u);
  } catch (const std::out_of_range&) {
    set_flag(1u);
    if (desc.token_bounds == TokenBoundsMode::DeferredFlag) return DispatchPath::PortableFallback;
    throw;
  }

  std::vector<std::uint8_t> host_rows(static_cast<std::size_t>(M) * desc.weight_row_bytes);
  const auto* tbl = static_cast<const std::uint8_t*>(args.table_q4);
  for (int m = 0; m < M; ++m) {
    const std::size_t tok = static_cast<std::size_t>(host_tokens[m]);
    hal::memcpy_d2h_async(host_rows.data() + static_cast<std::size_t>(m) * desc.weight_row_bytes,
                          tbl + tok * desc.weight_row_bytes, desc.weight_row_bytes, stream);
  }
  hal::stream_synchronize(stream);

  std::vector<float> decoded(static_cast<std::size_t>(H));
  std::vector<float> host_out(static_cast<std::size_t>(M) * static_cast<std::size_t>(H));
  for (int m = 0; m < M; ++m) {
    const std::uint8_t* row = host_rows.data() + static_cast<std::size_t>(m) * desc.weight_row_bytes;
    decode_q4_0_row(row, H, decoded.data());
    float ss = 0.f;
    for (int j = 0; j < H; ++j) ss += decoded[j] * decoded[j];
    const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(H) + desc.eps);
    float* out_row = host_out.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(H);
    for (int j = 0; j < H; ++j) {
      out_row[j] = round_output(decoded[j] * rinv * host_norm[j], desc.output_rounding);
    }
  }

  if (desc.out_row_stride == H) {
    hal::memcpy_h2d_async(args.out, host_out.data(), host_out.size() * sizeof(float), stream);
  } else {
    for (int m = 0; m < M; ++m) {
      hal::memcpy_h2d_async(args.out + static_cast<std::size_t>(m) * static_cast<std::size_t>(desc.out_row_stride),
                            host_out.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(H),
                            static_cast<std::size_t>(H) * sizeof(float), stream);
    }
  }
  hal::stream_synchronize(stream);
  return DispatchPath::PortableFallback;
}

DispatchPath run_dense_gemm_fallback(const DenseGemmDesc& desc, const DenseGemmArgs& args,
                                     hal::StreamHandle stream) {
  validate_dense_gemm_desc(desc);
  if (!args.a || !args.b || !args.c) {
    throw std::invalid_argument("dense_gemm: null buffer argument");
  }
  if (hal::is_stream_capturing(stream)) {
    throw std::runtime_error("dense_gemm portable fallback cannot run inside graph capture");
  }

  const std::size_t M = static_cast<std::size_t>(desc.M);
  const std::size_t N = static_cast<std::size_t>(desc.N);
  const std::size_t K = static_cast<std::size_t>(desc.K);
  const std::size_t lda = static_cast<std::size_t>(desc.lda);
  const std::size_t ldb = static_cast<std::size_t>(desc.ldb);
  const std::size_t ldc = static_cast<std::size_t>(desc.ldc);

  std::vector<std::uint16_t> host_a(M * lda);
  std::vector<std::uint16_t> host_b(N * ldb);
  hal::memcpy_d2h_async(host_a.data(), args.a, host_a.size() * sizeof(std::uint16_t), stream);
  hal::memcpy_d2h_async(host_b.data(), args.b, host_b.size() * sizeof(std::uint16_t), stream);
  hal::stream_synchronize(stream);

  const bool in_fp16 = (desc.input_dtype == DType::FP16);
  auto load_in = [in_fp16](std::uint16_t bits) noexcept {
    return in_fp16 ? act::host_fp16_bits_to_float(bits) : act::host_bf16_bits_to_float(bits);
  };

  std::vector<float> out_f32(M * N, 0.0f);
  for (std::size_t m = 0; m < M; ++m) {
    const std::uint16_t* a_row = host_a.data() + m * lda;
    for (std::size_t n = 0; n < N; ++n) {
      const std::uint16_t* b_row = host_b.data() + n * ldb;
      float acc = 0.0f;
      for (std::size_t k = 0; k < K; ++k) {
        acc += load_in(a_row[k]) * load_in(b_row[k]);
      }
      out_f32[m * N + n] = acc;
    }
  }

  if (desc.output_dtype == DType::FP32) {
    if (ldc == N) {
      hal::memcpy_h2d_async(args.c, out_f32.data(), out_f32.size() * sizeof(float), stream);
    } else {
      auto* dst = static_cast<float*>(args.c);
      for (std::size_t m = 0; m < M; ++m) {
        hal::memcpy_h2d_async(dst + m * ldc, out_f32.data() + m * N, N * sizeof(float), stream);
      }
    }
  } else {
    const bool out_fp16 = (desc.output_dtype == DType::FP16);
    std::vector<std::uint16_t> out_16(M * N);
    for (std::size_t i = 0; i < out_f32.size(); ++i) {
      out_16[i] = out_fp16 ? act::host_float_to_fp16_bits(out_f32[i])
                           : act::host_float_to_bf16_bits(out_f32[i]);
    }
    if (ldc == N) {
      hal::memcpy_h2d_async(args.c, out_16.data(), out_16.size() * sizeof(std::uint16_t), stream);
    } else {
      auto* dst = static_cast<std::uint16_t*>(args.c);
      for (std::size_t m = 0; m < M; ++m) {
        hal::memcpy_h2d_async(dst + m * ldc, out_16.data() + m * N, N * sizeof(std::uint16_t), stream);
      }
    }
  }
  hal::stream_synchronize(stream);
  return DispatchPath::PortableFallback;
}

float decode_exl3_mcg_code(std::uint32_t st16) noexcept {
  const std::uint32_t p = (st16 & 0xffffu) * 0xCBAC1FEDu;
  const std::uint32_t u = (p & 0x8fff8fffu) ^ 0x3b603b60u;
  const float lo = act::host_fp16_bits_to_float(static_cast<std::uint16_t>(u & 0xffffu));
  const float hi = act::host_fp16_bits_to_float(static_cast<std::uint16_t>(u >> 16));
  return act::host_fp16_bits_to_float(act::host_float_to_fp16_bits(lo + hi));
}

float decode_fp8_e4m3fn(std::uint8_t byte) noexcept {
  const std::uint32_t s = static_cast<std::uint32_t>(byte >> 7) << 31;
  const int e = static_cast<int>((byte >> 3) & 0x0fu);
  const int m = static_cast<int>(byte & 0x07u);
  if (e == 15 && m == 7) return 0.0f;
  float mag = 0.0f;
  if (e == 0) {
    mag = std::ldexp(static_cast<float>(m), -9);
  } else {
    mag = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
  }
  if (mag == 0.0f) {
    float z = 0.0f;
    std::memcpy(&z, &s, sizeof(z));
    return z;
  }
  return s ? -mag : mag;
}

void validate_exl3_dequant_desc(const Exl3DequantDesc& desc) {
  if (desc.bits != 2 && desc.bits != 3) {
    throw std::invalid_argument("exl3_dequant: bits must be 2 or 3");
  }
  if (desc.num_experts < 1 || desc.num_selected < 1) {
    throw std::invalid_argument("exl3_dequant: num_experts and num_selected must be >= 1");
  }
  if (desc.rows <= 0 || (desc.rows % 128) != 0 || desc.cols <= 0 || (desc.cols % 128) != 0) {
    throw std::invalid_argument("exl3_dequant: rows and cols must be positive multiples of 128");
  }
  if (desc.output_dtype != DType::FP32 && desc.output_dtype != DType::BF16 && desc.output_dtype != DType::FP16) {
    throw std::invalid_argument("exl3_dequant: output_dtype must be FP32, BF16, or FP16");
  }
  if (desc.max_storage_slice_bytes == 0) {
    throw std::invalid_argument("exl3_dequant: max_storage_slice_bytes must be > 0");
  }
}

void validate_exl3_moe_up_desc(const Exl3MoeUpDesc& desc) {
  if (desc.bits != 2 && desc.bits != 3) {
    throw std::invalid_argument("exl3_moe_up: bits must be 2 or 3");
  }
  if (desc.M < 1 || desc.num_experts < 1 || desc.top_k < 1) {
    throw std::invalid_argument("exl3_moe_up: M, num_experts, and top_k must be >= 1");
  }
  if (desc.hidden_size <= 0 || (desc.hidden_size % 128) != 0 ||
      desc.inter_size <= 0 || (desc.inter_size % 128) != 0) {
    throw std::invalid_argument("exl3_moe_up: hidden_size and inter_size must be positive multiples of 128");
  }
  if (desc.io_dtype != DType::FP32 && desc.io_dtype != DType::BF16 && desc.io_dtype != DType::FP16) {
    throw std::invalid_argument("exl3_moe_up: io_dtype must be FP32, BF16, or FP16");
  }
  if (!(desc.gate_softcap > 0.f) || !std::isfinite(desc.gate_softcap) ||
      !(desc.up_softcap > 0.f) || !std::isfinite(desc.up_softcap)) {
    throw std::invalid_argument("exl3_moe_up: softcaps must be finite and positive");
  }
}

void validate_exl3_moe_down_desc(const Exl3MoeDownDesc& desc) {
  if (desc.bits != 2 && desc.bits != 3) {
    throw std::invalid_argument("exl3_moe_down: bits must be 2 or 3");
  }
  if (desc.M < 1 || desc.num_experts < 1 || desc.top_k < 1) {
    throw std::invalid_argument("exl3_moe_down: M, num_experts, and top_k must be >= 1");
  }
  if (desc.hidden_size <= 0 || (desc.hidden_size % 128) != 0 ||
      desc.inter_size <= 0 || (desc.inter_size % 128) != 0) {
    throw std::invalid_argument("exl3_moe_down: hidden_size and inter_size must be positive multiples of 128");
  }
  if (desc.act_dtype != DType::FP32 && desc.act_dtype != DType::BF16 && desc.act_dtype != DType::FP16) {
    throw std::invalid_argument("exl3_moe_down: act_dtype must be FP32, BF16, or FP16");
  }
}

void validate_fp8_row_gemv_desc(const Fp8RowGemvDesc& desc) {
  if (desc.M < 1 || desc.rows < 1 || desc.cols < 1) {
    throw std::invalid_argument("fp8_row_gemv: M, rows, and cols must be >= 1");
  }
  if (desc.y_row_off < 0 || desc.x_stride < desc.cols || desc.k_stride < desc.cols ||
      desc.y_stride < desc.y_row_off + desc.rows) {
    throw std::invalid_argument("fp8_row_gemv: invalid stride");
  }
  if ((desc.input_dtype != DType::FP32 && desc.input_dtype != DType::BF16 && desc.input_dtype != DType::FP16) ||
      (desc.output_dtype != DType::FP32 && desc.output_dtype != DType::BF16 && desc.output_dtype != DType::FP16)) {
    throw std::invalid_argument("fp8_row_gemv: input and output dtypes must be FP32, BF16, or FP16");
  }
}

void validate_q4_row_gemv_desc(const Q4RowGemvDesc& desc) {
  if (desc.M < 1 || desc.rows < 1 || desc.cols < 32 || (desc.cols % 32) != 0) {
    throw std::invalid_argument("q4_row_gemv: M, rows >= 1 and cols must be a positive multiple of 32");
  }
  if (desc.y_row_off < 0 || desc.x_stride < desc.cols || desc.k_stride < desc.cols ||
      (desc.k_stride % 32) != 0 || desc.y_stride < desc.y_row_off + desc.rows) {
    throw std::invalid_argument("q4_row_gemv: invalid stride (k_stride must be a multiple of 32)");
  }
  if ((desc.input_dtype != DType::FP32 && desc.input_dtype != DType::BF16 && desc.input_dtype != DType::FP16) ||
      (desc.output_dtype != DType::FP32 && desc.output_dtype != DType::BF16 && desc.output_dtype != DType::FP16)) {
    throw std::invalid_argument("q4_row_gemv: input and output dtypes must be FP32, BF16, or FP16");
  }
}

namespace {

inline float load_typed_elem(const void* buf, DType dt, std::size_t idx) noexcept {
  if (dt == DType::FP32) {
    return static_cast<const float*>(buf)[idx];
  }
  const std::uint16_t bits = static_cast<const std::uint16_t*>(buf)[idx];
  return (dt == DType::FP16) ? act::host_fp16_bits_to_float(bits) : act::host_bf16_bits_to_float(bits);
}

inline float round_typed_scalar(float v, DType dt) noexcept {
  if (dt == DType::BF16) return act::host_bf16_bits_to_float(act::host_float_to_bf16_bits(v));
  if (dt == DType::FP16) return act::host_fp16_bits_to_float(act::host_float_to_fp16_bits(v));
  return v;
}

inline void store_typed_elem(void* buf, DType dt, std::size_t idx, float v) noexcept {
  if (dt == DType::FP32) {
    static_cast<float*>(buf)[idx] = v;
  } else if (dt == DType::FP16) {
    static_cast<std::uint16_t*>(buf)[idx] = act::host_float_to_fp16_bits(v);
  } else {
    static_cast<std::uint16_t*>(buf)[idx] = act::host_float_to_bf16_bits(v);
  }
}

struct UniqueExpertMap {
  std::vector<std::int32_t> unique_experts;
  std::vector<std::int32_t> local_idx;
};

UniqueExpertMap gather_unique_experts(const std::int32_t* host_idx, int count, int num_experts) {
  UniqueExpertMap out;
  out.local_idx.resize(static_cast<std::size_t>(count));
  std::unordered_map<std::int32_t, std::int32_t> seen;
  for (int i = 0; i < count; ++i) {
    const std::int32_t e = host_idx[i];
    if (e < 0 || e >= num_experts) {
      throw std::out_of_range("exl3: expert index " + std::to_string(e) + " out of range [0, " +
                              std::to_string(num_experts) + ")");
    }
    auto [it, inserted] = seen.emplace(e, static_cast<std::int32_t>(out.unique_experts.size()));
    if (inserted) out.unique_experts.push_back(e);
    out.local_idx[static_cast<std::size_t>(i)] = it->second;
  }
  return out;
}

void decode_exl3_tile(const std::uint8_t* tile_ptr, int bits, float* out_16x16) noexcept {
  const int tb = 32 * bits;
  const int nw = 8 * bits;
  std::uint32_t words[24]{};
  std::memcpy(words, tile_ptr, static_cast<std::size_t>(tb));
  for (int lane = 0; lane < 32; ++lane) {
    for (int half = 0; half < 2; ++half) {
      const int t_off = lane * 8 + half * 4;
      const int b0 = (t_off + 257) * bits - 16;
      const int w0 = (b0 >> 5) % nw;
      const int w1 = (w0 + 1) % nw;
      const int sh = b0 & 31;
      const std::uint32_t win =
          (sh == 0) ? words[w0] : ((words[w0] << sh) | (words[w1] >> (32 - sh)));
      const int j_base = half * 4;
      for (int m = 0; m < 4; ++m) {
        const std::uint32_t st = (win >> (16 - m * bits)) & 0xffffu;
        const int j = j_base + m;
        const int kr = (lane & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
        const int nc = (lane >> 2) + ((j & 4) ? 8 : 0);
        out_16x16[nc * 16 + kr] = decode_exl3_mcg_code(st);
      }
    }
  }
}

void exl3_matvec_transformed(const std::uint8_t* exp_codes,
                             const std::uint16_t* exp_rin,
                             const std::uint16_t* exp_rout,
                             const float* x_in,
                             int bits,
                             int rows,
                             int cols,
                             float* y_out) {
  const int nt = rows / 16;
  const int kt = cols / 16;
  const std::size_t tb = static_cast<std::size_t>(32) * bits;

  std::vector<float> x_rot(static_cast<std::size_t>(cols));
  for (int cb = 0; cb < cols; cb += 128) {
    for (int i = 0; i < 128; ++i) {
      x_rot[cb + i] = x_in[cb + i] * act::host_fp16_bits_to_float(exp_rin[cb + i]);
    }
    detail::fwht_128_f32(x_rot.data() + cb);
  }

  std::fill(y_out, y_out + rows, 0.0f);
  float tile[256];
  for (int n_t = 0; n_t < nt; ++n_t) {
    for (int k_t = 0; k_t < kt; ++k_t) {
      const std::uint8_t* tp = exp_codes + (static_cast<std::size_t>(n_t) * kt + k_t) * tb;
      decode_exl3_tile(tp, bits, tile);
      const float* x_blk = x_rot.data() + static_cast<std::size_t>(k_t) * 16;
      float* y_blk = y_out + static_cast<std::size_t>(n_t) * 16;
      for (int nc = 0; nc < 16; ++nc) {
        const float* trow = tile + nc * 16;
        float acc = y_blk[nc];
#if defined(__aarch64__)
        float32x4_t v0 = vmulq_f32(vld1q_f32(trow + 0), vld1q_f32(x_blk + 0));
        v0 = vfmaq_f32(v0, vld1q_f32(trow + 4), vld1q_f32(x_blk + 4));
        v0 = vfmaq_f32(v0, vld1q_f32(trow + 8), vld1q_f32(x_blk + 8));
        v0 = vfmaq_f32(v0, vld1q_f32(trow + 12), vld1q_f32(x_blk + 12));
        acc += vaddvq_f32(v0);
#else
        for (int kr = 0; kr < 16; ++kr) acc += trow[kr] * x_blk[kr];
#endif
        y_blk[nc] = acc;
      }
    }
  }

  for (int rb = 0; rb < rows; rb += 128) {
    detail::fwht_128_f32(y_out + rb);
    for (int i = 0; i < 128; ++i) {
      y_out[rb + i] *= act::host_fp16_bits_to_float(exp_rout[rb + i]);
    }
  }
}

}  // namespace

namespace detail {

void fwht_128_f32(float* x) noexcept {
  for (int h = 1; h < 128; h <<= 1) {
#if defined(__aarch64__)
    if (h >= 4) {
      for (int i = 0; i < 128; i += 2 * h) {
        for (int j = i; j < i + h; j += 4) {
          const float32x4_t a = vld1q_f32(x + j);
          const float32x4_t b = vld1q_f32(x + j + h);
          vst1q_f32(x + j, vaddq_f32(a, b));
          vst1q_f32(x + j + h, vsubq_f32(a, b));
        }
      }
      continue;
    }
#endif
    for (int i = 0; i < 128; i += 2 * h) {
      for (int j = i; j < i + h; ++j) {
        const float a = x[j];
        const float b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831844296f;
#if defined(__aarch64__)
  const float32x4_t vscale = vdupq_n_f32(kInvSqrt128);
  for (int i = 0; i < 128; i += 4) {
    vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vscale));
  }
#else
  for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
#endif
}

void exl3_dequant_host(const Exl3DequantDesc& desc,
                       const std::uint8_t* codes,
                       const std::uint16_t* rin,
                       const std::uint16_t* rout,
                       const std::int32_t* local_experts,
                       int local_num_experts,
                       void* out) {
  const int rows = desc.rows;
  const int cols = desc.cols;
  const int nt = rows / 16;
  const int kt = cols / 16;
  const std::size_t tb = static_cast<std::size_t>(32) * desc.bits;
  const std::size_t exp_code_stride = static_cast<std::size_t>(nt) * kt * tb;
  const std::size_t mat_elems = static_cast<std::size_t>(rows) * cols;

  std::vector<float> mat(mat_elems);
  float tile[256];
  for (int sel = 0; sel < desc.num_selected; ++sel) {
    const int e = local_experts[sel];
    if (e < 0 || e >= local_num_experts) {
      throw std::out_of_range("exl3_dequant: expert index out of range");
    }
    const std::uint8_t* exp_codes = codes + static_cast<std::size_t>(e) * exp_code_stride;
    const std::uint16_t* exp_rin = rin + static_cast<std::size_t>(e) * cols;
    const std::uint16_t* exp_rout = rout + static_cast<std::size_t>(e) * rows;

    for (int n_t = 0; n_t < nt; ++n_t) {
      for (int k_t = 0; k_t < kt; ++k_t) {
        const std::uint8_t* tp = exp_codes + (static_cast<std::size_t>(n_t) * kt + k_t) * tb;
        decode_exl3_tile(tp, desc.bits, tile);
        for (int nc = 0; nc < 16; ++nc) {
          float* dst_row = mat.data() + static_cast<std::size_t>(n_t * 16 + nc) * cols + k_t * 16;
          std::memcpy(dst_row, tile + nc * 16, 16 * sizeof(float));
        }
      }
    }

    for (int r = 0; r < rows; ++r) {
      for (int cb = 0; cb < cols; cb += 128) {
        float* strip = mat.data() + static_cast<std::size_t>(r) * cols + cb;
        fwht_128_f32(strip);
        for (int i = 0; i < 128; ++i) {
          strip[i] *= act::host_fp16_bits_to_float(exp_rin[cb + i]);
        }
      }
    }

    float col_buf[128];
    for (int c = 0; c < cols; ++c) {
      for (int rb = 0; rb < rows; rb += 128) {
        for (int i = 0; i < 128; ++i) {
          col_buf[i] = mat[static_cast<std::size_t>(rb + i) * cols + c];
        }
        fwht_128_f32(col_buf);
        for (int i = 0; i < 128; ++i) {
          const float v = col_buf[i] * act::host_fp16_bits_to_float(exp_rout[rb + i]);
          const std::size_t out_idx = static_cast<std::size_t>(sel) * mat_elems +
                                      static_cast<std::size_t>(rb + i) * cols + c;
          store_typed_elem(out, desc.output_dtype, out_idx, v);
        }
      }
    }
  }
}

namespace {

unsigned host_worker_count(std::size_t work_items) noexcept {
  if (work_items <= 1) return 1u;
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned cap = std::min<unsigned>(hw > 0 ? hw : 4u, 8u);
  return static_cast<unsigned>(std::min<std::size_t>(cap, work_items));
}

const std::array<float, 256>& fp8_e4m3fn_lut() noexcept {
  static const std::array<float, 256> kLut = [] {
    std::array<float, 256> lut{};
    for (int b = 0; b < 256; ++b) lut[b] = decode_fp8_e4m3fn(static_cast<std::uint8_t>(b));
    return lut;
  }();
  return kLut;
}

}  // namespace

void exl3_moe_up_host(const Exl3MoeUpDesc& desc,
                      const void* x,
                      const std::int32_t* local_expert_idx,
                      const std::uint8_t* codes,
                      const std::uint16_t* rin,
                      const std::uint16_t* rout,
                      int local_num_experts,
                      void* out) {
  const int H = desc.hidden_size;
  const int I = desc.inter_size;
  const int nt_total = (2 * I) / 16;
  const int kt_tiles = H / 16;
  const std::size_t tb = static_cast<std::size_t>(32) * desc.bits;
  const std::size_t exp_code_stride = static_cast<std::size_t>(nt_total) * kt_tiles * tb;
  const int nslots = desc.M * desc.top_k;

  std::vector<float> all_x(static_cast<std::size_t>(desc.M) * H);
  for (int m = 0; m < desc.M; ++m) {
    for (int h = 0; h < H; ++h) {
      all_x[static_cast<std::size_t>(m) * H + h] =
          load_typed_elem(x, desc.io_dtype, static_cast<std::size_t>(m) * H + h);
    }
  }
  for (int slot = 0; slot < nslots; ++slot) {
    const int e = local_expert_idx[slot];
    if (e < 0 || e >= local_num_experts) {
      throw std::out_of_range("exl3_moe_up: expert index out of range");
    }
  }

  auto run_slot = [&](int slot, std::vector<float>& y_f32) {
    const int m = slot / desc.top_k;
    const int e = local_expert_idx[slot];
    const float* x_row = all_x.data() + static_cast<std::size_t>(m) * H;
    exl3_matvec_transformed(codes + static_cast<std::size_t>(e) * exp_code_stride,
                            rin + static_cast<std::size_t>(e) * H,
                            rout + static_cast<std::size_t>(e) * (2 * I),
                            x_row, desc.bits, 2 * I, H, y_f32.data());
    for (int i = 0; i < I; ++i) {
      const float gate_v = round_typed_scalar(y_f32[i], desc.io_dtype);
      const float up_v = round_typed_scalar(y_f32[I + i], desc.io_dtype);
      const float sig_g = 1.0f / (1.0f + std::exp(-gate_v));
      const float sc_g = std::tanh(gate_v / desc.gate_softcap) * desc.gate_softcap;
      const float sc_u = std::tanh(up_v / desc.up_softcap) * desc.up_softcap;
      const float a = sc_g * sig_g * sc_u;
      store_typed_elem(out, desc.io_dtype, static_cast<std::size_t>(slot) * I + i, a);
    }
  };

  const unsigned nw = (nslots >= 4 && static_cast<std::size_t>(H) * I >= 65536u)
                          ? host_worker_count(static_cast<std::size_t>(nslots))
                          : 1u;
  if (nw <= 1u) {
    std::vector<float> y_f32(static_cast<std::size_t>(2 * I));
    for (int slot = 0; slot < nslots; ++slot) run_slot(slot, y_f32);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(nw);
    for (unsigned tid = 0; tid < nw; ++tid) {
      const int s0 = (nslots * static_cast<int>(tid)) / static_cast<int>(nw);
      const int s1 = (nslots * static_cast<int>(tid + 1)) / static_cast<int>(nw);
      workers.emplace_back([&, s0, s1]() {
        std::vector<float> y_f32(static_cast<std::size_t>(2 * I));
        for (int slot = s0; slot < s1; ++slot) run_slot(slot, y_f32);
      });
    }
    for (auto& w : workers) w.join();
  }
}

void exl3_moe_down_host(const Exl3MoeDownDesc& desc,
                        const void* act,
                        const std::int32_t* local_expert_idx,
                        const float* router_weights,
                        const std::uint8_t* codes,
                        const std::uint16_t* rin,
                        const std::uint16_t* rout,
                        int local_num_experts,
                        const float* conv_w,
                        float* conv_state,
                        float* out,
                        float* hist_out) {
  const int H = desc.hidden_size;
  const int I = desc.inter_size;
  const int nt = H / 16;
  const int kt = I / 16;
  const std::size_t tb = static_cast<std::size_t>(32) * desc.bits;
  const std::size_t exp_code_stride = static_cast<std::size_t>(nt) * kt * tb;
  const int nslots = desc.M * desc.top_k;

  for (int slot = 0; slot < nslots; ++slot) {
    const int e = local_expert_idx[slot];
    if (e < 0 || e >= local_num_experts) {
      throw std::out_of_range("exl3_moe_down: expert index out of range");
    }
  }

  std::vector<float> hist(static_cast<std::size_t>(desc.M) * H, 0.0f);
  const unsigned nw = (nslots >= 4 && static_cast<std::size_t>(H) * I >= 65536u)
                          ? host_worker_count(static_cast<std::size_t>(nslots))
                          : 1u;
  if (nw <= 1u) {
    std::vector<float> a_f32(static_cast<std::size_t>(I));
    std::vector<float> y_f32(static_cast<std::size_t>(H));
    for (int m = 0; m < desc.M; ++m) {
      float* hist_row = hist.data() + static_cast<std::size_t>(m) * H;
      for (int k = 0; k < desc.top_k; ++k) {
        const int slot = m * desc.top_k + k;
        const int e = local_expert_idx[slot];
        for (int i = 0; i < I; ++i) {
          a_f32[i] = load_typed_elem(act, desc.act_dtype, static_cast<std::size_t>(slot) * I + i);
        }
        exl3_matvec_transformed(codes + static_cast<std::size_t>(e) * exp_code_stride,
                                rin + static_cast<std::size_t>(e) * I,
                                rout + static_cast<std::size_t>(e) * H,
                                a_f32.data(), desc.bits, H, I, y_f32.data());
        const float rw = router_weights[slot];
        for (int c = 0; c < H; ++c) {
          hist_row[c] += rw * round_typed_scalar(y_f32[c], desc.act_dtype);
        }
      }
    }
  } else {
    // Compute each expert slot independently, then reduce k = 0..top_k-1 in exact deterministic order.
    std::vector<float> slot_y(static_cast<std::size_t>(nslots) * H);
    std::vector<std::thread> workers;
    workers.reserve(nw);
    for (unsigned tid = 0; tid < nw; ++tid) {
      const int s0 = (nslots * static_cast<int>(tid)) / static_cast<int>(nw);
      const int s1 = (nslots * static_cast<int>(tid + 1)) / static_cast<int>(nw);
      workers.emplace_back([&, s0, s1]() {
        std::vector<float> a_f32(static_cast<std::size_t>(I));
        std::vector<float> y_f32(static_cast<std::size_t>(H));
        for (int slot = s0; slot < s1; ++slot) {
          const int e = local_expert_idx[slot];
          for (int i = 0; i < I; ++i) {
            a_f32[i] = load_typed_elem(act, desc.act_dtype, static_cast<std::size_t>(slot) * I + i);
          }
          exl3_matvec_transformed(codes + static_cast<std::size_t>(e) * exp_code_stride,
                                  rin + static_cast<std::size_t>(e) * I,
                                  rout + static_cast<std::size_t>(e) * H,
                                  a_f32.data(), desc.bits, H, I, y_f32.data());
          float* dst = slot_y.data() + static_cast<std::size_t>(slot) * H;
          for (int c = 0; c < H; ++c) dst[c] = round_typed_scalar(y_f32[c], desc.act_dtype);
        }
      });
    }
    for (auto& w : workers) w.join();

    for (int m = 0; m < desc.M; ++m) {
      float* hist_row = hist.data() + static_cast<std::size_t>(m) * H;
      for (int k = 0; k < desc.top_k; ++k) {
        const int slot = m * desc.top_k + k;
        const float rw = router_weights[slot];
        const float* src = slot_y.data() + static_cast<std::size_t>(slot) * H;
        for (int c = 0; c < H; ++c) hist_row[c] += rw * src[c];
      }
    }
  }

  if (hist_out != nullptr) {
    std::memcpy(hist_out, hist.data(), hist.size() * sizeof(float));
  }

  if (!desc.apply_short_conv) {
    std::memcpy(out, hist.data(), hist.size() * sizeof(float));
    return;
  }

  constexpr float kInvSqrt5 = 0.44721359549995793928f;
  for (int c = 0; c < H; ++c) {
    float st0 = conv_state[0 * H + c];
    float st1 = conv_state[1 * H + c];
    float st2 = conv_state[2 * H + c];
    const float cw0 = conv_w[c * 4 + 0];
    const float cw1 = conv_w[c * 4 + 1];
    const float cw2 = conv_w[c * 4 + 2];
    const float cw3 = conv_w[c * 4 + 3];
    for (int m = 0; m < desc.M; ++m) {
      const float sum = hist[static_cast<std::size_t>(m) * H + c];
      out[static_cast<std::size_t>(m) * H + c] =
          (cw0 * st0 + cw1 * st1 + cw2 * st2 + cw3 * sum + sum) * kInvSqrt5;
      st0 = st1;
      st1 = st2;
      st2 = sum;
    }
    conv_state[0 * H + c] = st0;
    conv_state[1 * H + c] = st1;
    conv_state[2 * H + c] = st2;
  }
}

void exl3_moe_up_direct_host(const Exl3MoeUpDesc& desc,
                             const void* x,
                             std::span<const Exl3ExpertSlice> slot_experts,
                             void* out) {
  const int H = desc.hidden_size;
  const int I = desc.inter_size;
  const int nslots = desc.M * desc.top_k;
  if (static_cast<int>(slot_experts.size()) != nslots) {
    throw std::invalid_argument("exl3_moe_up_direct: slot_experts.size() must equal M * top_k");
  }
  std::vector<float> all_x(static_cast<std::size_t>(desc.M) * H);
  for (int m = 0; m < desc.M; ++m) {
    for (int h = 0; h < H; ++h) {
      all_x[static_cast<std::size_t>(m) * H + h] =
          load_typed_elem(x, desc.io_dtype, static_cast<std::size_t>(m) * H + h);
    }
  }
  auto run_slot = [&](int slot, std::vector<float>& y_f32) {
    const int m = slot / desc.top_k;
    const Exl3ExpertSlice& sl = slot_experts[slot];
    if (!sl.codes || !sl.rin || !sl.rout) {
      throw std::invalid_argument("exl3_moe_up_direct: null expert slice pointer");
    }
    const float* x_row = all_x.data() + static_cast<std::size_t>(m) * H;
    exl3_matvec_transformed(static_cast<const std::uint8_t*>(sl.codes),
                            static_cast<const std::uint16_t*>(sl.rin),
                            static_cast<const std::uint16_t*>(sl.rout),
                            x_row, desc.bits, 2 * I, H, y_f32.data());
    for (int i = 0; i < I; ++i) {
      const float gate_v = round_typed_scalar(y_f32[i], desc.io_dtype);
      const float up_v = round_typed_scalar(y_f32[I + i], desc.io_dtype);
      const float sig_g = 1.0f / (1.0f + std::exp(-gate_v));
      const float sc_g = std::tanh(gate_v / desc.gate_softcap) * desc.gate_softcap;
      const float sc_u = std::tanh(up_v / desc.up_softcap) * desc.up_softcap;
      const float a = sc_g * sig_g * sc_u;
      store_typed_elem(out, desc.io_dtype, static_cast<std::size_t>(slot) * I + i, a);
    }
  };
  const unsigned nw = (nslots >= 4 && static_cast<std::size_t>(H) * I >= 65536u)
                          ? host_worker_count(static_cast<std::size_t>(nslots))
                          : 1u;
  if (nw <= 1u) {
    std::vector<float> y_f32(static_cast<std::size_t>(2 * I));
    for (int slot = 0; slot < nslots; ++slot) run_slot(slot, y_f32);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(nw);
    for (unsigned tid = 0; tid < nw; ++tid) {
      const int s0 = (nslots * static_cast<int>(tid)) / static_cast<int>(nw);
      const int s1 = (nslots * static_cast<int>(tid + 1)) / static_cast<int>(nw);
      workers.emplace_back([&, s0, s1]() {
        std::vector<float> y_f32(static_cast<std::size_t>(2 * I));
        for (int slot = s0; slot < s1; ++slot) run_slot(slot, y_f32);
      });
    }
    for (auto& w : workers) w.join();
  }
}

void exl3_moe_down_direct_host(const Exl3MoeDownDesc& desc,
                               const void* act,
                               const float* router_weights,
                               std::span<const Exl3ExpertSlice> slot_experts,
                               const float* conv_w,
                               float* conv_state,
                               float* out,
                               float* hist_out) {
  const int H = desc.hidden_size;
  const int I = desc.inter_size;
  const int nslots = desc.M * desc.top_k;
  if (static_cast<int>(slot_experts.size()) != nslots) {
    throw std::invalid_argument("exl3_moe_down_direct: slot_experts.size() must equal M * top_k");
  }
  for (int slot = 0; slot < nslots; ++slot) {
    if (!slot_experts[slot].codes || !slot_experts[slot].rin || !slot_experts[slot].rout) {
      throw std::invalid_argument("exl3_moe_down_direct: null expert slice pointer");
    }
  }
  std::vector<float> hist(static_cast<std::size_t>(desc.M) * H, 0.0f);
  const unsigned nw = (nslots >= 4 && static_cast<std::size_t>(H) * I >= 65536u)
                          ? host_worker_count(static_cast<std::size_t>(nslots))
                          : 1u;
  if (nw <= 1u) {
    std::vector<float> a_f32(static_cast<std::size_t>(I));
    std::vector<float> y_f32(static_cast<std::size_t>(H));
    for (int m = 0; m < desc.M; ++m) {
      float* hist_row = hist.data() + static_cast<std::size_t>(m) * H;
      for (int k = 0; k < desc.top_k; ++k) {
        const int slot = m * desc.top_k + k;
        const Exl3ExpertSlice& sl = slot_experts[slot];
        for (int i = 0; i < I; ++i) {
          a_f32[i] = load_typed_elem(act, desc.act_dtype, static_cast<std::size_t>(slot) * I + i);
        }
        exl3_matvec_transformed(static_cast<const std::uint8_t*>(sl.codes),
                                static_cast<const std::uint16_t*>(sl.rin),
                                static_cast<const std::uint16_t*>(sl.rout),
                                a_f32.data(), desc.bits, H, I, y_f32.data());
        const float rw = router_weights[slot];
        for (int c = 0; c < H; ++c) {
          hist_row[c] += rw * round_typed_scalar(y_f32[c], desc.act_dtype);
        }
      }
    }
  } else {
    std::vector<float> slot_y(static_cast<std::size_t>(nslots) * H);
    std::vector<std::thread> workers;
    workers.reserve(nw);
    for (unsigned tid = 0; tid < nw; ++tid) {
      const int s0 = (nslots * static_cast<int>(tid)) / static_cast<int>(nw);
      const int s1 = (nslots * static_cast<int>(tid + 1)) / static_cast<int>(nw);
      workers.emplace_back([&, s0, s1]() {
        std::vector<float> a_f32(static_cast<std::size_t>(I));
        std::vector<float> y_f32(static_cast<std::size_t>(H));
        for (int slot = s0; slot < s1; ++slot) {
          const Exl3ExpertSlice& sl = slot_experts[slot];
          for (int i = 0; i < I; ++i) {
            a_f32[i] = load_typed_elem(act, desc.act_dtype, static_cast<std::size_t>(slot) * I + i);
          }
          exl3_matvec_transformed(static_cast<const std::uint8_t*>(sl.codes),
                                  static_cast<const std::uint16_t*>(sl.rin),
                                  static_cast<const std::uint16_t*>(sl.rout),
                                  a_f32.data(), desc.bits, H, I, y_f32.data());
          float* dst = slot_y.data() + static_cast<std::size_t>(slot) * H;
          for (int c = 0; c < H; ++c) dst[c] = round_typed_scalar(y_f32[c], desc.act_dtype);
        }
      });
    }
    for (auto& w : workers) w.join();
    for (int m = 0; m < desc.M; ++m) {
      float* hist_row = hist.data() + static_cast<std::size_t>(m) * H;
      for (int k = 0; k < desc.top_k; ++k) {
        const int slot = m * desc.top_k + k;
        const float rw = router_weights[slot];
        const float* src = slot_y.data() + static_cast<std::size_t>(slot) * H;
        for (int c = 0; c < H; ++c) hist_row[c] += rw * src[c];
      }
    }
  }
  if (hist_out != nullptr) std::memcpy(hist_out, hist.data(), hist.size() * sizeof(float));
  if (!desc.apply_short_conv) {
    std::memcpy(out, hist.data(), hist.size() * sizeof(float));
    return;
  }
  constexpr float kInvSqrt5 = 0.44721359549995793928f;
  for (int c = 0; c < H; ++c) {
    float st0 = conv_state[0 * H + c];
    float st1 = conv_state[1 * H + c];
    float st2 = conv_state[2 * H + c];
    const float cw0 = conv_w[c * 4 + 0];
    const float cw1 = conv_w[c * 4 + 1];
    const float cw2 = conv_w[c * 4 + 2];
    const float cw3 = conv_w[c * 4 + 3];
    for (int m = 0; m < desc.M; ++m) {
      const float sum = hist[static_cast<std::size_t>(m) * H + c];
      out[static_cast<std::size_t>(m) * H + c] =
          (cw0 * st0 + cw1 * st1 + cw2 * st2 + cw3 * sum + sum) * kInvSqrt5;
      st0 = st1;
      st1 = st2;
      st2 = sum;
    }
    conv_state[0 * H + c] = st0;
    conv_state[1 * H + c] = st1;
    conv_state[2 * H + c] = st2;
  }
}

void fp8_row_gemv_host(const Fp8RowGemvDesc& desc,
                       const void* x,
                       const std::uint8_t* weights,
                       const float* row_scales,
                       void* y) {
  const auto& lut = fp8_e4m3fn_lut();
  std::vector<float> x_rows(static_cast<std::size_t>(desc.M) * desc.cols);
  for (int m = 0; m < desc.M; ++m) {
    const std::size_t x_off = static_cast<std::size_t>(m) * desc.x_stride;
    float* dst = x_rows.data() + static_cast<std::size_t>(m) * desc.cols;
    for (int k = 0; k < desc.cols; ++k) {
      dst[k] = load_typed_elem(x, desc.input_dtype, x_off + k);
    }
  }

  auto run_rows = [&](int r0, int r1) {
    for (int m = 0; m < desc.M; ++m) {
      const float* x_row = x_rows.data() + static_cast<std::size_t>(m) * desc.cols;
      const std::size_t y_off = static_cast<std::size_t>(m) * desc.y_stride;
      for (int r = r0; r < r1; ++r) {
        const std::uint8_t* w_row = weights + static_cast<std::size_t>(r) * desc.k_stride;
        float acc = 0.0f;
        for (int k = 0; k < desc.cols; ++k) {
          acc += lut[w_row[k]] * x_row[k];
        }
        float val = acc * row_scales[r];
        if (desc.output_dtype == DType::FP32) {
          if (desc.fp32_output_rounding == ActRounding::Bf16Rn) {
            val = act::host_bf16_bits_to_float(act::host_float_to_bf16_bits(val));
          } else if (desc.fp32_output_rounding == ActRounding::Fp16RnSat) {
            val = act::host_fp16_bits_to_float(act::host_float_to_fp16_bits(val));
          }
        }
        store_typed_elem(y, desc.output_dtype, y_off + static_cast<std::size_t>(desc.y_row_off) + r, val);
      }
    }
  };

  const unsigned nw = (desc.rows >= 256 && static_cast<std::size_t>(desc.rows) * desc.cols >= 262144u)
                          ? host_worker_count(static_cast<std::size_t>(desc.rows))
                          : 1u;
  if (nw <= 1u) {
    run_rows(0, desc.rows);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(nw);
    for (unsigned tid = 0; tid < nw; ++tid) {
      const int r0 = (desc.rows * static_cast<int>(tid)) / static_cast<int>(nw);
      const int r1 = (desc.rows * static_cast<int>(tid + 1)) / static_cast<int>(nw);
      workers.emplace_back([&, r0, r1]() { run_rows(r0, r1); });
    }
    for (auto& w : workers) w.join();
  }
}

void q4_row_gemv_host(const Q4RowGemvDesc& desc,
                      const void* x,
                      const std::uint8_t* nibbles,
                      const std::uint16_t* block_scales,
                      void* y) {
  std::vector<float> x_rows(static_cast<std::size_t>(desc.M) * desc.cols);
  for (int m = 0; m < desc.M; ++m) {
    const std::size_t x_off = static_cast<std::size_t>(m) * desc.x_stride;
    float* dst = x_rows.data() + static_cast<std::size_t>(m) * desc.cols;
    for (int k = 0; k < desc.cols; ++k) {
      dst[k] = load_typed_elem(x, desc.input_dtype, x_off + k);
    }
  }

  const int cols32 = desc.cols / 32;
  const std::size_t nib_stride = static_cast<std::size_t>(desc.k_stride / 2);
  const std::size_t sc_stride = static_cast<std::size_t>(desc.k_stride / 32);

  auto run_rows = [&](int r0, int r1) {
    for (int m = 0; m < desc.M; ++m) {
      const float* x_row = x_rows.data() + static_cast<std::size_t>(m) * desc.cols;
      const std::size_t y_off = static_cast<std::size_t>(m) * desc.y_stride;
      for (int r = r0; r < r1; ++r) {
        const std::uint8_t* n_row = nibbles + static_cast<std::size_t>(r) * nib_stride;
        const std::uint16_t* s_row = block_scales + static_cast<std::size_t>(r) * sc_stride;
        float acc = 0.0f;
        for (int b = 0; b < cols32; ++b) {
          const std::uint8_t* nb = n_row + static_cast<std::size_t>(b) * 16u;
          const float* xb = x_row + static_cast<std::size_t>(b) * 32u;
          float d_sum = 0.0f;
          float x_sum = 0.0f;
          for (int i = 0; i < 16; ++i) {
            const std::uint8_t byte = nb[i];
            const float x0 = xb[2 * i];
            const float x1 = xb[2 * i + 1];
            d_sum += static_cast<float>(byte & 0xfu) * x0 + static_cast<float>(byte >> 4u) * x1;
            x_sum += x0 + x1;
          }
          const float scale = act::host_fp16_bits_to_float(s_row[b]);
          acc += (d_sum - 8.0f * x_sum) * scale;
        }
        float val = acc;
        if (desc.output_dtype == DType::FP32) {
          if (desc.fp32_output_rounding == ActRounding::Bf16Rn) {
            val = act::host_bf16_bits_to_float(act::host_float_to_bf16_bits(val));
          } else if (desc.fp32_output_rounding == ActRounding::Fp16RnSat) {
            val = act::host_fp16_bits_to_float(act::host_float_to_fp16_bits(val));
          }
        }
        store_typed_elem(y, desc.output_dtype, y_off + static_cast<std::size_t>(desc.y_row_off) + r, val);
      }
    }
  };

  const unsigned nw = (desc.rows >= 256 && static_cast<std::size_t>(desc.rows) * desc.cols >= 262144u)
                          ? host_worker_count(static_cast<std::size_t>(desc.rows))
                          : 1u;
  if (nw <= 1u) {
    run_rows(0, desc.rows);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(nw);
    for (unsigned tid = 0; tid < nw; ++tid) {
      const int r0 = (desc.rows * static_cast<int>(tid)) / static_cast<int>(nw);
      const int r1 = (desc.rows * static_cast<int>(tid + 1)) / static_cast<int>(nw);
      workers.emplace_back([&, r0, r1]() { run_rows(r0, r1); });
    }
    for (auto& w : workers) w.join();
  }
}

}  // namespace detail

DispatchPath run_exl3_dequant_fallback(const Exl3DequantDesc& desc, const Exl3DequantArgs& args,
                                       hal::StreamHandle stream) {
  validate_exl3_dequant_desc(desc);
  if (!args.codes || !args.rin || !args.rout || !args.experts || !args.out) {
    throw std::invalid_argument("exl3_dequant: null buffer argument");
  }
  if (hal::is_stream_capturing(stream)) {
    throw std::runtime_error("exl3_dequant portable fallback cannot run inside graph capture");
  }

  std::vector<std::int32_t> host_experts(static_cast<std::size_t>(desc.num_selected));
  hal::memcpy_d2h_async(host_experts.data(), args.experts, host_experts.size() * sizeof(std::int32_t), stream);
  hal::stream_synchronize(stream);

  const UniqueExpertMap umap = gather_unique_experts(host_experts.data(), desc.num_selected, desc.num_experts);
  const int U = static_cast<int>(umap.unique_experts.size());
  const std::size_t code_stride = static_cast<std::size_t>(desc.rows / 16) * (desc.cols / 16) * (32 * desc.bits);
  const std::size_t rin_stride = static_cast<std::size_t>(desc.cols) * sizeof(std::uint16_t);
  const std::size_t rout_stride = static_cast<std::size_t>(desc.rows) * sizeof(std::uint16_t);

  std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(U) * code_stride);
  std::vector<std::uint16_t> h_rin(static_cast<std::size_t>(U) * desc.cols);
  std::vector<std::uint16_t> h_rout(static_cast<std::size_t>(U) * desc.rows);
  for (int u = 0; u < U; ++u) {
    const std::size_t e = static_cast<std::size_t>(umap.unique_experts[u]);
    hal::memcpy_d2h_async(h_codes.data() + u * code_stride,
                          static_cast<const std::uint8_t*>(args.codes) + e * code_stride, code_stride, stream);
    hal::memcpy_d2h_async(reinterpret_cast<std::uint8_t*>(h_rin.data()) + u * rin_stride,
                          static_cast<const std::uint8_t*>(args.rin) + e * rin_stride, rin_stride, stream);
    hal::memcpy_d2h_async(reinterpret_cast<std::uint8_t*>(h_rout.data()) + u * rout_stride,
                          static_cast<const std::uint8_t*>(args.rout) + e * rout_stride, rout_stride, stream);
  }
  hal::stream_synchronize(stream);

  const std::size_t out_elem_sz = (desc.output_dtype == DType::FP32) ? 4u : 2u;
  const std::size_t out_bytes =
      static_cast<std::size_t>(desc.num_selected) * desc.rows * desc.cols * out_elem_sz;
  std::vector<std::uint8_t> h_out(out_bytes);
  detail::exl3_dequant_host(desc, h_codes.data(), h_rin.data(), h_rout.data(),
                            umap.local_idx.data(), U, h_out.data());
  hal::memcpy_h2d_async(args.out, h_out.data(), h_out.size(), stream);
  hal::stream_synchronize(stream);
  return DispatchPath::PortableFallback;
}

DispatchPath run_exl3_moe_up_fallback(const Exl3MoeUpDesc& desc, const Exl3MoeUpArgs& args,
                                      hal::StreamHandle stream) {
  validate_exl3_moe_up_desc(desc);
  if (!args.x || !args.expert_idx || !args.codes || !args.rin || !args.rout || !args.out) {
    throw std::invalid_argument("exl3_moe_up: null buffer argument");
  }
  if (hal::is_stream_capturing(stream)) {
    throw std::runtime_error("exl3_moe_up portable fallback cannot run inside graph capture");
  }

  const int nslots = desc.M * desc.top_k;
  const std::size_t io_elem_sz = (desc.io_dtype == DType::FP32) ? 4u : 2u;
  std::vector<std::uint8_t> h_x(static_cast<std::size_t>(desc.M) * desc.hidden_size * io_elem_sz);
  std::vector<std::int32_t> h_idx(static_cast<std::size_t>(nslots));
  hal::memcpy_d2h_async(h_x.data(), args.x, h_x.size(), stream);
  hal::memcpy_d2h_async(h_idx.data(), args.expert_idx, h_idx.size() * sizeof(std::int32_t), stream);
  hal::stream_synchronize(stream);

  const UniqueExpertMap umap = gather_unique_experts(h_idx.data(), nslots, desc.num_experts);
  const int U = static_cast<int>(umap.unique_experts.size());
  const std::size_t code_stride =
      static_cast<std::size_t>((2 * desc.inter_size) / 16) * (desc.hidden_size / 16) * (32 * desc.bits);
  const std::size_t rin_stride = static_cast<std::size_t>(desc.hidden_size) * sizeof(std::uint16_t);
  const std::size_t rout_stride = static_cast<std::size_t>(2 * desc.inter_size) * sizeof(std::uint16_t);

  std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(U) * code_stride);
  std::vector<std::uint16_t> h_rin(static_cast<std::size_t>(U) * desc.hidden_size);
  std::vector<std::uint16_t> h_rout(static_cast<std::size_t>(U) * (2 * desc.inter_size));
  for (int u = 0; u < U; ++u) {
    const std::size_t e = static_cast<std::size_t>(umap.unique_experts[u]);
    hal::memcpy_d2h_async(h_codes.data() + u * code_stride,
                          static_cast<const std::uint8_t*>(args.codes) + e * code_stride, code_stride, stream);
    hal::memcpy_d2h_async(reinterpret_cast<std::uint8_t*>(h_rin.data()) + u * rin_stride,
                          static_cast<const std::uint8_t*>(args.rin) + e * rin_stride, rin_stride, stream);
    hal::memcpy_d2h_async(reinterpret_cast<std::uint8_t*>(h_rout.data()) + u * rout_stride,
                          static_cast<const std::uint8_t*>(args.rout) + e * rout_stride, rout_stride, stream);
  }
  hal::stream_synchronize(stream);

  std::vector<std::uint8_t> h_out(static_cast<std::size_t>(nslots) * desc.inter_size * io_elem_sz);
  detail::exl3_moe_up_host(desc, h_x.data(), umap.local_idx.data(),
                           h_codes.data(), h_rin.data(), h_rout.data(), U, h_out.data());
  hal::memcpy_h2d_async(args.out, h_out.data(), h_out.size(), stream);
  hal::stream_synchronize(stream);
  return DispatchPath::PortableFallback;
}

DispatchPath run_exl3_moe_up_direct_fallback(const Exl3MoeUpDesc& desc,
                                             const void* x,
                                             std::span<const Exl3ExpertSlice> slot_experts,
                                             void* out,
                                             hal::StreamHandle stream) {
  validate_exl3_moe_up_desc(desc);
  if (!x || !out) {
    throw std::invalid_argument("exl3_moe_up_direct: null buffer argument");
  }
  const int nslots = desc.M * desc.top_k;
  if (static_cast<int>(slot_experts.size()) != nslots) {
    throw std::invalid_argument("exl3_moe_up_direct: slot_experts.size() must equal M * top_k");
  }
  if (hal::is_stream_capturing(stream)) {
    throw std::runtime_error("exl3_moe_up_direct portable fallback cannot run inside graph capture");
  }

  const std::size_t io_elem_sz = (desc.io_dtype == DType::FP32) ? 4u : 2u;
  const std::size_t code_stride =
      static_cast<std::size_t>((2 * desc.inter_size) / 16) * (desc.hidden_size / 16) * (32 * desc.bits);
  const std::size_t rin_stride = static_cast<std::size_t>(desc.hidden_size) * sizeof(std::uint16_t);
  const std::size_t rout_stride = static_cast<std::size_t>(2 * desc.inter_size) * sizeof(std::uint16_t);

  std::vector<std::uint8_t> h_x(static_cast<std::size_t>(desc.M) * desc.hidden_size * io_elem_sz);
  std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(nslots) * code_stride);
  std::vector<std::uint16_t> h_rin(static_cast<std::size_t>(nslots) * desc.hidden_size);
  std::vector<std::uint16_t> h_rout(static_cast<std::size_t>(nslots) * (2 * desc.inter_size));
  std::vector<Exl3ExpertSlice> h_slices(static_cast<std::size_t>(nslots));

  hal::memcpy_d2h_async(h_x.data(), x, h_x.size(), stream);
  for (int s = 0; s < nslots; ++s) {
    const Exl3ExpertSlice& sl = slot_experts[static_cast<std::size_t>(s)];
    if (!sl.codes || !sl.rin || !sl.rout) {
      throw std::invalid_argument("exl3_moe_up_direct: null expert slice pointer");
    }
    std::uint8_t* dst_c = h_codes.data() + static_cast<std::size_t>(s) * code_stride;
    std::uint16_t* dst_ri = h_rin.data() + static_cast<std::size_t>(s) * desc.hidden_size;
    std::uint16_t* dst_ro = h_rout.data() + static_cast<std::size_t>(s) * (2 * desc.inter_size);
    hal::memcpy_d2h_async(dst_c, sl.codes, code_stride, stream);
    hal::memcpy_d2h_async(dst_ri, sl.rin, rin_stride, stream);
    hal::memcpy_d2h_async(dst_ro, sl.rout, rout_stride, stream);
    h_slices[static_cast<std::size_t>(s)] = {dst_c, dst_ri, dst_ro};
  }
  hal::stream_synchronize(stream);

  std::vector<std::uint8_t> h_out(static_cast<std::size_t>(nslots) * desc.inter_size * io_elem_sz);
  detail::exl3_moe_up_direct_host(desc, h_x.data(), h_slices, h_out.data());
  hal::memcpy_h2d_async(out, h_out.data(), h_out.size(), stream);
  hal::stream_synchronize(stream);
  return DispatchPath::PortableFallback;
}

DispatchPath run_exl3_moe_down_fallback(const Exl3MoeDownDesc& desc, const Exl3MoeDownArgs& args,
                                        hal::StreamHandle stream) {
  validate_exl3_moe_down_desc(desc);
  if (!args.act || !args.expert_idx || !args.router_weights || !args.codes || !args.rin || !args.rout || !args.out) {
    throw std::invalid_argument("exl3_moe_down: null buffer argument");
  }
  if (desc.apply_short_conv && (!args.conv_w || !args.conv_state)) {
    throw std::invalid_argument("exl3_moe_down: apply_short_conv requires conv_w and conv_state");
  }
  if (hal::is_stream_capturing(stream)) {
    throw std::runtime_error("exl3_moe_down portable fallback cannot run inside graph capture");
  }

  const int nslots = desc.M * desc.top_k;
  const std::size_t act_elem_sz = (desc.act_dtype == DType::FP32) ? 4u : 2u;
  std::vector<std::uint8_t> h_act(static_cast<std::size_t>(nslots) * desc.inter_size * act_elem_sz);
  std::vector<std::int32_t> h_idx(static_cast<std::size_t>(nslots));
  std::vector<float> h_rw(static_cast<std::size_t>(nslots));
  hal::memcpy_d2h_async(h_act.data(), args.act, h_act.size(), stream);
  hal::memcpy_d2h_async(h_idx.data(), args.expert_idx, h_idx.size() * sizeof(std::int32_t), stream);
  hal::memcpy_d2h_async(h_rw.data(), args.router_weights, h_rw.size() * sizeof(float), stream);

  std::vector<float> h_conv_w;
  std::vector<float> h_conv_state;
  if (desc.apply_short_conv) {
    h_conv_w.resize(static_cast<std::size_t>(desc.hidden_size) * 4);
    h_conv_state.resize(static_cast<std::size_t>(3) * desc.hidden_size);
    hal::memcpy_d2h_async(h_conv_w.data(), args.conv_w, h_conv_w.size() * sizeof(float), stream);
    hal::memcpy_d2h_async(h_conv_state.data(), args.conv_state, h_conv_state.size() * sizeof(float), stream);
  }
  hal::stream_synchronize(stream);

  const UniqueExpertMap umap = gather_unique_experts(h_idx.data(), nslots, desc.num_experts);
  const int U = static_cast<int>(umap.unique_experts.size());
  const std::size_t code_stride =
      static_cast<std::size_t>(desc.hidden_size / 16) * (desc.inter_size / 16) * (32 * desc.bits);
  const std::size_t rin_stride = static_cast<std::size_t>(desc.inter_size) * sizeof(std::uint16_t);
  const std::size_t rout_stride = static_cast<std::size_t>(desc.hidden_size) * sizeof(std::uint16_t);

  std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(U) * code_stride);
  std::vector<std::uint16_t> h_rin(static_cast<std::size_t>(U) * desc.inter_size);
  std::vector<std::uint16_t> h_rout(static_cast<std::size_t>(U) * desc.hidden_size);
  for (int u = 0; u < U; ++u) {
    const std::size_t e = static_cast<std::size_t>(umap.unique_experts[u]);
    hal::memcpy_d2h_async(h_codes.data() + u * code_stride,
                          static_cast<const std::uint8_t*>(args.codes) + e * code_stride, code_stride, stream);
    hal::memcpy_d2h_async(reinterpret_cast<std::uint8_t*>(h_rin.data()) + u * rin_stride,
                          static_cast<const std::uint8_t*>(args.rin) + e * rin_stride, rin_stride, stream);
    hal::memcpy_d2h_async(reinterpret_cast<std::uint8_t*>(h_rout.data()) + u * rout_stride,
                          static_cast<const std::uint8_t*>(args.rout) + e * rout_stride, rout_stride, stream);
  }
  hal::stream_synchronize(stream);

  std::vector<float> h_out(static_cast<std::size_t>(desc.M) * desc.hidden_size);
  std::vector<float> h_hist;
  if (args.hist_out != nullptr) h_hist.resize(h_out.size());
  detail::exl3_moe_down_host(desc, h_act.data(), umap.local_idx.data(), h_rw.data(),
                             h_codes.data(), h_rin.data(), h_rout.data(), U,
                             desc.apply_short_conv ? h_conv_w.data() : nullptr,
                             desc.apply_short_conv ? h_conv_state.data() : nullptr,
                             h_out.data(),
                             args.hist_out ? h_hist.data() : nullptr);

  hal::memcpy_h2d_async(args.out, h_out.data(), h_out.size() * sizeof(float), stream);
  if (args.hist_out != nullptr) {
    hal::memcpy_h2d_async(args.hist_out, h_hist.data(), h_hist.size() * sizeof(float), stream);
  }
  if (desc.apply_short_conv) {
    hal::memcpy_h2d_async(args.conv_state, h_conv_state.data(), h_conv_state.size() * sizeof(float), stream);
  }
  hal::stream_synchronize(stream);
  return DispatchPath::PortableFallback;
}

DispatchPath run_exl3_moe_down_direct_fallback(const Exl3MoeDownDesc& desc,
                                               const void* act,
                                               const float* router_weights,
                                               std::span<const Exl3ExpertSlice> slot_experts,
                                               const float* conv_w,
                                               float* conv_state,
                                               float* out,
                                               float* hist_out,
                                               hal::StreamHandle stream) {
  validate_exl3_moe_down_desc(desc);
  if (!act || !router_weights || !out) {
    throw std::invalid_argument("exl3_moe_down_direct: null buffer argument");
  }
  if (desc.apply_short_conv && (!conv_w || !conv_state)) {
    throw std::invalid_argument("exl3_moe_down_direct: apply_short_conv requires conv_w and conv_state");
  }
  const int nslots = desc.M * desc.top_k;
  if (static_cast<int>(slot_experts.size()) != nslots) {
    throw std::invalid_argument("exl3_moe_down_direct: slot_experts.size() must equal M * top_k");
  }
  if (hal::is_stream_capturing(stream)) {
    throw std::runtime_error("exl3_moe_down_direct portable fallback cannot run inside graph capture");
  }

  const std::size_t act_elem_sz = (desc.act_dtype == DType::FP32) ? 4u : 2u;
  const std::size_t code_stride =
      static_cast<std::size_t>(desc.hidden_size / 16) * (desc.inter_size / 16) * (32 * desc.bits);
  const std::size_t rin_stride = static_cast<std::size_t>(desc.inter_size) * sizeof(std::uint16_t);
  const std::size_t rout_stride = static_cast<std::size_t>(desc.hidden_size) * sizeof(std::uint16_t);

  std::vector<std::uint8_t> h_act(static_cast<std::size_t>(nslots) * desc.inter_size * act_elem_sz);
  std::vector<float> h_rw(static_cast<std::size_t>(nslots));
  std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(nslots) * code_stride);
  std::vector<std::uint16_t> h_rin(static_cast<std::size_t>(nslots) * desc.inter_size);
  std::vector<std::uint16_t> h_rout(static_cast<std::size_t>(nslots) * desc.hidden_size);
  std::vector<Exl3ExpertSlice> h_slices(static_cast<std::size_t>(nslots));

  hal::memcpy_d2h_async(h_act.data(), act, h_act.size(), stream);
  hal::memcpy_d2h_async(h_rw.data(), router_weights, h_rw.size() * sizeof(float), stream);

  std::vector<float> h_conv_w;
  std::vector<float> h_conv_state;
  if (desc.apply_short_conv) {
    h_conv_w.resize(static_cast<std::size_t>(desc.hidden_size) * 4);
    h_conv_state.resize(static_cast<std::size_t>(3) * desc.hidden_size);
    hal::memcpy_d2h_async(h_conv_w.data(), conv_w, h_conv_w.size() * sizeof(float), stream);
    hal::memcpy_d2h_async(h_conv_state.data(), conv_state, h_conv_state.size() * sizeof(float), stream);
  }

  for (int s = 0; s < nslots; ++s) {
    const Exl3ExpertSlice& sl = slot_experts[static_cast<std::size_t>(s)];
    if (!sl.codes || !sl.rin || !sl.rout) {
      throw std::invalid_argument("exl3_moe_down_direct: null expert slice pointer");
    }
    std::uint8_t* dst_c = h_codes.data() + static_cast<std::size_t>(s) * code_stride;
    std::uint16_t* dst_ri = h_rin.data() + static_cast<std::size_t>(s) * desc.inter_size;
    std::uint16_t* dst_ro = h_rout.data() + static_cast<std::size_t>(s) * desc.hidden_size;
    hal::memcpy_d2h_async(dst_c, sl.codes, code_stride, stream);
    hal::memcpy_d2h_async(dst_ri, sl.rin, rin_stride, stream);
    hal::memcpy_d2h_async(dst_ro, sl.rout, rout_stride, stream);
    h_slices[static_cast<std::size_t>(s)] = {dst_c, dst_ri, dst_ro};
  }
  hal::stream_synchronize(stream);

  std::vector<float> h_out(static_cast<std::size_t>(desc.M) * desc.hidden_size);
  std::vector<float> h_hist;
  if (hist_out != nullptr) h_hist.resize(h_out.size());
  detail::exl3_moe_down_direct_host(desc, h_act.data(), h_rw.data(), h_slices,
                                    desc.apply_short_conv ? h_conv_w.data() : nullptr,
                                    desc.apply_short_conv ? h_conv_state.data() : nullptr,
                                    h_out.data(),
                                    hist_out ? h_hist.data() : nullptr);

  hal::memcpy_h2d_async(out, h_out.data(), h_out.size() * sizeof(float), stream);
  if (hist_out != nullptr) {
    hal::memcpy_h2d_async(hist_out, h_hist.data(), h_hist.size() * sizeof(float), stream);
  }
  if (desc.apply_short_conv) {
    hal::memcpy_h2d_async(conv_state, h_conv_state.data(), h_conv_state.size() * sizeof(float), stream);
  }
  hal::stream_synchronize(stream);
  return DispatchPath::PortableFallback;
}

DispatchPath run_fp8_row_gemv_fallback(const Fp8RowGemvDesc& desc, const Fp8RowGemvArgs& args,
                                       hal::StreamHandle stream) {
  validate_fp8_row_gemv_desc(desc);
  if (!args.x || !args.weights || !args.row_scales || !args.y) {
    throw std::invalid_argument("fp8_row_gemv: null buffer argument");
  }
  if (hal::is_stream_capturing(stream)) {
    throw std::runtime_error("fp8_row_gemv portable fallback cannot run inside graph capture");
  }

  const std::size_t x_elem_sz = (desc.input_dtype == DType::FP32) ? 4u : 2u;
  const std::size_t y_elem_sz = (desc.output_dtype == DType::FP32) ? 4u : 2u;
  std::vector<std::uint8_t> h_x(static_cast<std::size_t>(desc.M) * desc.x_stride * x_elem_sz);
  std::vector<std::uint8_t> h_w(static_cast<std::size_t>(desc.rows) * desc.k_stride);
  std::vector<float> h_s(static_cast<std::size_t>(desc.rows));
  hal::memcpy_d2h_async(h_x.data(), args.x, h_x.size(), stream);
  hal::memcpy_d2h_async(h_w.data(), args.weights, h_w.size(), stream);
  hal::memcpy_d2h_async(h_s.data(), args.row_scales, h_s.size() * sizeof(float), stream);
  hal::stream_synchronize(stream);

  std::vector<std::uint8_t> h_y(static_cast<std::size_t>(desc.M) * desc.y_stride * y_elem_sz, 0u);
  if (desc.y_stride > desc.rows) {
    // Preserve padded output tail when writing back whole [M, y_stride] buffer.
    hal::memcpy_d2h_async(h_y.data(), args.y, h_y.size(), stream);
    hal::stream_synchronize(stream);
  }
  detail::fp8_row_gemv_host(desc, h_x.data(), h_w.data(), h_s.data(), h_y.data());
  hal::memcpy_h2d_async(args.y, h_y.data(), h_y.size(), stream);
  hal::stream_synchronize(stream);
  return DispatchPath::PortableFallback;
}

DispatchPath run_q4_row_gemv_fallback(const Q4RowGemvDesc& desc, const Q4RowGemvArgs& args,
                                      hal::StreamHandle stream) {
  validate_q4_row_gemv_desc(desc);
  if (!args.x || !args.nibbles || !args.block_scales || !args.y) {
    throw std::invalid_argument("q4_row_gemv: null buffer argument");
  }
  if (hal::is_stream_capturing(stream)) {
    throw std::runtime_error("q4_row_gemv portable fallback cannot run inside graph capture");
  }

  const std::size_t x_elem_sz = (desc.input_dtype == DType::FP32) ? 4u : 2u;
  const std::size_t y_elem_sz = (desc.output_dtype == DType::FP32) ? 4u : 2u;
  std::vector<std::uint8_t> h_x(static_cast<std::size_t>(desc.M) * desc.x_stride * x_elem_sz);
  std::vector<std::uint8_t> h_n(static_cast<std::size_t>(desc.rows) * static_cast<std::size_t>(desc.k_stride / 2));
  std::vector<std::uint16_t> h_s(static_cast<std::size_t>(desc.rows) * static_cast<std::size_t>(desc.k_stride / 32));
  hal::memcpy_d2h_async(h_x.data(), args.x, h_x.size(), stream);
  hal::memcpy_d2h_async(h_n.data(), args.nibbles, h_n.size(), stream);
  hal::memcpy_d2h_async(h_s.data(), args.block_scales, h_s.size() * sizeof(std::uint16_t), stream);
  hal::stream_synchronize(stream);

  std::vector<std::uint8_t> h_y(static_cast<std::size_t>(desc.M) * desc.y_stride * y_elem_sz, 0u);
  if (desc.y_stride > desc.rows) {
    hal::memcpy_d2h_async(h_y.data(), args.y, h_y.size(), stream);
    hal::stream_synchronize(stream);
  }
  detail::q4_row_gemv_host(desc, h_x.data(), h_n.data(), h_s.data(), h_y.data());
  hal::memcpy_h2d_async(args.y, h_y.data(), h_y.size(), stream);
  hal::stream_synchronize(stream);
  return DispatchPath::PortableFallback;
}

}  // namespace ingine::ops
