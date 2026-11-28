#include "core/ops.h"
#include "core/ops_exl3_host.h"

#include "core/cpu_kernels.h"
#include "core/cpu_pool.h"
#include "core/act.h"
#include "core/kleidiai_gemm.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace ingine::ops {
OpResolution resolve_embed_q4_rmsnorm(const EmbedQ4RmsNormDesc& desc, bool /*allow_fallback*/) {
  validate_embed_q4_rmsnorm_desc(desc);
  return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native, "cpu native Q4_0 embed + RMSNorm (SIMD+pool)"};
}

void decode_q4_0(const void* table_q4, int rows, int hidden_size, float* out_f32, hal::StreamHandle stream) {
  if (!table_q4 || !out_f32) throw std::invalid_argument("decode_q4_0: null pointer");
  if (rows < 1) throw std::invalid_argument("decode_q4_0: rows must be >= 1");
  if (hidden_size <= 0 || (hidden_size % 32) != 0) {
    throw std::invalid_argument("decode_q4_0: hidden_size must be a positive multiple of 32");
  }
  hal::stream_synchronize(stream);
  cpu::decode_q4_0_rows(static_cast<const std::uint8_t*>(table_q4), rows, hidden_size, out_f32,
                        &cpu::CpuThreadPool::global());
}

DispatchPath run_embed_q4_rmsnorm(const EmbedQ4RmsNormDesc& desc, const EmbedQ4RmsNormArgs& args,
                                  hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_embed_q4_rmsnorm(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (force_fallback || res.path == DispatchPath::PortableFallback) {
    if (!allow_fallback) throw std::invalid_argument("embed_q4_rmsnorm: portable fallback disabled");
    return run_embed_q4_rmsnorm_fallback(desc, args, stream);
  }
  if (!args.token_ids || !args.table_q4 || !args.norm_weight || !args.out) {
    throw std::invalid_argument("embed_q4_rmsnorm: null buffer argument");
  }
  if (desc.token_bounds == TokenBoundsMode::DeferredFlag && args.invalid_token_flag == nullptr) {
    throw std::invalid_argument("embed_q4_rmsnorm: TokenBoundsMode::DeferredFlag requires invalid_token_flag");
  }

  hal::stream_synchronize(stream);
  if (args.invalid_token_flag != nullptr) *args.invalid_token_flag = 0u;
  try {
    validate_token_ids(args.token_ids, desc.tokens, desc.vocab_size);
  } catch (const std::out_of_range&) {
    if (args.invalid_token_flag != nullptr) *args.invalid_token_flag = 1u;
    if (desc.token_bounds == TokenBoundsMode::DeferredFlag) return DispatchPath::Native;
    throw;
  }

  cpu::embed_q4_rmsnorm_cpu(desc, args, &cpu::CpuThreadPool::global());
  return DispatchPath::Native;
}

OpResolution resolve_dense_gemm(const DenseGemmDesc& desc, bool /*allow_fallback*/) {
  validate_dense_gemm_desc(desc);
  if (kleidiai_bf16_gemm_available() && desc.input_dtype == DType::BF16) {
    return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native,
                        "cpu arm64 KleidiAI BF16 GEMM"};
  }
  return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native, "cpu native dense_gemm"};
}

DispatchPath run_dense_gemm(const DenseGemmDesc& desc, const DenseGemmArgs& args,
                            hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_dense_gemm(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (force_fallback || res.path == DispatchPath::PortableFallback) {
    if (!allow_fallback) throw std::invalid_argument("dense_gemm: portable fallback disabled");
    return run_dense_gemm_fallback(desc, args, stream);
  }
  if (!args.a || !args.b || !args.c) {
    throw std::invalid_argument("dense_gemm: null buffer argument");
  }

  hal::stream_synchronize(stream);
  if (run_kleidiai_bf16_gemm(desc, args.a, args.b, args.c)) {
    return DispatchPath::Native;
  }

  const std::size_t M = static_cast<std::size_t>(desc.M);
  const std::size_t N = static_cast<std::size_t>(desc.N);
  const std::size_t K = static_cast<std::size_t>(desc.K);
  const std::size_t lda = static_cast<std::size_t>(desc.lda);
  const std::size_t ldb = static_cast<std::size_t>(desc.ldb);
  const std::size_t ldc = static_cast<std::size_t>(desc.ldc);
  const bool in_fp16 = (desc.input_dtype == DType::FP16);
  const auto* a16 = static_cast<const std::uint16_t*>(args.a);
  const auto* b16 = static_cast<const std::uint16_t*>(args.b);
  auto load_in = [in_fp16](std::uint16_t bits) noexcept {
    return in_fp16 ? act::host_fp16_bits_to_float(bits) : act::host_bf16_bits_to_float(bits);
  };

  for (std::size_t m = 0; m < M; ++m) {
    const std::uint16_t* a_row = a16 + m * lda;
    for (std::size_t n = 0; n < N; ++n) {
      const std::uint16_t* b_row = b16 + n * ldb;
      float acc = 0.0f;
      for (std::size_t k = 0; k < K; ++k) {
        acc += load_in(a_row[k]) * load_in(b_row[k]);
      }
      if (desc.output_dtype == DType::FP32) {
        static_cast<float*>(args.c)[m * ldc + n] = acc;
      } else if (desc.output_dtype == DType::FP16) {
        static_cast<std::uint16_t*>(args.c)[m * ldc + n] = act::host_float_to_fp16_bits(acc);
      } else {
        static_cast<std::uint16_t*>(args.c)[m * ldc + n] = act::host_float_to_bf16_bits(acc);
      }
    }
  }
  return DispatchPath::Native;
}

OpResolution resolve_exl3_dequant(const Exl3DequantDesc& desc, bool /*allow_fallback*/) {
  validate_exl3_dequant_desc(desc);
#if defined(__aarch64__)
  return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native, "cpu arm64 NEON exl3_dequant"};
#else
  return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native, "cpu native exl3_dequant"};
#endif
}

DispatchPath run_exl3_dequant(const Exl3DequantDesc& desc, const Exl3DequantArgs& args,
                              hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_exl3_dequant(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (force_fallback || res.path == DispatchPath::PortableFallback) {
    if (!allow_fallback) throw std::invalid_argument("exl3_dequant: portable fallback disabled");
    return run_exl3_dequant_fallback(desc, args, stream);
  }
  if (!args.codes || !args.rin || !args.rout || !args.experts || !args.out) {
    throw std::invalid_argument("exl3_dequant: null buffer argument");
  }
  hal::stream_synchronize(stream);
  detail::exl3_dequant_host(desc,
                            static_cast<const std::uint8_t*>(args.codes),
                            static_cast<const std::uint16_t*>(args.rin),
                            static_cast<const std::uint16_t*>(args.rout),
                            args.experts,
                            desc.num_experts,
                            args.out);
  return DispatchPath::Native;
}

OpResolution resolve_exl3_moe_up(const Exl3MoeUpDesc& desc, bool /*allow_fallback*/) {
  validate_exl3_moe_up_desc(desc);
#if defined(__aarch64__)
  return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native, "cpu arm64 NEON exl3_moe_up"};
#else
  return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native, "cpu native exl3_moe_up"};
#endif
}

DispatchPath run_exl3_moe_up(const Exl3MoeUpDesc& desc, const Exl3MoeUpArgs& args,
                             hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_exl3_moe_up(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (force_fallback || res.path == DispatchPath::PortableFallback) {
    if (!allow_fallback) throw std::invalid_argument("exl3_moe_up: portable fallback disabled");
    return run_exl3_moe_up_fallback(desc, args, stream);
  }
  if (!args.x || !args.expert_idx || !args.codes || !args.rin || !args.rout || !args.out) {
    throw std::invalid_argument("exl3_moe_up: null buffer argument");
  }
  hal::stream_synchronize(stream);
  detail::exl3_moe_up_host(desc, args.x, args.expert_idx,
                           static_cast<const std::uint8_t*>(args.codes),
                           static_cast<const std::uint16_t*>(args.rin),
                           static_cast<const std::uint16_t*>(args.rout),
                           desc.num_experts, args.out);
  return DispatchPath::Native;
}

DispatchPath run_exl3_moe_up_direct(const Exl3MoeUpDesc& desc,
                                    const void* x,
                                    std::span<const Exl3ExpertSlice> slot_experts,
                                    void* out,
                                    hal::StreamHandle stream) {
  validate_exl3_moe_up_desc(desc);
  if (!x || !out) throw std::invalid_argument("exl3_moe_up_direct: null buffer argument");
  hal::stream_synchronize(stream);
  detail::exl3_moe_up_direct_host(desc, x, slot_experts, out);
  return DispatchPath::Native;
}

OpResolution resolve_exl3_moe_down(const Exl3MoeDownDesc& desc, bool /*allow_fallback*/) {
  validate_exl3_moe_down_desc(desc);
#if defined(__aarch64__)
  return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native, "cpu arm64 NEON exl3_moe_down"};
#else
  return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native, "cpu native exl3_moe_down"};
#endif
}

DispatchPath run_exl3_moe_down(const Exl3MoeDownDesc& desc, const Exl3MoeDownArgs& args,
                               hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_exl3_moe_down(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (force_fallback || res.path == DispatchPath::PortableFallback) {
    if (!allow_fallback) throw std::invalid_argument("exl3_moe_down: portable fallback disabled");
    return run_exl3_moe_down_fallback(desc, args, stream);
  }
  if (!args.act || !args.expert_idx || !args.router_weights || !args.codes || !args.rin || !args.rout || !args.out) {
    throw std::invalid_argument("exl3_moe_down: null buffer argument");
  }
  if (desc.apply_short_conv && (!args.conv_w || !args.conv_state)) {
    throw std::invalid_argument("exl3_moe_down: apply_short_conv requires conv_w and conv_state");
  }
  hal::stream_synchronize(stream);
  detail::exl3_moe_down_host(desc, args.act, args.expert_idx, args.router_weights,
                             static_cast<const std::uint8_t*>(args.codes),
                             static_cast<const std::uint16_t*>(args.rin),
                             static_cast<const std::uint16_t*>(args.rout),
                             desc.num_experts,
                             args.conv_w, args.conv_state, args.out, args.hist_out);
  return DispatchPath::Native;
}

DispatchPath run_exl3_moe_down_direct(const Exl3MoeDownDesc& desc,
                                      const void* act,
                                      const float* router_weights,
                                      std::span<const Exl3ExpertSlice> slot_experts,
                                      const float* conv_w,
                                      float* conv_state,
                                      float* out,
                                      float* hist_out,
                                      hal::StreamHandle stream) {
  validate_exl3_moe_down_desc(desc);
  if (!act || !router_weights || !out) throw std::invalid_argument("exl3_moe_down_direct: null buffer argument");
  if (desc.apply_short_conv && (!conv_w || !conv_state)) {
    throw std::invalid_argument("exl3_moe_down_direct: apply_short_conv requires conv_w and conv_state");
  }
  hal::stream_synchronize(stream);
  detail::exl3_moe_down_direct_host(desc, act, router_weights, slot_experts, conv_w, conv_state, out, hist_out);
  return DispatchPath::Native;
}

OpResolution resolve_fp8_row_gemv(const Fp8RowGemvDesc& desc, bool /*allow_fallback*/) {
  validate_fp8_row_gemv_desc(desc);
  return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native, "cpu native fp8_row_gemv"};
}

DispatchPath run_fp8_row_gemv(const Fp8RowGemvDesc& desc, const Fp8RowGemvArgs& args,
                              hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_fp8_row_gemv(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (force_fallback || res.path == DispatchPath::PortableFallback) {
    if (!allow_fallback) throw std::invalid_argument("fp8_row_gemv: portable fallback disabled");
    return run_fp8_row_gemv_fallback(desc, args, stream);
  }
  if (!args.x || !args.weights || !args.row_scales || !args.y) {
    throw std::invalid_argument("fp8_row_gemv: null buffer argument");
  }
  hal::stream_synchronize(stream);
  detail::fp8_row_gemv_host(desc, args.x,
                            static_cast<const std::uint8_t*>(args.weights),
                            args.row_scales, args.y);
  return DispatchPath::Native;
}

OpResolution resolve_q4_row_gemv(const Q4RowGemvDesc& desc, bool /*allow_fallback*/) {
  validate_q4_row_gemv_desc(desc);
  return OpResolution{true, hal::BackendKind::Cpu, DispatchPath::Native, "cpu native q4_row_gemv"};
}

DispatchPath run_q4_row_gemv(const Q4RowGemvDesc& desc, const Q4RowGemvArgs& args,
                             hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_q4_row_gemv(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (force_fallback || res.path == DispatchPath::PortableFallback) {
    if (!allow_fallback) throw std::invalid_argument("q4_row_gemv: portable fallback disabled");
    return run_q4_row_gemv_fallback(desc, args, stream);
  }
  if (!args.x || !args.nibbles || !args.block_scales || !args.y) {
    throw std::invalid_argument("q4_row_gemv: null buffer argument");
  }
  hal::stream_synchronize(stream);
  detail::q4_row_gemv_host(desc, args.x,
                           static_cast<const std::uint8_t*>(args.nibbles),
                           args.block_scales, args.y);
  return DispatchPath::Native;
}

bool has_portable_m1_gpu_ops() noexcept { return false; }
bool has_portable_attn_m1_gpu_ops() noexcept { return false; }
void run_portable_attn_m1(const PortableAttnM1Args&, hal::StreamHandle) {
  throw std::runtime_error("portable_attn_m1: unsupported on CPU backend");
}
void run_portable_sconv_m1(const PortableSconvM1Args&, hal::StreamHandle) {
  throw std::runtime_error("portable_sconv_m1: unsupported on CPU backend");
}
void run_portable_mix_m1(const PortableMixM1Args&, hal::StreamHandle) {
  throw std::runtime_error("portable_mix_m1: unsupported on CPU backend");
}
void run_portable_msg_gates_m1(const PortableMsgGatesM1Args&, hal::StreamHandle) {
  throw std::runtime_error("portable_msg_gates_m1: unsupported on CPU backend");
}
void run_portable_router_m1(const PortableRouterM1Args&, hal::StreamHandle) {
  throw std::runtime_error("portable_router_m1: unsupported on CPU backend");
}

}  // namespace ingine::ops
