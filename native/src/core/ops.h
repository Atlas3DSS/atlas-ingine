// Model-facing operation descriptors, layout/precision contracts, and backend dispatch boundary.
//
// Model code constructs descriptors owning the logical tensor representation (dtype, accumulator, packed
// layout, shape/strides, rounding mode, execution constraints); backends resolve descriptors against their
// capabilities and execute natively or via explicit portable fallback. 100% CUDA-free.
#pragma once

#include "core/dtype.h"
#include "core/hal.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ingine::ops {

enum class PackedLayout : std::uint8_t {
  DenseRowMajor = 0,
  DenseColMajor = 1,
  Q4_0_SoA_1296 = 2,  // [hidden/2 nibble bytes | (hidden/32)*2 FP16 scale bytes], 1296 B for H=2304
  Exl3_2_Tile16x16 = 3,
  Exl3_3_Tile16x16 = 4,
  Fp8E4M3RowMajor = 5,
};

enum class ActRounding : std::uint8_t {
  None = 0,
  Bf16Rn = 1,
  Fp16RnSat = 2,
};

enum class DispatchPath : std::uint8_t {
  Native = 0,
  PortableFallback = 1,
};

// Token-ID bounds enforcement contract for model-facing embedding ops:
//   * Every token ID must satisfy 0 <= id < desc.vocab_size.
//   * Validate (default): synchronously reads back and validates the ACTUAL args.token_ids buffer consumed
//     by execution before writing args.out. Rejects OOB IDs with std::out_of_range on every backend, and
//     throws std::logic_error if invoked during stream capture (where buffer readback is disallowed).
//   * DeferredFlag: capture-safe replay-time bounds check bound to the ACTUAL args.token_ids buffer on
//     every execution/replay. Requires non-null args.invalid_token_flag (throws std::invalid_argument if null),
//     clears it stream-ordered to 0 before every launch/replay, records 1 on OOB without fabricating zero rows,
//     and is enforced after synchronization via ops::check_deferred_token_bounds(flag, desc.vocab_size).
//     Caller contract: whenever *invalid_token_flag != 0, treat the entire output tensor as unusable
//     (CUDA native still computes valid neighboring rows, whereas CPU native/portable leave output unchanged).
//   * PreValidated: for model callers enforcing [0, vocab_size) at host admission before every launch/replay
//     (EngineGenerator, BatchGenerator, Runtime::set_inputs). Preserves zero-sync capture/fast path while
//     device kernels still guard OOB table reads and record invalid_token_flag (cleared stream-ordered).
enum class TokenBoundsMode : std::uint8_t {
  Validate = 0,
  DeferredFlag = 1,
  PreValidated = 2,
};

struct OpResolution {
  bool supported = false;
  hal::BackendKind backend = hal::BackendKind::Cpu;
  DispatchPath path = DispatchPath::Native;
  const char* reason = "";
};

struct EmbedQ4RmsNormDesc {
  int tokens = 0;
  int vocab_size = 0;
  int hidden_size = 2304;
  DType token_dtype = DType::I64;
  DType weight_storage_dtype = DType::U8;
  PackedLayout weight_layout = PackedLayout::Q4_0_SoA_1296;
  std::size_t weight_row_bytes = 1296;
  DType norm_weight_dtype = DType::FP32;
  DType output_dtype = DType::FP32;
  DType accumulator_dtype = DType::FP32;
  ActRounding output_rounding = ActRounding::Bf16Rn;
  std::int64_t out_row_stride = 2304;
  float eps = 1e-6f;
  bool allow_pdl = true;
  TokenBoundsMode token_bounds = TokenBoundsMode::Validate;
};

struct EmbedQ4RmsNormArgs {
  const std::int64_t* token_ids = nullptr;     // device [tokens]
  const void* table_q4 = nullptr;              // device u8 [vocab_size, weight_row_bytes]
  const float* norm_weight = nullptr;          // device fp32 [hidden_size]
  float* out = nullptr;                        // device fp32 [tokens, out_row_stride]
  std::uint32_t* invalid_token_flag = nullptr; // required for DeferredFlag; optional u32 [1] set to 1 on OOB
};

// Descriptor preserving prefill / drafter GEMM strides, output dtype, FP32 accumulation/split-K policy,
// and bounded workspace requirements across backends.
struct DenseGemmDesc {
  int M = 0;
  int N = 0;
  int K = 0;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  DType input_dtype = DType::BF16;
  DType output_dtype = DType::BF16;
  DType accumulator_dtype = DType::FP32;
  bool fp32_splitk_reduction = true;
  std::size_t max_workspace_bytes = 32u << 20;
};

struct DenseGemmArgs {
  const void* a = nullptr;  // device [M, lda] in desc.input_dtype (BF16 or FP16)
  const void* b = nullptr;  // device [N, ldb] row-major transposed RHS in desc.input_dtype (C = A * B^T)
  void* c = nullptr;        // device [M, ldc] in desc.output_dtype (FP32 or input_dtype)
};

ActRounding default_act_rounding() noexcept;
EmbedQ4RmsNormDesc make_inkling_embed_q4_desc(int tokens, int vocab_size = 201024, bool allow_pdl = true) noexcept;

void validate_embed_q4_rmsnorm_desc(const EmbedQ4RmsNormDesc& desc);
void validate_dense_gemm_desc(const DenseGemmDesc& desc);
void validate_token_ids(const std::int64_t* host_token_ids, int tokens, int vocab_size);
void validate_token_ids_i32(const std::int32_t* host_token_ids, int tokens, int vocab_size);
void check_deferred_token_bounds(std::uint32_t invalid_token_flag, int vocab_size);

// Exact Q4_0 SoA row decoder: [hidden_size/2 nibble bytes | (hidden_size/32)*2 FP16 scale bytes] -> float[hidden_size].
// Canonical rule matching CUDA kernels:
//   d = isfinite(fp16_to_f32(scale)) ? fp16_to_f32(scale) : 0.0f
//   lane = std::fmaf(static_cast<float>(nibble), d, -8.0f * d)  (all zero products canonicalize to +0.0f / 0x00000000).
void decode_q4_0_row(const std::uint8_t* row_bytes, int hidden_size, float* out_f32);

// Backend-dispatched Q4_0 SoA decoder over [rows, row_bytes] -> float[rows * hidden_size] on `stream`.
void decode_q4_0(const void* table_q4, int rows, int hidden_size, float* out_f32, hal::StreamHandle stream);

// Shared backend-neutral fallback using HAL async copies + stream synchronization.
DispatchPath run_embed_q4_rmsnorm_fallback(const EmbedQ4RmsNormDesc& desc, const EmbedQ4RmsNormArgs& args,
                                           hal::StreamHandle stream);

// Backend-resolved operation entry points (implemented by ingine_ops_<backend>).
OpResolution resolve_embed_q4_rmsnorm(const EmbedQ4RmsNormDesc& desc, bool allow_fallback = true);
DispatchPath run_embed_q4_rmsnorm(const EmbedQ4RmsNormDesc& desc, const EmbedQ4RmsNormArgs& args,
                                  hal::StreamHandle stream, bool allow_fallback = true,
                                  bool force_fallback = false);

OpResolution resolve_dense_gemm(const DenseGemmDesc& desc, bool allow_fallback = true);
DispatchPath run_dense_gemm_fallback(const DenseGemmDesc& desc, const DenseGemmArgs& args,
                                     hal::StreamHandle stream);
DispatchPath run_dense_gemm(const DenseGemmDesc& desc, const DenseGemmArgs& args,
                            hal::StreamHandle stream, bool allow_fallback = true,
                            bool force_fallback = false);

// -----------------------------------------------------------------------------
// Track 2 Step 2B: Inkling-2-Mini EXL3 (2/3-bit MCG + 128-pt FWHT) & FP8 dense
// -----------------------------------------------------------------------------

struct Exl3DequantDesc {
  int bits = 2;             // 2 or 3 bits per weight (EXL3_2 / EXL3_3)
  int num_experts = 128;    // >= 1
  int num_selected = 1;     // >= 1
  int rows = 0;             // > 0, multiple of 128
  int cols = 0;             // > 0, multiple of 128
  DType output_dtype = DType::FP32;
  std::size_t max_storage_slice_bytes = 128u << 20;
};

struct Exl3DequantArgs {
  const void* codes = nullptr;           // device u8 [num_experts, rows/16, cols/16, 32*bits]
  const void* rin = nullptr;             // device fp16 [num_experts, cols]
  const void* rout = nullptr;            // device fp16 [num_experts, rows]
  const std::int32_t* experts = nullptr; // device i32 [num_selected]
  void* out = nullptr;                   // device output_dtype [num_selected, rows, cols]
};

struct Exl3MoeUpDesc {
  int bits = 2;              // 2 or 3
  int M = 1;                 // >= 1
  int hidden_size = 2304;    // > 0, multiple of 128
  int inter_size = 1152;     // > 0, multiple of 128
  int num_experts = 128;     // >= 1
  int top_k = 8;             // >= 1
  DType io_dtype = DType::BF16;
  float gate_softcap = 4.0f;
  float up_softcap = 25.0f;
};

struct Exl3MoeUpArgs {
  const void* x = nullptr;                  // device io_dtype [M, hidden_size]
  const std::int32_t* expert_idx = nullptr; // device i32 [M, top_k]
  const void* codes = nullptr;              // device u8 [num_experts, (2*inter_size)/16, hidden_size/16, 32*bits]
  const void* rin = nullptr;                // device fp16 [num_experts, hidden_size]
  const void* rout = nullptr;               // device fp16 [num_experts, 2*inter_size]
  void* out = nullptr;                      // device io_dtype [M, top_k, inter_size]
};

struct Exl3MoeDownDesc {
  int bits = 3;              // 2 or 3
  int M = 1;                 // >= 1
  int hidden_size = 2304;    // > 0, multiple of 128
  int inter_size = 1152;     // > 0, multiple of 128
  int num_experts = 128;     // >= 1
  int top_k = 8;             // >= 1
  DType act_dtype = DType::BF16;
  bool apply_short_conv = true;
};

struct Exl3MoeDownArgs {
  const void* act = nullptr;                // device act_dtype [M, top_k, inter_size]
  const std::int32_t* expert_idx = nullptr; // device i32 [M, top_k]
  const float* router_weights = nullptr;    // device fp32 [M, top_k]
  const void* codes = nullptr;              // device u8 [num_experts, hidden_size/16, inter_size/16, 32*bits]
  const void* rin = nullptr;                // device fp16 [num_experts, inter_size]
  const void* rout = nullptr;               // device fp16 [num_experts, hidden_size]
  const float* conv_w = nullptr;            // device fp32 [hidden_size, 4] (if apply_short_conv)
  float* conv_state = nullptr;              // device fp32 [3, hidden_size] in/out (if apply_short_conv)
  float* out = nullptr;                     // device fp32 [M, hidden_size]
  float* hist_out = nullptr;                // optional device fp32 [M, hidden_size]
};

struct Exl3ExpertSlice {
  const void* codes = nullptr;
  const void* rin = nullptr;
  const void* rout = nullptr;
};

struct Fp8RowGemvDesc {
  int M = 1;           // >= 1
  int rows = 0;        // >= 1
  int cols = 0;        // >= 1
  int x_stride = 0;    // >= cols
  int k_stride = 0;    // >= cols
  int y_stride = 0;    // >= y_row_off + rows
  int y_row_off = 0;   // >= 0
  DType input_dtype = DType::BF16;
  DType output_dtype = DType::BF16;
  ActRounding fp32_output_rounding = ActRounding::None;
  bool concurrent_in_batch = false;
};

struct Fp8RowGemvArgs {
  const void* x = nullptr;           // device input_dtype [M, x_stride]
  const void* weights = nullptr;     // device fp8_e4m3fn [rows, k_stride]
  const float* row_scales = nullptr; // device fp32 [rows]
  void* y = nullptr;                 // device output_dtype [M, y_stride]
};

struct Q4RowGemvDesc {
  int M = 1;           // >= 1
  int rows = 0;        // >= 1
  int cols = 0;        // >= 32, multiple of 32
  int x_stride = 0;    // >= cols
  int k_stride = 0;    // >= cols, multiple of 32
  int y_stride = 0;    // >= y_row_off + rows
  int y_row_off = 0;   // >= 0
  DType input_dtype = DType::BF16;
  DType output_dtype = DType::BF16;
  ActRounding fp32_output_rounding = ActRounding::None;
  bool concurrent_in_batch = false;
};

struct Q4RowGemvArgs {
  const void* x = nullptr;                  // device input_dtype [M, x_stride]
  const void* nibbles = nullptr;            // device u8 [rows, k_stride / 2]
  const std::uint16_t* block_scales = nullptr;  // device fp16 [rows, k_stride / 32]
  void* y = nullptr;                        // device output_dtype [M, y_stride]
};

float decode_exl3_mcg_code(std::uint32_t st16) noexcept;
float decode_fp8_e4m3fn(std::uint8_t byte) noexcept;

void validate_exl3_dequant_desc(const Exl3DequantDesc& desc);
void validate_exl3_moe_up_desc(const Exl3MoeUpDesc& desc);
void validate_exl3_moe_down_desc(const Exl3MoeDownDesc& desc);
void validate_fp8_row_gemv_desc(const Fp8RowGemvDesc& desc);
void validate_q4_row_gemv_desc(const Q4RowGemvDesc& desc);

OpResolution resolve_exl3_dequant(const Exl3DequantDesc& desc, bool allow_fallback = true);
DispatchPath run_exl3_dequant_fallback(const Exl3DequantDesc& desc, const Exl3DequantArgs& args,
                                       hal::StreamHandle stream);
DispatchPath run_exl3_dequant(const Exl3DequantDesc& desc, const Exl3DequantArgs& args,
                              hal::StreamHandle stream, bool allow_fallback = true,
                              bool force_fallback = false);

OpResolution resolve_exl3_moe_up(const Exl3MoeUpDesc& desc, bool allow_fallback = true);
DispatchPath run_exl3_moe_up_fallback(const Exl3MoeUpDesc& desc, const Exl3MoeUpArgs& args,
                                      hal::StreamHandle stream);
DispatchPath run_exl3_moe_up(const Exl3MoeUpDesc& desc, const Exl3MoeUpArgs& args,
                             hal::StreamHandle stream, bool allow_fallback = true,
                             bool force_fallback = false);
DispatchPath run_exl3_moe_up_direct_fallback(const Exl3MoeUpDesc& desc,
                                             const void* x,
                                             std::span<const Exl3ExpertSlice> slot_experts,
                                             void* out,
                                             hal::StreamHandle stream);
DispatchPath run_exl3_moe_up_direct(const Exl3MoeUpDesc& desc,
                                    const void* x,
                                    std::span<const Exl3ExpertSlice> slot_experts,
                                    void* out,
                                    hal::StreamHandle stream);

OpResolution resolve_exl3_moe_down(const Exl3MoeDownDesc& desc, bool allow_fallback = true);
DispatchPath run_exl3_moe_down_fallback(const Exl3MoeDownDesc& desc, const Exl3MoeDownArgs& args,
                                        hal::StreamHandle stream);
DispatchPath run_exl3_moe_down(const Exl3MoeDownDesc& desc, const Exl3MoeDownArgs& args,
                               hal::StreamHandle stream, bool allow_fallback = true,
                               bool force_fallback = false);
DispatchPath run_exl3_moe_down_direct_fallback(const Exl3MoeDownDesc& desc,
                                               const void* act,
                                               const float* router_weights,
                                               std::span<const Exl3ExpertSlice> slot_experts,
                                               const float* conv_w,
                                               float* conv_state,
                                               float* out,
                                               float* hist_out,
                                               hal::StreamHandle stream);
DispatchPath run_exl3_moe_down_direct(const Exl3MoeDownDesc& desc,
                                      const void* act,
                                      const float* router_weights,
                                      std::span<const Exl3ExpertSlice> slot_experts,
                                      const float* conv_w,
                                      float* conv_state,
                                      float* out,
                                      float* hist_out,
                                      hal::StreamHandle stream);

OpResolution resolve_fp8_row_gemv(const Fp8RowGemvDesc& desc, bool allow_fallback = true);
DispatchPath run_fp8_row_gemv_fallback(const Fp8RowGemvDesc& desc, const Fp8RowGemvArgs& args,
                                       hal::StreamHandle stream);
DispatchPath run_fp8_row_gemv(const Fp8RowGemvDesc& desc, const Fp8RowGemvArgs& args,
                              hal::StreamHandle stream, bool allow_fallback = true,
                              bool force_fallback = false);

OpResolution resolve_q4_row_gemv(const Q4RowGemvDesc& desc, bool allow_fallback = true);
DispatchPath run_q4_row_gemv_fallback(const Q4RowGemvDesc& desc, const Q4RowGemvArgs& args,
                                      hal::StreamHandle stream);
DispatchPath run_q4_row_gemv(const Q4RowGemvDesc& desc, const Q4RowGemvArgs& args,
                             hal::StreamHandle stream, bool allow_fallback = true,
                             bool force_fallback = false);

// -----------------------------------------------------------------------------
// Track 2 Iter 4: M==1 GPU-resident portable decode ops (H=2304, Vulkan native)
// -----------------------------------------------------------------------------

bool has_portable_m1_gpu_ops() noexcept;
bool has_portable_attn_m1_gpu_ops() noexcept;

struct PortableAttnM1Args {
  const float* proj_f32 = nullptr;   // device [R]
  const float* q_scale = nullptr;    // device [24 * 128]
  const float* r_scale = nullptr;    // device [24 * 16]
  const float* rel_proj = nullptr;   // device [16 * 1024] (pre-rounded)
  const float* k_cw = nullptr;       // device k_static[4*1024] (full) or k_conv[1024*4] (sliding)
  const float* v_cw = nullptr;       // device v_static[4*1024] (full) or v_conv[1024*4] (sliding)
  float* conv_k_state = nullptr;     // device [3 * 1024]
  float* conv_v_state = nullptr;     // device [3 * 1024]
  void* k_cache_slot = nullptr;      // device: full slot [max_ctx, row_b] or ring [1024, 2048 B]
  void* v_cache_slot = nullptr;      // device: full slot [max_ctx, row_b] or ring [1024, 2048 B]
  std::size_t kv_slot_bytes = 0;     // byte size of this single full slot or ring
  std::int32_t* ring_pos_slot = nullptr; // device [1024] (sliding only; nullptr for full)
  float* scratch_q = nullptr;        // device [24 * 128]
  float* scratch_rel = nullptr;      // device [24 * 1024]
  void* out_act = nullptr;           // device ActT [24 * 128]
  bool is_full = false;
  std::uint32_t kv_format = 1;       // 0 = Act, 1 = Fp8
  DType act_dtype = DType::BF16;
  std::uint32_t pos = 0;
  float tau = 1.0f;
  std::uint32_t q_off = 0;
  std::uint32_t gate_off = 0;
  std::uint32_t rel_off = 0;
  std::uint32_t sink_off = 0;
  std::uint32_t k_off = 0;
  std::uint32_t v_off = 0;
  std::uint32_t kdyn_off = 0;
  std::uint32_t vdyn_off = 0;
  std::uint32_t* thermal_heat_q8 = nullptr;  // optional device [thermal_max_pages] Q24.8 heat accumulator
  std::uint32_t thermal_max_pages = 0;
};

void run_portable_attn_m1(const PortableAttnM1Args& args, hal::StreamHandle stream);

struct PortableSconvM1Args {
  const float* in_f32 = nullptr;   // device [2304]
  const float* conv_w = nullptr;   // device [2304, 4]
  float* conv_state = nullptr;     // device [3, 2304]
  float* state_f32 = nullptr;      // device [20, 2304]
  std::uint32_t out_slot = 0;
};

struct PortableMixM1Args {
  float* state_f32 = nullptr;      // device [20, 2304]
  const float* queries = nullptr;  // optional device [Q, 2304]
  const float* norm_w = nullptr;   // optional device [Q, 2304]
  void* out_act = nullptr;         // optional device ActT [Q, 2304]
  std::uint32_t nblocks = 0;
  std::uint32_t blk[4] = {0, 0, 0, 0};
  std::uint32_t base_slot = 0xffffffffu;
  std::uint32_t write_slot = 0xffffffffu;
  std::uint32_t partial_slot = 0xffffffffu;
  std::uint32_t Q = 1;
  bool skip = false;
  std::uint32_t out_f32_slot = 0xffffffffu;
  DType act_dtype = DType::BF16;
};

struct PortableMsgGatesM1Args {
  const float* state_f32 = nullptr;  // device [20, 2304]
  std::uint32_t h_slot = 0;
  bool h_shared = false;
  std::uint32_t msg_slot = 0;
  std::uint32_t G = 1;               // 1 or 3
  DType act_dtype = DType::BF16;
  const void* w_down = nullptr;      // device ActT [G, 64, 4608]
  const void* w_forget = nullptr;    // device ActT [G, 2304, 64]
  const void* w_gain = nullptr;      // device ActT [G, 2304, 64]
  const float* norm_w = nullptr;     // device [G, 2304]
  float* scratch_cat = nullptr;      // device [G, 4608]
  float* scratch_g = nullptr;        // device [G, 64]
  float* scratch_gated = nullptr;    // device [G, 2304]
  void* out_act = nullptr;           // device ActT [G, 2304]
};

struct PortableRouterM1Args {
  const void* x_act = nullptr;     // device ActT [2304]
  const void* w_act = nullptr;     // device ActT [num_experts, 2304]
  const float* bias = nullptr;     // device [num_experts]
  float* out_sb = nullptr;         // device [2 * num_experts]
  std::uint32_t num_experts = 128;
  DType act_dtype = DType::BF16;
};

void run_portable_sconv_m1(const PortableSconvM1Args& args, hal::StreamHandle stream);
void run_portable_mix_m1(const PortableMixM1Args& args, hal::StreamHandle stream);
void run_portable_msg_gates_m1(const PortableMsgGatesM1Args& args, hal::StreamHandle stream);
void run_portable_router_m1(const PortableRouterM1Args& args, hal::StreamHandle stream);

}  // namespace ingine::ops
