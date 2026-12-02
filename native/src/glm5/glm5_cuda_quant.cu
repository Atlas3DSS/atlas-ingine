#include "glm5/glm5_cuda_quant.h"

#include "glm5/glm5_cuda_ops.h"
#include "glm5/glm5_cuda_tc.h"
#include "glm5/glm5_quant_tables.h"
#include "glm5/glm5_safetensors.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {
namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpsPerBlock = kBlockSize / 32;
constexpr int kMaxKpool = 16;

void check_cuda_launch(const char* op) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(op) + " launch failed: " + cudaGetErrorString(err));
  }
}

void require_supported_type(const char* op, std::uint32_t type_id) {
  if (!glm5_ggml_type_supported(type_id)) {
    throw std::invalid_argument(std::string(op) + ": unsupported GGML type id " + std::to_string(type_id));
  }
}

void require_positive(const char* op, const char* name, int v) {
  if (v <= 0) {
    throw std::invalid_argument(std::string(op) + ": " + name + " must be positive");
  }
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float load_dsa_elem(const void* base, std::size_t idx, Glm5DsaStorageFormat fmt) {
  switch (fmt) {
    case Glm5DsaStorageFormat::FP32:
      return static_cast<const float*>(base)[idx];
    case Glm5DsaStorageFormat::BF16:
      return quant_detail::bf16_to_f32(static_cast<const std::uint16_t*>(base)[idx]);
    case Glm5DsaStorageFormat::FP16:
      return quant_detail::fp16_to_f32(static_cast<const std::uint16_t*>(base)[idx]);
    case Glm5DsaStorageFormat::FP8_E4M3:
      return quant_detail::fp8_e4m3_to_f32(static_cast<const std::uint8_t*>(base)[idx]);
    default:
      return 0.0f;
  }
}

__device__ __forceinline__ void store_dsa_elem(void* base, std::size_t idx, float val, Glm5DsaStorageFormat fmt) {
  switch (fmt) {
    case Glm5DsaStorageFormat::FP32:
      static_cast<float*>(base)[idx] = val;
      return;
    case Glm5DsaStorageFormat::BF16:
      static_cast<std::uint16_t*>(base)[idx] = quant_detail::f32_to_bf16(val);
      return;
    case Glm5DsaStorageFormat::FP16:
      static_cast<std::uint16_t*>(base)[idx] = quant_detail::f32_to_fp16(val);
      return;
    case Glm5DsaStorageFormat::FP8_E4M3:
      static_cast<std::uint8_t*>(base)[idx] = quant_detail::f32_to_fp8_e4m3(val);
      return;
    default:
      return;
  }
}

// =============================================================================
// Compile-time specialized warp-cooperative block decoders (bit-exact with CPU)
// =============================================================================

template <std::uint32_t TypeId>
struct BlockDecoder {
  static constexpr bool kIsGeneric = true;
  static constexpr std::uint32_t kBlkElems = 0;
  struct State {};
  static __device__ __forceinline__ State load_block(const std::uint8_t*) { return {}; }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State&, std::uint32_t type_id,
                                                       int s, int lane) {
    return quant_detail::decode_elem_f32(type_id, blk, static_cast<std::uint32_t>(s * 32 + lane));
  }
};

// F16 (1): element-wise
template <>
struct BlockDecoder<1u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 1;
  struct State {};
  static __device__ __forceinline__ float decode_elem(const std::uint8_t* row_ptr, std::uint64_t col) {
    return quant_detail::fp16_to_f32(quant_detail::u16_le(row_ptr + static_cast<std::size_t>(col) * 2u));
  }
};

// BF16 (30): element-wise
template <>
struct BlockDecoder<30u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 1;
  struct State {};
  static __device__ __forceinline__ float decode_elem(const std::uint8_t* row_ptr, std::uint64_t col) {
    return quant_detail::bf16_to_f32(quant_detail::u16_le(row_ptr + static_cast<std::size_t>(col) * 2u));
  }
};

// F32 (0): element-wise
template <>
struct BlockDecoder<0u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 1;
  struct State {};
  static __device__ __forceinline__ float decode_elem(const std::uint8_t* row_ptr, std::uint64_t col) {
    return reinterpret_cast<const float*>(row_ptr)[static_cast<std::size_t>(col)];
  }
};

// Q4_0 (2): QK=32, 18 B
template <>
struct BlockDecoder<2u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 32;
  static constexpr std::uint32_t kBlkBytes = 18;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int,
                                                       int lane) {
    const std::uint8_t qbyte = blk[2 + (lane & 15)];
    const int x = (lane < 16) ? (static_cast<int>(qbyte & 0x0Fu) - 8) : (static_cast<int>(qbyte >> 4) - 8);
    return static_cast<float>(x) * st.d;
  }
};

// Q8_0 (8): QK=32, 34 B
template <>
struct BlockDecoder<8u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 32;
  static constexpr std::uint32_t kBlkBytes = 34;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int,
                                                       int lane) {
    return static_cast<float>(static_cast<std::int8_t>(blk[2 + lane])) * st.d;
  }
};

// IQ4_NL (20): QK=32, 18 B
template <>
struct BlockDecoder<20u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 32;
  static constexpr std::uint32_t kBlkBytes = 18;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int,
                                                       int lane) {
    const std::uint8_t qbyte = blk[2 + (lane & 15)];
    const std::uint8_t q = (lane < 16) ? (qbyte & 0x0Fu) : (qbyte >> 4);
    return static_cast<float>(quant_detail::ldg_table(&quant_detail::k_kvalues_iq4nl[q])) * st.d;
  }
};

// MXFP4 (39): QK=32, 17 B
template <>
struct BlockDecoder<39u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 32;
  static constexpr std::uint32_t kBlkBytes = 17;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::e8m0_to_fp32_half(blk[0])};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int,
                                                       int lane) {
    const std::uint8_t qbyte = blk[1 + (lane & 15)];
    const std::uint8_t q = (lane < 16) ? (qbyte & 0x0Fu) : (qbyte >> 4);
    return static_cast<float>(quant_detail::ldg_table(&quant_detail::k_kvalues_fp4[q])) * st.d;
  }
};

// Q4_K (12): QK=256, 144 B
template <>
struct BlockDecoder<12u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 144;
  struct State {
    float d;
    float min;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk)),
            quant_detail::fp16_to_f32(quant_detail::u16_le(blk + 2u))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int s,
                                                       int lane) {
    std::uint8_t sc = 0, m = 0;
    quant_detail::get_scale_min_k4(s, blk + 4u, &sc, &m);
    const std::uint8_t qbyte = blk[16u + static_cast<std::uint32_t>(s >> 1) * 32u + static_cast<std::uint32_t>(lane)];
    const std::uint8_t qv = ((s & 1) == 0) ? (qbyte & 0x0Fu) : (qbyte >> 4);
    return (st.d * static_cast<float>(sc)) * static_cast<float>(qv) - (st.min * static_cast<float>(m));
  }
};

// Q5_K (13): QK=256, 176 B
template <>
struct BlockDecoder<13u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 176;
  struct State {
    float d;
    float min;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk)),
            quant_detail::fp16_to_f32(quant_detail::u16_le(blk + 2u))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int s,
                                                       int lane) {
    std::uint8_t sc = 0, m = 0;
    quant_detail::get_scale_min_k4(s, blk + 4u, &sc, &m);
    const std::uint8_t qbyte = blk[48u + static_cast<std::uint32_t>(s >> 1) * 32u + static_cast<std::uint32_t>(lane)];
    const std::uint8_t low4 = ((s & 1) == 0) ? (qbyte & 0x0Fu) : (qbyte >> 4);
    const std::uint8_t hbit = static_cast<std::uint8_t>(1u << s);
    const int qv = static_cast<int>(low4) + ((blk[16u + static_cast<std::uint32_t>(lane)] & hbit) ? 16 : 0);
    return (st.d * static_cast<float>(sc)) * static_cast<float>(qv) - (st.min * static_cast<float>(m));
  }
};

// Q6_K (14): QK=256, 210 B
template <>
struct BlockDecoder<14u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 210;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk + 208u))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int s,
                                                       int lane) {
    const std::uint32_t n128 = static_cast<std::uint32_t>(s >> 2);
    const std::uint32_t q_seg = static_cast<std::uint32_t>(s & 3);
    const std::uint32_t l = static_cast<std::uint32_t>(lane);
    const std::uint8_t ql_byte = blk[n128 * 64u + ((q_seg & 1u) ? 32u : 0u) + l];
    const std::uint8_t qh_byte = blk[128u + n128 * 32u + l];
    const std::uint8_t lo4 = (q_seg < 2u) ? (ql_byte & 0x0Fu) : (ql_byte >> 4);
    const std::uint8_t hi2 = (qh_byte >> (2u * q_seg)) & 0x03u;
    const int qv = static_cast<int>(static_cast<std::int8_t>(lo4 | (hi2 << 4))) - 32;
    const std::int8_t sc_val = static_cast<std::int8_t>(blk[192u + static_cast<std::uint32_t>(s * 2) + (l >> 4)]);
    return st.d * static_cast<float>(sc_val) * static_cast<float>(qv);
  }
};

// IQ1_S (19): QK=256, 50 B — primary Maya-XS quant format; single coalesced 50-byte warp load + 4 LUT loads
template <>
struct BlockDecoder<19u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 50;
  struct State {
    float d;
    std::uint16_t raw16;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    const int lane = threadIdx.x & 31;
    std::uint16_t raw = 0;
    if (lane < 25) {
      raw = quant_detail::u16_le(blk + 2u * static_cast<std::uint32_t>(lane));
    }
    const std::uint16_t d16 = __shfl_sync(0xffffffffu, raw, 0);
    return {quant_detail::fp16_to_f32(d16), raw};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t*, const State& st, std::uint32_t, int s,
                                                       int lane) {
    const std::uint16_t qh = __shfl_sync(0xffffffffu, st.raw16, 17 + s);
    const float dl = st.d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    const std::uint32_t l = static_cast<std::uint32_t>(lane >> 3);
    const std::uint16_t qs16 = __shfl_sync(0xffffffffu, st.raw16, 1 + 2 * s + static_cast<int>(l >> 1));
    std::uint64_t gword = 0;
    if ((lane & 7) == 0) {
      const std::uint32_t qs_byte = ((l & 1u) == 0u) ? (qs16 & 0xFFu) : (qs16 >> 8);
      const std::uint32_t g_idx = qs_byte | ((static_cast<std::uint32_t>(qh >> (3u * l)) & 7u) << 8);
      gword = quant_detail::ldg_table(&quant_detail::k_iq1s_grid[g_idx]);
    }
    const int src_lane = lane & ~7;
    const std::uint32_t lo = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(gword), src_lane);
    const std::uint32_t hi = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(gword >> 32), src_lane);
    const std::uint32_t word32 = ((lane & 4) == 0) ? lo : hi;
    const auto gv =
        static_cast<std::int8_t>(static_cast<std::uint8_t>(word32 >> (8u * static_cast<std::uint32_t>(lane & 3))));
    return dl * (static_cast<float>(gv) + delta);
  }
};

// IQ1_M (29): QK=256, 56 B — 4 LUT loads per warp + shuffle broadcast
template <>
struct BlockDecoder<29u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 56;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    const std::uint16_t sc0 = quant_detail::u16_le(blk + 48u);
    const std::uint16_t sc1 = quant_detail::u16_le(blk + 50u);
    const std::uint16_t sc2 = quant_detail::u16_le(blk + 52u);
    const std::uint16_t sc3 = quant_detail::u16_le(blk + 54u);
    const std::uint16_t d16 = static_cast<std::uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                         ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
    return {quant_detail::fp16_to_f32(d16)};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int s,
                                                       int lane) {
    const std::uint32_t ib = static_cast<std::uint32_t>(s);
    const std::uint32_t l = static_cast<std::uint32_t>(lane >> 3);
    const std::uint16_t sc_pair = quant_detail::u16_le(blk + 48u + 2u * (ib >> 1));
    const std::uint32_t sc_shift = 6u * (ib & 1u) + ((l >= 2u) ? 3u : 0u);
    const float dl = st.d * static_cast<float>(2u * ((sc_pair >> sc_shift) & 0x7u) + 1u);
    const std::uint8_t qh_byte = blk[32u + 2u * ib + (l >> 1)];
    const float delta = (((l & 1u) == 0u) ? (qh_byte & 0x08u) : (qh_byte & 0x80u)) ? -0.125f : 0.125f;
    std::uint64_t gword = 0;
    if ((lane & 7) == 0) {
      const std::uint32_t g_idx = ((l & 1u) == 0u)
                                      ? (static_cast<std::uint32_t>(blk[4u * ib + l]) |
                                         ((static_cast<std::uint32_t>(qh_byte) << 8) & 0x700u))
                                      : (static_cast<std::uint32_t>(blk[4u * ib + l]) |
                                         ((static_cast<std::uint32_t>(qh_byte) << 4) & 0x700u));
      gword = quant_detail::ldg_table(&quant_detail::k_iq1s_grid[g_idx]);
    }
    const int src_lane = lane & ~7;
    const std::uint32_t lo = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(gword), src_lane);
    const std::uint32_t hi = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(gword >> 32), src_lane);
    const std::uint32_t word32 = ((lane & 4) == 0) ? lo : hi;
    const auto gv = static_cast<std::int8_t>(static_cast<std::uint8_t>(word32 >> (8u * static_cast<std::uint32_t>(lane & 3))));
    return dl * (static_cast<float>(gv) + delta);
  }
};

// IQ2_XXS (16): QK=256, 66 B — 4 LUT loads per warp + shuffle broadcast
template <>
struct BlockDecoder<16u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 66;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int s,
                                                       int lane) {
    const std::uint32_t ib32 = static_cast<std::uint32_t>(s);
    const std::uint32_t l = static_cast<std::uint32_t>(lane >> 3);
    const std::uint32_t k = static_cast<std::uint32_t>(lane & 7);
    const std::uint32_t aux32_1 = quant_detail::u32_le(blk + 2u + 8u * ib32 + 4u);
    const float db = st.d * (0.5f + static_cast<float>(aux32_1 >> 28)) * 0.25f;
    std::uint64_t gword = 0;
    std::uint32_t signs_u = 0;
    if ((lane & 7) == 0) {
      gword = quant_detail::ldg_table(&quant_detail::k_iq2xxs_grid[blk[2u + 8u * ib32 + l]]);
      signs_u = quant_detail::ldg_table(&quant_detail::k_ksigns_iq2xs[(aux32_1 >> (7u * l)) & 127u]);
    }
    const int src_lane = lane & ~7;
    const std::uint32_t lo = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(gword), src_lane);
    const std::uint32_t hi = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(gword >> 32), src_lane);
    const std::uint32_t signs = __shfl_sync(0xffffffffu, signs_u, src_lane);
    const std::uint32_t word32 = ((lane & 4) == 0) ? lo : hi;
    const std::uint8_t grid_val = static_cast<std::uint8_t>(word32 >> (8u * static_cast<std::uint32_t>(lane & 3)));
    const float sign = (signs & (1u << k)) ? -1.0f : 1.0f;
    return db * static_cast<float>(grid_val) * sign;
  }
};

// IQ2_XS (17): QK=256, 74 B
template <>
struct BlockDecoder<17u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 74;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int s,
                                                       int lane) {
    const std::uint32_t ib32 = static_cast<std::uint32_t>(s);
    const std::uint32_t l = static_cast<std::uint32_t>(lane >> 3);
    const std::uint32_t k = static_cast<std::uint32_t>(lane & 7);
    const std::uint8_t sc_byte = blk[66u + ib32];
    const float db = st.d * (0.5f + static_cast<float>((l < 2u) ? (sc_byte & 0x0Fu) : (sc_byte >> 4))) * 0.25f;
    std::uint64_t gword = 0;
    std::uint32_t signs_u = 0;
    if ((lane & 7) == 0) {
      const std::uint16_t q16 = quant_detail::u16_le(blk + 2u + 2u * (4u * ib32 + l));
      gword = quant_detail::ldg_table(&quant_detail::k_iq2xs_grid[q16 & 511u]);
      signs_u = quant_detail::ldg_table(&quant_detail::k_ksigns_iq2xs[q16 >> 9]);
    }
    const int src_lane = lane & ~7;
    const std::uint32_t lo = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(gword), src_lane);
    const std::uint32_t hi = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(gword >> 32), src_lane);
    const std::uint32_t signs = __shfl_sync(0xffffffffu, signs_u, src_lane);
    const std::uint32_t word32 = ((lane & 4) == 0) ? lo : hi;
    const std::uint8_t grid_val = static_cast<std::uint8_t>(word32 >> (8u * static_cast<std::uint32_t>(lane & 3)));
    const float sign = (signs & (1u << k)) ? -1.0f : 1.0f;
    return db * static_cast<float>(grid_val) * sign;
  }
};

// IQ2_S (22): QK=256, 82 B
template <>
struct BlockDecoder<22u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 82;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int s,
                                                       int lane) {
    const std::uint32_t ib32 = static_cast<std::uint32_t>(s);
    const std::uint32_t l = static_cast<std::uint32_t>(lane >> 3);
    const std::uint32_t k = static_cast<std::uint32_t>(lane & 7);
    const std::uint8_t sc_byte = blk[74u + ib32];
    const float db = st.d * (0.5f + static_cast<float>((l < 2u) ? (sc_byte & 0x0Fu) : (sc_byte >> 4))) * 0.25f;
    std::uint64_t gword = 0;
    if ((lane & 7) == 0) {
      const std::uint32_t g_idx = static_cast<std::uint32_t>(blk[2u + 4u * ib32 + l]) |
                                  ((static_cast<std::uint32_t>(blk[66u + ib32]) << (8u - 2u * l)) & 0x300u);
      gword = quant_detail::ldg_table(&quant_detail::k_iq2s_grid[g_idx]);
    }
    const int src_lane = lane & ~7;
    const std::uint32_t lo = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(gword), src_lane);
    const std::uint32_t hi = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(gword >> 32), src_lane);
    const std::uint32_t word32 = ((lane & 4) == 0) ? lo : hi;
    const std::uint8_t grid_val = static_cast<std::uint8_t>(word32 >> (8u * static_cast<std::uint32_t>(lane & 3)));
    const std::uint8_t sign_byte = blk[34u + 4u * ib32 + l];
    const float sign = (sign_byte & (1u << k)) ? -1.0f : 1.0f;
    return db * static_cast<float>(grid_val) * sign;
  }
};

// IQ3_XXS (18): QK=256, 98 B
template <>
struct BlockDecoder<18u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 98;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int s,
                                                       int lane) {
    const std::uint32_t ib32 = static_cast<std::uint32_t>(s);
    const std::uint32_t l = static_cast<std::uint32_t>(lane >> 3);
    const std::uint32_t k = static_cast<std::uint32_t>(lane & 7);
    const std::uint32_t aux32 = quant_detail::u32_le(blk + 66u + 4u * ib32);
    const float db = st.d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    std::uint32_t gw = 0;
    if ((lane & 3) == 0) {
      const std::uint8_t q_idx = blk[2u + 8u * ib32 + 2u * l + (k >> 2)];
      gw = quant_detail::ldg_table(&quant_detail::k_iq3xxs_grid[q_idx]);
    }
    const std::uint32_t word32 = __shfl_sync(0xffffffffu, gw, lane & ~3);
    const std::uint8_t grid_val = static_cast<std::uint8_t>(word32 >> (8u * (k & 3u)));
    const std::uint8_t signs = quant_detail::ldg_table(&quant_detail::k_ksigns_iq2xs[(aux32 >> (7u * l)) & 127u]);
    const float sign = (signs & (1u << k)) ? -1.0f : 1.0f;
    return db * static_cast<float>(grid_val) * sign;
  }
};

// IQ3_S (21): QK=256, 110 B
template <>
struct BlockDecoder<21u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 110;
  struct State {
    float d;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk))};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int s,
                                                       int lane) {
    const std::uint32_t ib32 = static_cast<std::uint32_t>(s);
    const std::uint32_t l = static_cast<std::uint32_t>(lane >> 3);
    const std::uint32_t k = static_cast<std::uint32_t>(lane & 7);
    const std::uint8_t sc_byte = blk[106u + (ib32 >> 1)];
    const std::uint32_t sc_nib = (ib32 & 1u) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
    const float db = st.d * static_cast<float>(1u + 2u * sc_nib);
    std::uint32_t gw = 0;
    if ((lane & 3) == 0) {
      const std::uint32_t q_lo = blk[2u + 8u * ib32 + 2u * l + (k >> 2)];
      const std::uint32_t q_hi = (static_cast<std::uint32_t>(blk[66u + ib32]) << (8u - 2u * l - (k >> 2))) & 256u;
      gw = quant_detail::ldg_table(&quant_detail::k_iq3s_grid[q_lo | q_hi]);
    }
    const std::uint32_t word32 = __shfl_sync(0xffffffffu, gw, lane & ~3);
    const std::uint8_t grid_val = static_cast<std::uint8_t>(word32 >> (8u * (k & 3u)));
    const std::uint8_t sign_byte = blk[74u + 4u * ib32 + l];
    const float sign = (sign_byte & (1u << k)) ? -1.0f : 1.0f;
    return db * static_cast<float>(grid_val) * sign;
  }
};

// IQ4_XS (23): QK=256, 136 B
template <>
struct BlockDecoder<23u> {
  static constexpr bool kIsGeneric = false;
  static constexpr std::uint32_t kBlkElems = 256;
  static constexpr std::uint32_t kBlkBytes = 136;
  struct State {
    float d;
    std::uint16_t sh;
  };
  static __device__ __forceinline__ State load_block(const std::uint8_t* blk) {
    return {quant_detail::fp16_to_f32(quant_detail::u16_le(blk)), quant_detail::u16_le(blk + 2u)};
  }
  static __device__ __forceinline__ float decode_sub32(const std::uint8_t* blk, const State& st, std::uint32_t, int s,
                                                       int lane) {
    const std::uint32_t ib = static_cast<std::uint32_t>(s);
    const int ls = static_cast<int>(((blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0Fu) |
                                    (((st.sh >> (2u * ib)) & 0x03u) << 4));
    const float dl = st.d * static_cast<float>(ls - 32);
    const std::uint8_t qbyte = blk[8u + 16u * ib + static_cast<std::uint32_t>(lane & 15)];
    const std::uint8_t qv = (lane < 16) ? (qbyte & 0x0Fu) : (qbyte >> 4);
    return dl * static_cast<float>(quant_detail::ldg_table(&quant_detail::k_kvalues_iq4nl[qv]));
  }
};

// Single-vector warp dot product using compile-time BlockDecoder<TypeId>.
template <std::uint32_t TypeId>
__device__ __forceinline__ float quant_row_dot_typed(const std::uint8_t* row_ptr, const float* x, int in_dim, int lane,
                                                     std::uint32_t runtime_type_id, std::uint32_t runtime_blk_elems,
                                                     std::uint32_t runtime_blk_bytes) {
  float acc = 0.0f;
  if constexpr (!BlockDecoder<TypeId>::kIsGeneric && BlockDecoder<TypeId>::kBlkElems == 1u) {
    for (int i = lane; i < in_dim; i += 32) {
      acc = fmaf(BlockDecoder<TypeId>::decode_elem(row_ptr, i), x[i], acc);
    }
  } else if constexpr (!BlockDecoder<TypeId>::kIsGeneric) {
    constexpr int kBlkElems = static_cast<int>(BlockDecoder<TypeId>::kBlkElems);
    constexpr int kBlkBytes = static_cast<int>(BlockDecoder<TypeId>::kBlkBytes);
    constexpr int kSubSteps = kBlkElems >> 5;
    const int n_blocks = in_dim / kBlkElems;
    for (int b = 0; b < n_blocks; ++b) {
      const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * kBlkBytes;
      const auto st = BlockDecoder<TypeId>::load_block(blk);
      #pragma unroll
      for (int s = 0; s < kSubSteps; ++s) {
        const float w = BlockDecoder<TypeId>::decode_sub32(blk, st, TypeId, s, lane);
        acc = fmaf(w, x[b * kBlkElems + s * 32 + lane], acc);
      }
    }
  } else {
    if (runtime_blk_elems <= 1u) {
      for (int i = lane; i < in_dim; i += 32) {
        const float w = quant_detail::decode_elem_f32(runtime_type_id,
                                                      row_ptr + static_cast<std::size_t>(i) * runtime_blk_bytes, 0u);
        acc = fmaf(w, x[i], acc);
      }
    } else {
      const int n_blocks = in_dim / static_cast<int>(runtime_blk_elems);
      const int sub_steps = static_cast<int>(runtime_blk_elems >> 5);
      for (int b = 0; b < n_blocks; ++b) {
        const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * runtime_blk_bytes;
        for (int s = 0; s < sub_steps; ++s) {
          const std::uint32_t elem_in_blk = static_cast<std::uint32_t>(s * 32 + lane);
          const float w = quant_detail::decode_elem_f32(runtime_type_id, blk, elem_in_blk);
          acc = fmaf(w, x[b * static_cast<int>(runtime_blk_elems) + static_cast<int>(elem_in_blk)], acc);
        }
      }
    }
  }
  return warp_reduce_sum_f32(acc);
}

// Dispatch macro across all 17 hot formats + generic fallback (255).
#define GLM5_DISPATCH_QUANT_TYPE(TYPE_ID, CALL) \
  do {                                          \
    switch (TYPE_ID) {                          \
      case 0u:  CALL(0u);  break;               \
      case 1u:  CALL(1u);  break;               \
      case 2u:  CALL(2u);  break;               \
      case 8u:  CALL(8u);  break;               \
      case 12u: CALL(12u); break;               \
      case 13u: CALL(13u); break;               \
      case 14u: CALL(14u); break;               \
      case 16u: CALL(16u); break;               \
      case 17u: CALL(17u); break;               \
      case 18u: CALL(18u); break;               \
      case 19u: CALL(19u); break;               \
      case 20u: CALL(20u); break;               \
      case 21u: CALL(21u); break;               \
      case 22u: CALL(22u); break;               \
      case 23u: CALL(23u); break;               \
      case 29u: CALL(29u); break;               \
      case 30u: CALL(30u); break;               \
      case 39u: CALL(39u); break;               \
      default:  CALL(255u); break;              \
    }                                           \
  } while (0)

// =============================================================================
// Dequantize rows (template-specialized, bit-exact)
// =============================================================================

template <std::uint32_t TypeId>
__global__ void dequant_blocks_typed_kernel(const std::uint8_t* __restrict__ src, float* __restrict__ dst,
                                            std::uint64_t n_blocks, std::uint32_t runtime_type_id,
                                            std::uint32_t runtime_blk_elems, std::uint32_t runtime_blk_bytes) {
  const std::uint64_t warp_id = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  if constexpr (!BlockDecoder<TypeId>::kIsGeneric && BlockDecoder<TypeId>::kBlkElems >= 32u) {
    constexpr std::uint32_t kBlkElems = BlockDecoder<TypeId>::kBlkElems;
    constexpr std::uint32_t kBlkBytes = BlockDecoder<TypeId>::kBlkBytes;
    constexpr int kSubSteps = static_cast<int>(kBlkElems >> 5);
    const std::uint8_t* blk = src + warp_id * kBlkBytes;
    const auto st = BlockDecoder<TypeId>::load_block(blk);
    float* out = dst + warp_id * kBlkElems;
    #pragma unroll
    for (int s = 0; s < kSubSteps; ++s) {
      out[s * 32 + lane] = BlockDecoder<TypeId>::decode_sub32(blk, st, TypeId, s, lane);
    }
  } else {
    const std::uint8_t* blk = src + warp_id * runtime_blk_bytes;
    float* out = dst + warp_id * runtime_blk_elems;
    const int sub_steps = static_cast<int>(runtime_blk_elems >> 5);
    for (int s = 0; s < sub_steps; ++s) {
      const std::uint32_t elem_idx = static_cast<std::uint32_t>(s * 32 + lane);
      out[elem_idx] = quant_detail::decode_elem_f32(runtime_type_id, blk, elem_idx);
    }
  }
}

template <std::uint32_t TypeId>
__global__ void dequant_elemwise_typed_kernel(const std::uint8_t* __restrict__ src, float* __restrict__ dst,
                                              std::uint64_t n_elems) {
  const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_elems) return;
  dst[idx] = BlockDecoder<TypeId>::decode_elem(src, idx);
}

__global__ void embed_hc_init_quant_kernel(std::uint32_t type_id, const std::uint8_t* __restrict__ emb,
                                           const std::int32_t* __restrict__ tokens, float* __restrict__ R_out,
                                           int T, int hc, int H, std::uint32_t blk_elems,
                                           std::uint32_t blk_bytes, std::size_t row_bytes) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * hc * H;
  if (idx >= total) return;
  const int e = idx % H;
  const int t = idx / (hc * H);
  const std::int32_t tok = tokens[t];
  const std::uint8_t* row = emb + static_cast<std::size_t>(tok) * row_bytes;
  const std::uint32_t b = static_cast<std::uint32_t>(e) / blk_elems;
  const std::uint32_t elem_in_blk = static_cast<std::uint32_t>(e) - b * blk_elems;
  R_out[idx] = quant_detail::decode_elem_f32(type_id, row + static_cast<std::size_t>(b) * blk_bytes, elem_in_blk);
}

// =============================================================================
// Shared-memory tiled quantized linear kernel (bitwise K-order invariant across TILE_T)
// Grid: (ceil(out_dim / 8), ceil(T / TILE_T)), Block: 256 (8 warps = 8 output rows sharing xs[TILE_T][32])
// =============================================================================

template <std::uint32_t TypeId, int kTileT>
__global__ void linear_quant_smem_tiled_kernel(const std::uint8_t* __restrict__ w_out_in,
                                               const float* __restrict__ x_t_in, float* __restrict__ y_t_out, int T,
                                               int out_dim, int in_dim, std::size_t row_bytes,
                                               std::uint32_t runtime_type_id, std::uint32_t runtime_blk_elems,
                                               std::uint32_t runtime_blk_bytes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
  const int t0 = static_cast<int>(blockIdx.y) * kTileT;
  const int t_cnt = min(kTileT, T - t0);
  const bool valid_row = (o < out_dim);
  const std::uint8_t* row_ptr = valid_row ? (w_out_in + static_cast<std::size_t>(o) * row_bytes) : nullptr;

  __shared__ float xs[kTileT][32];
  float acc[kTileT];
  #pragma unroll
  for (int m = 0; m < kTileT; ++m) acc[m] = 0.0f;

  auto load_xs = [&](int col_base) {
    #pragma unroll
    for (int m = warp_in_blk; m < kTileT; m += kWarpsPerBlock) {
      const int col = col_base + lane;
      xs[m][lane] = (m < t_cnt && col < in_dim)
                        ? x_t_in[static_cast<std::size_t>(t0 + m) * static_cast<std::size_t>(in_dim) + col]
                        : 0.0f;
    }
    __syncthreads();
  };

  if constexpr (!BlockDecoder<TypeId>::kIsGeneric && BlockDecoder<TypeId>::kBlkElems == 1u) {
    for (int col_base = 0; col_base < in_dim; col_base += 32) {
      load_xs(col_base);
      if (valid_row && col_base + lane < in_dim) {
        const float w = BlockDecoder<TypeId>::decode_elem(row_ptr, col_base + lane);
        #pragma unroll
        for (int m = 0; m < kTileT; ++m) acc[m] = fmaf(w, xs[m][lane], acc[m]);
      }
      __syncthreads();
    }
  } else if constexpr (!BlockDecoder<TypeId>::kIsGeneric) {
    constexpr int kBlkElems = static_cast<int>(BlockDecoder<TypeId>::kBlkElems);
    constexpr int kBlkBytes = static_cast<int>(BlockDecoder<TypeId>::kBlkBytes);
    constexpr int kSubSteps = kBlkElems >> 5;
    const int n_blocks = in_dim / kBlkElems;
    for (int b = 0; b < n_blocks; ++b) {
      const std::uint8_t* blk = valid_row ? (row_ptr + static_cast<std::size_t>(b) * kBlkBytes) : nullptr;
      typename BlockDecoder<TypeId>::State st{};
      if (valid_row) st = BlockDecoder<TypeId>::load_block(blk);
      #pragma unroll
      for (int s = 0; s < kSubSteps; ++s) {
        load_xs(b * kBlkElems + s * 32);
        if (valid_row) {
          const float w = BlockDecoder<TypeId>::decode_sub32(blk, st, TypeId, s, lane);
          #pragma unroll
          for (int m = 0; m < kTileT; ++m) acc[m] = fmaf(w, xs[m][lane], acc[m]);
        }
        __syncthreads();
      }
    }
  } else {
    if (runtime_blk_elems <= 1u) {
      for (int col_base = 0; col_base < in_dim; col_base += 32) {
        load_xs(col_base);
        if (valid_row && col_base + lane < in_dim) {
          const float w = quant_detail::decode_elem_f32(
              runtime_type_id, row_ptr + static_cast<std::size_t>(col_base + lane) * runtime_blk_bytes, 0u);
          #pragma unroll
          for (int m = 0; m < kTileT; ++m) acc[m] = fmaf(w, xs[m][lane], acc[m]);
        }
        __syncthreads();
      }
    } else {
      const int n_blocks = in_dim / static_cast<int>(runtime_blk_elems);
      const int sub_steps = static_cast<int>(runtime_blk_elems >> 5);
      for (int b = 0; b < n_blocks; ++b) {
        const std::uint8_t* blk = valid_row ? (row_ptr + static_cast<std::size_t>(b) * runtime_blk_bytes) : nullptr;
        for (int s = 0; s < sub_steps; ++s) {
          load_xs(b * static_cast<int>(runtime_blk_elems) + s * 32);
          if (valid_row) {
            const float w =
                quant_detail::decode_elem_f32(runtime_type_id, blk, static_cast<std::uint32_t>(s * 32 + lane));
            #pragma unroll
            for (int m = 0; m < kTileT; ++m) acc[m] = fmaf(w, xs[m][lane], acc[m]);
          }
          __syncthreads();
        }
      }
    }
  }

  if (valid_row) {
    #pragma unroll
    for (int m = 0; m < kTileT; ++m) {
      const float sum = warp_reduce_sum_f32(acc[m]);
      if (lane == 0 && m < t_cnt) {
        y_t_out[static_cast<std::size_t>(t0 + m) * static_cast<std::size_t>(out_dim) + o] = sum;
      }
    }
  }
}

// Zero-barrier T=1 decode linear kernel (x fits in L1 cache; identical K-order reduction to tiled prefill).
template <std::uint32_t TypeId>
__global__ void linear_quant_t1_kernel(const std::uint8_t* __restrict__ w_out_in,
                                       const float* __restrict__ x_in, float* __restrict__ y_out, int out_dim,
                                       int in_dim, std::size_t row_bytes, std::uint32_t runtime_type_id,
                                       std::uint32_t runtime_blk_elems, std::uint32_t runtime_blk_bytes) {
  const int warp_id = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= out_dim) return;
  const std::uint8_t* row_ptr = w_out_in + static_cast<std::size_t>(warp_id) * row_bytes;
  const float sum = quant_row_dot_typed<TypeId>(row_ptr, x_in, in_dim, lane, runtime_type_id, runtime_blk_elems,
                                               runtime_blk_bytes);
  if (lane == 0) y_out[warp_id] = sum;
}

// High-throughput T>=16 linear kernel: 2 output rows/warp (16 rows/block), kSmemK=128 transposed xs[128][20]
// with float4 LDS.128 (4x fewer barriers, 8:1 FFMA:LDS ratio, 2x fewer global X loads, bitwise K-order identical).
template <std::uint32_t TypeId>
__global__ void linear_quant_2row_tile16_kernel(const std::uint8_t* __restrict__ w_out_in,
                                                const float* __restrict__ x_t_in, float* __restrict__ y_t_out, int T,
                                                int out_dim, int in_dim, std::size_t row_bytes) {
  static_assert(!BlockDecoder<TypeId>::kIsGeneric, "2row kernel requires specialized BlockDecoder");
  constexpr int kTileT = 16;
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o0 = static_cast<int>(blockIdx.x) * (kWarpsPerBlock * 2) + warp_in_blk * 2;
  const int o1 = o0 + 1;
  const int t0 = static_cast<int>(blockIdx.y) * kTileT;
  const int t_cnt = min(kTileT, T - t0);
  const bool valid0 = (o0 < out_dim);
  const bool valid1 = (o1 < out_dim);
  const std::uint8_t* row0 = valid0 ? (w_out_in + static_cast<std::size_t>(o0) * row_bytes) : nullptr;
  const std::uint8_t* row1 = valid1 ? (w_out_in + static_cast<std::size_t>(o1) * row_bytes) : nullptr;

  alignas(16) __shared__ float xs[128][20];
  float acc0[kTileT];
  float acc1[kTileT];
  #pragma unroll
  for (int m = 0; m < kTileT; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

  auto load_xs128 = [&](int col_base) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int m = warp_in_blk + p * 8;
      const bool vm = (m < t_cnt);
      const float* xm = vm ? (x_t_in + static_cast<std::size_t>(t0 + m) * static_cast<std::size_t>(in_dim)) : nullptr;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int k = c * 32 + lane;
        const int col = col_base + k;
        xs[k][m] = (vm && col < in_dim) ? xm[col] : 0.0f;
      }
    }
    __syncthreads();
  };

  auto fma_step = [&](int k, float w0, float w1) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float4 xv = *reinterpret_cast<const float4*>(&xs[k][g * 4]);
      acc0[g * 4 + 0] = fmaf(w0, xv.x, acc0[g * 4 + 0]);
      acc0[g * 4 + 1] = fmaf(w0, xv.y, acc0[g * 4 + 1]);
      acc0[g * 4 + 2] = fmaf(w0, xv.z, acc0[g * 4 + 2]);
      acc0[g * 4 + 3] = fmaf(w0, xv.w, acc0[g * 4 + 3]);
      acc1[g * 4 + 0] = fmaf(w1, xv.x, acc1[g * 4 + 0]);
      acc1[g * 4 + 1] = fmaf(w1, xv.y, acc1[g * 4 + 1]);
      acc1[g * 4 + 2] = fmaf(w1, xv.z, acc1[g * 4 + 2]);
      acc1[g * 4 + 3] = fmaf(w1, xv.w, acc1[g * 4 + 3]);
    }
  };

  if constexpr (BlockDecoder<TypeId>::kBlkElems == 256u) {
    constexpr int kBlkBytes = static_cast<int>(BlockDecoder<TypeId>::kBlkBytes);
    const int n_blocks = in_dim / 256;
    for (int b = 0; b < n_blocks; ++b) {
      const std::uint8_t* blk0 = valid0 ? (row0 + static_cast<std::size_t>(b) * kBlkBytes) : nullptr;
      const std::uint8_t* blk1 = valid1 ? (row1 + static_cast<std::size_t>(b) * kBlkBytes) : nullptr;
      typename BlockDecoder<TypeId>::State st0{};
      typename BlockDecoder<TypeId>::State st1{};
      if (valid0) st0 = BlockDecoder<TypeId>::load_block(blk0);
      if (valid1) st1 = BlockDecoder<TypeId>::load_block(blk1);

      load_xs128(b * 256);
      if (valid0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float w0 = BlockDecoder<TypeId>::decode_sub32(blk0, st0, TypeId, s, lane);
          const float w1 = valid1 ? BlockDecoder<TypeId>::decode_sub32(blk1, st1, TypeId, s, lane) : 0.0f;
          fma_step(s * 32 + lane, w0, w1);
        }
      }
      __syncthreads();

      load_xs128(b * 256 + 128);
      if (valid0) {
        #pragma unroll
        for (int s = 4; s < 8; ++s) {
          const float w0 = BlockDecoder<TypeId>::decode_sub32(blk0, st0, TypeId, s, lane);
          const float w1 = valid1 ? BlockDecoder<TypeId>::decode_sub32(blk1, st1, TypeId, s, lane) : 0.0f;
          fma_step((s - 4) * 32 + lane, w0, w1);
        }
      }
      __syncthreads();
    }
  } else if constexpr (BlockDecoder<TypeId>::kBlkElems == 32u) {
    constexpr int kBlkBytes = static_cast<int>(BlockDecoder<TypeId>::kBlkBytes);
    for (int col_base = 0; col_base < in_dim; col_base += 128) {
      load_xs128(col_base);
      if (valid0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int col_s = col_base + s * 32;
          if (col_s < in_dim) {
            const int b = col_s >> 5;
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(b) * kBlkBytes;
            const auto st0 = BlockDecoder<TypeId>::load_block(blk0);
            const float w0 = BlockDecoder<TypeId>::decode_sub32(blk0, st0, TypeId, 0, lane);
            float w1 = 0.0f;
            if (valid1) {
              const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(b) * kBlkBytes;
              const auto st1 = BlockDecoder<TypeId>::load_block(blk1);
              w1 = BlockDecoder<TypeId>::decode_sub32(blk1, st1, TypeId, 0, lane);
            }
            fma_step(s * 32 + lane, w0, w1);
          }
        }
      }
      __syncthreads();
    }
  } else {
    for (int col_base = 0; col_base < in_dim; col_base += 128) {
      load_xs128(col_base);
      if (valid0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int col = col_base + s * 32 + lane;
          if (col < in_dim) {
            const float w0 = BlockDecoder<TypeId>::decode_elem(row0, col);
            const float w1 = valid1 ? BlockDecoder<TypeId>::decode_elem(row1, col) : 0.0f;
            fma_step(s * 32 + lane, w0, w1);
          }
        }
      }
      __syncthreads();
    }
  }

  if (valid0) {
    #pragma unroll
    for (int m = 0; m < kTileT; ++m) {
      const float sum0 = warp_reduce_sum_f32(acc0[m]);
      if (lane == 0 && m < t_cnt) {
        y_t_out[static_cast<std::size_t>(t0 + m) * static_cast<std::size_t>(out_dim) + o0] = sum0;
      }
    }
  }
  if (valid1) {
    #pragma unroll
    for (int m = 0; m < kTileT; ++m) {
      const float sum1 = warp_reduce_sum_f32(acc1[m]);
      if (lane == 0 && m < t_cnt) {
        y_t_out[static_cast<std::size_t>(t0 + m) * static_cast<std::size_t>(out_dim) + o1] = sum1;
      }
    }
  }
}

template <std::uint32_t TypeId>
void launch_linear_typed(const std::uint8_t* w, const float* x, float* y, int T, int out_dim, int in_dim,
                         std::size_t row_bytes, std::uint32_t runtime_type_id, std::uint32_t blk_elems,
                         std::uint32_t blk_bytes, cudaStream_t stream) {
  const unsigned gx = static_cast<unsigned>((out_dim + kWarpsPerBlock - 1) / kWarpsPerBlock);
  if (T == 1) {
    linear_quant_t1_kernel<TypeId><<<gx, kBlockSize, 0, stream>>>(
        w, x, y, out_dim, in_dim, row_bytes, runtime_type_id, blk_elems, blk_bytes);
  } else if (T <= 4) {
    linear_quant_smem_tiled_kernel<TypeId, 4><<<dim3(gx, static_cast<unsigned>((T + 3) / 4)), kBlockSize, 0, stream>>>(
        w, x, y, T, out_dim, in_dim, row_bytes, runtime_type_id, blk_elems, blk_bytes);
  } else if (T <= 8) {
    linear_quant_smem_tiled_kernel<TypeId, 8><<<dim3(gx, static_cast<unsigned>((T + 7) / 8)), kBlockSize, 0, stream>>>(
        w, x, y, T, out_dim, in_dim, row_bytes, runtime_type_id, blk_elems, blk_bytes);
  } else if constexpr (!BlockDecoder<TypeId>::kIsGeneric) {
    const unsigned gx2 = static_cast<unsigned>((out_dim + kWarpsPerBlock * 2 - 1) / (kWarpsPerBlock * 2));
    linear_quant_2row_tile16_kernel<TypeId>
        <<<dim3(gx2, static_cast<unsigned>((T + 15) / 16)), kBlockSize, 0, stream>>>(
            w, x, y, T, out_dim, in_dim, row_bytes);
  } else {
    linear_quant_smem_tiled_kernel<TypeId, 16>
        <<<dim3(gx, static_cast<unsigned>((T + 15) / 16)), kBlockSize, 0, stream>>>(
            w, x, y, T, out_dim, in_dim, row_bytes, runtime_type_id, blk_elems, blk_bytes);
  }
}

// =============================================================================
// Shared-memory tiled MLA Q absorption (bitwise T-invariant across TILE_T)
// Grid: (ceil(kv_lora / 8), nh, ceil(T / TILE_T)), Block: 256
// =============================================================================

template <std::uint32_t TypeId, int kTileT>
__global__ void mla_absorb_q_smem_tiled_kernel(const std::uint8_t* __restrict__ wk_b, const float* __restrict__ q,
                                               float* __restrict__ q_abs, int T, int nh, int kv_lora, int mla_k,
                                               std::size_t row_bytes, std::uint32_t runtime_type_id,
                                               std::uint32_t runtime_blk_elems, std::uint32_t runtime_blk_bytes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
  const int h = static_cast<int>(blockIdx.y);
  const int t0 = static_cast<int>(blockIdx.z) * kTileT;
  const int t_cnt = min(kTileT, T - t0);
  const bool valid_row = (r < kv_lora);
  const std::uint8_t* row_ptr =
      valid_row ? (wk_b + (static_cast<std::size_t>(h) * kv_lora + r) * row_bytes) : nullptr;

  __shared__ float qs[kTileT][32];
  float acc[kTileT];
  #pragma unroll
  for (int m = 0; m < kTileT; ++m) acc[m] = 0.0f;

  auto load_qs = [&](int col_base) {
    #pragma unroll
    for (int m = warp_in_blk; m < kTileT; m += kWarpsPerBlock) {
      const int col = col_base + lane;
      qs[m][lane] = (m < t_cnt && col < mla_k)
                        ? q[(static_cast<std::size_t>(t0 + m) * nh + h) * mla_k + col]
                        : 0.0f;
    }
    __syncthreads();
  };

  if constexpr (!BlockDecoder<TypeId>::kIsGeneric && BlockDecoder<TypeId>::kBlkElems == 1u) {
    for (int col_base = 0; col_base < mla_k; col_base += 32) {
      load_qs(col_base);
      if (valid_row && col_base + lane < mla_k) {
        const float w = BlockDecoder<TypeId>::decode_elem(row_ptr, col_base + lane);
        #pragma unroll
        for (int m = 0; m < kTileT; ++m) acc[m] = fmaf(w, qs[m][lane], acc[m]);
      }
      __syncthreads();
    }
  } else if constexpr (!BlockDecoder<TypeId>::kIsGeneric) {
    constexpr int kBlkElems = static_cast<int>(BlockDecoder<TypeId>::kBlkElems);
    constexpr int kBlkBytes = static_cast<int>(BlockDecoder<TypeId>::kBlkBytes);
    constexpr int kSubSteps = kBlkElems >> 5;
    const int n_blocks = mla_k / kBlkElems;
    for (int b = 0; b < n_blocks; ++b) {
      const std::uint8_t* blk = valid_row ? (row_ptr + static_cast<std::size_t>(b) * kBlkBytes) : nullptr;
      typename BlockDecoder<TypeId>::State st{};
      if (valid_row) st = BlockDecoder<TypeId>::load_block(blk);
      #pragma unroll
      for (int s = 0; s < kSubSteps; ++s) {
        load_qs(b * kBlkElems + s * 32);
        if (valid_row) {
          const float w = BlockDecoder<TypeId>::decode_sub32(blk, st, TypeId, s, lane);
          #pragma unroll
          for (int m = 0; m < kTileT; ++m) acc[m] = fmaf(w, qs[m][lane], acc[m]);
        }
        __syncthreads();
      }
    }
  } else {
    if (runtime_blk_elems <= 1u) {
      for (int col_base = 0; col_base < mla_k; col_base += 32) {
        load_qs(col_base);
        if (valid_row && col_base + lane < mla_k) {
          const float w = quant_detail::decode_elem_f32(
              runtime_type_id, row_ptr + static_cast<std::size_t>(col_base + lane) * runtime_blk_bytes, 0u);
          #pragma unroll
          for (int m = 0; m < kTileT; ++m) acc[m] = fmaf(w, qs[m][lane], acc[m]);
        }
        __syncthreads();
      }
    } else {
      const int n_blocks = mla_k / static_cast<int>(runtime_blk_elems);
      const int sub_steps = static_cast<int>(runtime_blk_elems >> 5);
      for (int b = 0; b < n_blocks; ++b) {
        const std::uint8_t* blk = valid_row ? (row_ptr + static_cast<std::size_t>(b) * runtime_blk_bytes) : nullptr;
        for (int s = 0; s < sub_steps; ++s) {
          load_qs(b * static_cast<int>(runtime_blk_elems) + s * 32);
          if (valid_row) {
            const float w =
                quant_detail::decode_elem_f32(runtime_type_id, blk, static_cast<std::uint32_t>(s * 32 + lane));
            #pragma unroll
            for (int m = 0; m < kTileT; ++m) acc[m] = fmaf(w, qs[m][lane], acc[m]);
          }
          __syncthreads();
        }
      }
    }
  }

  if (valid_row) {
    #pragma unroll
    for (int m = 0; m < kTileT; ++m) {
      const float sum = warp_reduce_sum_f32(acc[m]);
      if (lane == 0 && m < t_cnt) {
        q_abs[(static_cast<std::size_t>(t0 + m) * nh + h) * kv_lora + r] = sum;
      }
    }
  }
}

template <std::uint32_t TypeId>
void launch_mla_absorb_q_typed(const std::uint8_t* wk_b, const float* q, float* q_abs, int T, int nh, int kv_lora,
                               int mla_k, std::size_t row_bytes, std::uint32_t runtime_type_id,
                               std::uint32_t blk_elems, std::uint32_t blk_bytes, cudaStream_t stream) {
  const unsigned gx = static_cast<unsigned>((kv_lora + kWarpsPerBlock - 1) / kWarpsPerBlock);
  const unsigned gy = static_cast<unsigned>(nh);
  if (T == 1) {
    mla_absorb_q_smem_tiled_kernel<TypeId, 1><<<dim3(gx, gy, 1u), kBlockSize, 0, stream>>>(
        wk_b, q, q_abs, T, nh, kv_lora, mla_k, row_bytes, runtime_type_id, blk_elems, blk_bytes);
  } else if (T <= 8) {
    mla_absorb_q_smem_tiled_kernel<TypeId, 8><<<dim3(gx, gy, static_cast<unsigned>((T + 7) / 8)), kBlockSize, 0, stream>>>(
        wk_b, q, q_abs, T, nh, kv_lora, mla_k, row_bytes, runtime_type_id, blk_elems, blk_bytes);
  } else {
    mla_absorb_q_smem_tiled_kernel<TypeId, 16>
        <<<dim3(gx, gy, static_cast<unsigned>((T + 15) / 16)), kBlockSize, 0, stream>>>(
            wk_b, q, q_abs, T, nh, kv_lora, mla_k, row_bytes, runtime_type_id, blk_elems, blk_bytes);
  }
}

// =============================================================================
// Typed DSA Cache Append / Pool Keys / Shared-Memory Tiled FP32 Pool Scoring / FP32 Sparse MLA
// =============================================================================

__global__ void dsa_append_cache_typed_kernel(const float* __restrict__ kv_cmpr, const float* __restrict__ ik,
                                              const float* __restrict__ ig, void* __restrict__ c_kv_cache,
                                              void* __restrict__ ik_cache, void* __restrict__ ig_cache,
                                              Glm5DsaStorageFormat kv_fmt, Glm5DsaStorageFormat idx_fmt, int pos0,
                                              int T, int kv_lora, int idx_d) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int c_total = T * kv_lora;
  if (idx < c_total) {
    store_dsa_elem(c_kv_cache, static_cast<std::size_t>(pos0) * kv_lora + idx, kv_cmpr[idx], kv_fmt);
  }
  const int i_total = T * idx_d;
  if (idx < i_total) {
    const std::size_t dst_idx = static_cast<std::size_t>(pos0) * idx_d + idx;
    store_dsa_elem(ik_cache, dst_idx, ik[idx], idx_fmt);
    store_dsa_elem(ig_cache, dst_idx, ig[idx], idx_fmt);
  }
}

__global__ void dsa_pool_keys_typed_kernel(const void* __restrict__ ik_cache, const void* __restrict__ ig_cache,
                                           Glm5DsaStorageFormat idx_fmt, const float* __restrict__ ape,
                                           void* __restrict__ pooled_k_cache, int first_pool, int n_new_pools,
                                           int kpool, int idx_d) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = n_new_pools * idx_d;
  if (idx >= total) return;
  const int pool_rel = idx / idx_d;
  const int d = idx - pool_rel * idx_d;
  const int pool = first_pool + pool_rel;

  float logits[kMaxKpool];
  float max_v = -3.402823466e+38f;
  for (int m = 0; m < kpool; ++m) {
    const int tok = pool * kpool + m;
    const float g = load_dsa_elem(ig_cache, static_cast<std::size_t>(tok) * idx_d + d, idx_fmt);
    const float z = g + ape[static_cast<std::size_t>(m) * idx_d + d];
    logits[m] = z;
    if (z > max_v) max_v = z;
  }
  float sum_e = 0.0f;
  for (int m = 0; m < kpool; ++m) {
    logits[m] = expf(logits[m] - max_v);
    sum_e += logits[m];
  }
  const float inv_sum = 1.0f / sum_e;
  float avg = 0.0f;
  for (int m = 0; m < kpool; ++m) {
    const int tok = pool * kpool + m;
    const float k_val = load_dsa_elem(ik_cache, static_cast<std::size_t>(tok) * idx_d + d, idx_fmt);
    avg = fmaf(k_val, logits[m] * inv_sum, avg);
  }
  store_dsa_elem(pooled_k_cache, static_cast<std::size_t>(pool) * idx_d + d, avg, idx_fmt);
}

// Tiled FP32 DSA pool scoring: 8 tokens x 32 pools per 256-thread block, 32-wide D tiles in smem.
// Exact d=0..idx_d-1 and h=0..idx_h-1 order -> bitwise T-invariant.
__global__ void dsa_score_pools_typed_tiled_kernel(const float* __restrict__ iq,
                                                   const void* __restrict__ pooled_k_cache,
                                                   Glm5DsaStorageFormat idx_fmt, const float* __restrict__ weights,
                                                   float* __restrict__ scores, int T, int total_pools, int idx_h,
                                                   int idx_d) {
  constexpr int kTileT = 8;
  constexpr int kTileP = 32;
  constexpr int kTileD = 32;

  const int p0 = static_cast<int>(blockIdx.x) * kTileP;
  const int t0 = static_cast<int>(blockIdx.y) * kTileT;
  const int m = threadIdx.x >> 5;  // 0..7
  const int p = threadIdx.x & 31;  // 0..31

  __shared__ float s_pk[kTileP][kTileD + 1];
  __shared__ float s_iq[kTileT][kTileD + 1];

  float total_score = 0.0f;
  for (int h = 0; h < idx_h; ++h) {
    float dot = 0.0f;
    for (int d0 = 0; d0 < idx_d; d0 += kTileD) {
      const int d_cnt = min(kTileD, idx_d - d0);
      const int pk_elems = kTileP * d_cnt;
      for (int i = threadIdx.x; i < pk_elems; i += kBlockSize) {
        const int pp = i / d_cnt;
        const int dd = i - pp * d_cnt;
        const int gp = p0 + pp;
        s_pk[pp][dd] = (gp < total_pools)
                           ? load_dsa_elem(pooled_k_cache, static_cast<std::size_t>(gp) * idx_d + (d0 + dd), idx_fmt)
                           : 0.0f;
      }
      const int iq_elems = kTileT * d_cnt;
      if (threadIdx.x < iq_elems) {
        const int mm = threadIdx.x / d_cnt;
        const int dd = threadIdx.x - mm * d_cnt;
        const int tm = t0 + mm;
        s_iq[mm][dd] =
            (tm < T) ? iq[(static_cast<std::size_t>(tm) * idx_h + h) * idx_d + (d0 + dd)] : 0.0f;
      }
      __syncthreads();
      if (d_cnt == kTileD) {
        #pragma unroll
        for (int dd = 0; dd < kTileD; ++dd) {
          dot = fmaf(s_iq[m][dd], s_pk[p][dd], dot);
        }
      } else {
        for (int dd = 0; dd < d_cnt; ++dd) {
          dot = fmaf(s_iq[m][dd], s_pk[p][dd], dot);
        }
      }
      __syncthreads();
    }
    if (dot > 0.0f && (t0 + m) < T) {
      const float wm = weights[static_cast<std::size_t>(t0 + m) * idx_h + h];
      total_score = fmaf(dot, wm, total_score);
    }
  }

  const int gt = t0 + m;
  const int gp = p0 + p;
  if (gt < T && gp < total_pools) {
    scores[static_cast<std::size_t>(gt) * total_pools + gp] = total_score;
  }
}

template <std::uint32_t WvTypeId>
__global__ void mla_sparse_attn_quant_fast_kernel(const float* __restrict__ q_abs, const void* __restrict__ c_kv_cache,
                                                  Glm5DsaStorageFormat kv_fmt, const std::uint8_t* __restrict__ wv_b,
                                                  std::size_t wv_b_row_bytes, std::uint32_t wv_b_type,
                                                  std::uint32_t wv_blk_elems, std::uint32_t wv_blk_bytes,
                                                  const std::int32_t* __restrict__ cell_counts,
                                                  const std::int32_t* __restrict__ cell_indices,
                                                  float* __restrict__ attn_logits_scratch, float* __restrict__ kqv_out,
                                                  int T, int nh, int kv_lora, int mla_k, int mla_v, int max_cells) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= nh || t >= T) return;

  const int count = cell_counts[t];
  float* out_th = kqv_out + (static_cast<std::size_t>(t) * nh + h) * mla_v;
  if (count <= 0) {
    for (int v = threadIdx.x; v < mla_v; v += blockDim.x) out_th[v] = 0.0f;
    return;
  }

  extern __shared__ float smem[];
  float* qh_s = smem;
  float* ctx_s = smem + kv_lora;
  __shared__ float warp_max[kWarpsPerBlock];
  __shared__ float warp_sum[kWarpsPerBlock];
  __shared__ float s_max_l;
  __shared__ float s_inv_sum;

  const float* qh = q_abs + (static_cast<std::size_t>(t) * nh + h) * kv_lora;
  for (int r = threadIdx.x; r < kv_lora; r += blockDim.x) qh_s[r] = qh[r];
  __syncthreads();

  const std::int32_t* cells = cell_indices + static_cast<std::size_t>(t) * max_cells;
  float* logits = attn_logits_scratch + (static_cast<std::size_t>(t) * nh + h) * max_cells;
  const float kq_scale = rsqrtf(static_cast<float>(mla_k));

  float local_max = -3.402823466e+38f;
  for (int j = threadIdx.x; j < count; j += blockDim.x) {
    const std::size_t kv_base = static_cast<std::size_t>(cells[j]) * kv_lora;
    float dot = 0.0f;
    for (int r = 0; r < kv_lora; ++r) {
      dot = fmaf(qh_s[r], load_dsa_elem(c_kv_cache, kv_base + r, kv_fmt), dot);
    }
    const float sc = dot * kq_scale;
    logits[j] = sc;
    if (sc > local_max) local_max = sc;
  }

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  local_max = warp_reduce_max_f32(local_max);
  if (lane == 0) warp_max[warp_id] = local_max;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < kWarpsPerBlock) ? warp_max[lane] : -3.402823466e+38f;
    v = warp_reduce_max_f32(v);
    if (lane == 0) s_max_l = v;
  }
  __syncthreads();
  const float max_l = s_max_l;

  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < count; j += blockDim.x) {
    const float e = expf(logits[j] - max_l);
    logits[j] = e;
    local_sum += e;
  }
  local_sum = warp_reduce_sum_f32(local_sum);
  if (lane == 0) warp_sum[warp_id] = local_sum;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < kWarpsPerBlock) ? warp_sum[lane] : 0.0f;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) s_inv_sum = 1.0f / v;
  }
  __syncthreads();
  const float inv_sum = s_inv_sum;

  for (int r = threadIdx.x; r < kv_lora; r += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < count; ++j) {
      const float prob = logits[j] * inv_sum;
      const float kv_r = load_dsa_elem(c_kv_cache, static_cast<std::size_t>(cells[j]) * kv_lora + r, kv_fmt);
      acc = fmaf(prob, kv_r, acc);
    }
    ctx_s[r] = acc;
  }
  __syncthreads();

  for (int v = warp_id; v < mla_v; v += kWarpsPerBlock) {
    const std::uint8_t* wr = wv_b + (static_cast<std::size_t>(h) * mla_v + v) * wv_b_row_bytes;
    const float acc = quant_row_dot_typed<WvTypeId>(wr, ctx_s, kv_lora, lane, wv_b_type, wv_blk_elems, wv_blk_bytes);
    if (lane == 0) out_th[v] = acc;
  }
}

// =============================================================================
// Ungrouped MoE kernels (T == 1 decode & 3-tier ptrs path) — template-specialized, bitwise identical to grouped
// =============================================================================

template <std::uint32_t GateTypeId, std::uint32_t UpTypeId>
__global__ void moe_gate_up_swiglu_ptrs_fast_kernel(const float* __restrict__ x,
                                                    const void* const* __restrict__ gate_ptrs,
                                                    const void* const* __restrict__ up_ptrs, std::uint32_t gate_type,
                                                    std::uint32_t up_type, std::uint32_t g_blk_elems,
                                                    std::uint32_t g_blk_bytes, std::uint32_t u_blk_elems,
                                                    std::uint32_t u_blk_bytes, std::size_t gate_row_bytes,
                                                    std::size_t up_row_bytes, float* __restrict__ expert_hidden, int T,
                                                    int H, int k_used, int ff_exp, float limit) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = T * k_used * ff_exp;
  if (warp_id >= total_warps) return;
  const int f = warp_id % ff_exp;
  const int ti = warp_id / ff_exp;
  const int t = ti / k_used;
  const auto* gate_exp = static_cast<const std::uint8_t*>(gate_ptrs[ti]);
  const auto* up_exp = static_cast<const std::uint8_t*>(up_ptrs[ti]);
  const float* x_t = x + static_cast<std::size_t>(t) * H;
  const float ag = quant_row_dot_typed<GateTypeId>(gate_exp + static_cast<std::size_t>(f) * gate_row_bytes, x_t, H,
                                                   lane, gate_type, g_blk_elems, g_blk_bytes);
  const float au = quant_row_dot_typed<UpTypeId>(up_exp + static_cast<std::size_t>(f) * up_row_bytes, x_t, H, lane,
                                                 up_type, u_blk_elems, u_blk_bytes);
  if (lane == 0) {
    const float g = fminf(ag, limit);
    const float u = fminf(fmaxf(au, -limit), limit);
    expert_hidden[warp_id] = silu_f32(g) * u;
  }
}

template <std::uint32_t GateTypeId, std::uint32_t UpTypeId>
__global__ void moe_gate_up_swiglu_indexed_fast_kernel(const float* __restrict__ x,
                                                       const std::int32_t* __restrict__ topk_ids,
                                                       const void* const* __restrict__ layer_gate_ptrs,
                                                       const void* const* __restrict__ layer_up_ptrs,
                                                       std::uint32_t gate_type, std::uint32_t up_type,
                                                       std::uint32_t g_blk_elems, std::uint32_t g_blk_bytes,
                                                       std::uint32_t u_blk_elems, std::uint32_t u_blk_bytes,
                                                       std::size_t gate_row_bytes, std::size_t up_row_bytes,
                                                       float* __restrict__ expert_hidden, int T, int H, int k_used,
                                                       int ff_exp, float limit) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_warps = T * k_used * ff_exp;
  if (warp_id >= total_warps) return;
  const int f = warp_id % ff_exp;
  const int ti = warp_id / ff_exp;
  const int t = ti / k_used;
  const int e = topk_ids[ti];
  const auto* gate_exp = static_cast<const std::uint8_t*>(layer_gate_ptrs[e]);
  const auto* up_exp = static_cast<const std::uint8_t*>(layer_up_ptrs[e]);
  const float* x_t = x + static_cast<std::size_t>(t) * H;
  const float ag = quant_row_dot_typed<GateTypeId>(gate_exp + static_cast<std::size_t>(f) * gate_row_bytes, x_t, H,
                                                   lane, gate_type, g_blk_elems, g_blk_bytes);
  const float au = quant_row_dot_typed<UpTypeId>(up_exp + static_cast<std::size_t>(f) * up_row_bytes, x_t, H, lane,
                                                 up_type, u_blk_elems, u_blk_bytes);
  if (lane == 0) {
    const float g = fminf(ag, limit);
    const float u = fminf(fmaxf(au, -limit), limit);
    expert_hidden[warp_id] = silu_f32(g) * u;
  }
}

template <std::uint32_t DownTypeId>
__global__ void moe_down_accum_ptrs_fast_kernel(const float* __restrict__ expert_hidden,
                                                const float* __restrict__ topk_weights,
                                                const void* const* __restrict__ down_ptrs, std::uint32_t down_type,
                                                std::uint32_t d_blk_elems, std::uint32_t d_blk_bytes,
                                                std::size_t down_row_bytes, float* __restrict__ moe_out, int T, int H,
                                                int k_used, int ff_exp) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= T * H) return;
  const int t = warp_id / H;
  const int o = warp_id - t * H;

  float total = 0.0f;
  for (int i = 0; i < k_used; ++i) {
    const int ti = t * k_used + i;
    const auto* down_exp = static_cast<const std::uint8_t*>(down_ptrs[ti]);
    const float* eh = expert_hidden + static_cast<std::size_t>(ti) * ff_exp;
    const float ad = quant_row_dot_typed<DownTypeId>(down_exp + static_cast<std::size_t>(o) * down_row_bytes, eh,
                                                     ff_exp, lane, down_type, d_blk_elems, d_blk_bytes);
    if (lane == 0) total = fmaf(topk_weights[ti], ad, total);
  }
  if (lane == 0) moe_out[warp_id] = total;
}

template <std::uint32_t DownTypeId>
__global__ void moe_down_accum_indexed_fast_kernel(const float* __restrict__ expert_hidden,
                                                   const std::int32_t* __restrict__ topk_ids,
                                                   const float* __restrict__ topk_weights,
                                                   const void* const* __restrict__ layer_down_ptrs,
                                                   std::uint32_t down_type, std::uint32_t d_blk_elems,
                                                   std::uint32_t d_blk_bytes, std::size_t down_row_bytes,
                                                   float* __restrict__ moe_out, int T, int H, int k_used, int ff_exp) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= T * H) return;
  const int t = warp_id / H;
  const int o = warp_id - t * H;

  float total = 0.0f;
  for (int i = 0; i < k_used; ++i) {
    const int ti = t * k_used + i;
    const int e = topk_ids[ti];
    const auto* down_exp = static_cast<const std::uint8_t*>(layer_down_ptrs[e]);
    const float* eh = expert_hidden + static_cast<std::size_t>(ti) * ff_exp;
    const float ad = quant_row_dot_typed<DownTypeId>(down_exp + static_cast<std::size_t>(o) * down_row_bytes, eh,
                                                     ff_exp, lane, down_type, d_blk_elems, d_blk_bytes);
    if (lane == 0) total = fmaf(topk_weights[ti], ad, total);
  }
  if (lane == 0) moe_out[warp_id] = total;
}

// =============================================================================
// GPU-Resident Expert Grouping + Shared-Memory Tiled Grouped MoE (16x weight reuse, bitwise T-invariant)
// =============================================================================

__global__ void moe_group_tokens_kernel(const std::int32_t* __restrict__ topk_ids, int N, int k_used, int n_expert,
                                        int tile_t, std::int32_t* __restrict__ d_tiles,
                                        std::int32_t* __restrict__ d_total_tiles,
                                        std::int32_t* __restrict__ d_sorted_tok,
                                        std::int32_t* __restrict__ d_sorted_ti) {
  __shared__ std::int32_t s_counts[kGlm5MoeGroupMaxExperts];
  __shared__ std::int32_t s_offsets[kGlm5MoeGroupMaxExperts];
  __shared__ std::int32_t s_cursor[kGlm5MoeGroupMaxExperts];
  __shared__ std::int32_t s_tile_offsets[kGlm5MoeGroupMaxExperts];

  for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
    s_counts[e] = 0;
  }
  __syncthreads();

  for (int ti = threadIdx.x; ti < N; ti += blockDim.x) {
    const int e = topk_ids[ti];
    if (e >= 0 && e < n_expert) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int tok_off = 0;
    int tile_off = 0;
    for (int e = 0; e < n_expert; ++e) {
      const int c = s_counts[e];
      s_offsets[e] = tok_off;
      s_cursor[e] = tok_off;
      s_tile_offsets[e] = tile_off;
      tok_off += c;
      tile_off += (c + tile_t - 1) / tile_t;
    }
    d_total_tiles[0] = tile_off;
  }
  __syncthreads();

  for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
    const int c = s_counts[e];
    if (c <= 0) continue;
    const int base_tok = s_offsets[e];
    const int base_tile = s_tile_offsets[e];
    const int nt = (c + tile_t - 1) / tile_t;
    for (int k = 0; k < nt; ++k) {
      const int start = base_tok + k * tile_t;
      const int cnt = min(tile_t, c - k * tile_t);
      const int tidx = base_tile + k;
      d_tiles[tidx * 3 + 0] = e;
      d_tiles[tidx * 3 + 1] = start;
      d_tiles[tidx * 3 + 2] = cnt;
    }
  }

  for (int ti = threadIdx.x; ti < N; ti += blockDim.x) {
    const int e = topk_ids[ti];
    if (e >= 0 && e < n_expert) {
      const int pos = atomicAdd(&s_cursor[e], 1);
      d_sorted_tok[pos] = ti / k_used;
      d_sorted_ti[pos] = ti;
    }
  }
}

// Warp-pair fused grouped Gate+Up+SwiGLU (4 rows/block: even warps=gate, odd warps=up, sharing xs[128][20]).
// Halves register pressure vs dual-accumulator warp (96 -> ~54 regs, 2x occupancy), 4x fewer barriers, float4 LDS.128.
template <std::uint32_t TypeId, int kTileT>
__global__ void moe_gate_up_grouped_same_kernel(const float* __restrict__ x,
                                                const void* const* __restrict__ layer_gate_ptrs,
                                                const void* const* __restrict__ layer_up_ptrs,
                                                const std::int32_t* __restrict__ d_tiles,
                                                const std::int32_t* __restrict__ d_total_tiles,
                                                const std::int32_t* __restrict__ d_sorted_tok,
                                                const std::int32_t* __restrict__ d_sorted_ti,
                                                float* __restrict__ expert_hidden, int H, int ff_exp, float limit,
                                                std::size_t row_bytes, std::uint32_t runtime_type_id,
                                                std::uint32_t runtime_blk_elems, std::uint32_t runtime_blk_bytes) {
  static_assert(kTileT == 16, "moe_gate_up_grouped_same_kernel expects kTileT == 16");
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= d_total_tiles[0]) return;

  const int e = d_tiles[tile_idx * 3 + 0];
  const int start = d_tiles[tile_idx * 3 + 1];
  const int t_cnt = d_tiles[tile_idx * 3 + 2];

  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int pair = warp_in_blk >> 1;
  const int is_up = warp_in_blk & 1;
  const int f = static_cast<int>(blockIdx.x) * (kWarpsPerBlock / 2) + pair;
  const bool valid_row = (f < ff_exp);

  const auto* w_exp = static_cast<const std::uint8_t*>(is_up ? layer_up_ptrs[e] : layer_gate_ptrs[e]);
  const std::uint8_t* w_row = valid_row ? (w_exp + static_cast<std::size_t>(f) * row_bytes) : nullptr;

  __shared__ std::int32_t s_tok[kTileT];
  __shared__ std::int32_t s_ti[kTileT];
  alignas(16) __shared__ float xs[128][20];
  __shared__ float s_gate[kWarpsPerBlock / 2][kTileT];
  if (threadIdx.x < kTileT) {
    s_tok[threadIdx.x] = (threadIdx.x < t_cnt) ? d_sorted_tok[start + threadIdx.x] : 0;
    s_ti[threadIdx.x] = (threadIdx.x < t_cnt) ? d_sorted_ti[start + threadIdx.x] : 0;
  }
  __syncthreads();

  float acc[kTileT];
  #pragma unroll
  for (int m = 0; m < kTileT; ++m) acc[m] = 0.0f;

  auto load_xs128 = [&](int col_base) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int m = warp_in_blk + p * 8;
      const bool vm = (m < t_cnt);
      const float* xm = vm ? (x + static_cast<std::size_t>(s_tok[m]) * static_cast<std::size_t>(H)) : nullptr;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int k = c * 32 + lane;
        const int col = col_base + k;
        xs[k][m] = (vm && col < H) ? xm[col] : 0.0f;
      }
    }
    __syncthreads();
  };

  auto fma_step = [&](int k, float w) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float4 xv = *reinterpret_cast<const float4*>(&xs[k][g * 4]);
      acc[g * 4 + 0] = fmaf(w, xv.x, acc[g * 4 + 0]);
      acc[g * 4 + 1] = fmaf(w, xv.y, acc[g * 4 + 1]);
      acc[g * 4 + 2] = fmaf(w, xv.z, acc[g * 4 + 2]);
      acc[g * 4 + 3] = fmaf(w, xv.w, acc[g * 4 + 3]);
    }
  };

  if constexpr (!BlockDecoder<TypeId>::kIsGeneric && BlockDecoder<TypeId>::kBlkElems == 256u) {
    constexpr int kBlkBytes = static_cast<int>(BlockDecoder<TypeId>::kBlkBytes);
    const int n_blocks = H / 256;
    for (int b = 0; b < n_blocks; ++b) {
      const std::uint8_t* blk = valid_row ? (w_row + static_cast<std::size_t>(b) * kBlkBytes) : nullptr;
      typename BlockDecoder<TypeId>::State st{};
      if (valid_row) st = BlockDecoder<TypeId>::load_block(blk);

      load_xs128(b * 256);
      if (valid_row) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float w = BlockDecoder<TypeId>::decode_sub32(blk, st, TypeId, s, lane);
          fma_step(s * 32 + lane, w);
        }
      }
      __syncthreads();

      load_xs128(b * 256 + 128);
      if (valid_row) {
        #pragma unroll
        for (int s = 4; s < 8; ++s) {
          const float w = BlockDecoder<TypeId>::decode_sub32(blk, st, TypeId, s, lane);
          fma_step((s - 4) * 32 + lane, w);
        }
      }
      __syncthreads();
    }
  } else if constexpr (!BlockDecoder<TypeId>::kIsGeneric && BlockDecoder<TypeId>::kBlkElems == 32u) {
    constexpr int kBlkBytes = static_cast<int>(BlockDecoder<TypeId>::kBlkBytes);
    for (int col_base = 0; col_base < H; col_base += 128) {
      load_xs128(col_base);
      if (valid_row) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int col_s = col_base + s * 32;
          if (col_s < H) {
            const std::uint8_t* blk = w_row + static_cast<std::size_t>(col_s >> 5) * kBlkBytes;
            const auto st = BlockDecoder<TypeId>::load_block(blk);
            const float w = BlockDecoder<TypeId>::decode_sub32(blk, st, TypeId, 0, lane);
            fma_step(s * 32 + lane, w);
          }
        }
      }
      __syncthreads();
    }
  } else if constexpr (!BlockDecoder<TypeId>::kIsGeneric && BlockDecoder<TypeId>::kBlkElems == 1u) {
    for (int col_base = 0; col_base < H; col_base += 128) {
      load_xs128(col_base);
      if (valid_row) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int col = col_base + s * 32 + lane;
          if (col < H) {
            const float w = BlockDecoder<TypeId>::decode_elem(w_row, col);
            fma_step(s * 32 + lane, w);
          }
        }
      }
      __syncthreads();
    }
  } else {
    for (int col_base = 0; col_base < H; col_base += 128) {
      load_xs128(col_base);
      if (valid_row) {
        for (int s = 0; s < 4; ++s) {
          const int col = col_base + s * 32 + lane;
          if (col < H) {
            const std::uint32_t b = (runtime_blk_elems <= 1u)
                                        ? static_cast<std::uint32_t>(col)
                                        : (static_cast<std::uint32_t>(col) / runtime_blk_elems);
            const std::uint32_t eb = (runtime_blk_elems <= 1u) ? 0u : (static_cast<std::uint32_t>(col) - b * runtime_blk_elems);
            const float w = quant_detail::decode_elem_f32(
                runtime_type_id, w_row + static_cast<std::size_t>(b) * runtime_blk_bytes, eb);
            fma_step(s * 32 + lane, w);
          }
        }
      }
      __syncthreads();
    }
  }

  if (valid_row && !is_up) {
    #pragma unroll
    for (int m = 0; m < kTileT; ++m) {
      const float sum = warp_reduce_sum_f32(acc[m]);
      if (lane == 0) s_gate[pair][m] = sum;
    }
  }
  __syncthreads();
  if (valid_row && is_up) {
    #pragma unroll
    for (int m = 0; m < kTileT; ++m) {
      const float au = warp_reduce_sum_f32(acc[m]);
      if (lane == 0 && m < t_cnt) {
        const float g = fminf(s_gate[pair][m], limit);
        const float u = fminf(fmaxf(au, -limit), limit);
        expert_hidden[static_cast<std::size_t>(s_ti[m]) * ff_exp + f] = silu_f32(g) * u;
      }
    }
  }
}

// Grouped MoE Down projection: 2 output rows/warp (16 rows/block), kSmemK=128 transposed ehs[128][20]
// with float4 LDS.128 (4x fewer barriers, 8:1 FFMA:LDS ratio, 2x fewer global expert_hidden loads).
template <std::uint32_t TypeId, int kTileT>
__global__ void moe_down_grouped_kernel(const float* __restrict__ expert_hidden,
                                        const void* const* __restrict__ layer_down_ptrs,
                                        const std::int32_t* __restrict__ d_tiles,
                                        const std::int32_t* __restrict__ d_total_tiles,
                                        const std::int32_t* __restrict__ d_sorted_ti,
                                        float* __restrict__ d_down_slots, int H, int ff_exp, std::size_t row_bytes,
                                        std::uint32_t runtime_type_id, std::uint32_t runtime_blk_elems,
                                        std::uint32_t runtime_blk_bytes) {
  static_assert(kTileT == 16, "moe_down_grouped_kernel expects kTileT == 16");
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= d_total_tiles[0]) return;

  const int e = d_tiles[tile_idx * 3 + 0];
  const int start = d_tiles[tile_idx * 3 + 1];
  const int t_cnt = d_tiles[tile_idx * 3 + 2];

  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o0 = static_cast<int>(blockIdx.x) * (kWarpsPerBlock * 2) + warp_in_blk * 2;
  const int o1 = o0 + 1;
  const bool valid0 = (o0 < H);
  const bool valid1 = (o1 < H);

  const auto* down_exp = static_cast<const std::uint8_t*>(layer_down_ptrs[e]);
  const std::uint8_t* row0 = valid0 ? (down_exp + static_cast<std::size_t>(o0) * row_bytes) : nullptr;
  const std::uint8_t* row1 = valid1 ? (down_exp + static_cast<std::size_t>(o1) * row_bytes) : nullptr;

  __shared__ std::int32_t s_ti[kTileT];
  alignas(16) __shared__ float ehs[128][20];
  if (threadIdx.x < kTileT) {
    s_ti[threadIdx.x] = (threadIdx.x < t_cnt) ? d_sorted_ti[start + threadIdx.x] : 0;
  }
  __syncthreads();

  float acc0[kTileT];
  float acc1[kTileT];
  #pragma unroll
  for (int m = 0; m < kTileT; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

  auto load_ehs128 = [&](int col_base) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int m = warp_in_blk + p * 8;
      const bool vm = (m < t_cnt);
      const float* ehm = vm ? (expert_hidden + static_cast<std::size_t>(s_ti[m]) * static_cast<std::size_t>(ff_exp)) : nullptr;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int k = c * 32 + lane;
        const int col = col_base + k;
        ehs[k][m] = (vm && col < ff_exp) ? ehm[col] : 0.0f;
      }
    }
    __syncthreads();
  };

  auto fma_step = [&](int k, float w0, float w1) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float4 xv = *reinterpret_cast<const float4*>(&ehs[k][g * 4]);
      acc0[g * 4 + 0] = fmaf(w0, xv.x, acc0[g * 4 + 0]);
      acc0[g * 4 + 1] = fmaf(w0, xv.y, acc0[g * 4 + 1]);
      acc0[g * 4 + 2] = fmaf(w0, xv.z, acc0[g * 4 + 2]);
      acc0[g * 4 + 3] = fmaf(w0, xv.w, acc0[g * 4 + 3]);
      acc1[g * 4 + 0] = fmaf(w1, xv.x, acc1[g * 4 + 0]);
      acc1[g * 4 + 1] = fmaf(w1, xv.y, acc1[g * 4 + 1]);
      acc1[g * 4 + 2] = fmaf(w1, xv.z, acc1[g * 4 + 2]);
      acc1[g * 4 + 3] = fmaf(w1, xv.w, acc1[g * 4 + 3]);
    }
  };

  if constexpr (!BlockDecoder<TypeId>::kIsGeneric && BlockDecoder<TypeId>::kBlkElems == 256u) {
    constexpr int kBlkBytes = static_cast<int>(BlockDecoder<TypeId>::kBlkBytes);
    const int n_blocks = ff_exp / 256;
    for (int b = 0; b < n_blocks; ++b) {
      const std::uint8_t* blk0 = valid0 ? (row0 + static_cast<std::size_t>(b) * kBlkBytes) : nullptr;
      const std::uint8_t* blk1 = valid1 ? (row1 + static_cast<std::size_t>(b) * kBlkBytes) : nullptr;
      typename BlockDecoder<TypeId>::State st0{};
      typename BlockDecoder<TypeId>::State st1{};
      if (valid0) st0 = BlockDecoder<TypeId>::load_block(blk0);
      if (valid1) st1 = BlockDecoder<TypeId>::load_block(blk1);

      load_ehs128(b * 256);
      if (valid0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float w0 = BlockDecoder<TypeId>::decode_sub32(blk0, st0, TypeId, s, lane);
          const float w1 = valid1 ? BlockDecoder<TypeId>::decode_sub32(blk1, st1, TypeId, s, lane) : 0.0f;
          fma_step(s * 32 + lane, w0, w1);
        }
      }
      __syncthreads();

      load_ehs128(b * 256 + 128);
      if (valid0) {
        #pragma unroll
        for (int s = 4; s < 8; ++s) {
          const float w0 = BlockDecoder<TypeId>::decode_sub32(blk0, st0, TypeId, s, lane);
          const float w1 = valid1 ? BlockDecoder<TypeId>::decode_sub32(blk1, st1, TypeId, s, lane) : 0.0f;
          fma_step((s - 4) * 32 + lane, w0, w1);
        }
      }
      __syncthreads();
    }
  } else if constexpr (!BlockDecoder<TypeId>::kIsGeneric && BlockDecoder<TypeId>::kBlkElems == 32u) {
    constexpr int kBlkBytes = static_cast<int>(BlockDecoder<TypeId>::kBlkBytes);
    for (int col_base = 0; col_base < ff_exp; col_base += 128) {
      load_ehs128(col_base);
      if (valid0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int col_s = col_base + s * 32;
          if (col_s < ff_exp) {
            const int b = col_s >> 5;
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(b) * kBlkBytes;
            const auto st0 = BlockDecoder<TypeId>::load_block(blk0);
            const float w0 = BlockDecoder<TypeId>::decode_sub32(blk0, st0, TypeId, 0, lane);
            float w1 = 0.0f;
            if (valid1) {
              const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(b) * kBlkBytes;
              const auto st1 = BlockDecoder<TypeId>::load_block(blk1);
              w1 = BlockDecoder<TypeId>::decode_sub32(blk1, st1, TypeId, 0, lane);
            }
            fma_step(s * 32 + lane, w0, w1);
          }
        }
      }
      __syncthreads();
    }
  } else if constexpr (!BlockDecoder<TypeId>::kIsGeneric && BlockDecoder<TypeId>::kBlkElems == 1u) {
    for (int col_base = 0; col_base < ff_exp; col_base += 128) {
      load_ehs128(col_base);
      if (valid0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int col = col_base + s * 32 + lane;
          if (col < ff_exp) {
            const float w0 = BlockDecoder<TypeId>::decode_elem(row0, col);
            const float w1 = valid1 ? BlockDecoder<TypeId>::decode_elem(row1, col) : 0.0f;
            fma_step(s * 32 + lane, w0, w1);
          }
        }
      }
      __syncthreads();
    }
  } else {
    for (int col_base = 0; col_base < ff_exp; col_base += 128) {
      load_ehs128(col_base);
      if (valid0) {
        for (int s = 0; s < 4; ++s) {
          const int col = col_base + s * 32 + lane;
          if (col < ff_exp) {
            const std::uint32_t b = (runtime_blk_elems <= 1u)
                                        ? static_cast<std::uint32_t>(col)
                                        : (static_cast<std::uint32_t>(col) / runtime_blk_elems);
            const std::uint32_t eb = (runtime_blk_elems <= 1u) ? 0u : (static_cast<std::uint32_t>(col) - b * runtime_blk_elems);
            const float w0 = quant_detail::decode_elem_f32(
                runtime_type_id, row0 + static_cast<std::size_t>(b) * runtime_blk_bytes, eb);
            const float w1 = valid1 ? quant_detail::decode_elem_f32(
                runtime_type_id, row1 + static_cast<std::size_t>(b) * runtime_blk_bytes, eb) : 0.0f;
            fma_step(s * 32 + lane, w0, w1);
          }
        }
      }
      __syncthreads();
    }
  }

  if (valid0) {
    #pragma unroll
    for (int m = 0; m < kTileT; ++m) {
      const float sum0 = warp_reduce_sum_f32(acc0[m]);
      if (lane == 0 && m < t_cnt) {
        d_down_slots[static_cast<std::size_t>(s_ti[m]) * H + o0] = sum0;
      }
    }
  }
  if (valid1) {
    #pragma unroll
    for (int m = 0; m < kTileT; ++m) {
      const float sum1 = warp_reduce_sum_f32(acc1[m]);
      if (lane == 0 && m < t_cnt) {
        d_down_slots[static_cast<std::size_t>(s_ti[m]) * H + o1] = sum1;
      }
    }
  }
}

// Deterministic k=0..k_used-1 reduction of grouped MoE down slots -> bitwise identical to indexed/ptrs accum.
__global__ void moe_reduce_topk_kernel(const float* __restrict__ d_down_slots,
                                       const float* __restrict__ topk_weights, float* __restrict__ moe_out, int T,
                                       int H, int k_used) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * H;
  if (idx >= total) return;
  const int t = idx / H;
  const int o = idx - t * H;
  float total_v = 0.0f;
  const int base_ti = t * k_used;
  for (int i = 0; i < k_used; ++i) {
    const int ti = base_ti + i;
    total_v = fmaf(topk_weights[ti], d_down_slots[static_cast<std::size_t>(ti) * H + o], total_v);
  }
  moe_out[idx] = total_v;
}

std::size_t require_row_bytes(const char* op, std::uint32_t type_id, int in_dim) {
  require_supported_type(op, type_id);
  const std::uint32_t blk_elems = glm5_ggml_block_elems(type_id);
  const std::uint32_t blk_bytes = glm5_ggml_block_bytes(type_id);
  if (in_dim <= 0 || (static_cast<std::uint32_t>(in_dim) % blk_elems) != 0u) {
    throw std::invalid_argument(std::string(op) + ": inner dim not aligned to GGML block size");
  }
  return (static_cast<std::size_t>(in_dim) / blk_elems) * blk_bytes;
}

}  // namespace

void glm5_cuda_dequant_rows(std::uint32_t ggml_type_id, const void* src_quant, float* dst_f32,
                            std::uint64_t n_elems, cudaStream_t stream) {
  require_supported_type("glm5_cuda_dequant_rows", ggml_type_id);
  if (n_elems == 0) return;
  const std::uint32_t blk_elems = glm5_ggml_block_elems(ggml_type_id);
  const std::uint32_t blk_bytes = glm5_ggml_block_bytes(ggml_type_id);
  if ((n_elems % blk_elems) != 0u) {
    throw std::invalid_argument("glm5_cuda_dequant_rows: n_elems not divisible by block_elems");
  }
  const auto* src = static_cast<const std::uint8_t*>(src_quant);
  if (blk_elems == 1u) {
    const unsigned grid = static_cast<unsigned>((n_elems + kBlockSize - 1) / kBlockSize);
    if (ggml_type_id == 0u) {
      dequant_elemwise_typed_kernel<0u><<<grid, kBlockSize, 0, stream>>>(src, dst_f32, n_elems);
    } else if (ggml_type_id == 1u) {
      dequant_elemwise_typed_kernel<1u><<<grid, kBlockSize, 0, stream>>>(src, dst_f32, n_elems);
    } else {
      dequant_elemwise_typed_kernel<30u><<<grid, kBlockSize, 0, stream>>>(src, dst_f32, n_elems);
    }
  } else {
    const std::uint64_t n_blocks = n_elems / blk_elems;
    const unsigned grid = static_cast<unsigned>((n_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock);
#define LAUNCH_DEQ(TID)                                                                                           \
  dequant_blocks_typed_kernel<TID><<<grid, kBlockSize, 0, stream>>>(src, dst_f32, n_blocks, ggml_type_id,         \
                                                                    blk_elems, blk_bytes)
    GLM5_DISPATCH_QUANT_TYPE(ggml_type_id, LAUNCH_DEQ);
#undef LAUNCH_DEQ
  }
  check_cuda_launch("glm5_cuda_dequant_rows");
}

void glm5_cuda_embed_hc_init_quant(std::uint32_t ggml_type_id, const void* emb_quant,
                                   const std::int32_t* tokens_dev, float* R_out, int T, int hc, int H,
                                   cudaStream_t stream) {
  require_positive("glm5_cuda_embed_hc_init_quant", "T", T);
  require_positive("glm5_cuda_embed_hc_init_quant", "hc", hc);
  const std::size_t row_bytes = require_row_bytes("glm5_cuda_embed_hc_init_quant", ggml_type_id, H);
  const std::uint32_t blk_elems = glm5_ggml_block_elems(ggml_type_id);
  const std::uint32_t blk_bytes = glm5_ggml_block_bytes(ggml_type_id);
  const int total = T * hc * H;
  embed_hc_init_quant_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      ggml_type_id, static_cast<const std::uint8_t*>(emb_quant), tokens_dev, R_out, T, hc, H, blk_elems, blk_bytes,
      row_bytes);
  check_cuda_launch("glm5_cuda_embed_hc_init_quant");
}

void glm5_cuda_linear_quant(std::uint32_t ggml_type_id, const void* w_out_in_quant, const float* x_t_in,
                            float* y_t_out, int T, int out_dim, int in_dim, cudaStream_t stream) {
  if (ggml_type_id == 0u) {
    glm5_cuda_linear_f32(static_cast<const float*>(w_out_in_quant), x_t_in, y_t_out, T, out_dim, in_dim, stream);
    return;
  }
  if (ggml_type_id == kGlm5TypeModelOptNvfp4) {
    glm5_cuda_linear_nvfp4_direct(w_out_in_quant, x_t_in, y_t_out, T, out_dim, in_dim, stream);
    return;
  }
  require_positive("glm5_cuda_linear_quant", "T", T);
  require_positive("glm5_cuda_linear_quant", "out_dim", out_dim);
  const std::size_t row_bytes = require_row_bytes("glm5_cuda_linear_quant", ggml_type_id, in_dim);
  const std::uint32_t blk_elems = glm5_ggml_block_elems(ggml_type_id);
  const std::uint32_t blk_bytes = glm5_ggml_block_bytes(ggml_type_id);
  const auto* w = static_cast<const std::uint8_t*>(w_out_in_quant);
#define LAUNCH_LIN(TID)                                                                                           \
  launch_linear_typed<TID>(w, x_t_in, y_t_out, T, out_dim, in_dim, row_bytes, ggml_type_id, blk_elems, blk_bytes, \
                           stream)
  GLM5_DISPATCH_QUANT_TYPE(ggml_type_id, LAUNCH_LIN);
#undef LAUNCH_LIN
  check_cuda_launch("glm5_cuda_linear_quant");
}

void glm5_cuda_mla_absorb_q_quant(std::uint32_t wk_b_type, const void* wk_b_quant, const float* q, float* q_abs,
                                  int T, int nh, int kv_lora, int mla_k, cudaStream_t stream) {
  require_positive("glm5_cuda_mla_absorb_q_quant", "T", T);
  require_positive("glm5_cuda_mla_absorb_q_quant", "nh", nh);
  require_positive("glm5_cuda_mla_absorb_q_quant", "kv_lora", kv_lora);
  const std::size_t row_bytes = require_row_bytes("glm5_cuda_mla_absorb_q_quant", wk_b_type, mla_k);
  const std::uint32_t blk_elems = glm5_ggml_block_elems(wk_b_type);
  const std::uint32_t blk_bytes = glm5_ggml_block_bytes(wk_b_type);
  const auto* w = static_cast<const std::uint8_t*>(wk_b_quant);
#define LAUNCH_ABSORB(TID)                                                                                         \
  launch_mla_absorb_q_typed<TID>(w, q, q_abs, T, nh, kv_lora, mla_k, row_bytes, wk_b_type, blk_elems, blk_bytes,   \
                                 stream)
  GLM5_DISPATCH_QUANT_TYPE(wk_b_type, LAUNCH_ABSORB);
#undef LAUNCH_ABSORB
  check_cuda_launch("glm5_cuda_mla_absorb_q_quant");
}

void glm5_cuda_dsa_append_cache_typed(const float* kv_cmpr, const float* ik, const float* ig,
                                      void* c_kv_cache, void* ik_cache, void* ig_cache,
                                      Glm5DsaStorageFormat kv_fmt, Glm5DsaStorageFormat idx_fmt,
                                      int pos0, int T, int kv_lora, int idx_d, cudaStream_t stream) {
  if (pos0 < 0) throw std::invalid_argument("glm5_cuda_dsa_append_cache_typed: pos0 < 0");
  require_positive("glm5_cuda_dsa_append_cache_typed", "T", T);
  require_positive("glm5_cuda_dsa_append_cache_typed", "kv_lora", kv_lora);
  require_positive("glm5_cuda_dsa_append_cache_typed", "idx_d", idx_d);
  if (glm5_dsa_storage_elem_bytes(kv_fmt) == 0 || glm5_dsa_storage_elem_bytes(idx_fmt) == 0) {
    throw std::invalid_argument("glm5_cuda_dsa_append_cache_typed: invalid storage format");
  }
  const int total = T * std::max(kv_lora, idx_d);
  dsa_append_cache_typed_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      kv_cmpr, ik, ig, c_kv_cache, ik_cache, ig_cache, kv_fmt, idx_fmt, pos0, T, kv_lora, idx_d);
  check_cuda_launch("glm5_cuda_dsa_append_cache_typed");
}

void glm5_cuda_dsa_pool_keys_typed(const void* ik_cache, const void* ig_cache, Glm5DsaStorageFormat idx_fmt,
                                   const float* ape, void* pooled_k_cache, int first_pool, int n_new_pools,
                                   int kpool, int idx_d, cudaStream_t stream) {
  if (n_new_pools <= 0) return;
  if (first_pool < 0) throw std::invalid_argument("glm5_cuda_dsa_pool_keys_typed: first_pool < 0");
  if (kpool <= 0 || kpool > kMaxKpool) {
    throw std::invalid_argument("glm5_cuda_dsa_pool_keys_typed: kpool out of range");
  }
  require_positive("glm5_cuda_dsa_pool_keys_typed", "idx_d", idx_d);
  const int total = n_new_pools * idx_d;
  dsa_pool_keys_typed_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      ik_cache, ig_cache, idx_fmt, ape, pooled_k_cache, first_pool, n_new_pools, kpool, idx_d);
  check_cuda_launch("glm5_cuda_dsa_pool_keys_typed");
}

void glm5_cuda_dsa_score_pools_typed(const float* iq, const void* pooled_k_cache, Glm5DsaStorageFormat idx_fmt,
                                     const float* weights, float* scores, int T, int total_pools, int idx_h,
                                     int idx_d, cudaStream_t stream) {
  if (total_pools <= 0) return;
  require_positive("glm5_cuda_dsa_score_pools_typed", "T", T);
  require_positive("glm5_cuda_dsa_score_pools_typed", "idx_h", idx_h);
  require_positive("glm5_cuda_dsa_score_pools_typed", "idx_d", idx_d);
  const dim3 grid(static_cast<unsigned>((total_pools + 31) / 32), static_cast<unsigned>((T + 7) / 8));
  dsa_score_pools_typed_tiled_kernel<<<grid, kBlockSize, 0, stream>>>(
      iq, pooled_k_cache, idx_fmt, weights, scores, T, total_pools, idx_h, idx_d);
  check_cuda_launch("glm5_cuda_dsa_score_pools_typed");
}

void glm5_cuda_mla_sparse_attn_quant(const float* q_abs, const void* c_kv_cache, Glm5DsaStorageFormat kv_fmt,
                                     std::uint32_t wv_b_type, const void* wv_b_quant,
                                     const std::int32_t* cell_counts, const std::int32_t* cell_indices,
                                     float* attn_logits_scratch, float* kqv_out, int T, int nh, int kv_lora,
                                     int mla_k, int mla_v, int max_cells, cudaStream_t stream) {
  require_positive("glm5_cuda_mla_sparse_attn_quant", "T", T);
  require_positive("glm5_cuda_mla_sparse_attn_quant", "nh", nh);
  require_positive("glm5_cuda_mla_sparse_attn_quant", "mla_k", mla_k);
  require_positive("glm5_cuda_mla_sparse_attn_quant", "mla_v", mla_v);
  require_positive("glm5_cuda_mla_sparse_attn_quant", "max_cells", max_cells);
  const std::size_t wv_b_row_bytes = require_row_bytes("glm5_cuda_mla_sparse_attn_quant", wv_b_type, kv_lora);
  const std::uint32_t wv_blk_elems = glm5_ggml_block_elems(wv_b_type);
  const std::uint32_t wv_blk_bytes = glm5_ggml_block_bytes(wv_b_type);
  const dim3 grid(static_cast<unsigned>(nh), static_cast<unsigned>(T));
  const std::size_t smem_bytes = static_cast<std::size_t>(2 * kv_lora) * sizeof(float);
  const auto* w = static_cast<const std::uint8_t*>(wv_b_quant);
#define LAUNCH_MLA(TID)                                                                                           \
  mla_sparse_attn_quant_fast_kernel<TID><<<grid, kBlockSize, smem_bytes, stream>>>(                               \
      q_abs, c_kv_cache, kv_fmt, w, wv_b_row_bytes, wv_b_type, wv_blk_elems, wv_blk_bytes, cell_counts,           \
      cell_indices, attn_logits_scratch, kqv_out, T, nh, kv_lora, mla_k, mla_v, max_cells)
  GLM5_DISPATCH_QUANT_TYPE(wv_b_type, LAUNCH_MLA);
#undef LAUNCH_MLA
  check_cuda_launch("glm5_cuda_mla_sparse_attn_quant");
}

void glm5_cuda_moe_gate_up_swiglu_ptrs(const float* x, const void* const* gate_ptrs, const void* const* up_ptrs,
                                       std::uint32_t gate_type, std::uint32_t up_type, float* expert_hidden,
                                       int T, int H, int k_used, int ff_exp, float limit, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_gate_up_swiglu_ptrs", "T", T);
  require_positive("glm5_cuda_moe_gate_up_swiglu_ptrs", "k_used", k_used);
  require_positive("glm5_cuda_moe_gate_up_swiglu_ptrs", "ff_exp", ff_exp);
  if (gate_type == kGlm5TypeModelOptNvfp4 && up_type == kGlm5TypeModelOptNvfp4) {
    glm5_cuda_moe_gate_up_swiglu_nvfp4_ptrs(x, gate_ptrs, up_ptrs, expert_hidden, T, H, k_used, ff_exp, limit, stream);
    return;
  }
  const std::size_t gate_row_bytes = require_row_bytes("glm5_cuda_moe_gate_up_swiglu_ptrs", gate_type, H);
  const std::size_t up_row_bytes = require_row_bytes("glm5_cuda_moe_gate_up_swiglu_ptrs", up_type, H);
  const std::uint32_t g_be = glm5_ggml_block_elems(gate_type), g_bb = glm5_ggml_block_bytes(gate_type);
  const std::uint32_t u_be = glm5_ggml_block_elems(up_type), u_bb = glm5_ggml_block_bytes(up_type);
  const int total_warps = T * k_used * ff_exp;
  const unsigned grid = static_cast<unsigned>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
  if (gate_type == up_type) {
#define LAUNCH_GU_PTRS(TID)                                                                                       \
  moe_gate_up_swiglu_ptrs_fast_kernel<TID, TID><<<grid, kBlockSize, 0, stream>>>(                                 \
      x, gate_ptrs, up_ptrs, gate_type, up_type, g_be, g_bb, u_be, u_bb, gate_row_bytes, up_row_bytes,            \
      expert_hidden, T, H, k_used, ff_exp, limit)
    GLM5_DISPATCH_QUANT_TYPE(gate_type, LAUNCH_GU_PTRS);
#undef LAUNCH_GU_PTRS
  } else {
    moe_gate_up_swiglu_ptrs_fast_kernel<255u, 255u><<<grid, kBlockSize, 0, stream>>>(
        x, gate_ptrs, up_ptrs, gate_type, up_type, g_be, g_bb, u_be, u_bb, gate_row_bytes, up_row_bytes,
        expert_hidden, T, H, k_used, ff_exp, limit);
  }
  check_cuda_launch("glm5_cuda_moe_gate_up_swiglu_ptrs");
}

void glm5_cuda_moe_down_accum_ptrs(const float* expert_hidden, const float* topk_weights,
                                   const void* const* down_ptrs, std::uint32_t down_type, float* moe_out,
                                   int T, int H, int k_used, int ff_exp, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_down_accum_ptrs", "T", T);
  require_positive("glm5_cuda_moe_down_accum_ptrs", "H", H);
  require_positive("glm5_cuda_moe_down_accum_ptrs", "k_used", k_used);
  if (down_type == kGlm5TypeModelOptNvfp4) {
    glm5_cuda_moe_down_accum_nvfp4_ptrs(expert_hidden, topk_weights, down_ptrs, moe_out, T, H, k_used, ff_exp, stream);
    return;
  }
  const std::size_t down_row_bytes = require_row_bytes("glm5_cuda_moe_down_accum_ptrs", down_type, ff_exp);
  const std::uint32_t d_be = glm5_ggml_block_elems(down_type), d_bb = glm5_ggml_block_bytes(down_type);
  const int total_warps = T * H;
  const unsigned grid = static_cast<unsigned>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
#define LAUNCH_DN_PTRS(TID)                                                                                       \
  moe_down_accum_ptrs_fast_kernel<TID><<<grid, kBlockSize, 0, stream>>>(                                          \
      expert_hidden, topk_weights, down_ptrs, down_type, d_be, d_bb, down_row_bytes, moe_out, T, H, k_used,       \
      ff_exp)
  GLM5_DISPATCH_QUANT_TYPE(down_type, LAUNCH_DN_PTRS);
#undef LAUNCH_DN_PTRS
  check_cuda_launch("glm5_cuda_moe_down_accum_ptrs");
}

void glm5_cuda_moe_gate_up_swiglu_indexed(const float* x, const std::int32_t* topk_ids,
                                          const void* const* layer_gate_ptrs, const void* const* layer_up_ptrs,
                                          std::uint32_t gate_type, std::uint32_t up_type, float* expert_hidden,
                                          int T, int H, int k_used, int ff_exp, float limit, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_gate_up_swiglu_indexed", "T", T);
  require_positive("glm5_cuda_moe_gate_up_swiglu_indexed", "k_used", k_used);
  require_positive("glm5_cuda_moe_gate_up_swiglu_indexed", "ff_exp", ff_exp);
  if (gate_type == kGlm5TypeModelOptNvfp4 && up_type == kGlm5TypeModelOptNvfp4) {
    glm5_cuda_moe_gate_up_swiglu_nvfp4_indexed(x, topk_ids, layer_gate_ptrs, layer_up_ptrs, expert_hidden, T, H, k_used,
                                               ff_exp, limit, stream);
    return;
  }
  const std::size_t gate_row_bytes = require_row_bytes("glm5_cuda_moe_gate_up_swiglu_indexed", gate_type, H);
  const std::size_t up_row_bytes = require_row_bytes("glm5_cuda_moe_gate_up_swiglu_indexed", up_type, H);
  const std::uint32_t g_be = glm5_ggml_block_elems(gate_type), g_bb = glm5_ggml_block_bytes(gate_type);
  const std::uint32_t u_be = glm5_ggml_block_elems(up_type), u_bb = glm5_ggml_block_bytes(up_type);
  const int total_warps = T * k_used * ff_exp;
  const unsigned grid = static_cast<unsigned>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
  if (gate_type == up_type) {
#define LAUNCH_GU_IDX(TID)                                                                                        \
  moe_gate_up_swiglu_indexed_fast_kernel<TID, TID><<<grid, kBlockSize, 0, stream>>>(                              \
      x, topk_ids, layer_gate_ptrs, layer_up_ptrs, gate_type, up_type, g_be, g_bb, u_be, u_bb, gate_row_bytes,    \
      up_row_bytes, expert_hidden, T, H, k_used, ff_exp, limit)
    GLM5_DISPATCH_QUANT_TYPE(gate_type, LAUNCH_GU_IDX);
#undef LAUNCH_GU_IDX
  } else {
    moe_gate_up_swiglu_indexed_fast_kernel<255u, 255u><<<grid, kBlockSize, 0, stream>>>(
        x, topk_ids, layer_gate_ptrs, layer_up_ptrs, gate_type, up_type, g_be, g_bb, u_be, u_bb, gate_row_bytes,
        up_row_bytes, expert_hidden, T, H, k_used, ff_exp, limit);
  }
  check_cuda_launch("glm5_cuda_moe_gate_up_swiglu_indexed");
}

void glm5_cuda_moe_down_accum_indexed(const float* expert_hidden, const std::int32_t* topk_ids,
                                      const float* topk_weights, const void* const* layer_down_ptrs,
                                      std::uint32_t down_type, float* moe_out, int T, int H, int k_used,
                                      int ff_exp, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_down_accum_indexed", "T", T);
  require_positive("glm5_cuda_moe_down_accum_indexed", "H", H);
  require_positive("glm5_cuda_moe_down_accum_indexed", "k_used", k_used);
  if (down_type == kGlm5TypeModelOptNvfp4) {
    glm5_cuda_moe_down_accum_nvfp4_indexed(expert_hidden, topk_ids, topk_weights, layer_down_ptrs, moe_out, T, H,
                                           k_used, ff_exp, stream);
    return;
  }
  const std::size_t down_row_bytes = require_row_bytes("glm5_cuda_moe_down_accum_indexed", down_type, ff_exp);
  const std::uint32_t d_be = glm5_ggml_block_elems(down_type), d_bb = glm5_ggml_block_bytes(down_type);
  const int total_warps = T * H;
  const unsigned grid = static_cast<unsigned>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
#define LAUNCH_DN_IDX(TID)                                                                                        \
  moe_down_accum_indexed_fast_kernel<TID><<<grid, kBlockSize, 0, stream>>>(                                       \
      expert_hidden, topk_ids, topk_weights, layer_down_ptrs, down_type, d_be, d_bb, down_row_bytes, moe_out, T,  \
      H, k_used, ff_exp)
  GLM5_DISPATCH_QUANT_TYPE(down_type, LAUNCH_DN_IDX);
#undef LAUNCH_DN_IDX
  check_cuda_launch("glm5_cuda_moe_down_accum_indexed");
}

int glm5_cuda_moe_group_max_tiles(int T, int k_used, int n_expert, int tile_t) noexcept {
  if (T <= 0 || k_used <= 0 || n_expert <= 0 || tile_t <= 0) return 0;
  const int n = T * k_used;
  const int bound = (n + tile_t - 1) / tile_t + n_expert;
  return (n < bound) ? n : bound;
}

void glm5_cuda_moe_group_tokens(const std::int32_t* topk_ids, int T, int k_used, int n_expert, int tile_t,
                                std::int32_t* d_tiles_out, std::int32_t* d_total_tiles_out,
                                std::int32_t* d_sorted_tok_out, std::int32_t* d_sorted_ti_out,
                                cudaStream_t stream) {
  require_positive("glm5_cuda_moe_group_tokens", "T", T);
  require_positive("glm5_cuda_moe_group_tokens", "k_used", k_used);
  require_positive("glm5_cuda_moe_group_tokens", "n_expert", n_expert);
  require_positive("glm5_cuda_moe_group_tokens", "tile_t", tile_t);
  if (n_expert > kGlm5MoeGroupMaxExperts) {
    throw std::invalid_argument("glm5_cuda_moe_group_tokens: n_expert exceeds kGlm5MoeGroupMaxExperts");
  }
  moe_group_tokens_kernel<<<1, kBlockSize, 0, stream>>>(
      topk_ids, T * k_used, k_used, n_expert, tile_t, d_tiles_out, d_total_tiles_out, d_sorted_tok_out,
      d_sorted_ti_out);
  check_cuda_launch("glm5_cuda_moe_group_tokens");
}

void glm5_cuda_moe_gate_up_swiglu_grouped(const float* x, const void* const* layer_gate_ptrs,
                                          const void* const* layer_up_ptrs, std::uint32_t gate_type,
                                          std::uint32_t up_type, const std::int32_t* d_tiles,
                                          const std::int32_t* d_total_tiles, int max_tiles,
                                          const std::int32_t* d_sorted_tok, const std::int32_t* d_sorted_ti,
                                          float* expert_hidden, int H, int k_used, int ff_exp, float limit,
                                          cudaStream_t stream) {
  (void)k_used;
  require_positive("glm5_cuda_moe_gate_up_swiglu_grouped", "max_tiles", max_tiles);
  require_positive("glm5_cuda_moe_gate_up_swiglu_grouped", "ff_exp", ff_exp);
  if (gate_type != up_type) {
    throw std::invalid_argument(
        "glm5_cuda_moe_gate_up_swiglu_grouped: gate_type != up_type (caller must fall back to indexed)");
  }
  if (gate_type == kGlm5TypeModelOptNvfp4) {
    glm5_cuda_moe_gate_up_swiglu_nvfp4_grouped(x, layer_gate_ptrs, layer_up_ptrs, d_tiles, d_total_tiles, max_tiles,
                                               d_sorted_tok, d_sorted_ti, expert_hidden, H, k_used, ff_exp, limit,
                                               stream);
    return;
  }
  const std::size_t row_bytes = require_row_bytes("glm5_cuda_moe_gate_up_swiglu_grouped", gate_type, H);
  const std::uint32_t be = glm5_ggml_block_elems(gate_type);
  const std::uint32_t bb = glm5_ggml_block_bytes(gate_type);
  const dim3 grid(static_cast<unsigned>((ff_exp + (kWarpsPerBlock / 2) - 1) / (kWarpsPerBlock / 2)),
                  static_cast<unsigned>(max_tiles));
#define LAUNCH_GU_GRP(TID)                                                                                        \
  moe_gate_up_grouped_same_kernel<TID, kGlm5MoeGroupTileT><<<grid, kBlockSize, 0, stream>>>(                      \
      x, layer_gate_ptrs, layer_up_ptrs, d_tiles, d_total_tiles, d_sorted_tok, d_sorted_ti, expert_hidden, H,     \
      ff_exp, limit, row_bytes, gate_type, be, bb)
  GLM5_DISPATCH_QUANT_TYPE(gate_type, LAUNCH_GU_GRP);
#undef LAUNCH_GU_GRP
  check_cuda_launch("glm5_cuda_moe_gate_up_swiglu_grouped");
}

void glm5_cuda_moe_down_grouped(const float* expert_hidden, const float* topk_weights,
                                const void* const* layer_down_ptrs, std::uint32_t down_type,
                                const std::int32_t* d_tiles, const std::int32_t* d_total_tiles, int max_tiles,
                                const std::int32_t* d_sorted_ti, float* d_down_slots, float* moe_out, int T, int H,
                                int k_used, int ff_exp, cudaStream_t stream) {
  require_positive("glm5_cuda_moe_down_grouped", "T", T);
  require_positive("glm5_cuda_moe_down_grouped", "H", H);
  require_positive("glm5_cuda_moe_down_grouped", "k_used", k_used);
  require_positive("glm5_cuda_moe_down_grouped", "max_tiles", max_tiles);
  if (down_type == kGlm5TypeModelOptNvfp4) {
    glm5_cuda_moe_down_nvfp4_grouped(expert_hidden, topk_weights, layer_down_ptrs, d_tiles, d_total_tiles, max_tiles,
                                     d_sorted_ti, d_down_slots, moe_out, T, H, k_used, ff_exp, stream);
    return;
  }
  const std::size_t row_bytes = require_row_bytes("glm5_cuda_moe_down_grouped", down_type, ff_exp);
  const std::uint32_t be = glm5_ggml_block_elems(down_type);
  const std::uint32_t bb = glm5_ggml_block_bytes(down_type);
  const dim3 grid(static_cast<unsigned>((H + kWarpsPerBlock * 2 - 1) / (kWarpsPerBlock * 2)),
                  static_cast<unsigned>(max_tiles));
#define LAUNCH_DN_GRP(TID)                                                                                        \
  moe_down_grouped_kernel<TID, kGlm5MoeGroupTileT><<<grid, kBlockSize, 0, stream>>>(                              \
      expert_hidden, layer_down_ptrs, d_tiles, d_total_tiles, d_sorted_ti, d_down_slots, H, ff_exp, row_bytes,    \
      down_type, be, bb)
  GLM5_DISPATCH_QUANT_TYPE(down_type, LAUNCH_DN_GRP);
#undef LAUNCH_DN_GRP
  check_cuda_launch("glm5_cuda_moe_down_grouped");

  const int total = T * H;
  moe_reduce_topk_kernel<<<(total + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream>>>(
      d_down_slots, topk_weights, moe_out, T, H, k_used);
  check_cuda_launch("glm5_cuda_moe_down_grouped(reduce)");
}

}  // namespace ingine::glm5
