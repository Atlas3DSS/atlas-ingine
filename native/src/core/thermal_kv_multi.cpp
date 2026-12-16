// Multi-model Thermal KV / DeepMetal v3 implementation (CUDA-free, pure C++20 stdlib).
#include "ingine/thermal_kv_multi.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace ingine::thermal_multi {
namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

template <typename Vec>
void reserve_geometric_plus_one(Vec& v) {
  if (v.size() == v.capacity()) {
    v.reserve(std::max<std::size_t>(v.size() + 1u, v.capacity() * 2u));
  }
}

const std::array<std::uint32_t, 256>& crc32c_table() noexcept {
  static const auto table = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256u; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0x82f63b78u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();
  return table;
}

}  // namespace

const char* to_string(SparseRopeMode mode) noexcept {
  switch (mode) {
    case SparseRopeMode::CompactSlotPos: return "compact_pos";
    default: return "raw_pos";
  }
}

SparseRopeMode parse_sparse_rope_mode(const std::string& s) {
  if (s == "raw_pos" || s == "raw") return SparseRopeMode::RawLogicalPos;
  if (s == "compact_pos" || s == "compact") return SparseRopeMode::CompactSlotPos;
  throw std::invalid_argument("invalid sparse_rope_mode '" + s + "' (expected 'raw_pos' or 'compact_pos')");
}

void ThermalKvGeometry::validate() const {
  if (num_full_layers <= 0) throw std::invalid_argument("ThermalKvGeometry: num_full_layers must be > 0");
  if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
    throw std::invalid_argument("ThermalKvGeometry: invalid GQA head counts");
  }
  if (head_dim <= 0 || (kv_dim() % 32) != 0) {
    throw std::invalid_argument("ThermalKvGeometry: kv_dim must be a positive multiple of 32 for Q4_0");
  }
  if (rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim % 2) != 0) {
    throw std::invalid_argument("ThermalKvGeometry: invalid rotary_dim");
  }
  if (rotary_dim > 0 && !(rope_theta > 0.0 && std::isfinite(rope_theta))) {
    throw std::invalid_argument("ThermalKvGeometry: rope_theta must be positive and finite when rotary_dim > 0");
  }
  if (aux_idx_dim < 0 || (aux_idx_dim % 32) != 0) {
    throw std::invalid_argument("ThermalKvGeometry: aux_idx_dim must be 0 or a multiple of 32");
  }
  if (hadamard_h256_kv && (head_dim % 256) != 0) {
    throw std::invalid_argument("ThermalKvGeometry: hadamard_h256_kv requires head_dim % 256 == 0");
  }
  if (micro_page_tokens <= 0 || sub_block_tokens <= 0) {
    throw std::invalid_argument("ThermalKvGeometry: invalid micro_page_tokens / sub_block_tokens");
  }
}

ThermalKvGeometry ThermalKvGeometry::inkling2_mini() {
  ThermalKvGeometry g;
  g.model_family = "inkling2";
  g.num_full_layers = 8;
  g.num_q_heads = 24;
  g.num_kv_heads = 8;
  g.head_dim = 128;
  g.rotary_dim = 0;
  g.rope_theta = 0.0;
  g.native_max_ctx = 262144;
  g.aux_idx_dim = 0;
  g.mla_shared_kv = false;
  g.o1_recurrent_state_bytes = 168099840ULL + 3833856ULL;  // 40 SWA rings + 48 conv states
  return g;
}

ThermalKvGeometry ThermalKvGeometry::qwen38_27b() {
  ThermalKvGeometry g;
  g.model_family = "qwen38";
  g.num_full_layers = 16;   // 64 total layers, 1:3 full:linear -> 16 full, 48 GDN
  g.num_q_heads = 24;
  g.num_kv_heads = 4;
  g.head_dim = 256;         // kv_dim = 1024 -> 576 B Q4 row
  g.rotary_dim = 64;        // 25% NeoX RoPE, 75% (192 dims) pure NoPE
  g.rope_theta = 10000000.0;
  g.native_max_ctx = 262144;
  g.aux_idx_dim = 0;
  g.mla_shared_kv = false;
  // 48 GDN layers: recurrent [48, 128, 128] FP32 (3.0 MiB) + conv [3, 10240] FP32 (120 KiB) per layer
  g.o1_recurrent_state_bytes = 48ULL * (48ULL * 128ULL * 128ULL * 4ULL + 3ULL * 10240ULL * 4ULL);
  return g;
}

ThermalKvGeometry ThermalKvGeometry::qwen4exp_flash_next() {
  ThermalKvGeometry g;
  g.model_family = "qwen4exp";
  g.num_full_layers = 12;   // 48 total layers, 1:3 full:linear -> 12 full, 36 GDN
  g.num_q_heads = 24;
  g.num_kv_heads = 2;
  g.head_dim = 256;         // kv_dim = 512 -> 288 B Q4 row (0.5x Inkling per layer, 0.75x total!)
  g.rotary_dim = 64;        // 25% NeoX RoPE, 75% (192 dims) pure NoPE
  g.rope_theta = 10000000.0;
  g.native_max_ctx = 262144;
  g.aux_idx_dim = 128;      // QSA block-4 indexer pre-RoPE key (72 B Q4 row)
  g.mla_shared_kv = false;
  // 36 GDN layers: recurrent [48, 128, 128] FP32 + conv [3, 10240] FP32 per layer
  g.o1_recurrent_state_bytes = 36ULL * (48ULL * 128ULL * 128ULL * 4ULL + 3ULL * 10240ULL * 4ULL);
  return g;
}

ThermalKvGeometry ThermalKvGeometry::deepseek_v41_flash() {
  ThermalKvGeometry g;
  g.model_family = "deepseek_v41";
  g.num_full_layers = 40;   // 40 MLA layers
  g.num_q_heads = 64;
  g.num_kv_heads = 1;
  g.head_dim = 512;         // MLA latent dim = 512 -> 288 B Q4 row
  g.rotary_dim = 64;        // decoupled qk_rope_head_dim = 64
  g.rope_theta = 10000.0;
  g.native_max_ctx = 1048576;
  g.aux_idx_dim = 64;       // pre-RoPE k_pe (36 B Q4 row)
  g.mla_shared_kv = true;
  g.o1_recurrent_state_bytes = 0;
  return g;
}

ThermalKvGeometry ThermalKvGeometry::from_glm5_params(int n_dsa_layers, int n_kda_layers, int n_head, int kv_lora_rank,
                                                      int idx_key_dim, int kda_num_heads, int kda_head_dim,
                                                      int ssm_d_conv, int native_max_ctx) {
  ThermalKvGeometry g;
  g.model_family = "glm_flash";
  g.num_full_layers = n_dsa_layers;
  g.num_q_heads = n_head;
  g.num_kv_heads = 1;
  g.head_dim = kv_lora_rank;
  g.rotary_dim = 0;  // GLM-5.3-Flash uses NoPE-MLA (mla_use_nope=true, qk_rope_head_dim=0)
  g.rope_theta = 0.0;
  g.native_max_ctx = native_max_ctx;
  // Pack DSA indexer (ik || ig) into aux_idx_dim when aligned to Q4_0 block size 32.
  const int aux_dim = idx_key_dim > 0 ? (2 * idx_key_dim) : 0;
  g.aux_idx_dim = (aux_dim > 0 && (aux_dim % 32) == 0) ? aux_dim : 0;
  g.mla_shared_kv = true;
  g.hadamard_h256_kv = (kv_lora_rank > 0 && (kv_lora_rank % 256) == 0);
  const std::uint64_t kda_nh = static_cast<std::uint64_t>(std::max(0, kda_num_heads));
  const std::uint64_t kda_dk = static_cast<std::uint64_t>(std::max(0, kda_head_dim));
  const std::uint64_t hist = static_cast<std::uint64_t>(std::max(0, ssm_d_conv - 1));
  const std::uint64_t kda_per_layer = (kda_nh * kda_dk * kda_dk + 3ull * hist * kda_nh * kda_dk) * sizeof(float);
  g.o1_recurrent_state_bytes = static_cast<std::uint64_t>(std::max(0, n_kda_layers)) * kda_per_layer;
  g.validate();
  return g;
}

ThermalKvGeometry ThermalKvGeometry::glm53_flash() {
  // 34 KDA linear layers (64h x 128d, conv=4 -> 145.6 MiB fixed FP32) + 11 DSA NoPE-MLA layers
  // (kv_lora=512 with H256 FWHT Q4_0 -> 288 B/layer; aux ik||ig=256 -> 144 B/layer; 4,752 B/tok total).
  return from_glm5_params(/*n_dsa_layers=*/11, /*n_kda_layers=*/34, /*n_head=*/64, /*kv_lora_rank=*/512,
                          /*idx_key_dim=*/128, /*kda_num_heads=*/64, /*kda_head_dim=*/128, /*ssm_d_conv=*/4,
                          /*native_max_ctx=*/1048576);
}

std::uint32_t crc32c(const void* data, std::size_t len) noexcept {
  const auto& tbl = crc32c_table();
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::uint32_t crc = 0xffffffffu;
  for (std::size_t i = 0; i < len; ++i) {
    crc = tbl[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
  }
  return crc ^ 0xffffffffu;
}

std::uint16_t f32_to_fp16_bits(float x) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const std::uint32_t sign = (u >> 16) & 0x8000u;
  const std::uint32_t exp = (u >> 23) & 0xffu;
  const std::uint32_t mant = u & 0x7fffffu;
  if (exp == 255u) {
    if (mant != 0u) return static_cast<std::uint16_t>(sign | 0x7e00u | (mant >> 13));
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  }
  int new_exp = int(exp) - 127 + 15;
  if (new_exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<std::uint16_t>(sign);
    const std::uint32_t m = mant | 0x800000u;
    const int shift = 14 - new_exp;
    const std::uint32_t half = std::uint32_t(1) << (shift - 1);
    const std::uint32_t rem_mask = (std::uint32_t(1) << shift) - 1u;
    std::uint32_t sub = m >> shift;
    const std::uint32_t rem = m & rem_mask;
    if (rem > half || (rem == half && (sub & 1u))) ++sub;
    return static_cast<std::uint16_t>(sign | sub);
  }
  std::uint32_t h_mant = mant >> 13;
  const std::uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x400u) {
      h_mant = 0;
      ++new_exp;
      if (new_exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
  }
  return static_cast<std::uint16_t>(sign | (std::uint32_t(new_exp) << 10) | h_mant);
}

float fp16_bits_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t mant = h & 0x3ffu;
  std::uint32_t u = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      u = sign;
    } else {
      std::uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x3ffu;
      u = sign | (std::uint32_t(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7f800000u | (mant << 13);
  } else {
    u = sign | (std::uint32_t(exp - 15 + 127) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

static inline int round_q4_0_elem(float v) noexcept {
  if (!(v > -8.5f)) return (v == v) ? -8 : 0;  // handles <= -8.5 and NaN cleanly
  if (v >= 7.5f) return 7;
#if defined(__SSE2__)
  const int q = _mm_cvtss_si32(_mm_set_ss(v));
#else
  const int q = int(std::nearbyint(v));
#endif
  return std::max(-8, std::min(7, q));
}

void pack_q4_0_vec(const float* src_f32, int dim, std::uint8_t* dst_bytes) {
  if (dim <= 0 || (dim % 32) != 0) throw std::invalid_argument("pack_q4_0_vec: dim must be positive multiple of 32");
  constexpr int kGroup = 32;
  const int n_blocks = dim / kGroup;
  const std::size_t nib_bytes = static_cast<std::size_t>(dim / 2);
  for (int b = 0; b < n_blocks; ++b) {
    const float* x = src_f32 + b * kGroup;
    float mx = x[0];
    for (int i = 1; i < kGroup; ++i) {
      const float a = std::fabs(mx), c = std::fabs(x[i]);
      if (c > a || (c == a && x[i] < mx)) mx = x[i];
    }
    const std::uint16_t d_bits = f32_to_fp16_bits(mx * (-0.125f));
    const float d = fp16_bits_to_f32(d_bits);
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    std::uint8_t* nib = dst_bytes + static_cast<std::size_t>(b) * 16u;
    for (int i = 0; i < kGroup; i += 2) {
      const int q0 = round_q4_0_elem(x[i] * id) + 8;
      const int q1 = round_q4_0_elem(x[i + 1] * id) + 8;
      nib[i / 2] = static_cast<std::uint8_t>((q0 & 0xf) | ((q1 & 0xf) << 4));
    }
    std::memcpy(dst_bytes + nib_bytes + static_cast<std::size_t>(b) * 2u, &d_bits, sizeof(d_bits));
  }
}

void unpack_q4_0_vec(const std::uint8_t* src_bytes, int dim, float* dst_f32) {
  if (dim <= 0 || (dim % 32) != 0) throw std::invalid_argument("unpack_q4_0_vec: dim must be positive multiple of 32");
  constexpr int kGroup = 32;
  const int n_blocks = dim / kGroup;
  const std::size_t nib_bytes = static_cast<std::size_t>(dim / 2);
  for (int b = 0; b < n_blocks; ++b) {
    std::uint16_t d_bits = 0;
    std::memcpy(&d_bits, src_bytes + nib_bytes + static_cast<std::size_t>(b) * 2u, sizeof(d_bits));
    const float d_raw = fp16_bits_to_f32(d_bits);
    const float d = std::isfinite(d_raw) ? d_raw : 0.0f;
    const std::uint8_t* nib = src_bytes + static_cast<std::size_t>(b) * 16u;
    float* out = dst_f32 + b * kGroup;
    for (int i = 0; i < kGroup; i += 2) {
      const std::uint8_t packed = nib[i / 2];
      out[i] = (float(packed & 0xfu) - 8.0f) * d;
      out[i + 1] = (float((packed >> 4) & 0xfu) - 8.0f) * d;
    }
  }
}

void fwht_256_inplace(float* x) noexcept {
  for (int len = 1; len < 256; len <<= 1) {
    const int step = len << 1;
    for (int i = 0; i < 256; i += step) {
      for (int j = 0; j < len; ++j) {
        const float a = x[i + j];
        const float b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
  constexpr float kNorm = 0.0625f;  // 1 / sqrt(256)
  for (int i = 0; i < 256; ++i) x[i] *= kNorm;
}

void fwht_256_blocks_inplace(float* x, int dim) {
  if (!x || dim <= 0 || (dim % 256) != 0) {
    throw std::invalid_argument("fwht_256_blocks_inplace: dim must be positive multiple of 256");
  }
  for (int off = 0; off < dim; off += 256) {
    fwht_256_inplace(x + off);
  }
}

void rope_neox_cos_sin_fp64(std::int64_t pos, int pair_idx, int rotary_dim, double rope_theta,
                            double& out_cos, double& out_sin) noexcept {
  const double inv_freq = std::pow(rope_theta, -2.0 * double(pair_idx) / double(rotary_dim));
  const double raw_angle = double(pos) * inv_freq;
  const double red_angle = std::fmod(raw_angle, kTwoPi);
  out_cos = std::cos(red_angle);
  out_sin = std::sin(red_angle);
}

void apply_partial_rope_neox_f32(float* vec, int num_heads, int head_dim, int rotary_dim,
                                 std::int64_t pos, double rope_theta, bool inverse) noexcept {
  if (!vec || num_heads <= 0 || rotary_dim <= 0 || pos == 0) return;
  const int half = rotary_dim >> 1;
  const double sign = inverse ? -1.0 : 1.0;
  for (int j = 0; j < half; ++j) {
    double c = 1.0, s = 0.0;
    rope_neox_cos_sin_fp64(pos, j, rotary_dim, rope_theta, c, s);
    s *= sign;
    for (int h = 0; h < num_heads; ++h) {
      float* hp = vec + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
      const double x0 = double(hp[j]);
      const double x1 = double(hp[j + half]);
      hp[j] = float(x0 * c - x1 * s);
      hp[j + half] = float(x1 * c + x0 * s);
    }
  }
}

void rerotate_partial_rope_neox_f32(float* vec, int num_heads, int head_dim, int rotary_dim,
                                    std::int64_t old_pos, std::int64_t new_pos, double rope_theta) noexcept {
  if (!vec || num_heads <= 0 || rotary_dim <= 0 || old_pos == new_pos) return;
  const std::int64_t delta = new_pos - old_pos;
  apply_partial_rope_neox_f32(vec, num_heads, head_dim, rotary_dim, delta, rope_theta, /*inverse=*/false);
}

std::vector<std::int64_t> compute_active_rope_positions(const std::vector<std::int64_t>& logical_positions,
                                                        SparseRopeMode mode) {
  for (std::size_t i = 1; i < logical_positions.size(); ++i) {
    if (logical_positions[i] <= logical_positions[i - 1]) {
      throw std::invalid_argument("compute_active_rope_positions: logical_positions must be strictly increasing");
    }
  }
  if (mode == SparseRopeMode::RawLogicalPos) return logical_positions;
  std::vector<std::int64_t> compact(logical_positions.size());
  for (std::size_t i = 0; i < logical_positions.size(); ++i) {
    compact[i] = static_cast<std::int64_t>(i);
  }
  return compact;
}

MultiMemoryFootprint compute_multi_footprint(const ThermalKvGeometry& geom, std::int64_t logical_tokens,
                                             std::int64_t active_vram_tokens, std::int64_t parked_ram_tokens,
                                             bool active_vram_fp8) {
  geom.validate();
  MultiMemoryFootprint mf;
  mf.model_family = geom.model_family;
  mf.logical_tokens = std::max<std::int64_t>(0, logical_tokens);
  mf.active_vram_tokens = std::max<std::int64_t>(0, active_vram_tokens);
  mf.parked_ram_tokens = std::max<std::int64_t>(0, parked_ram_tokens);
  const std::uint64_t active_bpt =
      active_vram_fp8 ? geom.active_fp8_bytes_per_token() : geom.active_bf16_bytes_per_token();
  mf.o1_recurrent_vram_bytes = geom.o1_recurrent_state_bytes;
  mf.active_kv_vram_bytes = static_cast<std::uint64_t>(mf.active_vram_tokens) * active_bpt;
  mf.total_vram_state_bytes = mf.o1_recurrent_vram_bytes + mf.active_kv_vram_bytes;
  mf.parked_q4_ram_bytes = static_cast<std::uint64_t>(mf.parked_ram_tokens) * geom.parked_q4_bytes_per_token();
  const std::uint64_t n_sub = (mf.parked_ram_tokens > 0)
                                  ? static_cast<std::uint64_t>((mf.parked_ram_tokens + geom.sub_block_tokens - 1) /
                                                               geom.sub_block_tokens)
                                  : 0ULL;
  mf.centroid_index_ram_bytes = n_sub * geom.sub_stride() * sizeof(std::uint16_t);
  mf.total_host_ram_bytes = mf.parked_q4_ram_bytes + mf.centroid_index_ram_bytes;
  mf.uncompacted_kv_vram_bytes = static_cast<std::uint64_t>(mf.logical_tokens) * active_bpt;
  mf.kv_compression_ratio = (mf.active_kv_vram_bytes > 0)
                                ? double(mf.uncompacted_kv_vram_bytes) / double(mf.active_kv_vram_bytes)
                                : 1.0;
  return mf;
}

namespace {
inline const std::array<float, 65536>& fp16_to_f32_lut() noexcept {
  static const std::array<float, 65536> lut = []() {
    std::array<float, 65536> t{};
    for (std::uint32_t i = 0; i < 65536u; ++i) {
      t[i] = fp16_bits_to_f32(static_cast<std::uint16_t>(i));
    }
    return t;
  }();
  return lut;
}
}  // namespace

DeepMetalMultiStore::DeepMetalMultiStore(ThermalKvGeometry geom, std::uint64_t max_ram_bytes)
    : geom_(std::move(geom)), max_ram_bytes_(max_ram_bytes), lex_index_(std::make_shared<LexicalIndex>()) {
  geom_.validate();
  bg_k_sum_.assign(geom_.sub_stride(), 0.0);
  bg_k_sq_sum_.assign(geom_.sub_stride(), 0.0);
}

void DeepMetalMultiStore::detach_lex_index() {
  if (!lex_index_) {
    lex_index_ = std::make_shared<LexicalIndex>();
  } else if (lex_index_.use_count() > 1) {
    lex_index_ = std::make_shared<LexicalIndex>(*lex_index_);
  }
}

void DeepMetalMultiStore::clear() {
  pages_.clear();
  lex_index_ = std::make_shared<LexicalIndex>();
  std::fill(bg_k_sum_.begin(), bg_k_sum_.end(), 0.0);
  std::fill(bg_k_sq_sum_.begin(), bg_k_sq_sum_.end(), 0.0);
  used_bytes_ = 0;
  used_external_bytes_ = 0;
  total_tokens_ = 0;
  total_sub_blocks_ = 0;
}

int DeepMetalMultiStore::find_page_by_logical_start(std::int64_t logical_start) const noexcept {
  if (!lex_index_) return -1;
  auto it = lex_index_->logical_start_to_page_id.find(logical_start);
  return (it != lex_index_->logical_start_to_page_id.end()) ? it->second : -1;
}

std::uint32_t DeepMetalMultiStore::token_doc_freq(std::int32_t tid) const noexcept {
  if (!lex_index_) return 0u;
  auto it = lex_index_->token_df.find(tid);
  return (it == lex_index_->token_df.end()) ? 0u : it->second;
}

std::vector<std::int64_t> DeepMetalMultiStore::collect_active_gap_next_starts(
    const std::vector<std::int64_t>& active_logical_pos,
    const std::vector<std::int32_t>& active_token_ids,
    const std::vector<std::int32_t>& query_token_ids,
    int n_sinks, int micro_page_tokens,
    const MultiRetrievalOptions& opts) const {
  std::vector<std::int64_t> out;
  if (opts.continuation_halo_pages <= 0 || pages_.empty() || query_token_ids.empty() ||
      active_logical_pos.size() != active_token_ids.size() || micro_page_tokens <= 0) {
    return out;
  }
  const int n_act = static_cast<int>(active_logical_pos.size());
  const int sink_start = std::max(0, n_sinks);
  if (n_act < 2 || sink_start >= n_act - 1) return out;

  std::vector<std::int32_t> uniq_q = query_token_ids;
  std::sort(uniq_q.begin(), uniq_q.end());
  uniq_q.erase(std::unique(uniq_q.begin(), uniq_q.end()), uniq_q.end());

  struct GapSeg {
    std::int64_t next_ls = 0;
    int seg0 = 0;
    int seg1 = 0;
  };
  std::vector<GapSeg> gap_segs;
  std::unordered_map<std::int32_t, std::uint32_t> act_df;
  for (int ai = sink_start; ai + 1 < n_act; ++ai) {
    if (active_logical_pos[static_cast<std::size_t>(ai + 1)] == active_logical_pos[static_cast<std::size_t>(ai)] + 1) {
      continue;
    }
    const std::int64_t next_ls = active_logical_pos[static_cast<std::size_t>(ai)] + 1;
    if (find_page_by_logical_start(next_ls) < 0) continue;
    const int seg0 = std::max(sink_start, ai - micro_page_tokens + 1);
    gap_segs.push_back(GapSeg{next_ls, seg0, ai});
    std::vector<std::int32_t> seg_q;
    for (int aj = seg0; aj <= ai; ++aj) {
      const std::int32_t tid = active_token_ids[static_cast<std::size_t>(aj)];
      if (std::binary_search(uniq_q.begin(), uniq_q.end(), tid)) seg_q.push_back(tid);
    }
    std::sort(seg_q.begin(), seg_q.end());
    seg_q.erase(std::unique(seg_q.begin(), seg_q.end()), seg_q.end());
    for (std::int32_t tid : seg_q) act_df[tid] += 1u;
  }
  if (gap_segs.empty()) return out;

  const double n_docs = double(std::max<std::size_t>(1, pages_.size() + gap_segs.size()));
  const double df_pow = (opts.idf_df_power > 0.0)
                            ? opts.idf_df_power
                            : (opts.inverse_sqrt_df_selectivity ? 0.5 : 0.0);
  std::vector<std::pair<std::int32_t, double>> q_weights;
  double q_w_sum = 0.0;
  for (std::int32_t tid : uniq_q) {
    const std::uint32_t df_p = token_doc_freq(tid);
    auto ait = act_df.find(tid);
    const std::uint32_t df_a = (ait != act_df.end()) ? ait->second : 0u;
    const std::uint32_t df_tot = df_p + df_a;
    if (df_tot == 0u) continue;
    double w = std::log((1.0 + n_docs) / (1.0 + double(df_tot)));
    if (df_pow > 0.0) {
      if (df_pow == 0.5) w /= std::sqrt(double(df_tot));
      else if (df_pow == 1.0) w /= double(df_tot);
      else w /= std::pow(double(df_tot), df_pow);
    }
    if (w > 0.0) {
      q_weights.emplace_back(tid, w);
      q_w_sum += w;
    }
  }
  if (q_w_sum <= 1e-12) return out;

  const double min_seg_idf = std::max(0.35, opts.min_idf_ratio);
  std::vector<std::pair<double, std::int64_t>> scored_gaps;
  for (const auto& gs : gap_segs) {
    std::vector<std::int32_t> seg_tids;
    seg_tids.reserve(static_cast<std::size_t>(gs.seg1 - gs.seg0 + 1));
    for (int aj = gs.seg0; aj <= gs.seg1; ++aj) {
      seg_tids.push_back(active_token_ids[static_cast<std::size_t>(aj)]);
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
  std::stable_sort(scored_gaps.begin(), scored_gaps.end(),
                   [](const auto& a, const auto& b) { return a.first > b.first; });
  for (std::size_t gi = 0; gi < scored_gaps.size() && gi < 2; ++gi) {
    out.push_back(scored_gaps[gi].second);
  }
  return out;
}

bool DeepMetalMultiStore::corrupt_byte_for_test(int page_id, std::size_t byte_offset) {
  if (page_id < 0 || static_cast<std::size_t>(page_id) >= pages_.size()) return false;
  auto& rec = *pages_[static_cast<std::size_t>(page_id)];
  if (rec.is_externally_backed()) {
    if (!cold_tier_ || !cold_tier_->download_payload || !cold_tier_->upload_payload ||
        byte_offset >= rec.external_payload_bytes) {
      return false;
    }
    std::vector<std::uint8_t> tmp(rec.external_payload_bytes);
    if (!cold_tier_->download_payload(tmp.data(), rec.external_payload.get(), tmp.size())) return false;
    tmp[byte_offset] ^= 0x01u;
    return cold_tier_->upload_payload(rec.external_payload.get(), tmp.data(), tmp.size());
  }
  if (byte_offset >= rec.q4_payload.size()) return false;
  rec.q4_payload[byte_offset] ^= 0x01u;
  return true;
}

int DeepMetalMultiStore::park_page_pre_rope_f32(std::int64_t logical_start, int n_tokens,
                                                const std::vector<const float*>& k_pre_rope,
                                                const std::vector<const float*>& v_f32,
                                                const std::vector<const float*>* aux_idx_pre_rope,
                                                double thermal_score,
                                                const std::vector<std::int32_t>* page_token_ids) {
  const int L = geom_.num_full_layers;
  const int kv_dim = geom_.kv_dim();
  const int aux_dim = geom_.aux_idx_dim;
  if (n_tokens <= 0 || static_cast<int>(k_pre_rope.size()) != L) return -1;
  if (!geom_.mla_shared_kv && static_cast<int>(v_f32.size()) != L) return -1;
  if (aux_dim > 0 && (!aux_idx_pre_rope || static_cast<int>(aux_idx_pre_rope->size()) != L)) return -1;
  for (int l = 0; l < L; ++l) {
    if (!k_pre_rope[static_cast<std::size_t>(l)]) return -1;
    if (!geom_.mla_shared_kv && !v_f32[static_cast<std::size_t>(l)]) return -1;
    if (aux_dim > 0 && !(*aux_idx_pre_rope)[static_cast<std::size_t>(l)]) return -1;
  }

  const int n_sub = (n_tokens + geom_.sub_block_tokens - 1) / geom_.sub_block_tokens;
  const std::size_t q4_row = geom_.q4_row_bytes();
  const std::size_t aux_row = geom_.aux_q4_row_bytes();
  const std::size_t k_section = static_cast<std::size_t>(L) * static_cast<std::size_t>(n_tokens) * q4_row;
  const std::size_t v_section = geom_.mla_shared_kv ? 0u : k_section;
  const std::size_t aux_section = static_cast<std::size_t>(L) * static_cast<std::size_t>(n_tokens) * aux_row;
  const std::size_t total_payload = k_section + v_section + aux_section;
  const std::size_t sub_stride = geom_.sub_stride();
  const std::size_t centroid_elems = static_cast<std::size_t>(n_sub) * sub_stride;

  std::vector<std::int32_t> uniq_toks;
  if (page_token_ids && !page_token_ids->empty()) {
    uniq_toks = *page_token_ids;
    std::sort(uniq_toks.begin(), uniq_toks.end());
    uniq_toks.erase(std::unique(uniq_toks.begin(), uniq_toks.end()), uniq_toks.end());
  }
  const bool has_external_tier = cold_tier_ && cold_tier_->alloc_payload && cold_tier_->free_payload &&
                                 cold_tier_->upload_payload && cold_tier_->download_payload;
  const std::uint64_t meta_host_bytes = std::uint64_t(centroid_elems) * sizeof(std::uint16_t) +
                                        std::uint64_t(uniq_toks.size()) * sizeof(std::int32_t);
  if (used_bytes_ + meta_host_bytes > max_ram_bytes_) return -1;
  if (!has_external_tier && used_bytes_ + meta_host_bytes + std::uint64_t(total_payload) > max_ram_bytes_) {
    return -1;
  }

  std::vector<std::uint8_t> packed(total_payload, 0);
  std::vector<std::uint16_t> centroid(centroid_elems, 0);

  const bool use_h256 = geom_.hadamard_h256_kv;
  auto pack_layer_range = [&](int l0, int l1) {
    std::vector<double> mean_k(static_cast<std::size_t>(kv_dim), 0.0);
    std::vector<float> rot_buf(use_h256 ? static_cast<std::size_t>(kv_dim) : 0u);
    for (int l = l0; l < l1; ++l) {
      const float* kf = k_pre_rope[static_cast<std::size_t>(l)];
      std::uint8_t* kdst = packed.data() + static_cast<std::size_t>(l) * static_cast<std::size_t>(n_tokens) * q4_row;
      for (int t = 0; t < n_tokens; ++t) {
        const float* row = kf + static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_dim);
        if (use_h256) {
          std::memcpy(rot_buf.data(), row, static_cast<std::size_t>(kv_dim) * sizeof(float));
          fwht_256_blocks_inplace(rot_buf.data(), kv_dim);
          pack_q4_0_vec(rot_buf.data(), kv_dim, kdst + static_cast<std::size_t>(t) * q4_row);
        } else {
          pack_q4_0_vec(row, kv_dim, kdst + static_cast<std::size_t>(t) * q4_row);
        }
      }
      if (!geom_.mla_shared_kv) {
        const float* vf = v_f32[static_cast<std::size_t>(l)];
        std::uint8_t* vdst =
            packed.data() + k_section + static_cast<std::size_t>(l) * static_cast<std::size_t>(n_tokens) * q4_row;
        for (int t = 0; t < n_tokens; ++t) {
          const float* row = vf + static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_dim);
          if (use_h256) {
            std::memcpy(rot_buf.data(), row, static_cast<std::size_t>(kv_dim) * sizeof(float));
            fwht_256_blocks_inplace(rot_buf.data(), kv_dim);
            pack_q4_0_vec(rot_buf.data(), kv_dim, vdst + static_cast<std::size_t>(t) * q4_row);
          } else {
            pack_q4_0_vec(row, kv_dim, vdst + static_cast<std::size_t>(t) * q4_row);
          }
        }
      }
      if (aux_dim > 0) {
        const float* af = (*aux_idx_pre_rope)[static_cast<std::size_t>(l)];
        std::uint8_t* adst = packed.data() + k_section + v_section +
                             static_cast<std::size_t>(l) * static_cast<std::size_t>(n_tokens) * aux_row;
        for (int t = 0; t < n_tokens; ++t) {
          pack_q4_0_vec(af + static_cast<std::size_t>(t) * static_cast<std::size_t>(aux_dim), aux_dim,
                        adst + static_cast<std::size_t>(t) * aux_row);
        }
      }
      for (int sb = 0; sb < n_sub; ++sb) {
        const int t0 = sb * geom_.sub_block_tokens;
        const int t1 = std::min(n_tokens, t0 + geom_.sub_block_tokens);
        std::fill(mean_k.begin(), mean_k.end(), 0.0);
        for (int t = t0; t < t1; ++t) {
          const float* kr = kf + static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_dim);
          for (int c = 0; c < kv_dim; ++c) mean_k[static_cast<std::size_t>(c)] += double(kr[c]);
        }
        const double inv_n = 1.0 / double(std::max(1, t1 - t0));
        std::uint16_t* cdst = centroid.data() + static_cast<std::size_t>(sb) * sub_stride +
                              static_cast<std::size_t>(l) * static_cast<std::size_t>(kv_dim);
        for (int c = 0; c < kv_dim; ++c) {
          cdst[c] = f32_to_fp16_bits(float(mean_k[static_cast<std::size_t>(c)] * inv_n));
        }
      }
    }
  };

  const int n_threads = (L >= 4 && n_tokens >= 64)
                            ? std::min<int>(L, std::min<int>(8, std::max<int>(1, int(std::thread::hardware_concurrency()))))
                            : 1;
  if (n_threads <= 1) {
    pack_layer_range(0, L);
  } else {
    std::mutex err_mu;
    std::exception_ptr first_err;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(n_threads - 1));
    struct WorkerJoinGuard {
      std::vector<std::thread>* ws = nullptr;
      ~WorkerJoinGuard() {
        if (!ws) return;
        for (auto& w : *ws) {
          if (w.joinable()) w.join();
        }
      }
    } join_guard{&workers};

    auto run_worker = [&](int l0, int l1) noexcept {
      try {
        pack_layer_range(l0, l1);
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
    };

    const int chunk_l = (L + n_threads - 1) / n_threads;
    for (int ti = 1; ti < n_threads; ++ti) {
      const int l0 = ti * chunk_l;
      const int l1 = std::min(L, l0 + chunk_l);
      if (l0 < l1) workers.emplace_back(run_worker, l0, l1);
    }
    run_worker(0, std::min(L, chunk_l));
    for (auto& w : workers) {
      if (w.joinable()) w.join();
    }
    if (first_err) std::rethrow_exception(first_err);
  }

  auto page_raw = std::make_unique<MultiParkedPage>();
  page_raw->page_id = static_cast<int>(pages_.size());
  page_raw->logical_start = logical_start;
  page_raw->logical_end = logical_start + n_tokens;
  page_raw->n_tokens = n_tokens;
  page_raw->thermal_score = thermal_score;
  page_raw->payload_crc32c = crc32c(packed.data(), packed.size());
  page_raw->n_sub_blocks = n_sub;
  page_raw->k_centroid_fp16 = std::move(centroid);
  page_raw->unique_token_ids = std::move(uniq_toks);

  bool placed_external = false;
  if (has_external_tier && total_payload > 0) {
    void* ext_ptr = cold_tier_->alloc_payload(total_payload);
    if (ext_ptr != nullptr) {
      if (cold_tier_->upload_payload(ext_ptr, packed.data(), total_payload)) {
        auto tier_keep = cold_tier_;
        const std::size_t ext_sz = total_payload;
        // std::shared_ptr(ptr, deleter) invokes deleter(ptr) if control-block allocation throws,
        // so ownership transfers once without a duplicate catch cleanup.
        page_raw->external_payload = std::shared_ptr<void>(
            ext_ptr, [tier = std::move(tier_keep), ext_sz](void* p) noexcept {
              if (p && tier && tier->free_payload) tier->free_payload(p, ext_sz);
            });
        page_raw->external_payload_bytes = total_payload;
        std::vector<std::uint8_t>().swap(packed);
        placed_external = true;
      } else {
        cold_tier_->free_payload(ext_ptr, total_payload);
      }
    }
  }

  if (!placed_external) {
    if (used_bytes_ + meta_host_bytes + std::uint64_t(total_payload) > max_ram_bytes_) {
      return -1;
    }
    page_raw->q4_payload = std::move(packed);
  }

  const std::uint64_t page_host_bytes = meta_host_bytes + (placed_external ? 0ULL : std::uint64_t(total_payload));
  page_raw->host_ram_bytes = page_host_bytes;

  std::array<double, kCoarseBins> coarse_acc{};
  std::array<int, kCoarseBins> coarse_cnt{};
  for (int sb = 0; sb < n_sub; ++sb) {
    const std::uint16_t* src = page_raw->k_centroid_fp16.data() + static_cast<std::size_t>(sb) * sub_stride;
    for (std::size_t idx = 0; idx < sub_stride; ++idx) {
      const double v = double(fp16_bits_to_f32(src[idx]));
      const std::size_t bin = (idx * kCoarseBins) / sub_stride;
      coarse_acc[bin] += v;
      coarse_cnt[bin] += 1;
    }
  }
  for (int bi = 0; bi < kCoarseBins; ++bi) {
    const double avg = (coarse_cnt[static_cast<std::size_t>(bi)] > 0)
                           ? (coarse_acc[static_cast<std::size_t>(bi)] / double(coarse_cnt[static_cast<std::size_t>(bi)]))
                           : 0.0;
    page_raw->coarse_k_fp16[static_cast<std::size_t>(bi)] = f32_to_fp16_bits(float(avg));
  }

  // Complete all potentially throwing allocations (pages_ capacity, shared_ptr control block,
  // and lex_index_ bucket/vector capacity) BEFORE mutating any retrieval state.
  reserve_geometric_plus_one(pages_);
  std::shared_ptr<MultiParkedPage> rec;
  if (cold_tier_ && cold_tier_->on_page_host_free) {
    auto tier_keep = cold_tier_;
    if (tier_keep->on_page_host_alloc) tier_keep->on_page_host_alloc(page_host_bytes);
    // Release unique_ptr BEFORE calling shared_ptr(raw, deleter): if control-block allocation throws,
    // shared_ptr invokes deleter(raw) once (deleting raw and calling on_page_host_free).
    MultiParkedPage* raw_page = page_raw.release();
    rec = std::shared_ptr<MultiParkedPage>(
        raw_page, [tier = std::move(tier_keep), page_host_bytes](MultiParkedPage* p) noexcept {
          delete p;
          if (tier && tier->on_page_host_free) tier->on_page_host_free(page_host_bytes);
        });
  } else {
    if (cold_tier_ && cold_tier_->on_page_host_alloc) cold_tier_->on_page_host_alloc(page_host_bytes);
    rec = std::shared_ptr<MultiParkedPage>(page_raw.release());
  }

  detach_lex_index();
  std::vector<std::int32_t> created_df_tids;
  std::vector<std::int32_t> created_pl_tids;
  created_df_tids.reserve(rec->unique_token_ids.size());
  created_pl_tids.reserve(rec->unique_token_ids.size());
  bool inserted_logical = false;
  using LexIndexPtr = decltype(lex_index_.get());
  struct LexPrepGuard {
    LexIndexPtr lex = nullptr;
    std::vector<std::int32_t>* df_tids = nullptr;
    std::vector<std::int32_t>* pl_tids = nullptr;
    std::int64_t logical_key = 0;
    bool* inserted_log = nullptr;
    bool armed = true;
    ~LexPrepGuard() {
      if (!armed || !lex) return;
      if (inserted_log && *inserted_log) lex->logical_start_to_page_id.erase(logical_key);
      if (pl_tids) {
        for (std::int32_t t : *pl_tids) lex->posting_list.erase(t);
      }
      if (df_tids) {
        for (std::int32_t t : *df_tids) lex->token_df.erase(t);
      }
    }
  } lex_guard{lex_index_.get(), &created_df_tids, &created_pl_tids, rec->logical_start, &inserted_logical, true};

  for (std::int32_t tid : rec->unique_token_ids) {
    auto [dit, dins] = lex_index_->token_df.emplace(tid, 0u);
    if (dins) created_df_tids.push_back(tid);
    if (dit->second < 512u) {
      auto [pit, pins] = lex_index_->posting_list.emplace(tid, std::vector<int>{});
      if (pins) created_pl_tids.push_back(tid);
      reserve_geometric_plus_one(pit->second);
    }
  }
  auto [lit, lins] = lex_index_->logical_start_to_page_id.emplace(rec->logical_start, rec->page_id);
  inserted_logical = lins;

  // No-throw commit: every container slot and vector capacity is already reserved.
  lex_guard.armed = false;
  lit->second = rec->page_id;
  for (std::int32_t tid : rec->unique_token_ids) {
    const std::uint32_t df = ++lex_index_->token_df.find(tid)->second;
    if (df <= 512u) {
      lex_index_->posting_list.find(tid)->second.push_back(rec->page_id);
    } else if (df == 513u) {
      lex_index_->posting_list.erase(tid);
    }
  }
  for (int sb = 0; sb < n_sub; ++sb) {
    const std::uint16_t* src = rec->k_centroid_fp16.data() + static_cast<std::size_t>(sb) * sub_stride;
    for (std::size_t idx = 0; idx < sub_stride; ++idx) {
      const double v = double(fp16_bits_to_f32(src[idx]));
      bg_k_sum_[idx] += v;
      bg_k_sq_sum_[idx] += v * v;
    }
  }
  total_sub_blocks_ += static_cast<std::uint64_t>(n_sub);
  const int out_page_id = rec->page_id;
  pages_.push_back(std::move(rec));
  used_bytes_ += page_host_bytes;
  if (placed_external) used_external_bytes_ += std::uint64_t(total_payload);
  total_tokens_ += n_tokens;
  return out_page_id;
}

int DeepMetalMultiStore::park_page_prepacked_external(std::int64_t logical_start, int n_tokens,
                                                      std::shared_ptr<void> external_payload,
                                                      std::size_t external_payload_bytes,
                                                      std::uint32_t payload_crc32c,
                                                      std::vector<std::uint16_t> k_centroid_fp16,
                                                      double thermal_score,
                                                      const std::vector<std::int32_t>* page_token_ids) {
  if (n_tokens <= 0 || !external_payload) return -1;
  const int L = geom_.num_full_layers;
  const std::size_t q4_row = geom_.q4_row_bytes();
  const std::size_t aux_row = geom_.aux_q4_row_bytes();
  const std::size_t k_section = static_cast<std::size_t>(L) * static_cast<std::size_t>(n_tokens) * q4_row;
  const std::size_t v_section = geom_.mla_shared_kv ? 0u : k_section;
  const std::size_t aux_section = static_cast<std::size_t>(L) * static_cast<std::size_t>(n_tokens) * aux_row;
  const std::size_t expected_payload = k_section + v_section + aux_section;
  const int n_sub = (n_tokens + geom_.sub_block_tokens - 1) / geom_.sub_block_tokens;
  const std::size_t sub_stride = geom_.sub_stride();
  const std::size_t expected_centroids = static_cast<std::size_t>(n_sub) * sub_stride;
  if (external_payload_bytes != expected_payload || k_centroid_fp16.size() != expected_centroids) {
    return -1;
  }

  std::vector<std::int32_t> uniq_toks;
  if (page_token_ids && !page_token_ids->empty()) {
    uniq_toks = *page_token_ids;
    std::sort(uniq_toks.begin(), uniq_toks.end());
    uniq_toks.erase(std::unique(uniq_toks.begin(), uniq_toks.end()), uniq_toks.end());
  }
  const std::uint64_t page_host_bytes =
      std::uint64_t(expected_centroids) * sizeof(std::uint16_t) +
      std::uint64_t(uniq_toks.size()) * sizeof(std::int32_t);
  if (used_bytes_ + page_host_bytes > max_ram_bytes_) return -1;

  auto page_raw = std::make_unique<MultiParkedPage>();
  page_raw->page_id = static_cast<int>(pages_.size());
  page_raw->logical_start = logical_start;
  page_raw->logical_end = logical_start + n_tokens;
  page_raw->n_tokens = n_tokens;
  page_raw->thermal_score = thermal_score;
  page_raw->payload_crc32c = payload_crc32c;
  page_raw->n_sub_blocks = n_sub;
  page_raw->k_centroid_fp16 = std::move(k_centroid_fp16);
  page_raw->unique_token_ids = std::move(uniq_toks);
  page_raw->external_payload = std::move(external_payload);
  page_raw->external_payload_bytes = external_payload_bytes;
  page_raw->host_ram_bytes = page_host_bytes;

  std::array<double, kCoarseBins> coarse_acc{};
  std::array<int, kCoarseBins> coarse_cnt{};
  for (int sb = 0; sb < n_sub; ++sb) {
    const std::uint16_t* src = page_raw->k_centroid_fp16.data() + static_cast<std::size_t>(sb) * sub_stride;
    for (std::size_t idx = 0; idx < sub_stride; ++idx) {
      const double v = double(fp16_bits_to_f32(src[idx]));
      const std::size_t bin = (idx * kCoarseBins) / sub_stride;
      coarse_acc[bin] += v;
      coarse_cnt[bin] += 1;
    }
  }
  for (int bi = 0; bi < kCoarseBins; ++bi) {
    const double avg = (coarse_cnt[static_cast<std::size_t>(bi)] > 0)
                           ? (coarse_acc[static_cast<std::size_t>(bi)] / double(coarse_cnt[static_cast<std::size_t>(bi)]))
                           : 0.0;
    page_raw->coarse_k_fp16[static_cast<std::size_t>(bi)] = f32_to_fp16_bits(float(avg));
  }

  reserve_geometric_plus_one(pages_);
  std::shared_ptr<MultiParkedPage> rec;
  if (cold_tier_ && cold_tier_->on_page_host_free) {
    auto tier_keep = cold_tier_;
    if (tier_keep->on_page_host_alloc) tier_keep->on_page_host_alloc(page_host_bytes);
    // Release unique_ptr BEFORE calling shared_ptr(raw, deleter): if control-block allocation throws,
    // shared_ptr invokes deleter(raw) once (deleting raw and calling on_page_host_free).
    MultiParkedPage* raw_page = page_raw.release();
    rec = std::shared_ptr<MultiParkedPage>(
        raw_page, [tier = std::move(tier_keep), page_host_bytes](MultiParkedPage* p) noexcept {
          delete p;
          if (tier && tier->on_page_host_free) tier->on_page_host_free(page_host_bytes);
        });
  } else {
    if (cold_tier_ && cold_tier_->on_page_host_alloc) cold_tier_->on_page_host_alloc(page_host_bytes);
    rec = std::shared_ptr<MultiParkedPage>(page_raw.release());
  }

  detach_lex_index();
  std::vector<std::int32_t> created_df_tids;
  std::vector<std::int32_t> created_pl_tids;
  created_df_tids.reserve(rec->unique_token_ids.size());
  created_pl_tids.reserve(rec->unique_token_ids.size());
  bool inserted_logical = false;
  using LexIndexPtr = decltype(lex_index_.get());
  struct LexPrepGuard {
    LexIndexPtr lex = nullptr;
    std::vector<std::int32_t>* df_tids = nullptr;
    std::vector<std::int32_t>* pl_tids = nullptr;
    std::int64_t logical_key = 0;
    bool* inserted_log = nullptr;
    bool armed = true;
    ~LexPrepGuard() {
      if (!armed || !lex) return;
      if (inserted_log && *inserted_log) lex->logical_start_to_page_id.erase(logical_key);
      if (pl_tids) {
        for (std::int32_t t : *pl_tids) lex->posting_list.erase(t);
      }
      if (df_tids) {
        for (std::int32_t t : *df_tids) lex->token_df.erase(t);
      }
    }
  } lex_guard{lex_index_.get(), &created_df_tids, &created_pl_tids, rec->logical_start, &inserted_logical, true};

  for (std::int32_t tid : rec->unique_token_ids) {
    auto [dit, dins] = lex_index_->token_df.emplace(tid, 0u);
    if (dins) created_df_tids.push_back(tid);
    if (dit->second < 512u) {
      auto [pit, pins] = lex_index_->posting_list.emplace(tid, std::vector<int>{});
      if (pins) created_pl_tids.push_back(tid);
      reserve_geometric_plus_one(pit->second);
    }
  }
  auto [lit, lins] = lex_index_->logical_start_to_page_id.emplace(rec->logical_start, rec->page_id);
  inserted_logical = lins;

  lex_guard.armed = false;
  lit->second = rec->page_id;
  for (std::int32_t tid : rec->unique_token_ids) {
    const std::uint32_t df = ++lex_index_->token_df.find(tid)->second;
    if (df <= 512u) {
      lex_index_->posting_list.find(tid)->second.push_back(rec->page_id);
    } else if (df == 513u) {
      lex_index_->posting_list.erase(tid);
    }
  }
  for (int sb = 0; sb < n_sub; ++sb) {
    const std::uint16_t* src = rec->k_centroid_fp16.data() + static_cast<std::size_t>(sb) * sub_stride;
    for (std::size_t idx = 0; idx < sub_stride; ++idx) {
      const double v = double(fp16_bits_to_f32(src[idx]));
      bg_k_sum_[idx] += v;
      bg_k_sq_sum_[idx] += v * v;
    }
  }
  total_sub_blocks_ += static_cast<std::uint64_t>(n_sub);
  const int out_page_id = rec->page_id;
  pages_.push_back(std::move(rec));
  used_bytes_ += page_host_bytes;
  used_external_bytes_ += std::uint64_t(external_payload_bytes);
  total_tokens_ += n_tokens;
  return out_page_id;
}

bool DeepMetalMultiStore::rehydrate_page_f32(int page_id,
                                             std::vector<std::vector<float>>& out_k_pre_rope,
                                             std::vector<std::vector<float>>& out_v,
                                             std::vector<std::vector<float>>* out_aux_idx_pre_rope) const {
  if (page_id < 0 || static_cast<std::size_t>(page_id) >= pages_.size()) return false;
  const auto& rec = *pages_[static_cast<std::size_t>(page_id)];
  auto fail_closed = [&]() -> bool {
    out_k_pre_rope.clear();
    out_v.clear();
    if (out_aux_idx_pre_rope) out_aux_idx_pre_rope->clear();
    return false;
  };

  std::vector<std::uint8_t> downloaded;
  const std::uint8_t* payload_data = nullptr;
  std::size_t payload_size = 0;
  if (rec.is_externally_backed()) {
    if (!cold_tier_ || !cold_tier_->download_payload) return fail_closed();
    downloaded.resize(rec.external_payload_bytes);
    if (!cold_tier_->download_payload(downloaded.data(), rec.external_payload.get(), downloaded.size())) {
      return fail_closed();
    }
    payload_data = downloaded.data();
    payload_size = downloaded.size();
  } else {
    payload_data = rec.q4_payload.data();
    payload_size = rec.q4_payload.size();
  }

  if (crc32c(payload_data, payload_size) != rec.payload_crc32c) {
    return fail_closed();
  }

  const int L = geom_.num_full_layers;
  const int kv_dim = geom_.kv_dim();
  const int aux_dim = geom_.aux_idx_dim;
  const std::size_t q4_row = geom_.q4_row_bytes();
  const std::size_t aux_row = geom_.aux_q4_row_bytes();
  const std::size_t k_section = static_cast<std::size_t>(L) * static_cast<std::size_t>(rec.n_tokens) * q4_row;
  const std::size_t v_section = geom_.mla_shared_kv ? 0u : k_section;

  out_k_pre_rope.resize(static_cast<std::size_t>(L));
  if (!geom_.mla_shared_kv) out_v.resize(static_cast<std::size_t>(L));
  else out_v.clear();
  if (out_aux_idx_pre_rope) {
    out_aux_idx_pre_rope->resize(aux_dim > 0 ? static_cast<std::size_t>(L) : 0u);
  }

  const bool use_h256 = geom_.hadamard_h256_kv;
  for (int l = 0; l < L; ++l) {
    auto& ko = out_k_pre_rope[static_cast<std::size_t>(l)];
    ko.resize(static_cast<std::size_t>(rec.n_tokens) * static_cast<std::size_t>(kv_dim));
    const std::uint8_t* ksrc =
        payload_data + static_cast<std::size_t>(l) * static_cast<std::size_t>(rec.n_tokens) * q4_row;
    for (int t = 0; t < rec.n_tokens; ++t) {
      float* dst = ko.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_dim);
      unpack_q4_0_vec(ksrc + static_cast<std::size_t>(t) * q4_row, kv_dim, dst);
      if (use_h256) fwht_256_blocks_inplace(dst, kv_dim);
    }
    if (!geom_.mla_shared_kv) {
      auto& vo = out_v[static_cast<std::size_t>(l)];
      vo.resize(static_cast<std::size_t>(rec.n_tokens) * static_cast<std::size_t>(kv_dim));
      const std::uint8_t* vsrc = payload_data + k_section +
                                 static_cast<std::size_t>(l) * static_cast<std::size_t>(rec.n_tokens) * q4_row;
      for (int t = 0; t < rec.n_tokens; ++t) {
        float* dst = vo.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_dim);
        unpack_q4_0_vec(vsrc + static_cast<std::size_t>(t) * q4_row, kv_dim, dst);
        if (use_h256) fwht_256_blocks_inplace(dst, kv_dim);
      }
    }
    if (aux_dim > 0 && out_aux_idx_pre_rope) {
      auto& ao = (*out_aux_idx_pre_rope)[static_cast<std::size_t>(l)];
      ao.resize(static_cast<std::size_t>(rec.n_tokens) * static_cast<std::size_t>(aux_dim));
      const std::uint8_t* asrc = payload_data + k_section + v_section +
                                 static_cast<std::size_t>(l) * static_cast<std::size_t>(rec.n_tokens) * aux_row;
      for (int t = 0; t < rec.n_tokens; ++t) {
        unpack_q4_0_vec(asrc + static_cast<std::size_t>(t) * aux_row, aux_dim,
                        ao.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(aux_dim));
      }
    }
  }
  return true;
}

std::vector<MultiRetrievalHit> DeepMetalMultiStore::retrieve_top_k_v3(
    const std::vector<std::vector<float>>& q_pre_rope, int n_q_tokens, int top_k,
    const MultiRetrievalOptions& opts, const std::vector<std::int32_t>* query_token_ids,
    MultiRetrievalStats* out_stats, const std::vector<std::int64_t>* active_gap_next_starts) const {
  if (out_stats) *out_stats = MultiRetrievalStats{};
  if (n_q_tokens <= 0 || top_k <= 0 || pages_.empty()) return {};

  const int L = geom_.num_full_layers;
  const int nq = geom_.num_q_heads;
  const int nkv = geom_.num_kv_heads;
  const int hd = geom_.head_dim;
  const int gqa = geom_.gqa_group();
  const int kv_dim = geom_.kv_dim();
  const std::size_t sub_stride = geom_.sub_stride();
  const int d_begin = (opts.nope_only_scoring && geom_.rotary_dim > 0 && geom_.rotary_dim < hd) ? geom_.rotary_dim : 0;

  const double df_pow = (opts.idf_df_power > 0.0)
                            ? opts.idf_df_power
                            : (opts.inverse_sqrt_df_selectivity ? 0.5 : 0.0);
  auto idf_term_weight = [&](double n_docs, std::uint32_t df) -> double {
    const double base = std::log((1.0 + n_docs) / (1.0 + double(df)));
    if (base <= 0.0) return 0.0;
    if (df_pow <= 0.0) return base;
    if (df_pow == 0.5) return base / std::sqrt(double(df));
    if (df_pow == 1.0) return base / double(df);
    return base / std::pow(double(df), df_pow);
  };

  // 0. Causal rare-IDF query terms.
  std::vector<std::pair<std::int32_t, double>> q_idf_terms;
  std::vector<std::int32_t> uniq_q_sorted;
  double q_idf_norm = 0.0;
  if (query_token_ids && !query_token_ids->empty() && !lex_index_->token_df.empty() && opts.idf_weight > 0.0) {
    uniq_q_sorted = *query_token_ids;
    std::sort(uniq_q_sorted.begin(), uniq_q_sorted.end());
    uniq_q_sorted.erase(std::unique(uniq_q_sorted.begin(), uniq_q_sorted.end()), uniq_q_sorted.end());
    const double n_docs = double(pages_.size());
    const std::uint32_t max_df = std::max<std::uint32_t>(1u, std::uint32_t(pages_.size() / 2));
    for (std::int32_t tid : uniq_q_sorted) {
      auto it = lex_index_->token_df.find(tid);
      if (it == lex_index_->token_df.end() || it->second == 0 || it->second > max_df) continue;
      const double w = idf_term_weight(n_docs, it->second);
      if (w > 0.0) {
        q_idf_terms.emplace_back(tid, w);
        q_idf_norm += w;
      }
    }
  }

  // 1. GQA-pooled L2-normalized pre-RoPE query vectors: [n_q_tokens, sub_stride].
  std::vector<float> q_hat(static_cast<std::size_t>(n_q_tokens) * sub_stride, 0.0f);
  std::vector<float> pooled(static_cast<std::size_t>(hd), 0.0f);
  for (int l = 0; l < L; ++l) {
    if (static_cast<int>(q_pre_rope.size()) <= l) continue;
    const auto& ql = q_pre_rope[static_cast<std::size_t>(l)];
    if (ql.size() < static_cast<std::size_t>(n_q_tokens) * static_cast<std::size_t>(nq) * static_cast<std::size_t>(hd)) {
      continue;
    }
    for (int t = 0; t < n_q_tokens; ++t) {
      float* dst_l = q_hat.data() + static_cast<std::size_t>(t) * sub_stride +
                     static_cast<std::size_t>(l) * static_cast<std::size_t>(kv_dim);
      for (int g = 0; g < nkv; ++g) {
        double n2 = 0.0;
        for (int d = d_begin; d < hd; ++d) {
          double acc = 0.0;
          for (int r = 0; r < gqa; ++r) {
            const int h = g * gqa + r;
            acc += double(ql[(static_cast<std::size_t>(t) * static_cast<std::size_t>(nq) + static_cast<std::size_t>(h)) *
                                 static_cast<std::size_t>(hd) +
                             static_cast<std::size_t>(d)]);
          }
          const float v = float(acc / double(gqa));
          pooled[static_cast<std::size_t>(d)] = v;
          n2 += double(v) * double(v);
        }
        const float inv = (n2 > 1e-18) ? float(1.0 / std::sqrt(n2)) : 0.0f;
        float* dst_h = dst_l + static_cast<std::size_t>(g) * static_cast<std::size_t>(hd);
        for (int d = 0; d < d_begin; ++d) dst_h[d] = 0.0f;
        for (int d = d_begin; d < hd; ++d) dst_h[d] = pooled[static_cast<std::size_t>(d)] * inv;
      }
    }
  }

  // 2. Causal background mean & variance across parked sub-blocks.
  const bool use_bg = (total_sub_blocks_ >= 16);
  std::vector<float> bg_mean(sub_stride, 0.0f);
  std::vector<float> bg_sigma_sq(static_cast<std::size_t>(L) * static_cast<std::size_t>(nkv), 0.0f);
  if (use_bg) {
    const double inv_sb = 1.0 / double(total_sub_blocks_);
    for (int l = 0; l < L; ++l) {
      for (int g = 0; g < nkv; ++g) {
        double var_sum = 0.0;
        for (int d = d_begin; d < hd; ++d) {
          const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(kv_dim) +
                                  static_cast<std::size_t>(g) * static_cast<std::size_t>(hd) +
                                  static_cast<std::size_t>(d);
          const double m = bg_k_sum_[idx] * inv_sb;
          const double v = std::max(0.0, bg_k_sq_sum_[idx] * inv_sb - m * m);
          bg_mean[idx] = float(m);
          var_sum += v;
        }
        bg_sigma_sq[static_cast<std::size_t>(l) * static_cast<std::size_t>(nkv) + static_cast<std::size_t>(g)] =
            float(var_sum);
      }
    }
  }

  // 2b. Optional coarse shortlist when > coarse_scan_threshold pages.
  const std::size_t n_pages = pages_.size();
  std::vector<std::size_t> cand_indices;
  const bool use_coarse = (opts.coarse_scan_threshold > 0 && n_pages > static_cast<std::size_t>(opts.coarse_scan_threshold));
  if (use_coarse) {
    std::vector<std::uint8_t> in_cand(n_pages, 0);
    for (const auto& [tid, w] : q_idf_terms) {
      (void)w;
      auto pit = lex_index_->posting_list.find(tid);
      if (pit == lex_index_->posting_list.end()) continue;
      for (std::int32_t pid : pit->second) {
        if (pid >= 0 && static_cast<std::size_t>(pid) < n_pages && !in_cand[static_cast<std::size_t>(pid)]) {
          in_cand[static_cast<std::size_t>(pid)] = 1;
          cand_indices.push_back(static_cast<std::size_t>(pid));
        }
      }
    }
    std::array<float, kCoarseBins> q_coarse{};
    std::array<float, kCoarseBins> bg_coarse{};
    std::array<int, kCoarseBins> bin_cnt{};
    for (std::size_t idx = 0; idx < sub_stride; ++idx) {
      const std::size_t bin = (idx * kCoarseBins) / sub_stride;
      bg_coarse[bin] += bg_mean[idx];
      bin_cnt[bin] += 1;
    }
    for (int bi = 0; bi < kCoarseBins; ++bi) {
      if (bin_cnt[static_cast<std::size_t>(bi)] > 0) {
        bg_coarse[static_cast<std::size_t>(bi)] /= float(bin_cnt[static_cast<std::size_t>(bi)]);
      }
    }
    for (int t = 0; t < n_q_tokens; ++t) {
      const float* qt = q_hat.data() + static_cast<std::size_t>(t) * sub_stride;
      for (std::size_t idx = 0; idx < sub_stride; ++idx) {
        const std::size_t bin = (idx * kCoarseBins) / sub_stride;
        q_coarse[bin] += qt[idx];
      }
    }
    double qn2 = 0.0;
    for (float v : q_coarse) qn2 += double(v) * double(v);
    if (qn2 > 1e-18) {
      const float qinv = float(1.0 / std::sqrt(qn2));
      for (float& v : q_coarse) v *= qinv;
    }
    std::vector<std::pair<float, std::size_t>> cscores(n_pages);
    for (std::size_t pi = 0; pi < n_pages; ++pi) {
      const auto& p = *pages_[pi];
      if (p.n_sub_blocks <= 0) {
        cscores[pi] = {-1e9f, pi};
        continue;
      }
      float dot = 0.0f, kn2 = 0.0f;
      for (int bi = 0; bi < kCoarseBins; ++bi) {
        const float kc = fp16_bits_to_f32(p.coarse_k_fp16[static_cast<std::size_t>(bi)]) -
                         bg_coarse[static_cast<std::size_t>(bi)];
        dot += q_coarse[static_cast<std::size_t>(bi)] * kc;
        kn2 += kc * kc;
      }
      cscores[pi] = {(kn2 > 1e-18f) ? (dot / std::sqrt(kn2)) : -1e9f, pi};
    }
    const std::size_t take_c = std::min<std::size_t>(n_pages, static_cast<std::size_t>(std::max(top_k, opts.coarse_shortlist_k)));
    std::partial_sort(cscores.begin(), cscores.begin() + take_c, cscores.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });
    for (std::size_t i = 0; i < take_c; ++i) {
      const std::size_t pi = cscores[i].second;
      if (!in_cand[pi]) {
        in_cand[pi] = 1;
        cand_indices.push_back(pi);
      }
    }
    std::sort(cand_indices.begin(), cand_indices.end());
  } else {
    cand_indices.resize(n_pages);
    std::iota(cand_indices.begin(), cand_indices.end(), 0);
  }

  // 3. Parallel exact fine scoring across cand_indices.
  const std::size_t n_cand = cand_indices.size();
  std::vector<MultiRetrievalHit> scored(n_cand);
  std::vector<double> fine_kv(n_cand, 0.0);
  std::vector<std::uint8_t> valid(n_cand, 0);
  const int k_focus = std::min<int>(8, n_q_tokens);
  const double inv_total_heads = 1.0 / double(L * nkv);

  const auto& f16_lut = fp16_to_f32_lut();
  const float* bg_mean_ptr = bg_mean.data();
  const float* bg_sig_ptr = bg_sigma_sq.data();
  auto worker = [&](std::size_t c_begin, std::size_t c_end) {
    std::vector<double> best_t(static_cast<std::size_t>(n_q_tokens), -1e9);
    std::vector<float> k_norm(sub_stride, 0.0f);
    float* kn_ptr = k_norm.data();
    for (std::size_t ci = c_begin; ci < c_end; ++ci) {
      const std::size_t pi = cand_indices[ci];
      const auto& p = *pages_[pi];
      if (p.n_sub_blocks <= 0) continue;
      std::fill(best_t.begin(), best_t.end(), -1e9);
      for (int sb = 0; sb < p.n_sub_blocks; ++sb) {
        const std::uint16_t* sb_src = p.k_centroid_fp16.data() + static_cast<std::size_t>(sb) * sub_stride;
        for (int l = 0; l < L; ++l) {
          const std::size_t l_off = static_cast<std::size_t>(l) * static_cast<std::size_t>(kv_dim);
          for (int g = 0; g < nkv; ++g) {
            const std::size_t h_off = l_off + static_cast<std::size_t>(g) * static_cast<std::size_t>(hd);
            float* dst_h = kn_ptr + h_off;
            const std::uint16_t* src_h = sb_src + h_off;
            const float* bg_h = bg_mean_ptr + h_off;
            float n2 = 0.0f;
            for (int d = 0; d < d_begin; ++d) dst_h[d] = 0.0f;
            for (int d = d_begin; d < hd; ++d) {
              const float kc = f16_lut[src_h[d]] - bg_h[d];
              dst_h[d] = kc;
              n2 += kc * kc;
            }
            const float denom =
                n2 + bg_sig_ptr[static_cast<std::size_t>(l) * static_cast<std::size_t>(nkv) + static_cast<std::size_t>(g)] +
                1e-12f;
            const float inv = (n2 > 1e-18f) ? (1.0f / std::sqrt(denom)) : 0.0f;
            for (int d = d_begin; d < hd; ++d) dst_h[d] *= inv;
          }
        }
        int t = 0;
        for (; t + 3 < n_q_tokens; t += 4) {
          const float* qt0 = q_hat.data() + static_cast<std::size_t>(t + 0) * sub_stride;
          const float* qt1 = q_hat.data() + static_cast<std::size_t>(t + 1) * sub_stride;
          const float* qt2 = q_hat.data() + static_cast<std::size_t>(t + 2) * sub_stride;
          const float* qt3 = q_hat.data() + static_cast<std::size_t>(t + 3) * sub_stride;
          float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          for (std::size_t idx = 0; idx < sub_stride; ++idx) {
            const float kv = kn_ptr[idx];
            a0 += qt0[idx] * kv;
            a1 += qt1[idx] * kv;
            a2 += qt2[idx] * kv;
            a3 += qt3[idx] * kv;
          }
          const double s0 = double(a0) * inv_total_heads;
          const double s1 = double(a1) * inv_total_heads;
          const double s2 = double(a2) * inv_total_heads;
          const double s3 = double(a3) * inv_total_heads;
          if (s0 > best_t[static_cast<std::size_t>(t + 0)]) best_t[static_cast<std::size_t>(t + 0)] = s0;
          if (s1 > best_t[static_cast<std::size_t>(t + 1)]) best_t[static_cast<std::size_t>(t + 1)] = s1;
          if (s2 > best_t[static_cast<std::size_t>(t + 2)]) best_t[static_cast<std::size_t>(t + 2)] = s2;
          if (s3 > best_t[static_cast<std::size_t>(t + 3)]) best_t[static_cast<std::size_t>(t + 3)] = s3;
        }
        for (; t < n_q_tokens; ++t) {
          const float* qt = q_hat.data() + static_cast<std::size_t>(t) * sub_stride;
          float acc = 0.0f;
          for (std::size_t idx = 0; idx < sub_stride; ++idx) acc += qt[idx] * kn_ptr[idx];
          const double sim = double(acc) * inv_total_heads;
          if (sim > best_t[static_cast<std::size_t>(t)]) best_t[static_cast<std::size_t>(t)] = sim;
        }
      }
      std::partial_sort(best_t.begin(), best_t.begin() + k_focus, best_t.end(), std::greater<double>());
      double kv_cos = 0.0;
      for (int i = 0; i < k_focus; ++i) kv_cos += best_t[static_cast<std::size_t>(i)];
      kv_cos /= double(k_focus);

      double idf_score = 0.0;
      if (q_idf_norm > 1e-12 && !p.unique_token_ids.empty()) {
        double matched_w = 0.0;
        for (const auto& [tid, w] : q_idf_terms) {
          if (std::binary_search(p.unique_token_ids.begin(), p.unique_token_ids.end(), tid)) matched_w += w;
        }
        idf_score = matched_w / q_idf_norm;
      }
      MultiRetrievalHit h;
      h.page_id = p.page_id;
      h.logical_start = p.logical_start;
      h.logical_end = p.logical_end;
      h.kv_score = kv_cos;
      h.idf_score = idf_score;
      h.final_score = kv_cos + opts.idf_weight * idf_score;
      h.hop_pass = 1;
      scored[ci] = h;
      fine_kv[ci] = kv_cos;
      valid[ci] = 1;
    }
  };

  const unsigned hw = std::thread::hardware_concurrency();
  const std::size_t n_threads =
      (n_cand >= 64) ? std::min<std::size_t>(n_cand, std::max<std::size_t>(1, std::min<std::size_t>(16, hw ? hw : 8)))
                     : 1;
  if (n_threads <= 1) {
    worker(0, n_cand);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    const std::size_t stride = (n_cand + n_threads - 1) / n_threads;
    for (std::size_t ti = 0; ti < n_threads; ++ti) {
      const std::size_t b = ti * stride;
      const std::size_t e = std::min(n_cand, b + stride);
      if (b < e) pool.emplace_back(worker, b, e);
    }
    for (auto& th : pool) th.join();
  }

  std::vector<MultiRetrievalHit> hits;
  hits.reserve(n_cand);
  for (std::size_t ci = 0; ci < n_cand; ++ci) {
    if (valid[ci]) hits.push_back(scored[ci]);
  }
  std::stable_sort(hits.begin(), hits.end(), [](const MultiRetrievalHit& a, const MultiRetrievalHit& b) {
    if (a.final_score != b.final_score) return a.final_score > b.final_score;
    return a.page_id < b.page_id;
  });

  // 3b. Series-C Build 2/3 general score-knee distractor pruning (drops weak low-IDF padding pages below
  //     min_idf_ratio * peak_idf so sibling distractors cannot flood context or poison Pass-2 bridging).
  if (opts.min_idf_ratio > 0.0 && !hits.empty()) {
    double peak_idf = 0.0;
    const int scan_n = std::min<int>(top_k, static_cast<int>(hits.size()));
    for (int i = 0; i < scan_n; ++i) {
      peak_idf = std::max(peak_idf, hits[static_cast<std::size_t>(i)].idf_score);
    }
    if (peak_idf >= 0.20) {
      const double floor_idf = opts.min_idf_ratio * peak_idf;
      std::vector<MultiRetrievalHit> pruned;
      pruned.reserve(static_cast<std::size_t>(scan_n));
      for (int i = 0; i < static_cast<int>(hits.size()) && static_cast<int>(pruned.size()) < top_k; ++i) {
        const auto& h = hits[static_cast<std::size_t>(i)];
        if (i == 0 || h.idf_score >= floor_idf) pruned.push_back(h);
      }
      hits = std::move(pruned);
    }
  }

  // 4. General 2-hop rare-IDF bridge expansion from surviving Pass-1 pages.
  if (opts.two_hop_bridge && !hits.empty() && top_k > 1 && !lex_index_->token_df.empty()) {
    const int k1 = (opts.two_hop_pass1_k > 0) ? std::min(top_k, opts.two_hop_pass1_k) : std::max(2, top_k / 2);
    const int take_p1 = std::min<int>(k1, static_cast<int>(hits.size()));
    const int k2 = top_k - take_p1;
    if (k2 > 0) {
      std::vector<MultiRetrievalHit> pass1(hits.begin(), hits.begin() + take_p1);
      std::vector<std::uint8_t> picked(n_pages, 0);
      for (const auto& h : pass1) {
        if (h.page_id >= 0 && static_cast<std::size_t>(h.page_id) < n_pages) picked[static_cast<std::size_t>(h.page_id)] = 1;
      }
      const double n_docs = double(n_pages);
      const std::uint32_t max_bridge_df = std::max<std::uint32_t>(8u, std::uint32_t(n_pages / 1000u));
      std::unordered_map<std::int32_t, double> bridge_w_map;
      for (const auto& h : pass1) {
        const auto& rec = *pages_[static_cast<std::size_t>(h.page_id)];
        for (std::int32_t tid : rec.unique_token_ids) {
          if (!uniq_q_sorted.empty() && std::binary_search(uniq_q_sorted.begin(), uniq_q_sorted.end(), tid)) continue;
          auto it = lex_index_->token_df.find(tid);
          if (it == lex_index_->token_df.end() || it->second < 2u || it->second > max_bridge_df) continue;
          const double w = idf_term_weight(n_docs, it->second);
          if (w > 0.0) bridge_w_map[tid] = std::max(bridge_w_map[tid], w);
        }
      }
      std::vector<std::pair<std::int32_t, double>> bridge_terms(bridge_w_map.begin(), bridge_w_map.end());
      std::sort(bridge_terms.begin(), bridge_terms.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
      });
      if (bridge_terms.size() > 32) bridge_terms.resize(32);
      double bridge_norm = 0.0;
      for (const auto& [tid, w] : bridge_terms) {
        (void)tid;
        bridge_norm += w;
      }
      if (bridge_norm > 1e-12) {
        std::unordered_map<int, double> page_kv;
        page_kv.reserve(n_cand);
        for (std::size_t ci = 0; ci < n_cand; ++ci) {
          if (valid[ci]) page_kv[scored[ci].page_id] = fine_kv[ci];
        }
        std::vector<std::size_t> b_cands;
        std::vector<std::uint8_t> seen(n_pages, 0);
        for (const auto& [tid, w] : bridge_terms) {
          (void)w;
          auto pit = lex_index_->posting_list.find(tid);
          if (pit != lex_index_->posting_list.end()) {
            for (std::int32_t pid : pit->second) {
              if (pid >= 0 && static_cast<std::size_t>(pid) < n_pages && !picked[static_cast<std::size_t>(pid)] &&
                  !seen[static_cast<std::size_t>(pid)]) {
                seen[static_cast<std::size_t>(pid)] = 1;
                b_cands.push_back(static_cast<std::size_t>(pid));
              }
            }
          } else {
            for (std::size_t pi = 0; pi < n_pages; ++pi) {
              if (!picked[pi] && !seen[pi] &&
                  std::binary_search(pages_[pi]->unique_token_ids.begin(), pages_[pi]->unique_token_ids.end(), tid)) {
                seen[pi] = 1;
                b_cands.push_back(pi);
              }
            }
          }
        }
        std::vector<MultiRetrievalHit> pass2;
        pass2.reserve(b_cands.size());
        for (std::size_t pi : b_cands) {
          const auto& p = *pages_[pi];
          if (p.n_sub_blocks <= 0) continue;
          double matched_w = 0.0;
          for (const auto& [tid, w] : bridge_terms) {
            if (std::binary_search(p.unique_token_ids.begin(), p.unique_token_ids.end(), tid)) matched_w += w;
          }
          const double b_idf = matched_w / bridge_norm;
          if (opts.min_idf_ratio > 0.0 && b_idf < opts.min_idf_ratio) continue;
          const double kv_c = page_kv.count(p.page_id) ? page_kv[p.page_id] : 0.0;
          MultiRetrievalHit h;
          h.page_id = p.page_id;
          h.logical_start = p.logical_start;
          h.logical_end = p.logical_end;
          h.kv_score = kv_c;
          h.idf_score = b_idf;
          h.final_score = 0.5 * kv_c + std::max(0.6, opts.idf_weight) * b_idf;
          h.hop_pass = 2;
          pass2.push_back(h);
        }
        std::stable_sort(pass2.begin(), pass2.end(), [](const MultiRetrievalHit& a, const MultiRetrievalHit& b) {
          if (a.final_score != b.final_score) return a.final_score > b.final_score;
          return a.page_id < b.page_id;
        });
        for (int i = 0; i < std::min<int>(k2, static_cast<int>(pass2.size())); ++i) {
          picked[static_cast<std::size_t>(pass2[static_cast<std::size_t>(i)].page_id)] = 1;
          pass1.push_back(pass2[static_cast<std::size_t>(i)]);
        }
      }
      for (const auto& h : hits) {
        if (static_cast<int>(pass1.size()) >= top_k) break;
        if (h.page_id >= 0 && static_cast<std::size_t>(h.page_id) < n_pages &&
            !picked[static_cast<std::size_t>(h.page_id)]) {
          picked[static_cast<std::size_t>(h.page_id)] = 1;
          pass1.push_back(h);
        }
      }
      hits = std::move(pass1);
    }
  }

  if (static_cast<int>(hits.size()) > top_k) hits.resize(static_cast<std::size_t>(top_k));
  const int primary_count = static_cast<int>(hits.size());
  int cont_count = 0;

  // 5. General contiguous O(1) P -> P+1 continuation halo (Build 3 ab6a10c0 priority invariant:
  //    primary/bridge hits' own P+1 continuations strictly precede active-VRAM gap continuations).
  if (opts.continuation_halo_pages > 0 &&
      (!hits.empty() || (active_gap_next_starts && !active_gap_next_starts->empty()))) {
    const int cap = (opts.max_rehydrate_pages > 0) ? opts.max_rehydrate_pages
                                                   : (top_k * (1 + opts.continuation_halo_pages));
    std::vector<std::uint8_t> in_out(n_pages, 0);
    for (const auto& h : hits) {
      if (h.page_id >= 0 && static_cast<std::size_t>(h.page_id) < n_pages) in_out[static_cast<std::size_t>(h.page_id)] = 1;
    }
    auto append_cont_from = [&](std::int64_t next_ls, double parent_score) {
      for (int step = 0; step < opts.continuation_halo_pages && static_cast<int>(hits.size()) < cap; ++step) {
        const int next_pid = find_page_by_logical_start(next_ls);
        if (next_pid < 0 || static_cast<std::size_t>(next_pid) >= n_pages) break;
        const auto& np = *pages_[static_cast<std::size_t>(next_pid)];
        next_ls = np.logical_end;
        if (in_out[static_cast<std::size_t>(next_pid)] || np.n_sub_blocks <= 0) continue;
        MultiRetrievalHit ch;
        ch.page_id = np.page_id;
        ch.logical_start = np.logical_start;
        ch.logical_end = np.logical_end;
        ch.kv_score = 0.0;
        ch.idf_score = 0.0;
        ch.final_score = parent_score;
        ch.hop_pass = 3;
        in_out[static_cast<std::size_t>(next_pid)] = 1;
        hits.push_back(ch);
        ++cont_count;
      }
    };
    const std::size_t n_prim = hits.size();
    for (std::size_t i = 0; i < n_prim && static_cast<int>(hits.size()) < cap; ++i) {
      if (hits[i].hop_pass == 3) continue;
      append_cont_from(hits[i].logical_end, hits[i].final_score);
    }
    const double base_gap_score = hits.empty() ? 1.0 : hits.front().final_score;
    if (active_gap_next_starts) {
      for (std::int64_t next_ls : *active_gap_next_starts) {
        if (static_cast<int>(hits.size()) >= cap) break;
        append_cont_from(next_ls, base_gap_score);
      }
    }
  }

  if (out_stats) {
    out_stats->used_coarse_shortlist = use_coarse;
    out_stats->pages_total = n_pages;
    out_stats->candidates_scored = n_cand;
    out_stats->primary_hits = primary_count;
    out_stats->continuation_hits = cont_count;
  }
  return hits;
}

}  // namespace ingine::thermal_multi
