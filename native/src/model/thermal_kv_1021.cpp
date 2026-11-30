#include "model/thermal_kv_1021.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <limits>
#include <numeric>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace ingine::model::thermal1021 {

namespace {

bool pwrite_all(int fd, const void* buf, std::size_t len, std::int64_t offset) noexcept {
  const auto* p = static_cast<const std::uint8_t*>(buf);
  std::size_t done = 0;
  while (done < len) {
    const ssize_t w = ::pwrite(fd, p + done, len - done, static_cast<off_t>(offset + std::int64_t(done)));
    if (w > 0) {
      done += std::size_t(w);
    } else if (w < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

bool pread_all(int fd, void* buf, std::size_t len, std::int64_t offset) noexcept {
  auto* p = static_cast<std::uint8_t*>(buf);
  std::size_t done = 0;
  while (done < len) {
    const ssize_t r = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + std::int64_t(done)));
    if (r > 0) {
      done += std::size_t(r);
    } else if (r < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

// ---- Castagnoli CRC32C (poly 0x82F63B78) ----
const std::array<std::uint32_t, 256>& crc32c_table() noexcept {
  static const std::array<std::uint32_t, 256> tbl = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();
  return tbl;
}

// ---- Exact FIPS 180-4 SHA-256 ----
static inline std::uint32_t sha256_rotr(std::uint32_t x, std::uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

using Sha256Ctx = Sha256Hasher;

bool is_lower_hex64(const std::string& s) noexcept {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool is_nonempty_trimmed(const std::string& s) noexcept {
  for (char c : s) {
    if (c != ' ' && c != '\t' && c != '\n' && c != '\r') return true;
  }
  return false;
}

std::uint64_t splitmix64(std::uint64_t& x) noexcept {
  std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

double uniform_open01(std::uint64_t& state) noexcept {
  const std::uint64_t v = splitmix64(state) >> 11;  // 53 bits
  return (double(v) + 0.5) * (1.0 / 9007199254740992.0);
}

double normal01(std::uint64_t& state) noexcept {
  const double u1 = uniform_open01(state);
  const double u2 = uniform_open01(state);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
}

void append_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

void append_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

void append_bytes(std::vector<std::uint8_t>& out, const void* p, std::size_t n) {
  append_u64(out, std::uint64_t(n));
  if (n > 0) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    out.insert(out.end(), b, b + n);
  }
}

void append_str(std::vector<std::uint8_t>& out, const std::string& s) { append_bytes(out, s.data(), s.size()); }

bool read_u32(const std::vector<std::uint8_t>& in, std::size_t& pos, std::uint32_t& v) {
  if (pos + 4 > in.size()) return false;
  v = 0;
  for (int i = 0; i < 4; ++i) v |= (std::uint32_t(in[pos++]) << (8 * i));
  return true;
}

bool read_u64(const std::vector<std::uint8_t>& in, std::size_t& pos, std::uint64_t& v) {
  if (pos + 8 > in.size()) return false;
  v = 0;
  for (int i = 0; i < 8; ++i) v |= (std::uint64_t(in[pos++]) << (8 * i));
  return true;
}

bool read_bytes(const std::vector<std::uint8_t>& in, std::size_t& pos, std::vector<std::uint8_t>& dst) {
  std::uint64_t n = 0;
  if (!read_u64(in, pos, n) || n > in.size() - pos) return false;
  dst.assign(in.begin() + std::ptrdiff_t(pos), in.begin() + std::ptrdiff_t(pos + n));
  pos += std::size_t(n);
  return true;
}

bool read_str(const std::vector<std::uint8_t>& in, std::size_t& pos, std::string& dst) {
  std::uint64_t n = 0;
  if (!read_u64(in, pos, n) || n > in.size() - pos) return false;
  dst.assign(reinterpret_cast<const char*>(in.data() + pos), std::size_t(n));
  pos += std::size_t(n);
  return true;
}

std::string compute_basis_sha256(int dim, int rank, int forbidden_coord, int hook_visit, const std::string& space_tag,
                                 RepulsorControlKind kind, const std::vector<double>& mu_good,
                                 const std::vector<double>& u_bad) {
  Sha256Ctx ctx;
  ctx.update(&dim, sizeof(dim));
  ctx.update(&rank, sizeof(rank));
  ctx.update(&forbidden_coord, sizeof(forbidden_coord));
  ctx.update(&hook_visit, sizeof(hook_visit));
  ctx.update(space_tag.data(), space_tag.size());
  const auto k = static_cast<std::uint8_t>(kind);
  ctx.update(&k, sizeof(k));
  if (!mu_good.empty()) ctx.update(mu_good.data(), mu_good.size() * sizeof(double));
  if (!u_bad.empty()) ctx.update(u_bad.data(), u_bad.size() * sizeof(double));
  return ctx.final_hex();
}

// Orthonormalize `rows` (each of length `dim`, zeroing `forbidden_coord`) via double Modified Gram-Schmidt.
// Drops near-zero rows (< 1e-12) and returns surviving orthonormal basis rows.
std::vector<std::vector<double>> mgs_orthonormalize(std::vector<std::vector<double>> rows, int dim,
                                                    int forbidden_coord) {
  std::vector<std::vector<double>> basis;
  for (auto& v : rows) {
    if (int(v.size()) != dim) continue;
    if (forbidden_coord >= 0 && forbidden_coord < dim) v[std::size_t(forbidden_coord)] = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& q : basis) {
        double dot = 0.0;
        for (int c = 0; c < dim; ++c) dot += v[std::size_t(c)] * q[std::size_t(c)];
        for (int c = 0; c < dim; ++c) v[std::size_t(c)] -= dot * q[std::size_t(c)];
      }
      if (forbidden_coord >= 0 && forbidden_coord < dim) v[std::size_t(forbidden_coord)] = 0.0;
    }
    double norm2 = 0.0;
    for (int c = 0; c < dim; ++c) norm2 += v[std::size_t(c)] * v[std::size_t(c)];
    if (norm2 > 1e-24) {
      const double inv = 1.0 / std::sqrt(norm2);
      for (int c = 0; c < dim; ++c) v[std::size_t(c)] *= inv;
      basis.push_back(std::move(v));
    }
  }
  return basis;
}

}  // namespace

const char* arm_name(CompactionArm arm) noexcept {
  switch (arm) {
    case CompactionArm::DenseReference: return "C0_DenseReference";
    case CompactionArm::Fifo: return "Arm1_FIFO";
    case CompactionArm::H2oSnapKv: return "Arm2_H2O_SnapKV";
    case CompactionArm::ThermalLedgerDeepMetal: return "Arm3_Thermal_Ledger_DeepMetal";
    case CompactionArm::FullThermalRepulsor: return "Arm4_Full_Thermal_Repulsor";
    case CompactionArm::FullRandomControl: return "Arm4_MatchedRandomControl";
    case CompactionArm::HostOffloadFifoCentroid: return "B1_HostOffload_FIFO_Centroid";
    case CompactionArm::ThermalDeepMetalNoLedger: return "B1b_Thermal_DeepMetal_NoLedger";
    case CompactionArm::TextChunkBm25Rag: return "B2_TextChunk_BM25_RAG";
  }
  return "UnknownArm";
}

const char* kv_format_name(ActiveKvFormat fmt) noexcept {
  switch (fmt) {
    case ActiveKvFormat::BF16: return "bf16";
    case ActiveKvFormat::FP8: return "fp8_e4m3";
    case ActiveKvFormat::Q4_0: return "q4_0";
  }
  return "unknown";
}

const char* storage_action_name(StorageAction a) noexcept {
  switch (a) {
    case StorageAction::HotVram: return "HOT_VRAM";
    case StorageAction::WarmHostRamPark: return "WARM_HOST_RAM_PARK";
    case StorageAction::FlatLedgerEvict: return "FLAT_LEDGER_EVICT";
    case StorageAction::RepulsorSuppressPark: return "REPULSOR_SUPPRESS_PARK";
    case StorageAction::UnresolvedRetainOrPark: return "UNRESOLVED_RETAIN_OR_PARK";
    case StorageAction::EvictDiscard: return "EVICT_DISCARD";
  }
  return "UNKNOWN";
}

const char* repulsor_control_name(RepulsorControlKind kind) noexcept {
  switch (kind) {
    case RepulsorControlKind::Disabled: return "disabled";
    case RepulsorControlKind::Fitted: return "fitted";
    case RepulsorControlKind::MatchedRandom: return "matched_random";
  }
  return "unknown";
}

std::uint64_t global_kv_bytes_per_token(ActiveKvFormat fmt) noexcept {
  switch (fmt) {
    case ActiveKvFormat::BF16: return std::uint64_t(kNumFullVisits) * 2ULL * std::uint64_t(kKvDim) * 2ULL;       // 32768
    case ActiveKvFormat::FP8: return std::uint64_t(kNumFullVisits) * 2ULL * std::uint64_t(kKvDim) * 1ULL;        // 16384
    case ActiveKvFormat::Q4_0: return std::uint64_t(kNumFullVisits) * 2ULL * std::uint64_t(kQ4RowBytes);         //  9216
  }
  return 16384ULL;
}

MemoryFootprint compute_memory_footprint(std::int64_t logical_tokens, std::int64_t active_vram_tokens,
                                         std::int64_t parked_ram_tokens, std::int64_t ledger_evicted_tokens,
                                         ActiveKvFormat vram_fmt, int micro_page_tokens,
                                         std::int64_t allocated_state_cap_tokens) {
  MemoryFootprint mf;
  mf.logical_tokens = std::max<std::int64_t>(0, logical_tokens);
  mf.active_vram_tokens = std::max<std::int64_t>(0, active_vram_tokens);
  mf.allocated_state_cap_tokens = allocated_state_cap_tokens >= 0
                                      ? std::max<std::int64_t>(mf.active_vram_tokens, allocated_state_cap_tokens)
                                      : mf.active_vram_tokens;
  mf.parked_ram_tokens = std::max<std::int64_t>(0, parked_ram_tokens);
  mf.ledger_evicted_tokens = std::max<std::int64_t>(0, ledger_evicted_tokens);
  mf.vram_fmt = vram_fmt;
  // 40 SWA visits * 1024 window * 1024 KV_DIM * 2B (ActT) * 2 (K+V) + 40 * 1024 * 8B (ring_pos) = 168,099,840 B
  mf.swa_vram_bytes = std::uint64_t(kNumSlidingVisits) * std::uint64_t(kSlidingWindow) *
                          (std::uint64_t(kKvDim) * 2ULL * 2ULL + sizeof(std::int64_t));
  // 48 visits * 3 lag taps * (2 * 1024 + 2 * 2304) * 4B FP32 = 3,833,856 B
  mf.conv_state_vram_bytes =
      std::uint64_t(kNumVisits) * 3ULL * (2ULL * std::uint64_t(kKvDim) + 2ULL * std::uint64_t(kHidden)) * sizeof(float);
  const std::uint64_t bpt = global_kv_bytes_per_token(vram_fmt);
  mf.global_vram_bytes = std::uint64_t(mf.active_vram_tokens) * bpt;
  mf.total_kv_vram_bytes = mf.swa_vram_bytes + mf.global_vram_bytes;
  mf.allocated_global_vram_bytes = std::uint64_t(mf.allocated_state_cap_tokens) * bpt;
  mf.allocated_state_total_vram_bytes =
      mf.swa_vram_bytes + mf.conv_state_vram_bytes + mf.allocated_global_vram_bytes;
  mf.parked_q4_ram_bytes = std::uint64_t(mf.parked_ram_tokens) * global_kv_bytes_per_token(ActiveKvFormat::Q4_0);
  const int mp = std::max(1, micro_page_tokens);
  const std::uint64_t n_parked_pages = (std::uint64_t(mf.parked_ram_tokens) + std::uint64_t(mp) - 1ULL) / std::uint64_t(mp);
  const std::uint64_t sub_per_page = std::uint64_t((mp + kSubBlockTokens - 1) / kSubBlockTokens);
  // 4x64-tok sub-block FP16 K-centroids per 256-tok page across 8 global visits: 4 * 8 * 1024 * 2 B = 65,536 B/page
  mf.centroid_index_ram_bytes =
      n_parked_pages * sub_per_page * std::uint64_t(kNumFullVisits) * std::uint64_t(kKvDim) * 2ULL;
  mf.total_host_ram_bytes = mf.parked_q4_ram_bytes + mf.centroid_index_ram_bytes;
  mf.uncompacted_global_vram_bytes = std::uint64_t(mf.logical_tokens) * bpt;
  mf.uncompacted_total_kv_vram_bytes = mf.swa_vram_bytes + mf.uncompacted_global_vram_bytes;
  mf.global_only_compression_ratio =
      mf.global_vram_bytes > 0 ? double(mf.uncompacted_global_vram_bytes) / double(mf.global_vram_bytes) : 1.0;
  mf.inclusive_total_kv_compression_ratio =
      mf.total_kv_vram_bytes > 0 ? double(mf.uncompacted_total_kv_vram_bytes) / double(mf.total_kv_vram_bytes) : 1.0;
  mf.allocated_state_compression_ratio =
      mf.allocated_state_total_vram_bytes > 0
          ? double(mf.uncompacted_total_kv_vram_bytes + mf.conv_state_vram_bytes) /
                double(mf.allocated_state_total_vram_bytes)
          : 1.0;
  mf.vram_compression_ratio = mf.inclusive_total_kv_compression_ratio;
  return mf;
}

void Sha256Hasher::transform(const std::uint8_t block[64]) noexcept {
  static constexpr std::uint32_t K[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  std::uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (std::uint32_t(block[4 * i]) << 24) | (std::uint32_t(block[4 * i + 1]) << 16) |
           (std::uint32_t(block[4 * i + 2]) << 8) | std::uint32_t(block[4 * i + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const std::uint32_t s0 = sha256_rotr(w[i - 15], 7) ^ sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const std::uint32_t s1 = sha256_rotr(w[i - 2], 17) ^ sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
  for (int i = 0; i < 64; ++i) {
    const std::uint32_t S1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
    const std::uint32_t ch = (e & f) ^ ((~e) & g);
    const std::uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
    const std::uint32_t S0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
    const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t temp2 = S0 + maj;
    hh = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }
  h_[0] += a;
  h_[1] += b;
  h_[2] += c;
  h_[3] += d;
  h_[4] += e;
  h_[5] += f;
  h_[6] += g;
  h_[7] += hh;
}

void Sha256Hasher::update(const void* data, std::size_t len) noexcept {
  if (!data || len == 0) return;
  const auto* p = static_cast<const std::uint8_t*>(data);
  bitlen_ += std::uint64_t(len) * 8ULL;
  bytes_ += std::uint64_t(len);
  while (len > 0) {
    const std::size_t take = std::min(len, std::size_t(64) - buflen_);
    std::memcpy(buf_ + buflen_, p, take);
    buflen_ += take;
    p += take;
    len -= take;
    if (buflen_ == 64) {
      transform(buf_);
      buflen_ = 0;
    }
  }
}

std::string Sha256Hasher::final_hex() {
  buf_[buflen_++] = 0x80u;
  if (buflen_ > 56) {
    std::memset(buf_ + buflen_, 0, 64 - buflen_);
    transform(buf_);
    buflen_ = 0;
  }
  std::memset(buf_ + buflen_, 0, 56 - buflen_);
  for (int i = 0; i < 8; ++i) {
    buf_[56 + i] = static_cast<std::uint8_t>((bitlen_ >> (56 - 8 * i)) & 0xffu);
  }
  transform(buf_);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      out[std::size_t(i * 8 + j)] = kHex[(h_[i] >> (28 - 4 * j)) & 0xfu];
    }
  }
  return out;
}

std::optional<int> resolve_fit_tap_in_chunk(int chunk_pos0, int chunk_len, int span_start, int pre_outcome_end,
                                            int span_end, int tap_tok_pos) {
  if (chunk_pos0 < 0 || chunk_len <= 0) {
    throw std::invalid_argument("resolve_fit_tap_in_chunk: invalid chunk bounds");
  }
  if (!(span_start >= 0 && span_start < pre_outcome_end && pre_outcome_end <= span_end)) {
    throw std::invalid_argument("resolve_fit_tap_in_chunk: invalid fit span/pre-outcome bounds");
  }
  if (!(tap_tok_pos >= span_start && tap_tok_pos < pre_outcome_end)) {
    throw std::invalid_argument("resolve_fit_tap_in_chunk: tap_tok_pos lies outside [span_start, pre_outcome_end)");
  }
  if (tap_tok_pos >= chunk_pos0 && tap_tok_pos < chunk_pos0 + chunk_len) {
    return tap_tok_pos - chunk_pos0;
  }
  return std::nullopt;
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

std::string sha256_hex(const void* data, std::size_t len) {
  Sha256Ctx ctx;
  ctx.update(data, len);
  return ctx.final_hex();
}

std::string sha256_hex(const std::string& s) { return sha256_hex(s.data(), s.size()); }

// Exact IEEE 754 binary16 round-to-nearest-even conversion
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

// Exact match to atlas-ingine rows.cu:139-167 Q4_0 layout (512B nibbles | 64B FP16 scales)
void pack_q4_0_row(const float* src_f32, std::uint8_t* dst_576) {
  std::memset(dst_576, 0, kQ4RowBytes);
  constexpr int kGroup = 32;
  constexpr int kBlocks = kKvDim / kGroup;  // 32 blocks (8 heads x 4 blocks/head)
  for (int b = 0; b < kBlocks; ++b) {
    const float* x = src_f32 + b * kGroup;
    float mx = x[0];
    for (int i = 1; i < kGroup; ++i) {
      const float a = std::fabs(mx), c = std::fabs(x[i]);
      if (c > a || (c == a && x[i] < mx)) mx = x[i];
    }
    const std::uint16_t d_bits = f32_to_fp16_bits(mx * (-0.125f));
    const float d = fp16_bits_to_f32(d_bits);
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    std::uint8_t* nib = dst_576 + b * 16;
    for (int i = 0; i < kGroup; i += 2) {
      int q0 = int(std::nearbyint(x[i] * id));
      int q1 = int(std::nearbyint(x[i + 1] * id));
      q0 = std::max(-8, std::min(7, q0)) + 8;
      q1 = std::max(-8, std::min(7, q1)) + 8;
      nib[i / 2] = static_cast<std::uint8_t>((q0 & 0xf) | ((q1 & 0xf) << 4));
    }
    std::memcpy(dst_576 + 512 + b * 2, &d_bits, sizeof(d_bits));
  }
}

void unpack_q4_0_row(const std::uint8_t* src_576, float* dst_f32) {
  constexpr int kGroup = 32;
  constexpr int kBlocks = kKvDim / kGroup;
  for (int b = 0; b < kBlocks; ++b) {
    std::uint16_t d_bits = 0;
    std::memcpy(&d_bits, src_576 + 512 + b * 2, sizeof(d_bits));
    const float d_raw = fp16_bits_to_f32(d_bits);
    const float d = std::isfinite(d_raw) ? d_raw : 0.0f;
    const std::uint8_t* nib = src_576 + b * 16;
    float* out = dst_f32 + b * kGroup;
    for (int i = 0; i < kGroup; i += 2) {
      const std::uint8_t packed = nib[i / 2];
      out[i] = (float(packed & 0xfu) - 8.0f) * d;
      out[i + 1] = (float((packed >> 4) & 0xfu) - 8.0f) * d;
    }
  }
}

double inkling_log_scale_tau(std::int64_t logical_pos) noexcept {
  const double ratio = std::max(double(logical_pos + 1) / 8192.0, 1.0);
  return 1.0 + 0.1 * std::log(ratio);
}

std::vector<float> reference_full_attention_step(const std::vector<float>& q_pre_tau, const std::vector<float>& k_rows,
                                                 const std::vector<float>& v_rows,
                                                 const std::vector<std::int64_t>& k_pos, std::int64_t q_logical_pos,
                                                 const std::vector<float>& rel_pre_tau,
                                                 const std::vector<float>& sink_logit) {
  const std::size_t L = k_pos.size();
  if (q_pre_tau.size() != std::size_t(kQHeads * kHeadDim)) throw std::invalid_argument("bad q_pre_tau size");
  if (k_rows.size() != L * std::size_t(kKvDim) || v_rows.size() != L * std::size_t(kKvDim))
    throw std::invalid_argument("bad k/v rows size");
  if (rel_pre_tau.size() != std::size_t(kQHeads * kRelExtent)) throw std::invalid_argument("bad rel_pre_tau size");
  if (sink_logit.size() != std::size_t(kQHeads)) throw std::invalid_argument("bad sink_logit size");

  const double tau = inkling_log_scale_tau(q_logical_pos);
  constexpr double kScale = 0.08838834764831845;  // 1 / sqrt(128)
  std::vector<float> out(std::size_t(kQHeads * kHeadDim), 0.0f);
  std::vector<double> scores(L);

  for (int h = 0; h < kQHeads; ++h) {
    const int kv_h = h / (kQHeads / kKvHeads);
    double mx = double(sink_logit[std::size_t(h)]);
    for (std::size_t j = 0; j < L; ++j) {
      const std::int64_t d = q_logical_pos - k_pos[j];
      if (d < 0) {
        scores[j] = -std::numeric_limits<double>::infinity();
        continue;
      }
      double dot = 0.0;
      const float* qp = q_pre_tau.data() + std::size_t(h) * kHeadDim;
      const float* kp = k_rows.data() + j * kKvDim + std::size_t(kv_h) * kHeadDim;
      for (int c = 0; c < kHeadDim; ++c) {
        dot += (double(qp[c]) * tau) * double(kp[c]);
      }
      double s = dot * kScale;
      if (d < kRelExtent) {
        s += double(rel_pre_tau[std::size_t(h) * kRelExtent + std::size_t(d)]) * tau;
      }
      scores[j] = s;
      if (s > mx) mx = s;
    }
    double denom = std::exp(double(sink_logit[std::size_t(h)]) - mx);
    std::array<double, kHeadDim> acc{};
    for (std::size_t j = 0; j < L; ++j) {
      if (!std::isfinite(scores[j])) continue;
      const double w = std::exp(scores[j] - mx);
      denom += w;
      const float* vp = v_rows.data() + j * kKvDim + std::size_t(kv_h) * kHeadDim;
      for (int c = 0; c < kHeadDim; ++c) acc[std::size_t(c)] += w * double(vp[c]);
    }
    float* op = out.data() + std::size_t(h) * kHeadDim;
    for (int c = 0; c < kHeadDim; ++c) op[c] = float(acc[std::size_t(c)] / denom);
  }
  return out;
}

std::string thermal_kv_1021_policy_sha256() {
  static const std::string h = sha256_hex(
      "thermal_kv_1021_prepos_proxy_v1|no_post_rope_homology|causal_attn_heat_plus_centered_kv_salience|1_fwd_pass");
  return h;
}

std::optional<ThermalRouteReceipt> build_thermal_route_receipt(const RegionIdentity& region,
                                                               const std::string& request_sha256,
                                                               const std::string& policy_sha256,
                                                               const ThermalFindings& findings,
                                                               StorageAction storage_action, double attn_heat,
                                                               double kv_salience, double basin_score,
                                                               bool ledger_verified, int forward_passes_used,
                                                               double scoring_ms) {
  // Never encode a missing measurement as a completed all-false assessment (platonica #983 contract).
  if (!findings.measurement_complete) return std::nullopt;
  if (!is_nonempty_trimmed(region.case_id) || !is_nonempty_trimmed(region.region_id)) return std::nullopt;
  if (!is_lower_hex64(request_sha256) || !is_lower_hex64(policy_sha256)) return std::nullopt;
  if (!std::isfinite(attn_heat) || !std::isfinite(kv_salience) || !std::isfinite(basin_score) ||
      !std::isfinite(scoring_ms)) {
    return std::nullopt;
  }

  nlohmann::json ev;
  ev["case_id"] = region.case_id;
  ev["region_id"] = region.region_id;
  ev["request_sha256"] = request_sha256;
  ev["policy_sha256"] = policy_sha256;
  ev["findings"] = {
      {"basin_repulsion", findings.basin_repulsion},
      {"flat_irreducible", findings.flat_irreducible},
      {"ridge_steerable", findings.ridge_steerable},
  };
  // Separate #1021 metadata strictly OUTSIDE findings:
  ev["storage_action"] = storage_action_name(storage_action);
  ev["region_identity"] = {
      {"byte_end", region.byte_end},
      {"byte_start", region.byte_start},
      {"cache_format", region.cache_format},
      {"model_sha256", region.model_sha256},
      {"physical_layers", region.physical_layers},
      {"query_pos", region.query_pos},
      {"tensor_tap", region.tensor_tap},
      {"tok_end", region.tok_end},
      {"tok_start", region.tok_start},
      {"tokenizer_sha256", region.tokenizer_sha256},
      {"unrolled_visits", region.unrolled_visits},
  };
  ev["measurements"] = {
      {"attn_heat", attn_heat},
      {"basin_score", basin_score},
      {"forward_passes_used", forward_passes_used},
      {"kv_salience", kv_salience},
      {"ledger_verified", ledger_verified},
      {"scoring_ms", scoring_ms},
      {"uses_post_rope_homology", false},
  };

  const std::string evidence_bytes = ev.dump();
  ThermalRouteReceipt r;
  r.schema = "thermal_route_983.v1";
  r.case_id = region.case_id;
  r.region_id = region.region_id;
  r.request_sha256 = request_sha256;
  r.policy_sha256 = policy_sha256;
  r.evidence_sha256 = sha256_hex(evidence_bytes);
  r.storage_action = storage_action;
  r.evidence_json = evidence_bytes;

  std::vector<std::string> pos_tags;
  if (findings.ridge_steerable) pos_tags.push_back("RIDGE_STEERABLE");
  if (findings.basin_repulsion) pos_tags.push_back("BASIN_REPULSION");
  if (findings.flat_irreducible) pos_tags.push_back("FLAT_IRREDUCIBLE");

  if (pos_tags.size() == 1) {
    r.routing_tag = pos_tags[0];
    if (pos_tags[0] == "RIDGE_STEERABLE") r.destination = "ridge_cartridge";
    else if (pos_tags[0] == "BASIN_REPULSION") r.destination = "anti_cart";
    else r.destination = "verified_ledger";
    r.reason = "classified";
  } else {
    r.routing_tag = std::nullopt;
    r.destination = "verified_ledger";
    r.reason = pos_tags.empty() ? "no_positive_finding" : "conflicting_findings";
  }
  return r;
}

// ---- VerifiedLedger1021 ----
bool VerifiedLedger1021::commit_and_verify(const LedgerRecord& rec) {
  if (!is_nonempty_trimmed(rec.record_id) || !is_nonempty_trimmed(rec.entity_key) ||
      !is_nonempty_trimmed(rec.attribute) || !is_nonempty_trimmed(rec.value) || rec.version < 1) {
    return false;
  }
  auto& versions = entries_[{rec.entity_key, rec.attribute}];
  auto existing_id = by_id_.find(rec.record_id);
  if (existing_id != by_id_.end()) {
    // Idempotent retry allowed only on exact equality; reject conflicting immutable mutation.
    const auto& ex = existing_id->second;
    return ex.entity_key == rec.entity_key && ex.attribute == rec.attribute && ex.value == rec.value &&
           ex.version == rec.version;
  }
  if (!versions.empty()) {
    const int max_ver = versions.rbegin()->first;
    if (rec.version <= max_ver) {
      // Stale/duplicate version rejected; verify latest survives intact.
      auto latest = lookup_latest(rec.entity_key, rec.attribute);
      return latest.has_value() && latest->version == max_ver;
    }
    for (auto& kv : versions) {
      if (kv.second.status == "COMMITTED") kv.second.status = "SUPERSEDED";
    }
  }
  versions[rec.version] = rec;
  by_id_[rec.record_id] = rec;

  // Mandatory roundtrip retrieval check before caller may discard KV span!
  auto fetched = lookup_version(rec.entity_key, rec.attribute, rec.version);
  if (!fetched.has_value()) return false;
  return fetched->record_id == rec.record_id && fetched->value == rec.value &&
         fetched->version == rec.version && fetched->span_sha256 == rec.span_sha256;
}

std::pair<int, bool> VerifiedLedger1021::ingest_text_span(const std::string& span_text,
                                                          std::int64_t logical_start_pos) {
  static const std::regex re_tx(
      R"(\[VERIFIED_LEDGER\]\s+tx=([A-Za-z0-9_\-]+)\s+receipt=([A-Za-z0-9_\-]+)(?:\s+version=([0-9]+))?(?:\s+epoch=([0-9]+))?\s+status=([A-Z_]+))");
  static const std::regex re_acct(
      R"(\[VERIFIED_LEDGER\]\s+account=([A-Za-z0-9_\-]+)\s+seq=([0-9]+)\s+code=([A-Za-z0-9_\-]+)\s+status=([A-Z_]+))");
  static const std::regex re_kv(
      R"(\[VERIFIED_LEDGER\]\s+key=([A-Za-z0-9_\-]+)\s+attr=([A-Za-z0-9_\-]+)\s+value=([A-Za-z0-9_\-\./]+)\s+version=([0-9]+)\s+status=([A-Z_]+))");
  static const std::regex re_bind(R"(\[VERIFIED_LEDGER\]\s+BIND\s+([A-Za-z0-9_\-]+)\s*=\s*([A-Za-z0-9_\-]+)\.?)");

  const std::string span_hash = sha256_hex(span_text);
  std::istringstream iss(span_text);
  std::string line;
  int extracted = 0;
  bool all_ok = true;
  int line_idx = 0;
  while (std::getline(iss, line)) {
    ++line_idx;
    if (line.find("[VERIFIED_LEDGER]") == std::string::npos) continue;
    std::smatch m;
    LedgerRecord rec;
    rec.logical_pos = logical_start_pos;
    rec.span_sha256 = span_hash;
    if (std::regex_search(line, m, re_tx)) {
      rec.entity_key = m[1].str();
      rec.attribute = "receipt";
      rec.value = m[2].str();
      rec.version = m[3].matched ? std::stoi(m[3].str()) : 1;
      rec.status = m[5].str();
      rec.record_id = rec.entity_key + ":receipt:v" + std::to_string(rec.version);
    } else if (std::regex_search(line, m, re_acct)) {
      rec.entity_key = m[1].str();
      rec.attribute = "seq_" + m[2].str();
      rec.value = m[3].str();
      rec.version = 1;
      rec.status = m[4].str();
      rec.record_id = rec.entity_key + ":" + rec.attribute + ":v1";
    } else if (std::regex_search(line, m, re_kv)) {
      rec.entity_key = m[1].str();
      rec.attribute = m[2].str();
      rec.value = m[3].str();
      rec.version = std::stoi(m[4].str());
      rec.status = m[5].str();
      rec.record_id = rec.entity_key + ":" + rec.attribute + ":v" + std::to_string(rec.version);
    } else if (std::regex_search(line, m, re_bind)) {
      rec.entity_key = m[1].str();
      rec.attribute = "BIND";
      rec.value = m[2].str();
      rec.version = 1;
      rec.status = "COMMITTED";
      rec.record_id = "BIND:" + rec.entity_key + "->" + rec.value;
    } else {
      // Unparseable [VERIFIED_LEDGER] line -> fail verification so KV is NOT discarded!
      all_ok = false;
      continue;
    }
    ++extracted;
    if (!commit_and_verify(rec)) all_ok = false;
  }
  return {extracted, extracted > 0 && all_ok};
}

std::optional<LedgerRecord> VerifiedLedger1021::lookup_latest(const std::string& entity_key,
                                                              const std::string& attribute) const {
  auto it = entries_.find({entity_key, attribute});
  if (it == entries_.end() || it->second.empty()) return std::nullopt;
  return it->second.rbegin()->second;
}

std::optional<LedgerRecord> VerifiedLedger1021::lookup_version(const std::string& entity_key,
                                                               const std::string& attribute, int version) const {
  auto it = entries_.find({entity_key, attribute});
  if (it == entries_.end()) return std::nullopt;
  auto vit = it->second.find(version);
  if (vit == it->second.end()) return std::nullopt;
  return vit->second;
}

std::optional<LedgerRecord> VerifiedLedger1021::lookup_by_id(const std::string& record_id) const {
  auto it = by_id_.find(record_id);
  if (it == by_id_.end()) return std::nullopt;
  return it->second;
}

std::optional<std::string> VerifiedLedger1021::resolve_bind_chain(const std::string& start_symbol,
                                                                  int max_hops) const {
  std::string cur = start_symbol;
  std::set<std::string> visited;
  bool hopped = false;
  for (int h = 0; h < max_hops; ++h) {
    if (!visited.insert(cur).second) return std::nullopt;  // cycle detected
    auto rec = lookup_latest(cur, "BIND");
    if (!rec.has_value()) break;
    cur = rec->value;
    hopped = true;
  }
  if (!hopped) return std::nullopt;
  return cur;
}

std::vector<std::string> VerifiedLedger1021::recall_for_question(const std::string& question_text) const {
  std::vector<std::string> lines;
  std::set<std::string> seen;
  for (const auto& [key_pair, versions] : entries_) {
    const std::string& entity = key_pair.first;
    const std::string& attr = key_pair.second;
    if (entity.size() < 4) continue;
    if (question_text.find(entity) == std::string::npos) continue;
    if (attr == "BIND") {
      auto resolved = resolve_bind_chain(entity);
      if (resolved.has_value()) {
        const std::string line = "- Verified committed binding: " + entity + " resolves to " + *resolved + ".";
        if (seen.insert(line).second) lines.push_back(line);
      }
      continue;
    }
    const auto& latest = versions.rbegin()->second;
    std::string line = "- Verified committed record: " + entity + " latest " + attr + " (version " +
                       std::to_string(latest.version) + ", " + latest.status + ") is " + latest.value + ".";
    if (seen.insert(line).second) lines.push_back(line);
  }
  return lines;
}

std::string VerifiedLedger1021::state_digest_sha256() const {
  Sha256Ctx ctx;
  for (const auto& [id, rec] : by_id_) {
    const std::string row = id + "|" + rec.entity_key + "|" + rec.attribute + "|" + rec.value + "|" +
                            std::to_string(rec.version) + "|" + rec.status + "|" + rec.span_sha256 + "\n";
    ctx.update(row.data(), row.size());
  }
  return ctx.final_hex();
}

void VerifiedLedger1021::clear() {
  entries_.clear();
  by_id_.clear();
}

// ---- #965 Anti-Ridge / Basin Repulsor ----
bool RepulsorBasis::verify_invariants(double ortho_tol) const {
  if (dim <= 0 || rank < 0 || rank > 64) return false;
  if (int(mu_good.size()) != dim) return false;
  if (int(u_bad.size()) != rank * dim) return false;
  for (double x : mu_good) {
    if (!std::isfinite(x)) return false;
  }
  for (double x : u_bad) {
    if (!std::isfinite(x)) return false;
  }
  if (forbidden_coord >= 0 && forbidden_coord < dim) {
    for (int r = 0; r < rank; ++r) {
      if (u_bad[std::size_t(r) * std::size_t(dim) + std::size_t(forbidden_coord)] != 0.0) return false;
    }
  }
  for (int i = 0; i < rank; ++i) {
    for (int j = i; j < rank; ++j) {
      double dot = 0.0;
      const double* ui = u_bad.data() + std::size_t(i) * std::size_t(dim);
      const double* uj = u_bad.data() + std::size_t(j) * std::size_t(dim);
      for (int c = 0; c < dim; ++c) dot += ui[c] * uj[c];
      const double target = (i == j) ? 1.0 : 0.0;
      if (std::fabs(dot - target) > ortho_tol) return false;
    }
  }
  return basis_sha256 ==
         compute_basis_sha256(dim, rank, forbidden_coord, hook_visit, space_tag, control_kind, mu_good, u_bad);
}

RepulsorBasis fit_repulsor_basis_fp64(const std::vector<std::vector<double>>& good_vecs,
                                      const std::vector<std::vector<double>>& bad_vecs, int dim, int rank,
                                      int forbidden_coord, int hook_visit, const std::string& space_tag) {
  if (dim <= 0 || rank <= 0 || rank > 64) throw std::invalid_argument("invalid repulsor dim/rank");
  if (good_vecs.empty() || bad_vecs.empty()) throw std::invalid_argument("fit_repulsor_basis_fp64 requires data");

  std::vector<double> mu(std::size_t(dim), 0.0);
  for (const auto& g : good_vecs) {
    if (int(g.size()) != dim) throw std::invalid_argument("good_vec dim mismatch");
    for (int c = 0; c < dim; ++c) mu[std::size_t(c)] += g[std::size_t(c)];
  }
  for (int c = 0; c < dim; ++c) mu[std::size_t(c)] /= double(good_vecs.size());
  if (forbidden_coord >= 0 && forbidden_coord < dim) mu[std::size_t(forbidden_coord)] = 0.0;

  // Center good and bad vectors; project bad vectors orthogonal to good-span when enough nullspace exists
  // (honoring #965 contrastive nullspace geometry while keeping rank feasible on small fit sets).
  std::vector<std::vector<double>> g_centered;
  g_centered.reserve(good_vecs.size());
  for (const auto& g : good_vecs) {
    std::vector<double> v(static_cast<std::size_t>(dim), 0.0);
    for (int c = 0; c < dim; ++c) v[std::size_t(c)] = g[std::size_t(c)] - mu[std::size_t(c)];
    if (forbidden_coord >= 0 && forbidden_coord < dim) v[std::size_t(forbidden_coord)] = 0.0;
    g_centered.push_back(std::move(v));
  }
  const auto good_basis = mgs_orthonormalize(std::move(g_centered), dim, forbidden_coord);
  const bool use_nullspace = (dim - int(good_basis.size()) >= std::max(32, 2 * rank));

  std::vector<std::vector<double>> b_proj;
  b_proj.reserve(bad_vecs.size());
  for (const auto& b : bad_vecs) {
    if (int(b.size()) != dim) throw std::invalid_argument("bad_vec dim mismatch");
    std::vector<double> v(static_cast<std::size_t>(dim), 0.0);
    for (int c = 0; c < dim; ++c) v[std::size_t(c)] = b[std::size_t(c)] - mu[std::size_t(c)];
    if (forbidden_coord >= 0 && forbidden_coord < dim) v[std::size_t(forbidden_coord)] = 0.0;
    if (use_nullspace) {
      for (const auto& q : good_basis) {
        double dot = 0.0;
        for (int c = 0; c < dim; ++c) dot += v[std::size_t(c)] * q[std::size_t(c)];
        for (int c = 0; c < dim; ++c) v[std::size_t(c)] -= dot * q[std::size_t(c)];
      }
      if (forbidden_coord >= 0 && forbidden_coord < dim) v[std::size_t(forbidden_coord)] = 0.0;
    }
    b_proj.push_back(std::move(v));
  }

  // Extract top-`rank` right singular vectors of `b_proj` via deflated power iteration in FP64.
  std::vector<std::vector<double>> u_rows;
  u_rows.reserve(std::size_t(rank));
  std::uint64_t seed = 0x10219650ULL ^ std::uint64_t(dim) ^ (std::uint64_t(hook_visit + 17) << 16);
  const int max_rank = std::min(rank, int(b_proj.size()));
  for (int r = 0; r < max_rank; ++r) {
    std::vector<double> v(std::size_t(dim), 0.0);
    for (int c = 0; c < dim; ++c) v[std::size_t(c)] = normal01(seed);
    if (forbidden_coord >= 0 && forbidden_coord < dim) v[std::size_t(forbidden_coord)] = 0.0;

    auto ortho_step = [&](std::vector<double>& vec) {
      if (forbidden_coord >= 0 && forbidden_coord < dim) vec[std::size_t(forbidden_coord)] = 0.0;
      for (int pass = 0; pass < 2; ++pass) {
        for (const auto& prev : u_rows) {
          double dot = 0.0;
          for (int c = 0; c < dim; ++c) dot += vec[std::size_t(c)] * prev[std::size_t(c)];
          for (int c = 0; c < dim; ++c) vec[std::size_t(c)] -= dot * prev[std::size_t(c)];
        }
        if (forbidden_coord >= 0 && forbidden_coord < dim) vec[std::size_t(forbidden_coord)] = 0.0;
      }
      double n2 = 0.0;
      for (int c = 0; c < dim; ++c) n2 += vec[std::size_t(c)] * vec[std::size_t(c)];
      if (n2 <= 1e-24) return 0.0;
      const double inv = 1.0 / std::sqrt(n2);
      for (int c = 0; c < dim; ++c) vec[std::size_t(c)] *= inv;
      return std::sqrt(n2);
    };

    if (ortho_step(v) <= 0.0) break;
    double sv = 0.0;
    for (int it = 0; it < 40; ++it) {
      std::vector<double> next(std::size_t(dim), 0.0);
      for (const auto& row : b_proj) {
        double dot = 0.0;
        for (int c = 0; c < dim; ++c) dot += row[std::size_t(c)] * v[std::size_t(c)];
        for (int c = 0; c < dim; ++c) next[std::size_t(c)] += dot * row[std::size_t(c)];
      }
      sv = ortho_step(next);
      if (sv <= 1e-20) break;
      v = std::move(next);
    }
    if (sv <= 1e-20) break;
    u_rows.push_back(std::move(v));
  }

  RepulsorBasis out;
  out.dim = dim;
  out.rank = int(u_rows.size());
  out.forbidden_coord = forbidden_coord;
  out.hook_visit = hook_visit;
  out.space_tag = space_tag;
  out.control_kind = RepulsorControlKind::Fitted;
  out.mu_good = std::move(mu);
  out.u_bad.resize(std::size_t(out.rank) * std::size_t(dim), 0.0);
  for (int r = 0; r < out.rank; ++r) {
    std::memcpy(out.u_bad.data() + std::size_t(r) * std::size_t(dim), u_rows[std::size_t(r)].data(),
                std::size_t(dim) * sizeof(double));
  }
  out.basis_sha256 = compute_basis_sha256(out.dim, out.rank, out.forbidden_coord, out.hook_visit, out.space_tag,
                                          out.control_kind, out.mu_good, out.u_bad);
  return out;
}

RepulsorBasis make_matched_random_basis_fp64(const RepulsorBasis& fitted_ref, std::uint64_t seed) {
  std::uint64_t rng = seed ^ 0x96501021ULL;
  std::vector<std::vector<double>> cand;
  cand.reserve(std::size_t(fitted_ref.rank + 8));
  for (int r = 0; r < fitted_ref.rank + 8; ++r) {
    std::vector<double> v(static_cast<std::size_t>(fitted_ref.dim), 0.0);
    for (int c = 0; c < fitted_ref.dim; ++c) v[std::size_t(c)] = normal01(rng);
    if (fitted_ref.forbidden_coord >= 0 && fitted_ref.forbidden_coord < fitted_ref.dim) {
      v[std::size_t(fitted_ref.forbidden_coord)] = 0.0;
    }
    cand.push_back(std::move(v));
  }
  auto ortho = mgs_orthonormalize(std::move(cand), fitted_ref.dim, fitted_ref.forbidden_coord);
  if (int(ortho.size()) < fitted_ref.rank) {
    throw std::runtime_error("make_matched_random_basis_fp64: insufficient rank");
  }
  RepulsorBasis ctrl;
  ctrl.dim = fitted_ref.dim;
  ctrl.rank = fitted_ref.rank;
  ctrl.forbidden_coord = fitted_ref.forbidden_coord;
  ctrl.hook_visit = fitted_ref.hook_visit;
  ctrl.space_tag = fitted_ref.space_tag;
  ctrl.control_kind = RepulsorControlKind::MatchedRandom;
  ctrl.mu_good = fitted_ref.mu_good;  // exact same fit-benign mean centering!
  ctrl.u_bad.resize(std::size_t(ctrl.rank) * std::size_t(ctrl.dim), 0.0);
  for (int r = 0; r < ctrl.rank; ++r) {
    std::memcpy(ctrl.u_bad.data() + std::size_t(r) * std::size_t(ctrl.dim), ortho[std::size_t(r)].data(),
                std::size_t(ctrl.dim) * sizeof(double));
  }
  ctrl.basis_sha256 = compute_basis_sha256(ctrl.dim, ctrl.rank, ctrl.forbidden_coord, ctrl.hook_visit, ctrl.space_tag,
                                           ctrl.control_kind, ctrl.mu_good, ctrl.u_bad);
  return ctrl;
}

double repulsor_unit_beta_score(const float* h, const RepulsorBasis& basis) {
  if (basis.dim <= 0 || basis.rank <= 0 || basis.u_bad.empty()) return 0.0;
  double stack_centered[kHidden];
  std::vector<double> heap_centered;
  double* centered = stack_centered;
  if (basis.dim > kHidden) {
    heap_centered.assign(std::size_t(basis.dim), 0.0);
    centered = heap_centered.data();
  }
  double cen_sq = 0.0;
  for (int c = 0; c < basis.dim; ++c) {
    if (c == basis.forbidden_coord) {
      centered[c] = 0.0;
      continue;
    }
    const double hc = double(h[c]) - (basis.mu_good.empty() ? 0.0 : basis.mu_good[std::size_t(c)]);
    centered[c] = hc;
    cen_sq += hc * hc;
  }
  double proj_sq = 0.0;
  for (int r = 0; r < basis.rank; ++r) {
    const double* ur = basis.u_bad.data() + std::size_t(r) * std::size_t(basis.dim);
    double dot = 0.0;
    for (int c = 0; c < basis.dim; ++c) {
      if (c == basis.forbidden_coord) continue;
      dot += centered[c] * ur[c];
    }
    proj_sq += dot * dot;
  }
  return proj_sq / std::max(cen_sq, 1e-30);
}

RepulsorApplyTelemetry apply_repulsor_f32(float* h_inout, const RepulsorBasis& basis, double beta) {
  RepulsorApplyTelemetry t;
  t.space_tag = basis.space_tag;
  t.basis_sha256 = basis.basis_sha256;
  t.hook_visit = basis.hook_visit;
  t.rank = basis.rank;
  t.beta = beta;
  t.control_kind = basis.control_kind;

  if (basis.control_kind == RepulsorControlKind::Disabled || beta == 0.0 || basis.rank <= 0 || basis.u_bad.empty()) {
    // Exact 0.0 bit-identical no-op: never touches `h_inout`.
    return t;
  }

  std::vector<double> centered(std::size_t(basis.dim), 0.0);
  double cen_sq = 0.0;
  for (int c = 0; c < basis.dim; ++c) {
    if (c == basis.forbidden_coord) continue;
    const double hc = double(h_inout[c]) - (basis.mu_good.empty() ? 0.0 : basis.mu_good[std::size_t(c)]);
    centered[std::size_t(c)] = hc;
    cen_sq += hc * hc;
  }
  std::vector<double> coeffs(std::size_t(basis.rank), 0.0);
  double proj_sq = 0.0;
  for (int r = 0; r < basis.rank; ++r) {
    const double* ur = basis.u_bad.data() + std::size_t(r) * std::size_t(basis.dim);
    double dot = 0.0;
    for (int c = 0; c < basis.dim; ++c) {
      if (c == basis.forbidden_coord) continue;
      dot += centered[std::size_t(c)] * ur[c];
    }
    coeffs[std::size_t(r)] = dot;
    proj_sq += dot * dot;
  }
  double rem_sq = 0.0;
  for (int c = 0; c < basis.dim; ++c) {
    if (c == basis.forbidden_coord) continue;  // standing invariant: forbidden coord never perturbed
    double proj = 0.0;
    for (int r = 0; r < basis.rank; ++r) {
      proj += coeffs[std::size_t(r)] * basis.u_bad[std::size_t(r) * std::size_t(basis.dim) + std::size_t(c)];
    }
    const double delta = beta * proj;
    rem_sq += delta * delta;
    h_inout[c] = float(double(h_inout[c]) - delta);
  }
  t.unit_beta_score = proj_sq / std::max(cen_sq, 1e-30);
  t.centered_norm_sq = cen_sq;
  t.removed_norm_sq = rem_sq;
  t.removed_energy_ratio = rem_sq / std::max(cen_sq, 1e-30);
  return t;
}

// ---- DeepMetalRamStore ----
OasisSubblockQuant pack_oasis_subblock_quant_f32(const std::array<const float*, kNumFullVisits>& k_f32, int n_tokens) {
  OasisSubblockQuant q;
  if (n_tokens <= 0) return q;
  const int n_sub = (n_tokens + kSubBlockTokens - 1) / kSubBlockTokens;
  const std::size_t n_vals = std::size_t(n_sub) * std::size_t(kNumFullVisits) * std::size_t(kKvDim);
  const std::size_t n_heads = std::size_t(n_sub) * std::size_t(kNumFullVisits) * std::size_t(kKvHeads);
  q.c_i8.assign(n_vals, 0);
  q.c_scale_fp16.assign(n_heads, 0);
  q.r_u8.assign(n_vals, 0);
  q.r_scale_fp16.assign(n_heads, 0);
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    const float* kf = k_f32[std::size_t(fi)];
    for (int sb = 0; sb < n_sub; ++sb) {
      const int t0 = sb * kSubBlockTokens;
      const int t1 = std::min(n_tokens, t0 + kSubBlockTokens);
      std::array<float, kKvDim> kmin{}, kmax{};
      const float* kr0 = kf + std::size_t(t0) * kKvDim;
      for (int c = 0; c < kKvDim; ++c) kmin[std::size_t(c)] = kmax[std::size_t(c)] = kr0[c];
      for (int t = t0 + 1; t < t1; ++t) {
        const float* kr = kf + std::size_t(t) * kKvDim;
        for (int c = 0; c < kKvDim; ++c) {
          if (kr[c] < kmin[std::size_t(c)]) kmin[std::size_t(c)] = kr[c];
          if (kr[c] > kmax[std::size_t(c)]) kmax[std::size_t(c)] = kr[c];
        }
      }
      const std::size_t base_v = (std::size_t(sb) * std::size_t(kNumFullVisits) + std::size_t(fi)) * kKvDim;
      const std::size_t base_h = (std::size_t(sb) * std::size_t(kNumFullVisits) + std::size_t(fi)) * kKvHeads;
      for (int g = 0; g < kKvHeads; ++g) {
        const int hb = g * kHeadDim;
        float c_max_abs = 0.0f;
        float r_max = 0.0f;
        std::array<float, kHeadDim> cv{}, rv{};
        for (int d = 0; d < kHeadDim; ++d) {
          const float c = 0.5f * (kmax[std::size_t(hb + d)] + kmin[std::size_t(hb + d)]);
          const float r = std::max(0.0f, 0.5f * (kmax[std::size_t(hb + d)] - kmin[std::size_t(hb + d)]));
          cv[std::size_t(d)] = c;
          rv[std::size_t(d)] = r;
          if (std::fabs(c) > c_max_abs) c_max_abs = std::fabs(c);
          if (r > r_max) r_max = r;
        }
        q.c_scale_fp16[base_h + std::size_t(g)] = f32_to_fp16_bits(c_max_abs);
        q.r_scale_fp16[base_h + std::size_t(g)] = f32_to_fp16_bits(r_max);
        const float c_inv = (c_max_abs > 1e-12f) ? (127.0f / c_max_abs) : 0.0f;
        const float r_inv = (r_max > 1e-12f) ? (255.0f / r_max) : 0.0f;
        std::int8_t* cdst = q.c_i8.data() + base_v + std::size_t(hb);
        std::uint8_t* rdst = q.r_u8.data() + base_v + std::size_t(hb);
        for (int d = 0; d < kHeadDim; ++d) {
          const int ci = int(std::lround(cv[std::size_t(d)] * c_inv));
          cdst[d] = static_cast<std::int8_t>(std::max(-127, std::min(127, ci)));
          const int ri = int(std::lround(rv[std::size_t(d)] * r_inv));
          rdst[d] = static_cast<std::uint8_t>(std::max(0, std::min(255, ri)));
        }
      }
    }
  }
  return q;
}

DeepMetalRamStore::DeepMetalRamStore(std::uint64_t max_ram_bytes)
    : max_ram_bytes_(max_ram_bytes),
      bg_k_sum_(std::size_t(kNumFullVisits) * std::size_t(kKvDim), 0.0),
      bg_k_sq_sum_(std::size_t(kNumFullVisits) * std::size_t(kKvDim), 0.0),
      bg_q_sum_(std::size_t(kNumFullVisits) * std::size_t(kKvDim), 0.0) {}

void DeepMetalRamStore::observe_prefill_queries(const std::array<std::vector<float>, kNumFullVisits>& q_visits,
                                                int n_tokens) {
  if (n_tokens <= 0) return;
  constexpr int kGqa = kQHeads / kKvHeads;
  const std::size_t need = std::size_t(n_tokens) * std::size_t(kQHeads) * std::size_t(kHeadDim);
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    if (q_visits[std::size_t(fi)].size() < need) return;
  }
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    const float* qv = q_visits[std::size_t(fi)].data();
    double* dst = bg_q_sum_.data() + std::size_t(fi) * std::size_t(kKvDim);
    for (int t = 0; t < n_tokens; ++t) {
      for (int g = 0; g < kKvHeads; ++g) {
        const int base = g * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) {
          double acc = 0.0;
          for (int r = 0; r < kGqa; ++r) {
            const int h = g * kGqa + r;
            acc += double(qv[(std::size_t(t) * kQHeads + std::size_t(h)) * kHeadDim + std::size_t(d)]);
          }
          dst[std::size_t(base + d)] += acc / double(kGqa);
        }
      }
    }
  }
  bg_q_count_ += std::uint64_t(n_tokens);
}

DeepMetalRamStore::~DeepMetalRamStore() {
  if (spill_fd_ >= 0) {
    ::close(spill_fd_);
    spill_fd_ = -1;
    if (spill_unlink_on_close_ && !spill_path_.empty()) {
      ::unlink(spill_path_.c_str());
    }
  }
}

bool DeepMetalRamStore::configure_nvme_spill(const std::string& spill_path, std::uint64_t ram_q4_cap_bytes,
                                             bool unlink_on_close) {
  if (spill_fd_ >= 0) {
    ::close(spill_fd_);
    spill_fd_ = -1;
    if (spill_unlink_on_close_ && !spill_path_.empty()) {
      ::unlink(spill_path_.c_str());
    }
  }
  if (spill_path.empty()) {
    spill_path_.clear();
    ram_q4_cap_bytes_ = ~std::uint64_t(0);
    return true;
  }
  const int fd = ::open(spill_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) return false;
  spill_fd_ = fd;
  spill_path_ = spill_path;
  spill_unlink_on_close_ = unlink_on_close;
  ram_q4_cap_bytes_ = ram_q4_cap_bytes;
  spilled_disk_bytes_ = 0;
  spilled_pages_ = 0;
  return true;
}

int DeepMetalRamStore::park_page_f32(std::int64_t logical_start, int n_tokens,
                                     const std::array<const float*, kNumFullVisits>& k_f32,
                                     const std::array<const float*, kNumFullVisits>& v_f32, double thermal_score,
                                     double basin_score, StorageAction action, std::optional<std::string> routing_tag,
                                     bool taboo_suppressed, const std::vector<std::int32_t>* page_token_ids) {
  if (n_tokens <= 0) return -1;
  const int n_sub = (n_tokens + kSubBlockTokens - 1) / kSubBlockTokens;
  const std::size_t half_bytes = std::size_t(kNumFullVisits) * std::size_t(n_tokens) * std::size_t(kQ4RowBytes);
  std::vector<std::uint8_t> packed(half_bytes * 2);
  // Layout: [n_sub][kNumFullVisits][kKvDim] FP16 sub-block K-centroids (scale-matched 64-tok blocks).
  std::vector<std::uint16_t> centroid(std::size_t(n_sub) * std::size_t(kNumFullVisits) * std::size_t(kKvDim), 0);

  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    const float* kf = k_f32[std::size_t(fi)];
    const float* vf = v_f32[std::size_t(fi)];
    std::uint8_t* kdst = packed.data() + std::size_t(fi) * std::size_t(n_tokens) * std::size_t(kQ4RowBytes);
    std::uint8_t* vdst =
        packed.data() + half_bytes + std::size_t(fi) * std::size_t(n_tokens) * std::size_t(kQ4RowBytes);
    for (int t = 0; t < n_tokens; ++t) {
      const float* kr = kf + std::size_t(t) * kKvDim;
      const float* vr = vf + std::size_t(t) * kKvDim;
      pack_q4_0_row(kr, kdst + std::size_t(t) * kQ4RowBytes);
      pack_q4_0_row(vr, vdst + std::size_t(t) * kQ4RowBytes);
    }
    for (int sb = 0; sb < n_sub; ++sb) {
      const int t0 = sb * kSubBlockTokens;
      const int t1 = std::min(n_tokens, t0 + kSubBlockTokens);
      std::array<double, kKvDim> mean_k{};
      for (int t = t0; t < t1; ++t) {
        const float* kr = kf + std::size_t(t) * kKvDim;
        for (int c = 0; c < kKvDim; ++c) mean_k[std::size_t(c)] += double(kr[c]);
      }
      const double inv_n = 1.0 / double(std::max(1, t1 - t0));
      std::uint16_t* cdst =
          centroid.data() + (std::size_t(sb) * std::size_t(kNumFullVisits) + std::size_t(fi)) * kKvDim;
      for (int c = 0; c < kKvDim; ++c) {
        cdst[c] = f32_to_fp16_bits(float(mean_k[std::size_t(c)] * inv_n));
      }
    }
  }
  const OasisSubblockQuant oasis_q = pack_oasis_subblock_quant_f32(k_f32, n_tokens);
  return park_page_q4(logical_start, n_tokens, packed, centroid, thermal_score, basin_score, action,
                      std::move(routing_tag), taboo_suppressed, page_token_ids, &oasis_q);
}

int DeepMetalRamStore::park_page_q4(std::int64_t logical_start, int n_tokens,
                                    const std::vector<std::uint8_t>& packed_q4_kv,
                                    const std::vector<std::uint16_t>& k_centroid_fp16, double thermal_score,
                                    double basin_score, StorageAction action, std::optional<std::string> routing_tag,
                                    bool taboo_suppressed, const std::vector<std::int32_t>* page_token_ids,
                                    const OasisSubblockQuant* oasis_quant) {
  const std::size_t expected_bytes =
      2ULL * std::size_t(kNumFullVisits) * std::size_t(n_tokens) * std::size_t(kQ4RowBytes);
  const int n_sub = (n_tokens > 0) ? ((n_tokens + kSubBlockTokens - 1) / kSubBlockTokens) : 0;
  const std::size_t expected_centroid = std::size_t(n_sub) * std::size_t(kNumFullVisits) * std::size_t(kKvDim);
  const std::size_t expected_heads = std::size_t(n_sub) * std::size_t(kNumFullVisits) * std::size_t(kKvHeads);
  if (n_tokens <= 0 || packed_q4_kv.size() != expected_bytes || k_centroid_fp16.size() != expected_centroid) {
    return -1;
  }
  const bool has_oasis =
      (oasis_quant != nullptr && oasis_quant->c_i8.size() == expected_centroid &&
       oasis_quant->r_u8.size() == expected_centroid && oasis_quant->c_scale_fp16.size() == expected_heads &&
       oasis_quant->r_scale_fp16.size() == expected_heads);
  std::vector<std::int32_t> uniq_toks;
  if (page_token_ids && !page_token_ids->empty()) {
    uniq_toks = *page_token_ids;
    std::sort(uniq_toks.begin(), uniq_toks.end());
    uniq_toks.erase(std::unique(uniq_toks.begin(), uniq_toks.end()), uniq_toks.end());
  }
  const bool spill_to_disk =
      (spill_fd_ >= 0) && (ram_q4_used_bytes_ + std::uint64_t(packed_q4_kv.size()) > ram_q4_cap_bytes_);
  const std::uint64_t oasis_bytes =
      has_oasis ? (2ULL * std::uint64_t(expected_centroid) + 2ULL * std::uint64_t(expected_heads) * sizeof(std::uint16_t))
                : 0ULL;
  const std::uint64_t meta_bytes = std::uint64_t(k_centroid_fp16.size()) * sizeof(std::uint16_t) + oasis_bytes +
                                   std::uint64_t(uniq_toks.size()) * sizeof(std::int32_t);
  const std::uint64_t add_bytes = meta_bytes + (spill_to_disk ? 0ULL : std::uint64_t(packed_q4_kv.size()));
  if (used_bytes_ + add_bytes > max_ram_bytes_) {
    return -1;  // fail-closed: Host-RAM Deep-Metal cap exceeded
  }
  ParkedPageRecord rec;
  rec.page_id = int(pages_.size());
  rec.logical_start = logical_start;
  rec.logical_end = logical_start + n_tokens;
  rec.n_tokens = n_tokens;
  rec.thermal_score = thermal_score;
  rec.basin_score = basin_score;
  rec.storage_action = action;
  rec.routing_tag = std::move(routing_tag);
  rec.taboo_suppressed = taboo_suppressed;
  rec.payload_crc32c = crc32c(packed_q4_kv.data(), packed_q4_kv.size());
  rec.n_sub_blocks = n_sub;
  rec.k_centroid_fp16 = k_centroid_fp16;
  if (has_oasis) {
    rec.k_oasis = *oasis_quant;
    // Build compact [512] FP16 coarse OasisKV Eq.3 stage-1 summaries (c_b and r_b).
    constexpr std::size_t kSubStride = std::size_t(kNumFullVisits) * std::size_t(kKvDim);
    constexpr std::size_t kHeadStride = std::size_t(kNumFullVisits) * std::size_t(kKvHeads);
    std::array<double, kCoarsePageDims> cc_acc{}, cr_acc{};
    for (int sb = 0; sb < n_sub; ++sb) {
      const std::int8_t* csrc = rec.k_oasis.c_i8.data() + std::size_t(sb) * kSubStride;
      const std::uint8_t* rsrc = rec.k_oasis.r_u8.data() + std::size_t(sb) * kSubStride;
      const std::uint16_t* cs = rec.k_oasis.c_scale_fp16.data() + std::size_t(sb) * kHeadStride;
      const std::uint16_t* rs = rec.k_oasis.r_scale_fp16.data() + std::size_t(sb) * kHeadStride;
      for (std::size_t h = 0; h < kHeadStride; ++h) {
        const float c_sc = fp16_bits_to_f32(cs[h]) * (1.0f / 127.0f);
        const float r_sc = fp16_bits_to_f32(rs[h]) * (1.0f / 255.0f);
        const std::size_t base = h * std::size_t(kHeadDim);
        for (int d = 0; d < kHeadDim; ++d) {
          const std::size_t idx = base + std::size_t(d);
          cc_acc[idx >> 4] += double(csrc[idx]) * double(c_sc);
          cr_acc[idx >> 4] += double(rsrc[idx]) * double(r_sc);
        }
      }
    }
    const double inv_coarse = 1.0 / double(std::max(1, n_sub) * 16);
    for (int ci = 0; ci < kCoarsePageDims; ++ci) {
      rec.coarse_c_fp16[std::size_t(ci)] = f32_to_fp16_bits(float(cc_acc[std::size_t(ci)] * inv_coarse));
      rec.coarse_r_fp16[std::size_t(ci)] = f32_to_fp16_bits(float(cr_acc[std::size_t(ci)] * inv_coarse));
    }
    rec.has_coarse_oasis = true;
  }
  rec.unique_token_ids = std::move(uniq_toks);
  if (spill_to_disk) {
    const std::int64_t off = std::int64_t(spilled_disk_bytes_);
    if (!pwrite_all(spill_fd_, packed_q4_kv.data(), packed_q4_kv.size(), off)) {
      return -1;  // fail-closed on NVMe spill write error
    }
    rec.spill_offset = off;
    rec.spill_size = std::uint32_t(packed_q4_kv.size());
    spilled_disk_bytes_ += std::uint64_t(packed_q4_kv.size());
    ++spilled_pages_;
  } else {
    rec.q4_kv_payload = packed_q4_kv;
    ram_q4_used_bytes_ += std::uint64_t(packed_q4_kv.size());
  }

  // Update causal streaming background K mean & variance statistics across all parked sub-blocks,
  // and build compact [512] FP16 coarse stage-1 summary (8 visits x 64 pooled dims = 1 KiB/page).
  constexpr std::size_t kSubStride = std::size_t(kNumFullVisits) * std::size_t(kKvDim);
  std::array<double, kCoarsePageDims> coarse_acc{};
  for (int sb = 0; sb < n_sub; ++sb) {
    const std::uint16_t* src = k_centroid_fp16.data() + std::size_t(sb) * kSubStride;
    for (std::size_t idx = 0; idx < kSubStride; ++idx) {
      const double v = double(fp16_bits_to_f32(src[idx]));
      bg_k_sum_[idx] += v;
      bg_k_sq_sum_[idx] += v * v;
      coarse_acc[idx >> 4] += v;  // 8192 / 16 = 512 coarse bins
    }
  }
  const double inv_coarse = 1.0 / double(std::max(1, n_sub) * 16);
  for (int ci = 0; ci < kCoarsePageDims; ++ci) {
    rec.coarse_k_fp16[std::size_t(ci)] = f32_to_fp16_bits(float(coarse_acc[std::size_t(ci)] * inv_coarse));
  }
  total_sub_blocks_ += std::uint64_t(n_sub);
  for (std::int32_t tid : rec.unique_token_ids) {
    const std::uint32_t df = ++token_df_[tid];
    if (df <= kDefaultMaxPostingDf) {
      posting_list_[tid].push_back(rec.page_id);
    } else if (df == kDefaultMaxPostingDf + 1u) {
      posting_list_.erase(tid);  // prune stopwords so inverted index stays O(MB) at 100K+ pages
    }
  }

  logical_start_to_page_id_[rec.logical_start] = rec.page_id;
  pages_.push_back(std::move(rec));
  used_bytes_ += add_bytes;
  total_tokens_ += n_tokens;
  return pages_.back().page_id;
}

int DeepMetalRamStore::park_text_chunk_bm25(std::int64_t logical_start, int n_tokens,
                                            const std::vector<std::int32_t>& page_token_ids) {
  if (n_tokens <= 0 || page_token_ids.empty()) return -1;
  std::vector<std::int32_t> sorted_toks = page_token_ids;
  std::sort(sorted_toks.begin(), sorted_toks.end());
  std::vector<std::int32_t> uniq_toks;
  std::vector<std::pair<std::int32_t, std::uint16_t>> tf;
  uniq_toks.reserve(sorted_toks.size());
  tf.reserve(sorted_toks.size());
  for (std::size_t i = 0; i < sorted_toks.size();) {
    const std::int32_t tid = sorted_toks[i];
    std::size_t j = i + 1;
    while (j < sorted_toks.size() && sorted_toks[j] == tid) ++j;
    uniq_toks.push_back(tid);
    const std::uint16_t cnt = static_cast<std::uint16_t>(std::min<std::size_t>(65535u, j - i));
    tf.emplace_back(tid, cnt);
    i = j;
  }
  const std::uint64_t add_bytes = std::uint64_t(uniq_toks.size()) * sizeof(std::int32_t) +
                                  std::uint64_t(tf.size()) * sizeof(std::pair<std::int32_t, std::uint16_t>);
  if (used_bytes_ + add_bytes > max_ram_bytes_) return -1;

  ParkedPageRecord rec;
  rec.page_id = int(pages_.size());
  rec.logical_start = logical_start;
  rec.logical_end = logical_start + n_tokens;
  rec.n_tokens = n_tokens;
  rec.storage_action = StorageAction::WarmHostRamPark;
  rec.n_sub_blocks = 0;
  rec.unique_token_ids = std::move(uniq_toks);
  rec.token_tf = std::move(tf);
  for (std::int32_t tid : rec.unique_token_ids) {
    const std::uint32_t df = ++token_df_[tid];
    if (df <= kDefaultMaxPostingDf) {
      posting_list_[tid].push_back(rec.page_id);
    } else if (df == kDefaultMaxPostingDf + 1u) {
      posting_list_.erase(tid);
    }
  }
  logical_start_to_page_id_[rec.logical_start] = rec.page_id;
  pages_.push_back(std::move(rec));
  used_bytes_ += add_bytes;
  total_tokens_ += n_tokens;
  return pages_.back().page_id;
}

bool DeepMetalRamStore::rehydrate_page_q4(int page_id, std::vector<std::uint8_t>& out_q4_kv) const {
  if (page_id < 0 || std::size_t(page_id) >= pages_.size()) return false;
  const auto& rec = pages_[std::size_t(page_id)];
  if (rec.spill_offset >= 0) {
    if (spill_fd_ < 0 || rec.spill_size == 0) {
      out_q4_kv.clear();
      return false;
    }
    out_q4_kv.resize(rec.spill_size);
    if (!pread_all(spill_fd_, out_q4_kv.data(), rec.spill_size, rec.spill_offset)) {
      out_q4_kv.clear();
      return false;
    }
    const std::uint32_t obs = crc32c(out_q4_kv.data(), out_q4_kv.size());
    if (obs != rec.payload_crc32c) {
      out_q4_kv.clear();
      return false;  // fail-closed on 1-bit NVMe disk corruption!
    }
    return true;
  }
  const std::uint32_t obs = crc32c(rec.q4_kv_payload.data(), rec.q4_kv_payload.size());
  if (obs != rec.payload_crc32c) {
    out_q4_kv.clear();
    return false;  // fail-closed on 1-bit corruption!
  }
  out_q4_kv = rec.q4_kv_payload;
  return true;
}

bool DeepMetalRamStore::rehydrate_page_f32(int page_id, std::array<std::vector<float>, kNumFullVisits>& out_k,
                                           std::array<std::vector<float>, kNumFullVisits>& out_v) const {
  std::vector<std::uint8_t> raw;
  if (!rehydrate_page_q4(page_id, raw)) return false;
  const auto& rec = pages_[std::size_t(page_id)];
  const std::size_t half_bytes = raw.size() / 2;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    out_k[std::size_t(fi)].resize(std::size_t(rec.n_tokens) * kKvDim);
    out_v[std::size_t(fi)].resize(std::size_t(rec.n_tokens) * kKvDim);
    const std::uint8_t* ksrc = raw.data() + std::size_t(fi) * std::size_t(rec.n_tokens) * kQ4RowBytes;
    const std::uint8_t* vsrc = raw.data() + half_bytes + std::size_t(fi) * std::size_t(rec.n_tokens) * kQ4RowBytes;
    for (int t = 0; t < rec.n_tokens; ++t) {
      unpack_q4_0_row(ksrc + std::size_t(t) * kQ4RowBytes, out_k[std::size_t(fi)].data() + std::size_t(t) * kKvDim);
      unpack_q4_0_row(vsrc + std::size_t(t) * kQ4RowBytes, out_v[std::size_t(fi)].data() + std::size_t(t) * kKvDim);
    }
  }
  return true;
}

std::vector<PageRetrievalHit> DeepMetalRamStore::retrieve_top_k(
    const std::array<std::vector<float>, kNumFullVisits>& q_visits, int n_q_tokens, int top_k,
    bool skip_taboo_suppressed, const std::array<RepulsorBasis, kNumFullVisits>* kv_repulsors, double repulsor_beta,
    double basin_penalty_weight, const std::vector<std::int32_t>* query_token_ids, double idf_weight) const {
  RetrievalOptions opts;
  opts.idf_weight = idf_weight;
  return retrieve_top_k_v3(q_visits, n_q_tokens, top_k, skip_taboo_suppressed, opts, kv_repulsors, repulsor_beta,
                           basin_penalty_weight, query_token_ids);
}

std::vector<PageRetrievalHit> DeepMetalRamStore::retrieve_top_k_v3(
    const std::array<std::vector<float>, kNumFullVisits>& q_visits, int n_q_tokens, int top_k,
    bool skip_taboo_suppressed, const RetrievalOptions& opts,
    const std::array<RepulsorBasis, kNumFullVisits>* kv_repulsors, double repulsor_beta,
    double basin_penalty_weight, const std::vector<std::int32_t>* query_token_ids,
    RetrievalStats* out_stats, const std::vector<std::int64_t>* active_gap_next_starts) const {
  if (out_stats) *out_stats = RetrievalStats{};
  if (n_q_tokens <= 0 || top_k <= 0 || pages_.empty()) return {};
  constexpr int kGqa = kQHeads / kKvHeads;  // 3
  constexpr std::size_t kSubStride = std::size_t(kNumFullVisits) * std::size_t(kKvDim);  // 8192
  const double idf_weight = opts.idf_weight;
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

  // Optional CompilerKV-inspired (arXiv:2602.08686) O(1) per-(visit, kv_head) retrieval-head weights.
  std::array<float, kNumFullVisits * kKvHeads> head_w{};
  if (opts.use_head_weights) {
    double wsum = 0.0;
    for (int i = 0; i < kNumFullVisits * kKvHeads; ++i) {
      const double w = std::max(0.0, double(opts.head_weights[std::size_t(i)]));
      head_w[std::size_t(i)] = float(w);
      wsum += w;
    }
    if (wsum > 1e-12) {
      for (auto& w : head_w) w = float(double(w) / wsum);
    } else {
      head_w.fill(1.0f / float(kNumFullVisits * kKvHeads));
    }
  } else {
    head_w.fill(1.0f / float(kNumFullVisits * kKvHeads));
  }

  // 0. Optional strictly causal generic token-IDF query weights (zero keywords/regex/future leakage).
  std::vector<std::pair<std::int32_t, double>> q_idf_terms;
  std::vector<std::int32_t> uniq_q_sorted;
  double q_idf_norm = 0.0;
  if (query_token_ids && !query_token_ids->empty() && !token_df_.empty() && idf_weight > 0.0) {
    uniq_q_sorted = *query_token_ids;
    std::sort(uniq_q_sorted.begin(), uniq_q_sorted.end());
    uniq_q_sorted.erase(std::unique(uniq_q_sorted.begin(), uniq_q_sorted.end()), uniq_q_sorted.end());
    const double n_docs = double(pages_.size());
    const std::uint32_t max_df = std::max<std::uint32_t>(1u, std::uint32_t(pages_.size() / 2));
    for (std::int32_t tid : uniq_q_sorted) {
      auto it = token_df_.find(tid);
      if (it == token_df_.end() || it->second == 0 || it->second > max_df) continue;
      const double w = idf_term_weight(n_docs, it->second);
      if (w > 0.0) {
        q_idf_terms.emplace_back(tid, w);
        q_idf_norm += w;
      }
    }
  }

  // 1. Pre-normalize per-token query vectors for:
  //    (a) baseline / #1337 online txt_pool soft-norm hybrid B_plus_0.5Ctxt_fix: q_hyb = unit(qp) + beta*(qp - txt_pool)/||qp||
  //    (b) #1447 coordinate-wise OasisKV Eq.3 (R_fix_phraw): q_su_ph = sum_r unit(q_{g,r}), q_au_ph = sum_r |unit(q_{g,r})|
  const double oasis_alpha = opts.oasis_radius_weight;
  const bool use_oasis = (oasis_alpha > 0.0 && total_sub_blocks_ >= 1);
  const double soft_q_beta = opts.soft_query_pool_weight;
  const bool have_txt_pool = (bg_q_count_ > 0);
  const bool use_soft_q = (soft_q_beta > 0.0 && (have_txt_pool || n_q_tokens >= 2));

  std::vector<float> q_hat(std::size_t(n_q_tokens) * kSubStride, 0.0f);
  std::vector<float> q_ctxt_soft;
  if (use_soft_q && use_oasis) q_ctxt_soft.assign(std::size_t(n_q_tokens) * kSubStride, 0.0f);
  std::vector<float> q_su_ph, q_au_ph;
  if (use_oasis) {
    q_su_ph.assign(std::size_t(n_q_tokens) * kSubStride, 0.0f);
    q_au_ph.assign(std::size_t(n_q_tokens) * kSubStride, 0.0f);
  }

  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    if (q_visits[std::size_t(fi)].size() < std::size_t(n_q_tokens) * kQHeads * kHeadDim) continue;
    const float* qv = q_visits[std::size_t(fi)].data();
    std::vector<float> q_raw_buf;
    std::vector<float> q_inv_norm;
    std::array<double, kKvDim> q_mean{};
    if (use_soft_q) {
      q_raw_buf.resize(std::size_t(n_q_tokens) * kKvDim, 0.0f);
      q_inv_norm.resize(std::size_t(n_q_tokens) * kKvHeads, 0.0f);
      if (have_txt_pool) {
        const double inv_cnt = 1.0 / double(bg_q_count_);
        const double* bgq = bg_q_sum_.data() + std::size_t(fi) * std::size_t(kKvDim);
        for (int c = 0; c < kKvDim; ++c) q_mean[std::size_t(c)] = bgq[c] * inv_cnt;
      }
    }
    for (int t = 0; t < n_q_tokens; ++t) {
      float* dst_visit = q_hat.data() + std::size_t(t) * kSubStride + std::size_t(fi) * kKvDim;
      for (int g = 0; g < kKvHeads; ++g) {
        double n2 = 0.0;
        std::array<float, kHeadDim> pooled{};
        for (int d = 0; d < kHeadDim; ++d) {
          double acc = 0.0;
          for (int r = 0; r < kGqa; ++r) {
            const int h = g * kGqa + r;
            acc += double(qv[(std::size_t(t) * kQHeads + std::size_t(h)) * kHeadDim + std::size_t(d)]);
          }
          const float v = float(acc / double(kGqa));
          pooled[std::size_t(d)] = v;
          n2 += double(v) * double(v);
        }
        const float inv = (n2 > 1e-18) ? float(1.0 / std::sqrt(n2)) : 0.0f;
        float* dst_h = dst_visit + std::size_t(g) * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) dst_h[d] = pooled[std::size_t(d)] * inv;
        if (use_soft_q) {
          q_inv_norm[std::size_t(t) * kKvHeads + std::size_t(g)] = inv;
          float* rdst = q_raw_buf.data() + std::size_t(t) * kKvDim + std::size_t(g) * kHeadDim;
          for (int d = 0; d < kHeadDim; ++d) {
            rdst[d] = pooled[std::size_t(d)];
            if (!have_txt_pool) q_mean[std::size_t(g * kHeadDim + d)] += double(pooled[std::size_t(d)]);
          }
        }
        if (use_oasis) {
          float* su_dst = q_su_ph.data() + std::size_t(t) * kSubStride + std::size_t(fi) * kKvDim + std::size_t(g) * kHeadDim;
          float* au_dst = q_au_ph.data() + std::size_t(t) * kSubStride + std::size_t(fi) * kKvDim + std::size_t(g) * kHeadDim;
          for (int r = 0; r < kGqa; ++r) {
            const int h = g * kGqa + r;
            const float* qh = qv + (std::size_t(t) * kQHeads + std::size_t(h)) * kHeadDim;
            double hn2 = 0.0;
            for (int d = 0; d < kHeadDim; ++d) hn2 += double(qh[d]) * double(qh[d]);
            const float hinv = (hn2 > 1e-18) ? float(1.0 / std::sqrt(hn2)) : 0.0f;
            for (int d = 0; d < kHeadDim; ++d) {
              const float u = qh[d] * hinv;
              su_dst[d] += u;
              au_dst[d] += std::fabs(u);
            }
          }
        }
      }
    }
    if (use_soft_q) {
      if (!have_txt_pool) {
        const double inv_nt = 1.0 / double(n_q_tokens);
        for (int c = 0; c < kKvDim; ++c) q_mean[std::size_t(c)] *= inv_nt;
      }
      const float bf = float(soft_q_beta);
      for (int t = 0; t < n_q_tokens; ++t) {
        float* dst_visit = q_hat.data() + std::size_t(t) * kSubStride + std::size_t(fi) * kKvDim;
        float* csoft_visit = use_oasis ? (q_ctxt_soft.data() + std::size_t(t) * kSubStride + std::size_t(fi) * kKvDim) : nullptr;
        const float* rsrc = q_raw_buf.data() + std::size_t(t) * kKvDim;
        for (int g = 0; g < kKvHeads; ++g) {
          const float inv = q_inv_norm[std::size_t(t) * kKvHeads + std::size_t(g)];
          const int base = g * kHeadDim;
          float* dst_h = dst_visit + base;
          float* csoft_h = csoft_visit ? (csoft_visit + base) : nullptr;
          for (int d = 0; d < kHeadDim; ++d) {
            const float v = rsrc[base + d];
            const float m = float(q_mean[std::size_t(base + d)]);
            const float q_s = (v - m) * inv;
            if (csoft_h) {
              csoft_h[d] = q_s;  // keep q_hat baseline for scale anchor; synergy blends z_oasis + 0.25*z_csoft
            } else {
              dst_h[d] = v * inv + bf * q_s;  // exact #1337 B_plus_0.5Ctxt_fix
            }
          }
        }
      }
    }
  }

  // 2. Causal corpus background mean and per-head RMS damping variance.
  const bool use_bg = (total_sub_blocks_ >= 16);
  std::array<float, kSubStride> bg_mean{};
  std::array<std::array<float, kKvHeads>, kNumFullVisits> bg_sigma_sq{};
  if (use_bg) {
    const double inv_sb = 1.0 / double(total_sub_blocks_);
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      for (int g = 0; g < kKvHeads; ++g) {
        double var_sum = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
          const std::size_t idx = std::size_t(fi) * kKvDim + std::size_t(g) * kHeadDim + std::size_t(d);
          const double m = bg_k_sum_[idx] * inv_sb;
          const double v = std::max(0.0, bg_k_sq_sum_[idx] * inv_sb - m * m);
          bg_mean[idx] = float(m);
          var_sum += v;
        }
        bg_sigma_sq[std::size_t(fi)][std::size_t(g)] = float(var_sum);
      }
    }
  }

  bool has_active_kv_rep = false;
  if (kv_repulsors) {
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      if ((*kv_repulsors)[std::size_t(fi)].rank > 0 &&
          (*kv_repulsors)[std::size_t(fi)].control_kind != RepulsorControlKind::Disabled) {
        has_active_kv_rep = true;
        break;
      }
    }
  }

  // 2b. Optional Stage-1 candidate shortlist for 100K+ parked pages (10M-28M+ scale).
  //     When n_pages <= coarse_scan_threshold (default 24,000, covering all <=5M runs), scans ALL pages exactly!
  const std::size_t n_pages = pages_.size();
  std::vector<std::size_t> cand_indices;
  const bool use_coarse = (opts.coarse_scan_threshold > 0 && n_pages > std::size_t(opts.coarse_scan_threshold));
  if (use_coarse) {
    std::vector<std::uint8_t> in_cand(n_pages, 0);
    // (a) Inverted rare-IDF posting list union (O(posting_list_size)).
    for (const auto& [tid, w] : q_idf_terms) {
      (void)w;
      auto pit = posting_list_.find(tid);
      if (pit == posting_list_.end()) continue;
      for (std::int32_t pid : pit->second) {
        if (pid >= 0 && std::size_t(pid) < n_pages && !in_cand[std::size_t(pid)]) {
          in_cand[std::size_t(pid)] = 1;
          cand_indices.push_back(std::size_t(pid));
        }
      }
    }
    // (b) Coarse [512] FP16 summary shortlist: mean cosine (+ #1337 txt_pool) AND query-dependent OasisKV Eq.3!
    std::array<float, kCoarsePageDims> q_coarse{};
    std::array<float, kCoarsePageDims> bg_coarse{};
    std::array<float, kCoarsePageDims> q_su_coarse{};
    std::array<float, kCoarsePageDims> q_au_coarse{};
    for (int ci = 0; ci < kCoarsePageDims; ++ci) {
      double bacc = 0.0;
      for (int k = 0; k < 16; ++k) bacc += double(bg_mean[std::size_t(ci * 16 + k)]);
      bg_coarse[std::size_t(ci)] = float(bacc / 16.0);
    }
    const float bf_c = float(soft_q_beta);
    for (int t = 0; t < n_q_tokens; ++t) {
      const float* qt = q_hat.data() + std::size_t(t) * kSubStride;
      const float* qcs = (use_soft_q && use_oasis) ? (q_ctxt_soft.data() + std::size_t(t) * kSubStride) : nullptr;
      for (int ci = 0; ci < kCoarsePageDims; ++ci) {
        float acc = 0.0f;
        for (int k = 0; k < 16; ++k) {
          const std::size_t idx = std::size_t(ci * 16 + k);
          acc += qcs ? (qt[idx] + bf_c * qcs[idx]) : qt[idx];
        }
        q_coarse[std::size_t(ci)] += acc;
      }
      if (use_oasis) {
        const float* qsu = q_su_ph.data() + std::size_t(t) * kSubStride;
        const float* qau = q_au_ph.data() + std::size_t(t) * kSubStride;
        for (int ci = 0; ci < kCoarsePageDims; ++ci) {
          float s_acc = 0.0f, a_acc = 0.0f;
          for (int k = 0; k < 16; ++k) {
            const std::size_t idx = std::size_t(ci * 16 + k);
            s_acc += qsu[idx];
            a_acc += qau[idx];
          }
          q_su_coarse[std::size_t(ci)] += s_acc;
          q_au_coarse[std::size_t(ci)] += a_acc;
        }
      }
    }
    double qcn2 = 0.0;
    for (float v : q_coarse) qcn2 += double(v) * double(v);
    if (qcn2 > 1e-18) {
      const float qinv = float(1.0 / std::sqrt(qcn2));
      for (float& v : q_coarse) v *= qinv;
    }
    std::vector<std::pair<float, std::size_t>> coarse_scores(n_pages);
    std::vector<std::pair<float, std::size_t>> coarse_oasis_scores;
    if (use_oasis) coarse_oasis_scores.resize(n_pages);
    const unsigned hw_c = std::thread::hardware_concurrency();
    const std::size_t nt_c = std::max<std::size_t>(1, std::min<std::size_t>(16, hw_c ? hw_c : 8));
    std::vector<std::thread> cpool;
    cpool.reserve(nt_c);
    const std::size_t cstride = (n_pages + nt_c - 1) / nt_c;
    const float oalpha_f = float(oasis_alpha);
    for (std::size_t ti = 0; ti < nt_c; ++ti) {
      const std::size_t cb = ti * cstride;
      const std::size_t ce = std::min(n_pages, cb + cstride);
      if (cb < ce) {
        cpool.emplace_back([&, cb, ce]() {
          for (std::size_t pi = cb; pi < ce; ++pi) {
            const auto& p = pages_[pi];
            if ((skip_taboo_suppressed && p.taboo_suppressed) || p.n_sub_blocks <= 0) {
              coarse_scores[pi] = {-1e9f, pi};
              if (use_oasis) coarse_oasis_scores[pi] = {-1e9f, pi};
              continue;
            }
            float dot = 0.0f, kn2 = 0.0f;
            for (int ci = 0; ci < kCoarsePageDims; ++ci) {
              const float kc = fp16_bits_to_f32(p.coarse_k_fp16[std::size_t(ci)]) - bg_coarse[std::size_t(ci)];
              dot += q_coarse[std::size_t(ci)] * kc;
              kn2 += kc * kc;
            }
            const float sc = (kn2 > 1e-18f) ? (dot / std::sqrt(kn2)) : -1e9f;
            coarse_scores[pi] = {sc, pi};
            if (use_oasis) {
              if (p.has_coarse_oasis) {
                float odot = 0.0f;
                for (int ci = 0; ci < kCoarsePageDims; ++ci) {
                  const float cc = fp16_bits_to_f32(p.coarse_c_fp16[std::size_t(ci)]);
                  const float cr = fp16_bits_to_f32(p.coarse_r_fp16[std::size_t(ci)]);
                  odot += q_su_coarse[std::size_t(ci)] * cc + oalpha_f * q_au_coarse[std::size_t(ci)] * cr;
                }
                coarse_oasis_scores[pi] = {odot, pi};
              } else {
                coarse_oasis_scores[pi] = {sc, pi};
              }
            }
          }
        });
      }
    }
    for (auto& th : cpool) th.join();
    const std::size_t take_c = std::min<std::size_t>(n_pages, std::size_t(std::max(top_k, opts.coarse_shortlist_k)));
    auto cmp_desc = [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    };
    if (!use_oasis) {
      std::partial_sort(coarse_scores.begin(), coarse_scores.begin() + take_c, coarse_scores.end(), cmp_desc);
      for (std::size_t i = 0; i < take_c; ++i) {
        const std::size_t pi = coarse_scores[i].second;
        if (!in_cand[pi]) {
          in_cand[pi] = 1;
          cand_indices.push_back(pi);
        }
      }
    } else {
      // Union query-dependent OasisKV Eq.3 coarse top-K with mean/txt_pool coarse top-K so both views reach Stage-2!
      const std::size_t take_o = use_soft_q ? std::max<std::size_t>(1, (take_c + 1) / 2) : take_c;
      const std::size_t take_m = use_soft_q ? std::max<std::size_t>(1, take_c / 2) : std::min<std::size_t>(n_pages, take_c / 4);
      std::partial_sort(coarse_oasis_scores.begin(), coarse_oasis_scores.begin() + take_o, coarse_oasis_scores.end(), cmp_desc);
      for (std::size_t i = 0; i < take_o; ++i) {
        const std::size_t pi = coarse_oasis_scores[i].second;
        if (!in_cand[pi]) {
          in_cand[pi] = 1;
          cand_indices.push_back(pi);
        }
      }
      if (take_m > 0) {
        std::partial_sort(coarse_scores.begin(), coarse_scores.begin() + take_m, coarse_scores.end(), cmp_desc);
        for (std::size_t i = 0; i < take_m; ++i) {
          const std::size_t pi = coarse_scores[i].second;
          if (!in_cand[pi]) {
            in_cand[pi] = 1;
            cand_indices.push_back(pi);
          }
        }
      }
    }
    std::sort(cand_indices.begin(), cand_indices.end());
  } else {
    cand_indices.resize(n_pages);
    std::iota(cand_indices.begin(), cand_indices.end(), 0);
  }

  // 3. Deterministic parallel fine page scoring over cand_indices (exact 4x8x1024 + coordinate-wise OasisKV Eq.3).
  const std::size_t n_cand = cand_indices.size();
  std::vector<PageRetrievalHit> scored(n_cand);
  std::vector<double> fine_kv_cos(n_cand, 0.0);
  std::vector<double> fine_oasis(n_cand, 0.0);
  std::vector<double> fine_csoft(n_cand, 0.0);
  std::vector<double> fine_idf(n_cand, 0.0);
  std::vector<double> fine_pen(n_cand, 0.0);
  std::vector<std::uint8_t> valid(n_cand, 0);
  std::vector<std::uint8_t> has_fine_oasis(n_cand, 0);
  const int k_focus = std::min<int>(8, n_q_tokens);
  const double inv_total_heads = 1.0 / double(kNumFullVisits * kKvHeads);
  const float oalpha_fine = float(oasis_alpha);

  auto score_page_kv_exact = [&](const ParkedPageRecord& p, std::vector<double>& best_t,
                                 std::vector<double>& best_ot, std::vector<double>& best_ct,
                                 std::array<float, kSubStride>& k_norm, std::array<float, kKvDim>& k_raw_fi,
                                 std::array<float, kKvDim>& k_cen_fi, double& out_kv_cos, double& out_oasis,
                                 double& out_csoft, double& out_pen, bool& out_has_oasis) {
    std::fill(best_t.begin(), best_t.end(), -1e9);
    if (use_oasis) std::fill(best_ot.begin(), best_ot.end(), -1e9);
    if (use_oasis && use_soft_q) std::fill(best_ct.begin(), best_ct.end(), -1e9);
    double max_sub_basin = 0.0;
    const int n_sub = std::max(1, p.n_sub_blocks);
    const bool page_has_oasis =
        use_oasis && !p.k_oasis.c_i8.empty() && !p.k_oasis.r_u8.empty() &&
        p.k_oasis.c_i8.size() == std::size_t(n_sub) * kSubStride;
    out_has_oasis = page_has_oasis;
    constexpr std::size_t kHeadStride = std::size_t(kNumFullVisits) * std::size_t(kKvHeads);

    for (int sb = 0; sb < n_sub; ++sb) {
      const std::uint16_t* sb_src = p.k_centroid_fp16.data() + std::size_t(sb) * kSubStride;
      double sub_basin_sum = 0.0;
      int sub_basin_cnt = 0;

      for (int fi = 0; fi < kNumFullVisits; ++fi) {
        const std::uint16_t* src_fi = sb_src + std::size_t(fi) * kKvDim;
        const float* bg_fi = bg_mean.data() + std::size_t(fi) * kKvDim;
        for (int c = 0; c < kKvDim; ++c) {
          const float raw_v = fp16_bits_to_f32(src_fi[c]);
          k_raw_fi[std::size_t(c)] = raw_v;
          k_cen_fi[std::size_t(c)] = raw_v - bg_fi[c];
        }
        if (has_active_kv_rep) {
          const auto& basis = (*kv_repulsors)[std::size_t(fi)];
          if (basis.rank > 0 && basis.control_kind != RepulsorControlKind::Disabled) {
            sub_basin_sum += repulsor_unit_beta_score(k_raw_fi.data(), basis);
            ++sub_basin_cnt;
            if (repulsor_beta != 0.0) {
              for (int r = 0; r < basis.rank; ++r) {
                const double* ur = basis.u_bad.data() + std::size_t(r) * std::size_t(kKvDim);
                double dot = 0.0;
                for (int c = 0; c < kKvDim; ++c) dot += double(k_cen_fi[std::size_t(c)]) * ur[c];
                const double scale = repulsor_beta * dot;
                for (int c = 0; c < kKvDim; ++c) k_cen_fi[std::size_t(c)] = float(double(k_cen_fi[std::size_t(c)]) - scale * ur[c]);
              }
            }
          }
        }
        float* kn_fi = k_norm.data() + std::size_t(fi) * kKvDim;
        for (int g = 0; g < kKvHeads; ++g) {
          const float* kc_h = k_cen_fi.data() + std::size_t(g) * kHeadDim;
          float n2 = 0.0f;
          for (int d = 0; d < kHeadDim; ++d) n2 += kc_h[d] * kc_h[d];
          const float denom = n2 + bg_sigma_sq[std::size_t(fi)][std::size_t(g)] + 1e-12f;
          const float inv = (n2 > 1e-18f) ? (1.0f / std::sqrt(denom)) : 0.0f;
          float* kn_h = kn_fi + std::size_t(g) * kHeadDim;
          for (int d = 0; d < kHeadDim; ++d) kn_h[d] = kc_h[d] * inv;
        }
      }
      if (sub_basin_cnt > 0) {
        max_sub_basin = std::max(max_sub_basin, sub_basin_sum / double(sub_basin_cnt));
      }

      // Exact MaxSim across all content query tokens against this L1-resident normalized sub-block.
      if (!opts.use_head_weights) {
        for (int t = 0; t < n_q_tokens; ++t) {
          const float* qt = q_hat.data() + std::size_t(t) * kSubStride;
          float acc = 0.0f;
          for (std::size_t i = 0; i < kSubStride; ++i) acc += qt[i] * k_norm[i];
          const double sim = double(acc) * inv_total_heads;
          if (sim > best_t[std::size_t(t)]) best_t[std::size_t(t)] = sim;
        }
        if (use_oasis && use_soft_q) {
          for (int t = 0; t < n_q_tokens; ++t) {
            const float* qcs = q_ctxt_soft.data() + std::size_t(t) * kSubStride;
            float acc = 0.0f;
            for (std::size_t i = 0; i < kSubStride; ++i) acc += qcs[i] * k_norm[i];
            const double sim = double(acc) * inv_total_heads;
            if (sim > best_ct[std::size_t(t)]) best_ct[std::size_t(t)] = sim;
          }
        }
      } else {
        for (int t = 0; t < n_q_tokens; ++t) {
          const float* qt = q_hat.data() + std::size_t(t) * kSubStride;
          double sim = 0.0;
          for (int hidx = 0; hidx < kNumFullVisits * kKvHeads; ++hidx) {
            const float hw = head_w[std::size_t(hidx)];
            if (hw == 0.0f) continue;
            const std::size_t base = std::size_t(hidx) * kHeadDim;
            float hdot = 0.0f;
            for (int d = 0; d < kHeadDim; ++d) hdot += qt[base + std::size_t(d)] * k_norm[base + std::size_t(d)];
            sim += double(hw) * double(hdot);
          }
          if (sim > best_t[std::size_t(t)]) best_t[std::size_t(t)] = sim;
        }
        if (use_oasis && use_soft_q) {
          for (int t = 0; t < n_q_tokens; ++t) {
            const float* qcs = q_ctxt_soft.data() + std::size_t(t) * kSubStride;
            double sim = 0.0;
            for (int hidx = 0; hidx < kNumFullVisits * kKvHeads; ++hidx) {
              const float hw = head_w[std::size_t(hidx)];
              if (hw == 0.0f) continue;
              const std::size_t base = std::size_t(hidx) * kHeadDim;
              float hdot = 0.0f;
              for (int d = 0; d < kHeadDim; ++d) hdot += qcs[base + std::size_t(d)] * k_norm[base + std::size_t(d)];
              sim += double(hw) * double(hdot);
            }
            if (sim > best_ct[std::size_t(t)]) best_ct[std::size_t(t)] = sim;
          }
        }
      }

      // True coordinate-wise OasisKV Eq.3: (1/VG) * sum_{v,g} (q_su_ph . c_b + alpha * q_au_ph . r_b).
      if (page_has_oasis) {
        const std::int8_t* csrc = p.k_oasis.c_i8.data() + std::size_t(sb) * kSubStride;
        const std::uint8_t* rsrc = p.k_oasis.r_u8.data() + std::size_t(sb) * kSubStride;
        const std::uint16_t* cs = p.k_oasis.c_scale_fp16.data() + std::size_t(sb) * kHeadStride;
        const std::uint16_t* rs = p.k_oasis.r_scale_fp16.data() + std::size_t(sb) * kHeadStride;
        std::array<float, kHeadStride> c_sc{}, r_sc{};
        for (std::size_t h = 0; h < kHeadStride; ++h) {
          c_sc[h] = fp16_bits_to_f32(cs[h]) * (1.0f / 127.0f);
          r_sc[h] = fp16_bits_to_f32(rs[h]) * (1.0f / 255.0f) * oalpha_fine;
        }
        for (int t = 0; t < n_q_tokens; ++t) {
          const float* qsu = q_su_ph.data() + std::size_t(t) * kSubStride;
          const float* qau = q_au_ph.data() + std::size_t(t) * kSubStride;
          double osum = 0.0;
          for (std::size_t h = 0; h < kHeadStride; ++h) {
            const float hw = opts.use_head_weights ? head_w[h] : float(inv_total_heads);
            if (hw == 0.0f) continue;
            const std::size_t base = h * std::size_t(kHeadDim);
            float dc = 0.0f, dr = 0.0f;
            for (int d = 0; d < kHeadDim; ++d) {
              dc += qsu[base + std::size_t(d)] * float(csrc[base + std::size_t(d)]);
              dr += qau[base + std::size_t(d)] * float(rsrc[base + std::size_t(d)]);
            }
            osum += double(hw) * (double(dc) * double(c_sc[h]) + double(dr) * double(r_sc[h]));
          }
          if (osum > best_ot[std::size_t(t)]) best_ot[std::size_t(t)] = osum;
        }
      }
    }

    auto top_k_mean = [&](std::vector<double>& v) {
      std::partial_sort(v.begin(), v.begin() + k_focus, v.end(), std::greater<double>());
      double s = 0.0;
      for (int i = 0; i < k_focus; ++i) s += v[std::size_t(i)];
      return s / double(k_focus);
    };
    out_kv_cos = top_k_mean(best_t);
    out_oasis = page_has_oasis ? top_k_mean(best_ot) : out_kv_cos;
    out_csoft = (use_oasis && use_soft_q) ? top_k_mean(best_ct) : 0.0;
    const double bscore = has_active_kv_rep ? max_sub_basin : p.basin_score;
    out_pen = (basin_penalty_weight > 0.0 && has_active_kv_rep && repulsor_beta != 0.0)
                  ? (basin_penalty_weight * repulsor_beta * bscore)
                  : 0.0;
  };

  auto worker = [&](std::size_t c_begin, std::size_t c_end) {
    std::vector<double> best_t(static_cast<std::size_t>(n_q_tokens), -1e9);
    std::vector<double> best_ot(use_oasis ? static_cast<std::size_t>(n_q_tokens) : 0, -1e9);
    std::vector<double> best_ct((use_oasis && use_soft_q) ? static_cast<std::size_t>(n_q_tokens) : 0, -1e9);
    std::array<float, kSubStride> k_norm{};
    std::array<float, kKvDim> k_raw_fi{};
    std::array<float, kKvDim> k_cen_fi{};

    for (std::size_t ci = c_begin; ci < c_end; ++ci) {
      const std::size_t pi = cand_indices[ci];
      const auto& p = pages_[pi];
      if ((skip_taboo_suppressed && p.taboo_suppressed) || p.n_sub_blocks <= 0) continue;

      double kv_cos = 0.0, oasis_sc = 0.0, csoft_sc = 0.0, pen = 0.0;
      bool page_oasis = false;
      score_page_kv_exact(p, best_t, best_ot, best_ct, k_norm, k_raw_fi, k_cen_fi, kv_cos, oasis_sc, csoft_sc, pen, page_oasis);

      double idf_score = 0.0;
      if (q_idf_norm > 1e-12 && !p.unique_token_ids.empty()) {
        double matched_w = 0.0;
        for (const auto& [tid, w] : q_idf_terms) {
          if (std::binary_search(p.unique_token_ids.begin(), p.unique_token_ids.end(), tid)) {
            matched_w += w;
          }
        }
        idf_score = matched_w / q_idf_norm;
      }
      const double raw = kv_cos + idf_weight * idf_score;

      PageRetrievalHit h;
      h.page_id = p.page_id;
      h.logical_start = p.logical_start;
      h.logical_end = p.logical_end;
      h.raw_query_score = raw;
      h.repulsor_penalty = pen;
      h.final_score = raw - pen;
      h.suppressed = p.taboo_suppressed;
      h.hop_pass = 1;
      scored[ci] = h;
      fine_kv_cos[ci] = kv_cos;
      fine_oasis[ci] = oasis_sc;
      fine_csoft[ci] = csoft_sc;
      fine_idf[ci] = idf_score;
      fine_pen[ci] = pen;
      valid[ci] = 1;
      has_fine_oasis[ci] = page_oasis ? 1 : 0;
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

  // 3a. Project coordinate-wise OasisKV Eq.3 (and optional #1337 C_txt_soft synergy) onto fine_kv_cos's exact
  //     mean/std scale so Eq.3 ranking is 100% preserved while remaining balanced with idf_weight.
  double oasis_mu_b = 0.0, oasis_sd_b = 1.0, oasis_mu_o = 0.0, oasis_sd_o = 1.0;
  double oasis_mu_c = 0.0, oasis_sd_c = 1.0, oasis_sd_comb = 1.0;
  bool oasis_projected = false;
  if (use_oasis) {
    std::size_t cnt_o = 0;
    double sb = 0.0, sb2 = 0.0, so = 0.0, so2 = 0.0, sc = 0.0, sc2 = 0.0;
    for (std::size_t ci = 0; ci < n_cand; ++ci) {
      if (!valid[ci] || !has_fine_oasis[ci]) continue;
      ++cnt_o;
      sb += fine_kv_cos[ci];
      sb2 += fine_kv_cos[ci] * fine_kv_cos[ci];
      so += fine_oasis[ci];
      so2 += fine_oasis[ci] * fine_oasis[ci];
      if (use_soft_q) {
        sc += fine_csoft[ci];
        sc2 += fine_csoft[ci] * fine_csoft[ci];
      }
    }
    if (cnt_o >= 2) {
      const double inv_n = 1.0 / double(cnt_o);
      oasis_mu_b = sb * inv_n;
      oasis_sd_b = std::sqrt(std::max(1e-12, sb2 * inv_n - oasis_mu_b * oasis_mu_b));
      oasis_mu_o = so * inv_n;
      oasis_sd_o = std::sqrt(std::max(1e-12, so2 * inv_n - oasis_mu_o * oasis_mu_o));
      if (use_soft_q) {
        oasis_mu_c = sc * inv_n;
        oasis_sd_c = std::sqrt(std::max(1e-12, sc2 * inv_n - oasis_mu_c * oasis_mu_c));
        // Exact EXP_synergy_phraw64_plus_Ctxt: z_oasis + 0.25 * z_csoft (re-standardized to unit std).
        double zc_sum = 0.0, zc_sq = 0.0;
        for (std::size_t ci = 0; ci < n_cand; ++ci) {
          if (!valid[ci] || !has_fine_oasis[ci]) continue;
          const double zo = (fine_oasis[ci] - oasis_mu_o) / oasis_sd_o;
          const double zc = (fine_csoft[ci] - oasis_mu_c) / oasis_sd_c;
          const double comb = zo + 0.5 * soft_q_beta * zc;  // soft_q_beta=0.50 => 0.25 exact synergy weight!
          zc_sum += comb;
          zc_sq += comb * comb;
        }
        const double zc_m = zc_sum * inv_n;
        oasis_sd_comb = std::sqrt(std::max(1e-12, zc_sq * inv_n - zc_m * zc_m));
      }
      for (std::size_t ci = 0; ci < n_cand; ++ci) {
        if (!valid[ci] || !has_fine_oasis[ci]) continue;
        const double zo = (fine_oasis[ci] - oasis_mu_o) / oasis_sd_o;
        double z_eff = zo;
        if (use_soft_q) {
          const double zc = (fine_csoft[ci] - oasis_mu_c) / oasis_sd_c;
          z_eff = (zo + 0.5 * soft_q_beta * zc) / oasis_sd_comb;
        }
        const double kv_eff = oasis_mu_b + z_eff * oasis_sd_b;
        fine_kv_cos[ci] = kv_eff;
        scored[ci].raw_query_score = kv_eff + idf_weight * fine_idf[ci];
        scored[ci].final_score = scored[ci].raw_query_score - fine_pen[ci];
      }
      oasis_projected = true;
    }
  }

  std::vector<PageRetrievalHit> hits;
  hits.reserve(n_cand);
  std::unordered_map<int, double> page_idf_by_id;
  if (opts.min_idf_ratio > 0.0) page_idf_by_id.reserve(n_cand);
  for (std::size_t ci = 0; ci < n_cand; ++ci) {
    if (valid[ci]) {
      hits.push_back(scored[ci]);
      if (opts.min_idf_ratio > 0.0) page_idf_by_id[scored[ci].page_id] = fine_idf[ci];
    }
  }
  std::stable_sort(hits.begin(), hits.end(), [](const PageRetrievalHit& a, const PageRetrievalHit& b) {
    if (a.final_score != b.final_score) return a.final_score > b.final_score;
    return a.page_id < b.page_id;
  });

  // 3b. Optional general score-knee distractor pruning (drops weak low-IDF padding pages below
  //     min_idf_ratio * peak_idf so sibling distractors cannot flood context or poison Pass-2 bridging).
  if (opts.min_idf_ratio > 0.0 && !hits.empty()) {
    double peak_idf = 0.0;
    const int scan_n = std::min<int>(top_k, int(hits.size()));
    for (int i = 0; i < scan_n; ++i) {
      auto it = page_idf_by_id.find(hits[std::size_t(i)].page_id);
      if (it != page_idf_by_id.end()) peak_idf = std::max(peak_idf, it->second);
    }
    if (peak_idf >= 0.20) {
      const double floor_idf = opts.min_idf_ratio * peak_idf;
      std::vector<PageRetrievalHit> pruned;
      pruned.reserve(std::size_t(scan_n));
      for (int i = 0; i < int(hits.size()) && int(pruned.size()) < top_k; ++i) {
        const auto& h = hits[std::size_t(i)];
        auto it = page_idf_by_id.find(h.page_id);
        const double hidf = (it != page_idf_by_id.end()) ? it->second : 0.0;
        if (i == 0 || hidf >= floor_idf) pruned.push_back(h);
      }
      hits = std::move(pruned);
    }
  }

  // 4. Optional v3 general 2-hop rare-IDF bridge expansion (strictly causal, zero regex/domain rules).
  if (opts.two_hop_bridge && !hits.empty() && top_k > 1 && !token_df_.empty()) {
    const int k1 = (opts.two_hop_pass1_k > 0) ? std::min(top_k, opts.two_hop_pass1_k)
                                              : std::max(2, top_k / 2);
    const int take_p1 = std::min<int>(k1, int(hits.size()));
    const int k2 = top_k - take_p1;
    if (k2 > 0) {
      std::vector<PageRetrievalHit> pass1(hits.begin(), hits.begin() + take_p1);
      std::vector<std::uint8_t> picked(n_pages, 0);
      for (const auto& h : pass1) {
        if (h.page_id >= 0 && std::size_t(h.page_id) < n_pages) picked[std::size_t(h.page_id)] = 1;
      }

      // Extract rarest causal bridge tokens from Pass-1 pages (not already in the query).
      const double n_docs = double(n_pages);
      const std::uint32_t max_bridge_df = std::max<std::uint32_t>(8u, std::uint32_t(n_pages / 1000u));
      std::unordered_map<std::int32_t, double> bridge_w_map;
      for (const auto& h : pass1) {
        const auto& rec = pages_[std::size_t(h.page_id)];
        for (std::int32_t tid : rec.unique_token_ids) {
          if (!uniq_q_sorted.empty() && std::binary_search(uniq_q_sorted.begin(), uniq_q_sorted.end(), tid)) continue;
          auto it = token_df_.find(tid);
          if (it == token_df_.end() || it->second < 2u || it->second > max_bridge_df) continue;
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
        // Lookup fine kv_cos/pen by page_id when already computed in Stage 2.
        std::unordered_map<int, std::pair<double, double>> page_kv_pen;
        page_kv_pen.reserve(n_cand);
        for (std::size_t ci = 0; ci < n_cand; ++ci) {
          if (valid[ci]) page_kv_pen[scored[ci].page_id] = {fine_kv_cos[ci], fine_pen[ci]};
        }
        // Gather candidate pages via inverted posting_list_ for bridge terms (exact since df <= max_bridge_df <= cap).
        std::vector<std::size_t> b_cands;
        std::vector<std::uint8_t> seen(n_pages, 0);
        for (const auto& [tid, w] : bridge_terms) {
          (void)w;
          auto pit = posting_list_.find(tid);
          if (pit != posting_list_.end()) {
            for (std::int32_t pid : pit->second) {
              if (pid >= 0 && std::size_t(pid) < n_pages && !picked[std::size_t(pid)] && !seen[std::size_t(pid)]) {
                seen[std::size_t(pid)] = 1;
                b_cands.push_back(std::size_t(pid));
              }
            }
          } else {
            for (std::size_t pi = 0; pi < n_pages; ++pi) {
              if (!picked[pi] && !seen[pi] &&
                  std::binary_search(pages_[pi].unique_token_ids.begin(), pages_[pi].unique_token_ids.end(), tid)) {
                seen[pi] = 1;
                b_cands.push_back(pi);
              }
            }
          }
        }
        std::vector<PageRetrievalHit> pass2;
        pass2.reserve(b_cands.size());
        if (!opts.bridge_relative_idf_knee) {
          for (std::size_t pi : b_cands) {
            const auto& p = pages_[pi];
            if ((skip_taboo_suppressed && p.taboo_suppressed) || p.n_sub_blocks <= 0) continue;
            double matched_w = 0.0;
            for (const auto& [tid, w] : bridge_terms) {
              if (std::binary_search(p.unique_token_ids.begin(), p.unique_token_ids.end(), tid)) matched_w += w;
            }
            const double b_idf = matched_w / bridge_norm;
            if (opts.min_idf_ratio > 0.0 && b_idf < opts.min_idf_ratio) continue;
            double kv_c = 0.0, pen_c = 0.0;
            auto kit = page_kv_pen.find(p.page_id);
            if (kit != page_kv_pen.end()) {
              kv_c = kit->second.first;
              pen_c = kit->second.second;
            }
            PageRetrievalHit h;
            h.page_id = p.page_id;
            h.logical_start = p.logical_start;
            h.logical_end = p.logical_end;
            h.raw_query_score = 0.5 * kv_c + std::max(0.6, idf_weight) * b_idf;
            h.repulsor_penalty = pen_c;
            h.final_score = h.raw_query_score - pen_c;
            h.suppressed = p.taboo_suppressed;
            h.hop_pass = 2;
            pass2.push_back(h);
          }
        } else {
          // Scale-invariant Pass-2 bridge knee (matches Pass-1 relative to peak_b_idf) + fine KV score for top-64!
          std::vector<std::pair<double, std::size_t>> b_scored;
          b_scored.reserve(b_cands.size());
          double peak_b_idf = 0.0;
          for (std::size_t pi : b_cands) {
            const auto& p = pages_[pi];
            if ((skip_taboo_suppressed && p.taboo_suppressed) || p.n_sub_blocks <= 0) continue;
            double matched_w = 0.0;
            for (const auto& [tid, w] : bridge_terms) {
              if (std::binary_search(p.unique_token_ids.begin(), p.unique_token_ids.end(), tid)) matched_w += w;
            }
            const double b_idf = matched_w / bridge_norm;
            if (b_idf > 0.0) {
              if (b_idf > peak_b_idf) peak_b_idf = b_idf;
              b_scored.emplace_back(b_idf, pi);
            }
          }
          const double floor_b_idf = (opts.min_idf_ratio > 0.0) ? (opts.min_idf_ratio * peak_b_idf) : 0.0;
          std::vector<std::pair<double, std::size_t>> b_surv;
          b_surv.reserve(b_scored.size());
          for (const auto& [bi, pi] : b_scored) {
            if (bi >= floor_b_idf) b_surv.emplace_back(bi, pi);
          }
          std::stable_sort(b_surv.begin(), b_surv.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
          });
          if (b_surv.size() > 64) b_surv.resize(64);
          std::vector<double> tmp_bt(static_cast<std::size_t>(n_q_tokens), -1e9);
          std::vector<double> tmp_bot(use_oasis ? static_cast<std::size_t>(n_q_tokens) : 0, -1e9);
          std::vector<double> tmp_bct((use_oasis && use_soft_q) ? static_cast<std::size_t>(n_q_tokens) : 0, -1e9);
          std::array<float, kSubStride> tmp_kn{};
          std::array<float, kKvDim> tmp_kr{}, tmp_kc{};
          for (const auto& [b_idf, pi] : b_surv) {
            const auto& p = pages_[pi];
            double kv_c = 0.0, pen_c = 0.0;
            auto kit = page_kv_pen.find(p.page_id);
            if (kit != page_kv_pen.end()) {
              kv_c = kit->second.first;
              pen_c = kit->second.second;
            } else {
              double oasis_sc = 0.0, csoft_sc = 0.0;
              bool has_o = false;
              score_page_kv_exact(p, tmp_bt, tmp_bot, tmp_bct, tmp_kn, tmp_kr, tmp_kc, kv_c, oasis_sc, csoft_sc, pen_c, has_o);
              if (oasis_projected && has_o) {
                const double zo = (oasis_sc - oasis_mu_o) / oasis_sd_o;
                double z_eff = zo;
                if (use_soft_q) {
                  const double zc = (csoft_sc - oasis_mu_c) / oasis_sd_c;
                  z_eff = (zo + 0.5 * soft_q_beta * zc) / oasis_sd_comb;
                }
                kv_c = oasis_mu_b + z_eff * oasis_sd_b;
              }
            }
            PageRetrievalHit h;
            h.page_id = p.page_id;
            h.logical_start = p.logical_start;
            h.logical_end = p.logical_end;
            h.raw_query_score = 0.5 * kv_c + std::max(0.6, idf_weight) * b_idf;
            h.repulsor_penalty = pen_c;
            h.final_score = h.raw_query_score - pen_c;
            h.suppressed = p.taboo_suppressed;
            h.hop_pass = 2;
            pass2.push_back(h);
          }
        }
        std::stable_sort(pass2.begin(), pass2.end(), [](const PageRetrievalHit& a, const PageRetrievalHit& b) {
          if (a.final_score != b.final_score) return a.final_score > b.final_score;
          return a.page_id < b.page_id;
        });
        for (int i = 0; i < std::min<int>(k2, int(pass2.size())); ++i) {
          picked[std::size_t(pass2[std::size_t(i)].page_id)] = 1;
          pass1.push_back(pass2[std::size_t(i)]);
        }
      }
      // Backfill if bridge pass yielded fewer than k2 pages.
      for (const auto& h : hits) {
        if (int(pass1.size()) >= top_k) break;
        if (h.page_id >= 0 && std::size_t(h.page_id) < n_pages && !picked[std::size_t(h.page_id)]) {
          picked[std::size_t(h.page_id)] = 1;
          pass1.push_back(h);
        }
      }
      hits = std::move(pass1);
    }
  }

  if (int(hits.size()) > top_k) hits.resize(std::size_t(top_k));
  const int primary_count = int(hits.size());
  int cont_count = 0;

  // 5. Optional general contiguous P -> P+1 continuation halo (strictly chronological via logical_end lookup,
  //    deduplicated, capped at max_rehydrate_pages; zero pack-specific offsets or patterns).
  //    Also includes any active-VRAM kept-hot page whose immediate successor P+1 was parked to Host RAM.
  if (opts.continuation_halo_pages > 0 && (!hits.empty() || (active_gap_next_starts && !active_gap_next_starts->empty()))) {
    const int cap = (opts.max_rehydrate_pages > 0)
                        ? opts.max_rehydrate_pages
                        : (top_k * (1 + opts.continuation_halo_pages));
    std::vector<std::uint8_t> in_out(n_pages, 0);
    for (const auto& h : hits) {
      if (h.page_id >= 0 && std::size_t(h.page_id) < n_pages) in_out[std::size_t(h.page_id)] = 1;
    }
    auto append_cont_from = [&](std::int64_t next_ls, double parent_score) {
      for (int step = 0; step < opts.continuation_halo_pages && int(hits.size()) < cap; ++step) {
        const int next_pid = find_page_by_logical_start(next_ls);
        if (next_pid < 0 || std::size_t(next_pid) >= n_pages) break;
        const auto& np = pages_[std::size_t(next_pid)];
        next_ls = np.logical_end;
        if (in_out[std::size_t(next_pid)]) continue;
        if ((skip_taboo_suppressed && np.taboo_suppressed) || np.n_sub_blocks <= 0) continue;
        PageRetrievalHit ch;
        ch.page_id = np.page_id;
        ch.logical_start = np.logical_start;
        ch.logical_end = np.logical_end;
        ch.raw_query_score = parent_score;
        ch.repulsor_penalty = 0.0;
        ch.final_score = parent_score;
        ch.suppressed = np.taboo_suppressed;
        ch.hop_pass = 3;
        in_out[std::size_t(next_pid)] = 1;
        hits.push_back(ch);
        ++cont_count;
      }
    };
    const std::size_t n_prim = hits.size();
    for (std::size_t i = 0; i < n_prim && int(hits.size()) < cap; ++i) {
      if (hits[i].hop_pass == 3) continue;
      append_cont_from(hits[i].logical_end, hits[i].final_score);
    }
    const double base_gap_score = hits.empty() ? 1.0 : hits.front().final_score;
    if (active_gap_next_starts) {
      for (std::int64_t next_ls : *active_gap_next_starts) {
        if (int(hits.size()) >= cap) break;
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

std::vector<PageRetrievalHit> DeepMetalRamStore::retrieve_bm25_top_k(const std::vector<std::int32_t>& query_token_ids,
                                                                     int top_k, double k1, double b) const {
  if (top_k <= 0 || pages_.empty() || query_token_ids.empty()) return {};
  std::vector<std::int32_t> uniq_q = query_token_ids;
  std::sort(uniq_q.begin(), uniq_q.end());
  uniq_q.erase(std::unique(uniq_q.begin(), uniq_q.end()), uniq_q.end());

  const double N = double(pages_.size());
  const double avgdl = std::max(1.0, double(total_tokens_) / N);
  std::vector<std::pair<std::int32_t, double>> q_terms;
  q_terms.reserve(uniq_q.size());
  for (std::int32_t tid : uniq_q) {
    auto it = token_df_.find(tid);
    if (it == token_df_.end() || it->second == 0) continue;
    const double df = double(it->second);
    // Robertson-Sparck Jones Okapi BM25 IDF (non-negative floor).
    const double idf = std::log(1.0 + (N - df + 0.5) / (df + 0.5));
    if (idf > 0.0) q_terms.emplace_back(tid, idf);
  }
  if (q_terms.empty()) return {};

  std::vector<PageRetrievalHit> scored;
  scored.reserve(pages_.size());
  for (const auto& p : pages_) {
    const double dl = double(std::max(1, p.n_tokens));
    const double denom_base = k1 * (1.0 - b + b * (dl / avgdl));
    double s = 0.0;
    if (!p.token_tf.empty()) {
      for (const auto& [tid, idf] : q_terms) {
        auto it = std::lower_bound(p.token_tf.begin(), p.token_tf.end(), tid,
                                   [](const auto& kv, std::int32_t key) { return kv.first < key; });
        if (it != p.token_tf.end() && it->first == tid) {
          const double tf = double(it->second);
          s += idf * ((tf * (k1 + 1.0)) / (tf + denom_base));
        }
      }
    } else if (!p.unique_token_ids.empty()) {
      for (const auto& [tid, idf] : q_terms) {
        if (std::binary_search(p.unique_token_ids.begin(), p.unique_token_ids.end(), tid)) {
          s += idf * ((1.0 * (k1 + 1.0)) / (1.0 + denom_base));
        }
      }
    }
    if (s > 0.0) {
      PageRetrievalHit h;
      h.page_id = p.page_id;
      h.logical_start = p.logical_start;
      h.logical_end = p.logical_end;
      h.raw_query_score = s;
      h.final_score = s;
      h.suppressed = p.taboo_suppressed;
      h.hop_pass = 1;
      scored.push_back(h);
    }
  }
  std::stable_sort(scored.begin(), scored.end(), [](const PageRetrievalHit& a, const PageRetrievalHit& b) {
    if (a.final_score != b.final_score) return a.final_score > b.final_score;
    return a.page_id < b.page_id;
  });
  if (int(scored.size()) > top_k) scored.resize(std::size_t(top_k));
  return scored;
}

std::vector<std::int64_t> DeepMetalRamStore::suppressed_logical_starts() const {
  std::vector<std::int64_t> out;
  for (const auto& p : pages_) {
    if (p.taboo_suppressed) out.push_back(p.logical_start);
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<int> DeepMetalRamStore::find_pages_overlapping(std::int64_t tok_start, std::int64_t tok_end) const {
  std::vector<int> out;
  for (const auto& p : pages_) {
    if (p.logical_start < tok_end && p.logical_end > tok_start) out.push_back(p.page_id);
  }
  return out;
}

int DeepMetalRamStore::find_page_by_logical_start(std::int64_t logical_start) const noexcept {
  auto it = logical_start_to_page_id_.find(logical_start);
  return (it == logical_start_to_page_id_.end()) ? -1 : it->second;
}

std::uint32_t DeepMetalRamStore::token_doc_freq(std::int32_t tid) const noexcept {
  auto it = token_df_.find(tid);
  return (it == token_df_.end()) ? 0u : it->second;
}

bool DeepMetalRamStore::corrupt_byte_for_test(int page_id, std::size_t byte_offset) {
  if (page_id < 0 || std::size_t(page_id) >= pages_.size()) return false;
  auto& rec = pages_[std::size_t(page_id)];
  if (rec.spill_offset >= 0) {
    if (spill_fd_ < 0 || byte_offset >= rec.spill_size) return false;
    std::uint8_t b = 0;
    const std::int64_t off = rec.spill_offset + std::int64_t(byte_offset);
    if (!pread_all(spill_fd_, &b, 1, off)) return false;
    b ^= 0x01u;
    return pwrite_all(spill_fd_, &b, 1, off);
  }
  auto& payload = rec.q4_kv_payload;
  if (byte_offset >= payload.size()) return false;
  payload[byte_offset] ^= 0x01u;
  return true;
}

std::string DeepMetalRamStore::index_digest_sha256() const {
  Sha256Ctx ctx;
  for (const auto& p : pages_) {
    ctx.update(&p.page_id, sizeof(p.page_id));
    ctx.update(&p.logical_start, sizeof(p.logical_start));
    ctx.update(&p.logical_end, sizeof(p.logical_end));
    ctx.update(&p.payload_crc32c, sizeof(p.payload_crc32c));
  }
  return ctx.final_hex();
}

void DeepMetalRamStore::clear() {
  pages_.clear();
  used_bytes_ = 0;
  ram_q4_used_bytes_ = 0;
  spilled_disk_bytes_ = 0;
  spilled_pages_ = 0;
  if (spill_fd_ >= 0) {
    (void)::ftruncate(spill_fd_, 0);
  }
  total_tokens_ = 0;
  total_sub_blocks_ = 0;
  token_df_.clear();
  posting_list_.clear();
  logical_start_to_page_id_.clear();
  std::fill(bg_k_sum_.begin(), bg_k_sum_.end(), 0.0);
  std::fill(bg_k_sq_sum_.begin(), bg_k_sq_sum_.end(), 0.0);
  std::fill(bg_q_sum_.begin(), bg_q_sum_.end(), 0.0);
  bg_q_count_ = 0;
}

// ---- Pre-Position Thermal Compaction Planner ----
std::vector<double> compute_normalized_thermal_scores(const std::vector<AgingPageInput>& aging_pages) {
  std::vector<double> thermal_scores(aging_pages.size(), 0.0);
  double max_attn = 1e-12, max_sal = 1e-12;
  for (const auto& p : aging_pages) {
    if (std::isfinite(p.h2o_attn_score)) max_attn = std::max(max_attn, std::fabs(p.h2o_attn_score));
    if (std::isfinite(p.kv_salience_score)) max_sal = std::max(max_sal, std::fabs(p.kv_salience_score));
  }
  for (std::size_t i = 0; i < aging_pages.size(); ++i) {
    const double a_norm = aging_pages[i].h2o_attn_score / max_attn;
    const double s_norm = aging_pages[i].kv_salience_score / max_sal;
    thermal_scores[i] = 0.5 * a_norm + 0.5 * s_norm;
  }
  return thermal_scores;
}

void calibrate_policy_cutoffs_fit_only(CompactionPolicyConfig& cfg,
                                       const std::vector<double>& fit_evidence_thermal_scores,
                                       const std::vector<double>& fit_filler_thermal_scores,
                                       const std::vector<double>& fit_benign_basin_scores,
                                       const std::vector<double>& fit_deadend_basin_scores) {
  auto median = [](std::vector<double> v) {
    if (v.empty()) return 0.5;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  if (!fit_evidence_thermal_scores.empty() && !fit_filler_thermal_scores.empty()) {
    const double med_ev = median(fit_evidence_thermal_scores);
    const double med_fi = median(fit_filler_thermal_scores);
    cfg.hot_thermal_cutoff = 0.5 * (med_ev + med_fi);
  }
  if (!fit_benign_basin_scores.empty() && !fit_deadend_basin_scores.empty()) {
    const double med_ok = median(fit_benign_basin_scores);
    const double med_bad = median(fit_deadend_basin_scores);
    cfg.basin_repulsion_cutoff = 0.5 * (med_ok + med_bad);
  }
}

CompactionPlan plan_compaction_step(const CompactionPolicyConfig& cfg, int active_len,
                                    const std::vector<AgingPageInput>& aging_pages, const std::string& case_id,
                                    const std::string& request_sha256, const std::string& model_sha256,
                                    const std::string& tokenizer_sha256, std::int64_t query_pos) {
  if (cfg.use_post_rope_homology) {
    throw std::invalid_argument("#1021 invariant violation: post-RoPE raw-key homology is forbidden per #880");
  }
  if (cfg.recent_tail < kRelExtent) {
    throw std::invalid_argument("#1021 invariant violation: recent_tail must be >= 1024 to preserve exact rel_proj");
  }

  CompactionPlan plan;
  plan.arm = cfg.arm;
  plan.active_tokens_before = active_len;

  const int pinned_tokens = std::min(active_len, cfg.n_sinks + cfg.recent_tail);
  const int aging_budget_tokens = std::max(0, cfg.vram_target_tokens - pinned_tokens);
  const int max_keep_pages = aging_budget_tokens / std::max(1, cfg.micro_page_tokens);
  const std::string policy_sha = thermal_kv_1021_policy_sha256();
  const std::vector<int> phys_layers = {5, 11, 17, 23};
  const std::vector<int> unrolled_visits = {5, 11, 17, 23, 29, 35, 41, 47};

  plan.decisions.resize(aging_pages.size());

  // Compute pre-position thermal scores (strictly causal attention heat + content-space centered KV salience)
  const std::vector<double> thermal_scores = compute_normalized_thermal_scores(aging_pages);

  if (cfg.arm == CompactionArm::Fifo || cfg.arm == CompactionArm::HostOffloadFifoCentroid ||
      cfg.arm == CompactionArm::TextChunkBm25Rag) {
    const bool park_fifo_kv = (cfg.arm == CompactionArm::HostOffloadFifoCentroid);
    const int n = int(aging_pages.size());
    const int keep_from = std::max(0, n - max_keep_pages);
    for (int i = 0; i < n; ++i) {
      auto& d = plan.decisions[std::size_t(i)];
      d.local_page_idx = aging_pages[std::size_t(i)].local_page_idx;
      d.logical_start = aging_pages[std::size_t(i)].logical_start;
      d.logical_end = aging_pages[std::size_t(i)].logical_end;
      d.thermal_score = thermal_scores[std::size_t(i)];
      if (i >= keep_from) {
        d.action = StorageAction::HotVram;
        ++plan.kept_hot_pages;
      } else if (park_fifo_kv) {
        d.action = StorageAction::WarmHostRamPark;
        ++plan.parked_warm_pages;
      } else {
        d.action = StorageAction::EvictDiscard;
        ++plan.discarded_pages;
      }
    }
  } else if (cfg.arm == CompactionArm::H2oSnapKv) {
    std::vector<std::size_t> order(aging_pages.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      if (aging_pages[a].h2o_attn_score != aging_pages[b].h2o_attn_score)
        return aging_pages[a].h2o_attn_score > aging_pages[b].h2o_attn_score;
      return aging_pages[a].logical_start > aging_pages[b].logical_start;
    });
    std::vector<bool> keep(aging_pages.size(), false);
    for (int k = 0; k < std::min(max_keep_pages, int(order.size())); ++k) keep[order[std::size_t(k)]] = true;
    for (std::size_t i = 0; i < aging_pages.size(); ++i) {
      auto& d = plan.decisions[i];
      d.local_page_idx = aging_pages[i].local_page_idx;
      d.logical_start = aging_pages[i].logical_start;
      d.logical_end = aging_pages[i].logical_end;
      d.thermal_score = thermal_scores[i];
      if (keep[i]) {
        d.action = StorageAction::HotVram;
        ++plan.kept_hot_pages;
      } else {
        d.action = StorageAction::EvictDiscard;
        ++plan.discarded_pages;
      }
    }
  } else {
    // Thermal arms: Arm 3 (Thermal+Ledger+DeepMetal), B1b (Thermal+DeepMetal NoLedger),
    // Arm 4 (Full+Repulsor), Arm 4-Ctrl (MatchedRandomControl)
    const bool enable_repulsor =
        (cfg.arm == CompactionArm::FullThermalRepulsor || cfg.arm == CompactionArm::FullRandomControl);
    const bool enable_ledger = (cfg.arm != CompactionArm::ThermalDeepMetalNoLedger);

    // Rank ridge candidates by pre-position thermal score so active VRAM never exceeds budget.
    std::vector<std::size_t> hot_candidates;
    for (std::size_t i = 0; i < aging_pages.size(); ++i) {
      const auto& p = aging_pages[i];
      const bool is_basin =
          enable_repulsor && (p.explicit_dead_end_tag || p.kv_basin_score >= cfg.basin_repulsion_cutoff);
      const bool is_flat = enable_ledger && p.has_structured_ledger_tag;
      const bool is_ridge = p.measurement_complete && !is_basin && !is_flat && thermal_scores[i] >= cfg.hot_thermal_cutoff;
      if (is_ridge) hot_candidates.push_back(i);
    }
    std::stable_sort(hot_candidates.begin(), hot_candidates.end(), [&](std::size_t a, std::size_t b) {
      if (thermal_scores[a] != thermal_scores[b]) return thermal_scores[a] > thermal_scores[b];
      return aging_pages[a].logical_start > aging_pages[b].logical_start;
    });
    std::vector<bool> keep_hot(aging_pages.size(), false);
    const int ridge_kept = std::min(max_keep_pages, int(hot_candidates.size()));
    for (int k = 0; k < ridge_kept; ++k) {
      keep_hot[hot_candidates[std::size_t(k)]] = true;
    }
    if (ridge_kept < max_keep_pages) {
      std::vector<std::size_t> warm_retain;
      for (std::size_t i = 0; i < aging_pages.size(); ++i) {
        const auto& p = aging_pages[i];
        const bool is_basin =
            enable_repulsor && (p.explicit_dead_end_tag || p.kv_basin_score >= cfg.basin_repulsion_cutoff);
        const bool is_flat = enable_ledger && p.has_structured_ledger_tag;
        const bool is_ridge =
            p.measurement_complete && !is_basin && !is_flat && thermal_scores[i] >= cfg.hot_thermal_cutoff;
        if (p.measurement_complete && !is_basin && !is_flat && !is_ridge) {
          warm_retain.push_back(i);
        }
      }
      std::stable_sort(warm_retain.begin(), warm_retain.end(), [&](std::size_t a, std::size_t b) {
        if (thermal_scores[a] != thermal_scores[b]) return thermal_scores[a] > thermal_scores[b];
        return aging_pages[a].logical_start > aging_pages[b].logical_start;
      });
      const int fill = std::min(max_keep_pages - ridge_kept, int(warm_retain.size()));
      for (int k = 0; k < fill; ++k) keep_hot[warm_retain[std::size_t(k)]] = true;
    }

    for (std::size_t i = 0; i < aging_pages.size(); ++i) {
      const auto& p = aging_pages[i];
      auto& d = plan.decisions[i];
      d.local_page_idx = p.local_page_idx;
      d.logical_start = p.logical_start;
      d.logical_end = p.logical_end;
      d.thermal_score = thermal_scores[i];

      ThermalFindings f;
      f.measurement_complete = p.measurement_complete;
      f.flat_irreducible = enable_ledger && p.has_structured_ledger_tag;
      f.basin_repulsion = enable_repulsor && (p.explicit_dead_end_tag || p.kv_basin_score >= cfg.basin_repulsion_cutoff);
      f.ridge_steerable = p.measurement_complete && thermal_scores[i] >= cfg.hot_thermal_cutoff && !f.flat_irreducible &&
                          !f.basin_repulsion;

      StorageAction action = StorageAction::WarmHostRamPark;
      if (!p.measurement_complete) {
        // Missing measurement: NO receipt, fail-closed park in RAM (never drop!).
        action = StorageAction::UnresolvedRetainOrPark;
        ++plan.unresolved_parked_pages;
      } else {
        const int n_pos = int(f.ridge_steerable) + int(f.basin_repulsion) + int(f.flat_irreducible);
        if (n_pos != 1) {
          // Zero or conflicting findings -> routing_tag=null, destination=verified_ledger -> retain in VRAM or park!
          if (n_pos == 0 && keep_hot[i]) {
            action = StorageAction::HotVram;
            ++plan.kept_hot_pages;
          } else {
            action = StorageAction::UnresolvedRetainOrPark;
            ++plan.unresolved_parked_pages;
          }
        } else if (f.flat_irreducible) {
          // Commit-before-discard gate (platonica): evict ONLY if Verified Ledger commit+roundtrip succeeded!
          if (p.ledger_commit_verified) {
            action = StorageAction::FlatLedgerEvict;
            ++plan.ledger_evicted_pages;
          } else {
            action = StorageAction::UnresolvedRetainOrPark;
            ++plan.unresolved_parked_pages;
          }
        } else if (f.basin_repulsion) {
          action = StorageAction::RepulsorSuppressPark;
          ++plan.repulsor_suppressed_pages;
        } else if (f.ridge_steerable) {
          if (keep_hot[i]) {
            action = StorageAction::HotVram;
            ++plan.kept_hot_pages;
          } else {
            action = StorageAction::WarmHostRamPark;
            ++plan.parked_warm_pages;
          }
        }
      }
      d.action = action;

      if (p.measurement_complete) {
        RegionIdentity rid;
        rid.case_id = case_id;
        rid.region_id = "tok_" + std::to_string(p.logical_start) + "_" + std::to_string(p.logical_end);
        rid.physical_layers = phys_layers;
        rid.unrolled_visits = unrolled_visits;
        rid.tok_start = p.logical_start;
        rid.tok_end = p.logical_end;
        rid.query_pos = query_pos;
        rid.model_sha256 = model_sha256;
        rid.tokenizer_sha256 = tokenizer_sha256;
        rid.cache_format = "fp8_e4m3_vram_q4_0_ram";
        rid.tensor_tap = "full_kv_post_conv_pre_pos";
        d.receipt = build_thermal_route_receipt(rid, request_sha256, policy_sha, f, action, p.h2o_attn_score,
                                                p.kv_salience_score, p.kv_basin_score, p.ledger_commit_verified, 1, 0.0);
      }
    }
  }

  int kept_tokens = pinned_tokens;
  for (std::size_t i = 0; i < aging_pages.size(); ++i) {
    if (plan.decisions[i].action == StorageAction::HotVram) {
      kept_tokens += int(aging_pages[i].logical_end - aging_pages[i].logical_start);
    }
  }
  plan.active_tokens_after = kept_tokens;
  return plan;
}

// ---- RotationalBaton ----
void RotationalBaton::seal() {
  std::vector<std::uint8_t> payload;
  append_bytes(payload, k_full_active.data(), k_full_active.size());
  append_bytes(payload, v_full_active.data(), v_full_active.size());
  append_bytes(payload, k_ring_bytes.data(), k_ring_bytes.size());
  append_bytes(payload, v_ring_bytes.data(), v_ring_bytes.size());
  append_bytes(payload, ring_pos_bytes.data(), ring_pos_bytes.size());
  append_bytes(payload, conv_k_bytes.data(), conv_k_bytes.size());
  append_bytes(payload, conv_v_bytes.data(), conv_v_bytes.size());
  append_bytes(payload, conv_attn_bytes.data(), conv_attn_bytes.size());
  append_bytes(payload, conv_mlp_bytes.data(), conv_mlp_bytes.size());
  payload_crc32c = crc32c(payload.data(), payload.size());

  Sha256Ctx ctx;
  ctx.update(&magic, sizeof(magic));
  ctx.update(&version, sizeof(version));
  ctx.update(&source_slot_id, sizeof(source_slot_id));
  ctx.update(&target_slot_id, sizeof(target_slot_id));
  ctx.update(&logical_pos, sizeof(logical_pos));
  ctx.update(&active_len, sizeof(active_len));
  ctx.update(&full_active_offset, sizeof(full_active_offset));
  const auto fmt = static_cast<std::uint8_t>(vram_fmt);
  ctx.update(&fmt, sizeof(fmt));
  ctx.update(ledger_digest_sha256.data(), ledger_digest_sha256.size());
  ctx.update(ram_index_digest_sha256.data(), ram_index_digest_sha256.size());
  ctx.update(repulsor_basis_sha256.data(), repulsor_basis_sha256.size());
  ctx.update(&payload_crc32c, sizeof(payload_crc32c));
  ctx.update(payload.data(), payload.size());
  frame_sha256 = ctx.final_hex();
}

bool RotationalBaton::verify() const {
  if (magic != 0x31323031u || version != 1u) return false;
  if (logical_pos < 0 || active_len < 0 || full_active_offset < 0 || full_active_offset != logical_pos - active_len) {
    return false;
  }
  RotationalBaton copy = *this;
  copy.seal();
  return copy.payload_crc32c == payload_crc32c && copy.frame_sha256 == frame_sha256;
}

std::vector<std::uint8_t> RotationalBaton::serialize() const {
  std::vector<std::uint8_t> out;
  append_u32(out, magic);
  append_u32(out, version);
  append_u32(out, std::uint32_t(source_slot_id));
  append_u32(out, std::uint32_t(target_slot_id));
  append_u64(out, std::uint64_t(logical_pos));
  append_u32(out, std::uint32_t(active_len));
  append_u64(out, std::uint64_t(full_active_offset));
  append_u32(out, std::uint32_t(vram_fmt));
  append_str(out, ledger_digest_sha256);
  append_str(out, ram_index_digest_sha256);
  append_str(out, repulsor_basis_sha256);
  append_bytes(out, k_full_active.data(), k_full_active.size());
  append_bytes(out, v_full_active.data(), v_full_active.size());
  append_bytes(out, k_ring_bytes.data(), k_ring_bytes.size());
  append_bytes(out, v_ring_bytes.data(), v_ring_bytes.size());
  append_bytes(out, ring_pos_bytes.data(), ring_pos_bytes.size());
  append_bytes(out, conv_k_bytes.data(), conv_k_bytes.size());
  append_bytes(out, conv_v_bytes.data(), conv_v_bytes.size());
  append_bytes(out, conv_attn_bytes.data(), conv_attn_bytes.size());
  append_bytes(out, conv_mlp_bytes.data(), conv_mlp_bytes.size());
  append_u32(out, payload_crc32c);
  append_str(out, frame_sha256);
  return out;
}

std::optional<RotationalBaton> RotationalBaton::deserialize_and_verify(const std::vector<std::uint8_t>& blob) {
  RotationalBaton b;
  std::size_t pos = 0;
  std::uint32_t src = 0, dst = 0, act = 0, fmt = 0;
  std::uint64_t lp = 0, off = 0;
  if (!read_u32(blob, pos, b.magic) || !read_u32(blob, pos, b.version) || !read_u32(blob, pos, src) ||
      !read_u32(blob, pos, dst) || !read_u64(blob, pos, lp) || !read_u32(blob, pos, act) || !read_u64(blob, pos, off) ||
      !read_u32(blob, pos, fmt) || !read_str(blob, pos, b.ledger_digest_sha256) ||
      !read_str(blob, pos, b.ram_index_digest_sha256) || !read_str(blob, pos, b.repulsor_basis_sha256) ||
      !read_bytes(blob, pos, b.k_full_active) || !read_bytes(blob, pos, b.v_full_active) ||
      !read_bytes(blob, pos, b.k_ring_bytes) || !read_bytes(blob, pos, b.v_ring_bytes) ||
      !read_bytes(blob, pos, b.ring_pos_bytes) || !read_bytes(blob, pos, b.conv_k_bytes) ||
      !read_bytes(blob, pos, b.conv_v_bytes) || !read_bytes(blob, pos, b.conv_attn_bytes) ||
      !read_bytes(blob, pos, b.conv_mlp_bytes) || !read_u32(blob, pos, b.payload_crc32c) ||
      !read_str(blob, pos, b.frame_sha256)) {
    return std::nullopt;
  }
  if (pos != blob.size()) return std::nullopt;
  b.source_slot_id = int(src);
  b.target_slot_id = int(dst);
  b.logical_pos = std::int64_t(lp);
  b.active_len = int(act);
  b.full_active_offset = std::int64_t(off);
  b.vram_fmt = static_cast<ActiveKvFormat>(fmt);
  if (!b.verify()) return std::nullopt;
  return b;
}

}  // namespace ingine::model::thermal1021
