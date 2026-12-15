#include "glm5/glm5_gguf.h"

#include "glm5/glm5_config.h"
#include "glm5/glm5_quant_cpu.h"

#include <fcntl.h>
#include <sys/stat.h>
#ifdef __linux__
#include <sys/sysmacros.h>
#endif
#include <unistd.h>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define INGINE_GLM5_X86_SHANI_CAPABLE 1
#else
#define INGINE_GLM5_X86_SHANI_CAPABLE 0
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace ingine::glm5 {
namespace {

alignas(16) constexpr std::uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

#if INGINE_GLM5_X86_SHANI_CAPABLE
bool detect_sha_ni_once() noexcept {
  unsigned int max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf < 7) return false;
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) return false;
  // Need SSSE3 (ECX bit 9) and SSE4.1 (ECX bit 19).
  if ((ecx & (1u << 9)) == 0 || (ecx & (1u << 19)) == 0) return false;
  if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) return false;
  // SHA-NI is leaf 7, subleaf 0, EBX bit 29.
  return (ebx & (1u << 29)) != 0;
}

bool cpu_supports_sha_ni() noexcept {
  static const bool supported = detect_sha_ni_once();
  return supported;
}

__attribute__((target("sha,ssse3,sse4.1"))) void sha256_blocks_shani(std::uint32_t h[8], const std::uint8_t* data,
                                                                       std::size_t num_blocks) noexcept {
  const __m128i bswap = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
  __m128i state0 = _mm_set_epi32(static_cast<int>(h[0]), static_cast<int>(h[1]), static_cast<int>(h[4]),
                                 static_cast<int>(h[5]));
  __m128i state1 = _mm_set_epi32(static_cast<int>(h[2]), static_cast<int>(h[3]), static_cast<int>(h[6]),
                                 static_cast<int>(h[7]));

  for (std::size_t blk = 0; blk < num_blocks; ++blk) {
    const std::uint8_t* bp = data + blk * 64u;
    const __m128i abef_save = state0;
    const __m128i cdgh_save = state1;

    __m128i m0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 0)), bswap);
    __m128i m1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 16)), bswap);
    __m128i m2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 32)), bswap);
    __m128i m3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 48)), bswap);

    const __m128i k_vec0 = _mm_load_si128(reinterpret_cast<const __m128i*>(&kSha256K[0]));
    __m128i msg = _mm_add_epi32(m0, k_vec0);
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    state0 = _mm_sha256rnds2_epu32(state0, state1, _mm_shuffle_epi32(msg, 0x0E));

    msg = _mm_add_epi32(m1, _mm_load_si128(reinterpret_cast<const __m128i*>(&kSha256K[4])));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    state0 = _mm_sha256rnds2_epu32(state0, state1, _mm_shuffle_epi32(msg, 0x0E));

    msg = _mm_add_epi32(m2, _mm_load_si128(reinterpret_cast<const __m128i*>(&kSha256K[8])));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    state0 = _mm_sha256rnds2_epu32(state0, state1, _mm_shuffle_epi32(msg, 0x0E));

    msg = _mm_add_epi32(m3, _mm_load_si128(reinterpret_cast<const __m128i*>(&kSha256K[12])));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    state0 = _mm_sha256rnds2_epu32(state0, state1, _mm_shuffle_epi32(msg, 0x0E));

    for (int k_off = 16; k_off < 64; k_off += 16) {
      m0 = _mm_sha256msg1_epu32(m0, m1);
      m0 = _mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4));
      m0 = _mm_sha256msg2_epu32(m0, m3);
      msg = _mm_add_epi32(m0, _mm_load_si128(reinterpret_cast<const __m128i*>(&kSha256K[k_off + 0])));
      state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
      state0 = _mm_sha256rnds2_epu32(state0, state1, _mm_shuffle_epi32(msg, 0x0E));

      m1 = _mm_sha256msg1_epu32(m1, m2);
      m1 = _mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4));
      m1 = _mm_sha256msg2_epu32(m1, m0);
      msg = _mm_add_epi32(m1, _mm_load_si128(reinterpret_cast<const __m128i*>(&kSha256K[k_off + 4])));
      state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
      state0 = _mm_sha256rnds2_epu32(state0, state1, _mm_shuffle_epi32(msg, 0x0E));

      m2 = _mm_sha256msg1_epu32(m2, m3);
      m2 = _mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4));
      m2 = _mm_sha256msg2_epu32(m2, m1);
      msg = _mm_add_epi32(m2, _mm_load_si128(reinterpret_cast<const __m128i*>(&kSha256K[k_off + 8])));
      state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
      state0 = _mm_sha256rnds2_epu32(state0, state1, _mm_shuffle_epi32(msg, 0x0E));

      m3 = _mm_sha256msg1_epu32(m3, m0);
      m3 = _mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4));
      m3 = _mm_sha256msg2_epu32(m3, m2);
      msg = _mm_add_epi32(m3, _mm_load_si128(reinterpret_cast<const __m128i*>(&kSha256K[k_off + 12])));
      state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
      state0 = _mm_sha256rnds2_epu32(state0, state1, _mm_shuffle_epi32(msg, 0x0E));
    }

    state0 = _mm_add_epi32(state0, abef_save);
    state1 = _mm_add_epi32(state1, cdgh_save);
  }

  std::uint32_t abef[4]{};
  std::uint32_t cdgh[4]{};
  _mm_storeu_si128(reinterpret_cast<__m128i*>(abef), state0);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(cdgh), state1);
  h[0] = abef[3];
  h[1] = abef[2];
  h[2] = cdgh[3];
  h[3] = cdgh[2];
  h[4] = abef[1];
  h[5] = abef[0];
  h[6] = cdgh[1];
  h[7] = cdgh[0];
}
#else
inline bool cpu_supports_sha_ni() noexcept { return false; }
#endif

struct Sha256 {
  std::uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::uint8_t buf[64] = {};
  std::size_t buf_len = 0;
  std::uint64_t total_bits = 0;
  bool force_scalar = false;

  static constexpr std::uint32_t rotr(std::uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); }

  void block_scalar(const std::uint8_t b[64]) noexcept {
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      std::uint32_t v = 0;
      std::memcpy(&v, b + 4 * i, 4);
#if defined(_MSC_VER)
      v = _byteswap_ulong(v);
#elif __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
      v = __builtin_bswap32(v);
#endif
      w[i] = v;
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
      const std::uint32_t temp2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = bb;
      bb = a;
      a = temp1 + temp2;
    }
    h[0] += a;
    h[1] += bb;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }

  void process_blocks(const std::uint8_t* data, std::size_t num_blocks) noexcept {
    if (num_blocks == 0) return;
#if INGINE_GLM5_X86_SHANI_CAPABLE
    if (!force_scalar && cpu_supports_sha_ni()) {
      sha256_blocks_shani(h, data, num_blocks);
      return;
    }
#endif
    for (std::size_t i = 0; i < num_blocks; ++i) {
      block_scalar(data + i * 64u);
    }
  }

  void update(const void* data, std::size_t n) noexcept {
    if (n == 0 || data == nullptr) return;
    const auto* p = static_cast<const std::uint8_t*>(data);
    total_bits += std::uint64_t(n) * 8u;
    if (buf_len > 0) {
      const std::size_t take = std::min(n, 64 - buf_len);
      std::memcpy(buf + buf_len, p, take);
      buf_len += take;
      p += take;
      n -= take;
      if (buf_len == 64) {
        process_blocks(buf, 1);
        buf_len = 0;
      }
    }
    if (n >= 64) {
      const std::size_t n_blocks = n / 64u;
      process_blocks(p, n_blocks);
      const std::size_t consumed = n_blocks * 64u;
      p += consumed;
      n -= consumed;
    }
    if (n > 0) {
      std::memcpy(buf, p, n);
      buf_len = n;
    }
  }

  void update_u64_le(std::uint64_t v) noexcept {
    std::uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu);
    update(b, sizeof(b));
  }

  std::array<std::uint8_t, 32> finish_bytes() noexcept {
    buf[buf_len++] = 0x80u;
    if (buf_len > 56) {
      std::memset(buf + buf_len, 0, 64 - buf_len);
      process_blocks(buf, 1);
      buf_len = 0;
    }
    std::memset(buf + buf_len, 0, 56 - buf_len);
    for (int i = 0; i < 8; ++i) buf[56 + i] = static_cast<std::uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
    process_blocks(buf, 1);
    std::array<std::uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
      out[static_cast<std::size_t>(4 * i + 0)] = static_cast<std::uint8_t>((h[i] >> 24) & 0xffu);
      out[static_cast<std::size_t>(4 * i + 1)] = static_cast<std::uint8_t>((h[i] >> 16) & 0xffu);
      out[static_cast<std::size_t>(4 * i + 2)] = static_cast<std::uint8_t>((h[i] >> 8) & 0xffu);
      out[static_cast<std::size_t>(4 * i + 3)] = static_cast<std::uint8_t>(h[i] & 0xffu);
    }
    return out;
  }
};

struct ParsedShardName {
  std::string stem;
  std::uint32_t index = 0;  // 1..total
  std::uint32_t total = 0;  // >= 1
};

const std::regex& shard_filename_regex() {
  static const std::regex re(R"(^(.+)-([0-9]{5})-of-([0-9]{5})\.gguf$)");
  return re;
}

std::optional<ParsedShardName> parse_shard_filename(const std::string& filename) {
  std::smatch m;
  if (!std::regex_match(filename, m, shard_filename_regex())) return std::nullopt;
  const unsigned long idx_ul = std::stoul(m[2].str());
  const unsigned long tot_ul = std::stoul(m[3].str());
  if (m[1].str().empty() || tot_ul == 0 || idx_ul == 0 || idx_ul > tot_ul) {
    throw std::invalid_argument("malformed GGUF shard numbering in filename: " + filename);
  }
  return ParsedShardName{m[1].str(), static_cast<std::uint32_t>(idx_ul), static_cast<std::uint32_t>(tot_ul)};
}

std::int64_t require_split_int(const Glm5GgufFile& f, const std::string& key) {
  const auto& meta = f.metadata();
  const auto it = meta.find(key);
  if (it == meta.end() || !it->second.is_integer()) {
    throw std::invalid_argument(f.path().string() + ": missing or non-integer GGUF key '" + key + "'");
  }
  const std::int64_t v = it->second.as_i64();
  if (v < 0) {
    throw std::invalid_argument(f.path().string() + ": negative GGUF key '" + key + "'");
  }
  return v;
}

std::optional<std::int64_t> optional_split_int(const Glm5GgufFile& f, const std::string& key) {
  const auto& meta = f.metadata();
  const auto it = meta.find(key);
  if (it == meta.end()) return std::nullopt;
  if (!it->second.is_integer()) {
    throw std::invalid_argument(f.path().string() + ": non-integer GGUF key '" + key + "'");
  }
  const std::int64_t v = it->second.as_i64();
  if (v < 0) {
    throw std::invalid_argument(f.path().string() + ": negative GGUF key '" + key + "'");
  }
  return v;
}

std::optional<std::string> optional_meta_str(const Glm5GgufFile& f, const std::string& key) {
  const auto& meta = f.metadata();
  const auto it = meta.find(key);
  if (it == meta.end()) return std::nullopt;
  if (!it->second.is_string()) {
    throw std::invalid_argument(f.path().string() + ": non-string GGUF key '" + key + "'");
  }
  return it->second.as_string();
}

constexpr std::uint32_t kGgufMagic = 0x46554747u;  // "GGUF" little-endian

enum GgufMetaType : std::uint32_t {
  kMetaU8 = 0,
  kMetaI8 = 1,
  kMetaU16 = 2,
  kMetaI16 = 3,
  kMetaU32 = 4,
  kMetaI32 = 5,
  kMetaF32 = 6,
  kMetaBool = 7,
  kMetaString = 8,
  kMetaArray = 9,
  kMetaU64 = 10,
  kMetaI64 = 11,
  kMetaF64 = 12,
};

struct Cursor {
  int fd = -1;
  std::uint64_t pos = 0;
  std::uint64_t file_size = 0;
  std::string label;
  Sha256* hasher = nullptr;

  void read_exact(void* dst, std::size_t n) {
    if (n == 0) return;
    if (pos > file_size || n > file_size - pos) {
      throw std::runtime_error(label + ": unexpected EOF in GGUF header");
    }
    auto* out = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    while (done < n) {
      const ssize_t got = ::pread(fd, out + done, n - done, static_cast<off_t>(pos + done));
      if (got < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(label + ": pread failed: " + std::strerror(errno));
      }
      if (got == 0) throw std::runtime_error(label + ": unexpected EOF in GGUF header");
      done += static_cast<std::size_t>(got);
    }
    if (hasher != nullptr) hasher->update(out, n);
    pos += n;
  }

  template <typename T>
  T read_pod() {
    T v{};
    read_exact(&v, sizeof(T));
    return v;
  }

  std::string read_str() {
    const std::uint64_t len = read_pod<std::uint64_t>();
    if (len > (1ull << 28) || pos + len > file_size) {
      throw std::runtime_error(label + ": invalid string length in GGUF header");
    }
    std::string s(static_cast<std::size_t>(len), '\0');
    read_exact(s.data(), s.size());
    return s;
  }

  Glm5MetadataValue read_value(int depth = 0) {
    if (depth > 8) throw std::runtime_error(label + ": nested GGUF arrays exceed depth limit");
    const std::uint32_t tag = read_pod<std::uint32_t>();
    return read_value_with_tag(tag, depth);
  }

  Glm5MetadataValue read_value_with_tag(std::uint32_t tag, int depth) {
    switch (tag) {
      case kMetaU8: return Glm5MetadataValue{std::uint64_t(read_pod<std::uint8_t>())};
      case kMetaI8: return Glm5MetadataValue{std::int64_t(read_pod<std::int8_t>())};
      case kMetaU16: return Glm5MetadataValue{std::uint64_t(read_pod<std::uint16_t>())};
      case kMetaI16: return Glm5MetadataValue{std::int64_t(read_pod<std::int16_t>())};
      case kMetaU32: return Glm5MetadataValue{std::uint64_t(read_pod<std::uint32_t>())};
      case kMetaI32: return Glm5MetadataValue{std::int64_t(read_pod<std::int32_t>())};
      case kMetaF32: return Glm5MetadataValue{double(read_pod<float>())};
      case kMetaBool: return Glm5MetadataValue{read_pod<std::uint8_t>() != 0};
      case kMetaString: return Glm5MetadataValue{read_str()};
      case kMetaU64: return Glm5MetadataValue{read_pod<std::uint64_t>()};
      case kMetaI64: return Glm5MetadataValue{read_pod<std::int64_t>()};
      case kMetaF64: return Glm5MetadataValue{read_pod<double>()};
      case kMetaArray: {
        const std::uint32_t elem_tag = read_pod<std::uint32_t>();
        const std::uint64_t count = read_pod<std::uint64_t>();
        if (count > (1ull << 26)) {
          throw std::runtime_error(label + ": GGUF metadata array too large");
        }
        switch (elem_tag) {
          case kMetaU8:
          case kMetaU16:
          case kMetaU32:
          case kMetaU64: {
            std::vector<std::uint64_t> arr;
            arr.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
              arr.push_back(std::get<std::uint64_t>(read_value_with_tag(elem_tag, depth + 1).value));
            }
            return Glm5MetadataValue{std::move(arr)};
          }
          case kMetaI8:
          case kMetaI16:
          case kMetaI32:
          case kMetaI64: {
            std::vector<std::int64_t> arr;
            arr.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
              arr.push_back(std::get<std::int64_t>(read_value_with_tag(elem_tag, depth + 1).value));
            }
            return Glm5MetadataValue{std::move(arr)};
          }
          case kMetaF32:
          case kMetaF64: {
            std::vector<double> arr;
            arr.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
              arr.push_back(std::get<double>(read_value_with_tag(elem_tag, depth + 1).value));
            }
            return Glm5MetadataValue{std::move(arr)};
          }
          case kMetaBool: {
            std::vector<bool> arr;
            arr.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
              arr.push_back(std::get<bool>(read_value_with_tag(elem_tag, depth + 1).value));
            }
            return Glm5MetadataValue{std::move(arr)};
          }
          case kMetaString: {
            std::vector<std::string> arr;
            arr.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) arr.push_back(read_str());
            return Glm5MetadataValue{std::move(arr)};
          }
          default:
            throw std::runtime_error(label + ": unsupported GGUF array element tag " + std::to_string(elem_tag));
        }
      }
      default:
        throw std::runtime_error(label + ": unsupported GGUF metadata tag " + std::to_string(tag));
    }
  }
};

float fp16_bits_to_float(std::uint16_t h) noexcept {
  const std::uint32_t s = std::uint32_t(h & 0x8000u) << 16;
  const std::uint32_t e = (h >> 10) & 0x1fu;
  const std::uint32_t m = h & 0x03ffu;
  std::uint32_t w = 0;
  if (e == 0) {
    if (m == 0) {
      w = s;
    } else {
      std::uint32_t shift = 0;
      std::uint32_t mm = m;
      while ((mm & 0x0400u) == 0) {
        mm <<= 1;
        ++shift;
      }
      w = s | ((127u - 14u - shift) << 23) | ((mm & 0x03ffu) << 13);
    }
  } else if (e == 31) {
    w = s | 0x7f800000u | (m << 13);
  } else {
    w = s | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &w, sizeof(f));
  return f;
}

float bf16_bits_to_float(std::uint16_t b) noexcept {
  const std::uint32_t w = std::uint32_t(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &w, sizeof(f));
  return f;
}

std::string dims_to_str(const std::vector<std::uint64_t>& d) {
  std::ostringstream os;
  os << "[";
  for (std::size_t i = 0; i < d.size(); ++i) {
    if (i > 0) os << ", ";
    os << d[i];
  }
  os << "]";
  return os.str();
}

void check_tensor_dims(const Glm5GgufSet& set, const std::string& name, std::initializer_list<std::uint64_t> expected) {
  const Glm5GgufTensor* t = set.find_tensor(name);
  if (t == nullptr) {
    throw std::invalid_argument("GLM-5.3 GGUF missing required tensor: " + name);
  }
  std::vector<std::uint64_t> want(expected);
  if (t->dims != want) {
    throw std::invalid_argument("GLM-5.3 GGUF shape mismatch on " + name + ": got " + dims_to_str(t->dims) +
                                ", expected " + dims_to_str(want));
  }
}

void check_tensor_dims_any(const Glm5GgufSet& set, const std::string& name,
                           std::initializer_list<std::initializer_list<std::uint64_t>> allowed) {
  const Glm5GgufTensor* t = set.find_tensor(name);
  if (t == nullptr) {
    throw std::invalid_argument("GLM-5.3 GGUF missing required tensor: " + name);
  }
  for (const auto& candidate : allowed) {
    if (std::vector<std::uint64_t>(candidate) == t->dims) return;
  }
  std::string expected_str;
  bool first = true;
  for (const auto& candidate : allowed) {
    if (!first) expected_str += " or ";
    first = false;
    expected_str += dims_to_str(std::vector<std::uint64_t>(candidate));
  }
  throw std::invalid_argument("GLM-5.3 GGUF shape mismatch on " + name + ": got " + dims_to_str(t->dims) +
                              ", expected " + expected_str);
}

struct TensorHashSpan {
  std::uint64_t start = 0;
  std::uint64_t end = 0;
  std::size_t index = 0;
  Sha256 hasher;
};

std::array<std::uint8_t, 32> compute_manifest_from_digests(const std::vector<Glm5ShardDigest>& digests) {
  Sha256 s;
  static constexpr std::string_view kDomain = "INGINE_GLM5_GGUF_MANIFEST_V1\n";
  s.update(kDomain.data(), kDomain.size());
  s.update_u64_le(digests.size());
  for (std::size_t i = 0; i < digests.size(); ++i) {
    s.update_u64_le(i);
    s.update_u64_le(digests[i].filename.size());
    s.update(digests[i].filename.data(), digests[i].filename.size());
    s.update_u64_le(digests[i].file_size);
    s.update(digests[i].sha256.data(), digests[i].sha256.size());
  }
  return s.finish_bytes();
}

}  // namespace

std::string ggml_type_name(std::uint32_t type_id) {
  switch (type_id) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 4: return "Q4_2";
    case 5: return "Q4_3";
    case 6: return "Q5_0";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 9: return "Q8_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 15: return "Q8_K";
    case 16: return "IQ2_XXS";
    case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS";
    case 19: return "IQ1_S";
    case 20: return "IQ4_NL";
    case 21: return "IQ3_S";
    case 22: return "IQ2_S";
    case 23: return "IQ4_XS";
    case 24: return "I8";
    case 25: return "I16";
    case 26: return "I32";
    case 27: return "I64";
    case 28: return "F64";
    case 29: return "IQ1_M";
    case 30: return "BF16";
    case 39: return "MXFP4";
    case 40: return "NVFP4";
    case 42: return "Q2_0";
    default: return "type" + std::to_string(type_id);
  }
}

bool ggml_block_geometry(std::uint32_t type_id, GgmlBlockGeometry& out) noexcept {
  switch (type_id) {
    case 0: out = {1, 4}; return true;     // F32
    case 1: out = {1, 2}; return true;     // F16
    case 2: out = {32, 18}; return true;   // Q4_0
    case 3: out = {32, 20}; return true;   // Q4_1
    case 6: out = {32, 22}; return true;   // Q5_0
    case 7: out = {32, 24}; return true;   // Q5_1
    case 8: out = {32, 34}; return true;   // Q8_0
    case 9: out = {32, 36}; return true;   // Q8_1
    case 10: out = {256, 84}; return true;   // Q2_K
    case 11: out = {256, 110}; return true;  // Q3_K
    case 12: out = {256, 144}; return true;  // Q4_K
    case 13: out = {256, 176}; return true;  // Q5_K
    case 14: out = {256, 210}; return true;  // Q6_K
    case 15: out = {256, 292}; return true;  // Q8_K
    case 16: out = {256, 66}; return true;   // IQ2_XXS
    case 17: out = {256, 74}; return true;   // IQ2_XS
    case 18: out = {256, 98}; return true;   // IQ3_XXS
    case 19: out = {256, 50}; return true;   // IQ1_S
    case 20: out = {32, 18}; return true;    // IQ4_NL
    case 21: out = {256, 110}; return true;  // IQ3_S
    case 22: out = {256, 82}; return true;   // IQ2_S
    case 23: out = {256, 136}; return true;  // IQ4_XS
    case 24: out = {1, 1}; return true;      // I8
    case 25: out = {1, 2}; return true;      // I16
    case 26: out = {1, 4}; return true;      // I32
    case 27: out = {1, 8}; return true;      // I64
    case 28: out = {1, 8}; return true;      // F64
    case 29: out = {256, 56}; return true;   // IQ1_M
    case 30: out = {1, 2}; return true;      // BF16
    case 39: out = {32, 17}; return true;    // MXFP4
    case 40: out = {64, 36}; return true;    // NVFP4
    case 42: out = {64, 18}; return true;    // Q2_0
    default: return false;
  }
}

bool Glm5MetadataValue::is_integer() const noexcept {
  return std::holds_alternative<std::int64_t>(value) || std::holds_alternative<std::uint64_t>(value);
}

bool Glm5MetadataValue::is_number() const noexcept {
  return is_integer() || std::holds_alternative<double>(value);
}

bool Glm5MetadataValue::is_bool() const noexcept { return std::holds_alternative<bool>(value); }
bool Glm5MetadataValue::is_string() const noexcept { return std::holds_alternative<std::string>(value); }

bool Glm5MetadataValue::is_array() const noexcept {
  return std::holds_alternative<std::vector<std::uint64_t>>(value) ||
         std::holds_alternative<std::vector<std::int64_t>>(value) ||
         std::holds_alternative<std::vector<double>>(value) ||
         std::holds_alternative<std::vector<bool>>(value) ||
         std::holds_alternative<std::vector<std::string>>(value);
}

std::int64_t Glm5MetadataValue::as_i64() const {
  if (const auto* p = std::get_if<std::int64_t>(&value)) return *p;
  if (const auto* p = std::get_if<std::uint64_t>(&value)) return static_cast<std::int64_t>(*p);
  if (const auto* p = std::get_if<bool>(&value)) return *p ? 1 : 0;
  throw std::invalid_argument("GGUF metadata value is not an integer");
}

std::uint64_t Glm5MetadataValue::as_u64() const {
  if (const auto* p = std::get_if<std::uint64_t>(&value)) return *p;
  if (const auto* p = std::get_if<std::int64_t>(&value)) {
    if (*p < 0) throw std::invalid_argument("GGUF metadata integer is negative");
    return static_cast<std::uint64_t>(*p);
  }
  throw std::invalid_argument("GGUF metadata value is not an unsigned integer");
}

double Glm5MetadataValue::as_f64() const {
  if (const auto* p = std::get_if<double>(&value)) return *p;
  if (const auto* p = std::get_if<std::int64_t>(&value)) return static_cast<double>(*p);
  if (const auto* p = std::get_if<std::uint64_t>(&value)) return static_cast<double>(*p);
  throw std::invalid_argument("GGUF metadata value is not numeric");
}

bool Glm5MetadataValue::as_bool() const {
  if (const auto* p = std::get_if<bool>(&value)) return *p;
  if (is_integer()) return as_i64() != 0;
  throw std::invalid_argument("GGUF metadata value is not a boolean");
}

const std::string& Glm5MetadataValue::as_string() const {
  if (const auto* p = std::get_if<std::string>(&value)) return *p;
  throw std::invalid_argument("GGUF metadata value is not a string");
}

std::vector<std::int64_t> Glm5MetadataValue::as_i64_array() const {
  if (const auto* p = std::get_if<std::vector<std::int64_t>>(&value)) return *p;
  if (const auto* p = std::get_if<std::vector<std::uint64_t>>(&value)) {
    std::vector<std::int64_t> out;
    out.reserve(p->size());
    for (std::uint64_t v : *p) out.push_back(static_cast<std::int64_t>(v));
    return out;
  }
  if (const auto* p = std::get_if<std::vector<bool>>(&value)) {
    std::vector<std::int64_t> out;
    out.reserve(p->size());
    for (bool v : *p) out.push_back(v ? 1 : 0);
    return out;
  }
  throw std::invalid_argument("GGUF metadata value is not an integer array");
}

std::vector<double> Glm5MetadataValue::as_f64_array() const {
  if (const auto* p = std::get_if<std::vector<double>>(&value)) return *p;
  if (is_array()) {
    const auto ints = as_i64_array();
    std::vector<double> out;
    out.reserve(ints.size());
    for (std::int64_t v : ints) out.push_back(static_cast<double>(v));
    return out;
  }
  throw std::invalid_argument("GGUF metadata value is not a numeric array");
}

std::vector<std::string> Glm5MetadataValue::as_string_array() const {
  if (const auto* p = std::get_if<std::vector<std::string>>(&value)) return *p;
  throw std::invalid_argument("GGUF metadata value is not a string array");
}

std::uint64_t Glm5GgufTensor::numel() const noexcept {
  if (dims.empty()) return 0;
  std::uint64_t n = 1;
  for (std::uint64_t d : dims) n *= d;
  return n;
}

Glm5GgufFile::Glm5GgufFile(const std::filesystem::path& path)
    : path_(path), abs_path_(std::filesystem::absolute(path)) {
  fd_ = ::open(abs_path_.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) {
    throw std::runtime_error("cannot open GGUF " + path_.string() + ": " + std::strerror(errno));
  }
  struct stat st{};
  if (::fstat(fd_, &st) != 0) {
    const int err = errno;
    close_fd();
    throw std::runtime_error("fstat failed on " + path_.string() + ": " + std::strerror(err));
  }
  if (!S_ISREG(st.st_mode) || st.st_size < 0) {
    close_fd();
    throw std::runtime_error(path_.string() + ": GGUF path is not a regular file");
  }
  open_stat_.dev = static_cast<std::uint64_t>(st.st_dev);
  open_stat_.ino = static_cast<std::uint64_t>(st.st_ino);
  open_stat_.size = static_cast<std::uint64_t>(st.st_size);
  open_stat_.mtime_sec = static_cast<std::int64_t>(st.st_mtim.tv_sec);
  open_stat_.mtime_nsec = static_cast<std::int64_t>(st.st_mtim.tv_nsec);
  open_stat_.ctime_sec = static_cast<std::int64_t>(st.st_ctim.tv_sec);
  open_stat_.ctime_nsec = static_cast<std::int64_t>(st.st_ctim.tv_nsec);
  file_size_ = open_stat_.size;
  try {
    parse_header();
    const FileStatSnapshot post_stat = validate_open_stat();
    if (!(post_stat == open_stat_)) {
      throw std::runtime_error(path_.string() + ": GGUF file stat/timestamps changed during open");
    }
  } catch (...) {
    close_fd();
    throw;
  }
}

Glm5GgufFile::~Glm5GgufFile() { close_fd(); }

Glm5GgufFile::Glm5GgufFile(Glm5GgufFile&& other) noexcept
    : path_(std::move(other.path_)),
      abs_path_(std::move(other.abs_path_)),
      fd_(other.fd_),
      version_(other.version_),
      alignment_(other.alignment_),
      file_size_(other.file_size_),
      data_start_(other.data_start_),
      open_stat_(other.open_stat_),
      header_sha256_(other.header_sha256_),
      metadata_(std::move(other.metadata_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)),
      verified_sha256_(other.verified_sha256_),
      verified_stat_(other.verified_stat_),
      verified_chunk_bytes_(other.verified_chunk_bytes_),
      verified_chunk_sha256_(std::move(other.verified_chunk_sha256_)),
      verified_tensor_sha256_(std::move(other.verified_tensor_sha256_)),
      mutated_(other.mutated_) {
  other.fd_ = -1;
  other.verified_sha256_.reset();
  other.verified_chunk_bytes_ = 0;
  other.verified_chunk_sha256_.clear();
  other.verified_tensor_sha256_.clear();
  other.mutated_ = false;
}

Glm5GgufFile& Glm5GgufFile::operator=(Glm5GgufFile&& other) noexcept {
  if (this != &other) {
    close_fd();
    path_ = std::move(other.path_);
    abs_path_ = std::move(other.abs_path_);
    fd_ = other.fd_;
    version_ = other.version_;
    alignment_ = other.alignment_;
    file_size_ = other.file_size_;
    data_start_ = other.data_start_;
    open_stat_ = other.open_stat_;
    header_sha256_ = other.header_sha256_;
    metadata_ = std::move(other.metadata_);
    tensors_ = std::move(other.tensors_);
    tensor_index_ = std::move(other.tensor_index_);
    verified_sha256_ = other.verified_sha256_;
    verified_stat_ = other.verified_stat_;
    verified_chunk_bytes_ = other.verified_chunk_bytes_;
    verified_chunk_sha256_ = std::move(other.verified_chunk_sha256_);
    verified_tensor_sha256_ = std::move(other.verified_tensor_sha256_);
    mutated_ = other.mutated_;
    other.fd_ = -1;
    other.verified_sha256_.reset();
    other.verified_chunk_bytes_ = 0;
    other.verified_chunk_sha256_.clear();
    other.verified_tensor_sha256_.clear();
    other.mutated_ = false;
  }
  return *this;
}

void Glm5GgufFile::close_fd() noexcept {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void Glm5GgufFile::invalidate_mutated(const std::string& reason) const {
  mutated_ = true;
  verified_sha256_.reset();
  verified_chunk_bytes_ = 0;
  verified_chunk_sha256_.clear();
  verified_tensor_sha256_.clear();
  throw std::runtime_error(path_.string() + ": " + reason);
}

Glm5GgufFile::FileStatSnapshot Glm5GgufFile::validate_open_stat() const {
  if (mutated_) {
    throw std::runtime_error(path_.string() + ": GGUF file invalidated after in-place mutation");
  }
  if (fd_ < 0) {
    throw std::runtime_error(path_.string() + ": closed GGUF file");
  }
  struct stat fd_st{};
  if (::fstat(fd_, &fd_st) != 0) {
    invalidate_mutated("fstat failed while open: " + std::string(std::strerror(errno)));
  }
  if (!S_ISREG(fd_st.st_mode) || fd_st.st_nlink == 0 || fd_st.st_size < 0) {
    invalidate_mutated("GGUF file unlinked or no longer a regular file");
  }
  FileStatSnapshot cur;
  cur.dev = static_cast<std::uint64_t>(fd_st.st_dev);
  cur.ino = static_cast<std::uint64_t>(fd_st.st_ino);
  cur.size = static_cast<std::uint64_t>(fd_st.st_size);
  cur.mtime_sec = static_cast<std::int64_t>(fd_st.st_mtim.tv_sec);
  cur.mtime_nsec = static_cast<std::int64_t>(fd_st.st_mtim.tv_nsec);
  cur.ctime_sec = static_cast<std::int64_t>(fd_st.st_ctim.tv_sec);
  cur.ctime_nsec = static_cast<std::int64_t>(fd_st.st_ctim.tv_nsec);
  if (cur.dev != open_stat_.dev || cur.ino != open_stat_.ino) {
    invalidate_mutated("GGUF file identity changed while open");
  }
  if (cur.size != open_stat_.size) {
    invalidate_mutated("GGUF file size changed while open (" + std::to_string(open_stat_.size) + " -> " +
                       std::to_string(cur.size) + ")");
  }
  struct stat path_st{};
  if (::stat(abs_path_.c_str(), &path_st) != 0) {
    invalidate_mutated("GGUF path missing or inaccessible while open: " + std::string(std::strerror(errno)));
  }
  if (!S_ISREG(path_st.st_mode) || static_cast<std::uint64_t>(path_st.st_dev) != open_stat_.dev ||
      static_cast<std::uint64_t>(path_st.st_ino) != open_stat_.ino) {
    invalidate_mutated("GGUF path replaced while open");
  }
  return cur;
}

void Glm5GgufFile::parse_header() {
  Sha256 hdr_hasher;
  Cursor c{fd_, 0, file_size_, path_.filename().string(), &hdr_hasher};
  const std::uint32_t magic = c.read_pod<std::uint32_t>();
  if (magic != kGgufMagic) {
    throw std::runtime_error(path_.string() + ": invalid GGUF magic");
  }
  version_ = c.read_pod<std::uint32_t>();
  if (version_ != 2 && version_ != 3) {
    throw std::runtime_error(path_.string() + ": unsupported GGUF version " + std::to_string(version_));
  }
  const std::uint64_t n_tensors = c.read_pod<std::uint64_t>();
  const std::uint64_t n_kv = c.read_pod<std::uint64_t>();
  for (std::uint64_t i = 0; i < n_kv; ++i) {
    std::string key = c.read_str();
    Glm5MetadataValue val = c.read_value();
    metadata_.emplace(std::move(key), std::move(val));
  }
  if (const auto it = metadata_.find("general.alignment"); it != metadata_.end() && it->second.is_integer()) {
    const std::uint64_t a = it->second.as_u64();
    if (a > 0) alignment_ = a;
  }
  tensors_.reserve(static_cast<std::size_t>(n_tensors));
  for (std::uint64_t i = 0; i < n_tensors; ++i) {
    Glm5GgufTensor t;
    t.name = c.read_str();
    const std::uint32_t ndims = c.read_pod<std::uint32_t>();
    if (ndims == 0 || ndims > 4) {
      throw std::runtime_error(path_.string() + ": unsupported tensor rank for " + t.name);
    }
    t.dims.resize(ndims);
    for (std::uint32_t d = 0; d < ndims; ++d) t.dims[d] = c.read_pod<std::uint64_t>();
    t.type_id = c.read_pod<std::uint32_t>();
    t.type_name = ggml_type_name(t.type_id);
    t.offset = c.read_pod<std::uint64_t>();
    GgmlBlockGeometry geom{};
    if (ggml_block_geometry(t.type_id, geom)) {
      const std::uint64_t elems = t.numel();
      if (elems % geom.block_elems != 0) {
        throw std::runtime_error(path_.string() + ": tensor " + t.name + " numel not aligned to block size");
      }
      t.byte_size = (elems / geom.block_elems) * geom.block_bytes;
    }
    if (!tensor_index_.emplace(t.name, tensors_.size()).second) {
      throw std::runtime_error(path_.string() + ": duplicate tensor " + t.name);
    }
    tensors_.push_back(std::move(t));
  }
  if (alignment_ == 0 || c.pos > std::numeric_limits<std::uint64_t>::max() - (alignment_ - 1)) {
    throw std::runtime_error(path_.string() + ": GGUF header alignment overflow");
  }
  data_start_ = ((c.pos + alignment_ - 1) / alignment_) * alignment_;
  const std::uint64_t hdr_end = std::min(data_start_, file_size_);
  std::uint8_t pad_buf[4096];
  while (c.pos < hdr_end) {
    const std::size_t chunk = static_cast<std::size_t>(std::min<std::uint64_t>(sizeof(pad_buf), hdr_end - c.pos));
    c.read_exact(pad_buf, chunk);
  }
  header_sha256_ = hdr_hasher.finish_bytes();
  for (const Glm5GgufTensor& t : tensors_) {
    if (t.byte_size > 0 &&
        (data_start_ > file_size_ || t.offset > file_size_ - data_start_ ||
         t.byte_size > file_size_ - data_start_ - t.offset)) {
      throw std::runtime_error(path_.string() + ": tensor " + t.name + " exceeds file bounds");
    }
  }
}

const Glm5GgufTensor* Glm5GgufFile::find_tensor(std::string_view name) const noexcept {
  const auto it = tensor_index_.find(std::string(name));
  return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const Glm5GgufTensor& Glm5GgufFile::at_tensor(std::string_view name) const {
  const auto* t = find_tensor(name);
  if (!t) throw std::out_of_range("GGUF tensor not found: " + std::string(name));
  return *t;
}

void Glm5GgufFile::pread_range_raw(std::uint64_t abs_offset, std::uint64_t bytes, void* dst) const {
  if (abs_offset > file_size_ || bytes > file_size_ - abs_offset) {
    throw std::runtime_error(path_.string() + ": GGUF read out of file bounds");
  }
  auto* out = static_cast<std::uint8_t*>(dst);
  std::uint64_t done = 0;
  while (done < bytes) {
    const ssize_t got = ::pread(fd_, out + done, static_cast<std::size_t>(bytes - done),
                                static_cast<off_t>(abs_offset + done));
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(path_.string() + ": pread failed: " + std::strerror(errno));
    }
    if (got == 0) {
      invalidate_mutated("unexpected EOF during pread (file truncated in-place)");
    }
    done += static_cast<std::uint64_t>(got);
  }
}

void Glm5GgufFile::read_range(std::uint64_t abs_offset, std::uint64_t bytes, void* dst) const {
  if (bytes > 0 && dst == nullptr) {
    throw std::invalid_argument(path_.string() + ": GGUF read_range destination pointer is null");
  }
  if (abs_offset > file_size_ || bytes > file_size_ - abs_offset) {
    throw std::runtime_error(path_.string() + ": GGUF read out of file bounds");
  }
  auto zero_dst = [&]() noexcept {
    if (bytes > 0 && dst != nullptr) std::memset(dst, 0, static_cast<std::size_t>(bytes));
  };
  try {
    const FileStatSnapshot cur = validate_open_stat();
    if (verified_sha256_.has_value()) {
      if (cur.mtime_sec != verified_stat_.mtime_sec || cur.mtime_nsec != verified_stat_.mtime_nsec ||
          cur.ctime_sec != verified_stat_.ctime_sec || cur.ctime_nsec != verified_stat_.ctime_nsec) {
        (void)revalidate_verified();
      }
      if (bytes == 0) return;
      if (verified_chunk_bytes_ == 0 || verified_chunk_sha256_.empty()) {
        invalidate_mutated("missing chunk digests on verified GGUF");
      }
      const std::uint64_t first_chunk = abs_offset / verified_chunk_bytes_;
      const std::uint64_t last_chunk = (abs_offset + bytes - 1) / verified_chunk_bytes_;
      for (std::uint64_t c = first_chunk; c <= last_chunk; ++c) {
        const std::uint64_t chunk_off = c * verified_chunk_bytes_;
        const std::uint64_t chunk_len = std::min<std::uint64_t>(verified_chunk_bytes_, file_size_ - chunk_off);
        std::vector<std::uint8_t> chunk_buf(static_cast<std::size_t>(chunk_len));
        pread_range_raw(chunk_off, chunk_len, chunk_buf.data());
        if (c >= verified_chunk_sha256_.size() ||
            sha256_bytes(chunk_buf.data(), chunk_buf.size()) != verified_chunk_sha256_[static_cast<std::size_t>(c)]) {
          invalidate_mutated("GGUF bytes modified in-place after verification");
        }
        const std::uint64_t copy_beg = std::max(abs_offset, chunk_off);
        const std::uint64_t copy_end = std::min(abs_offset + bytes, chunk_off + chunk_len);
        std::memcpy(static_cast<std::uint8_t*>(dst) + static_cast<std::size_t>(copy_beg - abs_offset),
                    chunk_buf.data() + static_cast<std::size_t>(copy_beg - chunk_off),
                    static_cast<std::size_t>(copy_end - copy_beg));
      }
      const FileStatSnapshot post = validate_open_stat();
      if (post.mtime_sec != verified_stat_.mtime_sec || post.mtime_nsec != verified_stat_.mtime_nsec ||
          post.ctime_sec != verified_stat_.ctime_sec || post.ctime_nsec != verified_stat_.ctime_nsec) {
        (void)revalidate_verified();
      }
      return;
    }

    if (cur.mtime_sec != open_stat_.mtime_sec || cur.mtime_nsec != open_stat_.mtime_nsec) {
      invalidate_mutated("GGUF file modified while open");
    }
    if (bytes > 0) pread_range_raw(abs_offset, bytes, dst);
    const FileStatSnapshot post = validate_open_stat();
    if (post.mtime_sec != open_stat_.mtime_sec || post.mtime_nsec != open_stat_.mtime_nsec) {
      invalidate_mutated("GGUF file modified during read");
    }
  } catch (...) {
    zero_dst();
    throw;
  }
}

std::vector<std::byte> Glm5GgufFile::read_raw(std::string_view name) const {
  const auto it = tensor_index_.find(std::string(name));
  if (it == tensor_index_.end()) throw std::out_of_range("GGUF tensor not found: " + std::string(name));
  const std::size_t idx = it->second;
  const Glm5GgufTensor& t = tensors_[idx];
  if (t.byte_size == 0) {
    throw std::runtime_error("unknown byte size for GGUF tensor " + t.name + " (" + t.type_name + ")");
  }
  const FileStatSnapshot cur = validate_open_stat();
  if (verified_sha256_.has_value()) {
    if (cur.mtime_sec != verified_stat_.mtime_sec || cur.mtime_nsec != verified_stat_.mtime_nsec ||
        cur.ctime_sec != verified_stat_.ctime_sec || cur.ctime_nsec != verified_stat_.ctime_nsec) {
      (void)revalidate_verified();
    }
    if (idx >= verified_tensor_sha256_.size()) {
      invalidate_mutated("missing tensor digest on verified GGUF");
    }
    std::vector<std::byte> buf(static_cast<std::size_t>(t.byte_size));
    pread_range_raw(data_start_ + t.offset, t.byte_size, buf.data());
    if (sha256_bytes(buf.data(), buf.size()) != verified_tensor_sha256_[idx]) {
      invalidate_mutated("GGUF tensor '" + t.name + "' modified in-place after verification");
    }
    const FileStatSnapshot post = validate_open_stat();
    if (post.mtime_sec != verified_stat_.mtime_sec || post.mtime_nsec != verified_stat_.mtime_nsec ||
        post.ctime_sec != verified_stat_.ctime_sec || post.ctime_nsec != verified_stat_.ctime_nsec) {
      (void)revalidate_verified();
    }
    return buf;
  }

  if (cur.mtime_sec != open_stat_.mtime_sec || cur.mtime_nsec != open_stat_.mtime_nsec) {
    invalidate_mutated("GGUF file modified while open");
  }
  std::vector<std::byte> buf(static_cast<std::size_t>(t.byte_size));
  pread_range_raw(data_start_ + t.offset, t.byte_size, buf.data());
  const FileStatSnapshot post = validate_open_stat();
  if (post.mtime_sec != open_stat_.mtime_sec || post.mtime_nsec != open_stat_.mtime_nsec) {
    invalidate_mutated("GGUF file modified during read");
  }
  return buf;
}

std::vector<float> Glm5GgufFile::read_f32(std::string_view name) const {
  const Glm5GgufTensor& t = at_tensor(name);
  const std::uint64_t n = t.numel();
  const std::vector<std::byte> raw = read_raw(name);
  std::vector<float> out(static_cast<std::size_t>(n));
  if (t.type_id == static_cast<std::uint32_t>(GgmlType::F32)) {
    std::memcpy(out.data(), raw.data(), raw.size());
  } else if (t.type_id == static_cast<std::uint32_t>(GgmlType::F16)) {
    for (std::uint64_t i = 0; i < n; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, raw.data() + i * 2, 2);
      out[static_cast<std::size_t>(i)] = fp16_bits_to_float(bits);
    }
  } else if (t.type_id == static_cast<std::uint32_t>(GgmlType::BF16)) {
    for (std::uint64_t i = 0; i < n; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, raw.data() + i * 2, 2);
      out[static_cast<std::size_t>(i)] = bf16_bits_to_float(bits);
    }
  } else if (glm5_quant_type_supported(t.type_id)) {
    glm5_dequantize_row_f32(t.type_id, raw.data(), n, out.data());
  } else {
    throw std::invalid_argument("read_f32: unsupported GGML type " + t.type_name + " for " + t.name);
  }
  return out;
}

std::array<std::uint8_t, 32> sha256_bytes_scalar(const void* data, std::size_t bytes) noexcept {
  Sha256 s;
  s.force_scalar = true;
  s.update(data, bytes);
  return s.finish_bytes();
}

bool glm5_sha256_hardware_accelerated() noexcept { return cpu_supports_sha_ni(); }

std::array<std::uint8_t, 32> sha256_bytes(const void* data, std::size_t bytes) noexcept {
  Sha256 s;
  s.update(data, bytes);
  return s.finish_bytes();
}

std::array<std::uint8_t, 32> sha256_file(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("cannot open file for sha256 " + path.string() + ": " + std::strerror(errno));
  }
  Sha256 s;
  std::vector<std::uint8_t> buf(1ull << 20);
  while (true) {
    const ssize_t got = ::read(fd, buf.data(), buf.size());
    if (got < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd);
      throw std::runtime_error("read failed for sha256 " + path.string() + ": " + std::strerror(err));
    }
    if (got == 0) break;
    s.update(buf.data(), static_cast<std::size_t>(got));
  }
  ::close(fd);
  return s.finish_bytes();
}

std::string sha256_to_hex(const std::array<std::uint8_t, 32>& digest) {
  std::string out;
  out.resize(64);
  for (std::size_t i = 0; i < 32; ++i) {
    std::snprintf(&out[2 * i], 3, "%02x", static_cast<unsigned>(digest[i]));
  }
  return out;
}

std::array<std::uint8_t, 32> sha256_from_hex(std::string_view hex) {
  if (hex.size() != 64) {
    throw std::invalid_argument("SHA-256 hex digest must be 64 characters");
  }
  auto hex_nibble = [&](char c) -> std::uint8_t {
    if (c >= '0' && c <= '9') return static_cast<std::uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<std::uint8_t>(10 + c - 'a');
    if (c >= 'A' && c <= 'F') return static_cast<std::uint8_t>(10 + c - 'A');
    throw std::invalid_argument("invalid hex character in SHA-256 digest");
  };
  std::array<std::uint8_t, 32> out{};
  for (std::size_t i = 0; i < 32; ++i) {
    out[i] = static_cast<std::uint8_t>((hex_nibble(hex[2 * i]) << 4) | hex_nibble(hex[2 * i + 1]));
  }
  return out;
}

bool is_nonzero_sha256(const std::array<std::uint8_t, 32>& digest) noexcept {
  for (std::uint8_t b : digest) {
    if (b != 0) return true;
  }
  return false;
}

namespace {

std::size_t resolve_worker_budget(std::size_t requested) noexcept {
  if (requested > 0) return requested;
  const unsigned int hw = std::thread::hardware_concurrency();
  const std::size_t eff = (hw > 0) ? static_cast<std::size_t>(hw) : 4u;
  return std::clamp<std::size_t>(eff, 1u, 16u);
}

struct TensorBucketState {
  std::vector<TensorHashSpan> spans;
  std::vector<std::size_t> active;
  std::size_t next_span = 0;
};

}  // namespace

std::array<std::uint8_t, 32> Glm5GgufFile::hash_live_contents(
    bool record_subhashes, std::size_t worker_budget, FileStatSnapshot& out_stat, std::size_t& out_chunk_bytes,
    std::vector<std::array<std::uint8_t, 32>>& out_chunk_sha256,
    std::vector<std::array<std::uint8_t, 32>>& out_tensor_sha256) const {
  const FileStatSnapshot pre_stat = validate_open_stat();

  out_chunk_bytes = 0;
  out_chunk_sha256.clear();
  out_tensor_sha256.clear();

  std::vector<TensorHashSpan> spans;
  if (record_subhashes) {
    out_chunk_bytes = (file_size_ <= (64ull << 20)) ? 65536ull : 1048576ull;
    out_tensor_sha256.assign(tensors_.size(), {});
    spans.reserve(tensors_.size());
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
      if (tensors_[i].byte_size == 0) continue;
      const std::uint64_t start = data_start_ + tensors_[i].offset;
      spans.push_back(TensorHashSpan{start, start + tensors_[i].byte_size, i, {}});
    }
    std::sort(spans.begin(), spans.end(),
              [](const TensorHashSpan& a, const TensorHashSpan& b) { return a.start < b.start; });
  }

  Sha256 file_hasher;
  Sha256 hdr_hasher;
  const std::uint64_t hdr_end = std::min(data_start_, file_size_);
  const std::size_t eff_workers = resolve_worker_budget(worker_budget);

  if (!record_subhashes || file_size_ < (4ull << 20) || eff_workers < 2u) {
    std::size_t next_span = 0;
    std::vector<std::size_t> active;
    Sha256 chunk_hasher;
    std::size_t chunk_pos = 0;
    if (record_subhashes && file_size_ > 0) {
      out_chunk_sha256.reserve(static_cast<std::size_t>((file_size_ + out_chunk_bytes - 1) / out_chunk_bytes));
    }

    std::vector<std::uint8_t> buf(static_cast<std::size_t>(std::min<std::uint64_t>(file_size_ ? file_size_ : 1ull, 1ull << 20)));
    std::uint64_t off = 0;
    while (off < file_size_) {
      const std::size_t to_read =
          static_cast<std::size_t>(std::min<std::uint64_t>(buf.size(), file_size_ - off));
      const ssize_t got = ::pread(fd_, buf.data(), to_read, static_cast<off_t>(off));
      if (got < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(path_.string() + ": pread failed during SHA-256: " + std::strerror(errno));
      }
      if (got == 0) {
        invalidate_mutated("unexpected EOF during SHA-256 computation (file truncated in-place)");
      }
      const std::size_t got_sz = static_cast<std::size_t>(got);
      const std::uint64_t chunk_start = off;
      const std::uint64_t chunk_end = off + got_sz;

      file_hasher.update(buf.data(), got_sz);
      if (chunk_start < hdr_end) {
        const std::size_t hdr_take = static_cast<std::size_t>(std::min<std::uint64_t>(got_sz, hdr_end - chunk_start));
        hdr_hasher.update(buf.data(), hdr_take);
      }

      if (record_subhashes) {
        std::size_t pos = 0;
        while (pos < got_sz) {
          const std::size_t take = std::min<std::size_t>(got_sz - pos, out_chunk_bytes - chunk_pos);
          chunk_hasher.update(buf.data() + pos, take);
          chunk_pos += take;
          pos += take;
          if (chunk_pos == out_chunk_bytes) {
            out_chunk_sha256.push_back(chunk_hasher.finish_bytes());
            chunk_hasher = Sha256{};
            chunk_pos = 0;
          }
        }

        while (next_span < spans.size() && spans[next_span].start < chunk_end) {
          if (spans[next_span].end > chunk_start) {
            active.push_back(next_span);
          }
          ++next_span;
        }
        std::size_t write_idx = 0;
        for (std::size_t k = 0; k < active.size(); ++k) {
          TensorHashSpan& sp = spans[active[k]];
          const std::uint64_t ov_start = std::max(chunk_start, sp.start);
          const std::uint64_t ov_end = std::min(chunk_end, sp.end);
          if (ov_end > ov_start) {
            sp.hasher.update(buf.data() + static_cast<std::size_t>(ov_start - chunk_start),
                             static_cast<std::size_t>(ov_end - ov_start));
          }
          if (chunk_end >= sp.end) {
            out_tensor_sha256[sp.index] = sp.hasher.finish_bytes();
          } else {
            active[write_idx++] = active[k];
          }
        }
        active.resize(write_idx);
      }

      off = chunk_end;
    }

    if (record_subhashes && chunk_pos > 0) {
      out_chunk_sha256.push_back(chunk_hasher.finish_bytes());
    }
  } else {
    constexpr std::size_t kChunksPerWindow = 16;
    const std::uint64_t win_bytes = static_cast<std::uint64_t>(out_chunk_bytes) * kChunksPerWindow;
    const std::size_t total_chunks =
        static_cast<std::size_t>((file_size_ + out_chunk_bytes - 1) / out_chunk_bytes);
    out_chunk_sha256.assign(total_chunks, {});

    const std::size_t num_windows = static_cast<std::size_t>((file_size_ + win_bytes - 1) / win_bytes);
    const std::size_t n_hash_workers = std::clamp<std::size_t>(eff_workers - 1u, 1u, kChunksPerWindow);
    const std::size_t n_tensor_buckets =
        spans.empty() ? 0u : std::min<std::size_t>({n_hash_workers, spans.size(), std::size_t(4)});

    std::vector<TensorBucketState> buckets(n_tensor_buckets);
    if (n_tensor_buckets > 0) {
      std::vector<std::uint64_t> bucket_bytes(n_tensor_buckets, 0);
      for (const TensorHashSpan& sp : spans) {
        std::size_t best = 0;
        for (std::size_t b = 1; b < n_tensor_buckets; ++b) {
          if (bucket_bytes[b] < bucket_bytes[best]) best = b;
        }
        bucket_bytes[best] += (sp.end - sp.start);
        buckets[best].spans.push_back(sp);
      }
    }

    const std::size_t buf_cap = static_cast<std::size_t>(std::min<std::uint64_t>(win_bytes, file_size_));
    std::vector<std::uint8_t> bufs[2] = {std::vector<std::uint8_t>(buf_cap), std::vector<std::uint8_t>(buf_cap)};

    auto pread_exact_window = [&](std::uint64_t off, std::size_t need, std::uint8_t* dst,
                                  bool& out_eof, int& out_errno) -> bool {
      std::size_t done = 0;
      while (done < need) {
        const ssize_t got = ::pread(fd_, dst + done, need - done, static_cast<off_t>(off + done));
        if (got < 0) {
          if (errno == EINTR) continue;
          out_errno = errno;
          return false;
        }
        if (got == 0) {
          out_eof = true;
          return false;
        }
        done += static_cast<std::size_t>(got);
      }
      return true;
    };

    // Read window 0 synchronously before spawning reader/workers so slot 0 starts populated.
    {
      const std::size_t w0_len = static_cast<std::size_t>(std::min<std::uint64_t>(win_bytes, file_size_));
      bool eof0 = false;
      int err0 = 0;
      if (!pread_exact_window(0, w0_len, bufs[0].data(), eof0, err0)) {
        if (eof0) invalidate_mutated("unexpected EOF during SHA-256 computation (file truncated in-place)");
        throw std::runtime_error(path_.string() + ": pread failed during SHA-256: " + std::strerror(err0));
      }
    }

    std::mutex reader_mu;
    std::condition_variable reader_cv;
    bool slot_free[2] = {false, true};
    bool slot_ready[2] = {true, false};
    bool reader_stop = false;
    bool reader_failed = false;
    bool reader_eof = false;
    int reader_errno = 0;

    std::mutex work_mu;
    std::condition_variable work_cv;
    std::condition_variable work_done_cv;
    bool work_stop = false;
    std::size_t work_epoch = 0;
    std::size_t workers_done = 0;
    const std::uint8_t* cur_buf_ptr = nullptr;
    std::uint64_t cur_win_start = 0;
    std::uint64_t cur_win_end = 0;
    std::size_t cur_base_chunk = 0;
    std::size_t cur_n_chunks = 0;
    std::atomic<std::size_t> next_chunk{0};

    std::thread reader_thread;
    std::vector<std::thread> workers;
    struct PoolGuard {
      std::mutex& r_mu;
      std::condition_variable& r_cv;
      bool& r_stop;
      std::mutex& w_mu;
      std::condition_variable& w_cv;
      bool& w_stop;
      std::thread& r_thr;
      std::vector<std::thread>& w_thrs;
      ~PoolGuard() {
        {
          std::lock_guard<std::mutex> lk(r_mu);
          r_stop = true;
        }
        r_cv.notify_all();
        {
          std::lock_guard<std::mutex> lk(w_mu);
          w_stop = true;
        }
        w_cv.notify_all();
        if (r_thr.joinable()) r_thr.join();
        for (auto& t : w_thrs) {
          if (t.joinable()) t.join();
        }
      }
    } guard{reader_mu, reader_cv, reader_stop, work_mu, work_cv, work_stop, reader_thread, workers};

    if (num_windows > 1) {
      reader_thread = std::thread([&] {
        for (std::size_t rw = 1; rw < num_windows; ++rw) {
          const std::size_t slot = rw & 1u;
          {
            std::unique_lock<std::mutex> lk(reader_mu);
            reader_cv.wait(lk, [&] { return reader_stop || slot_free[slot]; });
            if (reader_stop) return;
            slot_free[slot] = false;
          }
          const std::uint64_t off = static_cast<std::uint64_t>(rw) * win_bytes;
          const std::size_t need = static_cast<std::size_t>(std::min<std::uint64_t>(win_bytes, file_size_ - off));
          bool eof = false;
          int err = 0;
          const bool ok = pread_exact_window(off, need, bufs[slot].data(), eof, err);
          {
            std::lock_guard<std::mutex> lk(reader_mu);
            if (ok) {
              slot_ready[slot] = true;
            } else {
              reader_failed = true;
              reader_eof = eof;
              reader_errno = err;
            }
          }
          reader_cv.notify_all();
          if (!ok) return;
        }
      });
    }

    workers.reserve(n_hash_workers);
    for (std::size_t tid = 0; tid < n_hash_workers; ++tid) {
      workers.emplace_back([&, tid] {
        std::size_t seen_epoch = 0;
        while (true) {
          const std::uint8_t* wbuf = nullptr;
          std::uint64_t wstart = 0;
          std::uint64_t wend = 0;
          std::size_t wbase_chunk = 0;
          std::size_t wn_chunks = 0;
          {
            std::unique_lock<std::mutex> lk(work_mu);
            work_cv.wait(lk, [&] { return work_stop || work_epoch != seen_epoch; });
            if (work_stop) return;
            seen_epoch = work_epoch;
            wbuf = cur_buf_ptr;
            wstart = cur_win_start;
            wend = cur_win_end;
            wbase_chunk = cur_base_chunk;
            wn_chunks = cur_n_chunks;
          }

          if (tid < buckets.size()) {
            TensorBucketState& bk = buckets[tid];
            while (bk.next_span < bk.spans.size() && bk.spans[bk.next_span].start < wend) {
              if (bk.spans[bk.next_span].end > wstart) {
                bk.active.push_back(bk.next_span);
              }
              ++bk.next_span;
            }
            std::size_t write_idx = 0;
            for (std::size_t a = 0; a < bk.active.size(); ++a) {
              TensorHashSpan& sp = bk.spans[bk.active[a]];
              const std::uint64_t ov_start = std::max(wstart, sp.start);
              const std::uint64_t ov_end = std::min(wend, sp.end);
              if (ov_end > ov_start) {
                sp.hasher.update(wbuf + static_cast<std::size_t>(ov_start - wstart),
                                 static_cast<std::size_t>(ov_end - ov_start));
              }
              if (wend >= sp.end) {
                out_tensor_sha256[sp.index] = sp.hasher.finish_bytes();
              } else {
                bk.active[write_idx++] = bk.active[a];
              }
            }
            bk.active.resize(write_idx);
          }

          const std::uint64_t win_len = wend - wstart;
          while (true) {
            const std::size_t c_local = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (c_local >= wn_chunks) break;
            const std::size_t c_off = c_local * out_chunk_bytes;
            const std::size_t c_len =
                static_cast<std::size_t>(std::min<std::uint64_t>(out_chunk_bytes, win_len - c_off));
            out_chunk_sha256[wbase_chunk + c_local] = sha256_bytes(wbuf + c_off, c_len);
          }

          {
            std::lock_guard<std::mutex> lk(work_mu);
            ++workers_done;
            if (workers_done == n_hash_workers) {
              work_done_cv.notify_one();
            }
          }
        }
      });
    }

    for (std::size_t w = 0; w < num_windows; ++w) {
      const std::size_t slot = w & 1u;
      {
        std::unique_lock<std::mutex> lk(reader_mu);
        reader_cv.wait(lk, [&] { return slot_ready[slot] || reader_failed; });
        if (reader_failed && !slot_ready[slot]) {
          if (reader_eof) invalidate_mutated("unexpected EOF during SHA-256 computation (file truncated in-place)");
          throw std::runtime_error(path_.string() + ": pread failed during SHA-256: " + std::strerror(reader_errno));
        }
      }

      const std::uint64_t wstart = static_cast<std::uint64_t>(w) * win_bytes;
      const std::size_t wlen = static_cast<std::size_t>(std::min<std::uint64_t>(win_bytes, file_size_ - wstart));
      const std::uint64_t wend = wstart + wlen;
      const std::size_t base_chunk = static_cast<std::size_t>(wstart / out_chunk_bytes);
      const std::size_t n_chunks = (wlen + out_chunk_bytes - 1u) / out_chunk_bytes;

      {
        std::lock_guard<std::mutex> lk(work_mu);
        cur_buf_ptr = bufs[slot].data();
        cur_win_start = wstart;
        cur_win_end = wend;
        cur_base_chunk = base_chunk;
        cur_n_chunks = n_chunks;
        next_chunk.store(0, std::memory_order_relaxed);
        workers_done = 0;
        ++work_epoch;
      }
      work_cv.notify_all();

      file_hasher.update(bufs[slot].data(), wlen);
      if (wstart < hdr_end) {
        const std::size_t hdr_take = static_cast<std::size_t>(std::min<std::uint64_t>(wlen, hdr_end - wstart));
        hdr_hasher.update(bufs[slot].data(), hdr_take);
      }

      {
        std::unique_lock<std::mutex> lk(work_mu);
        work_done_cv.wait(lk, [&] { return workers_done == n_hash_workers; });
      }

      {
        std::lock_guard<std::mutex> lk(reader_mu);
        slot_ready[slot] = false;
        slot_free[slot] = true;
      }
      reader_cv.notify_all();
    }

    {
      std::lock_guard<std::mutex> lk(reader_mu);
      if (reader_failed) {
        if (reader_eof) invalidate_mutated("unexpected EOF during SHA-256 computation (file truncated in-place)");
        throw std::runtime_error(path_.string() + ": pread failed during SHA-256: " + std::strerror(reader_errno));
      }
    }
  }

  if (hdr_hasher.finish_bytes() != header_sha256_) {
    invalidate_mutated("GGUF header modified in-place while open");
  }
  const FileStatSnapshot post_stat = validate_open_stat();
  if (!(post_stat == pre_stat)) {
    invalidate_mutated("GGUF file changed during SHA-256 verification");
  }
  out_stat = post_stat;
  return file_hasher.finish_bytes();
}

std::array<std::uint8_t, 32> Glm5GgufFile::compute_sha256_with_workers(std::size_t worker_budget) const {
  FileStatSnapshot live_stat{};
  std::size_t dummy_chunk_bytes = 0;
  std::vector<std::array<std::uint8_t, 32>> dummy_chunks;
  std::vector<std::array<std::uint8_t, 32>> dummy_tensors;
  const auto actual = hash_live_contents(false, worker_budget, live_stat, dummy_chunk_bytes, dummy_chunks, dummy_tensors);
  if (verified_sha256_.has_value() && actual != *verified_sha256_) {
    invalidate_mutated("GGUF shard modified in-place after verification");
  }
  return actual;
}

std::array<std::uint8_t, 32> Glm5GgufFile::compute_sha256() const { return compute_sha256_with_workers(0); }

void Glm5GgufFile::verify_sha256_with_workers(const std::array<std::uint8_t, 32>& expected,
                                              std::size_t worker_budget) const {
  if (!is_nonzero_sha256(expected)) {
    throw std::invalid_argument(path_.string() + ": expected shard SHA-256 digest must not be all-zero");
  }
  FileStatSnapshot live_stat{};
  std::size_t chunk_bytes = 0;
  std::vector<std::array<std::uint8_t, 32>> chunk_hashes;
  std::vector<std::array<std::uint8_t, 32>> tensor_hashes;
  const auto actual = hash_live_contents(true, worker_budget, live_stat, chunk_bytes, chunk_hashes, tensor_hashes);
  if (verified_sha256_.has_value() && actual != *verified_sha256_) {
    invalidate_mutated("GGUF shard modified in-place after prior verification");
  }
  if (actual != expected) {
    throw std::runtime_error(path_.string() + ": shard SHA-256 mismatch (expected " + sha256_to_hex(expected) +
                             ", got " + sha256_to_hex(actual) + ")");
  }
  verified_sha256_ = actual;
  verified_stat_ = live_stat;
  verified_chunk_bytes_ = chunk_bytes;
  verified_chunk_sha256_ = std::move(chunk_hashes);
  verified_tensor_sha256_ = std::move(tensor_hashes);
}

void Glm5GgufFile::verify_sha256(const std::array<std::uint8_t, 32>& expected) const {
  verify_sha256_with_workers(expected, 0);
}

std::array<std::uint8_t, 32> Glm5GgufFile::revalidate_verified() const {
  if (!is_verified()) {
    throw std::runtime_error(path_.string() + ": GGUF shard is not in a verified state");
  }
  const std::array<std::uint8_t, 32> expected = *verified_sha256_;
  verify_sha256(expected);
  return expected;
}

std::array<std::uint8_t, 32> Glm5GgufFile::verified_sha256() const {
  if (!is_verified()) {
    throw std::runtime_error(path_.string() + ": GGUF shard is not in a verified state");
  }
  if (!fast_stat_unchanged()) {
    return revalidate_verified();
  }
  return *verified_sha256_;
}

bool Glm5GgufFile::fast_stat_unchanged() const noexcept {
  if (mutated_ || fd_ < 0) return false;
  struct stat fd_st{};
  if (::fstat(fd_, &fd_st) != 0) return false;
  if (!S_ISREG(fd_st.st_mode) || fd_st.st_nlink == 0 || fd_st.st_size < 0) return false;
  const FileStatSnapshot& ref = verified_sha256_.has_value() ? verified_stat_ : open_stat_;
  if (static_cast<std::uint64_t>(fd_st.st_dev) != ref.dev ||
      static_cast<std::uint64_t>(fd_st.st_ino) != ref.ino ||
      static_cast<std::uint64_t>(fd_st.st_size) != ref.size ||
      static_cast<std::int64_t>(fd_st.st_mtim.tv_sec) != ref.mtime_sec ||
      static_cast<std::int64_t>(fd_st.st_mtim.tv_nsec) != ref.mtime_nsec ||
      static_cast<std::int64_t>(fd_st.st_ctim.tv_sec) != ref.ctime_sec ||
      static_cast<std::int64_t>(fd_st.st_ctim.tv_nsec) != ref.ctime_nsec) {
    return false;
  }
  struct stat path_st{};
  if (::stat(abs_path_.c_str(), &path_st) != 0) return false;
  if (!S_ISREG(path_st.st_mode) || static_cast<std::uint64_t>(path_st.st_dev) != ref.dev ||
      static_cast<std::uint64_t>(path_st.st_ino) != ref.ino) {
    return false;
  }
  return true;
}

std::vector<std::filesystem::path> Glm5GgufSet::discover_shards(const std::filesystem::path& path) {
  if (std::filesystem::is_directory(path)) {
    std::vector<std::pair<ParsedShardName, std::filesystem::path>> sharded;
    std::vector<std::filesystem::path> plain;
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
      if (!entry.is_regular_file() || entry.path().extension() != ".gguf") continue;
      const std::string fname = entry.path().filename().string();
      if (const auto parsed = parse_shard_filename(fname)) {
        sharded.emplace_back(*parsed, entry.path());
      } else {
        plain.push_back(entry.path());
      }
    }
    if (!sharded.empty() && !plain.empty()) {
      throw std::invalid_argument(path.string() + ": directory mixes sharded and standalone GGUF files");
    }
    if (!sharded.empty()) {
      const std::string& expected_stem = sharded[0].first.stem;
      const std::uint32_t expected_total = sharded[0].first.total;
      std::vector<std::optional<std::filesystem::path>> ordered(expected_total);
      for (const auto& [p, fpath] : sharded) {
        if (p.stem != expected_stem) {
          throw std::invalid_argument(path.string() + ": mixed GGUF shard stems in directory ('" + expected_stem +
                                      "' vs '" + p.stem + "')");
        }
        if (p.total != expected_total) {
          throw std::invalid_argument(path.string() + ": mixed GGUF shard totals in directory");
        }
        if (ordered[p.index - 1].has_value()) {
          throw std::invalid_argument(path.string() + ": duplicate GGUF shard index " + std::to_string(p.index));
        }
        ordered[p.index - 1] = fpath;
      }
      std::vector<std::filesystem::path> out;
      out.reserve(expected_total);
      for (std::uint32_t i = 0; i < expected_total; ++i) {
        if (!ordered[i].has_value()) {
          throw std::invalid_argument(path.string() + ": missing GGUF shard " + std::to_string(i + 1) + "-of-" +
                                      std::to_string(expected_total) + " for stem '" + expected_stem + "'");
        }
        out.push_back(std::move(*ordered[i]));
      }
      return out;
    }
    if (plain.size() == 1) return plain;
    throw std::invalid_argument(path.string() + ": directory does not contain an unambiguous GGUF model");
  }

  if (!std::filesystem::exists(path) || !std::filesystem::is_regular_file(path)) {
    throw std::invalid_argument(path.string() + ": GGUF file does not exist or is not a regular file");
  }
  const std::string fname = path.filename().string();
  if (const auto parsed = parse_shard_filename(fname)) {
    const std::string& stem = parsed->stem;
    const std::uint32_t total = parsed->total;
    const std::filesystem::path parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    std::vector<std::optional<std::filesystem::path>> ordered(total);
    for (const auto& entry : std::filesystem::directory_iterator(parent)) {
      if (!entry.is_regular_file() || entry.path().extension() != ".gguf") continue;
      const std::string cand_name = entry.path().filename().string();
      std::smatch m;
      if (!std::regex_match(cand_name, m, shard_filename_regex())) continue;
      if (m[1].str() != stem) continue;
      const auto cand = parse_shard_filename(cand_name);
      if (cand->total != total) {
        throw std::invalid_argument(path.string() + ": conflicting sibling GGUF shard total for stem '" + stem + "'");
      }
      if (ordered[cand->index - 1].has_value()) {
        throw std::invalid_argument(path.string() + ": duplicate sibling GGUF shard index " +
                                    std::to_string(cand->index));
      }
      ordered[cand->index - 1] = entry.path();
    }
    std::vector<std::filesystem::path> out;
    out.reserve(total);
    for (std::uint32_t i = 0; i < total; ++i) {
      if (!ordered[i].has_value()) {
        throw std::invalid_argument(path.string() + ": missing sibling GGUF shard " + std::to_string(i + 1) + "-of-" +
                                    std::to_string(total) + " for stem '" + stem + "'");
      }
      out.push_back(std::move(*ordered[i]));
    }
    return out;
  }
  return {path};
}

Glm5GgufSet::Glm5GgufSet(const std::filesystem::path& path) : Glm5GgufSet(discover_shards(path)) {}

Glm5GgufSet::Glm5GgufSet(std::vector<std::filesystem::path> shard_paths) {
  if (shard_paths.empty()) throw std::invalid_argument("Glm5GgufSet requires at least one shard path");
  std::set<std::filesystem::path> seen_paths;
  std::vector<std::optional<ParsedShardName>> parsed_names;
  parsed_names.reserve(shard_paths.size());
  bool any_sharded = false;
  for (const auto& p : shard_paths) {
    if (!std::filesystem::exists(p) || !std::filesystem::is_regular_file(p)) {
      throw std::invalid_argument(p.string() + ": GGUF shard does not exist or is not a regular file");
    }
    if (!seen_paths.insert(std::filesystem::weakly_canonical(p)).second) {
      throw std::invalid_argument(p.string() + ": duplicate shard path in Glm5GgufSet");
    }
    auto parsed = parse_shard_filename(p.filename().string());
    if (parsed.has_value()) any_sharded = true;
    parsed_names.push_back(std::move(parsed));
  }
  if (shard_paths.size() == 1 && parsed_names[0].has_value()) {
    if (parsed_names[0]->total != 1 || parsed_names[0]->index != 1) {
      throw std::invalid_argument(shard_paths[0].string() +
                                  ": single-file GGUF set cannot reference multi-shard filename numbering");
    }
  } else if (shard_paths.size() > 1 && any_sharded) {
    const auto expected_total = static_cast<std::uint32_t>(shard_paths.size());
    std::string expected_stem;
    for (std::size_t s = 0; s < shard_paths.size(); ++s) {
      if (!parsed_names[s].has_value()) {
        throw std::invalid_argument(shard_paths[s].string() +
                                    ": cannot mix plain and sharded GGUF filenames in one set");
      }
      if (s == 0) {
        expected_stem = parsed_names[s]->stem;
      } else if (parsed_names[s]->stem != expected_stem) {
        throw std::invalid_argument(shard_paths[s].string() + ": mixed GGUF shard stem '" + parsed_names[s]->stem +
                                    "' (expected '" + expected_stem + "')");
      }
      if (parsed_names[s]->total != expected_total) {
        throw std::invalid_argument(shard_paths[s].string() + ": GGUF shard total mismatch (got " +
                                    std::to_string(parsed_names[s]->total) + ", expected " +
                                    std::to_string(expected_total) + ")");
      }
      if (parsed_names[s]->index != s + 1) {
        throw std::invalid_argument(shard_paths[s].string() + ": GGUF shard order/index mismatch (got " +
                                    std::to_string(parsed_names[s]->index) + ", expected " + std::to_string(s + 1) +
                                    ")");
      }
    }
  }

  shards_.reserve(shard_paths.size());
  for (const auto& p : shard_paths) shards_.emplace_back(p);
  index_shards();
  validate_split_metadata();
}

void Glm5GgufSet::index_shards() {
  for (std::size_t s = 0; s < shards_.size(); ++s) {
    auto& ts = shards_[s].tensors_;
    for (std::size_t i = 0; i < ts.size(); ++i) {
      ts[i].shard_index = s;
      if (!index_.emplace(ts[i].name, std::make_pair(s, i)).second) {
        throw std::runtime_error("duplicate tensor across GGUF shards: " + ts[i].name);
      }
    }
  }
}

void Glm5GgufSet::validate_split_metadata() const {
  const std::size_t n = shards_.size();
  if (n == 1) {
    const auto sc = optional_split_int(shards_[0], "split.count");
    if (sc.has_value() && *sc != 1) {
      throw std::invalid_argument(shards_[0].path().string() + ": single GGUF shard declares split.count=" +
                                  std::to_string(*sc));
    }
    const auto sno = optional_split_int(shards_[0], "split.no");
    if (sno.has_value() && *sno != 0) {
      throw std::invalid_argument(shards_[0].path().string() + ": single GGUF shard declares split.no=" +
                                  std::to_string(*sno));
    }
    const auto stc = optional_split_int(shards_[0], "split.tensors.count");
    if (stc.has_value() && static_cast<std::uint64_t>(*stc) != shards_[0].tensors().size()) {
      throw std::invalid_argument(shards_[0].path().string() + ": split.tensors.count=" + std::to_string(*stc) +
                                  " != tensor count " + std::to_string(shards_[0].tensors().size()));
    }
    return;
  }

  const std::int64_t total_tensors = static_cast<std::int64_t>(index_.size());
  const std::int64_t declared_tensors_0 = require_split_int(shards_[0], "split.tensors.count");
  if (declared_tensors_0 != total_tensors) {
    throw std::invalid_argument(shards_[0].path().string() + ": split.tensors.count=" +
                                std::to_string(declared_tensors_0) + " != indexed tensor count " +
                                std::to_string(total_tensors));
  }
  const auto arch0 = optional_meta_str(shards_[0], "general.architecture");
  const auto name0 = optional_meta_str(shards_[0], "general.name");

  for (std::size_t s = 0; s < n; ++s) {
    const std::int64_t sc = require_split_int(shards_[s], "split.count");
    if (sc != static_cast<std::int64_t>(n)) {
      throw std::invalid_argument(shards_[s].path().string() + ": split.count=" + std::to_string(sc) +
                                  " != shard count " + std::to_string(n));
    }
    const std::int64_t sno = require_split_int(shards_[s], "split.no");
    if (sno != static_cast<std::int64_t>(s)) {
      throw std::invalid_argument(shards_[s].path().string() + ": split.no=" + std::to_string(sno) +
                                  " != expected shard index " + std::to_string(s));
    }
    if (const auto stc = optional_split_int(shards_[s], "split.tensors.count")) {
      if (*stc != total_tensors) {
        throw std::invalid_argument(shards_[s].path().string() + ": split.tensors.count=" + std::to_string(*stc) +
                                    " != shard 0 tensor count " + std::to_string(total_tensors));
      }
    }
    if (s > 0) {
      if (const auto archs = optional_meta_str(shards_[s], "general.architecture")) {
        if (arch0.has_value() && *archs != *arch0) {
          throw std::invalid_argument(shards_[s].path().string() + ": cross-shard general.architecture mismatch ('" +
                                      *archs + "' vs '" + *arch0 + "')");
        }
      }
      if (const auto names = optional_meta_str(shards_[s], "general.name")) {
        if (name0.has_value() && *names != *name0) {
          throw std::invalid_argument(shards_[s].path().string() + ": cross-shard general.name mismatch ('" + *names +
                                      "' vs '" + *name0 + "')");
        }
      }
    }
  }
}

bool Glm5GgufSet::is_mutated() const noexcept {
  for (const Glm5GgufFile& f : shards_) {
    if (f.is_mutated()) return true;
  }
  return false;
}

bool Glm5GgufSet::is_verified() const noexcept {
  if (shards_.empty()) return false;
  for (const Glm5GgufFile& f : shards_) {
    if (!f.is_verified()) return false;
  }
  return true;
}

bool Glm5GgufSet::fast_stat_unchanged() const noexcept {
  if (shards_.empty()) return false;
  for (const Glm5GgufFile& f : shards_) {
    if (!f.fast_stat_unchanged()) return false;
  }
  return true;
}

void Glm5GgufSet::ensure_no_mutated_shard() const {
  if (is_mutated()) {
    throw std::runtime_error("Glm5GgufSet invalidated after in-place shard mutation");
  }
}

namespace {

std::vector<std::size_t> allocate_shard_workers(const std::vector<Glm5GgufFile>& shards, std::uint64_t total_bytes) {
  const std::size_t budget = resolve_worker_budget(0);
  std::vector<std::size_t> per(shards.size(), 1u);
  if (shards.empty() || budget <= shards.size() || total_bytes == 0) return per;
  const std::size_t extra = budget - shards.size();
  for (std::size_t s = 0; s < shards.size(); ++s) {
    per[s] += static_cast<std::size_t>((static_cast<std::uint64_t>(extra) * shards[s].file_size()) / total_bytes);
  }
  return per;
}

bool is_rotational_fd(int fd) noexcept {
#ifdef __linux__
  if (fd < 0) return false;
  struct stat st{};
  if (::fstat(fd, &st) != 0) return false;
  const unsigned int maj = major(st.st_dev);
  const unsigned int min = minor(st.st_dev);
  const char* fmts[2] = {"/sys/dev/block/%u:%u/queue/rotational", "/sys/dev/block/%u:%u/../queue/rotational"};
  for (const char* fmt : fmts) {
    char path[96];
    std::snprintf(path, sizeof(path), fmt, maj, min);
    const int rfd = ::open(path, O_RDONLY);
    if (rfd >= 0) {
      char c = 0;
      const ssize_t n = ::read(rfd, &c, 1);
      ::close(rfd);
      if (n == 1) return c == '1';
    }
  }
#else
  (void)fd;
#endif
  return false;
}

bool should_serialize_shards(const std::vector<Glm5GgufFile>& shards) noexcept {
  if (const char* env = std::getenv("INGINE_GGUF_SERIAL_SHARDS")) {
    if (std::strcmp(env, "1") == 0) return true;
    if (std::strcmp(env, "0") == 0) return false;
  }
  // Concurrent multi-GB shard reads thrash seek latency on spinning disks; serialize there while
  // keeping full per-shard multi-threaded SHA-256 workers active.
  for (const auto& f : shards) {
    if (is_rotational_fd(f.fd())) return true;
  }
  return false;
}

template <typename Fn>
void run_shards_possibly_parallel(const std::vector<Glm5GgufFile>& shards, Fn&& fn) {
  std::uint64_t total_bytes = 0;
  for (const auto& f : shards) total_bytes += f.file_size();
  const std::size_t total_budget = resolve_worker_budget(0);
  if (shards.size() <= 1u || total_budget < 2u || total_bytes < (16ull << 20) || should_serialize_shards(shards)) {
    for (std::size_t s = 0; s < shards.size(); ++s) {
      fn(s, 0u);
    }
    return;
  }
  const auto budgets = allocate_shard_workers(shards, total_bytes);
  std::vector<std::exception_ptr> exs(shards.size());
  std::vector<std::thread> threads;
  threads.reserve(shards.size());
  for (std::size_t s = 0; s < shards.size(); ++s) {
    threads.emplace_back([&, s] {
      try {
        fn(s, budgets[s]);
      } catch (...) {
        exs[s] = std::current_exception();
      }
    });
  }
  for (auto& t : threads) {
    if (t.joinable()) t.join();
  }
  for (const auto& e : exs) {
    if (e) std::rethrow_exception(e);
  }
}

}  // namespace

std::vector<Glm5ShardDigest> Glm5GgufSet::compute_shard_digests() const {
  ensure_no_mutated_shard();
  std::vector<Glm5ShardDigest> out(shards_.size());
  run_shards_possibly_parallel(shards_, [&](std::size_t s, std::size_t budget) {
    const Glm5GgufFile& f = shards_[s];
    out[s] = Glm5ShardDigest{f.path().filename().string(), f.file_size(), f.compute_sha256_with_workers(budget)};
  });
  return out;
}

std::array<std::uint8_t, 32> Glm5GgufSet::compute_manifest_sha256() const {
  return compute_manifest_from_digests(compute_shard_digests());
}

std::array<std::uint8_t, 32> Glm5GgufSet::verify_digests(
    const std::map<std::string, std::array<std::uint8_t, 32>>& expected_by_filename) const {
  ensure_no_mutated_shard();
  if (expected_by_filename.size() != shards_.size()) {
    throw std::invalid_argument("GGUF digest manifest entry count mismatch (expected " +
                                std::to_string(expected_by_filename.size()) + ", opened " +
                                std::to_string(shards_.size()) + " shards)");
  }
  std::vector<std::array<std::uint8_t, 32>> expected_vec(shards_.size());
  std::vector<Glm5ShardDigest> digests(shards_.size());
  for (std::size_t s = 0; s < shards_.size(); ++s) {
    const Glm5GgufFile& f = shards_[s];
    const std::string fname = f.path().filename().string();
    const auto it = expected_by_filename.find(fname);
    if (it == expected_by_filename.end()) {
      throw std::invalid_argument("missing expected SHA-256 digest for GGUF shard '" + fname + "'");
    }
    expected_vec[s] = it->second;
    digests[s] = Glm5ShardDigest{fname, f.file_size(), it->second};
  }
  run_shards_possibly_parallel(shards_, [&](std::size_t s, std::size_t budget) {
    shards_[s].verify_sha256_with_workers(expected_vec[s], budget);
  });
  return compute_manifest_from_digests(digests);
}

std::array<std::uint8_t, 32> Glm5GgufSet::verify_digests_hex(
    const std::map<std::string, std::string>& expected_hex_by_filename) const {
  std::map<std::string, std::array<std::uint8_t, 32>> bin;
  for (const auto& [name, hex] : expected_hex_by_filename) {
    bin.emplace(name, sha256_from_hex(hex));
  }
  return verify_digests(bin);
}

std::array<std::uint8_t, 32> Glm5GgufSet::revalidate_verified() const {
  if (!is_verified()) {
    throw std::runtime_error("Glm5GgufSet is not in a verified state");
  }
  std::vector<std::array<std::uint8_t, 32>> expected_vec(shards_.size());
  std::vector<Glm5ShardDigest> digests(shards_.size());
  for (std::size_t s = 0; s < shards_.size(); ++s) {
    const Glm5GgufFile& f = shards_[s];
    const std::array<std::uint8_t, 32> sha = *f.verified_sha256_;
    expected_vec[s] = sha;
    digests[s] = Glm5ShardDigest{f.path().filename().string(), f.file_size(), sha};
  }
  run_shards_possibly_parallel(shards_, [&](std::size_t s, std::size_t budget) {
    shards_[s].verify_sha256_with_workers(expected_vec[s], budget);
  });
  return compute_manifest_from_digests(digests);
}

std::array<std::uint8_t, 32> Glm5GgufSet::verified_manifest_sha256() const {
  if (!is_verified()) {
    throw std::runtime_error("Glm5GgufSet is not in a verified state");
  }
  if (!fast_stat_unchanged()) {
    return revalidate_verified();
  }
  std::vector<Glm5ShardDigest> digests;
  digests.reserve(shards_.size());
  for (const Glm5GgufFile& f : shards_) {
    digests.push_back(Glm5ShardDigest{f.path().filename().string(), f.file_size(), f.verified_sha256()});
  }
  return compute_manifest_from_digests(digests);
}

Glm5GgufSet Glm5GgufSet::open_verified(
    const std::filesystem::path& path,
    const std::map<std::string, std::array<std::uint8_t, 32>>& expected_by_filename,
    std::array<std::uint8_t, 32>* out_manifest_sha256) {
  Glm5GgufSet set(path);
  const auto manifest_sha = set.verify_digests(expected_by_filename);
  if (out_manifest_sha256 != nullptr) *out_manifest_sha256 = manifest_sha;
  return set;
}

const Glm5GgufTensor* Glm5GgufSet::find_tensor(std::string_view name) const noexcept {
  const auto it = index_.find(std::string(name));
  if (it == index_.end()) return nullptr;
  return &shards_[it->second.first].tensors()[it->second.second];
}

const Glm5GgufTensor& Glm5GgufSet::at_tensor(std::string_view name) const {
  const auto* t = find_tensor(name);
  if (!t) throw std::out_of_range("GGUF tensor not found in shard set: " + std::string(name));
  return *t;
}

Glm5GgufTensorSpan Glm5GgufSet::tensor_span(std::string_view name) const {
  ensure_no_mutated_shard();
  const auto it = index_.find(std::string(name));
  if (it == index_.end()) throw std::out_of_range("GGUF tensor not found in shard set: " + std::string(name));
  const Glm5GgufFile& f = shards_[it->second.first];
  const Glm5GgufTensor& t = f.tensors()[it->second.second];
  if (t.byte_size == 0) {
    throw std::runtime_error("unknown byte size for GGUF tensor " + t.name + " (" + t.type_name + ")");
  }
  return Glm5GgufTensorSpan{
      &t,
      it->second.first,
      f.fd(),
      f.file_size(),
      f.data_start() + t.offset,
      t.byte_size,
  };
}

std::vector<std::byte> Glm5GgufSet::read_raw(std::string_view name) const {
  ensure_no_mutated_shard();
  const auto it = index_.find(std::string(name));
  if (it == index_.end()) throw std::out_of_range("GGUF tensor not found in shard set: " + std::string(name));
  return shards_[it->second.first].read_raw(name);
}

std::vector<float> Glm5GgufSet::read_f32(std::string_view name) const {
  ensure_no_mutated_shard();
  const auto it = index_.find(std::string(name));
  if (it == index_.end()) throw std::out_of_range("GGUF tensor not found in shard set: " + std::string(name));
  return shards_[it->second.first].read_f32(name);
}

void validate_glm5_gguf_tensors(const Glm5Config& cfg, const Glm5GgufSet& set) {
  cfg.validate();
  const std::uint64_t H = static_cast<std::uint64_t>(cfg.n_embd);
  const std::uint64_t V = static_cast<std::uint64_t>(cfg.vocab_size);
  const std::uint64_t hc = static_cast<std::uint64_t>(cfg.hc_mult);
  const std::uint64_t hc_mix = static_cast<std::uint64_t>(cfg.hc_mix_dim());
  const std::uint64_t n_head = static_cast<std::uint64_t>(cfg.n_head);
  const std::uint64_t dk = static_cast<std::uint64_t>(cfg.kda_head_dim);
  const std::uint64_t d_inner = static_cast<std::uint64_t>(cfg.kda_inner_dim());
  const std::uint64_t d_conv = static_cast<std::uint64_t>(cfg.ssm_d_conv);
  const std::uint64_t q_lora = static_cast<std::uint64_t>(cfg.q_lora_rank);
  const std::uint64_t kv_lora = static_cast<std::uint64_t>(cfg.kv_lora_rank);
  const std::uint64_t mla_k = static_cast<std::uint64_t>(cfg.qk_nope_head_dim);
  const std::uint64_t mla_v = static_cast<std::uint64_t>(cfg.v_head_dim);
  const std::uint64_t idx_h = static_cast<std::uint64_t>(cfg.idx_n_head);
  const std::uint64_t idx_d = static_cast<std::uint64_t>(cfg.idx_key_dim);
  const std::uint64_t kpool = static_cast<std::uint64_t>(cfg.idx_kpool);
  const std::uint64_t ne = static_cast<std::uint64_t>(cfg.n_expert);
  const std::uint64_t n_sh = static_cast<std::uint64_t>(cfg.n_expert_shared);
  const std::uint64_t n_ff = static_cast<std::uint64_t>(cfg.n_ff);

  check_tensor_dims(set, "token_embd.weight", {H, V});
  check_tensor_dims(set, "output_norm.weight", {H});
  check_tensor_dims(set, "output.weight", {H, V});

  for (int il = 0; il < cfg.n_layers; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    check_tensor_dims(set, p + "attn_norm.weight", {H});
    check_tensor_dims(set, p + "ffn_norm.weight", {H});
    check_tensor_dims(set, p + "hc_attn_fn.weight", {hc * H, hc_mix});
    check_tensor_dims(set, p + "hc_attn_base.weight", {hc_mix});
    check_tensor_dims(set, p + "hc_attn_scale.weight", {3});
    check_tensor_dims(set, p + "hc_ffn_fn.weight", {hc * H, hc_mix});
    check_tensor_dims(set, p + "hc_ffn_base.weight", {hc_mix});
    check_tensor_dims(set, p + "hc_ffn_scale.weight", {3});

    if (cfg.is_kda_layer(il)) {
      check_tensor_dims(set, p + "attn_q.weight", {H, d_inner});
      check_tensor_dims(set, p + "attn_k.weight", {H, d_inner});
      check_tensor_dims(set, p + "attn_v.weight", {H, d_inner});
      check_tensor_dims_any(set, p + "ssm_conv1d_q.weight", {{d_conv, 1, d_inner}, {d_conv, 1, d_inner, 1}});
      check_tensor_dims_any(set, p + "ssm_conv1d_k.weight", {{d_conv, 1, d_inner}, {d_conv, 1, d_inner, 1}});
      check_tensor_dims_any(set, p + "ssm_conv1d_v.weight", {{d_conv, 1, d_inner}, {d_conv, 1, d_inner, 1}});
      check_tensor_dims(set, p + "ssm_f_a.weight", {H, dk});
      check_tensor_dims(set, p + "ssm_f_b.weight", {dk, d_inner});
      check_tensor_dims(set, p + "ssm_dt.bias", {d_inner});
      check_tensor_dims(set, p + "ssm_a", {n_head});
      check_tensor_dims(set, p + "ssm_beta.weight", {H, n_head});
      check_tensor_dims(set, p + "ssm_g_a.weight", {H, dk});
      check_tensor_dims(set, p + "ssm_g_b.weight", {dk, d_inner});
      check_tensor_dims(set, p + "ssm_norm.weight", {dk});
      check_tensor_dims(set, p + "attn_output.weight", {d_inner, H});
    } else {
      check_tensor_dims(set, p + "attn_q_a_norm.weight", {q_lora});
      check_tensor_dims(set, p + "attn_kv_a_norm.weight", {kv_lora});
      check_tensor_dims(set, p + "attn_q_a.weight", {H, q_lora});
      check_tensor_dims(set, p + "attn_q_b.weight", {q_lora, n_head * mla_k});
      check_tensor_dims(set, p + "attn_kv_a_mqa.weight", {H, kv_lora});
      check_tensor_dims(set, p + "attn_k_b.weight", {mla_k, kv_lora, n_head});
      check_tensor_dims(set, p + "attn_v_b.weight", {kv_lora, mla_v, n_head});
      check_tensor_dims(set, p + "attn_output.weight", {n_head * mla_v, H});
      check_tensor_dims(set, p + "indexer.k_norm.weight", {idx_d});
      check_tensor_dims(set, p + "indexer.k_norm.bias", {idx_d});
      check_tensor_dims(set, p + "indexer.proj.weight", {H, idx_h});
      check_tensor_dims(set, p + "indexer.attn_k.weight", {H, idx_d});
      check_tensor_dims(set, p + "indexer.attn_q_b.weight", {q_lora, idx_h * idx_d});
      check_tensor_dims(set, p + "indexer_compressor_gate.weight", {H, idx_d});
      check_tensor_dims(set, p + "indexer_compressor_ape.weight", {idx_d, kpool});
    }

    if (cfg.is_dense_ffn_layer(il)) {
      check_tensor_dims(set, p + "ffn_gate.weight", {H, n_ff});
      check_tensor_dims(set, p + "ffn_up.weight", {H, n_ff});
      check_tensor_dims(set, p + "ffn_down.weight", {n_ff, H});
    } else {
      const std::uint64_t ff_exp = static_cast<std::uint64_t>(cfg.n_ff_exp_of(il));
      check_tensor_dims(set, p + "ffn_gate_inp.weight", {H, ne});
      check_tensor_dims(set, p + "exp_probs_b.bias", {ne});
      check_tensor_dims(set, p + "ffn_gate_exps.weight", {H, ff_exp, ne});
      check_tensor_dims(set, p + "ffn_up_exps.weight", {H, ff_exp, ne});
      check_tensor_dims(set, p + "ffn_down_exps.weight", {ff_exp, H, ne});
      check_tensor_dims(set, p + "ffn_gate_shexp.weight", {H, ff_exp * n_sh});
      check_tensor_dims(set, p + "ffn_up_shexp.weight", {H, ff_exp * n_sh});
      check_tensor_dims(set, p + "ffn_down_shexp.weight", {ff_exp * n_sh, H});
    }
  }
}

}  // namespace ingine::glm5
