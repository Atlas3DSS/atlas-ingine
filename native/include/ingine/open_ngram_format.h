// Open N-Gram v2 (.ong) tokenizer-portable UTF-8 binary standard and (.ongc) local compiled cache codec.
// Pure C++20 header with zero CUDA/HIP dependencies and bit-exact wire parity with ledger/open_ngram/ong_format.py.
//
// Invariants enforced fail-closed:
//   - Exact 8-byte magic ("ONG2\r\n\x1a\n" / "ONGC\r\n\x1a\n"), version 2.0, zero unknown flag bits.
//   - Header SHA-256 prefix (8 bytes) and full payload SHA-256 (32 bytes) verified before parsing sections.
//   - Strict UTF-8 validation (no surrogates, overlongs, >U+10FFFF, or embedded NUL bytes) on every string.
//   - Strict metadata JSON validation rejecting duplicate object keys and non-finite numbers.
//   - Canonical sorted order for spans, negative bans, and source provenance (deterministic serialization).
#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ingine::open_ngram {

inline constexpr std::array<std::uint8_t, 8> kOng2Magic = {'O', 'N', 'G', '2', '\r', '\n', 0x1Au, '\n'};
inline constexpr std::array<std::uint8_t, 8> kOngcMagic = {'O', 'N', 'G', 'C', '\r', '\n', 0x1Au, '\n'};
inline constexpr std::uint16_t kFormatVersionMajor = 2u;
inline constexpr std::uint16_t kFormatVersionMinor = 0u;
inline constexpr std::uint32_t kCompilerVersion = 2u;

inline constexpr std::size_t kOng2HeaderBytes = 80u;
inline constexpr std::size_t kOngcHeaderBytes = 144u;

inline constexpr std::uint32_t kOngFlagHasNegativeBans = 1u << 0u;
inline constexpr std::uint32_t kOngFlagNfcNormalized = 1u << 1u;
inline constexpr std::uint32_t kOngKnownFlagsMask = kOngFlagHasNegativeBans | kOngFlagNfcNormalized;

inline constexpr std::uint32_t kBanFlagExactSpan = 1u << 0u;
inline constexpr std::uint32_t kBanFlagContinuationPrefix = 1u << 1u;
inline constexpr std::uint32_t kBanKnownFlagsMask = kBanFlagExactSpan | kBanFlagContinuationPrefix;

namespace detail {

// Self-contained FIPS 180-4 SHA-256 (zero OpenSSL/POSIX dependencies).
class Sha256 {
 public:
  Sha256() { reset(); }

  void reset() noexcept {
    h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
          0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    buf_len_ = 0u;
    total_bits_ = 0u;
  }

  void update(const void* data, std::size_t len) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    total_bits_ += static_cast<std::uint64_t>(len) * 8u;
    while (len > 0u) {
      const std::size_t take = std::min<std::size_t>(64u - buf_len_, len);
      std::memcpy(buf_.data() + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      len -= take;
      if (buf_len_ == 64u) {
        compress(buf_.data());
        buf_len_ = 0u;
      }
    }
  }

  std::array<std::uint8_t, 32> digest() noexcept {
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56u) {
      while (buf_len_ < 64u) buf_[buf_len_++] = 0u;
      compress(buf_.data());
      buf_len_ = 0u;
    }
    while (buf_len_ < 56u) buf_[buf_len_++] = 0u;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<std::uint8_t>((total_bits_ >> (i * 8)) & 0xFFu);
    }
    compress(buf_.data());
    std::array<std::uint8_t, 32> out{};
    for (std::size_t i = 0; i < 8u; ++i) {
      out[i * 4u + 0u] = static_cast<std::uint8_t>((h_[i] >> 24u) & 0xFFu);
      out[i * 4u + 1u] = static_cast<std::uint8_t>((h_[i] >> 16u) & 0xFFu);
      out[i * 4u + 2u] = static_cast<std::uint8_t>((h_[i] >> 8u) & 0xFFu);
      out[i * 4u + 3u] = static_cast<std::uint8_t>(h_[i] & 0xFFu);
    }
    return out;
  }

 private:
  static constexpr std::array<std::uint32_t, 64> kK = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

  static constexpr std::uint32_t rotr(std::uint32_t x, std::uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
  }

  void compress(const std::uint8_t* blk) noexcept {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16u; ++i) {
      w[i] = (static_cast<std::uint32_t>(blk[i * 4u + 0u]) << 24u) |
             (static_cast<std::uint32_t>(blk[i * 4u + 1u]) << 16u) |
             (static_cast<std::uint32_t>(blk[i * 4u + 2u]) << 8u) |
             static_cast<std::uint32_t>(blk[i * 4u + 3u]);
    }
    for (std::size_t i = 16u; i < 64u; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
      const std::uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
      w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    std::uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (std::size_t i = 0; i < 64u; ++i) {
      const std::uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t t1 = h + S1 + ch + kK[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
  }

  std::array<std::uint32_t, 8> h_{};
  std::array<std::uint8_t, 64> buf_{};
  std::size_t buf_len_ = 0u;
  std::uint64_t total_bits_ = 0u;
};

inline void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
}

inline void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 16u) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 24u) & 0xFFu));
}

inline void append_i32_le(std::vector<std::uint8_t>& out, std::int32_t v) {
  append_u32_le(out, static_cast<std::uint32_t>(v));
}

inline std::uint16_t read_u16_le(std::span<const std::uint8_t> buf, std::size_t& off) {
  if (off + 2u > buf.size()) throw std::invalid_argument("ONG binary truncated reading uint16");
  const std::uint16_t v = static_cast<std::uint16_t>(buf[off]) |
                          static_cast<std::uint16_t>(static_cast<std::uint16_t>(buf[off + 1u]) << 8u);
  off += 2u;
  return v;
}

inline std::uint32_t read_u32_le(std::span<const std::uint8_t> buf, std::size_t& off) {
  if (off + 4u > buf.size()) throw std::invalid_argument("ONG binary truncated reading uint32");
  const std::uint32_t v = static_cast<std::uint32_t>(buf[off]) |
                          (static_cast<std::uint32_t>(buf[off + 1u]) << 8u) |
                          (static_cast<std::uint32_t>(buf[off + 2u]) << 16u) |
                          (static_cast<std::uint32_t>(buf[off + 3u]) << 24u);
  off += 4u;
  return v;
}

inline std::int32_t read_i32_le(std::span<const std::uint8_t> buf, std::size_t& off) {
  return static_cast<std::int32_t>(read_u32_le(buf, off));
}

// SAX guard rejecting duplicate JSON object keys at any nesting depth (FS-0161).
class StrictDuplicateKeySax : public nlohmann::json_sax<nlohmann::json> {
 public:
  bool null() override { return true; }
  bool boolean(bool) override { return true; }
  bool number_integer(number_integer_t) override { return true; }
  bool number_unsigned(number_unsigned_t) override { return true; }
  bool number_float(number_float_t v, const string_t&) override {
    if (!std::isfinite(v)) {
      error_ = "non-finite JSON float rejected";
      return false;
    }
    return true;
  }
  bool string(string_t&) override { return true; }
  bool binary(binary_t&) override { return true; }
  bool start_object(std::size_t) override {
    key_stack_.emplace_back();
    return true;
  }
  bool key(string_t& val) override {
    if (key_stack_.empty()) {
      error_ = "JSON key outside object";
      return false;
    }
    auto& seen = key_stack_.back();
    if (!seen.insert(val).second) {
      error_ = "duplicate JSON object key rejected: " + val;
      return false;
    }
    return true;
  }
  bool end_object() override {
    if (!key_stack_.empty()) key_stack_.pop_back();
    return true;
  }
  bool start_array(std::size_t) override { return true; }
  bool end_array() override { return true; }
  bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception& ex) override {
    error_ = ex.what();
    return false;
  }

  [[nodiscard]] const std::string& error() const noexcept { return error_; }

 private:
  std::vector<std::unordered_set<std::string>> key_stack_;
  std::string error_;
};

}  // namespace detail

inline std::array<std::uint8_t, 32> sha256_bytes(const void* data, std::size_t len) noexcept {
  detail::Sha256 ctx;
  ctx.update(data, len);
  return ctx.digest();
}

inline std::array<std::uint8_t, 32> sha256_bytes(std::string_view s) noexcept {
  return sha256_bytes(s.data(), s.size());
}

inline std::string bytes_to_hex(std::span<const std::uint8_t> bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2u);
  for (std::uint8_t b : bytes) {
    out.push_back(kHex[(b >> 4u) & 0x0Fu]);
    out.push_back(kHex[b & 0x0Fu]);
  }
  return out;
}

inline std::array<std::uint8_t, 32> hex_to_sha256(std::string_view hex) {
  if (hex.size() != 64u) {
    throw std::invalid_argument("expected 64 lowercase hex chars for SHA-256");
  }
  auto nib = [](char c) -> std::uint8_t {
    if (c >= '0' && c <= '9') return static_cast<std::uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<std::uint8_t>(10 + (c - 'a'));
    throw std::invalid_argument("invalid lowercase hex character in SHA-256");
  };
  std::array<std::uint8_t, 32> out{};
  for (std::size_t i = 0; i < 32u; ++i) {
    out[i] = static_cast<std::uint8_t>((nib(hex[i * 2u]) << 4u) | nib(hex[i * 2u + 1u]));
  }
  return out;
}

inline std::string sha256_hex(const void* data, std::size_t len) {
  const auto d = sha256_bytes(data, len);
  return bytes_to_hex(d);
}

inline std::string sha256_hex(std::string_view s) {
  return sha256_hex(s.data(), s.size());
}

inline void assert_safe_regular_file(const std::filesystem::path& p, std::string_view label) {
#if !defined(_WIN32)
  struct stat st {};
  if (::lstat(p.c_str(), &st) != 0) {
    throw std::runtime_error(std::string(label) + ": lstat failed on " + p.string());
  }
  if (!S_ISREG(st.st_mode)) {
    throw std::invalid_argument(std::string(label) + ": non-regular file or symlink rejected: " + p.string());
  }
  if (st.st_nlink != 1) {
    throw std::invalid_argument(std::string(label) + ": hard-linked file (st_nlink != 1) rejected: " + p.string());
  }
#else
  if (!std::filesystem::is_regular_file(p) || std::filesystem::is_symlink(p)) {
    throw std::invalid_argument(std::string(label) + ": non-regular file or symlink rejected: " + p.string());
  }
#endif
}

inline std::uint32_t get_strict_u32(const nlohmann::json& obj, const char* key) {
  const auto& v = obj.at(key);
  if (v.is_boolean() || (!v.is_number_integer() && !v.is_number_unsigned())) {
    throw std::invalid_argument(std::string("ONG2 metadata field must be a strict integer: ") + key);
  }
  if (v.is_number_unsigned()) {
    const auto u = v.get<std::uint64_t>();
    if (u > 0xFFFFFFFFULL) {
      throw std::invalid_argument(std::string("ONG2 metadata integer out of u32 range: ") + key);
    }
    return static_cast<std::uint32_t>(u);
  }
  const auto s = v.get<std::int64_t>();
  if (s < 0 || s > 0xFFFFFFFFLL) {
    throw std::invalid_argument(std::string("ONG2 metadata integer out of u32 range: ") + key);
  }
  return static_cast<std::uint32_t>(s);
}

inline std::string sha256_file_hex(const std::filesystem::path& path) {
  assert_safe_regular_file(path, "sha256_file_hex");
#if !defined(_WIN32)
  const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
  if (fd < 0) {
    throw std::invalid_argument("sha256_file_hex: refused to open unsafe or missing path: " + path.string());
  }
  struct FdGuard {
    int fd;
    ~FdGuard() {
      if (fd >= 0) ::close(fd);
    }
  } guard{fd};
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    throw std::runtime_error("sha256_file_hex: fstat failed on " + path.string());
  }
  if (!S_ISREG(st.st_mode)) {
    throw std::invalid_argument("sha256_file_hex: non-regular file rejected by fstat: " + path.string());
  }
  if (st.st_nlink != 1) {
    throw std::invalid_argument("sha256_file_hex: hard-linked file (st_nlink != 1) rejected: " + path.string());
  }
  detail::Sha256 ctx;
  std::array<char, 65536> buf{};
  while (true) {
    const ssize_t got = ::read(fd, buf.data(), buf.size());
    if (got > 0) {
      ctx.update(buf.data(), static_cast<std::size_t>(got));
    } else if (got == 0) {
      break;
    } else {
      throw std::runtime_error("I/O error reading file for SHA-256: " + path.string());
    }
  }
  const auto d = ctx.digest();
  return bytes_to_hex(d);
#else
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open file for SHA-256: " + path.string());
  detail::Sha256 ctx;
  std::array<char, 65536> buf{};
  while (in.good()) {
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) ctx.update(buf.data(), static_cast<std::size_t>(got));
  }
  if (!in.eof()) throw std::runtime_error("I/O error reading file for SHA-256: " + path.string());
  const auto d = ctx.digest();
  return bytes_to_hex(d);
#endif
}

// Strict UTF-8 validation rejecting overlong encodings, UTF-16 surrogates, >U+10FFFF, and embedded NUL bytes.
inline bool is_valid_utf8_no_nul(std::string_view s) noexcept {
  const std::size_t n = s.size();
  std::size_t i = 0u;
  while (i < n) {
    const auto b0 = static_cast<std::uint8_t>(s[i]);
    if (b0 == 0x00u) return false;
    if (b0 < 0x80u) {
      ++i;
      continue;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
      if (i + 1u >= n) return false;
      const auto b1 = static_cast<std::uint8_t>(s[i + 1u]);
      if ((b1 & 0xC0u) != 0x80u) return false;
      i += 2u;
    } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
      if (i + 2u >= n) return false;
      const auto b1 = static_cast<std::uint8_t>(s[i + 1u]);
      const auto b2 = static_cast<std::uint8_t>(s[i + 2u]);
      if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
      if (b0 == 0xE0u && b1 < 0xA0u) return false;  // overlong
      if (b0 == 0xEDu && b1 >= 0xA0u) return false;  // UTF-16 surrogate U+D800..U+DFFF
      i += 3u;
    } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
      if (i + 3u >= n) return false;
      const auto b1 = static_cast<std::uint8_t>(s[i + 1u]);
      const auto b2 = static_cast<std::uint8_t>(s[i + 2u]);
      const auto b3 = static_cast<std::uint8_t>(s[i + 3u]);
      if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
      if (b0 == 0xF0u && b1 < 0x90u) return false;  // overlong
      if (b0 == 0xF4u && b1 > 0x8Fu) return false;  // > U+10FFFF
      i += 4u;
    } else {
      return false;
    }
  }
  return true;
}

inline nlohmann::json parse_strict_json_object(std::string_view raw) {
  if (!is_valid_utf8_no_nul(raw)) {
    throw std::invalid_argument("metadata JSON contains invalid UTF-8 or NUL byte");
  }
  detail::StrictDuplicateKeySax sax;
  if (!nlohmann::json::sax_parse(raw.begin(), raw.end(), &sax)) {
    throw std::invalid_argument("strict JSON parse failed: " + sax.error());
  }
  nlohmann::json j = nlohmann::json::parse(raw.begin(), raw.end());
  if (!j.is_object()) {
    throw std::invalid_argument("metadata JSON root must be an object");
  }
  return j;
}

struct OpenNgramSourceProvenance {
  std::string source_id;
  std::string sha256;
  std::string license;

  bool operator==(const OpenNgramSourceProvenance&) const = default;
};

struct OpenNgramSpan {
  std::string span_id;
  std::string domain_tag;
  std::uint32_t weight_milli = 1000u;  // 1000 == weight 1.0 (exact integer, zero float drift)
  std::string utf8;
  std::array<std::uint8_t, 32> span_sha256{};

  bool operator==(const OpenNgramSpan&) const = default;
};

struct OpenNgramBan {
  std::string ban_id;
  std::string reason;
  std::uint32_t flags = kBanFlagExactSpan | kBanFlagContinuationPrefix;
  std::string utf8;
  std::array<std::uint8_t, 32> ban_sha256{};

  bool operator==(const OpenNgramBan&) const = default;
};

struct OpenNgramMetadata {
  std::string pack_id;
  std::string domain;
  std::string created_utc;
  std::string license;
  std::uint32_t min_n = 3u;
  std::uint32_t max_n = 6u;
  std::vector<std::string> bpe_boundary_prefixes = {"", " ", "\n", ".", "(", "\""};
  std::vector<OpenNgramSourceProvenance> source_provenance;

  bool operator==(const OpenNgramMetadata&) const = default;
};

struct OpenNgramPack {
  std::uint16_t version_major = kFormatVersionMajor;
  std::uint16_t version_minor = kFormatVersionMinor;
  std::uint32_t flags = 0u;
  OpenNgramMetadata metadata;
  std::vector<OpenNgramSpan> spans;
  std::vector<OpenNgramBan> bans;

  bool operator==(const OpenNgramPack&) const = default;
};

inline void validate_and_canonicalize_pack(OpenNgramPack& pack) {
  if (pack.version_major != kFormatVersionMajor || pack.version_minor != kFormatVersionMinor) {
    throw std::invalid_argument("unsupported ONG2 format version");
  }
  if ((pack.flags & ~kOngKnownFlagsMask) != 0u) {
    throw std::invalid_argument("unknown ONG2 header flags");
  }
  if (pack.metadata.pack_id.empty() || !is_valid_utf8_no_nul(pack.metadata.pack_id)) {
    throw std::invalid_argument("invalid pack_id");
  }
  if (pack.metadata.domain.empty() || !is_valid_utf8_no_nul(pack.metadata.domain)) {
    throw std::invalid_argument("invalid domain");
  }
  if (pack.metadata.created_utc.empty() || !is_valid_utf8_no_nul(pack.metadata.created_utc)) {
    throw std::invalid_argument("invalid created_utc");
  }
  if (pack.metadata.license.empty() || !is_valid_utf8_no_nul(pack.metadata.license)) {
    throw std::invalid_argument("invalid license");
  }
  if (pack.metadata.min_n < 1u || pack.metadata.max_n < pack.metadata.min_n || pack.metadata.max_n > 8u) {
    throw std::invalid_argument("invalid min_n/max_n bounds in ONG2 metadata");
  }
  if (pack.metadata.bpe_boundary_prefixes.empty()) {
    throw std::invalid_argument("bpe_boundary_prefixes must be non-empty");
  }
  {
    std::unordered_set<std::string> seen_pfx;
    std::vector<std::string> dedup;
    for (const auto& pfx : pack.metadata.bpe_boundary_prefixes) {
      if (!is_valid_utf8_no_nul(pfx)) {
        throw std::invalid_argument("invalid UTF-8 in bpe_boundary_prefixes");
      }
      if (seen_pfx.insert(pfx).second) dedup.push_back(pfx);
    }
    pack.metadata.bpe_boundary_prefixes = std::move(dedup);
  }
  for (const auto& sp : pack.metadata.source_provenance) {
    if (sp.source_id.empty() || !is_valid_utf8_no_nul(sp.source_id)) {
      throw std::invalid_argument("invalid source_provenance.source_id");
    }
    (void)hex_to_sha256(sp.sha256);
    if (sp.license.empty() || !is_valid_utf8_no_nul(sp.license)) {
      throw std::invalid_argument("invalid source_provenance.license");
    }
  }
  std::sort(pack.metadata.source_provenance.begin(), pack.metadata.source_provenance.end(),
            [](const OpenNgramSourceProvenance& a, const OpenNgramSourceProvenance& b) {
              if (a.source_id != b.source_id) return a.source_id < b.source_id;
              return a.sha256 < b.sha256;
            });

  if (pack.spans.empty()) {
    throw std::invalid_argument("ONG2 pack must contain at least one canonical UTF-8 span");
  }
  for (auto& s : pack.spans) {
    if (s.span_id.empty() || s.span_id.size() > 65535u || !is_valid_utf8_no_nul(s.span_id)) {
      throw std::invalid_argument("invalid span_id");
    }
    if (s.domain_tag.size() > 65535u || !is_valid_utf8_no_nul(s.domain_tag)) {
      throw std::invalid_argument("invalid domain_tag");
    }
    if (s.weight_milli == 0u) {
      throw std::invalid_argument("span weight_milli must be positive");
    }
    if (s.utf8.empty() || !is_valid_utf8_no_nul(s.utf8)) {
      throw std::invalid_argument("span utf8 must be non-empty valid UTF-8 without NUL");
    }
    s.span_sha256 = sha256_bytes(s.utf8);
  }
  std::sort(pack.spans.begin(), pack.spans.end(), [](const OpenNgramSpan& a, const OpenNgramSpan& b) {
    if (a.span_id != b.span_id) return a.span_id < b.span_id;
    return a.span_sha256 < b.span_sha256;
  });
  for (std::size_t i = 1u; i < pack.spans.size(); ++i) {
    if (pack.spans[i].span_id == pack.spans[i - 1u].span_id) {
      throw std::invalid_argument("duplicate span_id in ONG2 pack: " + pack.spans[i].span_id);
    }
  }

  for (auto& b : pack.bans) {
    if (b.ban_id.empty() || b.ban_id.size() > 65535u || !is_valid_utf8_no_nul(b.ban_id)) {
      throw std::invalid_argument("invalid ban_id");
    }
    if (b.reason.size() > 65535u || !is_valid_utf8_no_nul(b.reason)) {
      throw std::invalid_argument("invalid ban reason");
    }
    if (b.flags == 0u || (b.flags & ~kBanKnownFlagsMask) != 0u) {
      throw std::invalid_argument("invalid ban flags");
    }
    if (b.utf8.empty() || !is_valid_utf8_no_nul(b.utf8)) {
      throw std::invalid_argument("ban utf8 must be non-empty valid UTF-8 without NUL");
    }
    b.ban_sha256 = sha256_bytes(b.utf8);
  }
  std::sort(pack.bans.begin(), pack.bans.end(), [](const OpenNgramBan& a, const OpenNgramBan& b) {
    if (a.ban_id != b.ban_id) return a.ban_id < b.ban_id;
    return a.ban_sha256 < b.ban_sha256;
  });
  for (std::size_t i = 1u; i < pack.bans.size(); ++i) {
    if (pack.bans[i].ban_id == pack.bans[i - 1u].ban_id) {
      throw std::invalid_argument("duplicate ban_id in ONG2 pack: " + pack.bans[i].ban_id);
    }
  }

  if (!pack.bans.empty()) {
    pack.flags |= kOngFlagHasNegativeBans;
  } else {
    pack.flags &= ~kOngFlagHasNegativeBans;
  }
}

inline std::vector<std::uint8_t> serialize_ong2(OpenNgramPack pack) {
  validate_and_canonicalize_pack(pack);

  nlohmann::json prov_arr = nlohmann::json::array();
  for (const auto& sp : pack.metadata.source_provenance) {
    prov_arr.push_back({{"license", sp.license}, {"sha256", sp.sha256}, {"source_id", sp.source_id}});
  }
  nlohmann::json meta_j = {
      {"bpe_boundary_prefixes", pack.metadata.bpe_boundary_prefixes},
      {"created_utc", pack.metadata.created_utc},
      {"domain", pack.metadata.domain},
      {"license", pack.metadata.license},
      {"max_n", pack.metadata.max_n},
      {"min_n", pack.metadata.min_n},
      {"pack_id", pack.metadata.pack_id},
      {"source_provenance", prov_arr},
  };
  const std::string meta_str = meta_j.dump(-1, ' ', false);

  std::vector<std::uint8_t> spans_bytes;
  for (const auto& s : pack.spans) {
    detail::append_u16_le(spans_bytes, static_cast<std::uint16_t>(s.span_id.size()));
    detail::append_u16_le(spans_bytes, static_cast<std::uint16_t>(s.domain_tag.size()));
    detail::append_u32_le(spans_bytes, s.weight_milli);
    detail::append_u32_le(spans_bytes, static_cast<std::uint32_t>(s.utf8.size()));
    spans_bytes.insert(spans_bytes.end(), s.span_sha256.begin(), s.span_sha256.end());
    spans_bytes.insert(spans_bytes.end(), s.span_id.begin(), s.span_id.end());
    spans_bytes.insert(spans_bytes.end(), s.domain_tag.begin(), s.domain_tag.end());
    spans_bytes.insert(spans_bytes.end(), s.utf8.begin(), s.utf8.end());
  }

  std::vector<std::uint8_t> bans_bytes;
  for (const auto& b : pack.bans) {
    detail::append_u16_le(bans_bytes, static_cast<std::uint16_t>(b.ban_id.size()));
    detail::append_u16_le(bans_bytes, static_cast<std::uint16_t>(b.reason.size()));
    detail::append_u32_le(bans_bytes, b.flags);
    detail::append_u32_le(bans_bytes, static_cast<std::uint32_t>(b.utf8.size()));
    bans_bytes.insert(bans_bytes.end(), b.ban_sha256.begin(), b.ban_sha256.end());
    bans_bytes.insert(bans_bytes.end(), b.ban_id.begin(), b.ban_id.end());
    bans_bytes.insert(bans_bytes.end(), b.reason.begin(), b.reason.end());
    bans_bytes.insert(bans_bytes.end(), b.utf8.begin(), b.utf8.end());
  }

  detail::Sha256 payload_hasher;
  payload_hasher.update(meta_str.data(), meta_str.size());
  payload_hasher.update(spans_bytes.data(), spans_bytes.size());
  payload_hasher.update(bans_bytes.data(), bans_bytes.size());
  const auto payload_sha = payload_hasher.digest();

  std::vector<std::uint8_t> out;
  out.reserve(kOng2HeaderBytes + meta_str.size() + spans_bytes.size() + bans_bytes.size());
  out.insert(out.end(), kOng2Magic.begin(), kOng2Magic.end());
  detail::append_u16_le(out, pack.version_major);
  detail::append_u16_le(out, pack.version_minor);
  detail::append_u32_le(out, pack.flags);
  detail::append_u32_le(out, static_cast<std::uint32_t>(pack.spans.size()));
  detail::append_u32_le(out, static_cast<std::uint32_t>(pack.bans.size()));
  detail::append_u32_le(out, static_cast<std::uint32_t>(meta_str.size()));
  detail::append_u32_le(out, static_cast<std::uint32_t>(spans_bytes.size()));
  detail::append_u32_le(out, static_cast<std::uint32_t>(bans_bytes.size()));
  detail::append_u32_le(out, 0u);  // reserved
  out.insert(out.end(), payload_sha.begin(), payload_sha.end());
  const auto hdr_sha = sha256_bytes(out.data(), 72u);
  out.insert(out.end(), hdr_sha.begin(), hdr_sha.begin() + 8);

  out.insert(out.end(), meta_str.begin(), meta_str.end());
  out.insert(out.end(), spans_bytes.begin(), spans_bytes.end());
  out.insert(out.end(), bans_bytes.begin(), bans_bytes.end());
  return out;
}

inline OpenNgramPack parse_ong2(std::span<const std::uint8_t> buf) {
  if (buf.size() < kOng2HeaderBytes) {
    throw std::invalid_argument("ONG2 buffer smaller than 80-byte header");
  }
  if (!std::equal(kOng2Magic.begin(), kOng2Magic.end(), buf.begin())) {
    throw std::invalid_argument("ONG2 bad magic bytes");
  }
  const auto exp_hdr_sha = sha256_bytes(buf.data(), 72u);
  if (!std::equal(exp_hdr_sha.begin(), exp_hdr_sha.begin() + 8, buf.begin() + 72)) {
    throw std::invalid_argument("ONG2 header SHA-256 checksum mismatch");
  }

  std::size_t off = 8u;
  OpenNgramPack pack;
  pack.version_major = detail::read_u16_le(buf, off);
  pack.version_minor = detail::read_u16_le(buf, off);
  pack.flags = detail::read_u32_le(buf, off);
  const std::uint32_t span_count = detail::read_u32_le(buf, off);
  const std::uint32_t ban_count = detail::read_u32_le(buf, off);
  const std::uint32_t meta_len = detail::read_u32_le(buf, off);
  const std::uint32_t spans_len = detail::read_u32_le(buf, off);
  const std::uint32_t bans_len = detail::read_u32_le(buf, off);
  const std::uint32_t reserved = detail::read_u32_le(buf, off);
  if (pack.version_major != kFormatVersionMajor || pack.version_minor != kFormatVersionMinor) {
    throw std::invalid_argument("ONG2 unsupported format version");
  }
  if ((pack.flags & ~kOngKnownFlagsMask) != 0u || reserved != 0u) {
    throw std::invalid_argument("ONG2 unknown flags or non-zero reserved field");
  }
  const std::size_t expected_total =
      kOng2HeaderBytes + static_cast<std::size_t>(meta_len) + static_cast<std::size_t>(spans_len) +
      static_cast<std::size_t>(bans_len);
  if (buf.size() != expected_total) {
    throw std::invalid_argument("ONG2 exact length mismatch (truncated or trailing bytes)");
  }

  const auto actual_payload_sha = sha256_bytes(buf.data() + kOng2HeaderBytes, buf.size() - kOng2HeaderBytes);
  if (!std::equal(actual_payload_sha.begin(), actual_payload_sha.end(), buf.begin() + 40)) {
    throw std::invalid_argument("ONG2 payload SHA-256 checksum mismatch");
  }

  const std::string_view meta_sv(reinterpret_cast<const char*>(buf.data() + kOng2HeaderBytes), meta_len);
  const nlohmann::json mj = parse_strict_json_object(meta_sv);
  pack.metadata.pack_id = mj.at("pack_id").get<std::string>();
  pack.metadata.domain = mj.at("domain").get<std::string>();
  pack.metadata.created_utc = mj.at("created_utc").get<std::string>();
  pack.metadata.license = mj.at("license").get<std::string>();
  pack.metadata.min_n = get_strict_u32(mj, "min_n");
  pack.metadata.max_n = get_strict_u32(mj, "max_n");
  pack.metadata.bpe_boundary_prefixes = mj.at("bpe_boundary_prefixes").get<std::vector<std::string>>();
  pack.metadata.source_provenance.clear();
  for (const auto& item : mj.at("source_provenance")) {
    pack.metadata.source_provenance.push_back(OpenNgramSourceProvenance{
        item.at("source_id").get<std::string>(),
        item.at("sha256").get<std::string>(),
        item.at("license").get<std::string>(),
    });
  }

  const auto spans_span = buf.subspan(kOng2HeaderBytes + meta_len, spans_len);
  // B1 OOM defense: every span wire record requires at least 44 header+sha256 bytes before variable fields.
  if (static_cast<std::size_t>(span_count) > spans_span.size() / 44u) {
    throw std::invalid_argument("ONG2 span_count exceeds maximum possible records in spans section");
  }
  std::size_t soff = 0u;
  pack.spans.reserve(span_count);
  for (std::uint32_t i = 0u; i < span_count; ++i) {
    OpenNgramSpan s;
    const std::uint16_t id_len = detail::read_u16_le(spans_span, soff);
    const std::uint16_t dom_len = detail::read_u16_le(spans_span, soff);
    s.weight_milli = detail::read_u32_le(spans_span, soff);
    const std::uint32_t utf8_len = detail::read_u32_le(spans_span, soff);
    if (soff + 32u + id_len + dom_len + utf8_len > spans_span.size()) {
      throw std::invalid_argument("ONG2 span record exceeds spans section");
    }
    std::memcpy(s.span_sha256.data(), spans_span.data() + soff, 32u);
    soff += 32u;
    s.span_id.assign(reinterpret_cast<const char*>(spans_span.data() + soff), id_len);
    soff += id_len;
    s.domain_tag.assign(reinterpret_cast<const char*>(spans_span.data() + soff), dom_len);
    soff += dom_len;
    s.utf8.assign(reinterpret_cast<const char*>(spans_span.data() + soff), utf8_len);
    soff += utf8_len;
    if (s.span_sha256 != sha256_bytes(s.utf8)) {
      throw std::invalid_argument("ONG2 span SHA-256 mismatch for span_id=" + s.span_id);
    }
    if (i > 0u) {
      const auto& prev = pack.spans.back();
      if (!(prev.span_id < s.span_id || (prev.span_id == s.span_id && prev.span_sha256 < s.span_sha256))) {
        throw std::invalid_argument("ONG2 spans section not in strict canonical sorted order");
      }
    }
    pack.spans.push_back(std::move(s));
  }
  if (soff != spans_span.size()) {
    throw std::invalid_argument("ONG2 trailing unread bytes in spans section");
  }

  const auto bans_span = buf.subspan(kOng2HeaderBytes + meta_len + spans_len, bans_len);
  // B1 OOM defense: every ban wire record requires at least 44 header+sha256 bytes before variable fields.
  if (static_cast<std::size_t>(ban_count) > bans_span.size() / 44u) {
    throw std::invalid_argument("ONG2 ban_count exceeds maximum possible records in bans section");
  }
  std::size_t boff = 0u;
  pack.bans.reserve(ban_count);
  for (std::uint32_t i = 0u; i < ban_count; ++i) {
    OpenNgramBan b;
    const std::uint16_t id_len = detail::read_u16_le(bans_span, boff);
    const std::uint16_t reason_len = detail::read_u16_le(bans_span, boff);
    b.flags = detail::read_u32_le(bans_span, boff);
    const std::uint32_t utf8_len = detail::read_u32_le(bans_span, boff);
    if (boff + 32u + id_len + reason_len + utf8_len > bans_span.size()) {
      throw std::invalid_argument("ONG2 ban record exceeds bans section");
    }
    std::memcpy(b.ban_sha256.data(), bans_span.data() + boff, 32u);
    boff += 32u;
    b.ban_id.assign(reinterpret_cast<const char*>(bans_span.data() + boff), id_len);
    boff += id_len;
    b.reason.assign(reinterpret_cast<const char*>(bans_span.data() + boff), reason_len);
    boff += reason_len;
    b.utf8.assign(reinterpret_cast<const char*>(bans_span.data() + boff), utf8_len);
    boff += utf8_len;
    if (b.ban_sha256 != sha256_bytes(b.utf8)) {
      throw std::invalid_argument("ONG2 ban SHA-256 mismatch for ban_id=" + b.ban_id);
    }
    if (i > 0u) {
      const auto& prev = pack.bans.back();
      if (!(prev.ban_id < b.ban_id || (prev.ban_id == b.ban_id && prev.ban_sha256 < b.ban_sha256))) {
        throw std::invalid_argument("ONG2 bans section not in strict canonical sorted order");
      }
    }
    pack.bans.push_back(std::move(b));
  }
  if (boff != bans_span.size()) {
    throw std::invalid_argument("ONG2 trailing unread bytes in bans section");
  }

  const bool has_bans_flag = (pack.flags & kOngFlagHasNegativeBans) != 0u;
  if (has_bans_flag != !pack.bans.empty()) {
    throw std::invalid_argument("ONG2 HAS_NEGATIVE_BANS flag disagrees with ban_count");
  }
  validate_and_canonicalize_pack(pack);
  return pack;
}

// Local compiled tokenizer-specific cache format (.ongc).
struct CompiledCacheBlob {
  std::string pack_sha256;
  std::string tokenizer_sha256;
  std::uint32_t compiler_version = kCompilerVersion;
  std::uint32_t min_n = 3u;
  std::uint32_t max_n = 6u;
  std::uint32_t variant_count = 0u;
  std::vector<std::int32_t> ring_tokens;
  std::vector<std::vector<std::int32_t>> ban_token_seqs;
};

inline std::vector<std::uint8_t> serialize_ongc(const CompiledCacheBlob& blob) {
  const auto pack_sha = hex_to_sha256(blob.pack_sha256);
  const auto tok_sha = hex_to_sha256(blob.tokenizer_sha256);

  std::vector<std::uint8_t> payload;
  payload.reserve(blob.ring_tokens.size() * 4u + blob.ban_token_seqs.size() * 16u);
  for (std::int32_t t : blob.ring_tokens) detail::append_i32_le(payload, t);
  for (const auto& seq : blob.ban_token_seqs) {
    detail::append_u32_le(payload, static_cast<std::uint32_t>(seq.size()));
    for (std::int32_t t : seq) detail::append_i32_le(payload, t);
  }
  const auto payload_sha = sha256_bytes(payload.data(), payload.size());

  std::vector<std::uint8_t> out;
  out.reserve(kOngcHeaderBytes + payload.size());
  out.insert(out.end(), kOngcMagic.begin(), kOngcMagic.end());
  detail::append_u16_le(out, kFormatVersionMajor);
  detail::append_u16_le(out, kFormatVersionMinor);
  detail::append_u32_le(out, blob.compiler_version);
  detail::append_u32_le(out, blob.min_n);
  detail::append_u32_le(out, blob.max_n);
  detail::append_u32_le(out, blob.variant_count);
  detail::append_u32_le(out, static_cast<std::uint32_t>(blob.ring_tokens.size()));
  detail::append_u32_le(out, static_cast<std::uint32_t>(blob.ban_token_seqs.size()));
  detail::append_u32_le(out, 0u);  // reserved
  out.insert(out.end(), pack_sha.begin(), pack_sha.end());
  out.insert(out.end(), tok_sha.begin(), tok_sha.end());
  out.insert(out.end(), payload_sha.begin(), payload_sha.end());
  const auto hdr_sha = sha256_bytes(out.data(), 136u);
  out.insert(out.end(), hdr_sha.begin(), hdr_sha.begin() + 8);
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

inline CompiledCacheBlob parse_ongc(std::span<const std::uint8_t> buf, std::string_view expected_pack_sha256,
                                    std::string_view expected_tokenizer_sha256, std::uint32_t expected_min_n,
                                    std::uint32_t expected_max_n) {
  if (buf.size() < kOngcHeaderBytes) {
    throw std::invalid_argument("ONGC buffer smaller than 144-byte header");
  }
  if (!std::equal(kOngcMagic.begin(), kOngcMagic.end(), buf.begin())) {
    throw std::invalid_argument("ONGC bad magic bytes");
  }
  const auto exp_hdr_sha = sha256_bytes(buf.data(), 136u);
  if (!std::equal(exp_hdr_sha.begin(), exp_hdr_sha.begin() + 8, buf.begin() + 136)) {
    throw std::invalid_argument("ONGC header SHA-256 mismatch");
  }
  std::size_t off = 8u;
  const std::uint16_t vmaj = detail::read_u16_le(buf, off);
  const std::uint16_t vmin = detail::read_u16_le(buf, off);
  const std::uint32_t cver = detail::read_u32_le(buf, off);
  const std::uint32_t min_n = detail::read_u32_le(buf, off);
  const std::uint32_t max_n = detail::read_u32_le(buf, off);
  const std::uint32_t var_cnt = detail::read_u32_le(buf, off);
  const std::uint32_t tok_cnt = detail::read_u32_le(buf, off);
  const std::uint32_t ban_cnt = detail::read_u32_le(buf, off);
  const std::uint32_t reserved = detail::read_u32_le(buf, off);
  if (vmaj != kFormatVersionMajor || vmin != kFormatVersionMinor || cver != kCompilerVersion || reserved != 0u) {
    throw std::invalid_argument("ONGC version or reserved mismatch");
  }
  if (min_n != expected_min_n || max_n != expected_max_n) {
    throw std::invalid_argument("ONGC n-gram bounds mismatch");
  }
  const std::string pack_sha = bytes_to_hex(buf.subspan(40u, 32u));
  const std::string tok_sha = bytes_to_hex(buf.subspan(72u, 32u));
  if (pack_sha != expected_pack_sha256) {
    throw std::invalid_argument("ONGC pack_sha256 mismatch");
  }
  if (tok_sha != expected_tokenizer_sha256) {
    throw std::invalid_argument("ONGC tokenizer_sha256 mismatch");
  }
  const auto actual_payload_sha = sha256_bytes(buf.data() + kOngcHeaderBytes, buf.size() - kOngcHeaderBytes);
  if (!std::equal(actual_payload_sha.begin(), actual_payload_sha.end(), buf.begin() + 104)) {
    throw std::invalid_argument("ONGC payload SHA-256 mismatch");
  }

  CompiledCacheBlob blob;
  blob.pack_sha256 = pack_sha;
  blob.tokenizer_sha256 = tok_sha;
  blob.compiler_version = cver;
  blob.min_n = min_n;
  blob.max_n = max_n;
  blob.variant_count = var_cnt;

  std::size_t poff = kOngcHeaderBytes;
  // B1 OOM defense: division-based bounds check avoids overflow before resize/reserve.
  if (static_cast<std::size_t>(tok_cnt) > (buf.size() - poff) / 4u) {
    throw std::invalid_argument("ONGC ring_tokens truncated");
  }
  blob.ring_tokens.resize(tok_cnt);
  for (std::uint32_t i = 0u; i < tok_cnt; ++i) {
    blob.ring_tokens[i] = detail::read_i32_le(buf, poff);
  }
  if (static_cast<std::size_t>(ban_cnt) > (buf.size() - poff) / 4u) {
    throw std::invalid_argument("ONGC ban_cnt exceeds maximum possible records in payload");
  }
  blob.ban_token_seqs.reserve(ban_cnt);
  for (std::uint32_t i = 0u; i < ban_cnt; ++i) {
    const std::uint32_t slen = detail::read_u32_le(buf, poff);
    if (static_cast<std::size_t>(slen) > (buf.size() - poff) / 4u) {
      throw std::invalid_argument("ONGC ban sequence truncated");
    }
    std::vector<std::int32_t> seq(slen);
    for (std::uint32_t j = 0u; j < slen; ++j) seq[j] = detail::read_i32_le(buf, poff);
    blob.ban_token_seqs.push_back(std::move(seq));
  }
  if (poff != buf.size()) {
    throw std::invalid_argument("ONGC trailing unread bytes");
  }
  return blob;
}

}  // namespace ingine::open_ngram
