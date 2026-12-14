#include "model/deepseek/safetensors_reader.h"

#include "engine/log.h"
#include "model/deepseek/ggml_tables.h"
#include "model/deepseek/scalar_ops.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace ingine::model::deepseek {
namespace fs = std::filesystem;

namespace {

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

uint64_t load_u64_le(const uint8_t* p) noexcept {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= (static_cast<uint64_t>(p[i]) << (8 * i));
  return v;
}

void write_u64_le(uint8_t* p, uint64_t v) noexcept {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFU);
}

// Deterministic 64-bit Miller-Rabin primality test (exact for all 64-bit unsigned integers).
#if !defined(__SIZEOF_INT128__)
struct PortableU128 {
  uint64_t hi = 0;
  uint64_t lo = 0;
  constexpr PortableU128() noexcept = default;
  constexpr PortableU128(uint64_t v) noexcept : hi(0), lo(v) {}
  constexpr PortableU128(uint64_t h, uint64_t l) noexcept : hi(h), lo(l) {}
  static constexpr PortableU128 mul64(uint64_t a, uint64_t b) noexcept {
    const uint64_t a0 = a & 0xffffffffull, a1 = a >> 32;
    const uint64_t b0 = b & 0xffffffffull, b1 = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    const uint64_t lo_v = (p00 & 0xffffffffull) | (mid << 32);
    const uint64_t hi_v = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return PortableU128(hi_v, lo_v);
  }
  constexpr PortableU128 operator+(const PortableU128& o) const noexcept {
    const uint64_t l = lo + o.lo;
    return PortableU128(hi + o.hi + (l < lo ? 1ull : 0ull), l);
  }
  constexpr PortableU128& operator+=(const PortableU128& o) noexcept { *this = *this + o; return *this; }
  constexpr PortableU128 operator|(const PortableU128& o) const noexcept { return PortableU128(hi | o.hi, lo | o.lo); }
  constexpr PortableU128 operator<<(unsigned s) const noexcept {
    if (s == 0) return *this;
    if (s >= 128) return PortableU128(0, 0);
    if (s >= 64) return PortableU128(lo << (s - 64), 0);
    return PortableU128((hi << s) | (lo >> (64 - s)), lo << s);
  }
  constexpr PortableU128 operator>>(unsigned s) const noexcept {
    if (s == 0) return *this;
    if (s >= 128) return PortableU128(0, 0);
    if (s >= 64) return PortableU128(0, hi >> (s - 64));
    return PortableU128(hi >> s, (lo >> s) | (hi << (64 - s)));
  }
  constexpr PortableU128 operator*(const PortableU128& o) const noexcept {
    const PortableU128 low = mul64(lo, o.lo);
    return PortableU128(low.hi + lo * o.hi + hi * o.lo, low.lo);
  }
  constexpr explicit operator uint64_t() const noexcept { return lo; }
  constexpr explicit operator uint32_t() const noexcept { return static_cast<uint32_t>(lo); }
};
using EngramU128 = PortableU128;
#else
using EngramU128 = __uint128_t;
#endif

uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m) noexcept {
#if defined(__SIZEOF_INT128__)
  return static_cast<uint64_t>((static_cast<__uint128_t>(a) * b) % m);
#else
  uint64_t res = 0;
  a %= m;
  b %= m;
  while (b > 0) {
    if (b & 1ull) {
      res = (res >= m - a) ? (res - (m - a)) : (res + a);
    }
    a = (a >= m - a) ? (a - (m - a)) : (a + a);
    b >>= 1u;
  }
  return res;
#endif
}

uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
  uint64_t res = 1;
  base %= mod;
  while (exp > 0) {
    if (exp & 1ULL) res = mulmod_u64(res, base, mod);
    base = mulmod_u64(base, base, mod);
    exp >>= 1U;
  }
  return res;
}

bool is_prime_u64(uint64_t n) noexcept {
  if (n < 2) return false;
  static constexpr uint64_t kSmall[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  for (uint64_t p : kSmall) {
    if (n == p) return true;
    if ((n % p) == 0) return false;
  }
  uint64_t d = n - 1;
  int s = 0;
  while ((d & 1ULL) == 0) {
    d >>= 1U;
    ++s;
  }
  static constexpr uint64_t kBases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
  for (uint64_t a : kBases) {
    if (a % n == 0) continue;
    uint64_t x = powmod_u64(a, d, n);
    if (x == 1 || x == n - 1) continue;
    bool comp = true;
    for (int r = 1; r < s; ++r) {
      x = mulmod_u64(x, x, n);
      if (x == n - 1) {
        comp = false;
        break;
      }
    }
    if (comp) return false;
  }
  return true;
}

// Exact NumPy SeedSequence (pool_size=4) + PCG64 (XSL-RR-128/64) + Lemire bounded uint64.
struct NumpyPcg64 {
  EngramU128 state = 0;
  EngramU128 inc = 0;

  static uint32_t hashmix(uint32_t value, uint32_t& hash_const) noexcept {
    value ^= hash_const;
    hash_const *= 0x931e8875U;
    value *= hash_const;
    value ^= value >> 16U;
    return value;
  }

  static uint32_t mix(uint32_t x, uint32_t y) noexcept {
    uint32_t result = 0xca01f9ddU * x - 0x4973f715U * y;
    result ^= result >> 16U;
    return result;
  }

  void seed_from_u64(uint64_t seed) noexcept {
    // SeedSequence entropy words (little-endian 32-bit words, trailing zero trimmed unless seed==0).
    std::vector<uint32_t> entropy;
    entropy.push_back(static_cast<uint32_t>(seed & 0xFFFFFFFFULL));
    if (seed > 0xFFFFFFFFULL) {
      entropy.push_back(static_cast<uint32_t>(seed >> 32U));
    }
    std::array<uint32_t, 4> pool{};
    uint32_t hash_const = 0x43b0d7e5U;
    for (size_t i = 0; i < 4; ++i) {
      pool[i] = hashmix(i < entropy.size() ? entropy[i] : 0U, hash_const);
    }
    for (size_t i_src = 0; i_src < 4; ++i_src) {
      for (size_t i_dst = 0; i_dst < 4; ++i_dst) {
        if (i_src != i_dst) {
          pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], hash_const));
        }
      }
    }
    for (size_t i_src = 4; i_src < entropy.size(); ++i_src) {
      for (size_t i_dst = 0; i_dst < 4; ++i_dst) {
        pool[i_dst] = mix(pool[i_dst], hashmix(entropy[i_src], hash_const));
      }
    }
    // generate_state(4, dtype=uint64) => 8 uint32 words.
    std::array<uint32_t, 8> st32{};
    uint32_t hc2 = 0x8b51f9ddU;
    for (size_t i = 0; i < 8; ++i) {
      uint32_t v = pool[i % 4];
      v ^= hc2;
      hc2 *= 0x58f38dedU;
      v *= hc2;
      v ^= v >> 16U;
      st32[i] = v;
    }
    auto u64_at = [&](size_t idx) -> uint64_t {
      return static_cast<uint64_t>(st32[2 * idx]) | (static_cast<uint64_t>(st32[2 * idx + 1]) << 32U);
    };
    const EngramU128 initstate = (EngramU128(u64_at(0)) << 64U) | EngramU128(u64_at(1));
    const EngramU128 initseq = (EngramU128(u64_at(2)) << 64U) | EngramU128(u64_at(3));
    state = 0;
    inc = (initseq << 1U) | EngramU128(1U);
    step();
    state += initstate;
    step();
  }

  void step() noexcept {
    static constexpr EngramU128 kMult =
        (EngramU128(2549297995355413924ULL) << 64U) | EngramU128(4865540595714422341ULL);
    state = state * kMult + inc;
  }

  uint64_t next_u64() noexcept {
    step();
    const uint64_t xored = static_cast<uint64_t>(state >> 64U) ^ static_cast<uint64_t>(state);
    const uint32_t rot = static_cast<uint32_t>(state >> 122U);
    return (rot == 0U) ? xored : ((xored >> rot) | (xored << (64U - rot)));
  }

  // Exact NumPy random_bounded_uint64_lemire for range in [0, rng_inclusive] (i.e. high - low - 1).
  uint64_t bounded_u64(uint64_t rng_inclusive) noexcept {
    if (rng_inclusive == 0) return 0;
    if (rng_inclusive == std::numeric_limits<uint64_t>::max()) return next_u64();
    const uint64_t bound = rng_inclusive + 1ULL;
    EngramU128 m = EngramU128(next_u64()) * EngramU128(bound);
    uint64_t leftover = static_cast<uint64_t>(m);
    if (leftover < bound) {
      const uint64_t threshold = (0ULL - bound) % bound;
      while (leftover < threshold) {
        m = EngramU128(next_u64()) * EngramU128(bound);
        leftover = static_cast<uint64_t>(m);
      }
    }
    return static_cast<uint64_t>(m >> 64U);
  }
};

std::string utf8proc_norm(std::string_view s, utf8proc_option_t opts) {
  utf8proc_uint8_t* out = nullptr;
  const utf8proc_ssize_t len = utf8proc_map(
      reinterpret_cast<const utf8proc_uint8_t*>(s.data()),
      static_cast<utf8proc_ssize_t>(s.size()), &out, opts);
  if (len < 0 || !out) return std::string(s);
  std::string res(reinterpret_cast<const char*>(out), static_cast<size_t>(len));
  std::free(out);
  return res;
}

// Matches HuggingFace tokenizers Normalizer Sequence in inference/engram.py:
//   NFKC -> NFD -> StripAccents (Mn) -> Lowercase -> Replace([ \t\r\n]+, " ") ->
//   Replace(^ $, sentinel) -> Strip() -> Replace(sentinel, " ")
std::string normalize_engram_token(std::string_view text) {
  // 1. NFKC
  std::string s = utf8proc_norm(text, static_cast<utf8proc_option_t>(UTF8PROC_COMPAT | UTF8PROC_COMPOSE));
  // 2. NFD + StripAccents (Mn combining nonspacing marks)
  s = utf8proc_norm(s, static_cast<utf8proc_option_t>(UTF8PROC_DECOMPOSE));
  std::string no_acc;
  no_acc.reserve(s.size());
  for (size_t pos = 0; pos < s.size();) {
    utf8proc_int32_t cp = -1;
    utf8proc_ssize_t n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(s.data() + pos),
                                          static_cast<utf8proc_ssize_t>(s.size() - pos), &cp);
    if (n <= 0) {
      no_acc.push_back(s[pos]);
      ++pos;
      continue;
    }
    if (utf8proc_category(cp) != UTF8PROC_CATEGORY_MN) {
      const utf8proc_int32_t low = utf8proc_tolower(cp);
      utf8proc_uint8_t buf[4];
      const utf8proc_ssize_t enc = utf8proc_encode_char(low, buf);
      if (enc > 0) no_acc.append(reinterpret_cast<const char*>(buf), static_cast<size_t>(enc));
    }
    pos += static_cast<size_t>(n);
  }
  // 3. Replace([ \t\r\n]+, " ")
  std::string collapsed;
  collapsed.reserve(no_acc.size());
  bool in_ws = false;
  for (char c : no_acc) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      if (!in_ws) {
        collapsed.push_back(' ');
        in_ws = true;
      }
    } else {
      collapsed.push_back(c);
      in_ws = false;
    }
  }
  // 4. Preserve exact single space (" "), otherwise trim Unicode whitespace at both ends.
  if (collapsed == " ") return " ";
  auto is_space_cp = [](utf8proc_int32_t cp) -> bool {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    const int cat = utf8proc_category(cp);
    return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL || cat == UTF8PROC_CATEGORY_ZP;
  };
  size_t b = 0;
  while (b < collapsed.size()) {
    utf8proc_int32_t cp = -1;
    utf8proc_ssize_t n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(collapsed.data() + b),
                                          static_cast<utf8proc_ssize_t>(collapsed.size() - b), &cp);
    if (n <= 0 || !is_space_cp(cp)) break;
    b += static_cast<size_t>(n);
  }
  size_t e = collapsed.size();
  while (e > b) {
    // Walk back to UTF-8 codepoint start.
    size_t prev = e - 1;
    while (prev > b && (static_cast<uint8_t>(collapsed[prev]) & 0xC0U) == 0x80U) --prev;
    utf8proc_int32_t cp = -1;
    utf8proc_ssize_t n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(collapsed.data() + prev),
                                          static_cast<utf8proc_ssize_t>(e - prev), &cp);
    if (n <= 0 || !is_space_cp(cp)) break;
    e = prev;
  }
  return collapsed.substr(b, e - b);
}

struct RawStEntry {
  std::string name;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint32_t shard_index = 0;
  uint64_t file_offset = 0;
  uint64_t byte_size = 0;
};

bool parse_safetensors_shard_header(const std::string& path,
                                    uint32_t shard_index,
                                    uint32_t shard_count,
                                    bool compute_sha,
                                    GgufShardInfo* out_shard,
                                    std::unordered_map<std::string, RawStEntry>* out_entries,
                                    std::string* err) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return fail(err, "Cannot open safetensors shard " + path + ": " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) {
    ::close(fd);
    return fail(err, "Invalid or truncated safetensors shard: " + path);
  }
  const uint64_t fsize = static_cast<uint64_t>(st.st_size);

  uint8_t len_buf[8];
  if (::pread(fd, len_buf, 8, 0) != 8) {
    ::close(fd);
    return fail(err, "Failed to read header length in " + path);
  }
  const uint64_t header_len = load_u64_le(len_buf);
  if (header_len == 0 || header_len > 256ULL * 1024ULL * 1024ULL || 8ULL + header_len > fsize) {
    ::close(fd);
    return fail(err, "Invalid safetensors header_len (" + std::to_string(header_len) + ") in " + path);
  }

  std::string header_str(static_cast<size_t>(header_len), '\0');
  uint64_t got = 0;
  while (got < header_len) {
    const ssize_t r = ::pread(fd, header_str.data() + got, static_cast<size_t>(header_len - got),
                              static_cast<off_t>(8ULL + got));
    if (r < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return fail(err, "Failed to read safetensors header in " + path);
    }
    if (r == 0) {
      ::close(fd);
      return fail(err, "Unexpected EOF reading safetensors header in " + path);
    }
    got += static_cast<uint64_t>(r);
  }

  nlohmann::json hdr;
  try {
    hdr = nlohmann::json::parse(header_str);
  } catch (const std::exception& e) {
    ::close(fd);
    return fail(err, "JSON parse error in safetensors header " + path + ": " + e.what());
  }
  if (!hdr.is_object()) {
    ::close(fd);
    return fail(err, "Safetensors header is not a JSON object: " + path);
  }

  const uint64_t data_base = 8ULL + header_len;
  uint64_t tensor_count = 0;
  for (auto it = hdr.begin(); it != hdr.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    if (!it.value().is_object()) {
      ::close(fd);
      return fail(err, "Invalid safetensors tensor entry " + it.key() + " in " + path);
    }
    const auto& obj = it.value();
    if (!obj.contains("dtype") || !obj.contains("shape") || !obj.contains("data_offsets") ||
        !obj["dtype"].is_string() || !obj["shape"].is_array() || !obj["data_offsets"].is_array() ||
        obj["data_offsets"].size() != 2) {
      ::close(fd);
      return fail(err, "Malformed safetensors entry " + it.key() + " in " + path);
    }
    const uint64_t begin = obj["data_offsets"][0].get<uint64_t>();
    const uint64_t end = obj["data_offsets"][1].get<uint64_t>();
    if (begin > end || end > fsize - data_base) {
      ::close(fd);
      return fail(err, "Safetensors data_offsets out of bounds for " + it.key() + " in " + path);
    }
    RawStEntry e;
    e.name = it.key();
    e.dtype = obj["dtype"].get<std::string>();
    for (const auto& d : obj["shape"]) e.shape.push_back(d.get<uint64_t>());
    e.shard_index = shard_index;
    e.file_offset = data_base + begin;
    e.byte_size = end - begin;
    if (out_entries->count(e.name) != 0) {
      ::close(fd);
      return fail(err, "Duplicate safetensors tensor " + e.name + " across shards");
    }
    out_entries->emplace(e.name, std::move(e));
    ++tensor_count;
  }

  GgufShardInfo sinfo;
  sinfo.path = path;
  sinfo.version = 1;
  sinfo.tensor_count = tensor_count;
  sinfo.alignment = 1;
  sinfo.data_offset = data_base;
  sinfo.file_bytes = fsize;
  sinfo.split_no = static_cast<int64_t>(shard_index);

  if (compute_sha) {
    constexpr uint64_t kHashProgressMinBytes = 64ULL << 20;
    constexpr uint64_t kHashClockStrideBytes = 64ULL << 20;
    const bool track_progress = (fsize >= kHashProgressMinBytes);
    const std::string fname = fs::path(path).filename().string();
    const auto t_hash0 = std::chrono::steady_clock::now();
    auto t_last_log = t_hash0;
    uint64_t next_check_at = kHashClockStrideBytes;
    IncrementalSha256 sha;
    std::vector<uint8_t> buf(1ULL << 20);
    uint64_t off = 0;
    while (off < fsize) {
      const size_t want = static_cast<size_t>(std::min<uint64_t>(buf.size(), fsize - off));
      const ssize_t r = ::pread(fd, buf.data(), want, static_cast<off_t>(off));
      if (r < 0) {
        if (errno == EINTR) continue;
        ::close(fd);
        return fail(err, "Read error hashing safetensors shard " + path);
      }
      if (r == 0) break;
      sha.update(buf.data(), static_cast<size_t>(r));
      off += static_cast<uint64_t>(r);
      if (track_progress && off >= next_check_at && off < fsize) {
        next_check_at = off + kHashClockStrideBytes;
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - t_last_log).count() >= 10.0) {
          t_last_log = now;
          const double pct = 100.0 * double(off) / double(fsize);
          const double elapsed_s = std::chrono::duration<double>(now - t_hash0).count();
          ingine::engine::server_log().info(
              "deepseek-v41-cuda: hashing shard {}/{} ({}) {:.2f}/{:.2f} GiB ({:.0f}%, {:.1f}s)",
              shard_index + 1, shard_count, fname,
              double(off) / double(1ULL << 30), double(fsize) / double(1ULL << 30), pct, elapsed_s);
        }
      }
    }
    if (off != fsize) {
      ::close(fd);
      return fail(err, "Short read hashing safetensors shard " + path);
    }
    sinfo.verified_sha256 = sha.finish();
  }

  ::close(fd);
  *out_shard = std::move(sinfo);
  return true;
}

bool native_dtype_to_ggml(const std::string& dtype, GgmlType* out) noexcept {
  if (dtype == "F32") {
    *out = GgmlType::F32;
    return true;
  }
  if (dtype == "BF16") {
    *out = GgmlType::BF16;
    return true;
  }
  if (dtype == "F16") {
    *out = GgmlType::F16;
    return true;
  }
  return false;
}

std::string strip_model_prefix(const std::string& name) {
  if (name.rfind("model.", 0) == 0) return name.substr(6);
  return name;
}

bool should_skip_hf_tensor(const std::string& raw_name) {
  const std::string n = strip_model_prefix(raw_name);
  if (n.rfind("vision.", 0) == 0 || n.rfind("vision_model.", 0) == 0 ||
      n.rfind("aligner.", 0) == 0 || n.rfind("image_", 0) == 0 ||
      n.rfind("mtp.", 0) == 0 || n.rfind("dspark.", 0) == 0) {
    return true;
  }
  if (n.size() >= 13 && n.compare(n.size() - 13, 13, ".gate.bias_vl") == 0) return true;
  if (n.size() >= 12 && n.compare(n.size() - 12, 12, ".input_scale") == 0) return true;
  return false;
}

bool is_companion_scale_name(const std::string& name) {
  auto ends_with = [&](const char* suf) -> bool {
    const size_t sl = std::strlen(suf);
    return name.size() >= sl && name.compare(name.size() - sl, sl, suf) == 0;
  };
  return ends_with(".scale") || ends_with(".weight_scale") ||
         ends_with(".weight_scale_inv") || ends_with(".weight_scale_2");
}

const RawStEntry* find_companion_scale(const std::unordered_map<std::string, RawStEntry>& entries,
                                       const std::string& weight_name) {
  // For `foo.weight`, look for `foo.scale`, `foo.weight_scale`, `foo.weight_scale_inv`.
  std::string base = weight_name;
  if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
    base.resize(base.size() - 7);
  }
  for (const char* suf : {".scale", ".weight_scale", ".weight_scale_inv"}) {
    auto it = entries.find(base + suf);
    if (it != entries.end()) return &it->second;
  }
  return nullptr;
}

const RawStEntry* find_companion_scale2(const std::unordered_map<std::string, RawStEntry>& entries,
                                        const std::string& weight_name) {
  std::string base = weight_name;
  if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
    base.resize(base.size() - 7);
  }
  auto it = entries.find(base + ".weight_scale_2");
  return (it != entries.end()) ? &it->second : nullptr;
}

// Maps non-expert HF tensor name to canonical GGUF tensor name. Returns empty string if unrecognized.
std::string map_hf_dense_name(const std::string& raw_name) {
  const std::string n = strip_model_prefix(raw_name);
  if (n == "embed.weight" || n == "embed_tokens.weight") return "token_embd.weight";
  if (n == "head.weight" || n == "lm_head.weight") return "output.weight";
  if (n == "norm.weight") return "output_norm.weight";

  if (n.rfind("layers.", 0) != 0) return {};
  const size_t dot = n.find('.', 7);
  if (dot == std::string::npos) return {};
  const std::string l_str = n.substr(7, dot - 7);
  for (char c : l_str) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return {};
  }
  const std::string sub = n.substr(dot + 1);
  const std::string blk = "blk." + l_str + ".";

  if (sub == "attn_norm.weight" || sub == "input_layernorm.weight") return blk + "attn_norm.weight";
  if (sub == "attn.wq_a.weight") return blk + "attn_q_a.weight";
  if (sub == "attn.q_norm.weight" || sub == "attn.q_a_layernorm.weight") return blk + "attn_q_a_norm.weight";
  if (sub == "attn.wq_b.weight") return blk + "attn_q_b.weight";
  if (sub == "attn.wkv.weight") return blk + "attn_kv.weight";
  if (sub == "attn.kv_norm.weight" || sub == "attn.kv_a_layernorm.weight") return blk + "attn_kv_a_norm.weight";
  if (sub == "attn.attn_sink" || sub == "attn.attn_sinks") return blk + "attn_sinks.weight";
  if (sub == "attn.wo_a.weight") return blk + "attn_output_a.weight";
  if (sub == "attn.wo_b.weight") return blk + "attn_output_b.weight";

  if (sub == "hc_attn_fn" || sub == "hc_attn_fn.weight") return blk + "hc_attn_fn.weight";
  if (sub == "hc_attn_base" || sub == "hc_attn_base.weight") return blk + "hc_attn_base.weight";
  if (sub == "hc_attn_scale" || sub == "hc_attn_scale.weight") return blk + "hc_attn_scale.weight";
  if (sub == "hc_ffn_fn" || sub == "hc_ffn_fn.weight") return blk + "hc_ffn_fn.weight";
  if (sub == "hc_ffn_base" || sub == "hc_ffn_base.weight") return blk + "hc_ffn_base.weight";
  if (sub == "hc_ffn_scale" || sub == "hc_ffn_scale.weight") return blk + "hc_ffn_scale.weight";

  if (sub == "ffn_norm.weight" || sub == "post_attention_layernorm.weight") return blk + "ffn_norm.weight";
  if (sub == "ffn.gate.weight") return blk + "ffn_gate_inp.weight";
  if (sub == "ffn.gate.bias") return blk + "exp_probs_b.bias";
  if (sub == "ffn.shared_experts.w1.weight") return blk + "ffn_gate_shexp.weight";
  if (sub == "ffn.shared_experts.w3.weight") return blk + "ffn_up_shexp.weight";
  if (sub == "ffn.shared_experts.w2.weight") return blk + "ffn_down_shexp.weight";

  if (sub == "attn.compressor.norm.weight") return blk + "attn_compressor_norm.weight";
  if (sub == "attn.compressor.wkv.weight") return blk + "attn_compressor_kv.weight";
  if (sub == "attn.compressor.wgate.weight") return blk + "attn_compressor_gate.weight";

  if (sub == "attn.indexer.k_norm.weight") return blk + "indexer.k_norm.weight";
  if (sub == "attn.indexer.wk.weight") return blk + "indexer.attn_k.weight";
  if (sub == "attn.indexer.wq_b.weight") return blk + "indexer.attn_q_b.weight";
  if (sub == "attn.indexer.weights_proj.weight") return blk + "indexer.proj.weight";

  if (sub == "engram.wkv.weight") return blk + "engram_wkv.weight";
  if (sub == "engram.q_weight") return blk + "engram_q.weight";
  if (sub == "engram.k_weight") return blk + "engram_k.weight";
  if (sub == "engram.embed.weight") return blk + "engram_embd.weight";

  return {};
}

// Parses `layers.{l}.ffn.experts.{e}.w{1,3,2}.weight` -> (layer_idx, expert_id, canonical_stack_name).
bool parse_hf_routed_expert_name(const std::string& raw_name,
                                 int32_t* out_layer,
                                 int32_t* out_expert,
                                 std::string* out_stack_name) {
  const std::string n = strip_model_prefix(raw_name);
  static const std::regex re(R"(^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$)");
  std::smatch m;
  if (!std::regex_match(n, m, re)) return false;
  *out_layer = std::stoi(m[1].str());
  *out_expert = std::stoi(m[2].str());
  const std::string w = m[3].str();
  const char* kind = (w == "w1") ? "ffn_gate_exps.weight" : (w == "w3") ? "ffn_up_exps.weight" : "ffn_down_exps.weight";
  *out_stack_name = "blk." + m[1].str() + "." + kind;
  return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0 && b > (std::numeric_limits<uint64_t>::max() / a)) return false;
  *out = a * b;
  return true;
}

uint64_t native_ggml_elem_bytes(GgmlType gt) noexcept {
  switch (gt) {
    case GgmlType::F32: return 4ULL;
    case GgmlType::F16:
    case GgmlType::BF16: return 2ULL;
    default: return 0ULL;
  }
}

bool classify_hf_tensor_encoding(const RawStEntry& wt,
                                 const RawStEntry* sc,
                                 const RawStEntry* sc2,
                                 bool is_engram_table,
                                 GgmlType* out_ggml_type,
                                 HfTensorEncoding* out_enc,
                                 std::vector<uint64_t>* out_gguf_dims,
                                 std::string* err) {
  out_gguf_dims->clear();
  if (wt.shape.empty() || wt.shape.size() > 2) {
    return fail(err, "Unsupported rank (" + std::to_string(wt.shape.size()) + ") for HF tensor " + wt.name);
  }
  if (wt.shape.size() == 1) {
    GgmlType gt = GgmlType::F32;
    if (!native_dtype_to_ggml(wt.dtype, &gt)) {
      return fail(err, "Unsupported 1D dtype " + wt.dtype + " for HF tensor " + wt.name);
    }
    uint64_t expected_bytes = 0;
    const uint64_t eb = native_ggml_elem_bytes(gt);
    if (eb == 0 || !checked_mul_u64(wt.shape[0], eb, &expected_bytes) || wt.byte_size != expected_bytes) {
      return fail(err, "1D HF tensor byte_size mismatch on " + wt.name + " (got " + std::to_string(wt.byte_size) +
                           ", expected " + std::to_string(expected_bytes) + ")");
    }
    *out_ggml_type = gt;
    *out_enc = HfTensorEncoding::RawNative;
    *out_gguf_dims = {wt.shape[0]};
    return true;
  }

  const uint64_t rows = wt.shape[0];
  const uint64_t cols = wt.shape[1];

  GgmlType native_t = GgmlType::F32;
  if (native_dtype_to_ggml(wt.dtype, &native_t)) {
    uint64_t elems = 0, expected_bytes = 0;
    const uint64_t eb = native_ggml_elem_bytes(native_t);
    if (eb == 0 || !checked_mul_u64(rows, cols, &elems) || !checked_mul_u64(elems, eb, &expected_bytes) ||
        wt.byte_size != expected_bytes) {
      return fail(err, "2D native HF tensor byte_size mismatch on " + wt.name + " (got " +
                           std::to_string(wt.byte_size) + ", expected " + std::to_string(expected_bytes) + ")");
    }
    *out_ggml_type = native_t;
    *out_enc = HfTensorEncoding::RawNative;
    *out_gguf_dims = {cols, rows};
    return true;
  }

  if (wt.dtype == "F8_E4M3") {
    if (!sc || sc->dtype != "F8_E8M0") {
      return fail(err, "FP8 tensor " + wt.name + " missing companion F8_E8M0 scale tensor");
    }
    if ((cols % 32ULL) != 0) {
      return fail(err, "FP8 tensor " + wt.name + " in_features (" + std::to_string(cols) + ") not multiple of 32");
    }
    const uint64_t col_blocks = cols / 32ULL;
    if (sc->shape.size() != 2 || sc->shape[1] != col_blocks) {
      return fail(err, "FP8 scale shape mismatch on " + wt.name);
    }
    if (sc->shape[0] == rows) {
      *out_enc = HfTensorEncoding::HfFp8Row32;
    } else if (!is_engram_table && sc->shape[0] == (rows + 31ULL) / 32ULL) {
      *out_enc = HfTensorEncoding::HfFp8Block32x32;
    } else {
      return fail(err, "FP8 scale rows (" + std::to_string(sc->shape[0]) + ") mismatch weight rows (" +
                           std::to_string(rows) + ") on " + wt.name);
    }
    uint64_t expected_w_bytes = 0, expected_s_bytes = 0;
    if (!checked_mul_u64(rows, cols, &expected_w_bytes) || wt.byte_size != expected_w_bytes) {
      return fail(err, "FP8 weight byte_size mismatch on " + wt.name + " (got " + std::to_string(wt.byte_size) +
                           ", expected " + std::to_string(expected_w_bytes) + ")");
    }
    if (!checked_mul_u64(sc->shape[0], sc->shape[1], &expected_s_bytes) || sc->byte_size != expected_s_bytes) {
      return fail(err, "FP8 scale byte_size mismatch on " + wt.name + " (got " + std::to_string(sc->byte_size) +
                           ", expected " + std::to_string(expected_s_bytes) + ")");
    }
    *out_ggml_type = GgmlType::HF_FP8_E4M3_UE8M0;
    *out_gguf_dims = {cols, rows};
    return true;
  }

  if (wt.dtype == "U8" || wt.dtype == "I8") {
    uint64_t in_f = 0;
    if (!checked_mul_u64(cols, 2ULL, &in_f)) {
      return fail(err, "Packed FP4 tensor shape overflow on " + wt.name);
    }
    if (!sc) {
      return fail(err, "Packed FP4 tensor " + wt.name + " missing companion scale tensor");
    }
    uint64_t expected_w_bytes = 0;
    if (!checked_mul_u64(rows, cols, &expected_w_bytes) || wt.byte_size != expected_w_bytes) {
      return fail(err, "Packed FP4 weight byte_size mismatch on " + wt.name + " (got " +
                           std::to_string(wt.byte_size) + ", expected " + std::to_string(expected_w_bytes) + ")");
    }
    if (sc->dtype == "F8_E4M3") {
      // NVIDIA NVFP4: U8 [rows, in/2] + F8_E4M3 weight_scale [rows, in/16] + F32 weight_scale_2 scalar.
      if (!sc2 || sc2->dtype != "F32" || sc2->byte_size != 4ULL) {
        return fail(err, "NVFP4 tensor " + wt.name + " missing F32 scalar weight_scale_2");
      }
      if ((in_f % 16ULL) != 0 || sc->shape.size() != 2 || sc->shape[0] != rows || sc->shape[1] != in_f / 16ULL) {
        return fail(err, "NVFP4 weight_scale shape mismatch on " + wt.name);
      }
      uint64_t expected_s_bytes = 0;
      if (!checked_mul_u64(sc->shape[0], sc->shape[1], &expected_s_bytes) || sc->byte_size != expected_s_bytes) {
        return fail(err, "NVFP4 weight_scale byte_size mismatch on " + wt.name + " (got " +
                             std::to_string(sc->byte_size) + ", expected " + std::to_string(expected_s_bytes) + ")");
      }
      *out_ggml_type = GgmlType::HF_NVFP4_G16;
      *out_enc = HfTensorEncoding::HfNvfp4G16;
      *out_gguf_dims = {in_f, rows};
      return true;
    }
    if (sc->dtype == "F8_E8M0") {
      // HF MXFP4: I8/U8 [rows, in/2] + F8_E8M0 scale [rows, in/32].
      if ((in_f % 32ULL) != 0 || sc->shape.size() != 2 || sc->shape[0] != rows || sc->shape[1] != in_f / 32ULL) {
        return fail(err, "MXFP4 scale shape mismatch on " + wt.name);
      }
      uint64_t expected_s_bytes = 0;
      if (!checked_mul_u64(sc->shape[0], sc->shape[1], &expected_s_bytes) || sc->byte_size != expected_s_bytes) {
        return fail(err, "MXFP4 scale byte_size mismatch on " + wt.name + " (got " +
                             std::to_string(sc->byte_size) + ", expected " + std::to_string(expected_s_bytes) + ")");
      }
      *out_ggml_type = GgmlType::MXFP4;
      *out_enc = HfTensorEncoding::HfMxfp4;
      *out_gguf_dims = {in_f, rows};
      return true;
    }
    return fail(err, "Unsupported scale dtype " + sc->dtype + " for FP4 tensor " + wt.name);
  }

  return fail(err, "Unsupported HF safetensors dtype " + wt.dtype + " on " + wt.name);
}

uint64_t splitmix64_st(uint64_t& x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  uint64_t z = x;
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31U);
}

float rand_sym_st(uint64_t& rng, float scale) noexcept {
  const uint64_t u = splitmix64_st(rng) >> 11U;
  const double f = static_cast<double>(u) * (1.0 / 9007199254740992.0);
  return static_cast<float>((2.0 * f - 1.0) * scale);
}

bool load_json_file(const fs::path& p, nlohmann::json* out, std::string* err) {
  std::ifstream in(p, std::ios::binary);
  if (!in) return fail(err, "Cannot open JSON file: " + p.string());
  try {
    std::ostringstream ss;
    ss << in.rdbuf();
    *out = nlohmann::json::parse(ss.str());
    return true;
  } catch (const std::exception& e) {
    return fail(err, "Failed to parse JSON file " + p.string() + ": " + e.what());
  }
}

void write_shard_file(const fs::path& path,
                      const std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<uint8_t>>>& tensors,
                      std::string* err,
                      bool* ok_out) {
  nlohmann::json hdr = nlohmann::json::object();
  uint64_t offset = 0;
  for (const auto& [name, dtype, shape, bytes] : tensors) {
    nlohmann::json entry = nlohmann::json::object();
    entry["dtype"] = dtype;
    entry["shape"] = shape;
    entry["data_offsets"] = nlohmann::json::array({offset, offset + static_cast<uint64_t>(bytes.size())});
    hdr[name] = std::move(entry);
    offset += static_cast<uint64_t>(bytes.size());
  }
  const std::string hdr_str = hdr.dump();
  uint8_t len_buf[8];
  write_u64_le(len_buf, static_cast<uint64_t>(hdr_str.size()));

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    if (err) *err = "Cannot create safetensors shard: " + path.string();
    *ok_out = false;
    return;
  }
  out.write(reinterpret_cast<const char*>(len_buf), 8);
  out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& [name, dtype, shape, bytes] : tensors) {
    if (!bytes.empty()) {
      out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
  }
  out.flush();
  *ok_out = static_cast<bool>(out);
  if (!*ok_out && err) *err = "Write failed on safetensors shard: " + path.string();
}

}  // namespace

bool is_deepseek_safetensors_dir(const std::string& path_or_dir) {
  std::error_code ec;
  if (!fs::exists(path_or_dir, ec)) return false;
  if (fs::is_regular_file(path_or_dir, ec)) {
    return fs::path(path_or_dir).extension() == ".safetensors";
  }
  if (!fs::is_directory(path_or_dir, ec)) return false;
  const fs::path dir(path_or_dir);
  if (fs::exists(dir / "model.safetensors.index.json", ec) || fs::exists(dir / "model.safetensors", ec)) {
    return true;
  }
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (entry.path().extension() == ".safetensors") return true;
  }
  return false;
}

std::vector<int64_t> compute_hf_engram_multipliers(const std::vector<int32_t>& layer_ids,
                                                   int32_t max_ngram_size,
                                                   int32_t compressed_vocab_size) {
  std::vector<int64_t> out;
  if (layer_ids.empty() || max_ngram_size <= 0 || compressed_vocab_size <= 0) return out;
  const int64_t max_long = std::numeric_limits<int64_t>::max();
  const int64_t bound = std::max<int64_t>(1, (max_long / static_cast<int64_t>(compressed_vocab_size)) / 2);
  out.reserve(layer_ids.size() * static_cast<size_t>(max_ngram_size));
  for (int32_t lid : layer_ids) {
    NumpyPcg64 rng;
    rng.seed_from_u64(static_cast<uint64_t>(10007ULL * static_cast<uint64_t>(lid)));
    for (int32_t k = 0; k < max_ngram_size; ++k) {
      const uint64_t v = rng.bounded_u64(static_cast<uint64_t>(bound - 1));
      out.push_back(static_cast<int64_t>(v * 2ULL + 1ULL));
    }
  }
  return out;
}

void compute_hf_engram_primes_and_offsets(int32_t num_engram_layers,
                                          int32_t max_ngram_size,
                                          int32_t n_heads,
                                          int64_t engram_vocab_size,
                                          std::vector<int64_t>* out_primes,
                                          std::vector<int64_t>* out_offsets) {
  out_primes->clear();
  out_offsets->clear();
  if (num_engram_layers <= 0 || max_ngram_size < 2 || n_heads <= 0 || engram_vocab_size < 2) return;
  const int32_t n_prev = max_ngram_size - 1;
  const size_t cols = static_cast<size_t>(n_prev) * static_cast<size_t>(n_heads);
  out_primes->reserve(static_cast<size_t>(num_engram_layers) * cols);
  out_offsets->reserve(static_cast<size_t>(num_engram_layers) * cols);
  std::unordered_set<uint64_t> seen;
  for (int32_t li = 0; li < num_engram_layers; ++li) {
    int64_t running = 0;
    for (int32_t ng = 0; ng < n_prev; ++ng) {
      uint64_t current = static_cast<uint64_t>(engram_vocab_size - 1);
      for (int32_t h = 0; h < n_heads; ++h) {
        uint64_t cand = current + 1ULL;
        while (!is_prime_u64(cand) || seen.count(cand) != 0) ++cand;
        current = cand;
        seen.insert(cand);
        out_primes->push_back(static_cast<int64_t>(cand));
        out_offsets->push_back(running);
        running += static_cast<int64_t>(cand);
      }
    }
  }
}

bool build_hf_engram_compressed_token_map(const std::string& tokenizer_json_path,
                                          int32_t expected_vocab_size,
                                          std::vector<int32_t>* out_token_map,
                                          int32_t* out_compressed_vocab_size,
                                          std::string* err) {
  if (!out_token_map || !out_compressed_vocab_size) {
    return fail(err, "build_hf_engram_compressed_token_map: null output");
  }
  nlohmann::json tj;
  if (!load_json_file(tokenizer_json_path, &tj, err)) return false;

  ingine::text::Tokenizer tok = ingine::text::Tokenizer::load_file(tokenizer_json_path);
  const size_t vocab_n = std::max<size_t>(tok.vocab_size(), static_cast<size_t>(std::max(0, expected_vocab_size)));

  // Collect raw id_to_token strings for partial-UTF-8 fallback matching Rust tokenizers.
  std::vector<std::string> id_to_token(vocab_n);
  if (tj.contains("model") && tj["model"].is_object() && tj["model"].contains("vocab") && tj["model"]["vocab"].is_object()) {
    for (auto it = tj["model"]["vocab"].begin(); it != tj["model"]["vocab"].end(); ++it) {
      if (it.value().is_number_integer()) {
        const int64_t id = it.value().get<int64_t>();
        if (id >= 0 && static_cast<size_t>(id) < vocab_n) id_to_token[static_cast<size_t>(id)] = it.key();
      }
    }
  }
  if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
    for (const auto& at : tj["added_tokens"]) {
      if (at.is_object() && at.contains("id") && at.contains("content") &&
          at["id"].is_number_integer() && at["content"].is_string()) {
        const int64_t id = at["id"].get<int64_t>();
        if (id >= 0 && static_cast<size_t>(id) < vocab_n) {
          id_to_token[static_cast<size_t>(id)] = at["content"].get<std::string>();
        }
      }
    }
  }

  std::unordered_map<std::string, int32_t> key_to_new;
  key_to_new.reserve(vocab_n);
  out_token_map->assign(vocab_n, 0);
  const std::string kRepl = "\xEF\xBF\xBD";  // U+FFFD

  for (size_t id = 0; id < vocab_n; ++id) {
    const int32_t one[1] = {static_cast<int32_t>(id)};
    const std::string text = (id < tok.vocab_size()) ? tok.decode_lossy(one) : std::string();
    std::string key;
    if (text.find(kRepl) != std::string::npos) {
      key = !id_to_token[id].empty() ? id_to_token[id] : ("<unk_" + std::to_string(id) + ">");
    } else if (id >= tok.vocab_size()) {
      key = "<pad_ext_" + std::to_string(id) + ">";
    } else {
      const std::string norm = normalize_engram_token(text);
      key = norm.empty() ? text : norm;
    }
    auto it = key_to_new.find(key);
    if (it == key_to_new.end()) {
      const int32_t nid = static_cast<int32_t>(key_to_new.size());
      key_to_new.emplace(std::move(key), nid);
      (*out_token_map)[id] = nid;
    } else {
      (*out_token_map)[id] = it->second;
    }
  }
  *out_compressed_vocab_size = static_cast<int32_t>(key_to_new.size());
  return true;
}

bool load_deepseek_safetensors_pack(const std::string& path_or_dir,
                                    bool verify_shard_sha256,
                                    GgufPack* out_pack,
                                    std::string* err) {
  if (!out_pack) return fail(err, "load_deepseek_safetensors_pack: null out_pack");
  std::error_code ec;
  fs::path dir = fs::path(path_or_dir);
  std::vector<std::string> shard_paths;
  if (fs::is_regular_file(dir, ec)) {
    shard_paths.push_back(dir.string());
    dir = dir.parent_path();
  } else if (fs::is_directory(dir, ec)) {
    const fs::path index_path = dir / "model.safetensors.index.json";
    if (fs::exists(index_path, ec)) {
      nlohmann::json idx;
      if (!load_json_file(index_path, &idx, err)) return false;
      if (!idx.is_object() || !idx.contains("weight_map") || !idx["weight_map"].is_object()) {
        return fail(err, "model.safetensors.index.json missing weight_map object");
      }
      std::set<std::string> unique_files;
      for (auto it = idx["weight_map"].begin(); it != idx["weight_map"].end(); ++it) {
        if (!it.value().is_string()) continue;
        unique_files.insert(it.value().get<std::string>());
      }
      for (const std::string& fname : unique_files) {
        const fs::path fp = dir / fname;
        if (!fs::exists(fp, ec)) {
          return fail(err, "Missing safetensors shard listed in index: " + fp.string());
        }
        shard_paths.push_back(fp.string());
      }
    } else {
      for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.path().extension() == ".safetensors") {
          shard_paths.push_back(entry.path().string());
        }
      }
      std::sort(shard_paths.begin(), shard_paths.end());
    }
  } else {
    return fail(err, "Safetensors path does not exist: " + path_or_dir);
  }
  if (shard_paths.empty()) {
    return fail(err, "No .safetensors shards found in: " + path_or_dir);
  }

  // 1. Load architecture config (overlay inference/config.json onto root config.json when both exist).
  DeepSeekV41Config cfg = DeepSeekV41Config::default_base();
  const fs::path root_cfg = dir / "config.json";
  const fs::path inf_cfg = dir / "inference" / "config.json";
  const bool has_root_cfg = fs::exists(root_cfg, ec);
  const bool has_inf_cfg = fs::exists(inf_cfg, ec);
  if (has_root_cfg && has_inf_cfg) {
    try {
      nlohmann::json merged = nlohmann::json::object();
      {
        std::ifstream f_root(root_cfg, std::ios::binary);
        if (!f_root) return fail(err, "Cannot open root config.json: " + root_cfg.string());
        f_root >> merged;
      }
      nlohmann::json overlay = nlohmann::json::object();
      {
        std::ifstream f_inf(inf_cfg, std::ios::binary);
        if (!f_inf) return fail(err, "Cannot open inference/config.json: " + inf_cfg.string());
        f_inf >> overlay;
      }
      if (!merged.is_object() || !overlay.is_object()) {
        return fail(err, "Safetensors config.json / inference/config.json must be JSON objects");
      }
      nlohmann::json& target =
          (merged.contains("text_config") && merged["text_config"].is_object()) ? merged["text_config"] : merged;
      for (auto it = overlay.begin(); it != overlay.end(); ++it) {
        if (it.key() == "bos_token_id" || it.key() == "eos_token_id" ||
            it.key() == "pad_token_id" || it.key() == "image_token_id") {
          merged[it.key()] = it.value();
        } else {
          target[it.key()] = it.value();
        }
      }
      if (!DeepSeekV41Config::parse_hf_config_json(merged.dump(), &cfg, err)) return false;
    } catch (const std::exception& e) {
      return fail(err, std::string("Failed merging config.json + inference/config.json: ") + e.what());
    }
  } else if (has_inf_cfg) {
    if (!DeepSeekV41Config::load_hf_config_file(inf_cfg.string(), &cfg, err)) return false;
  } else if (has_root_cfg) {
    if (!DeepSeekV41Config::load_hf_config_file(root_cfg.string(), &cfg, err)) return false;
  } else {
    return fail(err, "Safetensors directory missing config.json: " + dir.string());
  }
  cfg.architecture = "deepseek41";
  cfg.variant = DeepSeekVariant::BaseV41Flash;
  cfg.schema_kind = GgufSchemaKind::SchemaA_Engram;

  // 2. Parse all shard headers (+ optional SHA-256).
  GgufPack pack;
  pack.source_format = PackSourceFormat::Safetensors;
  pack.source_dir = dir.string();
  pack.shards.resize(shard_paths.size());
  uint64_t total_pack_bytes = 0;
  for (const auto& sp : shard_paths) {
    std::error_code sz_ec;
    const uint64_t sz = fs::file_size(sp, sz_ec);
    if (!sz_ec) total_pack_bytes += sz;
  }
  const bool log_pack_progress = (total_pack_bytes >= (64ULL << 20));
  const auto t_pack0 = std::chrono::steady_clock::now();
  auto t_pack_last = t_pack0;
  if (log_pack_progress) {
    ingine::engine::server_log().info(
        "deepseek-v41-cuda: {} {} safetensors shard(s) ({:.2f} GiB total) from {}",
        verify_shard_sha256 ? "verifying SHA-256 across" : "reading headers for",
        shard_paths.size(), double(total_pack_bytes) / double(1ULL << 30), dir.string());
  }
  uint64_t done_pack_bytes = 0;
  std::unordered_map<std::string, RawStEntry> raw_entries;
  for (size_t i = 0; i < shard_paths.size(); ++i) {
    if (!parse_safetensors_shard_header(shard_paths[i], static_cast<uint32_t>(i),
                                        static_cast<uint32_t>(shard_paths.size()),
                                        verify_shard_sha256, &pack.shards[i], &raw_entries, err)) {
      return false;
    }
    pack.shards[i].split_count = static_cast<int64_t>(shard_paths.size());
    done_pack_bytes += pack.shards[i].file_bytes;
    if (log_pack_progress) {
      const auto now = std::chrono::steady_clock::now();
      const bool is_last = (i + 1 == shard_paths.size());
      if (is_last || std::chrono::duration<double>(now - t_pack_last).count() >= 10.0) {
        t_pack_last = now;
        const double elapsed_s = std::chrono::duration<double>(now - t_pack0).count();
        const double pct = total_pack_bytes > 0 ? (100.0 * double(done_pack_bytes) / double(total_pack_bytes)) : 100.0;
        ingine::engine::server_log().info(
            "deepseek-v41-cuda: {} shard {}/{} ({:.2f}/{:.2f} GiB, {:.0f}%, {:.1f}s)",
            verify_shard_sha256 ? "verified" : "parsed", i + 1, shard_paths.size(),
            double(done_pack_bytes) / double(1ULL << 30), double(total_pack_bytes) / double(1ULL << 30),
            pct, elapsed_s);
      }
    }
  }

  // 3. Read chat_template if available.
  const fs::path ct_jinja = dir / "chat_template.jinja";
  if (fs::exists(ct_jinja, ec)) {
    std::ifstream in(ct_jinja, std::ios::binary);
    if (in) {
      std::ostringstream ss;
      ss << in.rdbuf();
      pack.chat_template = ss.str();
    }
  } else if (fs::exists(dir / "tokenizer_config.json", ec)) {
    nlohmann::json tc;
    if (load_json_file(dir / "tokenizer_config.json", &tc, nullptr) &&
        tc.is_object() && tc.contains("chat_template") && tc["chat_template"].is_string()) {
      pack.chat_template = tc["chat_template"].get<std::string>();
    }
  }

  // 4. Map dense + Engram + routed expert tensors to canonical DeepSeek GgufTensorInfo names.
  struct RoutedStackBuild {
    std::string canonical_name;
    GgmlType ggml_type = GgmlType::MXFP4;
    uint64_t in_f = 0;
    uint64_t out_f = 0;
    std::vector<HfExpertSliceRef> slices;
    std::vector<uint8_t> present;
  };
  std::map<std::string, RoutedStackBuild> routed_stacks;

  std::vector<std::string> sorted_names;
  sorted_names.reserve(raw_entries.size());
  for (const auto& kv : raw_entries) sorted_names.push_back(kv.first);
  std::sort(sorted_names.begin(), sorted_names.end());

  for (const std::string& raw_name : sorted_names) {
    if (should_skip_hf_tensor(raw_name) || is_companion_scale_name(raw_name)) continue;
    const RawStEntry& wt = raw_entries.at(raw_name);
    const RawStEntry* sc = find_companion_scale(raw_entries, raw_name);
    const RawStEntry* sc2 = find_companion_scale2(raw_entries, raw_name);

    int32_t layer_idx = -1;
    int32_t expert_id = -1;
    std::string stack_name;
    if (parse_hf_routed_expert_name(raw_name, &layer_idx, &expert_id, &stack_name)) {
      if (layer_idx < 0 || layer_idx >= cfg.num_hidden_layers ||
          expert_id < 0 || expert_id >= cfg.n_routed_experts) {
        return fail(err, "HF routed expert index out of config bounds: " + raw_name);
      }
      GgmlType gt = GgmlType::MXFP4;
      HfTensorEncoding enc = HfTensorEncoding::HfMxfp4;
      std::vector<uint64_t> dims2;
      if (!classify_hf_tensor_encoding(wt, sc, sc2, /*is_engram_table=*/false, &gt, &enc, &dims2, err)) {
        return false;
      }
      if (dims2.size() != 2) {
        return fail(err, "HF routed expert tensor expected 2D: " + raw_name);
      }
      auto& sb = routed_stacks[stack_name];
      if (sb.canonical_name.empty()) {
        sb.canonical_name = stack_name;
        sb.ggml_type = gt;
        sb.in_f = dims2[0];
        sb.out_f = dims2[1];
        sb.slices.resize(static_cast<size_t>(cfg.n_routed_experts));
        sb.present.assign(static_cast<size_t>(cfg.n_routed_experts), 0U);
      } else if (sb.ggml_type != gt || sb.in_f != dims2[0] || sb.out_f != dims2[1]) {
        return fail(err, "Inconsistent expert dtype/shape across experts in " + stack_name);
      }
      HfExpertSliceRef ref;
      ref.encoding = enc;
      ref.weight_shard_index = wt.shard_index;
      ref.weight_file_offset = wt.file_offset;
      ref.weight_byte_size = wt.byte_size;
      if (sc) {
        ref.scale_shard_index = sc->shard_index;
        ref.scale_file_offset = sc->file_offset;
        ref.scale_byte_size = sc->byte_size;
      }
      if (sc2) {
        ref.scale2_shard_index = sc2->shard_index;
        ref.scale2_file_offset = sc2->file_offset;
        ref.has_scale2 = true;
      }
      sb.slices[static_cast<size_t>(expert_id)] = ref;
      sb.present[static_cast<size_t>(expert_id)] = 1U;
      continue;
    }

    const std::string canonical = map_hf_dense_name(raw_name);
    if (canonical.empty()) continue;

    const bool is_engram_tbl =
        (canonical.size() >= 18 && canonical.compare(canonical.size() - 18, 18, "engram_embd.weight") == 0);

    GgmlType gt = GgmlType::F32;
    HfTensorEncoding enc = HfTensorEncoding::RawNative;
    std::vector<uint64_t> gguf_dims;
    if (!classify_hf_tensor_encoding(wt, sc, sc2, is_engram_tbl, &gt, &enc, &gguf_dims, err)) {
      return false;
    }
    bool ok_b = false;
    const uint64_t packed_bytes = compute_tensor_bytes(gt, gguf_dims, &ok_b);
    if (!ok_b || packed_bytes == 0) {
      return fail(err, "compute_tensor_bytes failed for mapped tensor " + canonical);
    }

    GgufTensorInfo ti;
    ti.name = canonical;
    ti.dims = std::move(gguf_dims);
    ti.type = gt;
    ti.shard_index = wt.shard_index;
    ti.relative_offset = wt.file_offset - pack.shards[wt.shard_index].data_offset;
    ti.file_data_offset = wt.file_offset;
    ti.byte_size = packed_bytes;
    ti.hf_encoding = enc;
    ti.hf_raw_bytes = wt.byte_size;
    if (sc) {
      ti.scale_shard_index = sc->shard_index;
      ti.scale_file_offset = sc->file_offset;
      ti.scale_byte_size = sc->byte_size;
    }
    if (sc2) {
      ti.scale2_shard_index = sc2->shard_index;
      ti.scale2_file_offset = sc2->file_offset;
      ti.has_scale2 = true;
    }
    if (pack.tensor_index.count(ti.name) != 0) {
      return fail(err, "Duplicate mapped canonical tensor: " + ti.name);
    }
    pack.tensor_index.emplace(ti.name, pack.tensors.size());
    pack.tensors.push_back(std::move(ti));
  }

  // Finalize virtual 3D routed expert stacks.
  for (auto& [sname, sb] : routed_stacks) {
    for (int32_t e = 0; e < cfg.n_routed_experts; ++e) {
      if (sb.present[static_cast<size_t>(e)] == 0U) {
        return fail(err, "Incomplete HF routed expert stack " + sname + ": missing expert " + std::to_string(e));
      }
    }
    bool ok_b = false;
    const std::vector<uint64_t> dims3 = {sb.in_f, sb.out_f, static_cast<uint64_t>(cfg.n_routed_experts)};
    const uint64_t packed_bytes = compute_tensor_bytes(sb.ggml_type, dims3, &ok_b);
    if (!ok_b || packed_bytes == 0) {
      return fail(err, "compute_tensor_bytes failed for routed stack " + sname);
    }
    GgufTensorInfo ti;
    ti.name = sname;
    ti.dims = dims3;
    ti.type = sb.ggml_type;
    ti.shard_index = sb.slices[0].weight_shard_index;
    ti.file_data_offset = sb.slices[0].weight_file_offset;
    ti.byte_size = packed_bytes;
    ti.hf_encoding = sb.slices[0].encoding;
    ti.hf_virtual_routed_stack = true;
    pack.tensor_index.emplace(ti.name, pack.tensors.size());
    pack.tensors.push_back(std::move(ti));
    pack.hf_routed_experts.emplace(sname, std::move(sb.slices));
  }

  // Reconcile engram_num_embeddings against actual Engram table row counts on disk.
  if (cfg.engram_num_embeddings.size() != cfg.engram_layer_ids.size()) {
    cfg.engram_num_embeddings.resize(cfg.engram_layer_ids.size(), 0ULL);
  }
  for (size_t s = 0; s < cfg.engram_layer_ids.size(); ++s) {
    const std::string ename = "blk." + std::to_string(cfg.engram_layer_ids[s]) + ".engram_embd.weight";
    const GgufTensorInfo* et = pack.find_tensor(ename);
    if (et && et->dims.size() == 2) {
      cfg.engram_num_embeddings[s] = et->dims[1];
    }
  }

  // 5. Populate Engram hash parameters (engram_hash_params.json override, else deterministic HF derivation).
  const fs::path eh_json = dir / "engram_hash_params.json";
  if (fs::exists(eh_json, ec)) {
    nlohmann::json eh;
    if (!load_json_file(eh_json, &eh, err)) return false;
    if (eh.contains("multipliers") && eh["multipliers"].is_array()) {
      cfg.gguf_engram_multipliers = eh["multipliers"].get<std::vector<int64_t>>();
    }
    if (eh.contains("primes") && eh["primes"].is_array()) {
      cfg.gguf_engram_primes = eh["primes"].get<std::vector<int64_t>>();
    }
    if (eh.contains("offsets") && eh["offsets"].is_array()) {
      cfg.gguf_engram_offsets = eh["offsets"].get<std::vector<int64_t>>();
    }
    if (eh.contains("token_map") && eh["token_map"].is_array()) {
      cfg.gguf_engram_token_map = eh["token_map"].get<std::vector<int32_t>>();
    }
    if (eh.contains("pad_id") && eh["pad_id"].is_number_integer()) {
      cfg.engram_pad_token_id = eh["pad_id"].get<int32_t>();
    }
    if (eh.contains("compressed_vocab_size") && eh["compressed_vocab_size"].is_number_integer()) {
      cfg.engram_compressed_vocab_size = eh["compressed_vocab_size"].get<int32_t>();
    }
  } else if (!cfg.engram_layer_ids.empty()) {
    const int32_t n_eg = static_cast<int32_t>(cfg.engram_layer_ids.size());
    const int32_t cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
    const fs::path tok_path = dir / "tokenizer.json";
    if (fs::exists(tok_path, ec)) {
      int32_t comp_vocab = 0;
      if (!build_hf_engram_compressed_token_map(tok_path.string(), cfg.vocab_size,
                                                &cfg.gguf_engram_token_map, &comp_vocab, err)) {
        return false;
      }
      if (cfg.engram_pad_token_id >= 0 &&
          static_cast<size_t>(cfg.engram_pad_token_id) < cfg.gguf_engram_token_map.size()) {
        cfg.engram_pad_token_id = cfg.gguf_engram_token_map[static_cast<size_t>(cfg.engram_pad_token_id)];
      }
      if (cfg.engram_compressed_vocab_size <= 0) cfg.engram_compressed_vocab_size = comp_vocab;
    } else {
      cfg.gguf_engram_token_map.resize(static_cast<size_t>(cfg.vocab_size));
      for (int32_t v = 0; v < cfg.vocab_size; ++v) cfg.gguf_engram_token_map[static_cast<size_t>(v)] = v;
      if (cfg.engram_compressed_vocab_size <= 0) cfg.engram_compressed_vocab_size = cfg.vocab_size;
    }

    compute_hf_engram_primes_and_offsets(n_eg, cfg.engram_max_ngram_size, cfg.engram_n_heads,
                                         cfg.engram_vocab_size, &cfg.gguf_engram_primes, &cfg.gguf_engram_offsets);
    // Validate that computed primes fit inside actual Engram table row counts; if synthetic small table, split cleanly.
    bool primes_fit = (cfg.gguf_engram_primes.size() == static_cast<size_t>(n_eg * cols));
    if (primes_fit) {
      for (int32_t s = 0; s < n_eg; ++s) {
        uint64_t sum = 0;
        for (int32_t c = 0; c < cols; ++c) sum += static_cast<uint64_t>(cfg.gguf_engram_primes[s * cols + c]);
        if (sum > cfg.engram_num_embeddings[static_cast<size_t>(s)]) {
          primes_fit = false;
          break;
        }
      }
    }
    if (!primes_fit) {
      cfg.gguf_engram_primes.assign(static_cast<size_t>(n_eg * cols), 1LL);
      cfg.gguf_engram_offsets.assign(static_cast<size_t>(n_eg * cols), 0LL);
      for (int32_t s = 0; s < n_eg; ++s) {
        const uint64_t per_col = std::max<uint64_t>(1ULL, cfg.engram_num_embeddings[static_cast<size_t>(s)] / cols);
        uint64_t run = 0;
        for (int32_t c = 0; c < cols; ++c) {
          cfg.gguf_engram_primes[static_cast<size_t>(s * cols + c)] = static_cast<int64_t>(per_col);
          cfg.gguf_engram_offsets[static_cast<size_t>(s * cols + c)] = static_cast<int64_t>(run);
          run += per_col;
        }
      }
    }
    cfg.gguf_engram_multipliers =
        compute_hf_engram_multipliers(cfg.engram_layer_ids, cfg.engram_max_ngram_size, cfg.engram_compressed_vocab_size);
  }

  if (!cfg.validate(err)) return false;
  pack.config = std::move(cfg);
  pack.weight_manifest_sha256 = compute_weight_manifest_sha256(pack);

  if (verify_shard_sha256) {
    IncrementalSha256 set_sha;
    for (const auto& s : pack.shards) {
      set_sha.update(s.verified_sha256.data(), s.verified_sha256.size());
    }
    pack.shard_set_sha256 = set_sha.finish();
    pack.verified_pack = true;
    pack.shard_digests_verified = true;
  }

  *out_pack = std::move(pack);
  return true;
}

bool load_deepseek_pack_auto(const std::string& path_or_dir,
                             const ExpectedGgufPackPin* opt_pin,
                             bool allow_unverified,
                             GgufPack* out_pack,
                             std::string* err) {
  if (is_deepseek_safetensors_dir(path_or_dir)) {
    const bool need_sha = (opt_pin != nullptr) || !allow_unverified;
    if (!load_deepseek_safetensors_pack(path_or_dir, /*verify_shard_sha256=*/need_sha, out_pack, err)) {
      return false;
    }
    if (opt_pin != nullptr) {
      if (opt_pin->expected_schema != GgufSchemaKind::Unknown &&
          out_pack->config.schema_kind != opt_pin->expected_schema) {
        return fail(err, "Safetensors pack schema mismatch against ExpectedGgufPackPin " + opt_pin->pack_id);
      }
      if (opt_pin->expected_tensor_count > 0 && out_pack->tensors.size() != opt_pin->expected_tensor_count) {
        return fail(err, "Safetensors pack tensor_count mismatch against pin " + opt_pin->pack_id + " (got " +
                             std::to_string(out_pack->tensors.size()) + ", expected " +
                             std::to_string(opt_pin->expected_tensor_count) + ")");
      }
      if (!opt_pin->shards.empty()) {
        if (out_pack->shards.size() != opt_pin->shards.size()) {
          return fail(err, "Safetensors shard count mismatch against pin " + opt_pin->pack_id);
        }
        std::unordered_map<std::string, const GgufShardInfo*> by_name;
        for (const auto& sh : out_pack->shards) {
          by_name[fs::path(sh.path).filename().string()] = &sh;
        }
        for (const auto& ep : opt_pin->shards) {
          auto it = by_name.find(ep.filename);
          if (it == by_name.end()) {
            return fail(err, "Safetensors shard missing for pin " + opt_pin->pack_id + ": " + ep.filename);
          }
          if (ep.bytes > 0 && it->second->file_bytes != ep.bytes) {
            return fail(err, "Safetensors shard size mismatch for " + ep.filename);
          }
          if (!ep.sha256.empty() && it->second->verified_sha256 != ep.sha256) {
            return fail(err, "Safetensors shard sha256 mismatch for " + ep.filename);
          }
        }
      }
    }
    return true;
  }
  if (opt_pin != nullptr) {
    return load_verified_gguf_pack(path_or_dir, *opt_pin, out_pack, err);
  }
  if (allow_unverified) {
    return load_gguf_pack(path_or_dir, out_pack, err);
  }
  return fail(err, "GGUF pack requires ExpectedGgufPackPin or explicit allow_unverified=true");
}

bool write_synthetic_deepseek_safetensors_pack(const std::filesystem::path& output_dir,
                                               const DeepSeekV41Config& cfg_in,
                                               DeepSeekSyntheticSafetensorsProfile profile,
                                               int num_shards,
                                               uint32_t seed,
                                               GgufPack* out_pack,
                                               std::string* err) {
  DeepSeekV41Config cfg = cfg_in;
  cfg.architecture = "deepseek41";
  cfg.variant = DeepSeekVariant::BaseV41Flash;
  cfg.schema_kind = GgufSchemaKind::SchemaA_Engram;
  if (!cfg.validate(err)) return false;
  if (num_shards < 2) num_shards = 2;  // Keep Engram isolated on the last shard.

  std::error_code ec;
  fs::create_directories(output_dir, ec);
  if (ec) return fail(err, "Failed to create synthetic safetensors dir: " + output_dir.string());

  const int32_t n_eg_layers = static_cast<int32_t>(cfg.engram_layer_ids.size());
  const int32_t cols_per_layer = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
  if (cfg.gguf_engram_token_map.size() != static_cast<size_t>(cfg.vocab_size)) {
    cfg.gguf_engram_token_map.resize(static_cast<size_t>(cfg.vocab_size));
    for (int32_t v = 0; v < cfg.vocab_size; ++v) cfg.gguf_engram_token_map[static_cast<size_t>(v)] = v;
  }
  if (cfg.gguf_engram_multipliers.size() != static_cast<size_t>(n_eg_layers * cfg.engram_max_ngram_size)) {
    cfg.gguf_engram_multipliers = compute_hf_engram_multipliers(
        cfg.engram_layer_ids, cfg.engram_max_ngram_size,
        cfg.engram_compressed_vocab_size > 0 ? cfg.engram_compressed_vocab_size : cfg.vocab_size);
  }
  if (cfg.gguf_engram_primes.size() != static_cast<size_t>(n_eg_layers * cols_per_layer) ||
      cfg.gguf_engram_offsets.size() != static_cast<size_t>(n_eg_layers * cols_per_layer)) {
    cfg.gguf_engram_primes.assign(static_cast<size_t>(n_eg_layers * cols_per_layer), 1LL);
    cfg.gguf_engram_offsets.assign(static_cast<size_t>(n_eg_layers * cols_per_layer), 0LL);
    for (int32_t s = 0; s < n_eg_layers; ++s) {
      const uint64_t per_h = std::max<uint64_t>(1ULL, cfg.engram_num_embeddings[static_cast<size_t>(s)] / cols_per_layer);
      uint64_t running = 0;
      for (int32_t c = 0; c < cols_per_layer; ++c) {
        cfg.gguf_engram_primes[static_cast<size_t>(s * cols_per_layer + c)] = static_cast<int64_t>(per_h);
        cfg.gguf_engram_offsets[static_cast<size_t>(s * cols_per_layer + c)] = static_cast<int64_t>(running);
        running += per_h;
      }
    }
  }

  // Write config.json
  {
    nlohmann::json cj;
    cj["architectures"] = nlohmann::json::array({"DeepseekV41ForCausalLM"});
    cj["model_type"] = "deepseek_v41";
    cj["vocab_size"] = cfg.vocab_size;
    cj["hidden_size"] = cfg.hidden_size;
    cj["moe_intermediate_size"] = cfg.moe_intermediate_size;
    cj["num_hidden_layers"] = cfg.num_hidden_layers;
    cj["num_attention_heads"] = cfg.num_attention_heads;
    cj["num_key_value_heads"] = cfg.num_key_value_heads;
    cj["head_dim"] = cfg.head_dim;
    cj["qk_rope_head_dim"] = cfg.qk_rope_head_dim;
    cj["q_lora_rank"] = cfg.q_lora_rank;
    cj["o_lora_rank"] = cfg.o_lora_rank;
    cj["o_groups"] = cfg.o_groups;
    cj["swiglu_limit"] = cfg.swiglu_limit;
    cj["rms_norm_eps"] = cfg.rms_norm_eps;
    cj["max_position_embeddings"] = cfg.max_position_embeddings;
    cj["bos_token_id"] = cfg.bos_token_id;
    cj["eos_token_id"] = cfg.eos_token_id;
    cj["pad_token_id"] = cfg.pad_token_id;
    cj["image_token_id"] = cfg.image_token_id;
    cj["n_routed_experts"] = cfg.n_routed_experts;
    cj["n_shared_experts"] = cfg.n_shared_experts;
    cj["num_experts_per_tok"] = cfg.num_experts_per_tok;
    cj["scoring_func"] = cfg.scoring_func;
    cj["norm_topk_prob"] = cfg.norm_topk_prob;
    cj["routed_scaling_factor"] = cfg.routed_scaling_factor;
    cj["sliding_window"] = cfg.sliding_window;
    cj["compress_rope_theta"] = cfg.compress_rope_theta;
    cj["compress_ratios"] = cfg.compress_ratios;
    cj["kv_source_layer_ids"] = cfg.kv_source_layer_ids;
    cj["index_source_layer_ids"] = cfg.index_source_layer_ids;
    cj["index_n_heads"] = cfg.index_n_heads;
    cj["index_head_dim"] = cfg.index_head_dim;
    cj["index_topk"] = cfg.index_topk;
    cj["candidate_source_layer_id"] = cfg.candidate_source_layer_id;
    cj["candidate_topk_blocks"] = cfg.candidate_topk_blocks;
    cj["candidate_block_size"] = cfg.candidate_block_size;
    cj["rope_theta"] = cfg.yarn.theta;
    cj["original_seq_len"] = cfg.yarn.original_max_position_embeddings;
    cj["rope_factor"] = cfg.yarn.factor;
    cj["beta_fast"] = cfg.yarn.beta_fast;
    cj["beta_slow"] = cfg.yarn.beta_slow;
    cj["hc_mult"] = cfg.hc_mult;
    cj["hc_sinkhorn_iters"] = cfg.hc_sinkhorn_iters;
    cj["hc_eps"] = cfg.hc_eps;
    cj["engram_layer_ids"] = cfg.engram_layer_ids;
    cj["engram_num_embeddings"] = cfg.engram_num_embeddings;
    cj["engram_max_ngram_size"] = cfg.engram_max_ngram_size;
    cj["engram_vocab_size"] = cfg.engram_vocab_size;
    cj["engram_n_heads"] = cfg.engram_n_heads;
    cj["engram_head_dim"] = cfg.engram_head_dim;
    cj["engram_pad_token_id"] = cfg.engram_pad_token_id;
    cj["engram_compressed_vocab_size"] = cfg.engram_compressed_vocab_size;
    std::ofstream ofs(output_dir / "config.json", std::ios::binary | std::ios::trunc);
    ofs << cj.dump(2);
    if (!ofs) return fail(err, "Failed to write synthetic config.json");
  }
  // Write engram_hash_params.json so synthetic test packs match exact config params.
  {
    nlohmann::json eh;
    eh["multipliers"] = cfg.gguf_engram_multipliers;
    eh["primes"] = cfg.gguf_engram_primes;
    eh["offsets"] = cfg.gguf_engram_offsets;
    eh["token_map"] = cfg.gguf_engram_token_map;
    eh["pad_id"] = cfg.engram_pad_token_id;
    eh["compressed_vocab_size"] = cfg.engram_compressed_vocab_size;
    std::ofstream ofs(output_dir / "engram_hash_params.json", std::ios::binary | std::ios::trunc);
    ofs << eh.dump();
    if (!ofs) return fail(err, "Failed to write synthetic engram_hash_params.json");
  }

  using TensorEntry = std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<uint8_t>>;
  std::vector<std::vector<TensorEntry>> shard_tensors(static_cast<size_t>(num_shards));
  uint64_t rng = 0x51A7BEEF00000001ULL ^ static_cast<uint64_t>(seed);
  int non_engram_rr = 0;
  const int non_engram_shards = num_shards - 1;
  const int engram_shard = num_shards - 1;

  auto pick_shard = [&]() -> int {
    int s = non_engram_rr % non_engram_shards;
    ++non_engram_rr;
    return s;
  };

  auto add_bf16 = [&](int shard, const std::string& name, std::vector<uint64_t> shape, float scale, bool ones = false) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    std::vector<uint8_t> bytes(static_cast<size_t>(n) * 2ULL);
    for (uint64_t i = 0; i < n; ++i) {
      const uint16_t bf = f32_to_bf16_rne(ones ? 1.0f : rand_sym_st(rng, scale));
      bytes[2 * i] = static_cast<uint8_t>(bf & 0xFFU);
      bytes[2 * i + 1] = static_cast<uint8_t>(bf >> 8U);
    }
    shard_tensors[static_cast<size_t>(shard)].emplace_back(name, "BF16", std::move(shape), std::move(bytes));
  };

  auto add_f32 = [&](int shard, const std::string& name, std::vector<uint64_t> shape, float scale, bool zeros = false) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    std::vector<uint8_t> bytes(static_cast<size_t>(n) * 4ULL, 0U);
    if (!zeros) {
      for (uint64_t i = 0; i < n; ++i) {
        const float v = rand_sym_st(rng, scale);
        std::memcpy(bytes.data() + 4 * i, &v, 4);
      }
    }
    shard_tensors[static_cast<size_t>(shard)].emplace_back(name, "F32", std::move(shape), std::move(bytes));
  };

  // Quantizes a 2D [rows, cols] matrix as HF FP8 E4M3FN + [ceil(rows/32), cols/32] (or [rows, cols/32]) UE8M0.
  auto add_fp8 = [&](int shard, const std::string& base, uint64_t rows, uint64_t cols, float scale, bool row_scale) {
    std::vector<uint8_t> w(static_cast<size_t>(rows * cols));
    const uint64_t sc_rows = row_scale ? rows : (rows + 31ULL) / 32ULL;
    const uint64_t sc_cols = cols / 32ULL;
    std::vector<uint8_t> sc(static_cast<size_t>(sc_rows * sc_cols));
    for (uint64_t i = 0; i < sc.size(); ++i) {
      // Exponent in [120..125] => scale in [2^-7 .. 2^-2]
      sc[i] = static_cast<uint8_t>(120U + (splitmix64_st(rng) % 6ULL));
    }
    for (uint64_t i = 0; i < w.size(); ++i) {
      w[i] = encode_fp8_e4m3fn(rand_sym_st(rng, scale * 4.0f));
    }
    shard_tensors[static_cast<size_t>(shard)].emplace_back(
        base + ".weight", "F8_E4M3", std::vector<uint64_t>{rows, cols}, std::move(w));
    shard_tensors[static_cast<size_t>(shard)].emplace_back(
        base + ".scale", "F8_E8M0", std::vector<uint64_t>{sc_rows, sc_cols}, std::move(sc));
  };

  auto add_mxfp4 = [&](int shard, const std::string& base, uint64_t rows, uint64_t cols, const std::string& dt) {
    std::vector<uint8_t> w(static_cast<size_t>(rows * (cols / 2ULL)));
    std::vector<uint8_t> sc(static_cast<size_t>(rows * (cols / 32ULL)));
    for (auto& b : w) b = static_cast<uint8_t>(splitmix64_st(rng) & 0xFFU);
    for (auto& s : sc) s = static_cast<uint8_t>(120U + (splitmix64_st(rng) % 5ULL));
    shard_tensors[static_cast<size_t>(shard)].emplace_back(
        base + ".weight", dt, std::vector<uint64_t>{rows, cols / 2ULL}, std::move(w));
    shard_tensors[static_cast<size_t>(shard)].emplace_back(
        base + ".scale", "F8_E8M0", std::vector<uint64_t>{rows, cols / 32ULL}, std::move(sc));
  };

  auto add_nvfp4 = [&](int shard, const std::string& base, uint64_t rows, uint64_t cols) {
    std::vector<uint8_t> w(static_cast<size_t>(rows * (cols / 2ULL)));
    std::vector<uint8_t> sc(static_cast<size_t>(rows * (cols / 16ULL)));
    for (auto& b : w) b = static_cast<uint8_t>(splitmix64_st(rng) & 0xFFU);
    for (auto& s : sc) s = encode_fp8_e4m3fn(0.25f + 0.125f * static_cast<float>(splitmix64_st(rng) % 8ULL));
    const float s2 = 0.015625f * static_cast<float>(1ULL + (splitmix64_st(rng) % 4ULL));
    std::vector<uint8_t> s2_bytes(4);
    std::memcpy(s2_bytes.data(), &s2, 4);
    std::vector<uint8_t> in_sc(4);
    const float dummy_in = 1.0f;
    std::memcpy(in_sc.data(), &dummy_in, 4);
    shard_tensors[static_cast<size_t>(shard)].emplace_back(
        base + ".weight", "U8", std::vector<uint64_t>{rows, cols / 2ULL}, std::move(w));
    shard_tensors[static_cast<size_t>(shard)].emplace_back(
        base + ".weight_scale", "F8_E4M3", std::vector<uint64_t>{rows, cols / 16ULL}, std::move(sc));
    shard_tensors[static_cast<size_t>(shard)].emplace_back(
        base + ".weight_scale_2", "F32", std::vector<uint64_t>{}, std::move(s2_bytes));
    shard_tensors[static_cast<size_t>(shard)].emplace_back(
        base + ".input_scale", "F32", std::vector<uint64_t>{}, std::move(in_sc));
  };

  const uint64_t dim = static_cast<uint64_t>(cfg.hidden_size);
  const uint64_t hc = static_cast<uint64_t>(cfg.hc_mult);
  const uint64_t mix_hc = (2ULL + hc) * hc;
  const uint64_t nh = static_cast<uint64_t>(cfg.num_attention_heads);
  const uint64_t hd = static_cast<uint64_t>(cfg.head_dim);
  const uint64_t ql = static_cast<uint64_t>(cfg.q_lora_rank);
  const uint64_t og = static_cast<uint64_t>(cfg.o_groups);
  const uint64_t ol = static_cast<uint64_t>(cfg.o_lora_rank);
  const uint64_t group_in = (nh * hd) / og;
  const uint64_t inter = static_cast<uint64_t>(cfg.moe_intermediate_size);

  add_bf16(0, "embed.weight", {static_cast<uint64_t>(cfg.vocab_size), dim}, 0.08f);
  add_bf16(0, "norm.weight", {dim}, 1.0f, /*ones=*/true);
  add_bf16(0, "head.weight", {static_cast<uint64_t>(cfg.vocab_size), dim}, 0.05f);
  // Add dummy vision/MTP tensors to prove safe skipping during load.
  add_bf16(0, "vision.patch_embed.weight", {16, 16}, 0.05f);
  add_bf16(0, "mtp.0.norm.weight", {dim}, 1.0f, /*ones=*/true);

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const int sh = pick_shard();
    const std::string p = "layers." + std::to_string(l) + ".";
    add_bf16(sh, p + "attn_norm.weight", {dim}, 1.0f, true);
    add_fp8(sh, p + "attn.wq_a", ql, dim, 0.04f, false);
    add_bf16(sh, p + "attn.q_norm.weight", {ql}, 1.0f, true);
    add_fp8(sh, p + "attn.wq_b", nh * hd, ql, 0.04f, false);
    add_fp8(sh, p + "attn.wkv", hd, dim, 0.04f, false);
    add_bf16(sh, p + "attn.kv_norm.weight", {hd}, 1.0f, true);
    add_f32(sh, p + "attn.attn_sink", {nh}, 0.1f, false);
    add_fp8(sh, p + "attn.wo_a", og * ol, group_in, 0.04f, false);
    add_fp8(sh, p + "attn.wo_b", dim, og * ol, 0.04f, false);

    add_f32(sh, p + "hc_attn_fn", {mix_hc, hc * dim}, 0.03f, false);
    add_f32(sh, p + "hc_attn_base", {mix_hc}, 0.05f, false);
    add_f32(sh, p + "hc_attn_scale", {3}, 0.1f, false);
    add_f32(sh, p + "hc_ffn_fn", {mix_hc, hc * dim}, 0.03f, false);
    add_f32(sh, p + "hc_ffn_base", {mix_hc}, 0.05f, false);
    add_f32(sh, p + "hc_ffn_scale", {3}, 0.1f, false);

    add_bf16(sh, p + "ffn_norm.weight", {dim}, 1.0f, true);
    add_bf16(sh, p + "ffn.gate.weight", {static_cast<uint64_t>(cfg.n_routed_experts), dim}, 0.05f);
    add_f32(sh, p + "ffn.gate.bias", {static_cast<uint64_t>(cfg.n_routed_experts)}, 0.02f, false);
    add_f32(sh, p + "ffn.gate.bias_vl", {static_cast<uint64_t>(cfg.n_routed_experts)}, 0.02f, false);
    add_fp8(sh, p + "ffn.shared_experts.w1", inter, dim, 0.04f, false);
    add_fp8(sh, p + "ffn.shared_experts.w3", inter, dim, 0.04f, false);
    add_fp8(sh, p + "ffn.shared_experts.w2", dim, inter, 0.04f, false);

    if (cfg.is_kv_source_layer(l)) {
      add_bf16(sh, p + "attn.compressor.norm.weight", {hd}, 1.0f, true);
      add_bf16(sh, p + "attn.compressor.wkv.weight", {hd, dim}, 0.04f);
      add_bf16(sh, p + "attn.compressor.wgate.weight", {hd, dim}, 0.04f);
      add_bf16(sh, p + "attn.indexer.k_norm.weight", {static_cast<uint64_t>(cfg.index_head_dim)}, 1.0f, true);
      add_bf16(sh, p + "attn.indexer.wk.weight", {static_cast<uint64_t>(cfg.index_head_dim), hd}, 0.04f);
    }
    if (cfg.is_index_source_layer(l)) {
      add_fp8(sh, p + "attn.indexer.wq_b",
              static_cast<uint64_t>(cfg.index_n_heads) * static_cast<uint64_t>(cfg.index_head_dim), ql, 0.04f, false);
      add_bf16(sh, p + "attn.indexer.weights_proj.weight", {static_cast<uint64_t>(cfg.index_n_heads), dim}, 0.04f);
    }

    const int32_t eg_slot = cfg.engram_slot_index(l);
    if (eg_slot >= 0) {
      const uint64_t eg_in = static_cast<uint64_t>(cols_per_layer) * static_cast<uint64_t>(cfg.engram_head_dim);
      add_fp8(sh, p + "engram.wkv", (hc + 1ULL) * dim, eg_in, 0.04f, false);
      add_bf16(sh, p + "engram.q_weight", {hc, dim}, 1.0f, true);
      add_bf16(sh, p + "engram.k_weight", {hc, dim}, 1.0f, true);
      const uint64_t n_rows = cfg.engram_num_embeddings[static_cast<size_t>(eg_slot)];
      if (profile == DeepSeekSyntheticSafetensorsProfile::NvidiaNvfp4Mxfp4Engram) {
        add_mxfp4(engram_shard, p + "engram.embed", n_rows, static_cast<uint64_t>(cfg.engram_head_dim), "U8");
      } else {
        add_fp8(engram_shard, p + "engram.embed", n_rows, static_cast<uint64_t>(cfg.engram_head_dim), 0.05f, true);
      }
    }

    for (int32_t e = 0; e < cfg.n_routed_experts; ++e) {
      const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
      if (profile == DeepSeekSyntheticSafetensorsProfile::NvidiaNvfp4Mxfp4Engram) {
        add_nvfp4(sh, ep + "w1", inter, dim);
        add_nvfp4(sh, ep + "w3", inter, dim);
        add_nvfp4(sh, ep + "w2", dim, inter);
      } else {
        add_mxfp4(sh, ep + "w1", inter, dim, "I8");
        add_mxfp4(sh, ep + "w3", inter, dim, "I8");
        add_mxfp4(sh, ep + "w2", dim, inter, "I8");
      }
    }
  }

  // Write shard files and model.safetensors.index.json.
  nlohmann::json idx;
  idx["metadata"] = nlohmann::json::object();
  nlohmann::json wmap = nlohmann::json::object();
  uint64_t total_size = 0;
  for (int s = 0; s < num_shards; ++s) {
    std::ostringstream fname;
    fname << "model-" << std::setw(5) << std::setfill('0') << (s + 1)
          << "-of-" << std::setw(5) << std::setfill('0') << num_shards << ".safetensors";
    bool ok = false;
    write_shard_file(output_dir / fname.str(), shard_tensors[static_cast<size_t>(s)], err, &ok);
    if (!ok) return false;
    for (const auto& [name, dtype, shape, bytes] : shard_tensors[static_cast<size_t>(s)]) {
      wmap[name] = fname.str();
      total_size += static_cast<uint64_t>(bytes.size());
    }
  }
  idx["metadata"]["total_size"] = total_size;
  idx["weight_map"] = std::move(wmap);
  {
    std::ofstream ofs(output_dir / "model.safetensors.index.json", std::ios::binary | std::ios::trunc);
    ofs << idx.dump(2);
    if (!ofs) return fail(err, "Failed to write model.safetensors.index.json");
  }

  if (out_pack) {
    return load_deepseek_safetensors_pack(output_dir.string(), /*verify_shard_sha256=*/true, out_pack, err);
  }
  return true;
}

}  // namespace ingine::model::deepseek
