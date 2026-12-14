#include "model/deepseek/gguf_reader.h"

#include "engine/log.h"

#include <nlohmann/json.hpp>

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <regex>
#include <sstream>
#include <thread>
#include <unordered_set>

namespace ingine::model::deepseek {
namespace fs = std::filesystem;

namespace {

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

constexpr uint32_t kGgufMagic = 0x46554747U;  // "GGUF" little-endian
constexpr uint64_t kMaxStrLen = 16ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMaxArrLen = 4ULL * 1024ULL * 1024ULL;

// GGUF metadata value types.
enum GgufValType : uint32_t {
  GGUF_TYPE_UINT8 = 0,
  GGUF_TYPE_INT8 = 1,
  GGUF_TYPE_UINT16 = 2,
  GGUF_TYPE_INT16 = 3,
  GGUF_TYPE_UINT32 = 4,
  GGUF_TYPE_INT32 = 5,
  GGUF_TYPE_FLOAT32 = 6,
  GGUF_TYPE_BOOL = 7,
  GGUF_TYPE_STRING = 8,
  GGUF_TYPE_ARRAY = 9,
  GGUF_TYPE_UINT64 = 10,
  GGUF_TYPE_INT64 = 11,
  GGUF_TYPE_FLOAT64 = 12,
};

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

}  // namespace

void IncrementalSha256::compress(const uint8_t block[64]) {
  static constexpr uint32_t K[64] = {
      0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
      0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
      0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
      0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
      0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
      0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
      0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
      0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
      0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
      0xc67178f2U};
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
           (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
  uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
  for (int i = 0; i < 64; ++i) {
    uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + S1 + ch + K[i] + w[i];
    uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = S0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
  state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

void IncrementalSha256::update(const void* data_in, size_t len) {
  if (len == 0) return;
  const uint8_t* data = static_cast<const uint8_t*>(data_in);
  size_t rem = len;

  if (buf_len_ > 0) {
    const size_t take = std::min(rem, size_t(64) - buf_len_);
    std::memcpy(buf_ + buf_len_, data, take);
    buf_len_ += take;
    data += take;
    rem -= take;
    if (buf_len_ == 64) {
      compress(buf_);
      bitlen_ += 512;
      buf_len_ = 0;
    }
  }
  while (rem >= 64) {
    compress(data);
    bitlen_ += 512;
    data += 64;
    rem -= 64;
  }
  if (rem > 0) {
    std::memcpy(buf_, data, rem);
    buf_len_ = rem;
  }
}

std::string IncrementalSha256::finish() {
  uint64_t total_bits = bitlen_ + buf_len_ * 8ULL;
  buf_[buf_len_++] = 0x80U;
  if (buf_len_ > 56) {
    while (buf_len_ < 64) buf_[buf_len_++] = 0;
    compress(buf_);
    buf_len_ = 0;
  }
  while (buf_len_ < 56) buf_[buf_len_++] = 0;
  for (int i = 7; i >= 0; --i) buf_[buf_len_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFU);
  compress(buf_);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      out[i * 8 + j] = kHex[(state_[i] >> ((7 - j) * 4)) & 0xFU];
    }
  }
  return out;
}

namespace {

using Sha256Ctx = IncrementalSha256;

// Single-pass POSIX FD stream binding header parsing and full-file SHA-256 to one stable open file.
class FdStream {
 public:
  FdStream() = default;
  ~FdStream() { close_fd(); }
  FdStream(const FdStream&) = delete;
  FdStream& operator=(const FdStream&) = delete;

  bool open(const std::string& path, bool compute_sha, std::string* err) {
    close_fd();
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      return fail(err, "Cannot open GGUF file " + path + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
      int e = errno;
      ::close(fd);
      return fail(err, "Cannot fstat GGUF file " + path + ": " + std::strerror(e));
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) {
      ::close(fd);
      return fail(err, "Not a regular GGUF file: " + path);
    }
    fd_ = fd;
    path_ = path;
    fstat_size_ = static_cast<uint64_t>(st.st_size);
    hash_enabled_ = compute_sha;
    pos_ = 0;
    buf_pos_ = 0;
    buf_len_ = 0;
    total_fd_bytes_read_ = 0;
    eof_ = false;
    sha_ = Sha256Ctx{};
    buf_.resize(compute_sha ? (256ULL * 1024ULL) : (64ULL * 1024ULL));
    return true;
  }

  uint64_t fstat_size() const noexcept { return fstat_size_; }
  uint64_t pos() const noexcept { return pos_; }
  const std::string& path() const noexcept { return path_; }

  bool read_exact(void* dst, size_t n, std::string* err = nullptr) {
    if (n > fstat_size_ || pos_ > fstat_size_ - n) {
      if (err) *err = "Unexpected EOF in " + path_;
      return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    size_t copied = 0;
    while (copied < n) {
      if (buf_pos_ == buf_len_) {
        if (!refill(err)) return false;
        if (buf_len_ == 0) {
          if (err) *err = "Short read before declared size in " + path_;
          return false;
        }
      }
      const size_t avail = buf_len_ - buf_pos_;
      const size_t take = std::min(n - copied, avail);
      if (take > 0 && out != nullptr) {
        std::memcpy(out + copied, buf_.data() + buf_pos_, take);
      }
      buf_pos_ += take;
      pos_ += take;
      copied += take;
    }
    return true;
  }

  bool finish_full_hash(std::string* hex_out, uint64_t* total_bytes_out, std::string* err) {
    if (!hash_enabled_) {
      return fail(err, "Internal error: finish_full_hash called without hashing enabled");
    }
    if (fd_ < 0) {
      return fail(err, "Internal error: finish_full_hash called on closed fd");
    }
    // Bytes loaded into buf_[buf_pos_..buf_len_] were already fed to sha_ by refill().
    std::vector<uint8_t> drain(1024ULL * 1024ULL);
    while (!eof_) {
      ssize_t r = ::read(fd_, drain.data(), drain.size());
      if (r < 0) {
        if (errno == EINTR) continue;
        return fail(err, "Read error while hashing " + path_ + ": " + std::strerror(errno));
      }
      if (r == 0) {
        eof_ = true;
        break;
      }
      const uint64_t ur = static_cast<uint64_t>(r);
      if (total_fd_bytes_read_ > std::numeric_limits<uint64_t>::max() - ur) {
        return fail(err, "Byte count overflow while hashing " + path_);
      }
      total_fd_bytes_read_ += ur;
      sha_.update(drain.data(), static_cast<size_t>(ur));
    }

    struct stat st_end{};
    if (::fstat(fd_, &st_end) != 0) {
      return fail(err, "Post-read fstat failed for " + path_ + ": " + std::strerror(errno));
    }
    if (!S_ISREG(st_end.st_mode) || st_end.st_size < 0) {
      return fail(err, "Invalid file type after read for " + path_);
    }
    const uint64_t end_size = static_cast<uint64_t>(st_end.st_size);
    if (total_fd_bytes_read_ != fstat_size_ || end_size != total_fd_bytes_read_) {
      return fail(err, "File changed concurrently while reading/hashing " + path_ +
                           " (initial=" + std::to_string(fstat_size_) +
                           ", read=" + std::to_string(total_fd_bytes_read_) +
                           ", final=" + std::to_string(end_size) + ")");
    }
    if (hex_out) *hex_out = sha_.finish();
    if (total_bytes_out) *total_bytes_out = total_fd_bytes_read_;
    return true;
  }

 private:
  void close_fd() noexcept {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  bool refill(std::string* err) {
    buf_pos_ = 0;
    buf_len_ = 0;
    if (eof_) return true;
    while (true) {
      ssize_t r = ::read(fd_, buf_.data(), buf_.size());
      if (r < 0) {
        if (errno == EINTR) continue;
        if (err) *err = "Read error in " + path_ + ": " + std::strerror(errno);
        return false;
      }
      if (r == 0) {
        eof_ = true;
        buf_len_ = 0;
        return true;
      }
      buf_len_ = static_cast<size_t>(r);
      const uint64_t ur = static_cast<uint64_t>(r);
      if (total_fd_bytes_read_ > std::numeric_limits<uint64_t>::max() - ur) {
        if (err) *err = "Byte count overflow reading " + path_;
        return false;
      }
      total_fd_bytes_read_ += ur;
      if (hash_enabled_) {
        sha_.update(buf_.data(), buf_len_);
      }
      return true;
    }
  }

  int fd_ = -1;
  std::string path_;
  uint64_t fstat_size_ = 0;
  bool hash_enabled_ = false;
  uint64_t pos_ = 0;
  size_t buf_pos_ = 0;
  size_t buf_len_ = 0;
  uint64_t total_fd_bytes_read_ = 0;
  bool eof_ = false;
  Sha256Ctx sha_;
  std::vector<uint8_t> buf_;
};

template <typename T>
bool read_pod(FdStream& f, T* out) {
  return f.read_exact(out, sizeof(T));
}

bool read_gguf_str(FdStream& f, std::string* out) {
  uint64_t len = 0;
  if (!read_pod(f, &len) || len > kMaxStrLen) return false;
  if (len > f.fstat_size() || f.pos() > f.fstat_size() - len) return false;
  out->resize(static_cast<size_t>(len));
  return len == 0 || f.read_exact(out->data(), static_cast<size_t>(len));
}

bool read_scalar_into(FdStream& f, uint32_t vtype, GgufKvEntry* out) {
  switch (vtype) {
    case GGUF_TYPE_UINT8: {
      uint8_t v = 0;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Uint64;
      out->u64 = v;
      out->i64 = v;
      return true;
    }
    case GGUF_TYPE_INT8: {
      int8_t v = 0;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Int64;
      out->i64 = v;
      out->u64 = static_cast<uint64_t>(v);
      return true;
    }
    case GGUF_TYPE_UINT16: {
      uint16_t v = 0;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Uint64;
      out->u64 = v;
      out->i64 = v;
      return true;
    }
    case GGUF_TYPE_INT16: {
      int16_t v = 0;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Int64;
      out->i64 = v;
      out->u64 = static_cast<uint64_t>(v);
      return true;
    }
    case GGUF_TYPE_UINT32: {
      uint32_t v = 0;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Uint64;
      out->u64 = v;
      out->i64 = v;
      return true;
    }
    case GGUF_TYPE_INT32: {
      int32_t v = 0;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Int64;
      out->i64 = v;
      out->u64 = static_cast<uint64_t>(v);
      return true;
    }
    case GGUF_TYPE_FLOAT32: {
      float v = 0.0f;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Float64;
      out->f64 = v;
      return true;
    }
    case GGUF_TYPE_BOOL: {
      uint8_t v = 0;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Bool;
      out->b = (v != 0);
      return true;
    }
    case GGUF_TYPE_UINT64: {
      uint64_t v = 0;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Uint64;
      out->u64 = v;
      out->i64 = static_cast<int64_t>(v);
      return true;
    }
    case GGUF_TYPE_INT64: {
      int64_t v = 0;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Int64;
      out->i64 = v;
      out->u64 = static_cast<uint64_t>(v);
      return true;
    }
    case GGUF_TYPE_FLOAT64: {
      double v = 0.0;
      if (!read_pod(f, &v)) return false;
      out->kind = GgufKvEntry::Kind::Float64;
      out->f64 = v;
      return true;
    }
    case GGUF_TYPE_STRING: {
      out->kind = GgufKvEntry::Kind::String;
      return read_gguf_str(f, &out->str);
    }
    default:
      return false;
  }
}

bool read_kv_value(FdStream& f, uint32_t vtype, GgufKvEntry* out) {
  if (vtype != GGUF_TYPE_ARRAY) return read_scalar_into(f, vtype, out);

  uint32_t elem_type = 0;
  uint64_t arr_len = 0;
  if (!read_pod(f, &elem_type) || !read_pod(f, &arr_len)) return false;
  if (arr_len > kMaxArrLen) return false;
  const size_t initial_cap = static_cast<size_t>(std::min<uint64_t>(arr_len, 4096ULL));

  switch (elem_type) {
    case GGUF_TYPE_STRING: {
      out->kind = GgufKvEntry::Kind::StringArray;
      out->str_arr.reserve(initial_cap);
      for (uint64_t i = 0; i < arr_len; ++i) {
        std::string s;
        if (!read_gguf_str(f, &s)) return false;
        out->str_arr.push_back(std::move(s));
      }
      return true;
    }
    case GGUF_TYPE_FLOAT32:
    case GGUF_TYPE_FLOAT64: {
      out->kind = GgufKvEntry::Kind::Float64Array;
      out->f64_arr.reserve(initial_cap);
      for (uint64_t i = 0; i < arr_len; ++i) {
        GgufKvEntry tmp;
        if (!read_scalar_into(f, elem_type, &tmp)) return false;
        out->f64_arr.push_back(tmp.f64);
      }
      return true;
    }
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_BOOL: {
      out->kind = GgufKvEntry::Kind::Uint64Array;
      out->u64_arr.reserve(initial_cap);
      for (uint64_t i = 0; i < arr_len; ++i) {
        GgufKvEntry tmp;
        if (!read_scalar_into(f, elem_type, &tmp)) return false;
        out->u64_arr.push_back(tmp.kind == GgufKvEntry::Kind::Bool ? (tmp.b ? 1ULL : 0ULL) : tmp.u64);
      }
      return true;
    }
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_INT16:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_INT64: {
      out->kind = GgufKvEntry::Kind::Int64Array;
      out->i64_arr.reserve(initial_cap);
      for (uint64_t i = 0; i < arr_len; ++i) {
        GgufKvEntry tmp;
        if (!read_scalar_into(f, elem_type, &tmp)) return false;
        out->i64_arr.push_back(tmp.i64);
      }
      return true;
    }
    default:
      return false;
  }
}

const GgufKvEntry* find_kv(const std::unordered_map<std::string, GgufKvEntry>& kv,
                           const std::string& key) {
  auto it = kv.find(key);
  return it == kv.end() ? nullptr : &it->second;
}

bool get_i64(const std::unordered_map<std::string, GgufKvEntry>& kv,
             const std::string& key,
             int64_t* out) {
  const auto* e = find_kv(kv, key);
  if (!e) return false;
  if (e->kind == GgufKvEntry::Kind::Int64) { *out = e->i64; return true; }
  if (e->kind == GgufKvEntry::Kind::Uint64) { *out = static_cast<int64_t>(e->u64); return true; }
  return false;
}

bool get_f64(const std::unordered_map<std::string, GgufKvEntry>& kv,
             const std::string& key,
             double* out) {
  const auto* e = find_kv(kv, key);
  if (!e || e->kind != GgufKvEntry::Kind::Float64) return false;
  *out = e->f64;
  return true;
}

bool get_bool(const std::unordered_map<std::string, GgufKvEntry>& kv,
              const std::string& key,
              bool* out) {
  const auto* e = find_kv(kv, key);
  if (!e) return false;
  if (e->kind == GgufKvEntry::Kind::Bool) { *out = e->b; return true; }
  if (e->kind == GgufKvEntry::Kind::Uint64) { *out = (e->u64 != 0); return true; }
  return false;
}

bool get_str(const std::unordered_map<std::string, GgufKvEntry>& kv,
             const std::string& key,
             std::string* out) {
  const auto* e = find_kv(kv, key);
  if (!e || e->kind != GgufKvEntry::Kind::String) return false;
  *out = e->str;
  return true;
}

bool get_i64_vec(const std::unordered_map<std::string, GgufKvEntry>& kv,
                 const std::string& key,
                 std::vector<int64_t>* out) {
  const auto* e = find_kv(kv, key);
  if (!e) return false;
  if (e->kind == GgufKvEntry::Kind::Int64Array) { *out = e->i64_arr; return true; }
  if (e->kind == GgufKvEntry::Kind::Uint64Array) {
    out->clear();
    out->reserve(e->u64_arr.size());
    for (uint64_t u : e->u64_arr) out->push_back(static_cast<int64_t>(u));
    return true;
  }
  return false;
}

std::vector<int32_t> to_i32_vec(const std::vector<int64_t>& src) {
  std::vector<int32_t> out;
  out.reserve(src.size());
  for (int64_t v : src) out.push_back(static_cast<int32_t>(v));
  return out;
}

void read_i32_kv(const std::unordered_map<std::string, GgufKvEntry>& kv,
                 const std::string& key,
                 int32_t* dst) {
  int64_t v = 0;
  if (get_i64(kv, key, &v)) *dst = static_cast<int32_t>(v);
}

void read_u32_kv(const std::unordered_map<std::string, GgufKvEntry>& kv,
                 const std::string& key,
                 uint32_t* dst) {
  int64_t v = 0;
  if (get_i64(kv, key, &v) && v >= 0) *dst = static_cast<uint32_t>(v);
}

void read_f32_kv(const std::unordered_map<std::string, GgufKvEntry>& kv,
                 const std::string& key,
                 float* dst) {
  double v = 0.0;
  if (get_f64(kv, key, &v)) *dst = static_cast<float>(v);
}

bool apply_gguf_kv(const GgufPack& pack, DeepSeekV41Config* cfg, std::string* err) {
  const auto& kv = pack.kv;
  std::string arch;
  if (!get_str(kv, "general.architecture", &arch)) {
    return fail(err, "GGUF missing general.architecture");
  }
  *cfg = DeepSeekV41Config::default_base();
  cfg->architecture = arch;
  if (arch == "deepseek41") {
    cfg->variant = DeepSeekVariant::BaseV41Flash;
  } else if (arch == "dflash") {
    cfg->variant = DeepSeekVariant::DSparkMtp;
  } else {
    return fail(err, "Unsupported DeepSeek GGUF architecture: " + arch);
  }

  std::string gen_name;
  if (get_str(kv, "general.name", &gen_name)) {
    if (gen_name.find("abliterated") != std::string::npos ||
        gen_name.find("Abliterated") != std::string::npos) {
      cfg->abliterated = true;
    }
  }

  const std::string p = arch + ".";
  read_u32_kv(kv, p + "context_length", &cfg->max_position_embeddings);
  read_i32_kv(kv, p + "embedding_length", &cfg->hidden_size);
  read_i32_kv(kv, p + "block_count", &cfg->num_hidden_layers);
  read_i32_kv(kv, p + "attention.head_count", &cfg->num_attention_heads);
  read_i32_kv(kv, p + "attention.head_count_kv", &cfg->num_key_value_heads);
  read_i32_kv(kv, p + "attention.key_length", &cfg->head_dim);
  read_i32_kv(kv, p + "attention.q_lora_rank", &cfg->q_lora_rank);
  read_i32_kv(kv, p + "attention.output_lora_rank", &cfg->o_lora_rank);
  read_i32_kv(kv, p + "attention.output_group_count", &cfg->o_groups);
  read_i32_kv(kv, p + "attention.sliding_window", &cfg->sliding_window);
  read_f32_kv(kv, p + "attention.compress_rope_freq_base", &cfg->compress_rope_theta);
  read_i32_kv(kv, p + "attention.indexer.head_count", &cfg->index_n_heads);
  read_i32_kv(kv, p + "attention.indexer.key_length", &cfg->index_head_dim);
  read_i32_kv(kv, p + "attention.indexer.top_k", &cfg->index_topk);
  read_i32_kv(kv, p + "attention.indexer.candidate_source_layer", &cfg->candidate_source_layer_id);
  read_i32_kv(kv, p + "attention.indexer.candidate_top_k_blocks", &cfg->candidate_topk_blocks);
  read_i32_kv(kv, p + "attention.indexer.candidate_block_size", &cfg->candidate_block_size);

  double rms_eps = 0.0;
  if (get_f64(kv, p + "attention.layer_norm_rms_epsilon", &rms_eps)) cfg->rms_norm_eps = rms_eps;

  read_i32_kv(kv, p + "rope.dimension_count", &cfg->qk_rope_head_dim);
  read_f32_kv(kv, p + "rope.freq_base", &cfg->yarn.theta);
  read_f32_kv(kv, p + "rope.scaling.factor", &cfg->yarn.factor);
  read_u32_kv(kv, p + "rope.scaling.original_context_length",
              &cfg->yarn.original_max_position_embeddings);
  read_f32_kv(kv, p + "rope.scaling.yarn_beta_fast", &cfg->yarn.beta_fast);
  read_f32_kv(kv, p + "rope.scaling.yarn_beta_slow", &cfg->yarn.beta_slow);
  get_str(kv, p + "rope.scaling.type", &cfg->yarn.type);

  read_i32_kv(kv, p + "expert_count", cfg->variant == DeepSeekVariant::DSparkMtp
                                            ? &cfg->dspark_n_routed_experts
                                            : &cfg->n_routed_experts);
  read_i32_kv(kv, p + "expert_used_count", cfg->variant == DeepSeekVariant::DSparkMtp
                                                 ? &cfg->dspark_num_experts_per_tok
                                                 : &cfg->num_experts_per_tok);
  read_i32_kv(kv, p + "expert_shared_count", &cfg->n_shared_experts);
  read_i32_kv(kv, p + "expert_feed_forward_length", &cfg->moe_intermediate_size);
  read_i32_kv(kv, p + "expert_gating_func", &cfg->expert_gating_func);
  get_bool(kv, p + "expert_weights_norm", &cfg->norm_topk_prob);
  read_f32_kv(kv, p + "expert_weights_scale", &cfg->routed_scaling_factor);

  read_i32_kv(kv, p + "hyper_connection.count", &cfg->hc_mult);
  read_i32_kv(kv, p + "hyper_connection.sinkhorn_iterations", &cfg->hc_sinkhorn_iters);
  read_f32_kv(kv, p + "hyper_connection.epsilon", &cfg->hc_eps);

  std::vector<int64_t> tmp_arr;
  if (get_i64_vec(kv, p + "attention.compress_ratios", &tmp_arr)) {
    cfg->compress_ratios = to_i32_vec(tmp_arr);
  }
  if (get_i64_vec(kv, p + "attention.kv_source_layers", &tmp_arr)) {
    cfg->kv_source_layer_ids = to_i32_vec(tmp_arr);
  }
  if (get_i64_vec(kv, p + "attention.indexer.source_layers", &tmp_arr)) {
    cfg->index_source_layer_ids = to_i32_vec(tmp_arr);
  }
  if (auto* tm = find_kv(kv, p + "swiglu_clamp_exp");
      tm && tm->kind == GgufKvEntry::Kind::Float64Array && !tm->f64_arr.empty()) {
    cfg->swiglu_limit = static_cast<float>(tm->f64_arr[0]);
  }

  if (cfg->variant == DeepSeekVariant::DSparkMtp) {
    read_i32_kv(kv, p + "block_size", &cfg->dspark_block_size);
    if (get_i64_vec(kv, p + "target_layers", &tmp_arr)) {
      cfg->dspark_target_layer_ids = to_i32_vec(tmp_arr);
    }
    return cfg->validate(err);
  }

  // Schema detection: Schema A (deepseek41.engram.*) vs Schema B (deepseek41.ple.*).
  if (find_kv(kv, p + "ple.layers") != nullptr ||
      pack.find_tensor("per_layer_token_embd.weight") != nullptr) {
    cfg->schema_kind = GgufSchemaKind::SchemaB_Ple;
    if (get_i64_vec(kv, p + "ple.layers", &tmp_arr)) cfg->engram_layer_ids = to_i32_vec(tmp_arr);
    read_i32_kv(kv, p + "ple.ngram_size", &cfg->engram_max_ngram_size);
    read_i32_kv(kv, p + "ple.heads_per_ngram", &cfg->engram_n_heads);
    read_i32_kv(kv, p + "embedding_length_per_layer_input", &cfg->engram_head_dim);
    read_i32_kv(kv, p + "engram.pad_token_id", &cfg->engram_pad_token_id);
    read_i32_kv(kv, p + "engram.pad_id", &cfg->engram_pad_token_id);
    get_i64_vec(kv, p + "ple.layer_multipliers", &cfg->gguf_engram_multipliers);
    get_i64_vec(kv, p + "ple.head_vocab_sizes", &cfg->gguf_engram_primes);
    get_i64_vec(kv, p + "ple.head_offsets", &cfg->gguf_engram_offsets);
  } else if (find_kv(kv, p + "engram.layer_ids") != nullptr ||
             find_kv(kv, p + "engram.multipliers") != nullptr) {
    cfg->schema_kind = GgufSchemaKind::SchemaA_Engram;
    if (get_i64_vec(kv, p + "engram.layer_ids", &tmp_arr)) {
      cfg->engram_layer_ids = to_i32_vec(tmp_arr);
    }
    read_i32_kv(kv, p + "engram.max_ngram_size", &cfg->engram_max_ngram_size);
    read_i32_kv(kv, p + "engram.head_count", &cfg->engram_n_heads);
    read_i32_kv(kv, p + "engram.key_length", &cfg->engram_head_dim);
    read_i32_kv(kv, p + "engram.pad_id", &cfg->engram_pad_token_id);
    read_i32_kv(kv, p + "engram.pad_token_id", &cfg->engram_pad_token_id);
    get_i64_vec(kv, p + "engram.multipliers", &cfg->gguf_engram_multipliers);
    get_i64_vec(kv, p + "engram.primes", &cfg->gguf_engram_primes);
    get_i64_vec(kv, p + "engram.offsets", &cfg->gguf_engram_offsets);
  } else {
    cfg->schema_kind = GgufSchemaKind::Unknown;
  }

  if (get_i64_vec(kv, p + "engram.token_map", &tmp_arr)) {
    cfg->gguf_engram_token_map = to_i32_vec(tmp_arr);
    cfg->vocab_size = static_cast<int32_t>(cfg->gguf_engram_token_map.size());
    int32_t max_cid = -1;
    for (int32_t c : cfg->gguf_engram_token_map) max_cid = std::max(max_cid, c);
    if (max_cid >= 0) cfg->engram_compressed_vocab_size = max_cid + 1;
  }

  // Extract engram embedding table dimensions directly from tensor headers if present.
  if (cfg->schema_kind == GgufSchemaKind::SchemaA_Engram && !cfg->engram_layer_ids.empty()) {
    std::vector<uint64_t> counts;
    for (int32_t lid : cfg->engram_layer_ids) {
      const auto* t = pack.find_tensor("blk." + std::to_string(lid) + ".engram_embd.weight");
      if (t && t->dims.size() >= 2) counts.push_back(t->dims[1]);
    }
    if (counts.size() == cfg->engram_layer_ids.size()) {
      cfg->engram_num_embeddings = std::move(counts);
    }
  } else if (cfg->schema_kind == GgufSchemaKind::SchemaB_Ple &&
             cfg->gguf_engram_primes.size() >= 24 && !cfg->engram_layer_ids.empty()) {
    const size_t cols_per_layer =
        static_cast<size_t>(cfg->engram_max_ngram_size - 1) * static_cast<size_t>(cfg->engram_n_heads);
    if (cfg->gguf_engram_primes.size() == cfg->engram_layer_ids.size() * cols_per_layer) {
      cfg->engram_num_embeddings.clear();
      for (size_t li = 0; li < cfg->engram_layer_ids.size(); ++li) {
        uint64_t sum = 0;
        for (size_t c = 0; c < cols_per_layer; ++c) {
          sum += static_cast<uint64_t>(cfg->gguf_engram_primes[li * cols_per_layer + c]);
        }
        cfg->engram_num_embeddings.push_back(sum);
      }
    }
  }

  return cfg->validate(err);
}

bool normalize_sha256_hex(const std::string& in, std::string* out) {
  if (in.size() != 64) return false;
  std::string lower(64, '0');
  bool any_nonzero = false;
  for (size_t i = 0; i < 64; ++i) {
    unsigned char c = static_cast<unsigned char>(in[i]);
    if (!std::isxdigit(c)) return false;
    char lc = static_cast<char>(std::tolower(c));
    if (lc != '0') any_nonzero = true;
    lower[i] = lc;
  }
  if (!any_nonzero) return false;
  *out = std::move(lower);
  return true;
}

bool is_plain_filename(const std::string& s) {
  if (s.empty() || s == "." || s == "..") return false;
  if (s.find('/') != std::string::npos || s.find('\\') != std::string::npos) return false;
  return fs::path(s).filename().string() == s;
}

template <typename T>
void sha_mix_pod(Sha256Ctx* ctx, const T& val) {
  ctx->update(reinterpret_cast<const uint8_t*>(&val), sizeof(T));
}

void sha_mix_str(Sha256Ctx* ctx, const std::string& s) {
  const uint64_t len = static_cast<uint64_t>(s.size());
  sha_mix_pod(ctx, len);
  if (len > 0) ctx->update(reinterpret_cast<const uint8_t*>(s.data()), static_cast<size_t>(len));
}

bool bits_equal_f32(float a, float b) {
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

bool bits_equal_f64(double a, double b) {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

bool kv_entry_equals(const GgufKvEntry& a, const GgufKvEntry& b) {
  if (a.kind != b.kind) return false;
  switch (a.kind) {
    case GgufKvEntry::Kind::Uint64: return a.u64 == b.u64;
    case GgufKvEntry::Kind::Int64: return a.i64 == b.i64;
    case GgufKvEntry::Kind::Float64: return bits_equal_f64(a.f64, b.f64);
    case GgufKvEntry::Kind::Bool: return a.b == b.b;
    case GgufKvEntry::Kind::String: return a.str == b.str;
    case GgufKvEntry::Kind::Uint64Array: return a.u64_arr == b.u64_arr;
    case GgufKvEntry::Kind::Int64Array: return a.i64_arr == b.i64_arr;
    case GgufKvEntry::Kind::Float64Array:
      if (a.f64_arr.size() != b.f64_arr.size()) return false;
      for (size_t i = 0; i < a.f64_arr.size(); ++i) {
        if (!bits_equal_f64(a.f64_arr[i], b.f64_arr[i])) return false;
      }
      return true;
    case GgufKvEntry::Kind::StringArray: return a.str_arr == b.str_arr;
  }
  return false;
}

bool kv_map_equals(const std::unordered_map<std::string, GgufKvEntry>& a,
                   const std::unordered_map<std::string, GgufKvEntry>& b) {
  if (a.size() != b.size()) return false;
  for (const auto& [k, v] : a) {
    auto it = b.find(k);
    if (it == b.end() || !kv_entry_equals(v, it->second)) return false;
  }
  return true;
}

bool config_equals(const DeepSeekV41Config& a, const DeepSeekV41Config& b) {
  return a.architecture == b.architecture && a.schema_kind == b.schema_kind &&
         a.variant == b.variant && a.abliterated == b.abliterated &&
         a.vocab_size == b.vocab_size && a.hidden_size == b.hidden_size &&
         a.moe_intermediate_size == b.moe_intermediate_size &&
         a.num_hidden_layers == b.num_hidden_layers &&
         a.num_attention_heads == b.num_attention_heads &&
         a.num_key_value_heads == b.num_key_value_heads && a.head_dim == b.head_dim &&
         a.qk_rope_head_dim == b.qk_rope_head_dim && a.q_lora_rank == b.q_lora_rank &&
         a.o_lora_rank == b.o_lora_rank && a.o_groups == b.o_groups &&
         bits_equal_f32(a.swiglu_limit, b.swiglu_limit) &&
         bits_equal_f64(a.rms_norm_eps, b.rms_norm_eps) &&
         a.max_position_embeddings == b.max_position_embeddings &&
         a.bos_token_id == b.bos_token_id && a.eos_token_id == b.eos_token_id &&
         a.pad_token_id == b.pad_token_id && a.image_token_id == b.image_token_id &&
         a.n_routed_experts == b.n_routed_experts &&
         a.n_shared_experts == b.n_shared_experts &&
         a.num_experts_per_tok == b.num_experts_per_tok &&
         a.scoring_func == b.scoring_func &&
         a.expert_gating_func == b.expert_gating_func &&
         a.norm_topk_prob == b.norm_topk_prob &&
         bits_equal_f32(a.routed_scaling_factor, b.routed_scaling_factor) &&
         a.sliding_window == b.sliding_window &&
         bits_equal_f32(a.compress_rope_theta, b.compress_rope_theta) &&
         a.yarn.type == b.yarn.type && bits_equal_f32(a.yarn.theta, b.yarn.theta) &&
         bits_equal_f32(a.yarn.factor, b.yarn.factor) &&
         bits_equal_f32(a.yarn.beta_fast, b.yarn.beta_fast) &&
         bits_equal_f32(a.yarn.beta_slow, b.yarn.beta_slow) &&
         a.yarn.original_max_position_embeddings == b.yarn.original_max_position_embeddings &&
         a.compress_ratios == b.compress_ratios &&
         a.kv_source_layer_ids == b.kv_source_layer_ids &&
         a.index_source_layer_ids == b.index_source_layer_ids &&
         a.index_n_heads == b.index_n_heads && a.index_head_dim == b.index_head_dim &&
         a.index_topk == b.index_topk &&
         a.candidate_source_layer_id == b.candidate_source_layer_id &&
         a.candidate_topk_blocks == b.candidate_topk_blocks &&
         a.candidate_block_size == b.candidate_block_size && a.hc_mult == b.hc_mult &&
         a.hc_sinkhorn_iters == b.hc_sinkhorn_iters && bits_equal_f32(a.hc_eps, b.hc_eps) &&
         a.engram_layer_ids == b.engram_layer_ids &&
         a.engram_num_embeddings == b.engram_num_embeddings &&
         a.engram_max_ngram_size == b.engram_max_ngram_size &&
         a.engram_vocab_size == b.engram_vocab_size &&
         a.engram_n_heads == b.engram_n_heads && a.engram_head_dim == b.engram_head_dim &&
         a.engram_pad_token_id == b.engram_pad_token_id &&
         a.engram_compressed_vocab_size == b.engram_compressed_vocab_size &&
         a.num_nextn_predict_layers == b.num_nextn_predict_layers &&
         a.dspark_block_size == b.dspark_block_size &&
         a.dspark_noise_token_id == b.dspark_noise_token_id &&
         a.dspark_target_layer_ids == b.dspark_target_layer_ids &&
         a.dspark_markov_rank == b.dspark_markov_rank &&
         a.dspark_n_routed_experts == b.dspark_n_routed_experts &&
         a.dspark_num_experts_per_tok == b.dspark_num_experts_per_tok &&
         a.gguf_engram_multipliers == b.gguf_engram_multipliers &&
         a.gguf_engram_primes == b.gguf_engram_primes &&
         a.gguf_engram_offsets == b.gguf_engram_offsets &&
         a.gguf_engram_token_map == b.gguf_engram_token_map;
}

bool pack_metadata_equals(const GgufPack& a, const GgufPack& b) {
  if (a.shards.size() != b.shards.size() || a.tensors.size() != b.tensors.size()) return false;
  for (size_t i = 0; i < a.shards.size(); ++i) {
    const auto& sa = a.shards[i];
    const auto& sb = b.shards[i];
    if (sa.path != sb.path || sa.version != sb.version || sa.tensor_count != sb.tensor_count ||
        sa.kv_count != sb.kv_count || sa.alignment != sb.alignment ||
        sa.data_offset != sb.data_offset || sa.file_bytes != sb.file_bytes ||
        sa.split_no != sb.split_no || sa.split_count != sb.split_count ||
        sa.split_tensors_count != sb.split_tensors_count) {
      return false;
    }
  }
  for (size_t i = 0; i < a.tensors.size(); ++i) {
    const auto& ta = a.tensors[i];
    const auto& tb = b.tensors[i];
    if (ta.name != tb.name || ta.dims != tb.dims || ta.type != tb.type ||
        ta.shard_index != tb.shard_index || ta.relative_offset != tb.relative_offset ||
        ta.file_data_offset != tb.file_data_offset || ta.byte_size != tb.byte_size) {
      return false;
    }
  }
  if (a.tensor_index != b.tensor_index) return false;
  if (a.chat_template != b.chat_template) return false;
  if (!kv_map_equals(a.kv, b.kv)) return false;
  return config_equals(a.config, b.config);
}

struct NormExpectedShard {
  uint64_t bytes = 0;
  std::string sha256;
};

bool validate_expected_pack_pin(const ExpectedGgufPackPin& pin,
                                std::unordered_map<std::string, NormExpectedShard>* out_map,
                                std::string* err) {
  if (pin.expected_variant != DeepSeekVariant::BaseV41Flash &&
      pin.expected_variant != DeepSeekVariant::DSparkMtp) {
    return fail(err, "Expected pin requires explicit BaseV41Flash or DSparkMtp variant");
  }
  if (pin.expected_tensor_count == 0) {
    return fail(err, "Expected pin requires positive expected_tensor_count");
  }
  if (pin.expected_variant == DeepSeekVariant::BaseV41Flash) {
    if (pin.expected_schema != GgufSchemaKind::SchemaA_Engram &&
        pin.expected_schema != GgufSchemaKind::SchemaB_Ple) {
      return fail(err, "BaseV41Flash expected pin requires explicit SchemaA_Engram or SchemaB_Ple");
    }
  } else {
    if (pin.expected_schema != GgufSchemaKind::Unknown) {
      return fail(err, "DSparkMtp expected pin must not specify base Engram/PLE schema");
    }
  }
  if (pin.shards.empty()) {
    return fail(err, "Expected pin shard list must not be empty");
  }

  std::unordered_map<std::string, NormExpectedShard> local_map;
  local_map.reserve(pin.shards.size());
  for (const auto& es : pin.shards) {
    if (!is_plain_filename(es.filename)) {
      return fail(err, "Expected pin shard filename must be a plain filename: " + es.filename);
    }
    if (es.bytes == 0) {
      return fail(err, "Expected pin shard requires positive byte count: " + es.filename);
    }
    std::string norm_sha;
    if (!normalize_sha256_hex(es.sha256, &norm_sha)) {
      return fail(err, "Expected pin shard has invalid or zero SHA-256: " + es.filename);
    }
    if (!local_map.emplace(es.filename, NormExpectedShard{es.bytes, std::move(norm_sha)}).second) {
      return fail(err, "Expected pin contains duplicate shard filename: " + es.filename);
    }
  }
  if (out_map) *out_map = std::move(local_map);
  return true;
}

bool parse_gguf_shard_fd(const std::string& path,
                         uint32_t shard_index,
                         bool compute_sha,
                         uint64_t expected_bytes_opt,
                         GgufShardInfo* out_shard,
                         std::unordered_map<std::string, GgufKvEntry>* out_kv,
                         std::vector<GgufTensorInfo>* out_tensors,
                         std::string* err) {
  if (!out_shard) return fail(err, "parse_gguf_shard_fd: null out_shard");

  FdStream stream;
  if (!stream.open(path, compute_sha, err)) return false;
  const uint64_t fsize = stream.fstat_size();
  if (expected_bytes_opt > 0 && fsize != expected_bytes_opt) {
    return fail(err, "Byte size mismatch for " + fs::path(path).filename().string() +
                         " (got " + std::to_string(fsize) + ", expected " +
                         std::to_string(expected_bytes_opt) + ")");
  }

  uint32_t magic = 0;
  uint32_t version = 0;
  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;
  if (!read_pod(stream, &magic) || magic != kGgufMagic) {
    return fail(err, "Invalid GGUF magic in " + path);
  }
  if (!read_pod(stream, &version) || version < 2 || version > 3) {
    return fail(err, "Unsupported GGUF version in " + path);
  }
  if (!read_pod(stream, &n_tensors) || !read_pod(stream, &n_kv)) {
    return fail(err, "Truncated GGUF header in " + path);
  }
  if (n_tensors > 1000000ULL || n_kv > 1000000ULL) {
    return fail(err, "Unreasonable GGUF counts in " + path);
  }

  GgufShardInfo shard;
  shard.path = path;
  shard.version = version;
  shard.tensor_count = n_tensors;
  shard.kv_count = n_kv;
  shard.file_bytes = fsize;

  std::unordered_map<std::string, GgufKvEntry> local_kv;
  local_kv.reserve(static_cast<size_t>(std::min<uint64_t>(n_kv, 4096ULL)));
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string k;
    uint32_t vtype = 0;
    if (!read_gguf_str(stream, &k) || !read_pod(stream, &vtype)) {
      return fail(err, "Truncated GGUF KV key in " + path);
    }
    GgufKvEntry val;
    if (!read_kv_value(stream, vtype, &val)) {
      return fail(err, "Invalid GGUF KV value for '" + k + "' in " + path);
    }
    if (!local_kv.emplace(std::move(k), std::move(val)).second) {
      return fail(err, "Duplicate GGUF KV key in " + path);
    }
  }

  int64_t align_i64 = 32;
  if (get_i64(local_kv, "general.alignment", &align_i64)) {
    if (align_i64 <= 0 || align_i64 > static_cast<int64_t>(1ULL << 20) ||
        (align_i64 & (align_i64 - 1)) != 0) {
      return fail(err, "Invalid general.alignment in " + path);
    }
    shard.alignment = static_cast<uint32_t>(align_i64);
  }
  get_i64(local_kv, "split.no", &shard.split_no);
  get_i64(local_kv, "split.count", &shard.split_count);
  get_i64(local_kv, "split.tensors.count", &shard.split_tensors_count);

  std::vector<GgufTensorInfo> local_tensors;
  local_tensors.reserve(static_cast<size_t>(std::min<uint64_t>(n_tensors, 4096ULL)));
  for (uint64_t i = 0; i < n_tensors; ++i) {
    GgufTensorInfo ti;
    uint32_t n_dims = 0;
    uint32_t raw_type = 0;
    if (!read_gguf_str(stream, &ti.name) || !read_pod(stream, &n_dims) || n_dims == 0 ||
        n_dims > 8) {
      return fail(err, "Invalid tensor descriptor in " + path);
    }
    ti.dims.resize(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) {
      if (!read_pod(stream, &ti.dims[d])) return fail(err, "Truncated tensor dims in " + path);
    }
    if (!read_pod(stream, &raw_type) || !read_pod(stream, &ti.relative_offset)) {
      return fail(err, "Truncated tensor type/offset in " + path);
    }
    ti.type = static_cast<GgmlType>(raw_type);
    ti.shard_index = shard_index;
    bool ok_bytes = false;
    ti.byte_size = compute_tensor_bytes(ti.type, ti.dims, &ok_bytes);
    if (!ok_bytes) {
      return fail(err, "Unsupported or invalid GGML type/dims for tensor " + ti.name);
    }
    local_tensors.push_back(std::move(ti));
  }

  const uint64_t cur = stream.pos();
  const uint64_t align_mask = static_cast<uint64_t>(shard.alignment) - 1ULL;
  if (cur > fsize || cur > std::numeric_limits<uint64_t>::max() - align_mask) {
    return fail(err, "Header offset overflow in " + path);
  }
  shard.data_offset = (cur + align_mask) & ~align_mask;
  if (shard.data_offset > fsize) {
    return fail(err, "GGUF data_offset extends past EOF in " + path);
  }

  for (auto& ti : local_tensors) {
    if (ti.relative_offset > fsize - shard.data_offset ||
        ti.byte_size > fsize - (shard.data_offset + ti.relative_offset)) {
      return fail(err, "Tensor extends past EOF: " + ti.name + " in " + path);
    }
    ti.file_data_offset = shard.data_offset + ti.relative_offset;
  }

  if (compute_sha) {
    uint64_t hashed_bytes = 0;
    if (!stream.finish_full_hash(&shard.verified_sha256, &hashed_bytes, err)) {
      return false;
    }
    if (hashed_bytes != shard.file_bytes) {
      return fail(err, "Hashed byte count mismatch in " + path);
    }
  }

  *out_shard = std::move(shard);
  if (out_kv) {
    for (auto& [k, v] : local_kv) out_kv->emplace(k, std::move(v));
  }
  if (out_tensors) {
    for (auto& t : local_tensors) out_tensors->push_back(std::move(t));
  }
  return true;
}

bool build_gguf_pack_from_paths(const std::vector<std::string>& paths,
                                const ExpectedGgufPackPin* pin_opt,
                                GgufPack* out_pack,
                                std::string* err) {
  if (paths.empty()) return fail(err, "build_gguf_pack_from_paths: empty paths");

  std::unordered_map<std::string, NormExpectedShard> expected_by_name;
  std::vector<NormExpectedShard> expected_ordered;
  if (pin_opt) {
    if (!validate_expected_pack_pin(*pin_opt, &expected_by_name, err)) return false;
    if (paths.size() != pin_opt->shards.size()) {
      return fail(err, "verify: shard count mismatch (" + std::to_string(paths.size()) +
                           " vs expected " + std::to_string(pin_opt->shards.size()) + ")");
    }
    expected_ordered.reserve(paths.size());
    std::unordered_set<std::string> seen;
    seen.reserve(paths.size());
    for (const auto& p : paths) {
      const std::string fname = fs::path(p).filename().string();
      auto it = expected_by_name.find(fname);
      if (it == expected_by_name.end()) {
        return fail(err, "verify: unexpected shard filename " + fname);
      }
      if (!seen.insert(fname).second) {
        return fail(err, "verify: duplicate shard filename " + fname);
      }
      expected_ordered.push_back(it->second);
    }
  }

  GgufPack pack;
  pack.shards.reserve(paths.size());
  int64_t expected_split_count = -1;
  int64_t expected_total_tensors = -1;
  const bool multi_shard = paths.size() > 1;

  std::vector<GgufShardInfo> parsed_shards(paths.size());
  std::vector<std::vector<GgufTensorInfo>> parsed_tensors(paths.size());

  if (pin_opt && paths.size() > 1) {
    const size_t n_shards = paths.size();
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const size_t n_workers = std::min<size_t>(n_shards, hw);
    std::vector<std::string> shard_errs(n_shards);
    std::vector<uint8_t> shard_ok(n_shards, 0U);
    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> done_shards{0};
    std::atomic<uint64_t> done_bytes{0};
    uint64_t total_bytes = 0;
    for (const auto& ep : expected_ordered) total_bytes += ep.bytes;
    const bool log_gguf_progress = (total_bytes >= (64ULL << 20));
    const auto t_gguf0 = std::chrono::steady_clock::now();
    std::mutex log_mu;
    auto t_gguf_last = t_gguf0;
    if (log_gguf_progress) {
      ingine::engine::server_log().info(
          "deepseek-v41-cuda: verifying SHA-256 across {} GGUF shard(s) ({:.2f} GiB total, {} thread(s))...",
          n_shards, double(total_bytes) / double(1ULL << 30), n_workers);
    }

    auto worker = [&]() {
      while (true) {
        const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (i >= n_shards) break;
        const uint64_t expected_bytes = expected_ordered[i].bytes;
        GgufShardInfo shard;
        std::string local_err;
        const bool ok = parse_gguf_shard_fd(
            paths[i], static_cast<uint32_t>(i), /*compute_sha=*/true,
            expected_bytes, &shard, (i == 0) ? &pack.kv : nullptr,
            &parsed_tensors[i], &local_err);
        if (ok && shard.verified_sha256 != expected_ordered[i].sha256) {
          const std::string fname = fs::path(paths[i]).filename().string();
          shard_errs[i] = "verify: SHA-256 mismatch for " + fname + " (got " +
                          shard.verified_sha256 + ", expected " + expected_ordered[i].sha256 + ")";
          shard_ok[i] = 0U;
        } else if (!ok) {
          shard_errs[i] = std::move(local_err);
          shard_ok[i] = 0U;
        } else {
          const uint64_t sb = shard.file_bytes;
          parsed_shards[i] = std::move(shard);
          shard_ok[i] = 1U;
          const size_t completed = done_shards.fetch_add(1, std::memory_order_relaxed) + 1;
          const uint64_t hashed = done_bytes.fetch_add(sb, std::memory_order_relaxed) + sb;
          if (log_gguf_progress) {
            std::lock_guard<std::mutex> lk(log_mu);
            const auto now = std::chrono::steady_clock::now();
            if (completed == n_shards || std::chrono::duration<double>(now - t_gguf_last).count() >= 10.0) {
              t_gguf_last = now;
              const double elapsed_s = std::chrono::duration<double>(now - t_gguf0).count();
              const double pct = total_bytes > 0 ? (100.0 * double(hashed) / double(total_bytes)) : 100.0;
              ingine::engine::server_log().info(
                  "deepseek-v41-cuda: verified GGUF shard {}/{} ({:.2f}/{:.2f} GiB, {:.0f}%, {:.1f}s)",
                  completed, n_shards, double(hashed) / double(1ULL << 30),
                  double(total_bytes) / double(1ULL << 30), pct, elapsed_s);
            }
          }
        }
      }
    };

    std::vector<std::thread> threads;
    threads.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
      threads.emplace_back(worker);
    }
    for (auto& th : threads) th.join();

    for (size_t i = 0; i < n_shards; ++i) {
      if (shard_ok[i] == 0U) {
        return fail(err, shard_errs[i]);
      }
    }
  } else {
    for (size_t i = 0; i < paths.size(); ++i) {
      const uint64_t expected_bytes = pin_opt ? expected_ordered[i].bytes : 0ULL;
      if (!parse_gguf_shard_fd(paths[i], static_cast<uint32_t>(i), /*compute_sha=*/pin_opt != nullptr,
                               expected_bytes, &parsed_shards[i], i == 0 ? &pack.kv : nullptr,
                               &parsed_tensors[i], err)) {
        return false;
      }
      if (pin_opt && parsed_shards[i].verified_sha256 != expected_ordered[i].sha256) {
        const std::string fname = fs::path(paths[i]).filename().string();
        return fail(err, "verify: SHA-256 mismatch for " + fname + " (got " +
                             parsed_shards[i].verified_sha256 + ", expected " +
                             expected_ordered[i].sha256 + ")");
      }
    }
  }

  for (size_t i = 0; i < paths.size(); ++i) {
    GgufShardInfo& shard = parsed_shards[i];
    if (multi_shard) {
      if (shard.split_count != static_cast<int64_t>(paths.size()) ||
          shard.split_no != static_cast<int64_t>(i)) {
        return fail(err, "Multi-shard split metadata mismatch for " + paths[i]);
      }
    } else if (shard.split_count > 0) {
      if (shard.split_count != 1 || shard.split_no != 0) {
        return fail(err, "Single-shard split metadata mismatch for " + paths[i]);
      }
    }

    if (shard.split_count > 0) {
      if (expected_split_count < 0) expected_split_count = shard.split_count;
      if (shard.split_count != expected_split_count) {
        return fail(err, "Inconsistent split.count across GGUF shards");
      }
      if (shard.split_no != static_cast<int64_t>(i)) {
        return fail(err, "Shard split.no mismatch for " + paths[i]);
      }
    }
    if (shard.split_tensors_count > 0) {
      if (expected_total_tensors < 0) expected_total_tensors = shard.split_tensors_count;
      if (shard.split_tensors_count != expected_total_tensors) {
        return fail(err, "Inconsistent split.tensors.count across GGUF shards");
      }
    } else if (expected_total_tensors > 0) {
      return fail(err, "Missing split.tensors.count on shard " + paths[i]);
    }
    pack.shards.push_back(std::move(shard));
    for (auto& ti : parsed_tensors[i]) {
      pack.tensors.push_back(std::move(ti));
    }
  }

  if (expected_split_count > 0 &&
      static_cast<int64_t>(pack.shards.size()) != expected_split_count) {
    return fail(err, "Incomplete GGUF shard pack: missing shards");
  }
  if (expected_total_tensors > 0 &&
      static_cast<int64_t>(pack.tensors.size()) != expected_total_tensors) {
    return fail(err, "GGUF shard tensor count mismatch vs split.tensors.count");
  }

  pack.tensor_index.reserve(pack.tensors.size());
  for (size_t i = 0; i < pack.tensors.size(); ++i) {
    if (!pack.tensor_index.emplace(pack.tensors[i].name, i).second) {
      return fail(err, "Duplicate tensor name across GGUF pack: " + pack.tensors[i].name);
    }
  }

  get_str(pack.kv, "tokenizer.chat_template", &pack.chat_template);
  if (!apply_gguf_kv(pack, &pack.config, err)) return false;

  if (pin_opt) {
    if (pack.config.variant != pin_opt->expected_variant) {
      return fail(err, "verify: model variant mismatch against expected pin");
    }
    if (pack.config.schema_kind != pin_opt->expected_schema) {
      return fail(err, "verify: GGUF schema mismatch against expected pin");
    }
    if (pin_opt->expected_variant == DeepSeekVariant::BaseV41Flash &&
        pack.config.schema_kind == GgufSchemaKind::Unknown) {
      return fail(err, "verify: BaseV41Flash pack schema must not be Unknown");
    }
    if (pack.tensors.size() != pin_opt->expected_tensor_count) {
      return fail(err, "verify: tensor count mismatch against expected pin");
    }
  }

  pack.weight_manifest_sha256 = compute_weight_manifest_sha256(pack);

  if (pin_opt) {
    struct CanonicalRow {
      std::string name;
      uint64_t bytes = 0;
      std::string sha256;
    };
    std::vector<CanonicalRow> rows;
    rows.reserve(pack.shards.size());
    for (const auto& s : pack.shards) {
      rows.push_back({fs::path(s.path).filename().string(), s.file_bytes, s.verified_sha256});
    }
    std::sort(rows.begin(), rows.end(),
              [](const CanonicalRow& a, const CanonicalRow& b) { return a.name < b.name; });
    Sha256Ctx set_ctx;
    for (const auto& r : rows) {
      const std::string line = r.name + '\0' + std::to_string(r.bytes) + '\0' + r.sha256 + '\n';
      set_ctx.update(reinterpret_cast<const uint8_t*>(line.data()), line.size());
    }
    pack.shard_set_sha256 = set_ctx.finish();
    pack.shard_digests_verified = true;
    pack.verified_pack = true;
  } else {
    pack.shard_set_sha256.clear();
    pack.shard_digests_verified = false;
    pack.verified_pack = false;
  }

  *out_pack = std::move(pack);
  return true;
}

bool json_get_nonempty_string(const nlohmann::json& obj,
                              const char* key,
                              std::string* out,
                              std::string* err) {
  if (!obj.contains(key)) {
    return fail(err, std::string("Checkpoint pin missing required string field '") + key + "'");
  }
  const auto& v = obj.at(key);
  if (!v.is_string()) {
    return fail(err, std::string("Checkpoint pin field '") + key + "' must be a string");
  }
  const std::string s = v.get<std::string>();
  if (s.empty()) {
    return fail(err, std::string("Checkpoint pin field '") + key + "' must not be empty");
  }
  *out = s;
  return true;
}

bool json_get_positive_u64(const nlohmann::json& obj,
                           const char* key,
                           uint64_t* out,
                           std::string* err) {
  if (!obj.contains(key)) {
    return fail(err, std::string("Checkpoint pin missing required integer field '") + key + "'");
  }
  const auto& v = obj.at(key);
  if (v.is_boolean() || v.is_number_float() ||
      (!v.is_number_unsigned() && !v.is_number_integer())) {
    return fail(err, std::string("Checkpoint pin field '") + key + "' must be a positive integer");
  }
  if (v.is_number_unsigned()) {
    const uint64_t u = v.get<uint64_t>();
    if (u == 0) {
      return fail(err, std::string("Checkpoint pin field '") + key + "' must be > 0");
    }
    *out = u;
    return true;
  }
  const int64_t s = v.get<int64_t>();
  if (s <= 0) {
    return fail(err, std::string("Checkpoint pin field '") + key + "' must be > 0");
  }
  *out = static_cast<uint64_t>(s);
  return true;
}

bool parse_schema_string(const std::string& s, GgufSchemaKind* out) {
  if (s == "A" || s.rfind("A ", 0) == 0 || s.rfind("A(", 0) == 0 ||
      s == "SchemaA_Engram" || s == "schema_a") {
    *out = GgufSchemaKind::SchemaA_Engram;
    return true;
  }
  if (s == "B" || s.rfind("B ", 0) == 0 || s.rfind("B(", 0) == 0 ||
      s == "SchemaB_Ple" || s == "schema_b") {
    *out = GgufSchemaKind::SchemaB_Ple;
    return true;
  }
  return false;
}

}  // namespace

const GgmlTypeTraits* ggml_type_traits(GgmlType t) {
  static constexpr GgmlTypeTraits kTable[] = {
      {GgmlType::F32, "F32", 1, 4},         {GgmlType::F16, "F16", 1, 2},
      {GgmlType::Q4_0, "Q4_0", 32, 18},     {GgmlType::Q4_1, "Q4_1", 32, 20},
      {GgmlType::Q5_0, "Q5_0", 32, 22},     {GgmlType::Q5_1, "Q5_1", 32, 24},
      {GgmlType::Q8_0, "Q8_0", 32, 34},     {GgmlType::Q8_1, "Q8_1", 32, 36},
      {GgmlType::Q2_K, "Q2_K", 256, 84},    {GgmlType::Q3_K, "Q3_K", 256, 110},
      {GgmlType::Q4_K, "Q4_K", 256, 144},   {GgmlType::Q5_K, "Q5_K", 256, 176},
      {GgmlType::Q6_K, "Q6_K", 256, 210},   {GgmlType::Q8_K, "Q8_K", 256, 292},
      {GgmlType::IQ2_XXS, "IQ2_XXS", 256, 66}, {GgmlType::IQ2_XS, "IQ2_XS", 256, 74},
      {GgmlType::IQ3_XXS, "IQ3_XXS", 256, 98}, {GgmlType::IQ1_S, "IQ1_S", 256, 50},
      {GgmlType::IQ4_NL, "IQ4_NL", 32, 18}, {GgmlType::IQ3_S, "IQ3_S", 256, 110},
      {GgmlType::IQ2_S, "IQ2_S", 256, 82},  {GgmlType::IQ4_XS, "IQ4_XS", 256, 136},
      {GgmlType::I8, "I8", 1, 1},           {GgmlType::I16, "I16", 1, 2},
      {GgmlType::I32, "I32", 1, 4},         {GgmlType::I64, "I64", 1, 8},
      {GgmlType::F64, "F64", 1, 8},         {GgmlType::IQ1_M, "IQ1_M", 256, 56},
      {GgmlType::BF16, "BF16", 1, 2},       {GgmlType::TQ1_0, "TQ1_0", 256, 54},
      {GgmlType::TQ2_0, "TQ2_0", 256, 66},  {GgmlType::MXFP4, "MXFP4", 32, 17},
      {GgmlType::NVFP4, "NVFP4", 64, 36},   {GgmlType::Q1_0, "Q1_0", 128, 18},
      {GgmlType::Q2_0, "Q2_0", 64, 18},
      {GgmlType::HF_FP8_E4M3_UE8M0, "HF_FP8_E4M3_UE8M0", 32, 33},
      {GgmlType::HF_NVFP4_G16, "HF_NVFP4_G16", 16, 9},
  };
  for (const auto& entry : kTable) {
    if (entry.type == t) return &entry;
  }
  return nullptr;
}

uint64_t compute_tensor_bytes(GgmlType t, const std::vector<uint64_t>& dims, bool* ok) {
  const GgmlTypeTraits* tr = ggml_type_traits(t);
  if (!tr || dims.empty() || dims[0] == 0 || (dims[0] % tr->block_size) != 0) {
    if (ok) *ok = false;
    return 0;
  }
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  uint64_t rows = 1;
  for (size_t i = 1; i < dims.size(); ++i) {
    if (dims[i] != 0 && rows > kMax / dims[i]) {
      if (ok) *ok = false;
      return 0;
    }
    rows *= dims[i];
  }
  const uint64_t blocks = dims[0] / tr->block_size;
  if (tr->type_size != 0 && blocks > kMax / tr->type_size) {
    if (ok) *ok = false;
    return 0;
  }
  uint64_t row_bytes = blocks * tr->type_size;
  if (t == GgmlType::HF_NVFP4_G16) {
    if (row_bytes > kMax - 4U) {
      if (ok) *ok = false;
      return 0;
    }
    row_bytes += 4U;  // 4-byte little-endian F32 weight_scale_2 prefix per row
  }
  if (rows != 0 && row_bytes > kMax / rows) {
    if (ok) *ok = false;
    return 0;
  }
  if (ok) *ok = true;
  return row_bytes * rows;
}

const GgufTensorInfo* GgufPack::find_tensor(const std::string& name) const {
  auto it = tensor_index.find(name);
  return it == tensor_index.end() ? nullptr : &tensors[it->second];
}

bool discover_gguf_shards(const std::string& path_or_dir,
                          std::vector<std::string>* out_paths,
                          std::string* err) {
  out_paths->clear();
  std::error_code ec;
  if (!fs::exists(path_or_dir, ec)) {
    return fail(err, "GGUF path does not exist: " + path_or_dir);
  }
  if (fs::is_directory(path_or_dir, ec)) {
    for (const auto& entry : fs::directory_iterator(path_or_dir, ec)) {
      if (entry.path().extension() == ".gguf") {
        out_paths->push_back(entry.path().string());
      }
    }
    std::sort(out_paths->begin(), out_paths->end());
    if (out_paths->empty()) return fail(err, "No .gguf files found in directory: " + path_or_dir);
    return true;
  }

  fs::path p(path_or_dir);
  std::string fname = p.filename().string();
  static const std::regex split_re(R"((.+)-(\d{5})-of-(\d{5})\.gguf)");
  std::smatch m;
  if (std::regex_match(fname, m, split_re)) {
    const std::string prefix = m[1].str();
    const std::string total_str = m[3].str();
    const int total = std::stoi(total_str);
    if (total <= 0) return fail(err, "Invalid split count in filename: " + fname);
    for (int i = 1; i <= total; ++i) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, total);
      fs::path shard_path = p.parent_path() / (prefix + buf);
      if (!fs::exists(shard_path, ec)) {
        return fail(err, "Missing GGUF shard: " + shard_path.string());
      }
      out_paths->push_back(shard_path.string());
    }
    return true;
  }

  out_paths->push_back(path_or_dir);
  return true;
}

bool parse_gguf_header(const std::string& path,
                       uint32_t shard_index,
                       GgufShardInfo* out_shard,
                       std::unordered_map<std::string, GgufKvEntry>* out_kv,
                       std::vector<GgufTensorInfo>* out_tensors,
                       std::string* err) {
  return parse_gguf_shard_fd(path, shard_index, /*compute_sha=*/false,
                             /*expected_bytes_opt=*/0ULL, out_shard, out_kv, out_tensors, err);
}

bool load_gguf_pack(const std::string& path_or_dir, GgufPack* out_pack, std::string* err) {
  if (!out_pack) return fail(err, "load_gguf_pack: null output");
  std::vector<std::string> paths;
  if (!discover_gguf_shards(path_or_dir, &paths, err)) return false;

  GgufPack candidate;
  if (!build_gguf_pack_from_paths(paths, /*pin_opt=*/nullptr, &candidate, err)) return false;
  *out_pack = std::move(candidate);
  return true;
}

bool verify_gguf_pack(GgufPack* pack, const ExpectedGgufPackPin& pin, std::string* err) {
  if (!pack) return fail(err, "verify_gguf_pack: null pack");
  pack->verified_pack = false;
  pack->shard_digests_verified = false;
  pack->shard_set_sha256.clear();
  for (auto& s : pack->shards) s.verified_sha256.clear();

  if (pack->shards.empty()) return fail(err, "verify_gguf_pack: pack has zero shards");

  std::vector<std::string> paths;
  paths.reserve(pack->shards.size());
  for (const auto& s : pack->shards) {
    if (s.path.empty()) return fail(err, "verify_gguf_pack: shard missing path");
    paths.push_back(s.path);
  }

  GgufPack rebuilt;
  if (!build_gguf_pack_from_paths(paths, &pin, &rebuilt, err)) return false;

  // Bind parsed/execution metadata to the exact verified file contents: reject stale or
  // mutated in-memory inspection metadata instead of promoting it across checkpoint updates.
  const std::string current_manifest = compute_weight_manifest_sha256(*pack);
  if (pack->weight_manifest_sha256 != rebuilt.weight_manifest_sha256 ||
      current_manifest != rebuilt.weight_manifest_sha256 ||
      !pack_metadata_equals(*pack, rebuilt)) {
    return fail(err,
                "verify_gguf_pack: stale or altered metadata does not match verified on-disk GGUF "
                "contents; reload with load_verified_gguf_pack");
  }

  *pack = std::move(rebuilt);
  return true;
}

bool load_verified_gguf_pack(const std::string& path_or_dir,
                             const ExpectedGgufPackPin& pin,
                             GgufPack* out_pack,
                             std::string* err) {
  if (!out_pack) return fail(err, "load_verified_gguf_pack: null output");
  if (!validate_expected_pack_pin(pin, nullptr, err)) return false;

  std::vector<std::string> paths;
  if (!discover_gguf_shards(path_or_dir, &paths, err)) return false;

  GgufPack candidate;
  if (!build_gguf_pack_from_paths(paths, &pin, &candidate, err)) return false;
  *out_pack = std::move(candidate);
  return true;
}

bool load_expected_pack_pin_from_json(const std::string& pins_json_path,
                                      const std::string& checkpoint_key,
                                      ExpectedGgufPackPin* out_pin,
                                      std::string* err) {
  if (!out_pin) return fail(err, "load_expected_pack_pin_from_json: null output");
  try {
    std::ifstream in(pins_json_path, std::ios::binary);
    if (!in) return fail(err, "Cannot open pins JSON: " + pins_json_path);
    std::ostringstream ss;
    ss << in.rdbuf();

    nlohmann::json root = nlohmann::json::parse(ss.str());
    if (!root.is_object() || !root.contains("checkpoints") || !root["checkpoints"].is_object()) {
      return fail(err, "Pins JSON missing checkpoints object");
    }
    const auto& ckpts = root["checkpoints"];
    if (!ckpts.contains(checkpoint_key) || !ckpts[checkpoint_key].is_object()) {
      return fail(err, "Pins JSON missing checkpoint object for key: " + checkpoint_key);
    }
    const auto& ckpt = ckpts[checkpoint_key];

    ExpectedGgufPackPin pin;
    if (ckpt.contains("id")) {
      if (!json_get_nonempty_string(ckpt, "id", &pin.pack_id, err)) return false;
    } else {
      pin.pack_id = checkpoint_key;
    }

    if (!json_get_positive_u64(ckpt, "tensor_count", &pin.expected_tensor_count, err)) {
      return false;
    }

    if (ckpt.contains("arch")) {
      std::string arch;
      if (!json_get_nonempty_string(ckpt, "arch", &arch, err)) return false;
      if (arch == "deepseek41") {
        pin.expected_variant = DeepSeekVariant::BaseV41Flash;
      } else if (arch == "dflash") {
        pin.expected_variant = DeepSeekVariant::DSparkMtp;
      } else {
        return fail(err, "Unsupported checkpoint pin architecture: " + arch);
      }
    } else {
      pin.expected_variant = DeepSeekVariant::BaseV41Flash;
    }

    if (pin.expected_variant == DeepSeekVariant::BaseV41Flash) {
      std::string schema_s;
      if (!json_get_nonempty_string(ckpt, "schema", &schema_s, err)) return false;
      if (!parse_schema_string(schema_s, &pin.expected_schema)) {
        return fail(err, "Unsupported BaseV41Flash checkpoint pin schema: " + schema_s);
      }
    } else {
      if (ckpt.contains("schema")) {
        return fail(err, "DSparkMtp checkpoint pin must not define 'schema'");
      }
      pin.expected_schema = GgufSchemaKind::Unknown;
    }

    if (ckpt.contains("shards")) {
      if (!ckpt["shards"].is_array() || ckpt["shards"].empty()) {
        return fail(err, "Checkpoint pin 'shards' must be a non-empty array");
      }
      for (const auto& s : ckpt["shards"]) {
        if (!s.is_object()) {
          return fail(err, "Checkpoint pin shard entry must be an object");
        }
        ExpectedShardPin sp;
        if (!json_get_nonempty_string(s, "file", &sp.filename, err)) return false;
        if (!is_plain_filename(sp.filename)) {
          return fail(err, "Checkpoint pin shard 'file' must be plain filename: " + sp.filename);
        }
        if (s.contains("path")) {
          std::string spath;
          if (!json_get_nonempty_string(s, "path", &spath, err)) return false;
          if (fs::path(spath).filename().string() != sp.filename) {
            return fail(err, "Checkpoint pin shard 'path' basename mismatch: " + sp.filename);
          }
        }
        if (!json_get_positive_u64(s, "bytes", &sp.bytes, err)) return false;
        std::string raw_sha;
        if (!json_get_nonempty_string(s, "sha256", &raw_sha, err)) return false;
        if (!normalize_sha256_hex(raw_sha, &sp.sha256)) {
          return fail(err, "Checkpoint pin shard invalid or zero SHA-256: " + sp.filename);
        }
        pin.shards.push_back(std::move(sp));
      }
    } else {
      ExpectedShardPin sp;
      if (ckpt.contains("file")) {
        if (!json_get_nonempty_string(ckpt, "file", &sp.filename, err)) return false;
        if (!is_plain_filename(sp.filename)) {
          return fail(err, "Single-shard pin 'file' must be a plain filename: " + sp.filename);
        }
        if (ckpt.contains("path")) {
          std::string spath;
          if (!json_get_nonempty_string(ckpt, "path", &spath, err)) return false;
          if (fs::path(spath).filename().string() != sp.filename) {
            return fail(err, "Single-shard pin 'path' basename mismatch: " + sp.filename);
          }
        }
      } else {
        std::string spath;
        if (!json_get_nonempty_string(ckpt, "path", &spath, err)) return false;
        sp.filename = fs::path(spath).filename().string();
        if (!is_plain_filename(sp.filename)) {
          return fail(err, "Single-shard pin 'path' invalid filename: " + spath);
        }
      }
      if (!json_get_positive_u64(ckpt, "bytes", &sp.bytes, err)) return false;
      std::string raw_sha;
      if (!json_get_nonempty_string(ckpt, "sha256", &raw_sha, err)) return false;
      if (!normalize_sha256_hex(raw_sha, &sp.sha256)) {
        return fail(err, "Single-shard checkpoint pin invalid or zero SHA-256: " + checkpoint_key);
      }
      pin.shards.push_back(std::move(sp));
    }

    if (ckpt.contains("shard_count")) {
      uint64_t declared_shards = 0;
      if (!json_get_positive_u64(ckpt, "shard_count", &declared_shards, err)) return false;
      if (declared_shards != pin.shards.size()) {
        return fail(err, "Checkpoint pin shard_count mismatch against shards list");
      }
    }

    if (ckpt.contains("total_file_bytes")) {
      uint64_t declared_total = 0;
      if (!json_get_positive_u64(ckpt, "total_file_bytes", &declared_total, err)) return false;
      uint64_t sum = 0;
      for (const auto& sp : pin.shards) {
        if (sum > std::numeric_limits<uint64_t>::max() - sp.bytes) {
          return fail(err, "Checkpoint pin total shard bytes overflow");
        }
        sum += sp.bytes;
      }
      if (sum != declared_total) {
        return fail(err, "Checkpoint pin total_file_bytes mismatch against shard sums");
      }
    }

    if (!validate_expected_pack_pin(pin, nullptr, err)) return false;
    *out_pin = std::move(pin);
    return true;
  } catch (const std::exception& e) {
    return fail(err, std::string("Invalid pins JSON: ") + e.what());
  }
}

DeepSeekResidencyReport estimate_residency(const GgufPack& pack,
                                           uint64_t vram_budget_bytes,
                                           uint64_t kv_workspace_reserve_bytes) {
  DeepSeekResidencyReport rep;
  for (const auto& t : pack.tensors) {
    const std::string& n = t.name;
    rep.total_tensor_data.bytes += t.byte_size;
    if (n.find("engram_embd") != std::string::npos ||
        n.find("per_layer_token_embd") != std::string::npos) {
      rep.engram_table.bytes += t.byte_size;
    } else if (n.find("engram_") != std::string::npos) {
      rep.engram_proj.bytes += t.byte_size;
    } else if (n.find("_exps.") != std::string::npos) {
      rep.routed_experts.bytes += t.byte_size;
    } else if (n.find("_shexp.") != std::string::npos ||
               n.find("ffn_gate_inp") != std::string::npos ||
               n.find("exp_probs_b") != std::string::npos) {
      rep.shared_experts_router.bytes += t.byte_size;
    } else if (n.find("attn_") != std::string::npos ||
               n.find("indexer.") != std::string::npos) {
      rep.attn_mla_csa.bytes += t.byte_size;
    } else if (n.find("token_embd") != std::string::npos ||
               n.find("output.") != std::string::npos ||
               n.find("output_norm") != std::string::npos) {
      rep.embed_output.bytes += t.byte_size;
    } else {
      rep.hc_norms_other.bytes += t.byte_size;
    }
  }
  rep.non_engram_total.bytes = rep.total_tensor_data.bytes - rep.engram_table.bytes;
  rep.dense_backbone_excl_routed.bytes = rep.non_engram_total.bytes - rep.routed_experts.bytes;

  rep.vram_fixed_dense = rep.dense_backbone_excl_routed;
  rep.vram_kv_workspace_reserve.bytes = kv_workspace_reserve_bytes;
  uint64_t fixed_plus_kv = rep.vram_fixed_dense.bytes + rep.vram_kv_workspace_reserve.bytes;
  uint64_t avail_for_experts =
      vram_budget_bytes > fixed_plus_kv ? (vram_budget_bytes - fixed_plus_kv) : 0ULL;
  rep.vram_hot_routed_experts.bytes = std::min(avail_for_experts, rep.routed_experts.bytes);
  rep.host_ram_cold_routed_experts.bytes =
      rep.routed_experts.bytes - rep.vram_hot_routed_experts.bytes;
  rep.nvme_mmap_engram = rep.engram_table;
  rep.fits_all_non_engram_in_vram = (rep.host_ram_cold_routed_experts.bytes == 0);
  return rep;
}

std::string sha256_bytes(const void* data, size_t len) {
  Sha256Ctx ctx;
  ctx.update(static_cast<const uint8_t*>(data), len);
  return ctx.finish();
}

bool sha256_file(const std::string& path, std::string* hex_out, std::string* err) {
  if (!hex_out) return fail(err, "sha256_file: null hex_out");
  FdStream stream;
  if (!stream.open(path, /*compute_sha=*/true, err)) return false;
  return stream.finish_full_hash(hex_out, nullptr, err);
}

std::string compute_weight_manifest_sha256(const GgufPack& pack) {
  std::vector<const GgufTensorInfo*> sorted;
  sorted.reserve(pack.tensors.size());
  for (const auto& t : pack.tensors) sorted.push_back(&t);
  std::sort(sorted.begin(), sorted.end(), [](const GgufTensorInfo* a, const GgufTensorInfo* b) {
    return a->name < b->name;
  });

  Sha256Ctx ctx;
  if (pack.source_format != PackSourceFormat::Gguf) {
    const uint32_t sf = static_cast<uint32_t>(pack.source_format);
    sha_mix_pod(&ctx, sf);
  }
  sha_mix_str(&ctx, pack.config.architecture);
  const uint32_t sk = static_cast<uint32_t>(pack.config.schema_kind);
  const uint32_t vr = static_cast<uint32_t>(pack.config.variant);
  const uint64_t sc = static_cast<uint64_t>(pack.shards.size());
  const uint64_t tc = static_cast<uint64_t>(sorted.size());
  sha_mix_pod(&ctx, sk);
  sha_mix_pod(&ctx, vr);
  sha_mix_pod(&ctx, sc);
  for (const auto& s : pack.shards) {
    sha_mix_pod(&ctx, s.version);
    sha_mix_pod(&ctx, s.tensor_count);
    sha_mix_pod(&ctx, s.kv_count);
    sha_mix_pod(&ctx, s.alignment);
    sha_mix_pod(&ctx, s.data_offset);
    sha_mix_pod(&ctx, s.file_bytes);
    sha_mix_pod(&ctx, s.split_no);
    sha_mix_pod(&ctx, s.split_count);
    sha_mix_pod(&ctx, s.split_tensors_count);
  }
  sha_mix_pod(&ctx, tc);
  for (const GgufTensorInfo* t : sorted) {
    sha_mix_str(&ctx, t->name);
    const uint32_t nd = static_cast<uint32_t>(t->dims.size());
    sha_mix_pod(&ctx, nd);
    for (uint64_t d : t->dims) sha_mix_pod(&ctx, d);
    const uint32_t gt = static_cast<uint32_t>(t->type);
    sha_mix_pod(&ctx, gt);
    sha_mix_pod(&ctx, t->byte_size);
    sha_mix_pod(&ctx, t->shard_index);
    sha_mix_pod(&ctx, t->relative_offset);
    sha_mix_pod(&ctx, t->file_data_offset);
  }
  return ctx.finish();
}

bool read_gguf_tensor_slice_open_fd(const GgufPack& pack,
                                    const std::string& tensor_name,
                                    uint64_t tensor_byte_offset,
                                    uint64_t byte_len,
                                    std::vector<uint8_t>* out,
                                    std::string* err) {
  if (out == nullptr) {
    return fail(err, "read_gguf_tensor_slice_open_fd: null output vector");
  }
  const GgufTensorInfo* found = nullptr;
  for (const auto& t : pack.tensors) {
    if (t.name == tensor_name) {
      found = &t;
      break;
    }
  }
  if (found == nullptr) {
    return fail(err, "tensor not found in GGUF pack: " + tensor_name);
  }
  if (found->shard_index >= pack.shards.size()) {
    return fail(err, "invalid shard index for tensor: " + tensor_name);
  }
  if (tensor_byte_offset > found->byte_size ||
      byte_len > found->byte_size - tensor_byte_offset) {
    return fail(err, "tensor slice out of bounds for " + tensor_name);
  }
  if (found->file_data_offset > UINT64_MAX - tensor_byte_offset) {
    return fail(err, "file offset overflow for tensor: " + tensor_name);
  }
  const uint64_t file_offset = found->file_data_offset + tensor_byte_offset;
  if (byte_len > static_cast<uint64_t>(SIZE_MAX)) {
    return fail(err, "tensor slice exceeds host address space");
  }
  out->assign(static_cast<size_t>(byte_len), 0);
  if (byte_len == 0) {
    return true;
  }

  const std::string& shard_path = pack.shards[found->shard_index].path;
  const int fd = ::open(shard_path.c_str(), O_RDONLY);
  if (fd < 0) {
    return fail(err, "failed to open GGUF shard " + shard_path);
  }

  uint64_t done = 0;
  while (done < byte_len) {
    const size_t want = static_cast<size_t>(
        std::min<uint64_t>(byte_len - done, 1ULL << 24));
    const ssize_t n = ::pread(fd,
                              out->data() + done,
                              want,
                              static_cast<off_t>(file_offset + done));
    if (n < 0) {
#ifdef EINTR
      if (errno == EINTR) continue;
#endif
      ::close(fd);
      out->clear();
      return fail(err, "pread failed on GGUF shard " + shard_path);
    }
    if (n == 0) {
      ::close(fd);
      out->clear();
      return fail(err, "unexpected EOF while reading " + tensor_name + " from " + shard_path);
    }
    done += static_cast<uint64_t>(n);
  }
  ::close(fd);
  return true;
}

}  // namespace ingine::model::deepseek
