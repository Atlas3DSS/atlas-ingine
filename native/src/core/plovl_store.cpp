#include "core/plovl_store.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace ingine::core {

float plovl_bf16_u16_to_f32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

bool plovl_has_binary_magic(std::span<const std::uint8_t> bytes) noexcept {
  return bytes.size() >= 8u && std::memcmp(bytes.data(), kPlovlMagic, 8u) == 0;
}

std::uint64_t plovl_canonical_binary_bytes(std::size_t row_count, std::size_t head_dim) noexcept {
  return kPlovlHeaderBytes +
         static_cast<std::uint64_t>(row_count) * (8ull + static_cast<std::uint64_t>(head_dim) * sizeof(float));
}

std::vector<std::uint8_t> plovl_read_file_readonly(const std::filesystem::path& path) {
  const std::string raw = path.string();
  if (raw.empty() || raw.size() > 4096u) {
    throw std::invalid_argument("ple_overlay: path must be non-empty and <= 4096 bytes");
  }
  if (raw.find('\0') != std::string::npos) {
    throw std::invalid_argument("ple_overlay: path contains NUL byte");
  }
  for (const auto& part : path) {
    if (part == "..") {
      throw std::invalid_argument("ple_overlay: path traversal ('..') is forbidden");
    }
  }
#if defined(_WIN32)
  {
    std::error_code ec;
    const auto st_link = std::filesystem::symlink_status(path, ec);
    if (!ec && std::filesystem::is_symlink(st_link)) {
      throw std::invalid_argument("ple_overlay: symlinks are forbidden: " + raw);
    }
  }
#endif
  int flags = O_RDONLY;
#ifdef O_NOFOLLOW
  flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif
#ifdef O_BINARY
  flags |= O_BINARY;
#endif
  const int fd = ::open(raw.c_str(), flags);
  if (fd < 0) {
#ifdef ELOOP
    if (errno == ELOOP) {
      throw std::invalid_argument("ple_overlay: symlinks are forbidden: " + raw);
    }
#endif
    throw std::invalid_argument("ple_overlay: failed to open file: " + raw + " (" + std::strerror(errno) + ")");
  }
  struct FdGuard {
    int fd = -1;
    ~FdGuard() {
      if (fd >= 0) (void)::close(fd);
    }
  } guard{fd};

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    throw std::invalid_argument("ple_overlay: fstat failed: " + raw);
  }
  if (!S_ISREG(st.st_mode)) {
    throw std::invalid_argument("ple_overlay: path is not a regular file: " + raw);
  }
  if (st.st_size <= 0 || static_cast<std::uint64_t>(st.st_size) > kMaxPlovlBytes) {
    throw std::invalid_argument("ple_overlay: file size must be in [1, 67108864] bytes");
  }
  std::vector<std::uint8_t> out(static_cast<std::size_t>(st.st_size));
  std::size_t total = 0;
  while (total < out.size()) {
    const auto n = ::read(fd, out.data() + total, out.size() - total);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::invalid_argument("ple_overlay: read failed: " + raw);
    }
    if (n == 0) break;
    total += static_cast<std::size_t>(n);
  }
  if (total != out.size()) {
    throw std::invalid_argument("ple_overlay: short read from file: " + raw);
  }
  std::uint8_t extra = 0;
  const auto tail = ::read(fd, &extra, 1);
  if (tail > 0) {
    throw std::invalid_argument("ple_overlay: file grew during read: " + raw);
  }
  return out;
}

std::vector<std::uint8_t> plovl_serialize_binary(
    const std::unordered_map<std::uint64_t, std::vector<float>>& rows, std::size_t head_dim) {
  if (head_dim == 0) {
    throw std::invalid_argument("ple_overlay: head_dim must be > 0 for serialization");
  }
  std::vector<std::uint64_t> sorted_keys;
  sorted_keys.reserve(rows.size());
  for (const auto& [k, vec] : rows) {
    if (vec.size() != head_dim) {
      throw std::invalid_argument("ple_overlay: row vector length mismatch during serialization");
    }
    for (float v : vec) {
      if (!std::isfinite(v)) {
        throw std::invalid_argument("ple_overlay: non-finite float in overlay row during serialization");
      }
    }
    sorted_keys.push_back(k);
  }
  std::sort(sorted_keys.begin(), sorted_keys.end());

  const std::uint64_t total_bytes = plovl_canonical_binary_bytes(sorted_keys.size(), head_dim);
  if (total_bytes > kMaxPlovlBytes) {
    throw std::invalid_argument("ple_overlay: serialized binary exceeds 64 MiB safety cap");
  }
  std::vector<std::uint8_t> out(static_cast<std::size_t>(total_bytes));
  const std::uint32_t dim_u32 = static_cast<std::uint32_t>(head_dim);
  const std::uint32_t dtype_u32 = kPlovlDtypeF32;
  const std::uint64_t count_u64 = static_cast<std::uint64_t>(sorted_keys.size());
  std::size_t off = 0;
  std::memcpy(out.data() + off, kPlovlMagic, 8u);
  off += 8u;
  std::memcpy(out.data() + off, &dim_u32, 4u);
  off += 4u;
  std::memcpy(out.data() + off, &dtype_u32, 4u);
  off += 4u;
  std::memcpy(out.data() + off, &count_u64, 8u);
  off += 8u;
  for (std::uint64_t rk : sorted_keys) {
    const auto& vec = rows.at(rk);
    std::memcpy(out.data() + off, &rk, 8u);
    off += 8u;
    std::memcpy(out.data() + off, vec.data(), head_dim * sizeof(float));
    off += head_dim * sizeof(float);
  }
  return out;
}

std::shared_ptr<const PlovlSnapshot> plovl_parse_binary(std::span<const std::uint8_t> raw_bytes,
                                                        std::size_t head_dim,
                                                        std::uint64_t total_rows) {
  if (head_dim == 0 || total_rows == 0) {
    throw std::invalid_argument("ple_overlay: invalid PLE/Engram table metadata");
  }
  if (raw_bytes.size() < kPlovlHeaderBytes) {
    throw std::invalid_argument("ple_overlay: binary payload truncated (< 24-byte header)");
  }
  if (raw_bytes.size() > kMaxPlovlBytes) {
    throw std::invalid_argument("ple_overlay: binary payload exceeds 64 MiB safety cap");
  }
  if (!plovl_has_binary_magic(raw_bytes)) {
    throw std::invalid_argument("ple_overlay: invalid binary magic (expected PLOVL01)");
  }
  std::uint32_t dim_u32 = 0;
  std::uint32_t dtype_u32 = 0;
  std::uint64_t count_u64 = 0;
  std::memcpy(&dim_u32, raw_bytes.data() + 8, 4);
  std::memcpy(&dtype_u32, raw_bytes.data() + 12, 4);
  std::memcpy(&count_u64, raw_bytes.data() + 16, 8);
  if (dim_u32 != head_dim) {
    throw std::invalid_argument("ple_overlay: binary ple_head_dim mismatch (got " + std::to_string(dim_u32) +
                                ", expected " + std::to_string(head_dim) + ")");
  }
  if (dtype_u32 != kPlovlDtypeF32 && dtype_u32 != kPlovlDtypeBf16) {
    throw std::invalid_argument("ple_overlay: unsupported binary dtype code " + std::to_string(dtype_u32));
  }
  if (count_u64 == 0) {
    throw std::invalid_argument("ple_overlay: binary overlay must contain at least 1 row");
  }
  const std::uint64_t elem_b = (dtype_u32 == kPlovlDtypeF32) ? 4ull : 2ull;
  const std::uint64_t rec_b = 8ull + static_cast<std::uint64_t>(head_dim) * elem_b;
  if (count_u64 > (kMaxPlovlBytes - kPlovlHeaderBytes) / rec_b) {
    throw std::invalid_argument("ple_overlay: binary row_count exceeds 64 MiB safety cap");
  }
  const std::uint64_t expected_sz = kPlovlHeaderBytes + count_u64 * rec_b;
  if (raw_bytes.size() != expected_sz) {
    throw std::invalid_argument("ple_overlay: binary payload size mismatch (got " + std::to_string(raw_bytes.size()) +
                                ", expected " + std::to_string(expected_sz) + ")");
  }

  auto snap = std::make_shared<PlovlSnapshot>();
  snap->rows.reserve(static_cast<std::size_t>(count_u64));
  std::size_t off = kPlovlHeaderBytes;
  for (std::uint64_t i = 0; i < count_u64; ++i) {
    std::uint64_t row_idx = 0;
    std::memcpy(&row_idx, raw_bytes.data() + off, 8);
    off += 8;
    if (row_idx >= total_rows) {
      throw std::out_of_range("ple_overlay: row_idx " + std::to_string(row_idx) + " >= ple_table_rows " +
                              std::to_string(total_rows));
    }
    std::vector<float> vals(head_dim);
    if (dtype_u32 == kPlovlDtypeF32) {
      std::memcpy(vals.data(), raw_bytes.data() + off, head_dim * sizeof(float));
      off += head_dim * sizeof(float);
    } else {
      for (std::size_t j = 0; j < head_dim; ++j) {
        std::uint16_t b = 0;
        std::memcpy(&b, raw_bytes.data() + off, 2);
        off += 2;
        vals[j] = plovl_bf16_u16_to_f32(b);
      }
    }
    for (float v : vals) {
      if (!std::isfinite(v)) {
        throw std::invalid_argument("ple_overlay: non-finite value (NaN/Inf) in binary overlay");
      }
    }
    if (!snap->rows.emplace(row_idx, std::move(vals)).second) {
      throw std::invalid_argument("ple_overlay: duplicate row_idx " + std::to_string(row_idx) + " in binary overlay");
    }
  }
  snap->overlay_bytes =
      static_cast<std::uint64_t>(snap->rows.size()) * static_cast<std::uint64_t>(head_dim) * sizeof(float);
  if (snap->overlay_bytes > kMaxPlovlBytes) {
    throw std::invalid_argument("ple_overlay: overlay exceeds 64 MiB memory cap");
  }
  snap->serialized_bytes = plovl_canonical_binary_bytes(snap->rows.size(), head_dim);
  return snap;
}

void plovl_parse_json_rows(const nlohmann::json& rows_array,
                           std::size_t head_dim,
                           std::uint64_t total_rows,
                           std::unordered_map<std::uint64_t, std::vector<float>>& out_rows) {
  if (!rows_array.is_array()) {
    throw std::invalid_argument("ple_overlay: 'rows' must be a JSON array");
  }
  for (const auto& item : rows_array) {
    if (!item.is_object()) {
      throw std::invalid_argument("ple_overlay: each entry in 'rows' must be a JSON object");
    }
    if (!item.contains("row_idx") || !item["row_idx"].is_number_integer()) {
      throw std::invalid_argument("ple_overlay: row entry missing integer 'row_idx'");
    }
    const std::int64_t r_signed = item["row_idx"].get<std::int64_t>();
    if (r_signed < 0 || static_cast<std::uint64_t>(r_signed) >= total_rows) {
      throw std::out_of_range("ple_overlay: row_idx out of range [0, " + std::to_string(total_rows) + ")");
    }
    const std::uint64_t row_idx = static_cast<std::uint64_t>(r_signed);
    const bool has_vals = item.contains("values") && !item["values"].is_null();
    const bool has_bf16 = item.contains("bf16") && !item["bf16"].is_null();
    if (has_vals == has_bf16) {
      throw std::invalid_argument("ple_overlay: row entry must specify exactly one of 'values' or 'bf16'");
    }
    std::vector<float> vec(head_dim);
    if (has_vals) {
      const auto& arr = item["values"];
      if (!arr.is_array() || arr.size() != head_dim) {
        throw std::invalid_argument("ple_overlay: 'values' length must equal ple_head_dim (" +
                                    std::to_string(head_dim) + ")");
      }
      for (std::size_t k = 0; k < head_dim; ++k) {
        if (!arr[k].is_number()) {
          throw std::invalid_argument("ple_overlay: 'values' elements must be finite numbers");
        }
        const double d = arr[k].get<double>();
        const float f = static_cast<float>(d);
        if (!std::isfinite(d) || !std::isfinite(f)) {
          throw std::invalid_argument("ple_overlay: non-finite float (NaN/Inf) in 'values'");
        }
        vec[k] = f;
      }
    } else {
      const auto& arr = item["bf16"];
      if (!arr.is_array() || arr.size() != head_dim) {
        throw std::invalid_argument("ple_overlay: 'bf16' length must equal ple_head_dim (" +
                                    std::to_string(head_dim) + ")");
      }
      for (std::size_t k = 0; k < head_dim; ++k) {
        if (!arr[k].is_number_integer()) {
          throw std::invalid_argument("ple_overlay: 'bf16' elements must be uint16 integers");
        }
        const std::int64_t b = arr[k].get<std::int64_t>();
        if (b < 0 || b > 65535) {
          throw std::invalid_argument("ple_overlay: 'bf16' element out of uint16 range");
        }
        const float f = plovl_bf16_u16_to_f32(static_cast<std::uint16_t>(b));
        if (!std::isfinite(f)) {
          throw std::invalid_argument("ple_overlay: non-finite bf16 value (NaN/Inf)");
        }
        vec[k] = f;
      }
    }
    if (!out_rows.emplace(row_idx, std::move(vec)).second) {
      throw std::invalid_argument("ple_overlay: duplicate row_idx " + std::to_string(row_idx) + " in 'rows'");
    }
    if (out_rows.size() * head_dim * sizeof(float) > kMaxPlovlBytes) {
      throw std::invalid_argument("ple_overlay: overlay exceeds 64 MiB memory cap");
    }
  }
}

PlovlCacheGeometry plovl_compute_cache_geometry(int head_dim,
                                                std::uint64_t requested_bytes,
                                                std::uint64_t auto_row_cap) noexcept {
  PlovlCacheGeometry g;
  if (head_dim <= 0) return g;
  constexpr std::size_t kWays = 4u;
  constexpr std::size_t kDefaultSets = std::size_t(1) << 17;  // 524,288 slots (~320 MiB at D=160)
  const std::uint64_t row_data_bytes = static_cast<std::uint64_t>(head_dim) * sizeof(float);
  const std::uint64_t bytes_per_set =
      static_cast<std::uint64_t>(kWays) * (row_data_bytes + sizeof(std::uint64_t)) + sizeof(std::uint8_t);
  std::size_t sets = kDefaultSets;
  if (requested_bytes > 0) {
    const std::uint64_t fit = requested_bytes / bytes_per_set;
    const std::uint64_t capped = std::max<std::uint64_t>(
        1ull, std::min<std::uint64_t>(fit, static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / kWays)));
    sets = static_cast<std::size_t>(capped);
  } else if (auto_row_cap > 0) {
    const std::uint64_t needed_sets = (auto_row_cap + kWays - 1ull) / kWays;
    std::size_t p2 = 1u;
    while (p2 < kDefaultSets && static_cast<std::uint64_t>(p2) < needed_sets) {
      p2 <<= 1u;
    }
    sets = std::min(kDefaultSets, p2);
  }
  g.ways = kWays;
  g.num_sets = sets;
  g.num_slots = sets * kWays;
  g.alloc_bytes = static_cast<std::uint64_t>(sets) * bytes_per_set;
  return g;
}

std::size_t plovl_cache_set_index(std::uint64_t flat_row_idx, std::size_t num_sets) noexcept {
  if (num_sets <= 1u) return 0u;
  std::uint64_t x = flat_row_idx;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  if ((num_sets & (num_sets - 1u)) == 0u) {
    return static_cast<std::size_t>(x) & (num_sets - 1u);
  }
#if defined(__SIZEOF_INT128__)
  __extension__ using u128 = unsigned __int128;
  return static_cast<std::size_t>((static_cast<u128>(x) * static_cast<u128>(num_sets)) >> 64);
#else
  const std::uint64_t a_lo = x & 0xffffffffull;
  const std::uint64_t a_hi = x >> 32;
  const std::uint64_t b = static_cast<std::uint64_t>(num_sets);
  const std::uint64_t b_lo = b & 0xffffffffull;
  const std::uint64_t b_hi = b >> 32;
  const std::uint64_t lo_hi = a_lo * b_hi;
  const std::uint64_t hi_lo = a_hi * b_lo;
  const std::uint64_t carry = ((a_lo * b_lo) >> 32) + (lo_hi & 0xffffffffull) + (hi_lo & 0xffffffffull);
  const std::uint64_t hi = a_hi * b_hi + (lo_hi >> 32) + (hi_lo >> 32) + (carry >> 32);
  return static_cast<std::size_t>(hi);
#endif
}

}  // namespace ingine::core
