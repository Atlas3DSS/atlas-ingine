#include "glm5/glm5_expert_profile.h"

#include <cerrno>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {
namespace {

constexpr char kStrpMagic[4] = {'S', 'T', 'R', 'P'};

std::uint16_t read_u16_le(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

void write_u16_le(std::uint8_t* p, std::uint16_t v) noexcept {
  p[0] = static_cast<std::uint8_t>(v & 0xFFu);
  p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
}

void write_u32_le(std::uint8_t* p, std::uint32_t v) noexcept {
  p[0] = static_cast<std::uint8_t>(v & 0xFFu);
  p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
}

}  // namespace

Glm5ExpertProfile read_strp_expert_profile(const std::filesystem::path& path, int trunk_layers,
                                            int expected_experts) {
  if (trunk_layers <= 0 || expected_experts <= 0) {
    throw std::invalid_argument("read_strp_expert_profile: trunk_layers and expected_experts must be positive");
  }
  if (!std::filesystem::exists(path) || !std::filesystem::is_regular_file(path)) {
    throw std::runtime_error("STRP expert profile does not exist or is not a regular file: " + path.string());
  }
  const std::uint64_t fsize = std::filesystem::file_size(path);
  if (fsize < 24ull || fsize > (64ull << 20)) {
    throw std::runtime_error("STRP expert profile size out of valid bounds: " + path.string());
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open STRP expert profile: " + path.string());
  }
  std::vector<std::uint8_t> raw(static_cast<std::size_t>(fsize));
  if (!in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()))) {
    throw std::runtime_error("failed reading STRP expert profile: " + path.string());
  }

  if (std::memcmp(raw.data(), kStrpMagic, 4) != 0) {
    throw std::invalid_argument("STRP invalid magic in " + path.string());
  }
  const std::uint32_t version = read_u32_le(raw.data() + 4);
  const std::uint32_t n_layers = read_u32_le(raw.data() + 8);
  const std::uint32_t n_expert = read_u32_le(raw.data() + 12);
  const std::uint32_t declared_slots = read_u32_le(raw.data() + 16);
  const std::uint32_t n_ranked = read_u32_le(raw.data() + 20);
  if (version != 1) {
    throw std::invalid_argument("STRP unsupported version " + std::to_string(version) + " in " + path.string());
  }
  if (static_cast<int>(n_layers) < trunk_layers) {
    throw std::invalid_argument("STRP n_layers=" + std::to_string(n_layers) + " < trunk_layers=" +
                                std::to_string(trunk_layers) + " in " + path.string());
  }
  if (static_cast<int>(n_expert) != expected_experts) {
    throw std::invalid_argument("STRP n_expert=" + std::to_string(n_expert) + " != expected " +
                                std::to_string(expected_experts) + " in " + path.string());
  }
  const std::uint64_t pairs_bytes = static_cast<std::uint64_t>(n_ranked) * 4ull;
  const std::uint64_t table_bytes =
      static_cast<std::uint64_t>(n_layers) * static_cast<std::uint64_t>(n_expert) * 4ull;
  if (24ull + pairs_bytes + table_bytes != fsize) {
    throw std::invalid_argument("STRP exact file length mismatch in " + path.string());
  }

  Glm5ExpertProfile prof;
  prof.version = version;
  prof.n_layers = static_cast<int>(n_layers);
  prof.n_expert = static_cast<int>(n_expert);
  prof.declared_slots = declared_slots;
  prof.ranked_pairs.reserve(n_ranked);

  std::vector<std::uint8_t> seen(static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_expert), 0);
  const std::uint8_t* pairs_ptr = raw.data() + 24;
  for (std::uint32_t i = 0; i < n_ranked; ++i) {
    const std::uint16_t il = read_u16_le(pairs_ptr + static_cast<std::size_t>(i) * 4);
    const std::uint16_t e = read_u16_le(pairs_ptr + static_cast<std::size_t>(i) * 4 + 2);
    if (il >= n_layers || e >= n_expert) {
      throw std::invalid_argument("STRP out-of-range (layer, expert) pair in " + path.string());
    }
    const std::size_t flat = static_cast<std::size_t>(il) * n_expert + e;
    if (seen[flat] != 0) {
      throw std::invalid_argument("STRP duplicate (layer, expert) pair in " + path.string());
    }
    seen[flat] = 1;
    if (static_cast<int>(il) < trunk_layers) {
      prof.ranked_pairs.emplace_back(static_cast<int>(il), static_cast<int>(e));
    }
  }
  return prof;
}

void write_strp_expert_profile(const std::filesystem::path& path, int n_layers, int n_expert,
                               std::uint32_t declared_slots,
                               const std::vector<std::pair<int, int>>& ranked_pairs) {
  if (n_layers <= 0 || n_expert <= 0 || n_layers > 65535 || n_expert > 65535) {
    throw std::invalid_argument("write_strp_expert_profile: n_layers/n_expert out of uint16 range");
  }
  const std::uint32_t n_ranked = static_cast<std::uint32_t>(ranked_pairs.size());
  const std::uint64_t total_slots = static_cast<std::uint64_t>(n_layers) * static_cast<std::uint64_t>(n_expert);
  const std::uint64_t total_bytes = 24ull + static_cast<std::uint64_t>(n_ranked) * 4ull + total_slots * 4ull;

  std::vector<std::uint8_t> buf(static_cast<std::size_t>(total_bytes), 0);
  std::memcpy(buf.data(), kStrpMagic, 4);
  write_u32_le(buf.data() + 4, 1);
  write_u32_le(buf.data() + 8, static_cast<std::uint32_t>(n_layers));
  write_u32_le(buf.data() + 12, static_cast<std::uint32_t>(n_expert));
  write_u32_le(buf.data() + 16, declared_slots);
  write_u32_le(buf.data() + 20, n_ranked);

  std::vector<std::int32_t> rank_table(static_cast<std::size_t>(total_slots), -1);
  std::uint8_t* pairs_ptr = buf.data() + 24;
  for (std::uint32_t i = 0; i < n_ranked; ++i) {
    const int il = ranked_pairs[i].first;
    const int e = ranked_pairs[i].second;
    if (il < 0 || il >= n_layers || e < 0 || e >= n_expert) {
      throw std::invalid_argument("write_strp_expert_profile: pair out of bounds");
    }
    const std::size_t flat = static_cast<std::size_t>(il) * n_expert + static_cast<std::size_t>(e);
    if (rank_table[flat] >= 0) {
      throw std::invalid_argument("write_strp_expert_profile: duplicate (layer, expert) pair");
    }
    rank_table[flat] = static_cast<std::int32_t>(i);
    write_u16_le(pairs_ptr + static_cast<std::size_t>(i) * 4, static_cast<std::uint16_t>(il));
    write_u16_le(pairs_ptr + static_cast<std::size_t>(i) * 4 + 2, static_cast<std::uint16_t>(e));
  }

  std::uint8_t* table_ptr = pairs_ptr + static_cast<std::size_t>(n_ranked) * 4;
  for (std::size_t i = 0; i < rank_table.size(); ++i) {
    write_u32_le(table_ptr + i * 4, static_cast<std::uint32_t>(rank_table[i]));
  }

  const auto parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
  std::filesystem::create_directories(parent);
  const auto tmp_path = std::filesystem::path(path.string() + ".tmp");
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      throw std::runtime_error("cannot open temporary STRP file: " + tmp_path.string());
    }
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.flush();
    if (!out) {
      throw std::runtime_error("failed writing temporary STRP file: " + tmp_path.string());
    }
  }
  std::filesystem::rename(tmp_path, path);
}

}  // namespace ingine::glm5
