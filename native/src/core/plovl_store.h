// Shared hardened PLOVL01 binary/JSON overlay parser, serializer, read-only file loader,
// and 4-way set-associative host cache geometry shared across Qwen4Exp (PLE) and DeepSeekV4 (Engram).
// Strictly CUDA/HIP-free. Base weight tables are never modified (invariant: base_table_edits == 0).
#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace ingine::core {

inline constexpr char kPlovlMagic[8] = {'P', 'L', 'O', 'V', 'L', '0', '1', '\0'};
inline constexpr std::uint32_t kPlovlDtypeF32 = 1u;
inline constexpr std::uint32_t kPlovlDtypeBf16 = 2u;
inline constexpr std::uint64_t kPlovlHeaderBytes = 24ull;
inline constexpr std::uint64_t kMaxPlovlBytes = 64ull << 20;

// Immutable decoded-F32 overlay snapshot swapped atomically via std::shared_ptr.
struct PlovlSnapshot {
  std::unordered_map<std::uint64_t, std::vector<float>> rows;
  std::uint64_t overlay_bytes = 0;
  std::uint64_t serialized_bytes = 0;
};

struct PlovlCacheGeometry {
  std::size_t ways = 4u;
  std::size_t num_sets = 0;
  std::size_t num_slots = 0;
  std::uint64_t alloc_bytes = 0;
};

float plovl_bf16_u16_to_f32(std::uint16_t b) noexcept;

bool plovl_has_binary_magic(std::span<const std::uint8_t> bytes) noexcept;

std::uint64_t plovl_canonical_binary_bytes(std::size_t row_count, std::size_t head_dim) noexcept;

// Hardened read-only loader: rejects empty/>4096 paths, NUL bytes, '..' traversal,
// symlinks (O_NOFOLLOW), non-regular files, empty/>64 MiB files, short reads, and concurrent growth.
std::vector<std::uint8_t> plovl_read_file_readonly(const std::filesystem::path& path);

// Serializes `rows` sorted by ascending `row_idx` into canonical PLOVL01 F32 binary format.
std::vector<std::uint8_t> plovl_serialize_binary(
    const std::unordered_map<std::uint64_t, std::vector<float>>& rows, std::size_t head_dim);

// Parses and validates a PLOVL01 binary payload (dtype=1 F32 or dtype=2 BF16) fail-closed.
// Rejects truncated headers, bad magic, dim mismatch, unknown dtype, 0 rows, size mismatch,
// out-of-range row_idx, NaN/Inf values, duplicate row_idx, and > 64 MiB payloads.
std::shared_ptr<const PlovlSnapshot> plovl_parse_binary(std::span<const std::uint8_t> raw_bytes,
                                                        std::size_t head_dim,
                                                        std::uint64_t total_rows);

// Parses JSON "rows" array (`[{"row_idx": ..., "values": [...]|"bf16": [...]}]`) into `out_rows` fail-closed.
void plovl_parse_json_rows(const nlohmann::json& rows_array,
                           std::size_t head_dim,
                           std::uint64_t total_rows,
                           std::unordered_map<std::uint64_t, std::vector<float>>& out_rows);

// Computes 4-way set-associative host cache geometry for decoded F32 PLE/Engram rows.
// When `requested_bytes == 0`, uses default 131,072 sets x 4 ways (524,288 slots, ~320 MiB at D=160).
// If `auto_row_cap > 0` and `requested_bytes == 0`, clamps default slot count cleanly for compact tables.
PlovlCacheGeometry plovl_compute_cache_geometry(int head_dim,
                                                std::uint64_t requested_bytes,
                                                std::uint64_t auto_row_cap = 0) noexcept;

// Fast SplitMix64/Murmur3-style set hash for flat row indices.
std::size_t plovl_cache_set_index(std::uint64_t flat_row_idx, std::size_t num_sets) noexcept;

}  // namespace ingine::core
