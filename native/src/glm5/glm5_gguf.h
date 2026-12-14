// CUDA-free read-only GGUF v2/v3 reader and GLM-5.3-Flash tensor layout validator.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace ingine::glm5 {

struct Glm5Config;

// Self-contained FIPS 180-4 SHA-256 helpers (no external crypto dependency).
std::array<std::uint8_t, 32> sha256_bytes_scalar(const void* data, std::size_t bytes) noexcept;
bool glm5_sha256_hardware_accelerated() noexcept;
std::array<std::uint8_t, 32> sha256_bytes(const void* data, std::size_t bytes) noexcept;
std::array<std::uint8_t, 32> sha256_file(const std::filesystem::path& path);
std::string sha256_to_hex(const std::array<std::uint8_t, 32>& digest);
std::array<std::uint8_t, 32> sha256_from_hex(std::string_view hex);
bool is_nonzero_sha256(const std::array<std::uint8_t, 32>& digest) noexcept;

enum class GgmlType : std::uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q4_2 = 4,
  Q4_3 = 5,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  I8 = 24,
  I16 = 25,
  I32 = 26,
  I64 = 27,
  F64 = 28,
  IQ1_M = 29,
  BF16 = 30,
  MXFP4 = 39,
  NVFP4 = 40,
  Q2_0 = 42,
};

struct GgmlBlockGeometry {
  std::uint64_t block_elems = 0;
  std::uint64_t block_bytes = 0;
};

std::string ggml_type_name(std::uint32_t type_id);
bool ggml_block_geometry(std::uint32_t type_id, GgmlBlockGeometry& out) noexcept;

struct Glm5MetadataValue {
  using Variant = std::variant<
      std::uint64_t,
      std::int64_t,
      double,
      bool,
      std::string,
      std::vector<std::uint64_t>,
      std::vector<std::int64_t>,
      std::vector<double>,
      std::vector<bool>,
      std::vector<std::string>>;

  Variant value;

  bool is_integer() const noexcept;
  bool is_number() const noexcept;
  bool is_bool() const noexcept;
  bool is_string() const noexcept;
  bool is_array() const noexcept;

  std::int64_t as_i64() const;
  std::uint64_t as_u64() const;
  double as_f64() const;
  bool as_bool() const;
  const std::string& as_string() const;
  std::vector<std::int64_t> as_i64_array() const;
  std::vector<double> as_f64_array() const;
  std::vector<std::string> as_string_array() const;
};

using Glm5GgufMetadata = std::map<std::string, Glm5MetadataValue, std::less<>>;

struct Glm5GgufTensor {
  std::string name;
  std::vector<std::uint64_t> dims;  // GGML order: dims[0] varies fastest
  std::uint32_t type_id = 0;
  std::string type_name;
  std::uint64_t offset = 0;      // relative to shard data_start
  std::uint64_t byte_size = 0;   // exact expected bytes (0 if block geometry unknown)
  std::size_t shard_index = 0;

  std::uint64_t numel() const noexcept;
};

class Glm5GgufFile {
 public:
  explicit Glm5GgufFile(const std::filesystem::path& path);
  ~Glm5GgufFile();

  Glm5GgufFile(const Glm5GgufFile&) = delete;
  Glm5GgufFile& operator=(const Glm5GgufFile&) = delete;
  Glm5GgufFile(Glm5GgufFile&& other) noexcept;
  Glm5GgufFile& operator=(Glm5GgufFile&& other) noexcept;

  const std::filesystem::path& path() const noexcept { return path_; }
  std::uint32_t version() const noexcept { return version_; }
  std::uint64_t alignment() const noexcept { return alignment_; }
  std::uint64_t file_size() const noexcept { return file_size_; }
  std::uint64_t data_start() const noexcept { return data_start_; }
  int fd() const noexcept { return fd_; }

  const Glm5GgufMetadata& metadata() const noexcept { return metadata_; }
  const std::vector<Glm5GgufTensor>& tensors() const noexcept { return tensors_; }
  const Glm5GgufTensor* find_tensor(std::string_view name) const noexcept;
  const Glm5GgufTensor& at_tensor(std::string_view name) const;

  void read_range(std::uint64_t abs_offset, std::uint64_t bytes, void* dst) const;
  std::vector<std::byte> read_raw(std::string_view name) const;
  std::vector<float> read_f32(std::string_view name) const;

  bool is_verified() const noexcept { return verified_sha256_.has_value() && !mutated_; }
  bool is_mutated() const noexcept { return mutated_; }
  bool fast_stat_unchanged() const noexcept;

  // Streams live [0, file_size_) bytes via the already-open fd_ (no stale cached digest).
  std::array<std::uint8_t, 32> compute_sha256() const;
  void verify_sha256(const std::array<std::uint8_t, 32>& expected) const;
  // Re-verifies live open-fd contents against the previously verified digest; throws if unverified or mutated.
  std::array<std::uint8_t, 32> revalidate_verified() const;
  // Returns the verified digest if fast_stat_unchanged() holds; otherwise re-verifies live fd bytes first.
  std::array<std::uint8_t, 32> verified_sha256() const;

 private:
  friend class Glm5GgufSet;

  struct FileStatSnapshot {
    std::uint64_t dev = 0;
    std::uint64_t ino = 0;
    std::uint64_t size = 0;
    std::int64_t mtime_sec = 0;
    std::int64_t mtime_nsec = 0;
    std::int64_t ctime_sec = 0;
    std::int64_t ctime_nsec = 0;
#if __cplusplus >= 202002L
    bool operator==(const FileStatSnapshot&) const = default;
#else
    bool operator==(const FileStatSnapshot& o) const noexcept {
      return dev == o.dev && ino == o.ino && size == o.size && mtime_sec == o.mtime_sec &&
             mtime_nsec == o.mtime_nsec && ctime_sec == o.ctime_sec && ctime_nsec == o.ctime_nsec;
    }
    bool operator!=(const FileStatSnapshot& o) const noexcept { return !(*this == o); }
#endif
  };

  void close_fd() noexcept;
  void parse_header();
  FileStatSnapshot validate_open_stat() const;
  [[noreturn]] void invalidate_mutated(const std::string& reason) const;
  void pread_range_raw(std::uint64_t abs_offset, std::uint64_t bytes, void* dst) const;
  std::array<std::uint8_t, 32> compute_sha256_with_workers(std::size_t worker_budget) const;
  void verify_sha256_with_workers(const std::array<std::uint8_t, 32>& expected, std::size_t worker_budget) const;
  std::array<std::uint8_t, 32> hash_live_contents(
      bool record_subhashes, std::size_t worker_budget, FileStatSnapshot& out_stat, std::size_t& out_chunk_bytes,
      std::vector<std::array<std::uint8_t, 32>>& out_chunk_sha256,
      std::vector<std::array<std::uint8_t, 32>>& out_tensor_sha256) const;

  std::filesystem::path path_;
  std::filesystem::path abs_path_;
  int fd_ = -1;
  std::uint32_t version_ = 0;
  std::uint64_t alignment_ = 32;
  std::uint64_t file_size_ = 0;
  std::uint64_t data_start_ = 0;
  FileStatSnapshot open_stat_{};
  std::array<std::uint8_t, 32> header_sha256_{};
  Glm5GgufMetadata metadata_;
  std::vector<Glm5GgufTensor> tensors_;
  std::unordered_map<std::string, std::size_t> tensor_index_;
  mutable std::optional<std::array<std::uint8_t, 32>> verified_sha256_;
  mutable FileStatSnapshot verified_stat_{};
  mutable std::size_t verified_chunk_bytes_ = 0;
  mutable std::vector<std::array<std::uint8_t, 32>> verified_chunk_sha256_;
  mutable std::vector<std::array<std::uint8_t, 32>> verified_tensor_sha256_;
  mutable bool mutated_ = false;
};

struct Glm5ShardDigest {
  std::string filename;
  std::uint64_t file_size = 0;
  std::array<std::uint8_t, 32> sha256{};
};

struct Glm5GgufTensorSpan {
  const Glm5GgufTensor* tensor = nullptr;
  std::size_t shard_index = 0;
  int shard_fd = -1;
  std::uint64_t shard_file_size = 0;
  std::uint64_t abs_offset = 0;
  std::uint64_t byte_size = 0;
};

// Multi-shard GGUF view (single file or *-NNNNN-of-MMMMM.gguf shard set).
class Glm5GgufSet {
 public:
  explicit Glm5GgufSet(const std::filesystem::path& path);
  explicit Glm5GgufSet(std::vector<std::filesystem::path> shard_paths);

  static std::vector<std::filesystem::path> discover_shards(const std::filesystem::path& path);

  const std::vector<Glm5GgufFile>& shards() const noexcept { return shards_; }
  const Glm5GgufMetadata& metadata() const noexcept { return shards_.at(0).metadata(); }
  std::size_t tensor_count() const noexcept { return index_.size(); }
  const Glm5GgufTensor* find_tensor(std::string_view name) const noexcept;
  const Glm5GgufTensor& at_tensor(std::string_view name) const;
  Glm5GgufTensorSpan tensor_span(std::string_view name) const;

  std::vector<std::byte> read_raw(std::string_view name) const;
  std::vector<float> read_f32(std::string_view name) const;

  std::vector<Glm5ShardDigest> compute_shard_digests() const;
  std::array<std::uint8_t, 32> compute_manifest_sha256() const;
  // Verifies an exact 1-to-1 non-zero filename -> SHA-256 map against live open shard fds;
  // returns the verified manifest digest.
  std::array<std::uint8_t, 32> verify_digests(
      const std::map<std::string, std::array<std::uint8_t, 32>>& expected_by_filename) const;
  std::array<std::uint8_t, 32> verify_digests_hex(
      const std::map<std::string, std::string>& expected_hex_by_filename) const;

  bool is_verified() const noexcept;
  bool is_mutated() const noexcept;
  bool fast_stat_unchanged() const noexcept;
  std::array<std::uint8_t, 32> revalidate_verified() const;
  std::array<std::uint8_t, 32> verified_manifest_sha256() const;

  static Glm5GgufSet open_verified(
      const std::filesystem::path& path,
      const std::map<std::string, std::array<std::uint8_t, 32>>& expected_by_filename,
      std::array<std::uint8_t, 32>* out_manifest_sha256 = nullptr);

 private:
  void index_shards();
  void validate_split_metadata() const;
  void ensure_no_mutated_shard() const;
  std::vector<Glm5GgufFile> shards_;
  std::unordered_map<std::string, std::pair<std::size_t, std::size_t>> index_;
};

// Validates that every required GLM-5.3-Flash tensor exists with matching GGML dimensions.
// Throws std::invalid_argument on any missing or misshaped tensor.
void validate_glm5_gguf_tensors(const Glm5Config& cfg, const Glm5GgufSet& set);

}  // namespace ingine::glm5
