// Hint-free read-only mmap reader and multi-shard GGUF mapper (CUDA-free).
#pragma once

#include "glm5/glm5_gguf.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ingine::glm5 {

// Maps a regular file read-only with PROT_READ | MAP_SHARED without calling MADV_RANDOM,
// preserving kernel sequential readahead while supporting explicit bounded POSIX_FADV_WILLNEED hints.
class Glm5HintFreeMmap {
 public:
  Glm5HintFreeMmap() noexcept = default;
  Glm5HintFreeMmap(int borrowed_fd, std::uint64_t expected_size);
  ~Glm5HintFreeMmap();

  Glm5HintFreeMmap(const Glm5HintFreeMmap&) = delete;
  Glm5HintFreeMmap& operator=(const Glm5HintFreeMmap&) = delete;
  Glm5HintFreeMmap(Glm5HintFreeMmap&& other) noexcept;
  Glm5HintFreeMmap& operator=(Glm5HintFreeMmap&& other) noexcept;

  bool is_open() const noexcept { return fd_ >= 0 && base_ != nullptr; }
  std::uint64_t size() const noexcept { return size_; }
  const std::byte* data() const noexcept { return base_; }
  bool used_madv_random() const noexcept { return false; }

  // O(1) fstat check verifying device, inode, size, mtime, and ctime remain unchanged since open.
  bool stat_unchanged() const noexcept;

  // Bounded byte copy from [offset, offset + bytes) into caller destination.
  void copy_slice(std::uint64_t offset, std::size_t bytes, void* dst) const;

  // Issues POSIX_FADV_WILLNEED over a bounded [offset, offset + bytes) span and updates telemetry.
  void advise_willneed(std::uint64_t offset, std::size_t bytes) const noexcept;

  std::uint64_t willneed_calls() const noexcept { return willneed_calls_.load(std::memory_order_relaxed); }
  std::uint64_t willneed_bytes() const noexcept { return willneed_bytes_.load(std::memory_order_relaxed); }
  std::uint64_t copy_calls() const noexcept { return copy_calls_.load(std::memory_order_relaxed); }
  std::uint64_t copy_bytes() const noexcept { return copy_bytes_.load(std::memory_order_relaxed); }

  void close() noexcept;

 private:
  struct StatSnapshot {
    std::uint64_t dev = 0;
    std::uint64_t ino = 0;
    std::uint64_t size = 0;
    std::int64_t mtime_sec = 0;
    std::int64_t mtime_nsec = 0;
    std::int64_t ctime_sec = 0;
    std::int64_t ctime_nsec = 0;
  };

  int fd_ = -1;
  const std::byte* base_ = nullptr;
  std::uint64_t size_ = 0;
  StatSnapshot open_stat_{};
  mutable std::atomic<std::uint64_t> willneed_calls_{0};
  mutable std::atomic<std::uint64_t> willneed_bytes_{0};
  mutable std::atomic<std::uint64_t> copy_calls_{0};
  mutable std::atomic<std::uint64_t> copy_bytes_{0};
};

// Maps every shard of a validated Glm5GgufSet using Glm5HintFreeMmap.
class Glm5GgufMmapSet {
 public:
  Glm5GgufMmapSet() = default;
  explicit Glm5GgufMmapSet(const Glm5GgufSet& gguf);

  std::size_t shard_count() const noexcept { return shards_.size(); }
  const Glm5HintFreeMmap& shard(std::size_t shard_index) const;
  bool all_stats_unchanged() const noexcept;

  void copy_span(const Glm5GgufTensorSpan& span, std::uint64_t rel_offset, std::size_t bytes, void* dst) const;
  void advise_span_willneed(const Glm5GgufTensorSpan& span, std::uint64_t rel_offset, std::size_t bytes) const noexcept;

  std::uint64_t total_willneed_calls() const noexcept;
  std::uint64_t total_willneed_bytes() const noexcept;
  std::uint64_t total_copy_calls() const noexcept;
  std::uint64_t total_copy_bytes() const noexcept;

 private:
  std::vector<Glm5HintFreeMmap> shards_;
};

}  // namespace ingine::glm5
