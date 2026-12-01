#include "glm5/glm5_mmap.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {

namespace {

int dup_cloexec_fd(int fd) {
#ifdef F_DUPFD_CLOEXEC
  const int duped = ::fcntl(fd, F_DUPFD_CLOEXEC, 0);
  if (duped >= 0) return duped;
#endif
  const int duped2 = ::dup(fd);
  if (duped2 >= 0) {
    (void)::fcntl(duped2, F_SETFD, FD_CLOEXEC);
  }
  return duped2;
}

}  // namespace

Glm5HintFreeMmap::Glm5HintFreeMmap(int borrowed_fd, std::uint64_t expected_size) {
  if (borrowed_fd < 0) {
    throw std::invalid_argument("Glm5HintFreeMmap: negative file descriptor");
  }
  if (expected_size == 0) {
    throw std::invalid_argument("Glm5HintFreeMmap: file size must be positive");
  }
  if (expected_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error("Glm5HintFreeMmap: file size exceeds addressable size_t");
  }

  const int dup_fd = dup_cloexec_fd(borrowed_fd);
  if (dup_fd < 0) {
    throw std::runtime_error(std::string("Glm5HintFreeMmap: dup failed: ") + std::strerror(errno));
  }

  struct stat st{};
  if (::fstat(dup_fd, &st) != 0) {
    const int err = errno;
    ::close(dup_fd);
    throw std::runtime_error(std::string("Glm5HintFreeMmap: fstat failed: ") + std::strerror(err));
  }
  if (!S_ISREG(st.st_mode) || st.st_nlink == 0 || st.st_size < 0 ||
      static_cast<std::uint64_t>(st.st_size) != expected_size) {
    ::close(dup_fd);
    throw std::runtime_error("Glm5HintFreeMmap: backing file stat mismatch against expected GGUF size");
  }

  // Deliberately hint-free mapping (no MADV_RANDOM) so sequential kernel readahead works cleanly.
  void* mapped = ::mmap(nullptr, static_cast<std::size_t>(expected_size), PROT_READ, MAP_SHARED, dup_fd, 0);
  if (mapped == MAP_FAILED) {
    const int err = errno;
    ::close(dup_fd);
    throw std::runtime_error(std::string("Glm5HintFreeMmap: mmap failed: ") + std::strerror(err));
  }

  fd_ = dup_fd;
  base_ = static_cast<const std::byte*>(mapped);
  size_ = expected_size;
  open_stat_.dev = static_cast<std::uint64_t>(st.st_dev);
  open_stat_.ino = static_cast<std::uint64_t>(st.st_ino);
  open_stat_.size = static_cast<std::uint64_t>(st.st_size);
  open_stat_.mtime_sec = static_cast<std::int64_t>(st.st_mtim.tv_sec);
  open_stat_.mtime_nsec = static_cast<std::int64_t>(st.st_mtim.tv_nsec);
  open_stat_.ctime_sec = static_cast<std::int64_t>(st.st_ctim.tv_sec);
  open_stat_.ctime_nsec = static_cast<std::int64_t>(st.st_ctim.tv_nsec);
}

Glm5HintFreeMmap::~Glm5HintFreeMmap() {
  close();
}

Glm5HintFreeMmap::Glm5HintFreeMmap(Glm5HintFreeMmap&& other) noexcept
    : fd_(other.fd_),
      base_(other.base_),
      size_(other.size_),
      open_stat_(other.open_stat_),
      willneed_calls_(other.willneed_calls_.load(std::memory_order_relaxed)),
      willneed_bytes_(other.willneed_bytes_.load(std::memory_order_relaxed)),
      copy_calls_(other.copy_calls_.load(std::memory_order_relaxed)),
      copy_bytes_(other.copy_bytes_.load(std::memory_order_relaxed)) {
  other.fd_ = -1;
  other.base_ = nullptr;
  other.size_ = 0;
  other.open_stat_ = StatSnapshot{};
}

Glm5HintFreeMmap& Glm5HintFreeMmap::operator=(Glm5HintFreeMmap&& other) noexcept {
  if (this == &other) return *this;
  close();
  fd_ = other.fd_;
  base_ = other.base_;
  size_ = other.size_;
  open_stat_ = other.open_stat_;
  willneed_calls_.store(other.willneed_calls_.load(std::memory_order_relaxed), std::memory_order_relaxed);
  willneed_bytes_.store(other.willneed_bytes_.load(std::memory_order_relaxed), std::memory_order_relaxed);
  copy_calls_.store(other.copy_calls_.load(std::memory_order_relaxed), std::memory_order_relaxed);
  copy_bytes_.store(other.copy_bytes_.load(std::memory_order_relaxed), std::memory_order_relaxed);
  other.fd_ = -1;
  other.base_ = nullptr;
  other.size_ = 0;
  other.open_stat_ = StatSnapshot{};
  return *this;
}

void Glm5HintFreeMmap::close() noexcept {
  if (base_ != nullptr && size_ > 0) {
    ::munmap(const_cast<std::byte*>(base_), static_cast<std::size_t>(size_));
  }
  if (fd_ >= 0) {
    ::close(fd_);
  }
  fd_ = -1;
  base_ = nullptr;
  size_ = 0;
  open_stat_ = StatSnapshot{};
}

bool Glm5HintFreeMmap::stat_unchanged() const noexcept {
  if (fd_ < 0 || base_ == nullptr) return false;
  struct stat st{};
  if (::fstat(fd_, &st) != 0) return false;
  if (!S_ISREG(st.st_mode) || st.st_nlink == 0 || st.st_size < 0) return false;
  return static_cast<std::uint64_t>(st.st_dev) == open_stat_.dev &&
         static_cast<std::uint64_t>(st.st_ino) == open_stat_.ino &&
         static_cast<std::uint64_t>(st.st_size) == open_stat_.size &&
         static_cast<std::int64_t>(st.st_mtim.tv_sec) == open_stat_.mtime_sec &&
         static_cast<std::int64_t>(st.st_mtim.tv_nsec) == open_stat_.mtime_nsec &&
         static_cast<std::int64_t>(st.st_ctim.tv_sec) == open_stat_.ctime_sec &&
         static_cast<std::int64_t>(st.st_ctim.tv_nsec) == open_stat_.ctime_nsec;
}

void Glm5HintFreeMmap::copy_slice(std::uint64_t offset, std::size_t bytes, void* dst) const {
  if (!is_open()) {
    throw std::runtime_error("Glm5HintFreeMmap: copy_slice on closed mapping");
  }
  if (bytes == 0) return;
  if (dst == nullptr) {
    throw std::invalid_argument("Glm5HintFreeMmap: destination pointer is null");
  }
  if (offset > size_ || static_cast<std::uint64_t>(bytes) > size_ - offset) {
    throw std::out_of_range("Glm5HintFreeMmap: slice out of file bounds");
  }
  std::memcpy(dst, base_ + static_cast<std::size_t>(offset), bytes);
  copy_calls_.fetch_add(1, std::memory_order_relaxed);
  copy_bytes_.fetch_add(static_cast<std::uint64_t>(bytes), std::memory_order_relaxed);
}

void Glm5HintFreeMmap::advise_willneed(std::uint64_t offset, std::size_t bytes) const noexcept {
  if (!is_open() || bytes == 0 || offset >= size_) return;
  const std::uint64_t bounded = std::min<std::uint64_t>(static_cast<std::uint64_t>(bytes), size_ - offset);
  if (bounded == 0) return;
  (void)::posix_fadvise(fd_, static_cast<off_t>(offset), static_cast<off_t>(bounded), POSIX_FADV_WILLNEED);
  willneed_calls_.fetch_add(1, std::memory_order_relaxed);
  willneed_bytes_.fetch_add(bounded, std::memory_order_relaxed);
}

Glm5GgufMmapSet::Glm5GgufMmapSet(const Glm5GgufSet& gguf) {
  shards_.reserve(gguf.shards().size());
  for (const Glm5GgufFile& shard : gguf.shards()) {
    shards_.emplace_back(shard.fd(), shard.file_size());
  }
}

const Glm5HintFreeMmap& Glm5GgufMmapSet::shard(std::size_t shard_index) const {
  if (shard_index >= shards_.size()) {
    throw std::out_of_range("Glm5GgufMmapSet: shard_index out of range");
  }
  return shards_[shard_index];
}

bool Glm5GgufMmapSet::all_stats_unchanged() const noexcept {
  if (shards_.empty()) return false;
  for (const auto& s : shards_) {
    if (!s.stat_unchanged()) return false;
  }
  return true;
}

void Glm5GgufMmapSet::copy_span(const Glm5GgufTensorSpan& span, std::uint64_t rel_offset, std::size_t bytes,
                                void* dst) const {
  if (span.shard_index >= shards_.size()) {
    throw std::out_of_range("Glm5GgufMmapSet: span shard_index out of range");
  }
  if (rel_offset > span.byte_size || static_cast<std::uint64_t>(bytes) > span.byte_size - rel_offset) {
    throw std::out_of_range("Glm5GgufMmapSet: relative tensor offset out of bounds");
  }
  shards_[span.shard_index].copy_slice(span.abs_offset + rel_offset, bytes, dst);
}

void Glm5GgufMmapSet::advise_span_willneed(const Glm5GgufTensorSpan& span, std::uint64_t rel_offset,
                                           std::size_t bytes) const noexcept {
  if (span.shard_index >= shards_.size()) return;
  if (rel_offset > span.byte_size) return;
  const std::uint64_t avail = span.byte_size - rel_offset;
  const std::size_t bounded = static_cast<std::size_t>(std::min<std::uint64_t>(bytes, avail));
  if (bounded == 0) return;
  shards_[span.shard_index].advise_willneed(span.abs_offset + rel_offset, bounded);
}

std::uint64_t Glm5GgufMmapSet::total_willneed_calls() const noexcept {
  std::uint64_t total = 0;
  for (const auto& s : shards_) total += s.willneed_calls();
  return total;
}

std::uint64_t Glm5GgufMmapSet::total_willneed_bytes() const noexcept {
  std::uint64_t total = 0;
  for (const auto& s : shards_) total += s.willneed_bytes();
  return total;
}

std::uint64_t Glm5GgufMmapSet::total_copy_calls() const noexcept {
  std::uint64_t total = 0;
  for (const auto& s : shards_) total += s.copy_calls();
  return total;
}

std::uint64_t Glm5GgufMmapSet::total_copy_bytes() const noexcept {
  std::uint64_t total = 0;
  for (const auto& s : shards_) total += s.copy_bytes();
  return total;
}

}  // namespace ingine::glm5
