#pragma once

// Safetensors checkpoints: header parsing, tensor lookup, host reads (pread) and a fast host-to-device
// upload path (parallel reads into pinned staging buffers overlapped with asynchronous copies).
//
// File format: an 8-byte little-endian header length N, N bytes of JSON
//   {"__metadata__": {str: str}, "<name>": {"dtype": "BF16", "shape": [..], "data_offsets": [b, e]}, ...}
// then the data region; data_offsets are relative to the start of the data region.

#include "core/dtype.h"
#include "core/hal.h"
#include "core/tensor.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ingine {

class WeightPack;

// Element size in bytes of a safetensors dtype string ("BF16", "F8_E4M3", "U8", ...); throws for
// dtypes without a whole-byte element size or unknown names.
std::size_t safetensors_dtype_size(std::string_view dtype);
// The ingine DType for a safetensors dtype string, if ingine has one (F8_E4M3 -> FP8_E4M3FN).
std::optional<DType> safetensors_to_dtype(std::string_view dtype);

struct SafetensorsTensor {
    std::string name;
    std::string dtype;               // safetensors dtype string as stored ("BF16", "F8_E4M3", ...)
    std::vector<std::int64_t> shape; // as stored: outermost dimension first (PyTorch order)
    std::uint64_t offset = 0;        // absolute byte offset of the first element in the file
    std::uint64_t bytes  = 0;

    [[nodiscard]] std::int64_t numel() const noexcept;
    // ingine DType; throws when the stored dtype has no ingine equivalent.
    [[nodiscard]] DType ingine_dtype() const;
    // Non-owning ingine::Tensor over `data` (device or host) with this tensor's dtype and shape:
    // ne[0] is the innermost (last stored) dimension. Throws for rank > 4 or dims beyond int32.
    [[nodiscard]] Tensor view(void* data) const;
};

struct SafetensorsFileStat {
    std::uint64_t file_size = 0;
    std::uint64_t dev       = 0;
    std::uint64_t ino       = 0;
    std::uint64_t nlink     = 0;
    std::int64_t mtime_sec  = 0;
    std::int64_t mtime_nsec = 0;
    std::int64_t ctime_sec  = 0;
    std::int64_t ctime_nsec = 0;
    bool valid              = false;
};

struct DirectIoStats {
    std::uint64_t direct_reads          = 0; // completed via zero-copy O_DIRECT pread into dst
    std::uint64_t direct_efault_retries = 0; // zero-copy O_DIRECT hit EFAULT (e.g. VM_PFNMAP/DMA-BUF) and retried via aligned bounce
    std::uint64_t bounce_reads          = 0; // completed via O_DIRECT into aligned host scratch + memcpy
    std::uint64_t buffered_fallbacks    = 0; // fell back to buffered read_range() (no direct_fd_, or O_DIRECT bounce failed)
    int last_direct_errno               = 0; // last non-EINTR errno from zero-copy O_DIRECT pread
    int last_bounce_errno               = 0; // last non-EINTR errno from aligned bounce O_DIRECT pread
};

class SafetensorsFile {
public:
    // Opens the file and parses its header. Throws std::runtime_error on I/O or format errors.
    explicit SafetensorsFile(const std::filesystem::path& path);
    // Wraps an already-opened WeightPack without reopening or remapping.
    explicit SafetensorsFile(std::unique_ptr<WeightPack> pack);
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&)            = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;
    SafetensorsFile(SafetensorsFile&& other) noexcept;
    SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    [[nodiscard]] int fd() const noexcept;
    [[nodiscard]] SafetensorsFileStat open_stat() const noexcept { return open_stat_; }
    [[nodiscard]] bool is_weight_pack() const noexcept { return static_cast<bool>(pack_); }
    [[nodiscard]] const WeightPack* weight_pack() const noexcept { return pack_.get(); }
    [[nodiscard]] std::shared_ptr<const WeightPack> shared_weight_pack() const noexcept { return pack_; }
    [[nodiscard]] const std::byte* mapped_data() const noexcept;
    [[nodiscard]] const std::byte* tensor_mapped_ptr(const SafetensorsTensor& tensor) const noexcept;
    [[nodiscard]] std::uint64_t file_size() const noexcept { return file_size_; }
    [[nodiscard]] std::uint64_t data_offset() const noexcept { return data_offset_; }
    // "__metadata__" (string values only, as the format requires); empty when absent.
    [[nodiscard]] const std::map<std::string, std::string>& metadata() const noexcept {
        return metadata_;
    }
    // Every tensor, in data-offset order.
    [[nodiscard]] const std::vector<SafetensorsTensor>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] std::vector<std::string> names() const;
    [[nodiscard]] const SafetensorsTensor* find(std::string_view name) const;
    [[nodiscard]] const SafetensorsTensor& at(std::string_view name) const; // throws when absent
    [[nodiscard]] bool contains(std::string_view name) const { return find(name) != nullptr; }

    // Reads `bytes` bytes at absolute file offset `offset` into host memory (pread loop).
    void read_range(std::uint64_t offset, std::uint64_t bytes, void* dst) const;
    // Switches the underlying fd from sequential readahead to random access (POSIX_FADV_RANDOM)
    // and optionally opens an O_DIRECT fd for page-cache-bypassing random bulk reads.
    void configure_random_access(bool try_odirect = true) noexcept;
    // Reads `bytes` bytes at `offset` using O_DIRECT pread when enabled: tries zero-copy O_DIRECT
    // into 4 KiB-aligned dst first, retries through a page-aligned host bounce buffer on unaligned
    // ranges/dst, EOF tails, or direct-read failures such as EFAULT on VM_PFNMAP/VM_IO GPU/DMA-BUF
    // slabs, and falls back to buffered read_range() only if O_DIRECT is unavailable or the
    // aligned host-scratch O_DIRECT read itself fails.
    void read_range_direct(std::uint64_t offset, std::uint64_t bytes, void* dst) const;
    [[nodiscard]] bool has_direct_fd() const noexcept { return direct_fd_ >= 0; }
    [[nodiscard]] DirectIoStats direct_io_stats() const noexcept;
    void reset_direct_io_stats() const noexcept;
    void read(const SafetensorsTensor& tensor, void* dst) const;
    [[nodiscard]] std::vector<std::byte> read(std::string_view name) const;

private:
    struct NameHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    void init_from_pack(std::unique_ptr<WeightPack> pack);

    std::filesystem::path path_;
    int fd_                    = -1;
    std::shared_ptr<WeightPack> pack_;
    SafetensorsFileStat open_stat_{};
    int direct_fd_             = -1;
    std::uint64_t file_size_   = 0;
    std::uint64_t data_offset_ = 0;
    std::map<std::string, std::string> metadata_;
    std::vector<SafetensorsTensor> tensors_;
    std::unordered_map<std::string, std::size_t, NameHash, std::equal_to<>> index_;
    mutable std::atomic<std::uint64_t> direct_reads_{0};
    mutable std::atomic<std::uint64_t> direct_efault_retries_{0};
    mutable std::atomic<std::uint64_t> bounce_reads_{0};
    mutable std::atomic<std::uint64_t> buffered_fallbacks_{0};
    mutable std::atomic<int> direct_last_errno_{0};
    mutable std::atomic<int> bounce_last_errno_{0};
};

// A tensor together with the file holding it.
struct SafetensorsRef {
    const SafetensorsFile* file     = nullptr;
    const SafetensorsTensor* tensor = nullptr;

    explicit operator bool() const noexcept { return tensor != nullptr; }
    const SafetensorsTensor* operator->() const noexcept { return tensor; }
    const SafetensorsTensor& operator*() const noexcept { return *tensor; }
};

// Controls how SafetensorsModel resolves checkpoints from a path or directory.
enum class SafetensorsOpenMode {
    Auto = 0,            // Pack-only dir -> model.ingpack; mixed dir -> verified matching model.ingpack if enabled, else safetensors; file -> detect format
    SafetensorsOnly = 1, // Ignore model.ingpack in directories and reject INGPACK1 files
    WeightPackOnly = 2,  // Require model.ingpack in directories or an INGPACK1 file
};

// A checkpoint made of one or more safetensors files (or an INGPACK1 pack).
class SafetensorsModel {
public:
    // `path` is a .safetensors/.ingpack file, a .index.json file, or a directory holding
    // model.safetensors.index.json, model.safetensors, and/or model.ingpack.
    explicit SafetensorsModel(const std::filesystem::path& path,
                              SafetensorsOpenMode mode = SafetensorsOpenMode::Auto);

    SafetensorsModel(SafetensorsModel&&) noexcept            = default;
    SafetensorsModel& operator=(SafetensorsModel&&) noexcept = default;

    [[nodiscard]] const std::vector<std::unique_ptr<SafetensorsFile>>& files() const noexcept {
        return files_;
    }
    [[nodiscard]] bool is_weight_pack() const noexcept {
        return !files_.empty() && files_[0]->is_weight_pack();
    }
    [[nodiscard]] const std::optional<std::array<std::uint8_t, 32>>& index_sha256() const noexcept {
        return index_sha256_;
    }
    [[nodiscard]] std::vector<std::string> names() const; // sorted
    [[nodiscard]] std::size_t size() const noexcept { return index_.size(); }
    [[nodiscard]] SafetensorsRef find(std::string_view name) const;
    [[nodiscard]] SafetensorsRef at(std::string_view name) const; // throws when absent
    [[nodiscard]] bool contains(std::string_view name) const { return static_cast<bool>(find(name)); }
    [[nodiscard]] std::vector<std::byte> read(std::string_view name) const;

private:
    std::vector<std::unique_ptr<SafetensorsFile>> files_;
    std::map<std::string, SafetensorsRef, std::less<>> index_;
    std::optional<std::array<std::uint8_t, 32>> index_sha256_;
};

// One host-to-device copy: `bytes` bytes at absolute offset `offset` of `file` to device `dst`.
struct UploadRequest {
    const SafetensorsFile* file = nullptr;
    std::uint64_t offset        = 0;
    std::uint64_t bytes         = 0;
    void* dst                   = nullptr;
};

[[nodiscard]] UploadRequest upload_request(const SafetensorsFile& file,
                                           const SafetensorsTensor& tensor, void* dst);
[[nodiscard]] UploadRequest upload_request(SafetensorsRef ref, void* dst);

// Canonical chunk size shared by DeviceUploader and chunked safetensors content digests.
inline constexpr std::size_t kSafetensorsHashChunkBytes = std::size_t(32) << 20;

struct UploadOptions {
    std::size_t chunk_bytes = kSafetensorsHashChunkBytes; // staging buffer size and max bytes per copy
    int staging_buffers     = 12;                         // pinned buffers in flight
    int reader_threads      = 6;                          // threads reading file data into staging
};

struct UploadStats {
    std::uint64_t bytes = 0;
    double seconds      = 0;
    [[nodiscard]] double gib_per_second() const noexcept {
        return seconds > 0 ? double(bytes) / double(1ull << 30) / seconds : 0.0;
    }
};

// Optional per-chunk host-buffer observer invoked from a reader thread right after pread, with
// (request_index, chunk_index_within_request, host_data, chunk_bytes). Must be thread-safe.
using UploadChunkObserver =
    std::function<void(std::size_t req_idx, std::size_t chunk_idx, const void* data, std::size_t bytes)>;

// Uploads file ranges to device memory. Reader threads pread chunks into pinned staging buffers and
// enqueue each chunk's cudaMemcpyAsync as soon as it is read, so disk/page-cache reads, the copies of
// other chunks and further reads overlap. Owns the pinned staging memory (chunk_bytes *
// staging_buffers) and the reader threads for its lifetime: create one for a whole model load.
class DeviceUploader {
public:
    explicit DeviceUploader(UploadOptions options = {});
    ~DeviceUploader();

    DeviceUploader(const DeviceUploader&)            = delete;
    DeviceUploader& operator=(const DeviceUploader&) = delete;

    // Copies every request (on `stream`, after the work already queued there) and returns once all
    // bytes have arrived on the device. Destinations must not overlap. On CUDA builds, the calling
    // thread's current device must match the device at construction. One upload() at a time per uploader.
    UploadStats upload(std::span<const UploadRequest> requests, hal::StreamHandle stream,
                       UploadChunkObserver observer = {});

    [[nodiscard]] const UploadOptions& options() const noexcept { return options_; }

private:
    struct Impl;
    UploadOptions options_;
    std::unique_ptr<Impl> impl_;
};

// Test hook: causes the next DeviceUploader worker startup loop to fail with std::system_error when
// launching worker `worker_index` (0-based; negative disables).
void fail_next_uploader_worker_start(int worker_index) noexcept;

} // namespace ingine
