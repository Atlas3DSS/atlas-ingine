#include "core/safetensors.h"

#include "core/sha256.h"
#include "core/weight_pack.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ingine {
namespace {

constexpr std::uint64_t kMaxHeaderBytes = 100ull << 20; // the safetensors reference limit

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& what) {
    throw std::runtime_error("safetensors " + path.string() + ": " + what);
}

[[noreturn]] void fail_errno(const std::filesystem::path& path, const std::string& what) {
    fail(path, what + ": " + std::strerror(errno));
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, const std::filesystem::path& path) {
    if (b != 0 && a > std::numeric_limits<std::uint64_t>::max() / b) {
        fail(path, "tensor size overflows");
    }
    return a * b;
}

} // namespace

std::size_t safetensors_dtype_size(std::string_view dtype) {
    if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" || dtype == "F8_E4M3" ||
        dtype == "F8_E5M2" || dtype == "F8_E8M0") {
        return 1;
    }
    if (dtype == "I16" || dtype == "U16" || dtype == "F16" || dtype == "BF16") { return 2; }
    if (dtype == "I32" || dtype == "U32" || dtype == "F32") { return 4; }
    if (dtype == "I64" || dtype == "U64" || dtype == "F64") { return 8; }
    throw std::invalid_argument("unsupported safetensors dtype " + std::string(dtype));
}

std::optional<DType> safetensors_to_dtype(std::string_view dtype) {
    if (dtype == "BF16") { return DType::BF16; }
    if (dtype == "F32") { return DType::FP32; }
    if (dtype == "I32") { return DType::I32; }
    if (dtype == "U8") { return DType::U8; }
    if (dtype == "I64") { return DType::I64; }
    if (dtype == "I8") { return DType::I8; }
    if (dtype == "F16") { return DType::FP16; }
    if (dtype == "F8_E4M3") { return DType::FP8_E4M3FN; }
    return std::nullopt;
}

std::int64_t SafetensorsTensor::numel() const noexcept {
    std::int64_t n = 1;
    for (std::int64_t d : shape) { n *= d; }
    return n;
}

DType SafetensorsTensor::ingine_dtype() const {
    const std::optional<DType> d = safetensors_to_dtype(dtype);
    if (!d) { throw std::invalid_argument("tensor " + name + ": no ingine DType for " + dtype); }
    return *d;
}

Tensor SafetensorsTensor::view(void* data) const {
    if (shape.size() > 4) {
        throw std::invalid_argument("tensor " + name + ": rank " + std::to_string(shape.size()) +
                                    " exceeds ingine::Tensor rank 4");
    }
    Tensor t;
    t.data  = data;
    t.dtype = ingine_dtype();
    const std::size_t rank = shape.size();
    for (std::size_t i = 0; i < rank; ++i) {
        const std::int64_t d = shape[rank - 1 - i];
        if (d <= 0 || d > std::numeric_limits<std::int32_t>::max()) {
            throw std::invalid_argument("tensor " + name + ": dimension " + std::to_string(d) +
                                        " not representable in ingine::Tensor");
        }
        t.ne[i] = static_cast<std::int32_t>(d);
    }
    t.nb[0] = static_cast<std::int64_t>(dtype_size(t.dtype));
    for (int i = 1; i < 4; ++i) { t.nb[i] = t.nb[i - 1] * t.ne[i - 1]; }
    return t;
}

SafetensorsFile::SafetensorsFile(std::unique_ptr<WeightPack> pack)
    : path_(pack ? pack->path() : std::filesystem::path{}) {
    if (!pack) { throw std::invalid_argument("SafetensorsFile: null WeightPack"); }
    init_from_pack(std::move(pack));
}

void SafetensorsFile::init_from_pack(std::unique_ptr<WeightPack> pack) {
    pack_        = std::shared_ptr<WeightPack>(std::move(pack));
    file_size_   = pack_->file_size();
    data_offset_ = pack_->data_offset();
    metadata_    = pack_->metadata();
    tensors_.reserve(pack_->entries().size());
    for (const WeightPackEntry& e : pack_->entries()) {
        SafetensorsTensor t;
        t.name  = std::string(pack_->entry_name(e));
        t.dtype = std::string(pack_->entry_dtype(e));
        t.shape.assign(e.shape, e.shape + e.rank);
        t.offset = e.data_offset;
        t.bytes  = e.data_bytes;
        tensors_.push_back(std::move(t));
    }
    std::sort(tensors_.begin(), tensors_.end(),
              [](const SafetensorsTensor& a, const SafetensorsTensor& b) {
                  return a.offset != b.offset ? a.offset < b.offset : a.name < b.name;
              });
    index_.reserve(tensors_.size());
    for (std::size_t i = 0; i < tensors_.size(); ++i) { index_.emplace(tensors_[i].name, i); }
}

SafetensorsFile::SafetensorsFile(const std::filesystem::path& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) { fail_errno(path_, "open failed"); }
    try {
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { fail_errno(path_, "fstat failed"); }
        file_size_             = static_cast<std::uint64_t>(st.st_size);
        open_stat_.file_size   = file_size_;
        open_stat_.dev         = static_cast<std::uint64_t>(st.st_dev);
        open_stat_.ino         = static_cast<std::uint64_t>(st.st_ino);
        open_stat_.nlink       = static_cast<std::uint64_t>(st.st_nlink);
        open_stat_.mtime_sec   = static_cast<std::int64_t>(st.st_mtim.tv_sec);
        open_stat_.mtime_nsec  = static_cast<std::int64_t>(st.st_mtim.tv_nsec);
        open_stat_.ctime_sec   = static_cast<std::int64_t>(st.st_ctim.tv_sec);
        open_stat_.ctime_nsec  = static_cast<std::int64_t>(st.st_ctim.tv_nsec);
        open_stat_.valid       = S_ISREG(st.st_mode);
        if (file_size_ >= sizeof(kWeightPackMagic)) {
            char magic[sizeof(kWeightPackMagic)]{};
            read_range(0, sizeof(magic), magic);
            if (std::memcmp(magic, kWeightPackMagic, sizeof(kWeightPackMagic)) == 0) {
                ::close(fd_);
                fd_ = -1;
                init_from_pack(std::make_unique<WeightPack>(path_));
                return;
            }
        }
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);

        if (file_size_ < 8) { fail(path_, "file shorter than the 8-byte header length"); }
        unsigned char len_bytes[8];
        read_range(0, 8, len_bytes);
        std::uint64_t header_len = 0;
        for (int i = 7; i >= 0; --i) { header_len = (header_len << 8) | len_bytes[i]; }
        if (header_len > kMaxHeaderBytes || header_len > file_size_ - 8) {
            fail(path_, "invalid header length " + std::to_string(header_len));
        }
        data_offset_ = 8 + header_len;
        std::string header(header_len, '\0');
        read_range(8, header_len, header.data());

        nlohmann::json j;
        try {
            j = nlohmann::json::parse(header);
        } catch (const nlohmann::json::exception& e) {
            fail(path_, std::string("header is not valid JSON: ") + e.what());
        }
        if (!j.is_object()) { fail(path_, "header is not a JSON object"); }

        const std::uint64_t data_size = file_size_ - data_offset_;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") {
                if (!it.value().is_object()) { fail(path_, "__metadata__ is not an object"); }
                for (auto m = it.value().begin(); m != it.value().end(); ++m) {
                    if (!m.value().is_string()) {
                        fail(path_, "__metadata__ value for " + m.key() + " is not a string");
                    }
                    metadata_.emplace(m.key(), m.value().get<std::string>());
                }
                continue;
            }
            const nlohmann::json& e = it.value();
            if (!e.is_object() || !e.contains("dtype") || !e.contains("shape") ||
                !e.contains("data_offsets") || !e["dtype"].is_string() || !e["shape"].is_array() ||
                !e["data_offsets"].is_array() || e["data_offsets"].size() != 2) {
                fail(path_, "malformed entry for tensor " + it.key());
            }
            SafetensorsTensor t;
            t.name  = it.key();
            t.dtype = e["dtype"].get<std::string>();
            for (const nlohmann::json& d : e["shape"]) {
                if (!d.is_number_unsigned()) {
                    fail(path_, "tensor " + t.name + " has a non-integer or negative dimension");
                }
                t.shape.push_back(static_cast<std::int64_t>(d.get<std::uint64_t>()));
            }
            const nlohmann::json& offs = e["data_offsets"];
            if (!offs[0].is_number_unsigned() || !offs[1].is_number_unsigned()) {
                fail(path_, "tensor " + t.name + " has invalid data_offsets");
            }
            const auto begin = offs[0].get<std::uint64_t>();
            const auto end   = offs[1].get<std::uint64_t>();
            if (begin > end || end > data_size) {
                fail(path_, "tensor " + t.name + " data_offsets [" + std::to_string(begin) + ", " +
                                std::to_string(end) + ") outside the data region of " +
                                std::to_string(data_size) + " bytes");
            }
            t.offset = data_offset_ + begin;
            t.bytes  = end - begin;
            std::size_t elem = 0;
            try {
                elem = safetensors_dtype_size(t.dtype);
            } catch (const std::invalid_argument&) {
                elem = 0; // dtype without a whole-byte element: no size check
            }
            if (elem != 0) {
                std::uint64_t expect = elem;
                for (std::int64_t d : t.shape) {
                    expect = checked_mul(expect, static_cast<std::uint64_t>(d), path_);
                }
                if (expect != t.bytes) {
                    fail(path_, "tensor " + t.name + " holds " + std::to_string(t.bytes) +
                                    " bytes, its dtype and shape need " + std::to_string(expect));
                }
            }
            tensors_.push_back(std::move(t));
        }
        std::sort(tensors_.begin(), tensors_.end(),
                  [](const SafetensorsTensor& a, const SafetensorsTensor& b) {
                      return a.offset != b.offset ? a.offset < b.offset : a.name < b.name;
                  });
        index_.reserve(tensors_.size());
        for (std::size_t i = 0; i < tensors_.size(); ++i) { index_.emplace(tensors_[i].name, i); }
    } catch (...) {
        if (fd_ >= 0) { ::close(fd_); }
        fd_ = -1;
        throw;
    }
}

SafetensorsFile::~SafetensorsFile() {
    if (direct_fd_ >= 0) { ::close(direct_fd_); }
    if (fd_ >= 0) { ::close(fd_); }
}

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : path_(std::move(other.path_)), fd_(std::exchange(other.fd_, -1)),
      pack_(std::move(other.pack_)),
      open_stat_(std::exchange(other.open_stat_, SafetensorsFileStat{})),
      direct_fd_(std::exchange(other.direct_fd_, -1)),
      file_size_(other.file_size_), data_offset_(other.data_offset_),
      metadata_(std::move(other.metadata_)), tensors_(std::move(other.tensors_)),
      index_(std::move(other.index_)),
      direct_reads_(other.direct_reads_.exchange(0, std::memory_order_relaxed)),
      direct_efault_retries_(other.direct_efault_retries_.exchange(0, std::memory_order_relaxed)),
      bounce_reads_(other.bounce_reads_.exchange(0, std::memory_order_relaxed)),
      buffered_fallbacks_(other.buffered_fallbacks_.exchange(0, std::memory_order_relaxed)),
      direct_last_errno_(other.direct_last_errno_.exchange(0, std::memory_order_relaxed)),
      bounce_last_errno_(other.bounce_last_errno_.exchange(0, std::memory_order_relaxed)) {}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
    if (this != &other) {
        if (direct_fd_ >= 0) { ::close(direct_fd_); }
        if (fd_ >= 0) { ::close(fd_); }
        path_        = std::move(other.path_);
        fd_          = std::exchange(other.fd_, -1);
        pack_        = std::move(other.pack_);
        open_stat_   = std::exchange(other.open_stat_, SafetensorsFileStat{});
        direct_fd_   = std::exchange(other.direct_fd_, -1);
        file_size_   = other.file_size_;
        data_offset_ = other.data_offset_;
        metadata_    = std::move(other.metadata_);
        tensors_     = std::move(other.tensors_);
        index_       = std::move(other.index_);
        direct_reads_.store(other.direct_reads_.exchange(0, std::memory_order_relaxed),
                            std::memory_order_relaxed);
        direct_efault_retries_.store(
            other.direct_efault_retries_.exchange(0, std::memory_order_relaxed),
            std::memory_order_relaxed);
        bounce_reads_.store(other.bounce_reads_.exchange(0, std::memory_order_relaxed),
                            std::memory_order_relaxed);
        buffered_fallbacks_.store(
            other.buffered_fallbacks_.exchange(0, std::memory_order_relaxed),
            std::memory_order_relaxed);
        direct_last_errno_.store(other.direct_last_errno_.exchange(0, std::memory_order_relaxed),
                                 std::memory_order_relaxed);
        bounce_last_errno_.store(other.bounce_last_errno_.exchange(0, std::memory_order_relaxed),
                                 std::memory_order_relaxed);
    }
    return *this;
}

int SafetensorsFile::fd() const noexcept { return pack_ ? pack_->fd() : fd_; }

const std::byte* SafetensorsFile::mapped_data() const noexcept {
    return pack_ ? pack_->mapped_base() : nullptr;
}

const std::byte* SafetensorsFile::tensor_mapped_ptr(const SafetensorsTensor& tensor) const noexcept {
    if (!pack_ || tensor.offset > file_size_ || tensor.bytes > file_size_ - tensor.offset) {
        return nullptr;
    }
    return pack_->mapped_base() + tensor.offset;
}

std::vector<std::string> SafetensorsFile::names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const SafetensorsTensor& t : tensors_) { out.push_back(t.name); }
    return out;
}

const SafetensorsTensor* SafetensorsFile::find(std::string_view name) const {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const SafetensorsTensor& SafetensorsFile::at(std::string_view name) const {
    const SafetensorsTensor* t = find(name);
    if (t == nullptr) { fail(path_, "no tensor named " + std::string(name)); }
    return *t;
}

void SafetensorsFile::read_range(std::uint64_t offset, std::uint64_t bytes, void* dst) const {
    if (pack_) {
        pack_->read_range(offset, bytes, dst);
        return;
    }
    if (offset > file_size_ || bytes > file_size_ - offset) {
        fail(path_, "read of " + std::to_string(bytes) + " bytes at " + std::to_string(offset) +
                        " exceeds the file");
    }
    auto* out = static_cast<char*>(dst);
    while (bytes > 0) {
        const std::size_t want =
            static_cast<std::size_t>(std::min<std::uint64_t>(bytes, std::uint64_t(1) << 30));
        const ssize_t got = ::pread(fd_, out, want, static_cast<off_t>(offset));
        if (got < 0) {
            if (errno == EINTR) { continue; }
            fail_errno(path_, "pread failed");
        }
        if (got == 0) { fail(path_, "unexpected end of file"); }
        out += got;
        offset += static_cast<std::uint64_t>(got);
        bytes -= static_cast<std::uint64_t>(got);
    }
}

void SafetensorsFile::configure_random_access(bool try_odirect) noexcept {
    if (fd_ >= 0) {
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    }
#ifdef O_DIRECT
    if (try_odirect && direct_fd_ < 0) {
        const int dfd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (dfd >= 0) {
            direct_fd_ = dfd;
        }
    }
#else
    (void)try_odirect;
#endif
}

DirectIoStats SafetensorsFile::direct_io_stats() const noexcept {
    DirectIoStats st;
    st.direct_reads          = direct_reads_.load(std::memory_order_relaxed);
    st.direct_efault_retries = direct_efault_retries_.load(std::memory_order_relaxed);
    st.bounce_reads          = bounce_reads_.load(std::memory_order_relaxed);
    st.buffered_fallbacks    = buffered_fallbacks_.load(std::memory_order_relaxed);
    st.last_direct_errno     = direct_last_errno_.load(std::memory_order_relaxed);
    st.last_bounce_errno     = bounce_last_errno_.load(std::memory_order_relaxed);
    return st;
}

void SafetensorsFile::reset_direct_io_stats() const noexcept {
    direct_reads_.store(0, std::memory_order_relaxed);
    direct_efault_retries_.store(0, std::memory_order_relaxed);
    bounce_reads_.store(0, std::memory_order_relaxed);
    buffered_fallbacks_.store(0, std::memory_order_relaxed);
    direct_last_errno_.store(0, std::memory_order_relaxed);
    bounce_last_errno_.store(0, std::memory_order_relaxed);
}

void SafetensorsFile::read_range_direct(std::uint64_t offset, std::uint64_t bytes, void* dst) const {
    if (offset > file_size_ || bytes > file_size_ - offset) {
        fail(path_, "read of " + std::to_string(bytes) + " bytes at " + std::to_string(offset) +
                        " exceeds the file");
    }
    if (bytes == 0) { return; }
    auto* out         = static_cast<char*>(dst);
    std::uint64_t rem = bytes;
    std::uint64_t cur = offset;
#ifdef O_DIRECT
    if (direct_fd_ >= 0) {
        constexpr std::uint64_t kAlign       = 4096u;
        constexpr std::size_t kMaxBounceBytes = std::size_t(16) << 20;

        const std::uint64_t a_off = offset & ~(kAlign - 1u);
        const std::uint64_t head  = offset - a_off;
        const std::uint64_t end   = offset + bytes;
        const std::uint64_t a_end = (end + kAlign - 1u) & ~(kAlign - 1u);

        const bool dst_aligned = (reinterpret_cast<std::uintptr_t>(dst) & (kAlign - 1u)) == 0u;
        bool need_bounce       = true;

        // 1. Zero-copy O_DIRECT straight into dst when file range and dst are 4 KiB-aligned.
        if (head == 0u && (bytes & (kAlign - 1u)) == 0u && dst_aligned && a_end <= file_size_) {
            need_bounce = false;
            while (rem > 0) {
                const std::size_t want =
                    static_cast<std::size_t>(std::min<std::uint64_t>(rem, std::uint64_t(1) << 30));
                const ssize_t got = ::pread(direct_fd_, out, want, static_cast<off_t>(cur));
                if (got < 0) {
                    const int err = errno;
                    if (err == EINTR) { continue; }
                    direct_last_errno_.store(err, std::memory_order_relaxed);
                    if (err == EFAULT) {
                        // Mapped Vulkan/DMA-BUF slabs (VM_PFNMAP/VM_IO) fail O_DIRECT
                        // get_user_pages() with EFAULT; retry via aligned host scratch
                        // rather than falling back to buffered page-cache I/O.
                        direct_efault_retries_.fetch_add(1, std::memory_order_relaxed);
                    }
                    need_bounce = true;
                    break;
                }
                if (got == 0) {
                    need_bounce = true;
                    break;
                }
                out += got;
                cur += static_cast<std::uint64_t>(got);
                rem -= static_cast<std::uint64_t>(got);
            }
            if (!need_bounce) {
                direct_reads_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }

        // 2. Page-aligned host-scratch O_DIRECT bounce path. Handles unaligned ranges/dst,
        //    non-block-multiple EOF tails, and retries from step 1 (including EFAULT on
        //    VM_PFNMAP/VM_IO GPU mappings) in <= 16 MiB chunks without touching the page cache.
        if (need_bounce) {
            struct AlignedScratch {
                void* ptr       = nullptr;
                std::size_t cap = 0;
                ~AlignedScratch() {
#if defined(_WIN32)
                    ::_aligned_free(ptr);
#else
                    std::free(ptr);
#endif
                }
                bool ensure(std::size_t n) noexcept {
                    if (n <= cap) { return true; }
#if defined(_WIN32)
                    void* p = ::_aligned_malloc(n, 4096);
                    if (p == nullptr) { return false; }
                    // Pre-fault newly allocated thread-local scratch pages once on growth.
                    std::memset(p, 0, n);
                    ::_aligned_free(ptr);
                    ptr = p;
                    cap = n;
#else
                    // Align to max(4096, OS page size) so 16 KiB Android 16 pages are satisfied.
                    const long ps = ::sysconf(_SC_PAGESIZE);
                    const std::size_t align =
                        (ps > 4096 &&
                         (static_cast<std::size_t>(ps) & (static_cast<std::size_t>(ps) - 1u)) == 0u)
                            ? static_cast<std::size_t>(ps)
                            : std::size_t(4096u);
                    const std::size_t alloc_n = (n + align - 1u) & ~(align - 1u);
                    void* p                   = nullptr;
                    if (::posix_memalign(&p, align, alloc_n) != 0 || p == nullptr) { return false; }
                    // Pre-fault newly allocated thread-local scratch pages once on growth so
                    // O_DIRECT bounce reads target physically backed pages rather than demand-zero PTEs.
                    std::memset(p, 0, alloc_n);
                    std::free(ptr);
                    ptr = p;
                    cap = alloc_n;
#endif
                    return true;
                }
            };
            thread_local AlignedScratch scratch;

            bool bounce_ok = true;
            while (rem > 0) {
                const std::uint64_t c_off    = cur & ~(kAlign - 1u);
                const std::uint64_t c_head   = cur - c_off;
                const std::uint64_t max_take = static_cast<std::uint64_t>(kMaxBounceBytes) - c_head;
                const std::uint64_t take     = std::min<std::uint64_t>(rem, max_take);
                const std::uint64_t c_end    = cur + take;
                const std::uint64_t c_a_end  = (c_end + kAlign - 1u) & ~(kAlign - 1u);
                const std::uint64_t c_a_len  = c_a_end - c_off;

                if (!scratch.ensure(static_cast<std::size_t>(c_a_len))) {
                    bounce_last_errno_.store(ENOMEM, std::memory_order_relaxed);
                    bounce_ok = false;
                    break;
                }
                auto* buf          = static_cast<char*>(scratch.ptr);
                std::uint64_t done = 0;
                bool chunk_ok      = true;
                while (done < c_head + take) {
                    const std::size_t want = static_cast<std::size_t>(c_a_len - done);
                    const ssize_t got =
                        ::pread(direct_fd_, buf + done, want, static_cast<off_t>(c_off + done));
                    if (got < 0) {
                        const int err = errno;
                        if (err == EINTR) { continue; }
                        bounce_last_errno_.store(err, std::memory_order_relaxed);
                        chunk_ok = false;
                        break;
                    }
                    if (got == 0) { break; }
                    done += static_cast<std::uint64_t>(got);
                }
                if (!chunk_ok || done < c_head + take) {
                    bounce_ok = false;
                    break;
                }
                std::memcpy(out, buf + c_head, static_cast<std::size_t>(take));
                out += take;
                cur += take;
                rem -= take;
            }
            if (bounce_ok) {
                bounce_reads_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }
#endif
    buffered_fallbacks_.fetch_add(1, std::memory_order_relaxed);
    read_range(cur, rem, out);
}

void SafetensorsFile::read(const SafetensorsTensor& tensor, void* dst) const {
    read_range(tensor.offset, tensor.bytes, dst);
}

std::vector<std::byte> SafetensorsFile::read(std::string_view name) const {
    const SafetensorsTensor& t = at(name);
    std::vector<std::byte> out(t.bytes);
    read(t, out.data());
    return out;
}

SafetensorsModel::SafetensorsModel(const std::filesystem::path& path, SafetensorsOpenMode mode) {
    namespace fs = std::filesystem;
    fs::path index_path;
    fs::path single;
    if (fs::is_directory(path)) {
        const fs::path idx_candidate  = path / "model.safetensors.index.json";
        const fs::path sgl_candidate  = path / "model.safetensors";
        const fs::path pack_candidate = path / "model.ingpack";
        const bool has_index          = fs::exists(idx_candidate);
        const bool has_single         = fs::exists(sgl_candidate);
        const bool has_pack           = fs::exists(pack_candidate);

        if (mode == SafetensorsOpenMode::WeightPackOnly) {
            if (!has_pack) {
                throw std::runtime_error("safetensors model " + path.string() + ": no model.ingpack");
            }
            single = pack_candidate;
        } else if (mode == SafetensorsOpenMode::SafetensorsOnly) {
            if (has_index) {
                index_path = idx_candidate;
            } else if (has_single) {
                single = sgl_candidate;
            } else {
                throw std::runtime_error("safetensors model " + path.string() +
                                         ": neither model.safetensors.index.json nor model.safetensors");
            }
        } else {
            if (has_index || has_single) {
                if (weight_pack_enabled() && has_pack) {
                    try {
                        auto pack = std::make_unique<WeightPack>(pack_candidate);
                        if (weight_pack_matches_safetensors_dir(*pack, path)) {
                            files_.push_back(std::make_unique<SafetensorsFile>(std::move(pack)));
                            const SafetensorsFile& f = *files_.back();
                            for (const SafetensorsTensor& t : f.tensors()) {
                                index_.emplace(t.name, SafetensorsRef{&f, &t});
                            }
                            return;
                        }
                    } catch (const std::exception&) {
                        // Fall back to the authoritative safetensors source in `path`.
                    }
                }
                if (has_index) {
                    index_path = idx_candidate;
                } else {
                    single = sgl_candidate;
                }
            } else if (has_pack) {
                single = pack_candidate;
            } else {
                throw std::runtime_error("safetensors model " + path.string() +
                                         ": neither model.ingpack, model.safetensors.index.json nor model.safetensors");
            }
        }
    } else if (path.extension() == ".json") {
        if (mode == SafetensorsOpenMode::WeightPackOnly) {
            throw std::runtime_error("safetensors model " + path.string() + ": expected INGPACK1 weight pack");
        }
        index_path = path;
    } else {
        if (mode == SafetensorsOpenMode::SafetensorsOnly && is_weight_pack_file(path)) {
            throw std::runtime_error("safetensors model " + path.string() +
                                     ": expected safetensors source, got INGPACK1");
        }
        if (mode == SafetensorsOpenMode::WeightPackOnly && !is_weight_pack_file(path)) {
            throw std::runtime_error("safetensors model " + path.string() + ": expected INGPACK1 weight pack");
        }
        single = path;
    }

    if (!single.empty()) {
        files_.push_back(std::make_unique<SafetensorsFile>(single));
        const SafetensorsFile& f = *files_.back();
        if (mode == SafetensorsOpenMode::SafetensorsOnly && f.is_weight_pack()) {
            throw std::runtime_error("safetensors model " + single.string() +
                                     ": expected safetensors source, got INGPACK1");
        }
        for (const SafetensorsTensor& t : f.tensors()) { index_.emplace(t.name, SafetensorsRef{&f, &t}); }
        return;
    }

    std::ifstream in(index_path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open " + index_path.string()); }
    std::string index_bytes;
    {
        char buf[65536];
        while (true) {
            in.read(buf, sizeof(buf));
            const std::streamsize got = in.gcount();
            if (got > 0) { index_bytes.append(buf, static_cast<std::size_t>(got)); }
            if (!in) { break; }
        }
        if (in.bad()) { throw std::runtime_error("cannot read " + index_path.string()); }
    }
    index_sha256_ = sha256_bytes(index_bytes.data(), index_bytes.size());
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(index_bytes);
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(index_path.string() + ": invalid JSON: " + e.what());
    }
    if (!j.is_object() || !j.contains("weight_map") || !j["weight_map"].is_object()) {
        throw std::runtime_error(index_path.string() + ": no weight_map object");
    }
    const fs::path dir = index_path.parent_path();
    std::map<std::string, const SafetensorsFile*, std::less<>> by_name;
    for (auto it = j["weight_map"].begin(); it != j["weight_map"].end(); ++it) {
        if (!it.value().is_string()) {
            throw std::runtime_error(index_path.string() + ": weight_map entry " + it.key() +
                                     " is not a file name");
        }
        const std::string file_name = it.value().get<std::string>();
        auto f                      = by_name.find(file_name);
        if (f == by_name.end()) {
            auto sf = std::make_unique<SafetensorsFile>(dir / file_name);
            if (mode == SafetensorsOpenMode::SafetensorsOnly && sf->is_weight_pack()) {
                throw std::runtime_error("safetensors model " + (dir / file_name).string() +
                                         ": expected safetensors shard, got INGPACK1");
            }
            files_.push_back(std::move(sf));
            f = by_name.emplace(file_name, files_.back().get()).first;
        }
        const SafetensorsTensor* t = f->second->find(it.key());
        if (t == nullptr) {
            throw std::runtime_error(index_path.string() + ": " + it.key() + " is not in " +
                                     file_name);
        }
        index_.emplace(it.key(), SafetensorsRef{f->second, t});
    }
}

std::vector<std::string> SafetensorsModel::names() const {
    std::vector<std::string> out;
    out.reserve(index_.size());
    for (const auto& [name, ref] : index_) { out.push_back(name); }
    return out;
}

SafetensorsRef SafetensorsModel::find(std::string_view name) const {
    const auto it = index_.find(name);
    return it == index_.end() ? SafetensorsRef{} : it->second;
}

SafetensorsRef SafetensorsModel::at(std::string_view name) const {
    const SafetensorsRef ref = find(name);
    if (!ref) { throw std::runtime_error("safetensors model: no tensor named " + std::string(name)); }
    return ref;
}

std::vector<std::byte> SafetensorsModel::read(std::string_view name) const {
    const SafetensorsRef ref = at(name);
    std::vector<std::byte> out(ref->bytes);
    ref.file->read(*ref.tensor, out.data());
    return out;
}

UploadRequest upload_request(const SafetensorsFile& file, const SafetensorsTensor& tensor,
                             void* dst) {
    return UploadRequest{&file, tensor.offset, tensor.bytes, dst};
}

UploadRequest upload_request(SafetensorsRef ref, void* dst) {
    if (!ref) { throw std::invalid_argument("upload_request: empty tensor reference"); }
    return upload_request(*ref.file, *ref.tensor, dst);
}

} // namespace ingine
