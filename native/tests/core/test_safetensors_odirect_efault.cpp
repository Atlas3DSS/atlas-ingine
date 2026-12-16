// Deterministic CPU unit test for SafetensorsFile::read_range_direct() O_DIRECT EFAULT bounce.
// Wraps POSIX pread(2) via -Wl,--wrap=pread on Linux to simulate Android 16 / Linux VM_PFNMAP
// / VM_IO mapped Vulkan slabs returning EFAULT on zero-copy O_DIRECT pread(direct_fd_, dst, ...).
// Verifies:
//   1. Aligned zero-copy O_DIRECT happy path works with zero buffered pread calls.
//   2. Aligned O_DIRECT EFAULT retries via 4 KiB-aligned host scratch on direct_fd_ + memcpy,
//      with zero buffered pread calls and zero resident page-cache pages (mincore == 0).
//   3. Mid-read partial progress followed by EFAULT resumes remaining unread bytes via bounce.
//   4. Unaligned offset/length/dst and non-block-multiple EOF tail stay on direct_fd_ bounce.
//   5. > 16 MiB aligned read hitting EFAULT chunks across aligned bounce iterations with zero
//      buffered fallback.
//   6. Bounce EINVAL falls back cleanly to buffered read_range() with telemetry populated.
//   7. Bounce EIO + buffered EIO propagates std::runtime_error (no swallowed I/O error).
//   8. Move semantics preserve direct_fd_ and DirectIoStats.

#include "core/fixture.h"
#include "core/safetensors.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#if defined(__linux__)
#include <sys/statfs.h>
#endif
#include <sys/types.h>
#include <unistd.h>

namespace {

int g_failures = 0;

#define ODIR_CHECK(cond)                                                                      \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                                     \
        }                                                                                     \
    } while (0)

struct PreadProbe {
    std::atomic<bool> active{false};
    std::atomic<int> buffered_fd{-1};
    std::atomic<std::uintptr_t> efault_dst_begin{0};
    std::atomic<std::uintptr_t> efault_dst_end{0};
    std::atomic<std::size_t> partial_before_efault{0};
    std::atomic<bool> partial_consumed{false};
    std::atomic<int> force_bounce_errno{0};
    std::atomic<int> force_buffered_errno{0};

    std::atomic<std::uint64_t> direct_zero_copy_calls{0};
    std::atomic<std::uint64_t> direct_efault_injected{0};
    std::atomic<std::uint64_t> direct_bounce_calls{0};
    std::atomic<std::uint64_t> buffered_calls{0};
    std::atomic<std::uint64_t> bounce_alignment_violations{0};
    std::atomic<int> last_direct_fd{-1};

    void reset(int buf_fd) noexcept {
        active.store(false, std::memory_order_release);
        buffered_fd.store(buf_fd, std::memory_order_release);
        efault_dst_begin.store(0, std::memory_order_release);
        efault_dst_end.store(0, std::memory_order_release);
        partial_before_efault.store(0, std::memory_order_release);
        partial_consumed.store(false, std::memory_order_release);
        force_bounce_errno.store(0, std::memory_order_release);
        force_buffered_errno.store(0, std::memory_order_release);
        direct_zero_copy_calls.store(0, std::memory_order_release);
        direct_efault_injected.store(0, std::memory_order_release);
        direct_bounce_calls.store(0, std::memory_order_release);
        buffered_calls.store(0, std::memory_order_release);
        bounce_alignment_violations.store(0, std::memory_order_release);
        last_direct_fd.store(-1, std::memory_order_release);
    }
};

PreadProbe g_probe;

struct AlignedBuffer {
    void* ptr = nullptr;
    std::size_t size = 0;

    explicit AlignedBuffer(std::size_t n, std::size_t align = 4096) : size(n) {
        if (::posix_memalign(&ptr, align, n) != 0 || ptr == nullptr) {
            throw std::bad_alloc();
        }
        std::memset(ptr, 0, n);
    }
    ~AlignedBuffer() { std::free(ptr); }
    AlignedBuffer(const AlignedBuffer&)            = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    std::uint8_t* bytes() noexcept { return static_cast<std::uint8_t*>(ptr); }
};

std::size_t count_resident_pages(int fd, std::uint64_t offset, std::uint64_t bytes) {
    const long ps_raw = ::sysconf(_SC_PAGESIZE);
    const std::uint64_t ps = ps_raw > 0 ? static_cast<std::uint64_t>(ps_raw) : 4096u;
    const std::uint64_t map_off = offset & ~(ps - 1u);
    const std::uint64_t map_end = ((offset + bytes) + ps - 1u) & ~(ps - 1u);
    const std::size_t map_len   = static_cast<std::size_t>(map_end - map_off);
    void* mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(map_off));
    if (mapped == MAP_FAILED) {
        return std::size_t(-1);
    }
    const std::size_t npages = map_len / static_cast<std::size_t>(ps);
    std::vector<unsigned char> vec(npages, 0);
    std::size_t resident = std::size_t(-1);
    if (::mincore(mapped, map_len, vec.data()) == 0) {
        resident = 0;
        for (unsigned char b : vec) {
            if ((b & 1u) != 0u) { ++resident; }
        }
    }
    ::munmap(mapped, map_len);
    return resident;
}

} // namespace

#if defined(__linux__)
extern "C" {
ssize_t __real_pread(int fd, void* buf, std::size_t count, off_t offset);
ssize_t __wrap_pread(int fd, void* buf, std::size_t count, off_t offset) {
    if (!g_probe.active.load(std::memory_order_acquire)) {
        return __real_pread(fd, buf, count, offset);
    }
    const int buf_fd = g_probe.buffered_fd.load(std::memory_order_acquire);
    if (fd == buf_fd) {
        g_probe.buffered_calls.fetch_add(1, std::memory_order_relaxed);
        const int ferr = g_probe.force_buffered_errno.load(std::memory_order_acquire);
        if (ferr != 0) {
            errno = ferr;
            return -1;
        }
        return __real_pread(fd, buf, count, offset);
    }

    const auto addr  = reinterpret_cast<std::uintptr_t>(buf);
    const auto begin = g_probe.efault_dst_begin.load(std::memory_order_acquire);
    const auto end   = g_probe.efault_dst_end.load(std::memory_order_acquire);
    const bool targets_dst = (begin != 0 && addr >= begin && addr < end);

    if (targets_dst) {
        const std::size_t partial = g_probe.partial_before_efault.load(std::memory_order_acquire);
        if (partial > 0 && count > partial &&
            !g_probe.partial_consumed.exchange(true, std::memory_order_acq_rel)) {
            g_probe.direct_zero_copy_calls.fetch_add(1, std::memory_order_relaxed);
            return __real_pread(fd, buf, partial, offset);
        }
        g_probe.direct_efault_injected.fetch_add(1, std::memory_order_relaxed);
        errno = EFAULT;
        return -1;
    }

    // Either a direct zero-copy read without EFAULT injection (begin == 0) or an AlignedScratch bounce.
    g_probe.last_direct_fd.store(fd, std::memory_order_relaxed);
    if (begin == 0) {
        g_probe.direct_zero_copy_calls.fetch_add(1, std::memory_order_relaxed);
        return __real_pread(fd, buf, count, offset);
    }

    // Bounce read into AlignedScratch on direct_fd_.
    g_probe.direct_bounce_calls.fetch_add(1, std::memory_order_relaxed);
    if ((addr & 4095u) != 0u || (static_cast<std::uint64_t>(offset) & 4095u) != 0u ||
        (count & 4095u) != 0u) {
        g_probe.bounce_alignment_violations.fetch_add(1, std::memory_order_relaxed);
    }
    const int berr = g_probe.force_bounce_errno.load(std::memory_order_acquire);
    if (berr != 0) {
        errno = berr;
        return -1;
    }
    return __real_pread(fd, buf, count, offset);
}
}
#endif

int main() {
#if !defined(__linux__) || !defined(O_DIRECT)
    std::printf("SKIP core_safetensors_odirect_efault (requires Linux + O_DIRECT)\n");
    return 77;
#else
    using ingine::DirectIoStats;
    using ingine::SafetensorsFile;
    using ingine::test::FixtureTensor;
    using ingine::test::pattern_bytes;
    using ingine::test::write_safetensors;

    // Build a fixture > 16 MiB + 12 KiB (non-4K total size for EOF-tail coverage).
    constexpr std::size_t kDataBytes = (std::size_t(17) << 20) + 12288u + 333u;
    std::vector<FixtureTensor> tensors = {
        {"slab.u8", "U8", {static_cast<std::int64_t>(kDataBytes)}, pattern_bytes(kDataBytes, 4242)},
    };

    struct EvictProbe {
        bool evictable         = false;
        unsigned long fs_type  = 0;
        std::size_t pre_res    = std::size_t(-1);
        std::size_t clean_res  = std::size_t(-1);
        std::size_t bounce_res = std::size_t(-1);
    };

    auto probe_evictable_odirect = [](SafetensorsFile& sf) -> EvictProbe {
        EvictProbe ep;
        struct statfs sfs {};
        if (::fstatfs(sf.fd(), &sfs) == 0) {
            ep.fs_type = static_cast<unsigned long>(sfs.f_type);
        }
        if (!sf.has_direct_fd()) return ep;
        const auto& tensor      = sf.at("slab.u8");
        const std::uint64_t off = (tensor.offset + 4095u) & ~std::uint64_t(4095u);
        if (::fsync(sf.fd()) != 0) return ep;
        if (::posix_fadvise(sf.fd(), 0, 0, POSIX_FADV_DONTNEED) != 0) return ep;
        ep.pre_res = count_resident_pages(sf.fd(), off, 65536u);
        if (ep.pre_res != 0u) return ep;

        // Verify both a clean aligned O_DIRECT read and the EFAULT-injected AlignedScratch bounce
        // over the exact Case 2 window (off, 65536u) leave page cache unpopulated. Some filesystems
        // and kernels (e.g. compressed CoW extents or kernel-side direct-IO bounce fallbacks)
        // silently populate the page cache despite an O_DIRECT fd with zero userspace buffered I/O.
        AlignedBuffer probe_dst(65536u);
        sf.reset_direct_io_stats();
        sf.read_range_direct(off, 65536u, probe_dst.ptr);
        ep.clean_res = count_resident_pages(sf.fd(), off, 65536u);
        (void)::posix_fadvise(sf.fd(), 0, 0, POSIX_FADV_DONTNEED);
        if (ep.clean_res != 0u) {
            sf.reset_direct_io_stats();
            return ep;
        }

        if (count_resident_pages(sf.fd(), off, 65536u) != 0u) {
            sf.reset_direct_io_stats();
            return ep;
        }
        sf.reset_direct_io_stats();
        g_probe.reset(sf.fd());
        const auto dst_addr = reinterpret_cast<std::uintptr_t>(probe_dst.ptr);
        g_probe.efault_dst_begin.store(dst_addr, std::memory_order_release);
        g_probe.efault_dst_end.store(dst_addr + 65536u, std::memory_order_release);
        g_probe.active.store(true, std::memory_order_release);
        sf.read_range_direct(off, 65536u, probe_dst.ptr);
        g_probe.active.store(false, std::memory_order_release);

        const DirectIoStats pst = sf.direct_io_stats();
        const bool bounce_path_ok = (g_probe.direct_efault_injected.load() == 1u &&
                                     g_probe.buffered_calls.load() == 0u &&
                                     pst.bounce_reads == 1u && pst.buffered_fallbacks == 0u);
        ep.bounce_res = count_resident_pages(sf.fd(), off, 65536u);
        g_probe.reset(-1);
        sf.reset_direct_io_stats();
        (void)::posix_fadvise(sf.fd(), 0, 0, POSIX_FADV_DONTNEED);
        ep.evictable = (bounce_path_ok && ep.bounce_res == 0u);
        return ep;
    };

    // Try system temp dir first; fall back to CWD if /tmp lacks O_DIRECT or is non-evictable
    // RAM-backed storage (e.g. Linux 6.x tmpfs with O_DIRECT enabled, where mincore() stays resident).
    struct CleanupCwd {
        std::filesystem::path dir;
        bool active = false;
        ~CleanupCwd() {
            if (active) {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        }
    } cleanup_cwd;

    ingine::test::TempDir sys_tmp;
    auto path = sys_tmp.path / "odirect_efault.safetensors";
    write_safetensors(path, tensors, {{"case", "odirect-efault"}});

    auto probe_file = std::make_unique<SafetensorsFile>(path);
    probe_file->configure_random_access(true);
    EvictProbe winner_probe = probe_evictable_odirect(*probe_file);
    const char* winner_loc  = "sys_tmp";
    if (!winner_probe.evictable) {
        std::string templ = (std::filesystem::current_path() / "ingine-odirect-XXXXXX").string();
        if (::mkdtemp(templ.data()) != nullptr) {
            cleanup_cwd.dir    = templ;
            cleanup_cwd.active = true;
            auto cwd_path      = cleanup_cwd.dir / "odirect_efault.safetensors";
            write_safetensors(cwd_path, tensors, {{"case", "odirect-efault"}});
            auto cwd_file = std::make_unique<SafetensorsFile>(cwd_path);
            cwd_file->configure_random_access(true);
            const EvictProbe cwd_probe = probe_evictable_odirect(*cwd_file);
            if (cwd_probe.evictable ||
                (!probe_file->has_direct_fd() && cwd_file->has_direct_fd()) ||
                (winner_probe.pre_res != 0u && cwd_probe.pre_res == 0u && cwd_file->has_direct_fd())) {
                probe_file   = std::move(cwd_file);
                winner_probe = cwd_probe;
                winner_loc   = "cwd";
            }
        }
    }
    const bool evictable_page_cache = winner_probe.evictable;

    if (!probe_file->has_direct_fd()) {
        std::printf("SKIP core_safetensors_odirect_efault (filesystem does not support O_DIRECT)\n");
        return 77;
    }
    probe_file->reset_direct_io_stats();

    SafetensorsFile& f = *probe_file;
    const auto& t      = f.at("slab.u8");
    const auto& truth  = tensors[0].data;

    // Pick a strictly 4 KiB-aligned file offset inside the tensor payload.
    const std::uint64_t aligned_off = (t.offset + 4095u) & ~std::uint64_t(4095u);
    const std::size_t truth_rel     = static_cast<std::size_t>(aligned_off - t.offset);

    // Case 1: Aligned zero-copy O_DIRECT happy path (no EFAULT).
    {
        constexpr std::size_t kLen = 16384u;
        AlignedBuffer dst(kLen);
        f.reset_direct_io_stats();
        g_probe.reset(f.fd());
        g_probe.active.store(true, std::memory_order_release);
        f.read_range_direct(aligned_off, kLen, dst.ptr);
        g_probe.active.store(false, std::memory_order_release);

        const DirectIoStats st = f.direct_io_stats();
        const int dfd          = g_probe.last_direct_fd.load();
        ODIR_CHECK(std::memcmp(dst.ptr, truth.data() + truth_rel, kLen) == 0);
        ODIR_CHECK(dfd >= 0 && (::fcntl(dfd, F_GETFL) & O_DIRECT) != 0);
        ODIR_CHECK(g_probe.direct_zero_copy_calls.load() >= 1u);
        ODIR_CHECK(g_probe.buffered_calls.load() == 0u);
        ODIR_CHECK(st.direct_reads == 1u);
        ODIR_CHECK(st.direct_efault_retries == 0u);
        ODIR_CHECK(st.bounce_reads == 0u);
        ODIR_CHECK(st.buffered_fallbacks == 0u);
        ODIR_CHECK(st.last_direct_errno == 0);
        ODIR_CHECK(st.last_bounce_errno == 0);
    }

    // Case 2: Aligned O_DIRECT EFAULT on simulated Vulkan VM_PFNMAP/VM_IO dst -> aligned bounce
    // with ZERO buffered pread calls and ZERO resident page-cache pages (mincore == 0).
    {
        constexpr std::size_t kLen = 65536u;
        AlignedBuffer dst(kLen);

        if (evictable_page_cache) {
            // Flush + evict page cache for the file before the EFAULT bounce test.
            ODIR_CHECK(::fsync(f.fd()) == 0);
            ODIR_CHECK(::posix_fadvise(f.fd(), 0, 0, POSIX_FADV_DONTNEED) == 0);
            const std::size_t pre_res = count_resident_pages(f.fd(), aligned_off, kLen);
            ODIR_CHECK(pre_res == 0u);
        } else {
            std::printf(
                "NOTE core_safetensors_odirect_efault: loc=%s fs_type=0x%lx pre=%zu clean=%zu bounce=%zu; "
                "host fs retains pages across DONTNEED or populates page cache on O_DIRECT; skipping mincore checks\n",
                winner_loc, winner_probe.fs_type, winner_probe.pre_res, winner_probe.clean_res,
                winner_probe.bounce_res);
        }

        f.reset_direct_io_stats();
        g_probe.reset(f.fd());
        const auto dst_addr = reinterpret_cast<std::uintptr_t>(dst.ptr);
        g_probe.efault_dst_begin.store(dst_addr, std::memory_order_release);
        g_probe.efault_dst_end.store(dst_addr + kLen, std::memory_order_release);
        g_probe.active.store(true, std::memory_order_release);
        f.read_range_direct(aligned_off, kLen, dst.ptr);
        g_probe.active.store(false, std::memory_order_release);

        const DirectIoStats st = f.direct_io_stats();
        const int dfd          = g_probe.last_direct_fd.load();
        ODIR_CHECK(std::memcmp(dst.ptr, truth.data() + truth_rel, kLen) == 0);
        ODIR_CHECK(dfd >= 0 && (::fcntl(dfd, F_GETFL) & O_DIRECT) != 0);
        ODIR_CHECK(g_probe.direct_efault_injected.load() == 1u);
        ODIR_CHECK(g_probe.direct_bounce_calls.load() >= 1u);
        ODIR_CHECK(g_probe.bounce_alignment_violations.load() == 0u);
        ODIR_CHECK(g_probe.buffered_calls.load() == 0u);
        ODIR_CHECK(st.direct_reads == 0u);
        ODIR_CHECK(st.direct_efault_retries == 1u);
        ODIR_CHECK(st.bounce_reads == 1u);
        ODIR_CHECK(st.buffered_fallbacks == 0u);
        ODIR_CHECK(st.last_direct_errno == EFAULT);
        ODIR_CHECK(st.last_bounce_errno == 0);

        if (evictable_page_cache) {
            const std::size_t post_bounce_res = count_resident_pages(f.fd(), aligned_off, kLen);
            ODIR_CHECK(post_bounce_res == 0u);

            // Positive control: buffered read_range() DOES populate kernel page cache.
            AlignedBuffer ctrl(kLen);
            f.read_range(aligned_off, kLen, ctrl.ptr);
            ODIR_CHECK(std::memcmp(ctrl.ptr, truth.data() + truth_rel, kLen) == 0);
            const std::size_t post_buffered_res = count_resident_pages(f.fd(), aligned_off, kLen);
            ODIR_CHECK(post_buffered_res > 0u);
        }
    }

    // Case 3: Mid-read EFAULT (first 4 KiB read directly, second chunk returns EFAULT -> bounce
    // resumes unread tail without buffered fallback).
    {
        constexpr std::size_t kLen = 16384u;
        AlignedBuffer dst(kLen);
        f.reset_direct_io_stats();
        g_probe.reset(f.fd());
        const auto dst_addr = reinterpret_cast<std::uintptr_t>(dst.ptr);
        g_probe.efault_dst_begin.store(dst_addr, std::memory_order_release);
        g_probe.efault_dst_end.store(dst_addr + kLen, std::memory_order_release);
        g_probe.partial_before_efault.store(4096u, std::memory_order_release);
        g_probe.active.store(true, std::memory_order_release);
        f.read_range_direct(aligned_off, kLen, dst.ptr);
        g_probe.active.store(false, std::memory_order_release);

        const DirectIoStats st = f.direct_io_stats();
        ODIR_CHECK(std::memcmp(dst.ptr, truth.data() + truth_rel, kLen) == 0);
        ODIR_CHECK(g_probe.direct_zero_copy_calls.load() == 1u);
        ODIR_CHECK(g_probe.direct_efault_injected.load() == 1u);
        ODIR_CHECK(g_probe.direct_bounce_calls.load() >= 1u);
        ODIR_CHECK(g_probe.bounce_alignment_violations.load() == 0u);
        ODIR_CHECK(g_probe.buffered_calls.load() == 0u);
        ODIR_CHECK(st.direct_efault_retries == 1u);
        ODIR_CHECK(st.bounce_reads == 1u);
        ODIR_CHECK(st.buffered_fallbacks == 0u);
    }

    // Case 4: Unaligned offset/length/dst and non-4K-multiple EOF tail stay on direct_fd_ bounce.
    {
        // Unaligned offset + unaligned dst + unaligned length.
        const std::uint64_t unaligned_off = aligned_off + 137u;
        constexpr std::size_t kLen        = 5123u;
        std::vector<std::uint8_t> raw_buf(kLen + 16u, 0);
        void* unaligned_dst = raw_buf.data() + 3u;

        f.reset_direct_io_stats();
        g_probe.reset(f.fd());
        g_probe.efault_dst_begin.store(1u, std::memory_order_release);
        g_probe.efault_dst_end.store(2u, std::memory_order_release); // mark non-zero so bounce path is counted
        g_probe.active.store(true, std::memory_order_release);
        f.read_range_direct(unaligned_off, kLen, unaligned_dst);
        g_probe.active.store(false, std::memory_order_release);

        const DirectIoStats st = f.direct_io_stats();
        ODIR_CHECK(std::memcmp(unaligned_dst, truth.data() + truth_rel + 137u, kLen) == 0);
        ODIR_CHECK(g_probe.direct_bounce_calls.load() >= 1u);
        ODIR_CHECK(g_probe.bounce_alignment_violations.load() == 0u);
        ODIR_CHECK(g_probe.buffered_calls.load() == 0u);
        ODIR_CHECK(st.bounce_reads == 1u);
        ODIR_CHECK(st.buffered_fallbacks == 0u);

        // Non-4K-multiple EOF tail.
        constexpr std::size_t kTailLen = 900u;
        const std::uint64_t tail_off   = f.file_size() - kTailLen;
        std::vector<std::uint8_t> tail(kTailLen, 0);
        f.reset_direct_io_stats();
        g_probe.reset(f.fd());
        g_probe.efault_dst_begin.store(1u, std::memory_order_release);
        g_probe.efault_dst_end.store(2u, std::memory_order_release);
        g_probe.active.store(true, std::memory_order_release);
        f.read_range_direct(tail_off, kTailLen, tail.data());
        g_probe.active.store(false, std::memory_order_release);

        const DirectIoStats st_tail = f.direct_io_stats();
        ODIR_CHECK(std::memcmp(tail.data(), truth.data() + (kDataBytes - kTailLen), kTailLen) == 0);
        ODIR_CHECK(g_probe.direct_bounce_calls.load() >= 1u);
        ODIR_CHECK(g_probe.bounce_alignment_violations.load() == 0u);
        ODIR_CHECK(g_probe.buffered_calls.load() == 0u);
        ODIR_CHECK(st_tail.bounce_reads == 1u);
        ODIR_CHECK(st_tail.buffered_fallbacks == 0u);
    }

    // Case 5: > 16 MiB aligned read hitting EFAULT chunks cleanly across bounce iterations
    // with zero buffered fallback.
    {
        constexpr std::size_t kBigLen = std::size_t(17) << 20;
        AlignedBuffer dst(kBigLen);
        f.reset_direct_io_stats();
        g_probe.reset(f.fd());
        const auto dst_addr = reinterpret_cast<std::uintptr_t>(dst.ptr);
        g_probe.efault_dst_begin.store(dst_addr, std::memory_order_release);
        g_probe.efault_dst_end.store(dst_addr + kBigLen, std::memory_order_release);
        g_probe.active.store(true, std::memory_order_release);
        f.read_range_direct(aligned_off, kBigLen, dst.ptr);
        g_probe.active.store(false, std::memory_order_release);

        const DirectIoStats st = f.direct_io_stats();
        ODIR_CHECK(std::memcmp(dst.ptr, truth.data() + truth_rel, kBigLen) == 0);
        ODIR_CHECK(g_probe.direct_efault_injected.load() == 1u);
        ODIR_CHECK(g_probe.direct_bounce_calls.load() >= 2u);
        ODIR_CHECK(g_probe.bounce_alignment_violations.load() == 0u);
        ODIR_CHECK(g_probe.buffered_calls.load() == 0u);
        ODIR_CHECK(st.direct_efault_retries == 1u);
        ODIR_CHECK(st.bounce_reads == 1u);
        ODIR_CHECK(st.buffered_fallbacks == 0u);
        ODIR_CHECK(st.last_direct_errno == EFAULT);
    }

    // Case 6: If O_DIRECT bounce itself returns EINVAL, fall back explicitly to buffered read_range().
    {
        constexpr std::size_t kLen = 8192u;
        AlignedBuffer dst(kLen);
        f.reset_direct_io_stats();
        g_probe.reset(f.fd());
        const auto dst_addr = reinterpret_cast<std::uintptr_t>(dst.ptr);
        g_probe.efault_dst_begin.store(dst_addr, std::memory_order_release);
        g_probe.efault_dst_end.store(dst_addr + kLen, std::memory_order_release);
        g_probe.force_bounce_errno.store(EINVAL, std::memory_order_release);
        g_probe.active.store(true, std::memory_order_release);
        f.read_range_direct(aligned_off, kLen, dst.ptr);
        g_probe.active.store(false, std::memory_order_release);

        const DirectIoStats st = f.direct_io_stats();
        ODIR_CHECK(std::memcmp(dst.ptr, truth.data() + truth_rel, kLen) == 0);
        ODIR_CHECK(g_probe.direct_efault_injected.load() == 1u);
        ODIR_CHECK(g_probe.direct_bounce_calls.load() == 1u);
        ODIR_CHECK(g_probe.buffered_calls.load() >= 1u);
        ODIR_CHECK(st.direct_efault_retries == 1u);
        ODIR_CHECK(st.bounce_reads == 0u);
        ODIR_CHECK(st.buffered_fallbacks == 1u);
        ODIR_CHECK(st.last_direct_errno == EFAULT);
        ODIR_CHECK(st.last_bounce_errno == EINVAL);
    }

    // Case 7: Persistent EIO on both direct bounce and buffered pread propagates std::runtime_error.
    {
        constexpr std::size_t kLen = 4096u;
        AlignedBuffer dst(kLen);
        f.reset_direct_io_stats();
        g_probe.reset(f.fd());
        const auto dst_addr = reinterpret_cast<std::uintptr_t>(dst.ptr);
        g_probe.efault_dst_begin.store(dst_addr, std::memory_order_release);
        g_probe.efault_dst_end.store(dst_addr + kLen, std::memory_order_release);
        g_probe.force_bounce_errno.store(EIO, std::memory_order_release);
        g_probe.force_buffered_errno.store(EIO, std::memory_order_release);
        bool threw = false;
        g_probe.active.store(true, std::memory_order_release);
        try {
            f.read_range_direct(aligned_off, kLen, dst.ptr);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        g_probe.active.store(false, std::memory_order_release);
        const DirectIoStats st = f.direct_io_stats();
        ODIR_CHECK(threw);
        ODIR_CHECK(st.last_direct_errno == EFAULT);
        ODIR_CHECK(st.last_bounce_errno == EIO);
        ODIR_CHECK(st.buffered_fallbacks == 1u);
    }

    // Case 8: Move semantics preserve has_direct_fd() and direct_io_stats().
    {
        const DirectIoStats before = f.direct_io_stats();
        SafetensorsFile moved(std::move(f));
        ODIR_CHECK(moved.has_direct_fd());
        const DirectIoStats after = moved.direct_io_stats();
        ODIR_CHECK(after.direct_efault_retries == before.direct_efault_retries);
        ODIR_CHECK(after.buffered_fallbacks == before.buffered_fallbacks);
        ODIR_CHECK(after.last_direct_errno == before.last_direct_errno);
        ODIR_CHECK(after.last_bounce_errno == before.last_bounce_errno);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL core_safetensors_odirect_efault: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf(
        "PASS core_safetensors_odirect_efault (loc=%s fs_type=0x%lx EFAULT->AlignedScratch bounce, %s, >16MiB chunking, EINVAL/EIO telemetry)\n",
        winner_loc, winner_probe.fs_type, evictable_page_cache ? "mincore==0" : "mincore-skipped");
    return 0;
#endif
}
