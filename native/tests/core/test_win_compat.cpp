// Windows-only unit tests for native/third_party/win_compat/* security, concurrency, and POSIX invariants.
#if !defined(_WIN32)
int main() { return 0; }
#else

#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s (errno=%d)\n", msg, errno);
  }
}

struct TempDir {
  std::filesystem::path dir;
  explicit TempDir(const char* tag) {
    dir = std::filesystem::temp_directory_path() /
          (std::string("ingine_win_compat_") + tag + "_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

void test_off_t_and_rusage() {
  static_assert(sizeof(off_t) >= 8, "off_t must be 64-bit on Windows");
  struct rusage ru{};
  check(::getrusage(RUSAGE_SELF, &ru) == 0, "getrusage(RUSAGE_SELF) succeeds");
  check(ru.ru_maxrss > 0, "getrusage reports positive ru_maxrss");
  check(ru.ru_minflt >= 0 && ru.ru_majflt == 0, "getrusage reports non-negative 64-bit ru_minflt");
  static_assert(sizeof(ru.ru_minflt) == 8 && sizeof(ru.ru_maxrss) == 8, "rusage fields are 64-bit");
}

void test_nofollow_cloexec_and_directory_fsync() {
  TempDir td("nofollow");
  const auto target = td.dir / "target.bin";
  const auto sym = td.dir / "sym.bin";
  const auto dangling = td.dir / "dangling.bin";
  const auto sub_dir = td.dir / "sub_real";
  const auto dir_sym = td.dir / "sub_sym";
  std::filesystem::create_directories(sub_dir);

  // Create regular target with known payload.
  {
    const int fd = ::open(target.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    check(fd >= 0, "open(O_CREAT|O_CLOEXEC) succeeds");
    if (fd >= 0) {
      check(::fcntl(fd, F_GETFD) == FD_CLOEXEC, "O_CLOEXEC sets non-inheritable handle");
      DWORD hinfo = 0;
      HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
      check(::GetHandleInformation(h, &hinfo) && ((hinfo & HANDLE_FLAG_INHERIT) == 0),
            "Win32 handle has HANDLE_FLAG_INHERIT cleared under O_CLOEXEC");
      check(::fcntl(fd, F_SETFD, 0) == 0 && ::fcntl(fd, F_GETFD) == 0, "fcntl(F_SETFD, 0) clears CLOEXEC");
      check(::fcntl(fd, F_SETFD, FD_CLOEXEC) == 0 && ::fcntl(fd, F_GETFD) == FD_CLOEXEC,
            "fcntl(F_SETFD, FD_CLOEXEC) restores CLOEXEC");
      const char payload[] = "KEEP_INTACT_PAYLOAD";
      check(::write(fd, payload, sizeof(payload) - 1) == static_cast<ssize_t>(sizeof(payload) - 1),
            "write target payload");
      check(::fsync(fd) == 0, "fsync regular file succeeds");
      ::close(fd);
    }
  }

  // O_DIRECTORY opens a real directory and rejects regular files with ENOTDIR.
  {
    const int dfd = ::open(sub_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    check(dfd >= 0, "open(O_RDONLY|O_DIRECTORY) succeeds on directory");
    if (dfd >= 0) {
      check(::fsync(dfd) == 0, "fsync on directory handle succeeds");
      ::close(dfd);
    }
    errno = 0;
    const int notdir = ::open(target.c_str(), O_RDONLY | O_DIRECTORY);
    check(notdir < 0 && errno == ENOTDIR, "open(O_DIRECTORY) rejects regular file with ENOTDIR");
  }

  // Symlink / reparse point tests (skip only if host lacks symlink privilege).
  std::error_code ec;
  std::filesystem::create_symlink(target, sym, ec);
  if (!ec) {
    errno = 0;
    const int r1 = ::open(sym.c_str(), O_RDONLY | O_NOFOLLOW);
    check(r1 < 0 && errno == ELOOP, "atomic open(O_RDONLY|O_NOFOLLOW) rejects file symlink with ELOOP");
    if (r1 >= 0) ::close(r1);

    // O_CREAT|O_TRUNC|O_NOFOLLOW must NOT truncate symlink target.
    errno = 0;
    const int r2 = ::open(sym.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    check(r2 < 0 && errno == ELOOP, "atomic open(O_CREAT|O_TRUNC|O_NOFOLLOW) rejects symlink with ELOOP");
    if (r2 >= 0) ::close(r2);
    check(std::filesystem::file_size(target) == 19, "O_TRUNC|O_NOFOLLOW did not truncate symlink target");

    // Dangling symlink must also fail with ELOOP.
    std::filesystem::create_symlink(td.dir / "nonexistent_target.bin", dangling, ec);
    if (!ec) {
      errno = 0;
      const int r3 = ::open(dangling.c_str(), O_RDONLY | O_NOFOLLOW);
      check(r3 < 0 && errno == ELOOP, "atomic open(O_NOFOLLOW) rejects dangling symlink with ELOOP");
      if (r3 >= 0) ::close(r3);
    }

    // Directory symlink must fail with ELOOP under O_NOFOLLOW.
    std::filesystem::create_directory_symlink(sub_dir, dir_sym, ec);
    if (!ec) {
      errno = 0;
      const int r4 = ::open(dir_sym.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
      check(r4 < 0 && errno == ELOOP, "atomic open(O_DIRECTORY|O_NOFOLLOW) rejects directory symlink with ELOOP");
      if (r4 >= 0) ::close(r4);
    }

    // utimensat(AT_SYMLINK_NOFOLLOW) must not alter target mtime; pre-1970 negative tv_sec must not wrap.
    struct stat target_before{};
    check(::stat(target.c_str(), &target_before) == 0, "stat(target) before utimensat");
    struct timespec old_ts[2] = {{-86400, 123000000}, {-86400, 456000000}};
    check(::utimensat(AT_FDCWD, sym.c_str(), old_ts, AT_SYMLINK_NOFOLLOW) == 0,
          "utimensat(AT_SYMLINK_NOFOLLOW) with pre-1970 tv_sec succeeds on symlink");
    struct stat target_after{};
    check(::stat(target.c_str(), &target_after) == 0, "stat(target) after symlink utimensat");
    check(target_after.st_mtim.tv_sec == target_before.st_mtim.tv_sec &&
              target_after.st_mtim.tv_nsec == target_before.st_mtim.tv_nsec,
          "utimensat(AT_SYMLINK_NOFOLLOW) left target mtime untouched");
    struct stat sym_st{};
    check(::lstat(sym.c_str(), &sym_st) == 0 && sym_st.st_mtim.tv_sec == -86400,
          "lstat observes negative pre-1970 mtime set on symlink");
  } else {
    std::printf("note: symlink creation unavailable on host (%s); symlink subchecks skipped\n",
                ec.message().c_str());
  }
}

inline std::string path_to_utf8(const std::filesystem::path& p) {
  const auto u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

inline std::filesystem::path path_from_utf8(const std::string& s) {
  return std::filesystem::path(
      std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

void test_utf8_paths_and_mkstemp_mkdtemp() {
  TempDir td("utf8");
  const auto u8dir = td.dir / path_from_utf8("caf\xc3\xa9_\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e");
  std::filesystem::create_directories(u8dir);
  const auto u8file = u8dir / path_from_utf8("shard_\xce\xb1\xce\xb2.bin");
  const std::string u8str = path_to_utf8(u8file);

  const int fd = ::open(u8str.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  check(fd >= 0, "open(const char* UTF-8) succeeds on non-ASCII path");
  if (fd >= 0) {
    const char msg[] = "UTF8_OK";
    check(::write(fd, msg, 7) == 7, "write to UTF-8 path");
    struct stat fst{};
    check(::fstat(fd, &fst) == 0 && fst.st_size == 7 && fst.st_ino != 0 && fst.st_ctim.tv_sec > 0,
          "fstat populates 64-bit st_ino and NTFS st_ctim");
    ::close(fd);
    struct stat pst{};
    check(::stat(u8str.c_str(), &pst) == 0 && pst.st_ino == fst.st_ino && pst.st_dev == fst.st_dev,
          "stat(const char* UTF-8) matches fstat inode/dev");
    check(::unlink(u8str.c_str()) == 0, "unlink(const char* UTF-8) removes file");
    check(!std::filesystem::exists(u8file), "unlinked UTF-8 file is gone");
  }

  // mkstemp / mkdtemp (noexcept, BCryptGenRandom + owner-only DACL).
  std::string f_tmpl = path_to_utf8(u8dir / "tmpf_XXXXXX");
  std::vector<char> f_buf(f_tmpl.begin(), f_tmpl.end());
  f_buf.push_back('\0');
  const int tfd = ::mkstemp(f_buf.data());
  check(tfd >= 0, "mkstemp on UTF-8 directory succeeds");
  if (tfd >= 0) {
    ::close(tfd);
    check(::unlink(f_buf.data()) == 0, "unlink mkstemp file");
  }

  std::string d_tmpl = path_to_utf8(u8dir / "tmpd_XXXXXX");
  std::vector<char> d_buf(d_tmpl.begin(), d_tmpl.end());
  d_buf.push_back('\0');
  char* d_out = ::mkdtemp(d_buf.data());
  check(d_out != nullptr && std::filesystem::is_directory(path_from_utf8(d_out)),
        "mkdtemp on UTF-8 directory creates directory");
}

void test_threaded_pread_pwrite_offset_invariance() {
  TempDir td("pread");
  const auto p = td.dir / "concurrent.bin";
  constexpr std::size_t kSize = 1024 * 1024;
  std::vector<std::uint8_t> data(kSize);
  for (std::size_t i = 0; i < kSize; ++i) {
    data[i] = static_cast<std::uint8_t>((i * 131u + 17u) & 0xffu);
  }

  const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  check(fd >= 0, "open concurrent pread/pwrite file");
  if (fd < 0) return;

  // Populate via pwrite while file pointer stays at 0.
  check(::lseek(fd, 0, SEEK_CUR) == 0, "initial file offset is 0");
  check(::pwrite(fd, data.data(), data.size(), 0) == static_cast<ssize_t>(data.size()), "pwrite 1 MiB succeeds");
  check(::lseek(fd, 0, SEEK_CUR) == 0, "pwrite did NOT mutate kernel CurrentByteOffset");

  // Advance sequential cursor to 12345 and verify concurrent pread workers never disturb it.
  constexpr off_t kStartOff = 12345;
  check(::lseek(fd, kStartOff, SEEK_SET) == kStartOff, "lseek to 12345");

  std::atomic<bool> worker_ok{true};
  std::vector<std::thread> workers;
  for (int t = 0; t < 8; ++t) {
    workers.emplace_back([&, t] {
      std::vector<std::uint8_t> buf(4096);
      for (int iter = 0; iter < 64; ++iter) {
        const std::size_t off = static_cast<std::size_t>((t * 65537 + iter * 4099) % (kSize - 4096));
        const ssize_t got = ::pread(fd, buf.data(), buf.size(), static_cast<off_t>(off));
        if (got != static_cast<ssize_t>(buf.size()) ||
            std::memcmp(buf.data(), data.data() + off, buf.size()) != 0) {
          worker_ok.store(false);
          return;
        }
      }
    });
  }

  // Concurrently read sequentially from kStartOff while 8 pread threads hammer the same fd.
  std::vector<std::uint8_t> seq_buf(8192);
  std::size_t seq_done = 0;
  while (seq_done < seq_buf.size()) {
    const ssize_t got = ::read(fd, seq_buf.data() + seq_done, 256);
    if (got <= 0) break;
    seq_done += static_cast<std::size_t>(got);
  }
  for (auto& th : workers) th.join();

  check(worker_ok.load(), "8 concurrent pread worker threads read bit-exact slices");
  check(seq_done == seq_buf.size() &&
            std::memcmp(seq_buf.data(), data.data() + kStartOff, seq_buf.size()) == 0,
        "sequential read() matches exact bytes from kStartOff despite concurrent pread()");
  check(::lseek(fd, 0, SEEK_CUR) == kStartOff + static_cast<off_t>(seq_buf.size()),
        "kernel CurrentByteOffset advanced solely by sequential read()");

  // pread at/past EOF returns 0 without mutating cursor.
  std::uint8_t dummy = 0;
  check(::pread(fd, &dummy, 1, static_cast<off_t>(kSize)) == 0, "pread at EOF returns 0");
  check(::lseek(fd, 0, SEEK_CUR) == kStartOff + static_cast<off_t>(seq_buf.size()),
        "pread at EOF left CurrentByteOffset untouched");
  ::close(fd);
}

void test_setenv_empty_and_unsetenv() {
  const char* kVar = "INGINE_WIN_COMPAT_EMPTY_TEST_1294B";
  const wchar_t* kWVar = L"INGINE_WIN_COMPAT_EMPTY_TEST_1294B";
  check(::setenv(kVar, "1", 1) == 0, "setenv non-empty succeeds");
  check(std::getenv(kVar) != nullptr && std::strcmp(std::getenv(kVar), "1") == 0,
        "getenv observes non-empty value");

  // Setting empty value must NOT delete the Win32 env var and must clear stale '1' from getenv.
  check(::setenv(kVar, "", 1) == 0, "setenv empty string succeeds");
  ::SetLastError(ERROR_SUCCESS);
  const DWORD n = ::GetEnvironmentVariableW(kWVar, nullptr, 0);
  wchar_t ebuf[4] = {L'X', L'Y', 0, 0};
  const DWORD n2 = ::GetEnvironmentVariableW(kWVar, ebuf, 4);
  check(n == 1 && n2 == 0 && ::GetLastError() == ERROR_SUCCESS && ebuf[0] == L'\0',
        "setenv(name, \"\", 1) preserves empty var in Win32 environment block (not deleted)");
  const char* after_empty = std::getenv(kVar);
  check(after_empty == nullptr || after_empty[0] == '\0',
        "getenv does not return stale non-empty value after setenv(name, \"\", 1)");

  // overwrite=0 must respect the existing empty var.
  check(::setenv(kVar, "should_not_overwrite", 0) == 0, "setenv(overwrite=0) returns 0");
  ::SetLastError(ERROR_SUCCESS);
  check(::GetEnvironmentVariableW(kWVar, nullptr, 0) == 1,
        "setenv(overwrite=0) did not clobber existing empty env var");

  check(::unsetenv(kVar) == 0, "unsetenv succeeds");
  ::SetLastError(ERROR_SUCCESS);
  check(::GetEnvironmentVariableW(kWVar, nullptr, 0) == 0 && ::GetLastError() == ERROR_ENVVAR_NOT_FOUND,
        "unsetenv deletes var from Win32 environment block");
  check(std::getenv(kVar) == nullptr, "unsetenv clears var from UCRT getenv");
}

void test_mman_edge_cases() {
  TempDir td("mman");
  const auto empty_p = td.dir / "empty.bin";
  const auto small_p = td.dir / "small.bin";

  // 0-byte file must fail with EINVAL (not EACCES).
  {
    const int fd = ::open(empty_p.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    check(fd >= 0, "create 0-byte file");
    if (fd >= 0) {
      errno = 0;
      void* p = ::mmap(nullptr, 4096, PROT_READ, MAP_SHARED, fd, 0);
      check(p == MAP_FAILED && errno == EINVAL, "mmap(0-byte file) fails cleanly with EINVAL");
      ::close(fd);
    }
  }

  // Small file: overflow check, trailing-page mapping through EOF, and partial-munmap refusal.
  {
    const int fd = ::open(small_p.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    check(fd >= 0, "create small file");
    if (fd >= 0) {
      std::vector<std::uint8_t> buf(70000, 0x5au);
      buf[65536 + 7] = 0x3cu;
      check(::write(fd, buf.data(), buf.size()) == static_cast<ssize_t>(buf.size()), "write 70000 B");

      // Overflow check on length + delta when offset is unaligned to 64 KiB granularity.
      errno = 0;
      void* ovf = ::mmap(nullptr, std::numeric_limits<std::size_t>::max() - 10, PROT_READ, MAP_SHARED, fd, 1024);
      check(ovf == MAP_FAILED && errno == EOVERFLOW, "mmap rejects length+delta overflow with EOVERFLOW");

      // Map past file_size (page-rounded trailing length) starting at offset 65536 + 7.
      void* mp = ::mmap(nullptr, 8192, PROT_READ, MAP_SHARED, fd, 65536 + 7);
      check(mp != MAP_FAILED, "mmap with unaligned offset + trailing length past EOF succeeds");
      if (mp != MAP_FAILED) {
        check(static_cast<const std::uint8_t*>(mp)[0] == 0x3cu, "mmap unaligned offset reads exact byte");
        // Partial munmap must fail closed with ENOSYS without tearing down the view.
        errno = 0;
        check(::munmap(mp, 4096) == -1 && errno == ENOSYS, "partial munmap fails closed with ENOSYS");
        check(static_cast<const std::uint8_t*>(mp)[0] == 0x3cu, "mapping remains readable after refused partial munmap");
        check(::munmap(mp, 8192) == 0, "full munmap succeeds");
      }
      ::close(fd);
    }
  }
}

}  // namespace

int main() {
  test_off_t_and_rusage();
  test_nofollow_cloexec_and_directory_fsync();
  test_utf8_paths_and_mkstemp_mkdtemp();
  test_threaded_pread_pwrite_offset_invariance();
  test_setenv_empty_and_unsetenv();
  test_mman_edge_cases();
  std::printf("core_win_compat: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
#endif
