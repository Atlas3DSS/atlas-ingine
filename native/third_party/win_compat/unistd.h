// Minimal Windows-only POSIX compatibility shim for MSVC builds of atlas-ingine.
// Only added to include paths under if(WIN32) in native/CMakeLists.txt.
#pragma once

#if !defined(_WIN32)
#error "win_compat/unistd.h must only be included on Windows"
#endif

#if defined(_MSC_VER) && (!defined(_CRT_DECLARE_NONSTDC_NAMES) || _CRT_DECLARE_NONSTDC_NAMES != 0)
#error "win_compat/unistd.h requires _CRT_DECLARE_NONSTDC_NAMES=0 on MSVC so off_t and struct stat are 64-bit"
#endif

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include <bcrypt.h>
#include <sddl.h>
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>

#include <cerrno>
#include <climits>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>

#if defined(_MSC_VER)
#pragma comment(lib, "bcrypt.lib")
#pragma comment(lib, "advapi32.lib")
#endif

#ifndef _INGINE_SSIZE_T_DEFINED
#define _INGINE_SSIZE_T_DEFINED
using ssize_t = std::ptrdiff_t;
#endif

#ifndef _INGINE_PID_T_DEFINED
#define _INGINE_PID_T_DEFINED
using pid_t = int;
#endif

#ifndef _INGINE_OFF_T_DEFINED
#define _INGINE_OFF_T_DEFINED
using off_t = std::int64_t;
static_assert(sizeof(off_t) >= 8, "64-bit off_t required on Windows");
#endif

#ifndef _INGINE_WIN_STAT64_DEFINED
#define _INGINE_WIN_STAT64_DEFINED
struct stat {
  std::uint64_t st_dev = 0;
  std::uint64_t st_ino = 0;
  unsigned short st_mode = 0;
  short st_nlink = 0;
  short st_uid = 0;
  short st_gid = 0;
  std::uint64_t st_rdev = 0;
  std::int64_t st_size = 0;
  std::time_t st_atime = 0;
  std::time_t st_mtime = 0;
  std::time_t st_ctime = 0;
  struct timespec st_atim{};
  struct timespec st_mtim{};
  struct timespec st_ctim{};
};
#endif

#ifndef UTIME_NOW
#define UTIME_NOW ((1l << 30) - 1l)
#define UTIME_OMIT ((1l << 30) - 2l)
#endif

#ifndef O_RDONLY
#define O_RDONLY _O_RDONLY
#define O_WRONLY _O_WRONLY
#define O_RDWR _O_RDWR
#define O_CREAT _O_CREAT
#define O_TRUNC _O_TRUNC
#define O_EXCL _O_EXCL
#define O_APPEND _O_APPEND
#endif

// Map O_CLOEXEC to UCRT _O_NOINHERIT and keep POSIX-only bits outside UCRT's _O_* range.
#ifndef O_CLOEXEC
#define O_CLOEXEC _O_NOINHERIT
#endif
#ifndef O_DIRECT
#define O_DIRECT 0x00400000
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0x00800000
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0x01000000
#endif

#ifndef F_GETFD
#define F_GETFD 1
#endif
#ifndef F_SETFD
#define F_SETFD 2
#endif
#ifndef FD_CLOEXEC
#define FD_CLOEXEC 1
#endif

#ifndef AT_FDCWD
#define AT_FDCWD (-100)
#endif
#ifndef AT_SYMLINK_NOFOLLOW
#define AT_SYMLINK_NOFOLLOW 0x100
#endif

#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif

#ifndef POSIX_FADV_NORMAL
#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
#endif

#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE 30
#endif
#ifndef _SC_PAGE_SIZE
#define _SC_PAGE_SIZE _SC_PAGESIZE
#endif

#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#endif

inline int ingine_win_last_error_to_errno(DWORD err) noexcept {
  switch (err) {
    case ERROR_SUCCESS:
      return 0;
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
    case ERROR_INVALID_NAME:
    case ERROR_BAD_PATHNAME:
      return ENOENT;
    case ERROR_FILE_EXISTS:
    case ERROR_ALREADY_EXISTS:
      return EEXIST;
    case ERROR_ACCESS_DENIED:
    case ERROR_SHARING_VIOLATION:
    case ERROR_LOCK_VIOLATION:
      return EACCES;
    case ERROR_DIRECTORY:
      return ENOTDIR;
    case ERROR_TOO_MANY_OPEN_FILES:
      return EMFILE;
    case ERROR_DISK_FULL:
    case ERROR_HANDLE_DISK_FULL:
      return ENOSPC;
    case ERROR_INVALID_HANDLE:
      return EBADF;
    case ERROR_INVALID_PARAMETER:
      return EINVAL;
    case ERROR_CANT_RESOLVE_FILENAME:
      return ELOOP;
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_OUTOFMEMORY:
      return ENOMEM;
    default:
      return EIO;
  }
}

inline bool ingine_win_utf8_to_wide(const char* utf8, std::wstring& out) noexcept {
  if (!utf8) {
    errno = EINVAL;
    return false;
  }
  if (utf8[0] == '\0') {
    out.clear();
    return true;
  }
  const int needed = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, nullptr, 0);
  if (needed <= 0) {
    const DWORD err = ::GetLastError();
    errno = (err == ERROR_NO_UNICODE_TRANSLATION) ? EILSEQ : ingine_win_last_error_to_errno(err);
    return false;
  }
  try {
    out.resize(static_cast<std::size_t>(needed));
  } catch (...) {
    errno = ENOMEM;
    return false;
  }
  const int written = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, &out[0], needed);
  if (written <= 0) {
    errno = ingine_win_last_error_to_errno(::GetLastError());
    return false;
  }
  out.resize(static_cast<std::size_t>(written - 1));
  return true;
}

inline int open(const wchar_t* path, int flags, int mode = 0644) noexcept {
  if (!path || path[0] == L'\0') {
    errno = (path && path[0] == L'\0') ? ENOENT : EINVAL;
    return -1;
  }
  const int accmode = flags & (O_RDONLY | O_WRONLY | O_RDWR);
  if ((flags & O_DIRECTORY) && (accmode != O_RDONLY || (flags & (O_CREAT | O_TRUNC | O_APPEND)))) {
    errno = EISDIR;
    return -1;
  }

  DWORD desired_access = 0;
  if (flags & O_DIRECTORY) {
    desired_access = FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
  } else if (accmode == O_RDONLY) {
    desired_access = GENERIC_READ;
  } else if (accmode == O_WRONLY) {
    desired_access = GENERIC_WRITE;
  } else {
    desired_access = GENERIC_READ | GENERIC_WRITE;
  }

  // Defer truncation under O_NOFOLLOW until the open handle is verified not to be a reparse point.
  const bool defer_trunc = ((flags & O_NOFOLLOW) != 0) && ((flags & O_TRUNC) != 0) && ((flags & O_EXCL) == 0);
  DWORD disp = OPEN_EXISTING;
  if (flags & O_DIRECTORY) {
    disp = OPEN_EXISTING;
  } else if ((flags & O_CREAT) && (flags & O_EXCL)) {
    disp = CREATE_NEW;
  } else if (defer_trunc) {
    disp = (flags & O_CREAT) ? OPEN_ALWAYS : OPEN_EXISTING;
  } else if ((flags & O_CREAT) && (flags & O_TRUNC)) {
    disp = CREATE_ALWAYS;
  } else if (flags & O_CREAT) {
    disp = OPEN_ALWAYS;
  } else if (flags & O_TRUNC) {
    disp = TRUNCATE_EXISTING;
  }

  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.lpSecurityDescriptor = nullptr;
  sa.bInheritHandle = (flags & O_CLOEXEC) ? FALSE : TRUE;

  DWORD file_flags = FILE_ATTRIBUTE_NORMAL;
  if ((flags & O_CREAT) && ((mode & 0222) == 0)) {
    file_flags = FILE_ATTRIBUTE_READONLY;
  }
  if (flags & O_NOFOLLOW) {
    // Open the reparse point itself atomically (including directory symlinks/junctions) so we can
    // inspect FileAttributeTagInfo on the open handle with zero TOCTOU window.
    file_flags |= FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS;
  } else if ((flags & O_DIRECTORY) || accmode == O_RDONLY) {
    file_flags |= FILE_FLAG_BACKUP_SEMANTICS;
  }

  const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
  HANDLE h = ::CreateFileW(path, desired_access, share, &sa, disp, file_flags, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    errno = ingine_win_last_error_to_errno(::GetLastError());
    return -1;
  }

  FILE_ATTRIBUTE_TAG_INFO tag_info{};
  const BOOL got_tag = ::GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag_info, sizeof(tag_info));
  if (!got_tag) {
    if ((flags & (O_NOFOLLOW | O_DIRECTORY)) || ::GetFileType(h) == FILE_TYPE_DISK) {
      const DWORD err = ::GetLastError();
      ::CloseHandle(h);
      errno = (flags & O_NOFOLLOW) ? ELOOP : ingine_win_last_error_to_errno(err);
      return -1;
    }
  } else {
    if ((flags & O_NOFOLLOW) && (tag_info.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
      // Fail closed on all reparse points (symlinks, junctions, mount points, WSL links, and
      // unhydrated cloud placeholders whose raw FILE_FLAG_OPEN_REPARSE_POINT handle is not data).
      ::CloseHandle(h);
      errno = ELOOP;
      return -1;
    }
    const bool is_dir = (tag_info.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    if ((flags & O_DIRECTORY) && !is_dir) {
      ::CloseHandle(h);
      errno = ENOTDIR;
      return -1;
    }
    if (!(flags & O_DIRECTORY) && is_dir &&
        (accmode != O_RDONLY || (flags & (O_CREAT | O_TRUNC | O_APPEND)))) {
      ::CloseHandle(h);
      errno = EISDIR;
      return -1;
    }
  }

  if (defer_trunc) {
    LARGE_INTEGER zero{};
    if (!::SetFilePointerEx(h, zero, nullptr, FILE_BEGIN) || !::SetEndOfFile(h)) {
      const DWORD err = ::GetLastError();
      ::CloseHandle(h);
      errno = ingine_win_last_error_to_errno(err);
      return -1;
    }
  }

  int crt_flags = _O_BINARY;
  if (accmode == O_RDONLY) {
    crt_flags |= _O_RDONLY;
  } else if (accmode == O_WRONLY) {
    crt_flags |= _O_WRONLY;
  } else {
    crt_flags |= _O_RDWR;
  }
  if (flags & O_APPEND) crt_flags |= _O_APPEND;
  if (flags & O_CLOEXEC) crt_flags |= _O_NOINHERIT;

  const int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(h), crt_flags);
  if (fd < 0) {
    ::CloseHandle(h);
    errno = EMFILE;
    return -1;
  }
  return fd;
}

inline int open(const char* path, int flags, int mode = 0644) noexcept {
  std::wstring wpath;
  if (!ingine_win_utf8_to_wide(path, wpath)) return -1;
  return open(wpath.c_str(), flags, mode);
}

inline int close(int fd) noexcept {
  if (fd < 0) {
    errno = EBADF;
    return -1;
  }
  return ::_close(fd);
}

inline int dup(int fd) noexcept {
  if (fd < 0) {
    errno = EBADF;
    return -1;
  }
  return ::_dup(fd);
}

inline int fcntl(int fd, int cmd, ...) noexcept {
  if (fd < 0) {
    errno = EBADF;
    return -1;
  }
  const intptr_t osf = ::_get_osfhandle(fd);
  if (osf == -1) {
    errno = EBADF;
    return -1;
  }
  HANDLE h = reinterpret_cast<HANDLE>(osf);
  if (cmd == F_GETFD) {
    DWORD info = 0;
    if (!::GetHandleInformation(h, &info)) {
      errno = ingine_win_last_error_to_errno(::GetLastError());
      return -1;
    }
    return (info & HANDLE_FLAG_INHERIT) ? 0 : FD_CLOEXEC;
  }
  if (cmd == F_SETFD) {
    va_list ap;
    va_start(ap, cmd);
    const int arg = va_arg(ap, int);
    va_end(ap);
    const DWORD flags = (arg & FD_CLOEXEC) ? 0u : HANDLE_FLAG_INHERIT;
    if (!::SetHandleInformation(h, HANDLE_FLAG_INHERIT, flags)) {
      errno = ingine_win_last_error_to_errno(::GetLastError());
      return -1;
    }
    return 0;
  }
  errno = ENOSYS;
  return -1;
}

inline struct timespec ingine_win_ticks_to_timespec(std::int64_t ticks_100ns) noexcept {
  constexpr std::int64_t kEpochDiff100ns = 116444736000000000ll;
  const std::int64_t delta = ticks_100ns - kEpochDiff100ns;
  std::int64_t sec = delta / 10000000ll;
  std::int64_t rem = delta % 10000000ll;
  if (rem < 0) {
    rem += 10000000ll;
    --sec;
  }
  struct timespec ts{};
  ts.tv_sec = static_cast<std::time_t>(sec);
  ts.tv_nsec = static_cast<long>(rem * 100ll);
  return ts;
}

inline struct timespec ingine_win_filetime_to_timespec(const FILETIME& ft) noexcept {
  const std::uint64_t u =
      (static_cast<std::uint64_t>(ft.dwHighDateTime) << 32) | static_cast<std::uint64_t>(ft.dwLowDateTime);
  if (u == 0) return {};
  return ingine_win_ticks_to_timespec(static_cast<std::int64_t>(u));
}

inline bool ingine_win_fill_stat_from_handle(HANDLE h, struct stat* st) noexcept {
  std::memset(st, 0, sizeof(*st));
  BY_HANDLE_FILE_INFORMATION bhfi{};
  if (!::GetFileInformationByHandle(h, &bhfi)) {
    return false;
  }
  st->st_dev = static_cast<std::uint64_t>(bhfi.dwVolumeSerialNumber);
  st->st_ino = (static_cast<std::uint64_t>(bhfi.nFileIndexHigh) << 32) |
               static_cast<std::uint64_t>(bhfi.nFileIndexLow);
  st->st_size = (static_cast<std::int64_t>(bhfi.nFileSizeHigh) << 32) |
                static_cast<std::int64_t>(bhfi.nFileSizeLow);
  st->st_nlink = static_cast<short>(
      bhfi.nNumberOfLinks > static_cast<DWORD>(SHRT_MAX) ? static_cast<DWORD>(SHRT_MAX) : bhfi.nNumberOfLinks);
  unsigned short mode = (bhfi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? _S_IFDIR : _S_IFREG;
  mode |= _S_IREAD;
  if (!(bhfi.dwFileAttributes & FILE_ATTRIBUTE_READONLY)) mode |= _S_IWRITE;
  st->st_mode = mode;

  st->st_atim = ingine_win_filetime_to_timespec(bhfi.ftLastAccessTime);
  st->st_mtim = ingine_win_filetime_to_timespec(bhfi.ftLastWriteTime);
  st->st_atime = st->st_atim.tv_sec;
  st->st_mtime = st->st_mtim.tv_sec;

  FILE_BASIC_INFO fbi{};
  if (::GetFileInformationByHandleEx(h, FileBasicInfo, &fbi, sizeof(fbi)) && fbi.ChangeTime.QuadPart > 0) {
    st->st_ctim = ingine_win_ticks_to_timespec(fbi.ChangeTime.QuadPart);
  } else {
    st->st_ctim = st->st_mtim;
  }
  st->st_ctime = st->st_ctim.tv_sec;
  return true;
}

inline int fstat(int fd, struct stat* st) noexcept {
  if (fd < 0 || !st) {
    errno = fd < 0 ? EBADF : EINVAL;
    return -1;
  }
  const intptr_t osf = ::_get_osfhandle(fd);
  if (osf == -1) {
    errno = EBADF;
    return -1;
  }
  HANDLE h = reinterpret_cast<HANDLE>(osf);
  if (ingine_win_fill_stat_from_handle(h, st)) {
    return 0;
  }
  // Fallback for non-disk handles (pipes/console) where GetFileInformationByHandle is unsupported.
  struct __stat64 tmp{};
  if (::_fstat64(fd, &tmp) != 0) return -1;
  std::memset(st, 0, sizeof(*st));
  st->st_dev = static_cast<std::uint64_t>(tmp.st_dev);
  st->st_ino = static_cast<std::uint64_t>(tmp.st_ino);
  st->st_mode = tmp.st_mode;
  st->st_nlink = tmp.st_nlink;
  st->st_uid = tmp.st_uid;
  st->st_gid = tmp.st_gid;
  st->st_rdev = static_cast<std::uint64_t>(tmp.st_rdev);
  st->st_size = tmp.st_size;
  st->st_atime = tmp.st_atime;
  st->st_mtime = tmp.st_mtime;
  st->st_ctime = tmp.st_ctime;
  st->st_atim.tv_sec = tmp.st_atime;
  st->st_mtim.tv_sec = tmp.st_mtime;
  st->st_ctim.tv_sec = tmp.st_ctime;
  return 0;
}

inline int ingine_win_stat_wide(const wchar_t* path, struct stat* st, bool nofollow) noexcept {
  if (!path || !st) {
    errno = EINVAL;
    return -1;
  }
  DWORD flags = FILE_FLAG_BACKUP_SEMANTICS;
  if (nofollow) flags |= FILE_FLAG_OPEN_REPARSE_POINT;
  HANDLE h = ::CreateFileW(path, FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, flags, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    errno = ingine_win_last_error_to_errno(::GetLastError());
    return -1;
  }
  const bool ok = ingine_win_fill_stat_from_handle(h, st);
  const DWORD err = ok ? ERROR_SUCCESS : ::GetLastError();
  ::CloseHandle(h);
  if (!ok) {
    errno = ingine_win_last_error_to_errno(err);
    return -1;
  }
  return 0;
}

inline int stat(const wchar_t* path, struct stat* st) noexcept {
  return ingine_win_stat_wide(path, st, false);
}

inline int stat(const char* path, struct stat* st) noexcept {
  std::wstring wpath;
  if (!ingine_win_utf8_to_wide(path, wpath)) return -1;
  return ingine_win_stat_wide(wpath.c_str(), st, false);
}

inline int lstat(const wchar_t* path, struct stat* st) noexcept {
  return ingine_win_stat_wide(path, st, true);
}

inline int lstat(const char* path, struct stat* st) noexcept {
  std::wstring wpath;
  if (!ingine_win_utf8_to_wide(path, wpath)) return -1;
  return ingine_win_stat_wide(wpath.c_str(), st, true);
}

inline off_t lseek(int fd, off_t offset, int whence) noexcept {
  if (fd < 0) {
    errno = EBADF;
    return -1;
  }
  return static_cast<off_t>(::_lseeki64(fd, static_cast<__int64>(offset), whence));
}

inline int ftruncate(int fd, std::int64_t length) noexcept {
  if (fd < 0) {
    errno = EBADF;
    return -1;
  }
  return ::_chsize_s(fd, length) == 0 ? 0 : -1;
}

inline ssize_t read(int fd, void* buf, std::size_t count) noexcept {
  if (fd < 0) {
    errno = EBADF;
    return -1;
  }
  const unsigned int take = count > static_cast<std::size_t>(INT_MAX)
                                ? static_cast<unsigned int>(INT_MAX)
                                : static_cast<unsigned int>(count);
  return static_cast<ssize_t>(::_read(fd, buf, take));
}

inline ssize_t write(int fd, const void* buf, std::size_t count) noexcept {
  if (fd < 0) {
    errno = EBADF;
    return -1;
  }
  const unsigned int take = count > static_cast<std::size_t>(INT_MAX)
                                ? static_cast<unsigned int>(INT_MAX)
                                : static_cast<unsigned int>(count);
  return static_cast<ssize_t>(::_write(fd, buf, take));
}

namespace ingine_win_io {
// Static SRWLOCK requires zero constructor/destructor (immune to static teardown order).
inline SRWLOCK& fallback_seek_lock() noexcept {
  static SRWLOCK lock = SRWLOCK_INIT;
  return lock;
}

inline ssize_t positional_io(int fd, void* rbuf, const void* wbuf, std::size_t count, std::int64_t offset,
                             bool is_read) noexcept {
  if (fd < 0) {
    errno = EBADF;
    return -1;
  }
  if (offset < 0) {
    errno = EINVAL;
    return -1;
  }
  if (count == 0) return 0;
  if ((is_read && !rbuf) || (!is_read && !wbuf)) {
    errno = EINVAL;
    return -1;
  }
  const intptr_t osf = ::_get_osfhandle(fd);
  if (osf == -1) {
    errno = EBADF;
    return -1;
  }
  HANDLE h = reinterpret_cast<HANDLE>(osf);
  const DWORD to_io = count > 0x7fffffffu ? 0x7fffffffu : static_cast<DWORD>(count);
  const std::uint64_t uoff = static_cast<std::uint64_t>(offset);
  const DWORD access = is_read ? FILE_READ_DATA : FILE_WRITE_DATA;

  // Primary path: ReOpenFile creates an independent FILE_OBJECT with FILE_FLAG_OVERLAPPED, so:
  //   1. The original fd's kernel CurrentByteOffset is NEVER mutated.
  //   2. Concurrent pread()/pwrite() workers run in parallel without synchronous-handle lock contention.
  //   3. Because hOv is exclusive to this single I/O call, ov.hEvent = nullptr is safe.
  HANDLE hOv = ::ReOpenFile(h, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            FILE_FLAG_OVERLAPPED);
  if (hOv == INVALID_HANDLE_VALUE && ::GetLastError() == ERROR_SHARING_VIOLATION) {
    hOv = ::ReOpenFile(h, access, FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_FLAG_OVERLAPPED);
  }
  if (hOv != INVALID_HANDLE_VALUE) {
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(uoff & 0xffffffffull);
    ov.OffsetHigh = static_cast<DWORD>(uoff >> 32);
    DWORD done = 0;
    const BOOL ok = is_read ? ::ReadFile(hOv, rbuf, to_io, nullptr, &ov)
                            : ::WriteFile(hOv, wbuf, to_io, nullptr, &ov);
    if (ok) {
      const BOOL gor = ::GetOverlappedResult(hOv, &ov, &done, TRUE);
      const DWORD err = gor ? ERROR_SUCCESS : ::GetLastError();
      ::CloseHandle(hOv);
      if (!gor) {
        if (is_read && err == ERROR_HANDLE_EOF) return 0;
        errno = ingine_win_last_error_to_errno(err);
        return -1;
      }
      return static_cast<ssize_t>(done);
    }
    DWORD err = ::GetLastError();
    if (err == ERROR_IO_PENDING) {
      const BOOL gor = ::GetOverlappedResult(hOv, &ov, &done, TRUE);
      err = gor ? ERROR_SUCCESS : ::GetLastError();
      ::CloseHandle(hOv);
      if (gor) return static_cast<ssize_t>(done);
      if (is_read && err == ERROR_HANDLE_EOF) return 0;
      errno = ingine_win_last_error_to_errno(err);
      return -1;
    }
    ::CloseHandle(hOv);
    if (is_read && err == ERROR_HANDLE_EOF) return 0;
    errno = ingine_win_last_error_to_errno(err);
    return -1;
  }

  const DWORD reopen_err = ::GetLastError();
  if (reopen_err == ERROR_ACCESS_DENIED) {
    errno = EBADF;
    return -1;
  }

  // Fallback for handles where ReOpenFile is unavailable: serialize and save/restore CurrentByteOffset.
  ::AcquireSRWLockExclusive(&fallback_seek_lock());
  LARGE_INTEGER zero{};
  LARGE_INTEGER saved_pos{};
  const BOOL have_pos = ::SetFilePointerEx(h, zero, &saved_pos, FILE_CURRENT);
  OVERLAPPED ov{};
  ov.Offset = static_cast<DWORD>(uoff & 0xffffffffull);
  ov.OffsetHigh = static_cast<DWORD>(uoff >> 32);
  DWORD done = 0;
  const BOOL ok = is_read ? ::ReadFile(h, rbuf, to_io, &done, &ov)
                          : ::WriteFile(h, wbuf, to_io, &done, &ov);
  const DWORD err = ok ? ERROR_SUCCESS : ::GetLastError();
  if (have_pos) {
    (void)::SetFilePointerEx(h, saved_pos, nullptr, FILE_BEGIN);
  }
  ::ReleaseSRWLockExclusive(&fallback_seek_lock());
  if (!ok) {
    if (is_read && err == ERROR_HANDLE_EOF) return 0;
    errno = ingine_win_last_error_to_errno(err);
    return -1;
  }
  return static_cast<ssize_t>(done);
}
}  // namespace ingine_win_io

inline ssize_t pread(int fd, void* buf, std::size_t count, std::int64_t offset) noexcept {
  return ingine_win_io::positional_io(fd, buf, nullptr, count, offset, true);
}

inline ssize_t pwrite(int fd, const void* buf, std::size_t count, std::int64_t offset) noexcept {
  return ingine_win_io::positional_io(fd, nullptr, buf, count, offset, false);
}

inline int fsync(int fd) noexcept {
  if (fd < 0) {
    errno = EBADF;
    return -1;
  }
  const intptr_t osf = ::_get_osfhandle(fd);
  if (osf == -1) {
    errno = EBADF;
    return -1;
  }
  HANDLE h = reinterpret_cast<HANDLE>(osf);
  if (::FlushFileBuffers(h)) return 0;
  const DWORD err = ::GetLastError();
  if (err == ERROR_ACCESS_DENIED) {
    // Non-elevated FlushFileBuffers on a read-only directory handle returns ERROR_ACCESS_DENIED on
    // Windows; NTFS commits directory rename metadata through its journal.
    BY_HANDLE_FILE_INFORMATION bhfi{};
    if (::GetFileInformationByHandle(h, &bhfi) && (bhfi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
      return 0;
    }
  }
  errno = ingine_win_last_error_to_errno(err);
  return -1;
}
inline int fdatasync(int fd) noexcept { return fsync(fd); }

inline int unlink(const wchar_t* path) noexcept {
  if (!path) {
    errno = EINVAL;
    return -1;
  }
  if (!::DeleteFileW(path)) {
    errno = ingine_win_last_error_to_errno(::GetLastError());
    return -1;
  }
  return 0;
}

inline int unlink(const char* path) noexcept {
  std::wstring wpath;
  if (!ingine_win_utf8_to_wide(path, wpath)) return -1;
  return unlink(wpath.c_str());
}

inline pid_t getpid() noexcept { return ::_getpid(); }

inline int posix_fadvise(int, std::int64_t, std::int64_t, int) noexcept { return 0; }

inline long sysconf(int name) noexcept {
  if (name == _SC_PAGESIZE) {
    SYSTEM_INFO si{};
    ::GetSystemInfo(&si);
    return static_cast<long>(si.dwPageSize);
  }
  errno = EINVAL;
  return -1;
}

inline int setenv(const char* name, const char* value, int overwrite) noexcept {
  if (!name || !*name || std::strchr(name, '=') != nullptr) {
    errno = EINVAL;
    return -1;
  }
  std::wstring wname;
  std::wstring wval;
  if (!ingine_win_utf8_to_wide(name, wname)) return -1;
  if (!ingine_win_utf8_to_wide(value ? value : "", wval)) return -1;

  if (!overwrite) {
    ::SetLastError(ERROR_SUCCESS);
    const DWORD cur = ::GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
    if (cur > 0 || ::GetLastError() != ERROR_ENVVAR_NOT_FOUND || std::getenv(name) != nullptr) {
      return 0;
    }
  }
  if (wval.empty()) {
    // Clear any stale non-empty entry in UCRT's _environ cache first, then set an explicit empty
    // value in the Win32 environment block (do NOT leave it deleted as _putenv_s alone would).
    (void)::_wputenv_s(wname.c_str(), L"");
    if (!::SetEnvironmentVariableW(wname.c_str(), L"")) {
      errno = ingine_win_last_error_to_errno(::GetLastError());
      return -1;
    }
    return 0;
  }
  if (!::SetEnvironmentVariableW(wname.c_str(), wval.c_str())) {
    errno = ingine_win_last_error_to_errno(::GetLastError());
    return -1;
  }
  if (::_wputenv_s(wname.c_str(), wval.c_str()) != 0) {
    return -1;
  }
  return 0;
}

inline int unsetenv(const char* name) noexcept {
  if (!name || !*name || std::strchr(name, '=') != nullptr) {
    errno = EINVAL;
    return -1;
  }
  std::wstring wname;
  if (!ingine_win_utf8_to_wide(name, wname)) return -1;
  (void)::_wputenv_s(wname.c_str(), L"");
  if (!::SetEnvironmentVariableW(wname.c_str(), nullptr)) {
    const DWORD err = ::GetLastError();
    if (err != ERROR_ENVVAR_NOT_FOUND) {
      errno = ingine_win_last_error_to_errno(err);
      return -1;
    }
  }
  return 0;
}

namespace ingine_win_tmp {
inline void fill_random_bytes(std::uint8_t* dst, std::size_t n) noexcept {
  if (::BCryptGenRandom(nullptr, dst, static_cast<ULONG>(n), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0) {
    return;
  }
  // Non-throwing fallback if BCryptGenRandom is ever unavailable.
  LARGE_INTEGER qpc{};
  ::QueryPerformanceCounter(&qpc);
  std::uint64_t s = static_cast<std::uint64_t>(qpc.QuadPart) ^
                    (static_cast<std::uint64_t>(::GetCurrentProcessId()) << 32) ^
                    static_cast<std::uint64_t>(::GetCurrentThreadId()) ^
                    reinterpret_cast<std::uintptr_t>(dst);
  if (s == 0) s = 0x9e3779b97f4a7c15ull;
  for (std::size_t i = 0; i < n; ++i) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    dst[i] = static_cast<std::uint8_t>((s * 0x2545f4914f6cdd1dull) >> 56);
  }
}

struct OwnerOnlySecurity {
  PSECURITY_DESCRIPTOR sd = nullptr;
  SECURITY_ATTRIBUTES sa{};
  bool valid = false;
  OwnerOnlySecurity() noexcept {
    if (::ConvertStringSecurityDescriptorToSecurityDescriptorW(
            L"D:P(A;;GA;;;OW)", SDDL_REVISION_1, &sd, nullptr)) {
      sa.nLength = sizeof(sa);
      sa.lpSecurityDescriptor = sd;
      sa.bInheritHandle = FALSE;
      valid = true;
    }
  }
  ~OwnerOnlySecurity() noexcept {
    if (sd) ::LocalFree(sd);
  }
  SECURITY_ATTRIBUTES* get() noexcept { return valid ? &sa : nullptr; }
};
}  // namespace ingine_win_tmp

inline int mkstemp(char* tmpl) noexcept {
  if (!tmpl) {
    errno = EINVAL;
    return -1;
  }
  const std::size_t len = std::strlen(tmpl);
  if (len < 6 || std::strcmp(tmpl + len - 6, "XXXXXX") != 0) {
    errno = EINVAL;
    return -1;
  }
  static constexpr char kChars[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
  ingine_win_tmp::OwnerOnlySecurity sec;
  for (int attempt = 0; attempt < 1024; ++attempt) {
    std::uint8_t rnd[6]{};
    ingine_win_tmp::fill_random_bytes(rnd, sizeof(rnd));
    for (int i = 0; i < 6; ++i) {
      tmpl[len - 6 + i] = kChars[rnd[i] % (sizeof(kChars) - 1)];
    }
    std::wstring wpath;
    if (!ingine_win_utf8_to_wide(tmpl, wpath)) return -1;
    HANDLE h = ::CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             sec.get(), CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
      const int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDWR | _O_BINARY | _O_NOINHERIT);
      if (fd < 0) {
        ::CloseHandle(h);
        ::DeleteFileW(wpath.c_str());
        errno = EMFILE;
        return -1;
      }
      return fd;
    }
    const DWORD err = ::GetLastError();
    if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) continue;
    errno = ingine_win_last_error_to_errno(err);
    return -1;
  }
  errno = EEXIST;
  return -1;
}

inline char* mkdtemp(char* tmpl) noexcept {
  if (!tmpl) {
    errno = EINVAL;
    return nullptr;
  }
  const std::size_t len = std::strlen(tmpl);
  if (len < 6 || std::strcmp(tmpl + len - 6, "XXXXXX") != 0) {
    errno = EINVAL;
    return nullptr;
  }
  static constexpr char kChars[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
  ingine_win_tmp::OwnerOnlySecurity sec;
  for (int attempt = 0; attempt < 1024; ++attempt) {
    std::uint8_t rnd[6]{};
    ingine_win_tmp::fill_random_bytes(rnd, sizeof(rnd));
    for (int i = 0; i < 6; ++i) {
      tmpl[len - 6 + i] = kChars[rnd[i] % (sizeof(kChars) - 1)];
    }
    std::wstring wpath;
    if (!ingine_win_utf8_to_wide(tmpl, wpath)) return nullptr;
    if (::CreateDirectoryW(wpath.c_str(), sec.get())) return tmpl;
    const DWORD err = ::GetLastError();
    if (err == ERROR_ALREADY_EXISTS) continue;
    errno = ingine_win_last_error_to_errno(err);
    return nullptr;
  }
  errno = EEXIST;
  return nullptr;
}

inline bool ingine_win_timespec_to_filetime(const struct timespec& ts, FILETIME& out) noexcept {
  if (ts.tv_nsec == UTIME_NOW) {
    ::GetSystemTimeAsFileTime(&out);
    return true;
  }
  if (ts.tv_nsec < 0 || ts.tv_nsec >= 1000000000l) {
    errno = EINVAL;
    return false;
  }
  // 100-ns intervals between 1601-01-01 and 1970-01-01.
  constexpr std::int64_t kEpochDiff100ns = 116444736000000000ll;
  const std::int64_t sec = static_cast<std::int64_t>(ts.tv_sec);
  if (sec < -11644473600ll || sec > (INT64_MAX - kEpochDiff100ns) / 10000000ll) {
    errno = EINVAL;
    return false;
  }
  const std::int64_t ft_val = sec * 10000000ll + kEpochDiff100ns + static_cast<std::int64_t>(ts.tv_nsec) / 100ll;
  if (ft_val < 0) {
    errno = EINVAL;
    return false;
  }
  const std::uint64_t u = static_cast<std::uint64_t>(ft_val);
  out.dwLowDateTime = static_cast<DWORD>(u & 0xffffffffull);
  out.dwHighDateTime = static_cast<DWORD>(u >> 32);
  return true;
}

inline int ingine_win_set_handle_times(HANDLE h, const struct timespec times[2]) noexcept {
  FILETIME at{}, mt{};
  const FILETIME* pat = nullptr;
  const FILETIME* pmt = nullptr;
  if (!times) {
    ::GetSystemTimeAsFileTime(&at);
    mt = at;
    pat = &at;
    pmt = &mt;
  } else {
    if (times[0].tv_nsec != UTIME_OMIT) {
      if (!ingine_win_timespec_to_filetime(times[0], at)) {
        ::CloseHandle(h);
        return -1;
      }
      pat = &at;
    }
    if (times[1].tv_nsec != UTIME_OMIT) {
      if (!ingine_win_timespec_to_filetime(times[1], mt)) {
        ::CloseHandle(h);
        return -1;
      }
      pmt = &mt;
    }
  }
  const BOOL ok = ::SetFileTime(h, nullptr, pat, pmt);
  const DWORD err = ok ? ERROR_SUCCESS : ::GetLastError();
  ::CloseHandle(h);
  if (!ok) {
    errno = ingine_win_last_error_to_errno(err);
    return -1;
  }
  return 0;
}

inline bool ingine_win_is_abs_wide(const wchar_t* path) noexcept {
  if (!path || path[0] == L'\0') return false;
  if (path[0] == L'\\' || path[0] == L'/') return true;
  return path[1] == L':' && (path[2] == L'\\' || path[2] == L'/');
}

inline int utimensat(int dirfd, const wchar_t* path, const struct timespec times[2], int flags) noexcept {
  if (!path) {
    errno = EINVAL;
    return -1;
  }
  if ((flags & ~AT_SYMLINK_NOFOLLOW) != 0) {
    errno = EINVAL;
    return -1;
  }
  if (dirfd != AT_FDCWD && !ingine_win_is_abs_wide(path)) {
    errno = ENOSYS;
    return -1;
  }
  DWORD file_flags = FILE_FLAG_BACKUP_SEMANTICS;
  if (flags & AT_SYMLINK_NOFOLLOW) file_flags |= FILE_FLAG_OPEN_REPARSE_POINT;
  HANDLE h = ::CreateFileW(path, FILE_WRITE_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, file_flags, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    errno = ingine_win_last_error_to_errno(::GetLastError());
    return -1;
  }
  return ingine_win_set_handle_times(h, times);
}

inline int utimensat(int dirfd, const char* path, const struct timespec times[2], int flags) noexcept {
  std::wstring wpath;
  if (!ingine_win_utf8_to_wide(path, wpath)) return -1;
  return utimensat(dirfd, wpath.c_str(), times, flags);
}

inline int usleep(unsigned int usec) noexcept {
  ::Sleep((usec + 999u) / 1000u);
  return 0;
}

inline unsigned int sleep(unsigned int sec) noexcept {
  ::Sleep(sec * 1000u);
  return 0;
}
