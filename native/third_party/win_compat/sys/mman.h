// Minimal Windows-only sys/mman.h compatibility shim for MSVC builds of atlas-ingine.
// Only added to include paths under if(WIN32) in native/CMakeLists.txt.
#pragma once

#if !defined(_WIN32)
#error "win_compat/sys/mman.h must only be included on Windows"
#endif

#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>

#ifndef PROT_NONE
#define PROT_NONE 0x0
#define PROT_READ 0x1
#define PROT_WRITE 0x2
#define PROT_EXEC 0x4
#endif

#ifndef MAP_SHARED
#define MAP_SHARED 0x01
#define MAP_PRIVATE 0x02
#define MAP_FIXED 0x10
#define MAP_ANONYMOUS 0x20
#define MAP_ANON MAP_ANONYMOUS
#define MAP_NORESERVE 0x4000
#define MAP_POPULATE 0x8000
#endif

#ifndef MAP_FAILED
#define MAP_FAILED (reinterpret_cast<void*>(-1))
#endif

#ifndef MADV_NORMAL
#define MADV_NORMAL 0
#define MADV_RANDOM 1
#define MADV_SEQUENTIAL 2
#define MADV_WILLNEED 3
#define MADV_DONTNEED 4
#define MADV_HUGEPAGE 14
#endif

#ifndef POSIX_MADV_NORMAL
#define POSIX_MADV_NORMAL 0
#define POSIX_MADV_RANDOM 1
#define POSIX_MADV_SEQUENTIAL 2
#define POSIX_MADV_WILLNEED 3
#define POSIX_MADV_DONTNEED 4
#endif

namespace ingine_win_mman {

struct MappingEntry {
  void* real_base = nullptr;
  std::size_t user_length = 0;
  bool is_virtual_alloc = false;
};

// Immortal heap-allocated singletons avoid Static Destruction Order Fiasco if any static/global
// object invokes munmap() during process teardown.
inline std::mutex& table_mutex() noexcept {
  static auto* m = new std::mutex();
  return *m;
}

inline std::unordered_map<void*, MappingEntry>& table() noexcept {
  static auto* t = new std::unordered_map<void*, MappingEntry>();
  return *t;
}

}  // namespace ingine_win_mman

inline void* mmap(void* addr, std::size_t length, int prot, int flags, int fd, std::int64_t offset) noexcept {
  if (length == 0 || offset < 0) {
    errno = EINVAL;
    return MAP_FAILED;
  }
  if ((flags & MAP_FIXED) || prot == PROT_NONE) {
    // Callers such as WeightPack use PROT_NONE+MAP_FIXED opportunistically for 2 MiB alignment
    // and fall back to standard file mapping when unavailable.
    errno = ENOSYS;
    return MAP_FAILED;
  }
  (void)addr;

  if (flags & MAP_ANONYMOUS) {
    DWORD fl = PAGE_READONLY;
    if (prot & PROT_WRITE) fl = PAGE_READWRITE;
    void* p = ::VirtualAlloc(nullptr, length, MEM_COMMIT | MEM_RESERVE, fl);
    if (!p) {
      errno = ENOMEM;
      return MAP_FAILED;
    }
    try {
      std::lock_guard<std::mutex> lk(ingine_win_mman::table_mutex());
      ingine_win_mman::table()[p] = {p, length, true};
    } catch (...) {
      ::VirtualFree(p, 0, MEM_RELEASE);
      errno = ENOMEM;
      return MAP_FAILED;
    }
    return p;
  }

  if (fd < 0) {
    errno = EBADF;
    return MAP_FAILED;
  }
  const intptr_t osf = ::_get_osfhandle(fd);
  if (osf == -1) {
    errno = EBADF;
    return MAP_FAILED;
  }
  HANDLE hFile = reinterpret_cast<HANDLE>(osf);

  LARGE_INTEGER fsz{};
  if (!::GetFileSizeEx(hFile, &fsz)) {
    errno = ingine_win_last_error_to_errno(::GetLastError());
    return MAP_FAILED;
  }
  if (fsz.QuadPart <= 0) {
    // CreateFileMappingW rejects 0-byte files with ERROR_FILE_INVALID; report EINVAL cleanly.
    errno = EINVAL;
    return MAP_FAILED;
  }

  SYSTEM_INFO si{};
  ::GetSystemInfo(&si);
  const std::uint64_t gran = si.dwAllocationGranularity ? si.dwAllocationGranularity : 65536ull;
  const std::uint64_t uoff = static_cast<std::uint64_t>(offset);
  const std::uint64_t ufsz = static_cast<std::uint64_t>(fsz.QuadPart);
  if (uoff >= ufsz) {
    errno = EINVAL;
    return MAP_FAILED;
  }
  const std::uint64_t aligned_off = (uoff / gran) * gran;
  const std::size_t delta = static_cast<std::size_t>(uoff - aligned_off);
  if (length > std::numeric_limits<std::size_t>::max() - delta) {
    errno = EOVERFLOW;
    return MAP_FAILED;
  }
  const std::size_t map_len = length + delta;
  const std::uint64_t avail = ufsz - aligned_off;
  // MapViewOfFile rejects map_len > remaining file bytes with ERROR_ACCESS_DENIED; pass 0 to map
  // cleanly through the end of the final file page when callers pass a page-rounded trailing length.
  const std::size_t view_len = (static_cast<std::uint64_t>(map_len) > avail) ? 0u : map_len;

  DWORD protect = PAGE_READONLY;
  DWORD access = FILE_MAP_READ;
  if (prot & PROT_WRITE) {
    if (flags & MAP_PRIVATE) {
      protect = PAGE_WRITECOPY;
      access = FILE_MAP_COPY;
    } else {
      protect = PAGE_READWRITE;
      access = FILE_MAP_WRITE;
    }
  }
  HANDLE hMap = ::CreateFileMappingW(hFile, nullptr, protect, 0, 0, nullptr);
  if (!hMap) {
    errno = ingine_win_last_error_to_errno(::GetLastError());
    return MAP_FAILED;
  }

  void* view = ::MapViewOfFile(hMap, access,
                               static_cast<DWORD>(aligned_off >> 32),
                               static_cast<DWORD>(aligned_off & 0xffffffffull),
                               view_len);
  const DWORD view_err = view ? ERROR_SUCCESS : ::GetLastError();
  ::CloseHandle(hMap);
  if (!view) {
    errno = (view_err == ERROR_NOT_ENOUGH_MEMORY || view_err == ERROR_OUTOFMEMORY)
                ? ENOMEM
                : ingine_win_last_error_to_errno(view_err);
    return MAP_FAILED;
  }
  void* user_ptr = static_cast<std::uint8_t*>(view) + delta;
  try {
    std::lock_guard<std::mutex> lk(ingine_win_mman::table_mutex());
    ingine_win_mman::table()[user_ptr] = {view, length, false};
  } catch (...) {
    ::UnmapViewOfFile(view);
    errno = ENOMEM;
    return MAP_FAILED;
  }
  return user_ptr;
}

inline int munmap(void* addr, std::size_t length) noexcept {
  if (!addr) return 0;
  ingine_win_mman::MappingEntry entry{};
  bool found = false;
  {
    std::lock_guard<std::mutex> lk(ingine_win_mman::table_mutex());
    auto& tbl = ingine_win_mman::table();
    auto it = tbl.find(addr);
    if (it != tbl.end()) {
      if (length != 0 && length < it->second.user_length) {
        // Win32 MapViewOfFile/VirtualAlloc views cannot be partially unmapped; fail closed instead
        // of silently tearing down live memory beyond the requested prefix.
        errno = ENOSYS;
        return -1;
      }
      entry = it->second;
      tbl.erase(it);
      found = true;
    } else {
      const auto p = reinterpret_cast<std::uintptr_t>(addr);
      for (const auto& kv : tbl) {
        const auto base = reinterpret_cast<std::uintptr_t>(kv.first);
        if (p > base && p < base + kv.second.user_length) {
          errno = ENOSYS;
          return -1;
        }
      }
    }
  }
  if (!found) {
    errno = EINVAL;
    return -1;
  }
  if (entry.is_virtual_alloc) {
    if (!::VirtualFree(entry.real_base, 0, MEM_RELEASE)) {
      errno = ingine_win_last_error_to_errno(::GetLastError());
      return -1;
    }
    return 0;
  }
  if (!::UnmapViewOfFile(entry.real_base)) {
    errno = ingine_win_last_error_to_errno(::GetLastError());
    return -1;
  }
  return 0;
}

inline int madvise(void*, std::size_t, int advice) noexcept {
  if (advice == MADV_HUGEPAGE) {
    errno = ENOSYS;
    return -1;
  }
  return 0;
}

inline int posix_madvise(void*, std::size_t, int) noexcept { return 0; }
