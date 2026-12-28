#pragma once
// Page-aligned POSIX/Linux dormant anonymous buffer reclamation (zero external dependencies).
// Adopted from verified general-stack v1.1 primitive (snap-f9d2c14672945e8a151e1117).
// Reclaims ONLY fully interior OS pages via madvise(..., MADV_DONTNEED), leaving partial
// neighbor pages and guard metadata strictly untouched and bit-exact.
// Default-OFF reversible: passing enabled=false performs zero syscalls and returns ok=true.

#include <cstddef>
#include <cstdint>

#if defined(__linux__) || defined(__unix__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ingine {

struct DormantReclaimResult {
  bool attempted = false;
  bool ok = false;
  std::size_t page_size = 0;
  std::size_t advised_bytes = 0;
};

inline DormantReclaimResult reclaim_dormant_pages(void* ptr,
                                                  std::size_t len_bytes,
                                                  bool enabled = false) noexcept {
  DormantReclaimResult res{};
  if (!enabled) {
    res.ok = true;
    return res;  // Strict Toggle-OFF no-op identity.
  }
#if defined(__linux__) && defined(MADV_DONTNEED)
  const long ps = ::sysconf(_SC_PAGESIZE);
  if (ptr == nullptr || ps <= 0 || len_bytes == 0u) {
    return res;
  }
  const std::size_t page = static_cast<std::size_t>(ps);
  res.page_size = page;

  const std::uintptr_t start = reinterpret_cast<std::uintptr_t>(ptr);
  const std::uintptr_t end = start + len_bytes;
  if (end < start) {
    return res;  // Pointer arithmetic overflow guard.
  }

  // Round start UP and end DOWN so partial boundary pages / guard bytes are never disturbed.
  const std::uintptr_t aligned_start = (start + (page - 1u)) & ~(page - 1u);
  const std::uintptr_t aligned_end = end & ~(page - 1u);
  if (aligned_end <= aligned_start) {
    res.ok = true;
    return res;
  }

  const std::size_t advised = static_cast<std::size_t>(aligned_end - aligned_start);
  res.attempted = true;
  if (::madvise(reinterpret_cast<void*>(aligned_start), advised, MADV_DONTNEED) == 0) {
    res.ok = true;
    res.advised_bytes = advised;
  }
#else
  (void)ptr;
  (void)len_bytes;
  res.ok = true;
#endif
  return res;
}

}  // namespace ingine
