// Minimal Windows-only sys/resource.h compatibility shim for MSVC builds of atlas-ingine.
#pragma once

#if !defined(_WIN32)
#error "win_compat/sys/resource.h must only be included on Windows"
#endif

#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif

#include <unistd.h>
#include <psapi.h>

#include <cstdint>

#ifndef RUSAGE_SELF
#define RUSAGE_SELF 0
#endif

// Use 64-bit signed counters matching LP64 Linux long to avoid LLP64 32-bit overflow on Win64.
struct rusage {
  std::int64_t ru_maxrss;
  std::int64_t ru_minflt;
  std::int64_t ru_majflt;
};

inline int getrusage(int, struct rusage* usage) noexcept {
  if (!usage) return -1;
  usage->ru_maxrss = 0;
  usage->ru_minflt = 0;
  usage->ru_majflt = 0;
  PROCESS_MEMORY_COUNTERS pmc{};
  pmc.cb = sizeof(pmc);
  if (::GetProcessMemoryInfo(::GetCurrentProcess(), &pmc, sizeof(pmc))) {
    usage->ru_maxrss = static_cast<std::int64_t>(pmc.PeakWorkingSetSize / 1024u);
    // Win32 PageFaultCount reports combined soft+hard faults; ru_majflt remains 0.
    usage->ru_minflt = static_cast<std::int64_t>(pmc.PageFaultCount);
  }
  return 0;
}
