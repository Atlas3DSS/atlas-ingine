// Demand-paged single-slab CUDA Virtual Memory Management (VMM) buffer.
// Concept adapted from qwengine (github.com/satellitedown/qwengine@40c0f48, Apache-2.0;
// @monsterlag, @saddestmartian, @SSHdotCodes, @patp). Modified by Atlas3DSS: refactored to a single
// contiguous VA slab (one coalesced cuMemCreate+cuMemMap extent per grow step), zero -lcuda link
// dependency via cudaGetDriverEntryPointByVersion, mandatory zero-initialization, and post-eviction
// shrink_to() reclaim.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
#include <cuda_runtime_api.h>
#elif defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP
#include "core/gpu_compat.h"
#else
using cudaStream_t = void*;
#endif

namespace ingine::core {

// Not thread-safe: concurrent calls on the same VmmSlabBuffer instance require external synchronization.
class VmmSlabBuffer {
 public:
  VmmSlabBuffer() noexcept = default;
  explicit VmmSlabBuffer(std::size_t reserve_bytes, int device_id = -1, bool allow_fallback = true,
                         bool force_fallback = false);
  // Destroying or move-assigning a non-empty buffer synchronizes the owning device before unmapping/freeing.
  // If synchronization fails (e.g., an active CUDA graph capture on the device), teardown logs a diagnostic to
  // stderr and intentionally leaks the underlying mapping/allocation rather than faulting in-flight GPU work.
  // Note: when capture is active on another stream on that device, CUDA's `cudaDeviceSynchronize()` also
  // invalidates that capture sequence (which must be restarted).
  ~VmmSlabBuffer() noexcept;

  VmmSlabBuffer(const VmmSlabBuffer&) = delete;
  VmmSlabBuffer& operator=(const VmmSlabBuffer&) = delete;
  VmmSlabBuffer(VmmSlabBuffer&& other) noexcept;
  VmmSlabBuffer& operator=(VmmSlabBuffer&& other) noexcept;

  // True if the runtime driver supports CUDA VMM on `device_id` (< 0 queries current device).
  static bool supported(int device_id = -1) noexcept;
  // Minimum VMM physical allocation granularity in bytes (0 if unsupported).
  static std::size_t minimum_granularity(int device_id = -1) noexcept;

  // Ensures `[0, required_bytes)` from base is backed by physical VRAM and zero-initialized on `stream`
  // (including regrow after full or partial `shrink_to()` in both VMM and fallback modes).
  // Records an internal event after every zero-initialization and orders subsequent calls on a different stream
  // via `cudaStreamWaitEvent(stream, ...)`, so cross-stream callers observe zeroed bytes safely (if a pre-existing
  // sticky CUDA error is already latched on the calling thread, the pending-zero poll preserves it and conservatively
  // treats the prior zero-initialization as still in-flight).
  // Preserves `data()` VA stability across growth (zero CUDA graph invalidation).
  // Throws std::logic_error if `stream` is currently capturing a CUDA graph when growth, zeroing, or cross-stream
  // ordering is needed.
  void ensure_committed(std::size_t required_bytes, cudaStream_t stream = nullptr);

  // Lowers the logical committed watermark to `min(logical_bytes(), keep_bytes)` and unmaps/releases trailing
  // complete extents starting at or above `keep_bytes` (aligned up to granularity), returning physical VRAM
  // reclaimed in bytes. Rejects CUDA graph capture (`std::logic_error`) and synchronizes the owning device before
  // lowering the watermark or unmapping so in-flight kernels on any stream never race with subsequent regrow
  // zero-initialization or observe unmapped VA. Note: when capture is active on a different stream, CUDA's
  // `cudaDeviceSynchronize()` detects the capture, throws `std::logic_error` before mutating buffer state, and
  // per CUDA semantics invalidates that other capture sequence (which must be restarted).
  std::size_t shrink_to(std::size_t keep_bytes, cudaStream_t stream = nullptr);

  void* data() const noexcept { return reinterpret_cast<void*>(va_base_); }
  std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }
  std::size_t mapped_bytes() const noexcept { return mapped_bytes_; }
  std::size_t logical_bytes() const noexcept { return logical_bytes_; }
  std::size_t granularity() const noexcept { return granularity_; }
  bool is_vmm() const noexcept { return is_vmm_; }
  int device_id() const noexcept { return device_id_; }

 private:
  struct Extent {
    std::uintptr_t ptr = 0;
    std::size_t bytes = 0;
    std::uint64_t handle = 0;
  };

  void release_all() noexcept;

  std::uintptr_t va_base_ = 0;
  std::size_t reserved_bytes_ = 0;
  std::size_t mapped_bytes_ = 0;
  std::size_t logical_bytes_ = 0;
  std::size_t granularity_ = 0;
  int device_id_ = -1;
  bool is_vmm_ = false;
  void* zero_ev_ = nullptr;
  unsigned long long zero_stream_id_ = 0u;
  bool zero_stream_id_valid_ = false;
  bool has_pending_zero_ = false;
  std::vector<Extent> extents_;
};

}  // namespace ingine::core
