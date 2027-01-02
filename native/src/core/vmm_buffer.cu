// Demand-paged single-slab CUDA Virtual Memory Management (VMM) buffer.
// Concept adapted from qwengine (github.com/satellitedown/qwengine@40c0f48, Apache-2.0;
// @monsterlag, @saddestmartian, @SSHdotCodes, @patp). Modified by Atlas3DSS: refactored to 1-slab
// coalesced extents, zero -lcuda link dependency, mandatory zero-initialization, and post-eviction OS reclaim.
#include "core/vmm_buffer.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace ingine::core {
namespace {

struct ScopedDevice {
  int prev = -1;
  bool switched = false;
  explicit ScopedDevice(int target) {
    if (target < 0) return;
    if (cudaGetDevice(&prev) != cudaSuccess) {
      (void)cudaGetLastError();
      prev = -1;
    }
    if (prev != target) {
      const cudaError_t err = cudaSetDevice(target);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("VmmSlabBuffer: cudaSetDevice(") + std::to_string(target) +
                                 ") failed: " + cudaGetErrorString(err));
      }
      switched = true;
    }
  }
  ~ScopedDevice() noexcept {
    if (switched && prev >= 0) {
      if (cudaSetDevice(prev) != cudaSuccess) (void)cudaGetLastError();
    }
  }
};

struct ScopedDeviceNoThrow {
  int prev = -1;
  bool switched = false;
  bool ok = true;
  explicit ScopedDeviceNoThrow(int target) noexcept {
    if (target >= 0) {
      if (cudaGetDevice(&prev) == cudaSuccess) {
        if (prev != target) {
          if (cudaSetDevice(target) == cudaSuccess) switched = true;
          else {
            (void)cudaGetLastError();
            ok = false;
          }
        }
      } else {
        (void)cudaGetLastError();
        ok = false;
      }
    }
  }
  ~ScopedDeviceNoThrow() noexcept {
    if (switched && prev >= 0) {
      if (cudaSetDevice(prev) != cudaSuccess) (void)cudaGetLastError();
    }
  }
};

bool is_capture_error(cudaError_t err) noexcept {
  return err == cudaErrorStreamCaptureUnsupported || err == cudaErrorStreamCaptureInvalidated ||
         err == cudaErrorStreamCaptureMerge || err == cudaErrorStreamCaptureUnmatched ||
         err == cudaErrorStreamCaptureUnjoined || err == cudaErrorStreamCaptureIsolation ||
         err == cudaErrorStreamCaptureImplicit || err == cudaErrorCapturedEvent;
}

std::size_t align_up_checked(std::size_t value, std::size_t alignment) {
  if (alignment <= 1u) return value;
  if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1u)) {
    throw std::overflow_error("VmmSlabBuffer: size alignment overflow");
  }
  return ((value + alignment - 1u) / alignment) * alignment;
}

void reject_stream_capture(cudaStream_t stream, const char* op_name) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const cudaError_t err = cudaStreamIsCapturing(stream, &cap);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    if (is_capture_error(err)) {
      throw std::logic_error(std::string("VmmSlabBuffer::") + op_name +
                             ": cannot map, unmap, or zero-initialize during CUDA graph capture (" +
                             cudaGetErrorString(err) + ")");
    }
    throw std::runtime_error(std::string("VmmSlabBuffer::") + op_name +
                             ": cudaStreamIsCapturing failed: " + cudaGetErrorString(err));
  }
  if (cap != cudaStreamCaptureStatusNone) {
    throw std::logic_error(std::string("VmmSlabBuffer::") + op_name +
                           ": cannot map, unmap, or zero-initialize during CUDA graph capture");
  }
}

// cudaGetDriverEntryPointByVersion was introduced in CUDA 12.5; older toolkits use the cudaMalloc fallback.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
struct VmmDriverApi {
  using FnDeviceGetAttr = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
  using FnGetGran = CUresult(CUDAAPI*)(std::size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
  using FnAddrReserve = CUresult(CUDAAPI*)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr, unsigned long long);
  using FnAddrFree = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t);
  using FnMemCreate = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, std::size_t, const CUmemAllocationProp*,
                                         unsigned long long);
  using FnMemRelease = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
  using FnMemMap = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t, std::size_t, CUmemGenericAllocationHandle,
                                      unsigned long long);
  using FnMemUnmap = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t);
  using FnMemSetAccess = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t, const CUmemAccessDesc*, std::size_t);

  FnDeviceGetAttr device_get_attr = nullptr;
  FnGetGran get_gran = nullptr;
  FnAddrReserve addr_reserve = nullptr;
  FnAddrFree addr_free = nullptr;
  FnMemCreate mem_create = nullptr;
  FnMemRelease mem_release = nullptr;
  FnMemMap mem_map = nullptr;
  FnMemUnmap mem_unmap = nullptr;
  FnMemSetAccess mem_set_access = nullptr;
  bool loaded = false;

  static const VmmDriverApi& get() noexcept {
    static const VmmDriverApi api = [] {
      VmmDriverApi a;
      auto load = [](const char* sym, auto& out) -> bool {
        void* fn = nullptr;
        cudaDriverEntryPointQueryResult st{};
        const cudaError_t err = cudaGetDriverEntryPointByVersion(sym, &fn, 12000, cudaEnableDefault, &st);
        if (err != cudaSuccess || st != cudaDriverEntryPointSuccess || fn == nullptr) {
          if (err != cudaSuccess) (void)cudaGetLastError();
          return false;
        }
        out = reinterpret_cast<std::decay_t<decltype(out)>>(fn);
        return true;
      };
      a.loaded = load("cuDeviceGetAttribute", a.device_get_attr) &&
                 load("cuMemGetAllocationGranularity", a.get_gran) && load("cuMemAddressReserve", a.addr_reserve) &&
                 load("cuMemAddressFree", a.addr_free) && load("cuMemCreate", a.mem_create) &&
                 load("cuMemRelease", a.mem_release) && load("cuMemMap", a.mem_map) &&
                 load("cuMemUnmap", a.mem_unmap) && load("cuMemSetAccess", a.mem_set_access);
      return a;
    }();
    return api;
  }
};

CUmemAllocationProp make_prop(int device_id) noexcept {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device_id;
  return prop;
}
#endif

int resolve_device(int device_id) noexcept {
  if (device_id >= 0) return device_id;
  int cur = -1;
  if (cudaGetDevice(&cur) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  return cur;
}

bool query_stream_id(cudaStream_t stream, unsigned long long* out_id) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  unsigned long long sid = 0u;
  const cudaError_t err = cudaStreamGetId(stream, &sid);
  if (err == cudaSuccess) {
    *out_id = sid;
    return true;
  }
  (void)cudaGetLastError();
#else
  (void)stream;
  (void)out_id;
#endif
  return false;
}

}  // namespace

bool VmmSlabBuffer::supported(int device_id) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
  const int dev = resolve_device(device_id);
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= dev_count) return false;
  // Force primary CUDA context initialization on `dev` before querying driver entry points / attributes.
  ScopedDeviceNoThrow guard(dev);
  if (!guard.ok) return false;
  if (cudaFree(nullptr) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const auto& api = VmmDriverApi::get();
  if (!api.loaded) return false;
  int vmm_ok = 0;
  if (api.device_get_attr(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS) {
    return false;
  }
  return vmm_ok != 0;
#else
  (void)device_id;
  return false;
#endif
}

std::size_t VmmSlabBuffer::minimum_granularity(int device_id) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
  const int dev = resolve_device(device_id);
  if (dev < 0 || !supported(dev)) return 0u;
  const auto& api = VmmDriverApi::get();
  const CUmemAllocationProp prop = make_prop(dev);
  std::size_t gran = 0;
  if (api.get_gran(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return 0u;
  return gran;
#else
  (void)device_id;
  return 0u;
#endif
}

VmmSlabBuffer::VmmSlabBuffer(std::size_t reserve_bytes, int device_id, bool allow_fallback, bool force_fallback) {
  if (reserve_bytes == 0u) return;
  const int dev = resolve_device(device_id);
  int dev_count = 0;
  const cudaError_t cnt_err = cudaGetDeviceCount(&dev_count);
  if (cnt_err != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("VmmSlabBuffer: cudaGetDeviceCount failed: ") + cudaGetErrorString(cnt_err));
  }
  if (dev < 0 || dev >= dev_count) {
    throw std::runtime_error("VmmSlabBuffer: invalid CUDA device ordinal " + std::to_string(dev) +
                             " (device count " + std::to_string(dev_count) + ")");
  }
  ScopedDevice guard(device_id_ = dev);
  // Force primary CUDA context initialization on this thread/device before calling driver VMM APIs.
  const cudaError_t init_err = cudaFree(nullptr);
  if (init_err != cudaSuccess) {
    (void)cudaGetLastError();
    device_id_ = -1;
    if (is_capture_error(init_err)) {
      throw std::logic_error(std::string("VmmSlabBuffer: cannot initialize CUDA context during graph capture (") +
                             cudaGetErrorString(init_err) + ")");
    }
    throw std::runtime_error(std::string("VmmSlabBuffer: cudaFree(0) context init failed: ") +
                             cudaGetErrorString(init_err));
  }

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
  if (!force_fallback && supported(dev)) {
    const auto& api = VmmDriverApi::get();
    const std::size_t gran = minimum_granularity(dev);
    if (gran > 0u) {
      const std::size_t aligned = align_up_checked(reserve_bytes, gran);
      CUdeviceptr va = 0;
      if (api.addr_reserve(&va, aligned, gran, 0, 0) == CUDA_SUCCESS) {
        va_base_ = static_cast<std::uintptr_t>(va);
        reserved_bytes_ = aligned;
        mapped_bytes_ = 0u;
        logical_bytes_ = 0u;
        granularity_ = gran;
        is_vmm_ = true;
        return;
      }
    }
  }
#else
  (void)force_fallback;
#endif

  if (!allow_fallback) {
    device_id_ = -1;
    throw std::runtime_error("VmmSlabBuffer: CUDA VMM unavailable or VA reservation failed");
  }
  void* ptr = nullptr;
  const cudaError_t merr = cudaMalloc(&ptr, reserve_bytes);
  if (merr != cudaSuccess) {
    (void)cudaGetLastError();
    device_id_ = -1;
    if (is_capture_error(merr)) {
      throw std::logic_error(std::string("VmmSlabBuffer: fallback cudaMalloc rejected during graph capture (") +
                             cudaGetErrorString(merr) + ")");
    }
    throw std::runtime_error(std::string("VmmSlabBuffer: fallback cudaMalloc failed: ") + cudaGetErrorString(merr));
  }
  const cudaError_t zerr = cudaMemset(ptr, 0, reserve_bytes);
  if (zerr != cudaSuccess) {
    (void)cudaGetLastError();
    if (cudaFree(ptr) != cudaSuccess) (void)cudaGetLastError();
    device_id_ = -1;
    if (is_capture_error(zerr)) {
      throw std::logic_error(std::string("VmmSlabBuffer: fallback cudaMemset rejected during graph capture (") +
                             cudaGetErrorString(zerr) + ")");
    }
    throw std::runtime_error(std::string("VmmSlabBuffer: fallback cudaMemset failed: ") + cudaGetErrorString(zerr));
  }
  // Synchronize default stream so non-blocking caller streams immediately observe zeroed memory without racing.
  const cudaError_t serr = cudaStreamSynchronize(nullptr);
  if (serr != cudaSuccess) {
    (void)cudaGetLastError();
    if (cudaFree(ptr) != cudaSuccess) (void)cudaGetLastError();
    device_id_ = -1;
    if (is_capture_error(serr)) {
      throw std::logic_error(
          std::string("VmmSlabBuffer: fallback cudaStreamSynchronize rejected during graph capture (") +
          cudaGetErrorString(serr) + ")");
    }
    throw std::runtime_error(std::string("VmmSlabBuffer: fallback cudaStreamSynchronize failed: ") +
                             cudaGetErrorString(serr));
  }
  va_base_ = reinterpret_cast<std::uintptr_t>(ptr);
  reserved_bytes_ = reserve_bytes;
  mapped_bytes_ = reserve_bytes;
  logical_bytes_ = 0u;
  granularity_ = 256u;
  is_vmm_ = false;
}

VmmSlabBuffer::~VmmSlabBuffer() noexcept { release_all(); }

VmmSlabBuffer::VmmSlabBuffer(VmmSlabBuffer&& other) noexcept
    : va_base_(std::exchange(other.va_base_, 0u)),
      reserved_bytes_(std::exchange(other.reserved_bytes_, 0u)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0u)),
      logical_bytes_(std::exchange(other.logical_bytes_, 0u)),
      granularity_(std::exchange(other.granularity_, 0u)),
      device_id_(std::exchange(other.device_id_, -1)),
      is_vmm_(std::exchange(other.is_vmm_, false)),
      zero_ev_(std::exchange(other.zero_ev_, nullptr)),
      zero_stream_id_(std::exchange(other.zero_stream_id_, 0u)),
      zero_stream_id_valid_(std::exchange(other.zero_stream_id_valid_, false)),
      has_pending_zero_(std::exchange(other.has_pending_zero_, false)),
      extents_(std::move(other.extents_)) {}

VmmSlabBuffer& VmmSlabBuffer::operator=(VmmSlabBuffer&& other) noexcept {
  if (this != &other) {
    release_all();
    va_base_ = std::exchange(other.va_base_, 0u);
    reserved_bytes_ = std::exchange(other.reserved_bytes_, 0u);
    mapped_bytes_ = std::exchange(other.mapped_bytes_, 0u);
    logical_bytes_ = std::exchange(other.logical_bytes_, 0u);
    granularity_ = std::exchange(other.granularity_, 0u);
    device_id_ = std::exchange(other.device_id_, -1);
    is_vmm_ = std::exchange(other.is_vmm_, false);
    zero_ev_ = std::exchange(other.zero_ev_, nullptr);
    zero_stream_id_ = std::exchange(other.zero_stream_id_, 0u);
    zero_stream_id_valid_ = std::exchange(other.zero_stream_id_valid_, false);
    has_pending_zero_ = std::exchange(other.has_pending_zero_, false);
    extents_ = std::move(other.extents_);
  }
  return *this;
}

void VmmSlabBuffer::release_all() noexcept {
  if (va_base_ == 0u && zero_ev_ == nullptr) return;
  ScopedDeviceNoThrow guard(device_id_);
  if (zero_ev_ != nullptr) {
    if (guard.ok) {
      if (cudaEventDestroy(static_cast<cudaEvent_t>(zero_ev_)) != cudaSuccess) (void)cudaGetLastError();
    } else {
      std::fprintf(stderr, "VmmSlabBuffer::release_all: cudaSetDevice(%d) failed; leaking zero-order event\n",
                   device_id_);
    }
    zero_ev_ = nullptr;
    zero_stream_id_ = 0u;
    zero_stream_id_valid_ = false;
    has_pending_zero_ = false;
  }
  if (va_base_ == 0u) return;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
  if (is_vmm_) {
    const auto& api = VmmDriverApi::get();
    if (api.loaded) {
      bool sync_ok = guard.ok;
      if (!guard.ok) {
        std::fprintf(stderr,
                     "VmmSlabBuffer::release_all: cudaSetDevice(%d) failed; skipping unmap to avoid faulting "
                     "in-flight GPU work\n",
                     device_id_);
      } else if (!extents_.empty()) {
        const cudaError_t serr = cudaDeviceSynchronize();
        if (serr != cudaSuccess) {
          (void)cudaGetLastError();
          sync_ok = false;
          std::fprintf(stderr,
                       "VmmSlabBuffer::release_all: cudaDeviceSynchronize failed (%s); skipping unmap to avoid "
                       "faulting in-flight GPU work\n",
                       cudaGetErrorString(serr));
        }
      }
      if (sync_ok) {
        for (const auto& e : extents_) {
          (void)api.mem_unmap(static_cast<CUdeviceptr>(e.ptr), e.bytes);
          (void)api.mem_release(static_cast<CUmemGenericAllocationHandle>(e.handle));
        }
        (void)api.addr_free(static_cast<CUdeviceptr>(va_base_), reserved_bytes_);
      }
    }
    extents_.clear();
    va_base_ = 0u;
    reserved_bytes_ = 0u;
    mapped_bytes_ = 0u;
    logical_bytes_ = 0u;
    granularity_ = 0u;
    is_vmm_ = false;
    return;
  }
#endif
  if (!guard.ok) {
    std::fprintf(stderr, "VmmSlabBuffer::release_all: cudaSetDevice(%d) failed; leaking fallback allocation\n",
                 device_id_);
  } else {
    const cudaError_t serr = cudaDeviceSynchronize();
    if (serr != cudaSuccess) {
      (void)cudaGetLastError();
      std::fprintf(stderr,
                   "VmmSlabBuffer::release_all: cudaDeviceSynchronize failed (%s); skipping fallback cudaFree to "
                   "avoid faulting in-flight GPU work\n",
                   cudaGetErrorString(serr));
    } else {
      const cudaError_t ferr = cudaFree(reinterpret_cast<void*>(va_base_));
      if (ferr != cudaSuccess) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "VmmSlabBuffer::release_all: fallback cudaFree failed (%s); allocation leaked\n",
                     cudaGetErrorString(ferr));
      }
    }
  }
  va_base_ = 0u;
  reserved_bytes_ = 0u;
  mapped_bytes_ = 0u;
  logical_bytes_ = 0u;
  granularity_ = 0u;
  is_vmm_ = false;
}

void VmmSlabBuffer::ensure_committed(std::size_t required_bytes, cudaStream_t stream) {
  if (required_bytes == 0u) return;
  if (required_bytes > reserved_bytes_) {
    throw std::out_of_range("VmmSlabBuffer::ensure_committed: required_bytes exceeds reserved_bytes");
  }
  // Query completion in Relaxed capture mode so checking an already-completed non-captured event
  // never invalidates an active CUDA graph capture on this or another stream.
  auto poll_pending_zero = [&]() -> bool {
    if (!has_pending_zero_ || zero_ev_ == nullptr) return false;
    // Preserve any pre-existing sticky CUDA error; cudaEventQuery returning cudaErrorNotReady overwrites it.
    if (cudaPeekAtLastError() != cudaSuccess) return true;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    if (!swapped) (void)cudaGetLastError();
    const cudaError_t qerr = cudaEventQuery(static_cast<cudaEvent_t>(zero_ev_));
    if (swapped) {
      if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
    }
    if (qerr == cudaSuccess) {
      has_pending_zero_ = false;
      zero_stream_id_ = 0u;
      zero_stream_id_valid_ = false;
      return false;
    }
    // cudaEventQuery returning cudaErrorNotReady latches the thread-local last error; clear unconditionally.
    (void)cudaGetLastError();
    return true;
  };
  auto is_same_zero_stream = [&]() -> bool {
    if (!zero_stream_id_valid_) return false;
    unsigned long long cur_id = 0u;
    return query_stream_id(stream, &cur_id) && cur_id == zero_stream_id_;
  };
  auto wait_pending_zero_on_other_stream = [&]() {
    if (!poll_pending_zero() || is_same_zero_stream()) return;
    reject_stream_capture(stream, "ensure_committed");
    const cudaError_t werr = cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(zero_ev_), 0);
    if (werr != cudaSuccess) {
      (void)cudaGetLastError();
      if (is_capture_error(werr)) {
        throw std::logic_error(std::string("VmmSlabBuffer::ensure_committed: cudaStreamWaitEvent capture error: ") +
                               cudaGetErrorString(werr));
      }
      throw std::runtime_error(std::string("VmmSlabBuffer::ensure_committed: cudaStreamWaitEvent failed: ") +
                               cudaGetErrorString(werr));
    }
  };
  auto ensure_zero_event = [&]() {
    if (zero_ev_ != nullptr) return;
    cudaEvent_t ev = nullptr;
    const cudaError_t cerr = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (cerr != cudaSuccess) {
      (void)cudaGetLastError();
      if (is_capture_error(cerr)) {
        throw std::logic_error(
            std::string("VmmSlabBuffer::ensure_committed: cudaEventCreateWithFlags capture error: ") +
            cudaGetErrorString(cerr));
      }
      throw std::runtime_error(std::string("VmmSlabBuffer::ensure_committed: cudaEventCreateWithFlags failed: ") +
                               cudaGetErrorString(cerr));
    }
    zero_ev_ = static_cast<void*>(ev);
  };
  auto record_zero_event = [&]() {
    const cudaError_t rerr = cudaEventRecord(static_cast<cudaEvent_t>(zero_ev_), stream);
    if (rerr != cudaSuccess) {
      (void)cudaGetLastError();
      // The memset was already queued on `stream`; drain it synchronously before throwing so a retry on
      // another stream cannot race with the unordered memset.
      const cudaError_t serr = cudaStreamSynchronize(stream);
      if (serr == cudaSuccess) {
        has_pending_zero_ = false;
        zero_stream_id_ = 0u;
        zero_stream_id_valid_ = false;
      } else {
        (void)cudaGetLastError();
      }
      if (is_capture_error(rerr)) {
        throw std::logic_error(std::string("VmmSlabBuffer::ensure_committed: cudaEventRecord capture error: ") +
                               cudaGetErrorString(rerr));
      }
      throw std::runtime_error(std::string("VmmSlabBuffer::ensure_committed: cudaEventRecord failed: ") +
                               cudaGetErrorString(rerr));
    }
    unsigned long long sid = 0u;
    zero_stream_id_valid_ = query_stream_id(stream, &sid);
    zero_stream_id_ = zero_stream_id_valid_ ? sid : 0u;
    has_pending_zero_ = true;
  };

  if (required_bytes <= logical_bytes_) {
    if (has_pending_zero_ && zero_ev_ != nullptr) {
      ScopedDevice guard(device_id_);
      wait_pending_zero_on_other_stream();
    }
    return;
  }

  ScopedDevice guard(device_id_);
  reject_stream_capture(stream, "ensure_committed");
  wait_pending_zero_on_other_stream();

  if (!is_vmm_ || required_bytes <= mapped_bytes_) {
    const std::size_t zero_begin = logical_bytes_;
    if (zero_begin < required_bytes) {
      ensure_zero_event();
      const cudaError_t zerr =
          cudaMemsetAsync(reinterpret_cast<void*>(va_base_ + zero_begin), 0, required_bytes - zero_begin, stream);
      if (zerr != cudaSuccess) {
        (void)cudaGetLastError();
        if (is_capture_error(zerr)) {
          throw std::logic_error(std::string("VmmSlabBuffer::ensure_committed: cudaMemsetAsync capture error: ") +
                                 cudaGetErrorString(zerr));
        }
        throw std::runtime_error(std::string("VmmSlabBuffer::ensure_committed: cudaMemsetAsync failed: ") +
                                 cudaGetErrorString(zerr));
      }
      record_zero_event();
    }
    logical_bytes_ = required_bytes;
    return;
  }

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
  const std::size_t old_mapped = mapped_bytes_;
  const std::size_t target = std::min(reserved_bytes_, align_up_checked(required_bytes, granularity_));
  const std::size_t delta = target - old_mapped;
  if (delta == 0u) {
    logical_bytes_ = required_bytes;
    return;
  }

  // Create ordering event and reserve vector slot before cuMemCreate so neither can throw after mapping succeeds.
  ensure_zero_event();
  extents_.reserve(extents_.size() + 1u);

  const auto& api = VmmDriverApi::get();
  const CUmemAllocationProp prop = make_prop(device_id_);
  CUmemAccessDesc access{};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

  const CUdeviceptr p = static_cast<CUdeviceptr>(va_base_ + old_mapped);
  CUmemGenericAllocationHandle handle = 0;
  CUresult cr = api.mem_create(&handle, delta, &prop, 0);
  if (cr != CUDA_SUCCESS) {
    throw std::runtime_error("VmmSlabBuffer::ensure_committed: cuMemCreate failed (" + std::to_string(int(cr)) + ")");
  }
  cr = api.mem_map(p, delta, 0, handle, 0);
  if (cr != CUDA_SUCCESS) {
    (void)api.mem_release(handle);
    throw std::runtime_error("VmmSlabBuffer::ensure_committed: cuMemMap failed (" + std::to_string(int(cr)) + ")");
  }
  cr = api.mem_set_access(p, delta, &access, 1);
  if (cr != CUDA_SUCCESS) {
    (void)api.mem_unmap(p, delta);
    (void)api.mem_release(handle);
    throw std::runtime_error("VmmSlabBuffer::ensure_committed: cuMemSetAccess failed (" + std::to_string(int(cr)) +
                             ")");
  }
  // Zero both any regrown already-mapped tail [logical_bytes_, old_mapped) and the newly mapped extent [old_mapped, target).
  const std::size_t zero_begin = logical_bytes_;
  const cudaError_t zerr =
      cudaMemsetAsync(reinterpret_cast<void*>(va_base_ + zero_begin), 0, target - zero_begin, stream);
  if (zerr != cudaSuccess) {
    (void)cudaGetLastError();
    (void)api.mem_unmap(p, delta);
    (void)api.mem_release(handle);
    if (is_capture_error(zerr)) {
      throw std::logic_error(std::string("VmmSlabBuffer::ensure_committed: cudaMemsetAsync capture error: ") +
                             cudaGetErrorString(zerr));
    }
    throw std::runtime_error(std::string("VmmSlabBuffer::ensure_committed: cudaMemsetAsync failed: ") +
                             cudaGetErrorString(zerr));
  }
  extents_.push_back(Extent{static_cast<std::uintptr_t>(p), delta, static_cast<std::uint64_t>(handle)});
  mapped_bytes_ = target;
  record_zero_event();
  logical_bytes_ = required_bytes;
#endif
}

std::size_t VmmSlabBuffer::shrink_to(std::size_t keep_bytes, cudaStream_t stream) {
  if (va_base_ == 0u) return 0u;
  ScopedDevice guard(device_id_);
  reject_stream_capture(stream, "shrink_to");

  const std::size_t new_logical = std::min(logical_bytes_, keep_bytes);
  std::size_t pop_count = 0u;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
  if (is_vmm_ && !extents_.empty() && keep_bytes < mapped_bytes_) {
    const std::size_t target = (keep_bytes == 0u) ? 0u : align_up_checked(keep_bytes, granularity_);
    if (target < mapped_bytes_) {
      for (auto it = extents_.rbegin(); it != extents_.rend(); ++it) {
        const std::size_t offset = static_cast<std::size_t>(it->ptr - va_base_);
        if (offset < target) break;
        ++pop_count;
      }
    }
  }
#endif
  if (new_logical == logical_bytes_ && pop_count == 0u) return 0u;

  // Synchronize the entire owning device before lowering logical_bytes_ or unmapping any extent:
  // (1) prevents cross-stream races between in-flight writes and subsequent regrow zero-init or unmap,
  // (2) rejects capture active on any other stream with std::logic_error before mutating state
  //     (per CUDA rules, cudaDeviceSynchronize invalidates that other capture sequence).
  const cudaError_t serr = cudaDeviceSynchronize();
  if (serr != cudaSuccess) {
    (void)cudaGetLastError();
    if (is_capture_error(serr)) {
      throw std::logic_error(std::string("VmmSlabBuffer::shrink_to: cannot shrink during CUDA graph capture (") +
                             cudaGetErrorString(serr) + ")");
    }
    throw std::runtime_error(std::string("VmmSlabBuffer::shrink_to: cudaDeviceSynchronize failed: ") +
                             cudaGetErrorString(serr));
  }

  has_pending_zero_ = false;
  zero_stream_id_ = 0u;
  zero_stream_id_valid_ = false;
  if (new_logical < logical_bytes_) {
    logical_bytes_ = new_logical;
  }
  if (pop_count == 0u) return 0u;

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
  const auto& api = VmmDriverApi::get();
  std::size_t reclaimed = 0u;
  for (std::size_t i = 0; i < pop_count; ++i) {
    const Extent e = extents_.back();
    const CUresult ures = api.mem_unmap(static_cast<CUdeviceptr>(e.ptr), e.bytes);
    if (ures != CUDA_SUCCESS) {
      throw std::runtime_error("VmmSlabBuffer::shrink_to: cuMemUnmap failed (" + std::to_string(int(ures)) + ")");
    }
    extents_.pop_back();
    mapped_bytes_ -= e.bytes;
    logical_bytes_ = std::min(logical_bytes_, mapped_bytes_);
    reclaimed += e.bytes;
    const CUresult rres = api.mem_release(static_cast<CUmemGenericAllocationHandle>(e.handle));
    if (rres != CUDA_SUCCESS) {
      throw std::runtime_error("VmmSlabBuffer::shrink_to: cuMemRelease failed (" + std::to_string(int(rres)) + ")");
    }
  }
  return reclaimed;
#else
  return 0u;
#endif
}

}  // namespace ingine::core
