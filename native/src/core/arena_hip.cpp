// Pure native AMD ROCm/HIP DeviceBuffer, DeviceArena, and PinnedHostBuffer implementation.
#include "core/arena.h"
#include "core/hugepage.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ingine {
namespace {

std::string hip_error_message(const char* prefix, hipError_t err) {
  return std::string(prefix) + ": " + hipGetErrorName(err) + ": " + hipGetErrorString(err);
}

void log_hip_error(const char* op, hipError_t err) noexcept {
  if (err != hipSuccess) {
    std::fprintf(stderr, "HIP cleanup failed during %s: %s: %s\n", op, hipGetErrorName(err), hipGetErrorString(err));
  }
}

bool is_power_of_two(std::size_t value) { return value != 0 && (value & (value - 1)) == 0; }

std::uintptr_t checked_add_uintptr(std::uintptr_t a, std::size_t b) {
  if (b > std::numeric_limits<std::uintptr_t>::max() - a) {
    throw std::overflow_error("arena address arithmetic overflow");
  }
  return a + b;
}

std::uintptr_t align_up_addr(std::uintptr_t addr, std::size_t align) {
  const std::size_t mask = align - 1;
  return checked_add_uintptr(addr, mask) & ~static_cast<std::uintptr_t>(mask);
}

void free_device(void*& ptr) noexcept {
  if (ptr != nullptr) {
    log_hip_error("hipFree", hipFree(ptr));
    ptr = nullptr;
  }
}

void free_pinned(void*& ptr) noexcept {
  if (ptr != nullptr) {
    log_hip_error("hipHostFree", hipHostFree(ptr));
    ptr = nullptr;
  }
}

struct ReleaseHooks {
  std::mutex mutex;
  std::map<int, ReleaseHook> hooks;
  int next_id = 0;
};

ReleaseHooks& release_hooks() {
  static ReleaseHooks h;
  return h;
}

std::atomic<int> g_fail_next{0};
std::atomic<int> g_fail_next_pinned{0};

bool consume_fail_pinned() noexcept {
  for (int left = g_fail_next_pinned.load(); left > 0;) {
    if (g_fail_next_pinned.compare_exchange_weak(left, left - 1)) return true;
  }
  return false;
}

hipError_t try_malloc(void** ptr, std::size_t bytes) {
  for (int left = g_fail_next.load(); left > 0;) {
    if (g_fail_next.compare_exchange_weak(left, left - 1)) return hipErrorMemoryAllocation;
  }
  return hipMalloc(ptr, bytes);
}

}  // namespace

int add_release_hook(ReleaseHook hook) {
  ReleaseHooks& h = release_hooks();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.hooks.emplace(h.next_id, std::move(hook));
  return h.next_id++;
}

void remove_release_hook(int id) {
  ReleaseHooks& h = release_hooks();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.hooks.erase(id);
}

void fail_next_allocations(int n) { g_fail_next = n; }
void fail_next_pinned_allocations(int n) { g_fail_next_pinned = n; }

DeviceBuffer::DeviceBuffer(std::size_t size_bytes) : bytes(size_bytes) {
  if (bytes == 0) return;
  void* ptr = nullptr;
  hipError_t err = try_malloc(&ptr, bytes);
  if (err == hipErrorMemoryAllocation) {
    (void)hipGetLastError();
    std::vector<ReleaseHook> hooks;
    {
      ReleaseHooks& h = release_hooks();
      std::lock_guard<std::mutex> lock(h.mutex);
      for (const auto& [id, hook] : h.hooks) hooks.push_back(hook);
    }
    bool freed = false;
    for (const ReleaseHook& hook : hooks) freed |= hook();
    if (freed) err = try_malloc(&ptr, bytes);
  }
  if (err != hipSuccess) throw std::runtime_error(hip_error_message("hipMalloc failed", err));
  p = ptr;
}

DeviceBuffer::~DeviceBuffer() { free_device(p); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept : p(other.p), bytes(other.bytes) {
  other.p = nullptr;
  other.bytes = 0;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this == &other) return *this;
  free_device(p);
  p = other.p;
  bytes = other.bytes;
  other.p = nullptr;
  other.bytes = 0;
  return *this;
}

void DeviceBuffer::fill(int byte_value) {
  if (bytes == 0) return;
  const hipError_t err = hipMemset(p, byte_value, bytes);
  if (err != hipSuccess) throw std::runtime_error(hip_error_message("hipMemset failed", err));
  const hipError_t settled = hipStreamSynchronize(nullptr);
  if (settled != hipSuccess) throw std::runtime_error(hip_error_message("hipMemset sync failed", settled));
}

void DeviceBuffer::copy_from_host(const void* source, std::size_t count, std::size_t byte_offset) {
  require_range(byte_offset, count, "host-to-device copy");
  if (count == 0) return;
  void* destination = static_cast<std::uint8_t*>(p) + byte_offset;
  const hipError_t err = hipMemcpy(destination, source, count, hipMemcpyHostToDevice);
  if (err != hipSuccess) throw std::runtime_error(hip_error_message("hipMemcpy H2D failed", err));
  const hipError_t settled = hipStreamSynchronize(nullptr);
  if (settled != hipSuccess) throw std::runtime_error(hip_error_message("hipMemcpy H2D sync failed", settled));
}

void DeviceBuffer::copy_to_host(void* destination, std::size_t count, std::size_t byte_offset) const {
  require_range(byte_offset, count, "device-to-host copy");
  if (count == 0) return;
  const void* source = static_cast<const std::uint8_t*>(p) + byte_offset;
  const hipError_t err = hipMemcpy(destination, source, count, hipMemcpyDeviceToHost);
  if (err != hipSuccess) throw std::runtime_error(hip_error_message("hipMemcpy D2H failed", err));
}

void DeviceBuffer::flush_host_writes(std::size_t count, std::size_t byte_offset) const {
  require_range(byte_offset, count, "flush_host_writes");
}

void DeviceBuffer::invalidate_host_reads(std::size_t count, std::size_t byte_offset) const {
  require_range(byte_offset, count, "invalidate_host_reads");
}

void DeviceBuffer::require_range(std::size_t byte_offset, std::size_t count, const char* operation) const {
  if (byte_offset > bytes || count > bytes - byte_offset) {
    throw std::out_of_range(std::string(operation) + " exceeds device buffer");
  }
}

DeviceArena::Scope::Scope(DeviceArena& arena) noexcept : arena_(&arena), saved_offset_(arena.off_) {}

DeviceArena::Scope::~Scope() noexcept {
  if (arena_ != nullptr && saved_offset_ <= arena_->off_) arena_->off_ = saved_offset_;
}

DeviceArena::Scope::Scope(Scope&& other) noexcept : arena_(other.arena_), saved_offset_(other.saved_offset_) {
  other.arena_ = nullptr;
}

DeviceArena::DeviceArena(std::size_t capacity_bytes) {
  if (capacity_bytes == 0) throw std::invalid_argument("DeviceArena capacity must be nonzero");
  void* ptr = nullptr;
  const hipError_t err = hipMalloc(&ptr, capacity_bytes);
  if (err != hipSuccess) throw std::runtime_error(hip_error_message("hipMalloc failed", err));
  base_ = ptr;
  cap_ = capacity_bytes;
}

DeviceArena::DeviceArena(DeviceSpan storage) : base_(storage.data), cap_(storage.bytes), owns_(false) {
  if (base_ == nullptr || cap_ == 0) throw std::invalid_argument("borrowed DeviceArena storage must be non-empty");
}

DeviceArena::~DeviceArena() {
  if (owns_) free_device(base_);
}

DeviceArena::DeviceArena(DeviceArena&& other) noexcept
    : base_(other.base_), cap_(other.cap_), off_(other.off_), peak_(other.peak_), owns_(other.owns_) {
  other.base_ = nullptr;
  other.cap_ = 0;
  other.off_ = 0;
  other.peak_ = 0;
  other.owns_ = true;
}

DeviceArena& DeviceArena::operator=(DeviceArena&& other) noexcept {
  if (this == &other) return *this;
  if (owns_) free_device(base_);
  base_ = other.base_;
  cap_ = other.cap_;
  off_ = other.off_;
  peak_ = other.peak_;
  owns_ = other.owns_;
  other.base_ = nullptr;
  other.cap_ = 0;
  other.off_ = 0;
  other.peak_ = 0;
  other.owns_ = true;
  return *this;
}

DeviceSpan DeviceArena::alloc_bytes(std::size_t bytes, std::size_t align) {
  if (base_ == nullptr) throw std::runtime_error("DeviceArena has no backing allocation");
  if (!is_power_of_two(align)) throw std::invalid_argument("arena alignment must be a nonzero power of two");
  if (bytes == 0) throw std::invalid_argument("arena allocation must be nonzero");
  const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(base_);
  const std::uintptr_t aligned_addr = align_up_addr(checked_add_uintptr(base_addr, off_), align);
  const auto aligned_offset = static_cast<std::size_t>(aligned_addr - base_addr);
  if (bytes > std::numeric_limits<std::size_t>::max() - aligned_offset) {
    throw std::overflow_error("arena allocation end offset overflows size_t");
  }
  const std::size_t end = aligned_offset + bytes;
  if (end > cap_) throw std::bad_alloc();
  auto* ptr = static_cast<unsigned char*>(base_) + aligned_offset;
  off_ = end;
  if (off_ > peak_) peak_ = off_;
  return DeviceSpan{ptr, bytes};
}

Tensor DeviceArena::alloc(DType dtype, std::initializer_list<std::int32_t> shape, std::size_t align) {
  Tensor view(nullptr, dtype, shape);
  const DeviceSpan storage = alloc_bytes(view.bytes(), align);
  return Tensor(storage.data, dtype, shape);
}

DeviceArena::Scope DeviceArena::scope() noexcept { return Scope(*this); }
void DeviceArena::reset() noexcept { off_ = 0; }
void* DeviceArena::base() const noexcept { return base_; }
std::size_t DeviceArena::used() const noexcept { return off_; }
std::size_t DeviceArena::capacity() const noexcept { return cap_; }
std::size_t DeviceArena::peak_used() const noexcept { return peak_; }
void DeviceArena::reset_peak() noexcept { peak_ = off_; }

PinnedHostBuffer::PinnedHostBuffer(std::size_t size_bytes) {
  if (size_bytes == 0) throw std::invalid_argument("PinnedHostBuffer size must be nonzero");
  if (consume_fail_pinned()) {
    throw std::runtime_error("PinnedHostBuffer(HIP): injected pinned allocation failure");
  }
  if (size_bytes >= kHugePageAlignBytes && hugepages_enabled()) {
    HugePageMapping m = alloc_hugepage_anon(size_bytes);
    if (m.ptr != nullptr) {
      if (m.hugepage_advised) {
        prefault_hugepage_stride_nondestructive(m.ptr, m.mapped_bytes);
      }
      const hipError_t reg_err = hipHostRegister(m.ptr, m.mapped_bytes, hipHostRegisterPortable);
      if (reg_err == hipSuccess) {
        data_              = m.ptr;
        size_              = size_bytes;
        mapped_bytes_      = m.mapped_bytes;
        via_hugepage_mmap_ = m.via_mmap;
        hugepage_advised_  = m.hugepage_advised;
        return;
      }
      (void)hipGetLastError();
      free_hugepage_anon(m);
    }
  }
  // Request coherent fine-grain pinned memory (sets CL_MEM_SVM_ATOMICS in ROCm/clr ihipHostMalloc).
  // Plain hipHostMallocPortable omits CL_MEM_SVM_ATOMICS on ROCm 7.2, making small staging buffers
  // (e.g. Drafter::short_ids_host_, SpecLoop::record_host_/width_host_) coarse-grain GPU-L2-cacheable
  // and vulnerable to stale shaderCopyBuffer H2D/D2H reads across HIP graph replays and events.
  void* ptr = nullptr;
  hipError_t err = hipHostMalloc(&ptr, size_bytes, hipHostMallocPortable | hipHostMallocCoherent);
  if (err != hipSuccess) {
    (void)hipGetLastError();
    err = hipHostMalloc(&ptr, size_bytes, hipHostMallocPortable);
  }
  if (err != hipSuccess) throw std::runtime_error(hip_error_message("hipHostMalloc failed", err));
  data_ = ptr;
  size_ = size_bytes;
}

PinnedHostBuffer::~PinnedHostBuffer() {
  if (data_ != nullptr) {
    if (mapped_bytes_ > 0) {
      log_hip_error("hipHostUnregister", hipHostUnregister(data_));
      HugePageMapping m{data_, mapped_bytes_, hugepage_advised_, via_hugepage_mmap_};
      free_hugepage_anon(m);
    } else {
      free_pinned(data_);
    }
  }
  data_              = nullptr;
  size_              = 0;
  mapped_bytes_      = 0;
  via_hugepage_mmap_ = false;
  hugepage_advised_  = false;
}

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      via_hugepage_mmap_(std::exchange(other.via_hugepage_mmap_, false)),
      hugepage_advised_(std::exchange(other.hugepage_advised_, false)) {}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
  if (this == &other) return *this;
  if (data_ != nullptr) {
    if (mapped_bytes_ > 0) {
      log_hip_error("hipHostUnregister", hipHostUnregister(data_));
      HugePageMapping m{data_, mapped_bytes_, hugepage_advised_, via_hugepage_mmap_};
      free_hugepage_anon(m);
    } else {
      free_pinned(data_);
    }
  }
  data_              = std::exchange(other.data_, nullptr);
  size_              = std::exchange(other.size_, 0);
  mapped_bytes_      = std::exchange(other.mapped_bytes_, 0);
  via_hugepage_mmap_ = std::exchange(other.via_hugepage_mmap_, false);
  hugepage_advised_  = std::exchange(other.hugepage_advised_, false);
  return *this;
}

void* PinnedHostBuffer::data() const noexcept { return data_; }
std::size_t PinnedHostBuffer::size() const noexcept { return size_; }

}  // namespace ingine
