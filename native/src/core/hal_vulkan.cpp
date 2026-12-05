#include "core/arena.h"
#include "core/arm64_caps.h"
#include "core/hal.h"
#include "core/hal_vulkan.h"
#include "core/host_memory.h"
#include "core/hugepage.h"
#include "core/weight_pack.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ingine {
namespace {

struct VulkanContext;
struct StreamState;
struct EventState;

struct RawVkAlloc {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  void* mapped = nullptr;
  std::size_t requested_bytes = 0;
  std::size_t alloc_size = 0;
  std::uint32_t heap_index = 0;
  bool host_coherent = false;
  std::shared_ptr<VulkanContext> ctx;
};

struct PendingStaging {
  RawVkAlloc alloc;
  std::uint64_t target_val = 0;
};

struct PendingReadback {
  RawVkAlloc staging;
  void* dst_host = nullptr;
  std::size_t bytes = 0;
  std::uint64_t target_val = 0;
};

struct DescPoolChunk {
  VkDescriptorPool pool = VK_NULL_HANDLE;
  std::uint32_t sets_used = 0;
  std::uint32_t descs_used = 0;
  std::uint64_t target_val = 0;
};

struct PendingCmdBuf {
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  std::uint64_t target_val = 0;
};

struct WaitSem {
  VkSemaphore sem = VK_NULL_HANDLE;
  std::uint64_t val = 0;
};

constexpr std::uint32_t kDescPoolMaxSets = 512;
constexpr std::uint32_t kDescPoolMaxStorageDescs = 4096;
constexpr std::size_t kMaxCachedFreeDescPools = 8;

struct StreamState {
  std::shared_ptr<VulkanContext> ctx;
  std::mutex mutex;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer active_cmd = VK_NULL_HANDLE;
  bool recording = false;
  VkSemaphore timeline_sem = VK_NULL_HANDLE;
  std::uint64_t next_timeline_val = 1;
  std::uint64_t completed_timeline_val = 0;
  std::vector<WaitSem> pending_waits;
  std::vector<PendingStaging> active_stagings;
  std::vector<PendingReadback> active_readbacks;
  std::vector<DescPoolChunk> active_desc_pools;
  std::vector<VkDescriptorPool> free_desc_pools;
  std::vector<VkCommandBuffer> free_cmds;
  std::vector<PendingCmdBuf> inflight_cmds;
  RawVkAlloc scratch_ws;
  ~StreamState();
};

struct EventState {
  std::shared_ptr<VulkanContext> ctx;
  std::shared_ptr<StreamState> recorded_stream;
  VkSemaphore sem = VK_NULL_HANDLE;
  std::uint64_t value = 0;
  bool has_record = false;
};

struct CleanupEntry {
  void (*fn)(const hal::vulkan_detail::VulkanDeviceTable&, void*) = nullptr;
  void* user_data = nullptr;
};

struct VulkanContext {
  void* libvulkan = nullptr;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  std::uint32_t compute_queue_family = 0;
  VkQueue queue = VK_NULL_HANDLE;
  std::mutex queue_mutex;

  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceSubgroupProperties subgroup_props{};
  VkPhysicalDeviceMemoryProperties mem_props{};
  bool has_vk_memory_budget = false;
  bool timeline_sem_supported = false;
  bool has_push_descriptor = false;
  std::uint32_t max_push_descriptors = 0;
  std::uint32_t api_version = 0;

  std::mutex budget_mutex;
  std::size_t heap_allocated[VK_MAX_MEMORY_HEAPS]{};

  // Core + device pointers.
  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
  PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;
  PFN_vkDestroyInstance vkDestroyInstance = nullptr;
  PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
  PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
  PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2 = nullptr;
  PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2 = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties2 vkGetPhysicalDeviceMemoryProperties2 = nullptr;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
  PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties = nullptr;
  PFN_vkCreateDevice vkCreateDevice = nullptr;

  PFN_vkDestroyDevice vkDestroyDevice = nullptr;
  PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
  PFN_vkQueueSubmit vkQueueSubmit = nullptr;
  PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;
  PFN_vkDeviceWaitIdle vkDeviceWaitIdle = nullptr;
  PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
  PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
  PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
  PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
  PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
  PFN_vkResetCommandBuffer vkResetCommandBuffer = nullptr;
  PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
  PFN_vkCmdFillBuffer vkCmdFillBuffer = nullptr;
  PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
  PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
  PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
  PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
  PFN_vkCmdDispatch vkCmdDispatch = nullptr;
  PFN_vkCreateBuffer vkCreateBuffer = nullptr;
  PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
  PFN_vkAllocateMemory vkAllocateMemory = nullptr;
  PFN_vkFreeMemory vkFreeMemory = nullptr;
  PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
  PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
  PFN_vkMapMemory vkMapMemory = nullptr;
  PFN_vkUnmapMemory vkUnmapMemory = nullptr;
  PFN_vkFlushMappedMemoryRanges vkFlushMappedMemoryRanges = nullptr;
  PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges = nullptr;
  PFN_vkCreateSemaphore vkCreateSemaphore = nullptr;
  PFN_vkDestroySemaphore vkDestroySemaphore = nullptr;
  PFN_vkWaitSemaphores vkWaitSemaphores = nullptr;
  PFN_vkGetSemaphoreCounterValue vkGetSemaphoreCounterValue = nullptr;
  PFN_vkCreateFence vkCreateFence = nullptr;
  PFN_vkDestroyFence vkDestroyFence = nullptr;
  PFN_vkWaitForFences vkWaitForFences = nullptr;
  PFN_vkResetFences vkResetFences = nullptr;
  PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
  PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
  PFN_vkResetDescriptorPool vkResetDescriptorPool = nullptr;
  PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
  PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
  PFN_vkCmdPushDescriptorSetKHR vkCmdPushDescriptorSetKHR = nullptr;

  hal::vulkan_detail::VulkanDeviceTable dev_table{};

  std::mutex cleanup_mutex;
  std::vector<CleanupEntry> cleanups;

  std::shared_ptr<StreamState> default_stream;
  RawVkAlloc scratch_zero_alloc;

  std::mutex streams_mutex;
  std::unordered_map<void*, std::shared_ptr<StreamState>> streams;

  std::mutex allocs_mutex;
  std::map<std::uintptr_t, RawVkAlloc> allocs;

  ~VulkanContext();
};

void vk_check(VkResult res, const char* what) {
  if (res != VK_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed (VkResult=" + std::to_string(static_cast<int>(res)) + ")");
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
  const std::uintptr_t with_mask = checked_add_uintptr(addr, mask);
  return with_mask & ~static_cast<std::uintptr_t>(mask);
}

std::size_t align_huge(std::size_t bytes) {
  return (bytes + kHugePageBytes - 1) / kHugePageBytes * kHugePageBytes;
}

std::uint64_t read_meminfo_kib(const char* target_key) {
  std::ifstream in("/proc/meminfo");
  std::string key;
  std::uint64_t val = 0;
  std::string unit;
  while (in >> key >> val >> unit) {
    if (key == target_key) return val * 1024ull;
  }
  return 0;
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

bool consume_injected_oom() {
  for (int left = g_fail_next.load(); left > 0;) {
    if (g_fail_next.compare_exchange_weak(left, left - 1)) {
      return true;
    }
  }
  return false;
}

bool consume_injected_pinned_oom() {
  for (int left = g_fail_next_pinned.load(); left > 0;) {
    if (g_fail_next_pinned.compare_exchange_weak(left, left - 1)) {
      return true;
    }
  }
  return false;
}

void destroy_raw_vk_alloc(VulkanContext& ctx, RawVkAlloc& a) noexcept {
  if (a.buffer == VK_NULL_HANDLE && a.memory == VK_NULL_HANDLE) return;
  if (a.mapped != nullptr && a.memory != VK_NULL_HANDLE && ctx.vkUnmapMemory) {
    ctx.vkUnmapMemory(ctx.device, a.memory);
    a.mapped = nullptr;
  }
  if (a.buffer != VK_NULL_HANDLE && ctx.vkDestroyBuffer) {
    ctx.vkDestroyBuffer(ctx.device, a.buffer, nullptr);
    a.buffer = VK_NULL_HANDLE;
  }
  if (a.memory != VK_NULL_HANDLE && ctx.vkFreeMemory) {
    ctx.vkFreeMemory(ctx.device, a.memory, nullptr);
    a.memory = VK_NULL_HANDLE;
  }
  if (a.alloc_size > 0 && a.heap_index < VK_MAX_MEMORY_HEAPS) {
    std::lock_guard<std::mutex> lock(ctx.budget_mutex);
    if (ctx.heap_allocated[a.heap_index] >= a.alloc_size) {
      ctx.heap_allocated[a.heap_index] -= a.alloc_size;
    } else {
      ctx.heap_allocated[a.heap_index] = 0;
    }
    a.alloc_size = 0;
  }
}

void flush_if_non_coherent(const VulkanContext& ctx, const RawVkAlloc& a) {
  if (a.host_coherent || a.memory == VK_NULL_HANDLE) return;
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = a.memory;
  range.offset = 0;
  range.size = VK_WHOLE_SIZE;
  vk_check(ctx.vkFlushMappedMemoryRanges(ctx.device, 1, &range), "vkFlushMappedMemoryRanges");
}

void invalidate_if_non_coherent(const VulkanContext& ctx, const RawVkAlloc& a) {
  if (a.host_coherent || a.memory == VK_NULL_HANDLE) return;
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = a.memory;
  range.offset = 0;
  range.size = VK_WHOLE_SIZE;
  vk_check(ctx.vkInvalidateMappedMemoryRanges(ctx.device, 1, &range), "vkInvalidateMappedMemoryRanges");
}

VkMappedMemoryRange make_aligned_memory_range(const VulkanContext& ctx, VkDeviceMemory memory,
                                              std::size_t raw_offset, std::size_t bytes,
                                              std::size_t alloc_size) noexcept {
  const std::size_t atom = std::max<std::size_t>(static_cast<std::size_t>(ctx.props.limits.nonCoherentAtomSize), 1u);
  const std::size_t aligned_off = (raw_offset / atom) * atom;
  const std::size_t raw_end = raw_offset + bytes;
  const std::size_t aligned_end = ((raw_end + atom - 1u) / atom) * atom;
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = memory;
  range.offset = static_cast<VkDeviceSize>(aligned_off);
  range.size = (aligned_end >= alloc_size) ? VK_WHOLE_SIZE : static_cast<VkDeviceSize>(aligned_end - aligned_off);
  return range;
}

void flush_range_if_non_coherent(const VulkanContext& ctx, VkDeviceMemory memory, bool host_coherent,
                                 std::size_t raw_offset, std::size_t bytes, std::size_t alloc_size) {
  if (host_coherent || memory == VK_NULL_HANDLE || bytes == 0) return;
  const VkMappedMemoryRange range = make_aligned_memory_range(ctx, memory, raw_offset, bytes, alloc_size);
  vk_check(ctx.vkFlushMappedMemoryRanges(ctx.device, 1, &range), "vkFlushMappedMemoryRanges");
}

void invalidate_range_if_non_coherent(const VulkanContext& ctx, VkDeviceMemory memory, bool host_coherent,
                                      std::size_t raw_offset, std::size_t bytes, std::size_t alloc_size) {
  if (host_coherent || memory == VK_NULL_HANDLE || bytes == 0) return;
  const VkMappedMemoryRange range = make_aligned_memory_range(ctx, memory, raw_offset, bytes, alloc_size);
  vk_check(ctx.vkInvalidateMappedMemoryRanges(ctx.device, 1, &range), "vkInvalidateMappedMemoryRanges");
}

StreamState::~StreamState() {
  if (!ctx || ctx->device == VK_NULL_HANDLE) return;
  destroy_raw_vk_alloc(*ctx, scratch_ws);
  for (auto& rb : active_readbacks) {
    destroy_raw_vk_alloc(*ctx, rb.staging);
  }
  active_readbacks.clear();
  for (auto& st : active_stagings) {
    destroy_raw_vk_alloc(*ctx, st.alloc);
  }
  active_stagings.clear();
  for (auto& dp : active_desc_pools) {
    if (dp.pool != VK_NULL_HANDLE && ctx->vkDestroyDescriptorPool) {
      ctx->vkDestroyDescriptorPool(ctx->device, dp.pool, nullptr);
    }
  }
  active_desc_pools.clear();
  for (VkDescriptorPool pool : free_desc_pools) {
    if (pool != VK_NULL_HANDLE && ctx->vkDestroyDescriptorPool) {
      ctx->vkDestroyDescriptorPool(ctx->device, pool, nullptr);
    }
  }
  free_desc_pools.clear();
  inflight_cmds.clear();
  free_cmds.clear();
  active_cmd = VK_NULL_HANDLE;
  if (timeline_sem != VK_NULL_HANDLE && ctx->vkDestroySemaphore) {
    ctx->vkDestroySemaphore(ctx->device, timeline_sem, nullptr);
    timeline_sem = VK_NULL_HANDLE;
  }
  if (cmd_pool != VK_NULL_HANDLE && ctx->vkDestroyCommandPool) {
    ctx->vkDestroyCommandPool(ctx->device, cmd_pool, nullptr);
    cmd_pool = VK_NULL_HANDLE;
  }
}

VulkanContext::~VulkanContext() {
  if (device != VK_NULL_HANDLE && vkDeviceWaitIdle) {
    (void)vkDeviceWaitIdle(device);
  }
  {
    std::lock_guard<std::mutex> lock(cleanup_mutex);
    for (auto it = cleanups.rbegin(); it != cleanups.rend(); ++it) {
      if (it->fn != nullptr) it->fn(dev_table, it->user_data);
    }
    cleanups.clear();
  }
  default_stream.reset();
  {
    std::lock_guard<std::mutex> lock(streams_mutex);
    streams.clear();
  }
  destroy_raw_vk_alloc(*this, scratch_zero_alloc);
  {
    std::lock_guard<std::mutex> lock(allocs_mutex);
    for (auto& kv : allocs) {
      destroy_raw_vk_alloc(*this, kv.second);
    }
    allocs.clear();
  }
  if (device != VK_NULL_HANDLE && vkDestroyDevice) {
    vkDestroyDevice(device, nullptr);
    device = VK_NULL_HANDLE;
  }
  if (instance != VK_NULL_HANDLE && vkDestroyInstance) {
    vkDestroyInstance(instance, nullptr);
    instance = VK_NULL_HANDLE;
  }
  if (libvulkan != nullptr) {
    ::dlclose(libvulkan);
    libvulkan = nullptr;
  }
}

template <typename Fn>
Fn load_inst_fn(const VulkanContext& ctx, const char* name) {
  return reinterpret_cast<Fn>(ctx.vkGetInstanceProcAddr(ctx.instance, name));
}

template <typename Fn>
Fn load_dev_fn(const VulkanContext& ctx, const char* name) {
  return reinterpret_cast<Fn>(ctx.vkGetDeviceProcAddr(ctx.device, name));
}

std::shared_ptr<StreamState> create_stream_state(const std::shared_ptr<VulkanContext>& ctx) {
  auto st = std::make_shared<StreamState>();
  st->ctx = ctx;

  VkCommandPoolCreateInfo pool_ci{};
  pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pool_ci.queueFamilyIndex = ctx->compute_queue_family;
  vk_check(ctx->vkCreateCommandPool(ctx->device, &pool_ci, nullptr, &st->cmd_pool), "vkCreateCommandPool");

  VkCommandBufferAllocateInfo cb_ai{};
  cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cb_ai.commandPool = st->cmd_pool;
  cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cb_ai.commandBufferCount = 1;
  VkCommandBuffer initial_cmd = VK_NULL_HANDLE;
  vk_check(ctx->vkAllocateCommandBuffers(ctx->device, &cb_ai, &initial_cmd), "vkAllocateCommandBuffers");
  st->free_cmds.push_back(initial_cmd);

  if (ctx->timeline_sem_supported) {
    VkSemaphoreTypeCreateInfo type_ci{};
    type_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_ci.initialValue = 0;

    VkSemaphoreCreateInfo sem_ci{};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sem_ci.pNext = &type_ci;
    vk_check(ctx->vkCreateSemaphore(ctx->device, &sem_ci, nullptr, &st->timeline_sem), "vkCreateSemaphore");
  }
  return st;
}

std::uint32_t choose_memory_type(const VulkanContext& ctx, std::uint32_t type_bits, bool prefer_cached) {
  const std::uint32_t prefs_cached[] = {
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
          VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
  };
  const std::uint32_t prefs_coherent[] = {
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
  };
  const auto* list = prefer_cached ? prefs_cached : prefs_coherent;
  const std::size_t count = prefer_cached ? (sizeof(prefs_cached) / sizeof(prefs_cached[0]))
                                          : (sizeof(prefs_coherent) / sizeof(prefs_coherent[0]));
  for (std::size_t p = 0; p < count; ++p) {
    const std::uint32_t req = list[p];
    for (std::uint32_t i = 0; i < ctx.mem_props.memoryTypeCount; ++i) {
      if (((type_bits >> i) & 1u) == 0u) continue;
      if ((ctx.mem_props.memoryTypes[i].propertyFlags & req) == req) {
        return i;
      }
    }
  }
  throw std::runtime_error("Vulkan: no host-visible VkMemoryType satisfies buffer requirements");
}

void check_heap_budget_locked(VulkanContext& ctx, std::uint32_t heap_index, std::size_t alloc_bytes) {
  if (heap_index >= ctx.mem_props.memoryHeapCount) {
    throw std::runtime_error("Vulkan: invalid memory heap index");
  }
  const std::size_t heap_size = static_cast<std::size_t>(ctx.mem_props.memoryHeaps[heap_index].size);
  if (ctx.has_vk_memory_budget && ctx.vkGetPhysicalDeviceMemoryProperties2) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    props2.pNext = &budget;
    ctx.vkGetPhysicalDeviceMemoryProperties2(ctx.physical_device, &props2);
    const std::size_t h_budget = static_cast<std::size_t>(budget.heapBudget[heap_index]);
    const std::size_t h_usage = static_cast<std::size_t>(budget.heapUsage[heap_index]);
    if (h_budget > 0) {
      const std::size_t avail = (h_budget > h_usage) ? (h_budget - h_usage) : 0;
      if (alloc_bytes > avail) {
        throw std::runtime_error("Vulkan: incremental heap budget exceeded");
      }
      return;
    }
  }
  // Fallback when VK_EXT_memory_budget is unavailable (e.g., Android Adreno 750).
  const std::size_t used = ctx.heap_allocated[heap_index];
  if (used > heap_size || alloc_bytes > heap_size - used) {
    throw std::runtime_error("Vulkan: heap size budget exceeded");
  }
  const std::uint64_t mem_avail = read_meminfo_kib("MemAvailable:");
  if (mem_avail > 0) {
    // MemAvailable already excludes our previously allocated Vulkan buffers;
    // keep a 128 MiB OS headroom margin without double-counting `used`.
    constexpr std::size_t kHostHeadroomReserve = 128ull << 20;
    const std::size_t avail = static_cast<std::size_t>(mem_avail);
    if (avail <= kHostHeadroomReserve || alloc_bytes > avail - kHostHeadroomReserve) {
      throw std::runtime_error("Vulkan: host MemAvailable headroom exceeded");
    }
  }
}

RawVkAlloc allocate_vk_buffer_once(const std::shared_ptr<VulkanContext>& ctx, std::size_t bytes,
                                   VkBufferUsageFlags usage, bool prefer_cached) {
  RawVkAlloc a;
  a.ctx = ctx;
  a.requested_bytes = bytes;
  const std::size_t create_bytes = std::max<std::size_t>(bytes, 4);

  VkBufferCreateInfo buf_ci{};
  buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buf_ci.size = static_cast<VkDeviceSize>(create_bytes);
  buf_ci.usage = usage;
  buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  vk_check(ctx->vkCreateBuffer(ctx->device, &buf_ci, nullptr, &a.buffer), "vkCreateBuffer");

  try {
    VkMemoryRequirements reqs{};
    ctx->vkGetBufferMemoryRequirements(ctx->device, a.buffer, &reqs);
    const std::uint32_t mem_type = choose_memory_type(*ctx, reqs.memoryTypeBits, prefer_cached);
    a.heap_index = ctx->mem_props.memoryTypes[mem_type].heapIndex;
    a.host_coherent =
        (ctx->mem_props.memoryTypes[mem_type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    const std::size_t alloc_size = static_cast<std::size_t>(reqs.size);

    {
      std::lock_guard<std::mutex> lock(ctx->budget_mutex);
      check_heap_budget_locked(*ctx, a.heap_index, alloc_size);
      VkMemoryAllocateInfo alloc_ai{};
      alloc_ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      alloc_ai.allocationSize = reqs.size;
      alloc_ai.memoryTypeIndex = mem_type;
      vk_check(ctx->vkAllocateMemory(ctx->device, &alloc_ai, nullptr, &a.memory), "vkAllocateMemory");
      a.alloc_size = alloc_size;
      ctx->heap_allocated[a.heap_index] += alloc_size;
    }

    vk_check(ctx->vkBindBufferMemory(ctx->device, a.buffer, a.memory, 0), "vkBindBufferMemory");
    vk_check(ctx->vkMapMemory(ctx->device, a.memory, 0, VK_WHOLE_SIZE, 0, &a.mapped), "vkMapMemory");
  } catch (...) {
    destroy_raw_vk_alloc(*ctx, a);
    throw;
  }
  return a;
}

RawVkAlloc allocate_vk_buffer_with_hooks(const std::shared_ptr<VulkanContext>& ctx, std::size_t bytes,
                                         VkBufferUsageFlags usage, bool prefer_cached) {
  auto try_alloc = [&]() -> std::pair<bool, RawVkAlloc> {
    if (consume_injected_oom()) {
      return {false, {}};
    }
    return {true, allocate_vk_buffer_once(ctx, bytes, usage, prefer_cached)};
  };

  try {
    auto [ok, alloc] = try_alloc();
    if (ok) return alloc;
  } catch (const std::runtime_error&) {
    // Fall through to release hooks below.
  }

  std::vector<ReleaseHook> hooks;
  {
    ReleaseHooks& h = release_hooks();
    std::lock_guard<std::mutex> lock(h.mutex);
    for (const auto& [id, hook] : h.hooks) hooks.push_back(hook);
  }
  bool freed = false;
  for (const ReleaseHook& hook : hooks) freed |= hook();
  if (freed) {
    auto [ok, alloc] = try_alloc();
    if (ok) return alloc;
  }
  throw std::runtime_error("Vulkan DeviceBuffer allocation failed");
}

std::shared_ptr<VulkanContext> init_vulkan_context() {
  auto ctx = std::make_shared<VulkanContext>();
#ifdef __ANDROID__
  const char* libs[] = {"libvulkan.so", "libvulkan.so.1"};
#else
  const char* libs[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
  for (const char* name : libs) {
    ctx->libvulkan = ::dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (ctx->libvulkan != nullptr) break;
  }
  if (ctx->libvulkan == nullptr) {
    throw std::runtime_error("Vulkan loader library (libvulkan.so) unavailable");
  }

  ctx->vkGetInstanceProcAddr =
      reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(ctx->libvulkan, "vkGetInstanceProcAddr"));
  if (!ctx->vkGetInstanceProcAddr) {
    throw std::runtime_error("Vulkan: missing vkGetInstanceProcAddr");
  }

  auto vkEnumerateInstanceVersion =
      reinterpret_cast<PFN_vkEnumerateInstanceVersion>(ctx->vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
  std::uint32_t inst_ver = VK_API_VERSION_1_0;
  if (vkEnumerateInstanceVersion) {
    (void)vkEnumerateInstanceVersion(&inst_ver);
  }
  auto vkCreateInstance =
      reinterpret_cast<PFN_vkCreateInstance>(ctx->vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
  if (!vkCreateInstance) {
    throw std::runtime_error("Vulkan: missing vkCreateInstance");
  }

  VkApplicationInfo app_info{};
  app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app_info.pApplicationName = "atlas-ingine";
  app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
  app_info.pEngineName = "ingine";
  app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
  app_info.apiVersion = (inst_ver >= VK_API_VERSION_1_2) ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1;

  VkInstanceCreateInfo inst_ci{};
  inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  inst_ci.pApplicationInfo = &app_info;
  vk_check(vkCreateInstance(&inst_ci, nullptr, &ctx->instance), "vkCreateInstance");

  ctx->vkDestroyInstance = load_inst_fn<PFN_vkDestroyInstance>(*ctx, "vkDestroyInstance");
  ctx->vkEnumeratePhysicalDevices = load_inst_fn<PFN_vkEnumeratePhysicalDevices>(*ctx, "vkEnumeratePhysicalDevices");
  ctx->vkGetPhysicalDeviceProperties =
      load_inst_fn<PFN_vkGetPhysicalDeviceProperties>(*ctx, "vkGetPhysicalDeviceProperties");
  ctx->vkGetPhysicalDeviceProperties2 =
      load_inst_fn<PFN_vkGetPhysicalDeviceProperties2>(*ctx, "vkGetPhysicalDeviceProperties2");
  if (!ctx->vkGetPhysicalDeviceProperties2) {
    ctx->vkGetPhysicalDeviceProperties2 =
        load_inst_fn<PFN_vkGetPhysicalDeviceProperties2>(*ctx, "vkGetPhysicalDeviceProperties2KHR");
  }
  ctx->vkGetPhysicalDeviceFeatures2 =
      load_inst_fn<PFN_vkGetPhysicalDeviceFeatures2>(*ctx, "vkGetPhysicalDeviceFeatures2");
  if (!ctx->vkGetPhysicalDeviceFeatures2) {
    ctx->vkGetPhysicalDeviceFeatures2 =
        load_inst_fn<PFN_vkGetPhysicalDeviceFeatures2>(*ctx, "vkGetPhysicalDeviceFeatures2KHR");
  }
  ctx->vkGetPhysicalDeviceMemoryProperties =
      load_inst_fn<PFN_vkGetPhysicalDeviceMemoryProperties>(*ctx, "vkGetPhysicalDeviceMemoryProperties");
  ctx->vkGetPhysicalDeviceMemoryProperties2 =
      load_inst_fn<PFN_vkGetPhysicalDeviceMemoryProperties2>(*ctx, "vkGetPhysicalDeviceMemoryProperties2");
  if (!ctx->vkGetPhysicalDeviceMemoryProperties2) {
    ctx->vkGetPhysicalDeviceMemoryProperties2 =
        load_inst_fn<PFN_vkGetPhysicalDeviceMemoryProperties2>(*ctx, "vkGetPhysicalDeviceMemoryProperties2KHR");
  }
  ctx->vkGetPhysicalDeviceQueueFamilyProperties =
      load_inst_fn<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(*ctx, "vkGetPhysicalDeviceQueueFamilyProperties");
  ctx->vkEnumerateDeviceExtensionProperties =
      load_inst_fn<PFN_vkEnumerateDeviceExtensionProperties>(*ctx, "vkEnumerateDeviceExtensionProperties");
  ctx->vkCreateDevice = load_inst_fn<PFN_vkCreateDevice>(*ctx, "vkCreateDevice");
  ctx->vkGetDeviceProcAddr = load_inst_fn<PFN_vkGetDeviceProcAddr>(*ctx, "vkGetDeviceProcAddr");

  std::uint32_t pd_count = 0;
  vk_check(ctx->vkEnumeratePhysicalDevices(ctx->instance, &pd_count, nullptr), "vkEnumeratePhysicalDevices(count)");
  if (pd_count == 0) {
    throw std::runtime_error("Vulkan: no physical devices enumerated");
  }
  std::vector<VkPhysicalDevice> pds(pd_count);
  vk_check(ctx->vkEnumeratePhysicalDevices(ctx->instance, &pd_count, pds.data()), "vkEnumeratePhysicalDevices(list)");

  const char* req_cpu_env = std::getenv("INGINE_VULKAN_REQUIRE_CPU_ICD");
  const bool require_cpu_icd = (req_cpu_env != nullptr && std::strcmp(req_cpu_env, "1") == 0);

  std::vector<std::pair<VkPhysicalDevice, VkPhysicalDeviceProperties>> candidates;
  for (VkPhysicalDevice pd : pds) {
    VkPhysicalDeviceProperties p{};
    ctx->vkGetPhysicalDeviceProperties(pd, &p);
    if (require_cpu_icd && p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
    candidates.emplace_back(pd, p);
  }
  if (candidates.empty()) {
    throw std::runtime_error(require_cpu_icd
                                 ? "Vulkan: INGINE_VULKAN_REQUIRE_CPU_ICD=1 set, no CPU Vulkan device found"
                                 : "Vulkan: no eligible physical device found");
  }

  std::size_t chosen_idx = 0;
  if (const char* idx_env = std::getenv("INGINE_VULKAN_DEVICE_INDEX"); idx_env != nullptr && *idx_env != '\0') {
    const unsigned long parsed = std::strtoul(idx_env, nullptr, 10);
    if (parsed >= candidates.size()) {
      throw std::runtime_error("Vulkan: INGINE_VULKAN_DEVICE_INDEX out of range");
    }
    chosen_idx = static_cast<std::size_t>(parsed);
  } else if (!require_cpu_icd) {
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      if (candidates[i].second.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
          candidates[i].second.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        chosen_idx = i;
        break;
      }
    }
  }

  ctx->physical_device = candidates[chosen_idx].first;
  ctx->props = candidates[chosen_idx].second;
  ctx->api_version = ctx->props.apiVersion;

  if (ctx->vkGetPhysicalDeviceProperties2) {
    ctx->subgroup_props = {};
    ctx->subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &ctx->subgroup_props;
    ctx->vkGetPhysicalDeviceProperties2(ctx->physical_device, &props2);
    ctx->props = props2.properties;
  }

  ctx->vkGetPhysicalDeviceMemoryProperties(ctx->physical_device, &ctx->mem_props);

  std::uint32_t ext_count = 0;
  vk_check(ctx->vkEnumerateDeviceExtensionProperties(ctx->physical_device, nullptr, &ext_count, nullptr),
           "vkEnumerateDeviceExtensionProperties(count)");
  std::vector<VkExtensionProperties> exts(ext_count);
  if (ext_count > 0) {
    vk_check(ctx->vkEnumerateDeviceExtensionProperties(ctx->physical_device, nullptr, &ext_count, exts.data()),
             "vkEnumerateDeviceExtensionProperties(list)");
  }
  bool has_khr_timeline = false;
  bool has_khr_float16_int8 = false;
  bool has_khr_push_descriptor = false;
  for (const auto& e : exts) {
    if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
      ctx->has_vk_memory_budget = true;
    } else if (std::strcmp(e.extensionName, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME) == 0) {
      has_khr_timeline = true;
    } else if (std::strcmp(e.extensionName, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0) {
      has_khr_float16_int8 = true;
    } else if (std::strcmp(e.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) {
      has_khr_push_descriptor = true;
    }
  }

  std::uint32_t max_push_descs = 0;
  if (has_khr_push_descriptor && ctx->vkGetPhysicalDeviceProperties2) {
    VkPhysicalDevicePushDescriptorPropertiesKHR pd_props{};
    pd_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &pd_props;
    ctx->vkGetPhysicalDeviceProperties2(ctx->physical_device, &p2);
    max_push_descs = pd_props.maxPushDescriptors;
  }
  const char* disable_push_env = std::getenv("INGINE_DISABLE_PUSH_DESC");
  const bool disable_push_desc = (disable_push_env != nullptr && std::strcmp(disable_push_env, "1") == 0);
  const bool enable_push_desc = has_khr_push_descriptor && !disable_push_desc && max_push_descs >= 16u;

  bool shader_float16_supported = false;
  if (ctx->vkGetPhysicalDeviceFeatures2) {
    VkPhysicalDeviceShaderFloat16Int8Features f16_q{};
    f16_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDeviceTimelineSemaphoreFeatures tl_q{};
    tl_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    tl_q.pNext = &f16_q;
    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &tl_q;
    ctx->vkGetPhysicalDeviceFeatures2(ctx->physical_device, &feat2);
    ctx->timeline_sem_supported = (tl_q.timelineSemaphore == VK_TRUE);
    shader_float16_supported = (f16_q.shaderFloat16 == VK_TRUE);
  }

  std::uint32_t qf_count = 0;
  ctx->vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical_device, &qf_count, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qf_count);
  ctx->vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical_device, &qf_count, qfs.data());
  bool found_compute = false;
  for (std::uint32_t i = 0; i < qf_count; ++i) {
    if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
      ctx->compute_queue_family = i;
      found_compute = true;
      break;
    }
  }
  if (!found_compute) {
    throw std::runtime_error("Vulkan: selected device has no compute queue family");
  }

  float q_prio = 1.0f;
  VkDeviceQueueCreateInfo q_ci{};
  q_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  q_ci.queueFamilyIndex = ctx->compute_queue_family;
  q_ci.queueCount = 1;
  q_ci.pQueuePriorities = &q_prio;

  std::vector<const char*> enabled_exts;
  if (ctx->api_version < VK_API_VERSION_1_2 && has_khr_timeline && ctx->timeline_sem_supported) {
    enabled_exts.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  }
  const bool enable_shader_f16 =
      shader_float16_supported && (ctx->api_version >= VK_API_VERSION_1_2 || has_khr_float16_int8);
  if (ctx->api_version < VK_API_VERSION_1_2 && enable_shader_f16) {
    enabled_exts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
  }
  if (enable_push_desc) {
    enabled_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
  }

  VkPhysicalDeviceTimelineSemaphoreFeatures tl_enable{};
  tl_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
  tl_enable.timelineSemaphore = VK_TRUE;

  VkPhysicalDeviceShaderFloat16Int8Features f16_enable{};
  f16_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  f16_enable.shaderFloat16 = VK_TRUE;

  void* dev_pnext = nullptr;
  if (enable_shader_f16) {
    f16_enable.pNext = dev_pnext;
    dev_pnext = &f16_enable;
  }
  if (ctx->timeline_sem_supported) {
    tl_enable.pNext = dev_pnext;
    dev_pnext = &tl_enable;
  }

  VkDeviceCreateInfo dev_ci{};
  dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dev_ci.queueCreateInfoCount = 1;
  dev_ci.pQueueCreateInfos = &q_ci;
  dev_ci.enabledExtensionCount = static_cast<std::uint32_t>(enabled_exts.size());
  dev_ci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();
  dev_ci.pNext = dev_pnext;
  vk_check(ctx->vkCreateDevice(ctx->physical_device, &dev_ci, nullptr, &ctx->device), "vkCreateDevice");
  ctx->dev_table.has_shader_float16 = enable_shader_f16;

  ctx->vkDestroyDevice = load_dev_fn<PFN_vkDestroyDevice>(*ctx, "vkDestroyDevice");
  ctx->vkGetDeviceQueue = load_dev_fn<PFN_vkGetDeviceQueue>(*ctx, "vkGetDeviceQueue");
  ctx->vkQueueSubmit = load_dev_fn<PFN_vkQueueSubmit>(*ctx, "vkQueueSubmit");
  ctx->vkQueueWaitIdle = load_dev_fn<PFN_vkQueueWaitIdle>(*ctx, "vkQueueWaitIdle");
  ctx->vkDeviceWaitIdle = load_dev_fn<PFN_vkDeviceWaitIdle>(*ctx, "vkDeviceWaitIdle");
  ctx->vkCreateCommandPool = load_dev_fn<PFN_vkCreateCommandPool>(*ctx, "vkCreateCommandPool");
  ctx->vkDestroyCommandPool = load_dev_fn<PFN_vkDestroyCommandPool>(*ctx, "vkDestroyCommandPool");
  ctx->vkAllocateCommandBuffers = load_dev_fn<PFN_vkAllocateCommandBuffers>(*ctx, "vkAllocateCommandBuffers");
  ctx->vkBeginCommandBuffer = load_dev_fn<PFN_vkBeginCommandBuffer>(*ctx, "vkBeginCommandBuffer");
  ctx->vkEndCommandBuffer = load_dev_fn<PFN_vkEndCommandBuffer>(*ctx, "vkEndCommandBuffer");
  ctx->vkResetCommandBuffer = load_dev_fn<PFN_vkResetCommandBuffer>(*ctx, "vkResetCommandBuffer");
  ctx->vkCmdCopyBuffer = load_dev_fn<PFN_vkCmdCopyBuffer>(*ctx, "vkCmdCopyBuffer");
  ctx->vkCmdFillBuffer = load_dev_fn<PFN_vkCmdFillBuffer>(*ctx, "vkCmdFillBuffer");
  ctx->vkCmdPipelineBarrier = load_dev_fn<PFN_vkCmdPipelineBarrier>(*ctx, "vkCmdPipelineBarrier");
  ctx->vkCmdBindPipeline = load_dev_fn<PFN_vkCmdBindPipeline>(*ctx, "vkCmdBindPipeline");
  ctx->vkCmdBindDescriptorSets = load_dev_fn<PFN_vkCmdBindDescriptorSets>(*ctx, "vkCmdBindDescriptorSets");
  ctx->vkCmdPushConstants = load_dev_fn<PFN_vkCmdPushConstants>(*ctx, "vkCmdPushConstants");
  ctx->vkCmdDispatch = load_dev_fn<PFN_vkCmdDispatch>(*ctx, "vkCmdDispatch");
  ctx->vkCreateBuffer = load_dev_fn<PFN_vkCreateBuffer>(*ctx, "vkCreateBuffer");
  ctx->vkDestroyBuffer = load_dev_fn<PFN_vkDestroyBuffer>(*ctx, "vkDestroyBuffer");
  ctx->vkAllocateMemory = load_dev_fn<PFN_vkAllocateMemory>(*ctx, "vkAllocateMemory");
  ctx->vkFreeMemory = load_dev_fn<PFN_vkFreeMemory>(*ctx, "vkFreeMemory");
  ctx->vkBindBufferMemory = load_dev_fn<PFN_vkBindBufferMemory>(*ctx, "vkBindBufferMemory");
  ctx->vkGetBufferMemoryRequirements =
      load_dev_fn<PFN_vkGetBufferMemoryRequirements>(*ctx, "vkGetBufferMemoryRequirements");
  ctx->vkMapMemory = load_dev_fn<PFN_vkMapMemory>(*ctx, "vkMapMemory");
  ctx->vkUnmapMemory = load_dev_fn<PFN_vkUnmapMemory>(*ctx, "vkUnmapMemory");
  ctx->vkFlushMappedMemoryRanges = load_dev_fn<PFN_vkFlushMappedMemoryRanges>(*ctx, "vkFlushMappedMemoryRanges");
  ctx->vkInvalidateMappedMemoryRanges =
      load_dev_fn<PFN_vkInvalidateMappedMemoryRanges>(*ctx, "vkInvalidateMappedMemoryRanges");
  ctx->vkCreateSemaphore = load_dev_fn<PFN_vkCreateSemaphore>(*ctx, "vkCreateSemaphore");
  ctx->vkDestroySemaphore = load_dev_fn<PFN_vkDestroySemaphore>(*ctx, "vkDestroySemaphore");
  ctx->vkWaitSemaphores = load_dev_fn<PFN_vkWaitSemaphores>(*ctx, "vkWaitSemaphores");
  if (!ctx->vkWaitSemaphores) {
    ctx->vkWaitSemaphores = load_dev_fn<PFN_vkWaitSemaphores>(*ctx, "vkWaitSemaphoresKHR");
  }
  ctx->vkGetSemaphoreCounterValue = load_dev_fn<PFN_vkGetSemaphoreCounterValue>(*ctx, "vkGetSemaphoreCounterValue");
  if (!ctx->vkGetSemaphoreCounterValue) {
    ctx->vkGetSemaphoreCounterValue =
        load_dev_fn<PFN_vkGetSemaphoreCounterValue>(*ctx, "vkGetSemaphoreCounterValueKHR");
  }
  ctx->vkCreateFence = load_dev_fn<PFN_vkCreateFence>(*ctx, "vkCreateFence");
  ctx->vkDestroyFence = load_dev_fn<PFN_vkDestroyFence>(*ctx, "vkDestroyFence");
  ctx->vkWaitForFences = load_dev_fn<PFN_vkWaitForFences>(*ctx, "vkWaitForFences");
  ctx->vkResetFences = load_dev_fn<PFN_vkResetFences>(*ctx, "vkResetFences");
  ctx->vkCreateDescriptorPool = load_dev_fn<PFN_vkCreateDescriptorPool>(*ctx, "vkCreateDescriptorPool");
  ctx->vkDestroyDescriptorPool = load_dev_fn<PFN_vkDestroyDescriptorPool>(*ctx, "vkDestroyDescriptorPool");
  ctx->vkResetDescriptorPool = load_dev_fn<PFN_vkResetDescriptorPool>(*ctx, "vkResetDescriptorPool");
  ctx->vkAllocateDescriptorSets = load_dev_fn<PFN_vkAllocateDescriptorSets>(*ctx, "vkAllocateDescriptorSets");
  ctx->vkUpdateDescriptorSets = load_dev_fn<PFN_vkUpdateDescriptorSets>(*ctx, "vkUpdateDescriptorSets");
  if (enable_push_desc) {
    ctx->vkCmdPushDescriptorSetKHR = load_dev_fn<PFN_vkCmdPushDescriptorSetKHR>(*ctx, "vkCmdPushDescriptorSetKHR");
    if (ctx->vkCmdPushDescriptorSetKHR != nullptr) {
      ctx->has_push_descriptor = true;
      ctx->max_push_descriptors = max_push_descs;
    }
  }
  ctx->dev_table.has_push_descriptor = ctx->has_push_descriptor;
  ctx->dev_table.max_push_descriptors = ctx->max_push_descriptors;

  ctx->dev_table.device = ctx->device;
  ctx->dev_table.compute_queue_family = ctx->compute_queue_family;
  ctx->dev_table.max_storage_buffer_range = static_cast<std::size_t>(ctx->props.limits.maxStorageBufferRange);
  ctx->dev_table.min_storage_buffer_offset_alignment =
      std::max<std::size_t>(static_cast<std::size_t>(ctx->props.limits.minStorageBufferOffsetAlignment), 4);
  const bool sg_compute = (ctx->subgroup_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u;
  ctx->dev_table.subgroup_size =
      ctx->subgroup_props.subgroupSize > 0u ? ctx->subgroup_props.subgroupSize : 1u;
  ctx->dev_table.max_per_stage_storage_buffers = ctx->props.limits.maxPerStageDescriptorStorageBuffers;
  ctx->dev_table.max_compute_workgroup_invocations = ctx->props.limits.maxComputeWorkGroupInvocations;
  ctx->dev_table.max_compute_workgroup_size_x = ctx->props.limits.maxComputeWorkGroupSize[0];
  ctx->dev_table.has_subgroup_arithmetic =
      sg_compute && ((ctx->subgroup_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u);
  ctx->dev_table.has_subgroup_shuffle =
      sg_compute && ((ctx->subgroup_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u);
  ctx->dev_table.vkCreateDescriptorSetLayout =
      load_dev_fn<PFN_vkCreateDescriptorSetLayout>(*ctx, "vkCreateDescriptorSetLayout");
  ctx->dev_table.vkDestroyDescriptorSetLayout =
      load_dev_fn<PFN_vkDestroyDescriptorSetLayout>(*ctx, "vkDestroyDescriptorSetLayout");
  ctx->dev_table.vkCreatePipelineLayout = load_dev_fn<PFN_vkCreatePipelineLayout>(*ctx, "vkCreatePipelineLayout");
  ctx->dev_table.vkDestroyPipelineLayout = load_dev_fn<PFN_vkDestroyPipelineLayout>(*ctx, "vkDestroyPipelineLayout");
  ctx->dev_table.vkCreateShaderModule = load_dev_fn<PFN_vkCreateShaderModule>(*ctx, "vkCreateShaderModule");
  ctx->dev_table.vkDestroyShaderModule = load_dev_fn<PFN_vkDestroyShaderModule>(*ctx, "vkDestroyShaderModule");
  ctx->dev_table.vkCreateComputePipelines = load_dev_fn<PFN_vkCreateComputePipelines>(*ctx, "vkCreateComputePipelines");
  ctx->dev_table.vkDestroyPipeline = load_dev_fn<PFN_vkDestroyPipeline>(*ctx, "vkDestroyPipeline");

  ctx->vkGetDeviceQueue(ctx->device, ctx->compute_queue_family, 0, &ctx->queue);

  ctx->default_stream = create_stream_state(ctx);
  ctx->scratch_zero_alloc = allocate_vk_buffer_once(
      ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
  std::memset(ctx->scratch_zero_alloc.mapped, 0, 16);
  flush_if_non_coherent(*ctx, ctx->scratch_zero_alloc);

  return ctx;
}

std::shared_ptr<VulkanContext> get_context() {
  static std::mutex ctx_mutex;
  static std::weak_ptr<VulkanContext> weak_ctx;
  std::lock_guard<std::mutex> lock(ctx_mutex);
  std::shared_ptr<VulkanContext> ctx = weak_ctx.lock();
  if (!ctx) {
    ctx = init_vulkan_context();
    weak_ctx = ctx;
  }
  return ctx;
}

std::shared_ptr<StreamState> resolve_stream(const std::shared_ptr<VulkanContext>& ctx, hal::StreamHandle stream) {
  if (!stream) return ctx->default_stream;
  std::lock_guard<std::mutex> lock(ctx->streams_mutex);
  const auto it = ctx->streams.find(stream.native);
  if (it == ctx->streams.end()) {
    throw std::invalid_argument("Vulkan: invalid hal::StreamHandle");
  }
  return it->second;
}

struct AllocLookup {
  VkBuffer buffer = VK_NULL_HANDLE;
  std::size_t raw_offset = 0;
  std::size_t alloc_size = 0;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  bool host_coherent = false;
};

AllocLookup lookup_allocation(VulkanContext& ctx, const void* ptr, std::size_t bytes) {
  if (ptr == nullptr) throw std::invalid_argument("Vulkan: null buffer pointer");
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  std::lock_guard<std::mutex> lock(ctx.allocs_mutex);
  auto it = ctx.allocs.upper_bound(addr);
  if (it == ctx.allocs.begin()) {
    throw std::invalid_argument("Vulkan: pointer is not a Vulkan HAL allocation");
  }
  --it;
  const std::uintptr_t base = it->first;
  const RawVkAlloc& rec = it->second;
  const std::size_t off = static_cast<std::size_t>(addr - base);
  if (off > rec.requested_bytes || bytes > rec.requested_bytes - off) {
    throw std::out_of_range("Vulkan: access exceeds allocated buffer bounds");
  }
  return AllocLookup{rec.buffer, off, rec.alloc_size, rec.memory, rec.host_coherent};
}

void drain_completed_locked(StreamState& s, std::uint64_t up_to_val);
void wait_stream_value(const std::shared_ptr<StreamState>& s, std::uint64_t target_val);

void ensure_recording_locked(StreamState& s) {
  if (s.recording) return;
  if (s.free_cmds.empty() && !s.inflight_cmds.empty() && s.ctx->timeline_sem_supported &&
      s.timeline_sem != VK_NULL_HANDLE) {
    std::uint64_t cur = 0;
    vk_check(s.ctx->vkGetSemaphoreCounterValue(s.ctx->device, s.timeline_sem, &cur),
             "vkGetSemaphoreCounterValue");
    if (cur > s.completed_timeline_val) {
      drain_completed_locked(s, cur);
    }
  }
  if (!s.free_cmds.empty()) {
    s.active_cmd = s.free_cmds.back();
    s.free_cmds.pop_back();
    vk_check(s.ctx->vkResetCommandBuffer(s.active_cmd, 0), "vkResetCommandBuffer");
  } else {
    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = s.cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1;
    vk_check(s.ctx->vkAllocateCommandBuffers(s.ctx->device, &cb_ai, &s.active_cmd),
             "vkAllocateCommandBuffers");
  }
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vk_check(s.ctx->vkBeginCommandBuffer(s.active_cmd, &bi), "vkBeginCommandBuffer");
  s.recording = true;
}

void record_memory_barrier_locked(StreamState& s, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                                  VkAccessFlags src_access, VkAccessFlags dst_access) {
  VkMemoryBarrier bar{};
  bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  bar.srcAccessMask = src_access;
  bar.dstAccessMask = dst_access;
  s.ctx->vkCmdPipelineBarrier(s.active_cmd, src_stage, dst_stage, 0, 1, &bar, 0, nullptr, 0, nullptr);
}

std::uint64_t submit_locked(StreamState& s) {
  VulkanContext& ctx = *s.ctx;
  VkCommandBuffer submitted_cmd = VK_NULL_HANDLE;
  if (s.recording) {
    // Make all compute/transfer writes in this batch visible to subsequent host reads after sync.
    record_memory_barrier_locked(
        s, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_HOST_READ_BIT);
    vk_check(ctx.vkEndCommandBuffer(s.active_cmd), "vkEndCommandBuffer");
    submitted_cmd = s.active_cmd;
  }

  const std::uint64_t sig_val = s.next_timeline_val++;
  for (auto& st : s.active_stagings) {
    if (st.target_val == 0) st.target_val = sig_val;
  }
  for (auto& rb : s.active_readbacks) {
    if (rb.target_val == 0) rb.target_val = sig_val;
  }
  for (auto& dp : s.active_desc_pools) {
    if (dp.target_val == 0) dp.target_val = sig_val;
  }

  std::vector<VkSemaphore> wait_sems;
  std::vector<std::uint64_t> wait_vals;
  std::vector<VkPipelineStageFlags> wait_stages;
  for (const auto& w : s.pending_waits) {
    wait_sems.push_back(w.sem);
    wait_vals.push_back(w.val);
    wait_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  }

  VkTimelineSemaphoreSubmitInfo tl_info{};
  tl_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  tl_info.waitSemaphoreValueCount = static_cast<std::uint32_t>(wait_vals.size());
  tl_info.pWaitSemaphoreValues = wait_vals.empty() ? nullptr : wait_vals.data();
  tl_info.signalSemaphoreValueCount = ctx.timeline_sem_supported ? 1u : 0u;
  tl_info.pSignalSemaphoreValues = ctx.timeline_sem_supported ? &sig_val : nullptr;

  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  if (ctx.timeline_sem_supported) {
    si.pNext = &tl_info;
    si.waitSemaphoreCount = static_cast<std::uint32_t>(wait_sems.size());
    si.pWaitSemaphores = wait_sems.empty() ? nullptr : wait_sems.data();
    si.pWaitDstStageMask = wait_stages.empty() ? nullptr : wait_stages.data();
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &s.timeline_sem;
  }
  if (submitted_cmd != VK_NULL_HANDLE) {
    si.commandBufferCount = 1;
    si.pCommandBuffers = &submitted_cmd;
  }

  VkFence fence = VK_NULL_HANDLE;
  if (!ctx.timeline_sem_supported && (submitted_cmd != VK_NULL_HANDLE || !s.pending_waits.empty())) {
    VkFenceCreateInfo f_ci{};
    f_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vk_check(ctx.vkCreateFence(ctx.device, &f_ci, nullptr, &fence), "vkCreateFence");
  }

  {
    std::lock_guard<std::mutex> qlock(ctx.queue_mutex);
    if (ctx.timeline_sem_supported || submitted_cmd != VK_NULL_HANDLE) {
      vk_check(ctx.vkQueueSubmit(ctx.queue, 1, &si, fence), "vkQueueSubmit");
    }
    if (!ctx.timeline_sem_supported) {
      if (fence != VK_NULL_HANDLE) {
        vk_check(ctx.vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        ctx.vkDestroyFence(ctx.device, fence, nullptr);
      } else {
        vk_check(ctx.vkQueueWaitIdle(ctx.queue), "vkQueueWaitIdle");
      }
    }
  }

  s.active_cmd = VK_NULL_HANDLE;
  s.recording = false;
  s.pending_waits.clear();
  if (submitted_cmd != VK_NULL_HANDLE) {
    s.inflight_cmds.push_back(PendingCmdBuf{submitted_cmd, sig_val});
  }
  if (!ctx.timeline_sem_supported) {
    drain_completed_locked(s, sig_val);
  }
  return sig_val;
}

void drain_completed_locked(StreamState& s, std::uint64_t up_to_val) {
  VulkanContext& ctx = *s.ctx;
  if (up_to_val > s.completed_timeline_val) {
    s.completed_timeline_val = up_to_val;
  }

  auto cmd_it = s.inflight_cmds.begin();
  while (cmd_it != s.inflight_cmds.end()) {
    if (cmd_it->target_val != 0 && cmd_it->target_val <= s.completed_timeline_val) {
      if (cmd_it->cmd != VK_NULL_HANDLE) {
        s.free_cmds.push_back(cmd_it->cmd);
      }
      cmd_it = s.inflight_cmds.erase(cmd_it);
    } else {
      ++cmd_it;
    }
  }

  auto rb_it = s.active_readbacks.begin();
  while (rb_it != s.active_readbacks.end()) {
    if (rb_it->target_val != 0 && rb_it->target_val <= s.completed_timeline_val) {
      invalidate_if_non_coherent(ctx, rb_it->staging);
      std::memcpy(rb_it->dst_host, rb_it->staging.mapped, rb_it->bytes);
      destroy_raw_vk_alloc(ctx, rb_it->staging);
      rb_it = s.active_readbacks.erase(rb_it);
    } else {
      ++rb_it;
    }
  }

  auto st_it = s.active_stagings.begin();
  while (st_it != s.active_stagings.end()) {
    if (st_it->target_val != 0 && st_it->target_val <= s.completed_timeline_val) {
      destroy_raw_vk_alloc(ctx, st_it->alloc);
      st_it = s.active_stagings.erase(st_it);
    } else {
      ++st_it;
    }
  }

  auto dp_it = s.active_desc_pools.begin();
  while (dp_it != s.active_desc_pools.end()) {
    if (dp_it->target_val != 0 && dp_it->target_val <= s.completed_timeline_val) {
      if (ctx.vkResetDescriptorPool && s.free_desc_pools.size() < kMaxCachedFreeDescPools &&
          ctx.vkResetDescriptorPool(ctx.device, dp_it->pool, 0) == VK_SUCCESS) {
        s.free_desc_pools.push_back(dp_it->pool);
      } else {
        ctx.vkDestroyDescriptorPool(ctx.device, dp_it->pool, nullptr);
      }
      dp_it = s.active_desc_pools.erase(dp_it);
    } else {
      ++dp_it;
    }
  }
}

void sync_stream_if_busy(const std::shared_ptr<VulkanContext>& ctx, hal::StreamHandle stream) {
  auto ss = resolve_stream(ctx, stream);
  std::uint64_t val = 0;
  {
    std::lock_guard<std::mutex> lock(ss->mutex);
    if (!ss->recording && ss->pending_waits.empty() && ss->completed_timeline_val + 1u >= ss->next_timeline_val) {
      return;
    }
    if (ss->recording || !ss->pending_waits.empty()) {
      val = submit_locked(*ss);
    } else if (ss->next_timeline_val > 1) {
      val = ss->next_timeline_val - 1;
    }
  }
  wait_stream_value(ss, val);
}

void wait_stream_value(const std::shared_ptr<StreamState>& s, std::uint64_t target_val) {
  VulkanContext& ctx = *s->ctx;
  if (target_val > 0 && ctx.timeline_sem_supported) {
    bool done = false;
    if (ctx.vkGetSemaphoreCounterValue && ctx.props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
      // Brief user-space spin on vkGetSemaphoreCounterValue eliminates ~0.45ms KGSL IRQ wakeup
      // latency and prevents mobile EAS schedulers from demoting the inference thread/DDR clocks
      // between short M==1 per-layer Vulkan batches; falls back to blocking vkWaitSemaphores > 6ms.
      constexpr auto kSpinBudget = std::chrono::microseconds(6000);
      std::uint64_t cur = 0;
      if (ctx.vkGetSemaphoreCounterValue(ctx.device, s->timeline_sem, &cur) == VK_SUCCESS && cur >= target_val) {
        done = true;
      } else {
        const auto spin_start = std::chrono::steady_clock::now();
        for (int iter = 0;; ++iter) {
          if (ctx.vkGetSemaphoreCounterValue(ctx.device, s->timeline_sem, &cur) == VK_SUCCESS && cur >= target_val) {
            done = true;
            break;
          }
          if ((iter & 31) == 31 && (std::chrono::steady_clock::now() - spin_start) >= kSpinBudget) {
            break;
          }
#if defined(__aarch64__)
          asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
          asm volatile("pause" ::: "memory");
#endif
        }
      }
    }
    if (!done) {
      VkSemaphoreWaitInfo wi{};
      wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
      wi.semaphoreCount = 1;
      wi.pSemaphores = &s->timeline_sem;
      wi.pValues = &target_val;
      vk_check(ctx.vkWaitSemaphores(ctx.device, &wi, UINT64_MAX), "vkWaitSemaphores");
    }
  }
  std::lock_guard<std::mutex> lock(s->mutex);
  drain_completed_locked(*s, target_val);
}

void* register_owned_alloc(const std::shared_ptr<VulkanContext>& ctx, RawVkAlloc alloc) {
  void* ptr = alloc.mapped;
  const auto key = reinterpret_cast<std::uintptr_t>(ptr);
  std::lock_guard<std::mutex> lock(ctx->allocs_mutex);
  ctx->allocs.emplace(key, std::move(alloc));
  return ptr;
}

void free_owned_alloc(void* ptr) noexcept {
  if (ptr == nullptr) return;
  try {
    auto ctx = get_context();
    RawVkAlloc owned;
    {
      std::lock_guard<std::mutex> lock(ctx->allocs_mutex);
      const auto it = ctx->allocs.find(reinterpret_cast<std::uintptr_t>(ptr));
      if (it == ctx->allocs.end()) return;
      owned = std::move(it->second);
      ctx->allocs.erase(it);
    }
    destroy_raw_vk_alloc(*ctx, owned);
  } catch (...) {
  }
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
  auto ctx = get_context();
  RawVkAlloc alloc = allocate_vk_buffer_with_hooks(
      ctx, bytes,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      /*prefer_cached=*/true);
  p = register_owned_alloc(ctx, std::move(alloc));
}

DeviceBuffer::~DeviceBuffer() {
  free_owned_alloc(p);
  p = nullptr;
  bytes = 0;
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept : p(other.p), bytes(other.bytes) {
  other.p = nullptr;
  other.bytes = 0;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this == &other) return *this;
  free_owned_alloc(p);
  p = other.p;
  bytes = other.bytes;
  other.p = nullptr;
  other.bytes = 0;
  return *this;
}

void DeviceBuffer::fill(int byte_value) {
  if (bytes == 0) return;
  auto ctx = get_context();
  sync_stream_if_busy(ctx, {});
  const AllocLookup dst = lookup_allocation(*ctx, p, bytes);
  std::memset(p, byte_value, bytes);
  flush_range_if_non_coherent(*ctx, dst.memory, dst.host_coherent, dst.raw_offset, bytes, dst.alloc_size);
}

void DeviceBuffer::copy_from_host(const void* source, std::size_t count, std::size_t byte_offset) {
  require_range(byte_offset, count, "host-to-device copy");
  if (count == 0) return;
  if (!source) throw std::invalid_argument("DeviceBuffer::copy_from_host: null source pointer");
  auto ctx = get_context();
  sync_stream_if_busy(ctx, {});
  auto* dst_ptr = static_cast<std::uint8_t*>(p) + byte_offset;
  const AllocLookup dst = lookup_allocation(*ctx, dst_ptr, count);
  std::memcpy(dst_ptr, source, count);
  flush_range_if_non_coherent(*ctx, dst.memory, dst.host_coherent, dst.raw_offset, count, dst.alloc_size);
}

void DeviceBuffer::copy_to_host(void* destination, std::size_t count, std::size_t byte_offset) const {
  require_range(byte_offset, count, "device-to-host copy");
  if (count == 0) return;
  if (!destination) throw std::invalid_argument("DeviceBuffer::copy_to_host: null destination pointer");
  auto ctx = get_context();
  sync_stream_if_busy(ctx, {});
  const auto* src_ptr = static_cast<const std::uint8_t*>(p) + byte_offset;
  const AllocLookup src = lookup_allocation(*ctx, src_ptr, count);
  invalidate_range_if_non_coherent(*ctx, src.memory, src.host_coherent, src.raw_offset, count, src.alloc_size);
  std::memcpy(destination, src_ptr, count);
}

void DeviceBuffer::flush_host_writes(std::size_t count, std::size_t byte_offset) const {
  require_range(byte_offset, count, "flush_host_writes");
  if (count == 0) return;
  auto ctx = get_context();
  const auto* ptr = static_cast<const std::uint8_t*>(p) + byte_offset;
  const AllocLookup dst = lookup_allocation(*ctx, ptr, count);
  flush_range_if_non_coherent(*ctx, dst.memory, dst.host_coherent, dst.raw_offset, count, dst.alloc_size);
}

void DeviceBuffer::invalidate_host_reads(std::size_t count, std::size_t byte_offset) const {
  require_range(byte_offset, count, "invalidate_host_reads");
  if (count == 0) return;
  auto ctx = get_context();
  const auto* ptr = static_cast<const std::uint8_t*>(p) + byte_offset;
  const AllocLookup src = lookup_allocation(*ctx, ptr, count);
  invalidate_range_if_non_coherent(*ctx, src.memory, src.host_coherent, src.raw_offset, count, src.alloc_size);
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
  auto ctx = get_context();
  RawVkAlloc alloc = allocate_vk_buffer_with_hooks(
      ctx, capacity_bytes,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      /*prefer_cached=*/true);
  base_ = register_owned_alloc(ctx, std::move(alloc));
  cap_ = capacity_bytes;
  off_ = 0;
}

DeviceArena::DeviceArena(DeviceSpan storage) : base_(storage.data), cap_(storage.bytes), owns_(false) {
  if (base_ == nullptr || cap_ == 0) throw std::invalid_argument("borrowed DeviceArena storage must be non-empty");
}

DeviceArena::~DeviceArena() {
  if (owns_) free_owned_alloc(base_);
  base_ = nullptr;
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
  if (owns_) free_owned_alloc(base_);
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
  const std::uintptr_t current_addr = checked_add_uintptr(base_addr, off_);
  const std::uintptr_t aligned_addr = align_up_addr(current_addr, align);
  const std::uintptr_t aligned_offset_addr = aligned_addr - base_addr;
  if (aligned_offset_addr > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("arena aligned offset overflows size_t");
  }
  const auto aligned_offset = static_cast<std::size_t>(aligned_offset_addr);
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
  if (consume_injected_pinned_oom()) throw std::runtime_error("Vulkan PinnedHostBuffer allocation failed (injected)");
  HugePageMapping m{};
  if (size_bytes >= kHugePageAlignBytes && hugepages_enabled()) {
    m = alloc_hugepage_anon(size_bytes);
  }
  if (!m.ptr) {
    void* ptr = nullptr;
    const int rc = ::posix_memalign(&ptr, 4096, size_bytes);
    if (rc != 0 || ptr == nullptr) throw std::runtime_error("Vulkan PinnedHostBuffer allocation failed");
    m.ptr = ptr;
    m.mapped_bytes = size_bytes;
  }
  data_ = m.ptr;
  size_ = size_bytes;
  mapped_bytes_ = m.mapped_bytes;
  via_hugepage_mmap_ = m.via_mmap;
  hugepage_advised_ = m.hugepage_advised;
}

PinnedHostBuffer::~PinnedHostBuffer() {
  if (data_) {
    HugePageMapping m{data_, mapped_bytes_ > 0 ? mapped_bytes_ : size_, hugepage_advised_, via_hugepage_mmap_};
    free_hugepage_anon(m);
  }
  data_ = nullptr;
  size_ = 0;
  mapped_bytes_ = 0;
  via_hugepage_mmap_ = false;
  hugepage_advised_ = false;
}

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      via_hugepage_mmap_(std::exchange(other.via_hugepage_mmap_, false)),
      hugepage_advised_(std::exchange(other.hugepage_advised_, false)) {}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
  if (this == &other) return *this;
  if (data_) {
    HugePageMapping m{data_, mapped_bytes_ > 0 ? mapped_bytes_ : size_, hugepage_advised_, via_hugepage_mmap_};
    free_hugepage_anon(m);
  }
  data_ = std::exchange(other.data_, nullptr);
  size_ = std::exchange(other.size_, 0);
  mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
  via_hugepage_mmap_ = std::exchange(other.via_hugepage_mmap_, false);
  hugepage_advised_ = std::exchange(other.hugepage_advised_, false);
  return *this;
}

void* PinnedHostBuffer::data() const noexcept { return data_; }
std::size_t PinnedHostBuffer::size() const noexcept { return size_; }

HostRegion::HostRegion(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("HostRegion size must be nonzero");
  HugePageMapping m = alloc_hugepage_anon(bytes);
  if (!m.ptr) {
    throw std::runtime_error("HostRegion: mmap of " + std::to_string(bytes) + " bytes failed: " + std::strerror(errno));
  }
  data_ = static_cast<std::byte*>(m.ptr);
  size_ = m.mapped_bytes;
  via_mmap_ = m.via_mmap;
  hugepage_advised_ = m.hugepage_advised;
  numa_bound_ = m.numa_bound;
  numa_node_ = m.numa_node;
  if (hugepages_enabled() && !hugepage_advised_) {
    spdlog::warn("HostRegion: madvise(MADV_HUGEPAGE) failed or unavailable");
  }
}

HostRegion::~HostRegion() { release(); }

HostRegion::HostRegion(HostRegion&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      registered_(std::exchange(other.registered_, false)),
      via_mmap_(std::exchange(other.via_mmap_, true)),
      hugepage_advised_(std::exchange(other.hugepage_advised_, false)),
      numa_bound_(std::exchange(other.numa_bound_, false)),
      numa_node_(std::exchange(other.numa_node_, -1)),
      device_(std::exchange(other.device_, nullptr)),
      register_seconds_(other.register_seconds_) {}

HostRegion& HostRegion::operator=(HostRegion&& other) noexcept {
  if (this != &other) {
    release();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    registered_ = std::exchange(other.registered_, false);
    via_mmap_ = std::exchange(other.via_mmap_, true);
    hugepage_advised_ = std::exchange(other.hugepage_advised_, false);
    numa_bound_ = std::exchange(other.numa_bound_, false);
    numa_node_ = std::exchange(other.numa_node_, -1);
    device_ = std::exchange(other.device_, nullptr);
    register_seconds_ = other.register_seconds_;
  }
  return *this;
}

bool HostRegion::register_with_cuda() { return false; }
void HostRegion::unregister() noexcept {
  registered_ = false;
  device_ = nullptr;
}

void HostRegion::release() noexcept {
  unregister();
  if (data_ != nullptr) {
    HugePageMapping m{data_, size_, hugepage_advised_, via_mmap_};
    free_hugepage_anon(m);
    data_ = nullptr;
    size_ = 0;
    via_mmap_ = true;
    hugepage_advised_ = false;
    numa_bound_ = false;
    numa_node_ = -1;
  }
}

MappedHostBuffer::MappedHostBuffer(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("MappedHostBuffer size must be nonzero");
  auto ctx = get_context();
  RawVkAlloc alloc = allocate_vk_buffer_with_hooks(
      ctx, bytes,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      /*prefer_cached=*/false);
  void* ptr = register_owned_alloc(ctx, std::move(alloc));
  std::memset(ptr, 0, bytes);
  data_ = ptr;
  device_ = ptr;
  size_ = bytes;
}

MappedHostBuffer::~MappedHostBuffer() { release(); }

MappedHostBuffer::MappedHostBuffer(MappedHostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      device_(std::exchange(other.device_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

MappedHostBuffer& MappedHostBuffer::operator=(MappedHostBuffer&& other) noexcept {
  if (this != &other) {
    release();
    data_ = std::exchange(other.data_, nullptr);
    device_ = std::exchange(other.device_, nullptr);
    size_ = std::exchange(other.size_, 0);
  }
  return *this;
}

void MappedHostBuffer::release() noexcept {
  if (data_ != nullptr) {
    free_owned_alloc(data_);
    data_ = nullptr;
    device_ = nullptr;
    size_ = 0;
  }
}

UnifiedWeightPackPin::UnifiedWeightPackPin(std::shared_ptr<const WeightPack> pack)
    : owner_(std::move(pack)),
      host_base_(owner_ ? static_cast<const void*>(owner_->mapped_base()) : nullptr),
      size_(owner_ ? static_cast<std::size_t>(owner_->file_size()) : 0) {}

UnifiedWeightPackPin::~UnifiedWeightPackPin() { release(); }

UnifiedWeightPackPin::UnifiedWeightPackPin(UnifiedWeightPackPin&& other) noexcept
    : owner_(std::move(other.owner_)),
      host_base_(std::exchange(other.host_base_, nullptr)),
      device_base_(std::exchange(other.device_base_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      registered_(std::exchange(other.registered_, false)),
      readonly_(std::exchange(other.readonly_, false)),
      register_seconds_(other.register_seconds_) {}

UnifiedWeightPackPin& UnifiedWeightPackPin::operator=(UnifiedWeightPackPin&& other) noexcept {
  if (this != &other) {
    release();
    owner_ = std::move(other.owner_);
    host_base_ = std::exchange(other.host_base_, nullptr);
    device_base_ = std::exchange(other.device_base_, nullptr);
    size_ = std::exchange(other.size_, 0);
    registered_ = std::exchange(other.registered_, false);
    readonly_ = std::exchange(other.readonly_, false);
    register_seconds_ = other.register_seconds_;
  }
  return *this;
}

bool UnifiedWeightPackPin::pin() { return false; }

void UnifiedWeightPackPin::unpin() noexcept {
  registered_ = false;
  readonly_ = false;
  device_base_ = nullptr;
}

void UnifiedWeightPackPin::release() noexcept {
  unpin();
  host_base_ = nullptr;
  size_ = 0;
  owner_.reset();
}

void* UnifiedWeightPackPin::tensor_device_ptr(std::uint64_t offset, std::uint64_t bytes) const noexcept {
  if (!registered_ || !device_base_ || offset > size_ || bytes > size_ - offset) return nullptr;
  return static_cast<std::uint8_t*>(device_base_) + offset;
}

std::uint64_t mem_available_bytes() { return read_meminfo_kib("MemAvailable:"); }

namespace hal {

Stream::Stream(int device_id) : device_id_(device_id) {
  if (device_id != 0) throw std::invalid_argument("Vulkan HAL currently supports device_id 0");
  auto ctx = get_context();
  auto ss = create_stream_state(ctx);
  void* raw = ss.get();
  {
    std::lock_guard<std::mutex> lock(ctx->streams_mutex);
    ctx->streams.emplace(raw, std::move(ss));
  }
  handle_ = StreamHandle::from_native(raw);
}

Stream::~Stream() { release(); }

Stream::Stream(Stream&& other) noexcept
    : device_id_(other.device_id_), handle_(std::exchange(other.handle_, StreamHandle{})) {}

Stream& Stream::operator=(Stream&& other) noexcept {
  if (this != &other) {
    release();
    device_id_ = other.device_id_;
    handle_ = std::exchange(other.handle_, StreamHandle{});
  }
  return *this;
}

void Stream::release() noexcept {
  if (!handle_) return;
  try {
    auto ctx = get_context();
    std::shared_ptr<StreamState> ss;
    {
      std::lock_guard<std::mutex> lock(ctx->streams_mutex);
      const auto it = ctx->streams.find(handle_.native);
      if (it != ctx->streams.end()) {
        ss = std::move(it->second);
        ctx->streams.erase(it);
      }
    }
    if (ss) {
      std::uint64_t pending_val = 0;
      {
        std::lock_guard<std::mutex> slock(ss->mutex);
        if (ss->recording || !ss->pending_waits.empty()) {
          pending_val = submit_locked(*ss);
        } else if (ss->next_timeline_val > 1) {
          pending_val = ss->next_timeline_val - 1;
        }
      }
      if (pending_val > 0) wait_stream_value(ss, pending_val);
    }
  } catch (...) {
  }
  handle_ = {};
}

void Stream::synchronize() const {
  if (!handle_) throw std::logic_error("hal::Stream::synchronize on empty stream");
  stream_synchronize(handle_);
}

Event::Event(int device_id) : device_id_(device_id) {
  if (device_id != 0) throw std::invalid_argument("Vulkan HAL currently supports device_id 0");
  auto ev = new EventState{};
  ev->ctx = get_context();
  handle_ = EventHandle::from_native(ev);
}

Event::~Event() { release(); }

Event::Event(Event&& other) noexcept
    : device_id_(other.device_id_), handle_(std::exchange(other.handle_, EventHandle{})) {}

Event& Event::operator=(Event&& other) noexcept {
  if (this != &other) {
    release();
    device_id_ = other.device_id_;
    handle_ = std::exchange(other.handle_, EventHandle{});
  }
  return *this;
}

void Event::release() noexcept {
  delete static_cast<EventState*>(handle_.native);
  handle_ = {};
}

void Event::record(StreamHandle stream) {
  if (!handle_) throw std::logic_error("hal::Event::record on empty event");
  auto* ev = static_cast<EventState*>(handle_.native);
  auto ss = resolve_stream(ev->ctx, stream);
  std::lock_guard<std::mutex> lock(ss->mutex);
  const std::uint64_t val = submit_locked(*ss);
  ev->recorded_stream = ss;
  ev->sem = ss->timeline_sem;
  ev->value = val;
  ev->has_record = true;
}

void Event::wait(StreamHandle stream) const {
  if (!handle_) throw std::logic_error("hal::Event::wait on empty event");
  const auto* ev = static_cast<const EventState*>(handle_.native);
  if (!ev->has_record || !ev->ctx->timeline_sem_supported) return;
  auto dst = resolve_stream(ev->ctx, stream);
  std::lock_guard<std::mutex> lock(dst->mutex);
  if (dst->recording) {
    (void)submit_locked(*dst);
  }
  dst->pending_waits.push_back(WaitSem{ev->sem, ev->value});
}

bool Event::ready() const {
  if (!handle_) throw std::logic_error("hal::Event::ready on empty event");
  const auto* ev = static_cast<const EventState*>(handle_.native);
  if (!ev->has_record || !ev->ctx->timeline_sem_supported) return true;
  std::uint64_t cur = 0;
  vk_check(ev->ctx->vkGetSemaphoreCounterValue(ev->ctx->device, ev->sem, &cur), "vkGetSemaphoreCounterValue");
  if (cur >= ev->value && ev->recorded_stream) {
    std::lock_guard<std::mutex> lock(ev->recorded_stream->mutex);
    drain_completed_locked(*ev->recorded_stream, cur);
  }
  return cur >= ev->value;
}

void Event::synchronize() const {
  if (!handle_) throw std::logic_error("hal::Event::synchronize on empty event");
  const auto* ev = static_cast<const EventState*>(handle_.native);
  if (!ev->has_record || !ev->recorded_stream) return;
  wait_stream_value(ev->recorded_stream, ev->value);
}

BackendKind active_backend() noexcept { return BackendKind::Vulkan; }

const char* backend_name(BackendKind kind) noexcept {
  switch (kind) {
    case BackendKind::Cpu: return "cpu";
    case BackendKind::Cuda: return "cuda";
    case BackendKind::Hip: return "hip";
    case BackendKind::Mlx: return "mlx";
    case BackendKind::Sycl: return "sycl";
    case BackendKind::Vulkan: return "vulkan";
  }
  return "unknown";
}

bool conditional_graphs_enabled(int /*device_id*/) { return false; }

DeviceCaps query_device_caps(int device_id) {
  if (device_id != 0) throw std::invalid_argument("Vulkan HAL currently supports device_id 0");
  auto ctx = get_context();
  DeviceCaps caps;
  caps.backend = BackendKind::Vulkan;
  caps.primary_space =
      (ctx->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
       ctx->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
          ? MemorySpace::Unified
          : MemorySpace::Device;
  caps.name = ctx->props.deviceName;
  caps.device_id = 0;
  caps.arch_major = static_cast<int>(VK_VERSION_MAJOR(ctx->api_version));
  caps.arch_minor = static_cast<int>(VK_VERSION_MINOR(ctx->api_version));
  const int sg = ctx->subgroup_props.subgroupSize > 0 ? static_cast<int>(ctx->subgroup_props.subgroupSize) : 32;
  caps.subgroup = SubgroupCaps{sg, sg, sg};
  caps.max_shared_mem_bytes = static_cast<std::size_t>(ctx->props.limits.maxComputeSharedMemorySize);
  caps.supports_bf16 = true;
  caps.supports_fp16 = true;
  caps.supports_fp8_e4m3 = false;
  caps.supports_graph_capture = false;
  caps.supports_conditional_graph = false;
  caps.supports_pdl = false;
  caps.unified_memory = (caps.primary_space == MemorySpace::Unified);
  caps.max_storage_buffer_range = static_cast<std::size_t>(ctx->props.limits.maxStorageBufferRange);
  caps.non_coherent_atom_size =
      std::max<std::size_t>(static_cast<std::size_t>(ctx->props.limits.nonCoherentAtomSize), 1);
  caps.has_vk_memory_budget = ctx->has_vk_memory_budget;
  const Arm64Caps a64 = query_arm64_caps();
  caps.has_arm64_dotprod = a64.dotprod;
  caps.has_arm64_i8mm = a64.i8mm;
  caps.has_arm64_bf16 = a64.bf16;
  caps.has_arm64_fp16 = a64.fp16;
  caps.kleidiai_enabled = a64.kleidiai_compiled && a64.bf16;
  return caps;
}

MemoryInfo query_memory_info() {
  auto ctx = get_context();
  std::size_t total = 0;
  for (std::uint32_t i = 0; i < ctx->mem_props.memoryHeapCount; ++i) {
    total += static_cast<std::size_t>(ctx->mem_props.memoryHeaps[i].size);
  }
  const std::uint64_t avail_host = read_meminfo_kib("MemAvailable:");
  std::size_t free_bytes = avail_host > 0 ? std::min<std::size_t>(total, static_cast<std::size_t>(avail_host)) : total;
  if (ctx->has_vk_memory_budget && ctx->vkGetPhysicalDeviceMemoryProperties2) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    props2.pNext = &budget;
    ctx->vkGetPhysicalDeviceMemoryProperties2(ctx->physical_device, &props2);
    std::size_t vk_avail = 0;
    for (std::uint32_t i = 0; i < ctx->mem_props.memoryHeapCount; ++i) {
      if (budget.heapBudget[i] > budget.heapUsage[i]) {
        vk_avail += static_cast<std::size_t>(budget.heapBudget[i] - budget.heapUsage[i]);
      }
    }
    if (vk_avail > 0) free_bytes = vk_avail;
  }
  return MemoryInfo{free_bytes, total};
}

bool is_stream_capturing(StreamHandle /*stream*/) { return false; }

bool graph_requirement_met(const DeviceCaps& caps, GraphRequirement requirement) noexcept {
  switch (requirement) {
    case GraphRequirement::Capture: return caps.supports_graph_capture;
    case GraphRequirement::ConditionalSwitch: return caps.supports_graph_capture && caps.supports_conditional_graph;
  }
  return false;
}

void require_graph_capture_or_eager(const DeviceCaps& caps, bool allow_eager, const char* caller,
                                    GraphRequirement requirement) {
  if (allow_eager || graph_requirement_met(caps, requirement)) return;
  const char* tag = caller ? caller : "hal";
  if (!caps.supports_graph_capture) {
    throw std::runtime_error(std::string(tag) + ": graph capture unsupported on backend " +
                             backend_name(caps.backend));
  }
  throw std::runtime_error(std::string(tag) + ": conditional SWITCH graph unsupported on backend " +
                           backend_name(caps.backend));
}

void require_conditional_switch_or_eager(const DeviceCaps& caps, bool allow_eager, const char* caller) {
  require_graph_capture_or_eager(caps, allow_eager, caller, GraphRequirement::ConditionalSwitch);
}

void memcpy_h2d_async(void* dst_dev, const void* src_host, std::size_t bytes, StreamHandle stream) {
  if (bytes == 0) return;
  if (!dst_dev || !src_host) throw std::invalid_argument("hal::memcpy_h2d_async: null pointer");
  auto ctx = get_context();
  const AllocLookup dst = lookup_allocation(*ctx, dst_dev, bytes);
  RawVkAlloc staging = allocate_vk_buffer_once(
      ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, /*prefer_cached=*/false);
  std::memcpy(staging.mapped, src_host, bytes);
  flush_if_non_coherent(*ctx, staging);

  auto ss = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> lock(ss->mutex);
  ensure_recording_locked(*ss);
  record_memory_barrier_locked(
      *ss, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
          VK_ACCESS_TRANSFER_READ_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT);
  VkBufferCopy region{};
  region.srcOffset = 0;
  region.dstOffset = static_cast<VkDeviceSize>(dst.raw_offset);
  region.size = static_cast<VkDeviceSize>(bytes);
  ctx->vkCmdCopyBuffer(ss->active_cmd, staging.buffer, dst.buffer, 1, &region);
  record_memory_barrier_locked(
      *ss, VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
  ss->active_stagings.push_back(PendingStaging{std::move(staging), 0});
}

void memcpy_d2h_async(void* dst_host, const void* src_dev, std::size_t bytes, StreamHandle stream) {
  if (bytes == 0) return;
  if (!dst_host || !src_dev) throw std::invalid_argument("hal::memcpy_d2h_async: null pointer");
  auto ctx = get_context();
  const AllocLookup src = lookup_allocation(*ctx, src_dev, bytes);
  RawVkAlloc staging = allocate_vk_buffer_once(
      ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, /*prefer_cached=*/true);

  auto ss = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> lock(ss->mutex);
  ensure_recording_locked(*ss);
  record_memory_barrier_locked(
      *ss, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferCopy region{};
  region.srcOffset = static_cast<VkDeviceSize>(src.raw_offset);
  region.dstOffset = 0;
  region.size = static_cast<VkDeviceSize>(bytes);
  ctx->vkCmdCopyBuffer(ss->active_cmd, src.buffer, staging.buffer, 1, &region);
  record_memory_barrier_locked(
      *ss, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
  ss->active_readbacks.push_back(PendingReadback{std::move(staging), dst_host, bytes, 0});
}

void memcpy_d2d_async(void* dst_dev, const void* src_dev, std::size_t bytes, StreamHandle stream) {
  if (bytes == 0) return;
  if (!dst_dev || !src_dev) throw std::invalid_argument("hal::memcpy_d2d_async: null pointer");
  auto ctx = get_context();
  const AllocLookup src = lookup_allocation(*ctx, src_dev, bytes);
  const AllocLookup dst = lookup_allocation(*ctx, dst_dev, bytes);

  auto ss = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> lock(ss->mutex);
  ensure_recording_locked(*ss);
  record_memory_barrier_locked(
      *ss, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  VkBufferCopy region{};
  region.srcOffset = static_cast<VkDeviceSize>(src.raw_offset);
  region.dstOffset = static_cast<VkDeviceSize>(dst.raw_offset);
  region.size = static_cast<VkDeviceSize>(bytes);
  ctx->vkCmdCopyBuffer(ss->active_cmd, src.buffer, dst.buffer, 1, &region);
  record_memory_barrier_locked(
      *ss, VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
}

void memcpy_d2d_strided_async(void* dst_dev, std::size_t dst_stride_bytes, const void* src_dev,
                              std::size_t src_stride_bytes, std::size_t row_bytes, int count,
                              StreamHandle stream) {
  if (count <= 0 || row_bytes == 0) return;
  if (count == 1) {
    memcpy_d2d_async(dst_dev, src_dev, row_bytes, stream);
    return;
  }
  if (!dst_dev || !src_dev) throw std::invalid_argument("hal::memcpy_d2d_strided_async: null pointer");
  auto ctx = get_context();
  const std::size_t src_span = static_cast<std::size_t>(count - 1) * src_stride_bytes + row_bytes;
  const std::size_t dst_span = static_cast<std::size_t>(count - 1) * dst_stride_bytes + row_bytes;
  const AllocLookup src = lookup_allocation(*ctx, src_dev, src_span);
  const AllocLookup dst = lookup_allocation(*ctx, dst_dev, dst_span);

  VkBufferCopy stack_regions[16];
  std::vector<VkBufferCopy> heap_regions;
  VkBufferCopy* regions = stack_regions;
  if (count > 16) {
    heap_regions.resize(static_cast<std::size_t>(count));
    regions = heap_regions.data();
  }
  for (int i = 0; i < count; ++i) {
    regions[i].srcOffset = static_cast<VkDeviceSize>(src.raw_offset + static_cast<std::size_t>(i) * src_stride_bytes);
    regions[i].dstOffset = static_cast<VkDeviceSize>(dst.raw_offset + static_cast<std::size_t>(i) * dst_stride_bytes);
    regions[i].size = static_cast<VkDeviceSize>(row_bytes);
  }

  auto ss = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> lock(ss->mutex);
  ensure_recording_locked(*ss);
  record_memory_barrier_locked(
      *ss, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  ctx->vkCmdCopyBuffer(ss->active_cmd, src.buffer, dst.buffer, static_cast<std::uint32_t>(count), regions);
  record_memory_barrier_locked(
      *ss, VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
}

void memset_async(void* dst_dev, int byte_value, std::size_t bytes, StreamHandle stream) {
  if (bytes == 0) return;
  if (!dst_dev) throw std::invalid_argument("hal::memset_async: null pointer");
  auto ctx = get_context();
  const AllocLookup dst = lookup_allocation(*ctx, dst_dev, bytes);

  auto ss = resolve_stream(ctx, stream);
  if ((dst.raw_offset % 4u) == 0u && (bytes % 4u) == 0u) {
    const std::uint32_t b = static_cast<std::uint8_t>(byte_value);
    const std::uint32_t word = b | (b << 8u) | (b << 16u) | (b << 24u);
    std::lock_guard<std::mutex> lock(ss->mutex);
    ensure_recording_locked(*ss);
    record_memory_barrier_locked(
        *ss, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
            VK_ACCESS_TRANSFER_READ_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT);
    ctx->vkCmdFillBuffer(ss->active_cmd, dst.buffer, static_cast<VkDeviceSize>(dst.raw_offset),
                         static_cast<VkDeviceSize>(bytes), word);
    record_memory_barrier_locked(
        *ss, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
  } else {
    RawVkAlloc staging = allocate_vk_buffer_once(
        ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, /*prefer_cached=*/false);
    std::memset(staging.mapped, byte_value, bytes);
    flush_if_non_coherent(*ctx, staging);
    std::lock_guard<std::mutex> lock(ss->mutex);
    ensure_recording_locked(*ss);
    record_memory_barrier_locked(
        *ss, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = static_cast<VkDeviceSize>(dst.raw_offset);
    region.size = static_cast<VkDeviceSize>(bytes);
    ctx->vkCmdCopyBuffer(ss->active_cmd, staging.buffer, dst.buffer, 1, &region);
    record_memory_barrier_locked(
        *ss, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    ss->active_stagings.push_back(PendingStaging{std::move(staging), 0});
  }
}

void stream_synchronize(StreamHandle stream) {
  auto ctx = get_context();
  auto ss = resolve_stream(ctx, stream);
  std::uint64_t val = 0;
  {
    std::lock_guard<std::mutex> lock(ss->mutex);
    if (ss->recording || !ss->pending_waits.empty()) {
      val = submit_locked(*ss);
    } else if (ss->next_timeline_val > 1) {
      val = ss->next_timeline_val - 1;
    }
  }
  wait_stream_value(ss, val);
}

namespace vulkan_detail {

const VulkanDeviceTable& device_table() {
  auto ctx = get_context();
  return ctx->dev_table;
}

void register_device_cleanup(void (*cleanup_fn)(const VulkanDeviceTable&, void*), void* user_data) {
  auto ctx = get_context();
  std::lock_guard<std::mutex> lock(ctx->cleanup_mutex);
  ctx->cleanups.push_back(CleanupEntry{cleanup_fn, user_data});
}

VulkanBufferSlice resolve_buffer(const void* ptr, std::size_t min_bytes) {
  auto ctx = get_context();
  const AllocLookup a = lookup_allocation(*ctx, ptr, min_bytes);
  const std::size_t align = ctx->dev_table.min_storage_buffer_offset_alignment;
  const std::size_t aligned_off = a.raw_offset & ~(align - 1u);
  const std::size_t extra = a.raw_offset - aligned_off;
  const std::size_t max_range = ctx->dev_table.max_storage_buffer_range;
  const std::size_t remaining = a.alloc_size - aligned_off;
  const std::size_t range = std::min(remaining, max_range);
  if (extra + min_bytes > range) {
    throw std::out_of_range("Vulkan: buffer slice exceeds maxStorageBufferRange");
  }
  return VulkanBufferSlice{a.buffer, static_cast<VkDeviceSize>(aligned_off),
                           static_cast<VkDeviceSize>(range), static_cast<std::uint32_t>(extra)};
}

VkDescriptorBufferInfo scratch_zero_buffer_info() {
  auto ctx = get_context();
  return VkDescriptorBufferInfo{ctx->scratch_zero_alloc.buffer, 0, 16};
}

VulkanBufferSlice scratch_workspace(StreamHandle stream, std::size_t min_bytes) {
  if (min_bytes == 0) min_bytes = 4;
  auto ctx = get_context();
  auto ss = resolve_stream(ctx, stream);
  const std::size_t max_range = ctx->dev_table.max_storage_buffer_range;
  if (min_bytes > max_range) {
    throw std::out_of_range("Vulkan: scratch_workspace request exceeds maxStorageBufferRange");
  }

  for (;;) {
    std::uint64_t wait_val = 0;
    {
      std::lock_guard<std::mutex> lock(ss->mutex);
      if (ss->scratch_ws.buffer != VK_NULL_HANDLE && ss->scratch_ws.requested_bytes >= min_bytes) {
        const std::size_t range = std::min(ss->scratch_ws.alloc_size, max_range);
        return VulkanBufferSlice{ss->scratch_ws.buffer, 0, static_cast<VkDeviceSize>(range), 0u};
      }
      // Cannot destroy/replace scratch_ws while any earlier batch on this stream may still reference it.
      if (ss->recording || !ss->pending_waits.empty()) {
        wait_val = submit_locked(*ss);
      } else if (ss->completed_timeline_val + 1u < ss->next_timeline_val) {
        wait_val = ss->next_timeline_val - 1u;
      } else {
        destroy_raw_vk_alloc(*ctx, ss->scratch_ws);
        ss->scratch_ws = allocate_vk_buffer_with_hooks(
            ctx, min_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            /*prefer_cached=*/false);
        const std::size_t range = std::min(ss->scratch_ws.alloc_size, max_range);
        return VulkanBufferSlice{ss->scratch_ws.buffer, 0, static_cast<VkDeviceSize>(range), 0u};
      }
    }
    wait_stream_value(ss, wait_val);
  }
}

void dispatch_compute(StreamHandle stream, VkPipeline pipeline, VkPipelineLayout pipeline_layout,
                      VkDescriptorSetLayout desc_layout,
                      std::span<const VkDescriptorBufferInfo> bindings, const void* push_consts,
                      std::uint32_t push_size, std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                      bool barrier_before) {
  auto ctx = get_context();
  auto ss = resolve_stream(ctx, stream);
  const std::uint32_t need_descs = static_cast<std::uint32_t>(bindings.size());

  std::lock_guard<std::mutex> lock(ss->mutex);
  ensure_recording_locked(*ss);

  VkWriteDescriptorSet stack_writes[16];
  std::vector<VkWriteDescriptorSet> heap_writes;
  VkWriteDescriptorSet* writes = stack_writes;
  if (bindings.size() > 16u) {
    heap_writes.resize(bindings.size());
    writes = heap_writes.data();
  }

  if (barrier_before) {
    record_memory_barrier_locked(
        *ss, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  }
  ctx->vkCmdBindPipeline(ss->active_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

  if (ctx->has_push_descriptor && need_descs <= ctx->max_push_descriptors) {
    for (std::size_t i = 0; i < bindings.size(); ++i) {
      writes[i] = {};
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = VK_NULL_HANDLE;
      writes[i].dstBinding = static_cast<std::uint32_t>(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &bindings[i];
    }
    ctx->vkCmdPushDescriptorSetKHR(ss->active_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, need_descs,
                                   writes);
  } else {
    DescPoolChunk* chunk = nullptr;
    if (!ss->active_desc_pools.empty()) {
      DescPoolChunk& back = ss->active_desc_pools.back();
      if (back.target_val == 0 && back.sets_used + 1u <= kDescPoolMaxSets &&
          back.descs_used + need_descs <= kDescPoolMaxStorageDescs) {
        chunk = &back;
      }
    }
    if (chunk == nullptr) {
      VkDescriptorPool dp = VK_NULL_HANDLE;
      if (!ss->free_desc_pools.empty() && need_descs <= kDescPoolMaxStorageDescs) {
        dp = ss->free_desc_pools.back();
        ss->free_desc_pools.pop_back();
      } else {
        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = std::max(kDescPoolMaxStorageDescs, need_descs);

        VkDescriptorPoolCreateInfo dp_ci{};
        dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp_ci.maxSets = kDescPoolMaxSets;
        dp_ci.poolSizeCount = 1;
        dp_ci.pPoolSizes = &pool_size;
        vk_check(ctx->vkCreateDescriptorPool(ctx->device, &dp_ci, nullptr, &dp), "vkCreateDescriptorPool");
      }
      ss->active_desc_pools.push_back(DescPoolChunk{dp, 0u, 0u, 0u});
      chunk = &ss->active_desc_pools.back();
    }

    VkDescriptorSetAllocateInfo ds_ai{};
    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool = chunk->pool;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts = &desc_layout;

    VkDescriptorSet ds = VK_NULL_HANDLE;
    vk_check(ctx->vkAllocateDescriptorSets(ctx->device, &ds_ai, &ds), "vkAllocateDescriptorSets");
    chunk->sets_used += 1u;
    chunk->descs_used += need_descs;

    for (std::size_t i = 0; i < bindings.size(); ++i) {
      writes[i] = {};
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = ds;
      writes[i].dstBinding = static_cast<std::uint32_t>(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &bindings[i];
    }
    ctx->vkUpdateDescriptorSets(ctx->device, need_descs, writes, 0, nullptr);
    ctx->vkCmdBindDescriptorSets(ss->active_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &ds, 0,
                                 nullptr);
  }
  if (push_consts != nullptr && push_size > 0) {
    ctx->vkCmdPushConstants(ss->active_cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_consts);
  }
  ctx->vkCmdDispatch(ss->active_cmd, gx, gy, gz);
}

}  // namespace vulkan_detail

}  // namespace hal
}  // namespace ingine
