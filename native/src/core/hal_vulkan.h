// Internal Vulkan HAL bridge shared between hal_vulkan.cpp and ops_vulkan.cpp.
#pragma once

#include "core/hal.h"

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ingine::hal::vulkan_detail {

struct VulkanBufferSlice {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0;
  VkDeviceSize range = 0;
  std::uint32_t extra_bytes = 0;
};

struct VulkanDeviceTable {
  VkDevice device = VK_NULL_HANDLE;
  std::uint32_t compute_queue_family = 0;
  std::size_t max_storage_buffer_range = 0;
  std::size_t min_storage_buffer_offset_alignment = 16;
  std::uint32_t subgroup_size = 32;
  std::uint32_t max_per_stage_storage_buffers = 4;
  std::uint32_t max_compute_workgroup_invocations = 128;
  std::uint32_t max_compute_workgroup_size_x = 128;
  bool has_subgroup_arithmetic = false;
  bool has_subgroup_shuffle = false;
  bool has_shader_float16 = false;
  bool has_push_descriptor = false;
  std::uint32_t max_push_descriptors = 0;

  PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
  PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
  PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
  PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
  PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
  PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
  PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
  PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
};

// Returns the active Vulkan device dispatch table (initializes Vulkan context if needed).
const VulkanDeviceTable& device_table();

// Registers a cleanup callback invoked before vkDestroyDevice during VulkanContext teardown.
void register_device_cleanup(void (*cleanup_fn)(const VulkanDeviceTable&, void*), void* user_data);

// Resolves a persistent-mapped Vulkan allocation pointer into an aligned VkDescriptorBufferInfo slice.
VulkanBufferSlice resolve_buffer(const void* ptr, std::size_t min_bytes);

// Returns a valid scratch 4-byte VkDescriptorBufferInfo (e.g., when optional oob_flag is null).
VkDescriptorBufferInfo scratch_zero_buffer_info();

// Returns a per-stream reusable storage buffer slice of at least `min_bytes` bytes.
// Valid across sequential dispatches on `stream` until the next call that grows the workspace.
VulkanBufferSlice scratch_workspace(StreamHandle stream, std::size_t min_bytes);

// Records a compute dispatch + optional pre-barrier onto `stream` using per-stream pooled descriptors.
// Pass barrier_before=false for subsequent independent dispatches in the same batch reading shared inputs
// and writing disjoint output slices.
void dispatch_compute(StreamHandle stream, VkPipeline pipeline, VkPipelineLayout pipeline_layout,
                      VkDescriptorSetLayout desc_layout,
                      std::span<const VkDescriptorBufferInfo> bindings, const void* push_consts,
                      std::uint32_t push_size, std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                      bool barrier_before = true);

}  // namespace ingine::hal::vulkan_detail
