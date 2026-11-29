#include "core/ops.h"

#include "core/act.h"
#include "core/arena.h"
#include "core/hal_vulkan.h"
#include "core/kleidiai_gemm.h"
#include "decode_q4_spv.h"
#include "embed_q4_spv.h"
#include "exl3_dequant_col_spv.h"
#include "exl3_dequant_row_spv.h"
#include "exl3_moe_down_d8_spv.h"
#include "exl3_moe_down_reduce_spv.h"
#include "exl3_moe_down_sg_spv.h"
#include "exl3_moe_down_spv.h"
#include "exl3_moe_pre_fwht_d8_spv.h"
#include "exl3_moe_pre_fwht_spv.h"
#include "exl3_moe_up_d8_spv.h"
#include "exl3_moe_up_u4_spv.h"
#include "exl3_moe_up_sg_spv.h"
#include "exl3_moe_up_spv.h"
#include "fp8_row_gemv_spv.h"
#include "fp8_row_gemv_vec4_spv.h"
#include "q4_row_gemv_vec4_spv.h"
#include "q4_row_gemm_m8_spv.h"
#include "portable_sconv_m1_spv.h"
#include "portable_mix_m1_spv.h"
#include "portable_msg_gates_prep_m1_spv.h"
#include "portable_msg_gates_down_m1_spv.h"
#include "portable_msg_gates_up_m1_spv.h"
#include "portable_rmsnorm_act_m1_spv.h"
#include "portable_router_m1_spv.h"
#include "portable_attn_qrel_m1_spv.h"
#include "portable_attn_kv_update_m1_spv.h"
#include "portable_attn_gqa_m1_spv.h"
#include "portable_attn_gqa_split_m1_spv.h"
#include "portable_attn_gqa_reduce_m1_spv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::ops {
namespace {

struct PipelineBundle {
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkShaderModule shader = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
};

struct VulkanPipelines {
  std::mutex mutex;
  bool initialized = false;
  PipelineBundle decode_q4;
  PipelineBundle embed_q4;
  PipelineBundle exl3_dequant_row;
  PipelineBundle exl3_dequant_col;
  PipelineBundle exl3_moe_pre_fwht;
  PipelineBundle exl3_moe_pre_fwht_d8;
  PipelineBundle exl3_moe_up;
  PipelineBundle exl3_moe_up_sg;
  PipelineBundle exl3_moe_up_d8;
  PipelineBundle exl3_moe_up_u4;
  PipelineBundle exl3_moe_down;
  PipelineBundle exl3_moe_down_sg;
  PipelineBundle exl3_moe_down_d8;
  PipelineBundle exl3_moe_down_reduce;
  PipelineBundle fp8_row_gemv;
  PipelineBundle fp8_row_gemv_vec4;
  PipelineBundle q4_row_gemv_vec4;
  PipelineBundle q4_row_gemm_m8;
  PipelineBundle portable_sconv_m1;
  PipelineBundle portable_mix_m1;
  PipelineBundle portable_msg_gates_prep_m1;
  PipelineBundle portable_msg_gates_down_m1;
  PipelineBundle portable_msg_gates_up_m1;
  PipelineBundle portable_rmsnorm_act_m1;
  PipelineBundle portable_router_m1;
  PipelineBundle portable_attn_qrel_m1;
  PipelineBundle portable_attn_kv_update_m1;
  PipelineBundle portable_attn_gqa_m1;
  PipelineBundle portable_attn_gqa_split_m1;
  PipelineBundle portable_attn_gqa_reduce_m1;
};

VulkanPipelines& pipeline_cache() {
  static VulkanPipelines cache;
  return cache;
}

void destroy_bundle(const hal::vulkan_detail::VulkanDeviceTable& dt, PipelineBundle& b) noexcept {
  if (b.pipeline != VK_NULL_HANDLE && dt.vkDestroyPipeline) {
    dt.vkDestroyPipeline(dt.device, b.pipeline, nullptr);
    b.pipeline = VK_NULL_HANDLE;
  }
  if (b.shader != VK_NULL_HANDLE && dt.vkDestroyShaderModule) {
    dt.vkDestroyShaderModule(dt.device, b.shader, nullptr);
    b.shader = VK_NULL_HANDLE;
  }
  if (b.layout != VK_NULL_HANDLE && dt.vkDestroyPipelineLayout) {
    dt.vkDestroyPipelineLayout(dt.device, b.layout, nullptr);
    b.layout = VK_NULL_HANDLE;
  }
  if (b.dsl != VK_NULL_HANDLE && dt.vkDestroyDescriptorSetLayout) {
    dt.vkDestroyDescriptorSetLayout(dt.device, b.dsl, nullptr);
    b.dsl = VK_NULL_HANDLE;
  }
}

void cleanup_pipelines(const hal::vulkan_detail::VulkanDeviceTable& dt, void* /*user*/) {
  VulkanPipelines& cache = pipeline_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  destroy_bundle(dt, cache.portable_attn_gqa_reduce_m1);
  destroy_bundle(dt, cache.portable_attn_gqa_split_m1);
  destroy_bundle(dt, cache.portable_attn_gqa_m1);
  destroy_bundle(dt, cache.portable_attn_kv_update_m1);
  destroy_bundle(dt, cache.portable_attn_qrel_m1);
  destroy_bundle(dt, cache.portable_router_m1);
  destroy_bundle(dt, cache.portable_rmsnorm_act_m1);
  destroy_bundle(dt, cache.portable_msg_gates_up_m1);
  destroy_bundle(dt, cache.portable_msg_gates_down_m1);
  destroy_bundle(dt, cache.portable_msg_gates_prep_m1);
  destroy_bundle(dt, cache.portable_mix_m1);
  destroy_bundle(dt, cache.portable_sconv_m1);
  destroy_bundle(dt, cache.q4_row_gemm_m8);
  destroy_bundle(dt, cache.q4_row_gemv_vec4);
  destroy_bundle(dt, cache.fp8_row_gemv_vec4);
  destroy_bundle(dt, cache.fp8_row_gemv);
  destroy_bundle(dt, cache.exl3_moe_down_reduce);
  destroy_bundle(dt, cache.exl3_moe_down_d8);
  destroy_bundle(dt, cache.exl3_moe_down_sg);
  destroy_bundle(dt, cache.exl3_moe_down);
  destroy_bundle(dt, cache.exl3_moe_up_u4);
  destroy_bundle(dt, cache.exl3_moe_up_d8);
  destroy_bundle(dt, cache.exl3_moe_up_sg);
  destroy_bundle(dt, cache.exl3_moe_up);
  destroy_bundle(dt, cache.exl3_moe_pre_fwht_d8);
  destroy_bundle(dt, cache.exl3_moe_pre_fwht);
  destroy_bundle(dt, cache.exl3_dequant_col);
  destroy_bundle(dt, cache.exl3_dequant_row);
  destroy_bundle(dt, cache.embed_q4);
  destroy_bundle(dt, cache.decode_q4);
  cache.initialized = false;
}

PipelineBundle build_compute_pipeline(const hal::vulkan_detail::VulkanDeviceTable& dt,
                                      std::uint32_t num_bindings, std::uint32_t push_size,
                                      const std::uint32_t* spv_words, std::size_t spv_bytes) {
  PipelineBundle b;
  try {
    std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
    for (std::uint32_t i = 0; i < num_bindings; ++i) {
      bindings[i] = {};
      bindings[i].binding = i;
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    if (dt.has_push_descriptor) {
      dsl_ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    }
    dsl_ci.bindingCount = num_bindings;
    dsl_ci.pBindings = bindings.data();
    if (dt.vkCreateDescriptorSetLayout(dt.device, &dsl_ci, nullptr, &b.dsl) != VK_SUCCESS) {
      throw std::runtime_error("Vulkan: vkCreateDescriptorSetLayout failed");
    }

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = push_size;

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &b.dsl;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pc_range;
    if (dt.vkCreatePipelineLayout(dt.device, &pl_ci, nullptr, &b.layout) != VK_SUCCESS) {
      throw std::runtime_error("Vulkan: vkCreatePipelineLayout failed");
    }

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spv_bytes;
    sm_ci.pCode = spv_words;
    if (dt.vkCreateShaderModule(dt.device, &sm_ci, nullptr, &b.shader) != VK_SUCCESS) {
      throw std::runtime_error("Vulkan: vkCreateShaderModule failed");
    }

    VkPipelineShaderStageCreateInfo stage_ci{};
    stage_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_ci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_ci.module = b.shader;
    stage_ci.pName = "main";

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage = stage_ci;
    cp_ci.layout = b.layout;
    if (dt.vkCreateComputePipelines(dt.device, VK_NULL_HANDLE, 1, &cp_ci, nullptr, &b.pipeline) != VK_SUCCESS) {
      throw std::runtime_error("Vulkan: vkCreateComputePipelines failed");
    }
  } catch (...) {
    destroy_bundle(dt, b);
    throw;
  }
  return b;
}

struct DecodeQ4Push {
  std::uint32_t rows;
  std::uint32_t hidden_size;
  std::uint32_t tbl_byte_off;
  std::uint32_t out_word_off;
};

struct EmbedQ4Push {
  std::uint32_t tokens;
  std::uint32_t vocab_size;
  std::uint32_t hidden_size;
  std::uint32_t rounding_mode;
  float eps;
  std::uint32_t tok_word_off;
  std::uint32_t tbl_byte_off;
  std::uint32_t norm_word_off;
  std::uint32_t out_word_off;
  std::uint32_t oob_word_off;
  std::uint32_t has_oob_flag;
};

struct Exl3DequantRowPush {
  std::uint32_t bits;
  std::uint32_t num_experts;
  std::uint32_t num_selected;
  std::uint32_t rows;
  std::uint32_t cols;
  std::uint32_t codes_byte_off;
  std::uint32_t rin_byte_off;
  std::uint32_t exp_word_off;
  std::uint32_t out_word_off;
  std::uint32_t out_sel_offset;
  std::uint32_t use_expert_override;
  std::uint32_t expert_override;
};

struct Exl3DequantColPush {
  std::uint32_t num_experts;
  std::uint32_t num_selected;
  std::uint32_t rows;
  std::uint32_t cols;
  std::uint32_t out_mode;
  std::uint32_t tmp_word_off;
  std::uint32_t rout_byte_off;
  std::uint32_t exp_word_off;
  std::uint32_t out_word_off;
  std::uint32_t out_sel_offset;
  std::uint32_t use_expert_override;
  std::uint32_t expert_override;
};

struct Exl3MoePreFwhtPush {
  std::uint32_t M;
  std::uint32_t top_k;
  std::uint32_t cols;
  std::uint32_t num_experts;
  std::uint32_t io_mode;
  std::uint32_t x_per_slot;
  std::uint32_t x_byte_off;
  std::uint32_t idx_word_off;
  std::uint32_t rin_byte_off;
  std::uint32_t out_word_off;
  std::uint32_t single_slot_mode;
  std::uint32_t target_slot;
  std::uint32_t expert_override;
};

struct Exl3MoeUpSgPush {
  std::uint32_t bits;
  std::uint32_t M;
  std::uint32_t top_k;
  std::uint32_t hidden_size;
  std::uint32_t inter_size;
  std::uint32_t num_experts;
  std::uint32_t io_mode;
  float gate_softcap;
  float up_softcap;
  std::uint32_t xhat_word_off;
  std::uint32_t idx_word_off;
  std::uint32_t codes_byte_off;
  std::uint32_t rout_byte_off;
  std::uint32_t out_byte_off;
  std::uint32_t single_slot_mode;
  std::uint32_t target_slot;
  std::uint32_t expert_override;
};

struct Exl3MoeDownSgPush {
  std::uint32_t bits;
  std::uint32_t M;
  std::uint32_t top_k;
  std::uint32_t hidden_size;
  std::uint32_t inter_size;
  std::uint32_t num_experts;
  std::uint32_t act_mode;
  std::uint32_t ahat_word_off;
  std::uint32_t idx_word_off;
  std::uint32_t codes_byte_off;
  std::uint32_t rout_byte_off;
  std::uint32_t ws_word_off;
  std::uint32_t single_slot_mode;
  std::uint32_t target_slot;
  std::uint32_t expert_override;
};

struct Exl3MoePreFwhtD8Push {
  std::uint32_t M;
  std::uint32_t top_k;
  std::uint32_t cols;
  std::uint32_t io_mode;
  std::uint32_t x_per_slot;
  std::uint32_t x_byte_off;
  std::uint32_t out_word_off;
  std::uint32_t base_slot;
  std::uint32_t batch_k;
  std::uint32_t rin_byte_off[8];
};

struct Exl3MoeUpD8Push {
  std::uint32_t bits;
  std::uint32_t M;
  std::uint32_t top_k;
  std::uint32_t hidden_size;
  std::uint32_t inter_size;
  std::uint32_t io_mode;
  float gate_softcap;
  float up_softcap;
  std::uint32_t xhat_word_off;
  std::uint32_t out_byte_off;
  std::uint32_t base_slot;
  std::uint32_t batch_k;
  std::uint32_t codes_word_off[8];
  std::uint32_t rout_byte_off[8];
};

struct Exl3MoeDownD8Push {
  std::uint32_t bits;
  std::uint32_t M;
  std::uint32_t top_k;
  std::uint32_t hidden_size;
  std::uint32_t inter_size;
  std::uint32_t act_mode;
  std::uint32_t ahat_word_off;
  std::uint32_t ws_word_off;
  std::uint32_t base_slot;
  std::uint32_t batch_k;
  std::uint32_t codes_word_off[8];
  std::uint32_t rout_byte_off[8];
};

struct Exl3MoeUpU4Push {
  std::uint32_t flags;
  std::uint32_t hidden_size;
  std::uint32_t inter_size;
  float gate_softcap;
  float up_softcap;
  std::uint32_t xhat_word_off;
  std::uint32_t out_byte_off;
  std::uint32_t codes_word_off[8];
  std::uint32_t rout_byte_off[8];
  std::uint32_t slot_pack[8];
};
static_assert(sizeof(Exl3MoeUpU4Push) <= 128u, "Exl3MoeUpU4Push exceeds 128B Vulkan push constant limit");

struct Exl3MoeUpPush {
  std::uint32_t bits;
  std::uint32_t M;
  std::uint32_t top_k;
  std::uint32_t hidden_size;
  std::uint32_t inter_size;
  std::uint32_t num_experts;
  std::uint32_t io_mode;
  float gate_softcap;
  float up_softcap;
  std::uint32_t x_byte_off;
  std::uint32_t idx_word_off;
  std::uint32_t codes_byte_off;
  std::uint32_t rin_byte_off;
  std::uint32_t rout_byte_off;
  std::uint32_t out_byte_off;
  std::uint32_t single_slot_mode;
  std::uint32_t target_slot;
  std::uint32_t expert_override;
};

struct Exl3MoeDownPush {
  std::uint32_t bits;
  std::uint32_t M;
  std::uint32_t top_k;
  std::uint32_t hidden_size;
  std::uint32_t inter_size;
  std::uint32_t num_experts;
  std::uint32_t act_mode;
  std::uint32_t act_byte_off;
  std::uint32_t idx_word_off;
  std::uint32_t codes_byte_off;
  std::uint32_t rin_byte_off;
  std::uint32_t rout_byte_off;
  std::uint32_t ws_word_off;
  std::uint32_t single_slot_mode;
  std::uint32_t target_slot;
  std::uint32_t expert_override;
};

struct Exl3MoeDownReducePush {
  std::uint32_t M;
  std::uint32_t top_k;
  std::uint32_t hidden_size;
  std::uint32_t apply_short_conv;
  std::uint32_t has_hist_out;
  std::uint32_t ws_word_off;
  std::uint32_t weights_word_off;
  std::uint32_t conv_w_word_off;
  std::uint32_t conv_state_word_off;
  std::uint32_t out_word_off;
  std::uint32_t hist_out_word_off;
};

struct Fp8RowGemvPush {
  std::uint32_t M;
  std::uint32_t rows;
  std::uint32_t cols;
  std::uint32_t x_stride;
  std::uint32_t k_stride;
  std::uint32_t y_stride;
  std::uint32_t y_row_off;
  std::uint32_t in_mode;
  std::uint32_t out_mode;
  std::uint32_t x_byte_off;
  std::uint32_t w_byte_off;
  std::uint32_t s_word_off;
  std::uint32_t y_byte_off;
};

struct Q4RowGemvPush {
  std::uint32_t M;
  std::uint32_t rows;
  std::uint32_t cols;
  std::uint32_t x_stride;
  std::uint32_t k_stride;
  std::uint32_t y_stride;
  std::uint32_t y_row_off;
  std::uint32_t in_mode;
  std::uint32_t out_mode;
  std::uint32_t x_byte_off;
  std::uint32_t w_byte_off;
  std::uint32_t s_byte_off;
  std::uint32_t y_byte_off;
};

struct PortableSconvM1Push {
  std::uint32_t in_word_off;
  std::uint32_t cw_word_off;
  std::uint32_t cs_word_off;
  std::uint32_t out_slot;
};

struct PortableMixM1Push {
  std::uint32_t nblocks;
  std::uint32_t blk0;
  std::uint32_t blk1;
  std::uint32_t blk2;
  std::uint32_t blk3;
  std::uint32_t base_slot;
  std::uint32_t write_slot;
  std::uint32_t partial_slot;
  std::uint32_t Q;
  std::uint32_t skip;
  std::uint32_t out_f32_slot;
  std::uint32_t write_act;
  std::uint32_t act_mode;
  std::uint32_t q_word_off;
  std::uint32_t nw_word_off;
  std::uint32_t out_act_word_off;
};

struct PortableMsgGatesPrepM1Push {
  std::uint32_t h_slot;
  std::uint32_t h_shared;
  std::uint32_t msg_slot;
  std::uint32_t act_mode;
};

struct PortableMsgGatesDownM1Push {
  std::uint32_t act_mode;
  std::uint32_t wd_byte_off;
};

struct PortableMsgGatesUpM1Push {
  std::uint32_t h_slot;
  std::uint32_t h_shared;
  std::uint32_t msg_slot;
  std::uint32_t act_mode;
  std::uint32_t wf_byte_off;
  std::uint32_t wg_byte_off;
};

struct PortableRmsnormActM1Push {
  std::uint32_t act_mode;
  std::uint32_t nw_word_off;
  std::uint32_t out_act_word_off;
};

struct PortableRouterM1Push {
  std::uint32_t num_experts;
  std::uint32_t act_mode;
  std::uint32_t x_byte_off;
  std::uint32_t w_byte_off;
  std::uint32_t b_word_off;
};

struct PortableAttnQrelM1Push {
  std::uint32_t is_full;
  float tau;
  std::uint32_t rel_extent_used;
  std::uint32_t act_mode;
  std::uint32_t q_off;
  std::uint32_t rel_off;
};

struct PortableAttnKvUpdateM1Push {
  std::uint32_t is_full;
  std::uint32_t kv_format;
  std::uint32_t act_mode;
  std::uint32_t pos;
  std::uint32_t cache_row_word_off;
  std::uint32_t ring_pos_idx;
  std::uint32_t k_off;
  std::uint32_t v_off;
  std::uint32_t kdyn_off;
  std::uint32_t vdyn_off;
  std::uint32_t ck_word_off;
  std::uint32_t cv_word_off;
};

struct PortableAttnGqaM1Push {
  std::uint32_t is_full;
  std::uint32_t kv_format;
  std::uint32_t act_mode;
  std::uint32_t pos;
  std::uint32_t cache_base_words;
  std::uint32_t ring_pos_base;
  std::uint32_t gate_off;
  std::uint32_t sink_off;
  std::uint32_t track_heat;
  std::uint32_t thermal_max_pages;
  std::uint32_t heat_word_off;
};

struct PortableAttnGqaSplitM1Push {
  std::uint32_t is_full;
  std::uint32_t kv_format;
  std::uint32_t act_mode;
  std::uint32_t pos;
  std::uint32_t cache_base_words;
  std::uint32_t ring_pos_base;
  std::uint32_t num_splits;
  std::uint32_t part_word_off;
  std::uint32_t sink_off;
  std::uint32_t track_heat;
  std::uint32_t thermal_max_pages;
  std::uint32_t heat_word_off;
};

struct PortableAttnGqaReduceM1Push {
  std::uint32_t act_mode;
  std::uint32_t num_splits;
  std::uint32_t part_word_off;
  std::uint32_t gate_off;
  std::uint32_t sink_off;
};

VulkanPipelines& ensure_pipelines() {
  const auto& dt = hal::vulkan_detail::device_table();
  VulkanPipelines& cache = pipeline_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  if (!cache.initialized) {
    cache.decode_q4 = build_compute_pipeline(dt, 2, sizeof(DecodeQ4Push), kDecodeQ4Spv, kDecodeQ4Spv_size_bytes);
    cache.embed_q4 = build_compute_pipeline(dt, 5, sizeof(EmbedQ4Push), kEmbedQ4Spv, kEmbedQ4Spv_size_bytes);
    cache.exl3_dequant_row = build_compute_pipeline(
        dt, 4, sizeof(Exl3DequantRowPush), kExl3DequantRowSpv, kExl3DequantRowSpv_size_bytes);
    cache.exl3_dequant_col = build_compute_pipeline(
        dt, 4, sizeof(Exl3DequantColPush), kExl3DequantColSpv, kExl3DequantColSpv_size_bytes);
    cache.exl3_moe_pre_fwht = build_compute_pipeline(
        dt, 4, sizeof(Exl3MoePreFwhtPush), kExl3MoePreFwhtSpv, kExl3MoePreFwhtSpv_size_bytes);
    cache.exl3_moe_up =
        build_compute_pipeline(dt, 6, sizeof(Exl3MoeUpPush), kExl3MoeUpSpv, kExl3MoeUpSpv_size_bytes);
    cache.exl3_moe_up_sg =
        build_compute_pipeline(dt, 5, sizeof(Exl3MoeUpSgPush), kExl3MoeUpSgSpv, kExl3MoeUpSgSpv_size_bytes);
    cache.exl3_moe_down =
        build_compute_pipeline(dt, 6, sizeof(Exl3MoeDownPush), kExl3MoeDownSpv, kExl3MoeDownSpv_size_bytes);
    cache.exl3_moe_down_sg =
        build_compute_pipeline(dt, 5, sizeof(Exl3MoeDownSgPush), kExl3MoeDownSgSpv, kExl3MoeDownSgSpv_size_bytes);
    cache.exl3_moe_down_reduce = build_compute_pipeline(
        dt, 6, sizeof(Exl3MoeDownReducePush), kExl3MoeDownReduceSpv, kExl3MoeDownReduceSpv_size_bytes);
    cache.fp8_row_gemv =
        build_compute_pipeline(dt, 4, sizeof(Fp8RowGemvPush), kFp8RowGemvSpv, kFp8RowGemvSpv_size_bytes);
    cache.fp8_row_gemv_vec4 =
        build_compute_pipeline(dt, 4, sizeof(Fp8RowGemvPush), kFp8RowGemvVec4Spv, kFp8RowGemvVec4Spv_size_bytes);
    cache.q4_row_gemv_vec4 =
        build_compute_pipeline(dt, 4, sizeof(Q4RowGemvPush), kQ4RowGemvVec4Spv, kQ4RowGemvVec4Spv_size_bytes);
    cache.q4_row_gemm_m8 =
        build_compute_pipeline(dt, 4, sizeof(Q4RowGemvPush), kQ4RowGemmM8Spv, kQ4RowGemmM8Spv_size_bytes);
    if (dt.max_per_stage_storage_buffers >= 10u) {
      cache.exl3_moe_pre_fwht_d8 = build_compute_pipeline(
          dt, 10, sizeof(Exl3MoePreFwhtD8Push), kExl3MoePreFwhtD8Spv, kExl3MoePreFwhtD8Spv_size_bytes);
      if (dt.has_shader_float16) {
        cache.exl3_moe_up_d8 = build_compute_pipeline(
            dt, 10, sizeof(Exl3MoeUpD8Push), kExl3MoeUpD8Spv, kExl3MoeUpD8Spv_size_bytes);
        if (dt.max_compute_workgroup_invocations >= 512u &&
            dt.max_compute_workgroup_size_x >= 512u) {
          cache.exl3_moe_up_u4 = build_compute_pipeline(
              dt, 10, sizeof(Exl3MoeUpU4Push), kExl3MoeUpU4Spv, kExl3MoeUpU4Spv_size_bytes);
        }
        cache.exl3_moe_down_d8 = build_compute_pipeline(
            dt, 10, sizeof(Exl3MoeDownD8Push), kExl3MoeDownD8Spv, kExl3MoeDownD8Spv_size_bytes);
      }
    }
    if (dt.has_subgroup_shuffle && dt.subgroup_size >= 8u) {
      cache.portable_sconv_m1 = build_compute_pipeline(
          dt, 4, sizeof(PortableSconvM1Push), kPortableSconvM1Spv, kPortableSconvM1Spv_size_bytes);
      cache.portable_mix_m1 = build_compute_pipeline(
          dt, 4, sizeof(PortableMixM1Push), kPortableMixM1Spv, kPortableMixM1Spv_size_bytes);
      cache.portable_msg_gates_prep_m1 = build_compute_pipeline(
          dt, 2, sizeof(PortableMsgGatesPrepM1Push), kPortableMsgGatesPrepM1Spv, kPortableMsgGatesPrepM1Spv_size_bytes);
      cache.portable_msg_gates_down_m1 = build_compute_pipeline(
          dt, 3, sizeof(PortableMsgGatesDownM1Push), kPortableMsgGatesDownM1Spv, kPortableMsgGatesDownM1Spv_size_bytes);
      cache.portable_msg_gates_up_m1 = build_compute_pipeline(
          dt, 5, sizeof(PortableMsgGatesUpM1Push), kPortableMsgGatesUpM1Spv, kPortableMsgGatesUpM1Spv_size_bytes);
      cache.portable_rmsnorm_act_m1 = build_compute_pipeline(
          dt, 3, sizeof(PortableRmsnormActM1Push), kPortableRmsnormActM1Spv, kPortableRmsnormActM1Spv_size_bytes);
      cache.portable_router_m1 = build_compute_pipeline(
          dt, 4, sizeof(PortableRouterM1Push), kPortableRouterM1Spv, kPortableRouterM1Spv_size_bytes);
      if (dt.has_subgroup_arithmetic) {
        cache.portable_attn_qrel_m1 = build_compute_pipeline(
            dt, 6, sizeof(PortableAttnQrelM1Push), kPortableAttnQrelM1Spv, kPortableAttnQrelM1Spv_size_bytes);
        cache.portable_attn_kv_update_m1 = build_compute_pipeline(
            dt, 8, sizeof(PortableAttnKvUpdateM1Push), kPortableAttnKvUpdateM1Spv, kPortableAttnKvUpdateM1Spv_size_bytes);
        cache.portable_attn_gqa_m1 = build_compute_pipeline(
            dt, 8, sizeof(PortableAttnGqaM1Push), kPortableAttnGqaM1Spv, kPortableAttnGqaM1Spv_size_bytes);
        cache.portable_attn_gqa_split_m1 = build_compute_pipeline(
            dt, 8, sizeof(PortableAttnGqaSplitM1Push), kPortableAttnGqaSplitM1Spv, kPortableAttnGqaSplitM1Spv_size_bytes);
        cache.portable_attn_gqa_reduce_m1 = build_compute_pipeline(
            dt, 3, sizeof(PortableAttnGqaReduceM1Push), kPortableAttnGqaReduceM1Spv, kPortableAttnGqaReduceM1Spv_size_bytes);
      }
    }
    hal::vulkan_detail::register_device_cleanup(&cleanup_pipelines, nullptr);
    cache.initialized = true;
  }
  return cache;
}

}  // namespace

OpResolution resolve_embed_q4_rmsnorm(const EmbedQ4RmsNormDesc& desc, bool allow_fallback) {
  validate_embed_q4_rmsnorm_desc(desc);
  const bool native_ok = desc.hidden_size == 2304 && desc.out_row_stride == 2304 &&
                         std::fabs(desc.eps - 1e-6f) == 0.f;
  if (native_ok) {
    return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::Native,
                        "vulkan compute Q4_0 embed + RMSNorm"};
  }
  if (allow_fallback) {
    return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::PortableFallback,
                        "vulkan fallback for non-specialized shape, stride, or eps"};
  }
  return OpResolution{false, hal::BackendKind::Vulkan, DispatchPath::PortableFallback,
                      "vulkan native embed_q4 requires H=2304, out_row_stride=2304, and eps=1e-6"};
}

void decode_q4_0(const void* table_q4, int rows, int hidden_size, float* out_f32, hal::StreamHandle stream) {
  if (!table_q4 || !out_f32) throw std::invalid_argument("decode_q4_0: null pointer");
  if (rows < 1) throw std::invalid_argument("decode_q4_0: rows must be >= 1");
  if (hidden_size <= 0 || (hidden_size % 32) != 0) {
    throw std::invalid_argument("decode_q4_0: hidden_size must be a positive multiple of 32");
  }

  VulkanPipelines& pipes = ensure_pipelines();
  const std::size_t row_bytes =
      static_cast<std::size_t>(hidden_size / 2) + static_cast<std::size_t>(hidden_size / 32) * 2;
  const auto tbl = hal::vulkan_detail::resolve_buffer(table_q4, static_cast<std::size_t>(rows) * row_bytes);
  const auto out = hal::vulkan_detail::resolve_buffer(
      out_f32, static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden_size) * sizeof(float));

  const DecodeQ4Push pc{
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(hidden_size),
      tbl.extra_bytes,
      out.extra_bytes / 4u,
  };
  const VkDescriptorBufferInfo bindings[2] = {
      VkDescriptorBufferInfo{tbl.buffer, tbl.offset, tbl.range},
      VkDescriptorBufferInfo{out.buffer, out.offset, out.range},
  };
  hal::vulkan_detail::dispatch_compute(stream, pipes.decode_q4.pipeline, pipes.decode_q4.layout,
                                       pipes.decode_q4.dsl, std::span<const VkDescriptorBufferInfo>(bindings),
                                       &pc, sizeof(pc), static_cast<std::uint32_t>(rows), 1, 1);
}

DispatchPath run_embed_q4_rmsnorm(const EmbedQ4RmsNormDesc& desc, const EmbedQ4RmsNormArgs& args,
                                  hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_embed_q4_rmsnorm(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (!args.token_ids || !args.table_q4 || !args.norm_weight || !args.out) {
    throw std::invalid_argument("embed_q4_rmsnorm: null buffer argument");
  }
  if (!force_fallback && res.path == DispatchPath::Native) {
    switch (desc.token_bounds) {
      case TokenBoundsMode::Validate: {
        std::vector<std::int64_t> host_tokens(static_cast<std::size_t>(desc.tokens));
        hal::memcpy_d2h_async(host_tokens.data(), args.token_ids, host_tokens.size() * sizeof(std::int64_t), stream);
        hal::stream_synchronize(stream);
        try {
          validate_token_ids(host_tokens.data(), desc.tokens, desc.vocab_size);
          if (args.invalid_token_flag != nullptr) {
            hal::memset_async(args.invalid_token_flag, 0, sizeof(std::uint32_t), stream);
          }
        } catch (const std::out_of_range&) {
          if (args.invalid_token_flag != nullptr) {
            const std::uint32_t one = 1u;
            hal::memcpy_h2d_async(args.invalid_token_flag, &one, sizeof(one), stream);
            hal::stream_synchronize(stream);
          }
          throw;
        }
        break;
      }
      case TokenBoundsMode::DeferredFlag:
        if (args.invalid_token_flag == nullptr) {
          throw std::invalid_argument("embed_q4_rmsnorm: TokenBoundsMode::DeferredFlag requires invalid_token_flag");
        }
        hal::memset_async(args.invalid_token_flag, 0, sizeof(std::uint32_t), stream);
        break;
      case TokenBoundsMode::PreValidated:
        if (args.invalid_token_flag != nullptr) {
          hal::memset_async(args.invalid_token_flag, 0, sizeof(std::uint32_t), stream);
        }
        break;
    }

    VulkanPipelines& pipes = ensure_pipelines();
    const auto tok =
        hal::vulkan_detail::resolve_buffer(args.token_ids, static_cast<std::size_t>(desc.tokens) * sizeof(std::int64_t));
    const auto tbl = hal::vulkan_detail::resolve_buffer(
        args.table_q4, static_cast<std::size_t>(desc.vocab_size) * desc.weight_row_bytes);
    const auto norm = hal::vulkan_detail::resolve_buffer(
        args.norm_weight, static_cast<std::size_t>(desc.hidden_size) * sizeof(float));
    const auto out = hal::vulkan_detail::resolve_buffer(
        args.out, static_cast<std::size_t>(desc.tokens) * static_cast<std::size_t>(desc.out_row_stride) * sizeof(float));

    VkDescriptorBufferInfo oob_info = hal::vulkan_detail::scratch_zero_buffer_info();
    std::uint32_t oob_word_off = 0;
    std::uint32_t has_oob = 0;
    if (args.invalid_token_flag != nullptr) {
      const auto oob = hal::vulkan_detail::resolve_buffer(args.invalid_token_flag, sizeof(std::uint32_t));
      oob_info = VkDescriptorBufferInfo{oob.buffer, oob.offset, oob.range};
      oob_word_off = oob.extra_bytes / 4u;
      has_oob = 1u;
    }

    std::uint32_t round_mode = 0u;
    if (desc.output_rounding == ActRounding::Bf16Rn) round_mode = 1u;
    else if (desc.output_rounding == ActRounding::Fp16RnSat) round_mode = 2u;

    const EmbedQ4Push pc{
        static_cast<std::uint32_t>(desc.tokens),
        static_cast<std::uint32_t>(desc.vocab_size),
        static_cast<std::uint32_t>(desc.hidden_size),
        round_mode,
        desc.eps,
        tok.extra_bytes / 4u,
        tbl.extra_bytes,
        norm.extra_bytes / 4u,
        out.extra_bytes / 4u,
        oob_word_off,
        has_oob,
    };
    const VkDescriptorBufferInfo bindings[5] = {
        VkDescriptorBufferInfo{tok.buffer, tok.offset, tok.range},
        VkDescriptorBufferInfo{tbl.buffer, tbl.offset, tbl.range},
        VkDescriptorBufferInfo{norm.buffer, norm.offset, norm.range},
        VkDescriptorBufferInfo{out.buffer, out.offset, out.range},
        oob_info,
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.embed_q4.pipeline, pipes.embed_q4.layout,
                                         pipes.embed_q4.dsl, std::span<const VkDescriptorBufferInfo>(bindings),
                                         &pc, sizeof(pc), static_cast<std::uint32_t>(desc.tokens), 1, 1);
    return DispatchPath::Native;
  }
  if (!allow_fallback) throw std::invalid_argument("embed_q4_rmsnorm: portable fallback disabled");
  return run_embed_q4_rmsnorm_fallback(desc, args, stream);
}

OpResolution resolve_dense_gemm(const DenseGemmDesc& desc, bool allow_fallback) {
  validate_dense_gemm_desc(desc);
  if (kleidiai_bf16_gemm_available() && desc.input_dtype == DType::BF16) {
    return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::Native,
                        "vulkan arm64 KleidiAI BF16 GEMM"};
  }
  if (allow_fallback) {
    return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::PortableFallback,
                        "vulkan dense_gemm portable fallback"};
  }
  return OpResolution{false, hal::BackendKind::Vulkan, DispatchPath::PortableFallback,
                      "vulkan native dense_gemm requires ARM64 KleidiAI BF16 or allow_fallback=true"};
}

DispatchPath run_dense_gemm(const DenseGemmDesc& desc, const DenseGemmArgs& args,
                            hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_dense_gemm(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (!args.a || !args.b || !args.c) {
    throw std::invalid_argument("dense_gemm: null buffer argument");
  }
  if (!force_fallback && res.path == DispatchPath::Native) {
    const std::size_t M = static_cast<std::size_t>(desc.M);
    const std::size_t N = static_cast<std::size_t>(desc.N);
    const std::size_t lda = static_cast<std::size_t>(desc.lda);
    const std::size_t ldb = static_cast<std::size_t>(desc.ldb);
    const std::size_t ldc = static_cast<std::size_t>(desc.ldc);

    std::vector<std::uint16_t> host_a(M * lda);
    std::vector<std::uint16_t> host_b(N * ldb);
    hal::memcpy_d2h_async(host_a.data(), args.a, host_a.size() * sizeof(std::uint16_t), stream);
    hal::memcpy_d2h_async(host_b.data(), args.b, host_b.size() * sizeof(std::uint16_t), stream);
    hal::stream_synchronize(stream);

    if (desc.output_dtype == DType::FP32) {
      std::vector<float> host_c(M * ldc, 0.0f);
      if (!run_kleidiai_bf16_gemm(desc, host_a.data(), host_b.data(), host_c.data())) {
        throw std::runtime_error("dense_gemm: KleidiAI BF16 execution unexpectedly unavailable");
      }
      if (ldc == N) {
        hal::memcpy_h2d_async(args.c, host_c.data(), M * N * sizeof(float), stream);
      } else {
        auto* dst = static_cast<float*>(args.c);
        for (std::size_t m = 0; m < M; ++m) {
          hal::memcpy_h2d_async(dst + m * ldc, host_c.data() + m * ldc, N * sizeof(float), stream);
        }
      }
    } else {
      std::vector<std::uint16_t> host_c(M * ldc, 0u);
      if (!run_kleidiai_bf16_gemm(desc, host_a.data(), host_b.data(), host_c.data())) {
        throw std::runtime_error("dense_gemm: KleidiAI BF16 execution unexpectedly unavailable");
      }
      if (ldc == N) {
        hal::memcpy_h2d_async(args.c, host_c.data(), M * N * sizeof(std::uint16_t), stream);
      } else {
        auto* dst = static_cast<std::uint16_t*>(args.c);
        for (std::size_t m = 0; m < M; ++m) {
          hal::memcpy_h2d_async(dst + m * ldc, host_c.data() + m * ldc, N * sizeof(std::uint16_t), stream);
        }
      }
    }
    hal::stream_synchronize(stream);
    return DispatchPath::Native;
  }
  if (!allow_fallback) throw std::invalid_argument("dense_gemm: portable fallback disabled");
  return run_dense_gemm_fallback(desc, args, stream);
}

namespace {

std::uint32_t vulkan_dtype_mode(DType dt) {
  switch (dt) {
    case DType::FP32: return 0u;
    case DType::BF16: return 1u;
    case DType::FP16: return 2u;
    default: throw std::invalid_argument("vulkan ops: unsupported dtype");
  }
}

std::size_t typed_elem_size(DType dt) { return (dt == DType::FP32) ? 4u : 2u; }

}  // namespace

OpResolution resolve_exl3_dequant(const Exl3DequantDesc& desc, bool /*allow_fallback*/) {
  validate_exl3_dequant_desc(desc);
  return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::Native,
                      "vulkan compute EXL3 2/3-bit MCG + 128-pt FWHT dequant"};
}

DispatchPath run_exl3_dequant(const Exl3DequantDesc& desc, const Exl3DequantArgs& args,
                              hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_exl3_dequant(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (!args.codes || !args.rin || !args.rout || !args.experts || !args.out) {
    throw std::invalid_argument("exl3_dequant: null buffer argument");
  }
  if (force_fallback) {
    if (!allow_fallback) throw std::invalid_argument("exl3_dequant: portable fallback disabled");
    return run_exl3_dequant_fallback(desc, args, stream);
  }

  VulkanPipelines& pipes = ensure_pipelines();
  const auto& dev_tbl = hal::vulkan_detail::device_table();
  const std::size_t hw_limit = dev_tbl.max_storage_buffer_range;
  const std::size_t align = std::max<std::size_t>(dev_tbl.min_storage_buffer_offset_alignment, 1u);
  const std::size_t hw_safe = (hw_limit > align) ? (hw_limit - align) : hw_limit;
  const std::size_t slice_limit = std::min(desc.max_storage_slice_bytes, hw_safe);
  const std::size_t nt = static_cast<std::size_t>(desc.rows / 16);
  const std::size_t kt = static_cast<std::size_t>(desc.cols / 16);
  const std::size_t exp_code_stride = nt * kt * static_cast<std::size_t>(32 * desc.bits);
  const std::size_t exp_rin_stride = static_cast<std::size_t>(desc.cols) * 2u;
  const std::size_t exp_rout_stride = static_cast<std::size_t>(desc.rows) * 2u;
  const std::size_t total_code_bytes = static_cast<std::size_t>(desc.num_experts) * exp_code_stride;
  const std::size_t total_rin_bytes = static_cast<std::size_t>(desc.num_experts) * exp_rin_stride;
  const std::size_t total_rout_bytes = static_cast<std::size_t>(desc.num_experts) * exp_rout_stride;

  const std::size_t mat_elems = static_cast<std::size_t>(desc.rows) * static_cast<std::size_t>(desc.cols);
  const std::size_t out_elem_sz = typed_elem_size(desc.output_dtype);
  const std::size_t one_tmp_bytes = mat_elems * sizeof(float);
  const std::size_t one_out_bytes = mat_elems * out_elem_sz;
  if (one_tmp_bytes > hw_safe || one_out_bytes > hw_safe) {
    if (allow_fallback) {
      return run_exl3_dequant_fallback(desc, args, stream);
    }
    throw std::out_of_range("exl3_dequant: single-expert output exceeds Vulkan maxStorageBufferRange");
  }

  const std::size_t per_sel_peak = std::max(one_tmp_bytes, one_out_bytes);
  const int chunk_selected = static_cast<int>(
      std::min<std::size_t>(desc.num_selected, std::max<std::size_t>(1u, slice_limit / per_sel_peak)));
  DeviceBuffer tmp_f32(static_cast<std::size_t>(chunk_selected) * one_tmp_bytes);
  const std::uint32_t out_mode = vulkan_dtype_mode(desc.output_dtype);

  std::vector<std::int32_t> host_experts;
  auto load_host_experts = [&]() {
    if (!host_experts.empty()) return;
    host_experts.resize(static_cast<std::size_t>(desc.num_selected));
    hal::memcpy_d2h_async(host_experts.data(), args.experts, host_experts.size() * sizeof(std::int32_t), stream);
    hal::stream_synchronize(stream);
    for (std::int32_t e : host_experts) {
      if (e < 0 || e >= desc.num_experts) {
        throw std::out_of_range("exl3_dequant: expert index out of range");
      }
    }
  };

  for (int sel_base = 0; sel_base < desc.num_selected; sel_base += chunk_selected) {
    const int cur_n = std::min(chunk_selected, desc.num_selected - sel_base);
    const auto tmp_slice = hal::vulkan_detail::resolve_buffer(
        tmp_f32.p, static_cast<std::size_t>(cur_n) * one_tmp_bytes);
    const auto out_slice = hal::vulkan_detail::resolve_buffer(
        static_cast<const std::uint8_t*>(args.out) + static_cast<std::size_t>(sel_base) * one_out_bytes,
        static_cast<std::size_t>(cur_n) * one_out_bytes);
    if ((out_slice.extra_bytes & 3u) != 0u) {
      if (allow_fallback) {
        return run_exl3_dequant_fallback(desc, args, stream);
      }
      throw std::invalid_argument("exl3_dequant: output chunk pointer must be 4-byte aligned");
    }

    if (total_code_bytes <= slice_limit && total_rin_bytes <= slice_limit) {
      const auto codes_s = hal::vulkan_detail::resolve_buffer(args.codes, total_code_bytes);
      const auto rin_s = hal::vulkan_detail::resolve_buffer(args.rin, total_rin_bytes);
      const auto exp_s = hal::vulkan_detail::resolve_buffer(
          args.experts + sel_base, static_cast<std::size_t>(cur_n) * sizeof(std::int32_t));
      const Exl3DequantRowPush pc{
          static_cast<std::uint32_t>(desc.bits),
          static_cast<std::uint32_t>(desc.num_experts),
          static_cast<std::uint32_t>(cur_n),
          static_cast<std::uint32_t>(desc.rows),
          static_cast<std::uint32_t>(desc.cols),
          codes_s.extra_bytes,
          rin_s.extra_bytes,
          exp_s.extra_bytes / 4u,
          tmp_slice.extra_bytes / 4u,
          0u,
          0u,
          0u,
      };
      const VkDescriptorBufferInfo bindings[4] = {
          {codes_s.buffer, codes_s.offset, codes_s.range},
          {rin_s.buffer, rin_s.offset, rin_s.range},
          {exp_s.buffer, exp_s.offset, exp_s.range},
          {tmp_slice.buffer, tmp_slice.offset, tmp_slice.range},
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_dequant_row.pipeline, pipes.exl3_dequant_row.layout,
                                           pipes.exl3_dequant_row.dsl, bindings, &pc, sizeof(pc),
                                           static_cast<std::uint32_t>(desc.cols / 128),
                                           static_cast<std::uint32_t>(desc.rows / 16),
                                           static_cast<std::uint32_t>(cur_n));
    } else {
      load_host_experts();
      const VkDescriptorBufferInfo dummy_exp = hal::vulkan_detail::scratch_zero_buffer_info();
      for (int local = 0; local < cur_n; ++local) {
        const std::size_t e = static_cast<std::size_t>(host_experts[sel_base + local]);
        const auto codes_s = hal::vulkan_detail::resolve_buffer(
            static_cast<const std::uint8_t*>(args.codes) + e * exp_code_stride, exp_code_stride);
        const auto rin_s = hal::vulkan_detail::resolve_buffer(
            static_cast<const std::uint8_t*>(args.rin) + e * exp_rin_stride, exp_rin_stride);
        const Exl3DequantRowPush pc{
            static_cast<std::uint32_t>(desc.bits),
            1u,
            1u,
            static_cast<std::uint32_t>(desc.rows),
            static_cast<std::uint32_t>(desc.cols),
            codes_s.extra_bytes,
            rin_s.extra_bytes,
            0u,
            tmp_slice.extra_bytes / 4u,
            static_cast<std::uint32_t>(local),
            1u,
            0u,
        };
        const VkDescriptorBufferInfo bindings[4] = {
            {codes_s.buffer, codes_s.offset, codes_s.range},
            {rin_s.buffer, rin_s.offset, rin_s.range},
            dummy_exp,
            {tmp_slice.buffer, tmp_slice.offset, tmp_slice.range},
        };
        hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_dequant_row.pipeline, pipes.exl3_dequant_row.layout,
                                             pipes.exl3_dequant_row.dsl, bindings, &pc, sizeof(pc),
                                             static_cast<std::uint32_t>(desc.cols / 128),
                                             static_cast<std::uint32_t>(desc.rows / 16), 1u);
      }
    }

    if (total_rout_bytes <= slice_limit) {
      const auto rout_s = hal::vulkan_detail::resolve_buffer(args.rout, total_rout_bytes);
      const auto exp_s = hal::vulkan_detail::resolve_buffer(
          args.experts + sel_base, static_cast<std::size_t>(cur_n) * sizeof(std::int32_t));
      const Exl3DequantColPush pc{
          static_cast<std::uint32_t>(desc.num_experts),
          static_cast<std::uint32_t>(cur_n),
          static_cast<std::uint32_t>(desc.rows),
          static_cast<std::uint32_t>(desc.cols),
          out_mode,
          tmp_slice.extra_bytes / 4u,
          rout_s.extra_bytes,
          exp_s.extra_bytes / 4u,
          out_slice.extra_bytes / 4u,
          0u,
          0u,
          0u,
      };
      const VkDescriptorBufferInfo bindings[4] = {
          {tmp_slice.buffer, tmp_slice.offset, tmp_slice.range},
          {rout_s.buffer, rout_s.offset, rout_s.range},
          {exp_s.buffer, exp_s.offset, exp_s.range},
          {out_slice.buffer, out_slice.offset, out_slice.range},
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_dequant_col.pipeline, pipes.exl3_dequant_col.layout,
                                           pipes.exl3_dequant_col.dsl, bindings, &pc, sizeof(pc),
                                           static_cast<std::uint32_t>(desc.cols / 8),
                                           static_cast<std::uint32_t>(desc.rows / 128),
                                           static_cast<std::uint32_t>(cur_n));
    } else {
      load_host_experts();
      const VkDescriptorBufferInfo dummy_exp = hal::vulkan_detail::scratch_zero_buffer_info();
      for (int local = 0; local < cur_n; ++local) {
        const std::size_t e = static_cast<std::size_t>(host_experts[sel_base + local]);
        const auto rout_s = hal::vulkan_detail::resolve_buffer(
            static_cast<const std::uint8_t*>(args.rout) + e * exp_rout_stride, exp_rout_stride);
        const Exl3DequantColPush pc{
            1u,
            1u,
            static_cast<std::uint32_t>(desc.rows),
            static_cast<std::uint32_t>(desc.cols),
            out_mode,
            tmp_slice.extra_bytes / 4u,
            rout_s.extra_bytes,
            0u,
            out_slice.extra_bytes / 4u,
            static_cast<std::uint32_t>(local),
            1u,
            0u,
        };
        const VkDescriptorBufferInfo bindings[4] = {
            {tmp_slice.buffer, tmp_slice.offset, tmp_slice.range},
            {rout_s.buffer, rout_s.offset, rout_s.range},
            dummy_exp,
            {out_slice.buffer, out_slice.offset, out_slice.range},
        };
        hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_dequant_col.pipeline, pipes.exl3_dequant_col.layout,
                                             pipes.exl3_dequant_col.dsl, bindings, &pc, sizeof(pc),
                                             static_cast<std::uint32_t>(desc.cols / 8),
                                             static_cast<std::uint32_t>(desc.rows / 128), 1u);
      }
    }
  }

  hal::stream_synchronize(stream);
  return DispatchPath::Native;
}

OpResolution resolve_exl3_moe_up(const Exl3MoeUpDesc& desc, bool /*allow_fallback*/) {
  validate_exl3_moe_up_desc(desc);
  return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::Native,
                      "vulkan compute EXL3 2/3-bit fused moe_up + softcapped SwiGLU"};
}

DispatchPath run_exl3_moe_up(const Exl3MoeUpDesc& desc, const Exl3MoeUpArgs& args,
                             hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_exl3_moe_up(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (!args.x || !args.expert_idx || !args.codes || !args.rin || !args.rout || !args.out) {
    throw std::invalid_argument("exl3_moe_up: null buffer argument");
  }
  if (force_fallback) {
    if (!allow_fallback) throw std::invalid_argument("exl3_moe_up: portable fallback disabled");
    return run_exl3_moe_up_fallback(desc, args, stream);
  }

  VulkanPipelines& pipes = ensure_pipelines();
  const std::size_t slice_limit = hal::vulkan_detail::device_table().max_storage_buffer_range;
  const std::size_t io_sz = typed_elem_size(desc.io_dtype);
  const std::uint32_t io_mode = vulkan_dtype_mode(desc.io_dtype);
  const int nslots = desc.M * desc.top_k;

  const auto x_s = hal::vulkan_detail::resolve_buffer(
      args.x, static_cast<std::size_t>(desc.M) * desc.hidden_size * io_sz);
  const auto out_s = hal::vulkan_detail::resolve_buffer(
      args.out, static_cast<std::size_t>(nslots) * desc.inter_size * io_sz);

  const std::size_t exp_code_stride =
      static_cast<std::size_t>((2 * desc.inter_size) / 16) * (desc.hidden_size / 16) * (32 * desc.bits);
  const std::size_t exp_rin_stride = static_cast<std::size_t>(desc.hidden_size) * 2u;
  const std::size_t exp_rout_stride = static_cast<std::size_t>(2 * desc.inter_size) * 2u;
  const std::size_t total_code_bytes = static_cast<std::size_t>(desc.num_experts) * exp_code_stride;
  const bool sg_capable = (pipes.exl3_moe_up_sg.pipeline != VK_NULL_HANDLE);

  if (total_code_bytes <= slice_limit) {
    const auto idx_s = hal::vulkan_detail::resolve_buffer(args.expert_idx, static_cast<std::size_t>(nslots) * 4u);
    const auto codes_s = hal::vulkan_detail::resolve_buffer(args.codes, total_code_bytes);
    const auto rin_s = hal::vulkan_detail::resolve_buffer(args.rin, static_cast<std::size_t>(desc.num_experts) * exp_rin_stride);
    const auto rout_s = hal::vulkan_detail::resolve_buffer(args.rout, static_cast<std::size_t>(desc.num_experts) * exp_rout_stride);
    if (sg_capable && (codes_s.extra_bytes & 3u) == 0u) {
      const std::size_t xhat_bytes = static_cast<std::size_t>(nslots) * desc.hidden_size * sizeof(float);
      const auto xhat_s = hal::vulkan_detail::scratch_workspace(stream, xhat_bytes);
      const Exl3MoePreFwhtPush pre_pc{
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(desc.top_k),
          static_cast<std::uint32_t>(desc.hidden_size),
          static_cast<std::uint32_t>(desc.num_experts),
          io_mode,
          0u,
          x_s.extra_bytes,
          idx_s.extra_bytes / 4u,
          rin_s.extra_bytes,
          xhat_s.extra_bytes / 4u,
          0u,
          0u,
          0u,
      };
      const VkDescriptorBufferInfo pre_bindings[4] = {
          {x_s.buffer, x_s.offset, x_s.range},
          {idx_s.buffer, idx_s.offset, idx_s.range},
          {rin_s.buffer, rin_s.offset, rin_s.range},
          {xhat_s.buffer, xhat_s.offset, xhat_s.range},
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_pre_fwht.pipeline, pipes.exl3_moe_pre_fwht.layout,
                                           pipes.exl3_moe_pre_fwht.dsl, pre_bindings, &pre_pc, sizeof(pre_pc),
                                           static_cast<std::uint32_t>(desc.hidden_size / 128),
                                           static_cast<std::uint32_t>(nslots), 1u, /*barrier_before=*/true);

      const Exl3MoeUpSgPush sg_pc{
          static_cast<std::uint32_t>(desc.bits),
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(desc.top_k),
          static_cast<std::uint32_t>(desc.hidden_size),
          static_cast<std::uint32_t>(desc.inter_size),
          static_cast<std::uint32_t>(desc.num_experts),
          io_mode,
          desc.gate_softcap,
          desc.up_softcap,
          xhat_s.extra_bytes / 4u,
          idx_s.extra_bytes / 4u,
          codes_s.extra_bytes,
          rout_s.extra_bytes,
          out_s.extra_bytes,
          0u,
          0u,
          0u,
      };
      const VkDescriptorBufferInfo sg_bindings[5] = {
          {xhat_s.buffer, xhat_s.offset, xhat_s.range},
          {idx_s.buffer, idx_s.offset, idx_s.range},
          {codes_s.buffer, codes_s.offset, codes_s.range},
          {rout_s.buffer, rout_s.offset, rout_s.range},
          {out_s.buffer, out_s.offset, out_s.range},
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_up_sg.pipeline, pipes.exl3_moe_up_sg.layout,
                                           pipes.exl3_moe_up_sg.dsl, sg_bindings, &sg_pc, sizeof(sg_pc),
                                           static_cast<std::uint32_t>(desc.inter_size / 128),
                                           static_cast<std::uint32_t>(nslots), 1u, /*barrier_before=*/true);
      return DispatchPath::Native;
    }
    const Exl3MoeUpPush pc{
        static_cast<std::uint32_t>(desc.bits),
        static_cast<std::uint32_t>(desc.M),
        static_cast<std::uint32_t>(desc.top_k),
        static_cast<std::uint32_t>(desc.hidden_size),
        static_cast<std::uint32_t>(desc.inter_size),
        static_cast<std::uint32_t>(desc.num_experts),
        io_mode,
        desc.gate_softcap,
        desc.up_softcap,
        x_s.extra_bytes,
        idx_s.extra_bytes / 4u,
        codes_s.extra_bytes,
        rin_s.extra_bytes,
        rout_s.extra_bytes,
        out_s.extra_bytes,
        0u,
        0u,
        0u,
    };
    const VkDescriptorBufferInfo bindings[6] = {
        {x_s.buffer, x_s.offset, x_s.range},
        {idx_s.buffer, idx_s.offset, idx_s.range},
        {codes_s.buffer, codes_s.offset, codes_s.range},
        {rin_s.buffer, rin_s.offset, rin_s.range},
        {rout_s.buffer, rout_s.offset, rout_s.range},
        {out_s.buffer, out_s.offset, out_s.range},
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_up.pipeline, pipes.exl3_moe_up.layout,
                                         pipes.exl3_moe_up.dsl, bindings, &pc, sizeof(pc),
                                         static_cast<std::uint32_t>(desc.inter_size / 128),
                                         static_cast<std::uint32_t>(nslots), 1u);
  } else {
    std::vector<std::int32_t> host_idx(static_cast<std::size_t>(nslots));
    hal::memcpy_d2h_async(host_idx.data(), args.expert_idx, host_idx.size() * sizeof(std::int32_t), stream);
    hal::stream_synchronize(stream);
    std::vector<Exl3ExpertSlice> slots(static_cast<std::size_t>(nslots));
    for (int slot = 0; slot < nslots; ++slot) {
      const std::int32_t e_i32 = host_idx[slot];
      if (e_i32 < 0 || e_i32 >= desc.num_experts) {
        throw std::out_of_range("exl3_moe_up: expert index out of range");
      }
      const std::size_t e = static_cast<std::size_t>(e_i32);
      slots[slot] = Exl3ExpertSlice{
          static_cast<const std::uint8_t*>(args.codes) + e * exp_code_stride,
          static_cast<const std::uint8_t*>(args.rin) + e * exp_rin_stride,
          static_cast<const std::uint8_t*>(args.rout) + e * exp_rout_stride};
    }
    return run_exl3_moe_up_direct(desc, args.x, slots, args.out, stream);
  }
  return DispatchPath::Native;
}

DispatchPath run_exl3_moe_up_direct(const Exl3MoeUpDesc& desc,
                                    const void* x,
                                    std::span<const Exl3ExpertSlice> slot_experts,
                                    void* out,
                                    hal::StreamHandle stream) {
  validate_exl3_moe_up_desc(desc);
  const int nslots = desc.M * desc.top_k;
  if (!x || !out || static_cast<int>(slot_experts.size()) != nslots) {
    throw std::invalid_argument("exl3_moe_up_direct: invalid arguments");
  }
  VulkanPipelines& pipes = ensure_pipelines();
  const std::size_t io_sz = typed_elem_size(desc.io_dtype);
  const std::uint32_t io_mode = vulkan_dtype_mode(desc.io_dtype);
  const auto x_s = hal::vulkan_detail::resolve_buffer(
      x, static_cast<std::size_t>(desc.M) * desc.hidden_size * io_sz);
  const auto out_s = hal::vulkan_detail::resolve_buffer(
      out, static_cast<std::size_t>(nslots) * desc.inter_size * io_sz);
  const std::size_t exp_code_stride =
      static_cast<std::size_t>((2 * desc.inter_size) / 16) * (desc.hidden_size / 16) * (32 * desc.bits);
  const std::size_t exp_rin_stride = static_cast<std::size_t>(desc.hidden_size) * 2u;
  const std::size_t exp_rout_stride = static_cast<std::size_t>(2 * desc.inter_size) * 2u;
  const VkDescriptorBufferInfo dummy_idx = hal::vulkan_detail::scratch_zero_buffer_info();

  struct ResolvedSlot {
    hal::vulkan_detail::VulkanBufferSlice codes;
    hal::vulkan_detail::VulkanBufferSlice rin;
    hal::vulkan_detail::VulkanBufferSlice rout;
  };
  std::vector<ResolvedSlot> rslots(static_cast<std::size_t>(nslots));
  bool all_aligned4 = true;
  for (int slot = 0; slot < nslots; ++slot) {
    const Exl3ExpertSlice& sl = slot_experts[slot];
    if (!sl.codes || !sl.rin || !sl.rout) {
      throw std::invalid_argument("exl3_moe_up_direct: null expert slice pointer");
    }
    rslots[slot].codes = hal::vulkan_detail::resolve_buffer(sl.codes, exp_code_stride);
    rslots[slot].rin = hal::vulkan_detail::resolve_buffer(sl.rin, exp_rin_stride);
    rslots[slot].rout = hal::vulkan_detail::resolve_buffer(sl.rout, exp_rout_stride);
    if ((rslots[slot].codes.extra_bytes & 3u) != 0u) all_aligned4 = false;
  }

  if (pipes.exl3_moe_up_d8.pipeline != VK_NULL_HANDLE &&
      pipes.exl3_moe_pre_fwht_d8.pipeline != VK_NULL_HANDLE && all_aligned4) {
    const auto& dt = hal::vulkan_detail::device_table();
    const std::size_t align = dt.min_storage_buffer_offset_alignment;
    const std::size_t max_range = dt.max_storage_buffer_range;
    bool all_combined = true;
    struct CombinedSlot {
      VkDescriptorBufferInfo info{};
      std::uint32_t codes_word_off = 0u;
      std::uint32_t rin_byte_off = 0u;
      std::uint32_t rout_byte_off = 0u;
    };
    std::vector<CombinedSlot> cslots(static_cast<std::size_t>(nslots));
    for (int slot = 0; slot < nslots; ++slot) {
      const auto& cs = rslots[slot].codes;
      const auto& ris = rslots[slot].rin;
      const auto& ros = rslots[slot].rout;
      if (cs.buffer != ris.buffer || cs.buffer != ros.buffer) {
        all_combined = false;
        break;
      }
      const std::size_t c_raw = static_cast<std::size_t>(cs.offset) + cs.extra_bytes;
      const std::size_t ri_raw = static_cast<std::size_t>(ris.offset) + ris.extra_bytes;
      const std::size_t ro_raw = static_cast<std::size_t>(ros.offset) + ros.extra_bytes;
      const std::size_t min_raw = std::min({c_raw, ri_raw, ro_raw});
      const std::size_t max_end =
          std::max({c_raw + exp_code_stride, ri_raw + exp_rin_stride, ro_raw + exp_rout_stride});
      const std::size_t aligned_off = min_raw & ~(align - 1u);
      const std::size_t span_bytes = max_end - aligned_off;
      if (span_bytes > max_range || ((c_raw - aligned_off) & 3u) != 0u) {
        all_combined = false;
        break;
      }
      cslots[slot].info = VkDescriptorBufferInfo{
          cs.buffer, static_cast<VkDeviceSize>(aligned_off), static_cast<VkDeviceSize>(span_bytes)};
      cslots[slot].codes_word_off = static_cast<std::uint32_t>((c_raw - aligned_off) / 4u);
      cslots[slot].rin_byte_off = static_cast<std::uint32_t>(ri_raw - aligned_off);
      cslots[slot].rout_byte_off = static_cast<std::uint32_t>(ro_raw - aligned_off);
    }
    if (all_combined) {
      const std::size_t xhat_bytes = static_cast<std::size_t>(nslots) * desc.hidden_size * sizeof(float);
      const auto xhat_s = hal::vulkan_detail::scratch_workspace(stream, xhat_bytes);
      for (int base_slot = 0; base_slot < nslots; base_slot += 8) {
        const int batch_k = std::min(8, nslots - base_slot);
        Exl3MoePreFwhtD8Push pre_pc{};
        pre_pc.M = static_cast<std::uint32_t>(desc.M);
        pre_pc.top_k = static_cast<std::uint32_t>(desc.top_k);
        pre_pc.cols = static_cast<std::uint32_t>(desc.hidden_size);
        pre_pc.io_mode = io_mode;
        pre_pc.x_per_slot = 0u;
        pre_pc.x_byte_off = x_s.extra_bytes;
        pre_pc.out_word_off = xhat_s.extra_bytes / 4u;
        pre_pc.base_slot = static_cast<std::uint32_t>(base_slot);
        pre_pc.batch_k = static_cast<std::uint32_t>(batch_k);
        VkDescriptorBufferInfo pre_bindings[10];
        pre_bindings[0] = {x_s.buffer, x_s.offset, x_s.range};
        pre_bindings[1] = {xhat_s.buffer, xhat_s.offset, xhat_s.range};
        for (int ls = 0; ls < 8; ++ls) {
          if (ls < batch_k) {
            pre_bindings[2 + ls] = cslots[base_slot + ls].info;
            pre_pc.rin_byte_off[ls] = cslots[base_slot + ls].rin_byte_off;
          } else {
            pre_bindings[2 + ls] = dummy_idx;
            pre_pc.rin_byte_off[ls] = 0u;
          }
        }
        hal::vulkan_detail::dispatch_compute(
            stream, pipes.exl3_moe_pre_fwht_d8.pipeline, pipes.exl3_moe_pre_fwht_d8.layout,
            pipes.exl3_moe_pre_fwht_d8.dsl, pre_bindings, &pre_pc, sizeof(pre_pc),
            static_cast<std::uint32_t>(desc.hidden_size / 128), static_cast<std::uint32_t>(batch_k), 1u,
            /*barrier_before=*/(base_slot == 0));
      }
      if (desc.M >= 2 && nslots <= 64 && pipes.exl3_moe_up_u4.pipeline != VK_NULL_HANDLE) {
        struct UniqueGroup {
          int first_slot = 0;
          int cnt = 0;
          std::uint32_t slots[4] = {0, 0, 0, 0};
        };
        std::vector<UniqueGroup> groups;
        groups.reserve(static_cast<std::size_t>(nslots));
        for (int s = 0; s < nslots; ++s) {
          const auto& cs = cslots[s];
          int placed = -1;
          for (int g = 0; g < static_cast<int>(groups.size()); ++g) {
            const auto& gs = cslots[groups[g].first_slot];
            if (groups[g].cnt < 2 && gs.info.buffer == cs.info.buffer &&
                gs.info.offset == cs.info.offset && gs.codes_word_off == cs.codes_word_off) {
              placed = g;
              break;
            }
          }
          if (placed >= 0) {
            groups[placed].slots[groups[placed].cnt++] = static_cast<std::uint32_t>(s);
          } else {
            UniqueGroup ug;
            ug.first_slot = s;
            ug.cnt = 1;
            ug.slots[0] = static_cast<std::uint32_t>(s);
            groups.push_back(ug);
          }
        }
        // Schedule highest-reuse groups first for better load balance.
        std::stable_sort(groups.begin(), groups.end(),
                         [](const UniqueGroup& a, const UniqueGroup& b) { return a.cnt > b.cnt; });
        const int ng = static_cast<int>(groups.size());
        for (int bg = 0; bg < ng; bg += 8) {
          const int batch_k = std::min(8, ng - bg);
          Exl3MoeUpU4Push up_pc{};
          up_pc.flags = static_cast<std::uint32_t>(desc.bits) | (io_mode << 4u) |
                        (static_cast<std::uint32_t>(batch_k) << 8u);
          up_pc.hidden_size = static_cast<std::uint32_t>(desc.hidden_size);
          up_pc.inter_size = static_cast<std::uint32_t>(desc.inter_size);
          up_pc.gate_softcap = desc.gate_softcap;
          up_pc.up_softcap = desc.up_softcap;
          up_pc.xhat_word_off = xhat_s.extra_bytes / 4u;
          up_pc.out_byte_off = out_s.extra_bytes;
          VkDescriptorBufferInfo up_bindings[10];
          up_bindings[0] = {xhat_s.buffer, xhat_s.offset, xhat_s.range};
          up_bindings[1] = {out_s.buffer, out_s.offset, out_s.range};
          for (int ls = 0; ls < 8; ++ls) {
            if (ls < batch_k) {
              const auto& ug = groups[bg + ls];
              const auto& cs = cslots[ug.first_slot];
              up_bindings[2 + ls] = cs.info;
              up_pc.codes_word_off[ls] = cs.codes_word_off;
              up_pc.rout_byte_off[ls] = cs.rout_byte_off;
              const std::uint32_t s0 = ug.slots[0];
              const std::uint32_t s1 = (ug.cnt > 1) ? ug.slots[1] : s0;
              const std::uint32_t s2 = (ug.cnt > 2) ? ug.slots[2] : s0;
              const std::uint32_t s3 = (ug.cnt > 3) ? ug.slots[3] : s0;
              up_pc.slot_pack[ls] = (s0 & 63u) | ((s1 & 63u) << 6u) | ((s2 & 63u) << 12u) |
                                    ((s3 & 63u) << 18u) | (static_cast<std::uint32_t>(ug.cnt) << 24u);
            } else {
              up_bindings[2 + ls] = dummy_idx;
              up_pc.codes_word_off[ls] = 0u;
              up_pc.rout_byte_off[ls] = 0u;
              up_pc.slot_pack[ls] = 0u;
            }
          }
          hal::vulkan_detail::dispatch_compute(
              stream, pipes.exl3_moe_up_u4.pipeline, pipes.exl3_moe_up_u4.layout,
              pipes.exl3_moe_up_u4.dsl, up_bindings, &up_pc, sizeof(up_pc),
              static_cast<std::uint32_t>(desc.inter_size / 128), static_cast<std::uint32_t>(batch_k), 1u,
              /*barrier_before=*/(bg == 0));
        }
        return DispatchPath::Native;
      }
      for (int base_slot = 0; base_slot < nslots; base_slot += 8) {
        const int batch_k = std::min(8, nslots - base_slot);
        Exl3MoeUpD8Push up_pc{};
        up_pc.bits = static_cast<std::uint32_t>(desc.bits);
        up_pc.M = static_cast<std::uint32_t>(desc.M);
        up_pc.top_k = static_cast<std::uint32_t>(desc.top_k);
        up_pc.hidden_size = static_cast<std::uint32_t>(desc.hidden_size);
        up_pc.inter_size = static_cast<std::uint32_t>(desc.inter_size);
        up_pc.io_mode = io_mode;
        up_pc.gate_softcap = desc.gate_softcap;
        up_pc.up_softcap = desc.up_softcap;
        up_pc.xhat_word_off = xhat_s.extra_bytes / 4u;
        up_pc.out_byte_off = out_s.extra_bytes;
        up_pc.base_slot = static_cast<std::uint32_t>(base_slot);
        up_pc.batch_k = static_cast<std::uint32_t>(batch_k);
        VkDescriptorBufferInfo up_bindings[10];
        up_bindings[0] = {xhat_s.buffer, xhat_s.offset, xhat_s.range};
        up_bindings[1] = {out_s.buffer, out_s.offset, out_s.range};
        for (int ls = 0; ls < 8; ++ls) {
          if (ls < batch_k) {
            up_bindings[2 + ls] = cslots[base_slot + ls].info;
            up_pc.codes_word_off[ls] = cslots[base_slot + ls].codes_word_off;
            up_pc.rout_byte_off[ls] = cslots[base_slot + ls].rout_byte_off;
          } else {
            up_bindings[2 + ls] = dummy_idx;
            up_pc.codes_word_off[ls] = 0u;
            up_pc.rout_byte_off[ls] = 0u;
          }
        }
        hal::vulkan_detail::dispatch_compute(
            stream, pipes.exl3_moe_up_d8.pipeline, pipes.exl3_moe_up_d8.layout,
            pipes.exl3_moe_up_d8.dsl, up_bindings, &up_pc, sizeof(up_pc),
            static_cast<std::uint32_t>(desc.inter_size / 128), static_cast<std::uint32_t>(batch_k), 1u,
            /*barrier_before=*/(base_slot == 0));
      }
      return DispatchPath::Native;
    }
  }

  if (pipes.exl3_moe_up_sg.pipeline != VK_NULL_HANDLE && all_aligned4) {
    const std::size_t xhat_bytes = static_cast<std::size_t>(nslots) * desc.hidden_size * sizeof(float);
    const auto xhat_s = hal::vulkan_detail::scratch_workspace(stream, xhat_bytes);
    for (int slot = 0; slot < nslots; ++slot) {
      const Exl3MoePreFwhtPush pre_pc{
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(desc.top_k),
          static_cast<std::uint32_t>(desc.hidden_size),
          1u,
          io_mode,
          0u,
          x_s.extra_bytes,
          0u,
          rslots[slot].rin.extra_bytes,
          xhat_s.extra_bytes / 4u,
          1u,
          static_cast<std::uint32_t>(slot),
          0u,
      };
      const VkDescriptorBufferInfo pre_bindings[4] = {
          {x_s.buffer, x_s.offset, x_s.range},
          dummy_idx,
          {rslots[slot].rin.buffer, rslots[slot].rin.offset, rslots[slot].rin.range},
          {xhat_s.buffer, xhat_s.offset, xhat_s.range},
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_pre_fwht.pipeline, pipes.exl3_moe_pre_fwht.layout,
                                           pipes.exl3_moe_pre_fwht.dsl, pre_bindings, &pre_pc, sizeof(pre_pc),
                                           static_cast<std::uint32_t>(desc.hidden_size / 128), 1u, 1u,
                                           /*barrier_before=*/(slot == 0));
    }
    for (int slot = 0; slot < nslots; ++slot) {
      const Exl3MoeUpSgPush sg_pc{
          static_cast<std::uint32_t>(desc.bits),
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(desc.top_k),
          static_cast<std::uint32_t>(desc.hidden_size),
          static_cast<std::uint32_t>(desc.inter_size),
          1u,
          io_mode,
          desc.gate_softcap,
          desc.up_softcap,
          xhat_s.extra_bytes / 4u,
          0u,
          rslots[slot].codes.extra_bytes,
          rslots[slot].rout.extra_bytes,
          out_s.extra_bytes,
          1u,
          static_cast<std::uint32_t>(slot),
          0u,
      };
      const VkDescriptorBufferInfo sg_bindings[5] = {
          {xhat_s.buffer, xhat_s.offset, xhat_s.range},
          dummy_idx,
          {rslots[slot].codes.buffer, rslots[slot].codes.offset, rslots[slot].codes.range},
          {rslots[slot].rout.buffer, rslots[slot].rout.offset, rslots[slot].rout.range},
          {out_s.buffer, out_s.offset, out_s.range},
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_up_sg.pipeline, pipes.exl3_moe_up_sg.layout,
                                           pipes.exl3_moe_up_sg.dsl, sg_bindings, &sg_pc, sizeof(sg_pc),
                                           static_cast<std::uint32_t>(desc.inter_size / 128), 1u, 1u,
                                           /*barrier_before=*/(slot == 0));
    }
    return DispatchPath::Native;
  }

  for (int slot = 0; slot < nslots; ++slot) {
    const Exl3MoeUpPush pc{
        static_cast<std::uint32_t>(desc.bits),
        static_cast<std::uint32_t>(desc.M),
        static_cast<std::uint32_t>(desc.top_k),
        static_cast<std::uint32_t>(desc.hidden_size),
        static_cast<std::uint32_t>(desc.inter_size),
        1u,
        io_mode,
        desc.gate_softcap,
        desc.up_softcap,
        x_s.extra_bytes,
        0u,
        rslots[slot].codes.extra_bytes,
        rslots[slot].rin.extra_bytes,
        rslots[slot].rout.extra_bytes,
        out_s.extra_bytes,
        1u,
        static_cast<std::uint32_t>(slot),
        0u,
    };
    const VkDescriptorBufferInfo bindings[6] = {
        {x_s.buffer, x_s.offset, x_s.range},
        dummy_idx,
        {rslots[slot].codes.buffer, rslots[slot].codes.offset, rslots[slot].codes.range},
        {rslots[slot].rin.buffer, rslots[slot].rin.offset, rslots[slot].rin.range},
        {rslots[slot].rout.buffer, rslots[slot].rout.offset, rslots[slot].rout.range},
        {out_s.buffer, out_s.offset, out_s.range},
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_up.pipeline, pipes.exl3_moe_up.layout,
                                         pipes.exl3_moe_up.dsl, bindings, &pc, sizeof(pc),
                                         static_cast<std::uint32_t>(desc.inter_size / 128), 1u, 1u,
                                         /*barrier_before=*/(slot == 0));
  }
  return DispatchPath::Native;
}

OpResolution resolve_exl3_moe_down(const Exl3MoeDownDesc& desc, bool /*allow_fallback*/) {
  validate_exl3_moe_down_desc(desc);
  return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::Native,
                      "vulkan compute EXL3 2/3-bit moe_down + weighted reduce + short_conv"};
}

DispatchPath run_exl3_moe_down(const Exl3MoeDownDesc& desc, const Exl3MoeDownArgs& args,
                               hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_exl3_moe_down(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (!args.act || !args.expert_idx || !args.router_weights || !args.codes || !args.rin || !args.rout || !args.out) {
    throw std::invalid_argument("exl3_moe_down: null buffer argument");
  }
  if (desc.apply_short_conv && (!args.conv_w || !args.conv_state)) {
    throw std::invalid_argument("exl3_moe_down: apply_short_conv requires conv_w and conv_state");
  }
  if (force_fallback) {
    if (!allow_fallback) throw std::invalid_argument("exl3_moe_down: portable fallback disabled");
    return run_exl3_moe_down_fallback(desc, args, stream);
  }

  VulkanPipelines& pipes = ensure_pipelines();
  const std::size_t slice_limit = hal::vulkan_detail::device_table().max_storage_buffer_range;
  const std::size_t act_sz = typed_elem_size(desc.act_dtype);
  const std::uint32_t act_mode = vulkan_dtype_mode(desc.act_dtype);
  const int nslots = desc.M * desc.top_k;

  const std::size_t ws_bytes = static_cast<std::size_t>(nslots) * desc.hidden_size * sizeof(float);
  const std::size_t align = std::max<std::size_t>(hal::vulkan_detail::device_table().min_storage_buffer_offset_alignment, 256u);
  const std::size_t ws_aligned = (ws_bytes + align - 1u) & ~(align - 1u);
  const std::size_t ahat_bytes = static_cast<std::size_t>(nslots) * desc.inter_size * sizeof(float);
  const bool sg_capable = (pipes.exl3_moe_down_sg.pipeline != VK_NULL_HANDLE);
  const auto ws_s = hal::vulkan_detail::scratch_workspace(stream, sg_capable ? (ws_aligned + ahat_bytes) : ws_bytes);
  const auto act_s = hal::vulkan_detail::resolve_buffer(
      args.act, static_cast<std::size_t>(nslots) * desc.inter_size * act_sz);

  const std::size_t exp_code_stride =
      static_cast<std::size_t>(desc.hidden_size / 16) * (desc.inter_size / 16) * (32 * desc.bits);
  const std::size_t exp_rin_stride = static_cast<std::size_t>(desc.inter_size) * 2u;
  const std::size_t exp_rout_stride = static_cast<std::size_t>(desc.hidden_size) * 2u;
  const std::size_t total_code_bytes = static_cast<std::size_t>(desc.num_experts) * exp_code_stride;

  if (total_code_bytes <= slice_limit) {
    const auto idx_s = hal::vulkan_detail::resolve_buffer(args.expert_idx, static_cast<std::size_t>(nslots) * 4u);
    const auto codes_s = hal::vulkan_detail::resolve_buffer(args.codes, total_code_bytes);
    const auto rin_s = hal::vulkan_detail::resolve_buffer(args.rin, static_cast<std::size_t>(desc.num_experts) * exp_rin_stride);
    const auto rout_s = hal::vulkan_detail::resolve_buffer(args.rout, static_cast<std::size_t>(desc.num_experts) * exp_rout_stride);
    if (sg_capable && (codes_s.extra_bytes & 3u) == 0u) {
      const VkDescriptorBufferInfo ws_info{ws_s.buffer, ws_s.offset, static_cast<VkDeviceSize>(ws_bytes)};
      const VkDescriptorBufferInfo ahat_info{ws_s.buffer, ws_s.offset + static_cast<VkDeviceSize>(ws_aligned),
                                             static_cast<VkDeviceSize>(ahat_bytes)};
      const Exl3MoePreFwhtPush pre_pc{
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(desc.top_k),
          static_cast<std::uint32_t>(desc.inter_size),
          static_cast<std::uint32_t>(desc.num_experts),
          act_mode,
          1u,
          act_s.extra_bytes,
          idx_s.extra_bytes / 4u,
          rin_s.extra_bytes,
          0u,
          0u,
          0u,
          0u,
      };
      const VkDescriptorBufferInfo pre_bindings[4] = {
          {act_s.buffer, act_s.offset, act_s.range},
          {idx_s.buffer, idx_s.offset, idx_s.range},
          {rin_s.buffer, rin_s.offset, rin_s.range},
          ahat_info,
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_pre_fwht.pipeline, pipes.exl3_moe_pre_fwht.layout,
                                           pipes.exl3_moe_pre_fwht.dsl, pre_bindings, &pre_pc, sizeof(pre_pc),
                                           static_cast<std::uint32_t>(desc.inter_size / 128),
                                           static_cast<std::uint32_t>(nslots), 1u, /*barrier_before=*/true);

      const Exl3MoeDownSgPush sg_pc{
          static_cast<std::uint32_t>(desc.bits),
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(desc.top_k),
          static_cast<std::uint32_t>(desc.hidden_size),
          static_cast<std::uint32_t>(desc.inter_size),
          static_cast<std::uint32_t>(desc.num_experts),
          act_mode,
          0u,
          idx_s.extra_bytes / 4u,
          codes_s.extra_bytes,
          rout_s.extra_bytes,
          0u,
          0u,
          0u,
          0u,
      };
      const VkDescriptorBufferInfo sg_bindings[5] = {
          ahat_info,
          {idx_s.buffer, idx_s.offset, idx_s.range},
          {codes_s.buffer, codes_s.offset, codes_s.range},
          {rout_s.buffer, rout_s.offset, rout_s.range},
          ws_info,
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_down_sg.pipeline, pipes.exl3_moe_down_sg.layout,
                                           pipes.exl3_moe_down_sg.dsl, sg_bindings, &sg_pc, sizeof(sg_pc),
                                           static_cast<std::uint32_t>(desc.hidden_size / 128),
                                           static_cast<std::uint32_t>(nslots), 1u, /*barrier_before=*/true);
    } else {
      const Exl3MoeDownPush pc{
          static_cast<std::uint32_t>(desc.bits),
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(desc.top_k),
          static_cast<std::uint32_t>(desc.hidden_size),
          static_cast<std::uint32_t>(desc.inter_size),
          static_cast<std::uint32_t>(desc.num_experts),
          act_mode,
          act_s.extra_bytes,
          idx_s.extra_bytes / 4u,
          codes_s.extra_bytes,
          rin_s.extra_bytes,
          rout_s.extra_bytes,
          ws_s.extra_bytes / 4u,
          0u,
          0u,
          0u,
      };
      const VkDescriptorBufferInfo bindings[6] = {
          {act_s.buffer, act_s.offset, act_s.range},
          {idx_s.buffer, idx_s.offset, idx_s.range},
          {codes_s.buffer, codes_s.offset, codes_s.range},
          {rin_s.buffer, rin_s.offset, rin_s.range},
          {rout_s.buffer, rout_s.offset, rout_s.range},
          {ws_s.buffer, ws_s.offset, ws_s.range},
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_down.pipeline, pipes.exl3_moe_down.layout,
                                           pipes.exl3_moe_down.dsl, bindings, &pc, sizeof(pc),
                                           static_cast<std::uint32_t>(desc.hidden_size / 128),
                                           static_cast<std::uint32_t>(nslots), 1u);
    }
  } else {
    std::vector<std::int32_t> host_idx(static_cast<std::size_t>(nslots));
    hal::memcpy_d2h_async(host_idx.data(), args.expert_idx, host_idx.size() * sizeof(std::int32_t), stream);
    hal::stream_synchronize(stream);
    std::vector<Exl3ExpertSlice> slots(static_cast<std::size_t>(nslots));
    for (int slot = 0; slot < nslots; ++slot) {
      const std::int32_t e_i32 = host_idx[slot];
      if (e_i32 < 0 || e_i32 >= desc.num_experts) {
        throw std::out_of_range("exl3_moe_down: expert index out of range");
      }
      const std::size_t e = static_cast<std::size_t>(e_i32);
      slots[slot] = Exl3ExpertSlice{
          static_cast<const std::uint8_t*>(args.codes) + e * exp_code_stride,
          static_cast<const std::uint8_t*>(args.rin) + e * exp_rin_stride,
          static_cast<const std::uint8_t*>(args.rout) + e * exp_rout_stride};
    }
    return run_exl3_moe_down_direct(desc, args.act, args.router_weights, slots, args.conv_w, args.conv_state,
                                    args.out, args.hist_out, stream);
  }

  const auto wts_s = hal::vulkan_detail::resolve_buffer(args.router_weights, static_cast<std::size_t>(nslots) * 4u);
  const auto out_s = hal::vulkan_detail::resolve_buffer(
      args.out, static_cast<std::size_t>(desc.M) * desc.hidden_size * sizeof(float));

  VkDescriptorBufferInfo cw_info = hal::vulkan_detail::scratch_zero_buffer_info();
  VkDescriptorBufferInfo cs_info = hal::vulkan_detail::scratch_zero_buffer_info();
  VkDescriptorBufferInfo hist_info = hal::vulkan_detail::scratch_zero_buffer_info();
  std::uint32_t cw_off = 0u, cs_off = 0u, hist_off = 0u;
  if (desc.apply_short_conv) {
    const auto cw_s = hal::vulkan_detail::resolve_buffer(args.conv_w, static_cast<std::size_t>(desc.hidden_size) * 16u);
    const auto cs_s = hal::vulkan_detail::resolve_buffer(args.conv_state, static_cast<std::size_t>(3) * desc.hidden_size * 4u);
    cw_info = VkDescriptorBufferInfo{cw_s.buffer, cw_s.offset, cw_s.range};
    cs_info = VkDescriptorBufferInfo{cs_s.buffer, cs_s.offset, cs_s.range};
    cw_off = cw_s.extra_bytes / 4u;
    cs_off = cs_s.extra_bytes / 4u;
  }
  if (args.hist_out != nullptr) {
    const auto hist_s = hal::vulkan_detail::resolve_buffer(
        args.hist_out, static_cast<std::size_t>(desc.M) * desc.hidden_size * sizeof(float));
    hist_info = VkDescriptorBufferInfo{hist_s.buffer, hist_s.offset, hist_s.range};
    hist_off = hist_s.extra_bytes / 4u;
  }

  const Exl3MoeDownReducePush red_pc{
      static_cast<std::uint32_t>(desc.M),
      static_cast<std::uint32_t>(desc.top_k),
      static_cast<std::uint32_t>(desc.hidden_size),
      desc.apply_short_conv ? 1u : 0u,
      args.hist_out != nullptr ? 1u : 0u,
      ws_s.extra_bytes / 4u,
      wts_s.extra_bytes / 4u,
      cw_off,
      cs_off,
      out_s.extra_bytes / 4u,
      hist_off,
  };
  const VkDescriptorBufferInfo red_bindings[6] = {
      {ws_s.buffer, ws_s.offset, static_cast<VkDeviceSize>(ws_bytes)},
      {wts_s.buffer, wts_s.offset, wts_s.range},
      cw_info,
      cs_info,
      {out_s.buffer, out_s.offset, out_s.range},
      hist_info,
  };
  hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_down_reduce.pipeline, pipes.exl3_moe_down_reduce.layout,
                                       pipes.exl3_moe_down_reduce.dsl, red_bindings, &red_pc, sizeof(red_pc),
                                       static_cast<std::uint32_t>((desc.hidden_size + 63) / 64), 1u, 1u);

  return DispatchPath::Native;
}

DispatchPath run_exl3_moe_down_direct(const Exl3MoeDownDesc& desc,
                                      const void* act,
                                      const float* router_weights,
                                      std::span<const Exl3ExpertSlice> slot_experts,
                                      const float* conv_w,
                                      float* conv_state,
                                      float* out,
                                      float* hist_out,
                                      hal::StreamHandle stream) {
  validate_exl3_moe_down_desc(desc);
  const int nslots = desc.M * desc.top_k;
  if (!act || !router_weights || !out || static_cast<int>(slot_experts.size()) != nslots) {
    throw std::invalid_argument("exl3_moe_down_direct: invalid arguments");
  }
  if (desc.apply_short_conv && (!conv_w || !conv_state)) {
    throw std::invalid_argument("exl3_moe_down_direct: apply_short_conv requires conv_w and conv_state");
  }
  VulkanPipelines& pipes = ensure_pipelines();
  const std::size_t act_sz = typed_elem_size(desc.act_dtype);
  const std::uint32_t act_mode = vulkan_dtype_mode(desc.act_dtype);
  const std::size_t ws_bytes = static_cast<std::size_t>(nslots) * desc.hidden_size * sizeof(float);
  const std::size_t align = std::max<std::size_t>(hal::vulkan_detail::device_table().min_storage_buffer_offset_alignment, 256u);
  const std::size_t ws_aligned = (ws_bytes + align - 1u) & ~(align - 1u);
  const std::size_t ahat_bytes = static_cast<std::size_t>(nslots) * desc.inter_size * sizeof(float);
  const bool sg_capable = (pipes.exl3_moe_down_sg.pipeline != VK_NULL_HANDLE);
  const auto ws_s = hal::vulkan_detail::scratch_workspace(stream, sg_capable ? (ws_aligned + ahat_bytes) : ws_bytes);
  const auto act_s = hal::vulkan_detail::resolve_buffer(
      act, static_cast<std::size_t>(nslots) * desc.inter_size * act_sz);
  const std::size_t exp_code_stride =
      static_cast<std::size_t>(desc.hidden_size / 16) * (desc.inter_size / 16) * (32 * desc.bits);
  const std::size_t exp_rin_stride = static_cast<std::size_t>(desc.inter_size) * 2u;
  const std::size_t exp_rout_stride = static_cast<std::size_t>(desc.hidden_size) * 2u;
  const VkDescriptorBufferInfo dummy_idx = hal::vulkan_detail::scratch_zero_buffer_info();

  struct ResolvedSlot {
    hal::vulkan_detail::VulkanBufferSlice codes;
    hal::vulkan_detail::VulkanBufferSlice rin;
    hal::vulkan_detail::VulkanBufferSlice rout;
  };
  std::vector<ResolvedSlot> rslots(static_cast<std::size_t>(nslots));
  bool all_aligned4 = true;
  for (int slot = 0; slot < nslots; ++slot) {
    const Exl3ExpertSlice& sl = slot_experts[slot];
    if (!sl.codes || !sl.rin || !sl.rout) {
      throw std::invalid_argument("exl3_moe_down_direct: null expert slice pointer");
    }
    rslots[slot].codes = hal::vulkan_detail::resolve_buffer(sl.codes, exp_code_stride);
    rslots[slot].rin = hal::vulkan_detail::resolve_buffer(sl.rin, exp_rin_stride);
    rslots[slot].rout = hal::vulkan_detail::resolve_buffer(sl.rout, exp_rout_stride);
    if ((rslots[slot].codes.extra_bytes & 3u) != 0u) all_aligned4 = false;
  }

  const VkDescriptorBufferInfo ws_info{ws_s.buffer, ws_s.offset, static_cast<VkDeviceSize>(ws_bytes)};
  bool used_d8 = false;
  if (pipes.exl3_moe_down_d8.pipeline != VK_NULL_HANDLE &&
      pipes.exl3_moe_pre_fwht_d8.pipeline != VK_NULL_HANDLE && all_aligned4) {
    const auto& dt = hal::vulkan_detail::device_table();
    const std::size_t align_d8 = dt.min_storage_buffer_offset_alignment;
    const std::size_t max_range = dt.max_storage_buffer_range;
    bool all_combined = true;
    struct CombinedSlot {
      VkDescriptorBufferInfo info{};
      std::uint32_t codes_word_off = 0u;
      std::uint32_t rin_byte_off = 0u;
      std::uint32_t rout_byte_off = 0u;
    };
    std::vector<CombinedSlot> cslots(static_cast<std::size_t>(nslots));
    for (int slot = 0; slot < nslots; ++slot) {
      const auto& cs = rslots[slot].codes;
      const auto& ris = rslots[slot].rin;
      const auto& ros = rslots[slot].rout;
      if (cs.buffer != ris.buffer || cs.buffer != ros.buffer) {
        all_combined = false;
        break;
      }
      const std::size_t c_raw = static_cast<std::size_t>(cs.offset) + cs.extra_bytes;
      const std::size_t ri_raw = static_cast<std::size_t>(ris.offset) + ris.extra_bytes;
      const std::size_t ro_raw = static_cast<std::size_t>(ros.offset) + ros.extra_bytes;
      const std::size_t min_raw = std::min({c_raw, ri_raw, ro_raw});
      const std::size_t max_end =
          std::max({c_raw + exp_code_stride, ri_raw + exp_rin_stride, ro_raw + exp_rout_stride});
      const std::size_t aligned_off = min_raw & ~(align_d8 - 1u);
      const std::size_t span_bytes = max_end - aligned_off;
      if (span_bytes > max_range || ((c_raw - aligned_off) & 3u) != 0u) {
        all_combined = false;
        break;
      }
      cslots[slot].info = VkDescriptorBufferInfo{
          cs.buffer, static_cast<VkDeviceSize>(aligned_off), static_cast<VkDeviceSize>(span_bytes)};
      cslots[slot].codes_word_off = static_cast<std::uint32_t>((c_raw - aligned_off) / 4u);
      cslots[slot].rin_byte_off = static_cast<std::uint32_t>(ri_raw - aligned_off);
      cslots[slot].rout_byte_off = static_cast<std::uint32_t>(ro_raw - aligned_off);
    }
    if (all_combined) {
      const VkDescriptorBufferInfo ahat_info{ws_s.buffer, ws_s.offset + static_cast<VkDeviceSize>(ws_aligned),
                                             static_cast<VkDeviceSize>(ahat_bytes)};
      for (int base_slot = 0; base_slot < nslots; base_slot += 8) {
        const int batch_k = std::min(8, nslots - base_slot);
        Exl3MoePreFwhtD8Push pre_pc{};
        pre_pc.M = static_cast<std::uint32_t>(desc.M);
        pre_pc.top_k = static_cast<std::uint32_t>(desc.top_k);
        pre_pc.cols = static_cast<std::uint32_t>(desc.inter_size);
        pre_pc.io_mode = act_mode;
        pre_pc.x_per_slot = 1u;
        pre_pc.x_byte_off = act_s.extra_bytes;
        pre_pc.out_word_off = 0u;
        pre_pc.base_slot = static_cast<std::uint32_t>(base_slot);
        pre_pc.batch_k = static_cast<std::uint32_t>(batch_k);
        VkDescriptorBufferInfo pre_bindings[10];
        pre_bindings[0] = {act_s.buffer, act_s.offset, act_s.range};
        pre_bindings[1] = ahat_info;
        for (int ls = 0; ls < 8; ++ls) {
          if (ls < batch_k) {
            pre_bindings[2 + ls] = cslots[base_slot + ls].info;
            pre_pc.rin_byte_off[ls] = cslots[base_slot + ls].rin_byte_off;
          } else {
            pre_bindings[2 + ls] = dummy_idx;
            pre_pc.rin_byte_off[ls] = 0u;
          }
        }
        hal::vulkan_detail::dispatch_compute(
            stream, pipes.exl3_moe_pre_fwht_d8.pipeline, pipes.exl3_moe_pre_fwht_d8.layout,
            pipes.exl3_moe_pre_fwht_d8.dsl, pre_bindings, &pre_pc, sizeof(pre_pc),
            static_cast<std::uint32_t>(desc.inter_size / 128), static_cast<std::uint32_t>(batch_k), 1u,
            /*barrier_before=*/(base_slot == 0));
      }
      for (int base_slot = 0; base_slot < nslots; base_slot += 8) {
        const int batch_k = std::min(8, nslots - base_slot);
        Exl3MoeDownD8Push dn_pc{};
        dn_pc.bits = static_cast<std::uint32_t>(desc.bits);
        dn_pc.M = static_cast<std::uint32_t>(desc.M);
        dn_pc.top_k = static_cast<std::uint32_t>(desc.top_k);
        dn_pc.hidden_size = static_cast<std::uint32_t>(desc.hidden_size);
        dn_pc.inter_size = static_cast<std::uint32_t>(desc.inter_size);
        dn_pc.act_mode = act_mode;
        dn_pc.ahat_word_off = 0u;
        dn_pc.ws_word_off = 0u;
        dn_pc.base_slot = static_cast<std::uint32_t>(base_slot);
        dn_pc.batch_k = static_cast<std::uint32_t>(batch_k);
        VkDescriptorBufferInfo dn_bindings[10];
        dn_bindings[0] = ahat_info;
        dn_bindings[1] = ws_info;
        for (int ls = 0; ls < 8; ++ls) {
          if (ls < batch_k) {
            dn_bindings[2 + ls] = cslots[base_slot + ls].info;
            dn_pc.codes_word_off[ls] = cslots[base_slot + ls].codes_word_off;
            dn_pc.rout_byte_off[ls] = cslots[base_slot + ls].rout_byte_off;
          } else {
            dn_bindings[2 + ls] = dummy_idx;
            dn_pc.codes_word_off[ls] = 0u;
            dn_pc.rout_byte_off[ls] = 0u;
          }
        }
        hal::vulkan_detail::dispatch_compute(
            stream, pipes.exl3_moe_down_d8.pipeline, pipes.exl3_moe_down_d8.layout,
            pipes.exl3_moe_down_d8.dsl, dn_bindings, &dn_pc, sizeof(dn_pc),
            static_cast<std::uint32_t>(desc.hidden_size / 128), static_cast<std::uint32_t>(batch_k), 1u,
            /*barrier_before=*/(base_slot == 0));
      }
      used_d8 = true;
    }
  }
  if (!used_d8 && sg_capable && all_aligned4) {
    const VkDescriptorBufferInfo ahat_info{ws_s.buffer, ws_s.offset + static_cast<VkDeviceSize>(ws_aligned),
                                           static_cast<VkDeviceSize>(ahat_bytes)};
    for (int slot = 0; slot < nslots; ++slot) {
      const Exl3MoePreFwhtPush pre_pc{
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(desc.top_k),
          static_cast<std::uint32_t>(desc.inter_size),
          1u,
          act_mode,
          1u,
          act_s.extra_bytes,
          0u,
          rslots[slot].rin.extra_bytes,
          0u,
          1u,
          static_cast<std::uint32_t>(slot),
          0u,
      };
      const VkDescriptorBufferInfo pre_bindings[4] = {
          {act_s.buffer, act_s.offset, act_s.range},
          dummy_idx,
          {rslots[slot].rin.buffer, rslots[slot].rin.offset, rslots[slot].rin.range},
          ahat_info,
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_pre_fwht.pipeline, pipes.exl3_moe_pre_fwht.layout,
                                           pipes.exl3_moe_pre_fwht.dsl, pre_bindings, &pre_pc, sizeof(pre_pc),
                                           static_cast<std::uint32_t>(desc.inter_size / 128), 1u, 1u,
                                           /*barrier_before=*/(slot == 0));
    }
    for (int slot = 0; slot < nslots; ++slot) {
      const Exl3MoeDownSgPush sg_pc{
          static_cast<std::uint32_t>(desc.bits),
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(desc.top_k),
          static_cast<std::uint32_t>(desc.hidden_size),
          static_cast<std::uint32_t>(desc.inter_size),
          1u,
          act_mode,
          0u,
          0u,
          rslots[slot].codes.extra_bytes,
          rslots[slot].rout.extra_bytes,
          0u,
          1u,
          static_cast<std::uint32_t>(slot),
          0u,
      };
      const VkDescriptorBufferInfo sg_bindings[5] = {
          ahat_info,
          dummy_idx,
          {rslots[slot].codes.buffer, rslots[slot].codes.offset, rslots[slot].codes.range},
          {rslots[slot].rout.buffer, rslots[slot].rout.offset, rslots[slot].rout.range},
          ws_info,
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_down_sg.pipeline, pipes.exl3_moe_down_sg.layout,
                                           pipes.exl3_moe_down_sg.dsl, sg_bindings, &sg_pc, sizeof(sg_pc),
                                           static_cast<std::uint32_t>(desc.hidden_size / 128), 1u, 1u,
                                           /*barrier_before=*/(slot == 0));
    }
  } else if (!used_d8) {
    for (int slot = 0; slot < nslots; ++slot) {
      const Exl3MoeDownPush pc{
          static_cast<std::uint32_t>(desc.bits),
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(desc.top_k),
          static_cast<std::uint32_t>(desc.hidden_size),
          static_cast<std::uint32_t>(desc.inter_size),
          1u,
          act_mode,
          act_s.extra_bytes,
          0u,
          rslots[slot].codes.extra_bytes,
          rslots[slot].rin.extra_bytes,
          rslots[slot].rout.extra_bytes,
          ws_s.extra_bytes / 4u,
          1u,
          static_cast<std::uint32_t>(slot),
          0u,
      };
      const VkDescriptorBufferInfo bindings[6] = {
          {act_s.buffer, act_s.offset, act_s.range},
          dummy_idx,
          {rslots[slot].codes.buffer, rslots[slot].codes.offset, rslots[slot].codes.range},
          {rslots[slot].rin.buffer, rslots[slot].rin.offset, rslots[slot].rin.range},
          {rslots[slot].rout.buffer, rslots[slot].rout.offset, rslots[slot].rout.range},
          ws_info,
      };
      hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_down.pipeline, pipes.exl3_moe_down.layout,
                                           pipes.exl3_moe_down.dsl, bindings, &pc, sizeof(pc),
                                           static_cast<std::uint32_t>(desc.hidden_size / 128), 1u, 1u,
                                           /*barrier_before=*/(slot == 0));
    }
  }

  const auto wts_s = hal::vulkan_detail::resolve_buffer(router_weights, static_cast<std::size_t>(nslots) * 4u);
  const auto out_s = hal::vulkan_detail::resolve_buffer(
      out, static_cast<std::size_t>(desc.M) * desc.hidden_size * sizeof(float));

  VkDescriptorBufferInfo cw_info = hal::vulkan_detail::scratch_zero_buffer_info();
  VkDescriptorBufferInfo cs_info = hal::vulkan_detail::scratch_zero_buffer_info();
  VkDescriptorBufferInfo hist_info = hal::vulkan_detail::scratch_zero_buffer_info();
  std::uint32_t cw_off = 0u, cs_off = 0u, hist_off = 0u;
  if (desc.apply_short_conv) {
    const auto cw_s = hal::vulkan_detail::resolve_buffer(conv_w, static_cast<std::size_t>(desc.hidden_size) * 16u);
    const auto cs_s = hal::vulkan_detail::resolve_buffer(conv_state, static_cast<std::size_t>(3) * desc.hidden_size * 4u);
    cw_info = VkDescriptorBufferInfo{cw_s.buffer, cw_s.offset, cw_s.range};
    cs_info = VkDescriptorBufferInfo{cs_s.buffer, cs_s.offset, cs_s.range};
    cw_off = cw_s.extra_bytes / 4u;
    cs_off = cs_s.extra_bytes / 4u;
  }
  if (hist_out != nullptr) {
    const auto hist_s = hal::vulkan_detail::resolve_buffer(
        hist_out, static_cast<std::size_t>(desc.M) * desc.hidden_size * sizeof(float));
    hist_info = VkDescriptorBufferInfo{hist_s.buffer, hist_s.offset, hist_s.range};
    hist_off = hist_s.extra_bytes / 4u;
  }

  const Exl3MoeDownReducePush red_pc{
      static_cast<std::uint32_t>(desc.M),
      static_cast<std::uint32_t>(desc.top_k),
      static_cast<std::uint32_t>(desc.hidden_size),
      desc.apply_short_conv ? 1u : 0u,
      hist_out != nullptr ? 1u : 0u,
      ws_s.extra_bytes / 4u,
      wts_s.extra_bytes / 4u,
      cw_off,
      cs_off,
      out_s.extra_bytes / 4u,
      hist_off,
  };
  const VkDescriptorBufferInfo red_bindings[6] = {
      ws_info,
      {wts_s.buffer, wts_s.offset, wts_s.range},
      cw_info,
      cs_info,
      {out_s.buffer, out_s.offset, out_s.range},
      hist_info,
  };
  hal::vulkan_detail::dispatch_compute(stream, pipes.exl3_moe_down_reduce.pipeline, pipes.exl3_moe_down_reduce.layout,
                                       pipes.exl3_moe_down_reduce.dsl, red_bindings, &red_pc, sizeof(red_pc),
                                       static_cast<std::uint32_t>((desc.hidden_size + 63) / 64), 1u, 1u,
                                       /*barrier_before=*/true);
  return DispatchPath::Native;
}

OpResolution resolve_fp8_row_gemv(const Fp8RowGemvDesc& desc, bool allow_fallback) {
  validate_fp8_row_gemv_desc(desc);
  const bool native_ok =
      (desc.output_dtype == DType::FP32) ||
      ((desc.rows % 2) == 0 && (desc.y_stride % 2) == 0 && (desc.y_row_off % 2) == 0);
  if (native_ok) {
    return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::Native,
                        "vulkan compute F8_E4M3FN per-row scaled GEMV"};
  }
  if (allow_fallback) {
    return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::PortableFallback,
                        "vulkan fallback for odd-row 16-bit fp8_row_gemv output"};
  }
  return OpResolution{false, hal::BackendKind::Vulkan, DispatchPath::PortableFallback,
                      "vulkan native 16-bit fp8_row_gemv requires even rows and y_stride"};
}

DispatchPath run_fp8_row_gemv(const Fp8RowGemvDesc& desc, const Fp8RowGemvArgs& args,
                              hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_fp8_row_gemv(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (!args.x || !args.weights || !args.row_scales || !args.y) {
    throw std::invalid_argument("fp8_row_gemv: null buffer argument");
  }
  if (force_fallback || res.path == DispatchPath::PortableFallback) {
    if (!allow_fallback) throw std::invalid_argument("fp8_row_gemv: portable fallback disabled");
    return run_fp8_row_gemv_fallback(desc, args, stream);
  }

  VulkanPipelines& pipes = ensure_pipelines();
  const auto& dev_tbl = hal::vulkan_detail::device_table();
  const std::size_t hw_limit = dev_tbl.max_storage_buffer_range;
  const std::size_t align = std::max<std::size_t>(dev_tbl.min_storage_buffer_offset_alignment, 1u);
  const std::size_t slice_limit = (hw_limit > align) ? (hw_limit - align) : hw_limit;
  const auto x_s = hal::vulkan_detail::resolve_buffer(
      args.x, static_cast<std::size_t>(desc.M) * desc.x_stride * typed_elem_size(desc.input_dtype));
  const auto y_s = hal::vulkan_detail::resolve_buffer(
      args.y, static_cast<std::size_t>(desc.M) * desc.y_stride * typed_elem_size(desc.output_dtype));
  if (desc.output_dtype != DType::FP32 && (y_s.extra_bytes & 3u) != 0u) {
    if (!allow_fallback) throw std::invalid_argument("fp8_row_gemv: 16-bit output buffer must be 4-byte aligned");
    return run_fp8_row_gemv_fallback(desc, args, stream);
  }

  const std::uint32_t in_mode = vulkan_dtype_mode(desc.input_dtype);
  std::uint32_t out_mode = vulkan_dtype_mode(desc.output_dtype);
  if (desc.output_dtype == DType::FP32) {
    if (desc.fp32_output_rounding == ActRounding::Bf16Rn) out_mode = 3u;
    else if (desc.fp32_output_rounding == ActRounding::Fp16RnSat) out_mode = 4u;
  }
  const bool vec4_shape_ok =
      (pipes.fp8_row_gemv_vec4.pipeline != VK_NULL_HANDLE) && (in_mode != 0u) &&
      ((desc.cols & 15) == 0) && ((desc.k_stride & 15) == 0) && ((desc.x_stride & 7) == 0) &&
      ((x_s.extra_bytes & 15u) == 0u);
  const int max_chunk_rows = std::max<int>(
      8, static_cast<int>((slice_limit / static_cast<std::size_t>(desc.k_stride)) & ~static_cast<std::size_t>(7)));

  for (int r0 = 0; r0 < desc.rows; r0 += max_chunk_rows) {
    const int c_rows = std::min(max_chunk_rows, desc.rows - r0);
    const auto w_s = hal::vulkan_detail::resolve_buffer(
        static_cast<const std::uint8_t*>(args.weights) + static_cast<std::size_t>(r0) * desc.k_stride,
        static_cast<std::size_t>(c_rows) * desc.k_stride);
    const auto s_s = hal::vulkan_detail::resolve_buffer(
        args.row_scales + r0, static_cast<std::size_t>(c_rows) * sizeof(float));

    const Fp8RowGemvPush pc{
        static_cast<std::uint32_t>(desc.M),
        static_cast<std::uint32_t>(c_rows),
        static_cast<std::uint32_t>(desc.cols),
        static_cast<std::uint32_t>(desc.x_stride),
        static_cast<std::uint32_t>(desc.k_stride),
        static_cast<std::uint32_t>(desc.y_stride),
        static_cast<std::uint32_t>(desc.y_row_off + r0),
        in_mode,
        out_mode,
        x_s.extra_bytes,
        w_s.extra_bytes,
        s_s.extra_bytes / 4u,
        y_s.extra_bytes,
    };
    const VkDescriptorBufferInfo bindings[4] = {
        {x_s.buffer, x_s.offset, x_s.range},
        {w_s.buffer, w_s.offset, w_s.range},
        {s_s.buffer, s_s.offset, s_s.range},
        {y_s.buffer, y_s.offset, y_s.range},
    };
    const bool use_vec4 = vec4_shape_ok && ((w_s.extra_bytes & 15u) == 0u);
    const bool barrier_before = (!desc.concurrent_in_batch && r0 == 0);
    if (use_vec4) {
      hal::vulkan_detail::dispatch_compute(stream, pipes.fp8_row_gemv_vec4.pipeline, pipes.fp8_row_gemv_vec4.layout,
                                           pipes.fp8_row_gemv_vec4.dsl, bindings, &pc, sizeof(pc),
                                           static_cast<std::uint32_t>((c_rows + 7) / 8),
                                           static_cast<std::uint32_t>(desc.M), 1u, barrier_before);
    } else {
      hal::vulkan_detail::dispatch_compute(stream, pipes.fp8_row_gemv.pipeline, pipes.fp8_row_gemv.layout,
                                           pipes.fp8_row_gemv.dsl, bindings, &pc, sizeof(pc),
                                           static_cast<std::uint32_t>((c_rows + 3) / 4),
                                           static_cast<std::uint32_t>(desc.M), 1u, barrier_before);
    }
  }
  return DispatchPath::Native;
}

OpResolution resolve_q4_row_gemv(const Q4RowGemvDesc& desc, bool allow_fallback) {
  validate_q4_row_gemv_desc(desc);
  const auto& dt = hal::vulkan_detail::device_table();
  const bool native_ok =
      dt.has_subgroup_shuffle && dt.subgroup_size >= 8u &&
      (desc.input_dtype == DType::BF16 || desc.input_dtype == DType::FP16) &&
      ((desc.x_stride & 7) == 0) &&
      ((desc.output_dtype == DType::FP32) ||
       ((desc.rows % 2) == 0 && (desc.y_stride % 2) == 0 && (desc.y_row_off % 2) == 0));
  if (native_ok) {
    return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::Native,
                        "vulkan compute Q4_0 uvec4 subgroup GEMV"};
  }
  if (allow_fallback) {
    return OpResolution{true, hal::BackendKind::Vulkan, DispatchPath::PortableFallback,
                        "vulkan fallback for non-aligned or non-subgroup q4_row_gemv"};
  }
  return OpResolution{false, hal::BackendKind::Vulkan, DispatchPath::PortableFallback,
                      "vulkan native q4_row_gemv requires subgroup shuffle (>=8), 16-bit input, aligned strides"};
}

DispatchPath run_q4_row_gemv(const Q4RowGemvDesc& desc, const Q4RowGemvArgs& args,
                             hal::StreamHandle stream, bool allow_fallback, bool force_fallback) {
  const OpResolution res = resolve_q4_row_gemv(desc, allow_fallback);
  if (!res.supported) throw std::invalid_argument(res.reason);
  if (!args.x || !args.nibbles || !args.block_scales || !args.y) {
    throw std::invalid_argument("q4_row_gemv: null buffer argument");
  }
  if (force_fallback || res.path == DispatchPath::PortableFallback) {
    if (!allow_fallback) throw std::invalid_argument("q4_row_gemv: portable fallback disabled");
    return run_q4_row_gemv_fallback(desc, args, stream);
  }

  VulkanPipelines& pipes = ensure_pipelines();
  if (pipes.q4_row_gemv_vec4.pipeline == VK_NULL_HANDLE) {
    if (!allow_fallback) throw std::invalid_argument("q4_row_gemv: native pipeline unavailable");
    return run_q4_row_gemv_fallback(desc, args, stream);
  }

  const auto& dev_tbl = hal::vulkan_detail::device_table();
  const std::size_t hw_limit = dev_tbl.max_storage_buffer_range;
  const std::size_t align = std::max<std::size_t>(dev_tbl.min_storage_buffer_offset_alignment, 1u);
  const std::size_t slice_limit = (hw_limit > align) ? (hw_limit - align) : hw_limit;

  const auto x_s = hal::vulkan_detail::resolve_buffer(
      args.x, static_cast<std::size_t>(desc.M) * desc.x_stride * typed_elem_size(desc.input_dtype));
  const auto y_s = hal::vulkan_detail::resolve_buffer(
      args.y, static_cast<std::size_t>(desc.M) * desc.y_stride * typed_elem_size(desc.output_dtype));
  if ((x_s.extra_bytes & 15u) != 0u ||
      (desc.output_dtype != DType::FP32 && (y_s.extra_bytes & 3u) != 0u)) {
    if (!allow_fallback) throw std::invalid_argument("q4_row_gemv: unaligned x or y buffer offset");
    return run_q4_row_gemv_fallback(desc, args, stream);
  }

  const std::uint32_t in_mode = vulkan_dtype_mode(desc.input_dtype);
  std::uint32_t out_mode = vulkan_dtype_mode(desc.output_dtype);
  if (desc.output_dtype == DType::FP32) {
    if (desc.fp32_output_rounding == ActRounding::Bf16Rn) out_mode = 3u;
    else if (desc.fp32_output_rounding == ActRounding::Fp16RnSat) out_mode = 4u;
  }

  const std::size_t nib_row_bytes = static_cast<std::size_t>(desc.k_stride / 2);
  const std::size_t sc_row_elems = static_cast<std::size_t>(desc.k_stride / 32);
  const int max_chunk_rows = std::max<int>(
      16, static_cast<int>((slice_limit / nib_row_bytes) & ~static_cast<std::size_t>(15)));

  const bool use_m8 = (desc.M >= 2 && desc.output_dtype == DType::FP32 &&
                       pipes.q4_row_gemm_m8.pipeline != VK_NULL_HANDLE);
  bool first_dispatch = true;
  for (int r0 = 0; r0 < desc.rows; r0 += max_chunk_rows) {
    const int c_rows = std::min(max_chunk_rows, desc.rows - r0);
    const auto w_s = hal::vulkan_detail::resolve_buffer(
        static_cast<const std::uint8_t*>(args.nibbles) + static_cast<std::size_t>(r0) * nib_row_bytes,
        static_cast<std::size_t>(c_rows) * nib_row_bytes);
    const auto s_s = hal::vulkan_detail::resolve_buffer(
        args.block_scales + static_cast<std::size_t>(r0) * sc_row_elems,
        static_cast<std::size_t>(c_rows) * sc_row_elems * sizeof(std::uint16_t));
    if ((w_s.extra_bytes & 15u) != 0u || (s_s.extra_bytes & 1u) != 0u) {
      if (!allow_fallback) throw std::invalid_argument("q4_row_gemv: unaligned weight/scale buffer offset");
      return run_q4_row_gemv_fallback(desc, args, stream);
    }

    if (use_m8) {
      for (int m0 = 0; m0 < desc.M; m0 += 8) {
        const int sub_m = std::min(8, desc.M - m0);
        const auto xm_s = hal::vulkan_detail::resolve_buffer(
            static_cast<const std::uint8_t*>(args.x) +
                static_cast<std::size_t>(m0) * desc.x_stride * typed_elem_size(desc.input_dtype),
            static_cast<std::size_t>(sub_m) * desc.x_stride * typed_elem_size(desc.input_dtype));
        const auto ym_s = hal::vulkan_detail::resolve_buffer(
            static_cast<std::uint8_t*>(args.y) +
                static_cast<std::size_t>(m0) * desc.y_stride * sizeof(float),
            static_cast<std::size_t>(sub_m) * desc.y_stride * sizeof(float));
        const Q4RowGemvPush pc{
            static_cast<std::uint32_t>(sub_m),
            static_cast<std::uint32_t>(c_rows),
            static_cast<std::uint32_t>(desc.cols),
            static_cast<std::uint32_t>(desc.x_stride),
            static_cast<std::uint32_t>(desc.k_stride),
            static_cast<std::uint32_t>(desc.y_stride),
            static_cast<std::uint32_t>(desc.y_row_off + r0),
            in_mode,
            out_mode,
            xm_s.extra_bytes,
            w_s.extra_bytes,
            s_s.extra_bytes,
            ym_s.extra_bytes,
        };
        const VkDescriptorBufferInfo bindings[4] = {
            {xm_s.buffer, xm_s.offset, xm_s.range},
            {w_s.buffer, w_s.offset, w_s.range},
            {s_s.buffer, s_s.offset, s_s.range},
            {ym_s.buffer, ym_s.offset, ym_s.range},
        };
        const bool barrier_before = (!desc.concurrent_in_batch && first_dispatch);
        first_dispatch = false;
        hal::vulkan_detail::dispatch_compute(stream, pipes.q4_row_gemm_m8.pipeline, pipes.q4_row_gemm_m8.layout,
                                             pipes.q4_row_gemm_m8.dsl, bindings, &pc, sizeof(pc),
                                             static_cast<std::uint32_t>((c_rows + 15) / 16),
                                             1u, 1u, barrier_before);
      }
    } else {
      const Q4RowGemvPush pc{
          static_cast<std::uint32_t>(desc.M),
          static_cast<std::uint32_t>(c_rows),
          static_cast<std::uint32_t>(desc.cols),
          static_cast<std::uint32_t>(desc.x_stride),
          static_cast<std::uint32_t>(desc.k_stride),
          static_cast<std::uint32_t>(desc.y_stride),
          static_cast<std::uint32_t>(desc.y_row_off + r0),
          in_mode,
          out_mode,
          x_s.extra_bytes,
          w_s.extra_bytes,
          s_s.extra_bytes,
          y_s.extra_bytes,
      };
      const VkDescriptorBufferInfo bindings[4] = {
          {x_s.buffer, x_s.offset, x_s.range},
          {w_s.buffer, w_s.offset, w_s.range},
          {s_s.buffer, s_s.offset, s_s.range},
          {y_s.buffer, y_s.offset, y_s.range},
      };
      const bool barrier_before = (!desc.concurrent_in_batch && first_dispatch);
      first_dispatch = false;
      hal::vulkan_detail::dispatch_compute(stream, pipes.q4_row_gemv_vec4.pipeline, pipes.q4_row_gemv_vec4.layout,
                                           pipes.q4_row_gemv_vec4.dsl, bindings, &pc, sizeof(pc),
                                           static_cast<std::uint32_t>((c_rows + 31) / 32),
                                           static_cast<std::uint32_t>(desc.M), 1u, barrier_before);
    }
  }
  return DispatchPath::Native;
}

bool has_portable_m1_gpu_ops() noexcept {
  try {
    const auto& dt = hal::vulkan_detail::device_table();
    return dt.has_subgroup_shuffle && dt.subgroup_size >= 8u;
  } catch (...) {
    return false;
  }
}

bool has_portable_attn_m1_gpu_ops() noexcept {
  try {
    const auto& dt = hal::vulkan_detail::device_table();
    return dt.has_subgroup_shuffle && dt.subgroup_size >= 8u;
  } catch (...) {
    return false;
  }
}

void run_portable_attn_m1(const PortableAttnM1Args& args, hal::StreamHandle stream) {
  VulkanPipelines& pipes = ensure_pipelines();
  const std::uint32_t act_mode = vulkan_dtype_mode(args.act_dtype);
  const std::size_t proj_bytes = static_cast<std::size_t>(args.is_full ? 8664u : 8600u) * sizeof(float);
  const auto proj_s = hal::vulkan_detail::resolve_buffer(args.proj_f32, proj_bytes);
  const auto qs_s = hal::vulkan_detail::resolve_buffer(args.q_scale, 24u * 128u * sizeof(float));
  const auto rs_s = hal::vulkan_detail::resolve_buffer(args.r_scale, 24u * 16u * sizeof(float));
  const auto rp_s = hal::vulkan_detail::resolve_buffer(args.rel_proj, 16u * 1024u * sizeof(float));
  const auto kcw_s = hal::vulkan_detail::resolve_buffer(args.k_cw, 4u * 1024u * sizeof(float));
  const auto vcw_s = hal::vulkan_detail::resolve_buffer(args.v_cw, 4u * 1024u * sizeof(float));
  const auto ck_s = hal::vulkan_detail::resolve_buffer(args.conv_k_state, 3u * 1024u * sizeof(float));
  const auto cv_s = hal::vulkan_detail::resolve_buffer(args.conv_v_state, 3u * 1024u * sizeof(float));
  const auto kc_s = hal::vulkan_detail::resolve_buffer(args.k_cache_slot, args.kv_slot_bytes);
  const auto vc_s = hal::vulkan_detail::resolve_buffer(args.v_cache_slot, args.kv_slot_bytes);
  const auto q_s = hal::vulkan_detail::resolve_buffer(args.scratch_q, 24u * 128u * sizeof(float));
  const auto rel_s = hal::vulkan_detail::resolve_buffer(args.scratch_rel, 24u * 1024u * sizeof(float));
  const auto out_s = hal::vulkan_detail::resolve_buffer(args.out_act, 24u * 128u * sizeof(std::uint16_t));

  VkDescriptorBufferInfo rpos_info = hal::vulkan_detail::scratch_zero_buffer_info();
  std::uint32_t rpos_base = 0u;
  if (!args.is_full && args.ring_pos_slot != nullptr) {
    const auto rp_pos_s = hal::vulkan_detail::resolve_buffer(args.ring_pos_slot, 1024u * sizeof(std::int32_t));
    rpos_info = {rp_pos_s.buffer, rp_pos_s.offset, rp_pos_s.range};
    rpos_base = rp_pos_s.extra_bytes / 4u;
  }

  // 1. Q & relative-position logits prep (24 WGs)
  {
    const PortableAttnQrelM1Push pc{
        args.is_full ? 1u : 0u,
        args.tau,
        std::min<std::uint32_t>(1024u, args.pos + 1u),
        act_mode,
        proj_s.extra_bytes / 4u + args.q_off,
        proj_s.extra_bytes / 4u + args.rel_off,
    };
    const VkDescriptorBufferInfo b[6] = {
        {proj_s.buffer, proj_s.offset, proj_s.range},
        {qs_s.buffer, qs_s.offset, qs_s.range},
        {rs_s.buffer, rs_s.offset, rs_s.range},
        {rp_s.buffer, rp_s.offset, rp_s.range},
        {q_s.buffer, q_s.offset, q_s.range},
        {rel_s.buffer, rel_s.offset, rel_s.range},
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.portable_attn_qrel_m1.pipeline,
                                         pipes.portable_attn_qrel_m1.layout,
                                         pipes.portable_attn_qrel_m1.dsl, b, &pc, sizeof(pc),
                                         24u, 1u, 1u, /*barrier_before=*/true);
  }

  // 2. K/V short-conv + norm + KV cache append (8 WGs, concurrent with step 1!)
  {
    const std::uint32_t row_words = (args.is_full && args.kv_format == 1u) ? 256u : 512u;
    const std::uint32_t row_idx = args.is_full ? args.pos : (args.pos & 1023u);
    const PortableAttnKvUpdateM1Push pc{
        args.is_full ? 1u : 0u,
        args.kv_format,
        act_mode,
        args.pos,
        kc_s.extra_bytes / 4u + row_idx * row_words,
        rpos_base + row_idx,
        proj_s.extra_bytes / 4u + args.k_off,
        proj_s.extra_bytes / 4u + args.v_off,
        proj_s.extra_bytes / 4u + args.kdyn_off,
        proj_s.extra_bytes / 4u + args.vdyn_off,
        ck_s.extra_bytes / 4u,
        cv_s.extra_bytes / 4u,
    };
    const VkDescriptorBufferInfo b[8] = {
        {proj_s.buffer, proj_s.offset, proj_s.range},
        {kcw_s.buffer, kcw_s.offset, kcw_s.range},
        {vcw_s.buffer, vcw_s.offset, vcw_s.range},
        {ck_s.buffer, ck_s.offset, ck_s.range},
        {cv_s.buffer, cv_s.offset, cv_s.range},
        {kc_s.buffer, kc_s.offset, kc_s.range},
        {vc_s.buffer, vc_s.offset, vc_s.range},
        rpos_info,
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.portable_attn_kv_update_m1.pipeline,
                                         pipes.portable_attn_kv_update_m1.layout,
                                         pipes.portable_attn_kv_update_m1.dsl, b, &pc, sizeof(pc),
                                         8u, 1u, 1u, /*barrier_before=*/false);
  }

  // 3. Causal GQA online softmax + sink + sigmoid gate -> out_act
  VkDescriptorBufferInfo heat_info = hal::vulkan_detail::scratch_zero_buffer_info();
  std::uint32_t track_heat = 0u;
  std::uint32_t heat_word_off = 0u;
  if (args.is_full && args.thermal_heat_q8 != nullptr && args.thermal_max_pages > 0u) {
    const auto h_s = hal::vulkan_detail::resolve_buffer(
        args.thermal_heat_q8, static_cast<std::size_t>(args.thermal_max_pages) * sizeof(std::uint32_t));
    heat_info = {h_s.buffer, h_s.offset, h_s.range};
    track_heat = 1u;
    heat_word_off = h_s.extra_bytes / 4u;
  }

  // Use Split-KV FlashDecoding (32..64 full 64-lane waves) when pos >= 32 to saturate mobile GPU SPs.
  if (args.pos >= 32u && pipes.portable_attn_gqa_split_m1.pipeline != VK_NULL_HANDLE &&
      pipes.portable_attn_gqa_reduce_m1.pipeline != VK_NULL_HANDLE) {
    const std::uint32_t num_splits = (args.pos >= 96u) ? 8u : 4u;
    const std::size_t part_bytes = static_cast<std::size_t>(8u) * num_splits * 390u * sizeof(float);
    const auto part_s = hal::vulkan_detail::scratch_workspace(stream, part_bytes);
    const PortableAttnGqaSplitM1Push spc{
        args.is_full ? 1u : 0u,
        args.kv_format,
        act_mode,
        args.pos,
        kc_s.extra_bytes / 4u,
        rpos_base,
        num_splits,
        part_s.extra_bytes / 4u,
        proj_s.extra_bytes / 4u + args.sink_off,
        track_heat,
        args.thermal_max_pages,
        heat_word_off,
    };
    const VkDescriptorBufferInfo sb[8] = {
        {q_s.buffer, q_s.offset, q_s.range},
        {rel_s.buffer, rel_s.offset, rel_s.range},
        {kc_s.buffer, kc_s.offset, kc_s.range},
        {vc_s.buffer, vc_s.offset, vc_s.range},
        rpos_info,
        {part_s.buffer, part_s.offset, part_s.range},
        {proj_s.buffer, proj_s.offset, proj_s.range},
        heat_info,
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.portable_attn_gqa_split_m1.pipeline,
                                         pipes.portable_attn_gqa_split_m1.layout,
                                         pipes.portable_attn_gqa_split_m1.dsl, sb, &spc, sizeof(spc),
                                         8u, num_splits, 1u, /*barrier_before=*/true);

    const PortableAttnGqaReduceM1Push rpc{
        act_mode,
        num_splits,
        part_s.extra_bytes / 4u,
        proj_s.extra_bytes / 4u + args.gate_off,
        proj_s.extra_bytes / 4u + args.sink_off,
    };
    const VkDescriptorBufferInfo rb[3] = {
        {part_s.buffer, part_s.offset, part_s.range},
        {proj_s.buffer, proj_s.offset, proj_s.range},
        {out_s.buffer, out_s.offset, out_s.range},
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.portable_attn_gqa_reduce_m1.pipeline,
                                         pipes.portable_attn_gqa_reduce_m1.layout,
                                         pipes.portable_attn_gqa_reduce_m1.dsl, rb, &rpc, sizeof(rpc),
                                         8u, 1u, 1u, /*barrier_before=*/true);
  } else {
    const PortableAttnGqaM1Push pc{
        args.is_full ? 1u : 0u,
        args.kv_format,
        act_mode,
        args.pos,
        kc_s.extra_bytes / 4u,
        rpos_base,
        proj_s.extra_bytes / 4u + args.gate_off,
        proj_s.extra_bytes / 4u + args.sink_off,
        track_heat,
        args.thermal_max_pages,
        heat_word_off,
    };
    const VkDescriptorBufferInfo b[8] = {
        {q_s.buffer, q_s.offset, q_s.range},
        {rel_s.buffer, rel_s.offset, rel_s.range},
        {proj_s.buffer, proj_s.offset, proj_s.range},
        {kc_s.buffer, kc_s.offset, kc_s.range},
        {vc_s.buffer, vc_s.offset, vc_s.range},
        rpos_info,
        {out_s.buffer, out_s.offset, out_s.range},
        heat_info,
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.portable_attn_gqa_m1.pipeline,
                                         pipes.portable_attn_gqa_m1.layout,
                                         pipes.portable_attn_gqa_m1.dsl, b, &pc, sizeof(pc),
                                         8u, 1u, 1u, /*barrier_before=*/true);
  }
}

void run_portable_sconv_m1(const PortableSconvM1Args& args, hal::StreamHandle stream) {
  VulkanPipelines& pipes = ensure_pipelines();
  const auto in_s = hal::vulkan_detail::resolve_buffer(args.in_f32, 2304u * sizeof(float));
  const auto cw_s = hal::vulkan_detail::resolve_buffer(args.conv_w, 2304u * 4u * sizeof(float));
  const auto cs_s = hal::vulkan_detail::resolve_buffer(args.conv_state, 3u * 2304u * sizeof(float));
  const auto st_s = hal::vulkan_detail::resolve_buffer(args.state_f32, 20u * 2304u * sizeof(float));

  const PortableSconvM1Push pc{
      in_s.extra_bytes / 4u,
      cw_s.extra_bytes / 4u,
      cs_s.extra_bytes / 4u,
      args.out_slot,
  };
  const VkDescriptorBufferInfo bindings[4] = {
      {in_s.buffer, in_s.offset, in_s.range},
      {cw_s.buffer, cw_s.offset, cw_s.range},
      {cs_s.buffer, cs_s.offset, cs_s.range},
      {st_s.buffer, st_s.offset, st_s.range},
  };
  hal::vulkan_detail::dispatch_compute(stream, pipes.portable_sconv_m1.pipeline, pipes.portable_sconv_m1.layout,
                                       pipes.portable_sconv_m1.dsl, bindings, &pc, sizeof(pc),
                                       9u, 1u, 1u, /*barrier_before=*/true);
}

void run_portable_mix_m1(const PortableMixM1Args& args, hal::StreamHandle stream) {
  VulkanPipelines& pipes = ensure_pipelines();
  const auto st_s = hal::vulkan_detail::resolve_buffer(args.state_f32, 20u * 2304u * sizeof(float));
  VkDescriptorBufferInfo q_info = hal::vulkan_detail::scratch_zero_buffer_info();
  std::uint32_t q_off = 0u;
  if (args.queries != nullptr && !args.skip) {
    const auto q_s = hal::vulkan_detail::resolve_buffer(args.queries, static_cast<std::size_t>(args.Q) * 2304u * sizeof(float));
    q_info = {q_s.buffer, q_s.offset, q_s.range};
    q_off = q_s.extra_bytes / 4u;
  }
  VkDescriptorBufferInfo nw_info = hal::vulkan_detail::scratch_zero_buffer_info();
  std::uint32_t nw_off = 0u;
  VkDescriptorBufferInfo oa_info = hal::vulkan_detail::scratch_zero_buffer_info();
  std::uint32_t oa_off = 0u;
  const bool write_act = (args.out_act != nullptr && args.norm_w != nullptr);
  if (write_act) {
    const auto nw_s = hal::vulkan_detail::resolve_buffer(args.norm_w, static_cast<std::size_t>(args.Q) * 2304u * sizeof(float));
    const auto oa_s = hal::vulkan_detail::resolve_buffer(args.out_act, static_cast<std::size_t>(args.Q) * 2304u * sizeof(std::uint16_t));
    nw_info = {nw_s.buffer, nw_s.offset, nw_s.range};
    nw_off = nw_s.extra_bytes / 4u;
    oa_info = {oa_s.buffer, oa_s.offset, oa_s.range};
    oa_off = oa_s.extra_bytes / 4u;
  }
  const PortableMixM1Push pc{
      args.nblocks,
      args.blk[0],
      args.blk[1],
      args.blk[2],
      args.blk[3],
      args.base_slot,
      args.write_slot,
      args.partial_slot,
      args.Q,
      args.skip ? 1u : 0u,
      args.out_f32_slot,
      write_act ? 1u : 0u,
      vulkan_dtype_mode(args.act_dtype),
      q_off,
      nw_off,
      oa_off,
  };
  const VkDescriptorBufferInfo bindings[4] = {
      {st_s.buffer, st_s.offset, st_s.range},
      q_info,
      nw_info,
      oa_info,
  };
  hal::vulkan_detail::dispatch_compute(stream, pipes.portable_mix_m1.pipeline, pipes.portable_mix_m1.layout,
                                       pipes.portable_mix_m1.dsl, bindings, &pc, sizeof(pc),
                                       1u, 1u, 1u, /*barrier_before=*/true);
}

void run_portable_msg_gates_m1(const PortableMsgGatesM1Args& args, hal::StreamHandle stream) {
  VulkanPipelines& pipes = ensure_pipelines();
  const std::uint32_t G = args.G;
  const std::uint32_t act_mode = vulkan_dtype_mode(args.act_dtype);
  const auto st_s = hal::vulkan_detail::resolve_buffer(args.state_f32, 20u * 2304u * sizeof(float));
  const auto cat_s = hal::vulkan_detail::resolve_buffer(args.scratch_cat, static_cast<std::size_t>(G) * 4608u * sizeof(float));
  const auto g_s = hal::vulkan_detail::resolve_buffer(args.scratch_g, static_cast<std::size_t>(G) * 64u * sizeof(float));
  const auto gd_s = hal::vulkan_detail::resolve_buffer(args.scratch_gated, static_cast<std::size_t>(G) * 2304u * sizeof(float));
  const auto wd_s = hal::vulkan_detail::resolve_buffer(args.w_down, static_cast<std::size_t>(G) * 64u * 4608u * sizeof(std::uint16_t));
  const auto wf_s = hal::vulkan_detail::resolve_buffer(args.w_forget, static_cast<std::size_t>(G) * 2304u * 64u * sizeof(std::uint16_t));
  const auto wg_s = hal::vulkan_detail::resolve_buffer(args.w_gain, static_cast<std::size_t>(G) * 2304u * 64u * sizeof(std::uint16_t));
  const auto nw_s = hal::vulkan_detail::resolve_buffer(args.norm_w, static_cast<std::size_t>(G) * 2304u * sizeof(float));
  const auto oa_s = hal::vulkan_detail::resolve_buffer(args.out_act, static_cast<std::size_t>(G) * 2304u * sizeof(std::uint16_t));

  // 1. Prep cat_f32[G, 4608]
  {
    const PortableMsgGatesPrepM1Push pc{args.h_slot, args.h_shared ? 1u : 0u, args.msg_slot, act_mode};
    const VkDescriptorBufferInfo b[2] = {
        {st_s.buffer, st_s.offset, st_s.range},
        {cat_s.buffer, cat_s.offset, cat_s.range},
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.portable_msg_gates_prep_m1.pipeline,
                                         pipes.portable_msg_gates_prep_m1.layout,
                                         pipes.portable_msg_gates_prep_m1.dsl, b, &pc, sizeof(pc),
                                         G, 1u, 1u, /*barrier_before=*/true);
  }
  // 2. Down projection g_vec[G, 64]
  {
    const PortableMsgGatesDownM1Push pc{act_mode, wd_s.extra_bytes};
    const VkDescriptorBufferInfo b[3] = {
        {cat_s.buffer, cat_s.offset, cat_s.range},
        {wd_s.buffer, wd_s.offset, wd_s.range},
        {g_s.buffer, g_s.offset, g_s.range},
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.portable_msg_gates_down_m1.pipeline,
                                         pipes.portable_msg_gates_down_m1.layout,
                                         pipes.portable_msg_gates_down_m1.dsl, b, &pc, sizeof(pc),
                                         64u, G, 1u, /*barrier_before=*/true);
  }
  // 3. Up projection gated[G, 2304]
  {
    const PortableMsgGatesUpM1Push pc{args.h_slot, args.h_shared ? 1u : 0u, args.msg_slot,
                                      act_mode, wf_s.extra_bytes, wg_s.extra_bytes};
    const VkDescriptorBufferInfo b[5] = {
        {st_s.buffer, st_s.offset, st_s.range},
        {g_s.buffer, g_s.offset, g_s.range},
        {wf_s.buffer, wf_s.offset, wf_s.range},
        {wg_s.buffer, wg_s.offset, wg_s.range},
        {gd_s.buffer, gd_s.offset, gd_s.range},
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.portable_msg_gates_up_m1.pipeline,
                                         pipes.portable_msg_gates_up_m1.layout,
                                         pipes.portable_msg_gates_up_m1.dsl, b, &pc, sizeof(pc),
                                         288u, G, 1u, /*barrier_before=*/true);
  }
  // 4. RMSNorm -> ActT[G, 2304]
  {
    const PortableRmsnormActM1Push pc{act_mode, nw_s.extra_bytes / 4u, oa_s.extra_bytes / 4u};
    const VkDescriptorBufferInfo b[3] = {
        {gd_s.buffer, gd_s.offset, gd_s.range},
        {nw_s.buffer, nw_s.offset, nw_s.range},
        {oa_s.buffer, oa_s.offset, oa_s.range},
    };
    hal::vulkan_detail::dispatch_compute(stream, pipes.portable_rmsnorm_act_m1.pipeline,
                                         pipes.portable_rmsnorm_act_m1.layout,
                                         pipes.portable_rmsnorm_act_m1.dsl, b, &pc, sizeof(pc),
                                         G, 1u, 1u, /*barrier_before=*/true);
  }
}

void run_portable_router_m1(const PortableRouterM1Args& args, hal::StreamHandle stream) {
  VulkanPipelines& pipes = ensure_pipelines();
  const auto x_s = hal::vulkan_detail::resolve_buffer(args.x_act, 2304u * sizeof(std::uint16_t));
  const auto w_s = hal::vulkan_detail::resolve_buffer(args.w_act, static_cast<std::size_t>(args.num_experts) * 2304u * sizeof(std::uint16_t));
  const auto b_s = hal::vulkan_detail::resolve_buffer(args.bias, static_cast<std::size_t>(args.num_experts) * sizeof(float));
  const auto o_s = hal::vulkan_detail::resolve_buffer(args.out_sb, static_cast<std::size_t>(args.num_experts) * 2u * sizeof(float));

  const PortableRouterM1Push pc{
      args.num_experts,
      vulkan_dtype_mode(args.act_dtype),
      x_s.extra_bytes,
      w_s.extra_bytes,
      b_s.extra_bytes / 4u,
  };
  const VkDescriptorBufferInfo bindings[4] = {
      {x_s.buffer, x_s.offset, x_s.range},
      {w_s.buffer, w_s.offset, w_s.range},
      {b_s.buffer, b_s.offset, b_s.range},
      {o_s.buffer, o_s.offset, o_s.range},
  };
  hal::vulkan_detail::dispatch_compute(stream, pipes.portable_router_m1.pipeline, pipes.portable_router_m1.layout,
                                       pipes.portable_router_m1.dsl, bindings, &pc, sizeof(pc),
                                       (args.num_experts + 7u) / 8u, 1u, 1u, /*barrier_before=*/true);
}

}  // namespace ingine::ops
