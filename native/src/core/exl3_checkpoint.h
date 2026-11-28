#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>

namespace ingine::model {

struct Exl3LayerSummary {
  int layer_idx = 0;
  bool is_full_attn = false;
  bool is_loop = false;
  int w13_bits = 0;
  int w2_bits = 0;
  std::uint64_t w13_bytes = 0;
  std::uint64_t w2_bytes = 0;
  std::uint64_t dense_bytes = 0;
};

struct Exl3CheckpointSummary {
  std::string model_type;
  int hidden_size = 0;
  int inter_size = 0;
  int vocab_size = 0;
  int unpadded_vocab_size = 0;
  int num_layers = 0;
  int num_experts = 0;
  int top_k = 0;
  int loop_start = 0;
  int loop_end = 0;
  int num_passes = 0;

  std::size_t tensor_count = 0;
  int exl3_2_count = 0;
  int exl3_3_count = 0;
  int fp8_row_count = 0;
  int q4_0_count = 0;

  std::uint64_t dense_core_bytes = 0;
  std::uint64_t moe_experts_bytes = 0;
  std::uint64_t vision_bytes = 0;
  std::uint64_t total_payload_bytes = 0;
  std::uint64_t max_single_expert_bytes = 0;
  std::uint64_t max_layer_expert_tensor_bytes = 0;

  std::array<Exl3LayerSummary, 24> layers{};
};

// Inspects an on-disk Inkling-2-Mini EXL3 safetensors directory (headers + configs only; no bulk payload reads)
// and validates quant-group pairing, tensor shapes, and Vulkan maxStorageBufferRange per-expert bounds.
Exl3CheckpointSummary inspect_exl3_checkpoint_dir(const std::filesystem::path& model_dir);

// Checks whether a checkpoint fits an explicit mobile streaming budget without double-counting:
//   dense_core_bytes + staging_ring_bytes + kv_plus_graph_plus_reserve_bytes <= hard_process_budget_bytes
// and ensures a single expert matrix slice fits in staging_ring_bytes and max_single_expert_bytes > 0.
bool fits_mobile_streaming_budget(const Exl3CheckpointSummary& summary,
                                  std::uint64_t hard_process_budget_bytes,
                                  std::uint64_t staging_ring_bytes,
                                  std::uint64_t kv_plus_graph_plus_reserve_bytes,
                                  std::string* reason = nullptr);

}  // namespace ingine::model
