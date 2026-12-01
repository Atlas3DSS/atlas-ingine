// Quantized GGML CUDA kernels and typed compressed DSA KV/indexer cache operations.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ingine::glm5 {

enum class Glm5DsaStorageFormat : std::uint32_t {
  FP32 = 0,
  BF16 = 1,
  FP16 = 2,
  FP8_E4M3 = 3,
};

inline std::size_t glm5_dsa_storage_elem_bytes(Glm5DsaStorageFormat fmt) noexcept {
  switch (fmt) {
    case Glm5DsaStorageFormat::FP32: return 4;
    case Glm5DsaStorageFormat::BF16: return 2;
    case Glm5DsaStorageFormat::FP16: return 2;
    case Glm5DsaStorageFormat::FP8_E4M3: return 1;
    default: return 0;
  }
}

inline constexpr int kGlm5MoeGroupTileT = 16;
inline constexpr int kGlm5MoeGroupMaxExperts = 512;

void glm5_cuda_dequant_rows(std::uint32_t ggml_type_id, const void* src_quant, float* dst_f32,
                            std::uint64_t n_elems, cudaStream_t stream);

void glm5_cuda_embed_hc_init_quant(std::uint32_t ggml_type_id, const void* emb_quant,
                                   const std::int32_t* tokens_dev, float* R_out, int T, int hc, int H,
                                   cudaStream_t stream);

void glm5_cuda_linear_quant(std::uint32_t ggml_type_id, const void* w_out_in_quant, const float* x_t_in,
                            float* y_t_out, int T, int out_dim, int in_dim, cudaStream_t stream);

void glm5_cuda_mla_absorb_q_quant(std::uint32_t wk_b_type, const void* wk_b_quant, const float* q, float* q_abs,
                                  int T, int nh, int kv_lora, int mla_k, cudaStream_t stream);

void glm5_cuda_dsa_append_cache_typed(const float* kv_cmpr, const float* ik, const float* ig,
                                      void* c_kv_cache, void* ik_cache, void* ig_cache,
                                      Glm5DsaStorageFormat kv_fmt, Glm5DsaStorageFormat idx_fmt,
                                      int pos0, int T, int kv_lora, int idx_d, cudaStream_t stream);

void glm5_cuda_dsa_pool_keys_typed(const void* ik_cache, const void* ig_cache, Glm5DsaStorageFormat idx_fmt,
                                   const float* ape, void* pooled_k_cache, int first_pool, int n_new_pools,
                                   int kpool, int idx_d, cudaStream_t stream);

void glm5_cuda_dsa_score_pools_typed(const float* iq, const void* pooled_k_cache, Glm5DsaStorageFormat idx_fmt,
                                     const float* weights, float* scores, int T, int total_pools, int idx_h,
                                     int idx_d, cudaStream_t stream);

void glm5_cuda_mla_sparse_attn_quant(const float* q_abs, const void* c_kv_cache, Glm5DsaStorageFormat kv_fmt,
                                     std::uint32_t wv_b_type, const void* wv_b_quant,
                                     const std::int32_t* cell_counts, const std::int32_t* cell_indices,
                                     float* attn_logits_scratch, float* kqv_out, int T, int nh, int kv_lora,
                                     int mla_k, int mla_v, int max_cells, cudaStream_t stream);

void glm5_cuda_moe_gate_up_swiglu_ptrs(const float* x, const void* const* gate_ptrs, const void* const* up_ptrs,
                                       std::uint32_t gate_type, std::uint32_t up_type, float* expert_hidden,
                                       int T, int H, int k_used, int ff_exp, float limit, cudaStream_t stream);

void glm5_cuda_moe_down_accum_ptrs(const float* expert_hidden, const float* topk_weights,
                                   const void* const* down_ptrs, std::uint32_t down_type, float* moe_out,
                                   int T, int H, int k_used, int ff_exp, cudaStream_t stream);

void glm5_cuda_moe_gate_up_swiglu_indexed(const float* x, const std::int32_t* topk_ids,
                                          const void* const* layer_gate_ptrs, const void* const* layer_up_ptrs,
                                          std::uint32_t gate_type, std::uint32_t up_type, float* expert_hidden,
                                          int T, int H, int k_used, int ff_exp, float limit, cudaStream_t stream);

void glm5_cuda_moe_down_accum_indexed(const float* expert_hidden, const std::int32_t* topk_ids,
                                      const float* topk_weights, const void* const* layer_down_ptrs,
                                      std::uint32_t down_type, float* moe_out, int T, int H, int k_used,
                                      int ff_exp, cudaStream_t stream);

// GPU-resident expert bucketing and tiled grouped MoE execution (zero host-device sync, bitwise T-invariant).
int glm5_cuda_moe_group_max_tiles(int T, int k_used, int n_expert, int tile_t = kGlm5MoeGroupTileT) noexcept;

void glm5_cuda_moe_group_tokens(const std::int32_t* topk_ids, int T, int k_used, int n_expert, int tile_t,
                                std::int32_t* d_tiles_out, std::int32_t* d_total_tiles_out,
                                std::int32_t* d_sorted_tok_out, std::int32_t* d_sorted_ti_out,
                                cudaStream_t stream);

void glm5_cuda_moe_gate_up_swiglu_grouped(const float* x, const void* const* layer_gate_ptrs,
                                          const void* const* layer_up_ptrs, std::uint32_t gate_type,
                                          std::uint32_t up_type, const std::int32_t* d_tiles,
                                          const std::int32_t* d_total_tiles, int max_tiles,
                                          const std::int32_t* d_sorted_tok, const std::int32_t* d_sorted_ti,
                                          float* expert_hidden, int H, int k_used, int ff_exp, float limit,
                                          cudaStream_t stream);

void glm5_cuda_moe_down_grouped(const float* expert_hidden, const float* topk_weights,
                                const void* const* layer_down_ptrs, std::uint32_t down_type,
                                const std::int32_t* d_tiles, const std::int32_t* d_total_tiles, int max_tiles,
                                const std::int32_t* d_sorted_ti, float* d_down_slots, float* moe_out, int T, int H,
                                int k_used, int ff_exp, cudaStream_t stream);

}  // namespace ingine::glm5
