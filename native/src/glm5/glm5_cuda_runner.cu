#include "glm5/glm5_cuda_runner.h"

#include "glm5/glm5_cuda_ops.h"
#include "glm5/glm5_gate2_metrics.h"
#include "glm5/glm5_quant_cpu.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ingine::glm5 {
namespace {

void check_cuda_call(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

std::vector<float> download_f32(const ingine::DeviceBuffer& buf, std::size_t count, cudaStream_t stream) {
  std::vector<float> out(count);
  if (count == 0) return out;
  const std::size_t bytes = count * sizeof(float);
  if (bytes > buf.bytes) throw std::out_of_range("download_f32 exceeds device buffer size");
  check_cuda_call(cudaMemcpyAsync(out.data(), buf.p, bytes, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync D2H f32");
  check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize D2H f32");
  return out;
}

std::vector<std::int32_t> download_i32(const ingine::DeviceBuffer& buf, std::size_t count, cudaStream_t stream) {
  std::vector<std::int32_t> out(count);
  if (count == 0) return out;
  const std::size_t bytes = count * sizeof(std::int32_t);
  if (bytes > buf.bytes) throw std::out_of_range("download_i32 exceeds device buffer size");
  check_cuda_call(cudaMemcpyAsync(out.data(), buf.p, bytes, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync D2H i32");
  check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize D2H i32");
  return out;
}

std::vector<std::byte> download_bytes(const ingine::DeviceBuffer& buf, std::size_t bytes, cudaStream_t stream) {
  std::vector<std::byte> out(bytes);
  if (bytes == 0) return out;
  if (bytes > buf.bytes) throw std::out_of_range("download_bytes exceeds device buffer size");
  check_cuda_call(cudaMemcpyAsync(out.data(), buf.p, bytes, cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync D2H bytes");
  return out;
}

std::uint64_t read_process_rss_bytes() noexcept {
  std::ifstream in("/proc/self/statm");
  std::uint64_t size_pages = 0;
  std::uint64_t rss_pages = 0;
  if (!(in >> size_pages >> rss_pages)) return 0;
  const long page_bytes = ::sysconf(_SC_PAGESIZE);
  return (page_bytes > 0) ? rss_pages * static_cast<std::uint64_t>(page_bytes) : 0;
}

Glm5RunnerConfig make_phase1_runner_cfg(int max_ctx) {
  Glm5RunnerConfig r;
  r.max_ctx = max_ctx;
  r.kv_storage = Glm5DsaStorageFormat::FP32;
  r.indexer_storage = Glm5DsaStorageFormat::FP32;
  r.use_quantized_weights = false;
  return r;
}

}  // namespace

Glm5DsaStorageFormat dsa_storage_from_kv_format(Glm5KvFormat fmt) {
  switch (fmt) {
    case Glm5KvFormat::BF16: return Glm5DsaStorageFormat::BF16;
    case Glm5KvFormat::FP16: return Glm5DsaStorageFormat::FP16;
    case Glm5KvFormat::FP8_E4M3: return Glm5DsaStorageFormat::FP8_E4M3;
    default:
      throw std::invalid_argument(std::string("dsa_storage_from_kv_format: unsupported kv format ") + to_string(fmt));
  }
}

Glm5DsaStorageFormat dsa_storage_from_indexer_format(Glm5IndexerFormat fmt) {
  switch (fmt) {
    case Glm5IndexerFormat::BF16: return Glm5DsaStorageFormat::BF16;
    case Glm5IndexerFormat::FP16: return Glm5DsaStorageFormat::FP16;
    case Glm5IndexerFormat::FP8_E4M3: return Glm5DsaStorageFormat::FP8_E4M3;
    case Glm5IndexerFormat::FP32: return Glm5DsaStorageFormat::FP32;
    default:
      throw std::invalid_argument(std::string("dsa_storage_from_indexer_format: unsupported indexer format ") +
                                  to_string(fmt));
  }
}

std::uint64_t Glm5StateCheckpoint::byte_size() const noexcept {
  std::uint64_t total = tokens.size() * sizeof(std::int32_t);
  auto add_vec = [&](const std::vector<std::vector<std::byte>>& vv) {
    for (const auto& v : vv) total += v.size();
  };
  add_vec(kda_S);
  add_vec(kda_conv_q);
  add_vec(kda_conv_k);
  add_vec(kda_conv_v);
  add_vec(dsa_c_kv);
  add_vec(dsa_ik);
  add_vec(dsa_ig);
  add_vec(dsa_pooled_k);
  return total;
}

Glm5ScopedCudaDeviceGuard::Glm5ScopedCudaDeviceGuard(int target_device_id) {
  if (target_device_id < 0) {
    throw std::invalid_argument("Glm5ScopedCudaDeviceGuard: device_id must be non-negative");
  }
  int count = 0;
  check_cuda_call(cudaGetDeviceCount(&count), "Glm5ScopedCudaDeviceGuard cudaGetDeviceCount");
  if (target_device_id >= count) {
    throw std::invalid_argument("Glm5ScopedCudaDeviceGuard: device_id out of range");
  }
  check_cuda_call(cudaGetDevice(&prev_device_), "Glm5ScopedCudaDeviceGuard cudaGetDevice");
  if (prev_device_ != target_device_id) {
    check_cuda_call(cudaSetDevice(target_device_id), "Glm5ScopedCudaDeviceGuard cudaSetDevice");
    restore_ = true;
  }
}

Glm5ScopedCudaDeviceGuard::~Glm5ScopedCudaDeviceGuard() {
  if (restore_) {
    (void)cudaSetDevice(prev_device_);
  }
}

Glm5CudaRunner::Glm5CudaRunner(const Glm5Config& cfg, const Glm5GgufSet& set, int max_ctx)
    : Glm5CudaRunner(cfg, set, make_phase1_runner_cfg(max_ctx)) {}

Glm5CudaRunner::Glm5CudaRunner(const Glm5Config& cfg, const Glm5GgufSet& set, Glm5RunnerConfig runner_cfg)
    : cfg_(cfg),
      rcfg_(std::move(runner_cfg)),
      device_id_(rcfg_.device_id),
      max_ctx_(rcfg_.max_ctx),
      kv_storage_(rcfg_.kv_storage),
      indexer_storage_(rcfg_.indexer_storage),
      quantized_weights_(rcfg_.use_quantized_weights) {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  init_from_gguf(set);
}

ingine::DeviceBuffer Glm5CudaRunner::upload_f32_tensor(const Glm5GgufSet& set, const std::string& name) {
  const std::vector<float> host = set.read_f32(name);
  const std::size_t bytes = host.size() * sizeof(float);
  ingine::DeviceBuffer buf(bytes);
  buf.copy_from_host(host.data(), bytes);
  fixed_weights_device_bytes_ += bytes;
  return buf;
}

Glm5CudaRunner::QuantDeviceTensor Glm5CudaRunner::upload_weight_matrix(const Glm5GgufSet& set,
                                                                        const std::string& name) {
  if (!quantized_weights_) {
    QuantDeviceTensor q;
    q.buf = upload_f32_tensor(set, name);
    q.type_id = 0u;
    return q;
  }
  const Glm5GgufTensor& t = set.at_tensor(name);
  if (!glm5_quant_type_supported(t.type_id)) {
    throw std::invalid_argument("Glm5CudaRunner: unsupported GGML weight type " + t.type_name + " for " + name);
  }
  const std::vector<std::byte> raw = set.read_raw(name);
  QuantDeviceTensor q;
  q.type_id = t.type_id;
  q.buf = ingine::DeviceBuffer(raw.size());
  q.buf.copy_from_host(raw.data(), raw.size());
  fixed_weights_device_bytes_ += raw.size();
  return q;
}

void Glm5CudaRunner::init_from_gguf(const Glm5GgufSet& set) {
  cfg_.validate();
  validate_glm5_gguf_tensors(cfg_, set);
  if (max_ctx_ <= 0 || max_ctx_ > cfg_.max_position_embeddings) {
    throw std::invalid_argument("Glm5CudaRunner: max_ctx out of [1, max_position_embeddings]");
  }
  if (cfg_.hc_mult > 16 || cfg_.ssm_d_conv > 16 || cfg_.n_expert > 512 || cfg_.idx_kpool > 16) {
    throw std::invalid_argument("Glm5CudaRunner: model dimension exceeds kernel limit");
  }
  const std::size_t kv_elem_bytes = glm5_dsa_storage_elem_bytes(kv_storage_);
  const std::size_t idx_elem_bytes = glm5_dsa_storage_elem_bytes(indexer_storage_);
  if (kv_elem_bytes == 0 || idx_elem_bytes == 0) {
    throw std::invalid_argument("Glm5CudaRunner: invalid DSA storage format");
  }

  for (const Glm5GgufFile& f : set.shards()) {
    mmap_backed_bytes_ += f.file_size();
  }

  max_cells_ = (cfg_.idx_top_k / cfg_.idx_kpool) * cfg_.idx_kpool + cfg_.idx_kpool;
  max_ff_exp_ = 1;
  for (int il = 0; il < cfg_.n_layers; ++il) {
    max_ff_exp_ = std::max(max_ff_exp_, cfg_.n_ff_exp_of(il));
  }

  check_cuda_call(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");

  try {
    token_embd_ = upload_weight_matrix(set, "token_embd.weight");
    output_norm_ = upload_f32_tensor(set, "output_norm.weight");
    output_weight_ = upload_weight_matrix(set, "output.weight");

    layers_.resize(static_cast<std::size_t>(cfg_.n_layers));
    states_.resize(static_cast<std::size_t>(cfg_.n_layers));

    const std::size_t kda_s_bytes =
        static_cast<std::size_t>(cfg_.kda_num_heads) * cfg_.kda_head_dim * cfg_.kda_head_dim * sizeof(float);
    const std::size_t kda_conv_bytes =
        static_cast<std::size_t>(cfg_.ssm_d_conv - 1) * cfg_.kda_inner_dim() * sizeof(float);
    const std::size_t dsa_ckv_bytes = static_cast<std::size_t>(max_ctx_) * cfg_.kv_lora_rank * kv_elem_bytes;
    const std::size_t dsa_idx_bytes = static_cast<std::size_t>(max_ctx_) * cfg_.idx_key_dim * idx_elem_bytes;
    const std::size_t n_pools_cap = std::max<std::size_t>(1, static_cast<std::size_t>(max_ctx_ / cfg_.idx_kpool));
    const std::size_t dsa_pool_bytes = n_pools_cap * cfg_.idx_key_dim * idx_elem_bytes;

    for (int il = 0; il < cfg_.n_layers; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      auto& lw = layers_[static_cast<std::size_t>(il)];
      auto& st = states_[static_cast<std::size_t>(il)];
      lw.is_kda = cfg_.is_kda_layer(il);
      lw.is_dense_ffn = cfg_.is_dense_ffn_layer(il);
      lw.ff_exp = cfg_.n_ff_exp_of(il);

      lw.hc_attn.fn = upload_weight_matrix(set, p + "hc_attn_fn.weight");
      lw.hc_attn.base = upload_f32_tensor(set, p + "hc_attn_base.weight");
      lw.hc_attn.scale = upload_f32_tensor(set, p + "hc_attn_scale.weight");
      lw.attn_norm = upload_f32_tensor(set, p + "attn_norm.weight");

      if (lw.is_kda) {
        lw.attn_q = upload_weight_matrix(set, p + "attn_q.weight");
        lw.attn_k = upload_weight_matrix(set, p + "attn_k.weight");
        lw.attn_v = upload_weight_matrix(set, p + "attn_v.weight");
        lw.conv_q = upload_f32_tensor(set, p + "ssm_conv1d_q.weight");
        lw.conv_k = upload_f32_tensor(set, p + "ssm_conv1d_k.weight");
        lw.conv_v = upload_f32_tensor(set, p + "ssm_conv1d_v.weight");
        lw.ssm_f_a = upload_weight_matrix(set, p + "ssm_f_a.weight");
        lw.ssm_f_b = upload_weight_matrix(set, p + "ssm_f_b.weight");
        lw.ssm_dt_bias = upload_f32_tensor(set, p + "ssm_dt.bias");
        lw.ssm_a = upload_f32_tensor(set, p + "ssm_a");
        lw.ssm_beta = upload_weight_matrix(set, p + "ssm_beta.weight");
        lw.ssm_g_a = upload_weight_matrix(set, p + "ssm_g_a.weight");
        lw.ssm_g_b = upload_weight_matrix(set, p + "ssm_g_b.weight");
        lw.ssm_norm = upload_f32_tensor(set, p + "ssm_norm.weight");

        st.S = ingine::DeviceBuffer(kda_s_bytes);
        st.conv_q = ingine::DeviceBuffer(kda_conv_bytes);
        st.conv_k = ingine::DeviceBuffer(kda_conv_bytes);
        st.conv_v = ingine::DeviceBuffer(kda_conv_bytes);
        state_device_bytes_ += kda_s_bytes + 3 * kda_conv_bytes;
      } else {
        lw.attn_q_a = upload_weight_matrix(set, p + "attn_q_a.weight");
        lw.attn_q_a_norm = upload_f32_tensor(set, p + "attn_q_a_norm.weight");
        lw.attn_q_b = upload_weight_matrix(set, p + "attn_q_b.weight");
        lw.attn_kv_a_mqa = upload_weight_matrix(set, p + "attn_kv_a_mqa.weight");
        lw.attn_kv_a_norm = upload_f32_tensor(set, p + "attn_kv_a_norm.weight");
        lw.attn_k_b = upload_weight_matrix(set, p + "attn_k_b.weight");
        lw.attn_v_b = upload_weight_matrix(set, p + "attn_v_b.weight");
        lw.idx_q_b = upload_weight_matrix(set, p + "indexer.attn_q_b.weight");
        lw.idx_k = upload_weight_matrix(set, p + "indexer.attn_k.weight");
        lw.idx_k_norm_w = upload_f32_tensor(set, p + "indexer.k_norm.weight");
        lw.idx_k_norm_b = upload_f32_tensor(set, p + "indexer.k_norm.bias");
        lw.idx_gate = upload_weight_matrix(set, p + "indexer_compressor_gate.weight");
        lw.idx_ape = upload_f32_tensor(set, p + "indexer_compressor_ape.weight");
        lw.idx_proj = upload_weight_matrix(set, p + "indexer.proj.weight");

        st.c_kv = ingine::DeviceBuffer(dsa_ckv_bytes);
        st.ik = ingine::DeviceBuffer(dsa_idx_bytes);
        st.ig = ingine::DeviceBuffer(dsa_idx_bytes);
        st.pooled_k = ingine::DeviceBuffer(dsa_pool_bytes);
        state_device_bytes_ += dsa_ckv_bytes + 2 * dsa_idx_bytes + dsa_pool_bytes;
      }

      lw.attn_output = upload_weight_matrix(set, p + "attn_output.weight");
      lw.hc_ffn.fn = upload_weight_matrix(set, p + "hc_ffn_fn.weight");
      lw.hc_ffn.base = upload_f32_tensor(set, p + "hc_ffn_base.weight");
      lw.hc_ffn.scale = upload_f32_tensor(set, p + "hc_ffn_scale.weight");
      lw.ffn_norm = upload_f32_tensor(set, p + "ffn_norm.weight");

      if (lw.is_dense_ffn) {
        lw.ffn_gate = upload_weight_matrix(set, p + "ffn_gate.weight");
        lw.ffn_up = upload_weight_matrix(set, p + "ffn_up.weight");
        lw.ffn_down = upload_weight_matrix(set, p + "ffn_down.weight");
      } else {
        lw.ffn_gate_inp = upload_weight_matrix(set, p + "ffn_gate_inp.weight");
        lw.exp_probs_b = upload_f32_tensor(set, p + "exp_probs_b.bias");
        if (!quantized_weights_) {
          lw.ffn_gate_exps = upload_f32_tensor(set, p + "ffn_gate_exps.weight");
          lw.ffn_up_exps = upload_f32_tensor(set, p + "ffn_up_exps.weight");
          lw.ffn_down_exps = upload_f32_tensor(set, p + "ffn_down_exps.weight");
        }
        lw.ffn_gate_shexp = upload_weight_matrix(set, p + "ffn_gate_shexp.weight");
        lw.ffn_up_shexp = upload_weight_matrix(set, p + "ffn_up_shexp.weight");
        lw.ffn_down_shexp = upload_weight_matrix(set, p + "ffn_down_shexp.weight");
      }
    }

    if (quantized_weights_ && cfg_.num_moe_layers() > 0) {
      Glm5ExpertTierConfig effective_tier_cfg = rcfg_.tier_config;
      if (rcfg_.vram_budget_is_total) {
        const std::uint64_t kv_ws_guard =
            rcfg_.kv_workspace_reserve_bytes > 0 ? rcfg_.kv_workspace_reserve_bytes : (2ULL << 30);
        const std::uint64_t reserved = fixed_weights_device_bytes_ + state_device_bytes_ +
                                       effective_tier_cfg.lru_vram_budget_bytes + kv_ws_guard;
        if (effective_tier_cfg.hot_vram_budget_bytes == std::numeric_limits<std::uint64_t>::max()) {
          std::size_t free_b = 0, total_b = 0;
          if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const std::uint64_t guard = effective_tier_cfg.lru_vram_budget_bytes + kv_ws_guard;
            effective_tier_cfg.hot_vram_budget_bytes = (free_b > guard) ? (free_b - guard) : 0ULL;
          }
        } else {
          effective_tier_cfg.hot_vram_budget_bytes =
              (effective_tier_cfg.hot_vram_budget_bytes > reserved)
                  ? (effective_tier_cfg.hot_vram_budget_bytes - reserved)
                  : 0ULL;
        }
      }
      expert_tier_ = std::make_unique<Glm5ExpertTierManager>(cfg_, set, effective_tier_cfg);
    }

    reset();
    update_peak_device_bytes();
  } catch (...) {
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
    throw;
  }
}

Glm5CudaRunner::~Glm5CudaRunner() {
  int prev_dev = 0;
  bool restore_dev = false;
  if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id_) {
    if (cudaSetDevice(device_id_) == cudaSuccess) {
      restore_dev = true;
    }
  }
  release_scratch();
  expert_tier_.reset();
  if (stream_ != nullptr) {
    cudaStreamSynchronize(stream_);
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
  }
  if (restore_dev) {
    (void)cudaSetDevice(prev_dev);
  }
}

void Glm5CudaRunner::reset() {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  for (int il = 0; il < cfg_.n_layers; ++il) {
    auto& st = states_[static_cast<std::size_t>(il)];
    auto zero_buf = [&](ingine::DeviceBuffer& b) {
      if (b.bytes > 0) check_cuda_call(cudaMemsetAsync(b.p, 0, b.bytes, stream_), "cudaMemsetAsync state reset");
    };
    if (cfg_.is_kda_layer(il)) {
      zero_buf(st.S);
      zero_buf(st.conv_q);
      zero_buf(st.conv_k);
      zero_buf(st.conv_v);
    } else {
      zero_buf(st.c_kv);
      zero_buf(st.ik);
      zero_buf(st.ig);
      zero_buf(st.pooled_k);
    }
  }
  check_cuda_call(cudaStreamSynchronize(stream_), "cudaStreamSynchronize reset");
  committed_tokens_.clear();
}

void Glm5CudaRunner::release_scratch() {
  scratch_T_cap_ = 0;
  scratch_pool_cap_ = 0;
  scratch_logits_rows_cap_ = 0;
  scratch_device_bytes_ = 0;
  d_tokens_ = ingine::DeviceBuffer{};
  d_R_a_ = ingine::DeviceBuffer{};
  d_R_b_ = ingine::DeviceBuffer{};
  d_hc_flat_ = ingine::DeviceBuffer{};
  d_hc_mixes_ = ingine::DeviceBuffer{};
  d_hc_pre_ = ingine::DeviceBuffer{};
  d_hc_post_ = ingine::DeviceBuffer{};
  d_hc_comb_ = ingine::DeviceBuffer{};
  d_mixed_ = ingine::DeviceBuffer{};
  d_normed_ = ingine::DeviceBuffer{};
  d_block_out_ = ingine::DeviceBuffer{};
  d_q_proj_ = ingine::DeviceBuffer{};
  d_k_proj_ = ingine::DeviceBuffer{};
  d_v_proj_ = ingine::DeviceBuffer{};
  d_q_conv_ = ingine::DeviceBuffer{};
  d_k_conv_ = ingine::DeviceBuffer{};
  d_v_conv_ = ingine::DeviceBuffer{};
  d_fa_ = ingine::DeviceBuffer{};
  d_g1_ = ingine::DeviceBuffer{};
  d_beta_ = ingine::DeviceBuffer{};
  d_kda_o_ = ingine::DeviceBuffer{};
  d_ga_ = ingine::DeviceBuffer{};
  d_g2_ = ingine::DeviceBuffer{};
  d_kda_normed_ = ingine::DeviceBuffer{};
  d_qr_proj_ = ingine::DeviceBuffer{};
  d_qr_ = ingine::DeviceBuffer{};
  d_q_mla_ = ingine::DeviceBuffer{};
  d_kv_proj_ = ingine::DeviceBuffer{};
  d_kv_cmpr_ = ingine::DeviceBuffer{};
  d_q_abs_ = ingine::DeviceBuffer{};
  d_iq_ = ingine::DeviceBuffer{};
  d_ik_proj_ = ingine::DeviceBuffer{};
  d_ik_ = ingine::DeviceBuffer{};
  d_ig_ = ingine::DeviceBuffer{};
  d_idx_weights_ = ingine::DeviceBuffer{};
  d_idx_scores_ = ingine::DeviceBuffer{};
  d_pool_used_ = ingine::DeviceBuffer{};
  d_cell_counts_ = ingine::DeviceBuffer{};
  d_cell_indices_ = ingine::DeviceBuffer{};
  d_attn_logits_ = ingine::DeviceBuffer{};
  d_kqv_out_ = ingine::DeviceBuffer{};
  d_ffn_gate_ = ingine::DeviceBuffer{};
  d_ffn_up_ = ingine::DeviceBuffer{};
  d_ffn_act_ = ingine::DeviceBuffer{};
  d_moe_logits_ = ingine::DeviceBuffer{};
  d_moe_probs_ = ingine::DeviceBuffer{};
  d_moe_biased_ = ingine::DeviceBuffer{};
  d_topk_ids_ = ingine::DeviceBuffer{};
  d_topk_weights_ = ingine::DeviceBuffer{};
  d_exp_hidden_ = ingine::DeviceBuffer{};
  d_moe_out_ = ingine::DeviceBuffer{};
  d_shexp_out_ = ingine::DeviceBuffer{};
  d_logits_ = ingine::DeviceBuffer{};
}

void Glm5CudaRunner::ensure_scratch(int T, int total_pools, int logits_rows_needed) {
  const int need_T = std::max(scratch_T_cap_, T);
  const int need_pools = std::max(scratch_pool_cap_, std::max(1, total_pools));
  const int need_logits = std::max(scratch_logits_rows_cap_, std::max(1, logits_rows_needed));
  if (need_T <= scratch_T_cap_ && need_pools <= scratch_pool_cap_ && need_logits <= scratch_logits_rows_cap_) {
    return;
  }

  // Release previous scratch allocations after syncing the stream so growth never holds old+new VRAM simultaneously.
  check_cuda_call(cudaStreamSynchronize(stream_), "cudaStreamSynchronize before scratch realloc");
  release_scratch();

  try {
    scratch_T_cap_ = need_T;
    scratch_pool_cap_ = need_pools;
    scratch_logits_rows_cap_ = need_logits;
    scratch_device_bytes_ = 0;

    auto alloc_f32 = [&](std::size_t count) {
      ingine::DeviceBuffer b(count * sizeof(float));
      scratch_device_bytes_ += b.bytes;
      return b;
    };
    auto alloc_i32 = [&](std::size_t count) {
      ingine::DeviceBuffer b(count * sizeof(std::int32_t));
      scratch_device_bytes_ += b.bytes;
      return b;
    };
    auto alloc_u8 = [&](std::size_t count) {
      ingine::DeviceBuffer b(count);
      scratch_device_bytes_ += b.bytes;
      return b;
    };

    const std::size_t t_sz = static_cast<std::size_t>(scratch_T_cap_);
    const std::size_t H = static_cast<std::size_t>(cfg_.n_embd);
    const std::size_t hc = static_cast<std::size_t>(cfg_.hc_mult);
    const std::size_t d_inner = static_cast<std::size_t>(cfg_.kda_inner_dim());
    const std::size_t ff_sh =
        static_cast<std::size_t>(max_ff_exp_) * static_cast<std::size_t>(std::max(1, cfg_.n_expert_shared));
    const std::size_t dense_or_sh = std::max<std::size_t>(static_cast<std::size_t>(cfg_.n_ff), ff_sh);

    d_tokens_ = alloc_i32(t_sz);
    d_R_a_ = alloc_f32(t_sz * hc * H);
    d_R_b_ = alloc_f32(t_sz * hc * H);
    d_hc_flat_ = alloc_f32(t_sz * hc * H);
    d_hc_mixes_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.hc_mix_dim()));
    d_hc_pre_ = alloc_f32(t_sz * hc);
    d_hc_post_ = alloc_f32(t_sz * hc);
    d_hc_comb_ = alloc_f32(t_sz * hc * hc);
    d_mixed_ = alloc_f32(t_sz * H);
    d_normed_ = alloc_f32(t_sz * H);
    d_block_out_ = alloc_f32(t_sz * H);

    d_q_proj_ = alloc_f32(t_sz * d_inner);
    d_k_proj_ = alloc_f32(t_sz * d_inner);
    d_v_proj_ = alloc_f32(t_sz * d_inner);
    d_q_conv_ = alloc_f32(t_sz * d_inner);
    d_k_conv_ = alloc_f32(t_sz * d_inner);
    d_v_conv_ = alloc_f32(t_sz * d_inner);
    d_fa_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.kda_head_dim));
    d_g1_ = alloc_f32(t_sz * d_inner);
    d_beta_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.kda_num_heads));
    d_kda_o_ = alloc_f32(t_sz * d_inner);
    d_ga_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.kda_head_dim));
    d_g2_ = alloc_f32(t_sz * d_inner);
    d_kda_normed_ = alloc_f32(t_sz * d_inner);

    d_qr_proj_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.q_lora_rank));
    d_qr_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.q_lora_rank));
    d_q_mla_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.n_head) * static_cast<std::size_t>(cfg_.qk_nope_head_dim));
    d_kv_proj_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.kv_lora_rank));
    d_kv_cmpr_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.kv_lora_rank));
    d_q_abs_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.n_head) * static_cast<std::size_t>(cfg_.kv_lora_rank));
    d_iq_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.idx_n_head) * static_cast<std::size_t>(cfg_.idx_key_dim));
    d_ik_proj_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.idx_key_dim));
    d_ik_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.idx_key_dim));
    d_ig_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.idx_key_dim));
    d_idx_weights_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.idx_n_head));
    d_idx_scores_ = alloc_f32(t_sz * static_cast<std::size_t>(scratch_pool_cap_));
    d_pool_used_ = alloc_u8(t_sz * static_cast<std::size_t>(scratch_pool_cap_));
    d_cell_counts_ = alloc_i32(t_sz);
    d_cell_indices_ = alloc_i32(t_sz * static_cast<std::size_t>(max_cells_));
    d_attn_logits_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.n_head) * static_cast<std::size_t>(max_cells_));
    d_kqv_out_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.n_head) * static_cast<std::size_t>(cfg_.v_head_dim));

    d_ffn_gate_ = alloc_f32(t_sz * dense_or_sh);
    d_ffn_up_ = alloc_f32(t_sz * dense_or_sh);
    d_ffn_act_ = alloc_f32(t_sz * dense_or_sh);
    d_moe_logits_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.n_expert));
    d_moe_probs_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.n_expert));
    d_moe_biased_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.n_expert));
    d_topk_ids_ = alloc_i32(t_sz * static_cast<std::size_t>(cfg_.n_expert_used));
    d_topk_weights_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.n_expert_used));
    d_exp_hidden_ = alloc_f32(t_sz * static_cast<std::size_t>(cfg_.n_expert_used) * static_cast<std::size_t>(max_ff_exp_));
    d_moe_out_ = alloc_f32(t_sz * H);
    d_shexp_out_ = alloc_f32(t_sz * H);
    d_logits_ = alloc_f32(static_cast<std::size_t>(scratch_logits_rows_cap_) * static_cast<std::size_t>(cfg_.vocab_size));
    const std::uint64_t expected_scratch_bytes =
        compute_glm5_scratch_bytes(cfg_, scratch_T_cap_, scratch_pool_cap_, scratch_logits_rows_cap_);
    if (scratch_device_bytes_ != expected_scratch_bytes) {
      throw std::logic_error("Glm5CudaRunner::ensure_scratch: actual scratch bytes (" +
                             std::to_string(scratch_device_bytes_) + ") != planned scratch bytes (" +
                             std::to_string(expected_scratch_bytes) + ")");
    }
    update_peak_device_bytes();
  } catch (...) {
    release_scratch();
    throw;
  }
}

std::vector<float> Glm5CudaRunner::forward_chunk(std::span<const std::int32_t> tokens, Glm5ForwardTrace* trace,
                                                 const Glm5RouteOverrideSpec* route_overrides) {
  return forward_chunk_impl(tokens, false, true, trace, route_overrides);
}

std::vector<float> Glm5CudaRunner::forward_chunk_last_logits(std::span<const std::int32_t> tokens) {
  return forward_chunk_impl(tokens, true, true, nullptr, nullptr);
}

void Glm5CudaRunner::forward_chunk_no_logits(std::span<const std::int32_t> tokens) {
  (void)forward_chunk_impl(tokens, true, false, nullptr, nullptr);
}

Glm5SharedRouterResult Glm5CudaRunner::eval_router_on_shared_ffn_norm(std::span<const float> shared_ffn_norm,
                                                                      int probes) {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  const int n_moe = cfg_.n_layers - cfg_.n_layer_dense_lead;
  if (probes <= 0 || n_moe <= 0) {
    throw std::invalid_argument("Glm5CudaRunner::eval_router_on_shared_ffn_norm: probes and n_moe must be positive");
  }
  const int H = cfg_.n_embd;
  const int ne = cfg_.n_expert;
  const int k_used = cfg_.n_expert_used;
  const std::size_t expected =
      static_cast<std::size_t>(probes) * static_cast<std::size_t>(n_moe) * static_cast<std::size_t>(H);
  if (shared_ffn_norm.size() != expected) {
    throw std::invalid_argument("Glm5CudaRunner::eval_router_on_shared_ffn_norm: shared_ffn_norm size mismatch");
  }
  ensure_scratch(probes, 0, 1);

  auto run_linear = [&](const QuantDeviceTensor& w, const float* x, float* y, int rows, int out_dim, int in_dim) {
    if (!quantized_weights_ || w.type_id == 0u) {
      glm5_cuda_linear_f32(static_cast<const float*>(w.buf.p), x, y, rows, out_dim, in_dim, stream_);
    } else {
      glm5_cuda_linear_quant(w.type_id, w.buf.p, x, y, rows, out_dim, in_dim, stream_);
    }
  };

  Glm5SharedRouterResult out;
  out.probes = probes;
  out.n_moe = n_moe;
  out.n_expert = ne;
  out.k_used = k_used;
  out.dense_lead_layers = cfg_.n_layer_dense_lead;
  const std::size_t total_score_elems =
      static_cast<std::size_t>(probes) * static_cast<std::size_t>(n_moe) * static_cast<std::size_t>(ne);
  const std::size_t total_topk_elems =
      static_cast<std::size_t>(probes) * static_cast<std::size_t>(n_moe) * static_cast<std::size_t>(k_used);
  out.logits.assign(total_score_elems, 0.0f);
  out.probs.assign(total_score_elems, 0.0f);
  out.biased_scores.assign(total_score_elems, 0.0f);
  out.topk_ids.assign(total_topk_elems, -1);
  out.topk_weights.assign(total_topk_elems, 0.0f);

  std::vector<float> layer_x(static_cast<std::size_t>(probes) * static_cast<std::size_t>(H));
  for (int m = 0; m < n_moe; ++m) {
    const int il = cfg_.n_layer_dense_lead + m;
    const auto& lw = layers_[static_cast<std::size_t>(il)];
    for (int pos = 0; pos < probes; ++pos) {
      const std::size_t src_off = (static_cast<std::size_t>(pos) * n_moe + static_cast<std::size_t>(m)) * H;
      std::copy_n(shared_ffn_norm.data() + src_off, H, layer_x.data() + static_cast<std::size_t>(pos) * H);
    }
    check_cuda_call(cudaMemcpyAsync(d_normed_.p, layer_x.data(), layer_x.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_),
                    "eval_router_on_shared_ffn_norm H2D");
    run_linear(lw.ffn_gate_inp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_moe_logits_.p), probes,
               ne, H);
    glm5_cuda_moe_route(static_cast<const float*>(d_moe_logits_.p), static_cast<const float*>(lw.exp_probs_b.p),
                        static_cast<float*>(d_moe_probs_.p), static_cast<float*>(d_moe_biased_.p),
                        static_cast<std::int32_t*>(d_topk_ids_.p), static_cast<float*>(d_topk_weights_.p), probes, ne,
                        k_used, cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream_);
    const auto l_logits = download_f32(d_moe_logits_, static_cast<std::size_t>(probes) * ne, stream_);
    const auto l_probs = download_f32(d_moe_probs_, static_cast<std::size_t>(probes) * ne, stream_);
    const auto l_biased = download_f32(d_moe_biased_, static_cast<std::size_t>(probes) * ne, stream_);
    const auto l_topk = download_i32(d_topk_ids_, static_cast<std::size_t>(probes) * k_used, stream_);
    const auto l_weights = download_f32(d_topk_weights_, static_cast<std::size_t>(probes) * k_used, stream_);
    for (int pos = 0; pos < probes; ++pos) {
      const std::size_t sc_dst = (static_cast<std::size_t>(pos) * n_moe + static_cast<std::size_t>(m)) * ne;
      const std::size_t tk_dst = (static_cast<std::size_t>(pos) * n_moe + static_cast<std::size_t>(m)) * k_used;
      std::copy_n(l_logits.data() + static_cast<std::size_t>(pos) * ne, ne, out.logits.data() + sc_dst);
      std::copy_n(l_probs.data() + static_cast<std::size_t>(pos) * ne, ne, out.probs.data() + sc_dst);
      std::copy_n(l_biased.data() + static_cast<std::size_t>(pos) * ne, ne, out.biased_scores.data() + sc_dst);
      std::copy_n(l_topk.data() + static_cast<std::size_t>(pos) * k_used, k_used, out.topk_ids.data() + tk_dst);
      std::copy_n(l_weights.data() + static_cast<std::size_t>(pos) * k_used, k_used, out.topk_weights.data() + tk_dst);
    }
  }
  return out;
}

std::vector<float> Glm5CudaRunner::forward_chunk_impl(std::span<const std::int32_t> tokens, bool last_token_only,
                                                      bool compute_logits, Glm5ForwardTrace* trace,
                                                      const Glm5RouteOverrideSpec* route_overrides) {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  if (tokens.empty()) {
    throw std::invalid_argument("Glm5CudaRunner::forward_chunk: tokens cannot be empty");
  }
  const int pos0 = static_cast<int>(committed_tokens_.size());
  const int T = static_cast<int>(tokens.size());
  if (pos0 + T > max_ctx_) {
    throw std::invalid_argument("Glm5CudaRunner::forward_chunk: total tokens exceed max_ctx");
  }
  for (std::int32_t tok : tokens) {
    if (tok < 0 || tok >= cfg_.vocab_size) {
      throw std::out_of_range("Glm5CudaRunner::forward_chunk: token id out of vocab");
    }
  }

  if (expert_tier_ != nullptr) {
    expert_tier_->ensure_ready();
  }
  const int total_pools = (pos0 + T) / cfg_.idx_kpool;
  const int out_rows = !compute_logits ? 0 : (last_token_only ? 1 : T);
  ensure_scratch(T, total_pools, std::max(1, out_rows));

  const int H = cfg_.n_embd;
  const int hc = cfg_.hc_mult;
  const int hc_mix = cfg_.hc_mix_dim();
  const int d_inner = cfg_.kda_inner_dim();
  const int nh_kda = cfg_.kda_num_heads;
  const int dk = cfg_.kda_head_dim;

  auto run_linear = [&](const QuantDeviceTensor& w, const float* x, float* y, int rows, int out_dim, int in_dim) {
    if (!quantized_weights_ || w.type_id == 0u) {
      glm5_cuda_linear_f32(static_cast<const float*>(w.buf.p), x, y, rows, out_dim, in_dim, stream_);
    } else {
      glm5_cuda_linear_quant(w.type_id, w.buf.p, x, y, rows, out_dim, in_dim, stream_);
    }
  };

  auto maybe_record = [&](const std::string& key, const ingine::DeviceBuffer& buf, std::size_t count) {
    if (trace != nullptr) trace->seams[key] = download_f32(buf, count, stream_);
  };
  auto maybe_record_i32 = [&](const std::string& key, const ingine::DeviceBuffer& buf, std::size_t count) {
    if (trace != nullptr) trace->int_seams[key] = download_i32(buf, count, stream_);
  };

  check_cuda_call(cudaMemcpyAsync(d_tokens_.p, tokens.data(), static_cast<std::size_t>(T) * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice, stream_),
                  "cudaMemcpyAsync d_tokens");
  if (!quantized_weights_ || token_embd_.type_id == 0u) {
    glm5_cuda_embed_hc_init(static_cast<const float*>(token_embd_.buf.p),
                            static_cast<const std::int32_t*>(d_tokens_.p), static_cast<float*>(d_R_a_.p), T, hc, H,
                            stream_);
  } else {
    glm5_cuda_embed_hc_init_quant(token_embd_.type_id, token_embd_.buf.p,
                                  static_cast<const std::int32_t*>(d_tokens_.p), static_cast<float*>(d_R_a_.p), T, hc,
                                  H, stream_);
  }
  maybe_record("hc_init", d_R_a_, static_cast<std::size_t>(T) * hc * H);

  ingine::DeviceBuffer* R_cur = &d_R_a_;
  ingine::DeviceBuffer* R_next = &d_R_b_;

  auto run_hc_pre_dev = [&](const HcHalfWeights& hw, int il, const std::string& half) {
    glm5_cuda_rmsnorm(static_cast<const float*>(R_cur->p), nullptr, static_cast<float*>(d_hc_flat_.p), hc * H, T,
                      cfg_.norm_rms_eps, stream_);
    run_linear(hw.fn, static_cast<const float*>(d_hc_flat_.p), static_cast<float*>(d_hc_mixes_.p), T, hc_mix, hc * H);
    maybe_record("hc_mixes_" + half + "-" + std::to_string(il), d_hc_mixes_, static_cast<std::size_t>(T) * hc_mix);

    glm5_cuda_hc_pre_params(static_cast<const float*>(d_hc_mixes_.p), static_cast<const float*>(hw.scale.p),
                            static_cast<const float*>(hw.base.p), static_cast<float*>(d_hc_pre_.p),
                            static_cast<float*>(d_hc_post_.p), static_cast<float*>(d_hc_comb_.p), T, hc,
                            cfg_.hc_sinkhorn_iters, cfg_.hc_eps, stream_);
    glm5_cuda_hc_mix_input(static_cast<const float*>(R_cur->p), static_cast<const float*>(d_hc_pre_.p),
                           static_cast<float*>(d_mixed_.p), T, hc, H, stream_);
    maybe_record("hc_pre_" + half + "-" + std::to_string(il), d_hc_pre_, static_cast<std::size_t>(T) * hc);
    maybe_record("hc_post_" + half + "-" + std::to_string(il), d_hc_post_, static_cast<std::size_t>(T) * hc);
    maybe_record("hc_comb_" + half + "-" + std::to_string(il), d_hc_comb_, static_cast<std::size_t>(T) * hc * hc);
  };

  for (int il = 0; il < cfg_.n_layers; ++il) {
    const auto& lw = layers_[static_cast<std::size_t>(il)];
    auto& st = states_[static_cast<std::size_t>(il)];

    run_hc_pre_dev(lw.hc_attn, il, "attn");
    glm5_cuda_rmsnorm(static_cast<const float*>(d_mixed_.p), static_cast<const float*>(lw.attn_norm.p),
                      static_cast<float*>(d_normed_.p), H, T, cfg_.norm_rms_eps, stream_);
    maybe_record("attn_norm-" + std::to_string(il), d_normed_, static_cast<std::size_t>(T) * H);

    if (lw.is_kda) {
      run_linear(lw.attn_q, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_q_proj_.p), T, d_inner, H);
      run_linear(lw.attn_k, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_k_proj_.p), T, d_inner, H);
      run_linear(lw.attn_v, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_v_proj_.p), T, d_inner, H);
      glm5_cuda_conv1d_silu_stateful(static_cast<const float*>(d_q_proj_.p), static_cast<const float*>(lw.conv_q.p),
                                      static_cast<float*>(st.conv_q.p), static_cast<float*>(d_q_conv_.p), T, d_inner,
                                      cfg_.ssm_d_conv, stream_);
      glm5_cuda_conv1d_silu_stateful(static_cast<const float*>(d_k_proj_.p), static_cast<const float*>(lw.conv_k.p),
                                      static_cast<float*>(st.conv_k.p), static_cast<float*>(d_k_conv_.p), T, d_inner,
                                      cfg_.ssm_d_conv, stream_);
      glm5_cuda_conv1d_silu_stateful(static_cast<const float*>(d_v_proj_.p), static_cast<const float*>(lw.conv_v.p),
                                      static_cast<float*>(st.conv_v.p), static_cast<float*>(d_v_conv_.p), T, d_inner,
                                      cfg_.ssm_d_conv, stream_);
      maybe_record("kda_q_conv-" + std::to_string(il), d_q_conv_, static_cast<std::size_t>(T) * d_inner);
      maybe_record("kda_k_conv-" + std::to_string(il), d_k_conv_, static_cast<std::size_t>(T) * d_inner);
      maybe_record("kda_v_conv-" + std::to_string(il), d_v_conv_, static_cast<std::size_t>(T) * d_inner);

      run_linear(lw.ssm_f_a, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_fa_.p), T, dk, H);
      run_linear(lw.ssm_f_b, static_cast<const float*>(d_fa_.p), static_cast<float*>(d_g1_.p), T, d_inner, dk);
      glm5_cuda_kda_g1(static_cast<const float*>(d_g1_.p), static_cast<const float*>(lw.ssm_dt_bias.p),
                       static_cast<const float*>(lw.ssm_a.p), static_cast<float*>(d_g1_.p), T, nh_kda, dk,
                       cfg_.kda_gate_lower_bound, stream_);
      maybe_record("kda_g1-" + std::to_string(il), d_g1_, static_cast<std::size_t>(T) * d_inner);

      run_linear(lw.ssm_beta, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_beta_.p), T, nh_kda, H);
      glm5_cuda_sigmoid_inplace(static_cast<float*>(d_beta_.p), T * nh_kda, stream_);
      maybe_record("kda_beta-" + std::to_string(il), d_beta_, static_cast<std::size_t>(T) * nh_kda);

      glm5_cuda_l2norm_rows_inplace(static_cast<float*>(d_q_conv_.p), dk, T * nh_kda, 1e-6f, stream_);
      glm5_cuda_l2norm_rows_inplace(static_cast<float*>(d_k_conv_.p), dk, T * nh_kda, 1e-6f, stream_);

      glm5_cuda_kda_scan_stateful(static_cast<const float*>(d_q_conv_.p), static_cast<const float*>(d_k_conv_.p),
                                  static_cast<const float*>(d_v_conv_.p), static_cast<const float*>(d_g1_.p),
                                  static_cast<const float*>(d_beta_.p), static_cast<float*>(st.S.p),
                                  static_cast<float*>(d_kda_o_.p), T, nh_kda, dk, stream_);
      maybe_record("kda_scan_out-" + std::to_string(il), d_kda_o_, static_cast<std::size_t>(T) * d_inner);

      run_linear(lw.ssm_g_a, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ga_.p), T, dk, H);
      run_linear(lw.ssm_g_b, static_cast<const float*>(d_ga_.p), static_cast<float*>(d_g2_.p), T, d_inner, dk);
      maybe_record("kda_g2-" + std::to_string(il), d_g2_, static_cast<std::size_t>(T) * d_inner);

      glm5_cuda_rmsnorm(static_cast<const float*>(d_kda_o_.p), static_cast<const float*>(lw.ssm_norm.p),
                        static_cast<float*>(d_kda_normed_.p), dk, T * nh_kda, cfg_.norm_rms_eps, stream_);
      maybe_record("kda_normed-" + std::to_string(il), d_kda_normed_, static_cast<std::size_t>(T) * d_inner);

      glm5_cuda_mul_sigmoid_inplace(static_cast<float*>(d_kda_normed_.p), static_cast<const float*>(d_g2_.p),
                                    T * d_inner, stream_);
      run_linear(lw.attn_output, static_cast<const float*>(d_kda_normed_.p), static_cast<float*>(d_block_out_.p), T, H,
                 d_inner);
      maybe_record("kda_out-" + std::to_string(il), d_block_out_, static_cast<std::size_t>(T) * H);
    } else {
      run_linear(lw.attn_q_a, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_qr_proj_.p), T,
                 cfg_.q_lora_rank, H);
      glm5_cuda_rmsnorm(static_cast<const float*>(d_qr_proj_.p), static_cast<const float*>(lw.attn_q_a_norm.p),
                        static_cast<float*>(d_qr_.p), cfg_.q_lora_rank, T, cfg_.norm_rms_eps, stream_);
      maybe_record("q_resid-" + std::to_string(il), d_qr_, static_cast<std::size_t>(T) * cfg_.q_lora_rank);

      run_linear(lw.attn_q_b, static_cast<const float*>(d_qr_.p), static_cast<float*>(d_q_mla_.p), T,
                 cfg_.n_head * cfg_.qk_nope_head_dim, cfg_.q_lora_rank);

      run_linear(lw.attn_kv_a_mqa, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_kv_proj_.p), T,
                 cfg_.kv_lora_rank, H);
      glm5_cuda_rmsnorm(static_cast<const float*>(d_kv_proj_.p), static_cast<const float*>(lw.attn_kv_a_norm.p),
                        static_cast<float*>(d_kv_cmpr_.p), cfg_.kv_lora_rank, T, cfg_.norm_rms_eps, stream_);
      maybe_record("kv_cmpr-" + std::to_string(il), d_kv_cmpr_, static_cast<std::size_t>(T) * cfg_.kv_lora_rank);

      if (!quantized_weights_ || lw.attn_k_b.type_id == 0u) {
        glm5_cuda_mla_absorb_q(static_cast<const float*>(lw.attn_k_b.buf.p), static_cast<const float*>(d_q_mla_.p),
                               static_cast<float*>(d_q_abs_.p), T, cfg_.n_head, cfg_.kv_lora_rank,
                               cfg_.qk_nope_head_dim, stream_);
      } else {
        glm5_cuda_mla_absorb_q_quant(lw.attn_k_b.type_id, lw.attn_k_b.buf.p, static_cast<const float*>(d_q_mla_.p),
                                     static_cast<float*>(d_q_abs_.p), T, cfg_.n_head, cfg_.kv_lora_rank,
                                     cfg_.qk_nope_head_dim, stream_);
      }
      maybe_record("q_absorbed-" + std::to_string(il), d_q_abs_,
                   static_cast<std::size_t>(T) * cfg_.n_head * cfg_.kv_lora_rank);

      run_linear(lw.idx_q_b, static_cast<const float*>(d_qr_.p), static_cast<float*>(d_iq_.p), T,
                 cfg_.idx_n_head * cfg_.idx_key_dim, cfg_.q_lora_rank);
      run_linear(lw.idx_k, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ik_proj_.p), T,
                 cfg_.idx_key_dim, H);
      glm5_cuda_layernorm(static_cast<const float*>(d_ik_proj_.p), static_cast<const float*>(lw.idx_k_norm_w.p),
                          static_cast<const float*>(lw.idx_k_norm_b.p), static_cast<float*>(d_ik_.p),
                          cfg_.idx_key_dim, T, cfg_.norm_eps, stream_);
      run_linear(lw.idx_gate, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ig_.p), T,
                 cfg_.idx_key_dim, H);
      maybe_record("indexer_q-" + std::to_string(il), d_iq_,
                   static_cast<std::size_t>(T) * cfg_.idx_n_head * cfg_.idx_key_dim);
      maybe_record("indexer_k-" + std::to_string(il), d_ik_, static_cast<std::size_t>(T) * cfg_.idx_key_dim);
      maybe_record("indexer_gate-" + std::to_string(il), d_ig_, static_cast<std::size_t>(T) * cfg_.idx_key_dim);

      const bool use_fp32_dsa_path =
          (!quantized_weights_ && kv_storage_ == Glm5DsaStorageFormat::FP32 &&
           indexer_storage_ == Glm5DsaStorageFormat::FP32);

      const int first_pool = pos0 / cfg_.idx_kpool;
      const int n_new_pools = total_pools - first_pool;

      if (use_fp32_dsa_path) {
        glm5_cuda_dsa_append_cache(static_cast<const float*>(d_kv_cmpr_.p), static_cast<const float*>(d_ik_.p),
                                   static_cast<const float*>(d_ig_.p), static_cast<float*>(st.c_kv.p),
                                   static_cast<float*>(st.ik.p), static_cast<float*>(st.ig.p), pos0, T,
                                   cfg_.kv_lora_rank, cfg_.idx_key_dim, stream_);
        glm5_cuda_dsa_pool_keys(static_cast<const float*>(st.ik.p), static_cast<const float*>(st.ig.p),
                                static_cast<const float*>(lw.idx_ape.p), static_cast<float*>(st.pooled_k.p), first_pool,
                                n_new_pools, cfg_.idx_kpool, cfg_.idx_key_dim, stream_);
        if (total_pools > 0) {
          maybe_record("indexer_pool_k-" + std::to_string(il), st.pooled_k,
                       static_cast<std::size_t>(total_pools) * cfg_.idx_key_dim);
        }
      } else {
        glm5_cuda_dsa_append_cache_typed(static_cast<const float*>(d_kv_cmpr_.p), static_cast<const float*>(d_ik_.p),
                                         static_cast<const float*>(d_ig_.p), st.c_kv.p, st.ik.p, st.ig.p, kv_storage_,
                                         indexer_storage_, pos0, T, cfg_.kv_lora_rank, cfg_.idx_key_dim, stream_);
        glm5_cuda_dsa_pool_keys_typed(st.ik.p, st.ig.p, indexer_storage_, static_cast<const float*>(lw.idx_ape.p),
                                      st.pooled_k.p, first_pool, n_new_pools, cfg_.idx_kpool, cfg_.idx_key_dim,
                                      stream_);
      }

      run_linear(lw.idx_proj, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_idx_weights_.p), T,
                 cfg_.idx_n_head, H);
      const float w_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.idx_key_dim * cfg_.idx_n_head));
      glm5_cuda_dsa_scale_weights(static_cast<float*>(d_idx_weights_.p), T * cfg_.idx_n_head, w_scale, stream_);
      maybe_record("indexer_weights-" + std::to_string(il), d_idx_weights_,
                   static_cast<std::size_t>(T) * cfg_.idx_n_head);

      const float* scores_ptr = (total_pools > 0) ? static_cast<const float*>(d_idx_scores_.p) : nullptr;
      std::uint8_t* used_ptr = (total_pools > 0) ? static_cast<std::uint8_t*>(d_pool_used_.p) : nullptr;
      if (total_pools > 0) {
        if (use_fp32_dsa_path) {
          glm5_cuda_dsa_score_pools(static_cast<const float*>(d_iq_.p), static_cast<const float*>(st.pooled_k.p),
                                    static_cast<const float*>(d_idx_weights_.p), static_cast<float*>(d_idx_scores_.p),
                                    T, total_pools, cfg_.idx_n_head, cfg_.idx_key_dim, stream_);
        } else {
          glm5_cuda_dsa_score_pools_typed(static_cast<const float*>(d_iq_.p), st.pooled_k.p, indexer_storage_,
                                          static_cast<const float*>(d_idx_weights_.p),
                                          static_cast<float*>(d_idx_scores_.p), T, total_pools, cfg_.idx_n_head,
                                          cfg_.idx_key_dim, stream_);
        }
        maybe_record("indexer_score-" + std::to_string(il), d_idx_scores_,
                     static_cast<std::size_t>(T) * static_cast<std::size_t>(total_pools));
      }

      glm5_cuda_dsa_select_cells(scores_ptr, used_ptr, static_cast<std::int32_t*>(d_cell_counts_.p),
                                 static_cast<std::int32_t*>(d_cell_indices_.p), pos0, T, total_pools, cfg_.idx_kpool,
                                 cfg_.idx_top_k, cfg_.idx_kpool_select_tail, max_cells_, stream_);
      if (use_fp32_dsa_path) {
        glm5_cuda_mla_sparse_attn(static_cast<const float*>(d_q_abs_.p), static_cast<const float*>(st.c_kv.p),
                                  static_cast<const float*>(lw.attn_v_b.buf.p),
                                  static_cast<const std::int32_t*>(d_cell_counts_.p),
                                  static_cast<const std::int32_t*>(d_cell_indices_.p),
                                  static_cast<float*>(d_attn_logits_.p), static_cast<float*>(d_kqv_out_.p), T,
                                  cfg_.n_head, cfg_.kv_lora_rank, cfg_.qk_nope_head_dim, cfg_.v_head_dim, max_cells_,
                                  stream_);
      } else {
        glm5_cuda_mla_sparse_attn_quant(static_cast<const float*>(d_q_abs_.p), st.c_kv.p, kv_storage_,
                                        lw.attn_v_b.type_id, lw.attn_v_b.buf.p,
                                        static_cast<const std::int32_t*>(d_cell_counts_.p),
                                        static_cast<const std::int32_t*>(d_cell_indices_.p),
                                        static_cast<float*>(d_attn_logits_.p), static_cast<float*>(d_kqv_out_.p), T,
                                        cfg_.n_head, cfg_.kv_lora_rank, cfg_.qk_nope_head_dim, cfg_.v_head_dim,
                                        max_cells_, stream_);
      }
      maybe_record("kqv_out-" + std::to_string(il), d_kqv_out_,
                   static_cast<std::size_t>(T) * cfg_.n_head * cfg_.v_head_dim);

      run_linear(lw.attn_output, static_cast<const float*>(d_kqv_out_.p), static_cast<float*>(d_block_out_.p), T, H,
                 cfg_.n_head * cfg_.v_head_dim);
      maybe_record("attn_out-" + std::to_string(il), d_block_out_, static_cast<std::size_t>(T) * H);
    }

    glm5_cuda_hc_post(static_cast<const float*>(d_block_out_.p), static_cast<const float*>(R_cur->p),
                      static_cast<const float*>(d_hc_post_.p), static_cast<const float*>(d_hc_comb_.p),
                      static_cast<float*>(R_next->p), T, hc, H, stream_);
    std::swap(R_cur, R_next);
    maybe_record("hc_attn_post-" + std::to_string(il), *R_cur, static_cast<std::size_t>(T) * hc * H);

    run_hc_pre_dev(lw.hc_ffn, il, "ffn");
    glm5_cuda_rmsnorm(static_cast<const float*>(d_mixed_.p), static_cast<const float*>(lw.ffn_norm.p),
                      static_cast<float*>(d_normed_.p), H, T, cfg_.norm_rms_eps, stream_);
    maybe_record("ffn_norm-" + std::to_string(il), d_normed_, static_cast<std::size_t>(T) * H);

    if (lw.is_dense_ffn) {
      run_linear(lw.ffn_gate, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_gate_.p), T, cfg_.n_ff,
                 H);
      run_linear(lw.ffn_up, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_up_.p), T, cfg_.n_ff, H);
      glm5_cuda_swiglu_clamp(static_cast<const float*>(d_ffn_gate_.p), static_cast<const float*>(d_ffn_up_.p),
                             static_cast<float*>(d_ffn_act_.p), T * cfg_.n_ff, cfg_.swiglu_limit_shexp, stream_);
      run_linear(lw.ffn_down, static_cast<const float*>(d_ffn_act_.p), static_cast<float*>(d_block_out_.p), T, H,
                 cfg_.n_ff);
      maybe_record("ffn_out-" + std::to_string(il), d_block_out_, static_cast<std::size_t>(T) * H);
    } else {
      run_linear(lw.ffn_gate_inp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_moe_logits_.p), T,
                 cfg_.n_expert, H);
      glm5_cuda_moe_route(static_cast<const float*>(d_moe_logits_.p), static_cast<const float*>(lw.exp_probs_b.p),
                          static_cast<float*>(d_moe_probs_.p), static_cast<float*>(d_moe_biased_.p),
                          static_cast<std::int32_t*>(d_topk_ids_.p), static_cast<float*>(d_topk_weights_.p), T,
                          cfg_.n_expert, cfg_.n_expert_used, cfg_.expert_weights_norm, cfg_.expert_weights_scale,
                          stream_);
      if (route_overrides != nullptr && !route_overrides->empty()) {
        const int ne = cfg_.n_expert;
        const int ku = cfg_.n_expert_used;
        for (int t = 0; t < T; ++t) {
          const int gpos = pos0 + t;
          const Glm5RouteOverrideEntry* ov = route_overrides->find(il, gpos);
          if (ov == nullptr) continue;
          if (static_cast<int>(ov->topk_ids.size()) != ku) {
            throw std::invalid_argument("Glm5CudaRunner: route override topk_ids size mismatch at L" +
                                        std::to_string(il) + "/pos" + std::to_string(gpos));
          }
          std::vector<std::int32_t> oracle_sorted = ov->topk_ids;
          std::sort(oracle_sorted.begin(), oracle_sorted.end());
          if (std::adjacent_find(oracle_sorted.begin(), oracle_sorted.end()) != oracle_sorted.end()) {
            throw std::invalid_argument("Glm5CudaRunner: duplicate expert id in route override at L" +
                                        std::to_string(il) + "/pos" + std::to_string(gpos));
          }
          for (std::int32_t eid : ov->topk_ids) {
            if (eid < 0 || eid >= ne) {
              throw std::out_of_range("Glm5CudaRunner: route override expert id out of range");
            }
          }
          if (!ov->expected_native_only_ids.empty() || !ov->expected_oracle_only_ids.empty()) {
            std::vector<std::int32_t> nat_row(static_cast<std::size_t>(ku));
            check_cuda_call(cudaMemcpyAsync(nat_row.data(),
                                            static_cast<const std::int32_t*>(d_topk_ids_.p) +
                                                static_cast<std::size_t>(t) * ku,
                                            static_cast<std::size_t>(ku) * sizeof(std::int32_t),
                                            cudaMemcpyDeviceToHost, stream_),
                            "route override D2H native topk");
            check_cuda_call(cudaStreamSynchronize(stream_), "route override sync native topk");
            std::sort(nat_row.begin(), nat_row.end());
            std::vector<std::int32_t> got_nat_only;
            std::vector<std::int32_t> got_ora_only;
            std::set_difference(nat_row.begin(), nat_row.end(), oracle_sorted.begin(), oracle_sorted.end(),
                                std::back_inserter(got_nat_only));
            std::set_difference(oracle_sorted.begin(), oracle_sorted.end(), nat_row.begin(), nat_row.end(),
                                std::back_inserter(got_ora_only));
            std::vector<std::int32_t> exp_nat_only = ov->expected_native_only_ids;
            std::vector<std::int32_t> exp_ora_only = ov->expected_oracle_only_ids;
            std::sort(exp_nat_only.begin(), exp_nat_only.end());
            std::sort(exp_ora_only.begin(), exp_ora_only.end());
            if (got_nat_only != exp_nat_only || got_ora_only != exp_ora_only) {
              throw std::runtime_error(
                  "Glm5CudaRunner: route override native-only/oracle-only expert set mismatch at L" +
                  std::to_string(il) + "/pos" + std::to_string(gpos));
            }
          }
          std::vector<float> patch_w(static_cast<std::size_t>(ku), 0.0f);
          if (ov->use_oracle_weights) {
            if (static_cast<int>(ov->oracle_weights.size()) != ku ||
                static_cast<int>(ov->oracle_weight_expert_ids.size()) != ku) {
              throw std::invalid_argument(
                  "Glm5CudaRunner: route override oracle_weights/expert_ids size mismatch at L" +
                  std::to_string(il) + "/pos" + std::to_string(gpos));
            }
            std::unordered_map<std::int32_t, float> wt_by_id;
            wt_by_id.reserve(static_cast<std::size_t>(ku));
            for (int i = 0; i < ku; ++i) {
              const std::int32_t wid = ov->oracle_weight_expert_ids[static_cast<std::size_t>(i)];
              const float wi = ov->oracle_weights[static_cast<std::size_t>(i)];
              if (!std::isfinite(wi) || !wt_by_id.emplace(wid, wi).second) {
                throw std::invalid_argument("Glm5CudaRunner: invalid or duplicate oracle weight expert id at L" +
                                            std::to_string(il) + "/pos" + std::to_string(gpos));
              }
            }
            for (int i = 0; i < ku; ++i) {
              const auto it = wt_by_id.find(ov->topk_ids[static_cast<std::size_t>(i)]);
              if (it == wt_by_id.end()) {
                throw std::invalid_argument(
                    "Glm5CudaRunner: imposed expert id missing from oracle_weight_expert_ids at L" +
                    std::to_string(il) + "/pos" + std::to_string(gpos));
              }
              patch_w[static_cast<std::size_t>(i)] = it->second;
            }
          } else {
            std::vector<float> row_probs(static_cast<std::size_t>(ne));
            check_cuda_call(cudaMemcpyAsync(row_probs.data(),
                                            static_cast<const float*>(d_moe_probs_.p) +
                                                static_cast<std::size_t>(t) * ne,
                                            static_cast<std::size_t>(ne) * sizeof(float), cudaMemcpyDeviceToHost,
                                            stream_),
                            "route override D2H probs");
            check_cuda_call(cudaStreamSynchronize(stream_), "route override sync probs");
            double w_sum = 0.0;
            for (int i = 0; i < ku; ++i) {
              const float raw_w = row_probs[static_cast<std::size_t>(ov->topk_ids[static_cast<std::size_t>(i)])];
              patch_w[static_cast<std::size_t>(i)] = raw_w;
              w_sum += static_cast<double>(raw_w);
            }
            if (cfg_.expert_weights_norm) {
              const double d_denom = (w_sum > 6.103515625e-5) ? w_sum : 6.103515625e-5;
              const float denom = static_cast<float>(d_denom);
              for (float& wi : patch_w) wi /= denom;
            }
            for (float& wi : patch_w) wi *= cfg_.expert_weights_scale;
          }
          check_cuda_call(
              cudaMemcpyAsync(static_cast<std::int32_t*>(d_topk_ids_.p) + static_cast<std::size_t>(t) * ku,
                              ov->topk_ids.data(), static_cast<std::size_t>(ku) * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, stream_),
              "route override H2D topk_ids");
          check_cuda_call(
              cudaMemcpyAsync(static_cast<float*>(d_topk_weights_.p) + static_cast<std::size_t>(t) * ku,
                              patch_w.data(), static_cast<std::size_t>(ku) * sizeof(float), cudaMemcpyHostToDevice,
                              stream_),
              "route override H2D topk_weights");
        }
      }
      maybe_record("ffn_moe_logits-" + std::to_string(il), d_moe_logits_,
                   static_cast<std::size_t>(T) * cfg_.n_expert);
      maybe_record("ffn_moe_probs-" + std::to_string(il), d_moe_probs_, static_cast<std::size_t>(T) * cfg_.n_expert);
      maybe_record("ffn_moe_probs_biased-" + std::to_string(il), d_moe_biased_,
                   static_cast<std::size_t>(T) * cfg_.n_expert);
      maybe_record_i32("ffn_moe_topk-" + std::to_string(il), d_topk_ids_,
                       static_cast<std::size_t>(T) * cfg_.n_expert_used);
      maybe_record("ffn_moe_weights-" + std::to_string(il), d_topk_weights_,
                   static_cast<std::size_t>(T) * cfg_.n_expert_used);

      if (expert_tier_ != nullptr) {
        expert_tier_->execute_moe_layer(
            il, static_cast<const float*>(d_normed_.p), static_cast<const std::int32_t*>(d_topk_ids_.p),
            static_cast<const float*>(d_topk_weights_.p), static_cast<float*>(d_exp_hidden_.p),
            static_cast<float*>(d_moe_out_.p), T, stream_);
        update_peak_device_bytes();
      } else {
        glm5_cuda_moe_gate_up_swiglu(static_cast<const float*>(d_normed_.p),
                                     static_cast<const std::int32_t*>(d_topk_ids_.p),
                                     static_cast<const float*>(lw.ffn_gate_exps.p),
                                     static_cast<const float*>(lw.ffn_up_exps.p), static_cast<float*>(d_exp_hidden_.p),
                                     T, H, cfg_.n_expert_used, lw.ff_exp, cfg_.swiglu_limit_exp, stream_);
        glm5_cuda_moe_down_accum(static_cast<const float*>(d_exp_hidden_.p),
                                 static_cast<const std::int32_t*>(d_topk_ids_.p),
                                 static_cast<const float*>(d_topk_weights_.p),
                                 static_cast<const float*>(lw.ffn_down_exps.p), static_cast<float*>(d_moe_out_.p), T,
                                 H, cfg_.n_expert_used, lw.ff_exp, stream_);
      }
      maybe_record("ffn_moe_out-" + std::to_string(il), d_moe_out_, static_cast<std::size_t>(T) * H);

      const int ff_sh = lw.ff_exp * cfg_.n_expert_shared;
      if (ff_sh > 0) {
        run_linear(lw.ffn_gate_shexp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_gate_.p), T,
                   ff_sh, H);
        run_linear(lw.ffn_up_shexp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_up_.p), T, ff_sh,
                   H);
        glm5_cuda_swiglu_clamp(static_cast<const float*>(d_ffn_gate_.p), static_cast<const float*>(d_ffn_up_.p),
                               static_cast<float*>(d_ffn_act_.p), T * ff_sh, cfg_.swiglu_limit_shexp, stream_);
        run_linear(lw.ffn_down_shexp, static_cast<const float*>(d_ffn_act_.p), static_cast<float*>(d_shexp_out_.p), T,
                   H, ff_sh);
        maybe_record("ffn_shexp-" + std::to_string(il), d_shexp_out_, static_cast<std::size_t>(T) * H);
        glm5_cuda_add_inplace(static_cast<float*>(d_moe_out_.p), static_cast<const float*>(d_shexp_out_.p), T * H,
                              stream_);
      }
      maybe_record("ffn_out-" + std::to_string(il), d_moe_out_, static_cast<std::size_t>(T) * H);
    }

    const float* ffn_out_ptr =
        lw.is_dense_ffn ? static_cast<const float*>(d_block_out_.p) : static_cast<const float*>(d_moe_out_.p);
    glm5_cuda_hc_post(ffn_out_ptr, static_cast<const float*>(R_cur->p),
                      static_cast<const float*>(d_hc_post_.p), static_cast<const float*>(d_hc_comb_.p),
                      static_cast<float*>(R_next->p), T, hc, H, stream_);
    std::swap(R_cur, R_next);
    maybe_record("l_out-" + std::to_string(il), *R_cur, static_cast<std::size_t>(T) * hc * H);
  }

  if (!compute_logits) {
    committed_tokens_.insert(committed_tokens_.end(), tokens.begin(), tokens.end());
    return {};
  }

  glm5_cuda_hc_head_mean(static_cast<const float*>(R_cur->p), static_cast<float*>(d_mixed_.p), T, hc, H, stream_);
  maybe_record("hc_head", d_mixed_, static_cast<std::size_t>(T) * H);

  glm5_cuda_rmsnorm(static_cast<const float*>(d_mixed_.p), static_cast<const float*>(output_norm_.p),
                    static_cast<float*>(d_normed_.p), H, T, cfg_.norm_rms_eps, stream_);
  maybe_record("result_norm", d_normed_, static_cast<std::size_t>(T) * H);

  const float* logit_input = last_token_only
                                 ? (static_cast<const float*>(d_normed_.p) + static_cast<std::size_t>(T - 1) * H)
                                 : static_cast<const float*>(d_normed_.p);
  run_linear(output_weight_, logit_input, static_cast<float*>(d_logits_.p), out_rows, cfg_.vocab_size, H);

  std::vector<float> logits = download_f32(d_logits_, static_cast<std::size_t>(out_rows) * cfg_.vocab_size, stream_);
  if (trace != nullptr && !last_token_only) trace->seams["result_output"] = logits;
  committed_tokens_.insert(committed_tokens_.end(), tokens.begin(), tokens.end());
  return logits;
}

Glm5StateCheckpoint Glm5CudaRunner::capture_checkpoint() const {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  check_cuda_call(cudaStreamSynchronize(stream_), "Glm5CudaRunner::capture_checkpoint sync");

  Glm5StateCheckpoint ckpt;
  ckpt.tokens = committed_tokens_;
  ckpt.kv_storage = kv_storage_;
  ckpt.indexer_storage = indexer_storage_;

  const std::size_t pos = committed_tokens_.size();
  const std::size_t kv_elem = glm5_dsa_storage_elem_bytes(kv_storage_);
  const std::size_t idx_elem = glm5_dsa_storage_elem_bytes(indexer_storage_);
  const std::size_t n_pools = pos / static_cast<std::size_t>(cfg_.idx_kpool);

  ckpt.kda_S.resize(static_cast<std::size_t>(cfg_.n_layers));
  ckpt.kda_conv_q.resize(static_cast<std::size_t>(cfg_.n_layers));
  ckpt.kda_conv_k.resize(static_cast<std::size_t>(cfg_.n_layers));
  ckpt.kda_conv_v.resize(static_cast<std::size_t>(cfg_.n_layers));
  ckpt.dsa_c_kv.resize(static_cast<std::size_t>(cfg_.n_layers));
  ckpt.dsa_ik.resize(static_cast<std::size_t>(cfg_.n_layers));
  ckpt.dsa_ig.resize(static_cast<std::size_t>(cfg_.n_layers));
  ckpt.dsa_pooled_k.resize(static_cast<std::size_t>(cfg_.n_layers));

  for (int il = 0; il < cfg_.n_layers; ++il) {
    const auto& st = states_[static_cast<std::size_t>(il)];
    const std::size_t idx = static_cast<std::size_t>(il);
    if (cfg_.is_kda_layer(il)) {
      ckpt.kda_S[idx] = download_bytes(st.S, st.S.bytes, stream_);
      ckpt.kda_conv_q[idx] = download_bytes(st.conv_q, st.conv_q.bytes, stream_);
      ckpt.kda_conv_k[idx] = download_bytes(st.conv_k, st.conv_k.bytes, stream_);
      ckpt.kda_conv_v[idx] = download_bytes(st.conv_v, st.conv_v.bytes, stream_);
    } else if (pos > 0) {
      ckpt.dsa_c_kv[idx] = download_bytes(st.c_kv, pos * cfg_.kv_lora_rank * kv_elem, stream_);
      ckpt.dsa_ik[idx] = download_bytes(st.ik, pos * cfg_.idx_key_dim * idx_elem, stream_);
      ckpt.dsa_ig[idx] = download_bytes(st.ig, pos * cfg_.idx_key_dim * idx_elem, stream_);
      if (n_pools > 0) {
        ckpt.dsa_pooled_k[idx] = download_bytes(st.pooled_k, n_pools * cfg_.idx_key_dim * idx_elem, stream_);
      }
    }
  }
  check_cuda_call(cudaStreamSynchronize(stream_), "Glm5CudaRunner::capture_checkpoint finish");
  return ckpt;
}

void Glm5CudaRunner::restore_checkpoint(const Glm5StateCheckpoint& ckpt) {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  if (static_cast<int>(ckpt.tokens.size()) > max_ctx_) {
    throw std::invalid_argument("Glm5CudaRunner::restore_checkpoint: checkpoint tokens exceed max_ctx");
  }
  if (ckpt.kv_storage != kv_storage_ || ckpt.indexer_storage != indexer_storage_) {
    throw std::invalid_argument("Glm5CudaRunner::restore_checkpoint: DSA storage format mismatch");
  }
  if (static_cast<int>(ckpt.kda_S.size()) != cfg_.n_layers) {
    throw std::invalid_argument("Glm5CudaRunner::restore_checkpoint: layer count mismatch");
  }

  reset();
  for (int il = 0; il < cfg_.n_layers; ++il) {
    auto& st = states_[static_cast<std::size_t>(il)];
    const std::size_t idx = static_cast<std::size_t>(il);
    auto upload_slice = [&](ingine::DeviceBuffer& dst, const std::vector<std::byte>& src) {
      if (src.empty()) return;
      if (src.size() > dst.bytes) {
        throw std::invalid_argument("Glm5CudaRunner::restore_checkpoint: saved slice exceeds state buffer");
      }
      dst.copy_from_host(src.data(), src.size(), 0);
    };
    if (cfg_.is_kda_layer(il)) {
      upload_slice(st.S, ckpt.kda_S[idx]);
      upload_slice(st.conv_q, ckpt.kda_conv_q[idx]);
      upload_slice(st.conv_k, ckpt.kda_conv_k[idx]);
      upload_slice(st.conv_v, ckpt.kda_conv_v[idx]);
    } else {
      upload_slice(st.c_kv, ckpt.dsa_c_kv[idx]);
      upload_slice(st.ik, ckpt.dsa_ik[idx]);
      upload_slice(st.ig, ckpt.dsa_ig[idx]);
      upload_slice(st.pooled_k, ckpt.dsa_pooled_k[idx]);
    }
  }
  committed_tokens_ = ckpt.tokens;
}

std::uint64_t Glm5CudaRunner::park_weights(std::uint64_t target_free_bytes) {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  check_cuda_call(cudaStreamSynchronize(stream_), "Glm5CudaRunner::park_weights sync");
  std::uint64_t freed = 0;
  if (expert_tier_ != nullptr) {
    freed += expert_tier_->park_weights(target_free_bytes);
  }
  freed += scratch_device_bytes_;
  release_scratch();
  return freed;
}

std::uint64_t Glm5CudaRunner::evict_caches(std::uint64_t target_free_bytes) {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  check_cuda_call(cudaStreamSynchronize(stream_), "Glm5CudaRunner::evict_caches sync");
  std::uint64_t freed = 0;
  if (expert_tier_ != nullptr) {
    freed += expert_tier_->evict_caches(target_free_bytes);
  }
  if (target_free_bytes > 0) {
    freed += scratch_device_bytes_;
    release_scratch();
  }
  return freed;
}

Glm5ExpertTierStats Glm5CudaRunner::tier_stats() const noexcept {
  return (expert_tier_ != nullptr) ? expert_tier_->stats() : Glm5ExpertTierStats{};
}

void Glm5CudaRunner::update_peak_device_bytes() noexcept {
  const ingine::model::ResidencyReport r = residency_report();
  if (r.device_bytes > peak_device_bytes_) {
    peak_device_bytes_ = r.device_bytes;
  }
}

ingine::model::ResidencyReport Glm5CudaRunner::residency_report() const {
  const Glm5ExpertTierStats ts = tier_stats();
  ingine::model::ResidencyReport r;
  r.weights_device_bytes = fixed_weights_device_bytes_ + ts.hot_vram_bytes;
  r.state_device_bytes = state_device_bytes_;
  r.cache_device_bytes = scratch_device_bytes_ + ts.lru_vram_bytes + ts.ptr_table_vram_bytes;
  r.device_bytes = r.weights_device_bytes + r.state_device_bytes + r.cache_device_bytes;
  r.host_ram_bytes = ts.warm_host_bytes + ts.bounce_host_bytes;
  r.mmap_bytes = (expert_tier_ != nullptr) ? mmap_backed_bytes_ : 0;
  r.process_rss_bytes = read_process_rss_bytes();
  return r;
}

}  // namespace ingine::glm5
