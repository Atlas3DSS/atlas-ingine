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
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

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

std::vector<std::byte> download_bytes_offset(const ingine::DeviceBuffer& buf, std::size_t byte_offset,
                                             std::size_t bytes, cudaStream_t stream) {
  std::vector<std::byte> out(bytes);
  if (bytes == 0) return out;
  if (byte_offset + bytes > buf.bytes) throw std::out_of_range("download_bytes_offset exceeds device buffer size");
  check_cuda_call(cudaMemcpyAsync(out.data(), static_cast<const std::byte*>(buf.p) + byte_offset, bytes,
                                  cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync D2H bytes");
  return out;
}

std::vector<std::byte> download_bytes(const ingine::DeviceBuffer& buf, std::size_t bytes, cudaStream_t stream) {
  return download_bytes_offset(buf, 0, bytes, stream);
}

std::vector<float> decode_dsa_storage_bytes_to_f32(std::span<const std::byte> raw, Glm5DsaStorageFormat fmt) {
  const std::size_t eb = glm5_dsa_storage_elem_bytes(fmt);
  if (eb == 0 || (raw.size() % eb) != 0) {
    throw std::invalid_argument("decode_dsa_storage_bytes_to_f32: invalid byte length or format");
  }
  const std::size_t n = raw.size() / eb;
  std::vector<float> out(n);
  switch (fmt) {
    case Glm5DsaStorageFormat::FP32:
      if (n > 0) std::memcpy(out.data(), raw.data(), raw.size());
      break;
    case Glm5DsaStorageFormat::BF16: {
      const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
      for (std::size_t i = 0; i < n; ++i) out[i] = glm5_bf16_bits_to_f32(src[i]);
      break;
    }
    case Glm5DsaStorageFormat::FP16: {
      const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
      for (std::size_t i = 0; i < n; ++i) out[i] = glm5_f16_bits_to_f32(src[i]);
      break;
    }
    case Glm5DsaStorageFormat::FP8_E4M3: {
      const auto* src = reinterpret_cast<const std::uint8_t*>(raw.data());
      for (std::size_t i = 0; i < n; ++i) out[i] = glm5_decode_e4m3fn_byte(src[i]);
      break;
    }
  }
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
  r.max_batch = 1;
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
    case Glm5KvFormat::Q4_0: return Glm5DsaStorageFormat::FP8_E4M3;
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
  if (thermal_store) {
    total += thermal_store->used_ram_bytes();
  }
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
      max_batch_(std::max(1, rcfg_.max_batch)),
      thermal_enabled_(rcfg_.thermal_enabled),
      thermal_host_ram_cap_bytes_(rcfg_.thermal_host_ram_cap_bytes > 0 ? rcfg_.thermal_host_ram_cap_bytes
                                                                       : kGlm5DefaultThermalHostRamCapBytes),
      kv_storage_(rcfg_.kv_storage),
      indexer_storage_(rcfg_.indexer_storage),
      quantized_weights_(rcfg_.use_quantized_weights) {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  init_from_gguf(set);
}

Glm5CudaRunner::Glm5CudaRunner(const Glm5Config& cfg, const Glm5SafetensorsSet& set, Glm5RunnerConfig runner_cfg)
    : cfg_(cfg),
      rcfg_(std::move(runner_cfg)),
      device_id_(rcfg_.device_id),
      max_ctx_(rcfg_.max_ctx),
      max_batch_(std::max(1, rcfg_.max_batch)),
      thermal_enabled_(rcfg_.thermal_enabled),
      thermal_host_ram_cap_bytes_(rcfg_.thermal_host_ram_cap_bytes > 0 ? rcfg_.thermal_host_ram_cap_bytes
                                                                       : kGlm5DefaultThermalHostRamCapBytes),
      kv_storage_(rcfg_.kv_storage),
      indexer_storage_(rcfg_.indexer_storage),
      quantized_weights_(rcfg_.use_quantized_weights) {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  init_from_safetensors(set);
}

void Glm5CudaRunner::check_slot_id(int slot) const {
  if (slot < 0 || slot >= max_batch_) {
    throw std::out_of_range("Glm5CudaRunner: slot id " + std::to_string(slot) + " out of range [0, " +
                            std::to_string(max_batch_) + ")");
  }
}

void Glm5CudaRunner::validate_common_and_alloc_slots() {
  cfg_.validate();
  if (max_ctx_ <= 0 || max_ctx_ > cfg_.max_position_embeddings) {
    throw std::invalid_argument("Glm5CudaRunner: max_ctx out of [1, max_position_embeddings]");
  }
  if (max_batch_ < 1 || max_batch_ > kGlm5MaxSupportedBatch) {
    throw std::invalid_argument("Glm5CudaRunner: max_batch out of [1, " + std::to_string(kGlm5MaxSupportedBatch) + "]");
  }
  if (cfg_.hc_mult > 16 || cfg_.ssm_d_conv > 16 || cfg_.n_expert > 512 || cfg_.idx_kpool > 16) {
    throw std::invalid_argument("Glm5CudaRunner: model dimension exceeds kernel limit");
  }
  const std::size_t kv_elem_bytes = glm5_dsa_storage_elem_bytes(kv_storage_);
  const std::size_t idx_elem_bytes = glm5_dsa_storage_elem_bytes(indexer_storage_);
  if (kv_elem_bytes == 0 || idx_elem_bytes == 0) {
    throw std::invalid_argument("Glm5CudaRunner: invalid DSA storage format");
  }

  if (thermal_enabled_) {
    const int req_vmax =
        (rcfg_.thermal_vram_max_tokens > 0) ? rcfg_.thermal_vram_max_tokens : kGlm5DefaultThermalVramMax;
    thermal_vram_max_tokens_ = std::min(max_ctx_, std::max(cfg_.idx_kpool * 2, req_vmax));
    const int req_vtgt =
        (rcfg_.thermal_vram_target_tokens > 0) ? rcfg_.thermal_vram_target_tokens : kGlm5DefaultThermalVramTarget;
    if (req_vtgt > 0 && req_vtgt < thermal_vram_max_tokens_) {
      thermal_vram_target_tokens_ = req_vtgt;
    } else {
      thermal_vram_target_tokens_ = std::max(cfg_.idx_kpool, (thermal_vram_max_tokens_ * 3) / 4);
      if (thermal_vram_target_tokens_ >= thermal_vram_max_tokens_) {
        thermal_vram_target_tokens_ = std::max(1, thermal_vram_max_tokens_ - cfg_.idx_kpool);
      }
    }
    slot_dsa_cap_ = thermal_vram_max_tokens_;
  } else {
    slot_dsa_cap_ = max_ctx_;
    thermal_vram_max_tokens_ = max_ctx_;
    thermal_vram_target_tokens_ = max_ctx_;
  }

  max_cells_ = (cfg_.idx_top_k / cfg_.idx_kpool) * cfg_.idx_kpool + cfg_.idx_kpool;
  max_ff_exp_ = 1;
  for (int il = 0; il < cfg_.n_layers; ++il) {
    max_ff_exp_ = std::max(max_ff_exp_, cfg_.n_ff_exp_of(il));
  }

  check_cuda_call(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
  if (quantized_weights_) {
    tc_ctx_ = std::make_unique<Glm5TcContext>(device_id_);
  }

  const std::size_t kda_s_bytes =
      static_cast<std::size_t>(cfg_.kda_num_heads) * cfg_.kda_head_dim * cfg_.kda_head_dim * sizeof(float);
  const std::size_t kda_conv_bytes =
      static_cast<std::size_t>(cfg_.ssm_d_conv - 1) * cfg_.kda_inner_dim() * sizeof(float);
  const std::size_t dsa_ckv_bytes = static_cast<std::size_t>(slot_dsa_cap_) * cfg_.kv_lora_rank * kv_elem_bytes;
  const std::size_t dsa_idx_bytes = static_cast<std::size_t>(slot_dsa_cap_) * cfg_.idx_key_dim * idx_elem_bytes;
  const std::size_t n_pools_cap = std::max<std::size_t>(1, static_cast<std::size_t>(slot_dsa_cap_ / cfg_.idx_kpool));
  const std::size_t dsa_pool_bytes = n_pools_cap * cfg_.idx_key_dim * idx_elem_bytes;

  slots_.resize(static_cast<std::size_t>(max_batch_));
  for (int s = 0; s < max_batch_; ++s) {
    auto& slot = slots_[static_cast<std::size_t>(s)];
    slot.layers.resize(static_cast<std::size_t>(cfg_.n_layers));
    for (int il = 0; il < cfg_.n_layers; ++il) {
      auto& st = slot.layers[static_cast<std::size_t>(il)];
      if (cfg_.is_kda_layer(il)) {
        st.S = ingine::DeviceBuffer(kda_s_bytes);
        st.conv_q = ingine::DeviceBuffer(kda_conv_bytes);
        st.conv_k = ingine::DeviceBuffer(kda_conv_bytes);
        st.conv_v = ingine::DeviceBuffer(kda_conv_bytes);
        state_device_bytes_ += kda_s_bytes + 3 * kda_conv_bytes;
      } else {
        st.c_kv = ingine::DeviceBuffer(dsa_ckv_bytes);
        st.ik = ingine::DeviceBuffer(dsa_idx_bytes);
        st.ig = ingine::DeviceBuffer(dsa_idx_bytes);
        st.pooled_k = ingine::DeviceBuffer(dsa_pool_bytes);
        state_device_bytes_ += dsa_ckv_bytes + 2 * dsa_idx_bytes + dsa_pool_bytes;
      }
    }
  }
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

ingine::DeviceBuffer Glm5CudaRunner::upload_st_f32_vec(std::span<const float> host) {
  const std::size_t bytes = host.size() * sizeof(float);
  ingine::DeviceBuffer buf(bytes);
  if (bytes > 0) buf.copy_from_host(host.data(), bytes);
  fixed_weights_device_bytes_ += bytes;
  return buf;
}

ingine::DeviceBuffer Glm5CudaRunner::upload_st_f32_tensor(const Glm5SafetensorsSet& set, std::string_view name) {
  const std::vector<float> host = set.read_f32(name);
  return upload_st_f32_vec(host);
}

Glm5CudaRunner::QuantDeviceTensor Glm5CudaRunner::upload_st_bf16_vec(std::span<const std::uint16_t> host) {
  QuantDeviceTensor q;
  if (!quantized_weights_) {
    std::vector<float> f32(host.size());
    for (std::size_t i = 0; i < host.size(); ++i) f32[i] = glm5_bf16_bits_to_f32(host[i]);
    q.buf = upload_st_f32_vec(f32);
    q.type_id = 0u;
    return q;
  }
  const std::size_t bytes = host.size() * sizeof(std::uint16_t);
  q.type_id = 30u;  // GGML_TYPE_BF16
  q.buf = ingine::DeviceBuffer(bytes);
  if (bytes > 0) q.buf.copy_from_host(host.data(), bytes);
  fixed_weights_device_bytes_ += bytes;
  return q;
}

Glm5CudaRunner::QuantDeviceTensor Glm5CudaRunner::upload_st_matrix_exact(const Glm5SafetensorsSet& set,
                                                                          std::string_view tensor_name) {
  if (!quantized_weights_) {
    QuantDeviceTensor q;
    q.buf = upload_st_f32_tensor(set, tensor_name);
    q.type_id = 0u;
    return q;
  }
  const auto bf16 = set.read_bf16_u16(tensor_name);
  return upload_st_bf16_vec(bf16);
}

Glm5CudaRunner::QuantDeviceTensor Glm5CudaRunner::upload_st_proj(const Glm5SafetensorsSet& set,
                                                                  std::string_view proj_prefix, int expected_out_dim,
                                                                  int expected_in_dim) {
  if (set.is_nvfp4_proj(proj_prefix)) {
    const std::vector<std::byte> bundle = set.read_nvfp4_bundle(proj_prefix, expected_out_dim, expected_in_dim);
    if (!quantized_weights_) {
      const std::vector<float> f32 = glm5_nvfp4_dequant_bundle_cpu(bundle);
      QuantDeviceTensor q;
      q.buf = upload_st_f32_vec(f32);
      q.type_id = 0u;
      return q;
    }
    QuantDeviceTensor q;
    q.type_id = kGlm5TypeModelOptNvfp4;
    q.buf = ingine::DeviceBuffer(bundle.size());
    q.buf.copy_from_host(bundle.data(), bundle.size());
    fixed_weights_device_bytes_ += bundle.size();
    return q;
  }
  return upload_st_matrix_exact(set, std::string(proj_prefix) + ".weight");
}

void Glm5CudaRunner::init_from_gguf(const Glm5GgufSet& set) {
  validate_glm5_gguf_tensors(cfg_, set);
  for (const Glm5GgufFile& f : set.shards()) {
    mmap_backed_bytes_ += f.file_size();
  }

  try {
    validate_common_and_alloc_slots();

    token_embd_ = upload_weight_matrix(set, "token_embd.weight");
    output_norm_ = upload_f32_tensor(set, "output_norm.weight");
    output_weight_ = upload_weight_matrix(set, "output.weight");

    layers_.resize(static_cast<std::size_t>(cfg_.n_layers));
    for (int il = 0; il < cfg_.n_layers; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      auto& lw = layers_[static_cast<std::size_t>(il)];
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
        // Estimate total routed expert bytes so LRU slab can size above the single-token
        // non-HOT working-set cliff when default 256 MiB LRU would thrash on large VRAM GPUs.
        std::uint64_t total_routed_bytes = 0;
        std::uint64_t max_exp_bundle = 0;
        const int n_moe = cfg_.num_moe_layers();
        for (int il = 0; il < cfg_.n_layers; ++il) {
          if (cfg_.is_dense_ffn_layer(il)) continue;
          const std::string p = "blk." + std::to_string(il) + ".";
          const auto g_bytes = set.tensor_span(p + "ffn_gate_exps.weight").tensor->byte_size / cfg_.n_expert;
          const auto u_bytes = set.tensor_span(p + "ffn_up_exps.weight").tensor->byte_size / cfg_.n_expert;
          const auto d_bytes = set.tensor_span(p + "ffn_down_exps.weight").tensor->byte_size / cfg_.n_expert;
          const std::uint64_t b =
              ((g_bytes + 255ull) & ~255ull) + ((u_bytes + 255ull) & ~255ull) + ((d_bytes + 255ull) & ~255ull);
          max_exp_bundle = std::max(max_exp_bundle, b);
          total_routed_bytes += b * static_cast<std::uint64_t>(cfg_.n_expert);
        }
        std::uint64_t avail_for_experts = 0;
        if (effective_tier_cfg.hot_vram_budget_bytes == std::numeric_limits<std::uint64_t>::max()) {
          std::size_t free_b = 0, total_b = 0;
          if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            avail_for_experts = (free_b > kv_ws_guard) ? (free_b - kv_ws_guard) : 0ULL;
          }
        } else {
          const std::uint64_t base_res = fixed_weights_device_bytes_ + state_device_bytes_ + kv_ws_guard;
          avail_for_experts = (effective_tier_cfg.hot_vram_budget_bytes > base_res)
                                  ? (effective_tier_cfg.hot_vram_budget_bytes - base_res)
                                  : 0ULL;
        }
        if (total_routed_bytes <= avail_for_experts) {
          // Entire routed expert set fits 100% HOT; no LRU slab is allocated.
          effective_tier_cfg.hot_vram_budget_bytes = avail_for_experts;
        } else {
          constexpr std::uint64_t kDefaultLruBytes = 256ULL << 20;
          if (effective_tier_cfg.lru_vram_budget_bytes == kDefaultLruBytes && n_moe > 0 && max_exp_bundle > 0) {
            const std::uint64_t overflow_bytes = total_routed_bytes - avail_for_experts;
            const std::uint64_t layer_bytes =
                std::max<std::uint64_t>(1ull, total_routed_bytes / static_cast<std::uint64_t>(n_moe));
            const std::uint64_t non_hot_layers = std::min<std::uint64_t>(
                static_cast<std::uint64_t>(n_moe), (overflow_bytes + layer_bytes - 1ull) / layer_bytes);
            const std::uint64_t working_set_bytes =
                non_hot_layers * static_cast<std::uint64_t>(cfg_.n_expert_used) * max_exp_bundle;
            const std::uint64_t max_lru_cap = std::min<std::uint64_t>(4ULL << 30, avail_for_experts / 8ULL);
            const std::uint64_t desired_lru = working_set_bytes + (working_set_bytes / 2ULL);
            if (max_lru_cap > kDefaultLruBytes) {
              effective_tier_cfg.lru_vram_budget_bytes = std::min(max_lru_cap, std::max(kDefaultLruBytes, desired_lru));
            }
          }
          effective_tier_cfg.hot_vram_budget_bytes =
              (avail_for_experts > effective_tier_cfg.lru_vram_budget_bytes)
                  ? (avail_for_experts - effective_tier_cfg.lru_vram_budget_bytes)
                  : 0ULL;
        }
      }
      expert_tier_ = std::make_unique<Glm5ExpertTierManager>(cfg_, set, effective_tier_cfg);
    }

    for (int s = 0; s < max_batch_; ++s) reset_slot(s);
    update_peak_device_bytes();
  } catch (...) {
    tc_ctx_.reset();
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    throw;
  }
}

void Glm5CudaRunner::init_from_safetensors(const Glm5SafetensorsSet& set) {
  validate_glm5_safetensors_tensors(cfg_, set);
  for (const auto& sh : set.shards()) {
    mmap_backed_bytes_ += sh.file_size;
  }

  try {
    validate_common_and_alloc_slots();

    const int H = cfg_.n_embd;
    const int d_inner = cfg_.kda_inner_dim();
    const int dk = cfg_.kda_head_dim;
    const int nh = cfg_.n_head;
    const int q_lora = cfg_.q_lora_rank;
    const int kv_lora = cfg_.kv_lora_rank;
    const int mk = cfg_.qk_nope_head_dim;
    const int mv = cfg_.v_head_dim;
    const int idx_h = cfg_.idx_n_head;
    const int idx_d = cfg_.idx_key_dim;

    token_embd_ = upload_st_matrix_exact(set, set.resolve_text_name("embed_tokens.weight"));
    output_norm_ = upload_st_f32_tensor(set, set.resolve_text_name("norm.weight"));
    output_weight_ = upload_st_matrix_exact(set, set.lm_head_name());

    layers_.resize(static_cast<std::size_t>(cfg_.n_layers));
    for (int il = 0; il < cfg_.n_layers; ++il) {
      const std::string lp = set.resolve_text_name("layers." + std::to_string(il) + ".");
      auto& lw = layers_[static_cast<std::size_t>(il)];
      lw.is_kda = cfg_.is_kda_layer(il);
      lw.is_dense_ffn = cfg_.is_dense_ffn_layer(il);
      lw.ff_exp = cfg_.n_ff_exp_of(il);

      lw.hc_attn.fn = upload_st_matrix_exact(set, lp + "hc_attn_fn");
      lw.hc_attn.base = upload_st_f32_tensor(set, lp + "hc_attn_base");
      lw.hc_attn.scale = upload_st_f32_tensor(set, lp + "hc_attn_scale");
      lw.attn_norm = upload_st_f32_tensor(set, lp + "input_layernorm.weight");

      const std::string ap = lp + "self_attn.";
      if (lw.is_kda) {
        lw.attn_q = upload_st_proj(set, ap + "q_proj", d_inner, H);
        lw.attn_k = upload_st_proj(set, ap + "k_proj", d_inner, H);
        lw.attn_v = upload_st_proj(set, ap + "v_proj", d_inner, H);
        lw.conv_q = upload_st_f32_tensor(set, ap + "q_conv1d.weight");
        lw.conv_k = upload_st_f32_tensor(set, ap + "k_conv1d.weight");
        lw.conv_v = upload_st_f32_tensor(set, ap + "v_conv1d.weight");
        lw.ssm_f_a = upload_st_proj(set, ap + "f_a_proj", dk, H);
        lw.ssm_f_b = upload_st_proj(set, ap + "f_b_proj", d_inner, dk);
        lw.ssm_dt_bias = upload_st_f32_tensor(set, ap + "dt_bias");
        const std::vector<float> ssm_a_host = set.read_ssm_a_from_a_log(il);
        lw.ssm_a = upload_st_f32_vec(ssm_a_host);
        lw.ssm_beta = upload_st_proj(set, ap + "b_proj", cfg_.kda_num_heads, H);
        lw.ssm_g_a = upload_st_proj(set, ap + "g_a_proj", dk, H);
        lw.ssm_g_b = upload_st_proj(set, ap + "g_b_proj", d_inner, dk);
        lw.ssm_norm = upload_st_f32_tensor(set, ap + "o_norm.weight");
        lw.attn_output = upload_st_proj(set, ap + "o_proj", H, d_inner);
      } else {
        lw.attn_q_a = upload_st_proj(set, ap + "q_a_proj", q_lora, H);
        lw.attn_q_a_norm = upload_st_f32_tensor(set, ap + "q_a_layernorm.weight");
        lw.attn_q_b = upload_st_proj(set, ap + "q_b_proj", nh * mk, q_lora);
        lw.attn_kv_a_mqa = upload_st_proj(set, ap + "kv_a_proj_with_mqa", kv_lora, H);
        lw.attn_kv_a_norm = upload_st_f32_tensor(set, ap + "kv_a_layernorm.weight");
        std::vector<std::uint16_t> kb_bf16;
        std::vector<std::uint16_t> vb_bf16;
        set.read_kv_b_split_bf16(il, kb_bf16, vb_bf16);
        lw.attn_k_b = upload_st_bf16_vec(kb_bf16);
        lw.attn_v_b = upload_st_bf16_vec(vb_bf16);

        const std::string ip = ap + "indexer.";
        lw.idx_q_b = upload_st_proj(set, ip + "wq_b", idx_h * idx_d, q_lora);
        lw.idx_k = upload_st_proj(set, ip + "wk", idx_d, H);
        lw.idx_k_norm_w = upload_st_f32_tensor(set, ip + "k_norm.weight");
        lw.idx_k_norm_b = upload_st_f32_tensor(set, ip + "k_norm.bias");
        lw.idx_gate = upload_st_matrix_exact(set, ip + "index_kpool_compress_gate");
        lw.idx_ape = upload_st_f32_tensor(set, ip + "index_kpool_compress_ape");
        lw.idx_proj = upload_st_proj(set, ip + "weights_proj", idx_h, H);
        lw.attn_output = upload_st_proj(set, ap + "o_proj", H, nh * mv);
      }

      lw.hc_ffn.fn = upload_st_matrix_exact(set, lp + "hc_ffn_fn");
      lw.hc_ffn.base = upload_st_f32_tensor(set, lp + "hc_ffn_base");
      lw.hc_ffn.scale = upload_st_f32_tensor(set, lp + "hc_ffn_scale");
      lw.ffn_norm = upload_st_f32_tensor(set, lp + "post_attention_layernorm.weight");

      const std::string mp = lp + "mlp.";
      if (lw.is_dense_ffn) {
        lw.ffn_gate = upload_st_proj(set, mp + "gate_proj", cfg_.n_ff, H);
        lw.ffn_up = upload_st_proj(set, mp + "up_proj", cfg_.n_ff, H);
        lw.ffn_down = upload_st_proj(set, mp + "down_proj", H, cfg_.n_ff);
      } else {
        lw.ffn_gate_inp = upload_st_proj(set, mp + "gate", cfg_.n_expert, H);
        lw.exp_probs_b = upload_st_f32_tensor(set, mp + "gate.e_score_correction_bias");
        if (!quantized_weights_) {
          const std::size_t gu_elems = static_cast<std::size_t>(lw.ff_exp) * static_cast<std::size_t>(H);
          const std::size_t dn_elems = static_cast<std::size_t>(H) * static_cast<std::size_t>(lw.ff_exp);
          std::vector<float> gate_all(static_cast<std::size_t>(cfg_.n_expert) * gu_elems);
          std::vector<float> up_all(static_cast<std::size_t>(cfg_.n_expert) * gu_elems);
          std::vector<float> down_all(static_cast<std::size_t>(cfg_.n_expert) * dn_elems);
          auto load_exp_f32 = [&](const std::string& pfx, int out_d, int in_d) -> std::vector<float> {
            if (set.is_nvfp4_proj(pfx)) {
              const auto b = set.read_nvfp4_bundle(pfx, out_d, in_d);
              return glm5_nvfp4_dequant_bundle_cpu(b);
            }
            return set.read_f32(pfx + ".weight");
          };
          for (int e = 0; e < cfg_.n_expert; ++e) {
            const std::string ep = mp + "experts." + std::to_string(e) + ".";
            const auto ge = load_exp_f32(ep + "gate_proj", lw.ff_exp, H);
            const auto ue = load_exp_f32(ep + "up_proj", lw.ff_exp, H);
            const auto de = load_exp_f32(ep + "down_proj", H, lw.ff_exp);
            std::copy_n(ge.data(), gu_elems, gate_all.data() + static_cast<std::size_t>(e) * gu_elems);
            std::copy_n(ue.data(), gu_elems, up_all.data() + static_cast<std::size_t>(e) * gu_elems);
            std::copy_n(de.data(), dn_elems, down_all.data() + static_cast<std::size_t>(e) * dn_elems);
          }
          lw.ffn_gate_exps = upload_st_f32_vec(gate_all);
          lw.ffn_up_exps = upload_st_f32_vec(up_all);
          lw.ffn_down_exps = upload_st_f32_vec(down_all);
        }
        const int ff_sh = lw.ff_exp * cfg_.n_expert_shared;
        if (ff_sh > 0) {
          lw.ffn_gate_shexp = upload_st_proj(set, mp + "shared_experts.gate_proj", ff_sh, H);
          lw.ffn_up_shexp = upload_st_proj(set, mp + "shared_experts.up_proj", ff_sh, H);
          lw.ffn_down_shexp = upload_st_proj(set, mp + "shared_experts.down_proj", H, ff_sh);
        }
      }
    }

    if (quantized_weights_ && cfg_.num_moe_layers() > 0) {
      Glm5ExpertTierConfig effective_tier_cfg = rcfg_.tier_config;
      if (rcfg_.vram_budget_is_total) {
        const std::uint64_t kv_ws_guard =
            rcfg_.kv_workspace_reserve_bytes > 0 ? rcfg_.kv_workspace_reserve_bytes : (2ULL << 30);
        std::uint64_t total_routed_bytes = 0;
        std::uint64_t max_exp_bundle = 0;
        const int n_moe = cfg_.num_moe_layers();
        for (int il = 0; il < cfg_.n_layers; ++il) {
          if (cfg_.is_dense_ffn_layer(il)) continue;
          const int ff_exp = cfg_.n_ff_exp_of(il);
          const std::string ep0 = set.resolve_text_name("layers." + std::to_string(il) + ".mlp.experts.0.");
          const bool g_fp4 = set.is_nvfp4_proj(ep0 + "gate_proj");
          const bool u_fp4 = set.is_nvfp4_proj(ep0 + "up_proj");
          const bool d_fp4 = set.is_nvfp4_proj(ep0 + "down_proj");
          const std::uint64_t g_b = g_fp4 ? glm5_nvfp4_bundle_bytes(ff_exp, H)
                                          : (static_cast<std::uint64_t>(ff_exp) * H * sizeof(std::uint16_t));
          const std::uint64_t u_b = u_fp4 ? glm5_nvfp4_bundle_bytes(ff_exp, H)
                                          : (static_cast<std::uint64_t>(ff_exp) * H * sizeof(std::uint16_t));
          const std::uint64_t d_b = d_fp4 ? glm5_nvfp4_bundle_bytes(H, ff_exp)
                                          : (static_cast<std::uint64_t>(H) * ff_exp * sizeof(std::uint16_t));
          const std::uint64_t b = ((g_b + 255ull) & ~255ull) + ((u_b + 255ull) & ~255ull) + ((d_b + 255ull) & ~255ull);
          max_exp_bundle = std::max(max_exp_bundle, b);
          total_routed_bytes += b * static_cast<std::uint64_t>(cfg_.n_expert);
        }
        std::uint64_t avail_for_experts = 0;
        if (effective_tier_cfg.hot_vram_budget_bytes == std::numeric_limits<std::uint64_t>::max()) {
          std::size_t free_b = 0, total_b = 0;
          if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            avail_for_experts = (free_b > kv_ws_guard) ? (free_b - kv_ws_guard) : 0ULL;
          }
        } else {
          const std::uint64_t base_res = fixed_weights_device_bytes_ + state_device_bytes_ + kv_ws_guard;
          avail_for_experts = (effective_tier_cfg.hot_vram_budget_bytes > base_res)
                                  ? (effective_tier_cfg.hot_vram_budget_bytes - base_res)
                                  : 0ULL;
        }
        if (total_routed_bytes <= avail_for_experts) {
          // Entire routed expert set fits 100% HOT; no LRU slab is allocated.
          effective_tier_cfg.hot_vram_budget_bytes = avail_for_experts;
        } else {
          constexpr std::uint64_t kDefaultLruBytes = 256ULL << 20;
          if (effective_tier_cfg.lru_vram_budget_bytes == kDefaultLruBytes && n_moe > 0 && max_exp_bundle > 0) {
            const std::uint64_t overflow_bytes = total_routed_bytes - avail_for_experts;
            const std::uint64_t layer_bytes =
                std::max<std::uint64_t>(1ull, total_routed_bytes / static_cast<std::uint64_t>(n_moe));
            const std::uint64_t non_hot_layers = std::min<std::uint64_t>(
                static_cast<std::uint64_t>(n_moe), (overflow_bytes + layer_bytes - 1ull) / layer_bytes);
            const std::uint64_t working_set_bytes =
                non_hot_layers * static_cast<std::uint64_t>(cfg_.n_expert_used) * max_exp_bundle;
            const std::uint64_t max_lru_cap = std::min<std::uint64_t>(4ULL << 30, avail_for_experts / 8ULL);
            const std::uint64_t desired_lru = working_set_bytes + (working_set_bytes / 2ULL);
            if (max_lru_cap > kDefaultLruBytes) {
              effective_tier_cfg.lru_vram_budget_bytes = std::min(max_lru_cap, std::max(kDefaultLruBytes, desired_lru));
            }
          }
          effective_tier_cfg.hot_vram_budget_bytes =
              (avail_for_experts > effective_tier_cfg.lru_vram_budget_bytes)
                  ? (avail_for_experts - effective_tier_cfg.lru_vram_budget_bytes)
                  : 0ULL;
        }
      }
      expert_tier_ = std::make_unique<Glm5ExpertTierManager>(cfg_, set, effective_tier_cfg);
    }

    for (int s = 0; s < max_batch_; ++s) reset_slot(s);
    update_peak_device_bytes();
  } catch (...) {
    tc_ctx_.reset();
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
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
  if (stream_ != nullptr) {
    cudaStreamSynchronize(stream_);
  }
  release_scratch();
  tc_ctx_.reset();
  expert_tier_.reset();
  if (stream_ != nullptr) {
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
  }
  h_tokens_pinned_ = ingine::MappedHostBuffer{};
  h_tokens_cap_ = 0;
  h_logits_pinned_ = ingine::MappedHostBuffer{};
  h_tokens_cap_ = 0;
  h_logits_cap_ = 0;
  if (restore_dev) {
    (void)cudaSetDevice(prev_dev);
  }
}

void Glm5CudaRunner::reset_slot(int slot) {
  check_slot_id(slot);
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  auto& sl = slots_[static_cast<std::size_t>(slot)];
  for (int il = 0; il < cfg_.n_layers; ++il) {
    auto& st = sl.layers[static_cast<std::size_t>(il)];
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
  check_cuda_call(cudaStreamSynchronize(stream_), "cudaStreamSynchronize reset_slot");
  sl.committed_tokens.clear();
  sl.active_logical_positions.clear();
  sl.active_len = 0;
  sl.thermal_active = false;
  sl.thermal_compactions = 0;
  sl.thermal_store.reset();
}

void Glm5CudaRunner::reset() { reset_slot(0); }

std::span<const std::int32_t> Glm5CudaRunner::committed_tokens_slot(int slot) const {
  check_slot_id(slot);
  return slots_[static_cast<std::size_t>(slot)].committed_tokens;
}

std::span<const std::int64_t> Glm5CudaRunner::active_logical_positions_slot(int slot) const {
  check_slot_id(slot);
  return slots_[static_cast<std::size_t>(slot)].active_logical_positions;
}

int Glm5CudaRunner::active_len_slot(int slot) const {
  check_slot_id(slot);
  return slots_[static_cast<std::size_t>(slot)].active_len;
}

bool Glm5CudaRunner::slot_thermal_active(int slot) const {
  check_slot_id(slot);
  return slots_[static_cast<std::size_t>(slot)].thermal_active;
}

int Glm5CudaRunner::slot_thermal_compactions(int slot) const {
  check_slot_id(slot);
  return slots_[static_cast<std::size_t>(slot)].thermal_compactions;
}

std::uint64_t Glm5CudaRunner::slot_thermal_ram_bytes(int slot) const {
  check_slot_id(slot);
  const auto& sl = slots_[static_cast<std::size_t>(slot)];
  return sl.thermal_store ? sl.thermal_store->used_ram_bytes() : 0ull;
}

std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> Glm5CudaRunner::slot_thermal_store_clone(int slot) const {
  check_slot_id(slot);
  const auto& sl = slots_[static_cast<std::size_t>(slot)];
  return sl.thermal_store ? sl.thermal_store->clone_shared() : nullptr;
}

void Glm5CudaRunner::run_linear_dev(const QuantDeviceTensor& w, const float* x, float* y, int rows, int out_dim,
                                    int in_dim) {
  if (!quantized_weights_ || w.type_id == 0u) {
    glm5_cuda_linear_f32(static_cast<const float*>(w.buf.p), x, y, rows, out_dim, in_dim, stream_);
  } else if (w.type_id == kGlm5TypeModelOptNvfp4) {
    if (tc_ctx_ != nullptr) {
      tc_ctx_->linear_nvfp4(w.buf.p, x, y, rows, out_dim, in_dim, stream_);
    } else {
      glm5_cuda_linear_nvfp4_direct(w.buf.p, x, y, rows, out_dim, in_dim, stream_);
    }
  } else if (w.type_id == 30u && tc_ctx_ != nullptr) {
    tc_ctx_->linear_bf16(w.buf.p, x, y, rows, out_dim, in_dim, stream_);
  } else {
    glm5_cuda_linear_quant(w.type_id, w.buf.p, x, y, rows, out_dim, in_dim, stream_);
  }
}

void Glm5CudaRunner::compact_slot_thermal_if_needed(int slot, int incoming_T) {
  check_slot_id(slot);
  auto& sl = slots_[static_cast<std::size_t>(slot)];
  if (!thermal_enabled_) {
    if (sl.active_len + incoming_T > slot_dsa_cap_) {
      throw std::invalid_argument("Glm5CudaRunner: active tokens exceed dense max_ctx");
    }
    return;
  }
  if (sl.active_len + incoming_T <= slot_dsa_cap_) {
    return;
  }
  if (incoming_T > slot_dsa_cap_) {
    throw std::invalid_argument("Glm5CudaRunner: single chunk exceeds thermal VRAM active window");
  }

  const int kpool = cfg_.idx_kpool;
  int n_sinks = std::min(16, (slot_dsa_cap_ / 8));
  n_sinks = (n_sinks / kpool) * kpool;
  if (n_sinks < 0) n_sinks = 0;
  if (n_sinks > sl.active_len - kpool) {
    n_sinks = 0;
  }

  const int target_after = std::min(thermal_vram_target_tokens_, slot_dsa_cap_ - incoming_T);
  int need_drop = sl.active_len - std::max(n_sinks, target_after);
  if (need_drop <= 0) need_drop = sl.active_len + incoming_T - slot_dsa_cap_;
  // Align drop count up to a multiple of idx_kpool so remaining pooled_k boundaries stay exact.
  int drop_count = ((need_drop + kpool - 1) / kpool) * kpool;
  const int max_drop = ((sl.active_len - n_sinks) / kpool) * kpool;
  if (drop_count > max_drop) {
    // Allow dropping sinks as well if a single chunk nearly fills the entire tiny window.
    n_sinks = 0;
    drop_count = ((need_drop + kpool - 1) / kpool) * kpool;
    const int full_max_drop = (sl.active_len / kpool) * kpool;
    drop_count = std::min(drop_count, full_max_drop);
  }
  if (drop_count <= 0 || sl.active_len - drop_count + incoming_T > slot_dsa_cap_) {
    throw std::runtime_error("Glm5CudaRunner: cannot free enough thermal DSA window for incoming chunk");
  }

  check_cuda_call(cudaStreamSynchronize(stream_), "Glm5CudaRunner::compact_slot_thermal sync before D2H");

  const int n_dsa = cfg_.num_dsa_layers();
  if (n_dsa > 0) {
    if (!sl.thermal_store) {
      ingine::thermal_multi::ThermalKvGeometry geom = glm5_build_thermal_geometry(cfg_);
      geom.micro_page_tokens = std::min(geom.micro_page_tokens, std::max(kpool, drop_count));
      geom.sub_block_tokens = std::min(geom.sub_block_tokens, geom.micro_page_tokens);
      sl.thermal_store = std::make_shared<ingine::thermal_multi::DeepMetalMultiStore>(geom, thermal_host_ram_cap_bytes_);
    }

    const std::size_t kv_eb = glm5_dsa_storage_elem_bytes(kv_storage_);
    const std::size_t idx_eb = glm5_dsa_storage_elem_bytes(indexer_storage_);
    const std::size_t ckv_row_bytes = static_cast<std::size_t>(cfg_.kv_lora_rank) * kv_eb;
    const std::size_t idx_row_bytes = static_cast<std::size_t>(cfg_.idx_key_dim) * idx_eb;

    std::vector<std::vector<float>> drop_c_kv(static_cast<std::size_t>(n_dsa));
    std::vector<std::vector<float>> drop_ik(static_cast<std::size_t>(n_dsa));
    std::vector<std::vector<float>> drop_ig(static_cast<std::size_t>(n_dsa));

    int d_idx = 0;
    for (int il = 0; il < cfg_.n_layers; ++il) {
      if (cfg_.is_kda_layer(il)) continue;
      const auto& st = sl.layers[static_cast<std::size_t>(il)];
      const auto raw_ckv = download_bytes_offset(st.c_kv, static_cast<std::size_t>(n_sinks) * ckv_row_bytes,
                                                 static_cast<std::size_t>(drop_count) * ckv_row_bytes, stream_);
      const auto raw_ik = download_bytes_offset(st.ik, static_cast<std::size_t>(n_sinks) * idx_row_bytes,
                                                static_cast<std::size_t>(drop_count) * idx_row_bytes, stream_);
      const auto raw_ig = download_bytes_offset(st.ig, static_cast<std::size_t>(n_sinks) * idx_row_bytes,
                                                static_cast<std::size_t>(drop_count) * idx_row_bytes, stream_);
      check_cuda_call(cudaStreamSynchronize(stream_), "Glm5CudaRunner::compact_slot_thermal D2H layer");
      drop_c_kv[static_cast<std::size_t>(d_idx)] = decode_dsa_storage_bytes_to_f32(raw_ckv, kv_storage_);
      drop_ik[static_cast<std::size_t>(d_idx)] = decode_dsa_storage_bytes_to_f32(raw_ik, indexer_storage_);
      drop_ig[static_cast<std::size_t>(d_idx)] = decode_dsa_storage_bytes_to_f32(raw_ig, indexer_storage_);
      ++d_idx;
    }

    const int page_cap = std::max(1, sl.thermal_store->geometry().micro_page_tokens);
    for (int off = 0; off < drop_count; off += page_cap) {
      const int n_tok = std::min(page_cap, drop_count - off);
      std::vector<std::vector<float>> sub_ckv(static_cast<std::size_t>(n_dsa));
      std::vector<std::vector<float>> sub_ik(static_cast<std::size_t>(n_dsa));
      std::vector<std::vector<float>> sub_ig(static_cast<std::size_t>(n_dsa));
      for (int d = 0; d < n_dsa; ++d) {
        const auto du = static_cast<std::size_t>(d);
        const std::size_t ckv_beg = static_cast<std::size_t>(off) * static_cast<std::size_t>(cfg_.kv_lora_rank);
        const std::size_t ckv_cnt = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(cfg_.kv_lora_rank);
        sub_ckv[du].assign(drop_c_kv[du].begin() + static_cast<std::ptrdiff_t>(ckv_beg),
                           drop_c_kv[du].begin() + static_cast<std::ptrdiff_t>(ckv_beg + ckv_cnt));
        const std::size_t idx_beg = static_cast<std::size_t>(off) * static_cast<std::size_t>(cfg_.idx_key_dim);
        const std::size_t idx_cnt = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(cfg_.idx_key_dim);
        sub_ik[du].assign(drop_ik[du].begin() + static_cast<std::ptrdiff_t>(idx_beg),
                          drop_ik[du].begin() + static_cast<std::ptrdiff_t>(idx_beg + idx_cnt));
        sub_ig[du].assign(drop_ig[du].begin() + static_cast<std::ptrdiff_t>(idx_beg),
                          drop_ig[du].begin() + static_cast<std::ptrdiff_t>(idx_beg + idx_cnt));
      }
      const std::int64_t lstart =
          (n_sinks + off < static_cast<int>(sl.active_logical_positions.size()))
              ? sl.active_logical_positions[static_cast<std::size_t>(n_sinks + off)]
              : static_cast<std::int64_t>(n_sinks + off);
      std::vector<std::int32_t> page_toks;
      page_toks.reserve(static_cast<std::size_t>(n_tok));
      for (int t = 0; t < n_tok; ++t) {
        const std::int64_t lp =
            (n_sinks + off + t < static_cast<int>(sl.active_logical_positions.size()))
                ? sl.active_logical_positions[static_cast<std::size_t>(n_sinks + off + t)]
                : -1;
        if (lp >= 0 && static_cast<std::size_t>(lp) < sl.committed_tokens.size()) {
          page_toks.push_back(sl.committed_tokens[static_cast<std::size_t>(lp)]);
        }
      }
      const int pid = glm5_pack_dsa_micro_page_to_thermal(
          *sl.thermal_store, cfg_, lstart, n_tok, sub_ckv, sub_ik, sub_ig, 1.0,
          (static_cast<int>(page_toks.size()) == n_tok) ? &page_toks : nullptr);
      if (pid < 0) {
        throw std::runtime_error("Glm5CudaRunner: Thermal KV Q4_0 compaction failed (host RAM cap or geometry mismatch)");
      }
    }

    // Shift surviving suffix [n_sinks + drop_count .. sl.active_len) down to [n_sinks .. new_active_len)
    // using a non-overlapping temporary device buffer (no overlapping cudaMemcpy UB).
    const int suffix_len = sl.active_len - (n_sinks + drop_count);
    const int new_active_len = sl.active_len - drop_count;
    const bool use_fp32_dsa_path =
        (!quantized_weights_ && kv_storage_ == Glm5DsaStorageFormat::FP32 &&
         indexer_storage_ == Glm5DsaStorageFormat::FP32);

    if (suffix_len > 0) {
      const std::size_t shift_ckv_bytes = static_cast<std::size_t>(suffix_len) * ckv_row_bytes;
      const std::size_t shift_idx_bytes = static_cast<std::size_t>(suffix_len) * idx_row_bytes;
      ingine::DeviceBuffer tmp_shift(std::max(shift_ckv_bytes, shift_idx_bytes));

      auto shift_buf = [&](ingine::DeviceBuffer& buf, std::size_t row_bytes) {
        const std::size_t bytes = static_cast<std::size_t>(suffix_len) * row_bytes;
        auto* base = static_cast<std::byte*>(buf.p);
        check_cuda_call(cudaMemcpyAsync(tmp_shift.p, base + static_cast<std::size_t>(n_sinks + drop_count) * row_bytes,
                                        bytes, cudaMemcpyDeviceToDevice, stream_),
                        "compact_slot_thermal shift->tmp");
        check_cuda_call(cudaMemcpyAsync(base + static_cast<std::size_t>(n_sinks) * row_bytes, tmp_shift.p, bytes,
                                        cudaMemcpyDeviceToDevice, stream_),
                        "compact_slot_thermal tmp->dst");
      };

      const int first_pool = n_sinks / kpool;
      const int total_new_pools = new_active_len / kpool;
      const int n_recompute_pools = std::max(0, total_new_pools - first_pool);

      for (int il = 0; il < cfg_.n_layers; ++il) {
        if (cfg_.is_kda_layer(il)) continue;
        auto& st = sl.layers[static_cast<std::size_t>(il)];
        const auto& lw = layers_[static_cast<std::size_t>(il)];
        shift_buf(st.c_kv, ckv_row_bytes);
        shift_buf(st.ik, idx_row_bytes);
        shift_buf(st.ig, idx_row_bytes);
        if (n_recompute_pools > 0) {
          if (use_fp32_dsa_path) {
            glm5_cuda_dsa_pool_keys(static_cast<const float*>(st.ik.p), static_cast<const float*>(st.ig.p),
                                    static_cast<const float*>(lw.idx_ape.p), static_cast<float*>(st.pooled_k.p),
                                    first_pool, n_recompute_pools, kpool, cfg_.idx_key_dim, stream_);
          } else {
            glm5_cuda_dsa_pool_keys_typed(st.ik.p, st.ig.p, indexer_storage_, static_cast<const float*>(lw.idx_ape.p),
                                          st.pooled_k.p, first_pool, n_recompute_pools, kpool, cfg_.idx_key_dim,
                                          stream_);
          }
        }
      }
      check_cuda_call(cudaStreamSynchronize(stream_), "Glm5CudaRunner::compact_slot_thermal finish shift");
    }
  }

  sl.active_logical_positions.erase(
      sl.active_logical_positions.begin() + static_cast<std::ptrdiff_t>(n_sinks),
      sl.active_logical_positions.begin() + static_cast<std::ptrdiff_t>(n_sinks + drop_count));
  sl.active_len -= drop_count;
  sl.thermal_active = true;
  ++sl.thermal_compactions;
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
  h_logits_pinned_ = ingine::MappedHostBuffer{};
  h_logits_cap_ = 0;
}

void Glm5CudaRunner::ensure_scratch(int T, int total_pools, int logits_rows_needed) {
  const int need_T = std::max(scratch_T_cap_, T);
  const int need_pools = std::max(scratch_pool_cap_, std::max(1, total_pools));
  const int need_logits = std::max(scratch_logits_rows_cap_, std::max(1, logits_rows_needed));
  if (need_T <= scratch_T_cap_ && need_pools <= scratch_pool_cap_ && need_logits <= scratch_logits_rows_cap_) {
    return;
  }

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
  return forward_chunk_impl(0, tokens, false, true, trace, route_overrides);
}

std::vector<float> Glm5CudaRunner::forward_chunk_last_logits(std::span<const std::int32_t> tokens) {
  return forward_chunk_impl(0, tokens, true, true, nullptr, nullptr);
}

void Glm5CudaRunner::forward_chunk_no_logits(std::span<const std::int32_t> tokens) {
  (void)forward_chunk_impl(0, tokens, true, false, nullptr, nullptr);
}

std::vector<float> Glm5CudaRunner::forward_chunk_slot(int slot, std::span<const std::int32_t> tokens,
                                                      bool last_token_only, bool compute_logits,
                                                      Glm5ForwardTrace* trace,
                                                      const Glm5RouteOverrideSpec* route_overrides) {
  return forward_chunk_impl(slot, tokens, last_token_only, compute_logits, trace, route_overrides);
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
    run_linear_dev(lw.ffn_gate_inp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_moe_logits_.p), probes,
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

void Glm5CudaRunner::upload_tokens_pinned_async(std::span<const std::int32_t> tokens) {
  if (tokens.empty()) return;
  if (tokens.size() > h_tokens_cap_) {
    const std::size_t next_cap = std::max<std::size_t>(tokens.size(), 64u);
    ingine::MappedHostBuffer next_buf(next_cap * sizeof(std::int32_t));
    h_tokens_pinned_ = std::move(next_buf);
    h_tokens_cap_ = next_cap;
  }
  const std::size_t bytes = tokens.size() * sizeof(std::int32_t);
  std::memcpy(h_tokens_pinned_.data(), tokens.data(), bytes);
  check_cuda_call(cudaMemcpyAsync(d_tokens_.p, h_tokens_pinned_.data(), bytes, cudaMemcpyHostToDevice, stream_),
                  "cudaMemcpyAsync d_tokens pinned");
}

std::vector<float> Glm5CudaRunner::download_logits_pinned(std::size_t count) {
  if (count == 0) return {};
  if (count > h_logits_cap_) {
    ingine::MappedHostBuffer next_buf(count * sizeof(float));
    h_logits_pinned_ = std::move(next_buf);
    h_logits_cap_ = count;
  }
  const std::size_t bytes = count * sizeof(float);
  check_cuda_call(cudaMemcpyAsync(h_logits_pinned_.data(), d_logits_.p, bytes, cudaMemcpyDeviceToHost, stream_),
                  "cudaMemcpyAsync d_logits pinned");
  check_cuda_call(cudaStreamSynchronize(stream_), "cudaStreamSynchronize d_logits pinned");
  const auto* src = static_cast<const float*>(h_logits_pinned_.data());
  return std::vector<float>(src, src + count);
}

std::vector<float> Glm5CudaRunner::forward_chunk_impl(int slot, std::span<const std::int32_t> tokens,
                                                      bool last_token_only, bool compute_logits,
                                                      Glm5ForwardTrace* trace,
                                                      const Glm5RouteOverrideSpec* route_overrides) {
  check_slot_id(slot);
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  if (tokens.empty()) {
    throw std::invalid_argument("Glm5CudaRunner::forward_chunk: tokens cannot be empty");
  }
  auto& sl = slots_[static_cast<std::size_t>(slot)];
  const int logical_pos0 = static_cast<int>(sl.committed_tokens.size());
  const int T = static_cast<int>(tokens.size());
  if (logical_pos0 + T > max_ctx_) {
    throw std::invalid_argument("Glm5CudaRunner::forward_chunk: total tokens exceed max_ctx");
  }
  for (std::int32_t tok : tokens) {
    if (tok < 0 || tok >= cfg_.vocab_size) {
      throw std::out_of_range("Glm5CudaRunner::forward_chunk: token id out of vocab");
    }
  }

  compact_slot_thermal_if_needed(slot, T);
  const int pos0 = sl.active_len;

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
    run_linear_dev(w, x, y, rows, out_dim, in_dim);
  };

  auto maybe_record = [&](const std::string& key, const ingine::DeviceBuffer& buf, std::size_t count) {
    if (trace != nullptr) trace->seams[key] = download_f32(buf, count, stream_);
  };
  auto maybe_record_i32 = [&](const std::string& key, const ingine::DeviceBuffer& buf, std::size_t count) {
    if (trace != nullptr) trace->int_seams[key] = download_i32(buf, count, stream_);
  };

  if (compute_logits) {
    upload_tokens_pinned_async(tokens);
  } else {
    check_cuda_call(cudaMemcpyAsync(d_tokens_.p, tokens.data(), static_cast<std::size_t>(T) * sizeof(std::int32_t),
                                    cudaMemcpyHostToDevice, stream_),
                    "cudaMemcpyAsync d_tokens");
  }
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
    auto& st = sl.layers[static_cast<std::size_t>(il)];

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
          const int gpos = logical_pos0 + t;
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

      const int ff_sh = lw.ff_exp * cfg_.n_expert_shared;
      const bool overlap_shexp = (expert_tier_ != nullptr && ff_sh > 0 && !expert_tier_->layer_all_hot(il));
      if (overlap_shexp) {
        // Kick off async pinned D2H of top-k routing IDs on dma_ stream, then immediately
        // execute the independent shared expert on compute stream to overlap GPU compute
        // with routing D2H + warm/cold expert staging.
        expert_tier_->prefetch_topk_async(il, static_cast<const std::int32_t*>(d_topk_ids_.p), T, stream_);
        run_linear(lw.ffn_gate_shexp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_gate_.p), T,
                   ff_sh, H);
        run_linear(lw.ffn_up_shexp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_up_.p), T, ff_sh,
                   H);
        glm5_cuda_swiglu_clamp(static_cast<const float*>(d_ffn_gate_.p), static_cast<const float*>(d_ffn_up_.p),
                               static_cast<float*>(d_ffn_act_.p), T * ff_sh, cfg_.swiglu_limit_shexp, stream_);
        run_linear(lw.ffn_down_shexp, static_cast<const float*>(d_ffn_act_.p), static_cast<float*>(d_shexp_out_.p), T,
                   H, ff_sh);
        expert_tier_->execute_moe_layer(
            il, static_cast<const float*>(d_normed_.p), static_cast<const std::int32_t*>(d_topk_ids_.p),
            static_cast<const float*>(d_topk_weights_.p), static_cast<float*>(d_exp_hidden_.p),
            static_cast<float*>(d_moe_out_.p), T, stream_, /*topk_already_prefetched=*/true);
        maybe_record("ffn_moe_out-" + std::to_string(il), d_moe_out_, static_cast<std::size_t>(T) * H);
        maybe_record("ffn_shexp-" + std::to_string(il), d_shexp_out_, static_cast<std::size_t>(T) * H);
        glm5_cuda_add_inplace(static_cast<float*>(d_moe_out_.p), static_cast<const float*>(d_shexp_out_.p), T * H,
                              stream_);
      } else {
        if (expert_tier_ != nullptr) {
          expert_tier_->execute_moe_layer(
              il, static_cast<const float*>(d_normed_.p), static_cast<const std::int32_t*>(d_topk_ids_.p),
              static_cast<const float*>(d_topk_weights_.p), static_cast<float*>(d_exp_hidden_.p),
              static_cast<float*>(d_moe_out_.p), T, stream_);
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

  auto commit_slot_meta = [&]() {
    for (int t = 0; t < T; ++t) {
      sl.active_logical_positions.push_back(static_cast<std::int64_t>(logical_pos0 + t));
    }
    sl.committed_tokens.insert(sl.committed_tokens.end(), tokens.begin(), tokens.end());
    sl.active_len += T;
  };

  if (!compute_logits) {
    if (expert_tier_ != nullptr) update_peak_device_bytes();
    commit_slot_meta();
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

  std::vector<float> logits = download_logits_pinned(static_cast<std::size_t>(out_rows) * cfg_.vocab_size);
  if (trace != nullptr && !last_token_only) trace->seams["result_output"] = logits;
  if (expert_tier_ != nullptr) update_peak_device_bytes();
  commit_slot_meta();
  return logits;
}

std::vector<float> Glm5CudaRunner::forward_batched_decode_slots(std::span<const int> slot_ids,
                                                                std::span<const std::int32_t> tokens) {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  if (slot_ids.empty() || slot_ids.size() != tokens.size()) {
    throw std::invalid_argument("Glm5CudaRunner::forward_batched_decode_slots: slot_ids/tokens mismatch or empty");
  }
  const int B = static_cast<int>(slot_ids.size());
  if (B == 1) {
    return forward_chunk_impl(slot_ids[0], tokens, true, true, nullptr, nullptr);
  }

  std::unordered_set<int> seen_slots;
  seen_slots.reserve(static_cast<std::size_t>(B));
  int max_total_pools = 0;
  for (int b = 0; b < B; ++b) {
    const int sid = slot_ids[static_cast<std::size_t>(b)];
    check_slot_id(sid);
    if (!seen_slots.insert(sid).second) {
      throw std::invalid_argument("Glm5CudaRunner::forward_batched_decode_slots: duplicate slot id " +
                                  std::to_string(sid));
    }
    const std::int32_t tok = tokens[static_cast<std::size_t>(b)];
    if (tok < 0 || tok >= cfg_.vocab_size) {
      throw std::out_of_range("Glm5CudaRunner::forward_batched_decode_slots: token id out of vocab");
    }
    const auto& sl = slots_[static_cast<std::size_t>(sid)];
    if (static_cast<int>(sl.committed_tokens.size()) + 1 > max_ctx_) {
      throw std::invalid_argument("Glm5CudaRunner::forward_batched_decode_slots: slot exceeds max_ctx");
    }
    compact_slot_thermal_if_needed(sid, 1);
    const int pools_b = (slots_[static_cast<std::size_t>(sid)].active_len + 1) / cfg_.idx_kpool;
    max_total_pools = std::max(max_total_pools, pools_b);
  }

  if (expert_tier_ != nullptr) {
    expert_tier_->ensure_ready();
  }
  ensure_scratch(B, max_total_pools, B);

  const int H = cfg_.n_embd;
  const int hc = cfg_.hc_mult;
  const int hc_mix = cfg_.hc_mix_dim();
  const int d_inner = cfg_.kda_inner_dim();
  const int nh_kda = cfg_.kda_num_heads;
  const int dk = cfg_.kda_head_dim;

  auto run_linear = [&](const QuantDeviceTensor& w, const float* x, float* y, int rows, int out_dim, int in_dim) {
    run_linear_dev(w, x, y, rows, out_dim, in_dim);
  };

  upload_tokens_pinned_async(tokens);
  if (!quantized_weights_ || token_embd_.type_id == 0u) {
    glm5_cuda_embed_hc_init(static_cast<const float*>(token_embd_.buf.p),
                            static_cast<const std::int32_t*>(d_tokens_.p), static_cast<float*>(d_R_a_.p), B, hc, H,
                            stream_);
  } else {
    glm5_cuda_embed_hc_init_quant(token_embd_.type_id, token_embd_.buf.p,
                                  static_cast<const std::int32_t*>(d_tokens_.p), static_cast<float*>(d_R_a_.p), B, hc,
                                  H, stream_);
  }

  ingine::DeviceBuffer* R_cur = &d_R_a_;
  ingine::DeviceBuffer* R_next = &d_R_b_;

  auto run_hc_pre_dev = [&](const HcHalfWeights& hw) {
    glm5_cuda_rmsnorm(static_cast<const float*>(R_cur->p), nullptr, static_cast<float*>(d_hc_flat_.p), hc * H, B,
                      cfg_.norm_rms_eps, stream_);
    run_linear(hw.fn, static_cast<const float*>(d_hc_flat_.p), static_cast<float*>(d_hc_mixes_.p), B, hc_mix, hc * H);
    glm5_cuda_hc_pre_params(static_cast<const float*>(d_hc_mixes_.p), static_cast<const float*>(hw.scale.p),
                            static_cast<const float*>(hw.base.p), static_cast<float*>(d_hc_pre_.p),
                            static_cast<float*>(d_hc_post_.p), static_cast<float*>(d_hc_comb_.p), B, hc,
                            cfg_.hc_sinkhorn_iters, cfg_.hc_eps, stream_);
    glm5_cuda_hc_mix_input(static_cast<const float*>(R_cur->p), static_cast<const float*>(d_hc_pre_.p),
                           static_cast<float*>(d_mixed_.p), B, hc, H, stream_);
  };

  const bool use_fp32_dsa_path =
      (!quantized_weights_ && kv_storage_ == Glm5DsaStorageFormat::FP32 &&
       indexer_storage_ == Glm5DsaStorageFormat::FP32);

  for (int il = 0; il < cfg_.n_layers; ++il) {
    const auto& lw = layers_[static_cast<std::size_t>(il)];

    run_hc_pre_dev(lw.hc_attn);
    glm5_cuda_rmsnorm(static_cast<const float*>(d_mixed_.p), static_cast<const float*>(lw.attn_norm.p),
                      static_cast<float*>(d_normed_.p), H, B, cfg_.norm_rms_eps, stream_);

    if (lw.is_kda) {
      // Batched M=B projections.
      run_linear(lw.attn_q, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_q_proj_.p), B, d_inner, H);
      run_linear(lw.attn_k, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_k_proj_.p), B, d_inner, H);
      run_linear(lw.attn_v, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_v_proj_.p), B, d_inner, H);

      // Per-slot isolated causal conv1d state updates.
      for (int b = 0; b < B; ++b) {
        auto& st = slots_[static_cast<std::size_t>(slot_ids[static_cast<std::size_t>(b)])]
                       .layers[static_cast<std::size_t>(il)];
        const std::size_t off = static_cast<std::size_t>(b) * static_cast<std::size_t>(d_inner);
        glm5_cuda_conv1d_silu_stateful(static_cast<const float*>(d_q_proj_.p) + off,
                                        static_cast<const float*>(lw.conv_q.p), static_cast<float*>(st.conv_q.p),
                                        static_cast<float*>(d_q_conv_.p) + off, 1, d_inner, cfg_.ssm_d_conv, stream_);
        glm5_cuda_conv1d_silu_stateful(static_cast<const float*>(d_k_proj_.p) + off,
                                        static_cast<const float*>(lw.conv_k.p), static_cast<float*>(st.conv_k.p),
                                        static_cast<float*>(d_k_conv_.p) + off, 1, d_inner, cfg_.ssm_d_conv, stream_);
        glm5_cuda_conv1d_silu_stateful(static_cast<const float*>(d_v_proj_.p) + off,
                                        static_cast<const float*>(lw.conv_v.p), static_cast<float*>(st.conv_v.p),
                                        static_cast<float*>(d_v_conv_.p) + off, 1, d_inner, cfg_.ssm_d_conv, stream_);
      }

      // Batched M=B gate / beta / L2 norm.
      run_linear(lw.ssm_f_a, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_fa_.p), B, dk, H);
      run_linear(lw.ssm_f_b, static_cast<const float*>(d_fa_.p), static_cast<float*>(d_g1_.p), B, d_inner, dk);
      glm5_cuda_kda_g1(static_cast<const float*>(d_g1_.p), static_cast<const float*>(lw.ssm_dt_bias.p),
                       static_cast<const float*>(lw.ssm_a.p), static_cast<float*>(d_g1_.p), B, nh_kda, dk,
                       cfg_.kda_gate_lower_bound, stream_);
      run_linear(lw.ssm_beta, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_beta_.p), B, nh_kda, H);
      glm5_cuda_sigmoid_inplace(static_cast<float*>(d_beta_.p), B * nh_kda, stream_);
      glm5_cuda_l2norm_rows_inplace(static_cast<float*>(d_q_conv_.p), dk, B * nh_kda, 1e-6f, stream_);
      glm5_cuda_l2norm_rows_inplace(static_cast<float*>(d_k_conv_.p), dk, B * nh_kda, 1e-6f, stream_);

      // Per-slot isolated recurrent KDA scan updates.
      for (int b = 0; b < B; ++b) {
        auto& st = slots_[static_cast<std::size_t>(slot_ids[static_cast<std::size_t>(b)])]
                       .layers[static_cast<std::size_t>(il)];
        const std::size_t off = static_cast<std::size_t>(b) * static_cast<std::size_t>(d_inner);
        const std::size_t beta_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(nh_kda);
        glm5_cuda_kda_scan_stateful(static_cast<const float*>(d_q_conv_.p) + off,
                                    static_cast<const float*>(d_k_conv_.p) + off,
                                    static_cast<const float*>(d_v_conv_.p) + off,
                                    static_cast<const float*>(d_g1_.p) + off,
                                    static_cast<const float*>(d_beta_.p) + beta_off, static_cast<float*>(st.S.p),
                                    static_cast<float*>(d_kda_o_.p) + off, 1, nh_kda, dk, stream_);
      }

      // Batched M=B output gate + projection.
      run_linear(lw.ssm_g_a, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ga_.p), B, dk, H);
      run_linear(lw.ssm_g_b, static_cast<const float*>(d_ga_.p), static_cast<float*>(d_g2_.p), B, d_inner, dk);
      glm5_cuda_rmsnorm(static_cast<const float*>(d_kda_o_.p), static_cast<const float*>(lw.ssm_norm.p),
                        static_cast<float*>(d_kda_normed_.p), dk, B * nh_kda, cfg_.norm_rms_eps, stream_);
      glm5_cuda_mul_sigmoid_inplace(static_cast<float*>(d_kda_normed_.p), static_cast<const float*>(d_g2_.p),
                                    B * d_inner, stream_);
      run_linear(lw.attn_output, static_cast<const float*>(d_kda_normed_.p), static_cast<float*>(d_block_out_.p), B, H,
                 d_inner);
    } else {
      // Batched M=B MLA & indexer projections.
      run_linear(lw.attn_q_a, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_qr_proj_.p), B,
                 cfg_.q_lora_rank, H);
      glm5_cuda_rmsnorm(static_cast<const float*>(d_qr_proj_.p), static_cast<const float*>(lw.attn_q_a_norm.p),
                        static_cast<float*>(d_qr_.p), cfg_.q_lora_rank, B, cfg_.norm_rms_eps, stream_);
      run_linear(lw.attn_q_b, static_cast<const float*>(d_qr_.p), static_cast<float*>(d_q_mla_.p), B,
                 cfg_.n_head * cfg_.qk_nope_head_dim, cfg_.q_lora_rank);
      run_linear(lw.attn_kv_a_mqa, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_kv_proj_.p), B,
                 cfg_.kv_lora_rank, H);
      glm5_cuda_rmsnorm(static_cast<const float*>(d_kv_proj_.p), static_cast<const float*>(lw.attn_kv_a_norm.p),
                        static_cast<float*>(d_kv_cmpr_.p), cfg_.kv_lora_rank, B, cfg_.norm_rms_eps, stream_);
      if (!quantized_weights_ || lw.attn_k_b.type_id == 0u) {
        glm5_cuda_mla_absorb_q(static_cast<const float*>(lw.attn_k_b.buf.p), static_cast<const float*>(d_q_mla_.p),
                               static_cast<float*>(d_q_abs_.p), B, cfg_.n_head, cfg_.kv_lora_rank,
                               cfg_.qk_nope_head_dim, stream_);
      } else {
        glm5_cuda_mla_absorb_q_quant(lw.attn_k_b.type_id, lw.attn_k_b.buf.p, static_cast<const float*>(d_q_mla_.p),
                                     static_cast<float*>(d_q_abs_.p), B, cfg_.n_head, cfg_.kv_lora_rank,
                                     cfg_.qk_nope_head_dim, stream_);
      }
      run_linear(lw.idx_q_b, static_cast<const float*>(d_qr_.p), static_cast<float*>(d_iq_.p), B,
                 cfg_.idx_n_head * cfg_.idx_key_dim, cfg_.q_lora_rank);
      run_linear(lw.idx_k, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ik_proj_.p), B,
                 cfg_.idx_key_dim, H);
      glm5_cuda_layernorm(static_cast<const float*>(d_ik_proj_.p), static_cast<const float*>(lw.idx_k_norm_w.p),
                          static_cast<const float*>(lw.idx_k_norm_b.p), static_cast<float*>(d_ik_.p),
                          cfg_.idx_key_dim, B, cfg_.norm_eps, stream_);
      run_linear(lw.idx_gate, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ig_.p), B,
                 cfg_.idx_key_dim, H);
      run_linear(lw.idx_proj, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_idx_weights_.p), B,
                 cfg_.idx_n_head, H);
      const float w_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.idx_key_dim * cfg_.idx_n_head));
      glm5_cuda_dsa_scale_weights(static_cast<float*>(d_idx_weights_.p), B * cfg_.idx_n_head, w_scale, stream_);

      // Per-slot isolated DSA cache append, pooling, cell selection, and sparse attention.
      for (int b = 0; b < B; ++b) {
        const int sid = slot_ids[static_cast<std::size_t>(b)];
        auto& sl = slots_[static_cast<std::size_t>(sid)];
        auto& st = sl.layers[static_cast<std::size_t>(il)];
        const int pos0 = sl.active_len;
        const int total_pools = (pos0 + 1) / cfg_.idx_kpool;
        const int first_pool = pos0 / cfg_.idx_kpool;
        const int n_new_pools = total_pools - first_pool;

        const float* kv_b = static_cast<const float*>(d_kv_cmpr_.p) +
                            static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg_.kv_lora_rank);
        const float* ik_b =
            static_cast<const float*>(d_ik_.p) + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg_.idx_key_dim);
        const float* ig_b =
            static_cast<const float*>(d_ig_.p) + static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg_.idx_key_dim);
        const float* iq_b = static_cast<const float*>(d_iq_.p) +
                            static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg_.idx_n_head) *
                                static_cast<std::size_t>(cfg_.idx_key_dim);
        const float* iw_b = static_cast<const float*>(d_idx_weights_.p) +
                            static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg_.idx_n_head);
        const float* qabs_b = static_cast<const float*>(d_q_abs_.p) +
                              static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg_.n_head) *
                                  static_cast<std::size_t>(cfg_.kv_lora_rank);
        float* kqv_b = static_cast<float*>(d_kqv_out_.p) +
                       static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg_.n_head) *
                           static_cast<std::size_t>(cfg_.v_head_dim);

        if (use_fp32_dsa_path) {
          glm5_cuda_dsa_append_cache(kv_b, ik_b, ig_b, static_cast<float*>(st.c_kv.p), static_cast<float*>(st.ik.p),
                                     static_cast<float*>(st.ig.p), pos0, 1, cfg_.kv_lora_rank, cfg_.idx_key_dim,
                                     stream_);
          glm5_cuda_dsa_pool_keys(static_cast<const float*>(st.ik.p), static_cast<const float*>(st.ig.p),
                                  static_cast<const float*>(lw.idx_ape.p), static_cast<float*>(st.pooled_k.p),
                                  first_pool, n_new_pools, cfg_.idx_kpool, cfg_.idx_key_dim, stream_);
        } else {
          glm5_cuda_dsa_append_cache_typed(kv_b, ik_b, ig_b, st.c_kv.p, st.ik.p, st.ig.p, kv_storage_, indexer_storage_,
                                           pos0, 1, cfg_.kv_lora_rank, cfg_.idx_key_dim, stream_);
          glm5_cuda_dsa_pool_keys_typed(st.ik.p, st.ig.p, indexer_storage_, static_cast<const float*>(lw.idx_ape.p),
                                        st.pooled_k.p, first_pool, n_new_pools, cfg_.idx_kpool, cfg_.idx_key_dim,
                                        stream_);
        }

        const float* scores_ptr = (total_pools > 0) ? static_cast<const float*>(d_idx_scores_.p) : nullptr;
        std::uint8_t* used_ptr = (total_pools > 0) ? static_cast<std::uint8_t*>(d_pool_used_.p) : nullptr;
        if (total_pools > 0) {
          if (use_fp32_dsa_path) {
            glm5_cuda_dsa_score_pools(iq_b, static_cast<const float*>(st.pooled_k.p), iw_b,
                                      static_cast<float*>(d_idx_scores_.p), 1, total_pools, cfg_.idx_n_head,
                                      cfg_.idx_key_dim, stream_);
          } else {
            glm5_cuda_dsa_score_pools_typed(iq_b, st.pooled_k.p, indexer_storage_, iw_b,
                                            static_cast<float*>(d_idx_scores_.p), 1, total_pools, cfg_.idx_n_head,
                                            cfg_.idx_key_dim, stream_);
          }
        }
        glm5_cuda_dsa_select_cells(scores_ptr, used_ptr, static_cast<std::int32_t*>(d_cell_counts_.p),
                                   static_cast<std::int32_t*>(d_cell_indices_.p), pos0, 1, total_pools, cfg_.idx_kpool,
                                   cfg_.idx_top_k, cfg_.idx_kpool_select_tail, max_cells_, stream_);
        if (use_fp32_dsa_path) {
          glm5_cuda_mla_sparse_attn(qabs_b, static_cast<const float*>(st.c_kv.p),
                                    static_cast<const float*>(lw.attn_v_b.buf.p),
                                    static_cast<const std::int32_t*>(d_cell_counts_.p),
                                    static_cast<const std::int32_t*>(d_cell_indices_.p),
                                    static_cast<float*>(d_attn_logits_.p), kqv_b, 1, cfg_.n_head, cfg_.kv_lora_rank,
                                    cfg_.qk_nope_head_dim, cfg_.v_head_dim, max_cells_, stream_);
        } else {
          glm5_cuda_mla_sparse_attn_quant(qabs_b, st.c_kv.p, kv_storage_, lw.attn_v_b.type_id, lw.attn_v_b.buf.p,
                                          static_cast<const std::int32_t*>(d_cell_counts_.p),
                                          static_cast<const std::int32_t*>(d_cell_indices_.p),
                                          static_cast<float*>(d_attn_logits_.p), kqv_b, 1, cfg_.n_head,
                                          cfg_.kv_lora_rank, cfg_.qk_nope_head_dim, cfg_.v_head_dim, max_cells_,
                                          stream_);
        }
      }

      run_linear(lw.attn_output, static_cast<const float*>(d_kqv_out_.p), static_cast<float*>(d_block_out_.p), B, H,
                 cfg_.n_head * cfg_.v_head_dim);
    }

    // Batched M=B mHC post + FFN/MoE.
    glm5_cuda_hc_post(static_cast<const float*>(d_block_out_.p), static_cast<const float*>(R_cur->p),
                      static_cast<const float*>(d_hc_post_.p), static_cast<const float*>(d_hc_comb_.p),
                      static_cast<float*>(R_next->p), B, hc, H, stream_);
    std::swap(R_cur, R_next);

    run_hc_pre_dev(lw.hc_ffn);
    glm5_cuda_rmsnorm(static_cast<const float*>(d_mixed_.p), static_cast<const float*>(lw.ffn_norm.p),
                      static_cast<float*>(d_normed_.p), H, B, cfg_.norm_rms_eps, stream_);

    if (lw.is_dense_ffn) {
      run_linear(lw.ffn_gate, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_gate_.p), B, cfg_.n_ff,
                 H);
      run_linear(lw.ffn_up, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_up_.p), B, cfg_.n_ff, H);
      glm5_cuda_swiglu_clamp(static_cast<const float*>(d_ffn_gate_.p), static_cast<const float*>(d_ffn_up_.p),
                             static_cast<float*>(d_ffn_act_.p), B * cfg_.n_ff, cfg_.swiglu_limit_shexp, stream_);
      run_linear(lw.ffn_down, static_cast<const float*>(d_ffn_act_.p), static_cast<float*>(d_block_out_.p), B, H,
                 cfg_.n_ff);
    } else {
      run_linear(lw.ffn_gate_inp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_moe_logits_.p), B,
                 cfg_.n_expert, H);
      glm5_cuda_moe_route(static_cast<const float*>(d_moe_logits_.p), static_cast<const float*>(lw.exp_probs_b.p),
                          static_cast<float*>(d_moe_probs_.p), static_cast<float*>(d_moe_biased_.p),
                          static_cast<std::int32_t*>(d_topk_ids_.p), static_cast<float*>(d_topk_weights_.p), B,
                          cfg_.n_expert, cfg_.n_expert_used, cfg_.expert_weights_norm, cfg_.expert_weights_scale,
                          stream_);
      const int ff_sh = lw.ff_exp * cfg_.n_expert_shared;
      const bool overlap_shexp = (expert_tier_ != nullptr && ff_sh > 0 && !expert_tier_->layer_all_hot(il));
      if (overlap_shexp) {
        expert_tier_->prefetch_topk_async(il, static_cast<const std::int32_t*>(d_topk_ids_.p), B, stream_);
        run_linear(lw.ffn_gate_shexp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_gate_.p), B,
                   ff_sh, H);
        run_linear(lw.ffn_up_shexp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_up_.p), B, ff_sh,
                   H);
        glm5_cuda_swiglu_clamp(static_cast<const float*>(d_ffn_gate_.p), static_cast<const float*>(d_ffn_up_.p),
                               static_cast<float*>(d_ffn_act_.p), B * ff_sh, cfg_.swiglu_limit_shexp, stream_);
        run_linear(lw.ffn_down_shexp, static_cast<const float*>(d_ffn_act_.p), static_cast<float*>(d_shexp_out_.p), B,
                   H, ff_sh);
        expert_tier_->execute_moe_layer(
            il, static_cast<const float*>(d_normed_.p), static_cast<const std::int32_t*>(d_topk_ids_.p),
            static_cast<const float*>(d_topk_weights_.p), static_cast<float*>(d_exp_hidden_.p),
            static_cast<float*>(d_moe_out_.p), B, stream_, /*topk_already_prefetched=*/true);
        glm5_cuda_add_inplace(static_cast<float*>(d_moe_out_.p), static_cast<const float*>(d_shexp_out_.p), B * H,
                              stream_);
      } else {
        if (expert_tier_ != nullptr) {
          expert_tier_->execute_moe_layer(
              il, static_cast<const float*>(d_normed_.p), static_cast<const std::int32_t*>(d_topk_ids_.p),
              static_cast<const float*>(d_topk_weights_.p), static_cast<float*>(d_exp_hidden_.p),
              static_cast<float*>(d_moe_out_.p), B, stream_);
        } else {
          glm5_cuda_moe_gate_up_swiglu(static_cast<const float*>(d_normed_.p),
                                       static_cast<const std::int32_t*>(d_topk_ids_.p),
                                       static_cast<const float*>(lw.ffn_gate_exps.p),
                                       static_cast<const float*>(lw.ffn_up_exps.p), static_cast<float*>(d_exp_hidden_.p),
                                       B, H, cfg_.n_expert_used, lw.ff_exp, cfg_.swiglu_limit_exp, stream_);
          glm5_cuda_moe_down_accum(static_cast<const float*>(d_exp_hidden_.p),
                                   static_cast<const std::int32_t*>(d_topk_ids_.p),
                                   static_cast<const float*>(d_topk_weights_.p),
                                   static_cast<const float*>(lw.ffn_down_exps.p), static_cast<float*>(d_moe_out_.p), B,
                                   H, cfg_.n_expert_used, lw.ff_exp, stream_);
        }
        if (ff_sh > 0) {
          run_linear(lw.ffn_gate_shexp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_gate_.p), B,
                     ff_sh, H);
          run_linear(lw.ffn_up_shexp, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_ffn_up_.p), B, ff_sh,
                     H);
          glm5_cuda_swiglu_clamp(static_cast<const float*>(d_ffn_gate_.p), static_cast<const float*>(d_ffn_up_.p),
                                 static_cast<float*>(d_ffn_act_.p), B * ff_sh, cfg_.swiglu_limit_shexp, stream_);
          run_linear(lw.ffn_down_shexp, static_cast<const float*>(d_ffn_act_.p), static_cast<float*>(d_shexp_out_.p), B,
                     H, ff_sh);
          glm5_cuda_add_inplace(static_cast<float*>(d_moe_out_.p), static_cast<const float*>(d_shexp_out_.p), B * H,
                                stream_);
        }
      }
    }

    const float* ffn_out_ptr =
        lw.is_dense_ffn ? static_cast<const float*>(d_block_out_.p) : static_cast<const float*>(d_moe_out_.p);
    glm5_cuda_hc_post(ffn_out_ptr, static_cast<const float*>(R_cur->p),
                      static_cast<const float*>(d_hc_post_.p), static_cast<const float*>(d_hc_comb_.p),
                      static_cast<float*>(R_next->p), B, hc, H, stream_);
    std::swap(R_cur, R_next);
  }

  glm5_cuda_hc_head_mean(static_cast<const float*>(R_cur->p), static_cast<float*>(d_mixed_.p), B, hc, H, stream_);
  glm5_cuda_rmsnorm(static_cast<const float*>(d_mixed_.p), static_cast<const float*>(output_norm_.p),
                    static_cast<float*>(d_normed_.p), H, B, cfg_.norm_rms_eps, stream_);
  run_linear(output_weight_, static_cast<const float*>(d_normed_.p), static_cast<float*>(d_logits_.p), B,
             cfg_.vocab_size, H);

  std::vector<float> logits = download_logits_pinned(static_cast<std::size_t>(B) * cfg_.vocab_size);
  if (expert_tier_ != nullptr) update_peak_device_bytes();
  for (int b = 0; b < B; ++b) {
    auto& sl = slots_[static_cast<std::size_t>(slot_ids[static_cast<std::size_t>(b)])];
    sl.active_logical_positions.push_back(static_cast<std::int64_t>(sl.committed_tokens.size()));
    sl.committed_tokens.push_back(tokens[static_cast<std::size_t>(b)]);
    sl.active_len += 1;
  }
  return logits;
}

Glm5StateCheckpoint Glm5CudaRunner::capture_checkpoint_slot(int slot) const {
  check_slot_id(slot);
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  check_cuda_call(cudaStreamSynchronize(stream_), "Glm5CudaRunner::capture_checkpoint sync");

  const auto& sl = slots_[static_cast<std::size_t>(slot)];
  Glm5StateCheckpoint ckpt;
  ckpt.tokens = sl.committed_tokens;
  ckpt.active_logical_positions = sl.active_logical_positions;
  ckpt.active_len = sl.active_len;
  ckpt.thermal_active = sl.thermal_active;
  ckpt.thermal_compactions = sl.thermal_compactions;
  if (sl.thermal_store) {
    ckpt.thermal_store = sl.thermal_store->clone_shared();
  }
  ckpt.kv_storage = kv_storage_;
  ckpt.indexer_storage = indexer_storage_;

  const std::size_t pos = static_cast<std::size_t>(sl.active_len);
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
    const auto& st = sl.layers[static_cast<std::size_t>(il)];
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

Glm5StateCheckpoint Glm5CudaRunner::capture_checkpoint() const { return capture_checkpoint_slot(0); }

void Glm5CudaRunner::restore_checkpoint_slot(int slot, const Glm5StateCheckpoint& ckpt) {
  check_slot_id(slot);
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  if (static_cast<int>(ckpt.tokens.size()) > max_ctx_) {
    throw std::invalid_argument("Glm5CudaRunner::restore_checkpoint: checkpoint tokens exceed max_ctx");
  }
  const int eff_active = (ckpt.active_len > 0 || ckpt.tokens.empty()) ? ckpt.active_len
                                                                      : static_cast<int>(ckpt.tokens.size());
  if (eff_active > slot_dsa_cap_) {
    throw std::invalid_argument("Glm5CudaRunner::restore_checkpoint: checkpoint active_len exceeds slot_dsa_cap");
  }
  if (ckpt.kv_storage != kv_storage_ || ckpt.indexer_storage != indexer_storage_) {
    throw std::invalid_argument("Glm5CudaRunner::restore_checkpoint: DSA storage format mismatch");
  }
  if (static_cast<int>(ckpt.kda_S.size()) != cfg_.n_layers) {
    throw std::invalid_argument("Glm5CudaRunner::restore_checkpoint: layer count mismatch");
  }

  reset_slot(slot);
  auto& sl = slots_[static_cast<std::size_t>(slot)];
  for (int il = 0; il < cfg_.n_layers; ++il) {
    auto& st = sl.layers[static_cast<std::size_t>(il)];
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
  sl.committed_tokens = ckpt.tokens;
  sl.active_len = eff_active;
  if (!ckpt.active_logical_positions.empty()) {
    sl.active_logical_positions = ckpt.active_logical_positions;
  } else {
    sl.active_logical_positions.resize(static_cast<std::size_t>(eff_active));
    for (int i = 0; i < eff_active; ++i) sl.active_logical_positions[static_cast<std::size_t>(i)] = i;
  }
  sl.thermal_active = ckpt.thermal_active;
  sl.thermal_compactions = ckpt.thermal_compactions;
  sl.thermal_store = ckpt.thermal_store ? ckpt.thermal_store->clone_shared() : nullptr;
}

void Glm5CudaRunner::restore_checkpoint(const Glm5StateCheckpoint& ckpt) { restore_checkpoint_slot(0, ckpt); }

Glm5ParkedBlobLayout Glm5CudaRunner::pack_slot_to_blob(int slot, void* dst_ptr, bool dst_is_vram) const {
  check_slot_id(slot);
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  const auto& sl = slots_[static_cast<std::size_t>(slot)];
  const Glm5ParkedBlobLayout layout = compute_glm5_parked_blob_layout(
      cfg_, sl.active_len, glm5_dsa_storage_elem_bytes(kv_storage_), glm5_dsa_storage_elem_bytes(indexer_storage_),
      static_cast<std::uint32_t>(kv_storage_), static_cast<std::uint32_t>(indexer_storage_));
  if (layout.total_bytes == 0) return layout;
  if (dst_ptr == nullptr) {
    throw std::invalid_argument("Glm5CudaRunner::pack_slot_to_blob: null dst_ptr");
  }

  const cudaMemcpyKind kind = dst_is_vram ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
  auto* dst = static_cast<std::byte*>(dst_ptr);
  std::size_t off = 0;
  auto copy_out = [&](const ingine::DeviceBuffer& src, std::size_t bytes) {
    if (bytes == 0) return;
    if (bytes > src.bytes) throw std::out_of_range("Glm5CudaRunner::pack_slot_to_blob: slice exceeds device buffer");
    check_cuda_call(cudaMemcpyAsync(dst + off, src.p, bytes, kind, stream_), "pack_slot_to_blob cudaMemcpyAsync");
    off += bytes;
  };

  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_kda_layer(il)) copy_out(sl.layers[static_cast<std::size_t>(il)].S, layout.kda_s_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_kda_layer(il)) copy_out(sl.layers[static_cast<std::size_t>(il)].conv_q, layout.kda_conv_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_kda_layer(il)) copy_out(sl.layers[static_cast<std::size_t>(il)].conv_k, layout.kda_conv_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_kda_layer(il)) copy_out(sl.layers[static_cast<std::size_t>(il)].conv_v, layout.kda_conv_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (!cfg_.is_kda_layer(il)) copy_out(sl.layers[static_cast<std::size_t>(il)].c_kv, layout.dsa_ckv_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (!cfg_.is_kda_layer(il)) copy_out(sl.layers[static_cast<std::size_t>(il)].ik, layout.dsa_idx_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (!cfg_.is_kda_layer(il)) copy_out(sl.layers[static_cast<std::size_t>(il)].ig, layout.dsa_idx_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (!cfg_.is_kda_layer(il)) copy_out(sl.layers[static_cast<std::size_t>(il)].pooled_k, layout.dsa_pool_per_layer);
  }
  if (off != layout.total_bytes) {
    throw std::logic_error("Glm5CudaRunner::pack_slot_to_blob: byte count mismatch");
  }
  check_cuda_call(cudaStreamSynchronize(stream_), "pack_slot_to_blob sync");
  return layout;
}

void Glm5CudaRunner::unpack_slot_from_blob(int slot, const void* src_ptr, bool src_is_vram,
                                           const Glm5ParkedBlobLayout& layout, std::span<const std::int32_t> tokens,
                                           std::span<const std::int64_t> active_logical_positions, bool thermal_active,
                                           std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> thermal_store) {
  check_slot_id(slot);
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  if (static_cast<int>(tokens.size()) > max_ctx_) {
    throw std::invalid_argument("Glm5CudaRunner::unpack_slot_from_blob: tokens exceed max_ctx");
  }
  if (layout.active_tokens < 0 || layout.active_tokens > slot_dsa_cap_) {
    throw std::invalid_argument("Glm5CudaRunner::unpack_slot_from_blob: active_tokens exceeds slot_dsa_cap");
  }
  if (layout.kv_storage_format != static_cast<std::uint32_t>(kv_storage_) ||
      layout.indexer_storage_format != static_cast<std::uint32_t>(indexer_storage_)) {
    throw std::invalid_argument("Glm5CudaRunner::unpack_slot_from_blob: DSA storage format mismatch");
  }
  if (layout.total_bytes > 0 && src_ptr == nullptr) {
    throw std::invalid_argument("Glm5CudaRunner::unpack_slot_from_blob: null src_ptr");
  }

  reset_slot(slot);
  auto& sl = slots_[static_cast<std::size_t>(slot)];
  const cudaMemcpyKind kind = src_is_vram ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  const auto* src = static_cast<const std::byte*>(src_ptr);
  std::size_t off = 0;
  auto copy_in = [&](ingine::DeviceBuffer& dst, std::size_t bytes) {
    if (bytes == 0) return;
    if (bytes > dst.bytes) throw std::out_of_range("Glm5CudaRunner::unpack_slot_from_blob: slice exceeds device buffer");
    check_cuda_call(cudaMemcpyAsync(dst.p, src + off, bytes, kind, stream_), "unpack_slot_from_blob cudaMemcpyAsync");
    off += bytes;
  };

  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_kda_layer(il)) copy_in(sl.layers[static_cast<std::size_t>(il)].S, layout.kda_s_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_kda_layer(il)) copy_in(sl.layers[static_cast<std::size_t>(il)].conv_q, layout.kda_conv_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_kda_layer(il)) copy_in(sl.layers[static_cast<std::size_t>(il)].conv_k, layout.kda_conv_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_kda_layer(il)) copy_in(sl.layers[static_cast<std::size_t>(il)].conv_v, layout.kda_conv_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (!cfg_.is_kda_layer(il)) copy_in(sl.layers[static_cast<std::size_t>(il)].c_kv, layout.dsa_ckv_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (!cfg_.is_kda_layer(il)) copy_in(sl.layers[static_cast<std::size_t>(il)].ik, layout.dsa_idx_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (!cfg_.is_kda_layer(il)) copy_in(sl.layers[static_cast<std::size_t>(il)].ig, layout.dsa_idx_per_layer);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (!cfg_.is_kda_layer(il)) copy_in(sl.layers[static_cast<std::size_t>(il)].pooled_k, layout.dsa_pool_per_layer);
  }
  if (off != layout.total_bytes) {
    throw std::logic_error("Glm5CudaRunner::unpack_slot_from_blob: byte count mismatch");
  }
  check_cuda_call(cudaStreamSynchronize(stream_), "unpack_slot_from_blob sync");

  sl.committed_tokens.assign(tokens.begin(), tokens.end());
  sl.active_len = layout.active_tokens;
  if (!active_logical_positions.empty()) {
    sl.active_logical_positions.assign(active_logical_positions.begin(), active_logical_positions.end());
  } else {
    sl.active_logical_positions.resize(static_cast<std::size_t>(layout.active_tokens));
    for (int i = 0; i < layout.active_tokens; ++i) sl.active_logical_positions[static_cast<std::size_t>(i)] = i;
  }
  sl.thermal_active = thermal_active;
  sl.thermal_compactions = 0;
  sl.thermal_store = thermal_store ? thermal_store->clone_shared() : nullptr;
}

std::uint64_t Glm5CudaRunner::park_weights(std::uint64_t target_free_bytes) {
  Glm5ScopedCudaDeviceGuard dev_guard(device_id_);
  check_cuda_call(cudaStreamSynchronize(stream_), "Glm5CudaRunner::park_weights sync");
  std::uint64_t freed = 0;
  if (expert_tier_ != nullptr) {
    freed += expert_tier_->park_weights(target_free_bytes);
  }
  if (tc_ctx_ != nullptr) {
    const std::uint64_t tc_before = tc_ctx_->scratch_bytes();
    tc_ctx_->release_scratch();
    const std::uint64_t tc_after = tc_ctx_->scratch_bytes();
    if (tc_before > tc_after) freed += (tc_before - tc_after);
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
    if (tc_ctx_ != nullptr) {
      const std::uint64_t tc_before = tc_ctx_->scratch_bytes();
      tc_ctx_->release_scratch();
      const std::uint64_t tc_after = tc_ctx_->scratch_bytes();
      if (tc_before > tc_after) freed += (tc_before - tc_after);
    }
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
  const std::uint64_t tc_bytes = tc_ctx_ ? tc_ctx_->scratch_bytes() : 0ull;
  std::uint64_t thermal_host_bytes = 0;
  for (const auto& sl : slots_) {
    if (sl.thermal_store) thermal_host_bytes += sl.thermal_store->used_ram_bytes();
  }
  ingine::model::ResidencyReport r;
  r.weights_device_bytes = fixed_weights_device_bytes_ + ts.hot_vram_bytes;
  r.state_device_bytes = state_device_bytes_;
  r.cache_device_bytes = scratch_device_bytes_ + tc_bytes + ts.lru_vram_bytes + ts.ptr_table_vram_bytes;
  r.device_bytes = r.weights_device_bytes + r.state_device_bytes + r.cache_device_bytes;
  r.host_ram_bytes = ts.warm_host_bytes + ts.bounce_host_bytes + thermal_host_bytes;
  r.mmap_bytes = (expert_tier_ != nullptr) ? mmap_backed_bytes_ : 0;
  r.process_rss_bytes = read_process_rss_bytes();
  return r;
}

}  // namespace ingine::glm5
