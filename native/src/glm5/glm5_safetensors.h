// CUDA-free Hugging Face Safetensors ModelOpt NVFP4 + BF16 reader, validator,
// and layout adapter for GLM-5.3-Flash (nvidia/GLM-5.3-Flash-NVFP4 compatible).
#pragma once

#include "glm5/glm5_config.h"
#include "glm5/glm5_gguf.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ingine::glm5 {

// Internal weight type tag distinct from GGML enum values (0..42), identifying a
// self-describing ModelOpt NVFP4 bundle ([Glm5Nvfp4BundleHeader | packed_u8 | scales_e4m3]).
inline constexpr std::uint32_t kGlm5TypeModelOptNvfp4 = 100u;

struct alignas(32) Glm5Nvfp4BundleHeader {
  std::uint32_t magic = 0x3450464Eu;  // "NFP4"
  std::uint32_t out_dim = 0;
  std::uint32_t in_dim = 0;
  std::uint32_t reserved = 0;
  float weight_scale_2 = 1.0f;
  float input_scale = 1.0f;
  std::uint64_t scales_offset = 0;  // byte offset from bundle start to [out_dim * (in_dim/16)] E4M3FN scales
};
static_assert(sizeof(Glm5Nvfp4BundleHeader) == 32, "Glm5Nvfp4BundleHeader must be 32 bytes");

inline constexpr std::uint32_t kGlm5Nvfp4BundleMagic = 0x3450464Eu;

std::uint64_t glm5_nvfp4_scales_offset(int out_dim, int in_dim);
std::uint64_t glm5_nvfp4_bundle_bytes(int out_dim, int in_dim);

// Exact IEEE-754 E2M1 (4-bit FP4) and FP8 E4M3FN CPU codecs matching NVIDIA ModelOpt / qwen38.
float glm5_decode_e2m1_nibble(std::uint8_t nibble) noexcept;
float glm5_decode_e4m3fn_byte(std::uint8_t bits) noexcept;
std::uint8_t glm5_encode_e4m3fn_byte(float val) noexcept;
std::uint8_t glm5_encode_e2m1_nibble(float val) noexcept;

// Packs row-major FP32 [out_dim, in_dim] into a self-describing ModelOpt NVFP4 bundle (group_size=16).
std::vector<std::byte> glm5_nvfp4_quantize_bundle_cpu(std::span<const float> w_f32, int out_dim, int in_dim,
                                                      float input_scale = 1.0f);

// Dequantizes a self-describing ModelOpt NVFP4 bundle back to row-major FP32 [out_dim, in_dim].
std::vector<float> glm5_nvfp4_dequant_bundle_cpu(std::span<const std::byte> bundle);

// Converts IEEE-754 BF16/F16 bit patterns on CPU.
float glm5_bf16_bits_to_f32(std::uint16_t bits) noexcept;
std::uint16_t glm5_f32_to_bf16_bits(float v) noexcept;
float glm5_f16_bits_to_f32(std::uint16_t bits) noexcept;

struct Glm5StTensorEntry {
  std::string name;
  std::string dtype;  // "F32", "BF16", "F16", "U8", "F8_E4M3"
  std::vector<std::uint64_t> shape;
  std::uint64_t abs_offset = 0;
  std::uint64_t nbytes = 0;
  std::size_t shard_index = 0;
};

struct Glm5StShardInfo {
  std::filesystem::path path;
  std::string filename;
  std::uint64_t file_size = 0;
  std::uint64_t data_offset = 0;
  std::uint64_t dev = 0;
  std::uint64_t ino = 0;
  std::int64_t mtime_sec = 0;
  std::int64_t mtime_nsec = 0;
  std::int64_t ctime_sec = 0;
  std::int64_t ctime_nsec = 0;
  std::array<std::uint8_t, 32> verified_sha256{};
};

struct Glm5StNvfp4Desc {
  Glm5Nvfp4BundleHeader header{};
  std::size_t weight_shard = 0;
  std::uint64_t weight_offset = 0;
  std::uint64_t weight_nbytes = 0;
  std::size_t scales_shard = 0;
  std::uint64_t scales_offset_file = 0;
  std::uint64_t scales_nbytes = 0;
  std::uint64_t total_bundle_bytes = 0;
  bool valid = false;
};

struct Glm5StBf16Desc {
  std::size_t shard_index = 0;
  std::uint64_t abs_offset = 0;
  std::uint64_t nbytes = 0;
  bool raw_bf16 = false;
  std::string name;
};

// Multi-shard Hugging Face Safetensors reader for GLM-5.3-Flash (ModelOpt NVFP4 + BF16/F32).
class Glm5SafetensorsSet {
 public:
  explicit Glm5SafetensorsSet(const std::filesystem::path& model_dir);
  static Glm5SafetensorsSet open_verified(
      const std::filesystem::path& model_dir,
      const std::map<std::string, std::array<std::uint8_t, 32>>& expected_sha256_by_filename);

  const std::filesystem::path& model_dir() const noexcept { return model_dir_; }
  const Glm5Config& config() const noexcept { return cfg_; }
  const Glm5QuantSpec& quant_spec() const noexcept { return quant_spec_; }
  const std::string& lang_prefix() const noexcept { return lang_prefix_; }
  const std::vector<Glm5StShardInfo>& shards() const noexcept { return shards_; }

  bool is_verified() const noexcept { return verified_ && !mutated_; }
  bool is_mutated() const noexcept { return mutated_; }
  std::array<std::uint8_t, 32> verified_manifest_sha256() const noexcept { return verified_manifest_sha256_; }
  bool fast_stat_unchanged() const noexcept;
  std::array<std::uint8_t, 32> revalidate_verified() const;

  // Builds a PinnedVerified Glm5VerifiedCheckpoint from a verified Glm5SafetensorsSet.
  Glm5VerifiedCheckpoint make_verified_checkpoint() const;

  const Glm5StTensorEntry* find_tensor(std::string_view name) const noexcept;
  const Glm5StTensorEntry& at_tensor(std::string_view name) const;
  bool has_tensor(std::string_view name) const noexcept { return find_tensor(name) != nullptr; }

  // Resolves logical text-model tensor name (e.g. "layers.0.self_attn.q_proj.weight") using detected lang_prefix_.
  std::string resolve_text_name(std::string_view suffix) const;
  std::string lm_head_name() const;

  // Low-level reads (persistent read-only fd + pread, thread-safe, zero persistent mmap bloat).
  void read_raw_into(const Glm5StTensorEntry& t, std::byte* dst) const;
  void read_slice_into(std::size_t shard_index, std::uint64_t abs_offset, std::uint64_t nbytes,
                       std::byte* dst) const;
  void advise_willneed(std::size_t shard_index, std::uint64_t abs_offset, std::uint64_t nbytes) const noexcept;
  std::vector<std::byte> read_raw(std::string_view name) const;
  std::vector<float> read_f32(std::string_view name) const;
  std::vector<std::uint16_t> read_bf16_u16(std::string_view name) const;

  // GLM-5.3 HF -> internal layout adapters:
  // 1) Reads layers.{il}.self_attn.A_log [n_head] and returns ssm_a[h] = -exp(A_log[h]).
  std::vector<float> read_ssm_a_from_a_log(int layer_idx) const;

  // 2) Splits layers.{il}.self_attn.kv_b_proj.weight [nh*(mla_k+mla_v), kv_lora] into:
  //    - out_kb_bf16: [nh, kv_lora, mla_k] (per-head transposed for attn_k_b)
  //    - out_vb_bf16: [nh, mla_v, kv_lora] (direct per-head slice for attn_v_b)
  void read_kv_b_split_bf16(int layer_idx, std::vector<std::uint16_t>& out_kb_bf16,
                            std::vector<std::uint16_t>& out_vb_bf16) const;

  // 3) ModelOpt NVFP4 projection detection, pre-resolved descriptors, and contiguous bundle readers.
  bool is_nvfp4_proj(std::string_view proj_prefix) const noexcept;
  Glm5StNvfp4Desc resolve_nvfp4_desc(std::string_view proj_prefix, int expected_out_dim, int expected_in_dim) const;
  void read_nvfp4_desc_into(const Glm5StNvfp4Desc& desc, std::byte* dst_bundle) const;
  Glm5StBf16Desc resolve_bf16_desc(std::string_view tensor_name) const;
  void read_bf16_desc_into(const Glm5StBf16Desc& desc, std::byte* dst) const;
  std::vector<std::byte> read_nvfp4_bundle(std::string_view proj_prefix, int expected_out_dim,
                                           int expected_in_dim) const;
  void read_nvfp4_bundle_into(std::string_view proj_prefix, int expected_out_dim, int expected_in_dim,
                              std::byte* dst_bundle) const;

 private:
  struct ShardFdPool;

  void load_dir(const std::filesystem::path& dir);
  void parse_shard_header(std::size_t shard_idx);
  int shard_fd(std::size_t shard_idx) const;

  std::filesystem::path model_dir_;
  Glm5Config cfg_;
  Glm5QuantSpec quant_spec_;
  std::string lang_prefix_;  // "model.language_model." | "model." | ""
  std::vector<Glm5StShardInfo> shards_;
  std::shared_ptr<ShardFdPool> shard_fds_;
  std::unordered_map<std::string, Glm5StTensorEntry> tensors_;
  bool verified_ = false;
  mutable bool mutated_ = false;
  std::array<std::uint8_t, 32> verified_manifest_sha256_{};
};

// Fail-closed schema validation for all GLM-5.3-Flash text-model tensors in a HF Safetensors directory.
// Ignores optional vision (model.visual.*) and MTP (layers.{n_layers}.*) tensors.
void validate_glm5_safetensors_tensors(const Glm5Config& cfg, const Glm5SafetensorsSet& set);

// True if `model_dir` contains a Hugging Face GLM-5.3 Safetensors checkpoint (config.json + *.safetensors).
bool is_glm5_safetensors_dir(const std::filesystem::path& model_dir) noexcept;

}  // namespace ingine::glm5
