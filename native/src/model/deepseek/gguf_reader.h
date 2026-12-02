#pragma once

#include "model/deepseek/config.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ingine::model::deepseek {

// Complete GGML tensor type table (ggml/include/ggml.h + ggml.c type_traits).
enum class GgmlType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  I8 = 24,
  I16 = 25,
  I32 = 26,
  I64 = 27,
  F64 = 28,
  IQ1_M = 29,
  BF16 = 30,
  TQ1_0 = 34,
  TQ2_0 = 35,
  MXFP4 = 39,
  NVFP4 = 40,
  Q1_0 = 41,
  Q2_0 = 42,
  // Packed HuggingFace Safetensors runtime formats (per-row self-contained).
  // HF_FP8_E4M3_UE8M0: 33 B per 32 elems = [1 B UE8M0 scale | 32 B FP8 E4M3FN].
  // HF_NVFP4_G16: 4 B F32 weight_scale_2 per row + (in_f / 16) * 9 B [1 B FP8 E4M3FN scale | 8 B 16x E2M1 nibbles].
  HF_FP8_E4M3_UE8M0 = 100,
  HF_NVFP4_G16 = 101,
};

enum class PackSourceFormat : uint8_t {
  Gguf = 0,
  Safetensors = 1,
};

enum class HfTensorEncoding : uint8_t {
  RawNative = 0,
  HfFp8Block32x32 = 1,
  HfFp8Row32 = 2,
  HfMxfp4 = 3,
  HfNvfp4G16 = 4,
};

struct HfExpertSliceRef {
  HfTensorEncoding encoding = HfTensorEncoding::HfMxfp4;
  uint32_t weight_shard_index = 0;
  uint64_t weight_file_offset = 0;
  uint64_t weight_byte_size = 0;
  uint32_t scale_shard_index = 0;
  uint64_t scale_file_offset = 0;
  uint64_t scale_byte_size = 0;
  uint32_t scale2_shard_index = 0;
  uint64_t scale2_file_offset = 0;
  bool has_scale2 = false;
};

struct GgmlTypeTraits {
  GgmlType type;
  const char* name;
  uint32_t block_size;
  uint32_t type_size;
};

const GgmlTypeTraits* ggml_type_traits(GgmlType t);
uint64_t compute_tensor_bytes(GgmlType t, const std::vector<uint64_t>& dims, bool* ok = nullptr);

struct GgufTensorInfo {
  std::string name;
  std::vector<uint64_t> dims;
  GgmlType type = GgmlType::F32;
  uint32_t shard_index = 0;
  uint64_t relative_offset = 0;
  uint64_t file_data_offset = 0;
  uint64_t byte_size = 0;

  // Optional HuggingFace Safetensors provenance (defaults preserve 100% GGUF behavior).
  HfTensorEncoding hf_encoding = HfTensorEncoding::RawNative;
  uint64_t hf_raw_bytes = 0;
  uint32_t scale_shard_index = 0;
  uint64_t scale_file_offset = 0;
  uint64_t scale_byte_size = 0;
  uint32_t scale2_shard_index = 0;
  uint64_t scale2_file_offset = 0;
  bool has_scale2 = false;
  bool hf_virtual_routed_stack = false;
};

struct GgufKvEntry {
  enum class Kind { Uint64, Int64, Float64, Bool, String, Uint64Array, Int64Array, Float64Array, StringArray };
  Kind kind = Kind::String;
  uint64_t u64 = 0;
  int64_t i64 = 0;
  double f64 = 0.0;
  bool b = false;
  std::string str;
  std::vector<uint64_t> u64_arr;
  std::vector<int64_t> i64_arr;
  std::vector<double> f64_arr;
  std::vector<std::string> str_arr;
};

struct GgufShardInfo {
  std::string path;
  uint32_t version = 0;
  uint64_t tensor_count = 0;
  uint64_t kv_count = 0;
  uint32_t alignment = 32;
  uint64_t data_offset = 0;
  uint64_t file_bytes = 0;
  int64_t split_no = -1;
  int64_t split_count = -1;
  int64_t split_tensors_count = -1;
  std::string verified_sha256;
};

struct GgufPack {
  PackSourceFormat source_format = PackSourceFormat::Gguf;
  std::string source_dir;
  std::vector<GgufShardInfo> shards;
  std::unordered_map<std::string, GgufKvEntry> kv;
  std::vector<GgufTensorInfo> tensors;
  std::unordered_map<std::string, size_t> tensor_index;
  // For PackSourceFormat::Safetensors: canonical routed stack tensor name -> [n_routed_experts] slice refs.
  std::unordered_map<std::string, std::vector<HfExpertSliceRef>> hf_routed_experts;
  DeepSeekV41Config config;
  std::string chat_template;

  // Cryptographic provenance: load_gguf_pack() is inspect-only (populates
  // weight_manifest_sha256 only; is_verified_for_reuse() == false).
  // verify_gguf_pack() and load_verified_gguf_pack() re-parse and full-hash
  // each shard from a single open file descriptor; verify_gguf_pack() rejects
  // stale or altered metadata instead of promoting old inspection state.
  std::string weight_manifest_sha256;
  std::string shard_set_sha256;
  bool verified_pack = false;
  bool shard_digests_verified = false;

  const GgufTensorInfo* find_tensor(const std::string& name) const;
  bool is_verified_for_reuse() const noexcept {
    return verified_pack && shard_digests_verified &&
           weight_manifest_sha256.size() == 64 && shard_set_sha256.size() == 64;
  }
};

struct ExpectedShardPin {
  std::string filename;
  uint64_t bytes = 0;
  std::string sha256;
};

struct ExpectedGgufPackPin {
  std::string pack_id;
  GgufSchemaKind expected_schema = GgufSchemaKind::Unknown;
  DeepSeekVariant expected_variant = DeepSeekVariant::BaseV41Flash;
  uint64_t expected_tensor_count = 0;
  std::vector<ExpectedShardPin> shards;
};

// Tiered residency estimate aligned with #834/#821 host reporting (bytes, GB, GiB).
struct ResidencySize {
  uint64_t bytes = 0;
  double gb() const { return static_cast<double>(bytes) / 1e9; }
  double gib() const { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }
};

struct DeepSeekResidencyReport {
  ResidencySize total_tensor_data;
  ResidencySize engram_table;
  ResidencySize engram_proj;
  ResidencySize routed_experts;
  ResidencySize shared_experts_router;
  ResidencySize attn_mla_csa;
  ResidencySize embed_output;
  ResidencySize hc_norms_other;
  ResidencySize non_engram_total;
  ResidencySize dense_backbone_excl_routed;

  // Tier placement projection for the target GPU VRAM budget.
  ResidencySize vram_fixed_dense;
  ResidencySize vram_kv_workspace_reserve;
  ResidencySize vram_hot_routed_experts;
  ResidencySize host_ram_cold_routed_experts;
  ResidencySize nvme_mmap_engram;
  bool fits_all_non_engram_in_vram = false;
};

bool discover_gguf_shards(const std::string& path_or_dir,
                          std::vector<std::string>* out_paths,
                          std::string* err);

bool parse_gguf_header(const std::string& path,
                       uint32_t shard_index,
                       GgufShardInfo* out_shard,
                       std::unordered_map<std::string, GgufKvEntry>* out_kv,
                       std::vector<GgufTensorInfo>* out_tensors,
                       std::string* err);

bool load_gguf_pack(const std::string& path_or_dir,
                    GgufPack* out_pack,
                    std::string* err);

bool verify_gguf_pack(GgufPack* pack,
                      const ExpectedGgufPackPin& pin,
                      std::string* err);

bool load_verified_gguf_pack(const std::string& path_or_dir,
                             const ExpectedGgufPackPin& pin,
                             GgufPack* out_pack,
                             std::string* err);

bool load_expected_pack_pin_from_json(const std::string& pins_json_path,
                                      const std::string& checkpoint_key,
                                      ExpectedGgufPackPin* out_pin,
                                      std::string* err);

DeepSeekResidencyReport estimate_residency(
    const GgufPack& pack,
    uint64_t vram_budget_bytes = 96ULL * 1024ULL * 1024ULL * 1024ULL,
    uint64_t kv_workspace_reserve_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL);

// Pure-C++20 SHA-256 & manifest helpers (no external SSL dependency).
class IncrementalSha256 {
 public:
  IncrementalSha256() = default;
  void update(const void* data, size_t len);
  std::string finish();

 private:
  void compress(const uint8_t block[64]);
  uint32_t state_[8] = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  uint64_t bitlen_ = 0;
  uint8_t buf_[64]{};
  size_t buf_len_ = 0;
};

std::string sha256_bytes(const void* data, size_t len);
bool sha256_file(const std::string& path, std::string* hex_out, std::string* err);
std::string compute_weight_manifest_sha256(const GgufPack& pack);

// Reads `[tensor_byte_offset, tensor_byte_offset + byte_len)` of `tensor_name` via open-FD `pread`.
bool read_gguf_tensor_slice_open_fd(const GgufPack& pack,
                                    const std::string& tensor_name,
                                    uint64_t tensor_byte_offset,
                                    uint64_t byte_len,
                                    std::vector<uint8_t>* out,
                                    std::string* err);

}  // namespace ingine::model::deepseek
