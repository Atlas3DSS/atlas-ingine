#pragma once

// Sharded HuggingFace Safetensors loader & NVFP4/MXFP4/FP8 mapper for DeepSeek-V4.1-Flash (#2106).
// Supports exact same-weights loading of both:
//   - deepseek-ai/DeepSeek-V4.1-Flash-1017 (FP8 E4M3 [32,32] UE8M0 dense, MXFP4 routed, FP8 Engram)
//   - nvidia/DeepSeek-V4.1-Flash-1017-NVFP4 (FP8 E4M3 [32,32] UE8M0 dense, NVFP4 g=16 routed, MXFP4 Engram)
// Preserves zero-copy POSIX mmap residency for the Engram shards through DeepSeekTieredHostStore.

#include "model/deepseek/config.h"
#include "model/deepseek/gguf_reader.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ingine::model::deepseek {

enum class DeepSeekSyntheticSafetensorsProfile {
  BaseFp8Mxfp4,
  NvidiaNvfp4Mxfp4Engram,
};

// Returns true if `path_or_dir` contains Safetensors shards (or is a .safetensors file).
bool is_deepseek_safetensors_dir(const std::string& path_or_dir);

// Exact NumPy PCG64 + SeedSequence(10007 * layer_id) Engram hash multiplier generator,
// matching upstream deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/engram.py bit-for-bit.
std::vector<int64_t> compute_hf_engram_multipliers(const std::vector<int32_t>& layer_ids,
                                                   int32_t max_ngram_size,
                                                   int32_t compressed_vocab_size);

// Exact consecutive-prime bucket layout generator matching upstream inference/engram.py.
void compute_hf_engram_primes_and_offsets(int32_t num_engram_layers,
                                          int32_t max_ngram_size,
                                          int32_t n_heads,
                                          int64_t engram_vocab_size,
                                          std::vector<int64_t>* out_primes,
                                          std::vector<int64_t>* out_offsets);

// Builds the compressed Engram token map from a HF tokenizer.json file using NFKC/NFD/StripAccents/
// Lowercase/whitespace normalization (matching upstream inference/engram.py).
bool build_hf_engram_compressed_token_map(const std::string& tokenizer_json_path,
                                          int32_t expected_vocab_size,
                                          std::vector<int32_t>* out_token_map,
                                          int32_t* out_compressed_vocab_size,
                                          std::string* err);

// Loads a sharded (or single-file) HuggingFace DeepSeek-V4.1-Flash Safetensors checkpoint into GgufPack.
bool load_deepseek_safetensors_pack(const std::string& path_or_dir,
                                    bool verify_shard_sha256,
                                    GgufPack* out_pack,
                                    std::string* err);

// Auto-dispatches between Safetensors directory and GGUF shards/file.
bool load_deepseek_pack_auto(const std::string& path_or_dir,
                             const ExpectedGgufPackPin* opt_pin,
                             bool allow_unverified,
                             GgufPack* out_pack,
                             std::string* err);

// Writes a synthetic multi-shard HF Safetensors DeepSeek-V4.1-Flash pack (for CPU + GPU unit tests).
bool write_synthetic_deepseek_safetensors_pack(const std::filesystem::path& output_dir,
                                               const DeepSeekV41Config& cfg,
                                               DeepSeekSyntheticSafetensorsProfile profile,
                                               int num_shards,
                                               uint32_t seed,
                                               GgufPack* out_pack,
                                               std::string* err);

}  // namespace ingine::model::deepseek
