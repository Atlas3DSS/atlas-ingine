// Offline C++20 Weyl-A2 3.000 bpw hexagonal 2D lattice + group-64 symmetric INTk (INT4/INT5)
// weight quantizer and .w2 / .w2.xz binary container packer/loader.
//
// Folded in from Exp 11 Stage 3C / 3D / 3D-2: exact max_abs_diff == 0.0 reload verified on
// real 9.18 MB and 18.20 MB checkpoints. Zero network/API calls, CUDA-free, zero compile-time
// liblzma-dev dependency (uses runtime liblzma.so.5 dlopen for .xz framing when present).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace ingine::wave37 {

inline constexpr std::size_t kWeylA2CodebookSize = 64u;
inline constexpr std::size_t kWeylGroupSize = 64u;

using WeylA2Codebook = std::array<std::array<float, 2>, kWeylA2CodebookSize>;

struct W2TensorEntry {
  std::string name;
  std::string kind;  // "weyl_a2", "int4", "int5", "int8", or "fp16"
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> q_raw;  // uint8 indices (weyl_a2), int8 values (int*), or fp16 bytes (fp16)
  std::vector<std::uint8_t> s_raw;  // fp16 group-64 scales (empty for fp16 kind)
};

struct W2Container {
  std::vector<W2TensorEntry> entries;
  std::size_t raw_bytes = 0;
  std::size_t compressed_bytes = 0;  // 0 if loaded from uncompressed raw .w2 bytes
  std::string raw_sha256;
  std::string compressed_sha256;     // empty if loaded from uncompressed raw .w2 bytes
};

struct WeylA2Quantized {
  std::vector<std::uint8_t> indices_u8;  // [out_f * n_grp * (group_size/2)], values in [0..63]
  std::vector<std::uint16_t> scales_f16; // [out_f * n_grp] IEEE-754 binary16
  std::vector<float> dequant_f32;        // [out_f * in_f] bit-exact reconstruction
};

struct SymIntKQuantized {
  std::vector<std::int8_t> q_i8;         // [out_f * n_grp * group_size]
  std::vector<std::uint16_t> scales_f16; // [out_f * n_grp] IEEE-754 binary16
  std::vector<float> dequant_f32;        // [out_f * in_f] bit-exact reconstruction
};

// Exact deterministic 64-point 2D hexagonal (Weyl A2) lattice shell normalized to unit disk.
// Matches pvft_exp10_4plus1_quotient_host_01.py::build_weyl_a2_codebook_64() bit-for-bit.
WeylA2Codebook build_weyl_a2_codebook_64();

// Quantize a row-major [out_f, in_f] FP32 matrix with Weyl-A2 3.000 bpw (group_size=64).
WeylA2Quantized quantize_weyl_a2_g64(const float* weights, std::int64_t out_f, std::int64_t in_f,
                                     std::size_t group_size = kWeylGroupSize);

// Quantize a row-major [out_f, in_f] FP32 matrix with group-64 symmetric INTk (bits in [2..8]).
SymIntKQuantized quantize_sym_intk_g64(const float* weights, std::int64_t out_f, std::int64_t in_f,
                                       int bits = 4, std::size_t group_size = kWeylGroupSize);

// Dequantize a W2TensorEntry back into row-major FP32 (bit-exact with quantize_* outputs).
std::vector<float> dequantize_w2_entry_f32(const W2TensorEntry& entry,
                                           std::size_t group_size = kWeylGroupSize);

// Convenience helpers to construct validated W2TensorEntry records.
W2TensorEntry make_w2_weyl_a2_entry(std::string name, const float* weights,
                                    std::int64_t out_f, std::int64_t in_f,
                                    std::vector<float>* dequant_out = nullptr);
W2TensorEntry make_w2_intk_entry(std::string name, const float* weights,
                                 std::int64_t out_f, std::int64_t in_f, int bits,
                                 std::vector<float>* dequant_out = nullptr);
W2TensorEntry make_w2_fp16_entry(std::string name, const float* weights,
                                 const std::vector<std::int64_t>& shape,
                                 std::vector<float>* dequant_out = nullptr);

// Pack / parse uncompressed .w2 wire format: [uint32_le meta_len][UTF-8 JSON meta][q_raw|s_raw...].
std::vector<std::uint8_t> pack_w2_raw(const std::vector<W2TensorEntry>& entries);
W2Container parse_w2_raw(const std::uint8_t* data, std::size_t size);

// Runtime XZ compression/decompression via liblzma.so.5 (zero compile-time liblzma-dev dep).
bool xz_runtime_available() noexcept;
std::vector<std::uint8_t> xz_compress_bytes(const std::uint8_t* data, std::size_t size,
                                            std::uint32_t preset = 6);
std::vector<std::uint8_t> xz_decompress_bytes(const std::uint8_t* data, std::size_t size,
                                              std::size_t max_output_bytes = 512u * 1024u * 1024u);

// Save / load full .w2.xz container files with SHA-256 verification.
void save_w2_xz_file(const std::filesystem::path& path, const std::vector<W2TensorEntry>& entries,
                     std::uint32_t preset = 6);
W2Container load_w2_xz_file(const std::filesystem::path& path);

// Produce a deterministic JSON inspection report (including optional tensor SHA-256s/summary).
nlohmann::json summarize_w2_container_json(const W2Container& container);

}  // namespace ingine::wave37
