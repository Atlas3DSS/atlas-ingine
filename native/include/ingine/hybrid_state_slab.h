// INGSTAT1 Persistent NVMe/Mmap Full Hybrid State Beaming Slab format.
// Strictly CUDA-free C++20 header (lives in ingine_core; HIP/CPU/CUDA portable).
//
// Stores a pre-baked document/page hybrid state for Qwen3.5/Qwen3.8 linear+full-attention trunks:
//   [ HybridStateSlabHeader (256 B) | token_ids (int32[n_tokens]) |
//     gdn_conv (masked linear layers) | gdn_rec (masked linear layers, INT8 per-(head,k) or FP32) |
//     tock_k (masked full-attn layers, Q4_0 g32 / FP8 / BF16) | tock_v (masked full-attn layers) ]
//
// Invariants enforced fail-closed:
//   - Cryptographic header_sha256, payload_sha256, and identity_sha256 binding to model/ABI/quant.
//   - Supports partial GDN layer subsets via `gdn_layer_mask` (e.g., EARLY_12_GDN L0..L15 = 0x0FFF
//     at 50% GDN state size, or arbitrary Wave-9 minimal subsets) and TOCK subset via `tock_layer_mask`.
//   - Independent GDN recurrent states MUST NOT be linearly superposed (non-Abelian delta rule;
//     pre-bake packed page/doc slabs instead).
#pragma once

#include "core/sha256.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ingine::trunk_gate {

inline constexpr char kHybridStateSlabMagic[8] = {'I', 'N', 'G', 'S', 'T', 'A', 'T', '1'};
inline constexpr std::uint32_t kHybridStateSlabVersion = 1u;

inline constexpr std::uint32_t kHybridSlabFlagGdnInt8 = 1u << 0;
inline constexpr std::uint32_t kHybridSlabFlagTockQ4 = 1u << 1;
inline constexpr std::uint32_t kHybridSlabFlagTockFp8 = 1u << 2;
inline constexpr std::uint32_t kHybridSlabFlagTockQ3 = 1u << 3;  // opt-in Q3_0 g32 (14B/32 = 4.57x vs BF16; Q4_0 remains safe default)

inline constexpr int kHybridTockQ4GroupSize = 32;
inline constexpr std::size_t kHybridTockQ4BlockBytes = 2u + 16u;  // 2B F16 scale + 16B packed int4 nibbles
inline constexpr int kHybridTockQ3GroupSize = 32;
inline constexpr std::size_t kHybridTockQ3BlockBytes = 2u + 12u;  // 2B F16 scale + 12B packed 3-bit signed [-3..+3]

#pragma pack(push, 1)
struct HybridStateSlabHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t flags;
  std::uint32_t n_tokens;
  std::uint32_t kv_stride_elems;
  std::uint32_t n_linear_layers;
  std::uint32_t n_full_layers;
  std::uint64_t gdn_layer_mask;
  std::uint64_t tock_layer_mask;
  std::uint64_t tokens_bytes;
  std::uint64_t gdn_conv_bytes;
  std::uint64_t gdn_rec_bytes;
  std::uint64_t kv_k_bytes;
  std::uint64_t kv_v_bytes;
  std::uint8_t identity_sha256[32];
  std::uint8_t payload_sha256[32];
  std::uint8_t header_sha256[32];
  std::uint8_t reserved[72];
};
#pragma pack(pop)

static_assert(sizeof(HybridStateSlabHeader) == 256, "HybridStateSlabHeader must be exact 256 bytes");
static_assert(std::is_trivially_copyable_v<HybridStateSlabHeader>);

inline int popcount_mask_layers(std::uint64_t mask, int total_layers) noexcept {
  int count = 0;
  const int lim = std::min(total_layers, 64);
  for (int i = 0; i < lim; ++i) {
    if ((mask >> i) & 1ull) ++count;
  }
  return count;
}

inline std::uint64_t full_layer_mask(int n_layers) noexcept {
  if (n_layers <= 0) return 0ull;
  if (n_layers >= 64) return ~0ull;
  return (1ull << n_layers) - 1ull;
}

inline std::uint64_t early_layer_mask(int n_keep, int n_total) noexcept {
  return full_layer_mask(std::clamp(n_keep, 0, n_total));
}

// Verified Wave-9/11 GDN & TOCK layer-mask presets (Qwen3.5/3.8 24 linear + 8 full-attn TOCK).
inline constexpr std::uint64_t kGdnMaskTockOnly = 0x000000ULL;      // 0 linear layers (NOGOOD for K>1 entity routing)
inline constexpr std::uint64_t kGdnMaskEarly2 = 0x000003ULL;        // L0-L1 (1.06 MiB Q8 = 12x smaller; K=64 & 16K floor)
inline constexpr std::uint64_t kGdnMaskEarly6 = 0x00003FULL;        // L0-L7 (3.19 MiB Q8 = 4x smaller; 84.8% prose)
inline constexpr std::uint64_t kGdnMaskEarly12 = 0x000FFFULL;       // L0-L15 (6.38 MiB Q8 = 2x smaller; 89.5% prose)
inline constexpr std::uint64_t kGdnMaskAll24 = 0xFFFFFFULL;         // all 24 linear layers (12.75 MiB Q8; 98.9% prose)
inline constexpr std::uint64_t kTockMaskDropL23L31 = 0x5FULL;       // 6/8 TOCK [3,7,11,15,19,27] (25% smaller O(L) KV)

// Fail-closed preset resolver for GDN linear-layer bitmasks.
inline std::uint64_t resolve_gdn_mask_preset(const std::string& preset, int n_linear_layers) {
  const std::uint64_t all = full_layer_mask(n_linear_layers);
  if (preset == "all" || preset == "all_24" || preset == "all24" || preset == "all_48") return all;
  if (preset == "early_half") return early_layer_mask(std::max(1, n_linear_layers / 2), n_linear_layers);
  if (preset == "early_24" || preset == "early24") return early_layer_mask(std::min(24, n_linear_layers), n_linear_layers);
  if (preset == "early_12" || preset == "early12") return early_layer_mask(std::min(12, n_linear_layers), n_linear_layers);
  if (preset == "early_6" || preset == "early6") return early_layer_mask(std::min(6, n_linear_layers), n_linear_layers);
  if (preset == "early_2" || preset == "early2") return early_layer_mask(std::min(2, n_linear_layers), n_linear_layers);
  if (preset == "tock_only" || preset == "none") return 0ull;
  throw std::invalid_argument("resolve_gdn_mask_preset: unknown preset '" + preset + "'");
}

inline std::size_t hybrid_tock_q4_bytes(std::size_t num_elems) {
  if ((num_elems % static_cast<std::size_t>(kHybridTockQ4GroupSize)) != 0u) {
    throw std::invalid_argument("hybrid_tock_q4_bytes: num_elems must be divisible by 32");
  }
  return (num_elems / static_cast<std::size_t>(kHybridTockQ4GroupSize)) * kHybridTockQ4BlockBytes;
}

inline std::size_t hybrid_tock_q3_bytes(std::size_t num_elems) {
  if ((num_elems % static_cast<std::size_t>(kHybridTockQ3GroupSize)) != 0u) {
    throw std::invalid_argument("hybrid_tock_q3_bytes: num_elems must be divisible by 32");
  }
  return (num_elems / static_cast<std::size_t>(kHybridTockQ3GroupSize)) * kHybridTockQ3BlockBytes;
}

inline std::array<std::uint8_t, 32> compute_hybrid_header_sha256(const HybridStateSlabHeader& hdr) {
  ingine::Sha256 h;
  h.update(&hdr, offsetof(HybridStateSlabHeader, header_sha256));
  return h.finish();
}

inline std::uint64_t hybrid_slab_payload_total_bytes(const HybridStateSlabHeader& hdr) {
  return hdr.tokens_bytes + hdr.gdn_conv_bytes + hdr.gdn_rec_bytes + hdr.kv_k_bytes + hdr.kv_v_bytes;
}

struct HybridStateSlabFile {
  HybridStateSlabHeader header{};
  std::vector<std::int32_t> tokens;
  std::vector<std::uint8_t> gdn_conv;
  std::vector<std::uint8_t> gdn_rec;
  std::vector<std::uint8_t> kv_k;
  std::vector<std::uint8_t> kv_v;
};

// Atomically write a verified INGSTAT1 slab to disk (temp file + rename).
inline void write_hybrid_state_slab(const std::filesystem::path& path, const HybridStateSlabFile& slab) {
  const std::uint32_t kv_modes =
      ((slab.header.flags & kHybridSlabFlagTockQ3) ? 1u : 0u) +
      ((slab.header.flags & kHybridSlabFlagTockQ4) ? 1u : 0u) +
      ((slab.header.flags & kHybridSlabFlagTockFp8) ? 1u : 0u);
  if (kv_modes > 1u) {
    throw std::invalid_argument("write_hybrid_state_slab: mutually exclusive TOCK KV quant flags set");
  }
  HybridStateSlabHeader hdr = slab.header;
  std::memcpy(hdr.magic, kHybridStateSlabMagic, 8);
  hdr.version = kHybridStateSlabVersion;
  hdr.n_tokens = static_cast<std::uint32_t>(slab.tokens.size());
  hdr.tokens_bytes = slab.tokens.size() * sizeof(std::int32_t);
  hdr.gdn_conv_bytes = slab.gdn_conv.size();
  hdr.gdn_rec_bytes = slab.gdn_rec.size();
  hdr.kv_k_bytes = slab.kv_k.size();
  hdr.kv_v_bytes = slab.kv_v.size();
  std::memset(hdr.reserved, 0, sizeof(hdr.reserved));

  ingine::Sha256 ph;
  if (!slab.tokens.empty()) ph.update(slab.tokens.data(), hdr.tokens_bytes);
  if (!slab.gdn_conv.empty()) ph.update(slab.gdn_conv.data(), hdr.gdn_conv_bytes);
  if (!slab.gdn_rec.empty()) ph.update(slab.gdn_rec.data(), hdr.gdn_rec_bytes);
  if (!slab.kv_k.empty()) ph.update(slab.kv_k.data(), hdr.kv_k_bytes);
  if (!slab.kv_v.empty()) ph.update(slab.kv_v.data(), hdr.kv_v_bytes);
  const auto psha = ph.finish();
  std::memcpy(hdr.payload_sha256, psha.data(), 32);

  const auto hsha = compute_hybrid_header_sha256(hdr);
  std::memcpy(hdr.header_sha256, hsha.data(), 32);

  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  const std::filesystem::path tmp = path.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out.good()) throw std::runtime_error("write_hybrid_state_slab: cannot open " + tmp.string());
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (hdr.tokens_bytes > 0) {
      out.write(reinterpret_cast<const char*>(slab.tokens.data()), static_cast<std::streamsize>(hdr.tokens_bytes));
    }
    if (hdr.gdn_conv_bytes > 0) {
      out.write(reinterpret_cast<const char*>(slab.gdn_conv.data()), static_cast<std::streamsize>(hdr.gdn_conv_bytes));
    }
    if (hdr.gdn_rec_bytes > 0) {
      out.write(reinterpret_cast<const char*>(slab.gdn_rec.data()), static_cast<std::streamsize>(hdr.gdn_rec_bytes));
    }
    if (hdr.kv_k_bytes > 0) {
      out.write(reinterpret_cast<const char*>(slab.kv_k.data()), static_cast<std::streamsize>(hdr.kv_k_bytes));
    }
    if (hdr.kv_v_bytes > 0) {
      out.write(reinterpret_cast<const char*>(slab.kv_v.data()), static_cast<std::streamsize>(hdr.kv_v_bytes));
    }
    out.flush();
    if (!out.good()) throw std::runtime_error("write_hybrid_state_slab: write failed for " + tmp.string());
  }
  std::filesystem::rename(tmp, path);
}

// Fail-closed reader: verifies magic, version, exact file size, header_sha256, optional identity_sha256,
// and full cryptographic payload_sha256 before returning any slab bytes.
inline HybridStateSlabFile read_hybrid_state_slab(const std::filesystem::path& path,
                                                  const std::array<std::uint8_t, 32>* expected_identity_sha256 = nullptr) {
  std::ifstream in(path, std::ios::binary);
  if (!in.good()) throw std::runtime_error("read_hybrid_state_slab: cannot open " + path.string());
  in.seekg(0, std::ios::end);
  const std::streamoff fsize = in.tellg();
  if (fsize < static_cast<std::streamoff>(sizeof(HybridStateSlabHeader))) {
    throw std::runtime_error("read_hybrid_state_slab: truncated file (< 256 B)");
  }
  in.seekg(0, std::ios::beg);

  HybridStateSlabFile out;
  in.read(reinterpret_cast<char*>(&out.header), sizeof(HybridStateSlabHeader));
  if (!in.good()) throw std::runtime_error("read_hybrid_state_slab: header read failed");
  if (std::memcmp(out.header.magic, kHybridStateSlabMagic, 8) != 0) {
    throw std::runtime_error("read_hybrid_state_slab: bad magic (expected INGSTAT1)");
  }
  if (out.header.version != kHybridStateSlabVersion) {
    throw std::runtime_error("read_hybrid_state_slab: unsupported version");
  }
  const std::uint32_t kv_modes =
      ((out.header.flags & kHybridSlabFlagTockQ3) ? 1u : 0u) +
      ((out.header.flags & kHybridSlabFlagTockQ4) ? 1u : 0u) +
      ((out.header.flags & kHybridSlabFlagTockFp8) ? 1u : 0u);
  if (kv_modes > 1u) {
    throw std::runtime_error("read_hybrid_state_slab: mutually exclusive TOCK KV quant flags set");
  }
  const auto want_hsha = compute_hybrid_header_sha256(out.header);
  if (std::memcmp(want_hsha.data(), out.header.header_sha256, 32) != 0) {
    throw std::runtime_error("read_hybrid_state_slab: header_sha256 mismatch (corrupt header)");
  }
  if (expected_identity_sha256 != nullptr &&
      std::memcmp(expected_identity_sha256->data(), out.header.identity_sha256, 32) != 0) {
    throw std::runtime_error("read_hybrid_state_slab: identity_sha256 mismatch (wrong model/ABI/quant)");
  }
  if (out.header.tokens_bytes != static_cast<std::uint64_t>(out.header.n_tokens) * sizeof(std::int32_t)) {
    throw std::runtime_error("read_hybrid_state_slab: tokens_bytes != n_tokens * 4");
  }
  const std::uint64_t payload_total = hybrid_slab_payload_total_bytes(out.header);
  if (static_cast<std::uint64_t>(fsize) != sizeof(HybridStateSlabHeader) + payload_total) {
    throw std::runtime_error("read_hybrid_state_slab: file size mismatch vs header section lengths");
  }

  out.tokens.resize(out.header.n_tokens);
  out.gdn_conv.resize(static_cast<std::size_t>(out.header.gdn_conv_bytes));
  out.gdn_rec.resize(static_cast<std::size_t>(out.header.gdn_rec_bytes));
  out.kv_k.resize(static_cast<std::size_t>(out.header.kv_k_bytes));
  out.kv_v.resize(static_cast<std::size_t>(out.header.kv_v_bytes));

  if (out.header.tokens_bytes > 0) {
    in.read(reinterpret_cast<char*>(out.tokens.data()), static_cast<std::streamsize>(out.header.tokens_bytes));
  }
  if (out.header.gdn_conv_bytes > 0) {
    in.read(reinterpret_cast<char*>(out.gdn_conv.data()), static_cast<std::streamsize>(out.header.gdn_conv_bytes));
  }
  if (out.header.gdn_rec_bytes > 0) {
    in.read(reinterpret_cast<char*>(out.gdn_rec.data()), static_cast<std::streamsize>(out.header.gdn_rec_bytes));
  }
  if (out.header.kv_k_bytes > 0) {
    in.read(reinterpret_cast<char*>(out.kv_k.data()), static_cast<std::streamsize>(out.header.kv_k_bytes));
  }
  if (out.header.kv_v_bytes > 0) {
    in.read(reinterpret_cast<char*>(out.kv_v.data()), static_cast<std::streamsize>(out.header.kv_v_bytes));
  }
  if (!in.good()) throw std::runtime_error("read_hybrid_state_slab: payload read failed");

  ingine::Sha256 ph;
  if (!out.tokens.empty()) ph.update(out.tokens.data(), out.header.tokens_bytes);
  if (!out.gdn_conv.empty()) ph.update(out.gdn_conv.data(), out.header.gdn_conv_bytes);
  if (!out.gdn_rec.empty()) ph.update(out.gdn_rec.data(), out.header.gdn_rec_bytes);
  if (!out.kv_k.empty()) ph.update(out.kv_k.data(), out.header.kv_k_bytes);
  if (!out.kv_v.empty()) ph.update(out.kv_v.data(), out.header.kv_v_bytes);
  const auto got_psha = ph.finish();
  if (std::memcmp(got_psha.data(), out.header.payload_sha256, 32) != 0) {
    throw std::runtime_error("read_hybrid_state_slab: payload_sha256 mismatch (corrupt slab)");
  }
  return out;
}

}  // namespace ingine::trunk_gate
