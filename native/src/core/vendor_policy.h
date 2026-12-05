// Pure CUDA-free C++20 target vendor architecture, tile, and memory-streaming policy helpers.
// Incorporates verified patterns studied from Strata / Project Maya (MIT) and ggml-sycl (MIT) while keeping
// execution 100% pure native atlas-ingine C++. Host-unit-testable with zero vendor SDK headers required.
#pragma once

#include <algorithm>
#include <array>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::vendor {

namespace hip {

enum class ArchFamily : std::uint8_t {
  Unknown = 0,
  Rdna1 = 1,
  Rdna2 = 2,
  Rdna3 = 3,
  Rdna35 = 4,
  Rdna4 = 5,
  Cdna1 = 6,
  Cdna2 = 7,
  Cdna3 = 8,
  Cdna4 = 9,
};

struct HipArchInfo {
  ArchFamily family = ArchFamily::Unknown;
  int warp_size = 32;
  std::size_t lds_bytes = 65536;
  bool has_sudot4 = false;
  bool has_sdot4 = false;
  bool has_rdna_wmma = false;
  bool is_wave64 = false;
  bool requires_fp_contract_on = false;
  bool validated_tier = false;
  bool is_unified_apu = false;
};

constexpr std::string_view strip_target_features(std::string_view arch) noexcept {
  const std::size_t colon = arch.find(':');
  return colon == std::string_view::npos ? arch : arch.substr(0, colon);
}

constexpr HipArchInfo classify_hip_arch(std::string_view raw_arch) noexcept {
  const std::string_view arch = strip_target_features(raw_arch);
  if (arch == "gfx1100" || arch == "gfx1101" || arch == "gfx1102" || arch == "gfx1103") {
    const bool has_wmma = (arch != "gfx1103");
    const bool validated = (arch == "gfx1100" || arch == "gfx1101");
    return HipArchInfo{ArchFamily::Rdna3, 32, 65536, true, false, has_wmma, false, false, validated, false};
  }
  if (arch == "gfx1150" || arch == "gfx1151") {
    return HipArchInfo{ArchFamily::Rdna35, 32, 65536, true, false, true, false, false, (arch == "gfx1151"), true};
  }
  if (arch == "gfx1200" || arch == "gfx1201") {
    return HipArchInfo{ArchFamily::Rdna4, 32, 65536, true, false, true, false, false, true, false};
  }
  if (arch == "gfx1030" || arch == "gfx1031" || arch == "gfx1032" || arch == "gfx1034") {
    return HipArchInfo{ArchFamily::Rdna2, 32, 65536, false, (arch != "gfx1034"), false, false, false, false, false};
  }
  if (arch == "gfx1010" || arch == "gfx1011" || arch == "gfx1012") {
    return HipArchInfo{ArchFamily::Rdna1, 32, 65536, false, false, false, false, false, false, false};
  }
  if (arch == "gfx906" || arch == "gfx908") {
    return HipArchInfo{ArchFamily::Cdna1, 64, 65536, false, true, false, true, false, false, false};
  }
  if (arch == "gfx90a") {
    return HipArchInfo{ArchFamily::Cdna2, 64, 65536, false, true, false, true, false, false, false};
  }
  if (arch == "gfx942") {
    return HipArchInfo{ArchFamily::Cdna3, 64, 65536, false, true, false, true, true, false, false};
  }
  if (arch == "gfx950") {
    return HipArchInfo{ArchFamily::Cdna4, 64, 65536, false, true, false, true, true, false, false};
  }
  return HipArchInfo{};
}

// Owner-pinned benchmark floor numbers for AMD Strix Halo Ryzen AI Max+ 395 128 GB (gfx1151) + Qwen3.8-Flash-Next
// (recorded strictly as numeric performance targets to beat; proprietary reference, strict zero code reuse).
struct StrixHaloMetrics {
  double decode_code_tok_s = 0.0;
  double decode_prose_tok_s = 0.0;
  double decode_edit_tok_s = 0.0;
  double decode_tool_tok_s = 0.0;
  double decode_multilang_tok_s = 0.0;
  double prefill_8k_tok_s = 0.0;
  double prefill_32k_tok_s = 0.0;
  double prefill_131k_tok_s = 0.0;
  double agent_turn_30k_96k_s = 0.0;
  double agent_ttft_30k_96k_s = 0.0;
  double cold_34k_s = 0.0;
};

struct StrixHaloTargetFloor {
  double min_decode_code_tok_s = 100.0;
  double min_decode_prose_tok_s = 70.0;
  double min_decode_edit_tok_s = 121.0;
  double min_decode_tool_tok_s = 88.0;
  double min_decode_multilang_tok_s = 67.0;
  double min_prefill_8k_tok_s = 1983.0;
  double min_prefill_32k_tok_s = 1876.0;
  double min_prefill_131k_tok_s = 1796.0;
  double max_agent_turn_30k_96k_s = 2.1;
  double max_agent_ttft_30k_96k_s = 1.2;
  double max_cold_34k_s = 19.0;

  constexpr bool meets_all(const StrixHaloMetrics& m) const noexcept {
    return m.decode_code_tok_s > min_decode_code_tok_s &&
           m.decode_prose_tok_s > min_decode_prose_tok_s &&
           m.decode_edit_tok_s > min_decode_edit_tok_s &&
           m.decode_tool_tok_s > min_decode_tool_tok_s &&
           m.decode_multilang_tok_s > min_decode_multilang_tok_s &&
           m.prefill_8k_tok_s > min_prefill_8k_tok_s &&
           m.prefill_32k_tok_s > min_prefill_32k_tok_s &&
           m.prefill_131k_tok_s > min_prefill_131k_tok_s &&
           m.agent_turn_30k_96k_s > 0.0 && m.agent_turn_30k_96k_s < max_agent_turn_30k_96k_s &&
           m.agent_ttft_30k_96k_s > 0.0 && m.agent_ttft_30k_96k_s < max_agent_ttft_30k_96k_s &&
           m.cold_34k_s > 0.0 && m.cold_34k_s < max_cold_34k_s;
  }
};

// RDNA3 (gfx11) vs RDNA4 (gfx12) 16x16x16 WMMA output lane row mapping (Strata / Maya rdna_wmma pattern, MIT).
constexpr int wmma_result_row(ArchFamily family, int lane_half, int value_idx) noexcept {
  return (family == ArchFamily::Rdna4) ? (8 * lane_half + value_idx) : (2 * value_idx + lane_half);
}

// Compute compressed-to-LDS tile footprint for wave32 RDNA direct MoE dequantization without FP16 buffers.
constexpr std::size_t compressed_lds_tile_bytes(int tile_rows, int tile_cols, int bits_per_weight) noexcept {
  if (tile_rows <= 0 || tile_cols <= 0 || bits_per_weight <= 0) return 0;
  return (static_cast<std::size_t>(tile_rows) * static_cast<std::size_t>(tile_cols) *
          static_cast<std::size_t>(bits_per_weight) + 7u) / 8u;
}

// Host policy for HIP scalar EXL3 prompt tile row selection (adapted from Strata exl3_hip_scalar.hpp, MIT).
inline int parse_exl3_scalar_mode(std::string_view value) noexcept {
  if (value.empty() || value == "0" || value == "8") return 8;
  if (value == "auto") return -1;
  if (value == "12") return 12;
  if (value == "16") return 16;
  if (value == "24") return 24;
  return 8;
}

inline int parse_positive_cutoff(std::string_view value, int fallback) noexcept {
  if (value.empty()) return fallback;
  unsigned acc = 0;
  for (char c : value) {
    if (c < '0' || c > '9') return fallback;
    const unsigned digit = static_cast<unsigned>(c - '0');
    if (acc > (static_cast<unsigned>(INT_MAX) - digit) / 10u) return fallback;
    acc = acc * 10u + digit;
  }
  return static_cast<int>(acc);
}

constexpr int select_exl3_scalar_rows(int mode, bool gate_up, int max_rows, int gate_up_min, int down_min) noexcept {
  if (mode != -1) return mode;
  return gate_up ? (max_rows < gate_up_min ? 8 : 12) : (max_rows < down_min ? 12 : 24);
}

// Matrix-core operand coordinate (row, col) within a single warp/wavefront tile.
struct MatrixCoord {
  int row = 0;
  int col = 0;
  constexpr bool operator==(const MatrixCoord&) const noexcept = default;
};

struct HipCodegenFlags {
  bool prefer_cumode = false;
  bool use_flat_workgroup_size_attr = true;
  bool prefer_nontemporal_weight_loads = false;
  bool requires_fp_contract_on = false;
  bool has_mfma_wave64 = false;
  bool has_rdna4_half_frag_wmma = false;
  bool has_fp8_matrix_core = false;
  int rdna_wmma_a_b_elems_per_lane = 0;
};

// Codegen feature matrix for AMD RDNA3/3.5/4 & CDNA1-4 (patterns studied from tinygrad tc.py / cstyle.py, MIT).
constexpr HipCodegenFlags classify_hip_codegen_flags(const HipArchInfo& info) noexcept {
  HipCodegenFlags f{};
  f.requires_fp_contract_on = info.requires_fp_contract_on;
  f.prefer_cumode = (info.family == ArchFamily::Rdna3 || info.family == ArchFamily::Rdna35 ||
                     info.family == ArchFamily::Rdna4);
  // Streaming decode weights on unified Strix Halo (gfx1151) benefit from __builtin_nontemporal_load to preserve MALL.
  f.prefer_nontemporal_weight_loads = (info.family == ArchFamily::Rdna35 && info.is_unified_apu);
  f.has_mfma_wave64 = (info.family == ArchFamily::Cdna1 || info.family == ArchFamily::Cdna2 ||
                       info.family == ArchFamily::Cdna3 || info.family == ArchFamily::Cdna4);
  f.has_rdna4_half_frag_wmma = (info.family == ArchFamily::Rdna4);
  f.has_fp8_matrix_core = (info.family == ArchFamily::Rdna4 || info.family == ArchFamily::Cdna3 ||
                           info.family == ArchFamily::Cdna4);
  if (info.family == ArchFamily::Rdna4) {
    f.rdna_wmma_a_b_elems_per_lane = 8;
  } else if (info.has_rdna_wmma) {
    f.rdna_wmma_a_b_elems_per_lane = 16;
  }
  return f;
}

// RDNA3 (gfx1100/gfx1151) 16x16x16 WMMA A/B coordinates: 32 lanes, 16 elems/lane (duplicated across lane halves).
constexpr MatrixCoord rdna3_wmma_frag_a_coord(int lane, int elem) noexcept {
  return MatrixCoord{lane & 15, elem & 15};
}
constexpr MatrixCoord rdna3_wmma_frag_b_coord(int lane, int elem) noexcept {
  return MatrixCoord{elem & 15, lane & 15};
}

// RDNA4 (gfx1200/gfx1201) 16x16x16 WMMA A/B coordinates: k2 moves into lane bit 4 -> 8 elems/lane (50% less load traffic).
constexpr MatrixCoord rdna4_wmma_frag_a_coord(int lane, int elem) noexcept {
  const int m = lane & 15;
  const int k = (elem & 3) | (((lane >> 4) & 1) << 2) | (((elem >> 2) & 1) << 3);
  return MatrixCoord{m, k};
}
constexpr MatrixCoord rdna4_wmma_frag_b_coord(int lane, int elem) noexcept {
  const int n = lane & 15;
  const int k = (elem & 3) | (((lane >> 4) & 1) << 2) | (((elem >> 2) & 1) << 3);
  return MatrixCoord{k, n};
}

// CDNA3/CDNA4 (gfx942/gfx950) Wave64 16x16xK MFMA coordinates (K in {16, 32, 128}).
constexpr int mfma_k_coord(int K, int lane, int elem) noexcept {
  const int lane_hi = (lane >> 4) & 3;
  if (K == 16) return (elem & 3) | (lane_hi << 2);
  if (K == 32) return (elem & 7) | (lane_hi << 3);
  // CDNA4 FP8 16x16x128 packs two K=64 halves; bit 4 of elem selects k6 (the upper 64 half).
  if (K == 128) return (elem & 15) | (lane_hi << 4) | (((elem >> 4) & 1) << 6);
  return -1;
}
constexpr MatrixCoord mfma_16x16_frag_a_coord(int K, int lane, int elem) noexcept {
  return MatrixCoord{lane & 15, mfma_k_coord(K, lane, elem)};
}
constexpr MatrixCoord mfma_16x16_frag_b_coord(int K, int lane, int elem) noexcept {
  return MatrixCoord{mfma_k_coord(K, lane, elem), lane & 15};
}
constexpr MatrixCoord mfma_16x16_frag_c_coord(int lane, int elem) noexcept {
  return MatrixCoord{(elem & 3) | (((lane >> 4) & 3) << 2), lane & 15};
}

// Decide whether an open 2 MiB-aligned INGPACK1 mmap should be zero-copy device-mapped via
// hipHostRegisterMapped / cudaHostRegisterMapped instead of copied through DeviceUploader.
// Enabled by default on unified-memory APUs (e.g., AMD Strix Halo gfx1151 128 GB LPDDR5X);
// opt-out via INGINE_UNIFIED_PACK_ZEROCOPY=0, opt-in override via INGINE_UNIFIED_PACK_ZEROCOPY=1.
constexpr bool should_use_zero_copy_weight_pack(bool unified_memory, bool is_weight_pack,
                                                std::string_view env_override = {}) noexcept {
  if (!is_weight_pack) return false;
  if (env_override == "0" || env_override == "false" || env_override == "FALSE" || env_override == "off") {
    return false;
  }
  if (env_override == "1" || env_override == "true" || env_override == "TRUE" || env_override == "on") {
    return true;
  }
  return unified_memory;
}

}  // namespace hip

namespace mlx {

enum class MemoryResidencyMode : std::uint8_t {
  FullUnifiedResident = 0,
  BoundedStreamingRing = 1,
};

inline constexpr std::size_t kCompactPhoneRingCapBytes = 2469606195ull;  // ~2.3 GiB
inline constexpr std::size_t kTabletMacRingCapBytes = 3221225472ull;     // 3.0 GiB
inline constexpr std::size_t kDefaultPreadPieceBytes = 1ull << 20;       // 1 MiB parallel pread pieces
inline constexpr std::size_t kDefaultSlotBytes = 32ull << 20;            // 32 MiB double/ring-buffered slots

struct StreamingBudgetPlan {
  MemoryResidencyMode mode = MemoryResidencyMode::FullUnifiedResident;
  std::size_t total_ram_bytes = 0;
  std::size_t recommended_working_set_bytes = 0;
  std::size_t model_pack_bytes = 0;
  std::size_t staging_ring_bytes = 0;
  std::size_t slot_bytes = kDefaultSlotBytes;
  std::size_t ring_slots = 0;
  std::size_t pread_piece_bytes = kDefaultPreadPieceBytes;
  bool pin_host_memory = false;
};

constexpr std::size_t align_page_up(std::size_t bytes, std::size_t page_size = 16384u) noexcept {
  if (page_size <= 1u || bytes == 0u) return bytes;
  const std::size_t rem = bytes % page_size;
  return rem == 0u ? bytes : (bytes + (page_size - rem));
}

constexpr bool can_async_blit_d2d(bool same_buffer, std::size_t src_offset, std::size_t dst_offset,
                                  std::size_t bytes) noexcept {
  if (bytes == 0 || !same_buffer) return true;
  if (src_offset <= dst_offset) return bytes <= (dst_offset - src_offset);
  return bytes <= (src_offset - dst_offset);
}

enum class BufferRangeMatch : std::uint8_t {
  Unregistered = 0,
  Valid = 1,
  OutOfBounds = 2,
};

struct RegisteredRange {
  std::uintptr_t base = 0;
  std::size_t length = 0;
};

struct BufferRangeLookup {
  BufferRangeMatch status = BufferRangeMatch::Unregistered;
  std::size_t index = 0;
  std::size_t offset = 0;
};

// Distinguishes an unregistered host pointer from a pointer touching a registered MTLBuffer whose
// requested [ptr_addr, ptr_addr + bytes) span stays in-bounds (Valid) vs crosses either boundary (OutOfBounds).
inline BufferRangeLookup classify_registered_range(const std::vector<RegisteredRange>& spans,
                                                   std::uintptr_t ptr_addr,
                                                   std::size_t bytes) noexcept {
  if (ptr_addr == 0) return {};
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const RegisteredRange& s = spans[i];
    if (s.length == 0) continue;
    if (ptr_addr >= s.base) {
      const std::size_t off = static_cast<std::size_t>(ptr_addr - s.base);
      if (off < s.length) {
        if (bytes <= s.length - off) {
          return BufferRangeLookup{BufferRangeMatch::Valid, i, off};
        }
        return BufferRangeLookup{BufferRangeMatch::OutOfBounds, i, off};
      }
    } else if (bytes > static_cast<std::size_t>(s.base - ptr_addr)) {
      return BufferRangeLookup{BufferRangeMatch::OutOfBounds, i, 0};
    }
  }
  return {};
}

// Plans unified-memory full residency vs fixed 2.3–3.0 GiB streaming staging ring (for 4–8 GB Apple Silicon /
// iPhone / iPad alongside our ~9 GB EXL3 pack and up to ~14 GB 3-bit S quant packs).
constexpr StreamingBudgetPlan plan_streaming_budget(std::size_t total_ram_bytes,
                                                    std::size_t recommended_working_set_bytes,
                                                    std::size_t model_pack_bytes,
                                                    bool compact_mobile_target = false,
                                                    std::size_t slot_bytes = kDefaultSlotBytes) noexcept {
  StreamingBudgetPlan plan;
  plan.total_ram_bytes = total_ram_bytes;
  plan.recommended_working_set_bytes =
      recommended_working_set_bytes > 0 ? recommended_working_set_bytes : (total_ram_bytes * 3u) / 4u;
  plan.model_pack_bytes = model_pack_bytes;
  plan.slot_bytes = slot_bytes > 0 ? slot_bytes : kDefaultSlotBytes;

  constexpr std::size_t kMinHeadroomBytes = 1536ull << 20;  // keep 1.5 GiB headroom for KV + activations + OS
  const bool fits_full =
      plan.recommended_working_set_bytes > model_pack_bytes + kMinHeadroomBytes &&
      model_pack_bytes > 0 && !compact_mobile_target;

  if (fits_full) {
    plan.mode = MemoryResidencyMode::FullUnifiedResident;
    plan.staging_ring_bytes = std::min<std::size_t>(plan.slot_bytes * 4u, 256ull << 20);
    plan.ring_slots = std::max<std::size_t>(2u, plan.staging_ring_bytes / plan.slot_bytes);
    plan.pin_host_memory = total_ram_bytes >= (24ull << 30);
    return plan;
  }

  plan.mode = MemoryResidencyMode::BoundedStreamingRing;
  const std::size_t hard_cap = (total_ram_bytes <= (6ull << 30) || compact_mobile_target)
                                   ? kCompactPhoneRingCapBytes
                                   : kTabletMacRingCapBytes;
  const std::size_t working_cap =
      plan.recommended_working_set_bytes > (512ull << 20)
          ? (plan.recommended_working_set_bytes - (512ull << 20))
          : plan.slot_bytes * 2u;
  const std::size_t raw_budget = std::min(hard_cap, std::min(working_cap, kTabletMacRingCapBytes));
  std::size_t slots = std::max<std::size_t>(2u, raw_budget / plan.slot_bytes);
  // Keep exact byte count <= hard_cap at slot granularity.
  while (slots > 2u && slots * plan.slot_bytes > hard_cap) --slots;
  plan.ring_slots = slots;
  plan.staging_ring_bytes = slots * plan.slot_bytes;
  plan.pin_host_memory = false;  // avoid Jetsam / swap pressure on compact 4-8 GB unified devices
  return plan;
}

inline constexpr std::uint32_t kRecommendedMaxCommandBuffers = 1024u;

struct MtlGpuTierPolicy {
  int apple_family = 0;
  bool supports_bf16 = false;
  bool supports_simdgroup_mm = false;
  bool supports_icb_concurrent_dispatch = false;
  bool uses_residency_set = false;
  std::uint32_t recommended_max_command_buffers = kRecommendedMaxCommandBuffers;
};

// Apple GPU tier capabilities (MTLGPUFamilyApple6+ BF16, Apple7+ simdgroup_mm/ICB, Apple9+ MTLResidencySet).
constexpr MtlGpuTierPolicy classify_apple_gpu_tier(int apple_family_number) noexcept {
  MtlGpuTierPolicy p{};
  p.apple_family = apple_family_number > 0 ? apple_family_number : 0;
  p.supports_bf16 = p.apple_family >= 6;
  p.supports_simdgroup_mm = p.apple_family >= 7;
  p.supports_icb_concurrent_dispatch = p.apple_family >= 7;
  p.uses_residency_set = p.apple_family >= 9;
  p.recommended_max_command_buffers = kRecommendedMaxCommandBuffers;
  return p;
}

// Apple Metal 8x8x8 simdgroup_matrix fragment coordinates (32 lanes, 2 elements/lane; tinygrad tc.py:146-148).
struct MetalMatrixCoord {
  int row = 0;
  int col = 0;
  constexpr bool operator==(const MetalMatrixCoord&) const noexcept = default;
};

constexpr MetalMatrixCoord metal_simdgroup_8x8_frag_a_coord(int lane, int elem) noexcept {
  const int m = ((lane >> 1) & 1) | (((lane >> 2) & 1) << 1) | (((lane >> 4) & 1) << 2);
  const int k = (elem & 1) | ((lane & 1) << 1) | (((lane >> 3) & 1) << 2);
  return MetalMatrixCoord{m, k};
}
constexpr MetalMatrixCoord metal_simdgroup_8x8_frag_b_coord(int lane, int elem) noexcept {
  const int k = ((lane >> 1) & 1) | (((lane >> 2) & 1) << 1) | (((lane >> 4) & 1) << 2);
  const int n = (elem & 1) | ((lane & 1) << 1) | (((lane >> 3) & 1) << 2);
  return MetalMatrixCoord{k, n};
}
constexpr MetalMatrixCoord metal_simdgroup_8x8_frag_c_coord(int lane, int elem) noexcept {
  const int m = ((lane >> 1) & 1) | (((lane >> 2) & 1) << 1) | (((lane >> 4) & 1) << 2);
  const int n = (elem & 1) | ((lane & 1) << 1) | (((lane >> 3) & 1) << 2);
  return MetalMatrixCoord{m, n};
}

// O(log N) sorted interval map for Metal buffer range lookup (replaces O(N) unordered_map scan).
template <typename Handle>
class AddressRangeTable {
 public:
  struct Entry {
    std::size_t length = 0;
    Handle handle{};
  };

  bool insert(std::uintptr_t base, std::size_t length, Handle handle) {
    if (base == 0u || length == 0u || base > (std::uintptr_t(-1) - length)) return false;
    const std::uintptr_t end = base + length;
    auto next = entries_.lower_bound(base);
    if (next != entries_.end() && next->first < end) return false;
    if (next != entries_.begin()) {
      auto prev = std::prev(next);
      if (prev->first + prev->second.length > base) return false;
    }
    entries_.emplace_hint(next, base, Entry{length, std::move(handle)});
    return true;
  }

  bool erase(std::uintptr_t base) { return entries_.erase(base) > 0u; }

  BufferRangeMatch classify(std::uintptr_t addr, std::size_t bytes, Handle& out_handle,
                            std::size_t& out_offset, std::size_t& out_length) const noexcept {
    if (addr == 0u || entries_.empty()) return BufferRangeMatch::Unregistered;
    auto next = entries_.upper_bound(addr);
    if (next != entries_.begin()) {
      auto prev = std::prev(next);
      const std::size_t off = static_cast<std::size_t>(addr - prev->first);
      const std::size_t len = prev->second.length;
      if (off < len) {
        out_offset = off;
        out_length = len;
        if (bytes <= len - off) {
          out_handle = prev->second.handle;
          return BufferRangeMatch::Valid;
        }
        return BufferRangeMatch::OutOfBounds;
      }
    }
    if (next != entries_.end()) {
      const std::size_t gap = static_cast<std::size_t>(next->first - addr);
      if (bytes > gap) {
        out_offset = 0u;
        out_length = next->second.length;
        return BufferRangeMatch::OutOfBounds;
      }
    }
    return BufferRangeMatch::Unregistered;
  }

  bool lookup(std::uintptr_t addr, std::size_t bytes, Handle& out_handle, std::size_t& out_offset) const {
    std::size_t length = 0u;
    return classify(addr, bytes, out_handle, out_offset, length) == BufferRangeMatch::Valid;
  }

  [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
  void clear() noexcept { entries_.clear(); }

 private:
  std::map<std::uintptr_t, Entry> entries_;
};

// Host-testable planner for MTLIndirectCommandBuffer (maxKernelBufferBindCount=1) packed 64-bit GPU-address
// argument buffers with O(1) decode-step patching (mirrors tinygrad MetalDevice.new_icb layout).
struct MtlIndirectDispatchSpec {
  std::uint32_t pipeline_id = 0;
  std::array<std::uint32_t, 3> grid{1, 1, 1};
  std::array<std::uint32_t, 3> threadgroup{32, 1, 1};
  std::size_t arg_buffer_offset = 0;
  std::size_t arg_buffer_bytes = 0;
  std::size_t inline_bytes = 0;
  std::uint32_t num_gpu_addresses = 0;
  bool insert_barrier_after = true;
};

class MtlIndirectBatchPlan {
 public:
  static constexpr std::size_t kSlotAlign = 16u;

  std::size_t add_dispatch(std::uint32_t pipeline_id, std::array<std::uint32_t, 3> grid,
                           std::array<std::uint32_t, 3> threadgroup, const std::vector<std::uint64_t>& gpu_addresses,
                           const void* inline_params = nullptr, std::size_t inline_bytes = 0,
                           bool insert_barrier_after = true) {
    if (grid[0] == 0u || grid[1] == 0u || grid[2] == 0u || threadgroup[0] == 0u || threadgroup[1] == 0u ||
        threadgroup[2] == 0u) {
      throw std::invalid_argument("MtlIndirectBatchPlan: zero dispatch dimension");
    }
    if (inline_bytes > 0u && inline_params == nullptr) {
      throw std::invalid_argument("MtlIndirectBatchPlan: null inline_params with nonzero inline_bytes");
    }
    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    if (gpu_addresses.size() > std::numeric_limits<std::uint32_t>::max() ||
        gpu_addresses.size() > kMaxSz / sizeof(std::uint64_t)) {
      throw std::overflow_error("MtlIndirectBatchPlan: gpu_addresses byte size overflow");
    }
    const std::size_t addr_bytes = gpu_addresses.size() * sizeof(std::uint64_t);
    if (inline_bytes > kMaxSz - addr_bytes) {
      throw std::overflow_error("MtlIndirectBatchPlan: payload size overflow");
    }
    const std::size_t raw_bytes = addr_bytes + inline_bytes;
    const auto checked_align_up = [](std::size_t v) -> std::size_t {
      if (v > kMaxSz - (kSlotAlign - 1u)) throw std::overflow_error("MtlIndirectBatchPlan: alignment overflow");
      return align_page_up(v, kSlotAlign);
    };
    const std::size_t start = checked_align_up(arg_blob_.size());
    const std::size_t total_bytes = checked_align_up(raw_bytes);
    if (total_bytes > kMaxSz - start) {
      throw std::overflow_error("MtlIndirectBatchPlan: arg buffer size overflow");
    }
    arg_blob_.resize(start + total_bytes, 0u);
    if (addr_bytes > 0u) std::memcpy(arg_blob_.data() + start, gpu_addresses.data(), addr_bytes);
    if (inline_bytes > 0u) std::memcpy(arg_blob_.data() + start + addr_bytes, inline_params, inline_bytes);

    MtlIndirectDispatchSpec spec;
    spec.pipeline_id = pipeline_id;
    spec.grid = grid;
    spec.threadgroup = threadgroup;
    spec.arg_buffer_offset = start;
    spec.arg_buffer_bytes = total_bytes;
    spec.inline_bytes = inline_bytes;
    spec.num_gpu_addresses = static_cast<std::uint32_t>(gpu_addresses.size());
    spec.insert_barrier_after = insert_barrier_after;
    const std::size_t idx = dispatches_.size();
    dispatches_.push_back(spec);
    return idx;
  }

  void patch_gpu_address(std::size_t dispatch_idx, std::uint32_t arg_idx, std::uint64_t new_gpu_addr) {
    if (dispatch_idx >= dispatches_.size()) throw std::out_of_range("MtlIndirectBatchPlan: bad dispatch_idx");
    const auto& spec = dispatches_[dispatch_idx];
    if (arg_idx >= spec.num_gpu_addresses) throw std::out_of_range("MtlIndirectBatchPlan: bad arg_idx");
    const std::size_t off = spec.arg_buffer_offset + static_cast<std::size_t>(arg_idx) * sizeof(std::uint64_t);
    std::memcpy(arg_blob_.data() + off, &new_gpu_addr, sizeof(new_gpu_addr));
  }

  void patch_inline_bytes(std::size_t dispatch_idx, std::size_t inline_offset, const void* data, std::size_t bytes) {
    if (dispatch_idx >= dispatches_.size()) throw std::out_of_range("MtlIndirectBatchPlan: bad dispatch_idx");
    if (bytes > 0u && data == nullptr) {
      throw std::invalid_argument("MtlIndirectBatchPlan: null data with nonzero patch length");
    }
    const auto& spec = dispatches_[dispatch_idx];
    if (inline_offset > spec.inline_bytes || bytes > spec.inline_bytes - inline_offset) {
      throw std::out_of_range("MtlIndirectBatchPlan: inline patch exceeds declared inline_bytes");
    }
    const std::size_t base =
        spec.arg_buffer_offset + static_cast<std::size_t>(spec.num_gpu_addresses) * sizeof(std::uint64_t);
    if (bytes > 0u) std::memcpy(arg_blob_.data() + base + inline_offset, data, bytes);
  }

  [[nodiscard]] const std::vector<MtlIndirectDispatchSpec>& dispatches() const noexcept { return dispatches_; }
  [[nodiscard]] const std::vector<std::uint8_t>& arg_buffer() const noexcept { return arg_blob_; }

 private:
  std::vector<MtlIndirectDispatchSpec> dispatches_;
  std::vector<std::uint8_t> arg_blob_;
};

// Host-testable completion latch for Metal stream synchronization: wakes on EITHER event signal
// OR terminal command-buffer completion/error so a failed-before-signal barrier never deadlocks.
class SignalOrErrorWaiter {
 public:
  void notify_signaled() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      signaled_ = true;
    }
    cv_.notify_all();
  }

  void notify_terminal_completion(bool failed, std::string error_msg = {}) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      terminal_completed_ = true;
      if (failed && !failed_) {
        failed_ = true;
        error_msg_ = error_msg.empty() ? "command buffer failed" : std::move(error_msg);
      }
    }
    cv_.notify_all();
  }

  // Blocks until terminal completion (or immediate failure wake); throws std::runtime_error on failure.
  void wait_terminal() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return terminal_completed_ || failed_; });
    if (failed_) throw std::runtime_error(error_msg_);
  }

  // Blocks until either event signal or terminal error/completion; throws std::runtime_error on failure.
  void wait_signal_or_terminal() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return signaled_ || terminal_completed_ || failed_; });
    if (failed_) throw std::runtime_error(error_msg_);
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool signaled_ = false;
  bool terminal_completed_ = false;
  bool failed_ = false;
  std::string error_msg_;
};

}  // namespace mlx

namespace sycl {

inline constexpr std::uint32_t kIntelPciVendorId = 0x8086u;

enum class IntelArchFamily : std::uint8_t {
  Unknown = 0,
  XeLp = 1,
  XeHpgAlchemist = 2,
  XeHpcPonteVecchio = 3,
  Xe2Battlemage = 4,
  Xe2LunarLake = 5,
};

struct SyclDeviceCandidate {
  bool is_gpu = false;
  bool is_level_zero = false;
  std::string_view vendor_lower{};
  std::uint32_t vendor_id = 0;
};

struct SyclDeviceProbe {
  bool is_gpu = false;
  bool is_level_zero = false;
  bool host_unified_memory = false;
  std::string_view vendor_lower{};
  std::uint32_t vendor_id = 0;
  std::string_view name_lower{};
  int min_subgroup = 0;
  int max_subgroup = 0;
  bool supports_sg8 = false;
  bool supports_sg16 = false;
  bool supports_sg32 = false;
  bool has_runtime_xmx_dpas = false;
  bool has_runtime_bf16 = false;
};

struct SyclArchInfo {
  IntelArchFamily family = IntelArchFamily::Unknown;
  int min_subgroup = 0;
  int max_subgroup = 0;
  int preferred_subgroup = 0;
  bool has_xmx_dpas = false;
  bool prefer_level_zero_direct_alloc = false;
  bool requires_dnnl_intel_vendor_filter = true;
};

constexpr bool is_intel_vendor(std::string_view vendor_lower, std::uint32_t vendor_id) noexcept {
  return vendor_id == kIntelPciVendorId || vendor_lower.find("intel") != std::string_view::npos;
}

// Filters and prioritizes Intel GPUs only (Level Zero before OpenCL); never accepts CPUs or non-Intel GPUs.
inline std::vector<std::size_t> select_intel_gpu_indices(const std::vector<SyclDeviceCandidate>& candidates) {
  std::vector<std::size_t> out;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const auto& c = candidates[i];
    if (c.is_gpu && is_intel_vendor(c.vendor_lower, c.vendor_id) && c.is_level_zero) {
      out.push_back(i);
    }
  }
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const auto& c = candidates[i];
    if (c.is_gpu && is_intel_vendor(c.vendor_lower, c.vendor_id) && !c.is_level_zero) {
      out.push_back(i);
    }
  }
  return out;
}

// Classifies an Intel GPU strictly from verified vendor identity, device name, queried subgroup widths,
// and runtime XMX/matrix aspect capabilities (never inferring XMX or Battlemage from subgroup width).
constexpr SyclArchInfo classify_intel_device(const SyclDeviceProbe& probe) noexcept {
  if (!probe.is_gpu || !is_intel_vendor(probe.vendor_lower, probe.vendor_id)) {
    return SyclArchInfo{IntelArchFamily::Unknown, 0, 0, 0, false, false, false};
  }

  IntelArchFamily family = IntelArchFamily::Unknown;
  if (probe.name_lower.find("ponte") != std::string_view::npos ||
      probe.name_lower.find("data center gpu max") != std::string_view::npos) {
    family = IntelArchFamily::XeHpcPonteVecchio;
  } else if (probe.name_lower.find("battlemage") != std::string_view::npos ||
             probe.name_lower.find("b580") != std::string_view::npos ||
             probe.name_lower.find("b570") != std::string_view::npos ||
             probe.name_lower.find(" bmg") != std::string_view::npos) {
    family = IntelArchFamily::Xe2Battlemage;
  } else if (probe.name_lower.find("lunar lake") != std::string_view::npos ||
             probe.name_lower.find("140v") != std::string_view::npos ||
             probe.name_lower.find("130v") != std::string_view::npos) {
    family = IntelArchFamily::Xe2LunarLake;
  } else if (probe.name_lower.find("alchemist") != std::string_view::npos ||
             probe.name_lower.find("a770") != std::string_view::npos ||
             probe.name_lower.find("a750") != std::string_view::npos ||
             probe.name_lower.find("a580") != std::string_view::npos ||
             probe.name_lower.find("a380") != std::string_view::npos ||
             probe.name_lower.find("a310") != std::string_view::npos ||
             probe.name_lower.find("data center gpu flex") != std::string_view::npos ||
             probe.name_lower.find("dg2") != std::string_view::npos) {
    family = IntelArchFamily::XeHpgAlchemist;
  } else if (probe.name_lower.find("iris") != std::string_view::npos ||
             probe.name_lower.find("uhd") != std::string_view::npos ||
             probe.name_lower.find("xe-lp") != std::string_view::npos ||
             probe.name_lower.find("gen12") != std::string_view::npos ||
             probe.name_lower.find("meteor lake") != std::string_view::npos ||
             probe.name_lower.find("arrow lake") != std::string_view::npos) {
    family = IntelArchFamily::XeLp;
  }

  int preferred = 0;
  if (probe.supports_sg16) preferred = 16;
  else if (probe.supports_sg32) preferred = 32;
  else if (probe.supports_sg8) preferred = 8;
  else preferred = probe.min_subgroup;

  return SyclArchInfo{
      family,
      probe.min_subgroup,
      probe.max_subgroup,
      preferred,
      probe.has_runtime_xmx_dpas,
      probe.is_level_zero && !probe.host_unified_memory,
      true,
  };
}

constexpr int select_rmsnorm_workgroup(int hidden_size, int subgroup_size) noexcept {
  const int sg = (subgroup_size == 8 || subgroup_size == 16 || subgroup_size == 32) ? subgroup_size : 16;
  const int target = hidden_size >= 2048 ? 256 : 128;
  const int aligned = (target / sg) * sg;
  return aligned >= sg ? aligned : sg;
}

constexpr bool dnnl_vendor_filter_is_intel(std::string_view env_value) noexcept {
  return env_value == "INTEL" || env_value == "intel";
}

}  // namespace sycl

}  // namespace ingine::vendor