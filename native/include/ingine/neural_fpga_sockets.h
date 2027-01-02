// INGPACK1 Gauge-Permuted Tile-Aligned Neural-FPGA Layer Sockets runtime primitives.
// Strictly CUDA-free C++20 header (lives in ingine_core; HIP/CPU/CUDA portable).
//
// Core mathematical invariant:
//   SwiGLU MLP intermediate dimension `I` is an exact permutation gauge symmetry:
//     W_down @ (SiLU(W_gate @ x) * (W_up @ x))
//       == (W_down P^T) @ (SiLU((P W_gate) @ x) * ((P W_up) @ x))
//   Permuting channels in descending Micromachine importance places cold/redundant channels
//   into contiguous tile-aligned tail sockets (tile_align in {128, 256}, matching NVFP4 gs=16,
//   FQ4/Q4_K gs=256, and MMA tile boundaries):
//     - Contiguous active base trunk: gate/up [I_active, H], down [H, I_active]
//     - Contiguous tail sockets:      n_sockets x (gate_s [T, H], up_s [T, H], down_s [H, T])
//   When k_active == 0 (idle socket), the base trunk runs on [I_active] with literal
//   0 FLOP / 0 HBM / 0 DMA overhead. When k_active > 0, orthogonal bitstreams hot-swap into
//   static-address double-buffered GPU socket slots via l+1 async DMA prefetch behind
//   LogicalTickCommitBarrier.
//
//   Hidden-dim `H` permutations across pre-existing quantization group boundaries risk
//   requantization PPL drift and are explicitly rejected fail-closed by
//   `validate_hidden_dim_permutation_guard`.
#pragma once

#include "core/sha256.h"
#include "core/weight_pack.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::trunk_gate {

inline constexpr char kNeuralFpgaSocketMetaKey[] = "ingine.neural_fpga_sockets.v1";
inline constexpr char kNeuralFpgaSocketSchemaVersion[] = "atlas_ingpack1_neural_fpga_sockets/v1";
inline constexpr std::size_t kNeuralFpgaSlotAlignBytes = 256u;

inline std::size_t align_up_bytes(std::size_t n, std::size_t align = kNeuralFpgaSlotAlignBytes) noexcept {
  return (n + (align - 1u)) & ~(align - 1u);
}

// Per-layer static-address GPU slot layout for a single tile-aligned SwiGLU socket payload.
struct NeuralFpgaSocketLayout {
  int hidden_size = 0;
  int tile_align = 256;
  std::size_t elem_bytes = 2;  // 2 = BF16/F16, 4 = F32
  std::size_t gate_bytes = 0;
  std::size_t up_bytes = 0;
  std::size_t down_bytes = 0;
  std::size_t gate_offset = 0;
  std::size_t up_offset = 0;
  std::size_t down_offset = 0;
  std::size_t slot_bytes_per_socket = 0;

  static NeuralFpgaSocketLayout compute(int hidden_size, int tile_align, std::size_t elem_bytes) {
    if (hidden_size <= 0) throw std::invalid_argument("NeuralFpgaSocketLayout: hidden_size <= 0");
    if (tile_align != 128 && tile_align != 256) {
      throw std::invalid_argument("NeuralFpgaSocketLayout: tile_align must be 128 or 256");
    }
    if (elem_bytes == 0) throw std::invalid_argument("NeuralFpgaSocketLayout: elem_bytes == 0");
    NeuralFpgaSocketLayout l;
    l.hidden_size = hidden_size;
    l.tile_align = tile_align;
    l.elem_bytes = elem_bytes;
    const std::size_t mat_bytes = static_cast<std::size_t>(tile_align) * static_cast<std::size_t>(hidden_size) * elem_bytes;
    l.gate_bytes = mat_bytes;
    l.up_bytes = mat_bytes;
    l.down_bytes = mat_bytes;
    l.gate_offset = 0;
    l.up_offset = align_up_bytes(l.gate_offset + l.gate_bytes);
    l.down_offset = align_up_bytes(l.up_offset + l.up_bytes);
    l.slot_bytes_per_socket = align_up_bytes(l.down_offset + l.down_bytes);
    return l;
  }

  [[nodiscard]] std::size_t double_buffer_vram_bytes(int max_active_sockets) const {
    if (max_active_sockets < 0) throw std::invalid_argument("max_active_sockets < 0");
    return 2u * static_cast<std::size_t>(max_active_sockets) * slot_bytes_per_socket;
  }
};

// Serializable descriptor embedded in INGPACK1 WeightPack metadata under kNeuralFpgaSocketMetaKey.
struct NeuralFpgaSocketDescriptor {
  std::string schema_version = kNeuralFpgaSocketSchemaVersion;
  std::string trunk_id;
  int num_layers = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int i_active = 0;
  int tile_align = 256;
  int n_sockets = 0;
  std::string dtype = "bf16";
  std::size_t slot_bytes_per_socket = 0;
  std::string socket_map_sha256;

  void validate() const {
    if (schema_version != kNeuralFpgaSocketSchemaVersion) {
      throw std::invalid_argument("NeuralFpgaSocketDescriptor: unexpected schema_version: " + schema_version);
    }
    if (trunk_id.empty()) throw std::invalid_argument("NeuralFpgaSocketDescriptor: empty trunk_id");
    if (num_layers <= 0) throw std::invalid_argument("NeuralFpgaSocketDescriptor: num_layers <= 0");
    if (hidden_size <= 0) throw std::invalid_argument("NeuralFpgaSocketDescriptor: hidden_size <= 0");
    if (tile_align != 128 && tile_align != 256) {
      throw std::invalid_argument("NeuralFpgaSocketDescriptor: tile_align must be 128 or 256");
    }
    if (intermediate_size <= 0 || (intermediate_size % tile_align) != 0) {
      throw std::invalid_argument("NeuralFpgaSocketDescriptor: intermediate_size not divisible by tile_align");
    }
    if (i_active <= 0 || i_active > intermediate_size || (i_active % tile_align) != 0) {
      throw std::invalid_argument("NeuralFpgaSocketDescriptor: invalid i_active alignment/bounds");
    }
    if (n_sockets < 0 || (intermediate_size - i_active) != n_sockets * tile_align) {
      throw std::invalid_argument("NeuralFpgaSocketDescriptor: n_sockets mismatch vs intermediate_size - i_active");
    }
    if (dtype != "bf16" && dtype != "f32" && dtype != "nvfp4") {
      throw std::invalid_argument("NeuralFpgaSocketDescriptor: unsupported dtype: " + dtype);
    }
    if (slot_bytes_per_socket == 0 || (slot_bytes_per_socket % kNeuralFpgaSlotAlignBytes) != 0) {
      throw std::invalid_argument("NeuralFpgaSocketDescriptor: slot_bytes_per_socket not 256B-aligned");
    }
  }

  [[nodiscard]] std::string to_json_string() const {
    validate();
    nlohmann::ordered_json j = {
        {"schema_version", schema_version},
        {"trunk_id", trunk_id},
        {"num_layers", num_layers},
        {"hidden_size", hidden_size},
        {"intermediate_size", intermediate_size},
        {"i_active", i_active},
        {"tile_align", tile_align},
        {"n_sockets", n_sockets},
        {"dtype", dtype},
        {"slot_bytes_per_socket", slot_bytes_per_socket},
        {"socket_map_sha256", socket_map_sha256},
    };
    return j.dump();
  }

  static NeuralFpgaSocketDescriptor from_json_string(std::string_view text) {
    const auto j = nlohmann::json::parse(text.begin(), text.end());
    NeuralFpgaSocketDescriptor d;
    d.schema_version = j.at("schema_version").get<std::string>();
    d.trunk_id = j.at("trunk_id").get<std::string>();
    d.num_layers = j.at("num_layers").get<int>();
    d.hidden_size = j.at("hidden_size").get<int>();
    d.intermediate_size = j.at("intermediate_size").get<int>();
    d.i_active = j.at("i_active").get<int>();
    d.tile_align = j.at("tile_align").get<int>();
    d.n_sockets = j.at("n_sockets").get<int>();
    d.dtype = j.at("dtype").get<std::string>();
    d.slot_bytes_per_socket = j.at("slot_bytes_per_socket").get<std::size_t>();
    d.socket_map_sha256 = j.value("socket_map_sha256", std::string{});
    d.validate();
    return d;
  }
};

// Verify `perm` is an exact bijection of [0 .. expected_size - 1].
inline bool is_exact_bijection(std::span<const std::int32_t> perm, int expected_size) {
  if (expected_size <= 0 || static_cast<int>(perm.size()) != expected_size) return false;
  std::vector<std::uint8_t> seen(static_cast<std::size_t>(expected_size), 0u);
  for (std::int32_t idx : perm) {
    if (idx < 0 || idx >= expected_size) return false;
    auto& s = seen[static_cast<std::size_t>(idx)];
    if (s != 0u) return false;
    s = 1u;
  }
  return true;
}

// Fail-closed guard for hidden-dimension `H` permutations on pre-quantized weights:
// Allows permutation iff:
//   (a) weights are unquantized (`!is_prequantized || group_size <= 1`), OR
//   (b) `perm` is an exact bijection AND every destination quantization group [g*gs .. (g+1)*gs - 1]
//       maps exclusively from a single source quantization group (whole-group permutation -> 0 requant drift).
// Rejects any cross-group permutation on pre-quantized tensors to prevent hidden-dim requant PPL drift.
inline bool validate_hidden_dim_permutation_guard(bool is_prequantized, int group_size,
                                                  std::span<const std::int32_t> perm) {
  const int H = static_cast<int>(perm.size());
  if (!is_exact_bijection(perm, H)) return false;
  if (!is_prequantized || group_size <= 1) return true;
  if ((H % group_size) != 0) return false;
  const int n_groups = H / group_size;
  for (int g = 0; g < n_groups; ++g) {
    const int base = g * group_size;
    const int src_group = perm[static_cast<std::size_t>(base)] / group_size;
    for (int r = 1; r < group_size; ++r) {
      if ((perm[static_cast<std::size_t>(base + r)] / group_size) != src_group) {
        return false;
      }
    }
  }
  return true;
}

// Deterministic SplitMix64 collar permutation builder for G1 causal-null verification:
//   - "cold_tail":   returns descending-importance `desc_perm` verbatim (tail = coldest channels).
//   - "hot_head":    rotates the top `drop_count` hottest channels to the tail [I - drop_count .. I - 1].
//   - "random_null": Fisher-Yates random bijection of [0..I-1] seeded deterministically by `(seed, layer_idx)`.
inline std::vector<std::int32_t> make_collar_permutation(std::span<const std::int32_t> desc_perm, int tile_size,
                                                         int drop_tail_tiles, std::string_view mode,
                                                         std::uint64_t seed, int layer_idx) {
  const int I = static_cast<int>(desc_perm.size());
  if (!is_exact_bijection(desc_perm, I)) {
    throw std::invalid_argument("make_collar_permutation: desc_perm is not a valid bijection");
  }
  if (tile_size != 128 && tile_size != 256) {
    throw std::invalid_argument("make_collar_permutation: tile_size must be 128 or 256");
  }
  if (drop_tail_tiles < 0 || drop_tail_tiles * tile_size >= I) {
    throw std::invalid_argument("make_collar_permutation: drop_tail_tiles out of range");
  }
  if (mode == "cold_tail") {
    return std::vector<std::int32_t>(desc_perm.begin(), desc_perm.end());
  }
  if (mode == "hot_head") {
    const int k = drop_tail_tiles * tile_size;
    std::vector<std::int32_t> out;
    out.reserve(static_cast<std::size_t>(I));
    // Active prefix = remaining cooler channels [k .. I-1], dropped tail = hottest [0 .. k-1]
    out.insert(out.end(), desc_perm.begin() + k, desc_perm.end());
    out.insert(out.end(), desc_perm.begin(), desc_perm.begin() + k);
    return out;
  }
  if (mode == "random_null") {
    std::vector<std::int32_t> out(static_cast<std::size_t>(I));
    std::iota(out.begin(), out.end(), 0);
    std::uint64_t s = seed ^ (static_cast<std::uint64_t>(layer_idx + 1) * 0x9e3779b97f4a7c15ull);
    auto next_u64 = [&]() {
      s += 0x9e3779b97f4a7c15ull;
      std::uint64_t z = s;
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
      return z ^ (z >> 31);
    };
    for (int i = I - 1; i > 0; --i) {
      const int j = static_cast<int>(next_u64() % static_cast<std::uint64_t>(i + 1));
      std::swap(out[static_cast<std::size_t>(i)], out[static_cast<std::size_t>(j)]);
    }
    return out;
  }
  throw std::invalid_argument("make_collar_permutation: unknown collar mode '" + std::string(mode) + "'");
}

// Per-layer socket activation mask for non-uniform / Half-DMA Neural-FPGA Socket Cartridges:
//   - "all":             all layers [0 .. num_layers - 1] apply socket cleave/swap.
//   - "early_late_16l":  only early [0..7] and late [num_layers-8 .. num_layers-1] layers swap/cleave
//                        while shared mid-layer skeleton stays static (50% async DMA on 32L trunks).
//   - "mid_only":        diagnostic inverse (only middle layers [8 .. num_layers-9]).
inline std::vector<std::uint8_t> make_layer_socket_mask(int num_layers, std::string_view preset) {
  if (num_layers <= 0) throw std::invalid_argument("make_layer_socket_mask: num_layers <= 0");
  std::vector<std::uint8_t> mask(static_cast<std::size_t>(num_layers), 0u);
  if (preset == "all" || preset.empty()) {
    std::fill(mask.begin(), mask.end(), 1u);
    return mask;
  }
  if (preset == "early_late_16l") {
    const int edge = std::min(8, num_layers / 2);
    for (int li = 0; li < num_layers; ++li) {
      if (li < edge || li >= num_layers - edge) mask[static_cast<std::size_t>(li)] = 1u;
    }
    return mask;
  }
  if (preset == "mid_only") {
    const int edge = std::min(8, num_layers / 2);
    for (int li = edge; li < num_layers - edge; ++li) mask[static_cast<std::size_t>(li)] = 1u;
    return mask;
  }
  throw std::invalid_argument("make_layer_socket_mask: unknown preset '" + std::string(preset) + "'");
}

// Loaded & fail-closed verified chemistry `atlas_g1_mlp_i_socket_map/v1` map.
struct NeuralFpgaSocketMap {
  std::string trunk_id;
  int num_layers = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  std::string file_sha256;
  std::vector<std::vector<std::int32_t>> layer_perms;

  static NeuralFpgaSocketMap load_json(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.good()) throw std::runtime_error("NeuralFpgaSocketMap: cannot open " + path.string());
    const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    ingine::Sha256 h;
    h.update(raw.data(), raw.size());

    const auto j = nlohmann::json::parse(raw);
    const std::string sv = j.at("schema_version").get<std::string>();
    if (sv != "atlas_g1_mlp_i_socket_map/v1") {
      throw std::invalid_argument("NeuralFpgaSocketMap: unsupported schema_version: " + sv);
    }

    NeuralFpgaSocketMap sm;
    sm.trunk_id = j.at("trunk_id").get<std::string>();
    sm.num_layers = j.at("num_layers").get<int>();
    sm.hidden_size = j.at("hidden_size").get<int>();
    sm.intermediate_size = j.at("intermediate_size").get<int>();
    sm.file_sha256 = ingine::sha256_hex(h.finish());

    const auto& layers = j.at("layers");
    if (!layers.is_array() || static_cast<int>(layers.size()) != sm.num_layers) {
      throw std::invalid_argument("NeuralFpgaSocketMap: layers count mismatch vs num_layers");
    }
    sm.layer_perms.resize(static_cast<std::size_t>(sm.num_layers));
    for (int li = 0; li < sm.num_layers; ++li) {
      const auto& lj = layers.at(static_cast<std::size_t>(li));
      if (lj.at("layer_idx").get<int>() != li) {
        throw std::invalid_argument("NeuralFpgaSocketMap: non-contiguous layer_idx at " + std::to_string(li));
      }
      if (lj.at("hidden_size").get<int>() != sm.hidden_size ||
          lj.at("intermediate_size").get<int>() != sm.intermediate_size) {
        throw std::invalid_argument("NeuralFpgaSocketMap: shape mismatch at layer " + std::to_string(li));
      }
      auto perm = lj.at("perm_descending_indices").get<std::vector<std::int32_t>>();
      if (!is_exact_bijection(perm, sm.intermediate_size)) {
        throw std::invalid_argument("NeuralFpgaSocketMap: layer " + std::to_string(li) +
                                    " perm_descending_indices is not a bijection of [0..I-1]");
      }
      sm.layer_perms[static_cast<std::size_t>(li)] = std::move(perm);
    }
    return sm;
  }
};

// Split gauge-permuted SwiGLU weights into contiguous active trunk [I_active] + `n_sockets` tile-aligned
// socket bitstreams (`gate_sock [T, H]`, `up_sock [T, H]`, `down_sock [H, T]`).
template <typename ElemT>
struct SplitSwiGluLayer {
  std::vector<ElemT> gate_active;  // [i_active, H]
  std::vector<ElemT> up_active;    // [i_active, H]
  std::vector<ElemT> down_active;  // [H, i_active]
  struct SocketPayload {
    std::vector<ElemT> gate_sock;  // [tile_align, H]
    std::vector<ElemT> up_sock;    // [tile_align, H]
    std::vector<ElemT> down_sock;  // [H, tile_align]
  };
  std::vector<SocketPayload> sockets;
};

template <typename ElemT>
inline SplitSwiGluLayer<ElemT> permute_and_split_swiglu_layer(
    std::span<const ElemT> gate_ih, std::span<const ElemT> up_ih, std::span<const ElemT> down_hi, int H, int I,
    std::span<const std::int32_t> perm, int i_active, int tile_align) {
  if (H <= 0 || I <= 0) throw std::invalid_argument("permute_and_split_swiglu_layer: invalid H/I");
  if (!is_exact_bijection(perm, I)) throw std::invalid_argument("permute_and_split_swiglu_layer: invalid perm");
  if (tile_align != 128 && tile_align != 256) {
    throw std::invalid_argument("permute_and_split_swiglu_layer: tile_align must be 128 or 256");
  }
  if (i_active <= 0 || i_active > I || (i_active % tile_align) != 0 || ((I - i_active) % tile_align) != 0) {
    throw std::invalid_argument("permute_and_split_swiglu_layer: i_active not tile-aligned");
  }
  const std::size_t full_elems = static_cast<std::size_t>(I) * static_cast<std::size_t>(H);
  if (gate_ih.size() != full_elems || up_ih.size() != full_elems || down_hi.size() != full_elems) {
    throw std::invalid_argument("permute_and_split_swiglu_layer: tensor size mismatch");
  }

  SplitSwiGluLayer<ElemT> out;
  const std::size_t act_elems = static_cast<std::size_t>(i_active) * static_cast<std::size_t>(H);
  out.gate_active.resize(act_elems);
  out.up_active.resize(act_elems);
  out.down_active.resize(act_elems);

  for (int r = 0; r < i_active; ++r) {
    const int src_r = perm[static_cast<std::size_t>(r)];
    std::memcpy(out.gate_active.data() + static_cast<std::size_t>(r) * H,
                gate_ih.data() + static_cast<std::size_t>(src_r) * H, static_cast<std::size_t>(H) * sizeof(ElemT));
    std::memcpy(out.up_active.data() + static_cast<std::size_t>(r) * H,
                up_ih.data() + static_cast<std::size_t>(src_r) * H, static_cast<std::size_t>(H) * sizeof(ElemT));
  }
  for (int h = 0; h < H; ++h) {
    const ElemT* src_row = down_hi.data() + static_cast<std::size_t>(h) * I;
    ElemT* dst_row = out.down_active.data() + static_cast<std::size_t>(h) * i_active;
    for (int c = 0; c < i_active; ++c) {
      dst_row[c] = src_row[perm[static_cast<std::size_t>(c)]];
    }
  }

  const int n_sockets = (I - i_active) / tile_align;
  out.sockets.resize(static_cast<std::size_t>(n_sockets));
  const std::size_t sock_elems = static_cast<std::size_t>(tile_align) * static_cast<std::size_t>(H);
  for (int s = 0; s < n_sockets; ++s) {
    auto& sp = out.sockets[static_cast<std::size_t>(s)];
    sp.gate_sock.resize(sock_elems);
    sp.up_sock.resize(sock_elems);
    sp.down_sock.resize(sock_elems);
    const int base_i = i_active + s * tile_align;
    for (int r = 0; r < tile_align; ++r) {
      const int src_r = perm[static_cast<std::size_t>(base_i + r)];
      std::memcpy(sp.gate_sock.data() + static_cast<std::size_t>(r) * H,
                  gate_ih.data() + static_cast<std::size_t>(src_r) * H, static_cast<std::size_t>(H) * sizeof(ElemT));
      std::memcpy(sp.up_sock.data() + static_cast<std::size_t>(r) * H,
                  up_ih.data() + static_cast<std::size_t>(src_r) * H, static_cast<std::size_t>(H) * sizeof(ElemT));
    }
    for (int h = 0; h < H; ++h) {
      const ElemT* src_row = down_hi.data() + static_cast<std::size_t>(h) * I;
      ElemT* dst_row = sp.down_sock.data() + static_cast<std::size_t>(h) * tile_align;
      for (int c = 0; c < tile_align; ++c) {
        dst_row[c] = src_row[perm[static_cast<std::size_t>(base_i + c)]];
      }
    }
  }
  return out;
}

// Pack a single SocketPayload into a contiguous 256B-aligned flat byte buffer matching NeuralFpgaSocketLayout
// for single-DMA static-address GPU slot upload.
template <typename ElemT>
inline std::vector<std::uint8_t> pack_socket_payload_bytes(
    const typename SplitSwiGluLayer<ElemT>::SocketPayload& sp, const NeuralFpgaSocketLayout& layout) {
  if (sizeof(ElemT) != layout.elem_bytes) {
    throw std::invalid_argument("pack_socket_payload_bytes: elem_bytes mismatch");
  }
  std::vector<std::uint8_t> buf(layout.slot_bytes_per_socket, 0u);
  std::memcpy(buf.data() + layout.gate_offset, sp.gate_sock.data(), layout.gate_bytes);
  std::memcpy(buf.data() + layout.up_offset, sp.up_sock.data(), layout.up_bytes);
  std::memcpy(buf.data() + layout.down_offset, sp.down_sock.data(), layout.down_bytes);
  return buf;
}

// Read & verify a NeuralFpgaSocketDescriptor stored inside an open INGPACK1 WeightPack.
inline NeuralFpgaSocketDescriptor read_socket_descriptor_from_ingpack(const ingine::WeightPack& pack) {
  const auto meta = pack.find_metadata(kNeuralFpgaSocketMetaKey);
  if (!meta.has_value()) {
    throw std::runtime_error("INGPACK1 missing metadata key: " + std::string(kNeuralFpgaSocketMetaKey));
  }
  return NeuralFpgaSocketDescriptor::from_json_string(*meta);
}

}  // namespace ingine::trunk_gate
