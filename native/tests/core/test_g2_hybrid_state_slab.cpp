// SPDX-License-Identifier: Apache-2.0
#include "ingine/hybrid_state_slab.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>

int main() {
  using namespace ingine::trunk_gate;
  const auto path = std::filesystem::temp_directory_path() /
                    ("ingstat1-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  HybridStateSlabFile src;
  src.header.n_linear_layers = 48;
  src.header.gdn_layer_mask = resolve_gdn_mask_preset("early_2", 48);
  src.header.flags = kHybridSlabFlagTockQ3;
  src.tokens = {5, 7};
  src.gdn_conv = {2, 3};
  src.gdn_rec = {8, 4};
  src.kv_k.assign(hybrid_tock_q3_bytes(32), 7);
  src.kv_v.assign(hybrid_tock_q3_bytes(32), 9);
  write_hybrid_state_slab(path, src);
  std::array<std::uint8_t, 32> identity{};
  const auto dst = read_hybrid_state_slab(path, &identity);
  if (dst.header.gdn_layer_mask != 3 || dst.tokens != src.tokens || dst.gdn_conv != src.gdn_conv ||
      dst.gdn_rec != src.gdn_rec || dst.kv_k != src.kv_k || dst.kv_v != src.kv_v ||
      dst.header.kv_k_bytes != 14 || popcount_mask_layers(resolve_gdn_mask_preset("all_48", 48), 48) != 48) {
    throw std::runtime_error("slab round trip or layer selection failed");
  }
  identity[0] = 1;
  try {
    (void)read_hybrid_state_slab(path, &identity);
    throw std::logic_error("identity mismatch accepted");
  } catch (const std::runtime_error&) {
  }
  src.header.flags |= kHybridSlabFlagTockQ4;
  try {
    write_hybrid_state_slab(path, src);
    throw std::logic_error("mixed KV formats accepted");
  } catch (const std::invalid_argument&) {
  }
  {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(-1, std::ios::end);
    file.put(0);
    if (!file) throw std::runtime_error("fixture mutation failed");
  }
  try {
    (void)read_hybrid_state_slab(path);
    throw std::logic_error("changed payload accepted");
  } catch (const std::runtime_error&) {
  }
  std::filesystem::remove(path);
}
