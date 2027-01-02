// SPDX-License-Identifier: Apache-2.0
#include "ingine/neural_fpga_sockets.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

int main() {
  using namespace ingine::trunk_gate;
  constexpr int hidden = 3, tile = 128, rows = 2 * tile;
  const auto layout = NeuralFpgaSocketLayout::compute(hidden, tile, sizeof(std::uint16_t));
  if (layout.up_offset % 256 || layout.down_offset % 256 ||
      layout.double_buffer_vram_bytes(2) != 4 * layout.slot_bytes_per_socket) {
    throw std::runtime_error("incorrect slot alignment or capacity");
  }
  std::vector<std::int32_t> perm(rows);
  std::iota(perm.begin(), perm.end(), 0);
  std::reverse(perm.begin(), perm.end());
  if (!validate_hidden_dim_permutation_guard(true, 32, perm)) {
    throw std::runtime_error("groupwise reversal rejected");
  }
  std::vector<std::uint16_t> gate(rows * hidden), up(gate.size()), down(gate.size());
  std::iota(gate.begin(), gate.end(), 0);
  std::iota(up.begin(), up.end(), 1000);
  std::iota(down.begin(), down.end(), 2000);
  const auto split = permute_and_split_swiglu_layer<std::uint16_t>(gate, up, down, hidden, rows, perm, tile, tile);
  if (split.sockets.size() != 1) throw std::runtime_error("expected a single cold tile");
  const auto& socket = split.sockets.front();
  for (int i = 0; i < rows; ++i) {
    const int offset = i % tile;
    for (int h = 0; h < hidden; ++h) {
      const int r = offset * hidden + h, c = h * tile + offset;
      if ((i < tile ? split.gate_active : socket.gate_sock)[r] != gate[perm[i] * hidden + h] ||
          (i < tile ? split.up_active : socket.up_sock)[r] != up[perm[i] * hidden + h] ||
          (i < tile ? split.down_active : socket.down_sock)[c] != down[h * rows + perm[i]]) {
        throw std::runtime_error("SwiGLU permutation changed tensor pairing");
      }
    }
  }
  const auto bytes = pack_socket_payload_bytes<std::uint16_t>(socket, layout);
  if (bytes.size() != layout.slot_bytes_per_socket ||
      std::memcmp(bytes.data() + layout.gate_offset, socket.gate_sock.data(), layout.gate_bytes) ||
      std::memcmp(bytes.data() + layout.up_offset, socket.up_sock.data(), layout.up_bytes) ||
      std::memcmp(bytes.data() + layout.down_offset, socket.down_sock.data(), layout.down_bytes)) {
    throw std::runtime_error("socket payload differs from source");
  }
  std::swap(perm[0], perm[32]);
  if (validate_hidden_dim_permutation_guard(true, 32, perm)) throw std::runtime_error("cross-group swap accepted");
  perm[0] = perm[1];
  if (is_exact_bijection(perm, rows)) throw std::runtime_error("duplicate channel accepted");
}
