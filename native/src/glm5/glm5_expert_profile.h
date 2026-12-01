// Binary STRP v1 expert residency profile loader and writer (CUDA-free).
#pragma once

#include <cstdint>
#include <filesystem>
#include <utility>
#include <vector>

namespace ingine::glm5 {

struct Glm5ExpertProfile {
  std::uint32_t version = 1;
  int n_layers = 0;
  int n_expert = 0;
  std::uint32_t declared_slots = 0;
  std::vector<std::pair<int, int>> ranked_pairs;  // filtered to [0, trunk_layers)
};

// Reads a Project Maya / StrataEngine STRP v1 binary expert profile.
// Accepts profile.n_layers >= trunk_layers (e.g. 46-layer export with NextN on a 45-layer trunk),
// validates expert count, exact byte length, bounds, and duplicate-free pairs.
Glm5ExpertProfile read_strp_expert_profile(const std::filesystem::path& path, int trunk_layers, int expected_experts);

// Writes a canonical STRP v1 expert profile atomically (temp file + rename).
void write_strp_expert_profile(const std::filesystem::path& path, int n_layers, int n_expert,
                               std::uint32_t declared_slots,
                               const std::vector<std::pair<int, int>>& ranked_pairs);

}  // namespace ingine::glm5
