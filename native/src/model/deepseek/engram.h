#pragma once

#include "model/deepseek/config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ingine::model::deepseek {

// Tracks Engram compressed token history across chunks and rollbacks, matching
// DeepSeek-V4.1 inference/engram.py NgramHashState (stop_at_dead barrier semantics).
class EngramHashSession {
 public:
  static constexpr int32_t kDeadCid = -1;

  bool init_from_config(const DeepSeekV41Config& cfg, std::string* err = nullptr);
  bool init_explicit(std::vector<int32_t> layer_ids,
                     int32_t max_ngram_size,
                     int32_t n_heads,
                     int32_t pad_id,
                     std::vector<int32_t> token_map,
                     std::vector<int64_t> multipliers,
                     std::vector<int64_t> primes,
                     std::vector<int64_t> offsets,
                     std::string* err = nullptr);

  void reset();
  size_t position() const { return hist_cid_.size(); }
  size_t allocated_bytes() const noexcept;
  void truncate(size_t new_len);

  int32_t num_layers() const { return static_cast<int32_t>(layer_ids_.size()); }
  int32_t cols_per_layer() const { return (max_ngram_size_ - 1) * n_heads_; }

  // Hashes `seq_len` new tokens appending to rolling history.
  // `token_mask`: optional [seq_len] (0 -> masked/DEAD barrier, non-zero -> valid); nullptr = all valid.
  // `out_hashes`: receives seq_len * num_layers() * cols_per_layer() entries in [t][layer][col] order.
  bool step(const int32_t* token_ids,
            const uint8_t* token_mask,
            size_t seq_len,
            std::vector<int64_t>* out_hashes,
            std::string* err = nullptr);

 private:
  std::vector<int32_t> layer_ids_;
  int32_t max_ngram_size_ = 4;
  int32_t n_heads_ = 8;
  int32_t pad_id_ = 2;
  std::vector<int32_t> token_map_;
  std::vector<int64_t> multipliers_;
  std::vector<int64_t> primes_;
  std::vector<int64_t> offsets_;

  std::vector<int32_t> hist_cid_;
  std::vector<uint8_t> hist_valid_;
};

}  // namespace ingine::model::deepseek
