#include "model/deepseek/engram.h"

namespace ingine::model::deepseek {
namespace {

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

}  // namespace

bool EngramHashSession::init_from_config(const DeepSeekV41Config& cfg, std::string* err) {
  return init_explicit(cfg.engram_layer_ids,
                       cfg.engram_max_ngram_size,
                       cfg.engram_n_heads,
                       cfg.engram_pad_token_id,
                       cfg.gguf_engram_token_map,
                       cfg.gguf_engram_multipliers,
                       cfg.gguf_engram_primes,
                       cfg.gguf_engram_offsets,
                       err);
}

bool EngramHashSession::init_explicit(std::vector<int32_t> layer_ids,
                                      int32_t max_ngram_size,
                                      int32_t n_heads,
                                      int32_t pad_id,
                                      std::vector<int32_t> token_map,
                                      std::vector<int64_t> multipliers,
                                      std::vector<int64_t> primes,
                                      std::vector<int64_t> offsets,
                                      std::string* err) {
  if (layer_ids.empty() || max_ngram_size < 2 || n_heads <= 0) {
    return fail(err, "EngramHashSession: invalid layer_ids / ngram size / head count");
  }
  const size_t n_layers = layer_ids.size();
  const size_t n_cols = static_cast<size_t>(max_ngram_size - 1) * static_cast<size_t>(n_heads);
  const size_t need_mult = n_layers * static_cast<size_t>(max_ngram_size);
  const size_t need_cols = n_layers * n_cols;

  if (token_map.empty()) return fail(err, "EngramHashSession: empty token_map");
  if (multipliers.size() != need_mult) {
    return fail(err, "EngramHashSession: multipliers size mismatch");
  }
  if (primes.size() != need_cols || offsets.size() != need_cols) {
    return fail(err, "EngramHashSession: primes/offsets size mismatch");
  }
  for (int64_t pr : primes) {
    if (pr <= 0) return fail(err, "EngramHashSession: non-positive modulus prime");
  }

  layer_ids_ = std::move(layer_ids);
  max_ngram_size_ = max_ngram_size;
  n_heads_ = n_heads;
  pad_id_ = pad_id;
  token_map_ = std::move(token_map);
  multipliers_ = std::move(multipliers);
  primes_ = std::move(primes);
  offsets_ = std::move(offsets);
  reset();
  return true;
}

void EngramHashSession::reset() {
  std::vector<int32_t>().swap(hist_cid_);
  std::vector<uint8_t>().swap(hist_valid_);
}

size_t EngramHashSession::allocated_bytes() const noexcept {
  return layer_ids_.capacity() * sizeof(int32_t) +
         token_map_.capacity() * sizeof(int32_t) +
         multipliers_.capacity() * sizeof(int64_t) +
         primes_.capacity() * sizeof(int64_t) +
         offsets_.capacity() * sizeof(int64_t) +
         hist_cid_.capacity() * sizeof(int32_t) +
         hist_valid_.capacity() * sizeof(uint8_t);
}

void EngramHashSession::truncate(size_t new_len) {
  if (new_len < hist_cid_.size()) {
    hist_cid_.resize(new_len);
    hist_valid_.resize(new_len);
  }
}

bool EngramHashSession::step(const int32_t* token_ids,
                             const uint8_t* token_mask,
                             size_t seq_len,
                             std::vector<int64_t>* out_hashes,
                             std::string* err) {
  if (!out_hashes) return fail(err, "EngramHashSession::step: null output");
  if (token_map_.empty()) return fail(err, "EngramHashSession::step: session not initialized");
  if (seq_len == 0) {
    out_hashes->clear();
    return true;
  }
  if (!token_ids) return fail(err, "EngramHashSession::step: null token_ids");

  // Pre-validate full chunk before computing or mutating rolling history / output (atomic on failure).
  std::vector<int32_t> chunk_cids(seq_len);
  std::vector<uint8_t> chunk_valid(seq_len);
  for (size_t t = 0; t < seq_len; ++t) {
    const int32_t raw_tok = token_ids[t];
    if (raw_tok < 0 || static_cast<size_t>(raw_tok) >= token_map_.size()) {
      return fail(err, "EngramHashSession::step: token_id out of vocab range");
    }
    const bool valid = !token_mask || (token_mask[t] != 0);
    chunk_valid[t] = valid ? 1U : 0U;
    chunk_cids[t] = valid ? token_map_[static_cast<size_t>(raw_tok)] : kDeadCid;
  }

  const size_t n_layers = layer_ids_.size();
  const int32_t n_prev = max_ngram_size_ - 1;
  const size_t n_cols = static_cast<size_t>(n_prev) * static_cast<size_t>(n_heads_);
  const size_t base_pos = hist_cid_.size();
  std::vector<int64_t> local_hashes(seq_len * n_layers * n_cols);

  for (size_t t = 0; t < seq_len; ++t) {
    const bool valid = (chunk_valid[t] != 0);
    const int32_t cid = chunk_cids[t];
    const size_t cur_pos = base_pos + t;

    for (size_t l_idx = 0; l_idx < n_layers; ++l_idx) {
      const size_t m_base = l_idx * static_cast<size_t>(max_ngram_size_);
      for (int32_t k = 0; k < n_prev; ++k) {
        int64_t mix = 0;
        if (!valid) {
          // Masked positions hash an all-pad window.
          mix = static_cast<int64_t>(pad_id_) * multipliers_[m_base];
          for (int32_t j = 1; j <= k + 1; ++j) {
            mix ^= static_cast<int64_t>(pad_id_) * multipliers_[m_base + static_cast<size_t>(j)];
          }
        } else {
          mix = static_cast<int64_t>(cid) * multipliers_[m_base];
          bool hit_dead = false;
          for (int32_t j = 1; j <= k + 1; ++j) {
            int64_t prev = pad_id_;
            if (!hit_dead && cur_pos >= static_cast<size_t>(j)) {
              const size_t hist_idx = cur_pos - static_cast<size_t>(j);
              const bool h_valid = (hist_idx < base_pos) ? (hist_valid_[hist_idx] != 0)
                                                         : (chunk_valid[hist_idx - base_pos] != 0);
              if (!h_valid) {
                hit_dead = true;
              } else {
                prev = (hist_idx < base_pos) ? hist_cid_[hist_idx] : chunk_cids[hist_idx - base_pos];
              }
            }
            mix ^= prev * multipliers_[m_base + static_cast<size_t>(j)];
          }
        }

        for (int32_t h = 0; h < n_heads_; ++h) {
          const size_t col = static_cast<size_t>(k) * static_cast<size_t>(n_heads_) + static_cast<size_t>(h);
          const size_t flat_param = l_idx * n_cols + col;
          const int64_t hashed = (mix % primes_[flat_param]) + offsets_[flat_param];
          local_hashes[(t * n_layers + l_idx) * n_cols + col] = hashed;
        }
      }
    }
  }

  // Atomic commit after full chunk validation and hash computation succeed.
  hist_cid_.insert(hist_cid_.end(), chunk_cids.begin(), chunk_cids.end());
  hist_valid_.insert(hist_valid_.end(), chunk_valid.begin(), chunk_valid.end());
  *out_hashes = std::move(local_hashes);
  return true;
}

}  // namespace ingine::model::deepseek
