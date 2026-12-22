#include "ingine/platonic_ddb_pop.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/sha256.h"
#include "ingine/graph_peel.h"

namespace ingine::wave37 {

std::vector<int> quantize_to_int_opcodes(const std::vector<double>& vec, int levels) {
  if (vec.empty()) {
    throw std::invalid_argument("quantize_to_int_opcodes requires non-empty vector");
  }
  if (levels < 2 || (levels % 2) != 0) {
    throw std::invalid_argument("quantize_to_int_opcodes requires even levels >= 2");
  }
  double mx = 1e-8;
  for (double x : vec) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument("quantize_to_int_opcodes rejects non-finite input");
    }
    mx = std::max(mx, std::fabs(x));
  }
  const int half = levels / 2;
  std::vector<int> out;
  out.reserve(vec.size());
  for (double x : vec) {
    // Round-half-to-even matches numpy.round() deterministically across platforms.
    const double scaled = (x / mx) * static_cast<double>(half - 1);
    const int q = std::clamp(static_cast<int>(std::nearbyint(scaled)), -half, half - 1);
    out.push_back(q);
  }
  return out;
}

VLNgramOpcodePopMembrane::VLNgramOpcodePopMembrane(std::vector<int> secret_opcodes)
    : secret_(std::move(secret_opcodes)) {
  if (secret_.empty()) {
    throw std::invalid_argument("VLNgramOpcodePopMembrane requires non-empty secret_opcodes");
  }
}

OpcodePopResult VLNgramOpcodePopMembrane::probe_1bit(const std::vector<int>& candidate) {
  ++queries_;
  if (candidate.empty()) {
    throw std::invalid_argument("probe_1bit requires non-empty candidate");
  }
  if (candidate == secret_) {
    ++pops_;
    return {true, std::nullopt};
  }
  const std::size_t n = std::min(candidate.size(), secret_.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (candidate[i] != secret_[i]) {
      return {false, std::pair<int, int>{static_cast<int>(i), candidate[i]}};
    }
  }
  return {false, std::pair<int, int>{static_cast<int>(candidate.size() - 1u), candidate.back()}};
}

FractionalizedSubspaceDDB::FractionalizedSubspaceDDB(int rank, std::vector<int> domain)
    : rank_(rank), domain_(std::move(domain)) {
  if (rank_ < 1 || rank_ > 64) {
    throw std::invalid_argument("FractionalizedSubspaceDDB rank must be in [1, 64]");
  }
  if (domain_.empty()) {
    throw std::invalid_argument("FractionalizedSubspaceDDB domain must be non-empty");
  }
  nogoods_.resize(static_cast<std::size_t>(rank_));
}

int FractionalizedSubspaceDDB::record_nogood(int axis, int bad_opcode) {
  if (axis < 0 || axis >= rank_) {
    throw std::invalid_argument("FractionalizedSubspaceDDB axis out of range");
  }
  auto& ng = nogoods_[static_cast<std::size_t>(axis)];
  ng.insert(bad_opcode);
  const int rem = static_cast<int>(domain_.size()) - static_cast<int>(ng.size());
  peel_history_.push_back({axis, bad_opcode, rem});
  return rem;
}

int FractionalizedSubspaceDDB::next_valid_opcode(int axis) const {
  if (axis < 0 || axis >= rank_) {
    throw std::invalid_argument("FractionalizedSubspaceDDB axis out of range");
  }
  const auto& ng = nogoods_[static_cast<std::size_t>(axis)];
  for (int v : domain_) {
    if (ng.find(v) == ng.end()) {
      return v;
    }
  }
  throw std::runtime_error("Domain exhausted on axis " + std::to_string(axis));
}

bool FractionalizedSubspaceDDB::verify_candidate_clean(const std::vector<int>& candidate) {
  if (static_cast<int>(candidate.size()) != rank_) {
    throw std::invalid_argument("candidate length must match DDB rank");
  }
  for (int ax = 0; ax < rank_; ++ax) {
    const auto& ng = nogoods_[static_cast<std::size_t>(ax)];
    if (ng.find(candidate[static_cast<std::size_t>(ax)]) != ng.end()) {
      ++revisit_violations_;
      return false;
    }
  }
  return true;
}

std::vector<int> FractionalizedSubspaceDDB::dynamic_backjump_step(const std::vector<int>& current,
                                                                  std::pair<int, int> culprit) {
  if (static_cast<int>(current.size()) != rank_) {
    throw std::invalid_argument("current length must match DDB rank");
  }
  const int ax = culprit.first;
  const int bad_val = culprit.second;
  (void)record_nogood(ax, bad_val);
  std::vector<int> nxt = current;
  nxt[static_cast<std::size_t>(ax)] = next_valid_opcode(ax);
  return nxt;
}

SchmittKneePolarityFlipper::SchmittKneePolarityFlipper(std::string initial_polarity,
                                                       double high_thresh,
                                                       double low_thresh)
    : polarity_(std::move(initial_polarity)),
      high_thresh_(high_thresh),
      low_thresh_(low_thresh) {
  if (polarity_ != "nogood" && polarity_ != "greedy") {
    throw std::invalid_argument("initial_polarity must be 'nogood' or 'greedy'");
  }
  if (!std::isfinite(high_thresh_) || !std::isfinite(low_thresh_) ||
      low_thresh_ < 0.0 || high_thresh_ > 1.0 || low_thresh_ > high_thresh_) {
    throw std::invalid_argument("invalid Schmitt thresholds");
  }
}

const std::string& SchmittKneePolarityFlipper::step(int step_idx, double signal, bool popped_1bit) {
  if (!std::isfinite(signal)) {
    throw std::invalid_argument("Schmitt signal must be finite");
  }
  const std::string old = polarity_;
  if (popped_1bit) {
    polarity_ = (polarity_ == "nogood") ? "greedy" : "nogood";
    flips_.push_back({step_idx, "1bit_pop_knee", old, polarity_});
  } else if (polarity_ == "nogood" && signal >= high_thresh_) {
    polarity_ = "greedy";
    flips_.push_back({step_idx, "schmitt_high_knee", old, polarity_});
  } else if (polarity_ == "greedy" && signal <= low_thresh_) {
    polarity_ = "nogood";
    flips_.push_back({step_idx, "schmitt_low_knee", old, polarity_});
  }
  return polarity_;
}

VlLzpChannels compress_0byte_vl_lzp_channels(const std::uint8_t* data, std::size_t size,
                                             std::uint8_t ctx_len,
                                             std::uint8_t hash_bits,
                                             std::uint8_t min_match) {
  if (data == nullptr && size > 0u) {
    throw std::invalid_argument("compress_0byte_vl_lzp_channels received null data with non-zero size");
  }
  if (ctx_len != 4u) {
    throw std::invalid_argument("compress_0byte_vl_lzp_channels requires ctx_len == 4");
  }
  if (hash_bits < 8u || hash_bits > 24u) {
    throw std::invalid_argument("compress_0byte_vl_lzp_channels hash_bits must be in [8, 24]");
  }
  if (min_match < 1u || min_match > 16u) {
    throw std::invalid_argument("compress_0byte_vl_lzp_channels min_match must be in [1, 16]");
  }
  if (size > 0xFFFFFFFFu) {
    throw std::invalid_argument("compress_0byte_vl_lzp_channels input exceeds uint32");
  }

  const std::uint32_t table_size = 1u << hash_bits;
  const std::uint32_t mask = table_size - 1u;
  std::vector<std::int64_t> table(table_size, -1);

  VlLzpChannels ch;
  ch.orig_bytes = static_cast<std::uint32_t>(size);
  ch.ctx_len = ctx_len;
  ch.hash_bits = hash_bits;
  ch.min_match = min_match;
  ch.orig_sha256 = ingine::sha256_hex(ingine::sha256_bytes(data, size));

  const std::size_t prefix = std::min<std::size_t>(ctx_len, size);
  if (prefix > 0u) {
    ch.literals.insert(ch.literals.end(), data, data + prefix);
  }

  std::uint8_t flag_byte = 0u;
  int flag_bits = 0;
  std::size_t i = prefix;
  while (i < size) {
    const std::uint32_t key = (static_cast<std::uint32_t>(data[i - 4u]) << 24) |
                              (static_cast<std::uint32_t>(data[i - 3u]) << 16) |
                              (static_cast<std::uint32_t>(data[i - 2u]) << 8) |
                              static_cast<std::uint32_t>(data[i - 1u]);
    const std::uint32_t h = ((key * 2654435761u) >> (32u - hash_bits)) & mask;
    const std::int64_t prev = table[h];
    table[h] = static_cast<std::int64_t>(i);
    if (prev != -1) {
      std::size_t mlen = 0u;
      const std::size_t max_m = std::min<std::size_t>(255u, size - i);
      const auto prev_u = static_cast<std::size_t>(prev);
      while (mlen < max_m && data[prev_u + mlen] == data[i + mlen]) {
        ++mlen;
      }
      if (mlen >= min_match) {
        flag_byte |= static_cast<std::uint8_t>(1u << flag_bits);
        ++flag_bits;
        if (flag_bits == 8) {
          ch.flags.push_back(flag_byte);
          flag_byte = 0u;
          flag_bits = 0;
        }
        ch.lengths.push_back(static_cast<std::uint8_t>(mlen));
        ++ch.pops_accepted;
        ch.bytes_matched += mlen;
        i += mlen;
        continue;
      }
      ++flag_bits;
      if (flag_bits == 8) {
        ch.flags.push_back(flag_byte);
        flag_byte = 0u;
        flag_bits = 0;
      }
      ch.literals.push_back(data[i]);
      ++ch.pops_missed;
      ++i;
    } else {
      ch.literals.push_back(data[i]);
      ++i;
    }
  }
  if (flag_bits > 0) {
    ch.flags.push_back(flag_byte);
  }
  ch.coverage_pct = round_decimals(
      100.0 * static_cast<double>(ch.bytes_matched) / static_cast<double>(std::max<std::size_t>(size, 1u)), 2);
  return ch;
}

std::vector<std::uint8_t> decompress_0byte_vl_lzp_channels(const VlLzpChannels& ch) {
  if (ch.ctx_len != 4u || ch.hash_bits < 8u || ch.hash_bits > 24u) {
    throw std::invalid_argument("invalid VlLzpChannels header");
  }
  const std::size_t n = ch.orig_bytes;
  const std::uint32_t table_size = 1u << ch.hash_bits;
  const std::uint32_t mask = table_size - 1u;
  std::vector<std::int64_t> table(table_size, -1);

  std::vector<std::uint8_t> out;
  out.reserve(n);
  const std::size_t prefix = std::min<std::size_t>(ch.ctx_len, n);
  if (ch.literals.size() < prefix) {
    throw std::invalid_argument("truncated VL-LZP literals prefix");
  }
  out.insert(out.end(), ch.literals.begin(), ch.literals.begin() + static_cast<std::ptrdiff_t>(prefix));

  std::size_t lit_idx = prefix;
  std::size_t len_idx = 0u;
  std::size_t f_byte_idx = 0u;
  int f_bit_idx = 0;

  while (out.size() < n) {
    const std::size_t i = out.size();
    const std::uint32_t key = (static_cast<std::uint32_t>(out[i - 4u]) << 24) |
                              (static_cast<std::uint32_t>(out[i - 3u]) << 16) |
                              (static_cast<std::uint32_t>(out[i - 2u]) << 8) |
                              static_cast<std::uint32_t>(out[i - 1u]);
    const std::uint32_t h = ((key * 2654435761u) >> (32u - ch.hash_bits)) & mask;
    const std::int64_t prev = table[h];
    table[h] = static_cast<std::int64_t>(i);
    if (prev != -1) {
      if (f_byte_idx >= ch.flags.size()) {
        throw std::invalid_argument("truncated VL-LZP flags channel");
      }
      const int bit = (ch.flags[f_byte_idx] >> f_bit_idx) & 1;
      ++f_bit_idx;
      if (f_bit_idx == 8) {
        f_bit_idx = 0;
        ++f_byte_idx;
      }
      if (bit == 1) {
        if (len_idx >= ch.lengths.size()) {
          throw std::invalid_argument("truncated VL-LZP lengths channel");
        }
        const std::size_t mlen = ch.lengths[len_idx++];
        const auto prev_u = static_cast<std::size_t>(prev);
        for (std::size_t k = 0; k < mlen; ++k) {
          out.push_back(out[prev_u + k]);
        }
      } else {
        if (lit_idx >= ch.literals.size()) {
          throw std::invalid_argument("truncated VL-LZP literals channel");
        }
        out.push_back(ch.literals[lit_idx++]);
      }
    } else {
      if (lit_idx >= ch.literals.size()) {
        throw std::invalid_argument("truncated VL-LZP literals channel");
      }
      out.push_back(ch.literals[lit_idx++]);
    }
  }
  return out;
}

}  // namespace ingine::wave37
