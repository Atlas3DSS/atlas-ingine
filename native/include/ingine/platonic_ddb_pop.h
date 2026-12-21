// Offline C++20 port of Atlas3DSS/platonic-ddb-opcode-pop @ e04fb0269503:
//   - Zero-ULP integer codeword quantization (quantize_to_int_opcodes)
//   - Host-only VLNgramOpcodePopMembrane (1-bit pop + minimal culprit pair, zero target exposure)
//   - FractionalizedSubspaceDDB (Stallman-Sussman 1977 / de Kleer 1986 / Ginsberg 1993, 0 revisits)
//   - M83 SchmittKneePolarityFlipper (hysteresis flip across greedy <-> nogood)
//   - BroadcastDelayBuffer4Lane<T> (strictly causal [t, t + L] prefill playout buffer)
//   - 0-Byte Implicit VL-LZP (Bloom 1996 4-byte Knuth rolling hash -> 3 homogeneous channels)
//
// Zero network/API calls, CUDA-free, zero floats inside the pop/nogood membrane, deterministic.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ingine::wave37 {

// Deterministic 0-ULP integer codeword quantization across x86/ARM CPUs (levels=8 -> [-4..3]).
std::vector<int> quantize_to_int_opcodes(const std::vector<double>& vec, int levels = 8);

struct OpcodePopResult {
  bool popped = false;
  std::optional<std::pair<int, int>> culprit;  // (axis, bad_opcode) on miss, nullopt on pop
};

// Host-only invisible layer holding sealed completion integer op-code syndromes.
// Explorer never sees secret_opcodes; emits only 1-bit pop + minimal culprit pair on miss.
class VLNgramOpcodePopMembrane {
 public:
  explicit VLNgramOpcodePopMembrane(std::vector<int> secret_opcodes);

  OpcodePopResult probe_1bit(const std::vector<int>& candidate);

  [[nodiscard]] std::uint64_t queries() const noexcept { return queries_; }
  [[nodiscard]] std::uint64_t pops() const noexcept { return pops_; }
  [[nodiscard]] std::size_t rank() const noexcept { return secret_.size(); }

 private:
  std::vector<int> secret_;
  std::uint64_t queries_ = 0;
  std::uint64_t pops_ = 0;
};

struct PeelStep {
  int axis = 0;
  int bad_opcode = 0;
  int remaining_count = 0;
};

// Fractionalized Subspace Dependency-Directed Backtracking (DDB) nogood table.
class FractionalizedSubspaceDDB {
 public:
  explicit FractionalizedSubspaceDDB(int rank,
                                     std::vector<int> domain = {-4, -3, -2, -1, 0, 1, 2, 3});

  int record_nogood(int axis, int bad_opcode);
  [[nodiscard]] int next_valid_opcode(int axis) const;
  bool verify_candidate_clean(const std::vector<int>& candidate);
  std::vector<int> dynamic_backjump_step(const std::vector<int>& current,
                                         std::pair<int, int> culprit);

  [[nodiscard]] std::uint64_t revisit_violations() const noexcept { return revisit_violations_; }
  [[nodiscard]] const std::vector<PeelStep>& peel_history() const noexcept { return peel_history_; }
  [[nodiscard]] int rank() const noexcept { return rank_; }

 private:
  int rank_ = 0;
  std::vector<int> domain_;
  std::vector<std::set<int>> nogoods_;
  std::uint64_t revisit_violations_ = 0;
  std::vector<PeelStep> peel_history_;
};

struct PolarityFlipEvent {
  int step = 0;
  std::string reason;  // "1bit_pop_knee", "schmitt_high_knee", or "schmitt_low_knee"
  std::string from;
  std::string to;
};

// M83 Schmitt-trigger polarity flipper across "nogood" <-> "greedy" with hysteresis.
class SchmittKneePolarityFlipper {
 public:
  explicit SchmittKneePolarityFlipper(std::string initial_polarity = "nogood",
                                      double high_thresh = 0.85,
                                      double low_thresh = 0.25);

  const std::string& step(int step_idx, double signal, bool popped_1bit = false);

  [[nodiscard]] const std::string& polarity() const noexcept { return polarity_; }
  [[nodiscard]] const std::vector<PolarityFlipEvent>& flips() const noexcept { return flips_; }

 private:
  std::string polarity_;
  double high_thresh_ = 0.85;
  double low_thresh_ = 0.25;
  std::vector<PolarityFlipEvent> flips_;
};

// Strictly causal 4-lane broadcast playout delay buffer [t, t + L].
// Inspects & repairs frames inside the lookahead window before emission at head t.
template <typename FrameT>
class BroadcastDelayBuffer4Lane {
 public:
  using DetectorFn = std::function<bool(const FrameT&)>;
  using RepairFn = std::function<FrameT(const FrameT&)>;

  explicit BroadcastDelayBuffer4Lane(std::size_t lookahead_frames = 4u,
                                     DetectorFn pop_detector = {},
                                     RepairFn repair_fn = {})
      : lookahead_frames_(lookahead_frames < 1u ? 1u : lookahead_frames),
        pop_detector_(std::move(pop_detector)),
        repair_fn_(std::move(repair_fn)) {}

  std::optional<FrameT> push(FrameT frame) {
    if (pop_detector_ && pop_detector_(frame)) {
      ++pops_caught_before_emit_;
      if (repair_fn_) {
        frame = repair_fn_(frame);
      }
    }
    buf_.push_back(std::move(frame));
    if (buf_.size() > lookahead_frames_) {
      FrameT out = std::move(buf_.front());
      buf_.pop_front();
      ++frames_emitted_;
      return out;
    }
    return std::nullopt;
  }

  std::vector<FrameT> flush() {
    std::vector<FrameT> out;
    out.reserve(buf_.size());
    while (!buf_.empty()) {
      out.push_back(std::move(buf_.front()));
      buf_.pop_front();
      ++frames_emitted_;
    }
    return out;
  }

  [[nodiscard]] std::size_t lookahead_frames() const noexcept { return lookahead_frames_; }
  [[nodiscard]] std::uint64_t pops_caught_before_emit() const noexcept { return pops_caught_before_emit_; }
  [[nodiscard]] std::uint64_t frames_emitted() const noexcept { return frames_emitted_; }

 private:
  std::size_t lookahead_frames_ = 4u;
  DetectorFn pop_detector_;
  RepairFn repair_fn_;
  std::deque<FrameT> buf_;
  std::uint64_t pops_caught_before_emit_ = 0;
  std::uint64_t frames_emitted_ = 0;
};

struct VlLzpChannels {
  std::uint32_t orig_bytes = 0;
  std::uint8_t ctx_len = 4;
  std::uint8_t hash_bits = 20;
  std::uint8_t min_match = 2;
  std::vector<std::uint8_t> flags;
  std::vector<std::uint8_t> lengths;
  std::vector<std::uint8_t> literals;
  std::uint64_t pops_accepted = 0;
  std::uint64_t pops_missed = 0;
  std::uint64_t bytes_matched = 0;
  double coverage_pct = 0.0;
  std::string orig_sha256;
};

// Pure 0-ULP Bloom (1996) 0-byte implicit VL-LZP transform producing 3 homogeneous channels
// matching platonic_ddb_opcode_pop::compress_0byte_vl_lzp() bit-for-bit before entropy coding.
VlLzpChannels compress_0byte_vl_lzp_channels(const std::uint8_t* data, std::size_t size,
                                             std::uint8_t ctx_len = 4,
                                             std::uint8_t hash_bits = 20,
                                             std::uint8_t min_match = 2);

std::vector<std::uint8_t> decompress_0byte_vl_lzp_channels(const VlLzpChannels& ch);

}  // namespace ingine::wave37
