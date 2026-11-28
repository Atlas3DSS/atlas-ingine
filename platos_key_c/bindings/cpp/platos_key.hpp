// Minimal zero-dependency C++17 RAII wrapper over the pure-C11 platos_key.h ABI.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "platos_key.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace atlas {

class PlatosKeyC {
 public:
  PlatosKeyC() = default;
  ~PlatosKeyC() { reset(); }
  PlatosKeyC(const PlatosKeyC&) = delete;
  PlatosKeyC& operator=(const PlatosKeyC&) = delete;
  PlatosKeyC(PlatosKeyC&& o) noexcept : key_(o.key_), info_(o.info_) { o.key_ = nullptr; }
  PlatosKeyC& operator=(PlatosKeyC&& o) noexcept {
    if (this != &o) { reset(); key_ = o.key_; info_ = o.info_; o.key_ = nullptr; }
    return *this;
  }

  static PlatosKeyC load_file(const std::string& path, const std::string& expected_sha256 = {}) {
    pk_load_options_t opts{};
    if (!expected_sha256.empty()) opts.expected_sha256 = expected_sha256.c_str();
    pk_key_t* raw = nullptr;
    pk_error_t err{};
    if (pk_load_file(path.c_str(), &opts, &raw, &err) != PK_OK) {
      throw std::runtime_error(err.message);
    }
    PlatosKeyC out;
    out.key_ = raw;
    if (pk_get_info(raw, &out.info_) != PK_OK) {
      out.reset();
      throw std::runtime_error("pk_get_info failed");
    }
    return out;
  }

  static PlatosKeyC load_memory(const void* data, std::size_t len, const pk_load_options_t* opts = nullptr) {
    pk_key_t* raw = nullptr;
    pk_error_t err{};
    if (pk_load_memory(data, len, opts, &raw, &err) != PK_OK) {
      throw std::runtime_error(err.message);
    }
    PlatosKeyC out;
    out.key_ = raw;
    if (pk_get_info(raw, &out.info_) != PK_OK) {
      out.reset();
      throw std::runtime_error("pk_get_info failed");
    }
    return out;
  }

  void reset() noexcept {
    if (key_) { pk_free(key_); key_ = nullptr; }
  }

  const pk_info_t& info() const noexcept { return info_; }
  std::uint32_t d_in() const noexcept { return info_.d_in; }
  std::uint32_t d_out() const noexcept { return info_.d_out; }
  const pk_key_t* handle() const noexcept { return key_; }

  std::vector<float> project_f32(const std::vector<float>& in_x, std::uint32_t seq_len,
                                 std::uint32_t flags = PK_FLAG_NONE,
                                 std::uint32_t* out_rows = nullptr) const {
    if (!key_) throw std::logic_error("PlatosKeyC handle is closed");
    if (seq_len == 0) throw std::invalid_argument("seq_len must be >= 1");
    const std::size_t expected_in = checked_mul(seq_len, info_.d_in);
    if (in_x.size() != expected_in) {
      throw std::invalid_argument("input vector length mismatch");
    }
    const std::uint32_t rows = pk_output_seq_len(key_, seq_len, flags);
    if (rows == 0) throw std::overflow_error("output sequence length overflow");
    const std::size_t out_elems = checked_mul(rows, info_.d_out);
    (void)checked_mul(out_elems, sizeof(float));
    std::vector<float> out(out_elems);
    std::uint32_t actual = 0;
    pk_error_t err{};
    if (pk_project_f32(key_, in_x.data(), seq_len, flags, out.data(), &actual, &err) != PK_OK) {
      throw std::runtime_error(err.message);
    }
    if (actual != rows) throw std::runtime_error("projected row count mismatch");
    if (out_rows) *out_rows = actual;
    return out;
  }

  std::vector<std::uint8_t> project_taps_to_fp16(const std::vector<float>& taps_l4h, std::uint32_t seq_len,
                                                 std::uint32_t flags = PK_FLAG_NONE,
                                                 std::uint32_t* out_rows = nullptr) const {
    if (!key_) throw std::logic_error("PlatosKeyC handle is closed");
    if (seq_len == 0) throw std::invalid_argument("seq_len must be >= 1");
    const std::size_t expected_in = checked_mul(checked_mul(seq_len, PK_INKLING_NUM_TAPS), PK_INKLING_HIDDEN_SIZE);
    if (taps_l4h.size() != expected_in) {
      throw std::invalid_argument("taps vector length mismatch");
    }
    const std::uint32_t rows = pk_output_seq_len(key_, seq_len, flags);
    if (rows == 0) throw std::overflow_error("output sequence length overflow");
    const std::size_t out_bytes = checked_mul(checked_mul(rows, info_.d_out), 2u);
    std::vector<std::uint8_t> out(out_bytes);
    std::uint32_t actual = 0;
    pk_error_t err{};
    if (pk_project_taps_to_fp16_le(key_, taps_l4h.data(), seq_len, flags, out.data(), &actual, &err) != PK_OK) {
      throw std::runtime_error(err.message);
    }
    if (actual != rows) throw std::runtime_error("projected row count mismatch");
    if (out_rows) *out_rows = actual;
    return out;
  }

 private:
  static std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
      throw std::overflow_error("dimension/byte multiplication overflow");
    }
    return a * b;
  }

  pk_key_t* key_ = nullptr;
  pk_info_t info_{};
};

}  // namespace atlas
