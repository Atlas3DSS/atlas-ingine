#include "ingine/qsa_sidecar.h"

#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace ingine {
namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559005768;

class Sha256Hasher {
 public:
  Sha256Hasher() { reset(); }

  void reset() {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    total_bits_ = 0;
    buf_len_ = 0;
  }

  void update(const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    total_bits_ += static_cast<std::uint64_t>(len) * 8ull;
    while (len > 0) {
      const std::size_t take = std::min<std::size_t>(len, 64 - buf_len_);
      std::memcpy(buf_.data() + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      len -= take;
      if (buf_len_ == 64) {
        compress(buf_.data());
        buf_len_ = 0;
      }
    }
  }

  std::string finalize_hex() {
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0;
      compress(buf_.data());
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0;
    for (int i = 0; i < 8; ++i) {
      buf_[56 + i] = static_cast<std::uint8_t>((total_bits_ >> (56 - 8 * i)) & 0xffu);
    }
    compress(buf_.data());

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t w = state_[i];
      for (int b = 0; b < 4; ++b) {
        const std::uint8_t byte = static_cast<std::uint8_t>((w >> (24 - 8 * b)) & 0xffu);
        out[static_cast<std::size_t>(i * 8 + b * 2)] = kHex[(byte >> 4) & 0xfu];
        out[static_cast<std::size_t>(i * 8 + b * 2 + 1)] = kHex[byte & 0xfu];
      }
    }
    return out;
  }

 private:
  static inline std::uint32_t rotr(std::uint32_t x, std::uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
  }

  void compress(const std::uint8_t* block) {
    static constexpr std::array<std::uint32_t, 64> kK = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    std::array<std::uint32_t, 64> w{};
    for (int i = 0; i < 16; ++i) {
      w[static_cast<std::size_t>(i)] =
          (static_cast<std::uint32_t>(block[4 * i + 0]) << 24) |
          (static_cast<std::uint32_t>(block[4 * i + 1]) << 16) |
          (static_cast<std::uint32_t>(block[4 * i + 2]) << 8) |
          static_cast<std::uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[static_cast<std::size_t>(i - 15)], 7) ^
                               rotr(w[static_cast<std::size_t>(i - 15)], 18) ^
                               (w[static_cast<std::size_t>(i - 15)] >> 3);
      const std::uint32_t s1 = rotr(w[static_cast<std::size_t>(i - 2)], 17) ^
                               rotr(w[static_cast<std::size_t>(i - 2)], 19) ^
                               (w[static_cast<std::size_t>(i - 2)] >> 10);
      w[static_cast<std::size_t>(i)] =
          w[static_cast<std::size_t>(i - 16)] + s0 + w[static_cast<std::size_t>(i - 7)] + s1;
    }
    auto [a, b, c, d, e, f, g, h] = state_;
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = h + s1 + ch + kK[static_cast<std::size_t>(i)] + w[static_cast<std::size_t>(i)];
      const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = s0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_{};
  std::array<std::uint8_t, 64> buf_{};
  std::uint64_t total_bits_ = 0;
  std::size_t buf_len_ = 0;
};

enum class QsaTensorSlot : std::uint8_t {
  QProj = 0,
  KProj = 1,
  QNorm = 2,
  KNorm = 3,
  KBlockNorm = 4,
  FusedQKProj = 5,
  KLayerNorm = 6,
};

std::optional<QsaTensorSlot> parse_slot_name(std::string_view suffix) {
  if (suffix == "q_proj.weight" || suffix == "q_proj") return QsaTensorSlot::QProj;
  if (suffix == "k_proj.weight" || suffix == "k_proj") return QsaTensorSlot::KProj;
  if (suffix == "index_qk_proj.weight" || suffix == "index_qk_proj") return QsaTensorSlot::FusedQKProj;
  if (suffix == "q_norm" || suffix == "q_norm.weight" || suffix == "q_layernorm" || suffix == "q_layernorm.weight") {
    return QsaTensorSlot::QNorm;
  }
  if (suffix == "k_norm" || suffix == "k_norm.weight") return QsaTensorSlot::KNorm;
  if (suffix == "k_block_norm" || suffix == "k_block_norm.weight") return QsaTensorSlot::KBlockNorm;
  if (suffix == "k_layernorm" || suffix == "k_layernorm.weight") return QsaTensorSlot::KLayerNorm;
  return std::nullopt;
}

bool is_native_qwen4_variant(std::string_view variant) noexcept {
  return variant == "qwen4_native_vlm_indexer" || variant == "qwen4_native_causallm_indexer" ||
         variant == "qwen4_native_prefixless_indexer";
}

bool parse_nonneg_int(std::string_view s, int& out) {
  if (s.empty()) return false;
  std::int64_t v = 0;
  for (char ch : s) {
    if (ch < '0' || ch > '9') return false;
    v = v * 10 + (ch - '0');
    if (v > std::numeric_limits<int>::max()) return false;
  }
  out = static_cast<int>(v);
  return true;
}

struct ParsedTensorName {
  int layer_index = -1;
  QsaTensorSlot slot = QsaTensorSlot::QProj;
  std::string variant;
};

std::optional<ParsedTensorName> parse_qsa_tensor_name(
    std::string_view name, const std::vector<std::pair<std::string, int>>& custom_prefix_map) {
  // 1. Optional explicit __metadata__["qsa_layer_map"] prefixes take precedence for unseen architectures.
  for (const auto& [prefix, layer_idx] : custom_prefix_map) {
    if (name.size() > prefix.size() && name.compare(0, prefix.size(), prefix) == 0) {
      std::string_view rem = name.substr(prefix.size());
      if (!rem.empty() && rem.front() == '.') rem.remove_prefix(1);
      if (const auto slot = parse_slot_name(rem); slot.has_value()) {
        return ParsedTensorName{layer_idx, *slot, "custom_layer_map"};
      }
    }
  }

  // 2. Built-in model-agnostic naming conventions:
  //    (a) model.language_model.layers.{L}.self_attn._qsa_indexer.<slot>  (VLM / Qwen3.8-27B / Qwen3.5-4B)
  //    (b) model.layers.{L}.self_attn._qsa_indexer.<slot>                 (CausalLM / Qwen4-Dense)
  //    (c) layers.{L}.self_attn._qsa_indexer.<slot>                       (prefixless CausalLM)
  //    (d) model.language_model.layers.{L}.self_attn.indexer.<slot>       (native Qwen4-35B-A3B VLM)
  //    (e) model.layers.{L}.self_attn.indexer.<slot>                      (native Qwen4 CausalLM)
  //    (f) layers.{L}.self_attn.indexer.<slot>                            (native Qwen4 prefixless)
  //    (g) layers.{L}.qsa.<slot>                                          (compact sidecar)
  //    (h) qsa.layers.{L}.<slot>                                          (compact sidecar alt)
  struct Pattern {
    std::string_view prefix;
    std::string_view mid;
    const char* variant;
  };
  static constexpr std::array<Pattern, 8> kPatterns = {{
      {"model.language_model.layers.", ".self_attn._qsa_indexer.", "vlm_qsa_indexer"},
      {"model.layers.", ".self_attn._qsa_indexer.", "causallm_qsa_indexer"},
      {"layers.", ".self_attn._qsa_indexer.", "prefixless_qsa_indexer"},
      {"model.language_model.layers.", ".self_attn.indexer.", "qwen4_native_vlm_indexer"},
      {"model.layers.", ".self_attn.indexer.", "qwen4_native_causallm_indexer"},
      {"layers.", ".self_attn.indexer.", "qwen4_native_prefixless_indexer"},
      {"layers.", ".qsa.", "compact_qsa"},
      {"qsa.layers.", ".", "compact_qsa"},
  }};

  for (const auto& pat : kPatterns) {
    if (name.size() <= pat.prefix.size() || name.compare(0, pat.prefix.size(), pat.prefix) != 0) continue;
    const std::size_t after_prefix = pat.prefix.size();
    const std::size_t mid_pos = name.find(pat.mid, after_prefix);
    if (mid_pos == std::string_view::npos) continue;
    int layer_idx = -1;
    if (!parse_nonneg_int(name.substr(after_prefix, mid_pos - after_prefix), layer_idx)) continue;
    const std::string_view suffix = name.substr(mid_pos + pat.mid.size());
    if (const auto slot = parse_slot_name(suffix); slot.has_value()) {
      return ParsedTensorName{layer_idx, *slot, pat.variant};
    }
  }
  return std::nullopt;
}

std::string trim_ascii(std::string_view s) {
  std::size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  std::size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

bool parse_bool_meta(const std::string& val, const char* key) {
  std::string low = trim_ascii(val);
  std::transform(low.begin(), low.end(), low.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (low == "1" || low == "true" || low == "yes") return true;
  if (low == "0" || low == "false" || low == "no") return false;
  throw std::invalid_argument(std::string("qsa_sidecar invalid boolean metadata '") + key + "': '" + val + "'");
}

int parse_int_meta(const std::string& val, const char* key) {
  const std::string t = trim_ascii(val);
  if (t.empty()) {
    throw std::invalid_argument(std::string("qsa_sidecar empty integer metadata '") + key + "'");
  }
  char* end = nullptr;
  const long v = std::strtol(t.c_str(), &end, 10);
  if (end != t.c_str() + t.size() || v < 0 || v > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(std::string("qsa_sidecar invalid integer metadata '") + key + "': '" + val + "'");
  }
  return static_cast<int>(v);
}

float parse_float_meta(const std::string& val, const char* key) {
  const std::string t = trim_ascii(val);
  if (t.empty()) {
    throw std::invalid_argument(std::string("qsa_sidecar empty float metadata '") + key + "'");
  }
  char* end = nullptr;
  const double v = std::strtod(t.c_str(), &end);
  if (end != t.c_str() + t.size() || !std::isfinite(v)) {
    throw std::invalid_argument(std::string("qsa_sidecar invalid float metadata '") + key + "': '" + val + "'");
  }
  return static_cast<float>(v);
}

std::vector<float> read_f32_tensor_checked(const SafetensorsFile& file, const SafetensorsTensor& t,
                                           bool allow_bf16 = false) {
  const std::int64_t n = t.numel();
  if (n <= 0) {
    throw std::invalid_argument("qsa_sidecar tensor '" + t.name + "' has non-positive element count");
  }
  std::vector<float> out(static_cast<std::size_t>(n));
  if (t.dtype == "F32") {
    if (static_cast<std::uint64_t>(n) * sizeof(float) != t.bytes) {
      throw std::invalid_argument("qsa_sidecar tensor '" + t.name + "' byte size mismatch");
    }
    file.read(t, out.data());
  } else if (allow_bf16 && t.dtype == "BF16") {
    if (static_cast<std::uint64_t>(n) * sizeof(std::uint16_t) != t.bytes) {
      throw std::invalid_argument("qsa_sidecar tensor '" + t.name + "' BF16 byte size mismatch");
    }
    std::vector<std::uint16_t> raw(static_cast<std::size_t>(n));
    file.read(t, raw.data());
    for (std::size_t i = 0; i < raw.size(); ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(raw[i]) << 16;
      std::memcpy(&out[i], &bits, sizeof(float));
    }
  } else {
    throw std::invalid_argument("qsa_sidecar tensor '" + t.name + "' must be FP32 (F32)" +
                                (allow_bf16 ? " or BF16" : "") + ", got '" + t.dtype + "'");
  }
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (!std::isfinite(out[i])) {
      throw std::invalid_argument("qsa_sidecar tensor '" + t.name + "' contains non-finite value at index " +
                                  std::to_string(i));
    }
  }
  return out;
}

void rms_norm_cpu(float* x, int dim, const float* w, float eps, bool zero_centered) noexcept {
  double ss = 0.0;
  for (int d = 0; d < dim; ++d) {
    const double v = static_cast<double>(x[d]);
    ss += v * v;
  }
  const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
  for (int d = 0; d < dim; ++d) {
    const float scale = zero_centered ? (1.0f + w[d]) : w[d];
    x[d] = (x[d] * inv) * scale;
  }
}

void apply_partial_rope_neox_cpu(float* x, int rope_dim, std::int64_t pos, float rope_theta) noexcept {
  const int half = rope_dim >> 1;
  if (half <= 0) return;
  for (int j = 0; j < half; ++j) {
    const double exp_arg = -2.0 * static_cast<double>(j) / static_cast<double>(rope_dim);
    const double inv_freq = std::pow(static_cast<double>(rope_theta), exp_arg);
    const double angle = std::fmod(static_cast<double>(pos) * inv_freq, kTwoPi);
    const float c = static_cast<float>(std::cos(angle));
    const float s = static_cast<float>(std::sin(angle));
    const float x0 = x[j];
    const float x1 = x[j + half];
    x[j] = x0 * c - x1 * s;
    x[j + half] = x1 * c + x0 * s;
  }
}

std::string compute_ledger_entry_root(const QsaWidenLedgerEntry& e) {
  std::ostringstream ss;
  ss << e.parent_root << "|" << e.attempt_index << "|" << e.budget_tokens << "|"
     << (e.verifier_passed ? "1" : "0") << "|" << e.output_sha256 << "|" << e.reason;
  const std::string payload = ss.str();
  return qsa_sha256_hex(payload.data(), payload.size());
}

}  // namespace

std::string qsa_sha256_hex(const void* data, std::size_t len) {
  Sha256Hasher h;
  if (data != nullptr && len > 0) h.update(data, len);
  return h.finalize_hex();
}

std::string qsa_sha256_file_hex(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("qsa_sidecar cannot open file for SHA-256: " + path.string());
  }
  Sha256Hasher h;
  std::array<char, 65536> buf{};
  while (in) {
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) h.update(buf.data(), static_cast<std::size_t>(got));
  }
  return h.finalize_hex();
}

void QsaLayerWeights::project_q_cpu(const float* hidden_row, std::int64_t pos, float rope_theta,
                                    float* q_rot_out) const {
  const int q_total = num_heads * head_dim;
  for (int row = 0; row < q_total; ++row) {
    const float* w_row = q_proj.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden_size);
    double acc = 0.0;
    for (int k = 0; k < hidden_size; ++k) {
      acc += static_cast<double>(w_row[k]) * static_cast<double>(hidden_row[k]);
    }
    q_rot_out[row] = static_cast<float>(acc);
  }
  for (int h = 0; h < num_heads; ++h) {
    float* qh = q_rot_out + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
    rms_norm_cpu(qh, head_dim, q_norm.data(), norm_eps, zero_centered_norm);
    apply_partial_rope_neox_cpu(qh, rope_dim, pos, rope_theta);
  }
}

void QsaLayerWeights::project_k_cpu(const float* hidden_row, float* k_normed_out) const {
  for (int d = 0; d < head_dim; ++d) {
    const float* w_row = k_proj.data() + static_cast<std::size_t>(d) * static_cast<std::size_t>(hidden_size);
    double acc = 0.0;
    for (int k = 0; k < hidden_size; ++k) {
      acc += static_cast<double>(w_row[k]) * static_cast<double>(hidden_row[k]);
    }
    k_normed_out[d] = static_cast<float>(acc);
  }
  if (!skip_pre_pool_k_norm) {
    rms_norm_cpu(k_normed_out, head_dim, k_norm.data(), norm_eps, zero_centered_norm);
  }
}

void QsaLayerWeights::pool_k_block_cpu(const float* k_normed_block, int eff_block_size, std::int64_t block_start_pos,
                                       float rope_theta, float* k_block_rot_out) const {
  const float inv_r = 1.0f / static_cast<float>(eff_block_size);
  for (int d = 0; d < head_dim; ++d) {
    float sum = 0.0f;
    for (int o = 0; o < eff_block_size; ++o) {
      sum += k_normed_block[static_cast<std::size_t>(o) * static_cast<std::size_t>(head_dim) +
                            static_cast<std::size_t>(d)];
    }
    k_block_rot_out[d] = sum * inv_r;
  }
  rms_norm_cpu(k_block_rot_out, head_dim, k_block_norm.data(), norm_eps, zero_centered_norm);
  apply_partial_rope_neox_cpu(k_block_rot_out, rope_dim, block_start_pos, rope_theta);
}

void QsaLayerWeights::score_blocks_cpu(const float* q_rot, const float* k_blocks_rot, int n_complete_blocks,
                                       float* scores_out) const {
  for (int b = 0; b < n_complete_blocks; ++b) {
    const float* kb = k_blocks_rot + static_cast<std::size_t>(b) * static_cast<std::size_t>(head_dim);
    float s = 0.0f;
    for (int h = 0; h < num_heads; ++h) {
      const float* qh = q_rot + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) {
        dot += qh[d] * kb[d];
      }
      if (dot > 0.0f) s += dot;
    }
    scores_out[b] = s * logit_scale;
  }
}

std::shared_ptr<const QsaSidecar> QsaSidecar::load(const std::filesystem::path& safetensors_path,
                                                   int expected_hidden_size) {
  if (safetensors_path.empty()) {
    throw std::invalid_argument("qsa_sidecar path must be non-empty");
  }
  if (!std::filesystem::exists(safetensors_path)) {
    throw std::runtime_error("qsa_sidecar file not found: " + safetensors_path.string());
  }

  SafetensorsFile file(safetensors_path);
  const std::string file_sha = qsa_sha256_file_hex(safetensors_path);
  const auto& raw_meta = file.metadata();

  // Optional custom layer map in __metadata__["qsa_layer_map"] (JSON object: {"prefix": layer_int} or {"layer_int": "prefix"}).
  std::vector<std::pair<std::string, int>> custom_prefix_map;
  if (auto it = raw_meta.find("qsa_layer_map"); it != raw_meta.end() && !it->second.empty()) {
    nlohmann::json lm;
    try {
      lm = nlohmann::json::parse(it->second);
    } catch (const nlohmann::json::exception& e) {
      throw std::invalid_argument(std::string("qsa_sidecar invalid __metadata__.qsa_layer_map JSON: ") + e.what());
    }
    if (!lm.is_object()) {
      throw std::invalid_argument("qsa_sidecar __metadata__.qsa_layer_map must be a JSON object");
    }
    for (auto mit = lm.begin(); mit != lm.end(); ++mit) {
      int l_idx = -1;
      if (mit.value().is_number_integer()) {
        l_idx = mit.value().get<int>();
        if (l_idx < 0 || mit.key().empty()) {
          throw std::invalid_argument("qsa_sidecar invalid custom qsa_layer_map entry");
        }
        custom_prefix_map.emplace_back(mit.key(), l_idx);
      } else if (mit.value().is_string() && parse_nonneg_int(mit.key(), l_idx)) {
        const std::string pref = mit.value().get<std::string>();
        if (pref.empty()) {
          throw std::invalid_argument("qsa_sidecar empty prefix in qsa_layer_map");
        }
        custom_prefix_map.emplace_back(pref, l_idx);
      } else {
        throw std::invalid_argument("qsa_sidecar unsupported qsa_layer_map entry for key '" + mit.key() + "'");
      }
    }
    std::sort(custom_prefix_map.begin(), custom_prefix_map.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  }

  if (file.tensors().empty()) {
    throw std::invalid_argument("qsa_sidecar safetensors contains no tensors: " + safetensors_path.string());
  }

  struct RawLayerRefs {
    const SafetensorsFile* q_proj_file = nullptr;
    const SafetensorsTensor* q_proj = nullptr;
    const SafetensorsFile* k_proj_file = nullptr;
    const SafetensorsTensor* k_proj = nullptr;
    const SafetensorsFile* fused_qk_proj_file = nullptr;
    const SafetensorsTensor* fused_qk_proj = nullptr;
    const SafetensorsFile* q_norm_file = nullptr;
    const SafetensorsTensor* q_norm = nullptr;
    const SafetensorsFile* k_norm_file = nullptr;
    const SafetensorsTensor* k_norm = nullptr;
    const SafetensorsFile* k_block_norm_file = nullptr;
    const SafetensorsTensor* k_block_norm = nullptr;
    const SafetensorsFile* k_layernorm_file = nullptr;
    const SafetensorsTensor* k_layernorm = nullptr;
  };
  std::map<int, RawLayerRefs> grouped;
  std::string detected_variant;
  bool any_native_qwen4 = false;

  for (const SafetensorsTensor& t : file.tensors()) {
    const auto parsed = parse_qsa_tensor_name(t.name, custom_prefix_map);
    if (!parsed.has_value()) {
      throw std::invalid_argument("qsa_sidecar unrecognized tensor name '" + t.name +
                                  "' (expected *_qsa_indexer.*, *.self_attn.indexer.*, layers.{L}.qsa.*, or __metadata__.qsa_layer_map)");
    }
    if (is_native_qwen4_variant(parsed->variant)) any_native_qwen4 = true;
    if (detected_variant.empty()) {
      detected_variant = parsed->variant;
    } else if (detected_variant != parsed->variant) {
      detected_variant = "mixed";
    }
    auto& ref = grouped[parsed->layer_index];
    const SafetensorsTensor** dst = nullptr;
    const SafetensorsFile** dst_f = nullptr;
    switch (parsed->slot) {
      case QsaTensorSlot::QProj: dst = &ref.q_proj; dst_f = &ref.q_proj_file; break;
      case QsaTensorSlot::KProj: dst = &ref.k_proj; dst_f = &ref.k_proj_file; break;
      case QsaTensorSlot::FusedQKProj: dst = &ref.fused_qk_proj; dst_f = &ref.fused_qk_proj_file; break;
      case QsaTensorSlot::QNorm: dst = &ref.q_norm; dst_f = &ref.q_norm_file; break;
      case QsaTensorSlot::KNorm: dst = &ref.k_norm; dst_f = &ref.k_norm_file; break;
      case QsaTensorSlot::KBlockNorm: dst = &ref.k_block_norm; dst_f = &ref.k_block_norm_file; break;
      case QsaTensorSlot::KLayerNorm: dst = &ref.k_layernorm; dst_f = &ref.k_layernorm_file; break;
    }
    if (*dst != nullptr) {
      throw std::invalid_argument("qsa_sidecar duplicate tensor for layer " + std::to_string(parsed->layer_index) +
                                  ": '" + t.name + "' conflicts with '" + (*dst)->name + "'");
    }
    *dst = &t;
    *dst_f = &file;
  }

  if (grouped.empty()) {
    throw std::invalid_argument("qsa_sidecar found zero QSA layers in " + safetensors_path.string());
  }

  // Parse optional metadata hyperparameters (defaults match higa2515 QSA v2, or native Qwen4 when fused/k_layernorm).
  int meta_block_size = kQsaDefaultBlockSize;
  int meta_rope_dim = -1;
  float meta_norm_eps = 1e-6f;
  bool meta_zero_centered = true;
  float meta_logit_scale = 0.0f;
  std::optional<bool> meta_skip_pre_pool_k_norm;
  std::optional<bool> meta_allow_bf16;

  if (auto it = raw_meta.find("qsa_block_size"); it != raw_meta.end()) {
    meta_block_size = parse_int_meta(it->second, "qsa_block_size");
    if (meta_block_size <= 0) {
      throw std::invalid_argument("qsa_sidecar qsa_block_size must be > 0");
    }
  }
  if (auto it = raw_meta.find("qsa_rope_dim"); it != raw_meta.end()) {
    meta_rope_dim = parse_int_meta(it->second, "qsa_rope_dim");
  }
  if (auto it = raw_meta.find("qsa_norm_eps"); it != raw_meta.end()) {
    meta_norm_eps = parse_float_meta(it->second, "qsa_norm_eps");
    if (!(meta_norm_eps > 0.0f && meta_norm_eps < 1.0f)) {
      throw std::invalid_argument("qsa_sidecar qsa_norm_eps out of (0, 1) range");
    }
  }
  if (auto it = raw_meta.find("qsa_zero_centered_norm"); it != raw_meta.end()) {
    meta_zero_centered = parse_bool_meta(it->second, "qsa_zero_centered_norm");
  }
  if (auto it = raw_meta.find("qsa_skip_pre_pool_k_norm"); it != raw_meta.end()) {
    meta_skip_pre_pool_k_norm = parse_bool_meta(it->second, "qsa_skip_pre_pool_k_norm");
  }
  if (auto it = raw_meta.find("qsa_allow_bf16"); it != raw_meta.end()) {
    meta_allow_bf16 = parse_bool_meta(it->second, "qsa_allow_bf16");
  }
  if (auto it = raw_meta.find("qsa_logit_scale"); it != raw_meta.end()) {
    meta_logit_scale = parse_float_meta(it->second, "qsa_logit_scale");
    if (!(meta_logit_scale > 0.0f)) {
      throw std::invalid_argument("qsa_sidecar qsa_logit_scale must be > 0");
    }
  }

  auto sidecar = std::shared_ptr<QsaSidecar>(new QsaSidecar());
  sidecar->source_path_ = safetensors_path;
  sidecar->meta_.file_sha256 = file_sha;
  sidecar->meta_.schema_variant = detected_variant;
  sidecar->meta_.raw_metadata = raw_meta;
  if (auto it = raw_meta.find("qsa_architecture"); it != raw_meta.end()) sidecar->meta_.architecture = it->second;
  if (auto it = raw_meta.find("qsa_schema_version"); it != raw_meta.end()) sidecar->meta_.schema_version = it->second;

  int common_hidden = 0;
  int common_heads = 0;
  int common_head_dim = 0;
  bool common_skip_pre_pool = false;
  bool skip_set = false;
  std::uint64_t total_params = 0;
  std::uint64_t total_bytes = 0;

  sidecar->layers_.reserve(grouped.size());
  for (const auto& [layer_idx, ref] : grouped) {
    const bool has_fused = (ref.fused_qk_proj != nullptr);
    const bool has_split = (ref.q_proj != nullptr || ref.k_proj != nullptr);
    if (has_fused && has_split) {
      throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                  " mixes fused index_qk_proj with split q_proj/k_proj");
    }
    if (ref.k_layernorm != nullptr && (ref.k_norm != nullptr || ref.k_block_norm != nullptr)) {
      throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                  " mixes k_layernorm with k_norm/k_block_norm");
    }
    const bool layer_is_native = any_native_qwen4 || has_fused || (ref.k_layernorm != nullptr);
    const bool allow_bf16 = meta_allow_bf16.value_or(layer_is_native);
    const bool layer_skip_pre_pool = meta_skip_pre_pool_k_norm.value_or(has_fused || (ref.k_layernorm != nullptr));

    if (!ref.q_norm || ref.q_norm->shape.size() != 1 || ref.q_norm->shape[0] <= 0) {
      throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                  " missing valid rank-1 q_norm / q_layernorm");
    }
    if (ref.k_layernorm == nullptr && ref.k_norm == nullptr && !(layer_skip_pre_pool && ref.k_block_norm != nullptr)) {
      throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                  " missing required key norm (k_norm, k_block_norm, or k_layernorm)");
    }

    std::int64_t hd = 0;
    std::int64_t hs = 0;
    std::int64_t nh = 0;
    if (has_fused) {
      if (ref.fused_qk_proj->shape.size() != 2) {
        throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                    " index_qk_proj must be a rank-2 matrix");
      }
      hd = ref.q_norm->shape[0];
      const std::int64_t qk_out = ref.fused_qk_proj->shape[0];
      hs = ref.fused_qk_proj->shape[1];
      if (hd <= 0 || hs <= 0 || qk_out <= hd || (qk_out % hd) != 0) {
        throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                    " incompatible index_qk_proj shape against head_dim=" + std::to_string(hd));
      }
      nh = (qk_out / hd) - 1;  // (H_idx + 1) * D_idx -> H_idx query heads + 1 shared key head
      if (nh <= 0) {
        throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                    " index_qk_proj must have at least 1 query head and 1 key head");
      }
    } else {
      if (!ref.q_proj || !ref.k_proj) {
        throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                    " missing required tensor (requires q_proj.weight and k_proj.weight or index_qk_proj.weight)");
      }
      if (ref.q_proj->shape.size() != 2 || ref.k_proj->shape.size() != 2) {
        throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                    " q_proj and k_proj must be rank-2 matrices");
      }
      hd = ref.k_proj->shape[0];
      hs = ref.k_proj->shape[1];
      const std::int64_t q_out = ref.q_proj->shape[0];
      const std::int64_t q_in = ref.q_proj->shape[1];
      if (hd <= 0 || hs <= 0 || q_out <= 0 || q_in != hs || (q_out % hd) != 0) {
        throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                    " incompatible q_proj/k_proj shapes");
      }
      nh = q_out / hd;
    }

    if (ref.q_norm->shape[0] != hd) {
      throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                  " q_norm/q_layernorm shape must equal head_dim=" + std::to_string(hd));
    }
    if (ref.k_norm && (ref.k_norm->shape.size() != 1 || ref.k_norm->shape[0] != hd)) {
      throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                  " k_norm shape must equal [head_dim]");
    }
    if (ref.k_block_norm && (ref.k_block_norm->shape.size() != 1 || ref.k_block_norm->shape[0] != hd)) {
      throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                  " k_block_norm shape must equal [head_dim]");
    }
    if (ref.k_layernorm && (ref.k_layernorm->shape.size() != 1 || ref.k_layernorm->shape[0] != hd)) {
      throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                  " k_layernorm shape must equal [head_dim]");
    }
    if (common_hidden == 0) {
      common_hidden = static_cast<int>(hs);
      common_heads = static_cast<int>(nh);
      common_head_dim = static_cast<int>(hd);
    } else if (common_hidden != static_cast<int>(hs) || common_heads != static_cast<int>(nh) ||
               common_head_dim != static_cast<int>(hd)) {
      throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                  " shape mismatch across layers");
    }
    if (!skip_set) {
      common_skip_pre_pool = layer_skip_pre_pool;
      skip_set = true;
    } else if (common_skip_pre_pool != layer_skip_pre_pool) {
      throw std::invalid_argument("qsa_sidecar layer " + std::to_string(layer_idx) +
                                  " skip_pre_pool_k_norm mismatch across layers");
    }

    const int eff_rope_dim = (meta_rope_dim >= 0) ? meta_rope_dim : std::min(64, common_head_dim);
    if (eff_rope_dim < 0 || eff_rope_dim > common_head_dim || (eff_rope_dim % 2) != 0) {
      throw std::invalid_argument("qsa_sidecar rope_dim must be even and in [0, head_dim]");
    }
    const float eff_logit_scale =
        (meta_logit_scale > 0.0f) ? meta_logit_scale : (1.0f / std::sqrt(static_cast<float>(common_head_dim)));

    QsaLayerWeights lw;
    lw.layer_index = layer_idx;
    lw.hidden_size = common_hidden;
    lw.num_heads = common_heads;
    lw.head_dim = common_head_dim;
    lw.rope_dim = eff_rope_dim;
    lw.block_size = meta_block_size;
    lw.norm_eps = meta_norm_eps;
    lw.zero_centered_norm = meta_zero_centered;
    lw.skip_pre_pool_k_norm = layer_skip_pre_pool;
    lw.logit_scale = eff_logit_scale;

    if (has_fused) {
      std::vector<float> fused = read_f32_tensor_checked(*ref.fused_qk_proj_file, *ref.fused_qk_proj, allow_bf16);
      const std::size_t q_elems = static_cast<std::size_t>(nh) * static_cast<std::size_t>(hd) *
                                  static_cast<std::size_t>(hs);
      lw.q_proj.assign(fused.begin(), fused.begin() + static_cast<std::ptrdiff_t>(q_elems));
      lw.k_proj.assign(fused.begin() + static_cast<std::ptrdiff_t>(q_elems), fused.end());
    } else {
      lw.q_proj = read_f32_tensor_checked(*ref.q_proj_file, *ref.q_proj, allow_bf16);
      lw.k_proj = read_f32_tensor_checked(*ref.k_proj_file, *ref.k_proj, allow_bf16);
    }
    lw.q_norm = read_f32_tensor_checked(*ref.q_norm_file, *ref.q_norm, allow_bf16);

    const float neutral_norm = meta_zero_centered ? 0.0f : 1.0f;
    if (ref.k_layernorm) {
      // Native Qwen4 single post-pool k_layernorm: maps directly to k_block_norm (k_norm unused/neutral).
      lw.k_block_norm = read_f32_tensor_checked(*ref.k_layernorm_file, *ref.k_layernorm, allow_bf16);
      lw.has_k_block_norm = true;
      lw.k_norm.assign(static_cast<std::size_t>(common_head_dim), neutral_norm);
    } else if (layer_skip_pre_pool && !ref.k_block_norm && ref.k_norm) {
      // Explicit skip_pre_pool_k_norm=true with single k_norm tensor: promote it to post-pool k_block_norm.
      lw.k_block_norm = read_f32_tensor_checked(*ref.k_norm_file, *ref.k_norm, allow_bf16);
      lw.has_k_block_norm = true;
      lw.k_norm.assign(static_cast<std::size_t>(common_head_dim), neutral_norm);
    } else {
      if (ref.k_norm) {
        lw.k_norm = read_f32_tensor_checked(*ref.k_norm_file, *ref.k_norm, allow_bf16);
      } else {
        lw.k_norm.assign(static_cast<std::size_t>(common_head_dim), neutral_norm);
      }
      if (ref.k_block_norm) {
        lw.k_block_norm = read_f32_tensor_checked(*ref.k_block_norm_file, *ref.k_block_norm, allow_bf16);
        lw.has_k_block_norm = true;
      } else {
        lw.k_block_norm.assign(static_cast<std::size_t>(common_head_dim), neutral_norm);
        lw.has_k_block_norm = false;
      }
    }

    const std::uint64_t layer_params =
        static_cast<std::uint64_t>(lw.q_proj.size() + lw.k_proj.size() + lw.q_norm.size() +
                                   (ref.k_norm ? lw.k_norm.size() : 0u) +
                                   (lw.has_k_block_norm ? lw.k_block_norm.size() : 0u));
    total_params += layer_params;
    total_bytes += layer_params * sizeof(float);

    const int slot = static_cast<int>(sidecar->layers_.size());
    sidecar->layer_to_slot_[layer_idx] = slot;
    sidecar->meta_.layer_indices.push_back(layer_idx);
    sidecar->layers_.push_back(std::move(lw));
  }

  if (expected_hidden_size > 0 && common_hidden != expected_hidden_size) {
    throw std::invalid_argument("qsa_sidecar hidden_size mismatch: sidecar has " + std::to_string(common_hidden) +
                                ", expected " + std::to_string(expected_hidden_size));
  }

  sidecar->meta_.hidden_size = common_hidden;
  sidecar->meta_.num_heads = common_heads;
  sidecar->meta_.head_dim = common_head_dim;
  sidecar->meta_.rope_dim = sidecar->layers_.front().rope_dim;
  sidecar->meta_.block_size = meta_block_size;
  sidecar->meta_.norm_eps = meta_norm_eps;
  sidecar->meta_.zero_centered_norm = meta_zero_centered;
  sidecar->meta_.skip_pre_pool_k_norm = common_skip_pre_pool;
  sidecar->meta_.logit_scale = sidecar->layers_.front().logit_scale;
  sidecar->meta_.total_params = total_params;
  sidecar->meta_.total_bytes = total_bytes;

  return sidecar;
}

std::shared_ptr<const QsaSidecar> QsaSidecar::load_from_checkpoint_dir(const std::filesystem::path& checkpoint_dir,
                                                                       int expected_hidden_size) {
  if (checkpoint_dir.empty() || !std::filesystem::is_directory(checkpoint_dir)) {
    throw std::invalid_argument("qsa_sidecar checkpoint_dir is not a directory: " + checkpoint_dir.string());
  }

  int cfg_block_size = kQsaDefaultBlockSize;
  int cfg_rope_dim = -1;
  float cfg_norm_eps = 1e-6f;
  std::string cfg_arch = "qwen4_moe";
  const auto cfg_path = checkpoint_dir / "config.json";
  if (std::filesystem::is_regular_file(cfg_path)) {
    std::ifstream in(cfg_path);
    if (!in) throw std::runtime_error("qsa_sidecar cannot open " + cfg_path.string());
    const nlohmann::json cfg_j = nlohmann::json::parse(in);
    const auto& tc = (cfg_j.contains("text_config") && cfg_j["text_config"].is_object()) ? cfg_j["text_config"] : cfg_j;
    cfg_block_size = tc.value("indexer_compress_ratio", kQsaDefaultBlockSize);
    cfg_norm_eps = tc.value("rms_norm_eps", 1e-6f);
    const int base_hd = tc.contains("head_dim") && tc["head_dim"].is_number_integer()
                            ? tc["head_dim"].get<int>()
                            : (tc.contains("indexer_head_dim") && tc["indexer_head_dim"].is_number_integer()
                                   ? tc["indexer_head_dim"].get<int>()
                                   : 0);
    if (base_hd > 0) {
      double prf = tc.value("partial_rotary_factor", 1.0);
      if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        prf = tc["rope_parameters"].value("partial_rotary_factor", prf);
      }
      const int rd = static_cast<int>(std::llround(static_cast<double>(base_hd) * prf));
      if (rd > 0 && (rd % 2) == 0) cfg_rope_dim = rd;
    }
    if (cfg_j.contains("model_type") && cfg_j["model_type"].is_string()) {
      cfg_arch = cfg_j["model_type"].get<std::string>();
    }
  }

  std::vector<std::filesystem::path> shard_paths;
  std::string digest_sha;
  const auto idx_path = checkpoint_dir / "model.safetensors.index.json";
  const auto single_path = checkpoint_dir / "model.safetensors";
  if (std::filesystem::is_regular_file(idx_path)) {
    digest_sha = qsa_sha256_file_hex(idx_path);
    std::ifstream in(idx_path);
    if (!in) throw std::runtime_error("qsa_sidecar cannot open " + idx_path.string());
    const nlohmann::json idx_j = nlohmann::json::parse(in);
    if (!idx_j.is_object() || !idx_j.contains("weight_map") || !idx_j["weight_map"].is_object()) {
      throw std::invalid_argument("qsa_sidecar invalid model.safetensors.index.json in " + checkpoint_dir.string());
    }
    std::set<std::string> needed_shards;
    const std::vector<std::pair<std::string, int>> no_custom;
    for (const auto& [tname, sname_v] : idx_j["weight_map"].items()) {
      if (!sname_v.is_string()) continue;
      if (parse_qsa_tensor_name(tname, no_custom).has_value()) {
        needed_shards.insert(sname_v.get<std::string>());
      }
    }
    for (const std::string& sname : needed_shards) {
      shard_paths.push_back(checkpoint_dir / sname);
    }
  } else if (std::filesystem::is_regular_file(single_path)) {
    digest_sha = qsa_sha256_file_hex(single_path);
    shard_paths.push_back(single_path);
  } else {
    throw std::invalid_argument("qsa_sidecar checkpoint_dir lacks model.safetensors[.index.json]: " +
                                checkpoint_dir.string());
  }

  if (shard_paths.empty()) {
    throw std::invalid_argument("qsa_sidecar found zero QSA indexer shards in " + checkpoint_dir.string());
  }

  std::vector<std::unique_ptr<SafetensorsFile>> open_files;
  open_files.reserve(shard_paths.size());
  struct RawLayerRefs {
    const SafetensorsFile* q_proj_file = nullptr;
    const SafetensorsTensor* q_proj = nullptr;
    const SafetensorsFile* k_proj_file = nullptr;
    const SafetensorsTensor* k_proj = nullptr;
    const SafetensorsFile* fused_qk_proj_file = nullptr;
    const SafetensorsTensor* fused_qk_proj = nullptr;
    const SafetensorsFile* q_norm_file = nullptr;
    const SafetensorsTensor* q_norm = nullptr;
    const SafetensorsFile* k_norm_file = nullptr;
    const SafetensorsTensor* k_norm = nullptr;
    const SafetensorsFile* k_block_norm_file = nullptr;
    const SafetensorsTensor* k_block_norm = nullptr;
    const SafetensorsFile* k_layernorm_file = nullptr;
    const SafetensorsTensor* k_layernorm = nullptr;
  };
  std::map<int, RawLayerRefs> grouped;
  std::string detected_variant;
  const std::vector<std::pair<std::string, int>> no_custom;

  for (const auto& sp : shard_paths) {
    open_files.push_back(std::make_unique<SafetensorsFile>(sp));
    const SafetensorsFile& sf = *open_files.back();
    for (const SafetensorsTensor& t : sf.tensors()) {
      const auto parsed = parse_qsa_tensor_name(t.name, no_custom);
      if (!parsed.has_value()) continue;  // ignore non-indexer tensors in full model checkpoint shards
      if (detected_variant.empty()) {
        detected_variant = parsed->variant;
      } else if (detected_variant != parsed->variant) {
        detected_variant = "mixed";
      }
      auto& ref = grouped[parsed->layer_index];
      const SafetensorsTensor** dst = nullptr;
      const SafetensorsFile** dst_f = nullptr;
      switch (parsed->slot) {
        case QsaTensorSlot::QProj: dst = &ref.q_proj; dst_f = &ref.q_proj_file; break;
        case QsaTensorSlot::KProj: dst = &ref.k_proj; dst_f = &ref.k_proj_file; break;
        case QsaTensorSlot::FusedQKProj: dst = &ref.fused_qk_proj; dst_f = &ref.fused_qk_proj_file; break;
        case QsaTensorSlot::QNorm: dst = &ref.q_norm; dst_f = &ref.q_norm_file; break;
        case QsaTensorSlot::KNorm: dst = &ref.k_norm; dst_f = &ref.k_norm_file; break;
        case QsaTensorSlot::KBlockNorm: dst = &ref.k_block_norm; dst_f = &ref.k_block_norm_file; break;
        case QsaTensorSlot::KLayerNorm: dst = &ref.k_layernorm; dst_f = &ref.k_layernorm_file; break;
      }
      if (*dst != nullptr) {
        throw std::invalid_argument("qsa_sidecar duplicate checkpoint indexer tensor at layer " +
                                    std::to_string(parsed->layer_index) + ": '" + t.name + "'");
      }
      *dst = &t;
      *dst_f = &sf;
    }
  }

  if (grouped.empty()) {
    throw std::invalid_argument("qsa_sidecar found zero QSA indexer layers in " + checkpoint_dir.string());
  }

  auto sidecar = std::shared_ptr<QsaSidecar>(new QsaSidecar());
  sidecar->source_path_ = checkpoint_dir;
  sidecar->meta_.file_sha256 = digest_sha;
  sidecar->meta_.schema_variant = detected_variant;
  sidecar->meta_.architecture = cfg_arch;

  int common_hidden = 0, common_heads = 0, common_head_dim = 0;
  bool common_skip_pre_pool = true;
  std::uint64_t total_params = 0, total_bytes = 0;

  sidecar->layers_.reserve(grouped.size());
  for (const auto& [layer_idx, ref] : grouped) {
    const bool has_fused = (ref.fused_qk_proj != nullptr);
    if (!ref.q_norm || ref.q_norm->shape.size() != 1 || ref.q_norm->shape[0] <= 0) {
      throw std::invalid_argument("qsa_sidecar checkpoint layer " + std::to_string(layer_idx) +
                                  " missing q_layernorm/q_norm");
    }
    const std::int64_t hd = ref.q_norm->shape[0];
    std::int64_t hs = 0, nh = 0;
    if (has_fused) {
      if (ref.fused_qk_proj->shape.size() != 2 || ref.fused_qk_proj->shape[0] <= hd ||
          (ref.fused_qk_proj->shape[0] % hd) != 0) {
        throw std::invalid_argument("qsa_sidecar checkpoint layer " + std::to_string(layer_idx) +
                                    " invalid index_qk_proj shape");
      }
      hs = ref.fused_qk_proj->shape[1];
      nh = (ref.fused_qk_proj->shape[0] / hd) - 1;
    } else {
      if (!ref.q_proj || !ref.k_proj || ref.q_proj->shape.size() != 2 || ref.k_proj->shape.size() != 2 ||
          ref.k_proj->shape[0] != hd || ref.q_proj->shape[1] != ref.k_proj->shape[1] ||
          (ref.q_proj->shape[0] % hd) != 0) {
        throw std::invalid_argument("qsa_sidecar checkpoint layer " + std::to_string(layer_idx) +
                                    " invalid split q_proj/k_proj shapes");
      }
      hs = ref.k_proj->shape[1];
      nh = ref.q_proj->shape[0] / hd;
    }
    if (common_hidden == 0) {
      common_hidden = static_cast<int>(hs);
      common_heads = static_cast<int>(nh);
      common_head_dim = static_cast<int>(hd);
    } else if (common_hidden != static_cast<int>(hs) || common_heads != static_cast<int>(nh) ||
               common_head_dim != static_cast<int>(hd)) {
      throw std::invalid_argument("qsa_sidecar checkpoint layer " + std::to_string(layer_idx) + " shape mismatch");
    }
    const int eff_rope_dim = (cfg_rope_dim >= 0) ? std::min(cfg_rope_dim, common_head_dim)
                                                 : std::min(64, common_head_dim);
    const bool skip_pre = has_fused || (ref.k_layernorm != nullptr);
    common_skip_pre_pool = skip_pre;

    QsaLayerWeights lw;
    lw.layer_index = layer_idx;
    lw.hidden_size = common_hidden;
    lw.num_heads = common_heads;
    lw.head_dim = common_head_dim;
    lw.rope_dim = eff_rope_dim;
    lw.block_size = cfg_block_size;
    lw.norm_eps = cfg_norm_eps;
    lw.zero_centered_norm = true;
    lw.skip_pre_pool_k_norm = skip_pre;
    lw.logit_scale = 1.0f / std::sqrt(static_cast<float>(common_head_dim));

    if (has_fused) {
      std::vector<float> fused = read_f32_tensor_checked(*ref.fused_qk_proj_file, *ref.fused_qk_proj, true);
      const std::size_t q_elems = static_cast<std::size_t>(nh) * static_cast<std::size_t>(hd) *
                                  static_cast<std::size_t>(hs);
      lw.q_proj.assign(fused.begin(), fused.begin() + static_cast<std::ptrdiff_t>(q_elems));
      lw.k_proj.assign(fused.begin() + static_cast<std::ptrdiff_t>(q_elems), fused.end());
    } else {
      lw.q_proj = read_f32_tensor_checked(*ref.q_proj_file, *ref.q_proj, true);
      lw.k_proj = read_f32_tensor_checked(*ref.k_proj_file, *ref.k_proj, true);
    }
    lw.q_norm = read_f32_tensor_checked(*ref.q_norm_file, *ref.q_norm, true);
    if (ref.k_layernorm) {
      lw.k_block_norm = read_f32_tensor_checked(*ref.k_layernorm_file, *ref.k_layernorm, true);
      lw.has_k_block_norm = true;
      lw.k_norm.assign(static_cast<std::size_t>(common_head_dim), 0.0f);
    } else if (ref.k_block_norm) {
      lw.k_block_norm = read_f32_tensor_checked(*ref.k_block_norm_file, *ref.k_block_norm, true);
      lw.has_k_block_norm = true;
      lw.k_norm = ref.k_norm ? read_f32_tensor_checked(*ref.k_norm_file, *ref.k_norm, true)
                             : std::vector<float>(static_cast<std::size_t>(common_head_dim), 0.0f);
    } else if (ref.k_norm) {
      lw.k_block_norm = read_f32_tensor_checked(*ref.k_norm_file, *ref.k_norm, true);
      lw.has_k_block_norm = true;
      lw.k_norm.assign(static_cast<std::size_t>(common_head_dim), 0.0f);
    } else {
      throw std::invalid_argument("qsa_sidecar checkpoint layer " + std::to_string(layer_idx) +
                                  " missing k_layernorm/k_norm");
    }
    const std::uint64_t lp =
        static_cast<std::uint64_t>(lw.q_proj.size() + lw.k_proj.size() + lw.q_norm.size() + lw.k_block_norm.size());
    total_params += lp;
    total_bytes += lp * sizeof(float);
    const int slot = static_cast<int>(sidecar->layers_.size());
    sidecar->layer_to_slot_[layer_idx] = slot;
    sidecar->meta_.layer_indices.push_back(layer_idx);
    sidecar->layers_.push_back(std::move(lw));
  }

  if (expected_hidden_size > 0 && common_hidden != expected_hidden_size) {
    throw std::invalid_argument("qsa_sidecar checkpoint hidden_size mismatch");
  }
  sidecar->meta_.hidden_size = common_hidden;
  sidecar->meta_.num_heads = common_heads;
  sidecar->meta_.head_dim = common_head_dim;
  sidecar->meta_.rope_dim = sidecar->layers_.front().rope_dim;
  sidecar->meta_.block_size = cfg_block_size;
  sidecar->meta_.norm_eps = cfg_norm_eps;
  sidecar->meta_.zero_centered_norm = true;
  sidecar->meta_.skip_pre_pool_k_norm = common_skip_pre_pool;
  sidecar->meta_.logit_scale = sidecar->layers_.front().logit_scale;
  sidecar->meta_.total_params = total_params;
  sidecar->meta_.total_bytes = total_bytes;
  return sidecar;
}

void QsaSidecar::validate_binding(int model_num_layers, int model_hidden_size,
                                  std::span<const int> full_attention_layers) const {
  if (model_num_layers <= 0 || model_hidden_size <= 0) {
    throw std::invalid_argument("qsa_sidecar validate_binding requires positive model_num_layers and hidden_size");
  }
  if (meta_.hidden_size != model_hidden_size) {
    throw std::invalid_argument("qsa_sidecar hidden_size " + std::to_string(meta_.hidden_size) +
                                " does not match model hidden_size " + std::to_string(model_hidden_size));
  }
  for (int l_idx : meta_.layer_indices) {
    if (l_idx < 0 || l_idx >= model_num_layers) {
      throw std::invalid_argument("qsa_sidecar layer index " + std::to_string(l_idx) +
                                  " out of range for model with " + std::to_string(model_num_layers) + " layers");
    }
  }
  for (int fl : full_attention_layers) {
    if (fl < 0 || fl >= model_num_layers) {
      throw std::invalid_argument("qsa_sidecar invalid full_attention layer index " + std::to_string(fl));
    }
    if (find_layer(fl) == nullptr) {
      throw std::invalid_argument("qsa_sidecar missing indexer weights for model full-attention layer " +
                                  std::to_string(fl));
    }
  }
}

const QsaLayerWeights* QsaSidecar::find_layer(int layer_index) const noexcept {
  const int slot = slot_for_layer(layer_index);
  return slot >= 0 ? &layers_[static_cast<std::size_t>(slot)] : nullptr;
}

int QsaSidecar::slot_for_layer(int layer_index) const noexcept {
  auto it = layer_to_slot_.find(layer_index);
  return it != layer_to_slot_.end() ? it->second : -1;
}

QsaPageSelection select_qsa_pages_cpu(const float* block_scores, int n_complete_blocks, int block_size, int kv_len,
                                      int top_k_tokens, int sink_tokens, int local_tokens) {
  QsaPageSelection sel;
  if (block_size <= 0 || kv_len <= 0) {
    throw std::invalid_argument("select_qsa_pages_cpu requires block_size > 0 and kv_len > 0");
  }
  if (sink_tokens < 0 || local_tokens < 0) {
    throw std::invalid_argument("select_qsa_pages_cpu requires sink_tokens >= 0 and local_tokens >= 0");
  }
  const int total_blocks = (kv_len + block_size - 1) / block_size;
  const int max_complete = kv_len / block_size;
  const int eff_complete = std::clamp(n_complete_blocks, 0, max_complete);

  sel.total_blocks = total_blocks;
  sel.kv_len = kv_len;
  sel.block_size = block_size;

  // Dense fallback when sparse budget is disabled (<= 0).
  if (top_k_tokens <= 0) {
    sel.dense_fallback = true;
    sel.block_ids.resize(static_cast<std::size_t>(total_blocks));
    std::iota(sel.block_ids.begin(), sel.block_ids.end(), 0);
    sel.attended_tokens = kv_len;
    return sel;
  }

  int sink_blocks = 0;
  int local_start_block = total_blocks;
  int local_blocks = 0;
  int elig_begin = 0;
  int elig_end = 0;
  int elig_count = 0;
  int kb_fovea = 0;

  if (local_tokens == 0) {
    // Native Qwen4 select_compression_indices(..., include_tail=True) policy:
    // pure causal top-(top_k_tokens / block_size) complete blocks (+ optional sink_tokens),
    // with ONLY the incomplete trailing block (kv_len % block_size tokens) appended outside budget.
    const int budget_blocks = std::max(1, top_k_tokens / block_size);
    if (eff_complete <= budget_blocks) {
      sel.dense_fallback = true;
      sel.block_ids.resize(static_cast<std::size_t>(total_blocks));
      std::iota(sel.block_ids.begin(), sel.block_ids.end(), 0);
      sel.attended_tokens = kv_len;
      return sel;
    }
    const int req_sink_blocks = (sink_tokens > 0) ? ((sink_tokens + block_size - 1) / block_size) : 0;
    sink_blocks = std::min(req_sink_blocks, std::max(0, budget_blocks));
    local_start_block = eff_complete;
    local_blocks = total_blocks - eff_complete;  // 0 if kv_len % block_size == 0, else 1 (incomplete tail block)
    elig_begin = sink_blocks;
    elig_end = eff_complete;
    elig_count = std::max(0, elig_end - elig_begin);
    kb_fovea = std::min(elig_count, std::max(0, budget_blocks - sink_blocks));
  } else {
    // Foveated sidecar policy (higa2515 default: sink + recent local window + mutually disjoint top-K interior).
    const int budget_blocks = std::max(1, (top_k_tokens + block_size - 1) / block_size);
    if (kv_len <= top_k_tokens || budget_blocks >= total_blocks) {
      sel.dense_fallback = true;
      sel.block_ids.resize(static_cast<std::size_t>(total_blocks));
      std::iota(sel.block_ids.begin(), sel.block_ids.end(), 0);
      sel.attended_tokens = kv_len;
      return sel;
    }

    const int req_sink_blocks = (sink_tokens > 0) ? ((sink_tokens + block_size - 1) / block_size) : 0;
    sink_blocks = std::min(req_sink_blocks, std::max(0, budget_blocks - 1));

    const int local_first_tok = std::max(0, kv_len - local_tokens);
    local_start_block = std::max(sink_blocks, local_first_tok / block_size);
    local_blocks = total_blocks - local_start_block;
    if (sink_blocks + local_blocks > budget_blocks) {
      const int allowed_local = std::max(1, budget_blocks - sink_blocks);
      local_start_block = std::max(sink_blocks, total_blocks - allowed_local);
      local_blocks = total_blocks - local_start_block;
    }

    elig_begin = sink_blocks;
    elig_end = std::min(eff_complete, local_start_block);
    elig_count = std::max(0, elig_end - elig_begin);
    kb_fovea = std::min(elig_count, std::max(0, budget_blocks - sink_blocks - local_blocks));
  }

  std::vector<std::int32_t> foveal_ids;
  if (kb_fovea > 0) {
    if (block_scores == nullptr) {
      throw std::invalid_argument("select_qsa_pages_cpu requires non-null block_scores when selecting foveal blocks");
    }
    std::vector<int> order(static_cast<std::size_t>(elig_count));
    std::iota(order.begin(), order.end(), elig_begin);
    auto cmp = [&](int a, int b) {
      const float sa = std::isnan(block_scores[a]) ? -std::numeric_limits<float>::infinity() : block_scores[a];
      const float sb = std::isnan(block_scores[b]) ? -std::numeric_limits<float>::infinity() : block_scores[b];
      if (sa != sb) return sa > sb;
      return a < b;  // deterministic ascending block index tie-break
    };
    std::nth_element(order.begin(), order.begin() + kb_fovea, order.end(), cmp);
    foveal_ids.reserve(static_cast<std::size_t>(kb_fovea));
    for (int i = 0; i < kb_fovea; ++i) {
      foveal_ids.push_back(static_cast<std::int32_t>(order[static_cast<std::size_t>(i)]));
    }
    std::sort(foveal_ids.begin(), foveal_ids.end());
  }

  sel.sink_blocks = sink_blocks;
  sel.local_blocks = local_blocks;
  sel.foveal_blocks = static_cast<int>(foveal_ids.size());
  sel.block_ids.reserve(static_cast<std::size_t>(sink_blocks + sel.foveal_blocks + local_blocks));
  for (int b = 0; b < sink_blocks; ++b) sel.block_ids.push_back(b);
  for (std::int32_t b : foveal_ids) sel.block_ids.push_back(b);
  for (int b = local_start_block; b < total_blocks; ++b) sel.block_ids.push_back(b);

  int attended = 0;
  for (std::int32_t b : sel.block_ids) {
    const int t0 = b * block_size;
    const int t1 = std::min(t0 + block_size, kv_len);
    attended += std::max(0, t1 - t0);
  }
  sel.attended_tokens = attended;
  return sel;
}

QsaWidenSchedule QsaWidenSchedule::parse(std::string_view spec) {
  QsaWidenSchedule out;
  const std::string trimmed = trim_ascii(spec);
  if (trimmed.empty()) return out;

  std::size_t pos = 0;
  bool seen_dense = false;
  int prev_budget = 0;
  while (pos <= trimmed.size()) {
    const std::size_t comma = trimmed.find(',', pos);
    const std::string_view raw_tok =
        (comma == std::string::npos) ? std::string_view(trimmed).substr(pos)
                                     : std::string_view(trimmed).substr(pos, comma - pos);
    const std::string tok = trim_ascii(raw_tok);
    if (tok.empty()) {
      throw std::invalid_argument("invalid --qsa-widen-schedule '" + trimmed + "': empty entry");
    }
    if (seen_dense) {
      throw std::invalid_argument("invalid --qsa-widen-schedule '" + trimmed +
                                  "': 'dense' must be the terminal rung");
    }
    std::string low = tok;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (low == "dense") {
      out.rungs_.push_back(kQsaBudgetDense);
      seen_dense = true;
    } else {
      int val = 0;
      if (!parse_nonneg_int(tok, val) || val <= 0) {
        throw std::invalid_argument("invalid --qsa-widen-schedule entry '" + tok +
                                    "' (expected positive integer token budget or 'dense')");
      }
      if (val <= prev_budget) {
        throw std::invalid_argument("invalid --qsa-widen-schedule '" + trimmed +
                                    "': token budgets must be strictly increasing");
      }
      prev_budget = val;
      out.rungs_.push_back(val);
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return out;
}

std::string QsaWidenSchedule::to_string() const {
  std::ostringstream ss;
  for (std::size_t i = 0; i < rungs_.size(); ++i) {
    if (i > 0) ss << ",";
    if (rungs_[i] == kQsaBudgetDense) {
      ss << "dense";
    } else {
      ss << rungs_[i];
    }
  }
  return ss.str();
}

QsaWidenAuditTrace run_qsa_widen_on_fail(
    const QsaWidenSchedule& schedule, bool is_verifiable,
    const std::function<QsaWidenAttemptResult(int budget_tokens)>& run_attempt,
    const std::function<QsaVerifyOutcome(const std::string& output_text)>& verifier) {
  if (!run_attempt) {
    throw std::invalid_argument("run_qsa_widen_on_fail requires a valid run_attempt callback");
  }
  QsaWidenAuditTrace trace;
  trace.verifiable_query = is_verifiable;
  static constexpr const char kGenesisTag[] = "qsa_widen_ledger_genesis_v1";
  trace.genesis_root = qsa_sha256_hex(kGenesisTag, sizeof(kGenesisTag) - 1);
  trace.head_root = trace.genesis_root;

  const std::vector<int> default_rungs = {kQsaBudgetDense};
  const std::vector<int>& rungs = schedule.empty() ? default_rungs : schedule.rungs();

  // Strictly 0 overhead and 0 widen fires on unverifiable normal chat queries.
  if (!is_verifiable) {
    const int b0 = rungs.front();
    const QsaWidenAttemptResult res = run_attempt(b0);
    trace.attempts = 1;
    trace.widen_fires = 0;
    trace.committed = false;
    trace.used_dense_fallback = (b0 == kQsaBudgetDense);
    trace.final_budget_tokens = b0;
    trace.final_output = res.output_text;
    return trace;
  }

  if (!verifier) {
    throw std::invalid_argument("run_qsa_widen_on_fail requires a verifier callback when is_verifiable=true");
  }

  std::unordered_set<std::string> tombstoned_digests;
  for (std::size_t i = 0; i < rungs.size(); ++i) {
    const int budget = rungs[i];
    const QsaWidenAttemptResult res = run_attempt(budget);
    const std::string out_sha = qsa_sha256_hex(res.output_text.data(), res.output_text.size());
    QsaVerifyOutcome v = verifier(res.output_text);

    // Tombstone non-resurrection invariant: a previously tombstoned output digest cannot be silently committed.
    if (v.passed && tombstoned_digests.count(out_sha) > 0) {
      v.passed = false;
      v.reason = "tombstone_non_resurrection_violation";
    }

    QsaWidenLedgerEntry entry;
    entry.attempt_index = static_cast<int>(i);
    entry.budget_tokens = budget;
    entry.verifier_passed = v.passed;
    entry.output_sha256 = out_sha;
    entry.reason = v.reason.empty() ? (v.passed ? "verified_commit" : "verifier_rejected") : v.reason;
    entry.parent_root = trace.head_root;
    entry.entry_root = compute_ledger_entry_root(entry);

    trace.head_root = entry.entry_root;
    trace.entries.push_back(std::move(entry));
    trace.attempts = static_cast<int>(i + 1);
    trace.final_budget_tokens = budget;
    trace.final_output = res.output_text;
    if (budget == kQsaBudgetDense) trace.used_dense_fallback = true;

    if (v.passed) {
      trace.committed = true;
      return trace;
    }

    tombstoned_digests.insert(out_sha);
    if (i + 1 < rungs.size()) {
      trace.widen_fires += 1;
    }
  }

  // Ladder exhausted: fail closed with 0 false commits.
  trace.committed = false;
  return trace;
}

std::string verify_qsa_widen_audit_trace(const QsaWidenAuditTrace& trace) {
  static constexpr const char kGenesisTag[] = "qsa_widen_ledger_genesis_v1";
  const std::string expected_genesis = qsa_sha256_hex(kGenesisTag, sizeof(kGenesisTag) - 1);
  if (trace.genesis_root != expected_genesis) {
    return "genesis_root mismatch";
  }
  if (!trace.verifiable_query) {
    if (trace.widen_fires != 0 || trace.committed || !trace.entries.empty()) {
      return "unverifiable query must have 0 widen_fires, committed=false, and empty ledger entries";
    }
    if (trace.head_root != trace.genesis_root) {
      return "unverifiable query head_root must equal genesis_root";
    }
    return {};
  }

  std::string cur_root = trace.genesis_root;
  std::unordered_set<std::string> tombstones;
  bool seen_commit = false;
  for (std::size_t i = 0; i < trace.entries.size(); ++i) {
    const auto& e = trace.entries[i];
    if (seen_commit) {
      return "entries appended after S=1 commit at index " + std::to_string(i);
    }
    if (e.attempt_index != static_cast<int>(i)) {
      return "non-contiguous attempt_index at index " + std::to_string(i);
    }
    if (e.parent_root != cur_root) {
      return "broken parent_root hash chain at index " + std::to_string(i);
    }
    const std::string expected_root = compute_ledger_entry_root(e);
    if (e.entry_root != expected_root) {
      return "corrupted entry_root digest at index " + std::to_string(i);
    }
    if (e.verifier_passed) {
      if (tombstones.count(e.output_sha256) > 0) {
        return "tombstone resurrection detected at index " + std::to_string(i);
      }
      seen_commit = true;
    } else {
      tombstones.insert(e.output_sha256);
    }
    cur_root = e.entry_root;
  }

  if (trace.head_root != cur_root) {
    return "head_root mismatch against final entry_root";
  }
  if (trace.committed != seen_commit) {
    return "committed flag disagrees with ledger S-bit entries";
  }
  if (trace.committed) {
    const std::string final_sha = qsa_sha256_hex(trace.final_output.data(), trace.final_output.size());
    if (trace.entries.empty() || trace.entries.back().output_sha256 != final_sha) {
      return "final_output digest disagrees with committed ledger entry";
    }
  }
  return {};
}

}  // namespace ingine
