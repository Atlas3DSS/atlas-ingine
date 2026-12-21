#include "ingine/weyl_a2_container.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#include "core/act.h"
#include "core/sha256.h"
#include "ingine/graph_peel.h"

namespace ingine::wave37 {

namespace {

// Minimal runtime liblzma.so.5 ABI bindings (zero compile-time liblzma-dev header dependency).
struct LibLzmaApi {
  using BoundFn = std::size_t (*)(std::size_t);
  using EasyEncFn = int (*)(std::uint32_t preset, std::uint32_t check, const void* allocator,
                            const std::uint8_t* in, std::size_t in_size,
                            std::uint8_t* out, std::size_t* out_pos, std::size_t out_size);
  using BufDecFn = int (*)(std::uint64_t* memlimit, std::uint32_t flags, const void* allocator,
                           const std::uint8_t* in, std::size_t* in_pos, std::size_t in_size,
                           std::uint8_t* out, std::size_t* out_pos, std::size_t out_size);

  static constexpr int kLzmaOk = 0;
  static constexpr int kLzmaBufError = 10;
  static constexpr std::uint32_t kLzmaCheckCrc64 = 4u;

  void* handle = nullptr;
  BoundFn buffer_bound = nullptr;
  EasyEncFn easy_buffer_encode = nullptr;
  BufDecFn stream_buffer_decode = nullptr;

  bool loaded() const noexcept {
    return buffer_bound != nullptr && easy_buffer_encode != nullptr && stream_buffer_decode != nullptr;
  }
};

const LibLzmaApi& get_liblzma() noexcept {
  static LibLzmaApi api = []() {
    LibLzmaApi a;
#if defined(__unix__) || defined(__APPLE__)
    static constexpr const char* kCandidates[] = {
        "liblzma.so.5",
        "liblzma.so",
        "liblzma.5.dylib",
    };
    for (const char* soname : kCandidates) {
      void* h = dlopen(soname, RTLD_LAZY | RTLD_LOCAL);
      if (h != nullptr) {
        auto* bound = reinterpret_cast<LibLzmaApi::BoundFn>(dlsym(h, "lzma_stream_buffer_bound"));
        auto* enc = reinterpret_cast<LibLzmaApi::EasyEncFn>(dlsym(h, "lzma_easy_buffer_encode"));
        auto* dec = reinterpret_cast<LibLzmaApi::BufDecFn>(dlsym(h, "lzma_stream_buffer_decode"));
        if (bound != nullptr && enc != nullptr && dec != nullptr) {
          a.handle = h;
          a.buffer_bound = bound;
          a.easy_buffer_encode = enc;
          a.stream_buffer_decode = dec;
          break;
        }
        dlclose(h);
      }
    }
#endif
    return a;
  }();
  return api;
}

std::uint16_t read_u16_le(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8u);
}

void append_u16_le(std::vector<std::uint8_t>& dst, std::uint16_t v) {
  dst.push_back(static_cast<std::uint8_t>(v & 0xffu));
  dst.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xffu));
}

std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) |
         (static_cast<std::uint32_t>(p[1]) << 8u) |
         (static_cast<std::uint32_t>(p[2]) << 16u) |
         (static_cast<std::uint32_t>(p[3]) << 24u);
}

void append_u32_le(std::vector<std::uint8_t>& dst, std::uint32_t v) {
  dst.push_back(static_cast<std::uint8_t>(v & 0xffu));
  dst.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xffu));
  dst.push_back(static_cast<std::uint8_t>((v >> 16u) & 0xffu));
  dst.push_back(static_cast<std::uint8_t>((v >> 24u) & 0xffu));
}

bool is_intk_kind(std::string_view kind) noexcept {
  if (kind.size() < 4u || kind.substr(0, 3) != "int") {
    return false;
  }
  for (std::size_t i = 3; i < kind.size(); ++i) {
    if (kind[i] < '0' || kind[i] > '9') return false;
  }
  return true;
}

std::size_t checked_numel(const std::vector<std::int64_t>& shape) {
  if (shape.empty()) {
    throw std::invalid_argument("tensor shape must be non-empty");
  }
  std::size_t n = 1u;
  for (std::int64_t d : shape) {
    if (d <= 0) {
      throw std::invalid_argument("tensor shape dimensions must be positive");
    }
    const auto du = static_cast<std::size_t>(d);
    if (n > std::numeric_limits<std::size_t>::max() / du) {
      throw std::overflow_error("tensor element count overflow");
    }
    n *= du;
  }
  return n;
}

}  // namespace

WeylA2Codebook build_weyl_a2_codebook_64() {
  struct Pt {
    double r2_key;
    double x_key;
    double y_key;
    double x;
    double y;
  };
  std::vector<Pt> pts;
  pts.reserve(17u * 17u);
  const double s3 = std::sqrt(3.0) / 2.0;
  for (int i = -8; i <= 8; ++i) {
    for (int j = -8; j <= 8; ++j) {
      const double x = static_cast<double>(i) + 0.5 * static_cast<double>(j);
      const double y = s3 * static_cast<double>(j);
      const double r2 = x * x + y * y;
      pts.push_back({round_decimals(r2, 9), round_decimals(x, 9), round_decimals(y, 9), x, y});
    }
  }
  std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) {
    return std::tie(a.r2_key, a.x_key, a.y_key) < std::tie(b.r2_key, b.x_key, b.y_key);
  });

  WeylA2Codebook cb{};
  float max_r = 0.0f;
  for (std::size_t k = 0; k < kWeylA2CodebookSize; ++k) {
    const float fx = static_cast<float>(pts[k].x);
    const float fy = static_cast<float>(pts[k].y);
    cb[k] = {fx, fy};
    const float r = std::sqrt(fx * fx + fy * fy);
    if (r > max_r) {
      max_r = r;
    }
  }
  for (std::size_t k = 0; k < kWeylA2CodebookSize; ++k) {
    cb[k][0] /= max_r;
    cb[k][1] /= max_r;
  }
  return cb;
}

WeylA2Quantized quantize_weyl_a2_g64(const float* weights, std::int64_t out_f, std::int64_t in_f,
                                     std::size_t group_size) {
  if (weights == nullptr || out_f <= 0 || in_f <= 0 || group_size == 0u || (group_size % 2u) != 0u) {
    throw std::invalid_argument("invalid arguments to quantize_weyl_a2_g64");
  }
  const WeylA2Codebook cb = build_weyl_a2_codebook_64();
  std::array<float, kWeylA2CodebookSize> cb_norm2{};
  for (std::size_t k = 0; k < kWeylA2CodebookSize; ++k) {
    cb_norm2[k] = cb[k][0] * cb[k][0] + cb[k][1] * cb[k][1];
  }

  const std::size_t out_u = static_cast<std::size_t>(out_f);
  const std::size_t in_u = static_cast<std::size_t>(in_f);
  const std::size_t n_grp = (in_u + group_size - 1u) / group_size;
  const std::size_t pairs_per_grp = group_size / 2u;

  WeylA2Quantized res;
  res.indices_u8.resize(out_u * n_grp * pairs_per_grp, 0u);
  res.scales_f16.resize(out_u * n_grp, 0u);
  res.dequant_f32.resize(out_u * in_u, 0.0f);

  for (std::size_t r = 0; r < out_u; ++r) {
    const float* row = weights + r * in_u;
    for (std::size_t g = 0; g < n_grp; ++g) {
      float max_rad = 1e-6f;
      for (std::size_t p = 0; p < pairs_per_grp; ++p) {
        const std::size_t c0 = g * group_size + 2u * p;
        const std::size_t c1 = c0 + 1u;
        const float w0 = (c0 < in_u) ? row[c0] : 0.0f;
        const float w1 = (c1 < in_u) ? row[c1] : 0.0f;
        if (!std::isfinite(w0) || !std::isfinite(w1)) {
          throw std::invalid_argument("non-finite weight rejected in quantize_weyl_a2_g64");
        }
        const float rad = std::sqrt(w0 * w0 + w1 * w1);
        if (rad > max_rad) {
          max_rad = rad;
        }
      }
      const std::uint16_t sc16 = ingine::act::host_float_to_fp16_bits(max_rad);
      const float sc = ingine::act::host_fp16_bits_to_float(sc16);
      res.scales_f16[r * n_grp + g] = sc16;

      for (std::size_t p = 0; p < pairs_per_grp; ++p) {
        const std::size_t c0 = g * group_size + 2u * p;
        const std::size_t c1 = c0 + 1u;
        const float w0 = (c0 < in_u) ? row[c0] : 0.0f;
        const float w1 = (c1 < in_u) ? row[c1] : 0.0f;
        const float x = w0 / sc;
        const float y = w1 / sc;
        const float x2y2 = x * x + y * y;

        std::uint8_t best_ix = 0u;
        float best_d2 = std::numeric_limits<float>::infinity();
        for (std::size_t k = 0; k < kWeylA2CodebookSize; ++k) {
          const float d2 = x2y2 + cb_norm2[k] - 2.0f * (x * cb[k][0] + y * cb[k][1]);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_ix = static_cast<std::uint8_t>(k);
          }
        }
        res.indices_u8[(r * n_grp + g) * pairs_per_grp + p] = best_ix;
        if (c0 < in_u) {
          res.dequant_f32[r * in_u + c0] = cb[best_ix][0] * sc;
        }
        if (c1 < in_u) {
          res.dequant_f32[r * in_u + c1] = cb[best_ix][1] * sc;
        }
      }
    }
  }
  return res;
}

SymIntKQuantized quantize_sym_intk_g64(const float* weights, std::int64_t out_f, std::int64_t in_f,
                                       int bits, std::size_t group_size) {
  if (weights == nullptr || out_f <= 0 || in_f <= 0 || bits < 2 || bits > 8 || group_size == 0u) {
    throw std::invalid_argument("invalid arguments to quantize_sym_intk_g64");
  }
  const int qmax = (1 << (bits - 1)) - 1;
  const std::size_t out_u = static_cast<std::size_t>(out_f);
  const std::size_t in_u = static_cast<std::size_t>(in_f);
  const std::size_t n_grp = (in_u + group_size - 1u) / group_size;

  SymIntKQuantized res;
  res.q_i8.resize(out_u * n_grp * group_size, 0);
  res.scales_f16.resize(out_u * n_grp, 0u);
  res.dequant_f32.resize(out_u * in_u, 0.0f);

  for (std::size_t r = 0; r < out_u; ++r) {
    const float* row = weights + r * in_u;
    for (std::size_t g = 0; g < n_grp; ++g) {
      float amax = 0.0f;
      for (std::size_t j = 0; j < group_size; ++j) {
        const std::size_t c = g * group_size + j;
        const float w = (c < in_u) ? row[c] : 0.0f;
        if (!std::isfinite(w)) {
          throw std::invalid_argument("non-finite weight rejected in quantize_sym_intk_g64");
        }
        amax = std::max(amax, std::fabs(w));
      }
      const float sc_raw = std::max(amax / static_cast<float>(qmax), 1e-6f);
      const std::uint16_t sc16 = ingine::act::host_float_to_fp16_bits(sc_raw);
      const float sc = ingine::act::host_fp16_bits_to_float(sc16);
      res.scales_f16[r * n_grp + g] = sc16;

      for (std::size_t j = 0; j < group_size; ++j) {
        const std::size_t c = g * group_size + j;
        const float w = (c < in_u) ? row[c] : 0.0f;
        const float qf = std::nearbyint(w / sc);
        const int qi = std::clamp(static_cast<int>(qf), -qmax, qmax);
        res.q_i8[(r * n_grp + g) * group_size + j] = static_cast<std::int8_t>(qi);
        if (c < in_u) {
          res.dequant_f32[r * in_u + c] = static_cast<float>(qi) * sc;
        }
      }
    }
  }
  return res;
}

std::vector<float> dequantize_w2_entry_f32(const W2TensorEntry& entry, std::size_t group_size) {
  if (entry.kind == "weyl_a2") {
    if (entry.shape.size() != 2u || group_size == 0u || (group_size % 2u) != 0u) {
      throw std::invalid_argument("weyl_a2 tensor must be 2D with even group_size");
    }
    const std::size_t out_u = static_cast<std::size_t>(entry.shape[0]);
    const std::size_t in_u = static_cast<std::size_t>(entry.shape[1]);
    const std::size_t n_grp = (in_u + group_size - 1u) / group_size;
    const std::size_t pairs_per_grp = group_size / 2u;
    const std::size_t expected_q = out_u * n_grp * pairs_per_grp;
    const std::size_t expected_s = out_u * n_grp * 2u;
    if (entry.q_raw.size() != expected_q || entry.s_raw.size() != expected_s) {
      throw std::invalid_argument("weyl_a2 tensor byte sizes do not match shape");
    }
    const WeylA2Codebook cb = build_weyl_a2_codebook_64();
    std::vector<float> out(out_u * in_u, 0.0f);
    for (std::size_t r = 0; r < out_u; ++r) {
      for (std::size_t g = 0; g < n_grp; ++g) {
        const std::size_t sg_idx = r * n_grp + g;
        const float sc = ingine::act::host_fp16_bits_to_float(read_u16_le(entry.s_raw.data() + sg_idx * 2u));
        if (!std::isfinite(sc)) {
          throw std::invalid_argument("non-finite FP16 scale in weyl_a2 tensor");
        }
        const std::size_t q_base = sg_idx * pairs_per_grp;
        for (std::size_t p = 0; p < pairs_per_grp; ++p) {
          const std::uint8_t ix = entry.q_raw[q_base + p];
          if (ix >= kWeylA2CodebookSize) {
            throw std::invalid_argument("weyl_a2 index out of range [0, 63]");
          }
          const std::size_t c0 = g * group_size + 2u * p;
          const std::size_t c1 = c0 + 1u;
          if (c0 < in_u) out[r * in_u + c0] = cb[ix][0] * sc;
          if (c1 < in_u) out[r * in_u + c1] = cb[ix][1] * sc;
        }
      }
    }
    return out;
  }

  if (is_intk_kind(entry.kind)) {
    if (entry.shape.size() != 2u || group_size == 0u) {
      throw std::invalid_argument("int* tensor must be 2D");
    }
    const std::size_t out_u = static_cast<std::size_t>(entry.shape[0]);
    const std::size_t in_u = static_cast<std::size_t>(entry.shape[1]);
    const std::size_t n_grp = (in_u + group_size - 1u) / group_size;
    const std::size_t expected_q = out_u * n_grp * group_size;
    const std::size_t expected_s = out_u * n_grp * 2u;
    if (entry.q_raw.size() != expected_q || entry.s_raw.size() != expected_s) {
      throw std::invalid_argument("int* tensor byte sizes do not match shape");
    }
    std::vector<float> out(out_u * in_u, 0.0f);
    for (std::size_t r = 0; r < out_u; ++r) {
      for (std::size_t g = 0; g < n_grp; ++g) {
        const std::size_t sg_idx = r * n_grp + g;
        const float sc = ingine::act::host_fp16_bits_to_float(read_u16_le(entry.s_raw.data() + sg_idx * 2u));
        if (!std::isfinite(sc)) {
          throw std::invalid_argument("non-finite FP16 scale in int* tensor");
        }
        const std::size_t q_base = sg_idx * group_size;
        for (std::size_t j = 0; j < group_size; ++j) {
          const std::size_t c = g * group_size + j;
          if (c < in_u) {
            const auto qi = static_cast<std::int8_t>(entry.q_raw[q_base + j]);
            out[r * in_u + c] = static_cast<float>(qi) * sc;
          }
        }
      }
    }
    return out;
  }

  if (entry.kind == "fp16") {
    const std::size_t n = checked_numel(entry.shape);
    if (entry.q_raw.size() != n * 2u || !entry.s_raw.empty()) {
      throw std::invalid_argument("fp16 tensor byte sizes do not match shape");
    }
    std::vector<float> out(n, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = ingine::act::host_fp16_bits_to_float(read_u16_le(entry.q_raw.data() + i * 2u));
      if (!std::isfinite(out[i])) {
        throw std::invalid_argument("non-finite value in fp16 tensor");
      }
    }
    return out;
  }

  throw std::invalid_argument("unsupported w2 tensor kind: " + entry.kind);
}

W2TensorEntry make_w2_weyl_a2_entry(std::string name, const float* weights,
                                    std::int64_t out_f, std::int64_t in_f,
                                    std::vector<float>* dequant_out) {
  WeylA2Quantized q = quantize_weyl_a2_g64(weights, out_f, in_f, kWeylGroupSize);
  W2TensorEntry ent;
  ent.name = std::move(name);
  ent.kind = "weyl_a2";
  ent.shape = {out_f, in_f};
  ent.q_raw = std::move(q.indices_u8);
  ent.s_raw.reserve(q.scales_f16.size() * 2u);
  for (std::uint16_t s : q.scales_f16) {
    append_u16_le(ent.s_raw, s);
  }
  if (dequant_out != nullptr) {
    *dequant_out = std::move(q.dequant_f32);
  }
  return ent;
}

W2TensorEntry make_w2_intk_entry(std::string name, const float* weights,
                                 std::int64_t out_f, std::int64_t in_f, int bits,
                                 std::vector<float>* dequant_out) {
  SymIntKQuantized q = quantize_sym_intk_g64(weights, out_f, in_f, bits, kWeylGroupSize);
  W2TensorEntry ent;
  ent.name = std::move(name);
  ent.kind = "int" + std::to_string(bits);
  ent.shape = {out_f, in_f};
  ent.q_raw.resize(q.q_i8.size());
  std::memcpy(ent.q_raw.data(), q.q_i8.data(), q.q_i8.size());
  ent.s_raw.reserve(q.scales_f16.size() * 2u);
  for (std::uint16_t s : q.scales_f16) {
    append_u16_le(ent.s_raw, s);
  }
  if (dequant_out != nullptr) {
    *dequant_out = std::move(q.dequant_f32);
  }
  return ent;
}

W2TensorEntry make_w2_fp16_entry(std::string name, const float* weights,
                                 const std::vector<std::int64_t>& shape,
                                 std::vector<float>* dequant_out) {
  const std::size_t n = checked_numel(shape);
  if (weights == nullptr) {
    throw std::invalid_argument("make_w2_fp16_entry received null weights");
  }
  W2TensorEntry ent;
  ent.name = std::move(name);
  ent.kind = "fp16";
  ent.shape = shape;
  ent.q_raw.reserve(n * 2u);
  if (dequant_out != nullptr) {
    dequant_out->resize(n);
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(weights[i])) {
      throw std::invalid_argument("non-finite weight rejected in make_w2_fp16_entry");
    }
    const std::uint16_t h = ingine::act::host_float_to_fp16_bits(weights[i]);
    append_u16_le(ent.q_raw, h);
    if (dequant_out != nullptr) {
      (*dequant_out)[i] = ingine::act::host_fp16_bits_to_float(h);
    }
  }
  return ent;
}

std::vector<std::uint8_t> pack_w2_raw(const std::vector<W2TensorEntry>& entries) {
  nlohmann::json meta = nlohmann::json::array();
  std::size_t payload_bytes = 0u;
  for (const auto& ent : entries) {
    if (ent.name.empty()) {
      throw std::invalid_argument("w2 tensor entry name must be non-empty");
    }
    (void)checked_numel(ent.shape);
    meta.push_back({
        {"name", ent.name},
        {"kind", ent.kind},
        {"shape", ent.shape},
        {"q_len", ent.q_raw.size()},
        {"s_len", ent.s_raw.size()},
    });
    payload_bytes += ent.q_raw.size() + ent.s_raw.size();
  }
  const std::string meta_str = meta.dump();
  if (meta_str.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error("w2 metadata exceeds uint32 length");
  }
  std::vector<std::uint8_t> out;
  out.reserve(4u + meta_str.size() + payload_bytes);
  append_u32_le(out, static_cast<std::uint32_t>(meta_str.size()));
  out.insert(out.end(), meta_str.begin(), meta_str.end());
  for (const auto& ent : entries) {
    out.insert(out.end(), ent.q_raw.begin(), ent.q_raw.end());
    out.insert(out.end(), ent.s_raw.begin(), ent.s_raw.end());
  }
  return out;
}

W2Container parse_w2_raw(const std::uint8_t* data, std::size_t size) {
  if (data == nullptr || size < 4u) {
    throw std::invalid_argument("truncated .w2 header");
  }
  const std::uint32_t mlen = read_u32_le(data);
  if (mlen == 0u || 4u + static_cast<std::size_t>(mlen) > size) {
    throw std::invalid_argument("corrupt .w2 metadata length");
  }
  const std::string meta_str(reinterpret_cast<const char*>(data + 4u), mlen);
  const nlohmann::json meta = nlohmann::json::parse(meta_str);
  if (!meta.is_array()) {
    throw std::invalid_argument(".w2 metadata root must be a JSON array");
  }

  W2Container c;
  c.raw_bytes = size;
  c.raw_sha256 = ingine::sha256_hex(ingine::sha256_bytes(data, size));
  c.entries.reserve(meta.size());

  std::size_t off = 4u + static_cast<std::size_t>(mlen);
  for (const auto& item : meta) {
    if (!item.is_object()) {
      throw std::invalid_argument(".w2 metadata entry must be a JSON object");
    }
    W2TensorEntry ent;
    ent.name = item.at("name").get<std::string>();
    ent.kind = item.at("kind").get<std::string>();
    ent.shape = item.at("shape").get<std::vector<std::int64_t>>();
    (void)checked_numel(ent.shape);
    const std::size_t q_len = item.at("q_len").get<std::size_t>();
    const std::size_t s_len = item.at("s_len").get<std::size_t>();
    if (q_len > size - off) {
      throw std::invalid_argument("truncated .w2 q_raw payload for tensor " + ent.name);
    }
    ent.q_raw.assign(data + off, data + off + q_len);
    off += q_len;
    if (s_len > size - off) {
      throw std::invalid_argument("truncated .w2 s_raw payload for tensor " + ent.name);
    }
    ent.s_raw.assign(data + off, data + off + s_len);
    off += s_len;

    if (ent.kind == "weyl_a2") {
      for (std::uint8_t ix : ent.q_raw) {
        if (ix >= kWeylA2CodebookSize) {
          throw std::invalid_argument("weyl_a2 index >= 64 in tensor " + ent.name);
        }
      }
    }
    c.entries.push_back(std::move(ent));
  }
  if (off != size) {
    throw std::invalid_argument("incomplete .w2 unpack: trailing bytes detected");
  }
  return c;
}

bool xz_runtime_available() noexcept {
  return get_liblzma().loaded();
}

std::vector<std::uint8_t> xz_compress_bytes(const std::uint8_t* data, std::size_t size,
                                            std::uint32_t preset) {
  const LibLzmaApi& api = get_liblzma();
  if (!api.loaded()) {
    throw std::runtime_error("liblzma.so.5 runtime unavailable for XZ compression");
  }
  const std::size_t bound = api.buffer_bound(size);
  if (bound == 0u) {
    throw std::runtime_error("lzma_stream_buffer_bound returned 0");
  }
  std::vector<std::uint8_t> out(bound);
  std::size_t out_pos = 0u;
  const int ret = api.easy_buffer_encode(preset, LibLzmaApi::kLzmaCheckCrc64, nullptr,
                                         data, size, out.data(), &out_pos, out.size());
  if (ret != LibLzmaApi::kLzmaOk) {
    throw std::runtime_error("lzma_easy_buffer_encode failed with code " + std::to_string(ret));
  }
  out.resize(out_pos);
  return out;
}

std::vector<std::uint8_t> xz_decompress_bytes(const std::uint8_t* data, std::size_t size,
                                              std::size_t max_output_bytes) {
  const LibLzmaApi& api = get_liblzma();
  if (!api.loaded()) {
    throw std::runtime_error("liblzma.so.5 runtime unavailable for XZ decompression");
  }
  if (data == nullptr || size == 0u) {
    throw std::invalid_argument("empty XZ input buffer");
  }
  std::size_t cap = std::min(max_output_bytes, std::max<std::size_t>(size * 4u, 1024u * 1024u));
  while (true) {
    std::vector<std::uint8_t> out(cap);
    std::uint64_t memlimit = 1ULL << 30;  // 1 GiB decoder memory cap
    std::size_t in_pos = 0u;
    std::size_t out_pos = 0u;
    const int ret = api.stream_buffer_decode(&memlimit, 0u, nullptr,
                                             data, &in_pos, size,
                                             out.data(), &out_pos, out.size());
    if (ret == LibLzmaApi::kLzmaOk) {
      if (in_pos != size) {
        throw std::invalid_argument("trailing unconsumed bytes after XZ stream");
      }
      out.resize(out_pos);
      return out;
    }
    if (ret == LibLzmaApi::kLzmaBufError && cap < max_output_bytes) {
      cap = std::min(max_output_bytes, cap * 2u);
      continue;
    }
    throw std::runtime_error("lzma_stream_buffer_decode failed with code " + std::to_string(ret));
  }
}

void save_w2_xz_file(const std::filesystem::path& path, const std::vector<W2TensorEntry>& entries,
                     std::uint32_t preset) {
  const std::vector<std::uint8_t> raw = pack_w2_raw(entries);
  const std::vector<std::uint8_t> comp = xz_compress_bytes(raw.data(), raw.size(), preset);
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    throw std::runtime_error("Cannot open .w2.xz output path: " + path.string());
  }
  ofs.write(reinterpret_cast<const char*>(comp.data()), static_cast<std::streamsize>(comp.size()));
  if (!ofs.good()) {
    throw std::runtime_error("Failed writing .w2.xz output path: " + path.string());
  }
}

W2Container load_w2_xz_file(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    throw std::runtime_error("Cannot open .w2.xz file: " + path.string());
  }
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) {
    throw std::invalid_argument("Empty .w2.xz file: " + path.string());
  }
  std::vector<std::uint8_t> comp(static_cast<std::size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(reinterpret_cast<char*>(comp.data()), sz)) {
    throw std::runtime_error("Failed reading .w2.xz file: " + path.string());
  }
  const std::string comp_sha = ingine::sha256_hex(ingine::sha256_bytes(comp.data(), comp.size()));
  const std::vector<std::uint8_t> raw = xz_decompress_bytes(comp.data(), comp.size());
  W2Container c = parse_w2_raw(raw.data(), raw.size());
  c.compressed_bytes = comp.size();
  c.compressed_sha256 = comp_sha;
  return c;
}

nlohmann::json summarize_w2_container_json(const W2Container& container) {
  std::int64_t vocab_v = 0;
  std::int64_t hidden_d = 0;
  std::int64_t max_layer = -1;
  std::int64_t d_ff = 0;
  std::map<std::string, std::size_t> kind_counts;
  std::size_t total_params = 0u;
  bool has_case_head = false;

  for (const auto& ent : container.entries) {
    ++kind_counts[ent.kind];
    total_params += checked_numel(ent.shape);
    if (ent.name == "embed" && ent.shape.size() == 2u) {
      vocab_v = ent.shape[0];
      hidden_d = ent.shape[1];
    }
    if (ent.name == "L0.gate_proj" && ent.shape.size() == 2u) {
      d_ff = ent.shape[0];
    }
    if (ent.name.size() >= 3u && ent.name[0] == 'L') {
      const std::size_t dot = ent.name.find('.');
      if (dot != std::string::npos && dot > 1u) {
        try {
          const std::int64_t li = std::stoll(ent.name.substr(1u, dot - 1u));
          if (li > max_layer) max_layer = li;
        } catch (...) {
        }
      }
    }
    if (ent.name == "case_emb" || ent.name == "case_fc1.w") {
      has_case_head = true;
    }
  }

  return {
      {"schema", "atlas_ingine_core.w2_container_summary/v1"},
      {"certifies_zero_unknowns", false},
      {"external_api_calls", 0},
      {"tensor_count", container.entries.size()},
      {"total_params", total_params},
      {"raw_bytes", container.raw_bytes},
      {"compressed_bytes", container.compressed_bytes},
      {"raw_sha256", container.raw_sha256},
      {"compressed_sha256", container.compressed_sha256},
      {"kind_counts", kind_counts},
      {"inferred_model", {
          {"V", vocab_v},
          {"d", hidden_d},
          {"n_layers", max_layer + 1},
          {"d_ff", d_ff},
          {"has_case_head", has_case_head},
      }},
  };
}

}  // namespace ingine::wave37
