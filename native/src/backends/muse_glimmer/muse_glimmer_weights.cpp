#include "backends/muse_glimmer/muse_glimmer_weights.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace ingine::backends::muse_glimmer {

namespace {

constexpr float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

std::uint16_t rd16(const std::byte* p) noexcept {
  std::uint16_t v = 0;
  std::memcpy(&v, p, 2);
  return v;
}

float rd_f32(const std::byte* p) noexcept {
  float v = 0.0f;
  std::memcpy(&v, p, 4);
  return v;
}

void unpack_q4k_scales(const std::uint8_t* sc_bytes, std::uint8_t out_sc[8]) noexcept {
  for (int j = 0; j < 4; ++j) out_sc[j] = sc_bytes[j] & 63u;
  for (int j = 4; j < 8; ++j) {
    out_sc[j] = static_cast<std::uint8_t>((sc_bytes[j + 4] & 0x0Fu) | ((sc_bytes[j - 4] >> 6) << 4));
  }
}

std::optional<std::pair<double, double>> scale_dist_metrics(std::vector<double>& vals) {
  vals.erase(std::remove_if(vals.begin(), vals.end(),
                            [](double x) { return !std::isfinite(x) || x <= 0.0; }),
             vals.end());
  if (vals.size() < 16u) return std::nullopt;
  double sum = 0.0;
  for (double x : vals) sum += x;
  const double mu = sum / double(vals.size());
  double var = 0.0;
  for (double x : vals) {
    const double d = x - mu;
    var += d * d;
  }
  const double sd = std::sqrt(var / double(vals.size()));
  double m4 = 0.0;
  const double inv_sd = 1.0 / std::max(sd, 1e-12);
  for (double x : vals) {
    const double z = (x - mu) * inv_sd;
    const double z2 = z * z;
    m4 += z2 * z2;
  }
  const double kurt = std::max(0.0, m4 / double(vals.size()) - 3.0);
  std::sort(vals.begin(), vals.end());
  const double med = vals[vals.size() / 2u];
  const std::size_t idx999 = std::min(vals.size() - 1u, static_cast<std::size_t>(double(vals.size() - 1u) * 0.999));
  const double p999 = vals[idx999];
  return std::make_pair(kurt, p999 / std::max(med, 1e-12));
}

double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const std::size_t m = v.size() / 2u;
  return (v.size() % 2u == 1u) ? v[m] : 0.5 * (v[m - 1u] + v[m]);
}

QuantMatrixView make_gguf_matrix(const ingine::GgufTensor& t) {
  if (t.ne.size() != 2u) {
    throw std::runtime_error("muse_glimmer_weights: expected 2D GGUF tensor for " + t.name);
  }
  QuantMatrixView m;
  m.encoding = MatrixEncoding::GgufRaw;
  m.cols = static_cast<int>(t.ne[0]);
  m.rows = static_cast<int>(t.ne[1]);
  m.ggml_type = t.type;
  m.raw_ptr = t.data;
  m.raw_bytes = t.bytes;
  return m;
}

std::vector<float> read_gguf_1d_f32(const ingine::GgufTensor& t) {
  const std::int64_t n = t.numel();
  std::vector<float> out(static_cast<std::size_t>(n), 0.0f);
  ingine::ggml_dequantize(t.type, t.data, n, out.data());
  return out;
}

std::vector<float> read_st_1d_f32(const ingine::SafetensorsModel& sm, std::string_view name, bool add_one) {
  const auto ref = sm.at(name);
  const std::vector<std::byte> raw = sm.read(name);
  const std::size_t n = static_cast<std::size_t>(ref->numel());
  std::vector<float> out(n, 0.0f);
  if (ref->dtype == "F32") {
    std::memcpy(out.data(), raw.data(), n * 4u);
  } else if (ref->dtype == "BF16") {
    for (std::size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(rd16(raw.data() + 2u * i));
  } else if (ref->dtype == "F16") {
    for (std::size_t i = 0; i < n; ++i) out[i] = f16_bits_to_f32(rd16(raw.data() + 2u * i));
  } else {
    throw std::runtime_error("muse_glimmer_weights: unsupported 1D safetensors dtype " + ref->dtype + " for " +
                             std::string(name));
  }
  if (add_one) {
    for (float& x : out) x += 1.0f;
  }
  return out;
}

QuantMatrixView make_st_matrix(const ingine::SafetensorsModel& sm, const std::string& prefix) {
  QuantMatrixView m;
  if (const auto packed = sm.find(prefix + ".weight_packed"); packed) {
    if (packed->shape.size() != 2u) {
      throw std::runtime_error("muse_glimmer_weights: expected 2D weight_packed for " + prefix);
    }
    m.rows = static_cast<int>(packed->shape[0]);
    m.cols = static_cast<int>(packed->shape[1] * 2);
    m.st_primary = packed;
    m.st_scale = sm.at(prefix + ".weight_scale");
    if (const auto off = sm.find(prefix + ".weight_offset"); off) {
      m.encoding = MatrixEncoding::FractionalQ4;
      m.group_size = 256;
      m.st_offset = off;
    } else if (const auto mn = sm.find(prefix + ".weight_min"); mn) {
      m.encoding = MatrixEncoding::Int4Affine32;
      m.group_size = 32;
      m.st_offset = mn;
    } else {
      throw std::runtime_error("muse_glimmer_weights: packed tensor lacks weight_offset/weight_min: " + prefix);
    }
    return m;
  }
  const auto w = sm.at(prefix + ".weight");
  if (w->shape.size() != 2u) {
    throw std::runtime_error("muse_glimmer_weights: expected 2D weight for " + prefix);
  }
  if (const auto sc = sm.find(prefix + ".weight_scale"); sc) {
    if (w->dtype == "I8") {
      m.encoding = MatrixEncoding::Int8Sym32;
      m.rows = static_cast<int>(w->shape[0]);
      m.cols = static_cast<int>(w->shape[1]);
      m.group_size = 32;
      m.st_primary = w;
      m.st_scale = sc;
      return m;
    }
    if (w->dtype == "U8") {
      // ModelOpt NVFP4: weight [rows, cols/2] u8, weight_scale [rows, cols/16] f8_e4m3, weight_scale_2 scalar f32
      m.encoding = MatrixEncoding::Nvfp4;
      m.rows = static_cast<int>(w->shape[0]);
      m.cols = static_cast<int>(w->shape[1] * 2);
      m.group_size = 16;
      m.st_primary = w;
      m.st_scale = sc;
      m.st_offset = sm.find(prefix + ".weight_scale_2");
      return m;
    }
  }
  m.rows = static_cast<int>(w->shape[0]);
  m.cols = static_cast<int>(w->shape[1]);
  m.st_primary = w;
  if (w->dtype == "BF16") m.encoding = MatrixEncoding::BF16;
  else if (w->dtype == "F16") m.encoding = MatrixEncoding::F16;
  else if (w->dtype == "F32") m.encoding = MatrixEncoding::F32;
  else throw std::runtime_error("muse_glimmer_weights: unsupported safetensors dtype " + w->dtype + " for " + prefix);
  return m;
}

std::vector<std::byte> read_slice_from_view(const QuantMatrixView& m, int which, std::uint64_t off_bytes,
                                            std::uint64_t len_bytes) {
  if (which == 0) {
    if (!m.owned_primary.empty()) {
      return std::vector<std::byte>(m.owned_primary.begin() + static_cast<std::ptrdiff_t>(off_bytes),
                                    m.owned_primary.begin() + static_cast<std::ptrdiff_t>(off_bytes + len_bytes));
    }
    if (const std::byte* mp = m.st_primary.file->tensor_mapped_ptr(*m.st_primary.tensor)) {
      return std::vector<std::byte>(mp + off_bytes, mp + off_bytes + len_bytes);
    }
    std::vector<std::byte> buf(len_bytes);
    m.st_primary.file->read_range(m.st_primary.tensor->offset + off_bytes, len_bytes, buf.data());
    return buf;
  }
  if (which == 1) {
    if (!m.owned_scale.empty()) {
      return std::vector<std::byte>(m.owned_scale.begin() + static_cast<std::ptrdiff_t>(off_bytes),
                                    m.owned_scale.begin() + static_cast<std::ptrdiff_t>(off_bytes + len_bytes));
    }
    std::vector<std::byte> buf(len_bytes);
    m.st_scale.file->read_range(m.st_scale.tensor->offset + off_bytes, len_bytes, buf.data());
    return buf;
  }
  if (!m.owned_offset.empty()) {
    return std::vector<std::byte>(m.owned_offset.begin() + static_cast<std::ptrdiff_t>(off_bytes),
                                  m.owned_offset.begin() + static_cast<std::ptrdiff_t>(off_bytes + len_bytes));
  }
  std::vector<std::byte> buf(len_bytes);
  m.st_offset.file->read_range(m.st_offset.tensor->offset + off_bytes, len_bytes, buf.data());
  return buf;
}

}  // namespace

float f16_bits_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t s = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t e = (h >> 10) & 0x1Fu;
  const std::uint32_t m = h & 0x3FFu;
  std::uint32_t bits = 0;
  if (e == 0) {
    if (m == 0) {
      bits = s;
    } else {
      const float f = float(m) * 0x1p-24f;
      bits = std::bit_cast<std::uint32_t>(f) | s;
    }
  } else if (e == 31) {
    bits = s | 0x7F800000u | (m << 13);
  } else {
    bits = s | ((e + 112u) << 23) | (m << 13);
  }
  return std::bit_cast<float>(bits);
}

std::uint16_t f32_to_f16_bits(float v) noexcept {
  const std::uint32_t x = std::bit_cast<std::uint32_t>(v);
  const std::uint16_t s = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
  const int e = static_cast<int>((x >> 23) & 0xFFu) - 127;
  const std::uint32_t m = x & 0x7FFFFFu;
  if (e == 128) {
    return static_cast<std::uint16_t>(s | 0x7C00u | (m ? 0x0200u : 0u));
  }
  if (e > 15) return static_cast<std::uint16_t>(s | 0x7BFFu);
  if (e < -24) return s;
  if (e < -14) {
    const std::uint32_t sig = (m | 0x800000u) >> static_cast<unsigned>(-14 - e);
    const std::uint32_t rounded = (sig + 0x1000u + ((sig >> 13) & 1u)) >> 13;
    return static_cast<std::uint16_t>(s | rounded);
  }
  const std::uint32_t exp_h = static_cast<std::uint32_t>(e + 15);
  const std::uint32_t mant_h = (m + 0x0FFFu + ((m >> 13) & 1u)) >> 13;
  if (mant_h == 0x400u) {
    return static_cast<std::uint16_t>(s | ((exp_h + 1u) << 10));
  }
  return static_cast<std::uint16_t>(s | (exp_h << 10) | (mant_h & 0x3FFu));
}

float bf16_bits_to_f32(std::uint16_t h) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
}

std::uint16_t f32_to_bf16_bits(float v) noexcept {
  const std::uint32_t x = std::bit_cast<std::uint32_t>(v);
  if ((x & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<std::uint16_t>((x >> 16) | 0x0040u);
  const std::uint32_t lsb = (x >> 16) & 1u;
  return static_cast<std::uint16_t>((x + 0x7FFFu + lsb) >> 16);
}

float fp8_e4m3fn_to_f32(std::uint8_t b) noexcept {
  const bool neg = (b & 0x80u) != 0u;
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;  // NaN -> fail-safe 0
  const float mag = (e == 0) ? std::ldexp(float(m) / 8.0f, -6) : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
  return neg ? -mag : mag;
}

void dequant_matrix_rows_f32(const QuantMatrixView& m, int row_begin, int row_count, float* out_f32) {
  if (!m.valid() || row_begin < 0 || row_count < 0 || row_begin + row_count > m.rows) {
    throw std::out_of_range("dequant_matrix_rows_f32: invalid row slice");
  }
  if (row_count == 0) return;

  const std::size_t cols = static_cast<std::size_t>(m.cols);
  switch (m.encoding) {
    case MatrixEncoding::GgufRaw: {
      const std::size_t row_bytes = ingine::ggml_row_bytes(m.ggml_type, m.cols);
      const std::byte* base = m.raw_ptr ? m.raw_ptr : m.owned_primary.data();
      for (int r = 0; r < row_count; ++r) {
        const std::byte* src = base + static_cast<std::size_t>(row_begin + r) * row_bytes;
        ingine::ggml_dequantize(m.ggml_type, src, m.cols, out_f32 + static_cast<std::size_t>(r) * cols);
      }
      return;
    }
    case MatrixEncoding::F32: {
      const std::uint64_t off = static_cast<std::uint64_t>(row_begin) * cols * 4u;
      const std::uint64_t bytes = static_cast<std::uint64_t>(row_count) * cols * 4u;
      const auto raw = read_slice_from_view(m, 0, off, bytes);
      std::memcpy(out_f32, raw.data(), bytes);
      return;
    }
    case MatrixEncoding::BF16: {
      const std::uint64_t off = static_cast<std::uint64_t>(row_begin) * cols * 2u;
      const std::uint64_t bytes = static_cast<std::uint64_t>(row_count) * cols * 2u;
      const auto raw = read_slice_from_view(m, 0, off, bytes);
      const std::size_t n = static_cast<std::size_t>(row_count) * cols;
      for (std::size_t i = 0; i < n; ++i) out_f32[i] = bf16_bits_to_f32(rd16(raw.data() + 2u * i));
      return;
    }
    case MatrixEncoding::F16: {
      const std::uint64_t off = static_cast<std::uint64_t>(row_begin) * cols * 2u;
      const std::uint64_t bytes = static_cast<std::uint64_t>(row_count) * cols * 2u;
      const auto raw = read_slice_from_view(m, 0, off, bytes);
      const std::size_t n = static_cast<std::size_t>(row_count) * cols;
      for (std::size_t i = 0; i < n; ++i) out_f32[i] = f16_bits_to_f32(rd16(raw.data() + 2u * i));
      return;
    }
    case MatrixEncoding::FractionalQ4:
    case MatrixEncoding::Int4Affine32: {
      const int gs = m.group_size;
      const int ng = m.cols / gs;
      const auto packed = read_slice_from_view(m, 0, static_cast<std::uint64_t>(row_begin) * (cols / 2u),
                                               static_cast<std::uint64_t>(row_count) * (cols / 2u));
      const auto scales = read_slice_from_view(m, 1, static_cast<std::uint64_t>(row_begin) * ng * 2u,
                                               static_cast<std::uint64_t>(row_count) * ng * 2u);
      const auto offsets = read_slice_from_view(m, 2, static_cast<std::uint64_t>(row_begin) * ng * 2u,
                                                static_cast<std::uint64_t>(row_count) * ng * 2u);
      const bool is_frac = (m.encoding == MatrixEncoding::FractionalQ4);
      for (int r = 0; r < row_count; ++r) {
        const auto* p_row = reinterpret_cast<const std::uint8_t*>(packed.data()) + static_cast<std::size_t>(r) * (cols / 2u);
        const std::byte* s_row = scales.data() + static_cast<std::size_t>(r) * ng * 2u;
        const std::byte* o_row = offsets.data() + static_cast<std::size_t>(r) * ng * 2u;
        float* dst = out_f32 + static_cast<std::size_t>(r) * cols;
        for (int g = 0; g < ng; ++g) {
          const float sc = f16_bits_to_f32(rd16(s_row + 2u * g));
          const float ov = f16_bits_to_f32(rd16(o_row + 2u * g));
          const int c0 = g * gs;
          for (int k = 0; k < gs; k += 2) {
            const std::uint8_t byte = p_row[(c0 + k) / 2];
            const float q0 = float(byte & 0x0Fu);
            const float q1 = float(byte >> 4);
            if (is_frac) {
              // Exact QAD fractional_q4: (q + offset) * scale, rounded through BF16 per packed_quant_config.json
              dst[c0 + k] = bf16_bits_to_f32(f32_to_bf16_bits((q0 + ov) * sc));
              dst[c0 + k + 1] = bf16_bits_to_f32(f32_to_bf16_bits((q1 + ov) * sc));
            } else {
              // Vision PTQ int4_affine: q * scale + min
              dst[c0 + k] = bf16_bits_to_f32(f32_to_bf16_bits(q0 * sc + ov));
              dst[c0 + k + 1] = bf16_bits_to_f32(f32_to_bf16_bits(q1 * sc + ov));
            }
          }
        }
      }
      return;
    }
    case MatrixEncoding::Int8Sym32: {
      const int gs = 32;
      const int ng = m.cols / gs;
      const auto w = read_slice_from_view(m, 0, static_cast<std::uint64_t>(row_begin) * cols,
                                          static_cast<std::uint64_t>(row_count) * cols);
      const auto scales = read_slice_from_view(m, 1, static_cast<std::uint64_t>(row_begin) * ng * 2u,
                                               static_cast<std::uint64_t>(row_count) * ng * 2u);
      for (int r = 0; r < row_count; ++r) {
        const auto* w_row = reinterpret_cast<const std::int8_t*>(w.data()) + static_cast<std::size_t>(r) * cols;
        const std::byte* s_row = scales.data() + static_cast<std::size_t>(r) * ng * 2u;
        float* dst = out_f32 + static_cast<std::size_t>(r) * cols;
        for (int g = 0; g < ng; ++g) {
          const float sc = f16_bits_to_f32(rd16(s_row + 2u * g));
          for (int k = 0; k < gs; ++k) {
            dst[g * gs + k] = bf16_bits_to_f32(f32_to_bf16_bits(float(w_row[g * gs + k]) * sc));
          }
        }
      }
      return;
    }
    case MatrixEncoding::Nvfp4: {
      const int gs = 16;
      const int ng = m.cols / gs;
      const auto packed = read_slice_from_view(m, 0, static_cast<std::uint64_t>(row_begin) * (cols / 2u),
                                               static_cast<std::uint64_t>(row_count) * (cols / 2u));
      const auto scales = read_slice_from_view(m, 1, static_cast<std::uint64_t>(row_begin) * ng,
                                               static_cast<std::uint64_t>(row_count) * ng);
      float global_scale = 1.0f;
      if (m.st_offset || !m.owned_offset.empty()) {
        const auto s2 = read_slice_from_view(m, 2, 0, 4);
        global_scale = rd_f32(s2.data());
      }
      for (int r = 0; r < row_count; ++r) {
        const auto* p_row = reinterpret_cast<const std::uint8_t*>(packed.data()) + static_cast<std::size_t>(r) * (cols / 2u);
        const auto* s_row = reinterpret_cast<const std::uint8_t*>(scales.data()) + static_cast<std::size_t>(r) * ng;
        float* dst = out_f32 + static_cast<std::size_t>(r) * cols;
        for (int g = 0; g < ng; ++g) {
          const float sc = fp8_e4m3fn_to_f32(s_row[g]) * global_scale;
          const int c0 = g * gs;
          for (int k = 0; k < gs; k += 2) {
            const std::uint8_t byte = p_row[(c0 + k) / 2];
            dst[c0 + k] = kE2M1[byte & 0x0Fu] * sc;
            dst[c0 + k + 1] = kE2M1[byte >> 4] * sc;
          }
        }
      }
      return;
    }
    default:
      throw std::runtime_error("dequant_matrix_rows_f32: unsupported matrix encoding");
  }
}

std::vector<float> dequant_matrix_f32(const QuantMatrixView& m) {
  std::vector<float> out(static_cast<std::size_t>(m.rows) * static_cast<std::size_t>(m.cols), 0.0f);
  dequant_matrix_rows_f32(m, 0, m.rows, out.data());
  return out;
}

MuseGlimmerWeights MuseGlimmerWeights::load(const std::filesystem::path& model_path, bool run_kurtosis_preflight) {
  MuseGlimmerWeights w;
  std::filesystem::path gguf_path;
  if (std::filesystem::is_regular_file(model_path) && model_path.extension() == ".gguf") {
    gguf_path = model_path;
  } else if (std::filesystem::is_directory(model_path) && !std::filesystem::exists(model_path / "config.json")) {
    for (const auto& entry : std::filesystem::directory_iterator(model_path)) {
      if (!entry.is_regular_file() || entry.path().extension() != ".gguf") continue;
      const std::string fn = entry.path().filename().string();
      if (fn.rfind("dflash", 0) == 0 || fn.rfind("mmproj", 0) == 0) continue;
      gguf_path = entry.path();
      break;
    }
  }

  if (!gguf_path.empty()) {
    w.gguf = std::make_unique<ingine::GgufFile>(gguf_path);
    w.config = load_muse_glimmer_config_from_gguf(*w.gguf);
    w.preflight.format = WeightFormat::Gguf;
    w.preflight.gguf_version = static_cast<int>(w.gguf->version());
    w.preflight.weight_mib = double(std::filesystem::file_size(gguf_path)) / (1024.0 * 1024.0);

    std::vector<double> kurts, p999s;
    int sampled = 0;
    for (const auto& t : w.gguf->tensors()) {
      w.preflight.quant_mix[ingine::ggml_type_name(t.type)] += 1;
      if (run_kurtosis_preflight && t.type == ingine::GgmlType::Q4_K && t.name.rfind("blk.", 0) == 0 &&
          (sampled % 8 == 0)) {
        const std::size_t nb = static_cast<std::size_t>(t.bytes / 144u);
        std::vector<double> eff;
        eff.reserve(nb * 8u);
        const auto* raw = reinterpret_cast<const std::uint8_t*>(t.data);
        for (std::size_t bi = 0; bi < nb; ++bi) {
          const std::uint8_t* blk = raw + bi * 144u;
          const double d = double(f16_bits_to_f32(rd16(reinterpret_cast<const std::byte*>(blk))));
          std::uint8_t sc[8];
          unpack_q4k_scales(blk + 4, sc);
          for (int j = 0; j < 8; ++j) eff.push_back(std::abs(d * double(sc[j])));
        }
        if (const auto m = scale_dist_metrics(eff); m.has_value()) {
          kurts.push_back(m->first);
          p999s.push_back(m->second);
        }
      }
      if (t.type == ingine::GgmlType::Q4_K && t.name.rfind("blk.", 0) == 0) ++sampled;
    }
    if (!kurts.empty()) {
      w.preflight.median_eff_kurtosis = std::round(median_of(kurts) * 10000.0) / 10000.0;
      w.preflight.p999_over_med = std::round(median_of(p999s) * 10000.0) / 10000.0;
    }
    const std::string desc = w.gguf->get_string("general.description").value_or("");
    if (w.preflight.quant_mix.count("Q4_K") == 0 && w.preflight.quant_mix.count("Q4_1") == 0) {
      w.preflight.regime = w.preflight.quant_mix.count("BF16") ? QuantRegime::Bf16 : QuantRegime::Unknown;
    } else if (desc.find("quantization-aware") != std::string::npos ||
               (w.preflight.median_eff_kurtosis && *w.preflight.median_eff_kurtosis >= 10.0)) {
      w.preflight.regime = QuantRegime::Qad;
      w.preflight.warnings.push_back(
          "QAD heavy-tailed superblock scales detected: preserve gs=256 grid; do NOT re-quantize to gs=32/64");
    } else {
      w.preflight.regime = QuantRegime::Ptq;
    }

    w.token_embd = make_gguf_matrix(w.gguf->at("token_embd.weight"));
    w.lm_head = make_gguf_matrix(w.gguf->at("output.weight"));
    w.output_norm = read_gguf_1d_f32(w.gguf->at("output_norm.weight"));
    w.layers.resize(static_cast<std::size_t>(w.config.num_hidden_layers));
    for (int il = 0; il < w.config.num_hidden_layers; ++il) {
      auto& L = w.layers[static_cast<std::size_t>(il)];
      const std::string b = "blk." + std::to_string(il) + ".";
      L.attn_norm = read_gguf_1d_f32(w.gguf->at(b + "attn_norm.weight"));
      L.attn_post_norm = read_gguf_1d_f32(w.gguf->at(b + "post_attention_norm.weight"));
      L.attn_q_norm = read_gguf_1d_f32(w.gguf->at(b + "attn_q_norm.weight"));
      L.attn_k_norm = read_gguf_1d_f32(w.gguf->at(b + "attn_k_norm.weight"));
      L.ffn_norm = read_gguf_1d_f32(w.gguf->at(b + "ffn_norm.weight"));
      L.ffn_post_norm = read_gguf_1d_f32(w.gguf->at(b + "post_ffw_norm.weight"));
      L.wq = make_gguf_matrix(w.gguf->at(b + "attn_q.weight"));
      L.wk = make_gguf_matrix(w.gguf->at(b + "attn_k.weight"));
      L.wv = make_gguf_matrix(w.gguf->at(b + "attn_v.weight"));
      L.wgate = make_gguf_matrix(w.gguf->at(b + "attn_gate.weight"));
      L.wo = make_gguf_matrix(w.gguf->at(b + "attn_output.weight"));
      L.ffn_gate = make_gguf_matrix(w.gguf->at(b + "ffn_gate.weight"));
      L.ffn_up = make_gguf_matrix(w.gguf->at(b + "ffn_up.weight"));
      L.ffn_down = make_gguf_matrix(w.gguf->at(b + "ffn_down.weight"));
    }
    return w;
  }

  // HF Safetensors / INGPACK1 directory
  w.config = load_muse_glimmer_config_from_hf(model_path);
  w.safetensors = std::make_unique<ingine::SafetensorsModel>(model_path);
  std::uint64_t total_bytes = 0;
  for (const auto& f : w.safetensors->files()) {
    total_bytes += f->file_size();
    for (const auto& t : f->tensors()) w.preflight.quant_mix[t.dtype] += 1;
  }
  w.preflight.weight_mib = double(total_bytes) / (1024.0 * 1024.0);
  if (w.safetensors->is_weight_pack()) {
    w.preflight.format = WeightFormat::Ingpack1;
    w.preflight.regime = QuantRegime::Qad;
  } else if (std::filesystem::exists(model_path / "packed_quant_config.json")) {
    w.preflight.format = WeightFormat::FractionalQ4;
    w.preflight.regime = QuantRegime::Qad;
    w.preflight.warnings.push_back("QAD fractional_q4 gs=256 exact checkpoint: preserving native gs=256 grid");
  } else if (std::filesystem::exists(model_path / "hf_quant_config.json")) {
    w.preflight.format = WeightFormat::Nvfp4;
    w.preflight.regime = std::filesystem::exists(model_path / "qat_quantization_spec.json") ? QuantRegime::Qad
                                                                                            : QuantRegime::Ptq;
  } else {
    w.preflight.format = WeightFormat::Bf16;
    w.preflight.regime = QuantRegime::Bf16;
  }

  const std::string lm = w.safetensors->contains("model.language_model.norm.weight") ? "model.language_model." : "model.";
  w.token_embd = make_st_matrix(*w.safetensors, lm + "embed_tokens");
  w.lm_head = make_st_matrix(*w.safetensors, "lm_head");
  // Final model.language_model.norm.weight is plain RMSNorm (weight directly, NOT 1+weight; verified identical to GGUF output_norm).
  w.output_norm = read_st_1d_f32(*w.safetensors, lm + "norm.weight", false);

  w.layers.resize(static_cast<std::size_t>(w.config.num_hidden_layers));
  for (int il = 0; il < w.config.num_hidden_layers; ++il) {
    auto& L = w.layers[static_cast<std::size_t>(il)];
    const std::string p = lm + "layers." + std::to_string(il) + ".";
    L.attn_norm = read_st_1d_f32(*w.safetensors, p + "input_layernorm.weight", w.config.norm_add_one);
    L.attn_post_norm = read_st_1d_f32(*w.safetensors, p + "post_attention_layernorm.weight", w.config.norm_add_one);
    L.ffn_norm = read_st_1d_f32(*w.safetensors, p + "pre_feedforward_layernorm.weight", w.config.norm_add_one);
    L.ffn_post_norm = read_st_1d_f32(*w.safetensors, p + "post_feedforward_layernorm.weight", w.config.norm_add_one);
    L.attn_q_norm.assign(static_cast<std::size_t>(w.config.head_dim), w.config.qk_scale_factor);
    L.attn_k_norm.assign(static_cast<std::size_t>(w.config.head_dim), 1.0f);
    L.wq = make_st_matrix(*w.safetensors, p + "self_attn.q_proj");
    L.wk = make_st_matrix(*w.safetensors, p + "self_attn.k_proj");
    L.wv = make_st_matrix(*w.safetensors, p + "self_attn.v_proj");
    L.wgate = make_st_matrix(*w.safetensors, p + "self_attn.gate_proj");
    L.wo = make_st_matrix(*w.safetensors, p + "self_attn.o_proj");
    L.ffn_gate = make_st_matrix(*w.safetensors, p + "mlp.gate_proj");
    L.ffn_up = make_st_matrix(*w.safetensors, p + "mlp.up_proj");
    L.ffn_down = make_st_matrix(*w.safetensors, p + "mlp.down_proj");
  }
  return w;
}

MuseGlimmerDFlash2Weights MuseGlimmerDFlash2Weights::load(const std::filesystem::path& drafter_path,
                                                          const MuseGlimmerConfig& target_cfg) {
  MuseGlimmerDFlash2Weights d;
  if (std::filesystem::is_regular_file(drafter_path) && drafter_path.extension() == ".gguf") {
    d.gguf = std::make_unique<ingine::GgufFile>(drafter_path);
    d.config = load_dflash2_config_from_gguf(*d.gguf);
    d.config.vocab_size = target_cfg.vocab_size;
    d.weight_mib = double(std::filesystem::file_size(drafter_path)) / (1024.0 * 1024.0);

    d.fc = make_gguf_matrix(d.gguf->at("fc.weight"));
    d.hidden_norm = read_gguf_1d_f32(d.gguf->at("enc.output_norm.weight"));
    d.output_norm = read_gguf_1d_f32(d.gguf->at("output_norm.weight"));
    d.selector_hidden = make_gguf_matrix(d.gguf->at("selector_hidden.weight"));
    d.selector_predecessor = make_gguf_matrix(d.gguf->at("selector_predecessor.weight"));
    d.selector_successor = make_gguf_matrix(d.gguf->at("selector_successor.weight"));
    d.layers.resize(static_cast<std::size_t>(d.config.num_hidden_layers));
    for (int il = 0; il < d.config.num_hidden_layers; ++il) {
      auto& L = d.layers[static_cast<std::size_t>(il)];
      const std::string b = "blk." + std::to_string(il) + ".";
      L.attn_norm = read_gguf_1d_f32(d.gguf->at(b + "attn_norm.weight"));
      L.attn_q_norm = read_gguf_1d_f32(d.gguf->at(b + "attn_q_norm.weight"));
      L.attn_k_norm = read_gguf_1d_f32(d.gguf->at(b + "attn_k_norm.weight"));
      L.ffn_norm = read_gguf_1d_f32(d.gguf->at(b + "ffn_norm.weight"));
      L.attn_conv_base = read_gguf_1d_f32(d.gguf->at(b + "attn_conv_base"));
      L.ffn_conv_base = read_gguf_1d_f32(d.gguf->at(b + "ffn_conv_base"));
      L.attn_conv_proj = make_gguf_matrix(d.gguf->at(b + "attn_conv_proj.weight"));
      L.ffn_conv_proj = make_gguf_matrix(d.gguf->at(b + "ffn_conv_proj.weight"));
      L.wq = make_gguf_matrix(d.gguf->at(b + "attn_q.weight"));
      L.wk = make_gguf_matrix(d.gguf->at(b + "attn_k.weight"));
      L.wv = make_gguf_matrix(d.gguf->at(b + "attn_v.weight"));
      L.wo = make_gguf_matrix(d.gguf->at(b + "attn_output.weight"));
      L.ffn_gate = make_gguf_matrix(d.gguf->at(b + "ffn_gate.weight"));
      L.ffn_up = make_gguf_matrix(d.gguf->at(b + "ffn_up.weight"));
      L.ffn_down = make_gguf_matrix(d.gguf->at(b + "ffn_down.weight"));
    }
    return d;
  }

  d.config = load_dflash2_config_from_hf(drafter_path);
  d.safetensors = std::make_unique<ingine::SafetensorsModel>(drafter_path);
  std::uint64_t total_bytes = 0;
  for (const auto& f : d.safetensors->files()) total_bytes += f->file_size();
  d.weight_mib = double(total_bytes) / (1024.0 * 1024.0);

  d.fc = make_st_matrix(*d.safetensors, "fc");
  d.hidden_norm = read_st_1d_f32(*d.safetensors, "hidden_norm.weight", false);
  d.output_norm = read_st_1d_f32(*d.safetensors, "norm.weight", false);
  d.selector_hidden = make_st_matrix(*d.safetensors, "candidate_selector.hidden_projection");
  // Codebooks are stored without ".weight" suffix in HF DFlash2 safetensors
  auto load_codebook = [&](const std::string& name) {
    const auto ref = d.safetensors->at(name);
    QuantMatrixView mv;
    mv.rows = static_cast<int>(ref->shape[0]);
    mv.cols = static_cast<int>(ref->shape[1]);
    mv.st_primary = ref;
    mv.owned_primary = d.safetensors->read(name);
    mv.encoding = (ref->dtype == "BF16") ? MatrixEncoding::BF16
                  : (ref->dtype == "F16") ? MatrixEncoding::F16 : MatrixEncoding::F32;
    return mv;
  };
  d.selector_predecessor = load_codebook("candidate_selector.predecessor_codebook");
  d.selector_successor = load_codebook("candidate_selector.successor_codebook");
  d.layers.resize(static_cast<std::size_t>(d.config.num_hidden_layers));
  for (int il = 0; il < d.config.num_hidden_layers; ++il) {
    auto& L = d.layers[static_cast<std::size_t>(il)];
    const std::string p = "layers." + std::to_string(il) + ".";
    L.attn_norm = read_st_1d_f32(*d.safetensors, p + "input_layernorm.weight", false);
    L.attn_q_norm = read_st_1d_f32(*d.safetensors, p + "self_attn.q_norm.weight", false);
    L.attn_k_norm = read_st_1d_f32(*d.safetensors, p + "self_attn.k_norm.weight", false);
    L.ffn_norm = read_st_1d_f32(*d.safetensors, p + "post_attention_layernorm.weight", false);
    L.attn_conv_base = read_st_1d_f32(*d.safetensors, p + "attention_conv.base_kernel", false);
    L.ffn_conv_base = read_st_1d_f32(*d.safetensors, p + "mlp_conv.base_kernel", false);
    L.attn_conv_proj = make_st_matrix(*d.safetensors, p + "attention_conv.kernel_projection");
    L.ffn_conv_proj = make_st_matrix(*d.safetensors, p + "mlp_conv.kernel_projection");
    L.wq = make_st_matrix(*d.safetensors, p + "self_attn.q_proj");
    L.wk = make_st_matrix(*d.safetensors, p + "self_attn.k_proj");
    L.wv = make_st_matrix(*d.safetensors, p + "self_attn.v_proj");
    L.wo = make_st_matrix(*d.safetensors, p + "self_attn.o_proj");
    L.ffn_gate = make_st_matrix(*d.safetensors, p + "mlp.gate_proj");
    L.ffn_up = make_st_matrix(*d.safetensors, p + "mlp.up_proj");
    L.ffn_down = make_st_matrix(*d.safetensors, p + "mlp.down_proj");
  }
  return d;
}

MuseGlimmerVisionWeights MuseGlimmerVisionWeights::load(const std::filesystem::path& mmproj_or_dir) {
  MuseGlimmerVisionWeights v;
  if (std::filesystem::is_regular_file(mmproj_or_dir) && mmproj_or_dir.extension() == ".gguf") {
    v.gguf = std::make_unique<ingine::GgufFile>(mmproj_or_dir);
    v.config = load_vision_config_from_gguf(*v.gguf);
    v.weight_mib = double(std::filesystem::file_size(mmproj_or_dir)) / (1024.0 * 1024.0);
    v.patch_embd_0 = read_gguf_1d_f32(v.gguf->at("v.patch_embd.weight"));
    if (const auto* p1 = v.gguf->find("v.patch_embd.weight.1")) v.patch_embd_1 = read_gguf_1d_f32(*p1);
    if (const auto* pb = v.gguf->find("v.patch_embd.bias")) v.patch_embd_bias = read_gguf_1d_f32(*pb);
    v.pre_ln_w = read_gguf_1d_f32(v.gguf->at("v.pre_ln.weight"));
    v.pre_ln_b = read_gguf_1d_f32(v.gguf->at("v.pre_ln.bias"));
    if (const auto* pw = v.gguf->find("v.post_ln.weight")) v.post_ln_w = read_gguf_1d_f32(*pw);
    if (const auto* pb = v.gguf->find("v.post_ln.bias")) v.post_ln_b = read_gguf_1d_f32(*pb);
    v.pos_embd = read_gguf_1d_f32(v.gguf->at("v.position_embd.weight"));

    v.layers.resize(static_cast<std::size_t>(v.config.num_hidden_layers));
    for (int il = 0; il < v.config.num_hidden_layers; ++il) {
      auto& L = v.layers[static_cast<std::size_t>(il)];
      const std::string b = "v.blk." + std::to_string(il) + ".";
      L.ln1_w = read_gguf_1d_f32(v.gguf->at(b + "ln1.weight"));
      L.ln1_b = read_gguf_1d_f32(v.gguf->at(b + "ln1.bias"));
      L.ln2_w = read_gguf_1d_f32(v.gguf->at(b + "ln2.weight"));
      L.ln2_b = read_gguf_1d_f32(v.gguf->at(b + "ln2.bias"));
      L.wq = make_gguf_matrix(v.gguf->at(b + "attn_q.weight"));
      L.wk = make_gguf_matrix(v.gguf->at(b + "attn_k.weight"));
      L.wv = make_gguf_matrix(v.gguf->at(b + "attn_v.weight"));
      L.wo = make_gguf_matrix(v.gguf->at(b + "attn_out.weight"));
      L.bq = read_gguf_1d_f32(v.gguf->at(b + "attn_q.bias"));
      L.bk = read_gguf_1d_f32(v.gguf->at(b + "attn_k.bias"));
      L.bv = read_gguf_1d_f32(v.gguf->at(b + "attn_v.bias"));
      L.bo = read_gguf_1d_f32(v.gguf->at(b + "attn_out.bias"));
      L.fc1 = make_gguf_matrix(v.gguf->at(b + "ffn_up.weight"));
      L.fc2 = make_gguf_matrix(v.gguf->at(b + "ffn_down.weight"));
      L.bfc1 = read_gguf_1d_f32(v.gguf->at(b + "ffn_up.bias"));
      L.bfc2 = read_gguf_1d_f32(v.gguf->at(b + "ffn_down.bias"));
    }
    v.mm0 = make_gguf_matrix(v.gguf->at("mm.0.weight"));
    v.mm1 = make_gguf_matrix(v.gguf->at("mm.1.weight"));
    v.mm2 = make_gguf_matrix(v.gguf->at("mm.2.weight"));
    return v;
  }

  // HF directory (shard 4 holds vision_tower + vision_adapter + vision_projection)
  v.config = load_vision_config_from_hf(mmproj_or_dir);
  v.safetensors = std::make_unique<ingine::SafetensorsModel>(mmproj_or_dir);
  v.pre_ln_w = read_st_1d_f32(*v.safetensors, "model.vision_tower.ln_pre.weight", false);
  v.pre_ln_b = read_st_1d_f32(*v.safetensors, "model.vision_tower.ln_pre.bias", false);
  if (v.safetensors->contains("model.vision_tower.ln_post.weight")) {
    v.post_ln_w = read_st_1d_f32(*v.safetensors, "model.vision_tower.ln_post.weight", false);
    v.post_ln_b = read_st_1d_f32(*v.safetensors, "model.vision_tower.ln_post.bias", false);
  }
  if (v.safetensors->contains("model.vision_tower.patch_embedder.patch_embedding.weight")) {
    const auto pe = read_st_1d_f32(*v.safetensors, "model.vision_tower.patch_embedder.patch_embedding.weight", false);
    // [H, 3, temporal_patch_size=2, P, P] or [H, 3, P, P]
    const std::size_t frame_el =
        static_cast<std::size_t>(v.config.hidden_size) * 3u * static_cast<std::size_t>(v.config.patch_size) *
        static_cast<std::size_t>(v.config.patch_size);
    if (pe.size() == 2u * frame_el) {
      v.patch_embd_0.resize(frame_el);
      v.patch_embd_1.resize(frame_el);
      const std::size_t pp = static_cast<std::size_t>(v.config.patch_size) * static_cast<std::size_t>(v.config.patch_size);
      for (int h = 0; h < v.config.hidden_size; ++h) {
        for (int c = 0; c < 3; ++c) {
          const std::size_t dst_off = (static_cast<std::size_t>(h) * 3u + static_cast<std::size_t>(c)) * pp;
          const std::size_t src_off0 = ((static_cast<std::size_t>(h) * 3u + static_cast<std::size_t>(c)) * 2u + 0u) * pp;
          const std::size_t src_off1 = ((static_cast<std::size_t>(h) * 3u + static_cast<std::size_t>(c)) * 2u + 1u) * pp;
          std::memcpy(v.patch_embd_0.data() + dst_off, pe.data() + src_off0, pp * sizeof(float));
          std::memcpy(v.patch_embd_1.data() + dst_off, pe.data() + src_off1, pp * sizeof(float));
        }
      }
    } else {
      v.patch_embd_0 = pe;
    }
  }
  const std::string pos_key = v.safetensors->contains("model.vision_tower.patch_embedder.position_embedding_table.weight")
                                  ? "model.vision_tower.patch_embedder.position_embedding_table.weight"
                                  : "model.vision_tower.patch_embedder.position_embedding.weight";
  v.pos_embd = read_st_1d_f32(*v.safetensors, pos_key, false);
  v.layers.resize(static_cast<std::size_t>(v.config.num_hidden_layers));
  for (int il = 0; il < v.config.num_hidden_layers; ++il) {
    auto& L = v.layers[static_cast<std::size_t>(il)];
    const std::string p = "model.vision_tower.layers." + std::to_string(il) + ".";
    L.ln1_w = read_st_1d_f32(*v.safetensors, p + "norm1.weight", false);
    L.ln1_b = read_st_1d_f32(*v.safetensors, p + "norm1.bias", false);
    L.ln2_w = read_st_1d_f32(*v.safetensors, p + "norm2.weight", false);
    L.ln2_b = read_st_1d_f32(*v.safetensors, p + "norm2.bias", false);
    L.wq = make_st_matrix(*v.safetensors, p + "attn.q_proj");
    L.wk = make_st_matrix(*v.safetensors, p + "attn.k_proj");
    L.wv = make_st_matrix(*v.safetensors, p + "attn.v_proj");
    L.wo = make_st_matrix(*v.safetensors, p + "attn.proj");
    L.bq = read_st_1d_f32(*v.safetensors, p + "attn.q_proj.bias", false);
    L.bk = read_st_1d_f32(*v.safetensors, p + "attn.k_proj.bias", false);
    L.bv = read_st_1d_f32(*v.safetensors, p + "attn.v_proj.bias", false);
    L.bo = read_st_1d_f32(*v.safetensors, p + "attn.proj.bias", false);
    L.fc1 = make_st_matrix(*v.safetensors, p + "mlp.fc1");
    L.fc2 = make_st_matrix(*v.safetensors, p + "mlp.fc2");
    L.bfc1 = read_st_1d_f32(*v.safetensors, p + "mlp.fc1.bias", false);
    L.bfc2 = read_st_1d_f32(*v.safetensors, p + "mlp.fc2.bias", false);
  }
  v.mm0 = make_st_matrix(*v.safetensors, "model.vision_adapter.fc1");
  v.mm1 = make_st_matrix(*v.safetensors, "model.vision_adapter.fc2");
  v.mm2 = make_st_matrix(*v.safetensors, "model.vision_projection");
  return v;
}

}  // namespace ingine::backends::muse_glimmer
