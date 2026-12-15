#include "glm5/glm5_safetensors.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>

namespace ingine::glm5 {
namespace {

std::uint64_t align_up_32(std::uint64_t v) noexcept { return (v + 31ull) & ~31ull; }

std::uint64_t dtype_elem_bytes(std::string_view dt) {
  if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
  if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
  if (dt == "U8" || dt == "I8" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1;
  if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
  throw std::invalid_argument("Glm5SafetensorsSet: unsupported safetensors dtype '" + std::string(dt) + "'");
}

void pread_exact(int fd, std::uint64_t offset, std::uint64_t nbytes, void* dst, const std::string& what) {
  auto* out = static_cast<std::uint8_t*>(dst);
  std::uint64_t done = 0;
  while (done < nbytes) {
    const ssize_t n = ::pread(fd, out + done, static_cast<std::size_t>(nbytes - done),
                              static_cast<off_t>(offset + done));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      throw std::runtime_error("Glm5SafetensorsSet: pread failed for " + what);
    }
    done += static_cast<std::uint64_t>(n);
  }
}

bool stat_fd(int fd, Glm5StShardInfo& info) noexcept {
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return false;
  info.file_size = static_cast<std::uint64_t>(st.st_size);
  info.dev = static_cast<std::uint64_t>(st.st_dev);
  info.ino = static_cast<std::uint64_t>(st.st_ino);
  info.mtime_sec = static_cast<std::int64_t>(st.st_mtim.tv_sec);
  info.mtime_nsec = static_cast<std::int64_t>(st.st_mtim.tv_nsec);
  info.ctime_sec = static_cast<std::int64_t>(st.st_ctim.tv_sec);
  info.ctime_nsec = static_cast<std::int64_t>(st.st_ctim.tv_nsec);
  return true;
}

bool stat_matches(const Glm5StShardInfo& info) noexcept {
  struct stat st {};
  if (::stat(info.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
  return static_cast<std::uint64_t>(st.st_size) == info.file_size &&
         static_cast<std::uint64_t>(st.st_dev) == info.dev &&
         static_cast<std::uint64_t>(st.st_ino) == info.ino &&
         static_cast<std::int64_t>(st.st_mtim.tv_sec) == info.mtime_sec &&
         static_cast<std::int64_t>(st.st_mtim.tv_nsec) == info.mtime_nsec &&
         static_cast<std::int64_t>(st.st_ctim.tv_sec) == info.ctime_sec &&
         static_cast<std::int64_t>(st.st_ctim.tv_nsec) == info.ctime_nsec;
}

std::array<std::uint8_t, 32> compute_st_manifest_sha256(
    const std::vector<std::pair<std::string, std::array<std::uint8_t, 32>>>& sorted_digests) {
  std::vector<std::uint8_t> buf;
  for (const auto& [fname, dig] : sorted_digests) {
    buf.insert(buf.end(), fname.begin(), fname.end());
    buf.push_back(0u);
    buf.insert(buf.end(), dig.begin(), dig.end());
  }
  return sha256_bytes(buf.data(), buf.size());
}

void check_shape_eq(const Glm5StTensorEntry& t, const std::vector<std::uint64_t>& expected) {
  if (t.shape != expected) {
    std::string got = "[";
    for (std::size_t i = 0; i < t.shape.size(); ++i) {
      if (i) got += ",";
      got += std::to_string(t.shape[i]);
    }
    got += "]";
    std::string exp = "[";
    for (std::size_t i = 0; i < expected.size(); ++i) {
      if (i) exp += ",";
      exp += std::to_string(expected[i]);
    }
    exp += "]";
    throw std::invalid_argument("Glm5SafetensorsSet: tensor '" + t.name + "' shape " + got + " != expected " + exp);
  }
}

void check_matrix_or_nvfp4(const Glm5SafetensorsSet& set, const std::string& proj_prefix, int out_dim, int in_dim) {
  if (set.is_nvfp4_proj(proj_prefix)) {
    if ((in_dim % 16) != 0) {
      throw std::invalid_argument("Glm5SafetensorsSet: NVFP4 proj '" + proj_prefix + "' requires in_dim % 16 == 0");
    }
    const auto& w = set.at_tensor(proj_prefix + ".weight");
    const auto& ws = set.at_tensor(proj_prefix + ".weight_scale");
    const auto& ws2 = set.at_tensor(proj_prefix + ".weight_scale_2");
    if (w.dtype != "U8") {
      throw std::invalid_argument("Glm5SafetensorsSet: NVFP4 weight '" + w.name + "' must be U8");
    }
    if (ws.dtype != "F8_E4M3") {
      throw std::invalid_argument("Glm5SafetensorsSet: NVFP4 scale '" + ws.name + "' must be F8_E4M3");
    }
    if (ws2.dtype != "F32") {
      throw std::invalid_argument("Glm5SafetensorsSet: NVFP4 scale_2 '" + ws2.name + "' must be F32");
    }
    check_shape_eq(w, {static_cast<std::uint64_t>(out_dim), static_cast<std::uint64_t>(in_dim / 2)});
    check_shape_eq(ws, {static_cast<std::uint64_t>(out_dim), static_cast<std::uint64_t>(in_dim / 16)});
    if (!(ws2.shape.empty() || (ws2.shape.size() == 1 && ws2.shape[0] == 1))) {
      throw std::invalid_argument("Glm5SafetensorsSet: NVFP4 weight_scale_2 must be scalar");
    }
    return;
  }
  const auto& w = set.at_tensor(proj_prefix + ".weight");
  if (w.dtype != "BF16" && w.dtype != "F16" && w.dtype != "F32") {
    throw std::invalid_argument("Glm5SafetensorsSet: unsupported linear dtype '" + w.dtype + "' for '" + w.name + "'");
  }
  check_shape_eq(w, {static_cast<std::uint64_t>(out_dim), static_cast<std::uint64_t>(in_dim)});
}

}  // namespace

std::uint64_t glm5_nvfp4_scales_offset(int out_dim, int in_dim) {
  if (out_dim <= 0 || in_dim <= 0 || (in_dim % 16) != 0) {
    throw std::invalid_argument("glm5_nvfp4_scales_offset: invalid NVFP4 dimensions");
  }
  const std::uint64_t packed_bytes =
      static_cast<std::uint64_t>(out_dim) * static_cast<std::uint64_t>(in_dim / 2);
  return sizeof(Glm5Nvfp4BundleHeader) + align_up_32(packed_bytes);
}

std::uint64_t glm5_nvfp4_bundle_bytes(int out_dim, int in_dim) {
  const std::uint64_t scales_off = glm5_nvfp4_scales_offset(out_dim, in_dim);
  const std::uint64_t scale_bytes =
      static_cast<std::uint64_t>(out_dim) * static_cast<std::uint64_t>(in_dim / 16);
  return scales_off + align_up_32(scale_bytes);
}

float glm5_decode_e2m1_nibble(std::uint8_t nibble) noexcept {
  static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float mag = kLut[nibble & 0x07u];
  return (nibble & 0x08u) ? -mag : mag;
}

float glm5_decode_e4m3fn_byte(std::uint8_t bits) noexcept {
  const int sign = (bits & 0x80u) ? -1 : 1;
  const int exp = (bits >> 3) & 0x0Fu;
  const int mant = bits & 0x07u;
  if (exp == 0x0F && mant == 0x07) return std::numeric_limits<float>::quiet_NaN();
  if (exp == 0) {
    return static_cast<float>(sign) * std::ldexp(static_cast<float>(mant), -9);
  }
  return static_cast<float>(sign) * std::ldexp(static_cast<float>(8 + mant), exp - 10);
}

std::uint8_t glm5_encode_e4m3fn_byte(float val) noexcept {
  if (std::isnan(val)) return 0x7Fu;
  std::uint8_t sign = 0;
  if (val < 0.0f) {
    sign = 0x80u;
    val = -val;
  }
  if (val == 0.0f) return sign;
  if (val >= 448.0f) return static_cast<std::uint8_t>(sign | 0x7Eu);
  std::uint8_t best_code = 0;
  float best_err = std::numeric_limits<float>::infinity();
  for (int code = 0; code <= 0x7E; ++code) {
    const float dec = glm5_decode_e4m3fn_byte(static_cast<std::uint8_t>(code));
    const float err = std::fabs(dec - val);
    if (err < best_err) {
      best_err = err;
      best_code = static_cast<std::uint8_t>(code);
    }
  }
  return static_cast<std::uint8_t>(sign | best_code);
}

std::uint8_t glm5_encode_e2m1_nibble(float val) noexcept {
  static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const std::uint8_t sign = (val < 0.0f) ? 0x08u : 0x00u;
  const float a = std::fabs(val);
  std::uint8_t best = 0;
  float best_err = std::fabs(a - kLut[0]);
  for (std::uint8_t i = 1; i < 8; ++i) {
    const float err = std::fabs(a - kLut[i]);
    if (err < best_err) {
      best_err = err;
      best = i;
    }
  }
  return static_cast<std::uint8_t>(sign | best);
}

float glm5_bf16_bits_to_f32(std::uint16_t bits) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::uint16_t glm5_f32_to_bf16_bits(float v) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

float glm5_f16_bits_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      float f = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

std::vector<std::byte> glm5_nvfp4_quantize_bundle_cpu(std::span<const float> w_f32, int out_dim, int in_dim,
                                                      float input_scale) {
  if (out_dim <= 0 || in_dim <= 0 || (in_dim % 16) != 0) {
    throw std::invalid_argument("glm5_nvfp4_quantize_bundle_cpu: invalid dimensions");
  }
  if (w_f32.size() != static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim)) {
    throw std::invalid_argument("glm5_nvfp4_quantize_bundle_cpu: buffer size mismatch");
  }

  float global_max = 0.0f;
  for (float v : w_f32) global_max = std::max(global_max, std::fabs(v));
  const float scale2 = (global_max > 0.0f) ? (global_max / (6.0f * 448.0f)) : 1.0f;
  const float inv_scale2 = (scale2 > 0.0f) ? (1.0f / scale2) : 1.0f;

  const std::uint64_t scales_off = glm5_nvfp4_scales_offset(out_dim, in_dim);
  const std::uint64_t total_bytes = glm5_nvfp4_bundle_bytes(out_dim, in_dim);
  std::vector<std::byte> out(static_cast<std::size_t>(total_bytes), std::byte{0});

  Glm5Nvfp4BundleHeader hdr;
  hdr.magic = kGlm5Nvfp4BundleMagic;
  hdr.out_dim = static_cast<std::uint32_t>(out_dim);
  hdr.in_dim = static_cast<std::uint32_t>(in_dim);
  hdr.weight_scale_2 = scale2;
  hdr.input_scale = input_scale;
  hdr.scales_offset = scales_off;
  std::memcpy(out.data(), &hdr, sizeof(hdr));

  auto* packed = reinterpret_cast<std::uint8_t*>(out.data() + sizeof(Glm5Nvfp4BundleHeader));
  auto* scales = reinterpret_cast<std::uint8_t*>(out.data() + scales_off);
  const int blocks = in_dim / 16;
  const int half_k = in_dim / 2;

  for (int r = 0; r < out_dim; ++r) {
    const float* row = w_f32.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(in_dim);
    std::uint8_t* prow = packed + static_cast<std::size_t>(r) * static_cast<std::size_t>(half_k);
    std::uint8_t* srow = scales + static_cast<std::size_t>(r) * static_cast<std::size_t>(blocks);
    for (int b = 0; b < blocks; ++b) {
      float bmax = 0.0f;
      for (int i = 0; i < 16; ++i) bmax = std::max(bmax, std::fabs(row[b * 16 + i]));
      const float bs_raw = (bmax > 0.0f) ? ((bmax / 6.0f) * inv_scale2) : 0.0f;
      const std::uint8_t qbs = glm5_encode_e4m3fn_byte(bs_raw);
      srow[b] = qbs;
      const float eff = glm5_decode_e4m3fn_byte(qbs) * scale2;
      const float inv_eff = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
      for (int i = 0; i < 16; i += 2) {
        const std::uint8_t n0 = glm5_encode_e2m1_nibble(row[b * 16 + i] * inv_eff);
        const std::uint8_t n1 = glm5_encode_e2m1_nibble(row[b * 16 + i + 1] * inv_eff);
        prow[b * 8 + i / 2] = static_cast<std::uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4));
      }
    }
  }
  return out;
}

std::vector<float> glm5_nvfp4_dequant_bundle_cpu(std::span<const std::byte> bundle) {
  if (bundle.size() < sizeof(Glm5Nvfp4BundleHeader)) {
    throw std::invalid_argument("glm5_nvfp4_dequant_bundle_cpu: truncated bundle header");
  }
  Glm5Nvfp4BundleHeader hdr;
  std::memcpy(&hdr, bundle.data(), sizeof(hdr));
  if (hdr.magic != kGlm5Nvfp4BundleMagic || hdr.out_dim == 0 || hdr.in_dim == 0 || (hdr.in_dim % 16) != 0) {
    throw std::invalid_argument("glm5_nvfp4_dequant_bundle_cpu: invalid bundle header");
  }
  const std::uint64_t expected_bytes =
      glm5_nvfp4_bundle_bytes(static_cast<int>(hdr.out_dim), static_cast<int>(hdr.in_dim));
  if (bundle.size() < expected_bytes ||
      hdr.scales_offset != glm5_nvfp4_scales_offset(static_cast<int>(hdr.out_dim), static_cast<int>(hdr.in_dim))) {
    throw std::invalid_argument("glm5_nvfp4_dequant_bundle_cpu: bundle size/offset mismatch");
  }
  const int N = static_cast<int>(hdr.out_dim);
  const int K = static_cast<int>(hdr.in_dim);
  const int blocks = K / 16;
  const int half_k = K / 2;
  const auto* packed = reinterpret_cast<const std::uint8_t*>(bundle.data() + sizeof(Glm5Nvfp4BundleHeader));
  const auto* scales = reinterpret_cast<const std::uint8_t*>(bundle.data() + hdr.scales_offset);

  std::vector<float> out(static_cast<std::size_t>(N) * static_cast<std::size_t>(K), 0.0f);
  for (int r = 0; r < N; ++r) {
    const std::uint8_t* prow = packed + static_cast<std::size_t>(r) * static_cast<std::size_t>(half_k);
    const std::uint8_t* srow = scales + static_cast<std::size_t>(r) * static_cast<std::size_t>(blocks);
    float* dst = out.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
    for (int b = 0; b < blocks; ++b) {
      const float eff = glm5_decode_e4m3fn_byte(srow[b]) * hdr.weight_scale_2;
      for (int i = 0; i < 8; ++i) {
        const std::uint8_t byte = prow[b * 8 + i];
        dst[b * 16 + 2 * i] = glm5_decode_e2m1_nibble(byte & 0x0Fu) * eff;
        dst[b * 16 + 2 * i + 1] = glm5_decode_e2m1_nibble((byte >> 4) & 0x0Fu) * eff;
      }
    }
  }
  return out;
}

struct Glm5SafetensorsSet::ShardFdPool {
  std::vector<int> fds;
  ~ShardFdPool() {
    for (int fd : fds) {
      if (fd >= 0) ::close(fd);
    }
  }
};

Glm5SafetensorsSet::Glm5SafetensorsSet(const std::filesystem::path& model_dir) : model_dir_(model_dir) {
  load_dir(model_dir);
}

Glm5SafetensorsSet Glm5SafetensorsSet::open_verified(
    const std::filesystem::path& model_dir,
    const std::map<std::string, std::array<std::uint8_t, 32>>& expected_sha256_by_filename) {
  if (expected_sha256_by_filename.empty()) {
    throw std::invalid_argument("Glm5SafetensorsSet::open_verified: expected digest map cannot be empty");
  }
  Glm5SafetensorsSet set(model_dir);
  if (set.shards_.size() != expected_sha256_by_filename.size()) {
    throw std::runtime_error("Glm5SafetensorsSet::open_verified: shard count (" + std::to_string(set.shards_.size()) +
                             ") != expected pin count (" + std::to_string(expected_sha256_by_filename.size()) + ")");
  }
  std::vector<std::pair<std::string, std::array<std::uint8_t, 32>>> sorted_digests;
  sorted_digests.reserve(set.shards_.size());
  for (auto& sh : set.shards_) {
    const auto it = expected_sha256_by_filename.find(sh.filename);
    if (it == expected_sha256_by_filename.end()) {
      throw std::runtime_error("Glm5SafetensorsSet::open_verified: unpinned shard '" + sh.filename + "'");
    }
    const auto actual = sha256_file(sh.path);
    if (actual != it->second) {
      throw std::runtime_error("Glm5SafetensorsSet::open_verified: SHA-256 mismatch for shard '" + sh.filename + "'");
    }
    sh.verified_sha256 = actual;
    sorted_digests.emplace_back(sh.filename, actual);
  }
  std::sort(sorted_digests.begin(), sorted_digests.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  set.verified_manifest_sha256_ = compute_st_manifest_sha256(sorted_digests);
  set.verified_ = true;
  set.mutated_ = false;
  return set;
}

void Glm5SafetensorsSet::load_dir(const std::filesystem::path& dir) {
  if (!std::filesystem::is_directory(dir)) {
    throw std::invalid_argument("Glm5SafetensorsSet: model_dir is not a directory: " + dir.string());
  }
  cfg_ = Glm5Config::from_hf_dir(dir);
  quant_spec_ = Glm5QuantSpec::load_from_dir(dir);

  std::vector<std::filesystem::path> shard_paths;
  const auto index_path = dir / "model.safetensors.index.json";
  if (std::filesystem::is_regular_file(index_path)) {
    std::ifstream in(index_path);
    if (!in) throw std::runtime_error("Glm5SafetensorsSet: cannot open " + index_path.string());
    const nlohmann::json idx = nlohmann::json::parse(in);
    if (!idx.contains("weight_map") || !idx["weight_map"].is_object()) {
      throw std::invalid_argument("Glm5SafetensorsSet: model.safetensors.index.json missing weight_map");
    }
    std::set<std::string> unique_files;
    for (const auto& [k, v] : idx["weight_map"].items()) {
      (void)k;
      unique_files.insert(v.get<std::string>());
    }
    for (const std::string& fn : unique_files) {
      const auto p = dir / fn;
      if (!std::filesystem::is_regular_file(p)) {
        throw std::runtime_error("Glm5SafetensorsSet: missing indexed shard " + p.string());
      }
      shard_paths.push_back(p);
    }
  } else {
    const auto single = dir / "model.safetensors";
    if (std::filesystem::is_regular_file(single)) {
      shard_paths.push_back(single);
    } else {
      for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
          shard_paths.push_back(entry.path());
        }
      }
      std::sort(shard_paths.begin(), shard_paths.end());
    }
  }
  if (shard_paths.empty()) {
    throw std::runtime_error("Glm5SafetensorsSet: no .safetensors files found in " + dir.string());
  }

  shards_.reserve(shard_paths.size());
  shard_fds_ = std::make_shared<ShardFdPool>();
  shard_fds_->fds.reserve(shard_paths.size());
  for (std::size_t i = 0; i < shard_paths.size(); ++i) {
    Glm5StShardInfo sh;
    sh.path = shard_paths[i];
    sh.filename = shard_paths[i].filename().string();
    const int fd = ::open(sh.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      throw std::runtime_error("Glm5SafetensorsSet: cannot open shard " + sh.path.string());
    }
    if (!stat_fd(fd, sh)) {
      ::close(fd);
      throw std::runtime_error("Glm5SafetensorsSet: cannot fstat shard " + sh.path.string());
    }
    shard_fds_->fds.push_back(fd);
    shards_.push_back(std::move(sh));
    parse_shard_header(i);
  }

  if (has_tensor("model.language_model.embed_tokens.weight")) {
    lang_prefix_ = "model.language_model.";
  } else if (has_tensor("model.embed_tokens.weight")) {
    lang_prefix_ = "model.";
  } else {
    lang_prefix_ = "";
  }
}

int Glm5SafetensorsSet::shard_fd(std::size_t shard_idx) const {
  if (!shard_fds_ || shard_idx >= shard_fds_->fds.size() || shard_fds_->fds[shard_idx] < 0) {
    throw std::runtime_error("Glm5SafetensorsSet: shard fd unavailable for shard " + std::to_string(shard_idx));
  }
  return shard_fds_->fds[shard_idx];
}

void Glm5SafetensorsSet::parse_shard_header(std::size_t shard_idx) {
  auto& sh = shards_[shard_idx];
  const int fd = shard_fd(shard_idx);

  if (sh.file_size < 8) {
    throw std::runtime_error("Glm5SafetensorsSet: truncated safetensors file " + sh.path.string());
  }
  std::uint64_t hdr_len = 0;
  pread_exact(fd, 0, 8, &hdr_len, sh.filename + " header_len");
  if (hdr_len == 0 || hdr_len > (256ull << 20) || 8ull + hdr_len > sh.file_size) {
    throw std::runtime_error("Glm5SafetensorsSet: invalid safetensors header length in " + sh.filename);
  }
  std::string hdr_str(static_cast<std::size_t>(hdr_len), '\0');
  pread_exact(fd, 8, hdr_len, hdr_str.data(), sh.filename + " header_json");
  sh.data_offset = 8ull + hdr_len;

  const nlohmann::json hdr = nlohmann::json::parse(hdr_str);
  if (!hdr.is_object()) {
    throw std::runtime_error("Glm5SafetensorsSet: non-object header JSON in " + sh.filename);
  }
  for (const auto& [name, info] : hdr.items()) {
    if (name == "__metadata__") continue;
    if (!info.is_object()) continue;
    Glm5StTensorEntry e;
    e.name = name;
    e.dtype = info.at("dtype").get<std::string>();
    e.shape = info.at("shape").get<std::vector<std::uint64_t>>();
    const auto& offs = info.at("data_offsets");
    if (!offs.is_array() || offs.size() != 2) {
      throw std::runtime_error("Glm5SafetensorsSet: invalid data_offsets for " + name);
    }
    const std::uint64_t rel_beg = offs[0].get<std::uint64_t>();
    const std::uint64_t rel_end = offs[1].get<std::uint64_t>();
    if (rel_end < rel_beg || rel_end > (sh.file_size - sh.data_offset)) {
      throw std::runtime_error("Glm5SafetensorsSet: out-of-range data_offsets for " + name);
    }
    e.abs_offset = sh.data_offset + rel_beg;
    e.nbytes = rel_end - rel_beg;
    e.shard_index = shard_idx;

    std::uint64_t expected_elems = 1;
    for (std::uint64_t d : e.shape) expected_elems *= d;
    if (e.nbytes != expected_elems * dtype_elem_bytes(e.dtype)) {
      throw std::runtime_error("Glm5SafetensorsSet: byte length mismatch for tensor " + name);
    }
    tensors_.insert_or_assign(e.name, std::move(e));
  }
}

bool Glm5SafetensorsSet::fast_stat_unchanged() const noexcept {
  if (mutated_) return false;
  for (const auto& sh : shards_) {
    if (!stat_matches(sh)) return false;
  }
  return true;
}

std::array<std::uint8_t, 32> Glm5SafetensorsSet::revalidate_verified() const {
  if (!verified_ || mutated_) {
    throw std::runtime_error("Glm5SafetensorsSet: checkpoint is unverified or mutated");
  }
  std::vector<std::pair<std::string, std::array<std::uint8_t, 32>>> sorted_digests;
  sorted_digests.reserve(shards_.size());
  for (const auto& sh : shards_) {
    const auto actual = sha256_file(sh.path);
    if (actual != sh.verified_sha256) {
      mutated_ = true;
      throw std::runtime_error("Glm5SafetensorsSet: shard '" + sh.filename + "' changed on disk");
    }
    sorted_digests.emplace_back(sh.filename, actual);
  }
  std::sort(sorted_digests.begin(), sorted_digests.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  const auto manifest = compute_st_manifest_sha256(sorted_digests);
  if (manifest != verified_manifest_sha256_) {
    mutated_ = true;
    throw std::runtime_error("Glm5SafetensorsSet: manifest digest changed on disk");
  }
  return manifest;
}

Glm5VerifiedCheckpoint Glm5SafetensorsSet::make_verified_checkpoint() const {
  if (!is_verified()) {
    throw std::invalid_argument("Glm5SafetensorsSet::make_verified_checkpoint: set is not verified");
  }
  return Glm5VerifiedCheckpoint::from_verified_digest(
      verified_manifest_sha256_, static_cast<std::uint32_t>(shards_.size()), "safetensors",
      Glm5WeightBacking::DiskBackedOpenSet);
}

const Glm5StTensorEntry* Glm5SafetensorsSet::find_tensor(std::string_view name) const noexcept {
  const auto it = tensors_.find(std::string(name));
  return (it != tensors_.end()) ? &it->second : nullptr;
}

const Glm5StTensorEntry& Glm5SafetensorsSet::at_tensor(std::string_view name) const {
  const auto* t = find_tensor(name);
  if (t == nullptr) {
    throw std::out_of_range("Glm5SafetensorsSet: missing tensor '" + std::string(name) + "'");
  }
  return *t;
}

std::string Glm5SafetensorsSet::resolve_text_name(std::string_view suffix) const {
  return lang_prefix_ + std::string(suffix);
}

std::string Glm5SafetensorsSet::lm_head_name() const {
  if (has_tensor("lm_head.weight")) return "lm_head.weight";
  const std::string prefixed = lang_prefix_ + "lm_head.weight";
  if (has_tensor(prefixed)) return prefixed;
  return "lm_head.weight";
}

void Glm5SafetensorsSet::read_raw_into(const Glm5StTensorEntry& t, std::byte* dst) const {
  if (t.nbytes == 0) return;
  const int fd = shard_fd(t.shard_index);
  pread_exact(fd, t.abs_offset, t.nbytes, dst, t.name);
}

void Glm5SafetensorsSet::read_slice_into(std::size_t shard_index, std::uint64_t abs_offset, std::uint64_t nbytes,
                                         std::byte* dst) const {
  if (nbytes == 0) return;
  const int fd = shard_fd(shard_index);
  pread_exact(fd, abs_offset, nbytes, dst, "shard_" + std::to_string(shard_index));
}

void Glm5SafetensorsSet::advise_willneed(std::size_t shard_index, std::uint64_t abs_offset,
                                         std::uint64_t nbytes) const noexcept {
  if (nbytes == 0 || !shard_fds_ || shard_index >= shard_fds_->fds.size()) return;
  const int fd = shard_fds_->fds[shard_index];
  if (fd >= 0) {
    (void)::posix_fadvise(fd, static_cast<off_t>(abs_offset), static_cast<off_t>(nbytes), POSIX_FADV_WILLNEED);
  }
}

std::vector<std::byte> Glm5SafetensorsSet::read_raw(std::string_view name) const {
  const auto& t = at_tensor(name);
  std::vector<std::byte> out(static_cast<std::size_t>(t.nbytes));
  read_raw_into(t, out.data());
  return out;
}

std::vector<float> Glm5SafetensorsSet::read_f32(std::string_view name) const {
  const auto& t = at_tensor(name);
  const auto raw = read_raw(name);
  if (t.dtype == "F32") {
    std::vector<float> out(raw.size() / sizeof(float));
    if (!raw.empty()) std::memcpy(out.data(), raw.data(), raw.size());
    return out;
  }
  if (t.dtype == "BF16") {
    const std::size_t n = raw.size() / sizeof(std::uint16_t);
    std::vector<float> out(n);
    const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
    for (std::size_t i = 0; i < n; ++i) out[i] = glm5_bf16_bits_to_f32(src[i]);
    return out;
  }
  if (t.dtype == "F16") {
    const std::size_t n = raw.size() / sizeof(std::uint16_t);
    std::vector<float> out(n);
    const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
    for (std::size_t i = 0; i < n; ++i) out[i] = glm5_f16_bits_to_f32(src[i]);
    return out;
  }
  throw std::invalid_argument("Glm5SafetensorsSet::read_f32: unsupported dtype '" + t.dtype + "' for '" + t.name + "'");
}

std::vector<std::uint16_t> Glm5SafetensorsSet::read_bf16_u16(std::string_view name) const {
  const auto& t = at_tensor(name);
  const auto raw = read_raw(name);
  if (t.dtype == "BF16") {
    std::vector<std::uint16_t> out(raw.size() / sizeof(std::uint16_t));
    if (!raw.empty()) std::memcpy(out.data(), raw.data(), raw.size());
    return out;
  }
  if (t.dtype == "F32" || t.dtype == "F16") {
    const auto f32 = read_f32(name);
    std::vector<std::uint16_t> out(f32.size());
    for (std::size_t i = 0; i < f32.size(); ++i) out[i] = glm5_f32_to_bf16_bits(f32[i]);
    return out;
  }
  throw std::invalid_argument("Glm5SafetensorsSet::read_bf16_u16: unsupported dtype '" + t.dtype + "' for '" + t.name +
                              "'");
}

std::vector<float> Glm5SafetensorsSet::read_ssm_a_from_a_log(int layer_idx) const {
  const std::string name = resolve_text_name("layers." + std::to_string(layer_idx) + ".self_attn.A_log");
  auto a_log = read_f32(name);
  if (static_cast<int>(a_log.size()) != cfg_.kda_num_heads) {
    throw std::invalid_argument("Glm5SafetensorsSet::read_ssm_a_from_a_log: unexpected A_log length");
  }
  // GLM-5.3-Flash KDA bounded gate: y = lb * sigmoid(+exp(A_log) * (g_raw + dt_bias)).
  // glm5_cuda_kda_g1 computes lb * sigmoid(-(g_raw + dt_bias) * ssm_a), so ssm_a = -exp(A_log).
  for (float& v : a_log) {
    v = -std::exp(v);
  }
  return a_log;
}

void Glm5SafetensorsSet::read_kv_b_split_bf16(int layer_idx, std::vector<std::uint16_t>& out_kb_bf16,
                                              std::vector<std::uint16_t>& out_vb_bf16) const {
  const std::string name = resolve_text_name("layers." + std::to_string(layer_idx) + ".self_attn.kv_b_proj.weight");
  const auto& t = at_tensor(name);
  const int nh = cfg_.n_head;
  const int mk = cfg_.qk_nope_head_dim;
  const int mv = cfg_.v_head_dim;
  const int r = cfg_.kv_lora_rank;
  check_shape_eq(t, {static_cast<std::uint64_t>(nh) * static_cast<std::uint64_t>(mk + mv),
                     static_cast<std::uint64_t>(r)});

  const auto fused = read_bf16_u16(name);
  out_kb_bf16.assign(static_cast<std::size_t>(nh) * static_cast<std::size_t>(r) * static_cast<std::size_t>(mk), 0u);
  out_vb_bf16.assign(static_cast<std::size_t>(nh) * static_cast<std::size_t>(mv) * static_cast<std::size_t>(r), 0u);

  const std::size_t head_rows = static_cast<std::size_t>(mk + mv);
  for (int h = 0; h < nh; ++h) {
    const std::size_t base_row = static_cast<std::size_t>(h) * head_rows;
    // k_b[h]: HF [mk, r] -> internal attn_k_b [r, mk] (transpose per head).
    std::uint16_t* kb_h = out_kb_bf16.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(r) * mk;
    for (int k = 0; k < mk; ++k) {
      const std::uint16_t* src_row = fused.data() + (base_row + static_cast<std::size_t>(k)) * r;
      for (int j = 0; j < r; ++j) {
        kb_h[static_cast<std::size_t>(j) * mk + k] = src_row[j];
      }
    }
    // v_b[h]: HF [mv, r] -> internal attn_v_b [mv, r] (direct copy).
    std::uint16_t* vb_h = out_vb_bf16.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(mv) * r;
    const std::uint16_t* src_v = fused.data() + (base_row + static_cast<std::size_t>(mk)) * r;
    std::memcpy(vb_h, src_v, static_cast<std::size_t>(mv) * static_cast<std::size_t>(r) * sizeof(std::uint16_t));
  }
}

bool Glm5SafetensorsSet::is_nvfp4_proj(std::string_view proj_prefix) const noexcept {
  const std::string p(proj_prefix);
  const auto* w = find_tensor(p + ".weight");
  const auto* ws = find_tensor(p + ".weight_scale");
  const auto* ws2 = find_tensor(p + ".weight_scale_2");
  return (w != nullptr && ws != nullptr && ws2 != nullptr && w->dtype == "U8" && ws->dtype == "F8_E4M3" &&
          ws2->dtype == "F32");
}

Glm5StNvfp4Desc Glm5SafetensorsSet::resolve_nvfp4_desc(std::string_view proj_prefix, int expected_out_dim,
                                                       int expected_in_dim) const {
  const std::string p(proj_prefix);
  const auto& w = at_tensor(p + ".weight");
  const auto& ws = at_tensor(p + ".weight_scale");
  const auto& ws2_t = at_tensor(p + ".weight_scale_2");
  if (w.dtype != "U8" || ws.dtype != "F8_E4M3" || ws2_t.dtype != "F32") {
    throw std::invalid_argument("Glm5SafetensorsSet::resolve_nvfp4_desc: invalid NVFP4 dtypes for " + p);
  }
  if ((expected_in_dim % 16) != 0) {
    throw std::invalid_argument("Glm5SafetensorsSet::resolve_nvfp4_desc: in_dim not divisible by 16");
  }
  check_shape_eq(w, {static_cast<std::uint64_t>(expected_out_dim), static_cast<std::uint64_t>(expected_in_dim / 2)});
  check_shape_eq(ws, {static_cast<std::uint64_t>(expected_out_dim), static_cast<std::uint64_t>(expected_in_dim / 16)});
  if (ws2_t.nbytes != sizeof(float)) {
    throw std::invalid_argument("Glm5SafetensorsSet::resolve_nvfp4_desc: invalid weight_scale_2 size for " + p);
  }
  float ws2_val = 0.0f;
  read_raw_into(ws2_t, reinterpret_cast<std::byte*>(&ws2_val));
  if (!std::isfinite(ws2_val) || !(ws2_val > 0.0f)) {
    throw std::invalid_argument("Glm5SafetensorsSet::resolve_nvfp4_desc: invalid weight_scale_2 for " + p);
  }
  float in_scale = 1.0f;
  if (const auto* is_t = find_tensor(p + ".input_scale"); is_t != nullptr) {
    if (is_t->dtype == "F32" && is_t->nbytes == sizeof(float)) {
      float v = 0.0f;
      read_raw_into(*is_t, reinterpret_cast<std::byte*>(&v));
      if (std::isfinite(v) && v > 0.0f) in_scale = v;
    } else {
      const auto is_vec = read_f32(is_t->name);
      if (is_vec.size() == 1 && std::isfinite(is_vec[0]) && is_vec[0] > 0.0f) in_scale = is_vec[0];
    }
  }

  Glm5StNvfp4Desc desc;
  desc.header.magic = kGlm5Nvfp4BundleMagic;
  desc.header.out_dim = static_cast<std::uint32_t>(expected_out_dim);
  desc.header.in_dim = static_cast<std::uint32_t>(expected_in_dim);
  desc.header.weight_scale_2 = ws2_val;
  desc.header.input_scale = in_scale;
  desc.header.scales_offset = glm5_nvfp4_scales_offset(expected_out_dim, expected_in_dim);
  desc.weight_shard = w.shard_index;
  desc.weight_offset = w.abs_offset;
  desc.weight_nbytes = w.nbytes;
  desc.scales_shard = ws.shard_index;
  desc.scales_offset_file = ws.abs_offset;
  desc.scales_nbytes = ws.nbytes;
  desc.total_bundle_bytes = glm5_nvfp4_bundle_bytes(expected_out_dim, expected_in_dim);
  desc.valid = true;
  return desc;
}

void Glm5SafetensorsSet::read_nvfp4_desc_into(const Glm5StNvfp4Desc& desc, std::byte* dst_bundle) const {
  if (!desc.valid) {
    throw std::invalid_argument("Glm5SafetensorsSet::read_nvfp4_desc_into: invalid descriptor");
  }
  if (dst_bundle == nullptr) {
    throw std::invalid_argument("Glm5SafetensorsSet::read_nvfp4_desc_into: null destination buffer");
  }
  std::memcpy(dst_bundle, &desc.header, sizeof(Glm5Nvfp4BundleHeader));
  const std::uint64_t w_end = sizeof(Glm5Nvfp4BundleHeader) + desc.weight_nbytes;
  if (desc.header.scales_offset > w_end) {
    std::memset(dst_bundle + w_end, 0, static_cast<std::size_t>(desc.header.scales_offset - w_end));
  }
  const std::uint64_t s_end = desc.header.scales_offset + desc.scales_nbytes;
  if (desc.total_bundle_bytes > s_end) {
    std::memset(dst_bundle + s_end, 0, static_cast<std::size_t>(desc.total_bundle_bytes - s_end));
  }
  read_slice_into(desc.weight_shard, desc.weight_offset, desc.weight_nbytes,
                  dst_bundle + sizeof(Glm5Nvfp4BundleHeader));
  read_slice_into(desc.scales_shard, desc.scales_offset_file, desc.scales_nbytes,
                  dst_bundle + desc.header.scales_offset);
}

Glm5StBf16Desc Glm5SafetensorsSet::resolve_bf16_desc(std::string_view tensor_name) const {
  const auto& t = at_tensor(tensor_name);
  Glm5StBf16Desc d;
  d.shard_index = t.shard_index;
  d.abs_offset = t.abs_offset;
  d.nbytes = t.nbytes;
  d.raw_bf16 = (t.dtype == "BF16");
  d.name = t.name;
  return d;
}

void Glm5SafetensorsSet::read_bf16_desc_into(const Glm5StBf16Desc& desc, std::byte* dst) const {
  if (desc.nbytes > 0 && dst == nullptr) {
    throw std::invalid_argument("Glm5SafetensorsSet::read_bf16_desc_into: null destination buffer");
  }
  if (desc.raw_bf16) {
    read_slice_into(desc.shard_index, desc.abs_offset, desc.nbytes, dst);
  } else {
    const auto bf16 = read_bf16_u16(desc.name);
    if (!bf16.empty()) std::memcpy(dst, bf16.data(), bf16.size() * sizeof(std::uint16_t));
  }
}

void Glm5SafetensorsSet::read_nvfp4_bundle_into(std::string_view proj_prefix, int expected_out_dim,
                                                int expected_in_dim, std::byte* dst_bundle) const {
  const Glm5StNvfp4Desc desc = resolve_nvfp4_desc(proj_prefix, expected_out_dim, expected_in_dim);
  read_nvfp4_desc_into(desc, dst_bundle);
}

std::vector<std::byte> Glm5SafetensorsSet::read_nvfp4_bundle(std::string_view proj_prefix, int expected_out_dim,
                                                             int expected_in_dim) const {
  std::vector<std::byte> out(static_cast<std::size_t>(glm5_nvfp4_bundle_bytes(expected_out_dim, expected_in_dim)));
  read_nvfp4_bundle_into(proj_prefix, expected_out_dim, expected_in_dim, out.data());
  return out;
}

void validate_glm5_safetensors_tensors(const Glm5Config& cfg, const Glm5SafetensorsSet& set) {
  cfg.validate();
  const int H = cfg.n_embd;
  const int V = cfg.vocab_size;
  const int hc = cfg.hc_mult;
  const int hc_mix = cfg.hc_mix_dim();
  const int d_inner = cfg.kda_inner_dim();
  const int nh = cfg.n_head;
  const int dk = cfg.kda_head_dim;
  const int d_conv = cfg.ssm_d_conv;
  const int q_lora = cfg.q_lora_rank;
  const int kv_lora = cfg.kv_lora_rank;
  const int mk = cfg.qk_nope_head_dim;
  const int mv = cfg.v_head_dim;
  const int idx_h = cfg.idx_n_head;
  const int idx_d = cfg.idx_key_dim;

  check_shape_eq(set.at_tensor(set.resolve_text_name("embed_tokens.weight")),
                 {static_cast<std::uint64_t>(V), static_cast<std::uint64_t>(H)});
  check_shape_eq(set.at_tensor(set.resolve_text_name("norm.weight")), {static_cast<std::uint64_t>(H)});
  check_shape_eq(set.at_tensor(set.lm_head_name()),
                 {static_cast<std::uint64_t>(V), static_cast<std::uint64_t>(H)});

  for (int il = 0; il < cfg.n_layers; ++il) {
    const std::string lp = set.resolve_text_name("layers." + std::to_string(il) + ".");
    check_shape_eq(set.at_tensor(lp + "input_layernorm.weight"), {static_cast<std::uint64_t>(H)});
    check_shape_eq(set.at_tensor(lp + "post_attention_layernorm.weight"), {static_cast<std::uint64_t>(H)});
    check_shape_eq(set.at_tensor(lp + "hc_attn_fn"),
                   {static_cast<std::uint64_t>(hc_mix), static_cast<std::uint64_t>(hc * H)});
    check_shape_eq(set.at_tensor(lp + "hc_attn_base"), {static_cast<std::uint64_t>(hc_mix)});
    check_shape_eq(set.at_tensor(lp + "hc_attn_scale"), {3});
    check_shape_eq(set.at_tensor(lp + "hc_ffn_fn"),
                   {static_cast<std::uint64_t>(hc_mix), static_cast<std::uint64_t>(hc * H)});
    check_shape_eq(set.at_tensor(lp + "hc_ffn_base"), {static_cast<std::uint64_t>(hc_mix)});
    check_shape_eq(set.at_tensor(lp + "hc_ffn_scale"), {3});

    const std::string ap = lp + "self_attn.";
    if (cfg.is_kda_layer(il)) {
      check_matrix_or_nvfp4(set, ap + "q_proj", d_inner, H);
      check_matrix_or_nvfp4(set, ap + "k_proj", d_inner, H);
      check_matrix_or_nvfp4(set, ap + "v_proj", d_inner, H);
      check_shape_eq(set.at_tensor(ap + "q_conv1d.weight"),
                     {static_cast<std::uint64_t>(d_inner), 1, static_cast<std::uint64_t>(d_conv)});
      check_shape_eq(set.at_tensor(ap + "k_conv1d.weight"),
                     {static_cast<std::uint64_t>(d_inner), 1, static_cast<std::uint64_t>(d_conv)});
      check_shape_eq(set.at_tensor(ap + "v_conv1d.weight"),
                     {static_cast<std::uint64_t>(d_inner), 1, static_cast<std::uint64_t>(d_conv)});
      check_matrix_or_nvfp4(set, ap + "f_a_proj", dk, H);
      check_matrix_or_nvfp4(set, ap + "f_b_proj", d_inner, dk);
      check_shape_eq(set.at_tensor(ap + "dt_bias"), {static_cast<std::uint64_t>(d_inner)});
      check_shape_eq(set.at_tensor(ap + "A_log"), {static_cast<std::uint64_t>(cfg.kda_num_heads)});
      check_matrix_or_nvfp4(set, ap + "b_proj", cfg.kda_num_heads, H);
      check_matrix_or_nvfp4(set, ap + "g_a_proj", dk, H);
      check_matrix_or_nvfp4(set, ap + "g_b_proj", d_inner, dk);
      check_shape_eq(set.at_tensor(ap + "o_norm.weight"), {static_cast<std::uint64_t>(dk)});
      check_matrix_or_nvfp4(set, ap + "o_proj", H, d_inner);
    } else {
      check_shape_eq(set.at_tensor(ap + "q_a_layernorm.weight"), {static_cast<std::uint64_t>(q_lora)});
      check_shape_eq(set.at_tensor(ap + "kv_a_layernorm.weight"), {static_cast<std::uint64_t>(kv_lora)});
      check_matrix_or_nvfp4(set, ap + "q_a_proj", q_lora, H);
      check_matrix_or_nvfp4(set, ap + "q_b_proj", nh * mk, q_lora);
      check_matrix_or_nvfp4(set, ap + "kv_a_proj_with_mqa", kv_lora, H);
      {
        const auto& kv_b = set.at_tensor(ap + "kv_b_proj.weight");
        check_shape_eq(kv_b,
                       {static_cast<std::uint64_t>(nh) * static_cast<std::uint64_t>(mk + mv),
                        static_cast<std::uint64_t>(kv_lora)});
        if (kv_b.dtype != "BF16" && kv_b.dtype != "F16" && kv_b.dtype != "F32") {
          throw std::invalid_argument("Glm5SafetensorsSet: kv_b_proj.weight must be BF16/F16/F32 (got " + kv_b.dtype +
                                      ")");
        }
      }
      check_matrix_or_nvfp4(set, ap + "o_proj", H, nh * mv);

      const std::string ip = ap + "indexer.";
      check_shape_eq(set.at_tensor(ip + "k_norm.weight"), {static_cast<std::uint64_t>(idx_d)});
      check_shape_eq(set.at_tensor(ip + "k_norm.bias"), {static_cast<std::uint64_t>(idx_d)});
      check_matrix_or_nvfp4(set, ip + "weights_proj", idx_h, H);
      check_matrix_or_nvfp4(set, ip + "wk", idx_d, H);
      check_matrix_or_nvfp4(set, ip + "wq_b", idx_h * idx_d, q_lora);
      check_shape_eq(set.at_tensor(ip + "index_kpool_compress_ape"),
                     {static_cast<std::uint64_t>(cfg.idx_kpool), static_cast<std::uint64_t>(idx_d)});
      check_shape_eq(set.at_tensor(ip + "index_kpool_compress_gate"),
                     {static_cast<std::uint64_t>(idx_d), static_cast<std::uint64_t>(H)});
    }

    const std::string mp = lp + "mlp.";
    if (cfg.is_dense_ffn_layer(il)) {
      check_matrix_or_nvfp4(set, mp + "gate_proj", cfg.n_ff, H);
      check_matrix_or_nvfp4(set, mp + "up_proj", cfg.n_ff, H);
      check_matrix_or_nvfp4(set, mp + "down_proj", H, cfg.n_ff);
    } else {
      const int ff_exp = cfg.n_ff_exp_of(il);
      check_matrix_or_nvfp4(set, mp + "gate", cfg.n_expert, H);
      check_shape_eq(set.at_tensor(mp + "gate.e_score_correction_bias"), {static_cast<std::uint64_t>(cfg.n_expert)});
      const int ff_sh = ff_exp * cfg.n_expert_shared;
      if (ff_sh > 0) {
        check_matrix_or_nvfp4(set, mp + "shared_experts.gate_proj", ff_sh, H);
        check_matrix_or_nvfp4(set, mp + "shared_experts.up_proj", ff_sh, H);
        check_matrix_or_nvfp4(set, mp + "shared_experts.down_proj", H, ff_sh);
      }
      for (int e = 0; e < cfg.n_expert; ++e) {
        const std::string ep = mp + "experts." + std::to_string(e) + ".";
        check_matrix_or_nvfp4(set, ep + "gate_proj", ff_exp, H);
        check_matrix_or_nvfp4(set, ep + "up_proj", ff_exp, H);
        check_matrix_or_nvfp4(set, ep + "down_proj", H, ff_exp);
      }
    }
  }
}

bool is_glm5_safetensors_dir(const std::filesystem::path& model_dir) noexcept {
  std::error_code ec;
  if (!std::filesystem::is_directory(model_dir, ec)) return false;
  if (!std::filesystem::is_regular_file(model_dir / "config.json", ec)) return false;
  if (std::filesystem::is_regular_file(model_dir / "model.safetensors.index.json", ec) ||
      std::filesystem::is_regular_file(model_dir / "model.safetensors", ec)) {
    return true;
  }
  for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
    if (entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") return true;
  }
  return false;
}

}  // namespace ingine::glm5
