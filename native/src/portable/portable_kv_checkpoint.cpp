#include "portable/portable_model.h"

#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace ingine::portable {
namespace {

static constexpr std::uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
bool has_arm64_sha2() noexcept {
  static const bool kSupported = []() noexcept {
#ifdef HWCAP_SHA2
    constexpr unsigned long kHwcapSha2 = HWCAP_SHA2;
#else
    constexpr unsigned long kHwcapSha2 = (1ul << 6);
#endif
    return (::getauxval(AT_HWCAP) & kHwcapSha2) != 0;
  }();
  return kSupported;
}

__attribute__((target("crypto"))) void sha256_transform_arm64_blocks(std::uint32_t h[8], const std::uint8_t* blocks,
                                                                     std::size_t n_blocks) noexcept {
  uint32x4_t abcd = vld1q_u32(h);
  uint32x4_t efgh = vld1q_u32(h + 4);
  for (std::size_t b = 0; b < n_blocks; ++b) {
    const std::uint8_t* blk = blocks + b * 64u;
    const uint32x4_t s0 = abcd;
    const uint32x4_t s1 = efgh;

    uint32x4_t msg0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 0)));
    uint32x4_t msg1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
    uint32x4_t msg2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
    uint32x4_t msg3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));
    uint32x4_t tmp, abcd_old;

#define INGINE_SHA256_ROUND4_UPD(M0, M1, M2, M3, K_OFF)                               \
  do {                                                                                \
    tmp = vaddq_u32((M0), vld1q_u32(kSha256K + (K_OFF)));                             \
    abcd_old = abcd;                                                                  \
    abcd = vsha256hq_u32(abcd, efgh, tmp);                                            \
    efgh = vsha256h2q_u32(efgh, abcd_old, tmp);                                       \
    (M0) = vsha256su1q_u32(vsha256su0q_u32((M0), (M1)), (M2), (M3));                  \
  } while (0)

#define INGINE_SHA256_ROUND4_END(M0, K_OFF)                                           \
  do {                                                                                \
    tmp = vaddq_u32((M0), vld1q_u32(kSha256K + (K_OFF)));                             \
    abcd_old = abcd;                                                                  \
    abcd = vsha256hq_u32(abcd, efgh, tmp);                                            \
    efgh = vsha256h2q_u32(efgh, abcd_old, tmp);                                       \
  } while (0)

    INGINE_SHA256_ROUND4_UPD(msg0, msg1, msg2, msg3, 0);
    INGINE_SHA256_ROUND4_UPD(msg1, msg2, msg3, msg0, 4);
    INGINE_SHA256_ROUND4_UPD(msg2, msg3, msg0, msg1, 8);
    INGINE_SHA256_ROUND4_UPD(msg3, msg0, msg1, msg2, 12);

    INGINE_SHA256_ROUND4_UPD(msg0, msg1, msg2, msg3, 16);
    INGINE_SHA256_ROUND4_UPD(msg1, msg2, msg3, msg0, 20);
    INGINE_SHA256_ROUND4_UPD(msg2, msg3, msg0, msg1, 24);
    INGINE_SHA256_ROUND4_UPD(msg3, msg0, msg1, msg2, 28);

    INGINE_SHA256_ROUND4_UPD(msg0, msg1, msg2, msg3, 32);
    INGINE_SHA256_ROUND4_UPD(msg1, msg2, msg3, msg0, 36);
    INGINE_SHA256_ROUND4_UPD(msg2, msg3, msg0, msg1, 40);
    INGINE_SHA256_ROUND4_UPD(msg3, msg0, msg1, msg2, 44);

    INGINE_SHA256_ROUND4_END(msg0, 48);
    INGINE_SHA256_ROUND4_END(msg1, 52);
    INGINE_SHA256_ROUND4_END(msg2, 56);
    INGINE_SHA256_ROUND4_END(msg3, 60);

#undef INGINE_SHA256_ROUND4_UPD
#undef INGINE_SHA256_ROUND4_END

    abcd = vaddq_u32(abcd, s0);
    efgh = vaddq_u32(efgh, s1);
  }
  vst1q_u32(h, abcd);
  vst1q_u32(h + 4, efgh);
}
#endif

struct Sha256 {
  std::uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::uint64_t total_bits = 0;
  std::uint8_t buf[64]{};
  std::size_t buf_len = 0;

  static constexpr std::uint32_t rotr(std::uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); }

  void transform_scalar(const std::uint8_t block[64]) noexcept {
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (std::uint32_t(block[4 * i]) << 24) | (std::uint32_t(block[4 * i + 1]) << 16) |
             (std::uint32_t(block[4 * i + 2]) << 8) | std::uint32_t(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }

  void transform_blocks(const std::uint8_t* blocks, std::size_t n_blocks) noexcept {
    if (n_blocks == 0) return;
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    if (has_arm64_sha2()) {
      sha256_transform_arm64_blocks(h, blocks, n_blocks);
      return;
    }
#endif
    for (std::size_t b = 0; b < n_blocks; ++b) {
      transform_scalar(blocks + b * 64u);
    }
  }

  void update(const void* data, std::size_t len) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    total_bits += std::uint64_t(len) * 8u;
    if (buf_len > 0) {
      const std::size_t take = std::min(len, std::size_t(64) - buf_len);
      std::memcpy(buf + buf_len, p, take);
      buf_len += take;
      p += take;
      len -= take;
      if (buf_len == 64) {
        transform_blocks(buf, 1);
        buf_len = 0;
      }
    }
    if (len >= 64) {
      const std::size_t n_blocks = len / 64u;
      transform_blocks(p, n_blocks);
      p += n_blocks * 64u;
      len -= n_blocks * 64u;
    }
    if (len > 0) {
      std::memcpy(buf, p, len);
      buf_len = len;
    }
  }

  std::array<std::uint8_t, 32> finish() noexcept {
    buf[buf_len++] = 0x80u;
    if (buf_len > 56) {
      std::memset(buf + buf_len, 0, 64 - buf_len);
      transform_blocks(buf, 1);
      buf_len = 0;
    }
    std::memset(buf + buf_len, 0, 56 - buf_len);
    for (int i = 0; i < 8; ++i) buf[56 + i] = static_cast<std::uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
    transform_blocks(buf, 1);
    std::array<std::uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
      out[4 * i] = static_cast<std::uint8_t>((h[i] >> 24) & 0xffu);
      out[4 * i + 1] = static_cast<std::uint8_t>((h[i] >> 16) & 0xffu);
      out[4 * i + 2] = static_cast<std::uint8_t>((h[i] >> 8) & 0xffu);
      out[4 * i + 3] = static_cast<std::uint8_t>(h[i] & 0xffu);
    }
    return out;
  }
};

std::array<std::uint8_t, 32> sha256_bytes(const void* data, std::size_t len) noexcept {
  Sha256 ctx;
  ctx.update(data, len);
  return ctx.finish();
}

void hash_tagged_bytes(Sha256& ctx, const char* tag, const void* data, std::uint64_t len) noexcept {
  const std::uint64_t tag_len = static_cast<std::uint64_t>(std::strlen(tag));
  ctx.update(&tag_len, sizeof(tag_len));
  ctx.update(tag, static_cast<std::size_t>(tag_len));
  ctx.update(&len, sizeof(len));
  if (len > 0u) ctx.update(data, static_cast<std::size_t>(len));
}

void hash_optional_blob(Sha256& ctx, const char* tag, const std::optional<std::string>& blob) noexcept {
  if (!blob.has_value()) {
    const std::uint8_t absent = 0u;
    hash_tagged_bytes(ctx, tag, &absent, 1u);
    return;
  }
  const std::uint8_t present = 1u;
  hash_tagged_bytes(ctx, tag, &present, 1u);
  const auto file_sha = sha256_bytes(blob->data(), blob->size());
  hash_tagged_bytes(ctx, "sha256", file_sha.data(), file_sha.size());
}

std::array<std::uint8_t, 32> finalize_tensor_sha256(
    std::string_view name,
    std::string_view dtype,
    std::span<const std::int64_t> shape,
    std::uint64_t bytes,
    std::span<const std::array<std::uint8_t, 32>> chunk_shas) noexcept {
  Sha256 ctx;
  static constexpr char kDomain[] = "INGINE_TENSOR_V1";
  ctx.update(kDomain, sizeof(kDomain) - 1);
  hash_tagged_bytes(ctx, "name", name.data(), name.size());
  hash_tagged_bytes(ctx, "dtype", dtype.data(), dtype.size());
  const std::uint64_t rank = static_cast<std::uint64_t>(shape.size());
  hash_tagged_bytes(ctx, "rank", &rank, sizeof(rank));
  if (!shape.empty()) hash_tagged_bytes(ctx, "shape", shape.data(), shape.size_bytes());
  hash_tagged_bytes(ctx, "bytes", &bytes, sizeof(bytes));
  const std::uint64_t n_chunks = static_cast<std::uint64_t>(chunk_shas.size());
  hash_tagged_bytes(ctx, "n_chunks", &n_chunks, sizeof(n_chunks));
  for (const auto& c : chunk_shas) ctx.update(c.data(), c.size());
  return ctx.finish();
}

std::array<std::uint8_t, 32> hash_safetensors_tensor_fd(
    const SafetensorsFile& file,
    const SafetensorsTensor& tensor,
    std::vector<std::byte>& scratch,
    std::atomic<std::uint64_t>* progress_done = nullptr,
    const std::function<void(std::uint64_t)>& single_thread_cb = {}) {
  static constexpr std::uint64_t kStreamSubBlockBytes = 1ull << 20;  // 1 MiB L2/L3-friendly streaming slice
  std::vector<std::array<std::uint8_t, 32>> chunk_shas;
  if (tensor.bytes > 0u) {
    const std::size_t n_chunks =
        static_cast<std::size_t>((tensor.bytes + kSafetensorsHashChunkBytes - 1u) / kSafetensorsHashChunkBytes);
    chunk_shas.reserve(n_chunks);
    std::uint64_t done = 0u;
    while (done < tensor.bytes) {
      const std::uint64_t take = std::min<std::uint64_t>(tensor.bytes - done, kSafetensorsHashChunkBytes);
      Sha256 chunk_ctx;
      std::uint64_t chunk_done = 0u;
      while (chunk_done < take) {
        const std::size_t step = static_cast<std::size_t>(std::min<std::uint64_t>(take - chunk_done, kStreamSubBlockBytes));
        if (scratch.size() < step) scratch.resize(step);
        file.read_range(tensor.offset + done + chunk_done, step, scratch.data());
        chunk_ctx.update(scratch.data(), step);
        chunk_done += step;
        if (progress_done != nullptr) {
          const std::uint64_t now = progress_done->fetch_add(step, std::memory_order_relaxed) + step;
          if (single_thread_cb) single_thread_cb(now);
        }
      }
      chunk_shas.push_back(chunk_ctx.finish());
      done += take;
    }
  }
  return finalize_tensor_sha256(tensor.name, tensor.dtype, tensor.shape, tensor.bytes, chunk_shas);
}

constexpr char kMagic[8] = {'I', 'N', 'G', 'C', 'K', 'P', 'T', '1'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kHeaderBytes = 4096;
constexpr std::uint32_t kProducerFlagValid = 1u;
constexpr std::uint32_t kKvModeFlagValid = 1u;

struct alignas(8) RawHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t header_bytes;
  std::uint32_t act_dtype;
  std::uint32_t kv_format;
  std::int32_t max_ctx_at_save;
  std::int32_t pos;
  std::int32_t num_full_visits;
  std::int32_t num_sliding_visits;
  std::int32_t window;
  std::int32_t num_visits;
  std::int32_t conv_k;
  std::uint32_t has_logits;
  std::uint64_t row_bytes;
  std::uint64_t swa_bytes;
  std::uint64_t full_kv_bytes;
  std::uint8_t prompt_sha256[32];
  std::uint8_t model_sha256[32];
  std::uint32_t producer_flags;
  std::uint32_t producer_dense_fp8;
  std::int32_t producer_prefill_chunk;
  std::uint32_t producer_reserved;
  std::uint8_t producer_sha256[32];
  std::uint32_t kv_mode_flags;
  std::uint32_t kv_cache_mode_v2;
};

static_assert(offsetof(RawHeader, producer_flags) == 144, "producer_flags must remain at byte 144");
static_assert(offsetof(RawHeader, kv_mode_flags) == 192, "kv_mode_flags must sit at byte 192");
static_assert(sizeof(RawHeader) <= kHeaderBytes, "RawHeader exceeds 4 KiB page");

std::uint64_t expected_swa_bytes(const PortableState& st) noexcept {
  return static_cast<std::uint64_t>(st.k_ring.size() * sizeof(std::uint16_t)) +
         static_cast<std::uint64_t>(st.v_ring.size() * sizeof(std::uint16_t)) +
         static_cast<std::uint64_t>(st.ring_pos.size() * sizeof(std::int64_t)) +
         static_cast<std::uint64_t>(st.conv_k.size() * sizeof(float)) +
         static_cast<std::uint64_t>(st.conv_v.size() * sizeof(float)) +
         static_cast<std::uint64_t>(st.conv_attn.size() * sizeof(float)) +
         static_cast<std::uint64_t>(st.conv_mlp.size() * sizeof(float));
}

bool producer_trailer_tail_is_zero(const RawHeader& hdr) noexcept {
  if (hdr.producer_dense_fp8 != 0u || hdr.producer_prefill_chunk != 0 || hdr.producer_reserved != 0u) return false;
  for (std::uint8_t b : hdr.producer_sha256) {
    if (b != 0u) return false;
  }
  return true;
}

void write_all(int fd, const void* buf, std::size_t n) {
  const auto* p = static_cast<const std::uint8_t*>(buf);
  while (n > 0) {
    const ssize_t w = ::write(fd, p, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("kv_checkpoint: write failed: " + std::string(std::strerror(errno)));
    }
    p += static_cast<std::size_t>(w);
    n -= static_cast<std::size_t>(w);
  }
}

void pread_all(int fd, void* buf, std::size_t n, std::uint64_t off) {
  auto* p = static_cast<std::uint8_t*>(buf);
  while (n > 0) {
    const ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
    if (r < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("kv_checkpoint: pread failed: " + std::string(std::strerror(errno)));
    }
    if (r == 0) throw std::runtime_error("kv_checkpoint: unexpected EOF reading checkpoint file");
    p += static_cast<std::size_t>(r);
    off += static_cast<std::uint64_t>(r);
    n -= static_cast<std::size_t>(r);
  }
}

void fsync_parent_dir(const std::filesystem::path& path) {
  std::filesystem::path dir = path.parent_path();
  if (dir.empty()) dir = ".";
  const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
  if (dfd >= 0) {
    (void)::fsync(dfd);
    ::close(dfd);
  }
}

RawHeader read_header(int fd, std::uint64_t file_size, std::uint32_t expected_logits_vocab) {
  if (file_size < kHeaderBytes) {
    throw std::runtime_error("kv_checkpoint: file smaller than 4096-byte header");
  }
  std::uint8_t page[kHeaderBytes]{};
  pread_all(fd, page, kHeaderBytes, 0);
  RawHeader hdr{};
  std::memcpy(&hdr, page, sizeof(RawHeader));
  if (std::memcmp(hdr.magic, kMagic, 8) != 0) {
    throw std::runtime_error("kv_checkpoint: invalid magic (not an INGCKPT1 file)");
  }
  if (hdr.version != kVersion || hdr.header_bytes != kHeaderBytes) {
    throw std::runtime_error("kv_checkpoint: unsupported version");
  }
  if (expected_logits_vocab > 0 && hdr.has_logits) {
    const std::uint64_t expected =
        std::uint64_t(hdr.header_bytes) + hdr.swa_bytes + hdr.full_kv_bytes +
        std::uint64_t(expected_logits_vocab) * sizeof(float);
    if (file_size != expected) {
      throw std::runtime_error("kv_checkpoint: truncated or corrupted file (got " + std::to_string(file_size) +
                               " bytes, expected " + std::to_string(expected) + ")");
    }
  } else if (!hdr.has_logits) {
    const std::uint64_t expected = std::uint64_t(hdr.header_bytes) + hdr.swa_bytes + hdr.full_kv_bytes;
    if (file_size != expected) {
      throw std::runtime_error("kv_checkpoint: truncated or corrupted file (got " + std::to_string(file_size) +
                               " bytes, expected " + std::to_string(expected) + ")");
    }
  }
  return hdr;
}

PortableKvCheckpointInfo info_from_header(const RawHeader& hdr) {
  if (hdr.num_full_visits != model::NUM_FULL_VISITS &&
      hdr.num_full_visits != model::NUM_FULL_SLOTS_LAST_FULL) {
    throw std::runtime_error("kv_checkpoint: unsupported num_full_visits");
  }
  if (hdr.pos < 0) throw std::runtime_error("kv_checkpoint: negative pos");
  if (hdr.kv_format > 2u) throw std::runtime_error("kv_checkpoint: unsupported kv_format");

  const std::uint64_t expected_full_b =
      2u * static_cast<std::uint64_t>(hdr.num_full_visits) * static_cast<std::uint64_t>(hdr.pos) * hdr.row_bytes;
  if (hdr.full_kv_bytes != expected_full_b) {
    throw std::runtime_error("kv_checkpoint: full_kv_bytes disagrees with header geometry");
  }

  PortableKvCheckpointInfo info;
  info.pos = hdr.pos;
  info.max_ctx_at_save = hdr.max_ctx_at_save;
  info.act_dtype = hdr.act_dtype;
  info.kv_format = static_cast<PortableKvFormat>(hdr.kv_format);
  info.num_full_slots = hdr.num_full_visits;
  info.has_logits = hdr.has_logits != 0u;

  if ((hdr.kv_mode_flags & kKvModeFlagValid) != 0u) {
    if (hdr.kv_cache_mode_v2 > 1u) throw std::runtime_error("kv_checkpoint: unsupported kv_cache_mode");
    info.kv_last_full = (hdr.kv_cache_mode_v2 == 1u);
    const int want_slots = model::full_slot_count(info.kv_last_full);
    if (hdr.num_full_visits != want_slots) {
      throw std::runtime_error("kv_checkpoint: kv_cache_mode disagrees with num_full_visits");
    }
    if ((hdr.producer_flags & kProducerFlagValid) != 0u) {
      if (producer_trailer_tail_is_zero(hdr)) {
        throw std::runtime_error("kv_checkpoint: producer_flags set with zero trailer");
      }
      info.has_producer_identity = true;
      info.producer_dense_fp8 = hdr.producer_dense_fp8 != 0u;
      info.producer_prefill_chunk = hdr.producer_prefill_chunk;
      std::memcpy(info.producer_sha256.data(), hdr.producer_sha256, 32);
    }
  } else if (hdr.num_full_visits == model::NUM_FULL_VISITS) {
    info.kv_last_full = false;
    if ((hdr.producer_flags & kProducerFlagValid) != 0u && !producer_trailer_tail_is_zero(hdr)) {
      info.has_producer_identity = true;
      info.producer_dense_fp8 = hdr.producer_dense_fp8 != 0u;
      info.producer_prefill_chunk = hdr.producer_prefill_chunk;
      std::memcpy(info.producer_sha256.data(), hdr.producer_sha256, 32);
    }
  } else {
    if (hdr.producer_flags != 1u || !producer_trailer_tail_is_zero(hdr)) {
      throw std::runtime_error("kv_checkpoint: corrupt 4-slot header");
    }
    info.kv_last_full = true;
  }

  std::memcpy(info.prompt_sha256.data(), hdr.prompt_sha256, 32);
  std::memcpy(info.model_sha256.data(), hdr.model_sha256, 32);
  return info;
}

template <class T>
void hash_vec(Sha256& ctx, const std::vector<T>& v) noexcept {
  const std::uint64_t bytes = static_cast<std::uint64_t>(v.size()) * sizeof(T);
  ctx.update(&bytes, sizeof(bytes));
  if (bytes > 0u) ctx.update(v.data(), static_cast<std::size_t>(bytes));
}

void hash_dense_matrix(Sha256& ctx, const PortableDenseMatrix& mat, std::vector<std::uint8_t>& scratch) {
  ctx.update(&mat.rows, sizeof(mat.rows));
  ctx.update(&mat.cols, sizeof(mat.cols));
  const std::uint8_t mode = mat.is_fp8 ? 1u : (mat.is_q4 ? 2u : 0u);
  ctx.update(&mode, sizeof(mode));
  if (mat.is_fp8) {
    ctx.update(&mat.fp8_weights.bytes, sizeof(mat.fp8_weights.bytes));
    if (mat.fp8_weights.bytes > 0u) {
      scratch.resize(mat.fp8_weights.bytes);
      mat.fp8_weights.copy_to_host(scratch.data(), mat.fp8_weights.bytes);
      ctx.update(scratch.data(), mat.fp8_weights.bytes);
    }
    ctx.update(&mat.fp8_scales.bytes, sizeof(mat.fp8_scales.bytes));
    if (mat.fp8_scales.bytes > 0u) {
      scratch.resize(mat.fp8_scales.bytes);
      mat.fp8_scales.copy_to_host(scratch.data(), mat.fp8_scales.bytes);
      ctx.update(scratch.data(), mat.fp8_scales.bytes);
    }
  } else if (mat.is_q4) {
    ctx.update(&mat.q4_nibbles.bytes, sizeof(mat.q4_nibbles.bytes));
    if (mat.q4_nibbles.bytes > 0u) {
      scratch.resize(mat.q4_nibbles.bytes);
      mat.q4_nibbles.copy_to_host(scratch.data(), mat.q4_nibbles.bytes);
      ctx.update(scratch.data(), mat.q4_nibbles.bytes);
    }
    ctx.update(&mat.q4_scales.bytes, sizeof(mat.q4_scales.bytes));
    if (mat.q4_scales.bytes > 0u) {
      scratch.resize(mat.q4_scales.bytes);
      mat.q4_scales.copy_to_host(scratch.data(), mat.q4_scales.bytes);
      ctx.update(scratch.data(), mat.q4_scales.bytes);
    }
  } else {
    hash_vec(ctx, mat.act_weights);
  }
}

}  // namespace

std::array<std::uint8_t, 32> compute_portable_tensor_sha256(
    std::string_view name,
    std::string_view dtype,
    std::span<const std::int64_t> shape,
    const void* data,
    std::uint64_t bytes) noexcept {
  std::vector<std::array<std::uint8_t, 32>> chunk_shas;
  if (bytes > 0u) {
    const std::size_t n_chunks =
        static_cast<std::size_t>((bytes + kSafetensorsHashChunkBytes - 1u) / kSafetensorsHashChunkBytes);
    chunk_shas.reserve(n_chunks);
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t done = 0u;
    while (done < bytes) {
      const std::size_t take =
          static_cast<std::size_t>(std::min<std::uint64_t>(bytes - done, kSafetensorsHashChunkBytes));
      chunk_shas.push_back(sha256_bytes(p + done, take));
      done += take;
    }
  }
  return finalize_tensor_sha256(name, dtype, shape, bytes, chunk_shas);
}

std::array<std::uint8_t, 32> compute_portable_model_package_sha256(
    const SafetensorsModel& opened_model,
    const std::optional<std::string>& config_bytes,
    const std::optional<std::string>& quant_bytes,
    const std::optional<std::string>& index_bytes,
    const std::map<std::string, std::array<std::uint8_t, 32>>& precomputed_tensor_shas,
    int num_threads,
    const std::function<void(std::uint64_t, std::uint64_t)>& progress_cb) {
  const std::vector<std::string> all_names = opened_model.names();
  if (all_names.empty()) {
    throw std::runtime_error("portable: opened SafetensorsModel contains zero tensors");
  }

  std::map<std::string, std::array<std::uint8_t, 32>> merged = precomputed_tensor_shas;
  std::vector<std::string> missing;
  missing.reserve(all_names.size());
  std::uint64_t total_bytes = 0u;
  std::uint64_t precomputed_bytes = 0u;
  for (const auto& name : all_names) {
    const std::uint64_t tb = opened_model.at(name)->bytes;
    total_bytes += tb;
    if (merged.find(name) == merged.end()) {
      missing.push_back(name);
    } else {
      precomputed_bytes += tb;
    }
  }

  std::atomic<std::uint64_t> done_bytes{precomputed_bytes};
  if (progress_cb && total_bytes > 0u) {
    progress_cb(precomputed_bytes, total_bytes);
  }

  if (!missing.empty()) {
    int nw = num_threads > 0 ? num_threads : static_cast<int>(std::thread::hardware_concurrency());
    nw = std::clamp(nw > 0 ? nw : 4, 1, std::min<int>(8, static_cast<int>(missing.size())));
    std::vector<std::array<std::uint8_t, 32>> computed(missing.size());
    std::exception_ptr first_err;
    std::mutex err_mu;

    if (nw <= 1) {
      std::vector<std::byte> scratch;
      std::uint64_t last_reported = precomputed_bytes;
      const auto on_single = [&](std::uint64_t now) {
        if (progress_cb && total_bytes > 0u && (now - last_reported >= (32ull << 20) || now >= total_bytes)) {
          last_reported = now;
          progress_cb(std::min(now, total_bytes), total_bytes);
        }
      };
      for (std::size_t i = 0; i < missing.size(); ++i) {
        const SafetensorsRef ref = opened_model.at(missing[i]);
        computed[i] = hash_safetensors_tensor_fd(*ref.file, *ref.tensor, scratch, &done_bytes, on_single);
      }
    } else {
      auto worker_fn = [&](std::size_t begin, std::size_t end) {
        std::vector<std::byte> scratch;
        for (std::size_t i = begin; i < end; ++i) {
          try {
            const SafetensorsRef ref = opened_model.at(missing[i]);
            computed[i] = hash_safetensors_tensor_fd(*ref.file, *ref.tensor, scratch, &done_bytes);
          } catch (...) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (!first_err) first_err = std::current_exception();
            return;
          }
        }
      };

      std::vector<std::future<void>> workers;
      workers.reserve(nw);
      for (int tid = 0; tid < nw; ++tid) {
        const std::size_t b = (missing.size() * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nw);
        const std::size_t e = (missing.size() * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nw);
        workers.push_back(std::async(std::launch::async, [&, b, e]() { worker_fn(b, e); }));
      }
      if (progress_cb && total_bytes > 0u) {
        // Invoke progress_cb strictly on the calling thread (safe for JNIEnv*) while workers run.
        std::uint64_t last_reported = precomputed_bytes;
        while (true) {
          bool all_done = true;
          for (auto& fut : workers) {
            if (fut.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready) {
              all_done = false;
              break;
            }
          }
          const std::uint64_t now = std::min(done_bytes.load(std::memory_order_relaxed), total_bytes);
          if (now > last_reported) {
            last_reported = now;
            progress_cb(now, total_bytes);
          }
          if (all_done) break;
        }
      }
      for (auto& w : workers) w.get();
    }
    if (first_err) std::rethrow_exception(first_err);
    for (std::size_t i = 0; i < missing.size(); ++i) {
      merged.emplace(missing[i], computed[i]);
    }
  }
  if (progress_cb && total_bytes > 0u) {
    progress_cb(total_bytes, total_bytes);
  }

  Sha256 ctx;
  static constexpr char kDomain[] = "INGINE_MODEL_PKG_V2";
  ctx.update(kDomain, sizeof(kDomain) - 1);
  hash_optional_blob(ctx, "config.json", config_bytes);
  hash_optional_blob(ctx, "hf_quant_config.json", quant_bytes);
  hash_optional_blob(ctx, "model.safetensors.index.json", index_bytes);
  const std::uint64_t n_tensors = static_cast<std::uint64_t>(all_names.size());
  hash_tagged_bytes(ctx, "num_tensors", &n_tensors, sizeof(n_tensors));
  for (const auto& name : all_names) {
    const auto it = merged.find(name);
    if (it == merged.end()) {
      throw std::runtime_error("portable: missing tensor digest for " + name);
    }
    hash_tagged_bytes(ctx, "tensor_name", name.data(), name.size());
    ctx.update(it->second.data(), it->second.size());
  }
  return ctx.finish();
}

std::array<std::uint8_t, 32> compute_portable_weights_content_sha256(const PortableWeights& w) {
  Sha256 ctx;
  static constexpr char kDomain[] = "INGINE_PORTABLE_MEM_WEIGHTS_V1";
  ctx.update(kDomain, sizeof(kDomain) - 1);
  ctx.update(&w.vocab_size, sizeof(w.vocab_size));
  ctx.update(&w.unpadded_vocab_size, sizeof(w.unpadded_vocab_size));
  ctx.update(&w.num_experts, sizeof(w.num_experts));
  const std::uint8_t flags[2] = {w.embed_is_q4 ? std::uint8_t(1u) : std::uint8_t(0u),
                                 w.dense_fp8 ? std::uint8_t(1u) : std::uint8_t(0u)};
  ctx.update(flags, sizeof(flags));
  ctx.update(w.config_sha256.data(), w.config_sha256.size());
  hash_vec(ctx, w.embed_q4);
  hash_vec(ctx, w.embed_act);
  hash_vec(ctx, w.embed_norm);
  hash_vec(ctx, w.message_queries);
  hash_vec(ctx, w.final_query);
  hash_vec(ctx, w.final_norm);

  std::vector<std::uint8_t> scratch;
  const std::uint64_t n_layers = static_cast<std::uint64_t>(w.layers.size());
  ctx.update(&n_layers, sizeof(n_layers));
  for (const auto& lw : w.layers) {
    ctx.update(&lw.idx, sizeof(lw.idx));
    const std::uint8_t lf[2] = {lw.full ? std::uint8_t(1u) : std::uint8_t(0u),
                                lw.loop ? std::uint8_t(1u) : std::uint8_t(0u)};
    ctx.update(lf, sizeof(lf));
    hash_vec(ctx, lw.q_scale);
    hash_vec(ctx, lw.r_scale);
    hash_vec(ctx, lw.rel_proj);
    hash_vec(ctx, lw.k_static);
    hash_vec(ctx, lw.v_static);
    hash_vec(ctx, lw.k_conv);
    hash_vec(ctx, lw.v_conv);
    hash_vec(ctx, lw.attn_conv);
    hash_vec(ctx, lw.mlp_conv);
    hash_vec(ctx, lw.router_act);
    hash_vec(ctx, lw.router_bias);
    hash_vec(ctx, lw.attn_query);
    hash_vec(ctx, lw.mlp_query);
    hash_vec(ctx, lw.attn_norm_mix);
    hash_vec(ctx, lw.attn_norm3);
    hash_vec(ctx, lw.mlp_norm1);
    hash_vec(ctx, lw.qkv_gate_down);
    hash_vec(ctx, lw.qkv_gate_forget16);
    hash_vec(ctx, lw.qkv_gate_gain16);
    hash_vec(ctx, lw.mlp_gate_down);
    hash_vec(ctx, lw.mlp_gate_forget16);
    hash_vec(ctx, lw.mlp_gate_gain16);
    hash_dense_matrix(ctx, lw.wproj_all, scratch);
    hash_dense_matrix(ctx, lw.wproj_qgrs, scratch);
    hash_dense_matrix(ctx, lw.wproj_k, scratch);
    hash_dense_matrix(ctx, lw.wproj_v, scratch);
    hash_dense_matrix(ctx, lw.wproj_kdyn, scratch);
    hash_dense_matrix(ctx, lw.wproj_vdyn, scratch);
    hash_dense_matrix(ctx, lw.wo, scratch);
    ctx.update(&lw.experts.w13_bits, sizeof(lw.experts.w13_bits));
    ctx.update(&lw.experts.w2_bits, sizeof(lw.experts.w2_bits));
    hash_vec(ctx, lw.experts.w13_codes);
    hash_vec(ctx, lw.experts.w13_rin);
    hash_vec(ctx, lw.experts.w13_rout);
    hash_vec(ctx, lw.experts.w2_codes);
    hash_vec(ctx, lw.experts.w2_rin);
    hash_vec(ctx, lw.experts.w2_rout);
  }
  const std::uint64_t n_slabs = static_cast<std::uint64_t>(w.unembed_slabs.size());
  ctx.update(&n_slabs, sizeof(n_slabs));
  for (const auto& slab : w.unembed_slabs) {
    hash_dense_matrix(ctx, slab, scratch);
  }
  return ctx.finish();
}

std::array<std::uint8_t, 32> compute_portable_producer_sha256(const PortableProducerIdentity& id) noexcept {
  Sha256 ctx;
  static constexpr char kDomain[] = "INGCKPT1_PORTABLE_PRODUCER_V2";
  ctx.update(kDomain, sizeof(kDomain) - 1);
  ctx.update(id.config_sha256.data(), id.config_sha256.size());
  ctx.update(id.package_sha256.data(), id.package_sha256.size());
  ctx.update(&id.act_dtype, sizeof(id.act_dtype));
  const std::uint8_t dense_fp8 = id.dense_fp8 ? 1u : 0u;
  ctx.update(&dense_fp8, sizeof(dense_fp8));
  const std::uint32_t kv_fmt = static_cast<std::uint32_t>(id.kv_format);
  ctx.update(&kv_fmt, sizeof(kv_fmt));
  ctx.update(&id.prefill_chunk, sizeof(id.prefill_chunk));
  const std::uint8_t last_full = id.kv_last_full ? 1u : 0u;
  ctx.update(&last_full, sizeof(last_full));
  hash_tagged_bytes(ctx, "backend", id.backend_name.data(), id.backend_name.size());
  return ctx.finish();
}

void PortableState::reset() noexcept {
  std::fill(k_ring.begin(), k_ring.end(), 0u);
  std::fill(v_ring.begin(), v_ring.end(), 0u);
  std::fill(ring_pos.begin(), ring_pos.end(), -1);
  std::fill(k_full.begin(), k_full.end(), 0u);
  std::fill(v_full.begin(), v_full.end(), 0u);
  std::fill(conv_k.begin(), conv_k.end(), 0.0f);
  std::fill(conv_v.begin(), conv_v.end(), 0.0f);
  std::fill(conv_attn.begin(), conv_attn.end(), 0.0f);
  std::fill(conv_mlp.begin(), conv_mlp.end(), 0.0f);
  std::fill(last_logits.begin(), last_logits.end(), 0.0f);
  has_logits = false;
  length = 0;
  history_tokens.clear();
  std::fill(thermal_heat.begin(), thermal_heat.end(), 0.0f);
  thermal_min_qpos = 0;
}

std::size_t PortableState::allocated_bytes() const noexcept {
  return k_ring.size() * sizeof(std::uint16_t) +
         v_ring.size() * sizeof(std::uint16_t) +
         ring_pos.size() * sizeof(std::int64_t) +
         k_full.size() + v_full.size() +
         (conv_k.size() + conv_v.size() + conv_attn.size() + conv_mlp.size() + last_logits.size()) * sizeof(float);
}

PortableKvCheckpointInfo inspect_portable_kv_checkpoint(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("kv_checkpoint: cannot open " + path.string() + ": " + std::strerror(errno));
  }
  try {
    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0) throw std::runtime_error("kv_checkpoint: fstat failed");
    const RawHeader hdr = read_header(fd, static_cast<std::uint64_t>(st_buf.st_size), 0u);
    const std::uint64_t min_bytes = std::uint64_t(hdr.header_bytes) + hdr.swa_bytes + hdr.full_kv_bytes;
    if (hdr.has_logits) {
      if (static_cast<std::uint64_t>(st_buf.st_size) <= min_bytes ||
          (static_cast<std::uint64_t>(st_buf.st_size) - min_bytes) % sizeof(float) != 0u) {
        throw std::runtime_error("kv_checkpoint: corrupt logits tail");
      }
    } else if (static_cast<std::uint64_t>(st_buf.st_size) != min_bytes) {
      throw std::runtime_error("kv_checkpoint: file size mismatch");
    }
    ::close(fd);
    return info_from_header(hdr);
  } catch (...) {
    ::close(fd);
    throw;
  }
}

void save_portable_kv_checkpoint(const PortableState& st,
                                 std::span<const std::int32_t> prompt_prefix,
                                 const std::filesystem::path& out_path,
                                 const PortableProducerIdentity& producer) {
  if (!producer.valid) {
    throw std::invalid_argument("kv_checkpoint: valid PortableProducerIdentity is required");
  }
  const int pos = static_cast<int>(prompt_prefix.size());
  if (pos < 0 || pos > st.max_ctx) {
    throw std::invalid_argument("kv_checkpoint: save pos outside [0, max_ctx]");
  }
  if (!out_path.parent_path().empty()) {
    std::filesystem::create_directories(out_path.parent_path());
  }
  const std::filesystem::path tmp_path = out_path.string() + ".tmp." + std::to_string(int(::getpid()));
  const int fd = ::open(tmp_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (fd < 0) {
    throw std::runtime_error("kv_checkpoint: cannot create " + tmp_path.string() + ": " + std::strerror(errno));
  }

  const int nfull = st.num_full_slots();
  const std::uint64_t row_b = st.full_row_bytes();
  const std::uint64_t swa_b = expected_swa_bytes(st);
  const std::uint64_t per_visit_half = static_cast<std::uint64_t>(pos) * row_b;
  const std::uint64_t full_b = 2u * static_cast<std::uint64_t>(nfull) * per_visit_half;

  RawHeader hdr{};
  std::memcpy(hdr.magic, kMagic, 8);
  hdr.version = kVersion;
  hdr.header_bytes = kHeaderBytes;
  hdr.act_dtype = static_cast<std::uint32_t>(kActDType);
  hdr.kv_format = static_cast<std::uint32_t>(st.kv_format);
  hdr.max_ctx_at_save = st.max_ctx;
  hdr.pos = pos;
  hdr.num_full_visits = nfull;
  hdr.num_sliding_visits = model::NUM_SLIDING_VISITS;
  hdr.window = model::WINDOW;
  hdr.num_visits = model::NUM_VISITS;
  hdr.conv_k = model::CONV_K;
  hdr.has_logits = (st.has_logits && !st.last_logits.empty()) ? 1u : 0u;
  hdr.row_bytes = row_b;
  hdr.swa_bytes = swa_b;
  hdr.full_kv_bytes = full_b;
  hdr.kv_mode_flags = kKvModeFlagValid;
  hdr.kv_cache_mode_v2 = st.kv_last_full ? 1u : 0u;

  const auto psha = sha256_bytes(prompt_prefix.data(), prompt_prefix.size_bytes());
  std::memcpy(hdr.prompt_sha256, psha.data(), 32);
  std::memcpy(hdr.model_sha256, producer.config_sha256.data(), 32);

  hdr.producer_flags = kProducerFlagValid;
  hdr.producer_dense_fp8 = producer.dense_fp8 ? 1u : 0u;
  hdr.producer_prefill_chunk = producer.prefill_chunk;
  hdr.producer_reserved = 0u;
  std::memcpy(hdr.producer_sha256, producer.producer_sha256.data(), 32);

  try {
    std::uint8_t page[kHeaderBytes]{};
    std::memcpy(page, &hdr, sizeof(RawHeader));
    write_all(fd, page, kHeaderBytes);

    write_all(fd, st.k_ring.data(), st.k_ring.size() * sizeof(std::uint16_t));
    write_all(fd, st.v_ring.data(), st.v_ring.size() * sizeof(std::uint16_t));
    write_all(fd, st.ring_pos.data(), st.ring_pos.size() * sizeof(std::int64_t));
    write_all(fd, st.conv_k.data(), st.conv_k.size() * sizeof(float));
    write_all(fd, st.conv_v.data(), st.conv_v.size() * sizeof(float));
    write_all(fd, st.conv_attn.data(), st.conv_attn.size() * sizeof(float));
    write_all(fd, st.conv_mlp.data(), st.conv_mlp.size() * sizeof(float));

    if (pos > 0) {
      for (int fi = 0; fi < nfull; ++fi) {
        write_all(fd, st.k_full_at(fi), static_cast<std::size_t>(per_visit_half));
        write_all(fd, st.v_full_at(fi), static_cast<std::size_t>(per_visit_half));
      }
    }
    if (hdr.has_logits) {
      write_all(fd, st.last_logits.data(), st.last_logits.size() * sizeof(float));
    }
    if (::fsync(fd) != 0) throw std::runtime_error("kv_checkpoint: fsync failed");
    if (::close(fd) != 0) throw std::runtime_error("kv_checkpoint: close failed");
    std::error_code rec;
    std::filesystem::rename(tmp_path, out_path, rec);
    if (rec) {
      throw std::runtime_error("kv_checkpoint: atomic rename failed: " + rec.message());
    }
    fsync_parent_dir(out_path);
  } catch (...) {
    ::close(fd);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    throw;
  }
}

PortableKvLoadResult load_portable_kv_checkpoint_checked(
    PortableState& st,
    std::span<const std::int32_t> full_prompt,
    const std::filesystem::path& path,
    const PortableProducerIdentity& expected_producer) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("kv_checkpoint: cannot open " + path.string() + ": " + std::strerror(errno));
  }
  bool mutated = false;
  try {
    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0) throw std::runtime_error("kv_checkpoint: fstat failed");
    const std::uint32_t expect_logits_v = static_cast<std::uint32_t>(st.last_logits.size());
    const RawHeader hdr = read_header(fd, static_cast<std::uint64_t>(st_buf.st_size), expect_logits_v);
    const PortableKvCheckpointInfo info = info_from_header(hdr);

    auto reject = [&](std::string reason) -> PortableKvLoadResult {
      ::close(fd);
      return PortableKvLoadResult{false, 0, std::move(reason), info};
    };

    if (!expected_producer.valid) {
      return reject("runtime producer identity is not valid");
    }
    if (!info.has_producer_identity) {
      return reject("checkpoint lacks verified producer identity (legacy config-only header)");
    }
    if (hdr.act_dtype != static_cast<std::uint32_t>(kActDType)) {
      return reject("activation dtype mismatch");
    }
    if (info.kv_format != st.kv_format || hdr.row_bytes != st.full_row_bytes()) {
      return reject("kv_format or row_bytes mismatch");
    }
    if (info.kv_last_full != st.kv_last_full || info.num_full_slots != st.num_full_slots()) {
      return reject("kv_last_full mode mismatch");
    }
    if (hdr.num_sliding_visits != model::NUM_SLIDING_VISITS || hdr.window != model::WINDOW ||
        hdr.num_visits != model::NUM_VISITS || hdr.conv_k != model::CONV_K) {
      return reject("architecture geometry mismatch");
    }
    if (hdr.swa_bytes != expected_swa_bytes(st)) {
      return reject("SWA byte size mismatch");
    }
    if (hdr.pos <= 0 || hdr.pos > st.max_ctx || static_cast<std::size_t>(hdr.pos) > full_prompt.size()) {
      return reject("checkpoint pos out of bounds for prompt/max_ctx");
    }
    if (static_cast<std::size_t>(hdr.pos) == full_prompt.size() && !info.has_logits) {
      return reject("exact-length checkpoint lacks logits tail");
    }
    if (std::memcmp(hdr.model_sha256, expected_producer.config_sha256.data(), 32) != 0) {
      return reject("model config SHA-256 mismatch");
    }
    if (info.producer_dense_fp8 != expected_producer.dense_fp8 ||
        info.producer_prefill_chunk != expected_producer.prefill_chunk) {
      return reject("producer runtime settings mismatch (dense_fp8/prefill_chunk)");
    }
    if (std::memcmp(info.producer_sha256.data(), expected_producer.producer_sha256.data(), 32) != 0) {
      return reject("producer/weight package SHA-256 mismatch");
    }
    const auto actual_psha = sha256_bytes(full_prompt.data(), static_cast<std::size_t>(hdr.pos) * sizeof(std::int32_t));
    if (std::memcmp(hdr.prompt_sha256, actual_psha.data(), 32) != 0) {
      return reject("prompt prefix SHA-256 mismatch");
    }

    mutated = true;
    std::uint64_t off = hdr.header_bytes;
    auto read_vec = [&](void* dst, std::size_t bytes) {
      pread_all(fd, dst, bytes, off);
      off += bytes;
    };
    read_vec(st.k_ring.data(), st.k_ring.size() * sizeof(std::uint16_t));
    read_vec(st.v_ring.data(), st.v_ring.size() * sizeof(std::uint16_t));
    read_vec(st.ring_pos.data(), st.ring_pos.size() * sizeof(std::int64_t));
    read_vec(st.conv_k.data(), st.conv_k.size() * sizeof(float));
    read_vec(st.conv_v.data(), st.conv_v.size() * sizeof(float));
    read_vec(st.conv_attn.data(), st.conv_attn.size() * sizeof(float));
    read_vec(st.conv_mlp.data(), st.conv_mlp.size() * sizeof(float));

    const std::size_t per_visit_half = static_cast<std::size_t>(hdr.pos) * st.full_row_bytes();
    if (hdr.pos > 0) {
      for (int fi = 0; fi < st.num_full_slots(); ++fi) {
        read_vec(st.k_full_at(fi), per_visit_half);
        read_vec(st.v_full_at(fi), per_visit_half);
      }
    }
    if (hdr.has_logits && !st.last_logits.empty()) {
      read_vec(st.last_logits.data(), st.last_logits.size() * sizeof(float));
      st.has_logits = true;
    } else {
      st.has_logits = false;
    }
    st.length = hdr.pos;
    st.history_tokens.assign(full_prompt.begin(), full_prompt.begin() + hdr.pos);
    ::close(fd);
    return PortableKvLoadResult{true, hdr.pos, "", info};
  } catch (...) {
    if (mutated) st.reset();
    ::close(fd);
    throw;
  }
}

int load_portable_kv_checkpoint(PortableState& st,
                                std::span<const std::int32_t> full_prompt,
                                const std::filesystem::path& path,
                                const PortableProducerIdentity& expected_producer) {
  const PortableKvLoadResult res = load_portable_kv_checkpoint_checked(st, full_prompt, path, expected_producer);
  if (!res.loaded) {
    throw std::runtime_error("kv_checkpoint: " + res.reject_reason);
  }
  return res.pos;
}

}  // namespace ingine::portable
