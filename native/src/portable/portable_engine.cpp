#include "portable/portable_model.h"
#include "portable/portable_ops.h"

#include "core/hal.h"
#include "core/ops.h"
#include "core/safetensors.h"
#include "ingine/generator.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ingine::portable {
namespace {

namespace fs = std::filesystem;

constexpr int H = model::HIDDEN;
constexpr int I = model::INTER;
constexpr int kMaxMoeSubBatch = 4;        // <= 32 unique experts/call (< 64 MiB Vulkan DeviceBuffer)
constexpr int kMaxUnembedSlabRows = 32768;  // <= 75.5 MiB/slab (< 128 MiB maxStorageBufferRange)

std::optional<std::string> read_exact_file_bytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return std::nullopt;
  const std::ifstream::pos_type sz = in.tellg();
  if (sz < 0) return std::nullopt;
  std::string out(static_cast<std::size_t>(sz), '\0');
  in.seekg(0, std::ios::beg);
  if (sz > 0 && !in.read(out.data(), sz)) {
    throw std::runtime_error("portable: failed reading " + path.string());
  }
  return out;
}

std::array<std::uint8_t, 32> sha256_blob_bytes(const void* data, std::size_t len) noexcept {
  // Hash raw metadata file via compute_portable_tensor_sha256? Wait: for config_sha256 legacy header field
  // we use direct SHA-256 of config.json bytes. Let's compute SHA-256 via portable_kv_checkpoint or inline.
  // Minimal FIPS 180-4 helper matching sha256_file_or_zero.
  static constexpr std::uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  auto rotr = [](std::uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); };
  std::uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::uint8_t buf[64]{};
  std::size_t blen = 0;
  auto xform = [&](const std::uint8_t* blk) noexcept {
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (std::uint32_t(blk[4 * i]) << 24) | (std::uint32_t(blk[4 * i + 1]) << 16) |
             (std::uint32_t(blk[4 * i + 2]) << 8) | std::uint32_t(blk[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ ((~e) & g)) + k[i] + w[i];
      const std::uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  };
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::size_t rem = len;
  while (rem >= 64) {
    xform(p);
    p += 64;
    rem -= 64;
  }
  if (rem > 0) std::memcpy(buf, p, rem);
  blen = rem;
  buf[blen++] = 0x80u;
  if (blen > 56) {
    std::memset(buf + blen, 0, 64 - blen);
    xform(buf);
    blen = 0;
  }
  std::memset(buf + blen, 0, 56 - blen);
  const std::uint64_t total_bits = static_cast<std::uint64_t>(len) * 8u;
  for (int i = 0; i < 8; ++i) buf[56 + i] = static_cast<std::uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
  xform(buf);
  std::array<std::uint8_t, 32> out{};
  for (int i = 0; i < 8; ++i) {
    out[4 * i] = static_cast<std::uint8_t>((h[i] >> 24) & 0xffu);
    out[4 * i + 1] = static_cast<std::uint8_t>((h[i] >> 16) & 0xffu);
    out[4 * i + 2] = static_cast<std::uint8_t>((h[i] >> 8) & 0xffu);
    out[4 * i + 3] = static_cast<std::uint8_t>(h[i] & 0xffu);
  }
  return out;
}

std::vector<float> decode_tensor_f32(
    const SafetensorsModel& m,
    const std::string& name,
    std::map<std::string, std::array<std::uint8_t, 32>>* sha_cache = nullptr) {
  const SafetensorsRef ref = m.at(name);
  const std::vector<std::byte> raw = m.read(name);
  if (sha_cache) {
    sha_cache->emplace(name, compute_portable_tensor_sha256(name, ref->dtype, ref->shape, raw.data(), raw.size()));
  }
  const std::size_t n = static_cast<std::size_t>(ref->numel());
  std::vector<float> out(n);
  if (ref->dtype == "F32") {
    std::memcpy(out.data(), raw.data(), n * sizeof(float));
  } else if (ref->dtype == "BF16") {
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t b = 0;
      std::memcpy(&b, raw.data() + 2 * i, 2);
      out[i] = act::host_bf16_bits_to_float(b);
    }
  } else if (ref->dtype == "F16") {
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t b = 0;
      std::memcpy(&b, raw.data() + 2 * i, 2);
      out[i] = act::host_fp16_bits_to_float(b);
    }
  } else {
    throw std::runtime_error("portable: unsupported float tensor dtype " + ref->dtype + " on " + name);
  }
  return out;
}

std::vector<std::uint16_t> to_act_vec(const std::vector<float>& f32) {
  std::vector<std::uint16_t> out(f32.size());
  for (std::size_t i = 0; i < f32.size(); ++i) out[i] = detail::float_to_act(f32[i]);
  return out;
}

PortableDenseMatrix upload_fp8_slice(const std::uint8_t* w,
                                     const float* scales,
                                     int rows,
                                     int cols) {
  PortableDenseMatrix d;
  d.rows = rows;
  d.cols = cols;
  d.is_fp8 = true;
  if (rows > 0 && cols > 0) {
    d.fp8_weights = DeviceBuffer(static_cast<std::size_t>(rows) * cols);
    d.fp8_weights.copy_from_host(w, static_cast<std::size_t>(rows) * cols);
    d.fp8_scales = DeviceBuffer(static_cast<std::size_t>(rows) * sizeof(float));
    d.fp8_scales.copy_from_host(scales, static_cast<std::size_t>(rows) * sizeof(float));
  }
  return d;
}

int parse_exl3_bits(const std::string& dt) {
  if (dt == "exl3_2") return 2;
  if (dt == "exl3_3") return 3;
  throw std::runtime_error("portable: expected exl3_2 or exl3_3 in hf_quant_config.json, got " + dt);
}

struct LayerExpertEntry {
  int bits = 0;
  SafetensorsRef w_ref;
  SafetensorsRef rin_ref;
  SafetensorsRef rout_ref;
  std::size_t code_stride = 0;
  std::size_t rin_stride = 0;
  std::size_t rout_stride = 0;
  // Preloaded host copies of all experts' tiny rin/rout vectors (~47.25 MiB across all 24 layers),
  // eliminating 4 of 6 random disk seeks per missed expert.
  std::vector<std::uint8_t> rin_host;
  std::vector<std::uint8_t> rout_host;
};

constexpr std::size_t align_up_256(std::size_t n) noexcept {
  return (n + 255u) & ~std::size_t(255u);
}

constexpr std::size_t align_up_4096(std::size_t n) noexcept {
  return (n + 4095u) & ~std::size_t(4095u);
}

struct CombinedExpertLayout {
  std::size_t w13_code_stride = 0;
  std::size_t w13_rin_off = 0;
  std::size_t w13_rin_stride = 0;
  std::size_t w13_rout_off = 0;
  std::size_t w13_rout_stride = 0;
  std::size_t w2_code_off = 0;
  std::size_t w2_code_stride = 0;
  std::size_t w2_rin_off = 0;
  std::size_t w2_rin_stride = 0;
  std::size_t w2_rout_off = 0;
  std::size_t w2_rout_stride = 0;
  std::size_t slot_bytes = 0;
  std::size_t data_bytes = 0;

  static CombinedExpertLayout from(const LayerExpertEntry& w13, const LayerExpertEntry& w2) noexcept {
    CombinedExpertLayout L;
    L.w13_code_stride = w13.code_stride;
    L.w13_rin_stride = w13.rin_stride;
    L.w13_rout_stride = w13.rout_stride;
    L.w2_code_stride = w2.code_stride;
    L.w2_rin_stride = w2.rin_stride;
    L.w2_rout_stride = w2.rout_stride;
    L.w13_rin_off = align_up_256(w13.code_stride);
    L.w13_rout_off = align_up_256(L.w13_rin_off + w13.rin_stride);
    L.w2_code_off = align_up_256(L.w13_rout_off + w13.rout_stride);
    L.w2_rin_off = align_up_256(L.w2_code_off + w2.code_stride);
    L.w2_rout_off = align_up_256(L.w2_rin_off + w2.rin_stride);
    L.slot_bytes = align_up_256(L.w2_rout_off + w2.rout_stride);
    L.data_bytes = w13.code_stride + w13.rin_stride + w13.rout_stride +
                   w2.code_stride + w2.rin_stride + w2.rout_stride;
    return L;
  }
};

struct ExpertSlab;

struct ExpertSlot {
  static constexpr std::uint32_t kEmptyKey = 0xffffffffu;
  ExpertSlab* slab = nullptr;
  std::size_t base_off = 0;
  CombinedExpertLayout layout{};
  std::uint32_t key = kEmptyKey;
  std::uint32_t pin_count = 0;
  std::uint32_t freq = 0;
  bool in_lru = false;
  std::list<ExpertSlot*>::iterator lru_it{};

  std::uint8_t* base_ptr() const noexcept;
  void* w13_codes() const noexcept { return base_ptr(); }
  void* w13_rin() const noexcept { return base_ptr() + layout.w13_rin_off; }
  void* w13_rout() const noexcept { return base_ptr() + layout.w13_rout_off; }
  void* w2_codes() const noexcept { return base_ptr() + layout.w2_code_off; }
  void* w2_rin() const noexcept { return base_ptr() + layout.w2_rin_off; }
  void* w2_rout() const noexcept { return base_ptr() + layout.w2_rout_off; }
};

struct ExpertSlab {
  DeviceBuffer buffer;
  std::size_t slot_bytes = 0;
  std::size_t num_slots = 0;
  std::size_t active_slots = 0;  // cached or pinned
  std::vector<ExpertSlot> slots;
};

std::uint8_t* ExpertSlot::base_ptr() const noexcept {
  return static_cast<std::uint8_t*>(slab->buffer.p) + base_off;
}

// Lightweight persistent thread pool for concurrent UFS pread directly into mapped Vulkan slabs.
class FetchThreadPool {
 public:
  explicit FetchThreadPool(int n_workers) {
    const int n = std::clamp(n_workers, 1, 8);
    workers_.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }
  ~FetchThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
  }
  void run_batch(const std::vector<std::function<void()>>& tasks) {
    if (tasks.empty()) return;
    if (tasks.size() == 1u) {
      tasks[0]();
      return;
    }
    std::exception_ptr first_exc;
    std::mutex exc_mu;
    const std::size_t bg = tasks.size() - 1u;
    std::size_t remaining = bg;
    std::mutex done_mu;
    std::condition_variable done_cv;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (std::size_t i = 1u; i < tasks.size(); ++i) {
        const auto& fn = tasks[i];
        queue_.push_back([&, fn]() {
          try {
            fn();
          } catch (...) {
            std::lock_guard<std::mutex> elk(exc_mu);
            if (!first_exc) first_exc = std::current_exception();
          }
          // Decrement and notify strictly while holding done_mu so the caller cannot
          // observe remaining == 0 and destroy stack-local done_mu/done_cv before we unlock.
          std::lock_guard<std::mutex> dlk(done_mu);
          if (--remaining == 0u) {
            done_cv.notify_one();
          }
        });
      }
    }
    if (bg == 1u) {
      cv_.notify_one();
    } else {
      cv_.notify_all();
    }
    try {
      tasks[0]();
    } catch (...) {
      std::lock_guard<std::mutex> elk(exc_mu);
      if (!first_exc) first_exc = std::current_exception();
    }
    {
      std::unique_lock<std::mutex> dlk(done_mu);
      done_cv.wait(dlk, [&]() { return remaining == 0u; });
    }
    if (first_exc) std::rethrow_exception(first_exc);
  }

  void parallel_for(int count, void (*body)(void*, int), void* body_ctx) noexcept {
    if (count <= 0) return;
    if (count == 1 || workers_.empty()) {
      for (int i = 0; i < count; ++i) body(body_ctx, i);
      return;
    }
    std::atomic<int> remaining{count - 1};
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (int i = 1; i < count; ++i) {
        queue_.push_back([body, body_ctx, i, &remaining]() {
          body(body_ctx, i);
          remaining.fetch_sub(1, std::memory_order_release);
        });
      }
    }
    cv_.notify_all();
    body(body_ctx, 0);
    while (remaining.load(std::memory_order_acquire) > 0) {
      std::this_thread::yield();
    }
  }

  static void parallel_for_thunk(void* ctx, int count, void (*body)(void*, int), void* body_ctx) noexcept {
    static_cast<FetchThreadPool*>(ctx)->parallel_for(count, body, body_ctx);
  }

 private:
  void worker_loop() {
    for (;;) {
      std::function<void()> fn;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) return;
        fn = std::move(queue_.front());
        queue_.pop_front();
      }
      fn();
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> queue_;
  std::vector<std::thread> workers_;
  bool stop_ = false;
};

const std::array<float, 256>& portable_fp8_lut() noexcept {
  static const std::array<float, 256> lut = []() {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      t[static_cast<std::size_t>(i)] = ops::decode_fp8_e4m3fn(static_cast<std::uint8_t>(i));
    }
    return t;
  }();
  return lut;
}

PortableDenseMatrix upload_fp8_as_q4_slice(const std::uint8_t* w,
                                           const float* row_scales,
                                           int rows,
                                           int cols,
                                           FetchThreadPool* pool) {
  PortableDenseMatrix d;
  d.rows = rows;
  d.cols = cols;
  d.is_fp8 = false;
  d.is_q4 = true;
  if (rows <= 0 || cols <= 0) return d;
  if ((cols % 32) != 0) {
    throw std::invalid_argument("portable: Q4_0 dense upload requires cols % 32 == 0");
  }
  const int cols32 = cols / 32;
  const std::size_t nib_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2);
  const std::size_t sc_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols32) * sizeof(std::uint16_t);
  d.q4_nibbles = DeviceBuffer(nib_bytes);
  d.q4_scales = DeviceBuffer(sc_bytes);

  auto* dst_nib = static_cast<std::uint8_t*>(d.q4_nibbles.p);
  auto* dst_sc = static_cast<std::uint16_t*>(d.q4_scales.p);
  const auto& lut = portable_fp8_lut();

  auto quant_rows = [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const std::uint8_t* w_row = w + static_cast<std::size_t>(r) * cols;
      const float rs = row_scales[r];
      std::uint8_t* n_row = dst_nib + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols / 2);
      std::uint16_t* s_row = dst_sc + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols32);
      for (int b = 0; b < cols32; ++b) {
        const std::uint8_t* wb = w_row + static_cast<std::size_t>(b) * 32u;
        float vals[32];
        float max_abs = 0.0f;
        for (int i = 0; i < 32; ++i) {
          const float v = lut[wb[i]] * rs;
          vals[i] = v;
          const float av = std::fabs(v);
          if (av > max_abs) max_abs = av;
        }
        const std::uint16_t sc16 = act::host_float_to_fp16_bits(max_abs * (1.0f / 7.0f));
        const float sc_eff = act::host_fp16_bits_to_float(sc16);
        const float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
        s_row[b] = sc16;
        std::uint8_t* nb = n_row + static_cast<std::size_t>(b) * 16u;
        for (int i = 0; i < 16; ++i) {
          int q0 = static_cast<int>(std::lrintf(vals[2 * i] * inv_sc)) + 8;
          int q1 = static_cast<int>(std::lrintf(vals[2 * i + 1] * inv_sc)) + 8;
          q0 = std::clamp(q0, 0, 15);
          q1 = std::clamp(q1, 0, 15);
          nb[i] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        }
      }
    }
  };

  if (pool != nullptr && rows >= 256) {
    struct QuantCtx {
      decltype(quant_rows)* fn;
      int rows;
      int chunks;
    };
    const int chunks = std::min(16, rows / 64);
    QuantCtx qctx{&quant_rows, rows, chunks};
    pool->parallel_for(chunks, [](void* raw, int c) {
      auto* q = static_cast<QuantCtx*>(raw);
      const int r0 = (q->rows * c) / q->chunks;
      const int r1 = (q->rows * (c + 1)) / q->chunks;
      (*q->fn)(r0, r1);
    }, &qctx);
  } else {
    quant_rows(0, rows);
  }

  d.q4_nibbles.flush_host_writes(nib_bytes);
  d.q4_scales.flush_host_writes(sc_bytes);
  return d;
}

}  // namespace

struct PortableEngine::ExpertBacking {
  std::unique_ptr<SafetensorsModel> model;  // null when using synthetic weights
  std::array<LayerExpertEntry, model::LAYERS> w13_meta{};
  std::array<LayerExpertEntry, model::LAYERS> w2_meta{};
  std::array<CombinedExpertLayout, model::LAYERS> layouts{};

  // Direct unified Vulkan/CPU DeviceBuffer LRU slab pool keyed by ((layer << 9) | expert_id).
  // Cached experts sit directly in DEVICE_LOCAL|HOST_VISIBLE Vulkan slabs -> zero memcpy on hit!
  static constexpr std::size_t kMaxSlabBytes = 20ull << 20;
  std::size_t cap_bytes = 512ull << 20;
  std::size_t resident_bytes = 0;
  std::size_t total_slab_bytes = 0;
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t disk_read_bytes = 0;

  struct Bucket {
    std::vector<std::unique_ptr<ExpertSlab>> slabs;
    std::vector<ExpertSlot*> free_slots;
    std::size_t cap_bytes = 0;
    std::size_t resident_bytes = 0;
    std::size_t slab_bytes = 0;
  };
  std::unordered_map<std::size_t, Bucket> buckets;
  std::list<ExpertSlot*> lru;
  std::unordered_map<std::uint32_t, ExpertSlot*> index;
  std::unique_ptr<FetchThreadPool> pool;
  mutable std::mutex mu;

  static std::uint32_t make_key(int layer, int expert) noexcept {
    return (static_cast<std::uint32_t>(layer) << 9) | static_cast<std::uint32_t>(expert);
  }

  void ensure_pool(int num_threads) {
    if (!pool) {
      const int nw = num_threads > 0 ? std::min(num_threads, 6) : 6;
      pool = std::make_unique<FetchThreadPool>(nw);
    }
  }

  // Partition cap_bytes proportionally across expert size classes once at load time so
  // each size class evicts strictly within its own slab pool (zero cross-bucket slab thrash).
  void init_bucket_caps() {
    std::lock_guard<std::mutex> lock(mu);
    std::unordered_map<std::size_t, std::size_t> class_weight;
    std::size_t total_weight = 0;
    for (int l = 0; l < model::LAYERS; ++l) {
      if (layouts[l].slot_bytes == 0) continue;
      class_weight[layouts[l].slot_bytes] += layouts[l].data_bytes;
      total_weight += layouts[l].data_bytes;
    }
    if (total_weight == 0 || cap_bytes == 0) return;
    for (const auto& [sb, wt] : class_weight) {
      const double frac = static_cast<double>(wt) / static_cast<double>(total_weight);
      const std::size_t share = static_cast<std::size_t>(frac * static_cast<double>(cap_bytes));
      buckets[sb].cap_bytes = std::max<std::size_t>(share, sb * 8u);
    }
  }

  // Must hold `mu`. Evicts one unpinned LRU slot (preferring exact size class `prefer_slot_bytes`).
  ExpertSlot* evict_one_locked(std::size_t prefer_slot_bytes) {
    if (lru.empty()) return nullptr;
    ExpertSlot* victim = nullptr;
    int scanned = 0;
    for (auto rit = lru.rbegin(); rit != lru.rend() && scanned < 32; ++rit) {
      ExpertSlot* cand = *rit;
      if (cand->pin_count > 0) continue;
      if (prefer_slot_bytes != 0u && cand->layout.slot_bytes != prefer_slot_bytes) continue;
      ++scanned;
      if (cand->freq >= 2u && scanned < 12) {
        cand->freq >>= 1u;
        continue;
      }
      victim = cand;
      break;
    }
    if (!victim) {
      for (auto rit = lru.rbegin(); rit != lru.rend(); ++rit) {
        ExpertSlot* cand = *rit;
        if (cand->pin_count > 0) continue;
        if (prefer_slot_bytes != 0u && cand->layout.slot_bytes != prefer_slot_bytes) continue;
        victim = cand;
        break;
      }
    }
    if (!victim && prefer_slot_bytes != 0u) {
      for (auto rit = lru.rbegin(); rit != lru.rend(); ++rit) {
        if ((*rit)->pin_count == 0) {
          victim = *rit;
          break;
        }
      }
    }
    if (!victim) return nullptr;
    if (victim->in_lru) {
      lru.erase(victim->lru_it);
      victim->in_lru = false;
    }
    if (victim->key != ExpertSlot::kEmptyKey) {
      index.erase(victim->key);
      victim->key = ExpertSlot::kEmptyKey;
    }
    Bucket& vb = buckets[victim->layout.slot_bytes];
    if (resident_bytes >= victim->layout.data_bytes) {
      resident_bytes -= victim->layout.data_bytes;
    } else {
      resident_bytes = 0;
    }
    if (vb.resident_bytes >= victim->layout.data_bytes) {
      vb.resident_bytes -= victim->layout.data_bytes;
    } else {
      vb.resident_bytes = 0;
    }
    victim->freq = 0;
    victim->slab->active_slots -= 1u;
    vb.free_slots.push_back(victim);
    return victim;
  }

  // Must hold `mu`. Allocates or recycles one pinned slot of `layout` size class.
  ExpertSlot* acquire_slot_locked(const CombinedExpertLayout& layout) {
    Bucket& b = buckets[layout.slot_bytes];
    const std::size_t b_cap = (b.cap_bytes > 0) ? b.cap_bytes : cap_bytes;
    while (cap_bytes > 0 && (b.resident_bytes + layout.data_bytes > b_cap ||
                             resident_bytes + layout.data_bytes > cap_bytes) &&
           !lru.empty()) {
      if (!evict_one_locked(layout.slot_bytes)) break;
    }
    if (!b.free_slots.empty()) {
      ExpertSlot* s = b.free_slots.back();
      b.free_slots.pop_back();
      s->layout = layout;
      s->pin_count += 1u;
      s->slab->active_slots += 1u;
      return s;
    }
    // Allocate one new compact slab (~20 MiB) bounded cleanly to this bucket's cap.
    const std::size_t max_slots = std::max<std::size_t>(1u, kMaxSlabBytes / layout.slot_bytes);
    const std::size_t remain_slots =
        (b_cap > b.slab_bytes) ? std::max<std::size_t>(1u, (b_cap - b.slab_bytes) / layout.slot_bytes) : 1u;
    const std::size_t nslots = std::min(max_slots, remain_slots);
    const std::size_t slab_bytes = nslots * layout.slot_bytes;
    auto sl = std::make_unique<ExpertSlab>();
    sl->buffer = DeviceBuffer(slab_bytes);
    sl->slot_bytes = layout.slot_bytes;
    sl->num_slots = nslots;
    sl->slots.resize(nslots);
    for (std::size_t i = 0; i < nslots; ++i) {
      sl->slots[i].slab = sl.get();
      sl->slots[i].base_off = i * layout.slot_bytes;
      sl->slots[i].layout = layout;
    }
    b.slab_bytes += sl->buffer.bytes;
    total_slab_bytes += sl->buffer.bytes;
    ExpertSlab* raw = sl.get();
    b.slabs.push_back(std::move(sl));
    for (std::size_t i = nslots; i > 1; --i) {
      b.free_slots.push_back(&raw->slots[i - 1]);
    }
    ExpertSlot* first = &raw->slots[0];
    first->pin_count = 1u;
    raw->active_slots = 1u;
    return first;
  }

  ExpertSlot* try_get_cached_pinned(int layer, int expert) {
    const std::uint32_t key = make_key(layer, expert);
    std::lock_guard<std::mutex> lock(mu);
    auto it = index.find(key);
    if (it != index.end()) {
      hits += 2u;  // count w13 + w2 for consistent telemetry with prior runs
      ExpertSlot* s = it->second;
      s->pin_count += 1u;
      s->freq = std::min<std::uint32_t>(s->freq + 1u, 16u);
      if (s->in_lru) {
        lru.splice(lru.begin(), lru, s->lru_it);
      }
      return s;
    }
    return nullptr;
  }

  void unpin_slots(std::span<ExpertSlot* const> slots) {
    std::lock_guard<std::mutex> lock(mu);
    for (ExpertSlot* s : slots) {
      if (!s) continue;
      if (s->pin_count > 0) s->pin_count -= 1u;
      if (s->pin_count == 0 && !s->in_lru && s->key == ExpertSlot::kEmptyKey) {
        s->slab->active_slots -= 1u;
        buckets[s->layout.slot_bytes].free_slots.push_back(s);
      }
    }
  }

  std::vector<ExpertSlot*> reserve_missing_slots(int layer, std::size_t n_miss) {
    const CombinedExpertLayout& layout = layouts[layer];
    std::vector<ExpertSlot*> reserved(n_miss, nullptr);
    std::lock_guard<std::mutex> lock(mu);
    for (std::size_t i = 0; i < n_miss; ++i) {
      reserved[i] = acquire_slot_locked(layout);
    }
    return reserved;
  }

  void fetch_missing_experts(int layer,
                             const std::vector<int>& unique_e,
                             const std::vector<int>& miss_u,
                             std::vector<ExpertSlot*>& slots_out,
                             int num_threads) {
    const LayerExpertEntry& m13 = w13_meta[layer];
    const LayerExpertEntry& m2 = w2_meta[layer];
    if (!m13.w_ref || !m13.rin_ref || !m13.rout_ref || !m2.w_ref || !m2.rin_ref || !m2.rout_ref) {
      throw std::runtime_error("portable: missing expert SafetensorsRef");
    }
    const CombinedExpertLayout& layout = layouts[layer];
    std::vector<ExpertSlot*> reserved = reserve_missing_slots(layer, miss_u.size());

    // Single-batch concurrent O_DIRECT reads for both w13 + w2 across all missing experts.
    const std::size_t chunks = 1u;
    std::vector<std::function<void()>> io_tasks;
    io_tasks.reserve(miss_u.size() * 2u * chunks);
    for (std::size_t i = 0; i < miss_u.size(); ++i) {
      const std::size_t e = static_cast<std::size_t>(unique_e[miss_u[i]]);
      ExpertSlot* s = reserved[i];
      auto push_part = [&](const LayerExpertEntry& meta, void* code_p, void* rin_p, void* rout_p) {
        const std::uint64_t code_off = meta.w_ref.tensor->offset + e * meta.code_stride;
        auto* dst = static_cast<std::uint8_t*>(code_p);
        auto copy_rot = [&, e, rin_p, rout_p]() {
          if (!meta.rin_host.empty()) {
            std::memcpy(rin_p, meta.rin_host.data() + e * meta.rin_stride, meta.rin_stride);
          } else {
            meta.rin_ref.file->read_range(meta.rin_ref.tensor->offset + e * meta.rin_stride, meta.rin_stride, rin_p);
          }
          if (!meta.rout_host.empty()) {
            std::memcpy(rout_p, meta.rout_host.data() + e * meta.rout_stride, meta.rout_stride);
          } else {
            meta.rout_ref.file->read_range(meta.rout_ref.tensor->offset + e * meta.rout_stride, meta.rout_stride, rout_p);
          }
        };
        if (chunks > 1u) {
          const std::size_t csz = align_up_4096((meta.code_stride + chunks - 1u) / chunks);
          for (std::size_t c = 0; c < chunks; ++c) {
            const std::size_t off = c * csz;
            if (off >= meta.code_stride) break;
            const std::size_t len = std::min(csz, meta.code_stride - off);
            io_tasks.push_back([&, code_off, dst, off, len, c, copy_rot]() {
              meta.w_ref.file->read_range_direct(code_off + off, len, dst + off);
              if (c == 0u) copy_rot();
            });
          }
        } else {
          io_tasks.push_back([&, code_off, dst, copy_rot]() {
            meta.w_ref.file->read_range_direct(code_off, meta.code_stride, dst);
            copy_rot();
          });
        }
      };
      push_part(m13, s->w13_codes(), s->w13_rin(), s->w13_rout());
      push_part(m2, s->w2_codes(), s->w2_rin(), s->w2_rout());
    }
    try {
      ensure_pool(num_threads);
      pool->run_batch(io_tasks);
      for (ExpertSlot* s : reserved) {
        s->slab->buffer.flush_host_writes(s->layout.slot_bytes, s->base_off);
      }
    } catch (...) {
      unpin_slots(reserved);
      throw;
    }

    // Publish loaded slots into LRU index under lock.
    {
      std::lock_guard<std::mutex> lock(mu);
      for (std::size_t i = 0; i < miss_u.size(); ++i) {
        const int u = miss_u[i];
        const int e = unique_e[u];
        const std::uint32_t key = make_key(layer, e);
        ExpertSlot* s = reserved[i];
        misses += 2u;
        disk_read_bytes += layout.data_bytes;
        if (cap_bytes > 0) {
          auto existing = index.find(key);
          if (existing != index.end()) {
            s->pin_count -= 1u;
            if (s->pin_count == 0) {
              s->slab->active_slots -= 1u;
              buckets[s->layout.slot_bytes].free_slots.push_back(s);
            }
            ExpertSlot* ex = existing->second;
            ex->pin_count += 1u;
            if (ex->in_lru) lru.splice(lru.begin(), lru, ex->lru_it);
            slots_out[u] = ex;
          } else {
            s->key = key;
            s->freq = 1u;
            lru.push_front(s);
            s->lru_it = lru.begin();
            s->in_lru = true;
            index.emplace(key, s);
            resident_bytes += layout.data_bytes;
            buckets[layout.slot_bytes].resident_bytes += layout.data_bytes;
            slots_out[u] = s;
          }
        } else {
          slots_out[u] = s;
        }
      }
    }
  }

  ExpertCacheStats stats() const noexcept {
    std::lock_guard<std::mutex> lock(mu);
    return ExpertCacheStats{hits, misses, disk_read_bytes, resident_bytes, lru.size() * 2u};
  }
};

void PortableEngine::RunScratch::ensure(int M, int V) {
  if (M > cap_m) {
    cap_m = M;
    const std::size_t mh = static_cast<std::size_t>(M) * H;
    B0.resize(mh);
    B1.resize(mh);
    for (int p = 0; p < model::PASSES; ++p) {
      B2[p].resize(mh);
      E[p].resize(mh);
    }
    hid.resize(mh);
    part.resize(mh);
    y.resize(mh);
    y2.resize(mh);
    xin.resize(3u * mh);
    mixf.resize(3u * mh);
    msgs.resize(4u * mh);
    xm.resize(mh);
    mixm.resize(mh);
    proj_full.resize(static_cast<std::size_t>(M) * model::PROJ_ROWS_FULL);
    attn_out.resize(static_cast<std::size_t>(M) * 3072u);
    attn_proj_f32.resize(mh);
    idx.resize(static_cast<std::size_t>(M) * model::TOP_K);
    wts.resize(static_cast<std::size_t>(M) * model::TOP_K);
    xf.resize(mh);
  }
  if (static_cast<int>(raw_logits.size()) < V) {
    raw_logits.resize(static_cast<std::size_t>(V));
  }
}

PortableEngine::PortableEngine(PortableWeights&& weights,
                               PortableConfig cfg,
                               fs::path model_dir,
                               std::optional<text::ChatFormat> chat,
                               std::unique_ptr<ExpertBacking> backing)
    : weights_(std::move(weights)),
      cfg_(cfg),
      model_dir_(std::move(model_dir)),
      chat_(std::move(chat)),
      backing_(std::move(backing)),
      stream_(0) {
  const hal::DeviceCaps caps = hal::query_device_caps(0);
  backend_name_ = hal::backend_name(caps.backend);
  device_name_ = caps.name.empty() ? backend_name_ : caps.name;
  if (caps.max_storage_buffer_range > 0) {
    max_storage_range_ = caps.max_storage_buffer_range;
  }

  if (weights_.embed_norm.size() >= static_cast<std::size_t>(H)) {
    d_embed_norm_ = DeviceBuffer(static_cast<std::size_t>(H) * sizeof(float));
    d_embed_norm_.copy_from_host(weights_.embed_norm.data(), static_cast<std::size_t>(H) * sizeof(float));
  }
  const bool init_m1_gpu = ops::has_portable_m1_gpu_ops();
  const bool init_attn_m1_gpu = init_m1_gpu && ops::has_portable_attn_m1_gpu_ops();
  auto upload_vec_buf = [](DeviceBuffer& dst, const auto& vec) {
    if (!vec.empty() && dst.bytes == 0) {
      const std::size_t nb = vec.size() * sizeof(vec[0]);
      dst = DeviceBuffer(nb);
      dst.copy_from_host(vec.data(), nb);
    }
  };
  if (init_m1_gpu) {
    upload_vec_buf(d_message_queries_, weights_.message_queries);
    upload_vec_buf(d_final_query_, weights_.final_query);
    upload_vec_buf(d_final_norm_, weights_.final_norm);
    d_state_f32_ = DeviceBuffer(static_cast<std::size_t>(20) * H * sizeof(float));
    d_conv_attn_ = DeviceBuffer(static_cast<std::size_t>(model::NUM_VISITS) * 3u * H * sizeof(float));
    d_conv_mlp_ = DeviceBuffer(static_cast<std::size_t>(model::NUM_VISITS) * 3u * H * sizeof(float));
    d_gate_cat_ = DeviceBuffer(static_cast<std::size_t>(3) * 2u * H * sizeof(float));
    d_gate_g_ = DeviceBuffer(static_cast<std::size_t>(3) * model::GATE_RANK * sizeof(float));
    d_gate_gated_ = DeviceBuffer(static_cast<std::size_t>(3) * H * sizeof(float));
    const std::size_t r_cap = static_cast<std::size_t>(std::max(256, weights_.num_experts)) * 2u * sizeof(float);
    d_router_sb_ = DeviceBuffer(r_cap);
  }
  if (init_attn_m1_gpu) {
    d_attn_q_ = DeviceBuffer(static_cast<std::size_t>(model::HEADS) * model::HEAD_DIM * sizeof(float));
    d_attn_rel_ = DeviceBuffer(static_cast<std::size_t>(model::HEADS) * model::REL_EXTENT * sizeof(float));
    d_conv_k_ = DeviceBuffer(static_cast<std::size_t>(model::NUM_VISITS) * 3u * model::KV_DIM * sizeof(float));
    d_conv_v_ = DeviceBuffer(static_cast<std::size_t>(model::NUM_VISITS) * 3u * model::KV_DIM * sizeof(float));
  }
  for (auto& lw : weights_.layers) {
    if (!lw.rel_proj.empty() && lw.rel_proj_rounded.empty()) {
      lw.rel_proj_rounded.resize(lw.rel_proj.size());
      for (std::size_t i = 0; i < lw.rel_proj.size(); ++i) {
        lw.rel_proj_rounded[i] = detail::act_round(lw.rel_proj[i]);
      }
    }
    if (lw.mlp_conv.size() >= static_cast<std::size_t>(H) * 4u && lw.d_mlp_conv_w.bytes == 0) {
      lw.d_mlp_conv_w = DeviceBuffer(static_cast<std::size_t>(H) * 4u * sizeof(float));
      lw.d_mlp_conv_w.copy_from_host(lw.mlp_conv.data(), static_cast<std::size_t>(H) * 4u * sizeof(float));
    }
    if (init_m1_gpu) {
      upload_vec_buf(lw.d_attn_conv_w, lw.attn_conv);
      upload_vec_buf(lw.d_router_act, lw.router_act);
      upload_vec_buf(lw.d_router_bias, lw.router_bias);
      upload_vec_buf(lw.d_attn_query, lw.attn_query);
      upload_vec_buf(lw.d_mlp_query, lw.mlp_query);
      upload_vec_buf(lw.d_attn_norm_mix, lw.attn_norm_mix);
      upload_vec_buf(lw.d_attn_norm3, lw.attn_norm3);
      upload_vec_buf(lw.d_mlp_norm1, lw.mlp_norm1);
      if (lw.loop) {
        upload_vec_buf(lw.d_qkv_gate_down, lw.qkv_gate_down);
        upload_vec_buf(lw.d_qkv_gate_forget16, lw.qkv_gate_forget16);
        upload_vec_buf(lw.d_qkv_gate_gain16, lw.qkv_gate_gain16);
        upload_vec_buf(lw.d_mlp_gate_down, lw.mlp_gate_down);
        upload_vec_buf(lw.d_mlp_gate_forget16, lw.mlp_gate_forget16);
        upload_vec_buf(lw.d_mlp_gate_gain16, lw.mlp_gate_gain16);
      }
    }
    if (init_attn_m1_gpu) {
      upload_vec_buf(lw.d_q_scale, lw.q_scale);
      upload_vec_buf(lw.d_r_scale, lw.r_scale);
      upload_vec_buf(lw.d_rel_proj_rounded, lw.rel_proj_rounded);
      upload_vec_buf(lw.d_k_cw, lw.full ? lw.k_static : lw.k_conv);
      upload_vec_buf(lw.d_v_cw, lw.full ? lw.v_static : lw.v_conv);
    }
  }
}

PortableEngine::~PortableEngine() {
  hal::stream_synchronize(stream_.handle());
}

const text::ChatFormat& PortableEngine::chat_format() const {
  if (!chat_) throw std::runtime_error("portable: engine constructed without ChatFormat");
  return *chat_;
}

ExpertCacheStats PortableEngine::expert_cache_stats() const noexcept {
  return backing_ ? backing_->stats() : ExpertCacheStats{};
}

std::unique_ptr<PortableEngine> PortableEngine::load(const fs::path& model_dir, const PortableConfig& cfg) {
  if (!fs::is_directory(model_dir)) {
    throw std::runtime_error("portable: model_dir does not exist: " + model_dir.string());
  }

  PortableConfig eff_cfg = cfg;
  eff_cfg.prefill_chunk = std::max(1, eff_cfg.prefill_chunk);

  const auto cfg_bytes = read_exact_file_bytes(model_dir / "config.json");
  if (!cfg_bytes) throw std::runtime_error("portable: cannot open config.json");
  const nlohmann::json jcfg = nlohmann::json::parse(*cfg_bytes);
  const nlohmann::json& tcfg = jcfg.contains("text_config") ? jcfg.at("text_config") : jcfg;
  if (tcfg.at("hidden_size").get<int>() != H || tcfg.at("intermediate_size").get<int>() != I ||
      tcfg.at("num_hidden_layers").get<int>() != model::LAYERS ||
      tcfg.at("n_routed_experts").get<int>() != model::EXPERTS) {
    throw std::runtime_error("portable: config.json architecture mismatch with Inkling-2-Mini");
  }

  const auto qcfg_bytes = read_exact_file_bytes(model_dir / "hf_quant_config.json");
  if (!qcfg_bytes) throw std::runtime_error("portable: cannot open hf_quant_config.json");
  const auto idx_bytes = read_exact_file_bytes(model_dir / "model.safetensors.index.json");

  auto backing = std::make_unique<ExpertBacking>();
  backing->cap_bytes = eff_cfg.expert_cache_mb << 20;
  backing->model = std::make_unique<SafetensorsModel>(model_dir);
  const SafetensorsModel& m = *backing->model;

  // Parse EXL3 2/3-bit map per layer from exact opened hf_quant_config.json bytes
  {
    const nlohmann::json jq = nlohmann::json::parse(*qcfg_bytes);
    const std::string pfx = "model.llm.layers.";
    const std::string s13 = ".mlp.experts.w13_weight";
    const std::string s2 = ".mlp.experts.w2_weight";
    for (const auto& group : jq.at("model").at("parameter_groups")) {
      const std::string dt = group.at("compute_dtype").get<std::string>();
      if (dt != "exl3_2" && dt != "exl3_3") continue;
      const int bits = parse_exl3_bits(dt);
      for (const auto& t : group.at("tensors")) {
        const std::string name = t.get<std::string>();
        if (name.rfind(pfx, 0) != 0) continue;
        const int l = std::stoi(name.substr(pfx.size(), name.find('.', pfx.size()) - pfx.size()));
        if (l < 0 || l >= model::LAYERS) continue;
        if (name.size() >= s13.size() && name.compare(name.size() - s13.size(), s13.size(), s13) == 0) {
          backing->w13_meta[l].bits = bits;
        } else if (name.size() >= s2.size() && name.compare(name.size() - s2.size(), s2.size(), s2) == 0) {
          backing->w2_meta[l].bits = bits;
        }
      }
    }
  }

  PortableWeights w;
  w.vocab_size = tcfg.at("vocab_size").get<int>();
  w.unpadded_vocab_size = tcfg.value("unpadded_vocab_size", w.vocab_size);
  w.num_experts = model::EXPERTS;
  bool use_dense_q4 = eff_cfg.dense_q4 || fs::exists(model_dir / ".dense_q4");
  if (const char* q4_env = std::getenv("INGINE_PORTABLE_DENSE_Q4"); q4_env != nullptr && *q4_env != '\0') {
    use_dense_q4 = (std::strcmp(q4_env, "1") == 0);
  }
  w.dense_fp8 = !use_dense_q4;
  if (use_dense_q4 && eff_cfg.expert_cache_mb >= 2048u) {
    // Q4_0 dense + unembed saves ~857 MiB RAM; reclaim 768 MiB for the EXL3 expert LRU cache.
    eff_cfg.expert_cache_mb = std::min<std::size_t>(eff_cfg.expert_cache_mb + 768u, 6144u);
    backing->cap_bytes = eff_cfg.expert_cache_mb << 20;
  }
  w.config_sha256 = sha256_blob_bytes(cfg_bytes->data(), cfg_bytes->size());
  if (use_dense_q4 && eff_cfg.num_threads != 1) {
    backing->ensure_pool(eff_cfg.num_threads);
  }
  auto upload_dense_slice = [&](const std::uint8_t* weights_fp8, const float* row_scales, int rows, int cols) {
    if (use_dense_q4 && (cols % 32) == 0) {
      return upload_fp8_as_q4_slice(weights_fp8, row_scales, rows, cols, backing->pool.get());
    }
    return upload_fp8_slice(weights_fp8, row_scales, rows, cols);
  };

  auto parse_hex32 = [](const std::string& hex, std::array<std::uint8_t, 32>& out) -> bool {
    if (hex.size() != 64u) return false;
    auto nib = [](char c) -> int {
      if (c >= '0' && c <= '9') return c - '0';
      if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
      if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
      return -1;
    };
    for (std::size_t i = 0; i < 32u; ++i) {
      const int hi = nib(hex[2 * i]);
      const int lo = nib(hex[2 * i + 1]);
      if (hi < 0 || lo < 0) return false;
      out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    return true;
  };
  std::array<std::uint8_t, 32> verified_pkg_sha{};
  const bool use_verified_receipt_fast_path = parse_hex32(eff_cfg.verified_package_sha256_hex, verified_pkg_sha);
  std::uint64_t total_resident_bytes = 0u;
  for (const auto& name : m.names()) {
    if (name.find(".mlp.experts.") == std::string::npos) {
      total_resident_bytes += m.at(name)->bytes;
    }
  }
  std::uint64_t loaded_resident_bytes = 0u;
  const auto report_load_progress = [&](const char* stage, std::uint64_t done, std::uint64_t total) {
    if (eff_cfg.load_progress_cb) {
      eff_cfg.load_progress_cb(stage, done, total);
    }
  };
  report_load_progress("loading_weights", 0u, total_resident_bytes);

  std::map<std::string, std::array<std::uint8_t, 32>> precomputed_tensor_shas;
  auto* pre_shas_ptr = use_verified_receipt_fast_path ? nullptr : &precomputed_tensor_shas;

  // embed (Q4_0 U8 [vocab, 1296])
  {
    const std::string ename = "model.llm.embed.weight";
    const SafetensorsRef eref = m.at(ename);
    if (eref->dtype != "U8" || eref->shape.size() != 2 || eref->shape[0] != w.vocab_size ||
        eref->shape[1] != model::EMBED_Q4_ROW_BYTES) {
      throw std::runtime_error("portable: embed.weight must be Q4_0 U8 [vocab, 1296]");
    }
    w.embed_is_q4 = true;
    w.embed_q4.resize(static_cast<std::size_t>(eref->bytes));
    eref.file->read_range(eref->offset, eref->bytes, w.embed_q4.data());
    if (pre_shas_ptr != nullptr) {
      pre_shas_ptr->emplace(
          ename, compute_portable_tensor_sha256(ename, eref->dtype, eref->shape, w.embed_q4.data(), w.embed_q4.size()));
    }
    loaded_resident_bytes += eref->bytes;
    report_load_progress("loading_weights", std::min(loaded_resident_bytes, total_resident_bytes), total_resident_bytes);
  }
  w.embed_norm = decode_tensor_f32(m, "model.llm.embed_norm.weight", pre_shas_ptr);
  w.final_query = decode_tensor_f32(m, "model.llm.attn_res.output_query", pre_shas_ptr);
  w.final_norm = decode_tensor_f32(m, "model.llm.norm.weight", pre_shas_ptr);

  // message_queries [12, 4, H]
  {
    const std::vector<float> q = decode_tensor_f32(m, "model.llm.middle_cycle_cross_pass_queries", pre_shas_ptr);
    const std::vector<float> kv = decode_tensor_f32(m, "model.llm.middle_cycle_cross_pass_kv_queries", pre_shas_ptr);
    const int n = static_cast<int>(q.size() / H / 2);
    w.message_queries.resize(static_cast<std::size_t>(n) * 4 * H);
    for (int i = 0; i < n; ++i) {
      const float* rows[4] = {&q[static_cast<std::size_t>(2 * i) * H], &kv[static_cast<std::size_t>(2 * i) * H],
                              &kv[static_cast<std::size_t>(2 * i + 1) * H],
                              &q[static_cast<std::size_t>(2 * i + 1) * H]};
      for (int j = 0; j < 4; ++j) {
        std::copy(rows[j], rows[j] + H, w.message_queries.begin() + (static_cast<std::ptrdiff_t>(i) * 4 + j) * H);
      }
    }
  }

  // Layers
  static const char* kSegNames[model::NUM_SEGS] = {
      "attn.wq_du.weight", "attn.gate_attn.weight", "attn.wr_du.weight", "attn.attn_sink_proj.weight",
      "attn.wk_dv.weight", "attn.wv_dv.weight", "attn.k_sconv.weight_proj", "attn.v_sconv.weight_proj"};

  w.layers.reserve(model::LAYERS);
  std::vector<std::uint8_t> tmp_fp8;
  std::vector<float> tmp_sc;
  for (int l = 0; l < model::LAYERS; ++l) {
    const std::string p = "model.llm.layers." + std::to_string(l) + ".";
    PortableLayerWeights lw;
    lw.idx = l;
    lw.full = model::is_full_layer(l);
    lw.loop = model::is_loop_layer(l);

    if (lw.full) {
      const auto qn = decode_tensor_f32(m, p + "q_input_norm.weight", pre_shas_ptr);
      const auto kn = decode_tensor_f32(m, p + "k_input_norm.weight", pre_shas_ptr);
      const auto vn = decode_tensor_f32(m, p + "v_input_norm.weight", pre_shas_ptr);
      lw.attn_norm3.resize(static_cast<std::size_t>(3) * H);
      std::copy(qn.begin(), qn.end(), lw.attn_norm3.begin());
      std::copy(kn.begin(), kn.end(), lw.attn_norm3.begin() + H);
      std::copy(vn.begin(), vn.end(), lw.attn_norm3.begin() + 2 * H);
      lw.attn_norm_mix = lw.attn_norm3;
    } else {
      const auto an = decode_tensor_f32(m, p + "attn_norm.weight", pre_shas_ptr);
      lw.attn_norm3.resize(static_cast<std::size_t>(3) * H);
      for (int g = 0; g < 3; ++g) std::copy(an.begin(), an.end(), lw.attn_norm3.begin() + static_cast<std::ptrdiff_t>(g) * H);
      lw.attn_norm_mix = an;
    }
    lw.mlp_norm1 = decode_tensor_f32(m, p + "mlp_norm.weight", pre_shas_ptr);

    // Upload FP8 dense projections split into alignment-safe input groups (offset 0 per DeviceBuffer).
    const int R = model::proj_rows(lw.full);
    tmp_fp8.resize(static_cast<std::size_t>(R) * H);
    tmp_sc.resize(static_cast<std::size_t>(R));
    for (int s = 0; s < model::num_segs(lw.full); ++s) {
      const std::string tname = p + kSegNames[s];
      const std::string sname = tname + "_scale";
      const SafetensorsRef wr = m.at(tname);
      const SafetensorsRef sr = m.at(sname);
      if (wr->dtype != "F8_E4M3" || sr->dtype != "F32" || wr->shape[0] != model::SEG_ROWS[s] || wr->shape[1] != H) {
        throw std::runtime_error("portable: expected pre-packed F8_E4M3 on " + tname);
      }
      std::uint8_t* wdst = tmp_fp8.data() + static_cast<std::size_t>(model::SEG_BEGIN[s]) * H;
      float* sdst = tmp_sc.data() + model::SEG_BEGIN[s];
      wr.file->read_range(wr->offset, wr->bytes, wdst);
      sr.file->read_range(sr->offset, sr->bytes, sdst);
      if (pre_shas_ptr != nullptr) {
        pre_shas_ptr->emplace(
            tname, compute_portable_tensor_sha256(tname, wr->dtype, wr->shape, wdst, wr->bytes));
        pre_shas_ptr->emplace(
            sname, compute_portable_tensor_sha256(sname, sr->dtype, sr->shape, sdst, sr->bytes));
      }
      loaded_resident_bytes += wr->bytes + sr->bytes;
    }
    if (!lw.full) {
      lw.wproj_all = upload_dense_slice(tmp_fp8.data(), tmp_sc.data(), model::PROJ_ROWS_SLIDING, H);
    }
    if (lw.full || lw.loop) {
      const int qgrs_rows = model::SEG_BEGIN[model::SEG_K];  // 6552
      lw.wproj_qgrs = upload_dense_slice(tmp_fp8.data(), tmp_sc.data(), qgrs_rows, H);
      lw.wproj_k = upload_dense_slice(tmp_fp8.data() + static_cast<std::size_t>(model::SEG_BEGIN[model::SEG_K]) * H,
                                      tmp_sc.data() + model::SEG_BEGIN[model::SEG_K],
                                      model::SEG_ROWS[model::SEG_K], H);
      lw.wproj_v = upload_dense_slice(tmp_fp8.data() + static_cast<std::size_t>(model::SEG_BEGIN[model::SEG_V]) * H,
                                      tmp_sc.data() + model::SEG_BEGIN[model::SEG_V],
                                      model::SEG_ROWS[model::SEG_V], H);
      if (lw.full) {
        lw.wproj_kdyn = upload_dense_slice(
            tmp_fp8.data() + static_cast<std::size_t>(model::SEG_BEGIN[model::SEG_K_DYN]) * H,
            tmp_sc.data() + model::SEG_BEGIN[model::SEG_K_DYN],
            model::SEG_ROWS[model::SEG_K_DYN], H);
        lw.wproj_vdyn = upload_dense_slice(
            tmp_fp8.data() + static_cast<std::size_t>(model::SEG_BEGIN[model::SEG_V_DYN]) * H,
            tmp_sc.data() + model::SEG_BEGIN[model::SEG_V_DYN],
            model::SEG_ROWS[model::SEG_V_DYN], H);
      }
    }

    // wo [H, 3072] FP8/Q4
    {
      const std::string woname = p + "attn.wo_ud.weight";
      const std::string wosname = woname + "_scale";
      const SafetensorsRef wr = m.at(woname);
      const SafetensorsRef sr = m.at(wosname);
      if (wr->dtype != "F8_E4M3" || sr->dtype != "F32") {
        throw std::runtime_error("portable: expected pre-packed F8_E4M3 on " + woname);
      }
      std::vector<std::uint8_t> wo_w(static_cast<std::size_t>(H) * 3072);
      std::vector<float> wo_s(H);
      wr.file->read_range(wr->offset, wr->bytes, wo_w.data());
      sr.file->read_range(sr->offset, sr->bytes, wo_s.data());
      if (pre_shas_ptr != nullptr) {
        pre_shas_ptr->emplace(
            woname, compute_portable_tensor_sha256(woname, wr->dtype, wr->shape, wo_w.data(), wr->bytes));
        pre_shas_ptr->emplace(
            wosname, compute_portable_tensor_sha256(wosname, sr->dtype, sr->shape, wo_s.data(), sr->bytes));
      }
      loaded_resident_bytes += wr->bytes + sr->bytes;
      lw.wo = upload_dense_slice(wo_w.data(), wo_s.data(), H, 3072);
    }

    lw.q_scale = decode_tensor_f32(m, p + "attn.q_l2_clip.scale", pre_shas_ptr);
    lw.r_scale = decode_tensor_f32(m, p + "attn.rel_l2_clip.scale", pre_shas_ptr);
    lw.rel_proj = decode_tensor_f32(m, p + "attn.rel_logits_proj.proj", pre_shas_ptr);
    if (lw.full) {
      lw.k_static = decode_tensor_f32(m, p + "attn.k_sconv.static_w", pre_shas_ptr);
      lw.v_static = decode_tensor_f32(m, p + "attn.v_sconv.static_w", pre_shas_ptr);
    } else {
      lw.k_conv = decode_tensor_f32(m, p + "attn.k_sconv.weight", pre_shas_ptr);
      lw.v_conv = decode_tensor_f32(m, p + "attn.v_sconv.weight", pre_shas_ptr);
    }
    lw.attn_conv = decode_tensor_f32(m, p + "attn_sconv.weight", pre_shas_ptr);
    lw.mlp_conv = decode_tensor_f32(m, p + "mlp_sconv.weight", pre_shas_ptr);
    lw.router_act = to_act_vec(decode_tensor_f32(m, p + "mlp.gate.weight", pre_shas_ptr));
    lw.router_bias = decode_tensor_f32(m, p + "mlp.gate.bias", pre_shas_ptr);
    if (l > 0) lw.attn_query = decode_tensor_f32(m, "model.llm.attn_res.attn_queries." + std::to_string(l - 1), pre_shas_ptr);
    lw.mlp_query = decode_tensor_f32(m, "model.llm.attn_res.mlp_queries." + std::to_string(l), pre_shas_ptr);

    if (lw.loop) {
      const char* ckpt[4] = {"attn", "k", "v", "mlp"};
      std::vector<float> d3, f3, g3;
      for (int g = 0; g < 3; ++g) {
        const std::string cp = p + "controllers." + ckpt[g] + ".";
        const auto d = decode_tensor_f32(m, cp + "down_weight", pre_shas_ptr);
        const auto f = decode_tensor_f32(m, cp + "forget_weight", pre_shas_ptr);
        const auto gn = decode_tensor_f32(m, cp + "gain_weight", pre_shas_ptr);
        d3.insert(d3.end(), d.begin(), d.end());
        f3.insert(f3.end(), f.begin(), f.end());
        g3.insert(g3.end(), gn.begin(), gn.end());
      }
      lw.qkv_gate_down = to_act_vec(d3);
      lw.qkv_gate_forget16 = to_act_vec(f3);
      lw.qkv_gate_gain16 = to_act_vec(g3);
      const std::string mp = p + "controllers.mlp.";
      lw.mlp_gate_down = to_act_vec(decode_tensor_f32(m, mp + "down_weight", pre_shas_ptr));
      lw.mlp_gate_forget16 = to_act_vec(decode_tensor_f32(m, mp + "forget_weight", pre_shas_ptr));
      lw.mlp_gate_gain16 = to_act_vec(decode_tensor_f32(m, mp + "gain_weight", pre_shas_ptr));
    }

    // Bind EXL3 safetensors references for on-demand LRU streaming
    const std::string ep = p + "mlp.experts.";
    auto bind_ex = [&](const char* proj, LayerExpertEntry& entry, int rows_e, int cols_e) {
      if (entry.bits != 2 && entry.bits != 3) {
        throw std::runtime_error("portable: missing EXL3 bits for layer " + std::to_string(l));
      }
      entry.w_ref = m.at(ep + proj + "_weight");
      entry.rin_ref = m.at(ep + proj + "_rin");
      entry.rout_ref = m.at(ep + proj + "_rout");
      entry.code_stride = static_cast<std::size_t>(rows_e / 16) * (cols_e / 16) * (32 * entry.bits);
      entry.rin_stride = static_cast<std::size_t>(cols_e) * sizeof(std::uint16_t);
      entry.rout_stride = static_cast<std::size_t>(rows_e) * sizeof(std::uint16_t);
      entry.rin_host.resize(static_cast<std::size_t>(entry.rin_ref->bytes));
      entry.rin_ref.file->read_range(entry.rin_ref->offset, entry.rin_ref->bytes, entry.rin_host.data());
      entry.rout_host.resize(static_cast<std::size_t>(entry.rout_ref->bytes));
      entry.rout_ref.file->read_range(entry.rout_ref->offset, entry.rout_ref->bytes, entry.rout_host.data());
    };
    bind_ex("w13", backing->w13_meta[l], 2 * I, H);
    bind_ex("w2", backing->w2_meta[l], H, I);
    backing->layouts[l] = CombinedExpertLayout::from(backing->w13_meta[l], backing->w2_meta[l]);
    lw.experts.w13_bits = backing->w13_meta[l].bits;
    lw.experts.w2_bits = backing->w2_meta[l].bits;

    w.layers.push_back(std::move(lw));
    report_load_progress("loading_weights", std::min(loaded_resident_bytes, total_resident_bytes), total_resident_bytes);
  }
  backing->init_bucket_caps();

  // Partition unembed [unpadded_vocab_size, H] into <= 32768-row (< 76 MiB) DeviceBuffer slabs
  {
    const std::string uname = "model.llm.unembed.weight";
    const std::string usname = uname + "_scale";
    const SafetensorsRef ur = m.at(uname);
    const SafetensorsRef sr = m.at(usname);
    if (ur->dtype != "F8_E4M3" || sr->dtype != "F32") {
      throw std::runtime_error("portable: expected pre-packed F8_E4M3 unembed");
    }
    const int V = w.unpadded_vocab_size;
    std::vector<std::uint8_t> uw(static_cast<std::size_t>(ur->bytes));
    std::vector<float> us(static_cast<std::size_t>(sr->bytes / sizeof(float)));
    ur.file->read_range(ur->offset, ur->bytes, uw.data());
    sr.file->read_range(sr->offset, sr->bytes, us.data());
    if (pre_shas_ptr != nullptr) {
      pre_shas_ptr->emplace(
          uname, compute_portable_tensor_sha256(uname, ur->dtype, ur->shape, uw.data(), ur->bytes));
      pre_shas_ptr->emplace(
          usname, compute_portable_tensor_sha256(usname, sr->dtype, sr->shape, us.data(), sr->bytes));
    }
    for (int r0 = 0; r0 < V; r0 += kMaxUnembedSlabRows) {
      const int take = std::min(kMaxUnembedSlabRows, V - r0);
      w.unembed_slabs.push_back(upload_dense_slice(uw.data() + static_cast<std::size_t>(r0) * H, us.data() + r0, take, H));
    }
    loaded_resident_bytes += ur->bytes + sr->bytes;
    report_load_progress("loading_weights", total_resident_bytes, total_resident_bytes);
  }

  if (use_verified_receipt_fast_path) {
    w.package_sha256 = verified_pkg_sha;
  } else {
    w.package_sha256 = compute_portable_model_package_sha256(
        m,
        cfg_bytes,
        qcfg_bytes,
        idx_bytes,
        precomputed_tensor_shas,
        eff_cfg.num_threads,
        eff_cfg.load_progress_cb
            ? std::function<void(std::uint64_t, std::uint64_t)>(
                  [&](std::uint64_t done, std::uint64_t total) { report_load_progress("verifying_weights", done, total); })
            : std::function<void(std::uint64_t, std::uint64_t)>{});
  }

  // Switch expert shard files from sequential readahead to random access + O_DIRECT
  // after sequential load/verification completes so runtime expert misses do not thrash page cache.
  {
    std::vector<const SafetensorsFile*> configured;
    for (int l = 0; l < model::LAYERS; ++l) {
      const SafetensorsFile* fs[2] = {backing->w13_meta[l].w_ref.file, backing->w2_meta[l].w_ref.file};
      for (const SafetensorsFile* f : fs) {
        if (f && std::find(configured.begin(), configured.end(), f) == configured.end()) {
          const_cast<SafetensorsFile*>(f)->configure_random_access(true);
          configured.push_back(f);
        }
      }
    }
  }

  report_load_progress("init_vulkan", 1u, 1u);
  std::optional<text::ChatFormat> chat;
  if (fs::exists(model_dir / "tokenizer.json") && fs::exists(model_dir / "chat_template.jinja")) {
    chat = text::ChatFormat::load(model_dir);
  }
  return std::unique_ptr<PortableEngine>(new PortableEngine(std::move(w), eff_cfg, model_dir, std::move(chat), std::move(backing)));
}

std::string PortableEngine::package_sha256_hex() const {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64u, '0');
  for (std::size_t i = 0; i < 32u; ++i) {
    out[2 * i] = kHex[(weights_.package_sha256[i] >> 4) & 0xfu];
    out[2 * i + 1] = kHex[weights_.package_sha256[i] & 0xfu];
  }
  return out;
}

std::unique_ptr<PortableEngine> PortableEngine::create_for_test(
    PortableWeights&& weights,
    const PortableConfig& cfg,
    std::optional<text::ChatFormat> chat) {
  PortableConfig eff_cfg = cfg;
  eff_cfg.prefill_chunk = std::max(1, eff_cfg.prefill_chunk);

  bool all_fp8 = !weights.unembed_slabs.empty() || !weights.layers.empty();
  for (const auto& lw : weights.layers) {
    if (lw.wproj_all.rows > 0) all_fp8 = all_fp8 && lw.wproj_all.is_fp8;
    if (lw.wproj_qgrs.rows > 0) all_fp8 = all_fp8 && lw.wproj_qgrs.is_fp8;
    if (lw.wo.rows > 0) all_fp8 = all_fp8 && lw.wo.is_fp8;
  }
  for (const auto& slab : weights.unembed_slabs) {
    all_fp8 = all_fp8 && slab.is_fp8;
  }
  weights.dense_fp8 = all_fp8;
  weights.package_sha256 = compute_portable_weights_content_sha256(weights);

  return std::unique_ptr<PortableEngine>(
      new PortableEngine(std::move(weights), eff_cfg, {}, std::move(chat), nullptr));
}

PortableState PortableEngine::make_state(int max_ctx_override) const {
  const int mctx = max_ctx_override > 0 ? max_ctx_override : cfg_.max_ctx;
  if (mctx < 1) throw std::invalid_argument("portable: max_ctx must be positive");
  PortableState st;
  st.max_ctx = mctx;
  st.kv_last_full = cfg_.kv_last_full;
  st.kv_format = cfg_.kv_format;
  st.unpadded_vocab_size = weights_.unpadded_vocab_size;
  st.k_ring.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * model::KV_DIM, 0u);
  st.v_ring.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * model::KV_DIM, 0u);
  st.ring_pos.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW, -1);
  const std::size_t full_b = static_cast<std::size_t>(st.num_full_slots()) * static_cast<std::size_t>(mctx) * st.full_row_bytes();
  st.k_full.assign(full_b, 0u);
  st.v_full.assign(full_b, 0u);
  st.conv_k.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * model::KV_DIM, 0.0f);
  st.conv_v.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * model::KV_DIM, 0.0f);
  st.conv_attn.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * H, 0.0f);
  st.conv_mlp.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * H, 0.0f);
  st.last_logits.assign(static_cast<std::size_t>(weights_.unpadded_vocab_size), 0.0f);
  st.thermal_heat.assign(static_cast<std::size_t>((mctx + PortableState::kThermalPage - 1) / PortableState::kThermalPage), 0.0f);
  st.thermal_min_qpos = 0;
  return st;
}

void PortableEngine::run_dense_gemv(const PortableDenseMatrix& mat,
                                    const std::uint16_t* x_act,
                                    int M,
                                    float* out_f32_act_rounded,
                                    int y_stride) {
  const std::size_t x_bytes = static_cast<std::size_t>(M) * mat.cols * sizeof(std::uint16_t);
  const std::size_t y_bytes = static_cast<std::size_t>(M) * mat.rows * sizeof(float);
  if (mat.is_fp8 || mat.is_q4) {
    if (d_x_act_.bytes < x_bytes) d_x_act_ = DeviceBuffer(x_bytes);
    if (d_y_f32_.bytes < y_bytes) d_y_f32_ = DeviceBuffer(y_bytes);
    std::memcpy(d_x_act_.p, x_act, x_bytes);
    d_x_act_.flush_host_writes(x_bytes);

    if (mat.is_q4) {
      ops::Q4RowGemvDesc desc;
      desc.M = M;
      desc.rows = mat.rows;
      desc.cols = mat.cols;
      desc.x_stride = mat.cols;
      desc.k_stride = mat.cols;
      desc.y_stride = mat.rows;
      desc.input_dtype = kActDType;
      desc.output_dtype = DType::FP32;
      desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
      ops::Q4RowGemvArgs args{d_x_act_.p, mat.q4_nibbles.p,
                              static_cast<const std::uint16_t*>(mat.q4_scales.p), d_y_f32_.p};
      ops::run_q4_row_gemv(desc, args, stream_.handle());
    } else {
      ops::Fp8RowGemvDesc desc;
      desc.M = M;
      desc.rows = mat.rows;
      desc.cols = mat.cols;
      desc.x_stride = mat.cols;
      desc.k_stride = mat.cols;
      desc.y_stride = mat.rows;
      desc.input_dtype = kActDType;
      desc.output_dtype = DType::FP32;
      desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
      ops::Fp8RowGemvArgs args{d_x_act_.p, mat.fp8_weights.p, static_cast<const float*>(mat.fp8_scales.p), d_y_f32_.p};
      ops::run_fp8_row_gemv(desc, args, stream_.handle());
    }
    stream_.synchronize();

    d_y_f32_.invalidate_host_reads(y_bytes);
    const auto* y_src = static_cast<const float*>(d_y_f32_.p);
    if (y_stride == mat.rows) {
      std::memcpy(out_f32_act_rounded, y_src, y_bytes);
    } else {
      for (int m = 0; m < M; ++m) {
        std::memcpy(out_f32_act_rounded + static_cast<std::size_t>(m) * y_stride,
                    y_src + static_cast<std::size_t>(m) * mat.rows,
                    static_cast<std::size_t>(mat.rows) * sizeof(float));
      }
    }
    return;
  }

  // Fallback BF16/ActT dense matmul path (for non-FP8 synthetic tests via ops::run_dense_gemm)
  const std::size_t w_bytes = mat.act_weights.size() * sizeof(std::uint16_t);
  DeviceBuffer d_w(w_bytes);
  d_w.copy_from_host(mat.act_weights.data(), w_bytes);
  if (d_x_act_.bytes < x_bytes) d_x_act_ = DeviceBuffer(x_bytes);
  if (d_y_f32_.bytes < y_bytes) d_y_f32_ = DeviceBuffer(y_bytes);
  d_x_act_.copy_from_host(x_act, x_bytes);

  ops::DenseGemmDesc desc;
  desc.M = M;
  desc.N = mat.rows;
  desc.K = mat.cols;
  desc.lda = mat.cols;
  desc.ldb = mat.cols;
  desc.ldc = mat.rows;
  desc.input_dtype = kActDType;
  desc.output_dtype = DType::FP32;
  ops::DenseGemmArgs args{d_x_act_.p, d_w.p, d_y_f32_.p};
  ops::run_dense_gemm(desc, args, stream_.handle());
  stream_.synchronize();

  dense_tmp_.resize(static_cast<std::size_t>(M) * mat.rows);
  d_y_f32_.copy_to_host(dense_tmp_.data(), y_bytes);
  for (int m = 0; m < M; ++m) {
    const float* src = dense_tmp_.data() + static_cast<std::size_t>(m) * mat.rows;
    float* dst = out_f32_act_rounded + static_cast<std::size_t>(m) * y_stride;
    for (int r = 0; r < mat.rows; ++r) dst[r] = detail::act_round(src[r]);
  }
}

void PortableEngine::run_layer_moe(int layer_idx,
                                   int visit_idx,
                                   int M,
                                   const std::uint16_t* xm_act,
                                   const std::int32_t* expert_idx,
                                   const float* router_wts,
                                   PortableState& st,
                                   float* y2_f32,
                                   StageTimings* timings,
                                   float* hist_mlp_out) {
  auto elapsed_ms = [](std::chrono::steady_clock::time_point t0) -> double {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  const PortableLayerWeights& lw = weights_.layers[layer_idx];
  const int top_k = std::min(model::TOP_K, weights_.num_experts);
  const int b13 = lw.experts.w13_bits;
  const int b2 = lw.experts.w2_bits;
  const std::size_t w13_cstride = static_cast<std::size_t>((2 * I) / 16) * (H / 16) * (32 * b13);
  const std::size_t w2_cstride = static_cast<std::size_t>(H / 16) * (I / 16) * (32 * b2);

  const auto t_up_init = std::chrono::steady_clock::now();
  const void* conv_w_ptr = lw.d_mlp_conv_w.p;
  if (!conv_w_ptr) {
    if (d_moe_conv_w_.bytes < static_cast<std::size_t>(H) * 4 * sizeof(float)) {
      d_moe_conv_w_ = DeviceBuffer(static_cast<std::size_t>(H) * 4 * sizeof(float));
    }
    std::memcpy(d_moe_conv_w_.p, lw.mlp_conv.data(), static_cast<std::size_t>(H) * 4 * sizeof(float));
    d_moe_conv_w_.flush_host_writes(static_cast<std::size_t>(H) * 4 * sizeof(float));
    conv_w_ptr = d_moe_conv_w_.p;
  }

  const std::size_t conv_st_bytes = static_cast<std::size_t>(3) * H * sizeof(float);
  if (d_moe_conv_state_.bytes < conv_st_bytes) {
    d_moe_conv_state_ = DeviceBuffer(conv_st_bytes);
  }
  std::memcpy(d_moe_conv_state_.p, st.conv_mlp_at(visit_idx), conv_st_bytes);
  d_moe_conv_state_.flush_host_writes(conv_st_bytes);
  if (timings) timings->moe_upload_ms += elapsed_ms(t_up_init);

  auto ensure = [](DeviceBuffer& db, std::size_t need) {
    if (db.bytes < need) db = DeviceBuffer(need);
  };

  // Process in <= kMaxMoeSubBatch token slices so scratch & packed buffers stay well below 64 MiB.
  for (int m0 = 0; m0 < M; m0 += kMaxMoeSubBatch) {
    const int sub_m = std::min(kMaxMoeSubBatch, M - m0);
    const int nslots = sub_m * top_k;

    const auto t_fetch0 = std::chrono::steady_clock::now();
    std::vector<int> unique_e;
    unique_e.reserve(static_cast<std::size_t>(nslots));
    std::unordered_map<int, int> to_local;
    to_local.reserve(static_cast<std::size_t>(nslots) * 2u);
    local_idx_.resize(static_cast<std::size_t>(nslots));
    for (int s = 0; s < nslots; ++s) {
      const int e = expert_idx[m0 * model::TOP_K + s];
      auto it = to_local.find(e);
      if (it == to_local.end()) {
        const int u = static_cast<int>(unique_e.size());
        unique_e.push_back(e);
        to_local.emplace(e, u);
        local_idx_[s] = u;
      } else {
        local_idx_[s] = it->second;
      }
    }
    const int U = static_cast<int>(unique_e.size());

    if (backing_ && backing_->model) {
      // Zero-copy direct Vulkan/CPU LRU slab path: cached experts live directly in mapped
      // DEVICE_LOCAL|HOST_VISIBLE slabs and missing experts pread straight into slab slots!
      std::vector<ExpertSlot*> pinned_slots(static_cast<std::size_t>(U), nullptr);
      struct PinGuard {
        ExpertBacking* b = nullptr;
        std::vector<ExpertSlot*>* slots = nullptr;
        ~PinGuard() {
          if (b && slots && !slots->empty()) b->unpin_slots(*slots);
        }
      } pin_guard{backing_.get(), &pinned_slots};

      std::vector<int> miss_u;
      miss_u.reserve(static_cast<std::size_t>(U));
      for (int u = 0; u < U; ++u) {
        pinned_slots[u] = backing_->try_get_cached_pinned(layer_idx, unique_e[u]);
        if (!pinned_slots[u]) miss_u.push_back(u);
      }
      if (!miss_u.empty()) {
        backing_->fetch_missing_experts(layer_idx, unique_e, miss_u, pinned_slots, cfg_.num_threads);
      }
      if (timings) timings->moe_fetch_ms += elapsed_ms(t_fetch0);

      const auto t_up0 = std::chrono::steady_clock::now();
      const std::size_t x_bytes = static_cast<std::size_t>(sub_m) * H * sizeof(std::uint16_t);
      const std::size_t wts_bytes = static_cast<std::size_t>(nslots) * sizeof(float);
      const std::size_t act_bytes = static_cast<std::size_t>(nslots) * I * sizeof(std::uint16_t);
      const std::size_t out_bytes = static_cast<std::size_t>(sub_m) * H * sizeof(float);
      ensure(d_moe_x_, x_bytes);
      ensure(d_moe_wts_, wts_bytes);
      ensure(d_moe_act_, act_bytes);
      ensure(d_moe_out_, out_bytes);
      if (hist_mlp_out) ensure(d_moe_hist_, out_bytes);

      std::memcpy(d_moe_x_.p, xm_act + static_cast<std::size_t>(m0) * H, x_bytes);
      d_moe_x_.flush_host_writes(x_bytes);
      auto* wts_dst = static_cast<float*>(d_moe_wts_.p);
      for (int m = 0; m < sub_m; ++m) {
        std::memcpy(wts_dst + static_cast<std::size_t>(m) * top_k,
                    router_wts + static_cast<std::size_t>(m0 + m) * model::TOP_K,
                    static_cast<std::size_t>(top_k) * sizeof(float));
      }
      d_moe_wts_.flush_host_writes(wts_bytes);

      std::vector<ops::Exl3ExpertSlice> w13_slices(static_cast<std::size_t>(nslots));
      std::vector<ops::Exl3ExpertSlice> w2_slices(static_cast<std::size_t>(nslots));
      for (int s = 0; s < nslots; ++s) {
        const ExpertSlot* sl = pinned_slots[local_idx_[s]];
        w13_slices[s] = ops::Exl3ExpertSlice{sl->w13_codes(), sl->w13_rin(), sl->w13_rout()};
        w2_slices[s] = ops::Exl3ExpertSlice{sl->w2_codes(), sl->w2_rin(), sl->w2_rout()};
      }
      if (timings) timings->moe_upload_ms += elapsed_ms(t_up0);

      const auto t_gpu0 = std::chrono::steady_clock::now();
      ops::Exl3MoeUpDesc up_d;
      up_d.bits = b13;
      up_d.M = sub_m;
      up_d.hidden_size = H;
      up_d.inter_size = I;
      up_d.num_experts = U;
      up_d.top_k = top_k;
      up_d.io_dtype = kActDType;
      up_d.gate_softcap = model::GATE_SOFTCAP;
      up_d.up_softcap = model::UP_SOFTCAP;
      ops::run_exl3_moe_up_direct(up_d, d_moe_x_.p, w13_slices, d_moe_act_.p, stream_.handle());

      ops::Exl3MoeDownDesc dn_d;
      dn_d.bits = b2;
      dn_d.M = sub_m;
      dn_d.hidden_size = H;
      dn_d.inter_size = I;
      dn_d.num_experts = U;
      dn_d.top_k = top_k;
      dn_d.act_dtype = kActDType;
      dn_d.apply_short_conv = true;
      ops::run_exl3_moe_down_direct(dn_d, d_moe_act_.p, static_cast<const float*>(d_moe_wts_.p), w2_slices,
                                    static_cast<const float*>(conv_w_ptr),
                                    static_cast<float*>(d_moe_conv_state_.p),
                                    static_cast<float*>(d_moe_out_.p),
                                    hist_mlp_out ? static_cast<float*>(d_moe_hist_.p) : nullptr,
                                    stream_.handle());
      stream_.synchronize();

      d_moe_out_.invalidate_host_reads(out_bytes);
      std::memcpy(y2_f32 + static_cast<std::size_t>(m0) * H, d_moe_out_.p, out_bytes);
      if (hist_mlp_out) {
        d_moe_hist_.invalidate_host_reads(out_bytes);
        std::memcpy(hist_mlp_out + static_cast<std::size_t>(m0) * H, d_moe_hist_.p, out_bytes);
      }
      if (timings) timings->moe_gpu_ms += elapsed_ms(t_gpu0);
      continue;
    }
    if (timings) timings->moe_fetch_ms += elapsed_ms(t_fetch0);

    // Synthetic in-memory weights path (unit tests without SafetensorsModel backing).
    const auto t_up0 = std::chrono::steady_clock::now();
    const std::size_t w13_rin_stride = static_cast<std::size_t>(H) * sizeof(std::uint16_t);
    const std::size_t w13_rout_stride = static_cast<std::size_t>(2 * I) * sizeof(std::uint16_t);
    const std::size_t w2_rin_stride = static_cast<std::size_t>(I) * sizeof(std::uint16_t);
    const std::size_t w2_rout_stride = static_cast<std::size_t>(H) * sizeof(std::uint16_t);

    ensure(d_moe_x_, static_cast<std::size_t>(sub_m) * H * sizeof(std::uint16_t));
    ensure(d_moe_idx_, static_cast<std::size_t>(nslots) * sizeof(std::int32_t));
    ensure(d_moe_wts_, static_cast<std::size_t>(nslots) * sizeof(float));
    ensure(d_moe_act_, static_cast<std::size_t>(nslots) * I * sizeof(std::uint16_t));
    ensure(d_moe_out_, static_cast<std::size_t>(sub_m) * H * sizeof(float));
    if (hist_mlp_out) ensure(d_moe_hist_, static_cast<std::size_t>(sub_m) * H * sizeof(float));
    ensure(d_moe_w13_codes_, static_cast<std::size_t>(U) * w13_cstride);
    ensure(d_moe_w13_rin_, static_cast<std::size_t>(U) * w13_rin_stride);
    ensure(d_moe_w13_rout_, static_cast<std::size_t>(U) * w13_rout_stride);
    ensure(d_moe_w2_codes_, static_cast<std::size_t>(U) * w2_cstride);
    ensure(d_moe_w2_rin_, static_cast<std::size_t>(U) * w2_rin_stride);
    ensure(d_moe_w2_rout_, static_cast<std::size_t>(U) * w2_rout_stride);

    sub_wts_.resize(static_cast<std::size_t>(nslots));
    for (int m = 0; m < sub_m; ++m) {
      std::memcpy(sub_wts_.data() + static_cast<std::size_t>(m) * top_k,
                  router_wts + static_cast<std::size_t>(m0 + m) * model::TOP_K,
                  static_cast<std::size_t>(top_k) * sizeof(float));
    }

    d_moe_x_.copy_from_host(xm_act + static_cast<std::size_t>(m0) * H, static_cast<std::size_t>(sub_m) * H * sizeof(std::uint16_t));
    d_moe_idx_.copy_from_host(local_idx_.data(), static_cast<std::size_t>(nslots) * sizeof(std::int32_t));
    d_moe_wts_.copy_from_host(sub_wts_.data(), sub_wts_.size() * sizeof(float));
    for (int u = 0; u < U; ++u) {
      const std::size_t uu = static_cast<std::size_t>(u);
      const std::size_t ee = static_cast<std::size_t>(unique_e[u]);
      d_moe_w13_codes_.copy_from_host(lw.experts.w13_codes.data() + ee * w13_cstride, w13_cstride, uu * w13_cstride);
      d_moe_w13_rin_.copy_from_host(lw.experts.w13_rin.data() + ee * H, w13_rin_stride, uu * w13_rin_stride);
      d_moe_w13_rout_.copy_from_host(lw.experts.w13_rout.data() + ee * (2 * I), w13_rout_stride, uu * w13_rout_stride);
      d_moe_w2_codes_.copy_from_host(lw.experts.w2_codes.data() + ee * w2_cstride, w2_cstride, uu * w2_cstride);
      d_moe_w2_rin_.copy_from_host(lw.experts.w2_rin.data() + ee * I, w2_rin_stride, uu * w2_rin_stride);
      d_moe_w2_rout_.copy_from_host(lw.experts.w2_rout.data() + ee * H, w2_rout_stride, uu * w2_rout_stride);
    }
    if (timings) timings->moe_upload_ms += elapsed_ms(t_up0);

    const auto t_gpu0 = std::chrono::steady_clock::now();
    ops::Exl3MoeUpDesc up_d;
    up_d.bits = b13;
    up_d.M = sub_m;
    up_d.hidden_size = H;
    up_d.inter_size = I;
    up_d.num_experts = U;
    up_d.top_k = top_k;
    up_d.io_dtype = kActDType;
    up_d.gate_softcap = model::GATE_SOFTCAP;
    up_d.up_softcap = model::UP_SOFTCAP;
    ops::Exl3MoeUpArgs up_a{d_moe_x_.p, static_cast<const std::int32_t*>(d_moe_idx_.p),
                            d_moe_w13_codes_.p, d_moe_w13_rin_.p, d_moe_w13_rout_.p, d_moe_act_.p};
    ops::run_exl3_moe_up(up_d, up_a, stream_.handle());

    ops::Exl3MoeDownDesc dn_d;
    dn_d.bits = b2;
    dn_d.M = sub_m;
    dn_d.hidden_size = H;
    dn_d.inter_size = I;
    dn_d.num_experts = U;
    dn_d.top_k = top_k;
    dn_d.act_dtype = kActDType;
    dn_d.apply_short_conv = true;
    ops::Exl3MoeDownArgs dn_a{d_moe_act_.p,
                              static_cast<const std::int32_t*>(d_moe_idx_.p),
                              static_cast<const float*>(d_moe_wts_.p),
                              d_moe_w2_codes_.p,
                              d_moe_w2_rin_.p,
                              d_moe_w2_rout_.p,
                              static_cast<const float*>(conv_w_ptr),
                              static_cast<float*>(d_moe_conv_state_.p),
                              static_cast<float*>(d_moe_out_.p),
                              hist_mlp_out ? static_cast<float*>(d_moe_hist_.p) : nullptr};
    ops::run_exl3_moe_down(dn_d, dn_a, stream_.handle());
    stream_.synchronize();

    d_moe_out_.copy_to_host(y2_f32 + static_cast<std::size_t>(m0) * H, static_cast<std::size_t>(sub_m) * H * sizeof(float));
    if (hist_mlp_out) {
      d_moe_hist_.copy_to_host(hist_mlp_out + static_cast<std::size_t>(m0) * H,
                               static_cast<std::size_t>(sub_m) * H * sizeof(float));
    }
    if (timings) timings->moe_gpu_ms += elapsed_ms(t_gpu0);
  }
  const auto t_tail = std::chrono::steady_clock::now();
  d_moe_conv_state_.invalidate_host_reads(conv_st_bytes);
  std::memcpy(st.conv_mlp_at(visit_idx), d_moe_conv_state_.p, conv_st_bytes);
  if (timings) timings->moe_gpu_ms += elapsed_ms(t_tail);
}

bool PortableEngine::run_tokens(PortableState& st,
                                std::span<const std::int32_t> tokens,
                                int pos0,
                                float* out_last_logits,
                                const std::atomic<bool>* cancel_flag,
                                StageTimings* timings,
                                const SpecRunOptions* spec_opts) {
  auto elapsed_ms = [](std::chrono::steady_clock::time_point t0) -> double {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  const int M = static_cast<int>(tokens.size());
  if (M < 1) throw std::invalid_argument("portable: tokens must be non-empty");
  if (pos0 < 0 || pos0 + M > st.max_ctx) {
    throw std::invalid_argument("portable: pos0 + M exceeds state max_ctx");
  }
  for (int m = 0; m < M; ++m) {
    if (tokens[m] < 0 || tokens[m] >= weights_.vocab_size) {
      throw std::out_of_range("portable: token id out of range [0, vocab_size)");
    }
  }
  if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
    return false;
  }

  constexpr std::array<int, 3> kTapVisits = {5, 23, 41};
  const bool want_all_logits = (spec_opts != nullptr && spec_opts->out_all_logits != nullptr);
  const bool want_taps = (spec_opts != nullptr && spec_opts->out_taps_act != nullptr);
  const bool want_snap = (spec_opts != nullptr && spec_opts->snapshot != nullptr);
  const bool want_heat = (spec_opts != nullptr && spec_opts->track_thermal_heat && !st.thermal_heat.empty());

  if (want_snap) {
    PortableVerifySnapshot& snap = *spec_opts->snapshot;
    snap.pos0 = pos0;
    snap.M = M;
    snap.gpu_resident = false;
    snap.orig_conv_k = st.conv_k;
    snap.orig_conv_v = st.conv_v;
    snap.orig_conv_attn = st.conv_attn;
    snap.orig_conv_mlp = st.conv_mlp;
    snap.orig_ring_k.resize(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * M * model::KV_DIM);
    snap.orig_ring_v.resize(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * M * model::KV_DIM);
    snap.orig_ring_pos.resize(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * M);
    for (int r = 0; r < model::NUM_SLIDING_VISITS; ++r) {
      const std::uint16_t* rk = st.k_ring_at(r);
      const std::uint16_t* rv = st.v_ring_at(r);
      const std::int64_t* rp = st.ring_pos_at(r);
      for (int m = 0; m < M; ++m) {
        const int slot = (pos0 + m) % model::WINDOW;
        const std::size_t dst_off = (static_cast<std::size_t>(r) * M + m) * model::KV_DIM;
        std::memcpy(snap.orig_ring_k.data() + dst_off, rk + static_cast<std::size_t>(slot) * model::KV_DIM,
                    static_cast<std::size_t>(model::KV_DIM) * sizeof(std::uint16_t));
        std::memcpy(snap.orig_ring_v.data() + dst_off, rv + static_cast<std::size_t>(slot) * model::KV_DIM,
                    static_cast<std::size_t>(model::KV_DIM) * sizeof(std::uint16_t));
        snap.orig_ring_pos[static_cast<std::size_t>(r) * M + m] = rp[slot];
      }
    }
    snap.hist_k.resize(static_cast<std::size_t>(model::NUM_VISITS) * M * model::KV_DIM);
    snap.hist_v.resize(static_cast<std::size_t>(model::NUM_VISITS) * M * model::KV_DIM);
    snap.hist_attn.resize(static_cast<std::size_t>(model::NUM_VISITS) * M * H);
    snap.hist_mlp.resize(static_cast<std::size_t>(model::NUM_VISITS) * M * H);
  }

  scratch_.ensure(M, weights_.unpadded_vocab_size);
  auto& B0 = scratch_.B0;
  auto& B1 = scratch_.B1;
  auto& B2 = scratch_.B2;
  auto& E = scratch_.E;
  auto& hid = scratch_.hid;
  auto& part = scratch_.part;
  auto& y = scratch_.y;
  auto& y2 = scratch_.y2;
  auto& xin = scratch_.xin;
  auto& mixf = scratch_.mixf;
  auto& msgs = scratch_.msgs;
  auto& xm = scratch_.xm;
  auto& mixm = scratch_.mixm;
  auto& proj_full = scratch_.proj_full;
  auto& attn_out = scratch_.attn_out;
  auto& attn_proj_f32 = scratch_.attn_proj_f32;
  auto& idx = scratch_.idx;
  auto& wts = scratch_.wts;
  auto& xf = scratch_.xf;

  // 1. Embedding + RMSNorm
  const auto t_emb0 = std::chrono::steady_clock::now();
  if (weights_.embed_is_q4 && M <= 8) {
    // M<=8 fast path: decode M x 1,296 B Q4_0 rows + RMSNorm on CPU (~4-30 us, bit-identical to M==1).
    for (int m = 0; m < M; ++m) {
      const std::uint8_t* row_q4 =
          weights_.embed_q4.data() + static_cast<std::size_t>(tokens[m]) * model::EMBED_Q4_ROW_BYTES;
      float* dst = B0.data() + static_cast<std::size_t>(m) * H;
      ops::decode_q4_0_row(row_q4, H, dst);
      float ss = 0.0f;
      for (int c = 0; c < H; ++c) ss += dst[c] * dst[c];
      const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(H) + model::EPS);
      for (int c = 0; c < H; ++c) {
        dst[c] = detail::act_round(dst[c] * rinv * weights_.embed_norm[c]);
      }
    }
  } else if (weights_.embed_is_q4) {
    std::vector<std::uint8_t> gathered_q4(static_cast<std::size_t>(M) * model::EMBED_Q4_ROW_BYTES);
    std::vector<std::int64_t> local_ids(M);
    for (int m = 0; m < M; ++m) {
      local_ids[m] = m;
      std::memcpy(gathered_q4.data() + static_cast<std::size_t>(m) * model::EMBED_Q4_ROW_BYTES,
                  weights_.embed_q4.data() + static_cast<std::size_t>(tokens[m]) * model::EMBED_Q4_ROW_BYTES,
                  model::EMBED_Q4_ROW_BYTES);
    }
    const std::size_t tok_bytes = local_ids.size() * sizeof(std::int64_t);
    const std::size_t q4_bytes = gathered_q4.size();
    const std::size_t out_bytes = static_cast<std::size_t>(M) * H * sizeof(float);
    if (d_embed_tok_.bytes < tok_bytes) d_embed_tok_ = DeviceBuffer(tok_bytes);
    if (d_embed_q4_.bytes < q4_bytes) d_embed_q4_ = DeviceBuffer(q4_bytes);
    if (d_embed_out_.bytes < out_bytes) d_embed_out_ = DeviceBuffer(out_bytes);
    std::memcpy(d_embed_tok_.p, local_ids.data(), tok_bytes);
    d_embed_tok_.flush_host_writes(tok_bytes);
    std::memcpy(d_embed_q4_.p, gathered_q4.data(), q4_bytes);
    d_embed_q4_.flush_host_writes(q4_bytes);

    auto desc = ops::make_inkling_embed_q4_desc(M, M, false);
    desc.token_bounds = ops::TokenBoundsMode::PreValidated;
    ops::EmbedQ4RmsNormArgs args{static_cast<const std::int64_t*>(d_embed_tok_.p), d_embed_q4_.p,
                                 static_cast<const float*>(d_embed_norm_.p), static_cast<float*>(d_embed_out_.p)};
    ops::run_embed_q4_rmsnorm(desc, args, stream_.handle());
    stream_.synchronize();
    d_embed_out_.invalidate_host_reads(out_bytes);
    std::memcpy(B0.data(), d_embed_out_.p, out_bytes);
  } else {
    for (int m = 0; m < M; ++m) {
      const std::uint16_t* row16 = weights_.embed_act.data() + static_cast<std::size_t>(tokens[m]) * H;
      float* dst = B0.data() + static_cast<std::size_t>(m) * H;
      float ss = 0.0f;
      for (int c = 0; c < H; ++c) {
        const float v = detail::act_to_float(row16[c]);
        dst[c] = v;
        ss += v * v;
      }
      const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(H) + model::EPS);
      for (int c = 0; c < H; ++c) {
        dst[c] = detail::act_round(dst[c] * rinv * weights_.embed_norm[c]);
      }
    }
  }
  if (timings) timings->embed_ms += elapsed_ms(t_emb0);

  detail::ParallelForFn pfor = nullptr;
  void* pfor_ctx = nullptr;
  if (backing_ && cfg_.num_threads != 1) {
    backing_->ensure_pool(cfg_.num_threads);
    pfor = &FetchThreadPool::parallel_for_thunk;
    pfor_ctx = backing_->pool.get();
  }

  // Fused GPU-resident path for M == 1..8 (decode, speculative M=8 verify, and M<=8 prefill chunks):
  // executes identical Vulkan shaders as M==1 (0-ULP parity) while batching dense Q4 GEMM (q4_row_gemm_m8,
  // 8x weight reuse) and unique-expert deduplicated EXL3 MoE with only 1 sync fence per visit.
  const bool use_gpu_attn_avail = [&]() {
    if (!ops::has_portable_attn_m1_gpu_ops() || d_attn_q_.bytes == 0) return false;
    if (st.kv_format != PortableKvFormat::Fp8 && st.kv_format != PortableKvFormat::Act) return false;
    for (const auto& lw : weights_.layers) {
      if (lw.d_q_scale.bytes == 0 || lw.d_r_scale.bytes == 0 || lw.d_rel_proj_rounded.bytes == 0 ||
          lw.d_k_cw.bytes == 0 || lw.d_v_cw.bytes == 0) {
        return false;
      }
    }
    return true;
  }();

  const bool can_gpu_fast = [&]() {
    if (M < 1 || M > 8 || d_state_f32_.bytes == 0 || weights_.layers.size() != static_cast<std::size_t>(model::LAYERS)) {
      return false;
    }
    if (M > 1 && !use_gpu_attn_avail) return false;
    if (weights_.unembed_slabs.empty() || d_final_query_.bytes == 0 || d_final_norm_.bytes == 0) return false;
    int slab_rows = 0;
    for (const auto& slab : weights_.unembed_slabs) {
      if ((!slab.is_fp8 && !slab.is_q4) || slab.cols != H) return false;
      slab_rows += slab.rows;
    }
    if (slab_rows != weights_.unpadded_vocab_size) return false;
    for (const auto& lw : weights_.layers) {
      if ((!lw.wo.is_fp8 && !lw.wo.is_q4) || lw.wo.cols != 3072) return false;
      if (!lw.full && (!lw.wproj_all.is_fp8 && !lw.wproj_all.is_q4)) return false;
      if (lw.full || lw.loop) {
        if ((!lw.wproj_qgrs.is_fp8 && !lw.wproj_qgrs.is_q4) ||
            (!lw.wproj_k.is_fp8 && !lw.wproj_k.is_q4) ||
            (!lw.wproj_v.is_fp8 && !lw.wproj_v.is_q4)) {
          return false;
        }
        if (lw.full && ((!lw.wproj_kdyn.is_fp8 && !lw.wproj_kdyn.is_q4) ||
                        (!lw.wproj_vdyn.is_fp8 && !lw.wproj_vdyn.is_q4))) {
          return false;
        }
      }
      if (lw.d_attn_conv_w.bytes == 0 || lw.d_router_act.bytes == 0 || lw.d_router_bias.bytes == 0 ||
          lw.d_mlp_query.bytes == 0 || lw.d_attn_norm_mix.bytes == 0 || lw.d_mlp_norm1.bytes == 0) {
        return false;
      }
      if (lw.loop && (lw.d_qkv_gate_down.bytes == 0 || lw.d_mlp_gate_down.bytes == 0 || lw.d_attn_norm3.bytes == 0)) {
        return false;
      }
    }
    return true;
  }();

  if (can_gpu_fast) {
    constexpr std::uint32_t kSlotB0 = 0;
    constexpr std::uint32_t kSlotB1 = 1;
    constexpr std::uint32_t kSlotB2_0 = 2;
    constexpr std::uint32_t kSlotE_0 = 5;
    constexpr std::uint32_t kSlotHid = 8;
    constexpr std::uint32_t kSlotPart = 9;
    constexpr std::uint32_t kSlotY = 10;
    constexpr std::uint32_t kSlotY2 = 11;
    constexpr std::uint32_t kSlotMixF0 = 12;
    constexpr std::uint32_t kSlotMsg0 = 15;
    constexpr std::uint32_t kSlotMixM = 19;
    constexpr std::uint32_t kNullSlot = 0xffffffffu;
    constexpr std::size_t kStateStrideF32 = 20u * H;

    auto ensure_buf = [](DeviceBuffer& db, std::size_t need) {
      if (db.bytes < need) db = DeviceBuffer(need);
    };
    const int V = weights_.unpadded_vocab_size;
    const int top_k = std::min(model::TOP_K, weights_.num_experts);
    const std::size_t sb_stride = static_cast<std::size_t>(std::max(256, weights_.num_experts)) * 2u;
    ensure_buf(d_state_f32_, static_cast<std::size_t>(M) * kStateStrideF32 * sizeof(float));
    ensure_buf(d_x_act_, (static_cast<std::size_t>(M) * 3u + 3u) * H * sizeof(std::uint16_t));
    ensure_buf(d_attn_out_, static_cast<std::size_t>(M) * 3072u * sizeof(std::uint16_t));
    const std::size_t max_y_rows = static_cast<std::size_t>(want_all_logits ? M : 1) * static_cast<std::size_t>(V);
    const std::size_t max_p_rows = static_cast<std::size_t>(M) * static_cast<std::size_t>(model::PROJ_ROWS_FULL);
    ensure_buf(d_y_f32_, std::max(max_y_rows, max_p_rows) * sizeof(float));
    ensure_buf(d_router_sb_, static_cast<std::size_t>(M) * sb_stride * sizeof(float));
    ensure_buf(d_moe_x_, static_cast<std::size_t>(M) * H * sizeof(std::uint16_t));
    ensure_buf(d_moe_wts_, static_cast<std::size_t>(M) * top_k * sizeof(float));
    ensure_buf(d_moe_act_, static_cast<std::size_t>(M) * top_k * I * sizeof(std::uint16_t));
    if (M > 1) ensure_buf(d_moe_out_, static_cast<std::size_t>(M) * H * sizeof(float));
    if (want_taps) ensure_buf(d_taps_f32_, static_cast<std::size_t>(M) * 3u * H * sizeof(float));
    if (want_snap) {
      ensure_buf(d_hist_k_, static_cast<std::size_t>(model::NUM_VISITS) * M * model::KV_DIM * sizeof(float));
      ensure_buf(d_hist_v_, static_cast<std::size_t>(model::NUM_VISITS) * M * model::KV_DIM * sizeof(float));
      ensure_buf(d_hist_attn_, static_cast<std::size_t>(model::NUM_VISITS) * M * H * sizeof(float));
      ensure_buf(d_hist_mlp_, static_cast<std::size_t>(model::NUM_VISITS) * M * H * sizeof(float));
    }
    if (want_heat) {
      ensure_buf(d_thermal_heat_q8_, st.thermal_heat.size() * sizeof(std::uint32_t));
    }

    const bool use_gpu_attn = use_gpu_attn_avail;
    if (!use_gpu_attn) {
      gpu_kv_owner_ = nullptr;
      gpu_kv_next_pos_ = -1;
    }
    const bool gpu_kv_warm = use_gpu_attn && pos0 > 0 && gpu_kv_owner_ == &st && gpu_kv_next_pos_ == pos0 &&
                             gpu_kv_max_ctx_ == st.max_ctx && gpu_kv_full_slots_ == st.num_full_slots() &&
                             gpu_kv_format_ == st.kv_format;

    // Seed B0 for each token m + conv states (and GPU KV prefix on first GPU call after prefill/reset).
    const auto t_init0 = std::chrono::steady_clock::now();
    auto* state_f32_p = static_cast<float*>(d_state_f32_.p);
    for (int m = 0; m < M; ++m) {
      const std::size_t off_f = static_cast<std::size_t>(m) * kStateStrideF32;
      std::memcpy(state_f32_p + off_f, B0.data() + static_cast<std::size_t>(m) * H,
                  static_cast<std::size_t>(H) * sizeof(float));
      d_state_f32_.flush_host_writes(static_cast<std::size_t>(H) * sizeof(float), off_f * sizeof(float));
    }
    const std::size_t conv_all_bytes = static_cast<std::size_t>(model::NUM_VISITS) * 3u * H * sizeof(float);
    const std::size_t conv_kv_bytes = static_cast<std::size_t>(model::NUM_VISITS) * 3u * model::KV_DIM * sizeof(float);
    if (!gpu_kv_warm) {
      std::memcpy(d_conv_attn_.p, st.conv_attn.data(), conv_all_bytes);
      d_conv_attn_.flush_host_writes(conv_all_bytes);
      std::memcpy(d_conv_mlp_.p, st.conv_mlp.data(), conv_all_bytes);
      d_conv_mlp_.flush_host_writes(conv_all_bytes);
    }
    if (use_gpu_attn) {
      const std::size_t ring_row_bytes = static_cast<std::size_t>(model::KV_DIM) * sizeof(std::uint16_t);
      const std::size_t ring_stride = static_cast<std::size_t>(model::WINDOW) * ring_row_bytes;
      const std::size_t all_ring_bytes = static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * ring_stride;
      const std::size_t all_rpos_bytes = static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * sizeof(std::int32_t);
      ensure_buf(d_k_ring_, all_ring_bytes);
      ensure_buf(d_v_ring_, all_ring_bytes);
      ensure_buf(d_ring_pos_, all_rpos_bytes);
      ensure_buf(d_k_full_, st.k_full.size());
      ensure_buf(d_v_full_, st.v_full.size());
      if (!gpu_kv_warm) {
        std::memcpy(d_conv_k_.p, st.conv_k.data(), conv_kv_bytes);
        d_conv_k_.flush_host_writes(conv_kv_bytes);
        std::memcpy(d_conv_v_.p, st.conv_v.data(), conv_kv_bytes);
        d_conv_v_.flush_host_writes(conv_kv_bytes);
        auto* rpos_dst = static_cast<std::int32_t*>(d_ring_pos_.p);
        const std::size_t total_rpos = static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW;
        for (std::size_t i = 0; i < total_rpos; ++i) {
          rpos_dst[i] = static_cast<std::int32_t>(st.ring_pos[i]);
        }
        d_ring_pos_.flush_host_writes(all_rpos_bytes);
        if (pos0 > 0) {
          const std::size_t ring_rows = static_cast<std::size_t>(std::min(pos0, model::WINDOW));
          const std::size_t copy_ring_b = ring_rows * ring_row_bytes;
          for (int r = 0; r < model::NUM_SLIDING_VISITS; ++r) {
            const std::size_t off = static_cast<std::size_t>(r) * ring_stride;
            std::memcpy(static_cast<std::uint8_t*>(d_k_ring_.p) + off, st.k_ring_at(r), copy_ring_b);
            d_k_ring_.flush_host_writes(copy_ring_b, off);
            std::memcpy(static_cast<std::uint8_t*>(d_v_ring_.p) + off, st.v_ring_at(r), copy_ring_b);
            d_v_ring_.flush_host_writes(copy_ring_b, off);
          }
          const std::size_t full_row_b = st.full_row_bytes();
          const std::size_t full_slot_stride = static_cast<std::size_t>(st.max_ctx) * full_row_b;
          const std::size_t copy_full_b = static_cast<std::size_t>(pos0) * full_row_b;
          for (int s = 0; s < st.num_full_slots(); ++s) {
            const std::size_t off = static_cast<std::size_t>(s) * full_slot_stride;
            std::memcpy(static_cast<std::uint8_t*>(d_k_full_.p) + off, st.k_full_at(s), copy_full_b);
            d_k_full_.flush_host_writes(copy_full_b, off);
            std::memcpy(static_cast<std::uint8_t*>(d_v_full_.p) + off, st.v_full_at(s), copy_full_b);
            d_v_full_.flush_host_writes(copy_full_b, off);
          }
        }
        gpu_kv_owner_ = &st;
        gpu_kv_next_pos_ = pos0;
        gpu_kv_max_ctx_ = st.max_ctx;
        gpu_kv_full_slots_ = st.num_full_slots();
        gpu_kv_format_ = st.kv_format;
      }
      if (want_heat) {
        hal::memset_async(d_thermal_heat_q8_.p, 0, st.thermal_heat.size() * sizeof(std::uint32_t), stream_.handle());
      }
    }
    if (timings) timings->misc_ms += elapsed_ms(t_init0);

    // Keep previous layer's pinned expert slots alive until the GPU batch executing MoE(v-1) syncs!
    std::vector<ExpertSlot*> pending_pinned;
    struct PendingPinGuard {
      hal::Stream* stream = nullptr;
      ExpertBacking* backing = nullptr;
      std::vector<ExpertSlot*>* slots = nullptr;
      ~PendingPinGuard() {
        if (backing && slots && !slots->empty()) {
          if (stream) stream->synchronize();
          backing->unpin_slots(*slots);
          slots->clear();
        }
      }
    } pending_guard{&stream_, backing_.get(), &pending_pinned};

    auto release_pending_pins = [&]() {
      if (backing_ && !pending_pinned.empty()) {
        backing_->unpin_slots(pending_pinned);
        pending_pinned.clear();
      }
    };

    auto fill_block_slots = [](int l, int p, std::uint32_t out_arr[4]) -> std::uint32_t {
      if (l < 1) return 0u;
      if (l < 7) {
        out_arr[0] = kSlotB0;
        return 1u;
      }
      if (l < 13) {
        out_arr[0] = kSlotB0;
        out_arr[1] = kSlotB1;
        return 2u;
      }
      if (l < 19) {
        out_arr[0] = kSlotB0;
        out_arr[1] = kSlotB1;
        out_arr[2] = kSlotB2_0 + static_cast<std::uint32_t>(l < model::LOOP_END ? p : 2);
        return 3u;
      }
      out_arr[0] = kSlotB0;
      out_arr[1] = kSlotB1;
      out_arr[2] = kSlotB2_0 + 2u;
      out_arr[3] = kSlotE_0 + 2u;
      return 4u;
    };

    auto enqueue_dense_gpu = [&](const PortableDenseMatrix& mat, const void* x_ptr, int m_cnt, int x_stride,
                                 int y_stride, int y_row_off, bool concurrent_in_batch) {
      if (mat.is_q4) {
        ops::Q4RowGemvDesc desc;
        desc.M = m_cnt;
        desc.rows = mat.rows;
        desc.cols = mat.cols;
        desc.x_stride = x_stride;
        desc.k_stride = mat.cols;
        desc.y_stride = y_stride;
        desc.y_row_off = y_row_off;
        desc.input_dtype = kActDType;
        desc.output_dtype = DType::FP32;
        desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
        desc.concurrent_in_batch = concurrent_in_batch;
        ops::Q4RowGemvArgs args{x_ptr, mat.q4_nibbles.p,
                                static_cast<const std::uint16_t*>(mat.q4_scales.p), d_y_f32_.p};
        ops::run_q4_row_gemv(desc, args, stream_.handle());
      } else {
        ops::Fp8RowGemvDesc desc;
        desc.M = m_cnt;
        desc.rows = mat.rows;
        desc.cols = mat.cols;
        desc.x_stride = x_stride;
        desc.k_stride = mat.cols;
        desc.y_stride = y_stride;
        desc.y_row_off = y_row_off;
        desc.input_dtype = kActDType;
        desc.output_dtype = DType::FP32;
        desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
        desc.concurrent_in_batch = concurrent_in_batch;
        ops::Fp8RowGemvArgs args{x_ptr, mat.fp8_weights.p,
                                 static_cast<const float*>(mat.fp8_scales.p), d_y_f32_.p};
        ops::run_fp8_row_gemv(desc, args, stream_.handle());
      }
    };

    int tap_idx = 0;

    for (int v = 0; v < model::NUM_VISITS; ++v) {
      if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
        stream_.synchronize();
        release_pending_pins();
        gpu_kv_owner_ = nullptr;
        gpu_kv_next_pos_ = -1;
        if (v > 0) st.reset();
        return false;
      }

      // GPU Batch 1: [MoE(v-1) already queued] -> msgs/attn_mix/qkv_gates -> wproj(v) -> attn(v)
      const auto t_b1 = std::chrono::steady_clock::now();
      const int l = model::VISITS[v].layer;
      const int p = model::VISITS[v].pass;
      const PortableLayerWeights& lw = weights_.layers[l];
      const bool use_msgs = lw.loop && p > 0;
      const bool boundary = (l % model::BLOCK == 0);
      const bool single = !lw.full && !use_msgs;
      const int x_tok_stride = single ? H : (3 * H);
      std::uint32_t blk_slots[4] = {0, 0, 0, 0};
      const std::uint32_t nblocks = fill_block_slots(l, p, blk_slots);

      std::uint32_t hid_slot = kSlotHid;
      std::uint32_t base_slot = kSlotPart;
      std::uint32_t write_slot_v = kSlotY2;
      if (v == 0) {
        hid_slot = kSlotB0;
        base_slot = kSlotB0;
        write_slot_v = kNullSlot;
      } else if (l == model::LOOP_START && p > 0) {
        hid_slot = kSlotB1;
        base_slot = kSlotB1;
        write_slot_v = kNullSlot;
      } else {
        hid_slot = (l == 6) ? kSlotB1
                            : (l == 12) ? (kSlotB2_0 + static_cast<std::uint32_t>(p))
                                        : (l == 18) ? (kSlotE_0 + 2u) : kSlotHid;
        base_slot = kSlotPart;
        write_slot_v = kSlotY2;
      }

      const std::uint32_t nq = lw.attn_query.empty() ? 1u : static_cast<std::uint32_t>(lw.attn_query.size() / H);
      const std::uint32_t partial_slot = (hid_slot != base_slot) ? hid_slot : kNullSlot;

      for (int m = 0; m < M; ++m) {
        float* st_m = state_f32_p + static_cast<std::size_t>(m) * kStateStrideF32;
        std::uint32_t write_slot = write_slot_v;
        if (use_msgs) {
          const int i = l - model::LOOP_START;
          ops::PortableMixM1Args ma;
          ma.state_f32 = st_m;
          ma.queries = static_cast<const float*>(d_message_queries_.p) + static_cast<std::size_t>(i) * 4u * H;
          ma.nblocks = 1u;
          ma.blk[0] = kSlotB2_0 + static_cast<std::uint32_t>(p - 1);
          ma.base_slot = (i == 0) ? kSlotPart : (kSlotE_0 + static_cast<std::uint32_t>(p - 1));
          ma.write_slot = (i == 0) ? kSlotY2 : kNullSlot;
          ma.partial_slot = (i == 0) ? (kSlotE_0 + static_cast<std::uint32_t>(p - 1)) : kNullSlot;
          ma.Q = 4u;
          ma.skip = false;
          ma.out_f32_slot = kSlotMsg0;
          ma.act_dtype = kActDType;
          ops::run_portable_mix_m1(ma, stream_.handle());
          if (i == 0) write_slot = kNullSlot;
        }

        void* x_m_dst = static_cast<std::uint16_t*>(d_x_act_.p) + static_cast<std::size_t>(m) * x_tok_stride;
        ops::PortableMixM1Args aa;
        aa.state_f32 = st_m;
        aa.nblocks = nblocks;
        for (std::uint32_t i = 0; i < nblocks; ++i) aa.blk[i] = blk_slots[i];
        aa.base_slot = base_slot;
        aa.write_slot = write_slot;
        aa.partial_slot = partial_slot;
        aa.act_dtype = kActDType;
        if (use_msgs) {
          aa.queries = lw.d_attn_query.bytes > 0 ? static_cast<const float*>(lw.d_attn_query.p) : nullptr;
          aa.Q = nq;
          aa.skip = (nblocks == 0u && nq == 1u && aa.queries == nullptr);
          aa.out_f32_slot = kSlotMixF0;
          ops::run_portable_mix_m1(aa, stream_.handle());

          ops::PortableMsgGatesM1Args ga;
          ga.state_f32 = st_m;
          ga.h_slot = kSlotMixF0;
          ga.h_shared = !lw.full;
          ga.msg_slot = kSlotMsg0;
          ga.G = 3u;
          ga.act_dtype = kActDType;
          ga.w_down = lw.d_qkv_gate_down.p;
          ga.w_forget = lw.d_qkv_gate_forget16.p;
          ga.w_gain = lw.d_qkv_gate_gain16.p;
          ga.norm_w = static_cast<const float*>(lw.d_attn_norm3.p);
          ga.scratch_cat = static_cast<float*>(d_gate_cat_.p);
          ga.scratch_g = static_cast<float*>(d_gate_g_.p);
          ga.scratch_gated = static_cast<float*>(d_gate_gated_.p);
          ga.out_act = x_m_dst;
          ops::run_portable_msg_gates_m1(ga, stream_.handle());
        } else {
          aa.queries = (l > 0 && lw.d_attn_query.bytes > 0) ? static_cast<const float*>(lw.d_attn_query.p) : nullptr;
          aa.Q = (l > 0) ? nq : 1u;
          aa.skip = (nblocks == 0u && aa.Q == 1u && aa.queries == nullptr);
          aa.norm_w = static_cast<const float*>(lw.d_attn_norm_mix.p);
          aa.out_act = x_m_dst;
          ops::run_portable_mix_m1(aa, stream_.handle());
        }
      }

      if (want_taps && tap_idx < 3 && v == kTapVisits[tap_idx]) {
        hal::memcpy_d2d_strided_async(
            static_cast<float*>(d_taps_f32_.p) + static_cast<std::size_t>(tap_idx) * H,
            static_cast<std::size_t>(3u) * H * sizeof(float),
            state_f32_p + static_cast<std::size_t>(hid_slot) * H,
            static_cast<std::size_t>(20u) * H * sizeof(float),
            static_cast<std::size_t>(H) * sizeof(float), M, stream_.handle());
        ++tap_idx;
      }

      const int R = model::proj_rows(lw.full);
      if (single) {
        enqueue_dense_gpu(lw.wproj_all, d_x_act_.p, M, H, lw.wproj_all.rows, 0, false);
      } else {
        struct ProjSeg {
          const PortableDenseMatrix* mat = nullptr;
          int xin_idx = 0;
          int row_begin = 0;
        };
        ProjSeg segs[5];
        int nsegs = 0;
        if (lw.wproj_qgrs.rows > 0) segs[nsegs++] = {&lw.wproj_qgrs, 0, 0};
        if (lw.wproj_k.rows > 0) segs[nsegs++] = {&lw.wproj_k, 1, model::SEG_BEGIN[model::SEG_K]};
        if (lw.wproj_v.rows > 0) segs[nsegs++] = {&lw.wproj_v, 2, model::SEG_BEGIN[model::SEG_V]};
        if (lw.full) {
          if (lw.wproj_kdyn.rows > 0) segs[nsegs++] = {&lw.wproj_kdyn, 1, model::SEG_BEGIN[model::SEG_K_DYN]};
          if (lw.wproj_vdyn.rows > 0) segs[nsegs++] = {&lw.wproj_vdyn, 2, model::SEG_BEGIN[model::SEG_V_DYN]};
        }
        for (int s = 0; s < nsegs; ++s) {
          const void* x_ptr = static_cast<const std::uint16_t*>(d_x_act_.p) + static_cast<std::size_t>(segs[s].xin_idx) * H;
          enqueue_dense_gpu(*segs[s].mat, x_ptr, M, x_tok_stride, R, segs[s].row_begin, s > 0);
        }
      }

      if (want_snap) {
        const float* p0 = static_cast<const float*>(d_y_f32_.p);
        const std::size_t kv_bytes = static_cast<std::size_t>(model::KV_DIM) * sizeof(float);
        const std::size_t r_bytes = static_cast<std::size_t>(R) * sizeof(float);
        hal::memcpy_d2d_strided_async(
            static_cast<float*>(d_hist_k_.p) + static_cast<std::size_t>(v) * M * model::KV_DIM, kv_bytes,
            p0 + model::SEG_BEGIN[model::SEG_K], r_bytes, kv_bytes, M, stream_.handle());
        hal::memcpy_d2d_strided_async(
            static_cast<float*>(d_hist_v_.p) + static_cast<std::size_t>(v) * M * model::KV_DIM, kv_bytes,
            p0 + model::SEG_BEGIN[model::SEG_V], r_bytes, kv_bytes, M, stream_.handle());
      }

      if (use_gpu_attn) {
        for (int m = 0; m < M; ++m) {
          const int pos_m = pos0 + m;
          ops::PortableAttnM1Args at;
          at.proj_f32 = static_cast<const float*>(d_y_f32_.p) + static_cast<std::size_t>(m) * R;
          at.q_scale = static_cast<const float*>(lw.d_q_scale.p);
          at.r_scale = static_cast<const float*>(lw.d_r_scale.p);
          at.rel_proj = static_cast<const float*>(lw.d_rel_proj_rounded.p);
          at.k_cw = static_cast<const float*>(lw.d_k_cw.p);
          at.v_cw = static_cast<const float*>(lw.d_v_cw.p);
          at.conv_k_state = static_cast<float*>(d_conv_k_.p) + static_cast<std::size_t>(v) * 3u * model::KV_DIM;
          at.conv_v_state = static_cast<float*>(d_conv_v_.p) + static_cast<std::size_t>(v) * 3u * model::KV_DIM;
          if (lw.full) {
            const int fslot = st.full_slot(v);
            const std::size_t slot_b = static_cast<std::size_t>(st.max_ctx) * st.full_row_bytes();
            at.k_cache_slot = static_cast<std::uint8_t*>(d_k_full_.p) + static_cast<std::size_t>(fslot) * slot_b;
            at.v_cache_slot = static_cast<std::uint8_t*>(d_v_full_.p) + static_cast<std::size_t>(fslot) * slot_b;
            at.kv_slot_bytes = slot_b;
            at.ring_pos_slot = nullptr;
          } else {
            const int ridx = model::RING_INDEX[v];
            const std::size_t ring_b = static_cast<std::size_t>(model::WINDOW) * model::KV_DIM * sizeof(std::uint16_t);
            at.k_cache_slot = static_cast<std::uint8_t*>(d_k_ring_.p) + static_cast<std::size_t>(ridx) * ring_b;
            at.v_cache_slot = static_cast<std::uint8_t*>(d_v_ring_.p) + static_cast<std::size_t>(ridx) * ring_b;
            at.kv_slot_bytes = ring_b;
            at.ring_pos_slot = static_cast<std::int32_t*>(d_ring_pos_.p) + static_cast<std::size_t>(ridx) * model::WINDOW;
          }
          at.scratch_q = static_cast<float*>(d_attn_q_.p);
          at.scratch_rel = static_cast<float*>(d_attn_rel_.p);
          at.out_act = static_cast<std::uint16_t*>(d_attn_out_.p) + static_cast<std::size_t>(m) * 3072u;
          at.is_full = lw.full;
          at.kv_format = (st.kv_format == PortableKvFormat::Fp8) ? 1u : 0u;
          at.act_dtype = kActDType;
          at.pos = static_cast<std::uint32_t>(pos_m);
          at.tau = lw.full ? (1.0f + 0.1f * std::log(std::max(static_cast<float>(pos_m + 1) / 8192.0f, 1.0f))) : 1.0f;
          at.q_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_Q]);
          at.gate_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_GATE]);
          at.rel_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_REL]);
          at.sink_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_SINK]);
          at.k_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_K]);
          at.v_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_V]);
          at.kdyn_off = lw.full ? static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_K_DYN]) : 0u;
          at.vdyn_off = lw.full ? static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_V_DYN]) : 0u;
          const bool track_this = want_heat && lw.full &&
                                  (spec_opts->track_thermal_all_tokens ? (pos_m >= st.thermal_min_qpos) : (m == 0));
          if (track_this) {
            at.thermal_heat_q8 = static_cast<std::uint32_t*>(d_thermal_heat_q8_.p);
            at.thermal_max_pages = static_cast<std::uint32_t>(st.thermal_heat.size());
          }
          ops::run_portable_attn_m1(at, stream_.handle());
        }
        if (timings) timings->dense_ms += elapsed_ms(t_b1);
      } else {
        stream_.synchronize();
        release_pending_pins();
        d_y_f32_.invalidate_host_reads(static_cast<std::size_t>(R) * sizeof(float));
        if (timings) timings->dense_ms += elapsed_ms(t_b1);

        // CPU attention step (M==1 only when !use_gpu_attn)
        const auto t_attn0 = std::chrono::steady_clock::now();
        detail::portable_attn_step(lw, v, st, static_cast<const float*>(d_y_f32_.p), R, 1, pos0,
                                   static_cast<std::uint16_t*>(d_attn_out_.p), cfg_.num_threads, pfor, pfor_ctx);
        d_attn_out_.flush_host_writes(static_cast<std::size_t>(3072) * sizeof(std::uint16_t));
        if (timings) timings->attn_ms += elapsed_ms(t_attn0);
      }

      // GPU Batch 2: wo(v) -> sconv -> mlp_mix (+ mlp_gates) -> router(v) -> SYNC
      const auto t_b2 = std::chrono::steady_clock::now();
      enqueue_dense_gpu(lw.wo, d_attn_out_.p, M, lw.wo.cols, lw.wo.rows, 0, false);

      if (want_snap) {
        float* ha_dst = static_cast<float*>(d_hist_attn_.p) + static_cast<std::size_t>(v) * M * H;
        hal::memcpy_d2d_async(ha_dst, d_y_f32_.p, static_cast<std::size_t>(M) * H * sizeof(float), stream_.handle());
      }

      for (int m = 0; m < M; ++m) {
        float* st_m = state_f32_p + static_cast<std::size_t>(m) * kStateStrideF32;
        {
          ops::PortableSconvM1Args sa;
          sa.in_f32 = static_cast<const float*>(d_y_f32_.p) + static_cast<std::size_t>(m) * H;
          sa.conv_w = static_cast<const float*>(lw.d_attn_conv_w.p);
          sa.conv_state = static_cast<float*>(d_conv_attn_.p) + static_cast<std::size_t>(v) * 3u * H;
          sa.state_f32 = st_m;
          sa.out_slot = kSlotY;
          ops::run_portable_sconv_m1(sa, stream_.handle());
        }

        void* moe_x_m = static_cast<std::uint16_t*>(d_moe_x_.p) + static_cast<std::size_t>(m) * H;
        {
          std::uint32_t m_nblocks = nblocks;
          std::uint32_t m_blk[4] = {blk_slots[0], blk_slots[1], blk_slots[2], blk_slots[3]};
          if (boundary && m_nblocks < 4u) m_blk[m_nblocks++] = hid_slot;
          ops::PortableMixM1Args ma;
          ma.state_f32 = st_m;
          ma.nblocks = m_nblocks;
          for (std::uint32_t i = 0; i < m_nblocks; ++i) ma.blk[i] = m_blk[i];
          ma.base_slot = boundary ? kNullSlot : hid_slot;
          ma.write_slot = kSlotY;
          ma.partial_slot = kSlotPart;
          ma.queries = static_cast<const float*>(lw.d_mlp_query.p);
          ma.Q = 1u;
          ma.skip = false;
          ma.act_dtype = kActDType;
          if (use_msgs) {
            ma.out_f32_slot = kSlotMixM;
            ops::run_portable_mix_m1(ma, stream_.handle());

            ops::PortableMsgGatesM1Args ga;
            ga.state_f32 = st_m;
            ga.h_slot = kSlotMixM;
            ga.h_shared = false;
            ga.msg_slot = kSlotMsg0 + 3u;
            ga.G = 1u;
            ga.act_dtype = kActDType;
            ga.w_down = lw.d_mlp_gate_down.p;
            ga.w_forget = lw.d_mlp_gate_forget16.p;
            ga.w_gain = lw.d_mlp_gate_gain16.p;
            ga.norm_w = static_cast<const float*>(lw.d_mlp_norm1.p);
            ga.scratch_cat = static_cast<float*>(d_gate_cat_.p);
            ga.scratch_g = static_cast<float*>(d_gate_g_.p);
            ga.scratch_gated = static_cast<float*>(d_gate_gated_.p);
            ga.out_act = moe_x_m;
            ops::run_portable_msg_gates_m1(ga, stream_.handle());
          } else {
            ma.norm_w = static_cast<const float*>(lw.d_mlp_norm1.p);
            ma.out_act = moe_x_m;
            ops::run_portable_mix_m1(ma, stream_.handle());
          }
        }

        {
          ops::PortableRouterM1Args ra;
          ra.x_act = moe_x_m;
          ra.w_act = lw.d_router_act.p;
          ra.bias = static_cast<const float*>(lw.d_router_bias.p);
          ra.out_sb = static_cast<float*>(d_router_sb_.p) + static_cast<std::size_t>(m) * sb_stride;
          ra.num_experts = static_cast<std::uint32_t>(weights_.num_experts);
          ra.act_dtype = kActDType;
          ops::run_portable_router_m1(ra, stream_.handle());
        }
      }

      stream_.synchronize();
      release_pending_pins();
      const std::size_t sb_bytes = static_cast<std::size_t>(M) * sb_stride * sizeof(float);
      d_router_sb_.invalidate_host_reads(sb_bytes);
      if (timings) timings->dense_ms += elapsed_ms(t_b2);

      // Fast CPU top-8 per token across M tokens
      const auto t_top0 = std::chrono::steady_clock::now();
      int stack_ord[256];
      std::vector<int> heap_ord;
      int* order = stack_ord;
      if (weights_.num_experts > 256) {
        heap_ord.resize(static_cast<std::size_t>(weights_.num_experts));
        order = heap_ord.data();
      }
      for (int m = 0; m < M; ++m) {
        const auto* scores = static_cast<const float*>(d_router_sb_.p) + static_cast<std::size_t>(m) * sb_stride;
        const float* biased = scores + weights_.num_experts;
        for (int e = 0; e < weights_.num_experts; ++e) order[e] = e;
        std::partial_sort(order, order + top_k, order + weights_.num_experts, [&](int a, int b) {
          if (biased[a] != biased[b]) return biased[a] > biased[b];
          return a < b;
        });
        float s_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) s_sum += scores[order[k]];
        const float rscale = model::ROUTE_SCALE / (s_sum + 1e-20f);
        for (int k = 0; k < model::TOP_K; ++k) {
          idx[static_cast<std::size_t>(m) * model::TOP_K + k] = (k < top_k) ? order[k] : 0;
          wts[static_cast<std::size_t>(m) * model::TOP_K + k] =
              (k < top_k) ? (scores[order[k]] * rscale) : 0.0f;
        }
      }
      if (timings) timings->misc_ms += elapsed_ms(t_top0);

      // Deduplicate unique experts across all M * top_k slots, fetch missing ONCE, enqueue EXL3 MoE!
      const auto t_fetch0 = std::chrono::steady_clock::now();
      const int nslots = M * top_k;
      std::vector<int> unique_e;
      unique_e.reserve(static_cast<std::size_t>(nslots));
      local_idx_.resize(static_cast<std::size_t>(nslots));
      for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
          const int s = m * top_k + k;
          const int e = idx[static_cast<std::size_t>(m) * model::TOP_K + k];
          int found = -1;
          for (int u = 0; u < static_cast<int>(unique_e.size()); ++u) {
            if (unique_e[u] == e) {
              found = u;
              break;
            }
          }
          if (found < 0) {
            found = static_cast<int>(unique_e.size());
            unique_e.push_back(e);
          }
          local_idx_[static_cast<std::size_t>(s)] = found;
        }
      }
      const int U = static_cast<int>(unique_e.size());
      const int b13 = lw.experts.w13_bits;
      const int b2 = lw.experts.w2_bits;
      float* conv_mlp_v = static_cast<float*>(d_conv_mlp_.p) + static_cast<std::size_t>(v) * 3u * H;
      float* y2_gpu_dst = (M == 1) ? (state_f32_p + static_cast<std::size_t>(kSlotY2) * H)
                                   : static_cast<float*>(d_moe_out_.p);
      float* hist_mlp_v = want_snap
                              ? (static_cast<float*>(d_hist_mlp_.p) + static_cast<std::size_t>(v) * M * H)
                              : nullptr;

      if (backing_ && backing_->model) {
        pending_pinned.assign(static_cast<std::size_t>(U), nullptr);
        std::vector<int> miss_u;
        miss_u.reserve(static_cast<std::size_t>(U));
        for (int u = 0; u < U; ++u) {
          pending_pinned[u] = backing_->try_get_cached_pinned(l, unique_e[u]);
          if (!pending_pinned[u]) miss_u.push_back(u);
        }
        if (!miss_u.empty()) {
          backing_->fetch_missing_experts(l, unique_e, miss_u, pending_pinned, cfg_.num_threads);
        }
        if (timings) timings->moe_fetch_ms += elapsed_ms(t_fetch0);

        const auto t_up0 = std::chrono::steady_clock::now();
        const std::size_t wts_bytes = static_cast<std::size_t>(nslots) * sizeof(float);
        auto* wts_dst = static_cast<float*>(d_moe_wts_.p);
        for (int m = 0; m < M; ++m) {
          std::memcpy(wts_dst + static_cast<std::size_t>(m) * top_k,
                      wts.data() + static_cast<std::size_t>(m) * model::TOP_K,
                      static_cast<std::size_t>(top_k) * sizeof(float));
        }
        d_moe_wts_.flush_host_writes(wts_bytes);
        std::vector<ops::Exl3ExpertSlice> w13_slices(static_cast<std::size_t>(nslots));
        std::vector<ops::Exl3ExpertSlice> w2_slices(static_cast<std::size_t>(nslots));
        for (int s = 0; s < nslots; ++s) {
          const ExpertSlot* sl = pending_pinned[local_idx_[s]];
          w13_slices[s] = ops::Exl3ExpertSlice{sl->w13_codes(), sl->w13_rin(), sl->w13_rout()};
          w2_slices[s] = ops::Exl3ExpertSlice{sl->w2_codes(), sl->w2_rin(), sl->w2_rout()};
        }
        if (timings) timings->moe_upload_ms += elapsed_ms(t_up0);

        const auto t_gpu0 = std::chrono::steady_clock::now();
        ops::Exl3MoeUpDesc up_d;
        up_d.bits = b13;
        up_d.M = M;
        up_d.hidden_size = H;
        up_d.inter_size = I;
        up_d.num_experts = U;
        up_d.top_k = top_k;
        up_d.io_dtype = kActDType;
        up_d.gate_softcap = model::GATE_SOFTCAP;
        up_d.up_softcap = model::UP_SOFTCAP;
        ops::run_exl3_moe_up_direct(up_d, d_moe_x_.p, w13_slices, d_moe_act_.p, stream_.handle());

        ops::Exl3MoeDownDesc dn_d;
        dn_d.bits = b2;
        dn_d.M = M;
        dn_d.hidden_size = H;
        dn_d.inter_size = I;
        dn_d.num_experts = U;
        dn_d.top_k = top_k;
        dn_d.act_dtype = kActDType;
        dn_d.apply_short_conv = true;
        ops::run_exl3_moe_down_direct(dn_d, d_moe_act_.p, static_cast<const float*>(d_moe_wts_.p), w2_slices,
                                      static_cast<const float*>(lw.d_mlp_conv_w.p), conv_mlp_v,
                                      y2_gpu_dst, hist_mlp_v, stream_.handle());
        if (M > 1) {
          hal::memcpy_d2d_strided_async(
              state_f32_p + static_cast<std::size_t>(kSlotY2) * H,
              static_cast<std::size_t>(20u) * H * sizeof(float),
              y2_gpu_dst, static_cast<std::size_t>(H) * sizeof(float),
              static_cast<std::size_t>(H) * sizeof(float), M, stream_.handle());
        }
        if (timings) timings->moe_gpu_ms += elapsed_ms(t_gpu0);
      } else {
        if (timings) timings->moe_fetch_ms += elapsed_ms(t_fetch0);
        const auto t_up0 = std::chrono::steady_clock::now();
        const std::size_t w13_cstride = static_cast<std::size_t>((2 * I) / 16) * (H / 16) * (32 * b13);
        const std::size_t w2_cstride = static_cast<std::size_t>(H / 16) * (I / 16) * (32 * b2);
        const std::size_t w13_rin_stride = static_cast<std::size_t>(H) * sizeof(std::uint16_t);
        const std::size_t w13_rout_stride = static_cast<std::size_t>(2 * I) * sizeof(std::uint16_t);
        const std::size_t w2_rin_stride = static_cast<std::size_t>(I) * sizeof(std::uint16_t);
        const std::size_t w2_rout_stride = static_cast<std::size_t>(H) * sizeof(std::uint16_t);
        ensure_buf(d_moe_idx_, static_cast<std::size_t>(nslots) * sizeof(std::int32_t));
        ensure_buf(d_moe_w13_codes_, static_cast<std::size_t>(U) * w13_cstride);
        ensure_buf(d_moe_w13_rin_, static_cast<std::size_t>(U) * w13_rin_stride);
        ensure_buf(d_moe_w13_rout_, static_cast<std::size_t>(U) * w13_rout_stride);
        ensure_buf(d_moe_w2_codes_, static_cast<std::size_t>(U) * w2_cstride);
        ensure_buf(d_moe_w2_rin_, static_cast<std::size_t>(U) * w2_rin_stride);
        ensure_buf(d_moe_w2_rout_, static_cast<std::size_t>(U) * w2_rout_stride);
        sub_wts_.resize(static_cast<std::size_t>(nslots));
        for (int m = 0; m < M; ++m) {
          std::memcpy(sub_wts_.data() + static_cast<std::size_t>(m) * top_k,
                      wts.data() + static_cast<std::size_t>(m) * model::TOP_K,
                      static_cast<std::size_t>(top_k) * sizeof(float));
        }
        d_moe_idx_.copy_from_host(local_idx_.data(), static_cast<std::size_t>(nslots) * sizeof(std::int32_t));
        d_moe_wts_.copy_from_host(sub_wts_.data(), sub_wts_.size() * sizeof(float));
        for (int u = 0; u < U; ++u) {
          const std::size_t uu = static_cast<std::size_t>(u);
          const std::size_t ee = static_cast<std::size_t>(unique_e[u]);
          d_moe_w13_codes_.copy_from_host(lw.experts.w13_codes.data() + ee * w13_cstride, w13_cstride, uu * w13_cstride);
          d_moe_w13_rin_.copy_from_host(lw.experts.w13_rin.data() + ee * H, w13_rin_stride, uu * w13_rin_stride);
          d_moe_w13_rout_.copy_from_host(lw.experts.w13_rout.data() + ee * (2 * I), w13_rout_stride, uu * w13_rout_stride);
          d_moe_w2_codes_.copy_from_host(lw.experts.w2_codes.data() + ee * w2_cstride, w2_cstride, uu * w2_cstride);
          d_moe_w2_rin_.copy_from_host(lw.experts.w2_rin.data() + ee * I, w2_rin_stride, uu * w2_rin_stride);
          d_moe_w2_rout_.copy_from_host(lw.experts.w2_rout.data() + ee * H, w2_rout_stride, uu * w2_rout_stride);
        }
        if (timings) timings->moe_upload_ms += elapsed_ms(t_up0);

        const auto t_gpu0 = std::chrono::steady_clock::now();
        ops::Exl3MoeUpDesc up_d{b13, M, H, I, U, top_k, kActDType, model::GATE_SOFTCAP, model::UP_SOFTCAP};
        ops::Exl3MoeUpArgs up_a{d_moe_x_.p, static_cast<const std::int32_t*>(d_moe_idx_.p),
                                d_moe_w13_codes_.p, d_moe_w13_rin_.p, d_moe_w13_rout_.p, d_moe_act_.p};
        ops::run_exl3_moe_up(up_d, up_a, stream_.handle());
        ops::Exl3MoeDownDesc dn_d{b2, M, H, I, U, top_k, kActDType, true};
        ops::Exl3MoeDownArgs dn_a{d_moe_act_.p, static_cast<const std::int32_t*>(d_moe_idx_.p),
                                  static_cast<const float*>(d_moe_wts_.p), d_moe_w2_codes_.p, d_moe_w2_rin_.p,
                                  d_moe_w2_rout_.p, static_cast<const float*>(lw.d_mlp_conv_w.p), conv_mlp_v,
                                  y2_gpu_dst, hist_mlp_v};
        ops::run_exl3_moe_down(dn_d, dn_a, stream_.handle());
        if (M > 1) {
          hal::memcpy_d2d_strided_async(
              state_f32_p + static_cast<std::size_t>(kSlotY2) * H,
              static_cast<std::size_t>(20u) * H * sizeof(float),
              y2_gpu_dst, static_cast<std::size_t>(H) * sizeof(float),
              static_cast<std::size_t>(H) * sizeof(float), M, stream_.handle());
        }
        if (timings) timings->moe_gpu_ms += elapsed_ms(t_gpu0);
      }
    }

    // Final mix + unembed chained straight after MoE(47) -> ONE final sync!
    const auto t_unemb = std::chrono::steady_clock::now();
    const bool need_all_xf = (want_all_logits || want_taps);
    const int xf_beg = need_all_xf ? 0 : (M - 1);
    for (int m = xf_beg; m < M; ++m) {
      ops::PortableMixM1Args fa;
      fa.state_f32 = state_f32_p + static_cast<std::size_t>(m) * kStateStrideF32;
      fa.nblocks = 4u;
      fa.blk[0] = kSlotB0;
      fa.blk[1] = kSlotB1;
      fa.blk[2] = kSlotB2_0 + 2u;
      fa.blk[3] = kSlotE_0 + 2u;
      fa.base_slot = kSlotPart;
      fa.write_slot = kSlotY2;
      fa.partial_slot = kNullSlot;
      fa.queries = static_cast<const float*>(d_final_query_.p);
      fa.norm_w = static_cast<const float*>(d_final_norm_.p);
      fa.out_act = static_cast<std::uint16_t*>(d_x_act_.p) + static_cast<std::size_t>(m) * H;
      fa.Q = 1u;
      fa.skip = false;
      fa.act_dtype = kActDType;
      ops::run_portable_mix_m1(fa, stream_.handle());
    }
    const int unemb_m = want_all_logits ? M : 1;
    const void* unemb_x = want_all_logits
                              ? d_x_act_.p
                              : (static_cast<const std::uint16_t*>(d_x_act_.p) + static_cast<std::size_t>(M - 1) * H);
    const bool do_unembed = (want_all_logits || out_last_logits != nullptr || M == 1);
    if (do_unembed) {
      int r_off = 0;
      for (std::size_t si = 0; si < weights_.unembed_slabs.size(); ++si) {
        const auto& slab = weights_.unembed_slabs[si];
        enqueue_dense_gpu(slab, unemb_x, unemb_m, H, V, r_off, si > 0u);
        r_off += slab.rows;
      }
    }
    stream_.synchronize();
    release_pending_pins();
    if (do_unembed) {
      d_y_f32_.invalidate_host_reads(static_cast<std::size_t>(unemb_m) * V * sizeof(float));
    }
    d_conv_attn_.invalidate_host_reads(conv_all_bytes);
    d_conv_mlp_.invalidate_host_reads(conv_all_bytes);
    std::memcpy(st.conv_attn.data(), d_conv_attn_.p, conv_all_bytes);
    std::memcpy(st.conv_mlp.data(), d_conv_mlp_.p, conv_all_bytes);
    if (use_gpu_attn) {
      d_conv_k_.invalidate_host_reads(conv_kv_bytes);
      d_conv_v_.invalidate_host_reads(conv_kv_bytes);
      std::memcpy(st.conv_k.data(), d_conv_k_.p, conv_kv_bytes);
      std::memcpy(st.conv_v.data(), d_conv_v_.p, conv_kv_bytes);
      const std::size_t ring_row_bytes = static_cast<std::size_t>(model::KV_DIM) * sizeof(std::uint16_t);
      const std::size_t ring_stride = static_cast<std::size_t>(model::WINDOW) * ring_row_bytes;
      const std::size_t full_row_b = st.full_row_bytes();
      const std::size_t full_slot_stride = static_cast<std::size_t>(st.max_ctx) * full_row_b;
      for (int m = 0; m < M; ++m) {
        const int pm = pos0 + m;
        const int rslot = pm % model::WINDOW;
        const std::size_t rslot_b = static_cast<std::size_t>(rslot) * ring_row_bytes;
        for (int r = 0; r < model::NUM_SLIDING_VISITS; ++r) {
          const std::size_t off = static_cast<std::size_t>(r) * ring_stride + rslot_b;
          d_k_ring_.invalidate_host_reads(ring_row_bytes, off);
          d_v_ring_.invalidate_host_reads(ring_row_bytes, off);
          std::memcpy(st.k_ring_at(r) + static_cast<std::size_t>(rslot) * model::KV_DIM,
                      static_cast<const std::uint8_t*>(d_k_ring_.p) + off, ring_row_bytes);
          std::memcpy(st.v_ring_at(r) + static_cast<std::size_t>(rslot) * model::KV_DIM,
                      static_cast<const std::uint8_t*>(d_v_ring_.p) + off, ring_row_bytes);
          st.ring_pos_at(r)[rslot] = pm;
        }
        const std::size_t frow_b = static_cast<std::size_t>(pm) * full_row_b;
        for (int s = 0; s < st.num_full_slots(); ++s) {
          const std::size_t off = static_cast<std::size_t>(s) * full_slot_stride + frow_b;
          d_k_full_.invalidate_host_reads(full_row_b, off);
          d_v_full_.invalidate_host_reads(full_row_b, off);
          std::memcpy(st.k_full_at(s) + frow_b, static_cast<const std::uint8_t*>(d_k_full_.p) + off, full_row_b);
          std::memcpy(st.v_full_at(s) + frow_b, static_cast<const std::uint8_t*>(d_v_full_.p) + off, full_row_b);
        }
      }
      gpu_kv_next_pos_ = pos0 + M;

      if (want_heat) {
        const std::size_t h_bytes = st.thermal_heat.size() * sizeof(std::uint32_t);
        d_thermal_heat_q8_.invalidate_host_reads(h_bytes);
        const auto* q8 = static_cast<const std::uint32_t*>(d_thermal_heat_q8_.p);
        const float decay = (spec_opts && spec_opts->decay_thermal_before) ? PortableState::kThermalDecay : 1.0f;
        for (std::size_t pg = 0; pg < st.thermal_heat.size(); ++pg) {
          st.thermal_heat[pg] = st.thermal_heat[pg] * decay + static_cast<float>(q8[pg]) * (1.0f / 256.0f);
        }
      }
    }
    if (want_taps) {
      d_taps_f32_.invalidate_host_reads(static_cast<std::size_t>(M) * 3u * H * sizeof(float));
      d_x_act_.invalidate_host_reads(static_cast<std::size_t>(M) * H * sizeof(std::uint16_t));
      const auto* tf = static_cast<const float*>(d_taps_f32_.p);
      const auto* xfa = static_cast<const std::uint16_t*>(d_x_act_.p);
      for (int m = 0; m < M; ++m) {
        for (int t = 0; t < 3; ++t) {
          const float* src = tf + (static_cast<std::size_t>(m) * 3u + t) * H;
          std::uint16_t* dst = spec_opts->out_taps_act + (static_cast<std::size_t>(m) * 4u + t) * H;
          for (int c = 0; c < H; ++c) dst[c] = detail::float_to_act(src[c]);
        }
        std::memcpy(spec_opts->out_taps_act + (static_cast<std::size_t>(m) * 4u + 3u) * H,
                    xfa + static_cast<std::size_t>(m) * H, static_cast<std::size_t>(H) * sizeof(std::uint16_t));
      }
    }
    if (want_snap) {
      PortableVerifySnapshot& snap = *spec_opts->snapshot;
      snap.gpu_resident = use_gpu_attn;
      const std::size_t hk_b = snap.hist_k.size() * sizeof(float);
      const std::size_t ha_b = snap.hist_attn.size() * sizeof(float);
      d_hist_k_.invalidate_host_reads(hk_b);
      d_hist_v_.invalidate_host_reads(hk_b);
      d_hist_attn_.invalidate_host_reads(ha_b);
      d_hist_mlp_.invalidate_host_reads(ha_b);
      std::memcpy(snap.hist_k.data(), d_hist_k_.p, hk_b);
      std::memcpy(snap.hist_v.data(), d_hist_v_.p, hk_b);
      std::memcpy(snap.hist_attn.data(), d_hist_attn_.p, ha_b);
      std::memcpy(snap.hist_mlp.data(), d_hist_mlp_.p, ha_b);
    }
    if (timings) timings->unembed_ms += elapsed_ms(t_unemb);

    const auto t_softcap = std::chrono::steady_clock::now();
    if (st.last_logits.size() != static_cast<std::size_t>(V)) st.last_logits.resize(static_cast<std::size_t>(V));
    if (want_all_logits) {
      detail::portable_logit_softcap(static_cast<const float*>(d_y_f32_.p), M, V, spec_opts->out_all_logits,
                                     pfor, pfor_ctx);
      std::memcpy(st.last_logits.data(), spec_opts->out_all_logits + static_cast<std::size_t>(M - 1) * V,
                  static_cast<std::size_t>(V) * sizeof(float));
      st.has_logits = true;
      if (out_last_logits) std::memcpy(out_last_logits, st.last_logits.data(), static_cast<std::size_t>(V) * sizeof(float));
    } else if (do_unembed) {
      detail::portable_logit_softcap(static_cast<const float*>(d_y_f32_.p), 1, V, st.last_logits.data(), pfor, pfor_ctx);
      st.has_logits = true;
      if (out_last_logits) std::memcpy(out_last_logits, st.last_logits.data(), static_cast<std::size_t>(V) * sizeof(float));
    } else {
      st.has_logits = false;
    }
    if (timings) timings->misc_ms += elapsed_ms(t_softcap);

    st.length = pos0 + M;
    if (static_cast<int>(st.history_tokens.size()) > pos0) {
      st.history_tokens.resize(static_cast<std::size_t>(pos0));
    }
    st.history_tokens.insert(st.history_tokens.end(), tokens.begin(), tokens.end());
    return true;
  }

  // Fallback path (prefill M > 8 or CPU/non-GPU-attn backend) mutates host KV directly.
  gpu_kv_owner_ = nullptr;
  gpu_kv_next_pos_ = -1;
  if (want_heat && spec_opts->decay_thermal_before) {
    for (float& hv : st.thermal_heat) hv *= PortableState::kThermalDecay;
  }
  int fb_tap_idx = 0;

  auto fill_blocks = [&](int l, int p, const float** out_arr) -> int {
    if (l < 1) return 0;
    if (l < 7) {
      out_arr[0] = B0.data();
      return 1;
    }
    if (l < 13) {
      out_arr[0] = B0.data();
      out_arr[1] = B1.data();
      return 2;
    }
    if (l < 19) {
      out_arr[0] = B0.data();
      out_arr[1] = B1.data();
      out_arr[2] = B2[l < model::LOOP_END ? p : 2].data();
      return 3;
    }
    out_arr[0] = B0.data();
    out_arr[1] = B1.data();
    out_arr[2] = B2[2].data();
    out_arr[3] = E[2].data();
    return 4;
  };

  for (int v = 0; v < model::NUM_VISITS; ++v) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      if (v > 0) st.reset();
      return false;
    }
    const auto t_misc0 = std::chrono::steady_clock::now();
    const int l = model::VISITS[v].layer;
    const int p = model::VISITS[v].pass;
    const PortableLayerWeights& lw = weights_.layers[l];
    const bool use_msgs = lw.loop && p > 0;
    const bool boundary = (l % model::BLOCK == 0);
    const float* blocks_arr[6];
    const int nblocks = fill_blocks(l, p, blocks_arr);
    const std::span<const float* const> blocks(blocks_arr, static_cast<std::size_t>(nblocks));

    float* hid_ptr = nullptr;
    const float* base = nullptr;
    const float* write = nullptr;
    if (v == 0) {
      hid_ptr = B0.data(), base = B0.data(), write = nullptr;
    } else if (l == model::LOOP_START && p > 0) {
      hid_ptr = B1.data(), base = B1.data(), write = nullptr;
    } else {
      hid_ptr = (l == 6) ? B1.data() : (l == 12) ? B2[p].data() : (l == 18) ? E[2].data() : hid.data();
      base = part.data();
      write = y2.data();
    }

    if (use_msgs) {
      const int i = l - model::LOOP_START;
      const float* src_base = (i == 0) ? part.data() : E[p - 1].data();
      const float* src_write = (i == 0) ? y2.data() : nullptr;
      const float* b2_prev = B2[p - 1].data();
      const float* mq = weights_.message_queries.data() + static_cast<std::size_t>(i) * 4 * H;
      detail::portable_mix(std::span<const float* const>{&b2_prev, 1}, src_base, src_write,
                           i == 0 ? E[p - 1].data() : nullptr, mq, 4, nullptr, M, nullptr, msgs.data());
      if (i == 0) write = nullptr;
    }

    const float* queries = lw.attn_query.empty() ? nullptr : lw.attn_query.data();
    const int nq = lw.attn_query.empty() ? 1 : static_cast<int>(lw.attn_query.size() / H);
    float* partial_out = (hid_ptr != base) ? hid_ptr : nullptr;

    if (use_msgs) {
      detail::portable_mix(blocks, base, write, partial_out, queries, nq, nullptr, M, nullptr, mixf.data());
      detail::portable_message_gates(mixf.data(), !lw.full, msgs.data(), 3, M,
                                     lw.qkv_gate_down.data(), lw.qkv_gate_forget16.data(),
                                     lw.qkv_gate_gain16.data(), lw.attn_norm3.data(), xin.data(),
                                     pfor, pfor_ctx);
    } else {
      detail::portable_mix(blocks, base, write, partial_out, l > 0 ? queries : nullptr,
                           l > 0 ? nq : 1, lw.attn_norm_mix.data(), M, xin.data(), nullptr);
    }
    if (want_taps && fb_tap_idx < 3 && v == kTapVisits[fb_tap_idx]) {
      for (int m = 0; m < M; ++m) {
        const float* src = hid_ptr + static_cast<std::size_t>(m) * H;
        std::uint16_t* dst = spec_opts->out_taps_act + (static_cast<std::size_t>(m) * 4u + fb_tap_idx) * H;
        for (int c = 0; c < H; ++c) dst[c] = detail::float_to_act(src[c]);
      }
      ++fb_tap_idx;
    }
    if (timings) timings->misc_ms += elapsed_ms(t_misc0);

    const auto t_dense0 = std::chrono::steady_clock::now();
    const int R = model::proj_rows(lw.full);
    const bool single = !lw.full && !use_msgs;
    const float* proj_ptr = proj_full.data();
    if (single && (lw.wproj_all.is_fp8 || lw.wproj_all.is_q4)) {
      const std::size_t x_bytes = static_cast<std::size_t>(M) * lw.wproj_all.cols * sizeof(std::uint16_t);
      const std::size_t y_bytes = static_cast<std::size_t>(M) * lw.wproj_all.rows * sizeof(float);
      if (d_x_act_.bytes < x_bytes) d_x_act_ = DeviceBuffer(x_bytes);
      if (d_y_f32_.bytes < y_bytes) d_y_f32_ = DeviceBuffer(y_bytes);
      std::memcpy(d_x_act_.p, xin.data(), x_bytes);
      d_x_act_.flush_host_writes(x_bytes);

      if (lw.wproj_all.is_q4) {
        ops::Q4RowGemvDesc desc;
        desc.M = M;
        desc.rows = lw.wproj_all.rows;
        desc.cols = lw.wproj_all.cols;
        desc.x_stride = lw.wproj_all.cols;
        desc.k_stride = lw.wproj_all.cols;
        desc.y_stride = lw.wproj_all.rows;
        desc.input_dtype = kActDType;
        desc.output_dtype = DType::FP32;
        desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
        ops::Q4RowGemvArgs args{d_x_act_.p, lw.wproj_all.q4_nibbles.p,
                                static_cast<const std::uint16_t*>(lw.wproj_all.q4_scales.p), d_y_f32_.p};
        ops::run_q4_row_gemv(desc, args, stream_.handle());
      } else {
        ops::Fp8RowGemvDesc desc;
        desc.M = M;
        desc.rows = lw.wproj_all.rows;
        desc.cols = lw.wproj_all.cols;
        desc.x_stride = lw.wproj_all.cols;
        desc.k_stride = lw.wproj_all.cols;
        desc.y_stride = lw.wproj_all.rows;
        desc.input_dtype = kActDType;
        desc.output_dtype = DType::FP32;
        desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
        ops::Fp8RowGemvArgs args{d_x_act_.p, lw.wproj_all.fp8_weights.p,
                                 static_cast<const float*>(lw.wproj_all.fp8_scales.p), d_y_f32_.p};
        ops::run_fp8_row_gemv(desc, args, stream_.handle());
      }
      stream_.synchronize();
      d_y_f32_.invalidate_host_reads(y_bytes);
      proj_ptr = static_cast<const float*>(d_y_f32_.p);
    } else if (single) {
      run_dense_gemv(lw.wproj_all, xin.data(), M, proj_full.data(), R);
    } else {
      struct ProjSeg {
        const PortableDenseMatrix* mat = nullptr;
        int xin_idx = 0;
        int row_begin = 0;
      };
      ProjSeg segs[5];
      int nsegs = 0;
      if (lw.wproj_qgrs.rows > 0) segs[nsegs++] = {&lw.wproj_qgrs, 0, 0};
      if (lw.wproj_k.rows > 0) segs[nsegs++] = {&lw.wproj_k, 1, model::SEG_BEGIN[model::SEG_K]};
      if (lw.wproj_v.rows > 0) segs[nsegs++] = {&lw.wproj_v, 2, model::SEG_BEGIN[model::SEG_V]};
      if (lw.full) {
        if (lw.wproj_kdyn.rows > 0) segs[nsegs++] = {&lw.wproj_kdyn, 1, model::SEG_BEGIN[model::SEG_K_DYN]};
        if (lw.wproj_vdyn.rows > 0) segs[nsegs++] = {&lw.wproj_vdyn, 2, model::SEG_BEGIN[model::SEG_V_DYN]};
      }

      bool all_gpu_dense = (nsegs > 0);
      for (int s = 0; s < nsegs; ++s) {
        if ((!segs[s].mat->is_fp8 && !segs[s].mat->is_q4) || segs[s].mat->cols != H) {
          all_gpu_dense = false;
          break;
        }
      }

      if (all_gpu_dense) {
        const std::size_t slab_elems = static_cast<std::size_t>(M) * H;
        const std::size_t x_all_bytes = 3u * slab_elems * sizeof(std::uint16_t);
        const std::size_t y_all_bytes = static_cast<std::size_t>(M) * R * sizeof(float);
        if (d_x_act_.bytes < x_all_bytes) d_x_act_ = DeviceBuffer(x_all_bytes);
        if (d_y_f32_.bytes < y_all_bytes) d_y_f32_ = DeviceBuffer(y_all_bytes);
        std::memcpy(d_x_act_.p, xin.data(), x_all_bytes);
        d_x_act_.flush_host_writes(x_all_bytes);

        // Write each segment directly into its final [M, R] row_begin offset so zero repacking is needed!
        for (int s = 0; s < nsegs; ++s) {
          const PortableDenseMatrix& sm = *segs[s].mat;
          const void* x_ptr =
              static_cast<const std::uint16_t*>(d_x_act_.p) + static_cast<std::size_t>(segs[s].xin_idx) * slab_elems;
          if (sm.is_q4) {
            ops::Q4RowGemvDesc desc;
            desc.M = M;
            desc.rows = sm.rows;
            desc.cols = sm.cols;
            desc.x_stride = sm.cols;
            desc.k_stride = sm.cols;
            desc.y_stride = R;
            desc.y_row_off = segs[s].row_begin;
            desc.input_dtype = kActDType;
            desc.output_dtype = DType::FP32;
            desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
            desc.concurrent_in_batch = (s > 0);
            ops::Q4RowGemvArgs args{
                x_ptr,
                sm.q4_nibbles.p,
                static_cast<const std::uint16_t*>(sm.q4_scales.p),
                d_y_f32_.p};
            ops::run_q4_row_gemv(desc, args, stream_.handle());
          } else {
            ops::Fp8RowGemvDesc desc;
            desc.M = M;
            desc.rows = sm.rows;
            desc.cols = sm.cols;
            desc.x_stride = sm.cols;
            desc.k_stride = sm.cols;
            desc.y_stride = R;
            desc.y_row_off = segs[s].row_begin;
            desc.input_dtype = kActDType;
            desc.output_dtype = DType::FP32;
            desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
            desc.concurrent_in_batch = (s > 0);
            ops::Fp8RowGemvArgs args{
                x_ptr,
                sm.fp8_weights.p,
                static_cast<const float*>(sm.fp8_scales.p),
                d_y_f32_.p};
            ops::run_fp8_row_gemv(desc, args, stream_.handle());
          }
        }
        stream_.synchronize();
        d_y_f32_.invalidate_host_reads(y_all_bytes);
        proj_ptr = static_cast<const float*>(d_y_f32_.p);
      } else {
        const std::size_t slab = static_cast<std::size_t>(M) * H;
        for (int s = 0; s < nsegs; ++s) {
          const PortableDenseMatrix& seg_mat = *segs[s].mat;
          std::vector<float> seg_out(static_cast<std::size_t>(M) * seg_mat.rows);
          run_dense_gemv(seg_mat, xin.data() + static_cast<std::size_t>(segs[s].xin_idx) * slab, M, seg_out.data(),
                         seg_mat.rows);
          for (int m = 0; m < M; ++m) {
            std::memcpy(proj_full.data() + static_cast<std::size_t>(m) * R + segs[s].row_begin,
                        seg_out.data() + static_cast<std::size_t>(m) * seg_mat.rows,
                        static_cast<std::size_t>(seg_mat.rows) * sizeof(float));
          }
        }
      }
    }
    if (timings) timings->dense_ms += elapsed_ms(t_dense0);

    if (want_snap) {
      PortableVerifySnapshot& snap = *spec_opts->snapshot;
      for (int m = 0; m < M; ++m) {
        const float* pm = proj_ptr + static_cast<std::size_t>(m) * R;
        std::memcpy(snap.hist_k.data() + (static_cast<std::size_t>(v) * M + m) * model::KV_DIM,
                    pm + model::SEG_BEGIN[model::SEG_K], static_cast<std::size_t>(model::KV_DIM) * sizeof(float));
        std::memcpy(snap.hist_v.data() + (static_cast<std::size_t>(v) * M + m) * model::KV_DIM,
                    pm + model::SEG_BEGIN[model::SEG_V], static_cast<std::size_t>(model::KV_DIM) * sizeof(float));
      }
    }

    const auto t_attn0 = std::chrono::steady_clock::now();
    const int heat_qmin = (want_heat && spec_opts->track_thermal_all_tokens) ? st.thermal_min_qpos : pos0;
    const int heat_qmax = (want_heat && spec_opts->track_thermal_all_tokens) ? -1 : pos0;
    detail::portable_attn_step(lw, v, st, proj_ptr, R, M, pos0, attn_out.data(), cfg_.num_threads, pfor, pfor_ctx,
                               want_heat ? st.thermal_heat.data() : nullptr,
                               want_heat ? st.thermal_max_pages() : 0, heat_qmin, heat_qmax);
    if (timings) timings->attn_ms += elapsed_ms(t_attn0);

    const auto t_wo0 = std::chrono::steady_clock::now();
    const float* wo_out_ptr = attn_proj_f32.data();
    if (lw.wo.is_fp8 || lw.wo.is_q4) {
      const std::size_t x_bytes = static_cast<std::size_t>(M) * lw.wo.cols * sizeof(std::uint16_t);
      const std::size_t y_bytes = static_cast<std::size_t>(M) * lw.wo.rows * sizeof(float);
      if (d_x_act_.bytes < x_bytes) d_x_act_ = DeviceBuffer(x_bytes);
      if (d_y_f32_.bytes < y_bytes) d_y_f32_ = DeviceBuffer(y_bytes);
      std::memcpy(d_x_act_.p, attn_out.data(), x_bytes);
      d_x_act_.flush_host_writes(x_bytes);

      if (lw.wo.is_q4) {
        ops::Q4RowGemvDesc desc;
        desc.M = M;
        desc.rows = lw.wo.rows;
        desc.cols = lw.wo.cols;
        desc.x_stride = lw.wo.cols;
        desc.k_stride = lw.wo.cols;
        desc.y_stride = lw.wo.rows;
        desc.input_dtype = kActDType;
        desc.output_dtype = DType::FP32;
        desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
        ops::Q4RowGemvArgs args{d_x_act_.p, lw.wo.q4_nibbles.p,
                                static_cast<const std::uint16_t*>(lw.wo.q4_scales.p), d_y_f32_.p};
        ops::run_q4_row_gemv(desc, args, stream_.handle());
      } else {
        ops::Fp8RowGemvDesc desc;
        desc.M = M;
        desc.rows = lw.wo.rows;
        desc.cols = lw.wo.cols;
        desc.x_stride = lw.wo.cols;
        desc.k_stride = lw.wo.cols;
        desc.y_stride = lw.wo.rows;
        desc.input_dtype = kActDType;
        desc.output_dtype = DType::FP32;
        desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
        ops::Fp8RowGemvArgs args{d_x_act_.p, lw.wo.fp8_weights.p,
                                 static_cast<const float*>(lw.wo.fp8_scales.p), d_y_f32_.p};
        ops::run_fp8_row_gemv(desc, args, stream_.handle());
      }
      stream_.synchronize();
      d_y_f32_.invalidate_host_reads(y_bytes);
      wo_out_ptr = static_cast<const float*>(d_y_f32_.p);
    } else {
      run_dense_gemv(lw.wo, attn_out.data(), M, attn_proj_f32.data(), H);
    }
    if (timings) timings->dense_ms += elapsed_ms(t_wo0);

    if (want_snap) {
      PortableVerifySnapshot& snap = *spec_opts->snapshot;
      std::memcpy(snap.hist_attn.data() + static_cast<std::size_t>(v) * M * H, wo_out_ptr,
                  static_cast<std::size_t>(M) * H * sizeof(float));
    }

    const auto t_misc1 = std::chrono::steady_clock::now();
    detail::portable_static_conv(wo_out_ptr, H, M, lw.attn_conv.data(), st.conv_attn_at(v), y.data());

    int n_mlp_blocks = nblocks;
    if (boundary) blocks_arr[n_mlp_blocks++] = hid_ptr;
    const std::span<const float* const> mlp_blocks(blocks_arr, static_cast<std::size_t>(n_mlp_blocks));
    const float* mbase = boundary ? nullptr : hid_ptr;
    if (use_msgs) {
      detail::portable_mix(mlp_blocks, mbase, y.data(), part.data(), lw.mlp_query.data(), 1, nullptr, M, nullptr, mixm.data());
      detail::portable_message_gates(mixm.data(), false, msgs.data() + static_cast<std::size_t>(3) * M * H, 1, M,
                                     lw.mlp_gate_down.data(), lw.mlp_gate_forget16.data(),
                                     lw.mlp_gate_gain16.data(), lw.mlp_norm1.data(), xm.data(),
                                     pfor, pfor_ctx);
    } else {
      detail::portable_mix(mlp_blocks, mbase, y.data(), part.data(), lw.mlp_query.data(), 1, lw.mlp_norm1.data(), M, xm.data(), nullptr);
    }

    detail::portable_router(xm.data(), M, weights_.num_experts, lw.router_act.data(), lw.router_bias.data(), idx.data(), wts.data(),
                            pfor, pfor_ctx);
    if (timings) timings->misc_ms += elapsed_ms(t_misc1);

    float* hist_mlp_v = want_snap ? (spec_opts->snapshot->hist_mlp.data() + static_cast<std::size_t>(v) * M * H) : nullptr;
    run_layer_moe(l, v, M, xm.data(), idx.data(), wts.data(), st, y2.data(), timings, hist_mlp_v);
  }

  // Final read & head over [0..M-1] (verify) or last token row [M - 1]
  {
    const auto t_fmix = std::chrono::steady_clock::now();
    const std::array<const float*, 4> fblocks = {B0.data(), B1.data(), B2[2].data(), E[2].data()};
    detail::portable_mix(fblocks, part.data(), y2.data(), nullptr, weights_.final_query.data(), 1,
                         weights_.final_norm.data(), M, xf.data(), nullptr);
    if (want_taps) {
      for (int m = 0; m < M; ++m) {
        std::memcpy(spec_opts->out_taps_act + (static_cast<std::size_t>(m) * 4u + 3u) * H,
                    xf.data() + static_cast<std::size_t>(m) * H, static_cast<std::size_t>(H) * sizeof(std::uint16_t));
      }
    }
    if (timings) timings->misc_ms += elapsed_ms(t_fmix);

    const auto t_unemb = std::chrono::steady_clock::now();
    const int V = weights_.unpadded_vocab_size;
    const int unemb_m = want_all_logits ? M : 1;
    const std::uint16_t* xf_in = want_all_logits ? xf.data() : (xf.data() + static_cast<std::size_t>(M - 1) * H);
    if (scratch_.raw_logits.size() < static_cast<std::size_t>(unemb_m) * V) {
      scratch_.raw_logits.resize(static_cast<std::size_t>(unemb_m) * V);
    }
    const float* raw_logits_ptr = scratch_.raw_logits.data();
    bool all_slabs_gpu_dense = !weights_.unembed_slabs.empty();
    int total_slab_rows = 0;
    for (const auto& slab : weights_.unembed_slabs) {
      if ((!slab.is_fp8 && !slab.is_q4) || slab.cols != H) {
        all_slabs_gpu_dense = false;
        break;
      }
      total_slab_rows += slab.rows;
    }
    if (all_slabs_gpu_dense && total_slab_rows == V) {
      const std::size_t x_bytes = static_cast<std::size_t>(unemb_m) * H * sizeof(std::uint16_t);
      const std::size_t y_bytes = static_cast<std::size_t>(unemb_m) * V * sizeof(float);
      if (d_x_act_.bytes < x_bytes) d_x_act_ = DeviceBuffer(x_bytes);
      if (d_y_f32_.bytes < y_bytes) d_y_f32_ = DeviceBuffer(y_bytes);
      std::memcpy(d_x_act_.p, xf_in, x_bytes);
      d_x_act_.flush_host_writes(x_bytes);

      int r_off = 0;
      for (std::size_t si = 0; si < weights_.unembed_slabs.size(); ++si) {
        const auto& slab = weights_.unembed_slabs[si];
        if (slab.is_q4) {
          ops::Q4RowGemvDesc desc;
          desc.M = unemb_m;
          desc.rows = slab.rows;
          desc.cols = slab.cols;
          desc.x_stride = slab.cols;
          desc.k_stride = slab.cols;
          desc.y_stride = V;
          desc.y_row_off = r_off;
          desc.input_dtype = kActDType;
          desc.output_dtype = DType::FP32;
          desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
          desc.concurrent_in_batch = (si > 0u);
          ops::Q4RowGemvArgs args{
              d_x_act_.p,
              slab.q4_nibbles.p,
              static_cast<const std::uint16_t*>(slab.q4_scales.p),
              d_y_f32_.p};
          ops::run_q4_row_gemv(desc, args, stream_.handle());
        } else {
          ops::Fp8RowGemvDesc desc;
          desc.M = unemb_m;
          desc.rows = slab.rows;
          desc.cols = slab.cols;
          desc.x_stride = slab.cols;
          desc.k_stride = slab.cols;
          desc.y_stride = V;
          desc.y_row_off = r_off;
          desc.input_dtype = kActDType;
          desc.output_dtype = DType::FP32;
          desc.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
          desc.concurrent_in_batch = (si > 0u);
          ops::Fp8RowGemvArgs args{
              d_x_act_.p,
              slab.fp8_weights.p,
              static_cast<const float*>(slab.fp8_scales.p),
              d_y_f32_.p};
          ops::run_fp8_row_gemv(desc, args, stream_.handle());
        }
        r_off += slab.rows;
      }
      stream_.synchronize();
      d_y_f32_.invalidate_host_reads(y_bytes);
      raw_logits_ptr = static_cast<const float*>(d_y_f32_.p);
    } else {
      int r_off = 0;
      for (const auto& slab : weights_.unembed_slabs) {
        run_dense_gemv(slab, xf_in, unemb_m, scratch_.raw_logits.data() + r_off, V);
        r_off += slab.rows;
      }
    }
    if (timings) timings->unembed_ms += elapsed_ms(t_unemb);

    const auto t_softcap = std::chrono::steady_clock::now();
    if (st.last_logits.size() != static_cast<std::size_t>(V)) st.last_logits.resize(static_cast<std::size_t>(V));
    if (want_all_logits) {
      detail::portable_logit_softcap(raw_logits_ptr, M, V, spec_opts->out_all_logits, pfor, pfor_ctx);
      std::memcpy(st.last_logits.data(), spec_opts->out_all_logits + static_cast<std::size_t>(M - 1) * V,
                  static_cast<std::size_t>(V) * sizeof(float));
    } else {
      detail::portable_logit_softcap(raw_logits_ptr, 1, V, st.last_logits.data(), pfor, pfor_ctx);
    }
    st.has_logits = true;
    if (out_last_logits) std::memcpy(out_last_logits, st.last_logits.data(), static_cast<std::size_t>(V) * sizeof(float));
    if (timings) timings->misc_ms += elapsed_ms(t_softcap);
  }

  st.length = pos0 + M;
  if (static_cast<int>(st.history_tokens.size()) > pos0) {
    st.history_tokens.resize(static_cast<std::size_t>(pos0));
  }
  st.history_tokens.insert(st.history_tokens.end(), tokens.begin(), tokens.end());
  return true;
}

PortableProducerIdentity PortableEngine::producer_identity(const PortableState& st) const noexcept {
  PortableProducerIdentity id;
  id.valid = true;
  id.config_sha256 = weights_.config_sha256;
  id.package_sha256 = weights_.package_sha256;
  id.act_dtype = kActIsFP16 ? 1u : 0u;
  id.dense_fp8 = weights_.dense_fp8;
  id.kv_format = st.kv_format;
  id.prefill_chunk = std::max(1, cfg_.prefill_chunk);
  id.kv_last_full = st.kv_last_full;
  id.backend_name = backend_name_;
  id.producer_sha256 = compute_portable_producer_sha256(id);
  return id;
}

void PortableEngine::save_kv_checkpoint(const PortableState& st,
                                        std::span<const std::int32_t> prompt_prefix,
                                        const fs::path& out_path) const {
  save_portable_kv_checkpoint(st, prompt_prefix, out_path, producer_identity(st));
}

PortableKvLoadResult PortableEngine::try_load_kv_checkpoint(PortableState& st,
                                                              std::span<const std::int32_t> full_prompt,
                                                              const fs::path& path) const {
  gpu_kv_owner_ = nullptr;
  gpu_kv_next_pos_ = -1;
  try {
    return load_portable_kv_checkpoint_checked(st, full_prompt, path, producer_identity(st));
  } catch (const std::exception& e) {
    st.reset();
    return PortableKvLoadResult{false, 0, e.what(), {}};
  }
}

int PortableEngine::load_kv_checkpoint(PortableState& st,
                                       std::span<const std::int32_t> full_prompt,
                                       const fs::path& path) const {
  gpu_kv_owner_ = nullptr;
  gpu_kv_next_pos_ = -1;
  return load_portable_kv_checkpoint(st, full_prompt, path, producer_identity(st));
}

bool PortableEngine::prefill(PortableState& st,
                             std::span<const std::int32_t> tokens,
                             int pos0,
                             float* out_last_logits,
                             const std::atomic<bool>* cancel_flag) {
  const int T = static_cast<int>(tokens.size());
  if (T < 1) throw std::invalid_argument("portable::prefill: empty tokens");
  if (pos0 != st.length) throw std::invalid_argument("portable::prefill: pos0 must equal st.length");
  const int chunk_sz = std::max(1, cfg_.prefill_chunk);
  for (int off = 0; off < T; off += chunk_sz) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      return false;
    }
    const int n = std::min(chunk_sz, T - off);
    const bool is_last = (off + n == T);
    if (!run_tokens(st, tokens.subspan(off, n), pos0 + off, is_last ? out_last_logits : nullptr, cancel_flag)) {
      return false;
    }
  }
  return true;
}

bool PortableEngine::prefill_with_taps(PortableState& st,
                                       std::span<const std::int32_t> tokens,
                                       int pos0,
                                       float* out_last_logits,
                                       std::vector<std::uint16_t>* out_taps_act,
                                       bool track_thermal_heat,
                                       const std::atomic<bool>* cancel_flag) {
  const int T = static_cast<int>(tokens.size());
  if (T < 1) throw std::invalid_argument("portable::prefill_with_taps: empty tokens");
  if (pos0 != st.length) throw std::invalid_argument("portable::prefill_with_taps: pos0 must equal st.length");
  if (out_taps_act) out_taps_act->resize(static_cast<std::size_t>(T) * 4u * H);
  if (track_thermal_heat) {
    st.thermal_min_qpos = std::max(0, pos0 + T - 256);
  }
  const int chunk_sz = std::max(1, cfg_.prefill_chunk);
  for (int off = 0; off < T; off += chunk_sz) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      return false;
    }
    const int n = std::min(chunk_sz, T - off);
    const bool is_last = (off + n == T);
    SpecRunOptions opts;
    opts.out_taps_act = out_taps_act ? (out_taps_act->data() + static_cast<std::size_t>(off) * 4u * H) : nullptr;
    opts.track_thermal_heat = track_thermal_heat;
    opts.track_thermal_all_tokens = true;
    opts.decay_thermal_before = false;
    if (!run_tokens(st, tokens.subspan(off, n), pos0 + off, is_last ? out_last_logits : nullptr, cancel_flag, nullptr,
                    &opts)) {
      return false;
    }
  }
  return true;
}

bool PortableEngine::verify_block(PortableState& st,
                                  std::span<const std::int32_t> tokens,
                                  int pos0,
                                  float* out_all_logits,
                                  std::uint16_t* out_taps_act,
                                  PortableVerifySnapshot& snap,
                                  bool track_thermal_heat,
                                  PortableStageTimings* timings) {
  if (tokens.empty() || tokens.size() > 8u) {
    throw std::invalid_argument("portable::verify_block: tokens size must be in [1, 8]");
  }
  if (st.kv_last_full && tokens.size() > 1u) {
    throw std::invalid_argument(
        "portable::verify_block: speculative M>1 verification requires kv_last_full=false "
        "(distinct per-pass full KV slots for strict M=1 bit-exact parity)");
  }
  if (pos0 != st.length) throw std::invalid_argument("portable::verify_block: pos0 must equal st.length");
  SpecRunOptions opts;
  opts.out_all_logits = out_all_logits;
  opts.out_taps_act = out_taps_act;
  opts.snapshot = &snap;
  opts.track_thermal_heat = track_thermal_heat;
  opts.track_thermal_all_tokens = false;
  opts.decay_thermal_before = track_thermal_heat;
  return run_tokens(st, tokens, pos0, nullptr, nullptr, timings, &opts);
}

void PortableEngine::rollback_verify(PortableState& st,
                                     const PortableVerifySnapshot& snap,
                                     int n_keep,
                                     const float* accepted_last_logits) {
  if (n_keep < 1 || n_keep > snap.M) {
    throw std::invalid_argument("portable::rollback_verify: n_keep out of [1, M]");
  }
  if (st.length != snap.pos0 + snap.M) {
    throw std::invalid_argument("portable::rollback_verify: state length does not match snapshot");
  }
  if (n_keep == snap.M) {
    if (accepted_last_logits != nullptr) {
      const int V = weights_.unpadded_vocab_size;
      if (st.last_logits.size() != static_cast<std::size_t>(V)) st.last_logits.resize(static_cast<std::size_t>(V));
      std::memcpy(st.last_logits.data(), accepted_last_logits, static_cast<std::size_t>(V) * sizeof(float));
      st.has_logits = true;
    }
    return;
  }

  const int M = snap.M;
  const int pos0 = snap.pos0;

  // 1. Restore overwritten sliding ring slots for rejected positions [n_keep .. M - 1].
  const std::size_t ring_row_bytes = static_cast<std::size_t>(model::KV_DIM) * sizeof(std::uint16_t);
  const std::size_t ring_stride = static_cast<std::size_t>(model::WINDOW) * ring_row_bytes;
  const bool update_gpu = (snap.gpu_resident && gpu_kv_owner_ == &st);
  for (int r = 0; r < model::NUM_SLIDING_VISITS; ++r) {
    std::uint16_t* rk = st.k_ring_at(r);
    std::uint16_t* rv = st.v_ring_at(r);
    std::int64_t* rp = st.ring_pos_at(r);
    for (int m = n_keep; m < M; ++m) {
      const int slot = (pos0 + m) % model::WINDOW;
      const std::size_t src_off = (static_cast<std::size_t>(r) * M + m) * model::KV_DIM;
      std::memcpy(rk + static_cast<std::size_t>(slot) * model::KV_DIM, snap.orig_ring_k.data() + src_off,
                  ring_row_bytes);
      std::memcpy(rv + static_cast<std::size_t>(slot) * model::KV_DIM, snap.orig_ring_v.data() + src_off,
                  ring_row_bytes);
      const std::int64_t old_p = snap.orig_ring_pos[static_cast<std::size_t>(r) * M + m];
      rp[slot] = old_p;
      if (update_gpu) {
        const std::size_t gpu_off = static_cast<std::size_t>(r) * ring_stride + static_cast<std::size_t>(slot) * ring_row_bytes;
        std::memcpy(static_cast<std::uint8_t*>(d_k_ring_.p) + gpu_off, snap.orig_ring_k.data() + src_off, ring_row_bytes);
        d_k_ring_.flush_host_writes(ring_row_bytes, gpu_off);
        std::memcpy(static_cast<std::uint8_t*>(d_v_ring_.p) + gpu_off, snap.orig_ring_v.data() + src_off, ring_row_bytes);
        d_v_ring_.flush_host_writes(ring_row_bytes, gpu_off);
        const std::size_t rp_idx = static_cast<std::size_t>(r) * model::WINDOW + static_cast<std::size_t>(slot);
        static_cast<std::int32_t*>(d_ring_pos_.p)[rp_idx] = static_cast<std::int32_t>(old_p);
        d_ring_pos_.flush_host_writes(sizeof(std::int32_t), rp_idx * sizeof(std::int32_t));
      }
    }
  }

  // 2. Reconstruct exact 3-slot short-conv states after token n_keep - 1 from [orig[0..2], hist[0..n_keep-1]].
  auto rewind_conv = [&](std::vector<float>& dst_vec, const std::vector<float>& orig_vec,
                         const std::vector<float>& hist_vec, int width) {
    for (int v = 0; v < model::NUM_VISITS; ++v) {
      float* dst = dst_vec.data() + static_cast<std::size_t>(v) * 3u * width;
      const float* orig = orig_vec.data() + static_cast<std::size_t>(v) * 3u * width;
      const float* hist = hist_vec.data() + static_cast<std::size_t>(v) * M * width;
      for (int j = 0; j < 3; ++j) {
        const int idx = n_keep + j;
        const float* src = (idx < 3) ? (orig + static_cast<std::size_t>(idx) * width)
                                     : (hist + static_cast<std::size_t>(idx - 3) * width);
        std::memcpy(dst + static_cast<std::size_t>(j) * width, src, static_cast<std::size_t>(width) * sizeof(float));
      }
    }
  };
  rewind_conv(st.conv_k, snap.orig_conv_k, snap.hist_k, model::KV_DIM);
  rewind_conv(st.conv_v, snap.orig_conv_v, snap.hist_v, model::KV_DIM);
  rewind_conv(st.conv_attn, snap.orig_conv_attn, snap.hist_attn, H);
  rewind_conv(st.conv_mlp, snap.orig_conv_mlp, snap.hist_mlp, H);

  if (update_gpu) {
    const std::size_t conv_kv_bytes = st.conv_k.size() * sizeof(float);
    const std::size_t conv_all_bytes = st.conv_attn.size() * sizeof(float);
    std::memcpy(d_conv_k_.p, st.conv_k.data(), conv_kv_bytes);
    d_conv_k_.flush_host_writes(conv_kv_bytes);
    std::memcpy(d_conv_v_.p, st.conv_v.data(), conv_kv_bytes);
    d_conv_v_.flush_host_writes(conv_kv_bytes);
    std::memcpy(d_conv_attn_.p, st.conv_attn.data(), conv_all_bytes);
    d_conv_attn_.flush_host_writes(conv_all_bytes);
    std::memcpy(d_conv_mlp_.p, st.conv_mlp.data(), conv_all_bytes);
    d_conv_mlp_.flush_host_writes(conv_all_bytes);
    gpu_kv_next_pos_ = pos0 + n_keep;
  }

  st.length = pos0 + n_keep;
  st.history_tokens.resize(static_cast<std::size_t>(pos0 + n_keep));
  const int V = weights_.unpadded_vocab_size;
  if (accepted_last_logits != nullptr) {
    if (st.last_logits.size() != static_cast<std::size_t>(V)) st.last_logits.resize(static_cast<std::size_t>(V));
    std::memcpy(st.last_logits.data(), accepted_last_logits, static_cast<std::size_t>(V) * sizeof(float));
    st.has_logits = true;
  } else {
    std::fill(st.last_logits.begin(), st.last_logits.end(), 0.0f);
    st.has_logits = false;
  }
}

void PortableEngine::decode_step(PortableState& st, std::int32_t token, int pos, float* out_logits,
                                 PortableStageTimings* timings) {
  const std::int32_t tok = token;
  (void)run_tokens(st, std::span<const std::int32_t>{&tok, 1}, pos, out_logits, nullptr, timings);
}

std::int32_t PortableEngine::sample_token(const float* logits,
                                          int vocab_size,
                                          const PortableSampling& params,
                                          std::uint64_t& rng_counter) const {
  return detail::portable_sample(logits, vocab_size, params, rng_counter);
}

PortableGenerateStats PortableEngine::generate_chat(
    PortableState& st,
    const nlohmann::ordered_json& messages,
    const std::string& thinking_effort,
    int max_new_tokens,
    const PortableSampling& sampling,
    const std::function<bool(const text::Delta&, double live_tok_s)>& on_delta,
    const std::atomic<bool>* cancel_flag,
    const fs::path& kv_ckpt_path,
    const nlohmann::ordered_json* tools) {
  if (!chat_) throw std::runtime_error("portable::generate_chat requires ChatFormat");
  if (max_new_tokens < 1) throw std::invalid_argument("portable::generate_chat: max_new_tokens must be >= 1");

  const bool has_tools = (tools != nullptr && tools->is_array() && !tools->empty());
  text::ChatOptions opts;
  const bool want_thinking = (thinking_effort != "none" && thinking_effort != "off");
  // Match serve/openai.cpp: only force no_thinking_prefill + ban(<|content_thinking|>) when no tools
  // are declared. With tools declared and Thinking=Off, Thinking effort level: 0 governs brevity while
  // keeping <|message_model|> header transitions legal for both <|content_invoke_tool_json|> and <|content_text|>.
  const bool force_no_thinking_lock = !want_thinking && !has_tools;
  opts.enable_thinking = !force_no_thinking_lock;
  opts.reasoning_effort = want_thinking ? nlohmann::ordered_json(thinking_effort) : nlohmann::ordered_json("none");

  const text::RenderedPrompt rendered =
      chat_->render(messages, has_tools ? *tools : nlohmann::ordered_json(nullptr), opts);
  const std::vector<std::int32_t>& prompt_ids = rendered.ids;
  if (prompt_ids.empty()) throw std::runtime_error("portable::generate_chat: rendered prompt is empty");
  if (static_cast<int>(prompt_ids.size()) >= st.max_ctx) {
    throw std::runtime_error("portable::generate_chat: prompt exceeds max_ctx");
  }

  PortableGenerateStats stats;
  stats.prompt_tokens = static_cast<int>(prompt_ids.size());
  stats.kv_last_full = st.kv_last_full;
  stats.kv_format = st.kv_format;
  stats.backend_name = backend_name_;
  stats.device_name = device_name_;

  // Try verified disk KV resume when current state is empty and checkpoint exists
  if (st.length == 0 && !kv_ckpt_path.empty() && fs::is_regular_file(kv_ckpt_path)) {
    const PortableKvLoadResult load_res = try_load_kv_checkpoint(st, prompt_ids, kv_ckpt_path);
    if (load_res.loaded) {
      stats.reused_kv_tokens = load_res.pos;
      stats.kv_resume_status = "resumed";
    } else {
      st.reset();
      stats.reused_kv_tokens = 0;
      stats.kv_resume_status = "cold_restart";
      stats.kv_resume_reason = load_res.reject_reason;
    }
  } else if (st.length > 0) {
    // Check in-memory conversation prefix match
    const int n_match = [&]() {
      const int lim = std::min<int>(st.length, static_cast<int>(prompt_ids.size()));
      if (static_cast<int>(st.history_tokens.size()) < lim) return 0;
      for (int i = 0; i < lim; ++i) {
        if (st.history_tokens[i] != prompt_ids[i]) return 0;
      }
      return lim;
    }();
    if (n_match == st.length && n_match < static_cast<int>(prompt_ids.size())) {
      stats.reused_kv_tokens = n_match;
      stats.kv_resume_status = "resumed";
    } else if (n_match == st.length && n_match == static_cast<int>(prompt_ids.size()) && st.has_logits) {
      stats.reused_kv_tokens = n_match;
      stats.kv_resume_status = "resumed";
    } else {
      st.reset();
      stats.reused_kv_tokens = 0;
      stats.kv_resume_status = "cold_restart";
      stats.kv_resume_reason = "in-memory conversation prefix diverged";
    }
  }

  StageTimings prefill_timings;
  StageTimings decode_timings;
  auto apply_stage_timings = [&]() {
    stats.stage_embed_ms = prefill_timings.embed_ms + decode_timings.embed_ms;
    stats.stage_dense_ms = prefill_timings.dense_ms + decode_timings.dense_ms;
    stats.stage_attn_ms = prefill_timings.attn_ms + decode_timings.attn_ms;
    stats.stage_moe_fetch_ms = prefill_timings.moe_fetch_ms + decode_timings.moe_fetch_ms;
    stats.stage_moe_upload_ms = prefill_timings.moe_upload_ms + decode_timings.moe_upload_ms;
    stats.stage_moe_gpu_ms = prefill_timings.moe_gpu_ms + decode_timings.moe_gpu_ms;
    stats.stage_unembed_ms = prefill_timings.unembed_ms + decode_timings.unembed_ms;
    stats.stage_misc_ms = prefill_timings.misc_ms + decode_timings.misc_ms;
    stats.decode_stage_embed_ms = decode_timings.embed_ms;
    stats.decode_stage_dense_ms = decode_timings.dense_ms;
    stats.decode_stage_attn_ms = decode_timings.attn_ms;
    stats.decode_stage_moe_fetch_ms = decode_timings.moe_fetch_ms;
    stats.decode_stage_moe_upload_ms = decode_timings.moe_upload_ms;
    stats.decode_stage_moe_gpu_ms = decode_timings.moe_gpu_ms;
    stats.decode_stage_unembed_ms = decode_timings.unembed_ms;
    stats.decode_stage_misc_ms = decode_timings.misc_ms;
  };

  std::vector<float> logits(static_cast<std::size_t>(weights_.unpadded_vocab_size));
  bool canceled = (cancel_flag && cancel_flag->load(std::memory_order_relaxed));
  const auto t_prefill_start = std::chrono::steady_clock::now();
  if (!canceled) {
    if (st.length < static_cast<int>(prompt_ids.size())) {
      const int pos0 = st.length;
      const int T = static_cast<int>(prompt_ids.size()) - pos0;
      const int chunk_sz = std::max(1, cfg_.prefill_chunk);
      for (int off = 0; off < T; off += chunk_sz) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
          canceled = true;
          break;
        }
        const int n = std::min(chunk_sz, T - off);
        const bool is_last = (off + n == T);
        if (!run_tokens(st, std::span<const std::int32_t>(prompt_ids.data() + pos0 + off, static_cast<std::size_t>(n)),
                        pos0 + off, is_last ? logits.data() : nullptr, cancel_flag, &prefill_timings)) {
          canceled = true;
          break;
        }
      }
    } else {
      std::memcpy(logits.data(), st.last_logits.data(), logits.size() * sizeof(float));
    }
  }
  const auto t_prefill_end = std::chrono::steady_clock::now();
  stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
  const auto cstats_after_prefill = expert_cache_stats();

  if (canceled) {
    stats.finish_reason = "canceled";
    stats.kv_cursor_pos = st.length;
    stats.checkpoint_saved = false;
    stats.expert_cache_hits = cstats_after_prefill.hits;
    stats.expert_cache_misses = cstats_after_prefill.misses;
    stats.expert_disk_read_bytes = cstats_after_prefill.disk_read_bytes;
    stats.expert_cache_resident_bytes = cstats_after_prefill.resident_bytes;
    apply_stage_timings();
    return stats;
  }

  PortableSampling eff_sampling = sampling;
  auto ban = [&](std::int32_t id) {
    if (id >= 0 && std::find(eff_sampling.banned_tokens.begin(), eff_sampling.banned_tokens.end(), id) ==
                      eff_sampling.banned_tokens.end()) {
      eff_sampling.banned_tokens.push_back(id);
    }
  };
  if (!has_tools) ban(chat_->content_invoke_tool_json_id());
  if (force_no_thinking_lock) ban(chat_->content_thinking_id());

  text::StreamParser parser = chat_->parser(rendered.prefill_ids);
  std::uint64_t rng_ctr = 0;
  const int max_gen = std::min(max_new_tokens, st.max_ctx - st.length);

  const auto t_decode_start = std::chrono::steady_clock::now();
  for (int step = 0; step < max_gen; ++step) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      canceled = true;
      break;
    }

    const auto t_samp0 = std::chrono::steady_clock::now();
    const std::int32_t next_tok = sample_token(logits.data(), weights_.unpadded_vocab_size, eff_sampling, rng_ctr);
    const std::vector<text::Delta> deltas = parser.feed(next_tok);
    ++stats.generated_tokens;
    decode_timings.misc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_samp0).count();

    const auto now = std::chrono::steady_clock::now();
    const double dec_s = std::chrono::duration<double>(now - t_decode_start).count();
    const double live_tps = (dec_s > 1e-6) ? (static_cast<double>(stats.generated_tokens) / dec_s) : 0.0;

    for (const auto& d : deltas) {
      if (on_delta && !on_delta(d, live_tps)) {
        canceled = true;
        break;
      }
    }
    if (canceled) break;
    if (parser.finished()) break;
    if (step + 1 >= max_gen) break;
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      canceled = true;
      break;
    }

    if (!run_tokens(st, std::span<const std::int32_t>{&next_tok, 1}, st.length, logits.data(), cancel_flag, &decode_timings)) {
      canceled = true;
      break;
    }
  }
  const auto t_decode_end = std::chrono::steady_clock::now();
  stats.decode_ms = std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();
  stats.decode_tok_s = (stats.decode_ms > 0.001) ? (static_cast<double>(stats.generated_tokens) * 1000.0 / stats.decode_ms) : 0.0;

  if (!canceled) {
    const auto tail = parser.finish();
    for (const auto& d : tail) {
      if (on_delta && !on_delta(d, stats.decode_tok_s)) {
        canceled = true;
        break;
      }
    }
  }

  stats.finish_reason = canceled ? "canceled" : parser.finish_reason().value_or("length");
  stats.tool_calls = parser.result().tool_calls;
  stats.kv_cursor_pos = st.length;
  const auto cstats = expert_cache_stats();
  stats.expert_cache_hits = cstats.hits;
  stats.expert_cache_misses = cstats.misses;
  stats.expert_disk_read_bytes = cstats.disk_read_bytes;
  stats.expert_cache_resident_bytes = cstats.resident_bytes;
  stats.decode_expert_cache_hits = cstats.hits - cstats_after_prefill.hits;
  stats.decode_expert_cache_misses = cstats.misses - cstats_after_prefill.misses;
  stats.decode_expert_disk_read_bytes = cstats.disk_read_bytes - cstats_after_prefill.disk_read_bytes;
  apply_stage_timings();

  // Never persist an unfinished/canceled request's KV state to disk.
  if (!canceled && !kv_ckpt_path.empty() && !st.history_tokens.empty()) {
    save_kv_checkpoint(st, st.history_tokens, kv_ckpt_path);
    stats.checkpoint_saved = true;
  }
  return stats;
}

}  // namespace ingine::portable
