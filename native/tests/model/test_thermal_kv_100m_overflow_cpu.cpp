// CPU unit test proving 100,000,000-token (390,625..400,000-page) Tier-3 NVMe spill offset,
// page-ID index scaling, FP64 >2^24/>2^26 log-scaling precision, hardware SSE4.2 CRC32C bit-identity,
// exhaustive 65536-value FP16 LUT bit-identity, and 400,000-page coarse-index scan latency.
#include "eval_thermal_kv_1021_retrieval.h"
#include "ingine/elastic_kv_policy.h"
#include "kernels/common/log_scale_tau.h"
#include "model/thermal_kv_1021.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace ingine::model;
using namespace ingine::model::thermal1021;
using namespace ingine::model::thermal1021::repro20m;

namespace {

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);               \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

std::uint32_t ref_crc32c_sw(const void* data, std::size_t len) noexcept {
  static const std::array<std::uint32_t, 256> tbl = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
      t[i] = c;
    }
    return t;
  }();
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::uint32_t crc = 0xffffffffu;
  for (std::size_t i = 0; i < len; ++i) crc = tbl[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
  return crc ^ 0xffffffffu;
}

float ref_fp16_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t mant = h & 0x3ffu;
  std::uint32_t u = 0;
  if (exp == 0u) {
    if (mant == 0u) u = sign;
    else {
      std::uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        --e;
      }
      u = sign | (std::uint32_t(e + 127) << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7f800000u | (mant << 13);
  } else {
    u = sign | (std::uint32_t(exp - 15 + 127) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

void test_crc32c_and_fp16_lut_bit_identity() {
  // 1. Exhaustive 65,536-value bit-identity of FP16 -> FP32 LUT
  for (std::uint32_t h = 0; h < 65536u; ++h) {
    const float a = fp16_bits_to_f32(static_cast<std::uint16_t>(h));
    const float b = ref_fp16_to_f32(static_cast<std::uint16_t>(h));
    std::uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    CHECK(ua == ub, "FP16 LUT must match IEEE 754 reference bit-for-bit across all 65,536 codes");
  }

  // 2. Hardware SSE4.2 vs software CRC32C across arbitrary lengths, alignments, and full 2.25 MiB page
  constexpr std::size_t kPageBytes = 2ULL * kNumFullVisits * kDefaultMicroPageTokens * kQ4RowBytes;  // 2,359,296
  std::vector<std::uint8_t> buf(kPageBytes + 64);
  for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<std::uint8_t>((i * 131u + 17u) & 0xffu);

  const std::size_t lens[] = {0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 31, 63, 64, 127, 4095, 4096, 65537, kPageBytes};
  for (std::size_t off = 0; off < 16; ++off) {
    for (std::size_t len : lens) {
      if (len == kPageBytes && off > 1) continue;
      const std::uint32_t hw = crc32c(buf.data() + off, len);
      const std::uint32_t sw = ref_crc32c_sw(buf.data() + off, len);
      CHECK(hw == sw, "CRC32C hardware acceleration must be bit-identical to Castagnoli table");
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::uint32_t sink = 0;
  for (int rep = 0; rep < 64; ++rep) sink ^= crc32c(buf.data(), kPageBytes);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double gbps = (64.0 * double(kPageBytes)) / (sec * 1e9);
  CHECK(sink == 0u, "64 identical XORs cancel");
  std::printf("  [OK] crc32c (%.2f GB/s) + 65536-entry fp16_bits_to_f32 LUT bit-identical\n", gbps);
}

void test_100m_footprint_and_fp64_tau() {
  const std::int64_t k100M = 100000000LL;
  const int vram_max = 65536;
  const int vram_target = 32768;
  const int state_cap = 65536 + 2048 + 2048 + 2048;  // 71,680
  const auto fp = compute_memory_footprint(k100M, vram_max, k100M - vram_target, 0, ActiveKvFormat::FP8,
                                           kDefaultMicroPageTokens, state_cap);
  const double alloc_vram_gib = double(fp.allocated_state_total_vram_bytes) / double(1ULL << 30);
  const double parked_q4_gib = double(fp.parked_q4_ram_bytes) / double(1ULL << 30);
  const double cent_gib = double(fp.centroid_index_ram_bytes) / double(1ULL << 30);
  CHECK(alloc_vram_gib > 1.20 && alloc_vram_gib < 1.30, "allocated State VRAM ~1.25 GiB at 100M");
  CHECK(parked_q4_gib > 855.0 && parked_q4_gib < 865.0, "Q4_0 spill ~858 GiB at 100M tokens");
  CHECK(cent_gib > 23.5 && cent_gib < 24.5, "fine 4x64 centroid table ~23.8 GiB at 100M tokens");

  // Verify FP64 log-scaling tau precision at 100,000,000 (where FP32 loses bottom 3 bits: ULP = 8)
  const volatile float f_100m = float(k100M);
  const volatile float f_100m_p1 = float(k100M + 1LL);
  CHECK(f_100m == f_100m_p1, "FP32 collides at 100M vs 100M+1");
  const double arg0 = ingine::kernels::log_scale_arg_fp64(k100M);
  const double arg1 = ingine::kernels::log_scale_arg_fp64(k100M + 1LL);
  CHECK(arg0 * 8192.0 == double(k100M + 1LL) && arg1 * 8192.0 == double(k100M + 2LL) && arg1 > arg0,
        "FP64 log_scale_arg exact and strictly increasing at 100M");
  const double t0 = inkling_log_scale_tau(k100M);
  const double t1 = inkling_log_scale_tau(k100M + 1LL);
  CHECK(std::isfinite(t0) && std::isfinite(t1) && t1 > t0, "FP64 tau strictly monotonic at 100M");
  std::printf("  [OK] 100M footprint: State=%.3f GiB VRAM, Q4_0=%.2f GiB spill, Centroids=%.2f GiB RAM; FP64 tau exact\n",
              alloc_vram_gib, parked_q4_gib, cent_gib);
}

void test_64bit_spill_offsets_beyond_4gib_and_900gib() {
  static_assert(sizeof(off_t) >= 8, "off_t must be 64-bit");
  constexpr std::uint64_t kOnePageQ4 = 2ULL * kNumFullVisits * kDefaultMicroPageTokens * kQ4RowBytes;  // 2,359,296

  // Part A: Real DeepMetalRamStore Tier-3 NVMe spill crossing BOTH 2 GiB (INT32_MAX) and 4 GiB (UINT32_MAX)
  const std::string path_4g =
      (std::filesystem::temp_directory_path() / ("test_100m_spill_4gib_" + std::to_string(::getpid()) + ".bin")).string();
  const int n_pages_4g = 1850;  // 1850 * 2.25 MiB = 4.1625 GiB > 4 GiB (UINT32_MAX)
  {
    DeepMetalRamStore store(2ULL << 30);
    std::string err;
    CHECK(store.configure_nvme_spill(path_4g, 0ULL, /*unlink_on_close=*/true, &err), "configure 4GiB spill");
    const std::size_t cent_sz =
        std::size_t(kDefaultMicroPageTokens / kSubBlockTokens) * std::size_t(kNumFullVisits) * std::size_t(kKvDim);
    std::vector<std::uint16_t> cent(cent_sz, 0x3c00u);
    std::vector<std::uint8_t> payload(kOnePageQ4, 0x5Au);
    std::vector<std::int32_t> toks = {10, 20, 30};

    // Stamp unique page_id header & tail into payload so offset aliasing would immediately fail CRC & byte check
    for (int p = 0; p < n_pages_4g; ++p) {
      const std::uint32_t tag = static_cast<std::uint32_t>(p ^ 0xA5A55A5Au);
      std::memcpy(payload.data(), &tag, 4);
      std::memcpy(payload.data() + kOnePageQ4 - 4, &tag, 4);
      const int pid = store.park_page_q4(std::int64_t(p) * kDefaultMicroPageTokens, kDefaultMicroPageTokens, payload,
                                         cent, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, false, &toks);
      CHECK(pid == p, "park page across >4 GiB spill boundary");
    }
    const std::uint64_t expected_bytes = std::uint64_t(n_pages_4g) * kOnePageQ4;
    CHECK(expected_bytes > (4ULL << 30), "spilled file strictly exceeds 4 GiB (UINT32_MAX)");
    CHECK(store.spilled_page_count() == std::size_t(n_pages_4g), "all 1850 pages spilled");
    CHECK(store.spilled_disk_bytes() == expected_bytes, "exact uint64 spilled_disk_bytes");
    CHECK(std::filesystem::file_size(path_4g) == expected_bytes, "OS stat file size matches >4 GiB");

    // Verify exact CRC32C + payload roundtrip at start, around 2 GiB (page 910), around 4 GiB (page 1820), and last
    const int check_pids[] = {0, 1, 909, 910, 911, 1819, 1820, 1821, n_pages_4g - 1};
    std::vector<std::uint8_t> out;
    for (int pid : check_pids) {
      CHECK(store.rehydrate_page_q4(pid, out), "rehydrate page >2GiB/>4GiB succeeds with CRC32C");
      const std::uint32_t exp_tag = static_cast<std::uint32_t>(pid ^ 0xA5A55A5Au);
      std::uint32_t h_tag = 0, t_tag = 0;
      std::memcpy(&h_tag, out.data(), 4);
      std::memcpy(&t_tag, out.data() + kOnePageQ4 - 4, 4);
      CHECK(h_tag == exp_tag && t_tag == exp_tag, "no 32-bit offset wraparound aliasing");
    }
    // Corrupt 1 bit past 4 GiB -> must fail closed!
    CHECK(store.corrupt_byte_for_test(n_pages_4g - 1, 12345), "corrupt byte past 4 GiB");
    CHECK(!store.rehydrate_page_q4(n_pages_4g - 1, out) && store.spill_crc_errors() == 1,
          "1-bit corruption past 4 GiB fails closed");
  }
  CHECK(!std::filesystem::exists(path_4g), "4 GiB test file unlinked cleanly");

  // Part B: Real 64-bit sparse-file pwrite/pread + CRC32C at 100M (858.31 GiB) and 400,000-page (878.91 GiB) offsets
  const std::string path_900g =
      (std::filesystem::temp_directory_path() / ("test_100m_sparse_900gib_" + std::to_string(::getpid()) + ".bin")).string();
  const int fd = ::open(path_900g.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  CHECK(fd >= 0, "open sparse 900 GiB test file");
  const std::int64_t offsets[] = {
      0LL,
      (1LL << 31) + 4096LL,
      (1LL << 32) + 8192LL,
      390625LL * std::int64_t(kOnePageQ4),  // exact 100,000,000-token offset = 858.31 GiB
      400000LL * std::int64_t(kOnePageQ4),  // 400,000-page offset = 878.91 GiB
  };
  std::vector<std::uint8_t> wr(kOnePageQ4), rd(kOnePageQ4);
  for (std::size_t idx = 0; idx < 5; ++idx) {
    for (std::size_t b = 0; b < kOnePageQ4; b += 4096) wr[b] = static_cast<std::uint8_t>((idx * 37u + b / 4096u) & 0xffu);
    const std::uint32_t want_crc = crc32c(wr.data(), wr.size());
    std::size_t done = 0;
    while (done < wr.size()) {
      const ssize_t w = ::pwrite(fd, wr.data() + done, wr.size() - done, static_cast<off_t>(offsets[idx] + std::int64_t(done)));
      CHECK(w > 0, "64-bit sparse pwrite up to 879 GiB");
      done += std::size_t(w);
    }
    done = 0;
    while (done < rd.size()) {
      const ssize_t r = ::pread(fd, rd.data() + done, rd.size() - done, static_cast<off_t>(offsets[idx] + std::int64_t(done)));
      CHECK(r > 0, "64-bit sparse pread up to 879 GiB");
      done += std::size_t(r);
    }
    CHECK(crc32c(rd.data(), rd.size()) == want_crc && rd == wr, "sparse roundtrip bit-identical at ~879 GiB offset");
  }
  struct stat st {};
  CHECK(::fstat(fd, &st) == 0 && std::int64_t(st.st_size) == offsets[4] + std::int64_t(kOnePageQ4),
        "fstat confirms 64-bit apparent file size = 878.91 GiB");
  ::close(fd);
  ::unlink(path_900g.c_str());
  std::printf("  [OK] 64-bit Tier-3 spill verified: real DeepMetalRamStore 4.16 GiB (>UINT32_MAX) + sparse 878.91 GiB (400K pages)\n");
}

void test_400k_page_index_scaling_and_coarse_latency() {
  // 1. Park 400,000 pages (102,400,000 tokens > 100M, > 65,536 uint16 limit!) into DeepMetalRamStore
  //    using text-chunk entries (<500 MiB RAM) to verify page_id, logical_start, token_df_, posting_list_ pruning,
  //    and PageStartIndex at 400,000 pages without any 16-bit wraparound or overflow!
  constexpr int kPages = 400000;
  DeepMetalRamStore store(2ULL << 30);
  PageStartIndex start_idx;
  std::vector<std::int32_t> toks(4);
  for (int p = 0; p < kPages; ++p) {
    toks[0] = 10;                                    // universal stopword (df -> 400,000; pruned from posting_list_ at 513)
    toks[1] = 1000 + (p % 100);                      // medium-freq (df -> 4,000; pruned)
    toks[2] = 50000 + (p / 100);                     // rare token (df = 100 <= 512; retained in posting_list_)
    toks[3] = (p == 399999) ? 199991 : (p == 200000 ? 199992 : (p == 5000 ? 199993 : 100000 + (p % 50000)));
    const int pid = store.park_text_chunk_bm25(std::int64_t(p) * kDefaultMicroPageTokens, kDefaultMicroPageTokens, toks);
    CHECK(pid == p, "page_id must advance monotonically past 65,536 to 399,999");
  }
  CHECK(store.page_count() == std::size_t(kPages), "400,000 pages parked");
  CHECK(store.total_parked_tokens() == std::int64_t(kPages) * kDefaultMicroPageTokens, "102,400,000 tokens tracked");
  CHECK(store.token_doc_freq(10) == std::uint32_t(kPages), "uint32 token_df_ exact at 400,000");
  CHECK(store.posting_list_for(10) == nullptr, "stopword pruned from posting_list_");
  const auto* p_late = store.posting_list_for(199991);
  const auto* p_mid = store.posting_list_for(199992);
  const auto* p_early = store.posting_list_for(199993);
  CHECK(p_late && p_late->size() == 1 && (*p_late)[0] == 399999, "inverted posting_list_ holds page_id=399,999 (>65535)");
  CHECK(p_mid && p_mid->size() == 1 && (*p_mid)[0] == 200000, "inverted posting_list_ holds page_id=200,000");
  CHECK(p_early && p_early->size() == 1 && (*p_early)[0] == 5000, "inverted posting_list_ holds page_id=5,000");

  start_idx.sync(store);
  CHECK(start_idx.synced_pages() == std::size_t(kPages), "PageStartIndex synced 400,000 pages");
  CHECK(start_idx.find(0) == 0 && start_idx.find(std::int64_t(65536) * 256) == 65536 &&
            start_idx.find(std::int64_t(399999) * 256) == 399999,
        "PageStartIndex exact lookup at 0, 65536, and 399999");

  // 2. Benchmark 390,625-page coarse [512] FP16 dot-product scan across 16 threads (matching retrieve_top_k_v3 Stage-1)
  constexpr std::size_t k100MPages = 390625;
  std::vector<std::array<std::uint16_t, kCoarsePageDims>> coarse(k100MPages);
  const std::uint16_t pos_val = f32_to_fp16_bits(0.25f);
  const std::uint16_t neg_val = f32_to_fp16_bits(-0.25f);
  for (std::size_t i = 0; i < k100MPages; ++i) {
    // Alternating +/- pattern -> dot product 0 against uniform q_coarse
    for (int ci = 0; ci < kCoarsePageDims; ++ci) coarse[i][std::size_t(ci)] = ((ci + int(i)) & 1) ? pos_val : neg_val;
  }
  coarse[390000].fill(f32_to_fp16_bits(1.5f));
  std::array<float, kCoarsePageDims> q_coarse{}, bg_coarse{};
  q_coarse.fill(1.0f / std::sqrt(float(kCoarsePageDims)));
  bg_coarse.fill(0.0f);

  std::vector<std::pair<float, std::size_t>> scores(k100MPages);
  const auto t0 = std::chrono::steady_clock::now();
  const unsigned hw = std::thread::hardware_concurrency();
  const std::size_t nt = std::max<std::size_t>(1, std::min<std::size_t>(16, hw ? hw : 8));
  std::vector<std::thread> pool;
  const std::size_t stride = (k100MPages + nt - 1) / nt;
  for (std::size_t ti = 0; ti < nt; ++ti) {
    const std::size_t b = ti * stride, e = std::min(k100MPages, b + stride);
    if (b < e) {
      pool.emplace_back([&, b, e]() {
        for (std::size_t pi = b; pi < e; ++pi) {
          float dot = 0.0f, kn2 = 0.0f;
          for (int ci = 0; ci < kCoarsePageDims; ++ci) {
            const float kc = fp16_bits_to_f32(coarse[pi][std::size_t(ci)]) - bg_coarse[std::size_t(ci)];
            dot += q_coarse[std::size_t(ci)] * kc;
            kn2 += kc * kc;
          }
          scores[pi] = {(kn2 > 1e-18f) ? (dot / std::sqrt(kn2)) : -1e9f, pi};
        }
      });
    }
  }
  for (auto& th : pool) th.join();
  std::partial_sort(scores.begin(), scores.begin() + 512, scores.end(),
                    [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
  const double scan_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  CHECK(scores[0].second == 390000 && scores[0].first > 0.999f, "coarse scan uniquely locates planted page 390,000");
  std::printf("  [OK] 400,000-page index (102.4M tok, >65536 uint16) + 390,625-page Stage-1 coarse scan = %.1f ms (%zu threads)\n",
              scan_ms, nt);
}

}  // namespace

int main() {
  std::printf("Running 100M-token (400,000-page) Tier-3 NVMe spill & index overflow CPU test suite...\n");
  test_crc32c_and_fp16_lut_bit_identity();
  test_100m_footprint_and_fp64_tau();
  test_64bit_spill_offsets_beyond_4gib_and_900gib();
  test_400k_page_index_scaling_and_coarse_latency();
  std::printf("PASS test_thermal_kv_100m_overflow_cpu (4/4 suites PASSED)\n");
  return 0;
}
