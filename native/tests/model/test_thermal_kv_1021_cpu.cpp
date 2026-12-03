// Pure-CPU unit & adversarial test suite for #1021 Thermal KV Compaction (256K -> 1M -> 2M -> 5M).
// Zero GPU required ($0 local verification). Optionally writes thermal_route_983.v1 evidence JSONs
// and #965 repulsor cross-check fixtures to `--emit-cross-check-dir <dir>` for byte-exact Python
// verification against thermal_route_983.py and cartridge_schema.py.
#include "ingine/elastic_kv_policy.h"
#include "model/thermal_kv_1021.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// Independent global operator new / delete allocation tracker (16-byte aligned header) so tests verify
// DeepMetalRamStore::used_ram_bytes() and max_ram_bytes() against real incremental C++ heap allocations,
// including std::unordered_map nodes/buckets and std::vector capacities.
namespace {
constexpr std::uint64_t kAllocMagic = 0x454B563130323155ULL;
struct alignas(16) TrackedAllocHdr {
  std::uint64_t magic;
  std::uint64_t requested;
};
static_assert(sizeof(TrackedAllocHdr) == 16);
std::atomic<std::int64_t> g_live_new_bytes{0};
}  // namespace

void* operator new(std::size_t n) {
  const std::size_t req = (n == 0) ? 1 : n;
  void* raw = std::malloc(sizeof(TrackedAllocHdr) + req);
  if (!raw) throw std::bad_alloc();
  auto* hdr = static_cast<TrackedAllocHdr*>(raw);
  hdr->magic = kAllocMagic;
  hdr->requested = std::uint64_t(n);
  g_live_new_bytes.fetch_add(std::int64_t(n), std::memory_order_relaxed);
  return static_cast<char*>(raw) + sizeof(TrackedAllocHdr);
}

void operator delete(void* p) noexcept {
  if (!p) return;
  auto* hdr = reinterpret_cast<TrackedAllocHdr*>(static_cast<char*>(p) - sizeof(TrackedAllocHdr));
  if (hdr->magic == kAllocMagic) {
    g_live_new_bytes.fetch_sub(std::int64_t(hdr->requested), std::memory_order_relaxed);
    hdr->magic = 0;
    std::free(hdr);
  } else {
    std::free(p);
  }
}

void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }

using namespace ingine::model::thermal1021;

namespace {

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                       \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

void test_crypto_and_crc32c() {
  // Standard NIST SHA-256 vector for "abc"
  const std::string h_abc = sha256_hex("abc");
  CHECK(h_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256('abc') mismatch");
  // Verify streaming Sha256Hasher matches single-shot sha256_hex byte-for-byte + tracks exact bytes_hashed
  Sha256Hasher stream_h;
  const std::string part1 = "ThermalKV1021_";
  const std::string part2(1024, 'Z');
  const std::string part3 = "_FullStateEnd";
  stream_h.update(part1.data(), part1.size());
  stream_h.update(part2.data(), part2.size());
  stream_h.update(part3.data(), part3.size());
  const std::string concat = part1 + part2 + part3;
  CHECK(stream_h.bytes_hashed() == concat.size(), "Sha256Hasher bytes_hashed exact");
  CHECK(stream_h.final_hex() == sha256_hex(concat), "Sha256Hasher streaming == single-shot sha256_hex");
  // Standard RFC 3720 Castagnoli CRC32C vector for "123456789" == 0xE3069283
  const std::uint32_t c_129 = crc32c("123456789", 9);
  CHECK(c_129 == 0xE3069283u, "CRC32C('123456789') mismatch");
  std::printf("  [OK] test_crypto_and_crc32c (NIST SHA-256 + streaming Sha256Hasher + RFC3720 CRC32C)\n");
}

void test_geometry_and_5m_footprint() {
  CHECK(kNumVisits == 48 && kNumSlidingVisits == 40 && kNumFullVisits == 8, "visit counts");
  CHECK(global_kv_bytes_per_token(ActiveKvFormat::FP8) == 16384ULL, "FP8 16 KiB/tok");
  CHECK(global_kv_bytes_per_token(ActiveKvFormat::Q4_0) == 9216ULL, "Q4_0 9 KiB/tok");
  CHECK(global_kv_bytes_per_token(ActiveKvFormat::BF16) == 32768ULL, "BF16 32 KiB/tok");

  // 5,000,000 logical tokens, 65,536 active VRAM (FP8), state_cap=77,824 allocated rows, 4.8M parked Q4_0
  const int state_cap = 65536 + 2048 + 32 * 256 + 2048;  // 77,824
  const auto fp5m = compute_memory_footprint(5000000, 65536, 4800000, 134464, ActiveKvFormat::FP8, 256, state_cap);
  // Fixed O(1) SWA = 40 * 1024 * (4096 + 8) = 168,099,840 B (~160.31 MiB)
  CHECK(fp5m.swa_vram_bytes == 168099840ULL, "SWA fixed O(1) bytes");
  // Fixed O(1) conv = 48 * 3 * (2*1024 + 2*2304) * 4 = 3,833,856 B (~3.66 MiB)
  CHECK(fp5m.conv_state_vram_bytes == 3833856ULL, "conv fixed O(1) bytes");
  // Active global FP8 = 65536 * 16384 = 1 GiB exactly
  CHECK(fp5m.global_vram_bytes == (1ULL << 30), "64K FP8 global VRAM == 1 GiB");
  // Projected active total KV = 1.1566 GiB; allocated State (state_cap=77,824) = 1.3476 GiB
  CHECK(fp5m.total_kv_vram_bytes == (1ULL << 30) + 168099840ULL, "projected active total KV exact");
  CHECK(fp5m.allocated_state_total_vram_bytes > fp5m.total_kv_vram_bytes,
        "allocated State storage strictly exceeds projected active KV due to headroom rows");
  CHECK(fp5m.allocated_state_total_vram_bytes ==
            std::uint64_t(state_cap) * 16384ULL + 168099840ULL + 3833856ULL,
        "allocated State bytes exact");
  // Distinct ratios: global-only = 76.29x, inclusive total-KV = 66.10x, allocated-State = 56.73x
  CHECK(std::fabs(fp5m.global_only_compression_ratio - (5000000.0 / 65536.0)) < 1e-6, "global-only ratio == 76.29x");
  CHECK(fp5m.inclusive_total_kv_compression_ratio > 66.0 && fp5m.inclusive_total_kv_compression_ratio < 66.2,
        "inclusive total-KV ratio == 66.10x (includes SWA)");
  CHECK(fp5m.vram_compression_ratio == fp5m.inclusive_total_kv_compression_ratio,
        "vram_compression_ratio reports inclusive total-KV ratio, never global-only");
  CHECK(fp5m.allocated_state_compression_ratio > 56.5 && fp5m.allocated_state_compression_ratio < 57.0,
        "allocated-State ratio == 56.73x");
  // Host RAM Deep-Metal Q4_0 + centroid index < 45 GiB (fits inside 128 GiB PRO 6000 Host RAM with > 80 GiB spare!)
  CHECK(fp5m.total_host_ram_bytes < (45ULL << 30), "5M Host RAM Deep-Metal < 45 GiB");
  CHECK(fp5m.total_host_ram_bytes < kDefaultHostRamCapBytes, "5M Host RAM < 128 GiB cap");

  // Verify SWA bytes are strictly constant across 256K, 1M, 2M, 5M (O(1) invariant)
  for (std::int64_t ctx : {262144LL, 1048576LL, 2097152LL, 5000000LL}) {
    const auto f = compute_memory_footprint(ctx, 65536, ctx - 65536, 0, ActiveKvFormat::FP8, 256, state_cap);
    CHECK(f.swa_vram_bytes == fp5m.swa_vram_bytes, "SWA bytes must be O(1) across 256K..5M");
    CHECK(f.total_host_ram_bytes < kDefaultHostRamCapBytes, "all scales fit inside 128 GiB Host RAM");
  }
  std::printf(
      "  [OK] test_geometry_and_5m_footprint (active_kv=%.2f GiB [incl=%.2fx, global=%.2fx], "
      "alloc_state=%.2f GiB [%.2fx], host_ram=%.2f GiB)\n",
      double(fp5m.total_kv_vram_bytes) / double(1ULL << 30), fp5m.inclusive_total_kv_compression_ratio,
      fp5m.global_only_compression_ratio, double(fp5m.allocated_state_total_vram_bytes) / double(1ULL << 30),
      fp5m.allocated_state_compression_ratio, double(fp5m.total_host_ram_bytes) / double(1ULL << 30));
}

void test_fit_tap_alignment_and_thermal_calibration() {
  // 1. Exact in-chunk resolution when span [13111, 13163) has pre_outcome_end=13148, tap_tok_pos=13147 in chunk [12288, 14336)
  auto r_in = resolve_fit_tap_in_chunk(12288, 2048, 13111, 13148, 13163, 13147);
  CHECK(r_in.has_value() && *r_in == (13147 - 12288), "in-chunk pre-outcome tap maps to exact local row 859 (not T-1=2047!)");
  CHECK(*r_in != 2047, "tap must NOT alias chunk tail T-1");
  // Out-of-chunk returns nullopt cleanly
  auto r_out = resolve_fit_tap_in_chunk(0, 2048, 13111, 13148, 13163, 13147);
  CHECK(!r_out.has_value(), "span in later chunk returns nullopt");
  // Fail-closed: tap outside span (e.g. chunk end 14335) or inside outcome suffix (>= pre_outcome_end) MUST throw!
  bool threw_outside = false;
  try {
    (void)resolve_fit_tap_in_chunk(12288, 2048, 13111, 13148, 13163, 14335);
  } catch (const std::invalid_argument&) {
    threw_outside = true;
  }
  CHECK(threw_outside, "tap outside span must throw fail-closed");
  bool threw_post_outcome = false;
  try {
    (void)resolve_fit_tap_in_chunk(12288, 2048, 13111, 13148, 13163, 13155);
  } catch (const std::invalid_argument&) {
    threw_post_outcome = true;
  }
  CHECK(threw_post_outcome, "tap after pre_outcome_end must throw fail-closed");

  // 2. Shared compute_normalized_thermal_scores + fit-only calibration moves hot_thermal_cutoff away from hardcoded default!
  std::vector<AgingPageInput> pages;
  for (int p = 0; p < 10; ++p) {
    const bool is_ev = (p == 2 || p == 6);
    pages.push_back({p, p * 256, (p + 1) * 256, is_ev ? 0.90 : 0.20, is_ev ? 0.85 : 0.18, false, false, true});
  }
  const auto tscores = compute_normalized_thermal_scores(pages);
  std::vector<double> ev_s, fi_s;
  for (int p = 0; p < 10; ++p) {
    if (p == 2 || p == 6) ev_s.push_back(tscores[std::size_t(p)]);
    else fi_s.push_back(tscores[std::size_t(p)]);
  }
  CompactionPolicyConfig cfg;
  cfg.hot_thermal_cutoff = 0.65;
  calibrate_policy_cutoffs_fit_only(cfg, ev_s, fi_s);
  CHECK(std::fabs(cfg.hot_thermal_cutoff - 0.65) > 0.02, "fit calibration must update hot_thermal_cutoff from fit data");
  CHECK(cfg.hot_thermal_cutoff > fi_s[0] && cfg.hot_thermal_cutoff < ev_s[0], "hot_thermal_cutoff separates filler & evidence");
  std::printf("  [OK] test_fit_tap_alignment_and_thermal_calibration (local_row=%d, hot_cut=%.4f)\n",
              *r_in, cfg.hot_thermal_cutoff);
}

void test_q4_0_roundtrip() {
  std::vector<float> src(kKvDim), dst(kKvDim);
  for (int i = 0; i < kKvDim; ++i) {
    src[std::size_t(i)] = std::sin(float(i) * 0.137f) * 2.5f;
  }
  // Also test zero block in group 0
  for (int i = 0; i < 32; ++i) src[std::size_t(i)] = 0.0f;
  std::uint8_t packed[kQ4RowBytes];
  pack_q4_0_row(src.data(), packed);
  unpack_q4_0_row(packed, dst.data());

  for (int i = 0; i < 32; ++i) CHECK(dst[std::size_t(i)] == 0.0f, "Q4_0 zero block exact");
  double mse = 0.0;
  for (int i = 32; i < kKvDim; ++i) {
    CHECK(std::isfinite(dst[std::size_t(i)]), "Q4_0 finite");
    const double e = double(src[std::size_t(i)]) - double(dst[std::size_t(i)]);
    mse += e * e;
  }
  mse /= double(kKvDim - 32);
  CHECK(mse < 0.025, "Q4_0 roundtrip MSE bounded");
  std::printf("  [OK] test_q4_0_roundtrip (mse=%.6f)\n", mse);
}

// Implements BOTH platonica tests for the d>=1024 claim:
//   (A) Identical frozen K,V and query at two old offsets (both d >= 1024) -> bit-exact identical output.
//   (B) Moving a key inside d < 1024 OR changing query position (tau) -> strictly non-zero difference.
void test_d_ge_1024_invariance_and_boundaries() {
  const int L = 16;
  std::vector<float> q(kQHeads * kHeadDim), k(L * kKvDim), v(L * kKvDim), rel(kQHeads * kRelExtent), sink(kQHeads);
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = std::cos(float(i) * 0.031f) * 0.7f;
  for (std::size_t i = 0; i < k.size(); ++i) k[i] = std::sin(float(i) * 0.019f) * 0.6f;
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = std::cos(float(i) * 0.023f) * 0.8f;
  for (std::size_t i = 0; i < rel.size(); ++i) rel[i] = std::sin(float(i) * 0.011f) * 0.4f;
  for (std::size_t i = 0; i < sink.size(); ++i) sink[i] = 0.25f * float(i & 3);

  const std::int64_t qpos = 5000000;
  // Last 4 keys inside recent tail (d < 1024), first 12 keys at old offset A (around pos 100)
  std::vector<std::int64_t> kpos_a(L), kpos_b(L), kpos_moved_near(L);
  for (int j = 0; j < 12; ++j) {
    kpos_a[std::size_t(j)] = 100 + j;          // d ~ 4,999,900 >= 1024
    kpos_b[std::size_t(j)] = 4500000 + j;      // d ~ 500,000 >= 1024
    kpos_moved_near[std::size_t(j)] = qpos - 500 + j;  // d ~ 500 < 1024 (crosses rel_proj boundary!)
  }
  for (int j = 12; j < 16; ++j) {
    const std::int64_t recent_p = qpos - (16 - j);  // exact d in {4,3,2,1} < 1024
    kpos_a[std::size_t(j)] = recent_p;
    kpos_b[std::size_t(j)] = recent_p;
    kpos_moved_near[std::size_t(j)] = recent_p;
  }

  // Test A: frozen K,V, same qpos, old keys at two different d>=1024 offsets -> BIT-EXACT identical!
  const auto out_a = reference_full_attention_step(q, k, v, kpos_a, qpos, rel, sink);
  const auto out_b = reference_full_attention_step(q, k, v, kpos_b, qpos, rel, sink);
  CHECK(out_a.size() == out_b.size(), "output sizes");
  CHECK(std::memcmp(out_a.data(), out_b.data(), out_a.size() * sizeof(float)) == 0,
        "frozen K,V at two d>=1024 offsets must be bit-exact identical");

  // Test B1: moving an old key into d < 1024 activates rel_proj -> non-zero difference
  const auto out_near = reference_full_attention_step(q, k, v, kpos_moved_near, qpos, rel, sink);
  double max_diff_near = 0.0;
  for (std::size_t i = 0; i < out_a.size(); ++i)
    max_diff_near = std::max(max_diff_near, std::fabs(double(out_a[i]) - double(out_near[i])));
  CHECK(max_diff_near > 1e-4, "moving key into d<1024 must change output via rel_proj");

  // Test B2: changing query logical position (tau(qpos)) changes output even with fixed K,V!
  const std::int64_t qpos2 = 262144;
  std::vector<std::int64_t> kpos_q2 = kpos_a;
  for (int j = 12; j < 16; ++j) kpos_q2[std::size_t(j)] = qpos2 - (16 - j);
  const auto out_q2 = reference_full_attention_step(q, k, v, kpos_q2, qpos2, rel, sink);
  double max_diff_tau = 0.0;
  for (std::size_t i = 0; i < out_a.size(); ++i)
    max_diff_tau = std::max(max_diff_tau, std::fabs(double(out_a[i]) - double(out_q2[i])));
  CHECK(max_diff_tau > 1e-4, "changing query logical_pos must change output via tau(qpos)");

  std::printf("  [OK] test_d_ge_1024_invariance_and_boundaries (frozen_diff=0.0, near_diff=%.5f, tau_diff=%.5f)\n",
              max_diff_near, max_diff_tau);
}

void test_thermal_route_983_contract(const std::filesystem::path& emit_dir) {
  const std::string req_sha = sha256_hex("case_1021_request_payload");
  const std::string pol_sha = thermal_kv_1021_policy_sha256();
  const std::string mod_sha = sha256_hex("inkling-2-mini-weights");
  const std::string tok_sha = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6";

  RegionIdentity reg;
  reg.case_id = "case_1021_unit";
  reg.region_id = "L5_11_17_23_tok_4096_4352";
  reg.physical_layers = {5, 11, 17, 23};
  reg.unrolled_visits = {5, 11, 17, 23, 29, 35, 41, 47};
  reg.tok_start = 4096;
  reg.tok_end = 4352;
  reg.byte_start = 12000;
  reg.byte_end = 13200;
  reg.query_pos = 1048576;
  reg.model_sha256 = mod_sha;
  reg.tokenizer_sha256 = tok_sha;
  reg.cache_format = "fp8_e4m3_vram_q4_0_ram";
  reg.tensor_tap = "full_kv_post_conv_pre_pos";

  // 1. Missing measurement MUST return nullopt (never encode as all-false completed assessment!)
  ThermalFindings missing{false, false, false, false};
  CHECK(!build_thermal_route_receipt(reg, req_sha, pol_sha, missing, StorageAction::UnresolvedRetainOrPark, 0.0, 0.0,
                                     0.0, false)
             .has_value(),
        "missing measurement must produce no receipt");

  // 2. Invalid hex hash / empty IDs -> nullopt
  CHECK(!build_thermal_route_receipt(reg, "NOT_HEX", pol_sha, ThermalFindings{true, true, false, false},
                                     StorageAction::HotVram, 0.9, 0.8, 0.1, false)
             .has_value(),
        "invalid request_sha256 must produce no receipt");
  RegionIdentity bad_reg = reg;
  bad_reg.region_id = "   ";
  CHECK(!build_thermal_route_receipt(bad_reg, req_sha, pol_sha, ThermalFindings{true, true, false, false},
                                     StorageAction::HotVram, 0.9, 0.8, 0.1, false)
             .has_value(),
        "whitespace region_id must produce no receipt");

  // 3. All 8 boolean combinations of findings (exact thermal_route_983.v1 semantics)
  struct Case {
    std::string name;
    bool r, b, f;
    StorageAction act;
    std::optional<std::string> exp_tag;
    std::string exp_dest;
    std::string exp_reason;
  };
  const std::vector<Case> cases = {
      {"ridge", true, false, false, StorageAction::HotVram, "RIDGE_STEERABLE", "ridge_cartridge", "classified"},
      {"basin", false, true, false, StorageAction::WarmHostRamPark, "BASIN_REPULSION", "anti_cart", "classified"},
      {"flat", false, false, true, StorageAction::FlatLedgerEvict, "FLAT_IRREDUCIBLE", "verified_ledger", "classified"},
      {"none", false, false, false, StorageAction::UnresolvedRetainOrPark, std::nullopt, "verified_ledger",
       "no_positive_finding"},
      {"conflict_rb", true, true, false, StorageAction::UnresolvedRetainOrPark, std::nullopt, "verified_ledger",
       "conflicting_findings"},
      {"conflict_rf", true, false, true, StorageAction::UnresolvedRetainOrPark, std::nullopt, "verified_ledger",
       "conflicting_findings"},
      {"conflict_bf", false, true, true, StorageAction::UnresolvedRetainOrPark, std::nullopt, "verified_ledger",
       "conflicting_findings"},
      {"conflict_all", true, true, true, StorageAction::UnresolvedRetainOrPark, std::nullopt, "verified_ledger",
       "conflicting_findings"},
  };

  for (const auto& c : cases) {
    ThermalFindings tf{true, c.r, c.b, c.f};
    auto rec = build_thermal_route_receipt(reg, req_sha, pol_sha, tf, c.act, 0.75, 0.65, 0.2, c.f, 1, 0.42);
    CHECK(rec.has_value(), ("receipt failed for " + c.name).c_str());
    CHECK(rec->schema == "thermal_route_983.v1", "schema");
    CHECK(rec->routing_tag == c.exp_tag, ("routing_tag mismatch for " + c.name).c_str());
    CHECK(rec->destination == c.exp_dest, ("destination mismatch for " + c.name).c_str());
    CHECK(rec->reason == c.exp_reason, ("reason mismatch for " + c.name).c_str());
    CHECK(rec->evidence_sha256 == sha256_hex(rec->evidence_json), "evidence_sha256 exact bytes");

    // Verify storage_action is OUTSIDE findings and findings has EXACTLY 3 keys
    auto parsed = nlohmann::json::parse(rec->evidence_json);
    CHECK(parsed.at("findings").size() == 3, "findings must have exactly 3 keys");
    CHECK(parsed.contains("storage_action"), "storage_action outside findings");
    CHECK(!parsed.at("findings").contains("storage_action"), "storage_action must NOT be inside findings");

    if (!emit_dir.empty()) {
      std::filesystem::create_directories(emit_dir);
      const auto ev_path = emit_dir / ("evidence_" + c.name + ".json");
      const auto exp_path = emit_dir / ("expected_receipt_" + c.name + ".json");
      {
        std::ofstream ef(ev_path, std::ios::binary | std::ios::trunc);
        ef.write(rec->evidence_json.data(), std::streamsize(rec->evidence_json.size()));
      }
      nlohmann::json rx;
      rx["case_id"] = rec->case_id;
      rx["destination"] = rec->destination;
      rx["evidence_sha256"] = rec->evidence_sha256;
      rx["policy_sha256"] = rec->policy_sha256;
      rx["reason"] = rec->reason;
      rx["region_id"] = rec->region_id;
      rx["request_sha256"] = rec->request_sha256;
      rx["routing_tag"] = rec->routing_tag.has_value() ? nlohmann::json(*rec->routing_tag) : nlohmann::json(nullptr);
      rx["schema"] = rec->schema;
      std::ofstream rf(exp_path, std::ios::binary | std::ios::trunc);
      rf << rx.dump() << "\n";
    }
  }
  std::printf("  [OK] test_thermal_route_983_contract (8/8 flag combos + fail-closed missing/invalid)\n");
}

void test_verified_ledger_commit_before_discard() {
  VerifiedLedger1021 ledger;
  const std::string span1 =
      "[VERIFIED_LEDGER] key=REACTOR_A attr=temp_limit value=412K version=1 status=COMMITTED\n"
      "[VERIFIED_LEDGER] key=REACTOR_A attr=temp_limit value=485K version=2 status=COMMITTED\n"
      "[VERIFIED_LEDGER] BIND NODE_A = 99421.\n"
      "[VERIFIED_LEDGER] BIND NODE_B = NODE_A.\n"
      "[VERIFIED_LEDGER] BIND NODE_C = NODE_B.\n";
  auto [cnt, ok] = ledger.ingest_text_span(span1, 10240);
  CHECK(cnt == 5 && ok, "ingest_text_span 5 records");

  auto latest = ledger.lookup_latest("REACTOR_A", "temp_limit");
  CHECK(latest.has_value() && latest->version == 2 && latest->value == "485K", "latest version override");
  auto v1 = ledger.lookup_version("REACTOR_A", "temp_limit", 1);
  CHECK(v1.has_value() && v1->value == "412K" && v1->status == "SUPERSEDED", "v1 superseded retained");
  auto chain = ledger.resolve_bind_chain("NODE_C");
  CHECK(chain.has_value() && *chain == "99421", "multi-hop BIND chain");

  // Malformed [VERIFIED_LEDGER] line must fail verification so caller does NOT discard KV!
  auto [cnt_bad, ok_bad] = ledger.ingest_text_span("[VERIFIED_LEDGER] corrupted_unparseable_entry\n", 20000);
  CHECK(cnt_bad == 0 && !ok_bad, "malformed ledger line must fail commit-before-discard gate");

  auto recall = ledger.recall_for_question("What is the latest temp_limit for REACTOR_A and value of NODE_C?");
  CHECK(recall.size() == 2, "recall returns both committed answers");
  std::printf("  [OK] test_verified_ledger_commit_before_discard\n");
}


void test_verified_ledger_bind_chunk_boundary_truncation() {
  // Exact regression for #1786 S1_5242K_ledger_bind_p4: streaming chunk lookahead sliced
  // "[VERIFIED_LEDGER] BIND SYM_LEAF_S1_P4 = SYM_MID_S1_P4.\n" mid-RHS to
  // "[VERIFIED_LEDGER] BIND SYM_LEAF_S1_P4 = SYM_MID_S1" (no trailing '.' and no '\n').
  // Previously re_bind's optional '\.?' committed the truncated RHS as version=1, causing
  // commit_and_verify() on the next overlapping chunk to silently reject the full RHS.
  {
    VerifiedLedger1021 ledger;
    const std::string prior_chunks =
        "[VERIFIED_LEDGER] BIND SYM_ROOT_S1_P4 = 75473.\n"
        "[VERIFIED_LEDGER] BIND SYM_MID_S1_P4 = SYM_ROOT_S1_P4.\n";
    auto [c0, ok0] = ledger.ingest_text_span(prior_chunks, 100000);
    CHECK(c0 == 2 && ok0, "prior hops commit cleanly");

    // Chunk 1 lookahead [3567600..3570736) cuts bind_hop3_p4 mid-identifier (no '.', no '\n').
    const std::string truncated_chunk =
        "routine telemetry prose before boundary\n"
        "[VERIFIED_LEDGER] BIND SYM_LEAF_S1_P4 = SYM_MID_S1";
    auto [c1, ok1] = ledger.ingest_text_span(truncated_chunk, 3567600);
    CHECK(c1 == 0 && !ok1, "unterminated mid-RHS BIND chunk must NOT commit");
    CHECK(!ledger.lookup_latest("SYM_LEAF_S1_P4", "BIND").has_value(),
          "truncated SYM_LEAF_S1_P4 must not be present in ledger");

    // Chunk 2 overlapping lookahead [3570672..3573808) contains the complete BIND line.
    const std::string full_chunk =
        "[VERIFIED_LEDGER] BIND SYM_LEAF_S1_P4 = SYM_MID_S1_P4.\n"
        "subsequent prose line\n";
    auto [c2, ok2] = ledger.ingest_text_span(full_chunk, 3570672);
    CHECK(c2 == 1 && ok2, "full BIND line commits cleanly on next overlapping chunk");

    auto rec = ledger.lookup_latest("SYM_LEAF_S1_P4", "BIND");
    CHECK(rec.has_value() && rec->version == 1 && rec->value == "SYM_MID_S1_P4",
          "full RHS SYM_MID_S1_P4 stored as version=1");
    auto resolved = ledger.resolve_bind_chain("SYM_LEAF_S1_P4");
    CHECK(resolved.has_value() && *resolved == "75473",
          "3-hop S1_5242K_ledger_bind_p4 BIND chain resolves to 75473");
  }

  // Exhaustive prefix-cut sweep: NO prefix before '.' or '\n' may commit a truncated RHS.
  {
    const std::string full_line = "[VERIFIED_LEDGER] BIND SYM_LEAF_S1_P4 = SYM_MID_S1_P4.\n";
    const std::size_t dot_pos = full_line.find('.');
    for (std::size_t cut = 1; cut < full_line.size(); ++cut) {
      VerifiedLedger1021 l;
      const std::string prefix = full_line.substr(0, cut);
      auto [cnt, ok] = l.ingest_text_span(prefix, 0);
      if (cut <= dot_pos) {
        CHECK(cnt == 0 && !l.lookup_latest("SYM_LEAF_S1_P4", "BIND").has_value(),
              "prefix cut before terminating period must never commit partial BIND RHS");
        (void)ok;
      } else {
        // Cut includes terminating '.' (even without '\n'): must commit exact full RHS.
        CHECK(cnt == 1 && ok, "explicit period terminator commits even without trailing newline");
        auto rec = l.lookup_latest("SYM_LEAF_S1_P4", "BIND");
        CHECK(rec.has_value() && rec->value == "SYM_MID_S1_P4", "period-terminated RHS exact");
      }
    }
  }

  // Newline-terminated BIND without a period must also commit cleanly (including CRLF).
  {
    VerifiedLedger1021 l;
    auto [cnt, ok] = l.ingest_text_span("[VERIFIED_LEDGER] BIND SYM_NO_DOT = TARGET_99\r\n", 0);
    CHECK(cnt == 1 && ok, "newline-terminated BIND without period commits");
    auto rec = l.lookup_latest("SYM_NO_DOT", "BIND");
    CHECK(rec.has_value() && rec->value == "TARGET_99", "newline-terminated BIND RHS exact");
  }

  // Status truncation hardening for re_kv / re_tx / re_acct: lookahead slice cutting status=COMMITTED
  // mid-word (e.g. status=COM) must fail verification rather than committing version=1 with status="COM"
  // and blocking the full record or SUPERSEDED transitions on subsequent versions.
  {
    const std::vector<std::string> full_records = {
        "[VERIFIED_LEDGER] key=TX_CUT attr=receipt value=RCPT_V1 version=1 status=COMMITTED\n",
        "[VERIFIED_LEDGER] tx=TX_99 receipt=RCPT_99 version=1 status=COMMITTED\n",
        "[VERIFIED_LEDGER] account=ACCT_7 seq=3 code=CODE_7 status=COMMITTED\n",
    };
    for (const auto& full : full_records) {
      const std::size_t st_pos = full.find("status=") + 7;
      for (std::size_t cut = st_pos + 1; cut < st_pos + 9; ++cut) {  // "C" .. "COMMITTE"
        VerifiedLedger1021 l;
        auto [cnt, ok] = l.ingest_text_span(full.substr(0, cut), 100);
        CHECK(cnt == 0 && !ok, "mid-status lookahead slice must NOT commit truncated status");
      }
      // Next chunk with full newline-terminated line commits cleanly.
      VerifiedLedger1021 l;
      auto [cnt_full, ok_full] = l.ingest_text_span(full, 100);
      CHECK(cnt_full == 1 && ok_full, "full status=COMMITTED line commits cleanly");
      // Single-span JSON record ending in exact status=COMMITTED without trailing newline also commits cleanly.
      VerifiedLedger1021 l_json;
      auto [cnt_j, ok_j] = l_json.ingest_text_span(full.substr(0, full.size() - 1), 100);
      CHECK(cnt_j == 1 && ok_j, "single-span record ending in complete status=COMMITTED commits");
    }
    // Verify version=2 cleanly supersedes version=1 after a rejected mid-status chunk.
    VerifiedLedger1021 l;
    auto [c_cut, ok_cut] = l.ingest_text_span(
        "[VERIFIED_LEDGER] key=TX_CUT attr=receipt value=RCPT_V1 version=1 status=COM", 100);
    CHECK(c_cut == 0 && !ok_cut, "truncated status=COM rejected");
    auto [c_v1, ok_v1] = l.ingest_text_span(
        "[VERIFIED_LEDGER] key=TX_CUT attr=receipt value=RCPT_V1 version=1 status=COMMITTED\n", 100);
    auto [c_v2, ok_v2] = l.ingest_text_span(
        "[VERIFIED_LEDGER] key=TX_CUT attr=receipt value=RCPT_V2 version=2 status=COMMITTED\n", 200);
    CHECK(c_v1 == 1 && ok_v1 && c_v2 == 1 && ok_v2, "v1 and v2 commit cleanly after rejected truncation");
    auto v1 = l.lookup_version("TX_CUT", "receipt", 1);
    auto v2 = l.lookup_version("TX_CUT", "receipt", 2);
    CHECK(v1.has_value() && v1->status == "SUPERSEDED" && v2.has_value() && v2->status == "COMMITTED",
          "v1 cleanly transitions to SUPERSEDED on v2 commit");
  }

  std::printf("  [OK] test_verified_ledger_bind_chunk_boundary_truncation (S1_5242K_ledger_bind_p4 + status-cut + exhaustive prefix cuts)\n");
}

void test_deep_metal_ram_park_and_0bitdiff_rehydrate() {
  DeepMetalRamStore store(64ULL << 20);  // 64 MiB cap for unit test
  const int n_tok = 256;
  std::array<std::vector<float>, kNumFullVisits> k_in, v_in;
  std::array<const float*, kNumFullVisits> kp{}, vp{};
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    k_in[std::size_t(fi)].resize(std::size_t(n_tok) * kKvDim);
    v_in[std::size_t(fi)].resize(std::size_t(n_tok) * kKvDim);
    for (int i = 0; i < n_tok * kKvDim; ++i) {
      k_in[std::size_t(fi)][std::size_t(i)] = std::sin(float(fi * 1000 + i) * 0.017f);
      v_in[std::size_t(fi)][std::size_t(i)] = std::cos(float(fi * 1000 + i) * 0.013f);
    }
    kp[std::size_t(fi)] = k_in[std::size_t(fi)].data();
    vp[std::size_t(fi)] = v_in[std::size_t(fi)].data();
  }

  const int pid = store.park_page_f32(65536, n_tok, kp, vp, 0.55, 0.05, StorageAction::WarmHostRamPark, std::nullopt,
                                      false);
  CHECK(pid == 0, "park_page_f32 succeeded");

  std::vector<std::uint8_t> raw1, raw2;
  CHECK(store.rehydrate_page_q4(pid, raw1), "rehydrate #1 ok");
  CHECK(store.rehydrate_page_q4(pid, raw2), "rehydrate #2 ok");
  CHECK(raw1 == raw2 && raw1 == store.page(pid).q4_kv_payload, "0-bit-diff exact Q4_0 rehydration");

  std::array<std::vector<float>, kNumFullVisits> k_out, v_out;
  CHECK(store.rehydrate_page_f32(pid, k_out, v_out), "rehydrate f32 ok");
  CHECK(k_out[0].size() == std::size_t(n_tok) * kKvDim, "unpacked size");

  // Negative test: flip 1 bit in parked payload -> MUST fail closed!
  CHECK(store.corrupt_byte_for_test(pid, 1234), "corrupt byte");
  CHECK(!store.rehydrate_page_q4(pid, raw1), "corrupted page must fail CRC32C check");
  CHECK(!store.rehydrate_page_f32(pid, k_out, v_out), "corrupted f32 rehydrate must fail closed");

  // Cap test: tiny cap rejects parking cleanly
  DeepMetalRamStore tiny(1024);
  CHECK(tiny.park_page_f32(0, n_tok, kp, vp, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, false) == -1,
        "RAM cap must fail closed");
  // Populated-store upper-bound & fail-closed pre-mutation cap check verified with independent
  // global operator new/delete accounting (covers payload, centroids, ParkedPageRecord, pages_ vector
  // capacity, unique_token_ids, token_df_ & posting_list_ nodes/buckets/vector capacities).
  {
    const int n_pages_pop = 8;
    const int n_tok_pop = kDefaultMicroPageTokens;  // 256
    const std::size_t packed_sz = 2ULL * std::size_t(kNumFullVisits) * std::size_t(n_tok_pop) * std::size_t(kQ4RowBytes);
    const std::size_t cent_sz = std::size_t(n_tok_pop / kSubBlockTokens) * std::size_t(kNumFullVisits) * std::size_t(kKvDim);
    std::vector<std::uint8_t> packed_q4(packed_sz, 0x33);
    std::vector<std::uint16_t> cent_fp16(cent_sz, 0x3800);
    std::vector<std::vector<std::int32_t>> disjoint_ids(static_cast<std::size_t>(n_pages_pop));
    for (int p = 0; p < n_pages_pop; ++p) {
      disjoint_ids[std::size_t(p)].resize(static_cast<std::size_t>(n_tok_pop));
      for (int i = 0; i < n_tok_pop; ++i) disjoint_ids[std::size_t(p)][std::size_t(i)] = 100000 + p * n_tok_pop + i;
    }

    // (a) Full 8-page worst-case disjoint park under policy cap = 2048 * kElasticKvParkedBytesPerToken.
    const std::uint64_t policy_cap = std::uint64_t(n_pages_pop * n_tok_pop) * ingine::model::kElasticKvParkedBytesPerToken;
    DeepMetalRamStore pop_store(policy_cap);
    const std::int64_t live_before = g_live_new_bytes.load(std::memory_order_relaxed);
    for (int p = 0; p < n_pages_pop; ++p) {
      CHECK(pop_store.park_page_q4(std::int64_t(p) * n_tok_pop, n_tok_pop, packed_q4, cent_fp16, 0.5, 0.0,
                                   StorageAction::WarmHostRamPark, std::nullopt, false, &disjoint_ids[std::size_t(p)]) == p,
            "park worst-case 256-disjoint-token page within policy cap");
    }
    const std::int64_t live_delta = g_live_new_bytes.load(std::memory_order_relaxed) - live_before;
    CHECK(live_delta > 0, "operator new tracker observed real incremental allocations");
    CHECK(std::uint64_t(live_delta) <= pop_store.used_ram_bytes(),
          "store.used_ram_bytes() must conservatively upper-bound incremental live operator-new bytes");
    CHECK(pop_store.used_ram_bytes() <= policy_cap,
          "store.used_ram_bytes() must stay within admitted policy cap");
    CHECK(std::uint64_t(live_delta) <= policy_cap,
          "real incremental operator-new bytes must stay strictly within policy cap");

    const int dense_ctx = 65536;
    const int target_vram = ingine::model::elastic_vram_target_tokens(dense_ctx, 3072);
    const std::uint64_t est_total =
        ingine::model::estimate_elastic_ram_bytes(target_vram + int(pop_store.total_parked_tokens()), dense_ctx, 3072, false, 0);
    CHECK(est_total >= std::uint64_t(live_delta) + ingine::model::elastic_kv_compaction_scratch_bytes(dense_ctx, 3072, false),
          "estimate_elastic_ram_bytes must upper-bound real live store allocations + peak compaction scratch");

    // (b) Tight-cap pre-mutation refusal: cap holds 7 pages + raw page-8 payload/centroids/IDs,
    //     NOT page 8's retained hash/bucket/vector overhead. Page 8 MUST fail closed BEFORE mutation!
    const std::uint64_t raw_one_page =
        std::uint64_t(packed_sz) + std::uint64_t(cent_sz) * sizeof(std::uint16_t) +
        std::uint64_t(n_tok_pop) * sizeof(std::int32_t);
    DeepMetalRamStore probe7(policy_cap);
    for (int p = 0; p < 7; ++p) {
      CHECK(probe7.park_page_q4(std::int64_t(p) * n_tok_pop, n_tok_pop, packed_q4, cent_fp16, 0.5, 0.0,
                                StorageAction::WarmHostRamPark, std::nullopt, false, &disjoint_ids[std::size_t(p)]) == p,
            "probe 7 pages");
    }
    const std::uint64_t tight_cap = probe7.used_ram_bytes() + raw_one_page + 1024ULL;
    DeepMetalRamStore tight_store(tight_cap);
    const std::int64_t tight_live_before = g_live_new_bytes.load(std::memory_order_relaxed);
    for (int p = 0; p < 7; ++p) {
      CHECK(tight_store.park_page_q4(std::int64_t(p) * n_tok_pop, n_tok_pop, packed_q4, cent_fp16, 0.5, 0.0,
                                     StorageAction::WarmHostRamPark, std::nullopt, false, &disjoint_ids[std::size_t(p)]) == p,
            "first 7 pages must park within tight cap");
    }
    const std::uint64_t used_after_7 = tight_store.used_ram_bytes();
    const std::string digest_after_7 = tight_store.index_digest_sha256();
    const std::int64_t live_after_7_store = g_live_new_bytes.load(std::memory_order_relaxed) - tight_live_before - std::int64_t(digest_after_7.capacity() + 1);
    CHECK(std::uint64_t(live_after_7_store) <= used_after_7 && used_after_7 <= tight_cap,
          "7 parked pages stay strictly within tight cap under independent allocation accounting");
    const std::int64_t live_before_refuse = g_live_new_bytes.load(std::memory_order_relaxed);
    const int p8_rc = tight_store.park_page_q4(7LL * n_tok_pop, n_tok_pop, packed_q4, cent_fp16, 0.5, 0.0,
                                               StorageAction::WarmHostRamPark, std::nullopt, false, &disjoint_ids[7]);
    const std::int64_t live_after_refuse = g_live_new_bytes.load(std::memory_order_relaxed);
    CHECK(p8_rc == -1, "page 8 exceeding retained cap must be refused cleanly");
    CHECK(tight_store.page_count() == 7, "refused page 8 must not mutate page_count");
    CHECK(tight_store.total_parked_tokens() == 7 * n_tok_pop, "refused page 8 must not mutate total_parked_tokens");
    CHECK(tight_store.used_ram_bytes() == used_after_7, "refused page 8 must not mutate used_ram_bytes");
    CHECK(tight_store.index_digest_sha256() == digest_after_7, "refused page 8 must not mutate index digest");
    CHECK(live_after_refuse == live_before_refuse && std::uint64_t(live_after_7_store) <= tight_cap,
          "refused page 8 must leave live operator-new bytes unchanged and <= tight cap");

    // (c) Repeated-token single-key first-insert regression (256 x ID 42): verifies BOTH retained
    //     unique_token_ids capacity AND first-insert bucket-table allocation (initial bucket_count==1)
    //     are bounded under tight cap and never exceed cap when accepted.
    {
      const std::vector<std::int32_t> rep_ids(static_cast<std::size_t>(n_tok_pop), 42);
      // Probe exact retained usage on an unconstrained store first.
      DeepMetalRamStore rep_probe(policy_cap);
      const std::int64_t pb_live0 = g_live_new_bytes.load(std::memory_order_relaxed);
      CHECK(rep_probe.park_page_q4(0, n_tok_pop, packed_q4, cent_fp16, 0.5, 0.0, StorageAction::WarmHostRamPark,
                                   std::nullopt, false, &rep_ids) == 0,
            "repeated-token probe park");
      const std::int64_t pb_live_delta = g_live_new_bytes.load(std::memory_order_relaxed) - pb_live0;
      CHECK(std::uint64_t(pb_live_delta) <= rep_probe.used_ram_bytes(),
            "repeated-token probe live_new <= used_ram_bytes");

      // Sweep tight caps around the boundary: every cap that accepts MUST satisfy live_new <= used <= cap,
      // and every cap that refuses MUST leave page_count==0, used==0, live_delta==0.
      const std::uint64_t exact_used = rep_probe.used_ram_bytes();
      bool saw_refuse = false, saw_accept = false;
      const std::uint64_t caps[] = {2426211ULL, 2426212ULL, exact_used - 1, exact_used, exact_used + 512};
      for (std::uint64_t c : caps) {
        DeepMetalRamStore rs(c);
        const std::int64_t l0 = g_live_new_bytes.load(std::memory_order_relaxed);
        const int rc = rs.park_page_q4(0, n_tok_pop, packed_q4, cent_fp16, 0.5, 0.0, StorageAction::WarmHostRamPark,
                                       std::nullopt, false, &rep_ids);
        const std::int64_t l_delta = g_live_new_bytes.load(std::memory_order_relaxed) - l0;
        if (rc == 0) {
          saw_accept = true;
          CHECK(std::uint64_t(l_delta) <= rs.used_ram_bytes() && rs.used_ram_bytes() <= c,
                "accepted repeated-token page must keep live_new <= used <= cap");
        } else {
          saw_refuse = true;
          CHECK(rc == -1 && rs.page_count() == 0 && rs.used_ram_bytes() == 0 && l_delta == 0,
                "refused repeated-token page must not mutate store or leak heap");
        }
      }
      CHECK(saw_refuse && saw_accept, "repeated-token tight-cap sweep must exercise both clean refusal and bounded accept");
    }
    std::printf("  [OK] counted-alloc cap check: 8-page live_new=%lld B <= used=%llu B <= cap=%llu B; tight & repeated-token clean\n",
                static_cast<long long>(live_delta), static_cast<unsigned long long>(pop_store.used_ram_bytes()),
                static_cast<unsigned long long>(policy_cap));
  }

  std::printf("  [OK] test_deep_metal_ram_park_and_0bitdiff_rehydrate (0-bit-diff + 1-bit corruption + counted-alloc cap bound)\n");
}

void test_compaction_planner_and_5m_simulation() {
  const std::string req_sha = sha256_hex("sim_5m_request");
  const std::string mod_sha = sha256_hex("sim_model");
  const std::string tok_sha = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6";

  // 1. #880 homology guard MUST throw!
  CompactionPolicyConfig bad_cfg;
  bad_cfg.use_post_rope_homology = true;
  bool threw_880 = false;
  try {
    (void)plan_compaction_step(bad_cfg, 65536, {}, "c", req_sha, mod_sha, tok_sha, 65536);
  } catch (const std::invalid_argument&) {
    threw_880 = true;
  }
  CHECK(threw_880, "use_post_rope_homology=true must throw per #880");

  // 2. recent_tail < 1024 guard MUST throw!
  CompactionPolicyConfig bad_tail;
  bad_tail.recent_tail = 512;
  bool threw_tail = false;
  try {
    (void)plan_compaction_step(bad_tail, 65536, {}, "c", req_sha, mod_sha, tok_sha, 65536);
  } catch (const std::invalid_argument&) {
    threw_tail = true;
  }
  CHECK(threw_tail, "recent_tail < 1024 must throw");

  // 3. Commit-before-discard + missing measurement + unresolved rules (pure Arm3)
  std::vector<AgingPageInput> pages(5);
  // page 0: flat_irreducible + verified ledger -> FLAT_LEDGER_EVICT
  pages[0] = {0, 256, 512, 0.2, 0.3, true, true, true};
  // page 1: flat_irreducible + UNVERIFIED ledger -> UNRESOLVED_RETAIN_OR_PARK (NEVER evicted!)
  pages[1] = {1, 512, 768, 0.2, 0.3, true, false, true};
  // page 2: missing measurement -> UNRESOLVED_RETAIN_OR_PARK + NO receipt!
  pages[2] = {2, 768, 1024, 0.9, 0.9, false, false, false};
  // page 3: high thermal synthesis -> HOT_VRAM
  pages[3] = {3, 1024, 1280, 0.95, 0.95, false, false, true};
  // page 4: low thermal non-ledger page -> retained or parked (never dropped)
  pages[4] = {4, 1280, 1536, 0.1, 0.1, false, false, true};

  CompactionPolicyConfig cfg;
  cfg.arm = CompactionArm::ThermalLedgerDeepMetal;
  cfg.vram_target_tokens = 1344;  // allows 64 sinks + 1024 tail + 1 aging page (256 tok)
  cfg.hot_thermal_cutoff = 0.65;

  auto plan = plan_compaction_step(cfg, 65536, pages, "case_gate", req_sha, mod_sha, tok_sha, 65536);
  CHECK(plan.decisions[0].action == StorageAction::FlatLedgerEvict, "verified flat -> evict");
  CHECK(plan.decisions[1].action == StorageAction::UnresolvedRetainOrPark, "unverified flat -> NEVER evict");
  CHECK(plan.decisions[2].action == StorageAction::UnresolvedRetainOrPark && !plan.decisions[2].receipt.has_value(),
        "missing measurement -> park + no receipt");
  CHECK(plan.decisions[3].action == StorageAction::HotVram, "ridge -> HOT_VRAM");
  CHECK(plan.decisions[4].action == StorageAction::UnresolvedRetainOrPark &&
            plan.decisions[4].receipt.has_value() && !plan.decisions[4].receipt->routing_tag.has_value() &&
            plan.decisions[4].receipt->reason == "no_positive_finding",
        "no positive finding -> null tag + retain/park");

  // 4. Streaming 0 -> 5,000,000 token simulation verifying bounded VRAM across Arm1/Arm2/Arm3
  for (CompactionArm arm : {CompactionArm::Fifo, CompactionArm::H2oSnapKv, CompactionArm::ThermalLedgerDeepMetal}) {
    CompactionPolicyConfig sc;
    sc.arm = arm;
    sc.vram_max_tokens = 65536;
    sc.vram_target_tokens = 32768;
    std::int64_t logical_pos = 0;
    int active_len = 0;
    std::int64_t parked_toks = 0;
    std::int64_t ledger_toks = 0;
    int compactions = 0;
    while (logical_pos < 5000000) {
      const int chunk = int(std::min<std::int64_t>(32768, 5000000 - logical_pos));
      logical_pos += chunk;
      active_len += chunk;
      if (active_len > sc.vram_max_tokens) {
        const int aging_toks = active_len - sc.n_sinks - sc.recent_tail;
        const int n_pages = aging_toks / sc.micro_page_tokens;
        std::vector<AgingPageInput> ap(static_cast<std::size_t>(n_pages));
        for (int p = 0; p < n_pages; ++p) {
          ap[std::size_t(p)] = {p,
                                logical_pos - active_len + sc.n_sinks + p * sc.micro_page_tokens,
                                logical_pos - active_len + sc.n_sinks + (p + 1) * sc.micro_page_tokens,
                                0.1 + 0.8 * double((p * 37) % 100) / 100.0,
                                0.1 + 0.8 * double((p * 53) % 100) / 100.0,
                                (p % 20 == 0),
                                (p % 20 == 0),
                                true};
        }
        auto pl = plan_compaction_step(sc, active_len, ap, "sim5m", req_sha, mod_sha, tok_sha, logical_pos);
        CHECK(pl.active_tokens_after <= sc.vram_target_tokens, "active VRAM must stay <= vram_target_tokens");
        active_len = pl.active_tokens_after;
        parked_toks += std::int64_t(pl.parked_warm_pages + pl.unresolved_parked_pages) * sc.micro_page_tokens;
        ledger_toks += std::int64_t(pl.ledger_evicted_pages) * sc.micro_page_tokens;
        ++compactions;
      }
    }
    const auto fp = compute_memory_footprint(logical_pos, active_len, parked_toks, ledger_toks, ActiveKvFormat::FP8);
    CHECK(compactions >= 75 && compactions <= 160, "5M streaming performed bounded compaction cycles (75..160)");
    CHECK(fp.total_kv_vram_bytes < (2ULL << 30), "5M streaming active VRAM < 2 GiB");
    CHECK(fp.total_host_ram_bytes < kDefaultHostRamCapBytes, "5M streaming Host RAM < 128 GiB");
  }
  std::printf("  [OK] test_compaction_planner_and_5m_simulation (3 arms x 5M streaming verified)\n");
}

void test_rotational_baton_handoff() {
  RotationalBaton b;
  b.source_slot_id = 0;
  b.target_slot_id = 1;
  b.logical_pos = 5000000;
  b.active_len = 32768;
  b.full_active_offset = 5000000 - 32768;
  b.vram_fmt = ActiveKvFormat::FP8;
  b.ledger_digest_sha256 = sha256_hex("ledger_state");
  b.ram_index_digest_sha256 = sha256_hex("ram_index");
  b.k_full_active.assign(4096, 0x5Au);
  b.v_full_active.assign(4096, 0xA5u);
  b.k_ring_bytes.assign(2048, 0x33u);
  b.v_ring_bytes.assign(2048, 0xCCu);
  b.ring_pos_bytes.assign(512, 0x11u);
  b.conv_k_bytes.assign(256, 0x22u);
  b.conv_v_bytes.assign(256, 0x44u);
  b.conv_attn_bytes.assign(256, 0x66u);
  b.conv_mlp_bytes.assign(256, 0x88u);
  b.seal();
  CHECK(b.verify(), "baton seal verify");

  auto blob = b.serialize();
  auto restored = RotationalBaton::deserialize_and_verify(blob);
  CHECK(restored.has_value(), "baton deserialize ok");
  CHECK(restored->frame_sha256 == b.frame_sha256 && restored->payload_crc32c == b.payload_crc32c,
        "baton digest exact");
  CHECK(restored->k_full_active == b.k_full_active && restored->k_ring_bytes == b.k_ring_bytes &&
            restored->full_active_offset == b.full_active_offset,
        "baton 0-bit-diff payload");

  // Negative test: corrupt 1 bit -> deserialize_and_verify MUST fail closed!
  blob[blob.size() / 2] ^= 0x80u;
  CHECK(!RotationalBaton::deserialize_and_verify(blob).has_value(), "corrupted baton must fail closed");
  std::printf("  [OK] test_rotational_baton_handoff (0-bit-diff + 1-bit corruption fail-closed)\n");
}

void test_subblock_maxsim_and_norm_outlier_immunity() {
  // Verifies v2 fixes to DeepMetalRamStore:
  //   1. 256-tok pages store 4x64-tok sub-block centroids (n_sub_blocks == 4).
  //   2. With >= 16 background filler sub-blocks, a 10x-norm unrelated outlier page CANNOT beat a
  //      lower-norm aligned synthesis page (eliminates v1 raw dot-product norm hijacking!).
  //   3. A 64-tok dead-end span embedded in 192 filler tokens inside a 256-tok page STILL triggers
  //      max-over-sub-block #965 basin penalty (eliminates v1 4x page-average dilution!).
  DeepMetalRamStore ram(128ULL << 20);
  const int mp = kDefaultMicroPageTokens;  // 256

  auto make_256_page = [&](int active_sb, int dim_a, float val_a, int dim_b, float val_b, float bg_shift) {
    std::array<std::vector<float>, kNumFullVisits> kk, vv;
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      kk[std::size_t(fi)].assign(std::size_t(mp * kKvDim), 0.0f);
      vv[std::size_t(fi)].assign(std::size_t(mp * kKvDim), 0.1f);
      for (int t = 0; t < mp; ++t) {
        // Shared corpus anisotropy mean along dim 0 + tiny deterministic filler variation
        kk[std::size_t(fi)][std::size_t(t * kKvDim + 0)] = 4.0f + bg_shift;
        kk[std::size_t(fi)][std::size_t(t * kKvDim + 1)] = 0.15f * std::sin(float(t + fi));
        const int sb = t / kSubBlockTokens;
        if (sb == active_sb) {
          if (dim_a >= 0) kk[std::size_t(fi)][std::size_t(t * kKvDim + dim_a)] += val_a;
          if (dim_b >= 0) kk[std::size_t(fi)][std::size_t(t * kKvDim + dim_b)] += val_b;
        }
      }
    }
    return std::pair{kk, vv};
  };

  auto park_pair = [&](std::int64_t lstart, auto& kv_pair) {
    std::array<const float*, kNumFullVisits> pk{}, pv{};
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      pk[std::size_t(fi)] = kv_pair.first[std::size_t(fi)].data();
      pv[std::size_t(fi)] = kv_pair.second[std::size_t(fi)].data();
    }
    return ram.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, false);
  };

  // Park 10 routine filler 256-tok pages (40 background sub-blocks >= 16 triggers causal bg centering + RMS damping)
  for (int i = 0; i < 10; ++i) {
    auto f = make_256_page(-1, -1, 0.0f, -1, 0.0f, 0.02f * float(i - 5));
    const int pid = park_pair(std::int64_t(i) * mp, f);
    CHECK(pid >= 0 && ram.page(pid).n_sub_blocks == 4, "256-tok page has 4x64-tok sub-blocks");
  }

  // Park true synthesis page: 64-tok signal embedded in sub-block #2 along dim 30 (moderate norm = 2.0)
  auto syn = make_256_page(2, 30, 2.0f, -1, 0.0f, 0.0f);
  const int p_syn = park_pair(100000, syn);

  // Park extreme-norm unrelated outlier page: 10x norm along unrelated dim 90 + tiny bleed 0.3 along dim 30
  auto outlier = make_256_page(1, 30, 0.3f, 90, 20.0f, 0.0f);
  const int p_outlier = park_pair(200000, outlier);

  // Multi-token query: 3 generic boilerplate tokens along dim 0 + 1 sharp content token along dim 30
  std::array<std::vector<float>, kNumFullVisits> q_toks;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    q_toks[std::size_t(fi)].assign(std::size_t(4 * kQHeads * kHeadDim), 0.0f);
    for (int t = 0; t < 3; ++t) {
      for (int h = 0; h < 3; ++h) q_toks[std::size_t(fi)][std::size_t((t * kQHeads + h) * kHeadDim + 0)] = 1.0f;
    }
    for (int h = 0; h < 3; ++h) {
      q_toks[std::size_t(fi)][std::size_t((3 * kQHeads + h) * kHeadDim + 30)] = 2.0f;
    }
  }

  // 1. Sub-block MaxSim retrieval & norm outlier immunity (pure Arm3).
  auto hits_no_rep = ram.retrieve_top_k(q_toks, 4, 4, false);
  // Check norm outlier did NOT beat p_syn!
  int rank_syn = -1, rank_out = -1;
  for (int i = 0; i < int(hits_no_rep.size()); ++i) {
    if (hits_no_rep[std::size_t(i)].page_id == p_syn) rank_syn = i;
    if (hits_no_rep[std::size_t(i)].page_id == p_outlier) rank_out = i;
  }
  CHECK(rank_syn >= 0 && (rank_out < 0 || rank_syn < rank_out),
        "10x-norm unrelated outlier MUST NOT outrank aligned synthesis page");
  std::printf("  [OK] test_subblock_maxsim_and_norm_outlier_immunity (rank_syn=%d vs rank_out=%d)\n",
              rank_syn, rank_out);
}

void test_hybrid_kv_idf_retrieval() {
  // Verifies generic streaming causal token-IDF hybrid retrieval over 40 parked pages:
  //   - Exact multi-hop synthesis pages (matching rare query token IDs) beat 36 routine filler pages cleanly.
  DeepMetalRamStore ram(128ULL << 20);
  const int mp = kDefaultMicroPageTokens;
  std::array<std::vector<float>, kNumFullVisits> base_k, base_v;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    base_k[std::size_t(fi)].assign(std::size_t(mp * kKvDim), 0.0f);
    base_v[std::size_t(fi)].assign(std::size_t(mp * kKvDim), 0.1f);
    for (int t = 0; t < mp; ++t) base_k[std::size_t(fi)][std::size_t(t * kKvDim + 0)] = 3.0f;
  }
  auto park_with_toks = [&](std::int64_t lstart, const std::vector<std::int32_t>& toks) {
    std::array<const float*, kNumFullVisits> pk{}, pv{};
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      pk[std::size_t(fi)] = base_k[std::size_t(fi)].data();
      pv[std::size_t(fi)] = base_v[std::size_t(fi)].data();
    }
    return ram.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, false, &toks);
  };
  std::vector<std::int32_t> filler_toks = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
  for (int i = 0; i < 36; ++i) {
    auto ft = filler_toks;
    ft.push_back(1000 + i);
    CHECK(park_with_toks(std::int64_t(i) * mp, ft) >= 0, "park filler with toks");
  }
  const int p_match2 = park_with_toks(100000, {10, 11, 50001, 50002});
  const int p_match3 = park_with_toks(200000, {10, 11, 50001, 50002, 50003});

  std::array<std::vector<float>, kNumFullVisits> q_flat;
  for (int fi = 0; fi < kNumFullVisits; ++fi) q_flat[std::size_t(fi)].assign(std::size_t(kQHeads * kHeadDim), 0.1f);
  const std::vector<std::int32_t> q_ids = {10, 11, 50001, 50002, 50003};

  auto h3 = ram.retrieve_top_k(q_flat, 1, 2, false, &q_ids, 0.6);
  CHECK(h3[0].page_id == p_match3 && h3[1].page_id == p_match2,
        "Arm 3 hybrid IDF ranks 3-term match #1 and 2-term match #2 over 36 fillers");
  std::printf("  [OK] test_hybrid_kv_idf_retrieval (3-term #1, 2-term #2 over 36 fillers)\n");
}

void test_matched_ram_baselines_b1_b1b_b2() {
  // 1. B1_HostOffload_FIFO_Centroid: FIFO eviction into WarmHostRamPark (not EvictDiscard), no ledger eviction
  CompactionPolicyConfig cfg;
  cfg.arm = CompactionArm::HostOffloadFifoCentroid;
  cfg.n_sinks = 64;
  cfg.recent_tail = 1024;
  cfg.micro_page_tokens = 256;
  cfg.vram_target_tokens = 64 + 1024 + 2 * 256;  // keep newest 2 aging pages
  std::vector<AgingPageInput> pages(5);
  for (int i = 0; i < 5; ++i) {
    pages[std::size_t(i)] = {i, std::int64_t(64 + i * 256), std::int64_t(64 + (i + 1) * 256),
                             double(5 - i), double(5 - i), (i == 0), (i == 0), true};
  }
  auto p_b1 = plan_compaction_step(cfg, 64 + 5 * 256 + 1024, pages, "b1", "req", "mod", "tok", 10000);
  CHECK(p_b1.kept_hot_pages == 2 && p_b1.parked_warm_pages == 3 && p_b1.discarded_pages == 0,
        "B1 FIFO offload keeps newest 2 in VRAM and parks oldest 3 to Host RAM");
  CHECK(p_b1.decisions[0].action == StorageAction::WarmHostRamPark &&
            p_b1.decisions[4].action == StorageAction::HotVram,
        "B1 ignores thermal/ledger tags and parks oldest pages");

  // 2. B1b_Thermal_DeepMetal_NoLedger: Thermal retention active, ledger tag NOT flat-evicted
  cfg.arm = CompactionArm::ThermalDeepMetalNoLedger;
  cfg.hot_thermal_cutoff = 0.5;
  auto p_b1b = plan_compaction_step(cfg, 64 + 5 * 256 + 1024, pages, "b1b", "req", "mod", "tok", 10000);
  CHECK(p_b1b.ledger_evicted_pages == 0, "B1b NoLedger must not flat-evict ledger pages");
  CHECK(p_b1b.decisions[0].action == StorageAction::HotVram,
        "B1b retains highest-thermal page 0 in Hot VRAM even though it has a ledger tag");

  // 3. B2_TextChunk_BM25_RAG: Okapi BM25 ranking over parked text chunks (zero KV bytes!)
  DeepMetalRamStore bm25(1ULL << 26);
  for (int i = 0; i < 30; ++i) {
    std::vector<std::int32_t> chunk = {1, 2, 3, 4, 5, 100 + i};
    CHECK(bm25.park_text_chunk_bm25(std::int64_t(i) * 256, 256, chunk) == i, "park bm25 filler");
  }
  const int p_target = bm25.park_text_chunk_bm25(90000, 256, {1, 2, 88001, 88002, 88001, 88001});
  const int p_weak = bm25.park_text_chunk_bm25(91000, 256, {1, 2, 88001});
  CHECK(bm25.used_ram_bytes() < (1ULL << 20), "B2 BM25 text index uses <1 MiB (zero KV payload)");
  auto hits = bm25.retrieve_bm25_top_k({1, 2, 88001, 88002}, 2);
  CHECK(hits.size() == 2 && hits[0].page_id == p_target && hits[1].page_id == p_weak,
        "B2 Okapi BM25 ranks multi-term high-TF target #1 and partial match #2");
  std::printf("  [OK] test_matched_ram_baselines_b1_b1b_b2 (B1 FIFO-RAM, B1b NoLedger, B2 Okapi BM25)\n");
}

void test_v3_two_hop_rare_idf_bridge_and_coarse_shortlist() {
  DeepMetalRamStore ram(1ULL << 30);
  const int mp = kDefaultMicroPageTokens;
  std::array<std::vector<float>, kNumFullVisits> base_k, base_v;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    base_k[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.0f);
    base_v[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.0f);
    for (int t = 0; t < mp; ++t) base_k[std::size_t(fi)][std::size_t(t) * kKvDim + 0] = 2.0f;
  }
  auto park = [&](std::int64_t lstart, const std::vector<std::int32_t>& toks, float feat1, bool supp = false) {
    auto kk = base_k;
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      for (int t = 0; t < mp; ++t) kk[std::size_t(fi)][std::size_t(t) * kKvDim + 1] = feat1;
    }
    std::array<const float*, kNumFullVisits> pk{}, pv{};
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      pk[std::size_t(fi)] = kk[std::size_t(fi)].data();
      pv[std::size_t(fi)] = base_v[std::size_t(fi)].data();
    }
    return ram.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark,
                             std::nullopt, supp, &toks);
  };
  // 100 generic filler pages + 15 template distractor pages + 1 linked 2-hop chain (hop1 -> hop2)
  for (int i = 0; i < 100; ++i) {
    CHECK(park(std::int64_t(i) * mp, {10, 11, 12, 2000 + i}, 0.0f) >= 0, "park filler");
  }
  for (int d = 0; d < 15; ++d) {
    // Template distractors share query template token 700 + strong generic feature, NOT the rare bridge token 90002
    CHECK(park(std::int64_t(200 + d) * mp, {10, 11, 700, 701, 3000 + d}, 1.5f) >= 0, "park distractor");
  }
  const int p_hop1 = park(500000, {10, 11, 700, 90001, 90002}, 1.0f);  // contains Query Entity 90001 + rare Bridge 90002
  const int p_hop2 = park(600000, {10, 11, 90002, 90003}, 0.0f);       // contains ONLY Bridge 90002 + Answer 90003!
  const int p_supp = park(700000, {10, 11, 90001}, 3.0f, /*supp=*/true);

  std::array<std::vector<float>, kNumFullVisits> qv;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    qv[std::size_t(fi)].assign(std::size_t(kQHeads * kHeadDim), 0.0f);
    for (int h = 0; h < kQHeads; ++h) qv[std::size_t(fi)][std::size_t(h) * kHeadDim + 1] = 1.0f;
  }
  const std::vector<std::int32_t> q_ids = {700, 701, 90001};

  // Single-hop (v2 default) misses hop2 because 15 template distractors outscore hop2 on query tokens {700,701}
  RetrievalOptions opt_1hop;
  opt_1hop.two_hop_bridge = false;
  auto h1 = ram.retrieve_top_k_v3(qv, 1, 4, true, opt_1hop, &q_ids);
  bool h1_has_hop1 = false, h1_has_hop2 = false;
  for (const auto& h : h1) {
    if (h.page_id == p_hop1) h1_has_hop1 = true;
    if (h.page_id == p_hop2) h1_has_hop2 = true;
  }
  CHECK(h1_has_hop1 && !h1_has_hop2, "1-hop finds hop1 but misses hop2 behind template distractors");

  // v3 general 2-hop rare-IDF bridge pulls BOTH hop1 (pass 1) AND hop2 (pass 2) with coarse shortlist enabled!
  RetrievalOptions opt_2hop;
  opt_2hop.two_hop_bridge = true;
  opt_2hop.coarse_scan_threshold = 50;  // force Stage-1 inverted rare-IDF + coarse summary path on 118 pages
  opt_2hop.coarse_shortlist_k = 24;
  auto h2 = ram.retrieve_top_k_v3(qv, 1, 4, true, opt_2hop, &q_ids);
  bool h2_has_hop1 = false, h2_has_hop2 = false, h2_saw_pass2 = false;
  for (const auto& h : h2) {
    CHECK(h.page_id != p_supp, "taboo-suppressed page must be skipped");
    if (h.page_id == p_hop1) h2_has_hop1 = true;
    if (h.page_id == p_hop2) {
      h2_has_hop2 = true;
      h2_saw_pass2 = (h.hop_pass == 2);
    }
  }
  CHECK(h2_has_hop1 && h2_has_hop2 && h2_saw_pass2,
        "v3 2-hop rare-IDF bridge + Stage-1 coarse shortlist finds BOTH hop1 and hop2");

  // Trace helpers
  auto supps = ram.suppressed_logical_starts();
  CHECK(supps.size() == 1 && supps[0] == 700000, "suppressed_logical_starts exact");
  auto ov = ram.find_pages_overlapping(600050, 600120);
  CHECK(ov.size() == 1 && ov[0] == p_hop2, "find_pages_overlapping exact");
  std::printf("  [OK] test_v3_two_hop_rare_idf_bridge_and_coarse_shortlist (2-hop bridge + coarse stage-1 + trace)\n");
}

void test_v3_compilerkv_head_weights() {
  // CompilerKV (arXiv:2602.08686) O(1) per-head weight table flips retrieval away from template head 0 -> entity head 1.
  DeepMetalRamStore ram(1ULL << 29);
  const int mp = kDefaultMicroPageTokens;
  std::array<std::vector<float>, kNumFullVisits> zero_v;
  for (int fi = 0; fi < kNumFullVisits; ++fi) zero_v[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.0f);

  auto park_head_sig = [&](std::int64_t lstart, float h0_val, float h1_val) {
    std::array<std::vector<float>, kNumFullVisits> kk;
    std::array<const float*, kNumFullVisits> pk{}, pv{};
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      kk[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.0f);
      for (int t = 0; t < mp; ++t) {
        kk[std::size_t(fi)][std::size_t(t) * kKvDim + 0 * kHeadDim + 0] = h0_val;
        kk[std::size_t(fi)][std::size_t(t) * kKvDim + 1 * kHeadDim + 0] = h1_val;
      }
      pk[std::size_t(fi)] = kk[std::size_t(fi)].data();
      pv[std::size_t(fi)] = zero_v[std::size_t(fi)].data();
    }
    return ram.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, false);
  };
  for (int i = 0; i < 20; ++i) CHECK(park_head_sig(std::int64_t(i) * mp, 0.1f, 0.1f) >= 0, "bg");
  const int p_template = park_head_sig(100000, 6.0f, -2.0f);  // strong on template head 0, negative on entity head 1
  const int p_entity = park_head_sig(200000, -1.0f, 5.0f);    // negative on head 0, strong on entity head 1

  std::array<std::vector<float>, kNumFullVisits> qv;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    qv[std::size_t(fi)].assign(std::size_t(kQHeads * kHeadDim), 0.0f);
    for (int r = 0; r < 3; ++r) {
      qv[std::size_t(fi)][std::size_t(0 * 3 + r) * kHeadDim + 0] = 1.0f;
      qv[std::size_t(fi)][std::size_t(1 * 3 + r) * kHeadDim + 0] = 1.0f;
    }
  }
  RetrievalOptions opt_hw;
  opt_hw.idf_weight = 0.0;
  opt_hw.use_head_weights = true;
  opt_hw.head_weights.fill(0.0f);
  for (int fi = 0; fi < kNumFullVisits; ++fi) opt_hw.head_weights[std::size_t(fi * kKvHeads + 1)] = 1.0f;
  auto hits = ram.retrieve_top_k_v3(qv, 1, 2, false, opt_hw);
  CHECK(hits.size() == 2 && hits[0].page_id == p_entity && hits[1].page_id != p_entity,
        "CompilerKV O(1) retrieval-head weight table promotes entity head 1 over template head 0");
  (void)p_template;
  std::printf("  [OK] test_v3_compilerkv_head_weights (O(1) retrieval-head table lookup)\n");
}

// ---- Tier-3 NVMe cold-page spill ----
std::string spill_test_path(const char* tag) {
  return (std::filesystem::temp_directory_path() /
          ("ingine_thermal_kv_1021_spill_" + std::string(tag) + "_" + std::to_string(::getpid()) + ".bin"))
      .string();
}

// One deterministic 256-token page (distinct content per `seed`) as packed Q4_0 + FP16 sub-block centroids.
struct SpillTestPage {
  std::vector<std::uint8_t> packed;
  std::vector<std::uint16_t> cent;
  std::vector<std::int32_t> toks;
};

SpillTestPage make_spill_test_page(int seed) {
  const int mp = kDefaultMicroPageTokens;
  const int n_sub = mp / kSubBlockTokens;
  SpillTestPage pg;
  pg.packed.resize(2ULL * std::size_t(kNumFullVisits) * std::size_t(mp) * std::size_t(kQ4RowBytes));
  pg.cent.assign(std::size_t(n_sub) * std::size_t(kNumFullVisits) * std::size_t(kKvDim), 0);
  std::vector<float> row(static_cast<std::size_t>(kKvDim));
  const std::size_t half = pg.packed.size() / 2;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    for (int t = 0; t < mp; ++t) {
      for (int kv = 0; kv < 2; ++kv) {
        for (int c = 0; c < kKvDim; ++c) {
          row[std::size_t(c)] = std::sin(float(seed * 7919 + fi * 131 + t * 17 + c + kv * 3) * 0.011f) * (1.0f + 0.1f * float(seed % 5));
        }
        std::uint8_t* dst = pg.packed.data() + (kv ? half : 0) +
                            (std::size_t(fi) * std::size_t(mp) + std::size_t(t)) * std::size_t(kQ4RowBytes);
        pack_q4_0_row(row.data(), dst);
        if (kv == 0) {
          std::uint16_t* cdst = pg.cent.data() +
                                (std::size_t(t / kSubBlockTokens) * std::size_t(kNumFullVisits) + std::size_t(fi)) * kKvDim;
          if (t % kSubBlockTokens == 0) {
            for (int c = 0; c < kKvDim; ++c) cdst[c] = f32_to_fp16_bits(row[std::size_t(c)]);
          }
        }
      }
    }
  }
  for (int i = 0; i < 24; ++i) pg.toks.push_back(40000 + seed * 24 + i);
  pg.toks.push_back(7);
  pg.toks.push_back(8 + (seed % 3));
  return pg;
}

int park_spill_test_page(DeepMetalRamStore& store, const SpillTestPage& pg, int seed) {
  const std::optional<std::string> tag =
      (seed % 4 == 1) ? std::optional<std::string>("RIDGE_STEERABLE_long_routing_tag_on_heap") : std::nullopt;
  return store.park_page_q4(std::int64_t(seed) * kDefaultMicroPageTokens, kDefaultMicroPageTokens, pg.packed, pg.cent,
                            0.25 + 0.01 * seed, 0.0, StorageAction::WarmHostRamPark, tag, false, &pg.toks);
}

void test_nvme_spill_roundtrip_bit_identical_to_ram_store() {
  const int n_pages = 10;
  const std::uint64_t one_page_q4 =
      2ULL * std::uint64_t(kNumFullVisits) * std::uint64_t(kDefaultMicroPageTokens) * std::uint64_t(kQ4RowBytes);
  const std::string path = spill_test_path("roundtrip");
  std::vector<SpillTestPage> pages;
  for (int i = 0; i < n_pages; ++i) pages.push_back(make_spill_test_page(i));

  std::string digest_ram, digest_spill;
  {
    DeepMetalRamStore ram(256ULL << 20);
    DeepMetalRamStore spill(256ULL << 20);
    CHECK(!ram.nvme_spill_enabled() && ram.spilled_page_count() == 0 && ram.spilled_disk_bytes() == 0 &&
              ram.spill_rehydrated_pages() == 0 && ram.spill_crc_errors() == 0 && ram.spill_io_errors() == 0,
          "a store without spill reports no spill state");
    std::string err;
    CHECK(spill.configure_nvme_spill(path, one_page_q4 * 2ULL, /*unlink_on_close=*/true, &err) && err.empty(),
          "configure_nvme_spill ok");
    CHECK(spill.nvme_spill_enabled(), "spill enabled after configure");
    for (int i = 0; i < n_pages; ++i) {
      CHECK(park_spill_test_page(ram, pages[std::size_t(i)], i) == i, "park RAM-only page");
      CHECK(park_spill_test_page(spill, pages[std::size_t(i)], i) == i, "park spill-store page");
    }
    CHECK(spill.page_count() == std::size_t(n_pages) && spill.spilled_page_count() == std::size_t(n_pages - 2),
          "first two pages stay in RAM, the remaining eight spill");
    CHECK(spill.ram_q4_bytes() == one_page_q4 * 2ULL && spill.spilled_disk_bytes() == one_page_q4 * 8ULL,
          "exact RAM and disk payload byte counts");
    CHECK(ram.ram_q4_bytes() == one_page_q4 * std::uint64_t(n_pages), "RAM-only store holds every payload");
    CHECK(std::filesystem::file_size(path) == one_page_q4 * 8ULL, "spill file holds exactly the spilled payloads");
    CHECK(spill.total_parked_tokens() == ram.total_parked_tokens(), "same parked token count");

    for (int i = 0; i < n_pages; ++i) {
      const bool spilled = spill.page_is_spilled(i);
      CHECK(spilled == (i >= 2) && !ram.page_is_spilled(i), "page_is_spilled matches the RAM cap");
      CHECK(spill.page(i).q4_kv_payload.empty() == spilled, "a spilled page keeps no payload on the heap");
      CHECK(spill.page(i).payload_crc32c == ram.page(i).payload_crc32c, "same CRC32C recorded at park time");
      std::vector<std::uint8_t> a, b;
      CHECK(ram.rehydrate_page_q4(i, a) && spill.rehydrate_page_q4(i, b), "rehydrate from both stores");
      CHECK(a == b && a == pages[std::size_t(i)].packed, "spill round-trip is bit-identical to the RAM-only store");
      std::array<std::vector<float>, kNumFullVisits> ka, va, kb, vb;
      CHECK(ram.rehydrate_page_f32(i, ka, va) && spill.rehydrate_page_f32(i, kb, vb), "rehydrate f32 from both");
      for (int fi = 0; fi < kNumFullVisits; ++fi) {
        CHECK(ka[std::size_t(fi)].size() == kb[std::size_t(fi)].size() &&
                  std::memcmp(ka[std::size_t(fi)].data(), kb[std::size_t(fi)].data(),
                              ka[std::size_t(fi)].size() * sizeof(float)) == 0 &&
                  std::memcmp(va[std::size_t(fi)].data(), vb[std::size_t(fi)].data(),
                              va[std::size_t(fi)].size() * sizeof(float)) == 0,
              "unpacked FP32 K/V bit-identical with and without spill");
      }
    }
    CHECK(spill.spill_rehydrated_pages() == 16 && spill.spill_crc_errors() == 0 && spill.spill_io_errors() == 0,
          "8 spilled pages read back twice each, no CRC or I/O errors");

    // Retrieval reads only the RAM-resident index, so ranking and scores do not depend on where payloads live.
    std::array<std::vector<float>, kNumFullVisits> q;
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      q[std::size_t(fi)].resize(std::size_t(2 * kQHeads * kHeadDim));
      for (std::size_t i = 0; i < q[std::size_t(fi)].size(); ++i) {
        q[std::size_t(fi)][i] = std::cos(float(fi * 37 + int(i)) * 0.013f);
      }
    }
    const std::vector<std::int32_t> q_ids = {7, 40000 + 5 * 24, 40000 + 5 * 24 + 1};
    const auto ha = ram.retrieve_top_k(q, 2, 4, false, &q_ids, 0.6);
    const auto hb = spill.retrieve_top_k(q, 2, 4, false, &q_ids, 0.6);
    CHECK(ha.size() == hb.size() && !ha.empty(), "same hit count");
    for (std::size_t i = 0; i < ha.size(); ++i) {
      CHECK(ha[i].page_id == hb[i].page_id &&
                std::memcmp(&ha[i].final_score, &hb[i].final_score, sizeof(double)) == 0,
            "identical ranking and bit-identical scores with and without spill");
    }
    digest_ram = ram.index_digest_sha256();
    digest_spill = spill.index_digest_sha256();
    CHECK(digest_ram == digest_spill, "index digest does not depend on spill placement");

    // clear() keeps spill configured and reuses the file from offset 0.
    spill.clear();
    CHECK(spill.page_count() == 0 && spill.spilled_page_count() == 0 && spill.spilled_disk_bytes() == 0 &&
              spill.ram_q4_bytes() == 0 && std::filesystem::file_size(path) == 0,
          "clear() empties the spill file and counters");
    CHECK(park_spill_test_page(spill, pages[0], 0) == 0 && !spill.page_is_spilled(0), "store reusable after clear");
    CHECK(!spill.configure_nvme_spill(path, 0, true, &err) && !err.empty(),
          "spill cannot be reconfigured once pages are parked");
  }
  CHECK(!std::filesystem::exists(path), "spill file removed when the store is destroyed (unlink_on_close)");

  // Cap 0 spills every page; unlink_on_close=false leaves the file in place.
  {
    DeepMetalRamStore all_spill(256ULL << 20);
    CHECK(all_spill.configure_nvme_spill(path, 0, /*unlink_on_close=*/false), "configure cap 0");
    for (int i = 0; i < 3; ++i) CHECK(park_spill_test_page(all_spill, pages[std::size_t(i)], i) == i, "park");
    CHECK(all_spill.spilled_page_count() == 3 && all_spill.ram_q4_bytes() == 0, "cap 0 spills every page");
    std::vector<std::uint8_t> b;
    CHECK(all_spill.rehydrate_page_q4(1, b) && b == pages[1].packed, "cap-0 page round-trips");
  }
  CHECK(std::filesystem::exists(path) && std::filesystem::file_size(path) == one_page_q4 * 3ULL,
        "spill file kept when unlink_on_close is false");
  std::filesystem::remove(path);

  // Startup errors: an unopenable path is reported, never silently ignored.
  {
    DeepMetalRamStore bad(64ULL << 20);
    std::string err;
    const std::string missing_dir = "/nonexistent_ingine_spill_dir/spill.bin";
    CHECK(!bad.configure_nvme_spill(missing_dir, 0, true, &err) && err.find(missing_dir) != std::string::npos,
          "configure_nvme_spill reports the path that failed to open");
    CHECK(!bad.nvme_spill_enabled(), "failed configure leaves spill off");
    std::string perr;
    CHECK(!probe_nvme_spill_path(missing_dir, &perr) && perr.find(missing_dir) != std::string::npos,
          "probe_nvme_spill_path reports the path that failed");
    CHECK(!probe_nvme_spill_path("", &perr), "empty spill path rejected");
    CHECK(probe_nvme_spill_path(path, &perr) && !std::filesystem::exists(path),
          "probe succeeds on a writable path and removes the file it created");
    {
      std::ofstream keep(path, std::ios::binary);
      keep << "existing";
    }
    CHECK(probe_nvme_spill_path(path, &perr) && std::filesystem::file_size(path) == 8,
          "probe leaves an existing file and its size untouched");
    std::filesystem::remove(path);
  }
  std::printf("  [OK] test_nvme_spill_roundtrip_bit_identical_to_ram_store (10 pages, 8 spilled, payload/f32/ranking/digest identical)\n");
}

void test_nvme_spill_corruption_and_short_read_fail_closed() {
  const std::uint64_t one_page_q4 =
      2ULL * std::uint64_t(kNumFullVisits) * std::uint64_t(kDefaultMicroPageTokens) * std::uint64_t(kQ4RowBytes);
  const std::string path = spill_test_path("corrupt");
  {
    DeepMetalRamStore store(256ULL << 20);
    CHECK(store.configure_nvme_spill(path, one_page_q4, /*unlink_on_close=*/true), "configure");
    std::vector<SpillTestPage> pages;
    for (int i = 0; i < 6; ++i) {
      pages.push_back(make_spill_test_page(i));
      CHECK(park_spill_test_page(store, pages.back(), i) == i, "park");
    }
    CHECK(store.spilled_page_count() == 5, "pages 1..5 spilled");

    // (a) One flipped bit through the test hook.
    std::vector<std::uint8_t> out(3, 0xAB);
    std::array<std::vector<float>, kNumFullVisits> k, v;
    CHECK(store.corrupt_byte_for_test(2, 4096), "flip one bit of spilled page 2");
    CHECK(!store.rehydrate_page_q4(2, out) && out.empty(), "corrupted spilled page fails closed with no payload");
    CHECK(!store.rehydrate_page_f32(2, k, v), "f32 rehydration of a corrupted spilled page fails closed");
    CHECK(store.spill_crc_errors() == 2 && store.spill_io_errors() == 0, "both attempts counted as CRC errors");

    // (b) Corruption made behind the store's back, directly in the file (page 4 is the 4th spilled extent).
    {
      std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
      CHECK(bool(f), "open spill file externally");
      const std::streamoff off = std::streamoff(3 * one_page_q4 + 99);
      f.seekg(off);
      char c = 0;
      f.read(&c, 1);
      c = char(c ^ 0x40);
      f.seekp(off);
      f.write(&c, 1);
    }
    CHECK(!store.rehydrate_page_q4(4, out) && out.empty(), "external spill-file corruption is detected");
    CHECK(store.spill_crc_errors() == 3, "external corruption counted");

    // (c) Untouched pages (RAM page 0, spilled pages 1 and 3) still round-trip exactly.
    for (int i : {0, 1, 3}) {
      CHECK(store.rehydrate_page_q4(i, out) && out == pages[std::size_t(i)].packed, "intact page still exact");
    }

    // (d) Short read: the file loses the tail of the last spilled page.
    std::filesystem::resize_file(path, 5 * one_page_q4 - 1000);
    CHECK(!store.rehydrate_page_q4(5, out) && out.empty(), "short read of a truncated spill file fails closed");
    CHECK(!store.rehydrate_page_f32(5, k, v), "f32 rehydration of a truncated page fails closed");
    CHECK(store.spill_io_errors() == 2 && store.spill_crc_errors() == 3, "short reads counted as I/O errors");
    CHECK(store.rehydrate_page_q4(3, out) && out == pages[3].packed, "pages before the truncation still exact");
    CHECK(store.spill_rehydrated_pages() == 3, "only verified reads of spilled pages count as rehydrated");
  }
  CHECK(!std::filesystem::exists(path), "spill file removed");
  std::printf("  [OK] test_nvme_spill_corruption_and_short_read_fail_closed (bit flip, external edit, truncation)\n");
}

void test_nvme_spill_retained_heap_accounting() {
  const int n_tok = kDefaultMicroPageTokens;
  const std::size_t packed_sz = 2ULL * std::size_t(kNumFullVisits) * std::size_t(n_tok) * std::size_t(kQ4RowBytes);
  const std::size_t cent_sz = std::size_t(n_tok / kSubBlockTokens) * std::size_t(kNumFullVisits) * std::size_t(kKvDim);
  const std::vector<std::uint8_t> packed_q4(packed_sz, 0x33);
  const std::vector<std::uint16_t> cent_fp16(cent_sz, 0x3800);
  const int n_pages = 12;
  std::vector<std::vector<std::int32_t>> ids(static_cast<std::size_t>(n_pages));
  for (int p = 0; p < n_pages; ++p) {
    for (int i = 0; i < n_tok; ++i) ids[std::size_t(p)].push_back(200000 + p * n_tok + i);
  }
  auto park = [&](DeepMetalRamStore& st, int p) {
    return st.park_page_q4(std::int64_t(p) * n_tok, n_tok, packed_q4, cent_fp16, 0.5, 0.0,
                           StorageAction::WarmHostRamPark, std::nullopt, false, &ids[std::size_t(p)]);
  };
  const std::string path = spill_test_path("accounting");
  const std::uint64_t policy_cap = std::uint64_t(n_pages * n_tok) * ingine::model::kElasticKvParkedBytesPerToken;

  // (a) RAM-only reference for the same pages.
  DeepMetalRamStore ram_only(policy_cap);
  for (int p = 0; p < n_pages; ++p) CHECK(park(ram_only, p) == p, "RAM-only park");

  // (b) Spill store: retained bytes still upper-bound real heap growth, stay under the cap, and drop by the
  //     spilled payload (the extent index is the only spill-specific heap).
  {
    DeepMetalRamStore store(policy_cap);
    CHECK(store.configure_nvme_spill(path, std::uint64_t(packed_sz) * 3ULL, true), "configure 3-page RAM Q4 cap");
    const std::int64_t live0 = g_live_new_bytes.load(std::memory_order_relaxed);
    for (int p = 0; p < n_pages; ++p) {
      CHECK(park(store, p) == p, "spill-store park");
      const std::int64_t live = g_live_new_bytes.load(std::memory_order_relaxed) - live0;
      CHECK(std::uint64_t(live) <= store.used_ram_bytes() && store.used_ram_bytes() <= policy_cap,
            "after every park: live operator-new bytes <= used_ram_bytes <= cap with spill on");
    }
    CHECK(store.spilled_page_count() == std::size_t(n_pages - 3), "9 of 12 pages spilled");
    const std::uint64_t spilled_payload = std::uint64_t(packed_sz) * std::uint64_t(n_pages - 3);
    CHECK(store.used_ram_bytes() < ram_only.used_ram_bytes(), "spilled payloads are not charged to host RAM");
    CHECK(store.used_ram_bytes() + spilled_payload >= ram_only.used_ram_bytes(),
          "everything except the spilled payload is still charged");
    CHECK(store.used_ram_bytes() + spilled_payload - ram_only.used_ram_bytes() <= 4096,
          "spill adds only its small extent index to retained heap");
    CHECK(store.ram_q4_bytes() == std::uint64_t(packed_sz) * 3ULL, "RAM Q4 payload held at the cap");
    const std::uint64_t per_tok = store.used_ram_bytes() / std::uint64_t(n_pages * n_tok);
    CHECK(per_tok < ingine::model::kElasticKvQ4PayloadBytesPerToken, "retained bytes/token below the payload rate");
    // Policy estimate with spill still upper-bounds the real retained store.
    ingine::model::ElasticKvTuning tuning;
    tuning.nvme_spill = true;
    tuning.ram_q4_cap_bytes = std::uint64_t(packed_sz) * 3ULL;
    const int dense_ctx = 65536;
    const int target_vram = ingine::model::elastic_vram_target_tokens(dense_ctx, 3072);
    const std::uint64_t est_store = ingine::model::estimate_elastic_parked_store_bytes(
        target_vram + n_pages * n_tok, dense_ctx, 3072, 0, tuning);
    CHECK(est_store >= store.used_ram_bytes(), "spill-aware policy estimate upper-bounds the retained store");
  }
  CHECK(!std::filesystem::exists(path), "spill file removed");

  // (c) A host-RAM cap too small for the RAM-only store is enough once payloads spill.
  {
    const std::uint64_t small_cap = std::uint64_t(packed_sz) * 4ULL;
    DeepMetalRamStore ram_small(small_cap);
    int ram_parked = 0;
    while (ram_parked < n_pages && park(ram_small, ram_parked) == ram_parked) ++ram_parked;
    CHECK(ram_parked >= 1 && ram_parked < 4, "RAM-only store refuses once payloads exceed the host-RAM cap");
    DeepMetalRamStore spill_small(small_cap);
    CHECK(spill_small.configure_nvme_spill(path, std::uint64_t(packed_sz), true), "configure 1-page RAM Q4 cap");
    for (int p = 0; p < n_pages; ++p) CHECK(park(spill_small, p) == p, "all pages park under the same cap with spill");
    CHECK(spill_small.used_ram_bytes() <= small_cap, "retained bytes within the small cap");
  }

  // (d) Fail-closed before mutation with spill on. Sweep host-RAM caps between "nothing fits" and "all 12
  //     spilled pages fit": every park that is accepted keeps live <= used <= cap, and the first park that is
  //     refused leaves the store, the spill file and the heap exactly as they were.
  {
    DeepMetalRamStore probe(policy_cap);
    CHECK(probe.configure_nvme_spill(path, 0, true), "configure probe");
    for (int p = 0; p < n_pages; ++p) CHECK(park(probe, p) == p, "probe park");
    const std::uint64_t full_used = probe.used_ram_bytes();
    probe.clear();
    const std::string path2 = spill_test_path("accounting_tight");
    bool saw_partial_refusal = false, saw_all_accepted = false;
    const int n_caps = 48;
    for (int ci = 0; ci <= n_caps; ++ci) {
      const std::uint64_t cap = full_used * std::uint64_t(ci) / std::uint64_t(n_caps) + (ci == n_caps ? 65536ULL : 0ULL);
      DeepMetalRamStore tight(cap);
      CHECK(tight.configure_nvme_spill(path2, 0, true), "configure tight");
      const std::int64_t live0 = g_live_new_bytes.load(std::memory_order_relaxed);
      int parked = 0;
      for (; parked < n_pages; ++parked) {
        const std::uint64_t used_before = tight.used_ram_bytes();
        const std::string digest_before = tight.index_digest_sha256();
        const std::uint64_t disk_before = tight.spilled_disk_bytes();
        const auto size_before = std::filesystem::file_size(path2);
        const std::int64_t live_before = g_live_new_bytes.load(std::memory_order_relaxed);
        const int rc = park(tight, parked);
        const std::int64_t live_after = g_live_new_bytes.load(std::memory_order_relaxed);
        if (rc == parked) {
          CHECK(std::uint64_t(live_after - live0) <= tight.used_ram_bytes() + digest_before.capacity() + 1 &&
                    tight.used_ram_bytes() <= cap,
                "accepted spilled page keeps live <= used <= cap");
          continue;
        }
        CHECK(rc == -1, "a page over the retained cap is refused");
        CHECK(tight.page_count() == std::size_t(parked) && tight.used_ram_bytes() == used_before &&
                  tight.spilled_disk_bytes() == disk_before && tight.spilled_page_count() == std::size_t(parked) &&
                  tight.total_parked_tokens() == std::int64_t(parked) * n_tok,
              "refusal leaves store counters unchanged");
        CHECK(tight.index_digest_sha256() == digest_before && std::filesystem::file_size(path2) == size_before,
              "refusal leaves the index digest and the spill file unchanged");
        CHECK(live_after == live_before, "refusal leaves live heap unchanged");
        CHECK(tight.spill_io_errors() == 0, "a RAM-cap refusal is not an I/O error");
        if (parked > 0) saw_partial_refusal = true;
        break;
      }
      if (parked == n_pages) saw_all_accepted = true;
    }
    CHECK(saw_partial_refusal && saw_all_accepted,
          "cap sweep must exercise both a refusal on a populated spill store and full acceptance");
  }

  // (e) Flags-off path: a store that never configures spill, and one that configures then disables it, retain
  //     exactly the same bytes as each other for identical parks.
  {
    DeepMetalRamStore toggled(policy_cap);
    CHECK(toggled.configure_nvme_spill(path, 0, true), "configure");
    CHECK(toggled.configure_nvme_spill("", 0, true) && !toggled.nvme_spill_enabled(), "empty path turns spill off");
    CHECK(!std::filesystem::exists(path), "turning spill off removes the scratch file");
    for (int p = 0; p < n_pages; ++p) CHECK(park(toggled, p) == p, "park after disabling spill");
    CHECK(toggled.used_ram_bytes() == ram_only.used_ram_bytes() && toggled.spilled_page_count() == 0 &&
              toggled.ram_q4_bytes() == ram_only.ram_q4_bytes(),
          "spill off => retained-heap accounting identical to a store that never configured it");
  }
  std::printf("  [OK] test_nvme_spill_retained_heap_accounting (live_new <= used <= cap with spill; pre-mutation refusal; off == never configured)\n");
}

// Everything a failed park must leave untouched.
struct SpillStoreSnapshot {
  std::size_t pages, spilled_pages;
  std::uint64_t used_ram, spilled_disk, ram_q4;
  std::int64_t parked_tokens;
  std::string index_digest;
  bool operator==(const SpillStoreSnapshot& o) const {
    return pages == o.pages && spilled_pages == o.spilled_pages && used_ram == o.used_ram &&
           spilled_disk == o.spilled_disk && ram_q4 == o.ram_q4 && parked_tokens == o.parked_tokens &&
           index_digest == o.index_digest;
  }
};

SpillStoreSnapshot snapshot_spill_store(const DeepMetalRamStore& st) {
  return {st.page_count(),   st.spilled_page_count(),   st.used_ram_bytes(),      st.spilled_disk_bytes(),
          st.ram_q4_bytes(), st.total_parked_tokens(), st.index_digest_sha256()};
}

// park_page_q4 writes the payload before it changes any state, so a write that fails (device full, or cut
// short part-way through) must return -1, count one I/O error and leave the store and the heap as they were.
void test_nvme_spill_failed_write_leaves_store_unchanged() {
  const SpillTestPage p0 = make_spill_test_page(0), p1 = make_spill_test_page(1), p2 = make_spill_test_page(2);
  const std::uint64_t one_page_q4 = p0.packed.size();

  // (a) Every write fails with ENOSPC: /dev/full accepts open() and refuses every write.
  struct stat dev_full {};
  const bool have_dev_full = ::stat("/dev/full", &dev_full) == 0 && S_ISCHR(dev_full.st_mode);
  if (have_dev_full) {
    DeepMetalRamStore st(256ULL << 20);
    std::string err;
    CHECK(st.configure_nvme_spill("/dev/full", 0, /*unlink_on_close=*/false, &err), "configure spill on /dev/full");
    const SpillStoreSnapshot before = snapshot_spill_store(st);
    for (int attempt = 1; attempt <= 2; ++attempt) {
      const std::int64_t live_before = g_live_new_bytes.load(std::memory_order_relaxed);
      const int rc = park_spill_test_page(st, attempt == 1 ? p0 : p1, attempt - 1);
      const std::int64_t live_after = g_live_new_bytes.load(std::memory_order_relaxed);
      CHECK(rc == -1, "park on a full device is refused");
      CHECK(live_after == live_before, "refused park on a full device leaves the heap unchanged");
      CHECK(st.spill_io_errors() == std::uint64_t(attempt), "each failed spill write counts one I/O error");
      CHECK(snapshot_spill_store(st) == before, "failed spill write leaves pages, bytes and index digest unchanged");
    }
    CHECK(st.spill_crc_errors() == 0 && st.spill_rehydrated_pages() == 0, "a failed write is not a CRC error or a read");
  } else {
    std::printf("  [note] /dev/full is not a character device here; the ENOSPC case was not run\n");
  }

  // (b) The third write is cut short by RLIMIT_FSIZE (2.5 payloads): pwrite stores half the payload, then
  //     fails with EFBIG. The first two pages stay readable, and once the limit is lifted the same page
  //     parks and the store equals a RAM-only store holding the same three pages.
  const std::string path = spill_test_path("failed_write");
  {
    DeepMetalRamStore st(256ULL << 20), ram(256ULL << 20);
    CHECK(st.configure_nvme_spill(path, 0, /*unlink_on_close=*/true), "configure cap 0");
    CHECK(park_spill_test_page(st, p0, 0) == 0 && park_spill_test_page(st, p1, 1) == 1, "two pages spill");
    CHECK(park_spill_test_page(ram, p0, 0) == 0 && park_spill_test_page(ram, p1, 1) == 1 &&
              park_spill_test_page(ram, p2, 2) == 2,
          "RAM-only reference parks three pages");
    const SpillStoreSnapshot two_pages = snapshot_spill_store(st);

    struct rlimit old_limit {};
    CHECK(::getrlimit(RLIMIT_FSIZE, &old_limit) == 0, "getrlimit");
    struct rlimit cut = old_limit;
    cut.rlim_cur = rlim_t(one_page_q4 * 2ULL + one_page_q4 / 2ULL);
    // A write past RLIMIT_FSIZE raises SIGXFSZ, which terminates the process unless ignored.
    const auto old_handler = std::signal(SIGXFSZ, SIG_IGN);
    CHECK(::setrlimit(RLIMIT_FSIZE, &cut) == 0, "lower RLIMIT_FSIZE");
    const std::int64_t live_before = g_live_new_bytes.load(std::memory_order_relaxed);
    const int rc_cut = park_spill_test_page(st, p2, 2);
    const std::int64_t live_after = g_live_new_bytes.load(std::memory_order_relaxed);
    const bool restored = ::setrlimit(RLIMIT_FSIZE, &old_limit) == 0;
    std::signal(SIGXFSZ, old_handler);
    CHECK(restored, "restore RLIMIT_FSIZE");
    CHECK(rc_cut == -1, "park whose spill write is cut short is refused");
    CHECK(live_after == live_before, "partial spill write leaves the heap unchanged");
    CHECK(st.spill_io_errors() == 1, "partial spill write counts one I/O error");
    CHECK(snapshot_spill_store(st) == two_pages, "partial spill write leaves pages, bytes and index digest unchanged");
    CHECK(std::filesystem::file_size(path) == one_page_q4 * 2ULL + one_page_q4 / 2ULL,
          "the cut write reached the file: half of the third payload is on disk, unreferenced");

    std::vector<std::uint8_t> a, b;
    CHECK(st.rehydrate_page_q4(0, a) && a == p0.packed, "page 0 still reads back after the failed write");
    CHECK(st.rehydrate_page_q4(1, a) && a == p1.packed, "page 1 still reads back after the failed write");

    CHECK(park_spill_test_page(st, p2, 2) == 2, "the same page parks once the limit is lifted");
    CHECK(st.spilled_page_count() == 3 && st.spilled_disk_bytes() == one_page_q4 * 3ULL &&
              std::filesystem::file_size(path) == one_page_q4 * 3ULL,
          "the retried page overwrites the partial payload at the same offset");
    for (int i = 0; i < 3; ++i) {
      CHECK(st.rehydrate_page_q4(i, a) && ram.rehydrate_page_q4(i, b) && a == b,
            "after the retry every page is bit-identical to the RAM-only store");
    }
    CHECK(st.spill_crc_errors() == 0 && st.spill_io_errors() == 1, "no CRC error; the one I/O error stays counted");
    CHECK(st.index_digest_sha256() == ram.index_digest_sha256(), "index digest equals the RAM-only store's");
  }
  CHECK(!std::filesystem::exists(path), "spill file removed");
  std::printf("  [OK] test_nvme_spill_failed_write_leaves_store_unchanged (%s; RLIMIT_FSIZE partial write, then retry)\n",
              have_dev_full ? "/dev/full ENOSPC" : "ENOSPC case not run");
}

void test_exact_ngram_disambiguation_and_multi_target_coverage() {
  // Reproduces the dense look-alike 6-digit ledger failure mode:
  //   - Each record splits into two 3-digit BPE pieces: ['Record'(10), ' '(11), prefix, suffix, ':'(12), 'code='(13), c0, c1]
  //   - Look-alike distractor pages contain BOTH halves of a target ID on DIFFERENT rows (e.g. '002' inside an
  //     unrelated code and '996' inside Record 003996), giving identical unordered unigram IDF scores!
  //   - Exact ordered bigram/trigram scoring + greedy multi-target coverage must recover 1/1 on single-target
  //     look-alike queries AND 6/6 on 6-record queries under BOTH flat elastic-arm3 (top_k=8) and the
  //     v3 preset (top_k=4, pass1_k=3, min_idf_ratio=0.45, halo=1, max_rehydrate_pages=8), plus cross-page splits.
  DeepMetalRamStore ram(1ULL << 30);
  const int mp = kDefaultMicroPageTokens;
  std::array<std::vector<float>, kNumFullVisits> base_k, base_v;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    base_k[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.0f);
    base_v[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.0f);
    for (int t = 0; t < mp; ++t) base_k[std::size_t(fi)][std::size_t(t) * kKvDim + 0] = 1.0f;
  }
  auto park_toks = [&](std::int64_t lstart, const std::vector<std::int32_t>& toks, float bias_feat) {
    auto kk = base_k;
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      for (int t = 0; t < mp; ++t) kk[std::size_t(fi)][std::size_t(t) * kKvDim + 1] = bias_feat;
    }
    std::array<const float*, kNumFullVisits> pk{}, pv{};
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      pk[std::size_t(fi)] = kk[std::size_t(fi)].data();
      pv[std::size_t(fi)] = base_v[std::size_t(fi)].data();
    }
    return ram.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark,
                             std::nullopt, false, &toks);
  };

  constexpr std::int32_t kRec = 10, kSp = 11, kCol = 12, kCode = 13;
  // 80 background ledger pages sharing prefixes 100..107 and suffixes 500..579.
  for (int i = 0; i < 80; ++i) {
    std::vector<std::int32_t> toks;
    for (int r = 0; r < 6; ++r) {
      toks.insert(toks.end(), {kRec, kSp, 100 + (i % 8), 500 + ((i + r) % 80), kCol, kCode, 800 + i, 900 + r});
    }
    CHECK(park_toks(std::int64_t(i) * mp, toks, 0.1f) >= 0, "park ledger filler");
  }

  // 6 true target pages with prefixes 200..205 and suffixes 600..605, PLUS 6 adversarial look-alike pages
  // that contain BOTH tokens (e.g. 200 in an unrelated code and 600 in Record 299600) AND stronger KV bias!
  std::vector<int> true_pids;
  for (int k = 0; k < 6; ++k) {
    const std::int32_t pfx = 200 + k;
    const std::int32_t sfx = 600 + k;
    // Adversarial look-alike distractor page: higher KV bias (2.0 vs 0.2), has BOTH pfx and sfx non-adjacently!
    std::vector<std::int32_t> dist_toks = {
        kRec, kSp, 299, sfx, kCol, kCode, 888, pfx,  // sfx in Record 299xxx, pfx in code=888xxx
        kRec, kSp, pfx, 777, kCol, kCode, 889, 999,  // also shares (' ', pfx)!
    };
    CHECK(park_toks(std::int64_t(100 + k) * mp, dist_toks, 2.0f) >= 0, "park look-alike distractor");

    // True page: exact ordered trigram (kSp, pfx, sfx) and bigram (pfx, sfx), lower KV bias!
    std::vector<std::int32_t> true_toks = {
        kRec, kSp, 100, 501, kCol, kCode, 801, 901,
        kRec, kSp, pfx, sfx, kCol, kCode, 700 + k, 750 + k,
    };
    const int pid = park_toks(std::int64_t(200 + k * 4) * mp, true_toks, 0.2f);
    CHECK(pid >= 0, "park true target page");
    true_pids.push_back(pid);
  }

  // Also add a boundary-split pair: page P ends with (kSp, 301, 699) at the very last tokens, and P+1 starts with code!
  std::vector<std::int32_t> split_p(40, 100);
  split_p[37] = kSp;
  split_p[38] = 301;
  split_p[39] = 699;
  const int p_split0 = park_toks(std::int64_t(400) * mp, split_p, 0.1f);
  const int p_split1 = park_toks(std::int64_t(401) * mp, {kCol, kCode, 955, 956}, 0.1f);
  CHECK(p_split0 >= 0 && p_split1 >= 0, "park boundary-split pair");

  std::array<std::vector<float>, kNumFullVisits> qv;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    qv[std::size_t(fi)].assign(std::size_t(kQHeads * kHeadDim), 0.0f);
    for (int h = 0; h < kQHeads; ++h) qv[std::size_t(fi)][std::size_t(h) * kHeadDim + 1] = 1.0f;
  }

  // (a) Single-target look-alike test: legacy unigram IDF gets fooled by look-alike distractor, while
  //     exact_ngram_matching ranks the true page #1.
  const std::vector<std::int32_t> q_single = {kRec, kSp, 200, 600};
  {
    RetrievalOptions legacy;
    auto h_leg = ram.retrieve_top_k_v3(qv, 1, 1, false, legacy, &q_single);
    CHECK(h_leg.size() == 1 && h_leg[0].page_id != true_pids[0],
          "legacy unigram IDF is fooled by look-alike distractor with higher KV bias");

    RetrievalOptions fixed;
    fixed.exact_ngram_matching = true;
    fixed.exact_ngram_weight = 1.2;
    fixed.multi_target_coverage = true;
    auto h_fix = ram.retrieve_top_k_v3(qv, 1, 1, false, fixed, &q_single);
    CHECK(h_fix.size() == 1 && h_fix[0].page_id == true_pids[0],
          "exact n-gram disambiguation ranks true page #1 over look-alike distractor");

    // Under v3 preset (idf/df + min_idf_ratio=0.45), look-alike suffix-only distractor must be pruned
    // from Pass-1 so it cannot pollute VRAM alongside the exact target page.
    RetrievalOptions pre_single = fixed;
    pre_single.inverse_sqrt_df_selectivity = true;
    pre_single.idf_df_power = 1.0;
    pre_single.min_idf_ratio = 0.45;
    pre_single.two_hop_bridge = true;
    pre_single.two_hop_pass1_k = 3;
    pre_single.continuation_halo_pages = 1;
    pre_single.max_rehydrate_pages = 8;
    auto h_pre_s = ram.retrieve_top_k_v3(qv, 1, 4, false, pre_single, &q_single);
    CHECK(!h_pre_s.empty() && h_pre_s[0].page_id == true_pids[0], "v3 preset single-target ranks true page #1");
    for (const auto& h : h_pre_s) {
      CHECK(h.page_id != (true_pids[0] - 1),
            "v3 preset score-knee pruning drops look-alike distractor with zero exact n-gram match");
    }
  }

  // (b) 6-record multi-target test under BOTH flat elastic-arm3 (top_k=8) AND v3 preset (top_k=4, pass1_k=3,
  //     idf_df_power=1.0, min_idf_ratio=0.45, two_hop_bridge=true, halo=1, max_rehydrate_pages=8).
  std::vector<std::int32_t> q_multi6;
  for (int k = 0; k < 6; ++k) {
    q_multi6.insert(q_multi6.end(), {kRec, kSp, 200 + k, 600 + k});
  }
  auto count_found = [&](const std::vector<PageRetrievalHit>& hits) {
    int found = 0;
    for (int tp : true_pids) {
      for (const auto& h : hits) {
        if (h.page_id == tp) {
          ++found;
          break;
        }
      }
    }
    return found;
  };
  {
    RetrievalOptions flat_fixed;
    flat_fixed.exact_ngram_matching = true;
    flat_fixed.exact_ngram_weight = 1.2;
    flat_fixed.multi_target_coverage = true;
    auto h_flat = ram.retrieve_top_k_v3(qv, 1, 8, false, flat_fixed, &q_multi6);
    CHECK(count_found(h_flat) == 6, "flat elastic-arm3 recovers all 6/6 distinct target pages");

    RetrievalOptions preset_fixed;
    preset_fixed.inverse_sqrt_df_selectivity = true;
    preset_fixed.idf_df_power = 1.0;
    preset_fixed.min_idf_ratio = 0.45;
    preset_fixed.two_hop_bridge = true;
    preset_fixed.two_hop_pass1_k = 3;
    preset_fixed.continuation_halo_pages = 1;
    preset_fixed.max_rehydrate_pages = 8;
    preset_fixed.exact_ngram_matching = true;
    preset_fixed.exact_ngram_weight = 1.2;
    preset_fixed.multi_target_coverage = true;
    auto h_pre = ram.retrieve_top_k_v3(qv, 1, 4, false, preset_fixed, &q_multi6);
    CHECK(int(h_pre.size()) <= 8, "v3 preset respects max_rehydrate_pages=8 cap");
    CHECK(count_found(h_pre) == 6, "v3 preset recovers all 6/6 distinct target pages without pass1_k=3 truncation");
  }

  // (c) Boundary-split protection: near-end exact match pulls both P and P+1 even with halo=0.
  {
    const std::vector<std::int32_t> q_split = {kRec, kSp, 301, 699};
    RetrievalOptions split_opts;
    split_opts.exact_ngram_matching = true;
    split_opts.exact_ngram_weight = 1.2;
    split_opts.multi_target_coverage = true;
    auto h_sp = ram.retrieve_top_k_v3(qv, 1, 4, false, split_opts, &q_split);
    bool got0 = false, got1 = false;
    for (const auto& h : h_sp) {
      if (h.page_id == p_split0) got0 = true;
      if (h.page_id == p_split1) got1 = true;
    }
    CHECK(got0 && got1, "near-end exact n-gram match pulls both P and contiguous successor P+1");
  }

  // (d) Causal rare-bigram presence helper distinguishes real lookup queries from empty formatting footers.
  CHECK(ram.has_rare_exact_bigram_match(q_single), "real target query has rare exact bigram match");
  const std::vector<std::int32_t> q_footer = {99901, 99902, 99903, 99904};
  CHECK(!ram.has_rare_exact_bigram_match(q_footer), "unmatched formatting footer has no rare exact bigram match");
  std::printf("  [OK] test_exact_ngram_disambiguation_and_multi_target_coverage (1/1 look-alike, 6/6 flat+preset, boundary P+1)\n");
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path emit_dir;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--emit-cross-check-dir" && i + 1 < argc) {
      emit_dir = argv[++i];
    }
  }
  std::printf("Running #1021 Thermal KV Compaction CPU test suite...\n");
  test_crypto_and_crc32c();
  test_geometry_and_5m_footprint();
  test_fit_tap_alignment_and_thermal_calibration();
  test_q4_0_roundtrip();
  test_d_ge_1024_invariance_and_boundaries();
  test_thermal_route_983_contract(emit_dir);
  test_verified_ledger_commit_before_discard();
  test_verified_ledger_bind_chunk_boundary_truncation();
  test_deep_metal_ram_park_and_0bitdiff_rehydrate();
  test_compaction_planner_and_5m_simulation();
  test_rotational_baton_handoff();
  test_subblock_maxsim_and_norm_outlier_immunity();
  test_hybrid_kv_idf_retrieval();
  test_matched_ram_baselines_b1_b1b_b2();
  test_v3_two_hop_rare_idf_bridge_and_coarse_shortlist();
  test_v3_compilerkv_head_weights();
  test_nvme_spill_roundtrip_bit_identical_to_ram_store();
  test_nvme_spill_corruption_and_short_read_fail_closed();
  test_nvme_spill_retained_heap_accounting();
  test_nvme_spill_failed_write_leaves_store_unchanged();
  test_exact_ngram_disambiguation_and_multi_target_coverage();
  std::printf("thermal_kv_1021_cpu ok (21/21 suites PASSED)\n");
  return 0;
}
