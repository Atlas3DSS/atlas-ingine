// Pure-CPU unit & adversarial test suite for #1021 Thermal KV Compaction (256K -> 1M -> 2M -> 5M).
// Zero GPU required ($0 local verification). Optionally writes thermal_route_983.v1 evidence JSONs
// and #965 repulsor cross-check fixtures to `--emit-cross-check-dir <dir>` for byte-exact Python
// verification against thermal_route_983.py and cartridge_schema.py.
#include "model/thermal_kv_1021.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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
    pages.push_back({p, p * 256, (p + 1) * 256, is_ev ? 0.90 : 0.20, is_ev ? 0.85 : 0.18, 0.05, false, false, false, true});
  }
  const auto tscores = compute_normalized_thermal_scores(pages);
  std::vector<double> ev_s, fi_s;
  for (int p = 0; p < 10; ++p) {
    if (p == 2 || p == 6) ev_s.push_back(tscores[std::size_t(p)]);
    else fi_s.push_back(tscores[std::size_t(p)]);
  }
  CompactionPolicyConfig cfg;
  cfg.hot_thermal_cutoff = 0.65;
  calibrate_policy_cutoffs_fit_only(cfg, ev_s, fi_s, {0.04, 0.06}, {0.42, 0.48});
  CHECK(std::fabs(cfg.hot_thermal_cutoff - 0.65) > 0.02, "fit calibration must update hot_thermal_cutoff from fit data");
  CHECK(cfg.hot_thermal_cutoff > fi_s[0] && cfg.hot_thermal_cutoff < ev_s[0], "hot_thermal_cutoff separates filler & evidence");
  CHECK(cfg.basin_repulsion_cutoff > 0.1 && cfg.basin_repulsion_cutoff < 0.4, "basin_repulsion_cutoff separates benign & deadend");
  std::printf("  [OK] test_fit_tap_alignment_and_thermal_calibration (local_row=%d, hot_cut=%.4f, basin_cut=%.4f)\n",
              *r_in, cfg.hot_thermal_cutoff, cfg.basin_repulsion_cutoff);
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
      {"basin", false, true, false, StorageAction::RepulsorSuppressPark, "BASIN_REPULSION", "anti_cart", "classified"},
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
  std::printf("  [OK] test_deep_metal_ram_park_and_0bitdiff_rehydrate (0-bit-diff + 1-bit corruption fail-closed)\n");
}

void test_repulsor_965_and_matched_random_control(const std::filesystem::path& emit_dir) {
  // 1. Residual space d=2304 with forbidden coordinate d_2027 == 0.0
  std::vector<std::vector<double>> good_vecs(12, std::vector<double>(kHidden, 0.0));
  std::vector<std::vector<double>> bad_vecs(12, std::vector<double>(kHidden, 0.0));
  for (int i = 0; i < 12; ++i) {
    for (int c = 0; c < kHidden; ++c) {
      good_vecs[std::size_t(i)][std::size_t(c)] = 0.2 * std::sin(double(i * 13 + c) * 0.03);
      // Bad vectors share benign mean + strong 4-dim dead-end basin signal on coords [10..13] + poison on 2027!
      bad_vecs[std::size_t(i)][std::size_t(c)] = good_vecs[std::size_t(i)][std::size_t(c)];
    }
    bad_vecs[std::size_t(i)][10] += 5.0 * (1.0 + 0.1 * i);
    bad_vecs[std::size_t(i)][11] += -4.0 * (1.0 + 0.05 * i);
    bad_vecs[std::size_t(i)][12] += 3.0 * std::cos(double(i));
    bad_vecs[std::size_t(i)][13] += 2.5 * std::sin(double(i));
    bad_vecs[std::size_t(i)][kForbiddenCoord] = 999.0;  // MUST be strictly zeroed out in U_bad!
  }

  auto fitted = fit_repulsor_basis_fp64(good_vecs, bad_vecs, kHidden, 4, kForbiddenCoord, 41, "inkling_mlp_write_2304");
  CHECK(fitted.rank == 4, "fitted rank == 4");
  CHECK(fitted.verify_invariants(1e-10), "fitted residual basis invariants (orthonormal + d_2027==0 + sha256)");
  auto rand_ctrl = make_matched_random_basis_fp64(fitted, 20261128ULL);
  CHECK(rand_ctrl.rank == fitted.rank && rand_ctrl.hook_visit == fitted.hook_visit, "matched rank/visit");
  CHECK(rand_ctrl.verify_invariants(1e-10), "random control invariants (orthonormal + d_2027==0 + sha256)");

  // Test vector with strong dead-end component + non-zero forbidden coord 2027
  std::vector<float> h_orig(kHidden);
  for (int c = 0; c < kHidden; ++c) h_orig[std::size_t(c)] = float(good_vecs[0][std::size_t(c)]);
  h_orig[10] += 6.0f;
  h_orig[11] -= 4.5f;
  h_orig[12] += 3.5f;
  h_orig[kForbiddenCoord] = 123.456f;

  // Disabled (beta=0) MUST be bitwise identical to stock!
  std::vector<float> h_dis = h_orig;
  RepulsorBasis dis = fitted;
  dis.control_kind = RepulsorControlKind::Disabled;
  auto t_dis = apply_repulsor_f32(h_dis.data(), dis, 0.0);
  CHECK(std::memcmp(h_dis.data(), h_orig.data(), h_orig.size() * sizeof(float)) == 0,
        "disabled repulsor must be bitwise identical to stock");
  CHECK(t_dis.removed_norm_sq == 0.0, "disabled removed_norm_sq == 0");

  // Fitted vs matched random at beta = 1.0 and beta = 1.5
  std::vector<float> h_fit = h_orig;
  auto t_fit = apply_repulsor_f32(h_fit.data(), fitted, 1.0);
  std::vector<float> h_fit15 = h_orig;
  auto t_fit15 = apply_repulsor_f32(h_fit15.data(), fitted, 1.5);
  std::vector<float> h_rnd = h_orig;
  auto t_rnd = apply_repulsor_f32(h_rnd.data(), rand_ctrl, 1.0);

  // Fit-benign vector must lie in nullspace of U_bad (zero benign distortion!)
  std::vector<float> h_good_check(kHidden);
  for (int c = 0; c < kHidden; ++c) h_good_check[std::size_t(c)] = float(good_vecs[0][std::size_t(c)]);
  const double good_score = repulsor_unit_beta_score(h_good_check.data(), fitted);
  CHECK(good_score < 1e-10, "fitted contrastive nullspace must preserve benign fit vectors (< 1e-10)");

  CHECK(h_fit[kForbiddenCoord] == h_orig[kForbiddenCoord], "d_2027 MUST be bitwise untouched by fitted repulsor");
  CHECK(h_rnd[kForbiddenCoord] == h_orig[kForbiddenCoord], "d_2027 MUST be bitwise untouched by random control");
  // Exact analytical optimum for contrastive nullspace: ||d_perp||^2 / ||h - mu||^2 = 68.4713 / 134.6377 = 0.50856
  // (benign ||g0||^2 = 65.91 is preserved with <1e-10 distortion; random rank-4 baseline ~= 4/2303 = 0.0017, ~300x lift)
  CHECK(std::fabs(t_fit.unit_beta_score - 0.508559) < 0.005, "fitted unit_beta_score matches analytical optimum 0.5086");
  CHECK(t_fit.removed_energy_ratio > 0.50 && t_rnd.removed_energy_ratio < 0.05,
        "fitted beats matched random control decisively on dead-end basin");
  // Applied removed_energy_ratio includes beta^2 (platonica invariant!)
  CHECK(std::fabs(t_fit15.removed_energy_ratio - 2.25 * t_fit.removed_energy_ratio) < 1e-6,
        "applied removed_energy_ratio must scale with beta^2");

  // Separate KV-space d=1024 repulsor suppresses dead-end distractor in DeepMetalRamStore::retrieve_top_k
  std::vector<std::vector<double>> kv_good(8, std::vector<double>(kKvDim, 0.0));
  std::vector<std::vector<double>> kv_bad(8, std::vector<double>(kKvDim, 0.0));
  for (int i = 0; i < 8; ++i) {
    for (int c = 0; c < kKvDim; ++c) kv_good[std::size_t(i)][std::size_t(c)] = 0.05 * std::sin(double(i + c));
    kv_good[std::size_t(i)][20] = 2.0 + 0.1 * i;  // synthesis topic direction
    kv_bad[std::size_t(i)] = kv_good[std::size_t(i)];
    kv_bad[std::size_t(i)][50] = 6.0 + 0.2 * i;   // dead-end refuted basin direction
  }
  std::array<RepulsorBasis, kNumFullVisits> kv_fitted, kv_rand;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    kv_fitted[std::size_t(fi)] = fit_repulsor_basis_fp64(kv_good, kv_bad, kKvDim, 2, -1, fi,
                                                         "inkling_kv_centroid_1024_fi" + std::to_string(fi));
    CHECK(kv_fitted[std::size_t(fi)].verify_invariants(1e-10), "KV repulsor invariants");
    kv_rand[std::size_t(fi)] = make_matched_random_basis_fp64(kv_fitted[std::size_t(fi)], 102100ULL + std::uint64_t(fi));
  }

  DeepMetalRamStore ram(64ULL << 20);
  auto make_const_page = [&](float topic_w, float deadend_w) {
    std::array<std::vector<float>, kNumFullVisits> kk, vv;
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      kk[std::size_t(fi)].assign(std::size_t(64 * kKvDim), 0.0f);
      vv[std::size_t(fi)].assign(std::size_t(64 * kKvDim), 0.1f);
      for (int t = 0; t < 64; ++t) {
        kk[std::size_t(fi)][std::size_t(t * kKvDim + 20)] = topic_w;
        kk[std::size_t(fi)][std::size_t(t * kKvDim + 50)] = deadend_w;
      }
    }
    return std::pair{kk, vv};
  };
  auto [k_syn, v_syn] = make_const_page(2.0f, 0.0f);
  auto [k_trap, v_trap] = make_const_page(2.0f, 3.0f);  // shares topic + aligns with lexically tempted query dead-end dim!
  std::array<const float*, kNumFullVisits> pks{}, pvs{}, pkt{}, pvt{};
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    pks[std::size_t(fi)] = k_syn[std::size_t(fi)].data();
    pvs[std::size_t(fi)] = v_syn[std::size_t(fi)].data();
    pkt[std::size_t(fi)] = k_trap[std::size_t(fi)].data();
    pvt[std::size_t(fi)] = v_trap[std::size_t(fi)].data();
  }
  const int p_syn = ram.park_page_f32(10000, 64, pks, pvs, 0.8, 0.01, StorageAction::WarmHostRamPark, std::nullopt, false);
  const int p_trap = ram.park_page_f32(20000, 64, pkt, pvt, 0.8, 0.90, StorageAction::WarmHostRamPark, std::nullopt, false);

  std::array<std::vector<float>, kNumFullVisits> q_live;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    q_live[std::size_t(fi)].assign(std::size_t(kQHeads * kHeadDim), 0.0f);
    for (int h = 0; h < 3; ++h) {  // kv head 0 covers dims 0..127
      q_live[std::size_t(fi)][std::size_t(h * kHeadDim + 20)] = 1.0f;
      q_live[std::size_t(fi)][std::size_t(h * kHeadDim + 50)] = 1.5f;  // lexically tempted by dead-end (cos(q,trap)=1.0 > cos(q,syn)=0.55)!
    }
  }
  auto hits_arm3 = ram.retrieve_top_k(q_live, 1, 2, false, nullptr, 0.0, 0.0);
  auto hits_arm4 = ram.retrieve_top_k(q_live, 1, 2, false, &kv_fitted, 1.0, 2.0);
  auto hits_ctrl = ram.retrieve_top_k(q_live, 1, 2, false, &kv_rand, 1.0, 2.0);
  CHECK(hits_arm3[0].page_id == p_trap, "without repulsor, trap page falsely ranks #1");
  CHECK(hits_arm4[0].page_id == p_syn, "with fitted KV repulsor, true synthesis page ranks #1");
  CHECK(hits_ctrl[0].page_id == p_trap, "matched random control does not spuriously rescue trap");

  if (!emit_dir.empty()) {
    std::filesystem::create_directories(emit_dir);
    nlohmann::json j;
    j["dim"] = fitted.dim;
    j["rank"] = fitted.rank;
    j["forbidden_coord"] = fitted.forbidden_coord;
    j["beta"] = 1.5;
    j["mu_good"] = fitted.mu_good;
    j["u_bad"] = fitted.u_bad;
    j["h_orig"] = h_orig;
    j["h_fit15"] = h_fit15;
    j["unit_beta_score"] = t_fit15.unit_beta_score;
    j["removed_norm_sq"] = t_fit15.removed_norm_sq;
    j["centered_norm_sq"] = t_fit15.centered_norm_sq;
    j["removed_energy_ratio"] = t_fit15.removed_energy_ratio;
    std::ofstream f(emit_dir / "repulsor_965_crosscheck.json", std::ios::trunc);
    f << j.dump() << "\n";
  }

  std::printf("  [OK] test_repulsor_965_and_matched_random_control (fit_ratio=%.4f vs rnd_ratio=%.4f)\n",
              t_fit.removed_energy_ratio, t_rnd.removed_energy_ratio);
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

  // 3. Commit-before-discard + missing measurement + conflict rules
  std::vector<AgingPageInput> pages(6);
  // page 0: flat_irreducible + verified ledger -> FLAT_LEDGER_EVICT
  pages[0] = {0, 256, 512, 0.2, 0.3, 0.05, true, true, false, true};
  // page 1: flat_irreducible + UNVERIFIED ledger -> UNRESOLVED_RETAIN_OR_PARK (NEVER evicted!)
  pages[1] = {1, 512, 768, 0.2, 0.3, 0.05, true, false, false, true};
  // page 2: missing measurement -> UNRESOLVED_RETAIN_OR_PARK + NO receipt!
  pages[2] = {2, 768, 1024, 0.9, 0.9, 0.05, false, false, false, false};
  // page 3: high thermal synthesis -> HOT_VRAM
  pages[3] = {3, 1024, 1280, 0.95, 0.95, 0.05, false, false, false, true};
  // page 4: dead-end basin -> REPULSOR_SUPPRESS_PARK
  pages[4] = {4, 1280, 1536, 0.4, 0.4, 0.85, false, false, true, true};
  // page 5: conflicting (flat + dead-end) -> UNRESOLVED_RETAIN_OR_PARK with routing_tag=null
  pages[5] = {5, 1536, 1792, 0.3, 0.3, 0.85, true, true, true, true};

  CompactionPolicyConfig cfg;
  cfg.arm = CompactionArm::FullThermalRepulsor;
  cfg.vram_target_tokens = 2048;  // allows 4 sinks + 1024 tail + up to 3 pages
  cfg.hot_thermal_cutoff = 0.65;
  cfg.basin_repulsion_cutoff = 0.35;

  auto plan = plan_compaction_step(cfg, 65536, pages, "case_gate", req_sha, mod_sha, tok_sha, 65536);
  CHECK(plan.decisions[0].action == StorageAction::FlatLedgerEvict, "verified flat -> evict");
  CHECK(plan.decisions[1].action == StorageAction::UnresolvedRetainOrPark, "unverified flat -> NEVER evict");
  CHECK(plan.decisions[2].action == StorageAction::UnresolvedRetainOrPark && !plan.decisions[2].receipt.has_value(),
        "missing measurement -> park + no receipt");
  CHECK(plan.decisions[3].action == StorageAction::HotVram, "ridge -> HOT_VRAM");
  CHECK(plan.decisions[4].action == StorageAction::RepulsorSuppressPark, "basin -> REPULSOR_SUPPRESS_PARK");
  CHECK(plan.decisions[5].action == StorageAction::UnresolvedRetainOrPark &&
            plan.decisions[5].receipt.has_value() && !plan.decisions[5].receipt->routing_tag.has_value() &&
            plan.decisions[5].receipt->reason == "conflicting_findings",
        "conflicting findings -> null tag + retain/park");

  // 4. Streaming 0 -> 5,000,000 token simulation verifying bounded VRAM across all 4 arms
  for (CompactionArm arm : {CompactionArm::Fifo, CompactionArm::H2oSnapKv, CompactionArm::ThermalLedgerDeepMetal,
                            CompactionArm::FullThermalRepulsor}) {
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
                                (p % 25 == 0) ? 0.8 : 0.05,
                                (p % 20 == 0),
                                (p % 20 == 0),
                                (p % 25 == 0),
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
  std::printf("  [OK] test_compaction_planner_and_5m_simulation (4 arms x 5M streaming verified)\n");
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
  b.repulsor_basis_sha256 = sha256_hex("repulsor_basis");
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

  // Park diluted dead-end page: 192 filler tokens + 64 dead-end tokens in sub-block #3 along dim 30 + dim 60
  auto deadend = make_256_page(3, 30, 2.2f, 60, 4.0f, 0.0f);
  const int p_deadend = park_pair(300000, deadend);

  // Fit KV repulsor protecting filler/syn while repelling dead-end dim 60
  std::vector<std::vector<double>> g_kv(8, std::vector<double>(kKvDim, 0.0));
  std::vector<std::vector<double>> b_kv(8, std::vector<double>(kKvDim, 0.0));
  for (int i = 0; i < 8; ++i) {
    g_kv[std::size_t(i)][0] = 4.0 + 0.02 * i;
    g_kv[std::size_t(i)][30] = (i < 4) ? 2.0 : 0.0;
    b_kv[std::size_t(i)] = g_kv[std::size_t(i)];
    b_kv[std::size_t(i)][60] = 4.0 + 0.1 * i;
  }
  std::array<RepulsorBasis, kNumFullVisits> kv_fit, kv_rnd;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    kv_fit[std::size_t(fi)] = fit_repulsor_basis_fp64(g_kv, b_kv, kKvDim, 2, -1, fi, "sb_kv_fi" + std::to_string(fi));
    kv_rnd[std::size_t(fi)] = make_matched_random_basis_fp64(kv_fit[std::size_t(fi)], 99100ULL + fi);
  }

  // Multi-token query: 3 generic boilerplate tokens along dim 0 + 1 sharp content token along dim 30 (+ slight bleed dim 60)
  std::array<std::vector<float>, kNumFullVisits> q_toks;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    q_toks[std::size_t(fi)].assign(std::size_t(4 * kQHeads * kHeadDim), 0.0f);
    for (int t = 0; t < 3; ++t) {
      for (int h = 0; h < 3; ++h) q_toks[std::size_t(fi)][std::size_t((t * kQHeads + h) * kHeadDim + 0)] = 1.0f;
    }
    for (int h = 0; h < 3; ++h) {
      q_toks[std::size_t(fi)][std::size_t((3 * kQHeads + h) * kHeadDim + 30)] = 2.0f;
      q_toks[std::size_t(fi)][std::size_t((3 * kQHeads + h) * kHeadDim + 60)] = 0.5f;
    }
  }

  auto hits_no_rep = ram.retrieve_top_k(q_toks, 4, 4, false, nullptr, 0.0, 0.0);
  // Check norm outlier did NOT beat p_syn!
  int rank_syn = -1, rank_out = -1;
  for (int i = 0; i < int(hits_no_rep.size()); ++i) {
    if (hits_no_rep[std::size_t(i)].page_id == p_syn) rank_syn = i;
    if (hits_no_rep[std::size_t(i)].page_id == p_outlier) rank_out = i;
  }
  CHECK(rank_syn >= 0 && (rank_out < 0 || rank_syn < rank_out),
        "10x-norm unrelated outlier MUST NOT outrank aligned synthesis page");

  // Under Arm 4 fitted KV repulsor, embedded 64-tok dead-end sub-block is penalized and p_syn ranks #1!
  auto hits_arm4 = ram.retrieve_top_k(q_toks, 4, 4, false, &kv_fit, 1.0, 2.0);
  CHECK(hits_arm4[0].page_id == p_syn, "Arm 4 sub-block basin penalty suppresses embedded 64-tok dead-end -> p_syn #1");
  // Verify p_deadend actually incurred a large repulsor penalty despite being 75% filler!
  auto hits_all_arm4 = ram.retrieve_top_k(q_toks, 4, 16, false, &kv_fit, 1.0, 2.0);
  double pen_deadend = 0.0, pen_syn = 0.0;
  for (const auto& h : hits_all_arm4) {
    if (h.page_id == p_deadend) pen_deadend = h.repulsor_penalty;
    if (h.page_id == p_syn) pen_syn = h.repulsor_penalty;
  }
  CHECK(pen_deadend > 1.0 && pen_syn < 0.05, "64-tok dead-end sub-block penalty avoids 4x dilution while preserving p_syn");
  std::printf("  [OK] test_subblock_maxsim_and_norm_outlier_immunity (p_syn #1, pen_deadend=%.3f vs pen_syn=%.4f)\n",
              pen_deadend, pen_syn);
}

void test_hybrid_kv_idf_retrieval_and_repulsor() {
  // Verifies generic streaming causal token-IDF hybrid retrieval over 40 parked pages:
  //   - Exact multi-hop synthesis pages (matching rare query token IDs) beat 38 routine filler pages cleanly.
  //   - High-IDF-overlap dead-end trap is retrieved by Arm 3 & MatchedRandomControl, but suppressed by Arm 4!
  DeepMetalRamStore ram(128ULL << 20);
  const int mp = kDefaultMicroPageTokens;
  std::array<std::vector<float>, kNumFullVisits> base_k, base_v;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    base_k[std::size_t(fi)].assign(std::size_t(mp * kKvDim), 0.0f);
    base_v[std::size_t(fi)].assign(std::size_t(mp * kKvDim), 0.1f);
    for (int t = 0; t < mp; ++t) base_k[std::size_t(fi)][std::size_t(t * kKvDim + 0)] = 3.0f;
  }
  auto park_with_toks = [&](std::int64_t lstart, const std::vector<std::int32_t>& toks, float deadend_w) {
    auto kk = base_k;
    if (deadend_w != 0.0f) {
      for (int fi = 0; fi < kNumFullVisits; ++fi)
        for (int t = 0; t < 64; ++t) kk[std::size_t(fi)][std::size_t(t * kKvDim + 60)] = deadend_w;
    }
    std::array<const float*, kNumFullVisits> pk{}, pv{};
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      pk[std::size_t(fi)] = kk[std::size_t(fi)].data();
      pv[std::size_t(fi)] = base_v[std::size_t(fi)].data();
    }
    return ram.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, false, &toks);
  };
  std::vector<std::int32_t> filler_toks = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
  for (int i = 0; i < 36; ++i) {
    auto ft = filler_toks;
    ft.push_back(1000 + i);
    CHECK(park_with_toks(std::int64_t(i) * mp, ft, 0.0f) >= 0, "park filler with toks");
  }
  const int p_surv = park_with_toks(100000, {10, 11, 50001, 50002}, 0.0f);
  const int p_trap = park_with_toks(200000, {10, 11, 50001, 50002, 50003}, 5.0f);  // even higher IDF overlap + dead-end KV!

  std::vector<std::vector<double>> g_kv(8, std::vector<double>(kKvDim, 0.0));
  std::vector<std::vector<double>> b_kv(8, std::vector<double>(kKvDim, 0.0));
  for (int i = 0; i < 8; ++i) {
    g_kv[std::size_t(i)][0] = 3.0 + 0.01 * i;
    b_kv[std::size_t(i)] = g_kv[std::size_t(i)];
    b_kv[std::size_t(i)][60] = 5.0 + 0.1 * i;
  }
  std::array<RepulsorBasis, kNumFullVisits> kv_fit, kv_rnd;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    kv_fit[std::size_t(fi)] = fit_repulsor_basis_fp64(g_kv, b_kv, kKvDim, 2, -1, fi, "idf_kv_fi" + std::to_string(fi));
    kv_rnd[std::size_t(fi)] = make_matched_random_basis_fp64(kv_fit[std::size_t(fi)], 77200ULL + fi);
  }
  std::array<std::vector<float>, kNumFullVisits> q_flat;
  for (int fi = 0; fi < kNumFullVisits; ++fi) q_flat[std::size_t(fi)].assign(std::size_t(kQHeads * kHeadDim), 0.1f);
  const std::vector<std::int32_t> q_ids = {10, 11, 50001, 50002, 50003};

  auto h3 = ram.retrieve_top_k(q_flat, 1, 2, false, nullptr, 0.0, 0.0, &q_ids, 0.6);
  auto h4 = ram.retrieve_top_k(q_flat, 1, 2, false, &kv_fit, 1.0, 2.0, &q_ids, 0.6);
  auto hc = ram.retrieve_top_k(q_flat, 1, 2, false, &kv_rnd, 1.0, 2.0, &q_ids, 0.6);
  CHECK(h3[0].page_id == p_trap && h3[1].page_id == p_surv, "Arm 3 hybrid IDF retrieves trap #1 and survivor #2");
  CHECK(h4[0].page_id == p_surv, "Arm 4 fitted KV repulsor penalizes high-IDF trap -> survivor ranks #1");
  CHECK(hc[0].page_id == p_trap, "Matched random control still ranks trap #1");
  std::printf("  [OK] test_hybrid_kv_idf_retrieval_and_repulsor (Arm4 survivor #1 vs Arm3/Ctrl trap #1)\n");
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
                             double(5 - i), double(5 - i), 0.0, (i == 0), (i == 0), false, true};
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
    return ram.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0,
                             supp ? StorageAction::RepulsorSuppressPark : StorageAction::WarmHostRamPark,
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
  auto h1 = ram.retrieve_top_k_v3(qv, 1, 4, true, opt_1hop, nullptr, 0.0, 0.0, &q_ids);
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
  auto h2 = ram.retrieve_top_k_v3(qv, 1, 4, true, opt_2hop, nullptr, 0.0, 0.0, &q_ids);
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

void test_series_c_continuation_halo_and_rare_idf_selectivity() {
  // Verify: (1) inverse_sqrt_df_selectivity prevents 40 sibling distractors (high df template tokens)
  // from drowning a rare-entity page (df=2); (2) contiguous P -> P+1 continuation halo works even when
  // P and P+1 were parked out-of-order across separate compactions (logical_start_to_page_id_ lookup),
  // deduplicates, respects max_rehydrate_pages, and never pulls non-contiguous pages; (3) RetrievalStats
  // accurately reports exact vs coarse shortlist path.
  DeepMetalRamStore ram(2ULL << 30);
  const int mp = kDefaultMicroPageTokens;
  std::array<std::vector<float>, kNumFullVisits> zero_k, zero_v;
  std::array<const float*, kNumFullVisits> pk{}, pv{};
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    zero_k[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.05f);
    zero_v[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.0f);
    pk[std::size_t(fi)] = zero_k[std::size_t(fi)].data();
    pv[std::size_t(fi)] = zero_v[std::size_t(fi)].data();
  }
  auto park_toks = [&](std::int64_t lstart, const std::vector<std::int32_t>& toks) {
    return ram.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, false, &toks);
  };

  // 160 neutral filler pages so corpus N is realistic
  for (int i = 0; i < 160; ++i) {
    std::vector<std::int32_t> ft = {1000 + (i % 16), 2000 + (i % 16)};
    CHECK(park_toks(64LL + std::int64_t(i) * mp, ft) >= 0, "filler");
  }
  // 40 sibling distractors sharing 12 template tokens (5001..5012)
  std::vector<std::int32_t> tpl = {5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008, 5009, 5010, 5011, 5012};
  for (int s = 0; s < 40; ++s) {
    std::vector<std::int32_t> dt = tpl;
    dt.push_back(70000 + s);
    CHECK(park_toks(64LL + std::int64_t(300 + s * 2) * mp, dt) >= 0, "sibling");
  }
  // Target page P at logical_start = 64 + 500*256 has only 2 template tokens + 1 rare query entity (99001, df=1).
  // Park its chronological continuation P+1 (logical_start = 64 + 501*256) LATER after another unrelated page
  // to prove out-of-order thermal parking still resolves P -> P+1 via logical_start_to_page_id_!
  const std::int64_t ls_p = 64LL + 500LL * mp;
  const std::int64_t ls_p1 = ls_p + mp;
  const int pid_p = park_toks(ls_p, {5001, 5002, 99001});
  CHECK(park_toks(64LL + 600LL * mp, {1001, 2001}) >= 0, "intervening page");
  const int pid_p1 = park_toks(ls_p1, {88888, 1002});  // code-bearing tail with zero query lexical overlap!
  CHECK(pid_p >= 0 && pid_p1 == pid_p + 2, "P+1 intentionally parked out-of-order (page_id != pid_p + 1)");

  std::array<std::vector<float>, kNumFullVisits> qv;
  for (int fi = 0; fi < kNumFullVisits; ++fi) qv[std::size_t(fi)].assign(std::size_t(kQHeads * kHeadDim), 0.05f);
  std::vector<std::int32_t> q_ids = tpl;
  q_ids.push_back(99001);

  RetrievalOptions opt_c;
  opt_c.idf_weight = 0.6;
  opt_c.inverse_sqrt_df_selectivity = true;
  opt_c.continuation_halo_pages = 1;
  opt_c.max_rehydrate_pages = 8;
  opt_c.coarse_scan_threshold = 100;  // force coarse shortlist path on ~203 pages
  RetrievalStats st{};
  auto hits = ram.retrieve_top_k_v3(qv, 1, 4, false, opt_c, nullptr, 0.0, 0.0, &q_ids, &st);
  CHECK(st.used_coarse_shortlist, "coarse shortlist flag reported in RetrievalStats");
  CHECK(st.primary_hits == 4 && int(hits.size()) <= 8, "primary=4 and hard cap<=8 respected");
  CHECK(hits[0].page_id == pid_p, "rare-entity page P ranked #1 above 40 sibling distractors under inverse_sqrt_df");
  bool found_p1 = false;
  for (const auto& h : hits) {
    if (h.page_id == pid_p1 && h.hop_pass == 3) found_p1 = true;
  }
  CHECK(found_p1, "out-of-order chronological continuation page P+1 appended with hop_pass=3");

  // Also verify Build 2 refinements: idf_df_power=1.0 (IDF/df) + min_idf_ratio=0.45 prunes all 40 sibling
  // distractors (primary_hits == 1 instead of 4!), AND active_gap_next_starts pulls a parked P+1 tail for a
  // kept-hot Active-VRAM page strictly inside max_rehydrate_pages=8.
  const std::int64_t ls_hot_tail = 64LL + 701LL * mp;
  const int pid_hot_tail = park_toks(ls_hot_tail, {77777, 1003});
  CHECK(pid_hot_tail >= 0, "park hot-VRAM successor page");
  RetrievalOptions opt_b2 = opt_c;
  opt_b2.idf_df_power = 1.0;
  opt_b2.min_idf_ratio = 0.45;
  opt_b2.two_hop_bridge = true;
  opt_b2.two_hop_pass1_k = 3;
  RetrievalStats st_b2{};
  std::vector<std::int64_t> active_gaps = {ls_hot_tail};
  auto hits_b2 = ram.retrieve_top_k_v3(qv, 1, 4, false, opt_b2, nullptr, 0.0, 0.0, &q_ids, &st_b2, &active_gaps);
  CHECK(st_b2.primary_hits == 1, "min_idf_ratio=0.45 + IDF/df prunes all 40 sibling distractors down to 1 true hit");
  bool found_b2_p = false, found_b2_p1 = false, found_b2_hot_tail = false;
  for (const auto& h : hits_b2) {
    if (h.page_id == pid_p) found_b2_p = true;
    if (h.page_id == pid_p1 && h.hop_pass == 3) found_b2_p1 = true;
    if (h.page_id == pid_hot_tail && h.hop_pass == 3) found_b2_hot_tail = true;
  }
  CHECK(found_b2_p && found_b2_p1 && found_b2_hot_tail && int(hits_b2.size()) == 3,
        "exact 3 pages returned (true P + P+1 + active-VRAM gap P+1), zero sibling distractors");
  // Verify Build 3 priority invariant: under a tight cap (max_rehydrate_pages=2), primary hit P's own
  // continuation P+1 MUST win ahead of active_gap_next_starts so active gaps can never starve P+1.
  RetrievalOptions opt_b3 = opt_b2;
  opt_b3.max_rehydrate_pages = 2;
  RetrievalStats st_b3{};
  auto hits_b3 = ram.retrieve_top_k_v3(qv, 1, 4, false, opt_b3, nullptr, 0.0, 0.0, &q_ids, &st_b3, &active_gaps);
  CHECK(int(hits_b3.size()) == 2 && hits_b3[0].page_id == pid_p && hits_b3[1].page_id == pid_p1,
        "primary P+1 strictly prioritized ahead of active_gap_next_starts under tight max_rehydrate_pages");
  std::printf("  [OK] test_series_c_continuation_halo_and_rare_idf_selectivity (IDF/df + knee pruning + P+1 priority + active-gap + coarse stats)\n");
}

void test_v4_nvme_spill_and_oasis_softq_scorer() {
  // 1. Tier-3 NVMe cold-page spill: caps RAM Q4 payload to 2 pages, spills 8 more pages to disk,
  //    proves 0-bit-diff pread rehydration + fail-closed CRC32C on 1-bit disk corruption.
  const std::string spill_path = "/tmp/test_thermal_kv_1021_v4_spill.bin";
  DeepMetalRamStore store(64ULL << 20);
  const int mp = kDefaultMicroPageTokens;
  const std::uint64_t one_page_q4 = 2ULL * kNumFullVisits * std::uint64_t(mp) * kQ4RowBytes;
  CHECK(store.configure_nvme_spill(spill_path, one_page_q4 * 2ULL, /*unlink_on_close=*/true),
        "configure_nvme_spill ok");

  std::array<std::vector<float>, kNumFullVisits> base_k, base_v;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    base_k[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.0f);
    base_v[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.25f);
    for (int t = 0; t < mp; ++t) base_k[std::size_t(fi)][std::size_t(t) * kKvDim + 0] = 2.0f;
  }
  auto park_page = [&](std::int64_t lstart, float spread_amp, float dir_val) {
    auto kk = base_k;
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      for (int t = 0; t < mp; ++t) {
        kk[std::size_t(fi)][std::size_t(t) * kKvDim + 5] = dir_val;
        // Inject sharp alternating token spread inside sub-block 0 so centroid cancels but OasisKV radius is high!
        if (t < kSubBlockTokens && spread_amp > 0.0f) {
          const float sgn = (t % 2 == 0) ? 1.0f : -1.0f;
          kk[std::size_t(fi)][std::size_t(t) * kKvDim + 12] = sgn * spread_amp;
        }
      }
    }
    std::array<const float*, kNumFullVisits> pk{}, pv{};
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      pk[std::size_t(fi)] = kk[std::size_t(fi)].data();
      pv[std::size_t(fi)] = base_v[std::size_t(fi)].data();
    }
    return store.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, false);
  };

  for (int i = 0; i < 8; ++i) {
    CHECK(park_page(std::int64_t(i) * mp, 0.05f, 0.5f) >= 0, "park filler");
  }
  const int p_flat = park_page(100000, 0.01f, 0.6f);       // low intra-block spread
  const int p_high_rad = park_page(200000, 6.0f, 0.55f);   // high intra-block spread (gold needle canceled in mean!)
  CHECK(store.page_count() == 10, "10 pages parked");
  CHECK(store.spilled_page_count() == 8 && store.ram_q4_bytes() == one_page_q4 * 2ULL,
        "exact 2 pages in RAM Q4, 8 spilled to Tier-3 NVMe");
  CHECK(store.spilled_disk_bytes() == one_page_q4 * 8ULL, "exact spilled disk byte count");

  // Rehydrate a spilled page and verify exact CRC32C + non-empty payload
  std::vector<std::uint8_t> raw_ok;
  CHECK(store.rehydrate_page_q4(p_high_rad, raw_ok) && raw_ok.size() == one_page_q4,
        "spilled NVMe page rehydrates cleanly with CRC32C");

  // Query along dim 5 + dim 12 (slight edge to p_flat on centroid alone, but p_high_rad wins with OasisKV Eq.3 |q|.r!)
  std::array<std::vector<float>, kNumFullVisits> qv;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    qv[std::size_t(fi)].assign(std::size_t(2 * kQHeads * kHeadDim), 0.0f);
    for (int h = 0; h < kQHeads; ++h) {
      qv[std::size_t(fi)][std::size_t(0 * kQHeads + h) * kHeadDim + 0] = 1.0f;  // boilerplate token
      qv[std::size_t(fi)][std::size_t(1 * kQHeads + h) * kHeadDim + 0] = 0.8f;  // content token + shared boilerplate
      qv[std::size_t(fi)][std::size_t(1 * kQHeads + h) * kHeadDim + 5] = 0.6f;
      qv[std::size_t(fi)][std::size_t(1 * kQHeads + h) * kHeadDim + 12] = 0.6f;
    }
  }
  RetrievalOptions opt_base;
  opt_base.idf_weight = 0.0;
  auto h_base = store.retrieve_top_k_v3(qv, 2, 3, false, opt_base);
  RetrievalOptions opt_v4 = opt_base;
  opt_v4.oasis_radius_weight = 0.50;
  opt_v4.soft_query_pool_weight = 0.50;
  auto h_v4 = store.retrieve_top_k_v3(qv, 2, 3, false, opt_v4);
  CHECK(!h_base.empty() && !h_v4.empty() && h_v4[0].page_id == p_high_rad,
        "OasisKV coordinate-wise Eq.3 + soft-query hybrid promotes high-spread needle page to #1");

  // Flip 1 bit directly in the spilled NVMe backing file -> rehydrate MUST fail closed!
  CHECK(store.corrupt_byte_for_test(p_high_rad, 4096), "corrupt 1 bit in spilled NVMe page");
  std::vector<std::uint8_t> raw_bad;
  CHECK(!store.rehydrate_page_q4(p_high_rad, raw_bad) && raw_bad.empty(),
        "1-bit corruption on NVMe-spilled page MUST fail closed via CRC32C");
  std::printf("  [OK] test_v4_nvme_spill_and_oasis_softq_scorer (Tier-3 NVMe pread/CRC32C + OasisKV Eq.3 + soft-q)\n");
}

void test_v5_oasis_eq3_coordwise_txtpool_and_bridge_knee() {
  // 1. Query-dependent coordinate-wise OasisKV Eq.3 (Stage-1 coarse + Stage-2 fine):
  //    p_match has spread on queried dim 12; p_noise has LARGER spread on unqueried dim 20.
  //    Coordinate-wise |q|.r MUST beat both flat and unqueried-noise distractors in Stage-1 coarse AND Stage-2 fine!
  DeepMetalRamStore store(256ULL << 20);
  const int mp = kDefaultMicroPageTokens;
  std::array<std::vector<float>, kNumFullVisits> base_k, base_v;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    base_k[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.0f);
    base_v[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.1f);
  }
  auto park_coord = [&](std::int64_t lstart, int spread_dim, float spread_amp, float c0, float c5,
                        const std::vector<std::int32_t>& toks) {
    auto kk = base_k;
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      for (int t = 0; t < mp; ++t) {
        kk[std::size_t(fi)][std::size_t(t) * kKvDim + 0] = c0;
        kk[std::size_t(fi)][std::size_t(t) * kKvDim + 5] = c5;
        if (spread_dim >= 0 && spread_amp > 0.0f) {
          const float sgn = (t % 2 == 0) ? 1.0f : -1.0f;
          kk[std::size_t(fi)][std::size_t(t) * kKvDim + std::size_t(spread_dim)] = sgn * spread_amp;
        }
      }
    }
    std::array<const float*, kNumFullVisits> pk{}, pv{};
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      pk[std::size_t(fi)] = kk[std::size_t(fi)].data();
      pv[std::size_t(fi)] = base_v[std::size_t(fi)].data();
    }
    return store.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, false, &toks);
  };

  for (int i = 0; i < 8; ++i) {
    CHECK(park_coord(std::int64_t(i) * mp, -1, 0.0f, 2.0f, 0.2f, {100 + i}) >= 0, "park filler");
  }
  const int p_noise = park_coord(50000, 20, 12.0f, 2.0f, 0.2f, {500});  // huge spread on UNQUERIED dim 20
  const int p_match = park_coord(60000, 12, 6.0f, 2.0f, 0.2f, {501});   // spread on QUERIED dim 12

  // Observe boilerplate prefill context queries pointing along dim 0 (causal #1337 txt_pool).
  std::array<std::vector<float>, kNumFullVisits> pre_q;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    pre_q[std::size_t(fi)].assign(std::size_t(4 * kQHeads * kHeadDim), 0.0f);
    for (int t = 0; t < 4; ++t) {
      for (int h = 0; h < kQHeads; ++h) {
        pre_q[std::size_t(fi)][std::size_t(t * kQHeads + h) * kHeadDim + 0] = 3.0f;
      }
    }
  }
  store.observe_prefill_queries(pre_q, 4);
  CHECK(store.observed_prefill_query_count() == 4, "observed prefill query count tracks causally");

  // Query along dim 12 (tests coordinate-wise OasisKV Eq.3 rejecting unqueried dim-20 noise in Stage-1 coarse + Stage-2!)
  std::array<std::vector<float>, kNumFullVisits> q12;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    q12[std::size_t(fi)].assign(std::size_t(1 * kQHeads * kHeadDim), 0.0f);
    for (int h = 0; h < kQHeads; ++h) {
      q12[std::size_t(fi)][std::size_t(h) * kHeadDim + 12] = 1.0f;
    }
  }
  RetrievalOptions opt_eq3;
  opt_eq3.idf_weight = 0.0;
  opt_eq3.oasis_radius_weight = 0.50;
  opt_eq3.coarse_scan_threshold = 4;  // force Stage-1 coarse shortlist!
  opt_eq3.coarse_shortlist_k = 2;
  RetrievalStats st_eq3{};
  auto h_eq3 = store.retrieve_top_k_v3(q12, 1, 2, false, opt_eq3, nullptr, 0.0, 0.0, nullptr, &st_eq3);
  CHECK(st_eq3.used_coarse_shortlist && !h_eq3.empty() && h_eq3[0].page_id == p_match && h_eq3[0].page_id != p_noise,
        "Coordinate-wise OasisKV Eq.3 picks queried-dim radius over larger unqueried-dim noise in Stage-1 & Stage-2");

  // 2. Pass-2 scale-invariant bridge knee (bridge_relative_idf_knee=true):
  //    Pass-1 page has 30 rare bridge tokens; Hop-2 target matches 3 of them (raw b_idf = 3/30 = 0.10 < 0.45!).
  std::vector<std::int32_t> p1_toks = {9001};  // query token
  for (int b = 0; b < 30; ++b) p1_toks.push_back(70000 + b);
  // Make all 30 tokens have df >= 2 across dummy pages so all 30 enter bridge_terms (inflating bridge_norm to 30 terms!).
  for (int b = 0; b < 30; ++b) {
    CHECK(park_coord(100000 + std::int64_t(b) * mp, -1, 0.0f, 1.0f, 0.0f, {70000 + b}) >= 0, "park bridge df2");
  }
  const int p_hop1 = park_coord(200000, -1, 0.0f, 1.0f, 0.5f, p1_toks);
  const int p_hop2 = park_coord(250000, -1, 0.0f, 1.0f, 0.5f, {70000, 70001, 70002});  // matches 3/30 => raw b_idf ~ 0.10!
  (void)p_hop1;
  const std::vector<std::int32_t> q_toks = {9001};
  RetrievalOptions opt_br_old;
  opt_br_old.idf_weight = 0.6;
  opt_br_old.inverse_sqrt_df_selectivity = true;
  opt_br_old.idf_df_power = 1.0;
  opt_br_old.min_idf_ratio = 0.45;
  opt_br_old.two_hop_bridge = true;
  opt_br_old.two_hop_pass1_k = 1;
  opt_br_old.bridge_relative_idf_knee = false;
  auto h_old = store.retrieve_top_k_v3(q12, 1, 2, false, opt_br_old, nullptr, 0.0, 0.0, &q_toks);
  bool old_got_hop2 = false;
  for (const auto& h : h_old) if (h.page_id == p_hop2 && h.hop_pass == 2) old_got_hop2 = true;
  CHECK(!old_got_hop2, "Legacy absolute b_idf < 0.45 drops 3/30-term Hop-2 page (reproducing 16M/20M failure)");

  RetrievalOptions opt_br_new = opt_br_old;
  opt_br_new.bridge_relative_idf_knee = true;
  auto h_new = store.retrieve_top_k_v3(q12, 1, 2, false, opt_br_new, nullptr, 0.0, 0.0, &q_toks);
  bool new_got_hop2 = false;
  for (const auto& h : h_new) if (h.page_id == p_hop2 && h.hop_pass == 2) new_got_hop2 = true;
  CHECK(new_got_hop2, "V5 relative bridge_relative_idf_knee recovers 3/30-term Hop-2 page at rank 1 of Pass-2");

  std::printf("  [OK] test_v5_oasis_eq3_coordwise_txtpool_and_bridge_knee (coord-wise Eq.3 Stage-1/2 + txt_pool + Pass-2 knee)\n");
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
  test_deep_metal_ram_park_and_0bitdiff_rehydrate();
  test_repulsor_965_and_matched_random_control(emit_dir);
  test_compaction_planner_and_5m_simulation();
  test_rotational_baton_handoff();
  test_subblock_maxsim_and_norm_outlier_immunity();
  test_hybrid_kv_idf_retrieval_and_repulsor();
  test_matched_ram_baselines_b1_b1b_b2();
  test_v3_two_hop_rare_idf_bridge_and_coarse_shortlist();
  test_v3_compilerkv_head_weights();
  test_series_c_continuation_halo_and_rare_idf_selectivity();
  test_v4_nvme_spill_and_oasis_softq_scorer();
  test_v5_oasis_eq3_coordwise_txtpool_and_bridge_knee();
  std::printf("thermal_kv_1021_cpu ok (19/19 suites PASSED)\n");
  return 0;
}
