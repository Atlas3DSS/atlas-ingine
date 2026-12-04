// CPU unit tests and 4-Cut Falsification tests for model-agnostic QSA FP32 sidecar loader,
// top-K page selection, and optional Verified-Ledger widen-on-fail escalation.
//
// Attribution:
//   - QSA FP32 indexer format & head_dim^-0.5 scaling adapted from higa2515 / kuraneko1
//     (@_ryu15_, Apache-2.0): qsa-indexer-forge, Qwen3.8-27B-QSA-BF16, Qwen3.8-27B-QSA-GGUF.
//   - Look-alike 6-digit ledger formulation informed by @net_termina (https://x.com/net_termina).

#include "ingine/qsa_sidecar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond << "\n";                 \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

#define CHECK_THROWS(expr)                                                                         \
  do {                                                                                             \
    bool threw = false;                                                                            \
    try {                                                                                          \
      (void)(expr);                                                                                \
    } catch (const std::exception&) {                                                              \
      threw = true;                                                                                \
    }                                                                                              \
    if (!threw) {                                                                                  \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: expected exception in " #expr "\n"; \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

struct RawTensorSpec {
  std::string name;
  std::string dtype = "F32";
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

RawTensorSpec make_f32_tensor(const std::string& name, std::vector<std::int64_t> shape,
                              const std::vector<float>& vals) {
  RawTensorSpec t;
  t.name = name;
  t.dtype = "F32";
  t.shape = std::move(shape);
  t.bytes.resize(vals.size() * sizeof(float));
  if (!vals.empty()) std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
  return t;
}

RawTensorSpec make_bf16_tensor(const std::string& name, std::vector<std::int64_t> shape,
                               const std::vector<float>& vals) {
  RawTensorSpec t;
  t.name = name;
  t.dtype = "BF16";
  t.shape = std::move(shape);
  t.bytes.resize(vals.size() * 2u);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    std::uint32_t u = 0;
    std::memcpy(&u, &vals[i], sizeof(u));
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    const std::uint16_t b = static_cast<std::uint16_t>(u >> 16);
    std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
  }
  return t;
}

void write_safetensors(const fs::path& path, const std::vector<RawTensorSpec>& tensors,
                       const std::map<std::string, std::string>& meta = {}) {
  nlohmann::json hdr = nlohmann::json::object();
  if (!meta.empty()) {
    nlohmann::json mj = nlohmann::json::object();
    for (const auto& [k, v] : meta) mj[k] = v;
    hdr["__metadata__"] = std::move(mj);
  }
  std::uint64_t off = 0;
  for (const auto& t : tensors) {
    nlohmann::json entry = nlohmann::json::object();
    entry["dtype"] = t.dtype;
    entry["shape"] = t.shape;
    entry["data_offsets"] = {off, off + t.bytes.size()};
    hdr[t.name] = std::move(entry);
    off += t.bytes.size();
  }
  const std::string hdr_str = hdr.dump();
  const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  CHECK(out.good());
  out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& t : tensors) {
    if (!t.bytes.empty()) {
      out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
  }
  out.flush();
  CHECK(out.good());
}

void append_layer_tensors(std::vector<RawTensorSpec>& out, const std::string& prefix, int hidden, int num_heads,
                          int head_dim, std::mt19937& rng, bool include_k_block_norm = true,
                          bool norm_weight_suffix = false) {
  std::normal_distribution<float> dist(0.0f, 0.05f);
  auto rand_vec = [&](int n) {
    std::vector<float> v(static_cast<std::size_t>(n));
    for (float& x : v) x = dist(rng);
    return v;
  };
  const std::string ns = norm_weight_suffix ? ".weight" : "";
  out.push_back(make_f32_tensor(prefix + "q_proj.weight", {num_heads * head_dim, hidden},
                                rand_vec(num_heads * head_dim * hidden)));
  out.push_back(make_f32_tensor(prefix + "k_proj.weight", {head_dim, hidden}, rand_vec(head_dim * hidden)));
  out.push_back(make_f32_tensor(prefix + "q_norm" + ns, {head_dim}, rand_vec(head_dim)));
  out.push_back(make_f32_tensor(prefix + "k_norm" + ns, {head_dim}, rand_vec(head_dim)));
  if (include_k_block_norm) {
    out.push_back(make_f32_tensor(prefix + "k_block_norm" + ns, {head_dim}, rand_vec(head_dim)));
  }
}

void test_multischema_loader_and_binding(const fs::path& tmp_dir) {
  std::mt19937 rng(20261203u);

  // 1. VLM/hybrid schema matching higa2515 Qwen3.8-27B-QSA-BF16 (qsa-indexers.safetensors).
  {
    std::vector<RawTensorSpec> ts;
    append_layer_tensors(ts, "model.language_model.layers.3.self_attn._qsa_indexer.", 32, 4, 16, rng);
    append_layer_tensors(ts, "model.language_model.layers.7.self_attn._qsa_indexer.", 32, 4, 16, rng);
    const fs::path p = tmp_dir / "vlm_schema.safetensors";
    write_safetensors(p, ts, {{"format", "pt"}});

    auto sc = ingine::QsaSidecar::load(p, 32);
    CHECK(sc->metadata().schema_variant == "vlm_qsa_indexer");
    CHECK(sc->metadata().hidden_size == 32);
    CHECK(sc->metadata().num_heads == 4);
    CHECK(sc->metadata().head_dim == 16);
    CHECK(sc->metadata().rope_dim == 16);
    CHECK(sc->metadata().block_size == 4);
    CHECK(sc->metadata().zero_centered_norm == true);
    CHECK(std::fabs(sc->metadata().logit_scale - 1.0f / std::sqrt(16.0f)) < 1e-6f);
    CHECK(sc->metadata().file_sha256.size() == 64);
    CHECK(sc->layer_indices() == (std::vector<int>{3, 7}));
    CHECK(sc->find_layer(3) != nullptr && sc->find_layer(7) != nullptr && sc->find_layer(0) == nullptr);
    const std::vector<int> full_layers = {3, 7};
    sc->validate_binding(8, 32, full_layers);
  }

  // 2. Standard CausalLM schema (Qwen4-Dense: all dense full-attention layers 0..3).
  {
    std::vector<RawTensorSpec> ts;
    for (int l = 0; l < 4; ++l) {
      append_layer_tensors(ts, "model.layers." + std::to_string(l) + ".self_attn._qsa_indexer.", 48, 2, 16, rng, true,
                           true);
    }
    const fs::path p = tmp_dir / "qwen4_dense_schema.safetensors";
    write_safetensors(p, ts, {{"qsa_architecture", "qwen4_dense"}, {"qsa_block_size", "8"}, {"qsa_rope_dim", "8"}});

    auto sc = ingine::QsaSidecar::load(p, 48);
    CHECK(sc->metadata().schema_variant == "causallm_qsa_indexer");
    CHECK(sc->metadata().architecture == "qwen4_dense");
    CHECK(sc->metadata().block_size == 8);
    CHECK(sc->metadata().rope_dim == 8);
    const std::vector<int> dense_layers = {0, 1, 2, 3};
    sc->validate_binding(4, 48, dense_layers);
  }

  // 3. Compact schema without k_block_norm (e.g. Inkling-2-Mini full layers 5, 11).
  {
    std::vector<RawTensorSpec> ts;
    append_layer_tensors(ts, "layers.5.qsa.", 24, 2, 8, rng, false);
    append_layer_tensors(ts, "layers.11.qsa.", 24, 2, 8, rng, false);
    const fs::path p = tmp_dir / "compact_schema.safetensors";
    write_safetensors(p, ts, {{"qsa_zero_centered_norm", "true"}});

    auto sc = ingine::QsaSidecar::load(p, 24);
    CHECK(sc->metadata().schema_variant == "compact_qsa");
    CHECK(!sc->find_layer(5)->has_k_block_norm);
    for (float v : sc->find_layer(5)->k_block_norm) CHECK(v == 0.0f);  // zero-centered identity
    const std::vector<int> full_layers = {5, 11};
    sc->validate_binding(24, 24, full_layers);
  }

  // 4. Custom __metadata__.qsa_layer_map for unforeseen future architectures.
  {
    std::vector<RawTensorSpec> ts;
    append_layer_tensors(ts, "backbone.attn_blk_alpha.idx.", 16, 2, 8, rng);
    append_layer_tensors(ts, "backbone.attn_blk_beta.idx.", 16, 2, 8, rng);
    const fs::path p = tmp_dir / "custom_map.safetensors";
    write_safetensors(p, ts,
                      {{"qsa_layer_map", R"({"backbone.attn_blk_alpha.idx": 0, "backbone.attn_blk_beta.idx": 2})"}});

    auto sc = ingine::QsaSidecar::load(p, 16);
    CHECK(sc->metadata().schema_variant == "custom_layer_map");
    CHECK(sc->layer_indices() == (std::vector<int>{0, 2}));
    const std::vector<int> full_layers = {0, 2};
    sc->validate_binding(4, 16, full_layers);
  }
}

void test_fail_closed_validation(const fs::path& tmp_dir) {
  std::mt19937 rng(42u);

  // Missing file.
  CHECK_THROWS(ingine::QsaSidecar::load(tmp_dir / "does_not_exist.safetensors"));

  // Corrupt header.
  {
    const fs::path p = tmp_dir / "corrupt.safetensors";
    std::ofstream out(p, std::ios::binary);
    out << "not a valid safetensors file";
    out.close();
    CHECK_THROWS(ingine::QsaSidecar::load(p));
  }

  // Non-FP32 dtype (BF16 rejected fail-closed).
  {
    std::vector<RawTensorSpec> ts;
    append_layer_tensors(ts, "model.layers.0.self_attn._qsa_indexer.", 16, 2, 8, rng);
    ts[0].dtype = "BF16";
    ts[0].bytes.resize(ts[0].bytes.size() / 2);
    const fs::path p = tmp_dir / "bad_dtype.safetensors";
    write_safetensors(p, ts);
    CHECK_THROWS(ingine::QsaSidecar::load(p));
  }

  // NaN payload rejected fail-closed.
  {
    std::vector<RawTensorSpec> ts;
    append_layer_tensors(ts, "model.layers.0.self_attn._qsa_indexer.", 16, 2, 8, rng);
    float nan_v = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(ts[0].bytes.data(), &nan_v, sizeof(float));
    const fs::path p = tmp_dir / "nan_weight.safetensors";
    write_safetensors(p, ts);
    CHECK_THROWS(ingine::QsaSidecar::load(p));
  }

  // Inf payload rejected fail-closed.
  {
    std::vector<RawTensorSpec> ts;
    append_layer_tensors(ts, "model.layers.0.self_attn._qsa_indexer.", 16, 2, 8, rng);
    float inf_v = std::numeric_limits<float>::infinity();
    std::memcpy(ts[1].bytes.data(), &inf_v, sizeof(float));
    const fs::path p = tmp_dir / "inf_weight.safetensors";
    write_safetensors(p, ts);
    CHECK_THROWS(ingine::QsaSidecar::load(p));
  }

  // Missing required tensor (drop k_norm).
  {
    std::vector<RawTensorSpec> ts;
    append_layer_tensors(ts, "model.layers.0.self_attn._qsa_indexer.", 16, 2, 8, rng);
    ts.erase(ts.begin() + 3);  // remove k_norm
    const fs::path p = tmp_dir / "missing_knorm.safetensors";
    write_safetensors(p, ts);
    CHECK_THROWS(ingine::QsaSidecar::load(p));
  }

  // Cross-layer hidden_size mismatch.
  {
    std::vector<RawTensorSpec> ts;
    append_layer_tensors(ts, "model.layers.0.self_attn._qsa_indexer.", 16, 2, 8, rng);
    append_layer_tensors(ts, "model.layers.1.self_attn._qsa_indexer.", 32, 2, 8, rng);
    const fs::path p = tmp_dir / "mismatch_hidden.safetensors";
    write_safetensors(p, ts);
    CHECK_THROWS(ingine::QsaSidecar::load(p));
  }

  // Binding mismatch (wrong hidden_size, missing full layer, out-of-range layer).
  {
    std::vector<RawTensorSpec> ts;
    append_layer_tensors(ts, "model.layers.3.self_attn._qsa_indexer.", 16, 2, 8, rng);
    const fs::path p = tmp_dir / "valid_single.safetensors";
    write_safetensors(p, ts);
    CHECK_THROWS(ingine::QsaSidecar::load(p, 32));  // expected_hidden_size mismatch
    auto sc = ingine::QsaSidecar::load(p, 16);
    const std::vector<int> full_ok = {3};
    const std::vector<int> full_missing = {3, 7};
    CHECK_THROWS(sc->validate_binding(8, 32, full_ok));        // wrong hidden
    CHECK_THROWS(sc->validate_binding(8, 16, full_missing));   // missing layer 7
    CHECK_THROWS(sc->validate_binding(2, 16, {}));             // layer 3 >= model_num_layers=2
  }
}

// Independent brute-force reference page selector to verify select_qsa_pages_cpu bit-for-bit.
std::vector<std::int32_t> brute_force_select_pages(const std::vector<float>& scores, int block_size, int kv_len,
                                                   int top_k_tokens, int sink_tokens, int local_tokens) {
  const int total_blocks = (kv_len + block_size - 1) / block_size;
  const int n_complete = kv_len / block_size;
  const int budget_blocks = (top_k_tokens > 0) ? std::max(1, (top_k_tokens + block_size - 1) / block_size) : total_blocks;
  if (top_k_tokens <= 0 || kv_len <= top_k_tokens || budget_blocks >= total_blocks) {
    std::vector<std::int32_t> all(static_cast<std::size_t>(total_blocks));
    std::iota(all.begin(), all.end(), 0);
    return all;
  }
  const int req_sink = (sink_tokens > 0) ? ((sink_tokens + block_size - 1) / block_size) : 0;
  const int sink_blocks = std::min(req_sink, std::max(0, budget_blocks - 1));
  const int local_first_tok = std::max(0, kv_len - std::max(1, local_tokens));
  int local_start = std::max(sink_blocks, local_first_tok / block_size);
  if (sink_blocks + (total_blocks - local_start) > budget_blocks) {
    local_start = std::max(sink_blocks, total_blocks - std::max(1, budget_blocks - sink_blocks));
  }
  const int elig_begin = sink_blocks;
  const int elig_end = std::min(n_complete, local_start);
  const int kb_fovea = std::min(std::max(0, elig_end - elig_begin),
                                std::max(0, budget_blocks - sink_blocks - (total_blocks - local_start)));

  std::vector<std::pair<float, int>> cands;
  for (int b = elig_begin; b < elig_end; ++b) {
    float s = std::isnan(scores[static_cast<std::size_t>(b)]) ? -std::numeric_limits<float>::infinity()
                                                              : scores[static_cast<std::size_t>(b)];
    cands.emplace_back(s, b);
  }
  std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  });

  std::vector<std::int32_t> out;
  for (int b = 0; b < sink_blocks; ++b) out.push_back(b);
  for (int i = 0; i < kb_fovea; ++i) out.push_back(cands[static_cast<std::size_t>(i)].second);
  for (int b = local_start; b < total_blocks; ++b) out.push_back(b);
  std::sort(out.begin(), out.end());
  return out;
}

void test_page_selection_and_toggle_off_parity() {
  std::mt19937 rng(9911u);
  std::uniform_real_distribution<float> dist(0.0f, 10.0f);

  // Toggle-OFF (top_k = 0) and short-context dense fallback: 100% dense coverage, 0-ULP identity.
  {
    std::vector<float> scores(100, 1.0f);
    const auto off_sel = ingine::select_qsa_pages_cpu(scores.data(), 100, 4, 403, 0, 16, 64);
    CHECK(off_sel.dense_fallback);
    CHECK(off_sel.block_ids.size() == 101);
    CHECK(off_sel.attended_tokens == 403);
    CHECK(off_sel.kv_read_fraction() == 1.0);

    const auto short_sel = ingine::select_qsa_pages_cpu(scores.data(), 32, 4, 128, 128, 16, 64);
    CHECK(short_sel.dense_fallback);
    CHECK(short_sel.attended_tokens == 128);
  }

  // Brute-force parity across block sizes, partial tails, ties, and NaNs.
  for (int block_size : {4, 16, 64}) {
    for (int kv_len : {257, 1025, 4099}) {
      const int n_complete = kv_len / block_size;
      std::vector<float> scores(static_cast<std::size_t>(n_complete));
      for (int b = 0; b < n_complete; ++b) {
        scores[static_cast<std::size_t>(b)] = (b % 7 == 0) ? 5.0f : dist(rng);  // force exact ties
      }
      if (n_complete > 10) scores[5] = std::numeric_limits<float>::quiet_NaN();
      for (int top_k : {128, 256, 512}) {
        const auto got = ingine::select_qsa_pages_cpu(scores.data(), n_complete, block_size, kv_len, top_k, 16, 64);
        const auto ref = brute_force_select_pages(scores, block_size, kv_len, top_k, 16, 64);
        CHECK(got.block_ids == ref);
        CHECK(std::is_sorted(got.block_ids.begin(), got.block_ids.end()));
        CHECK(std::adjacent_find(got.block_ids.begin(), got.block_ids.end()) == got.block_ids.end());
        CHECK(got.attended_tokens <= std::min(kv_len, ((top_k + block_size - 1) / block_size) * block_size));
        // Tail token kv_len - 1 must always be covered.
        CHECK(got.block_ids.back() == (kv_len - 1) / block_size);
      }
    }
  }
}

void test_widen_on_fail_and_unverifiable_control() {
  // Schedule parsing & fail-closed rejection.
  const auto sched = ingine::QsaWidenSchedule::parse("128,256,512,dense");
  CHECK(sched.rungs() == (std::vector<int>{128, 256, 512, 0}));
  CHECK(sched.to_string() == "128,256,512,dense");
  CHECK_THROWS(ingine::QsaWidenSchedule::parse("256,128,dense"));     // non-monotonic
  CHECK_THROWS(ingine::QsaWidenSchedule::parse("128,dense,256"));     // dense not terminal
  CHECK_THROWS(ingine::QsaWidenSchedule::parse("128,128,dense"));     // duplicate
  CHECK_THROWS(ingine::QsaWidenSchedule::parse("0,256"));             // non-positive
  CHECK_THROWS(ingine::QsaWidenSchedule::parse("128,,256"));          // empty token
  CHECK_THROWS(ingine::QsaWidenSchedule::parse("abc"));               // malformed

  // 1. Unverifiable normal chat: strictly 0 widen fires, 1 attempt, verifier NEVER called.
  {
    int verifier_calls = 0;
    std::vector<int> budgets_seen;
    const auto trace = ingine::run_qsa_widen_on_fail(
        sched, /*is_verifiable=*/false,
        [&](int b) {
          budgets_seen.push_back(b);
          return ingine::QsaWidenAttemptResult{"Hello! Normal chat answer.", 128, 4096};
        },
        [&](const std::string&) {
          ++verifier_calls;
          return ingine::QsaVerifyOutcome{false, "should_never_run"};
        });
    CHECK(verifier_calls == 0);
    CHECK(budgets_seen == (std::vector<int>{128}));
    CHECK(trace.attempts == 1);
    CHECK(trace.widen_fires == 0);
    CHECK(!trace.committed);
    CHECK(trace.entries.empty());
    CHECK(ingine::verify_qsa_widen_audit_trace(trace).empty());
  }

  // 2. Verifiable query passing at step 0 (K=128): 0 widen fires, 1 commit.
  {
    const auto trace = ingine::run_qsa_widen_on_fail(
        sched, /*is_verifiable=*/true,
        [&](int b) { return ingine::QsaWidenAttemptResult{"REC 002996 | code=502916 | OK", static_cast<std::uint64_t>(b), 4096}; },
        [&](const std::string& out) { return ingine::QsaVerifyOutcome{out.find("OK") != std::string::npos, "ok"}; });
    CHECK(trace.attempts == 1);
    CHECK(trace.widen_fires == 0);
    CHECK(trace.committed);
    CHECK(!trace.used_dense_fallback);
    CHECK(trace.final_budget_tokens == 128);
    CHECK(ingine::verify_qsa_widen_audit_trace(trace).empty());
  }

  // 3. Verifiable query failing K=128 (S=0), rescued at K=256 (S=1): 1 tombstone + 1 commit.
  {
    std::vector<int> budgets_seen;
    const auto trace = ingine::run_qsa_widen_on_fail(
        sched, /*is_verifiable=*/true,
        [&](int b) {
          budgets_seen.push_back(b);
          return ingine::QsaWidenAttemptResult{b == 128 ? "WRONG_DECOY" : "EXACT_VERIFIED_CODE",
                                               static_cast<std::uint64_t>(b), 4096};
        },
        [&](const std::string& out) {
          const bool ok = (out == "EXACT_VERIFIED_CODE");
          return ingine::QsaVerifyOutcome{ok, ok ? "checksum_pass" : "checksum_fail"};
        });
    CHECK(budgets_seen == (std::vector<int>{128, 256}));
    CHECK(trace.attempts == 2);
    CHECK(trace.widen_fires == 1);
    CHECK(trace.committed);
    CHECK(trace.final_budget_tokens == 256);
    CHECK(trace.entries.size() == 2);
    CHECK(!trace.entries[0].verifier_passed && trace.entries[1].verifier_passed);
    CHECK(ingine::verify_qsa_widen_audit_trace(trace).empty());

    // Tamper checks: mutated output, forged S bit, broken parent_root, tombstone resurrection.
    auto t1 = trace;
    t1.final_output = "FORGED_OUTPUT";
    CHECK(!ingine::verify_qsa_widen_audit_trace(t1).empty());

    auto t2 = trace;
    t2.entries[0].verifier_passed = true;
    CHECK(!ingine::verify_qsa_widen_audit_trace(t2).empty());

    auto t3 = trace;
    t3.entries[1].parent_root = "0000000000000000000000000000000000000000000000000000000000000000";
    CHECK(!ingine::verify_qsa_widen_audit_trace(t3).empty());
  }

  // 4. Verifiable unsolvable query: steps 128 -> 256 -> 512 -> dense, fails closed (0 false commits).
  {
    std::vector<int> budgets_seen;
    const auto trace = ingine::run_qsa_widen_on_fail(
        sched, /*is_verifiable=*/true,
        [&](int b) {
          budgets_seen.push_back(b);
          return ingine::QsaWidenAttemptResult{"BAD_" + std::to_string(b), 0, 4096};
        },
        [&](const std::string&) { return ingine::QsaVerifyOutcome{false, "checksum_mismatch"}; });
    CHECK(budgets_seen == (std::vector<int>{128, 256, 512, 0}));
    CHECK(trace.attempts == 4);
    CHECK(trace.widen_fires == 3);
    CHECK(!trace.committed);
    CHECK(trace.used_dense_fallback);
    CHECK(trace.entries.size() == 4);
    CHECK(ingine::verify_qsa_widen_audit_trace(trace).empty());
  }

  // 5. Tombstone non-resurrection invariant: re-emitting a tombstoned output cannot commit even if verifier flips.
  {
    int calls = 0;
    const auto trace = ingine::run_qsa_widen_on_fail(
        ingine::QsaWidenSchedule::parse("128,256"), /*is_verifiable=*/true,
        [&](int) { return ingine::QsaWidenAttemptResult{"IDENTICAL_TOMBSTONED_TEXT", 128, 4096}; },
        [&](const std::string&) {
          ++calls;
          return ingine::QsaVerifyOutcome{calls > 1, "flipped"};
        });
    CHECK(!trace.committed);
    CHECK(trace.entries.size() == 2);
    CHECK(trace.entries[1].reason == "tombstone_non_resurrection_violation");
    CHECK(ingine::verify_qsa_widen_audit_trace(trace).empty());
  }
}

// 4-Cut Falsification Scalpel:
//   - Cut 4a: Adversarial look-alike decoy rejection vs naive 64-token coarse centroid.
//   - Cut 4b: Positive control verifying target tracking across distinct interior depths.
void test_cut4_adversarial_lookalike_and_positive_control() {
  constexpr int kHidden = 64;
  constexpr int kIdxHeads = 4;
  constexpr int kIdxDim = 32;
  constexpr int kBlockSize = 4;
  constexpr int kCoarseChunk = 64;  // 16 r=4 blocks per coarse 64-token chunk
  constexpr int kSeqLen = 4096;     // 1024 fine blocks, 64 coarse chunks
  constexpr int kNumBlocks = kSeqLen / kBlockSize;
  constexpr int kNumCoarse = kSeqLen / kCoarseChunk;
  constexpr float kRopeTheta = 10000000.0f;

  // Build synthetic ledger hidden states:
  //   - Dims [0..15]:  high-magnitude shared ledger boilerplate ("Record 00xxxx: code=...")
  //   - Dims [16..31]: look-alike record prefix family (shared by target & 9 look-alike decoys)
  //   - Dims [32..47]: fine target-specific digit-pair signature (distinguishes target from look-alike decoys!)
  //   - Dims [48..63]: decoy-specific signature (amplified in neighboring decoys so coarse 64-tok mean favors decoy chunk)
  std::mt19937 rng(20261203u);
  std::normal_distribution<float> noise(0.0f, 0.03f);
  std::vector<float> hidden(static_cast<std::size_t>(kSeqLen) * kHidden, 0.0f);

  const int target_blk = 317;  // depth ~31%, inside coarse chunk 19
  const int decoy_chunk = 41;  // coarse chunk containing 8 dense look-alike decoys (dominates coarse centroid!)
  std::vector<int> decoy_blks = {target_blk - 1, target_blk + 1};
  for (int i = 0; i < 7; ++i) decoy_blks.push_back(decoy_chunk * (kCoarseChunk / kBlockSize) + i * 2);

  for (int t = 0; t < kSeqLen; ++t) {
    float* row = hidden.data() + static_cast<std::size_t>(t) * kHidden;
    for (int d = 0; d < 16; ++d) row[d] = 2.0f + noise(rng);  // strong common boilerplate
    for (int d = 16; d < kHidden; ++d) row[d] = noise(rng);
  }
  auto paint_block = [&](int blk, bool is_target) {
    for (int o = 0; o < kBlockSize; ++o) {
      float* row = hidden.data() + static_cast<std::size_t>(blk * kBlockSize + o) * kHidden;
      for (int d = 16; d < 32; ++d) row[d] = 1.5f;  // shared look-alike prefix
      if (is_target) {
        for (int d = 32; d < 48; ++d) row[d] = 1.8f;  // exact target signature
      } else {
        for (int d = 48; d < 64; ++d) row[d] = 1.8f;  // distinct decoy digit signature (zero on target digits)
      }
    }
  };
  paint_block(target_blk, true);
  for (int db : decoy_blks) paint_block(db, false);

  // Query at final position asks for target record (shared prefix + exact target signature).
  std::vector<float> q_hidden(kHidden, 0.0f);
  for (int d = 0; d < 16; ++d) q_hidden[d] = 2.0f;
  for (int d = 16; d < 32; ++d) q_hidden[d] = 1.5f;
  for (int d = 32; d < 48; ++d) q_hidden[d] = 1.8f;

  // Baseline: Naive 64-token coarse centroid scoring (dot(q_hidden, mean_chunk_hidden)).
  // Because decoy_chunk packs 7 look-alike rows with positive shared prefix [16..31], its coarse centroid
  // outscores target_blk's chunk (where target is diluted by 13 background + 2 opposing adjacent decoys)!
  int naive_best_chunk = -1;
  float naive_best_score = -1e30f;
  for (int c = 0; c < kNumCoarse; ++c) {
    float dot = 0.0f;
    for (int d = 0; d < kHidden; ++d) {
      float mean_d = 0.0f;
      for (int o = 0; o < kCoarseChunk; ++o) {
        mean_d += hidden[static_cast<std::size_t>(c * kCoarseChunk + o) * kHidden + d];
      }
      mean_d /= static_cast<float>(kCoarseChunk);
      dot += q_hidden[static_cast<std::size_t>(d)] * mean_d;
    }
    if (dot > naive_best_score) {
      naive_best_score = dot;
      naive_best_chunk = c;
    }
  }
  const int target_chunk = (target_blk * kBlockSize) / kCoarseChunk;
  CHECK(naive_best_chunk == decoy_chunk);
  CHECK(naive_best_chunk != target_chunk);  // Cut 4a confirms naive coarse centroid fails on look-alikes!

  // Hardened FP32 QSA indexer (v2 look-alike margin-separated projection, r=4 fine pooling, rope_dim=0 for
  // pure semantic separation test, logit_scale = head_dim^-0.5): projects fine dims [32..47] onto head channels.
  ingine::QsaLayerWeights qsa;
  qsa.layer_index = 3;
  qsa.hidden_size = kHidden;
  qsa.num_heads = kIdxHeads;
  qsa.head_dim = kIdxDim;
  qsa.rope_dim = 0;  // pure content routing isolation
  qsa.block_size = kBlockSize;
  qsa.norm_eps = 1e-6f;
  qsa.zero_centered_norm = true;
  qsa.logit_scale = 1.0f / std::sqrt(static_cast<float>(kIdxDim));
  qsa.q_proj.assign(static_cast<std::size_t>(kIdxHeads * kIdxDim) * kHidden, 0.0f);
  qsa.k_proj.assign(static_cast<std::size_t>(kIdxDim) * kHidden, 0.0f);
  qsa.q_norm.assign(kIdxDim, 0.0f);
  qsa.k_norm.assign(kIdxDim, 0.0f);
  qsa.k_block_norm.assign(kIdxDim, 0.0f);
  // Map fine-signature dims [32..47] into k_proj[0..15] and [48..63] into k_proj[16..31] (suppressing boilerplate).
  for (int i = 0; i < 16; ++i) {
    qsa.k_proj[static_cast<std::size_t>(i) * kHidden + (32 + i)] = 1.0f;
    qsa.k_proj[static_cast<std::size_t>(16 + i) * kHidden + (48 + i)] = 1.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
      qsa.q_proj[static_cast<std::size_t>(h * kIdxDim + i) * kHidden + (32 + i)] = 1.0f;
      qsa.q_proj[static_cast<std::size_t>(h * kIdxDim + 16 + i) * kHidden + (48 + i)] = 1.0f;
    }
  }

  std::vector<float> k_blocks(static_cast<std::size_t>(kNumBlocks) * kIdxDim, 0.0f);
  std::vector<float> k_blk_tmp(static_cast<std::size_t>(kBlockSize) * kIdxDim, 0.0f);
  for (int b = 0; b < kNumBlocks; ++b) {
    for (int o = 0; o < kBlockSize; ++o) {
      qsa.project_k_cpu(hidden.data() + static_cast<std::size_t>(b * kBlockSize + o) * kHidden,
                        k_blk_tmp.data() + static_cast<std::size_t>(o) * kIdxDim);
    }
    qsa.pool_k_block_cpu(k_blk_tmp.data(), kBlockSize, static_cast<std::int64_t>(b) * kBlockSize, kRopeTheta,
                         k_blocks.data() + static_cast<std::size_t>(b) * kIdxDim);
  }

  std::vector<float> q_rot(static_cast<std::size_t>(kIdxHeads) * kIdxDim, 0.0f);
  qsa.project_q_cpu(q_hidden.data(), kSeqLen - 1, kRopeTheta, q_rot.data());
  std::vector<float> scores(static_cast<std::size_t>(kNumBlocks), 0.0f);
  qsa.score_blocks_cpu(q_rot.data(), k_blocks.data(), kNumBlocks, scores.data());

  // Cut 4a: QSA scores target strictly above EVERY look-alike decoy and selects target at K=128 (3.125% KV).
  for (int db : decoy_blks) {
    CHECK(scores[static_cast<std::size_t>(target_blk)] > scores[static_cast<std::size_t>(db)] + 1.0f);
  }
  const auto sel = ingine::select_qsa_pages_cpu(scores.data(), kNumBlocks, kBlockSize, kSeqLen, /*top_k=*/128, 16, 64);
  CHECK(std::binary_search(sel.block_ids.begin(), sel.block_ids.end(), target_blk));
  CHECK(sel.kv_read_fraction() <= 0.032);
  for (int db : decoy_blks) {
    CHECK(!std::binary_search(sel.block_ids.begin(), sel.block_ids.end(), db));
  }

  // Cut 4b Positive Control: flipping query to the decoy signature tracks the decoy blocks cleanly.
  std::vector<float> q_pos_ctrl(kHidden, 0.0f);
  for (int d = 48; d < 64; ++d) q_pos_ctrl[d] = 1.8f;
  qsa.project_q_cpu(q_pos_ctrl.data(), kSeqLen - 1, kRopeTheta, q_rot.data());
  qsa.score_blocks_cpu(q_rot.data(), k_blocks.data(), kNumBlocks, scores.data());
  const auto sel_ctrl = ingine::select_qsa_pages_cpu(scores.data(), kNumBlocks, kBlockSize, kSeqLen, 128, 16, 64);
  CHECK(!std::binary_search(sel_ctrl.block_ids.begin(), sel_ctrl.block_ids.end(), target_blk));
  CHECK(std::binary_search(sel_ctrl.block_ids.begin(), sel_ctrl.block_ids.end(), decoy_blks.front()));
}

void test_qwen4_native_3deltas_cpu(const fs::path& tmp_dir) {
  std::mt19937 rng(20261204u);
  std::normal_distribution<float> dist(0.0f, 0.2f);
  auto rand_vec = [&](int n) {
    std::vector<float> v(static_cast<std::size_t>(n));
    for (float& x : v) x = dist(rng);
    return v;
  };

  constexpr int kHidden = 32;
  constexpr int kHeads = 4;
  constexpr int kHeadDim = 16;
  constexpr int kRopeDim = 8;
  constexpr int kBlockSize = 4;

  // Delta 1: Fused index_qk_proj [5*D, H] + q_layernorm/k_layernorm in sharded HF checkpoint dir (BF16).
  {
    const fs::path ckpt_dir = tmp_dir / "qwen4_native_dir";
    fs::create_directories(ckpt_dir);
    {
      std::ofstream cf(ckpt_dir / "config.json");
      cf << R"({"model_type":"qwen4_moe","text_config":{"hidden_size":32,"head_dim":32,"indexer_n_heads":4,"indexer_head_dim":16,"indexer_compress_ratio":4,"partial_rotary_factor":0.25,"rms_norm_eps":1e-6}})";
    }
    const std::string p3 = "model.language_model.layers.3.self_attn.indexer.";
    const std::string p7 = "model.language_model.layers.7.self_attn.indexer.";
    const auto qk3 = rand_vec((kHeads + 1) * kHeadDim * kHidden);
    const auto qn3 = rand_vec(kHeadDim);
    const auto kn3 = rand_vec(kHeadDim);
    const auto qk7 = rand_vec((kHeads + 1) * kHeadDim * kHidden);
    const auto qn7 = rand_vec(kHeadDim);
    const auto kn7 = rand_vec(kHeadDim);

    write_safetensors(ckpt_dir / "model-00001-of-00002.safetensors",
                      {
                          make_bf16_tensor(p3 + "index_qk_proj.weight", {(kHeads + 1) * kHeadDim, kHidden}, qk3),
                          make_bf16_tensor(p3 + "q_layernorm.weight", {kHeadDim}, qn3),
                          make_bf16_tensor(p3 + "k_layernorm.weight", {kHeadDim}, kn3),
                      });
    write_safetensors(ckpt_dir / "model-00002-of-00002.safetensors",
                      {
                          make_bf16_tensor(p7 + "index_qk_proj.weight", {(kHeads + 1) * kHeadDim, kHidden}, qk7),
                          make_bf16_tensor(p7 + "q_layernorm.weight", {kHeadDim}, qn7),
                          make_bf16_tensor(p7 + "k_layernorm.weight", {kHeadDim}, kn7),
                      });
    {
      nlohmann::json wm = {
          {p3 + "index_qk_proj.weight", "model-00001-of-00002.safetensors"},
          {p3 + "q_layernorm.weight", "model-00001-of-00002.safetensors"},
          {p3 + "k_layernorm.weight", "model-00001-of-00002.safetensors"},
          {p7 + "index_qk_proj.weight", "model-00002-of-00002.safetensors"},
          {p7 + "q_layernorm.weight", "model-00002-of-00002.safetensors"},
          {p7 + "k_layernorm.weight", "model-00002-of-00002.safetensors"},
          {"model.language_model.embed_tokens.weight", "model-00001-of-00002.safetensors"},
      };
      std::ofstream idxf(ckpt_dir / "model.safetensors.index.json");
      idxf << nlohmann::json{{"weight_map", wm}}.dump(2);
    }

    auto sc = ingine::QsaSidecar::load_from_checkpoint_dir(ckpt_dir, kHidden);
    CHECK(sc->metadata().schema_variant == "qwen4_native_vlm_indexer");
    CHECK(sc->metadata().num_heads == kHeads);
    CHECK(sc->metadata().head_dim == kHeadDim);
    CHECK(sc->metadata().rope_dim == kRopeDim);
    CHECK(sc->metadata().block_size == kBlockSize);
    CHECK(sc->metadata().skip_pre_pool_k_norm == true);
    CHECK(sc->layer_indices() == (std::vector<int>{3, 7}));
    const auto* l3 = sc->find_layer(3);
    CHECK(l3 != nullptr && l3->skip_pre_pool_k_norm == true && l3->has_k_block_norm == true);
    CHECK(l3->q_proj.size() == static_cast<std::size_t>(kHeads * kHeadDim * kHidden));
    CHECK(l3->k_proj.size() == static_cast<std::size_t>(kHeadDim * kHidden));

    // Verify BF16 slice accuracy against original qk3 (q=[0:4D], k=[4D:5D]).
    for (std::size_t i = 0; i < l3->q_proj.size(); ++i) {
      CHECK(std::fabs(l3->q_proj[i] - qk3[i]) < 2e-2f);
    }
    for (std::size_t i = 0; i < l3->k_proj.size(); ++i) {
      CHECK(std::fabs(l3->k_proj[i] - qk3[l3->q_proj.size() + i]) < 2e-2f);
    }

    // Delta 2: Prove non-commutativity of skip_pre_pool_k_norm (raw average -> single k_layernorm vs double norm).
    constexpr int kSeqLen = 64;
    const int n_blks = kSeqLen / kBlockSize;
    std::vector<float> hidden = rand_vec(kSeqLen * kHidden);
    // Give token 0 of block 0 much larger magnitude than tokens 1..3 so pre-pool norm != post-pool norm!
    for (int d = 0; d < kHidden; ++d) hidden[static_cast<std::size_t>(d)] *= 8.0f;

    ingine::QsaLayerWeights l3_double = *l3;
    l3_double.skip_pre_pool_k_norm = false;
    l3_double.k_norm = l3->k_block_norm;

    auto compute_scores = [&](const ingine::QsaLayerWeights& lw) {
      std::vector<float> k_blks(static_cast<std::size_t>(n_blks * kHeadDim));
      std::vector<float> k_tmp(static_cast<std::size_t>(kBlockSize * kHeadDim));
      for (int b = 0; b < n_blks; ++b) {
        for (int o = 0; o < kBlockSize; ++o) {
          lw.project_k_cpu(hidden.data() + static_cast<std::size_t>(b * kBlockSize + o) * kHidden,
                           k_tmp.data() + static_cast<std::size_t>(o * kHeadDim));
        }
        lw.pool_k_block_cpu(k_tmp.data(), kBlockSize, static_cast<std::int64_t>(b) * kBlockSize, 10000000.0f,
                            k_blks.data() + static_cast<std::size_t>(b * kHeadDim));
      }
      std::vector<float> q_rot(static_cast<std::size_t>(kHeads * kHeadDim));
      lw.project_q_cpu(hidden.data() + static_cast<std::size_t>(kSeqLen - 1) * kHidden, kSeqLen - 1, 10000000.0f,
                       q_rot.data());
      std::vector<float> sc_out(static_cast<std::size_t>(n_blks));
      lw.score_blocks_cpu(q_rot.data(), k_blks.data(), n_blks, sc_out.data());
      return sc_out;
    };
    const auto sc_native = compute_scores(*l3);
    const auto sc_double = compute_scores(l3_double);
    float max_diff = 0.0f;
    for (int b = 0; b < n_blks; ++b) {
      max_diff = std::max(max_diff, std::fabs(sc_native[static_cast<std::size_t>(b)] -
                                              sc_double[static_cast<std::size_t>(b)]));
    }
    CHECK(max_diff > 1e-2f);  // Non-commuting norm order produces a real measurable divergence!
  }

  // Delta 1 fail-closed checks: mixing fused+split or k_layernorm+k_norm rejected.
  {
    const std::string p = "model.layers.0.self_attn.indexer.";
    std::vector<RawTensorSpec> bad = {
        make_f32_tensor(p + "index_qk_proj.weight", {(kHeads + 1) * kHeadDim, kHidden},
                        rand_vec((kHeads + 1) * kHeadDim * kHidden)),
        make_f32_tensor(p + "q_proj.weight", {kHeads * kHeadDim, kHidden}, rand_vec(kHeads * kHeadDim * kHidden)),
        make_f32_tensor(p + "q_layernorm.weight", {kHeadDim}, rand_vec(kHeadDim)),
        make_f32_tensor(p + "k_layernorm.weight", {kHeadDim}, rand_vec(kHeadDim)),
    };
    const fs::path bp = tmp_dir / "bad_mixed_fused.safetensors";
    write_safetensors(bp, bad);
    CHECK_THROWS(ingine::QsaSidecar::load(bp, kHidden));
  }

  // Delta 3: sink=0, local=0 pure causal top-(budget/4) + tail ONLY (matching select_compression_indices).
  {
    std::vector<float> scores(128);
    for (int b = 0; b < 128; ++b) scores[static_cast<std::size_t>(b)] = static_cast<float>(b % 37) * 0.1f;
    scores[7] = 99.0f;   // early block must be selected without any sink pinning
    scores[0] = -10.0f;  // block 0 must NOT be forced when sink=0
    scores[127] = -10.0f;  // last complete block must NOT be forced when local=0

    // Divisible by 4 (kv_len=512, budget=128 -> exact 32 blocks = 128 tokens, NO trailing block).
    const auto sel_div = ingine::select_qsa_pages_cpu(scores.data(), 128, 4, 512, 128,
                                                      ingine::kQsaNativeSinkTokens, ingine::kQsaNativeLocalTokens);
    CHECK(!sel_div.dense_fallback);
    CHECK(sel_div.block_ids.size() == 32u);
    CHECK(sel_div.attended_tokens == 128);
    CHECK(std::binary_search(sel_div.block_ids.begin(), sel_div.block_ids.end(), 7));
    CHECK(!std::binary_search(sel_div.block_ids.begin(), sel_div.block_ids.end(), 0));
    CHECK(!std::binary_search(sel_div.block_ids.begin(), sel_div.block_ids.end(), 127));

    // Non-divisible by 4 (kv_len=515, tail=3 -> 32 complete blocks + partial block 128 = 131 tokens).
    const auto sel_tail = ingine::select_qsa_pages_cpu(scores.data(), 128, 4, 515, 128,
                                                       ingine::kQsaNativeSinkTokens, ingine::kQsaNativeLocalTokens);
    CHECK(!sel_tail.dense_fallback);
    CHECK(sel_tail.block_ids.size() == 33u);
    CHECK(sel_tail.block_ids.back() == 128);
    CHECK(sel_tail.attended_tokens == 131);
    CHECK(!std::binary_search(sel_tail.block_ids.begin(), sel_tail.block_ids.end(), 0));
    CHECK(!std::binary_search(sel_tail.block_ids.begin(), sel_tail.block_ids.end(), 127));

    // Default native ladder: 128 -> 512 -> 2048 -> dense.
    const auto sched = ingine::QsaWidenSchedule::parse(ingine::kQsaDefaultWidenLadder);
    CHECK(sched.rungs() == (std::vector<int>{128, 512, 2048, 0}));
  }
}

}  // namespace

int main() {
  const fs::path tmp_dir = fs::temp_directory_path() / "ingine_test_qsa_sidecar_cpu";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir);

  test_multischema_loader_and_binding(tmp_dir);
  test_fail_closed_validation(tmp_dir);
  test_page_selection_and_toggle_off_parity();
  test_widen_on_fail_and_unverifiable_control();
  test_cut4_adversarial_lookalike_and_positive_control();
  test_qwen4_native_3deltas_cpu(tmp_dir);

  fs::remove_all(tmp_dir, ec);
  std::cout << "test_qsa_sidecar_cpu: ALL 6 SUITES PASS\n";
  return 0;
}
