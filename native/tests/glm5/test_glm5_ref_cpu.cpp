#include "common/home_path.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_gate1_metrics.h"
#include "glm5/glm5_gguf.h"
#include "glm5/glm5_ref_cpu.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace ingine::glm5;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

std::int32_t argmax_row(const float* row, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i) {
    if (row[i] > row[best]) best = i;
  }
  return best;
}

std::vector<std::pair<std::string, std::size_t>> synth_8tok_seam_specs(const Glm5Config& cfg) {
  constexpr int T = 8;
  const std::size_t t = static_cast<std::size_t>(T);
  const std::size_t H = static_cast<std::size_t>(cfg.n_embd);
  const std::size_t hc = static_cast<std::size_t>(cfg.hc_mult);
  const std::size_t n_pools = static_cast<std::size_t>(T / cfg.idx_kpool);
  return {
      {"hc_init", t * hc * H},
      {"hc_pre_attn-0", t * hc},
      {"hc_comb_attn-0", t * hc * hc},
      {"kda_g1-0", t * static_cast<std::size_t>(cfg.kda_inner_dim())},
      {"kda_scan_out-0", t * static_cast<std::size_t>(cfg.kda_inner_dim())},
      {"kda_out-0", t * H},
      {"ffn_out-0", t * H},
      {"q_absorbed-3", t * static_cast<std::size_t>(cfg.n_head) * static_cast<std::size_t>(cfg.kv_lora_rank)},
      {"indexer_pool_k-3", n_pools * static_cast<std::size_t>(cfg.idx_key_dim)},
      {"indexer_score-3", t * n_pools},
      {"kqv_out-3", t * static_cast<std::size_t>(cfg.n_head) * static_cast<std::size_t>(cfg.v_head_dim)},
      {"attn_out-3", t * H},
      {"ffn_moe_weights-3", t * static_cast<std::size_t>(cfg.n_expert_used)},
      {"ffn_out-3", t * H},
      {"l_out-5", t * hc * H},
      {"result_norm", t * H},
      {"result_output", t * static_cast<std::size_t>(cfg.vocab_size)},
  };
}

// Writes a minimal 1-layer KDA + dense-FFN GGUF v3 fixture with hot gate/up weights so SwiGLU clamp (>10) fires.
void write_hot_swiglu_gguf(const std::filesystem::path& path) {
  auto put_u32 = [](std::vector<std::uint8_t>& b, std::uint32_t v) {
    const std::size_t off = b.size();
    b.resize(off + 4);
    std::memcpy(b.data() + off, &v, 4);
  };
  auto put_i32 = [](std::vector<std::uint8_t>& b, std::int32_t v) {
    const std::size_t off = b.size();
    b.resize(off + 4);
    std::memcpy(b.data() + off, &v, 4);
  };
  auto put_u64 = [](std::vector<std::uint8_t>& b, std::uint64_t v) {
    const std::size_t off = b.size();
    b.resize(off + 8);
    std::memcpy(b.data() + off, &v, 8);
  };
  auto put_f32 = [](std::vector<std::uint8_t>& b, float v) {
    const std::size_t off = b.size();
    b.resize(off + 4);
    std::memcpy(b.data() + off, &v, 4);
  };
  auto put_str = [&](std::vector<std::uint8_t>& b, std::string_view s) {
    put_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
  };

  struct KV {
    std::string k;
    std::vector<std::uint8_t> v;
  };
  std::vector<KV> kvs;
  auto kv_str = [&](std::string k, std::string_view val) {
    std::vector<std::uint8_t> b;
    put_u32(b, 8);
    put_str(b, val);
    kvs.push_back({std::move(k), std::move(b)});
  };
  auto kv_u32 = [&](std::string k, std::uint32_t val) {
    std::vector<std::uint8_t> b;
    put_u32(b, 4);
    put_u32(b, val);
    kvs.push_back({std::move(k), std::move(b)});
  };
  auto kv_f32 = [&](std::string k, float val) {
    std::vector<std::uint8_t> b;
    put_u32(b, 6);
    put_f32(b, val);
    kvs.push_back({std::move(k), std::move(b)});
  };
  auto kv_bool = [&](std::string k, bool val) {
    std::vector<std::uint8_t> b;
    put_u32(b, 7);
    b.push_back(val ? 1 : 0);
    kvs.push_back({std::move(k), std::move(b)});
  };
  auto kv_i32_arr = [&](std::string k, std::initializer_list<std::int32_t> vals) {
    std::vector<std::uint8_t> b;
    put_u32(b, 9);
    put_u32(b, 5);
    put_u64(b, vals.size());
    for (std::int32_t v : vals) put_i32(b, v);
    kvs.push_back({std::move(k), std::move(b)});
  };
  auto kv_f32_arr = [&](std::string k, std::initializer_list<float> vals) {
    std::vector<std::uint8_t> b;
    put_u32(b, 9);
    put_u32(b, 6);
    put_u64(b, vals.size());
    for (float v : vals) put_f32(b, v);
    kvs.push_back({std::move(k), std::move(b)});
  };

  kv_str("general.architecture", "glm5-next");
  kv_u32("general.alignment", 32);
  kv_u32("glm5-next.embedding_length", 4);
  kv_u32("glm5-next.block_count", 1);
  kv_u32("glm5-next.vocab_size", 4);
  kv_u32("glm5-next.attention.head_count", 1);
  kv_i32_arr("glm5-next.attention.head_count_kv", {0});
  kv_u32("glm5-next.attention.key_length_mla", 4);
  kv_u32("glm5-next.attention.value_length_mla", 4);
  kv_u32("glm5-next.attention.q_lora_rank", 4);
  kv_u32("glm5-next.attention.kv_lora_rank", 4);
  kv_u32("glm5-next.rope.dimension_count", 0);
  kv_u32("glm5-next.ssm.conv_kernel", 4);
  kv_u32("glm5-next.kda.head_dim", 4);
  kv_f32("glm5-next.kda.gate_lower_bound", -5.0f);
  kv_u32("glm5-next.expert_count", 2);
  kv_u32("glm5-next.expert_used_count", 1);
  kv_i32_arr("glm5-next.expert_feed_forward_length", {4});
  kv_u32("glm5-next.expert_shared_count", 1);
  kv_u32("glm5-next.leading_dense_block_count", 1);
  kv_u32("glm5-next.feed_forward_length", 4);
  kv_f32("glm5-next.expert_weights_scale", 2.5f);
  kv_bool("glm5-next.expert_weights_norm", true);
  kv_u32("glm5-next.expert_gating_func", 2);
  kv_u32("glm5-next.attention.indexer.head_count", 1);
  kv_u32("glm5-next.attention.indexer.key_length", 4);
  kv_u32("glm5-next.attention.indexer.top_k", 2);
  kv_u32("glm5-next.attention.indexer.kpool", 2);
  kv_bool("glm5-next.attention.indexer.kpool_select_tail", true);
  kv_i32_arr("glm5-next.attention.indexer.types", {1});
  kv_u32("glm5-next.hyper_connection.count", 4);
  kv_u32("glm5-next.hyper_connection.sinkhorn_iterations", 3);
  kv_f32("glm5-next.hyper_connection.epsilon", 1e-6f);
  kv_f32_arr("glm5-next.swiglu_clamp_exp", {10.0f});
  kv_f32_arr("glm5-next.swiglu_clamp_shexp", {10.0f});

  struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::vector<float> vals;
  };
  std::vector<TensorSpec> ts;
  auto add_const = [&](std::string name, std::vector<std::uint64_t> dims, float v) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    ts.push_back({std::move(name), std::move(dims), std::vector<float>(n, v)});
  };
  add_const("token_embd.weight", {4, 4}, 1.0f);
  add_const("output_norm.weight", {4}, 1.0f);
  // Identity output projection so directional shifts after RMSNorm show directly in logits.
  ts.push_back({"output.weight",
                {4, 4},
                {1.0f, 0.0f, 0.0f, 0.0f,  //
                 0.0f, 1.0f, 0.0f, 0.0f,  //
                 0.0f, 0.0f, 1.0f, 0.0f,  //
                 0.0f, 0.0f, 0.0f, 1.0f}});
  add_const("blk.0.attn_norm.weight", {4}, 1.0f);
  add_const("blk.0.ffn_norm.weight", {4}, 1.0f);
  add_const("blk.0.hc_attn_fn.weight", {16, 24}, 0.0f);
  add_const("blk.0.hc_attn_base.weight", {24}, 0.0f);
  add_const("blk.0.hc_attn_scale.weight", {3}, 1.0f);
  add_const("blk.0.hc_ffn_fn.weight", {16, 24}, 0.0f);
  add_const("blk.0.hc_ffn_base.weight", {24}, 0.0f);
  add_const("blk.0.hc_ffn_scale.weight", {3}, 1.0f);
  add_const("blk.0.attn_q.weight", {4, 4}, 0.0f);
  add_const("blk.0.attn_k.weight", {4, 4}, 0.0f);
  add_const("blk.0.attn_v.weight", {4, 4}, 0.0f);
  add_const("blk.0.ssm_conv1d_q.weight", {4, 1, 4}, 0.0f);
  add_const("blk.0.ssm_conv1d_k.weight", {4, 1, 4}, 0.0f);
  add_const("blk.0.ssm_conv1d_v.weight", {4, 1, 4}, 0.0f);
  add_const("blk.0.ssm_f_a.weight", {4, 4}, 0.0f);
  add_const("blk.0.ssm_f_b.weight", {4, 4}, 0.0f);
  add_const("blk.0.ssm_dt.bias", {4}, 0.0f);
  add_const("blk.0.ssm_a", {1}, -1.0f);
  add_const("blk.0.ssm_beta.weight", {4, 1}, 0.0f);
  add_const("blk.0.ssm_g_a.weight", {4, 4}, 0.0f);
  add_const("blk.0.ssm_g_b.weight", {4, 4}, 0.0f);
  add_const("blk.0.ssm_norm.weight", {4}, 1.0f);
  add_const("blk.0.attn_output.weight", {4, 4}, 0.0f);
  // Channel 0 stays below limit (sum=5.0 < 10.0); channel 1 exceeds limit (sum=20.0 > 10.0) so clamping
  // changes direction across dimensions rather than merely scaling RMSNorm uniformly.
  const std::vector<float> asym_gu = {
      1.25f, 1.25f, 1.25f, 1.25f,  //
      5.0f,  5.0f,  5.0f,  5.0f,   //
      0.0f,  0.0f,  0.0f,  0.0f,   //
      0.0f,  0.0f,  0.0f,  0.0f,
  };
  ts.push_back({"blk.0.ffn_gate.weight", {4, 4}, asym_gu});
  ts.push_back({"blk.0.ffn_up.weight", {4, 4}, asym_gu});
  ts.push_back({"blk.0.ffn_down.weight",
                {4, 4},
                {1.0f, 0.0f, 0.0f, 0.0f,  //
                 0.0f, 1.0f, 0.0f, 0.0f,  //
                 0.0f, 0.0f, 1.0f, 0.0f,  //
                 0.0f, 0.0f, 0.0f, 1.0f}});

  std::vector<std::uint8_t> hdr;
  put_u32(hdr, 0x46554747u);
  put_u32(hdr, 3);
  put_u64(hdr, ts.size());
  put_u64(hdr, kvs.size());
  for (const auto& kv : kvs) {
    put_str(hdr, kv.k);
    hdr.insert(hdr.end(), kv.v.begin(), kv.v.end());
  }
  std::uint64_t data_off = 0;
  std::vector<std::uint8_t> payload;
  for (const auto& t : ts) {
    put_str(hdr, t.name);
    put_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
    for (auto d : t.dims) put_u64(hdr, d);
    put_u32(hdr, 0);  // F32
    put_u64(hdr, data_off);
    const std::size_t nbytes = t.vals.size() * sizeof(float);
    const std::size_t old_sz = payload.size();
    payload.resize(old_sz + nbytes);
    std::memcpy(payload.data() + old_sz, t.vals.data(), nbytes);
    const std::size_t pad = (32 - (payload.size() % 32)) % 32;
    payload.resize(payload.size() + pad, 0);
    data_off = payload.size();
  }
  const std::size_t hdr_pad = (32 - (hdr.size() % 32)) % 32;
  hdr.resize(hdr.size() + hdr_pad, 0);

  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

}  // namespace

int main() {
  std::filesystem::path maya_dir = ingine::test::home_path("dev_genius/engines/atlas-v6-refs/project-maya");
  if (const char* env = std::getenv("GLM5_MAYA_DIR"); env != nullptr && *env) maya_dir = env;

  const std::filesystem::path gguf_path = maya_dir / "data" / "glm5-synth.gguf";
  const std::filesystem::path dumps8_dir = maya_dir / "data" / "glm5-synth-dumps";
  const std::filesystem::path dumps12_dir = maya_dir / "data" / "glm5-synth-dumps12";
  if (!std::filesystem::is_regular_file(gguf_path) ||
      !std::filesystem::is_regular_file(dumps8_dir / "result_output.f32") ||
      !std::filesystem::is_regular_file(dumps12_dir / "result_output.f32")) {
    std::printf("glm5_ref_cpu: skip (missing %s)\n", gguf_path.string().c_str());
    return 77;
  }

  const Glm5GgufSet set(gguf_path);
  const Glm5Config cfg = Glm5Config::from_gguf_metadata(set.metadata());
  validate_glm5_gguf_tensors(cfg, set);

  check(set.tensor_count() == 184, "glm5-synth.gguf tensor count == 184");
  check(cfg.n_layers == 6 && cfg.num_kda_layers() == 4 && cfg.num_dsa_layers() == 2, "6L = 4 KDA + 2 DSA");
  check(cfg.n_expert == 12 && cfg.n_expert_used == 3 && cfg.n_layer_dense_lead == 1, "12E top-3 + 1 dense lead");

  // 1. 8-token teacher-forced parity against every key seam dump
  const std::vector<std::int32_t> prompt8 = {1, 2, 3, 4, 5, 6, 7, 8};
  Glm5ForwardTrace trace8;
  const std::vector<float> logits8 = glm5_forward_cpu(cfg, set, prompt8, &trace8);
  const std::vector<float> oracle8 =
      read_f32_file_strict(dumps8_dir / "result_output.f32", 8 * static_cast<std::size_t>(cfg.vocab_size));
  check(logits8.size() == oracle8.size(), "logits8 size matches oracle dump");

  for (const auto& [seam, want_elems] : synth_8tok_seam_specs(cfg)) {
    const auto want = read_f32_file_strict(dumps8_dir / (seam + ".f32"), want_elems);
    const auto it = trace8.seams.find(seam);
    check(it != trace8.seams.end() && it->second.size() == want.size(), "seam present & sized: " + seam);
    if (it != trace8.seams.end() && it->second.size() == want.size()) {
      const double diff = compute_max_abs_diff(it->second, want);
      check(std::isfinite(diff) && diff < 1e-4, "seam " + seam + " max |diff| < 1e-4 (got " + std::to_string(diff) + ")");
    }
  }

  for (int t = 0; t < 8; ++t) {
    const std::int32_t got_am = argmax_row(logits8.data() + static_cast<std::size_t>(t) * cfg.vocab_size, cfg.vocab_size);
    const std::int32_t want_am = argmax_row(oracle8.data() + static_cast<std::size_t>(t) * cfg.vocab_size, cfg.vocab_size);
    check(got_am == want_am, "token " + std::to_string(t) + " argmax matches oracle (" + std::to_string(got_am) + ")");
  }

  // 2. 4-step greedy continuation from prompt8 matches glm5-synth-dumps12
  const std::vector<float> oracle12 =
      read_f32_file_strict(dumps12_dir / "result_output.f32", 12 * static_cast<std::size_t>(cfg.vocab_size));
  std::vector<std::int32_t> chain = prompt8;
  for (int step = 0; step < 4; ++step) {
    const auto step_logits = glm5_forward_cpu(cfg, set, chain);
    const int pos = static_cast<int>(chain.size()) - 1;
    const std::int32_t next_tok = argmax_row(step_logits.data() + static_cast<std::size_t>(pos) * cfg.vocab_size,
                                             cfg.vocab_size);
    const std::int32_t want_tok = argmax_row(oracle12.data() + static_cast<std::size_t>(pos) * cfg.vocab_size,
                                             cfg.vocab_size);
    check(next_tok == want_tok, "greedy step " + std::to_string(step) + " == " + std::to_string(want_tok));
    chain.push_back(next_tok);
  }
  check(chain == std::vector<std::int32_t>({1, 2, 3, 4, 5, 6, 7, 8, 98, 162, 57, 401}),
        "4-token greedy chain == {98, 162, 57, 401}");

  // 3. Bitwise determinism across interleaved calls
  const std::vector<float> other = glm5_forward_cpu(cfg, set, std::vector<std::int32_t>{11, 12, 13, 14});
  (void)other;
  const std::vector<float> logits8_repeat = glm5_forward_cpu(cfg, set, prompt8);
  check(logits8 == logits8_repeat, "repeat forward is bitwise identical");

  // 4. Negative ablations: every structural bug must materially move finite same-sized logits (> 1e-3)
  auto check_ablation = [&](const char* name, const Glm5RefAblations& abl) {
    const auto bad_logits = glm5_forward_cpu(cfg, set, prompt8, nullptr, abl);
    const auto ctrl = evaluate_negative_control_shift(bad_logits, logits8, 1e-3);
    check(ctrl.passed, std::string("negative ablation ") + name + " shifts finite same-sized logits > 1e-3");
  };
  {
    Glm5RefAblations a;
    a.skip_sinkhorn = true;
    check_ablation("skip_sinkhorn", a);
  }
  {
    Glm5RefAblations a;
    a.per_stream_norm = true;
    check_ablation("per_stream_norm", a);
  }
  {
    Glm5RefAblations a;
    a.biased_router_weights = true;
    check_ablation("biased_router_weights", a);
  }
  {
    Glm5RefAblations a;
    a.skip_kda_delta = true;
    check_ablation("skip_kda_delta", a);
  }
  {
    Glm5RefAblations a;
    a.skip_dsa_tail = true;
    check_ablation("skip_dsa_tail", a);
  }
  {
    const std::filesystem::path hot_path = std::filesystem::temp_directory_path() / "glm5_hot_swiglu_test.gguf";
    write_hot_swiglu_gguf(hot_path);
    const Glm5GgufSet hot_set(hot_path);
    const Glm5Config hot_cfg = Glm5Config::from_gguf_metadata(hot_set.metadata());
    validate_glm5_gguf_tensors(hot_cfg, hot_set);
    const auto clamped = glm5_forward_cpu(hot_cfg, hot_set, std::vector<std::int32_t>{0});
    Glm5RefAblations a;
    a.no_swiglu_clamp = true;
    const auto unclamped = glm5_forward_cpu(hot_cfg, hot_set, std::vector<std::int32_t>{0}, nullptr, a);
    std::filesystem::remove(hot_path);
    const auto ctrl = evaluate_negative_control_shift(unclamped, clamped, 1e-3);
    check(ctrl.passed, "negative ablation no_swiglu_clamp shifts finite same-sized logits > 1e-3");
  }

  // 5. Regression (att-6452c8cb): norm_rms_eps 1e-5 -> 2e-5 changes all 4096 finite FP32 logits
  // and must yield a distinct Glm5CacheIdentity / family_state_fingerprint and deny prefix reuse;
  // in-place GGUF mutation on an open verified set fails before returning weights/logits.
  {
    const auto synth_sha = sha256_file(gguf_path);
    const std::map<std::string, std::array<std::uint8_t, 32>> expected{{"glm5-synth.gguf", synth_sha}};
    const Glm5GgufSet verified_set = Glm5GgufSet::open_verified(gguf_path, expected);
    const Glm5VerifiedCheckpoint cp = Glm5VerifiedCheckpoint::from_gguf_set(verified_set, expected);

    Glm5CacheProfile prof;
    prof.max_ctx = 4096;
    prof.prefill_chunk = 8;
    prof.act_dtype = Glm5ActDtype::FP32;
    prof.kv_format = Glm5KvFormat::BF16;
    prof.indexer_format = Glm5IndexerFormat::FP32;
    prof.kda_state_dtype = Glm5KdaStateDtype::FP32;
    prof.state_abi_version = kGlm5StateAbiVersion;
    prof.runtime_profile = "cpu-ref-fp64-v1";

    Glm5Config cfg_2e5 = cfg;
    cfg_2e5.norm_rms_eps = 2e-5f;
    const std::vector<float> logits8_2e5 = glm5_forward_cpu(cfg_2e5, verified_set, prompt8);
    check(logits8.size() == 4096 && logits8_2e5.size() == 4096, "8-token synthetic logits have 4096 FP32 values");
    std::size_t finite_a = 0;
    std::size_t finite_b = 0;
    std::size_t changed = 0;
    for (std::size_t i = 0; i < logits8.size() && i < logits8_2e5.size(); ++i) {
      if (std::isfinite(logits8[i])) ++finite_a;
      if (std::isfinite(logits8_2e5[i])) ++finite_b;
      if (logits8[i] != logits8_2e5[i]) ++changed;
    }
    check(finite_a == 4096 && finite_b == 4096 && changed == 4096,
          "norm_rms_eps 1e-5 -> 2e-5 changes all 4096 finite FP32 logits (changed=" + std::to_string(changed) + ")");

    const Glm5CacheIdentity id_1e5 = Glm5CacheIdentity::from_config(cfg, cp, prof);
    const Glm5CacheIdentity id_2e5 = Glm5CacheIdentity::from_config(cfg_2e5, cp, prof);
    const Glm5PrefixSnapshotMeta snap_1e5 = make_prefix_snapshot_meta(id_1e5, prompt8, true);

    check(id_1e5 != id_2e5, "norm_rms_eps change produces distinct Glm5CacheIdentity");
    check(id_1e5.effective_config_sha256 != id_2e5.effective_config_sha256,
          "norm_rms_eps change produces distinct effective_config_sha256");
    check(id_1e5.family_state_fingerprint() != id_2e5.family_state_fingerprint(),
          "norm_rms_eps change produces distinct family_state_fingerprint");
    check(glm5_can_reuse_prefix(snap_1e5, id_1e5, verified_set, prompt8),
          "identical norm_rms_eps with unmutated verified set permits live prefix reuse");
    check(!glm5_can_reuse_resident_prefix(snap_1e5, id_1e5, prompt8),
          "disk-backed GGUF identity fails closed in resident-only metadata helper");
    check(!glm5_can_reuse_resident_prefix(snap_1e5, id_2e5, prompt8),
          "disk-backed GGUF norm_rms_eps mismatch fails closed in resident-only helper");
    check(!glm5_can_reuse_prefix(snap_1e5, id_2e5, verified_set, prompt8),
          "norm_rms_eps 1e-5 -> 2e-5 blocks live prefix reuse");

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() /
        ("ingine_glm5_ref_mut_" + std::to_string(static_cast<long>(::getpid())));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct Cleanup {
      std::filesystem::path d;
      ~Cleanup() { std::filesystem::remove_all(d); }
    } cleanup{tmp_dir};

    const std::filesystem::path tmp_gguf = tmp_dir / "glm5-synth.gguf";
    std::filesystem::copy_file(gguf_path, tmp_gguf, std::filesystem::copy_options::overwrite_existing);
    Glm5GgufSet copy_set = Glm5GgufSet::open_verified(tmp_gguf, expected);
    const std::uint64_t tok_off =
        copy_set.shards()[0].data_start() + copy_set.at_tensor("token_embd.weight").offset;
    {
      std::fstream f(tmp_gguf, std::ios::in | std::ios::out | std::ios::binary);
      f.seekg(static_cast<std::streamoff>(tok_off), std::ios::beg);
      char b = 0;
      f.read(&b, 1);
      b ^= 0x01;
      f.seekp(static_cast<std::streamoff>(tok_off), std::ios::beg);
      f.write(&b, 1);
      f.flush();
    }
    bool threw = false;
    try {
      (void)glm5_forward_cpu(cfg, copy_set, prompt8);
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw, "glm5_forward_cpu throws before returning weights/logits on in-place mutated verified GGUF");
  }

  std::printf("glm5_ref_cpu: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
