// Phase 0 CPU qualification tests for Qwen3.8-Flash-Next (qwen4exp, #849):
//   1. ModelFamily::Qwen4Exp detection & synthetic 2-shard GGUF header/pin verification (positive + fail-closed)
//   2. GGML row dequantizers (F32, F16, BF16, Q4_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K)
//   3. Exact PLE 64-bit XOR-multiply n-gram hash + EOS segment reset + dilated depthwise causal conv1d
//   4. QSA block-4 indexer dense equivalence & sparse top-k selection (always-visible tail + top blocks)
//   5. End-to-end 4-layer Qwen4ExpMiniModelCpu (GDN + PLE + GDN + FullAttn+QSA + Top-2 MoE + shared expert)
//   6. Real client-host 6-shard UD-Q6_K_XL schema + streaming pread Layer 0..3 CPU forward (when INGINE_QWEN4EXP_GGUF_DIR set)
#include "backends/qwen4exp/qwen4exp_config.h"
#include "backends/qwen4exp/qwen4exp_cpu_ops.h"
#include "backends/qwen4exp/qwen4exp_elastic_safetensors.h"
#include "backends/qwen4exp/qwen4exp_gguf.h"
#include "ingine/model_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {

using namespace ingine::backends::qwen4exp;
using ingine::model::CheckpointFormat;
using ingine::model::CheckpointPinSpec;
using ingine::model::ExpectedShardDigest;
using ingine::model::ModelFamily;
using ingine::model::VerificationLevel;
using ingine::model::detect_checkpoint_format;
using ingine::model::detect_model_family;
using ingine::model::parse_model_family;
using ingine::model::to_string;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

#define CHECK_THROWS(expr)                                                                  \
  do {                                                                                      \
    bool threw_ = false;                                                                    \
    try {                                                                                   \
      (void)(expr);                                                                         \
    } catch (const std::exception&) {                                                       \
      threw_ = true;                                                                        \
    }                                                                                       \
    if (!threw_) {                                                                          \
      std::fprintf(stderr, "%s:%d: expected exception: %s\n", __FILE__, __LINE__, #expr);   \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const char* tag) {
    path = std::filesystem::temp_directory_path() /
           (std::string("ingine_test_q4exp_") + tag + "_" + std::to_string(::getpid()));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

struct GgufWriter {
  std::vector<std::uint8_t> buf;

  template <typename T>
  void put(T v) {
    const std::size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
  }

  void put_bytes(const void* p, std::size_t n) {
    const std::size_t off = buf.size();
    buf.resize(off + n);
    if (n > 0) std::memcpy(buf.data() + off, p, n);
  }

  void put_str(std::string_view s) {
    put<std::uint64_t>(s.size());
    put_bytes(s.data(), s.size());
  }

  void kv_str(std::string_view k, std::string_view v) {
    put_str(k);
    put<std::uint32_t>(8);
    put_str(v);
  }
  void kv_u32(std::string_view k, std::uint32_t v) {
    put_str(k);
    put<std::uint32_t>(4);
    put<std::uint32_t>(v);
  }
  void kv_f32(std::string_view k, float v) {
    put_str(k);
    put<std::uint32_t>(6);
    put<float>(v);
  }
  void kv_u32_arr(std::string_view k, const std::vector<std::uint32_t>& a) {
    put_str(k);
    put<std::uint32_t>(9);
    put<std::uint32_t>(4);
    put<std::uint64_t>(a.size());
    for (std::uint32_t x : a) put<std::uint32_t>(x);
  }
  void kv_u64_arr(std::string_view k, const std::vector<std::uint64_t>& a) {
    put_str(k);
    put<std::uint32_t>(9);
    put<std::uint32_t>(10);
    put<std::uint64_t>(a.size());
    for (std::uint64_t x : a) put<std::uint64_t>(x);
  }
  void align32() {
    while ((buf.size() % 32) != 0) buf.push_back(0);
  }
};

std::uint16_t f32_to_fp16_simple(float x) {
  // Exact for small normal values like 1.0, 0.5, 0.25, 2.0.
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
  const std::uint32_t mant = (bits >> 13) & 0x03ffu;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | mant);
}

void write_synthetic_qwen4exp_shards(const std::filesystem::path& dir, std::string_view arch = "qwen4exp") {
  // Tiny 2-layer qwen4exp (L0 linear, L1 full+QSA, PLE on L0) split across 2 shards.
  // H=32, hc=2 (hc_dim=64), hc_lr=8, V=16, E=4, K=2, ff_e=32, ff_s=32, ssm_k=4, state=8, ng=2, dt=4, inner=32,
  // attn heads=4, kv=2, hd=16, rot=8, idx_h=2, idx_k=16, ple: ngram=3, hpg=4 -> 8 heads * 4 = 32 == H.
  struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type_id;
    std::vector<std::uint8_t> payload;
  };
  auto make_f32 = [](std::string name, std::vector<std::uint64_t> dims, float val) {
    std::uint64_t n = 1;
    for (auto d : dims) n *= d;
    std::vector<std::uint8_t> raw(n * 4);
    for (std::uint64_t i = 0; i < n; ++i) std::memcpy(raw.data() + i * 4, &val, 4);
    return TensorSpec{std::move(name), std::move(dims), 0u, std::move(raw)};
  };
  auto make_q8_0 = [](std::string name, std::vector<std::uint64_t> dims, std::int8_t qv) {
    std::uint64_t n = 1;
    for (auto d : dims) n *= d;
    CHECK(n % 32 == 0);
    const std::uint64_t nb = n / 32;
    std::vector<std::uint8_t> raw(nb * 34);
    const std::uint16_t d = f32_to_fp16_simple(0.25f);
    for (std::uint64_t b = 0; b < nb; ++b) {
      std::uint8_t* p = raw.data() + b * 34;
      p[0] = static_cast<std::uint8_t>(d & 0xffu);
      p[1] = static_cast<std::uint8_t>(d >> 8);
      std::memset(p + 2, static_cast<std::uint8_t>(qv), 32);
    }
    return TensorSpec{std::move(name), std::move(dims), 8u, std::move(raw)};
  };

  std::vector<TensorSpec> s1, s2;
  s1.push_back(make_q8_0("token_embd.weight", {32, 16}, 2));
  s1.push_back(make_q8_0("output.weight", {32, 16}, 1));
  s1.push_back(make_f32("output_hc_norm.weight", {64}, 1.0f));
  s1.push_back(make_q8_0("output_hc_down.weight", {64, 8}, 1));
  s1.push_back(make_f32("output_hc_up.weight", {8, 64}, 0.1f));
  s1.push_back(make_f32("per_layer_token_embd.weight", {4, 240}, 0.05f));

  auto add_layer = [&](std::vector<TensorSpec>& dst, int il, bool linear, bool ple) {
    const std::string p = "blk." + std::to_string(il) + ".";
    dst.push_back(make_f32(p + "hc_attn_norm.weight", {64}, 1.0f));
    dst.push_back(make_q8_0(p + "hc_attn_down.weight", {64, 8}, 1));
    dst.push_back(make_f32(p + "hc_attn_up.weight", {8, 64}, 0.1f));
    dst.push_back(make_f32(p + "hc_attn_inject.weight", {64, 2}, 0.0f));
    dst.push_back(make_f32(p + "hc_ffn_norm.weight", {64}, 1.0f));
    dst.push_back(make_q8_0(p + "hc_ffn_down.weight", {64, 8}, 1));
    dst.push_back(make_f32(p + "hc_ffn_up.weight", {8, 64}, 0.1f));
    dst.push_back(make_f32(p + "hc_ffn_inject.weight", {64, 2}, 0.0f));
    if (linear) {
      dst.push_back(make_q8_0(p + "attn_qkv.weight", {32, 64}, 1));
      dst.push_back(make_q8_0(p + "attn_gate.weight", {32, 32}, 1));
      dst.push_back(make_f32(p + "ssm_conv1d.weight", {4, 64}, 0.25f));
      dst.push_back(make_f32(p + "ssm_dt.bias", {4}, 0.0f));
      dst.push_back(make_f32(p + "ssm_a", {4}, -0.5f));
      dst.push_back(make_f32(p + "ssm_beta.weight", {32, 4}, 0.05f));
      dst.push_back(make_f32(p + "ssm_alpha.weight", {32, 4}, 0.05f));
      dst.push_back(make_f32(p + "ssm_norm.weight", {8}, 1.0f));
      dst.push_back(make_q8_0(p + "ssm_out.weight", {32, 32}, 1));
    } else {
      dst.push_back(make_q8_0(p + "attn_q.weight", {32, 128}, 1));
      dst.push_back(make_q8_0(p + "attn_k.weight", {32, 32}, 1));
      dst.push_back(make_q8_0(p + "attn_v.weight", {32, 32}, 1));
      dst.push_back(make_q8_0(p + "attn_output.weight", {64, 32}, 1));
      dst.push_back(make_f32(p + "attn_q_norm.weight", {16}, 1.0f));
      dst.push_back(make_f32(p + "attn_k_norm.weight", {16}, 1.0f));
      dst.push_back(make_f32(p + "indexer.q_proj.weight", {32, 32}, 0.1f));
      dst.push_back(make_f32(p + "indexer.k_proj.weight", {32, 16}, 0.1f));
      dst.push_back(make_f32(p + "indexer.q_norm.weight", {16}, 1.0f));
      dst.push_back(make_f32(p + "indexer.k_norm.weight", {16}, 1.0f));
    }
    if (ple) {
      dst.push_back(make_q8_0(p + "ple_key.weight", {32, 64}, 1));
      dst.push_back(make_q8_0(p + "ple_value.weight", {32, 32}, 1));
      dst.push_back(make_f32(p + "ple_norm_key.weight", {64}, 1.0f));
      dst.push_back(make_f32(p + "ple_norm_query.weight", {64}, 1.0f));
      dst.push_back(make_f32(p + "ple_norm_conv.weight", {64}, 1.0f));
      dst.push_back(make_f32(p + "ple_conv1d.weight", {4, 64}, 0.25f));
    }
    dst.push_back(make_f32(p + "ffn_gate_inp.weight", {32, 4}, 0.1f));
    dst.push_back(make_q8_0(p + "ffn_gate_exps.weight", {32, 32, 4}, 1));
    dst.push_back(make_q8_0(p + "ffn_up_exps.weight", {32, 32, 4}, 1));
    dst.push_back(make_q8_0(p + "ffn_down_exps.weight", {32, 32, 4}, 1));
    dst.push_back(make_f32(p + "ffn_gate_inp_shexp.weight", {32}, 0.1f));
    dst.push_back(make_q8_0(p + "ffn_gate_shexp.weight", {32, 32}, 1));
    dst.push_back(make_q8_0(p + "ffn_up_shexp.weight", {32, 32}, 1));
    dst.push_back(make_q8_0(p + "ffn_down_shexp.weight", {32, 32}, 1));
  };
  add_layer(s1, 0, true, true);
  add_layer(s2, 1, false, false);

  auto emit_shard = [&](const std::filesystem::path& out_path, const std::vector<TensorSpec>& ts, bool with_kv) {
    GgufWriter w;
    w.put_bytes("GGUF", 4);
    w.put<std::uint32_t>(3);
    w.put<std::uint64_t>(ts.size());
    w.put<std::uint64_t>(with_kv ? 34 : 1);
    if (with_kv) {
      w.kv_str("general.architecture", arch);
      w.kv_str("general.name", "Qwen3.8-Flash-Next-Synth");
      w.kv_u32("qwen4exp.block_count", 2);
      w.kv_u32("qwen4exp.embedding_length", 32);
      w.kv_u32("qwen4exp.context_length", 1024);
      w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
      w.kv_u32("qwen4exp.hyper_connection.count", 2);
      w.kv_u32("qwen4exp.hyper_connection.low_rank", 8);
      w.kv_u32("qwen4exp.full_attention_interval", 2);
      w.kv_u32("qwen4exp.attention.head_count", 4);
      w.kv_u32("qwen4exp.attention.head_count_kv", 2);
      w.kv_u32("qwen4exp.attention.key_length", 16);
      w.kv_u32("qwen4exp.attention.value_length", 16);
      w.kv_u32("qwen4exp.rope.dimension_count", 8);
      w.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
      w.kv_u32_arr("qwen4exp.rope.dimension_sections", {2, 2, 0, 0});
      w.kv_u32("qwen4exp.attention.indexer.head_count", 2);
      w.kv_u32("qwen4exp.attention.indexer.key_length", 16);
      w.kv_u32("qwen4exp.attention.indexer.top_k", 8);
      w.kv_u32_arr("qwen4exp.attention.compress_ratios", {0, 4});
      w.kv_u32("qwen4exp.ssm.conv_kernel", 4);
      w.kv_u32("qwen4exp.ssm.state_size", 8);
      w.kv_u32("qwen4exp.ssm.group_count", 2);
      w.kv_u32("qwen4exp.ssm.time_step_rank", 4);
      w.kv_u32("qwen4exp.ssm.inner_size", 32);
      w.kv_u32("qwen4exp.expert_count", 4);
      w.kv_u32("qwen4exp.expert_used_count", 2);
      w.kv_u32("qwen4exp.expert_feed_forward_length", 32);
      w.kv_u32("qwen4exp.expert_shared_feed_forward_length", 32);
      w.kv_u32_arr("qwen4exp.ple.layers", {0});
      w.kv_u32("qwen4exp.ple.ngram_size", 3);
      w.kv_u32("qwen4exp.ple.heads_per_ngram", 4);
      w.kv_u32("qwen4exp.ple.conv_kernel", 4);
      w.kv_u32("qwen4exp.ple.eos_token_id", 0);
      w.kv_u32("qwen4exp.embedding_length_per_layer_input", 4);
      w.kv_u64_arr("qwen4exp.ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull});
      w.kv_u64_arr("qwen4exp.ple.head_offsets", {0, 20, 40, 60, 80, 100, 120, 140});
      w.kv_u64_arr("qwen4exp.ple.head_vocab_sizes", {19, 19, 19, 19, 19, 19, 19, 19});
      // Fix KV count in header (38 keys total).
      const std::uint64_t real_kv = 38;
      std::memcpy(w.buf.data() + 16, &real_kv, 8);
    } else {
      w.kv_str("general.architecture", arch);
    }

    std::uint64_t rel_off = 0;
    for (const auto& t : ts) {
      w.put_str(t.name);
      w.put<std::uint32_t>(static_cast<std::uint32_t>(t.dims.size()));
      for (auto d : t.dims) w.put<std::uint64_t>(d);
      w.put<std::uint32_t>(t.type_id);
      w.put<std::uint64_t>(rel_off);
      rel_off = ((rel_off + t.payload.size()) + 31ull) & ~31ull;
    }
    w.align32();
    const std::size_t data_base = w.buf.size();
    rel_off = 0;
    for (const auto& t : ts) {
      w.buf.resize(data_base + rel_off, 0);
      w.put_bytes(t.payload.data(), t.payload.size());
      rel_off = ((rel_off + t.payload.size()) + 31ull) & ~31ull;
    }
    std::ofstream out(out_path, std::ios::binary);
    CHECK(out.good());
    out.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
  };

  emit_shard(dir / "q4exp-00001-of-00002.gguf", s1, true);
  emit_shard(dir / "q4exp-00002-of-00002.gguf", s2, false);
}

void test_family_and_synthetic_gguf() {
  CHECK(std::string(to_string(ModelFamily::Qwen4Exp)) == "qwen4exp");
  CHECK(parse_model_family("qwen4exp") == ModelFamily::Qwen4Exp);
  CHECK(parse_model_family("qwen3.8-flash-next") == ModelFamily::Qwen4Exp);

  TempDir td("synth");
  write_synthetic_qwen4exp_shards(td.path);
  CHECK(detect_checkpoint_format(td.path) == CheckpointFormat::Gguf);
  CHECK(detect_model_family(td.path) == ModelFamily::Qwen4Exp);

  const auto hdr = Qwen4ExpGgufSet::inspect_headers(td.path);
  CHECK(hdr.shards().size() == 2);
  CHECK(hdr.config().num_hidden_layers == 2);
  CHECK(hdr.config().num_linear_layers == 1 && hdr.config().num_full_layers == 1);
  CHECK(hdr.config().is_ple(0) && !hdr.config().is_ple(1));
  CHECK(hdr.identity().verification_level == VerificationLevel::HeadersOnly);
  CHECK(!hdr.identity().shard_digests_verified);
  CHECK(hdr.ple_table_rows() == 240);

  // Build exact pin spec and verify PinnedVerified succeeds.
  CheckpointPinSpec pin;
  for (const auto& s : hdr.shards()) {
    pin.shards.push_back(ExpectedShardDigest{s.filename, s.file_size, sha256_file(s.path)});
  }
  const auto pinned = Qwen4ExpGgufSet::inspect_pinned(td.path, pin);
  CHECK(pinned.identity().verification_level == VerificationLevel::PinnedVerified);
  CHECK(pinned.identity().shard_digests_verified);

  // Verify streaming pread forward on both synthetic GGUF layers!
  Qwen4ExpSessionCpu sess(pinned.config());
  std::vector<float> res_in(pinned.config().hc_dim(), 0.25f);
  std::vector<float> res_mid(pinned.config().hc_dim(), 0.0f);
  std::vector<float> res_out(pinned.config().hc_dim(), 0.0f);
  forward_gguf_layer_cpu(pinned, sess, 0, 5, 0, res_in, res_mid);
  forward_gguf_layer_cpu(pinned, sess, 1, 5, 0, res_mid, res_out);
  for (float v : res_out) CHECK(std::isfinite(v));

  // Mutated pin digest must fail closed!
  CheckpointPinSpec bad_pin = pin;
  bad_pin.shards[1].sha256[0] ^= 0xffu;
  CHECK_THROWS(Qwen4ExpGgufSet::inspect_pinned(td.path, bad_pin));

  // Missing shard must fail closed!
  std::filesystem::remove(td.path / "q4exp-00002-of-00002.gguf");
  CHECK_THROWS(Qwen4ExpGgufSet::inspect_headers(td.path));

  std::printf("PASS test_family_and_synthetic_gguf\n");
}

void test_ggml_dequantizers() {
  // Q8_0: d=0.5, qs[i]=i-16
  {
    std::vector<std::uint8_t> raw(34, 0);
    const std::uint16_t d = f32_to_fp16_simple(0.5f);
    raw[0] = static_cast<std::uint8_t>(d & 0xffu);
    raw[1] = static_cast<std::uint8_t>(d >> 8);
    for (int i = 0; i < 32; ++i) raw[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(i - 16));
    std::vector<float> out(32);
    dequantize_row_to_f32(8, raw, out);
    for (int i = 0; i < 32; ++i) CHECK(std::fabs(out[i] - 0.5f * float(i - 16)) < 1e-6f);
  }
  // Q6_K: ql=0, qh=0 (so q_val = -32), sc=1, d=0.25 -> every elem == -8.0
  {
    std::vector<std::uint8_t> raw(210, 0);
    for (int i = 0; i < 16; ++i) raw[192 + i] = 1;
    const std::uint16_t d = f32_to_fp16_simple(0.25f);
    raw[208] = static_cast<std::uint8_t>(d & 0xffu);
    raw[209] = static_cast<std::uint8_t>(d >> 8);
    std::vector<float> out(256);
    dequantize_row_to_f32(14, raw, out);
    for (int i = 0; i < 256; ++i) CHECK(std::fabs(out[i] - (-8.0f)) < 1e-6f);
  }
  // BF16: 1.5f == 0x3fc0
  {
    std::vector<std::uint8_t> raw = {0xc0, 0x3f, 0x00, 0xbf};
    std::vector<float> out(2);
    dequantize_row_to_f32(30, raw, out);
    CHECK(std::fabs(out[0] - 1.5f) < 1e-6f && std::fabs(out[1] - (-0.5f)) < 1e-6f);
  }
  // Q4_0: d=0.5, all nibbles=10 -> (10-8)*0.5 = 1.0
  {
    std::vector<std::uint8_t> raw(18, 0xaa);
    const std::uint16_t d = f32_to_fp16_simple(0.5f);
    raw[0] = static_cast<std::uint8_t>(d & 0xffu);
    raw[1] = static_cast<std::uint8_t>(d >> 8);
    std::vector<float> out(32);
    dequantize_row_to_f32(2, raw, out);
    for (float v : out) CHECK(std::fabs(v - 1.0f) < 1e-6f);
  }
  // IQ4_NL: d=0.25, lo nibble=8 (lut=+1 -> +0.25), hi nibble=15 (lut=+113 -> +28.25)
  {
    std::vector<std::uint8_t> raw(18, 0xf8);
    const std::uint16_t d = f32_to_fp16_simple(0.25f);
    raw[0] = static_cast<std::uint8_t>(d & 0xffu);
    raw[1] = static_cast<std::uint8_t>(d >> 8);
    std::vector<float> out(32);
    dequantize_row_to_f32(20, raw, out);
    for (int i = 0; i < 16; ++i) CHECK(std::fabs(out[i] - 0.25f) < 1e-6f);
    for (int i = 16; i < 32; ++i) CHECK(std::fabs(out[i] - 28.25f) < 1e-6f);
  }
  // IQ4_XS: d=0.5, sh=0xaaaa (hi bits=2 -> ls=32+1=33 for all 8 sub-blocks via sl=0x11), qs=0x98 (lut +1 / +13)
  {
    std::vector<std::uint8_t> raw(136, 0x98);
    const std::uint16_t d = f32_to_fp16_simple(0.5f);
    raw[0] = static_cast<std::uint8_t>(d & 0xffu);
    raw[1] = static_cast<std::uint8_t>(d >> 8);
    raw[2] = 0xaa;
    raw[3] = 0xaa;
    for (int i = 4; i < 8; ++i) raw[i] = 0x11;
    std::vector<float> out(256);
    dequantize_row_to_f32(23, raw, out);
    for (int ib = 0; ib < 8; ++ib) {
      for (int j = 0; j < 16; ++j) CHECK(std::fabs(out[32 * ib + j] - 0.5f) < 1e-6f);
      for (int j = 16; j < 32; ++j) CHECK(std::fabs(out[32 * ib + j] - 6.5f) < 1e-6f);
    }
  }
  std::printf("PASS test_ggml_dequantizers\n");
}

void test_ple_hash_and_eos_semantics() {
  const auto m = Qwen4ExpMiniModelCpu::make_synthetic(77u);
  const auto& c = m.config();
  std::vector<std::int32_t> hist;
  std::vector<std::int32_t> r0(c.ple_n_heads()), r_after_eos(c.ple_n_heads()), r_on_eos(c.ple_n_heads());

  // Fresh sequence: token 7 sees predecessors (eos, eos).
  ple_hash_step(c, 7, hist, r0);
  // Feed token 9, then EOS (0), then token 7: token 7 sees (eos, eos) -> MUST match r0 bit-for-bit!
  std::vector<std::int32_t> tmp(c.ple_n_heads());
  ple_hash_step(c, 9, hist, tmp);
  ple_hash_step(c, 0, hist, r_on_eos);  // token's own EOS does NOT reset predecessors (9, 7)!
  ple_hash_step(c, 7, hist, r_after_eos);
  CHECK(r0 == r_after_eos);

  // Verify token's own EOS kept (9, 7) predecessors (differs from fresh EOS seeing (eos, eos)).
  std::vector<std::int32_t> fresh_hist, r_fresh_eos(c.ple_n_heads());
  ple_hash_step(c, 0, fresh_hist, r_fresh_eos);
  CHECK(r_on_eos != r_fresh_eos);
  std::printf("PASS test_ple_hash_and_eos_semantics\n");
}

void test_qsa_dense_and_sparse() {
  const int idx_h = 2, idx_d = 16, rot = 8, r = 4, top_k = 8;
  std::vector<float> q_norm(idx_d, 1.0f), k_norm(idx_d, 1.0f);
  std::vector<float> idx_cache;
  // Width = top_k + r - 1 = 11.
  // For pos = 0..10 (n_kv <= 11): exact dense [0..pos].
  for (int pos = 0; pos <= 10; ++pos) {
    std::vector<float> q(idx_h * idx_d, 0.25f), k(idx_d, 0.25f);
    const auto sel =
        qsa_select_positions_f32(q, k, q_norm, k_norm, 1e-6f, 1e7f, rot, idx_h, idx_d, r, top_k, pos, idx_cache);
    CHECK(static_cast<int>(sel.size()) == pos + 1);
    for (int i = 0; i <= pos; ++i) CHECK(sel[i] == i);
  }
  // At pos = 13 (n_kv = 14 > 11): complete blocks are 0=[0..3], 1=[4..7], 2=[8..11], tail=[12, 13].
  // Tail [12, 13] MUST always be included, and total count == 11 (2 complete blocks + 2 tail? Wait: 11 = 2*4 + 2 + 1).
  for (int pos = 11; pos <= 13; ++pos) {
    std::vector<float> q(idx_h * idx_d, 0.25f), k(idx_d, (pos >= 8 && pos < 12) ? 2.0f : -1.0f);
    const auto sel =
        qsa_select_positions_f32(q, k, q_norm, k_norm, 1e-6f, 1e7f, rot, idx_h, idx_d, r, top_k, pos, idx_cache);
    CHECK(static_cast<int>(sel.size()) == 11);
    if (pos == 13) {
      CHECK(std::find(sel.begin(), sel.end(), 12) != sel.end());
      CHECK(std::find(sel.begin(), sel.end(), 13) != sel.end());
    }
  }
  std::printf("PASS test_qsa_dense_and_sparse\n");
}

void test_mini_model_e2e() {
  const auto model = Qwen4ExpMiniModelCpu::make_synthetic(20261126u, /*top_k_budget=*/8);
  const std::vector<std::int32_t> seq = {3, 7, 11, 2, 19, 5, 13, 17, 23, 29, 31, 37, 41, 43, 47, 53};

  Qwen4ExpSessionCpu s1(model.config());
  const auto logits1 = model.forward_sequence_last_logits(s1, seq);
  CHECK(logits1.size() == static_cast<std::size_t>(model.config().vocab_size));
  for (float v : logits1) CHECK(std::isfinite(v));

  // Resetting session reproduces bit-identical logits.
  s1.reset();
  const auto logits2 = model.forward_sequence_last_logits(s1, seq);
  CHECK(logits1 == logits2);
  std::printf("PASS test_mini_model_e2e\n");
}

void test_real_client_host_ud_q6_k_xl() {
  const char* env = std::getenv("INGINE_QWEN4EXP_GGUF_DIR");
  if (!env || !*env || !std::filesystem::is_directory(env)) {
    std::printf("SKIP test_real_client_host_ud_q6_k_xl (INGINE_QWEN4EXP_GGUF_DIR unset or absent)\n");
    return;
  }
  const std::filesystem::path dir(env);
  CHECK(detect_checkpoint_format(dir) == CheckpointFormat::Gguf);
  CHECK(detect_model_family(dir) == ModelFamily::Qwen4Exp);

  const auto gguf = Qwen4ExpGgufSet::inspect_headers(dir);
  const auto& c = gguf.config();
  CHECK(gguf.shards().size() == 6);
  CHECK(gguf.tensors().size() == 1224);
  CHECK(c.num_hidden_layers == 48);
  CHECK(c.hidden_size == 2560);
  CHECK(c.vocab_size == 248320);
  CHECK(c.expert_count == 512 && c.expert_used_count == 10);
  CHECK(c.hc_mult == 4 && c.hc_low_rank == 320);
  CHECK(c.num_linear_layers == 36 && c.num_full_layers == 12);
  CHECK(c.is_ple(1) && !c.is_ple(0));
  CHECK(gguf.ple_table_rows() == 320001536ull);

  // Execute real streaming pread Layer 0 (GDN), Layer 1 (GDN+PLE), Layer 2 (GDN), Layer 3 (FullAttn+QSA)
  // on 2 tokens directly from the 169 GB UD-Q6_K_XL shards!
  Qwen4ExpSessionCpu sess(c);
  const auto& tok_t = gguf.require_tensor("token_embd.weight");
  const std::vector<std::int32_t> prompt = {9707, 1917};  // real Qwen tokens ("Hello", " world")
  std::vector<float> emb(static_cast<std::size_t>(c.hidden_size));
  std::vector<float> res_a(static_cast<std::size_t>(c.hc_dim()));
  std::vector<float> res_b(static_cast<std::size_t>(c.hc_dim()));

  for (int pos = 0; pos < static_cast<int>(prompt.size()); ++pos) {
    gguf.read_tensor_row_f32(tok_t, static_cast<std::uint64_t>(prompt[pos]), emb);
    for (int stream = 0; stream < c.hc_mult; ++stream) {
      std::copy_n(emb.data(), c.hidden_size, res_a.data() + static_cast<std::size_t>(stream) * c.hidden_size);
    }
    for (int il = 0; il < 4; ++il) {
      forward_gguf_layer_cpu(gguf, sess, il, prompt[pos], pos, res_a, res_b);
      res_a.swap(res_b);
    }
    double l2 = 0.0;
    for (float v : res_a) {
      CHECK(std::isfinite(v));
      l2 += double(v) * double(v);
    }
    CHECK(l2 > 0.0);
    std::printf("  real UD-Q6_K_XL pos=%d tok=%d L0..L3 out_l2=%.4f\n", pos, prompt[pos], std::sqrt(l2));
  }
  std::printf("PASS test_real_client_host_ud_q6_k_xl (6 shards, 1224 tensors, L0..L3 streaming forward verified)\n");
}

void write_tiny_safetensors(const std::filesystem::path& path,
                            const std::vector<std::tuple<std::string, std::string, std::vector<std::int64_t>,
                                                         std::vector<std::uint8_t>>>& entries) {
  std::string hdr = "{";
  std::uint64_t off = 0;
  std::vector<std::uint8_t> payload;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const auto& [name, dtype, shape, bytes] = entries[i];
    if (i > 0) hdr += ",";
    hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
    for (std::size_t j = 0; j < shape.size(); ++j) {
      if (j > 0) hdr += ",";
      hdr += std::to_string(shape[j]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes.size()) + "]}";
    off += bytes.size();
    payload.insert(payload.end(), bytes.begin(), bytes.end());
  }
  hdr += "}";
  std::ofstream out(path, std::ios::binary);
  CHECK(out.good());
  const std::uint64_t hlen = hdr.size();
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

struct StTensor {
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

struct SyntheticElasticPack {
  std::map<std::string, StTensor> model_tensors;
  std::vector<std::map<std::string, StTensor>> ple_chunks;
  std::map<std::string, std::string> qlayers_json;  // prefix -> raw JSON object string
  std::string ple_format = "nvfp4";
  int ple_chunk_rows = 2;
  int hidden_size = 32;
  int expert_count = 4;
  int expert_ffn_length = 32;
  int shared_expert_ffn_length = 32;
  int ple_head_dim = 16;

  static std::vector<std::uint8_t> f32_bytes(std::size_t n, float v) {
    std::vector<std::uint8_t> b(n * sizeof(float));
    for (std::size_t i = 0; i < n; ++i) std::memcpy(b.data() + i * sizeof(float), &v, sizeof(float));
    return b;
  }

  static std::vector<std::uint8_t> bf16_bytes(std::size_t n, float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const std::uint16_t h = static_cast<std::uint16_t>(bits >> 16);
    std::vector<std::uint8_t> b(n * 2);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 2, &h, 2);
    return b;
  }

  void add_f32(const std::string& name, std::vector<std::int64_t> shape, float val = 1.0f) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    model_tensors[name] = StTensor{"F32", std::move(shape), f32_bytes(n, val)};
  }

  void add_bf16(const std::string& name, std::vector<std::int64_t> shape, float val = 0.25f) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    model_tensors[name] = StTensor{"BF16", std::move(shape), bf16_bytes(n, val)};
  }

  void add_fp8(const std::string& prefix, int out_f, int in_f, float scale = 1.0f) {
    model_tensors[prefix + ".weight"] =
        StTensor{"F8_E4M3", {out_f, in_f}, std::vector<std::uint8_t>(static_cast<std::size_t>(out_f) * in_f, 0x38u)};
    model_tensors[prefix + ".weight_scale"] = StTensor{"F32", {}, f32_bytes(1, scale)};
    qlayers_json[prefix] = R"({"quant_algo":"FP8"})";
  }

  void add_packed_2d(const std::string& prefix, const std::string& algo, int out_f, int in_f,
                     std::uint8_t code_fill = 0x22u, float scale2 = 0.5f) {
    const int packed_in = (algo == "NVFP4") ? (in_f / 2) : (algo == "ATLAS3" ? (in_f * 3) / 8 : in_f / 4);
    const int scale_in = in_f / 16;
    model_tensors[prefix + ".weight"] = StTensor{
        "U8", {out_f, packed_in}, std::vector<std::uint8_t>(static_cast<std::size_t>(out_f) * packed_in, code_fill)};
    model_tensors[prefix + ".weight_scale"] = StTensor{
        "F8_E4M3", {out_f, scale_in}, std::vector<std::uint8_t>(static_cast<std::size_t>(out_f) * scale_in, 0x38u)};
    model_tensors[prefix + ".weight_scale_2"] = StTensor{"F32", {}, f32_bytes(1, scale2)};
    qlayers_json[prefix] = std::string(R"({"quant_algo":")") + algo + R"(","group_size":16})";
  }

  void add_moe_3d(const std::string& prefix, const std::string& algo, int E, int out_f, int in_f) {
    const int packed_in = (algo == "NVFP4") ? (in_f / 2) : (algo == "ATLAS3" ? (in_f * 3) / 8 : in_f / 4);
    const int scale_in = in_f / 16;
    model_tensors[prefix + ".weight"] =
        StTensor{"U8",
                 {E, out_f, packed_in},
                 std::vector<std::uint8_t>(static_cast<std::size_t>(E) * out_f * packed_in, 0x22u)};
    model_tensors[prefix + ".weight_scale"] =
        StTensor{"F8_E4M3",
                 {E, out_f, scale_in},
                 std::vector<std::uint8_t>(static_cast<std::size_t>(E) * out_f * scale_in, 0x38u)};
    model_tensors[prefix + ".weight_scale_2"] = StTensor{"F32", {E}, f32_bytes(static_cast<std::size_t>(E), 0.5f)};
    qlayers_json[prefix] =
        std::string(R"({"quant_algo":")") + algo + R"(","group_size":16,"per_expert_scale_2":true})";
  }

  static SyntheticElasticPack make_valid(bool with_ple = true, bool f32_embed = false) {
    SyntheticElasticPack pk;
    const int V = 4, H = 32, hc = 2, hc_dim = 64, hc_lr = 8;
    const int E = 4, ff_e = 32, ff_s = 32;
    const int conv_dim = 64, val_dim = 32, v_heads = 4, ssm_k = 4, ssm_state = 8;
    const int q_dim = 128, kv_dim = 32, attn_in = 64, hd = 16, idx_h = 2, idx_d = 16;

    if (f32_embed) {
      std::vector<float> vals(static_cast<std::size_t>(V) * H);
      for (std::size_t i = 0; i < vals.size(); ++i) vals[i] = static_cast<float>(i) * 0.25f;
      std::vector<std::uint8_t> raw(vals.size() * sizeof(float));
      std::memcpy(raw.data(), vals.data(), raw.size());
      pk.model_tensors["token_embd.weight"] = StTensor{"F32", {V, H}, std::move(raw)};
    } else {
      pk.add_packed_2d("token_embd", "NVFP4", V, H, 0x22u, 0.5f);
    }
    pk.add_packed_2d("output", "NVFP4", V, H, 0x22u, 0.5f);
    pk.add_f32("output_hc_norm.weight", {hc_dim}, 1.0f);
    pk.add_bf16("output_hc_down.weight", {hc_lr, hc_dim}, 0.25f);
    pk.add_f32("output_hc_up.weight", {hc_dim, hc_lr}, 0.25f);

    for (int il = 0; il < 2; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      pk.add_f32(p + "hc_attn_norm.weight", {hc_dim}, 1.0f);
      pk.add_bf16(p + "hc_attn_down.weight", {hc_lr, hc_dim});
      pk.add_f32(p + "hc_attn_up.weight", {hc_dim, hc_lr});
      pk.add_bf16(p + "hc_attn_inject.weight", {hc, hc_dim});
      pk.add_f32(p + "hc_ffn_norm.weight", {hc_dim}, 1.0f);
      pk.add_bf16(p + "hc_ffn_down.weight", {hc_lr, hc_dim});
      pk.add_f32(p + "hc_ffn_up.weight", {hc_dim, hc_lr});
      pk.add_bf16(p + "hc_ffn_inject.weight", {hc, hc_dim});

      if (il == 0) {
        if (with_ple) {
          pk.add_fp8(p + "ple_key", hc_dim, H);
          pk.add_fp8(p + "ple_value", H, H);
          pk.add_f32(p + "ple_norm_key.weight", {hc_dim});
          pk.add_f32(p + "ple_norm_query.weight", {hc_dim});
          pk.add_f32(p + "ple_norm_conv.weight", {hc_dim});
          pk.add_f32(p + "ple_conv1d.weight", {hc_dim, 4});
        }
        pk.add_fp8(p + "attn_qkv", conv_dim, H);
        pk.add_fp8(p + "attn_gate", val_dim, H);
        pk.add_bf16(p + "ssm_alpha.weight", {v_heads, H});
        pk.add_f32(p + "ssm_beta.weight", {v_heads, H});
        pk.add_fp8(p + "ssm_out", H, val_dim);
        pk.add_f32(p + "ssm_conv1d.weight", {conv_dim, ssm_k});
        pk.add_f32(p + "ssm_dt.bias", {v_heads});
        pk.add_f32(p + "ssm_a", {v_heads}, -0.5f);
        pk.add_f32(p + "ssm_norm.weight", {ssm_state});
      } else {
        pk.add_fp8(p + "attn_q", q_dim, H);
        pk.add_fp8(p + "attn_k", kv_dim, H);
        pk.add_fp8(p + "attn_v", kv_dim, H);
        pk.add_fp8(p + "attn_output", H, attn_in);
        pk.add_f32(p + "attn_q_norm.weight", {hd});
        pk.add_f32(p + "attn_k_norm.weight", {hd});
        pk.add_fp8(p + "indexer.q_proj", idx_h * idx_d, H);
        pk.add_fp8(p + "indexer.k_proj", idx_d, H);
        pk.add_f32(p + "indexer.q_norm.weight", {idx_d});
        pk.add_f32(p + "indexer.k_norm.weight", {idx_d});
      }

      pk.add_bf16(p + "ffn_gate_inp.weight", {E, H});
      pk.add_f32(p + "ffn_gate_inp_shexp.weight", {H});
      if (il == 0) {
        // Exercise NVFP4, ATLAS3, and ATLAS2 packed dense 2D weights as well as ATLAS3 routed MoE.
        pk.add_packed_2d(p + "ffn_gate_shexp", "NVFP4", ff_s, H);
        pk.add_packed_2d(p + "ffn_up_shexp", "ATLAS3", ff_s, H);
        pk.add_packed_2d(p + "ffn_down_shexp", "ATLAS2", H, ff_s);
        pk.add_moe_3d(p + "ffn_gate_exps", "ATLAS3", E, ff_e, H);
        pk.add_moe_3d(p + "ffn_up_exps", "ATLAS3", E, ff_e, H);
        pk.add_moe_3d(p + "ffn_down_exps", "ATLAS3", E, H, ff_e);
      } else {
        // Exercise FP8 shared experts + mixed NVFP4/ATLAS2/ATLAS3 routed MoE per projection.
        pk.add_fp8(p + "ffn_gate_shexp", ff_s, H);
        pk.add_fp8(p + "ffn_up_shexp", ff_s, H);
        pk.add_fp8(p + "ffn_down_shexp", H, ff_s);
        pk.add_moe_3d(p + "ffn_gate_exps", "NVFP4", E, ff_e, H);
        pk.add_moe_3d(p + "ffn_up_exps", "ATLAS2", E, ff_e, H);
        pk.add_moe_3d(p + "ffn_down_exps", "ATLAS3", E, H, ff_e);
      }
    }

    if (with_ple) {
      // Two NVFP4 PLE chunks, chunk_rows = 2, ple_head_dim = 16 (8B codes + 1B scales per row).
      pk.ple_format = "nvfp4";
      pk.ple_chunk_rows = 2;
      std::map<std::string, StTensor> ch0;
      ch0["ple.chunk_0.weight"] = StTensor{"U8", {2, 8}, std::vector<std::uint8_t>(2 * 8, 0x22u)};
      ch0["ple.chunk_0.weight_scale"] = StTensor{"F8_E4M3", {2, 1}, std::vector<std::uint8_t>(2 * 1, 0x38u)};
      ch0["ple.chunk_0.weight_scale_2"] = StTensor{"F32", {}, f32_bytes(1, 0.25f)};
      std::map<std::string, StTensor> ch1;
      ch1["ple.chunk_1.weight"] = StTensor{"U8", {2, 8}, std::vector<std::uint8_t>(2 * 8, 0xa2u)};
      ch1["ple.chunk_1.weight_scale"] = StTensor{"F8_E4M3", {2, 1}, std::vector<std::uint8_t>(2 * 1, 0x38u)};
      ch1["ple.chunk_1.weight_scale_2"] = StTensor{"F32", {}, f32_bytes(1, 0.5f)};
      pk.ple_chunks.push_back(std::move(ch0));
      pk.ple_chunks.push_back(std::move(ch1));
    } else {
      pk.ple_format = "external";
    }
    return pk;
  }

  void write_to(const std::filesystem::path& dir) const {
    using EntryTuple = std::tuple<std::string, std::string, std::vector<std::int64_t>, std::vector<std::uint8_t>>;
    std::vector<EntryTuple> m_entries;
    std::map<std::string, std::string> weight_map;
    for (const auto& [k, t] : model_tensors) {
      m_entries.emplace_back(k, t.dtype, t.shape, t.bytes);
      weight_map[k] = "model-00001-of-00001.safetensors";
    }
    write_tiny_safetensors(dir / "model-00001-of-00001.safetensors", m_entries);

    for (std::size_t i = 0; i < ple_chunks.size(); ++i) {
      const std::string fname = "ple-0000" + std::to_string(i + 1) + "-of-0000" + std::to_string(ple_chunks.size()) +
                                ".safetensors";
      std::vector<EntryTuple> p_entries;
      for (const auto& [k, t] : ple_chunks[i]) {
        p_entries.emplace_back(k, t.dtype, t.shape, t.bytes);
        weight_map[k] = fname;
      }
      write_tiny_safetensors(dir / fname, p_entries);
    }

    {
      std::ofstream cfg(dir / "config.json");
      cfg << "{\n"
          << "  \"model_type\": \"qwen4exp\",\n"
          << "  \"architectures\": [\"Qwen4ExpForCausalLM\"],\n"
          << "  \"gguf_kv\": {\n"
          << "    \"general.architecture\": \"qwen4exp\",\n"
          << "    \"general.name\": \"Qwen3.8-Flash-Next-SynthElastic\",\n"
          << "    \"qwen4exp.block_count\": 2,\n"
          << "    \"qwen4exp.embedding_length\": " << hidden_size << ",\n"
          << "    \"qwen4exp.context_length\": 128,\n"
          << "    \"qwen4exp.attention.layer_norm_rms_epsilon\": 1e-6,\n"
          << "    \"qwen4exp.hyper_connection.count\": 2,\n"
          << "    \"qwen4exp.hyper_connection.low_rank\": 8,\n"
          << "    \"qwen4exp.full_attention_interval\": 2,\n"
          << "    \"qwen4exp.attention.head_count\": 4,\n"
          << "    \"qwen4exp.attention.head_count_kv\": 2,\n"
          << "    \"qwen4exp.attention.key_length\": 16,\n"
          << "    \"qwen4exp.attention.value_length\": 16,\n"
          << "    \"qwen4exp.rope.dimension_count\": 8,\n"
          << "    \"qwen4exp.rope.freq_base\": 10000000.0,\n"
          << "    \"qwen4exp.rope.dimension_sections\": [2, 2, 0, 0],\n"
          << "    \"qwen4exp.attention.indexer.head_count\": 2,\n"
          << "    \"qwen4exp.attention.indexer.key_length\": 16,\n"
          << "    \"qwen4exp.attention.indexer.top_k\": 8,\n"
          << "    \"qwen4exp.attention.compress_ratios\": [0, 4],\n"
          << "    \"qwen4exp.ssm.conv_kernel\": 4,\n"
          << "    \"qwen4exp.ssm.state_size\": 8,\n"
          << "    \"qwen4exp.ssm.group_count\": 2,\n"
          << "    \"qwen4exp.ssm.time_step_rank\": 4,\n"
          << "    \"qwen4exp.ssm.inner_size\": 32,\n"
          << "    \"qwen4exp.expert_count\": " << expert_count << ",\n"
          << "    \"qwen4exp.expert_used_count\": 2,\n"
          << "    \"qwen4exp.expert_feed_forward_length\": " << expert_ffn_length << ",\n"
          << "    \"qwen4exp.expert_shared_feed_forward_length\": " << shared_expert_ffn_length;
      if (ple_format != "external") {
        cfg << ",\n"
            << "    \"qwen4exp.ple.layers\": [0],\n"
            << "    \"qwen4exp.ple.ngram_size\": 2,\n"
            << "    \"qwen4exp.ple.heads_per_ngram\": 2,\n"
            << "    \"qwen4exp.ple.conv_kernel\": 4,\n"
            << "    \"qwen4exp.embedding_length_per_layer_input\": " << ple_head_dim << ",\n"
            << "    \"qwen4exp.ple.eos_token_id\": 0,\n"
            << "    \"qwen4exp.ple.layer_multipliers\": [11, 13],\n"
            << "    \"qwen4exp.ple.head_offsets\": [0, 2],\n"
            << "    \"qwen4exp.ple.head_vocab_sizes\": [2, 2]";
      }
      cfg << "\n  }\n}\n";
    }
    {
      std::ofstream idx(dir / "model.safetensors.index.json");
      idx << "{\"metadata\":{\"total_size\":1024},\"weight_map\":{";
      bool first = true;
      for (const auto& [k, sf] : weight_map) {
        if (!first) idx << ",";
        first = false;
        idx << "\"" << k << "\":\"" << sf << "\"";
      }
      idx << "}}\n";
    }
    {
      std::ofstream qcfg(dir / "hf_quant_config.json");
      qcfg << "{\n"
           << "  \"producer\": {\"name\": \"atlas-ingine-elastic\", \"version\": \"1.0\"},\n"
           << "  \"quantization\": {\n"
           << "    \"quant_algo\": \"MIXED_PRECISION\",\n"
           << "    \"quantized_layers\": {";
      bool first = true;
      for (const auto& [k, vj] : qlayers_json) {
        if (!first) qcfg << ",";
        first = false;
        qcfg << "\"" << k << "\":" << vj;
      }
      qcfg << "}\n"
           << "  },\n"
           << "  \"atlas_elastic\": {\n"
           << "    \"family\": \"qwen4exp\",\n"
           << "    \"profile\": \"atlas-56g\",\n"
           << "    \"ple\": {\"format\": \"" << ple_format << "\", \"num_shards\": " << ple_chunks.size()
           << ", \"chunk_rows\": " << ple_chunk_rows << "}\n"
           << "  }\n"
           << "}\n";
    }
  }
};

void test_synthetic_elastic_safetensors() {
  TempDir td("elastic_st");
  const auto pk = SyntheticElasticPack::make_valid(/*with_ple=*/true, /*f32_embed=*/false);
  pk.write_to(td.path);

  CHECK(detect_checkpoint_format(td.path) == CheckpointFormat::Safetensors);
  CHECK(detect_model_family(td.path) == ModelFamily::Qwen4Exp);
  CHECK(Qwen4ExpElasticSet::is_elastic_dir(td.path));

  const auto eset = Qwen4ExpElasticSet::inspect_headers(td.path);
  CHECK(eset.profile() == "atlas-56g");
  CHECK(eset.config().vocab_size == 4);
  CHECK(eset.config().is_ple(0));
  CHECK(eset.layer_kind("token_embd") == ElasticTensorKind::Nvfp4);
  CHECK(eset.layer_kind("blk.0.ffn_gate_exps") == ElasticTensorKind::Atlas3);
  CHECK(eset.layer_kind("blk.1.ffn_gate_exps") == ElasticTensorKind::Nvfp4);
  CHECK(eset.layer_kind("blk.1.ffn_up_exps") == ElasticTensorKind::Atlas2);
  CHECK(eset.layer_kind("blk.1.ffn_down_exps") == ElasticTensorKind::Atlas3);

  // Verify exact validated dense & MoE layout descriptors.
  {
    const auto d_nvfp4 = eset.validate_dense_linear("blk.0.ffn_gate_shexp.weight", 32, 32);
    CHECK(d_nvfp4.kind == ElasticTensorKind::Nvfp4 && d_nvfp4.expected_weight_bytes == 32 * 16 &&
          d_nvfp4.expected_scale_bytes == 32 * 2);
    const auto d_a3 = eset.validate_dense_linear("blk.0.ffn_up_shexp.weight", 32, 32);
    CHECK(d_a3.kind == ElasticTensorKind::Atlas3 && d_a3.expected_weight_bytes == 32 * 12 &&
          d_a3.expected_scale_bytes == 32 * 2);
    const auto d_a2 = eset.validate_dense_linear("blk.0.ffn_down_shexp.weight", 32, 32);
    CHECK(d_a2.kind == ElasticTensorKind::Atlas2 && d_a2.expected_weight_bytes == 32 * 8 &&
          d_a2.expected_scale_bytes == 32 * 2);
    const auto d_bf16 = eset.validate_dense_linear("blk.0.ffn_gate_inp.weight", 4, 32);
    CHECK(d_bf16.kind == ElasticTensorKind::Bf16 && d_bf16.expected_weight_bytes == 4 * 32 * 2);
    const auto d_f32 = eset.validate_dense_linear("blk.0.ssm_beta.weight", 4, 32);
    CHECK(d_f32.kind == ElasticTensorKind::F32 && d_f32.expected_weight_bytes == 4 * 32 * 4);
    const auto d_fp8 = eset.validate_dense_linear("blk.0.attn_qkv.weight", 64, 32);
    CHECK(d_fp8.kind == ElasticTensorKind::Fp8 && d_fp8.expected_weight_bytes == 64 * 32);

    const auto m_a3 = eset.validate_moe_experts("blk.0.ffn_gate_exps", 4, 32, 32);
    CHECK(m_a3.kind == ElasticTensorKind::Atlas3 && m_a3.per_expert_code_bytes == 32 * 12 &&
          m_a3.per_expert_scale_bytes == 32 * 2);
    const auto m_a2 = eset.validate_moe_experts("blk.1.ffn_up_exps", 4, 32, 32);
    CHECK(m_a2.kind == ElasticTensorKind::Atlas2 && m_a2.per_expert_code_bytes == 32 * 8 &&
          m_a2.per_expert_scale_bytes == 32 * 2);

    // Caller dimension mismatches on an otherwise valid pack must throw fail-closed!
    CHECK_THROWS(eset.validate_dense_linear("blk.0.ffn_gate_shexp.weight", 16, 32));
    CHECK_THROWS(eset.validate_dense_linear("blk.0.ffn_gate_shexp.weight", 32, 64));
    CHECK_THROWS(eset.validate_dense_linear("blk.0.attn_qkv.weight", 32, 32));
    CHECK_THROWS(eset.validate_dense_linear("blk.0.ffn_gate_inp.weight", 8, 32));
    CHECK_THROWS(eset.validate_moe_experts("blk.0.ffn_gate_exps", 8, 32, 32));
    CHECK_THROWS(eset.validate_moe_experts("blk.0.ffn_gate_exps", 4, 16, 32));
    CHECK_THROWS(eset.validate_moe_experts("blk.0.ffn_down_exps", 4, 32, 16));
  }

  std::vector<float> emb_row(32, 0.0f);
  eset.read_embed_row_f32(2, emb_row);
  for (float v : emb_row) CHECK(std::fabs(v - 0.5f) < 1e-6f);

  std::vector<float> ple_row(16, 0.0f);
  eset.read_ple_row_f32(1, ple_row);  // chunk 0 -> all +0.25
  for (float v : ple_row) CHECK(std::fabs(v - 0.25f) < 1e-6f);

  eset.read_ple_row_f32(3, ple_row);  // chunk 1 -> alternating +0.5, -0.5
  for (std::size_t i = 0; i < ple_row.size(); ++i) {
    CHECK(std::fabs(ple_row[i] - ((i % 2 == 0) ? 0.5f : -0.5f)) < 1e-6f);
  }

  // Out-of-bounds row / dimension reads must throw fail-closed.
  CHECK_THROWS(eset.read_embed_row_f32(4, emb_row));
  CHECK_THROWS(eset.read_ple_row_f32(4, ple_row));
  std::vector<float> bad_dim(8, 0.0f);
  CHECK_THROWS(eset.read_embed_row_f32(0, bad_dim));
  CHECK_THROWS(eset.read_ple_row_f32(0, bad_dim));

  // Direct defense-in-depth check on read_tensor_f32 for non-word-aligned F32 / BF16 byte_size.
  {
    SafetensorsEntry mis_f32 = eset.require_tensor("token_embd.weight_scale_2");
    mis_f32.byte_size = 6;
    CHECK_THROWS(eset.read_tensor_f32(mis_f32));
    SafetensorsEntry mis_bf16 = mis_f32;
    mis_bf16.dtype = "BF16";
    mis_bf16.byte_size = 3;
    CHECK_THROWS(eset.read_tensor_f32(mis_bf16));
  }

  // Fail-closed when atlas_elastic.family mismatches.
  {
    std::ofstream bad(td.path / "hf_quant_config.json");
    bad << R"({"atlas_elastic": {"family": "qwen3_5", "profile": "atlas-14g"}})";
  }
  CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  std::printf("PASS test_synthetic_elastic_safetensors (full 2-layer Elastic + multi-shard PLE + fail-closed)\n");
}

void write_raw_safetensors(const std::filesystem::path& path, std::uint64_t declared_hlen, const std::string& hdr,
                           const std::vector<std::uint8_t>& payload) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  CHECK(out.good());
  out.write(reinterpret_cast<const char*>(&declared_hlen), 8);
  if (!hdr.empty()) out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  if (!payload.empty()) out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

void test_elastic_safetensors_ingress_rejections() {
  auto init_base_dir = [](const std::filesystem::path& dir) {
    {
      std::ofstream cfg(dir / "config.json");
      cfg << R"({
        "model_type": "qwen4exp",
        "architectures": ["Qwen4ExpForCausalLM"],
        "gguf_kv": {
          "general.architecture": "qwen4exp",
          "general.name": "Qwen3.8-Flash-Next-ValTest",
          "qwen4exp.block_count": 2,
          "qwen4exp.embedding_length": 32,
          "qwen4exp.context_length": 128,
          "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
          "qwen4exp.hyper_connection.count": 2,
          "qwen4exp.hyper_connection.low_rank": 8,
          "qwen4exp.full_attention_interval": 2,
          "qwen4exp.attention.head_count": 4,
          "qwen4exp.attention.head_count_kv": 2,
          "qwen4exp.attention.key_length": 16,
          "qwen4exp.attention.value_length": 16,
          "qwen4exp.rope.dimension_count": 8,
          "qwen4exp.rope.freq_base": 10000000.0,
          "qwen4exp.rope.dimension_sections": [2, 2, 0, 0],
          "qwen4exp.ssm.conv_kernel": 4,
          "qwen4exp.ssm.state_size": 8,
          "qwen4exp.ssm.group_count": 2,
          "qwen4exp.ssm.time_step_rank": 4,
          "qwen4exp.ssm.inner_size": 32,
          "qwen4exp.expert_count": 4,
          "qwen4exp.expert_used_count": 2,
          "qwen4exp.expert_feed_forward_length": 32,
          "qwen4exp.expert_shared_feed_forward_length": 32
        }
      })";
    }
    {
      std::ofstream qcfg(dir / "hf_quant_config.json");
      qcfg << R"({
        "producer": {"name": "atlas-ingine-elastic", "version": "1.0"},
        "quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": {}},
        "atlas_elastic": {"family": "qwen4exp", "profile": "atlas-test", "ple": {"format": "external", "num_shards": 0}}
      })";
    }
    {
      std::ofstream idx(dir / "model.safetensors.index.json");
      idx << R"({"metadata": {"total_size": 256}, "weight_map": {"token_embd.weight": "s.safetensors"}})";
    }
  };

  // 1. Truncated shard (< 8 bytes).
  {
    TempDir td("el_trunc");
    init_base_dir(td.path);
    std::ofstream f(td.path / "s.safetensors", std::ios::binary);
    f.write("1234", 4);
    f.close();
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }

  // 2. Huge unchecked header length (UINT64_MAX & >100 MiB & past EOF) and zero header length.
  for (std::uint64_t bad_hlen : {0ull, 200ull << 20, 0xFFFFFFFFFFFFFFFFull, 512ull}) {
    TempDir td("el_hlen");
    init_base_dir(td.path);
    write_raw_safetensors(td.path / "s.safetensors", bad_hlen, "{}", std::vector<std::uint8_t>(16, 0));
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }

  // 3. Shard path traversal, subdirectory, and absolute path in weight_map.
  for (const char* bad_shard : {"../escape.safetensors", "sub/s.safetensors", "/etc/passwd", "", ".."}) {
    TempDir td("el_path");
    init_base_dir(td.path);
    std::ofstream idx(td.path / "model.safetensors.index.json");
    idx << "{\"weight_map\":{\"token_embd.weight\":\"" << bad_shard << "\"}}";
    idx.close();
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }

  // 4. Symlink escaping checkpoint directory.
  {
    TempDir td("el_sym");
    init_base_dir(td.path);
    TempDir ext("el_sym_ext");
    write_tiny_safetensors(ext.path / "ext.safetensors",
                           {{"token_embd.weight", "F32", {2, 32}, std::vector<std::uint8_t>(2 * 32 * 4, 0)}});
    std::filesystem::create_symlink(ext.path / "ext.safetensors", td.path / "s.safetensors");
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }

  // 5. Malformed data_offsets: wrong arity, reversed [end, start], out-of-bounds, negative.
  for (const char* bad_offs : {"[0]", "[0,256,512]", "[256,0]", "[0,9999]", "[-4,256]"}) {
    TempDir td("el_offs");
    init_base_dir(td.path);
    const std::string hdr = std::string(R"({"token_embd.weight":{"dtype":"F32","shape":[2,32],"data_offsets":)") +
                            bad_offs + "}}";
    write_raw_safetensors(td.path / "s.safetensors", hdr.size(), hdr, std::vector<std::uint8_t>(256, 0));
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }

  // 6. Dtype/shape/byte-size mismatches including non-word-aligned F32 (6 bytes) & unknown dtype & overflow shape.
  {
    TempDir td("el_misalign_f32");
    init_base_dir(td.path);
    const std::string hdr = R"({"token_embd.weight":{"dtype":"F32","shape":[2,32],"data_offsets":[0,6]}})";
    write_raw_safetensors(td.path / "s.safetensors", hdr.size(), hdr, std::vector<std::uint8_t>(16, 0));
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }
  {
    TempDir td("el_bad_dtype");
    init_base_dir(td.path);
    const std::string hdr = R"({"token_embd.weight":{"dtype":"F99","shape":[2,32],"data_offsets":[0,256]}})";
    write_raw_safetensors(td.path / "s.safetensors", hdr.size(), hdr, std::vector<std::uint8_t>(256, 0));
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }
  {
    TempDir td("el_neg_shape");
    init_base_dir(td.path);
    const std::string hdr = R"({"token_embd.weight":{"dtype":"F32","shape":[-2,32],"data_offsets":[0,256]}})";
    write_raw_safetensors(td.path / "s.safetensors", hdr.size(), hdr, std::vector<std::uint8_t>(256, 0));
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }
  {
    TempDir td("el_ovf_shape");
    init_base_dir(td.path);
    const std::string hdr =
        R"({"token_embd.weight":{"dtype":"F32","shape":[10000000000,10000000000],"data_offsets":[0,256]}})";
    write_raw_safetensors(td.path / "s.safetensors", hdr.size(), hdr, std::vector<std::uint8_t>(256, 0));
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }

  // 7. Duplicate tensor name across two shards.
  {
    TempDir td("el_dup");
    init_base_dir(td.path);
    write_tiny_safetensors(td.path / "a.safetensors",
                           {{"token_embd.weight", "F32", {2, 32}, std::vector<std::uint8_t>(256, 0)}});
    write_tiny_safetensors(td.path / "b.safetensors",
                           {{"token_embd.weight", "F32", {2, 32}, std::vector<std::uint8_t>(256, 0)},
                            {"extra.weight", "F32", {1}, std::vector<std::uint8_t>(4, 0)}});
    std::ofstream idx(td.path / "model.safetensors.index.json");
    idx << R"({"weight_map":{"token_embd.weight":"a.safetensors","extra.weight":"b.safetensors"}})";
    idx.close();
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }

  // 8. Dangling weight_map entry missing from declared shard.
  {
    TempDir td("el_dangling");
    init_base_dir(td.path);
    write_tiny_safetensors(td.path / "s.safetensors",
                           {{"token_embd.weight", "F32", {2, 32}, std::vector<std::uint8_t>(256, 0)}});
    std::ofstream idx(td.path / "model.safetensors.index.json");
    idx << R"({"weight_map":{"token_embd.weight":"s.safetensors","ghost.weight":"s.safetensors"}})";
    idx.close();
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }

  // 9. Invalid PLE chunk_rows == 0.
  {
    TempDir td("el_ple0");
    init_base_dir(td.path);
    write_tiny_safetensors(td.path / "s.safetensors",
                           {{"token_embd.weight", "F32", {2, 32}, std::vector<std::uint8_t>(256, 0)}});
    std::ofstream qcfg(td.path / "hf_quant_config.json");
    qcfg << R"({"atlas_elastic":{"family":"qwen4exp","profile":"atlas-test","ple":{"format":"nvfp4","num_shards":1,"chunk_rows":0}}})";
    qcfg.close();
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }

  // 10. Valid full F32-embedding pack loads cleanly and returns exact float values.
  {
    TempDir td("el_valid_f32");
    const auto pk = SyntheticElasticPack::make_valid(/*with_ple=*/false, /*f32_embed=*/true);
    pk.write_to(td.path);
    const auto eset = Qwen4ExpElasticSet::inspect_headers(td.path);
    const auto loaded = eset.read_tensor_f32(eset.require_tensor("token_embd.weight"));
    CHECK(loaded.size() == 4 * 32);
    for (std::size_t i = 0; i < loaded.size(); ++i) CHECK(loaded[i] == static_cast<float>(i) * 0.25f);
    std::vector<float> row1(32, 0.0f);
    eset.read_embed_row_f32(1, row1);
    for (std::size_t i = 0; i < 32; ++i) CHECK(row1[i] == static_cast<float>(32 + i) * 0.25f);
  }

  std::printf("PASS test_elastic_safetensors_ingress_rejections (all malformed + valid F32 cases verified)\n");
}

void test_elastic_consumer_layout_rejections() {
  auto expect_rejected = [](const char* tag, auto&& mutator) {
    TempDir td(tag);
    auto pk = SyntheticElasticPack::make_valid(/*with_ple=*/true, /*f32_embed=*/false);
    mutator(pk);
    pk.write_to(td.path);
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  };

  // --- A. Dense packed upload rejections (NVFP4 / ATLAS3 / ATLAS2) ---
  // 1. Self-consistent packed dense NVFP4 weight + scale shrunk below config [32, 32].
  expect_rejected("el_dense_nvfp4_short_both", [](SyntheticElasticPack& pk) {
    pk.add_packed_2d("blk.0.ffn_gate_shexp", "NVFP4", 16, 32);
  });
  // 2. Packed dense NVFP4 weight bytes too short while weight_scale keeps full config shape [32, 2].
  expect_rejected("el_dense_nvfp4_short_w", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.0.ffn_gate_shexp.weight"] = StTensor{"U8", {32, 8}, std::vector<std::uint8_t>(32 * 8, 0)};
  });
  // 3. Packed dense NVFP4 weight_scale too short while weight keeps full config shape [32, 16].
  expect_rejected("el_dense_nvfp4_short_s", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.0.ffn_gate_shexp.weight_scale"] =
        StTensor{"F8_E4M3", {32, 1}, std::vector<std::uint8_t>(32 * 1, 0x38u)};
  });
  // 4. Packed dense ATLAS3 weight packed with ATLAS2 width [32, 8] instead of [32, 12].
  expect_rejected("el_dense_a3_wrong_width", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.0.ffn_up_shexp.weight"] = StTensor{"U8", {32, 8}, std::vector<std::uint8_t>(32 * 8, 0)};
  });
  // 5. Packed dense ATLAS2 wrong weight dtype (F8_E4M3 instead of U8).
  expect_rejected("el_dense_a2_bad_wdtype", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.0.ffn_down_shexp.weight"] =
        StTensor{"F8_E4M3", {32, 8}, std::vector<std::uint8_t>(32 * 8, 0)};
  });
  // 6. Packed dense wrong scale dtype (U8 instead of F8_E4M3).
  expect_rejected("el_dense_packed_bad_sdtype", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.0.ffn_gate_shexp.weight_scale"] =
        StTensor{"U8", {32, 2}, std::vector<std::uint8_t>(32 * 2, 0x38u)};
  });
  // 7. Packed dense non-scalar weight_scale_2 (shape [2] instead of scalar).
  expect_rejected("el_dense_packed_nonscalar_s2", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.0.ffn_gate_shexp.weight_scale_2"] =
        StTensor{"F32", {2}, SyntheticElasticPack::f32_bytes(2, 0.5f)};
  });
  // 8. Packed dense ATLAS3 with in_features not divisible by 32 (in_features=16 -> hc_low_rank=8 won't work;
  //    set shared_expert_ffn_length=16 and make ffn_down_shexp [32, 16] declared ATLAS3).
  expect_rejected("el_dense_a3_in_not_div32", [](SyntheticElasticPack& pk) {
    pk.shared_expert_ffn_length = 16;
    pk.add_fp8("blk.0.ffn_gate_shexp", 16, 32);
    pk.add_fp8("blk.0.ffn_up_shexp", 16, 32);
    pk.add_fp8("blk.1.ffn_gate_shexp", 16, 32);
    pk.add_fp8("blk.1.ffn_up_shexp", 16, 32);
    pk.add_fp8("blk.1.ffn_down_shexp", 32, 16);
    pk.model_tensors["blk.0.ffn_down_shexp.weight"] = StTensor{"U8", {32, 6}, std::vector<std::uint8_t>(32 * 6, 0)};
    pk.model_tensors["blk.0.ffn_down_shexp.weight_scale"] =
        StTensor{"F8_E4M3", {32, 1}, std::vector<std::uint8_t>(32, 0x38u)};
    pk.model_tensors["blk.0.ffn_down_shexp.weight_scale_2"] =
        StTensor{"F32", {}, SyntheticElasticPack::f32_bytes(1, 0.5f)};
    pk.qlayers_json["blk.0.ffn_down_shexp"] = R"({"quant_algo":"ATLAS3","group_size":16})";
  });

  // --- B. Dense FP8 & fallback unquantized dtype/shape rejections ---
  // 9. FP8 projection self-consistent but shorter than config [64, 32].
  expect_rejected("el_dense_fp8_short", [](SyntheticElasticPack& pk) {
    pk.add_fp8("blk.0.attn_qkv", 32, 32);
  });
  // 10. FP8 wrong weight dtype (U8 instead of F8_E4M3).
  expect_rejected("el_dense_fp8_bad_dtype", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.0.attn_qkv.weight"] = StTensor{"U8", {64, 32}, std::vector<std::uint8_t>(64 * 32, 0)};
  });
  // 11. FP8 non-scalar weight_scale (shape [4]).
  expect_rejected("el_dense_fp8_bad_scale", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.0.attn_qkv.weight_scale"] =
        StTensor{"F32", {4}, SyntheticElasticPack::f32_bytes(4, 1.0f)};
  });
  // 12. Dense fallback MUST reject every non-F32/BF16 dtype (F16, U8, I8, F8_E4M3, I32) instead of treating as F32.
  for (const auto& [dt, bpe] : std::vector<std::pair<const char*, std::size_t>>{
           {"F16", 2}, {"U8", 1}, {"I8", 1}, {"F8_E4M3", 1}, {"I32", 4}}) {
    expect_rejected("el_dense_fallback_bad_dtype", [&](SyntheticElasticPack& pk) {
      pk.model_tensors["blk.0.ffn_gate_inp.weight"] =
          StTensor{dt, {4, 32}, std::vector<std::uint8_t>(4 * 32 * bpe, 0)};
    });
  }
  // 13. Dense unquantized weight self-consistent but wrong shape ([4, 64] instead of [8, 64]).
  expect_rejected("el_dense_bf16_short", [](SyntheticElasticPack& pk) {
    pk.add_bf16("blk.0.hc_attn_down.weight", {4, 64});
  });
  // 14. Explicit BF16 quant_algo disagrees with on-disk F32 tensor (and vice versa).
  expect_rejected("el_dense_bf16_mismatch", [](SyntheticElasticPack& pk) {
    pk.qlayers_json["blk.0.ssm_beta"] = R"({"quant_algo":"BF16"})";  // tensor is F32
  });
  expect_rejected("el_dense_f32_mismatch", [](SyntheticElasticPack& pk) {
    pk.qlayers_json["blk.0.ssm_alpha"] = R"({"quant_algo":"F32"})";  // tensor is BF16
  });
  // 15. Unknown quant_algo and unsupported group_size in hf_quant_config.json.
  expect_rejected("el_bad_quant_algo", [](SyntheticElasticPack& pk) {
    pk.qlayers_json["blk.0.attn_qkv"] = R"({"quant_algo":"INT4"})";
  });
  expect_rejected("el_bad_group_size", [](SyntheticElasticPack& pk) {
    pk.qlayers_json["blk.0.ffn_gate_shexp"] = R"({"quant_algo":"NVFP4","group_size":32})";
  });
  // 16. 1D/conv dense tensor short shape & invalid dtype.
  expect_rejected("el_norm_short", [](SyntheticElasticPack& pk) {
    pk.add_f32("blk.0.hc_attn_norm.weight", {32});
  });
  expect_rejected("el_conv_short", [](SyntheticElasticPack& pk) {
    pk.add_f32("blk.0.ssm_conv1d.weight", {32, 4});
  });
  expect_rejected("el_norm_bad_dtype", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.0.hc_attn_norm.weight"] = StTensor{"U8", {64}, std::vector<std::uint8_t>(64, 0)};
  });

  // --- C. Routed MoE gate/up/down rejections (self-consistent spans too short or mismatched for config) ---
  // 17. Too few expert scale_2 entries ([2] instead of [4]) on EACH of gate, up, and down projections.
  for (const char* proj : {"blk.0.ffn_gate_exps", "blk.0.ffn_up_exps", "blk.0.ffn_down_exps"}) {
    expect_rejected("el_moe_short_scale2", [&](SyntheticElasticPack& pk) {
      pk.model_tensors[std::string(proj) + ".weight_scale_2"] =
          StTensor{"F32", {2}, SyntheticElasticPack::f32_bytes(2, 0.5f)};
    });
  }
  // 18. Mutually self-consistent MoE tensors with too few experts (2 instead of config expert_count=4).
  for (const char* proj : {"blk.0.ffn_gate_exps", "blk.0.ffn_up_exps", "blk.0.ffn_down_exps"}) {
    expect_rejected("el_moe_few_experts", [&](SyntheticElasticPack& pk) {
      pk.add_moe_3d(proj, "ATLAS3", /*E=*/2, 32, 32);
    });
  }
  // 19. Self-consistent MoE tensors with too short out_features (16 instead of 32) on gate, up, and down.
  for (const char* proj : {"blk.0.ffn_gate_exps", "blk.0.ffn_up_exps", "blk.0.ffn_down_exps"}) {
    expect_rejected("el_moe_short_out", [&](SyntheticElasticPack& pk) {
      pk.add_moe_3d(proj, "ATLAS3", /*E=*/4, /*out_f=*/16, /*in_f=*/32);
    });
  }
  // 20. Packed code span too short for declared format (ATLAS2 width 8 packed under declared NVFP4/ATLAS3) on gate/up/down.
  for (const char* proj : {"blk.0.ffn_gate_exps", "blk.0.ffn_up_exps", "blk.0.ffn_down_exps"}) {
    expect_rejected("el_moe_short_packed", [&](SyntheticElasticPack& pk) {
      pk.model_tensors[std::string(proj) + ".weight"] =
          StTensor{"U8", {4, 32, 8}, std::vector<std::uint8_t>(4 * 32 * 8, 0)};
    });
  }
  // 21. MoE weight_scale inner dim too short ([4, 32, 1] instead of [4, 32, 2]).
  expect_rejected("el_moe_short_scale", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.1.ffn_gate_exps.weight_scale"] =
        StTensor{"F8_E4M3", {4, 32, 1}, std::vector<std::uint8_t>(4 * 32, 0x38u)};
  });
  // 22. MoE wrong dtypes on weight, weight_scale, and weight_scale_2.
  expect_rejected("el_moe_bad_wdtype", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.1.ffn_gate_exps.weight"] =
        StTensor{"F8_E4M3", {4, 32, 16}, std::vector<std::uint8_t>(4 * 32 * 16, 0)};
  });
  expect_rejected("el_moe_bad_sdtype", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.1.ffn_gate_exps.weight_scale"] =
        StTensor{"U8", {4, 32, 2}, std::vector<std::uint8_t>(4 * 32 * 2, 0x38u)};
  });
  expect_rejected("el_moe_bad_s2dtype", [](SyntheticElasticPack& pk) {
    pk.model_tensors["blk.1.ffn_gate_exps.weight_scale_2"] = StTensor{"U8", {4}, std::vector<std::uint8_t>(4, 1)};
  });
  // 23. Missing or non-codebook quant_algo on ffn_down_exps / ffn_up_exps (even when ffn_gate_exps is valid).
  expect_rejected("el_moe_missing_algo", [](SyntheticElasticPack& pk) {
    pk.qlayers_json.erase("blk.0.ffn_down_exps");
  });
  expect_rejected("el_moe_fp8_algo", [](SyntheticElasticPack& pk) {
    pk.qlayers_json["blk.0.ffn_up_exps"] = R"({"quant_algo":"FP8"})";
  });
  expect_rejected("el_moe_f32_algo", [](SyntheticElasticPack& pk) {
    pk.qlayers_json["blk.0.ffn_down_exps"] = R"({"quant_algo":"F32"})";
  });

  // --- D. Embedded PLE chunk layout rejections ---
  // 24. PLE chunk width disagrees with ple_head_dim=16 (shape [2, 16] instead of [2, 8]).
  expect_rejected("el_ple_bad_width", [](SyntheticElasticPack& pk) {
    pk.ple_chunks[0]["ple.chunk_0.weight"] = StTensor{"U8", {2, 16}, std::vector<std::uint8_t>(2 * 16, 0x22u)};
    pk.ple_chunks[0]["ple.chunk_0.weight_scale"] = StTensor{"F8_E4M3", {2, 2}, std::vector<std::uint8_t>(2 * 2, 0x38u)};
  });
  // 25. Embedded PLE row count too short to cover ple_head_offsets + ple_head_vocab_sizes (2 rows < 4 required).
  expect_rejected("el_ple_short_rows", [](SyntheticElasticPack& pk) {
    pk.ple_chunks.resize(1);
  });
  // 26. token_embd declared as ATLAS3 (read_embed_row_f32 supports F32/BF16/FP8/NVFP4 only).
  expect_rejected("el_embed_atlas3", [](SyntheticElasticPack& pk) {
    pk.add_packed_2d("token_embd", "ATLAS3", 4, 32);
  });
  // 27. PLE format == external with non-zero num_shards.
  expect_rejected("el_ple_ext_nonzero", [](SyntheticElasticPack& pk) {
    pk.ple_format = "external";  // ple_chunks still has 2 entries -> num_shards=2
  });
  // 28. Embedded PLE shards with empty ple_layers (and empty/short head_offsets/vocab_sizes) must be rejected before indexing.
  {
    TempDir td("el_ple_empty_layers");
    auto pk = SyntheticElasticPack::make_valid(/*with_ple=*/true, /*f32_embed=*/false);
    pk.write_to(td.path);
    // Rewrite config.json with ple.layers=[] alongside stray PLE metadata and empty head_offsets/head_vocab_sizes.
    std::ifstream in(td.path / "config.json");
    std::string cfg((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const auto pos = cfg.find("\"qwen4exp.ple.layers\": [0]");
    CHECK(pos != std::string::npos);
    cfg.replace(pos, std::strlen("\"qwen4exp.ple.layers\": [0]"), "\"qwen4exp.ple.layers\": []");
    const auto p_off = cfg.find("\"qwen4exp.ple.head_offsets\": [0, 2]");
    CHECK(p_off != std::string::npos);
    cfg.replace(p_off, std::strlen("\"qwen4exp.ple.head_offsets\": [0, 2]"), "\"qwen4exp.ple.head_offsets\": []");
    const auto p_voc = cfg.find("\"qwen4exp.ple.head_vocab_sizes\": [2, 2]");
    CHECK(p_voc != std::string::npos);
    cfg.replace(p_voc, std::strlen("\"qwen4exp.ple.head_vocab_sizes\": [2, 2]"),
                "\"qwen4exp.ple.head_vocab_sizes\": []");
    std::ofstream out(td.path / "config.json", std::ios::trunc);
    out << cfg;
    out.close();
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }
  // 29. Embedded PLE shards when config.json omits ple.layers completely must also be rejected.
  {
    TempDir td("el_ple_missing_layers");
    auto pk = SyntheticElasticPack::make_valid(/*with_ple=*/false, /*f32_embed=*/false);
    pk.write_to(td.path);
    // Inject embedded PLE config into hf_quant_config.json + a PLE shard while config.json has PLE disabled.
    write_tiny_safetensors(td.path / "ple-00001-of-00001.safetensors", {
        {"ple.chunk_0.weight", "U8", {2, 8}, std::vector<std::uint8_t>(16, 0x22u)},
        {"ple.chunk_0.weight_scale", "F8_E4M3", {2, 1}, std::vector<std::uint8_t>(2, 0x38u)},
        {"ple.chunk_0.weight_scale_2", "F32", {}, SyntheticElasticPack::f32_bytes(1, 0.25f)},
    });
    {
      std::ifstream in(td.path / "model.safetensors.index.json");
      std::string idx((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      in.close();
      const auto p = idx.rfind("}}");
      CHECK(p != std::string::npos);
      idx.insert(p,
                 ",\"ple.chunk_0.weight\":\"ple-00001-of-00001.safetensors\""
                 ",\"ple.chunk_0.weight_scale\":\"ple-00001-of-00001.safetensors\""
                 ",\"ple.chunk_0.weight_scale_2\":\"ple-00001-of-00001.safetensors\"");
      std::ofstream out(td.path / "model.safetensors.index.json", std::ios::trunc);
      out << idx;
    }
    {
      std::ifstream in(td.path / "hf_quant_config.json");
      std::string qc((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      in.close();
      const auto p = qc.find("\"format\": \"external\", \"num_shards\": 0");
      CHECK(p != std::string::npos);
      qc.replace(p, std::strlen("\"format\": \"external\", \"num_shards\": 0"),
                 "\"format\": \"nvfp4\", \"num_shards\": 1");
      std::ofstream out(td.path / "hf_quant_config.json", std::ios::trunc);
      out << qc;
    }
    CHECK_THROWS(Qwen4ExpElasticSet::inspect_headers(td.path));
  }
  // 30. Valid PLE-disabled Elastic model (explicit ple.layers=[], ple.format=external, num_shards=0) MUST load cleanly.
  {
    TempDir td("el_ple_disabled_ok");
    auto pk = SyntheticElasticPack::make_valid(/*with_ple=*/false, /*f32_embed=*/false);
    pk.write_to(td.path);
    std::ifstream in(td.path / "config.json");
    std::string cfg((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const auto p = cfg.find("\"qwen4exp.expert_shared_feed_forward_length\": 32");
    CHECK(p != std::string::npos);
    cfg.insert(p + std::strlen("\"qwen4exp.expert_shared_feed_forward_length\": 32"),
               ",\n    \"qwen4exp.ple.layers\": []");
    std::ofstream out(td.path / "config.json", std::ios::trunc);
    out << cfg;
    out.close();
    const auto eset = Qwen4ExpElasticSet::inspect_headers(td.path);
    CHECK(!eset.has_embedded_ple());
    CHECK(eset.config().ple_layers.empty());
    CHECK(eset.config().ple_n_heads() == 0);
    CHECK(eset.config().ple_conv_history_cols() == 0);
  }
  // 31. Direct Qwen4ExpConfig wide-checked PLE overflow & inconsistent PLE-disabled rejection tests.
  {
    const auto base_model = Qwen4ExpMiniModelCpu::make_synthetic(123u);
    const Qwen4ExpConfig base = base_model.config();

    // Valid PLE-disabled config passes finalize_and_validate().
    {
      Qwen4ExpConfig disabled = base;
      disabled.ple_layers.clear();
      disabled.ple_ngram_size = 0;
      disabled.ple_heads_per_ngram = 0;
      disabled.ple_conv_kernel = 0;
      disabled.ple_head_dim = 0;
      disabled.ple_layer_multipliers.clear();
      disabled.ple_head_offsets.clear();
      disabled.ple_head_vocab_sizes.clear();
      disabled.finalize_and_validate();
      CHECK(disabled.ple_n_heads() == 0 && disabled.ple_conv_history_cols() == 0);
    }
    // Inconsistent PLE-disabled config (empty ple_layers with non-zero PLE hyperparameters) must throw.
    {
      Qwen4ExpConfig bad = base;
      bad.ple_layers.clear();
      CHECK_THROWS(bad.finalize_and_validate());
    }
    // Signed int overflow in (ple_ngram_size - 1) * ple_heads_per_ngram must throw (wide checked arithmetic).
    {
      Qwen4ExpConfig ovf_heads = base;
      ovf_heads.ple_ngram_size = 8;
      ovf_heads.ple_heads_per_ngram = std::numeric_limits<int>::max();
      CHECK_THROWS(ovf_heads.finalize_and_validate());
    }
    // Signed int overflow in (ple_conv_kernel - 1) * ple_ngram_size must throw (wide checked arithmetic).
    {
      Qwen4ExpConfig ovf_conv = base;
      ovf_conv.ple_ngram_size = 4;
      ovf_conv.ple_conv_kernel = std::numeric_limits<int>::max();
      CHECK_THROWS(ovf_conv.finalize_and_validate());
    }
    // Signed int overflow in ple_conv_history_cols * hc_dim must throw.
    {
      Qwen4ExpConfig ovf_hist_hc = base;
      ovf_hist_hc.ple_conv_kernel = 100000000;
      CHECK_THROWS(ovf_hist_hc.finalize_and_validate());
    }
    // Unsigned 64-bit overflow in ple_head_offsets[h] + ple_head_vocab_sizes[h] must throw.
    {
      Qwen4ExpConfig ovf_vocab = base;
      ovf_vocab.ple_head_offsets[0] = std::numeric_limits<std::uint64_t>::max() - 1;
      ovf_vocab.ple_head_vocab_sizes[0] = 4;
      CHECK_THROWS(ovf_vocab.finalize_and_validate());
    }
    // Inclusive last PLE row == INT32_MAX must pass; one past INT32_MAX must reject (both config & ple_hash_step).
    {
      constexpr std::uint64_t kI32Max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
      Qwen4ExpConfig at_max = base;
      at_max.ple_head_offsets[0] = kI32Max;
      at_max.ple_head_vocab_sizes[0] = 1;
      at_max.ple_head_offsets[1] = kI32Max - 10;
      at_max.ple_head_vocab_sizes[1] = 11;
      at_max.finalize_and_validate();
      std::vector<std::int32_t> hist;
      std::vector<std::int32_t> rows(static_cast<std::size_t>(at_max.ple_n_heads()), -1);
      ple_hash_step(at_max, 7, hist, rows);
      CHECK(rows[0] == std::numeric_limits<std::int32_t>::max());
      CHECK(rows[1] >= static_cast<std::int32_t>(kI32Max - 10) && rows[1] <= std::numeric_limits<std::int32_t>::max());

      Qwen4ExpConfig past_max_voc = base;
      past_max_voc.ple_head_offsets[0] = kI32Max;
      past_max_voc.ple_head_vocab_sizes[0] = 2;  // inclusive last row == INT32_MAX + 1
      CHECK_THROWS(past_max_voc.finalize_and_validate());

      Qwen4ExpConfig past_max_off = base;
      past_max_off.ple_head_offsets[0] = kI32Max + 1;
      past_max_off.ple_head_vocab_sizes[0] = 1;  // inclusive last row == INT32_MAX + 1
      CHECK_THROWS(past_max_off.finalize_and_validate());
      // Direct defense-in-depth checks on ple_hash_step when bypassing finalize_and_validate():
      // (a) oversized offset > INT32_MAX
      CHECK_THROWS(ple_hash_step(past_max_off, 7, hist, rows));
      // (b) oversized remainder rem == INT32_MAX + 1 with off == 0 (catches unsigned underflow in limit - rem)
      {
        Qwen4ExpConfig bad_rem = base;
        bad_rem.ple_eos_token_id = 0;
        bad_rem.ple_layer_multipliers.assign(static_cast<std::size_t>(bad_rem.ple_ngram_size), 0ull);
        bad_rem.ple_layer_multipliers[0] = kI32Max + 1ull;  // token_id=1 -> mixed == INT32_MAX + 1
        bad_rem.ple_head_offsets[0] = 0;
        bad_rem.ple_head_vocab_sizes[0] = kI32Max + 2ull;   // rem == INT32_MAX + 1
        std::vector<std::int32_t> h_rem;
        CHECK_THROWS(ple_hash_step(bad_rem, 1, h_rem, rows));
      }
      // (c) both off <= INT32_MAX and rem <= INT32_MAX, with off + rem == INT32_MAX (pass) vs INT32_MAX + 1 (throw)
      {
        Qwen4ExpConfig sum_edge = base;
        sum_edge.ple_eos_token_id = 0;
        sum_edge.ple_layer_multipliers.assign(static_cast<std::size_t>(sum_edge.ple_ngram_size), 0ull);
        sum_edge.ple_layer_multipliers[0] = kI32Max - 10ull;  // token_id=1 -> mixed == INT32_MAX - 10
        sum_edge.ple_head_offsets[0] = 10;
        sum_edge.ple_head_vocab_sizes[0] = kI32Max;           // rem == INT32_MAX - 10 -> off + rem == INT32_MAX
        std::vector<std::int32_t> h_edge;
        ple_hash_step(sum_edge, 1, h_edge, rows);
        CHECK(rows[0] == std::numeric_limits<std::int32_t>::max());

        sum_edge.ple_head_offsets[0] = 11;                    // off + rem == INT32_MAX + 1
        h_edge.clear();
        CHECK_THROWS(ple_hash_step(sum_edge, 1, h_edge, rows));
      }
    }
  }

  std::printf("PASS test_elastic_consumer_layout_rejections (33 dense/MoE/PLE/config layout & boundary cases)\n");
}

void test_real_client_host_elastic_packs() {
  int checked = 0;
  for (const char* p : {
           "/mnt/storage16tb/models/Qwen3.8-Flash-Next-atlas-70g-ingine",
           "/mnt/storage16tb/models/Qwen3.8-Flash-Next-atlas-56g-ingine",
           "/mnt/storage16tb/models/Qwen3.8-Flash-Next-atlas-42g-ingine",
       }) {
    const std::filesystem::path dir(p);
    if (!Qwen4ExpElasticSet::is_elastic_dir(dir)) {
      std::printf("SKIP test_real_client_host_elastic_packs (%s not present)\n", p);
      continue;
    }
    const auto eset = Qwen4ExpElasticSet::inspect_headers(dir);
    const auto& c = eset.config();
    CHECK(c.num_hidden_layers == 48);
    CHECK(c.hidden_size == 2560);
    CHECK(c.vocab_size == 248320);
    CHECK(c.expert_count == 512 && c.expert_ffn_length == 640);
    CHECK(eset.has_embedded_ple());
    // Spot-check validated expert layouts on boundary (L0) and core (L4) layers.
    const auto g0 = eset.validate_moe_experts("blk.0.ffn_gate_exps", c.expert_count, c.expert_ffn_length, c.hidden_size);
    const auto d4 = eset.validate_moe_experts("blk.4.ffn_down_exps", c.expert_count, c.hidden_size, c.expert_ffn_length);
    CHECK(g0.per_expert_code_bytes > 0 && g0.per_expert_scale_bytes == static_cast<std::uint64_t>(c.expert_ffn_length) * (c.hidden_size / 16));
    CHECK(d4.per_expert_code_bytes > 0 && d4.per_expert_scale_bytes == static_cast<std::uint64_t>(c.hidden_size) * (c.expert_ffn_length / 16));
    std::vector<float> emb(static_cast<std::size_t>(c.hidden_size), 0.0f);
    eset.read_embed_row_f32(760, emb);
    double l2 = 0.0;
    for (float v : emb) {
      CHECK(std::isfinite(v));
      l2 += double(v) * double(v);
    }
    CHECK(l2 > 0.0);
    std::vector<float> ple(static_cast<std::size_t>(c.ple_head_dim), 0.0f);
    eset.read_ple_row_f32(0, ple);
    for (float v : ple) CHECK(std::isfinite(v));
    ++checked;
    std::printf("  real elastic pack OK: %s (profile=%s, shards=%u, total_bytes=%llu, emb_l2=%.4f)\n", p,
                eset.profile().c_str(), eset.identity().shard_count,
                static_cast<unsigned long long>(eset.total_tensor_bytes()), std::sqrt(l2));
  }
  if (checked > 0) {
    std::printf("PASS test_real_client_host_elastic_packs (%d real 130-shard packs passed full 48-layer schema validation)\n",
                checked);
  }
}

void test_mixed_vram_pp_stage_planner_262k() {
  // Exact Qwen3.8-Flash-Next 48-layer geometry (36 linear GDN + 12 full QSA @ 262,144 tokens).
  Qwen4ExpConfig c;
  c.vocab_size = 248320;
  c.hidden_size = 2560;
  c.num_hidden_layers = 48;
  c.max_position_embeddings = 262144;
  c.hc_mult = 4;
  c.hc_low_rank = 320;
  c.full_attention_interval = 4;
  c.num_attention_heads = 24;
  c.num_key_value_heads = 2;
  c.head_dim = 256;
  c.rotary_dim = 64;
  c.indexer_head_count = 4;
  c.indexer_key_length = 128;
  c.indexer_top_k = 2048;
  c.compress_ratios.assign(48, 0);
  for (int il = 3; il < 48; il += 4) c.compress_ratios[static_cast<std::size_t>(il)] = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_state_size = 128;
  c.ssm_group_count = 16;
  c.ssm_time_step_rank = 48;
  c.ssm_inner_size = 6144;
  c.expert_count = 512;
  c.expert_used_count = 10;
  c.expert_ffn_length = 640;
  c.shared_expert_ffn_length = 640;
  c.ple_layers = {1};
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_conv_kernel = 4;
  c.ple_head_dim = 160;
  c.ple_layer_multipliers = {1, 2, 3};
  c.ple_head_offsets.assign(16, 0);
  c.ple_head_vocab_sizes.assign(16, 100);
  c.finalize_and_validate();

  constexpr std::uint64_t kGiB = 1024ull * 1024ull * 1024ull;
  std::uint64_t total_kv_f32 = 0, total_kv_bf16 = 0;
  for (int il = 0; il < 48; ++il) {
    if (!c.is_linear(il)) {
      total_kv_f32 += qwen4exp_layer_kv_state_bytes(c, il, 262144, false);
      total_kv_bf16 += qwen4exp_layer_kv_state_bytes(c, il, 262144, true);
    }
  }
  // Exact 262K full-layer KV+idx_k math: 13.50 GiB in FP32, 6.75 GiB in BF16 (exact 2x reduction).
  CHECK(total_kv_f32 == 14495514624ull);
  CHECK(total_kv_bf16 == 7247757312ull);
  CHECK(total_kv_f32 == total_kv_bf16 * 2ull);

  // [B1] Verify kv_q4 (144 B/head for hd=256) and idx_k_pooled_caches accounting in visit/layer bytes.
  {
    std::uint64_t total_kv_q4 = 0, total_kv_bf16_pool = 0, total_kv_q4_pool = 0;
    for (int il = 0; il < 48; ++il) {
      if (!c.is_linear(il)) {
        total_kv_q4 += qwen4exp_layer_kv_state_bytes(c, il, 262144, true, /*kv_q4=*/true, /*pooled=*/false);
        total_kv_bf16_pool += qwen4exp_layer_kv_state_bytes(c, il, 262144, true, /*kv_q4=*/false, /*pooled=*/true);
        total_kv_q4_pool += qwen4exp_layer_kv_state_bytes(c, il, 262144, true, /*kv_q4=*/true, /*pooled=*/true);
      }
    }
    // 12 full layers * 262144: Q4_0 KV = 2 * 288 B/tok vs BF16 2 * 1024 B/tok (saves 1472 B/tok/layer = 4630511616 B).
    CHECK(total_kv_bf16 - total_kv_q4 == 12ull * 262144ull * 1472ull);
    // Pooled cache delta across all QSA layers: (262144 / 4) * idx_dim * 4 bytes per QSA layer.
    std::uint64_t expected_pool_delta = 0;
    for (int il = 0; il < 48; ++il) {
      if (!c.is_linear(il) && c.has_qsa(il) && c.compress_ratios[static_cast<std::size_t>(il)] > 0) {
        expected_pool_delta += static_cast<std::uint64_t>(262144 / c.compress_ratios[static_cast<std::size_t>(il)]) *
                               static_cast<std::uint64_t>(c.indexer_key_length) * sizeof(float);
      }
    }
    CHECK(expected_pool_delta > 0);
    CHECK(total_kv_bf16_pool - total_kv_bf16 == expected_pool_delta);
    CHECK(total_kv_q4_pool - total_kv_q4 == expected_pool_delta);
  }

  // Build realistic 48-layer per-layer costs for both Elastic-56g (Mode A fit) and tight GGUF-72g @ 262K.
  const std::uint64_t embed_cost = 640ull * 1024ull * 1024ull;   // ~0.63 GiB
  const std::uint64_t head_cost = 1280ull * 1024ull * 1024ull;   // ~1.25 GiB (output_weight + output_hc)
  const std::uint64_t fixed_ov = 768ull * 1024ull * 1024ull;     // ~0.75 GiB CUDA ctx + prefill scratch per card

  auto check_mixed_topology = [&](const char* label, const std::vector<std::uint64_t>& free_v,
                                  std::uint64_t per_layer_weight_b, bool kv_bf16) {
    std::vector<std::uint64_t> lcost(48);
    for (int il = 0; il < 48; ++il) {
      lcost[static_cast<std::size_t>(il)] = per_layer_weight_b + qwen4exp_layer_kv_state_bytes(c, il, 262144, kv_bf16);
    }
    const auto plan = plan_qwen4exp_pp_stages(lcost, embed_cost, head_cost, fixed_ov, free_v, 0);
    CHECK(plan.layer_stage.size() == 48u);
    CHECK(plan.stage_layer_counts.size() == 4u);
    int sum_l = 0;
    for (int st = 0; st < 4; ++st) {
      CHECK(plan.stage_layer_counts[static_cast<std::size_t>(st)] >= 1);
      sum_l += plan.stage_layer_counts[static_cast<std::size_t>(st)];
      // Every card (especially the 16 GiB tail card holding output_head + KV!) must retain >= 1 GiB headroom.
      CHECK(plan.stage_headroom[static_cast<std::size_t>(st)] >= static_cast<std::int64_t>(kGiB));
    }
    CHECK(sum_l == 48);
    // Verify monotonic non-decreasing stage assignment across layers 0..47.
    for (int il = 1; il < 48; ++il) {
      CHECK(plan.layer_stage[static_cast<std::size_t>(il)] >= plan.layer_stage[static_cast<std::size_t>(il - 1)]);
    }
    std::printf("  PP-DP %-28s kv=%s layers=[%d,%d,%d,%d] min_hr=%.2f GiB tail_hr=%.2f GiB\n", label,
                kv_bf16 ? "bf16" : "fp32", plan.stage_layer_counts[0], plan.stage_layer_counts[1],
                plan.stage_layer_counts[2], plan.stage_layer_counts[3],
                static_cast<double>(plan.min_headroom_bytes) / static_cast<double>(kGiB),
                static_cast<double>(plan.stage_headroom[3]) / static_cast<double>(kGiB));
  };

  // Realistic free VRAM on 2x32GB + 2x16GB V100s (~31 GiB free on 32G cards, ~15.2 GiB free on 16G cards).
  const std::uint64_t f32g = 31ull * kGiB;
  const std::uint64_t f16g = 15200ull * 1024ull * 1024ull;
  const std::vector<std::uint64_t> topo_32_32_16_16 = {f32g, f32g, f16g, f16g};
  const std::vector<std::uint64_t> topo_32_16_32_16 = {f32g, f16g, f32g, f16g};
  const std::vector<std::uint64_t> topo_16_32_16_32 = {f16g, f32g, f16g, f32g};

  // Elastic-56g (~1.16 GiB/layer) @ 262K BF16 KV (6.75 GiB) AND FP32 KV (13.50 GiB).
  const std::uint64_t elastic_56g_per_layer = 1245ull * 1024ull * 1024ull;
  check_mixed_topology("elastic56g [32,32,16,16]", topo_32_32_16_16, elastic_56g_per_layer, true);
  check_mixed_topology("elastic56g [32,16,32,16]", topo_32_16_32_16, elastic_56g_per_layer, true);
  check_mixed_topology("elastic56g [16,32,16,32]", topo_16_32_16_32, elastic_56g_per_layer, true);
  check_mixed_topology("elastic56g [32,32,16,16]", topo_32_32_16_16, elastic_56g_per_layer, false);
  check_mixed_topology("elastic56g [32,16,32,16]", topo_32_16_32_16, elastic_56g_per_layer, false);

  // Tight 72 GiB GGUF (~1.50 GiB/layer) @ 262K BF16 KV: verify 16GB tail card still NEVER OOMs!
  const std::uint64_t gguf_72g_per_layer = 1536ull * 1024ull * 1024ull;
  check_mixed_topology("gguf72g    [32,32,16,16]", topo_32_32_16_16, gguf_72g_per_layer, true);
  check_mixed_topology("gguf72g    [32,16,32,16]", topo_32_16_32_16, gguf_72g_per_layer, true);

  // Verify explicit 2-stage split_layer override and CSV cap parser fail-closed rejections.
  {
    std::vector<std::uint64_t> lc(8, kGiB);
    std::vector<std::uint64_t> fv = {16ull * kGiB, 16ull * kGiB};
    const auto p2 = plan_qwen4exp_pp_stages(lc, 0, 0, 0, fv, 3);
    CHECK(p2.split_layer == 3 && p2.stage_layer_counts[0] == 3 && p2.stage_layer_counts[1] == 5);
  }
  {
    const auto caps = parse_pp_vram_caps_mb_csv("32000,32000,16000,16000");
    CHECK(caps.size() == 4u && caps[0] == 32000 && caps[2] == 16000 && caps[3] == 16000);
    for (const char* bad : {"", "32000,,16000", "0,16000", "-1,16000", "32G,16G", "32000,"}) {
      bool threw = false;
      try {
        (void)parse_pp_vram_caps_mb_csv(bad);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      CHECK(threw);
    }
  }
  std::printf("PASS test_mixed_vram_pp_stage_planner_262k\n");
}

void test_qwen4_loop_ready_cpu_schedule_and_taps() {
  // 1. Default non-looped QNF config has total_visits() == num_hidden_layers and unaltered fingerprint.
  const auto qnf_model = Qwen4ExpMiniModelCpu::make_synthetic(20261201u, /*top_k_budget=*/4);
  CHECK(qnf_model.config().loop_passes == 1);
  CHECK(!qnf_model.config().has_loop_window());
  CHECK(!qnf_model.config().is_looped());
  CHECK(qnf_model.config().total_visits() == 4);
  const auto win1_model = Qwen4ExpMiniModelCpu::make_synthetic(20261201u, /*top_k_budget=*/4, 1, 3, 1);
  CHECK(win1_model.config().total_visits() == 4);
  CHECK(!win1_model.config().is_looped());

  // 2. loop_passes == 1 with loop_start_layer/end_layer configured is 0-ULP bit-exact vs non-looped QNF.
  const std::vector<std::int32_t> seq = {3, 7, 15, 29, 11};
  Qwen4ExpSessionCpu s_qnf(qnf_model.config()), s_win1(win1_model.config());
  const auto l_qnf = qnf_model.forward_sequence_last_logits(s_qnf, seq);
  const auto l_win1 = win1_model.forward_sequence_last_logits(s_win1, seq);
  CHECK(l_qnf.size() == l_win1.size());
  for (std::size_t i = 0; i < l_qnf.size(); ++i) CHECK(l_qnf[i] == l_win1[i]);

  // 3. Fail-closed invalid loop configs.
  {
    Qwen4ExpConfig bad = qnf_model.config();
    bad.loop_passes = 2;  // empty window [0, 0) cannot loop > 1
    bool threw = false;
    try {
      bad.finalize_and_validate();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }
  {
    Qwen4ExpConfig bad = qnf_model.config();
    bad.loop_start_layer = 3;
    bad.loop_end_layer = 1;
    bool threw = false;
    try {
      bad.finalize_and_validate();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }

  // 4. Looped schedule (loop_start=1, loop_end=3, loop_passes=2 & 3): verify Zone 1/2/3 visit sequence, taps, PerPass
  //    GDN independence, and pass-1 PLE guard.
  for (int passes : {2, 3}) {
    const auto looped = Qwen4ExpMiniModelCpu::make_synthetic(20261201u, /*top_k_budget=*/4, 1, 3, passes);
    CHECK(looped.config().is_looped());
    CHECK(looped.config().total_visits() == 1 + passes * 2 + 1);
    const auto sched = looped.config().visit_schedule();
    CHECK(static_cast<int>(sched.size()) == looped.config().total_visits());
    CHECK(sched.front().zone == Qwen4ExpLoopZone::Prologue && sched.front().layer == 0 && sched.front().pass == 0);
    CHECK(sched[1].zone == Qwen4ExpLoopZone::LoopBody && sched[1].layer == 1 && sched[1].pass == 0);
    CHECK(sched[3].zone == Qwen4ExpLoopZone::LoopBody && sched[3].layer == 1 && sched[3].pass == 1);
    CHECK(sched.back().zone == Qwen4ExpLoopZone::Epilogue && sched.back().layer == 3 && sched.back().pass == 0);

    Qwen4ExpSessionCpu sloop(looped.config());
    int tap_count = 0;
    for (std::size_t ti = 0; ti < seq.size(); ++ti) {
      std::vector<int> seen_visits;
      const auto lg = looped.forward_token_with_taps(sloop, seq[ti], [&](const Qwen4ExpVisitTap& tap) {
        CHECK(tap.hidden_size == looped.config().hidden_size);
        CHECK(tap.hc_mult == looped.config().hc_mult);
        CHECK(tap.num_tokens == 1);
        CHECK(tap.hidden_states.size() == static_cast<std::size_t>(tap.hidden_size));
        CHECK(tap.hc_streams.size() == static_cast<std::size_t>(tap.hc_mult * tap.hidden_size));
        for (float v : tap.hidden_states) CHECK(std::isfinite(v));
        seen_visits.push_back(tap.visit);
        ++tap_count;
      });
      CHECK(static_cast<int>(seen_visits.size()) == looped.config().total_visits());
      for (float v : lg) CHECK(std::isfinite(v));
    }
    CHECK(tap_count == static_cast<int>(seq.size()) * looped.config().total_visits());
    // Different passes of Zone-2 layer 1 maintain distinct PerPass GDN recurrent states.
    CHECK(sloop.gdn_recurrent_states[1] != sloop.gdn_recurrent_states[3]);
  }
  std::printf("PASS test_qwen4_loop_ready_cpu_schedule_and_taps\n");
}

void test_ple_interleaved_prefetch_and_cache_budget() {
  // 1. Interleaved NVFP4 vs split NVFP4 bit-exact parity + 1 pread vs 2 preads per cold row.
  TempDir td_split("ple_split");
  TempDir td_inter("ple_inter");
  TempDir td_auto("ple_auto");

  const auto split_pk = SyntheticElasticPack::make_valid(/*with_ple=*/true, /*f32_embed=*/false);
  split_pk.write_to(td_split.path);

  auto make_interleaved_from_split = [&](const std::string& fmt) {
    SyntheticElasticPack pk = split_pk;
    pk.ple_format = fmt;
    pk.ple_chunks.clear();
    for (std::size_t si = 0; si < split_pk.ple_chunks.size(); ++si) {
      const auto& sc = split_pk.ple_chunks[si];
      const std::string pref = "ple.chunk_" + std::to_string(si);
      const auto& cw = sc.at(pref + ".weight");
      const auto& cs = sc.at(pref + ".weight_scale");
      const auto& cs2 = sc.at(pref + ".weight_scale_2");
      const std::int64_t rows = cw.shape[0];
      const std::size_t code_b = cw.bytes.size() / static_cast<std::size_t>(rows);
      const std::size_t scale_b = cs.bytes.size() / static_cast<std::size_t>(rows);
      std::vector<std::uint8_t> ilv(static_cast<std::size_t>(rows) * (code_b + scale_b));
      for (std::int64_t r = 0; r < rows; ++r) {
        std::uint8_t* dst = ilv.data() + static_cast<std::size_t>(r) * (code_b + scale_b);
        std::memcpy(dst, cw.bytes.data() + static_cast<std::size_t>(r) * code_b, code_b);
        std::memcpy(dst + code_b, cs.bytes.data() + static_cast<std::size_t>(r) * scale_b, scale_b);
      }
      std::map<std::string, StTensor> ch;
      ch[pref + ".nvfp4_interleaved"] =
          StTensor{"U8", {rows, static_cast<std::int64_t>(code_b + scale_b)}, std::move(ilv)};
      ch[pref + ".weight_scale_2"] = cs2;
      pk.ple_chunks.push_back(std::move(ch));
    }
    return pk;
  };

  make_interleaved_from_split("nvfp4_interleaved").write_to(td_inter.path);
  make_interleaved_from_split("nvfp4").write_to(td_auto.path);

  const auto split_set = Qwen4ExpElasticSet::inspect_headers(td_split.path);
  const auto inter_set = Qwen4ExpElasticSet::inspect_headers(td_inter.path);
  const auto auto_set = Qwen4ExpElasticSet::inspect_headers(td_auto.path);
  CHECK(split_set.ple_read_calls() == 0);
  CHECK(inter_set.ple_read_calls() == 0);
  CHECK(auto_set.ple_read_calls() == 0);

  std::vector<float> a(16, 0.0f), b(16, 0.0f), c(16, 0.0f);
  for (std::uint64_t r = 0; r < 4; ++r) {
    split_set.read_ple_row_f32(r, a);
    inter_set.read_ple_row_f32(r, b);
    auto_set.read_ple_row_f32(r, c);
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(a.data(), c.data(), a.size() * sizeof(float)) == 0);
    CHECK(split_set.ple_read_calls() == (r + 1) * 2);
    CHECK(inter_set.ple_read_calls() == (r + 1) * 1);
    CHECK(auto_set.ple_read_calls() == (r + 1) * 1);
  }

  // 2. Fail-closed rejections for malformed / mixed interleaved PLE layouts.
  {
    TempDir td_missing("ple_bad_missing");
    auto bad = split_pk;
    bad.ple_format = "nvfp4_interleaved";
    bad.write_to(td_missing.path);
    CHECK_THROWS((void)Qwen4ExpElasticSet::inspect_headers(td_missing.path));
  }
  {
    TempDir td_width("ple_bad_width");
    auto bad = make_interleaved_from_split("nvfp4_interleaved");
    auto& t = bad.ple_chunks[0]["ple.chunk_0.nvfp4_interleaved"];
    t.shape = {2, 8};
    t.bytes.resize(16);
    bad.write_to(td_width.path);
    CHECK_THROWS((void)Qwen4ExpElasticSet::inspect_headers(td_width.path));
  }
  {
    TempDir td_mix("ple_bad_mix");
    auto bad = make_interleaved_from_split("nvfp4");
    bad.ple_chunks[0]["ple.chunk_0.weight"] = split_pk.ple_chunks[0].at("ple.chunk_0.weight");
    bad.write_to(td_mix.path);
    CHECK_THROWS((void)Qwen4ExpElasticSet::inspect_headers(td_mix.path));
  }

  // 3. Batch POSIX_FADV_WILLNEED coalescing + ElasticSet/GgufSet prefetch hooks.
  {
    TempDir td_fadv("ple_fadv");
    const auto fpath = td_fadv.path / "probe.bin";
    {
      std::ofstream f(fpath, std::ios::binary);
      std::vector<char> zeros(16384, 0);
      f.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
    const int fd = ::open(fpath.c_str(), O_RDONLY);
    CHECK(fd >= 0);
    CHECK(qwen4exp_prefetch_extents({}) == 0);
    const std::vector<Qwen4ExpPrefetchExtent> bad_extents = {
        {-1, 0, 100},
        {fd, 128, 0},
    };
    CHECK(qwen4exp_prefetch_extents(bad_extents) == 0);
    const std::vector<Qwen4ExpPrefetchExtent> same_page = {
        {fd, 500, 90},
        {fd, 100, 90},
    };
    CHECK(qwen4exp_prefetch_extents(same_page) == 1);
    const std::vector<Qwen4ExpPrefetchExtent> adjacent_pages = {
        {fd, 4000, 196},
        {fd, 8192, 64},
    };
    CHECK(qwen4exp_prefetch_extents(adjacent_pages) == 1);
    const std::vector<Qwen4ExpPrefetchExtent> disjoint_pages = {
        {fd, 0, 64},
        {fd, 12288, 64},
    };
    CHECK(qwen4exp_prefetch_extents(disjoint_pages) == 2);
    ::close(fd);
  }
  {
    const std::uint64_t rows[] = {3, 0, 3, 99999};
    const std::size_t issued = inter_set.prefetch_ple_rows(rows);
    CHECK(issued >= 1);
    std::vector<float> r0(16, 0.0f), s0(16, 0.0f);
    inter_set.read_ple_row_f32(0, r0);
    split_set.read_ple_row_f32(0, s0);
    CHECK(std::memcmp(r0.data(), s0.data(), r0.size() * sizeof(float)) == 0);
  }
  {
    TempDir td_gguf("ple_gguf_prefetch");
    write_synthetic_qwen4exp_shards(td_gguf.path);
    const auto gg = Qwen4ExpGgufSet::inspect_headers(td_gguf.path);
    const auto& t = gg.require_tensor("per_layer_token_embd.weight");
    const std::uint64_t rows[] = {230, 0, 230, 99999};
    const std::size_t issued = gg.prefetch_tensor_rows(t, rows);
    CHECK(issued >= 1);
    std::vector<float> r0(4, 0.0f);
    gg.read_tensor_row_f32(t, 0, r0);
    for (float v : r0) CHECK(std::fabs(v - 0.05f) < 1e-6f);
  }

  // 4. --ple-cache-mb / compute_ple_cache_geometry & qwen4exp_ple_cache_set.
  {
    const auto g_def = compute_ple_cache_geometry(/*ple_head_dim=*/160, /*requested_bytes=*/0);
    CHECK(g_def.num_sets == (1u << 17));
    CHECK(g_def.ways == 4u);
    CHECK(g_def.num_slots == (1u << 19));

    const std::uint64_t four_gib = 4096ull << 20;
    const auto g_4g = compute_ple_cache_geometry(/*ple_head_dim=*/160, four_gib);
    CHECK(g_4g.ways == 4u);
    CHECK(g_4g.alloc_bytes <= four_gib);
    CHECK(g_4g.num_slots > 6000000u);

    const std::uint64_t one_mib = 1ull << 20;
    const auto g_1m = compute_ple_cache_geometry(/*ple_head_dim=*/160, one_mib);
    CHECK(g_1m.alloc_bytes <= one_mib);
    CHECK(g_1m.num_sets >= 1u);
    CHECK(g_1m.num_slots == g_1m.num_sets * g_1m.ways);

    for (std::uint64_t r = 0; r < 64; ++r) {
      const std::size_t s_def = qwen4exp_ple_cache_set(r, g_def.num_sets);
      const std::size_t s_4g = qwen4exp_ple_cache_set(r, g_4g.num_sets);
      CHECK(s_def < g_def.num_sets);
      CHECK(s_4g < g_4g.num_sets);
      CHECK(s_4g == qwen4exp_ple_cache_set(r, g_4g.num_sets));
    }
  }
  std::printf("PASS test_ple_interleaved_prefetch_and_cache_budget\n");
}

void test_qwen4_35b_a3b_profile_and_hf_loader() {
  // 1. Exact Qwen4-35B-A3B profile geometry & deterministic splitmix64/prime PLE buffers.
  const Qwen4ExpConfig prof = Qwen4ExpConfig::qwen4_35b_a3b_profile();
  CHECK(prof.hidden_size == 2048);
  CHECK(prof.num_hidden_layers == 40);
  CHECK(prof.num_linear_layers == 30);
  CHECK(prof.num_full_layers == 10);
  CHECK(prof.expert_count == 256);
  CHECK(prof.expert_used_count == 8);
  CHECK(prof.num_attention_heads == 16);
  CHECK(prof.num_key_value_heads == 2);
  CHECK(prof.head_dim == 256);
  CHECK(prof.ssm_group_count == 16);
  CHECK(prof.ssm_time_step_rank == 32);
  CHECK(prof.ssm_state_size == 128);
  CHECK(prof.expert_ffn_length == 512);
  CHECK(prof.shared_expert_ffn_length == 512);
  CHECK(prof.hc_mult == 4);
  CHECK(prof.hc_low_rank == 256);
  CHECK(prof.ple_layers == (std::vector<int>{1}));
  CHECK(prof.ple_head_dim == 128);
  CHECK(prof.ple_n_heads() == 16);
  CHECK(prof.max_position_embeddings == 1048576);
  CHECK(prof.indexer_head_count == 4);
  CHECK(prof.indexer_key_length == 128);
  CHECK(prof.indexer_top_k == 2048);
  CHECK(prof.gdn_repeat_interleave == true);
  CHECK(prof.qsa_exact_tail_only == true);
  CHECK(prof.ple_layer_multipliers == (std::vector<std::uint64_t>{23703573157769ull, 20109073645365ull, 8052911324071ull}));
  CHECK(prof.ple_head_vocab_sizes.front() == 10000019ull);
  CHECK(prof.ple_head_offsets.back() + prof.ple_head_vocab_sizes.back() == 160003086ull);

  // 2. CPU ops: 128x128 block-FP8 matvec, GDN repeat_interleave divergence, QSA exact_tail_only.
  {
    std::vector<std::uint8_t> w(2 * 4, 0x38u);  // 0x38 = +1.0 in E4M3FN
    std::vector<float> sc = {0.5f, 2.0f, -1.0f, 0.25f};
    std::vector<float> x = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> y(2, 0.0f);
    fp8_block_matvec_f32(w, sc, x, 2, 4, 1, 2, y);
    CHECK(std::fabs(y[0] - (2.0f * 0.5f + 2.0f * 2.0f)) < 1e-6f);
    CHECK(std::fabs(y[1] - (2.0f * -1.0f + 2.0f * 0.25f)) < 1e-6f);

    // GDN repeat_interleave=true (kh = vh/2) vs false (kh = vh%2) must differ when num_v_heads=4, num_k_heads=2.
    const int k_h = 2, v_h = 4, hd = 4, kern = 2;
    const int conv_dim = 2 * k_h * hd + v_h * hd;
    std::vector<float> qkv(static_cast<std::size_t>(conv_dim));
    for (int i = 0; i < conv_dim; ++i) qkv[static_cast<std::size_t>(i)] = 0.1f * static_cast<float>((i % 7) - 3);
    std::vector<float> z(static_cast<std::size_t>(v_h * hd), 0.3f);
    std::vector<float> alpha(static_cast<std::size_t>(v_h), 0.1f);
    std::vector<float> beta(static_cast<std::size_t>(v_h), 0.2f);
    std::vector<float> cw(static_cast<std::size_t>(conv_dim * kern), 0.5f);
    std::vector<float> dtb(static_cast<std::size_t>(v_h), 0.05f);
    std::vector<float> aneg(static_cast<std::size_t>(v_h), -0.5f);
    std::vector<float> snorm(static_cast<std::size_t>(hd), 1.0f);
    std::vector<float> cs1, rs1, cs2, rs2;
    std::vector<float> out_mod(static_cast<std::size_t>(v_h * hd)), out_ri(static_cast<std::size_t>(v_h * hd));
    gdn_step_sigmoid_f32(qkv, z, alpha, beta, cw, dtb, aneg, snorm, 1e-6f, kern, k_h, v_h, hd, cs1, rs1, out_mod, false);
    gdn_step_sigmoid_f32(qkv, z, alpha, beta, cw, dtb, aneg, snorm, 1e-6f, kern, k_h, v_h, hd, cs2, rs2, out_ri, true);
    float gdn_diff = 0.0f;
    for (std::size_t i = 0; i < out_mod.size(); ++i) gdn_diff = std::max(gdn_diff, std::fabs(out_mod[i] - out_ri[i]));
    CHECK(gdn_diff > 1e-3f);

    // QSA exact_tail_only at n_kv = 20 (divisible by 4), budget = 8 -> exact 8 positions (not 11!).
    std::vector<float> idx_cache;
    std::vector<float> qn(4, 1.0f), kn(4, 1.0f);
    std::vector<float> q_raw(8, 0.2f), k_raw(4, 0.1f);
    for (int p = 0; p < 19; ++p) {
      k_raw[0] = 0.1f * static_cast<float>(p + 1);
      (void)qsa_select_positions_f32(q_raw, k_raw, qn, kn, 1e-6f, 10000.0f, 4, 2, 4, 4, 8, p, idx_cache, true);
    }
    const auto pos_exact =
        qsa_select_positions_f32(q_raw, k_raw, qn, kn, 1e-6f, 10000.0f, 4, 2, 4, 4, 8, 19, idx_cache, true);
    CHECK(pos_exact.size() == 8u);
    std::vector<float> idx_cache_leg = idx_cache;
    const auto pos_leg =
        qsa_select_positions_f32(q_raw, k_raw, qn, kn, 1e-6f, 10000.0f, 4, 2, 4, 4, 8, 19, idx_cache_leg, false);
    CHECK(pos_leg.size() == 11u);
  }

  // 3. Synthetic HF Qwen4MoeForConditionalGeneration directory: inspect_headers, +1 norm fold, -exp(A_log),
  //    zero-copy fused index_qk_proj split, per-expert block-FP8 validation, and mmap FP8 PLE read!
  {
    TempDir td("hf_qwen4_moe_cpu");
    auto bf16_bytes = [](const std::vector<float>& v) {
      std::vector<std::uint8_t> b(v.size() * 2u);
      for (std::size_t i = 0; i < v.size(); ++i) {
        std::uint32_t u = 0;
        std::memcpy(&u, &v[i], 4);
        const std::uint16_t h = static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        std::memcpy(b.data() + i * 2u, &h, 2u);
      }
      return b;
    };
    auto f32_bytes = [](const std::vector<float>& v) {
      std::vector<std::uint8_t> b(v.size() * 4u);
      if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
      return b;
    };
    auto i64_bytes = [](const std::vector<std::int64_t>& v) {
      std::vector<std::uint8_t> b(v.size() * 8u);
      if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
      return b;
    };

    using EntryTuple = std::tuple<std::string, std::string, std::vector<std::int64_t>, std::vector<std::uint8_t>>;
    std::vector<EntryTuple> s0, s1;
    std::map<std::string, std::string> wm;
    auto put = [&](std::vector<EntryTuple>& dst, const std::string& shard, const std::string& name,
                   const std::string& dt, std::vector<std::int64_t> sh, std::vector<std::uint8_t> bytes) {
      wm[name] = shard;
      dst.emplace_back(name, dt, std::move(sh), std::move(bytes));
    };

    const int V = 16, H = 32, hc = 4, hc_dim = 128, hc_lr = 16, E = 4, ff_e = 16;
    const int k_h = 2, v_h = 4, hd = 16, conv_dim = 2 * k_h * hd + v_h * hd;
    put(s0, "model-00001-of-00002.safetensors", "model.language_model.embed_tokens.weight", "BF16", {V, H},
        bf16_bytes(std::vector<float>(V * H, 0.125f)));
    put(s0, "model-00001-of-00002.safetensors", "lm_head.weight", "BF16", {V, H},
        bf16_bytes(std::vector<float>(V * H, 0.0625f)));
    put(s0, "model-00001-of-00002.safetensors", "model.language_model.hyper_connection_mixer.hc_norm.weight", "BF16",
        {hc_dim}, bf16_bytes(std::vector<float>(hc_dim, 0.25f)));
    put(s0, "model-00001-of-00002.safetensors", "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "BF16", {hc_lr, hc_dim}, bf16_bytes(std::vector<float>(hc_lr * hc_dim, 0.01f)));
    put(s0, "model-00001-of-00002.safetensors", "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        "BF16", {hc_dim, hc_lr}, bf16_bytes(std::vector<float>(hc_dim * hc_lr, 0.01f)));

    for (int il = 0; il < 2; ++il) {
      const std::string lp = "model.language_model.layers." + std::to_string(il) + ".";
      auto& sh = (il == 0) ? s0 : s1;
      const std::string sn = (il == 0) ? "model-00001-of-00002.safetensors" : "model-00002-of-00002.safetensors";
      put(sh, sn, lp + "attn_hyper_connection.hc_norm.weight", "BF16", {hc_dim},
          bf16_bytes(std::vector<float>(hc_dim, 0.5f)));  // +1 -> 1.5
      put(sh, sn, lp + "attn_hyper_connection.input_mix_weight_down.weight", "BF16", {hc_lr, hc_dim},
          bf16_bytes(std::vector<float>(hc_lr * hc_dim, 0.01f)));
      put(sh, sn, lp + "attn_hyper_connection.input_mix_weight_up.weight", "BF16", {hc_dim, hc_lr},
          bf16_bytes(std::vector<float>(hc_dim * hc_lr, 0.01f)));
      put(sh, sn, lp + "attn_hyper_connection.block_inject_weight.weight", "BF16", {hc, hc_dim},
          bf16_bytes(std::vector<float>(hc * hc_dim, 0.01f)));
      put(sh, sn, lp + "mlp_hyper_connection.hc_norm.weight", "BF16", {hc_dim},
          bf16_bytes(std::vector<float>(hc_dim, 0.0f)));
      put(sh, sn, lp + "mlp_hyper_connection.input_mix_weight_down.weight", "BF16", {hc_lr, hc_dim},
          bf16_bytes(std::vector<float>(hc_lr * hc_dim, 0.01f)));
      put(sh, sn, lp + "mlp_hyper_connection.input_mix_weight_up.weight", "BF16", {hc_dim, hc_lr},
          bf16_bytes(std::vector<float>(hc_dim * hc_lr, 0.01f)));
      put(sh, sn, lp + "mlp_hyper_connection.block_inject_weight.weight", "BF16", {hc, hc_dim},
          bf16_bytes(std::vector<float>(hc * hc_dim, 0.01f)));
      if (il == 0) {
        put(sh, sn, lp + "linear_attn.in_proj_qkv.weight", "BF16", {conv_dim, H},
            bf16_bytes(std::vector<float>(conv_dim * H, 0.01f)));
        put(sh, sn, lp + "linear_attn.in_proj_z.weight", "BF16", {v_h * hd, H},
            bf16_bytes(std::vector<float>(v_h * hd * H, 0.01f)));
        put(sh, sn, lp + "linear_attn.in_proj_a.weight", "BF16", {v_h, H},
            bf16_bytes(std::vector<float>(v_h * H, 0.01f)));
        put(sh, sn, lp + "linear_attn.in_proj_b.weight", "BF16", {v_h, H},
            bf16_bytes(std::vector<float>(v_h * H, 0.01f)));
        put(sh, sn, lp + "linear_attn.out_proj.weight", "BF16", {H, v_h * hd},
            bf16_bytes(std::vector<float>(H * v_h * hd, 0.01f)));
        put(sh, sn, lp + "linear_attn.conv1d.weight", "BF16", {conv_dim, 1, 4},
            bf16_bytes(std::vector<float>(conv_dim * 4, 0.25f)));
        put(sh, sn, lp + "linear_attn.dt_bias", "BF16", {v_h}, bf16_bytes(std::vector<float>(v_h, 0.5f)));
        put(sh, sn, lp + "linear_attn.A_log", "F32", {v_h}, f32_bytes(std::vector<float>(v_h, 0.0f)));  // -exp(0) = -1
        put(sh, sn, lp + "linear_attn.norm.weight", "BF16", {hd},
            bf16_bytes(std::vector<float>(hd, 0.75f)));  // NO +1 fold!
      } else {
        put(sh, sn, lp + "ple.key_proj.weight", "BF16", {hc_dim, H}, bf16_bytes(std::vector<float>(hc_dim * H, 0.01f)));
        put(sh, sn, lp + "ple.value_proj.weight", "BF16", {H, H}, bf16_bytes(std::vector<float>(H * H, 0.01f)));
        put(sh, sn, lp + "ple.norm_key.weight", "BF16", {hc_dim}, bf16_bytes(std::vector<float>(hc_dim, 0.0f)));
        put(sh, sn, lp + "ple.norm_query.weight", "BF16", {hc_dim}, bf16_bytes(std::vector<float>(hc_dim, 0.0f)));
        put(sh, sn, lp + "ple.norm_conv.weight", "BF16", {hc_dim}, bf16_bytes(std::vector<float>(hc_dim, 0.0f)));
        put(sh, sn, lp + "ple.conv1d.weight", "BF16", {hc_dim, 1, 4}, bf16_bytes(std::vector<float>(hc_dim * 4, 0.25f)));
        put(sh, sn, lp + "ple.ple_embedding.layer_multipliers", "I64", {3}, i64_bytes({101, 103, 107}));
        put(sh, sn, lp + "ple.ple_embedding.ngram_heads_vocab_sizes", "I64", {4}, i64_bytes({11, 13, 17, 19}));
        put(sh, sn, lp + "ple.ple_embedding.ngram_heads_offsets", "I64", {4}, i64_bytes({0, 11, 24, 41}));
        put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.weight_scale", "BF16", {1}, bf16_bytes({0.5f}));
        put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3", {32, 8},
            std::vector<std::uint8_t>(32 * 8, 0x38u));  // +1.0 * 0.5 = 0.5
        put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.shard_1.weight", "F8_E4M3", {32, 8},
            std::vector<std::uint8_t>(32 * 8, 0x40u));  // +2.0 * 0.5 = 1.0

        put(sh, sn, lp + "self_attn.q_proj.weight", "BF16", {4 * hd * 2, H},
            bf16_bytes(std::vector<float>(4 * hd * 2 * H, 0.01f)));
        put(sh, sn, lp + "self_attn.k_proj.weight", "BF16", {2 * hd, H},
            bf16_bytes(std::vector<float>(2 * hd * H, 0.01f)));
        put(sh, sn, lp + "self_attn.v_proj.weight", "BF16", {2 * hd, H},
            bf16_bytes(std::vector<float>(2 * hd * H, 0.01f)));
        put(sh, sn, lp + "self_attn.o_proj.weight", "BF16", {H, 4 * hd},
            bf16_bytes(std::vector<float>(H * 4 * hd, 0.01f)));
        put(sh, sn, lp + "self_attn.q_norm.weight", "BF16", {hd}, bf16_bytes(std::vector<float>(hd, 0.125f)));
        put(sh, sn, lp + "self_attn.k_norm.weight", "BF16", {hd}, bf16_bytes(std::vector<float>(hd, 0.125f)));
        std::vector<float> qk_vals((4 + 1) * 16 * H, 0.25f);
        for (int i = 4 * 16 * H; i < 5 * 16 * H; ++i) qk_vals[static_cast<std::size_t>(i)] = -0.5f;
        put(sh, sn, lp + "self_attn.indexer.index_qk_proj.weight", "BF16", {80, H}, bf16_bytes(qk_vals));
        put(sh, sn, lp + "self_attn.indexer.q_layernorm.weight", "BF16", {16},
            bf16_bytes(std::vector<float>(16, 0.25f)));  // +1 -> 1.25
        put(sh, sn, lp + "self_attn.indexer.k_layernorm.weight", "BF16", {16},
            bf16_bytes(std::vector<float>(16, 0.5f)));   // +1 -> 1.5
      }
      put(sh, sn, lp + "mlp.gate.weight", "BF16", {E, H}, bf16_bytes(std::vector<float>(E * H, 0.01f)));
      put(sh, sn, lp + "mlp.shared_expert_gate.weight", "BF16", {1, H}, bf16_bytes(std::vector<float>(H, 0.01f)));
      put(sh, sn, lp + "mlp.shared_expert.gate_proj.weight", "BF16", {ff_e, H},
          bf16_bytes(std::vector<float>(ff_e * H, 0.01f)));
      put(sh, sn, lp + "mlp.shared_expert.up_proj.weight", "BF16", {ff_e, H},
          bf16_bytes(std::vector<float>(ff_e * H, 0.01f)));
      put(sh, sn, lp + "mlp.shared_expert.down_proj.weight", "BF16", {H, ff_e},
          bf16_bytes(std::vector<float>(H * ff_e, 0.01f)));
      for (int e = 0; e < E; ++e) {
        const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
        put(sh, sn, ep + "gate_proj.weight", "F8_E4M3", {ff_e, H}, std::vector<std::uint8_t>(ff_e * H, 0x38u));
        put(sh, sn, ep + "gate_proj.weight_scale_inv", "F32", {1, 1}, f32_bytes({0.5f}));
        put(sh, sn, ep + "up_proj.weight", "F8_E4M3", {ff_e, H}, std::vector<std::uint8_t>(ff_e * H, 0x38u));
        put(sh, sn, ep + "up_proj.weight_scale_inv", "F32", {1, 1}, f32_bytes({0.5f}));
        put(sh, sn, ep + "down_proj.weight", "F8_E4M3", {H, ff_e}, std::vector<std::uint8_t>(H * ff_e, 0x38u));
        put(sh, sn, ep + "down_proj.weight_scale_inv", "F32", {1, 1}, f32_bytes({0.5f}));
      }
    }

    write_tiny_safetensors(td.path / "model-00001-of-00002.safetensors", s0);
    write_tiny_safetensors(td.path / "model-00002-of-00002.safetensors", s1);
    {
      std::ofstream cf(td.path / "config.json");
      cf << R"({
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {
          "model_type": "qwen4_moe_text",
          "vocab_size": 16, "hidden_size": 32, "num_hidden_layers": 2,
          "hc_count": 4, "hc_lowrank": 16, "full_attention_interval": 2,
          "layer_types": ["linear_attention", "full_attention"],
          "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
          "partial_rotary_factor": 0.5, "rope_theta": 10000000.0,
          "indexer_n_heads": 4, "indexer_head_dim": 16, "indexer_budget": 16, "indexer_compress_ratio": 4,
          "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2,
          "linear_num_value_heads": 4, "linear_value_head_dim": 16,
          "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
          "shared_expert_intermediate_size": 16,
          "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 2, "ple_conv_kernel_size": 4,
          "ple_embed_dim": 32, "eos_token_id": 1
        }
      })";
    }
    {
      std::ofstream idx(td.path / "model.safetensors.index.json");
      idx << "{\"weight_map\":{";
      bool first = true;
      for (const auto& [k, v] : wm) {
        if (!first) idx << ",";
        first = false;
        idx << "\"" << k << "\":\"" << v << "\"";
      }
      idx << "}}";
    }

    CHECK(Qwen4ExpElasticSet::is_hf_qwen4_moe_dir(td.path));
    CHECK(Qwen4ExpElasticSet::is_safetensors_dir(td.path));
    const auto es = Qwen4ExpElasticSet::inspect_headers(td.path);
    CHECK(es.is_hf_qwen4_moe());
    CHECK(es.ple_mmap_active());
    CHECK(es.ple_mmap_bytes() > 0);
    CHECK(es.config().ple_layers == (std::vector<int>{1}));
    CHECK(es.config().gdn_repeat_interleave == true);
    CHECK(es.config().qsa_exact_tail_only == true);

    // Check +1.0f fold on zero-centered RMSNorms, NO +1 on linear_attn.norm, and -exp(A_log) on ssm_a!
    const auto hc_n0 = es.read_tensor_f32(es.require_tensor("blk.0.hc_attn_norm.weight"));
    CHECK(std::fabs(hc_n0[0] - 1.5f) < 1e-5f);
    const auto ssm_n0 = es.read_tensor_f32(es.require_tensor("blk.0.ssm_norm.weight"));
    CHECK(std::fabs(ssm_n0[0] - 0.75f) < 1e-5f);
    const auto ssm_a0 = es.read_tensor_f32(es.require_tensor("blk.0.ssm_a"));
    CHECK(std::fabs(ssm_a0[0] - (-1.0f)) < 1e-5f);
    const auto idx_qn = es.read_tensor_f32(es.require_tensor("blk.1.indexer.q_norm.weight"));
    const auto idx_kn = es.read_tensor_f32(es.require_tensor("blk.1.indexer.k_norm.weight"));
    CHECK(std::fabs(idx_qn[0] - 1.25f) < 1e-5f);
    CHECK(std::fabs(idx_kn[0] - 1.5f) < 1e-5f);

    // Verify zero-copy index_qk_proj slice split.
    const auto q_w = es.read_tensor_f32(es.require_tensor("blk.1.indexer.q_proj.weight"));
    const auto k_w = es.read_tensor_f32(es.require_tensor("blk.1.indexer.k_proj.weight"));
    CHECK(q_w.size() == 4u * 16u * 32u && std::fabs(q_w[0] - 0.25f) < 1e-5f);
    CHECK(k_w.size() == 16u * 32u && std::fabs(k_w[0] - (-0.5f)) < 1e-5f);

    // Verify mmap FP8 PLE shard decoding across shard 0 and shard 1.
    std::vector<float> ple_r0(8, 0.0f), ple_r32(8, 0.0f);
    es.read_ple_row_f32(0, ple_r0);
    es.read_ple_row_f32(32, ple_r32);
    CHECK(std::fabs(ple_r0[0] - 0.5f) < 1e-5f);
    CHECK(std::fabs(ple_r32[0] - 1.0f) < 1e-5f);
  }

  // 4. Optional live real Qwen4-35B-A3B-FP8 33-shard header + mmap PLE verification when INGINE_REAL_QWEN4_DIR is set.
  if (const char* real_dir = std::getenv("INGINE_REAL_QWEN4_DIR"); real_dir && *real_dir) {
    const std::filesystem::path rd(real_dir);
    CHECK(Qwen4ExpElasticSet::is_hf_qwen4_moe_dir(rd));
    const auto es = Qwen4ExpElasticSet::inspect_headers(rd);
    CHECK(es.is_hf_qwen4_moe());
    CHECK(es.ple_mmap_active());
    CHECK(es.ple_mmap_bytes() > 0);
    CHECK(es.config().canonical_fingerprint() == prof.canonical_fingerprint());
    CHECK(es.config().ple_layer_multipliers == prof.ple_layer_multipliers);
    CHECK(es.config().ple_head_offsets == prof.ple_head_offsets);
    CHECK(es.config().ple_head_vocab_sizes == prof.ple_head_vocab_sizes);
    std::vector<float> row(static_cast<std::size_t>(es.config().ple_head_dim), 0.0f);
    es.read_ple_row_f32(0, row);
    for (float v : row) CHECK(std::isfinite(v));
    es.read_ple_row_f32(150002747ull, row);
    for (float v : row) CHECK(std::isfinite(v));
    std::printf("PASS real Qwen4-35B-A3B-FP8 header+mmap check (%llu MiB mapped PLE)\n",
                static_cast<unsigned long long>(es.ple_mmap_bytes() >> 20));
  }
  std::printf("PASS test_qwen4_35b_a3b_profile_and_hf_loader\n");
}
}  // namespace

int main() {
  test_family_and_synthetic_gguf();
  test_synthetic_elastic_safetensors();
  test_elastic_safetensors_ingress_rejections();
  test_elastic_consumer_layout_rejections();
  test_ggml_dequantizers();
  test_ple_hash_and_eos_semantics();
  test_qsa_dense_and_sparse();
  test_mini_model_e2e();
  test_mixed_vram_pp_stage_planner_262k();
  test_qwen4_loop_ready_cpu_schedule_and_taps();
  test_ple_interleaved_prefetch_and_cache_budget();
  test_qwen4_35b_a3b_profile_and_hf_loader();
  test_real_client_host_ud_q6_k_xl();
  test_real_client_host_elastic_packs();
  std::printf("qwen4exp_phase0: PASS\n");
  return 0;
}
