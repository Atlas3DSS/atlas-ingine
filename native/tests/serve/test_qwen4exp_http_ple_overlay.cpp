// End-to-end HTTP + CUDA tests for live Room-B PLE n-gram overlay patching in Qwen4ExpGpuBackend + ChatServer.
// Self-contained: builds a miniature HF Qwen4-35B-A3B safetensors checkpoint (with sharded FP8 PLE table) + minimal
// Qwen3.5 BPE tokenizer in a temporary directory, serves a real Qwen4ExpGpuBackend over loopback HTTP, and verifies:
//   1. GET/POST/DELETE /v1/ple-overlay lifecycle, exact on-disk .pleovl byte size, matching prompt shift,
//      0.0-diff untouched prompt isolation, bit-exact peel-off restore, and 0 base file mutations.
//   2. Startup ple_overlay_path (.pleovl) bit-for-bit parity with live POST /v1/ple-overlay.
//   3. Active-eviction PLE cache drawer (ple_cache_evictions > 0) bit-for-bit parity vs large cache (0 evictions)
//      both unpatched, patched, and peeled-off (zero base cache contamination).
//   4. Fail-closed HTTP 400 validation (malformed JSON, dim mismatch, OOB row_idx, NaN/Inf bf16, '..' path traversal,
//      symlink rejection, missing file, stream+logits rejection, and unsupported FakeGenerator backend).
#include "backends/qwen4exp/qwen4exp_gpu.h"
#include "engine/fake_generator.h"
#include "ingine/persona.h"
#include "serve/chat_server.h"
#include "text/chat.h"

#include <cuda_runtime.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using ingine::backends::qwen4exp::Qwen4ExpGpuBackend;
using ingine::backends::qwen4exp::Qwen4ExpGpuLoadOptions;
using ingine::engine::FakeGenerator;
using ingine::serve::ChatServer;
using ingine::text::ChatFormat;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const char* tag) {
    path = std::filesystem::temp_directory_path() /
           (std::string("ingine_") + tag + "_" + std::to_string(static_cast<unsigned long long>(::getpid())));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

std::string file_sha256_hex(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  CHECK(in.good());
  std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return ingine::persona::sha256_hex(data.data(), data.size());
}

std::string utf8_from_cp(std::int32_t cp) {
  std::string out;
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else {
    out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

std::string byte_to_symbol(int b) {
  static const auto map = [] {
    std::array<int, 256> m{};
    int next = 256;
    for (int i = 0; i < 256; ++i) {
      const bool vis = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
      m[static_cast<std::size_t>(i)] = vis ? i : next++;
    }
    return m;
  }();
  return utf8_from_cp(map[static_cast<std::size_t>(b)]);
}

void write_minimal_qwen_tokenizer_and_template(const std::filesystem::path& dir) {
  nlohmann::json vocab = nlohmann::json::object();
  int next_id = 0;
  for (int b = 0; b < 256; ++b) vocab[byte_to_symbol(b)] = next_id++;
  nlohmann::json added = nlohmann::json::array();
  const std::vector<std::pair<std::string, bool>> specials = {
      {"<|endoftext|>", true},
      {"<|im_start|>", true},
      {"<|im_end|>", true},
      {"<think>", false},
      {"</think>", false},
      {"<tool_call>", false},
      {"</tool_call>", false},
      {"<|pad|>", true},
  };
  for (const auto& [content, is_sp] : specials) {
    added.push_back({{"id", next_id++},
                     {"content", content},
                     {"special", is_sp},
                     {"single_word", false},
                     {"lstrip", false},
                     {"rstrip", false},
                     {"normalized", false}});
  }
  constexpr std::string_view kQwen2Regex =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
      "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
      "|\\p{N}"
      "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
      "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  nlohmann::json root = {
      {"version", "1.0"},
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array(
             {{{"type", "Split"}, {"pattern", {{"Regex", kQwen2Regex}}}, {"behavior", "Isolated"}, {"invert", false}},
              {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"added_tokens", added},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token", nullptr},
        {"continuing_subword_prefix", nullptr},
        {"end_of_word_suffix", nullptr},
        {"fuse_unk", false},
        {"byte_fallback", false},
        {"ignore_merges", true},
        {"vocab", vocab},
        {"merges", nlohmann::json::array()}}},
  };
  {
    std::ofstream f(dir / "tokenizer.json");
    f << root.dump();
  }
  {
    std::ofstream f(dir / "tokenizer_config.json");
    f << R"({"eos_token": "<|im_end|>", "bos_token": null, "model_max_length": 4096})";
  }
  {
    std::ofstream f(dir / "chat_template.jinja");
    f << "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
         "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
  }
}

using EntryTuple = std::tuple<std::string, std::string, std::vector<std::int64_t>, std::vector<std::uint8_t>>;

void write_safetensors_file(const std::filesystem::path& path, const std::vector<EntryTuple>& entries) {
  std::string hdr = "{";
  std::uint64_t off = 0;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const auto& [name, dt, sh, data] = entries[i];
    if (i > 0) hdr += ",";
    hdr += "\"" + name + "\":{\"dtype\":\"" + dt + "\",\"shape\":[";
    for (std::size_t j = 0; j < sh.size(); ++j) {
      if (j > 0) hdr += ",";
      hdr += std::to_string(sh[j]);
    }
    const std::uint64_t end = off + data.size();
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
    off = end;
  }
  hdr += "}";
  const std::uint64_t hlen = hdr.size();
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  for (const auto& e : entries) {
    const auto& data = std::get<3>(e);
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  }
}

void write_mini_qwen4_hf_checkpoint(const std::filesystem::path& dir) {
  std::mt19937 rng(20261205u);
  auto bf16_rand = [&](std::size_t n, float scale, float bias = 0.0f) {
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<std::uint8_t> out(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
      const float v = d(rng) + bias;
      const std::uint32_t u = std::bit_cast<std::uint32_t>(v);
      const std::uint16_t b = static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
      out[2 * i] = static_cast<std::uint8_t>(b & 0xFFu);
      out[2 * i + 1] = static_cast<std::uint8_t>((b >> 8) & 0xFFu);
    }
    return out;
  };
  auto f32_rand = [&](std::size_t n, float scale, float bias = 0.0f) {
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<std::uint8_t> out(n * 4);
    for (std::size_t i = 0; i < n; ++i) {
      const float v = d(rng) + bias;
      std::memcpy(out.data() + i * 4, &v, 4);
    }
    return out;
  };
  auto i64_bytes = [](std::initializer_list<std::int64_t> vals) {
    std::vector<std::uint8_t> out(vals.size() * 8);
    std::size_t idx = 0;
    for (std::int64_t v : vals) {
      std::memcpy(out.data() + idx * 8, &v, 8);
      ++idx;
    }
    return out;
  };
  auto e4m3_rand = [&](std::size_t n) {
    std::vector<std::uint8_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint8_t c = static_cast<std::uint8_t>((rng() % 55u) + 8u);
      out[i] = static_cast<std::uint8_t>(c | ((rng() & 1u) ? 0x80u : 0x00u));
    }
    return out;
  };

  std::vector<EntryTuple> s0, s1;
  std::map<std::string, std::string> wm;
  auto put = [&](std::vector<EntryTuple>& dst, const std::string& shard, const std::string& name, const std::string& dt,
                 std::vector<std::int64_t> sh, std::vector<std::uint8_t> bytes) {
    wm[name] = shard;
    dst.emplace_back(name, dt, std::move(sh), std::move(bytes));
  };

  const int V = 264, H = 64, hc = 4, hc_dim = 256, hc_lr = 16, E = 8, ff_e = 32;
  const int k_h = 2, v_h = 4, hd = 16, conv_dim = 2 * k_h * hd + v_h * hd;
  const std::string sn0 = "model-00001-of-00002.safetensors";
  const std::string sn1 = "model-00002-of-00002.safetensors";
  put(s0, sn0, "model.language_model.embed_tokens.weight", "BF16", {V, H}, bf16_rand(V * H, 0.1f));
  put(s0, sn0, "lm_head.weight", "BF16", {V, H}, bf16_rand(V * H, 0.15f));
  put(s0, sn0, "model.language_model.hyper_connection_mixer.hc_norm.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
  put(s0, sn0, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {hc_lr, hc_dim},
      bf16_rand(hc_lr * hc_dim, 0.04f));
  put(s0, sn0, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {hc_dim, hc_lr},
      bf16_rand(hc_dim * hc_lr, 0.04f));

  for (int il = 0; il < 4; ++il) {
    auto& sh = (il < 2) ? s0 : s1;
    const std::string& sn = (il < 2) ? sn0 : sn1;
    const std::string lp = "model.language_model.layers." + std::to_string(il) + ".";
    put(sh, sn, lp + "attn_hyper_connection.hc_norm.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
    put(sh, sn, lp + "attn_hyper_connection.input_mix_weight_down.weight", "BF16", {hc_lr, hc_dim},
        bf16_rand(hc_lr * hc_dim, 0.04f));
    put(sh, sn, lp + "attn_hyper_connection.input_mix_weight_up.weight", "BF16", {hc_dim, hc_lr},
        bf16_rand(hc_dim * hc_lr, 0.04f));
    put(sh, sn, lp + "attn_hyper_connection.block_inject_weight.weight", "BF16", {hc, hc_dim},
        bf16_rand(hc * hc_dim, 0.04f));
    put(sh, sn, lp + "mlp_hyper_connection.hc_norm.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
    put(sh, sn, lp + "mlp_hyper_connection.input_mix_weight_down.weight", "BF16", {hc_lr, hc_dim},
        bf16_rand(hc_lr * hc_dim, 0.04f));
    put(sh, sn, lp + "mlp_hyper_connection.input_mix_weight_up.weight", "BF16", {hc_dim, hc_lr},
        bf16_rand(hc_dim * hc_lr, 0.04f));
    put(sh, sn, lp + "mlp_hyper_connection.block_inject_weight.weight", "BF16", {hc, hc_dim},
        bf16_rand(hc * hc_dim, 0.04f));

    if (il == 1) {
      // Larger prime head vocab sizes so disjoint test trigrams have zero hash collisions.
      put(sh, sn, lp + "ple.key_proj.weight", "BF16", {hc_dim, H}, bf16_rand(hc_dim * H, 0.12f));
      put(sh, sn, lp + "ple.value_proj.weight", "BF16", {H, H}, bf16_rand(H * H, 0.12f));
      put(sh, sn, lp + "ple.norm_key.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f, 1.0f));
      put(sh, sn, lp + "ple.norm_query.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f, 1.0f));
      put(sh, sn, lp + "ple.norm_conv.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f, 1.0f));
      put(sh, sn, lp + "ple.conv1d.weight", "BF16", {hc_dim, 1, 4}, bf16_rand(hc_dim * 4, 0.15f));
      put(sh, sn, lp + "ple.ple_embedding.layer_multipliers", "I64", {3}, i64_bytes({1000003, 1000033, 1000037}));
      put(sh, sn, lp + "ple.ple_embedding.ngram_heads_vocab_sizes", "I64", {8},
          i64_bytes({1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049}));
      put(sh, sn, lp + "ple.ple_embedding.ngram_heads_offsets", "I64", {8},
          i64_bytes({0, 1009, 2022, 3041, 4062, 5093, 6126, 7165}));
      put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.weight_scale", "BF16", {1}, bf16_rand(1, 0.0f, 0.25f));
      put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3", {5000, 8}, e4m3_rand(5000 * 8));
      put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.shard_1.weight", "F8_E4M3", {3214, 8}, e4m3_rand(3214 * 8));
    }

    if (il < 3) {
      put(sh, sn, lp + "linear_attn.in_proj_qkv.weight", "BF16", {conv_dim, H}, bf16_rand(conv_dim * H, 0.04f));
      put(sh, sn, lp + "linear_attn.in_proj_z.weight", "BF16", {v_h * hd, H}, bf16_rand(v_h * hd * H, 0.04f));
      put(sh, sn, lp + "linear_attn.in_proj_a.weight", "BF16", {v_h, H}, bf16_rand(v_h * H, 0.04f));
      put(sh, sn, lp + "linear_attn.in_proj_b.weight", "BF16", {v_h, H}, bf16_rand(v_h * H, 0.04f));
      put(sh, sn, lp + "linear_attn.out_proj.weight", "BF16", {H, v_h * hd}, bf16_rand(H * v_h * hd, 0.04f));
      put(sh, sn, lp + "linear_attn.conv1d.weight", "BF16", {conv_dim, 1, 4}, bf16_rand(conv_dim * 4, 0.1f));
      put(sh, sn, lp + "linear_attn.dt_bias", "BF16", {v_h}, bf16_rand(v_h, 0.05f));
      put(sh, sn, lp + "linear_attn.A_log", "F32", {v_h}, f32_rand(v_h, 0.1f, -0.5f));
      put(sh, sn, lp + "linear_attn.norm.weight", "BF16", {hd}, bf16_rand(hd, 0.05f, 1.0f));
    } else {
      put(sh, sn, lp + "self_attn.q_proj.weight", "BF16", {4 * hd * 2, H}, bf16_rand(4 * hd * 2 * H, 0.04f));
      put(sh, sn, lp + "self_attn.k_proj.weight", "BF16", {2 * hd, H}, bf16_rand(2 * hd * H, 0.04f));
      put(sh, sn, lp + "self_attn.v_proj.weight", "BF16", {2 * hd, H}, bf16_rand(2 * hd * H, 0.04f));
      put(sh, sn, lp + "self_attn.o_proj.weight", "BF16", {H, 4 * hd}, bf16_rand(H * 4 * hd, 0.04f));
      put(sh, sn, lp + "self_attn.q_norm.weight", "BF16", {hd}, bf16_rand(hd, 0.05f));
      put(sh, sn, lp + "self_attn.k_norm.weight", "BF16", {hd}, bf16_rand(hd, 0.05f));
      put(sh, sn, lp + "self_attn.indexer.index_qk_proj.weight", "BF16", {5 * 16, H}, bf16_rand(5 * 16 * H, 0.08f));
      put(sh, sn, lp + "self_attn.indexer.q_layernorm.weight", "BF16", {16}, bf16_rand(16, 0.05f));
      put(sh, sn, lp + "self_attn.indexer.k_layernorm.weight", "BF16", {16}, bf16_rand(16, 0.05f));
    }

    put(sh, sn, lp + "mlp.gate.weight", "BF16", {E, H}, bf16_rand(E * H, 0.08f));
    put(sh, sn, lp + "mlp.shared_expert_gate.weight", "BF16", {1, H}, bf16_rand(H, 0.05f));
    put(sh, sn, lp + "mlp.shared_expert.gate_proj.weight", "BF16", {ff_e, H}, bf16_rand(ff_e * H, 0.04f));
    put(sh, sn, lp + "mlp.shared_expert.up_proj.weight", "BF16", {ff_e, H}, bf16_rand(ff_e * H, 0.04f));
    put(sh, sn, lp + "mlp.shared_expert.down_proj.weight", "BF16", {H, ff_e}, bf16_rand(H * ff_e, 0.04f));
    for (int e = 0; e < E; ++e) {
      const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
      put(sh, sn, ep + "gate_proj.weight", "F8_E4M3", {ff_e, H}, e4m3_rand(ff_e * H));
      put(sh, sn, ep + "gate_proj.weight_scale_inv", "F32", {2, 2}, f32_rand(4, 0.02f, 0.05f));
      put(sh, sn, ep + "up_proj.weight", "F8_E4M3", {ff_e, H}, e4m3_rand(ff_e * H));
      put(sh, sn, ep + "up_proj.weight_scale_inv", "F32", {2, 2}, f32_rand(4, 0.02f, 0.05f));
      put(sh, sn, ep + "down_proj.weight", "F8_E4M3", {H, ff_e}, e4m3_rand(H * ff_e));
      put(sh, sn, ep + "down_proj.weight_scale_inv", "F32", {4, 1}, f32_rand(4, 0.02f, 0.05f));
    }
  }

  write_safetensors_file(dir / sn0, s0);
  write_safetensors_file(dir / sn1, s1);
  {
    std::ofstream cf(dir / "config.json");
    cf << R"({
      "model_type": "qwen4_moe",
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "quantization_config": {"quant_method": "fp8", "weight_block_size": [16, 32]},
      "text_config": {
        "model_type": "qwen4_moe_text",
        "vocab_size": 264, "hidden_size": 64, "num_hidden_layers": 4,
        "hc_count": 4, "hc_lowrank": 16, "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "partial_rotary_factor": 0.5, "rope_theta": 10000000.0,
        "indexer_n_heads": 4, "indexer_head_dim": 16, "indexer_budget": 16, "indexer_compress_ratio": 4,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_value_head_dim": 16,
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 4, "ple_conv_kernel_size": 4,
        "ple_embed_dim": 64, "eos_token_id": 258
      }
    })";
  }
  {
    std::ofstream idx(dir / "model.safetensors.index.json");
    idx << "{\"weight_map\":{";
    bool first = true;
    for (const auto& [k, v] : wm) {
      if (!first) idx << ",";
      first = false;
      idx << "\"" << k << "\":\"" << v << "\"";
    }
    idx << "}}";
  }
  write_minimal_qwen_tokenizer_and_template(dir);
}

Json post_chat_logits(httplib::Client& cli, const std::string& prompt) {
  const Json body = {
      {"model", "qwen4exp-overlay-test"},
      {"stream", false},
      {"temperature", 0.0},
      {"max_tokens", 2},
      {"ingine_return_first_logits_b64", true},
      {"messages", Json::array({Json{{"role", "user"}, {"content", prompt}}})},
  };
  auto res = cli.Post("/v1/chat/completions", body.dump(), "application/json");
  CHECK(res != nullptr);
  CHECK(res->status == 200);
  const Json j = Json::parse(res->body);
  CHECK(j.contains("first_step_logits_sha256"));
  CHECK(j.contains("first_step_logits_f32_b64"));
  CHECK(j.at("first_step_logits_dim").get<int>() == 264);
  return j;
}

void test_live_ple_overlay_http_and_eviction(const std::filesystem::path& model_dir, const ChatFormat& fmt,
                                             const std::filesystem::path& scratch_dir) {
  const std::string shard0_sha_before = file_sha256_hex(model_dir / "model-00001-of-00002.safetensors");
  const std::string shard1_sha_before = file_sha256_hex(model_dir / "model-00002-of-00002.safetensors");

  Qwen4ExpGpuLoadOptions opts;
  opts.model_dir = model_dir;
  opts.max_ctx = 512;
  opts.prefill_chunk = 32;
  opts.kv_bf16 = false;
  opts.ple_cache_bytes = 1ull << 20;  // Large cache: 0 evictions.
  Qwen4ExpGpuBackend gpu(opts);

  ingine::serve::ServerOptions sopts;
  sopts.model_id = "qwen4exp-overlay-test";
  sopts.sampling.temperature = 0.0f;
  ChatServer srv(gpu, fmt, sopts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());
  cli.set_read_timeout(60);

  // 1. Health & initial GET /v1/ple-overlay
  {
    auto r = cli.Get("/health");
    CHECK(r && r->status == 200);
    const Json h = Json::parse(r->body);
    CHECK(h.at("supports_ple_overlay").get<bool>() == true);
    CHECK(h.at("ple_overlay").at("active").get<bool>() == false);
  }
  {
    auto r = cli.Get("/v1/ple-overlay");
    CHECK(r && r->status == 200);
    const Json st = Json::parse(r->body);
    CHECK(st.at("supported").get<bool>() == true);
    CHECK(st.at("active").get<bool>() == false);
    CHECK(st.at("entry_count").get<std::uint64_t>() == 0);
    CHECK(st.at("base_ple_edits").get<std::uint64_t>() == 0);
    CHECK(st.at("ple_head_dim").get<int>() == 8);
    CHECK(st.at("ple_n_heads").get<int>() == 8);
    CHECK(st.at("ple_table_rows").get<std::uint64_t>() == 8214);
  }

  // 1b. GET /v1/ple-overlay/export when inactive MUST return 404
  {
    auto r = cli.Get("/v1/ple-overlay/export");
    CHECK(r && r->status == 404);
  }

  // 2. Baseline logits for matching prompt & strictly disjoint untouched prompt
  const std::string p_match = "prefix XYZ target";
  const std::string p_heldout = "completely unrelated alpha beta";
  const Json base_match = post_chat_logits(cli, p_match);
  const Json base_heldout = post_chat_logits(cli, p_heldout);
  const std::string base_match_sha = base_match.at("first_step_logits_sha256").get<std::string>();
  const std::string base_heldout_sha = base_heldout.at("first_step_logits_sha256").get<std::string>();

  // 3. Install live Room-B donor overlay (trigram heads only for "XYZ" -> "QWK", scaled 4.0) inline, then export binary
  const std::filesystem::path ovl_file = scratch_dir / "test_overlay.pleovl";
  std::string exported_bin;
  std::string patched_match_sha;
  {
    const Json post_body = {
        {"edits",
         Json::array({Json{{"target_text", "XYZ"}, {"donor_text", "QWK"}, {"scale", 4.0}, {"heads", "trigram"}}})},
    };
    auto r = cli.Post("/v1/ple-overlay", post_body.dump(), "application/json");
    CHECK(r && r->status == 200);
    const Json st = Json::parse(r->body);
    CHECK(st.at("active").get<bool>() == true);
    CHECK(st.at("entry_count").get<std::uint64_t>() == 4);
    CHECK(st.at("base_ple_edits").get<std::uint64_t>() == 0);
    const std::uint64_t expected_bytes = 24ull + 4ull * (8ull + 8ull * 4ull);
    CHECK(st.at("serialized_bytes").get<std::uint64_t>() == expected_bytes);

    auto rx = cli.Get("/v1/ple-overlay/export");
    CHECK(rx && rx->status == 200);
    CHECK(rx->get_header_value("Content-Type") == "application/octet-stream");
    CHECK(rx->body.size() == expected_bytes);
    exported_bin = rx->body;
    std::ofstream out(ovl_file, std::ios::binary | std::ios::trunc);
    out.write(exported_bin.data(), static_cast<std::streamsize>(exported_bin.size()));
    out.close();
    CHECK(std::filesystem::is_regular_file(ovl_file));
    CHECK(std::filesystem::file_size(ovl_file) == expected_bytes);
  }

  // Matching prompt MUST shift; untouched prompt MUST remain bit-exact!
  {
    const Json pat_match = post_chat_logits(cli, p_match);
    const Json pat_heldout = post_chat_logits(cli, p_heldout);
    patched_match_sha = pat_match.at("first_step_logits_sha256").get<std::string>();
    CHECK(patched_match_sha != base_match_sha);
    CHECK(pat_heldout.at("first_step_logits_sha256").get<std::string>() == base_heldout_sha);

    auto r = cli.Get("/v1/ple-overlay");
    CHECK(r && r->status == 200);
    const Json st = Json::parse(r->body);
    CHECK(st.at("overlay_hits").get<std::uint64_t>() >= 4);
    CHECK(st.at("base_ple_edits").get<std::uint64_t>() == 0);
  }

  // 4. DELETE /v1/ple-overlay -> bit-exact restore on both prompts!
  {
    auto r = cli.Delete("/v1/ple-overlay");
    CHECK(r && r->status == 200);
    const Json st = Json::parse(r->body);
    CHECK(st.at("active").get<bool>() == false);
    CHECK(st.at("entry_count").get<std::uint64_t>() == 0);
    CHECK(st.at("overlay_bytes").get<std::uint64_t>() == 0);
  }
  {
    const Json rest_match = post_chat_logits(cli, p_match);
    const Json rest_heldout = post_chat_logits(cli, p_heldout);
    CHECK(rest_match.at("first_step_logits_sha256").get<std::string>() == base_match_sha);
    CHECK(rest_heldout.at("first_step_logits_sha256").get<std::string>() == base_heldout_sha);
  }

  // 5. Fail-closed HTTP 400/403/415/404 validation & CSRF hardening suite
  {
    auto bad_post = [&](const std::string& body) {
      auto r = cli.Post("/v1/ple-overlay", body, "application/json");
      CHECK(r && r->status == 400);
    };
    bad_post("not json");
    bad_post("{}");
    bad_post(R"({"rows":[]})");
    bad_post(R"({"rows":[{"row_idx":0,"values":[1.0,2.0]}]})");               // wrong dim (2 != 8)
    bad_post(R"({"rows":[{"row_idx":999999,"values":[0,0,0,0,0,0,0,0]}]})");  // OOB row_idx
    bad_post(R"({"rows":[{"row_idx":0,"bf16":[32704,0,0,0,0,0,0,0]}]})");     // NaN bf16 (0x7FC0)
    bad_post(R"({"rows":[{"row_idx":0,"bf16":[32640,0,0,0,0,0,0,0]}]})");     // +Inf bf16 (0x7F80)
    bad_post(R"({"rows":[{"row_idx":0,"values":[0,0,0,0,0,0,0,0]},{"row_idx":0,"values":[1,0,0,0,0,0,0,0]}]})");  // dup row_idx
    // Removed filesystem fields MUST fail closed with HTTP 400!
    bad_post(R"({"path":"/tmp/../etc/passwd"})");
    bad_post(Json{{"path", ovl_file.string()}}.dump());
    bad_post(Json{{"rows", Json::array({Json{{"row_idx", 0}, {"values", Json::array({0, 0, 0, 0, 0, 0, 0, 0})}}})},
                  {"save_path", (scratch_dir / "forbidden_write.pleovl").string()}}
                 .dump());
    CHECK(!std::filesystem::exists(scratch_dir / "forbidden_write.pleovl"));

    // Cross-origin Origin header MUST be refused with HTTP 403 on POST, DELETE, and GET /export!
    const httplib::Headers evil_origin = {{"Origin", "https://evil.example"}};
    {
      auto r = cli.Post("/v1/ple-overlay", evil_origin, R"({"rows":[{"row_idx":0,"values":[0,0,0,0,0,0,0,0]}]})",
                        "application/json");
      CHECK(r && r->status == 403);
    }
    {
      auto r = cli.Delete("/v1/ple-overlay", evil_origin);
      CHECK(r && r->status == 403);
    }
    {
      auto r = cli.Get("/v1/ple-overlay/export", evil_origin);
      CHECK(r && r->status == 403);
    }

    // Wrong Content-Type MUST be refused with HTTP 415!
    {
      auto r = cli.Post("/v1/ple-overlay", R"({"rows":[{"row_idx":0,"values":[0,0,0,0,0,0,0,0]}]})", "text/plain");
      CHECK(r && r->status == 415);
    }

    // Oversized body (> 64 MiB) MUST be refused with HTTP 413 BEFORE JSON parsing!
    {
      std::string huge((64ull << 20) + 16ull, ' ');
      auto r = cli.Post("/v1/ple-overlay", huge, "application/json");
      CHECK(r && r->status == 413);
    }

    // Duplicate row_idx in binary .pleovl MUST be refused with HTTP 400!
    {
      std::string dup_bin = exported_bin;
      // Copy first record's 8-byte row_idx over second record's row_idx (header=24, rec_stride=8+32=40)
      std::memcpy(dup_bin.data() + 24 + 40, dup_bin.data() + 24, 8);
      auto r = cli.Post("/v1/ple-overlay", dup_bin, "application/octet-stream");
      CHECK(r && r->status == 400);
    }

    // Valid application/octet-stream binary POST matches inline POST bit-for-bit!
    {
      auto r = cli.Post("/v1/ple-overlay", exported_bin, "application/octet-stream");
      CHECK(r && r->status == 200);
      const Json bm = post_chat_logits(cli, p_match);
      const Json bh = post_chat_logits(cli, p_heldout);
      CHECK(bm.at("first_step_logits_sha256").get<std::string>() == patched_match_sha);
      CHECK(bh.at("first_step_logits_sha256").get<std::string>() == base_heldout_sha);
      auto rd = cli.Delete("/v1/ple-overlay");
      CHECK(rd && rd->status == 200);
    }

    // stream=true with ingine_return_first_logits_b64=true rejected
    const Json bad_stream = {
        {"model", "qwen4exp-overlay-test"},
        {"stream", true},
        {"ingine_return_first_logits_b64", true},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
    };
    auto rs = cli.Post("/v1/chat/completions", bad_stream.dump(), "application/json");
    CHECK(rs && rs->status == 400);
  }
  srv.stop();

  // 6. Startup --ple-overlay file loading: symlink & nested save_path/path refused; valid .pleovl matches live POST bit-for-bit
  {
    const std::filesystem::path sym = scratch_dir / "sym_overlay.pleovl";
    std::filesystem::create_symlink(ovl_file, sym);
    bool sym_threw = false;
    try {
      Qwen4ExpGpuLoadOptions bad_opts = opts;
      bad_opts.ple_overlay_path = sym;
      Qwen4ExpGpuBackend bad_gpu(bad_opts);
    } catch (const std::invalid_argument&) {
      sym_threw = true;
    }
    CHECK(sym_threw);

    const std::filesystem::path nested_json = scratch_dir / "nested_save.json";
    {
      std::ofstream out(nested_json, std::ios::binary | std::ios::trunc);
      out << R"({"rows":[{"row_idx":0,"values":[0,0,0,0,0,0,0,0]}],"save_path":"/tmp/should_never_write.pleovl"})";
    }
    bool nested_threw = false;
    try {
      Qwen4ExpGpuLoadOptions bad_opts = opts;
      bad_opts.ple_overlay_path = nested_json;
      Qwen4ExpGpuBackend bad_gpu(bad_opts);
    } catch (const std::invalid_argument&) {
      nested_threw = true;
    }
    CHECK(nested_threw);

    Qwen4ExpGpuLoadOptions boot_opts = opts;
    boot_opts.ple_overlay_path = ovl_file;
    Qwen4ExpGpuBackend gpu_boot(boot_opts);
    ChatServer srv_boot(gpu_boot, fmt, sopts);
    CHECK(srv_boot.bind("127.0.0.1", 0));
    srv_boot.start();
    httplib::Client cli_boot("127.0.0.1", srv_boot.port());
    cli_boot.set_read_timeout(60);
    auto r = cli_boot.Get("/v1/ple-overlay");
    CHECK(r && r->status == 200);
    const Json st = Json::parse(r->body);
    CHECK(st.at("active").get<bool>() == true);
    CHECK(st.at("entry_count").get<std::uint64_t>() == 4);
    const Json bm = post_chat_logits(cli_boot, p_match);
    const Json bh = post_chat_logits(cli_boot, p_heldout);
    CHECK(bm.at("first_step_logits_sha256").get<std::string>() == patched_match_sha);
    CHECK(bh.at("first_step_logits_sha256").get<std::string>() == base_heldout_sha);
    srv_boot.stop();
  }

  // 7. Tiny actively-evicting PLE drawer (ple_cache_evictions > 0) bit-exact parity!
  {
    Qwen4ExpGpuLoadOptions tight_opts = opts;
    tight_opts.ple_cache_bytes = 128;  // Clamped to 1 set x 4 ways = 4 slots -> massive active evictions!
    Qwen4ExpGpuBackend gpu_tight(tight_opts);
    ChatServer srv_tight(gpu_tight, fmt, sopts);
    CHECK(srv_tight.bind("127.0.0.1", 0));
    srv_tight.start();
    httplib::Client cli_tight("127.0.0.1", srv_tight.port());
    cli_tight.set_read_timeout(60);

    // Unpatched parity under active evictions
    const Json tm_base = post_chat_logits(cli_tight, p_match);
    const Json th_base = post_chat_logits(cli_tight, p_heldout);
    CHECK(tm_base.at("first_step_logits_sha256").get<std::string>() == base_match_sha);
    CHECK(th_base.at("first_step_logits_sha256").get<std::string>() == base_heldout_sha);
    {
      auto r = cli_tight.Get("/v1/ple-overlay");
      CHECK(r && r->status == 200);
      const Json st = Json::parse(r->body);
      CHECK(st.at("ple_cache_slots").get<std::uint64_t>() == 4);
      CHECK(st.at("ple_cache_evictions").get<std::uint64_t>() > 50);
    }

    // Patched parity under active evictions (loads exported .pleovl via application/octet-stream POST)
    {
      auto r = cli_tight.Post("/v1/ple-overlay", exported_bin, "application/octet-stream");
      CHECK(r && r->status == 200);
    }
    const Json tm_pat = post_chat_logits(cli_tight, p_match);
    const Json th_pat = post_chat_logits(cli_tight, p_heldout);
    CHECK(tm_pat.at("first_step_logits_sha256").get<std::string>() == patched_match_sha);
    CHECK(th_pat.at("first_step_logits_sha256").get<std::string>() == base_heldout_sha);

    // Peel-off parity under active evictions (zero base cache contamination)
    {
      auto r = cli_tight.Delete("/v1/ple-overlay");
      CHECK(r && r->status == 200);
    }
    const Json tm_rest = post_chat_logits(cli_tight, p_match);
    const Json th_rest = post_chat_logits(cli_tight, p_heldout);
    CHECK(tm_rest.at("first_step_logits_sha256").get<std::string>() == base_match_sha);
    CHECK(th_rest.at("first_step_logits_sha256").get<std::string>() == base_heldout_sha);
    srv_tight.stop();
  }

  // Base checkpoint files strictly untouched
  CHECK(file_sha256_hex(model_dir / "model-00001-of-00002.safetensors") == shard0_sha_before);
  CHECK(file_sha256_hex(model_dir / "model-00002-of-00002.safetensors") == shard1_sha_before);
}

void test_unsupported_backend_rejects_ple_overlay(const ChatFormat& fmt) {
  FakeGenerator fake(fmt.tokenizer(), "fake-no-ple", 512, FakeGenerator::Responder{}, 0.0);
  ChatServer srv(fake, fmt, {});
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());
  auto rg = cli.Get("/v1/ple-overlay");
  CHECK(rg && rg->status == 400);
  auto re = cli.Get("/v1/ple-overlay/export");
  CHECK(re && re->status == 400);
  auto rp = cli.Post("/v1/ple-overlay", R"({"rows":[{"row_idx":0,"values":[0]}]})", "application/json");
  CHECK(rp && rp->status == 400);
  auto rd = cli.Delete("/v1/ple-overlay");
  CHECK(rd && rd->status == 400);
  srv.stop();
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    std::fprintf(stderr, "serve_qwen4exp_ple_overlay: no CUDA GPU available; skipping\n");
    return 0;
  }
  TempDir tmp("qwen4exp_http_ple_overlay");
  const auto model_dir = tmp.path / "mini_model";
  const auto scratch_dir = tmp.path / "scratch";
  std::filesystem::create_directories(model_dir);
  std::filesystem::create_directories(scratch_dir);
  write_mini_qwen4_hf_checkpoint(model_dir);
  const ChatFormat fmt = ChatFormat::load(model_dir);

  test_live_ple_overlay_http_and_eviction(model_dir, fmt, scratch_dir);
  test_unsupported_backend_rejects_ple_overlay(fmt);
  std::fprintf(stdout, "serve_qwen4exp_ple_overlay: ALL PASS\n");
  return 0;
}
