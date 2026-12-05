// End-to-end HTTP Widen-on-Fail serving tests for Qwen4ExpGpuBackend + ChatServer ([A1]).
// Self-contained: builds a miniature HF Qwen4-35B-A3B safetensors checkpoint + minimal Qwen3.5 BPE tokenizer
// in a temporary directory, serves a real Qwen4ExpGpuBackend over loopback TCP HTTP, and verifies:
//   1. Unverifiable qsa_widen -> 1 attempt, 0 widen fires, 0 B snapshot.
//   2. Verifiable qsa_widen multi-rung escalation (8 -> 16 -> dense) -> zero-KV-copy snapshot, hash-chained audit
//      trace, 0 false commits when all rungs fail, exact commit when verifier passes, and Anthropic /v1/messages.
//   3. Fail-closed HTTP 400 validation (stream=true, missing verifier, empty/non-monotonic schedule, unknown mode,
//      and unsupported backend).
//   4. FakeGenerator multi-rung HTTP escalation across json_object and contains verifiers.
#include "backends/qwen4exp/qwen4exp_gpu.h"
#include "engine/fake_generator.h"
#include "ingine/qsa_sidecar.h"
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
  std::mt19937 rng(20261204u);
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

  // vocab_size=264 matches write_minimal_qwen_tokenizer_and_template; bias printable ASCII tokens [65..90] so
  // greedy outputs are always clean non-empty UTF-8 strings (never immediate EOS).
  const int V = 264, H = 64, hc = 4, hc_dim = 256, hc_lr = 16, E = 8, ff_e = 32;
  const int k_h = 2, v_h = 4, hd = 16, conv_dim = 2 * k_h * hd + v_h * hd;
  const std::string sn0 = "model-00001-of-00002.safetensors";
  const std::string sn1 = "model-00002-of-00002.safetensors";
  put(s0, sn0, "model.language_model.embed_tokens.weight", "BF16", {V, H}, bf16_rand(V * H, 0.1f));
  {
    std::vector<std::uint8_t> lm = bf16_rand(V * H, 0.1f);
    // Zero out special token rows [256..263] in lm_head so greedy decode emits printable ASCII bytes.
    std::memset(lm.data() + static_cast<std::size_t>(256 * H * 2), 0, static_cast<std::size_t>(8 * H * 2));
    // Give uppercase ASCII 'A'..'Z' (65..90) slightly stronger scale so output is clean printable text.
    std::uniform_real_distribution<float> d(0.05f, 0.25f);
    for (int tok = 65; tok <= 90; ++tok) {
      for (int c = 0; c < H; ++c) {
        const float v = d(rng);
        const std::uint32_t u = std::bit_cast<std::uint32_t>(v);
        const std::uint16_t b = static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        const std::size_t idx = static_cast<std::size_t>(tok * H + c);
        lm[2 * idx] = static_cast<std::uint8_t>(b & 0xFFu);
        lm[2 * idx + 1] = static_cast<std::uint8_t>((b >> 8) & 0xFFu);
      }
    }
    put(s0, sn0, "lm_head.weight", "BF16", {V, H}, std::move(lm));
  }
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
      put(sh, sn, lp + "ple.key_proj.weight", "BF16", {hc_dim, H}, bf16_rand(hc_dim * H, 0.04f));
      put(sh, sn, lp + "ple.value_proj.weight", "BF16", {H, H}, bf16_rand(H * H, 0.04f));
      put(sh, sn, lp + "ple.norm_key.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
      put(sh, sn, lp + "ple.norm_query.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
      put(sh, sn, lp + "ple.norm_conv.weight", "BF16", {hc_dim}, bf16_rand(hc_dim, 0.05f));
      put(sh, sn, lp + "ple.conv1d.weight", "BF16", {hc_dim, 1, 4}, bf16_rand(hc_dim * 4, 0.1f));
      put(sh, sn, lp + "ple.ple_embedding.layer_multipliers", "I64", {3}, i64_bytes({1000003, 1000033, 1000037}));
      put(sh, sn, lp + "ple.ple_embedding.ngram_heads_vocab_sizes", "I64", {8},
          i64_bytes({29, 31, 37, 41, 43, 47, 53, 59}));
      put(sh, sn, lp + "ple.ple_embedding.ngram_heads_offsets", "I64", {8},
          i64_bytes({0, 29, 60, 97, 138, 181, 228, 281}));
      put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.weight_scale", "BF16", {1}, bf16_rand(1, 0.0f, 0.0625f));
      put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3", {200, 8}, e4m3_rand(200 * 8));
      put(sh, sn, lp + "ple.ple_embedding.ngram_embedding.shard_1.weight", "F8_E4M3", {160, 8}, e4m3_rand(160 * 8));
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

ingine::QsaWidenAuditTrace parse_trace_json(const Json& tj, std::string final_output = {}) {
  ingine::QsaWidenAuditTrace tr;
  tr.final_output = std::move(final_output);
  tr.verifiable_query = tj.at("verifiable_query").get<bool>();
  tr.committed = tj.at("committed").get<bool>();
  tr.used_dense_fallback = tj.at("used_dense_fallback").get<bool>();
  tr.attempts = tj.at("attempts").get<int>();
  tr.widen_fires = tj.at("widen_fires").get<int>();
  tr.final_budget_tokens = tj.at("final_budget_tokens").get<int>();
  tr.genesis_root = tj.at("genesis_root").get<std::string>();
  tr.head_root = tj.at("head_root").get<std::string>();
  for (const auto& ej : tj.at("entries")) {
    ingine::QsaWidenLedgerEntry e;
    e.attempt_index = ej.at("attempt_index").get<int>();
    e.budget_tokens = ej.at("budget_tokens").get<int>();
    e.verifier_passed = ej.at("verifier_passed").get<bool>();
    e.output_sha256 = ej.at("output_sha256").get<std::string>();
    e.reason = ej.at("reason").get<std::string>();
    e.parent_root = ej.at("parent_root").get<std::string>();
    e.entry_root = ej.at("entry_root").get<std::string>();
    tr.entries.push_back(std::move(e));
  }
  return tr;
}

void test_live_gpu_qwen4exp_http_widen(const std::filesystem::path& model_dir, const ChatFormat& fmt) {
  Qwen4ExpGpuLoadOptions opts;
  opts.model_dir = model_dir;
  opts.max_ctx = 512;
  opts.prefill_chunk = 32;
  opts.kv_bf16 = false;
  opts.ple_cache_bytes = 1ull << 20;
  opts.qsa_widen_schedule = "8,16,dense";
  Qwen4ExpGpuBackend gpu(opts);

  ingine::serve::ServerOptions sopts;
  sopts.model_id = "qwen4exp-test";
  sopts.sampling.temperature = 0.0f;
  ChatServer srv(gpu, fmt, sopts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  struct StopGuard {
    ChatServer& s;
    ~StopGuard() { s.stop(); }
  } sg{srv};

  httplib::Client cli("127.0.0.1", srv.port());
  cli.set_read_timeout(30, 0);

  // 1. /health and /v1/models advertise supports_qsa_widen and live qsa_stats.
  {
    auto r = cli.Get("/health");
    CHECK(r && r->status == 200);
    const Json h = Json::parse(r->body);
    CHECK(h.at("supports_qsa_widen").get<bool>() == true);
    CHECK(h.contains("qsa_stats") && h.at("qsa_stats").at("enabled").get<bool>() == true);

    auto rm = cli.Get("/v1/models");
    CHECK(rm && rm->status == 200);
    const Json m = Json::parse(rm->body);
    CHECK(m.at("data")[0].at("supports_qsa_widen").get<bool>() == true);
  }

  const Json msgs = Json::array({{{"role", "user"}, {"content", "0123456789abcdefghijklmnopqrstuvwxyz verify needle"}}});

  // 2. Unverifiable qsa_widen -> single attempt, 0 widen fires, 0 B snapshot.
  {
    Json body{{"messages", msgs},
              {"max_tokens", 4},
              {"temperature", 0.0},
              {"enable_thinking", false},
              {"qsa_widen", Json{{"verifiable", false}, {"schedule", "8,16,dense"}}}};
    auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    CHECK(r && r->status == 200);
    const Json resp = Json::parse(r->body);
    CHECK(resp.contains("qsa_widen_trace"));
    const auto tr = parse_trace_json(resp.at("qsa_widen_trace"));
    CHECK(tr.verifiable_query == false);
    CHECK(tr.attempts == 1);
    CHECK(tr.widen_fires == 0);
    CHECK(tr.committed == false);
    CHECK(tr.final_budget_tokens == 8);
    CHECK(r->get_header_value("X-Ingine-Qsa-Widen-Attempts") == "1");
    CHECK(r->get_header_value("X-Ingine-Qsa-Widen-Fires") == "0");
    CHECK(r->get_header_value("X-Ingine-Qsa-Widen-Committed") == "false");
    CHECK(r->get_header_value("X-Ingine-Qsa-Widen-Final-Budget") == "8");
    CHECK(gpu.last_widen_snapshot_device_bytes() == 0);
  }

  // 3. Verifiable qsa_widen failing all rungs -> 3 attempts (8->16->dense), 0 false commits, zero-KV-copy snapshot.
  std::string dense_content;
  {
    Json body{{"messages", msgs},
              {"max_tokens", 4},
              {"temperature", 0.0},
              {"enable_thinking", false},
              {"qsa_widen",
               Json{{"verifiable", true},
                    {"schedule", "8,16,dense"},
                    {"verifier", Json{{"mode", "exact_match"}, {"expected", "__IMPOSSIBLE_MATCH__"}}}}}};
    auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    CHECK(r && r->status == 200);
    const Json resp = Json::parse(r->body);
    dense_content = resp.at("choices")[0].at("message").at("content").get<std::string>();
    CHECK(!dense_content.empty());
    const auto tr = parse_trace_json(resp.at("qsa_widen_trace"));
    CHECK(tr.verifiable_query == true);
    CHECK(tr.attempts == 3);
    CHECK(tr.widen_fires == 2);
    CHECK(tr.used_dense_fallback == true);
    CHECK(tr.committed == false);
    CHECK(tr.final_budget_tokens == 0);
    CHECK(tr.entries.size() == 3u);
    CHECK(ingine::verify_qsa_widen_audit_trace(tr).empty());
    CHECK(r->get_header_value("X-Ingine-Qsa-Widen-Final-Budget") == "dense");
    CHECK(gpu.last_widen_snapshot_device_bytes() > 0);
    CHECK(gpu.last_widen_snapshot_device_bytes() < gpu.session_kv_cache_device_bytes() / 4);
  }

  // 4. Verifiable qsa_widen exact_match against dense_content -> commits cleanly with valid hash chain.
  {
    Json body{{"messages", msgs},
              {"max_tokens", 4},
              {"temperature", 0.0},
              {"enable_thinking", false},
              {"qsa_widen",
               Json{{"verifiable", true},
                    {"schedule", "8,16,dense"},
                    {"verifier", Json{{"mode", "exact_match"}, {"expected", dense_content}}}}}};
    auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    CHECK(r && r->status == 200);
    const Json resp = Json::parse(r->body);
    const std::string committed_content = resp.at("choices")[0].at("message").at("content").get<std::string>();
    CHECK(committed_content == dense_content);
    const auto tr = parse_trace_json(resp.at("qsa_widen_trace"), committed_content);
    CHECK(tr.committed == true);
    CHECK(ingine::verify_qsa_widen_audit_trace(tr).empty());
    CHECK(r->get_header_value("X-Ingine-Qsa-Widen-Committed") == "true");
  }

  // 5. Anthropic POST /v1/messages also executes qsa_widen cleanly.
  {
    Json body{{"model", "qwen4exp-test"},
              {"max_tokens", 4},
              {"temperature", 0.0},
              {"thinking", Json{{"type", "disabled"}}},
              {"messages", msgs},
              {"qsa_widen", Json{{"verifiable", true}, {"verifier", Json{{"mode", "non_empty"}}}}}};
    auto r = cli.Post("/v1/messages", body.dump(), "application/json");
    CHECK(r && r->status == 200);
    const Json resp = Json::parse(r->body);
    CHECK(resp.contains("content") && resp.at("content").is_array() && !resp.at("content").empty());
    const std::string anth_text = resp.at("content")[0].at("text").get<std::string>();
    CHECK(!anth_text.empty());
    const auto tr = parse_trace_json(resp.at("qsa_widen_trace"), anth_text);
    CHECK(tr.committed == true);
    CHECK(tr.attempts == 1);
    CHECK(ingine::verify_qsa_widen_audit_trace(tr).empty());
  }

  // 6. Fail-closed HTTP 400 validation on invalid qsa_widen requests.
  {
    const std::vector<Json> bad_bodies = {
        Json{{"messages", msgs}, {"max_tokens", 4}, {"stream", true}, {"qsa_widen", Json{{"verifiable", false}}}},
        Json{{"messages", msgs}, {"max_tokens", 4}, {"qsa_widen", Json{{"verifiable", true}}}},
        Json{{"messages", msgs}, {"max_tokens", 4}, {"qsa_widen", Json{{"verifiable", false}, {"schedule", ""}}}},
        Json{{"messages", msgs}, {"max_tokens", 4}, {"qsa_widen", Json{{"verifiable", false}, {"schedule", "512,128"}}}},
        Json{{"messages", msgs},
             {"max_tokens", 4},
             {"qsa_widen", Json{{"verifiable", true}, {"verifier", Json{{"mode", "unknown_mode"}}}}}},
    };
    for (const auto& b : bad_bodies) {
      auto r = cli.Post("/v1/chat/completions", b.dump(), "application/json");
      CHECK(r && r->status == 400);
    }
  }

  // 7. GET /stats reflects accumulated widen telemetry.
  {
    auto r = cli.Get("/stats");
    CHECK(r && r->status == 200);
    const Json st = Json::parse(r->body);
    CHECK(st.contains("qsa_stats"));
    CHECK(st.at("qsa_stats").at("widen_queries").get<std::uint64_t>() >= 4u);
    CHECK(st.at("qsa_stats").at("widen_fires").get<std::uint64_t>() >= 2u);
    CHECK(st.at("qsa_stats").at("widen_commits").get<std::uint64_t>() >= 2u);
  }

  // 8. Live GPU Qwen4ExpGpuBackend channel-scoped stop tokens inside <think>...</think>
  //    (verifies both generate_request and generate_with_qsa_widen on real CUDA execution).
  srv.stop();
  {
    const auto sc = fmt.stop_channel_config();
    CHECK(sc.enabled());
    const auto stops = fmt.stop_ids();
    const auto prompt_ids = fmt.tokenizer().encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n", true);
    const auto forced_quoted =
        fmt.tokenizer().encode("check <|im_end|> ok</think>done<|im_end|>trailing", true);
    const auto forced_want = fmt.tokenizer().encode("check <|im_end|> ok</think>done<|im_end|>", true);

    ingine::model::Sampling s_gen;
    s_gen.temperature = 0.0f;
    s_gen.forced = forced_quoted;
    s_gen.stop_channel = sc;

    std::vector<std::int32_t> emitted;
    gpu.generate(prompt_ids, static_cast<int>(forced_quoted.size()), s_gen, stops,
                 [&](std::span<const std::int32_t> toks) {
                   emitted.insert(emitted.end(), toks.begin(), toks.end());
                   return true;
                 });
    CHECK(emitted == forced_want);

    // Hard <|endoftext|> inside unclosed <think> must stop immediately on live GPU.
    const auto forced_eos = fmt.tokenizer().encode("stuck<|endoftext|>more", true);
    const auto forced_eos_want = fmt.tokenizer().encode("stuck<|endoftext|>", true);
    s_gen.forced = forced_eos;
    emitted.clear();
    gpu.generate(prompt_ids, static_cast<int>(forced_eos.size()), s_gen, stops,
                 [&](std::span<const std::int32_t> toks) {
                   emitted.insert(emitted.end(), toks.begin(), toks.end());
                   return true;
                 });
    CHECK(emitted == forced_eos_want);

    // Same check through generate_with_qsa_widen on live GPU.
    s_gen.forced = forced_quoted;
    std::vector<std::int32_t> widen_out;
    const auto wtr = gpu.generate_with_qsa_widen(
        prompt_ids, static_cast<int>(forced_quoted.size()), s_gen, stops, /*is_verifiable=*/true,
        [&](std::span<const std::int32_t> toks) {
          return fmt.parse(toks, std::vector<std::int32_t>{sc.think_open_id}).content;
        },
        [](const std::string& txt) -> ingine::QsaVerifyOutcome {
          return {txt == "done", txt == "done" ? "pass_done" : "fail"};
        },
        nullptr, nullptr, &widen_out, nullptr);
    CHECK(wtr.committed);
    CHECK(widen_out == forced_want);
  }
  std::printf("PASS test_live_gpu_qwen4exp_http_widen\n");
}

void test_fake_generator_http_widen_and_unsupported_400(const ChatFormat& fmt) {
  const Json msgs = Json::array({{{"role", "user"}, {"content", "Return JSON"}}});

  // A. Unsupported backend fails closed with HTTP 400.
  {
    FakeGenerator gen(fmt.tokenizer(), "no-widen-fake", 4096);
    ChatServer srv(gen, fmt);
    CHECK(srv.bind("127.0.0.1", 0));
    srv.start();
    struct Guard { ChatServer& s; ~Guard() { s.stop(); } } g{srv};
    httplib::Client cli("127.0.0.1", srv.port());
    auto rh = cli.Get("/health");
    CHECK(rh && rh->status == 200 && Json::parse(rh->body).at("supports_qsa_widen").get<bool>() == false);
    Json body{{"messages", msgs},
              {"max_tokens", 16},
              {"enable_thinking", false},
              {"qsa_widen", Json{{"verifiable", false}}}};
    auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    CHECK(r && r->status == 400);
  }

  // B. Multi-rung escalation across json_object and contains verifiers (128 -> 512 -> dense).
  {
    FakeGenerator gen(fmt.tokenizer(), "widen-fake", 4096);
    gen.set_qsa_widen_responder(
        [](std::span<const std::int32_t>, int budget) -> FakeGenerator::Output {
          if (budget == 128) return std::string("not valid json<|im_end|>");
          if (budget == 512) return std::string("[1, 2, 3]<|im_end|>");
          return std::string("{\"answer\":42}<|im_end|>");
        },
        "128,512,dense");
    ChatServer srv(gen, fmt);
    CHECK(srv.bind("127.0.0.1", 0));
    srv.start();
    struct Guard { ChatServer& s; ~Guard() { s.stop(); } } g{srv};
    httplib::Client cli("127.0.0.1", srv.port());

    // json_object fails 128 ("not valid json") and 512 ("[1, 2, 3]"), commits at dense ("{\"answer\":42}").
    {
      Json body{{"messages", msgs},
                {"max_tokens", 32},
                {"enable_thinking", false},
                {"qsa_widen", Json{{"verifiable", true}, {"verifier", Json{{"mode", "json_object"}}}}}};
      auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
      CHECK(r && r->status == 200);
      const Json resp = Json::parse(r->body);
      const std::string out_txt = resp.at("choices")[0].at("message").at("content").get<std::string>();
      CHECK(out_txt == "{\"answer\":42}");
      const auto tr = parse_trace_json(resp.at("qsa_widen_trace"), out_txt);
      CHECK(tr.attempts == 3 && tr.widen_fires == 2 && tr.committed && tr.used_dense_fallback);
      CHECK(ingine::verify_qsa_widen_audit_trace(tr).empty());
    }
    // contains("42") escalates 128 -> 512 -> dense and commits at dense.
    {
      Json body{{"messages", msgs},
                {"max_tokens", 32},
                {"enable_thinking", false},
                {"qsa_widen",
                 Json{{"verifiable", true}, {"verifier", Json{{"mode", "contains"}, {"expected", "42"}}}}}};
      auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
      CHECK(r && r->status == 200);
      const Json resp = Json::parse(r->body);
      const std::string out_txt = resp.at("choices")[0].at("message").at("content").get<std::string>();
      const auto tr = parse_trace_json(resp.at("qsa_widen_trace"), out_txt);
      CHECK(tr.attempts == 3 && tr.widen_fires == 2 && tr.committed && tr.used_dense_fallback);
      CHECK(ingine::verify_qsa_widen_audit_trace(tr).empty());
    }
    // Unverifiable runs only rung 128 with 0 widen fires.
    {
      Json body{{"messages", msgs},
                {"max_tokens", 32},
                {"enable_thinking", false},
                {"qsa_widen", Json{{"verifiable", false}}}};
      auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
      CHECK(r && r->status == 200);
      const Json resp = Json::parse(r->body);
      CHECK(resp.at("choices")[0].at("message").at("content").get<std::string>() == "not valid json");
      const auto tr = parse_trace_json(resp.at("qsa_widen_trace"));
      CHECK(tr.attempts == 1 && tr.widen_fires == 0 && !tr.committed);
    }
  }
  std::printf("PASS test_fake_generator_http_widen_and_unsupported_400\n");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("skip: no CUDA device available\n");
    return 77;
  }
  TempDir td("qwen4exp_http_widen");
  write_mini_qwen4_hf_checkpoint(td.path);
  const ChatFormat fmt = ChatFormat::load(td.path);
  test_live_gpu_qwen4exp_http_widen(td.path, fmt);
  test_fake_generator_http_widen_and_unsupported_400(fmt);
  std::printf("serve_qwen4exp_qsa_widen: PASS\n");
  return 0;
}
