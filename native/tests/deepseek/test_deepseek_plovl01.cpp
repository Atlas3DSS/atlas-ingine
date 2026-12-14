// Pure-CPU unit & HTTP integration tests for DeepSeek-V4.1 full N-Gram support (WP-1):
//   1. NGramBackendKind / PolicyMode / NGramCapabilities / resolve_ngram_policy fail-loud matrix
//      (including force_on and --ple-overlay fail-loud on unsupported models).
//   2. Shared core/plovl_store hardened PLOVL01 binary/JSON/file loader (F32 + BF16 round-trip,
//      >= 10 malformed / security-hardening fail-closed cases).
//   3. DeepSeekTieredHostStore (Schema A 2-layer Engram + Schema B IQ4_NL PLE):
//      - Bit-exact F32 gather parity vs raw mmap + scalar dequant
//      - 4-way host LRU cache cold misses -> warm hits -> active evictions (0-diff)
//      - Live PLOVL01 binary & JSON edits load across all Engram slots, 0 held-out diffs,
//        exact 0-diff peel-off restore, export->file->reload round-trip, and 0 base file mutations.
//   4. Loopback HTTP ChatServer integration (/health, /stats, GET/POST/DELETE /v1/ple-overlay,
//      /v1/ngram-overlay, /export, Origin 403 CSRF guard, and unsupported backend HTTP 400).
#include "core/plovl_store.h"
#include "engine/fake_generator.h"
#include "ingine/model_backend.h"
#include "ingine/ngram_backend.h"
#include "ingine/persona.h"
#include "model/deepseek/backend.h"
#include "model/deepseek/engram.h"
#include "model/deepseek/scalar_ops.h"
#include "model/deepseek/tiered_weights.h"
#include "serve/chat_server.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;
namespace ds = ingine::model::deepseek;
namespace ng = ingine::ngram;
namespace ic = ingine::core;

#define REQUIRE(cond)                                                                         \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": REQUIRE(" #cond ")\n";     \
      std::abort();                                                                           \
    }                                                                                         \
  } while (0)

#define REQUIRE_THROWS(expr, ExcType)                                                         \
  do {                                                                                        \
    bool caught__ = false;                                                                    \
    try {                                                                                     \
      (void)(expr);                                                                           \
    } catch (const ExcType&) {                                                                \
      caught__ = true;                                                                        \
    } catch (const std::exception& e__) {                                                     \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": unexpected exception for "  \
                << #expr << ": " << e__.what() << "\n";                                       \
      std::abort();                                                                           \
    }                                                                                         \
    if (!caught__) {                                                                          \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": expected " #ExcType         \
                << " from " #expr "\n";                                                       \
      std::abort();                                                                           \
    }                                                                                         \
  } while (0)

namespace {

struct TempDir {
  fs::path path;
  explicit TempDir(const char* tag) {
    path = fs::temp_directory_path() /
           (std::string("ingine_ds_plovl01_") + tag + "_" + std::to_string(static_cast<unsigned long long>(::getpid())));
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

std::string file_sha256(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  REQUIRE(in.good());
  std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return ingine::persona::sha256_hex(data.data(), data.size());
}

ds::DeepSeekV41Config make_compact_config(bool multi_engram_layers) {
  ds::DeepSeekV41Config cfg = ds::DeepSeekV41Config::default_base();
  cfg.vocab_size = 512;
  cfg.hidden_size = 256;
  cfg.moe_intermediate_size = 256;
  cfg.num_hidden_layers = 4;
  cfg.num_attention_heads = 8;
  cfg.num_key_value_heads = 1;
  cfg.head_dim = 64;
  cfg.qk_rope_head_dim = 16;
  cfg.q_lora_rank = 256;
  cfg.o_lora_rank = 128;
  cfg.o_groups = 2;
  cfg.n_routed_experts = 8;
  cfg.num_experts_per_tok = 2;
  cfg.sliding_window = 16;
  cfg.kv_source_layer_ids = {1, 3};
  cfg.index_source_layer_ids = {1, 2, 3};
  cfg.candidate_source_layer_id = 3;
  cfg.candidate_topk_blocks = 2;
  cfg.candidate_block_size = 4;
  cfg.index_n_heads = 4;
  cfg.index_head_dim = 32;
  cfg.index_topk = 4;
  cfg.compress_ratios = {0, 2, 2, 1};
  cfg.engram_layer_ids = multi_engram_layers ? std::vector<int32_t>{1, 3} : std::vector<int32_t>{1};
  cfg.engram_num_embeddings = multi_engram_layers ? std::vector<uint64_t>{512ULL, 512ULL}
                                                  : std::vector<uint64_t>{512ULL};
  cfg.engram_max_ngram_size = 4;
  cfg.engram_n_heads = 4;
  cfg.engram_head_dim = 64;
  cfg.engram_vocab_size = 512;
  cfg.engram_compressed_vocab_size = 512;
  cfg.engram_pad_token_id = 2;
  cfg.bos_token_id = 0;
  cfg.eos_token_id = 1;
  cfg.pad_token_id = 2;
  return cfg;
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

void write_minimal_tokenizer(const fs::path& dir) {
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
  constexpr std::string_view kRegex =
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
             {{{"type", "Split"}, {"pattern", {{"Regex", kRegex}}}, {"behavior", "Isolated"}, {"invert", false}},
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

// CPU Generator backed directly by a real DeepSeekTieredHostStore so ChatServer HTTP routes
// (/health, /stats, /v1/ple-overlay, /v1/ngram-overlay, /v1/chat/completions) exercise real DeepSeek PLOVL01 code.
class DeepSeekCpuPlovlGenerator final : public ingine::model::Generator {
 public:
  DeepSeekCpuPlovlGenerator(ds::DeepSeekTieredHostStore& store, const ingine::text::Tokenizer& tok)
      : store_(store), tok_(tok) {}

  std::string model_id() const override { return "deepseek-v41-flash-cpu-plovl"; }
  std::string model_family() const override { return "deepseek_v4"; }
  int max_model_len() const override { return 4096; }
  bool supports_ple_overlay() const override { return store_.has_engram_table(); }
  ingine::model::PleOverlayStatus ple_overlay_status() const override {
    return store_.engram_overlay_status(invalidations_.load(std::memory_order_relaxed));
  }
  ng::NGramCapabilities ngram_capabilities() const override { return store_.engram_ngram_capabilities(); }
  ng::NGramTelemetry ngram_telemetry() const override { return store_.engram_ngram_telemetry(); }

  ingine::model::PleOverlayStatus install_ple_overlay_json(std::string_view json_body) override {
    std::lock_guard<std::mutex> lk(mu_);
    (void)store_.install_engram_overlay_json(json_body);
    invalidations_.fetch_add(1u, std::memory_order_relaxed);
    return ple_overlay_status();
  }
  ingine::model::PleOverlayStatus install_ple_overlay_binary(std::span<const std::uint8_t> bytes) override {
    std::lock_guard<std::mutex> lk(mu_);
    (void)store_.install_engram_overlay_binary(bytes);
    invalidations_.fetch_add(1u, std::memory_order_relaxed);
    return ple_overlay_status();
  }
  std::optional<std::vector<std::uint8_t>> export_ple_overlay_binary() const override {
    return store_.export_engram_overlay_binary();
  }
  ingine::model::PleOverlayStatus clear_ple_overlay() override {
    std::lock_guard<std::mutex> lk(mu_);
    (void)store_.clear_engram_overlay();
    invalidations_.fetch_add(1u, std::memory_order_relaxed);
    return ple_overlay_status();
  }

  ingine::model::GenerateStats generate(std::span<const int32_t> prompt,
                                        int max_new_tokens,
                                        const ingine::model::Sampling& /*sampling*/,
                                        std::span<const int32_t> /*stop_ids*/,
                                        const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    ds::EngramHashSession hs;
    std::string err;
    REQUIRE(hs.init_from_config(store_.pack().config, &err));
    std::vector<int32_t> clamped(prompt.begin(), prompt.end());
    for (int32_t& id : clamped) {
      if (id < 0 || id >= store_.pack().config.vocab_size) id = 0;
    }
    std::vector<int64_t> hashes;
    REQUIRE(hs.step(clamped.data(), nullptr, clamped.size(), &hashes, &err));
    const int n_slots = hs.num_layers();
    const int cols = hs.cols_per_layer();
    for (int s = 0; s < n_slots; ++s) {
      std::vector<int64_t> ids(clamped.size() * static_cast<size_t>(cols), -1LL);
      for (size_t t = 0; t < clamped.size(); ++t) {
        for (int c = 0; c < cols; ++c) {
          ids[t * static_cast<size_t>(cols) + static_cast<size_t>(c)] =
              hashes[(t * static_cast<size_t>(n_slots) + static_cast<size_t>(s)) * static_cast<size_t>(cols) +
                     static_cast<size_t>(c)];
        }
      }
      std::vector<float> rows_f32;
      REQUIRE(store_.gather_engram_rows_f32(s, ids, &rows_f32, nullptr, nullptr, &err));
    }
    ingine::model::GenerateStats st;
    st.prompt_tokens = static_cast<int>(prompt.size());
    std::vector<int32_t> out = tok_.encode("ok", false);
    if (static_cast<int>(out.size()) > max_new_tokens) out.resize(static_cast<size_t>(max_new_tokens));
    st.generated_tokens = static_cast<int>(out.size());
    if (!out.empty()) (void)on_tokens(out);
    return st;
  }

 private:
  ds::DeepSeekTieredHostStore& store_;
  const ingine::text::Tokenizer& tok_;
  mutable std::mutex mu_;
  std::atomic<std::uint64_t> invalidations_{0};
};

// ---------------------------------------------------------------------------
// Test 1: NGramBackendKind, PolicyMode, and fail-loud force_on matrix
// ---------------------------------------------------------------------------
void test_ngram_backend_policy_and_fail_loud() {
  std::cout << "[Test 1] NGramBackendKind / PolicyMode / force_on fail-loud matrix...\n";

  REQUIRE(std::string(ng::to_string(ng::PolicyMode::Auto)) == "auto");
  REQUIRE(std::string(ng::to_string(ng::PolicyMode::ForceOn)) == "force_on");
  REQUIRE(std::string(ng::to_string(ng::PolicyMode::ForceOff)) == "force_off");
  REQUIRE(ng::parse_policy_mode("auto") == ng::PolicyMode::Auto);
  REQUIRE(ng::parse_policy_mode("force_on") == ng::PolicyMode::ForceOn);
  REQUIRE(ng::parse_policy_mode("on") == ng::PolicyMode::ForceOn);
  REQUIRE(ng::parse_policy_mode("force_off") == ng::PolicyMode::ForceOff);
  REQUIRE(ng::parse_policy_mode("off") == ng::PolicyMode::ForceOff);
  REQUIRE_THROWS(ng::parse_policy_mode("maybe"), std::invalid_argument);

  REQUIRE(std::string(ng::to_string(ng::NGramBackendKind::Off)) == "off");
  REQUIRE(std::string(ng::to_string(ng::NGramBackendKind::NativeEngram)) == "native");
  REQUIRE(std::string(ng::to_string(ng::NGramBackendKind::ExternalNGramDraft)) == "draft");
  REQUIRE(std::string(ng::to_string(ng::NGramBackendKind::ExternalVerifiedLedger)) == "ledger");
  REQUIRE(std::string(ng::to_string(ng::NGramBackendKind::Hybrid)) == "hybrid");
  REQUIRE(!ng::parse_ngram_mode_option("auto").has_value());
  REQUIRE(*ng::parse_ngram_mode_option("native") == ng::NGramBackendKind::NativeEngram);
  REQUIRE(*ng::parse_ngram_mode_option("draft") == ng::NGramBackendKind::ExternalNGramDraft);
  REQUIRE(*ng::parse_ngram_mode_option("ledger") == ng::NGramBackendKind::ExternalVerifiedLedger);
  REQUIRE(*ng::parse_ngram_mode_option("hybrid") == ng::NGramBackendKind::Hybrid);
  REQUIRE(*ng::parse_ngram_mode_option("off") == ng::NGramBackendKind::Off);
  REQUIRE_THROWS(ng::parse_ngram_backend_kind("magic"), std::invalid_argument);

  // Unsupported model (e.g. Inkling2 / Qwen3.8: no native Engram/PLE table, no draft wired yet).
  ng::NGramCapabilities unsupported{};
  unsupported.has_native_engram_table = false;
  unsupported.supports_plovl01_overlay = false;
  unsupported.supports_external_ngram_draft = false;
  unsupported.supports_verified_ledger = true;

  {
    const auto r = ng::resolve_ngram_policy(ng::PolicyMode::Auto, std::nullopt, unsupported);
    REQUIRE(r.active_kind == ng::NGramBackendKind::Off);
    REQUIRE(r.effective_policy == ng::PolicyMode::Auto);
    REQUIRE(!r.human_override);
  }
  {
    const auto r = ng::resolve_ngram_policy(ng::PolicyMode::ForceOff, std::nullopt, unsupported);
    REQUIRE(r.active_kind == ng::NGramBackendKind::Off);
    REQUIRE(r.effective_policy == ng::PolicyMode::ForceOff);
    REQUIRE(r.human_override);
  }
  // ForceOn, explicit NativeEngram, ExternalNGramDraft, Hybrid without DB, or PLOVL01 overlay MUST fail loud!
  REQUIRE_THROWS(ng::resolve_ngram_policy(ng::PolicyMode::ForceOn, std::nullopt, unsupported), std::invalid_argument);
  REQUIRE_THROWS(ng::resolve_ngram_policy(ng::PolicyMode::Auto, ng::NGramBackendKind::NativeEngram, unsupported),
                 std::invalid_argument);
  REQUIRE_THROWS(ng::resolve_ngram_policy(ng::PolicyMode::Auto, ng::NGramBackendKind::ExternalNGramDraft, unsupported),
                 std::invalid_argument);
  REQUIRE_THROWS(ng::resolve_ngram_policy(ng::PolicyMode::Auto, ng::NGramBackendKind::ExternalVerifiedLedger,
                                          unsupported, false, false),
                 std::invalid_argument);
  REQUIRE_THROWS(ng::resolve_ngram_policy(ng::PolicyMode::Auto, ng::NGramBackendKind::Hybrid, unsupported, false, false),
                 std::invalid_argument);
  REQUIRE_THROWS(ng::resolve_ngram_policy(ng::PolicyMode::Auto, std::nullopt, unsupported, /*has_overlay=*/true),
                 std::invalid_argument);

  // Capability validation via ModelBackend admission validator rejects Inkling2 force_on & --ple-overlay.
  {
    const auto inkling_caps = ingine::model::inkling_default_capabilities();
    REQUIRE(!inkling_caps.supports_ple_overlay);
    ingine::model::RuntimeOptions rt_force_on;
    rt_force_on.ngram_policy = ng::PolicyMode::ForceOn;
    REQUIRE_THROWS(ingine::model::validate_runtime_options_against_capabilities(inkling_caps, rt_force_on),
                   std::invalid_argument);

    ingine::model::RuntimeOptions rt_ovl;
    rt_ovl.ple_overlay_path = "/tmp/does_not_matter.pleovl";
    REQUIRE_THROWS(ingine::model::validate_runtime_options_against_capabilities(inkling_caps, rt_ovl),
                   std::invalid_argument);
  }

  // Supported native Engram model (DeepSeekV4 / Qwen4Exp).
  ng::NGramCapabilities native_caps{};
  native_caps.has_native_engram_table = true;
  native_caps.supports_plovl01_overlay = true;
  native_caps.native_max_ngram_size = 4;
  native_caps.native_head_dim = 64;
  native_caps.native_table_layers = 2;
  native_caps.native_table_rows = 1024;

  {
    const auto r = ng::resolve_ngram_policy(ng::PolicyMode::Auto, std::nullopt, native_caps, true);
    REQUIRE(r.active_kind == ng::NGramBackendKind::NativeEngram);
    REQUIRE(!r.human_override);
  }
  {
    const auto r = ng::resolve_ngram_policy(ng::PolicyMode::ForceOn, std::nullopt, native_caps, true);
    REQUIRE(r.active_kind == ng::NGramBackendKind::NativeEngram);
    REQUIRE(r.effective_policy == ng::PolicyMode::ForceOn);
    REQUIRE(r.human_override);
  }
  // Policy conflicts fail loud.
  REQUIRE_THROWS(ng::resolve_ngram_policy(ng::PolicyMode::ForceOff, std::nullopt, native_caps, true),
                 std::invalid_argument);
  REQUIRE_THROWS(ng::resolve_ngram_policy(ng::PolicyMode::ForceOff, ng::NGramBackendKind::NativeEngram, native_caps),
                 std::invalid_argument);
  REQUIRE_THROWS(ng::resolve_ngram_policy(ng::PolicyMode::ForceOn, ng::NGramBackendKind::Off, native_caps),
                 std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Test 2: Shared core/plovl_store binary/JSON/file hardening
// ---------------------------------------------------------------------------
void test_shared_plovl_store_hardening() {
  std::cout << "[Test 2] Shared core/plovl_store F32/BF16 round-trip & malformed fail-closed suite...\n";
  TempDir tmp("plovl_store");

  constexpr std::size_t D = 8;
  constexpr std::uint64_t N = 100;
  std::unordered_map<std::uint64_t, std::vector<float>> rows;
  rows[42] = {1.0f, -2.5f, 3.25f, 0.0f, 4.5f, -0.125f, 7.0f, 8.5f};
  rows[5] = {-1.0f, 2.0f, -3.0f, 4.0f, -5.0f, 6.0f, -7.0f, 8.0f};

  const std::vector<std::uint8_t> bin = ic::plovl_serialize_binary(rows, D);
  REQUIRE(ic::plovl_has_binary_magic(bin));
  REQUIRE(bin.size() == ic::plovl_canonical_binary_bytes(2, D));

  // Verify ascending row_idx sort order in serialized binary.
  std::uint64_t first_key = 0, second_key = 0;
  std::memcpy(&first_key, bin.data() + ic::kPlovlHeaderBytes, 8);
  std::memcpy(&second_key, bin.data() + ic::kPlovlHeaderBytes + 8 + D * 4, 8);
  REQUIRE(first_key == 5 && second_key == 42);

  // F32 parse round-trip.
  const auto parsed = ic::plovl_parse_binary(bin, D, N);
  REQUIRE(parsed->rows.size() == 2);
  REQUIRE(parsed->rows.at(5) == rows.at(5));
  REQUIRE(parsed->rows.at(42) == rows.at(42));
  REQUIRE(parsed->overlay_bytes == 2 * D * sizeof(float));
  REQUIRE(parsed->serialized_bytes == bin.size());

  // BF16 (dtype=2) binary parse.
  {
    std::vector<std::uint8_t> bf16_bin(ic::kPlovlHeaderBytes + 8 + D * 2, 0);
    std::memcpy(bf16_bin.data(), ic::kPlovlMagic, 8);
    const std::uint32_t dim_u32 = D;
    const std::uint32_t dt_u32 = ic::kPlovlDtypeBf16;
    const std::uint64_t cnt_u64 = 1;
    const std::uint64_t ridx = 11;
    std::memcpy(bf16_bin.data() + 8, &dim_u32, 4);
    std::memcpy(bf16_bin.data() + 12, &dt_u32, 4);
    std::memcpy(bf16_bin.data() + 16, &cnt_u64, 8);
    std::memcpy(bf16_bin.data() + 24, &ridx, 8);
    for (std::size_t j = 0; j < D; ++j) {
      const std::uint16_t b = ds::f32_to_bf16_rne(static_cast<float>(j) - 3.5f);
      std::memcpy(bf16_bin.data() + 32 + j * 2, &b, 2);
    }
    const auto p_bf16 = ic::plovl_parse_binary(bf16_bin, D, N);
    REQUIRE(p_bf16->rows.size() == 1);
    for (std::size_t j = 0; j < D; ++j) {
      REQUIRE(p_bf16->rows.at(11)[j] == static_cast<float>(j) - 3.5f);
    }
  }

  // Malformed binary inputs (9 distinct fail-closed cases).
  {
    // 1. Truncated header
    std::vector<std::uint8_t> bad(bin.begin(), bin.begin() + 12);
    REQUIRE_THROWS(ic::plovl_parse_binary(bad, D, N), std::invalid_argument);
  }
  {
    // 2. Bad magic
    auto bad = bin;
    bad[6] = '9';
    REQUIRE_THROWS(ic::plovl_parse_binary(bad, D, N), std::invalid_argument);
  }
  {
    // 3. Dim mismatch
    REQUIRE_THROWS(ic::plovl_parse_binary(bin, D + 1, N), std::invalid_argument);
  }
  {
    // 4. Unsupported dtype
    auto bad = bin;
    const std::uint32_t dt = 99;
    std::memcpy(bad.data() + 12, &dt, 4);
    REQUIRE_THROWS(ic::plovl_parse_binary(bad, D, N), std::invalid_argument);
  }
  {
    // 5. Count == 0
    std::vector<std::uint8_t> bad(ic::kPlovlHeaderBytes, 0);
    std::memcpy(bad.data(), ic::kPlovlMagic, 8);
    const std::uint32_t dim_u32 = D, dt_u32 = 1;
    std::memcpy(bad.data() + 8, &dim_u32, 4);
    std::memcpy(bad.data() + 12, &dt_u32, 4);
    REQUIRE_THROWS(ic::plovl_parse_binary(bad, D, N), std::invalid_argument);
  }
  {
    // 6. Trailing byte / size mismatch
    auto bad = bin;
    bad.push_back(0);
    REQUIRE_THROWS(ic::plovl_parse_binary(bad, D, N), std::invalid_argument);
  }
  {
    // 7. Out-of-range row_idx
    REQUIRE_THROWS(ic::plovl_parse_binary(bin, D, 40), std::out_of_range);
  }
  {
    // 8. NaN / Inf payload
    auto bad = bin;
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(bad.data() + ic::kPlovlHeaderBytes + 8, &nan_v, 4);
    REQUIRE_THROWS(ic::plovl_parse_binary(bad, D, N), std::invalid_argument);
  }
  {
    // 9. Duplicate row_idx
    auto bad = bin;
    const std::uint64_t dup = 5;
    std::memcpy(bad.data() + ic::kPlovlHeaderBytes + 8 + D * 4, &dup, 8);
    REQUIRE_THROWS(ic::plovl_parse_binary(bad, D, N), std::invalid_argument);
  }

  // File loader hardening: valid read, traversal, symlink, empty file, directory.
  const fs::path ok_file = tmp.path / "valid.pleovl";
  {
    std::ofstream out(ok_file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
  }
  REQUIRE(ic::plovl_read_file_readonly(ok_file) == bin);
  REQUIRE_THROWS(ic::plovl_read_file_readonly(tmp.path / ".." / "valid.pleovl"), std::invalid_argument);
  REQUIRE_THROWS(ic::plovl_read_file_readonly(tmp.path / "missing.pleovl"), std::invalid_argument);
  REQUIRE_THROWS(ic::plovl_read_file_readonly(tmp.path), std::invalid_argument);
  const fs::path empty_file = tmp.path / "empty.pleovl";
  { std::ofstream out(empty_file, std::ios::binary); }
  REQUIRE_THROWS(ic::plovl_read_file_readonly(empty_file), std::invalid_argument);
  const fs::path link_file = tmp.path / "link.pleovl";
  fs::create_symlink(ok_file, link_file);
  REQUIRE_THROWS(ic::plovl_read_file_readonly(link_file), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Test 3: DeepSeek Schema A (2-layer) + Schema B (IQ4_NL): LRU + PLOVL01 + 0-diff peel-off
// ---------------------------------------------------------------------------
void run_store_plovl_suite(const fs::path& dir,
                           bool multi_engram_layers,
                           ds::DeepSeekSyntheticQuantProfile profile,
                           uint32_t seed) {
  std::string err;
  ds::DeepSeekV41Config cfg = make_compact_config(multi_engram_layers);
  ds::GgufPack pack;
  ds::ExpectedGgufPackPin pin;
  if (!ds::write_synthetic_deepseek_gguf_pack(dir, cfg, profile, /*num_shards=*/2, seed, &pack, &pin, &err)) {
    std::cerr << "write_synthetic_deepseek_gguf_pack failed: " << err << "\n";
    REQUIRE(false);
  }
  REQUIRE(pack.is_verified_for_reuse());

  // Record base shard digests BEFORE any store operations (invariant: 0 base file mutations).
  std::vector<std::string> base_shard_hashes;
  for (const auto& s : pack.shards) base_shard_hashes.push_back(file_sha256(s.path));

  // Tight explicit host LRU cache budget (16 slots = 4 sets x 4 ways) so evictions are forced & verified.
  ds::DeepSeekPlacementOptions opts;
  opts.vram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
  opts.kv_workspace_reserve_bytes = 16ULL * 1024ULL * 1024ULL;
  opts.host_ram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
  opts.min_lru_slots = 4;
  const uint64_t row_data_b = static_cast<uint64_t>(cfg.engram_head_dim) * sizeof(float);
  const uint64_t bytes_per_set = 4ULL * (row_data_b + sizeof(uint64_t)) + sizeof(uint8_t);
  opts.engram_cache_bytes = 4ULL * bytes_per_set;  // exactly 4 sets x 4 ways = 16 slots

  ds::DeepSeekTieredHostStore store;
  REQUIRE(store.init(pack, opts, /*require_verified_pack=*/true, &err));
  REQUIRE(store.has_engram_table());
  REQUIRE(store.engram_head_dim() == cfg.engram_head_dim);
  const int n_slots = static_cast<int>(pack.config.engram_layer_ids.size());
  const int expected_layers = (pack.config.schema_kind == ds::GgufSchemaKind::SchemaB_Ple) ? 1 : n_slots;
  REQUIRE(store.engram_table_layers() == expected_layers);
  REQUIRE(store.engram_overlay_status().ple_cache_slots == 16ULL);
  REQUIRE(store.engram_overlay_status().base_ple_edits == 0ULL);

  // Helper: independent raw-mmap + scalar_ops dequant reference.
  auto ref_base_rows = [&](int slot, const std::vector<int64_t>& ids) -> std::vector<float> {
    std::vector<uint8_t> raw;
    uint64_t rb = 0;
    ds::GgmlType tp = ds::GgmlType::Q8_0;
    std::string rerr;
    REQUIRE(store.gather_engram_rows_raw(slot, ids, &raw, &rb, &tp, nullptr, nullptr, &rerr));
    const int d = store.engram_head_dim();
    std::vector<float> out(ids.size() * static_cast<size_t>(d), 0.0f);
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] < 0) continue;
      REQUIRE(ds::dequant_ggml_row(static_cast<uint32_t>(tp), raw.data() + i * static_cast<size_t>(rb), d,
                                   out.data() + i * static_cast<size_t>(d)));
    }
    return out;
  };

  // 1. Cold misses -> warm LRU hits -> bit-exact F32 parity (including negative masked barrier rows).
  const std::vector<int64_t> small_ids = {0, 3, -1, 7, 11, 3, -1, 15};
  const std::vector<float> expected_small_s0 = ref_base_rows(0, small_ids);
  std::vector<float> got_small;
  REQUIRE(store.gather_engram_rows_f32(0, small_ids, &got_small, nullptr, nullptr, &err));
  REQUIRE(got_small == expected_small_s0);
  {
    const auto st = store.engram_overlay_status();
    REQUIRE(st.ple_cache_misses == 6ULL);  // 6 non-negative lookups (row 3 appears twice on cold batch)
    REQUIRE(st.ple_cache_hits == 0ULL);
    REQUIRE(st.ple_cache_evictions == 0ULL);
    REQUIRE(st.overlay_hits == 0ULL);
  }

  // Repeat identical query -> all 6 lookups MUST hit host LRU!
  got_small.clear();
  REQUIRE(store.gather_engram_rows_f32(0, small_ids, &got_small, nullptr, nullptr, &err));
  REQUIRE(got_small == expected_small_s0);
  {
    const auto st = store.engram_overlay_status();
    REQUIRE(st.ple_cache_hits == 6ULL);
    REQUIRE(st.ple_cache_misses == 6ULL);
  }

  // 2. Active LRU eviction sweep (> 80 unique rows into 16-slot cache) across all slots -> evictions > 0 & 0-diff!
  std::vector<int64_t> sweep_ids;
  for (int64_t r = 0; r < 96; ++r) sweep_ids.push_back(r);
  for (int s = 0; s < n_slots; ++s) {
    const std::vector<float> ref_sweep = ref_base_rows(s, sweep_ids);
    std::vector<float> got_sweep;
    REQUIRE(store.gather_engram_rows_f32(s, sweep_ids, &got_sweep, nullptr, nullptr, &err));
    REQUIRE(got_sweep == ref_sweep);
  }
  {
    const auto st = store.engram_overlay_status();
    REQUIRE(st.ple_cache_evictions > 0ULL);
    const auto tel = store.engram_ngram_telemetry();
    REQUIRE(tel.active_kind == ng::NGramBackendKind::NativeEngram);
    REQUIRE(tel.native_cache_evictions == st.ple_cache_evictions);
    REQUIRE(tel.native_lookups >= 12ULL + 96ULL * static_cast<uint64_t>(n_slots));
    REQUIRE(tel.base_table_edits == 0ULL);
  }

  // 3. Live PLOVL01 binary overlay across all slots: target shift, 0 held-out diffs, exact 0-diff peel-off!
  const int d = store.engram_head_dim();
  const int64_t target_r0 = 13;
  const int64_t heldout_r0 = 29;
  const int64_t target_r1 = 19;
  const int64_t heldout_r1 = 37;
  std::unordered_map<std::uint64_t, std::vector<float>> ov_rows;
  std::vector<float> vec0(static_cast<size_t>(d));
  std::vector<float> vec1(static_cast<size_t>(d));
  for (int j = 0; j < d; ++j) {
    vec0[static_cast<size_t>(j)] = 10.0f + 0.25f * static_cast<float>(j);
    vec1[static_cast<size_t>(j)] = -20.0f + 0.5f * static_cast<float>(j);
  }
  const uint64_t flat_r0 = store.engram_slot_row_base(0) + static_cast<uint64_t>(target_r0);
  ov_rows[flat_r0] = vec0;
  if (n_slots > 1) {
    const uint64_t flat_r1 = store.engram_slot_row_base(1) + static_cast<uint64_t>(target_r1);
    if (flat_r1 != flat_r0) ov_rows[flat_r1] = vec1;
  }

  const std::vector<float> base_probe_s0 = ref_base_rows(0, {target_r0, heldout_r0});
  const std::vector<float> base_probe_s1 = (n_slots > 1) ? ref_base_rows(1, {target_r1, heldout_r1}) : std::vector<float>{};

  const std::vector<std::uint8_t> ov_bin = ic::plovl_serialize_binary(ov_rows, static_cast<size_t>(d));
  const auto st_installed = store.install_engram_overlay_binary(ov_bin);
  REQUIRE(st_installed.active);
  REQUIRE(st_installed.entry_count == ov_rows.size());
  REQUIRE(st_installed.serialized_bytes == ov_bin.size());
  REQUIRE(st_installed.base_ple_edits == 0ULL);

  const std::array<int64_t, 2> probe_ids_s0 = {target_r0, heldout_r0};
  const std::array<int64_t, 2> probe_ids_s1 = {target_r1, heldout_r1};
  std::vector<float> patched_s0;
  REQUIRE(store.gather_engram_rows_f32(0, probe_ids_s0, &patched_s0, nullptr, nullptr, &err));
  REQUIRE(std::equal(vec0.begin(), vec0.end(), patched_s0.begin()));
  REQUIRE(std::equal(base_probe_s0.begin() + d, base_probe_s0.end(), patched_s0.begin() + d));  // 0 held-out diffs!
  if (n_slots > 1) {
    std::vector<float> patched_s1;
    REQUIRE(store.gather_engram_rows_f32(1, probe_ids_s1, &patched_s1, nullptr, nullptr, &err));
    REQUIRE(std::equal(vec1.begin(), vec1.end(), patched_s1.begin()));
    REQUIRE(std::equal(base_probe_s1.begin() + d, base_probe_s1.end(), patched_s1.begin() + d));
  }
  REQUIRE(store.engram_overlay_status().overlay_hits >= static_cast<uint64_t>(n_slots));

  // Exact 0-diff peel-off restore (zero base cache contamination!).
  const auto st_cleared = store.clear_engram_overlay();
  REQUIRE(!st_cleared.active);
  REQUIRE(st_cleared.entry_count == 0ULL);
  std::vector<float> peeled_s0;
  REQUIRE(store.gather_engram_rows_f32(0, probe_ids_s0, &peeled_s0, nullptr, nullptr, &err));
  REQUIRE(peeled_s0 == base_probe_s0);
  if (n_slots > 1) {
    std::vector<float> peeled_s1;
    REQUIRE(store.gather_engram_rows_f32(1, probe_ids_s1, &peeled_s1, nullptr, nullptr, &err));
    REQUIRE(peeled_s1 == base_probe_s1);
  }

  // 4. JSON "edits" (DeepSeek EngramHashSession hashed donor->target with scale=1.5) + export->file->reload round-trip!
  const std::vector<int32_t> tgt_toks = {11, 22, 33, 44};
  const std::vector<int32_t> dnr_toks = {55, 66, 77, 88};
  const Json edit_req = {
      {"edits",
       Json::array({{{"target_tokens", tgt_toks}, {"donor_tokens", dnr_toks}, {"scale", 1.5}, {"heads", "all"}}})}};
  const auto st_edit = store.install_engram_overlay_json(edit_req.dump());
  REQUIRE(st_edit.active);
  REQUIRE(st_edit.entry_count > 0ULL);

  // Verify hashed target rows now equal 1.5f * base(donor_row) across every slot!
  ds::EngramHashSession hs_tgt, hs_dnr;
  REQUIRE(hs_tgt.init_from_config(pack.config, &err));
  REQUIRE(hs_dnr.init_from_config(pack.config, &err));
  std::vector<int64_t> h_tgt, h_dnr;
  REQUIRE(hs_tgt.step(tgt_toks.data(), nullptr, tgt_toks.size(), &h_tgt, &err));
  REQUIRE(hs_dnr.step(dnr_toks.data(), nullptr, dnr_toks.size(), &h_dnr, &err));
  const int cols = hs_tgt.cols_per_layer();
  const size_t last_base = (tgt_toks.size() - 1u) * static_cast<size_t>(n_slots * cols);
  for (int s = 0; s < n_slots; ++s) {
    std::vector<int64_t> t_ids(static_cast<size_t>(cols));
    std::vector<int64_t> d_ids(static_cast<size_t>(cols));
    for (int c = 0; c < cols; ++c) {
      t_ids[static_cast<size_t>(c)] = h_tgt[last_base + static_cast<size_t>(s * cols + c)];
      d_ids[static_cast<size_t>(c)] = h_dnr[last_base + static_cast<size_t>(s * cols + c)];
    }
    const std::vector<float> donor_base = ref_base_rows(s, d_ids);
    std::vector<float> got_tgt;
    REQUIRE(store.gather_engram_rows_f32(s, t_ids, &got_tgt, nullptr, nullptr, &err));
    REQUIRE(got_tgt.size() == donor_base.size());
    for (size_t k = 0; k < got_tgt.size(); ++k) {
      REQUIRE(got_tgt[k] == donor_base[k] * 1.5f);
    }
  }

  // Export binary -> clear -> reload from file -> exact match!
  const auto exported = store.export_engram_overlay_binary();
  REQUIRE(exported.has_value());
  const fs::path ovl_file = dir / "exported.pleovl";
  {
    std::ofstream f(ovl_file, std::ios::binary);
    f.write(reinterpret_cast<const char*>(exported->data()), static_cast<std::streamsize>(exported->size()));
  }
  REQUIRE_THROWS(store.install_engram_overlay_json(R"({"path":"/etc/passwd"})"), std::invalid_argument);
  REQUIRE_THROWS(store.install_engram_overlay_json(R"({"save_path":"/tmp/x"})"), std::invalid_argument);
  // Duplicate layer_slots in JSON edits must fail closed instead of silently overwriting snap->rows.
  {
    bool threw_dup_slots = false;
    try {
      (void)store.install_engram_overlay_json(
          R"({"edits":[{"target_tokens":[11,22,33,44],"donor_tokens":[55,66,77,88],"scale":1.0,"layer_slots":[0,0]}]})");
    } catch (const std::invalid_argument& e) {
      threw_dup_slots = (std::string(e.what()).find("duplicate") != std::string::npos);
    }
    REQUIRE(threw_dup_slots);
  }
  REQUIRE(store.engram_overlay_status().active);  // failed installs leave prior overlay intact!

  // Bypass flag must return exact base rows without consulting the active overlay.
  {
    std::vector<int64_t> t_ids(static_cast<size_t>(cols));
    for (int c = 0; c < cols; ++c) t_ids[static_cast<size_t>(c)] = h_tgt[last_base + static_cast<size_t>(c)];
    const std::vector<float> base_tgt = ref_base_rows(0, t_ids);
    std::vector<float> got_bypass;
    REQUIRE(store.gather_engram_rows_f32(0, t_ids, &got_bypass, nullptr, nullptr, &err, /*bypass_overlay=*/true));
    REQUIRE(got_bypass == base_tgt);
  }

  (void)store.clear_engram_overlay();
  REQUIRE(!store.export_engram_overlay_binary().has_value());
  const auto st_reloaded = store.load_engram_overlay_file(ovl_file);
  REQUIRE(st_reloaded.active);
  REQUIRE(st_reloaded.entry_count == st_edit.entry_count);
  const auto re_exported = store.export_engram_overlay_binary();
  REQUIRE(re_exported.has_value() && *re_exported == *exported);

  // Confirm 0 base shard mutations on disk.
  for (size_t i = 0; i < pack.shards.size(); ++i) {
    REQUIRE(file_sha256(pack.shards[i].path) == base_shard_hashes[i]);
  }
}

void test_deepseek_store_schema_a_and_b() {
  std::cout << "[Test 3] DeepSeek Schema A (2-layer) & Schema B (IQ4_NL) LRU + PLOVL01 + 0-diff peel-off...\n";
  TempDir tmp("store_ab");
  run_store_plovl_suite(tmp.path / "schema_a", /*multi_engram_layers=*/true,
                        ds::DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4, 20261205U);
  run_store_plovl_suite(tmp.path / "schema_b", /*multi_engram_layers=*/true,
                        ds::DeepSeekSyntheticQuantProfile::Mix256gSchemaB, 20261206U);
}

// ---------------------------------------------------------------------------
// Test 4: Loopback HTTP ChatServer integration (/health, /stats, /v1/ple-overlay, /v1/ngram-overlay)
// ---------------------------------------------------------------------------
void test_http_server_deepseek_plovl_and_stats() {
  std::cout << "[Test 4] HTTP ChatServer /health, /stats, /v1/ple-overlay, /v1/ngram-overlay & fail-closed 400...\n";
  TempDir tmp("http_srv");
  write_minimal_tokenizer(tmp.path);
  const ingine::text::ChatFormat fmt = ingine::text::ChatFormat::load(tmp.path);

  std::string err;
  ds::DeepSeekV41Config cfg = make_compact_config(/*multi_engram_layers=*/true);
  ds::GgufPack pack;
  ds::ExpectedGgufPackPin pin;
  REQUIRE(ds::write_synthetic_deepseek_gguf_pack(tmp.path / "gguf", cfg,
                                                 ds::DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4,
                                                 /*num_shards=*/2, 20261207U, &pack, &pin, &err));

  ds::DeepSeekPlacementOptions opts;
  opts.vram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
  opts.kv_workspace_reserve_bytes = 16ULL * 1024ULL * 1024ULL;
  opts.host_ram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
  opts.min_lru_slots = 4;
  opts.engram_cache_bytes = 4096ULL;  // tiny cache to force active evictions over HTTP chat too
  ds::DeepSeekTieredHostStore store;
  REQUIRE(store.init(pack, opts, /*require_verified_pack=*/true, &err));

  // 4a. DeepSeek PLOVL01-capable server.
  {
    DeepSeekCpuPlovlGenerator gen(store, fmt.tokenizer());
    ingine::serve::ServerOptions srv_opts;
    srv_opts.model_id = "deepseek-v41-flash-test";
    ingine::serve::ChatServer srv(gen, fmt, srv_opts);
    REQUIRE(srv.bind("127.0.0.1", 0));
    srv.start();
    httplib::Client cli("127.0.0.1", srv.port());

    // /health advertises supports_ple_overlay + ngram_capabilities + ngram + ple_overlay.
    auto r_health = cli.Get("/health");
    REQUIRE(r_health && r_health->status == 200);
    const Json hj = Json::parse(r_health->body);
    REQUIRE(hj["model_family"] == "deepseek_v4");
    REQUIRE(hj["supports_ple_overlay"] == true);
    REQUIRE(hj["ngram_capabilities"]["has_native_engram_table"] == true);
    REQUIRE(hj["ngram_capabilities"]["supports_plovl01_overlay"] == true);
    REQUIRE(hj["ngram_capabilities"]["native_max_ngram_size"] == 4);
    REQUIRE(hj["ngram_capabilities"]["native_head_dim"] == 64);
    REQUIRE(hj["ngram_capabilities"]["native_table_layers"] == 2);
    REQUIRE(hj["ple_overlay"]["supported"] == true);
    REQUIRE(hj["ple_overlay"]["active"] == false);
    REQUIRE(hj["ngram"]["active_kind"] == "native");
    REQUIRE(hj["ngram"]["base_table_edits"] == 0);

    // POST /v1/ple-overlay with target_text/donor_text (tokenized by ChatServer!).
    const Json ov_body = {
        {"edits",
         Json::array({{{"target_text", "alpha beta gamma delta"},
                       {"donor_text", "omega sigma kappa lambda"},
                       {"scale", 1.25}}})}};
    auto r_post = cli.Post("/v1/ple-overlay", ov_body.dump(), "application/json");
    REQUIRE(r_post && r_post->status == 200);
    const Json pj = Json::parse(r_post->body);
    REQUIRE(pj["active"] == true);
    REQUIRE(pj["entry_count"].get<uint64_t>() > 0);
    REQUIRE(pj["prefix_cache_invalidations"] == 1);

    // CSRF Origin guard rejects mutating / export endpoints with 403.
    httplib::Headers evil_hdrs = {{"Origin", "https://evil.example"}};
    auto r_csrf = cli.Post("/v1/ple-overlay", evil_hdrs, ov_body.dump(), "application/json");
    REQUIRE(r_csrf && r_csrf->status == 403);
    auto r_csrf_exp = cli.Get("/v1/ngram-overlay/export", evil_hdrs);
    REQUIRE(r_csrf_exp && r_csrf_exp->status == 403);

    // Forbidden 'path' and 'save_path' fail closed with HTTP 400.
    auto r_path = cli.Post("/v1/ple-overlay", R"({"path":"/etc/passwd"})", "application/json");
    REQUIRE(r_path && r_path->status == 400);
    auto r_save = cli.Post("/v1/ple-overlay", R"({"save_path":"/tmp/x.pleovl"})", "application/json");
    REQUIRE(r_save && r_save->status == 400);

    // Trigger chat completion mentioning the patched n-gram so overlay_hits and host LRU counters advance.
    const Json chat_req = {
        {"model", "deepseek-v41-flash-test"},
        {"max_tokens", 4},
        {"messages", Json::array({{{"role", "user"}, {"content", "Test alpha beta gamma delta now"}}})}};
    auto r_chat = cli.Post("/v1/chat/completions", chat_req.dump(), "application/json");
    REQUIRE(r_chat && r_chat->status == 200);

    // /stats reports live ple_overlay + ngram Engram telemetry!
    auto r_stats = cli.Get("/stats");
    REQUIRE(r_stats && r_stats->status == 200);
    const Json sj = Json::parse(r_stats->body);
    REQUIRE(sj.contains("ple_overlay"));
    REQUIRE(sj.contains("ngram"));
    REQUIRE(sj["ple_overlay"]["active"] == true);
    REQUIRE(sj["ple_overlay"]["overlay_hits"].get<uint64_t>() > 0);
    REQUIRE(sj["ple_overlay"]["base_ple_edits"] == 0);
    REQUIRE(sj["ngram"]["active_kind"] == "native");
    REQUIRE(sj["ngram"]["native_lookups"].get<uint64_t>() > 0);
    REQUIRE(sj["ngram"]["overlay_hits"].get<uint64_t>() > 0);
    REQUIRE(sj["ngram"]["native_cache_misses"].get<uint64_t>() > 0);
    REQUIRE(sj["ngram"]["native_cache_evictions"].get<uint64_t>() > 0);
    REQUIRE(sj["ple_overlay"]["ple_cache_evictions"].get<uint64_t>() > 0);
    REQUIRE(sj["ngram"]["base_table_edits"] == 0);
    REQUIRE(sj["ngram"]["engram_ms"].is_number() && sj["ngram"]["engram_ms"].get<double>() >= 0.0);

    // Export binary via /v1/ngram-overlay/export -> DELETE /v1/ngram-overlay -> re-install binary!
    auto r_exp = cli.Get("/v1/ngram-overlay/export");
    REQUIRE(r_exp && r_exp->status == 200);
    REQUIRE(r_exp->body.size() >= ic::kPlovlHeaderBytes);
    REQUIRE(std::memcmp(r_exp->body.data(), ic::kPlovlMagic, 8) == 0);

    auto r_del = cli.Delete("/v1/ngram-overlay");
    REQUIRE(r_del && r_del->status == 200);
    const Json dj = Json::parse(r_del->body);
    REQUIRE(dj["active"] == false);
    REQUIRE(dj["prefix_cache_invalidations"] == 2);

    auto r_exp_empty = cli.Get("/v1/ple-overlay/export");
    REQUIRE(r_exp_empty && r_exp_empty->status == 404);

    auto r_rebin = cli.Post("/v1/ple-overlay", r_exp->body, "application/octet-stream");
    REQUIRE(r_rebin && r_rebin->status == 200);
    const Json rbj = Json::parse(r_rebin->body);
    REQUIRE(rbj["active"] == true);
    REQUIRE(rbj["entry_count"] == pj["entry_count"]);
    REQUIRE(rbj["prefix_cache_invalidations"] == 3);

    srv.stop();
  }

  // 4b. Unsupported model backend (FakeGenerator Inkling2): /health false + /v1/ple-overlay 400.
  {
    ingine::engine::FakeGenerator fake(fmt.tokenizer(), "Inkling-2-Mini-fake", 4096);
    ingine::serve::ServerOptions srv_opts;
    srv_opts.model_id = "Inkling-2-Mini-fake";
    ingine::serve::ChatServer srv(fake, fmt, srv_opts);
    REQUIRE(srv.bind("127.0.0.1", 0));
    srv.start();
    httplib::Client cli("127.0.0.1", srv.port());

    auto r_h = cli.Get("/health");
    REQUIRE(r_h && r_h->status == 200);
    const Json hj = Json::parse(r_h->body);
    REQUIRE(hj["supports_ple_overlay"] == false);
    REQUIRE(hj["ngram_capabilities"]["has_native_engram_table"] == false);
    REQUIRE(hj["ngram_capabilities"]["supports_plovl01_overlay"] == false);

    auto r_get = cli.Get("/v1/ple-overlay");
    REQUIRE(r_get && r_get->status == 400);
    auto r_post = cli.Post("/v1/ngram-overlay", R"({"rows":[]})", "application/json");
    REQUIRE(r_post && r_post->status == 400);
    auto r_del = cli.Delete("/v1/ple-overlay");
    REQUIRE(r_del && r_del->status == 400);

    srv.stop();
  }
}

}  // namespace

int main() {
  test_ngram_backend_policy_and_fail_loud();
  test_shared_plovl_store_hardening();
  test_deepseek_store_schema_a_and_b();
  test_http_server_deepseek_plovl_and_stats();
  std::cout << "[PASS] All DeepSeek WP-1 PLOVL01 + Host LRU + /stats + NGramBackendKind tests passed.\n";
  return 0;
}
