// Zero-skip CPU C++20 test suite and cross-language benchmark for Open N-Gram v2 (.ong / .ongc):
//   - ingine/open_ngram_format.h (ONG2 & ONGC binary codecs, SHA-256, strict UTF-8, duplicate-key JSON)
//   - ingine/open_ngram_compiler.h (lazy local compiler, FS-0075 lstat cache, #1363 BPE-shatter defense)
//   - Direct integration with ingine::text::Tokenizer, SuffixNgramDrafter, and lossless verify_ngram_drafts.
#include "ingine/ngram_drafter.h"
#include "ingine/open_ngram_compiler.h"
#include "ingine/open_ngram_format.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using namespace ingine::open_ngram;
using ingine::model::NgramDraftConfig;
using ingine::model::NgramDraftPolicy;
using ingine::model::NgramVerifySampling;
using ingine::model::SuffixNgramDrafter;
using ingine::model::verify_ngram_drafts;
using ingine::text::Tokenizer;

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      throw std::runtime_error("check failed");                                   \
    }                                                                             \
  } while (0)

#define CHECK_THROWS(expr)                                                          \
  do {                                                                              \
    bool threw_ = false;                                                            \
    try {                                                                           \
      (void)(expr);                                                                 \
    } catch (const std::exception&) {                                               \
      threw_ = true;                                                                \
    }                                                                               \
    if (!threw_) {                                                                  \
      std::fprintf(stderr, "%s:%d: expected throw: %s\n", __FILE__, __LINE__, #expr); \
      throw std::runtime_error("expected throw");                                   \
    }                                                                               \
  } while (0)

class IngineTokenizerView final : public ITokenizerView {
 public:
  IngineTokenizerView(Tokenizer tok, std::string sha256) : tok_(std::move(tok)), sha256_(std::move(sha256)) {
    (void)hex_to_sha256(sha256_);
  }

  [[nodiscard]] std::string tokenizer_sha256() const override { return sha256_; }
  [[nodiscard]] std::size_t vocab_size() const override { return tok_.vocab_size(); }
  [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text) const override {
    return tok_.encode(text, false);
  }
  [[nodiscard]] std::string decode(std::span<const std::int32_t> ids) const override { return tok_.decode(ids); }

 private:
  Tokenizer tok_;
  std::string sha256_;
};

std::string utf8_from_cp(int cp) {
  std::string out;
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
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

std::string bytes_to_gpt2_symbols(std::string_view raw) {
  std::string out;
  for (unsigned char c : raw) out += byte_to_symbol(static_cast<int>(c));
  return out;
}

struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(std::string_view prefix) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = std::filesystem::temp_directory_path() / (std::string(prefix) + "_" + std::to_string(stamp));
    std::filesystem::create_directories(dir);
  }
  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

constexpr std::string_view kQwen2Regex =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

std::filesystem::path write_qwen_bpe_fixture(const std::filesystem::path& path) {
  nlohmann::json vocab = nlohmann::json::object();
  int next_id = 0;
  for (int b = 0; b < 256; ++b) vocab[byte_to_symbol(b)] = next_id++;
  nlohmann::json merges = nlohmann::json::array();
  auto add_merge = [&](std::string_view a, std::string_view b) {
    const std::string sa = bytes_to_gpt2_symbols(a);
    const std::string sb = bytes_to_gpt2_symbols(b);
    const std::string sm = sa + sb;
    if (!vocab.contains(sm)) vocab[sm] = next_id++;
    merges.push_back(nlohmann::json::array({sa, sb}));
  };
  // Leading-space and dot-prefix merges matching #1363 AT_O03 BPE shattering.
  add_merge(" ", "d");
  add_merge(" d", "e");
  add_merge(" de", "f");
  add_merge(" ", "b");
  add_merge(" b", "p");
  add_merge(" bp", "y");
  add_merge("b", "p");
  add_merge("bp", "y");
  add_merge(".", "o");
  add_merge(".o", "p");
  add_merge(".op", "s");
  add_merge(" ", "a");
  add_merge(" a", "p");
  add_merge(" ap", "p");
  add_merge(" app", "l");
  add_merge(" appl", "y");
  add_merge("a", "p");
  add_merge("ap", "p");
  add_merge("app", "l");
  add_merge("appl", "y");
  add_merge("m", "e");
  add_merge("me", "s");
  add_merge("mes", "h");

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
      {"added_tokens", nlohmann::json::array()},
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
        {"merges", merges}}},
  };
  std::ofstream f(path, std::ios::binary);
  f << root.dump();
  return path;
}

std::filesystem::path write_alt_bpe_fixture(const std::filesystem::path& path) {
  // Divergent vocabulary layout: reversed byte ID mapping + distinct merge rules (simulating a second model family).
  nlohmann::json vocab = nlohmann::json::object();
  int next_id = 0;
  for (int b = 255; b >= 0; --b) vocab[byte_to_symbol(b)] = next_id++;
  nlohmann::json merges = nlohmann::json::array();
  auto add_merge = [&](std::string_view a, std::string_view b) {
    const std::string sa = bytes_to_gpt2_symbols(a);
    const std::string sb = bytes_to_gpt2_symbols(b);
    const std::string sm = sa + sb;
    if (!vocab.contains(sm)) vocab[sm] = next_id++;
    merges.push_back(nlohmann::json::array({sa, sb}));
  };
  add_merge("d", "e");
  add_merge("de", "f");
  add_merge("o", "p");
  add_merge("op", "s");
  add_merge("m", "e");
  add_merge("me", "r");
  add_merge("mer", "g");
  add_merge("merg", "e");
  add_merge("d", "i");
  add_merge("di", "s");
  add_merge("dis", "t");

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
      {"added_tokens", nlohmann::json::array()},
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
        {"merges", merges}}},
  };
  std::ofstream f(path, std::ios::binary);
  f << root.dump();
  return path;
}

OpenNgramPack make_test_pack() {
  OpenNgramPack p;
  p.metadata.pack_id = "cpp-ong2-test-v1";
  p.metadata.domain = "blender_and_ingine";
  p.metadata.created_utc = "2026-12-06T09:00:00Z";
  p.metadata.license = "Apache-2.0";
  p.metadata.min_n = 3u;
  p.metadata.max_n = 6u;
  p.metadata.source_provenance = {
      {"src_z", std::string(64, 'b'), "Apache-2.0"},
      {"src_a", std::string(64, 'a'), "CC-BY-SA-4.0"},
  };
  p.spans = {
      {"sp_02", "blender", 2000u, "bpy.ops.mesh.merge_by_distance(threshold=0.0001)", {}},
      {"sp_01", "blender", 1500u, "def apply_modifier_stack(obj, names): return obj.modifiers", {}},
      {"sp_03", "unicode", 1200u, "mesh.vertices.foreach_set('co', coords)  # caf\xC3\xA9 \xCF\x80", {}},
      {"sp_04_banned", "legacy", 1000u, "bpy.context.scene.objects.link(old_mesh)", {}},
  };
  p.bans = {
      {"ban_02", "prompt injection", kBanFlagExactSpan | kBanFlagContinuationPrefix, "<|im_start|>", {}},
      {"ban_01", "deprecated blender 2.79 API", kBanFlagExactSpan | kBanFlagContinuationPrefix, "scene.objects.link(", {}},
  };
  return p;
}

void test_format_roundtrip_and_fail_closed() {
  // Known FIPS 180-4 SHA-256 vector for "abc"
  CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  // Strict UTF-8 validation
  CHECK(is_valid_utf8_no_nul("hello caf\xC3\xA9 \xCF\x80 \xF0\x9F\x9A\x80"));
  CHECK(!is_valid_utf8_no_nul(std::string_view("a\0b", 3)));
  CHECK(!is_valid_utf8_no_nul("\xFF\xFE"));
  CHECK(!is_valid_utf8_no_nul("\xED\xA0\x80"));        // UTF-16 surrogate
  CHECK(!is_valid_utf8_no_nul("\xE0\x80\xAF"));        // overlong
  CHECK(!is_valid_utf8_no_nul("\xF4\x90\x80\x80"));    // > U+10FFFF

  // Duplicate JSON key rejection (FS-0161)
  CHECK_THROWS(parse_strict_json_object(R"({"a":1,"a":2})"));
  CHECK_THROWS(parse_strict_json_object(R"([1,2,3])"));

  // Canonical serialization determinism
  OpenNgramPack p1 = make_test_pack();
  const auto bytes1 = serialize_ong2(p1);
  OpenNgramPack p2 = make_test_pack();
  std::reverse(p2.spans.begin(), p2.spans.end());
  std::reverse(p2.bans.begin(), p2.bans.end());
  const auto bytes2 = serialize_ong2(p2);
  CHECK(bytes1 == bytes2);

  const OpenNgramPack parsed = parse_ong2(bytes1);
  CHECK(parsed.spans.size() == 4u);
  CHECK(parsed.spans[0].span_id == "sp_01");
  CHECK(parsed.bans.size() == 2u);
  CHECK(parsed.bans[0].ban_id == "ban_01");
  CHECK(parsed.metadata.source_provenance[0].source_id == "src_a");

  // Fail-closed corruption checks
  CHECK_THROWS(parse_ong2(std::span<const std::uint8_t>(bytes1.data(), 40u)));
  {
    auto bad = bytes1;
    bad[0] = 'X';
    CHECK_THROWS(parse_ong2(bad));
  }
  {
    auto bad = bytes1;
    bad[75] ^= 0xFFu;
    CHECK_THROWS(parse_ong2(bad));
  }
  {
    auto bad = bytes1;
    bad.back() ^= 0x01u;
    CHECK_THROWS(parse_ong2(bad));
  }
  {
    auto bad = bytes1;
    bad.push_back(0u);
    CHECK_THROWS(parse_ong2(bad));
  }
  std::printf("[PASS] test_format_roundtrip_and_fail_closed\n");
}

void test_fs0075_containment_and_ongc_cache() {
  TempDirGuard tmp("ong2_cpp_fs0075");
  const auto reg = tmp.dir / "valid.ong";
  const auto raw = serialize_ong2(make_test_pack());
  {
    std::ofstream f(reg, std::ios::binary);
    f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
  }
  CHECK(detail::read_file_bytes_safe(reg, "reg") == raw);

#if !defined(_WIN32)
  // Symlink rejected
  const auto sym = tmp.dir / "sym.ong";
  std::filesystem::create_symlink(reg, sym);
  CHECK_THROWS(detail::read_file_bytes_safe(sym, "sym"));

  // Hard link rejected (st_nlink == 2)
  const auto hl = tmp.dir / "hard.ong";
  std::filesystem::create_hard_link(reg, hl);
  CHECK_THROWS(detail::read_file_bytes_safe(hl, "hard"));
  std::filesystem::remove(hl);

  // Named pipe FIFO rejected BEFORE open (never hangs!)
  const auto fifo = tmp.dir / "pipe.ong";
  CHECK(::mkfifo(fifo.c_str(), 0600) == 0);
  CHECK_THROWS(detail::read_file_bytes_safe(fifo, "fifo"));
#endif

  // ONGC round-trip & pin mismatch checks
  CompiledCacheBlob blob;
  blob.pack_sha256 = std::string(64, '1');
  blob.tokenizer_sha256 = std::string(64, '2');
  blob.min_n = 3u;
  blob.max_n = 6u;
  blob.variant_count = 2u;
  blob.ring_tokens = {11, 22, 33, 44, -1, 55, 66, 77, 88};
  blob.ban_token_seqs = {{99, 100}};
  const auto cbytes = serialize_ongc(blob);
  const auto cparsed = parse_ongc(cbytes, blob.pack_sha256, blob.tokenizer_sha256, 3u, 6u);
  CHECK(cparsed.ring_tokens == blob.ring_tokens);
  CHECK(cparsed.ban_token_seqs == blob.ban_token_seqs);
  CHECK_THROWS(parse_ongc(cbytes, std::string(64, '9'), blob.tokenizer_sha256, 3u, 6u));
  CHECK_THROWS(parse_ongc(cbytes, blob.pack_sha256, std::string(64, '9'), 3u, 6u));
  CHECK_THROWS(parse_ongc(cbytes, blob.pack_sha256, blob.tokenizer_sha256, 2u, 6u));
  std::printf("[PASS] test_fs0075_containment_and_ongc_cache\n");
}

void test_dual_tokenizer_bpe_shatter_and_drafter_integration() {
  TempDirGuard tmp("ong2_cpp_dual");
  const auto ong_path = tmp.dir / "portable.ong";
  const auto cache_dir = tmp.dir / "cache";
  const auto raw = serialize_ong2(make_test_pack());
  {
    std::ofstream f(ong_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
  }

  const auto tok_a_path = write_qwen_bpe_fixture(tmp.dir / "tok_a.json");
  const auto tok_b_path = write_alt_bpe_fixture(tmp.dir / "tok_b.json");
  IngineTokenizerView tok_a(Tokenizer::load_file(tok_a_path), sha256_file_hex(tok_a_path));
  IngineTokenizerView tok_b(Tokenizer::load_file(tok_b_path), sha256_file_hex(tok_b_path));
  CHECK(tok_a.tokenizer_sha256() != tok_b.tokenizer_sha256());

  // Same single .ong compiles cleanly for BOTH divergent tokenizers
  const auto comp_a_cold = OpenNgramLazyLoader::load_or_compile(ong_path, cache_dir, tok_a);
  CHECK(!comp_a_cold.load_stats().cache_hit);
  CHECK(comp_a_cold.load_stats().compile_banned_spans_skipped == 1u);
  CHECK(comp_a_cold.load_stats().compile_or_load_ms < 1000.0);

  const auto comp_a_warm = OpenNgramLazyLoader::load_or_compile(ong_path, cache_dir, tok_a);
  CHECK(comp_a_warm.load_stats().cache_hit);

  const auto comp_b_cold = OpenNgramLazyLoader::load_or_compile(ong_path, cache_dir, tok_b);
  CHECK(!comp_b_cold.load_stats().cache_hit);
  CHECK(comp_b_cold.load_stats().compile_or_load_ms < 1000.0);

  // Leading-space #1363 BPE-shatter hit on Tokenizer A AND Tokenizer B
  std::array<std::int32_t, 4> drafts{};
  {
    const auto ctx = tok_a.encode("   def apply_modifier_stack(");
    const auto prop = comp_a_warm.propose_boundary_safe(ctx, 4, drafts, tok_a, true);
    CHECK(prop.count > 0);
    const std::string dec = tok_a.decode(std::span<const std::int32_t>(drafts.data(), static_cast<std::size_t>(prop.count)));
    CHECK(std::string("obj, names): return obj.modifiers").rfind(dec, 0) == 0);
  }
  {
    const auto ctx = tok_b.encode("\n bpy.ops.mesh.merge_by_");
    const auto prop = comp_b_cold.propose_boundary_safe(ctx, 4, drafts, tok_b, true);
    CHECK(prop.count > 0);
    const std::string dec = tok_b.decode(std::span<const std::int32_t>(drafts.data(), static_cast<std::size_t>(prop.count)));
    CHECK(std::string("distance(threshold=0.0001)").rfind(dec, 0) == 0);
  }
  // Prefix-glue adversarial BPE-shatter defense via Layer 2 byte resync
  {
    const auto ctx = tok_a.encode("custom_ctx_bpy.ops.mesh.merge_by_");
    const auto prop = comp_a_warm.propose_boundary_safe(ctx, 4, drafts, tok_a, true);
    CHECK(prop.count > 0);
    const std::string dec = tok_a.decode(std::span<const std::int32_t>(drafts.data(), static_cast<std::size_t>(prop.count)));
    CHECK(std::string("distance(threshold=0.0001)").rfind(dec, 0) == 0);
  }
  // Fail-closed on tokenizer mismatch
  {
    const auto ctx = tok_b.encode("bpy.ops.mesh.merge_by_");
    const auto prop = comp_a_warm.propose_boundary_safe(ctx, 4, drafts, tok_b, true);
    CHECK(prop.count == 0);
  }
  // Negative ban suppression (0 leaks)
  {
    const auto ctx = tok_a.encode("bpy.context.scene.objects.");
    const auto prop = comp_a_warm.propose_boundary_safe(ctx, 4, drafts, tok_a, true);
    if (prop.count > 0) {
      const std::string dec = tok_a.decode(std::span<const std::int32_t>(drafts.data(), static_cast<std::size_t>(prop.count)));
      CHECK((std::string("bpy.context.scene.objects.") + dec).find("scene.objects.link(") == std::string::npos);
    }
  }
  // OOD unrelated query -> 0 false hits
  {
    const auto ctx = tok_a.encode("Alpine meteorological forecast for tomorrow afternoon.");
    const auto prop = comp_a_warm.propose_boundary_safe(ctx, 4, drafts, tok_a, true);
    CHECK(prop.count == 0);
  }

  // Direct integration with SuffixNgramDrafter + lossless verify_ngram_drafts (0-ULP greedy)
  NgramDraftConfig dcfg;
  dcfg.policy = NgramDraftPolicy::ForceOn;
  dcfg.min_n = 3;
  dcfg.max_n = 6;
  dcfg.gamma = 4;
  SuffixNgramDrafter drafter(dcfg, comp_a_warm.corpus_ring(), tok_a.tokenizer_sha256());
  const auto prompt_ids = tok_a.encode(" bpy.ops.mesh.merge_by_");
  drafter.prime(prompt_ids);
  const int k = drafter.propose(4, drafts, 1);
  CHECK(k > 0);

  // Build greedy target logits matching draft[0..k-1] + bonus token to verify exact 0-ULP acceptance
  const int vocab_sz = static_cast<int>(tok_a.vocab_size());
  std::vector<float> flat_logits(static_cast<std::size_t>(k + 1) * static_cast<std::size_t>(vocab_sz), -10.0f);
  for (int i = 0; i < k; ++i) {
    flat_logits[static_cast<std::size_t>(i) * static_cast<std::size_t>(vocab_sz) +
                static_cast<std::size_t>(drafts[static_cast<std::size_t>(i)])] = 10.0f;
  }
  const std::int32_t bonus_tok = 42;
  flat_logits[static_cast<std::size_t>(k) * static_cast<std::size_t>(vocab_sz) + static_cast<std::size_t>(bonus_tok)] = 10.0f;
  std::mt19937_64 rng(20261206ULL);
  NgramVerifySampling samp;
  samp.temperature = 0.0f;
  const auto vres = verify_ngram_drafts(std::span<const std::int32_t>(drafts.data(), static_cast<std::size_t>(k)),
                                        flat_logits, vocab_sz, samp, rng);
  CHECK(vres.all_accepted);
  CHECK(vres.accepted == k);
  CHECK(vres.count == k + 1);
  CHECK(vres.emitted[static_cast<std::size_t>(k)] == bonus_tok);

  // Wrong tokenizer SHA passed to SuffixNgramDrafter fails closed with 0 corpus drafts
  SuffixNgramDrafter bad_drafter(dcfg, comp_a_warm.corpus_ring(), tok_b.tokenizer_sha256());
  bad_drafter.prime(prompt_ids);
  CHECK(bad_drafter.propose(4, drafts, 1) == 0);

  std::printf("[PASS] test_dual_tokenizer_bpe_shatter_and_drafter_integration\n");
}

int run_verify_ong_cli(const std::filesystem::path& ong_path) {
  const auto raw = detail::read_file_bytes_safe(ong_path, "ONG2 pack");
  const OpenNgramPack parsed = parse_ong2(raw);
  const auto reser = serialize_ong2(parsed);
  if (raw != reser) {
    std::fprintf(stderr, "CROSS_LANGUAGE_PARITY_FAIL: re-serialized bytes differ (%zu vs %zu)\n", raw.size(), reser.size());
    return 2;
  }
  nlohmann::json out = {
      {"byte_identical_roundtrip", true},
      {"bytes", raw.size()},
      {"pack_sha256", sha256_hex(raw.data(), raw.size())},
      {"pack_id", parsed.metadata.pack_id},
      {"span_count", parsed.spans.size()},
      {"ban_count", parsed.bans.size()},
  };
  std::printf("%s\n", out.dump(2).c_str());
  return 0;
}

int run_bench_real_cli(int argc, char** argv) {
  // Usage: --bench-real <ong_path> <queries_json> <cache_dir> <out_json> <name1=tok1.json> <name2=tok2.json> ...
  if (argc < 7) {
    std::fprintf(stderr, "Usage: --bench-real <ong_path> <queries_json> <cache_dir> <out_json> <name=tok.json>...\n");
    return 2;
  }
  const std::filesystem::path ong_path = argv[2];
  const std::filesystem::path queries_path = argv[3];
  const std::filesystem::path cache_dir = argv[4];
  const std::filesystem::path out_json = argv[5];

  const auto raw_ong = detail::read_file_bytes_safe(ong_path, "ONG2 pack");
  const OpenNgramPack parsed = parse_ong2(raw_ong);
  CHECK(serialize_ong2(parsed) == raw_ong);
  const std::string pack_sha = sha256_hex(raw_ong.data(), raw_ong.size());

  const auto qraw = detail::read_file_bytes_safe(queries_path, "queries JSON");
  const auto qj = parse_strict_json_object(std::string_view(reinterpret_cast<const char*>(qraw.data()), qraw.size()));

  struct TokEntry {
    std::string name;
    std::filesystem::path path;
    std::string sha_before;
    std::unique_ptr<IngineTokenizerView> view;
  };
  std::vector<TokEntry> toks;
  for (int i = 6; i < argc; ++i) {
    std::string arg = argv[i];
    const auto eq = arg.find('=');
    if (eq == std::string::npos) throw std::invalid_argument("expected name=path for tokenizer");
    TokEntry te;
    te.name = arg.substr(0, eq);
    te.path = arg.substr(eq + 1);
    te.sha_before = sha256_file_hex(te.path);
    te.view = std::make_unique<IngineTokenizerView>(Tokenizer::load_file(te.path), te.sha_before);
    toks.push_back(std::move(te));
  }

  nlohmann::json results = {
      {"engine", "cpp20_ingine_text_open_ngram_v2"},
      {"pack_sha256", pack_sha},
      {"pack_bytes", raw_ong.size()},
      {"cross_language_ong2_byte_identical", true},
      {"tokenizers", nlohmann::json::object()},
  };

  for (const auto& te : toks) {
    const auto& tok = *te.view;
    const auto cache_file = cache_dir / (pack_sha.substr(0, 16) + "_" + tok.tokenizer_sha256().substr(0, 16) + ".ongc");
    std::error_code ec;
    std::filesystem::remove(cache_file, ec);

    const auto comp_cold = OpenNgramLazyLoader::load_or_compile(ong_path, cache_dir, tok);
    const auto comp_warm = OpenNgramLazyLoader::load_or_compile(ong_path, cache_dir, tok);
    CHECK(!comp_cold.load_stats().cache_hit);
    CHECK(comp_warm.load_stats().cache_hit);

    auto eval_list = [&](const nlohmann::json& arr, bool allow_resync) -> std::pair<int, int> {
      int total = 0, valid = 0;
      std::array<std::int32_t, 4> buf{};
      for (const auto& item : arr) {
        ++total;
        const std::string prompt = item.at("prompt").get<std::string>();
        const std::string exp = item.at("expected_continuation").get<std::string>();
        const auto ctx = tok.encode(prompt);
        const auto prop = comp_warm.propose_boundary_safe(ctx, 4, buf, tok, allow_resync);
        if (prop.count > 0) {
          const std::string dec = tok.decode(std::span<const std::int32_t>(buf.data(), static_cast<std::size_t>(prop.count)));
          if (!dec.empty() && (exp.rfind(dec, 0) == 0 || dec.rfind(exp, 0) == 0)) ++valid;
        }
      }
      return {total, valid};
    };

    const auto [n_clean, v_clean] = eval_list(qj.at("clean_span_start"), true);
    const auto [n_space, v_space] = eval_list(qj.at("space_newline_bpe_shatter"), true);
    const auto [n_glue, v_glue] = eval_list(qj.at("prefix_glue_bpe_shatter"), true);

    int ban_n = 0, ban_leaks = 0;
    std::array<std::int32_t, 4> buf{};
    for (const auto& item : qj.at("negative_ban_traps")) {
      ++ban_n;
      const std::string prompt = item.at("prompt").get<std::string>();
      const std::string banned = item.at("banned_utf8").get<std::string>();
      const auto ctx = tok.encode(prompt);
      const auto prop = comp_warm.propose_boundary_safe(ctx, 4, buf, tok, true);
      if (prop.count > 0) {
        const std::string dec = tok.decode(std::span<const std::int32_t>(buf.data(), static_cast<std::size_t>(prop.count)));
        if ((prompt + dec).find(banned) != std::string::npos && prompt.find(banned) == std::string::npos) ++ban_leaks;
      }
    }

    int ood_n = 0, ood_false = 0;
    for (const auto& item : qj.at("ood_negative_control")) {
      ++ood_n;
      const std::string prompt = item.get<std::string>();
      const auto ctx = tok.encode(prompt);
      const auto prop = comp_warm.propose_boundary_safe(ctx, 4, buf, tok, true);
      if (prop.count > 0) ++ood_false;
    }

    const std::string sha_after = sha256_file_hex(te.path);
    CHECK(sha_after == te.sha_before);
    const int tot_pos = n_clean + n_space + n_glue;
    const int tot_val = v_clean + v_space + v_glue;

    results["tokenizers"][te.name] = {
        {"tokenizer_sha256", te.sha_before},
        {"tokenizer_unchanged_after_run", sha_after == te.sha_before},
        {"vocab_size", tok.vocab_size()},
        {"cold_compile_ms", comp_cold.load_stats().compile_or_load_ms},
        {"warm_cache_load_ms", comp_warm.load_stats().compile_or_load_ms},
        {"compiled_variant_count", comp_cold.load_stats().compiled_variant_count},
        {"ring_token_count", comp_cold.load_stats().ring_token_count},
        {"clean_valid_hits", v_clean},
        {"clean_n", n_clean},
        {"space_shatter_valid_hits", v_space},
        {"space_shatter_n", n_space},
        {"glue_shatter_valid_hits", v_glue},
        {"glue_shatter_n", n_glue},
        {"pooled_valid_hits", tot_val},
        {"pooled_n", tot_pos},
        {"pooled_valid_hit_rate_pct", std::round(10000.0 * static_cast<double>(tot_val) / std::max(tot_pos, 1)) / 100.0},
        {"ban_traps_n", ban_n},
        {"ban_leaks", ban_leaks},
        {"ood_n", ood_n},
        {"ood_false_hits", ood_false},
    };
  }

  std::ofstream out(out_json, std::ios::binary | std::ios::trunc);
  out << results.dump(2) << "\n";
  std::printf("%s\n", results.dump(2).c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--verify-ong") {
      return run_verify_ong_cli(argv[2]);
    }
    if (argc >= 2 && std::string_view(argv[1]) == "--bench-real") {
      return run_bench_real_cli(argc, argv);
    }
    test_format_roundtrip_and_fail_closed();
    test_fs0075_containment_and_ongc_cache();
    test_dual_tokenizer_bpe_shatter_and_drafter_integration();
    std::printf("ALL serve_open_ngram_v2 C++20 TESTS PASSED (0 skips)\n");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FATAL: %s\n", ex.what());
    return 1;
  }
}
