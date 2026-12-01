#include "deepseek/deepseek_test.h"
#include "engine/fake_generator.h"
#include "ingine/elastic_kv_policy.h"
#include "ingine/model_backend.h"
#include "model/deepseek/backend.h"
#include "model/deepseek/elastic_parked_cache.h"
#include "serve/anthropic.h"
#include "serve/chat_server.h"
#include "serve/openai.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;
using ingine::engine::FakeGenerator;
using ingine::model::deepseek::test::Checker;
namespace ds = ingine::model::deepseek;
namespace im = ingine::model;

namespace {

struct TempDir {
  fs::path path;
  explicit TempDir(const std::string& tag) {
    path = fs::temp_directory_path() / ("ingine_ds_ultron_" + tag + "_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_i32(std::vector<uint8_t>& b, int32_t v) { write_u32(b, static_cast<uint32_t>(v)); }
void write_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_str(std::vector<uint8_t>& b, const std::string& s) {
  write_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}

struct SynthKv {
  std::string key;
  uint32_t type = 8;
  std::string s;
  int32_t i32 = 0;
  std::vector<int32_t> arr_i32;
};

struct SynthTensor {
  std::string name;
  std::vector<uint64_t> dims;
  ds::GgmlType type;
};

void write_synth_gguf(const fs::path& path,
                      const std::vector<SynthKv>& kvs,
                      const std::vector<SynthTensor>& tensors) {
  std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
  write_u32(buf, 3);
  write_u64(buf, tensors.size());
  write_u64(buf, kvs.size());
  for (const auto& kv : kvs) {
    write_str(buf, kv.key);
    write_u32(buf, kv.type);
    if (kv.type == 8) {
      write_str(buf, kv.s);
    } else if (kv.type == 5) {
      write_i32(buf, kv.i32);
    } else if (kv.type == 9) {
      write_u32(buf, 5);
      write_u64(buf, kv.arr_i32.size());
      for (int32_t v : kv.arr_i32) write_i32(buf, v);
    }
  }
  uint64_t rel_off = 0;
  for (const auto& t : tensors) {
    write_str(buf, t.name);
    write_u32(buf, static_cast<uint32_t>(t.dims.size()));
    for (uint64_t d : t.dims) write_u64(buf, d);
    write_u32(buf, static_cast<uint32_t>(t.type));
    write_u64(buf, rel_off);
    bool ok = false;
    const uint64_t sz = ds::compute_tensor_bytes(t.type, t.dims, &ok);
    rel_off += ((sz + 31ULL) & ~31ULL);
  }
  while (buf.size() % 32 != 0) buf.push_back(0);
  buf.resize(buf.size() + static_cast<size_t>(rel_off), 0);
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

void write_synthetic_deepseek_dir(const fs::path& dir) {
  std::vector<int> bs;
  for (int b = 33; b <= 126; ++b) bs.push_back(b);
  for (int b = 161; b <= 172; ++b) bs.push_back(b);
  for (int b = 174; b <= 255; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + n);
      ++n;
    }
  }
  auto cp_to_utf8 = [](int cp) -> std::string {
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      s.push_back(static_cast<char>(0xc0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
      s.push_back(static_cast<char>(0xe0 | (cp >> 12)));
      s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
    return s;
  };

  Json vocab = Json::object();
  vocab["<｜begin▁of▁sentence｜>"] = 0;
  vocab["<｜end▁of▁sentence｜>"] = 1;
  vocab["<｜▁pad▁｜>"] = 2;
  for (std::size_t i = 0; i < bs.size(); ++i) {
    vocab[cp_to_utf8(cs[i])] = static_cast<int>(3 + i);
  }
  const std::vector<std::pair<int, std::string>> ds_added = {
      {0, "<｜begin▁of▁sentence｜>"},
      {1, "<｜end▁of▁sentence｜>"},
      {2, "<｜▁pad▁｜>"},
      {600, "<｜System｜>"},
      {601, "<｜User｜>"},
      {602, "<｜Assistant｜>"},
      {603, "<think>"},
      {604, "</think>"},
      {605, "｜DSML｜"},
  };
  Json added = Json::array();
  for (const auto& [tid, content] : ds_added) {
    added.push_back(Json{{"id", tid},
                         {"content", content},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", tid >= 600},
                         {"special", tid < 3}});
  }
  Json root{
      {"version", "1.0"},
      {"normalizer", {{"type", "Sequence"}, {"normalizers", Json::array()}}},
      {"added_tokens", std::move(added)},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array({{{"type", "Split"},
                       {"pattern", {{"Regex", "\\p{N}{1,3}"}}},
                       {"behavior", "Isolated"},
                       {"invert", false}},
                      {{"type", "Split"},
                       {"pattern", {{"Regex", "[\xE4\xB8\x80-\xE9\xBE\xA5]+"}}},
                       {"behavior", "Isolated"},
                       {"invert", false}},
                      {{"type", "Split"},
                       {"pattern", {{"Regex", "[\\p{L}\\p{M}]+|\\s+"}}},
                       {"behavior", "Isolated"},
                       {"invert", false}},
                      {{"type", "ByteLevel"},
                       {"add_prefix_space", false},
                       {"trim_offsets", true},
                       {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token", nullptr},
        {"continuing_subword_prefix", nullptr},
        {"end_of_word_suffix", nullptr},
        {"fuse_unk", false},
        {"byte_fallback", false},
        {"ignore_merges", false},
        {"vocab", std::move(vocab)},
        {"merges", Json::array()}}},
  };
  fs::create_directories(dir);
  std::ofstream out(dir / "tokenizer.json");
  out << root.dump(2);
}

im::BackendStateIdentity make_verified_id(const std::string& ns) {
  im::BackendStateIdentity id;
  id.family = im::ModelFamily::DeepSeekV4;
  id.backend_name = "deepseek-v41-cuda";
  id.checkpoint.format = im::CheckpointFormat::Gguf;
  id.checkpoint.verification_level = im::VerificationLevel::PinnedVerified;
  id.checkpoint.schema_variant = "schema_b_gguf";
  id.checkpoint.model_id = "deepseek-v41-test";
  id.checkpoint.revision = "test-rev";
  id.checkpoint.shard_count = 1;
  id.checkpoint.shard_set_sha256.fill(0x5AU);
  id.checkpoint.weight_manifest_sha256.fill(0x3CU);
  id.checkpoint.weight_manifest_verified = true;
  id.checkpoint.shard_digests_verified = true;
  id.state_layout_id = "deepseek_csa_engram_v1";
  id.act_dtype = im::ActivationDtype::Bf16;
  id.numeric_abi = "fp32_accum_bf16_act";
  id.weight_precision = "Q8_0";
  id.kv_format = "f32";
  id.kv_cache_mode = "csa_window128_bf16";
  id.gear = "moe_tiered_v1";
  id.max_ctx = 8192;
  id.prefill_chunk = 256;
  id.cache_namespace = ns;
  id.rendering_fingerprint = "deepseek_v41_dsml_v1";
  id.family_state_fingerprint = "engram_v1";
  return id;
}

ds::DeepSeekParkedEntry make_entry(const im::BackendStateIdentity& id,
                                   std::vector<int32_t> toks,
                                   std::size_t payload_floats,
                                   bool is_root) {
  ds::DeepSeekParkedEntry e;
  e.identity = id;
  e.tokens = std::move(toks);
  e.token_mask.assign(e.tokens.size(), 1U);
  e.is_root_prefix = is_root;
  ds::DeepSeekLayerKvSnapshot lk;
  lk.win_len_seen = static_cast<int>(e.tokens.size());
  lk.window_kv.assign(payload_floats, 1.0f);
  e.layers.push_back(std::move(lk));
  e.bytes = e.compute_bytes();
  return e;
}

void test_q_tail_and_parked_cache_policy(Checker& ck) {
  // 1. q_tail=24 default & overrides matching Arm3 Elastic KV (#1580).
  ck.expect(ds::compute_deepseek_park_target(1000, 256, 0, nullptr) == 976,
            "default q_tail=24 parks at 1000-24=976");
  ck.expect(ds::compute_deepseek_park_target(1000, 256, 64, nullptr) == 936,
            "explicit --elastic-q-tail 64 parks at 1000-64=936");
  ck.expect(ds::compute_deepseek_park_target(1000, 256, 0, "16") == 984,
            "INGINE_ELASTIC_Q_TAIL=16 parks at 1000-16=984");
  ck.expect(ds::compute_deepseek_park_target(12, 256, 0, nullptr) == 11,
            "short prompt parks at prompt_len - 1");
  ck.expect(ds::compute_deepseek_park_target(1, 256, 0, nullptr) == 0,
            "1-token prompt has no park target");

  // 2. Multi-session DeepSeekParkedCache: isolation, unverified fail-closed, root preservation, LRU eviction.
  const auto id_a = make_verified_id("anthropic:tenantA");
  const auto id_b = make_verified_id("anthropic:tenantB");
  auto id_unverified = id_a;
  id_unverified.checkpoint.shard_digests_verified = false;
  id_unverified.checkpoint.verification_level = im::VerificationLevel::Unverified;

  auto e_root_a = make_entry(id_a, {0, 600, 10, 11}, 256, /*is_root=*/true);
  auto e_body_a = make_entry(id_a, {0, 600, 10, 11, 601, 20, 21, 22}, 256, /*is_root=*/false);
  auto e_body_b = make_entry(id_b, {0, 600, 10, 11, 601, 30, 31, 32}, 256, /*is_root=*/false);
  auto e_body_a2 = make_entry(id_a, {0, 600, 10, 11, 601, 40, 41, 42}, 256, /*is_root=*/false);
  auto e_unver = make_entry(id_unverified, {0, 600, 10, 11}, 256, /*is_root=*/false);

  // Budget fits exactly 2 entries (root + 1 body) -> inserting 3rd evicts non-root while pinning root.
  const std::size_t budget = e_root_a.bytes + e_body_a.bytes + 64;
  ds::DeepSeekParkedCache cache(budget);

  ck.expect(!cache.insert(e_unver), "unverified identity fails closed on insert");
  ck.expect(cache.insert(e_root_a), "insert root A");
  ck.expect(cache.insert(e_body_a), "insert body A");

  // Tenant A turn 2 matches longest prefix (8 tokens); tenant B with same tokens MUST miss.
  const std::vector<int32_t> query_a = {0, 600, 10, 11, 601, 20, 21, 22, 99};
  const std::vector<uint8_t> mask_a(query_a.size(), 1U);
  const auto* hit_a = cache.find_longest_prefix(id_a, query_a, mask_a, query_a.size() - 1);
  ck.expect(hit_a != nullptr && hit_a->tokens.size() == 8, "tenant A hits longest 8-token parked prefix");
  const auto* cross_b = cache.find_longest_prefix(id_b, query_a, mask_a, query_a.size() - 1);
  ck.expect(cross_b == nullptr, "tenant B strictly isolated from tenant A parked cache");

  // Insert tenant B body -> must evict non-root body A and retain pinned root A.
  ck.expect(cache.insert(e_body_b), "insert body B triggers LRU eviction of non-root body A");
  const auto st = cache.stats();
  ck.expect(st.host_evictions == 1, "exactly 1 host eviction recorded");
  ck.expect(st.host_used_bytes <= budget, "host_used_bytes respects budget");
  ck.expect(st.root_entries == 1, "pinned root entry preserved across non-root eviction");

  // Now tenant A still hits its 4-token root prefix even after body A was evicted!
  const auto* hit_root = cache.find_longest_prefix(id_a, query_a, mask_a, query_a.size() - 1);
  ck.expect(hit_root != nullptr && hit_root->tokens.size() == 4 && hit_root->is_root_prefix,
            "tenant A falls back to pinned 4-token root prefix after body eviction");

  // Insert body A2 -> evicts body B (non-root), keeps root A.
  ck.expect(cache.insert(e_body_a2), "insert body A2");
  ck.expect(cache.stats().host_evictions == 2, "second eviction recorded");
  ck.expect(cache.stats().d2h_park_bytes ==
                e_root_a.bytes + e_body_a.bytes + e_body_b.bytes + e_body_a2.bytes,
            "d2h_park_bytes tracks cumulative parked bytes");
}

void test_host_backend_multi_session_elastic_parked(Checker& ck) {
  TempDir td("host_parked");
  const fs::path gguf_path = td.path / "mini_ds.gguf";
  std::vector<int32_t> comp_43(43, 1);
  comp_43[0] = 0;
  comp_43[1] = 0;
  std::vector<int32_t> tok_map_128(128);
  for (size_t i = 0; i < tok_map_128.size(); ++i) tok_map_128[i] = static_cast<int32_t>(i % 16);

  const std::vector<SynthKv> kvs = {
      {"general.architecture", 8, "deepseek41", 0, {}},
      {"general.name", 8, "DeepSeek-V4.1-Flash-1017-UltronTest", 0, {}},
      {"deepseek41.attention.compress_ratios", 9, "", 0, comp_43},
      {"deepseek41.engram.layer_ids", 9, "", 0, {1, 14}},
      {"deepseek41.engram.multipliers", 9, "", 0, {1, 2, 3, 4, 5, 6, 7, 8}},
      {"deepseek41.engram.primes", 9, "", 0, std::vector<int32_t>(48, 17)},
      {"deepseek41.engram.offsets", 9, "", 0, std::vector<int32_t>(48, 0)},
      {"deepseek41.engram.token_map", 9, "", 0, tok_map_128},
  };
  const std::vector<SynthTensor> tensors = {
      {"blk.0.attn_kv.weight", {32, 8}, ds::GgmlType::Q8_0},
      {"blk.0.ffn_gate_exps.weight", {32, 4, 2}, ds::GgmlType::MXFP4},
      {"blk.1.engram_embd.weight", {32, 100}, ds::GgmlType::Q8_0},
      {"blk.14.engram_embd.weight", {32, 120}, ds::GgmlType::Q8_0},
  };
  write_synth_gguf(gguf_path, kvs, tensors);

  std::string sha, err;
  ck.expect(ds::sha256_file(gguf_path.string(), &sha, &err), "hash synth gguf: " + err);
  ds::ExpectedGgufPackPin pin;
  pin.pack_id = "synth_ultron";
  pin.expected_schema = ds::GgufSchemaKind::SchemaA_Engram;
  pin.expected_variant = ds::DeepSeekVariant::BaseV41Flash;
  pin.expected_tensor_count = tensors.size();
  pin.shards.push_back(ds::ExpectedShardPin{
      gguf_path.filename().string(), static_cast<uint64_t>(fs::file_size(gguf_path)), sha});
  ds::GgufPack pack;
  ck.expect(ds::load_verified_gguf_pack(gguf_path.string(), pin, &pack, &err),
            "load verified synth gguf pack: " + err);

  im::RuntimeOptions rt;
  rt.max_ctx = 1024;
  rt.prefill_chunk = 64;
  rt.prefix_cache = true;
  rt.park_host_mb = 4;

  {
    ingine::model::RuntimeOptions bad_park = rt;
    bad_park.park_mb = 512;
    bool threw = false;
    try {
      ds::validate_deepseek_runtime_options(pack.config, bad_park);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    ck.expect(threw, "DeepSeek rejects device park_mb > 0 while allowing park_host_mb > 0");
  }
  ds::DeepSeekHostBackend backend(std::move(pack), rt);
  ck.expect(backend.capabilities().supports_host_park,
            "DeepSeek capabilities advertises supports_host_park=true");
  ck.expect(backend.cache_stats().host_budget_bytes == (4ULL << 20), "host_budget_bytes == 4 MiB");

  // Commit session A on slot 0 and park it under tenantA namespace.
  auto* sess = dynamic_cast<ds::DeepSeekSession*>(backend.acquire_session(0));
  ck.expect(sess != nullptr, "acquire slot 0");
  sess->set_cache_namespace("anthropic:sessA");
  const std::vector<int32_t> tok_a = {0, 5, 10, 11, 12, 13, 20, 21};
  ck.expect(sess->commit_tokens(tok_a, {}, nullptr, &err), "commit session A tokens");
  backend.release_session(0);
  ck.expect(backend.park_session_prefix(0, "anthropic:sessA", false), "park session A");

  // Overwrite live slot 0 with session B under tenantB.
  sess = dynamic_cast<ds::DeepSeekSession*>(backend.acquire_session(0));
  sess->reset();
  sess->set_cache_namespace("anthropic:sessB");
  const std::vector<int32_t> tok_b = {0, 5, 99, 98, 97, 96, 88, 87};
  ck.expect(sess->commit_tokens(tok_b, {}, nullptr, &err), "commit session B tokens");
  backend.release_session(0);

  // Session A turn 2 arrives: live slot has session B, so backend MUST restore from ElasticParked host cache!
  const std::vector<int32_t> tok_a_turn2 = {0, 5, 10, 11, 12, 13, 20, 21, 22, 55};
  im::BackendRequest req_a2;
  req_a2.prompt.ids = tok_a_turn2;
  req_a2.prompt.cache_namespace = "anthropic:sessA";
  req_a2.use_prefix_cache = true;
  const auto res_a2 = backend.prepare_request_prefix(req_a2, 0);
  ck.expect(res_a2.hit && res_a2.reuse == im::Reuse::HostParked && res_a2.reused_tokens == tok_a.size(),
            "session A turn 2 restores from HostParked after session B overwrote live slot");

  // bypass_prefix_cache=true MUST miss even with matching namespace + tokens.
  im::BackendRequest req_bypass = req_a2;
  req_bypass.prompt.bypass_prefix_cache = true;
  const auto res_bypass = backend.prepare_request_prefix(req_bypass, 0);
  ck.expect(!res_bypass.hit && res_bypass.reuse == im::Reuse::None,
            "bypass_prefix_cache=true fails closed to miss");

  // Distinct tenant namespace with Session A's tokens MUST miss.
  im::BackendRequest req_cross = req_a2;
  req_cross.prompt.cache_namespace = "anthropic:sessC";
  const auto res_cross = backend.prepare_request_prefix(req_cross, 0);
  ck.expect(!res_cross.hit && res_cross.reuse == im::Reuse::None,
            "cross-tenant lookup fails closed to miss");

  const auto cs = backend.cache_stats();
  ck.expect(cs.host_entries == 1 && cs.d2h_park_bytes > 0 && cs.h2d_restore_bytes > 0,
            "cache_stats tracks parked entries and H2D restores");
}

void test_deepseek_v1_messages_dsml_ignore_eos_and_c32(Checker& ck) {
  TempDir td("serve_ultron");
  write_synthetic_deepseek_dir(td.path);

  const ingine::text::ChatFormat fmt = ingine::text::ChatFormat::load(td.path);
  ck.expect(fmt.kind() == ingine::text::ChatFormatKind::DeepSeekV4, "detected ChatFormatKind::DeepSeekV4");
  ck.expect(fmt.content_thinking_id() == 603, "content_thinking_id == <think> (603)");
  ck.expect(fmt.stop_ids() == std::vector<int32_t>{1}, "stop_ids == {1}");

  // 1. render_system_prefix & root_prefix_tokens land cleanly before <｜User｜> (601).
  {
    const auto warm = fmt.render_system_prefix("You are Ultron local Sky.", ingine::text::ChatOptions{});
    ck.expect(!warm.ids.empty() && warm.ids.front() == 0, "warm prefix begins with BOS");
    ck.expect(warm.root_prefix_tokens == static_cast<int>(warm.ids.size()), "warm root_prefix_tokens matches len");
    ck.expect(std::find(warm.ids.begin(), warm.ids.end(), 601) == warm.ids.end(),
              "warm prefix stops strictly before <｜User｜>");
  }

  // 2. /v1/messages inline system role + thinking disabled bans <think>.
  {
    const Json ant_body = {
        {"model", "DeepSeek-V4.1-Flash-fake"},
        {"max_tokens", 64},
        {"system", "Top system."},
        {"thinking", {{"type", "disabled"}}},
        {"messages", Json::array({
            {{"role", "system"}, {"content", "Inline Claude Code system."}},
            {{"role", "user"}, {"content", "Ping"}},
        })},
    };
    const auto req = ingine::serve::parse_anthropic_request(ant_body, fmt, 8192);
    ck.expect(req.root_prefix_tokens > 0, "/v1/messages DeepSeek prompt computes root_prefix_tokens > 0");
    ck.expect(req.prompt_ids[static_cast<std::size_t>(req.root_prefix_tokens)] == 601,
              "root_prefix_tokens lands exactly on <｜User｜>");
    ck.expect(std::find(req.sampling.banned_tokens.begin(), req.sampling.banned_tokens.end(), 603) !=
                  req.sampling.banned_tokens.end(),
              "thinking disabled bans <think> (603)");
    const std::string decoded = fmt.decode(req.prompt_ids);
    ck.expect(decoded.find("Top system.") != std::string::npos &&
                  decoded.find("Inline Claude Code system.") != std::string::npos,
              "inline system role folded cleanly into DeepSeek system prompt");
  }

  // 3. /v1/chat/completions ignore_eos=true + reasoning.enabled=false.
  {
    const Json oa_body = {
        {"model", "DeepSeek-V4.1-Flash-fake"},
        {"max_tokens", 32},
        {"ignore_eos", true},
        {"reasoning", {{"enabled", false}}},
        {"messages", Json::array({{{"role", "user"}, {"content", "Hello"}}})},
    };
    const auto req = ingine::serve::parse_request(oa_body, fmt, 8192);
    ck.expect(std::find(req.sampling.banned_tokens.begin(), req.sampling.banned_tokens.end(), 1) !=
                  req.sampling.banned_tokens.end(),
              "ignore_eos=true bans DeepSeek EOS token (1)");
    ck.expect(std::find(req.sampling.banned_tokens.begin(), req.sampling.banned_tokens.end(), 603) !=
                  req.sampling.banned_tokens.end(),
              "reasoning.enabled=false bans <think> (603)");
  }

  // 4. StreamParser DSML tool calling (with text + zero-text after </think>) & Anthropic tool_use formatting.
  {
    const std::string raw =
        "Plan step.</think>\n\nChecking now.\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"read_file\">\n"
        "<｜DSML｜ parameter name=\"path\" string=\"true\">a.cpp</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls><｜end▁of▁sentence｜>";
    const auto ids = fmt.tokenizer().encode(raw, true);
    const auto comp = fmt.parse(ids, std::array<int32_t, 1>{603}, {}, []() { return std::string("call_ds_1"); });
    ck.expect(comp.reasoning_content == "Plan step.", "parsed reasoning_content");
    ck.expect(comp.content == "Checking now.", "parsed pre-DSML content");
    ck.expect(comp.tool_calls.size() == 1, "parsed 1 DSML tool call");
    if (comp.tool_calls.size() == 1) {
      ck.expect(comp.tool_calls[0].name == "read_file", "tool name == read_file");
      const Json args = Json::parse(comp.tool_calls[0].arguments);
      ck.expect(args["path"] == "a.cpp", "tool args path == a.cpp");
    }
    ck.expect(comp.finish_reason == "tool_calls", "finish_reason == tool_calls");

    const Json ant_resp =
        ingine::serve::anthropic_message_response("msg_1", "DeepSeek-V4.1-Flash-fake", comp, 10, 20, 5);
    ck.expect(ant_resp["stop_reason"] == "tool_use", "Anthropic stop_reason == tool_use");
    ck.expect(ant_resp["content"].size() == 3 &&
                  ant_resp["content"][0]["type"] == "thinking" &&
                  ant_resp["content"][1]["type"] == "text" &&
                  ant_resp["content"][2]["type"] == "tool_use" &&
                  ant_resp["content"][2]["name"] == "read_file" &&
                  ant_resp["content"][2]["input"]["path"] == "a.cpp",
              "Anthropic response contains thinking + text + tool_use blocks");
  }
  {
    // Zero-text directly from </think>\n\n<｜DSML｜ calls>...
    const std::string raw =
        "Direct tool.</think>\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"bash\">\n"
        "<｜DSML｜ parameter name=\"cmd\" string=\"true\">ls</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls><｜end▁of▁sentence｜>";
    const auto ids = fmt.tokenizer().encode(raw, true);
    const auto comp = fmt.parse(ids, std::array<int32_t, 1>{603}, {}, []() { return std::string("call_ds_2"); });
    ck.expect(comp.reasoning_content == "Direct tool.", "zero-text DSML reasoning");
    ck.expect(comp.content.empty(), "zero-text DSML has empty content");
    ck.expect(comp.tool_calls.size() == 1 && comp.tool_calls[0].name == "bash", "zero-text DSML parsed bash tool");
  }

  // 5. Live ChatServer /v1/messages scoped prefix cache + DSML tool_use + c=32 concurrency.
  FakeGenerator gen(
      fmt.tokenizer(), "DeepSeek-V4.1-Flash-fake", 8192,
      [](std::span<const int32_t>) {
        return FakeGenerator::Output(
            "Reason.</think>\n\n"
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"lookup\">\n"
            "<｜DSML｜ parameter name=\"k\" string=\"true\">v</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls><｜end▁of▁sentence｜>");
      },
      /*delay=*/0.0, /*loop_passes=*/1, im::KvCacheMode::PerPass, /*allow_last_full=*/false);
  gen.set_model_family("deepseek_v4");
  gen.set_supports_images(false);
  gen.set_supports_logit_masker(false);

  ingine::serve::ServerOptions sopts;
  sopts.max_queue = 64;
  ingine::serve::ChatServer server(gen, fmt, sopts);
  ck.expect(server.bind("127.0.0.1", 0), "bind ChatServer");
  server.start();
  const int port = server.port();

  auto post_messages = [&](const std::string& api_key, const std::string& user_text) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(30, 0);
    httplib::Headers hdrs = {{"x-api-key", api_key}, {"anthropic-version", "2023-06-01"}};
    const Json body = {
        {"model", "DeepSeek-V4.1-Flash-fake"},
        {"max_tokens", 128},
        {"system", "Shared Sky system prompt."},
        {"messages", Json::array({{{"role", "user"}, {"content", user_text}}})},
    };
    return cli.Post("/v1/messages", hdrs, body.dump(), "application/json");
  };

  // OpenAI/Anthropic callers declaring tools without a leading system message must still get DSML tool schemas.
  {
    const Json user_only = Json::array({{{"role", "user"}, {"content", "Check inventory."}}});
    const Json tools = Json::array({{
        {"type", "function"},
        {"function", {{"name", "lookup_inventory"}, {"description", "Look up SKU"}, {"parameters", {{"type", "object"}}}}},
    }});
    const auto rendered = fmt.render(user_only, tools, {});
    ck.expect(rendered.text.find("## Tools") != std::string::npos &&
                  rendered.text.find("lookup_inventory") != std::string::npos,
              "DeepSeekV4 ChatFormat::render emits DSML tool schemas even when no system message precedes user");
  }

  const auto r1 = post_messages("sk-tenant-alpha", "Turn 1");
  const auto r2 = post_messages("sk-tenant-beta", "Turn 1");
  const auto r3 = post_messages("sk-tenant-alpha", "Turn 2");
  ck.expect(r1 && r1->status == 200 && r2 && r2->status == 200 && r3 && r3->status == 200,
            "/v1/messages returns HTTP 200 for DeepSeek-V4.1");
  if (r1 && r1->status == 200) {
    const Json j1 = Json::parse(r1->body);
    ck.expect(j1["stop_reason"] == "tool_use", "live /v1/messages emits stop_reason=tool_use");
  }
  const auto calls_before = gen.calls();
  ck.expect(calls_before.size() == 3, "3 sequential calls recorded");
  if (calls_before.size() == 3) {
    ck.expect(!calls_before[0].cache_namespace.empty() &&
                  calls_before[0].cache_namespace.rfind("anthropic:", 0) == 0,
              "tenant alpha gets scoped anthropic:<sha256> cache_namespace");
    ck.expect(calls_before[0].cache_namespace != calls_before[1].cache_namespace,
              "distinct API keys get distinct cache namespaces");
    ck.expect(calls_before[0].cache_namespace == calls_before[2].cache_namespace,
              "same API key reuses identical cache namespace across turns");
    ck.expect(calls_before[0].root_prefix_tokens > 0, "live /v1/messages forwards root_prefix_tokens > 0");
  }

  // Concurrency c=32 burst on /v1/messages with max_queue=64: all 32 must succeed with HTTP 200.
  std::atomic<int> ok_count{0};
  std::vector<std::thread> workers;
  workers.reserve(32);
  for (int i = 0; i < 32; ++i) {
    workers.emplace_back([&, i]() {
      const auto res = post_messages("sk-burst-" + std::to_string(i % 4), "Burst " + std::to_string(i));
      if (res && res->status == 200) {
        const Json j = Json::parse(res->body);
        if (j["stop_reason"] == "tool_use") ok_count.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& w : workers) w.join();
  ck.expect(ok_count.load() == 32, "c=32 concurrent /v1/messages requests all returned 200 + tool_use");

  server.stop();
}

}  // namespace

int main() {
  Checker ck;
  test_q_tail_and_parked_cache_policy(ck);
  test_host_backend_multi_session_elastic_parked(ck);
  test_deepseek_v1_messages_dsml_ignore_eos_and_c32(ck);
  return ck.finish("deepseek_ultron_harness_test");
}
