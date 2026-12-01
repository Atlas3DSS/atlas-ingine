#include "common/home_path.h"
#include "deepseek/deepseek_test.h"
#include "model/deepseek/gguf_reader.h"

#include <unistd.h>

#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;
using namespace ingine::model::deepseek;
using ingine::model::deepseek::test::Checker;

namespace {

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_i32(std::vector<uint8_t>& b, int32_t v) { write_u32(b, static_cast<uint32_t>(v)); }
void write_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_f32(std::vector<uint8_t>& b, float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  write_u32(b, bits);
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
  float f32 = 0.0f;
  bool bl = false;
  std::vector<int32_t> arr_i32;
};

struct SynthTensor {
  std::string name;
  std::vector<uint64_t> dims;
  GgmlType type;
};

void write_synth_gguf(const fs::path& path,
                      const std::vector<SynthKv>& kvs,
                      const std::vector<SynthTensor>& tensors) {
  std::vector<uint8_t> buf;
  // GGUF v3 header.
  buf.push_back('G'); buf.push_back('G'); buf.push_back('U'); buf.push_back('F');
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
    } else if (kv.type == 6) {
      write_f32(buf, kv.f32);
    } else if (kv.type == 7) {
      buf.push_back(kv.bl ? 1 : 0);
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
    uint64_t sz = compute_tensor_bytes(t.type, t.dims, &ok);
    rel_off += ((sz + 31ULL) & ~31ULL);
  }
  while (buf.size() % 32 != 0) buf.push_back(0);
  buf.resize(buf.size() + static_cast<size_t>(rel_off), 0);

  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

}  // namespace

int main() {
  Checker ck;

  // 1. SHA-256 test vectors.
  ck.expect(sha256_bytes("", 0) ==
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "sha256 empty vector");
  ck.expect(sha256_bytes("abc", 3) ==
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "sha256 'abc' vector");

  // 2. GGML traits spot checks: 5120 * 2304 * 384 / 32 * 17 == 2,406,481,920 bytes.
  bool ok = false;
  ck.expect(compute_tensor_bytes(GgmlType::MXFP4, {5120, 2304, 384}, &ok) == 2406481920ULL && ok,
            "MXFP4 blk.ffn_gate_exps bytes exact");
  ck.expect(compute_tensor_bytes(GgmlType::Q8_0, {256, 384006168}, &ok) == 104449677696ULL && ok,
            "Q8_0 blk.1.engram_embd bytes exact");
  ck.expect(compute_tensor_bytes(GgmlType::IQ4_NL, {256, 768022850}, &ok) == 110595290400ULL && ok,
            "IQ4_NL per_layer_token_embd bytes exact");
  ck.expect(ggml_type_traits(GgmlType::IQ2_S)->type_size == 82, "IQ2_S block bytes == 82");

  // 3. Synthetic 2-shard Schema A and Schema B GGUF packs in /tmp.
  fs::path tmp = fs::temp_directory_path() / ("ds_gguf_test_" + std::to_string(getpid()));
  fs::create_directories(tmp / "schema_a");
  fs::create_directories(tmp / "schema_b");

  std::vector<int32_t> comp_43(43, 1);
  comp_43[0] = 0; comp_43[1] = 0;

  write_synth_gguf(
      tmp / "schema_a" / "syn-00001-of-00002.gguf",
      {
          {"general.architecture", 8, "deepseek41", 0, 0, false, {}},
          {"split.no", 5, "", 0, 0, false, {}},
          {"split.count", 5, "", 2, 0, false, {}},
          {"split.tensors.count", 5, "", 4, 0, false, {}},
          {"deepseek41.attention.compress_ratios", 9, "", 0, 0, false, comp_43},
          {"deepseek41.engram.layer_ids", 9, "", 0, 0, false, {1, 14}},
          {"deepseek41.engram.multipliers", 9, "", 0, 0, false, {1, 2, 3, 4, 5, 6, 7, 8}},
          {"deepseek41.engram.primes", 9, "", 0, 0, false, std::vector<int32_t>(48, 17)},
          {"deepseek41.engram.offsets", 9, "", 0, 0, false, std::vector<int32_t>(48, 0)},
          {"deepseek41.engram.token_map", 9, "", 0, 0, false, {0, 1, 2, 3}},
      },
      {
          {"blk.0.attn_kv.weight", {32, 8}, GgmlType::Q8_0},
          {"blk.0.ffn_gate_exps.weight", {32, 4, 2}, GgmlType::MXFP4},
      });
  write_synth_gguf(
      tmp / "schema_a" / "syn-00002-of-00002.gguf",
      {
          {"split.no", 5, "", 1, 0, false, {}},
          {"split.count", 5, "", 2, 0, false, {}},
          {"split.tensors.count", 5, "", 4, 0, false, {}},
      },
      {
          {"blk.1.engram_embd.weight", {32, 100}, GgmlType::Q8_0},
          {"blk.14.engram_embd.weight", {32, 120}, GgmlType::Q8_0},
      });

  GgufPack pack_a;
  std::string err;
  ck.expect(load_gguf_pack((tmp / "schema_a" / "syn-00001-of-00002.gguf").string(), &pack_a, &err),
            "load synthetic Schema A pack: " + err);
  ck.expect(pack_a.config.schema_kind == GgufSchemaKind::SchemaA_Engram, "Schema A detected");
  ck.expect(pack_a.tensors.size() == 4, "Schema A 4 tensors");
  ck.expect(pack_a.config.engram_num_embeddings == std::vector<uint64_t>({100, 120}),
            "Schema A engram_num_embeddings from headers");
  auto rep_a = estimate_residency(pack_a);
  ck.expect(rep_a.engram_table.bytes == (34 * 100 + 34 * 120), "Schema A engram_table exact bytes");
  ck.expect(rep_a.routed_experts.bytes == (17 * 8), "Schema A routed_experts MXFP4 bytes");

  // Schema B synthetic test.
  write_synth_gguf(
      tmp / "schema_b" / "mix-00001-of-00002.gguf",
      {
          {"general.architecture", 8, "deepseek41", 0, 0, false, {}},
          {"general.name", 8, "DeepSeek-V4.1-Flash-1017-abliterated", 0, 0, false, {}},
          {"split.no", 5, "", 0, 0, false, {}},
          {"split.count", 5, "", 2, 0, false, {}},
          {"split.tensors.count", 5, "", 3, 0, false, {}},
          {"deepseek41.attention.compress_ratios", 9, "", 0, 0, false, comp_43},
          {"deepseek41.ple.layers", 9, "", 0, 0, false, {1, 14}},
          {"deepseek41.ple.ngram_size", 5, "", 4, 0, false, {}},
          {"deepseek41.ple.heads_per_ngram", 5, "", 8, 0, false, {}},
          {"deepseek41.ple.layer_multipliers", 9, "", 0, 0, false, {1, 2, 3, 4, 5, 6, 7, 8}},
          {"deepseek41.ple.head_vocab_sizes", 9, "", 0, 0, false, std::vector<int32_t>(48, 19)},
          {"deepseek41.ple.head_offsets", 9, "", 0, 0, false, std::vector<int32_t>(48, 0)},
          {"deepseek41.engram.token_map", 9, "", 0, 0, false, {0, 1, 2, 3}},
      },
      {{"blk.0.ffn_gate_exps.weight", {256, 2, 2}, GgmlType::IQ2_S}});
  write_synth_gguf(
      tmp / "schema_b" / "mix-00002-of-00002.gguf",
      {
          {"split.no", 5, "", 1, 0, false, {}},
          {"split.count", 5, "", 2, 0, false, {}},
          {"split.tensors.count", 5, "", 3, 0, false, {}},
      },
      {
          {"per_layer_token_embd.weight", {32, 50}, GgmlType::IQ4_NL},
          {"blk.1.engram_gate.weight", {32, 4}, GgmlType::F32},
      });

  GgufPack pack_b;
  ck.expect(load_gguf_pack((tmp / "schema_b").string(), &pack_b, &err),
            "load synthetic Schema B pack: " + err);
  ck.expect(pack_b.config.schema_kind == GgufSchemaKind::SchemaB_Ple, "Schema B detected");
  ck.expect(pack_b.config.abliterated, "abliterated detected from general.name");

  // 3b. Inspect-only vs verified pack checks + swapped-shard / 1-byte flip negative coverage.
  ck.expect(!pack_a.is_verified_for_reuse(),
            "inspect-only load_gguf_pack() is NOT verified for cache reuse");
  ck.expect(pack_a.weight_manifest_sha256.size() == 64 && pack_a.shard_set_sha256.empty(),
            "inspect-only pack computes weight_manifest_sha256 but leaves shard_set_sha256 empty");

  const fs::path s1_path = tmp / "schema_a" / "syn-00001-of-00002.gguf";
  const fs::path s2_path = tmp / "schema_a" / "syn-00002-of-00002.gguf";
  std::string s1_sha, s2_sha;
  ck.expect(sha256_file(s1_path.string(), &s1_sha, &err), "hash syn shard 1: " + err);
  ck.expect(sha256_file(s2_path.string(), &s2_sha, &err), "hash syn shard 2: " + err);

  ExpectedGgufPackPin pin_a;
  pin_a.pack_id = "synthetic-q8-a";
  pin_a.expected_schema = GgufSchemaKind::SchemaA_Engram;
  pin_a.expected_variant = DeepSeekVariant::BaseV41Flash;
  pin_a.expected_tensor_count = 4;
  pin_a.shards = {
      {"syn-00001-of-00002.gguf", fs::file_size(s1_path), s1_sha},
      {"syn-00002-of-00002.gguf", fs::file_size(s2_path), s2_sha},
  };

  GgufPack verified_a;
  ck.expect(load_verified_gguf_pack(s1_path.string(), pin_a, &verified_a, &err),
            "load_verified_gguf_pack accepts exact matching shards: " + err);
  ck.expect(verified_a.is_verified_for_reuse(),
            "verified pack marks is_verified_for_reuse() == true");
  ck.expect(verified_a.shard_set_sha256.size() == 64,
            "verified pack computes 64-hex shard_set_sha256");

  // Save valid shard 2 bytes, then swap shard 2 with an IQ2_XXS shard under the exact filename
  // preserving 2 shards and 4 total tensors (reproducing the Q8/IQ2 swap bypass test).
  std::vector<uint8_t> s2_backup(fs::file_size(s2_path));
  {
    std::ifstream in(s2_path, std::ios::binary);
    in.read(reinterpret_cast<char*>(s2_backup.data()), static_cast<std::streamsize>(s2_backup.size()));
  }
  write_synth_gguf(
      s2_path,
      {
          {"split.no", 5, "", 1, 0, false, {}},
          {"split.count", 5, "", 2, 0, false, {}},
          {"split.tensors.count", 5, "", 4, 0, false, {}},
      },
      {
          {"blk.1.engram_embd.weight", {256, 2}, GgmlType::IQ2_XXS},
          {"blk.14.engram_embd.weight", {256, 2}, GgmlType::IQ2_XXS},
      });

  GgufPack swapped_inspect;
  ck.expect(load_gguf_pack(s1_path.string(), &swapped_inspect, &err) &&
                !swapped_inspect.is_verified_for_reuse(),
            "header-only inspect still parses swapped-shard layout without marking verified");

  GgufPack sentinel;
  sentinel.chat_template = "sentinel_untouched";
  ck.expect(!load_verified_gguf_pack(s1_path.string(), pin_a, &sentinel, &err),
            "verified loader REJECTS swapped IQ2 shard under Q8 expected pin");
  ck.expect(sentinel.chat_template == "sentinel_untouched" && !sentinel.is_verified_for_reuse(),
            "failed verified load preserves caller sentinel untouched");

  // Restore valid shard 2, flip 1 payload byte at identical size -> must reject on SHA-256 mismatch.
  {
    std::ofstream out(s2_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(s2_backup.data()), static_cast<std::streamsize>(s2_backup.size()));
  }
  {
    std::fstream mut(s2_path, std::ios::in | std::ios::out | std::ios::binary);
    mut.seekg(-1, std::ios::end);
    char last_b = 0;
    mut.get(last_b);
    last_b ^= 0x01;
    mut.seekp(-1, std::ios::end);
    mut.put(last_b);
  }
  ck.expect(!load_verified_gguf_pack(s1_path.string(), pin_a, &sentinel, &err),
            "verified loader REJECTS same-size 1-byte payload flip");

  // Restore valid shard 2 and check negative pin metadata/format cases.
  {
    std::ofstream out(s2_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(s2_backup.data()), static_cast<std::streamsize>(s2_backup.size()));
  }
  {
    ExpectedGgufPackPin bad_pin = pin_a;
    bad_pin.expected_schema = GgufSchemaKind::SchemaB_Ple;
    ck.expect(!load_verified_gguf_pack(s1_path.string(), bad_pin, &sentinel, &err),
              "verified loader rejects schema mismatch");

    bad_pin = pin_a;
    bad_pin.expected_tensor_count = 99;
    ck.expect(!load_verified_gguf_pack(s1_path.string(), bad_pin, &sentinel, &err),
              "verified loader rejects tensor count mismatch");

    bad_pin = pin_a;
    bad_pin.shards[1].sha256 = std::string(64, '0');
    ck.expect(!load_verified_gguf_pack(s1_path.string(), bad_pin, &sentinel, &err),
              "verified loader rejects all-zero SHA-256 pin");
  }

  // 3c. Regression coverage for att-7ef4a58f:
  // (1) Ordinary checkpoint update in place must cause verify_gguf_pack() to REJECT stale
  //     inspection/verified metadata rather than marking it reusable with the new shard_set_sha256,
  //     while fresh load_verified_gguf_pack() accepts rev-2 with the updated tensor manifest/names.
  // (2) Public typed verifier and JSON pin loader reject unknown arch, missing/unsupported base
  //     schema, and nonpositive or wrong-typed counts without throwing exceptions.
  {
    fs::create_directories(tmp / "update_test");
    const fs::path upd_s1 = tmp / "update_test" / "upd-00001-of-00002.gguf";
    const fs::path upd_s2 = tmp / "update_test" / "upd-00002-of-00002.gguf";

    write_synth_gguf(
        upd_s1,
        {
            {"general.architecture", 8, "deepseek41", 0, 0, false, {}},
            {"split.no", 5, "", 0, 0, false, {}},
            {"split.count", 5, "", 2, 0, false, {}},
            {"split.tensors.count", 5, "", 4, 0, false, {}},
            {"deepseek41.attention.compress_ratios", 9, "", 0, 0, false, comp_43},
            {"deepseek41.engram.layer_ids", 9, "", 0, 0, false, {1, 14}},
            {"deepseek41.engram.multipliers", 9, "", 0, 0, false, {1, 2, 3, 4, 5, 6, 7, 8}},
            {"deepseek41.engram.primes", 9, "", 0, 0, false, std::vector<int32_t>(48, 17)},
            {"deepseek41.engram.offsets", 9, "", 0, 0, false, std::vector<int32_t>(48, 0)},
            {"deepseek41.engram.token_map", 9, "", 0, 0, false, {0, 1, 2, 3}},
        },
        {
            {"blk.0.attn_kv.weight", {32, 8}, GgmlType::Q8_0},
            {"blk.0.ffn_gate_exps.weight", {32, 4, 2}, GgmlType::MXFP4},
        });
    write_synth_gguf(
        upd_s2,
        {
            {"split.no", 5, "", 1, 0, false, {}},
            {"split.count", 5, "", 2, 0, false, {}},
            {"split.tensors.count", 5, "", 4, 0, false, {}},
        },
        {
            {"blk.1.engram_embd.weight", {32, 100}, GgmlType::Q8_0},
            {"blk.14.engram_embd.weight", {32, 120}, GgmlType::Q8_0},
        });

    std::string u1_sha, u2_sha;
    ck.expect(sha256_file(upd_s1.string(), &u1_sha, &err), "hash rev1 shard 1: " + err);
    ck.expect(sha256_file(upd_s2.string(), &u2_sha, &err), "hash rev1 shard 2: " + err);

    ExpectedGgufPackPin pin_rev1;
    pin_rev1.pack_id = "update-test-rev1";
    pin_rev1.expected_schema = GgufSchemaKind::SchemaA_Engram;
    pin_rev1.expected_variant = DeepSeekVariant::BaseV41Flash;
    pin_rev1.expected_tensor_count = 4;
    pin_rev1.shards = {
        {"upd-00001-of-00002.gguf", fs::file_size(upd_s1), u1_sha},
        {"upd-00002-of-00002.gguf", fs::file_size(upd_s2), u2_sha},
    };

    GgufPack rev1_inspect;
    ck.expect(load_gguf_pack(upd_s1.string(), &rev1_inspect, &err) &&
                  !rev1_inspect.is_verified_for_reuse(),
              "inspect rev1 succeeds without marking reusable: " + err);

    GgufPack verified_rev1;
    ck.expect(load_verified_gguf_pack(upd_s1.string(), pin_rev1, &verified_rev1, &err) &&
                  verified_rev1.is_verified_for_reuse(),
              "fresh verified load of rev1 succeeds: " + err);

    // Positive check: unchanged inspect pack verifies cleanly via verify_gguf_pack().
    GgufPack rev1_reverify = rev1_inspect;
    ck.expect(verify_gguf_pack(&rev1_reverify, pin_rev1, &err) &&
                  rev1_reverify.is_verified_for_reuse() &&
                  rev1_reverify.shard_set_sha256 == verified_rev1.shard_set_sha256 &&
                  rev1_reverify.weight_manifest_sha256 == verified_rev1.weight_manifest_sha256,
              "verify_gguf_pack succeeds on unchanged inspected rev1 pack: " + err);

    // Overwrite shard 1 in place with rev2 (new tensor name + KV entry shifting data_offset).
    write_synth_gguf(
        upd_s1,
        {
            {"general.architecture", 8, "deepseek41", 0, 0, false, {}},
            {"general.name", 8, "DeepSeek-V4.1-Flash-1017-rev2", 0, 0, false, {}},
            {"split.no", 5, "", 0, 0, false, {}},
            {"split.count", 5, "", 2, 0, false, {}},
            {"split.tensors.count", 5, "", 4, 0, false, {}},
            {"deepseek41.attention.compress_ratios", 9, "", 0, 0, false, comp_43},
            {"deepseek41.engram.layer_ids", 9, "", 0, 0, false, {1, 14}},
            {"deepseek41.engram.multipliers", 9, "", 0, 0, false, {1, 2, 3, 4, 5, 6, 7, 8}},
            {"deepseek41.engram.primes", 9, "", 0, 0, false, std::vector<int32_t>(48, 17)},
            {"deepseek41.engram.offsets", 9, "", 0, 0, false, std::vector<int32_t>(48, 0)},
            {"deepseek41.engram.token_map", 9, "", 0, 0, false, {0, 1, 2, 3}},
        },
        {
            {"blk.0.attn_kv_v2.weight", {32, 8}, GgmlType::Q8_0},
            {"blk.0.ffn_gate_exps.weight", {32, 4, 2}, GgmlType::MXFP4},
        });

    std::string u1_rev2_sha;
    ck.expect(sha256_file(upd_s1.string(), &u1_rev2_sha, &err), "hash rev2 shard 1: " + err);
    ExpectedGgufPackPin pin_rev2 = pin_rev1;
    pin_rev2.pack_id = "update-test-rev2";
    pin_rev2.shards[0].bytes = fs::file_size(upd_s1);
    pin_rev2.shards[0].sha256 = u1_rev2_sha;

    ck.expect(!verify_gguf_pack(&rev1_inspect, pin_rev2, &err),
              "verify_gguf_pack REJECTS stale rev1 inspection metadata after rev2 update");
    ck.expect(!rev1_inspect.is_verified_for_reuse() && rev1_inspect.shard_set_sha256.empty() &&
                  rev1_inspect.shards[0].verified_sha256.empty() &&
                  rev1_inspect.shards[1].verified_sha256.empty(),
              "rejected verify_gguf_pack keeps stale inspect pack unverified");

    ck.expect(!verify_gguf_pack(&verified_rev1, pin_rev2, &err),
              "verify_gguf_pack REJECTS stale previously-verified rev1 pack against rev2 pin");
    ck.expect(!verified_rev1.is_verified_for_reuse() && verified_rev1.shard_set_sha256.empty(),
              "rejected verify_gguf_pack revokes prior reuse verification on stale pack");

    GgufPack fresh_rev2;
    ck.expect(load_verified_gguf_pack(upd_s1.string(), pin_rev2, &fresh_rev2, &err) &&
                  fresh_rev2.is_verified_for_reuse(),
              "fresh load_verified_gguf_pack succeeds for rev2: " + err);
    ck.expect(fresh_rev2.find_tensor("blk.0.attn_kv_v2.weight") != nullptr &&
                  fresh_rev2.find_tensor("blk.0.attn_kv.weight") == nullptr,
              "fresh verified rev2 exposes new tensor manifest/name");
    ck.expect(fresh_rev2.weight_manifest_sha256 != rev1_inspect.weight_manifest_sha256,
              "rev2 weight_manifest_sha256 differs from rev1");

    // In-memory metadata mutation on inspected rev2 pack must also fail verification.
    GgufPack mutated_offset;
    ck.expect(load_gguf_pack(upd_s1.string(), &mutated_offset, &err), "load rev2 inspect");
    mutated_offset.tensors[0].file_data_offset += 32;
    ck.expect(!verify_gguf_pack(&mutated_offset, pin_rev2, &err) &&
                  !mutated_offset.is_verified_for_reuse(),
              "verify_gguf_pack rejects mutated in-memory file_data_offset");

    GgufPack mutated_cfg;
    ck.expect(load_gguf_pack(upd_s1.string(), &mutated_cfg, &err), "load rev2 inspect for cfg");
    mutated_cfg.config.rms_norm_eps = 1e-5;
    ck.expect(!verify_gguf_pack(&mutated_cfg, pin_rev2, &err) &&
                  !mutated_cfg.is_verified_for_reuse(),
              "verify_gguf_pack rejects mutated in-memory config");

    // Public typed verifier negative cases (both verify_gguf_pack & load_verified_gguf_pack).
    {
      GgufPack probe;
      ck.expect(load_gguf_pack(upd_s1.string(), &probe, &err), "load probe for typed pins");

      ExpectedGgufPackPin no_schema = pin_rev2;
      no_schema.expected_schema = GgufSchemaKind::Unknown;
      ck.expect(!load_verified_gguf_pack(upd_s1.string(), no_schema, &sentinel, &err),
                "typed load rejects BaseV41Flash pin missing schema (Unknown)");
      ck.expect(!verify_gguf_pack(&probe, no_schema, &err) && !probe.is_verified_for_reuse(),
                "typed verify rejects BaseV41Flash pin missing schema (Unknown)");

      ExpectedGgufPackPin zero_count = pin_rev2;
      zero_count.expected_tensor_count = 0;
      ck.expect(!load_verified_gguf_pack(upd_s1.string(), zero_count, &sentinel, &err),
                "typed load rejects zero expected_tensor_count");
      ck.expect(!verify_gguf_pack(&probe, zero_count, &err) && !probe.is_verified_for_reuse(),
                "typed verify rejects zero expected_tensor_count");

      ExpectedGgufPackPin unknown_var = pin_rev2;
      unknown_var.expected_variant = DeepSeekVariant::Unknown;
      ck.expect(!load_verified_gguf_pack(upd_s1.string(), unknown_var, &sentinel, &err),
                "typed load rejects Unknown expected_variant");
      ck.expect(!verify_gguf_pack(&probe, unknown_var, &err) && !probe.is_verified_for_reuse(),
                "typed verify rejects Unknown expected_variant");

      ExpectedGgufPackPin mtp_with_schema = pin_rev2;
      mtp_with_schema.expected_variant = DeepSeekVariant::DSparkMtp;
      mtp_with_schema.expected_schema = GgufSchemaKind::SchemaA_Engram;
      ck.expect(!load_verified_gguf_pack(upd_s1.string(), mtp_with_schema, &sentinel, &err),
                "typed load rejects DSparkMtp pin with base schema");

      ExpectedGgufPackPin mtp_zero = pin_rev2;
      mtp_zero.expected_variant = DeepSeekVariant::DSparkMtp;
      mtp_zero.expected_schema = GgufSchemaKind::Unknown;
      mtp_zero.expected_tensor_count = 0;
      ck.expect(!load_verified_gguf_pack(upd_s1.string(), mtp_zero, &sentinel, &err),
                "typed load rejects DSparkMtp pin with zero tensor count");

      ExpectedGgufPackPin path_shard = pin_rev2;
      path_shard.shards[0].filename = "../upd-00001-of-00002.gguf";
      ck.expect(!load_verified_gguf_pack(upd_s1.string(), path_shard, &sentinel, &err),
                "typed load rejects shard filename containing path separator");
    }

    // JSON pin parser negative + no-throw tests.
    {
      const fs::path bad_pins = tmp / "bad_pins.json";
      const uint64_t b1 = fs::file_size(upd_s1);
      const uint64_t b2 = fs::file_size(upd_s2);
      const uint64_t btot = b1 + b2;
      const std::string shards_json =
          "\"shards\": ["
          "{\"file\": \"upd-00001-of-00002.gguf\", \"bytes\": " +
          std::to_string(b1) + ", \"sha256\": \"" + u1_rev2_sha +
          "\"},"
          "{\"file\": \"upd-00002-of-00002.gguf\", \"bytes\": " +
          std::to_string(b2) + ", \"sha256\": \"" + u2_sha + "\"}]";

      std::ofstream jp(bad_pins, std::ios::binary);
      jp << "{\n  \"checkpoints\": {\n"
         << "    \"unknown_arch\": {\"arch\": \"llama\", \"schema\": \"A (deepseek41.engram.*)\", "
            "\"tensor_count\": 4, \"shard_count\": 2, "
         << shards_json << "},\n"
         << "    \"arch_wrong_type\": {\"arch\": 41, \"schema\": \"A\", \"tensor_count\": 4, "
         << shards_json << "},\n"
         << "    \"missing_schema\": {\"arch\": \"deepseek41\", \"tensor_count\": 4, "
         << shards_json << "},\n"
         << "    \"unsupported_schema\": {\"schema\": \"C (unsupported)\", \"tensor_count\": 4, "
         << shards_json << "},\n"
         << "    \"alpha_schema\": {\"schema\": \"Alpha\", \"tensor_count\": 4, "
         << shards_json << "},\n"
         << "    \"schema_wrong_type\": {\"schema\": 123, \"tensor_count\": 4, "
         << shards_json << "},\n"
         << "    \"mtp_with_schema\": {\"arch\": \"dflash\", \"schema\": \"A\", "
            "\"tensor_count\": 4, \"file\": \"upd-00001-of-00002.gguf\", \"bytes\": "
         << b1 << ", \"sha256\": \"" << u1_rev2_sha << "\"},\n"
         << "    \"count_string\": {\"schema\": \"A\", \"tensor_count\": \"4\", "
         << shards_json << "},\n"
         << "    \"count_zero\": {\"schema\": \"A\", \"tensor_count\": 0, "
         << shards_json << "},\n"
         << "    \"count_negative\": {\"schema\": \"A\", \"tensor_count\": -4, "
         << shards_json << "},\n"
         << "    \"count_bool\": {\"schema\": \"A\", \"tensor_count\": true, "
         << shards_json << "},\n"
         << "    \"count_float\": {\"schema\": \"A\", \"tensor_count\": 4.5, "
         << shards_json << "},\n"
         << "    \"count_missing\": {\"schema\": \"A\", " << shards_json << "},\n"
         << "    \"shard_bytes_string\": {\"schema\": \"A\", \"tensor_count\": 4, \"shards\": ["
            "{\"file\": \"upd-00001-of-00002.gguf\", \"bytes\": \""
         << b1 << "\", \"sha256\": \"" << u1_rev2_sha << "\"}]},\n"
         << "    \"shard_bytes_zero\": {\"schema\": \"A\", \"tensor_count\": 4, \"shards\": ["
            "{\"file\": \"upd-00001-of-00002.gguf\", \"bytes\": 0, \"sha256\": \""
         << u1_rev2_sha << "\"}]},\n"
         << "    \"shard_count_string\": {\"schema\": \"A\", \"tensor_count\": 4, "
            "\"shard_count\": \"2\", "
         << shards_json << "},\n"
         << "    \"shard_count_mismatch\": {\"schema\": \"A\", \"tensor_count\": 4, "
            "\"shard_count\": 3, "
         << shards_json << "},\n"
         << "    \"total_bytes_string\": {\"schema\": \"A\", \"tensor_count\": 4, "
            "\"total_file_bytes\": \""
         << btot << "\", " << shards_json << "},\n"
         << "    \"total_bytes_mismatch\": {\"schema\": \"A\", \"tensor_count\": 4, "
            "\"total_file_bytes\": 1, "
         << shards_json << "},\n"
         << "    \"valid_explicit_arch\": {\"arch\": \"deepseek41\", "
            "\"schema\": \"A (deepseek41.engram.*)\", \"tensor_count\": 4, \"shard_count\": 2, "
            "\"total_file_bytes\": "
         << btot << ", " << shards_json << "}\n"
         << "  }\n}\n";
      jp.close();

      const char* bad_keys[] = {
          "unknown_arch",       "arch_wrong_type",    "missing_schema",
          "unsupported_schema", "alpha_schema",       "schema_wrong_type",
          "mtp_with_schema",    "count_string",       "count_zero",
          "count_negative",     "count_bool",         "count_float",
          "count_missing",      "shard_bytes_string", "shard_bytes_zero",
          "shard_count_string", "shard_count_mismatch", "total_bytes_string",
          "total_bytes_mismatch",
      };
      for (const char* key : bad_keys) {
        ExpectedGgufPackPin pin_sentinel;
        pin_sentinel.pack_id = "sentinel_pin";
        bool threw = false;
        bool loaded = false;
        try {
          loaded = load_expected_pack_pin_from_json(bad_pins.string(), key, &pin_sentinel, &err);
        } catch (const std::exception&) {
          threw = true;
        }
        ck.expect(!threw, std::string("JSON pin loader does not throw on ") + key);
        ck.expect(!loaded, std::string("JSON pin loader rejects ") + key);
        ck.expect(pin_sentinel.pack_id == "sentinel_pin",
                  std::string("failed JSON pin load leaves sentinel untouched for ") + key);
      }

      ExpectedGgufPackPin valid_pin;
      ck.expect(load_expected_pack_pin_from_json(bad_pins.string(), "valid_explicit_arch",
                                                  &valid_pin, &err) &&
                    valid_pin.expected_variant == DeepSeekVariant::BaseV41Flash &&
                    valid_pin.expected_schema == GgufSchemaKind::SchemaA_Engram &&
                    valid_pin.expected_tensor_count == 4 && valid_pin.shards.size() == 2,
                "JSON pin positive control with explicit arch/schema/counts: " + err);
    }
  }

  // Parse pinned checkpoint manifests from results/deepseek_v41_phase0_pins.json.
  {
    const std::string pins_path = std::string(INGINE_SOURCE_DIR) + "/../results/deepseek_v41_phase0_pins.json";
    ExpectedGgufPackPin p_primary, p_mix, p_iq2, p_mtp;
    ck.expect(load_expected_pack_pin_from_json(pins_path, "primary", &p_primary, &err) &&
                  p_primary.shards.size() == 10 && p_primary.expected_tensor_count == 1046 &&
                  p_primary.expected_schema == GgufSchemaKind::SchemaA_Engram,
              "parse primary pin (10 shards, Schema A): " + err);
    ck.expect(load_expected_pack_pin_from_json(pins_path, "compatibility_variant_schema_b", &p_mix, &err) &&
                  p_mix.shards.size() == 7 && p_mix.expected_tensor_count == 1043 &&
                  p_mix.expected_schema == GgufSchemaKind::SchemaB_Ple,
              "parse Mix-256G pin (7 shards, Schema B): " + err);
    ck.expect(load_expected_pack_pin_from_json(pins_path, "compatibility_variant_iq2", &p_iq2, &err) &&
                  p_iq2.shards.size() == 10 && p_iq2.expected_tensor_count == 1046,
              "parse IQ2 pin (10 shards, Schema A): " + err);
    ck.expect(!load_expected_pack_pin_from_json(pins_path, "optional_phase4_mtp_draft", &p_mtp, &err),
              "rejects optional MTP pin lacking verified SHA-256");
  }

  // Error path checks: missing shard + duplicate tensor.
  fs::remove(s2_path);
  GgufPack bad_pack;
  ck.expect(!load_gguf_pack(s1_path.string(), &bad_pack, &err),
            "rejects missing shard");

  fs::remove_all(tmp);

  // 4. Validate real GGUF pack headers on disk (reads ONLY headers, <50ms total).
  struct RealCheck {
    std::string path;
    size_t shards;
    size_t tensors;
    GgufSchemaKind schema;
    DeepSeekVariant variant;
    uint64_t engram_bytes;
    uint64_t non_engram_bytes;
  };
  const RealCheck checks[] = {
      {ingine::test::home_path("dev_genius/models/gguf/dsv41/mrfakename-Q8_0"), 10, 1046,
       GgufSchemaKind::SchemaA_Engram, DeepSeekVariant::BaseV41Flash,
       208902215200ULL, 299046175168ULL},
      {"/mnt/storage/models/Mix-256G", 7, 1043,
       GgufSchemaKind::SchemaB_Ple, DeepSeekVariant::BaseV41Flash,
       110595290400ULL, 235777157568ULL},
      {ingine::test::home_path("dev_genius/models/gguf/dsv41/acrogenesis-IQ2_XXS"), 10, 1046,
       GgufSchemaKind::SchemaA_Engram, DeepSeekVariant::BaseV41Flash,
       208902215200ULL, 150410527168ULL},
      {ingine::test::home_path("dev_genius/models/gguf/dsv41/DeepSeek-V4.1-Flash-1017-MTP-Q8_0.gguf"), 1, 78,
       GgufSchemaKind::Unknown, DeepSeekVariant::DSparkMtp,
       0ULL, 7967705480ULL},
  };
  for (const auto& rc : checks) {
    if (!fs::exists(rc.path)) continue;
    GgufPack rp;
    ck.expect(load_gguf_pack(rc.path, &rp, &err), std::string("load real pack ") + rc.path + ": " + err);
    ck.expect(!rp.is_verified_for_reuse(), std::string("header-only real pack not reuse-verified ") + rc.path);
    ck.expect(rp.shards.size() == rc.shards, std::string("shard count for ") + rc.path);
    ck.expect(rp.tensors.size() == rc.tensors, std::string("tensor count for ") + rc.path);
    ck.expect(rp.config.schema_kind == rc.schema, std::string("schema kind for ") + rc.path);
    ck.expect(rp.config.variant == rc.variant, std::string("variant for ") + rc.path);
    auto rep = estimate_residency(rp);
    ck.expect(rep.engram_table.bytes == rc.engram_bytes, std::string("engram bytes ") + rc.path);
    ck.expect(rep.non_engram_total.bytes == rc.non_engram_bytes,
              std::string("non_engram bytes ") + rc.path);
  }

  return ck.finish("deepseek_gguf_test");
}
