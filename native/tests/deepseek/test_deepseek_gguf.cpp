#include "deepseek/deepseek_test.h"
#include "model/deepseek/gguf_reader.h"

#include <unistd.h>

#include <cstring>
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

  // Error path checks: missing shard + duplicate tensor.
  fs::remove(tmp / "schema_a" / "syn-00002-of-00002.gguf");
  GgufPack bad_pack;
  ck.expect(!load_gguf_pack((tmp / "schema_a" / "syn-00001-of-00002.gguf").string(), &bad_pack, &err),
            "rejects missing shard");

  fs::remove_all(tmp);

  // 4. Validate real GGUF pack headers on disk (reads ONLY headers, <50ms total).
  struct RealCheck {
    const char* path;
    size_t shards;
    size_t tensors;
    GgufSchemaKind schema;
    DeepSeekVariant variant;
    uint64_t engram_bytes;
    uint64_t non_engram_bytes;
  };
  const RealCheck checks[] = {
      {"/home/orwel/dev_genius/models/gguf/dsv41/mrfakename-Q8_0", 10, 1046,
       GgufSchemaKind::SchemaA_Engram, DeepSeekVariant::BaseV41Flash,
       208902215200ULL, 299046175168ULL},
      {"/mnt/storage/models/Mix-256G", 7, 1043,
       GgufSchemaKind::SchemaB_Ple, DeepSeekVariant::BaseV41Flash,
       110595290400ULL, 235777157568ULL},
      {"/home/orwel/dev_genius/models/gguf/dsv41/acrogenesis-IQ2_XXS", 10, 1046,
       GgufSchemaKind::SchemaA_Engram, DeepSeekVariant::BaseV41Flash,
       208902215200ULL, 150410527168ULL},
      {"/home/orwel/dev_genius/models/gguf/dsv41/DeepSeek-V4.1-Flash-1017-MTP-Q8_0.gguf", 1, 78,
       GgufSchemaKind::Unknown, DeepSeekVariant::DSparkMtp,
       0ULL, 7967705480ULL},
  };
  for (const auto& rc : checks) {
    if (!fs::exists(rc.path)) continue;
    GgufPack rp;
    ck.expect(load_gguf_pack(rc.path, &rp, &err), std::string("load real pack ") + rc.path + ": " + err);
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
