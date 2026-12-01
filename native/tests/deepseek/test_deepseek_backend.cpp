#include "common/home_path.h"
#include "deepseek/deepseek_test.h"
#include "ingine/model_backend.h"
#include "model/deepseek/backend.h"

#include <unistd.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using ingine::model::deepseek::test::Checker;
namespace ds = ingine::model::deepseek;
namespace im = ingine::model;

namespace {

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
    uint64_t sz = ds::compute_tensor_bytes(t.type, t.dims, &ok);
    rel_off += ((sz + 31ULL) & ~31ULL);
  }
  while (buf.size() % 32 != 0) buf.push_back(0);
  buf.resize(buf.size() + static_cast<size_t>(rel_off), 0);

  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

class FailingRestoreSession final : public im::BackendSession {
 public:
  explicit FailingRestoreSession(im::BackendStateIdentity id, std::vector<int32_t> tokens)
      : id_(std::move(id)), tokens_(std::move(tokens)), mask_(tokens_.size(), 1U) {}

  void reset() override {
    tokens_.clear();
    mask_.clear();
  }
  std::size_t state_bytes() const noexcept override { return tokens_.size() * sizeof(int32_t); }
  std::span<const std::int32_t> committed_tokens() const noexcept override { return tokens_; }
  std::span<const std::uint8_t> committed_token_mask() const noexcept override { return mask_; }
  const im::BackendStateIdentity& identity() const noexcept override { return id_; }
  std::size_t restorable_prefix_len(std::size_t max_prefix_len) const noexcept override {
    return (max_prefix_len >= 4) ? 4 : 0;
  }
  void truncate(std::size_t /*new_token_count*/) override {
    throw std::logic_error("simulated checkpoint restore failure");
  }

 private:
  im::BackendStateIdentity id_;
  std::vector<int32_t> tokens_;
  std::vector<uint8_t> mask_;
};

}  // namespace

int main() {
  Checker ck;

  // 1. Frozen #821 family round-trip & negative dispatch checks.
  for (im::ModelFamily fam : {im::ModelFamily::Inkling2, im::ModelFamily::Qwen3_5,
                               im::ModelFamily::DeepSeekV4, im::ModelFamily::GlmFlash}) {
    ck.expect(im::parse_model_family(im::to_string(fam)) == fam,
              std::string("parse_model_family(to_string) round-trips ") + im::to_string(fam));
  }
  {
    bool threw = false;
    try {
      (void)im::parse_model_family("deepseek_v3");
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    ck.expect(threw, "parse_model_family rejects legacy deepseek_v3");
  }

  fs::path tmp = fs::temp_directory_path() / ("ds_backend_test_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp / "pack_a");
  fs::create_directories(tmp / "pack_b");
  fs::create_directories(tmp / "pack_dflash");

  std::vector<int32_t> comp_43(43, 1);
  comp_43[0] = 0; comp_43[1] = 0;
  std::vector<int32_t> tok_map_128(128);
  for (size_t i = 0; i < tok_map_128.size(); ++i) tok_map_128[i] = static_cast<int32_t>(i % 16);

  const fs::path a_s1 = tmp / "pack_a" / "dsv-00001-of-00002.gguf";
  const fs::path a_s2 = tmp / "pack_a" / "dsv-00002-of-00002.gguf";
  write_synth_gguf(
      a_s1,
      {
          {"general.architecture", 8, "deepseek41", 0, {}},
          {"general.name", 8, "DeepSeek-V4.1-Flash-1017-TestA", 0, {}},
          {"split.no", 5, "", 0, {}},
          {"split.count", 5, "", 2, {}},
          {"split.tensors.count", 5, "", 4, {}},
          {"deepseek41.attention.compress_ratios", 9, "", 0, comp_43},
          {"deepseek41.engram.layer_ids", 9, "", 0, {1, 14}},
          {"deepseek41.engram.multipliers", 9, "", 0, {1, 2, 3, 4, 5, 6, 7, 8}},
          {"deepseek41.engram.primes", 9, "", 0, std::vector<int32_t>(48, 17)},
          {"deepseek41.engram.offsets", 9, "", 0, std::vector<int32_t>(48, 0)},
          {"deepseek41.engram.token_map", 9, "", 0, tok_map_128},
      },
      {
          {"blk.0.attn_kv.weight", {32, 8}, ds::GgmlType::Q8_0},
          {"blk.0.ffn_gate_exps.weight", {32, 4, 2}, ds::GgmlType::MXFP4},
      });
  write_synth_gguf(
      a_s2,
      {
          {"split.no", 5, "", 1, {}},
          {"split.count", 5, "", 2, {}},
          {"split.tensors.count", 5, "", 4, {}},
      },
      {
          {"blk.1.engram_embd.weight", {32, 100}, ds::GgmlType::Q8_0},
          {"blk.14.engram_embd.weight", {32, 120}, ds::GgmlType::Q8_0},
      });

  const fs::path b_s1 = tmp / "pack_b" / "mix-00001-of-00002.gguf";
  const fs::path b_s2 = tmp / "pack_b" / "mix-00002-of-00002.gguf";
  write_synth_gguf(
      b_s1,
      {
          {"general.architecture", 8, "deepseek41", 0, {}},
          {"split.no", 5, "", 0, {}},
          {"split.count", 5, "", 2, {}},
          {"split.tensors.count", 5, "", 3, {}},
          {"deepseek41.attention.compress_ratios", 9, "", 0, comp_43},
          {"deepseek41.ple.layers", 9, "", 0, {1, 14}},
          {"deepseek41.ple.ngram_size", 5, "", 4, {}},
          {"deepseek41.ple.heads_per_ngram", 5, "", 8, {}},
          {"deepseek41.ple.layer_multipliers", 9, "", 0, {1, 2, 3, 4, 5, 6, 7, 8}},
          {"deepseek41.ple.head_vocab_sizes", 9, "", 0, std::vector<int32_t>(48, 19)},
          {"deepseek41.ple.head_offsets", 9, "", 0, std::vector<int32_t>(48, 0)},
          {"deepseek41.engram.token_map", 9, "", 0, tok_map_128},
      },
      {{"blk.0.ffn_gate_exps.weight", {256, 2, 2}, ds::GgmlType::IQ2_S}});
  write_synth_gguf(
      b_s2,
      {
          {"split.no", 5, "", 1, {}},
          {"split.count", 5, "", 2, {}},
          {"split.tensors.count", 5, "", 3, {}},
      },
      {
          {"per_layer_token_embd.weight", {32, 50}, ds::GgmlType::IQ4_NL},
          {"blk.1.engram_gate.weight", {32, 4}, ds::GgmlType::F32},
      });

  const fs::path dflash_gguf = tmp / "pack_dflash" / "mtp.gguf";
  write_synth_gguf(
      dflash_gguf,
      {{"general.architecture", 8, "dflash", 0, {}}},
      {{"blk.0.attn_q.weight", {32, 8}, ds::GgmlType::Q8_0}});

  ck.expect(im::detect_checkpoint_format(tmp / "pack_a") == im::CheckpointFormat::Gguf &&
                im::detect_checkpoint_format(a_s1) == im::CheckpointFormat::Gguf &&
                im::detect_model_family(tmp / "pack_a") == im::ModelFamily::DeepSeekV4 &&
                im::detect_model_family(a_s1) == im::ModelFamily::DeepSeekV4 &&
                im::detect_model_family(tmp / "pack_b") == im::ModelFamily::DeepSeekV4,
            "frozen #821 detects GGUF and DeepSeekV4 on Schema A and Schema B directories/shards");

  {
    bool threw = false;
    try {
      (void)im::detect_model_family(dflash_gguf);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    ck.expect(threw, "detect_model_family rejects auxiliary dflash MTP GGUF");
  }

  // Real checkpoint header dispatch if present on disk (<50ms total, header-only).
  for (const std::string& dir : std::initializer_list<std::string>{
           ingine::test::home_path("dev_genius/models/gguf/dsv41/mrfakename-Q8_0"),
           "/mnt/storage/models/Mix-256G",
           ingine::test::home_path("dev_genius/models/gguf/dsv41/acrogenesis-IQ2_XXS")}) {
    if (!fs::exists(dir)) continue;
    ck.expect(im::detect_checkpoint_format(dir) == im::CheckpointFormat::Gguf &&
                  im::detect_model_family(dir) == im::ModelFamily::DeepSeekV4,
              std::string("real GGUF pack dispatches as DeepSeekV4: ") + dir);
  }
  if (fs::exists(ingine::test::home_path("dev_genius/models/gguf/dsv41/DeepSeek-V4.1-Flash-1017-MTP-Q8_0.gguf"))) {
    bool threw = false;
    try {
      (void)im::detect_model_family(
          ingine::test::home_path("dev_genius/models/gguf/dsv41/DeepSeek-V4.1-Flash-1017-MTP-Q8_0.gguf"));
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    ck.expect(threw, "detect_model_family rejects real auxiliary MTP-Q8_0.gguf");
  }
  if (fs::exists("/mnt/storage/models/DeepSeek-V4.1-Flash-1017/config.json")) {
    ck.expect(im::detect_model_family("/mnt/storage/models/DeepSeek-V4.1-Flash-1017") ==
                  im::ModelFamily::DeepSeekV4,
              "real HF DeepSeek-V4.1-Flash-1017 config.json dispatches as DeepSeekV4");
  }

  // 2. Inspect-only vs CheckpointPinSpec -> PinnedVerified & BackendStateIdentity reuse gate.
  std::string err;
  ds::GgufPack inspect_a, verified_a, verified_b;
  ck.expect(ds::load_gguf_pack(a_s1.string(), &inspect_a, &err), "load inspect_a: " + err);

  std::string a1_sha, a2_sha, b1_sha, b2_sha;
  ck.expect(ds::sha256_file(a_s1.string(), &a1_sha, &err) &&
                ds::sha256_file(a_s2.string(), &a2_sha, &err) &&
                ds::sha256_file(b_s1.string(), &b1_sha, &err) &&
                ds::sha256_file(b_s2.string(), &b2_sha, &err),
            "hash synthetic shards: " + err);

  im::CheckpointPinSpec spec_a;
  spec_a.shards = {
      {"dsv-00001-of-00002.gguf", fs::file_size(a_s1), im::parse_sha256_hex(a1_sha)},
      {"dsv-00002-of-00002.gguf", fs::file_size(a_s2), im::parse_sha256_hex(a2_sha)},
  };
  im::CheckpointPinSpec spec_b;
  spec_b.shards = {
      {"mix-00001-of-00002.gguf", fs::file_size(b_s1), im::parse_sha256_hex(b1_sha)},
      {"mix-00002-of-00002.gguf", fs::file_size(b_s2), im::parse_sha256_hex(b2_sha)},
  };

  auto pin_a = ds::to_deepseek_pack_pin(spec_a, "synth-a", ds::GgufSchemaKind::SchemaA_Engram,
                                        ds::DeepSeekVariant::BaseV41Flash, 4);
  auto pin_b = ds::to_deepseek_pack_pin(spec_b, "synth-b", ds::GgufSchemaKind::SchemaB_Ple,
                                        ds::DeepSeekVariant::BaseV41Flash, 3);

  ck.expect(ds::load_verified_gguf_pack(a_s1.string(), pin_a, &verified_a, &err) &&
                verified_a.is_verified_for_reuse(),
            "load verified_a via CheckpointPinSpec bridge: " + err);
  ck.expect(ds::load_verified_gguf_pack(b_s1.string(), pin_b, &verified_b, &err) &&
                verified_b.is_verified_for_reuse(),
            "load verified_b via CheckpointPinSpec bridge: " + err);

  im::RuntimeOptions rt_ok;
  rt_ok.max_ctx = 4096;
  rt_ok.prefill_chunk = 512;
  ds::DeepSeekBackendProfileOptions prof_a;
  prof_a.model_id = "deepseek-v41-flash-test-a";
  prof_a.revision = "rev1";
  prof_a.config_sha256 = im::parse_sha256_hex(std::string(64, 'a'));
  prof_a.tokenizer_sha256 = im::parse_sha256_hex(std::string(64, 'b'));

  const auto id_inspect = ds::make_deepseek_state_identity(inspect_a, prof_a, rt_ok);
  const auto id_ver_a1 = ds::make_deepseek_state_identity(verified_a, prof_a, rt_ok);
  const auto id_ver_a2 = ds::make_deepseek_state_identity(verified_a, prof_a, rt_ok);
  ck.expect(id_inspect.checkpoint.verification_level == im::VerificationLevel::HeadersOnly &&
                !id_inspect.is_reusable_with(id_ver_a1) &&
                !id_inspect.is_reusable_with(id_inspect),
            "inspect-only pack maps to HeadersOnly and fails closed in is_reusable_with()");
  ck.expect(id_ver_a1.checkpoint.verification_level == im::VerificationLevel::PinnedVerified &&
                id_ver_a1.is_reusable_with(id_ver_a2),
            "PinnedVerified Schema A identities match cleanly via is_reusable_with()");

  // In-memory tensor tamper on verified pack revokes PinnedVerified fail-closed.
  {
    ds::GgufPack tampered = verified_a;
    tampered.tensors[0].file_data_offset += 32;
    const auto id_tampered = ds::make_deepseek_state_identity(tampered, prof_a, rt_ok);
    ck.expect(id_tampered.checkpoint.verification_level != im::VerificationLevel::PinnedVerified &&
                  !id_tampered.checkpoint.shard_digests_verified &&
                  !id_tampered.is_reusable_with(id_ver_a1),
              "post-load in-memory tensor offset mutation revokes PinnedVerified fail-closed");
  }

  // Axis mismatch matrix: Schema A vs B, BF16 vs FP16, rendering_fingerprint, namespace, max_ctx.
  {
    ds::DeepSeekBackendProfileOptions prof_b = prof_a;
    const auto id_ver_b = ds::make_deepseek_state_identity(verified_b, prof_b, rt_ok);
    ck.expect(!id_ver_a1.is_reusable_with(id_ver_b), "Schema A vs Schema B fails closed");

    auto prof_fp16 = prof_a;
    prof_fp16.act_dtype = im::ActivationDtype::Fp16;
    ck.expect(!id_ver_a1.is_reusable_with(ds::make_deepseek_state_identity(verified_a, prof_fp16, rt_ok)),
              "ActivationDtype BF16 vs FP16 fails closed");

    auto prof_render = prof_a;
    prof_render.rendering_fingerprint = "deepseek_v41_dsml_think_v1";
    ck.expect(!id_ver_a1.is_reusable_with(ds::make_deepseek_state_identity(verified_a, prof_render, rt_ok)),
              "rendering_fingerprint mismatch fails closed");

    auto prof_ns = prof_a;
    prof_ns.cache_namespace = "tenant-b";
    ck.expect(!id_ver_a1.is_reusable_with(ds::make_deepseek_state_identity(verified_a, prof_ns, rt_ok)),
              "cache_namespace mismatch fails closed");

    auto rt_ctx = rt_ok;
    rt_ctx.max_ctx = 8192;
    ck.expect(!id_ver_a1.is_reusable_with(ds::make_deepseek_state_identity(verified_a, prof_a, rt_ctx)),
              "max_ctx mismatch fails closed");

    bool unknown_act_threw = false;
    auto prof_unk = prof_a;
    prof_unk.act_dtype = im::ActivationDtype::Unknown;
    try {
      (void)ds::make_deepseek_state_identity(verified_a, prof_unk, rt_ok);
    } catch (const std::invalid_argument&) {
      unknown_act_threw = true;
    }
    ck.expect(unknown_act_threw, "ActivationDtype::Unknown rejected fail-closed");
  }

  // 3. restore_session_prefix(), tip-only fork miss, sparse checkpoint restore, Engram rollback parity.
  {
    ds::DeepSeekHostBackend backend(verified_a, rt_ok, prof_a);
    im::BackendSession* base_sess = backend.acquire_session(0);
    auto* ds_sess = dynamic_cast<ds::DeepSeekSession*>(base_sess);
    ck.expect(ds_sess != nullptr && ds_sess->has_engram_session(),
              "acquire_session(0) returns DeepSeekSession with active EngramHashSession");

    const std::vector<int32_t> p6 = {10, 20, 30, 40, 50, 60};
    const std::vector<uint8_t> m6 = {1, 1, 0, 1, 1, 1};
    const bool ok_c1 = ds_sess->commit_tokens(std::span<const int32_t>(p6.data(), 3),
                                              std::span<const uint8_t>(m6.data(), 3), nullptr, &err);
    ck.expect(ok_c1, "commit first 3-token chunk: " + err);
    ck.expect(ds_sess->state_bytes() > 0, "committed session reports non-zero state_bytes()");

    // Tip-only state: fork at length 2 MUST miss via restore_session_prefix() AND prepare_request_prefix().
    {
      const std::vector<int32_t> fork2 = {10, 20, 99, 100};
      const std::vector<uint8_t> mf4 = {1, 1, 1, 1};
      im::BackendRequest req_fork;
      req_fork.prompt = im::Prompt{fork2, {}};
      req_fork.token_mask = mf4;
      const auto r_fork = backend.prepare_request_prefix(req_fork, 0);
      ck.expect(!r_fork.hit && r_fork.reuse == im::Reuse::None &&
                    r_fork.reason == "no_restorable_checkpoint",
                "tip-only session rejects fork at len 2 with Reuse::None (no_restorable_checkpoint)");
    }

    // Live extension against tip works cleanly -> Reuse::Extend.
    {
      const std::vector<int32_t> ext = {10, 20, 30, 40, 50};
      const std::vector<uint8_t> m_ext = {1, 1, 0, 1, 1};
      im::BackendRequest req_ext;
      req_ext.prompt = im::Prompt{ext, {}};
      req_ext.token_mask = m_ext;
      const auto r_ext = backend.prepare_request_prefix(req_ext, 0);
      ck.expect(r_ext.hit && r_ext.reuse == im::Reuse::Extend && r_ext.reused_tokens == 3,
                "prepare_request_prefix() reports Reuse::Extend on exact tip extension");
    }

    // Save checkpoint at len=3, then advance to len=6 without saving at 5.
    ck.expect(ds_sess->save_checkpoint() == 3, "save_checkpoint() records boundary 3");
    ck.expect(ds_sess->commit_tokens(std::span<const int32_t>(p6.data() + 3, 3),
                                     std::span<const uint8_t>(m6.data() + 3, 3), nullptr, &err),
              "commit second 3-token chunk to len 6: " + err);
    ck.expect(ds_sess->committed_tokens().size() == 6 && ds_sess->engram_session().position() == 6,
              "session holds 6 committed tokens and Engram position == 6");

    // Prompt matching first 5 tokens (10,20,30,40,50,99) must clamp back to saved checkpoint 3
    // and execute truncate(3) via restore_session_prefix().
    const std::vector<int32_t> fork5 = {10, 20, 30, 40, 50, 99};
    const std::vector<uint8_t> mf5 = {1, 1, 0, 1, 1, 1};
    im::BackendRequest req_cp;
    req_cp.prompt = im::Prompt{fork5, {}};
    req_cp.token_mask = mf5;
    const auto r_cp = backend.prepare_request_prefix(req_cp, 0);
    ck.expect(r_cp.hit && r_cp.reuse == im::Reuse::Checkpoint && r_cp.reused_tokens == 3 &&
                  ds_sess->committed_tokens().size() == 3 && ds_sess->engram_session().position() == 3,
              "prepare_request_prefix() clamps intermediate prefix 5 -> saved checkpoint 3 and restores state");

    // Verify post-restore Engram hash continuation matches a fresh session bit-for-bit.
    std::vector<int64_t> hashes_restored, hashes_fresh;
    const std::vector<int32_t> tail = {40, 50, 99};
    const std::vector<uint8_t> tail_mask = {1, 1, 1};
    ck.expect(ds_sess->commit_tokens(tail, tail_mask, &hashes_restored, &err),
              "re-commit continuation after checkpoint restore: " + err);

    auto fresh_base = backend.create_session();
    auto* fresh_ds = dynamic_cast<ds::DeepSeekSession*>(fresh_base.get());
    std::vector<int64_t> fresh_all_hashes;
    ck.expect(fresh_ds->commit_tokens(fork5, mf5, &fresh_all_hashes, &err),
              "commit fresh session across full 6-token sequence: " + err);
    const std::size_t cols = static_cast<std::size_t>(fresh_ds->engram_session().num_layers() *
                                                      fresh_ds->engram_session().cols_per_layer());
    std::vector<int64_t> fresh_tail_hashes(fresh_all_hashes.begin() + 3 * cols, fresh_all_hashes.end());
    ck.expect(hashes_restored == fresh_tail_hashes,
              "Engram hashes after saved-checkpoint truncate() match fresh session bit-for-bit");

    // Engram mask mismatch at pos 2 (0 vs 1) stops prefix BEFORE pos 2 -> len 2 has no saved checkpoint -> miss.
    {
      const std::vector<uint8_t> bad_mask = {1, 1, 1, 1, 1, 1};
      im::BackendRequest req_mm;
      req_mm.prompt = im::Prompt{fork5, {}};
      req_mm.token_mask = bad_mask;
      const auto r_mm = backend.prepare_request_prefix(req_mm, 0);
      ck.expect(!r_mm.hit && r_mm.reuse == im::Reuse::None,
                "per-token Engram mask mismatch fails closed");
    }

    // Empty vs non-empty prompt_mask in raw restore_session_prefix() fails closed.
    {
      im::SessionLookupQuery q_empty_mask;
      q_empty_mask.identity = id_ver_a1;
      q_empty_mask.prompt_ids = fork5;
      q_empty_mask.use_prefix_cache = true;
      const auto r_em = im::restore_session_prefix(*ds_sess, q_empty_mask);
      ck.expect(!r_em.hit && r_em.reuse == im::Reuse::None &&
                    r_em.reason == "token_mask_presence_mismatch",
                "empty prompt_mask against masked session fails closed");
    }

    // use_prefix_cache=false bypasses cleanly.
    {
      im::BackendRequest req_cold;
      req_cold.prompt = im::Prompt{fork5, {}};
      req_cold.token_mask = mf5;
      req_cold.use_prefix_cache = false;
      const auto r_cold = backend.prepare_request_prefix(req_cold, 0);
      ck.expect(!r_cold.hit && r_cold.reuse == im::Reuse::None &&
                    r_cold.reason == "prefix_cache_bypassed",
                "use_prefix_cache=false bypasses prefix reuse");
    }

    // Atomic commit failure preserves session length & Engram position.
    {
      const auto prev_len = ds_sess->committed_tokens().size();
      const std::vector<int32_t> oob_ids = {1, 999999};
      ck.expect(!ds_sess->commit_tokens(oob_ids, {}, nullptr, &err) &&
                    ds_sess->committed_tokens().size() == prev_len &&
                    ds_sess->engram_session().position() == prev_len,
                "atomic commit_tokens failure preserves committed tokens and Engram state");
    }

    // Restoration failure via restore_session_prefix() when truncate() throws std::logic_error.
    {
      FailingRestoreSession fail_sess(id_ver_a1, {10, 20, 30, 40, 50, 60});
      const std::vector<int32_t> qids = {10, 20, 30, 40, 99};
      const std::vector<uint8_t> qmask = {1, 1, 1, 1, 1};
      im::SessionLookupQuery q_fail{id_ver_a1, qids, qmask, {}, true};
      const auto look = im::lookup_session_prefix(fail_sess, q_fail);
      const auto rest = im::restore_session_prefix(fail_sess, q_fail);
      ck.expect(look.hit && look.reused_tokens == 4 &&
                    !rest.hit && rest.reuse == im::Reuse::None && rest.reason == "restore_failed",
                "restore_session_prefix() returns Reuse::None when truncate() throws std::logic_error");
    }

    backend.release_session(0);
    backend.reset_session();
    ck.expect(ds_sess->committed_tokens().empty() && ds_sess->engram_session().position() == 0,
              "reset_session() clears slot state");
  }

  // 4. Capability / admission / media guard / ResidencyReport / BackendRegistry checks.
  {
    const auto expect_bad_opt = [&](im::RuntimeOptions bad, const char* label) {
      bool threw = false;
      try {
        ds::DeepSeekHostBackend b(verified_a, bad, prof_a);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      ck.expect(threw, std::string("rejects unsupported RuntimeOptions: ") + label);
    };
    { auto o = rt_ok; o.spec = true; expect_bad_opt(o, "spec=true"); }
    { auto o = rt_ok; o.vision = true; expect_bad_opt(o, "vision=true"); }
    { auto o = rt_ok; o.kv_fp8 = true; expect_bad_opt(o, "kv_fp8=true"); }
    { auto o = rt_ok; o.kv_paged = true; expect_bad_opt(o, "kv_paged=true"); }
    { auto o = rt_ok; o.enable_persona_hooks = true; expect_bad_opt(o, "enable_persona_hooks=true"); }
    { auto o = rt_ok; o.max_batch = 2; expect_bad_opt(o, "max_batch=2"); }

    ds::DeepSeekHostBackend backend(verified_a, rt_ok, prof_a);
    auto* sess = dynamic_cast<ds::DeepSeekSession*>(backend.acquire_session(0));
    ck.expect(sess->commit_tokens(std::vector<int32_t>{10, 20}, {}, nullptr, &err), "seed session");
    sess->save_checkpoint();

    // Media placeholder <｜deepseek_image｜> (129264) rejected BEFORE state mutation.
    {
      const std::vector<int32_t> img_ids = {10, 129264};
      im::BackendRequest img_req;
      img_req.prompt = im::Prompt{img_ids, {}};
      bool threw = false;
      try {
        (void)backend.generate_request(img_req, 8, im::Sampling{}, {}, nullptr);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      ck.expect(threw && sess->committed_tokens().size() == 2,
                "rejects image token id 129264 cleanly before state mutation");
    }

    // Out-of-vocab token rejected cleanly via std::out_of_range.
    {
      const std::vector<int32_t> oob = {10, 999999};
      bool threw = false;
      try {
        (void)backend.generate(oob, 8, im::Sampling{}, {}, nullptr);
      } catch (const std::out_of_range&) {
        threw = true;
      }
      ck.expect(threw, "rejects out-of-vocab token id via out_of_range");
    }

    // Mismatched token_mask length rejected cleanly via std::invalid_argument before state mutation.
    {
      const std::vector<int32_t> ids = {10, 20, 30};
      const std::vector<uint8_t> short_mask = {1, 1};
      im::BackendRequest bad_mask_req;
      bad_mask_req.prompt = im::Prompt{ids, {}};
      bad_mask_req.token_mask = short_mask;
      bool threw = false;
      try {
        (void)backend.generate_request(bad_mask_req, 8, im::Sampling{}, {}, nullptr);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      ck.expect(threw && sess->committed_tokens().size() == 2,
                "rejects mismatched token_mask length before state mutation");
    }

    // Valid CPU generate_request throws logic_error (no GPU execution kernels in Phase 0).
    {
      const std::vector<int32_t> good = {10, 20};
      im::BackendRequest req;
      req.prompt = im::Prompt{good, {}};
      bool threw_logic = false;
      try {
        (void)backend.generate_request(req, 8, im::Sampling{}, {}, nullptr);
      } catch (const std::logic_error&) {
        threw_logic = true;
      }
      ck.expect(threw_logic, "valid generate_request throws logic_error on Phase 0 CPU host scaffold");
    }

    // ResidencyReport reports actual live CPU-only host allocations; AdmissionEstimate reports projections.
    {
      const auto rep_seeded = backend.residency_report();
      const std::size_t sess_live = sess->state_bytes();
      ck.expect(rep_seeded.device_bytes == 0 && rep_seeded.weights_device_bytes == 0 &&
                    rep_seeded.state_device_bytes == 0 && rep_seeded.cache_device_bytes == 0 &&
                    rep_seeded.mmap_bytes == 0 && rep_seeded.nvme_swap_bytes == 0 &&
                    rep_seeded.host_ram_bytes == sess_live &&
                    rep_seeded.host_ram_bytes > sess->engram_session().allocated_bytes() &&
                    rep_seeded.process_rss_bytes > 0,
                "CPU-only residency_report() reports zero GPU/mmap bytes and exact live host + Engram bytes + RSS");

      const auto est = backend.admission_estimate(65536, 1);
      const auto est_batch2 = backend.admission_estimate(4096, 2);
      const auto est_free_batch2 = ds::make_deepseek_admission_estimate(verified_a, prof_a, 4096, 2);
      const auto est_huge = backend.admission_estimate(2000000, 1);
      auto prof_tight = prof_a;
      prof_tight.vram_budget_bytes = 1024;
      const auto est_tight = ds::make_deepseek_admission_estimate(verified_a, prof_tight, 65536, 1);
      const auto raw_rep = ds::estimate_residency(
          verified_a, prof_a.vram_budget_bytes, prof_a.kv_workspace_reserve_bytes);
      const std::uint64_t exp_dev =
          raw_rep.vram_fixed_dense.bytes + raw_rep.vram_hot_routed_experts.bytes +
          raw_rep.vram_kv_workspace_reserve.bytes;
      ck.expect(est.required_device_bytes == exp_dev &&
                    est.required_mmap_bytes == (34ULL * 100ULL + 34ULL * 120ULL) &&
                    est.fits_current_budget && !est_huge.fits_current_budget &&
                    !est_tight.fits_current_budget &&
                    !est_batch2.fits_current_budget && !est_free_batch2.fits_current_budget,
                "admission_estimate() exposes projected tiered VRAM/mmap requirements and rejects unsupported max_batch=2, ctx, or tight VRAM");
    }

    // Quiescent reset_session() & exclusive slot ownership lifecycle (no stolen lease across A->reset->B->A-release->C).
    {
      ck.expect(!backend.can_admit_slot(1, 1), "can_admit_slot is false while A holds slot 0");
      ck.expect(backend.acquire_session(0) == nullptr,
                "second acquire_session(0) while A holds slot 0 returns nullptr");
      ck.expect(backend.acquire_session(-1) == nullptr && backend.acquire_session(1) == nullptr,
                "out-of-bounds acquire_session returns nullptr");

      bool reset_threw = false;
      try {
        backend.reset_session();
      } catch (const std::logic_error&) {
        reset_threw = true;
      }
      ck.expect(reset_threw && !backend.can_admit_slot(1, 1) &&
                    sess->committed_tokens().size() == 2 &&
                    backend.acquire_session(0) == nullptr,
                "reset_session() throws std::logic_error while slot 0 is occupied and preserves A's lease and state");

      backend.release_session(0);
      backend.reset_session();
      const auto rep_cleared = backend.residency_report();
      const std::size_t expected_base_engram = sess->engram_session().allocated_bytes();
      ck.expect(expected_base_engram > 0 &&
                    rep_cleared.host_ram_bytes == expected_base_engram &&
                    sess->state_bytes() == expected_base_engram &&
                    sess->committed_tokens().empty() &&
                    rep_cleared.device_bytes == 0 && rep_cleared.mmap_bytes == 0,
                "quiescent reset_session() frees turn buffers and honestly reports remaining static Engram owned bytes");

      auto* sess_b = dynamic_cast<ds::DeepSeekSession*>(backend.acquire_session(0));
      ck.expect(sess_b == sess && sess_b->committed_tokens().empty(),
                "B acquires quiescent reset slot 0");
      ck.expect(backend.acquire_session(0) == nullptr,
                "C cannot acquire slot 0 while B holds it");
      backend.release_session(0);
    }

    // Retained session-buffer capacity accounting: 1x64 chunk vs 64x1 steps, 1x65 vs 65x1 vector growth, and concurrent polling.
    {
      ds::DeepSeekHostBackend b_chunk(verified_a, rt_ok, prof_a);
      ds::DeepSeekHostBackend b_step(verified_a, rt_ok, prof_a);
      auto* s_chunk = dynamic_cast<ds::DeepSeekSession*>(b_chunk.acquire_session(0));
      auto* s_step = dynamic_cast<ds::DeepSeekSession*>(b_step.acquire_session(0));
      const std::size_t static_engram = s_chunk->engram_session().allocated_bytes();

      std::vector<int32_t> tok64(64);
      std::vector<uint8_t> mask64(64, 1U);
      for (std::size_t i = 0; i < 64; ++i) {
        tok64[i] = static_cast<int32_t>(i % 128);
        if (i == 17) mask64[i] = 0U;
      }

      ck.expect(s_chunk->commit_tokens(tok64, mask64, nullptr, &err),
                "commit 64 tokens in one chunk");
      for (std::size_t i = 0; i < 64; ++i) {
        ck.expect(s_step->commit_tokens(std::span<const int32_t>(&tok64[i], 1),
                                        std::span<const uint8_t>(&mask64[i], 1), nullptr, &err),
                  "commit 1-token step");
      }
      const std::size_t min_expected = static_engram + 64 * 2 * (sizeof(int32_t) + sizeof(uint8_t));
      const std::size_t chunk_bytes = s_chunk->state_bytes();
      ck.expect(chunk_bytes == s_step->state_bytes() &&
                    chunk_bytes == min_expected &&
                    b_chunk.residency_report().host_ram_bytes == chunk_bytes &&
                    b_step.residency_report().host_ram_bytes == chunk_bytes,
                "1x64 chunk and 64x1 steps yield identical retained session-buffer capacity (1992 B)");

      // Clarified vector capacity growth at 65 tokens (2002 B single append vs 2632 B single-token appends).
      {
        ds::DeepSeekHostBackend b_c65(verified_a, rt_ok, prof_a);
        ds::DeepSeekHostBackend b_s65(verified_a, rt_ok, prof_a);
        auto* s_c65 = dynamic_cast<ds::DeepSeekSession*>(b_c65.acquire_session(0));
        auto* s_s65 = dynamic_cast<ds::DeepSeekSession*>(b_s65.acquire_session(0));
        std::vector<int32_t> tok65(65, 1);
        std::vector<uint8_t> mask65(65, 1U);
        ck.expect(s_c65->commit_tokens(tok65, mask65, nullptr, &err), "commit 65 tokens in one append");
        for (std::size_t i = 0; i < 65; ++i) {
          ck.expect(s_s65->commit_tokens(std::span<const int32_t>(&tok65[i], 1),
                                         std::span<const uint8_t>(&mask65[i], 1), nullptr, &err),
                    "commit 65th 1-token step");
        }
        const std::size_t bytes_c65 = s_c65->state_bytes();
        const std::size_t bytes_s65 = s_s65->state_bytes();
        ck.expect(bytes_c65 > chunk_bytes && bytes_s65 > bytes_c65 &&
                      bytes_c65 == static_engram + 65 * 2 * (sizeof(int32_t) + sizeof(uint8_t)) &&
                      bytes_s65 >= static_engram + 128 * 2 * (sizeof(int32_t) + sizeof(uint8_t)),
                  "65 tokens reflect retained vector buffer allocation growth (2002 vs 2632 B)");
        b_c65.release_session(0);
        b_s65.release_session(0);
      }

      b_chunk.release_session(0);
      b_chunk.reset_session();
      const std::size_t post_reset_engram = s_chunk->engram_session().allocated_bytes();
      ck.expect(s_chunk->state_bytes() == post_reset_engram && post_reset_engram > 0 &&
                    post_reset_engram < chunk_bytes &&
                    b_chunk.residency_report().host_ram_bytes == post_reset_engram,
                "post-reset state_bytes() returns to retained static Engram table baseline (< pre-reset)");

      // Concurrent telemetry reader while borrower mutates session on b_chunk.
      auto* borrower = dynamic_cast<ds::DeepSeekSession*>(b_chunk.acquire_session(0));
      ck.expect(borrower != nullptr, "acquire borrower slot for concurrent telemetry test");
      std::atomic<bool> done{false};
      std::atomic<bool> bad_sample{false};
      std::thread reader([&]() {
        while (!done.load(std::memory_order_acquire)) {
          const auto rep = b_chunk.residency_report();
          if (rep.device_bytes != 0 || rep.weights_device_bytes != 0 ||
              rep.mmap_bytes != 0 || rep.host_ram_bytes < post_reset_engram) {
            bad_sample.store(true, std::memory_order_release);
          }
        }
      });
      for (int iter = 0; iter < 150; ++iter) {
        (void)borrower->commit_tokens(std::span<const int32_t>(tok64.data(), 16),
                                      std::span<const uint8_t>(mask64.data(), 16), nullptr, &err);
        (void)borrower->save_checkpoint();
        (void)borrower->commit_tokens(std::span<const int32_t>(tok64.data() + 16, 16),
                                      std::span<const uint8_t>(mask64.data() + 16, 16), nullptr, &err);
        borrower->truncate(16);
        borrower->reset();
      }
      done.store(true, std::memory_order_release);
      reader.join();
      b_chunk.release_session(0);
      ck.expect(!bad_sample.load(std::memory_order_acquire),
                "concurrent residency_report() polling sees consistent race-free telemetry");
    }

    // max_ctx commit enforcement on both single-step overflow and multi-token chunk overflow.
    {
      im::RuntimeOptions rt_cap = rt_ok;
      rt_cap.max_ctx = 4;
      rt_cap.prefill_chunk = 4;
      ds::DeepSeekHostBackend capped_backend(verified_a, rt_cap, prof_a);
      auto* cap_sess = dynamic_cast<ds::DeepSeekSession*>(capped_backend.acquire_session(0));
      ck.expect(cap_sess != nullptr && cap_sess->max_ctx() == 4,
                "DeepSeekSession tracks configured max_ctx == 4");

      const std::vector<int32_t> four = {10, 20, 30, 40};
      const bool ok_four = cap_sess->commit_tokens(four, {}, nullptr, &err);
      ck.expect(ok_four && cap_sess->committed_tokens().size() == 4 &&
                    cap_sess->committed_token_mask().size() == 4 &&
                    cap_sess->engram_session().position() == 4,
                "commit up to max_ctx=4 succeeds: " + err);

      std::vector<int64_t> sentinel_hashes = {-777};
      const std::vector<int32_t> fifth = {50};
      const bool ok_fifth = cap_sess->commit_tokens(fifth, {}, &sentinel_hashes, &err);
      ck.expect(!ok_fifth && !err.empty() &&
                    cap_sess->committed_tokens().size() == 4 &&
                    cap_sess->committed_token_mask().size() == 4 &&
                    cap_sess->engram_session().position() == 4 &&
                    sentinel_hashes == std::vector<int64_t>{-777},
                "5th token exceeding max_ctx=4 fails atomically before any token/mask/Engram mutation");

      auto standalone = capped_backend.create_session();
      auto* stand_ds = dynamic_cast<ds::DeepSeekSession*>(standalone.get());
      const bool ok_two = stand_ds->commit_tokens(std::vector<int32_t>{10, 20}, {}, nullptr, &err);
      const bool ok_three = stand_ds->commit_tokens(std::vector<int32_t>{30, 40, 50},
                                                    std::vector<uint8_t>{1, 0, 1}, nullptr, &err);
      ck.expect(ok_two && !ok_three &&
                    stand_ds->committed_tokens().size() == 2 &&
                    stand_ds->committed_token_mask().size() == 2 &&
                    stand_ds->engram_session().position() == 2,
                "chunk commit 2+3 > max_ctx=4 rejects completely with zero partial mutation");
    }

    // BackendRegistry registration, find(), create(), and duplicate rejection.
    auto& reg = im::BackendRegistry::instance();
    reg.register_backend(im::BackendRegistration{
        im::ModelFamily::DeepSeekV4,
        "deepseek-v41-flash-test",
        [&](const im::RuntimeOptions& opts) {
          return std::make_unique<ds::DeepSeekHostBackend>(verified_a, opts, prof_a);
        },
    });
    const auto found = reg.find(im::ModelFamily::DeepSeekV4);
    const auto created = reg.create(im::ModelFamily::DeepSeekV4, rt_ok);
    ck.expect(found.has_value() && found->name == "deepseek-v41-flash-test" &&
                  created && created->model_id() == prof_a.model_id,
              "BackendRegistry find() and create() return registered DeepSeekHostBackend");

    bool dup_threw = false;
    try {
      reg.register_backend(im::BackendRegistration{
          im::ModelFamily::DeepSeekV4,
          "duplicate",
          [&](const im::RuntimeOptions& opts) {
            return std::make_unique<ds::DeepSeekHostBackend>(verified_a, opts, prof_a);
          },
      });
    } catch (const std::invalid_argument&) {
      dup_threw = true;
    }
    ck.expect(dup_threw, "BackendRegistry rejects duplicate ModelFamily::DeepSeekV4 registration");
  }

  fs::remove_all(tmp);
  return ck.finish("deepseek_backend_test");
}
