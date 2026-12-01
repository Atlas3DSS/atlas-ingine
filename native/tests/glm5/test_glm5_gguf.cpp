#include "common/home_path.h"
#include "glm5/glm5_gguf.h"
#include "glm5/glm5_config.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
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

template <typename Fn>
void expect_throw(Fn&& fn, const std::string& msg) {
  ++g_checks;
  try {
    fn();
    ++g_failures;
    std::cerr << "FAIL (expected throw): " << msg << "\n";
  } catch (const std::exception&) {
  }
}

struct TensorDef {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::vector<float> vals;
};

struct MetaKv {
  enum class Kind { Str, U16, U32, I32 };
  std::string key;
  Kind kind;
  std::string s;
  std::int64_t n = 0;
};

void write_custom_gguf(const std::filesystem::path& path, const std::vector<MetaKv>& kvs,
                       const std::vector<TensorDef>& ts) {
  auto put_u16 = [](std::vector<std::uint8_t>& b, std::uint16_t v) {
    const std::size_t off = b.size();
    b.resize(off + 2);
    std::memcpy(b.data() + off, &v, 2);
  };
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
  auto put_str = [&](std::vector<std::uint8_t>& b, std::string_view sv) {
    put_u64(b, sv.size());
    b.insert(b.end(), sv.begin(), sv.end());
  };

  std::vector<std::uint8_t> hdr;
  put_u32(hdr, 0x46554747u);  // GGUF
  put_u32(hdr, 3);
  put_u64(hdr, ts.size());
  put_u64(hdr, kvs.size());
  for (const auto& kv : kvs) {
    put_str(hdr, kv.key);
    switch (kv.kind) {
      case MetaKv::Kind::Str:
        put_u32(hdr, 8);
        put_str(hdr, kv.s);
        break;
      case MetaKv::Kind::U16:
        put_u32(hdr, 2);
        put_u16(hdr, static_cast<std::uint16_t>(kv.n));
        break;
      case MetaKv::Kind::U32:
        put_u32(hdr, 4);
        put_u32(hdr, static_cast<std::uint32_t>(kv.n));
        break;
      case MetaKv::Kind::I32:
        put_u32(hdr, 5);
        put_i32(hdr, static_cast<std::int32_t>(kv.n));
        break;
    }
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
    if (nbytes > 0) std::memcpy(payload.data() + old_sz, t.vals.data(), nbytes);
    const std::size_t pad = (32 - (payload.size() % 32)) % 32;
    payload.resize(payload.size() + pad, 0);
    data_off = payload.size();
  }
  const std::size_t hdr_pad = (32 - (hdr.size() % 32)) % 32;
  hdr.resize(hdr.size() + hdr_pad, 0);

  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

std::vector<MetaKv> base_meta(std::string arch, std::string name, std::int64_t split_no, std::int64_t split_count,
                              std::optional<std::int64_t> total_tensors) {
  std::vector<MetaKv> kvs = {
      {"general.architecture", MetaKv::Kind::Str, std::move(arch), 0},
      {"general.name", MetaKv::Kind::Str, std::move(name), 0},
      {"general.alignment", MetaKv::Kind::U32, {}, 32},
      {"split.no", MetaKv::Kind::U16, {}, split_no},
      {"split.count", MetaKv::Kind::U16, {}, split_count},
  };
  if (total_tensors.has_value()) {
    kvs.push_back({"split.tensors.count", MetaKv::Kind::I32, {}, *total_tensors});
  }
  return kvs;
}

void write_valid_two_shard_set(const std::filesystem::path& dir, std::string_view stem) {
  const auto p1 = dir / (std::string(stem) + "-00001-of-00002.gguf");
  const auto p2 = dir / (std::string(stem) + "-00002-of-00002.gguf");
  write_custom_gguf(p1, base_meta("glm5-next", "unit-test", 0, 2, 2),
                    {{"t0.weight", {4}, {1.0f, 2.0f, 3.0f, 4.0f}}});
  write_custom_gguf(p2, base_meta("glm5-next", "unit-test", 1, 2, 2),
                    {{"t1.weight", {4}, {5.0f, 6.0f, 7.0f, 8.0f}}});
}

void flip_byte_at(const std::filesystem::path& path, std::uint64_t abs_offset) {
  std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
  f.seekg(static_cast<std::streamoff>(abs_offset), std::ios::beg);
  char b = 0;
  f.read(&b, 1);
  b ^= 0x01;
  f.seekp(static_cast<std::streamoff>(abs_offset), std::ios::beg);
  f.write(&b, 1);
  f.flush();
}

void flip_last_byte(const std::filesystem::path& path) {
  flip_byte_at(path, std::filesystem::file_size(path) - 1);
}

struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(std::string_view suffix)
      : dir(std::filesystem::temp_directory_path() /
            ("ingine_" + std::string(suffix) + "_" + std::to_string(static_cast<long>(::getpid())))) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
  }
  ~TempDirGuard() { std::filesystem::remove_all(dir); }
};

}  // namespace

int main() {
  // 1. Valid 2-shard discovery (dir and shard path), shard_index assignment, split metadata, and SHA-256 verification.
  {
    TempDirGuard tg("glm5_gguf_valid");
    write_valid_two_shard_set(tg.dir, "primary");

    const auto by_dir = Glm5GgufSet::discover_shards(tg.dir);
    const auto by_file = Glm5GgufSet::discover_shards(tg.dir / "primary-00002-of-00002.gguf");
    check(by_dir.size() == 2 && by_dir == by_file, "discover_shards(dir) == discover_shards(shard2) ordered 1..2");
    check(by_dir[0].filename() == "primary-00001-of-00002.gguf" &&
              by_dir[1].filename() == "primary-00002-of-00002.gguf",
          "discovered shards strictly ordered 00001 then 00002");

    Glm5GgufSet set(tg.dir);
    check(set.shards().size() == 2 && set.tensor_count() == 2, "valid 2-shard set loaded cleanly");
    check(set.at_tensor("t0.weight").shard_index == 0 && set.at_tensor("t1.weight").shard_index == 1,
          "Glm5GgufTensor::shard_index tracks exact shard ownership");
    check(set.read_f32("t0.weight") == std::vector<float>({1.0f, 2.0f, 3.0f, 4.0f}), "read_f32 shard 0 exact");
    check(set.read_f32("t1.weight") == std::vector<float>({5.0f, 6.0f, 7.0f, 8.0f}), "read_f32 shard 1 exact");

    const auto digests = set.compute_shard_digests();
    check(digests.size() == 2 && is_nonzero_sha256(digests[0].sha256) && is_nonzero_sha256(digests[1].sha256),
          "per-file SHA-256 computed via open fds");
    check(digests[0].sha256 == sha256_file(tg.dir / "primary-00001-of-00002.gguf"),
          "open-fd SHA-256 matches sha256_file");

    std::map<std::string, std::array<std::uint8_t, 32>> expected;
    std::map<std::string, std::string> expected_hex;
    for (const auto& d : digests) {
      expected[d.filename] = d.sha256;
      expected_hex[d.filename] = sha256_to_hex(d.sha256);
    }
    const auto msha = set.verify_digests(expected);
    check(is_nonzero_sha256(msha) && msha == set.compute_manifest_sha256() &&
              msha == set.verify_digests_hex(expected_hex),
          "verify_digests and verify_digests_hex produce deterministic manifest SHA-256");

    std::array<std::uint8_t, 32> opened_msha{};
    Glm5GgufSet verified_set = Glm5GgufSet::open_verified(tg.dir, expected, &opened_msha);
    check(opened_msha == msha && verified_set.tensor_count() == 2, "open_verified succeeds on matching digests");
  }

  // 2. Reject mixed stems in directory (`primary-00001-of-00002.gguf` + `variant-00002-of-00002.gguf`).
  {
    TempDirGuard tg("glm5_gguf_mixed_stem");
    const auto p1 = tg.dir / "primary-00001-of-00002.gguf";
    const auto p2 = tg.dir / "variant-00002-of-00002.gguf";
    write_custom_gguf(p1, base_meta("glm5-next", "unit-test", 0, 2, 2), {{"t0.weight", {4}, {1, 2, 3, 4}}});
    write_custom_gguf(p2, base_meta("glm5-next", "unit-test", 1, 2, 2), {{"t1.weight", {4}, {5, 6, 7, 8}}});

    expect_throw([&] { (void)Glm5GgufSet::discover_shards(tg.dir); },
                 "discover_shards(dir) rejects mixed shard stems (primary vs variant)");
    expect_throw([&] { Glm5GgufSet s(tg.dir); }, "Glm5GgufSet(dir) rejects mixed shard stems");
    expect_throw([&] { (void)Glm5GgufSet::discover_shards(p1); },
                 "discover_shards(primary-00001) does not accept variant-00002 as sibling");
    expect_throw([&] { Glm5GgufSet s(std::vector<std::filesystem::path>{p1, p2}); },
                 "Glm5GgufSet(vector) rejects mixed stems even with matching headers");
  }

  // 3. Reject mixed plain+sharded, duplicate shard, non-contiguous/zero-indexed/incomplete/out-of-order sets.
  {
    TempDirGuard tg("glm5_gguf_layout_bad");
    write_valid_two_shard_set(tg.dir, "model");
    write_custom_gguf(tg.dir / "extra.gguf", {{"general.architecture", MetaKv::Kind::Str, "glm5-next", 0}},
                      {{"x", {4}, {0, 0, 0, 0}}});
    expect_throw([&] { (void)Glm5GgufSet::discover_shards(tg.dir); },
                 "discover_shards(dir) rejects mixed sharded and standalone GGUF");
    std::filesystem::remove(tg.dir / "extra.gguf");

    // Out-of-order vector ctor rejected
    expect_throw([&] {
      Glm5GgufSet s(std::vector<std::filesystem::path>{tg.dir / "model-00002-of-00002.gguf",
                                                      tg.dir / "model-00001-of-00002.gguf"});
    }, "Glm5GgufSet(vector) rejects out-of-order shard list");

    // Duplicate path rejected
    expect_throw([&] {
      Glm5GgufSet s(std::vector<std::filesystem::path>{tg.dir / "model-00001-of-00002.gguf",
                                                      tg.dir / "model-00001-of-00002.gguf"});
    }, "Glm5GgufSet(vector) rejects duplicate shard path");

    // Zero-indexed filename rejected
    TempDirGuard tg0("glm5_gguf_zero_idx");
    write_custom_gguf(tg0.dir / "bad-00000-of-00002.gguf", base_meta("glm5-next", "u", 0, 2, 1),
                      {{"t0", {4}, {0, 0, 0, 0}}});
    expect_throw([&] { (void)Glm5GgufSet::discover_shards(tg0.dir); },
                 "discover_shards rejects 00000-of-00002 zero-based shard filename");

    // Missing middle shard (gap: 00001 + 00003 of 00003)
    TempDirGuard tggap("glm5_gguf_gap");
    write_custom_gguf(tggap.dir / "gap-00001-of-00003.gguf", base_meta("glm5-next", "u", 0, 3, 2),
                      {{"t0", {4}, {0, 0, 0, 0}}});
    write_custom_gguf(tggap.dir / "gap-00003-of-00003.gguf", base_meta("glm5-next", "u", 2, 3, 2),
                      {{"t2", {4}, {0, 0, 0, 0}}});
    expect_throw([&] { (void)Glm5GgufSet::discover_shards(tggap.dir); },
                 "discover_shards rejects incomplete non-contiguous shard set");
  }

  // 4. Reject bad split.* header metadata, renamed orphan shards, and cross-shard arch mismatch.
  {
    TempDirGuard tg("glm5_gguf_split_meta");
    const auto p1 = tg.dir / "m-00001-of-00002.gguf";
    const auto p2 = tg.dir / "m-00002-of-00002.gguf";

    // Wrong split.no on shard 1 (0 instead of 1)
    write_custom_gguf(p1, base_meta("glm5-next", "u", 0, 2, 2), {{"t0", {4}, {1, 2, 3, 4}}});
    write_custom_gguf(p2, base_meta("glm5-next", "u", 0, 2, 2), {{"t1", {4}, {5, 6, 7, 8}}});
    expect_throw([&] { Glm5GgufSet s(tg.dir); }, "reject duplicate/wrong split.no in header");

    // Wrong split.tensors.count
    write_custom_gguf(p2, base_meta("glm5-next", "u", 1, 2, 2), {{"t1", {4}, {5, 6, 7, 8}}});
    write_custom_gguf(p1, base_meta("glm5-next", "u", 0, 2, 99), {{"t0", {4}, {1, 2, 3, 4}}});
    expect_throw([&] { Glm5GgufSet s(tg.dir); }, "reject split.tensors.count mismatch vs indexed tensors");

    // Cross-shard general.architecture mismatch
    write_custom_gguf(p1, base_meta("glm5-next", "u", 0, 2, 2), {{"t0", {4}, {1, 2, 3, 4}}});
    write_custom_gguf(p2, base_meta("qwen3", "u", 1, 2, 2), {{"t1", {4}, {5, 6, 7, 8}}});
    expect_throw([&] { Glm5GgufSet s(tg.dir); }, "reject cross-shard general.architecture mismatch");

    // Renamed orphan multi-shard file passed as single standalone file
    const auto orphan = tg.dir / "renamed_standalone.gguf";
    write_custom_gguf(orphan, base_meta("glm5-next", "u", 1, 2, 2), {{"t1", {4}, {5, 6, 7, 8}}});
    expect_throw([&] { Glm5GgufSet s(orphan); }, "reject renamed orphan shard with split.count=2");
  }

  // 5. Replaced / 1-byte tampered shard, zero digest, and manifest key mismatches must fail closed.
  {
    TempDirGuard tg("glm5_gguf_tamper");
    write_valid_two_shard_set(tg.dir, "verified");
    std::map<std::string, std::array<std::uint8_t, 32>> expected;
    {
      Glm5GgufSet s(tg.dir);
      for (const auto& d : s.compute_shard_digests()) expected[d.filename] = d.sha256;
    }

    // Tamper 1 payload byte in shard 2 (valid GGUF headers/sizes remain valid!)
    flip_last_byte(tg.dir / "verified-00002-of-00002.gguf");
    expect_throw([&] { (void)Glm5GgufSet::open_verified(tg.dir, expected); },
                 "open_verified rejects 1-byte tampered/replaced shard");

    // Reject all-zero expected digest
    auto zero_map = expected;
    zero_map["verified-00001-of-00002.gguf"] = {};
    expect_throw([&] { (void)Glm5GgufSet::open_verified(tg.dir, zero_map); },
                 "verify_digests rejects all-zero expected SHA-256");

    // Reject incomplete expected map
    auto partial_map = expected;
    partial_map.erase("verified-00002-of-00002.gguf");
    expect_throw([&] { (void)Glm5GgufSet::open_verified(tg.dir, partial_map); },
                 "verify_digests rejects incomplete digest map");
  }

  // 6. Verify single-shard Project Maya glm5-synth.gguf opens and passes SHA-256 verification.
  {
    std::filesystem::path maya_dir = ingine::test::home_path("dev_genius/engines/atlas-v6-refs/project-maya");
    const char* env = std::getenv("GLM5_MAYA_DIR");
    const bool env_set = (env != nullptr && *env != '\0');
    if (env_set) maya_dir = env;
    const std::filesystem::path synth = maya_dir / "data" / "glm5-synth.gguf";
    if (env_set) {
      check(std::filesystem::is_regular_file(synth), "glm5-synth.gguf exists");
    } else if (!std::filesystem::is_regular_file(synth)) {
      std::printf("[skip] external glm5-synth.gguf not installed; skipping Project Maya single-shard check\n");
    }
    if (std::filesystem::is_regular_file(synth)) {
      const auto file_sha = sha256_file(synth);
      std::array<std::uint8_t, 32> manifest_sha{};
      const Glm5GgufSet set = Glm5GgufSet::open_verified(
          synth, {{"glm5-synth.gguf", file_sha}}, &manifest_sha);
      check(set.shards().size() == 1 && is_nonzero_sha256(manifest_sha),
            "glm5-synth.gguf passes single-shard verified open");

      // 7. Regression (att-6452c8cb): writable temporary copy of Maya glm5-synth.gguf mutated in-place
      // must fail closed on open sets (verify_digests, read_raw/read_f32, read_range, cache reuse)
      // and on fresh sets before reusing or returning changed weights.
      TempDirGuard tg("glm5_maya_inplace_mut");
      const std::filesystem::path tmp_copy = tg.dir / "glm5-synth.gguf";
      std::filesystem::copy_file(synth, tmp_copy, std::filesystem::copy_options::overwrite_existing);
      const std::map<std::string, std::array<std::uint8_t, 32>> expected{{"glm5-synth.gguf", file_sha}};

      Glm5GgufSet set_read = Glm5GgufSet::open_verified(tmp_copy, expected);
      Glm5GgufSet set_range = Glm5GgufSet::open_verified(tmp_copy, expected);
      Glm5GgufSet set_verify = Glm5GgufSet::open_verified(tmp_copy, expected);

      const Glm5Config cfg = Glm5Config::from_gguf_metadata(set_read.metadata());
      const Glm5VerifiedCheckpoint cp = Glm5VerifiedCheckpoint::from_gguf_set(set_read, expected);
      Glm5CacheProfile prof;
      prof.max_ctx = 4096;
      prof.prefill_chunk = 8;
      prof.act_dtype = Glm5ActDtype::FP32;
      prof.kv_format = Glm5KvFormat::BF16;
      prof.indexer_format = Glm5IndexerFormat::FP32;
      prof.kda_state_dtype = Glm5KdaStateDtype::FP32;
      prof.runtime_profile = "cpu-ref-fp64-v1";
      const Glm5CacheIdentity id = Glm5CacheIdentity::from_config(cfg, cp, prof);
      const std::vector<std::int32_t> cached_toks = {1, 2, 3, 4};
      const std::vector<std::int32_t> ext_toks = {1, 2, 3, 4, 5};
      const Glm5PrefixSnapshotMeta snap = make_prefix_snapshot_meta(id, cached_toks, false);

      check(!set_read.read_f32("token_embd.weight").empty(), "baseline read_f32 succeeds before mutation");
      check(is_nonzero_sha256(set_read.verify_digests(expected)), "baseline verify_digests succeeds before mutation");
      check(glm5_can_reuse_prefix(snap, id, set_read, ext_toks),
            "baseline open verified set permits matching prefix reuse");
      check(!glm5_can_reuse_resident_prefix(snap, id, ext_toks),
            "disk-backed GGUF identity fails closed in resident-only metadata helper even when clean");

      const std::uint64_t tok_abs_off =
          set_read.shards()[0].data_start() + set_read.at_tensor("token_embd.weight").offset;
      flip_byte_at(tmp_copy, tok_abs_off);

      expect_throw([&] { (void)set_read.read_raw("token_embd.weight"); },
                   "open verified set rejects read_raw on in-place mutated Maya GGUF");
      expect_throw([&] { (void)set_read.read_f32("token_embd.weight"); },
                   "open verified set rejects read_f32 after in-place Maya GGUF mutation");
      check(set_read.is_mutated() && !set_read.is_verified(),
            "mutated open set marks is_mutated=true and is_verified=false");

      // Finding 3 (att-a47c6f17): read_range on an already-invalidated shard must still zero dst before throwing.
      std::array<std::uint8_t, 16> already_bad_dst{};
      already_bad_dst.fill(0xA5u);
      expect_throw(
          [&] { set_read.shards()[0].read_range(tok_abs_off, already_bad_dst.size(), already_bad_dst.data()); },
          "read_range on already-invalidated shard throws");
      check(std::all_of(already_bad_dst.begin(), already_bad_dst.end(), [](std::uint8_t b) { return b == 0; }),
            "read_range on already-invalidated shard zeroes destination buffer");
      expect_throw([&] { set_read.shards()[0].read_range(tok_abs_off, 16, nullptr); },
                   "read_range rejects null destination for non-zero byte count");

      std::array<std::uint8_t, 16> range_dst{};
      range_dst.fill(0x5Au);
      expect_throw([&] { set_range.shards()[0].read_range(tok_abs_off, range_dst.size(), range_dst.data()); },
                   "open verified shard rejects read_range on in-place mutated Maya GGUF");
      check(std::all_of(range_dst.begin(), range_dst.end(), [](std::uint8_t b) { return b == 0; }),
            "failed read_range zeroes destination buffer");

      expect_throw([&] { (void)set_verify.verify_digests(expected); },
                   "open verified set rejects prior digest in verify_digests after in-place Maya GGUF mutation");
      expect_throw([&] { (void)Glm5VerifiedCheckpoint::from_gguf_set(set_verify, expected); },
                   "Glm5VerifiedCheckpoint::from_gguf_set rejects mutated open Maya GGUF");
      expect_throw([&] { (void)set_verify.revalidate_verified(); },
                   "revalidate_verified rejects mutated open Maya GGUF");
      check(!glm5_can_reuse_prefix(snap, id, set_verify, ext_toks),
            "prefix reuse fails closed against mutated open Maya GGUF");
      check(!glm5_can_reuse_resident_prefix(snap, id, ext_toks),
            "disk-backed GGUF identity stays blocked in resident-only helper after mutation");
      expect_throw([&] { (void)set_verify.read_f32("token_embd.weight"); },
                   "mutated open Maya GGUF blocks subsequent weight reads");

      expect_throw([&] { (void)Glm5GgufSet::open_verified(tmp_copy, expected); },
                   "fresh open_verified rejects mutated Maya GGUF");
    }
  }

  // 8. Multi-shard in-place update, atomic rename replace, truncate, header tamper, and wrong-expected non-corruption.
  {
    TempDirGuard tg("glm5_gguf_open_guards");
    write_valid_two_shard_set(tg.dir, "guard");
    const auto p1 = tg.dir / "guard-00001-of-00002.gguf";
    const auto p2 = tg.dir / "guard-00002-of-00002.gguf";
    std::map<std::string, std::array<std::uint8_t, 32>> expected;
    {
      Glm5GgufSet tmp(tg.dir);
      for (const auto& d : tmp.compute_shard_digests()) expected[d.filename] = d.sha256;
    }

    Glm5GgufSet set = Glm5GgufSet::open_verified(tg.dir, expected);
    auto wrong_expected = expected;
    wrong_expected["guard-00001-of-00002.gguf"][0] ^= 0xffu;
    expect_throw([&] { (void)set.verify_digests(wrong_expected); },
                 "verify_digests with wrong expected digest throws");
    check(!set.is_mutated() && set.is_verified(),
          "wrong expected digest does not falsely mark unmutated open set mutated");
    check(is_nonzero_sha256(set.verify_digests(expected)),
          "unmutated open set still verifies against correct expected digest afterwards");

    // In-place tensor mutation on shard 2 invalidates the whole set (including sibling shard reads).
    const std::uint64_t t1_off = set.shards()[1].data_start() + set.at_tensor("t1.weight").offset;
    flip_byte_at(p2, t1_off);
    expect_throw([&] { (void)set.verify_digests(expected); }, "2-shard open set rejects in-place shard 2 mutation");
    expect_throw([&] { (void)set.read_f32("t1.weight"); }, "2-shard open set rejects read of mutated shard 2 tensor");
    expect_throw([&] { (void)set.read_f32("t0.weight"); },
                 "2-shard open set rejects sibling shard 1 read after shard 2 mutation");

    // Atomic rename replacement while open.
    TempDirGuard tg_rep("glm5_gguf_rename_rep");
    write_valid_two_shard_set(tg_rep.dir, "rep");
    const auto rp2 = tg_rep.dir / "rep-00002-of-00002.gguf";
    std::map<std::string, std::array<std::uint8_t, 32>> rep_expected;
    {
      Glm5GgufSet tmp(tg_rep.dir);
      for (const auto& d : tmp.compute_shard_digests()) rep_expected[d.filename] = d.sha256;
    }
    Glm5GgufSet set_rep = Glm5GgufSet::open_verified(tg_rep.dir, rep_expected);
    const auto rp2_new = tg_rep.dir / "rep-00002-new.tmp";
    write_custom_gguf(rp2_new, base_meta("glm5-next", "unit-test", 1, 2, 2),
                      {{"t1.weight", {4}, {5.0f, 6.0f, 7.0f, 9.0f}}});
    std::filesystem::rename(rp2_new, rp2);
    expect_throw([&] { (void)set_rep.verify_digests(rep_expected); },
                 "open set rejects atomic rename replacement in verify_digests");
    expect_throw([&] { (void)set_rep.read_f32("t1.weight"); },
                 "open set rejects read_f32 after atomic rename replacement");

    // Truncation while open.
    TempDirGuard tg_trunc("glm5_gguf_trunc");
    write_valid_two_shard_set(tg_trunc.dir, "trunc");
    const auto tp2 = tg_trunc.dir / "trunc-00002-of-00002.gguf";
    std::map<std::string, std::array<std::uint8_t, 32>> trunc_expected;
    {
      Glm5GgufSet tmp(tg_trunc.dir);
      for (const auto& d : tmp.compute_shard_digests()) trunc_expected[d.filename] = d.sha256;
    }
    Glm5GgufSet set_trunc_v = Glm5GgufSet::open_verified(tg_trunc.dir, trunc_expected);
    Glm5GgufSet set_trunc_r = Glm5GgufSet::open_verified(tg_trunc.dir, trunc_expected);
    std::filesystem::resize_file(tp2, std::filesystem::file_size(tp2) - 4);
    expect_throw([&] { (void)set_trunc_v.verify_digests(trunc_expected); },
                 "open set rejects truncated shard in verify_digests");
    expect_throw([&] { (void)set_trunc_r.read_f32("t1.weight"); },
                 "open set rejects read_f32 after shard truncation");

    // In-place header mutation while open.
    TempDirGuard tg_hdr("glm5_gguf_hdr_mut");
    write_valid_two_shard_set(tg_hdr.dir, "hdr");
    const auto hp1 = tg_hdr.dir / "hdr-00001-of-00002.gguf";
    std::map<std::string, std::array<std::uint8_t, 32>> hdr_expected;
    {
      Glm5GgufSet tmp(tg_hdr.dir);
      for (const auto& d : tmp.compute_shard_digests()) hdr_expected[d.filename] = d.sha256;
    }
    Glm5GgufSet set_hdr = Glm5GgufSet::open_verified(tg_hdr.dir, hdr_expected);
    flip_byte_at(hp1, set_hdr.shards()[0].data_start() - 1);
    expect_throw([&] { (void)set_hdr.verify_digests(hdr_expected); },
                 "open set rejects in-place header modification");
  }

  // 9. FIPS 180-4 SHA-256 vectors + SHA-NI vs scalar parity across sizes & alignments.
  {
    struct Vec {
      std::string input;
      const char* hex;
    };
    const std::vector<Vec> vectors = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
        {"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
         "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"},
        {std::string(55, 'a'), "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"},
        {std::string(56, 'a'), "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"},
        {std::string(63, 'a'), "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"},
        {std::string(64, 'a'), "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"},
        {std::string(65, 'a'), "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"},
        {std::string(128, 'b'), "70ae1c5307f5250d5cb9e40742ba9613fcdf9b8d9eb6dd393330443b2d5effbd"},
    };
    for (const auto& v : vectors) {
      const auto got_fast = sha256_bytes(v.input.data(), v.input.size());
      const auto got_scalar = sha256_bytes_scalar(v.input.data(), v.input.size());
      check(sha256_to_hex(got_fast) == v.hex, "sha256_bytes matches FIPS 180-4 vector len=" + std::to_string(v.input.size()));
      check(got_fast == got_scalar, "sha256_bytes == sha256_bytes_scalar len=" + std::to_string(v.input.size()));
    }

    std::vector<std::uint8_t> big((2u << 20) + 73u);
    for (std::size_t i = 0; i < big.size(); ++i) {
      big[i] = static_cast<std::uint8_t>((i * 131u + 17u) ^ (i >> 7));
    }
    const std::vector<std::size_t> test_sizes = {0, 1, 15, 55, 56, 63, 64, 65, 119, 128, 129, 1024, 65536, 1048576, big.size() - 3};
    for (std::size_t off : {std::size_t(0), std::size_t(1), std::size_t(3)}) {
      for (std::size_t sz : test_sizes) {
        if (off + sz > big.size()) continue;
        check(sha256_bytes(big.data() + off, sz) == sha256_bytes_scalar(big.data() + off, sz),
              "sha256 parity off=" + std::to_string(off) + " sz=" + std::to_string(sz));
      }
    }
  }

  // 10. Multi-shard >4 MiB windowed parallel verification & verified_manifest_sha256 fail-closed checks.
  {
    TempDirGuard tg_win("glm5_gguf_windowed_parallel");
    const auto p1 = tg_win.dir / "win-00001-of-00002.gguf";
    const auto p2 = tg_win.dir / "win-00002-of-00002.gguf";
    // Shard 1 > 5 MiB (spans >= 5 x 1 MiB windows and 64 KiB chunks), Shard 2 > 4.2 MiB
    auto make_vals = [](std::size_t count, float base) {
      std::vector<float> v(count);
      for (std::size_t i = 0; i < count; ++i) v[i] = base + static_cast<float>((i % 251) * 0.125f);
      return v;
    };
    const std::vector<TensorDef> ts1 = {
        {"w0.weight", {450000}, make_vals(450000, 1.0f)},   // ~1.72 MiB
        {"w1.weight", {450000}, make_vals(450000, 2.0f)},   // ~1.72 MiB (crosses 1 MiB window boundary)
        {"w2.weight", {500000}, make_vals(500000, 3.0f)},   // ~1.91 MiB (crosses 3+ MiB boundary)
    };
    const std::vector<TensorDef> ts2 = {
        {"w3.weight", {550000}, make_vals(550000, 4.0f)},   // ~2.10 MiB
        {"w4.weight", {550000}, make_vals(550000, 5.0f)},   // ~2.10 MiB
    };
    write_custom_gguf(p1, base_meta("glm5-next", "window-test", 0, 2, 5), ts1);
    write_custom_gguf(p2, base_meta("glm5-next", "window-test", 1, 2, 5), ts2);

    std::map<std::string, std::array<std::uint8_t, 32>> expected;
    expected[p1.filename().string()] = sha256_file(p1);
    expected[p2.filename().string()] = sha256_file(p2);

    Glm5GgufSet set = Glm5GgufSet::open_verified(tg_win.dir, expected);
    const auto m1 = set.verified_manifest_sha256();
    const auto m2 = set.revalidate_verified();
    const auto m3 = set.compute_manifest_sha256();
    check(is_nonzero_sha256(m1) && m1 == m2 && m1 == m3,
          "windowed parallel verify_digests matches revalidate_verified and compute_manifest_sha256 bit-for-bit");

    const auto raw_w1 = set.read_raw("w1.weight");
    check(raw_w1.size() == ts1[1].vals.size() * sizeof(float), "read_raw on boundary-crossing verified tensor succeeds");
    std::vector<float> got_w3 = set.read_f32("w3.weight");
    check(got_w3 == ts2[0].vals, "read_f32 on shard 2 windowed-verified tensor matches exact payload");

    const std::uint64_t cross_rel = 65500;
    const auto raw_w0 = set.read_raw("w0.weight");
    std::array<std::uint8_t, 128> cross_buf{};
    set.shards()[0].read_range(set.shards()[0].data_start() + cross_rel, cross_buf.size(), cross_buf.data());
    check(std::memcmp(cross_buf.data(), raw_w0.data() + cross_rel, cross_buf.size()) == 0,
          "read_range across 64 KiB chunk boundary matches tensor payload byte-for-byte");

    // In-place mutation triggers fail-closed on verified_manifest_sha256() and verified_sha256() too.
    flip_byte_at(p2, set.shards()[1].data_start() + set.at_tensor("w4.weight").offset + 123);
    expect_throw([&] { (void)set.verified_manifest_sha256(); },
                 "verified_manifest_sha256 throws and invalidates after in-place mutation");
    expect_throw([&] { (void)set.shards()[1].verified_sha256(); },
                 "verified_sha256 rejects mutated shard");
    expect_throw([&] { (void)set.read_raw("w0.weight"); },
                 "sibling shard read fails closed after shard 2 invalidation");
  }

  std::printf("glm5_gguf: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
