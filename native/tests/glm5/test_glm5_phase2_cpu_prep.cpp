#include "common/home_path.h"
#include "glm5/glm5_backend.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_expert_profile.h"
#include "glm5/glm5_gate2_metrics.h"
#include "glm5/glm5_gguf.h"
#include "glm5/glm5_mmap.h"
#include "glm5/glm5_quant_cpu.h"
#include "glm5/glm5_ref_cpu.h"

#include <nlohmann/json.hpp>

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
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

void put_u16(std::vector<std::uint8_t>& b, std::uint16_t v) {
  b.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  b.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
}

void put_u32(std::vector<std::uint8_t>& b, std::uint32_t v) {
  b.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  b.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
  b.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
  b.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

void put_u64(std::vector<std::uint8_t>& b, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

void put_i32(std::vector<std::uint8_t>& b, std::int32_t v) { put_u32(b, static_cast<std::uint32_t>(v)); }

void put_f32(std::vector<std::uint8_t>& b, float v) {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  put_u32(b, u);
}

void put_str(std::vector<std::uint8_t>& b, std::string_view s) {
  put_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}

struct SimpleGgufKV {
  std::string key;
  std::vector<std::uint8_t> encoded;
};

struct SimpleGgufTensor {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t type_id = 0;
  std::vector<std::uint8_t> raw;
};

void write_gguf_file(const std::filesystem::path& path, const std::vector<SimpleGgufKV>& kvs,
                     const std::vector<SimpleGgufTensor>& ts, std::uint64_t align = 32) {
  std::vector<std::uint8_t> hdr;
  put_u32(hdr, 0x46554747u);
  put_u32(hdr, 3);
  put_u64(hdr, ts.size());
  put_u64(hdr, kvs.size());
  for (const auto& kv : kvs) {
    put_str(hdr, kv.key);
    hdr.insert(hdr.end(), kv.encoded.begin(), kv.encoded.end());
  }
  std::uint64_t data_off = 0;
  std::vector<std::uint64_t> rel_offs;
  rel_offs.reserve(ts.size());
  for (const auto& t : ts) {
    while ((data_off % align) != 0) ++data_off;
    rel_offs.push_back(data_off);
    put_str(hdr, t.name);
    put_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
    for (std::uint64_t d : t.dims) put_u64(hdr, d);
    put_u32(hdr, t.type_id);
    put_u64(hdr, data_off);
    data_off += t.raw.size();
  }
  while ((hdr.size() % align) != 0) hdr.push_back(0);
  const std::uint64_t hdr_size = hdr.size();
  std::vector<std::uint8_t> file_buf = std::move(hdr);
  file_buf.resize(static_cast<std::size_t>(hdr_size + data_off), 0);
  for (std::size_t i = 0; i < ts.size(); ++i) {
    if (!ts[i].raw.empty()) {
      std::memcpy(file_buf.data() + hdr_size + rel_offs[i], ts[i].raw.data(), ts[i].raw.size());
    }
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(file_buf.data()), static_cast<std::streamsize>(file_buf.size()));
  out.flush();
  if (!out) throw std::runtime_error("failed writing synthetic GGUF");
}

SimpleGgufKV kv_str(std::string k, std::string_view val) {
  std::vector<std::uint8_t> b;
  put_u32(b, 8);
  put_str(b, val);
  return {std::move(k), std::move(b)};
}

SimpleGgufKV kv_u32(std::string k, std::uint32_t val) {
  std::vector<std::uint8_t> b;
  put_u32(b, 4);
  put_u32(b, val);
  return {std::move(k), std::move(b)};
}

SimpleGgufKV kv_f32(std::string k, float val) {
  std::vector<std::uint8_t> b;
  put_u32(b, 6);
  put_f32(b, val);
  return {std::move(k), std::move(b)};
}

SimpleGgufKV kv_bool(std::string k, bool val) {
  std::vector<std::uint8_t> b;
  put_u32(b, 7);
  b.push_back(val ? 1 : 0);
  return {std::move(k), std::move(b)};
}

SimpleGgufKV kv_i32_arr(std::string k, const std::vector<std::int32_t>& vals) {
  std::vector<std::uint8_t> b;
  put_u32(b, 9);
  put_u32(b, 5);
  put_u64(b, vals.size());
  for (std::int32_t v : vals) put_i32(b, v);
  return {std::move(k), std::move(b)};
}

SimpleGgufKV kv_f32_arr(std::string k, const std::vector<float>& vals) {
  std::vector<std::uint8_t> b;
  put_u32(b, 9);
  put_u32(b, 6);
  put_u64(b, vals.size());
  for (float v : vals) put_f32(b, v);
  return {std::move(k), std::move(b)};
}

}  // namespace

int main(int argc, char** argv) {
  bool require_fixtures = false;
  std::filesystem::path maya_dir = ingine::test::home_path("dev_genius/engines/atlas-v6-refs/project-maya");
  if (const char* env = std::getenv("GLM5_MAYA_DIR"); env != nullptr && *env) maya_dir = env;
  if (const char* env = std::getenv("GLM5_REQUIRE_FIXTURES");
      env != nullptr && (std::string_view(env) == "1" || std::string_view(env) == "true")) {
    require_fixtures = true;
  }
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--require-fixtures") {
      require_fixtures = true;
    } else if (arg == "--maya-dir" && i + 1 < argc) {
      maya_dir = argv[++i];
    } else {
      std::fprintf(stderr, "Usage: %s [--require-fixtures] [--maya-dir DIR]\n", argv[0]);
      return 2;
    }
  }
  bool missing_real_fixtures = false;

  // 1. All 24 GGML quant formats + scalar codec checks.
  {
    const std::vector<std::uint32_t> all24 = {
        0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 42,
    };
    for (std::uint32_t id : all24) {
      check(glm5_quant_type_supported(id), "quant format supported id=" + std::to_string(id));
      const std::size_t qk = glm5_quant_block_elems(id);
      const std::size_t qb = glm5_quant_block_bytes(id);
      check(qk > 0 && qb > 0, "block geometry non-zero id=" + std::to_string(id));
      std::vector<std::uint8_t> raw(qb * 2, 0x15u);
      // Put unit FP16 (0x3C00) / F32 (1.0f) in standard header spots where applicable so outputs are finite non-zero.
      if (id == 0u) {
        for (int k = 0; k < 2; ++k) {
          float one = 1.25f;
          std::memcpy(raw.data() + k * 4, &one, 4);
        }
      } else if (id == 1u) {
        for (int k = 0; k < 2; ++k) {
          const std::uint16_t h = glm5_f32_to_fp16(1.5f);
          std::memcpy(raw.data() + k * 2, &h, 2);
        }
      } else if (id == 30u) {
        for (int k = 0; k < 2; ++k) {
          const std::uint16_t b = glm5_f32_to_bf16(-2.25f);
          std::memcpy(raw.data() + k * 2, &b, 2);
        }
      } else if (id == 29u) {
        for (int blk = 0; blk < 2; ++blk) {
          for (int k = 0; k < 4; ++k) {
            raw[blk * qb + 48 + 2 * k + 1] = 0x3Cu;  // valid fp16 nibble
          }
        }
      } else if (id == 39u) {
        raw[0] = 127;
        raw[qb] = 128;
      } else {
        for (int blk = 0; blk < 2; ++blk) {
          const std::size_t off = (id == 10u) ? 80 : (id == 11u) ? 108 : (id == 14u) ? 208 : 0;
          raw[blk * qb + off + 0] = 0x00u;
          raw[blk * qb + off + 1] = 0x3Cu;  // 1.0f in fp16
          if (id == 3u || id == 7u || id == 12u || id == 13u) {
            raw[blk * qb + 2] = 0x00u;
            raw[blk * qb + 3] = 0x38u;  // 0.5f in fp16
          }
        }
      }
      std::vector<float> out(qk * 2);
      glm5_dequantize_row_f32(id, raw.data(), out.size(), out.data());
      bool all_fin = std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); });
      check(all_fin, "all finite dequantized elements for id=" + std::to_string(id));
    }
    check(glm5_fp16_to_f32(glm5_f32_to_fp16(-3.5f)) == -3.5f, "FP16 exact roundtrip");
    check(glm5_bf16_to_f32(glm5_f32_to_bf16(7.5f)) == 7.5f, "BF16 exact roundtrip");
    check(glm5_fp8_e4m3_to_f32(glm5_f32_to_fp8_e4m3(1.5f)) == 1.5f, "FP8 E4M3 exact roundtrip");
    check(std::isnan(glm5_fp8_e4m3_to_f32(0x7Fu)), "FP8 0x7F NaN preserved");
    expect_throw([&] { float tmp[4]; glm5_dequantize_row_f32(999, tmp, 4, tmp); }, "reject unknown quant type");
    expect_throw([&] { std::uint8_t tmp[34]{}; float dst[32]{}; glm5_dequantize_row_f32(8, tmp, 31, dst); },
                 "reject unaligned element count for Q8_0");
  }

  // 2. Maya-XS GGUF config (block_count=46, nextn_predict_layers=1, omitted kpool_select_tail=true, glm5next) & RCO-152E.
  {
    Glm5GgufMetadata meta;
    meta["general.architecture"] = Glm5MetadataValue{std::string("glm5-next")};
    meta["glm5-next.embedding_length"] = Glm5MetadataValue{std::uint64_t(4096)};
    meta["glm5-next.block_count"] = Glm5MetadataValue{std::uint64_t(46)};
    meta["glm5-next.nextn_predict_layers"] = Glm5MetadataValue{std::uint64_t(1)};
    meta["glm5-next.vocab_size"] = Glm5MetadataValue{std::uint64_t(154880)};
    meta["glm5-next.attention.head_count"] = Glm5MetadataValue{std::uint64_t(64)};
    meta["glm5-next.expert_count"] = Glm5MetadataValue{std::uint64_t(288)};
    meta["glm5-next.expert_used_count"] = Glm5MetadataValue{std::uint64_t(8)};
    meta["glm5-next.expert_feed_forward_length"] = Glm5MetadataValue{std::uint64_t(2048)};
    meta["glm5-next.expert_gating_func"] = Glm5MetadataValue{std::uint64_t(2)};
    std::vector<std::int64_t> kv46(46, 0);
    for (int i = 3; i < 45; i += 4) kv46[i] = 64;
    kv46[45] = 64;  // NextN layer trailing element
    meta["glm5-next.attention.head_count_kv"] = Glm5MetadataValue{kv46};
    meta["glm5-next.swiglu_clamp_exp"] = Glm5MetadataValue{std::vector<double>(46, 10.0)};
    meta["glm5-next.swiglu_clamp_shexp"] = Glm5MetadataValue{std::vector<double>(46, 10.0)};
    // Deliberately omit attention.indexer.kpool_select_tail to verify true default.

    const Glm5Config cfg_maya = Glm5Config::from_gguf_metadata(meta);
    check(cfg_maya.n_layers == 45, "Maya-XS 46 blocks - 1 nextn == 45 trunk layers");
    check(cfg_maya.num_nextn_predict_layers == 1, "Maya-XS nextn == 1");
    check(cfg_maya.n_head_kv_per_layer.size() == 45, "head_count_kv sliced to 45 trunk entries");
    check(cfg_maya.idx_kpool_select_tail == true, "omitted kpool_select_tail defaults to true");

    // glm5next alias + RCO-152E (45 blocks, no nextn, 152 experts)
    Glm5GgufMetadata meta_rco;
    meta_rco["general.architecture"] = Glm5MetadataValue{std::string("glm5next")};
    meta_rco["glm5next.embedding_length"] = Glm5MetadataValue{std::uint64_t(4096)};
    meta_rco["glm5next.block_count"] = Glm5MetadataValue{std::uint64_t(45)};
    meta_rco["glm5next.expert_count"] = Glm5MetadataValue{std::uint64_t(152)};
    meta_rco["glm5next.expert_used_count"] = Glm5MetadataValue{std::uint64_t(8)};
    meta_rco["glm5next.expert_gating_func"] = Glm5MetadataValue{std::uint64_t(2)};
    meta_rco["glm5next.attention.head_count_kv"] = Glm5MetadataValue{std::vector<std::int64_t>(45, 0)};
    const Glm5Config cfg_rco = Glm5Config::from_gguf_metadata(meta_rco);
    check(cfg_rco.n_layers == 45 && cfg_rco.n_expert == 152 && cfg_rco.num_nextn_predict_layers == 0,
          "glm5next 152-expert metadata accepted");

    meta["glm5-next.nextn_predict_layers"] = Glm5MetadataValue{std::uint64_t(46)};
    expect_throw([&] { (void)Glm5Config::from_gguf_metadata(meta); }, "reject block_count <= nextn");
  }

  // 3. Quantized GGUF read_f32 + Glm5HintFreeMmap + O(1) fast_stat_unchanged + 3D/4D conv1d check.
  {
    TempDirGuard tg("glm5_phase2_mmap");
    const auto p = tg.dir / "quant.gguf";
    // Build a tiny Q8_0 tensor of 32 elements: scale 0.5 (0x3800), quants 1..32 -> 0.5 .. 16.0
    std::vector<std::uint8_t> q8_raw(34, 0);
    q8_raw[0] = 0x00u;
    q8_raw[1] = 0x38u;  // 0.5 in fp16
    for (int i = 0; i < 32; ++i) q8_raw[2 + i] = static_cast<std::uint8_t>(i + 1);

    std::vector<SimpleGgufKV> kvs = {kv_str("general.architecture", "glm5-next"), kv_u32("general.alignment", 32)};
    std::vector<SimpleGgufTensor> ts = {{"q8.weight", {32}, static_cast<std::uint32_t>(GgmlType::Q8_0), q8_raw}};
    write_gguf_file(p, kvs, ts);

    Glm5GgufSet gguf(p);
    const auto digests = gguf.compute_shard_digests();
    (void)gguf.verify_digests({{digests[0].filename, digests[0].sha256}});
    check(gguf.fast_stat_unchanged(), "fast_stat_unchanged true on verified clean GGUF");

    const std::vector<float> dec = gguf.read_f32("q8.weight");
    check(dec.size() == 32 && dec[0] == 0.5f && dec[31] == 16.0f, "Glm5GgufSet::read_f32 dequantizes Q8_0");

    Glm5GgufMmapSet mset(gguf);
    check(mset.shard_count() == 1 && mset.shard(0).used_madv_random() == false, "hint-free mmap never uses MADV_RANDOM");
    const Glm5GgufTensorSpan sp = gguf.tensor_span("q8.weight");
    mset.advise_span_willneed(sp, 0, sp.byte_size);
    std::vector<std::uint8_t> copied(sp.byte_size, 0);
    mset.copy_span(sp, 0, static_cast<std::size_t>(sp.byte_size), copied.data());
    check(copied == q8_raw, "Glm5GgufMmapSet::copy_span exact bytes");
    check(mset.total_willneed_calls() == 1 && mset.total_willneed_bytes() == sp.byte_size, "willneed telemetry");
    check(mset.all_stats_unchanged(), "mmap stats unchanged before mutation");

    // Verify in-place mutation invalidates fast_stat_unchanged
    {
      std::ofstream mut(p, std::ios::binary | std::ios::app);
      char z = 0;
      mut.write(&z, 1);
      mut.flush();
    }
    check(!gguf.fast_stat_unchanged(), "fast_stat_unchanged false after append mutation");
    check(!mset.all_stats_unchanged(), "mmap stat_unchanged false after append mutation");

    // Verify INGINE_GGUF_SERIAL_SHARDS=1 vs 0 yields identical digests on a 2-shard GGUF set.
    {
      TempDirGuard tg2("glm5_phase2_serial_shards");
      const auto s1 = tg2.dir / "tiny-00001-of-00002.gguf";
      const auto s2 = tg2.dir / "tiny-00002-of-00002.gguf";
      std::vector<std::uint8_t> raw1(256, 0x3Au);
      std::vector<std::uint8_t> raw2(256, 0xC5u);
      auto kvs1 = kvs;
      kvs1.push_back(kv_u32("split.no", 0));
      kvs1.push_back(kv_u32("split.count", 2));
      kvs1.push_back(kv_u32("split.tensors.count", 2));
      auto kvs2 = kvs;
      kvs2.push_back(kv_u32("split.no", 1));
      kvs2.push_back(kv_u32("split.count", 2));
      kvs2.push_back(kv_u32("split.tensors.count", 2));
      write_gguf_file(s1, kvs1, {{"t1.weight", {64}, static_cast<std::uint32_t>(GgmlType::F32), raw1}});
      write_gguf_file(s2, kvs2, {{"t2.weight", {64}, static_cast<std::uint32_t>(GgmlType::F32), raw2}});
      const char* prev_env = std::getenv("INGINE_GGUF_SERIAL_SHARDS");
      const std::string saved_env = prev_env ? std::string(prev_env) : std::string();
      const bool had_env = prev_env != nullptr;

      ::setenv("INGINE_GGUF_SERIAL_SHARDS", "0", 1);
      Glm5GgufSet set_par(tg2.dir);
      const auto d_par = set_par.compute_shard_digests();
      const auto m_par = set_par.verify_digests({{d_par[0].filename, d_par[0].sha256},
                                                 {d_par[1].filename, d_par[1].sha256}});

      ::setenv("INGINE_GGUF_SERIAL_SHARDS", "1", 1);
      Glm5GgufSet set_ser(tg2.dir);
      const auto d_ser = set_ser.compute_shard_digests();
      const auto m_ser = set_ser.verify_digests({{d_ser[0].filename, d_ser[0].sha256},
                                                 {d_ser[1].filename, d_ser[1].sha256}});

      if (had_env) {
        ::setenv("INGINE_GGUF_SERIAL_SHARDS", saved_env.c_str(), 1);
      } else {
        ::unsetenv("INGINE_GGUF_SERIAL_SHARDS");
      }
      check(d_par.size() == 2 && d_ser.size() == 2 && m_par == m_ser && d_par[0].sha256 == d_ser[0].sha256 &&
                d_par[1].sha256 == d_ser[1].sha256,
            "INGINE_GGUF_SERIAL_SHARDS=1 produces bit-identical multi-shard verify_digests");
    }
  }

  // 4. STRP v1 expert profile round-trip (46-layer profile filtered to 45 trunk layers).
  {
    TempDirGuard tg("glm5_strp");
    const auto strp_path = tg.dir / "profile.bin";
    std::vector<std::pair<int, int>> pairs = {{45, 0}, {3, 7}, {4, 1}, {45, 2}, {44, 287}};
    write_strp_expert_profile(strp_path, 46, 288, 128, pairs);
    const Glm5ExpertProfile loaded = read_strp_expert_profile(strp_path, 45, 288);
    check(loaded.n_layers == 46 && loaded.n_expert == 288 && loaded.declared_slots == 128,
          "STRP header fields preserved");
    check(loaded.ranked_pairs.size() == 3 && loaded.ranked_pairs[0] == std::make_pair(3, 7) &&
              loaded.ranked_pairs[2] == std::make_pair(44, 287),
          "STRP filters layer >= trunk_layers while keeping rank order");

    const auto real_strp = maya_dir / "data" / "expert-profile-glm.bin";
    if (!std::filesystem::is_regular_file(real_strp)) {
      missing_real_fixtures = true;
      std::fprintf(stderr, "SKIP/MISSING: Project Maya expert-profile-glm.bin missing at %s\n", real_strp.string().c_str());
      if (require_fixtures) {
        check(false, "required Project Maya expert-profile-glm.bin missing at " + real_strp.string());
      }
    } else {
      const Glm5ExpertProfile real_prof = read_strp_expert_profile(real_strp, 45, 288);
      check(real_prof.n_layers == 46 && real_prof.n_expert == 288 && !real_prof.ranked_pairs.empty(),
            "Project Maya data/expert-profile-glm.bin validated (46->45 layers, 288 experts)");
    }
  }

  // 5. Phase 2 pin fixture + qualification fail-closed + Phase 2 capability opt-in flag.
  {
    const std::filesystem::path pin_path =
        std::filesystem::path(GLM5_TEST_FIXTURES_DIR) / "glm5_phase2_maya_xs_pin.json";
    check(std::filesystem::is_regular_file(pin_path), "glm5_phase2_maya_xs_pin.json exists in fixtures");
    if (std::filesystem::is_regular_file(pin_path)) {
      const auto p_xs = load_phase2_pin_profile(pin_path, "maya_xs_iq1_s");
      const auto p_s = load_phase2_pin_profile(pin_path, "maya_s_v2_iq2_xxs");
      const auto p_rco = load_phase2_pin_profile(pin_path, "rco_152e_iq2_xxs");
      check(p_xs.shards.size() == 2 && p_s.shards.size() == 3 && p_rco.shards.size() == 1 &&
                p_xs.revision.size() == 40 && p_s.revision.size() == 40 && p_rco.revision.size() == 40,
            "Phase 2 pin JSON loads Maya-XS (2 shards), Maya-S (3 shards), RCO-152E (1 shard) with 40-hex SHAs");
    } else if (require_fixtures) {
      ++g_failures;
    }

    // Reject mutable branch name in revision pin
    {
      TempDirGuard tg_pin("glm5_bad_rev");
      const auto bad_pin = tg_pin.dir / "bad_pin.json";
      std::ofstream pf(bad_pin, std::ios::trunc);
      pf << R"({"schema_version":1,"profiles":{"bad":{"hf_repo":"x/y","revision":"main","shards":[{"filename":"a.gguf","byte_size":10,"sha256":")"
         << std::string(64, 'a') << R"("}]}}})";
      pf.flush();
      expect_throw([&] { (void)load_phase2_pin_profile(bad_pin, "bad"); },
                   "load_phase2_pin_profile rejects mutable 'main' revision");
    }

    const std::vector<std::uint32_t> all24 = {
        0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 42,
    };
    Glm5Phase2Report rpt;
    rpt.mode = "maya-xs";
    rpt.gpu_present = true;
    rpt.checkpoint_pin_verified = true;
    rpt.manifest_sha256 = std::string(64, 'a');
    rpt.suite1_quant_parity = {true, false, true};
    rpt.suite2_tier_and_park = {true, false, true};
    rpt.suite3_real_model = {true, false, true};
    for (std::uint32_t id : all24) {
      rpt.quant_parity.push_back({id, ggml_type_name(id), 256, 0, 1e-7, 1e-8, true});
    }
    rpt.budget.forced_multislice_evictions = 12;
    rpt.budget.forced_multislice_reader_waits = 8;
    rpt.budget.forced_multislice_all_hot_bitwise_equal = true;
    rpt.budget.post_park_bitwise_equal = true;
    rpt.budget.post_evict_bitwise_equal = true;
    rpt.budget.post_ckpt_restore_bitwise_equal = true;
    rpt.budget.ckpt_restored_bytes = 4096;
    rpt.budget.cache_on_off_greedy_equal = true;
    rpt.budget.cache_on_off_full_logits_bitwise_equal = true;
    rpt.budget.vram_budget_limit_bytes = 80ull << 30;
    rpt.budget.vram_preflight_fits = true;
    rpt.budget.vram_peak_bytes = 72ull << 30;
    rpt.budget.vram_budget_enforced = true;
    rpt.throughput.generated_tokens = 64;
    rpt.throughput.teacher_forced_perplexity = 4.25;
    rpt.throughput.logit_std_min = 2.0;
    rpt.throughput.reference_parity_checked = true;
    rpt.throughput.ref_median_abs_diff = 0.45;
    rpt.throughput.ref_min_cosine = 0.85;
    rpt.throughput.greedy_top1_agreement = 0.90;
    rpt.outputs.eval_logits_sha256 = std::string(64, 'b');
    rpt.outputs.final_logit_row_sha256 = std::string(64, 'c');
    rpt.outputs.cold_greedy_tokens.assign(64, 42);
    rpt.outputs.cold_greedy_tokens_sha256 = std::string(64, 'd');
    rpt.reference.bundle_bound = true;
    rpt.reference.runtime_id = "realugbun-llama@pin";
    rpt.reference.positions_checked = 127;
    rpt.reference.reference_logits_sha256 = std::string(64, 'e');
    rpt.reference.got_logits_sha256 = rpt.outputs.eval_logits_sha256;
    rpt.reference.moe_routing_checked = true;
    rpt.reference.moe_routing_probes_checked = 16;
    rpt.reference.moe_routing_exact_match_rate = 1.0;
    rpt.reference.reference_routing_sha256 = std::string(64, 'f');
    rpt.reference.got_routing_sha256 = std::string(64, 'f');
    rpt.reference.greedy_64tok_ref_checked = true;
    rpt.reference.greedy_non_monotonic_divergence_ok = true;
    rpt.reference.tool_thinking_contract_checked = true;
    rpt.reference.tool_thinking_contract_passed = true;
    rpt.reference.tool_thinking_cases_passed = 4;
    rpt.reference.tool_thinking_live_parity_passed = true;

    check(evaluate_phase2_qualification(rpt, true) && rpt.qualified && rpt.diagnostic_passed &&
              rpt.missing_qualification_evidence.empty() && rpt.qualification_reason == "qualified_phase2_full",
          "valid complete 64-tok external-ref Phase 2 report qualifies as qualified_phase2_full");

    // Replicate astartes-maxima scorer controls verbatim
    {
      Glm5Phase2Report no_ref = rpt;
      no_ref.throughput.reference_parity_checked = false;
      no_ref.reference.bundle_bound = false;
      no_ref.reference.moe_routing_checked = false;
      no_ref.reference.greedy_64tok_ref_checked = false;
      no_ref.reference.tool_thinking_live_parity_passed = false;
      check(!evaluate_phase2_qualification(no_ref, true) && !no_ref.qualified && no_ref.diagnostic_passed &&
                no_ref.qualification_reason == "missing_full_phase2_contract_evidence" &&
                no_ref.missing_qualification_evidence.size() == 4,
            "64-tok report without external ref fails full qualification and lists all 4 missing evidence items");

      Glm5Phase2Report smoke = no_ref;
      smoke.diagnostic_smoke = true;
      check(!evaluate_phase2_qualification(smoke, true) && !smoke.qualified && smoke.diagnostic_passed &&
                smoke.qualification_reason == "diagnostic_smoke_only_missing_external_phase2_contract" &&
                smoke.missing_qualification_evidence.size() == 4,
            "diagnostic_smoke marks diagnostic_passed=true while keeping qualified=false with explicit gaps");
    }
    {
      Glm5Phase2Report r32 = rpt;
      r32.throughput.generated_tokens = 32;
      r32.outputs.cold_greedy_tokens.assign(32, 42);
      check(!evaluate_phase2_qualification(r32, true) && !r32.qualified && !r32.diagnostic_passed,
            "reject 32-tok run below 64-tok minimum");
      Glm5Phase2Report r1 = rpt;
      r1.throughput.generated_tokens = 1;
      r1.outputs.cold_greedy_tokens.assign(1, 42);
      check(!evaluate_phase2_qualification(r1, true) && !r1.qualified && !r1.diagnostic_passed,
            "reject 1-tok run below 64-tok minimum");
    }

    Glm5Phase2Report bad = rpt;
    bad.throughput.ref_min_cosine = 0.60;
    check(!evaluate_phase2_qualification(bad, true) && !bad.diagnostic_passed, "reject low cosine (0.60)");

    bad = rpt;
    bad.diagnostic_smoke = true;
    bad.throughput.ref_min_cosine = 0.60;
    check(!evaluate_phase2_qualification(bad, true) && !bad.diagnostic_passed,
          "reject low cosine even under diagnostic_smoke");

    bad = rpt;
    bad.throughput.ref_median_abs_diff = 1.6;
    check(!evaluate_phase2_qualification(bad, true), "reject high median abs diff (1.6)");

    bad = rpt;
    bad.reference.moe_routing_exact_match_rate = 0.99;
    check(!evaluate_phase2_qualification(bad, true), "reject routing exact match < 1.0");

    bad = rpt;
    bad.budget.forced_multislice_evictions = 0;
    check(!evaluate_phase2_qualification(bad, true), "reject forced_multislice_evictions == 0");

    bad = rpt;
    bad.budget.forced_multislice_reader_waits = 0;
    check(!evaluate_phase2_qualification(bad, true), "reject forced_multislice_reader_waits == 0");

    bad = rpt;
    bad.budget.forced_multislice_all_hot_bitwise_equal = false;
    check(!evaluate_phase2_qualification(bad, true), "reject forced_multislice_all_hot_bitwise_equal == false");

    bad = rpt;
    bad.budget.cache_on_off_full_logits_bitwise_equal = false;
    check(!evaluate_phase2_qualification(bad, true), "reject cache_on_off_full_logits_bitwise_equal == false");

    bad = rpt;
    bad.budget.vram_peak_bytes = (81ull << 30);
    check(!evaluate_phase2_qualification(bad, true), "reject vram_peak_bytes > vram_budget_limit_bytes");

    bad = rpt;
    bad.budget.constrained_tier_expected = true;
    bad.budget.constrained_tier_verified = false;
    check(!evaluate_phase2_qualification(bad, true), "reject missing constrained_tier_verified when expected");

    {
      Glm5Phase2Report con = rpt;
      con.diagnostic_smoke = true;
      con.throughput.reference_parity_checked = false;
      con.reference.bundle_bound = false;
      con.reference.moe_routing_checked = false;
      con.reference.greedy_64tok_ref_checked = false;
      con.reference.tool_thinking_live_parity_passed = false;
      con.budget.constrained_tier_expected = true;
      con.budget.constrained_tier_verified = true;
      con.budget.hot_experts = 2500;
      con.budget.warm_experts = 4500;
      con.budget.cold_experts = 5096;
      con.budget.hot_hits = 1000;
      con.budget.warm_hits = 400;
      con.budget.cold_hits = 100;
      con.budget.h2d_bytes = 64ull << 20;
      con.budget.willneed_calls = 500;
      con.budget.evictions = 80;
      con.budget.reader_wait_events = 12;
      con.outputs.cross_arm_compared = true;
      con.outputs.cross_arm_logits_match = true;
      con.outputs.cross_arm_greedy_match = true;
      check(!evaluate_phase2_qualification(con, true) && !con.qualified && con.diagnostic_passed,
            "accept valid constrained diagnostic smoke with reader waits and cross-arm match");

      auto con_no_wait = con;
      con_no_wait.budget.reader_wait_events = 0;
      check(!evaluate_phase2_qualification(con_no_wait, true) && !con_no_wait.diagnostic_passed &&
                con_no_wait.qualification_reason == "constrained_tier_reader_waits_missing",
            "reject constrained diagnostic with zero reader_wait_events");

      auto con_no_cmp = con;
      con_no_cmp.outputs.cross_arm_compared = false;
      check(!evaluate_phase2_qualification(con_no_cmp, true) && !con_no_cmp.diagnostic_passed &&
                con_no_cmp.qualification_reason == "constrained_arm_missing_or_mismatched_all_hot_comparison",
            "reject constrained diagnostic missing cross-arm comparison");

      auto con_bad_logits = con;
      con_bad_logits.outputs.cross_arm_logits_match = false;
      check(!evaluate_phase2_qualification(con_bad_logits, true) && !con_bad_logits.diagnostic_passed,
            "reject constrained diagnostic with mismatched cross-arm logits");

      auto con_bad_greedy = con;
      con_bad_greedy.outputs.cross_arm_greedy_match = false;
      check(!evaluate_phase2_qualification(con_bad_greedy, true) && !con_bad_greedy.diagnostic_passed,
            "reject constrained diagnostic with mismatched cross-arm greedy tokens");
    }

    bad = rpt;
    bad.reference.tool_thinking_contract_passed = false;
    check(!evaluate_phase2_qualification(bad, true), "reject tool_thinking_contract_passed == false");

    bad = rpt;
    bad.quant_parity.pop_back();
    check(!evaluate_phase2_qualification(bad, true), "reject < 24 quant parity records");

    bad = rpt;
    bad.quant_parity[23].type_id = bad.quant_parity[0].type_id;
    check(!evaluate_phase2_qualification(bad, true), "reject duplicate quant parity type_id");

    bad = rpt;
    bad.throughput.logit_std_min = 0.0;
    check(!evaluate_phase2_qualification(bad, true), "reject zero/collapsed logits (logit_std_min == 0)");

    bad = rpt;
    bad.budget.ckpt_restored_bytes = 0;
    check(!evaluate_phase2_qualification(bad, true), "reject no-op #827 checkpoint restore (ckpt_restored_bytes == 0)");

    bad = rpt;
    bad.budget.post_evict_bitwise_equal = false;
    check(!evaluate_phase2_qualification(bad, true), "reject post_evict_bitwise_equal == false");

    bad = rpt;
    bad.budget.cache_on_off_greedy_equal = false;
    check(!evaluate_phase2_qualification(bad, true), "reject cache_on_off_greedy_equal == false");

    bad = rpt;
    bad.budget.post_park_bitwise_equal = false;
    check(!evaluate_phase2_qualification(bad, true), "reject post_park_bitwise_equal == false");

    bad = rpt;
    bad.throughput.teacher_forced_perplexity = std::numeric_limits<double>::quiet_NaN();
    check(!evaluate_phase2_qualification(bad, true), "reject NaN perplexity");

    // Helper math sanity checks
    const std::vector<float> zero_logits(8, 0.0f);
    check(compute_min_logit_row_std(zero_logits, 2, 4) == 0.0, "compute_min_logit_row_std gives 0 for zero logits");
    const std::vector<float> rich_logits = {-2.0f, 0.0f, 2.0f, 4.0f, 1.0f, 3.0f, -1.0f, 5.0f};
    check(compute_min_logit_row_std(rich_logits, 2, 4) > 2.0, "compute_min_logit_row_std positive on rich logits");

    // 6. VRAM preflight fail-closed & 3-tier sizing check on tiny 4-layer quantized GGUF
    {
      TempDirGuard tg_pf("glm5_preflight");
      const int H = 256, V = 256, L = 4, NH = 4, DK = 64, E = 8, FF = 256;
      auto mk_f32_t = [&](std::string name, std::vector<std::uint64_t> d) -> SimpleGgufTensor {
        std::uint64_t n = 1;
        for (auto x : d) n *= x;
        return {std::move(name), std::move(d), 0u, std::vector<std::uint8_t>(n * 4, 0)};
      };
      auto mk_q8_t = [&](std::string name, std::vector<std::uint64_t> d) -> SimpleGgufTensor {
        std::uint64_t n = 1;
        for (auto x : d) n *= x;
        return {std::move(name), std::move(d), static_cast<std::uint32_t>(GgmlType::Q8_0),
                std::vector<std::uint8_t>((n / 32) * 34, 0)};
      };
      std::vector<SimpleGgufKV> kvs = {
          kv_str("general.architecture", "glm5-next"),
          kv_u32("general.alignment", 32),
          kv_u32("glm5-next.embedding_length", H),
          kv_u32("glm5-next.block_count", L),
          kv_u32("glm5-next.vocab_size", V),
          kv_u32("glm5-next.context_length", 512),
          kv_u32("glm5-next.attention.head_count", NH),
          kv_i32_arr("glm5-next.attention.head_count_kv", {0, 4, 0, 4}),
          kv_u32("glm5-next.attention.key_length_mla", 256),
          kv_u32("glm5-next.attention.value_length_mla", 256),
          kv_u32("glm5-next.attention.q_lora_rank", 256),
          kv_u32("glm5-next.attention.kv_lora_rank", 256),
          kv_u32("glm5-next.rope.dimension_count", 0),
          kv_u32("glm5-next.ssm.conv_kernel", 4),
          kv_u32("glm5-next.kda.head_dim", DK),
          kv_u32("glm5-next.expert_count", E),
          kv_u32("glm5-next.expert_used_count", 2),
          kv_u32("glm5-next.expert_shared_count", 1),
          kv_u32("glm5-next.leading_dense_block_count", 1),
          kv_u32("glm5-next.feed_forward_length", FF),
          kv_i32_arr("glm5-next.expert_feed_forward_length", {FF, FF, FF, FF}),
          kv_u32("glm5-next.expert_gating_func", 2),
          kv_u32("glm5-next.attention.indexer.head_count", 2),
          kv_u32("glm5-next.attention.indexer.key_length", 256),
          kv_u32("glm5-next.attention.indexer.top_k", 8),
          kv_u32("glm5-next.attention.indexer.kpool", 2),
          kv_u32("glm5-next.hyper_connection.count", 4),
      };
      std::vector<SimpleGgufTensor> ts;
      ts.push_back(mk_q8_t("token_embd.weight", {H, V}));
      ts.push_back(mk_f32_t("output_norm.weight", {H}));
      ts.push_back(mk_q8_t("output.weight", {H, V}));
      for (int il = 0; il < L; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(mk_f32_t(p + "attn_norm.weight", {H}));
        ts.push_back(mk_f32_t(p + "ffn_norm.weight", {H}));
        ts.push_back(mk_q8_t(p + "hc_attn_fn.weight", {4 * H, 24}));
        ts.push_back(mk_f32_t(p + "hc_attn_base.weight", {24}));
        ts.push_back(mk_f32_t(p + "hc_attn_scale.weight", {3}));
        ts.push_back(mk_q8_t(p + "hc_ffn_fn.weight", {4 * H, 24}));
        ts.push_back(mk_f32_t(p + "hc_ffn_base.weight", {24}));
        ts.push_back(mk_f32_t(p + "hc_ffn_scale.weight", {3}));
        if (il % 2 == 0) {
          ts.push_back(mk_q8_t(p + "attn_q.weight", {H, H}));
          ts.push_back(mk_q8_t(p + "attn_k.weight", {H, H}));
          ts.push_back(mk_q8_t(p + "attn_v.weight", {H, H}));
          ts.push_back(mk_f32_t(p + "ssm_conv1d_q.weight", {4, 1, H}));
          ts.push_back(mk_f32_t(p + "ssm_conv1d_k.weight", {4, 1, H}));
          ts.push_back(mk_f32_t(p + "ssm_conv1d_v.weight", {4, 1, H}));
          ts.push_back(mk_q8_t(p + "ssm_f_a.weight", {H, DK}));
          ts.push_back(mk_q8_t(p + "ssm_f_b.weight", {DK, H}));
          ts.push_back(mk_f32_t(p + "ssm_dt.bias", {H}));
          ts.push_back(mk_f32_t(p + "ssm_a", {NH}));
          ts.push_back(mk_q8_t(p + "ssm_beta.weight", {H, NH}));
          ts.push_back(mk_q8_t(p + "ssm_g_a.weight", {H, DK}));
          ts.push_back(mk_q8_t(p + "ssm_g_b.weight", {DK, H}));
          ts.push_back(mk_f32_t(p + "ssm_norm.weight", {DK}));
        } else {
          ts.push_back(mk_q8_t(p + "attn_q_a.weight", {H, 256}));
          ts.push_back(mk_f32_t(p + "attn_q_a_norm.weight", {256}));
          ts.push_back(mk_q8_t(p + "attn_q_b.weight", {256, NH * 256}));
          ts.push_back(mk_q8_t(p + "attn_kv_a_mqa.weight", {H, 256}));
          ts.push_back(mk_f32_t(p + "attn_kv_a_norm.weight", {256}));
          ts.push_back(mk_q8_t(p + "attn_k_b.weight", {256, 256, NH}));
          ts.push_back(mk_q8_t(p + "attn_v_b.weight", {256, 256, NH}));
          ts.push_back(mk_q8_t(p + "indexer.attn_q_b.weight", {256, 2 * 256}));
          ts.push_back(mk_q8_t(p + "indexer.attn_k.weight", {H, 256}));
          ts.push_back(mk_f32_t(p + "indexer.k_norm.weight", {256}));
          ts.push_back(mk_f32_t(p + "indexer.k_norm.bias", {256}));
          ts.push_back(mk_q8_t(p + "indexer_compressor_gate.weight", {H, 256}));
          ts.push_back(mk_f32_t(p + "indexer_compressor_ape.weight", {256, 2}));
          ts.push_back(mk_q8_t(p + "indexer.proj.weight", {H, 2}));
        }
        ts.push_back(mk_q8_t(p + "attn_output.weight", {NH * 256, H}));
        if (il == 0) {
          ts.push_back(mk_q8_t(p + "ffn_gate.weight", {H, FF}));
          ts.push_back(mk_q8_t(p + "ffn_up.weight", {H, FF}));
          ts.push_back(mk_q8_t(p + "ffn_down.weight", {FF, H}));
        } else {
          ts.push_back(mk_f32_t(p + "ffn_gate_inp.weight", {H, E}));
          ts.push_back(mk_f32_t(p + "exp_probs_b.bias", {E}));
          ts.push_back(mk_q8_t(p + "ffn_gate_exps.weight", {H, FF, E}));
          ts.push_back(mk_q8_t(p + "ffn_up_exps.weight", {H, FF, E}));
          ts.push_back(mk_q8_t(p + "ffn_down_exps.weight", {FF, H, E}));
          ts.push_back(mk_q8_t(p + "ffn_gate_shexp.weight", {H, FF}));
          ts.push_back(mk_q8_t(p + "ffn_up_shexp.weight", {H, FF}));
          ts.push_back(mk_q8_t(p + "ffn_down_shexp.weight", {FF, H}));
        }
      }
      const auto p_pf = tg_pf.dir / "pf.gguf";
      write_gguf_file(p_pf, kvs, ts);
      Glm5GgufSet pf_gguf(p_pf);
      const Glm5Config pf_cfg = Glm5Config::from_gguf_metadata(pf_gguf.metadata());

      const auto p_fail = compute_glm5_vram_preflight(
          pf_cfg, pf_gguf, 64, 16, Glm5KvFormat::BF16, Glm5IndexerFormat::BF16, 1ull << 20, 0, 1ull << 20, 2);
      check(!p_fail.fits_within_budget, "preflight fails closed when budget < fixed+state+scratch+min_lru");
      const int pf_pools = std::max(1, 64 / pf_cfg.idx_kpool);
      check(p_fail.peak_scratch_bytes == compute_glm5_scratch_bytes(pf_cfg, 16, pf_pools, 16),
            "preflight peak_scratch_bytes matches compute_glm5_scratch_bytes exactly");
      {
        Glm5Config kda_plus = pf_cfg;
        kda_plus.kda_num_heads = pf_cfg.kda_num_heads + 2;
        const std::uint64_t s0 = compute_glm5_scratch_bytes(pf_cfg, 16, pf_pools, 16);
        const std::uint64_t s1 = compute_glm5_scratch_bytes(kda_plus, 16, pf_pools, 16);
        const std::uint64_t delta_d_inner = static_cast<std::uint64_t>(2 * pf_cfg.kda_head_dim);
        const std::uint64_t want_delta = 16ull * (10ull * delta_d_inner + 2ull) * sizeof(float);
        check(s1 - s0 == want_delta,
              "compute_glm5_scratch_bytes accounts for all 10 KDA d_inner buffers plus beta");
      }

      const std::uint64_t all_hot_need = p_fail.fixed_non_expert_bytes + p_fail.session_state_bytes +
                                         p_fail.peak_scratch_bytes + p_fail.total_routed_expert_bytes +
                                         p_fail.all_hot_ptr_tables_bytes;
      const auto p_hot = compute_glm5_vram_preflight(
          pf_cfg, pf_gguf, 64, 16, Glm5KvFormat::BF16, Glm5IndexerFormat::BF16, all_hot_need + (4ull << 20), 0, 1ull << 20, 2);
      check(p_hot.fits_within_budget && p_hot.planned_warm_experts == 0 && p_hot.planned_cold_experts == 0 &&
                p_hot.planned_total_vram_bytes <= all_hot_need + (4ull << 20),
            "preflight plans all-HOT when full budget fits");

      const std::uint64_t mid_limit = p_fail.fixed_non_expert_bytes + p_fail.session_state_bytes +
                                      p_fail.peak_scratch_bytes + p_fail.total_routed_expert_bytes / 2;
      const auto p_mid = compute_glm5_vram_preflight(
          pf_cfg, pf_gguf, 64, 16, Glm5KvFormat::BF16, Glm5IndexerFormat::BF16, mid_limit,
          p_fail.total_routed_expert_bytes / 3, 2 * p_fail.max_expert_bundle_bytes, 2);
      check(p_mid.fits_within_budget && p_mid.planned_hot_experts > 0 && p_mid.planned_warm_experts > 0 &&
                p_mid.planned_cold_experts > 0 && p_mid.planned_total_vram_bytes <= mid_limit,
            "preflight plans constrained 3-tier HOT/WARM/COLD within budget");
    }

    Glm5Config cfg;
    cfg.n_layers = 4;
    cfg.n_layer_dense_lead = 1;
    cfg.n_head_kv_per_layer = {0, 64, 0, 64};
    cfg.n_ff_exp_per_layer = {256, 256, 256, 256};
    cfg.idx_full_per_layer = {true, true, true, true};
    const auto p1 = glm5_flash_capabilities(cfg, 1, false);
    const auto p2 = glm5_flash_capabilities(cfg, 1, true);
    check(!p1.supports_tiered_residency && !p1.supports_host_park && !p1.supports_weight_parking,
          "Phase 1 default capabilities unchanged");
    check(p2.supports_tiered_residency && p2.supports_host_park && p2.supports_weight_parking,
          "Phase 2 capability opt-in enables tiering + host/weight park");
  }

  // 7. Stage 2B frozen contract pins, reference bundle positive/negative checks, routing tie-audit & live tool/thinking negatives.
  {
    const std::filesystem::path stage2b_pin =
        std::filesystem::path(GLM5_TEST_FIXTURES_DIR) / "glm5_stage2b_contract_pin.json";
    check(std::filesystem::is_regular_file(stage2b_pin), "glm5_stage2b_contract_pin.json exists");
    if (std::filesystem::is_regular_file(stage2b_pin)) {
      std::ifstream pf(stage2b_pin);
      const nlohmann::json cj = nlohmann::json::parse(pf);
      const auto base = stage2b_pin.parent_path();
      check(cj.at("oracle").at("revision").get<std::string>().size() == 40,
            "Stage 2B oracle revision is immutable 40-hex SHA");
      check(cj.at("tokenizer").at("revision").get<std::string>().size() == 40,
            "Stage 2B tokenizer revision is immutable 40-hex SHA");
      check(cj.at("routing_tie_rules").at("rule_id").get<std::string>() ==
                "unordered_topk_set_with_verified_tie_audit_v1",
            "Stage 2B routing_tie_rules rule_id pinned");

      const auto nl_txt = base / cj.at("nl_case").at("prompt_text_file").get<std::string>();
      const auto nl_ids_p = base / cj.at("nl_case").at("prompt_ids_file").get<std::string>();
      const auto tt_txt = base / cj.at("tool_thinking_case").at("prompt_text_file").get<std::string>();
      const auto tt_ids_p = base / cj.at("tool_thinking_case").at("prompt_ids_file").get<std::string>();
      check(sha256_to_hex(sha256_file(nl_txt)) == cj.at("nl_case").at("prompt_text_sha256").get<std::string>(),
            "Stage 2B frozen NL prompt UTF-8 SHA-256 matches pin");
      check(sha256_to_hex(sha256_file(nl_ids_p)) == cj.at("nl_case").at("prompt_ids_sha256").get<std::string>(),
            "Stage 2B frozen NL prompt_ids SHA-256 matches pin");
      check(sha256_to_hex(sha256_file(tt_txt)) == cj.at("tool_thinking_case").at("prompt_text_sha256").get<std::string>(),
            "Stage 2B frozen tool/thinking prompt UTF-8 SHA-256 matches pin");
      check(sha256_to_hex(sha256_file(tt_ids_p)) == cj.at("tool_thinking_case").at("prompt_ids_sha256").get<std::string>(),
            "Stage 2B frozen tool/thinking prompt_ids SHA-256 matches pin");

      const auto nl_ids = read_i32_file_strict(nl_ids_p, cj.at("nl_case").at("prompt_ids_count").get<std::size_t>());
      const auto tt_ids =
          read_i32_file_strict(tt_ids_p, cj.at("tool_thinking_case").at("prompt_ids_count").get<std::size_t>());
      const int vocab = cj.at("tokenizer").at("vocab_size").get<int>();
      bool ids_in_vocab = (nl_ids.size() == 128 && tt_ids.size() >= 65);
      for (std::int32_t id : nl_ids) ids_in_vocab = ids_in_vocab && (id >= 0 && id < vocab);
      for (std::int32_t id : tt_ids) ids_in_vocab = ids_in_vocab && (id >= 0 && id < vocab);
      check(ids_in_vocab, "Stage 2B frozen NL (128 tok) and tool/thinking token IDs all valid in GLM vocab");
    }

    // Synthetic Stage 2B reference bundle positive + corrupt/missing negatives
    {
      TempDirGuard tg_ref("glm5_s2b_ref");
      const std::string ckpt_sha(64, 'a');
      const std::string tok_sha(64, 'b');
      auto write_bin = [](const std::filesystem::path& p, const void* data, std::size_t bytes) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        out.flush();
      };
      std::vector<std::int32_t> p_ids(66, 10);
      std::vector<float> logits(65 * 8, 1.0f);
      std::vector<std::int32_t> routing(2 * 2 * 2, 0);
      std::vector<float> rscores(2 * 2 * 4, 0.25f);
      std::vector<std::int32_t> greedy(64, 11);
      std::vector<std::int32_t> tt_p_ids(12, 12);
      std::vector<float> tt_logits(11 * 8, 0.5f);
      std::vector<std::int32_t> tt_toks(16, 13);

      const auto fp = tg_ref.dir / "prompt_ids.i32";
      const auto fl = tg_ref.dir / "reference_logits.f32";
      const auto fr = tg_ref.dir / "reference_routing.i32";
      const auto fs = tg_ref.dir / "reference_routing_scores.f32";
      const auto fg = tg_ref.dir / "reference_greedy_tokens.i32";
      const auto ftp = tg_ref.dir / "tool_thinking_prompt_ids.i32";
      const auto ftl = tg_ref.dir / "reference_tool_thinking_logits.f32";
      const auto ftt = tg_ref.dir / "reference_tool_thinking_tokens.i32";
      write_bin(fp, p_ids.data(), p_ids.size() * 4);
      write_bin(fl, logits.data(), logits.size() * 4);
      write_bin(fr, routing.data(), routing.size() * 4);
      write_bin(fs, rscores.data(), rscores.size() * 4);
      write_bin(fg, greedy.data(), greedy.size() * 4);
      write_bin(ftp, tt_p_ids.data(), tt_p_ids.size() * 4);
      write_bin(ftl, tt_logits.data(), tt_logits.size() * 4);
      write_bin(ftt, tt_toks.data(), tt_toks.size() * 4);

      nlohmann::ordered_json m = {
          {"runtime_id", "realugbun/llama.cpp@2eb2530ec4da95453e8ea7d68f937da174dfe799"},
          {"oracle_revision", "2eb2530ec4da95453e8ea7d68f937da174dfe799"},
          {"checkpoint_manifest_sha256", ckpt_sha},
          {"tokenizer_sha256", tok_sha},
          {"prompt_ids_file", "prompt_ids.i32"},
          {"prompt_ids_sha256", sha256_to_hex(sha256_file(fp))},
          {"positions_checked", 65},
          {"reference_logits_file", "reference_logits.f32"},
          {"reference_logits_sha256", sha256_to_hex(sha256_file(fl))},
          {"reference_routing_file", "reference_routing.i32"},
          {"reference_routing_sha256", sha256_to_hex(sha256_file(fr))},
          {"reference_routing_scores_file", "reference_routing_scores.f32"},
          {"reference_routing_scores_sha256", sha256_to_hex(sha256_file(fs))},
          {"moe_routing_probes_checked", 2},
          {"routing_tie_rule", "unordered_topk_set_with_verified_tie_audit_v1"},
          {"routing_tie_epsilon", 1e-6},
          {"routing_tie_margin_max", 1e-4},
          {"reference_greedy_tokens_file", "reference_greedy_tokens.i32"},
          {"reference_greedy_tokens_sha256", sha256_to_hex(sha256_file(fg))},
          {"tool_thinking_prompt_ids_file", "tool_thinking_prompt_ids.i32"},
          {"tool_thinking_prompt_ids_sha256", sha256_to_hex(sha256_file(ftp))},
          {"tool_thinking_prefill_ids", std::vector<int>{154841}},
          {"tool_thinking_stop_ids", std::vector<int>{154820, 154827, 154829}},
          {"tool_thinking_decode_max_tokens", 128},
          {"tool_thinking_logits_file", "reference_tool_thinking_logits.f32"},
          {"tool_thinking_logits_sha256", sha256_to_hex(sha256_file(ftl))},
          {"tool_thinking_tokens_file", "reference_tool_thinking_tokens.i32"},
          {"tool_thinking_tokens_sha256", sha256_to_hex(sha256_file(ftt))},
      };
      const auto fm = tg_ref.dir / "reference_manifest.json";
      write_json_atomic(fm, m);

      const auto loaded = load_and_verify_phase2_reference_bundle(fm, ckpt_sha);
      check(loaded.has_routing_scores && loaded.has_tool_thinking_live &&
                loaded.oracle_revision == "2eb2530ec4da95453e8ea7d68f937da174dfe799" &&
                loaded.tool_thinking_prompt_ids.size() == 12 && loaded.tool_thinking_tokens.size() == 16,
            "load_and_verify_phase2_reference_bundle loads full Stage 2B manifest with routing scores + live tool/thinking");

      expect_throw([&] { (void)load_and_verify_phase2_reference_bundle(tg_ref.dir / "missing.json", ckpt_sha); },
                   "reject missing reference_manifest.json");
      expect_throw([&] { (void)load_and_verify_phase2_reference_bundle(fm, std::string(64, 'c')); },
                   "reject mismatched checkpoint_manifest_sha256");

      // Corrupt routing scores
      {
        auto bad_m = m;
        bad_m["reference_routing_scores_sha256"] = std::string(64, '9');
        const auto bad_p = tg_ref.dir / "bad_rscores.json";
        write_json_atomic(bad_p, bad_m);
        expect_throw([&] { (void)load_and_verify_phase2_reference_bundle(bad_p, ckpt_sha); },
                     "reject mismatched reference_routing_scores_sha256");
      }
      // Missing tool_thinking_logits file
      {
        auto bad_m = m;
        bad_m["tool_thinking_logits_file"] = "does_not_exist.f32";
        const auto bad_p = tg_ref.dir / "missing_tt_logits.json";
        write_json_atomic(bad_p, bad_m);
        expect_throw([&] { (void)load_and_verify_phase2_reference_bundle(bad_p, ckpt_sha); },
                     "reject missing tool_thinking_logits_file");
      }
      // Path traversal
      {
        auto bad_m = m;
        bad_m["reference_logits_file"] = "../escape.f32";
        const auto bad_p = tg_ref.dir / "traversal.json";
        write_json_atomic(bad_p, bad_m);
        expect_throw([&] { (void)load_and_verify_phase2_reference_bundle(bad_p, ckpt_sha); },
                     "reject '..' path traversal in reference manifest");
      }
      // Bad oracle_revision
      {
        auto bad_m = m;
        bad_m["oracle_revision"] = "main";
        const auto bad_p = tg_ref.dir / "bad_oracle_rev.json";
        write_json_atomic(bad_p, bad_m);
        expect_throw([&] { (void)load_and_verify_phase2_reference_bundle(bad_p, ckpt_sha); },
                     "reject mutable non-40-hex oracle_revision");
      }
    }

    // Routing tie-audit unit tests (exact unordered, exact float tie, near-boundary tie, unexplained flip, scoreless tie rejection)
    {
      // 1 probe x 2 MoE layers, n_expert=4, k_used=2
      const std::vector<std::int32_t> ref_ids = {2, 0, 1, 3};
      const std::vector<std::int32_t> got_swapped = {0, 2, 3, 1};
      const std::vector<float> scores_clear = {0.8f, 0.1f, 0.9f, 0.2f, 0.1f, 0.7f, 0.2f, 0.8f};
      const auto s_exact = evaluate_moe_routing_with_ties(got_swapped, ref_ids, scores_clear, scores_clear, 1, 2, 4, 2);
      check(s_exact.exact_match_rate == 1.0 && s_exact.tie_resolved_match_rate == 1.0 &&
                s_exact.unexplained_flip_rows == 0 && s_exact.first_layer_exact_match_rate == 1.0,
            "evaluate_moe_routing_with_ties accepts unordered top-k permutation");

      // Exact float tie on layer 1: experts 1 and 2 tied at 0.7000000
      const std::vector<float> ref_tie_sc = {0.8f, 0.1f, 0.9f, 0.2f, 0.1f, 0.7f, 0.7f, 0.9f};
      const std::vector<float> got_tie_sc = {0.8f, 0.1f, 0.9f, 0.2f, 0.1f, 0.7f, 0.7f, 0.9f};
      const std::vector<std::int32_t> got_tie_ids = {2, 0, 2, 3};
      const auto s_tie = evaluate_moe_routing_with_ties(got_tie_ids, ref_ids, got_tie_sc, ref_tie_sc, 1, 2, 4, 2, 1e-6, 1e-4);
      check(s_tie.exact_matched_rows == 1 && s_tie.exact_tie_rows == 1 && s_tie.unexplained_flip_rows == 0 &&
                s_tie.tie_resolved_match_rate == 1.0,
            "evaluate_moe_routing_with_ties classifies exact float tie cleanly");

      // Same tie WITHOUT routing scores fails closed (no scoreless tie waiver)
      const auto s_noscore = evaluate_moe_routing_with_ties(got_tie_ids, ref_ids, {}, {}, 1, 2, 4, 2, 1e-6, 1e-4);
      check(s_noscore.unexplained_flip_rows == 1 && s_noscore.tie_resolved_match_rate == 0.5,
            "evaluate_moe_routing_with_ties rejects tie waiver when biased scores are absent");

      // Near-boundary flip (5e-5 <= 1e-4)
      const std::vector<float> ref_bnd_sc = {0.8f, 0.1f, 0.9f, 0.2f, 0.1f, 0.70005f, 0.70000f, 0.9f};
      const std::vector<float> got_bnd_sc = {0.8f, 0.1f, 0.9f, 0.2f, 0.1f, 0.70000f, 0.70005f, 0.9f};
      const auto s_bnd = evaluate_moe_routing_with_ties(got_tie_ids, ref_ids, got_bnd_sc, ref_bnd_sc, 1, 2, 4, 2, 1e-6, 1e-4);
      check(s_bnd.boundary_flip_rows == 1 && s_bnd.unexplained_flip_rows == 0 && s_bnd.tie_resolved_match_rate == 1.0,
            "evaluate_moe_routing_with_ties audits <= 1e-4 near-boundary flip");

      // Unexplained large-margin flip (0.15 > 1e-4) + first-flip / per-layer diagnostic details
      const std::vector<float> ref_big_sc = {0.8f, 0.1f, 0.9f, 0.2f, 0.1f, 0.85f, 0.70f, 0.95f};
      const std::vector<float> got_big_sc = {0.8f, 0.1f, 0.9f, 0.2f, 0.1f, 0.70f, 0.85f, 0.95f};
      const auto s_bad =
          evaluate_moe_routing_with_ties(got_tie_ids, ref_ids, got_big_sc, ref_big_sc, 1, 2, 4, 2, 1e-6, 1e-4, 3);
      check(s_bad.unexplained_flip_rows == 1 && s_bad.tie_resolved_match_rate == 0.5 &&
                s_bad.max_unexplained_exchange_gap > 0.1 &&
                s_bad.first_unexplained_flip_by_layer.present &&
                s_bad.first_unexplained_flip_by_layer.position == 0 &&
                s_bad.first_unexplained_flip_by_layer.moe_layer_idx == 1 &&
                s_bad.first_unexplained_flip_by_layer.layer_id == 4 &&
                s_bad.first_unexplained_flip_by_layer.classification == "unexplained_flip" &&
                s_bad.first_unexplained_flip_by_layer.leaving_ref_experts.size() == 1 &&
                s_bad.first_unexplained_flip_by_layer.leaving_ref_experts[0].expert_id == 1 &&
                std::fabs(s_bad.first_unexplained_flip_by_layer.leaving_ref_experts[0].ref_score - 0.85f) < 1e-5f &&
                std::fabs(s_bad.first_unexplained_flip_by_layer.leaving_ref_experts[0].got_score - 0.70f) < 1e-5f &&
                s_bad.first_unexplained_flip_by_layer.entering_got_experts.size() == 1 &&
                s_bad.first_unexplained_flip_by_layer.entering_got_experts[0].expert_id == 2 &&
                s_bad.per_layer_summary.size() == 2 && s_bad.per_layer_summary[0].layer_id == 3 &&
                s_bad.per_layer_summary[1].layer_id == 4 && s_bad.per_layer_summary[1].unexplained_flip_rows == 1,
            "evaluate_moe_routing_with_ties captures first unexplained flip raw scores, IDs, and per-layer summary");

      // Multi-probe ordering test: pos 0 flips at moe_layer 1, pos 1 flips at moe_layer 0 ->
      // by_layer must select (layer=0, pos=1) while by_pos selects (pos=0, layer=1)
      {
        // 2 probes x 2 MoE layers, n_expert=4, k_used=2
        const std::vector<std::int32_t> m_ref = {
            2, 0, 1, 3,  // pos 0: layer 0, layer 1
            2, 0, 1, 3,  // pos 1: layer 0, layer 1
        };
        const std::vector<std::int32_t> m_got = {
            2, 0, 2, 3,  // pos 0: layer 0 exact, layer 1 unexplained flip (1->2)
            3, 0, 1, 3,  // pos 1: layer 0 unexplained flip (2->3), layer 1 exact
        };
        const std::vector<float> m_ref_sc = {
            0.8f, 0.1f, 0.9f, 0.2f,  0.1f, 0.85f, 0.70f, 0.95f,
            0.8f, 0.1f, 0.9f, 0.2f,  0.1f, 0.85f, 0.70f, 0.95f,
        };
        const std::vector<float> m_got_sc = {
            0.8f, 0.1f, 0.9f, 0.2f,  0.1f, 0.70f, 0.85f, 0.95f,
            0.8f, 0.1f, 0.2f, 0.9f,  0.1f, 0.85f, 0.70f, 0.95f,
        };
        const auto s_ord =
            evaluate_moe_routing_with_ties(m_got, m_ref, m_got_sc, m_ref_sc, 2, 2, 4, 2, 1e-6, 1e-4, 3);
        check(s_ord.unexplained_flip_rows == 2 &&
                  s_ord.first_unexplained_flip_by_layer.moe_layer_idx == 0 &&
                  s_ord.first_unexplained_flip_by_layer.layer_id == 3 &&
                  s_ord.first_unexplained_flip_by_layer.position == 1 &&
                  s_ord.first_unexplained_flip_by_pos.position == 0 &&
                  s_ord.first_unexplained_flip_by_pos.moe_layer_idx == 1 &&
                  s_ord.first_unexplained_flip_by_pos.layer_id == 4,
              "evaluate_moe_routing_with_ties separates first_unexplained_flip_by_layer vs by_pos accurately");
      }

      // Decoded tool names/arguments matching + paired diagnostic JSON schema
      {
        const std::vector<Glm5DecodedToolCall> got_t = {
            {"g1", "get_weather", R"({"city":"Tokyo","days":3})"},
            {"g2", "get_time", R"({"tz":"Asia/Tokyo"})"},
        };
        const std::vector<Glm5DecodedToolCall> ref_same = {
            {"r1", "get_weather", R"({"city":"Tokyo","days":3})"},
            {"r2", "get_time", R"({"tz":"Asia/Tokyo"})"},
        };
        const std::vector<Glm5DecodedToolCall> ref_arg_diff = {
            {"r1", "get_weather", R"({"city":"Tokyo","days":5})"},
            {"r2", "get_time", R"({"tz":"Asia/Tokyo"})"},
        };
        const std::vector<Glm5DecodedToolCall> ref_name_diff = {
            {"r1", "get_forecast", R"({"city":"Tokyo","days":3})"},
            {"r2", "get_time", R"({"tz":"Asia/Tokyo"})"},
        };
        check(decoded_tool_names_match(got_t, ref_same) && decoded_tool_calls_exact_match(got_t, ref_same),
              "decoded_tool_calls_exact_match accepts identical names+args across distinct call IDs");
        check(decoded_tool_names_match(got_t, ref_arg_diff) && !decoded_tool_calls_exact_match(got_t, ref_arg_diff),
              "decoded_tool_names_match true while exact_match false on differing arguments");
        check(!decoded_tool_names_match(got_t, ref_name_diff) && !decoded_tool_calls_exact_match(got_t, ref_name_diff),
              "decoded_tool_names_match rejects differing tool names");

        Glm5PairedDiagComparison cmp;
        cmp.arm_label = "f32_nommvq";
        cmp.manifest_sha256 = std::string(64, 'a');
        cmp.reference.moe_routing_first_unexplained_flip_by_layer = s_bad.first_unexplained_flip_by_layer;
        cmp.reference.moe_routing_per_layer = s_bad.per_layer_summary;
        cmp.reference.tool_thinking_got_decoded_tools = got_t;
        cmp.reference.tool_thinking_ref_decoded_tools = ref_arg_diff;
        cmp.reference.tool_thinking_tool_names_match = true;
        cmp.reference.tool_thinking_tool_calls_exact_match = false;
        const auto cj = paired_diag_comparison_to_json(cmp);
        check(cj.at("diagnostic_comparison_only").get<bool>() == true &&
                  cj.at("primary_qualification_record").get<bool>() == false &&
                  cj.at("arm_label").get<std::string>() == "f32_nommvq" &&
                  cj.at("reference").at("moe_routing_first_unexplained_flip_by_layer").at("layer_id").get<int>() == 4 &&
                  cj.at("reference").at("tool_thinking_got_decoded_tools").size() == 2 &&
                  cj.at("reference").at("tool_thinking_ref_decoded_tools").at(0).at("arguments").get<std::string>() ==
                      R"({"city":"Tokyo","days":5})",
              "paired_diag_comparison_to_json emits diagnostic labels, first-flip scores, and decoded tools");
      }

      // Non-monotonic drift checks
      std::vector<float> ref_d(4 * 4, 1.0f);
      std::vector<float> got_flat = {1.4f, 1.4f, 1.4f, 1.4f, 1.4f, 1.4f, 1.4f, 1.4f,
                                     1.3f, 1.3f, 1.3f, 1.3f, 1.3f, 1.3f, 1.3f, 1.3f};
      std::vector<float> got_blow = {1.1f, 1.1f, 1.1f, 1.1f, 1.1f, 1.1f, 1.1f, 1.1f,
                                     3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f};
      double h1 = 0.0, h2 = 0.0;
      check(evaluate_non_monotonic_logit_drift(got_flat, ref_d, 4, 4, h1, h2, 2.0),
            "evaluate_non_monotonic_logit_drift accepts bounded non-monotonic noise");
      check(!evaluate_non_monotonic_logit_drift(got_blow, ref_d, 4, 4, h1, h2, 2.0),
            "evaluate_non_monotonic_logit_drift rejects runaway monotonic divergence");
    }

    // Stage 2B qualification flag positive + individual missing-reference negative tests
    {
      const std::vector<std::uint32_t> all24 = {
          0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 42,
      };
      Glm5Phase2Report s2b;
      s2b.mode = "maya-xs";
      s2b.gpu_present = true;
      s2b.checkpoint_pin_verified = true;
      s2b.manifest_sha256 = std::string(64, 'a');
      s2b.suite1_quant_parity = {true, false, true};
      s2b.suite2_tier_and_park = {true, false, true};
      s2b.suite3_real_model = {true, false, true};
      for (std::uint32_t id : all24) s2b.quant_parity.push_back({id, ggml_type_name(id), 256, 0, 0.0, 0.0, true});
      s2b.budget.forced_multislice_evictions = 22;
      s2b.budget.forced_multislice_reader_waits = 22;
      s2b.budget.forced_multislice_all_hot_bitwise_equal = true;
      s2b.budget.post_park_bitwise_equal = true;
      s2b.budget.post_evict_bitwise_equal = true;
      s2b.budget.post_ckpt_restore_bitwise_equal = true;
      s2b.budget.ckpt_restored_bytes = 153760000;
      s2b.budget.cache_on_off_greedy_equal = true;
      s2b.budget.cache_on_off_full_logits_bitwise_equal = true;
      s2b.budget.vram_budget_limit_bytes = 23068672000ull;
      s2b.budget.vram_preflight_fits = true;
      s2b.budget.vram_peak_bytes = 23066012408ull;
      s2b.budget.vram_budget_enforced = true;
      s2b.budget.constrained_tier_expected = true;
      s2b.budget.constrained_tier_verified = true;
      s2b.budget.hot_experts = 3050;
      s2b.budget.warm_experts = 4732;
      s2b.budget.cold_experts = 4314;
      s2b.budget.hot_hits = 84341;
      s2b.budget.warm_hits = 58602;
      s2b.budget.cold_hits = 42589;
      s2b.budget.h2d_bytes = 550103220224ull;
      s2b.budget.willneed_calls = 115839;
      s2b.budget.evictions = 101068;
      s2b.budget.reader_wait_events = 101068;
      s2b.throughput.generated_tokens = 64;
      s2b.throughput.teacher_forced_perplexity = 7.5;
      s2b.throughput.logit_std_min = 2.1;
      s2b.throughput.reference_parity_checked = true;
      s2b.throughput.ref_median_abs_diff = 0.42;
      s2b.throughput.ref_min_cosine = 0.89;
      s2b.throughput.greedy_top1_agreement = 0.85;
      s2b.outputs.eval_logits_sha256 = std::string(64, 'b');
      s2b.outputs.final_logit_row_sha256 = std::string(64, 'c');
      s2b.outputs.cold_greedy_tokens.assign(64, 42);
      s2b.outputs.cold_greedy_tokens_sha256 = std::string(64, 'd');
      s2b.outputs.cross_arm_compared = true;
      s2b.outputs.cross_arm_logits_match = true;
      s2b.outputs.cross_arm_greedy_match = true;
      s2b.reference.bundle_bound = true;
      s2b.reference.runtime_id = "realugbun/llama.cpp@2eb2530ec4da95453e8ea7d68f937da174dfe799";
      s2b.reference.oracle_revision = "2eb2530ec4da95453e8ea7d68f937da174dfe799";
      s2b.reference.positions_checked = 127;
      s2b.reference.reference_logits_sha256 = std::string(64, 'e');
      s2b.reference.got_logits_sha256 = s2b.outputs.eval_logits_sha256;
      s2b.reference.moe_routing_checked = true;
      s2b.reference.moe_routing_probes_checked = 16;
      s2b.reference.routing_scores_bound = true;
      s2b.reference.reference_routing_scores_sha256 = std::string(64, '1');
      s2b.reference.moe_routing_exact_match_rate = 0.995;
      s2b.reference.moe_routing_tie_resolved_match_rate = 1.0;
      s2b.reference.moe_routing_first_layer_tie_resolved_match_rate = 1.0;
      s2b.reference.moe_routing_unexplained_flips_count = 0;
      s2b.reference.reference_routing_sha256 = std::string(64, 'f');
      s2b.reference.got_routing_sha256 = std::string(64, '2');
      s2b.reference.greedy_64tok_ref_checked = true;
      s2b.reference.greedy_non_monotonic_divergence_ok = true;
      s2b.reference.tool_thinking_contract_checked = true;
      s2b.reference.tool_thinking_contract_passed = true;
      s2b.reference.tool_thinking_cases_passed = 4;
      s2b.reference.tool_thinking_live_checked = true;
      s2b.reference.tool_thinking_live_parity_passed = true;
      s2b.reference.tool_thinking_got_logits_sha256 = std::string(64, '3');
      s2b.reference.tool_thinking_got_tokens_sha256 = std::string(64, '4');
      s2b.reference.tool_thinking_ref_median_abs_diff = 0.48;
      s2b.reference.tool_thinking_ref_min_cosine = 0.86;
      s2b.reference.tool_thinking_got_tokens_count = 48;
      s2b.reference.tool_thinking_cross_arm_logits_match = true;
      s2b.reference.tool_thinking_cross_arm_tokens_match = true;

      check(evaluate_phase2_qualification(s2b, true) && s2b.qualified && s2b.missing_qualification_evidence.empty() &&
                s2b.qualification_reason == "qualified_phase2_full",
            "Stage 2B constrained report with tie-audited routing + live tool/thinking qualifies");

      auto neg_unexp = s2b;
      neg_unexp.reference.moe_routing_unexplained_flips_count = 1;
      check(!evaluate_phase2_qualification(neg_unexp, true) && !neg_unexp.qualified &&
                neg_unexp.missing_qualification_evidence == std::vector<std::string>{"matched_top8_moe_routing"},
            "Stage 2B negative: unexplained routing flip forces qualified=false");

      auto neg_low_exact = s2b;
      neg_low_exact.reference.moe_routing_exact_match_rate = 0.98;
      check(!evaluate_phase2_qualification(neg_low_exact, true) && !neg_low_exact.qualified,
            "Stage 2B negative: tie-audited exact_match_rate < 0.99 forces qualified=false");

      auto neg_tt_missing = s2b;
      neg_tt_missing.reference.tool_thinking_live_parity_passed = false;
      check(!evaluate_phase2_qualification(neg_tt_missing, true) && !neg_tt_missing.qualified &&
                neg_tt_missing.missing_qualification_evidence ==
                    std::vector<std::string>{"live_model_tool_thinking_reference_parity"},
            "Stage 2B negative: missing live tool/thinking parity forces qualified=false");

      auto neg_tt_cos = s2b;
      neg_tt_cos.reference.tool_thinking_ref_min_cosine = 0.55;
      check(!evaluate_phase2_qualification(neg_tt_cos, true) && !neg_tt_cos.qualified,
            "Stage 2B negative: low live tool/thinking cosine forces qualified=false");

      auto neg_tt_xarm = s2b;
      neg_tt_xarm.reference.tool_thinking_cross_arm_tokens_match = false;
      check(!evaluate_phase2_qualification(neg_tt_xarm, true) && !neg_tt_xarm.qualified,
            "Stage 2B negative: constrained arm live tool/thinking cross-arm mismatch forces qualified=false");

      auto neg_smoke = s2b;
      neg_smoke.diagnostic_smoke = true;
      check(!evaluate_phase2_qualification(neg_smoke, true) && !neg_smoke.qualified && neg_smoke.diagnostic_passed &&
                neg_smoke.qualification_reason == "diagnostic_smoke_only_not_for_qualification",
            "Stage 2B negative: diagnostic_smoke=true keeps qualified=false even with full reference bundle");

      // Opt-in causal-replay-only diagnostic mode: explicitly marks skipped legacy Suite 3 checks as unexecuted,
      // refuses release qualification (diagnostic_smoke=false -> diagnostic_passed=false), and preserves original qualification.
      {
        const auto maya_pin = load_phase2_pin_profile(
            std::filesystem::path(GLM5_TEST_FIXTURES_DIR) / "glm5_phase2_maya_xs_pin.json", "maya_xs_iq1_s");
        const std::string exp_msha = sha256_to_hex(maya_pin.expected_manifest_sha256());
        check(exp_msha == "eca5194da6f51d2faad49629e51f72c84b30e58885eafd2ea5c650c7c496b662",
              "Glm5Phase2PinProfile::expected_manifest_sha256 matches frozen Maya-XS manifest pin");
        Glm5Phase2PinProfile bad_pin = maya_pin;
        bad_pin.shards[0].sha256[0] ^= 0x01u;
        check(sha256_to_hex(bad_pin.expected_manifest_sha256()) != exp_msha,
              "Glm5Phase2PinProfile::expected_manifest_sha256 changes on 1-bit shard pin perturbation");

        Glm5Phase2Report cro = s2b;
        cro.diagnostic_smoke = true;
        cro.causal_replay_only = true;
        cro.causal_replay_executed = true;
        cro.budget.constrained_tier_expected = false;
        cro.budget.constrained_tier_verified = false;
        cro.budget.post_park_freed_bytes = 0;
        cro.budget.post_park_bitwise_equal = false;
        cro.budget.post_evict_bitwise_equal = false;
        cro.budget.post_ckpt_restore_bitwise_equal = false;
        cro.budget.ckpt_restored_bytes = 0;
        cro.budget.cache_on_off_greedy_equal = false;
        cro.budget.cache_on_off_full_logits_bitwise_equal = false;
        cro.skipped_legacy_suite3_checks = {
            "suite3_teacher_forced_eval_logits_and_perplexity",
            "suite3_836_park_weights_vram_free_and_post_park_bitwise_parity",
        };
        check(!evaluate_phase2_qualification(cro, true) && !cro.qualified && cro.diagnostic_passed &&
                  cro.qualification_reason == "causal_replay_only_diagnostic_not_for_qualification" &&
                  !cro.missing_qualification_evidence.empty() &&
                  cro.missing_qualification_evidence.front() == "causal_replay_only_skipped_legacy_suite3_checks",
              "causal_replay_only diagnostic report sets diagnostic_passed=true and qualified=false with explicit unexecuted gaps");
        const auto cro_j = phase2_report_to_json(cro);
        check(cro_j.at("causal_replay_only").get<bool>() && cro_j.at("causal_replay_executed").get<bool>() &&
                  !cro_j.at("qualified").get<bool>() && cro_j.at("skipped_legacy_suite3_checks").size() == 2,
              "phase2_report_to_json serializes causal_replay_only and skipped_legacy_suite3_checks explicitly");

        // Refusal: causal_replay_only without diagnostic_smoke refuses release qualification
        auto cro_rel = cro;
        cro_rel.diagnostic_smoke = false;
        check(!evaluate_phase2_qualification(cro_rel, true) && !cro_rel.qualified && !cro_rel.diagnostic_passed &&
                  cro_rel.qualification_reason == "causal_replay_only_refuses_release_qualification",
              "causal_replay_only without diagnostic_smoke refuses release qualification");

        // Fail-closed: missing skipped_legacy_suite3_checks or unexecuted causal replay or unexpected park_weights
        auto cro_no_skip = cro;
        cro_no_skip.skipped_legacy_suite3_checks.clear();
        check(!evaluate_phase2_qualification(cro_no_skip, true) && !cro_no_skip.diagnostic_passed &&
                  cro_no_skip.qualification_reason == "causal_replay_only_missing_skipped_legacy_suite3_checks",
              "causal_replay_only rejects empty skipped_legacy_suite3_checks");

        auto cro_no_exec = cro;
        cro_no_exec.causal_replay_executed = false;
        check(!evaluate_phase2_qualification(cro_no_exec, true) && !cro_no_exec.diagnostic_passed &&
                  cro_no_exec.qualification_reason == "causal_replay_not_executed",
              "causal_replay_only rejects unexecuted causal replay");

        auto cro_parked = cro;
        cro_parked.budget.post_park_freed_bytes = 1024;
        check(!evaluate_phase2_qualification(cro_parked, true) && !cro_parked.diagnostic_passed &&
                  cro_parked.qualification_reason == "causal_replay_only_unexpected_legacy_suite3_state",
              "causal_replay_only rejects non-zero legacy Suite 3 post_park_freed_bytes");
      }
    }

    // -------------------------------------------------------------------------
    // 7. Synthetic CPU Shared-Router-Input & Causal Route-Imposition Harness
    // -------------------------------------------------------------------------
    {
      TempDirGuard tg_causal("glm5_causal_cpu");
      const auto gguf_path = tg_causal.dir / "synth_causal.gguf";
      // 4 layers: L0 dense (KDA), L1..L3 MoE (KDA, KDA, DSA), H=4, V=8, n_expert=6, k_used=2
      std::vector<SimpleGgufKV> kvs;
      auto kv_bool_c = [](std::string k, bool v) -> SimpleGgufKV {
        std::vector<std::uint8_t> b;
        put_u32(b, 7);
        b.push_back(v ? 1 : 0);
        return {std::move(k), std::move(b)};
      };
      auto kv_i32_arr_c = [](std::string k, std::initializer_list<std::int32_t> vs) -> SimpleGgufKV {
        std::vector<std::uint8_t> b;
        put_u32(b, 9);
        put_u32(b, 5);
        put_u64(b, vs.size());
        for (std::int32_t v : vs) put_i32(b, v);
        return {std::move(k), std::move(b)};
      };
      auto kv_f32_arr_c = [](std::string k, std::initializer_list<float> vs) -> SimpleGgufKV {
        std::vector<std::uint8_t> b;
        put_u32(b, 9);
        put_u32(b, 6);
        put_u64(b, vs.size());
        for (float v : vs) put_f32(b, v);
        return {std::move(k), std::move(b)};
      };
      kvs.push_back(kv_str("general.architecture", "glm5-next"));
      kvs.push_back(kv_u32("general.alignment", 32));
      kvs.push_back(kv_u32("glm5-next.embedding_length", 4));
      kvs.push_back(kv_u32("glm5-next.block_count", 4));
      kvs.push_back(kv_u32("glm5-next.vocab_size", 8));
      kvs.push_back(kv_u32("glm5-next.attention.head_count", 1));
      kvs.push_back(kv_i32_arr_c("glm5-next.attention.head_count_kv", {0, 0, 0, 1}));
      kvs.push_back(kv_u32("glm5-next.attention.key_length_mla", 4));
      kvs.push_back(kv_u32("glm5-next.attention.value_length_mla", 4));
      kvs.push_back(kv_u32("glm5-next.attention.q_lora_rank", 4));
      kvs.push_back(kv_u32("glm5-next.attention.kv_lora_rank", 4));
      kvs.push_back(kv_u32("glm5-next.rope.dimension_count", 0));
      kvs.push_back(kv_u32("glm5-next.ssm.conv_kernel", 4));
      kvs.push_back(kv_u32("glm5-next.kda.head_dim", 4));
      kvs.push_back(kv_f32("glm5-next.kda.gate_lower_bound", -5.0f));
      kvs.push_back(kv_u32("glm5-next.expert_count", 6));
      kvs.push_back(kv_u32("glm5-next.expert_used_count", 2));
      kvs.push_back(kv_i32_arr_c("glm5-next.expert_feed_forward_length", {4, 4, 4, 4}));
      kvs.push_back(kv_u32("glm5-next.expert_shared_count", 1));
      kvs.push_back(kv_u32("glm5-next.leading_dense_block_count", 1));
      kvs.push_back(kv_u32("glm5-next.feed_forward_length", 4));
      kvs.push_back(kv_f32("glm5-next.expert_weights_scale", 2.5f));
      kvs.push_back(kv_bool_c("glm5-next.expert_weights_norm", true));
      kvs.push_back(kv_u32("glm5-next.expert_gating_func", 2));
      kvs.push_back(kv_u32("glm5-next.attention.indexer.head_count", 1));
      kvs.push_back(kv_u32("glm5-next.attention.indexer.key_length", 4));
      kvs.push_back(kv_u32("glm5-next.attention.indexer.top_k", 2));
      kvs.push_back(kv_u32("glm5-next.attention.indexer.kpool", 2));
      kvs.push_back(kv_bool_c("glm5-next.attention.indexer.kpool_select_tail", true));
      kvs.push_back(kv_i32_arr_c("glm5-next.attention.indexer.types", {1, 1, 1, 1}));
      kvs.push_back(kv_u32("glm5-next.hyper_connection.count", 4));
      kvs.push_back(kv_u32("glm5-next.hyper_connection.sinkhorn_iterations", 3));
      kvs.push_back(kv_f32("glm5-next.hyper_connection.epsilon", 1e-6f));
      kvs.push_back(kv_f32_arr_c("glm5-next.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f, 10.0f}));
      kvs.push_back(kv_f32_arr_c("glm5-next.swiglu_clamp_shexp", {10.0f, 10.0f, 10.0f, 10.0f}));

      std::vector<SimpleGgufTensor> ts;
      std::uint32_t rng_state = 20261126u;
      auto next_f = [&]() -> float {
        rng_state = rng_state * 1664525u + 1013904223u;
        const float u = static_cast<float>((rng_state >> 8) & 0xFFFFu) / 65536.0f;
        return (u - 0.5f) * 0.6f;
      };
      auto add_f32 = [&](std::string name, std::vector<std::uint64_t> dims, bool ones = false) {
        std::size_t n = 1;
        for (auto d : dims) n *= static_cast<std::size_t>(d);
        std::vector<std::uint8_t> raw;
        raw.reserve(n * 4);
        for (std::size_t i = 0; i < n; ++i) put_f32(raw, ones ? 1.0f : next_f());
        ts.push_back({std::move(name), std::move(dims), 0u, std::move(raw)});
      };
      add_f32("token_embd.weight", {4, 8});
      add_f32("output_norm.weight", {4}, true);
      add_f32("output.weight", {4, 8});
      for (int il = 0; il < 4; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_f32(p + "attn_norm.weight", {4}, true);
        add_f32(p + "ffn_norm.weight", {4}, true);
        add_f32(p + "hc_attn_fn.weight", {16, 24});
        add_f32(p + "hc_attn_base.weight", {24});
        add_f32(p + "hc_attn_scale.weight", {3}, true);
        add_f32(p + "hc_ffn_fn.weight", {16, 24});
        add_f32(p + "hc_ffn_base.weight", {24});
        add_f32(p + "hc_ffn_scale.weight", {3}, true);
        if (il < 3) {
          add_f32(p + "attn_q.weight", {4, 4});
          add_f32(p + "attn_k.weight", {4, 4});
          add_f32(p + "attn_v.weight", {4, 4});
          add_f32(p + "ssm_conv1d_q.weight", {4, 1, 4});
          add_f32(p + "ssm_conv1d_k.weight", {4, 1, 4});
          add_f32(p + "ssm_conv1d_v.weight", {4, 1, 4});
          add_f32(p + "ssm_f_a.weight", {4, 4});
          add_f32(p + "ssm_f_b.weight", {4, 4});
          add_f32(p + "ssm_dt.bias", {4});
          add_f32(p + "ssm_a", {1});
          add_f32(p + "ssm_beta.weight", {4, 1});
          add_f32(p + "ssm_g_a.weight", {4, 4});
          add_f32(p + "ssm_g_b.weight", {4, 4});
          add_f32(p + "ssm_norm.weight", {4}, true);
        } else {
          add_f32(p + "attn_q_a.weight", {4, 4});
          add_f32(p + "attn_q_a_norm.weight", {4}, true);
          add_f32(p + "attn_q_b.weight", {4, 4});
          add_f32(p + "attn_kv_a_mqa.weight", {4, 4});
          add_f32(p + "attn_kv_a_norm.weight", {4}, true);
          add_f32(p + "attn_k_b.weight", {4, 4, 1});
          add_f32(p + "attn_v_b.weight", {4, 4, 1});
          add_f32(p + "indexer.attn_q_b.weight", {4, 4});
          add_f32(p + "indexer.attn_k.weight", {4, 4});
          add_f32(p + "indexer.k_norm.weight", {4}, true);
          add_f32(p + "indexer.k_norm.bias", {4});
          add_f32(p + "indexer_compressor_gate.weight", {4, 4});
          add_f32(p + "indexer_compressor_ape.weight", {4, 2});
          add_f32(p + "indexer.proj.weight", {4, 1});
        }
        add_f32(p + "attn_output.weight", {4, 4});
        if (il == 0) {
          add_f32(p + "ffn_gate.weight", {4, 4});
          add_f32(p + "ffn_up.weight", {4, 4});
          add_f32(p + "ffn_down.weight", {4, 4});
        } else {
          add_f32(p + "ffn_gate_inp.weight", {4, 6});
          add_f32(p + "exp_probs_b.bias", {6});
          add_f32(p + "ffn_gate_exps.weight", {4, 4, 6});
          add_f32(p + "ffn_up_exps.weight", {4, 4, 6});
          add_f32(p + "ffn_down_exps.weight", {4, 4, 6});
          add_f32(p + "ffn_gate_shexp.weight", {4, 4});
          add_f32(p + "ffn_up_shexp.weight", {4, 4});
          add_f32(p + "ffn_down_shexp.weight", {4, 4});
        }
      }
      write_gguf_file(gguf_path, kvs, ts);

      Glm5GgufSet cset(gguf_path);
      const Glm5Config ccfg = Glm5Config::from_gguf_metadata(cset.metadata());
      const std::vector<std::int32_t> toks = {0, 1, 2, 3, 4, 5};
      const int T = static_cast<int>(toks.size());
      const int n_moe = ccfg.num_moe_layers();  // 3 (L1, L2, L3)
      const int ne = ccfg.n_expert;             // 6
      const int ku = ccfg.n_expert_used;        // 2

      Glm5ForwardTrace tr_unmod;
      const auto logits_unmod = glm5_forward_cpu(ccfg, cset, toks, &tr_unmod);
      Glm5RouteOverrideSpec empty_ov;
      Glm5ForwardTrace tr_c0;
      const auto logits_c0 = glm5_forward_cpu(ccfg, cset, toks, &tr_c0, {}, &empty_ov);
      check(logits_unmod == logits_c0, "Empty Glm5RouteOverrideSpec is bitwise identical to unmodified glm5_forward_cpu");

      // Pack [T, n_moe, H] ffn_norm and pack [T, n_moe, ...] routing tensors from trace
      auto pack_trace = [&](const Glm5ForwardTrace& tr, std::vector<float>& ffn_norm_out,
                            std::vector<std::int32_t>& topk_out, std::vector<float>& biased_out,
                            std::vector<float>& logits_out, std::vector<float>& weights_out) {
        ffn_norm_out.resize(static_cast<std::size_t>(T) * n_moe * ccfg.n_embd);
        topk_out.resize(static_cast<std::size_t>(T) * n_moe * ku);
        biased_out.resize(static_cast<std::size_t>(T) * n_moe * ne);
        logits_out.resize(static_cast<std::size_t>(T) * n_moe * ne);
        weights_out.resize(static_cast<std::size_t>(T) * n_moe * ku);
        for (int m = 0; m < n_moe; ++m) {
          const int il = ccfg.n_layer_dense_lead + m;
          const auto& fn = tr.seams.at("ffn_norm-" + std::to_string(il));
          const auto& tk = tr.int_seams.at("ffn_moe_topk-" + std::to_string(il));
          const auto& bs = tr.seams.at("ffn_moe_probs_biased-" + std::to_string(il));
          const auto& lg = tr.seams.at("ffn_moe_logits-" + std::to_string(il));
          const auto& wt = tr.seams.at("ffn_moe_weights-" + std::to_string(il));
          for (int p = 0; p < T; ++p) {
            const std::size_t r = static_cast<std::size_t>(p) * n_moe + m;
            std::copy_n(fn.data() + p * ccfg.n_embd, ccfg.n_embd, ffn_norm_out.data() + r * ccfg.n_embd);
            std::copy_n(tk.data() + p * ku, ku, topk_out.data() + r * ku);
            std::copy_n(bs.data() + p * ne, ne, biased_out.data() + r * ne);
            std::copy_n(lg.data() + p * ne, ne, logits_out.data() + r * ne);
            std::copy_n(wt.data() + p * ku, ku, weights_out.data() + r * ku);
          }
        }
      };

      std::vector<float> c0_ffn_norm, c0_biased, c0_rlogits, c0_rweights;
      std::vector<std::int32_t> c0_topk;
      pack_trace(tr_c0, c0_ffn_norm, c0_topk, c0_biased, c0_rlogits, c0_rweights);

      // Shared-router-input replay on exact ffn_norm must match end-to-end trace bitwise
      const auto shared_res = glm5_eval_router_shared_inputs_cpu(ccfg, cset, c0_ffn_norm, T);
      check(shared_res.topk_ids == c0_topk && shared_res.biased_scores == c0_biased &&
                shared_res.logits == c0_rlogits && shared_res.topk_weights == c0_rweights,
            "glm5_eval_router_shared_inputs_cpu matches end-to-end router seams bitwise across all layers/positions");

      const auto shared_audit = audit_shared_router_inputs(
          "native_cpu", "reference_cpu", shared_res.topk_ids, c0_topk, shared_res.biased_scores, c0_biased,
          shared_res.logits, c0_rlogits, shared_res.topk_weights, c0_rweights, T, n_moe, ne, ku, 1e-6, 1e-4,
          ccfg.n_layer_dense_lead);
      const auto shared_j = shared_router_audit_to_json(shared_audit);
      check(shared_audit.routing_audit.exact_matched_rows == T * n_moe &&
                shared_audit.overall_biased_score_residual.max_abs == 0.0 &&
                shared_audit.per_layer.at(0).is_first_moe_layer_diagnostic &&
                !shared_audit.per_layer.at(1).is_first_moe_layer_diagnostic &&
                shared_j.at("per_layer").at(0).at("is_first_moe_layer_diagnostic").get<bool>(),
            "audit_shared_router_inputs reports 100% exact parity, zero residual, and first-layer diagnostic label");

      // Pick a distinct replacement expert at (L1, pos=2) and (L1, pos=4)
      auto pick_alt_set = [&](int pos, std::vector<std::int32_t>& out_nat_only, std::vector<std::int32_t>& out_ora_only) {
        const std::size_t off = (static_cast<std::size_t>(pos) * n_moe + 0) * ku;
        const std::int32_t keep = c0_topk[off];
        const std::int32_t drop = c0_topk[off + 1];
        std::int32_t add = -1;
        for (int e = 0; e < ne; ++e) {
          if (e != keep && e != drop) {
            add = e;
            break;
          }
        }
        out_nat_only = {drop};
        out_ora_only = {add};
        return std::vector<std::int32_t>{keep, add};
      };
      std::vector<std::int32_t> nat_only_p2, ora_only_p2, nat_only_p4, ora_only_p4;
      const auto imp_p2 = pick_alt_set(2, nat_only_p2, ora_only_p2);
      const auto imp_p4 = pick_alt_set(4, nat_only_p4, ora_only_p4);

      // C1: ids_only at (L1, pos=2) — must preserve pos 0..1 bitwise across ALL layers, and change pos >= 2!
      Glm5RouteOverrideSpec c1_spec;
      c1_spec.arm_id = "C1_impose_L1_pos2_ids";
      c1_spec.intervention_family = "ids_only";
      c1_spec.entries.push_back({1, 2, imp_p2, nat_only_p2, ora_only_p2, {}, {}, false});
      Glm5ForwardTrace tr_c1;
      const auto logits_c1 = glm5_forward_cpu(ccfg, cset, toks, &tr_c1, {}, &c1_spec);
      std::vector<float> c1_fn, c1_biased, c1_rl, c1_rw;
      std::vector<std::int32_t> c1_topk;
      pack_trace(tr_c1, c1_fn, c1_topk, c1_biased, c1_rl, c1_rw);
      check(logits_c1 != logits_c0, "C1 ids_only override changes downstream logits");

      // C2: ids_only at (L1, pos=4) — must preserve pos 0..3 bitwise across ALL layers!
      Glm5RouteOverrideSpec c2_spec;
      c2_spec.arm_id = "C2_impose_L1_pos4_ids";
      c2_spec.intervention_family = "ids_only";
      c2_spec.entries.push_back({1, 4, imp_p4, nat_only_p4, ora_only_p4, {}, {}, false});
      Glm5ForwardTrace tr_c2;
      (void)glm5_forward_cpu(ccfg, cset, toks, &tr_c2, {}, &c2_spec);
      std::vector<float> c2_fn, c2_biased, c2_rl, c2_rw;
      std::vector<std::int32_t> c2_topk;
      pack_trace(tr_c2, c2_fn, c2_topk, c2_biased, c2_rl, c2_rw);

      // W3: ids_and_oracle_weights_separate at (L1, pos=2) with REVERSED oracle_weight_expert_ids order!
      Glm5RouteOverrideSpec w3_order_a;
      w3_order_a.arm_id = "W3_a";
      w3_order_a.intervention_family = "ids_and_oracle_weights_separate";
      w3_order_a.entries.push_back({1, 2, imp_p2, nat_only_p2, ora_only_p2, {imp_p2[0], imp_p2[1]}, {1.75f, 0.75f}, true});
      Glm5RouteOverrideSpec w3_order_b = w3_order_a;
      w3_order_b.entries[0].oracle_weight_expert_ids = {imp_p2[1], imp_p2[0]};
      w3_order_b.entries[0].oracle_weights = {0.75f, 1.75f};
      const auto logits_w3_a = glm5_forward_cpu(ccfg, cset, toks, nullptr, {}, &w3_order_a);
      const auto logits_w3_b = glm5_forward_cpu(ccfg, cset, toks, nullptr, {}, &w3_order_b);
      check(logits_w3_a == logits_w3_b && logits_w3_a != logits_c1,
            "W3 pairs oracle weights strictly by expert ID (order-invariant) and differs from ids_only native weights");

      // Fail-closed assertions on wrong native-only / oracle-only IDs or missing oracle weight expert ID
      Glm5RouteOverrideSpec bad_nat = c1_spec;
      bad_nat.entries[0].expected_native_only_ids = {imp_p2[0]};
      expect_throw([&] { (void)glm5_forward_cpu(ccfg, cset, toks, nullptr, {}, &bad_nat); },
                   "Route override fails closed on wrong expected_native_only_ids");
      Glm5RouteOverrideSpec bad_wt = w3_order_a;
      bad_wt.entries[0].oracle_weight_expert_ids = {imp_p2[0], nat_only_p2[0]};
      expect_throw([&] { (void)glm5_forward_cpu(ccfg, cset, toks, nullptr, {}, &bad_wt); },
                   "W3 route override fails closed when imposed expert ID missing from oracle_weight_expert_ids");

      // Audit C1 against synthetic reference = C1 (with L3/pos=1 flipped in ref as a negative control!)
      std::vector<std::int32_t> syn_ref_topk = c1_topk;
      std::vector<float> syn_ref_biased = c1_biased;
      // Introduce an unexplained mismatch at negative-control site (L3, pos=1) in syn_ref
      const std::size_t nc_row = static_cast<std::size_t>(1) * n_moe + 2;
      const std::int32_t nc_keep = c0_topk[nc_row * ku];
      const std::int32_t nc_nat_only = c0_topk[nc_row * ku + 1];
      std::int32_t nc_ora_only = -1;
      for (int e = 0; e < ne; ++e) {
        if (e != nc_keep && e != nc_nat_only) {
          nc_ora_only = e;
          break;
        }
      }
      syn_ref_topk[nc_row * ku + 1] = nc_ora_only;
      syn_ref_biased[nc_row * ne + nc_ora_only] = syn_ref_biased[nc_row * ne + nc_nat_only] + 0.5f;
      // Also introduce a mismatch at (L2, pos=5) in syn_ref matching C0 (so C1 creates a newly_introduced mismatch if C1 changed it, or test synthetic delta explicitly)
      const std::vector<std::pair<int, int>> c1_sites = {{1, 2}};
      const std::vector<std::int32_t> exp_nc_nat = {nc_nat_only};
      const std::vector<std::int32_t> exp_nc_ora = {nc_ora_only};
      const auto aud_c1 = audit_causal_intervention_arm(
          "C1_impose_L1_pos2_ids", "ids_only", "syn_ref", c1_topk, c1_biased, c0_topk, c0_biased, syn_ref_topk,
          syn_ref_biased, T, n_moe, ne, ku, c1_sites, 1, 3, 1, exp_nc_nat, exp_nc_ora, 1e-6, 1e-4,
          ccfg.n_layer_dense_lead);
      check(aud_c1.imposed_sites_count == 1 && aud_c1.all_imposed_sites_matched_ref &&
                aud_c1.free_rows_total == T * n_moe - 1 &&
                aud_c1.negative_control.all_prefix_positions_bitwise_equal &&
                aud_c1.negative_control.target_topk_bitwise_equal_vs_control &&
                aud_c1.negative_control.target_scores_bitwise_equal_vs_control &&
                aud_c1.negative_control.target_expected_id_diff_matched &&
                aud_c1.still_mismatched_count >= 1,
            "audit_causal_intervention_arm verifies imposed site, bitwise prefix invariance, and L3/pos1 negative control");

      // C2 invariance up to pos=3
      const std::vector<std::pair<int, int>> c2_sites = {{1, 4}};
      const auto aud_c2 = audit_causal_intervention_arm(
          "C2_impose_L1_pos4_ids", "ids_only", "syn_ref", c2_topk, c2_biased, c0_topk, c0_biased, syn_ref_topk,
          syn_ref_biased, T, n_moe, ne, ku, c2_sites, 3, 3, 1, exp_nc_nat, exp_nc_ora, 1e-6, 1e-4,
          ccfg.n_layer_dense_lead);
      check(aud_c2.negative_control.all_prefix_positions_bitwise_equal &&
                aud_c2.negative_control.max_invariant_pos == 3,
            "C2 override at pos=4 preserves all positions pos=0..3 bitwise across every MoE layer");

      // Negative test: perturb 1 ULP at negative control site -> must fail bitwise invariance check!
      auto c1_biased_bad = c1_biased;
      c1_biased_bad[nc_row * ne] = std::nextafter(c1_biased_bad[nc_row * ne], 100.0f);
      const auto aud_bad_nc = audit_causal_intervention_arm(
          "C1_bad_nc", "ids_only", "syn_ref", c1_topk, c1_biased_bad, c0_topk, c0_biased, syn_ref_topk,
          syn_ref_biased, T, n_moe, ne, ku, c1_sites, 1, 3, 1, exp_nc_nat, exp_nc_ora, 1e-6, 1e-4,
          ccfg.n_layer_dense_lead);
      check(!aud_bad_nc.negative_control.all_prefix_positions_bitwise_equal &&
                !aud_bad_nc.negative_control.target_scores_bitwise_equal_vs_control &&
                aud_bad_nc.negative_control.prefix_score_diff_elements == 1,
            "Negative control fails closed on a single-ULP score perturbation at invariant prefix site");

      // 4-way partition test: recovered_from_control_mismatch vs newly_introduced_mismatch
      auto arm_delta_tk = c0_topk;
      auto arm_delta_sc = c0_biased;
      auto ref_delta_tk = c0_topk;
      auto ref_delta_sc = c0_biased;
      // Row (pos=3, m=0): control mismatches ref, arm recovers to match ref!
      const std::size_t rec_row = static_cast<std::size_t>(3) * n_moe + 0;
      ref_delta_tk[rec_row * ku + 1] = (c0_topk[rec_row * ku + 1] + 2) % ne;
      if (ref_delta_tk[rec_row * ku + 1] == ref_delta_tk[rec_row * ku]) {
        ref_delta_tk[rec_row * ku + 1] = (ref_delta_tk[rec_row * ku + 1] + 1) % ne;
      }
      ref_delta_sc[rec_row * ne + ref_delta_tk[rec_row * ku + 1]] += 1.0f;
      arm_delta_tk[rec_row * ku + 1] = ref_delta_tk[rec_row * ku + 1];
      arm_delta_sc[rec_row * ne + arm_delta_tk[rec_row * ku + 1]] += 1.0f;
      // Row (pos=4, m=1): control matches ref, arm introduces a NEW mismatch!
      const std::size_t new_row = static_cast<std::size_t>(4) * n_moe + 1;
      arm_delta_tk[new_row * ku + 1] = (c0_topk[new_row * ku + 1] + 2) % ne;
      if (arm_delta_tk[new_row * ku + 1] == arm_delta_tk[new_row * ku]) {
        arm_delta_tk[new_row * ku + 1] = (arm_delta_tk[new_row * ku + 1] + 1) % ne;
      }
      arm_delta_sc[new_row * ne + arm_delta_tk[new_row * ku + 1]] += 1.0f;
      const auto aud_4way = audit_causal_intervention_arm(
          "delta_test", "ids_only", "ref", arm_delta_tk, arm_delta_sc, c0_topk, c0_biased, ref_delta_tk,
          ref_delta_sc, T, n_moe, ne, ku, {}, 2, 3, 1, {}, {}, 1e-6, 1e-4, ccfg.n_layer_dense_lead);
      const auto aud_4way_j = causal_arm_audit_to_json(aud_4way);
      check(aud_4way.recovered_from_control_mismatch_count == 1 && aud_4way.newly_introduced_mismatch_count == 1 &&
                aud_4way.still_mismatched_count == 0 && aud_4way.still_matched_count == T * n_moe - 2 &&
                aud_4way_j.at("intervention_effect_vs_control").at("recovered_from_control_mismatch").get<int>() == 1 &&
                aud_4way_j.at("intervention_effect_vs_control").at("newly_introduced_mismatch").get<int>() == 1,
            "audit_causal_intervention_arm cleanly separates recovered baseline mismatches from newly introduced mismatches");

      // Separate rank-slot vs expert-ID-aligned weight residual tests:
      // Row 0: exact top-k set with internal rank swap (simulating L16/pos1 & L44/pos4)
      // Row 1: boundary replacement (1 expert swapped out, shifting denominator on the remaining shared expert, simulating L20/pos8)
      // Row 2: exact top-k set in identical rank order
      {
        const std::vector<std::int32_t> g_tk = {2, 1, 4, 3, 0, 5};
        const std::vector<std::int32_t> r_tk = {1, 2, 4, 5, 0, 5};
        const std::vector<float> g_w = {0.30001f, 0.70002f, 0.55f, 0.45f, 0.60000f, 0.40001f};
        const std::vector<float> r_w = {0.70000f, 0.30000f, 0.50f, 0.50f, 0.60000f, 0.40000f};
        const auto slot_st = compute_router_residual_stats(g_w, r_w);
        const auto id_st = compute_expert_id_aligned_weight_residual(g_tk, r_tk, g_w, r_w, 3, 2);
        check(slot_st.max_abs > 0.39 &&
                  id_st.total_rows == 3 &&
                  id_st.exact_set_rows == 2 &&
                  id_st.internal_rank_swap_rows == 1 &&
                  id_st.mismatched_set_rows == 1 &&
                  id_st.matched_expert_pairs_count == 5 &&
                  id_st.unmatched_expert_slots_count == 1 &&
                  std::fabs(id_st.all_matched_pairs_residual.max_abs - 0.05) < 1e-5 &&
                  id_st.exact_set_rows_residual.count == 4 &&
                  id_st.exact_set_rows_residual.max_abs < 3e-5,
              "Rank-slot vs expert-ID-aligned weight residual separates internal rank swaps and boundary denominator shift from exact-set error");

        // Duplicate expert ID must fail closed
        const std::vector<std::int32_t> dup_tk = {1, 1};
        const std::vector<float> dup_w = {0.5f, 0.5f};
        expect_throw([&] { (void)compute_expert_id_aligned_weight_residual(dup_tk, dup_tk, dup_w, dup_w, 1, 2); },
                     "compute_expert_id_aligned_weight_residual fails closed on duplicate expert IDs");

        // Shared router JSON must declare rank_slot and expert_id_aligned weight residuals separately
        check(shared_j.at("weight_error_metrics_declared_separately").get<bool>() &&
                  shared_j.contains("overall_rank_slot_weight_residual") &&
                  shared_j.contains("overall_expert_id_aligned_weight_residual") &&
                  !shared_j.contains("overall_weight_residual") &&
                  shared_j.at("per_layer").at(0).contains("rank_slot_weight_residual") &&
                  shared_j.at("per_layer").at(0).contains("expert_id_aligned_weight_residual"),
              "shared_router_audit_to_json declares rank_slot and expert_id_aligned weight errors separately");
      }

      // Paired-control causal-cone invariance (C3 -> C4 at later layer/pos -> C5 at later layer)
      {
        auto alt_at_layer_pos = [&](const std::vector<std::int32_t>& base_tk, int layer_id, int pos,
                                    std::vector<std::int32_t>& out_nat, std::vector<std::int32_t>& out_ora) {
          const int m = layer_id - ccfg.n_layer_dense_lead;
          const std::size_t off = (static_cast<std::size_t>(pos) * n_moe + m) * ku;
          const std::int32_t keep = base_tk[off];
          const std::int32_t drop = base_tk[off + 1];
          std::int32_t add = -1;
          for (int e = 0; e < ne; ++e) {
            if (e != keep && e != drop) {
              add = e;
              break;
            }
          }
          out_nat = {drop};
          out_ora = {add};
          return std::vector<std::int32_t>{keep, add};
        };

        // Synthetic C3: impose (L1, pos=1) and (L1, pos=4)
        std::vector<std::int32_t> n_l1p1, o_l1p1, n_l1p4, o_l1p4;
        const auto imp_l1p1 = alt_at_layer_pos(c0_topk, 1, 1, n_l1p1, o_l1p1);
        const auto imp_l1p4 = alt_at_layer_pos(c0_topk, 1, 4, n_l1p4, o_l1p4);
        Glm5RouteOverrideSpec sp_c3_syn{"C3_syn", "ids_only",
                                        {{1, 1, imp_l1p1, n_l1p1, o_l1p1, {}, {}, false},
                                         {1, 4, imp_l1p4, n_l1p4, o_l1p4, {}, {}, false}}};
        Glm5ForwardTrace tr_c3_syn;
        (void)glm5_forward_cpu(ccfg, cset, toks, &tr_c3_syn, {}, &sp_c3_syn);
        std::vector<float> c3s_fn, c3s_bs, c3s_rl, c3s_rw;
        std::vector<std::int32_t> c3s_tk;
        pack_trace(tr_c3_syn, c3s_fn, c3s_tk, c3s_bs, c3s_rl, c3s_rw);

        // Synthetic C4: C3 + single intervention at (L2, pos=3)
        std::vector<std::int32_t> n_l2p3, o_l2p3;
        const auto imp_l2p3 = alt_at_layer_pos(c3s_tk, 2, 3, n_l2p3, o_l2p3);
        Glm5RouteOverrideSpec sp_c4_syn = sp_c3_syn;
        sp_c4_syn.arm_id = "C4_syn";
        sp_c4_syn.entries.push_back({2, 3, imp_l2p3, n_l2p3, o_l2p3, {}, {}, false});
        Glm5ForwardTrace tr_c4_syn;
        (void)glm5_forward_cpu(ccfg, cset, toks, &tr_c4_syn, {}, &sp_c4_syn);
        std::vector<float> c4s_fn, c4s_bs, c4s_rl, c4s_rw;
        std::vector<std::int32_t> c4s_tk;
        pack_trace(tr_c4_syn, c4s_fn, c4s_tk, c4s_bs, c4s_rl, c4s_rw);

        // Synthetic C5: C4 + single intervention at (L3, pos=2)
        std::vector<std::int32_t> n_l3p2, o_l3p2;
        const auto imp_l3p2 = alt_at_layer_pos(c4s_tk, 3, 2, n_l3p2, o_l3p2);
        Glm5RouteOverrideSpec sp_c5_syn = sp_c4_syn;
        sp_c5_syn.arm_id = "C5_syn";
        sp_c5_syn.entries.push_back({3, 2, imp_l3p2, n_l3p2, o_l3p2, {}, {}, false});
        Glm5ForwardTrace tr_c5_syn;
        (void)glm5_forward_cpu(ccfg, cset, toks, &tr_c5_syn, {}, &sp_c5_syn);
        std::vector<float> c5s_fn, c5s_bs, c5s_rl, c5s_rw;
        std::vector<std::int32_t> c5s_tk;
        pack_trace(tr_c5_syn, c5s_fn, c5s_tk, c5s_bs, c5s_rl, c5s_rw);

        const std::vector<std::pair<int, int>> sites_c4 = {{1, 1}, {1, 4}, {2, 3}};
        const auto aud_c4_vs_c3 = audit_causal_intervention_arm(
            "C4_syn", "ids_only", "ref_c4", c4s_tk, c4s_bs, c3s_tk, c3s_bs, c4s_tk, c4s_bs, T, n_moe, ne, ku,
            sites_c4, 2, 3, 0, {}, {}, 1e-6, 1e-4, ccfg.n_layer_dense_lead, "C3_syn", 1, 2);
        check(aud_c4_vs_c3.control_arm_id == "C3_syn" &&
                  aud_c4_vs_c3.all_imposed_sites_matched_ref &&
                  aud_c4_vs_c3.negative_control.all_prefix_positions_bitwise_equal &&
                  aud_c4_vs_c3.negative_control.all_prefix_layers_bitwise_equal &&
                  aud_c4_vs_c3.negative_control.same_layer_free_positions_bitwise_equal &&
                  aud_c4_vs_c3.negative_control.target_topk_bitwise_equal_vs_control &&
                  aud_c4_vs_c3.negative_control.target_scores_bitwise_equal_vs_control,
              "C4 vs paired-control C3 satisfies full causal-cone invariance (pos0..2, L1 all pos, L2 free pos, L3/pos0)");

        const std::vector<std::pair<int, int>> sites_c5 = {{1, 1}, {1, 4}, {2, 3}, {3, 2}};
        const auto aud_c5_vs_c4 = audit_causal_intervention_arm(
            "C5_syn", "ids_only", "ref_c5", c5s_tk, c5s_bs, c4s_tk, c4s_bs, c5s_tk, c5s_bs, T, n_moe, ne, ku,
            sites_c5, 1, 3, 0, {}, {}, 1e-6, 1e-4, ccfg.n_layer_dense_lead, "C4_syn", 2, 3);
        check(aud_c5_vs_c4.control_arm_id == "C4_syn" &&
                  aud_c5_vs_c4.all_imposed_sites_matched_ref &&
                  aud_c5_vs_c4.negative_control.all_prefix_positions_bitwise_equal &&
                  aud_c5_vs_c4.negative_control.all_prefix_layers_bitwise_equal &&
                  aud_c5_vs_c4.negative_control.same_layer_free_positions_bitwise_equal,
              "C5 vs paired-control C4 satisfies full causal-cone invariance (pos0..1, L1..L2 all pos, L3 free pos)");

        // Negative tests: 1-ULP perturbation in upstream layer L1 at pos=5, and in same layer L2 at free pos=4
        auto c4s_bs_bad_up = c4s_bs;
        const std::size_t up_row = static_cast<std::size_t>(5) * n_moe + 0;  // L1, pos=5
        c4s_bs_bad_up[up_row * ne] = std::nextafter(c4s_bs_bad_up[up_row * ne], 100.0f);
        const auto aud_bad_up = audit_causal_intervention_arm(
            "C4_bad_up", "ids_only", "ref_c4", c4s_tk, c4s_bs_bad_up, c3s_tk, c3s_bs, c4s_tk, c4s_bs, T, n_moe, ne, ku,
            sites_c4, 2, 3, 0, {}, {}, 1e-6, 1e-4, ccfg.n_layer_dense_lead, "C3_syn", 1, 2);
        check(!aud_bad_up.negative_control.all_prefix_layers_bitwise_equal &&
                  aud_bad_up.negative_control.prefix_layer_score_diff_elements == 1,
              "Causal-cone upstream-layer check fails closed on single-ULP drift at L1/pos5");

        auto c4s_bs_bad_same = c4s_bs;
        const std::size_t same_row = static_cast<std::size_t>(4) * n_moe + 1;  // L2, free pos=4
        c4s_bs_bad_same[same_row * ne] = std::nextafter(c4s_bs_bad_same[same_row * ne], 100.0f);
        const auto aud_bad_same = audit_causal_intervention_arm(
            "C4_bad_same", "ids_only", "ref_c4", c4s_tk, c4s_bs_bad_same, c3s_tk, c3s_bs, c4s_tk, c4s_bs, T, n_moe, ne,
            ku, sites_c4, 2, 3, 0, {}, {}, 1e-6, 1e-4, ccfg.n_layer_dense_lead, "C3_syn", 1, 2);
        check(!aud_bad_same.negative_control.same_layer_free_positions_bitwise_equal &&
                  aud_bad_same.negative_control.same_layer_free_score_diff_elements == 1,
              "Causal-cone same-layer free-position check fails closed on single-ULP drift at L2/pos4");
      }

      // Deterministic C5 (L41/pos5) residual-warrant gate unit tests
      {
        auto make_clean_c4_pair = []() {
          Glm5CausalArmAuditReport a0;
          a0.all_imposed_sites_matched_ref = true;
          a0.free_unexplained_flip_rows = 4;
          a0.newly_introduced_mismatch_count = 0;
          a0.negative_control.all_prefix_positions_bitwise_equal = true;
          a0.negative_control.all_prefix_layers_bitwise_equal = true;
          a0.negative_control.same_layer_free_positions_bitwise_equal = true;
          a0.negative_control.target_topk_bitwise_equal_vs_control = true;
          a0.negative_control.target_scores_bitwise_equal_vs_control = true;
          a0.negative_control.target_expected_id_diff_matched = true;
          for (int p = 0; p < 16; ++p) {
            Glm5CausalPositionSummary ps;
            ps.position = p;
            ps.unexplained_flip_layers = (p == 3 || p == 6) ? 1 : (p == 5 ? 2 : 0);
            a0.per_position.push_back(ps);
          }
          a0.still_mismatched_rows.push_back({3, 39, 42, "unexplained_flip", "unexplained_flip", {172}, {77}, 1.7e-4});
          a0.still_mismatched_rows.push_back({5, 38, 41, "unexplained_flip", "unexplained_flip", {150}, {50}, 1.7e-4});
          a0.still_mismatched_rows.push_back({5, 41, 44, "unexplained_flip", "unexplained_flip", {286}, {78}, 9.2e-3});
          a0.still_mismatched_rows.push_back({6, 39, 42, "unexplained_flip", "unexplained_flip", {235}, {252}, 4.1e-3});
          Glm5CausalArmAuditReport a3 = a0;
          a3.recovered_from_control_mismatch_count = 71;
          return std::make_pair(a0, a3);
        };

        auto [c4_0, c4_3] = make_clean_c4_pair();
        const auto w_ok = evaluate_c5_l41_pos5_warrant(c4_0, c4_3);
        const auto w_ok_j = c5_l41_pos5_warrant_to_json(w_ok);
        check(w_ok.warranted && w_ok.c4_pos8_to_15_free_unexplained == 0 &&
                  w_ok.downstream_pos5_6_sites_present.size() == 2 && w_ok_j.at("warranted").get<bool>(),
              "evaluate_c5_l41_pos5_warrant returns warranted=true when C4 resolves pos8..15 cleanly and retains L41/pos5 + downstream pos5..6");

        // Block 1: unresolved pos8..15 cascade
        auto [c4_unres_0, c4_unres_3] = make_clean_c4_pair();
        c4_unres_0.per_position[10].unexplained_flip_layers = 5;
        c4_unres_0.free_unexplained_flip_rows = 9;
        const auto w_unres = evaluate_c5_l41_pos5_warrant(c4_unres_0, c4_unres_3);
        check(!w_unres.warranted && !w_unres.c4_pos8_to_15_cascade_resolved,
              "evaluate_c5_l41_pos5_warrant blocks C5 when pos8..15 cascade remains unresolved");

        // Block 2: newly introduced mismatch vs C0
        auto [c4_new_0, c4_new_3] = make_clean_c4_pair();
        c4_new_0.newly_introduced_mismatch_count = 1;
        const auto w_new = evaluate_c5_l41_pos5_warrant(c4_new_0, c4_new_3);
        check(!w_new.warranted && !w_new.c4_newly_introduced_zero_vs_c0,
              "evaluate_c5_l41_pos5_warrant blocks C5 when C4 introduces any new mismatch vs C0");

        // Block 3: no downstream pos5..6 mismatch remaining (L44/pos5 and L42/pos6 already matched)
        auto [c4_nods_0, c4_nods_3] = make_clean_c4_pair();
        c4_nods_0.still_mismatched_rows.resize(2);  // only L42/pos3 and L41/pos5
        const auto w_nods = evaluate_c5_l41_pos5_warrant(c4_nods_0, c4_nods_3);
        check(!w_nods.warranted && !w_nods.c4_downstream_pos5_6_mismatch_present,
              "evaluate_c5_l41_pos5_warrant blocks C5 when no downstream L44/pos5 or L42/pos6 mismatch remains");

        // Block 4: L41/pos5 expert IDs changed/absent
        auto [c4_noid_0, c4_noid_3] = make_clean_c4_pair();
        c4_noid_0.still_mismatched_rows[1].native_only_ids = {99};
        const auto w_noid = evaluate_c5_l41_pos5_warrant(c4_noid_0, c4_noid_3);
        check(!w_noid.warranted && !w_noid.c4_l41_pos5_present_with_expected_ids,
              "evaluate_c5_l41_pos5_warrant blocks C5 when L41/pos5 E150->E50 is absent");

        // Block 5: paired-control causal-cone invariance failure
        auto [c4_nc_0, c4_nc_3] = make_clean_c4_pair();
        c4_nc_3.negative_control.same_layer_free_positions_bitwise_equal = false;
        const auto w_nc = evaluate_c5_l41_pos5_warrant(c4_nc_0, c4_nc_3);
        check(!w_nc.warranted && !w_nc.c4_negative_controls_passed,
              "evaluate_c5_l41_pos5_warrant blocks C5 when C4 paired-control invariance fails");

        // Canonical C3 mismatch signature SHA-256 test: order-independent, exact compact UTF-8 JSON, sensitive to site/ID change
        Glm5CausalArmAuditReport sig_a;
        sig_a.still_mismatched_rows.push_back({8, 17, 20, "exact", "boundary_flip", {137}, {172}, 1.2e-4});
        sig_a.newly_introduced_rows.push_back({5, 8, 11, "exact", "boundary_flip", {54, 10}, {137, 2}, 1.1e-4});
        Glm5CausalArmAuditReport sig_b;
        sig_b.still_mismatched_rows.push_back({5, 8, 11, "exact", "boundary_flip", {10, 54}, {2, 137}, 1.1e-4});
        sig_b.still_mismatched_rows.push_back({8, 17, 20, "exact", "boundary_flip", {137}, {172}, 1.2e-4});
        const std::string want_compact = "[[11,5,[10,54],[2,137]],[20,8,[137],[172]]]";
        const std::string want_sha = sha256_to_hex(sha256_bytes(want_compact.data(), want_compact.size()));
        const std::string got_sig_a = compute_causal_mismatch_signature_sha256(sig_a);
        const std::string got_sig_b = compute_causal_mismatch_signature_sha256(sig_b);
        Glm5CausalArmAuditReport sig_alt = sig_b;
        sig_alt.still_mismatched_rows[1].position = 9;  // same row count (2), different site
        const std::string got_sig_alt = compute_causal_mismatch_signature_sha256(sig_alt);
        check(got_sig_a == want_sha && got_sig_b == want_sha && got_sig_alt != want_sha,
              "compute_causal_mismatch_signature_sha256 is canonical, order-invariant, and rejects different sites with identical counts");
      }
    }
  }

  std::cout << "test_glm5_phase2_cpu_prep: checks=" << g_checks << " failures=" << g_failures
            << " real_fixtures=" << (missing_real_fixtures ? "skipped_missing_maya" : "verified") << "\n";
  if (g_failures != 0) return 1;
  if (missing_real_fixtures) return 77;
  return 0;
}
