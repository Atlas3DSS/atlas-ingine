#include "../common/home_path.h"
#include "model/deepseek/block_cpu.h"
#include "model/deepseek/gguf_reader.h"

#include <nlohmann/json.hpp>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace ingine::model::deepseek;

bool write_json_atomic(const std::string& path, const nlohmann::ordered_json& doc) {
  const std::string payload = doc.dump(2) + "\n";
  const std::filesystem::path target(path);
  if (!target.parent_path().empty()) {
    std::error_code ec;
    std::filesystem::create_directories(target.parent_path(), ec);
  }
  const std::string tmp = path + ".tmp";
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  size_t off = 0;
  while (off < payload.size()) {
    const ssize_t w = ::write(fd, payload.data() + off, payload.size() - off);
    if (w < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return false;
    }
    off += static_cast<size_t>(w);
  }
  (void)::fsync(fd);
  ::close(fd);
  std::error_code ec;
  std::filesystem::rename(tmp, target, ec);
  return !ec;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  std::setvbuf(stderr, nullptr, _IOLBF, 0);

  std::string out_dir = "/mnt/storage/deepseek833_gate1_slices";
  std::string pins_path = ingine::test::home_path("dev_genius/engines/atlas-ingine-deepseek/results/deepseek_v41_phase0_pins.json");
  bool verify_touched_shards = false;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--pins") == 0 && i + 1 < argc) {
      pins_path = argv[++i];
    } else if (std::strcmp(argv[i], "--verify-touched-shards") == 0) {
      verify_touched_shards = true;
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
      return 2;
    }
  }

  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  if (ec) {
    std::fprintf(stderr, "Failed to create out-dir %s: %s\n", out_dir.c_str(), ec.message().c_str());
    return 1;
  }

  struct Spec {
    std::string alias;
    std::string pin_key;
    std::string gguf_dir;
    std::string filename;
    std::vector<int32_t> layers;
    bool iq3s_probe;
  };
  const std::vector<Spec> specs = {
      {"mrfakename",
       "primary",
       ingine::test::home_path("dev_genius/models/gguf/dsv41/mrfakename-Q8_0"),
       "mrfakename_l0_2_slice.bin",
       {0, 1, 2},
       false},
      {"mix256g",
       "compatibility_variant_schema_b",
       "/mnt/storage/models/Mix-256G",
       "mix256g_l1_2_probe13_slice.bin",
       {1, 2},
       true},
      {"acrogenesis",
       "compatibility_variant_iq2",
       ingine::test::home_path("dev_genius/models/gguf/dsv41/acrogenesis-IQ2_XXS"),
       "acrogenesis_l2_slice.bin",
       {2},
       false},
  };

  const std::vector<int32_t> tokens = {0, 151, 998, 2048};
  nlohmann::ordered_json jslices = nlohmann::ordered_json::array();
  uint64_t total_slice_bytes = 0;

  for (const auto& sp : specs) {
    std::printf("Extracting %s (%s) layers=%zu...\n", sp.alias.c_str(), sp.pin_key.c_str(), sp.layers.size());
    DeepSeekBlockBundleHost bundle;
    std::string err;
    if (!extract_deepseek_real_slice_from_gguf(sp.gguf_dir,
                                               pins_path,
                                               sp.pin_key,
                                               sp.layers,
                                               tokens,
                                               verify_touched_shards,
                                               sp.iq3s_probe,
                                               &bundle,
                                               &err)) {
      std::fprintf(stderr, "Extract failed for %s: %s\n", sp.alias.c_str(), err.c_str());
      return 1;
    }

    const std::string out_file = (std::filesystem::path(out_dir) / sp.filename).string();
    std::string slice_sha;
    if (!write_deepseek_slice_file_atomic(bundle, out_file, &slice_sha, &err)) {
      std::fprintf(stderr, "Write failed for %s: %s\n", out_file.c_str(), err.c_str());
      return 1;
    }
    const uint64_t fbytes = std::filesystem::file_size(out_file);
    total_slice_bytes += fbytes;
    std::printf("  -> %s (%.2f MiB, sha=%s)\n",
                out_file.c_str(),
                static_cast<double>(fbytes) / (1024.0 * 1024.0),
                slice_sha.c_str());

    nlohmann::ordered_json js;
    js["alias"] = sp.alias;
    js["pin_key"] = sp.pin_key;
    js["pack_id"] = bundle.pack_id;
    js["source_dir"] = sp.gguf_dir;
    js["filename"] = sp.filename;
    js["path"] = out_file;
    js["sha256"] = slice_sha;
    js["file_bytes"] = fbytes;
    js["layers"] = sp.layers;
    js["token_ids"] = bundle.token_ids;
    js["engram_mask"] = bundle.engram_mask;
    js["include_blk13_iq3s_probe"] = sp.iq3s_probe;
    js["header_and_size_pins_verified"] = bundle.header_and_size_pins_verified;
    js["shard_digests_verified"] = bundle.shard_digests_verified;
    js["source_weight_manifest_sha256"] = bundle.source_weight_manifest_sha256;
    nlohmann::ordered_json jexp = nlohmann::ordered_json::object();
    for (const auto& lw : bundle.layers) {
      jexp[std::to_string(lw.layer_idx)] = lw.sparse_expert_ids;
    }
    js["sparse_expert_ids"] = std::move(jexp);
    jslices.push_back(std::move(js));
  }

  constexpr uint64_t kMaxSliceTotal = (4ULL << 30);
  if (total_slice_bytes > kMaxSliceTotal) {
    std::fprintf(stderr,
                 "Slice total %llu exceeds 4 GiB cap (%llu)!\n",
                 static_cast<unsigned long long>(total_slice_bytes),
                 static_cast<unsigned long long>(kMaxSliceTotal));
    return 1;
  }

  nlohmann::ordered_json manifest;
  manifest["format"] = "DS41SLICEv1_MANIFEST";
  manifest["pins_file"] = pins_path;
  manifest["total_slice_bytes"] = total_slice_bytes;
  manifest["total_slice_gib"] = static_cast<double>(total_slice_bytes) / (1024.0 * 1024.0 * 1024.0);
  manifest["max_allowed_bytes"] = kMaxSliceTotal;
  manifest["shard_digests_verified"] = verify_touched_shards;
  manifest["slices"] = std::move(jslices);

  const std::string manifest_path = (std::filesystem::path(out_dir) / "slice_manifest.json").string();
  if (!write_json_atomic(manifest_path, manifest)) {
    std::fprintf(stderr, "Failed writing %s\n", manifest_path.c_str());
    return 1;
  }
  std::printf("Wrote %s (total %.2f GiB / 4.00 GiB max)\n",
              manifest_path.c_str(),
              static_cast<double>(total_slice_bytes) / (1024.0 * 1024.0 * 1024.0));
  return 0;
}
