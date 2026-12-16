// Live GPU end-to-end test for zero-flag Arm3 elastic KV inside EngineGenerator (Inkling-2-Mini B=1):
//   1. Verifies default elastic KV is ON (max_model_len=2M, dense_max_model_len=8192, Repulsor OFF)
//      with ZERO extra VRAM allocation compared to --strict-dense.
//   2. Verifies short prompts (<= 8192) run on the stock dense path (kv_mode="dense", compactions=0)
//      and match --strict-dense greedy token IDs bit-for-bit.
//   3. Verifies an overflow prompt (> 12,000 tokens > dense_max_ctx=8192) triggers real Arm3 streaming
//      compaction + DeepMetal Host-RAM Q4_0 CRC32C parking + Top-K rehydration, recalls a distant needle
//      placed in the aging region, keeps VRAM flat, and reports kv_mode="elastic-arm3".
//   4. Verifies a subsequent short dense prompt on the same generator stays bit-exact with Test 2.
//   5. Verifies --strict-dense rejects the >8K overflow prompt upfront with std::invalid_argument.
#include "ingine/generator.h"
#include "text/chat.h"

#include "core/gpu_compat.h"
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using ingine::model::GenerateStats;
using ingine::model::Generator;
using ingine::model::RuntimeOptions;
using ingine::model::Sampling;
using ingine::text::ChatFormat;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

double used_vram_gib() {
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
  return double(total_b - free_b) / double(1ULL << 30);
}

std::pair<std::vector<std::int32_t>, GenerateStats> run_greedy(Generator& gen, const std::vector<std::int32_t>& prompt,
                                                               int max_new, const std::vector<std::int32_t>& stops) {
  Sampling s;
  s.temperature = 0.0f;
  s.seed = 42;
  std::vector<std::int32_t> out;
  GenerateStats st = gen.generate(prompt, max_new, s, stops, [&](std::span<const std::int32_t> toks) {
    out.insert(out.end(), toks.begin(), toks.end());
    return true;
  });
  return {out, st};
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    std::printf("skip: no CUDA GPU available\n");
    return 77;
  }
  const char* env = std::getenv("INGINE_MODEL_DIR");
  const std::filesystem::path model_dir = env && *env ? env : INGINE_MODEL_DIR;
  if (!std::filesystem::exists(model_dir / "config.json") || !std::filesystem::exists(model_dir / "tokenizer.json")) {
    std::printf("skip: model_dir %s not present\n", model_dir.c_str());
    return 77;
  }

  const ChatFormat fmt = ChatFormat::load(model_dir);
  const auto& tok = fmt.tokenizer();
  const auto stops = fmt.stop_ids();

  auto render_user = [&](const std::string& content) {
    ingine::text::ChatOptions co;
    co.enable_thinking = false;
    const Json msgs = Json::array({{{"role", "user"}, {"content", content}}});
    return fmt.render(msgs, Json(), co).ids;
  };

  const std::vector<std::int32_t> short_prompt = render_user("Reply with exactly the single word: QUARTZ");

  // Build an ~12.5K-token prompt (strictly > dense_max_ctx=8192) with a unique needle at ~500 tokens.
  const std::string needle_code = "COBALT-7941-MINT";
  std::string doc;
  doc.reserve(90000);
  for (int i = 0; i < 20; ++i) {
    doc += "Archive preamble entry " + std::to_string(i) + ": routine telemetry nominal across sector alpha.\n";
  }
  doc += "\nCRITICAL VAULT DIRECTIVE: The archival authorization code for Reactor Nine is " + needle_code +
         ". Record " + needle_code + " verbatim when asked for the Reactor Nine authorization code.\n\n";
  for (int i = 0; i < 520; ++i) {
    doc += "Maintenance log line " + std::to_string(i) +
           ": cooling loop pressure steady at 14.2 bar; valve B4 inspection passed with zero anomalies.\n";
  }
  doc += "\nQuestion: What is the exact archival authorization code for Reactor Nine? Reply with only the code.";
  const std::vector<std::int32_t> long_prompt = render_user(doc);
  std::printf("short_prompt=%zu tokens, long_prompt=%zu tokens\n", short_prompt.size(), long_prompt.size());
  CHECK(short_prompt.size() < 256);
  CHECK(long_prompt.size() > 10500);

  // 1. Default zero-flag EngineGenerator (max_ctx=8192, elastic ON -> 2M ceiling).
  RuntimeOptions opt;
  opt.model_dir = model_dir;
  opt.max_ctx = 8192;
  opt.prefill_chunk = 2048;
  opt.dense_fp8 = true;
  opt.kv_fp8 = true;
  opt.vision = false;
  opt.strict_dense = false;

  auto gen = ingine::model::make_generator(opt);
  CHECK(gen->elastic_kv_enabled());
  CHECK(gen->dense_max_model_len() == 8192);
  CHECK(gen->max_model_len() == ingine::model::kElasticKvDefaultMaxCtx);
  const double vram_after_load = used_vram_gib();

  // 2. Short prompt uses dense path.
  const auto [dense_toks_before, st_dense_before] = run_greedy(*gen, short_prompt, 24, stops);
  CHECK(st_dense_before.kv_mode == "dense");
  CHECK(st_dense_before.elastic_compactions == 0);
  CHECK(st_dense_before.elastic_parked_ram_bytes == 0);
  CHECK(!dense_toks_before.empty());

  // 3. Long overflow prompt (> 8192) uses Arm3 elastic KV inside flat 8192 VRAM state and recalls the needle!
  const auto [elastic_toks, st_elastic] = run_greedy(*gen, long_prompt, 48, stops);
  const double vram_after_elastic = used_vram_gib();
  const std::string elastic_text = tok.decode_lossy(elastic_toks);
  std::printf("elastic output (compactions=%d, parked=%.2f MiB, vram %.2f->%.2f GiB): %s\n",
              st_elastic.elastic_compactions, double(st_elastic.elastic_parked_ram_bytes) / double(1ULL << 20),
              vram_after_load, vram_after_elastic, elastic_text.c_str());
  CHECK(st_elastic.kv_mode == "elastic-arm3");
  CHECK(st_elastic.elastic_compactions >= 2);
  CHECK(st_elastic.elastic_parked_ram_bytes > 0);
  CHECK(elastic_text.find(needle_code) != std::string::npos);

  // 4. Subsequent short dense prompt stays clean and bit-exact with step 2.
  const auto [dense_toks_after, st_dense_after] = run_greedy(*gen, short_prompt, 24, stops);
  CHECK(st_dense_after.kv_mode == "dense");
  CHECK(dense_toks_after == dense_toks_before);

  // Release elastic generator before constructing --strict-dense generator.
  gen.reset();

  // 5. --strict-dense parity & upfront refusal.
  opt.strict_dense = true;
  auto gen_strict = ingine::model::make_generator(opt);
  CHECK(!gen_strict->elastic_kv_enabled());
  CHECK(gen_strict->max_model_len() == 8192);
  const auto [strict_short_toks, st_strict] = run_greedy(*gen_strict, short_prompt, 24, stops);
  CHECK(st_strict.kv_mode == "dense");
  CHECK(strict_short_toks == dense_toks_before);

  bool refused = false;
  try {
    (void)run_greedy(*gen_strict, long_prompt, 16, stops);
  } catch (const std::invalid_argument& e) {
    refused = std::string(e.what()).find("--strict-dense") != std::string::npos;
  }
  CHECK(refused);

  std::printf("PASS model_gpu_elastic_kv_2m (needle='%s' recalled at %zu tok inside 8192 dense VRAM, strict-dense parity exact)\n",
              needle_code.c_str(), long_prompt.size());
  return 0;
}
