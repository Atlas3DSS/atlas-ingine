// Live GPU end-to-end test of the Arm3 elastic KV tuning inside EngineGenerator (Inkling-2-Mini B=1, about
// 20 GB of GPU memory per generator; three generators are built one after another). Skips (77) without a GPU
// or the model.
//   1. Reference: default generator (max_ctx=8192), ~12.5K-token overflow prompt -> greedy tokens A.
//   2. Tier-3 NVMe spill with a 0 GiB RAM cap (every parked page goes to the file): greedy tokens equal A token
//      for token, pages were spilled and read back, retained host RAM is far below the reference, the scratch
//      file is removed after the request, and a short dense prompt on the same generator is unaffected.
//   3. Explicit active window (--vram-max-tokens 4096 --vram-target-tokens 2048) with spill: the needle is still
//      recalled and the smaller window compacts at least as often as the default.
//   4. Startup validation: a window that does not fit max_ctx, tuning combined with strict_dense, and an
//      unopenable spill file are rejected when the generator is constructed, before weights are loaded.
#include "ingine/generator.h"
#include "text/chat.h"

#include "core/gpu_compat.h"
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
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

// True when constructing a generator with `opt` throws E with `needle` in its message, quickly (no weights loaded).
template <class E>
bool rejected_at_startup(const RuntimeOptions& opt, const char* needle) {
  const auto t0 = std::chrono::steady_clock::now();
  try {
    auto g = ingine::model::make_generator(opt);
  } catch (const E& e) {
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("startup rejection in %.2f s: %s\n", s, e.what());
    return std::string(e.what()).find(needle) != std::string::npos && s < 20.0;
  } catch (const std::exception& e) {
    std::printf("unexpected exception type: %s\n", e.what());
    return false;
  }
  return false;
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
  const char* spill_env = std::getenv("INGINE_TEST_SPILL_DIR");
  const std::filesystem::path spill_dir = spill_env && *spill_env ? spill_env : std::filesystem::temp_directory_path();
  const std::filesystem::path spill_file =
      spill_dir / ("ingine_gpu_elastic_kv_spill_" + std::to_string(::getpid()) + ".bin");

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

  // ~12.5K-token prompt (> max_ctx 8192) with a unique needle near the start, far outside the recent tail.
  const std::string needle_code = "COBALT-7941-MINT";
  std::string doc;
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
  CHECK(long_prompt.size() > 10500);

  RuntimeOptions base;
  base.model_dir = model_dir;
  base.max_ctx = 8192;
  base.prefill_chunk = 2048;
  base.dense_fp8 = true;
  base.kv_fp8 = true;
  base.vision = false;

  // 4. Startup validation (cheap: nothing is loaded).
  {
    RuntimeOptions o = base;
    o.elastic_vram_max_tokens = 8192;  // derived maximum for max_ctx 8192 / chunk 2048 is 6144
    CHECK(rejected_at_startup<std::invalid_argument>(o, "--vram-max-tokens 8192 exceeds"));
    o = base;
    o.elastic_vram_max_tokens = 4096;
    o.elastic_vram_target_tokens = 4000;
    CHECK(rejected_at_startup<std::invalid_argument>(o, "below --vram-max-tokens"));
    o = base;
    o.strict_dense = true;
    o.elastic_vram_max_tokens = 4096;
    CHECK(rejected_at_startup<std::invalid_argument>(o, "need the Arm3 elastic KV path"));
    o = base;
    o.elastic_nvme_spill_file = "/nonexistent_ingine_spill_dir/spill.bin";
    CHECK(rejected_at_startup<std::runtime_error>(o, "--nvme-spill-file: cannot open spill file"));
  }

  // 1. Reference without tuning.
  std::vector<std::int32_t> ref_toks, ref_short;
  GenerateStats ref_st;
  {
    auto gen = ingine::model::make_generator(base);
    CHECK(gen->elastic_kv_enabled());
    std::tie(ref_short, std::ignore) = run_greedy(*gen, short_prompt, 24, stops);
    std::tie(ref_toks, ref_st) = run_greedy(*gen, long_prompt, 48, stops);
    CHECK(ref_st.kv_mode == "elastic-arm3" && ref_st.elastic_compactions >= 2 && ref_st.elastic_parked_ram_bytes > 0);
    CHECK(ref_st.elastic_spilled_pages == 0 && ref_st.elastic_spilled_disk_bytes == 0 &&
          ref_st.elastic_spill_rehydrated_pages == 0);
    CHECK(tok.decode_lossy(ref_toks).find(needle_code) != std::string::npos);
    std::printf("reference: compactions=%d parked_ram=%.2f MiB output=%s\n", ref_st.elastic_compactions,
                double(ref_st.elastic_parked_ram_bytes) / double(1ULL << 20), tok.decode_lossy(ref_toks).c_str());
  }

  // 2. Spill every parked page (RAM Q4 cap 0).
  {
    RuntimeOptions o = base;
    o.elastic_nvme_spill_file = spill_file;
    o.elastic_ram_q4_cap_gib = 0;
    auto gen = ingine::model::make_generator(o);
    CHECK(gen->elastic_kv_enabled());
    CHECK(gen->max_model_len() == ingine::model::kElasticKvDefaultMaxCtx);
    const auto [short_toks, short_st] = run_greedy(*gen, short_prompt, 24, stops);
    CHECK(short_st.kv_mode == "dense" && short_toks == ref_short && short_st.elastic_spilled_pages == 0);
    const auto [toks, st] = run_greedy(*gen, long_prompt, 48, stops);
    std::printf("spill: compactions=%d parked_ram=%.2f MiB spilled_pages=%llu spilled=%.2f MiB rehydrated_from_spill=%llu output=%s\n",
                st.elastic_compactions, double(st.elastic_parked_ram_bytes) / double(1ULL << 20),
                static_cast<unsigned long long>(st.elastic_spilled_pages),
                double(st.elastic_spilled_disk_bytes) / double(1ULL << 20),
                static_cast<unsigned long long>(st.elastic_spill_rehydrated_pages), tok.decode_lossy(toks).c_str());
    CHECK(st.kv_mode == "elastic-arm3");
    CHECK(toks == ref_toks);  // spilled pages rehydrate to the same bytes, so generation is identical
    CHECK(st.elastic_compactions == ref_st.elastic_compactions);
    CHECK(st.elastic_spilled_pages > 0 && st.elastic_spill_rehydrated_pages > 0);
    CHECK(st.elastic_spilled_disk_bytes == st.elastic_spilled_pages * 2ULL * 8ULL * 256ULL * 576ULL);
    CHECK(st.elastic_parked_ram_bytes + st.elastic_spilled_disk_bytes >= ref_st.elastic_parked_ram_bytes);
    CHECK(st.elastic_parked_ram_bytes < ref_st.elastic_parked_ram_bytes / 4);
    CHECK(!std::filesystem::exists(spill_file));  // scratch file removed when the request's store is destroyed
    const auto [short_after, short_after_st] = run_greedy(*gen, short_prompt, 24, stops);
    CHECK(short_after_st.kv_mode == "dense" && short_after == ref_short);
  }

  // 3. Explicit active window with spill.
  {
    RuntimeOptions o = base;
    o.elastic_vram_max_tokens = 4096;
    o.elastic_vram_target_tokens = 2048;
    o.elastic_nvme_spill_file = spill_file;
    o.elastic_ram_q4_cap_gib = 0;
    auto gen = ingine::model::make_generator(o);
    const auto [toks, st] = run_greedy(*gen, long_prompt, 48, stops);
    std::printf("window 4096/2048 + spill: compactions=%d spilled_pages=%llu rehydrated_from_spill=%llu output=%s\n",
                st.elastic_compactions, static_cast<unsigned long long>(st.elastic_spilled_pages),
                static_cast<unsigned long long>(st.elastic_spill_rehydrated_pages), tok.decode_lossy(toks).c_str());
    CHECK(st.kv_mode == "elastic-arm3");
    CHECK(st.elastic_compactions >= ref_st.elastic_compactions);
    CHECK(st.elastic_spilled_pages > ref_st.elastic_spilled_pages);
    CHECK(tok.decode_lossy(toks).find(needle_code) != std::string::npos);
    CHECK(!std::filesystem::exists(spill_file));
  }

  std::printf("PASS model_gpu_elastic_kv_spill (spill output identical to RAM-only over %zu tokens; window override runs)\n",
              long_prompt.size());
  return 0;
}
